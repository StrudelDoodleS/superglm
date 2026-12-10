"""Where a SuperLSS fit puts its change points: the fits its search compares, and the one it keeps.

A fit is compared on minus twice its penalised log-likelihood, at the smoothing chosen without
the rules that end at change points. Each is the fit the same rules typed would have
(``refit_with_shape_rules``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import numpy as np

from superglm.distributional.layout import StackedLayout, build_stacked_layout
from superglm.distributional.predictor import CompiledPredictor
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
from superglm.features._change_point_rows import Positions, rows_at, without_always_level
from superglm.features.change_point import Measure, Placements
from superglm.features.constraint import rules_of
from superglm.model.change_point_ops import on_wider_basis, place
from superglm.model.reml_setup import collect_reml_groups
from superglm.reml.penalty_algebra import build_penalty_components
from superglm.solvers.change_point_search import Refit
from superglm.solvers.constrained_qp import _is_feasible
from superglm.solvers.irls_direct._qp import _QP_FEASIBILITY_TOL

logger = logging.getLogger(__name__)

# A fit that did not converge and misses a row by more, on the row's scale, is outside its rules.
_OUTSIDE = 1e-9


class Ended(NamedTuple):
    """A fit, and what its shape rules did; None without one that has rows."""

    result: DenseSolverResult
    shape: ShapeFit | None


def terms_of(compiled: Sequence[CompiledPredictor]) -> dict[str, tuple[int, Any, Any]]:
    """Every main effect, named ``"parameter:column"``: its predictor, its column and its spec."""
    return {
        f"{built.name}:{column}": (i, column, spec)
        for i, built in enumerate(compiled)
        for column, spec in built.compiled.specs.items()
    }


def search(
    placements: Placements,
    layout: StackedLayout,
    compiled: Sequence[CompiledPredictor],
    lambdas: Mapping[str, float],
    free: DenseSolverResult,
    base: Ended,
    *,
    smoothed: bool,
    data: tuple,
    **settings: Any,
) -> Ended:
    """The fit at the change points found, or ``base`` where no position could be fitted.

    ``free`` is the fit the smoothing was chosen on, and ``base`` the fit under every rule that
    ends at no change point. The compiled groups are left with the rows of the fit returned.
    ``data`` is the family, the response and the likelihood plan, ``settings`` what ``free`` was
    solved with, and ``smoothed`` whether the fit chose its smoothing.
    """
    refits = _Refits(layout, compiled, lambdas, free, base.result, data, settings)
    chosen = {
        f"{state.name}:{state.groups[component.group_index].feature_name}"
        for state in layout.predictors
        for component in state.penalties
        if smoothed and (component.lambda_policy is None or component.lambda_policy.mode != "fixed")
    }
    ended = place(
        placements,
        {name: spec for name, (_, _, spec) in terms_of(compiled).items()},
        refits,
        scale=1.0,
        tolerance=(settings["config"] or DenseSolverConfig()).tolerance,
        smoothed=chosen,
    )
    if ended is None:
        refits.put({})
        ended = base
    if ended.shape is None:
        return ended
    read = {
        f"{built.name}:{group.name}": placements.read(rules).describe()
        for built in compiled
        for group in built.compiled.groups
        if (rules := rules_of(built.compiled.specs.get(group.feature_name))).change_points
    }
    terms = tuple(
        replace(term, rules=read.get(term.term, term.rules)) for term in ended.shape.terms
    )
    return Ended(ended.result, replace(ended.shape, terms=terms))


@dataclass
class _Refits:
    """The fits of one design with its change points placed, all at the smoothing of ``free``."""

    layout: StackedLayout
    compiled: Sequence[CompiledPredictor]
    lambdas: Mapping[str, float]
    # None where a wider design's could not be fitted, so none of these can be.
    free: DenseSolverResult | None
    base: DenseSolverResult
    data: tuple
    settings: dict[str, Any]
    # One of the compared fits' design, so their rows are read once.
    session: _DenseObservedReuseSession = field(default_factory=_DenseObservedReuseSession)
    measure: Measure = "log_likelihood"

    def put(self, positions: Positions) -> None:
        """Give the groups their rows at ``positions``."""
        for built in self.compiled:
            design = built.compiled
            held = rows_at(design.specs, design.groups, design.design.group_matrices, positions)
            for at, constraints in held.items():
                design.groups[at].constraints = constraints

    def at(self, positions: Positions) -> Refit:
        """The fit at ``positions``, without its fitted rows: a search holds many."""
        if self.free is None:
            return Refit("failed")
        try:
            self.put(positions)
            rows = shape_rows(self.layout, self.compiled)
            if rows is None:
                ended = Ended(self.free, None)
            else:
                family, y, plan = self.data
                result, shape = refit_with_shape_rules(
                    family,
                    self.layout,
                    y,
                    plan,
                    self.free.penalty,
                    self.free,
                    rows,
                    session=self.session,
                    **self.settings,
                )
                if result is not self.free:
                    result = replace(result, eta=None, theta=None)
                ended = Ended(result, shape)
        except (ValueError, DenseSolverError) as why:
            logger.info("no fit with change points at %s: %s", list(positions.values()), why)
            return Refit("failed")
        result, shape = ended
        if shape is not None and (
            shape.unruled or (not shape.converged and shape.max_violation > _OUTSIDE)
        ):
            return Refit("failed")
        rise = 2.0 * (result.objective - self.base.objective)
        return Refit("converged" if result.converged else "not_converged", rise, ended)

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
        matrices = list(dm.group_matrices)
        penalised: list[tuple[int, object]] = [*collect_reml_groups(groups, matrices)]
        components = build_penalty_components(matrices, penalised, certified=True)
        wide = replace(
            design, design=dm, groups=tuple(groups), specs={**design.specs, column: spec}
        )
        compiled = [*self.compiled]
        compiled[i] = replace(built, compiled=wide, penalties=tuple(components))
        layout = build_stacked_layout(compiled)

        beta, at = self.free.coefficients, state.coefficient_slice
        first = at.start + int(state.intercept_index is not None)
        start = np.concatenate([beta[:first], moved(beta[first : at.stop]), beta[at.stop :]])
        face = self.free.coefficient_face
        faces = () if face is None else face.component_names
        family, y, plan = self.data
        try:
            free = fit_dense_fixed_lambda(
                family,
                layout,
                y,
                plan,
                layout.penalty_matrix({**self.lambdas, **dict.fromkeys(faces, 0.0)}),
                initial=start,
                coefficient_face=build_penalty_face(layout, faces) if faces else None,
                **self.settings,
            )
        except (ValueError, DenseSolverError):
            free = None
        return _Refits(layout, compiled, self.lambdas, free, self.base, self.data, self.settings)

    def result(self, refit: Refit) -> Ended:
        return refit.fit

    def publish(self, positions: Positions, refit: Refit) -> Ended:
        """The fit that ended at ``refit``, with its fitted rows."""
        self.put(positions)
        result, shape = refit.fit
        if result.eta is None:
            eta, theta = materialize_terminal_predictions(
                self.layout,
                result.coefficients,
                chunk_size=result.resolved_chunk_size or len(self.data[1]),
            )
            result = replace(result, eta=eta, theta=theta)
        return Ended(result, shape)

    def deviance(self, ended: Ended) -> float:
        return -2.0 * ended.result.log_likelihood

    def criterion(self, ended: Ended) -> float:
        return -2.0 * ended.result.penalized_log_likelihood

    def changes_nothing(self) -> bool:
        """Whether the fit under no rule that ends at a change point meets the rows in place."""
        rows = shape_rows(self.layout, self.compiled)
        return rows is None or _is_feasible(
            rows.A, self.base.coefficients, rows.b, _QP_FEASIBILITY_TOL
        )


__all__ = ["Ended", "search", "terms_of"]
