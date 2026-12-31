"""NEON: ``cluster=`` and ``horizon=`` in ``SuperLSS``: checks, refits and what a fit publishes.

``refuse_unsupported`` turns a design away before any solve. ``search_shared_noise`` moves the smoothing REML
chose to the one the clusters' noise implies and closes the fit there; ``publish_shared_noise`` measures the
finished fit once and returns its ``JointNoise``.

Not here: the search's steps (``model.cluster_search``), the measurement (``model.cluster_finish``),
the rows both read (``reml.stacked_rows``) and the curvature a row brings
(``distributional.solver.derivatives``).

Method: ``LssRows`` fits at given smoothing for the search. The unpenalised columns of a spread, size
or tail parameter sit on the LAML criterion, not on the likelihood (``distributional.smoothing.held``).
During the search they carry the slope and bend that the last closed fit left them
(``StackedLayout.held_slopes``), REML's at first, so one warm solve is a refit. A solve that fails,
and the last one, are closed as ``fit_reml`` closes, at their own smoothing.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.family import (
    DistributionalFamily,
    FamilyLikelihoodPlan,
    plan_observation,
)
from superglm.distributional.layout import _LIMITED_ROLES, StackedLayout
from superglm.distributional.predictor import CompiledPredictor, Predictor
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.smoothing import DistributionalEFSResult
from superglm.distributional.results.solver import DenseSolverConfig, DenseSolverResult
from superglm.distributional.shared_noise import JointNoise
from superglm.distributional.smoothing.held import left_by
from superglm.distributional.smoothing.initialization import _estimated
from superglm.distributional.smoothing.loop import fit_distributional_efs
from superglm.distributional.solver.chunks import ChunkSize
from superglm.distributional.solver.derivatives import (
    cluster_curvature,
    require_cluster_curvature,
    transform_natural_derivatives,
)
from superglm.distributional.solver.solver import (
    DenseSolverError,
    _DenseObservedReuseSession,
    _fit_dense_fixed_lambda_score_only,
)
from superglm.model.cluster_finish import Finished, shared_noise_of
from superglm.model.cluster_finish import Predictor as LinkRows
from superglm.model.cluster_ops import (
    level_groups,
    refuse_rules,
    refuse_too_wide,
    ruled_terms,
)
from superglm.model.cluster_search import (
    NoFitError,
    Start,
    inside_columns,
    penalty_sizes,
    settle,
    unseen_columns,
)
from superglm.reml.cluster_mode import Mode
from superglm.reml.cluster_noise import Clusters
from superglm.reml.stacked_rows import StackedRows, stacked_mode
from superglm.types import LambdaPolicy

_FAILED = (DenseSolverError, ValueError, FloatingPointError, np.linalg.LinAlgError)


# ── before a solve ────────────────────────────────────────────────────────────


def refuse_unsupported(
    family: DistributionalFamily,
    plan: FamilyLikelihoodPlan,
    layout: StackedLayout,
    compiled: Sequence[CompiledPredictor],
    templates: Sequence[Predictor],
    clusters: Clusters,
) -> None:
    """NEON: Raise ``ValueError`` before any solve where ``cluster=`` does not support the design.

    ``templates`` are the parameters as declared: a compiled term has lost a rule for after the fit.
    """
    require_cluster_curvature(family, plan)
    for parameter, state, its, declared in zip(
        family.parameters, layout.predictors, compiled, templates, strict=True
    ):
        specs: dict[Hashable, Any] = {**its.compiled.interaction_specs, **declared.features}
        if parameter.role == "power" and state.design.p:
            raise ValueError(
                f"NEON: cluster= supports a constant {state.name!r} only; drop its terms, or fit "
                "without cluster=."
            )
        refuse_rules([f"{state.name}:{name}" for name in ruled_terms(state.groups, specs)])
        for name, spec in specs.items():
            if getattr(spec, "select", False) or getattr(spec, "_select", False):
                raise ValueError(
                    f"NEON: cluster= does not yet support select=True ('{state.name}:{name}'); drop "
                    "it, or fit without cluster=."
                )
        inside = inside_columns(state.design, state.groups, clusters)[1:]
        thin = {g.feature_name: None for g in state.groups if np.any(inside[g.sl])}
        if thin:
            span = "one cluster" if clusters.run == 1 else f"one run of {clusters.run} labels"
            raise ValueError(
                f"NEON: cluster= does not yet support a level of "
                f"{', '.join(f"'{state.name}:{name}'" for name in thin)} that lies within {span}: "
                "leaving the cluster out leaves nothing of the level. Drop the term, or merge such "
                "levels."
            )
    refuse_too_wide(1 + layout.n_coefficients)


# ── fits at given smoothing ───────────────────────────────────────────────────


@dataclass(frozen=True)
class LssFit:
    """NEON: the coefficient fit ``solved`` at ``lambdas``; ``layout`` carries what the last closed
    fit left at its held columns."""

    solved: DenseSolverResult
    layout: StackedLayout
    lambdas: Mapping[str, float]


@dataclass(frozen=True)
class LssRows:
    """NEON: a ``SuperLSS``'s rows and refits, as the search asks for them (``Refits``).

    ``layout`` is the one REML searched, with the policies of its smoothing parameters.
    """

    family: DistributionalFamily
    layout: StackedLayout
    y: NDArray
    plan: FamilyLikelihoodPlan
    config: DenseSolverConfig
    chunk_size: ChunkSize | None
    outer: Any = "efs+finish"

    @cached_property
    def design(self) -> Any:
        """NEON: the matrix of every term, in the order the penalties count them."""
        matrices = [m for state in self.layout.predictors for m in state.design.group_matrices]
        return SimpleNamespace(group_matrices=tuple(matrices))

    @property
    def penalties(self) -> list:
        return list(self.layout.penalties)

    @cached_property
    def _whole(self) -> FamilyLikelihoodPlan:
        """NEON: the likelihood of all rows at once; a binned fit's own is read in chunks only."""
        return self.family.bind_likelihood(self.y, self.plan.weights, plan_observation(self.plan))

    @cached_property
    def _session(self) -> _DenseObservedReuseSession:
        return _DenseObservedReuseSession(owns_design=True)

    @cached_property
    def _sizes(self) -> list[tuple[slice, float]]:
        return penalty_sizes(self.design, self.penalties)

    def fit(self, lambdas: Mapping[str, float], near: LssFit) -> tuple[LssFit, Mode]:
        """NEON: Return the penalised fit at ``lambdas``, from ``near``, and its ``Mode``.

        Asked for ``near``'s own smoothing it solves nothing. The score decides when a solve stops;
        one that fails is closed instead (``closed``).
        """
        found, penalty = near, self.layout.penalty_matrix(lambdas)
        if dict(lambdas) != dict(near.lambdas):
            try:
                solved = _fit_dense_fixed_lambda_score_only(
                    self.family,
                    near.layout,
                    self.y,
                    self.plan,
                    penalty,
                    initial=near.solved.coefficients,
                    config=self.config,
                    chunk_size=self.chunk_size,
                    _reuse_session=self._session,
                )
            except _FAILED:
                solved = None
            if solved is not None and solved.converged:
                found = LssFit(solved, near.layout, dict(lambdas))
            else:
                closed = self.closed(lambdas, near)
                found = LssFit(closed.terminal_fit, left_by(self.layout, closed), dict(lambdas))
        return found, self.mode(found.solved, penalty)

    def closed(self, lambdas: Mapping[str, float], near: LssFit) -> DistributionalEFSResult:
        """NEON: Return the fit at ``lambdas`` as ``fit_reml`` ends one, its held columns on the LAML
        criterion; ``NoFitError`` where that finds none."""
        fixed = [
            replace(part, lambda_policy=LambdaPolicy.fixed(lambdas[part.name]))
            for part in self.layout.penalties
        ]
        try:
            closed = fit_distributional_efs(
                self.family,
                replace(self.layout, penalties=tuple(fixed)),
                self.y,
                self.plan,
                lambdas=lambdas,
                initial=np.array(near.solved.coefficients),
                solver_config=self.config,
                efs_config=DistributionalEFSConfig(outer=self.outer),
                chunk_size=self.chunk_size,
            )
        except _FAILED as why:
            raise NoFitError from why
        if not closed.converged:
            raise NoFitError
        return closed

    def mode(self, fit: DenseSolverResult, penalty: NDArray[np.float64]) -> Mode:
        """NEON: Return the ``Mode`` of every parameter at ``fit``."""
        assert fit.eta is not None and fit.theta is not None
        links = [state.link for state in self.layout.predictors]
        value = self.family.evaluate_natural(self.y, fit.theta, self._whole, derivative_order=2)
        moved = transform_natural_derivatives(value, fit.eta, links)
        rows = self.family, self._whole, moved, fit.theta, fit.eta, links
        beta = np.asarray(fit.coefficients)
        sums = moved.score_eta, cluster_curvature(*rows)
        return stacked_mode(self.layout, *sums, beta, penalty, self._session.pass_factors())

    def unseen(self, mode: Mode) -> NDArray[np.bool_]:
        """NEON: ``unseen_columns``, each parameter against the curvature its own rows bring."""
        unit, stacked = np.ones(len(mode.spread)), _stacked(mode)
        for k, state in enumerate(self.layout.predictors):
            at, total = state.coefficient_slice, float(np.sum(stacked.own_curvature(k)))
            unit[1 + at.start : 1 + at.stop] = total / float(self.plan.weights.likelihood_count)
        return unseen_columns(mode.spread, self._sizes, unit)

    def inside(self, clusters: Clusters) -> NDArray[np.bool_]:
        """NEON: no level lies within one cluster: ``refuse_unsupported`` saw to it."""
        return np.zeros(1 + self.layout.n_coefficients, dtype=np.bool_)

    def reml_dispersion(self, start: Start, mode: Mode) -> float:
        """NEON: 1: the likelihood is complete."""
        return mode.phi


def _stacked(mode: Mode) -> StackedRows:
    assert isinstance(mode.design, StackedRows)
    return mode.design


# ── the search ────────────────────────────────────────────────────────────────


def search_shared_noise(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    plan: FamilyLikelihoodPlan,
    clusters: Clusters,
    best: DistributionalEFSResult,
    *,
    config: DenseSolverConfig,
    chunk_size: ChunkSize | None,
) -> tuple[DistributionalEFSResult, int, bool | None]:
    """NEON: Return ``best``, REML's answer, moved to the clusters' smoothing, with the refits taken
    and whether the search settled (``None`` where there was nothing to search).

    ``layout`` is the one REML searched. Curves of a size, tail or power parameter are never smoothed
    less than REML smoothed them (``Start.limited``). Where the last fit cannot be closed REML's
    answer stands, not settled.
    """
    if not best.terminal_fit.converged:
        return best, 0, False
    rows = LssRows(family, layout, y, plan, config, chunk_size, best.config.outer)
    limited = [
        state.name
        for parameter, state in zip(family.parameters[1:], layout.predictors[1:], strict=True)
        if parameter.role in _LIMITED_ROLES and parameter.name != "scale"
    ]
    start = Start(
        best.lambdas,
        LssFit(best.terminal_fit, left_by(layout, best), best.lambdas),
        _estimated(layout),
        best.converged,
        limited={part.name for part in layout.penalties if part.name.split(":")[0] in limited},
        ends={name: (best.config.lower(name), best.config.upper(name)) for name in best.lambdas},
    )
    found = settle(rows, start, clusters)
    if found is None:
        return best, 0, None
    try:
        closed = rows.closed(found.lambdas, found.fit)
    except NoFitError:
        kept = replace(best, converged=False, convergence_reason="shared_noise_unsettled")
        return kept, found.steps, False
    return _adopted(best, closed, found.settled), found.steps, found.settled


def _adopted(
    best: DistributionalEFSResult, closed: DistributionalEFSResult, settled: bool
) -> DistributionalEFSResult:
    """NEON: Return ``best`` with the fit ``closed`` at the smoothing the search ended on.

    What REML's own derivatives said of its answer (slopes, Hessian, bounds) is dropped: it does not
    describe this one.
    """
    fits = (*best.coefficient_fits, *closed.coefficient_fits)
    return replace(
        best,
        lambdas=closed.lambdas,
        objective=closed.objective,
        converged=best.converged and settled,
        convergence_reason="shared_noise_settled" if settled else "shared_noise_unsettled",
        coefficient_fits=fits,
        terminal_fit_index=len(best.coefficient_fits) + closed.terminal_fit_index,
        unresolved_upper_bound=(),
        terminal_endpoint_directions={},
        terminal_gradient=None,
        terminal_gradient_certificate=None,
        terminal_raw_log_steps=None,
        terminal_projected_gradient_norm=None,
        smoothing_hessian=None,
        smoothing_hessian_certificate=None,
        smoothing_response=None,
        beyond_cap_components=(),
        efs_stop_gradient=None,
        efs_stop_gradient_certificate=None,
        held_slopes=closed.held_slopes,
        held_bend=closed.held_bend,
        lost=closed.lost,
        informed=closed.informed,
    )


# ── what a finished fit keeps ─────────────────────────────────────────────────


def publish_shared_noise(
    family: DistributionalFamily,
    layout: StackedLayout,
    compiled: Sequence[CompiledPredictor],
    y: NDArray,
    plan: FamilyLikelihoodPlan,
    clusters: Clusters,
    fit: DenseSolverResult,
    lambdas: Mapping[str, float],
    *,
    column: Hashable,
    horizon: int | None,
    steps: int,
    settled: bool | None,
) -> JointNoise:
    """NEON: Measure the finished ``fit`` once and return what its readers ask.

    ``settled`` is as ``search_shared_noise`` returns it, ``None`` where the caller gave the smoothing: then no
    allowance is made for having estimated it.
    """
    rows = LssRows(family, layout, y, plan, fit.config, None)
    _, mode = rows.fit(lambdas, LssFit(fit, layout, lambdas))
    design = _stacked(mode)
    predictors = list(_predictors(layout, compiled, design))
    whole = Finished.measured(rows, mode, clusters, predictors, lambdas, settled is not None)
    tests, errors = whole.covariances
    turn = _to_public(layout, design)
    tests, errors, scatter = (
        _turned(each[1:, 1:], turn) for each in (tests, errors, whole.left_out.covariance)
    )
    return JointNoise(
        column=column,
        horizon=horizon,
        labels=clusters.count,
        errors=errors,
        tests=tests,
        scatter=scatter,
        parameters=tuple(shared_noise_of(whole, its, column, horizon, steps) for its in predictors),
        places=tuple(
            (state.coefficient_slice, state.intercept_index is not None)
            for state in layout.predictors
        ),
        steps=steps,
        settled=settled,
    )


def _predictors(layout: StackedLayout, compiled: Sequence[CompiledPredictor], design: StackedRows):
    """NEON: Yield the ``cluster_finish.Predictor`` of each parameter; the layout's intercepts are the public ones."""
    for k, (state, its) in enumerate(zip(layout.predictors, compiled, strict=True)):
        at, own = state.coefficient_slice, state.intercept_index is not None
        specs, crossed = its.compiled.specs, its.compiled.interaction_specs
        yield LinkRows(
            intercept=(1 + at.start) * own,
            slopes=slice(1 + own + at.start, 1 + at.stop),
            design=state.design,
            groups=state.groups,
            specs=specs,
            interactions=crossed,
            shift=-design.middles[k],
            curvature=design.own_curvature(k),
            marks=level_groups(state, {**specs, **crossed}),
            weight=design.weight(k),
        )


def _to_public(layout: StackedLayout, design: StackedRows) -> NDArray[np.float64]:
    """NEON: Return the map from the mode's coefficients, whose intercepts are at each parameter's
    column means, to the layout's; directions without an estimate stay put, as in the fit's own
    covariance (``StackedLayout.informed``)."""
    turn = np.eye(layout.n_coefficients)
    for middle, state in zip(design.middles, layout.predictors, strict=True):
        if state.intercept_index is not None:
            turn[state.intercept_index, design.slopes(state)] = -middle
    if layout.informed is not None:
        at, holds, _ = layout.informed
        turn[at] = holds @ turn[at]
    return turn


def _turned(covariance: NDArray[np.float64], turn: NDArray[np.float64]) -> NDArray[np.float64]:
    found = turn @ covariance @ turn.T
    found = 0.5 * (found + found.T)
    found.setflags(write=False)
    return found
