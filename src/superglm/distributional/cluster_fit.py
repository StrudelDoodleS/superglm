"""Pre-fit checks, smoothing search and post-fit publication for ``cluster=`` in ``SuperLSS``.

``refuse_unsupported`` rejects unsupported designs before any solve. ``search_shared_noise``
adjusts REML smoothing parameters to match cluster-level noise and closes the fit there.
``publish_shared_noise`` measures the finished fit once and returns its ``JointNoise``.

Not here: the shared search algorithm (``model.cluster_search``), joint measurement and
per-predictor extraction (``model.cluster_finish``), stacked pseudo-rows (``reml.stacked_rows``),
and per-row curvature selection (``distributional.solver.derivatives``).

Method: ``LssRows`` supplies fixed-smoothing refits for ``settle``. Unpenalised columns of spread,
size, precision, shape, tail or power parameters sit on the LAML criterion rather than the bare
likelihood (``distributional.smoothing.held``). During intermediate search steps they retain the
LAML tilt (``StackedLayout.held_slopes`` and ``held_bend``) from the last closed fit, starting
from REML's fit, so each trial refit is one warm score-only solve. Because that tilt holds only at
the smoothing where it was evaluated, settlement is verified at a fully closed ``fit_reml`` solve
before stopping, continuing if the closed fit still requests a step.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from types import SimpleNamespace
from typing import Any

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm.distributional.family import (
    DistributionalFamily,
    FamilyLikelihoodPlan,
    expected_information_provider,
    plan_observation,
)
from superglm.distributional.layout import _LIMITED_ROLES, StackedLayout, labelled
from superglm.distributional.predictor import CompiledPredictor, Predictor
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.smoothing import DistributionalEFSResult
from superglm.distributional.results.solver import DenseSolverConfig, DenseSolverResult
from superglm.distributional.shared_noise import JointNoise, OwnNoise
from superglm.distributional.smoothing.held import left_by
from superglm.distributional.smoothing.initialization import _estimated
from superglm.distributional.smoothing.loop import fit_distributional_efs
from superglm.distributional.solver.chunks import ChunkSize
from superglm.distributional.solver.derivatives import (
    cluster_curvature,
    transform_natural_derivatives,
)
from superglm.distributional.solver.solver import (
    DenseSolverError,
    _DenseObservedReuseSession,
    _fit_dense_fixed_lambda_score_only,
)
from superglm.model.cluster_finish import Finished, _frozen, shared_noise_of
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
from superglm.reml.cluster_mode import Mode, _inverse
from superglm.reml.cluster_noise import Clusters, Noise
from superglm.reml.stacked_rows import StackedRows, stacked_mode
from superglm.types import LambdaPolicy

# Minimum reciprocal condition number for accepting ``_posvx`` in ``_toward`` before falling back
# to ``_inverse``, matching ``_inverse``'s ``1e-12`` eigenvalue cutoff.
_APART = 1e-12
(_posvx,) = scipy.linalg.get_lapack_funcs(("posvx",), dtype=np.float64)
_FAILED = (DenseSolverError, ValueError, FloatingPointError, np.linalg.LinAlgError)


# ── before a solve ────────────────────────────────────────────────────────────


def refuse_unsupported(
    layout: StackedLayout,
    compiled: Sequence[CompiledPredictor],
    templates: Sequence[Predictor],
    clusters: Clusters,
) -> None:
    """Raise ``ValueError`` before any solve if ``cluster=`` does not support this design.

    Inspects declared ``templates`` alongside compiled terms so post-fit shape rules are caught.
    """
    for state, its, declared in zip(layout.predictors, compiled, templates, strict=True):
        specs: dict[Hashable, Any] = {**its.compiled.interaction_specs, **declared.features}
        refuse_rules([f"{state.name}:{name}" for name in ruled_terms(state.groups, specs)])
        merge = "drop the term, or merge such levels"
        inside = inside_columns(state.design, state.groups, clusters, merge)[1:]
        thin = {g.feature_name: None for g in state.groups if np.any(inside[g.sl])}
        if thin:
            span = "one cluster" if clusters.run == 1 else f"one run of {clusters.run} labels"
            raise ValueError(
                "cluster= does not yet support levels of "
                f"{', '.join(f"'{state.name}:{name}'" for name in thin)} confined to {span}, "
                "because leaving the cluster out removes the level entirely. Drop the term or "
                "merge those levels."
            )
    refuse_too_wide(1 + layout.n_coefficients)


# ── fits at given smoothing ───────────────────────────────────────────────────


@dataclass(frozen=True)
class LssFit:
    """Fixed-smoothing coefficient fit carried through ``search_shared_noise``.

    ``layout`` carries the held-column LAML tilt from the most recent closed fit. ``ended`` holds
    the full ``DistributionalEFSResult`` when this fit is closed, and ``finished`` caches its
    measured ``Finished`` state once evaluated.
    """

    solved: DenseSolverResult
    layout: StackedLayout
    lambdas: Mapping[str, float]
    ended: DistributionalEFSResult | None = None
    finished: Finished | None = None

    @classmethod
    def of(cls, layout: StackedLayout, ended: DistributionalEFSResult) -> LssFit:
        return cls(ended.terminal_fit, left_by(layout, ended), dict(ended.lambdas), ended)


@dataclass(frozen=True)
class LssRows:
    """``cluster_search.Refits`` implementation providing ``SuperLSS`` refits and ``Mode`` views.

    ``layout`` carries the REML smoothing policies, and ``compiled`` holds the compiled terms for
    each parameter.
    """

    family: DistributionalFamily
    layout: StackedLayout
    compiled: Sequence[CompiledPredictor]
    y: NDArray
    plan: FamilyLikelihoodPlan
    config: DenseSolverConfig
    chunk_size: ChunkSize | None
    outer: Any = "efs+finish"

    @cached_property
    def design(self) -> Any:
        """Return a namespace exposing all term ``group_matrices`` in global penalty order."""
        matrices = [m for state in self.layout.predictors for m in state.design.group_matrices]
        return SimpleNamespace(group_matrices=tuple(matrices))

    @property
    def penalties(self) -> list:
        return list(self.layout.penalties)

    @cached_property
    def _whole(self) -> FamilyLikelihoodPlan:
        """Full-dataset likelihood plan (``self.plan`` may be chunk-prepared when chunked)."""
        return self.family.bind_likelihood(self.y, self.plan.weights, plan_observation(self.plan))

    @cached_property
    def _session(self) -> _DenseObservedReuseSession:
        return _DenseObservedReuseSession(owns_design=True)

    @cached_property
    def _sizes(self) -> list[tuple[slice, float]]:
        return penalty_sizes(self.design, self.penalties)

    def fit(self, lambdas: Mapping[str, float], near: LssFit) -> tuple[LssFit, Mode]:
        """Return the penalised fit at ``lambdas`` warm-started from ``near``, and its ``Mode``.

        Returns ``near`` unchanged when ``lambdas`` matches ``near.lambdas``. Uses a score-only
        solve with held-column tilts from ``near.layout``, falling back to ``closed`` on failure.
        """
        found = near
        if dict(lambdas) != dict(near.lambdas):
            penalty = self.layout.penalty_matrix(lambdas)
            try:
                solved = _fit_dense_fixed_lambda_score_only(
                    self.family,
                    near.layout,
                    self.y,
                    self.plan,
                    penalty,
                    initial=_toward(near.solved, penalty),
                    config=self.config,
                    chunk_size=self.chunk_size,
                    _reuse_session=self._session,
                )
            except _FAILED:
                solved = None
            if solved is not None and solved.converged:
                found = LssFit(solved, near.layout, dict(lambdas))
            else:
                found = self.closed(lambdas, near)
        return found, self.mode(found)

    def published(self, near: LssFit, clusters: Clusters) -> tuple[LssFit, Mode, Noise] | None:
        """Close ``near`` and return ``(fit, Mode, Noise)``, or ``None`` if already closed."""
        if near.ended is not None:
            return None
        found = self.closed(near.lambdas, near)
        whole = self.finished(found, clusters, True)
        return replace(found, finished=whole), whole.mode, whole.curve_noise

    def closed(self, lambdas: Mapping[str, float], near: LssFit) -> LssFit:
        """Return a fully closed fit at fixed ``lambdas`` with held columns solved on LAML.

        Raises ``NoFitError`` if the outer solve fails or does not converge.
        """
        fixed = [
            replace(part, lambda_policy=LambdaPolicy.fixed(lambdas[part.name]))
            for part in self.layout.penalties
        ]
        try:
            ended = fit_distributional_efs(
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
        if not ended.converged:
            raise NoFitError
        return LssFit.of(self.layout, ended)

    def finished(self, near: LssFit, clusters: Clusters, searched: bool) -> Finished:
        """Measure cluster noise and jackknife covariance across all parameters at ``near``."""
        mode = self.mode(near)
        its, core = list(self.predictors(_stacked(mode))), mode.apart
        if expected_information_provider(self.family, self._whole) is None:
            # Set ``core.bread`` to ``A^+ (H + S)`` in ``core``'s coordinates, where ``H`` is
            # ``core``'s positive-semidefinite curvature and ``A`` is the fit's terminal penalised
            # observed curvature (preserving its rank decision). Cluster leverage is measured in
            # ``H + S``, while the first-order step is taken in ``A``.
            data, penalty, _ = core.dense()
            # Inverse of ``StackedRows.turn`` (moves intercepts only), then mapped into ``core``.
            back = 2.0 * np.eye(self.layout.n_coefficients) - _stacked(mode).turn
            if core.turn is not None:
                back = np.linalg.solve(core.given(np.eye(len(data))).T[1:, 1:], back)
            own = near.solved.solve_terminal(back.T @ (data + penalty)[1:, 1:])
            core = replace(core, bread=scipy.linalg.block_diag(0.0, back @ own))
        return Finished.measured(self, mode, clusters, its, near.lambdas, searched, core)

    def predictors(self, design: StackedRows) -> Iterator[LinkRows]:
        """Yield one ``cluster_finish.Predictor`` per parameter, aligned to public intercepts."""
        for k, (state, its) in enumerate(zip(self.layout.predictors, self.compiled, strict=True)):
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
                average=design.averages[k],
                curvature=design.own_curvature(k),
                marks=level_groups(state, {**specs, **crossed}),
                weight=design.weight(k),
                constant=own,
            )

    def mode(self, near: LssFit) -> Mode:
        """Build the joint ``Mode`` across all parameters at ``near``."""
        fit, penalty = near.solved, self.layout.penalty_matrix(near.lambdas)
        assert fit.eta is not None and fit.theta is not None
        links = [state.link for state in self.layout.predictors]
        value = self.family.evaluate_natural(self.y, fit.theta, self._whole, derivative_order=2)
        moved = transform_natural_derivatives(value, fit.eta, links)
        rows = self.family, self._whole, moved, fit.theta, fit.eta, links
        beta = np.asarray(fit.coefficients)
        sums = moved.score_eta, cluster_curvature(*rows)
        tilt = np.zeros(len(beta))
        tilt[list(near.layout.held)] = -near.layout.tilt_slopes(beta)
        beside = self._session.pass_factors(), tilt, fit.solve_terminal
        return stacked_mode(self.layout, *sums, beta, penalty, *beside)

    def unseen(self, mode: Mode) -> NDArray[np.bool_]:
        """Flag columns of curves without variation, scaled by each parameter's mean curvature."""
        unit, stacked = np.ones(len(mode.spread)), _stacked(mode)
        for k, state in enumerate(self.layout.predictors):
            at, total = state.coefficient_slice, float(np.sum(stacked.own_curvature(k)))
            unit[1 + at.start : 1 + at.stop] = total / float(self.plan.weights.likelihood_count)
        return unseen_columns(mode.spread, self._sizes, unit)

    def inside(self, clusters: Clusters) -> NDArray[np.bool_]:
        """Return an all-false mask because ``refuse_unsupported`` rejects single-cluster levels."""
        return np.zeros(1 + self.layout.n_coefficients, dtype=np.bool_)

    def reml_dispersion(self, start: Start, mode: Mode) -> float:
        """Return ``1.0`` (``mode.phi``) because the distributional likelihood is complete."""
        return mode.phi


def _toward(fit: DenseSolverResult, penalty: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``fit``'s coefficients one Newton step towards ``penalty``, without rereading rows."""
    pull = penalty - fit.penalty
    whole, target = fit.terminal_penalized_curvature + pull, pull @ fit.coefficients
    # A Cholesky factor costs a tenth of the eigenvalues that columns repeating each other need.
    *_, step, apart, _, _, failed = _posvx(whole, target)
    if failed or apart < _APART:
        return fit.coefficients - _inverse(whole) @ target
    return fit.coefficients - step.ravel()


def _stacked(mode: Mode) -> StackedRows:
    """Return the full ``StackedRows`` of ``mode`` covering every term."""
    assert isinstance(mode.design, StackedRows)
    return mode.design.whole or mode.design


# ── the search ────────────────────────────────────────────────────────────────


def search_shared_noise(
    family: DistributionalFamily,
    layout: StackedLayout,
    compiled: Sequence[CompiledPredictor],
    y: NDArray,
    plan: FamilyLikelihoodPlan,
    clusters: Clusters,
    best: DistributionalEFSResult,
    *,
    config: DenseSolverConfig,
    chunk_size: ChunkSize | None,
) -> tuple[DistributionalEFSResult, Searched]:
    """Adjust REML result ``best`` to cluster-implied smoothing and return ``(result, Searched)``.

    Non-first parameters whose role lies in ``_LIMITED_ROLES`` (size, precision, shape, tail or
    power, excluding any parameter named ``scale`` and multi-class or composition families), plus
    zero-part parameters when expected information is unavailable, are bounded below by their REML
    smoothing parameters (``Start.limited``) to stop curves diverging towards a flat boundary. If
    the terminal fit cannot be closed, returns ``best`` marked unconverged with ``settled=False``.
    """
    if not best.terminal_fit.converged:
        return best, Searched(0, False)
    rows = LssRows(family, layout, compiled, y, plan, config, chunk_size, best.config.outer)
    unknown = expected_information_provider(family, plan) is None
    roles = _LIMITED_ROLES | ({"zero"} if unknown else set())
    limited = [
        state.name
        for parameter, state in zip(family.parameters[1:], layout.predictors[1:], strict=True)
        if parameter.role in roles and parameter.name != "scale" and not labelled(family)
    ]
    start = Start(
        best.lambdas,
        LssFit.of(layout, best),
        _estimated(layout),
        best.converged,
        limited={part.name for part in layout.penalties if part.name.split(":")[0] in limited},
        ends={name: (best.config.lower(name), best.config.upper(name)) for name in best.lambdas},
    )
    found = settle(rows, start, clusters)
    if found is None:
        return best, Searched(0, None)
    last = found.fit
    try:
        last = last if last.ended is not None else rows.closed(found.lambdas, last)
    except NoFitError:
        kept = replace(best, converged=False, convergence_reason=_ended(best, False))
        return kept, Searched(found.steps, False)
    assert last.ended is not None  # a closed fit carries its result
    return _adopted(best, last.ended, found.settled), Searched(found.steps, found.settled, last)


@dataclass(frozen=True)
class Searched:
    """Summary of ``search_shared_noise``: refit count, settlement status and closed ``LssFit``.

    ``settled`` is ``None`` when no smoothing parameter is estimated.
    """

    steps: int = 0
    settled: bool | None = None
    last: LssFit | None = None


def _ended(best: DistributionalEFSResult, settled: bool) -> str:
    """Return the smoothing convergence reason, keeping REML's reason if REML did not converge."""
    if not best.converged:
        return best.convergence_reason
    return "shared_noise_settled" if settled else "shared_noise_unsettled"


def _adopted(
    best: DistributionalEFSResult, closed: DistributionalEFSResult, settled: bool
) -> DistributionalEFSResult:
    """Replace ``best``'s terminal fit and smoothing with ``closed`` after cluster search.

    Clears REML-specific derivative, Hessian and bound certificates that do not describe the
    cluster-adjusted smoothing point.
    """
    before = () if closed is best else best.coefficient_fits
    return replace(
        best,
        lambdas=closed.lambdas,
        objective=closed.objective,
        converged=best.converged and settled,
        convergence_reason=_ended(best, settled),
        coefficient_fits=(*before, *closed.coefficient_fits),
        terminal_fit_index=len(before) + closed.terminal_fit_index,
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
    searched: Searched,
) -> JointNoise:
    """Build the persisted ``JointNoise`` for ``fit``, reusing ``searched`` when already measured.

    When ``searched.settled`` is ``None`` (fixed smoothing), no smoothing-estimation allowance is
    added to ``JointNoise.errors``.
    """
    rows = LssRows(family, layout, compiled, y, plan, fit.config, None)
    last, settled = searched.last, searched.settled
    if last is None or last.finished is None:
        last = LssFit(fit, layout, lambdas)
        last = replace(last, finished=rows.finished(last, clusters, settled is not None))
    whole = last.finished
    assert whole is not None
    design, steps = _stacked(whole.mode), searched.steps
    tests, errors, scatter, root, _ = whole.covariances
    turn = _to_public(layout, design)
    parameters = tuple(
        shared_noise_of(whole, its, column, horizon, steps) for its in rows.predictors(design)
    )
    places = tuple(
        (state.coefficient_slice, state.intercept_index is not None) for state in layout.predictors
    )
    silent = np.concatenate([OwnNoise(*its).silent for its in zip(parameters, *zip(*places))])
    tests, scatter = (_frozen(turn @ each[1:, 1:] @ turn.T) for each in (tests, scatter))
    return JointNoise(
        column=column,
        horizon=horizon,
        labels=clusters.count,
        errors=_turned(errors[1:, 1:], turn, silent),
        tests=tests,
        scatter=scatter,
        parameters=parameters,
        places=places,
        steps=steps,
        settled=settled,
        root=None if root is None else _frozen(turn @ root[1:]),
    )


def _to_public(layout: StackedLayout, design: StackedRows) -> NDArray[np.float64]:
    """Map centred-intercept mode coefficients to public layout coordinates.

    Projects out unestimated directions recorded in ``layout.informed`` to match the model's
    published covariance.
    """
    turn = np.array(design.turn)
    if layout.informed is not None:
        at, holds, _ = layout.informed
        turn[at] = holds @ turn[at]
    return turn


def _turned(
    covariance: NDArray[np.float64], turn: NDArray[np.float64], silent: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Return positive semidefinite ``turn @ covariance @ turn.T`` via a square-root factor.

    Transforming via an equilibrated symmetric square root keeps zero-variance directions (such as
    single-cluster directions) nonnegative instead of leaving negative rounding noise. Rows flagged
    in ``silent`` whose norm sits at rounding scale are zeroed exactly.
    """
    size = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    unit = np.where(size > 0.0, size, 1.0)
    values, axes = np.linalg.eigh(covariance / unit / unit[:, None])
    root = turn @ (size[:, None] * axes * np.sqrt(np.maximum(values, 0.0)))
    trace = np.sqrt(len(turn) * np.finfo(np.float64).eps) * (np.abs(turn) @ size)
    root[silent & (np.linalg.norm(root, axis=1) <= trace)] = 0.0
    found = root @ root.T
    found.setflags(write=False)
    return found
