"""Where a fit puts its change points: the search, the report of each, and SuperGLM's fits.

``place`` searches for either engine, through the fits it is handed (``Fits``). Those of
SuperLSS are in ``distributional/solver/change_points.py``.
"""

from __future__ import annotations

import copy
import itertools
import logging
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import cached_property, partial
from operator import attrgetter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm._utils import weighted_row_sum
from superglm._warn import quiet_warnings, warn_caller
from superglm.distributions import scale_is_known
from superglm.dm_builder import _REBUILDS
from superglm.features._change_point_rows import (
    Combinations,
    Nesting,
    Positions,
    _binding,
    _span,
    always_level,
    candidates,
    change_point_rows,
    change_points_of,
    combinations,
    interaction_ends,
    keeps_typed_rows,
    kinds_at,
    nesting,
    rows_at,
    searched,
    stretch,
    stretches_to_find,
    together,
    where_it_asks_nothing,
    without_always_level,
)
from superglm.features._change_point_text import (
    _amount,
    _joined,
    figures_apart,
    throughout,
    wording,
)
from superglm.features._reach import attach_reaching_rows
from superglm.features._spline_ranges import constraint_null_space
from superglm.features._spline_subclass_ops import _shown_and_held
from superglm.features.change_point import (
    CUTOFF,
    JUMP_CUTOFF,
    BetterEnd,
    ChangePoint,
    Found,
    FoundChangePoint,
    HeldLevel,
    Measure,
    Placement,
    Reference,
    Wording,
)
from superglm.features.constraint import ConstraintRules, _fmt, reaches_interactions, rules_of
from superglm.features.missing import rows_at as rows_at_blanks
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.points import columns, to_find, with_places, yet_to_find
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
from superglm.links import stabilize_eta
from superglm.model.fit_state import configured_lambda2
from superglm.model.reml_setup import (
    collect_reml_groups,
    restore_qp_constraints,
    strip_qp_constraints,
)
from superglm.reml.penalty_algebra import build_penalty_context, build_penalty_matrix
from superglm.solvers import change_point_search
from superglm.solvers.centered_system import CenteredSystem, build_centered_system
from superglm.solvers.change_point_search import Combination, Outcome, Refit
from superglm.solvers.clip_rows import clip_rows_after, on_likelihood_rows
from superglm.solvers.constrained_qp import _is_feasible
from superglm.solvers.dispersion import model_weight_semantics
from superglm.solvers.irls_direct._fit import Settled, fit_irls_direct
from superglm.solvers.irls_direct._qp import (
    _QP_FEASIBILITY_TOL,
    _IRLSDirectQPStep,
    _solve_constrained_qp_with_cold_retry,
)
from superglm.solvers.mode_score import (
    centred_data_score,
    centred_matvec,
    centred_warm_start,
    linear_predictor,
)
from superglm.solvers.working_rows import coefficient_working_rows
from superglm.types import GroupSlice, stack_group_constraints

if TYPE_CHECKING:
    from superglm._predictor_compiler import CompiledPredictorDesign
    from superglm.features.change_point import Placements
    from superglm.solvers.pirls import PIRLSResult

logger = logging.getLogger(__name__)

# How a fit ends that is outside the rules, or has no criterion to compare.
_FAILED = frozenset({"constraint_infeasible", "link_domain_infeasible", "nonfinite_deviance"})
# The gain at which a fit's steps end, in units of the dispersion (``_Refits.stepped``).
_SMALL = 1e-3


def always_waits(*_: Any) -> bool:
    """``_change_points_wait`` of a fit that only scores a nuisance parameter."""
    return True


def search(
    model,
    base: PIRLSResult,
    y: NDArray,
    sample_weight: NDArray,
    offset: NDArray | None,
    *,
    tol: float,
    theta_open: bool = False,
    X: Any = None,
    **solver,
) -> PIRLSResult:
    """The fit to publish: the one at the change points found, or ``base``.

    ``base`` is the fit without the rules that end at change points, whose groups hold every
    other row; the groups are left with the rows of the fit returned. ``base`` is returned when
    the model declares no change point or has its places (``find_points``), when a later fit of
    the same call will search (``_change_points_wait``, told whether theta may still move), and
    when no position could be fitted. ``solver`` holds what ``base`` was solved with: its
    penalties, budget and backend. ``X`` has the columns of the jumps and kinks to find.
    """
    placements = getattr(model, "_change_points", None)
    if placements is None or placements.reports:
        return base
    base_mu = _mean(model, base, offset)
    waits = getattr(model, "_change_points_wait", None)
    if waits is not None and waits(model, y, base_mu, sample_weight, theta_open):
        return base

    refits = _Refits(model, base, base_mu, y, sample_weight, offset, tol=tol, X=X, **solver)
    smoothed = {
        model._groups[penalty.group_index].feature_name
        for penalty in refits.settings["reml_penalties"] or ()
        if penalty.lambda_policy is None or penalty.lambda_policy.mode != "fixed"
    }
    result = place(
        placements,
        model._specs,
        refits,
        scale=refits.scale,
        tolerance=tol,
        smoothed=smoothed,
    )
    if result is None:
        refits.put({})
        return base
    return result


def find_points(model, first, X, y) -> None:
    """Type the places of a model's jumps, kinks and interactions, found from its fit ``first``.

    That has no jump or kink to find, and an interaction with an end to find on the widest
    stretch on offer. Every other change point is found with them, at that fit's smoothing.
    """
    del first._change_points_wait
    search(
        first,
        first._solver_pirls_result(),
        np.asarray(y, dtype=np.float64),
        first._fit_weights,
        first._fit_offset,
        X=X,
        tol=first._tol,
        max_iter=first._max_iter,
        lambda2=getattr(first, "_reml_lambdas", None) or configured_lambda2(first),
        reml_penalties=getattr(first, "_reml_penalties", None),
        direct_solve=first._direct_solve,
    )
    model._change_points = first._change_points
    type_places(first._change_points, first._specs, model._specs)


def type_places(placements: Placements, built: Mapping[Any, Any], specs: Mapping[Any, Any]) -> None:
    """Type the places that ``placements`` found for the terms ``built`` in ``specs``."""
    reports = {report.point: report for report in placements.reports}
    if at := placements.positions:
        for name, spec in built.items():
            if change_points_of(spec):
                specs[name]._found = Found(reports, _binding(spec, rules_of(spec).at(at)))


def put_rows(
    specs: Mapping[Any, Any],
    interaction_specs: Mapping[Any, Any],
    groups: Sequence[GroupSlice],
    matrices: Sequence[Any],
    positions: Positions,
) -> None:
    """Give ``groups`` the rows their terms' change points have at ``positions``."""
    held = rows_at(specs, groups, matrices, positions)
    for at, constraints in held.items():
        groups[at].constraints = constraints
    terms = dict.fromkeys(groups[at].feature_name for at in held)
    attach_reaching_rows(
        specs, interaction_specs, groups, matrices, terms=terms, positions=positions, warn=False
    )


def with_found_columns(
    dm: DesignMatrix,
    groups: Sequence[GroupSlice],
    specs: Mapping[Any, Any],
    positions: Positions,
    X: Any,
    compiled: CompiledPredictorDesign | None,
) -> tuple[DesignMatrix, list[GroupSlice], NDArray]:
    """A design and its groups with the columns that ``positions`` places.

    Those are one for each jump and kink, and the interactions of ``compiled``, if given, that
    end at them. Beside them, the column of ``dm`` that each column is, or ``dm.p`` for those.
    """
    matrices: list[Any] = []
    placed, p, came = [], 0, [np.arange(0)]
    again = None if compiled is None else compiled.with_stretches(positions)
    moved: dict[str, Any] = {}
    if again is not None:
        moved = {g.name: (g, m) for g, m in zip(again.groups, again.design.group_matrices)}
    for old, held in zip(groups, dm.group_matrices, strict=True):
        group, matrix = moved.get(old.name, (old, held))
        if hasattr(held, "tensor_id"):
            matrix.tensor_id = held.tensor_id
        kept = matrix is held
        came.append(np.arange(old.start, old.end) if kept else np.full(group.size, dm.p))
        placed.append(replace(group, start=p, end=p + group.size))
        matrices.append(matrix)
        p += group.size
    if again is not None and any(map(reaches_interactions, specs.values())):
        design = SimpleNamespace(
            _groups=placed,
            _dm=DesignMatrix(matrices, dm.n, p),
            _specs=specs,
            _interaction_specs=again.interaction_specs,
        )
        restore_qp_constraints(design, strip_qp_constraints(placed))
    for name, spec in specs.items():
        if n := len(to_find(spec)):
            at, x = with_places(spec, positions), X.column_array(name)
            found = rows_at_blanks(at, x, lambda spec, x: columns(spec, x)[:, -n:], -n)
            block = GroupSlice(f"{name}:found", p, p + n, penalized=False)
            placed.append(replace(block, feature_name=name, subgroup_type="found"))
            matrices.append(DenseGroupMatrix(found))
            came.append(np.full(n, dm.p))
            p += n
    return DesignMatrix(matrices, dm.n, p), placed, np.concatenate(came)


class Fits(Protocol):
    """An engine's fits of one model with its change points placed, all at one smoothing.

    A ``Refit``'s rise is from one fit common to them all. ``result`` is what it ended at,
    which ``deviance`` and ``criterion`` read, and ``publish`` returns complete. ``measure``
    is ``FoundChangePoint.measure``.
    """

    measure: Measure

    def at(self, positions: Positions) -> Refit: ...
    def unheld(self, name: Any) -> Fits: ...
    def result(self, refit: Refit) -> Any: ...
    def publish(self, positions: Positions, refit: Refit) -> Any: ...
    def deviance(self, result: Any, /) -> float: ...
    def criterion(self, positions: Positions, result: Any, /) -> float: ...
    def changes_nothing(self) -> bool: ...


class _Sought(NamedTuple):
    """The change points of a model's built terms, and the positions a fit tries them at.

    ``on`` holds the terms each is on, by name, ``kinds`` what their curves have there, and
    ``side`` where its stronger rule is; a jump or a kink takes the best fit.
    ``places`` holds each change point's candidate positions, lowest first; ``blocks`` maps
    each tuple of coupled change-point indices to its valid index tuples in ``places``.
    """

    terms: dict[Any, Any]
    on: dict[ChangePoint, dict[Any, Any]]
    kinds: dict[ChangePoint, set[str]]
    side: dict[ChangePoint, Nesting]
    possible: dict[Any, Combinations]
    places: dict[ChangePoint, tuple]
    blocks: dict[tuple[int, ...], list[Combination]]

    def at(self, combination: Combination) -> dict[ChangePoint, Any]:
        """Map an index-space ``combination`` back to each change point's candidate position."""
        return {p: self.places[p][int(i)] for p, i in zip(self.places, combination)}


def _sought(specs: Mapping[Any, Any]) -> _Sought:
    terms = {name: spec for name, spec in specs.items() if change_points_of(spec)}
    tried = searched(terms)
    on = {
        point: {n: spec for n, spec in terms.items() if point in change_points_of(spec)}
        for point in tried
    }
    kinds = {p: {kind for spec in x.values() for kind in kinds_at(spec, p)} for p, x in on.items()}
    possible = {name: combinations(spec, tried) for name, spec in terms.items()}
    number = {point: i for i, point in enumerate(tried)}
    blocks = {
        tuple(number[point] for point in choices[0]): [
            tuple(float(tried[point].index(at)) for point, at in positions.items())
            for positions in choices
        ]
        for choices in together({n: term.placeable for n, term in possible.items()}).values()
    }
    return _Sought(
        terms,
        on,
        kinds,
        {
            point: "free"
            if kinds[point] & {"jump", "kink", "break"}
            else nesting(
                [
                    rules
                    for x in specs.values()
                    for rules in (rules_of(x), interaction_ends(x))
                    if any(point in rule.stretch for rule in rules)
                ],
                point,
            )
            for point, specs in on.items()
        },
        possible,
        tried,
        blocks,
    )


def place(
    placements: Placements,
    specs: Mapping[Any, Any],
    refits: Fits,
    *,
    scale: float,
    tolerance: float,
    smoothed: Collection[Any],
) -> Any:
    """The fit at the change points found in the built ``specs``, or None where none was fitted.

    Says in ``placements`` where each landed. ``scale`` is the dispersion, and ``smoothed``
    names the terms whose smoothing the fit chose.
    """
    sought = _sought(specs)
    terms = sought.terms
    points = list(sought.on.items())
    held = {name: always_level(spec) for name, spec in terms.items()}

    def length(point: ChangePoint, spec: Any) -> Callable[[Combination], float]:
        at = stretch(spec, point)
        return lambda combination: at(sought.at(combination))

    def unasked(combination: Combination, i: int) -> Refit:
        point, on = points[i]
        if sought.kinds[point]:
            return Refit("failed")  # no cost is said where an interaction ends too
        positions, fits = sought.at(combination), refits
        for name in on:
            fits = fits.unheld(name) if held[name] else fits
        first = next(iter(on.values()))
        return fits.at({**positions, point: where_it_asks_nothing(first, point, positions)})

    def left_out_end(i: int, chosen: Combination, unit: float) -> BetterEnd | None:
        """The end of the range that ``within=`` leaves out, where it fits better than ``chosen``."""
        point, on = points[i]
        spec = next(iter(on.values()))
        every, inside = candidates(spec), candidates(spec, point)
        at = {x: {**sought.at(chosen), point: x} for x in (every[0], every[-1]) if x not in inside}
        fits = {x: refits.at(positions) for x, positions in at.items()}
        rises = {x: fit.rise for x, fit in fits.items() if fit.state != "failed"}
        end = min(rises, key=rises.__getitem__, default=None)
        better = 0.0 if end is None else (outcome.refits[chosen].rise - rises[end]) / unit
        if better <= CUTOFF:
            return None
        return BetterEnd(end, better, _each(on, lambda spec: throughout(spec, point, at[end])))

    with quiet_warnings():  # a fit that is compared and dropped says nothing of its own
        outcome = change_point_search.search(
            sought.blocks,
            lambda combination: refits.at(sought.at(combination)),
            stretches={
                i: length(point, next(iter(on.values())))
                for i, (point, on) in enumerate(points)
                if sought.side[point] != "free"
            },
            unasked=unasked,
            cutoff=CUTOFF,
            scale=scale,
            tolerance=tolerance,
        )
        better_ends = {
            point: None
            if outcome.chosen is None or sought.side[point] != "free" or sought.kinds[point]
            else left_out_end(i, outcome.chosen, scale if outcome.scaled else 1.0)
            for i, point in enumerate(sought.on)
        }

    if outcome.chosen is None or outcome.reference is None:
        for unmet in filter(None, (getattr(spec, "_unmet", None) for spec in terms.values())):
            raise ValueError(f"{unmet}; no candidate change-point position meets the rules either")
        for point, report in _reports(sought, outcome, scale, refits, fits={}).items():
            placements.move(point, Placement("not_found", None, report))
        warn_nothing_fitted(terms)
        return None

    positions = sought.at(outcome.chosen)
    for point, position in positions.items():
        placements.move(point, Placement("placed", position))
    fits = {c: refits.result(r) for c, r in outcome.refits.items() if r.state != "failed"}
    result = fits[outcome.chosen] = refits.publish(positions, outcome.refits[outcome.chosen])
    reports = _reports(
        sought,
        outcome,
        scale,
        refits,
        fits=fits,
        # a fit that is held level at every position is under some of the rules already
        changes_nothing=not any(held.values())
        and not any(sought.kinds.values())
        and all(keeps_typed_rows(spec, positions) for spec in terms.values())
        and refits.changes_nothing(),
    )
    for point, on in points:
        report = replace(reports[point], better_end=better_ends[point])
        if any(name in smoothed and not held[name] for name in on):
            _warn_left_out_end(on, report)
        placements.move(point, Placement("found", positions[point], report))
    return result


def _each(on: Mapping[Any, Any], say: Callable[[Any], str | None]) -> str | None:
    """What ``say`` says of the terms ``on``: once where they agree, or each with its name."""
    said = {name: words for name, spec in on.items() if (words := say(spec)) is not None}
    if len(said) == len(on) and len(set(said.values())) == 1:
        return next(iter(said.values()))
    return _joined(f"{words} ({name})" for name, words in said.items()) if said else None


def _mean(model, result: PIRLSResult, offset: NDArray | None) -> NDArray:
    from superglm._family_link import working_mean

    eta = stabilize_eta(linear_predictor(model._dm, result, offset), model._link)
    return working_mean(model._distribution, model._link, eta)


class _Refits:
    """The fits of a model with its change points placed: one smoothing, all from ``base``."""

    measure: Measure = "deviance"

    def __init__(
        self,
        model,
        base: PIRLSResult,
        base_mu: NDArray,
        y: NDArray,
        sample_weight: NDArray,
        offset: NDArray | None,
        *,
        tol: float,
        lambda2,
        reml_penalties=None,
        X: Any = None,
        **solver,
    ) -> None:
        self.settings = {"tol": tol, "lambda2": lambda2, "reml_penalties": reml_penalties, **solver}
        self.settings["X"] = self.X = X
        self.model, self.base, self.base_mu = model, base, base_mu
        self.y, self.weights, self.offset = y, sample_weight, offset
        self.scale = 1.0 if scale_is_known(model._distribution) else float(base.phi)
        dm, groups = model._dm, model._groups
        self.penalty = build_penalty_matrix(
            dm.group_matrices, groups, lambda2, dm.p, reml_penalties=reml_penalties
        )
        self.solve = partial(
            fit_irls_direct,
            X=dm,
            y=y,
            weights=sample_weight,
            family=model._distribution,
            link=model._link,
            groups=groups,
            lambda2=lambda2,
            offset=offset,
            tol=min(tol, 1e-10),
            convergence="deviance",
            reml_penalties=reml_penalties,
            separation="record",
            weight_semantics=model_weight_semantics(model),
            _published=True,
            **solver,
        )

    def put(self, positions: Positions) -> None:
        """Give the groups their rows at ``positions``."""
        model = self.model
        matrices = model._dm.group_matrices
        put_rows(model._specs, model._interaction_specs, model._groups, matrices, positions)

    def at(self, positions: Positions, *, in_full: bool = False) -> Refit:
        """The fit at ``positions``, by steps or the solver, and what it takes to publish it."""
        end = Settled()
        try:
            fits = self.with_points(positions)
            fits.put(positions)
            if not in_full and (refit := fits.stepped(self)) is not None:
                return refit
            result, *_ = fits.solve(
                **_start(fits.base),
                compute_rank_info=False,
                _compute_fit_statistics=False,
                _compute_reml_geometry=False,
                _settled=end,
            )
        except ValueError as why:  # LinAlgError is one
            logger.info("no fit with change points at %s: %s", list(positions.values()), why)
            return Refit("failed")
        rise = fits.rise(result)
        if result.termination_reason in _FAILED or not math.isfinite(rise):
            return Refit("failed")
        return Refit("converged" if result.converged else "not_converged", rise, end)

    def scored(self, eta: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """The mean, weight and working residual of every row at the predictor ``eta``."""
        from superglm._family_link import working_mean

        family, link = self.model._distribution, self.model._link
        eta = stabilize_eta(eta, link)
        mu = working_mean(family, link, eta)
        rows = coefficient_working_rows(
            distribution=family,
            link=link,
            y=self.y,
            mu=mu,
            eta=eta,
            sample_weight=self.weights,
            prefer_observed=False,
        )
        return mu, rows.weights, rows.response - eta

    @cached_property
    def held(self) -> tuple[NDArray, NDArray, NDArray, CenteredSystem]:
        """What every place starts from at ``base``: predictor, weights, residual and system."""
        dm = self.model._dm
        eta = linear_predictor(dm, self.base, self.offset)
        _, w, residual = self.scored(eta)
        system = build_centered_system(dm=dm, W=w, z_off=residual, penalty=self.penalty)
        return eta, w, residual, system

    def stepped(self, shared: _Refits) -> Refit | None:
        """The fit by Newton steps that keep the Hessian of ``shared``, or None where they stall.

        The modified Newton method (Kelley 1995, section 5.4). An interaction's columns are its
        own at a place, and so is the Hessian, at the weights of ``shared``. ``gain`` is a step's
        square in the Hessian's norm, what it takes off a quadratic criterion. They end at a small
        one, whose criterion is read off the quadratic, and stall at one over a quarter of the one
        before.
        """
        base, model, dm, penalty = self.base, self.model, self.model._dm, self.penalty
        if not base.converged or on_likelihood_rows(base) or base.direct_backend == "structured":
            return None
        outside = pair_of(model._distribution, model._link).boundary_violation
        eta, w, residual, system = shared.held
        n_shared = len(shared.model._dm.group_matrices)
        new = [z for block in dm.group_matrices[n_shared:] for z in block.M.T]
        moved = any(map(stretches_to_find, model._specs.values()))
        if moved:  # the first step is to the working response there, from a predictor not there
            start, new = linear_predictor(dm, base, self.offset), []
            eta, residual = start, residual + eta - start
            system = build_centered_system(dm=dm, W=w, z_off=residual, penalty=penalty)
        rows, p = w * residual, len(system.mean_x)
        mean = np.append(system.mean_x, [w @ z / system.sum_w for z in new])
        score = np.append(system.rhs, [(z - m) @ rows for z, m in zip(new, mean[p:])])
        gram = np.pad(system.data_gram, (0, len(new)))
        for j, z in enumerate(new, p):
            gram[j] = gram[:, j] = centred_data_score(dm, w * z, mean)
        hessian = gram + penalty
        qp = _IRLSDirectQPStep(model._groups, dm.p, model._distribution, model._link)
        beta, intercept, mu, active, gain = base.beta, base.intercept, self.base_mu, None, math.inf
        while True:
            try:
                end = _solve_constrained_qp_with_cold_retry(
                    hessian,
                    gram @ beta + score,
                    qp.A_all,
                    qp.b_all,
                    active,
                    structure=qp.qp_structure,
                )
            except ValueError:  # no point meets the rows
                return None
            step, shift, last = end.beta - beta, rows.sum() / system.sum_w, gain
            fall = (2.0 * score - gram @ step) @ step + shift * rows.sum()
            gain = step @ hessian @ step + shift * rows.sum()
            if not (end.converged and gain < last / 4.0):
                return None
            beta, active = end.beta, end.active_set
            intercept = intercept + shift - mean @ step
            ended = gain <= _SMALL * self.scale
            if outside is not None or not ended:
                eta = eta + centred_matvec(dm, step, mean) + shift
            if outside is not None and outside(eta, self.weights):
                return None
            if ended:
                break
            mu, weights, residual = self.scored(eta)
            rows = weights * residual
            score = centred_data_score(dm, rows, mean)
        unit = model._distribution.deviance_unit
        deviance = weighted_row_sum(self.weights, unit, self.y, mu) - fall
        rise = deviance - base.deviance + (beta - base.beta) @ penalty @ (beta + base.beta)
        base = replace(base, centred_intercept=None, state_center=None)
        result = replace(base, beta=beta, intercept=float(intercept), deviance=float(deviance))
        return Refit("converged", float(rise), Settled(result, active, True))

    def with_points(self, positions: Positions) -> _Refits:
        """These fits with the columns that ``positions`` places."""
        model = copy.copy(self.model)
        if not any(map(yet_to_find, model._specs.values())):
            return self
        dm, groups, compiled = model._dm, model._groups, getattr(model, "_compiled", None)
        model._dm, model._groups, came = with_found_columns(
            dm, groups, model._specs, positions, self.X, compiled
        )
        return self._on(model, np.append(self.base.beta, 0.0)[came])

    def unheld(self, name: Any) -> _Refits:
        """These fits with the curve of ``name`` level only where a rule holds it at a position."""
        model = copy.copy(self.model)
        spec = without_always_level(model._specs[name])
        model._specs = {**model._specs, name: spec}
        model._dm, model._groups, moved = on_wider_basis(model._dm, model._groups, name, spec)
        return self._on(model, moved(self.base.beta))

    def _on(self, model: Any, start: NDArray) -> _Refits:
        """These fits on the design of ``model``, from ``start``."""
        settings = dict(self.settings)
        if settings["reml_penalties"] is not None:
            matrices = list(model._dm.group_matrices)
            penalised = collect_reml_groups(model._groups, matrices)
            settings["reml_penalties"], *_ = build_penalty_context(matrices, penalised)
        base = replace(self.base, beta=start, centred_intercept=None, state_center=None)
        return _Refits(model, base, self.base_mu, self.y, self.weights, self.offset, **settings)

    def result(self, refit: Refit) -> PIRLSResult:
        return refit.fit.result

    def publish(self, positions: Positions, refit: Refit) -> PIRLSResult:
        """The solver's fit at ``positions``, with every statistic.

        One with a place to find is fitted again (``find_points``), and needs none.
        """
        if any(map(yet_to_find, self.model._specs.values())):
            return refit.fit.result
        end = self.at(positions, in_full=True).fit or refit.fit
        result, *_ = self.solve(**_start(end.result), _settled=end)
        return result

    def rise(self, result: PIRLSResult) -> float:
        """The criterion of ``result`` less that of ``base``, summed and not subtracted."""
        base, family = self.base, self.model._distribution
        if on_likelihood_rows(result) or on_likelihood_rows(base):
            # this deviance is not a sum over the rows of the family's own
            moved = result.deviance - base.deviance
        else:
            unit = family.deviance_unit
            moved = weighted_row_sum(
                self.weights,
                lambda y, mu, base_mu: unit(y, mu) - unit(y, base_mu),
                self.y,
                _mean(self.model, result, self.offset),
                self.base_mu,
            )
        return float(moved + (result.beta - base.beta) @ self.penalty @ (result.beta + base.beta))

    def deviance(self, result: PIRLSResult) -> float:
        return result.deviance

    def criterion(self, positions: Positions, result: PIRLSResult) -> float:
        penalty = self.with_points(positions).penalty
        return float(result.deviance + result.beta @ penalty @ result.beta)

    def changes_nothing(self) -> bool:
        """Whether the base fit meets the rows the groups hold."""
        A, b, _ = stack_group_constraints(self.model._groups, self.model._dm.p)
        return _is_feasible(A, self.base.beta, b, _QP_FEASIBILITY_TOL)


def on_wider_basis(
    dm: DesignMatrix, groups: Sequence[GroupSlice], name: Any, spec: Any
) -> tuple[DesignMatrix, list[GroupSlice], Callable[[NDArray], NDArray]]:
    """A design and its groups with the curve of ``name`` on the basis of ``spec``.

    Beside them, what takes coefficients of the design to the same curves on that one.
    """
    at = next(
        i for i, g in enumerate(groups) if g.feature_name == name and g.monotone_engine == "qp"
    )
    held: Any = dm.group_matrices[at]
    sl = groups[at].sl
    free = _on_the_basis_of(held, spec)
    wider = free.shape[1] - held.shape[1]
    matrices = [*dm.group_matrices[:at], free, *dm.group_matrices[at + 1 :]]

    def moved(beta: NDArray) -> NDArray:
        curve, *_ = np.linalg.lstsq(free.R_inv, held.R_inv @ beta[sl])
        return np.concatenate([beta[: sl.start], curve, beta[sl.stop :]])

    placed = [
        replace(g, start=g.start + wider * (i > at), end=g.end + wider * (i >= at))
        for i, g in enumerate(groups)
    ]
    return DesignMatrix(matrices, dm.n, dm.p + wider), placed, moved


def _on_the_basis_of(matrix: Any, spec: Any) -> Any:
    """The block of a ruled term, on the basis that holds the level stretches ``spec``'s does."""
    spline = getattr(spec, "_basis_spline", spec)
    basis = spline._interaction_projection  # it holds no level stretch
    storage = next(entry for entry in _REBUILDS if isinstance(matrix, entry.storage))
    free = storage.copy(matrix, basis @ constraint_null_space(spline._flat_rows @ basis))
    free.projection = free.R_inv
    if matrix.omega is not None:
        free.omega = spline._build_penalty()
    if matrix.omega_components is not None:
        free.omega_components = [
            (suffix, spline._build_penalty_for_order(order))
            for (suffix, _), order in zip(matrix.omega_components, spline._m_orders, strict=True)
        ]
        free.component_types, free.lambda_policies = matrix.component_types, matrix.lambda_policies
    return free


def _start(result: PIRLSResult) -> dict[str, Any]:
    """Where a solve starts, at the coefficients of a fit of the same design."""
    return {
        "beta_init": result.beta,
        "intercept_init": float(result.intercept),
        "_centred_init": centred_warm_start(result),
        "_clip_rows": clip_rows_after(result),
    }


def _reports(
    sought: _Sought,
    outcome: Outcome,
    dispersion: float,
    refits: Fits,
    *,
    fits: Mapping[Combination, Any],
    changes_nothing: bool = False,
) -> dict[ChangePoint, FoundChangePoint]:
    """What the search says of each change point; ``fits`` are the fits that did not fail."""
    possible = sought.possible
    found = None if outcome.chosen is None else sought.at(outcome.chosen)
    reference = None
    if outcome.reference is not None:
        best = sought.at(outcome.reference)
        with quiet_warnings():  # its design is compiled again
            criterion = refits.criterion(best, fits[outcome.reference])
        reference = Reference(best, criterion)
    named = {point: next(iter(on.items())) for point, on in sought.on.items()}
    figures = {
        point: _figures(spec, point, possible[name]) for point, (name, spec) in named.items()
    }
    reports = {}
    for i, (point, on) in enumerate(sought.on.items()):
        _, spec = named[point]

        def rules(spec: Any, positions: Positions | None, point: ChangePoint = point) -> str:
            ends = ConstraintRules(tuple(r for r in rules_of(spec) if point in r.change_points))
            text = ends.describe()
            if positions is not None:
                text = _rounded(ends.at(positions).describe(), positions, figures)
            here = (f"a {kind}" for kind in kinds_at(spec, point))
            return " & ".join(filter(None, [text, *here]))

        # One combination per position: those that hold every other change point where it was
        # found, or with nothing found, any.
        searched = (
            [c for _, c in sorted({c[i]: c for c in outcome.refits}.items())]
            if found is None
            else list(outcome.profiles[i])
        )
        at = [sought.at(c)[point] for c in searched]
        blocks = sought.blocks.items()
        ever = sorted({c[ps.index(i)] for ps, block in blocks if i in ps for c in block})
        usable = {sought.places[point][int(x)] for x in ever}
        left_out = [
            (positions, _rounded(why, positions, figures))
            for name in on
            for positions, why in possible[name].left_out
        ]
        alone = {x[point]: why for x, why in left_out if point in x}
        report = FoundChangePoint(
            point=point,
            terms=tuple(on),
            rules=_each(on, partial(rules, positions=None)) or "",
            candidates=tuple(at),
            state=tuple(outcome.refits[c].state for c in searched),
            criterion=tuple(outcome.excess.get(c) for c in searched),
            deviance=tuple(refits.deviance(fits[c]) if c in fits else None for c in searched),
            dispersion=dispersion,
            scaled=outcome.scaled,
            left_out=tuple(left_out),
            combinations=len(outcome.refits),
            possible=math.prod(map(len, sought.blocks.values())),
            unplaced=tuple((x, why) for x, why in alone.items() if x not in usable),
            outside=_outside(spec, point),
            figures=figures[point],
            places=tuple(spec._level_to_value[x] for x in at)
            if isinstance(spec, OrderedCategorical)
            else tuple(at),
            held_level=_widest(_shared_level(x, point) for x in on.values())
            if found is None
            else None,
            measure=refits.measure,
            cutoff=JUMP_CUTOFF if "jump" in sought.kinds[point] else CUTOFF,
        )
        if found is not None and outcome.chosen is not None and reference is not None:
            side, cost = sought.side[point], outcome.costs.get(i)
            nested = side != "free"
            no_stretch = nested and (cost is None or cost.at != outcome.chosen)
            every = candidates(spec)
            near = (outcome.excess.get(c, math.inf) <= report.cutoff for c in searched)
            about_as_well = list(itertools.compress(at, near))
            tied = [x for x, c in zip(at, searched) if c in outcome.tied]
            report = replace(
                report,
                position=found[point],
                rules=_each(on, partial(rules, positions=found)) or "",
                chosen_by="longest_stretch" if nested else "best_fit",
                about_as_well=tuple(about_as_well),
                reference=reference,
                cost=None if cost is None else cost.amount,
                no_stretch=no_stretch,
                located=len(at) == 1 or len(about_as_well) < len(at),
                tied=tuple(tied) if len(tied) > 1 and not nested else (),
                at_end={ever[0]: "lowest", ever[-1]: "highest"}.get(outcome.chosen[i]),
                range_end=found[point] in (every[0], every[-1]),
                changes_nothing=changes_nothing,
                held_level=_widest(_held_level(x, point, found, figures) for x in on.values()),
                others={p: x for p, x in found.items() if p != point},
                throughout=_each(on, partial(throughout, point=point, positions=found)),
                wording=_words(
                    on, point, side, found if cost is None else sought.at(cost.at), at, figures
                )
                if nested
                else None,
            )
        reports[point] = report
    return reports


def _widest(held: Iterable[HeldLevel | None]) -> HeldLevel | None:
    known = [x for x in held if x is not None]
    return max(known, key=lambda x: x.hi - x.lo) if known else None


def _words(
    on: Mapping[Any, Any],
    point: ChangePoint,
    side: Nesting,
    positions: Positions,
    searched: list,
    figures: Mapping[ChangePoint, int | None],
) -> Wording:
    """The words for a nested ``point`` of the terms ``on`` whose cost is read at ``positions``."""

    ends_too = any(kinds_at(spec, point) for spec in on.values())

    def words(spec: Any) -> Wording:
        words = wording(spec, point, side, positions)
        asks_nothing = where_it_asks_nothing(spec, point, positions) in searched
        return words._replace(
            requirement=None if asks_nothing else words.requirement,
            shortest=words.shortest and _rounded(words.shortest, positions, figures),
            alternative=None if ends_too else words.alternative,
        )

    each = {name: words(spec) for name, spec in on.items()}
    return Wording._make(_each(each, attrgetter(field)) for field in Wording._fields)


def _figures(spec: Any, point: ChangePoint, possible: Combinations) -> int | None:
    """How many significant figures the positions of ``point`` print with; None for levels."""
    if isinstance(spec, OrderedCategorical):
        return None
    tried = [*possible.placeable, *(positions for positions, _ in possible.left_out)]
    return figures_apart(positions[point] for positions in tried if point in positions)


def _rounded(text: str, positions: Positions, figures: Mapping[ChangePoint, int | None]) -> str:
    """``text`` with the positions it gives in full rounded as a reader sees them."""
    for point, position in positions.items():
        if (n := figures[point]) is not None:
            text = text.replace(_fmt(position), _fmt(float(f"{position:.{n}g}")))
    return text


def _outside(spec: Any, point: ChangePoint) -> tuple[tuple, tuple]:
    """The positions of the term that ``within=`` leaves out, below it and above it."""
    inside, every = candidates(spec, point), candidates(spec, point, whole=True)
    first, last = every.index(inside[0]), every.index(inside[-1])
    return every[:first], every[last + 1 :]


def _held_level(
    spec: Any, point: ChangePoint, positions: Positions, figures: Mapping[ChangePoint, int | None]
) -> HeldLevel | None:
    """Where the curve is held level on more than a rule ending at ``point`` says, or None."""
    end = positions[point]
    if isinstance(spec, OrderedCategorical):
        end = spec._stretch_end_value(end)
    for wide in change_point_rows(spec, positions).widened:
        if any(end in rule.stretch for rule in wide.rules):
            said = _rounded(wide.said, positions, figures)
            return HeldLevel(float(wide.lo), float(wide.hi), said, wide.held, wide.reason)
    return None


def _shared_level(spec: Any, point: ChangePoint) -> HeldLevel | None:
    """The level stretch at ``point`` that every position has, so a fit with none keeps, or None."""
    curve = getattr(spec, "_basis_spline", spec)
    for rule in always_level(spec, point):
        lo, hi = _span(curve, rule)
        shown, held = _shown_and_held(curve, rule, lo, hi)
        return HeldLevel(lo, hi, shown.describe(), held, "every position holds it level there")
    return None


def warn_nothing_fitted(terms: Mapping[Any, Any]) -> None:
    """Say which rules the fit leaves out, no position of their change points having a fit."""
    from superglm.distributional.predictor import ShapeConstraintIgnoredWarning

    for name, spec in terms.items():
        rules = ConstraintRules(tuple(r for r in rules_of(spec) if r.change_points))
        points = change_points_of(spec)
        which = "change point" if len(points) == 1 else "change points"
        kinds = (f"its {kind}" for point in points for kind in kinds_at(spec, point))
        out = _joined(filter(None, [rules.describe(), *kinds]))
        shared = [_shared_level(spec, point) for point in points]
        level = " and ".join(dict.fromkeys(wide.held for wide in shared if wide is not None))
        kept = f", but holds the curve level on {level}, as every position does" if level else ""
        warn_caller(
            f"no position of the {which} on {name!r} could be fitted, so this fit leaves out "
            f"{out}{kept}; relax the rules, or type a position",
            ShapeConstraintIgnoredWarning,
        )


def _warn_left_out_end(names: Iterable[Any], report: FoundChangePoint) -> None:
    """Say that ``within=`` leaves out the end of the range where the rules would cost nothing.

    The smoothing, chosen without them, can be too strong for any curve they allow, and take the
    input's effect away.
    """
    end, words = report.better_end, report.wording
    costs = report.cost if words is not None and words.requirement is not None else None
    better = costs if end is None else end.by
    if better is not None and better > report.cutoff:
        warn_caller(
            f"feature {_joined(map(repr, names))}: the fit is better by {_amount(better)} with its change point at "
            f"the end of the range, which {report.point!r} leaves out. The smoothing is chosen "
            "without the rules that end there, and can leave the input little or no effect "
            "under them; widen within=, or drop those rules"
        )


def reports(model) -> tuple[FoundChangePoint, ...]:
    """What ``model``'s fit found for each change point (``SuperGLM.change_points``)."""
    from superglm.model.report_ops import shape_repaired_feature_names

    placements = getattr(model, "_change_points", None)
    if placements is None:
        return ()
    edited = getattr(model, "_editor_inference_stale", False)
    if not (edited or shape_repaired_feature_names(model)):
        return placements.reports
    return tuple(replace(report, edited_after_fit=True) for report in placements.reports)


def find(model, point: ChangePoint) -> FoundChangePoint:
    """What ``model``'s fit found for ``point`` (``SuperGLM.change_point``)."""
    placements = getattr(model, "_change_points", None)
    if point not in (placements or [p for s in model._specs.values() for p in change_points_of(s)]):
        raise KeyError("this change point is not in the model's terms")
    if placements is None:
        raise RuntimeError("fit the model first")
    if placements[point].status == "not_searched":
        raise RuntimeError(
            "fit_path() does not search a change point; refit with fit() or fit_reml()"
        )
    return next(report for report in reports(model) if report.point == point)
