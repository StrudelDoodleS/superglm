"""Where a SuperGLM fit puts its change points: the search, and the report of each."""

from __future__ import annotations

import copy
import itertools
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from superglm._utils import weighted_row_sum
from superglm._warn import quiet_warnings, warn_caller
from superglm.distributions import clip_mu, scale_is_known
from superglm.dm_builder import _REBUILDS
from superglm.features._change_point_rows import (
    Combinations,
    Nesting,
    Positions,
    _span,
    always_level,
    candidates,
    change_point_rows,
    combinations,
    keeps_typed_rows,
    nesting,
    rows_at,
    stretch,
    where_it_asks_nothing,
    without_always_level,
)
from superglm.features._change_point_text import _amount, figures_apart, throughout, wording
from superglm.features._spline_ranges import constraint_null_space
from superglm.features._spline_subclass_ops import _shown_and_held
from superglm.features.change_point import (
    CUTOFF,
    BetterEnd,
    ChangePoint,
    FoundChangePoint,
    HeldLevel,
    Placement,
    Reference,
    Wording,
)
from superglm.features.constraint import ConstraintRules, _fmt, rules_of
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.group_matrix import DesignMatrix
from superglm.links import stabilize_eta
from superglm.model.reml_setup import collect_reml_groups
from superglm.reml.penalty_algebra import build_penalty_context, build_penalty_matrix
from superglm.solvers import change_point_search
from superglm.solvers.change_point_search import Combination, Outcome, Refit
from superglm.solvers.clip_rows import clip_rows_after, on_likelihood_rows
from superglm.solvers.constrained_qp import _is_feasible
from superglm.solvers.dispersion import model_weight_semantics
from superglm.solvers.irls_direct._fit import Settled, fit_irls_direct
from superglm.solvers.irls_direct._qp import _QP_FEASIBILITY_TOL
from superglm.solvers.mode_score import centred_warm_start, linear_predictor
from superglm.types import stack_group_constraints

if TYPE_CHECKING:
    from superglm.solvers.pirls import PIRLSResult

logger = logging.getLogger(__name__)

# How a fit ends that is outside the rules, or has no criterion to compare.
_FAILED = frozenset({"constraint_infeasible", "link_domain_infeasible", "nonfinite_deviance"})


def _declared(terms: Mapping[Any, Any]) -> list[tuple[Any, ChangePoint]]:
    """Every change point of ``terms``, each with its term's name, in order of declaration."""
    return [(name, point) for name, spec in terms.items() for point in rules_of(spec).change_points]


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
    **solver,
) -> PIRLSResult:
    """The fit to publish: the one at the change points found, or ``base``.

    ``base`` is the fit without the rules that end at change points, whose groups hold every
    other row; the groups are left with the rows of the fit returned. ``base`` is returned when
    the model declares no change point, when a later fit of the same call will search
    (``_change_points_wait``, told whether theta may still move), and when no position could be
    fitted. ``solver`` holds what ``base`` was solved with: its penalties, budget and backend.
    """
    placements = getattr(model, "_change_points", None)
    if placements is None:
        return base
    base_mu = _mean(model, base, offset)
    waits = getattr(model, "_change_points_wait", None)
    if waits is not None and waits(model, y, base_mu, sample_weight, theta_open):
        return base

    refits = _Refits(model, base, base_mu, y, sample_weight, offset, tol=tol, **solver)
    terms = {name: spec for name, spec in model._specs.items() if rules_of(spec).change_points}
    possible = {name: combinations(spec) for name, spec in terms.items()}
    placed = _placed(terms, possible)
    held = {name: always_level(spec) for name, spec in terms.items()}
    declared = _declared(terms)
    sides = [nesting([rules_of(terms[name])], point) for name, point in declared]

    def length(i: int) -> Callable[[Combination], float]:
        name, point = declared[i]
        at = stretch(terms[name], point)
        return lambda combination: at(placed[combination])

    def unasked(combination: Combination, i: int) -> Refit:
        name, point = declared[i]
        positions = placed[combination]
        fits = refits.unheld(name) if held[name] else refits
        return fits.at({**positions, point: where_it_asks_nothing(terms[name], point, positions)})

    def left_out_end(i: int, chosen: Combination, unit: float) -> BetterEnd | None:
        """The end of the range that ``within=`` leaves out, where it fits better than ``chosen``."""
        name, point = declared[i]
        spec = terms[name]
        every, inside = candidates(spec), candidates(spec, point)
        at = {x: {**placed[chosen], point: x} for x in (every[0], every[-1]) if x not in inside}
        fits = {x: refits.at(positions) for x, positions in at.items()}
        rises = {x: fit.rise for x, fit in fits.items() if fit.state != "failed"}
        end = min(rises, key=rises.__getitem__, default=None)
        better = 0.0 if end is None else (outcome.refits[chosen].rise - rises[end]) / unit
        return BetterEnd(end, better, throughout(spec, point, at[end])) if better > CUTOFF else None

    scale = 1.0 if scale_is_known(model._distribution) else float(base.phi)
    with quiet_warnings():  # a fit that is compared and dropped says nothing of its own
        outcome = change_point_search.search(
            placed,
            lambda combination: refits.at(placed[combination]),
            stretches={i: length(i) for i, side in enumerate(sides) if side != "free"},
            unasked=unasked,
            cutoff=CUTOFF,
            scale=scale,
            tolerance=tol,
        )
        better_ends = {
            point: None
            if outcome.chosen is None or sides[i] != "free"
            else left_out_end(i, outcome.chosen, scale if outcome.scaled else 1.0)
            for i, (_, point) in enumerate(declared)
        }

    if outcome.chosen is None or outcome.reference is None:
        refits.put({})
        for point, report in _reports(terms, possible, placed, outcome, scale, fits={}).items():
            placements.move(point, Placement("not_found", None, report))
        _warn_nothing_fitted(terms)
        return base

    positions = placed[outcome.chosen]
    for point, position in positions.items():
        placements.move(point, Placement("placed", position))
    fits = {c: r.fit.result for c, r in outcome.refits.items() if r.state != "failed"}
    result = fits[outcome.chosen] = refits.publish(positions, outcome.refits[outcome.chosen])
    reports = _reports(
        terms,
        possible,
        placed,
        outcome,
        scale,
        fits=fits,
        reference=Reference(placed[outcome.reference], refits.criterion(fits[outcome.reference])),
        # a base fit that is held level already is under some of the rules
        changes_nothing=refits.met_by(base)
        and not any(held.values())
        and all(keeps_typed_rows(spec, positions) for spec in terms.values()),
    )
    smoothed = {
        model._groups[penalty.group_index].feature_name
        for penalty in refits.settings["reml_penalties"] or ()
        if penalty.lambda_policy is None or penalty.lambda_policy.mode != "fixed"
    }
    for name, point in declared:
        report = replace(reports[point], better_end=better_ends[point])
        if name in smoothed and not held[name]:
            _warn_left_out_end(name, report)
        placements.move(point, Placement("found", positions[point], report))
    return result


def _mean(model, result: PIRLSResult, offset: NDArray | None) -> NDArray:
    eta = stabilize_eta(linear_predictor(model._dm, result, offset), model._link)
    return clip_mu(model._link.inverse(eta), model._distribution)


class _Refits:
    """The fits of a model with its change points placed: one smoothing, all from ``base``."""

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
        **solver,
    ) -> None:
        self.settings = {"tol": tol, "lambda2": lambda2, "reml_penalties": reml_penalties, **solver}
        self.model, self.base, self.base_mu = model, base, base_mu
        self.y, self.weights, self.offset = y, sample_weight, offset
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
        held = rows_at(model._specs, model._groups, model._dm.group_matrices, positions)
        for at, constraints in held.items():
            model._groups[at].constraints = constraints

    def at(self, positions: Positions) -> Refit:
        """The fit at ``positions``: its coefficients, and what it takes to publish it."""
        end = Settled()
        try:
            self.put(positions)
            result, *_ = self.solve(
                **_start(self.base),
                compute_rank_info=False,
                _compute_fit_statistics=False,
                _compute_reml_geometry=False,
                _settled=end,
            )
        except ValueError as why:  # LinAlgError is one
            logger.info("no fit with change points at %s: %s", list(positions.values()), why)
            return Refit("failed")
        rise = self.rise(result)
        if result.termination_reason in _FAILED or not math.isfinite(rise):
            return Refit("failed")
        return Refit("converged" if result.converged else "not_converged", rise, end)

    def unheld(self, name: Any) -> _Refits:
        """These fits with the curve of ``name`` level only where a rule holds it at a position."""
        model, base = copy.copy(self.model), self.base
        spec = without_always_level(model._specs[name])
        model._specs = {**model._specs, name: spec}
        dm, groups = model._dm, model._groups
        at = next(
            i for i, g in enumerate(groups) if g.feature_name == name and g.monotone_engine == "qp"
        )
        held, sl = dm.group_matrices[at], groups[at].sl
        free = _on_the_basis_of(held, spec)
        wider = free.shape[1] - held.shape[1]
        matrices = [*dm.group_matrices[:at], free, *dm.group_matrices[at + 1 :]]
        model._dm = DesignMatrix(matrices, dm.n, dm.p + wider)
        model._groups = [
            replace(g, start=g.start + wider * (i > at), end=g.end + wider * (i >= at))
            for i, g in enumerate(groups)
        ]
        settings = dict(self.settings)
        if settings["reml_penalties"] is not None:
            penalised = collect_reml_groups(model._groups, matrices)
            settings["reml_penalties"], *_ = build_penalty_context(matrices, penalised)
        curve, *_ = np.linalg.lstsq(free.R_inv, held.R_inv @ base.beta[sl])
        beta = np.concatenate([base.beta[: sl.start], curve, base.beta[sl.stop :]])
        base = replace(base, beta=beta, centred_intercept=None, state_center=None)
        return _Refits(model, base, self.base_mu, self.y, self.weights, self.offset, **settings)

    def publish(self, positions: Positions, refit: Refit) -> PIRLSResult:
        """The fit that ended at ``refit``, with every statistic and no further iteration."""
        self.put(positions)
        result, *_ = self.solve(**_start(refit.fit.result), _settled=refit.fit)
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

    def criterion(self, result: PIRLSResult) -> float:
        return float(result.deviance + result.beta @ self.penalty @ result.beta)

    def met_by(self, result: PIRLSResult) -> bool:
        """Whether ``result`` meets the rows the groups hold."""
        A, b, _ = stack_group_constraints(self.model._groups, self.model._dm.p)
        return _is_feasible(A, result.beta, b, _QP_FEASIBILITY_TOL)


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


def _placed(
    terms: Mapping[Any, Any], possible: Mapping[Any, Combinations]
) -> dict[Combination, dict[ChangePoint, Any]]:
    """Every combination of positions of the terms' change points, in order of declaration.

    A position is its place among its change point's candidates, lowest first.
    """
    place = {
        point: {position: float(i) for i, position in enumerate(candidates(spec, point))}
        for spec in terms.values()
        for point in rules_of(spec).change_points
    }
    placed = {}
    for parts in itertools.product(*(term.placeable for term in possible.values())):
        positions = {point: at for part in parts for point, at in part.items()}
        placed[tuple(place[point][at] for point, at in positions.items())] = positions
    return placed


def _reports(
    terms: Mapping[Any, Any],
    possible: Mapping[Any, Combinations],
    placed: Mapping[Combination, Positions],
    outcome: Outcome,
    dispersion: float,
    *,
    fits: Mapping[Combination, PIRLSResult],
    reference: Reference | None = None,
    changes_nothing: bool = False,
) -> dict[ChangePoint, FoundChangePoint]:
    """What the search says of each change point; ``fits`` are the fits that did not fail."""
    found = None if outcome.chosen is None else placed[outcome.chosen]
    declared = _declared(terms)
    figures = {point: _figures(terms[name], point, possible[name]) for name, point in declared}
    reports = {}
    for i, (name, point) in enumerate(declared):
        spec, unplaceable = terms[name], possible[name].left_out
        ends = ConstraintRules(tuple(r for r in rules_of(spec) if point in r.change_points))
        # One combination per position: those that hold every other change point where it was
        # found, or with nothing found, any.
        searched = (
            [c for _, c in sorted({c[i]: c for c in placed}.items())]
            if found is None
            else list(outcome.profiles[i])
        )
        at = [placed[c][point] for c in searched]
        usable = {positions[point] for positions in possible[name].placeable}
        left_out = [
            (positions, _rounded(why, positions, figures)) for positions, why in unplaceable
        ]
        alone = {x[point]: why for x, why in left_out if point in x}
        report = FoundChangePoint(
            point=point,
            terms=(name,),
            rules=ends.describe(),
            candidates=tuple(at),
            state=tuple(outcome.refits[c].state for c in searched),
            criterion=tuple(outcome.excess.get(c) for c in searched),
            deviance=tuple(fits[c].deviance if c in fits else None for c in searched),
            dispersion=dispersion,
            scaled=outcome.scaled,
            left_out=tuple(left_out),
            combinations=len(placed),
            unplaced=tuple((x, why) for x, why in alone.items() if x not in usable),
            outside=_outside(spec, point),
            figures=figures[point],
            places=tuple(spec._level_to_value[x] for x in at)
            if isinstance(spec, OrderedCategorical)
            else tuple(at),
            held_level=_shared_level(spec, point) if found is None else None,
        )
        if found is not None and outcome.chosen is not None and reference is not None:
            side = nesting([rules_of(spec)], point)
            nested, cost = side != "free", outcome.costs.get(i)
            no_stretch = nested and (cost is None or cost.at != outcome.chosen)
            every = candidates(spec)
            about_as_well = [x for x, c in zip(at, searched) if c in outcome.about_as_well]
            tied = [x for x, c in zip(at, searched) if c in outcome.tied]
            ever = sorted({c[i] for c in placed})
            report = replace(
                report,
                position=found[point],
                rules=_rounded(ends.at(found).describe(), found, figures),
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
                held_level=_held_level(spec, point, found, figures),
                others={p: x for p, x in found.items() if p != point},
                throughout=throughout(spec, point, found),
                wording=_words(
                    spec, point, side, found if cost is None else placed[cost.at], at, figures
                )
                if nested
                else None,
            )
        reports[point] = report
    return reports


def _words(
    spec: Any,
    point: ChangePoint,
    side: Nesting,
    positions: Positions,
    searched: list,
    figures: Mapping[ChangePoint, int | None],
) -> Wording:
    """The words for a nested ``point`` whose cost is read at ``positions``."""
    words = wording(spec, point, side, positions)
    asks_nothing = where_it_asks_nothing(spec, point, positions) in searched
    return words._replace(
        requirement=None if asks_nothing else words.requirement,
        shortest=_rounded(words.shortest, positions, figures),
    )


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
    inside, every = candidates(spec, point), candidates(spec)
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


def _warn_nothing_fitted(terms: Mapping[Any, Any]) -> None:
    """Say which rules the fit leaves out, no position of their change points having a fit."""
    from superglm.distributional.predictor import ShapeConstraintIgnoredWarning

    for name, spec in terms.items():
        rules = ConstraintRules(tuple(r for r in rules_of(spec) if r.change_points))
        which = "change point" if len(rules.change_points) == 1 else "change points"
        shared = [_shared_level(spec, point) for point in rules.change_points]
        level = " and ".join(dict.fromkeys(wide.held for wide in shared if wide is not None))
        kept = f", but holds the curve level on {level}, as every position does" if level else ""
        warn_caller(
            f"no position of the {which} on {name!r} could be fitted, so this fit leaves out "
            f"{rules.describe()}{kept}; relax the rules, or type a position",
            ShapeConstraintIgnoredWarning,
        )


def _warn_left_out_end(name: Any, report: FoundChangePoint) -> None:
    """Say that ``within=`` leaves out the end of the range where the rules would cost nothing.

    The smoothing, chosen without them, can be too strong for any curve they allow, and take the
    input's effect away.
    """
    end, words = report.better_end, report.wording
    costs = report.cost if words is not None and words.requirement is not None else None
    better = costs if end is None else end.by
    if better is not None and better > report.cutoff:
        warn_caller(
            f"feature {name!r}: the fit is better by {_amount(better)} with its change point at "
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
    if not any(point in rules_of(spec).change_points for spec in model._specs.values()):
        raise KeyError("this change point is not in the model's terms")
    placements = getattr(model, "_change_points", None)
    if placements is None:
        raise RuntimeError("fit the model first")
    if placements[point].status == "not_searched":
        raise RuntimeError(
            "fit_path() does not search a change point; refit with fit() or fit_reml()"
        )
    return next(report for report in reports(model) if report.point == point)
