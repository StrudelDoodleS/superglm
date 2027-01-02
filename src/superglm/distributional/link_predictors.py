"""Adapter bridging fitted ``SuperLSS`` predictors to ``inference.prediction_errors`` and posterior row draws.

``link_predictors`` exposes one ``LinkPredictor`` per parameter over its own coefficient
slice. ``link_errors``, ``link_changes``, and ``term_parts`` back ``SuperLSS.predict_link``
and ``SuperLSS.term_contributions``; ``undetermined_rows`` feeds ``posterior_bounds``;
``held_in_draws`` marks which rows and parameters stay at the fitted value during draws;
``RowDraws`` adds reproducible between-level draws for unseen levels and holds marked
rows at the fitted predictor during simulation.

Not here: posterior covariance assembly and coefficient sampling (``distributional.posterior``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

import superglm.distributional.prediction_design as prediction_design
from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._utils import declared
from superglm._warn import warn_caller
from superglm.distributional._common import row_index
from superglm.distributional.families._links import BoundedLogitLink, ZeroCloglogLink
from superglm.distributional.families.gaussian import LowerBoundedLogLink
from superglm.distributional.families.tweedie import BoundedPowerLink
from superglm.distributional.family import ClassFamily, WallDisclosingFamily
from superglm.distributional.fit_state import HELD_AT_A_LIMIT, held_errors, rows_at_walls
from superglm.distributional.inference import open_directions
from superglm.distributional.layout import PredictorState, predictor_values
from superglm.distributional.offsets import offset_changes, prediction_offsets, sources_of
from superglm.distributional.prediction_design import DesignRows
from superglm.distributional.predictor import designs_of
from superglm.distributional.shared_noise import shared_of
from superglm.distributional.walls import LINK_TAIL, LOOSE_END, PRESSED_STEP
from superglm.features.missing import blanks_pass, warn_blanks
from superglm.inference.prediction_errors import (
    INTERCEPT,
    LinkPredictor,
    Unjudged,
    fill,
    fill_parts,
    level_priors,
    normal_quantile,
    reference_frame,
)
from superglm.inference.undetermined import (
    Directions,
    LevelPrior,
    claimless_rows,
    claimless_training_rows,
    recorded_directions,
    repeated_terms,
    unclaimed_directions,
    warn_of,
)
from superglm.links import CloglogLink, LogitLink, LogLink, ProbitLink
from superglm.solvers._structured.arrow import Matrix, kept, principal_block, row_forms
from superglm.types import stack_group_constraints

#: Log-scale SE threshold above which posterior draws keep a scalar negative-binomial size
#: fixed at its fitted value: beyond 1, the overdispersion ``1 / theta`` is less than one SE
#: from zero and normal log-scale draws push ``theta`` near zero, producing extreme totals.
#: For a size predictor with terms, rows above this threshold draw ``1 / theta`` instead (``RowDraws``).
_LOOSE_SIZE = 1.0


def link_predictors(fitted: Any, covariance: Matrix | None = None) -> list[LinkPredictor]:
    """Build one ``LinkPredictor`` per parameter (without null directions) using active prediction coefficients.

    Uses post-fit edited or repaired coefficients when present; pass ``covariance=None``
    when standard errors are not requested.
    """
    edit, layout = fitted.fit_state.hand_edit, fitted.layout
    coefficients = (fitted.fit_state.solver_result if edit is None else edit).coefficients
    changed = np.zeros(len(coefficients), dtype=np.bool_)
    for name in () if edit is None else edit.revised_terms:
        changed[layout.term_slices[name]] = True
    found, shared = [], shared_of(fitted)
    mine = shared is not None and covariance is shared.errors
    apart = [p.apart for p in shared.parameters] if mine else [None] * len(layout.predictors)
    its = zip(fitted.compiled_predictors, layout.predictors, apart, strict=True)
    for predictor, state, swapped in its:
        own = state.coefficient_slice
        term = {f"{state.name}:{g.name}": g.feature_name for g in predictor.compiled.groups}
        found.append(
            LinkPredictor(
                predictor,
                state,
                np.asarray(coefficients)[own],
                None if covariance is None else principal_block(covariance, own),
                apart=swapped,
                changed=changed[own],
                priors=_level_priors(fitted, term),
            )
        )
    return found


def interval_reach(
    fitted: Any, level: float, kind: str = "fixed"
) -> list[Callable[[DesignRows], NDArray[np.float64]]]:
    """Return one per-row critical-value callable per parameter at coverage ``level``.

    Uses the standard normal quantile by default or under ``kind="robust"``, and Student's t on
    each row's cluster degrees of freedom under ``cluster=``.
    """
    count, shared = len(fitted.layout.predictors), shared_of(fitted)
    if shared is None or kind == "robust":
        quantile = normal_quantile(level)
        return [lambda rows: np.full(rows.shape[0], quantile)] * count
    return [partial(shared.of(k).reach, alpha=1.0 - float(level)) for k in range(count)]


def draw_stretch(fitted: Any, frame: EagerFrame, level: float) -> NDArray[np.float64] | None:
    """Return per-row Student's t-to-normal quantile ratios, or ``None`` without ``cluster=``.

    Used to stretch normal predictor draws so interval endpoints reflect row-level cluster df.
    """
    if shared_of(fitted) is None:
        return None
    names = [state.name for state in fitted.layout.predictors]
    reaches, quantile = interval_reach(fitted, level), normal_quantile(level)
    blocks = prediction_design.map_design_blocks(
        frame,
        fitted.compiled_predictors,
        fitted.layout,
        lambda _, local: np.column_stack([reach(local[n]) for n, reach in zip(names, reaches)]),
    )
    return np.concatenate([np.zeros((0, len(names))), *blocks]) / quantile


def _level_priors(fitted: Any, term: Mapping[str, Any]) -> dict[Any, LevelPrior]:
    """Build between-level priors (``1 / lambda``) for one parameter's terms by group name.

    Under ``cluster=``, scales each searched component by its noise factor ``c`` (``c / lambda``).
    """
    from superglm.inference.random_effects import COLLAPSED_EDF

    state, shared = fitted.fit_state, shared_of(fitted)
    parameters = () if shared is None else shared.parameters
    factors = {name: c for own in parameters for name, c in own.priors.items()}

    def spread(component: Any) -> float:
        smoothing = state.lambdas[component.name]
        return factors.get(component.name, 1.0) / smoothing if smoothing else np.inf

    def flat(component: Any) -> bool:
        found = state.smoothing is not None  # Smoothing parameters were user-supplied when None.
        return found and bool(state.inference.term_edf[component.group_name] < COLLAPSED_EDF)

    penalties = [(term[c.group_name], c) for c in fitted.layout.penalties if c.group_name in term]
    return level_priors(penalties, spread, flat)


def _with_directions(
    fitted: Any, predictors: list[LinkPredictor], robust: bool = False, *, errors: bool = True
) -> list[LinkPredictor]:
    """Attach terminal curvature null directions and boundary-only-row directions to each predictor.

    Under ``cluster=``, ``errors`` also attaches the check withholding rows settled by a single
    cluster: it leaves their errors unjudged, and their predictions determined.
    """
    found, shared = [], shared_of(fitted) if errors and not robust else None
    predictors = with_aliases(fitted, predictors, robust)
    for predictor, unclaimed in zip(predictors, _unclaimed(fitted, predictors), strict=True):
        own = None if shared is None else shared.of(predictor.state.parameter_index)
        if own is not None and np.any(own.silent):
            test = Unjudged(predictor.moved(own.silent[:, None].astype(float)), own.unjudged)
            predictor = replace(predictor, unjudged=(test,))
        if unclaimed is not None:
            moved = predictor.moved(unclaimed[0])
            beside = Directions(moved, *unclaimed, cause="unclaimed")
            predictor = replace(predictor, directions=(*predictor.directions, beside))
        found.append(predictor)
    return found


def with_aliases(
    fitted: Any, predictors: list[LinkPredictor], robust: bool = False
) -> list[LinkPredictor]:
    """Attach the unidentifiable directions from the fit's rank decision to each predictor.

    Reads no training rows. Scales terminal penalised curvature null directions (projected
    from any exact face) by the root curvature diagonal to match the fit's rank decision,
    and attaches ``StackedLayout.lost`` as a separate set of directions scaled the same way.
    When ``robust=True``, also attaches directions identified only by rows at a parameter limit,
    where scores and robust standard errors vanish.
    """
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    fit = fitted.fit_state
    # Under binding shape rules, published covariance comes from the unconstrained fit, so
    # unidentifiable directions must come from that fit as well.
    duals, scale = fit.inference.rule_free_open or open_directions(fitted.layout, fit.solver_result)
    found, limits = [], _at_a_limit(fitted) if robust or shared_of(fitted) is not None else {}
    for predictor in predictors:
        own, open_ones = predictor.state.coefficient_slice, [*limits.get(predictor.name, ())]
        if (exact := recorded_directions(predictor)) is not None:
            moved = predictor.moved(exact)
            open_ones.append(Directions(moved, exact, exact**2, cause="unclaimed"))
        for dual in duals:
            if np.max(np.abs(dual[own]), initial=0.0) > PREDICTION_TOLERANCE:
                share = dual[own] / scale[own, None]
                open_ones.append(Directions(predictor.moved(dual[own]), share, scale[own] ** -2.0))
        found.append(replace(predictor, directions=tuple(open_ones)))
    return found


# Links onto a bounded range whose tails approach both ends exponentially or faster (powers,
# probabilities, shares and shapes); parameters without an upper end are judged in ``informed``.
_TWO_ENDS = (
    LogitLink,
    BoundedLogitLink,
    BoundedPowerLink,
    ProbitLink,
    CloglogLink,
    ZeroCloglogLink,
)
# Dimensionless links whose predictor carries no response units and approaches its bounds
# exponentially or faster. Other links (identity, reciprocal, root) carry units of their own, so
# a step or standard-error magnitude does not indicate a parameter limit.
_ENDLESS = (LogLink, LowerBoundedLogLink, *_TWO_ENDS)


def _near_an_end(state: PredictorState, coefficients: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return a mask of rows whose fitted value lies within ``LINK_TAIL`` of either range end.

    Returns all ``False`` for links outside ``_TWO_ENDS`` (links without two exponential ends).
    """
    if not isinstance(state.link, _TWO_ENDS):
        return np.zeros(state.design.n, dtype=np.bool_)
    eta = predictor_values(state, coefficients[state.coefficient_slice]) + state.offset
    (low, high), value = (
        np.sort(state.link.inverse(np.array([-40.0, 40.0]))),
        state.link.inverse(eta),
    )
    return np.minimum(value - low, high - value) <= LINK_TAIL * (high - low)


def _at_a_limit(fitted: Any) -> Mapping[str, tuple[Directions, ...]]:
    """Return cached per-parameter directions identified only by rows at a parameter limit.

    Marks rows pressed or clipped at a family-declared wall and, on ``_ENDLESS`` links, rows
    where the terminal Newton step changes the predictor by at least ``PRESSED_STEP`` or, near
    an end of a bounded range (``_near_an_end``), ``held_errors`` exceeds ``HELD_AT_A_LIMIT``.
    """
    state, found = fitted.fit_state, {}
    if state.at_limit is None:
        result, wall, ended = state.solver_result, state.result.wall, []
        # Include a wall-disclosing base family inside a Hurdle.
        laws = getattr(fitted.family, "base", None), fitted.family
        for law in laws if wall is not None and wall.side else laws[:1]:
            if isinstance(law, WallDisclosingFamily) and (
                at_walls := rows_at_walls(law, result, state.layout)
            ):
                rows, pressed, clipped, _ = at_walls
                ended.append((rows.coefficients, pressed | clipped))
        step = result.solve_terminal(result.terminal_score)
        for predictor in link_predictors(fitted):
            its, own = predictor.state, predictor.state.coefficient_slice
            at_end = np.zeros(its.design.n, dtype=np.bool_)
            for bounded, rows in ended:
                at_end |= rows & (bounded.start <= own.start < own.stop <= bounded.stop)
            if isinstance(its.link, _ENDLESS):
                at_end |= np.abs(predictor_values(its, step[own])) >= PRESSED_STEP
                near = _near_an_end(its, result.coefficients)
                at_end |= near & (held_errors(result, state.layout, its) > HELD_AT_A_LIMIT)
            if np.any(at_end) and (null := _open_in(fitted, predictor, ~at_end, True)):
                way = Directions(predictor.moved(null[0]), *null, cause="limit")
                found[predictor.name] = (way,)
        object.__setattr__(state, "at_limit", found)
    return state.at_limit


def opened(
    fitted: Any, at: NDArray, rows: DesignRows | None = None, *, robust: bool = False
) -> NDArray[np.bool_]:
    """Return a boolean mask marking coefficient contrasts whose standard errors are withheld.

    ``at`` gives coefficient indices (1D) or column-wise contrast vectors (2D); each row of
    ``rows`` combines those entries, or takes each entry individually when ``rows`` is ``None``.
    ``robust`` forwards to :func:`with_aliases`.
    """
    q, k = len(fitted.coefficients), at.shape[-1]
    if rows is None:
        rows = DesignRows(np.zeros((k, 0)), np.zeros(0, dtype=np.intp), (np.arange(k),), k)
    if at.ndim == 2:
        rows, at = DesignRows(np.asarray(rows) @ at.T, np.arange(q), (), q), np.arange(q)
    found = np.zeros(rows.shape[0], dtype=np.bool_)
    if not robust and (shared := shared_of(fitted)) is not None:
        levels = tuple(np.where(level >= 0, at[level], -1) for level in rows.levels)
        whole = replace(rows, columns=at[rows.columns], levels=levels, width=q)
        found |= shared.unjudged(whole)
    for predictor in with_aliases(fitted, link_predictors(fitted), robust):
        for way in predictor.directions:
            null, size = np.zeros((q, way.null.shape[1])), np.zeros((q, *way.size.shape[1:]))
            null[predictor.state.coefficient_slice] = way.null
            size[predictor.state.coefficient_slice] = way.size
            found |= replace(way, null=null[at], size=size[at]).open_in(rows)
    return found


def _unclaimed(fitted: Any, predictors: list[LinkPredictor]) -> tuple:
    """Compute and cache per-parameter ``unclaimed_directions`` on ``fitted.fit_state``.

    Any row separated in one parameter is excluded from all parameters' Gram checks,
    except where the family gives each predictor its own response
    (``predictor_responses``): there each predictor drops only its own separated
    rows so a level missing one class still informs the remaining classes.
    """
    state = fitted.fit_state
    if state.unclaimed is None:
        claimless = np.array([claimless_rows(each.predictor.compiled) for each in predictors])
        if not hasattr(fitted.family, "predictor_responses"):
            claimless |= claimless.any(axis=0)
        found: list = [None] * len(predictors)
        for at, predictor in enumerate(predictors if claimless.any() else []):
            found[at] = _open_in(fitted, predictor, ~claimless[at])
        object.__setattr__(state, "unclaimed", tuple(found))
    return state.unclaimed


def _open_in(
    fitted: Any, predictor: LinkPredictor, rows: NDArray[np.bool_], levels: bool = False
) -> tuple | None:
    """Return ``unclaimed_directions`` of ``rows`` under the fit's smoothing parameters."""
    own = predictor.predictor.penalties
    pairs = zip(own, predictor.state.penalties, strict=True)
    lambdas = {its.name: fitted.fit_state.lambdas[full.name] for its, full in pairs}
    return unclaimed_directions(predictor, rows, lambdas, own, levels)


def _as_designed(fitted: Any, predictor: LinkPredictor) -> LinkPredictor:
    """Replace fit-level aliases on a zero-part or size ``predictor`` with design-level null directions.

    Wall-bound coefficients dropped by the solver leave no row blank; posterior draws hold them
    at their fitted value instead, while genuine design aliases remain blanked. A size at the
    Poisson limit is handled the same way so counts on those rows are drawn as Poisson.
    """
    ways = []
    for way in predictor.directions:
        if way.cause == "limit":
            continue
        if way.cause == "aliased":
            found = _open_in(fitted, predictor, np.ones(predictor.state.design.n, dtype=np.bool_))
            if found is None:
                continue
            way = Directions(predictor.moved(found[0]), *found)
        ways.append(way)
    return replace(predictor, directions=tuple(ways))


def repeated_in(fitted: Any, predictor: LinkPredictor) -> list[tuple[Any, ...]]:
    """Return sets of terms in ``predictor`` whose training columns cannot be told apart.

    Reads ``"aliased"`` directions from ``with_aliases`` and re-evaluates them on the
    training design so directions left open only by a wall or zero working weights are
    excluded.
    """

    def sets(predictor: LinkPredictor) -> list[tuple[Any, ...]]:
        found = []
        for way in predictor.directions:
            if way.cause == "aliased":
                scale = np.sqrt(way.size)[:, None]
                dual = np.divide(way.null, scale, out=np.zeros_like(way.null), where=scale > 0.0)
                found += repeated_terms(predictor.columns, dual)
        return found

    return sets(_as_designed(fitted, predictor)) if sets(predictor) else []


def _figures(
    fitted: Any,
    frame: EagerFrame,
    beside: EagerFrame | None = None,
    *,
    covariance: Matrix | None = None,
    index: int | None = None,
    drawn: Sequence[str] | None = None,
    robust: bool = False,
    level: float | None = None,
) -> tuple[NDArray | None, NDArray | None, NDArray[np.bool_]]:
    """Evaluate per-parameter differences, standard errors and undetermined masks, emitting notices.

    Restricts evaluation to parameter ``index`` when supplied; ``drawn`` forwards to
    ``undetermined.warn_of``. Suppresses the excess-spread warning when ``robust=True``, as
    robust errors already allow for dispersion mismatch. When ``level`` is supplied, returns
    two-sided interval half-widths via ``interval_reach`` in place of standard errors.
    """
    # Calls requesting neither values nor errors come from posterior_bounds (blanking intervals)
    # or posterior draw calls (where ``drawn`` is passed).
    wanted = covariance is not None or beside is None
    found = link_predictors(fitted, covariance)
    predictors = _with_directions(fitted, found, robust, errors=wanted)
    if level is not None:
        reaches = interval_reach(fitted, level, "robust" if robust else "fixed")
        predictors = [replace(p, reach=its) for p, its in zip(predictors, reaches, strict=True)]
    if index is not None:
        predictors = predictors[index : index + 1]
    elif covariance is None and beside is None:
        kept_near = getattr(fitted.family, "run_to", {})
        predictors = [
            _as_designed(fitted, predictor)
            if parameter.role in ("zero", "size") or at in kept_near
            else predictor
            for at, (predictor, parameter) in enumerate(
                zip(predictors, fitted.family.parameters, strict=True)
            )
        ]
    shape = len(frame), len(predictors)
    values = None if beside is None else np.empty(shape)
    errors = None if covariance is None else np.empty(shape)

    def own(found: NDArray | None, at: int) -> NDArray | None:
        return None if found is None else found[:, at : at + 1]

    targets = [(p, own(values, at), own(errors, at)) for at, p in enumerate(predictors)]
    causes, blank = fill(targets, frame, beside)
    warn_of(causes, np.flatnonzero(blank), named=True, errors=wanted, drawn=drawn)
    if not robust and (covariance is not None or index is not None):
        _say_spread(fitted, index)
    return values, errors, blank


def _say_spread(fitted: Any, index: int | None = None) -> None:
    """Emit the excess-spread warning for parameter ``index`` (or all parameters when ``None``)."""
    if excess := fitted.fit_state.excess_spread(fitted.family, index):
        warn_caller(excess)


def undetermined_rows(
    fitted: Any, frame: EagerFrame, index: int | None = None, **said: Any
) -> NDArray[np.bool_]:
    """Return a mask of rows undetermined for parameter ``index`` (or any parameter) and emit notices.

    Extra keyword arguments ``said`` (``drawn``, ``robust``) forward to :func:`_figures` to
    control warning wording and excess-spread notices.
    """
    return _figures(fitted, frame, index=index, **said)[2]


def _held_whole(fitted: Any, frame: EagerFrame) -> NDArray[np.bool_]:
    """Return a boolean mask of rows in ``frame`` whose first parameter has no estimate.

    Posterior draws hold every parameter on these rows at the fitted law.
    """
    state = fitted.layout.predictors[0]
    way = fitted.layout.without_estimate(state)[2]
    if not way.size:
        return np.zeros(len(frame), dtype=np.bool_)
    test = Directions((), way, way**2)
    blocks = prediction_design.map_design_blocks(
        frame,
        fitted.compiled_predictors,
        fitted.layout,
        lambda _, local: test.open_in(local[state.name]),
    )
    return np.concatenate([np.zeros(0, dtype=np.bool_), *blocks])


def _drawn_covariance(fitted: Any) -> Matrix:
    """Return the covariance used for posterior coefficient draws and loose-parameter checks."""
    shared = shared_of(fitted)
    return kept(fitted.inference, "covariance") if shared is None else shared.errors


def open_at_an_end(
    fitted: Any, frame: EagerFrame, offsets: Mapping[str, NDArray] | None
) -> NDArray[np.bool_]:
    """Return a ``(rows, parameters)`` mask of boundary-adjacent parameters with loose link SEs.

    Marks entries whose fitted parameter lies within ``LINK_TAIL`` of a boundary declared in
    ``family.run_to`` and whose link-scale standard error is missing, non-positive, or above
    ``LOOSE_END``; ``family.run_to_within`` can override both thresholds for a parameter. For a
    family with ``tied_chance`` whose level and slope are both constant predictors, applies the
    same boundary and standard-error rule to the tied probability and marks both parameters
    together. Returns all ``False`` when neither applies.
    """
    loose = np.zeros((len(frame), len(fitted.layout.predictors)), dtype=np.bool_)
    if ends := getattr(fitted.family, "run_to", None):
        predictors = link_predictors(fitted, _drawn_covariance(fitted))
        with prediction_design.unseen_routing_quiet():
            theta = fitted._predicted_parameters(frame, offsets, warn=False)[0]
            for at, limits in ends.items():
                own = getattr(fitted.family, "run_to_within", {})
                reach, loosest = own.get(at, (LINK_TAIL, LOOSE_END))
                error = np.empty((len(frame), 1))
                fill([(predictors[at], None, error)], frame)
                near = np.abs(theta[:, [at]] - np.array(limits)).min(axis=1) <= reach
                loose[:, at] = near & ~((0.0 < error[:, 0]) & (error[:, 0] <= loosest))
    own = [state.coefficient_slice for state in fitted.layout.predictors[-2:]]
    tied = getattr(fitted.family, "tied_chance", None)
    if tied and own[1].stop - own[0].start == 2:
        # Constant tied level and slope: hold both on rows where the tied probability lies
        # within LINK_TAIL of 0 or 1 and its log-odds standard error is missing or above LOOSE_END.
        block = principal_block(_drawn_covariance(fitted), slice(own[0].start, own[1].stop))
        with prediction_design.unseen_routing_quiet():
            chance, each = tied(fitted._predicted_parameters(frame, offsets, warn=False)[0])
        level, cross, slope = np.asarray(block @ np.eye(2))[[0, 0, 1], [0, 1, 1]]
        error = level + each * (2.0 * cross + each * slope)
        near = np.minimum(chance, 1.0 - chance) <= LINK_TAIL
        loose[:, -2:] = (near & ~((0.0 < error) & (error <= LOOSE_END**2)))[:, None]
    return loose


def kept_at_the_end(n: int, name: str, tied: bool = False, terms: bool = True) -> str:
    """Return the draw warning text for ``n`` rows held at fitted ``name`` by ``open_at_an_end``.

    Pass ``tied=True`` when scalar tied extra-zero parameters are held jointly, and
    ``terms=False`` when the parameter is a constant with no predictor terms to simplify.
    """
    remedy = "simplify that predictor's terms and refit if you need its uncertainty in draws"
    if tied or not terms:  # Constant or tied parameter: no predictor terms to simplify.
        name = "chance of an extra zero" if tied else name
        remedy = "compare the fit with a simpler family before you rely on those rows"
    return (
        f"{n} row{'s' * (n != 1)} kept at the fitted {name} in every draw "
        f"(the training data do not determine it precisely there); {remedy}"
    )


def open_sizes(fitted: Any, frame: EagerFrame) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return ``(open, at_zero)`` masks of shape ``(rows, parameters)`` for undetermined ``size`` predictors.

    A row is marked in ``open`` when its design moves along a direction determined only by
    training rows recorded with all-zero responses. It is also marked in ``at_zero`` when the
    predictor uses an unfloored ``LogLink`` and no fit-time constraint stops ``size`` from
    running to 0. Count hurdles are skipped because zero responses do not enter their count law.
    """
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    found, at_zero = np.zeros((2, len(frame), len(fitted.layout.predictors)), dtype=np.bool_)
    for at, parameter in enumerate(getattr(fitted.family, "parameters", ())):
        if parameter.role != "size" or getattr(fitted.family, "_cut", False):
            continue
        predictor = link_predictors(fitted)[at]
        state, compiled = predictor.state, predictor.predictor.compiled
        claimless, first = claimless_training_rows(predictor), int(predictor.predictor.intercept)
        null = _open_in(fitted, predictor, ~claimless, True) if claimless.any() else None
        if null is None:
            continue
        test = Directions((), *null)
        blocks = prediction_design.map_design_blocks(
            frame,
            fitted.compiled_predictors,
            fitted.layout,
            lambda _, local, test=test, name=state.name: test.open_in(local[name]),
        )
        found[:, at] = np.concatenate([found[:0, at], *blocks])
        # Fit-time constraints have form ``A b >= c``; a row increasing along ``up`` bounds log-size from below.
        rules = stack_group_constraints(state.groups, len(predictor.coefficients), offset=first)[0]
        up = null[0].T @ np.append(
            [claimless.sum()] * first, compiled.design.rmatvec(1.0 * claimless)
        )
        stopped = np.any(rules @ (null[0] @ up) > PREDICTION_TOLERANCE * np.linalg.norm(up))
        at_zero[:, at] = found[:, at] & (type(state.link) is LogLink and not stopped)
    return found, at_zero


def poisson_notes(fitted: Any, at_zero: NDArray[np.bool_]) -> list[str]:
    """Return draw-warning clauses for rows drawn as Poisson counts under ``open_sizes``."""
    return [
        f"{n} row{'s' * (n != 1)} whose {state.name} has no estimate "
        "(every training response there is 0): drawn as Poisson counts so draws "
        "average predict() there, leaving out any extra spread beyond Poisson — "
        "merge any affected level with one that has responses above 0, or remove "
        f"the term from {state.name}, and refit"
        for state, n in zip(fitted.layout.predictors, at_zero.sum(axis=0).tolist(), strict=True)
        if n
    ]


def _by_the_inverse(drawn: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the log-scale shift matching linear steps ``drawn`` in ``1 / parameter``, floored at ``u``."""
    # Floor 1 - drawn at 2**-53 (unit roundoff u): the limit to float64 rounding.
    return -np.log(np.maximum(1.0 - drawn, 2.0**-53))


def _loose_sizes(fitted: Any, frame: EagerFrame) -> NDArray[np.bool_]:
    """Return a ``(rows, parameters)`` mask of log-linked size or tail predictors with invalid log-scale draws.

    Marks rows whose fitted log-scale SE exceeds ``_LOOSE_SIZE`` or is unavailable (at the
    Poisson limit for ``size`` with terms, or at the ``tail = 0`` limit for ``GB2LSS``);
    excludes any unseen-level between-level prior.
    """
    loose = np.zeros((len(frame), len(fitted.layout.predictors)), dtype=np.bool_)
    parts = zip(fitted.family.parameters, fitted.compiled_predictors, fitted.layout.predictors)
    for at, (parameter, predictor, state) in enumerate(parts):
        sized = parameter.role == "size" and predictor.compiled.groups
        if (sized or parameter.role == "tail") and type(state.link) is LogLink:
            block = principal_block(_drawn_covariance(fitted), state.coefficient_slice)
            blocks = prediction_design.map_design_blocks(
                frame,
                fitted.compiled_predictors,
                fitted.layout,
                lambda _, local, forms=row_forms(block), name=state.name: forms(local[name]),
            )
            variance = np.concatenate([np.zeros(0), *blocks])
            loose[:, at] = ~((0.0 < variance) & (variance <= _LOOSE_SIZE**2))
    return loose


def draw_the_tail_index(
    fitted: Any, etas: Mapping[int, NDArray[np.float64]], at_fit: Callable[[int], NDArray]
) -> None:
    """Transform drawn ``(scale, shape)`` log-predictors in place so the tail index ``1 / shape`` is normal.

    Reparametrises ``Lomax(scale=s, shape=a)`` as the generalised Pareto distribution
    ``GPD(sigma=s / a, xi=1 / a)``, whose likelihood is regular and asymptotically normal at
    the exponential limit ``xi = 0`` (Smith 1985, as cited in Belzile and Davison,
    arXiv:2606.28540). Evaluates ``xi`` along the tangent of ``1 / a`` at the fit (matching
    ``GeneralizedParetoLSS``), clamps negative draws at ``0``, and shifts ``log(scale)`` by
    the same amount so ``scale / shape`` keeps its drawn value.

    Because the shift depends on each row's drawn ``shape``, joint draws move ``scale`` by a
    second-order term even when ``scale`` is shared across rows or fixed by an offset.
    Intervals for the mean, ratios of group means, and totals still match parametric refits;
    to read uncertainty for ``scale`` alone, ask ``("parameter", "scale")`` rather than a
    callable over joint draws. ``at_fit(index)`` must broadcast against ``etas[index]``.
    Families without ``tail_pair`` or without log links on both predictors are left unchanged.
    """
    pair = getattr(fitted.family, "tail_pair", ())
    if not pair or any(type(fitted.layout.predictors[at].link) is not LogLink for at in pair):
        return
    drawn = etas[pair[1]] - at_fit(pair[1])
    moved = _by_the_inverse(drawn) - drawn
    for at in pair:
        etas[at][...] += moved


def held_in_draws(
    fitted: Any,
    frame: EagerFrame,
    *,
    said: bool = True,
    offsets: Mapping[str, NDArray] | None = None,
    poisson: bool = False,
) -> NDArray[np.bool_]:
    """Return a ``(rows, parameters)`` mask of predictors held at their fitted values in draws.

    Marks five cases:

    - Every parameter on a row whose first parameter has no estimate in
      ``StackedLayout.lost`` (:func:`_held_whole`), holding the whole fitted law.
    - A ``mean``, ``location`` or ``zero`` predictor on rows scored at a separated free-factor
      level, pair, or numeric value (every training response is 0), where the effect has no
      finite estimate and the boundary limit is a valid prediction.
    - A scalar ``size`` predictor (intercept-only, unfloored ``LogLink``) whose log-scale
      standard error is missing or exceeds ``_LOOSE_SIZE``, marked across all rows or none.
    - A parameter near a declared range boundary whose link-scale standard error is missing,
      non-positive, or above ``LOOSE_END`` (``open_at_an_end``): a zero-part probability near
      0 or 1, or a base-form count hurdle's ``mean`` near 0, marked row by row.
    - A ``size`` predictor with terms on rows where it has no estimate (``open_sizes``); when
      ``poisson=True`` and the size runs to 0, the notice reports that those rows are drawn as
      Poisson counts instead.

    When ``said`` is ``True``, emits the consolidated draw warning via ``undetermined_rows``.
    """
    held, (sizes, at_zero) = open_at_an_end(fitted, frame, offsets), open_sizes(fitted, frame)
    kept_at_fit = poisson_notes(fitted, at_zero := at_zero & poisson)
    empty, other = "every training response there is 0", "responses above 0"
    zero_part = fitted.family.parameters[-1].role == "zero"
    if isinstance(fitted.family, ClassFamily):
        empty, other = (
            "no training row there has the class, or none has the reference",
            "both classes",
        )
    elif hasattr(fitted.family, "predictor_responses") and zero_part:
        empty = "every training response there is 0, or none is"
        other = "responses both at 0 and above 0"
    elif hasattr(fitted.family, "predictor_responses"):
        empty, other = (
            "no training row there has that boundary value, or none lies strictly between 0 and 1",
            "values both at that boundary and strictly between 0 and 1",
        )
    layout, family = fitted.layout.predictors, fitted.family.parameters
    parameters = zip(family, fitted.compiled_predictors, layout, strict=True)
    for at, (parameter, predictor, state) in enumerate(parameters):
        if at == len(layout) - 1 and hasattr(fitted.family, "tied_chance"):
            continue  # Tied slope is held alongside its level, which emits the draw notice.
        if parameter.role in ("mean", "location", "zero"):
            claimless = claimless_rows(predictor.compiled, frame)
            if n := int(np.count_nonzero(held[:, at] & ~claimless)):
                tied = hasattr(fitted.family, "tied_chance") and parameter.role == "zero"
                terms = bool(predictor.compiled.groups)
                kept_at_fit.append(kept_at_the_end(n, parameter.name, tied, terms))
            held[:, at] |= claimless
            if n := int(claimless.sum()):
                kept_at_fit.append(
                    f"{n} row{'s' * (n != 1)} kept at the fitted {parameter.name} in every draw "
                    f"({empty}): the draws and their total do not carry "
                    "the risk of those rows — merge each affected level with a level that has "
                    f"{other}, fit the term as a RandomEffect with fit_reml(), or drop "
                    "an affected numeric column, and refit, to include it"
                )
        elif parameter.role == "size" and predictor.compiled.groups:
            if n := int(np.count_nonzero(sizes[:, at] & ~at_zero[:, at])):
                kept_at_fit.append(kept_at_the_end(n, parameter.name))
            held[:, at] |= sizes[:, at]
        elif parameter.role == "size" and type(state.link) is LogLink and predictor.intercept:
            block = principal_block(_drawn_covariance(fitted), state.coefficient_slice)
            error = np.sqrt(block.diagonal()[0])  # 0 when the fit found no curvature in the size.
            if not 0.0 < error <= _LOOSE_SIZE:
                held[:, at] = True
                kept_at_fit.append(
                    f"the data do not determine {parameter.name} (the book is small, or shows "
                    "little overdispersion): kept at its fitted value in every draw, so draws "
                    "omit its parameter uncertainty — pass "
                    f'offsets={{"{parameter.name}": ...}} to try another value, or use more '
                    "data if that uncertainty matters"
                )
    held |= _held_whole(fitted, frame)[:, None]
    if said:
        undetermined_rows(fitted, frame, drawn=kept_at_fit)
    return held


def link_errors(
    fitted: Any,
    resolved: tuple[Matrix, str],
    frame: EagerFrame,
    index: int | None = None,
    level: float | None = None,
) -> NDArray[np.float64]:
    """Return link-scale standard errors ``sqrt(x' V x)`` per row and parameter, emitting notices.

    With ``level``, return the half-widths of two-sided intervals at that level instead.
    """
    matrix, kind = resolved
    robust = kind == "robust"
    found = _figures(fitted, frame, covariance=matrix, index=index, robust=robust, level=level)
    return cast(NDArray, found[1])


def link_changes(
    fitted: Any,
    resolved: tuple[Matrix, str] | None,
    frame: EagerFrame,
    reference: Any,
    offsets: Mapping[str, NDArray] | None,
    reference_offsets: Mapping[str, Any] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Return per-parameter link differences against ``reference`` and optional SEs, emitting notices."""
    beside, added = _reference(fitted, frame, reference, offsets, reference_offsets)
    matrix, kind = resolved or (None, None)
    changes, errors, _ = _figures(fitted, frame, beside, covariance=matrix, robust=kind == "robust")
    values = cast(NDArray, changes)
    for column, state in zip(values.T, fitted.layout.predictors, strict=True):
        if added[state.name] is not None:
            column += added[state.name]
    return values, errors


def _reference(
    fitted: Any,
    frame: EagerFrame,
    reference: Any,
    offsets: Mapping[str, NDArray] | None,
    reference_offsets: Mapping[str, Any] | None,
    templates: Sequence[Any] | None = None,
) -> tuple[EagerFrame, dict[str, NDArray | None]]:
    needed = prediction_design._required_columns(fitted.compiled_predictors)
    designs = designs_of(fitted.compiled_predictors)
    beside = reference_frame(reference, frame, needed, blanks_pass(designs))
    warn_blanks(frame, designs, beside)
    templates = templates or fitted.fit_state.predictor_templates
    return beside, offset_changes(templates, frame, offsets, beside, reference_offsets)


def term_parts(
    fitted: Any,
    resolved: tuple[Matrix, str] | None,
    X: FrameLike | EagerFrame,
    reference: Any,
    offsets: Mapping[str, NDArray] | None,
    reference_offsets: Mapping[str, Any] | None,
) -> list[pd.DataFrame]:
    """Return MultiIndex DataFrames of per-term contributions and optional SEs, emitting notices.

    Without ``reference``, an ``"Offset"`` column is included for any parameter with a
    declared or supplied offset.
    """
    frame = as_eager_frame(X)
    if reference is None:
        templates, beside = fitted.fit_state.predictor_templates, None
        added = dict(prediction_offsets(templates, frame, offsets))
        given = {p.name for p in templates if sources_of(p)} | set(offsets or ())
        added = {name: total for name, total in added.items() if name in given}
        warn_blanks(frame, designs_of(fitted.compiled_predictors))
    else:
        beside, added = _reference(fitted, frame, reference, offsets, reference_offsets)
    matrix, kind = resolved or (None, None)
    predictors = link_predictors(fitted, matrix)
    predictors = _with_directions(fitted, predictors, kind == "robust", errors=matrix is not None)
    values, errors, labels = fill_parts(
        predictors,
        added,
        frame,
        beside,
        errors=matrix is not None,
        named=True,
    )
    if errors is not None:
        if kind != "robust":
            _say_spread(fitted)
        # Shape repair re-estimates its parameter's intercept, so its Intercept SE is blank as in summary().
        edit = fitted.fit_state.hand_edit
        repaired = {name.partition(":")[0] for name in (edit.repaired_terms if edit else ())}
        errors[:, [part == INTERCEPT and own in repaired for own, part in labels]] = np.nan
    columns = pd.MultiIndex.from_arrays(
        [
            [parameter for parameter, _ in labels],
            pd.Index([term for _, term in labels], dtype=object, tupleize_cols=False),
        ]
    )
    index = row_index(X, len(frame))
    return [
        pd.DataFrame(found, index=index, columns=columns, copy=False)
        for found in (values, errors)
        if found is not None
    ]


@dataclass(frozen=True)
class _NewLevels:
    """Unseen-level row positions, raw labels, loadings ``q``, and prior root ``F`` for one term."""

    key: tuple
    root: NDArray[np.float64]
    at: NDArray[np.intp]
    labels: NDArray
    loadings: NDArray[np.float64]

    def within(self, rows: slice) -> tuple[NDArray[np.intp], slice]:
        """Return block-relative row indices and the slice of ``self.at`` inside ``rows``."""
        own = slice(*np.searchsorted(self.at, (rows.start, rows.stop)))
        return self.at[own] - rows.start, own

    def add(self, eta: NDArray[np.float64], rows: slice, seed: int) -> None:
        """Add between-level draws ``q' F z`` in place to ``eta`` ``(rows, draws)``, keyed by level."""
        at, own = self.within(rows)
        loadings = self.loadings[own]
        codes, levels = pd.factorize(self.labels[own])
        for code, level in enumerate(levels):
            its = codes == code
            key = repr((seed, *self.key, _plain(level))).encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.blake2b(key).digest(), "little"))
            drawn = rng.standard_normal((eta.shape[1], self.root.shape[1]))
            eta[at[its]] += loadings[its] @ self.root @ drawn.T


def _plain(label: Any) -> Any:
    """Canonicalise numeric-equal labels (such as ``5``, ``5.0``, ``np.int64(5)``) to one Python value."""
    label = label.item() if isinstance(label, np.generic) else label
    whole = isinstance(label, bool) or (isinstance(label, float) and label.is_integer())
    return int(label) if whole else label


def _new_levels(predictor: LinkPredictor, frame: EagerFrame) -> Iterator[_NewLevels]:
    """Yield ``_NewLevels`` for each term of ``predictor`` with unseen levels and a finite prior root."""
    compiled = predictor.predictor.compiled
    codes = prediction_design.label_columns(frame, [predictor.predictor], quiet=True)
    for name, prior in predictor.priors.items():
        curve = compiled.interaction_specs.get(name)
        if curve is None:
            labels, code = frame.column_array(name), codes[predictor.name, name]
        else:
            x, labels = frame.column_array(curve.variable), frame.column_array(curve.group)
            code = curve.validate_prediction_values(x, labels)[1]
        at = np.flatnonzero(code < 0)
        if at.size and prior.root is not None:
            loadings = np.ones((len(at), 1)) if curve is None else curve.marginal_basis(x[at])
            its = np.asarray(labels, dtype=object)[at]
            yield _NewLevels((predictor.name, name), prior.root, at, its, loadings)


class RowDraws:
    """Per-row adjustments applied to posterior linear-predictor draws beside ``x' beta``.

    For each unseen level of a random effect or ``fs`` factor smooth, draws one effect from
    the between-level prior keyed by ``(seed, parameter, term, level)`` so identical levels
    receive identical draws regardless of frame order, chunking, or refit. Entries marked in
    ``held`` (shape ``(rows, parameters)``) stay pinned at the fitted predictor so
    undetermined rows cannot fail evaluation.

    On rows where a ``size`` predictor with terms has no valid log-scale normal approximation
    (``_loose_sizes``), draws step ``1 / theta`` along its tangent at the fit and floor it at
    ``0`` (the Poisson limit, where the likelihood is regular), matching ``draw_the_tail_index``.
    A ``tail`` predictor whose log-scale SE exceeds ``_LOOSE_SIZE`` or is unavailable steps
    ``theta`` itself along its tangent, floored at ``0``.

    When ``stretch`` (``draw_stretch``) is supplied, scales each row's draw deviation from its
    fitted predictor to match Student's t interval endpoints.
    """

    def __init__(
        self,
        fitted: Any,
        frame: EagerFrame,
        seed: int,
        held: NDArray[np.bool_] | None = None,
        stretch: NDArray[np.float64] | None = None,
    ) -> None:
        self._seed, self._held, self._loose = seed, held, _loose_sizes(fitted, frame)
        self._stretch = stretch
        self._links = [state.link for state in fitted.layout.predictors]
        # A tail parameter is regular at 0 itself, whereas a size parameter is regular in 1 / theta.
        roles = [parameter.role for parameter in fitted.family.parameters]
        self._sign = [-1.0 if role == "tail" else 1.0 for role in roles]
        self._new: Sequence[tuple[_NewLevels, ...]] = [
            tuple(_new_levels(predictor, frame)) for predictor in link_predictors(fitted)
        ]

    def settle(
        self, eta: NDArray[np.float64], rows: slice, index: int, at_fit: Callable[[], NDArray]
    ) -> Callable[[], NDArray]:
        """Apply unseen-level draws and undetermined-row holds in place to ``eta`` ``(rows, draws)``.

        Returns a callable supplying expansion points for ``delta_inverse`` on bounded links:
        fitted predictors for known levels, and the adjusted ``eta`` itself on unseen-level
        rows so between-level draws transform through the link's own inverse rather than a
        tangent around the middle level.
        """
        link, new = self._links[index], self._new[index]
        between = cast("Callable | None", declared(link, "delta_inverse"))
        its = np.concatenate([np.zeros(0, dtype=np.intp), *(one.within(rows)[0] for one in new)])
        if between is not None and its.size:
            eta[its] = link.link(between(eta[its], at_fit()[its]))
        for one in new:
            one.add(eta, rows, self._seed)
        if self._stretch is not None:
            fit = at_fit()
            eta[...] = fit + self._stretch[rows, index, None] * (eta - fit)
        if (loose := self._loose[rows, index]).any():
            fit = at_fit()[loose]
            sign = self._sign[index]
            eta[loose] = fit + sign * _by_the_inverse(sign * (eta[loose] - fit))
        held = None if self._held is None else self._held[rows, index]
        if held is not None and held.any():
            eta[held] = at_fit()[held]

        def about() -> NDArray:
            found = at_fit()
            if its.size:
                found = np.repeat(found, eta.shape[1], axis=1)
                found[its] = eta[its]
            return found

        return about
