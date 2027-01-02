"""Build-time separated-cell scan for distributional predictors.

Reuses the scalar path's exact indicator-block scan
(:mod:`superglm.diagnostics.separation`) once per predictor, on the terms
each compiled predictor recorded while its ``Categorical`` specs learned
their levels, using the response boundaries the family declares for that
predictor, along with the other main-effect levels carrying their own
coefficients: ``OrderedCategorical`` specials and numeric columns.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._link_display import link_name
from superglm._predictor_compiler import CompiledPredictorDesign
from superglm._warn import warn_caller
from superglm.diagnostics.separation import (
    RISE_ON_ZEROS,
    TEN_CLAIMS,
    UNITS,
    LevelClaims,
    SeparatedCurve,
    SeparatedLevels,
    SeparatedTerm,
    SeparationError,
    SeparationWarning,
    _format_labels,
    _held_rows,
    claims_held,
    emit_curve_separation,
    format_driven_curves,
    format_factor_smooth_canonical,
    format_factor_smooth_separation,
    format_separated_levels,
    format_separation_message,
    is_free_curve,
    level_lines,
    rises_on_zeros,
    rule_rows,
    scan_categorical_term,
    scan_interaction_term,
    scan_levels,
    separated_sets,
    separated_sets_of,
    separated_slopes,
    without_found,
)
from superglm.distributional.family import (
    CensoredSeparationFamily,
    ClassFamily,
    DistributionalFamily,
    FamilyLikelihoodPlan,
    ParameterSpec,
    ResponseBoundaryFamily,
    plan_observation,
)
from superglm.distributional.layout import StackedLayout
from superglm.distributional.observation import LEFT_CENSORED, RIGHT_CENSORED, ResponseBounds
from superglm.distributional.predictor import CompiledPredictor, of_predictor
from superglm.features import interaction
from superglm.features.driven_curves import driven_curves, predicted_on_driven
from superglm.features.interaction import CategoricalInteraction
from superglm.features.missing import BLOCK, blank_rows, numbers_of, reads_average, valued
from superglm.features.numeric import Numeric, two_values
from superglm.features.ordered_categorical import (
    OrderedCategorical,
    resolve_interaction_parent_of,
)
from superglm.features.random_effect import is_free_factor
from superglm.links import (
    CauchitLink,
    CloglogLink,
    IdentityLink,
    Link,
    LogitLink,
    LogLink,
    PowerLink,
    ProbitLink,
    SqrtLink,
    is_multiplicative,
    resolve_link,
)

# Inverse links that map the whole line strictly monotonically onto an open
# interval, so a parameter reaches an end of its range only as its linear
# predictor walks off.  A link whose range is closed or clamped at an end,
# such as sqrt (eta**2 >= 0) or a clamped power, reaches the end at a finite
# coefficient.
_OPEN_MONOTONE_LINKS = (IdentityLink, LogLink, LogitLink, ProbitLink, CloglogLink, CauchitLink)

SeparationPolicy = Literal["warn", "error", "ignore"]
SEPARATION_POLICIES: tuple[str, ...] = ("warn", "error", "ignore")


def validate_separation_policy(value: object) -> SeparationPolicy:
    """Return ``value`` unchanged when it names a supported separation policy."""

    if value not in SEPARATION_POLICIES:
        raise ValueError(f"separation must be one of {SEPARATION_POLICIES}; got {value!r}")
    return cast(SeparationPolicy, value)


def predictor_response_boundaries(
    family: DistributionalFamily,
    links: Sequence[Link],
) -> tuple[tuple[str, ...], ...]:
    """One response-boundary tuple per predictor; all empty without a declaration."""
    link_tuple = tuple(links)
    if not isinstance(family, ResponseBoundaryFamily):
        return tuple(() for _ in link_tuple)
    boundaries = tuple(tuple(boundary) for boundary in family.response_boundaries(link_tuple))
    if len(boundaries) != len(link_tuple):
        raise ValueError("family.response_boundaries must return one tuple per predictor")
    return boundaries


def class_predictors(family: DistributionalFamily) -> slice | None:
    """Return the predictor slice forming a shared-reference multinomial, or ``None``.

    Returns ``slice(None)`` for a :class:`ClassFamily` and ``family.class_predictors``
    where declared (for example the two boundary-odds predictors of ``BetaLSS``).
    """
    if isinstance(family, ClassFamily):
        return slice(None)
    return getattr(family, "class_predictors", None)


def _way_on_zeros(names: Collection[str], name: str, ends: Collection[str], link: Link) -> float:
    """Return how zero responses move ``name``'s predictor: ``1.0`` up, ``-1.0`` down, or ``0.0``.

    Zeros push dispersion and zero-probability predictors upwards, except on the cloglog link
    where ``log(-log P(0))`` falls; mean and size predictors move downwards. Parameters beside a
    separate zero-mass predictor (``zero``, ``zero_odds`` or ``one_odds``) ignore zero responses
    (``0.0``), so no fit-time rule bounds a zero-only end. Other predictors with ``"one"`` in
    ``ends`` (including multinomial classes of any label) read 0/1 outcomes, where 0 moves down.
    """
    if name in RISE_ON_ZEROS:
        return 1.0 if rises_on_zeros(name, link_name(link), ends) else -1.0
    return -1.0 if "one" in ends or {"zero", "zero_odds", "one_odds"}.isdisjoint(names) else 0.0


def level_claims(
    family: DistributionalFamily,
    response_ends: Sequence[tuple[str, ...]],
    y: NDArray,
    plan: FamilyLikelihoodPlan,
) -> dict[str, LevelClaims]:
    """Build per-parameter ``LevelClaims`` for distributional ``sz`` terms.

    Returns an empty dict when the mean predictor's link cannot reach a response boundary.
    Every predictor reads the same uncensored counts (or uncensored-row indicators for
    unbounded responses); censored rows contribute zero because one-sided limits do not bound
    a level's line.

    On the mean predictor, the fixed ridge weight is ``TEN_CLAIMS`` times the family's
    per-event log-mean Fisher information at its starting values (``_claim_information``);
    on other parameters it is ``TEN_CLAIMS`` directly, because per-event information on
    overdispersion or scale is too small to stabilise empty levels. For families without a
    named ``mean_parameter``, the first parameter acts as the mean.
    For class families, each class predictor acts as a binary logit on that class's weighted
    counts against the reference class's, with ``("zero", "one")`` boundaries and ridge weight
    scaled by the larger class's share. A zero-part predictor uses the same binary pair on
    positive responses against zeros: hurdle ``zero`` follows the mean-predictor rule, while
    ``extra_zero`` applies the stricter non-mean rule (more than ``TEN_CLAIMS`` of both)
    because only some of an inflated family's zeros are extra.
    """
    names, weights = [parameter.name for parameter in family.parameters], plan.weights.values

    def pair(own: NDArray, other: NDArray, on_mean: bool = True) -> LevelClaims:
        rarer, more = sorted((own.sum(), other.sum()))
        weight = TEN_CLAIMS * more / (rarer + more)
        return LevelClaims((own, other), ("zero", "one"), lambda: weight, on_mean)

    if isinstance(family, ClassFamily):
        counts = weights[:, None] * cast(Any, plan).counts
        return {name: pair(own, counts[:, -1]) for name, own in zip(names, counts.T, strict=False)}
    mean, bounds = (
        getattr(family, "mean_parameter", None) or names[0],
        plan_observation(plan).bounds,
    )
    zero_parts = [parameter.name for parameter in family.parameters if parameter.role == "zero"]
    if (read := getattr(family, "predictor_responses", None)) is not None and not zero_parts:
        # Scan each predictor on its own rows: odds predictors are binary logits, others read amounts.
        found = {}
        for name, own, ends in zip(names, read(y).T, response_ends, strict=True):
            hits, rest = weights * np.nan_to_num(own), weights * np.nan_to_num(1.0 - own)
            rows = (hits + rest > 0.0).astype(np.float64)
            found[name] = (
                pair(hits, rest)
                if "one" in ends
                else LevelClaims((rows,), (), lambda: TEN_CLAIMS, name == mean)
            )
        return found
    seen = np.ones(len(y)) if bounds is None else (bounds.side == 0).astype(np.float64)
    if not isinstance(family, ResponseBoundaryFamily):
        return {name: LevelClaims((seen,), (), lambda: TEN_CLAIMS, name == mean) for name in names}
    edges = dict(zip(names, response_ends, strict=True)).get(mean, ())
    if not edges:
        return {}
    held = claims_held(
        y * seen,
        weights,
        edges,
        amounts=not getattr(family, "count_response", False),
        replicated=plan.weights.provenance.contract.semantics == "frequency",
    )

    def on_the_mean() -> float:
        told = getattr(family, "_claim_information", lambda start: 1.0)
        return TEN_CLAIMS * told(family.initialize(y, plan).theta[0])

    found = {name: LevelClaims(held, edges, lambda: TEN_CLAIMS, on_mean=False) for name in names}
    found[mean] = LevelClaims(held, edges, on_the_mean)
    for name in zero_parts:
        found[name] = pair(weights * (y > 0.0), weights * (y == 0.0), on_mean=name == "zero")
    return found


def scanned_response(
    y: NDArray, bounds: ResponseBounds | None, family: DistributionalFamily | None = None
) -> NDArray[np.float64]:
    """``y`` as the scans for responses at 0 or 1 read it, a censored row's value being its limit.

    A censoring limit is not an exact observation, except on the boundary itself: Y <= 0 on
    a support that starts at 0 is Y = 0, and Y >= 1 on one that ends at 1 is Y = 1. Other
    limits read as 0.5, which is neither; censoring has its own scan.
    Families that implement ``predictor_responses(y)`` supply one column per predictor instead.
    """
    if (read := getattr(family, "predictor_responses", None)) is not None:
        return read(y)
    response = np.asarray(y, dtype=np.float64)
    if bounds is not None and (censored := bounds.censored_rows()).size:
        side, limit = bounds.side[censored], response[censored]
        at_zero = (side < 0) & (limit <= 0.0)
        at_one = (side > 0) & (limit >= 1.0)
        response = response.copy()
        response[censored] = np.where(at_zero, 0.0, np.where(at_one, 1.0, 0.5))
    return response


def curve_scan(
    family: DistributionalFamily,
    bounds: ResponseBounds,
    links: Sequence[Link],
    boundaries: Sequence[tuple[str, ...]],
    response: NDArray,
) -> tuple[Sequence[tuple[str, ...]], NDArray]:
    """``boundaries`` and ``response`` as the scan for ranges of a level's curve reads them.

    A right-censored row reads as infinite: a boundary of each predictor that every such row
    bounds from below only (``censored_recession``).
    """
    right = bounds.side == RIGHT_CENSORED
    if not right.any():
        return boundaries, response
    above = censored_recession(family, bounds, links)[right].all(axis=0)
    read = [(*at, "right-censored") if up else at for at, up in zip(boundaries, above, strict=True)]
    return read, np.where(right, np.inf, response)


def _scan_other_levels(
    design: CompiledPredictorDesign,
    name: str,
    frame: EagerFrame,
    response: NDArray,
    weights: NDArray,
    boundaries: tuple[str, ...],
    *,
    intercept: bool,
) -> list[SeparatedTerm]:
    """Return separated findings for non-``Categorical`` main effects with own coefficients:
    ``OrderedCategorical`` specials and two-value ``Numeric`` columns."""
    spec = design.specs[name]
    if isinstance(spec, OrderedCategorical):
        for group, matrix in zip(design.groups, design.design.group_matrices, strict=True):
            if group.feature_name == name and group.subgroup_type == "special":
                levels, codes = spec._fitted_specials, spec._special_codes(matrix)
                return scan_levels(
                    name, levels, codes, response, weights, boundaries, kind="specials"
                )
    if isinstance(spec, Numeric) and boundaries:
        column = frame.column_array(name)
        x = numbers_of(spec, column)
        ends = two_values(x[valued(spec, x)])
        if ends is not None:
            shown = column if column.dtype.kind in "biuf" else x
            values = shown[[np.argmax(x == end) for end in ends]].tolist()
            # Without an intercept, one value's rows can move alone only when the other value is 0.
            bounded = [] if intercept else [v for v, other in zip(values, ends[::-1]) if other]
            codes = np.where(np.isnan(x), -1, x == ends[1])
            return scan_levels(
                name, values, codes, response, weights, boundaries, bounded=bounded, kind="values"
            )
    return []


# Budget of float64 entries (128 MB) for the comparison table in _moved_against_reference.
_COMPARED_NUMBERS = 2**24


def _moved_against_reference(
    compiled: Sequence[CompiledPredictor],
    free: Sequence[NDArray],
    held: NDArray,
    asked: NDArray,
) -> tuple[NDArray, NDArray]:
    """Return ``(place, moved)`` marking where a joint recession moves each class's log odds.

    A direction ``d`` has one block per non-reference odds over its ``free`` columns
    (intercept first) and zero on the reference class (last in ``held``). It recedes when
    ``x_h d_h >= x_c d_c`` on each compared row for every held class ``h`` and other class
    ``c`` (Albert and Anderson 1984); ``moved[place[row], a]`` is true when some such ``d``
    moves class ``a`` strictly against the reference with one of them held. Only distinct
    row patterns are compared (``asked`` first, then an even sample up to the table limit):
    fewer rows only widen the cone, so ``False`` holds on all rows and unread patterns stay
    ``True``.
    """
    # Hash each row's held classes and free columns with fixed random multipliers to deduplicate rows.
    chance, reference = np.random.default_rng(0), held.shape[1] - 1
    number = held @ chance.random(held.shape[1])
    for predictor, own in zip(compiled, free):
        number += predictor.compiled.design.matvec(own[1:] * chance.random(len(own) - 1))
    _, first, place = np.unique(number, return_index=True, return_inverse=True)
    width = sum(len(own) for own in free)
    most = max(1, _COMPARED_NUMBERS // (held.shape[1] ** 2 * width))
    wanted = np.unique(place[asked])[:most]
    rest = np.setdiff1d(np.arange(len(first)), wanted)
    spread = np.linspace(0, len(rest) - 1, min(most - len(wanted), len(rest))).astype(np.intp)
    read = np.concatenate([wanted, rest[spread]])
    row, up, down = np.nonzero(held[first[read]][:, :, None] & ~np.eye(reference + 1, dtype=bool))
    ahead = []
    for at, (predictor, own) in enumerate(zip(compiled, free)):
        matrices = predictor.compiled.design.row_subset(first[read]).group_matrices
        X = np.hstack([np.ones((len(read), 1)), *(matrix.toarray() for matrix in matrices)])
        if own[0]:
            # Shifting columns leaves the recession cone unchanged when an intercept is present.
            X[:, 1:] -= X[:, 1:].min(axis=0)
        size = np.abs(X).max(axis=0)
        X = (X / np.where(size, size, 1.0))[:, own]
        ahead.append(((up == at).astype(np.float64) - (down == at))[:, None] * X[row])
    D = np.hstack(ahead)
    strict = D.any(axis=1)
    strict[strict] = _held_rows(D[strict])
    strict &= (up == reference) | (down == reference)
    moved = np.ones((len(first), reference), dtype=bool)
    moved[read] = False
    moved[read[row[strict]], (up + down - reference)[strict]] = True
    return place, moved


def _drop_finite(
    scanned: list[tuple[list, list]],
    compiled: Sequence[CompiledPredictor],
    free: Sequence[NDArray],
    held: NDArray,
) -> None:
    """Remove, in place, reference-side findings whose class's log odds cannot move jointly.

    Filters ``"one"`` level and cell findings (lacking the reference class) and reference-side
    slope findings (``slopes[1]``). A finding stays only when ``_moved_against_reference``
    moves its class's log odds on at least one of its rows.
    """
    lacking = [
        rows
        for by_term, slopes in scanned
        for rows in (
            *(r for *_, found in by_term for f in found if f.boundary == "one" for r in f.rows),
            *(item.rows for item in slopes[1]),
        )
    ]
    if not lacking:
        return
    place, moved = _moved_against_reference(compiled, free, held, np.concatenate(lacking))
    for at, (by_term, slopes) in enumerate(scanned):
        slopes[1] = [item for item in slopes[1] if moved[place[item.rows], at].any()]
        for *_, found in by_term:
            for i, f in enumerate(found):
                if f.boundary == "one":
                    own = [k for k, rows in enumerate(f.rows) if moved[place[rows], at].any()]
                    labels, rows = [f.labels[k] for k in own], tuple(f.rows[k] for k in own)
                    found[i] = replace(f, labels=labels, rows=rows)
            found[:] = [f for f in found if f.labels]


def scan_predictor_separation(
    compiled: Sequence[CompiledPredictor],
    frame: EagerFrame,
    y: NDArray,
    weights: NDArray,
    *,
    boundaries: Sequence[tuple[str, ...]],
    classes: slice | None = None,
) -> list[SeparatedTerm]:
    """Return separated levels and crossed cells on every predictor that can separate.

    ``classes`` selects the predictor slice forming one shared-reference multinomial
    (from :func:`class_predictors`), which is scanned jointly; any other predictor
    reads its own column of a 2D ``y`` independently, ignoring ``NaN`` rows.

    Each compiled predictor records its scannable terms with their built specs
    and raw columns, delegating the scan itself to the scalar path.
    ``OrderedCategorical`` specials and numeric terms are scanned from ``frame``, the
    training rows used to compile the predictors (``_scan_other_levels``,
    ``separated_slopes``). Per-level numeric slopes produce ``"slopes"`` findings that
    no separation policy refuses; held spline-by-factor curves are warned of here.
    """
    compiled_tuple = tuple(compiled)
    names = [predictor.name for predictor in compiled_tuple]
    boundary_tuple = tuple(tuple(boundary) for boundary in boundaries)
    if len(boundary_tuple) != len(compiled_tuple):
        raise ValueError("boundaries must supply one tuple per compiled predictor")
    weight_values = np.asarray(weights, dtype=np.float64)
    findings: list[SeparatedTerm] = []
    curves: list = []
    # Per-predictor scan results and their recorders, held until joint class filtering runs.
    scanned: list[tuple[list, list]] = []
    named_later: list[list] = []
    free: list[NDArray] = []
    # Read lazily: loading a fitted SuperLSS must not import the SuperGLM model package.
    from superglm.model.separated_levels import (
        clear_separated_sets,
        hold_blanks,
        record_separated_cells,
        record_separated_levels,
        record_separated_sets,
        record_separated_slopes,
        unnamed_curves,
    )

    joint = range(0) if classes is None else range(len(compiled_tuple))[classes]
    if classes is not None:
        # Presence share across all classes in each row (reference last), so mixed rows stay interior for numeric scans.
        there = np.column_stack((y[:, classes] > 0.0, (y[:, classes] < 1.0).any(axis=1)))
        share = there / np.maximum(there.sum(axis=1, keepdims=True), 1)
    for at, (predictor, predictor_boundaries) in enumerate(
        zip(compiled_tuple, boundary_tuple, strict=True)
    ):
        response, own_curves, by_term = of_predictor(y, at), [], []
        for term, spec in predictor.compiled.specs.items():
            if isinstance(spec, Numeric):  # Handled below by the shared slope scan.
                continue
            found = _scan_other_levels(
                predictor.compiled,
                term,
                frame,
                response,
                weight_values,
                predictor_boundaries,
                intercept=predictor.intercept,
            )
            if found:
                found = [replace(f, term=f"{predictor.name}:{term}") for f in found]
                by_term.append((record_separated_levels, spec, found))
        for record in predictor.compiled.separation_records:
            if record[0] == "curve":
                own_curves += record[2]
            elif record[0] == "cat":
                _, term, spec, column = record
                codes = predictor.compiled.scan_codes.pop(term, None)
                # A fit-time cap does not bound the rule-free covariance used for inference.
                found = scan_categorical_term(
                    f"{predictor.name}:{term}",
                    spec,
                    column,
                    response,
                    weight_values,
                    predictor_boundaries,
                    codes,
                    # Without an intercept the base mean is fixed, unless other terms span a
                    # constant (caught by ``separated_sets``).
                    bounded=()
                    if predictor.intercept or spec._base_level is None
                    else (spec._base_level,),
                )
                # An empty record too: it tells a scanned term from one saved before the record.
                by_term.append((record_separated_levels, spec, found))
            else:
                _, term, left_spec, right_spec, left, right, left_name, right_name = record
                found = scan_interaction_term(
                    f"{predictor.name}:{term}",
                    left_spec,
                    right_spec,
                    left,
                    right,
                    left_name,
                    right_name,
                    response,
                    weight_values,
                    predictor_boundaries,
                )
                crossed = predictor.compiled.interaction_specs[term]
                by_term.append((record_separated_cells, crossed, found))
        blocked = np.zeros(1 + predictor.compiled.design.p, dtype=bool)
        blocked[0] = not predictor.intercept
        for g in predictor.compiled.groups:
            spec = predictor.compiled.specs.get(g.feature_name)
            beside = g.subgroup_type in ("special", BLOCK)  # Levels off the curve have no penalty.
            blocked[1 + g.start : 1 + g.end] = not (
                beside
                or isinstance(spec, Numeric | None)
                or is_free_factor(spec)
                or is_free_curve(spec)
            )
        free.append(~blocked)
        way = _way_on_zeros(names, predictor.name, predictor_boundaries, predictor.link)
        # Rows a parameter does not read carry no more information than zeros it is not driven by.
        # For class families, test this class against all others, then the reference against all others.
        reads = [response if way else np.nan_to_num(response)]
        if at in joint:
            reads = [share[:, joint.index(at)], 1.0 - share[:, -1]]
        slopes = [
            separated_slopes(
                predictor.compiled.specs,
                predictor.compiled.interaction_specs,
                predictor.compiled.groups,
                predictor.compiled.design,
                read,
                weight_values,
                predictor_boundaries,
                blocked,
                halfway=True,
                rules=-way * rule_rows(predictor.compiled.groups, len(blocked)),
            )
            for read in reads
        ]
        scanned.append((by_term, slopes))
        named_later.append(own_curves)
    if classes is not None:
        held = there & (weight_values > 0.0)[:, None]
        _drop_finite(scanned[classes], compiled_tuple[classes], free[classes], held)
    for at, (predictor, own_curves, (by_term, slopes)) in enumerate(
        zip(compiled_tuple, named_later, scanned)
    ):
        own: list[SeparatedTerm] = []
        clear_separated_sets(predictor.compiled.specs, predictor.compiled.interaction_specs)
        for record, spec, found in by_term:
            own.extend(found)
            record(spec, found)
        of = predictor.compiled.specs, predictor.compiled.interaction_specs
        # Deduplicate by (term, boundary, labels): both class-family scans can flag the same values.
        numbers = {
            (f.term, f.boundary, *f.labels): replace(f, term=f"{predictor.name}:{f.term}")
            for f in record_separated_slopes(itertools.chain(*slopes), *of, frame)
        }
        hold_blanks(*of, predictor.compiled.groups, predictor.compiled.design, frame)
        own += numbers.values()
        # A class is driven to 0 wherever it is absent; the reference side depends on all classes
        # together (``_drop_finite``).
        response, sides = of_predictor(y, at), boundary_tuple[at]
        if at in joint:
            response, sides = share[:, joint.index(at)], ("zero",)
        told = [f for f in own if at not in joint or f.boundary == "zero"]
        left = without_found(weight_values, told)
        terms, design = (*of, predictor.compiled.groups), predictor.compiled.design
        sets = separated_sets(*terms, design, response, left, sides, ~free[at])
        findings += own
        for f, (named, _) in zip(record_separated_sets(sets, *terms), sets[1] if sets else ()):
            name, labels = f.term, [f"{predictor.name}:{f.term}"]
            # Without an intercept a base level can separate as a singleton set; reclassify it
            # as a level so ``policy="error"`` refuses it.
            base: list[Any] = [g.feature_name for g in terms[2] if named == ((g.start, None),)]
            spec: Any = of[0].get(base[0]) if base else None
            if spec is not None:
                f, name, labels = replace(f, kind="levels"), base[0], [spec._base_level]
            findings.append(replace(f, term=f"{predictor.name}:{name}", labels=labels))
        curves += _on_parameter(predictor, unnamed_curves(own_curves, predictor.compiled.specs))
    for predictor in compiled_tuple:
        predictor.compiled.scan_codes.clear()
    if findings and classes is not None:
        # Record labels where this class itself is absent (boundary "zero"); remaining findings lack the reference.
        for term, spec in _named_specs(compiled_tuple).items():
            absent = [f.labels for f in findings if (f.term, f.boundary) == (term, "zero")]
            spec._absent_at_fit = tuple(label for labels in absent for label in labels)
    emit_curve_separation(curves, "warn", parameter_effects=True)
    return findings


def _named_specs(compiled: Sequence[CompiledPredictor]) -> dict[str, Any]:
    """Every term's built spec under ``"parameter:term"``, as findings name it."""
    return {
        f"{predictor.name}:{term}": spec
        for predictor in compiled
        for terms in (predictor.compiled.specs, predictor.compiled.interaction_specs)
        for term, spec in terms.items()
    }


def _on_parameter(
    predictor: CompiledPredictor, curves: Sequence[SeparatedCurve]
) -> list[SeparatedCurve]:
    return [replace(curve, term=f"{predictor.name}:{curve.term}") for curve in curves]


def disclose_driven_curves(
    compiled: Sequence[CompiledPredictor],
    layout: StackedLayout,
    coefficients: NDArray,
    read: tuple[EagerFrame, NDArray, NDArray, Sequence[tuple[str, ...]]] | None,
) -> None:
    """Warn about boundary-driven ranges on fitted parameter curves, prefixed with their parameter name.

    ``read`` supplies ``(frame, y, weights, boundaries)`` from the fitted rows, or ``None``
    when separation disclosure is ignored.
    """
    found = []
    for at, (predictor, state) in enumerate(zip(compiled, layout.predictors, strict=True)):
        built, own = predictor.compiled, () if read is None else read[-1][at]
        multiplies = is_multiplicative(predictor.link)
        if not multiplies and "one" not in own:
            # Only multiplicative links scale the parameter directly; standalone zero parts
            # (the only non-log links with a "one" boundary) are read on their odds.
            for spec in built.interaction_specs.values():
                vars(spec).pop("_responses", None)
            continue
        beta = coefficients[state.coefficient_slice][int(predictor.intercept) :]
        up = _way_on_zeros([p.name for p in compiled], predictor.name, own, predictor.link) > 0.0
        # A ``ZeroCloglogLink`` is the cloglog link of the chance of a response above 0.
        link = None if multiplies else getattr(predictor.link, "_complement", predictor.link)
        how = {"rises": up, "upper": "one" if multiplies else "above", "link": link}
        curves = interaction.driven_curves(built.interaction_specs, built.groups, beta, **how)
        if read is not None:
            frame, y, weights, boundaries = read
            rows = of_predictor(y, at), weights, boundaries[at]
            of = built.specs, built.interaction_specs, built.groups, beta, frame, rows
            curves += driven_curves(*of, **how)
        found.extend(_on_parameter(predictor, curves))
    if found:
        warn_caller(format_driven_curves(found, parameter_effects=True), SeparationWarning)


def disclose_predictor_separation(
    findings: list[SeparatedTerm],
    compiled: Sequence[CompiledPredictor],
    weights: NDArray,
    *,
    classes: bool = False,
    note: str = "",
) -> None:
    """Warn about separated levels and crossed cells once the candidate fit is ready to publish.

    ``note`` appends a family-specific explanation of ``'all 0'`` and ``'all 1'`` beneath
    the shared warning text.
    """
    if findings:
        found = SeparatedLevels(findings, _named_specs(compiled), weights, None, None, None)
        message = format_separated_levels(level_lines(found), found, parameter_effects=True)
        if classes:
            message += (
                "\nFor class models, 'all 0' means no observation there has that class, and "
                "'all 1' means none has the reference class; pass reference= with a class "
                "present in every level."
            )
        message += f"\n{note}" if note else ""
        warn_caller(message, SeparationWarning)


def warn_on_separated_prediction(
    compiled: Sequence[CompiledPredictor],
    X: FrameLike | EagerFrame,
    *,
    parameters: tuple[str, ...] | None = None,
) -> None:
    """Collect the hits across predictors after scoring has validated the input."""
    asked = [p for p in compiled if parameters is None or p.name in parameters]
    recorded = [
        (predictor.name, name, spec)
        for predictor in asked
        for name, spec in predictor.compiled.specs.items()
        if getattr(spec, "_separated_levels_at_fit", ()) or getattr(spec, "_censored_at_fit", ())
    ]
    frame, driven = as_eager_frame(X), []
    for p in asked:
        of = p.compiled.specs, p.compiled.interaction_specs
        driven += predicted_on_driven(*of, frame, f"{p.name}:")
    _warn_of_sets([p.compiled for p in asked], frame)
    sets = [
        (p, name, spec)
        for p in asked
        for name, spec in p.compiled.specs.items()
        if getattr(spec, "_separated_sets_at_fit", ())
    ]
    if not (recorded or driven or sets):
        return
    from superglm.model.separated_levels import (
        predicted_beyond,
        predicted_ranges,
        predicted_separated_levels,
        warn_separated_predictions,
    )

    met = [
        ("ranges", f"{f'{p.name}:{name}'!r} {label}")
        for p, name, spec in sets
        for label in predicted_ranges(p.compiled.groups, name, spec, frame.column_array(name))
    ]
    told = [(f"{at}:{name}", spec, frame.column_array(name)) for at, name, spec in recorded]
    warn_separated_predictions(
        [hit for each in told if (hit := predicted_separated_levels(*each))] + met,
        [past for each in told if (past := predicted_beyond(*each))],
        driven,
    )
    censored = [
        finding
        for _, spec, values in told
        for finding in getattr(spec, "_censored_at_fit", ())
        if spec._predicted_levels(values).intersection(finding.labels)
    ]
    if censored:
        warn_caller(format_censored_separation_message(censored), SeparationWarning)


def _warn_of_sets(compiled: list, frame: EagerFrame) -> None:
    """Emit a ``NonEstimablePredictionWarning`` naming ``frame`` rows moved by any recorded separated set."""
    moving = [own for own in compiled if separated_sets_of(own.specs, own.interaction_specs)]
    if not moving:
        return
    from superglm.inference.undetermined import rows_on_sets
    from superglm.model.estimability_ops import (
        NonEstimablePredictionWarning,
        non_estimable_message,
    )
    from superglm.model.separated_levels import named_rows

    rows = np.any([rows_on_sets(own, frame) for own in moving], axis=0)
    for own in moving if rows.any() else ():  # A level or range is named by its own warning.
        view = SimpleNamespace(
            _specs=own.specs, _interaction_specs=own.interaction_specs, _groups=own.groups
        )
        rows &= ~named_rows(view, frame)
    rows = np.flatnonzero(rows)
    if rows.size:
        warn_caller(NonEstimablePredictionWarning(non_estimable_message(rows), rows))


def record_factor_smooth_levels(
    compiled: Sequence[CompiledPredictor],
    y: NDArray,
    weights: NDArray,
    *,
    boundaries: Sequence[tuple[str, ...]],
    policy: SeparationPolicy,
    stacklevel: int,
) -> None:
    """Record what the data identify of every ``sz`` term's levels, as SuperGLM's fit does.

    For each predictor's ``sz`` term without ``select=True``
    (``FactorSmooth._record_unidentified_levels``, read at prediction by
    ``prediction_design._score_interaction``): its thin and weightless
    levels, and, under the response boundaries the family declares for that
    predictor, the levels whose unpenalized line separates the response.  A
    dispersion predictor's walk runs the other way from a mean's (log phi to
    ``+inf`` on rows at zero), but its directions of recession are the
    negatives of a mean's on the same rows, with the same span.  Separated
    levels are named in a ``SeparationWarning`` unless the policy is
    ``"ignore"``; like SuperGLM it never refuses the fit.  A term no level of
    which identifies the population curve is named in a ``UserWarning``.
    """
    from superglm.features.factor_smooth import FactorSmooth, share_group_levels
    from superglm.group_matrix import FactorSmoothGroupMatrix

    response = np.asarray(y, dtype=np.float64)
    weight_values = np.asarray(weights, dtype=np.float64)
    for at, (predictor, predictor_boundaries) in enumerate(zip(compiled, boundaries, strict=True)):
        matrices = predictor.compiled.design.group_matrices
        for group, matrix in zip(predictor.compiled.groups, matrices, strict=True):
            spec = predictor.compiled.interaction_specs.get(group.feature_name)
            if not (
                isinstance(spec, FactorSmooth)
                and spec.basis == "sz"
                and not spec._selects_lines
                and isinstance(matrix, FactorSmoothGroupMatrix)
            ):
                continue
            name = f"{predictor.name}:{group.feature_name}"
            separated = spec._record_unidentified_levels(
                matrix, weight_values, of_predictor(response, at), tuple(predictor_boundaries)
            )
            if separated and policy != "ignore":
                labels = [spec._levels[code] for code in separated]
                warnings.warn(
                    format_factor_smooth_separation(name, labels, len(spec._levels)),
                    SeparationWarning,
                    stacklevel=stacklevel,
                )
            if spec._population_convention == "canonical":
                warnings.warn(
                    format_factor_smooth_canonical(name, bool(spec._separated_levels)),
                    UserWarning,
                    stacklevel=stacklevel,
                )
        interactions = predictor.compiled.interaction_specs
        share_group_levels(interactions[key] for key in predictor.compiled.interaction_order)


def _without(findings: list[SeparatedTerm], pinned: object) -> list[SeparatedTerm]:
    """``findings`` less the ``pinned`` label; a term left with none is dropped."""
    kept = [replace(f, labels=[label for label in f.labels if label != pinned]) for f in findings]
    return [f for f in kept if f.labels]


def _scan_design_cells(
    design: CompiledPredictorDesign,
    frame: EagerFrame,
    off_side: NDArray,
    weights: NDArray,
    *,
    intercept: bool,
) -> list[SeparatedTerm]:
    """The response-boundary scan of one design's categorical terms, with ``off_side`` as response.

    The scan walks a reference level along the intercept, so without one the
    reference level, and the cell of two reference levels, are pinned at the
    offset and not reported.
    """
    findings: list[SeparatedTerm] = []
    for name, spec in design.specs.items():
        if not is_free_factor(spec):
            findings.extend(
                _scan_other_levels(
                    design, name, frame, off_side, weights, ("zero",), intercept=intercept
                )
            )
            continue
        column = spec._canonical_level_labels(frame.column_array(name))
        found = scan_categorical_term(name, spec, column, off_side, weights, ("zero",))
        findings.extend(found if intercept else _without(found, spec._base_level))
    for name in design.interaction_order:
        ispec = design.interaction_specs[name]
        if not isinstance(ispec, CategoricalInteraction):
            continue
        p1, p2 = ispec.parent_names
        spec1, x1 = resolve_interaction_parent_of(
            ispec, design.specs.get(p1), frame.column_array(p1)
        )
        spec2, x2 = resolve_interaction_parent_of(
            ispec, design.specs.get(p2), frame.column_array(p2)
        )
        found = scan_interaction_term(
            name, spec1, spec2, x1, x2, p1, p2, off_side, weights, ("zero",)
        )
        pinned = (getattr(spec1, "_base_level", None), getattr(spec2, "_base_level", None))
        findings.extend(found if intercept else _without(found, pinned))
    return findings


def _default_link_class(parameter: ParameterSpec) -> type:
    default = parameter.default_link
    return type(default if isinstance(default, Link) else resolve_link(default, cast(Any, None)))


def _ends_only_at_infinity(link: Link) -> tuple[bool, bool]:
    """Whether a link reaches the (lower, upper) end of its range only as its predictor walks off.

    Sqrt and a positive power reach zero at a finite predictor and grow
    without bound only as it does; a negative power, clamped at a small
    positive predictor, reaches its upper end there and zero only at infinity.
    """
    if type(link) is SqrtLink:
        return False, True
    if type(link) is PowerLink:
        return link.power < 0.0, link.power > 0.0
    return False, False


def censored_recession(
    family: DistributionalFamily, bounds: ResponseBounds, links: Sequence[Link]
) -> NDArray[np.bool_]:
    """One flag per row and predictor, of link ``links``; all false without a declaration.

    A flag that is monotone in its parameter holds under a link that maps the
    line strictly monotonically onto an open interval: the level's likelihood
    is monotone in its coefficient, so its supremum is reached only as the
    predictor walks off.  Such flags are read on the parameter's default link
    class and on those links; a link that reaches an end of its range at a
    finite coefficient, such as sqrt, leaves the level a finite estimate there.
    A built-in family's flag rises with its parameter on a right-censored row
    and falls on a left-censored one, so on a link that reaches only one end
    at infinity it is read on the side that walks to that end; a family's own
    flags declare no direction and are not read there.  A parameter the
    family names in ``censored_recession_link_sensitive`` has flags that are
    not monotone; there a bounded link, such as a logit on a
    scale, can stop short of the limit, so those flags are read only on the
    parameter's default link class.
    """
    shape = (bounds.n_rows, len(links))
    if not isinstance(family, CensoredSeparationFamily):
        return np.zeros(shape, dtype=bool)
    flags = np.asarray(family.censored_recession(bounds))
    if flags.shape != shape or flags.dtype != np.bool_:
        raise ValueError("family.censored_recession must return one boolean per row and predictor")
    parameters = tuple(family.parameters)
    sensitive = getattr(family, "censored_recession_link_sensitive", ())
    if isinstance(sensitive, str) or not set(sensitive) <= {p.name for p in parameters}:
        raise ValueError(
            f"{type(family).__name__}.censored_recession_link_sensitive must be a tuple of "
            f"the family's parameter names, got {sensitive!r}"
        )
    method = getattr(type(family), "censored_recession", None)
    built_in = str(getattr(method, "__module__", "")).startswith("superglm.")
    readable = np.zeros(shape, dtype=bool)
    for column, (parameter, link) in enumerate(zip(parameters, links, strict=True)):
        if type(link) is _default_link_class(parameter) or (
            parameter.name not in sensitive and type(link) in _OPEN_MONOTONE_LINKS
        ):
            readable[:, column] = True
        elif built_in and parameter.name not in sensitive:
            lower, upper = _ends_only_at_infinity(link)
            readable[:, column] = ((bounds.side == RIGHT_CENSORED) & upper) | (
                (bounds.side == LEFT_CENSORED) & lower
            )
    return flags & readable


def scan_censored_separation(
    compiled: Sequence[CompiledPredictor],
    frame: EagerFrame,
    bounds: ResponseBounds,
    weights: NDArray,
    *,
    recession: NDArray[np.bool_],
) -> list[SeparatedTerm]:
    """Levels and crossed cells whose rows are all censored on one side and flagged.

    The data bound such a cell's response from one side only, so on a
    predictor along which each of its rows' bound probabilities nears its
    supremum only at infinity (``recession``, per row and predictor) its
    likelihood keeps rising as its effect walks off, as a cell on a response
    boundary does.  The scan is the response-boundary scan on the indicator of
    rows that are not both censored on that side and flagged.  When every
    weighted row is, a predictor's intercept is that level, holding every
    row, and the predictor itself is reported in place of its cells.
    """
    findings: list[SeparatedTerm] = []
    weighted = np.asarray(weights) > 0
    for value, label in ((RIGHT_CENSORED, "right-censored"), (LEFT_CENSORED, "left-censored")):
        censored = bounds.side == value
        for index, predictor in enumerate(compiled):
            on_side = censored & recession[:, index]
            if not np.any(on_side):
                continue
            if predictor.intercept and np.all(on_side[weighted]):
                findings.append(SeparatedTerm(predictor.name, "intercept", label, ["intercept"], 1))
                continue
            findings.extend(
                replace(finding, term=f"{predictor.name}:{finding.term}", boundary=label)
                for finding in _scan_design_cells(
                    predictor.compiled,
                    frame,
                    np.where(on_side, 0.0, 1.0),
                    weights,
                    intercept=predictor.intercept,
                )
            )
    for predictor in compiled:
        for name, spec in predictor.compiled.specs.items():
            # Record affected levels for prediction warnings, dropping training row indices.
            spec._censored_at_fit = tuple(
                replace(finding, rows=())
                for finding in findings
                if finding.term == f"{predictor.name}:{name}"
            )
    return findings


def format_censored_separation_message(findings: list[SeparatedTerm]) -> str:
    """Format the censoring-separation message naming each affected term and its remedies."""
    n_total = sum(len(f.labels) for f in findings)
    what = (
        "level(s), value(s), cell(s) or intercept(s)"
        if any(f.kind == "intercept" for f in findings)
        else "level(s), value(s) or cell(s)"
    )
    lines = [
        f"Censoring separation: {n_total} {what} have rows censored on one side "
        "only, so the data bound their response from that side and their maximum-likelihood "
        "effects on the predictors named below run to infinity. The fit stops at an arbitrary "
        "value for them, and their predictions are not estimates."
    ]
    for f in findings:
        if f.kind == "intercept":
            lines.append(
                f"  {f.term!r}: every row is {f.boundary}, so its intercept has no finite estimate"
            )
            continue
        lines.append(
            f"  {f.term!r}: {len(f.labels)} of {f.n_occupied} {UNITS[f.kind]} have only "
            f"{f.boundary} rows: {_format_labels(f.labels)}"
        )
    lines.append(
        "Remedies: fit the term as a RandomEffect (its ridge bounds every level or value), "
        "group categorical levels or crossed cells with neighbours "
        "(collapse_levels / Categorical(grouping=...)), or add rows whose response was observed. "
        "Set separation='warn' to fit with a warning, or 'error' to refuse."
    )
    return "\n".join(lines)


def apply_separation_policy(
    findings: Sequence[SeparatedTerm],
    policy: SeparationPolicy,
    *,
    formatter: Callable[[list[SeparatedTerm]], str] = format_separation_message,
) -> None:
    """Warn, refuse, or ignore separation findings as on the scalar path.

    Per-level slopes and joint factor sets are warned rather than refused under
    ``policy="error"``, matching ``SuperGLM`` (``REFUSED``).
    """
    if policy == "error":
        findings = [finding for finding in findings if finding.kind not in ("slopes", "sets")]
    if not findings or policy == "ignore":
        return
    message = formatter(list(findings))
    if policy == "error":
        levels = any(finding.kind in ("levels", "cells") for finding in findings)
        raise SeparationError(message, levels=levels)
    warn_caller(message, SeparationWarning)


def name_levels_of_ones(
    predictor: CompiledPredictor, frame: EagerFrame, y: NDArray, weights: NDArray, policy: Any
) -> None:
    """Apply ``policy`` to count-hurdle ``mean`` terms whose positive counts are all 1.

    A zero-truncated count law on ``{1, 2, ...}`` has a finite mean estimate only where at least
    one positive count exceeds 1 (Barndorff-Nielsen 1978, *Information and Exponential Families
    in Statistical Theory*, Theorem 9.13). Zero responses are excluded from this scan (zeroed in
    ``above``) so all-zero levels remain with ``scan_predictor_separation``. Nothing is recorded
    on the term specs because predictions remain valid and the zero-probability predictor still
    supplies interval uncertainty.
    """
    design, above = predictor.compiled, np.where(y > 0.0, weights, 0.0)
    more = (y > 1.0) & (weights > 0.0)

    def tied(name: str, spec: Any) -> bool:
        # An averaged blank row carries a share of every level, special or value, so a
        # positive-weight blank row with count > 1 keeps every mean estimate finite.
        averaged = spec is not None and reads_average(spec)
        return averaged and bool(np.any(more & blank_rows(spec, frame.column_array(name))))

    found = _scan_design_cells(design, frame, y - 1.0, above, intercept=predictor.intercept)
    found = [each for each in found if not tied(each.term, design.specs.get(each.term))]
    named = "; ".join(f"'{predictor.name}:{f.term}' {_format_labels(f.labels)}" for f in found)
    message = (
        "Every positive count is 1 in these levels, cells, specials or values, so the data "
        f"provide no finite estimate for the count law's mean there: {named}. Unless constrained "
        "by a fit-time rule, that mean approaches 0 and predicted positive counts equal 1; "
        "the zero probability is estimated normally. If an affected level is the reference "
        "level, choose another with base= (otherwise the other levels of that factor also have "
        "no finite estimate). To obtain a finite estimate, group levels with neighbours "
        "(collapse_levels or Categorical(grouping=...)), fit a factor as a RandomEffect, or "
        "remove an affected numeric column. Pass separation='warn' to fit with a warning, "
        "'error' to refuse, or 'ignore' to silence."
    )
    apply_separation_policy(found, policy, formatter=lambda _: message)


__all__ = [
    "SEPARATION_POLICIES",
    "SeparationPolicy",
    "apply_separation_policy",
    "censored_recession",
    "curve_scan",
    "format_censored_separation_message",
    "level_claims",
    "predictor_response_boundaries",
    "record_factor_smooth_levels",
    "scan_censored_separation",
    "scan_predictor_separation",
    "scanned_response",
    "validate_separation_policy",
]
