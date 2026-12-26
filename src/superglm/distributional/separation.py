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
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Literal, cast

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._predictor_compiler import CompiledPredictorDesign
from superglm._warn import warn_caller
from superglm.diagnostics.separation import (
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
    level_lines,
    scan_categorical_term,
    scan_interaction_term,
    scan_levels,
    separated_slopes,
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
from superglm.features.categorical import Categorical
from superglm.features.interaction import CategoricalInteraction, driven_curves
from superglm.features.missing import numbers_of, valued
from superglm.features.numeric import Numeric, two_values
from superglm.features.ordered_categorical import (
    OrderedCategorical,
    resolve_interaction_parent_of,
)
from superglm.group_matrix import CategoricalGroupMatrix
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
    for name in [parameter.name for parameter in family.parameters if parameter.role == "zero"]:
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
                specials = [spec._special_display[j] for j in spec._active_special_cols]
                # Averaged blank rows store the block by distinct rows rather than one-hot codes.
                coded = isinstance(matrix, CategoricalGroupMatrix)
                places = matrix.codes if coded else cast(Any, matrix).bin_idx
                codes = np.where(places < len(specials), places, -1)
                return scan_levels(
                    name, specials, codes, response, weights, boundaries, kind="specials"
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


def _lifted_together(raised: Sequence[tuple[int, NDArray, NDArray]], there: NDArray) -> NDArray:
    """Return which single-class recession candidates participate in a joint recession direction.

    Each entry in ``raised`` is ``(predictor, rows, moves)`` for a direction found against
    the reference class alone; ``there`` marks which classes appear in each row (reference
    last). A non-negative combination is a joint recession direction when every present
    class rises at least as much as every other class on each row (Albert and Anderson
    1984); candidates given zero weight in all such directions have finite estimates.
    """
    at, rows, moves = zip(*raised)
    shape = len(there), len(raised)
    which = np.repeat(np.arange(len(raised)), [len(own) for own in rows])
    moved = sp.csr_array((np.concatenate(moves), (np.concatenate(rows), which)), shape)
    asked = np.flatnonzero(abs(moved).max(axis=1).toarray())
    moved, there = moved[asked], there[asked]
    moved = sp.diags_array(1.0 / abs(moved).max(axis=1).toarray().ravel()) @ moved
    # Deduplicate rows with identical scaled move vectors and present classes.
    key = np.column_stack([moved @ np.random.default_rng(0).random(len(raised)), there])
    distinct = np.unique(key, axis=0, return_index=True)[1]
    moved, there = moved[distinct], there[distinct]
    kept = np.zeros(len(raised), dtype=bool)
    part = connected_components(moved.T @ moved, directed=False)[1]
    for own in (np.flatnonzero(part == label) for label in np.unique(part)):
        used = np.flatnonzero(abs(moved[:, own]).sum(axis=1))
        rise = np.zeros((len(used), there.shape[1], len(own)))
        rise[:, np.array(at)[own], np.arange(len(own))] = moved[used][:, own].toarray()
        row, held, other = np.nonzero(there[used][:, :, None] & ~np.eye(there.shape[1], dtype=bool))
        ahead = rise[row, held] - rise[row, other]
        ahead = np.vstack([ahead[ahead.any(axis=1)], np.eye(len(own))])
        kept[own] = _held_rows(ahead)[-len(own) :]
    return kept


def _without_unlifted(scanned: list[tuple[list, list]], there: NDArray) -> list[tuple[list, list]]:
    """Filter a class-family scan to drop reference-only candidates without a joint recession direction.

    Drops levels, cells and slopes flagged only for lacking the reference class when
    ``_lifted_together`` shows no joint direction across present classes can lift them.
    """
    raised = [
        (at, rows, moves)
        for at, (by_term, slopes) in enumerate(scanned)
        for rows, moves in (
            *(
                (r, np.ones(len(r)))
                for *_, fs in by_term
                for f in fs
                if f.boundary == "one"
                for r in f.rows
            ),
            *((item.rows, item.moves[:, -1]) for item in slopes[1]),
        )
    ]
    if not raised:
        return scanned
    kept = iter(_lifted_together(raised, there).tolist())

    def left(found: list[SeparatedTerm]) -> list[SeparatedTerm]:
        out = []
        for f in found:
            own = [(a, r) for a, r in zip(f.labels, f.rows) if f.boundary != "one" or next(kept)]
            if own:
                labels, rows = zip(*own)
                out.append(replace(f, labels=list(labels), rows=rows))
        return out

    return [
        (
            [(record, spec, left(found)) for record, spec, found in by_term],
            [slopes[0], [item for item in slopes[1] if next(kept)]],
        )
        for by_term, slopes in scanned
    ]


def scan_predictor_separation(
    compiled: Sequence[CompiledPredictor],
    frame: EagerFrame,
    y: NDArray,
    weights: NDArray,
    *,
    boundaries: Sequence[tuple[str, ...]],
) -> list[SeparatedTerm]:
    """Return separated levels and crossed cells on every predictor that can separate.

    Each compiled predictor records its scannable terms with their built specs
    and raw columns, delegating the scan itself to the scalar path.
    ``OrderedCategorical`` specials and numeric terms are scanned from ``frame``, the
    training rows used to compile the predictors (``_scan_other_levels``,
    ``separated_slopes``). Per-level numeric slopes produce ``"slopes"`` findings that
    no separation policy refuses; held spline-by-factor curves are warned of here.
    """
    compiled_tuple = tuple(compiled)
    boundary_tuple = tuple(tuple(boundary) for boundary in boundaries)
    if len(boundary_tuple) != len(compiled_tuple):
        raise ValueError("boundaries must supply one tuple per compiled predictor")
    weight_values = np.asarray(weights, dtype=np.float64)
    findings: list[SeparatedTerm] = []
    curves: list = []
    # Per-predictor scan results and their recorders, held until joint class filtering runs.
    scanned: list[tuple[list, list]] = []
    named_later: list[list] = []
    # Read lazily: loading a fitted SuperLSS must not import the SuperGLM model package.
    from superglm.model.separated_levels import (
        record_separated_cells,
        record_separated_levels,
        record_separated_slopes,
        unnamed_curves,
    )

    if y.ndim > 1:
        # Presence share across all classes in each row (reference last), so mixed rows stay interior for numeric scans.
        there = np.column_stack((y > 0.0, (y < 1.0).any(axis=1)))
        share = there / np.maximum(there.sum(axis=1, keepdims=True), 1)
    for at, (predictor, predictor_boundaries) in enumerate(
        zip(compiled_tuple, boundary_tuple, strict=True)
    ):
        response, own_curves, by_term = of_predictor(y, at), [], []
        n_terms = len(predictor.compiled.specs) + len(predictor.compiled.interaction_specs)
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
                    # Without an intercept the base is pinned only when nothing else
                    # in the predictor can carry a constant (a numeric column of ones).
                    bounded=() if predictor.intercept or n_terms > 1 else (spec._base_level,),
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
            blocked[1 + g.start : 1 + g.end] = not isinstance(spec, Categorical | Numeric | None)
        # For class families, test this class against all others, then the reference against all others.
        reads = [response] if y.ndim == 1 else [share[:, at], 1.0 - share[:, -1]]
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
            )
            for read in reads
        ]
        scanned.append((by_term, slopes))
        named_later.append(own_curves)
    if y.ndim > 1:
        scanned = _without_unlifted(scanned, there)
    for predictor, own_curves, (by_term, slopes) in zip(compiled_tuple, named_later, scanned):
        for record, spec, found in by_term:
            findings.extend(found)
            record(spec, found)
        of = predictor.compiled.specs, predictor.compiled.interaction_specs
        # Deduplicate by (term, boundary, labels): both class-family scans can flag the same values.
        numbers = {
            (f.term, f.boundary, *f.labels): replace(f, term=f"{predictor.name}:{f.term}")
            for f in record_separated_slopes(itertools.chain(*slopes), *of, frame)
        }
        findings += numbers.values()
        curves += _on_parameter(predictor, unnamed_curves(own_curves, predictor.compiled.specs))
    for predictor in compiled_tuple:
        predictor.compiled.scan_codes.clear()
    if findings and y.ndim > 1:
        # Record labels where this class itself is absent (boundary "zero"); remaining findings lack the reference.
        for term, spec in _named_specs(compiled_tuple).items():
            own = [f.labels for f in findings if (f.term, f.boundary) == (term, "zero")]
            spec._absent_at_fit = tuple(label for labels in own for label in labels)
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
    compiled: Sequence[CompiledPredictor], layout: StackedLayout, coefficients: NDArray
) -> None:
    """Warn of the spline-by-factor ranges a fit drove to almost nothing, with their parameter."""
    found = []
    for predictor, state in zip(compiled, layout.predictors, strict=True):
        if not is_multiplicative(predictor.link):
            # Only there is a curve's move a multiple of the prediction.
            for spec in predictor.compiled.interaction_specs.values():
                vars(spec).pop("_responses", None)
            continue
        beta = coefficients[state.coefficient_slice][int(predictor.intercept) :]
        # Responses of 0 send a dispersion to infinity, and a mean or a size to 0.
        curves = driven_curves(
            predictor.compiled.interaction_specs,
            predictor.compiled.groups,
            beta,
            rises=predictor.name == "dispersion",
        )
        found.extend(_on_parameter(predictor, curves))
    if found:
        warn_caller(format_driven_curves(found, parameter_effects=True), SeparationWarning)


def disclose_predictor_separation(
    findings: list[SeparatedTerm],
    compiled: Sequence[CompiledPredictor],
    weights: NDArray,
    *,
    classes: bool = False,
) -> None:
    """Warn about levels and crossed cells once the candidate is ready to publish."""
    if findings:
        found = SeparatedLevels(findings, _named_specs(compiled), weights, None, None, None)
        message = format_separated_levels(level_lines(found), found, parameter_effects=True)
        if classes:
            message += (
                "\nFor class models, 'all 0' means no observation there has that class, and "
                "'all 1' means none has the reference class; pass reference= with a class "
                "present in every level."
            )
        warn_caller(message, SeparationWarning)


def warn_on_separated_prediction(
    compiled: Sequence[CompiledPredictor],
    X: FrameLike | EagerFrame,
    *,
    parameters: tuple[str, ...] | None = None,
) -> None:
    """Collect the hits across predictors after scoring has validated the input."""
    recorded = [
        (predictor.name, name, spec)
        for predictor in compiled
        if parameters is None or predictor.name in parameters
        for name, spec in predictor.compiled.specs.items()
        if getattr(spec, "_separated_levels_at_fit", ()) or getattr(spec, "_censored_at_fit", ())
    ]
    if not recorded:
        return

    from superglm.model.separated_levels import (
        predicted_beyond,
        predicted_separated_levels,
        warn_separated_predictions,
    )

    frame = as_eager_frame(X)
    told = [(f"{at}:{name}", spec, frame.column_array(name)) for at, name, spec in recorded]
    warn_separated_predictions(
        [hit for each in told if (hit := predicted_separated_levels(*each))],
        [past for each in told if (past := predicted_beyond(*each))],
    )
    censored = [
        finding
        for _, spec, values in told
        for finding in getattr(spec, "_censored_at_fit", ())
        if spec._predicted_levels(values).intersection(finding.labels)
    ]
    if censored:
        warn_caller(format_censored_separation_message(censored), SeparationWarning)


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
        if not isinstance(spec, Categorical):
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
    stacklevel: int,
    formatter: Callable[[list[SeparatedTerm]], str] = format_separation_message,
) -> None:
    """Warn, refuse, or ignore separation findings as on the scalar path; per-level slopes are never refused."""
    if policy == "error":
        findings = [finding for finding in findings if finding.kind != "slopes"]
    if not findings or policy == "ignore":
        return
    message = formatter(list(findings))
    if policy == "error":
        levels = any(finding.kind in ("levels", "cells") for finding in findings)
        raise SeparationError(message, levels=levels)
    warnings.warn(message, SeparationWarning, stacklevel=stacklevel)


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
