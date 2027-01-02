"""Non-estimable prediction contrasts, unseen-level prior variance, and prediction notices.

Every prediction figure is a linear contrast ``t`` over ``(intercept, coefficients)``
(``inference.prediction_errors``). ``Directions`` flags contrasts projecting onto
directions determined by neither the training rows nor the smoothing penalties, using
the same scale and tolerance as ``model.estimability_ops``. ``read_inputs`` flags
loadings on levels, level pairs, or curves without training rows or with boundary-only
responses, and adds the prior variance ``q' G q`` for unseen levels of a random effect
or ``basis="fs"`` factor smooth. ``warn_of`` emits one consolidated warning per call.

Not here: assembling contrasts and computing standard errors (``prediction_errors.fill``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, partial
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

from superglm._frame import EagerFrame
from superglm._row_arrays import label_values
from superglm._warn import warn_caller
from superglm.diagnostics.separation import dense_directions, separated_sets_of
from superglm.distributional.prediction_design import (
    DesignReader,
    DesignRows,
    interaction_parent_columns,
)
from superglm.features.categorical import (
    Categorical,
    _codes_against,
    _route_unseen_to_group,
    unseen_routing_quiet,
)
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.interaction import (
    CategoricalInteraction,
    PolynomialCategorical,
    SplineCategorical,
)
from superglm.features.missing import (
    LEVEL,
    averaged_codes,
    numbers_of,
    reads_average,
    without_level,
)
from superglm.features.numeric import Numeric
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.random_effect import RandomEffect, is_free_factor
from superglm.solvers.rank import _earliest_representatives

#: Sentinel key for whole-row figures; per-term figures are keyed by term name.
ROW = object()

#: Base wording per cause; the term name, affected levels, and row counts follow.
_SAID = {
    "aliased": "terms the training rows cannot tell apart",
    "limit": "parameter at a limit of its range in training (no finite effect)",
    "clusters": "terms informed by a single cluster or stretch of labels",
    "unclaimed": "terms separated only by training rows whose responses are all 0, all 1 or never 0 (no finite effect)",
    "no_claims": "training responses are all 0, all 1 or never 0 (no finite effect)",
    "beyond": "value past the last with responses off the boundary, read at that value",
    "base": "unseen level predicted at the base level",
    "group": "unseen level predicted at the group named by unseen=",
    "no_rows": "declared level with no training rows, predicted with no level effect",
    "pair": "pair of levels never seen together in training",
    "stretch": "curve evaluated on a range with no training rows for this level",
    "common": "unseen level, predicted at the common curve",
    "thin": "level whose training rows do not settle its whole curve (too few, or responses all 0 or all 1), so the common curve fills in what they leave open",
    "new": "unseen level predicted at the middle level",
    "flat": "unseen level predicted at the middle level",
    "no_prior": "unseen level predicted at the middle level",
}

#: Additional clause appended when standard errors, intervals, or posterior draws are requested.
_SAID_OF_ERRORS = {
    "new": ", standard errors and intervals include the spread between levels",
    "flat": ", the fit found no spread between levels so standard errors and intervals are too narrow",
    "no_prior": ", smoothing parameter is 0 so no spread can be added",
}

#: Maximum number of levels or pairs named per term before summarising the remainder.
_NAMED = 5


@dataclass(frozen=True)
class Directions:
    """Undetermined directions over ``(intercept, coefficients)`` and their contrast-norm scale.

    A contrast ``t`` is flagged when ``||t N|| > tol * ||t||`` with
    ``||t||^2 = max(size @ t^2 - 2 * t_0 * (t @ cross), floor * t_0^2)``.
    ``terms`` names the terms moved by ``null``; ``cause`` is ``"aliased"``,
    ``"limit"`` or ``"unclaimed"`` (directions separated only by boundary-only rows). When ``size``
    has the same shape as ``null`` (its elementwise squares), each direction is exact
    and tested individually.
    """

    terms: tuple[Any, ...]
    null: NDArray[np.float64]
    size: NDArray[np.float64]
    cross: NDArray[np.float64] | None = None
    floor: float = 0.0
    cause: str = "aliased"

    def open_in(self, rows: DesignRows) -> NDArray[np.bool_]:
        from superglm.model.estimability_ops import HELD_TOLERANCE, PREDICTION_TOLERANCE

        along, size = rows @ self.null, rows.squares() @ self.size
        if size.ndim == 2:
            return np.any(np.abs(along) > HELD_TOLERANCE * (1.0 + np.sqrt(size)), axis=1)
        if self.cross is not None:
            first = rows @ np.eye(1, rows.width)[0]
            size = np.maximum(size - 2.0 * first * (rows @ self.cross), self.floor * first**2)
        return np.einsum("ij,ij->i", along, along) > PREDICTION_TOLERANCE**2 * size


@dataclass(frozen=True)
class LevelPrior:
    """Between-level prior root ``F`` (with covariance ``F F'``) and collapse check for one term.

    ``root`` is ``None`` when the smoothing parameter is zero (prior spread is unbounded).
    ``flat`` is queried lazily only when an unseen level appears, avoiding premature
    inference-record assembly.
    """

    root: NDArray[np.float64] | None = None
    flat: Callable[[], bool] = lambda: False


def prior_root(components: Sequence[Any], variances: Sequence[float]) -> NDArray | None:
    """Return a square root ``F`` of ``G = (sum_k Omega_k / tau_k^2)^-1``, or ``None``.

    Returns ``None`` if any variance component is non-finite. ``components`` holds either
    the single identity penalty of a random effect or the diagonal natural-basis penalties
    of a ``basis="fs"`` factor smooth.
    """
    if not np.all(np.isfinite(variances)):
        return None
    if components[0].penalty_kind == "identity":
        return np.sqrt(np.array([variances], dtype=np.float64))
    each = zip(components, variances, strict=True)
    return np.diag(1.0 / np.sqrt(sum(np.diag(one.omega_ssp) / its for one, its in each)))


@dataclass(frozen=True)
class Side:
    """One side of a prediction contrast: either a prediction block or its reference rows."""

    read: DesignReader
    rows: slice

    def column(self, name: Any) -> Any:
        return self.read.columns[name][self.rows]

    def values(self, name: Any, at: NDArray[np.intp]) -> NDArray:
        """Return raw column values at block positions ``at``, broadcasting a single-row side."""
        column = np.asarray(label_values(self.column(name)), dtype=object)
        return column[at if len(column) > 1 else np.zeros(len(at), dtype=np.intp)]


@dataclass
class Found:
    """Undetermined rows, added unseen-level variances, and warning causes for ``n`` rows.

    ``blank`` and ``added`` are keyed by term name when ``parts`` is true and by ``ROW``
    otherwise. ``named`` stores ``(cause, term, label, row)`` tuples so each row is
    counted once per cause.
    """

    n: int
    parts: bool = False
    blank: dict[Any, NDArray[np.bool_]] = field(default_factory=dict)
    added: dict[Any, NDArray[np.float64]] = field(default_factory=dict)
    named: set[tuple[str, Any, Any, int]] = field(default_factory=set)

    def open(self, term: Any, at: NDArray[np.intp]) -> None:
        figure = term if self.parts else ROW
        self.blank.setdefault(figure, np.zeros(self.n, dtype=np.bool_))[at] = True

    def add(self, term: Any, at: NDArray[np.intp], variance: NDArray) -> None:
        self.added.setdefault(term if self.parts else ROW, np.zeros(self.n))[at] += variance

    def name(self, cause: str, term: Any, labels: Iterable[Any], at: NDArray[np.intp]) -> None:
        rows = zip(labels, at.tolist(), strict=True)
        self.named.update((cause, term, label, row) for label, row in rows)

    def causes(self, predictor: str) -> Counter:
        """Count affected rows keyed by ``(cause, predictor, term, label)``."""
        return Counter((cause, predictor, term, label) for cause, term, label, _ in self.named)


@dataclass(frozen=True)
class _Factor:
    """Integer-coded categorical levels across sides (0 for base, fitted levels, then unseen).

    The trailing entry of ``labels`` and each mask represents an averaged blank's own
    effect, which no factor-level mask marks open. ``open`` maps each cause to a boolean mask
    over ``labels``; ``routed`` marks rows on each side whose unseen label mapped onto a
    configured group. ``crossed`` holds the codes used inside interactions, where averaged
    blank rows act like the base.
    """

    name: Any
    labels: list[Any]
    codes: list[NDArray[np.intp]]
    open: dict[str, NDArray[np.bool_]]
    routed: list[NDArray[np.bool_]]
    crossed: list[NDArray[np.intp]]


def _has_open_levels(spec: Any) -> bool:
    return isinstance(spec, Categorical) and bool(
        spec.unseen != "error" or spec._pinned_levels or spec._separated_levels_at_fit
    )


def _factor(spec: Categorical, name: Any, sides: Sequence[Side], n: int) -> _Factor:
    levels = [spec._base_level, *(level for level in spec._levels if level != spec._base_level)]
    new: dict[Any, int] = {}
    codes, routed = [], []
    for side in sides:
        labels = spec._canonical_level_labels(side.column(name))
        if spec._grouping is not None:
            with unseen_routing_quiet():
                labels = _route_unseen_to_group(labels, spec._grouping, spec._levels, None)
        code = np.array(_codes_against(labels, levels), dtype=np.intp)
        at = np.flatnonzero(code < 0)
        routed.append(np.broadcast_to((code < 0) & (spec.unseen != "base"), n))
        if spec.unseen == "base":
            its = side.values(name, at).tolist()
            code[at] = [new.setdefault(label, len(levels) + len(new)) for label in its]
        else:
            code[at] = levels.index(spec.unseen) if at.size else 0
        codes.append(np.broadcast_to(code, n))
    known = {"no_rows": spec._pinned_levels, "no_claims": spec._separated_levels_at_fit}
    opened = {
        cause: np.array([*(level in held for level in levels), *([False] * (len(new) + 1))])
        for cause, held in known.items()
    }
    opened["base"] = np.repeat([False, True, False], [len(levels), len(new), 1])
    crossed = codes
    if reads_average(spec):
        crossed = [np.where(code == levels.index(LEVEL), 0, code) for code in codes]
    return _Factor(name, [*levels, *new, LEVEL], codes, opened, routed, crossed)


def _alike(sides: Sequence[Side], name: Any, n: int) -> list[NDArray[np.intp]]:
    """Return integer codes for raw values of ``name`` across ``sides`` (equal codes mean equal values)."""
    columns = [np.asarray(side.column(name)) for side in sides]
    codes, _ = pd.factorize(np.concatenate(columns))
    ends = np.cumsum([len(column) for column in columns])[:-1]
    return [np.broadcast_to(code, n) for code in np.split(codes, ends)]


def _curve_codes(predictor, spec, sides: Sequence[Side], own: _Factor, n: int) -> list[NDArray]:
    """Return integer codes identifying equal basis rows of a level-by-continuous interaction.

    Code ``-1`` marks an all-zero basis row (for example outside a stretch or a zero
    numeric value), which carries no level loading. Evaluated only on rows touching an
    undetermined level or the base level; other rows stay ``0``.
    """
    is_open = np.any(list(own.open.values()), axis=0)
    at = np.flatnonzero(is_open[0] | np.any([is_open[code] for code in own.codes], axis=0))
    codes = np.zeros((len(sides), n), dtype=np.intp)
    if not at.size:
        return list(codes)
    along = []
    for side in sides:
        parents = map(side.column, spec.parent_names)
        x, _ = interaction_parent_columns(predictor.predictor, spec, *parents)
        along.append(np.broadcast_to(np.asarray(x, dtype=np.float64), n)[at])
    x, place = np.unique(np.concatenate(along), return_inverse=True)
    x = x[~np.isnan(x)]  # Blank values sit past the end and map to no basis row (code -1).
    rows = x[:, None]
    if isinstance(spec, SplineCategorical):
        rows = spec._raw_rows(x)
    elif isinstance(spec, PolynomialCategorical):
        rows = spec._poly_basis(x)
    rows = np.concatenate([np.zeros((1, rows.shape[1])), rows])
    code = np.unique(rows, axis=0, return_inverse=True)[1].ravel()
    code = np.append(np.where(code[1:] == code[0], -1, code[1:]), -1)[place]
    codes[:, at] = code.reshape(len(sides), len(at))
    return list(codes)


#: Cause descriptor: ``(cause_key, term_name, cell_mask_fn, label_fn)``.
_Cause = tuple[str, Any, Callable[..., NDArray[np.bool_]], Callable[[int, int], Any]]


def _cell_masks(spec: CategoricalInteraction, absent: bool = False) -> dict[str, NDArray[np.bool_]]:
    """Return per-cause boolean masks over ``_never_seen`` cell codes for unobserved or separated pairs."""
    never, first, second = spec._never_seen(), *map(_place, _own_levels(spec))
    found = {} if never is None else {"pair": never}
    cells = getattr(spec, "_absent_at_fit" if absent else "_separated_cells_at_fit", ())
    # A bounded interaction pair retains a finite estimate even with boundary-only responses.
    if cells and not spec._bounded_groups_at_fit[2]:
        claimless = np.zeros(len(first) * len(second) + 1, dtype=np.bool_)
        at = [first[a] * len(second) + second[b] for a, b in cells if a in first and b in second]
        claimless[at] = True
        found["no_claims"] = claimless
    return found


def claimless_rows(
    compiled: Any, frame: EagerFrame | None = None, *, absent: bool = False
) -> NDArray[np.bool_]:
    """Return a boolean mask of rows belonging to separated categorical levels or pairs.

    When ``frame`` is ``None``, masks the training rows; otherwise masks ``frame``
    using each row's scored level (so a level routed to a separated base is marked,
    while blank rows scored at the average are not). On ``frame``, also marks rows
    at separated numeric values and on separated multi-term sets;
    on training rows, ``recorded_directions`` supplies those directions instead. When ``absent`` is true (for class families),
    masks only rows where the predictor's own class never occurred at fit time
    (the remaining separated findings lack the reference class).
    """
    design = compiled.design
    blocks = list(zip(compiled.groups, design.group_matrices, strict=True))
    coded = {group.feature_name: matrix for group, matrix in blocks}
    free = {group.feature_name: m for group, m in blocks if group.subgroup_type == "special"}

    def places(name: Any) -> NDArray[np.intp]:
        """Map design codes to ``_own_levels`` order (base at 0; ``-1`` for averaged blank rows)."""
        spec = compiled.specs[name]
        if frame is not None:
            place = _place([spec._base_level, *spec._non_base])
            if reads_average(spec):
                place[LEVEL] = -1
            # Trailing 0 catches -1 from unseen RandomEffect levels, which score with zero effect.
            own = np.array([*(place.get(level, 0) for level in spec._levels), 0])
            return own[spec._scored_codes(frame.column_array(name))]
        matrix = coded[name]
        codes = getattr(matrix, "codes", None)
        if codes is None:
            codes = cast(NDArray, averaged_codes(matrix, spec))
        return np.where(codes < 0, -1, (codes + 1) % (matrix.shape[1] + 1))

    found = np.zeros(design.n if frame is None else len(frame), dtype=np.bool_)
    record = "_absent_at_fit" if absent else "_separated_levels_at_fit"
    for name, spec in compiled.specs.items():
        labels = getattr(spec, record, ())
        if is_free_factor(spec) and labels:
            place = _place([spec._base_level, *spec._non_base])
            found |= np.isin(places(name), [place[level] for level in labels if level in place])
        elif isinstance(spec, Numeric) and labels and frame is not None:
            rows = spec._separated_rows(frame.column_array(name))
            found |= np.any([rows[label] for label in labels], axis=0)
        elif isinstance(spec, OrderedCategorical) and labels and frame is not None:
            found |= spec._rows_at(frame.column_array(name), labels)
        elif isinstance(spec, OrderedCategorical) and labels:
            # The curve's own levels are among ``recorded_directions``.
            codes = [at for at, level in enumerate(spec._fitted_specials) if level in labels]
            found |= bool(codes) and np.isin(spec._special_codes(free[name]), codes)
    for spec in compiled.interaction_specs.values():
        masks = _cell_masks(spec, absent) if isinstance(spec, CategoricalInteraction) else {}
        if "no_claims" in masks:
            first, second = map(places, spec.parent_names)
            cells = first * (len(spec._non_base2) + 1) + second
            found |= masks["no_claims"][np.where((first < 0) | (second < 0), -1, cells)]
    if frame is not None and separated_sets_of(compiled.specs, compiled.interaction_specs):
        found |= rows_on_sets(compiled, frame)
    return found


def rows_on_sets(compiled: Any, frame: EagerFrame) -> NDArray[np.bool_]:
    """Return a boolean mask of ``frame`` rows moved by any recorded multi-term separated set on ``compiled``."""
    from superglm.model.base import _build_prediction_plan
    from superglm.model.estimability_ops import held_direction_rows

    fields = "specs", "interaction_specs", "groups", "feature_order", "interaction_order"
    view = SimpleNamespace(**{f"_{name}": getattr(compiled, name) for name in fields})
    moved = held_direction_rows(view, frame, _build_prediction_plan(view), "conditional")
    return np.zeros(len(frame), dtype=bool) if moved is None else moved


def recorded_directions(
    predictor: Any, *, specials: bool = False, sets: bool = True
) -> NDArray | None:
    """Return ``(k, m)`` directions of recession for recorded numeric terms, per-level slopes and joint sets, or ``None``.

    Set ``specials=True`` to include the indicator directions of an ordered factor's separated
    special levels. Set ``sets=False`` to omit joint separated sets when the caller already
    supplies them in the fitted design's coordinates (``unnamed_directions``).
    """
    compiled, ways = predictor.predictor.compiled, []
    for group in without_level(compiled.groups):
        spec = compiled.specs.get(group.feature_name)
        if isinstance(spec, Numeric) and isinstance(spec._separated_levels_at_fit, dict):
            sides = spec._separated_levels_at_fit.values()
            for edge in {low if np.isfinite(low) else high for low, high in sides}:
                ways.append({0: -edge, 1 + group.start: 1.0})
        elif specials and group.subgroup_type == "special":
            shown, separated = spec._special_display, getattr(spec, "_separated_levels_at_fit", ())
            own = [shown[j] in separated for j in spec._active_special_cols]
            ways += [{1 + group.start + at: 1.0} for at in np.flatnonzero(own)]
    for spec in compiled.interaction_specs.values():
        ways += (getattr(spec, "_separated_places", None) or {}).values()
    joint = separated_sets_of(compiled.specs, compiled.interaction_specs) if sets else ()
    ways += [its.places for its in joint]
    first = int(predictor.predictor.intercept)
    null = dense_directions(ways, 1 + len(predictor.coefficients) - first)
    return None if null is None else null[1 - first :]


def claimless_training_rows(predictor: Any) -> NDArray[np.bool_]:
    """Return a boolean mask of training rows on any recorded separated level, value, slope or joint set."""
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    compiled, first = predictor.predictor.compiled, int(predictor.predictor.intercept)
    found, ways = claimless_rows(compiled), recorded_directions(predictor, specials=True)
    for way in () if ways is None else ways.T:
        moved = np.abs(compiled.design.matvec(way[first:]) + way[:first].sum())
        found |= moved > PREDICTION_TOLERANCE * np.max(moved)
    return found


def unclaimed_directions(
    predictor: Any, rows: NDArray[np.bool_], lambdas: Any, penalties: Any, levels: bool = False
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Return ``(null, size)`` for directions determined by neither non-separated ``rows`` nor penalties.

    Shrunken random effects and factor smooths are excluded because their priors anchor them;
    individual separated categorical levels are excluded by default because ``read_inputs``
    handles them directly by name. Set ``levels=True`` to include those separated levels while
    excluding directions that move no training row.
    """
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.inference.covariance import _active_penalty_components
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    compiled, first = predictor.predictor.compiled, int(predictor.predictor.intercept)
    shrunk, named = np.zeros((2, len(predictor.coefficients)), dtype=np.bool_)
    for name, columns in predictor.columns.items():
        spec = compiled.specs.get(name) or compiled.interaction_specs.get(name)
        if is_free_factor(spec) or isinstance(spec, CategoricalInteraction):
            named |= columns
        elif name in predictor.shrunk:
            shrunk |= columns
    for group in compiled.groups:  # Active off-curve special levels are named too.
        if group.subgroup_type == "special":
            named[first + group.start : first + group.end] = True
    at, groups, matrices = np.flatnonzero(~shrunk), compiled.groups, compiled.design.group_matrices
    own = [index for index, group in enumerate(groups) if not shrunk[group.start + first]]
    blocks = [DenseGroupMatrix(np.ones((len(rows), 1)))] * first + [
        matrices[index] for index in own
    ]
    design = DesignMatrix(blocks, len(rows), len(at))
    gram = design.execution_plan.moments(rows.astype(np.float64)).gram
    for block, _, omega in _active_penalty_components(
        matrices, groups, [groups[index] for index in own], lambdas, reml_penalties=penalties
    ):
        # Scale each penalty block to match its Gram trace; only the combined null space matters.
        its = slice(*np.searchsorted(at, (block.start + first, block.stop + first)))
        omega = np.eye(its.stop - its.start) if omega is None else omega
        size = np.trace(omega) or 1.0  # Guard against zero-trace penalty blocks.
        gram[its, its] += omega * ((np.trace(gram[its, its]) or 1.0) / size)
    reached = np.diag(gram) > 0.0
    kept = reached | ~named[at] | levels
    for name in predictor.shrunk if first else ():
        # Drop one occupied level so the full indicator block does not alias the intercept.
        if is_free_factor(compiled.specs.get(name)):
            kept[np.flatnonzero(reached & predictor.columns[name][at])[:1]] = False
    gram, at = gram[np.ix_(kept, kept)], at[kept]
    # Equilibrate columns to unit diagonal so eigenvalues match squared relative projections.
    scale = np.sqrt(np.where(np.diag(gram) > 0.0, np.diag(gram), 1.0))
    values, vectors = np.linalg.eigh(gram / np.outer(scale, scale))
    dual = vectors[:, values <= PREDICTION_TOLERANCE**2]
    if levels:
        left = design.execution_plan.moments((~rows).astype(np.float64)).gram[np.ix_(kept, kept)]
        values, vectors = np.linalg.eigh(dual.T @ (left / np.outer(scale, scale)) @ dual)
        dual = dual @ vectors[:, values > PREDICTION_TOLERANCE**2]
    if not dual.shape[1]:
        return None
    null, size = np.zeros((len(shrunk), dual.shape[1])), np.zeros(len(shrunk))
    null[at], size[at] = dual / scale[:, None], scale**-2.0
    return null, size


def counted_directions(
    predictor: Any, lambdas: Any, penalties: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Return ``(ways, parts)`` for directions determined solely by separated training rows, or ``None``.

    ``ways`` has shape ``(k, m)``, one column per unit of design rank added by those rows;
    ``parts`` has shape ``(m, k)`` and projects onto ``ways`` while giving zero to columns that
    are collinear across all training rows. Redundant trailing columns are zeroed in ``ways`` so
    each term receives whole-number EDF, attributed to the earliest term first.
    """
    rows = claimless_training_rows(predictor)
    if not rows.any():
        return None
    found = unclaimed_directions(predictor, ~rows, lambdas, penalties, levels=True)
    if found is None:
        return None
    ways, repeats = found[0], unclaimed_directions(predictor, rows | True, lambdas, penalties)
    if repeats is None:
        return ways, np.linalg.pinv(ways)
    same, size = repeats
    first = _earliest_representatives(
        same / np.sqrt(np.where(size > 0.0, size, 1.0))[:, None], len(same) - same.shape[1]
    )
    last = np.setdiff1d(np.arange(len(same)), cast(NDArray, first))
    ways = ways - same @ np.linalg.solve(same[last], ways[last])
    return ways, np.linalg.pinv(np.hstack((ways, same)))[: ways.shape[1]]


def repeated_terms(columns: Mapping[Any, NDArray], dual: NDArray) -> list[tuple[Any, ...]]:
    """Return sets of terms coupled by open null directions so the rows cannot tell them apart.

    ``columns`` maps each term to its coefficient mask and ``dual`` holds the null directions
    (one per column) in column scale. Two terms are linked when the projector onto ``dual``
    couples them, independently of basis choice; directions inside a single term form no set.
    """
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    grams = np.array([dual[own].T @ dual[own] for own in columns.values()])
    if not grams.size:
        return []
    linked = np.einsum("iab,jab->ij", grams, grams) > PREDICTION_TOLERANCE**2
    count, place = connected_components(linked, directed=False)
    names = np.fromiter(columns, dtype=object, count=len(columns))
    sets = [tuple(names[place == at]) for at in range(count)]
    return [each for each in sets if len(each) > 1]


def repeated_note(terms: Sequence[Any]) -> str:
    """Return the summary note for one collinear term set from ``repeated_terms``."""
    *most, last = map(str, terms)
    return f"{', '.join(most)} and {last}: {_SAID['aliased']}"


def _own_levels(spec: CategoricalInteraction) -> tuple[list[Any], list[Any]]:
    """Return both parents' level lists in ``_never_seen`` order, base level first."""
    return [spec._base1, *spec._non_base1], [spec._base2, *spec._non_base2]


def _place(levels: Iterable[Any]) -> dict[Any, int]:
    return {level: place for place, level in enumerate(levels)}


def _level_causes(factor: _Factor, axis: int) -> list[_Cause]:
    return [
        (
            cause,
            factor.name,
            lambda *cell, mask=mask: mask[cell[axis]] & (cell[1] >= 0),
            lambda *cell: factor.labels[cell[axis]],
        )
        for cause, mask in factor.open.items()
        if mask.any()
    ]


def _cell_causes(
    name: Any, spec: CategoricalInteraction, one: _Factor, two: _Factor, parts: bool
) -> list[_Cause]:
    """Return causes of undetermined interaction cells for whole rows or (``parts``) terms.

    Whole rows with an averaged blank read only estimated cells, whereas a factor's own
    blank term effect reads each level beside the other parent's base by share.
    """
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    first, second = (
        np.array([places.get(label, -1) for label in factor.labels], dtype=np.intp)
        for places, factor in zip(map(_place, _own_levels(spec)), (one, two), strict=True)
    )
    width = len(spec._non_base2) + 1

    def has(i, j, mask):
        i, j = first[i], second[j]
        found = mask[np.where((i >= 0) & (j >= 0), i * width + j, -1)]
        if parts and spec._blank_shares:
            reads1, reads2 = (shares > PREDICTION_TOLERANCE for shares in spec.full_shares())
            open_ = mask[:-1].reshape(-1, width)
            found |= (i < 0) & (j == 0) & np.any(open_[:, 0] & reads1)
            found |= (i == 0) & (j < 0) & np.any(open_[0] & reads2)
        return found

    causes = [(cause, partial(has, mask=mask)) for cause, mask in _cell_masks(spec).items()]
    if spec._open_blanks_at_fit is not None:
        # Averaged blanks are absent from _own_levels and map to -1, the mask's last entry.
        causes.append(("pair", lambda i, j: spec._open_blanks_at_fit[first[i], second[j]]))
    return [
        (cause, name, mask, lambda i, j: (one.labels[i], two.labels[j])) for cause, mask in causes
    ]


def _open_loadings(found: Found, figures: Mapping[Any, list], causes: Sequence[_Cause]) -> None:
    """Flag rows where a figure retains a non-zero loading on any cell matching ``causes``.

    Each entry in ``figures`` is ``(sign, i, j)``; identical cells with opposite signs cancel.
    """
    for figure, entries in figures.items() if causes else ():
        sign = np.array([entry[0] for entry in entries])
        i, j = (np.stack([entry[k] for entry in entries], axis=1) for k in (1, 2))
        masks = np.stack([has(i, j) for _, _, has, _ in causes])
        masks &= np.cumsum(masks, axis=0) == 1  # Attribute each cell to its first matching cause.
        at = np.flatnonzero(np.any(masks, axis=(0, 2)))
        i, j = i[at], j[at]
        same = (i[:, :, None] == i[:, None, :]) & (j[:, :, None] == j[:, None, :])
        kept = same @ sign != 0
        for (cause, term, _, label), mask in zip(causes, masks, strict=True):
            row, entry = np.nonzero(mask[at] & kept)
            found.open(figure, at[row])
            cells = zip(i[row, entry].tolist(), j[row, entry].tolist(), strict=True)
            found.name(cause, term, [label(*cell) for cell in cells], at[row])


def _open_levels(found: Found, factor: _Factor) -> None:
    """Flag rows whose whole-row contrast or term part retains an undetermined level loading."""
    figures: dict[Any, list] = {factor.name if found.parts else ROW: []}
    for sign, i in zip((1, -1), factor.codes, strict=False):
        zero = np.zeros_like(i)
        its = [(sign, i, zero)] + ([(-sign, zero, zero)] if found.parts else [])
        figures[factor.name if found.parts else ROW] += its
    _open_loadings(found, figures, _level_causes(factor, 0))


def _open_cells(
    found, name, spec, one: _Factor, second, others, crossed_with, causes: list[_Cause]
) -> None:
    """Flag rows whose whole-row or term contrasts retain an undetermined cell ``(i, j)``.

    For categorical interactions the parts are ``(i, 0) - (0, 0)``, ``(0, j) - (0, 0)``,
    and the residual interaction cell; for continuous-by-categorical terms they are
    ``(0, j)`` and ``(i, j) - (0, j)``. ``crossed_with`` carries the partner codes as
    evaluated inside the interaction (``_Factor.crossed``).
    """
    crossed = isinstance(spec, CategoricalInteraction)
    read = own = one.crossed, crossed_with
    if getattr(spec, "_blank_shares", None):
        # The interaction evaluates blanks using factor codes; ``-1`` marks a factor's own blank
        # effect (each level beside the other base), which need not cancel with the blank row.
        read, held = (one.codes, others), read
        own = tuple([np.where(i == j, i, -1) for i, j in zip(*its)] for its in zip(read, held))
    figures: dict[Any, list] = {one.name: [], second: [], name: []} if found.parts else {ROW: []}
    sides = zip((1, -1), one.codes, others, *read, *own, strict=False)
    for sign, i, j, its, theirs, alone, beside in sides:
        zero = np.zeros_like(i)
        if not found.parts:
            figures[ROW] += [(sign, i, j)]
        elif crossed:
            figures[one.name] += [(sign, i, zero), (-sign, zero, zero)]
            figures[second] += [(sign, zero, j), (-sign, zero, zero)]
            figures[name] += [(sign, its, theirs), (-sign, alone, zero)]
            figures[name] += [(-sign, zero, beside), (sign, zero, zero)]
        else:
            figures[second] += [(sign, zero, j)]
            figures[name] += [(sign, its, j), (-sign, zero, j)]
    _open_loadings(found, {figure: its for figure, its in figures.items() if its}, causes)


def read_inputs(
    predictor: Any, sides: Sequence[Side], n: int, *, parts: bool = False, population: bool = False
) -> Found:
    """Inspect ``sides`` (prediction block, and optional reference) for undetermined inputs and unseen-level priors.

    When ``population`` is true, random effects and factor smooths are omitted and their
    levels are not inspected.
    """
    found, compiled = Found(n, parts), predictor.predictor.compiled
    specs = compiled.specs
    factor = cache(lambda name: _factor(specs[name], name, sides, n))
    for name in compiled.feature_order:
        if _has_open_levels(specs[name]):
            own = factor(name)
            _open_levels(found, own)
            differ = (
                own.codes[0] != own.codes[-1] if len(sides) == 2 else np.ones(n, dtype=np.bool_)
            )
            for side, routed in zip(sides, own.routed, strict=True):
                at = np.flatnonzero(routed & differ)
                found.name("group", name, side.values(name, at), at)
        elif isinstance(specs[name], RandomEffect) and not population:
            codes = [side.read.labels[(predictor.name, name)][side.rows] for side in sides]
            _new_levels(found, predictor, name, sides, codes)
            _open_specials(found, name, specs[name], sides)
        elif isinstance(specs[name], OrderedCategorical):
            _open_specials(found, name, specs[name], sides)
        elif isinstance(specs[name], Numeric) and specs[name]._separated_levels_at_fit:
            for side in sides:
                x = numbers_of(specs[name], side.values(name, np.arange(n)))
                read = specs[name]._centred_values(x)
                at = np.flatnonzero((x < read) | (x > read))
                found.name("beyond", name, [f"{value:.12g}" for value in read[at]], at)
    for name in compiled.interaction_order:
        spec = compiled.interaction_specs[name]
        if isinstance(spec, FactorSmooth):
            if not population:
                _curve_by_group(found, predictor, name, spec, sides)
            continue
        first, second = spec.parent_names
        if not isinstance(specs.get(first), Categorical):
            first, second = second, first
        if isinstance(spec, CategoricalInteraction):
            if (
                _has_open_levels(specs[first])
                or _has_open_levels(specs[second])
                or _cell_masks(spec)
                or spec._open_blanks_at_fit is not None
            ):
                one, two = factor(first), factor(second)
                causes = _level_causes(one, 0) + _level_causes(two, 1)
                causes += _cell_causes(name, spec, one, two, parts)
                _open_cells(found, name, spec, one, second, two.codes, two.crossed, causes)
        elif _has_open_levels(specs.get(first)):
            one = factor(first)
            others = _curve_codes(predictor, spec, sides, one, n)
            _open_cells(found, name, spec, one, second, others, others, _level_causes(one, 0))
        if getattr(spec, "_unseen", None):
            _unseen_stretch(found, predictor, name, spec, sides)
    return found


def _open_specials(found, name, spec, sides) -> None:
    """Flag rows on separated or absent levels of an ordered factor or unshrunk random effect.

    Marks ``OrderedCategorical`` special levels with no training rows or boundary-only
    responses, and ``RandomEffect`` levels with smoothing fixed at zero whose training
    responses are all 0 or all 1.
    """
    claimless = getattr(spec, "_separated_levels_at_fit", ())
    causes = {"no_rows": getattr(spec, "_pinned_specials", ()), "no_claims": claimless}
    causes = {cause: levels for cause, levels in causes.items() if levels}
    differ = rows_differ(sides, [name], found.n) if causes else None
    for side in sides if causes else ():
        for cause, levels in causes.items():
            at = np.flatnonzero(spec._rows_at(side.column(name), levels) & differ)
            found.open(name, at)
            found.name(cause, name, side.values(name, at), at)


def _unseen_stretch(found, predictor, name, spec, sides) -> None:
    """Flag rows on a stretch of a level's curve reached by no training rows."""
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    differ = rows_differ(sides, spec.parent_names, found.n)
    for side in sides:
        parents = map(side.column, spec.parent_names)
        parents = interaction_parent_columns(predictor.predictor, spec, *parents)
        with unseen_routing_quiet():
            at = np.flatnonzero(spec.unseen_rows(*parents, PREDICTION_TOLERANCE) & differ)
        found.open(name, at)
        found.name("stretch", name, side.values(spec.cat_name, at), at)


def rows_differ(sides: Sequence[Side], names: Iterable[Any], n: int) -> NDArray[np.bool_]:
    """Return rows where ``sides`` differ on any column in ``names``, or all rows if there is no reference."""
    if len(sides) == 1:
        return np.ones(n, dtype=np.bool_)
    return np.any([np.not_equal(*_alike(sides, name, n)) for name in names], axis=0)


def _curve_by_group(found, predictor, name, spec: FactorSmooth, sides) -> None:
    """Handle unseen or unsupported factor-smooth levels (prior variance for ``fs``; blank for ``sz``)."""
    variable, group = spec.parent_names
    codes = [
        spec.validate_prediction_values(side.column(variable), side.column(group))[1]
        for side in sides
    ]
    if spec.basis == "fs":
        _new_levels(found, predictor, name, sides, codes, spec)
        return
    held = [
        level
        for kind in (
            "_unidentified_levels",
            "_weightless_levels",
            "_separated_levels",
            "_group_held",
        )
        for level in getattr(spec, kind, ())
    ]
    differ = rows_differ(sides, spec.parent_names, found.n)
    for side, code in zip(sides, codes, strict=True):
        for cause, mask in (("common", code < 0), ("thin", np.isin(code, held))):
            at = np.flatnonzero(mask & differ)
            found.open(name, at)
            found.name(cause, name, side.values(group, at), at)


def _new_levels(found, predictor, name, sides, codes, curve: FactorSmooth | None = None) -> None:
    """Add between-level prior variance ``q' G q`` for unseen levels of a random effect or ``fs`` smooth.

    A loading ``q`` is ``1`` for a random effect or the marginal basis row ``b(x)`` for a
    factor smooth. Matching unseen levels on both sides subtract their loadings; distinct
    unseen levels contribute independently.
    """
    at = np.flatnonzero(np.any([np.broadcast_to(code < 0, found.n) for code in codes], axis=0))
    if not at.size:
        return
    prior = predictor.priors.get(name, LevelPrior())
    labels = [side.values(name if curve is None else curve.group, at) for side in sides]
    loadings = []
    for side, code in zip(sides, codes, strict=True):
        rows = np.ones((len(at), 1))
        if curve is not None:
            x = numbers_of(curve, side.column(curve.variable))
            rows = curve.marginal_basis(np.broadcast_to(x, found.n)[at])
        loadings.append(rows * np.broadcast_to(code < 0, found.n)[at, None])
    if len(sides) == 2:
        both = np.all([np.broadcast_to(code < 0, found.n)[at] for code in codes], axis=0)
        shared = both & np.asarray(labels[0] == labels[1], dtype=np.bool_)
        loadings[0] = loadings[0] - loadings[1] * shared[:, None]
        loadings[1] = loadings[1] * ~shared[:, None]
    cause = "no_prior" if prior.root is None else "flat" if prior.flat() else "new"
    for rows, label in zip(loadings, labels, strict=True):
        read = np.any(rows != 0.0, axis=1)
        found.name(cause, name, label[read], at[read])
        if prior.root is None:
            found.open(name, at[read])
        else:
            found.add(name, at, np.sum((rows @ prior.root) ** 2, axis=1))


def read_directions(found: Found, predictor: Any, figures: Mapping[Any, DesignRows]) -> None:
    """Flag figures whose contrast enters ``predictor.directions`` or ``predictor.unjudged``.

    Rows already blanked for that figure are not re-attributed, avoiding duplicate causes
    when an unobserved cell also lies in a null or unjudged direction.
    """
    for test in (*predictor.directions, *predictor.unjudged):
        added = np.zeros(found.n, dtype=np.bool_)
        for figure, rows in figures.items():
            opened = test.open_in(rows)
            added |= opened & ~found.blank.get(figure, np.zeros(1, dtype=np.bool_))
            found.open(figure, np.flatnonzero(opened))
        at = np.flatnonzero(added)
        found.name(test.cause, test.terms, [None] * len(at), at)


def open_intercept(predictor: Any, row: DesignRows) -> Counter:
    """Return undetermined causes for the Intercept part, whose contrast sits at every base level."""
    found, compiled = Found(1, parts=True), predictor.predictor.compiled
    at = np.zeros(1, dtype=np.intp)
    for name, spec in compiled.specs.items():
        if isinstance(spec, Categorical) and spec._base_level in spec._separated_levels_at_fit:
            found.open(ROW, at)
            found.name("no_claims", name, [spec._base_level], at)
    for name, spec in compiled.interaction_specs.items():
        masks = _cell_masks(spec) if isinstance(spec, CategoricalInteraction) else {}
        for cause in [cause for cause, mask in masks.items() if mask[0]]:
            found.open(ROW, at)
            found.name(cause, name, [(spec._base1, spec._base2)], at)
    read_directions(found, predictor, {ROW: row})
    return found.causes(predictor.name)


def warn_of(
    causes: Counter,
    rows: NDArray[np.intp],
    *,
    named: bool = False,
    errors: bool = True,
    drawn: Sequence[str] | None = None,
) -> None:
    """Emit one consolidated warning summarising each undetermined or unseen-level cause.

    Emits ``NonEstimablePredictionWarning`` carrying ``rows`` when any row is undetermined,
    and ``UserWarning`` otherwise. Set ``named`` to prefix each cause with its predictor
    name, ``errors`` when standard errors or intervals are requested, and ``drawn`` to a
    sequence of draw-hold notes when returning posterior draws (which leave no row ``NaN``
    and append those notes last). Suppressed inside ``non_estimable_warning_quiet``.
    """
    if not causes and not drawn:
        return
    from superglm.model.estimability_ops import _QUIET, NonEstimablePredictionWarning

    if _QUIET.get():
        return
    grouped: dict[tuple, list] = {}
    # Order deterministically (largest row count first, then by key) since causes come from a set.
    for (cause, predictor, term, label), count in sorted(
        causes.items(), key=lambda item: (-item[1], repr(item[0]))
    ):
        grouped.setdefault((cause, predictor if named else None, term), []).append((label, count))
    said = []
    for (cause, predictor, term), labels in grouped.items():
        # Direction causes name their affected terms; an intercept-only direction moves none.
        several = cause in ("aliased", "limit", "unclaimed", "clusters")
        where = ", ".join(map(repr, term or ("Intercept",))) if several else repr(term)
        where = where if predictor is None else f"{predictor}: {where}"
        shown = ", ".join(
            f"{'' if label is None else f'{label!r} '}({count} row{'s' * (count != 1)})"
            for label, count in labels[:_NAMED]
        )
        more = f" and {len(labels) - _NAMED} more" if len(labels) > _NAMED else ""
        of_errors = _SAID_OF_ERRORS.get(cause, "") if errors else ""
        said.append(f"{_SAID[cause]}{of_errors}: {where} {shown}{more}")
    text = "Prediction: " + "; ".join([*said, *(drawn or ())])
    if not rows.size:
        warn_caller(text)
        return
    blank = errors and drawn is None
    what = (
        "left with NaN standard errors or intervals"
        if blank
        else "not determined by the training data"
    )
    text += (
        f". {rows.size} row{'s' * (rows.size != 1)} {what} (row positions are in the warning's "
        ".rows attribute); fitted predictions are unchanged."
    )
    warn_caller(NonEstimablePredictionWarning(text, rows))
