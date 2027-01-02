"""Prediction standard errors, term contributions, row differences, and mean intervals.

Every prediction figure is a linear contrast ``t`` over ``(intercept, coefficients)``
with value ``t' theta`` and standard error ``sqrt(t' V t)``. Whole rows use ``(1, x)``;
the Intercept uses ``(1, r)``; term ``j`` uses ``(0, x_j - r_j)``; row differences use
``(0, x - z)`` and ``(0, x_j - z_j)``, where ``z`` is the reference row and ``r`` is
the rating-table origin (an ordered spline's base level, zero elsewhere).

``fill`` and ``fill_parts`` evaluate contrasts block by block across one or more
``LinkPredictor`` instances, blanking undetermined entries and adding unseen-level prior
variance via ``inference.undetermined``. ``contrast_variances`` and ``contrast_errors``
evaluate ``t' V t``; ``mean_ends`` transforms a link-scale interval to the mean scale;
``glm_link``, ``glm_parts``, and ``glm_mean_interval`` implement the ``SuperGLM`` methods.

Not here: prediction design blocks (``distributional.prediction_design``) and covariance
assembly (``model.state_ops.augmented_covariance``, ``inference.sandwich``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from functools import cache, cached_property, partial
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg  # noqa: F401  Import before scipy.special for BLAS/LAPACK load order (test_import_compat.py).
import scipy.special
from numpy.typing import NDArray
from scipy.sparse import issparse

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._warn import warn_caller
from superglm.distributional import prediction_design
from superglm.distributional._common import row_index
from superglm.distributional.prediction_design import DesignReader, DesignRows, scaled_roots
from superglm.distributional.predictor import designs_of
from superglm.features.categorical import unseen_routing_quiet
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.hand_drawn import drawn_at_base, drawn_on, drawn_part
from superglm.features.interaction import average_numbers
from superglm.features.missing import blanks_pass, check_numbers, naming_blanks, warn_blanks
from superglm.features.random_effect import RandomEffect
from superglm.inference import undetermined
from superglm.inference._ordered_reference import ordered_reference_beta_contrast
from superglm.inference.covariance import (
    BinaryScaledCovariance,
    StructuredCovarianceAccessor,
)
from superglm.inference.undetermined import ROW, Directions, LevelPrior, Side
from superglm.solvers._structured.arrow import row_forms

INTERCEPT = "Intercept"
OFFSET = "Offset"

#: Target number of dense design entries per block (2**19 float64 entries is 4 MB).
_BLOCK_ENTRIES = 2**19

#: The smallest normal float64 and the largest finite one: a variance outside them has lost its
#: relative accuracy (or is infinite, or is NaN where an infinity met its opposite).
_NORMAL_MIN = float(np.finfo(np.float64).tiny)
_FLOAT_MAX = float(np.finfo(np.float64).max)


def contrast_variances(covariance: Any) -> Callable[[DesignRows], NDArray[np.float64]]:
    """Return a callable evaluating ``t' V t`` per row of ``DesignRows`` for a structured accessor, dense matrix, or arrow (unwrap ``BinaryScaledCovariance`` first)."""
    if isinstance(covariance, StructuredCovarianceAccessor):
        return lambda rows: covariance.row_forms(rows.tocsr())
    return row_forms(covariance)


def contrast_errors(covariance: Any, *swap) -> Callable[[DesignRows], NDArray[np.float64]]:
    """Return a callable evaluating ``sqrt(t' V t)`` per row of ``DesignRows``.

    Zero rows return ``0.0`` without entering any matrix product. For dense or arrow
    covariances, variances outside the normal float64 range are recomputed via
    ``scaled_roots`` to prevent underflow or overflow. ``swap`` holds the ``(columns, loadings)``
    of ``SharedNoise.apart`` for its covariance.
    """
    if swap:
        swapped = contrast_errors(covariance)
        return lambda rows: swapped(rows.onto(*swap))
    exponent = 0
    if isinstance(covariance, BinaryScaledCovariance):
        covariance, exponent = covariance.base, covariance.exponent
    variances = contrast_variances(covariance)
    structured = isinstance(covariance, StructuredCovarianceAccessor)
    # Columns carrying positive variance; dropped coefficients have zero variance.
    held = None if structured else np.asarray(covariance.diagonal()) > 0.0

    def errors(rows: DesignRows) -> NDArray[np.float64]:
        read = (rows if held is None or held.all() else rows.only(held)).nonzero()
        if not read.all():
            root = np.zeros(len(read))
            if read.any():
                root[read] = errors(rows[read])
            return root
        variance = variances(rows)
        root = np.sqrt(np.maximum(variance, 0.0))
        within = (variance >= _NORMAL_MIN) & (variance <= _FLOAT_MAX)
        if not (structured or within.all()):
            root[~within] = scaled_roots(np.asarray(rows[~within]), np.asarray(covariance))
        return np.ldexp(root, exponent // 2) if exponent else root

    return errors


@dataclass(frozen=True)
class Unjudged:
    """Unjudged-row test for a ``cluster=`` fit, matching the ``Directions`` interface."""

    terms: tuple[Any, ...]
    open_in: Callable[[DesignRows], NDArray[np.bool_]]
    cause: str = "clusters"


@dataclass(frozen=True)
class LinkPredictor:
    """Fitted linear predictor bundled with its coefficients, covariance, null directions, and level priors.

    ``predictor`` and ``state`` match ``read_design`` (with state columns starting at 0).
    When ``covariance`` is ``None``, all standard errors are ``NaN``. ``changed`` marks
    columns replaced after fitting; ``directions`` lists undetermined null spaces;
    ``priors`` supplies between-level spread for unseen levels.
    """

    predictor: Any
    state: Any
    coefficients: NDArray[np.float64]
    covariance: Any = None
    #: ``SharedNoise.apart``, to read errors from beside near-copies instead of ``covariance``.
    apart: tuple[NDArray, NDArray, NDArray] | None = None
    changed: NDArray[np.bool_] | None = None
    directions: tuple[Directions, ...] = ()
    priors: Mapping[Any, LevelPrior] = field(default_factory=dict)
    #: Tests flagging rows whose error cannot be judged under ``cluster=``.
    unjudged: tuple[Unjudged, ...] = ()
    #: Optional per-row multiplier converting a standard error into an interval half-width.
    reach: Callable[[DesignRows], NDArray[np.float64]] | None = None

    @property
    def name(self) -> str:
        return self.state.name

    @cached_property
    def columns(self) -> dict[Any, NDArray[np.bool_]]:
        """Return boolean coefficient masks per term, main effects before interactions."""
        compiled, found = self.predictor.compiled, {}
        for name in (*compiled.feature_order, *compiled.interaction_order):
            own = np.zeros(len(self.coefficients), dtype=np.bool_)
            at = prediction_design._term_indices(compiled.groups, name)
            own[at + int(self.predictor.intercept)] = True
            found[name] = own
        return found

    def moved(self, null: NDArray) -> tuple[Any, ...]:
        """Return the terms whose coefficients have a non-negligible entry in ``null``."""
        from superglm.model.estimability_ops import PREDICTION_TOLERANCE

        size = np.max(np.abs(null), axis=1)
        entries = size > PREDICTION_TOLERANCE * np.max(size)
        return tuple(name for name, own in self.columns.items() if np.any(entries[own]))

    @cached_property
    def origin(self) -> NDArray[np.float64]:
        """Return the rating-table origin row ``r`` (zero when the predictor has no intercept)."""
        compiled, row = self.predictor.compiled, np.zeros(len(self.coefficients))
        if self.predictor.intercept:
            row[1:] = ordered_reference_beta_contrast(
                len(row) - 1,
                compiled.feature_order,
                compiled.specs,
                compiled.groups,
                compiled.interaction_specs,
            )
        return row

    @cached_property
    def drawn_at_origin(self) -> dict[Any, float]:
        """Return each hand edit's link-scale contribution at ``origin``, keyed by term.

        Every editable term belongs to a predictor with an intercept.
        """
        specs = self.predictor.compiled.specs.items()
        return {name: drawn_at_base(spec) for name, spec in specs if drawn_on(spec) is not None}

    def add_drawn(
        self, values: NDArray, read: DesignReader, beside: DesignReader | None, parts: bool
    ) -> None:
        """Add hand edits carried beside the coefficients to ``values`` in place.

        Subtracts the hand edit at the reference row when ``beside`` is given, or at
        ``origin`` when computing unreferenced term contributions (``parts=True``).
        """
        for name, at_origin in self.drawn_at_origin.items():
            spec = self.predictor.compiled.specs[name]
            moved = drawn_part(spec, read.columns[name])
            if beside is not None:
                moved = moved - drawn_part(spec, beside.columns[name])
            elif parts:
                moved = moved - at_origin
            values[:, list(self.columns).index(name) if parts else 0] += moved

    @cached_property
    def shrunk(self) -> frozenset[Any]:
        """Return random-effect and factor-smooth term names excluded under ``random_effects="population"``."""
        compiled = self.predictor.compiled
        return frozenset(
            name
            for name in self.columns
            if isinstance(
                compiled.specs.get(name) or compiled.interaction_specs.get(name),
                RandomEffect | FactorSmooth,
            )
        )

    @cached_property
    def shared_curves(self) -> dict[Any, tuple[Any, NDArray[np.intp], NDArray[np.float64]]]:
        """Return ``{term: (main_effect, columns, C)}`` for ``sz`` smooths with left-out levels.

        ``b(x)' C`` gives the common curve that rating tables absorb into the main effect
        (``factor_smooth.population_curve_terms``).
        """
        specs = self.predictor.compiled.interaction_specs
        return {
            name: (specs[name].variable, np.flatnonzero(own), specs[name]._population_contrast())
            for name, own in self.columns.items()
            if name in specs and getattr(specs[name], "_left_out", None)
        }

    @cached_property
    def errors(self) -> Callable[[DesignRows], NDArray[np.float64]]:
        """Return a standard-error callable that blanks contrasts supported solely on post-fit edited terms."""
        if self.covariance is None:
            return lambda rows: np.full(rows.shape[0], np.nan)
        roots, changed = contrast_errors(*(self.apart or (self.covariance,))), self.changed
        if changed is None or not changed.any():
            return roots
        others = np.ones(len(changed), dtype=np.bool_)
        for own in self.columns.values():
            if np.any(own & changed):
                others &= ~own

        def errors(rows: DesignRows) -> NDArray[np.float64]:
            only_changed = rows.only(changed).nonzero() & ~rows.only(others).nonzero()
            return np.where(only_changed, np.nan, roots(rows))

        return errors

    def common_curves(self, read: DesignReader, rows: slice) -> dict[Any, NDArray[np.float64]]:
        """Evaluate ``b(x)' C`` at ``rows`` for each entry in ``shared_curves``."""
        found = {}
        for name, (_, _, share) in self.shared_curves.items():
            spec = self.predictor.compiled.interaction_specs[name]
            parents = (read.columns[parent][rows] for parent in spec.parent_names)
            x, _ = prediction_design.interaction_parent_columns(self.predictor, spec, *parents)
            found[name] = spec.marginal_basis(x) @ share
        return found

    def without_shrunk(self, contrast: DesignRows, common: Mapping[Any, NDArray]) -> DesignRows:
        """Zero out random-effect and factor-smooth columns while retaining any ``sz`` common curve."""
        kept = np.ones(len(self.coefficients), dtype=np.bool_)
        for name in self.shrunk:
            kept &= ~self.columns[name]
        contrast = contrast.only(kept)
        for name, curve in common.items():
            contrast = contrast.plus(self.shared_curves[name][1], curve)
        return contrast

    def parts(
        self, contrast: DesignRows, common: Mapping[Any, NDArray], *, tables: bool = False
    ) -> dict[Any, DesignRows]:
        """Split ``contrast`` by term, moving any ``sz`` common curve onto its main effect.

        When ``tables`` is ``True``, also shifts each per-level numeric slope at its
        evaluation point (``average_numbers``) from the interaction onto the parent
        factor, matching ``relativities()`` and ``summary()``.
        """
        found = {name: contrast.only(own) for name, own in self.columns.items()}
        moved = [(name, *self.shared_curves[name][:2], curve) for name, curve in common.items()]
        compiled = self.predictor.compiled
        for main in compiled.feature_order if tables else ():
            for name, average in average_numbers(main, compiled.interaction_specs).items():
                level = np.asarray(found[main])[:, self.columns[main]]
                moved.append((name, main, np.flatnonzero(self.columns[name]), level * average))
        for name, main, at, curve in moved:
            found[name] = found[name].plus(at, -curve)
            found[main] = found[main].plus(at, curve)
        return found

    def intercept(self) -> DesignRows:
        """Return the single-row contrast for the Intercept part on the link scale."""
        row = self.origin.copy()
        row[: int(self.predictor.intercept)] = 1.0
        at = np.flatnonzero(row)
        return DesignRows(row[None, at], at, (), len(row))


def level_priors(
    penalties: Iterable[tuple[Any, Any]],
    spread: Callable[[Any], float],
    flat: Callable[[Any], bool],
) -> dict[Any, LevelPrior]:
    """Build between-level priors for random effects and ``fs`` factor smooths from ``(term, component)`` pairs.

    ``spread`` maps a penalty component to its variance component; ``flat`` reports whether
    the fit found no spread and is omitted when the smoothing parameter is fixed.
    """
    own: dict[Any, list] = {}
    for name, component in penalties:
        if component.penalty_kind in ("identity", "repeated"):
            own.setdefault(name, []).append(component)
    found = {}
    for name, components in own.items():
        root = undetermined.prior_root(components, [spread(component) for component in components])
        policy = components[0].lambda_policy
        fixed = policy is not None and policy.mode == "fixed"
        found[name] = (
            LevelPrior(root) if fixed else LevelPrior(root, cache(partial(flat, components[0])))
        )
    return found


#: Target tuple ``(predictor, values_out, errors_out)`` with shape ``(n, 1)`` or ``(n, terms)``; omit either array with ``None``.
Target = tuple[LinkPredictor, NDArray[np.float64] | None, NDArray[np.float64] | None]


def fill(
    targets: Sequence[Target],
    frame: EagerFrame,
    reference: EagerFrame | None = None,
    *,
    parts: bool = False,
    population: bool = False,
) -> tuple[Counter, NDArray[np.bool_]]:
    """Populate prediction values and standard errors block by block for each target.

    Evaluates whole rows (shape ``(n, 1)``) when ``parts`` is false and per-term contrasts
    (shape ``(n, terms)``) when ``parts`` is true, subtracting ``reference`` when supplied
    (or measuring parts from ``origin`` without one). Returns the aggregated warning causes
    and a boolean mask of rows containing any blank figure.
    """
    predictors = [predictor for predictor, _, _ in targets]
    drawn = [p.predictor for p in predictors], [p.state for p in predictors]
    # Build design blocks only for predictors that write outputs or test null directions.
    designed = {
        predictor.name
        for predictor, values, errors in targets
        if predictor.directions or predictor.unjudged or values is not None or errors is not None
    }
    read = prediction_design.read_design(frame, *drawn)
    beside = None if reference is None else prediction_design.read_design(reference, *drawn)
    its_design = None if beside is None else beside.of(designed)
    first, single = slice(0, 1), None
    if its_design is not None and its_design.n_rows == 1:
        with unseen_routing_quiet():
            single = its_design(first)
    open_rows = np.zeros(len(frame), dtype=np.bool_)

    def figures_of(predictor, rows, contrast, its_rows, its, sides) -> dict[Any, DesignRows]:
        common = predictor.common_curves(read, rows)
        if beside is not None:
            contrast = contrast.minus(its[predictor.name])
            for name, curve in predictor.common_curves(beside, its_rows).items():
                common[name] = common[name] - curve
            # Zero terms with equal inputs on both sides. Separate evaluations can leave
            # rounding noise that is flagged as an undetermined contrast.
            for name, own in predictor.columns.items():
                spec = predictor.predictor.compiled.interaction_specs.get(name)
                inputs = (name,) if spec is None else spec.parent_names
                alike = ~undetermined.rows_differ(sides, inputs, len(contrast.dense))
                contrast.dense[np.ix_(alike, own[contrast.columns])] = 0.0
                if name in common:
                    common[name][alike] = 0.0
        elif parts and np.any(predictor.origin):
            at = np.flatnonzero(predictor.origin)
            contrast = contrast.plus(at, -predictor.origin[at])
            # Absorb the common curve's constant shift into the Intercept part.
            for name, curve in common.items():
                common[name] = curve - predictor.origin[predictor.shared_curves[name][1]]
        if population:
            contrast = predictor.without_shrunk(contrast, common)
        if not parts:
            return {ROW: contrast}
        return predictor.parts(contrast, common, tables=beside is None)

    def block(rows: slice, local: dict[str, DesignRows]) -> Counter:
        its_rows = rows if single is None else first
        its = {} if its_design is None else its_design(rows) if single is None else single
        sides = [Side(read, rows)] + ([] if beside is None else [Side(beside, its_rows)])
        causes: Counter = Counter()
        for predictor, values, errors in targets:
            found = undetermined.read_inputs(
                predictor, sides, rows.stop - rows.start, parts=parts, population=population
            )
            figures = {}
            if predictor.name in local:
                figures = figures_of(predictor, rows, local[predictor.name], its_rows, its, sides)
            undetermined.read_directions(found, predictor, figures)
            for column, (figure, contrast) in enumerate(figures.items()):
                if values is not None:
                    values[rows, column] = contrast @ predictor.coefficients
                if errors is not None:
                    error = predictor.errors(contrast)
                    if figure in found.added:
                        error = np.hypot(error, np.sqrt(found.added[figure]))
                    if predictor.reach is not None:
                        error = error * predictor.reach(contrast)
                    error[found.blank.get(figure, slice(0))] = np.nan
                    errors[rows, column] = error
            for blank in found.blank.values():
                open_rows[rows] |= blank
            causes += found.causes(predictor.name)
        return causes

    own_design = read.of(designed)
    frames = 1 if beside is None or single is not None else 2
    block_rows = max(1, _BLOCK_ENTRIES // (frames * max(1, own_design.widest)))
    causes: Counter = Counter()
    for its_causes in prediction_design.map_blocks(
        own_design,
        block,
        block_rows=min(block_rows, prediction_design.DESIGN_BLOCK_ROWS),
        blas_one_thread=bool(designed),
    ):
        causes += its_causes
    for predictor, values, _ in targets:
        if values is not None:
            predictor.add_drawn(values, read, beside, parts)
    return causes, open_rows


def fill_parts(
    predictors: Sequence[LinkPredictor],
    offsets: Mapping[str, NDArray | None],
    frame: EagerFrame,
    reference: EagerFrame | None,
    *,
    errors: bool,
    population: bool = False,
    named: bool = False,
) -> tuple[NDArray, NDArray | None, list[tuple[str, Any]]]:
    """Evaluate per-term values, optional standard errors, and ``(predictor, column)`` labels, emitting notices.

    Includes an ``Intercept`` column only when ``reference`` is ``None`` and the predictor
    has an intercept, and an ``Offset`` column only when ``offsets`` provides one for that
    predictor.
    """
    labels: list[tuple[str, Any]] = []
    places = []
    intercepts = [reference is None and predictor.predictor.intercept for predictor in predictors]
    for predictor, its_own in zip(predictors, intercepts, strict=True):
        name, start = predictor.name, len(labels) + int(its_own)
        labels += [(name, INTERCEPT)] if its_own else []
        labels += [(name, term) for term in predictor.columns]
        places.append(slice(start, len(labels)))
        labels += [(name, OFFSET)] if offsets.get(name) is not None else []
    values = np.zeros((len(frame), len(labels)))
    found = np.zeros_like(values) if errors else None
    targets = [
        (predictor, values[:, place], None if found is None else found[:, place])
        for predictor, place in zip(predictors, places, strict=True)
    ]
    causes, blank = fill(targets, frame, reference, parts=True, population=population)
    for predictor, place, its_own in zip(predictors, places, intercepts, strict=True):
        if its_own:
            row = predictor.intercept()
            its_causes = undetermined.open_intercept(predictor, row)
            causes |= Counter(dict.fromkeys(its_causes, len(frame)))  # Applies to every row.
            blank |= bool(its_causes)
            at_origin = (row @ predictor.coefficients)[0]
            values[:, place.start - 1] = at_origin + sum(predictor.drawn_at_origin.values())
            if found is not None:
                found[:, place.start - 1] = np.nan if its_causes else predictor.errors(row)[0]
        offset = offsets.get(predictor.name)
        if offset is not None:
            values[:, place.stop] = offset
    undetermined.warn_of(causes, np.flatnonzero(blank), named=named, errors=errors)
    return values, found, labels


def mean_ends(
    eta: NDArray,
    half: NDArray,
    mean: NDArray,
    mean_at: Callable[[NDArray], NDArray],
    *,
    squared: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Map link-scale intervals ``eta -/+ half`` onto the mean scale while bracketing ``mean``.

    Decreasing links swap endpoints automatically; ``squared`` clamps the lower endpoint
    to ``0.0`` when a square-root link interval crosses zero. An endpoint outside the
    inverse-link domain is ``NaN``; both endpoints are ``NaN`` when ``half`` or ``mean`` is.
    """
    known = ~np.isnan(half)
    reach = np.where(known, half, 0.0)
    low, high = eta - reach, eta + reach
    ends = np.stack([mean_at(low), mean_at(high)])
    lower, upper = np.fmin(*ends), np.fmax(*ends)
    one_missing = np.isnan(ends).any(axis=0)
    below = lower <= mean  # When one end is NaN, fmin and fmax both equal the finite end.
    lower = np.where(known & (below | ~one_missing), np.minimum(lower, mean), np.nan)
    upper = np.where(known & ~(below & one_missing), np.maximum(upper, mean), np.nan)
    if squared:
        lower[known & ~np.isnan(mean) & (low <= 0.0) & (high >= 0.0)] = 0.0
    return lower, upper


def normal_quantile(level: float) -> float:
    """Return the two-sided standard normal quantile for a central ``level`` in ``(0, 1)``."""
    if not 0.0 < float(level) < 1.0:
        raise ValueError("level must lie strictly inside (0, 1)")
    return float(scipy.special.ndtri(0.5 + 0.5 * float(level)))


def mean_frame(index: pd.Index, mean: NDArray, lower: NDArray, upper: NDArray) -> pd.DataFrame:
    return pd.DataFrame({"mean": mean, "mean_lower": lower, "mean_upper": upper}, index=index)


def reference_frame(
    reference: Any, frame: EagerFrame, needed: Sequence[Any], blanks: Collection[Any] = ()
) -> EagerFrame:
    """Validate and coerce ``reference`` to a single-row or row-matched ``EagerFrame``.

    A mapping or ``Series`` is converted column by column so numeric columns keep numeric
    dtypes rather than upcasting to object. Columns listed in ``blanks``
    (``features.missing.blanks_pass``) may hold blank values on a single-row reference.
    """
    if isinstance(reference, Mapping | pd.Series):
        reference = pd.DataFrame({name: [value] for name, value in reference.items()})
    try:
        taken = as_eager_frame(reference)
    except ValueError as refused:
        raise ValueError(
            "reference: a dictionary or Series with one value per column, or a DataFrame with "
            "one row or one row per row of X is required."
        ) from refused
    missing = [name for name in needed if name not in taken.columns]
    if missing:
        raise ValueError(f"reference has no column {missing}, which the model requires.")
    if len(taken) == 1:
        for name in needed:
            value = taken.column_array(name)[0]
            if not isinstance(value, Hashable) or (name not in blanks and pd.isna(value)):
                raise ValueError(
                    f"reference column {name!r}: one value is required, got {value!r}."
                )
        return taken
    if len(taken) != len(frame):
        raise ValueError(
            f"reference has {len(taken)} rows, but X has {len(frame)}; pass one row or one row per row of X."
        )
    if (
        isinstance(taken.native, pd.DataFrame)
        and isinstance(frame.native, pd.DataFrame)
        and not taken.native.index.equals(frame.native.index)
    ):
        raise ValueError(
            "The index of reference does not match the index of X in row order; rows are paired "
            "by position. Reindex to match with reference.loc[X.index]."
        )
    return taken


# SuperGLM entry points


def _changed_terms(model) -> frozenset[str]:
    """Return names of terms changed after fitting by a hand edit or shape repair."""
    from superglm.model.report_ops import shape_repaired_feature_names

    edited = getattr(model, "_editor_edits", None) or {}
    stale = getattr(model, "_editor_inference_stale", False)
    names = (*(edited.get("terms", ()) if stale else ()), *shape_repaired_feature_names(model))
    return frozenset(map(str, names))


def _full_width(covariance: Any, active_groups: Sequence[Any], groups: Sequence[Any]) -> Any:
    """Pad an active-group covariance to full fitted width, placing zeros on dropped groups."""
    width = 1 + sum(group.size for group in groups)
    if covariance.shape[0] == width:
        return covariance
    if isinstance(covariance, BinaryScaledCovariance):
        base = _full_width(covariance.base, active_groups, groups)
        return BinaryScaledCovariance(base, covariance.exponent)
    start = {group.name: group.start for group in groups}
    at = [np.arange(group.end - group.start) + start[group.name] + 1 for group in active_groups]
    at = np.concatenate([np.zeros(1, dtype=np.intp), *at])
    full = np.zeros((width, width))
    full[np.ix_(at, at)] = covariance
    return full


def _glm_covariance(model, covariance: Any, changed: frozenset, shrunk: frozenset) -> Any:
    """Return the full-width augmented covariance for ``model``, or ``None`` if unavailable.

    Uses the original fit covariance after an editor edit, or the recomputed covariance
    after a shape repair. Returns ``None`` with a warning when no covariance is retained.
    """
    from superglm.model.explain_ops import (
        _EDITOR_STALE_INFERENCE_MESSAGE,
        _SHAPE_REPAIRED_INFERENCE_MESSAGE,
    )
    from superglm.model.report_ops import shape_repaired_feature_names
    from superglm.model.state_ops import augmented_covariance

    if covariance is not None:
        from superglm.inference.sandwich import bound_covariance

        bound = bound_covariance(model, covariance)
        if shrunk and not bound.with_priors:
            raise ValueError(
                "This robust covariance was saved by superglm 0.45 or earlier and omits the spread "
                f"between levels of {sorted(map(str, shrunk))}, which would understate standard "
                "errors for levels with few rows. Recompute it with model.sandwich_covariance(...)."
            )
        return bound.covariance
    if changed:
        repaired = shape_repaired_feature_names(model)
        ranked = model._solver_pirls_result().rank_info is not None
        if not (ranked or "_fit_inference_info" in model.__dict__):
            warn_caller(
                _SHAPE_REPAIRED_INFERENCE_MESSAGE if repaired else _EDITOR_STALE_INFERENCE_MESSAGE
            )
            return None
        read = (
            "after the fit by a shape repair, so standard errors are computed again at the "
            "repaired coefficients"
            if repaired
            else "by hand in the editor, so standard errors are taken from the original fit"
        )
        warn_caller(
            f"The curves of {sorted(changed)} were changed {read}, and any contribution or "
            "difference involving only these terms is left blank (NaN)."
        )
    fitted, active_groups = augmented_covariance(model)
    return _full_width(fitted, active_groups, model._groups)


def keep_unclaimed(model, predictor: LinkPredictor | None = None) -> Any:
    """Compute and cache ``unclaimed_directions`` in public coordinates, returning ``None`` if none exist.

    REML fits with a level hold carry their directions in ``PIRLSResult.held_directions``.
    """
    from superglm.model.fit_state import fitted_lambda2
    from superglm.model.runtime_canonicalize import _public_column_shifts

    if "_unclaimed_directions" not in model.__dict__:
        design, found = model._dm, None
        if design is not None and not issparse(getattr(model.result, "held_directions", None)):
            predictor = _glm_predictor(model) if predictor is None else predictor
            claimless = undetermined.claimless_rows(predictor.predictor.compiled)
            if claimless.any():
                rows = ~claimless & (np.asarray(model._fit_weights) > 0.0)
                found = undetermined.unclaimed_directions(
                    predictor, rows, fitted_lambda2(model), getattr(model, "_reml_penalties", None)
                )
                if found is not None:
                    terms = (model._runtime_canonical_state or {}).get("terms", {})
                    found[0][0] += _public_column_shifts(terms, design.p) @ found[0][1:]
        model.__dict__["_unclaimed_directions"] = found
    return model.__dict__["_unclaimed_directions"]


def _glm_directions(model, predictor: LinkPredictor) -> tuple[Directions, ...]:
    """Return aliased data/penalty null directions followed by boundary-only-row directions."""
    from superglm.model.estimability_ops import data_null_directions
    from superglm.model.separated_levels import unnamed_directions

    found = []
    null = data_null_directions(model, curves=True)
    if null is not None:
        # Transform to equilibrated coordinates: (t_0 / alpha_scale, (x - t_0 * centre) / scale).
        inverse = np.divide(1.0, null.scale, out=np.zeros_like(null.scale), where=null.scale > 0.0)
        centre, own, floor = (
            null.centre * inverse,
            null.dual * inverse[:, None],
            null.alpha_scale**-2,
        )
        found.append(
            Directions(
                predictor.moved(np.vstack([np.zeros(null.dual.shape[1]), null.dual])),
                np.vstack([-null.centre @ own, own]),
                np.append(floor + centre @ centre, inverse**2),
                cross=np.append(0.0, centre * inverse),
                floor=floor,
            )
        )
    recorded = undetermined.recorded_directions(predictor, sets=False)
    for exact in (recorded, unnamed_directions(model)):
        if exact is not None:
            found.append(Directions(predictor.moved(exact), exact, exact**2, cause="unclaimed"))
    if (unclaimed := keep_unclaimed(model, predictor)) is not None:
        found.append(Directions(predictor.moved(unclaimed[0]), *unclaimed, cause="unclaimed"))
    return tuple(found)


def glm_repeated_terms(model) -> list[tuple[Any, ...]]:
    """Return sets of terms in a fitted ``SuperGLM`` whose training columns cannot be told apart."""
    from superglm.model.estimability_ops import data_null_directions

    null = data_null_directions(model, curves=True)
    if null is None:
        return []
    beside = np.vstack([np.zeros(null.dual.shape[1]), null.dual])
    return undetermined.repeated_terms(_glm_predictor(model).columns, beside)


def _glm_priors(model, predictor: LinkPredictor) -> dict[Any, LevelPrior]:
    """Build between-level priors from each penalty component's own ``variance_component_scale``."""
    from superglm.inference.random_effects import COLLAPSED_EDF
    from superglm.model.reml_finalize import variance_component, variance_component_scale

    if not predictor.shrunk:
        return {}
    exponent, lambdas = model._solver_pirls_result().weight_exponent, model._reml_lambdas

    def spread(component: Any) -> float:
        scale = variance_component_scale(model, component)
        return variance_component(scale, lambdas[component.name], exponent)

    def flat(component: Any) -> bool:
        return (model._group_edf or {}).get(component.group_name, np.nan) < COLLAPSED_EDF

    term = {group.name: group.feature_name for group in model._groups}
    penalties = [(term[c.group_name], c) for c in model._reml_penalties]
    return level_priors(penalties, spread, flat)


def _any_level(spec: Any) -> Any:
    """Return a shallow copy of a random-effect or factor-smooth spec that accepts unseen levels."""
    if isinstance(spec, RandomEffect | FactorSmooth):
        spec = copy(spec)
        spec.unseen = "population"
    return spec


def _glm_predictor(model, *, population: bool = False) -> LinkPredictor:
    specs, crossed = model._specs, model._interaction_specs
    if population:
        specs, crossed = (
            {name: _any_level(spec) for name, spec in own.items()} for own in (specs, crossed)
        )
    compiled = SimpleNamespace(
        groups=tuple(model._groups),
        design=model._dm,
        specs=specs,
        feature_order=tuple(model._feature_order),
        interaction_specs=crossed,
        interaction_order=tuple(model._interaction_order),
    )
    coefficients = np.append(float(model.result.intercept), model.result.beta)
    state = SimpleNamespace(
        name="eta", coefficient_slice=slice(0, len(coefficients)), intercept_index=0
    )
    fitted = SimpleNamespace(name="eta", compiled=compiled, intercept=True)
    return LinkPredictor(fitted, state, coefficients)


@dataclass(frozen=True)
class _GLMRows:
    """Validated inputs and assembled ``LinkPredictor`` for a ``SuperGLM`` prediction call.

    ``offset`` holds the net offset contribution: ``None`` when ``offset`` is omitted (with
    no reference) or when ``reference_offset`` is omitted (so ``reference`` reuses ``X``'s
    offset), and an array otherwise (zeros if ``offset`` and ``reference_offset`` match).
    """

    predictor: LinkPredictor
    frame: EagerFrame
    reference: EagerFrame | None
    offset: NDArray | None
    index: pd.Index


def _glm_rows(
    model,
    X: FrameLike,
    offset: Any,
    reference: Any = None,
    reference_offset: Any = None,
    *,
    random_effects: str,
    covariance: Any = None,
    errors: bool,
) -> _GLMRows:
    """Validate shared arguments for ``SuperGLM`` link, contribution, and interval methods.

    When ``reference_offset`` is omitted, the reference row is evaluated at ``X``'s offset.
    """
    from superglm.model.base import check_random_effects
    from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded
    from superglm.model.input_validation import validate_prediction_offset, validate_x_columns
    from superglm.offset_input import OFFSET as OWN_OFFSET
    from superglm.offset_input import model_reads_offset, offset_frame

    check_random_effects(random_effects)
    _ensure_factor_smooth_levels_recorded(model)
    predictor = _glm_predictor(model, population=random_effects == "population")
    needed = prediction_design._required_columns([predictor.predictor])
    designs, terms = designs_of([predictor.predictor]), predictor.predictor.compiled.specs
    frame = as_eager_frame(offset_frame(model, X, offset))
    index = row_index(X, len(frame))
    frame.require_columns(needed)
    with naming_blanks(frame, designs):
        validate_x_columns(frame, needed, terms)
        check_numbers(frame, designs)
    added = validate_prediction_offset(offset, len(frame), frame=frame)
    if reference is None:
        if reference_offset is not None:
            raise ValueError("reference_offset requires reference to be provided.")
        beside = given = None
    else:
        columns = [name for name in needed if name != OWN_OFFSET]
        beside = given = reference_frame(reference, frame, columns, blanks_pass(designs))
        if reference_offset is not None and np.ndim(reference_offset) == 0:
            reference_offset = np.full(len(beside), reference_offset, dtype=np.float64)
        its_offset = validate_prediction_offset(
            reference_offset, len(beside), frame=beside, name="reference_offset"
        )
        read_at = its_offset
        if read_at is None and model_reads_offset(model):
            read_at = added
            if len(beside) == 1:
                beside = as_eager_frame(beside.take_rows(np.zeros(len(frame), dtype=np.intp)))
        beside = as_eager_frame(offset_frame(model, beside.native, read_at))
        try:
            with naming_blanks(beside, designs):
                validate_x_columns(beside, needed, terms)
                check_numbers(beside, designs)
        except ValueError as refused:
            raise ValueError(f"Invalid reference: {refused}") from refused
        if its_offset is None:
            added = None
        else:
            added = np.broadcast_to((0.0 if added is None else added) - its_offset, len(frame))
    warn_blanks(frame, designs, given)
    predictor = replace(predictor, directions=_glm_directions(model, predictor))
    if errors:
        changed = _changed_terms(model)
        fitted = _glm_covariance(model, covariance, changed, predictor.shrunk)
        its = [own for name, own in predictor.columns.items() if str(name) in changed]
        columns = np.any(its, axis=0) if its else None
        predictor = replace(predictor, covariance=fitted, changed=columns)
        shared = getattr(model, "_shared_noise", None) if covariance is None else None
        predictor = replace(predictor, apart=getattr(shared, "apart", None))
        if shared is not None and np.any(shared.silent):
            moved = predictor.moved(shared.silent[:, None].astype(float))
            predictor = replace(predictor, unjudged=(Unjudged(moved, shared.unjudged),))
    predictor = replace(predictor, priors=_glm_priors(model, predictor))
    return _GLMRows(predictor, frame, beside, added, index)


def glm_link(
    model,
    X: FrameLike,
    offset: Any,
    *,
    se_fit: bool,
    reference: Any,
    reference_offset: Any,
    random_effects: str,
    covariance: Any,
    reach: Callable[[DesignRows], NDArray[np.float64]] | None = None,
) -> Any:
    """Compute linear-predictor values (or differences from ``reference``) and optional SEs.

    When ``reach`` is given, multiplies each row's standard error by ``reach(contrast)``.
    """
    from superglm.model import base

    asked = _glm_rows(
        model,
        X,
        offset,
        reference,
        reference_offset,
        random_effects=random_effects,
        covariance=covariance,
        errors=se_fit,
    )
    n = len(asked.frame)
    changes = None if reference is None else np.empty((n, 1))
    errors = np.empty((n, 1)) if se_fit else None
    target = (replace(asked.predictor, reach=reach), changes, errors)
    population = random_effects == "population"
    causes, blank = fill([target], asked.frame, asked.reference, population=population)
    undetermined.warn_of(causes, np.flatnonzero(blank), errors=se_fit)
    if changes is None:  # Match predict()'s linear-predictor summation bit for bit.
        with unseen_routing_quiet():
            eta = base.predict_eta_raw_exact(
                model, asked.frame, offset, random_effects=random_effects, warn=False
            )
    else:
        eta = changes[:, 0] if asked.offset is None else changes[:, 0] + asked.offset
    return eta if errors is None else (eta, errors[:, 0])


def glm_parts(
    model,
    X: FrameLike,
    offset: Any,
    *,
    reference: Any,
    reference_offset: Any,
    se_fit: bool,
    random_effects: str,
    covariance: Any,
) -> Any:
    """Compute per-term linear-predictor contributions and optional SEs for ``SuperGLM``."""
    asked = _glm_rows(
        model,
        X,
        offset,
        reference,
        reference_offset,
        random_effects=random_effects,
        covariance=covariance,
        errors=se_fit,
    )
    values, errors, labels = fill_parts(
        [asked.predictor],
        {asked.predictor.name: asked.offset},
        asked.frame,
        asked.reference,
        errors=se_fit,
        population=random_effects == "population",
    )
    columns = pd.Index([column for _, column in labels], tupleize_cols=False)
    frames = [
        pd.DataFrame(found, index=asked.index, columns=columns, copy=False)
        for found in (values, errors)
        if found is not None
    ]
    return tuple(frames) if se_fit else frames[0]


def glm_mean_interval(
    model, X: FrameLike, offset: Any, *, level: float, random_effects: str, covariance: Any
) -> pd.DataFrame:
    """Compute predicted means and two-sided confidence intervals for ``SuperGLM``."""
    from superglm.links import SqrtLink
    from superglm.model import base

    quantile = normal_quantile(level)
    shared = getattr(model, "_shared_noise", None) if covariance is None else None

    def reach(rows: DesignRows) -> NDArray[np.float64]:
        # Under cluster=, use Student's t on the equal clusters behind each row's mean.
        if shared is None:
            return np.full(rows.shape[0], quantile)
        return shared.reach(rows, 1.0 - float(level))

    eta, half = glm_link(
        model,
        X,
        offset,
        se_fit=True,
        reference=None,
        reference_offset=None,
        random_effects=random_effects,
        covariance=covariance,
        reach=reach,
    )
    mean = base.predicted_mean(model, eta)
    ends = mean_ends(
        eta,
        half,
        mean,
        lambda at: base.predicted_mean(model, at, warn=False),
        squared=isinstance(model._link, SqrtLink),
    )
    return mean_frame(row_index(X, len(mean)), mean, *ends)
