"""Categorical feature: one-hot dummies as a single group.

Group lasso can zero out the entire factor (all levels shrink to base
simultaneously), which is the correct variable selection behavior.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from superglm._row_arrays import label_values
from superglm._warn import quiet_warnings, warn_feature
from superglm.features.constraint import (
    DIFFERENCES_KINDS,
    ConstraintRules,
    ConstraintSpec,
    RuledTerm,
)
from superglm.features.given_curve import cap_shifts
from superglm.features.missing import (
    LEVEL,
    Blank,
    coded_support,
    covering_blanks,
    labelled,
    level_of_a_blank,
    option_text,
    placed,
    reads_average,
    set_option,
    shares,
    takes_blanks,
)
from superglm.types import GroupInfo, LinearConstraintSet

# The named unseen policies; any other `unseen=` text names a group.
_UNSEEN_POLICIES = ("error", "base")
# The named base policies; any other `base=` names a level.
_BASE_POLICIES = ("most_exposed", "first")


def _validate_observed_categorical_levels(
    observed: set,
    known_levels: set,
    *,
    context: str = "",
) -> None:
    """Raise for observed levels outside a fitted categorical domain."""
    _refuse_unseen_categorical_levels(observed - known_levels, known_levels, context=context)


def _refuse_unseen_categorical_levels(unseen: set, known_levels: set, *, context: str = "") -> None:
    """Name rejected labels without equating them with known labels again."""
    if unseen:
        # Sort by str: a domain may mix types (numeric bands beside a labelled
        # special), and a bare sorted() would raise TypeError from the error path itself.
        msg = (
            f"Encountered unseen categorical levels at predict time: "
            f"{sorted(unseen, key=str)}. All levels must be among those seen "
            f"during fit: {sorted(known_levels, key=str)}."
        )
        if context:
            msg = f"[{context}] {msg}"
        raise ValueError(msg)


def _validate_missing_only(x: NDArray, *, context: str = "") -> None:
    """Raise ``ValueError`` if ``x`` contains any missing value, ignoring unseen levels.

    Separated from unseen-level validation so ``unseen="base"`` and named-group
    policies still reject missing values while routing unseen levels.
    """
    # Every missing sentinel (None, NaN, pd.NA, pd.NaT) is missing rather than an unseen level;
    # checking distinct values avoids scanning repeated levels row by row.
    import pandas as pd

    try:
        distinct = pd.unique(np.asarray(x).ravel())
    except TypeError:  # Fall back to scanning every element when a label is unhashable.
        distinct = x
    if np.any(pd.isna(distinct)):
        msg = "Categorical column contains missing values (NaN or None)."
        if context:
            msg = f"[{context}] {msg}"
        raise ValueError(msg)


def _validate_categorical_levels(x: NDArray, known_levels: set, *, context: str = "") -> None:
    """Raise ValueError if x contains levels not seen during fit.

    Parameters
    ----------
    x : array-like
        Categorical values to validate.
    known_levels : set
        Levels seen during build() / fit().
    context : str, optional
        Feature name for error message context.
    """
    import pandas as pd

    _validate_missing_only(x, context=context)

    # Hash, don't sort: membership is all that is needed, `np.unique` costs an
    # O(n log n) interpreter-bound sort, and an object column of mixed types has no
    # order but hashes fine.
    observed = set(pd.unique(np.asarray(x).ravel()).tolist())
    _validate_observed_categorical_levels(
        observed,
        known_levels,
        context=context,
    )


def _grouping_labels(x: NDArray) -> NDArray:
    """Return string labels used by LevelGrouping, preserving missing-value checks."""
    import pandas as pd

    x = np.asarray(x).ravel()
    if np.asarray(pd.isna(x)).any():
        raise ValueError("Categorical column contains missing values (NaN or None).")
    return pd.Series(x).astype(str).to_numpy()


def _refuse_uncovered_training_levels(observed: set, grouping) -> None:
    """Raise, as a fit, for training labels that ``grouping`` does not cover."""
    uncovered = observed - set(grouping.all_original_levels)
    if uncovered:
        raise ValueError(
            f"Training data contains levels the grouping does not cover: "
            f"{sorted(uncovered, key=str)}. Covered: "
            f"{sorted(grouping.all_original_levels, key=str)}. Build the grouping from the "
            f"full column, or pass the data to Structure.apply(model, X=data), which places "
            f"them where the structure sends new levels."
        )


def _resolve_categorical_labels(
    x: NDArray,
    grouping,
    *,
    known_levels: set | None = None,
    context: str = "",
    at_fit: bool = False,
) -> NDArray:
    """Resolve one categorical parent's raw labels into its fitted level domain.

    A grouped categorical's public input is always the ORIGINAL labels (group
    labels are not an alternative domain).  Validate the raw domain, apply the
    mapping once, then (when fitted levels are supplied) certify that the collapsed
    level was present at fit.  ``at_fit`` reports a label the grouping does not
    cover as training data rather than as unseen at fit.
    """
    x = np.asarray(x).ravel()
    if grouping is None:
        if known_levels is not None:
            _validate_categorical_levels(x, known_levels, context=context)
        return x

    import pandas as pd

    labels = _grouping_labels(x)
    observed = set(pd.unique(labels).tolist())
    if at_fit:
        _refuse_uncovered_training_levels(observed, grouping)
    _validate_observed_categorical_levels(
        observed,
        set(grouping.all_original_levels),
        context=context,
    )
    mapping = grouping.original_to_group
    resolved = pd.Series(labels, copy=False).map(mapping).to_numpy()
    if known_levels is not None:
        _validate_observed_categorical_levels(
            set(pd.unique(resolved).tolist()),
            known_levels,
            context=context,
        )
    return resolved


def _unorderable(values: NDArray) -> bool:
    """Whether ``values`` has distinct values that can be listed but not sorted.

    Only then is a failed ``pd.factorize(sort=True)`` a missing order, which ``levels=``
    supplies; any other failure (an unhashable value, say) is not.
    """
    import pandas as pd

    try:
        distinct = pd.unique(np.asarray(values, dtype=object).ravel())
    except TypeError:
        return False
    try:
        sorted(distinct)
    except TypeError:
        return True
    return False


def _codes_against(values: NDArray, levels: list) -> NDArray:
    """Index *values* into *levels*, coding anything absent as -1.

    `pd.Categorical(values, categories=levels)` states the same thing, but
    pandas has deprecated -- and will eventually reject -- values outside the
    declared categories, and values outside the universe are exactly what this
    call exists to find. A unique-Index lookup is the supported spelling; every
    call site holds a universe that is unique by construction.

    Levels that are all ``str`` are looked up in a dict, which answers as the Index does. Any
    other label (bool, number, date, None, NaN) is the Index's to compare, since it decides by
    dtype what matches what (a bool does not match 1) and a dict does not.
    """
    import pandas as pd

    values = label_values(np.asarray(values), levels)
    position = {level: code for code, level in enumerate(levels)}
    plain = len(position) == len(levels) and all(type(level) is str for level in levels)
    if plain and values.ndim <= 1:
        try:
            if values.size <= _DICT_LOOKUP_ROWS:
                # A quote is a few rows: a dict read per value is faster than building an Index.
                return np.fromiter(
                    (position.get(value, -1) for value in values.ravel()),
                    dtype=np.intp,
                    count=values.size,
                ).reshape(values.shape)
            # A column holds few distinct labels: hash its rows once (factorize), look the distinct
            # ones up in the universe, and read each row's code back. A missing value factorizes to
            # -1, absent.
            row_codes, distinct = pd.factorize(values)
            distinct_codes = np.fromiter(
                (position.get(value, -1) for value in distinct), dtype=np.intp, count=len(distinct)
            )
            return np.append(distinct_codes, -1)[row_codes]
        except TypeError:  # an unhashable label: the Index answers, or raises as it always did
            pass
    return np.asarray(pd.Index(levels).get_indexer(values), dtype=np.intp)


#: Rows up to which a ``str`` level is looked up in a dict instead of a pandas Index built for the call.
_DICT_LOOKUP_ROWS = 64

#: Opening of the warning for rows whose level was unseen at fit.
UNSEEN_ROUTING_WARNING = "Routing rows with categorical levels unseen at fit"

#: Whether this context gives the unseen-level warning. A caller that scores a frame in row blocks
#: sets it for the blocks, because each would count only its own rows, and gives the warning once
#: from a whole-frame call. A context variable belongs to its thread and is inherited by the
#: helpers a pooled section starts, so no process-wide warning filter is touched.
_UNSEEN_ROUTING_QUIET: ContextVar[bool] = ContextVar("superglm_unseen_routing_quiet", default=False)


@contextmanager
def unseen_routing_quiet() -> Iterator[None]:
    """Within this block the calling context does not warn of levels unseen at fit."""
    token = _UNSEEN_ROUTING_QUIET.set(True)
    try:
        yield
    finally:
        _UNSEEN_ROUTING_QUIET.reset(token)


def _warn_unseen_routed(x: NDArray, codes: NDArray, *, group: Any = None) -> None:
    """Warn once per call for rows with a negative code: routed to base, or to ``group``."""
    novel_rows = codes < 0
    if not novel_rows.any() or _UNSEEN_ROUTING_QUIET.get():
        return
    novel = sorted(set(np.asarray(x)[novel_rows].tolist()), key=str)
    if group is None:
        destination = "the base level (unseen='base')"
        effect = "They contribute nothing to the linear predictor."
    else:
        destination = f"the group {group!r} (unseen={group!r})"
        effect = "They take that group's effect."
    warnings.warn(
        f"{UNSEEN_ROUTING_WARNING} to {destination}: "
        f"{novel} over {int(novel_rows.sum())} row(s). {effect}",
        UserWarning,
        stacklevel=3,
    )


def _route_unseen_to_group(x: NDArray, grouping, universe: list, group: Any) -> NDArray:
    """Resolve raw labels through ``grouping``, sending each level unseen at fit to ``group``.

    A raw label the grouping does not know, or whose group has no place in the
    fitted ``universe``, is unseen: its rows take ``group``'s label and effect, with
    one warning naming those levels and their row count.  This is scikit-learn's
    ``OneHotEncoder`` rule with ``handle_unknown="warn"`` (``"infrequent_if_exist"``
    plus the warning); here the user names the group and the fit has checked it
    exists.  ``group=None`` is ``unseen="base"`` under a grouping: unseen rows keep
    a label no fitted level matches, code as ``-1`` and take the base.
    """
    import pandas as pd

    raw = np.asarray(x).ravel()
    resolved = (
        pd.Series(_grouping_labels(raw), copy=False)
        .map(grouping.original_to_group)
        .to_numpy(dtype=object)
    )
    # A label the grouping lacks maps to NaN, which no fitted level matches.
    codes = _codes_against(resolved, universe)
    if (codes < 0).any():
        _warn_unseen_routed(raw, codes, group=group)
        if group is not None:
            resolved[codes < 0] = group
    return resolved


def levels_without_rows(spec: Any) -> NDArray[np.bool_]:
    """Return a boolean mask of levels carrying no positive-weight training rows.

    Mask order matches the term's reporting table. Such levels are held fixed at
    fit time (``Categorical._pinned_levels``, ``OrderedCategorical._pinned_specials``),
    so their reported standard errors are blank; the same holds for ``"(missing)"``
    when blank rows read the average of the other levels.
    """
    held = {*getattr(spec, "_pinned_levels", ()), *getattr(spec, "_pinned_specials", ())}
    held |= {LEVEL} if reads_average(spec) else set()
    levels = getattr(spec, "_ordered_levels", None) or spec._levels
    return np.array([level in held for level in levels], dtype=bool)


def _categorical_rules(constraint: ConstraintSpec | ConstraintRules | None) -> ConstraintRules:
    """The rules a ``Categorical`` stores for ``constraint``: a cap, or none."""
    if constraint is None:
        return ConstraintRules(())
    rules = ConstraintRules((constraint,)) if isinstance(constraint, ConstraintSpec) else constraint
    if not isinstance(rules, ConstraintRules):
        raise TypeError(
            f"Categorical constraint must be None or a cap such as Constraint.fit.cap(0.7, 1.5), "
            f"got {constraint!r}"
        )
    shape = next((rule for rule in rules if rule.kind not in ("cap", *DIFFERENCES_KINDS)), None)
    if shape is not None:
        if shape.kind == "anchor":
            raise ValueError(
                f"{shape.describe()} is a point on a curve and needs a continuous spline; a "
                "Categorical's relativities are measured from its base level"
            )
        raise ValueError(
            f"Categorical takes only a cap, but got {shape.describe()}, a shape rule that "
            f"needs ordered levels; use OrderedCategorical with this rule, or drop it"
        )
    rules.validate()
    return rules


class Categorical(RuledTerm):
    """One-hot encoded categorical feature.

    Parameters
    ----------
    base : str
        How to choose the reference level.

        - ``'most_exposed'`` - level with highest total sample_weight (default,
          best for insurance)
        - ``'first'`` - first level in the level universe (alphabetical when
          inferred, as declared when ``levels=`` or a categorical dtype bounds it)

        Or pass a specific level name as a string.
    grouping : LevelGrouping, optional
        Collapse original levels into groups before fitting.
    levels : list | tuple | Series | ndarray | CategoricalDtype, optional
        The level universe to bind to.  With a ``grouping`` this declares the RAW,
        pre-collapse universe, which the grouping must cover exactly.  Levels with
        no training rows are pinned to base rather than dropped; training rows
        outside the universe are an error.
    unseen : str
        Predict-time policy for levels outside the universe.  ``'error'`` (default)
        raises; ``'base'`` routes those rows, raw labels a ``grouping`` does not
        know included, to the base level with one warning per call.  Any other value
        names a group of ``grouping`` whose effect those levels then take, again
        with one warning per call; the fit checks that the group exists and has a
        place in the fitted universe.
    constraint : ConstraintSpec | ConstraintRules, optional
        Fit-time cap ``Constraint.fit.cap(lo, hi)`` bounding each level's displayed effect
        against the base level within ``[lo, hi]``: a multiplicative factor on a log link,
        an odds ratio on a logit link, or an additive amount on any other link.  Shape rules
        require ordered levels; use ``OrderedCategorical`` for them.
    missing : {"error", "level", "average"}, default="error"
        How to handle blank values (``NaN``, ``None``, pandas ``NA``, Polars
        ``null``) in this column. ``"error"`` refuses them at fit and predict
        time (literal ``"(missing)"`` is treated as an ordinary level when
        ``missing="error"``). ``"level"`` pools blank rows and any literal
        ``"(missing)"`` into an additional level ``"(missing)"``, placed last
        and never chosen automatically as the base (a grouping may still fold it
        into another group). ``"average"`` gives blank rows (and literal
        ``"(missing)"``) no level and reads the average of the fitted levels.
    """

    # What the term is, and the weights its build learns from
    # (``_predictor_compiler._Build.weight``). The base and level reporting follow the reporting weights.
    _term_kind = "categorical"
    _build_weight = "reporting"

    # Class-level defaults for the level-universe state.  Unpickling bypasses
    # `__init__`, so a spec pickled before this state existed needs these names to
    # exist; a class attribute does that without a `__setstate__` to keep in step.
    # The values are the pre-feature behaviour: no declared universe, an inferred
    # source, nothing pinned, `unseen="error"`.  IMMUTABLE defaults only, since a
    # class attribute is shared by every instance that never assigns its own.
    unseen: str = "error"
    _declared_levels: list | None = None
    _level_source: str = "inferred"
    _pinned_levels: tuple | list = ()
    _base_fallback: tuple | None = None
    _pinned_base: Any | None = None
    # Whether `base=` names a level although it reads "first" or "most_exposed".
    # Only a rebuild sets it, for a reference a fit resolved or a user chose.
    _base_is_level: bool = False
    # The levels of the ordered term this one frees (``categorical_from_ordered``): its
    # column is read through them, as the ordered term reads it.
    _ordered_level_labels: tuple | None = None
    # Levels with exposure but only boundary responses at fit (the build's
    # separation scan); ``predict`` names them when it meets them.
    _separated_levels_at_fit: tuple = ()
    # The log relativities its cap is against, read at each fit (``given_curve.read_given``).
    _given: dict | None = None
    # Blank-value policy and the last fit's blank-row state (``features.missing``).
    missing: Literal["error", "level", "average"] = "error"
    _blank: Blank | None = None

    def __init__(
        self,
        base: Literal["most_exposed", "first"] | str = "most_exposed",
        grouping=None,
        *,
        levels=None,
        unseen: Literal["error", "base"] | str = "error",
        constraint: ConstraintSpec | ConstraintRules | None = None,
        missing: Literal["error", "level", "average"] = "error",
    ):
        from superglm.features._level_source import resolve_level_source

        set_option(self, missing)
        self._constraint_rules = _categorical_rules(constraint)

        # A group label can only be checked against the grouping at fit
        # (`_require_unseen_group`): an editor rebuild may hand over a grouping
        # that no longer holds the group, and that is a refit's refusal.
        if not isinstance(unseen, str):
            raise ValueError(
                f"unseen must be 'error', 'base' or the label of a group of grouping=, "
                f"got {unseen!r}"
            )
        if grouping is not None and not all(
            hasattr(grouping, field)
            for field in ("original_to_group", "all_original_levels", "grouped_levels")
        ):
            raise TypeError(
                f"grouping= takes a LevelGrouping, not {type(grouping).__name__}. Build one "
                "from the column with collapse_levels, for example "
                "Categorical(grouping=collapse_levels(X['region'], groups={'North': ['N1', "
                "'N2']})), which keeps every level it does not list as its own group."
            )
        if grouping is not None and takes_blanks(self):
            grouping = covering_blanks(grouping)
        self.base = base
        self.unseen = unseen
        self._grouping = grouping
        self._declared_levels: list | None = (
            None
            if levels is None
            else resolve_level_source(levels, context="Categorical", blanks=takes_blanks(self))
        )
        self._level_source: str = "declared" if levels is not None else "inferred"
        if self._declared_levels is not None and grouping is not None:
            # LevelGrouping keys are stringified raw labels (`_grouping_labels`),
            # so the coverage test has to be asked in that same domain.
            uncovered = [
                lev for lev in self._declared_levels if str(lev) not in grouping.original_to_group
            ]
            if uncovered:
                raise ValueError(
                    f"levels= contains labels not covered by the grouping: "
                    f"{sorted(uncovered, key=str)}. Build the grouping from the "
                    f"full column so every declared level maps somewhere."
                )
            # And the other way: a label the grouping maps but levels= leaves
            # out would be fitted and scored through its group, though the
            # declaration says it is not a level. ``(missing)`` needs no declaration.
            declared = {LEVEL, *(str(lev) for lev in self._declared_levels)}
            undeclared = [raw for raw in grouping.original_to_group if raw not in declared]
            if undeclared:
                raise ValueError(
                    f"grouping= covers labels that levels= leaves out: "
                    f"{sorted(undeclared, key=str)}. Add them to levels=, or build the "
                    f"grouping from the declared levels only."
                )
        self._levels: list = []
        self._base_level: str = ""
        self._non_base: list = []
        self._pinned_levels: list = []
        self._base_fallback: tuple | None = None
        self._pinned_base: Any | None = None
        self._base_is_level: bool = False

    def _build_monotone_constraints_raw(self) -> LinearConstraintSet:
        """Rows ``A @ beta >= b`` holding the cap on every emitted level.

        Each emitted column's coefficient is that level's log relativity
        against the base, as printed (``reconstruct``), so a cap is the two
        rows ``log lo <= beta_j <= log hi`` per column, less an open side's. The base and pinned
        levels print at 1, which every cap contains. A cap against given
        relativities is around those, and takes no row at a level without one.
        """
        cap = next(rule for rule in self._constraint_rules if rule.kind == "cap")
        shifts = cap_shifts(self, self._non_base)
        capped = np.flatnonzero(~np.isnan(shifts[0]))
        floor, ceiling = cap._predictor_bounds[:, None] + shifts[:, capped]
        b, sign = np.concatenate([floor, -ceiling]), np.repeat([1.0, -1.0], len(capped))
        kept = np.flatnonzero(b > -np.inf)
        A = np.zeros((len(kept), len(self._non_base)))
        A[np.arange(len(kept)), np.tile(capped, 2)[kept]] = sign[kept]
        return LinearConstraintSet(A=A, b=b[kept])

    def _capped_levels(self) -> NDArray[np.bool_]:
        """Which emitted levels a cap holds: none without one."""
        if not self._constraint_rules:
            return np.zeros(len(self._non_base), dtype=bool)
        return ~np.isnan(cap_shifts(self, self._non_base)[0])

    def _held_both_ways(self) -> bool:
        """Return whether a relativity cap bounds every emitted level to the base on both sides."""
        sides = [side for rule in self._constraint_rules for side in cast(tuple, rule.bounds)]
        return bool(sides) and None not in sides and bool(self._capped_levels().all())

    def _bounded_levels(self, gone: Collection, way: str = "zero") -> set:
        """Return levels a fit-time cap stops from separating beside ``gone`` along ``way``.

        ``way == "zero"`` is downward divergence: a lower bound holds capped non-base levels
        unless the base level also separates, which an upper bound prevents while any capped
        level stays outside ``gone``. ``way == "one"`` is upward divergence, swapping the sides.
        """
        if not gone or not self._constraint_rules:
            return set()
        floor, ceiling = cast(tuple, next(iter(self._constraint_rules)).bounds)
        floor, ceiling = (ceiling, floor) if way == "one" else (floor, ceiling)
        tied = set(itertools.compress(self._non_base, self._capped_levels()))
        if self._base_level in gone and (ceiling is None or tied <= set(gone)):
            return set()
        return {self._base_level} | (set() if floor is None else tied)

    def __repr__(self) -> str:
        n, blanks = len(self._levels), option_text(self, ", ")
        if n:
            return f"Categorical(base={self.base!r}, {n} levels, ref={self._base_level!r}{blanks})"
        return f"Categorical(base={self.base!r}{blanks})"

    def adopt_dtype_categories(self, categories: list) -> None:
        """Adopt a dtype-declared universe unless one is already declared.

        Under a grouping, categories are converted with the same label normalisation
        used during fitting and any category outside the grouping is dropped, so
        rows holding it are rejected or routed just like the same label in a string
        column.
        """
        if self._declared_levels is None:
            from superglm.features._level_source import resolve_level_source

            levels = resolve_level_source(list(categories), context="Categorical dtype categories")
            if self._grouping is not None:
                import pandas as pd

                raw = _grouping_labels(labelled(self, pd.Series(levels).to_numpy()))
                known = self._grouping.original_to_group
                levels = [v if str(v) == at else at for v, at in zip(levels, raw) if at in known]
            self._declared_levels = levels
            self._level_source = "dtype"

    def apply_level_binding(self, binding) -> None:
        """Adopt a full-frame binding: universe if unset, base pin if unpinned."""
        if self._declared_levels is None and binding.levels is not None:
            self._declared_levels = list(binding.levels)
            self._level_source = "full-frame"
        if binding.base is not None and self.base == "most_exposed" and not self._base_is_level:
            self._pinned_base = binding.base

    def resolve_binding(self, values: NDArray, sample_weight=None):
        """Compute this spec's full-frame binding without mutating the spec."""
        import copy

        from superglm.types import LevelBinding

        # Build on a throwaway copy so grouping, ordering, exposure and the
        # NaN checks stay single-sourced in `build` -- a second inference path
        # here is a second thing to keep in step.
        probe = copy.deepcopy(self)
        with quiet_warnings():
            probe.build(values, sample_weight=sample_weight)
        if self._grouping is None:
            return LevelBinding(levels=tuple(probe._levels), base=probe._base_level)

        # Under a grouping the binding must carry the RAW, pre-collapse universe:
        # `apply_level_binding` stores it as `_declared_levels` and `_working_universe`
        # maps each one through `grouping.original_to_group`.  The raw labels are read in
        # the grouping path's str-cast domain; `build` above has already rejected missing
        # values and unmappable raws.  The base stays the probe's own fitted level (a
        # GROUP).  Ordered by (group, raw) so the image comes out in sorted GROUP order,
        # as the unbound path's `pd.factorize(sort=True)` gives; sorting raws alone would
        # silently permute the design columns and move `base="first"`.
        to_group = self._grouping.original_to_group
        labels = _grouping_labels(labelled(self, values))
        raws = sorted(set(labels.tolist()), key=lambda raw: (to_group[raw], raw))
        return LevelBinding(levels=tuple(raws), base=probe._base_level)

    def _working_universe(self) -> list | None:
        """The bound universe in build coordinates, or None when unbound.

        `levels=` declares RAW labels; under a grouping the design speaks group
        labels, so the declared raws are mapped through and de-duplicated in
        first-occurrence order.
        """
        if self._declared_levels is None:
            return None
        if self._grouping is None:
            return self._with_blank_last(self._declared_levels)
        to_group = self._grouping.original_to_group
        return self._with_blank_last(
            dict.fromkeys(to_group[str(lev)] for lev in self._declared_levels)
        )

    def add_levels_without_rows(self, levels: Iterable) -> None:
        """Register ``levels`` as known levels pinned to the fitted reference level.

        Must be called after fitting. New levels get no design column and predict at the
        reference level rather than as unseen; ``_levels`` is re-sorted with ``"(missing)"``
        kept last when blank rows carry their own level.
        """
        import pandas as pd

        if new := [level for level in levels if level not in self._levels]:
            every = pd.factorize(np.array([*self._levels, *new], dtype=object), sort=True)[1]
            self._levels = self._with_blank_last(every)
            self._pinned_levels = [*self._pinned_levels, *new]

    def _with_blank_last(self, levels: Any) -> list:
        """Return ``levels`` as a list with ``"(missing)"`` placed last when opted in.

        Leaves ``levels`` unchanged when a grouping folds blanks into another group.
        """
        if not takes_blanks(self) or level_of_a_blank(self) != LEVEL:
            return list(levels)
        return [*(lev for lev in levels if lev != LEVEL), LEVEL]

    def build(
        self,
        x: NDArray,
        sample_weight: NDArray[np.floating] | None = None,
    ) -> GroupInfo:
        """Build sparse one-hot design columns, choosing the base level from *x*."""
        return self._build_with_codes(x, sample_weight, stacklevel=3)[0]

    def _build_with_codes(
        self,
        x: NDArray,
        sample_weight: NDArray[np.floating] | None = None,
        *,
        stacklevel: int = 2,
        feature_name: str | None = None,
        stops: Sequence[tuple[str, NDArray[np.bool_]]] = (),
    ) -> tuple[GroupInfo, NDArray]:
        """``build``, and every row's code against the fitted level universe.

        The codes index ``_levels`` (base and pinned levels included) and are never
        negative: a row outside the universe is refused above.  A caller that scans the
        same rows (the separation scan) reads them instead of coding the column again.
        ``stacklevel`` is the frame, counted from this method, to which build warnings are
        attributed. ``stops`` supplies ``(direction, mask)`` pairs of anchoring rows
        (``_predictor_compiler._Build.stops``) for weighting the blank-row average via
        ``missing.shares``.
        """
        import pandas as pd

        universe = self._working_universe()
        names_levels = universe is None and self._grouping is None
        x = self._canonical_level_labels(x)
        # Arrow strings that name the levels themselves are coded where they lie.
        if not (names_levels and isinstance(x, pd.arrays.ArrowStringArray)):
            x = _resolve_categorical_labels(x, self._grouping, at_fit=True)

        if universe is None:
            # Single-pass O(n) factorize — avoids O(n log n) sort + O(n * levels) loop.
            # Separate ``(missing)`` before sorting because the other levels may be numeric.
            named = np.asarray(x != LEVEL, dtype=bool) if takes_blanks(self) else None
            try:
                codes, uniques = pd.factorize(x if named is None else x[named], sort=True)
            except TypeError as error:
                if not _unorderable(x):
                    raise
                raise ValueError(
                    f"The column's levels cannot be put in order ({error}), so superglm "
                    "cannot choose a reference level. Pass levels=[...] to cat() or "
                    "Categorical() to give their order."
                ) from error

            # pd.factorize encodes NaN/None as -1 in codes. Reject them here
            # so they don't silently corrupt the design matrix.
            if (codes == -1).any():
                raise ValueError("Categorical column contains missing values (NaN or None).")

            self._levels = self._with_blank_last(uniques.tolist())
            if named is not None:
                codes = placed(codes, named, len(self._levels) - 1)
        else:
            codes = _codes_against(x, universe)
            if (codes == -1).any():
                # A -1 under a bound universe is either a broken column or data
                # the declaration does not admit; those are different bugs and
                # get different messages.
                outside = np.asarray(x)[codes == -1]
                _validate_missing_only(outside)
                raise ValueError(
                    f"Training data contains levels outside the declared level "
                    f"universe: {sorted(set(outside.tolist()), key=str)}. Declared: "
                    f"{sorted(universe, key=str)}. Widen levels= or fix the column."
                )
            self._levels = list(universe)

        if len(self._levels) < 2:
            raise ValueError(f"Categorical needs >= 2 levels, got {len(self._levels)}")
        self._require_unseen_group()

        # Effective observation: rows when unweighted, total weight otherwise.
        # A level carrying only zero-weight rows contributes nothing to the fit
        # and is treated exactly like a level with no rows at all.
        if sample_weight is not None:
            # O(n) bincount instead of O(n * levels) dict comprehension
            from superglm._group_matrix._group_matrix_core import _bincount_levels

            effective = _bincount_levels(codes, sample_weight, len(self._levels))
        else:
            effective = np.bincount(codes, minlength=len(self._levels)).astype(np.float64)
        # Without a fitted level of its own, ``(missing)`` has no column and reads the average.
        averaged = takes_blanks(self) and self._levels[-1] == LEVEL
        if averaged and self.missing == "level":
            averaged = not (effective[-1] if self._blank is None else self._blank.fitted)
        emitted = self._place_levels(
            effective,
            averaged,
            sample_weight,
            stacklevel=stacklevel + 1,
            feature_name=feature_name,
        )
        n_levels = len(self._non_base)
        remap = np.full(len(self._levels), -1, dtype=np.intp)
        remap[emitted] = np.arange(n_levels, dtype=np.intp)
        from superglm._row_arrays import row_take

        cat_codes = row_take(remap, codes)

        info = GroupInfo(columns=None, n_cols=n_levels, cat_codes=cat_codes)
        if averaged:
            held = np.zeros(len(self._levels), dtype=bool)
            for way, rows in stops:
                gone = np.bincount(codes[rows], minlength=len(held)) == 0
                bounded = self._bounded_levels(set(itertools.compress(self._levels, gone)), way)
                held |= gone & [level in bounded for level in self._levels]
            row = shares(effective, codes, [rows for _, rows in stops], held)[emitted]
            self._blank = replace(self._blank or Blank(False, None, 0), row=row)
            blank = codes == len(self._levels) - 1
            info.row_support = coded_support(cat_codes, blank, row) if blank.any() else None
        if self._constraint_rules:
            info.constraints = self._build_monotone_constraints_raw()
            info.monotone_engine = "qp"
        return info, codes

    def _place_levels(
        self,
        effective: NDArray[np.float64],
        averaged: bool,
        sample_weight: NDArray | None,
        *,
        stacklevel: int = 2,
        feature_name: str | None = None,
    ) -> list[int]:
        """Resolve base, pinned and non-base levels, returning emitted indices into ``_levels``.

        Mutates ``effective`` in place: when ``averaged`` is true, the trailing ``"(missing)"``
        level is zeroed so it gets no column and reads the average row instead.
        """
        if averaged:
            effective[-1] = 0.0
        observed = effective > 0.0

        self._base_level = self._resolve_base(
            effective, observed, sample_weight, stacklevel=stacklevel + 1, feature_name=feature_name
        )
        self._pinned_levels = [
            lev
            for i, lev in enumerate(self._levels[: len(self._levels) - averaged])
            if not observed[i] and lev != self._base_level
        ]
        if self._pinned_levels:
            warn_feature(
                f"Categorical levels with no effective training rows in this fit are "
                f"pinned to base (zero contribution): "
                f"{sorted(self._pinned_levels, key=str)}. They remain known levels "
                f"and predict as the base level.",
                feature_name,
                stacklevel=stacklevel,
            )

        # Remap codes: drop the base level and every pinned level, giving 0-based codes
        # for the levels with a design column.  Base-level rows are absorbed into the
        # intercept and encoded -1, the sink bin the categorical kernel reads as zero.
        emitted = [
            i for i, lev in enumerate(self._levels) if lev != self._base_level and observed[i]
        ]
        self._non_base = [self._levels[i] for i in emitted]
        if not self._non_base:
            raise ValueError(
                f"Categorical has no estimable non-base level in this fit: every "
                f"level except the base {self._base_level!r} has no effective "
                f"training rows (universe {sorted(self._levels, key=str)}). The "
                f"term cannot be identified from this data; widen the training "
                f"slice or drop the term."
            )
        return emitted

    def _require_unseen_group(self) -> None:
        """Refuse an ``unseen`` group this fit cannot route new levels to."""
        if self.unseen in _UNSEEN_POLICIES:
            return
        if self._grouping is None:
            raise ValueError(
                f"unseen={self.unseen!r} names a group, but this Categorical has no "
                f"grouping=. Group its levels with grouping=, or use unseen='error' or "
                f"unseen='base'."
            )
        if self.unseen not in self._grouping.grouped_levels:
            raise ValueError(
                f"unseen={self.unseen!r} is not a group of this Categorical's grouping, "
                f"whose groups are {list(self._grouping.grouped_levels)}. Name one of them, "
                f"or use unseen='error' or unseen='base'."
            )
        if self.unseen not in self._levels:
            raise ValueError(
                f"unseen={self.unseen!r} names a group with no level in this fit's universe "
                f"{self._levels}, so new levels would have no effect to take. Declare its "
                f"levels with levels=, or route new levels to another group."
            )

    def _resolve_base(
        self,
        effective: NDArray[np.floating],
        observed: NDArray[np.bool_],
        sample_weight: NDArray[np.floating] | None,
        stacklevel: int = 3,
        *,
        feature_name: str | None = None,
    ) -> Any:
        """Pick the reference level, falling back when the request is empty.

        A binding's pin and the level a prior build resolved name a level, even
        one named "first" or "most_exposed"; only ``base=`` names a policy, and
        not when a rebuild marked it as a level (``_base_is_level``).
        """
        self._base_fallback = None
        policy = None
        if self._pinned_base is not None:
            requested = self._pinned_base
        elif self._base_level != "" and self._base_level in self._levels:  # 0 is a level, too.
            # Reuse from a prior build on this spec: refitting one spec object
            # must not silently move the coefficient identity.
            requested = self._base_level
        else:
            requested = self.base
            if not self._base_is_level and requested in _BASE_POLICIES:
                policy = requested

        if policy == "most_exposed":
            base_level = self._most_exposed(effective, observed, sample_weight)
        elif policy == "first":
            # Universe order, so a declared universe means first-DECLARED; the
            # inferred universe is sorted, so it still means alphabetical there.
            base_level = self._levels[0]
        elif requested in self._levels:
            base_level = requested
        else:
            raise ValueError(f"Base '{requested}' not found in levels: {self._levels}")

        if not observed[self._levels.index(base_level)]:
            fallback = self._most_exposed(effective, observed, sample_weight)
            if fallback != base_level:
                warn_feature(
                    f"Categorical base level '{base_level}' has no effective training "
                    f"rows in this fit; falling back to '{fallback}'. Coefficient "
                    f"identity changes; predictions do not.",
                    feature_name,
                    stacklevel=stacklevel,
                )
                self._base_fallback = (base_level, fallback)
                base_level = fallback
        return base_level

    def _most_exposed(
        self,
        effective: NDArray[np.floating],
        observed: NDArray[np.bool_],
        sample_weight: NDArray[np.floating] | None,
    ) -> Any:
        """Most-exposed observed level, demoting to first-observed unweighted."""
        if sample_weight is not None:
            # Never choose trailing ``(missing)`` as the automatic base level.
            stop = -1 if takes_blanks(self) and self._levels[-1] == LEVEL else None
            return self._levels[int(np.argmax(effective[:stop]))]
        return next(
            (lev for i, lev in enumerate(self._levels) if observed[i]),
            self._levels[0],
        )

    def _canonical_level_labels(self, x: NDArray) -> NDArray:
        """Map ``x`` into the spellings of freed ordered levels, with blanks as ``"(missing)"``."""
        x = labelled(self, x)
        if self._ordered_level_labels is None:
            return x
        from superglm.features.ordered_categorical import _declared_matcher

        match = _declared_matcher(list(self._ordered_level_labels))
        return np.array([match(value) for value in np.asarray(x).ravel()], dtype=object)

    def _resolve_predict_labels(self, x: NDArray) -> NDArray:
        """Resolve predict-time labels under the term's unseen policy."""
        x = self._canonical_level_labels(x)
        if self.unseen not in _UNSEEN_POLICIES:
            return _route_unseen_to_group(x, self._grouping, self._levels, self.unseen)
        if self.unseen == "base" and self._grouping is not None:
            # A raw label the grouping does not know is unseen too.
            return _route_unseen_to_group(x, self._grouping, self._levels, None)
        x = _resolve_categorical_labels(
            x,
            self._grouping,
            known_levels=set(self._levels) if self.unseen == "error" else None,
        )
        if self.unseen != "error":
            # The policy governs unknown LEVELS only. A NaN is still a broken
            # column and still says so.
            _validate_missing_only(x)
        return x

    def _predicted_levels(self, x: NDArray) -> set:
        """The fitted levels the rows of raw ``x`` are scored at.

        Resolved as ``score`` resolves them (grouping, then the unseen
        policy), so a collapsed level is met by its members' raw values.
        ``score`` has already refused or reported unseen labels, so nothing is
        said again here.
        """
        codes = self._scored_codes(x)
        return {self._levels[code] for code in np.unique(codes[codes >= 0])}

    def _scored_codes(self, x: NDArray) -> NDArray:
        """The fitted level each row of raw ``x`` is priced at, as its universe index.

        A label ``unseen="base"`` admits, and a declared level the fit held no rows of
        (``_pinned_levels``), is priced at the base level, so it is coded there;
        ``score`` has already reported an unseen label, so nothing is said again here.
        """
        # A context-local switch, not a warning filter: predict can run on threads.
        with unseen_routing_quiet():
            codes = self._predict_codes(self._resolve_predict_labels(x))
        base = self._levels.index(self._base_level)
        if self.unseen == "base":
            codes = np.where(codes < 0, base, codes)
        if self._pinned_levels:
            pinned = [self._levels.index(level) for level in self._pinned_levels]
            codes = np.where(np.isin(codes, pinned), base, codes)
        return codes

    def _predict_codes(self, x: NDArray) -> NDArray:
        """Codes against the fitted universe; -1 for levels the policy admits."""
        codes = _codes_against(x, self._levels)
        if self.unseen == "error" and np.any(codes < 0):
            _refuse_unseen_categorical_levels(set(x[codes < 0].tolist()), set(self._levels))
        if self.unseen == "base" and self._grouping is None:
            # A group policy, or base under a grouping, has already routed and
            # reported its rows by their raw labels.
            _warn_unseen_routed(x, codes)
        return codes

    def _non_base_indices(self) -> NDArray[np.intp]:
        """The emitted columns' universe indices, without repeated level scans."""
        position = {level: code for code, level in enumerate(self._levels)}
        return np.fromiter(
            (position[level] for level in self._non_base),
            dtype=np.intp,
            count=len(self._non_base),
        )

    def transform(self, x: NDArray) -> NDArray:
        """One-hot encode using levels learned during build()."""
        x = self._resolve_predict_labels(x)
        codes = self._predict_codes(x)
        # Base, pinned and unseen levels have no column. The trailing slot
        # maps the unseen code -1 to the same sink without wrapping onto a level.
        slot = np.full(len(self._levels) + 1, -1, dtype=np.intp)
        slot[self._non_base_indices()] = np.arange(len(self._non_base))
        columns = slot[codes]
        hit = np.flatnonzero(columns >= 0)
        out = np.zeros((len(codes), len(self._non_base)), dtype=np.float64)
        out[hit, columns[hit]] = 1.0
        if reads_average(self):
            out[codes == len(self._levels) - 1] = cast(Blank, self._blank).row
        return out

    def score(self, x: NDArray, beta: NDArray[np.floating]) -> NDArray[np.floating]:
        """Score the fitted categorical contribution directly on new data."""
        x = self._resolve_predict_labels(x)
        codes = self._predict_codes(x)

        # One slot past the universe holds zero, and every negative code is sent
        # there: a bare `level_effects[codes]` would wrap -1 onto the LAST
        # level's effect, which is a wrong prediction rather than a base one.
        level_effects = np.zeros(len(self._levels) + 1, dtype=np.float64)
        level_effects[self._non_base_indices()] = np.asarray(beta)[np.arange(len(self._non_base))]
        if reads_average(self):
            level_effects[len(self._levels) - 1] = cast(Blank, self._blank).row @ np.asarray(beta)
        return level_effects[np.where(codes >= 0, codes, len(self._levels))]

    def reconstruct(self, beta: NDArray[np.floating]) -> dict[str, Any]:
        """Coefficients -> relativity table."""
        relativities = {self._base_level: 1.0}
        log_rels = {self._base_level: 0.0}
        for i, lev in enumerate(self._non_base):
            log_rels[lev] = float(beta[i])
            relativities[lev] = float(np.exp(beta[i]))
        # A pinned level has no coefficient because it had no data, not because
        # it is unknown: it reports at base, like the base itself.
        for lev in self._pinned_levels:
            log_rels[lev] = 0.0
            relativities[lev] = 1.0
        if reads_average(self):
            log_rels[LEVEL] = float(cast(Blank, self._blank).row @ np.asarray(beta))
            relativities[LEVEL] = float(np.exp(log_rels[LEVEL]))
        return {
            "base_level": self._base_level,
            "levels": self._levels,
            "log_relativities": log_rels,
            "relativities": relativities,
            "pinned_levels": self._pinned_levels,
            "level_source": self._level_source,
            "base_fallback": self._base_fallback,
        }
