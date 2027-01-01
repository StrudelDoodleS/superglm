"""Blank-value handling (``missing=``), numeric column validation, and date-unit reading.

Entry points: ``Blank`` (stored blank-row state read by fitting, prediction,
tables and inference), ``set_option`` and ``refuse_option`` (policy validation),
``numbers_of``, ``mark_dates``, ``refuse_counts`` and ``check_numbers`` (numeric
validation and per-term date units), ``blank_rows``, ``labelled`` and ``rows_at``
(row detection and evaluation), ``naming_blanks`` and ``refuse_blanks`` (grouped
blank refusals), ``warn_no_level`` and ``warn_blanks`` (fit and prediction
warnings), ``cap_on_level`` and ``level_in_cap`` (relativity cap extension), and
``record_claims`` (observed and fitted response totals).

One rule governs every term and both model classes:
- A blank is ``NaN``, ``NaT``, ``None``, pandas ``NA``, Polars ``null``, or—for categorical
  and ordered terms—the label ``"(missing)"`` (including raw labels that a
  grouping maps into ``"(missing)"``).
- Evidence for a level is counted separately against each separating boundary
  (0, 1 for binary responses, or right-censored): for each boundary,
  positive-weight blank rows with a response off that boundary must meet the
  threshold (at least one row in ``SuperGLM`` and the first ``SuperLSS``
  parameter; ten in later parameters; under frequency weights, each row counts
  for its weight). Thus a binary fit requires blank rows
  with both 0 and 1.
- The term's average is taken over non-blank rows using the term's own geometry
  weights, excluding levels or values that separate unless held by a relativity
  cap or a curve (``shares``).
  A run of rows along a curve with no informative response that is too long for
  chance is excluded too (``claimless_stretches``), even when smoothing, a
  relativity cap, or a shape rule fixes the fitted curve there. If every row
  would be excluded, all stay.
- Who holds a level: with too little evidence, no term holds it and blank rows
  read the term's average; if another uncapped categorical or two-value numeric
  column without blanks marks the same rows, that term holds it; if several
  opted-in terms are blank on the same rows, one holds it (a single-level-or-blank
  indicator first, then the widest relativity cap room, then the largest blank
  sample weight, then declaration order); otherwise the term holds its own.

Not here: choosing which term holds a level (decided once per predictor before
building) and widening blocks built on non-blank rows live in
``_predictor_compiler``; categorical ``"(missing)"`` encoding lives in
``features.categorical``.

Method: missing-indicator encoding inside one term, ``[(1 - r) B(x) + r a, r]``
with ``a`` the term's average row. Informative-row criteria follow Santos Silva,
J.M.C. and Tenreyro, S. (2010), *On the existence of the maximum likelihood
estimates in Poisson regression*, Economics Letters 107, 310–312, and Correia,
S., Guimarães, P. and Zylkin, T. (2019), *Verifying the existence of maximum
likelihood estimates for generalized linear models*, arXiv:1903.01633,
Proposition 1 (which covers columns differing in one direction; sharing one
level when columns differ both ways is superglm's own rule).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from superglm._row_arrays import LAST_SECOND, as_numbers, holds_dates, label_values, typed_end
from superglm.types import LinearConstraintSet

if TYPE_CHECKING:
    import pandas as pd

LEVEL = "(missing)"
# ``GroupSlice.subgroup_type`` for a non-categorical term's blank-row level block.
BLOCK = "missing"
NUMBER_KINDS = ("numeric", "spline", "polynomial", "piecewise")
# Valid values of ``missing=`` on opted-in terms and on group terms (random effects, factor smooths).
POLICIES = ("error", "level", "average")
GROUP_POLICIES = ("error",)
# Minimum row count before an all-blank column warns of a possible failed join.
FILE_ROWS = 100
# Reason attached when a term with ``missing="level"`` cannot fit a level.
TOO_FEW = (
    "responses on blank rows are all 0, all 1, or all right-censored "
    "(or fewer than ten off a boundary in a later SuperLSS parameter)"
)


def set_option(spec: Any, missing: Any) -> None:
    """Validate ``missing`` and store it on ``spec`` when opting in.

    Leaving the default ``"error"`` unset keeps ``spec``'s instance dict
    unchanged for ``SandwichCovariance`` attribute checks.
    """
    if missing not in POLICIES:
        raise ValueError(
            f"Invalid missing={missing!r}. Use 'error' to refuse blanks, 'level' to give blank "
            "rows a number of their own, or 'average' so they read the term's average."
        )
    if missing != "error":
        spec.missing = missing


def refuse_option(missing: Any) -> None:
    """Reject non-``"error"`` ``missing`` values on random effects and factor smooths."""
    if missing not in GROUP_POLICIES:
        raise ValueError(
            f"missing must be 'error', got {missing!r}. Random effects and factor smooths do "
            'not accept blanks: give a grouping column a label such as .fillna("unknown"), '
            "or fill blank numeric values before fitting."
        )


def takes_blanks(spec: Any) -> bool:
    """Return whether ``spec`` opted in to blank values."""
    return getattr(spec, "missing", "error") != "error"


def option_text(spec: Any, lead: str = "") -> str:
    """Return ``missing=...`` prefixed by ``lead`` for reprs, or empty for ``"error"``."""
    return f"{lead}missing={spec.missing!r}" if takes_blanks(spec) else ""


@dataclass(frozen=True, eq=False)
class Blank:
    """Blank-row state attached to a built term.

    Fields: ``fitted`` (whether this term owns a blank-row level column),
    ``held_by`` (other term holding the level, if any), ``n_rows`` (positive-weight
    blank training rows), ``row`` (average design row, or level shares on an
    averaged categorical term), ``claims`` (weighted observed and fitted response
    totals on blank rows when no level is held), ``apart`` (counts of blank rows
    outside the holder and non-blank rows inside it), ``parameter`` (``SuperLSS``
    parameter name after the first, else ``None``), ``ends`` (min/max training
    values for a linear numeric term), ``claimless`` (inclusive ``(low, high)``
    stretches of a curve's axis excluded from ``row``), and ``left_out`` (count of
    positive-weight non-blank training rows on those stretches).
    """

    fitted: bool
    held_by: Hashable | None
    n_rows: int
    row: NDArray[np.float64] = field(default_factory=partial(np.empty, 0))
    claims: tuple[float, float] | None = None
    apart: tuple[int, int] = (0, 0)
    parameter: str | None = None
    ends: tuple[float, float] | None = None
    claimless: tuple[tuple[float, float], ...] = ()
    left_out: int = 0


#: Neighbouring cover read on each side of an uninformative run, as a multiple of the run's.
#: In 1,189 ordinary simulated books, 1, 2, 4 and 10 moved a blank row by >3% in 1.3%, 1.5%, 2.4%
#: and 3.4%. In 770 books with a claimless stretch, 19%, 16%, 16% and 15% stayed >10% off.
BESIDE = 2.0
#: Familywise chance threshold below which a run is excluded from the blank-row average.
#: In the same books, 0.05, 0.01 and 0.001 moved 3.6%, 1.5% and 1.0% of ordinary books by >3%,
#: and left 14%, 16% and 21% of claimless-stretch books >10% off.
CHANCE = 0.01


def has_level(spec: Any) -> bool:
    """Return whether a built term has a fitted blank-row level as its last column."""
    blank = getattr(spec, "_blank", None)
    return blank is not None and blank.fitted


def reads_average(spec: Any) -> bool:
    """Return whether blank rows have no level in ``spec`` and read its stored average row.

    On a categorical term, ``"(missing)"`` is then the last level and carries no column.
    """
    blank = getattr(spec, "_blank", None)
    return blank is not None and not blank.fitted and blank.row.size > 0


def shares(
    counts: NDArray, codes: NDArray, informative: Iterable[NDArray[np.bool_]], held: Any = False
) -> NDArray[np.float64]:
    """Return each discrete value's share of the term's average from ``counts``.

    Values absent from any mask in ``informative`` separate and receive weight zero
    unless ``held`` marks them as anchored by a relativity cap or curve; if none
    remain, all ``counts`` are kept.
    """
    runs_off = [np.bincount(codes[rows], minlength=len(counts)) == 0 for rows in informative]
    share = np.where(np.any(runs_off, axis=0) & np.logical_not(held), 0.0, counts)
    share = share if share.any() else counts
    return share / share.sum()


def where_read(spec: Any, axis: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``axis`` mapped to where built curve ``spec`` evaluates it.

    Wraps values into one turn for a closed curve and clips out-of-range values
    to ``[_lo, _hi]`` when ``extrapolation="clip"``.
    """
    from superglm.features._spline_runtime import circle, period_of, turned

    curve = getattr(spec, "_spline", None) or spec
    if period_of(spec) is not None:
        return turned(axis, *circle(curve))
    clipped = getattr(curve, "extrapolation", None) == "clip"
    return np.clip(axis, curve._lo, curve._hi) if clipped else axis


def claimless_stretches(
    x: NDArray, cover: NDArray, informative: Iterable[NDArray], period: float | None = None
) -> tuple[tuple[float, float], ...]:
    """Return inclusive ``(low, high)`` stretches of ``x`` with no informative rows beyond chance.

    Under equal Poisson rates on a run of cover ``run`` and its neighbouring side of cover
    ``near`` (up to ``BESIDE * run``), all ``seen`` informative responses fall outside the run
    with conditional probability ``(near / (near + run)) ** seen``. Each run takes the larger
    side's probability (allowing the rate to change across the run) multiplied by the number of
    runs per turn, and is excluded when that falls below ``CHANCE``.

    ``cover`` gives per-row exposure cover (sample weight times exposure, or pair count for
    multinomial predictors), and ``informative`` yields one non-negative informative-response
    count array per boundary. For a closed curve with ``period``, runs may cross the join.
    ``NaN`` values in ``x`` lie off the curve (such as ordered special levels), and ``()`` is
    returned if excluding the stretches would leave no row.
    """
    from superglm.features._spline_build import value_counts

    on, turns, found = np.isfinite(x), 1, []
    if period is not None:  # Tile three turns so every run has neighbours on both sides.
        turns, x = 3, np.concatenate([x - period, x, x + period])
        on, cover = np.tile(on, 3), np.tile(cover, 3)
        informative = [np.tile(held, 3) for held in informative]
    values, mass = value_counts(x[on], cover[on])
    mass, last = np.append(0.0, np.cumsum(mass)), len(values)
    for held in informative:
        says = on & (held > 0.0)
        full, count = value_counts(x[says], held[says])
        full, rows = np.searchsorted(values, full), np.zeros(last + 1)
        rows[full + 1] = count
        rows = np.cumsum(rows)
        low, high = np.append(0, full + 1), np.append(full, last)
        some = mass[high] > mass[low]
        low, high = low[some], high[some]
        # Slightly below BESIDE * run so float summation rounding cannot decide an exact tie.
        run, chance = mass[high] - mass[low], np.zeros(len(low))
        reach = BESIDE * run * (1.0 - 1e-9)
        left = np.searchsorted(mass, mass[low] - reach, "right") - 1
        right = np.searchsorted(mass, mass[high] + reach)
        for start, end in (np.maximum(left, 0), low), (high, np.minimum(right, last)):
            near, seen = mass[end] - mass[start], rows[end] - rows[start]
            chance = np.maximum(chance, np.where(end > start, (near / (near + run)) ** seen, 0.0))
        long = chance * (len(low) / turns) < CHANCE
        found += zip(values[low[long]].tolist(), values[high[long] - 1].tolist(), strict=True)
    stays = off_stretches(values, found).any() or not on.all()
    return tuple(found) if stays else ()


def off_stretches(x: NDArray, stretches: Sequence[tuple[float, float]]) -> NDArray[np.bool_]:
    """Return a boolean mask of values in ``x`` outside every inclusive ``(low, high)`` stretch.

    ``NaN`` entries are treated as outside all stretches.
    """
    if not stretches:
        return np.ones(len(x), dtype=bool)
    low, high = np.array(sorted(stretches)).T
    at = np.searchsorted(low, x, "right") - 1
    return (at < 0) | ~(x <= np.maximum.accumulate(high)[at])


def average_text(spec: Any) -> str:
    """Return ``"the term's average"``, noting any rows excluded on boundary-only stretches."""
    if not (out := spec._blank.left_out):
        return "the term's average"
    return (
        f"the term's average (without {counted_rows(out)} on stretches where "
        "responses are all 0, all 1, never 0, or all right-censored)"
    )


def centred_on(spec: Any, n_levels: int) -> NDArray[np.bool_] | None:
    """Return the level mask for mean-centred categorical reports, or ``None`` for all levels.

    Excludes the trailing ``"(missing)"`` level when it reads the average of the others.
    """
    return np.arange(n_levels) < n_levels - 1 if reads_average(spec) else None


def _without_level(spec: Any) -> bool:
    """Return whether ``spec`` asked for a level that neither it nor another term holds."""
    blank = getattr(spec, "_blank", None)
    asked = blank is not None and spec.missing == "level"
    return asked and not blank.fitted and blank.held_by is None


def curve_alone(spec: Any) -> Any:
    """Return a shallow copy of ``spec`` with its blank-row state stripped."""
    if getattr(spec, "_blank", None) is None:
        return spec
    curve = copy.copy(spec)
    curve._blank = None
    return curve


def own_columns(spec: Any, beta: NDArray) -> NDArray:
    """Return ``beta`` without the trailing blank-row level coefficient, if present."""
    return beta[:-1] if has_level(spec) else beta


def without_level(groups: Iterable[Any]) -> list:
    """Return ``groups`` excluding any blank-row level ``GroupSlice``."""
    return [group for group in groups if group.subgroup_type != BLOCK]


def own_blocks(groups: Iterable[Any], design: Any) -> dict[Any, Any]:
    """Map each single-block term name to its group matrix, excluding blank-row level blocks."""
    blocks = zip(groups, design.group_matrices, strict=True)
    return {g.feature_name: matrix for g, matrix in blocks if g.subgroup_type != BLOCK}


def numbers_of(spec: Any, x: Any) -> NDArray[np.float64]:
    """Return ``x`` as 1-D float64 with blanks as ``NaN``, on ``spec``'s fitted date axis.

    Reads dates in the unit recorded on ``spec`` by ``mark_dates``, or as raw column counts
    when ``spec`` has no recorded unit (see ``_said_of_dates``). Closed terms refuse dates.
    """
    if getattr(spec, "period", None) is not None:
        from superglm.features._spline_runtime import closed_numbers

        return closed_numbers(np.asarray(x)).ravel()
    return as_numbers(x, getattr(spec, "_dates_in", None)).ravel()


def numbers_at_fit(spec: Any, x: Any) -> NDArray[np.float64]:
    """Return ``x`` as 1-D float64 on the date axis a fit of declared ``spec`` will use (seconds unless already marked)."""
    return as_numbers(x, getattr(spec, "_dates_in", "s")).ravel()


def number_readers(designs: Designs) -> list[tuple[Any, Any]]:
    """Return ``(column, spec)`` pairs for columns read as numbers by built-in terms; user subclasses read their own columns."""
    from superglm.features.factor_smooth import FactorSmooth

    read = []
    for terms, crossed, *_ in designs:
        read += [(name, spec) for name, spec in terms.items() if reads_numbers(spec)]
        read += [
            (spec.variable, spec)
            for spec in crossed
            if type(spec) is FactorSmooth
            and getattr(terms.get(spec.variable), "_term_kind", None) != "ordered"
        ]
    return read


def reads_numbers(spec: Any) -> bool:
    """Return whether ``spec`` is a built-in numeric-axis term."""
    own = type(spec).__module__.partition(".")[0] == "superglm"
    return own and getattr(spec, "_term_kind", None) in NUMBER_KINDS


def _other_columns(designs: Designs) -> list[Any]:
    """Return column names read as labels, as grouping columns, or by user-defined term classes."""
    groups = [getattr(spec, "group", None) for _, crossed, *_ in designs for spec in crossed]
    named = [name for name, spec in _terms(designs) if not reads_numbers(spec)]
    return named + [group for group in groups if group is not None]


def unrecorded_dates(frame: Any, designs: Designs) -> list[tuple[Any, Any, str]]:
    """Return ``(column, spec, unit)`` for date columns read by numeric terms with no recorded unit.

    Matches terms loaded from models saved by 0.45.0 or earlier without a training frame, or
    terms fitted on plain numbers; ``unit`` is the column's own NumPy datetime/timedelta unit.
    """
    found, columns = [], frame.columns
    for name, spec in number_readers(designs):
        if name in columns and not hasattr(spec, "_dates_in"):
            held = frame.column_array(name).dtype
            if held.kind in "mM":
                found.append((name, spec, np.datetime_data(held)[0]))
    return found


def mark_dates(frame: Any, designs: Designs) -> None:
    """Record ``_dates_in`` on numeric terms whose column holds dates, defaulting to ``"s"``.

    Preserves any unit already recorded on a term, refuses out-of-range numeric knots or ends
    for date columns read in seconds, and clears ``_dates_in`` when the column holds numbers.
    """
    for name, spec in number_readers(designs):
        if holds_dates(frame.column_array(name)):
            spec._dates_in = getattr(spec, "_dates_in", "s")
            refuse_counts(spec, name, _typed_places(spec))
        else:
            spec.__dict__.pop("_dates_in", None)


def _typed_places(spec: Any) -> list[float]:
    """Return explicit knots and range boundaries declared on ``spec``, converted to float."""
    typed = [getattr(spec, "lower", None), getattr(spec, "upper", None)]
    for name in ("_explicit_boundary", "boundary", "_explicit_knots"):
        given = getattr(spec, name, None)
        typed.extend(() if given is None else given)
    return [typed_end(end) for end in typed if end is not None]


def refuse_counts(
    spec: Any, column: Any, numbers: Any, instead: str = "pass dates or seconds since 1970-01-01"
) -> None:
    """Raise ``ValueError`` if a seconds-axis date term receives plain numbers past the year 9999.

    Guards against millisecond, microsecond, or nanosecond timestamp counts passed as plain
    numbers (the convention of 0.45.0 and earlier) being silently misread as seconds.
    """
    if getattr(spec, "_dates_in", None) != "s":
        return
    furthest = np.nanmax(np.abs(numbers), initial=0.0)
    if furthest > LAST_SECOND:
        raise ValueError(
            f"X column {column!r} holds dates, which are read in seconds since 1970-01-01; "
            f"{furthest:.7g} lies past the year 9999 (as from millisecond, microsecond, or "
            f"nanosecond timestamps); {instead}."
        )


def check_numbers(frame: Any, designs: Designs) -> None:
    """Validate every built-in numeric column and refuse unsupported Polars label dtypes.

    Raises ``ValueError`` naming the column for non-numeric text, non-finite values,
    unhandled blanks, or out-of-range numeric counts on date terms, before any spline or
    curve can clamp an infinite value to its boundary.
    """
    if frame.backend == "polars":
        for name in _other_columns(designs):
            frame.refuse_unsupported(name)
    for name, spec in number_readers(designs):
        checked = name, takes_blanks(spec)
        if checked in frame._finite_columns:
            continue
        values, dated = frame.column_array(name), hasattr(spec, "_dates_in")
        if dated or values.dtype.kind not in "biuf" or not np.isfinite(values).all():
            # Lazy import so scoring numeric-dtype finite rows does not import ``superglm.model``.
            from superglm.model.input_validation import validate_x_columns

            validate_x_columns(frame, [name], terms={name: spec}, numbers=True)
        frame._finite_columns.add(checked)


def rows_at(
    spec: Any, x: NDArray, evaluate: Callable, start: int = 0, stop: int | None = None
) -> NDArray:
    """Evaluate ``evaluate(spec, x)``, filling blank rows from ``blank.row[start:stop]``."""
    blank = getattr(spec, "_blank", None)
    if blank is None:
        return evaluate(spec, x)
    x = numbers_of(spec, x)
    gap = np.isnan(x)
    if not gap.any():
        return evaluate(spec, x)
    row = blank.row[start:stop]
    out = np.empty((len(x), len(row)))
    out[gap] = row
    out[~gap] = evaluate(spec, x[~gap])
    return out


def valued(spec: Any, x: NDArray) -> NDArray[np.bool_] | slice:
    """Return a selector for non-blank rows of ``x``, or ``slice(None)`` when not opted in."""
    return ~np.isnan(x) if takes_blanks(spec) else slice(None)


def require_value(name: Hashable, weight: NDArray) -> None:
    """Raise ``ValueError`` if no non-blank row of column ``name`` has positive weight."""
    if not np.any(weight > 0):
        raise ValueError(f"X column {name!r} has no row with a value: did a join fail?")


def require_pair(names: tuple, there: bool) -> None:
    """Raise ``ValueError`` if interaction ``names`` has no row with non-blank values in both."""
    if not there:
        raise ValueError(
            f"Interaction {names}: no row has a value in both columns; drop the interaction."
        )


def with_level(spec: Any, x: NDArray, columns: NDArray) -> NDArray:
    """Append the blank-row indicator column to ``columns`` when ``spec`` has a fitted level."""
    if not has_level(spec):
        return columns
    return np.column_stack([columns, np.isnan(as_numbers(x).ravel())])


# ── Categorical labels ──────────────────────────────────────────────────


def blanks_last(
    gap: NDArray, codes: NDArray, names: Iterable[Any]
) -> tuple[NDArray[np.intp], list[Any]]:
    """Append ``"(missing)"`` as the final group for rows where ``gap`` is true.

    ``codes`` gives each non-blank row's index into ``names``, in row order.
    """
    named = [*names]
    every = np.full(len(gap), len(named), dtype=np.intp)
    every[~gap] = codes
    return every, [*named, LEVEL] if gap.any() else named


def grouped(labels: NDArray | pd.Series) -> tuple[NDArray[np.intp], list[Any]]:
    """Factorise ``labels`` in sorted order with blank rows placed last as ``"(missing)"``."""
    import pandas as pd

    codes, names = pd.factorize(labels, sort=True)
    return blanks_last(codes < 0, codes[codes >= 0], names)


def labelled(spec: Any, x: Any) -> Any:
    """Return ``x`` as categorical labels for ``spec`` (blanks as ``"(missing)"`` when opted in).

    Under ``spec._grouping``, a date or duration column is formatted as text from the values as
    given (nanoseconds included) to match ``collapse_levels()``. Without a grouping, nanosecond
    dates and durations become microseconds via ``label_values``. When ``spec`` opts in to blanks
    under a grouping, whole-number arrays match the grouping's integer or ``.0`` spelling.
    """
    import pandas as pd

    grouping = getattr(spec, "_grouping", None)
    if grouping is None:
        x = label_values(x, getattr(spec, "_levels", ()))
    elif getattr(x, "dtype", np.dtype(object)).kind in "mM":
        x = pd.Series(np.ravel(x)).astype(str).where(~pd.isna(np.ravel(x)), None).to_numpy()
    if not takes_blanks(spec):
        return x
    if isinstance(x, pd.arrays.ArrowStringArray):
        return x.fillna(LEVEL) if x.isna().any() else x
    x = np.asarray(x).ravel()
    gap = np.asarray(pd.isna(x))
    if grouping is not None and x.dtype.kind in "iuf":
        whole = np.where(gap, 0, x)
        if np.all(whole == np.floor(whole)):
            point = any(str(level).endswith(".0") for level in grouping.all_original_levels)
            x = whole.astype(np.float64 if point else np.int64)
    return np.where(gap, LEVEL, x.astype(object)) if gap.any() else x


def level_of_a_blank(spec: Any) -> Any:
    """Return the categorical level or group that receives blank values for ``spec``."""
    grouping = getattr(spec, "_grouping", None)
    return LEVEL if grouping is None else grouping.original_to_group.get(LEVEL, LEVEL)


def covering_blanks(grouping: Any) -> Any:
    """Return ``grouping`` with a ``"(missing)"`` group added unless blanks are already mapped."""
    if LEVEL in grouping.original_to_group:
        return grouping
    groups = grouping.group_to_originals
    groups = {**groups, LEVEL: [*groups.get(LEVEL, ()), LEVEL]}
    return replace(
        grouping,
        original_to_group={**grouping.original_to_group, LEVEL: LEVEL},
        group_to_originals=groups,
        all_original_levels=[*grouping.all_original_levels, LEVEL],
        grouped_levels=list(dict.fromkeys([*grouping.grouped_levels, LEVEL])),
    )


# ── Built block rows ────────────────────────────────────────────────────


def placed(index: NDArray, kept: NDArray[np.bool_], at: int) -> NDArray:
    """Scatter ``index`` onto ``kept`` rows and fill all other rows with ``at``."""
    place = np.full(len(kept), at, dtype=np.intp)
    place[kept] = index
    return place


def coded_support(codes: NDArray, blank: NDArray[np.bool_], row: NDArray) -> tuple:
    """Build distinct-row support ``(B_unique, bin_idx)`` placing ``row`` on ``blank`` rows.

    Non-blank rows use one-hot columns for ``codes >= 0`` and an all-zero row for ``-1``.
    """
    n = len(row)
    rows = np.vstack([np.eye(n), np.zeros(n), row])
    return rows, np.where(blank, n + 1, np.where(codes < 0, n, codes))


def averaged_codes(matrix: Any, spec: Any) -> NDArray | None:
    """Return per-row level codes for an averaged categorical block, or ``None``.

    Non-base levels map to ``0..k-1``, the base level to ``k``, and blank rows to ``-1``.
    """
    if not reads_average(spec) or spec._term_kind != "categorical":
        return None
    return np.where(matrix.bin_idx > len(spec._blank.row), -1, matrix.bin_idx)


def level_codes(matrix: Any) -> NDArray:
    """Return each row's level index in a factor block, with ``n_cols`` where interactions read 0.

    Base-level rows and averaged blank rows both map to ``n_cols``.
    """
    codes = getattr(matrix, "codes", None)
    return np.minimum(matrix.bin_idx, matrix.shape[1]) if codes is None else codes


def off_every_level(spec: Any, labels: NDArray) -> NDArray[np.bool_]:
    """Return a boolean mask of ``labels`` rows that read the average on an averaged factor."""
    return (labels == LEVEL) if reads_average(spec) else np.zeros(len(labels), dtype=bool)


def main_rows(*parents: tuple[Any, Sequence[Hashable], NDArray]) -> NDArray[np.float64]:
    """Return design rows for the intercept and each factor's non-base columns side by side.

    Each parent is ``(spec, levels, indices)`` indexing into ``levels`` per row. Non-base
    levels take their indicator, base levels take zeros, and an averaged ``"(missing)"``
    entry (the last element of ``levels``) takes ``spec._blank.row``.
    """
    blocks = [np.ones((len(parents[0][2]), 1))]
    for spec, levels, at in parents:
        rows = np.array([[own == level for own in spec._non_base] for level in levels], float)
        if reads_average(spec):
            rows[-1] = spec._blank.row
        blocks.append(rows[at])
    return np.hstack(blocks)


def averaged_cells(first: Any, second: Any, shape: tuple[int, int]) -> NDArray[np.bool_]:
    """Return a boolean ``shape`` mask of crossed-table cells belonging to an averaged parent's trailing blank entry."""
    cells = np.zeros(shape, dtype=bool)
    cells[-1] |= reads_average(first)
    cells[:, -1] |= reads_average(second)
    return cells


# ── Interaction pairs ───────────────────────────────────────────────────


def unpaired(*columns: Any) -> NDArray[np.bool_]:
    """Return a boolean mask of rows where any float column in ``columns`` is ``NaN``."""
    numbers = [x for x in map(np.asarray, columns) if x.dtype.kind == "f"]
    return np.any([np.isnan(x) for x in numbers] or np.zeros((1, len(columns[0]))), axis=0)


def paired(ispec: Any, *columns: Any) -> NDArray[np.bool_] | slice:
    """Return a selector for rows where both interaction parents have values."""
    return ~unpaired(*columns) if getattr(ispec, "_reads_blanks", False) else slice(None)


def check_values(name: Hashable, x: Any) -> None:
    """Raise ``ValueError`` if an opted-in numeric column contains non-numeric or infinite values."""
    try:
        infinite = np.count_nonzero(np.isinf(as_numbers(x)))
    except (TypeError, ValueError) as error:
        raise ValueError(f"X column {name!r} must contain only numbers: {error}") from error
    if infinite:
        raise ValueError(
            f"X column {name!r} must contain only finite values; {infinite} of {len(x)} rows are "
            "infinite"
        )


def blank_rows(spec: Any, x: Any) -> NDArray[np.bool_]:
    """Return a boolean mask of rows in ``x`` that ``spec`` treats as blank."""
    if spec._term_kind in NUMBER_KINDS:
        return np.isnan(as_numbers(x))
    import pandas as pd

    ordered = spec._term_kind == "ordered"
    codes, distinct = pd.factorize(x)
    labels = (spec._canonical if ordered else spec._canonical_level_labels)(distinct)
    to_group = {} if spec._grouping is None else spec._grouping.original_to_group
    marks = [to_group.get(str(label), label) == LEVEL for label in labels]
    # Factorised blanks have code -1, which indexes the trailing entry.
    return np.array([*marks, level_of_a_blank(spec) == LEVEL])[codes]


# ── Relativity caps ─────────────────────────────────────────────────────


def cap_of(spec: Any) -> Any:
    """Return the relativity cap rule attached to ``spec``, or ``None``."""
    from superglm.features.constraint import rules_of

    return next((rule for rule in rules_of(spec) if rule.kind == "cap"), None)


def cap_on_level(spec: Any) -> Any:
    """Return the relativity cap that applies to ``spec``'s blank-row level, or ``None``.

    Categorical caps always apply; on other terms, caps against a reference curve
    or reaching interactions leave the blank-row level unconstrained.
    """
    cap = cap_of(spec)
    if cap is None or spec._term_kind == "categorical":
        return cap
    return None if cap.interactions or cap.against is not None else cap


def level_in_cap(
    spec: Any, name: Hashable, rows: LinearConstraintSet, base: NDArray | None = None
) -> LinearConstraintSet:
    """Append linear constraints binding ``spec``'s blank-row level within its relativity cap.

    Works in raw coordinates: the printed blank-row level is its own coefficient minus
    the curve at its reference. For an ordered term that reference is its base level;
    otherwise ``base`` (a row spanning ``rows.A`` followed by ``rows.linked``, as for a
    ``Piecewise`` term with a placed break) is subtracted, or zero when ``base`` is
    ``None``. Categorical caps already include the blank-row level.
    """
    cap = cap_on_level(spec)
    if cap is None or spec._term_kind == "categorical" or not has_level(spec):
        return rows
    least, most = cap._log_bounds
    sign, bound = np.array([1.0, -1.0]), np.array([least, -most])
    sign, bound = sign[np.isfinite(bound)], bound[np.isfinite(bound)]
    whole = np.hstack([rows.A, *(part for _, part in rows.linked)])
    if spec._term_kind == "ordered":
        base = spec._raw_rows([spec._level_to_value[spec._base_level]])[0]
    elif base is None:
        base = np.zeros(whole.shape[1])
    level = np.concatenate([np.zeros(rows.n_constraints), sign])[:, None]
    ends = np.cumsum([rows.n_params, *(part.shape[1] for _, part in rows.linked)])[:-1]
    A, *parts = np.hsplit(np.vstack([whole, -np.outer(sign, base)]), ends)
    linked = [(other, part) for (other, _), part in zip(rows.linked, parts, strict=True)]
    bends = None if rows.bends is None else np.append(rows.bends, np.zeros(len(sign), dtype=bool))
    return replace(
        rows,
        A=A,
        b=np.append(rows.b, bound),
        linked=(*linked, (f"{name}[{LEVEL}]", level)),
        bends=bends,
    )


# ── Messages and warnings ───────────────────────────────────────────────


# Per predictor: ``(specs, interaction_specs)`` in SuperGLM, plus the parameter name in SuperLSS.
type Designs = Sequence[tuple[Any, ...]]


def _terms(designs: Designs) -> list[tuple[Any, Any]]:
    return [term for terms, *_ in designs for term in terms.items()]


@contextmanager
def naming_blanks(frame: Any, designs: Designs, columns: Iterable[Any] = ()) -> Iterator[None]:
    """Re-raise any ``ValueError`` inside as ``refuse_blanks`` when blanks are present.

    Columns are scanned only on failure so complete inputs incur no extra pass.
    """
    try:
        yield
    except ValueError:
        refuse_blanks(frame, designs, columns)
        raise


def _refusing(designs: Designs) -> list[tuple[Any, str, str]]:
    """Return ``(column, kind, term)`` for every column read without a ``missing=`` option.

    ``kind`` is ``"term"`` (may opt in), ``"labels"`` (random effect or factor-smooth
    group), or ``"number"`` (factor-smooth variable); ``term`` prefixes the parameter
    name in ``SuperLSS`` (for example ``"theta:age"``).
    """
    from superglm.features.factor_smooth import FactorSmooth
    from superglm.features.random_effect import RandomEffect

    read: list[tuple[Any, str, Any, list]] = []
    for terms, crossed, *at in designs:
        read += [
            (name, "labels" if isinstance(spec, RandomEffect) else "term", name, at)
            for name, spec in terms.items()
            if not takes_blanks(spec)
        ]
        smooths = [spec for spec in crossed if isinstance(spec, FactorSmooth)]
        read += [(smooth.variable, "number", smooth.name, at) for smooth in smooths]
        read += [(smooth.group, "labels", smooth.name, at) for smooth in smooths]
    return [(column, how, ":".join([*at, str(term)])) for column, how, term, at in read]


def blanks_pass(designs: Designs) -> set:
    """Return column names read exclusively by terms that opted in to blanks."""
    return set(dict(_terms(designs))) - {column for column, *_ in _refusing(designs)}


def _is_text(values: Any) -> bool:
    try:
        as_numbers(values)
    except (TypeError, ValueError):
        return True
    return False


def refuse_blanks(frame: Any, designs: Designs, columns: Iterable[Any] = ()) -> None:
    """Raise one ``ValueError`` naming every refused blank column and its count, if any.

    ``columns`` lists extra columns without built specs yet (such as shorthand
    feature lists). Columns blank on identical rows are grouped into one set.
    Non-numeric text columns read by numeric terms are left to type validation.
    """
    import pandas as pd

    terms, refusing = _terms(designs), _refusing(designs)
    asked = set(columns) - set(dict(terms)) | {column for column, *_ in refusing}
    numbers = {name for name, spec in terms if getattr(spec, "_term_kind", "") in NUMBER_KINDS}
    n = len(frame)
    sets: dict[bytes, tuple[int, list]] = {}
    for name in filter(asked.__contains__, frame.columns):
        values = frame.column_labels(name)
        gap = np.asarray(pd.isna(values))
        if gap.any() and not (name in numbers and _is_text(values[~gap])):
            sets.setdefault(gap.tobytes(), (int(gap.sum()), []))[1].append(name)
    if not sets:
        return
    named = [(name, count) for count, names in sets.values() for name in names]
    opted = {name for name, spec in terms if takes_blanks(spec)}
    (first, count), *_ = named
    held = pd.api.types.infer_dtype(frame.column_labels(first), skipna=True)
    counted = held in {"floating", "integer", "mixed-integer-float", "decimal"}
    number = first in numbers or first not in dict(terms) and counted
    clause = "must contain only finite values" if number else "contains missing values"
    are = "is" if count == 1 else "are"
    said = [f"X column {first!r} {clause}; {count} of {counted_rows(n)} {are} blank."]
    if len(named) > 1:
        listed = [
            f"{_listed(names)} ({counted_rows(count)}"
            f"{', the same one' + 's' * (count > 1) if len(names) > 1 else ''})"
            for count, names in sets.values()
        ]
        said.append(f"Blank columns by row set: {'; '.join(listed)}.")
    if empty := [name for name, count in named if count == n >= FILE_ROWS]:
        said.append(f"Every row is blank in {_listed(empty)}: did a join fail?")
    partly = [name for name, _ in named if name not in empty]
    lacking = [reader for name in partly for reader in refusing if reader[0] == name]
    if set(partly) - {name for name, how, _ in lacking if how != "term"}:
        said.append(
            'On each term (not a column-name list), use missing="level" to give blank rows '
            'a number of their own. Use missing="average" when another column explains the '
            'blank, or to read the term\'s average on blank new rows. Avoid "level" for a '
            "field completed only after the response is known: use its earlier value, or drop it."
        )
    sentences = (
        (
            [reader for reader in lacking if reader[0] in opted],
            "{read}: another term on the same column does not opt in: {by}.",
        ),
        (
            [reader for reader in lacking if reader[1] == "number"],
            "A factor smooth does not accept blank numeric values: fill the blank values of "
            "{read}, or leave {by} out (a term of its own on the column then needs missing=).",
        ),
        (
            [reader for reader in lacking if reader[1] == "labels"],
            "{read}: read by a random effect or factor smooth, which cannot opt in; "
            'use .fillna("unknown") on a column of labels to give blank rows a group.',
        ),
    )
    for readers, sentence in sentences:
        if readers:
            read, _, by = (_listed(dict.fromkeys(part)) for part in zip(*readers, strict=True))
            said.append(sentence.format(read=read, by=by))
    raise ValueError(" ".join(said)) from None


def _said_as(name: Any, spec: Any) -> Any:
    """Format ``name`` for blank-row messages, prefixing ``parameter:`` after the first."""
    later = spec._blank.parameter
    return name if later is None else f"{later}:{name}"


def warn_no_level(designs: Designs) -> None:
    """Emit one warning listing terms that requested a level but could not fit one."""
    counts = {
        _said_as(name, spec): spec._blank.n_rows
        for name, spec in _terms(designs)
        if _without_level(spec) and spec._blank.n_rows
    }
    if counts:
        from superglm._warn import warn_caller

        warn_caller(
            f"No level fitted for the blank rows of {_counted(counts)}: {TOO_FEW}. "
            "They read the term's average."
        )


def warn_blanks(frame: Any, designs: Designs, reference: Any = None) -> None:
    """Emit one prediction warning for unheld blank levels, all-blank columns, or unrecorded date units.

    When ``reference`` is given, warnings for the reference rows are reported separately.
    """
    said = _said_of_blanks(frame, designs) + _said_of_dates(frame, designs)
    if reference is not None:
        said += [
            f"In the reference, {text[0].lower()}{text[1:]}"
            for text in _said_of_blanks(reference, designs)
        ]
    if said:
        from superglm._warn import warn_caller

        warn_caller(" ".join(said))


def _said_of_blanks(frame: Any, designs: Designs) -> list[str]:
    import pandas as pd

    unread, empty, n = {}, {}, len(frame)
    for name, spec in _terms(designs):
        unheld, file = _without_level(spec), n >= FILE_ROWS and takes_blanks(spec)
        column = frame.column_labels(name) if unheld or file else ()
        # Check the first row before scanning the full column to skip populated files cheaply.
        if file and np.all(pd.isna(column[:1])) and np.all(pd.isna(column)):
            empty[name] = n
        elif unheld and (count := int(blank_rows(spec, column).sum())):
            unread[_said_as(name, spec)] = count
    said = []
    if unread:
        said.append(
            f"Blank values in {_counted(unread)}: the fit had no level for them, so they read "
            "the term's average."
        )
    if empty:
        said.append(f"Every row is blank in {_counted(empty)}: did a join fail?")
    return said


def _said_of_dates(frame: Any, designs: Designs) -> list[str]:
    units = {name: unit for name, _, unit in unrecorded_dates(frame, designs)}
    return [
        f"X column {name!r} holds dates, but the model has no record of the unit of its dates "
        f"(either saved by 0.45.0 or earlier without its training frame, or fitted on numbers). "
        f"Values were read as raw {unit!r} counts, which is right only if the fit used that "
        f"unit; refit the model to record the date unit."
        for name, unit in units.items()
    ]


def record_claims(
    designs: Designs,
    X: Any,
    y: NDArray,
    weight: NDArray,
    mean: Callable[[], NDArray],
    *,
    again: bool = False,
) -> None:
    """Populate ``Blank.claims`` with weighted observed and fitted totals on blank rows.

    Evaluates ``mean()`` only when at least one unheld opted-in term needs totals.
    Pass ``again=True`` after post-fit repair to refresh previously recorded totals.
    """
    unheld = [
        (name, spec)
        for name, spec in _terms(designs)
        if (blank := getattr(spec, "_blank", None)) is not None
        and blank.n_rows
        and not blank.fitted
        and blank.held_by is None
        and (blank.claims is not None or not again)
    ]
    if not unheld:
        return
    from superglm._frame import as_eager_frame

    frame, fitted = as_eager_frame(X), np.asarray(mean(), dtype=np.float64)
    for name, spec in unheld:
        gap = blank_rows(spec, frame.column_labels(name))
        seen, expected = (float(weight[gap] @ np.asarray(values)[gap]) for values in (y, fitted))
        spec._blank = replace(spec._blank, claims=(seen, expected))


def _listed(names: Iterable[Any]) -> str:
    return ", ".join(repr(name) for name in names)


def counted_rows(count: int, kind: str = "") -> str:
    """Return ``count`` with its noun, such as ``"1 blank row"`` or ``"12 rows"``."""
    return f"{count} {kind}row{'' if count == 1 else 's'}"


def _counted(counts: Mapping[Any, int]) -> str:
    return ", ".join(f"{name!r} ({counted_rows(count)})" for name, count in counts.items())
