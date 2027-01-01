"""Internal term-inference types and small shared utilities."""

from __future__ import annotations

from collections.abc import Collection, Hashable, Mapping
from dataclasses import InitVar, dataclass, field, replace
from typing import Any, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from numpy.typing import NDArray

from superglm.features.change_point import FoundChangePoint
from superglm.features.missing import LEVEL, TOO_FEW, Blank, cap_on_level, counted_rows
from superglm.features.points import TermPoint

# Overflow guard for exp(log_rel ± z * se).  exp(500) ≈ 1.4e217, safely
# within float64 range; quasi-separated levels get large but finite CIs
# instead of inf/nan.
_MAX_LOG_REL = 500.0


def _safe_exp(x: np.ndarray | float) -> np.ndarray | float:
    """Exponentiate with overflow protection for CI bounds."""
    return cast(np.ndarray | float, np.exp(np.clip(x, -_MAX_LOG_REL, _MAX_LOG_REL)))


@dataclass(frozen=True)
class MissingLevel:
    """Fitted or averaged effect for blank rows of an opted-in term.

    Measured on the same scale as the term's other reported values. On a linear
    numeric slope, ``log_relativity``, ``relativity``, ``ci_lower`` and ``ci_upper``
    are measured against a value of 0 (the whole blank-row factor); ``average``,
    ``log_against_average`` and ``se_against_average`` compare against the training
    average on the log scale.

    Attributes
    ----------
    log_relativity : float
        Log-scale effect assigned to blank rows on the term's reporting scale.
    relativity : float or None
        Exponentiated effect (``exp(log_relativity)``), or ``None`` on a non-log link.
    se_log_relativity : float or None
        Standard error of ``log_relativity``; ``None`` without a fitted level or SEs, ``NaN`` if undetermined.
    ci_lower : float or None
        Lower confidence bound on the reported scale, or ``None`` without a standard error.
    ci_upper : float or None
        Upper confidence bound on the reported scale, or ``None`` without a standard error.
    fitted : bool
        ``True`` if this term owns a fitted blank-row level; ``False`` if blank rows read the average.
    n_rows : int
        Positive-weight training rows that were blank in this column.
    held_by : hashable or None
        Name of another term whose own column absorbs these blank rows' level, or ``None``.
    average : float or None
        Training average of non-blank values on a linear numeric term (or the
        single value with off-boundary responses when only one has them, unless
        a relativity cap holds the term), or ``None`` on other terms.
    log_against_average : float or None
        On a linear numeric term, log effect of a blank row relative to a row at ``average``.
    se_against_average : float or None
        Standard error of ``log_against_average`` on a linear numeric term, or ``None``.
    interval_df : float or None
        Student's t degrees of freedom of the interval under ``cluster=``, or ``None`` for
        normal quantiles.
    """

    log_relativity: float
    relativity: float | None
    se_log_relativity: float | None
    ci_lower: float | None
    ci_upper: float | None
    fitted: bool
    n_rows: int
    held_by: Hashable | None = None
    average: float | None = None
    log_against_average: float | None = None
    se_against_average: float | None = None
    interval_df: float | None = None

    @classmethod
    def _of(
        cls,
        spec: Any,
        value: float,
        se: float | None,
        critical: float,
        *,
        ratio: bool = True,
        beside: tuple[float, float | None] | None = None,
        interval_df: float | None = None,
    ) -> MissingLevel:
        """Build a ``MissingLevel`` from ``value``, ``se`` and interval multiplier ``critical``.

        Pass ``ratio=False`` on non-log links to omit ``relativity`` and keep bounds on
        the link scale. ``beside`` supplies ``(log_against_average, se_against_average)``
        for linear numeric terms. ``interval_df`` records the df behind ``critical``.
        """
        blank: Blank = spec._blank
        scale = _safe_exp if ratio else float
        se = se if blank.fitted else None
        ends = (None, None) if se is None else (value - critical * se, value + critical * se)
        lower, upper = (None if end is None else float(scale(end)) for end in ends)
        relativity = float(_safe_exp(value)) if ratio else None
        found = cls(
            value,
            relativity,
            se,
            lower,
            upper,
            blank.fitted,
            blank.n_rows,
            blank.held_by,
            interval_df=interval_df,
        )
        if spec._term_kind != "numeric":
            return found
        own, error = beside or (0.0, None)
        return replace(
            found, average=float(blank.row[0]), log_against_average=own, se_against_average=error
        )

    def _below(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Append this blank-row level as the last row of ``frame`` (``x`` as ``NaN`` or ``"(missing)"``)."""
        row = {column: getattr(self, column, None) for column in frame.columns}
        row = {column: np.nan if value is None else value for column, value in row.items()}
        if "label" in row:
            row["label"] = LEVEL
        return pd.concat([frame, pd.DataFrame([row])], ignore_index=True)


_HOW_BLANK = (
    "How did these rows come to be blank? If the field is only completed after the response is "
    'known, avoid missing="level" and use its earlier value'
)


def _below_every_value(spec: Any, half_width: float, beta: NDArray) -> bool:
    """Return whether the blank rows' effect plus ``half_width`` lies below all other values of ``spec``.

    Uses the fitted blank level when present, or the term's average otherwise, and
    excludes separated categorical levels.
    """
    from superglm.model.separated_levels import separated_labels

    if spec._term_kind == "numeric":  # Compare both ends against the column's training average.
        ends = np.subtract(spec._blank.ends, spec._blank.row[0]) * beta[0]
        return (beta[-1] if spec._blank.fitted else 0.0) + half_width < ends.min()
    raw = spec.reconstruct(beta)
    values = raw.get("level_log_relativities", raw.get("log_relativities"))
    if values is None:
        own, others = spec.transform(np.array([np.nan]))[0] @ beta, raw.get("log_relativity", ())
    else:
        unread = {LEVEL, *separated_labels(spec)}
        own, others = values[LEVEL], [value for at, value in values.items() if at not in unread]
    return own + half_width < min(others, default=-np.inf)


def blank_notes(
    read: Mapping[Any, tuple[Any, Any, NDArray]],
    critical: float | Mapping[Any, float],
    *,
    counted: bool,
    alone: Collection[Any] = (),
) -> dict[Any, str]:
    """Return summary footer notes keyed by term name for all opted-in terms in one predictor.

    ``read`` maps each term name to ``(spec, level, beta)`` where ``level`` is a
    ``MissingLevel`` (or ``None`` when no level was fitted) and ``beta`` holds the
    term's coefficients with any blank-row level last. ``critical`` is the interval multiplier
    (scalar or keyed by term name). Pass ``counted=True`` when response totals represent event
    counts. ``alone`` names terms whose blank-row level rests on one cluster (or one run).
    """
    reach = critical if isinstance(critical, Mapping) else dict.fromkeys(read, critical)
    # Collect levels with undetermined SEs; one-level flags have no average to fall back on.
    unsure = {
        name: getattr(spec, "_non_base", None) == [LEVEL]
        for name, (spec, level, _) in read.items()
        if level is not None and np.isnan(level.se_log_relativity or 0.0) and name not in alone
    }
    able = [name for name, flag in unsure.items() if not flag]
    named = able or list(unsure)
    which = f"{'one of ' if len(named) > 1 else ''}{', '.join(map(repr, named))}"
    remedy = (
        f'Use missing="average" on {which}'
        if able
        else f"Leave {which} out, or combine the columns that mark these rows into one"
    )
    return {
        name: blank_note(
            spec,
            level,
            reach[name],
            beta,
            remedy=remedy,
            counted=counted,
            alone=name in alone,
        )
        for name, (spec, level, beta) in read.items()
    }


def blank_note(
    spec: Any,
    level: Any = None,
    critical: float = 0.0,
    beta: NDArray | None = None,
    *,
    remedy: str = "",
    counted: bool = False,
    alone: bool = False,
) -> str:
    """Return the summary footer note for one opted-in term, or ``""`` when none applies.

    A term whose blank level is held by another term needs only ``spec``;
    ``blank_notes`` supplies the remaining arguments for all other cases. Set
    ``alone=True`` when one cluster (or one run of overlapping labels) settles
    the blank-row level.
    """
    blank, rows = spec._blank, counted_rows(spec._blank.n_rows, "blank ")
    average = "average"
    if blank.left_out:
        average += (
            f" (without {counted_rows(blank.left_out)} on stretches where "
            "responses are all 0, all 1, never 0, or all right-censored)"
        )
    if not blank.n_rows:
        return (
            "no row was blank with positive weight at fit time (codes such as 999 are read as "
            f"values); blank rows read the term's {average}"
        )
    if blank.held_by is not None:
        missed, more = blank.apart
        but = f" (differing on {missed} blank, {more} non-blank)" if missed or more else ""
        return (
            f"{rows}: level is in {blank.held_by!r}, which marks the same rows{but}; "
            f"this term reads its {average}"
        )
    if not blank.fitted:
        why = f"no level fitted, {TOO_FEW}; " if spec.missing == "level" else ""
        reads = "it reads" if blank.n_rows == 1 else "they read"
        said = f"{rows}: {why}{reads} the term's {average}"
        if blank.claims is None or not 0.0 < blank.claims[1] < np.inf:
            return said
        seen, expected = blank.claims
        said = f"{said}: {seen:.6g} seen, {expected:.6g} expected ({seen / expected:.3g})"
        # Rule of three (Hanley & Lippman-Hand 1983, JAMA 249(13), 1743-1745): a Poisson count
        # with mean 3 has P(0) = exp(-3) ~ 5%, giving upper 95% ratio 3 / expected when 0 are seen.
        low = (
            counted
            and seen == 0.0
            and spec.missing == "level"
            and _below_every_value(spec, np.log(3.0 / expected), cast(NDArray, beta))
        )
        return f"{said}. {_HOW_BLANK}" if low else said
    said, cap, se = [], cap_on_level(spec), level.se_log_relativity
    assert beta is not None
    if level.average is not None:
        own, se = level.log_against_average, level.se_against_average
        half = np.nan if se is None else critical * se
        read = [
            f"{end if level.relativity is None else np.exp(end):.4g}"
            for end in (own, own - half, own + half)
        ]
        said.append(
            f"{rows}: measured against 0 with the slope; against the average value "
            f"{level.average:.6g}: {read[0]}"
            + (f" ({read[1]} to {read[2]})" if np.isfinite(half) else "")
        )
    if cap is not None and cap.against is None:
        away = np.abs(np.subtract(cap._predictor_bounds, level.log_relativity)).min()
        said += ["the blank rows' level sits on the term's cap"] if away <= 1e-6 else []
    if alone:
        said.append(
            "no standard error for the blank rows' level because it rests on a single cluster (or "
            "one stretch of overlapping labels)"
        )
    elif np.isnan(level.se_log_relativity or 0.0):
        # Covers columns blank on the same or opposite rows, a union of blanks, or a capped holder.
        said.append(
            "no standard error for the blank rows' level because other terms already determine "
            f"those rows. {remedy}"
        )
    if se is not None and _below_every_value(spec, critical * se, beta):
        said.append(
            "the confidence interval of the blank rows lies below every value the term gives its "
            f"other rows. {_HOW_BLANK}"
        )
    return ". ".join(said[:1] + [text[0].upper() + text[1:] for text in said[1:]])


@dataclass(frozen=True)
class SplineMetadata:
    """Knot and basis metadata for a spline term."""

    kind: str  # e.g. "PSpline", "NaturalSpline", "CubicRegressionSpline"
    knot_strategy: str  # "uniform", "quantile", "quantile_tempered", "explicit"
    interior_knots: NDArray
    boundary: tuple[float, float]
    n_basis: int
    degree: int
    extrapolation: str  # "clip", "extend", "error", or "wrap" (closed curves unless "error")
    knot_alpha: float | None = None  # only for "quantile_tempered"
    # A P-spline's difference penalty: "standard", "general" or "projected"; None otherwise.
    difference_penalty: str | None = None
    # Units in one turn of a closed curve; None for an open curve.
    period: float | None = None
    # Hand edit carried beside the spline basis (``GivenCurve``); None for a fitted curve.
    drawn: Any = None


@dataclass(frozen=True)
class SmoothCurve:
    """Continuous fitted curve for plotting (not for rating tables).

    Attached to ``TermInference.smooth_curve`` for features like
    ``OrderedCategorical(basis=Spline(...))`` where the underlying variable is
    categorical but a smooth curve is fit through the level midpoints.

    ``x`` is the curve's own grid and ``level_x`` is marker metadata; NEITHER
    contains the other.  A grouped term expanded back to its original levels
    puts a marker at every declared level while the curve stays on the axis it
    was fitted on -- the group positions -- so a merge at either end of the
    ordering leaves the curve inside the markers.  A consumer that needs both on
    one canvas should take the union of their extents.  The bundled renderers
    both end up there, by different routes: the matplotlib panel unions the two
    explicitly, while the plotly one sets no x-range at all and lets autorange
    cover every trace.  Only the first is a guarantee -- the second holds as
    long as nobody adds a range.
    """

    x: NDArray
    log_relativity: NDArray
    relativity: NDArray
    level_x: NDArray | None = None  # numeric x positions of the K *smooth* levels
    se_log_relativity: NDArray | None = None
    ci_lower: NDArray | None = None
    ci_upper: NDArray | None = None


def critical_value(alpha: float, df: float | NDArray | None) -> Any:
    """Return the two-sided quantile at level ``1 - alpha``: normal, or Student's t on ``df``.

    Returns an array of quantiles when ``df`` is array-like.
    """
    import scipy.spatial
    from scipy.stats import norm, t

    found = norm.ppf(1.0 - alpha / 2.0) if df is None else t.ppf(1.0 - alpha / 2.0, df)
    return found if np.ndim(found) else float(found)


@dataclass(frozen=True)
class TermInference:
    """Per-term inference result.

    Holds the fitted curve (or levels/slope), uncertainty measures, and
    metadata for a single model term.  Returned by
    ``SuperGLM.term_inference()``.

    When the term carries a reaching shape rule (``.with_interactions``),
    ``monotone_reaches`` names the interactions held with it; it is empty
    for a rule that holds the term alone. ``change_points`` is what the fit
    found for each change point the term's rules end at. ``points`` is the term's
    jumps and kinks. ``interval_df`` gives the Student's t degrees of freedom for
    pointwise intervals under ``cluster=`` (one per level for factors and ordered
    factors, scalar for curves), or ``None`` for normal quantiles.
    """

    # Identity
    name: str
    kind: str  # "spline", "categorical", "numeric", "polynomial", "piecewise"
    active: bool

    # Curve / levels / slope
    x: NDArray | None = None  # grid for spline/polynomial, knots for piecewise
    levels: list[str] | None = None  # for categorical
    log_relativity: NDArray | None = None
    relativity: NDArray | None = None

    # Uncertainty (pointwise)
    se_log_relativity: NDArray | None = None
    ci_lower: NDArray | None = None  # pointwise lower
    ci_upper: NDArray | None = None  # pointwise upper

    # Uncertainty (simultaneous) — only when simultaneous=True
    ci_lower_simultaneous: NDArray | None = None
    ci_upper_simultaneous: NDArray | None = None
    critical_value_simultaneous: float | None = None

    # Centering
    absorbs_intercept: bool = True
    centering_mode: str = "training_mean_zero_unweighted"

    # Smoothness / penalty
    edf: float | None = None
    smoothing_lambda: float | dict[str, float] | None = None

    # Spline-specific metadata
    spline: SplineMetadata | None = None

    # Piecewise only: covariance of the per-knot log relativities (J+2 square,
    # base row/col identically zero; its diagonal is se_log_relativity**2).
    # Carried so plotting can evaluate the exact off-knot band
    # var f(x) = h1^2 V11 + 2 h1 h2 V12 + h2^2 V22 on a display grid --
    # pointwise SEs at the knots are not enough, because the variance between
    # knots is a quadratic form of BOTH adjacent hats and their covariance.
    knot_covariance: NDArray | None = None

    # Smooth curve for plotting (OrderedCategorical spline mode)
    smooth_curve: SmoothCurve | None = None

    # Free (unpenalised) levels held out of the smooth: parallel to ``levels``.
    # None when the term has no specials, so existing terms are unchanged.
    level_is_special: NDArray[np.bool_] | None = None

    # Monotonicity
    # The term's rules as a display line, e.g. "increasing & concave", or None. After
    # fit_path() it ends "(not enforced: fit_path)"; compare rules via rules_of(spec).
    monotone: str | None = None
    monotone_repaired: bool = False

    # CI alpha used
    alpha: float = 0.05

    # --- Fields below are APPENDED.  Add new ones here, never in the middle.
    #
    # ``TermInference`` is public and callers construct it; a field inserted between
    # existing ones silently reinterprets positional arguments (a positional ``edf=3.0``
    # would become a centering shift of 3.0).
    # ``test_term_inference_field_order_is_append_only`` pins the order.

    # The constant a reporting centering removed, on the log scale: ``log_relativity`` is
    # the fitted contribution MINUS ``centering_shift``. Zero where centering left the term
    # alone (``centering="native"``, a single-valued ``Numeric``).
    # It describes ``SuperGLM.term_inference``; ``relativities(centering="mean")`` runs a
    # separate centering that records no shift. It is recorded, not re-derived, because
    # ``mean(log_relativity)`` of the visible values is the wrong constant for a grouped
    # categorical; the rating-table export folds this constant
    # into ``base_relativity`` so the workbook multiplies out to ``model.predict``.
    centering_shift: float = 0.0

    # Categorical only: which levels' reported relativities move along a separating
    # direction (``separated_levels.level_flags``), parallel to ``levels``. Each keeps
    # its estimate, which is where the fit stopped, and its standard error and interval
    # are NaN. None when the term has none.
    separated: NDArray[np.bool_] | None = None

    # Robust covariance metadata when computed with ``covariance=SandwichCovariance``.
    # ``None`` for default model-based / Bayesian covariance.
    covariance_method: str | None = None
    covariance_n_units: float | None = None
    covariance_n_clusters: int | None = None

    # The interactions the term's rules hold with it (``.with_interactions``); each of
    # those reports its side in ``InteractionInference.monotone``. Empty for a rule that
    # holds the term alone.
    monotone_reaches: tuple[str, ...] = ()

    # What the fit found of each change point the term's rules end at.
    change_points: tuple[FoundChangePoint, ...] = ()

    # A spline's jumps and kinks with their sizes, in the order declared.
    points: tuple[TermPoint, ...] = ()

    # Blank-row level for opted-in terms; ``None`` otherwise or when blanks fold into another group.
    missing: MissingLevel | None = None

    # Student's t degrees of freedom for pointwise intervals (per level for factors and ordered
    # factors, scalar for curves), or ``None`` for normal quantiles.
    interval_df: float | NDArray | None = None

    # Piecewise only, on a fit that leaves a knot value open: the knot covariance before it
    # was blanked and the fit's rule over data alone, which the display between knots reads
    # (a ``KnotCombinations``).  None otherwise, and on a result saved before it was kept.
    # An InitVar carries it through dataclasses.replace without exporting it as a field.
    _knot_combinations: InitVar[Any] = field(default=None, kw_only=True)

    def __post_init__(self, _knot_combinations: Any) -> None:
        if _knot_combinations is not None:
            object.__setattr__(self, "_knot_combinations", _knot_combinations)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to a tidy DataFrame for plotting or export."""
        # "piecewise" belongs with the x-bearing kinds, not with the numeric
        # fallback: its values are indexed by knot position, so dropping x would
        # leave J+2 log-relativities with nothing saying where they sit.
        if self.kind in ("spline", "polynomial", "piecewise"):
            d: dict[str, Any] = {
                "x": self.x,
                "log_relativity": self.log_relativity,
                "relativity": self.relativity,
            }
            if self.se_log_relativity is not None:
                d["se_log_relativity"] = self.se_log_relativity
            if self.ci_lower is not None:
                d["ci_lower"] = self.ci_lower
                d["ci_upper"] = self.ci_upper
            if self.ci_lower_simultaneous is not None:
                d["ci_lower_simultaneous"] = self.ci_lower_simultaneous
                d["ci_upper_simultaneous"] = self.ci_upper_simultaneous
            return self._with_blank(pd.DataFrame(d))

        elif self.kind == "categorical":
            d = {
                "level": self.levels,
                "log_relativity": self.log_relativity,
                "relativity": self.relativity,
            }
            if self.se_log_relativity is not None:
                d["se_log_relativity"] = self.se_log_relativity
            if self.ci_lower is not None:
                d["ci_lower"] = self.ci_lower
                d["ci_upper"] = self.ci_upper
            if self.separated is not None:
                d["separated"] = self.separated
            return pd.DataFrame(d)

        else:
            # numeric
            d = {
                "label": ["per_unit"],
                "log_relativity": self.log_relativity,
                "relativity": self.relativity,
            }
            if self.se_log_relativity is not None:
                d["se_log_relativity"] = self.se_log_relativity
            if self.ci_lower is not None:
                d["ci_lower"] = self.ci_lower
                d["ci_upper"] = self.ci_upper
            return self._with_blank(pd.DataFrame(d))

    def _with_blank(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame if self.missing is None else self.missing._below(frame)


@dataclass(frozen=True)
class InteractionInference:
    """Per-interaction inference result (lighter than TermInference).

    For a categorical-by-categorical interaction, ``relativity`` and ``log_relativity`` are
    keyed ``"level1:level2"``, a label two cells share once a level holds a colon.
    ``pair_relativity`` and ``pair_log_relativity`` hold every estimated non-base cell keyed
    by its ``(level1, level2)`` tuple, in ``pairs`` order. A base cell is absent from both,
    and its relativity is 1.

    When a parent's reaching shape rule (``.with_interactions``) holds the interaction,
    ``monotone`` names each parent and rule (for example ``"held with a: increasing"``),
    ending with ``"(not enforced: fit_path)"`` when a path fit did not enforce the rows;
    it is ``None`` when no rule holds the interaction.
    """

    name: str
    kind: str  # "spline_categorical", "categorical", "numeric_categorical", "spline_numeric", etc.
    active: bool

    # For spline×categorical: per-level curves
    x: NDArray | None = None
    levels: list[str] | None = None
    per_level: dict[str, dict[str, NDArray]] | None = None

    # For categorical×categorical: per-pair. ``relativity`` and ``log_relativity`` are keyed
    # "level1:level2", a label two cells share once a level holds a colon; the ``pair_`` fields
    # hold every non-base cell keyed by its ``(level1, level2)`` tuple, in ``pairs`` order. A
    # base cell is absent from both, and its relativity is 1.
    pairs: list[tuple[str, str]] | None = None
    log_relativity: NDArray | dict[str, float] | None = None
    relativity: NDArray | dict[str, float] | None = None
    pair_log_relativity: dict[tuple[str, str], float] | None = None
    pair_relativity: dict[tuple[str, str], float] | None = None

    # For numeric×categorical: per-level slopes
    relativities_per_unit: dict[str, float] | None = None
    log_relativities_per_unit: dict[str, float] | None = None

    # For numeric×numeric: single product coefficient
    relativity_per_unit_unit: float | None = None
    coef: float | None = None

    # For categorical×categorical: which of ``pairs`` a separating direction moves
    # (``separated_levels.pair_flags``), parallel to ``pairs``; their relativities are
    # where the fit stopped, not estimates.  None when no cell is.
    separated: NDArray[np.bool_] | None = None

    # Whose rules hold the interaction, e.g. "held with a: increasing", when a parent's
    # rules reach it (``.with_interactions``); None otherwise. After fit_path() it ends
    # "(not enforced: fit_path)" for rules a path does not enforce.
    monotone: str | None = None
    # Where an interaction on a stretch applies and where it is 1.0; None on whole terms.
    stretch: str | None = None

    # For spline×numeric: slope of the numeric term along ``x`` (curve values or
    # ordered levels), matching the columns of ``SuperGLM.relativities()``.
    per: float | None = None
    total_relativity: NDArray | None = None
    log_total_relativity: NDArray | None = None
    se_log_total_relativity: NDArray | None = None
    extra_relativity: NDArray | None = None
    log_extra_relativity: NDArray | None = None
    se_log_extra_relativity: NDArray | None = None


__all__ = [
    "_MAX_LOG_REL",
    "_safe_exp",
    "InteractionInference",
    "MissingLevel",
    "SmoothCurve",
    "SplineMetadata",
    "TermInference",
]
