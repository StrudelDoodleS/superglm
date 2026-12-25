"""Internal term-inference types and small shared utilities."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from typing import Any, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from numpy.typing import NDArray

from superglm.features.change_point import FoundChangePoint
from superglm.features.points import TermPoint

# Overflow guard for exp(log_rel ± z * se).  exp(500) ≈ 1.4e217, safely
# within float64 range; quasi-separated levels get large but finite CIs
# instead of inf/nan.
_MAX_LOG_REL = 500.0


def _safe_exp(x: np.ndarray | float) -> np.ndarray | float:
    """Exponentiate with overflow protection for CI bounds."""
    return cast(np.ndarray | float, np.exp(np.clip(x, -_MAX_LOG_REL, _MAX_LOG_REL)))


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
    jumps and kinks.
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
    # alone (``centering="native"``, a single-valued ``Numeric``, an ``OrderedCategorical``).
    # It describes ``SuperGLM.term_inference``; ``relativities(centering="mean")`` runs a
    # separate centering that records no shift. It is recorded, not re-derived, because
    # ``mean(log_relativity)`` of the visible values is the wrong constant for a grouped
    # categorical or an unshifted ordered one; the rating-table export folds this constant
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
            return pd.DataFrame(d)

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
            return pd.DataFrame(d)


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
    "SmoothCurve",
    "SplineMetadata",
    "TermInference",
]
