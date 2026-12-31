"""Numeric feature: single column, group of size 1."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm._row_arrays import typed_end
from superglm.features.missing import (
    Blank,
    numbers_of,
    option_text,
    rows_at,
    set_option,
    takes_blanks,
    with_level,
)
from superglm.types import GroupInfo


def _numeric_values(x: NDArray, spec: Any = None) -> NDArray[np.float64]:
    try:
        return numbers_of(spec, x)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Numeric features require values convertible to numbers; "
            'use cat("column") or Categorical() for categorical encoding.'
        ) from error


def two_values(x: NDArray[np.float64]) -> tuple[float, float] | None:
    """The lower and the higher of the values in ``x`` where it has exactly two, else None."""
    low, high = x.min(), x.max()
    return (low, high) if low < high and np.all((x == low) | (x == high)) else None


def value_with_claims(x: NDArray[np.float64], off: Iterable[NDArray[np.bool_]]) -> float | None:
    """Return the unique value of ``x`` present in every mask of ``off``, or ``None``.

    Each mask in ``off`` selects rows with responses off one response boundary; blanks
    are ignored. Returns the value only when every off-boundary row across all masks
    sits at that single value.
    """
    low, high = -np.inf, np.inf
    for rows in off:
        own = x[rows]
        low = max(low, float(np.fmin.reduce(own, initial=np.inf)))
        high = min(high, float(np.fmax.reduce(own, initial=-np.inf)))
    return low if low == high else None


class NumberScale(NamedTuple):
    """Summary of a numeric column over positive-weight rows for slope terms."""

    lo: float
    hi: float
    centre: float
    spread: float  # Standard deviation; 0.0 when the column has one distinct value.
    step: float  # Step size used when reporting slopes for this column.


def number_scale(z: NDArray, weight: NDArray | None, at: float | None = None) -> NumberScale:
    """Return the range, centre, spread and display step of numeric column ``z``.

    ``centre`` is the mean of ``z`` over positive-weight rows (plain when
    ``weight`` is ``None``, as under prior weights; weighted by ``weight`` under
    frequency weights), rounded to nine decimals below the leading digit of
    ``spread`` so calendar years print cleanly. When ``at`` is given (the single value
    with off-boundary responses, ``value_with_claims``), it overrides ``centre``.
    ``step`` is the largest power of ten not exceeding ``spread``, and at least 1 for
    whole-number data.
    """
    if weight is not None:
        z, weight = z[weight > 0], weight[weight > 0]
    lo, hi = float(z.min()), float(z.max())
    if lo == hi:
        return NumberScale(lo, hi, lo, 0.0, 1.0)
    centre = float(np.average(z, weights=weight))
    spread = math.sqrt(np.average((z - centre) ** 2, weights=weight))
    scale = scale_of(lo, hi, centre, spread, whole=np.array_equal(z, np.rint(z)))
    return scale if at is None else scale._replace(centre=at)


def scale_of(lo: float, hi: float, centre: float, spread: float, *, whole: bool) -> NumberScale:
    """Build a ``NumberScale`` from range ``(lo, hi)``, mean ``centre`` and std ``spread``.

    Matches ``number_scale``; ``whole`` clamps the reporting step to at least ``1.0`` for
    integer-valued columns.
    """
    if spread == 0.0:
        return NumberScale(lo, hi, centre, 0.0, 1.0)
    digit = math.floor(round(math.log10(spread), 9))
    step = max(float(f"1e{digit}"), 1.0 if whole else 0.0)
    return NumberScale(lo, hi, round(centre, 9 - digit), spread, step)


def _read_values(spec: Any, x: NDArray) -> NDArray[np.float64]:
    """Read ``x`` on ``spec``'s numeric scale, clamping beyond its single off-boundary value.

    Blanks remain ``NaN``. When all off-boundary training responses sat at one value on
    one side of the separated values, inputs past that value are clamped to it.
    """
    x, held = _numeric_values(x, spec), getattr(spec, "_separated_levels_at_fit", ())
    if not isinstance(held, dict):
        return x
    lows, highs = zip(*held.values())
    return np.clip(x, min(lows), max(highs))


def _as_column(spec: Numeric, x: NDArray[np.float64]) -> NDArray[np.float64]:
    return x.reshape(-1, 1)


class Numeric:
    """A single continuous feature used as-is.

    Group lasso on a size-1 group = standard L1 soft-thresholding.
    The column is passed through without any transformation.

    Parameters
    ----------
    boundary : tuple of (float, float) or None, default None
        Explicit ``(lo, hi)`` range covering values to be predicted beyond
        training, such as ``(2019, 2025)``. Fit-time rules on interactions
        with this term (``.with_interactions``, relativity caps or step limits)
        hold from the lower of the two lower ends to the higher of the two
        upper ends of ``boundary`` and the training range; exact rating bands
        check both ends of ``boundary``, both training ends and the training
        average (not intermediate values). Because an interaction with a number
        grows linearly away from its average, extending ``boundary`` further
        out tightens a relativity cap at earlier values and flattens the
        difference between values unnecessarily if set past the values you will
        predict. Without such a rule or exact rating bands, ``boundary`` has no
        effect on fitting or prediction.
    missing : {"error", "level", "average"}, default "error"
        How to handle blank values (``NaN``, ``None``, pandas ``NA``, Polars
        ``null``) in this column. ``"error"`` refuses them. ``"level"`` gives
        blank rows an unpenalised number of their own beside the slope.
        ``"average"`` gives them no level and reads the slope at the column's
        average value.
    """

    # What the term is.
    _term_kind = "numeric"
    # Class default so terms unpickled from saves without ``boundary`` still read ``None``.
    boundary: tuple[float, float] | None = None
    # Geometry weights define the column average read by blank rows (``_Build.weight``).
    _build_weight = "geometry"
    # Blank-value policy and the built term's blank-row state (``features.missing``).
    missing: Literal["error", "level", "average"] = "error"
    _blank: Blank | None = None
    # Separated numeric value ranges keyed by display label: ``{label: (low, high)}`` open intervals.
    _separated_levels_at_fit: Any = ()

    def __init__(
        self,
        *,
        boundary: tuple[float, float] | None = None,
        missing: Literal["error", "level", "average"] = "error",
    ) -> None:
        set_option(self, missing)
        # Leave ``boundary`` off ``__dict__`` when None so saved covariance digests stay unchanged.
        if boundary is None:
            return
        try:
            lo, hi = map(typed_end, boundary)
        except (TypeError, ValueError):
            lo = hi = math.nan
        if not -math.inf < lo < hi < math.inf:
            raise ValueError(
                "boundary= must be two finite numbers in ascending order, such as (2019, 2025); "
                f"got {boundary!r}."
            )
        self.boundary = lo, hi

    def __repr__(self) -> str:
        said = [] if self.boundary is None else [f"boundary={self.boundary}"]
        return f"Numeric({', '.join(said + [option_text(self)] * takes_blanks(self))})"

    def held_range(self, lo: float, hi: float) -> tuple[float, float]:
        """Return the span covering both ``boundary`` and ``(lo, hi)`` (min of lower ends, max of upper ends)."""
        least, most = self.boundary or (lo, hi)
        return min(lo, least), max(hi, most)

    def build(
        self,
        x: NDArray[np.floating],
        sample_weight: NDArray[np.floating] | None = None,
    ) -> GroupInfo:
        """Build a single-column design matrix."""
        if getattr(self, "_separated_levels_at_fit", ()):  # Clear any prior fit's record.
            del self._separated_levels_at_fit
        x = _numeric_values(x, self)
        return GroupInfo(columns=x.reshape(-1, 1), n_cols=1)

    def transform(self, x: NDArray) -> NDArray:
        """Transform ``x`` into a design column, clamping separated tails and filling blanks."""
        x = _read_values(self, x)
        return with_level(self, x, rows_at(self, x, _as_column))

    def score(self, x: NDArray, beta: NDArray[np.floating]) -> NDArray[np.floating]:
        """Score the fitted numeric contribution directly on new data."""
        if self._blank is not None:
            return self.transform(x) @ np.asarray(beta, dtype=np.float64)
        return _read_values(self, x) * float(beta[0])

    def _separated_rows(self, x: NDArray) -> dict[Any, NDArray[np.bool_]]:
        """Return ``{label: row_mask}`` for rows of ``x`` in each recorded separated range."""
        values, held = _numeric_values(x, self), self._separated_levels_at_fit
        if isinstance(held, dict):
            return {at: (values > low) & (values < high) for at, (low, high) in held.items()}
        return {at: values == at for at in held}  # Legacy tuple record from older saved models.

    def _predicted_levels(self, x: NDArray) -> set:
        """Return separated labels reached by ``x``, plus raw values when censored findings exist."""
        met = {at for at, rows in self._separated_rows(x).items() if rows.any()}
        if getattr(self, "_censored_at_fit", ()):
            met.update(np.unique(_numeric_values(x, self)).tolist())
        return met

    def _centred_values(self, x: NDArray) -> NDArray[np.float64]:
        """The column ``_score_centred`` differences about its centre."""
        return rows_at(self, _read_values(self, x), _as_column)[:, 0]

    def _score_centred(
        self, x: NDArray, beta: NDArray[np.floating], centre: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """``(x - c) beta``: the contribution about the fit's column centre, differenced first."""
        return (self._centred_values(x) - float(centre[0])) * float(beta[0])

    def reconstruct(self, beta: NDArray[np.floating]) -> dict[str, Any]:
        """Reconstruct the coefficient on the original scale.

        ``relativity_per_unit`` is ``exp(coef)``, as every term reports the
        exponential of its contribution whatever the link, rounded as ``exp``
        rounds and without a warning: ``inf`` above float64's range, ``0.0``
        below it. ``coef`` is the log relativity.
        """
        b = float(beta[0])
        with np.errstate(over="ignore", under="ignore"):
            relativity = float(np.exp(b))
        return {"coef": b, "relativity_per_unit": relativity}
