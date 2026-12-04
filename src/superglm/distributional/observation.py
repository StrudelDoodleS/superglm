"""Per-row truncation windows and censoring flags of a distributional response.

A truncated row was recorded only because its response fell inside its window
``(lower, upper]``, so it contributes ``log f(y) - log P(lower < Y <= upper)``.
A censored row's recorded response is its limit: a row right-censored at ``c``
means ``Y > c`` and contributes ``log P(c < Y <= upper)``; one left-censored at
``c`` means ``Y <= c`` and contributes ``log P(lower < Y <= c)``, each divided
by the row's truncation probability.  Which rows are censored, and on which
side, is the caller's flag, never read from the value.  The bounds describe how
rows were recorded, not the law: a fit with bounds estimates the parent,
untruncated law.

``ResponseBounds`` holds the resolved per-row arrays; ``resolve_response_bounds``
turns the public ``truncation=(lower, upper)`` and ``censored=`` arguments into
it, or into ``None`` when no row is truncated or censored.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

RIGHT_CENSORED = 1
LEFT_CENSORED = -1

BoundPair = tuple[object, object] | None
CensoredRows = ArrayLike | None

_CENSORED_LABELS = {"right": RIGHT_CENSORED, "left": LEFT_CENSORED, "none": 0}
_CENSORED_FORMS = (
    "pass True (right-censored) or False per row, or the labels 'right', 'left' and 'none'"
)


def _frozen(values: NDArray, dtype: type) -> NDArray:
    """A read-only copy whose buffer is an immutable ``bytes`` object."""
    array = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(array.tobytes(order="C"), dtype=dtype).reshape(array.shape)


def _digest(lower: NDArray, upper: NDArray, side: NDArray) -> str:
    digest = hashlib.sha256(b"ResponseBounds/v1\0")
    for values in (lower, upper, side):
        digest.update(np.ascontiguousarray(values).tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class ResponseBounds:
    """Resolved truncation windows and censoring sides, one entry per retained row.

    ``lower`` is ``-inf`` and ``upper`` is ``+inf`` where a row has no
    truncation bound on that side.  ``side`` is ``+1`` for a row right-censored
    at its response, ``-1`` for one left-censored at it and ``0`` otherwise.
    Equality is by content, through ``digest``.
    """

    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    side: NDArray[np.intp]
    digest: str

    @classmethod
    def from_arrays(cls, lower: NDArray, upper: NDArray, side: NDArray) -> ResponseBounds:
        lo = _frozen(lower, np.float64)
        hi = _frozen(upper, np.float64)
        sides = _frozen(side, np.intp)
        if lo.ndim != 1 or lo.shape != hi.shape or lo.shape != sides.shape:
            raise ValueError("response bounds must be matching one-dimensional arrays")
        if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or not np.all(lo < hi):
            raise ValueError("each truncation window must satisfy lower < upper")
        if not np.all(np.isin(sides, (LEFT_CENSORED, 0, RIGHT_CENSORED))):
            raise ValueError("censoring sides must be -1, 0 or +1")
        return cls(lower=lo, upper=hi, side=sides, digest=_digest(lo, hi, sides))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ResponseBounds):
            return NotImplemented
        return self.digest == other.digest and len(self.side) == len(other.side)

    def __hash__(self) -> int:
        return hash((self.digest, len(self.side)))

    @property
    def n_rows(self) -> int:
        return len(self.side)

    def truncated_rows(self) -> NDArray[np.intp]:
        return np.flatnonzero((self.lower > -np.inf) | (self.upper < np.inf))

    def censored_rows(self) -> NDArray[np.intp]:
        return np.flatnonzero(self.side != 0)

    def take(self, indices: NDArray[np.integer]) -> ResponseBounds:
        return ResponseBounds.from_arrays(
            self.lower[indices], self.upper[indices], self.side[indices]
        )

    def on_support(self, support_lower: float, *, atom_at_lower: bool = False) -> ResponseBounds:
        """Remove ineffective lower bounds, preserving exclusion of a support atom.

        Under the open-lower contract a bound equal to support excludes its
        atom. Continuous integration can erase equality; atomic integration
        erases only strict inequality. No numerical tolerance moves an atom.
        """
        below = self.lower < support_lower if atom_at_lower else self.lower <= support_lower
        if not np.any(below & (self.lower > -np.inf)):
            return self
        return ResponseBounds.from_arrays(
            np.where(below, -np.inf, self.lower), self.upper, self.side
        )

    def observed_window(
        self, response: NDArray, rows: NDArray[np.intp]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(low, high)`` of the observed interval of censored ``rows``."""
        values = np.asarray(response, dtype=np.float64)[rows]
        right = self.side[rows] == RIGHT_CENSORED
        low = np.where(right, values, self.lower[rows])
        high = np.where(right, self.upper[rows], values)
        return low, high


def _pair(value: BoundPair, name: str) -> tuple[object, object]:
    if value is None:
        return None, None
    if not isinstance(value, tuple | list) or len(value) != 2:
        raise TypeError(f"{name} must be a (lower, upper) pair; use None for an open side")
    return value[0], value[1]


def _side_array(value: object, n_rows: int, *, absent: float, name: str) -> NDArray:
    """One side's bounds broadcast to ``n_rows`` and shape-checked, read later by ``_floats``."""
    if value is None:
        return np.full(n_rows, absent, dtype=np.float64)
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number or one number per row") from exc
    if array.ndim == 0:
        return np.full(n_rows, array.item(), dtype=array.dtype)
    if array.shape != (n_rows,):
        raise ValueError(f"{name} must be a number or one number per row ({n_rows} rows)")
    return np.array(array, copy=True)


def _floats(bound: NDArray, name: str) -> NDArray[np.float64]:
    """Retained bounds as floats; a missing entry (NaN, ``pd.NA`` or ``None``) reads as NaN."""
    try:
        if bound.dtype == object:
            bound = np.where(pd.isna(bound), np.nan, bound)
        return np.asarray(bound, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number or one number per row") from exc


def _first_rows(mask: NDArray[np.bool_], positions: NDArray) -> str:
    first = int(positions[int(np.argmax(mask))])
    return f"{int(np.count_nonzero(mask))} row(s), first at input row {first}"


def _label_side(value: object) -> int | None:
    """The side of one ``censored=`` entry, or ``None`` when it is not a censoring flag."""
    if isinstance(value, bool | np.bool_):
        return RIGHT_CENSORED if value else 0
    if isinstance(value, str):
        return _CENSORED_LABELS.get(value)
    return None


def _refuse_missing_flags(mask: NDArray[np.bool_], positions: NDArray) -> None:
    raise ValueError(
        f"censored= is missing (NaN, NA or None) for {_first_rows(mask, positions)}; give "
        "every row a flag, with False or 'none' for an uncensored row"
    )


def _censored_flags(censored: CensoredRows, n_rows: int) -> NDArray:
    """The public ``censored=`` flag broadcast to ``n_rows`` and shape-checked, not yet read.

    A list or tuple that numpy would promote to strings is held entry by
    entry, so a mixed list such as ``[False, "left"]`` keeps each entry's own
    type; a numeric list such as ``[0, 1]`` stays numeric and is refused as
    numbers are.
    """
    if censored is None:
        return np.zeros(n_rows, dtype=bool)
    try:
        array = np.asarray(censored)
        if isinstance(censored, list | tuple) and array.dtype.kind in "US":
            array = np.asarray(censored, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"censored= must be one flag per row; {_CENSORED_FORMS}") from exc
    if array.ndim == 0:
        array = np.full(n_rows, array.item(), dtype=array.dtype)
    if array.shape != (n_rows,):
        raise ValueError(
            f"censored= has shape {array.shape} for {n_rows} rows; pass one flag per row "
            "of X, or one value for every row"
        )
    return array


def _censored_sides(flags: NDArray, positions: NDArray) -> NDArray[np.intp]:
    """One censoring side per retained row from its ``censored=`` flag.

    ``True`` and ``"right"`` mark a right-censored row, ``"left"`` a
    left-censored one, and ``False`` and ``"none"`` an uncensored one.
    Numbers other than booleans, missing entries (NaN, ``pd.NA`` and ``None``)
    and unknown labels are refused rather than guessed at, naming the input
    row through ``positions``.
    """
    if flags.dtype == np.bool_:
        return np.where(flags, RIGHT_CENSORED, 0).astype(np.intp)
    if flags.dtype.kind in "fc" and np.any(np.isnan(flags)):
        _refuse_missing_flags(np.isnan(flags), positions)
    if flags.dtype.kind not in "OU":
        raise TypeError(
            f"censored= holds {flags.dtype} values, which do not say which rows are censored; "
            f"{_CENSORED_FORMS}, for example censored=(flag == 1)"
        )
    values = flags.tolist()
    sides = [_label_side(value) for value in values]
    unknown = np.array([side is None for side in sides], dtype=bool)
    if np.any(unknown):
        missing = unknown & np.array([bool(pd.isna(value)) for value in values], dtype=bool)
        if np.any(missing):
            _refuse_missing_flags(missing, positions)
        first = values[int(np.argmax(unknown))]
        raise ValueError(
            f"censored= has an unknown flag {first!r} for {_first_rows(unknown, positions)}; "
            f"{_CENSORED_FORMS}"
        )
    return np.asarray(sides, dtype=np.intp)


def unvalidated_bound_arrays(
    truncation: BoundPair, censored: CensoredRows, n_rows: int
) -> tuple[NDArray, NDArray, NDArray] | None:
    """Shape-check and broadcast the public bounds to ``n_rows``; ``None`` when both are absent.

    Returns ``(truncation lower, truncation upper, censored flags)``, with
    infinite entries for open truncation sides, before any row selection.  The
    bounds and flags are read by :func:`resolve_response_bounds`, on the
    retained rows only, so a row the fit drops may carry any value.
    """
    if truncation is None and censored is None:
        return None
    t_lower, t_upper = _pair(truncation, "truncation")
    return (
        _side_array(t_lower, n_rows, absent=-np.inf, name="truncation lower bound"),
        _side_array(t_upper, n_rows, absent=np.inf, name="truncation upper bound"),
        _censored_flags(censored, n_rows),
    )


def bounds_left_open(arrays: tuple[NDArray, NDArray, NDArray] | None) -> bool:
    """Whether :func:`unvalidated_bound_arrays` leave every row complete, as
    :func:`resolve_response_bounds` would read them: each truncation side open (``None`` or
    infinite) and each flag ``False`` or ``"none"``. An entry it would refuse, such as a
    missing bound or an unknown flag, is not open, so the rows go on to that reader.
    """
    if arrays is None:
        return True
    lower, upper, flags = arrays
    try:
        sides_open = bool(
            np.all(_floats(lower, "truncation lower bound") == -np.inf)
            and np.all(_floats(upper, "truncation upper bound") == np.inf)
        )
    except TypeError:
        return False
    if flags.dtype == np.bool_:
        return sides_open and not np.any(flags)
    return sides_open and all(_label_side(value) == 0 for value in flags.tolist())


def _refuse_rows(mask: NDArray[np.bool_], positions: NDArray, message: str) -> None:
    if np.any(mask):
        first = int(positions[np.flatnonzero(mask)[0]])
        count = int(np.count_nonzero(mask))
        raise ValueError(f"{count} row(s) {message} (first at input row {first})")


def validate_response_bounds(response: NDArray, bounds: ResponseBounds, positions: NDArray) -> None:
    """Check exact values and censoring limits against the *original* windows.

    Call before support clipping: exact values satisfy ``lower < y <= upper``;
    right limits may equal the lower bound and left limits the upper bound.
    ``positions`` names the original input rows, not the selected row numbers.
    This does not replace family support validation of exact realizations.
    Direct family binding and public resolution check every row.
    """
    values = np.asarray(response, dtype=np.float64)
    positions = np.asarray(positions)
    if values.shape != (bounds.n_rows,) or positions.shape != values.shape:
        raise ValueError(
            "response, bounds and input positions must have matching scalar row shapes"
        )
    t_lower, t_upper, side = bounds.lower, bounds.upper, bounds.side
    outside = (values < t_lower) | (values > t_upper) | ((side == 0) & (values == t_lower))
    _refuse_rows(
        outside,
        positions,
        "have a response outside the truncation bounds; an exact response must satisfy "
        "lower < y <= upper",
    )
    _refuse_rows(
        (side != 0) & ~np.isfinite(values),
        positions,
        "are censored but have no finite response; record a censored row's limit as its response",
    )
    _refuse_rows(
        (side == RIGHT_CENSORED) & (values >= t_upper),
        positions,
        "are right-censored at or above their truncation upper bound, so nothing was observed",
    )
    _refuse_rows(
        (side == LEFT_CENSORED) & (values <= t_lower),
        positions,
        "are left-censored at or below their truncation lower bound, so nothing was observed",
    )


def resolve_response_bounds(
    response: NDArray,
    arrays: tuple[NDArray, NDArray, NDArray] | None,
    positions: NDArray,
) -> ResponseBounds | None:
    """Validate retained-row bounds against the response; ``None`` when no row is bounded.

    ``arrays`` are :func:`unvalidated_bound_arrays` already taken at the
    retained ``positions``, which only name rows in error messages.  The
    censoring side is the caller's flag, read here; a censored row's response
    is the limit it was censored at.  A response outside its truncation window, a
    censored row without a finite response, and a censored row that observed
    nothing inside its window are refused.
    """
    if arrays is None:
        return None
    values = np.asarray(response, dtype=np.float64)
    t_lower = _floats(arrays[0], "truncation lower bound")
    t_upper = _floats(arrays[1], "truncation upper bound")
    side = _censored_sides(arrays[2], positions)
    for bound in (t_lower, t_upper):
        _refuse_rows(np.isnan(bound), positions, "have a missing (NaN) bound; use None or inf")
    _refuse_rows(
        ~(t_lower < t_upper), positions, "have a truncation lower bound at or above the upper one"
    )
    bounds = ResponseBounds.from_arrays(t_lower, t_upper, side)
    validate_response_bounds(values, bounds, positions)
    if len(bounds.truncated_rows()) == 0 and len(bounds.censored_rows()) == 0:
        return None
    return bounds


__all__ = [
    "LEFT_CENSORED",
    "RIGHT_CENSORED",
    "CensoredRows",
    "ResponseBounds",
    "bounds_left_open",
    "resolve_response_bounds",
    "unvalidated_bound_arrays",
    "validate_response_bounds",
]
