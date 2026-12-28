"""A stretch end the fit finds: its declaration, and the fit's record of where it landed."""

from __future__ import annotations

import math
import numbers
import uuid
from collections.abc import Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from superglm.features.constraint import ConstraintRules

#: The most a position's criterion may exceed the best's, in units of the dispersion, to be
#: listed as fitting about as well: where a rule ends or a curve has a kink (Hansen, J. Bus.
#: Econ. Stat. 35(2), 2017), and where it jumps (Hansen, Econometrica 68(3), 2000).
CUTOFF, JUMP_CUTOFF = 3.84, 7.35


def _end(x: Any) -> Any:
    """One end of ``within=`` as a plain number or a level; ``None`` for anything else."""
    if not isinstance(x, numbers.Real):
        return x if isinstance(x, Hashable) else None
    if isinstance(x, bool) or not math.isfinite(x):
        return None
    return int(x) if float(x).is_integer() else float(x)


@dataclass(frozen=True, repr=False)
class ChangePoint:
    """
    A position the fit finds, made by :func:`~superglm.change_point`.

    It goes where a rule's or an interaction's stretch ends, where a curve has a jump or a
    kink, or where a ``Piecewise`` line has a break.
    Those of one term that hold the same object share one position. It equals its
    own copies and nothing else, and carries no fitted value: the fitted model
    holds the position.
    """

    within: tuple[Any, Any] | None = field(default=None, compare=False)
    # Which declaration this is: a copy or a pickle of one keeps its key.
    _key: str = field(default_factory=lambda: uuid.uuid4().hex, init=False)

    def __post_init__(self) -> None:
        if self.within is None:
            return
        two = isinstance(self.within, tuple | list) and len(self.within) == 2
        ends = tuple(map(_end, self.within)) if two else ()
        if not ends or None in ends:
            raise ValueError(
                "within= takes two ends, each a finite number or a level, as in "
                f"change_point(within=(30, 60)); got {self.within!r}"
            )
        object.__setattr__(self, "within", ends)
        if ends[0] == ends[1]:
            raise ValueError(
                f"{self!r} starts and ends at the same point, which leaves nothing to search; "
                "give two different ends"
            )

    def __repr__(self) -> str:
        return "change_point(" + ("" if self.within is None else f"within={self.within!r}") + ")"


def change_point(within: tuple[Any, Any] | None = None) -> ChangePoint:
    """
    A position the fit finds: the end of a rule's or an interaction's stretch, a jump, a kink
    or a break.

    The fit tries the term's interior knots and the two ends of its range, or an
    ordered term's levels, and keeps the one it chooses;
    ``model.change_point(turn)`` reads it. A kink and the end of an interaction are tried at
    the interior knots, or levels, and a jump at the column's values, less the lowest; above
    256 values, at the lowest of each of 256 bins. A break of a ``Piecewise`` line is tried
    at the column's values between the breaks beside it, or at weighted quantiles of them
    where those are too many.

    Parameters
    ----------
    within : tuple, optional
        The two ends of the range to search, both included: numbers on a
        spline, levels on an ordered term. The whole term when left out.

    Returns
    -------
    ChangePoint
        One position. Use the same object in two rules to end both there.

    Examples
    --------
    >>> import superglm as sg
    >>> C = sg.Constraint.fit
    >>> turn = sg.change_point(within=(30, 60))
    >>> C.decreasing.below(turn) & C.increasing.above(turn)  # doctest: +SKIP
    """
    return ChangePoint(within)


type Status = Literal["waiting", "placed", "found", "not_found", "not_searched"]
type Measure = Literal["deviance", "log_likelihood"]

# Whether each status carries a position, and whether it carries a report.
_CARRIES: dict[Status, tuple[bool, bool]] = {
    "waiting": (False, False),
    "placed": (True, False),
    "found": (True, True),
    "not_found": (False, True),
    "not_searched": (False, False),
}
#: The moves of a ``Placement``.
PLACEMENT_MOVES: frozenset[tuple[Status, Status]] = frozenset(
    {
        ("waiting", "placed"),  # the search has chosen, and publishes that fit next
        ("placed", "found"),  # the chosen fit is the fit
        ("waiting", "not_found"),  # searched, and no position could be fitted
        ("waiting", "not_searched"),  # the fit holds no fit-time rule (``fit_path``)
    }
)


@dataclass(frozen=True)
class Placement:
    """Where one change point stands in one fit: a status, and what that status carries.

    ``position`` is a value of the input, or a level of an ordered term.
    ``report`` describes the search and names the same position, or none.
    """

    status: Status
    position: Any = None
    report: FoundChangePoint | None = None

    def __post_init__(self) -> None:
        position, report = self.position, self.report
        if (position is not None, report is not None) != _CARRIES[self.status]:
            raise ValueError(
                f"a change point that is {self.status!r} cannot hold position {position!r} "
                f"with report {report!r}"
            )
        if isinstance(position, numbers.Real) and not math.isfinite(position):
            raise ValueError(f"a change point's position must be finite, got {position!r}")
        if report is not None and report.position != position:
            raise ValueError(
                f"a change point at {position!r} cannot hold a report of {report.position!r}"
            )


class Reference(NamedTuple):
    """The positions that fit best of all, and the criterion there, before any scaling."""

    positions: Mapping[ChangePoint, Any]
    criterion: float


class HeldLevel(NamedTuple):
    """The range a curve is held level on, where the rules ``said`` less or found no position.

    ``held`` names that range in the term's own words, and ``reason`` is why.
    """

    lo: float
    hi: float
    said: str
    held: str
    reason: str


class BetterEnd(NamedTuple):
    """The end of the range, left out by ``within=``, where a change point fits better.

    ``by`` is how far the criterion falls there, and ``throughout`` what the curve then does.
    """

    position: Any
    by: float
    throughout: str | None


class Wording(NamedTuple):
    """The words for the stronger rule of a change point placed by its longest stretch.

    What it asks of the curve, what that makes of its stretch, what the curve
    is allowed there without it, and the shortest stretch searched. No
    ``requirement`` where one of the positions searched asks nothing, no
    ``shortest`` where the fit uses a longer one, and no ``alternative`` where an
    interaction ends there too.
    """

    requirement: str | None
    kind: str
    alternative: str | None
    shortest: str | None = None


@dataclass(frozen=True)
class FoundChangePoint:
    """
    Where a fit put a change point, and how the other positions compare.

    ``model.change_point(turn)`` reads it, and a summary prints its
    ``sentences``. A position is a value of the input, or the level of an
    ordered term. A fit's criterion is its deviance plus its smoothing penalty;
    a SuperLSS fit has minus twice its log-likelihood for its deviance. The
    positions that fit about as well describe the search, with no claim of
    coverage.

    Attributes
    ----------
    point : ChangePoint
        The change point declared.
    terms : tuple
        The terms that use it; a SuperLSS term carries its parameter's name, as
        in ``"mean:x"``.
    position : float or str or None
        Where it landed; ``None`` when no position could be fitted.
    rules : str
        The rules that end at it, at that position; as declared without one. Then
        ``"a jump"``, ``"a kink"`` or ``"a break"`` where the curve has one at it, or
        ``"a stretch in"`` the interaction that ends at it.
    chosen_by : {"best_fit", "longest_stretch"} or None
        Why that position. Where the rule on one side implies the rule on the
        other, the best fit cannot place the point, and the longest stretch of
        the stronger rule that fits about as well does.
    candidates : tuple
        The positions searched, lowest first, with every other change point
        where it was found.
    state : tuple of str
        How the fit at each ended: ``"converged"``, ``"not_converged"`` (it
        meets the rules, and stopped short), or ``"failed"`` (it does not).
    criterion : tuple of (float or None)
        Each one's criterion above the best of all, in units of the
        dispersion; ``None`` for a fit that failed.
    deviance : tuple of (float or None)
        Each one's deviance, or minus twice its log-likelihood (``measure``);
        ``None`` for a fit that failed.
    cutoff : float
        The most ``criterion`` may be for a position to fit about as well: 7.35 for
        a jump, and 3.84 for a kink, a break or the end of a rule.
    about_as_well : tuple
        The candidates within it.
    reference : Reference or None
        The positions that fit best of all, and the criterion there.
    dispersion : float
        The dispersion of the fit without the rules that end at change points.
    scaled : bool
        Whether ``criterion`` is in its units; it is not when it is zero.
    cost : float or None
        What the stronger rule costs, in the same units: the criterion at
        ``position`` above that with the rule given no stretch and the other
        side's in its place. With ``no_stretch``, the cost of the shortest
        stretch searched. ``None`` for a change point placed by best fit, or
        when either could not be fitted.
    no_stretch : bool
        Whether the position leaves the stronger rule no stretch, every one
        of them costing too much: a knee at the end of the range.
    located : bool or None
        False when several positions were searched and all fit about as well.
    tied : tuple
        The candidates that fit equally well, to the fit's tolerance, when
        the position is one of several; it is the lowest.
    at_end : {"lowest", "highest"} or None
        Whether the position is the first or the last of all those searched.
    better_end : BetterEnd or None
        The end of the range, where ``within=`` leaves it out and a change
        point placed by best fit would fit better by more than ``cutoff``.
    range_end : bool
        Whether it is an end of the term's range.
    throughout : str or None
        What the curve then does on all of that range, as ``"rises"``.
    outside : tuple of two tuples
        The positions ``within=`` left out: those below it, and those above.
    changes_nothing : bool
        Whether the fit without the rules already meets them.
    held_level : HeldLevel or None
        The range the curve is held level on, where it is more than the rule
        says, or where no position could be fitted and every one holds it.
    left_out : tuple
        The positions that could not be placed together, each with why.
    unplaced : tuple
        The positions of this change point that could not be placed with any
        of the others', each with why.
    combinations : int
        How many combinations of positions were fitted.
    possible : int or None
        Total number of candidate combinations across all blocks; exceeds
        ``combinations`` when the search evaluates a subset. ``None`` on a
        saved model without this field.
    others : mapping
        Every other change point of the model, and where it was found.
    edited_after_fit : bool
        Whether the model was repaired or edited after the search.
    figures : int or None
        How many significant figures a position is printed with; ``None`` for
        levels.
    places : tuple of float
        Where each candidate is on the axis of the term's curve.
    wording : Wording or None
        The words for the stronger rule of a change point placed by its
        longest stretch.
    measure : {"deviance", "log_likelihood"}
        What the fits are compared on, beside their smoothing penalty.
    """

    point: ChangePoint
    terms: tuple
    rules: str
    candidates: tuple
    state: tuple[str, ...]
    criterion: tuple[float | None, ...]
    deviance: tuple[float | None, ...]
    dispersion: float
    scaled: bool
    left_out: tuple
    combinations: int
    position: Any = None
    chosen_by: Literal["best_fit", "longest_stretch"] | None = None
    about_as_well: tuple = ()
    reference: Reference | None = None
    cost: float | None = None
    no_stretch: bool = False
    located: bool | None = None
    tied: tuple = ()
    at_end: Literal["lowest", "highest"] | None = None
    better_end: BetterEnd | None = None
    range_end: bool = False
    throughout: str | None = None
    changes_nothing: bool = False
    held_level: HeldLevel | None = None
    others: Mapping[ChangePoint, Any] = field(default_factory=dict)
    cutoff: float = CUTOFF
    outside: tuple[tuple, tuple] = ((), ())
    unplaced: tuple = ()
    edited_after_fit: bool = False
    figures: int | None = None
    places: tuple[float, ...] = ()
    wording: Wording | None = field(default=None, repr=False)
    measure: Measure = "deviance"
    possible: int | None = None

    def shown(self, position: Any) -> Any:
        """``position`` rounded for reading, or a level as it is."""
        return position if self.figures is None else float(f"{position:.{self.figures}g}")

    def place(self, position: Any) -> float:
        """Where ``position``, one of the candidates, is on the axis of the term's curve."""
        return self.places[self.candidates.index(position)]

    @property
    def sentences(self) -> tuple[str, ...]:
        """What a summary prints of it, a sentence at a time."""
        from superglm.features._change_point_text import sentences

        return tuple(sentences(self))

    def to_frame(self) -> pd.DataFrame:
        """One row per position searched: how its fit ended, and how it compares."""
        import pandas as pd

        near = [position in self.about_as_well for position in self.candidates]
        return pd.DataFrame(
            {
                "position": list(self.candidates),
                "state": list(self.state),
                "criterion": np.array(self.criterion, dtype=np.float64),
                "deviance": np.array(self.deviance, dtype=np.float64),
                "about_as_well": near,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """The report as JSON holds it, with what a chart of the search draws."""
        from superglm.features.constraint import _fmt

        def label(position: Any) -> str | None:
            if position is None:
                return None
            return str(position) if self.figures is None else _fmt(self.shown(position))

        def at(positions: Mapping[ChangePoint, Any]) -> list[dict[str, Any]]:
            return [{"key": p._key, "position": _json(x)} for p, x in positions.items()]

        best, wide = self.reference, self.held_level
        likelihood = self.measure == "log_likelihood"
        return {
            "key": self.point._key,
            "within": None if self.point.within is None else list(map(_json, self.point.within)),
            "terms": list(map(str, self.terms)),
            "found": self.position is not None,
            "reason": None if self.position is not None else "no position could be fitted",
            "position": _json(self.position),
            "label": label(self.position),
            "rules": self.rules,
            "chosen_by": self.chosen_by,
            "cutoff": self.cutoff,
            "dispersion": _json(self.dispersion),
            "scaled": self.scaled,
            "criterion_kind": "-2 penalised log-likelihood"
            if likelihood
            else "deviance plus smoothing penalty",
            "deviance_kind": "-2 log-likelihood" if likelihood else "deviance",
            "reference": None
            if best is None
            else {"criterion": _json(best.criterion), "positions": at(best.positions)},
            "cost": _json(self.cost),
            "no_stretch": self.no_stretch,
            "located": self.located,
            "tied": list(map(_json, self.tied)),
            "at_end": self.at_end,
            "better_end": None
            if self.better_end is None
            else {"position": _json(self.better_end.position), "by": _json(self.better_end.by)},
            "range_end": self.range_end,
            "outside": [list(map(_json, side)) for side in self.outside],
            "changes_nothing": self.changes_nothing,
            "held_level": None if wide is None else wide._asdict(),
            "left_out": [{"positions": at(x), "reason": why} for x, why in self.left_out],
            "combinations": self.combinations,
            "possible": self.possible,
            "others": at(self.others),
            "edited_after_fit": self.edited_after_fit,
            "positions": [
                {
                    "position": _json(position),
                    "label": label(position),
                    "place": _json(place),
                    "state": state,
                    "criterion": _json(criterion),
                    "deviance": _json(deviance),
                    "about_as_well": None if state == "failed" else position in self.about_as_well,
                }
                for position, place, state, criterion, deviance in zip(
                    self.candidates,
                    self.places,
                    self.state,
                    self.criterion,
                    self.deviance,
                    strict=True,
                )
            ],
            "sentences": list(self.sentences),
        }


def _json(x: Any) -> Any:
    """``x`` as JSON holds it: a number that is finite, a string, or None."""
    if x is None or isinstance(x, str):
        return x
    if not isinstance(x, numbers.Real):
        return str(x)
    if not math.isfinite(x):
        return None
    return int(x) if isinstance(x, numbers.Integral) else float(x)


class Found(NamedTuple):
    """What a fit found of its change points, and a term's rules with each at its position."""

    reports: Mapping[ChangePoint, FoundChangePoint]
    rules: ConstraintRules


class Placements:
    """Where each change point of one fit stands. A fit attempt owns one, published with it."""

    def __init__(self, points: Iterable[ChangePoint]) -> None:
        self._at = {point: Placement("waiting") for point in points}

    def __iter__(self) -> Iterator[ChangePoint]:
        return iter(self._at)

    def __getitem__(self, point: ChangePoint) -> Placement:
        return self._at[point]

    def move(self, point: ChangePoint, to: Placement) -> None:
        """Move ``point`` to ``to``, the only way a placement changes (``PLACEMENT_MOVES``)."""
        before = self._at[point].status
        if (before, to.status) not in PLACEMENT_MOVES:
            raise ValueError(f"a change point cannot move from {before!r} to {to.status!r}")
        self._at[point] = to

    @property
    def positions(self) -> dict[ChangePoint, Any]:
        """The position of every change point that has one."""
        return {point: at.position for point, at in self._at.items() if at.position is not None}

    def read(self, rules: ConstraintRules) -> ConstraintRules:
        """A term's ``rules`` as this fit holds them, with each position as it prints.

        A rule no position could be fitted for is left out. One that nothing
        searched for is as declared.
        """
        shown = {}
        for point, at in self._at.items():
            if at.report is None:
                shown[point] = point
            elif at.position is not None:
                shown[point] = at.report.shown(at.position)
        return rules.at(shown)

    @property
    def reports(self) -> tuple[FoundChangePoint, ...]:
        """The report of every change point searched for, in order of declaration."""
        return tuple(at.report for at in self._at.values() if at.report is not None)


__all__ = [
    "CUTOFF",
    "BetterEnd",
    "ChangePoint",
    "FoundChangePoint",
    "HeldLevel",
    "Placement",
    "Placements",
    "Reference",
    "Wording",
    "change_point",
]
