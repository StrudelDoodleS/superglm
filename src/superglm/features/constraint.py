"""Shape-constraint specifications attached to a feature."""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from superglm.features.change_point import ChangePoint, Placements, change_point

if TYPE_CHECKING:
    from superglm._link_display import DisplayTransform

# The values ``ConstraintSpec`` takes; spline construction validates against them.
CONSTRAINT_MODES = ("fit", "postfit")
CONSTRAINT_KINDS = ("increasing", "decreasing", "convex", "concave")
# The rules that relate an interaction's two inputs, which a term has no form of.
DIFFERENCES_KINDS = ("increasing_differences", "decreasing_differences")
# Every rule a fit-time combination may hold.
RULE_KINDS = CONSTRAINT_KINDS + ("flat", "cap", "max_step", "anchor") + DIFFERENCES_KINDS

_DIRECTION_KINDS = ("increasing", "decreasing")
_CURVATURE_KINDS = ("convex", "concave")
_STRETCH_KINDS = _DIRECTION_KINDS + _CURVATURE_KINDS + ("flat", "max_step")
_FIT_TIME_ONLY = (
    "{what} is fit-time only: write it with Constraint.fit, because Constraint.postfit "
    "repairs one monotone or curvature shape after the fit and cannot combine rules"
)
# NEON: What a rule's numbers must be, by the number that means no effect on the fit's link.
_NEEDS = {
    ("cap", 1.0): "bounds above 0 that contain 1, such as cap(0.8, 1.25)",
    ("cap", 0.0): "bounds that contain 0, such as cap(-2, 3)",
    ("max_step", 1.0): "a step down below 1, such as max_step(1.5, 0.5)",
    ("anchor", 1.0): "a value above 0",
}
_REACH = ".with_interactions"
_ANCHOR_REACH = f"an anchor holds a continuous spline's main effect only. Drop {_REACH}"
# A rule's stretch end as declared: a number, a band label, or a position the fit finds.
type End = float | str | ChangePoint


def _fmt(x: End | None) -> str:
    if not isinstance(x, numbers.Real):  # an open side, a level's label or a change point
        return repr(x)
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def names_level(end: Any) -> bool:
    """Whether a stretch end is the label of a level: a text or a date, and not a number."""
    return end is not None and not isinstance(end, numbers.Real | ChangePoint)


def _check_end(x: Any) -> None:
    if names_level(x):
        refused = not isinstance(x, Hashable) or isinstance(x, np.bool_)
    else:
        refused = x is not None and (isinstance(x, bool) or not math.isfinite(x))
    if refused:
        raise ValueError(f"a stretch end must be a finite number or a band label, got {x!r}")


@dataclass(frozen=True, repr=False)
class ConstraintSpec:
    """
    A single shape rule: when it is applied, and what it requires.

    ``lo`` and ``hi`` bound the stretch of the feature the rule applies to
    (``None`` is unbounded; an end is a number, an ordered-categorical band
    label, or a :class:`ChangePoint` the fit finds). ``bounds`` carries the two
    numbers of a ``cap`` (lo, hi; ``None`` is open) or a ``max_step`` (up, down), and ``per`` the
    distance a ``max_step`` is for, ``None`` for one step between levels.
    ``against`` is what a ``cap`` is measured from in place of no effect.
    ``at`` and ``value`` are the input an ``anchor`` holds and the number shown there, measured
    as a spline's ``cap`` is.
    NEON: ``link`` is the name of the link the numbers are read on, set as the model is built.
    ``interactions`` says the rule holds for the term together with every
    interaction that contains it, at every value of the other inputs, where a
    plain rule holds for the term alone. Rules join with ``&`` into
    :class:`ConstraintRules`.
    """

    mode: Literal["fit", "postfit"]
    kind: Literal[
        "increasing",
        "decreasing",
        "convex",
        "concave",
        "flat",
        "cap",
        "max_step",
        "anchor",
        "increasing_differences",
        "decreasing_differences",
    ]
    lo: End | None = None
    hi: End | None = None
    bounds: tuple[Any, Any] | None = None
    interactions: bool = False
    per: float | None = None
    against: Any = None  # a ``given_curve.Given``
    at: float | None = None
    value: float | None = None
    link: str | None = field(default=None, compare=False)

    @property
    def with_interactions(self) -> ConstraintSpec:
        """The same rule, held for the term together with its interactions."""
        if self.kind == "anchor":
            raise ValueError(_ANCHOR_REACH)
        if self.mode != "fit":
            raise ValueError(
                f"{_REACH} is fit-time only: write it with Constraint.fit. Constraint.postfit "
                "repairs a main-effect curve after the fit and cannot move an interaction"
            )
        if self.against is not None and self.against.label == "table":
            raise ValueError(
                f"{self._text()}: a table does not say what the curve is at each value of the "
                f"other inputs; give against= a fitted model, or drop {_REACH}"
            )
        return replace(self, interactions=True)

    @property
    def stretch(self) -> tuple[End | None, End | None]:
        return (self.lo, self.hi)

    @property
    def _shown(self) -> DisplayTransform:
        """NEON: How the term is shown on the rule's link; as on a log link until it has one."""
        from superglm._link_display import transform_named

        return transform_named(self.link or "log")

    def _fits(self, no_effect: float) -> bool:
        """NEON: Whether the numbers can be factors (``no_effect`` 1) or amounts added (0)."""
        least, most_down = (0.0, 1.0) if no_effect else (-math.inf, math.inf)
        if self.kind == "cap":
            lo, hi = cast(tuple, self.bounds)
            floor = lo is None or least < lo <= no_effect
            return floor and (hi is None or no_effect <= hi < math.inf)
        if self.kind == "max_step":
            return cast(tuple, self.bounds)[1] < most_down
        return self.kind != "anchor" or cast(float, self.value) > least

    def on(self, link: str) -> ConstraintSpec:
        """NEON: The rule with its numbers read on the link of this name (``link_name``), refused
        where they have no meaning there."""
        rule = replace(self, link=link)
        shown = rule._shown
        if not rule._fits(shown.no_effect):
            needs = _NEEDS[self.kind, shown.no_effect]
            raise ValueError(
                f"NEON: {self.describe()} is read here as {shown.number}; give {needs}, or drop it"
            )
        return rule

    def _on_predictor(self, shown: Any) -> Any:
        """NEON: Shown numbers as changes of the linear predictor: a factor's logarithm, or the
        amount itself."""
        return shown if self._shown.kind == "additive" else np.log(shown)

    @property
    def _slope(self) -> tuple[float, float]:
        """NEON: The least and the most a ``max_step`` lets the linear predictor change per unit of
        the input, or without ``per`` from one level to the next."""
        up, down = cast(tuple, self.bounds)
        per = 1.0 if self.per is None else self.per
        if self._shown.kind == "additive":
            return -down / per, up / per
        if self.per is None:
            return self._on_predictor(1.0 - down), self._on_predictor(1.0 + up)
        return math.log1p(-down) / per, math.log1p(up) / per

    @property
    def _predictor_bounds(self) -> NDArray[np.float64]:
        """NEON: A cap's floor and ceiling on the linear predictor, infinite at an open side."""
        ends = zip(cast(tuple, self.bounds), (-np.inf, np.inf), strict=True)
        return np.array([away if x is None else self._on_predictor(x) for x, away in ends])

    @property
    def change_points(self) -> tuple[ChangePoint, ...]:
        """The change points the rule's stretch ends at."""
        return tuple(end for end in self.stretch if isinstance(end, ChangePoint))

    @property
    def _widest(self) -> tuple[Any, Any]:
        """Return the stretch with each change point replaced by the outer end of its ``within=`` range, or None."""
        ends = (
            (end.within and end.within[side]) if isinstance(end, ChangePoint) else end
            for side, end in enumerate(self.stretch)
        )
        return cast(tuple[Any, Any], tuple(ends))

    def _with_stretch(self, lo: End | None, hi: End | None) -> ConstraintSpec:
        if self.mode != "fit":
            raise ValueError(_FIT_TIME_ONLY.format(what="a stretch"))
        if self.kind in DIFFERENCES_KINDS:
            raise ValueError(
                f"{self.kind} relates two inputs and takes no stretch; put the interaction on one, "
                "as in interaction(age.below(30), other, constraint=...)"
            )
        if self.kind == "anchor":
            raise ValueError(f"{self.describe()} holds one point and takes no stretch")
        if self.kind not in _STRETCH_KINDS:
            raise ValueError(f"{self.describe()} applies to the whole curve and takes no stretch")
        if self.stretch != (None, None):
            raise ValueError(f"{self.describe()} already has a stretch; give one stretch per rule")
        for end in (lo, hi):
            if not isinstance(end, ChangePoint):
                _check_end(end)
        if lo is not None and hi is not None and lo == hi:
            raise ValueError(
                f"within({_fmt(lo)}, {_fmt(hi)}) starts and ends at the same point, which "
                "leaves no stretch; give two different ends"
            )
        stretched = replace(self, lo=lo, hi=hi)
        if self.kind == "max_step" and stretched.change_points:
            raise ValueError(
                f"{stretched._text()}: a max_step limit cannot end at a change point yet; type "
                "the position, or drop the stretch to limit the whole curve"
            )
        return stretched

    def below(self, x: End) -> ConstraintSpec:
        """Apply the rule up to ``x`` only."""
        return self._with_stretch(None, x)

    def above(self, x: End) -> ConstraintSpec:
        """Apply the rule from ``x`` upward only."""
        return self._with_stretch(x, None)

    def within(self, a: End, b: End) -> ConstraintSpec:
        """Apply the rule between ``a`` and ``b`` only."""
        return self._with_stretch(a, b)

    def describe(self) -> str:
        return self._text() + (_REACH if self.interactions else "")

    def _text(self) -> str:
        """The rule as written, without its reach."""
        if self.kind == "anchor":
            return f"anchor(at={_fmt(self.at)}, value={_fmt(self.value)})"
        if self.kind not in ("cap", "max_step"):
            return self.kind + self._stretch_text()
        up, down = self.bounds if self.bounds is not None else (None, None)
        both = _fmt(up) if self.kind == "max_step" and up == down else f"{_fmt(up)}, {_fmt(down)}"
        return f"{self.kind}({both}{self._per_text()}{self._against_text()}){self._stretch_text()}"

    def _against_text(self) -> str:
        return "" if self.against is None else f", against={self.against.label}"

    def _per_text(self) -> str:
        return "" if self.per is None else f", per={_fmt(self.per)}"

    def _stretch_text(self) -> str:
        if self.lo is None:
            return "" if self.hi is None else f".below({_fmt(self.hi)})"
        if self.hi is None:
            return f".above({_fmt(self.lo)})"
        return f".within({_fmt(self.lo)}, {_fmt(self.hi)})"

    def __repr__(self) -> str:
        return f"Constraint.{self.mode}.{self.describe()}"

    def __and__(self, other: ConstraintSpec | ConstraintRules) -> ConstraintRules:
        return ConstraintRules((self,)) & other


@dataclass(frozen=True, repr=False)
class ConstraintRules:
    """An ordered set of fit-time shape rules, built with ``&``.

    Examples
    --------
    >>> from superglm import Constraint
    >>> C = Constraint.fit
    >>> C.increasing & C.concave & C.cap(0.6, 1.8)
    Constraint.fit.increasing & Constraint.fit.concave & Constraint.fit.cap(0.6, 1.8)
    """

    rules: tuple[ConstraintSpec, ...] = ()

    def __post_init__(self) -> None:
        if len(self.rules) > 1 and any(r.mode != "fit" for r in self.rules):
            raise ValueError(_FIT_TIME_ONLY.format(what="combining rules with &"))

    def __iter__(self) -> Iterator[ConstraintSpec]:
        return iter(self.rules)

    def __len__(self) -> int:
        return len(self.rules)

    def __and__(self, other: ConstraintSpec | ConstraintRules) -> ConstraintRules:
        if isinstance(other, ConstraintSpec):
            return ConstraintRules(self.rules + (other,))
        if isinstance(other, ConstraintRules):
            return ConstraintRules(self.rules + other.rules)
        return NotImplemented

    @property
    def with_interactions(self) -> ConstraintRules:
        """The same rules, each held for the term together with its interactions."""
        return ConstraintRules(tuple(r.with_interactions for r in self.rules))

    @property
    def reaches_interactions(self) -> bool:
        """Whether the rules hold for the term together with its interactions."""
        return bool(self.rules) and all(r.interactions for r in self.rules)

    @property
    def change_points(self) -> tuple[ChangePoint, ...]:
        """The change points the rules end at, in order of first use."""
        return tuple(dict.fromkeys(point for r in self.rules for point in r.change_points))

    @property
    def against(self) -> bool:
        """Whether a cap among the rules is against a given curve."""
        return any(rule.against is not None for rule in self.rules)

    @property
    def hold_from_below(self) -> bool:
        """Whether a rule stops the term's effect running down: a ceiling alone does not."""
        return any(r.kind != "cap" or cast(tuple, r.bounds)[0] is not None for r in self.rules)

    def at(self, positions: Mapping[ChangePoint, End]) -> ConstraintRules:
        """The rules in the order written, with each change point at its position.

        A rule that ends at one with no position is left out.
        """

        def place(x: End | None) -> End | None:
            return positions[x] if isinstance(x, ChangePoint) else x

        return ConstraintRules(
            tuple(
                replace(r, lo=place(r.lo), hi=place(r.hi)) if r.change_points else r
                for r in self.rules
                if all(point in positions for point in r.change_points)
            )
        )

    def placed(
        self, positions: Mapping[ChangePoint, float | str]
    ) -> tuple[ConstraintRules, ConstraintRules]:
        """The rules that end at no change point, then those whose change points are placed."""
        typed = tuple(r for r in self.rules if not r.change_points)
        found = tuple(r for r in self.rules if r.change_points)
        return ConstraintRules(typed), ConstraintRules(found).at(positions)

    def on(self, link: str) -> ConstraintRules:
        """NEON: The rules, each with its numbers read on the link of this name."""
        return ConstraintRules(tuple(r.on(link) for r in self.rules))

    def describe(self) -> str:
        """Format the combined rules as a human-readable ``&``-joined string."""
        return " & ".join(r.describe() for r in self.rules)

    def __repr__(self) -> str:
        return " & ".join(repr(r) for r in self.rules)

    def _alone(self) -> ConstraintRules:
        """The same rules without their reach."""
        return ConstraintRules(tuple(replace(r, interactions=False) for r in self.rules))

    def _split(self, kinds: frozenset[str]) -> tuple[ConstraintRules, ConstraintRules]:
        """The rules whose kind is in ``kinds``, then the rest."""
        chosen = tuple(r for r in self.rules if r.kind in kinds)
        rest = tuple(r for r in self.rules if r.kind not in kinds)
        return ConstraintRules(chosen), ConstraintRules(rest)

    def _resolve(self, position: Callable[[float | str], float]) -> ConstraintRules:
        """Replace every typed stretch end by ``position(end)``, then re-check the rules."""

        def place(x: End | None) -> float | ChangePoint | None:
            return x if x is None or isinstance(x, ChangePoint) else position(x)

        resolved = ConstraintRules(
            tuple(replace(r, lo=place(r.lo), hi=place(r.hi)) for r in self.rules)
        )
        resolved.validate()
        resolved.validate_stretches()
        return resolved

    def validate(self) -> None:
        """Refuse rule sets that contradict themselves or cannot be fitted.

        Stretch ends are not compared here: a numeric end may be a band label of an
        ordered term, whose order is its declared one. :meth:`validate_stretches` compares
        them once the term has placed them on its axis.
        """
        for r in self.rules:
            self._validate_one(r)
        for kind, remedy in (("cap", ""), ("max_step", ", or give each a stretch of its own")):
            same = [r for r in self.rules if r.kind == kind]
            if len(same) > 1 and any(r.stretch == (None, None) for r in same):
                raise ValueError(
                    f"give at most one {kind} rule per term; merge them into one{remedy}"
                )
        if any(r.interactions for r in self.rules) and not self.reaches_interactions:
            if any(r.kind == "anchor" for r in self.rules):
                raise ValueError(f"{self.describe()}: {_ANCHOR_REACH}")
            raise ValueError(
                f"{self.describe()} gives {_REACH} to some of this term's rules and not to "
                "others; a term's rules reach its interactions together or not at all. Write "
                f"({self._alone().describe()}){_REACH}, or drop {_REACH}"
            )

    def validate_stretches(self) -> None:
        """Refuse reversed stretches and stretches that overlap, once their ends are placed.

        A stretch whose end is a band label is skipped: an ordered term compares
        those in level order before it places them. So is one that ends at a
        change point, which has no position yet.
        """
        placed = [
            r for r in self.rules if not (r.change_points or any(map(names_level, r.stretch)))
        ]
        for r in placed:
            lo, hi = cast(tuple[float | None, float | None], r.stretch)
            if lo is not None and hi is not None and not lo < hi:
                raise ValueError(
                    f"{r.describe()} needs lo < hi; swap the ends or use a single below/above"
                )
        for group in (_DIRECTION_KINDS, _CURVATURE_KINDS, ("flat",), ("max_step",)):
            members = [r for r in placed if r.kind in group]
            for i, a in enumerate(members):
                for b in members[i + 1 :]:
                    self._refuse_overlap(a, b)

    @staticmethod
    def _validate_one(r: ConstraintSpec) -> None:
        if r.kind in DIFFERENCES_KINDS:
            raise ValueError(
                f"{r.describe()} is a rule for an interaction, not for one term: "
                f"interaction(a, b, constraint=Constraint.fit.{r._text()})"
            )
        if r.mode != "fit" and (r.kind not in CONSTRAINT_KINDS or r.stretch != (None, None)):
            raise ValueError(_FIT_TIME_ONLY.format(what=r.describe()))
        if r.kind == "flat" and r.stretch == (None, None):
            raise ValueError(
                "a flat rule needs a stretch such as Constraint.fit.flat.within(25, 40); "
                "a term with no effect should be removed"
            )

    @staticmethod
    def _refuse_overlap(a: ConstraintSpec, b: ConstraintSpec) -> None:
        start = max(-math.inf if r.lo is None else cast(float, r.lo) for r in (a, b))
        stop = min(math.inf if r.hi is None else cast(float, r.hi) for r in (a, b))
        if start < stop:
            raise ValueError(
                f"{a.describe()} and {b.describe()} both apply on [{_fmt(start)}, {_fmt(stop)}]; "
                "give them stretches that do not overlap"
            )


def _anchor(*, at: float, value: float) -> ConstraintSpec:
    """NEON: Hold the number a continuous spline shows at the input ``at`` to ``value``.

    ``value`` is a factor on a log link, an odds ratio on a logit link and an amount added on any
    other, measured as a ``cap``'s bounds are, from the curve's average over the training rows on
    the link's scale. It fixes the term's main effect at that point, inside the training range, and
    not the prediction there, which the intercept and the other terms still move.
    """
    for name, number in (("at", at), ("value", value)):
        if (
            not isinstance(number, numbers.Real)
            or isinstance(number, bool | np.bool_)
            or not math.isfinite(number)
        ):
            raise ValueError(f"anchor needs a finite numeric {name}, got {number!r}")
    return ConstraintSpec("fit", "anchor", at=float(at), value=float(value))


def _cap(lo: float | None, hi: float | None, *, against: Any = None) -> ConstraintSpec:
    """NEON: Keep the number a term shows between ``lo`` and ``hi``.

    It is a factor on a log link and an odds ratio on a logit link, with 1 inside the bounds, and the
    amount added on any other, with 0 inside. ``None`` leaves a side open: ``cap(None, 1.5)``.

    ``against`` puts the bounds on the ratio to another curve, or on the difference from it. It is a
    fitted ``SuperGLM`` or ``SuperLSS``, whose term of the same name shows the same kind of number,
    or a table (a dict or a pandas Series) from values, bands or levels to such numbers. Both are
    measured from one reference on the rows fitted: a spline's average, a factor's base level. On an
    interaction it is a model with an interaction of the same two terms or a table by level pairs.
    """
    if lo is None and hi is None:
        raise ValueError("cap(None, None) bounds nothing; give a floor, a ceiling or both")
    if lo is not None and hi is not None and not lo < hi:
        raise ValueError(f"a cap needs lo < hi, got cap({_fmt(lo)}, {_fmt(hi)})")
    low, high = (None if side is None else float(side) for side in (lo, hi))
    rule = ConstraintSpec("fit", "cap", bounds=(low, high))
    if not (rule._fits(1.0) or rule._fits(0.0)):
        raise ValueError(
            "NEON: a cap must contain no effect, which is 1 for a factor or an odds ratio (log and "
            f"logit links) and 0 for an amount added (other links), got {rule.describe()}"
        )
    if against is None:
        return rule
    from superglm.features.given_curve import given

    return replace(rule, against=given(against))


def _max_step(up: float, down: float | None = None, *, per: float | None = None) -> ConstraintSpec:
    """NEON: Limit how fast the number a term shows changes: per step between levels, or per distance.

    NEON: On a log or a logit link ``max_step(0.15)`` keeps the ratio of adjacent levels of an
    ordered term inside ``[1 - down, 1 + up]``, with ``down`` below 1. ``max_step(0.02, per=1)`` is
    for a spline too: over any distance ``d`` the number changes by a factor inside
    ``[(1 - down) ** (d / per), (1 + up) ** (d / per)]``. On any other link the limits are amounts:
    adjacent levels at most ``up`` above and ``down`` below each other, and a spline at most
    ``up * d / per`` and ``down * d / per``. ``down`` is ``up`` by default.
    """
    down = up if down is None else down
    if not (0 < up < math.inf and 0 < down < math.inf):
        raise ValueError(
            f"NEON: max_step needs finite up and down above 0, got up={_fmt(up)}, down={_fmt(down)}"
        )
    rule = ConstraintSpec("fit", "max_step", bounds=(float(up), float(down)))
    if per is None:
        return rule
    number = isinstance(per, numbers.Real) and not isinstance(per, bool)
    if not number or not 0 < per < math.inf:
        raise ValueError(
            f"max_step needs per > 0, a distance in the input's own units, got per={per!r}"
        )
    rule = replace(rule, per=float(per))
    if not max(up, down) / rule.per < math.inf:
        raise ValueError(f"per={per!r} is too short a distance for {rule.describe()} to limit")
    return rule


class _ConstraintKindNamespace:
    def __init__(self, mode: Literal["fit", "postfit"]):
        self.increasing = ConstraintSpec(mode=mode, kind="increasing")
        self.decreasing = ConstraintSpec(mode=mode, kind="decreasing")
        self.convex = ConstraintSpec(mode=mode, kind="convex")
        self.concave = ConstraintSpec(mode=mode, kind="concave")


class _FitKindNamespace(_ConstraintKindNamespace):
    def __init__(self) -> None:
        super().__init__("fit")
        self.flat = ConstraintSpec(mode="fit", kind="flat")
        self.cap = _cap
        self.max_step = _max_step
        self.anchor = _anchor
        self.increasing_differences = ConstraintSpec(mode="fit", kind="increasing_differences")
        self.decreasing_differences = ConstraintSpec(mode="fit", kind="decreasing_differences")


class _ConstraintNamespace:
    """NEON: The shape constraints a feature can carry, reached through ``Constraint``.

    ``Constraint.fit`` enforces rules during fitting (``"cr"``, ``"ps"``, ``"bs"`` with
    ``select=False``), ``Constraint.postfit`` repairs after it (also ``"cr_cardinal"``) and ``"ns"``
    takes neither. Both offer ``increasing``, ``decreasing``, ``convex``, ``concave``. ``Constraint.fit`` adds ``flat``,
    ``cap(lo, hi, against=None)``, ``max_step(up, down=None, per=None)`` and ``anchor(at, value)``,
    which hold a factor, an odds ratio (logit link) or an amount added, ``increasing_differences``
    and its opposite (interactions), ``&``, stretches and ``.with_interactions``.
    >>> import superglm as sg
    >>> sg.s("BonusMalus", constraint=sg.Constraint.fit.increasing)  # doctest: +SKIP
    """

    fit = _FitKindNamespace()
    postfit = _ConstraintKindNamespace("postfit")


Constraint = _ConstraintNamespace()


class RuledTerm:
    """A term that states its own fit-time rules: a ``Categorical`` or a ``Piecewise``."""

    # A spec pickled before its class took rules has none.
    _constraint_rules: ConstraintRules = ConstraintRules(())

    @property
    def constraint_rules(self) -> ConstraintRules:
        """The fit-time rules this term carries, or none."""
        return self._constraint_rules

    @property
    def constraint_kind(self) -> str | None:
        """The rules' description, or None without one."""
        return self._constraint_rules.describe() if self._constraint_rules else None

    @property
    def constraint_mode(self) -> str:
        """``"fit"`` with a rule; ``"postfit"``, the unconstrained default, without."""
        return "fit" if self._constraint_rules else "postfit"


def rules_of(spec: Any) -> ConstraintRules:
    """The rules a spline spec carries: those declared, or where its fit typed their ends, those."""
    found = getattr(spec, "_found", None)
    return declared_rules(spec) if found is None else found.rules


def declared_rules(spec: Any) -> ConstraintRules:
    """The rules a spline spec was given, reading current fields then the legacy ones."""
    rules = getattr(spec, "constraint_rules", None)
    if rules:  # a spec saved before collections holds the empty class default
        return rules
    kind = getattr(spec, "constraint_kind", getattr(spec, "monotone", None))
    if kind is None:
        return ConstraintRules(())
    mode = getattr(spec, "constraint_mode", getattr(spec, "monotone_mode", "postfit"))
    return ConstraintRules((ConstraintSpec(mode, kind),))


def read_on_link(specs: Mapping[Any, Any], link: str, parameter: str) -> None:
    """NEON: Give every rule on ``specs`` the link its numbers are read on, before any row is built.

    ``link`` is the name of ``parameter``'s link (``link_name``). The specs are changed in place, an
    ordered term's on its spline; a rule whose numbers have no meaning on the link is refused.
    """
    for name, spec in specs.items():
        try:
            for part in (getattr(spec, "_spline_obj", None), getattr(spec, "_spline", None), spec):
                at = "_constraint_rules" if isinstance(part, RuledTerm) else "constraint_rules"
                if rules := getattr(part, "__dict__", {}).get(at):
                    setattr(part, at, rules.on(link))
            if (found := getattr(spec, "_found", None)) is not None:
                spec._found = found._replace(rules=found.rules.on(link))
        except ValueError as exc:
            kind = "Interaction" if hasattr(spec, "parent_names") else "Feature"
            raise ValueError(f"{kind} {name!r} on the {parameter}: {exc}") from None


def end_data(x: Any, plain: Callable[[Any], Any]) -> Any:
    """A stretch's end or a point's place as plain data, where ``plain`` writes a typed one."""
    if isinstance(x, ChangePoint):
        return {"find": x.within and [plain(side) for side in x.within], "name": x._key}
    return None if x is None else plain(x)


def rules_data(
    spec: Any, plain: Callable[[Any], Any], drawn: Callable[[Any], Any] = lambda rule: rule
) -> dict[str, list[dict[str, Any]]]:
    """The rules, as ``drawn`` gives each, and the points a spec declares, as plain data."""
    rules = []
    for rule in map(drawn, declared_rules(spec)):
        data = {"kind": rule.kind, "lo": end_data(rule.lo, plain), "hi": end_data(rule.hi, plain)}
        extra = {
            "bounds": rule.bounds and list(rule.bounds),
            "per": rule.per,
            "interactions": rule.interactions,
            "against": rule.against and rule.against.label,
        }
        rules.append(data | {key: value for key, value in extra.items() if value})
        if rule.kind == "anchor":
            rules[-1].update(at=rule.at, value=rule.value)
    points = getattr(spec, "_points", ())
    return {
        "rules": rules,
        "points": [{"kind": point.kind, "at": end_data(point.at, plain)} for point in points],
    }


def place_key(end: Any) -> tuple:
    """What tells a place to find from a term's others, in plain data."""
    return end.get("name"), end["find"] and tuple(end["find"])


def read_end(end: Any, places: dict[tuple, ChangePoint]) -> Any:
    """What ``end_data`` wrote; the change points of one name are one, held in ``places``."""
    if not isinstance(end, Mapping):
        return end
    name, within = key = place_key(end)
    found = change_point(within)
    return found if name is None else places.setdefault(key, found)


def read_rule(
    places: dict[tuple, ChangePoint],
    kind: Any,
    lo: Any = None,
    hi: Any = None,
    bounds: Any = (),
    per: Any = None,
    interactions: bool = False,
    at: Any = None,
    value: Any = None,
) -> ConstraintSpec:
    """A fit-time rule from its plain data."""
    if kind == "anchor":
        made = Constraint.fit.anchor(at=at, value=value)
    elif kind == "cap":
        made = Constraint.fit.cap(*bounds)
    elif kind == "max_step":
        made = Constraint.fit.max_step(*bounds, per=per)
    else:
        made = ConstraintSpec("fit", kind)
    if lo is not None or hi is not None:
        made = made.within(read_end(lo, places), read_end(hi, places))
    return made.with_interactions if interactions else made


def read_rules(data: Any) -> tuple[ConstraintRules, list[tuple[str, Any]]]:
    """The rules, and the kind and place of each point, that ``rules_data`` wrote."""
    places: dict[tuple, ChangePoint] = {}
    rules = ConstraintRules(tuple(read_rule(places, **rule) for rule in data["rules"]))
    return rules, [(point["kind"], read_end(point["at"], places)) for point in data["points"]]


def reaches_interactions(spec: Any) -> bool:
    """Whether the term ``spec`` builds holds its rules together with its interactions.

    An ordered term keeps a cap or a step limit on itself and hands its inner
    spline the shape rules only, so the inner spline, which is what an
    interaction reads, also answers for the term that hosts it.
    """
    return rules_of(spec).reaches_interactions or getattr(spec, "_host_reaches", False)


class RuleReach(NamedTuple):
    """What a model's reaching rules hold beyond their own terms.

    ``reaches`` gives, for each term whose rules reach, the interactions that
    contain it. ``held`` gives, for each such interaction, every parent whose
    rules hold it, with those rules.
    """

    reaches: dict[str, tuple[str, ...]]
    held: dict[str, tuple[tuple[str, ConstraintRules], ...]]


def rule_reach(
    specs: Mapping[str, Any],
    interaction_specs: Mapping[str, Any],
    placements: Placements | None = None,
) -> RuleReach:
    """The reach of the rules on ``specs``, the terms a fit was compiled from.

    Those are the rules the fit applied, as its ``placements`` print them.
    """
    reaches: dict[str, tuple[str, ...]] = {}
    held: dict[str, tuple[tuple[str, ConstraintRules], ...]] = {}
    for name, spec in specs.items():
        rules = rules_of(spec) if placements is None else placements.read(declared_rules(spec))
        if not rules.reaches_interactions:
            continue
        for iname, ispec in interaction_specs.items():
            if name in getattr(ispec, "parent_names", ()):
                reaches[name] = (*reaches.get(name, ()), iname)
                held[iname] = (*held.get(iname, ()), (name, rules))
    return RuleReach(reaches, held)


def together_with(interactions: Iterable[str]) -> str:
    """``together with a:b, a:q and a:r``: the interactions a term's rules also hold."""
    *first, last = interactions
    return "together with " + (f"{', '.join(first)} and {last}" if first else last)


def held_with(owners: Iterable[tuple[str, ConstraintRules]], interaction: Any = None) -> str:
    """``held with a: increasing``: whose rules hold an interaction, one clause for each parent.

    ``interaction`` is its spec: a tensor split into a bilinear part and the rest has no
    bilinear part when a parent's flat stretch reaches it, and the line says why.
    """
    clauses = [f"held with {name}: {rules._alone().describe()}" for name, rules in owners]
    margins = getattr(interaction, "_flat_margins", ())
    if margins and interaction._decompose:
        flat = " and ".join(map(str, margins))  # a column's label need not be a string
        clauses.append(f"no bilinear part: the flat stretch of {flat} leaves no line to form it")
    return "; ".join(clauses)


def postfit_token(rules: ConstraintRules) -> str | None:
    """The ``Constraint.postfit`` token that repairs ``rules`` after the fit, or None.

    A post-fit repair projects one whole-curve monotone or curvature shape of one
    main effect. A combination, a stretch, a flat stretch, a cap, a step limit or a
    rule that reaches the term's interactions has no post-fit form.
    """
    only = rules.rules[0] if len(rules) == 1 else None
    if only is None or only.kind not in CONSTRAINT_KINDS or only.stretch != (None, None):
        return None
    if only.interactions:  # a repair moves the main effect alone
        return None
    return f"Constraint.postfit.{only.kind}"


__all__ = ["Constraint", "ConstraintRules", "ConstraintSpec", "RULE_KINDS", "rules_of"]
