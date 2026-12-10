"""Shape-constraint specifications attached to a feature."""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, NamedTuple

# The values ``ConstraintSpec`` takes; spline construction validates against them.
CONSTRAINT_MODES = ("fit", "postfit")
CONSTRAINT_KINDS = ("increasing", "decreasing", "convex", "concave")
# Every rule a fit-time combination may hold: the four shapes plus flat, cap and max_step.
RULE_KINDS = CONSTRAINT_KINDS + ("flat", "cap", "max_step")

_DIRECTION_KINDS = ("increasing", "decreasing")
_CURVATURE_KINDS = ("convex", "concave")
_STRETCH_KINDS = _DIRECTION_KINDS + _CURVATURE_KINDS + ("flat", "max_step")
_FIT_TIME_ONLY = (
    "{what} is fit-time only: write it with Constraint.fit, because Constraint.postfit "
    "repairs one monotone or curvature shape after the fit and cannot combine rules"
)
_REACH = ".with_interactions"


def _fmt(x: float | str) -> str:
    if isinstance(x, str):
        return repr(x)
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def _check_end(x: float | str | None) -> None:
    if x is None or isinstance(x, str):
        return
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x):
        raise ValueError(f"a stretch end must be a finite number or a band label, got {x!r}")


@dataclass(frozen=True, repr=False)
class ConstraintSpec:
    """
    A single shape rule: when it is applied, and what it requires.

    ``lo`` and ``hi`` bound the stretch of the feature the rule applies to
    (``None`` is unbounded; an end is a number or an ordered-categorical band
    label). ``bounds`` carries the two numbers of a ``cap`` (lo, hi) or a
    ``max_step`` (up, down), and ``per`` the distance a ``max_step`` is for,
    ``None`` for one step between levels. ``interactions`` says the rule holds
    for the term together with every interaction that contains it, at every
    value of the other inputs, where a plain rule holds for the term alone.
    Rules join with ``&`` into :class:`ConstraintRules`.
    """

    mode: Literal["fit", "postfit"]
    kind: Literal["increasing", "decreasing", "convex", "concave", "flat", "cap", "max_step"]
    lo: float | str | None = None
    hi: float | str | None = None
    bounds: tuple[float, float] | None = None
    interactions: bool = False
    per: float | None = None

    @property
    def with_interactions(self) -> ConstraintSpec:
        """The same rule, held for the term together with its interactions."""
        if self.mode != "fit":
            raise ValueError(
                f"{_REACH} is fit-time only: write it with Constraint.fit. Constraint.postfit "
                "repairs a main-effect curve after the fit and cannot move an interaction"
            )
        return replace(self, interactions=True)

    @property
    def stretch(self) -> tuple[float | str | None, float | str | None]:
        return (self.lo, self.hi)

    @property
    def _slope(self) -> tuple[float, float]:
        """The least and the most a ``max_step`` lets the log curve change per unit of the input."""
        assert self.bounds is not None and self.per is not None
        up, down = self.bounds
        return math.log1p(-down) / self.per, math.log1p(up) / self.per

    def _with_stretch(self, lo: float | str | None, hi: float | str | None) -> ConstraintSpec:
        if self.mode != "fit":
            raise ValueError(_FIT_TIME_ONLY.format(what="a stretch"))
        if self.kind not in _STRETCH_KINDS:
            raise ValueError(f"{self.describe()} applies to the whole curve and takes no stretch")
        if self.stretch != (None, None):
            raise ValueError(f"{self.describe()} already has a stretch; give one stretch per rule")
        _check_end(lo)
        _check_end(hi)
        if lo is not None and hi is not None and lo == hi:
            raise ValueError(
                f"within({_fmt(lo)}, {_fmt(hi)}) starts and ends at the same point, which "
                "leaves no stretch; give two different ends"
            )
        return replace(self, lo=lo, hi=hi)

    def below(self, x: float | str) -> ConstraintSpec:
        """Apply the rule up to ``x`` only."""
        return self._with_stretch(None, x)

    def above(self, x: float | str) -> ConstraintSpec:
        """Apply the rule from ``x`` upward only."""
        return self._with_stretch(x, None)

    def within(self, a: float | str, b: float | str) -> ConstraintSpec:
        """Apply the rule between ``a`` and ``b`` only."""
        return self._with_stretch(a, b)

    def describe(self) -> str:
        return self._text() + (_REACH if self.interactions else "")

    def _text(self) -> str:
        """The rule as written, without its reach."""
        if self.kind not in ("cap", "max_step"):
            return self.kind + self._stretch_text()
        up, down = self.bounds if self.bounds is not None else (None, None)
        both = _fmt(up) if self.kind == "max_step" and up == down else f"{_fmt(up)}, {_fmt(down)}"
        return f"{self.kind}({both}{self._per_text()}){self._stretch_text()}"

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
        """Replace every stretch end by ``position(end)``, then re-check the rules."""

        def place(x: float | str | None) -> float | None:
            return None if x is None else position(x)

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
            raise ValueError(
                f"{self.describe()} gives {_REACH} to some of this term's rules and not to "
                "others; a term's rules reach its interactions together or not at all. Write "
                f"({self._alone().describe()}){_REACH}, or drop {_REACH}"
            )

    def validate_stretches(self) -> None:
        """Refuse reversed stretches and stretches that overlap, once their ends are placed.

        A stretch whose end is a band label is skipped: an ordered term compares
        those in level order before it places them.
        """
        placed = [r for r in self.rules if not isinstance(r.lo, str) and not isinstance(r.hi, str)]
        for r in placed:
            if r.lo is not None and r.hi is not None and not r.lo < r.hi:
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
        if r.mode != "fit" and (r.kind not in CONSTRAINT_KINDS or r.stretch != (None, None)):
            raise ValueError(_FIT_TIME_ONLY.format(what=r.describe()))
        if r.kind == "flat" and r.stretch == (None, None):
            raise ValueError(
                "a flat rule needs a stretch such as Constraint.fit.flat.within(25, 40); "
                "a term with no effect should be removed"
            )

    @staticmethod
    def _refuse_overlap(a: ConstraintSpec, b: ConstraintSpec) -> None:
        start = max(-math.inf if a.lo is None else a.lo, -math.inf if b.lo is None else b.lo)
        stop = min(math.inf if a.hi is None else a.hi, math.inf if b.hi is None else b.hi)
        if start < stop:
            raise ValueError(
                f"{a.describe()} and {b.describe()} both apply on [{_fmt(start)}, {_fmt(stop)}]; "
                "give them stretches that do not overlap"
            )


def _cap(lo: float, hi: float) -> ConstraintSpec:
    if not lo < hi:
        raise ValueError(f"a cap needs lo < hi, got cap({_fmt(lo)}, {_fmt(hi)})")
    if not (0 < lo <= 1 <= hi) or not math.isfinite(hi):
        raise ValueError(
            f"a cap must contain 1 and stay positive (0 < lo <= 1 <= hi), got "
            f"cap({_fmt(lo)}, {_fmt(hi)}); relativities are measured against the base level at 1"
        )
    return ConstraintSpec("fit", "cap", bounds=(float(lo), float(hi)))


def _max_step(up: float, down: float | None = None, *, per: float | None = None) -> ConstraintSpec:
    """Limit how fast the relativity changes: per step between levels, or per distance.

    ``max_step(0.15)`` keeps the ratio of adjacent levels of an ordered term inside
    ``[1 - down, 1 + up]``. ``max_step(0.02, per=1)`` is for a spline too: over any
    distance ``d`` the relativity changes by a factor inside
    ``[(1 - down) ** (d / per), (1 + up) ** (d / per)]``. ``down`` is ``up`` by default.
    """
    down = up if down is None else down
    if not (0 < up < math.inf):
        raise ValueError(f"max_step needs up > 0, got up={_fmt(up)}")
    if not 0 < down < 1:
        raise ValueError(
            f"max_step needs 0 < down < 1 (adjacent ratios stay in [1 - down, 1 + up]), "
            f"got down={_fmt(down)}; give down explicitly when up is 1 or more"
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
    if not all(map(math.isfinite, rule._slope)):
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


class _ConstraintNamespace:
    """The shape constraints a feature can carry, reached through ``Constraint``.

    ``Constraint.fit`` enforces rules during fitting (``"cr"``, ``"ps"``, ``"bs"`` with
    ``select=False``); ``Constraint.postfit`` repairs after fitting (also ``"cr_cardinal"``;
    ``"ns"`` takes none). Both offer ``increasing``, ``decreasing``, ``convex``, ``concave``
    (:class:`ConstraintSpec`). ``Constraint.fit`` adds ``flat``, ``cap(lo, hi)``,
    ``max_step(up, down=None, per=None)``, ``&`` (:class:`ConstraintRules`), stretches
    (``.below``/``.above``/``.within``), and ``.with_interactions`` to reach interactions.

    >>> import superglm as sg
    >>> sg.s("BonusMalus", constraint=sg.Constraint.fit.increasing)  # doctest: +SKIP
    """

    fit = _FitKindNamespace()
    postfit = _ConstraintKindNamespace("postfit")


Constraint = _ConstraintNamespace()


def rules_of(spec: Any) -> ConstraintRules:
    """The rules a spline spec carries, reading current fields then the legacy ones."""
    rules = getattr(spec, "constraint_rules", None)
    if rules:  # a spec saved before collections holds the empty class default
        return rules
    kind = getattr(spec, "constraint_kind", getattr(spec, "monotone", None))
    if kind is None:
        return ConstraintRules(())
    mode = getattr(spec, "constraint_mode", getattr(spec, "monotone_mode", "postfit"))
    return ConstraintRules((ConstraintSpec(mode, kind),))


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


def rule_reach(specs: Mapping[str, Any], interaction_specs: Mapping[str, Any]) -> RuleReach:
    """The reach of the rules on ``specs``, the terms a fit was compiled from.

    Those are the rules the fit applied. A declaration can differ from them:
    SuperLSS drops a cap from a term on a link that adds, and the term's
    template still carries it.
    """
    reaches: dict[str, tuple[str, ...]] = {}
    held: dict[str, tuple[tuple[str, ConstraintRules], ...]] = {}
    for name, spec in specs.items():
        rules = rules_of(spec)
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
