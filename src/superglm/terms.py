"""Declare linear, smooth, categorical and interaction terms for predictors."""

from __future__ import annotations

import os
import uuid
import warnings
from bisect import bisect_left, bisect_right
from collections.abc import Hashable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from types import EllipsisType
from typing import Any, Literal, cast

import numpy as _numpy  # noqa: F401  # Initialize NumPy before importing numpy.typing.
from numpy.typing import ArrayLike

from superglm.features import Categorical, LevelGrouping, Numeric, RandomEffect, Spline
from superglm.features._spline_config import refuse_rules_off_circle
from superglm.features._stretch import check_stretch_ends, place_stretch, stretch_words
from superglm.features.change_point import ChangePoint
from superglm.features.constraint import ConstraintRules, ConstraintSpec, End
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    NumericInteraction,
    PolynomialCategorical,
    PolynomialInteraction,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
    interaction_class,
)
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.points import note_stretches, with_point
from superglm.features.spline import _SplineBase
from superglm.offset_input import BoundOffset
from superglm.types import FeatureSpec, LambdaPolicy

type InteractionSpec = (
    CategoricalInteraction
    | NumericCategorical
    | NumericInteraction
    | PolynomialCategorical
    | PolynomialInteraction
    | SplineCategorical
    | TensorInteraction
    | FactorSmooth
)

_INTERACTION_TYPES = (
    CategoricalInteraction,
    NumericCategorical,
    NumericInteraction,
    PolynomialCategorical,
    PolynomialInteraction,
    SplineCategorical,
    TensorInteraction,
    FactorSmooth,
)


def _validate_name(name: str) -> None:
    """An interaction's name: a non-empty string, as results name it by text."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Interaction names must be non-empty strings, got {name!r}")


def check_column_label(label: object) -> None:
    """Refuse a main-term column label that cannot name a column.

    A label is any hashable value, as a ``features=`` key is: a string, or an
    integer, tuple or even ``None`` a pandas frame names its columns by.
    """
    try:
        hash(label)
    except TypeError:
        raise TypeError(
            f"A column label must be hashable, as a dict key is; got {type(label).__name__}"
        ) from None


def check_column_texts(labels: Iterable[Hashable]) -> None:
    """Refuse two column labels that read as the same text, such as ``0`` and ``"0"``.

    Results name a term by its label's text: coefficient groups, smoothing
    parameters, summaries and structure files. Two labels with one text would
    name two terms alike, so both forms refuse them where they are declared.
    """
    seen: dict[str, Hashable] = {}
    for label in labels:
        first = seen.setdefault(str(label), label)
        if first is not label and first != label:
            raise ValueError(
                f"Columns {first!r} and {label!r} both read as {str(label)!r}, which is how "
                "results name a term; rename one of the columns"
            )


@dataclass(frozen=True)
class BoundTerm:
    """A feature specification attached to a named input column.

    Create these declarations with ``s``, ``cat``, ``re`` or ``term`` and pass
    them to a family predictor helper. A declaration stores a copy of the
    specification. It reads no data and has no fitted coefficients.
    """

    column: Hashable
    _spec: FeatureSpec = field(repr=False)
    # Which declaration this is. A copy or a pickle of a declaration keeps its key,
    # so interaction(a, b) can tell a from another term declared on a's column.
    _key: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        check_column_label(self.column)
        if isinstance(self._spec, _INTERACTION_TYPES):
            raise TypeError("Use interaction(spec) to bind an interaction specification")
        if not isinstance(self._spec, FeatureSpec):
            raise TypeError("term() requires a FeatureSpec")
        refuse_rules_off_circle(self._spec)
        object.__setattr__(self, "_spec", deepcopy(self._spec))
        object.__setattr__(self, "_key", uuid.uuid4().hex)

    @property
    def spec(self) -> FeatureSpec:
        """Return an independent copy of the feature configuration."""
        return deepcopy(self._spec)

    def below(self, x: End) -> TermStretch:
        """The stretch of this term below ``x``, for ``interaction``.

        ``interaction(age.below(30), area)`` is an interaction that applies below
        30 and is exactly 1.0 from 30 upward. On a spline ``x`` is a value of the
        column and lies outside the stretch. On an ordered term ``x`` is a level
        and lies inside it, as in a rule's stretch. A :func:`~superglm.change_point`
        in its place is found by the fit.
        """
        return TermStretch(self, None, x)

    def above(self, x: End) -> TermStretch:
        """The stretch of this term above ``x``, for ``interaction``; see ``below``."""
        return TermStretch(self, x, None)

    def within(self, a: End, b: End) -> TermStretch:
        """The stretch of this term between ``a`` and ``b``, for ``interaction``; see ``below``."""
        return TermStretch(self, a, b)

    def jump(self, at: float | ChangePoint) -> BoundTerm:
        """This term with a jump at ``at``: its curve may move there in one step.

        ``s("age").jump(at=25)`` fits the size of the jump beside the curve. A value equal
        to ``at`` is on the upper side of it. The result is a new term; give it to the model,
        and to any ``interaction``, in place of this one. An interaction reads the curve
        without its jumps and kinks. A shape rule that runs across ``at`` covers the jump:
        ``increasing`` lets it go up only. A rule on each side of ``at`` leaves it free.

        Parameters
        ----------
        at : float or ChangePoint
            A value of the column, above its lowest and no higher than its highest, or a
            :func:`~superglm.change_point` for the fit to find.

        Returns
        -------
        BoundTerm
            A new declaration. This one does not change.
        """
        return self._with_point("jump", at)

    def kink(self, at: float | ChangePoint) -> BoundTerm:
        """This term with a kink at ``at``: the slope of its curve may change there at once.

        ``s("age").kink(at=60)`` fits the change of slope beside the curve; see ``jump``.

        Parameters
        ----------
        at : float or ChangePoint
            A value strictly between the column's lowest and highest, or a
            :func:`~superglm.change_point` for the fit to find.

        Returns
        -------
        BoundTerm
            A new declaration. This one does not change.
        """
        return self._with_point("kink", at)

    def _with_point(self, kind: str, at: float | ChangePoint) -> BoundTerm:
        spec = with_point(self._spec, kind, at, column=self.column, term=_term_text(self))
        return BoundTerm(self.column, spec)


@dataclass(frozen=True)
class TermStretch:
    """A stretch of a declared term, for use inside ``interaction``.

    Create one with a term's ``below``, ``above`` or ``within``. The interaction
    declared from it applies on the stretch and is exactly 1.0 outside it. ``lo``
    and ``hi`` are the ends, ``None`` for an open one: values of the column on a
    spline, levels on an ordered term, or change points.
    """

    term: BoundTerm
    lo: End | None = None
    hi: End | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.term, BoundTerm):
            raise TypeError("A stretch is of a declared term, as in s('age').below(30)")
        check_stretch_ends(self.lo, self.hi)
        place_stretch(self.term.column, self.term._spec, self.lo, self.hi, what=self._text)

    @property
    def _text(self) -> str:
        """How the stretch reads where it is declared, for messages."""
        return _stretch_declaration(self.term.column, self.term._spec, self.lo, self.hi)


@dataclass(frozen=True)
class BoundInteraction:
    """An interaction declaration for use inside a family predictor.

    Create one with ``ti`` or ``interaction``. Its parent terms must also be
    declared in that predictor, except a ``FactorSmooth``'s, which reads its
    two columns itself. ``name`` identifies the interaction in results.
    """

    name: str
    _spec: InteractionSpec = field(repr=False)
    _requires_spline_parents: bool = field(default=False, repr=False)
    # The keys of the two terms interaction(a, b) was declared from, in the
    # specification's parent order; None for a declared specification.
    _parent_keys: tuple[str | None, str | None] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        _validate_name(self.name)
        if not isinstance(self._spec, _INTERACTION_TYPES):
            raise TypeError("interaction() requires a supported explicit interaction specification")
        for parent in self._spec.parent_names:
            check_column_label(parent)
        object.__setattr__(self, "_spec", deepcopy(self._spec))

    @property
    def spec(self) -> InteractionSpec:
        """Return an independent copy of the interaction configuration."""
        return deepcopy(self._spec)


type TermInput = str | BoundTerm | BoundInteraction | Mapping[Hashable, FeatureSpec]


@dataclass(frozen=True)
class NormalizedTerms:
    """Owned compiler inputs in main-effect and interaction declaration order."""

    features: dict[Hashable, FeatureSpec]
    interaction_specs: dict[str, InteractionSpec]
    interaction_order: tuple[str, ...]


def term(column: Hashable, spec: FeatureSpec) -> BoundTerm:
    """Attach an existing feature specification to an input column.

    Use this for specifications without a shorthand, such as ``Polynomial``,
    or to reuse a configured specification. The declaration owns a copy;
    building the model's design happens during fitting.

    Parameters
    ----------
    column : hashable
        Label of a column in the fit and prediction frames: a string, or any
        other label a ``features=`` key may be, such as an integer.
    spec : FeatureSpec
        A main-effect specification. Use ``interaction`` for interactions.

    Returns
    -------
    BoundTerm
        A declaration accepted by family predictor helpers.

    Examples
    --------
    >>> from superglm import Numeric, term
    >>> density = term("density", Numeric())
    >>> density.column
    'density'
    """
    return BoundTerm(column, spec)


def s(
    column: Hashable,
    *,
    kind: Literal["cr", "ps", "bs", "ns", "cr_cardinal"] | None = None,
    k: int | None = None,
    n_knots: int | None = None,
    degree: int = 3,
    knot_strategy: Literal["uniform", "quantile", "quantile_rows", "quantile_tempered"] = "uniform",
    penalty: Literal["ssp", "none"] | None = "ssp",
    select: bool = False,
    knots: ArrayLike | None = None,
    discrete: bool | None = None,
    n_bins: int | None = None,
    extrapolation: Literal["clip", "extend", "error", "wrap"] = "clip",
    boundary: tuple[float, float] | None = None,
    knot_alpha: float = 0.2,
    constraint: ConstraintSpec | ConstraintRules | None = None,
    m: int | tuple[int, ...] = 2,
    lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None = None,
    period: float | None = None,
    missing: Literal["error", "level", "average"] = "error",
) -> BoundTerm:
    """Describe a smooth effect of one numeric column.

    For example, ``s("age", kind="cr", k=10)`` declares a cubic regression
    spline inside a family predictor. The model learns its basis and
    coefficients when fitted. All spline options have the same meaning as
    in ``Spline``.

    Parameters
    ----------
    column : hashable
        Label of the numeric input column, usually its name.
    kind : {"cr", "ps", "bs", "ns", "cr_cardinal"}, optional
        Spline basis. Common choices are ``"cr"`` for cubic regression splines,
        the default, and ``"ps"`` for P-splines. See ``Spline`` for the other
        bases and for when a spline with no kind builds as ``"ps"``.
    k : int, optional
        Public basis size. This limits flexibility; it is not the fitted
        effective degrees of freedom. Supply either ``k`` or ``n_knots``.
    n_knots : int, optional
        Number of interior knots, as an alternative to ``k`` (defaults to 10,
        or 11 when ``period`` is set).
    degree : int, default=3
        Polynomial degree for bases that support this option. Cubic
        regression splines remain cubic.
    knot_strategy : {"uniform", "quantile", "quantile_rows", "quantile_tempered"}, \
default="uniform"
        Knot-placement rule. ``"uniform"`` spaces knots evenly;
        ``"quantile"`` places them at quantiles of the distinct values,
        ``"quantile_rows"`` follows the training data and
        ``"quantile_tempered"`` tempers that concentration. Interactions
        follow this rule, except that ``"uniform"`` on a ``"cr"`` spline without
        explicit ``knots`` places interaction knots at quantiles of the distinct
        values. Interaction knots remain evenly spaced when ``period`` is set,
        ``m`` is not ``2``, a ``.with_interactions`` rule applies to either
        parent term, or (for a curve by group) ``select=True``.
    penalty : {"ssp", "none"} or None, default="ssp"
        Enable SSP basis reparametrization, or disable it with ``"none"``
        (``None`` also disables it).
    select : bool, default=False
        Add a penalty on the spline's null space so that smoothing can also
        shrink directions left unpenalized by the ordinary wiggle penalty.
    knots : array-like, optional
        Explicit interior knot positions, replacing automatic placement.
    discrete : bool, optional
        Request discrete evaluation for this term. ``None`` inherits the
        model setting.
    n_bins : int, optional
        Bin count for discrete evaluation. ``None`` inherits the model
        setting.
    extrapolation : {"clip", "extend", "error", "wrap"}, default="clip"
        Behaviour outside the fitted boundaries: hold the boundary value,
        continue the basis (open curves only), raise an error, or read round
        the circle silently (``"wrap"``, closed curves with ``period`` only).
    boundary : tuple of float, optional
        Explicit lower and upper spline boundaries; defaults to the training
        range, or ``(0, period)`` when ``period`` is set.
    knot_alpha : float, default=0.2
        Tempering control for ``"quantile_tempered"`` knot placement.
    constraint : ConstraintSpec or ConstraintRules, optional
        Requested shape constraint, or rules joined with ``&``. See the SuperLSS note below.
    m : int or tuple of int, default=2
        Penalty order: a difference order for P-splines or a derivative order
        for derivative-penalty bases. Multiple orders require a basis that
        supports multiple penalty components.
    lambda_policy : LambdaPolicy or dict of str to LambdaPolicy, optional
        Control whether smoothing penalties are estimated or fixed. A mapping
        sets policies for the spline's individual penalty components.
    period : float, optional
        Units in one turn of a closed curve (for example 24 for hours), so the
        two ends meet in value, slope, and curvature. See :func:`Spline`.
    missing : {"error", "level", "average"}, default="error"
        How to handle blank values (``NaN``, ``None``, pandas ``NA``, Polars
        ``null``) in this column. ``"error"`` refuses them. ``"level"`` gives
        blank rows an unpenalised number of their own beside the curve.
        ``"average"`` gives them no level and reads the curve's average, for
        blanks explained by another column.

    Returns
    -------
    BoundTerm
        A spline declaration for the named column.

    Notes
    -----
    ``SuperLSS`` enforces ``Constraint.fit`` rules on a term of any parameter: the
    smoothing is chosen without them and the coefficients are refitted under them
    at that smoothing. Effective degrees of freedom treat the rules that bind as
    fixed; standard errors and bands are those of the fit without the rules,
    drawn around the ruled curve, because which rules bind is itself estimated
    (see "What the intervals of a ruled term mean" in the shape-constraints
    guide).
    ``Constraint.postfit`` rules, which repair a curve after the fit, mean what they
    mean for ``SuperGLM``: the term is fitted without the rule, and
    ``SuperLSS.apply_shape_postfit`` projects its curve onto the shape and withholds
    its standard errors.

    See Also
    --------
    Spline : Basis, knot, penalty and extrapolation options.
    ti : An interaction between two declared spline terms.

    Examples
    --------
    >>> from superglm import s
    >>> age = s("age", kind="cr", k=10)
    >>> age.column
    'age'
    """
    return term(
        column,
        Spline(
            kind=kind,
            k=k,
            n_knots=n_knots,
            degree=degree,
            knot_strategy=knot_strategy,
            penalty=penalty,
            select=select,
            knots=knots,
            discrete=discrete,
            n_bins=n_bins,
            extrapolation=extrapolation,
            boundary=boundary,
            knot_alpha=knot_alpha,
            constraint=constraint,
            m=m,
            lambda_policy=lambda_policy,
            period=period,
            missing=missing,
        ),
    )


def cat(
    column: Hashable,
    *,
    base: Literal["most_exposed", "first"] | str = "most_exposed",
    grouping: LevelGrouping | None = None,
    levels: Any = None,
    unseen: Literal["error", "base"] | str = "error",
    constraint: ConstraintSpec | ConstraintRules | None = None,
    missing: Literal["error", "level", "average"] = "error",
) -> BoundTerm:
    """Declare a categorical effect with a reference level.

    Use ``cat("region")`` for categories, including categories stored as
    numbers. A bare string in a predictor always declares a numeric linear
    term and does not infer categorical encoding from the column's dtype.

    Parameters
    ----------
    column : hashable
        Label of the categorical input column, usually its name.
    base : {"most_exposed", "first"} or str, default="most_exposed"
        Reference level. Use the level with the greatest total sample weight,
        ``"first"`` for the first level, or a specific level name.
    grouping : LevelGrouping, optional
        Combine input levels into groups before encoding.
    levels : sequence, data column or categorical dtype, optional
        Declare the allowed input levels. With ``grouping``, these are the
        original levels before grouping.
    unseen : {"error", "base"} or str, default="error"
        Prediction policy for levels outside the fitted level universe.
        ``"base"`` uses the reference level and emits a warning. The label of
        a group of ``grouping`` gives them that group's effect, also with a
        warning.
    constraint : ConstraintSpec or ConstraintRules, optional
        Fit-time cap on each level's displayed effect against the base level: a
        factor on a log link, an odds ratio on a logit link
        (``Constraint.fit.cap(0.7, 1.5)``), or an additive amount on any other link
        (``Constraint.fit.cap(-2, 3)``). Caps only; use ``OrderedCategorical`` for
        shape rules.
    missing : {"error", "level", "average"}, default="error"
        How to handle blank values (``NaN``, ``None``, pandas ``NA``, Polars
        ``null``) in this column. ``"error"`` refuses them (literal
        ``"(missing)"`` stays an ordinary level). ``"level"`` pools blank rows
        and literal ``"(missing)"`` into an additional level ``"(missing)"``.
        ``"average"`` gives them no level and reads the average of the levels.

    Returns
    -------
    BoundTerm
        A categorical declaration for the named column.

    See Also
    --------
    Categorical : Encoding, grouping and level-universe rules.
    re : A penalized effect with a coefficient for every level.
    """
    return term(
        column,
        Categorical(
            base=base,
            grouping=grouping,
            levels=levels,
            unseen=unseen,
            constraint=constraint,
            missing=missing,
        ),
    )


def re(
    column: Hashable,
    *,
    levels: Any = None,
    unseen: Literal["population", "error"] = "population",
    missing: Literal["error"] = "error",
    lambda_policy: LambdaPolicy | None = None,
    nested_in: Hashable | None = None,
) -> BoundTerm:
    """Declare a random effect with a coefficient for every group level.

    For example, ``re("hospital")`` lets hospital effects shrink towards the
    population value. Use ``fit_reml`` to estimate the variance component.
    This encoding does not drop a reference level.

    Parameters
    ----------
    column : hashable
        Label of the grouping column, usually its name.
    levels : sequence, data column or categorical dtype, optional
        Declare the allowed levels, including levels with no training rows.
    unseen : {"population", "error"}, default="population"
        Prediction policy for unknown levels. ``"population"`` gives the
        random effect a contribution of zero on the predictor's link scale.
    missing : {"error"}, default="error"
        Missing group labels raise an error.
    lambda_policy : LambdaPolicy, optional
        Set the policy for the random effect's smoothing penalty.
    nested_in : str, optional
        Name of another random effect in the same predictor that this one is
        nested in, such as a region within a country. Each training row is
        checked against it.

    Returns
    -------
    BoundTerm
        A random-effect declaration for the named column.

    See Also
    --------
    RandomEffect : Level handling and variance-component estimation.
    cat : Categorical encoding relative to a reference level.
    """
    return term(
        column,
        RandomEffect(
            levels=levels,
            unseen=unseen,
            missing=missing,
            lambda_policy=lambda_policy,
            nested_in=nested_in,
        ),
    )


def interaction(
    spec: InteractionSpec | BoundTerm | TermStretch,
    other: BoundTerm | TermStretch | EllipsisType = ...,
    *,
    name: str | None = None,
    constraint: ConstraintSpec | ConstraintRules | None = None,
) -> BoundInteraction:
    """Declare an interaction, from two declared terms or from a specification.

    ``interaction(a, b)`` takes two terms of the same predictor and builds the
    interaction their kinds pair as, whichever is written first: a spline and a
    categorical term give a curve per level (``SplineCategorical``), two
    splines a tensor (``TensorInteraction``), a spline or an ordered term and a
    number a slope that varies along the curve (``SplineNumeric``), and so on, as a
    ``(left, right)`` pair in ``interactions=`` does. Pass the term objects that are in the
    predictor's list, so each column is declared once::

        age, area = s("DrivAge"), cat("Area")
        terms = [age, area, interaction(age, area)]

    Either term may be a stretch of itself, from its ``below``, ``above`` or
    ``within``: ``interaction(age.below(30), area)`` applies below 30 and is
    exactly 1.0 from 30 upward. The partner's own relativities are then the
    ones outside the stretch, and the interaction is the extra inside it. A
    stretch is of a spline or of an ordered term.

    ``constraint`` holds rules on the interaction itself, as in
    ``interaction(age, area, constraint=Constraint.fit.cap(0.8, 1.25))``.

    ``interaction(spec)`` uses an existing specification. Declare its parent
    terms in the same predictor. Their order within the specification is
    preserved, even when the predictor's declarations appear in a different
    order. A ``FactorSmooth`` needs no parent terms: it reads its variable and
    group columns itself, as it does under ``interactions=``, so
    ``interaction(FactorSmooth("age", group="region"))`` can stand alone in a
    predictor.

    Parameters
    ----------
    spec : InteractionSpec, BoundTerm or TermStretch
        A supported interaction, such as ``SplineCategorical`` or
        ``FactorSmooth``, or the first of two terms.
    other : BoundTerm or TermStretch, optional
        The second term, when the first argument is a term.
    name : str, optional
        Name used in model results. By default, use the factor smooth's own
        name or join the two parents' column names with ``":"``, in the order
        the interaction's class takes them.
    constraint : ConstraintSpec or ConstraintRules, optional
        Rules on an interaction of splines, ordered terms and factors, or of a spline or
        an ordered term with a number, joined with ``&``:
        ``Constraint.fit.cap(lo, hi)`` bounds the interaction's displayed effect (a factor
        on a log link, an odds ratio on a logit link, or an additive amount on any other;
        ``None`` leaves a side open), ``max_step(up, down=None)`` limits its steps between
        adjacent levels of an ordered term (or, with ``per=1``, per unit of a curve's column
        or of a number), and ``increasing_differences`` or ``decreasing_differences`` lets
        the difference between the linear predictors at two values of one term only rise,
        or only fall, along the other.

    Returns
    -------
    BoundInteraction
        An interaction declaration accepted by family predictor helpers.

    See Also
    --------
    ti : Shorthand for a two-spline interaction-only tensor.
    """
    if other is not ...:
        return _interaction_of_terms(spec, other, name, constraint)
    if isinstance(spec, BoundTerm | TermStretch):
        given = spec._text if isinstance(spec, TermStretch) else _term_text(spec)
        raise TypeError(
            f"interaction() got one term, {given}; an interaction needs two, as in "
            "interaction(a, b)"
        )
    if constraint is not None:
        raise TypeError(
            "interaction(spec) takes no constraint=; give it to the specification, as in "
            "SplineCategorical('DrivAge', 'Area', constraint=...)"
        )
    if name is None and isinstance(spec, FactorSmooth):
        name = spec.name
    if name is None:
        parents = getattr(spec, "parent_names", None)
        if not isinstance(parents, tuple) or len(parents) != 2:
            raise TypeError("interaction() requires a supported explicit interaction specification")
        for parent in parents:
            check_column_label(parent)
        name = ":".join(map(str, parents))
    return BoundInteraction(name, spec)


def typed_interaction(entry: object) -> tuple[str, Any]:
    """Return ``(name, spec)`` for an explicit entry in ``SuperGLM(interactions=...)``.

    An entry carrying a 2-tuple ``parent_names`` and a non-empty ``name`` (such as
    ``FactorSmooth`` or a user-defined interaction class) is kept as given after checking its
    column labels. An exported interaction class without ``name`` is resolved through
    ``interaction(entry)``; bound interactions and unsupported objects raise ``TypeError``.
    """
    parents, name = getattr(entry, "parent_names", None), getattr(entry, "name", None)
    if isinstance(parents, tuple) and len(parents) == 2 and isinstance(name, str) and name:
        for parent in parents:
            check_column_label(parent)
        return name, entry
    if isinstance(entry, BoundInteraction):
        written = f"{type(entry._spec).__name__}({entry._spec.parent_names[0]!r}, ...)"
        raise TypeError(
            f"{entry.name!r} was created with ti(...) or interaction(...), which go in "
            f"terms=[...] beside the main terms; pass the specification itself in "
            f"interactions=, such as {written}"
        )
    if not isinstance(entry, _INTERACTION_TYPES):
        raise TypeError(
            "interactions= expects (left, right) column-name pairs or interaction "
            "specifications such as TensorInteraction('x', 'z') or "
            "FactorSmooth('x', group='g') (custom interaction classes must define a "
            f"two-element parent_names tuple and a non-empty name); got {entry!r}"
        )
    declared = interaction(entry)
    return declared.name, declared._spec


def _interaction_of_terms(
    first: object,
    second: object,
    name: str | None,
    constraint: ConstraintSpec | ConstraintRules | None,
) -> BoundInteraction:
    """``interaction(a, b)``: the interaction two declared terms' kinds pair as."""
    for position, given in enumerate((first, second), start=1):
        if isinstance(given, _INTERACTION_TYPES):
            raise TypeError(
                "interaction(spec) takes one interaction specification and no second "
                "argument; pass one specification or two terms"
            )
        if not isinstance(given, BoundTerm | TermStretch):
            raise TypeError(
                "interaction(a, b) takes two declared terms, not column labels or "
                f"specifications: argument {position} is {given!r}. Declare each column once, "
                "as in age = s('DrivAge'), and pass the term objects"
            )
    given = (first, second)
    stretches = [(g.lo, g.hi) if isinstance(g, TermStretch) else None for g in given]
    terms = [g.term if isinstance(g, TermStretch) else cast(BoundTerm, g) for g in given]
    if terms[0].column == terms[1].column:
        raise ValueError(
            "interaction(a, b) needs terms on two different columns; both are on "
            f"{terms[0].column!r}"
        )
    cls, swapped = interaction_class(terms[0]._spec, terms[1]._spec)
    if swapped:
        terms.reverse()
        stretches.reverse()
    left, right = terms
    # Without a stretch or a rule the specification is the one a (left, right) tuple builds.
    options: dict[str, Any] = {"stretch": tuple(stretches)} if any(stretches) else {}
    if constraint is not None:
        ruled = SplineCategorical, CategoricalInteraction, TensorInteraction, SplineNumeric
        if cls not in ruled:
            raise TypeError(
                f"interaction({left.column!r}, {right.column!r}) takes no constraint=: rules apply "
                "to interactions of splines, ordered terms and factors, or of a spline or ordered "
                "term with a number. Declare a number or polynomial with s(...), or drop the rule"
            )
        options["constraint"] = constraint
    return BoundInteraction(
        f"{left.column}:{right.column}" if name is None else name,
        cls(left.column, right.column, **options),
        _parent_keys=(left._key, right._key),
    )


def ti(
    left: Hashable,
    right: Hashable,
    *,
    n_knots: tuple[int, int] | None = None,
    decompose: bool = False,
) -> BoundInteraction:
    """Declare a tensor interaction between two smooth effects.

    Both columns must have spline terms in the same predictor. For example,
    use ``s("age"), s("value"), ti("age", "value")`` together. The tensor
    describes their interaction; the two ``s`` terms provide the main effects.
    See ``knot_strategy`` in :func:`s` for how marginal knots are placed.

    Parameters
    ----------
    left, right : hashable
        Labels of two columns with declared spline terms.
    n_knots : tuple of int, optional
        Interior-knot counts for the left and right tensor margins. By
        default, inherit the parent terms' counts.
    decompose : bool, default=False
        Separate the bilinear direction from the wiggly interaction so their
        penalties can be controlled separately.

    Returns
    -------
    BoundInteraction
        A declaration named ``"left:right"`` using the supplied column names.

    See Also
    --------
    TensorInteraction : Tensor construction and penalty details.
    interaction : Other supported interaction specifications.
    """
    check_column_label(left)
    check_column_label(right)
    return BoundInteraction(
        f"{left}:{right}",
        # Typed by the interaction classes' str convention; any label works.
        TensorInteraction(cast(str, left), cast(str, right), n_knots=n_knots, decompose=decompose),
        _requires_spline_parents=True,
    )


def _expand_mappings(terms: Sequence[TermInput]) -> tuple[object, ...]:
    """Replace each ``{column: spec}`` mapping by ``term(column, spec)`` in its order.

    ``term`` copies each specification on its own, so one specification object
    placed under several columns gives each column an independent term, as
    ``SuperGLM(features=...)`` does.
    """
    expanded: list[object] = []
    for declaration in terms:
        if isinstance(declaration, Mapping):
            expanded.extend(term(column, spec) for column, spec in declaration.items())
        else:
            expanded.append(declaration)
    return tuple(expanded)


def resolve_label(key: object, labels: Iterable[Hashable]) -> object:
    """The label among ``labels`` that ``key`` names: ``key`` itself, or the one whose text it is.

    Results name a term by its label's text, so a term can be looked up by
    either: ``0`` and ``"0"`` find the term on column ``0``. A model holds no
    two labels with one text, so the text names at most one. A key naming
    nothing comes back as it is, for the caller's own not-found error.
    """
    try:
        if key in labels:
            return key
    except TypeError:
        return key
    text = str(key)
    return next((label for label in labels if str(label) == text), key)


class TermResults(dict):
    """Per-term results keyed by label, which also find a term by its label's text."""

    def __missing__(self, key: object) -> Any:
        label = resolve_label(key, dict.keys(self))
        if label is key:
            raise KeyError(key)
        return dict.__getitem__(self, label)

    def __contains__(self, key: object) -> bool:
        return dict.__contains__(self, resolve_label(key, dict.keys(self)))

    def get(self, key: object, default: Any = None) -> Any:
        return dict.get(self, resolve_label(key, dict.keys(self)), default)


# The helper that declares each term kind in a terms list.
_DECLARATIONS = {"random_effect": "re", "categorical": "cat", "spline": "s"}


def declaration_text(column: Hashable, spec: object) -> str:
    """How a main term on ``column`` reads in a terms list, for messages."""
    helper = _DECLARATIONS.get(getattr(spec, "_term_kind", None))
    if helper is None:
        return f"term({column!r}, {type(spec).__name__}(...))"
    return f"{helper}({column!r})"


def _term_text(declared: BoundTerm) -> str:
    """How a declared main term reads in a terms list, for messages."""
    return declaration_text(declared.column, declared._spec)


def _stretch_declaration(column: Hashable, spec: object, lo: End | None, hi: End | None) -> str:
    """How a stretch of the term on ``column`` reads where it is declared, for messages."""
    return f"{declaration_text(column, spec)}.{stretch_words(lo, hi)}"


def _ti_parent_message(parent: str, spec: FeatureSpec, parents: tuple[str, str]) -> str:
    """Why ``ti`` refuses ``parent``, and what declares the intended interaction."""
    if isinstance(spec, OrderedCategorical) and spec.basis_kind == "spline":
        left, right = parents
        return (
            f"ti takes two s(...) splines; parent {parent!r} is an OrderedCategorical "
            "with a spline basis, so declare its tensor as "
            f"interaction(TensorInteraction({left!r}, {right!r}))"
        )
    if isinstance(spec, OrderedCategorical):
        return (
            f"ti takes two s(...) splines; parent {parent!r} is an OrderedCategorical "
            "without a spline basis, which cannot parent a tensor"
        )
    said = f"ti parent {parent!r} must be a declared spline; use s({parent!r})"
    if isinstance(spec, Numeric):
        said += "; for a number whose slope varies along a curve, use sg.interaction(a, b)"
    return said


# Warnings about a declaration point at the first frame outside the package.
_PACKAGE_DIRECTORY = os.path.dirname(os.path.abspath(__file__))


class RedundantInteractionWarning(UserWarning):
    """Two interactions of one class over the same two columns span one column space."""


def normalize_terms(
    terms: Sequence[TermInput],
    *,
    repeated_pairs: Literal["refuse", "warn"] = "refuse",
) -> NormalizedTerms:
    """Resolve declarations without reading data or constructing row designs.

    A ``{column: spec}`` mapping among the declarations stands for
    ``term(column, spec)`` for each entry, in the mapping's order. Main terms
    keep their declaration order, and interactions keep theirs.

    Two interactions of one class over the same two columns, on the same stretch
    of them if they have one, are refused. With ``repeated_pairs="warn"``
    (SuperLSS, which always fitted two on the whole terms) those two are kept,
    with a warning that the second is redundant; two on one stretch are refused.
    """
    if isinstance(terms, Mapping):
        raise TypeError(
            "terms must be a sequence of term declarations; put a {column: spec} "
            "mapping inside it, as in [features, 'density']"
        )
    if isinstance(terms, str | bytes) or not isinstance(terms, Sequence):
        raise TypeError("terms must be a sequence of term declarations")
    features: dict[Hashable, FeatureSpec] = {}
    interactions: dict[str, InteractionSpec] = {}
    spline_parent_interactions: set[str] = set()
    # One interaction of a class per unordered parent pair and stretch: ti("x", "z")
    # and ti("z", "x") span one column space, as the (left, right) tuple form,
    # which keeps the first pair, already assumes.
    pair_owners: dict[tuple[type, frozenset], str] = {}
    # Each main term's declaration key, and the keys interaction(a, b) recorded.
    keys: dict[Hashable, str | None] = {}
    parent_keys: dict[str, tuple[str | None, str | None]] = {}
    # Each interaction's stretch per parent, on the axis its margin is built on.
    on_axes: dict[str, list[tuple | None]] = {}
    # Copy the complete graph once, retaining aliases within the owned graph.
    for declaration in deepcopy(_expand_mappings(terms)):
        if isinstance(declaration, str):
            name, spec = declaration, Numeric()
        elif isinstance(declaration, BoundTerm):
            name, spec = declaration.column, declaration._spec
            keys[name] = declaration._key
        elif isinstance(declaration, BoundInteraction):
            if declaration.name in interactions:
                raise ValueError(
                    f"Duplicate interaction declaration: {declaration.name!r}; give one a "
                    "name, as in interaction(a, b, name=...)"
                )
            stretch = getattr(declaration._spec, "_stretch", (None, None))
            pair = (
                type(declaration._spec),
                frozenset(zip(declaration._spec.parent_names, stretch)),
            )
            if pair in pair_owners:
                same = (
                    f"Interactions {pair_owners[pair]!r} and {declaration.name!r} are both "
                    f"{pair[0].__name__} over the same two columns"
                    f"{' and the same stretch' if any(stretch) else ''}, in either order"
                )
                if repeated_pairs != "warn" or any(stretch):
                    raise ValueError(f"{same}; declare one")
                warnings.warn(
                    f"{same}, so the second is redundant: it repeats the first's "
                    "columns. Declare one.",
                    RedundantInteractionWarning,
                    skip_file_prefixes=(_PACKAGE_DIRECTORY,),
                )
            pair_owners.setdefault(pair, declaration.name)
            interactions[declaration.name] = declaration._spec
            if declaration._parent_keys is not None:
                parent_keys[declaration.name] = declaration._parent_keys
            if declaration._requires_spline_parents:
                spline_parent_interactions.add(declaration.name)
            continue
        elif isinstance(declaration, TermStretch):
            whole = _term_text(declaration.term)
            words = stretch_words(declaration.lo, declaration.hi)
            raise TypeError(
                f"{declaration._text} is a stretch of a term and goes inside "
                f"interaction(...). Put the whole term, {whole}, in the list and write "
                f"interaction(<term>.{words}, other)"
            )
        elif isinstance(declaration, BoundOffset):
            raise TypeError(
                "sg.offset(...) belongs in a SuperLSS parameter list, such as "
                'mean=[..., sg.offset("offset_col")]. For SuperGLM, pass offset= to the fit '
                "call; inside a family helper such as family.mean(...), pass offset= to the helper."
            )
        elif isinstance(declaration, _INTERACTION_TYPES):
            raise TypeError(
                f"A {type(declaration).__name__} in terms= is declared as interaction(spec)"
            )
        elif isinstance(declaration, FeatureSpec):
            raise TypeError(
                f"A {type(declaration).__name__} in terms= needs its column: write "
                "term(column, spec), or put it in a {column: spec} mapping"
            )
        else:
            raise TypeError(
                "A bare entry in terms= is a numeric column named by a string, got "
                f"{declaration!r}; declare another label as term({declaration!r}, Numeric()) "
                f"or in a mapping, {{{declaration!r}: Numeric()}}"
            )
        if name in features:
            raise ValueError(f"Duplicate main term declaration for column {name!r}")
        features[name] = spec
    check_column_texts(features)

    for name, ispec in interactions.items():
        if name in features:
            raise ValueError(
                f"Term name {name!r} identifies both a main feature and an interaction"
            )
        if isinstance(ispec, FactorSmooth):
            # A factor smooth reads its variable and group columns itself, as
            # under interactions=, so neither needs a main term. SuperGLM's own
            # rules on those terms (a global spline for basis="sz", no main
            # effect on the group) are the model's, checked where it is built.
            continue
        stretch = getattr(ispec, "_stretch", (None, None))
        for parent, key, ends in zip(
            ispec.parent_names, parent_keys.get(name, (None, None)), stretch
        ):
            if parent not in features:
                raise ValueError(
                    f"Interaction {name!r} requires declared parent {parent!r}; declare it "
                    f"in the same set of terms, as in s({parent!r}), cat({parent!r}) or "
                    f"sg.term({parent!r}, sg.Numeric()), or in features= when using interactions="
                )
            if key is not None and keys.get(parent) != key:
                raise ValueError(
                    f"Interaction {name!r} was declared from a term on {parent!r} that is not "
                    "the one in this list. Pass the same object to both, as in "
                    "age = s('DrivAge'); terms=[age, ..., interaction(age, ...)]"
                )
            placed: tuple | None = None
            if ends is not None:
                what = _stretch_declaration(parent, features[parent], *ends)
                placed = place_stretch(
                    parent, features[parent], *ends, what=f"Interaction {name!r}: {what}"
                )
            if any(isinstance(end, ChangePoint) for end in ends or ()):
                placed = None  # where it lies is not known yet
            on_axes.setdefault(name, []).append(placed)
            parent_spec = features[parent]
            if name in spline_parent_interactions and not isinstance(parent_spec, _SplineBase):
                raise TypeError(_ti_parent_message(parent, parent_spec, ispec.parent_names))
    _refuse_sibling_stretches(features, interactions, on_axes)
    note_stretches(features, interactions)
    return NormalizedTerms(features, interactions, tuple(interactions))


def _refuse_sibling_stretches(
    features: dict[Hashable, FeatureSpec],
    interactions: dict[str, InteractionSpec],
    on_axes: dict[str, list[tuple | None]],
) -> None:
    """Refuse stretches of one pair of columns whose columns repeat one another by construction.

    ``on_axes`` gives each interaction's stretch per parent as ``place_stretch``
    places it, None for a whole parent. Two interactions of one class whose
    stretches are placed alike are one declaration, however each was spelled.
    A stretch of an ordered term holds the constant on its levels, so stretches
    that hold every level once between them add up to the effect of a partner they
    cover whole. Any other dependence is left to the fit, which finds its rank.
    """
    owners: dict[tuple, str] = {}
    spans: dict[tuple, list[tuple[int, int, str]]] = {}
    for name, placed in on_axes.items():
        if not any(placed):
            continue
        ispec = interactions[name]
        stretches = list(zip(ispec.parent_names, placed))
        same = (type(ispec), frozenset(stretches))
        if same in owners:
            raise ValueError(
                f"Interactions {owners[same]!r} and {name!r} are on the same stretch of the "
                "same two columns, spelled two ways; declare one"
            )
        owners[same] = name
        (parent, ends), (partner, whole) = sorted(stretches, key=lambda pair: pair[1] is None)
        # A tensor's own n_knots gives it another basis of the partner than the partner's own.
        if whole or ends is None or not ends[2] or getattr(ispec, "_n_knots", None):
            continue
        spec = cast(OrderedCategorical, features[parent])
        levels = sorted(float(spec._level_to_value[level]) for level in spec._smooth_levels)
        first = 0 if ends[0] is None else bisect_left(levels, ends[0])
        stop = len(levels) if ends[1] is None else bisect_right(levels, ends[1])
        if stop - first < len(levels):
            key = (type(ispec), parent, partner, len(levels))
            spans.setdefault(key, []).append((first, stop, name))
    for (_, parent, partner, n_levels), sets in spans.items():
        # The sets that hold the first k levels once between them, by k.
        chains: dict[int, list[str]] = {0: []}
        for first, stop, name in sorted(sets):
            if first in chains:
                chains.setdefault(stop, [*chains[first], name])
        if n_levels in chains:
            raise ValueError(
                f"Interactions {', '.join(map(repr, chains[n_levels]))} are on stretches of "
                f"{parent!r} that together hold every one of its levels, so together they "
                f"repeat the effect of {partner!r} on its own; leave a level out of them, or "
                "declare one interaction on the whole term"
            )
