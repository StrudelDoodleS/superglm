"""Configuration and validation helpers for spline feature specs."""

from __future__ import annotations

import math
import numbers
import os
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from superglm._row_arrays import as_numbers, typed_end
from superglm._warn import warn_caller, warn_feature
from superglm.features._spline_knots import QUANTILE_STRATEGIES
from superglm.features._spline_ranges import PolynomialRange
from superglm.features._spline_runtime import period_of
from superglm.features.change_point import ChangePoint
from superglm.features.constraint import (
    CONSTRAINT_KINDS,
    CONSTRAINT_MODES,
    RULE_KINDS,
    ConstraintRules,
    ConstraintSpec,
    names_level,
    postfit_token,
)
from superglm.types import LambdaPolicy


class SplineOptionWarning(UserWarning):
    """A spline option is outside its accepted values and falls back to a default.

    Emitted when ``penalty`` is not ``"ssp"``, ``"none"``, or ``None`` (treated
    as ``"none"``) or when ``knot_strategy`` is unrecognised and no explicit
    ``knots`` are given (treated as ``"uniform"``).
    """


# Warnings about a declaration point at the first frame outside the package.
_PACKAGE_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The enumerated spline options as types, for the private helpers between the
# public signatures (which spell each ``Literal`` out) and the spec.
type SplineKindName = Literal["cr", "ps", "bs", "ns", "cr_cardinal"]
type KnotStrategyName = Literal["uniform", "quantile", "quantile_rows", "quantile_tempered"]
type PenaltyName = Literal["ssp", "none"] | None
type ExtrapolationName = Literal["clip", "extend", "error"]

# The ``extrapolation=`` policies a spline takes.
EXTRAPOLATIONS = ("clip", "extend", "error")
CLOSED_EXTRAPOLATIONS = (*EXTRAPOLATIONS, "wrap")
# Kind and extrapolation names users bring from other packages for a closed curve; period= sets one here.
CYCLIC_NAMES = ("cc", "cp", "cyclic", "periodic", "wrap")
# Default interior knots for a closed curve: 11 interior knots plus the join give 12 free values.
PERIODIC_N_KNOTS = 11
# The ``penalty=`` values a spline takes: "ssp" reparametrizes the basis
# (``dm_builder``), and "none" (or None) builds it without.
PENALTIES = ("ssp", "none")
# The ``knot_strategy=`` rules a spline takes: "uniform", or a data-driven one.
KNOT_STRATEGIES = ("uniform", *QUANTILE_STRATEGIES)
# The ``shape_engine=`` values a spline takes. Every fit-time shape constraint
# fits on the QP; "scop" (the retired P-spline engine) is accepted with
# ``warn_scop_retired`` and fitted on the QP.
SHAPE_ENGINES = ("qp", "scop")


class SCOPRetiredWarning(UserWarning):
    """A shape constraint declared or saved on the retired SCOP engine.

    Fit-time shape constraints are fitted with the constrained quadratic
    programming solver instead.
    """


def warn_scop_retired(
    *, saved: bool = False, moves_fit: bool = True, feature_name: str | None = None
) -> None:
    """Warn that SCOP is retired, using the build's attribution when named.

    ``saved`` is a P-spline a model fitted on SCOP; otherwise the declaration
    passed ``shape_engine="scop"``. ``moves_fit`` is False where SCOP never
    fitted the term (no fit-time constraint, or a basis other than a
    P-spline), so the fit does not change.
    """
    if saved:
        subject = "This P-spline was fitted on the SCOP shape engine, which is retired"
        remedy = "Declare the spline again, without shape_engine, to silence this warning."
    else:
        subject = "shape_engine='scop' names the SCOP shape engine, which is retired"
        remedy = "Drop shape_engine='scop' to silence this warning."
    if saved or moves_fit:
        effect = (
            "its shape constraint fits on the QP engine instead, so the fitted curve "
            "and its smoothing parameter differ from those 0.41.0 gave"
        )
    else:
        effect = "it has no effect on this spline, which fits as it did in 0.41.0"
    message = f"{subject}: {effect}. {remedy}"
    if saved or feature_name is not None:
        warn_feature(message, feature_name, SCOPRetiredWarning, stacklevel=None)
    else:
        warn_caller(message, SCOPRetiredWarning)


def periodic_settings(
    period: Any,
    *,
    boundary: tuple[float, float] | None,
    extrapolation: str,
    constraint: ConstraintSpec | ConstraintRules | None,
) -> tuple[float, tuple[float, float]]:
    """Validate ``period`` and resolve the boundary of a closed curve, refusing incompatible options."""
    if isinstance(period, bool) or not isinstance(period, numbers.Real):
        raise TypeError(
            f"period= must be a number giving the units in one turn (for example 12 for months); "
            f"got {period!r}."
        )
    period = float(period)
    if not (math.isfinite(period) and period > 0.0):
        raise ValueError(f"period= must be a finite number above 0; got {period!r}.")
    lo, hi = (0.0, period) if boundary is None else (float(boundary[0]), float(boundary[1]))
    if abs(hi - lo - period) > 1e-12 * period:
        raise ValueError(
            f"boundary=({lo:.12g}, {hi:.12g}) spans {hi - lo:.12g}, which does not match "
            f"period={period:.12g}. Omit boundary= or write "
            f"boundary=({lo:.12g}, {lo + period:.12g})."
        )
    if extrapolation == "extend":
        raise ValueError(
            "extrapolation='extend' cannot be used with period= because a closed curve has no "
            "free ends to extend; remove extrapolation='extend'."
        )
    for rule in _normalize_constraint(constraint)[0]:
        if rule.kind in CONSTRAINT_KINDS and rule.stretch == (None, None):
            raise ValueError(
                f"{rule.describe()} over the whole circle leaves only a flat curve, because a "
                "closed curve must return to its starting value. Restrict it to a stretch with "
                ".within(a, b)."
            )
    return period, (lo, hi)


def cut_that_holds(start: float, end: float, lo: float, hi: float) -> tuple[float, float]:
    """Return a cut ``(low, high)`` of the circle ``(lo, hi)`` that holds ``start`` to ``end`` in one piece.

    Places the join opposite the stretch, snapped to a whole number of units from ``lo`` when
    that stays clear of both ends so evenly spaced knots keep their positions.
    """
    turn = hi - lo
    length = (end - start) % turn
    cut = start - (turn - length) / 2
    whole = lo + math.floor(cut - lo)
    cut = whole if start + length < whole + turn else cut
    return cut, cut + turn


def across_the_join(
    said: str, start: float, end: float, ends: tuple[float, float], write: Callable[..., Any]
) -> ValueError:
    """Return a ValueError for a stretch ``said`` divided by the join of ``ends``, with a working cut.

    ``write(on)`` formats the stretch on the suggested circle, where ``on`` moves each column
    value round the circle from ``start``.
    """
    (lo, hi), turn = ends, ends[1] - ends[0]
    if end - start > turn or (end - start) % turn == 0:
        return ValueError(
            f"{said} is not a part of one turn ({turn:.12g}); shorten the stretch, or drop it."
        )
    low, high = cut_that_holds(start, end, lo, hi)
    written = write(lambda x: float(f"{start + (x - start) % turn:.12g}"))
    return ValueError(
        f"{said} reaches or crosses the join of the circle ({lo:.12g} to {hi:.12g}). "
        f"To hold it in one piece, write boundary=({low:.12g}, {high:.12g}), "
        f"extrapolation='wrap' with {written}"
    )


def _read_on(x: Any, on: Callable[[float], float]) -> Any:
    """Return a rule, polynomial range, or stretch end with its numbers moved round the circle by ``on``."""
    if isinstance(x, ConstraintSpec | PolynomialRange):
        return replace(x, lo=_read_on(x.lo, on), hi=_read_on(x.hi, on))
    if isinstance(x, ChangePoint):
        return x if x.within is None else ChangePoint((on(x.within[0]), on(x.within[1])))
    return on(x)


def refuse_rules_off_circle(spec: Any) -> None:
    """Refuse a closed term's rules or polynomial ranges that its circle cannot hold, giving a working declaration.

    Stretch ends are column values or ordered-level names; a change point is checked at the outer
    end of its ``within=`` range. Two flat stretches with fewer than three knot spans between them
    across the join merge into one because a cubic curve cannot bend there. Leaves terms without a
    period unchanged.
    """
    curve = getattr(spec, "_spline", None) or spec
    if getattr(curve, "period", None) is None:
        return
    named, (lo, hi) = curve is not spec, curve._explicit_boundary
    place = spec._stretch_end_value if named else float
    rules = [
        rule
        for rule in spec.constraint_rules
        if rule.stretch != (None, None) and (named or not any(map(names_level, rule._widest)))
    ]
    for rule in rules:
        if None in rule.stretch:
            raise ValueError(
                f"{rule.describe()} is open at one end, and a circle has no open end; give both "
                f"ends with .within(a, b). {lo:.12g} and {hi:.12g} are one place, so a stretch "
                f"starting at {lo:.12g} holds {hi:.12g} too."
            )
    points = ConstraintRules(tuple(rules)).change_points
    spans = [
        *((rule.describe(), rule, *rule._widest) for rule in rules),
        *((repr(point), point, *point.within) for point in points if point.within is not None),
    ]
    flat = [rule for rule in rules if rule.kind == "flat" and not rule.change_points]
    if len(flat) > 1:
        flat.sort(key=lambda rule: place(rule.lo))
        below, above = flat[0], flat[-1]
        knots = curve._explicit_knots
        knots = np.linspace(lo, hi, curve.n_knots + 2)[1:-1] if knots is None else knots
        between = np.append(knots, hi)
        slack = 1e-9 * (hi - lo)
        free = (between >= place(above.hi) - slack) | (between <= place(below.lo) + slack)
        if np.sum(free) < 4:
            both = f"{above.describe()} & {below.describe()}"
            spans.insert(0, (both, replace(above, hi=below.hi), above.lo, below.hi))
    for said, stretch, first, last in spans:
        start, end = lo if first is None else place(first), hi if last is None else place(last)
        if named and start > end:
            raise spec._across_the_join(said, start, end, stretch)
        if not named and not lo <= start < end <= hi:
            raise across_the_join(said, start, end, (lo, hi), partial(_read_on, stretch))
    _refuse_ranges_at_the_join(spec, curve, lo, hi)


def _refuse_ranges_at_the_join(spec: Any, curve: Any, lo: float, hi: float) -> None:
    """Refuse polynomial ranges that reach or cross the join, where a closed curve meets in curvature too.

    Suggests cutting the circle in the widest gap between ranges; numeric bounds on an ordered term
    name circle positions, so the suggestion changes ``boundary=`` rather than ``order=``.
    """
    typed = getattr(spec, "_spline_obj", spec)._polynomial_ranges
    names = any(names_level(end) for held in typed for end in (held.lo, held.hi))
    if names and curve is spec:
        return  # Named bounds on a plain spline are refused when knots are placed.
    at, turn = [(float(held.lo), float(held.hi)) for held in curve._polynomial_ranges], hi - lo
    if all(lo < start <= end < hi for start, end in at):
        return
    said = " & ".join(map(repr, typed))
    if any(end - start >= turn for start, end in at):
        raise ValueError(
            f"{said}: a polynomial range on a closed curve must be shorter than one turn "
            f"({turn:.12g})."
        )
    at = sorted((start % turn, end % turn) for start, end in at)
    first = max(range(len(at)), key=lambda i: (at[i][0] - at[i - 1][1]) % turn)
    start, end = at[first][0], at[first - 1][1]
    if names:
        raise spec._across_the_join(said, start, end, f"polynomial_ranges={[*typed]!r}")
    raise across_the_join(
        said,
        start,
        end,
        (lo, hi),
        lambda on: f"polynomial_ranges={[_read_on(held, on) for held in typed]!r}",
    )


def warn_open_factor_smooths(features: Mapping[Any, Any], smooths: Iterable[Any]) -> None:
    """Warn when a ``FactorSmooth`` stays open even though its covariate's main term has a period."""
    for smooth in smooths:
        period = period_of(features.get(smooth.variable))
        if period is not None:
            warn_caller(
                f"FactorSmooth {smooth.name!r} does not close at the join: period={period:.12g} "
                f"applies only to the main term of {smooth.variable!r}. Use "
                f"interaction({smooth.variable}, {smooth.group}) (or "
                f"interactions=[({smooth.variable!r}, {smooth.group!r})] with features=) for a "
                f"closed curve in every level of {smooth.group!r}."
            )


def _iter_knots(knots: Any) -> list[Any]:
    """Flatten a knots argument to a plain list without numeric coercion.

    A scalar (plain number, numpy scalar, or 0-d array) is one knot, and a
    bare string is one name, never a character sequence.
    """
    if isinstance(knots, np.ndarray):
        return list(knots.ravel())
    if isinstance(knots, str) or not hasattr(knots, "__iter__"):
        return [knots]
    return list(knots)


def _knots_contain_names(knots: Any) -> bool:
    """Whether a knots argument states any knot as a level name."""
    return any(isinstance(entry, str) for entry in _iter_knots(knots))


def validate_m_orders(spec: Any) -> None:
    """Validate the configured derivative penalty orders."""
    if len(spec._m_orders) > 1 and not spec._multi_m_supported:
        raise NotImplementedError(
            f"{type(spec).__name__} does not support multi-order penalties "
            f"(m tuple). Use a single m value."
        )
    if spec._max_penalty_order is not None:
        for order in spec._m_orders:
            if order > spec._max_penalty_order:
                raise ValueError(
                    f"{type(spec).__name__} supports penalty orders "
                    f"up to {spec._max_penalty_order}, got m={order}."
                )


def validate_m_orders_build(spec: Any) -> None:
    """Validate m orders after knot placement fixes the basis dimension."""
    for order in spec._m_orders:
        if order >= spec._n_basis:
            raise ValueError(
                f"Penalty order m={order} requires at least {order + 1} basis functions, "
                f"but this spline has n_basis={spec._n_basis}. "
                f"Increase n_knots or reduce m."
            )


def validate_select(spec: Any) -> None:
    """Validate select=True against the current spline capability policy."""
    if not spec.select:
        return
    if not spec._select_compatible(spec._m_orders):
        if not spec._select_supported:
            raise NotImplementedError(f"select=True is not supported for {type(spec).__name__}.")
        raise NotImplementedError(
            f"select=True with m={spec._m_orders} is not supported for "
            f"{type(spec).__name__}. "
            f"This is a current capability policy, not a mathematical impossibility."
        )


def _normalize_constraint(
    constraint: ConstraintSpec | ConstraintRules | None,
) -> tuple[ConstraintRules, str | None, str]:
    """The rules, ``constraint_kind`` and ``constraint_mode`` a spline stores for ``constraint``.

    A single full-range shape rule keeps its own kind and mode. Any other
    collection (several rules, a stretch, ``flat``, ``cap``, ``max_step``) is
    a fit-time collection whose kind is its description.
    """
    if constraint is None:
        return ConstraintRules(()), None, "postfit"
    if isinstance(constraint, ConstraintSpec):
        constraint = ConstraintRules((constraint,))
    if not isinstance(constraint, ConstraintRules):
        raise TypeError(
            "constraint must be None or a Constraint token such as Constraint.fit.increasing"
        )
    for rule in constraint:
        if rule.kind not in RULE_KINDS:
            raise ValueError(f"Unsupported constraint kind: {rule.kind!r}")
        if rule.mode not in CONSTRAINT_MODES:
            raise ValueError(f"Unsupported constraint mode: {rule.mode!r}")
    constraint.validate()
    if not constraint:
        return constraint, None, "postfit"
    only = constraint.rules[0]
    if len(constraint) == 1 and only.kind in CONSTRAINT_KINDS and only.stretch == (None, None):
        return constraint, only.kind, only.mode
    return constraint, constraint.describe(), "fit"


def clear_shape_rules(spec: Any) -> None:
    """Remove every shape rule from a spline spec, as if it were built without ``constraint``."""
    set_shape_rules(spec, None)


def set_shape_rules(spec: Any, constraint: ConstraintSpec | ConstraintRules | None) -> None:
    """Give a built spline spec ``constraint``'s rules in place of its own."""
    rules, kind, mode = _normalize_constraint(constraint)
    spec.constraint_rules = rules
    spec.constraint_kind = spec.monotone = kind
    spec.constraint_mode = spec.monotone_mode = mode


def fit_time_select_message(rules: ConstraintRules) -> str:
    """Why ``select=True`` cannot meet fit-time ``rules``, and what to do instead."""
    refusal = "Fit-time shape constraints are not supported with select=True. "
    token = postfit_token(rules)
    if token:
        return f"{refusal}Use select=False or {token}."
    return (
        f"{refusal}Use select=False; Constraint.postfit repairs one whole-curve shape "
        f"and cannot take {rules.describe()}."
    )


def initialize_spec(
    spec: Any,
    *,
    n_knots: int,
    degree: int,
    knot_strategy: str,
    penalty: str | None,
    knots: ArrayLike | None,
    discrete: bool | None,
    n_bins: int | None,
    extrapolation: str,
    boundary: tuple[float, float] | None,
    knot_alpha: float,
    select: bool,
    constraint: ConstraintSpec | ConstraintRules | None,
    m: int | tuple[int, ...],
    lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None,
    polynomial_ranges: Sequence[PolynomialRange] | None = None,
) -> None:
    """Initialize a spline spec's public config and mutable build-time state."""
    spec._polynomial_ranges = tuple(polynomial_ranges or ())
    if spec._polynomial_ranges and select:
        raise ValueError("polynomial_ranges cannot be combined with select=True in this version.")
    if spec._polynomial_ranges and constraint is not None:
        raise ValueError(
            "polynomial_ranges cannot be combined with a shape constraint in this version: "
            "the constraint would move the pinned coefficients."
        )
    rules, constraint_kind, constraint_mode = _normalize_constraint(constraint)
    curvature = [r.kind for r in rules if r.kind in {"convex", "concave"}]
    if degree == 0 and curvature:
        raise ValueError(
            f"degree=0 splines are discontinuous and cannot represent a classical "
            f"{curvature[0]} curve; use degree>=1"
        )
    flat = next((r for r in rules if r.kind == "flat"), None)
    if degree == 0 and flat is not None:
        raise ValueError(
            f"{flat.describe()} needs a spline of degree 1 or more, got degree=0: a degree-0 "
            "spline is constant between its knots and has no slope to hold at zero. Use "
            "degree>=1; for a constant stretch on a degree-0 spline, give explicit knots at "
            "the stretch ends or band the feature with OrderedCategorical"
        )
    sloped = next((r for r in rules if r.per is not None), None)
    if degree == 0 and sloped is not None:
        raise ValueError(
            f"{sloped.describe()} limits a slope, and a spline of degree 0 is made of steps; "
            "raise the degree (degree=3 is a cubic)"
        )
    if constraint_mode == "fit" and curvature and degree > 3:
        token = postfit_token(rules)
        advice = (
            f"degree<=3 or {token}"
            if token
            else f"degree<=3 (Constraint.postfit cannot take {rules.describe()})"
        )
        raise NotImplementedError(
            "Fit-time convex/concave constraints require degree <= 3. "
            "For higher degrees, non-negative derivative control coefficients "
            f"are sufficient but not necessary for global curvature; use {advice}."
        )

    spec.constraint_rules = rules
    spec.constraint_kind = constraint_kind
    spec.constraint_mode = constraint_mode

    # Keep existing internals working while the build path is generalized.
    spec.monotone = constraint_kind
    spec.monotone_mode = constraint_mode
    spec.select = select

    spec._m_orders = (m,) if isinstance(m, int) else tuple(m)
    if not all(isinstance(order, int) and order >= 1 for order in spec._m_orders):
        raise ValueError(f"m must contain positive integers, got {m}")
    validate_m_orders(spec)
    validate_select(spec)

    spec.degree = degree
    # Any other value builds without SSP, as it always has (None among them);
    # a value outside the accepted ones also says so, since it may be a typo.
    if penalty is not None and penalty not in PENALTIES:
        warnings.warn(
            f"penalty={penalty!r} is not one of {PENALTIES}; it was treated as 'none': "
            "no SSP reparametrization.",
            SplineOptionWarning,
            skip_file_prefixes=(_PACKAGE_DIRECTORY,),
        )
    spec.penalty = penalty
    spec.discrete = discrete
    spec.n_bins = n_bins
    if extrapolation in CYCLIC_NAMES and (extrapolation != "wrap" or spec.period is None):
        raise ValueError(
            f"extrapolation={extrapolation!r} does not close a curve. Set period= instead "
            "(for example Spline(period=12)), which closes the curve and reads values beyond "
            "one turn round the circle."
        )
    if extrapolation not in CLOSED_EXTRAPOLATIONS:
        raise ValueError(
            f"extrapolation must be one of ('clip', 'extend', 'error'), got {extrapolation!r}"
        )
    spec.extrapolation = extrapolation
    configure_knots(
        spec,
        knots=knots,
        n_knots=n_knots,
        knot_strategy=knot_strategy,
        knot_alpha=knot_alpha,
        boundary=boundary,
    )
    initialize_runtime_state(spec, knot_strategy, lambda_policy)


def configure_knots(
    spec: Any,
    *,
    knots: ArrayLike | None,
    n_knots: int,
    knot_strategy: str,
    knot_alpha: float,
    boundary: tuple[float, float] | None,
) -> None:
    """Set an unfitted spline spec's knot configuration: stated knots, or a count and a rule."""
    # Stated knots make the rule moot. An unknown rule places uniform knots and
    # says so, since it may be a typo.
    if knots is None and knot_strategy not in KNOT_STRATEGIES:
        warnings.warn(
            f"knot_strategy={knot_strategy!r} is not one of {KNOT_STRATEGIES}; it was "
            "treated as 'uniform': uniform knots everywhere, including a cr spline's "
            "interaction margins, where 'uniform' itself places quantile knots.",
            SplineOptionWarning,
            skip_file_prefixes=(_PACKAGE_DIRECTORY,),
        )
    if knots is not None and _knots_contain_names(knots):
        # Level-name knots resolve only against an OrderedCategorical's declared
        # levels, so the host resolves them on its own copy; a numeric-axis
        # build refuses them in ``place_knots``. Numeric entries stay axis values.
        named = [k for k in _iter_knots(knots)]
        spec.n_knots = len(named)
        spec._explicit_knots = None
        spec._named_knots = named
    elif knots is not None:
        explicit_knots = as_numbers(knots).ravel()
        if explicit_knots.ndim != 1 or len(explicit_knots) < 1:
            raise ValueError("knots must be a non-empty 1D array")
        if not np.all(np.diff(explicit_knots) > 0):
            raise ValueError("knots must be strictly increasing")
        spec.n_knots = len(explicit_knots)
        spec._explicit_knots = explicit_knots
        spec._named_knots = None
    else:
        spec.n_knots = n_knots
        spec._explicit_knots = None
        spec._named_knots = None
    if spec.period is not None and spec.n_knots < 2:
        raise ValueError(
            "A closed curve with period= needs at least k=3 (2 interior knots beside the join)."
        )

    spec.knot_strategy = knot_strategy
    spec.knot_alpha = knot_alpha
    spec._explicit_boundary = _coerce_boundary(
        boundary, spec._explicit_knots, takes_end_knots(spec)
    )
    spec._knot_strategy_actual = knot_strategy


def takes_end_knots(spec: Any) -> bool:
    """Return whether a knot may sit on ``lo`` or ``hi``.

    True for open-ended ``ps``, ``bs`` and ``ns`` splines, whose knot vectors extend past
    both boundaries and where a quantile rule can place a knot on an end; false for kinds
    whose own knots sit on the boundary or for closed curves.
    """
    return not spec._ends_on_boundary and spec.period is None


def _coerce_boundary(
    boundary: tuple[float, float] | None,
    explicit_knots: NDArray | None,
    end_knots: bool,
) -> tuple[float, float] | None:
    """Validate and normalise an explicit fit boundary, if any.

    When ``end_knots`` is true (from :func:`takes_end_knots`), stated knots may sit on the
    boundary itself rather than strictly inside it.
    """
    if boundary is None:
        return None

    lo_bound, hi_bound = typed_end(boundary[0]), typed_end(boundary[1])
    if lo_bound >= hi_bound:
        raise ValueError(f"boundary must satisfy lo < hi, got boundary=({lo_bound}, {hi_bound})")
    if explicit_knots is not None:
        first, last = explicit_knots[0], explicit_knots[-1]
        bounds = f"boundary=({lo_bound}, {hi_bound}), got knots in [{first}, {last}]"
        if first < lo_bound or last > hi_bound:
            raise ValueError(f"explicit knots must lie inside {bounds}")
        if not end_knots and (first == lo_bound or last == hi_bound):
            raise ValueError(f"explicit knots must lie strictly inside {bounds}")
    return (lo_bound, hi_bound)


def initialize_runtime_state(
    spec: Any,
    knot_strategy: str,
    lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None,
) -> None:
    """Initialize mutable build-time state on a spline spec."""
    spec._knots = np.array([])
    spec._base_interior_knots = None
    spec._n_basis = 0
    spec._lo = 0.0
    spec._hi = 1.0
    spec._knot_strategy_actual = knot_strategy
    spec._difference_penalty = {}
    spec._R_inv = None
    spec._interaction_projection = None
    spec._basis_lo = None
    spec._basis_hi = None
    spec._basis_d1_lo = None
    spec._basis_d1_hi = None
    spec._U_null = None
    spec._U_range = None
    spec._omega_range = None
    spec._penalty_components = None
    spec._lambda_policy = lambda_policy
    clear_scop_state(spec)


def clear_scop_state(spec: Any) -> None:
    """Drop any hand edit and pre-0.42 SCOP state so every build starts cleanly.

    ``transform`` scores through ``_scop_Sigma`` whenever it is set, so a
    saved SCOP spec refitted on the QP would otherwise score its new
    coefficients through the old SCOP basis instead of its ``R_inv``.
    """
    for name in ("_scop_Sigma", "_scop_null_dim", "_scop_col_means", "_drawn"):
        spec.__dict__.pop(name, None)
