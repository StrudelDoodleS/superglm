"""A stretch of a term: the part of its range an interaction applies on.

A stretch is two ends, ``(lo, hi)`` with ``None`` for an open one, said in the
words a rule's stretch has: ``below``, ``above`` and ``within``. An interaction
on a stretch is exactly 1.0 outside it.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Hashable, Mapping
from typing import Any

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._warn import quiet_warnings, warn_caller
from superglm.features._shape_rule_rows import shape_rows
from superglm.features._spline_config import SplineOptionWarning, across_the_join
from superglm.features._spline_knots import knot_geometry_data
from superglm.features._spline_ranges import constraint_null_space, derivative_design
from superglm.features._spline_runtime import period_of
from superglm.features._spline_subclass_ops import has_natural_ends
from superglm.features.change_point import ChangePoint
from superglm.features.constraint import (
    End,
    _check_end,
    _fmt,
    names_level,
    reaches_interactions,
)

type Ends = tuple[End | None, End | None]

# Why a term of each kind has no stretch, and what to declare instead. A term of
# any other kind is named by its class.
_NO_STRETCH = {
    "categorical": (
        "a categorical term, whose levels have no order to cut. A stretch needs a spline, "
        "as in s({column!r}), or an ordered term"
    ),
    "numeric": (
        "a straight-line term, which cannot fade to nothing at a point. Declare the column "
        "as s({column!r}) to interact on a stretch"
    ),
    "polynomial": (
        "a polynomial term, which cannot fade to nothing at a point. Declare the column "
        "as s({column!r}) to interact on a stretch"
    ),
}
_NO_STRETCH_OTHER = (
    "a {kind} term, which has no stretch. A stretch needs a spline, as in s({column!r}), "
    "or an ordered term"
)


def stretch_words(lo: End | None, hi: End | None) -> str:
    """A stretch as it is declared: ``below(30)``, ``above(70)`` or ``within(25, 40)``."""
    low, high = (None if end is None else _fmt(end) for end in (lo, hi))
    if low is None:
        return f"below({high})"
    if high is None:
        return f"above({low})"
    return f"within({low}, {high})"


def no_stretch(what: str, column: Hashable, kind: str) -> ValueError:
    """The refusal of ``what``, a stretch of a term of a kind that has none."""
    reason = _NO_STRETCH.get(kind, _NO_STRETCH_OTHER)
    return ValueError(f"{what} is a stretch of {reason.format(kind=kind, column=column)}")


def check_stretch_ends(lo: End | None, hi: End | None) -> None:
    """Refuse ends that cannot bound a stretch, as a rule's stretch refuses them.

    Each end is a finite number, a band label, a change point or ``None``. Ends are not
    compared here beyond equality: a number may be a band label of an ordered term, whose
    order is its declared one (``place_stretch`` compares them on the term's axis).
    """
    for end in (lo, hi):
        if not isinstance(end, ChangePoint):
            _check_end(end)
    if lo is None and hi is None:
        raise ValueError(
            "a stretch with no end is the whole term; give below, above or within an end, "
            "or leave the stretch out"
        )
    if lo is not None and hi is not None and lo == hi:
        raise ValueError(
            f"within({_fmt(lo)}, {_fmt(hi)}) starts and ends at the same point, which "
            "leaves no stretch; give two different ends"
        )


def checked_stretch(stretch: Any) -> tuple[Ends | None, Ends | None]:
    """An interaction's ``stretch=`` as a pair aligned with its parents.

    Each entry is ``None``, for a parent the interaction covers whole, or that
    parent's ``(lo, hi)``.
    """
    if stretch is None:
        return (None, None)
    entries = stretch if isinstance(stretch, tuple | list) and len(stretch) == 2 else ()
    if not entries or not all(
        entry is None or (isinstance(entry, tuple | list) and len(entry) == 2) for entry in entries
    ):
        raise TypeError(
            "stretch= takes a pair aligned with the two parents, each entry None or (lo, hi) "
            f"with None for an open end, as in stretch=((None, 30), None); got {stretch!r}"
        )
    for entry in entries:
        if entry is not None:
            check_stretch_ends(*entry)
    first, second = (None if entry is None else (entry[0], entry[1]) for entry in entries)
    return first, second


def place_stretch(
    column: Hashable, spec: Any, lo: End | None, hi: End | None, *, what: str
) -> tuple[float | None, float | None, bool]:
    """Place a stretch of the term on ``column`` on the axis its interaction margin is built on.

    Returns ``(lo, hi, levels)``. On a numeric spline the ends are values of the
    column and ``levels`` is False: the stretch lies strictly between them. On an
    ordered term each end names a level, a numeric label included, and is placed
    where a rule's stretch end is (``OrderedCategorical._stretch_end_value``);
    ``levels`` is True and the stretch holds every level from the first named to
    the last, both included, as a rule's stretch does. A term of any other kind has
    no stretch. An end at a change point has no place yet, and is left open. ``what``
    names the stretch in a refusal. On a closed curve, both ends must be given in order inside
    one turn.
    """
    open_end, words = None in (lo, hi), stretch_words(lo, hi)
    lo, hi = (None if isinstance(end, ChangePoint) else end for end in (lo, hi))
    kind = getattr(spec, "_term_kind", None)
    if kind == "ordered":
        try:
            lo, hi = (None if end is None else spec._stretch_end_value(end) for end in (lo, hi))
        except ValueError as error:
            raise ValueError(f"{what}: {error}") from None
        if lo is not None and lo == hi:
            raise ValueError(
                f"{what} starts and ends at one level, which leaves no stretch; end it at a "
                "later level"
            )
        if period_of(spec) is not None and lo is not None and hi is not None and lo > hi:
            raise spec._across_the_join(what, lo, hi, words)
        order = "its first level before its second in level order"
    elif kind == "spline":
        label = next(filter(names_level, (lo, hi)), None)
        if label is not None:
            raise ValueError(
                f"{what} ends at {label!r}, a band label, and {column!r} is a numeric spline; "
                "give a number"
            )
        lo, hi = (None if end is None else float(end) for end in (lo, hi))
        order = "lo < hi"
        if spec.period is not None:
            if open_end:
                raise ValueError(
                    f"{what}: a closed curve with period= has no open end; give both ends, "
                    "as in within(a, b)."
                )
            if lo is not None and hi is not None:
                if hi - lo >= spec.period:
                    raise ValueError(
                        f"{what} spans the whole circle; declare the interaction on the whole "
                        "term instead."
                    )
                ends, (low, high) = (lo, hi), spec._explicit_boundary
                if not low <= lo < hi <= high:
                    write = lambda on: stretch_words(*map(on, ends))  # noqa: E731
                    raise across_the_join(what, *ends, (low, high), write)
    else:
        raise no_stretch(what, column, kind if kind in _NO_STRETCH else type(spec).__name__)
    if lo is not None and hi is not None and not lo < hi:
        raise ValueError(f"{what} needs {order}; swap the ends or use a single below/above")
    return lo, hi, kind == "ordered"


def _stretch_line(
    parent: Hashable, lo: End | None, hi: End | None, levels: bool | None = None
) -> str:
    """Where one parent's stretch lies, and where the interaction is 1.0 instead.

    ``levels`` says whether the stretch is a set of an ordered term's levels. Before
    the parent is known (None), a band label for an end says it is.
    """
    low, high = (None if end is None else _fmt(end) for end in (lo, hi))
    if low is None:
        where, outside = f"below {high}", f"from {high} upward"
    elif high is None:
        where, outside = f"above {low}", f"up to {low}"
    else:
        where, outside = f"within {low} to {high}", "outside it"
    if levels is None:
        levels = names_level(lo) or names_level(hi)
    if levels:
        outside = "for every other level"
    return f"on {parent} {where}: 1.0 {outside}"


def stretch_text(
    parents: tuple[Hashable, Hashable],
    stretch: tuple[Ends | None, Ends | None],
    inside: tuple[tuple | None, tuple | None] = (None, None),
) -> str | None:
    """What a report says about an interaction's stretch; None for one on whole terms.

    ``inside`` gives each stretch as it is placed on the rows, ``(lo, hi, levels)``
    with an end the rows did not keep None or infinite (``placed_stretch``, a
    built margin's ``_stretch_inside``): the stretch is printed with the ends
    kept, as a set of levels where it is one. One not placed yet prints the
    ends as declared.
    """
    lines = []
    for parent, ends, placed in zip(parents, stretch, inside):
        if ends is None:
            continue
        lo, hi = ends
        levels = None
        if placed is not None:
            lo, hi = (
                None if bound is None or np.isinf(bound) else end
                for end, bound in zip(ends, placed)
            )
            levels = placed[2]
        lines.append(_stretch_line(parent, lo, hi, levels))
    return "; ".join(lines) or None


def stretch_texts(interaction_specs: Mapping[str, Any]) -> dict[str, str]:
    """What a report says of each interaction on a stretch, by the interaction's name."""
    texts = {
        name: spec.stretch_text()
        for name, spec in interaction_specs.items()
        if hasattr(spec, "stretch_text")
    }
    return {name: text for name, text in texts.items() if text is not None}


# ── The margin of an interaction on a stretch ─────────────────────────────────


def _inside(x: NDArray, lo: float, hi: float, closed: bool) -> NDArray:
    """Which values lie in the stretch: strictly between its ends, or on them too if ``closed``."""
    return (x >= lo) & (x <= hi) if closed else (x > lo) & (x < hi)


def _where(lo: float | None, hi: float | None) -> str:
    """A stretch as a row lies in it: ``below 30``, ``above 70`` or ``within 25 to 40``."""
    if lo is None:
        return f"below {_fmt(hi)}"
    if hi is None:
        return f"above {_fmt(lo)}"
    return f"within {_fmt(lo)} to {_fmt(hi)}"


def kept_stretch(
    x: NDArray,
    weight: NDArray | None,
    lo: float | None,
    hi: float | None,
    *,
    column: Hashable,
    name: str,
    levels: Mapping[float, Any] | None = None,
    circle: bool = False,
) -> tuple[float | None, float | None]:
    """The ends of a stretch of ``column`` that something lies beyond.

    On a numeric column an end is kept when a row of positive weight lies on it
    or beyond it. One that no row reaches bounds nothing the fit sees: it is
    dropped, that side is open and a warning says so. ``levels`` gives an ordered
    term's level at each value of its axis. Its stretch is the set of levels
    named, whichever of them have rows, so an end is kept unless it names the
    first level or the last, past which there is none. A stretch that holds no
    row has nothing to fit, one that holds every row, or every level, is the whole
    term, and a set of levels with rows in one level has no curve to fit; all three
    are refused. ``name`` names the interaction in a message. On a ``circle``, the rest of the
    curve lies beyond both ends regardless of the data, so both ends are kept.
    """
    values, _ = knot_geometry_data(x, weight)
    low, high = float(values.min()), float(values.max())
    closed, noun = levels is not None, "values" if levels is None else "levels"

    def said(*ends: float | None) -> list[Any]:
        return [end if end is None or levels is None else levels[end] for end in ends]

    span = f"its {noun} run from {' to '.join(_fmt(end) for end in said(low, high))}"
    where = _where(*said(lo, hi))
    ends = (-np.inf if lo is None else lo, np.inf if hi is None else hi, closed)
    inside = _inside(values, *ends)
    if not inside.any():
        raise ValueError(
            f"{name}: no row of {column!r} lies {where} ({span}), so the interaction has "
            "nothing to fit; move the stretch to hold some of them"
        )
    reach = values if levels is None else np.array(list(levels))
    outside = ~_inside(reach, *ends)
    if not outside.any():
        raise ValueError(
            f"{name}: every row of {column!r} lies {where} ({span}), so the stretch is the "
            "whole term; declare the interaction on the whole term, or move an end inside "
            f"those {noun}"
        )
    held = np.unique(values[inside])
    if closed and held.size == 1:
        raise ValueError(
            f"{name}: {column!r} {where} holds one level with rows, {_fmt(*said(held[0]))}; "
            "a set of levels needs at least two for a curve, so move an end to hold another"
        )
    # The stretch holds a row, so the lowest value lies outside it only by lying before its start.
    kept_lo = lo if circle or outside[reach.argmin()] else None
    kept_hi = hi if circle or outside[reach.argmax()] else None
    if not closed and (kept_lo, kept_hi) != (lo, hi):
        side = "starts below" if kept_lo != lo else "ends above"
        warn_caller(
            f"{name}: {stretch_words(lo, hi)} {side} the values of {column!r} ({span}); it is "
            f"fitted as {stretch_words(kept_lo, kept_hi)}"
        )
    return kept_lo, kept_hi


def placed_stretch(
    column: Hashable,
    spec: Any,
    x: NDArray,
    weight: NDArray | None,
    ends: Ends,
    *,
    name: str,
) -> tuple[float | None, float | None, bool]:
    """A declared stretch on its parent's axis with the ends its rows keep: ``(lo, hi, levels)``.

    ``spec`` is the parent as declared and ``x`` its column on the axis its margin is
    built on (``place_stretch``, ``kept_stretch``); ``name`` names the interaction.
    """
    what = f"{name}: the stretch {stretch_words(*ends)} of {column!r}"
    lo, hi, levels = place_stretch(column, spec, *ends, what=what)
    names = None
    if levels:
        names = {float(spec._level_to_value[level]): level for level in spec._smooth_levels}
    circle = not levels and spec.period is not None
    lo, hi = kept_stretch(x, weight, lo, hi, column=column, name=name, levels=names, circle=circle)
    return lo, hi, levels


def _contact_orders(spec: Any) -> list[int]:
    """The derivative orders a stretch end brings to zero: every one below the degree.

    A spline whose value and derivatives up to ``degree - 1`` vanish at a point
    continues as zero past it with the smoothness of a simple knot. A natural
    end already holds the second derivative at zero there.
    """
    return [order for order in range(spec.degree) if not (order == 2 and has_natural_ends(spec))]


def stretch_margin(
    parent: Any,
    x: NDArray,
    weight: NDArray | None,
    lo: float | None,
    hi: float | None,
    *,
    column: Hashable,
    name: str,
    n_knots: int | None = None,
    levels: bool = False,
) -> Any:
    """The spline an interaction's margin is built from on the stretch ``(lo, hi)`` of ``parent``.

    A spline of the parent's class on the stretch (an open end is the parent's
    own), with the parent's knot count, or a tensor's own ``n_knots``, placed by
    the parent's rule on the rows inside, or the parent's stated knots that lie
    inside. Each stated end adds the equality rows that bring the curve to zero
    there as smoothly as the degree allows (``_contact_orders``); they are
    absorbed with the class's own rows (``_SplineBase._apply_constraints``) into
    ``_interaction_projection``. The margin is not centred: it holds no
    constant, so nothing in it repeats a main effect. ``stretch_rows`` reads its
    basis, exactly zero outside.

    ``levels`` marks a stretch of an ordered term, on the axis of its level
    scores: a set of levels with those its ends name inside it and no fade,
    since a step between two levels is what a level is. Its margin has no end
    rows, so it holds the constant on its levels and the penalty's other
    unpenalised directions. A level of the set past the parent's range reads
    the margin where the parent's curve is read for it, at that range's end.

    The knot count is lowered until the margin has no more columns than the
    distinct values of positive weight inside, where the penalty's order allows.
    ``lo`` and ``hi`` are the ends ``kept_stretch`` kept; ``name`` names the
    interaction and ``column`` the parent in a message.
    """
    from superglm.features.spline import BSplineSmooth, CubicRegressionSpline, PSpline

    needs = (
        f"{name}: a stretch needs a parent spline of kind 'cr', 'ps' or 'bs' with one penalty "
        f"order and no polynomial ranges; {column!r} "
    )
    if type(parent) not in (PSpline, BSplineSmooth, CubicRegressionSpline):
        raise NotImplementedError(f"{needs}is a {type(parent).__name__}")
    if parent.period is not None:
        # A stretch covers only part of the circle, so its margin is an open curve.
        parent = copy.copy(parent)
        parent.period, parent.extrapolation = None, "clip"
    has = [
        text
        for text, held in (
            (f"m={parent._m_orders}", len(parent._m_orders) > 1),
            ("polynomial ranges", bool(parent.polynomial_ranges)),
        )
        if held
    ]
    if has:
        raise NotImplementedError(f"{needs}has {' and '.join(has)}")
    if levels and parent.select:
        raise NotImplementedError(
            f"{name}: {column!r} has select=True on its basis, which shrinks a whole curve "
            "to nothing, and a set of levels keeps an unpenalised part that nothing shrinks; "
            f"drop select=True from the basis of {column!r} to interact on a stretch of it"
        )
    low = parent._lo if lo is None or (levels and lo < parent._lo) else lo
    high = parent._hi if hi is None or (levels and hi > parent._hi) else hi
    if not low < high:
        raise ValueError(
            f"{name}: {column!r} {_where(lo, hi)} lies outside the term's boundary "
            f"({_fmt(parent._lo)} to {_fmt(parent._hi)}); move the stretch inside it"
        )
    x = np.asarray(x, dtype=np.float64).ravel()
    rows = _inside(x, -np.inf if lo is None else lo, np.inf if hi is None else hi, levels)
    x_in, w_in = knot_geometry_data(x[rows], None if weight is None else weight[rows])

    options: dict[str, Any] = dict(
        knot_strategy=parent.knot_strategy,
        penalty=parent.penalty,
        discrete=parent.discrete,
        n_bins=parent.n_bins,
        extrapolation=parent.extrapolation,
        boundary=(low, high),
        knot_alpha=parent.knot_alpha,
        m=parent._m_orders[0],
    )
    if "degree" in inspect.signature(type(parent).__init__).parameters:
        options["degree"] = parent.degree
    stated = parent._explicit_knots
    if stated is not None:
        stated = stated[(stated > low) & (stated < high)]
    count = len(stated) if stated is not None else parent.n_knots if n_knots is None else n_knots
    ends = [] if levels else [end for end in (lo, hi) if end is not None]
    if ends and parent.degree < 1:
        raise ValueError(
            f"{name}: {column!r} is a spline of degree 0, a step at each knot, which cannot fade "
            "to nothing at the end of a stretch; give it a degree of at least 1"
        )
    # The margin is of the parent's class and has no ranges either, so its rows are the parent's.
    orders = _contact_orders(parent)
    # Columns left once the class's own rows and each end's contact rows are absorbed.
    fixed = parent.degree + 1 - (2 if has_natural_ends(parent) else 0) - len(orders) * len(ends)
    if count + fixed < 1:
        raise ValueError(
            f"{name}: {column!r} {_where(lo, hi)} leaves no coefficient after "
            f"{'its end is' if len(ends) == 1 else 'its two ends are'} brought to zero; "
            f"raise k on the term of {column!r}"
        )
    # No more columns than distinct values inside, and a basis the penalty order fits.
    order = parent._m_orders[0]
    count = max(min(count, np.unique(x_in).size - fixed), order - parent.degree, 0)
    if stated is not None and count > len(stated):
        raise ValueError(
            f"{name}: a penalty of order m={order} on a spline of degree {parent.degree} needs "
            f"at least {count} of the knots stated for {column!r} inside the stretch, which "
            f"holds {len(stated)}; state more there, lower m, or give k in place of knots"
        )
    if stated is not None and count:
        options["knots"] = stated[np.round(np.linspace(0, len(stated) - 1, count)).astype(np.intp)]
    with quiet_warnings(SplineOptionWarning):
        margin = type(parent)(n_knots=count, **options)
    margin._place_knots(x_in, w_in)
    margin._validate_m_orders_build()
    # A natural spline with no knot inside is a straight line, and a penalty on its second
    # derivative or a higher one is zero but for rounding: it is declared zero instead.
    margin._straight_margin = (
        has_natural_ends(margin) and margin.fitted_knots.size == 0 and margin._m_orders[0] >= 2
    )
    if ends:
        margin._stretch_rows = np.vstack(
            [
                derivative_design(margin._knots, margin.degree, np.array([end]), order)
                for end in ends
                for order in orders
            ]
        )
    margin._stretch_inside = (
        -np.inf if lo is None else float(lo),
        np.inf if hi is None else float(hi),
        levels,
    )
    if reaches_interactions(parent):
        _take_reaching_rules(margin, parent, x, weight)
    projection = margin._apply_constraints(None, margin._build_penalty(), main_effect=False)[3]
    if projection is not None and not projection.shape[1]:
        raise ValueError(
            f"{name}: the flat stretch of the rule on {column!r} leaves the interaction at 1.0 "
            f"{_where(lo, hi)} too; raise k on the term of {column!r}, or narrow the flat stretch"
        )
    margin._interaction_projection = projection
    return margin


def _take_reaching_rules(margin: Any, parent: Any, x: NDArray, weight: NDArray | None) -> None:
    """Give a stretch's margin what its parent's rules, which reach it, ask of a basis.

    Those are the mean a cap measures its curve against, zero outside the stretch, and a flat
    stretch, held beside the stretch's ends: by its slope, or on levels from each to the next.
    """
    from superglm.features._spline_build import training_basis_mean

    margin._host_reaches, margin._weighted_centre = True, parent._weighted_centre
    if parent._training_basis_mean is not None:
        if weight is not None and not parent._weighted_centre:
            x, weight = x[weight > 0.0], None
        margin._training_basis_mean = training_basis_mean(margin, x, weight)
    flats = [piece for piece in parent._shape_pieces or () if piece[0] == "flat"]
    lo, hi, levels = margin._stretch_inside
    if flats and levels:
        margin._flats = tuple(piece for piece in flats if piece[1] < lo or piece[2] > hi)
        at = np.sort([value for value, _ in parent._axis_levels])
        steps = np.diff(stretch_rows(margin, at), axis=0)
        flat = np.vstack([steps[(at[:-1] >= a) & (at[1:] <= b)] for _, a, b in flats])
    else:
        domain = low, high = margin._lo, margin._hi
        flats = [(k, max(a, low), min(b, high)) for k, a, b in flats if a < high and b > low]
        margin._flats = tuple(flats)
        natural = has_natural_ends(margin)
        _, flat = shape_rows(
            margin._knots, margin.degree, flats, domain=domain, natural_ends=natural
        )
    flat = flat[np.any(flat, axis=1)]
    if not len(flat):
        return
    rows, own = flat, margin._constraint_rows()
    if margin._stretch_rows is not None:
        rows = np.vstack([margin._stretch_rows, flat])
    # A flat stretch that meets the stretch's end repeats some of the rows there.
    free = constraint_null_space(own) if len(own) else np.eye(margin._n_basis)
    rows = rows / np.linalg.norm(rows, axis=1, keepdims=True) @ free
    margin._stretch_rows = scipy.linalg.orth(rows.T).T @ free.T


def margins_on_stretches(
    ispec: Any,
    parents: tuple[tuple[Hashable, Any, NDArray], tuple[Hashable, Any, NDArray]],
    weight: NDArray | None,
    *,
    name: str,
    placed: tuple[tuple | None, ...] | None = None,
) -> tuple[Any, Any]:
    """Each parent's margin where ``ispec`` covers it on a stretch, None for a whole parent.

    ``parents`` gives each parent's ``(column, spline, x)`` on its margin's axis.
    ``placed`` is each stretch as the model placed it (``placed_stretch``); a
    term built on its parents directly places its stretches here, on the rows
    it is given. A tensor's ``n_knots`` sets its margins' knot counts.
    """
    counts = getattr(ispec, "_n_knots", None) or (None, None)
    margins = []
    for axis, (column, spec, x) in enumerate(parents):
        declared = ispec._stretch[axis]
        if declared is None:
            margins.append(None)
            continue
        ends = None if placed is None else placed[axis]
        if ends is None:
            ends = placed_stretch(column, spec, x, weight, declared, name=name)
        lo, hi, levels = ends
        margin = stretch_margin(
            spec, x, weight, lo, hi, column=column, name=name, n_knots=counts[axis], levels=levels
        )
        margins.append(margin)
    return margins[0], margins[1]


def stretch_rows(
    margin: Any, x: NDArray, evaluate: Callable[[NDArray], Any] | None = None
) -> NDArray:
    """The margin's raw basis at ``x``, dense, with every row outside the stretch exactly zero.

    Whether a value is inside is read from the value itself, so the basis is
    evaluated on the rows inside only and the margin's extrapolation policy
    acts at an open end alone. ``evaluate`` returns the basis rows of the
    values it is given; the default is the margin's own basis under its policy.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    inside = _inside(x, *margin._stretch_inside)
    rows = np.zeros((x.size, margin._n_basis))
    if inside.any():
        basis = margin._basis_matrix(x[inside]) if evaluate is None else evaluate(x[inside])
        rows[inside] = basis.toarray() if hasattr(basis, "toarray") else basis
    return rows


def held_taper(x: NDArray, held: tuple[float, float], margin: Any) -> NDArray:
    """The factor on a held level's basis row at ``x``: 1, falling to 0 at a stretch end.

    ``held`` is the values a level's curve is held at below and above
    (``SplineCategorical._level_clip``), infinite on a side it is not held, on the
    ``margin`` of a stretch. From a held value to a stretch end the factor
    is the cubic that falls from 1 to 0 with no slope at either,
    ``(1 - s)^2 (1 + 2 s)`` at the share ``s`` of the way: the curve keeps its value
    at the held value and meets the 1.0 it has outside the stretch with no step
    and no corner, and stays level on a flat stretch, which is no part of the way.
    An open end is infinitely far, so the share stays 0 and nothing is tapered
    beside it. A set of levels ends with no fade: the curve is held flat on its
    levels, and the factor is 0 on every other and on a flat stretch past its end.
    """
    *ends, levels = margin._stretch_inside
    if levels:
        past = [(x >= a) & (x <= b) for _, a, b in margin._flats]
        return (_inside(x, *margin._stretch_inside) & ~np.any(past, axis=0)).astype(np.float64)

    def along(at: Any) -> Any:
        return at - sum(np.clip(at, a, b) - a for _, a, b in margin._flats)

    factor = np.ones(x.shape)
    for value, end in zip(held, ends):
        if np.isfinite(value):
            way = along(end) - along(value) or 1.0  # flat all the way, the curve is zero there
            s = np.clip((along(x) - along(value)) / way, 0.0, 1.0)
            factor *= (1.0 - s) ** 2 * (1.0 + 2.0 * s)
    return factor


def weights_inside(margin: Any, x: NDArray, weights: NDArray | None) -> NDArray | None:
    """``weights`` with the rows outside the margin's stretch at zero; unchanged without a stretch.

    A row outside the stretch reaches none of the margin's basis functions, so
    it is not one of the rows that identify the penalty's null directions.
    """
    if margin._stretch_inside is None:
        return weights
    inside = _inside(np.asarray(x, dtype=np.float64).ravel(), *margin._stretch_inside)
    return inside.astype(np.float64) if weights is None else np.where(inside, weights, 0.0)


def binned_by_side(
    x: NDArray,
    n_bins: int,
    weight: NDArray | None,
    knots: NDArray | None,
    inside: tuple[float, float, bool] | None,
) -> tuple[NDArray, NDArray]:
    """``discretize_positive_support`` with each row binned among the rows on its side of each end.

    A bin that held rows from both sides of a stretch end would read them at
    one support point, inside or outside for all of them. Binned by side, a
    row's support point lies where the row does: below the stretch, inside it
    or above it. Returns the sorted support and each row's index into it.
    ``inside`` is the margin's ``_stretch_inside``; None bins the whole column.
    """
    from superglm._group_matrix._group_matrix_bins import discretize_positive_support

    if inside is None:
        return discretize_positive_support(x, n_bins, weight, knots)
    x = np.asarray(x, dtype=np.float64).ravel()
    lo, hi, closed = inside
    below, above = (x < lo, x > hi) if closed else (x <= lo, x >= hi)
    side = 1 - below.astype(np.intp) + above
    supports, index, offset = [], np.empty(x.size, dtype=np.intp), 0
    for code in np.unique(side):
        rows = side == code
        mass = None if weight is None else weight[rows]
        # Rows that all weigh nothing are binned by their values alone.
        if mass is not None and not np.any(mass > 0.0):
            mass = None
        support, position = discretize_positive_support(x[rows], n_bins, mass, knots)
        index[rows] = position + offset
        offset += len(support)
        supports.append(support)
    return np.concatenate(supports), index
