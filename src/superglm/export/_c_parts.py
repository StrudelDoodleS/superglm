"""Intermediate representation of a fitted ``SuperGLM`` for C99 header export.

``parts_of`` walks a fitted model's terms once into ``Parts``, holding the function's
``Input`` arguments (named safely by ``Names`` and ``is_free``) and one ``Part`` per term
describing what it adds to the linear predictor as piecewise cubic polynomials or per-level
values; ``Answer`` records the quantity and C return statements for the function.
``at`` evaluates a polynomial table as the emitted C does, and ``refuse`` builds a
``NotImplementedError`` for unsupported models or options.

Not here: C source formatting (``c_header``) and whole-number look-up tables (``c_tables``).

Method: every value is read from each term's own prediction code so blanks, unseen levels and
extrapolation match ``predict()``. Each polynomial piece is recovered on Chebyshev nodes at as
many points as its degree plus one, followed by one step of iterative refinement, and verified
against ``predict()``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._row_arrays import LAST_SECOND
from superglm.export._ppform import _EXACTNESS_TOLERANCE
from superglm.features.categorical import unseen_routing_quiet
from superglm.features.hand_drawn import cuts_of
from superglm.features.interaction import SplineCategorical
from superglm.features.missing import LEVEL, labelled, own_blocks, reads_numbers, takes_blanks
from superglm.features.numeric import Numeric
from superglm.features.points import points_of
from superglm.features.spline import CardinalCRSpline, CubicRegressionSpline, NaturalSpline
from superglm.offset_input import OFFSET

# What a curve does past its ends, by the degree it has there.
_PAST = "is level", "carries on straight", "carries on as a quadratic", "carries on as a cubic"
# A label no fitted factor holds, read to learn what ``predict`` gives a level it never saw.
_OTHER = object()

# What a name in the file may not be: C and C++ keywords, what <math.h> and <stdint.h> declare or
# define, and the words common compilers and system headers define as macros.
_MATH = """acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh erf erfc exp exp2
    expm1 fabs fdim floor fma fmax fmin fmod fpclassify frexp gamma hypot ilogb isfinite isgreater
    isgreaterequal isinf isless islessequal islessgreater isnan isnormal isunordered j0 j1 jn ldexp
    lgamma llrint llround log log10 log1p log2 logb lrint lround modf nan nearbyint nextafter
    nexttoward pow remainder remquo rint round scalbln scalbn scalb signbit signgam significand sin
    sincos sinh sqrt tan tanh tgamma trunc y0 y1 yn drem finite pow10 exp10 matherr"""
_RESERVED = frozenset(
    """alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t
    char32_t class co_await co_return co_yield compl complex concept const const_cast consteval
    constexpr constinit continue decltype default delete do double dynamic_cast else enum explicit
    export extern false final float for friend goto if imaginary import inline int long module
    mutable namespace new noexcept not not_eq nullptr operator or or_eq override private protected
    public register reinterpret_cast requires restrict return short signed sizeof static
    static_assert static_cast struct switch template this thread_local throw true try typedef
    typeid typename typeof typeof_unqual union unsigned using virtual void volatile wchar_t while
    xor xor_eq main std double_t float_t size_t NAN INFINITY HUGE MAXFLOAT DOMAIN SING
    OVERFLOW UNDERFLOW PLOSS TLOSS EDOM ERANGE NULL EOF TRUE FALSE BOOL CONST VOID IN OUT OPTIONAL
    ERROR I linux unix i386 near far small hyper interface min max assert errno stdin stdout stderr""".split()
) | {f"{name}{end}" for name in _MATH.split() for end in ("", "f", "l")}
_MACRO = re.compile(
    r"u?int(max|ptr|(_least|_fast)?\d+)_t|U?INT(MAX|PTR|(_LEAST|_FAST)?\d+)_(MIN|MAX|C|WIDTH)"
    r"|(PTRDIFF|SIZE|WCHAR|WINT|SIG_ATOMIC)_(MIN|MAX|WIDTH)"
    r"|FP_[A-Z]\w*|M_(E|(LN|LOG|SQRT|\d)\w+|\w*PI\w*)|HUGE_VAL\w*|MATH_ERR\w*|math_errhandling"
)
# An identifier, without the two underscores together that C++ keeps for itself.
_IDENTIFIER = re.compile("[A-Za-z](_?[A-Za-z0-9])*")


def is_free(name: str) -> bool:
    """Return whether ``name`` is a valid identifier free of C/C++ keywords and header macros."""
    return bool(_IDENTIFIER.fullmatch(name)) and not (name in _RESERVED or _MACRO.fullmatch(name))


class Names:
    """Allocator of unique, safe C/C++ identifiers of at most 63 characters for one header.

    C99 (section 5.2.4.1) guarantees significance only in the first 63 characters of an internal
    identifier.
    """

    def __init__(self, function: str, others: Iterable[str] = ()) -> None:
        self.function = function
        # Beside C's own words, the variables of the functions that take the user's names.
        self.taken = {function, "eta", "sum", "no_answer", *others}

    def of(self, value: Any, before: str = "") -> str:
        """Return a unique safe identifier for ``value``, prefixed with ``before`` if given.

        Keeps ``str(value)`` as-is when ``before`` is empty and it is already free; otherwise folds
        to ASCII alphanumerics (uppercased when ``before`` is uppercase) and appends a suffix on
        collisions.
        """
        text = str(value)
        if before or not _IDENTIFIER.fullmatch(text):
            plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
            text = re.sub("[^A-Za-z0-9]+", "_", f"{before}_{plain}").strip("_")
            text = text if text[:1].isalpha() else f"x{text}"
        text = text.upper() if before.isupper() else text
        name, tries = text[:63].rstrip("_"), 1
        while name in self.taken or not is_free(name):
            if _MACRO.fullmatch(name):
                text = f"x{text}"
            else:
                tries += 1
            end = f"_{tries}" if tries > 1 else ""
            name = f"{text[: 63 - len(end)].rstrip('_')}{end}"
        self.taken.add(name)
        return name

    def own(self, value: Any) -> str:
        """Return a unique safe identifier for ``value`` prefixed with the function name."""
        return self.of(value, f"{self.function}_")


@dataclass(frozen=True)
class Input:
    """One argument of the C function: a numeric value, or a factor level indexed into ``labels``.

    ``turn`` gives the endpoints of a closed curve's turn, ``stops`` the endpoints past which
    ``predict()`` refuses a value, and ``most`` the maximum magnitude allowed for a date or
    duration column. ``names`` holds the ``enum`` constants for ``labels``, plus a trailing
    constant for unseen levels when the model predicts for them.
    """

    column: Hashable
    name: str
    about: str
    labels: tuple = ()
    names: tuple[str, ...] = ()
    turn: tuple[float, float] | None = None
    stops: tuple[float, float] | None = None
    most: float = math.inf


@dataclass(frozen=True)
class Part:
    """Contribution of one model term to the linear predictor.

    ``curves`` holds one ``(m, 5)`` array per curve whose rows are ``[start, c0, c1, c2, c3]`` in
    powers of ``x - start``, with row 0 covering values below row 1's start; ``level`` marks a
    curve that is flat past both ends. ``line`` is ``None`` for a curve, and for a ``Numeric``
    term is the training reach from its start times its slope rounded up to a power of two (``0.0``
    when rows were not retained or the slope is zero). ``blank`` is the contribution of a blank
    numeric input, or ``NaN`` when ``predict()`` refuses blanks. ``values`` holds per-level
    contributions (unseen level last) for a factor term, or curve indices (``-1`` for none) for a
    curve by factor, which also sets ``by`` to the factor ``Input``.
    """

    name: str
    read: Input
    curves: tuple[NDArray, ...] = ()
    level: bool = False
    line: float | None = None
    blank: float = math.nan
    values: tuple = ()
    by: Input | None = None


@dataclass(frozen=True)
class Parts:
    """Exportable model representation: ordered inputs (offset last), terms, intercept and names."""

    inputs: tuple[Input, ...]
    parts: tuple[Part, ...]
    intercept: float
    offset: bool
    names: Names


@dataclass(frozen=True)
class Answer:
    """Specification of the value returned by one generated C scoring function.

    ``title`` describes the family, parameter (if any) and link for the header comment, ``reader``
    is the Python expression returning the same quantity, ``link`` is the link object, ``lines``
    are the C statements that map ``eta`` to the returned value, and ``but`` is an optional clause
    naming rows that ``reader`` blanks to ``NaN`` but the single-parameter C function cannot
    detect.
    """

    title: str
    reader: str
    link: Any
    lines: list[str]
    but: str = ""


def refuse(what: str, instead: str) -> NotImplementedError:
    """Return a ``NotImplementedError`` explaining why ``what`` cannot be written and what to do."""
    return NotImplementedError(f"to_c() cannot write {what}. {instead}")


def at(rows: NDArray, x: NDArray) -> NDArray:
    """Evaluate the piecewise cubic table ``rows`` at ``x``, matching the emitted C code."""
    row = rows[np.searchsorted(rows[1:, 0], x, side="right")]
    t = x - row[:, 0]
    return row[:, 1] + t * (row[:, 2] + t * (row[:, 3] + t * row[:, 4]))


def _own(model: Any, term: dict[str, Any]) -> tuple[NDArray, NDArray]:
    """Return ``term``'s fitted coefficients and the column centres subtracted during fitting."""
    from superglm.model.base import prediction_centred_state

    centre, own = prediction_centred_state(model.result)[1], term["beta_idx"]
    return model.result.beta[own], np.zeros(len(own)) if centre is None else centre[own]


def _read_term(model: Any, term: dict[str, Any]) -> Callable[[NDArray], NDArray]:
    """Return a callable reproducing ``predict()``'s linear-predictor contribution for ``term``."""
    from superglm.model.base import _centred_term_contribution, _score_prediction_term_exact

    centre = _own(model, term)[1]

    def read(values: NDArray) -> NDArray:
        column: Any = SimpleNamespace(column_array=lambda _: values)
        if np.any(centre):
            return _centred_term_contribution(term, column, model.result.beta, centre)
        return _score_prediction_term_exact(term, column, model.result.beta)

    return read


def _axis(spec: Any) -> tuple[list[float], tuple[int, int], Any, Any]:
    """Describe how a fitted curve runs along its covariate axis.

    Returns ``(places, (degree, tail_degree), stops, turn)``: break points where the polynomial
    may change (boundary endpoints first), interior and tail polynomial degrees, and the
    ``Input.stops`` and ``Input.turn`` endpoints if applicable.
    """
    straight, way = spec._term_kind == "piecewise", getattr(spec, "extrapolation", "extend")
    knots = spec._knots if straight else getattr(spec, "fitted_knots", ())
    lo, hi = map(float, spec._knots[[0, -1]] if straight else (spec._lo, spec._hi))
    points = [point.at for point in points_of(spec)]
    places = [lo, hi, *map(float, [*knots, *points, *cuts_of(spec)])]
    degree = 1 if straight else int(spec.degree)
    if way == "error":
        # The slack ``predict`` gives a value at an end (``_spline_runtime.prepare_eval_points``).
        slack = 1e-12 * max(1.0, abs(lo), abs(hi), abs(hi - lo))
        return places, (degree, 0), (lo - slack, hi + slack), None
    if getattr(spec, "period", None) is not None:
        return places, (degree, 0), None, (lo, hi)
    natural = isinstance(spec, CubicRegressionSpline | CardinalCRSpline | NaturalSpline)
    tail = 0 if way == "clip" else 1 if natural and degree == 3 else degree
    return places, (degree, tail), None, None


def _pieces(name: str, read: Callable[[NDArray], NDArray], axis: tuple, size: float) -> NDArray:
    """Recover ``Part.curves`` tables for ``read`` and verify them against ``read`` itself.

    ``axis`` is the tuple from ``_axis``, and ``size`` is the reference magnitude of the rest of
    the linear predictor used to scale the verification tolerance.
    """
    places, degrees, stops, turn = axis
    cuts, held = np.unique(places), places[:2] if stops or turn else (-np.inf, np.inf)
    span = np.ptp(cuts) or 1.0
    edges = np.concatenate([cuts[:1] - span, cuts, cuts[-1:] + span])
    starts, widths = np.concatenate([cuts[:1], cuts]), np.diff(edges)

    x = (edges[:-1] + np.outer([0.05, 0.3, 0.55, 0.8, 0.95], widths)).ravel()
    x = np.concatenate([x, cuts[[0, -1]] + span * np.array([-30.0, 30.0])])
    want = np.asarray(read(np.clip(x, *held))).reshape(len(x), -1)
    each = np.zeros((len(starts), 4, want.shape[1]))
    for piece, degree in zip((slice(1, -1), [0, -1]), degrees):
        start, width = starts[piece, None], widths[piece, None]
        if not start.size:  # a curve on one value has nothing between its ends
            continue
        share = (1.0 - np.cos(np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1))) / 2.0
        # The points float64 holds, not those asked for: far from zero the two differ. Where it holds
        # fewer in a piece than there are powers, some are read twice, and pinv takes least powers.
        last = np.nextafter(edges[1:][piece, None], -np.inf)
        points = np.minimum(edges[:-1][piece, None] + width * share, last)
        powers = ((points - start) / width)[:, :, None] ** np.arange(degree + 1)
        values = np.asarray(read(np.clip(points, *held).ravel())).reshape(*points.shape, -1)
        inverse = np.linalg.pinv(powers)
        fit = inverse @ values
        # The second step takes back what rounding cost the first: a digit, on an ordinary piece.
        each[piece, : degree + 1] = fit + inverse @ (values - powers @ fit)
    each /= widths[:, None, None] ** np.arange(4)[:, None]
    rows = np.stack([np.column_stack([starts, one]) for one in np.moveaxis(each, 2, 0)])

    gap = np.abs(np.column_stack([at(one, x) for one in rows]) - want)
    # A cubic's rounding, here and in ``predict``, grows as the cube of the distance past an end.
    far = np.maximum(1.0, np.abs(x - np.clip(x, cuts[0], cuts[-1])) / span) ** 3
    size += float(np.max(np.abs(want[:-2])))
    if not np.all(gap <= _EXACTNESS_TOLERANCE * size * far[:, None]):
        raise ValueError(
            f"to_c() reads {name!r} as cubic pieces between its knots, but the fitted curve "
            f"differs from them by up to {np.nanmax(gap):.3g}. Use export_rating_tables() instead."
        )
    return rows


def power_over(slope: float) -> int:
    """Return the least ``b`` with ``slope <= 2**b``, allowing for rounding.

    A slope fitted to data without noise lands within 5e-16 of a power of two. One processor can
    put it just above that power and another just below. The rounding allowance gives both
    the same ``b``, and so the same step width.
    """
    return math.ceil(math.log2(slope) - 1e-12)


def _slope(model: Any, term: dict[str, Any], read: Callable[[NDArray], NDArray]) -> NDArray:
    """Return piecewise-linear rows for a ``Numeric`` term, flat past any clamping endpoint."""
    (slope, *_), (centre, *_) = _own(model, term)
    low, high = term["spec"]._centred_values(np.array([-math.inf, math.inf]))
    first = next((end for end in (low, high) if np.isfinite(end)), centre)
    places = [(low, 0.0), (first, slope), (high, 0.0)]
    return np.array([[x, *read(np.array([x])), by, 0.0, 0.0] for x, by in places if np.isfinite(x)])


def _number_part(model: Any, term: dict[str, Any], names: Names, size: float) -> Part:
    """Build a ``Part`` for a numeric term: either a straight line or a piecewise cubic curve."""
    spec, column, read = term["spec"], term["name"], _read_term(model, term)
    unit, stops, turn, line = getattr(spec, "_dates_in", None), None, None, None
    about = ""
    if unit is not None:  # the fit does not keep which of the two a column held
        about = f"a date, counted in {unit!r} from 1970-01-01, or a duration in {unit!r}; "
    if type(spec) is Numeric:
        rows, line = _slope(model, term, read), 0.0
        if model._dm is not None:  # a fit that released its rows does not know where they ended
            held = own_blocks(model._groups, model._dm)[column].toarray()
            slope = float(np.max(np.abs(rows[:, 2])))
            far = float(np.max(np.abs(held - rows[0, 0])))
            line = math.ldexp(far, power_over(slope)) if slope else 0.0
        tails = [int(row[2] != 0.0) for row in rows[[0, -1]]]
        about += "a straight line"
        for k, way in ((0, "from"), (-1, "to")):
            if len(rows) > 1 and not tails[k]:
                about += f" {way} {float(rows[k, 0])!r}"
    else:
        axis = _, (degree, tail), stops, turn = _axis(spec)
        if degree > 3:
            what = f"{column!r}, a curve of degree {degree}"
            raise refuse(what, "Refit it with degree 3 or less.")
        rows, tails = _pieces(column, read, axis, size)[0], [tail, tail]
        about += f"a curve fitted from {float(rows[0, 0])!r} to {float(rows[-1, 0])!r}"
    if stops is not None:
        about += "; values outside this range return NAN"
    elif turn is not None:
        about += "; values outside this range wrap round into it"
    elif len(rows) == 1:
        about += " at every value"
    else:
        about += f"; below that it {_PAST[tails[0]]}, above it {_PAST[tails[1]]}"
    blank = math.nan
    if takes_blanks(spec):
        blank = float(read(np.array([math.nan]))[0])
        about += "; NAN stands for a blank"
    most = float(LAST_SECOND) if unit == "s" else math.inf
    name = "offset" if column == OFFSET else names.of(column)
    given = Input(column, name, about, turn=turn, stops=stops, most=most)
    level = not (stops or turn or any(tails))
    return Part(str(column), given, (rows,), level, line, blank)


def _by_level(read: Callable[[NDArray], NDArray], labels: list) -> list[float]:
    """Evaluate ``read`` at each label in ``labels``, returning ``NaN`` for refused labels."""
    try:
        return np.asarray(read(pd.Series(labels, dtype=object).to_numpy()), dtype=float).tolist()
    except ValueError:
        return [math.nan] if len(labels) == 1 else [_by_level(read, [one])[0] for one in labels]


def _labels(spec: Any) -> list:
    """Return the deduplicated known labels of a fitted factor or random-effect ``spec``.

    Expands merged groups to their original levels and includes levels known only from another
    piece of a splice (``_levels_elsewhere``).
    """
    levels = spec._ordered_levels if spec._term_kind == "ordered" else spec._levels
    if (grouping := getattr(spec, "_grouping", None)) is not None:
        return grouping._members_of(levels)
    return list(dict.fromkeys([*levels, *getattr(spec, "_levels_elsewhere", ())]))


def _level_part(model: Any, term: dict[str, Any], names: Names) -> Part:
    """Build a ``Part`` of per-level values for a categorical, ordered or random-effect term."""
    column, read = term["name"], _read_term(model, term)
    labels = _labels(term["spec"])
    known = [(k, v) for k, v in zip(labels, _by_level(read, labels)) if not math.isnan(v)]
    other = _by_level(read, [_OTHER])[0]
    name = names.of(column)
    before = f"{names.function}_{name}_"[:40].upper()
    shown = [label for label, _ in known]
    constants = [names.of(label, before) for label in shown]
    about = f"one of the {len(known)} levels named below"
    if math.isnan(other):
        about += "; any other number returns NAN"
    else:
        constants.append(names.of("any other", before))
        about += ", or any larger number for a level the model never saw; one below 0"
        about += " returns NAN" if LEVEL in shown else ", as for a blank, returns NAN"
    if LEVEL in shown:
        about += f"; a blank is {constants[shown.index(LEVEL)]}"
    given = Input(column, name, about, tuple(shown), tuple(constants))
    return Part(str(column), given, values=(*(value for _, value in known), other))


def _factor_part(model: Any, term: dict[str, Any], inputs: dict, size: float) -> Part:
    """Build a ``Part`` for a curve-by-factor interaction, with one curve per active level."""
    ispec, own = term["spec"], _own(model, term)[0]
    number, factor = (inputs[column] for column in ispec.parent_names)
    places, degrees, *_ = _axis(ispec._spline_spec)
    low, high = places[:2]
    # A level is held past its last claim, and taken back to none between the flat stretches.
    held = [
        *getattr(ispec, "_level_clip", {}).values(),
        *(f[1:] for f in ispec._spline_spec._flats),
    ]
    axis = (
        [*places, *np.clip(np.ravel(held), low, high).tolist()],
        degrees,
        *_axis(model._specs[number.column])[2:],
    )
    shares = ispec._blank_shares.get(ispec.cat_name, np.zeros((len(ispec._non_base), 0)))

    def read(x: NDArray) -> NDArray:
        curves = ispec.level_log_deviations(x, own)
        return np.column_stack([curves, curves @ shares])  # NEON: Last, what a blank reads.

    rows = _pieces(term["name"], read, axis, size)
    spec = model._specs[ispec.cat_name]
    labels = [*factor.labels, _OTHER]
    of = _by_level(lambda each: ispec.level_index(labelled(spec, each)), labels)
    if ispec.cat_name in ispec._blank_shares:
        of = [len(shares) if label == LEVEL else curve for label, curve in zip(labels, of)]
    of = [-1 if math.isnan(curve) else int(curve) for curve in of]
    return Part(term["name"], number, tuple(rows), blank=0.0, values=tuple(of), by=factor)


def parts_of(model: Any, names: Names, offset: str) -> Parts:
    """Extract ``Parts`` from a fitted ``SuperGLM``, refusing unsupported terms by name.

    ``model`` may also be the single-parameter adapter built for a ``SuperLSS`` parameter
    (``lss_c_header``). A non-empty ``offset`` adds a trailing ``offset`` input and supplies
    its source description for the header comment; an empty string omits it.
    """
    from superglm.model.base import _prediction_plan, prediction_centred_state

    intercept, _, rest = prediction_centred_state(model.result)
    plan = _prediction_plan(model)
    intercept += rest or 0.0
    names.taken |= {"offset"} if offset else set()
    parts: list[Part] = []
    with unseen_routing_quiet():
        for term in plan["features"]:
            spec = term["spec"]
            own = type(spec).__module__.partition(".")[0] == "superglm"
            if reads_numbers(spec):
                parts.append(_number_part(model, term, names, abs(intercept)))
            elif own and spec._term_kind in ("categorical", "ordered", "random_effect"):
                parts.append(_level_part(model, term, names))
            else:
                raise refuse(
                    f"{term['name']!r}, a term of the class {type(spec).__name__}",
                    "Refit it with one of superglm's own terms.",
                )
        inputs = {part.read.column: part.read for part in parts}
        for term in plan["interactions"]:
            ispec = term["spec"]
            if type(ispec) is not SplineCategorical or inputs[ispec.spline_name].labels:
                raise refuse(
                    f"the interaction {term['name']!r}",
                    "Of interactions it writes a curve of a number by a factor. Refit without this "
                    "one, or use export_rating_tables().",
                )
            own, centre = _own(model, term)
            intercept -= math.fsum(own * centre)
            parts.append(_factor_part(model, term, inputs, abs(intercept)))
    if offset:
        given = inputs.pop(OFFSET, Input(OFFSET, "offset", ""))
        about = f"added to the linear predictor, {offset}"
        inputs[OFFSET] = replace(given, about=f"{about}; {given.about}" if given.about else about)
    return Parts(tuple(inputs.values()), tuple(parts), float(intercept), bool(offset), names)
