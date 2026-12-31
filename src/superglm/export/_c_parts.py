"""NEON: A fitted ``SuperGLM`` as the parts a C header is written from.

NEON: ``parts_of`` walks the model's terms once into ``Parts``: the inputs of the function, under the
names ``Names`` gives them, and what each term adds to the linear predictor, as polynomials of a
number or as a value a level. Every value is read from the term's own prediction code, so blanks,
levels the model never saw and values past a curve's ends are ``predict``'s. A curve is read back
at as many points a piece as its polynomial has coefficients.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Hashable
from dataclasses import dataclass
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
from superglm.features.missing import labelled, own_blocks, reads_numbers, takes_blanks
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
_MATH = """acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh erf erfc exp exp2 expm1
    fabs fdim floor fma fmax fmin fmod fpclassify frexp gamma hypot ilogb isfinite isgreater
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
    static_assert static_cast struct switch template this thread_local throw true try typedef typeid
    typename typeof typeof_unqual union unsigned using virtual void volatile wchar_t while xor
    xor_eq main std
    double_t float_t int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t intptr_t
    uintptr_t intmax_t uintmax_t size_t
    NAN INFINITY HUGE MAXFLOAT DOMAIN SING OVERFLOW UNDERFLOW PLOSS
    TLOSS EDOM ERANGE NULL EOF TRUE FALSE BOOL CONST VOID IN OUT OPTIONAL ERROR I
    linux unix i386 near far small hyper interface min max assert errno stdin stdout stderr""".split()
) | {f"{name}{end}" for name in _MATH.split() for end in ("", "f", "l")}
_MACRO = re.compile(
    r"U?INT(MAX|PTR|(_LEAST|_FAST)?\d+)_(MIN|MAX|C|WIDTH)|(PTRDIFF|SIZE|WCHAR|WINT|SIG_ATOMIC)_M(AX|IN)"
    r"|FP_[A-Z]\w*|M_(E|(LN|LOG|SQRT|\d)\w+|\w*PI\w*)|HUGE_VAL\w*|MATH_ERR\w*|math_errhandling"
)
# An identifier, without the two underscores together that C++ keeps for itself.
_IDENTIFIER = re.compile("[A-Za-z](_?[A-Za-z0-9])*")


def is_free(name: str) -> bool:
    """NEON: Whether ``name`` is an identifier that means nothing to C, C++ or their headers."""
    return bool(_IDENTIFIER.fullmatch(name)) and not (name in _RESERVED or _MACRO.fullmatch(name))


class Names:
    """NEON: Gives each thing in the file an identifier of its own, 63 characters at most.

    C99 (5.2.4.1) tells two names apart by their first 63 characters.
    """

    def __init__(self, function: str) -> None:
        self.function = function
        # Beside C's own words, the variables of the functions that take the user's names.
        self.taken = {function, "eta", "sum", "no_answer"}

    def of(self, value: Any, before: str = "") -> str:
        """NEON: ``value`` where that is a free identifier, else its letters and digits and a number."""
        text = str(value)
        if before or not _IDENTIFIER.fullmatch(text):
            plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
            text = re.sub("[^A-Za-z0-9]+", "_", f"{before}_{plain}").strip("_")
            text = text if text[:1].isalpha() else f"x{text}"
        text = text.upper() if before.isupper() else text
        text = f"x{text}" if _MACRO.fullmatch(text) else text
        name, tries = text[:63].rstrip("_"), 1
        while name in self.taken or not is_free(name):
            tries += 1
            name = f"{text[: 62 - len(str(tries))].rstrip('_')}_{tries}"
        self.taken.add(name)
        return name

    def own(self, value: Any) -> str:
        """NEON: A name for ``value`` that starts with the function's."""
        return self.of(value, f"{self.function}_")


@dataclass(frozen=True)
class Input:
    """NEON: One argument of the function: a number, or a factor's level by its place in ``labels``.

    ``turn`` is the ends a closed curve is read round, ``stops`` the ends past which ``predict``
    refuses a value and ``most`` the size past which it takes one for no date. ``names`` are the
    levels' ``enum`` constants, with one more for any other level where the model predicts for it.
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
    """NEON: What one term adds to the linear predictor.

    ``curves`` holds a table a curve: rows of a start and the four coefficients of the powers of
    ``x - start``, the first row for every value below the second's start, and ``level`` says that
    it is flat past both ends. ``line`` is None for a curve, and for a plain number how far its line
    goes from its start on the rows the fit kept. ``blank`` is what a blank number adds, NaN where ``predict`` refuses
    one. ``values`` is a number a level, any other level last. A curve by factor has the factor as
    ``by`` and in ``values`` each level's curve.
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
    """NEON: A model as its inputs and its terms."""

    inputs: tuple[Input, ...]
    parts: tuple[Part, ...]
    intercept: float
    offset: str | None
    names: Names


def told(low: float, high: float) -> tuple[str, str]:
    """NEON: Both ends of a range, in six digits of it: far from zero that takes more of the number."""
    size = max(abs(low), abs(high)) / ((high - low) or 1.0)
    digits = min(17, 6 + max(0, math.ceil(math.log10(size or 1.0))))
    return f"{low:.{digits}g}", f"{high:.{digits}g}"


def refuse(what: str, instead: str) -> NotImplementedError:
    """NEON: The refusal of a model, or an option, the header cannot hold."""
    return NotImplementedError(f"NEON: to_c() cannot write {what}. {instead}")


def at(rows: NDArray, x: NDArray) -> NDArray:
    """NEON: The curve ``rows`` at ``x``, as the C evaluates it."""
    row = rows[np.searchsorted(rows[1:, 0], x, side="right")]
    t = x - row[:, 0]
    return row[:, 1] + t * (row[:, 2] + t * (row[:, 3] + t * row[:, 4]))


def _own(model: Any, term: dict[str, Any]) -> tuple[NDArray, NDArray]:
    """NEON: ``term``'s coefficients, and the centres the fit took off its columns."""
    from superglm.model.base import prediction_centred_state

    centre, own = prediction_centred_state(model.result)[1], term["beta_idx"]
    return model.result.beta[own], np.zeros(len(own)) if centre is None else centre[own]


def _read_term(model: Any, term: dict[str, Any]) -> Callable[[NDArray], NDArray]:
    """NEON: What ``predict`` adds for ``term`` at given values of its column."""
    from superglm.model.base import _centred_term_contribution, _score_prediction_term_exact

    centre = _own(model, term)[1]

    def read(values: NDArray) -> NDArray:
        column: Any = SimpleNamespace(column_array=lambda _: values)
        if np.any(centre):
            return _centred_term_contribution(term, column, model.result.beta, centre)
        return _score_prediction_term_exact(term, column, model.result.beta)

    return read


def _solved(
    read: Callable[[NDArray], NDArray], low: NDArray, high: NDArray, start: NDArray, degree: int
) -> NDArray:
    """NEON: ``read`` from each of ``low`` to its ``high`` as the powers of ``x - start``, by curve."""
    share, width = np.arange(degree + 1), high - low
    share = (1.0 - np.cos(np.pi * (share + 0.5) / (degree + 1))) / 2.0
    # The points float64 holds, not those asked for: far from zero the two differ. Where it holds
    # fewer below ``high`` than there are powers, some are read twice, and pinv takes least powers.
    x = np.minimum(low[:, None] + width[:, None] * share, np.nextafter(high, -np.inf)[:, None])
    powers = ((x - start[:, None]) / width[:, None])[:, :, None] ** np.arange(degree + 1)
    values = np.asarray(read(x.ravel())).reshape(*x.shape, -1)
    each = np.zeros((len(low), 4, values.shape[2]))
    each[:, : degree + 1] = np.linalg.pinv(powers) @ values
    return each / width[:, None, None] ** np.arange(4)[:, None]


def _pieces(
    name: str,
    read: Callable[[NDArray], NDArray],
    places: list[float],
    degrees: tuple[int, int],
    size: float,
) -> NDArray:
    """NEON: The rows (``Part.curves``) of ``read``, one table a curve, checked against ``read``.

    ``read`` is a polynomial between neighbours in ``places``, and another past either end of them;
    ``degrees`` are the two degrees.
    """
    cuts, (degree, tail) = np.unique(places), degrees
    span = np.ptp(cuts) or 1.0
    below, above = cuts[:1], cuts[-1:]
    each = [
        _solved(read, below - span, below, below, tail),
        _solved(read, cuts[:-1], cuts[1:], cuts[:-1], degree),
        _solved(read, above, above + span, above, tail),
    ]
    starts = np.concatenate([below, cuts])
    rows = np.stack(
        [np.column_stack([starts, one]) for one in np.moveaxis(np.concatenate(each), 2, 0)]
    )

    edges = np.concatenate([below - span, cuts, above + span])
    x = (edges[:-1] + np.outer([0.05, 0.3, 0.55, 0.8, 0.95], np.diff(edges))).ravel()
    x = np.concatenate([x, cuts[[0, -1]] + span * np.array([-30.0, 30.0])])
    want = np.asarray(read(x)).reshape(len(x), -1)
    gap = np.abs(np.column_stack([at(each, x) for each in rows]) - want)
    # A cubic's rounding, here and in ``predict``, grows as the cube of the distance past an end.
    far = np.maximum(1.0, np.abs(x - np.clip(x, cuts[0], cuts[-1])) / span) ** 3
    size += float(np.max(np.abs(want[:-2])))
    if not np.all(gap <= _EXACTNESS_TOLERANCE * size * far[:, None]):
        raise ValueError(
            f"NEON: to_c() reads {name!r} as cubic pieces between its knots, and its curve is not: "
            f"they miss it by up to {np.nanmax(gap):.3g}. Use export_rating_tables() for this model."
        )
    return rows


def _slope(model: Any, term: dict[str, Any], read: Callable[[NDArray], NDArray]) -> NDArray:
    """NEON: The rows of a number: a line, level past a value ``predict`` holds the number at."""
    (slope, *_), (centre, *_) = _own(model, term)
    low, high = term["spec"]._centred_values(np.array([-math.inf, math.inf]))
    first = next((end for end in (low, high) if np.isfinite(end)), centre)
    places = [(low, 0.0), (first, slope), (high, 0.0)]
    return np.array([[x, *read(np.array([x])), by, 0.0, 0.0] for x, by in places if np.isfinite(x)])


def _ends(spec: Any) -> tuple[float, float]:
    """NEON: The lowest and the highest value a built term's curve was fitted on."""
    knots = spec._knots if spec._term_kind == "piecewise" else (spec._lo, spec._hi)
    return float(knots[0]), float(knots[-1])


def _cuts(spec: Any) -> list[float]:
    """NEON: Every value at which a built term's curve may change its polynomial."""
    knots = spec._knots if spec._term_kind == "piecewise" else getattr(spec, "fitted_knots", ())
    points = [point.at for point in points_of(spec)]
    return [*_ends(spec), *map(float, [*knots, *points, *cuts_of(spec)])]


def _outside(spec: Any, degree: int) -> tuple[Any, Any, tuple[float, float], int]:
    """NEON: What a built term's curve of ``degree`` does past its ends.

    Its ``Input.stops`` and ``Input.turn``, the ends it is read inside, and the degree it has past
    them.
    """
    (lo, hi), way = _ends(spec), getattr(spec, "extrapolation", "extend")
    if way == "error":
        # The slack ``predict`` gives a value at an end (``_spline_runtime.prepare_eval_points``).
        slack = 1e-12 * max(1.0, abs(lo), abs(hi), abs(hi - lo))
        return (lo - slack, hi + slack), None, (lo, hi), 0
    if getattr(spec, "period", None) is not None:
        return None, (lo, hi), (lo, hi), 0
    natural = isinstance(spec, CubicRegressionSpline | CardinalCRSpline | NaturalSpline)
    tail = 0 if way == "clip" else 1 if natural and degree == 3 else degree
    return None, None, (-math.inf, math.inf), tail


def _number_part(model: Any, term: dict[str, Any], names: Names, size: float) -> Part:
    """NEON: The part of a term on a number: a slope, or a curve as cubic pieces."""
    spec, column, read = term["spec"], term["name"], _read_term(model, term)
    unit = getattr(spec, "_dates_in", None)
    about = ""
    if unit is not None:  # the fit does not keep which of the two a column held
        about = f"NEON: a date, counted in {unit!r} from 1970-01-01, or a duration in {unit!r}; "
    stops = turn = line = None
    if type(spec) is Numeric:
        rows, line = _slope(model, term, read), 0.0
        if model._dm is not None:  # a fit that released its rows does not know where they ended
            held = own_blocks(model._groups, model._dm)[column].toarray()
            line = float(np.max(np.abs(rows[:, 2])) * np.max(np.abs(held - rows[0, 0])))
        tails = [int(row[2] != 0.0) for row in rows[[0, -1]]]
        about += "NEON: a straight line"
    else:
        degree = 1 if spec._term_kind == "piecewise" else int(spec.degree)
        if degree > 3:
            what = f"{column!r}, a curve of degree {degree}"
            raise refuse(what, "Refit it with degree 3 or less.")
        stops, turn, held, tail = _outside(spec, degree)
        rows = _pieces(
            column, lambda x: read(np.clip(x, *held)), _cuts(spec), (degree, tail), size
        )[0]
        about += "NEON: a curve fitted from {} to {}".format(*told(*rows[[0, -1], 0]))
        tails = [tail, tail]
    if stops is not None:
        about += "; NEON: a value outside it returns NAN"
    elif turn is not None:
        about += "; NEON: a value outside it is read round the circle"
    elif len(rows) == 1:
        about += " at every value"
    else:
        (low, high), (below, above) = told(*rows[[0, -1], 0]), (_PAST[tail] for tail in tails)
        about += f"; NEON: below {low} it {below}, above {high} it {above}"
    blank = math.nan
    if takes_blanks(spec):
        blank = float(read(np.array([math.nan]))[0])
        about += "; NAN stands for a blank"
    name = "offset" if column == OFFSET else names.of(column)
    most = float(LAST_SECOND) if unit == "s" else math.inf
    given = Input(column, name, about, turn=turn, stops=stops, most=most)
    level = not (stops or turn or any(tails))
    return Part(str(column), given, (rows,), level, line, blank)


def _by_level(read: Callable[[NDArray], NDArray], labels: list) -> list[float]:
    """NEON: ``read`` at each of ``labels``, NaN for one that ``predict`` refuses."""
    try:
        return np.asarray(read(pd.Series(labels, dtype=object).to_numpy()), dtype=float).tolist()
    except ValueError:
        return [math.nan] if len(labels) == 1 else [_by_level(read, [one])[0] for one in labels]


def _level_part(model: Any, term: dict[str, Any], names: Names) -> Part:
    """NEON: The part of a factor, an ordered term or a random effect: a value a level."""
    column, read = term["name"], _read_term(model, term)
    labels = list(model.term_inference(column, with_se=False).levels)
    known = [(k, v) for k, v in zip(labels, _by_level(read, labels)) if not math.isnan(v)]
    other = _by_level(read, [_OTHER])[0]
    name = names.of(column)
    before = f"{names.function}_{name}_"[:40].upper()
    shown = [label for label, _ in known]
    constants = [names.of(label, before) for label in shown]
    about = f"NEON: one of the {len(known)} levels named below; any other number returns NAN"
    if not math.isnan(other):
        constants.append(names.of("any other", before))
        about = (
            f"NEON: one of the {len(known)} levels named below, or any larger number for a level "
        )
        about += "the model never saw; one below 0, as for a blank, returns NAN"
    given = Input(column, name, about, tuple(shown), tuple(constants))
    return Part(str(column), given, values=(*(value for _, value in known), other))


def _factor_part(model: Any, term: dict[str, Any], inputs: dict, size: float) -> Part:
    """NEON: The part of a curve by factor: a curve for each level that has one."""
    ispec, own = term["spec"], _own(model, term)[0]
    number, factor = (inputs[column] for column in ispec.parent_names)
    degree = int(ispec._spline_spec.degree)
    *_, held, tail = _outside(model._specs[ispec.spline_name], degree)
    clips = [end for pair in getattr(ispec, "_level_clip", {}).values() for end in pair]
    rows = _pieces(
        term["name"],
        lambda x: ispec.level_log_deviations(np.clip(x, *held), own),
        [*_cuts(ispec._spline_spec), *filter(math.isfinite, clips)],
        (degree, tail),
        size,
    )
    spec = model._specs[ispec.cat_name]
    labels = [*factor.labels, _OTHER]
    of = _by_level(lambda each: ispec.level_index(labelled(spec, each)), labels)
    of = [-1 if math.isnan(curve) else int(curve) for curve in of]
    return Part(term["name"], number, tuple(rows), blank=0.0, values=tuple(of), by=factor)


def parts_of(model: Any, function: str) -> Parts:
    """NEON: Walk the fitted ``model``'s terms once, refusing by name what the header cannot hold."""
    from superglm.export.rating_tables import _fit_used_offset
    from superglm.model.base import _prediction_plan, prediction_centred_state

    intercept, _, rest = prediction_centred_state(model.result)
    names, plan = Names(function), _prediction_plan(model)
    intercept += rest or 0.0
    offset = "offset" if _fit_used_offset(model) else None
    names.taken.add(offset or "")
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
    return Parts(tuple(inputs.values()), tuple(parts), float(intercept), offset, names)
