"""Generate the declared severity families' Numba row kernels with SymPy.

    uv run python tools/generate_severity_families.py           # rewrite the modules
    uv run python tools/generate_severity_families.py --check   # exit 1 if any is stale

A :class:`Declaration` gives a family's log density in its natural parameters,
and its log survival and log CDF where they are closed form, written with the
primitives below.  Each law is differentiated to order 4, every packed entry
once from its parent (no expansion, which would reopen cancellations the
primitives closed), and printed as one ``@njit`` row loop per law writing
the plan's packed jet ``(J0, ..., Jp)`` (``Jk`` columns in
``itertools.combinations_with_replacement`` order) to a run-time order ``p``,
common subexpressions shared and each placed in the lowest level that reads
it, so a call at order ``p`` skips the levels above.  Additive terms of the log density free of every parameter become the
``carrier`` kernel, as the hand-written families split them.  The output,
``src/superglm/distributional/kernels/_declared/<name>.py``, imports only Numba,
NumPy, ``math`` and ``kernels._severity_primitives``; SymPy runs here only.

Kernel signatures: ``<law>(Y, P0..PK-1, D0..Dd-1[, M], order, J0..J4)`` with
``law`` one of ``density``, ``logsf``, ``logcdf`` (or a declaration's extra
law), ``Jk`` for ``k > order`` unread (pass ``(0, width)`` arrays, and none above the
declaration's ``max_order``); ``P`` the natural
parameters, ``D`` the declaration's per-row data (not differentiated; the
gamma's prior weight), ``M`` the density's row multiplier (frequency weights);
``carrier(Y, D.., M, J0)``.  The loops use ``error_model="numpy"``: a row whose
channels are not representable gets a non-finite entry, which marks it
invalid, and never raises.  They release the GIL (``nogil=True``) so that row
chunks on the worker pool run side by side, and each module lists its kernels in
``_POOLED_ROW_KERNELS``.

Primitives (SymPy rule here, Numba body in ``_severity_primitives``):
``softplus``, ``expit``, ``log1mexp``, ``invexpm1``, ``gdev``, ``gnorm``,
``ratio`` (``y/m`` as one division, printed inline), ``logratio``, ``side`` (the piece a
two-piece law is on, whose derivatives are zero), ``at_least`` (a term that marks a row the
kernel declines, ``0`` or NaN, whose derivatives are zero),
``psires``, ``sres`` (``gnorm``'s derivatives), ``lphi`` (``d^n log Phi``),
and SymPy's ``loggamma`` and ``polygamma``.  ``polygamma``,
``psires`` and ``sres`` of orders ``n <= 3``, and ``lphi`` of ``n <= 4``, at one
argument share one call of the jet functions ``polygamma_0123``,
``psires_0123``, ``sres_0123`` and ``log_ndtr_01234``, the last with the
kernel's run-time order, below which it skips its orders 3-4. The ordered
``log1mexp_exp`` and ``logsoftplus`` jets compose in the log cumulative hazard.
An :class:`Engine` (plan
interface I2) is a two-argument primitive ``engine(u, v, upper, order, out)``:
each generated row calls it once per argument pair, with the kernel's
run-time ``order`` and a non-literal tail so Numba compiles one copy of the
engine, not one per order and tail, and SymPy treats its
partials as functions whose derivatives are the next partials.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import inspect
import itertools
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp
from sympy.codegen.cfunctions import log1p
from sympy.core.function import ArgumentIndexError
from sympy.printing.pycode import PythonCodePrinter

KERNELS = Path(__file__).resolve().parents[1] / "src" / "superglm" / "distributional" / "kernels"
OUTPUT = KERNELS / "_declared"
PRIMITIVES = KERNELS / "_severity_primitives.py"
PRIMITIVES_MODULE = "superglm.distributional.kernels._severity_primitives"
MAX_ORDER = 4
LAWS = ("density", "logsf", "logcdf")

# ---------------------------------------------------------------- primitives


class softplus(sp.Function):  # noqa: N801
    nargs = 1

    def fdiff(self, argindex=1):
        return expit(self.args[0])


class expit(sp.Function):  # noqa: N801
    nargs = 1

    def fdiff(self, argindex=1):
        z = self.args[0]
        return expit(z) * expit(-z)


class log1mexp(sp.Function):  # noqa: N801
    nargs = 1

    def fdiff(self, argindex=1):
        return invexpm1(self.args[0])


class invexpm1(sp.Function):  # noqa: N801
    nargs = 1

    def fdiff(self, argindex=1):
        r = invexpm1(self.args[0])
        return -r * (1 + r)


class gdev(sp.Function):  # noqa: N801
    """``y/m - 1 - log(y/m)``; its partials never form ``1 + t`` from a rounded ``t``."""

    nargs = 2

    def fdiff(self, argindex=1):
        y, m = self.args
        return (y - m) / (y * m) if argindex == 1 else (m - y) / m**2


class ratio(sp.Function):  # noqa: N801
    """``y/m``, printed as one division; ``m``-derivatives keep the quotient, ``-ratio/m``."""

    nargs = 2

    def fdiff(self, argindex=1):
        y, m = self.args
        return 1 / m if argindex == 1 else -self / m


class logratio(sp.Function):  # noqa: N801
    """``log(y/m)``, centred where ``y`` is near ``m``."""

    nargs = 2

    def fdiff(self, argindex=1):
        y, m = self.args
        return 1 / y if argindex == 1 else -1 / m


class side(sp.Function):  # noqa: N801
    """``-1`` below zero, else ``1``: the piece a two-piece law is on, constant between its joins."""

    nargs = 1

    def fdiff(self, argindex=1):
        return sp.S.Zero


class at_least(sp.Function):  # noqa: N801
    """``0`` where ``x >= low``, else NaN: the row is marked for the array route, at no other cost."""

    nargs = 2

    def fdiff(self, argindex=1):
        return sp.S.Zero


class gnorm(sp.Function):  # noqa: N801
    nargs = 1

    def fdiff(self, argindex=1):
        a = self.args[0]
        return -sres(0, a) / a


class sres(sp.Function):  # noqa: N801
    """``a^(n+1) psires(n, a)``: bounded where ``psires`` is singular, so derivatives keep it."""

    nargs = 2

    def fdiff(self, argindex=2):
        if argindex != 2:
            raise ArgumentIndexError(self, argindex)
        n, a = self.args
        return ((n + 1) * sres(n, a) + sres(n + 1, a)) / a


class psires(sp.Function):  # noqa: N801
    nargs = 2

    def fdiff(self, argindex=2):
        if argindex != 2:
            raise ArgumentIndexError(self, argindex)
        n, a = self.args
        return psires(n + 1, a)


class _UnaryJet(sp.Function):
    """An order-indexed scalar derivative, emitted once per argument."""

    nargs = 2

    def fdiff(self, argindex=2):
        if argindex != 2:
            raise ArgumentIndexError(self, argindex)
        n, x = self.args
        return self.func(n + 1, x)


class lphi(_UnaryJet):  # noqa: N801
    """Derivatives of log Phi(x)."""


class log1mexp_exp(_UnaryJet):  # noqa: N801
    """Derivatives of log(1 - exp(-exp(w))) with respect to w."""


class logsoftplus(_UnaryJet):  # noqa: N801
    """Derivatives of log(log(1 + exp(z))) with respect to z."""


def _mp_log_ndtr(x):
    return mp.log(mp.ncdf(x)) if x < 0 else mp.log1p(-mp.ncdf(-x))


def _mp_log1mexp_exp(w):
    t = mp.exp(w)
    return mp.log(-mp.expm1(-t)) if t < 1 else mp.log1p(-mp.exp(-t))


def _mp_log_hazard_jet(function, n, x):
    # The value is x + O(exp(x)) on the left. Resolve that correction before
    # differencing it for the oracle's small second and higher derivatives.
    with mp.extraprec(max(0, int(-x / mp.log(2)))):
        return mp.diff(function, x, int(n))


def _mp_psires(n, a):
    n = int(n)
    if n == 0:
        return mp.digamma(a) - mp.log(a)
    return mp.polygamma(n, a) - (-1) ** (n - 1) * mp.factorial(n - 1) / a**n


MPMATH = {
    "softplus": lambda z: mp.log1p(mp.exp(z)),
    "expit": lambda z: 1 / (1 + mp.exp(-z)),
    "side": lambda z: -1 if z < 0 else 1,
    "at_least": lambda x, low: mp.mpf(0) if x >= low else mp.nan,
    "log1mexp": lambda t: mp.log(-mp.expm1(-t)) if t < 1 else mp.log1p(-mp.exp(-t)),
    "invexpm1": lambda t: 1 / mp.expm1(t),
    "gdev": lambda y, m: y / m - 1 - mp.log(y / m),
    "ratio": lambda y, m: y / m,
    "logratio": lambda y, m: mp.log(y / m),
    "gnorm": lambda a: a * mp.log(a) - a - mp.loggamma(a),
    "psires": _mp_psires,
    "sres": lambda n, a: a ** (int(n) + 1) * _mp_psires(n, a),
    "loggamma": mp.loggamma,
    "polygamma": lambda n, x: mp.polygamma(int(n), x),
    "lphi": lambda n, x: mp.diff(_mp_log_ndtr, x, int(n)),
    "log1mexp_exp": lambda n, w: _mp_log_hazard_jet(_mp_log1mexp_exp, n, w),
    "logsoftplus": lambda n, z: _mp_log_hazard_jet(lambda x: mp.log(mp.log1p(mp.exp(x))), n, z),
}
"""mpmath references of the primitives, by SymPy function name, for the oracles."""


@dataclass(frozen=True)
class Engine:
    """A two-argument special-function engine (plan interface I2) used as a primitive.

    ``name`` is an ``@njit`` function in ``module``,
    ``engine(u, v, upper, order, out)``, writing the value and then the partials
    in ``(u, v)`` of total order ``1..order`` (each block in
    ``combinations_with_replacement`` order) to ``out``, and NaN on rows outside
    its domain.  ``reference(u, v, upper)`` is its mpmath value, for oracles.
    An engine with ``work``, the name of a size constant in ``module`` (an
    integer, or a shape tuple), takes a trailing scratch array of that size,
    allocated once per kernel call.  A ``scaled`` engine writes
    ``v^q d^(p+q) engine/du^p dv^q`` in place of the plain partial: for a
    ``v`` whose every derivative is ``v`` times a factor, the chain rule then
    cancels ``v^q`` symbolically, and a kernel never forms ``v^-q`` (which
    overflows for small ``v``) or the powers of the parameters inside ``v``.
    A ``ratio_point`` engine reads ``v = u ratio(y, m)`` as the arguments
    ``(u, y, m)`` and forms ``v`` itself, so it can keep ``log v`` where the
    quotient leaves the normal range.  A ``level`` engine, ``engine(u, v, level(v,
    order), order)``, returns its partials to order 4 as one tuple; the kernel keeps
    ``level``'s value while ``v`` repeats from row to row.
    """

    name: str
    module: str
    reference: Callable | None = None
    work: str | None = None
    scaled: bool = False
    ratio_point: bool = False
    level: str | None = None

    def __call__(self, u, v, *, upper: bool):
        return engine_partial(self, upper, 0, 0)(u, v)


@functools.cache
def engine_partial(engine: Engine, upper: bool, p: int, q: int) -> type[sp.Function]:
    """SymPy function for ``d^(p+q) engine / du^p dv^q`` on one tail (times ``v^q`` if scaled)."""

    def fdiff(self, argindex=1):
        following = engine_partial(engine, upper, p + (argindex == 1), q + (argindex == 2))
        if engine.scaled and argindex == 2:
            # d(v^q T_q)/dv = (q v^q T_q + v^(q+1) T_(q+1))/v.
            return (q * self + following(*self.args)) / self.args[1]
        return following(*self.args)

    side = "upper" if upper else "lower"
    attributes = {"nargs": 2, "fdiff": fdiff, "engine": engine, "upper": upper, "orders": (p, q)}
    return type(f"{engine.name}_{side}_{p}_{q}", (sp.Function,), attributes)


def engine_mpmath(function: type[sp.Function]) -> Callable:
    """mpmath value of an engine partial, by differentiating its reference."""
    reference, upper = function.engine.reference, function.upper
    power = function.orders[1] if function.engine.scaled else 0
    return lambda u, v: (
        v**power * mp.diff(lambda a, b: reference(a, b, upper), (u, v), function.orders)
    )


# ---------------------------------------------------------------- declarations


@dataclass(frozen=True)
class Declaration:
    """A severity law in log space: callables of ``(y, *parameters, *data)`` giving SymPy expressions.

    With ``coordinates="log"`` the kernels differentiate in ``eta = log(theta)``
    and take ``eta`` as their parameters: a log-link family's predictor jets,
    with no chain rule to cancel through.
    """

    name: str
    parameters: tuple[str, ...]
    log_density: Callable[..., sp.Expr]
    log_survival: Callable[..., sp.Expr] | None = None
    log_cdf: Callable[..., sp.Expr] | None = None
    # Further laws by name, such as a tail through a second engine for another domain.
    extra_laws: tuple[tuple[str, Callable[..., sp.Expr]], ...] = ()
    data: tuple[str, ...] = ()
    real: tuple[str, ...] = ()
    coordinates: str = "natural"
    # The response's support: "positive", or "real" for a location family.
    support: str = "positive"
    # The highest jet order the kernels carry; a law whose windows or curvature
    # directions need no more than the row Hessian stops at 2.
    max_order: int = MAX_ORDER
    doc: str = ""


def _gamma_log_density(y, mean, cv, weight):
    shape = weight / cv**2
    return gnorm(shape) - shape * gdev(y, mean) - sp.log(y)


def _mp_log_gamma_tail(a, x, upper):
    if upper:
        return mp.log(mp.gammainc(a, x, mp.inf, regularized=True))
    return mp.log(mp.gammainc(a, 0, x, regularized=True))


# Scaled: the gamma's x = shape y/mean has x-derivatives x/mean, x/cv, ..., so the
# kernels' mean derivatives carry 1/mean^k alone, never y/mean^(k+1).  The engine forms
# x from (shape, y, mean): where y/mean or x is subnormal it keeps log x.
GAMMA_TAIL = Engine(
    "log_gamma_tail_ratio_scaled_into",
    "superglm.distributional.kernels._incomplete_gamma",
    reference=_mp_log_gamma_tail,
    work="WORK_SIZE",
    scaled=True,
    ratio_point=True,
)


def _gamma_tail(upper: bool):
    def tail(y, mean, cv, weight):
        # One division: 1/cv^2 alone can overflow where the weighted shape is finite.
        shape = ratio(weight, cv**2)
        return GAMMA_TAIL(shape, shape * ratio(y, mean), upper=upper)

    return tail


def _mp_gg_log_tail(w, q, upper):
    a = 1 / q**2
    return _mp_log_gamma_tail(a, a * mp.exp(q * w), upper)


# The gamma at shape ``a`` is the Prentice GG at ``q = a^(-1/2)``, ``w = log(y/mean)/q``.
GG_UNIFORM_TAIL = Engine(
    "gg_uniform_log_tail_with_scratch",
    "superglm.distributional.kernels._gg_uniform_tail",
    reference=_mp_gg_log_tail,
    work="SCRATCH_SHAPE",
)


def _gamma_uniform_tail(upper: bool):
    def tail(y, mean, cv, weight):
        q = cv / sp.sqrt(weight)
        # Centred: at a collapsing CV, w = log(y/mean)/q divides log's rounding by q.
        return GG_UNIFORM_TAIL(logratio(y, mean) / q, q, upper=upper)

    return tail


GAMMA = Declaration(
    name="gamma",
    parameters=("mean", "cv"),
    data=("weight",),
    log_density=_gamma_log_density,
    log_survival=_gamma_tail(True),
    log_cdf=_gamma_tail(False),
    extra_laws=(
        ("logsf_uniform", _gamma_uniform_tail(True)),
        ("logcdf_uniform", _gamma_uniform_tail(False)),
    ),
    doc=(
        "``GammaLS``'s row law in its own parameters: mean ``mean``, shape\n"
        "``weight/cv^2`` (prior weights reweight the law; pass ones and the\n"
        "weights as ``M`` for frequency weights).  The log tails are\n"
        "``log Q`` and ``log P`` of the incomplete-gamma engine at shape\n"
        "``weight/cv^2`` and point ``weight y/(mean cv^2)``; ``logsf_uniform`` and\n"
        "``logcdf_uniform`` are the same tails by Temme's uniform expansion at\n"
        "``q = cv/sqrt(weight)``, ``w = log(y/mean)/q``, on its domain."
    ),
)

GAMMA_LOG = replace(
    GAMMA,
    name="gamma_log",
    coordinates="log",
    doc=GAMMA.doc + "\nKernels in ``(log mean, log cv)``: ``GammaLS``'s predictor jets.",
)


def _normal_log_density(y, location, scale, root):
    """Without the constant ``-log(2 pi)/2``, which the caller adds to the carrier."""
    # The residual is standardized as one division before squaring: (y - location)^2
    # and scale^-2 can each leave the range where their quotient does not.
    return sp.log(root) - sp.log(scale) - ratio(root * (y - location), scale) ** 2 / 2


NORMAL = Declaration(
    name="normal",
    parameters=("location", "scale"),
    real=("location",),
    support="real",
    data=("root",),
    log_density=_normal_log_density,
    log_survival=lambda y, location, scale, root: lphi(0, ratio(root * (location - y), scale)),
    log_cdf=lambda y, location, scale, root: lphi(0, ratio(root * (y - location), scale)),
    doc=(
        "The normal law ``N(location, (scale/root)^2)``: ``GaussianLS``'s row law\n"
        "(``root`` the square root of a prior weight, one under frequency\n"
        "weights) and ``LogNormalLS``'s on ``log y``.  The log tails are\n"
        "``log Phi`` of the standardised point, from ``log_ndtr_01234``.  The law\n"
        "depends on ``y - location`` alone, so a caller may pass that\n"
        "difference as ``y`` with location zero to keep it exact."
    ),
)

PARETO_TAIL = Engine(
    "gpd_log_survival_into",
    "superglm.distributional.kernels._pareto_tail",
    reference=lambda t, xi, upper: -mp.log1p(xi * t) / xi if xi != 0 else -t,
)


def _pareto_log_density(y, scale, shape):
    """Marked outside ``0 <= shape <= 1``, the domain of ``GeneralizedParetoLSS``.

    ``log S`` and ``log(scale + shape y)`` are rounded apart and their derivatives nearly cancel
    at a negative shape's finite endpoint, by ``u/gap^3`` of the scale curvature at ``shape = -1``
    and a gap ``gap = 1 + shape y/scale``, where the array rows form one fraction.  A huge shape
    with a tiny ``scale/y`` underflows the tail engine's square of it before the shape scales it back.
    """
    marks = at_least(shape, 0) + at_least(1 - shape, 0)
    return -sp.log(scale + shape * y) + marks + PARETO_TAIL(y / scale, shape, upper=True)


GENERALIZED_PARETO = Declaration(
    name="generalized_pareto",
    parameters=("scale", "shape"),
    real=("shape",),
    log_density=_pareto_log_density,
    log_survival=lambda y, scale, shape: PARETO_TAIL(y / scale, shape, upper=True),
    doc=(
        "``GeneralizedParetoLSS``'s row law in ``(scale, shape)``: ``log S =\n"
        "-log1p(shape t)/shape`` at ``t = y/scale``, from the survival engine\n"
        "``kernels._pareto_tail``, which is analytic through ``shape = 0``; the\n"
        "log density is ``-log(scale + shape y) + log S``, marked at a shape\n"
        "outside ``[0, 1]``, which the family's domain excludes.  Every window\n"
        "reads the survival function, so there is no log-CDF law."
    ),
)


def _log_normal_mean_log_density(y, mean, scale):
    """The log-normal in ``(mean, scale)``, ``mu = log(mean) - scale^2/2``, on ``log y``.

    Without ``-log y - log(2 pi)/2``, which the caller's carrier holds.
    """
    return -sp.log(scale) - ratio(logratio(y, mean) + scale**2 / 2, scale) ** 2 / 2


LOG_NORMAL_MEAN = Declaration(
    name="log_normal_mean",
    parameters=("mean", "scale"),
    log_density=_log_normal_mean_log_density,
    max_order=3,
    doc=(
        "``LogNormalLS``'s row law in its mean form ``(mean, scale)``: the normal\n"
        "law of ``log y`` at ``mu = log(mean) - scale^2/2``.  The residual\n"
        "``log(y/mean) + scale^2/2`` is centred by ``logratio``, so a response near\n"
        "its mean keeps its digits.  Rows only: the windows chain the normal's tails."
    ),
)


def _two_piece_log_density(scale, skew, residual):
    """``-log(scale) - u^2/2``, ``u = z/(1 + side(z) skew)``, ``z = residual/scale``."""
    z = ratio(residual, scale)
    return -sp.log(scale) - ratio(z, 1 + side(z) * skew) ** 2 / 2


TWO_PIECE_LOCATION = Declaration(
    name="two_piece_location",
    parameters=("location", "scale", "skew"),
    real=("location", "skew"),
    support="real",
    log_density=lambda y, location, scale, skew: _two_piece_log_density(scale, skew, y - location),
    max_order=2,
    doc=(
        "The epsilon-skew two-piece normal in ``(location, scale, skew)``\n"
        "(Mudholkar and Hutson 2000; Arellano-Valle, Gomez and Quintana 2005):\n"
        "``TwoPieceNormalLSS``'s row law, and ``TwoPieceLogNormalLSS``'s on ``log y``.\n"
        "The piece, ``side(z)`` at ``z = (y - location)/scale``, is constant between\n"
        "the join at ``z = 0``, where the log density is continuously differentiable\n"
        "and its Hessian jumps; the right piece starts at the join.  Without the\n"
        "constant ``-log(2 pi)/2``, which the caller's carrier holds."
    ),
)


def _log_mean_loading(scale, skew):
    """``log K(scale, skew)``, ``K = E[exp(scale W)]``, as the log-sum-exp of its two pieces.

    Each piece is ``log(1 -/+ skew) + a^2/2 + log Phi(-/+ a)`` at ``a = scale (1 -/+ skew)``,
    the log of ``(1 -/+ skew) exp(a^2/2) Phi(-/+ a)``, which stays bounded in the far tail.
    """
    left = log1p(-skew) + (scale * (1 - skew)) ** 2 / 2 + lphi(0, -scale * (1 - skew))
    right = log1p(skew) + (scale * (1 + skew)) ** 2 / 2 + lphi(0, scale * (1 + skew))
    return left + softplus(right - left)


# Past this skew in magnitude a two-piece mean-form row is the array route's.  The loading's
# curvature is a difference that cancels ``1/(1 -+ skew)^2``, so the compiled error grows as
# ``u/(1 - skew)^2`` toward ``+1``, where the array rows' left piece carries its own small weight,
# and as ``u/(1 + skew)`` toward ``-1``, as the array rows' does.  At this limit that is about
# ``1e-12`` of the row's largest entry.  A skew past it needs a widened ``skew_bound``.
_MAX_COMPILED_SKEW = sp.Rational(99, 100)
# Below this scale too.  ``log K``, of size ``scale``, is rounding of its two pieces, so a score
# reads ``u/scale^2`` of its row by either formula, about ``1e-8`` here; further down the two
# routes' rounding differs, and a row's reading would turn on which route its chunk took.  The
# scale floor that needs this is one a fit sets itself, below the default ``0.01``.
_MIN_COMPILED_SCALE = sp.Rational(1, 10000)


def _two_piece_mean_log_density(y, mean, scale, skew):
    """The two-piece log-normal in ``(mean, scale, skew)``: ``mu = log(mean) - log K``."""
    residual = logratio(y, mean) + _log_mean_loading(scale, skew)
    marks = at_least(_MAX_COMPILED_SKEW - sp.Abs(skew), 0) + at_least(scale, _MIN_COMPILED_SCALE)
    return _two_piece_log_density(scale, skew, residual) + marks


TWO_PIECE_MEAN = Declaration(
    name="two_piece_mean",
    parameters=("mean", "scale", "skew"),
    real=("skew",),
    log_density=_two_piece_mean_log_density,
    max_order=2,
    doc=(
        "``TwoPieceLogNormalLSS``'s row law in its mean form ``(mean, scale, skew)``:\n"
        "the two-piece law of ``log y`` at ``mu = log(mean) - log K(scale, skew)``,\n"
        "``K = E[exp(scale W)]`` the mean loading, whose two pieces are combined by\n"
        "the log-sum-exp rule with ``log Phi`` from ``log_ndtr_01234``, so it is\n"
        "finite wherever the pieces are.  The residual ``log(y/mean) + log K`` is\n"
        "centred by ``logratio``.  Marked past a skew of ``99/100`` in magnitude and\n"
        "below a scale of ``1/10000``.\n"
        "Without the carrier's ``-log y - log(2 pi)/2``."
    ),
)

LOMAX = Declaration(
    name="lomax",
    parameters=("scale", "shape"),
    log_density=lambda y, s, a: sp.log(a) - sp.log(s) - (a + 1) * softplus(logratio(y, s)),
    log_survival=lambda y, s, a: -a * softplus(logratio(y, s)),
    log_cdf=lambda y, s, a: log1mexp_exp(0, sp.log(a) + logsoftplus(0, logratio(y, s))),
    doc=(
        "Lomax in monetary scale and positive tail exponent. The numerical wrapper owns\n"
        "the exact-zero limit and admission of tail derivatives; positive responses here."
    ),
)

LOG_LOGISTIC = Declaration(
    name="log_logistic",
    parameters=("scale", "shape"),
    log_density=lambda y, s, a: (
        sp.log(a) - sp.log(y) + a * logratio(y, s) - 2 * softplus(a * logratio(y, s))
    ),
    log_survival=lambda y, s, a: -softplus(a * logratio(y, s)),
    log_cdf=lambda y, s, a: -softplus(-a * logratio(y, s)),
    doc="Log-logistic (Fisk), natural scale/median and positive tail exponent; carrier -log(y).",
)

POISSON = Declaration(
    name="poisson",
    parameters=("mean",),
    log_density=lambda y, mean: y * sp.log(mean) - mean,
    doc="The Poisson law in its mean, zero counts included; the caller's carrier holds ``-log(y!)``.",
)


def _gamma_mixture_log_density(y, mean, high_share, mean_ratio, low_scale, high_scale):
    """Return the two-gamma log density via log-sum-exp, with the smaller mean fixed by ``mean``."""
    low_mean = mean / (1 + high_share * (mean_ratio - 1))
    low = sp.log(1 - high_share) + _gamma_log_density(y, low_mean, low_scale, 1)
    high = sp.log(high_share) + _gamma_log_density(y, mean_ratio * low_mean, high_scale, 1)
    return low + softplus(high - low)


GAMMA_MIXTURE = Declaration(
    name="gamma_mixture",
    parameters=("mean", "high_share", "mean_ratio", "scale"),
    log_density=lambda y, mean, share, ratio, scale: _gamma_mixture_log_density(
        y, mean, share, ratio, scale, scale
    ),
    doc=(
        "Two-component gamma mixture with a shared CV ``scale`` and overall mean ``mean``.\n"
        "Component weights are ``1 - high_share`` and ``high_share``, with means ``mean / D``\n"
        "and ``mean_ratio * mean / D`` where ``D = 1 + high_share * (mean_ratio - 1)``;\n"
        "the caller's carrier holds ``-log(y)``."
    ),
)

GAMMA_MIXTURE_SCALES = Declaration(
    name="gamma_mixture_scales",
    parameters=("mean", "high_share", "mean_ratio", "low_scale", "high_scale"),
    log_density=_gamma_mixture_log_density,
    doc=(
        "Two-component gamma mixture with separate group CVs ``low_scale`` and ``high_scale``;\n"
        "same overall-mean parametrisation and ``-log(y)`` carrier as ``gamma_mixture``."
    ),
)

_STUDENT_T_ENGINES = "superglm.distributional.kernels._student_t_engines"


def _mp_student_t_log_density(z, df, upper):
    constant = mp.loggamma((df + 1) / 2) - mp.loggamma(df / 2) - mp.log(df * mp.pi) / 2
    return constant - (df + 1) / 2 * mp.log1p(z * z / df)


def _mp_student_t_log_tail(z, df, upper):
    tail = mp.betainc(df / 2, 0.5, 0, df / (df + z * z), regularized=True) / 2
    return mp.log(tail if (z >= 0) == upper else 1 - tail)


STUDENT_T_DENSITY = Engine(
    "student_t_log_density",
    _STUDENT_T_ENGINES,
    reference=_mp_student_t_log_density,
    level="student_t_level",
)
STUDENT_T_TAIL = Engine(
    "student_t_log_tail_into", _STUDENT_T_ENGINES, reference=_mp_student_t_log_tail
)


def _student_t(engine: Engine, upper: bool = True):
    return lambda y, mean, scale, df, root: engine(ratio(root * (y - mean), scale), df, upper=upper)


STUDENT_T = Declaration(
    name="student_t",
    parameters=("mean", "scale", "df"),
    real=("mean",),
    support="real",
    data=("root",),
    log_density=lambda y, mean, scale, df, root: (
        sp.log(root) - sp.log(scale) + _student_t(STUDENT_T_DENSITY)(y, mean, scale, df, root)
    ),
    log_survival=_student_t(STUDENT_T_TAIL),
    log_cdf=_student_t(STUDENT_T_TAIL, upper=False),
    doc=(
        "Student-t row law and log tails for ``StudentTLSS`` with location ``mean``,\n"
        "scale ``scale / root`` (``root`` is the square root of a prior weight, or 1) and ``df``."
    ),
)


def _mp_lean_arcsinh(z, rho, upper):
    if not z:
        return mp.mpf(1)
    side = mp.sign(z)
    root = mp.sqrt((z + rho) ** 2 + 1 - rho**2)
    return side * mp.log((abs(z) + side * rho + root) / (1 + side * rho)) / z


LEAN_ARCSINH = Engine(
    "lean_arcsinh_into",
    "superglm.distributional.kernels._lean_arcsinh",
    reference=_mp_lean_arcsinh,
    work="WORK_SIZE",
)


def _shash_normal(y, location, scale, skew, tail):
    """Return ``W`` such that ``sinh(W)`` is standard normal under the median sinh-arcsinh law."""
    r = ratio(y - location, scale)
    return r * LEAN_ARCSINH(tail * r, skew, upper=True)


def _shash_log_density(y, location, scale, skew, tail):
    """Return ``log cosh(W) - sinh(W)**2 / 2 - log(R) - log(scale)`` without its additive constants.

    ``R**2 = (tail * r + skew)**2 + 1 - skew**2`` and ``dW/dr = 1 / R``. The caller's carrier
    holds the omitted constant ``1/4 - log(2) - log(2 * pi) / 2``.
    """
    w = _shash_normal(y, location, scale, skew, tail)
    log_cosh = softplus(2 * w) - w
    half_square = (sp.exp(2 * w) + sp.exp(-2 * w)) / 8
    square = (tail * ratio(y - location, scale) + skew) ** 2 + (1 - skew) * (1 + skew)
    return log_cosh - half_square - sp.log(square) / 2 - sp.log(scale)


def _shash_tail(sign: int):
    def tail_of(*arguments):
        w = _shash_normal(*arguments)
        return lphi(0, sign * (sp.exp(w) - sp.exp(-w)) / 2)

    return tail_of


SHASH = Declaration(
    name="shash",
    parameters=("location", "scale", "skew", "tail"),
    real=("location", "skew"),
    support="real",
    log_density=_shash_log_density,
    log_survival=_shash_tail(-1),
    log_cdf=_shash_tail(1),
    doc=(
        "Row kernels for the sinh-arcsinh normal (Jones and Pewsey 2009) in median coordinates:\n"
        "``sinh(W)`` is standard normal and ``y = location + scale * (sinh(tail * W) + skew * (cosh(tail * W) - 1)) / tail``."
    ),
)


_BOX_COX_ENGINES = "superglm.distributional.kernels._box_cox_engines"


def _mp_box_cox(x, power, upper):
    return mp.expm1(power * x) / power if power else x


def _mp_student_t_log_end(w, df, upper):
    if df >= 1e60:
        return mp.log(1 - mp.ncdf(-1 / abs(w)))
    return _mp_student_t_log_tail(1 / abs(w), df, False)


BOX_COX = Engine("box_cox_into", _BOX_COX_ENGINES, reference=_mp_box_cox)
STUDENT_T_END = Engine("student_t_log_end_into", _BOX_COX_ENGINES, reference=_mp_student_t_log_end)


def _box_cox_point(y, location, scale, power):
    return BOX_COX(logratio(y, location), power, upper=True) / scale


def _box_cox_log_density(y, location, scale, power, law, df, unit=1):
    """Log-density of the Box-Cox transform: ``law(z)`` plus Jacobian minus log truncation probability."""
    slope = power * logratio(y, location) - sp.log(y) - sp.log(unit * scale)
    kept = _box_cox_kept(y, location, scale, power, df)
    return slope + law(_box_cox_point(y, location, scale, power)) - kept


_NORMAL_DF = sp.Float(1e60)


def _box_cox_kept(y, location, scale, power, df=_NORMAL_DF):
    return STUDENT_T_END(scale * power, df, upper=False)


BOX_COX_T = Declaration(
    name="box_cox_t",
    parameters=("location", "scale", "power", "df"),
    real=("power",),
    log_density=lambda y, location, scale, power, df: _box_cox_log_density(
        y, location, scale, power, lambda z: STUDENT_T_DENSITY(z, df, upper=True), df
    ),
    log_survival=lambda *law: STUDENT_T_TAIL(_box_cox_point(*law[:4]), law[4], upper=True),
    log_cdf=lambda *law: STUDENT_T_TAIL(_box_cox_point(*law[:4]), law[4], upper=False),
    extra_laws=(("kept", _box_cox_kept),),
    doc=(
        "Row law for ``BoxCoxTLSS``. ``logsf`` and ``logcdf`` evaluate the untruncated Student-t\n"
        "tails at the transformed ``y``, before dividing by ``exp(kept)`` (the probability left\n"
        "above 0); ``kept`` ignores ``y``. The carrier is ``-log(y)``."
    ),
)

# Kept in the density rather than the carrier so both forms share carrier -log(y).
_ROOT_TWO_PI = sp.sqrt(2 * sp.pi).evalf(20)
BOX_COX_NORMAL = Declaration(
    name="box_cox_normal",
    parameters=("location", "scale", "power"),
    real=("power",),
    log_density=lambda y, location, scale, power: _box_cox_log_density(
        y, location, scale, power, lambda z: -(z**2) / 2, _NORMAL_DF, _ROOT_TWO_PI
    ),
    log_survival=lambda *law: lphi(0, -_box_cox_point(*law)),
    log_cdf=lambda *law: lphi(0, _box_cox_point(*law)),
    extra_laws=(("kept", _box_cox_kept),),
    doc=(
        "Row law for ``BoxCoxTLSS(heavy_tails=False)``: Cole and Green's LMS (Box-Cox normal)\n"
        "density, with untruncated normal ``logsf`` and ``logcdf`` and log truncation probability\n"
        "``kept``. The carrier is ``-log(y)``."
    ),
)

DECLARATIONS = (
    BOX_COX_NORMAL,
    BOX_COX_T,
    GAMMA,
    GAMMA_LOG,
    GAMMA_MIXTURE,
    GAMMA_MIXTURE_SCALES,
    NORMAL,
    GENERALIZED_PARETO,
    LOG_NORMAL_MEAN,
    TWO_PIECE_LOCATION,
    TWO_PIECE_MEAN,
    LOMAX,
    LOG_LOGISTIC,
    POISSON,
    STUDENT_T,
    SHASH,
)


@dataclass
class Derived:
    declaration: Declaration
    y: sp.Symbol
    theta: tuple[sp.Symbol, ...]
    data: tuple[sp.Symbol, ...]
    carrier: sp.Expr
    laws: dict[str, list[list[sp.Expr]]]
    seconds: float


def packed(k: int, order: int) -> list[tuple[int, ...]]:
    return list(itertools.combinations_with_replacement(range(k), order))


def jet(expression: sp.Expr, theta, max_order: int = MAX_ORDER) -> list[list[sp.Expr]]:
    """Packed derivatives of orders ``0..max_order``, each entry differentiated once from its parent."""
    cache = {(): expression}
    out = [[expression]]
    for order in range(1, max_order + 1):
        for key in packed(len(theta), order):
            cache[key] = sp.diff(cache[key[:-1]], theta[key[-1]])
        out.append([cache[key] for key in packed(len(theta), order)])
    return out


def derive(declaration: Declaration) -> Derived:
    start = time.perf_counter()
    y = (
        sp.Symbol("y", positive=True)
        if declaration.support == "positive"
        else sp.Symbol("y", real=True)
    )
    theta = tuple(
        sp.Symbol(name, real=True) if name in declaration.real else sp.Symbol(name, positive=True)
        for name in declaration.parameters
    )
    data = tuple(sp.Symbol(name, positive=True) for name in declaration.data)
    if declaration.coordinates == "log":
        theta = tuple(sp.Symbol(f"log_{name}", real=True) for name in declaration.parameters)
    law = tuple(sp.exp(t) for t in theta) if declaration.coordinates == "log" else theta
    density = declaration.log_density(y, *law, *data)
    terms = sp.Add.make_args(density)
    free = [term for term in terms if not term.free_symbols & set(theta)]
    order = declaration.max_order
    laws = {"density": jet(sp.Add(*[term for term in terms if term not in free]), theta, order)}
    tails = (("logsf", declaration.log_survival), ("logcdf", declaration.log_cdf))
    for kind, function in (*tails, *declaration.extra_laws):
        if function is not None:
            laws[kind] = jet(function(y, *law, *data), theta, order)
    return Derived(declaration, y, theta, data, sp.Add(*free), laws, time.perf_counter() - start)


# ---------------------------------------------------------------- printing


class _Printer(PythonCodePrinter):
    def _print_Rational(self, expr):
        return f"({expr.p}.0 / {expr.q}.0)"

    def _print_Integer(self, expr):
        return f"{int(expr)}.0"

    def _print_Pow(self, expr, rational=False):
        base, exponent = expr.as_base_exp()
        if exponent.is_Integer and exponent != 0:
            factors = " * ".join([self.parenthesize(base, 100)] * abs(int(exponent)))
            return f"({factors})" if exponent > 0 else f"(1.0 / ({factors}))"
        if exponent == sp.S.Half:
            return f"sqrt({self._print(base)})"
        return f"({self.parenthesize(base, 100)} ** {self.parenthesize(exponent, 100)})"

    def _print_Function(self, expr):
        name = type(expr).__name__
        if name == "ratio":
            return f"({self.parenthesize(expr.args[0], 50)}/{self.parenthesize(expr.args[1], 50)})"
        if name not in _PRIMITIVE_NAMES:
            raise ValueError(f"no Numba rule for {name}")
        return f"{name}({', '.join(self._print(argument) for argument in expr.args)})"


_PRIMITIVE_NAMES = (
    "softplus",
    "expit",
    "log1mexp",
    "invexpm1",
    "gdev",
    "logratio",
    "gnorm",
    "side",
    "at_least",
)
# Jet functions: callee and the number of derivatives ``n = 0..count-1`` it returns.
_JETS = {
    sp.polygamma: ("polygamma_0123", 4),
    psires: ("psires_0123", 4),
    sres: ("sres_0123", 4),
    lphi: ("log_ndtr_01234", 5),
    log1mexp_exp: ("log1mexp_exp_01234", 5),
    logsoftplus: ("logsoftplus_01234", 5),
}
_JET_COUNT = dict(_JETS.values())
# Jet functions that also take the kernel's run-time order, and may skip work above it.
_ORDERED_JETS = frozenset({"log_ndtr_01234", "log1mexp_exp_01234", "logsoftplus_01234"})
_PRINTER = _Printer({"fully_qualified_modules": False})


def _engine_index(p: int, q: int) -> int:
    order = p + q
    return order * (order + 1) // 2 + q


@dataclass
class _Statement:
    defines: tuple[sp.Symbol, ...]
    uses: frozenset
    lines: list[str]


def _calls(expressions: list[sp.Expr]):
    """Group jet-function and engine atoms by argument: ``{(callee, upper, args): {atom: index}}``."""
    groups: dict[tuple, dict[sp.Expr, int]] = {}
    for expression in expressions:
        # In structural order, not set order, so the groups are numbered the same under every hash seed.
        for atom in sorted(expression.atoms(sp.Function), key=sp.default_sort_key):
            if type(atom) in _JETS:
                n, argument = atom.args
                callee, count = _JETS[type(atom)]
                if not (n.is_Integer and 0 <= n < count):
                    raise ValueError(f"{atom}: {callee} stops at n = {count - 1}")
                key = (callee, None, (argument,))
                groups.setdefault(key, {})[atom] = int(n)
            elif hasattr(type(atom), "engine"):
                engine = type(atom).engine
                key = (engine, type(atom).upper, _engine_arguments(engine, atom.args))
                groups.setdefault(key, {})[atom] = _engine_index(*type(atom).orders)
    return groups


def _engine_arguments(engine: Engine, args: tuple) -> tuple:
    """An engine atom's printed arguments: ``(u, v)``, or ``(u, y, m)`` for a ratio point."""
    if not engine.ratio_point:
        return args
    u, v = args
    quotient = v / u
    if not isinstance(quotient, ratio):
        raise ValueError(f"{engine.name} reads v = u ratio(y, m), not {v}")
    return (u, *quotient.args)


_RESIDUAL, _PIECE = sp.Symbol("z"), sp.Symbol("piece")


def _bind_piece(expressions: list[sp.Expr]) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """``expressions`` reading ``z`` and ``side(z)`` as one symbol each, and ``z`` itself if any.

    CSE shares parts of a sum, so left to it one residual comes out under several associations,
    whose signs can differ within rounding of a join.  One symbol gives a row one piece.
    """
    atoms = set().union(*(expression.atoms(side) for expression in expressions))
    if not atoms:
        return expressions, []
    (atom,) = atoms
    rule = {atom: _PIECE, atom.args[0]: _RESIDUAL}
    return [expression.xreplace(rule) for expression in expressions], [atom.args[0]]


def emit_kernel(
    name: str,
    derived: Derived,
    targets: list[tuple[str, sp.Expr]],
    *,
    multiplied: bool,
    parametrised: bool = True,
):
    """One ``@njit`` row loop writing every ``(target, expression)``, CSE shared across them."""
    k, d = len(derived.theta) if parametrised else 0, len(derived.data)
    local = {derived.y: sp.Symbol("y")}
    local.update({s: sp.Symbol(f"p{j}") for j, s in enumerate(derived.theta)})
    local.update({s: sp.Symbol(f"d{j}") for j, s in enumerate(derived.data)})
    expressions = [expression.xreplace(local) for _, expression in targets]
    groups = _calls(expressions)
    outputs, arguments, preamble, engines = {}, [], [], set()
    for g, ((callee, upper, args), atoms) in enumerate(groups.items()):
        outputs.update({atom: sp.Symbol(f"c{g}_{index}") for atom, index in atoms.items()})
        arguments.extend(args)
        if isinstance(callee, Engine):
            engines.add(callee)
            order = max(sum(type(atom).orders) for atom in atoms)
            if callee.level is not None:
                preamble += [f"    v{g} = 1.0", f"    level{g} = {callee.level}(v{g}, order)"]
                continue
            preamble.append(f"    out{g} = np.empty({(order + 1) * (order + 2) // 2})")
            if callee.work is not None and "    work = " not in "".join(preamble):
                size = getattr(importlib.import_module(callee.module), callee.work)
                shape = tuple(map(int, size)) if isinstance(size, tuple) else int(size)
                preamble.append(f"    work = np.empty({shape})")
    # An outer jet can read an inner jet's value. _ordered puts its definition
    # before the first use and CSE shares the same value across all orders.
    for argument in arguments:
        for atom in argument.atoms(sp.Function) & outputs.keys():
            value = isinstance(atom, _UnaryJet) and atom.args[0] == 0
            if not value and getattr(atom, "orders", None) != (0, 0):
                raise ValueError("a nested jet argument must use a jet's or engine's value channel")
    arguments = [argument.xreplace(outputs) for argument in arguments]
    expressions = [expression.xreplace(outputs) for expression in expressions]
    expressions, residuals = _bind_piece(expressions)
    replacements, reduced = sp.cse(
        arguments + residuals + expressions, symbols=sp.numbered_symbols("t"), optimizations="basic"
    )
    reduced_arguments, reduced = reduced[: len(arguments)], reduced[len(arguments) :]
    reduced_residuals, reduced = reduced[: len(residuals)], reduced[len(residuals) :]
    statements = [
        _Statement(
            (symbol,), frozenset(value.free_symbols), [f"{symbol} = {_PRINTER.doprint(value)}"]
        )
        for symbol, value in [*replacements, *((_RESIDUAL, z) for z in reduced_residuals)]
    ]
    if residuals:
        statements.append(
            _Statement((_PIECE,), frozenset({_RESIDUAL}), [f"{_PIECE} = side({_RESIDUAL})"])
        )
    levels = 1 + max(_level(target) for target, _ in targets)
    position = 0
    for g, ((callee, upper, args), atoms) in enumerate(groups.items()):
        printed = [_PRINTER.doprint(a) for a in reduced_arguments[position : position + len(args)]]
        uses = frozenset().union(
            *(a.free_symbols for a in reduced_arguments[position : position + len(args)])
        )
        position += len(args)
        if isinstance(callee, Engine) and callee.level is not None:
            u, v = printed
            defines = tuple(sp.Symbol(f"c{g}_{index}") for index in range(15))
            lines = [
                f"if {v} != v{g}:",
                f"    v{g} = {v}",
                f"    level{g} = {callee.level}({v}, order)",
                f"{', '.join(map(str, defines))} = {callee.name}({u}, {v}, level{g}, order)",
            ]
            statements.append(_Statement(defines, uses, lines))
        elif isinstance(callee, Engine):
            # A run-time order and tail (``np.bool_``, not a literal) compile one engine copy.
            top = max(sum(type(atom).orders) for atom in atoms)
            order = "order" if top >= levels - 1 else f"min(order, {top})"
            order = order if parametrised else str(top)
            scratch = ", work" if callee.work is not None else ""
            call = sp.Symbol(f"call{g}")
            statements.append(
                _Statement(
                    (call,),
                    uses,
                    [
                        f"{callee.name}({', '.join(printed)}, np.bool_({upper}), {order}, out{g}{scratch})"
                    ],
                )
            )
            statements += [
                _Statement(
                    (sp.Symbol(f"c{g}_{index}"),),
                    frozenset({call}),
                    [f"c{g}_{index} = out{g}[{index}]"],
                )
                for index in sorted(set(atoms.values()))
            ]
        else:
            defines = tuple(sp.Symbol(f"c{g}_{n}") for n in range(_JET_COUNT[callee]))
            ordered = ""
            if callee in _ORDERED_JETS:
                ordered = ", order" if parametrised else ", 0"
            lines = [f"{', '.join(map(str, defines))} = {callee}({printed[0]}{ordered})"]
            statements.append(_Statement(defines, uses, lines))
    writes: list[list[str]] = [[] for _ in range(levels)]
    wanted: list[set] = [set() for _ in range(levels)]
    for (target, _), expression in zip(targets, reduced, strict=True):
        printed = _PRINTER.doprint(expression)
        writes[_level(target)].append(
            f"{target} = m * ({printed})" if multiplied else f"{target} = {printed}"
        )
        wanted[_level(target)] |= expression.free_symbols
    parameters = [f"P{j}" for j in range(k)] + [f"D{j}" for j in range(d)]
    signature = [
        "Y",
        *parameters,
        *(["M"] if multiplied else []),
        *(["order"] if parametrised else []),
        *_outputs(targets),
    ]
    lines = [
        "@njit(cache=True, nogil=True, error_model='numpy')",
        f"def {name}({', '.join(signature)}):",
        *preamble,
        "    for i in range(Y.shape[0]):",
        "        y = Y[i]",
        *[f"        p{j} = P{j}[i]" for j in range(k)],
        *[f"        d{j} = D{j}[i]" for j in range(d)],
        *(["        m = M[i]"] if multiplied else []),
    ]
    for level, block in enumerate(_ordered(statements, wanted)):
        if level:
            lines.append(f"{'    ' * (level + 1)}if order >= {level}:")
        lines += [f"{'    ' * (level + 2)}{line}" for line in (*block, *writes[level])]
    return "\n".join(lines) + "\n", engines


def _outputs(targets) -> list[str]:
    return list(dict.fromkeys(target.split("[", 1)[0] for target, _ in targets))


def _level(target: str) -> int:
    """Jet level of an output target ``J<level>[...]``."""
    return int(target[1 : target.index("[")])


def _ordered(statements: list[_Statement], wanted: list[set]) -> list[list[str]]:
    """Statement lines by jet level, every definition before its first use, else in CSE order.

    ``wanted[level]`` holds the symbols that level's targets read; a statement
    goes in the lowest level that needs it, so a lower-order call skips the rest.
    """
    defined_by = {symbol: index for index, s in enumerate(statements) for symbol in s.defines}
    level_of: dict[int, int] = {}
    for level, symbols in enumerate(wanted):
        stack = [defined_by[symbol] for symbol in symbols if symbol in defined_by]
        while stack:
            index = stack.pop()
            if index not in level_of:
                level_of[index] = level
                stack += [defined_by[s] for s in statements[index].uses if s in defined_by]
    done: set[int] = set()
    blocks: list[list[str]] = [[] for _ in wanted]

    def visit(index: int) -> None:
        if index in done:
            return
        done.add(index)
        # In index order, not set order, so the text is the same under every hash seed.
        for dependency in sorted(defined_by[s] for s in statements[index].uses if s in defined_by):
            visit(dependency)
        blocks[level_of[index]].extend(statements[index].lines)

    for index in sorted(level_of):
        visit(index)
    return blocks


def _jet_targets(channels: list[list[sp.Expr]], order: int) -> list[tuple[str, sp.Expr]]:
    targets = [("J0[i]", channels[0][0])]
    for level in range(1, order + 1):
        targets += [(f"J{level}[i, {j}]", e) for j, e in enumerate(channels[level])]
    return targets


def _callee_digest(dispatchers) -> str:
    """Digest of compiled callees' sources and the module constants they read."""
    parts = []
    for dispatcher in dispatchers:
        function = dispatcher.py_func
        parts.append(inspect.getsource(function))
        for name in function.__code__.co_names:
            value = function.__globals__.get(name)
            if hasattr(value, "py_func"):
                parts.append(_callee_digest([value]))
            elif isinstance(value, np.ndarray):
                # Arrays computed by LAPACK at import (such as quadrature nodes and weights)
                # can differ in their last digits across machines, so hash six significant digits.
                parts.append(f"{name}={[f'{v:.6g}' for v in value.ravel().tolist()]}")
            elif isinstance(value, int | float | tuple) or hasattr(value, "tolist"):
                parts.append(f"{name}={getattr(value, 'tolist', lambda: value)()!r}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


_CALLEE_LINE = re.compile(r'^_CALLEE_DIGEST = "[^"]*"$', re.MULTILINE)
# Kernel modules outside ``_declared`` that call compiled functions of another
# file: each carries the digest of those it imports, so editing one recompiles it.
PRIMITIVE_CALLERS = (
    "_box_cox_engines",
    "beta",
    "_dirichlet_numba",
    "_gamma_windows",
    "_incomplete_gamma",
    "_incomplete_beta",
    "_negative_binomial_windows",
    "_tweedie_numba",
    "_gg_log_tail",
    "_generalized_gamma_numba",
    "_gb2_rows",
)


def stamped_callers() -> dict[Path, str]:
    """Each primitive caller's text with its ``_CALLEE_DIGEST`` brought up to date."""
    files = {}
    for name in PRIMITIVE_CALLERS:
        module = importlib.import_module(f"superglm.distributional.kernels.{name}")
        callees = [
            value
            for _, value in sorted(vars(module).items())
            if hasattr(value, "py_func") and value.py_func.__module__ != module.__name__
        ]
        path = KERNELS / f"{name}.py"
        text = path.read_text()
        if not _CALLEE_LINE.search(text):
            raise RuntimeError(f"{path} has no _CALLEE_DIGEST line")
        files[path] = _CALLEE_LINE.sub(f'_CALLEE_DIGEST = "{_callee_digest(callees)}"', text)
    return files


def render(derived: Derived, primitives_text: str) -> str:
    """The module text: one kernel per law, to a run-time order ``<= MAX_ORDER``, and the carrier."""
    chunks, engines = [], set()
    for law, channels in derived.laws.items():
        text, used = emit_kernel(
            law,
            derived,
            _jet_targets(channels, derived.declaration.max_order),
            multiplied=law == "density",
        )
        chunks.append(text)
        engines |= used
    carrier, _ = emit_kernel(
        "carrier", derived, [("J0[i]", derived.carrier)], multiplied=True, parametrised=False
    )
    chunks.append(carrier)
    # The kernels release the GIL and run on the worker pool, inside a row chunk.
    kernels = ", ".join([*derived.laws, "carrier"])
    chunks.append(f"_POOLED_ROW_KERNELS = ({kernels},)\n")
    body = "\n\n".join(chunks)
    primitives = sorted(
        name for name in (*_PRIMITIVE_NAMES, *_JET_COUNT) if re.search(rf"\b{name}\(", body)
    )
    declaration = derived.declaration
    engine_digest = (
        _callee_digest(
            [
                getattr(importlib.import_module(e.module), name)
                for e in sorted(engines, key=lambda e: (e.module, e.name))
                for name in filter(None, (e.name, e.level))
            ]
        )
        if engines
        else ""
    )
    header = [
        f'"""Generated by ``tools/generate_severity_families.py`` from the ``{declaration.name}``'
        " declaration; do not edit by hand.",
        "",
        *declaration.doc.splitlines(),
        '"""',
        "",
        "# ruff: noqa",
        "# fmt: off",
        "",
        "from math import exp, expm1, lgamma, log, log1p, sqrt",
        "",
        "import numpy as np",
        "import numpy.random",
        "from numba import njit",
        "",
    ]
    if primitives:
        header.append(f"from {PRIMITIVES_MODULE} import {', '.join(primitives)}")
    for engine in sorted(engines, key=lambda e: (e.module, e.name)):
        names = ", ".join(filter(None, (engine.name, engine.level)))
        header.append(f"from {engine.module} import {names}")
    header += [
        "",
        f"PARAMETERS = {declaration.parameters!r}",
        f"DATA = {declaration.data!r}",
        f"COORDINATES = {declaration.coordinates!r}",
        f"LAWS = {tuple(derived.laws)!r}",
        f"MAX_ORDER = {declaration.max_order}",
        f'PRIMITIVES_DIGEST = "{hashlib.sha256(primitives_text.encode()).hexdigest()}"',
        f'ENGINES_DIGEST = "{engine_digest}"',
        "",
        "",
    ]
    return "\n".join(header) + body


def outputs() -> dict[Path, str]:
    """Every file the generator owns, with its current text."""
    primitives = PRIMITIVES.read_text()
    files = stamped_callers()
    for declaration in DECLARATIONS:
        files[OUTPUT / f"{declaration.name}.py"] = render(derive(declaration), primitives)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if a module is stale")
    arguments = parser.parse_args()
    files = outputs()
    stale = [path for path, text in files.items() if not path.exists() or path.read_text() != text]
    if arguments.check:
        for path in stale:
            print(f"{path} is stale; rerun the generator", file=sys.stderr)
        return 1 if stale else 0
    for path in stale:
        path.write_text(files[path])
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
