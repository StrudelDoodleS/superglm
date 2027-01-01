"""The row passes of a GLM fit for the shipped family and link pairs, a block of rows at a time.

A fit reads its response rows several times an iteration: the state (``eta``,
``mu`` and the deviance), the Fisher or observed working rows, and the range of
their weights.  Each of those is defined once, by NumPy code that takes any
family and link: ``irls_state.working_eta``, ``_family_link.working_mean``, the
family's ``deviance_unit`` and ``solvers.working_rows``.  The passes here
evaluate the same operations in the same order for the pairs of
``FamilyLinkPair.compiled_rows``, so every row they return has the reference's
bits.  (A Tweedie power that is not a float64 scalar takes the reference, which
rounds in the power's own type.)  They are faster because a block stays in a
core's cache, forms no row-length temporary, and is one of several run at once.

A block alternates two kinds of step.  Arithmetic runs in compiled loops that
call no function, so they vectorise.  Exponentials, logarithms and powers are
NumPy's, into block buffers: they are SIMD loops where the processor has them,
and the ones the reference calls.  The series Poisson's and Gamma's deviances
take near the response are compiled here too, since many short NumPy calls would
hold the interpreter lock.  A row no compiled formula holds (a ratio past
float64, a positive Tweedie response) is left to the reference itself.

Blocks depend on the number of rows alone and their sums are added in row order,
so no result depends on the number of threads.  A sum's terms are those of
``_utils.weighted_row_sum``; only the order they are added in differs.  They are
nonnegative, so either sum is within ``(h + 1) u`` of the exact one, relative,
for a summation tree of height ``h`` (Higham 2002, section 4.2).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.random
from numba import njit, types  # type: ignore[import-untyped]
from numpy.typing import NDArray

from superglm._family_link import pair_of, working_mean_band
from superglm._numba_compile import compile_closed
from superglm._parallel import even_rows, pooled_for
from superglm._row_arrays import row_array
from superglm._utils import weighted_row_sum
from superglm.distributions import (
    _VARIANCE_FLOOR,
    Binomial,
    Gamma,
    NegativeBinomial,
    Poisson,
    Tweedie,
)
from superglm.links import LogitLink, stabilize_eta

#: Rows from which a fit's passes come here: on fewer, the kernels cost more to load than they save.
MIN_ROWS = 1 << 16
# Rows a block takes, at least and at most: its buffers stay in a core's own cache, and its
# steps outlast handing the interpreter lock over between them.  Past a few threads the
# passes wait on that lock and on memory for longer than they compute.
_LEAST_BLOCK, _MOST_BLOCK = 1 << 15, 1 << 16
_MOST_THREADS = 4
# ``|(y - mu) / mu|`` up to which Poisson's and Gamma's deviances take their series, and
# its coefficients: the factors of Horner's rule, and the signed divisors of the powers.
_CLOSE = 0.125
_POISSON_SERIES = np.array([(-1.0 if n % 2 else 1.0) / (n * (n - 1)) for n in range(25, 1, -1)])
_GAMMA_SERIES = np.array([float(-n if n % 2 else n) for n in range(2, 26)])


# ── Compiled loops ───────────────────────────────────────────────────


@njit(cache=True, nogil=True, error_model="numpy")
def _outside(raw, low, high) -> int:  # pragma: no cover - compiled
    """How many predictors lie outside ``[low, high]``, those that are not finite among them."""
    count = 0
    for i in range(raw.size):
        count += not (low <= raw[i] <= high)
    return count


@njit(cache=True, nogil=True, error_model="numpy")
def _clip_predictor(raw, weight, low, high, out) -> None:  # pragma: no cover - compiled
    """``working_eta``: a row without weight and with no finite predictor stands at 0."""
    for i in range(raw.size):
        value = 0.0 if (weight[i] <= 0.0 and not abs(raw[i]) < math.inf) else raw[i]
        value = low if value < low else value
        out[i] = high if value > high else value


@njit(cache=True, nogil=True, error_model="numpy")
def _clip_mean(mean, low, high) -> None:  # pragma: no cover - compiled
    for i in range(mean.size):
        value = low if mean[i] < low else mean[i]
        mean[i] = high if value > high else value


@njit(cache=True, nogil=True, error_model="numpy")
def _ratio(y, mu, out) -> None:  # pragma: no cover - compiled
    """``y / mu``, or 1 (whose logarithm is 0) where the response is not positive."""
    for i in range(y.size):
        out[i] = y[i] / mu[i] if y[i] > 0.0 else 1.0


@njit(cache=True, nogil=True, error_model="numpy")
def _poisson_deviance(y, mu, log_ratio, out, close, left):  # pragma: no cover - compiled
    """Poisson's unit deviance, and how many rows of each list below it does not hold.

    ``close`` lists the rows that take the series, and ``left`` those whose ratio
    has no finite logarithm.
    """
    n_close = n_left = 0
    for i in range(y.size):
        positive = y[i] > 0.0
        near = positive and abs((y[i] - mu[i]) / mu[i]) <= _CLOSE
        value = y[i] * (log_ratio[i] - 1.0) + mu[i]
        out[i] = 2.0 * (value if positive else mu[i])
        close[n_close] = i
        n_close += near
        left[n_left] = i
        n_left += positive and not near and not abs(log_ratio[i]) < math.inf
    return n_close, n_left


@njit(cache=True, nogil=True, error_model="numpy")
def _poisson_series(y, mu, close, series, out) -> None:  # pragma: no cover - compiled
    """The rows of ``close``, by ``distributions._poisson_half_deviance``'s series."""
    for j in range(close.size):
        i = close[j]
        series[j] = (y[i] - mu[i]) / mu[i]
    for j in range(close.size):
        t, total = series[j], 0.0
        for k in range(_POISSON_SERIES.size):
            total = total * t + _POISSON_SERIES[k]
        series[j] = total
    for j in range(close.size):
        i = close[j]
        t = (y[i] - mu[i]) / mu[i]
        out[i] = 2.0 * ((mu[i] * t) * t * series[j])


@njit(cache=True, nogil=True, error_model="numpy")
def _gamma_deviance(y, mu, log_ratio, out, close, left):  # pragma: no cover - compiled
    """Gamma's unit deviance, with the lists of ``_poisson_deviance``."""
    n_close = n_left = 0
    for i in range(y.size):
        delta = (y[i] - mu[i]) / mu[i]
        near = abs(delta) <= _CLOSE
        out[i] = 2.0 * (delta - log_ratio[i])
        close[n_close] = i
        n_close += near
        left[n_left] = i
        n_left += not near and not (y[i] > 0.0 and abs(log_ratio[i]) < math.inf)
    return n_close, n_left


@njit(cache=True, nogil=True, error_model="numpy")
def _gamma_series(y, mu, close, series, out) -> None:  # pragma: no cover - compiled
    """The rows of ``close``, by ``kernels.gamma._vector_deviance_from_t``'s series."""
    for j in range(close.size):
        i = close[j]
        series[j] = (y[i] - mu[i]) / mu[i]
    for j in range(close.size):
        t, total = series[j], 0.0
        power = t * t
        for k in range(_GAMMA_SERIES.size):
            total += power / _GAMMA_SERIES[k]
            power *= t
        series[j] = total
    for j in range(close.size):
        out[close[j]] = 2.0 * series[j]


@njit(cache=True, nogil=True, error_model="numpy")
def _tweedie_zero_deviance(y, power, p, out, left) -> int:  # pragma: no cover - compiled
    """``2 mu**(2 - p) / (2 - p)``, a zero response's deviance, from ``power = mu**(2 - p)``.

    ``left`` lists the rows of a response that is not zero.
    """
    n_left = 0
    scale = 1.0 / (2.0 - p)
    for i in range(y.size):
        out[i] = 2.0 * power[i] * scale
        left[n_left] = i
        n_left += y[i] != 0.0
    return n_left


@njit(cache=True, nogil=True, error_model="numpy")
def _bernoulli_arguments(mu, low, high, chance, negated) -> None:  # pragma: no cover - compiled
    for i in range(mu.size):
        value = low if mu[i] < low else mu[i]
        value = high if value > high else value
        chance[i] = value
        negated[i] = -value


@njit(cache=True, nogil=True, error_model="numpy")
def _bernoulli_deviance(y, log_chance, log_rest, out) -> int:  # pragma: no cover - compiled
    """NEON: Unit deviance of a response of 0 or 1, and how many rows hold a share between."""
    shares = 0
    for i in range(y.size):
        out[i] = -2.0 * (y[i] * log_chance[i] + (1.0 - y[i]) * log_rest[i])
        shares += 0.0 < y[i] < 1.0
    return shares


@njit(cache=True, nogil=True, error_model="numpy")
def _weighted(weight, values, out) -> None:  # pragma: no cover - compiled
    """``weight * values``, an exact 0 on a row without weight."""
    for i in range(weight.size):
        out[i] = weight[i] * values[i] if weight[i] != 0.0 else 0.0


@njit(cache=True, nogil=True, error_model="numpy")
def _nb2_curvature(mu, theta, out) -> None:  # pragma: no cover - compiled
    """``mu theta / (mu + theta)`` by the smaller over the larger, whose product cannot overflow."""
    for i in range(mu.size):
        smaller = theta if mu[i] > theta else mu[i]
        larger = theta if mu[i] < theta else mu[i]
        out[i] = smaller / (smaller / larger + 1.0)


@njit(cache=True, nogil=True, error_model="numpy")
def _logit_curvature(chance, mu, floor, slope, out) -> None:  # pragma: no cover - compiled
    """``slope = p (1 - p)`` at the unclipped probability and ``slope**2 / V(mu)``."""
    for i in range(mu.size):
        rise = chance[i] * (1.0 - chance[i])
        variance = mu[i] * (1.0 - mu[i])
        variance = floor if variance < floor else variance
        slope[i] = rise
        out[i] = rise * (rise / variance)


@njit(cache=True, nogil=True, error_model="numpy")
def _fisher(y, mu, eta, weight, curvature, slope, W, z) -> None:  # pragma: no cover - compiled
    """``W = w curvature`` and ``z = eta + (y - mu) / slope``; a row of zero ``W`` keeps ``eta``."""
    for i in range(y.size):
        W[i] = weight[i] * curvature[i]
        response = eta[i] + (y[i] - mu[i]) / slope[i]
        z[i] = eta[i] if W[i] == 0.0 else response


@njit(cache=True, nogil=True, error_model="numpy")
def _gamma_observed(y, mu, eta, weight, tiny, W, z) -> int:  # pragma: no cover - compiled
    """``W = w y / mu`` and ``z = eta + (y - mu) / y``; counts the rows whose ``w y`` is not normal."""
    unsafe = 0
    for i in range(y.size):
        active = weight[i] > 0.0
        product = weight[i] * y[i]
        curvature = product / mu[i]
        response = eta[i] + (y[i] - mu[i]) / y[i]
        W[i] = curvature if active else 0.0
        z[i] = response if active else eta[i]
        unsafe += active and not (tiny <= product < math.inf)
    return unsafe


@njit(cache=True, nogil=True, error_model="numpy")
def _tweedie_observed(y, mu, eta, weight, power, p, W, z) -> None:  # pragma: no cover - compiled
    """``W = w mu**(1 - p) c`` and ``z = eta + (y - mu) / c``, ``c = (2 - p) mu + (p - 1) y``."""
    for i in range(y.size):
        curvature = (2.0 - p) * mu[i] + (p - 1.0) * y[i]
        W[i] = weight[i] * power[i] * curvature
        z[i] = eta[i] + (y[i] - mu[i]) / curvature


@njit(cache=True, nogil=True, error_model="numpy")
def _nb2_observed(y, mu, eta, weight, curvature, theta, W, z) -> int:  # pragma: no cover - compiled
    """NB2/log's observed rows, on ``curvature`` where the information rounds to 0.

    Counts the rows ``compute_observed_information_weights`` refuses.
    """
    refused = 0
    for i in range(y.size):
        smaller = theta if mu[i] > theta else mu[i]
        larger = theta if mu[i] < theta else mu[i]
        total = theta + mu[i]
        fisher = curvature[i] * weight[i]
        information = (weight[i] * smaller) * ((theta + y[i]) / total) * (larger / total)
        refused += not (
            abs(information) < math.inf
            and abs(y[i]) < math.inf
            and abs(mu[i]) < math.inf
            and abs(eta[i]) < math.inf
            and abs(weight[i]) < math.inf
        )
        response = eta[i] + (y[i] - mu[i]) / mu[i]
        response = eta[i] if fisher == 0.0 else response
        score = fisher * (response - eta[i])
        information = fisher if (information == 0.0 and fisher > 0.0) else information
        step = score / information
        W[i] = information
        z[i] = eta[i] + (step if information > 0.0 else 0.0)
    return refused


# One signature a kernel: closed to it, numba passes a writable operand as a read-only one.
_IN = types.Array(types.float64, 1, "C", readonly=True)
_OUT = types.Array(types.float64, 1, "C")
_LIST = types.Array(types.intp, 1, "C")
_F = types.float64
_SIGNATURES = {
    _outside: (_IN, _F, _F),
    _clip_predictor: (_IN, _IN, _F, _F, _OUT),
    _clip_mean: (_OUT, _F, _F),
    _ratio: (_IN, _IN, _OUT),
    _poisson_deviance: (_IN, _IN, _IN, _OUT, _LIST, _LIST),
    _poisson_series: (_IN, _IN, _LIST, _OUT, _OUT),
    _gamma_deviance: (_IN, _IN, _IN, _OUT, _LIST, _LIST),
    _gamma_series: (_IN, _IN, _LIST, _OUT, _OUT),
    _tweedie_zero_deviance: (_IN, _IN, _F, _OUT, _LIST),
    _bernoulli_arguments: (_IN, _F, _F, _OUT, _OUT),
    _bernoulli_deviance: (_IN, _IN, _IN, _OUT),
    _weighted: (_IN, _IN, _OUT),
    _nb2_curvature: (_IN, _F, _OUT),
    _logit_curvature: (_IN, _IN, _F, _OUT, _OUT),
    _fisher: (_IN, _IN, _IN, _IN, _IN, _IN, _OUT, _OUT),
    _gamma_observed: (_IN, _IN, _IN, _IN, _F, _OUT, _OUT),
    _tweedie_observed: (_IN, _IN, _IN, _IN, _IN, _F, _OUT, _OUT),
    _nb2_observed: (_IN, _IN, _IN, _IN, _IN, _F, _OUT, _OUT),
}


# What the passes of a family call, so a first fit compiles no other family's kernels.
_EVERY_FAMILY = (_outside, _clip_predictor, _clip_mean, _weighted, _fisher)
_OWN = {
    Poisson: (_ratio, _poisson_deviance, _poisson_series),
    Gamma: (_ratio, _gamma_deviance, _gamma_series, _gamma_observed),
    Tweedie: (_tweedie_zero_deviance, _tweedie_observed),
    NegativeBinomial: (_nb2_curvature, _nb2_observed),
    Binomial: (_bernoulli_arguments, _bernoulli_deviance, _logit_curvature),
}
_NO_ROWS = np.empty(0, dtype=np.intp)


def _warmup_family_rows() -> None:
    """Compile every kernel (called by ``superglm.warmup``)."""
    compile_closed(*_SIGNATURES.items())


# ── One block ────────────────────────────────────────────────────────


def _unit_deviance(family: Any, y: NDArray, mu: NDArray) -> tuple[NDArray, NDArray]:
    """``family.deviance_unit(y, mu)`` of one block, and the rows left to that method."""
    kind, none = type(family), _NO_ROWS
    if kind is NegativeBinomial:
        return family.deviance_unit(y, mu), none  # compiled, in chunks of its own
    if kind is Binomial:
        first, second, out, rest = np.empty((4, y.size))
        _bernoulli_arguments(mu, 1e-15, 1 - 1e-15, first, second)
        if _bernoulli_deviance(y, np.log(first, out=out), np.log1p(second, out=rest), out):
            return family.deviance_unit(y, mu), none
        return out, none
    out, work = np.empty((2, y.size))
    close, left = np.empty((2, y.size), dtype=np.intp)
    if kind is Tweedie:
        np.power(mu, 2.0 - family.p, out=work)
        return out, left[: _tweedie_zero_deviance(y, work, family.p, out, left)]
    rows, series = (
        (_poisson_deviance, _poisson_series)
        if kind is Poisson
        else (_gamma_deviance, _gamma_series)
    )
    _ratio(y, mu, out)
    np.log(out, out=work)
    n_close, n_left = rows(y, mu, work, out, close, left)
    if n_close:
        series(y, mu, close[:n_close], work, out)
    return out, left[:n_left]


def _fisher_block(
    family: Any, link: Any, y: NDArray, mu: NDArray, eta: NDArray, weight: NDArray, W, z
) -> None:
    kind, slope = type(family), mu
    if kind is Poisson:
        curvature = mu
    elif kind is Gamma:
        curvature = np.ones(y.size)
    elif kind is Tweedie:
        curvature = np.power(mu, 2.0 - family.p)
    else:
        curvature = np.empty(y.size)
        if kind is NegativeBinomial:
            _nb2_curvature(mu, float(family.theta), curvature)
        else:
            slope = np.empty(y.size)
            _logit_curvature(link.inverse(eta), mu, _VARIANCE_FLOOR, slope, curvature)
    _fisher(y, mu, eta, weight, curvature, slope, W, z)


# ── Passes over the rows ─────────────────────────────────────────────


def _covered(family: Any, link: Any, *rows: Any) -> bool:
    """Whether the passes evaluate this pair on these rows, or leave them to the reference."""
    first = rows[0]
    return (
        isinstance(first, np.ndarray)
        and first.size >= MIN_ROWS
        and all(
            isinstance(row, np.ndarray)
            and row.ndim == 1
            and row.size == first.size
            and row.dtype == np.float64
            and row.flags.c_contiguous
            for row in rows
        )
        and pair_of(family, link).compiled_rows
    )


def _run(family: Any, block: Callable[[int, int], Any], n_rows: int) -> list:
    """``block(start, stop)`` over the rows, its results in row order."""
    kernels = (*_EVERY_FAMILY, *_OWN[type(family)])
    compile_closed(*((kernel, _SIGNATURES[kernel]) for kernel in kernels))
    width = even_rows(n_rows, _LEAST_BLOCK, _MOST_BLOCK)
    with np.errstate(all="ignore"):
        return pooled_for(
            lambda start: block(start, min(start + width, n_rows)),
            list(range(0, n_rows, width)),
            6 * 8 * width,
            max_workers=_MOST_THREADS,
        )


def state_rows(
    family: Any,
    link: Any,
    eta_unclipped: NDArray,
    y: NDArray,
    weights: NDArray,
    deviance: float | None = None,
) -> tuple[NDArray, NDArray, float] | None:
    """``(eta, mu, deviance)`` of a state, or ``None`` for a pair or rows not covered.

    ``working_eta``, ``working_mean`` and the weighted sum of ``deviance_unit``,
    unless the caller already holds that sum as ``deviance``.  Where the clip moves
    no row, ``eta`` is ``eta_unclipped`` itself: a state freezes both.
    """
    if not _covered(family, link, eta_unclipped, y, weights):
        return None
    eta, mu = eta_unclipped, row_array(y.size)
    lowest, highest = stabilize_eta(np.array([-np.inf, np.inf]), link).tolist()
    least_mean, most_mean = working_mean_band(family, link) or (-math.inf, math.inf)
    inverse: Callable[..., Any] = np.exp
    if type(link) is LogitLink:
        import scipy.linalg
        from scipy.special import expit as inverse

    def clip(start: int, stop: int) -> None:
        rows = slice(start, stop)
        _clip_predictor(eta_unclipped[rows], weights[rows], lowest, highest, eta[rows])

    def block(start: int, stop: int) -> tuple[float, NDArray, bool]:
        rows = slice(start, stop)
        predictor, weight, mean = eta_unclipped[rows], weights[rows], mu[rows]
        moved = _outside(predictor, lowest, highest) > 0
        if moved:
            raw, predictor = predictor, np.empty(stop - start)
            _clip_predictor(raw, weight, lowest, highest, predictor)
        inverse(predictor, out=mean)
        _clip_mean(mean, least_mean, most_mean)
        if deviance is not None:
            return 0.0, _NO_ROWS, moved
        terms, left = _unit_deviance(family, y[rows], mean)
        _weighted(weight, terms, terms)
        terms[left] = 0.0
        return float(np.sum(terms)), left + start, moved

    totals, lists, moved = zip(*_run(family, block, y.size), strict=True)
    if any(moved):
        eta = row_array(y.size)
        _run(family, clip, y.size)
    if deviance is not None:
        return eta, mu, float(deviance)
    left = np.concatenate(lists)
    if left.size:
        totals += (weighted_row_sum(weights[left], family.deviance_unit, y[left], mu[left]),)
    return eta, mu, float(np.sum(totals))


def fisher_rows(
    family: Any, link: Any, y: NDArray, mu: NDArray, eta: NDArray, weights: NDArray
) -> tuple[NDArray, NDArray] | None:
    """The Fisher weights and response of ``working_rows._fisher_rows``, or ``None`` if not covered."""
    if not _covered(family, link, y, mu, eta, weights):
        return None
    W, z = row_array(y.size), row_array(y.size)

    def block(start: int, stop: int) -> None:
        rows = slice(start, stop)
        _fisher_block(family, link, y[rows], mu[rows], eta[rows], weights[rows], W[rows], z[rows])

    _run(family, block, y.size)
    return W, z


def observed_rows(
    family: Any, link: Any, y: NDArray, mu: NDArray, eta: NDArray, weights: NDArray
) -> tuple[NDArray, NDArray, bool] | None:
    """The observed weights and response, and whether they and the total weight are finite.

    ``None`` for a pair or rows not covered, and where a row leaves the ordinary
    range: Gamma's reference then repairs that row, and NB2's takes Fisher rows
    throughout.
    """
    kind = type(family)
    if kind not in (Gamma, Tweedie, NegativeBinomial):
        return None
    if not _covered(family, link, y, mu, eta, weights):
        return None
    W, z = row_array(y.size), row_array(y.size)

    def block(start: int, stop: int) -> tuple[float, bool, bool]:
        rows = slice(start, stop)
        inputs = y[rows], mu[rows], eta[rows], weights[rows]
        found = W[rows], z[rows]
        outside = 0
        if kind is Gamma:
            outside = _gamma_observed(*inputs, np.finfo(np.float64).tiny, *found)
        elif kind is Tweedie:
            power = np.power(mu[rows], 1.0 - family.p)
            _tweedie_observed(*inputs, power, family.p, *found)
        else:
            theta = float(family.theta)
            curvature = np.empty(stop - start)
            _nb2_curvature(mu[rows], theta, curvature)
            outside = _nb2_observed(*inputs, curvature, theta, *found)
        return float(np.sum(found[0])), bool(np.all(np.isfinite(found[1]))), outside > 0

    totals, finite, outside = zip(*_run(family, block, y.size), strict=True)
    if any(outside):
        return None
    return W, z, all(finite) and math.isfinite(sum(totals))
