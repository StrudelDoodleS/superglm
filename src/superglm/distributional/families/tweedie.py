"""Tweedie location-scale-shape family for dense distributional fitting."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy import special
from scipy.special import expit

from superglm._tweedie import _compound_survival
from superglm.distributional.families._base import (
    array_digest,
    composed_second_direction,
    immutable,
    link_derivative_columns,
    link_inner_derivatives,
    natural_curvature_direction,
    readonly,
    scalar_response_row_count,
    second_direction_arrays,
    typed_plan,
    validated_float_response,
    validated_observation_response,
)
from superglm.distributional.families._predictors import TweediePredictors
from superglm.distributional.families._response_bounds import (
    ResponseBounds,
    bind_observation,
    bounded_channels,
    log_window_values,
    refuse_bounded,
)
from superglm.distributional.family import (
    _MEAN_DESCRIPTION,
    COMPLETE_OBSERVATION,
    FamilyCapabilities,
    FamilyLikelihoodPlan,
    InitialParameterState,
    NaturalLikelihoodEvaluation,
    ObservationContract,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
    _validated_derivative_order,
    _validated_parameter_matrix,
)
from superglm.distributional.kernels._common import (
    UnrepresentableLawError,
    _NumericalEvaluationError,
)
from superglm.distributional.kernels._tweedie_windows import (
    TweedieWindowWorkspace,
    _density_anchor,
    tweedie_window_jets,
)
from superglm.distributional.kernels.tweedie import (
    TweedieNumericalRefusal,
    evaluate_tweedie_rows,
    initialize_tweedie,
    tweedie_hessian_direction,
    tweedie_natural_fourth,
    tweedie_predictor_rows,
    tweedie_third_rows,
)
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
)
from superglm.links import Link, LogLink, between_walls, compiled_link_eligible


def _tweedie_variance(
    values: NDArray[np.float64], weights: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    mean, dispersion, power = values.T
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        mean_power = mean**power
        unweighted = dispersion * mean_power
        result = unweighted if weights is None else unweighted / weights
    tiny = np.finfo(float).tiny
    unsafe = (
        ~np.isfinite(mean_power)
        | (mean_power < tiny)
        | ~np.isfinite(unweighted)
        | (unweighted < tiny)
    )
    for index in np.flatnonzero(unsafe):
        # Raise only a bounded mantissa to the fractional power, then combine
        # dispersion and weight exponents before the final range rounding.
        mean_mantissa, mean_exponent = math.frexp(mean[index])
        fraction, exponent = math.modf(mean_exponent * power[index])
        dispersion_mantissa, dispersion_exponent = math.frexp(dispersion[index])
        weight_mantissa, weight_exponent = (
            (1.0, 0) if weights is None else math.frexp(weights[index])
        )
        mantissa = (
            mean_mantissa ** power[index] * 2.0**fraction * dispersion_mantissa / weight_mantissa
        )
        try:
            result[index] = math.ldexp(
                mantissa, int(exponent) + dispersion_exponent - weight_exponent
            )
        except OverflowError:
            result[index] = math.inf
    return readonly(result)


def _finite_wall(value: float, *, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError("power walls must be finite and strictly ordered inside (1, 2)")
    try:
        wall = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("power walls must be finite and strictly ordered inside (1, 2)") from exc
    if not math.isfinite(wall):
        raise ValueError(f"{name} power wall must be finite")
    return wall


@dataclass(frozen=True)
class BoundedPowerLink:
    """Logit link from an open configured power interval to the real line."""

    lower: float = 1.05
    upper: float = 1.95

    def __post_init__(self) -> None:
        lower = _finite_wall(self.lower, name="lower")
        upper = _finite_wall(self.upper, name="upper")
        if not 1.0 < lower < upper < 2.0:
            raise ValueError("power walls must be strictly ordered inside (1, 2)")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def _interior_values(self, value: NDArray, *, name: str) -> NDArray[np.float64]:
        try:
            values = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"{name} input must be finite and strictly between power walls"
            ) from exc
        if (
            not np.all(np.isfinite(values))
            or np.any(values <= self.lower)
            or np.any(values >= self.upper)
        ):
            raise ValueError(f"{name} input must be finite and strictly between power walls")
        return values

    def link(self, mu: NDArray) -> NDArray[np.float64]:
        values = self._interior_values(mu, name="link")
        return np.log(values - self.lower) - np.log(self.upper - values)

    def inverse(self, eta: NDArray) -> NDArray[np.float64]:
        probability = expit(np.asarray(eta, dtype=np.float64))
        return self.lower + (self.upper - self.lower) * probability

    def delta_inverse(self, eta: NDArray, eta_hat: NDArray) -> NDArray[np.float64]:
        """``inverse``'s tangent at ``eta_hat``, read at ``eta`` and kept between the walls."""
        tangent = self.inverse(eta_hat) + self.deriv_inverse(eta_hat) * (eta - eta_hat)
        return between_walls(tangent, self.lower, self.upper)

    def deriv(self, mu: NDArray) -> NDArray[np.float64]:
        values = self._interior_values(mu, name="derivative")
        return (self.upper - self.lower) / ((values - self.lower) * (self.upper - values))

    def deriv_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        """``span p q`` with ``q = 1 - p`` formed as ``expit(-eta)``, exact near the upper wall."""
        values = np.asarray(eta, dtype=np.float64)
        return (self.upper - self.lower) * expit(values) * expit(-values)

    def deriv2_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        """``span p q (q - p)`` with ``q = expit(-eta)``."""
        values = np.asarray(eta, dtype=np.float64)
        probability = expit(values)
        complement = expit(-values)
        return (self.upper - self.lower) * probability * complement * (complement - probability)

    def deriv3_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        """``span p q (1 - 6 p q)`` with ``q = 1 - p`` formed as ``expit(-eta)``."""
        values = np.asarray(eta, dtype=np.float64)
        probability = expit(values)
        complement = expit(-values)
        product = probability * complement
        return (self.upper - self.lower) * product * (1.0 - 6.0 * product)

    def deriv4_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        """``span p q (q - p)(1 - 12 p q)`` with ``q = expit(-eta)``."""
        values = np.asarray(eta, dtype=np.float64)
        probability = expit(values)
        complement = expit(-values)
        product = probability * complement
        return (
            (self.upper - self.lower)
            * product
            * (complement - probability)
            * (1.0 - 12.0 * product)
        )


_POISSON_TAIL_TOLERANCE = 1.0e-12
_MAX_POISSON_TERMS = 20_000
# ``exp`` of this pair spans every positive float64: below the first the
# distribution function is its zero mass and above the last it is one, so the
# pair brackets the quantile of any row without a search.
_LOG_QUANTILE_LOWER = -745.0
_LOG_QUANTILE_UPPER = 709.0
# Each end of a row's series window may omit half the tail tolerance.
_SERIES_TAIL_LEVEL = -math.log(0.5 * _POISSON_TAIL_TOLERANCE)
_SERIES_WINDOW_STEPS = 8
_SERIES_WINDOW_FLOOR = 1.0e-12
# The term axis of one series slab, in elements: a handful of arrays this size
# are alive while a slab is solved.
_SERIES_BLOCK_ELEMENTS = 1_000_000
# How much wider than its narrowest row a slab's term axis may be: the waste of
# one more slab against the waste of evaluating terms no row of it needs.
_SERIES_WIDTH_SPREAD = 1.1
_SERIES_WIDTH_SLACK = 2.0
# Below this share of the conditional mass the single-jump term carries the
# distribution function on its own, and its own gamma is the better start.
_SINGLE_JUMP_SHARE = 0.3
# A Householder step of order three converges quartically, so a step this small
# leaves a root error far below the float64 resolution of the answer.
_QUANTILE_STEP_TOLERANCE = 1.0e-5
_QUANTILE_BRACKET_TOLERANCE = 1.0e-13
# Enough for a row that never takes a Householder step to bisect the whole
# bracket down to the bracket tolerance; the loop leaves as soon as every row
# has settled, so the cap costs nothing on the rows that converge in three.
_QUANTILE_ITERATIONS = 200
# The windowed series is right to an absolute ``_POISSON_TAIL_TOLERANCE``, so
# near one it resolves a tail ``1 - p`` only to that over ``1 - p``.  Below the
# level where this passes ``_QUANTILE_TAIL_RTOL`` the quantile inverts the log
# survival function instead.
_QUANTILE_TAIL_RTOL = 1.0e-6
_QUANTILE_TAIL_LEVEL = _POISSON_TAIL_TOLERANCE / _QUANTILE_TAIL_RTOL
# The tail solve stops once ``log S(q)`` is this close to ``log(1 - p)``, or
# its bracket is a few float64 spacings of ``q`` wide.
_TAIL_LOG_TOLERANCE = 1.0e-10
_TAIL_BRACKET_SPACINGS = 8.0
# The bracket's first step is the smaller of the law's standard deviation and
# the start, and doubles on every move: it crosses the float64 exponent range
# well inside this many steps.
_TAIL_BRACKET_STEPS = 2200
_TAIL_ITERATIONS = 200
# The survival function is evaluated this many rows at a time, each chunk with
# its own window work budget (the window kernel's own row tile).
_TAIL_CHUNK_ROWS = 128
_TINY_PROBABILITY = 1.0e-300
_PROBABILITY_MARGIN = 1.0e-16


def _prior_weight_vector(weights: NDArray, n_observations: int) -> NDArray[np.float64]:
    """Per-row prior weights broadcast to the parameter rows of one call."""
    values = np.broadcast_to(np.asarray(weights, dtype=np.float64), (n_observations,))
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("prior weights must be finite and strictly positive")
    return values


def _compound_poisson_parameters(
    values: NDArray[np.float64], weights: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The compound Poisson-gamma rate, jump shape and jump scale of each row.

    A Tweedie row on ``1 < p < 2`` is the total of ``N ~ Poisson(rate)``
    independent ``Gamma(jump_shape, jump_scale)`` jumps (Jorgensen 1987).  A
    prior weight is the exponential-dispersion weight: it enters the row's law
    as the dispersion ``phi / w``, which scales the rate up and the jump scale
    down while leaving the mean where it is.
    """
    mean, dispersion, power = values[:, 0], values[:, 1], values[:, 2]
    tail_index = 2.0 - power
    jump_index = power - 1.0
    rate = weights * mean**tail_index / (dispersion * tail_index)
    jump_shape = tail_index / jump_index
    jump_scale = dispersion * jump_index * mean**jump_index / weights
    return rate, jump_shape, jump_scale


def _window_log_probability(
    lower: NDArray,
    upper: NDArray,
    values: NDArray[np.float64],
    prior: NDArray[np.float64],
    workspace: TweedieWindowWorkspace,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """``log P(lower < Y <= upper)`` per row on the window kernel, and the rows it refused."""
    refused = np.zeros(len(values), dtype=bool)

    def window(lo, hi, rows):
        jet = tweedie_window_jets(lo, hi, values[rows], prior[rows], order=0, _workspace=workspace)
        refused[rows] = ~np.isfinite(jet[0])
        return jet[0], None, None

    result = log_window_values(
        lower, upper, len(values), window, support_lower=0.0, atom_at_lower=True
    )
    return result, refused


def _window_refusal(workspace: TweedieWindowWorkspace) -> ValueError:
    reason = workspace.refusal_reason or workspace.gamma.refusal_reason or "range/convergence"
    return ValueError(f"Tweedie window numerical evaluation refused: {reason}")


def _tail_log_survival(
    q: NDArray[np.float64], values: NDArray[np.float64], weights: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``log P(Y > q)`` per row, the same whatever rows share the call, NaN where refused.

    The window kernel's endpoint budget covers one workspace, so each chunk of
    rows gets its own, and rows a chunk refused for that budget alone are
    evaluated again in halves.  A row's value depends on its own terms only.
    """
    result = np.empty(len(q))
    pending = [
        np.arange(start, min(start + _TAIL_CHUNK_ROWS, len(q)))
        for start in range(0, len(q), _TAIL_CHUNK_ROWS)
    ]
    while pending:
        rows = pending.pop()
        workspace = TweedieWindowWorkspace()
        value, refused = _window_log_probability(
            q[rows], np.full(len(rows), np.inf), values[rows], weights[rows], workspace
        )
        result[rows] = value
        if not refused.any():
            continue
        budget = workspace.gamma.evaluations >= workspace.gamma.max_evaluations
        if not budget or len(rows) == 1:
            result[rows[refused]] = np.nan
            continue
        again = rows[refused]
        pending += [half for half in np.array_split(again, 2) if half.size]
    return result


class TweedieSeriesBudgetError(UnrepresentableLawError):
    """A Tweedie law's compound Poisson series needs more terms than the family's budget.

    Past ``_MAX_POISSON_TERMS`` terms, or at a rate that is not finite, the omitted Poisson
    mass cannot be bounded by the tail tolerance, so the law is refused there.
    """


def _poisson_terms(rate_max: float) -> int:
    """The truncation point whose omitted Poisson mass is below the tail tolerance.

    Every omitted term contributes at most its own Poisson mass to the mixture,
    so the tail mass bounds the truncation error of the distribution function.
    """
    if not math.isfinite(rate_max):
        raise TweedieSeriesBudgetError(
            f"TweedieLSS refuses a compound Poisson rate of {rate_max:.6g}: the tail "
            f"mass beyond {_MAX_POISSON_TERMS} terms cannot be certified for a "
            "non-finite rate"
        )
    if rate_max < _MAX_POISSON_TERMS:
        floor_terms = max(5, int(rate_max + 8.0 * math.sqrt(max(rate_max, 1.0))) + 1)
        import scipy.spatial
        from scipy.stats import poisson

        tail_terms = float(poisson.isf(_POISSON_TAIL_TOLERANCE, rate_max))
        if math.isfinite(tail_terms):
            terms = max(floor_terms, int(tail_terms))
            if terms <= _MAX_POISSON_TERMS:
                return terms
    tail = float(special.gammainc(_MAX_POISSON_TERMS + 1, rate_max))
    if math.isfinite(tail) and tail <= _POISSON_TAIL_TOLERANCE:
        return _MAX_POISSON_TERMS
    raise TweedieSeriesBudgetError(
        f"TweedieLSS refuses a compound Poisson rate of {rate_max:.6g}: truncating the "
        f"series at {_MAX_POISSON_TERMS} terms leaves tail mass {tail:.3e}, above the "
        f"{_POISSON_TAIL_TOLERANCE:.0e} tolerance"
    )


def _series_window(
    rate: NDArray[np.float64], terms: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The Poisson orders a row keeps; the rest carry mass below the tolerance.

    Dunn & Smyth (2005, §4) sum only where the terms live. Each term is bounded
    by its Poisson mass, so the window ends where Chernoff's bound
    ``exp(-D(k))``, ``D(k) = k log(k / rate) - k + rate``, falls below half the
    tail tolerance on each side; ``D`` is convex, so Newton from outside the
    root converges monotonically.
    """
    level = _SERIES_TAIL_LEVEL
    spread = np.sqrt(2.0 * level * rate)
    upper = rate + spread + level
    for _ in range(_SERIES_WINDOW_STEPS):
        slope = np.log(upper / rate)
        upper = np.maximum(
            upper - (upper * slope - upper + rate - level) / slope, rate * (1.0 + 1.0e-6)
        )
    highest = np.clip(np.ceil(upper), 1.0, float(terms))
    reaches = rate > level
    if not np.any(reaches):
        return np.ones_like(highest), highest
    lower = np.clip(rate - spread - level, _SERIES_WINDOW_FLOOR, rate * (1.0 - 1.0e-6))
    for _ in range(_SERIES_WINDOW_STEPS):
        slope = np.log(lower / rate)
        step = (lower * slope - lower + rate - level) / slope
        lower = np.clip(lower - step, _SERIES_WINDOW_FLOOR, rate * (1.0 - 1.0e-6))
    lowest = np.clip(np.floor(np.where(reaches, lower, 0.0)) + 1.0, 1.0, highest)
    return lowest, highest


@dataclass(frozen=True)
class _SeriesBlock:
    """Rows sharing one Poisson term axis, terms first, rows second.

    Everything here depends on the row's parameters alone and not on where the
    series is evaluated, so one block is built once and reused by every
    iteration of a quantile solve.
    """

    shape: NDArray[np.float64]
    log_gamma_shape: NDArray[np.float64] | None
    mass: NDArray[np.float64]
    scale: NDArray[np.float64]
    atom: NDArray[np.float64]
    rate: NDArray[np.float64]
    jump_shape: NDArray[np.float64]

    def take(self, columns: NDArray[np.intp]) -> _SeriesBlock:
        gamma_shape = self.log_gamma_shape
        return _SeriesBlock(
            self.shape[:, columns],
            None if gamma_shape is None else gamma_shape[:, columns],
            self.mass[:, columns],
            self.scale[columns],
            self.atom[columns],
            self.rate[columns],
            self.jump_shape[columns],
        )


def _build_series_block(
    rate: NDArray[np.float64],
    jump_shape: NDArray[np.float64],
    jump_scale: NDArray[np.float64],
    lowest: NDArray[np.float64],
    highest: NDArray[np.float64],
    derivatives: bool,
) -> _SeriesBlock:
    width = int(np.max(highest - lowest)) + 1
    steps = np.arange(width, dtype=np.float64)[:, None]
    # When no row's window starts above the first order the orders are the same
    # column for every row, and the log factorial of the Poisson mass is one
    # column rather than a whole slab.
    order = 1.0 + steps if np.all(lowest == 1.0) else lowest + steps
    inside = order <= highest
    mass = np.where(inside, np.exp(order * np.log(rate) - rate - special.gammaln(order + 1.0)), 0.0)
    atom = np.exp(-rate)
    if np.any(lowest > 1.0):
        # Carry the dropped lower orders' whole Poisson mass on the window's first
        # term: their incomplete gammas are no smaller, so the sum stays a lower bound.
        mass[0] += special.gammaincc(lowest, rate) - atom
    shape = order * jump_shape
    # Only the density reads the log gamma of every term's shape; a lone
    # distribution-function call would pay for it and never use it.
    log_gamma_shape = special.gammaln(shape) if derivatives else None
    return _SeriesBlock(shape, log_gamma_shape, mass, jump_scale, atom, rate, jump_shape)


def _series_blocks(
    rate: NDArray[np.float64],
    jump_shape: NDArray[np.float64],
    jump_scale: NDArray[np.float64],
    rows: NDArray[np.intp],
    terms: int,
    *,
    derivatives: bool = False,
    from_first: bool = False,
) -> Iterator[tuple[NDArray[np.intp], _SeriesBlock]]:
    """Slabs of ``(rows, block)`` sharing a term axis of nearly one width.

    Rows are sorted by window width and cut where the widest row exceeds the
    narrowest by ``_SERIES_WIDTH_SPREAD``, or where the element budget is
    reached, so no slab evaluates a wide row's term count on narrow rows.
    With ``from_first`` every window starts at the first Poisson order.
    """
    lowest, highest = _series_window(rate[rows], terms)
    if from_first:
        lowest = np.ones_like(lowest)
    widths = highest - lowest + 1.0
    ordering = np.argsort(widths, kind="stable")
    rows, lowest, highest, widths = (
        rows[ordering],
        lowest[ordering],
        highest[ordering],
        widths[ordering],
    )
    start = 0
    while start < len(rows):
        spread = widths[start] * _SERIES_WIDTH_SPREAD + _SERIES_WIDTH_SLACK
        stop = max(int(np.searchsorted(widths, spread, side="right")), start + 1)
        width = int(widths[stop - 1])
        stop = min(stop, start + max(1, _SERIES_BLOCK_ELEMENTS // width))
        chunk = rows[start:stop]
        yield (
            chunk,
            _build_series_block(
                rate[chunk],
                jump_shape[chunk],
                jump_scale[chunk],
                lowest[start:stop],
                highest[start:stop],
                derivatives,
            ),
        )
        start = stop


def _dropping_rows(
    rate: NDArray[np.float64], rows: NDArray[np.intp], terms: int
) -> NDArray[np.intp]:
    """The rows whose series window starts past the first Poisson order.

    Such a window carries the dropped orders' mass, at most half the tail tolerance, on its
    first term, so near zero its distribution function is right only to that absolute amount.
    """
    return rows[_series_window(rate[rows], terms)[0] > 1.0]


def _block_distribution(block: _SeriesBlock, y: NDArray[np.float64]) -> NDArray[np.float64]:
    """``P(Y <= y)`` on the block's rows: one incomplete gamma per kept term."""
    ratio = y / block.scale
    total = block.atom + np.einsum("ij,ij->j", block.mass, special.gammainc(block.shape, ratio))
    return np.minimum(total, 1.0)


def _block_log_derivatives(
    block: _SeriesBlock, y: NDArray[np.float64]
) -> tuple[NDArray[np.float64], ...]:
    """``F`` and its first three derivatives in ``log y``, from one series pass.

    With ``r = y / scale`` each term ``mass * r**a exp(-r) / Gamma(a)`` is
    ``y f(y)``, and each ``log y`` derivative multiplies it by ``a - r``.
    """
    ratio = y / block.scale
    total = np.minimum(
        block.atom + np.einsum("ij,ij->j", block.mass, special.gammainc(block.shape, ratio)), 1.0
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        term = block.mass * np.exp(block.shape * np.log(ratio) - ratio - block.log_gamma_shape)
        centred = block.shape - ratio
        first = term.sum(axis=0)
        # Weighting before squaring keeps a vanished term at zero instead of
        # multiplying it by an overflowing square out in the far tail.
        weighted = term * centred
        second = weighted.sum(axis=0)
        third = np.einsum("ij,ij->j", weighted, centred) - ratio * first
    return total, first, second, third


def _block_start(block: _SeriesBlock, target: NDArray[np.float64]) -> NDArray[np.float64]:
    """``log q`` from a gamma matched to the row's conditional positive part.

    Two-moment gamma matching of the compound sum given at least one jump
    (Hardy 2004); deep in the left tail the exact single-jump
    ``Gamma(jump shape, jump scale)`` tail is used instead.
    """
    survive = -np.expm1(-block.rate)
    mean = block.rate * block.jump_shape * block.scale
    variance = block.rate * block.jump_shape * (1.0 + block.jump_shape) * block.scale**2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        conditional_mean = mean / survive
        # ``1 - survive`` is the atom exactly, so this form leaves the
        # correction on the atom rather than on a difference of two nearly
        # equal squares.
        conditional_variance = np.maximum(
            variance / survive - mean * mean * block.atom / (survive * survive),
            _TINY_PROBABILITY,
        )
        conditional = np.clip(
            (target - block.atom) / survive, _TINY_PROBABILITY, 1.0 - _PROBABILITY_MARGIN
        )
        single = block.rate * block.atom / survive
        share = np.where(single > 0.0, conditional / single, np.inf)
        lone = share < _SINGLE_JUMP_SHARE
        shape = np.where(lone, block.jump_shape, conditional_mean**2 / conditional_variance)
        scale = np.where(lone, block.scale, conditional_variance / conditional_mean)
        level = np.where(
            lone, np.clip(share, _TINY_PROBABILITY, 1.0 - _PROBABILITY_MARGIN), conditional
        )
    return np.clip(
        np.log(np.maximum(special.gammaincinv(shape, level) * scale, _TINY_PROBABILITY)),
        _LOG_QUANTILE_LOWER + 1.0,
        _LOG_QUANTILE_UPPER - 1.0,
    )


def _block_quantile(block: _SeriesBlock, target: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve ``F(q) = target`` on ``log q`` by a bracketed Householder iteration.

    Newton from the mode converges monotonically for a unimodal law (Giner &
    Smyth 2016), but a Tweedie density can be multimodal or unbounded at zero
    inside the power walls (Dunn & Smyth 2005, §8), so the iteration is
    bracketed with bisection fallback (``rtsafe``, Press et al. 2007, §9.4).
    The third-order Householder step's extra derivatives come from the same
    series pass.
    """
    rows = len(target)
    position = _block_start(block, target)
    lower = np.full(rows, _LOG_QUANTILE_LOWER)
    upper = np.full(rows, _LOG_QUANTILE_UPPER)
    previous = np.full(rows, _LOG_QUANTILE_UPPER - _LOG_QUANTILE_LOWER)
    answer = np.exp(position)
    active = np.arange(rows)
    for _ in range(_QUANTILE_ITERATIONS):
        if active.size == 0:
            break
        current = position[active]
        distribution, first, second, third = _block_log_derivatives(
            block.take(active), np.exp(current)
        )
        residual = distribution - target[active]
        beneath = residual < 0.0
        low = np.where(beneath, current, lower[active])
        high = np.where(beneath, upper[active], current)
        lower[active], upper[active] = low, high
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            denominator = (
                6.0 * first**3 - 6.0 * residual * first * second + residual * residual * third
            )
            numerator = 6.0 * residual * first * first - 3.0 * residual * residual * second
            step = np.where(denominator != 0.0, -numerator / denominator, -residual / first)
            proposed = current + step
            halve = (
                ~np.isfinite(proposed)
                | (proposed < low)
                | (proposed > high)
                | (np.abs(2.0 * residual) > np.abs(previous[active] * first))
            )
        proposed = np.where(halve, 0.5 * (low + high), proposed)
        previous[active] = np.abs(proposed - current)
        position[active] = proposed
        answer[active] = np.exp(proposed)
        magnitude = np.maximum(np.abs(current), 1.0)
        settled = (
            ~halve & (np.abs(proposed - current) <= _QUANTILE_STEP_TOLERANCE * magnitude)
        ) | (high - low <= _QUANTILE_BRACKET_TOLERANCE * magnitude)
        active = active[~settled]
    return answer


def _validated_probabilities(p: NDArray, n_observations: int) -> NDArray[np.float64]:
    probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (n_observations,))
    if (
        np.any(~np.isfinite(probabilities))
        or np.any(probabilities <= 0.0)
        or np.any(probabilities >= 1.0)
    ):
        raise ValueError("quantile probabilities must lie strictly inside (0, 1)")
    return probabilities


_CAPABILITIES = FamilyCapabilities(
    max_derivative_order=2,
    expected_information=False,
    cdf=True,
    quantile=True,
    random=False,
    response_mean=True,
    censored_response=True,
)


@dataclass(frozen=True)
class TweedieLikelihoodPlan:
    """The resolved positional weights bound to a Tweedie fit."""

    weights: ResolvedLikelihoodWeights
    observation: ObservationContract = COMPLETE_OBSERVATION
    response: NDArray[np.float64] | None = field(default=None, repr=False, compare=False)
    _response_digest: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_response_digest", "")
        if not isinstance(self.weights, ResolvedLikelihoodWeights):
            raise UnsupportedLikelihoodContractError(
                "Tweedie likelihood plan requires resolved likelihood weights"
            )
        if not isinstance(self.observation, ObservationContract) or (
            not self.observation.is_complete
            and (
                self.observation.bounds is None
                or self.observation.bounds.n_rows != len(self.weights.values)
            )
        ):
            raise UnsupportedLikelihoodContractError(
                "Tweedie likelihood plan has invalid observation rows"
            )
        if not self.observation.is_complete:
            if self.response is None:
                raise UnsupportedLikelihoodContractError(
                    "bounded Tweedie plans require original response thresholds"
                )
            response = immutable(self.response)
            if response.shape != self.weights.values.shape or not np.isfinite(response).all():
                raise UnsupportedLikelihoodContractError(
                    "bounded Tweedie response rows must be finite and match weights"
                )
            object.__setattr__(self, "response", response)
            object.__setattr__(
                self, "_response_digest", array_digest(b"TweedieLSS/bounded-response/v1", response)
            )

    @property
    def plan_identifier(self) -> str:
        if not self.observation.is_complete:
            bounds = self.observation.bounds
            assert bounds is not None  # checked when constructing a bounded plan
            return f"TweedieLSS/v2:{self.weights.digest}:{bounds.digest}:{self._response_digest}"
        return f"TweedieLSS/v1:{self.weights.digest}"

    def take(self, indices: NDArray[np.integer]) -> TweedieLikelihoodPlan:
        return type(self)(
            weights=self.weights.take(indices),
            observation=self.observation.take(indices),
            response=None if self.response is None else self.response[indices],
        )


def _validated_response(y: NDArray) -> NDArray[np.float64]:
    return validated_float_response(
        y, message="y must be a non-empty finite non-negative vector", lower=0.0
    )


def _validated_plan(plan: FamilyLikelihoodPlan, *, n_observations: int) -> TweedieLikelihoodPlan:
    return typed_plan(plan, TweedieLikelihoodPlan, n_observations, family_name="TweedieLSS")


def _observation_response(y, observation, weights):
    bounds = getattr(observation, "bounds", None)
    return validated_observation_response(
        y,
        censored=None if bounds is None else bounds.side != 0,
        exact_validator=_validated_response,
        input_positions=weights.input_positions,
    )


@dataclass(frozen=True)
class TweedieLSS(TweediePredictors):
    """Non-negative responses with mean, dispersion and variance-power predictors.

    Its parameters are ``mean``, ``dispersion`` and ``power``: use these as
    keywords in ``SuperLSS`` and as names in results and offsets. Their family
    helpers are ``family.mu(...)``, ``family.phi(...)`` and ``family.p(...)``.
    The mean and dispersion use log links; power uses a bounded link between
    the configured limits.

    For power between one and two, the distribution has a point mass at
    zero and a continuous positive part. At unit prior weight, variance is
    ``dispersion * mean**power``.

    Parameters
    ----------
    power_lower : float, default=1.05
        Lower bound on fitted power. Must be greater than one.
    power_upper : float, default=1.95
        Upper bound on fitted power. Must exceed ``power_lower`` and be less
        than two. The fitted power stays strictly between the two bounds.

    See Also
    --------
    SuperLSS : Construct and fit a model with these predictors.
    """

    # Its curvature directions take stacked (m, n, K) directions on one state evaluation.
    stacked_curvature_directions: ClassVar[bool] = True
    # On complete rows the expected cross-information between mean and dispersion is zero.
    orthogonal_scale: ClassVar[bool] = True
    # The compiled row kernels run on the pool, so the chunk stream stays on one thread.
    pools_rows: ClassVar[bool] = True
    # The response is zero or more, with a point mass at zero.
    response_support: ClassVar[ParameterSupport] = ParameterSupport(lower=0.0, lower_inclusive=True)

    power_lower: float = 1.05
    power_upper: float = 1.95

    def __post_init__(self) -> None:
        link = BoundedPowerLink(self.power_lower, self.power_upper)
        object.__setattr__(self, "power_lower", link.lower)
        object.__setattr__(self, "power_upper", link.upper)

    @property
    def parameters(self) -> tuple[ParameterSpec, ...]:
        return (
            ParameterSpec(
                "mean",
                LogLink(),
                "mean",
                ParameterSupport(lower=0.0),
                "observed",
                label="Mean",
                description=_MEAN_DESCRIPTION,
            ),
            ParameterSpec(
                "dispersion",
                LogLink(),
                "dispersion",
                ParameterSupport(lower=0.0),
                "observed",
                label="Dispersion",
                description="Dispersion (φ): the variance is φ times the mean to the power p.",
                raising="widens",
            ),
            ParameterSpec(
                "power",
                BoundedPowerLink(self.power_lower, self.power_upper),
                "power",
                ParameterSupport(lower=self.power_lower, upper=self.power_upper),
                "observed",
                label="Power",
                description=(
                    "Power (p): the variance is the dispersion times the mean to the power p."
                ),
                raising="neither",
            ),
        )

    default_prediction_parameters: ClassVar[tuple[str, ...]] = ("mean",)
    mean_parameter: ClassVar[str] = "mean"

    @property
    def default_prediction_name(self) -> str:
        return "conditional_mean"

    @property
    def capabilities(self) -> FamilyCapabilities:
        return _CAPABILITIES

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "TweedieLSS",
            "power_lower": self.power_lower,
            "power_upper": self.power_upper,
        }

    def response_boundaries(self, links: Sequence[Link]) -> tuple[tuple[str, ...], ...]:
        """All-zero rows drive the mean to 0 (log link) or the dispersion to infinity.

        With every response at zero the row log-likelihood is
        ``-w mu^(2-p) / (phi (2-p))``, which increases without bound as
        ``log mu -> -inf`` or ``log phi -> +inf``; the power predictor is
        bounded on its interior walls.
        """
        mean_link, dispersion_link, _power_link = tuple(links)
        return (
            ("zero",) if isinstance(mean_link, LogLink) else (),
            ("zero",) if isinstance(dispersion_link, LogLink) else (),
            (),
        )

    @staticmethod
    def _claim_information(start: NDArray) -> float:
        """Return one event's Fisher information on the log mean at ``(mean, dispersion, power)``: ``2 - power``."""
        return float(2.0 - start[2])

    def censored_recession(self, bounds: ResponseBounds) -> NDArray[np.bool_]:
        """Every censored row's likelihood is monotone in the mean, and in nothing else."""
        return np.column_stack((bounds.side != 0, np.zeros((bounds.n_rows, 2), dtype=bool)))

    def bind_likelihood(
        self,
        y: NDArray,
        weights: ResolvedLikelihoodWeights,
        observation: ObservationContract,
    ) -> TweedieLikelihoodPlan:
        if not isinstance(weights, ResolvedLikelihoodWeights):
            raise UnsupportedLikelihoodContractError(
                "TweedieLSS requires resolved likelihood weights"
            )
        if len(weights.values) != scalar_response_row_count(y):
            raise UnsupportedLikelihoodContractError(
                "Tweedie response rows do not match resolved likelihood-weight rows"
            )
        response = _observation_response(y, observation, weights)
        observation = bind_observation(
            observation,
            response,
            weights,
            support_lower=0.0,
            atom_at_lower=True,
            family_name="TweedieLSS",
        )
        return TweedieLikelihoodPlan(
            weights=weights,
            observation=observation,
            response=None if observation.is_complete else response,
        )

    def initialize(self, y: NDArray, plan: FamilyLikelihoodPlan) -> InitialParameterState:
        tweedie_plan = _validated_plan(plan, n_observations=scalar_response_row_count(y))
        response = _observation_response(y, tweedie_plan.observation, tweedie_plan.weights)
        if tweedie_plan.response is not None and not np.array_equal(
            response, tweedie_plan.response
        ):
            raise UnsupportedLikelihoodContractError(
                "Tweedie response does not match its bounded likelihood plan"
            )
        if not tweedie_plan.observation.is_complete:
            bounds = tweedie_plan.observation.bounds
            assert bounds is not None
            response = response.copy()
            rows = bounds.censored_rows()
            low, high = bounds.observed_window(response, rows)
            low = np.maximum(low, 0.0)
            # A finite admissible representative affects ONLY initialization.
            # Preserve atom-only rows; right zero gets a positive representative.
            representative = np.where(
                np.isfinite(high), low / 2 + high / 2, low + np.maximum(1.0, np.abs(low))
            )
            representative = np.where(high == 0, 0.0, representative)
            response[rows] = representative
            if not np.any(response > 0) or np.all(response == response[0]):
                # A boundary optimum is disclosed by the ordinary fit controller.
                # Choose parameters directly: atom-only or identical threshold
                # representatives cannot identify a dispersion from moments.
                # They are not substituted for the original observation law.
                theta = np.tile(
                    [
                        response[0] if response[0] > 0 else 1.0,
                        1.0,
                        (self.power_lower + self.power_upper) / 2.0,
                    ],
                    (len(response), 1),
                )
                return InitialParameterState(theta=theta)
        theta = initialize_tweedie(
            response,
            tweedie_plan.weights.values,
            tweedie_plan.weights.provenance.contract.semantics,
            power_lower=self.power_lower,
            power_upper=self.power_upper,
        )
        return InitialParameterState(theta=theta)

    def evaluate_natural(
        self,
        y: NDArray,
        theta: NDArray,
        plan: FamilyLikelihoodPlan,
        *,
        derivative_order: int = 2,
    ) -> NaturalLikelihoodEvaluation:
        order = _validated_derivative_order(derivative_order)
        tweedie_plan = _validated_plan(plan, n_observations=scalar_response_row_count(y))
        response = _observation_response(y, tweedie_plan.observation, tweedie_plan.weights)
        if tweedie_plan.response is not None and not np.array_equal(
            response, tweedie_plan.response
        ):
            raise UnsupportedLikelihoodContractError(
                "Tweedie response does not match its bounded likelihood plan"
            )
        parameters = _validated_parameter_matrix(
            theta,
            n_observations=len(response),
            parameters=self.parameters,
            family_name="TweedieLSS",
        )
        if not tweedie_plan.observation.is_complete:
            return self._evaluate_bounded(response, parameters, tweedie_plan, order)
        try:
            evaluated = evaluate_tweedie_rows(
                response,
                parameters[:, 0],
                parameters[:, 1],
                parameters[:, 2],
                tweedie_plan.weights.values,
                tweedie_plan.weights.provenance.contract.semantics,
                derivative_order=order,
            )
        except TweedieNumericalRefusal as exc:
            raise _NumericalEvaluationError(f"Tweedie numerical evaluation refused: {exc}") from exc
        return NaturalLikelihoodEvaluation(
            optimizing_log_likelihood=evaluated.log_likelihood,
            parameter_independent_carrier=np.zeros(len(response), dtype=np.float64),
            score=evaluated.score,
            hessian_packed=evaluated.hessian_packed,
            valid=evaluated.valid,
        )

    def _evaluate_bounded(self, response, parameters, plan, order):
        bounds = plan.observation.bounds
        n = len(response)
        weights = plan.weights.values
        semantics = plan.weights.provenance.contract.semantics
        prior = weights if semantics == "prior" else np.ones(n)
        mass = weights if semantics != "prior" else np.ones(n)
        value = np.zeros(n)
        score = None if order == 0 else np.zeros((n, 3))
        hessian = None if order < 2 else np.zeros((n, 6))
        valid = np.ones(n, dtype=bool)
        exact = np.flatnonzero(bounds.side == 0)
        if len(exact):
            try:
                selected_parameters = parameters[exact]
                density = evaluate_tweedie_rows(
                    response[exact],
                    selected_parameters[:, 0],
                    selected_parameters[:, 1],
                    selected_parameters[:, 2],
                    weights[exact],
                    semantics,
                    derivative_order=order,
                )
            except TweedieNumericalRefusal as exc:
                raise _NumericalEvaluationError(
                    f"Tweedie numerical evaluation refused: {exc}"
                ) from exc
            value[exact], valid[exact] = density.log_likelihood, density.valid
            if score is not None:
                score[exact] = density.score
            if hessian is not None:
                hessian[exact] = density.hessian_packed
        workspace = TweedieWindowWorkspace()

        def window(lower, upper, rows):
            jet = tweedie_window_jets(
                lower, upper, parameters[rows], prior[rows], order=order, _workspace=workspace
            )
            return jet[0], jet[1] if order else None, jet[2] if order == 2 else None

        # Identical events and a conditional zero-only law are algebraic zero.
        override = (response == 0) & (bounds.upper == 0)
        observed = bounds.censored_rows()
        low, high = bounds.observed_window(response, observed)
        override[observed] |= (
            (np.maximum(low, 0) == np.maximum(bounds.lower[observed], 0))
            & (high == bounds.upper[observed])
            & ((low < 0) == (bounds.lower[observed] < 0))
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            narrow = (
                (bounds.lower > 0)
                & np.isfinite(bounds.upper)
                & ((bounds.upper - bounds.lower) / bounds.lower < 0.01)
                & ~override
            )
        override |= narrow

        def normalized(rows, requested_order):
            output = (np.zeros(len(rows)), np.zeros((len(rows), 3)), np.zeros((len(rows), 6)))
            selected = np.flatnonzero(narrow[rows])
            if len(selected):
                original = rows[selected]
                try:
                    anchor, natural_anchor = _density_anchor(
                        response[original], parameters[original], prior[original], order
                    )
                    denominator = tweedie_window_jets(
                        bounds.lower[original],
                        bounds.upper[original],
                        parameters[original],
                        prior[original],
                        order=order,
                        _workspace=workspace,
                        _anchor=anchor,
                    )
                    numerator = tuple(np.zeros_like(c) for c in denominator)
                    exact = bounds.side[original] == 0
                    for target, density_channel, shift in zip(
                        numerator, (value, score, hessian), natural_anchor, strict=False
                    ):
                        # The window jet has only the requested derivative channels.
                        assert density_channel is not None
                        target[exact] = (
                            density_channel[original[exact]]
                            / (
                                mass[original[exact]]
                                if target.ndim == 1
                                else mass[original[exact], None]
                            )
                            - shift[exact]
                        )
                    censored = np.flatnonzero(~exact)
                    if len(censored):
                        ll, hh = bounds.observed_window(response, original[censored])
                        partial = tweedie_window_jets(
                            ll,
                            hh,
                            parameters[original[censored]],
                            prior[original[censored]],
                            order=order,
                            _workspace=workspace,
                            _anchor=tuple(c[censored] for c in anchor),
                        )
                        for target, source in zip(numerator, partial, strict=True):
                            target[censored] = source
                    for target, num, den in zip(output, numerator, denominator, strict=False):
                        target[selected] = num - den
                except (OverflowError, FloatingPointError, ValueError):
                    for target in output:
                        target[selected] = np.nan
            return output[0], output[1] if order else None, output[2] if order == 2 else None

        value, score, hessian, valid = bounded_channels(
            value,
            score,
            hessian,
            valid,
            response=response,
            bounds=bounds,
            multiplier=mass,
            window=window,
            derivative_order=order,
            normalized_rows=override,
            normalized=normalized,
            carrier=np.zeros(n),
        )
        return NaturalLikelihoodEvaluation(
            optimizing_log_likelihood=value,
            parameter_independent_carrier=np.zeros(n),
            score=score,
            hessian_packed=hessian,
            valid=valid,
        )

    def predictor_rows(
        self, y: NDArray, plan: FamilyLikelihoodPlan, links: Sequence[Link], shared_last: bool
    ):
        """Compiled rows in predictor coordinates, or None where these links or rows need
        ``evaluate_natural``. ``shared_last`` says one power serves every row.

        The rows decline a power at the link's walls and the family refuses one at its
        own, so a link whose walls lie outside the family's keeps the natural route.
        """
        tweedie_plan = _validated_plan(plan, n_observations=scalar_response_row_count(y))
        if not tweedie_plan.observation.is_complete or not self._compiled_links(links):
            return None
        tweedie_plan = _validated_plan(plan, n_observations=len(y))
        return tweedie_predictor_rows(
            y,
            tweedie_plan.weights.values,
            tweedie_plan.weights.provenance.contract.semantics,
            links[2],
            shared_last,
        )

    def predictor_third_rows(self, y: NDArray, plan: FamilyLikelihoodPlan, links: Sequence[Link]):
        """Compiled third derivatives in predictor coordinates for a gradient pass, or None where
        these links or rows need :meth:`predictor_curvature_directional_derivative`.

        The same links as :meth:`predictor_rows`; a bounded, censored or truncated plan keeps
        the natural route.
        """
        tweedie_plan = _validated_plan(plan, n_observations=scalar_response_row_count(y))
        if not tweedie_plan.observation.is_complete or not self._compiled_links(links):
            return None
        return tweedie_third_rows(
            y,
            tweedie_plan.weights.values,
            tweedie_plan.weights.provenance.contract.semantics,
            links[2],
        )

    def _compiled_links(self, links: Sequence[Link]) -> bool:
        """Log mean and dispersion and a bounded power link inside the family's own walls."""
        return (
            len(links) == 3
            and type(links[0]) is LogLink
            and type(links[1]) is LogLink
            and type(links[2]) is BoundedPowerLink
            and all(compiled_link_eligible(link) for link in links)
            and self.power_lower <= links[2].lower
            and links[2].upper <= self.power_upper
        )

    def predictor_curvature_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        eta_direction: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        """Differentiate observed predictor curvature along one predictor path."""

        tweedie_plan = _validated_plan(plan, n_observations=scalar_response_row_count(y))
        refuse_bounded(tweedie_plan.observation, "TweedieLSS curvature directions")
        response = _validated_response(y)

        def hessian_direction(theta: NDArray, natural: NDArray) -> NDArray[np.float64]:
            try:
                return tweedie_hessian_direction(
                    response,
                    np.ascontiguousarray(theta[:, 0]),
                    np.ascontiguousarray(theta[:, 1]),
                    np.ascontiguousarray(theta[:, 2]),
                    tweedie_plan.weights.values,
                    tweedie_plan.weights.provenance.contract.semantics,
                    natural,
                )
            except TweedieNumericalRefusal as exc:
                raise ValueError(f"Tweedie numerical evaluation refused: {exc}") from exc

        return natural_curvature_direction(
            self, response, eta, eta_direction, links, plan, hessian_direction
        )

    def predictor_curvature_second_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        direction_a: NDArray,
        direction_b: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        """Differentiate observed predictor curvature twice, along ``a`` then ``b``.

        Kernel derivatives are in ``(mu, rho = log phi, p)``; the dispersion
        reaches ``rho`` through ``log`` of its inverse link, so no ``phi``-scale
        round trip cancels. A refused row sends the caller to differences.
        """

        tweedie_plan = _validated_plan(plan, n_observations=scalar_response_row_count(y))
        refuse_bounded(tweedie_plan.observation, "TweedieLSS second curvature directions")
        response = _validated_response(y)
        single = np.ndim(direction_a) == 2
        predictors, first, second = second_direction_arrays(
            response, eta, direction_a, direction_b, 3
        )
        theta, *derivatives = link_derivative_columns(predictors, tuple(links), 4)
        try:
            values = tweedie_natural_fourth(
                response,
                np.ascontiguousarray(theta[:, 0]),
                np.ascontiguousarray(theta[:, 1]),
                np.ascontiguousarray(theta[:, 2]),
                tweedie_plan.weights.values,
                tweedie_plan.weights.provenance.contract.semantics,
            )
        except TweedieNumericalRefusal as exc:
            raise UnsupportedLikelihoodContractError(
                f"Tweedie fourth derivatives refused: {exc}"
            ) from exc
        outer = {1: values[:, 0:3], 2: values[:, 3:9], 3: values[:, 9:19], 4: values[:, 19:34]}
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            inner = link_inner_derivatives(*derivatives)
            g = theta[:, 1]
            ratios = [derivative[:, 1] / g for derivative in derivatives]
            first_log = ratios[0]
            log_link = (
                first_log,
                ratios[1] - first_log * first_log,
                ratios[2] - 3.0 * first_log * ratios[1] + 2.0 * first_log**3,
                ratios[3]
                - 4.0 * first_log * ratios[2]
                - 3.0 * ratios[1] * ratios[1]
                + 12.0 * first_log * first_log * ratios[1]
                - 6.0 * first_log**4,
            )
            for order, value in enumerate(log_link, start=1):
                inner[order][(1, (1,) * order)] = value
            result = composed_second_direction(outer, inner, first, second)
        if not np.all(np.isfinite(result)):
            raise ValueError(
                "the predictor-curvature second derivative is not representable at this state"
            )
        return readonly(result[0] if single else result)

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        parameters = _validated_parameter_matrix(
            theta,
            n_observations=None,
            parameters=self.parameters,
            family_name="TweedieLSS",
        )
        return readonly(parameters[:, 0])

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """``P(Y <= y)`` per row at unit prior weight."""
        values = self._distribution_parameters(theta)
        return readonly(self._distribution_function(y, values, np.ones(len(values))))

    def survival(
        self, y: NDArray, theta: NDArray, weights: NDArray | None = None
    ) -> NDArray[np.float64]:
        """Return ``P(Y > y)`` per row as a direct sum of positive terms.

        Prior ``weights`` enter as in :meth:`cdf_prior_weighted`. Summing positive terms avoids
        cancellation far in the upper tail, and refuses the same large Poisson rates as :meth:`cdf`.
        """
        values = self._distribution_parameters(theta)
        prior = (
            np.ones(len(values)) if weights is None else _prior_weight_vector(weights, len(values))
        )
        response = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(values),))
        rate, jump_shape, jump_scale = _compound_poisson_parameters(values, prior)
        result = np.where(response < 0.0, 1.0, -np.expm1(-rate))
        positive = np.flatnonzero(~(response <= 0.0))
        if positive.size:
            _poisson_terms(float(np.max(rate[positive])))
            parameters = (part[positive] for part in (rate, jump_shape, jump_scale))
            result[positive] = np.minimum(_compound_survival(response[positive], *parameters), 1.0)
        return readonly(result)

    def log_window_probability(self, lower, upper, theta, weights=None):
        """log P(lower < Y <= upper), including the atom iff lower < 0 <= upper.

        Optional weights define the reproductive prior law, never replication.
        Numerical/work refusal is explicit; empty events return -inf.
        """
        values = self._distribution_parameters(theta)
        prior = (
            np.ones(len(values)) if weights is None else _prior_weight_vector(weights, len(values))
        )
        workspace = TweedieWindowWorkspace()
        result, refused = _window_log_probability(lower, upper, values, prior, workspace)
        if refused.any():
            raise _window_refusal(workspace)
        return readonly(result)

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """The ``p``-quantile per row at unit prior weight, ``p`` inside ``(0, 1)``."""
        values = self._distribution_parameters(theta)
        return readonly(self._quantile_function(p, values, np.ones(len(values))))

    def cdf_left_limit(
        self, y: NDArray, theta: NDArray, weights: NDArray | None = None
    ) -> NDArray[np.float64]:
        """``P(Y < y)`` per row: zero on the atom at zero, ``P(Y <= y)`` above it.

        The atom interval a randomised PIT samples on a zero row is therefore
        ``[0, P(Y = 0)]``; the law is continuous everywhere else.
        """
        values = self._distribution_parameters(theta)
        resolved = (
            np.ones(len(values)) if weights is None else _prior_weight_vector(weights, len(values))
        )
        return readonly(self._distribution_function(y, values, resolved, left_limit=True))

    def cdf_prior_weighted(
        self, y: NDArray, theta: NDArray, weights: NDArray
    ) -> NDArray[np.float64]:
        """``P(Y <= y)`` per row with a prior weight entering as the dispersion ``phi / w``."""
        values = self._distribution_parameters(theta)
        resolved = _prior_weight_vector(weights, len(values))
        return readonly(self._distribution_function(y, values, resolved))

    def quantile_prior_weighted(
        self, p: NDArray, theta: NDArray, weights: NDArray
    ) -> NDArray[np.float64]:
        """The prior-weighted ``p``-quantile per row, ``p`` inside ``(0, 1)``.

        Probabilities at or below the row's zero mass return the atom itself.
        """
        values = self._distribution_parameters(theta)
        resolved = _prior_weight_vector(weights, len(values))
        return readonly(self._quantile_function(p, values, resolved))

    def coefficient_of_variation(self, theta: NDArray) -> NDArray[np.float64]:
        """``sqrt(phi) mu^((p - 2) / 2)`` per row at unit prior weight.

        The exponent is exact for a power in (1, 2), and each factor is in float64's normal
        range, so an infinite result is a CV past float64.
        """
        mean, dispersion, power = self._distribution_parameters(theta).T
        with np.errstate(over="ignore", under="ignore"):
            return readonly(np.sqrt(dispersion) * mean ** (0.5 * (power - 2.0)))

    def variance(self, theta: NDArray) -> NDArray[np.float64]:
        """``Var(Y) = phi mu^p`` per row at unit prior weight."""
        values = self._distribution_parameters(theta)
        return _tweedie_variance(values)

    def variance_prior_weighted(self, theta: NDArray, weights: NDArray) -> NDArray[np.float64]:
        """``Var(Y) = phi mu^p / w`` per row: the prior weight enters as ``phi / w``."""
        values = self._distribution_parameters(theta)
        resolved = _prior_weight_vector(weights, len(values))
        return _tweedie_variance(values, resolved)

    def _distribution_parameters(self, theta: NDArray) -> NDArray[np.float64]:
        return _validated_parameter_matrix(
            theta,
            n_observations=None,
            parameters=self.parameters,
            family_name="TweedieLSS",
        )

    def _distribution_function(
        self,
        y: NDArray,
        values: NDArray[np.float64],
        weights: NDArray[np.float64],
        *,
        left_limit: bool = False,
    ) -> NDArray[np.float64]:
        response = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(values),))
        if not np.all(np.isfinite(response)):
            raise ValueError("TweedieLSS distribution-function arguments must be finite")
        rate, jump_shape, jump_scale = _compound_poisson_parameters(values, weights)
        if left_limit:
            result = np.zeros(len(values), dtype=np.float64)
        else:
            result = np.where(response < 0.0, 0.0, np.exp(-rate))
        positive = np.flatnonzero(response > 0.0)
        if positive.size:
            terms = _poisson_terms(float(np.max(rate[positive])))
            for rows, block in _series_blocks(rate, jump_shape, jump_scale, positive, terms):
                result[rows] = _block_distribution(block, response[rows])
            # Below the tail level, where the quantile reads it too, a window that drops orders
            # is summed again from the first order.
            low = positive[result[positive] < _QUANTILE_TAIL_LEVEL]
            for rows, block in _series_blocks(
                rate,
                jump_shape,
                jump_scale,
                _dropping_rows(rate, low, terms),
                terms,
                from_first=True,
            ):
                result[rows] = _block_distribution(block, response[rows])
        return result

    def _quantile_function(
        self,
        p: NDArray,
        values: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        probabilities = _validated_probabilities(p, len(values))
        rate, jump_shape, jump_scale = _compound_poisson_parameters(values, weights)
        result = np.zeros(len(values), dtype=np.float64)
        above = np.flatnonzero(probabilities > np.exp(-rate))
        if above.size == 0:
            return result
        # A far-tail row solves the series at the tail level first: that answer
        # is where the series is still right, and starts the survival bracket.
        series_target = np.minimum(probabilities, 1.0 - _QUANTILE_TAIL_LEVEL)
        terms = _poisson_terms(float(np.max(rate[above])))
        for rows, block in _series_blocks(
            rate, jump_shape, jump_scale, above, terms, derivatives=True
        ):
            result[rows] = _block_quantile(block, series_target[rows])
        # Below the tail level a row whose window drops orders is solved again on every order
        # from the first, as the distribution function reads it there.
        head = _dropping_rows(rate, above[probabilities[above] < _QUANTILE_TAIL_LEVEL], terms)
        for rows, block in _series_blocks(
            rate, jump_shape, jump_scale, head, terms, derivatives=True, from_first=True
        ):
            result[rows] = _block_quantile(block, probabilities[rows])
        # The survival root replaces the series answer only where the window
        # kernel evaluates it and the bracket straddles it.  Elsewhere a row
        # keeps the series answer at its own ``p``, right to the series'
        # absolute tolerance, so the tail route never refuses what the series
        # answers.
        # ``1 - p`` is exact for ``p`` above one half (Sterbenz).
        tail = above[1.0 - probabilities[above] < _QUANTILE_TAIL_LEVEL]
        if tail.size:
            # A row whose zero mass passes the tail level has no positive series
            # answer there.  Its positive part is then one gamma jump but for a
            # share of about ``rate / 2`` (under 5e-7), so the start is that
            # jump's quantile at the tail left after the atom.
            positive_mass = -np.expm1(-rate[tail])
            atomic = positive_mass <= _QUANTILE_TAIL_LEVEL
            if atomic.any():
                rows = tail[atomic]
                beyond = np.minimum((1.0 - probabilities[rows]) / positive_mass[atomic], 1.0)
                result[rows] = jump_scale[rows] * special.gammainccinv(jump_shape[rows], beyond)
            result[tail], solved = self._tail_quantile(
                np.log1p(-probabilities[tail]), values[tail], weights[tail], result[tail]
            )
            kept = tail[~solved]
            if kept.size:
                for rows, block in _series_blocks(
                    rate, jump_shape, jump_scale, kept, terms, derivatives=True
                ):
                    result[rows] = _block_quantile(block, probabilities[rows])
        return result

    def _tail_quantile(
        self,
        log_target: NDArray[np.float64],
        values: NDArray[np.float64],
        weights: NDArray[np.float64],
        start: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Solve ``log S(q) = log(1 - p)`` on the window kernel's log survival function.

        Far up the tail a distribution function near one cannot resolve ``1 - p``,
        so the root is taken on the survival function's log, as ``isf`` is.  The
        bracket grows from the start by a step that doubles on every move, first
        the smaller of the law's standard deviation and the start, so a
        concentrated law is not probed far past its root.  Illinois false
        position (Dowell & Jarratt 1971) closes it inside the bracket.  Returns
        the roots and the rows solved: not a row the kernel refused anywhere, or
        whose bracket never straddled the target.
        """
        failed = ~np.isfinite(start)

        def excess(q: NDArray[np.float64], rows: NDArray[np.intp]) -> NDArray[np.float64]:
            gap = np.full(len(rows), np.nan)
            ok = ~failed[rows]
            if ok.any():
                kept = rows[ok]
                gap[ok] = _tail_log_survival(q[ok], values[kept], weights[kept]) - log_target[kept]
            failed[rows] |= np.isnan(gap)
            return gap

        rows = np.arange(len(start))
        g_start = excess(start, rows)
        # ``low`` keeps ``S(low) > 1 - p`` and ``high`` keeps ``S(high) <= 1 - p``.
        low, g_low = start.copy(), g_start.copy()
        high, g_high = start.copy(), g_start.copy()
        short = g_start <= 0.0
        # From a zero start the first probe is the mean.  The standard deviation
        # is formed in logs: ``phi mu^p / w`` can underflow where its root does not.
        mean, dispersion, power = values.T
        with np.errstate(over="ignore", under="ignore"):
            spread = np.exp(0.5 * (np.log(dispersion) + power * np.log(mean) - np.log(weights)))
        step = np.where(start > 0.0, np.minimum(spread, start), mean)
        failed |= ~(step > 0.0)
        low[short] = np.maximum(start[short] - step[short], 0.5 * start[short])
        high[~short] = start[~short] + step[~short]
        moved = np.where(short, low, high)
        g_moved = excess(moved, rows)
        g_low[short], g_high[~short] = g_moved[short], g_moved[~short]
        for _ in range(_TAIL_BRACKET_STEPS):
            widen = np.flatnonzero(~failed & ~short & (g_high > 0.0))
            narrow = np.flatnonzero(~failed & short & (g_low <= 0.0))
            if widen.size == 0 and narrow.size == 0:
                break
            step[widen] *= 2.0
            low[widen], g_low[widen] = high[widen], g_high[widen]
            high[widen] += step[widen]
            g_high[widen] = excess(high[widen], widen)
            step[narrow] *= 2.0
            high[narrow], g_high[narrow] = low[narrow], g_low[narrow]
            low[narrow] = np.maximum(low[narrow] - step[narrow], 0.5 * low[narrow])
            g_low[narrow] = excess(low[narrow], narrow)
        side = np.zeros(len(start), dtype=np.int8)
        answer = high.copy()
        bracketed = (g_low > 0.0) & (g_high <= 0.0)
        active = np.flatnonzero(~failed & bracketed & (g_high < 0.0))
        for _ in range(_TAIL_ITERATIONS):
            if active.size == 0:
                break
            lo, hi, g_lo, g_hi = low[active], high[active], g_low[active], g_high[active]
            with np.errstate(divide="ignore", invalid="ignore"):
                proposed = lo + g_lo * (hi - lo) / (g_lo - g_hi)
            proposed = np.where((proposed > lo) & (proposed < hi), proposed, 0.5 * (lo + hi))
            g_proposed = excess(proposed, active)
            answer[active] = proposed
            left = g_proposed > 0.0
            # Illinois: an end kept twice running has its value halved.
            g_high[active] = np.where(left & (side[active] == 1), 0.5 * g_hi, g_hi)
            g_low[active] = np.where(~left & (side[active] == -1), 0.5 * g_lo, g_lo)
            low[active] = np.where(left, proposed, lo)
            g_low[active] = np.where(left, g_proposed, g_low[active])
            high[active] = np.where(left, hi, proposed)
            g_high[active] = np.where(left, g_high[active], g_proposed)
            side[active] = np.where(left, 1, -1)
            settled = (np.abs(g_proposed) <= _TAIL_LOG_TOLERANCE) | (
                high[active] - low[active] <= _TAIL_BRACKET_SPACINGS * np.spacing(high[active])
            )
            active = active[~settled & ~failed[active]]
        return answer, bracketed & ~failed


__all__ = ["BoundedPowerLink", "TweedieLikelihoodPlan", "TweedieLSS"]


_register_likelihood_reuse_contract(
    TweedieLSS,
    TweedieLikelihoodPlan,
    # The optional response buffer is identity evidence, not a precomputed
    # numerical channel. The cache snapshots all dataclass fields already.
    prepared_array_fields=(),
    link_types=(BoundedPowerLink,),
)
