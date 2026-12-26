"""Log-likelihood derivatives for zero-inflated and hurdle families composed from their base family.

Entry points: ``zero_part`` (zero-link jets), ``ZeroLaw`` (coordinate-independent
composition, NEON: ``tie`` for a zero part that is a function of the first predictor),
``ZeroRows`` (compiled predictor-scale row evaluator for a fit),
``compose_first`` (first-coordinate chain rule) and ``forget`` (zero derivatives past a
parameter limit).

Method: Writing ``z`` for the zero-part probability, ``t = log(z)``, ``s = -log(1 - z)``,
``h = log P_base(0)``, ``L_b`` for the base log-density and ``w`` for the row weight,
positive rows contribute ``w * (L_b - s)`` (minus ``w * log(1 - exp(h))`` when base zeros
are truncated); zero rows contribute ``w * t`` for a hurdle and
``w * (t + softplus(h - s - t))`` for a zero-inflated law. Under the overall-mean
parametrisation, ``L_b`` and ``h`` are evaluated at the base mean shifted by ``s`` (and,
for truncated counts, solved for ``E[Y | Y > 0]``). Every composition calls
``_curvature_direction.compose_derivatives`` on jets stored as lists of ``(n, cols)``
packed-derivative arrays by order.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from math import comb
from typing import Any, NamedTuple

import numpy as np
import numpy.random
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from numpy.typing import NDArray
from scipy.special import expit

from superglm.distributional.kernels._curvature_direction import compose_derivatives, packed_tuples

# Row block size for compiled evaluations; at least as wide as one solver request.
BLOCK_ROWS = 2**14
# NEON: size of a tied zero part's slope from which its derivatives are zero. There the chance
# falls from 90% to 10% while the mean rises by 15%: a step. A book without extra zeros can push
# the slope to infinity (the rows below the lowest mean with a claim hold no claim), each unit
# adding less, so without this the search never ends.
SLOPE_END = 2.0**5
# NEON: largest log base mean a fit's row is read at. With E[Y] as the first predictor the base
# mean is E[Y] / (1 - p), so a row that is an extra zero for certain (a level without claims) asks
# for one beyond the base rows' range, though its likelihood no longer depends on it.
BASE_END = 2.0**6

type Jet = Any  # Sequence or stack of (n, cols) derivative arrays by order.


def compose_first(outer: Jet, first: Mapping[int, Mapping], k: int) -> list[NDArray]:
    """Return the jet of ``L(g(x), x_2, ...)`` over ``k`` coordinates up to the order of ``outer``."""
    result = [np.array(outer[0])]
    if len(outer) > 1:
        parts = outer[1].shape[1]
        inner = {m: {(0, key): value for key, value in level.items()} for m, level in first.items()}
        inner[1] |= {(j, (j,)): 1.0 for j in range(1, parts)}
        for m in range(1, len(outer)):
            result.append(compose_derivatives(outer, inner, m, k, components=parts))
    return result


def _entries(jet: Jet, k: int) -> dict[int, dict]:
    return {m: dict(zip(packed_tuples(k, m), jet[m].T)) for m in range(1, len(jet))}


def forget(jet: Jet, rows: NDArray, parameter: int, k: int) -> None:
    """Zero out all derivatives involving ``parameter`` in ``rows``, in place, once past its limit."""
    for m in range(1, len(jet)):
        columns = [i for i, key in enumerate(packed_tuples(k, m)) if parameter in key]
        jet[m][np.ix_(rows, columns)] = 0.0


def _softplus(x: NDArray) -> NDArray:
    """Return ``log(1 + exp(x))`` and its first four derivatives, each of shape ``(n, 1)``."""
    p, q = expit(x), expit(-x)
    pq = p * q
    value = np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))
    return np.stack((value, p, pq, pq * (q - p), pq * (1.0 - 6.0 * pq)))


def _above_zero(h: NDArray) -> NDArray:
    """Return ``-log(1 - exp(h))`` for ``h < 0`` and its first four derivatives."""
    odds = 1.0 / np.expm1(-h)
    pair = odds * (1.0 + odds)
    third = pair * (1.0 + 2.0 * odds)
    return np.stack((-np.log(-np.expm1(h)), odds, pair, third, pair * (1.0 + 6.0 * pair)))


def zero_part(kind: str, eta: NDArray) -> tuple[Jet, Jet]:
    """Return the jets of ``log(z)`` and ``-log(1 - z)`` for the zero-part probability ``z``.

    Evaluates to order four in the linear predictor for ``"logit"`` or ``"cloglog"``
    (``log(-log(z))``), and to order two in ``z`` itself for ``"natural"``.
    """
    eta = eta[:, None]
    if kind == "logit":
        share = _softplus(eta)
        log_z = -share
        log_z[0] = np.minimum(eta, 0.0) - np.log1p(np.exp(-np.abs(eta)))
        log_z[1] = expit(-eta)
        return log_z, share
    if kind == "cloglog":
        log_z = np.repeat(-np.exp(eta)[None], 5, axis=0)
        return log_z, compose_first(_above_zero(log_z[0]), _entries(log_z, 1), 1)
    keep = 1.0 - eta
    share = np.stack((-np.log1p(-eta), 1.0 / keep, 1.0 / keep**2))
    return np.stack((np.log(eta), 1.0 / eta, -1.0 / eta**2)), share


class ZeroLaw(NamedTuple):
    """Structural flags describing how a zero-part distribution wraps a ``k``-parameter base law.

    ``inflated`` selects a zero-inflated law rather than a hurdle; ``cut`` marks a hurdle whose
    base distribution has its own zero mass truncated away; ``overall`` marks that the first
    predictor models ``log E[Y]`` rather than the base law's own mean.
    NEON: ``tied`` marks that the zero part has no predictor of its own: its logit is
    ``level - slope * first``, first = the first predictor (a log mean), and level and slope
    are the last two predictors.
    """

    k: int
    inflated: bool
    cut: bool
    overall: bool
    tied: bool = False

    @property
    def width(self) -> int:
        """NEON: number of predictors: k of the base law, then one for the zero part (two when tied)."""
        return self.k + 1 + self.tied

    def zero_predictor(self, eta: NDArray) -> NDArray:
        """NEON: return the zero part's predictor for each row of ``eta`` (n, width)."""
        zero = eta[:, self.k]
        return zero - eta[:, -1] * eta[:, 0] if self.tied else zero

    def tie(self, jet: Jet, eta: NDArray) -> list[NDArray]:
        """NEON: move a jet from (first, ..., zero predictor) to (first, ..., level, slope).

        NEON: chain rule for zero = level - slope * first; its only second derivative is -1 in
        first and slope.
        """
        k = self.k
        inner: dict[int, dict] = {1: {(j, (j,)): 1.0 for j in range(k)}, 2: {(k, (0, k + 1)): -1.0}}
        inner[1] |= {(k, (0,)): -eta[:, -1], (k, (k,)): 1.0, (k, (k + 1,)): -eta[:, 0]}
        tied = [jet[0]]
        for m in range(1, len(jet)):
            tied.append(compose_derivatives(jet, inner, m, k + 2, components=k + 1))
        forget(tied, np.flatnonzero(np.abs(eta[:, -1]) >= SLOPE_END), k + 1, k + 2)
        return tied

    def base_first(self, first: NDArray, share: Jet, at_zero: Callable) -> NDArray:
        """Return the base log-mean that achieves ``E[Y] = exp(first)``, or ``NaN`` when unattainable.

        For truncated counts, solves ``log(b) - log(1 - P_base(0; b)) = first + s`` via Newton
        steps using ``at_zero(rows, first)`` for the jet of ``h``; returns ``NaN`` wherever
        ``E[Y] <= P(Y > 0)``.
        """
        target = first + share[0][:, 0]
        if not self.cut:
            return target
        rows = np.flatnonzero(target > 0.0)
        result, live = np.full(len(target), np.nan), target[rows]
        # log(b) - log(1 - P(0; b)) is increasing and convex in log(b), and target lies above the root.
        for _ in range(100 if len(rows) else 0):
            h = at_zero(rows, live)
            gain = _above_zero(h[0][:, 0])
            step = (live + gain[0] - target[rows]) / (1.0 + gain[1] * h[1][:, 0])
            live = live - step
            if np.all(np.abs(step) <= 1e-8):
                break
        result[rows] = live
        return result

    def _moved(self, jet: Jet, share: Jet) -> list[NDArray]:
        """Express a base-law jet in the wrapped law's coordinates, with the zero predictor last."""
        first: dict[int, dict] = {1: {(0,): 1.0}}
        for m in range(1, len(jet) if self.overall else 0):
            first.setdefault(m, {})[(self.k,) * m] = share[m][:, 0]
        return compose_first(jet, first, self.k + 1)

    def above(self, jet: Jet, h: Jet, share: Jet, weight: NDArray) -> list[NDArray]:
        """Compose the weighted jet for positive rows from base jet ``jet`` and zero-part ``share``.

        When ``self.cut`` is set, subtracts the truncation normaliser built from ``h = log P_base(0)``.
        """
        if self.cut:
            gain = compose_first(_above_zero(h[0])[: len(jet)], _entries(h, self.k), self.k)
            jet = [own + weight * extra for own, extra in zip(jet, gain)]
            if self.overall and len(jet) > 1:
                jet = compose_first(jet, _entries(self._log_mean(gain), self.k), self.k)
        result = self._moved(jet, share)
        for entry, part in zip(result, share):
            entry[:, -1:] -= weight * part
        return result

    def _log_mean(self, gain: Jet) -> list[NDArray]:
        """Differentiate the base log-mean with respect to ``log E[Y | Y > 0]`` via the implicit function theorem.

        Given ``log E[Y | Y > 0] = log(b) + gain``, solves order by order for the jet of ``log(b)``.
        """
        whole = [gain[0], gain[1].copy(), *gain[2:]]
        whole[1][:, 0] += 1.0
        result = [gain[0]]
        for m in range(1, len(gain)):
            result.append(np.zeros_like(gain[m]))
            rest = compose_first(whole[: m + 1], _entries(result, self.k), self.k)[m]
            rest[:, 0] -= float(m == 1)
            result[m] = -rest / whole[1][:, :1]
        return result

    def at_zero(self, h: Jet | None, zero, weight: NDArray, order: int) -> list[NDArray]:
        """Compose the weighted jet for zero rows from ``zero`` and, for zero-inflated laws, ``h = log P_base(0)``."""
        log_z, share = zero
        extra = [np.zeros((len(weight), comb(self.k + m, m))) for m in range(order + 1)]
        for entry, part in zip(extra, log_z):
            entry[:, -1:] += part
        if not self.inflated:
            return [weight * entry for entry in extra]
        # Evaluate log(exp(extra) + exp(own)) as max + softplus so tiny extra-zero probabilities
        # retain full relative accuracy in their derivatives.
        own, k = self._moved(h, share), self.k + 1
        for entry, part in zip(own, share):
            entry[:, -1:] -= part
        side = np.where(own[0] > extra[0], -1.0, 1.0)
        gap = [a - b for a, b in zip(own, extra)]
        curve = [side**m * part for m, part in enumerate(_softplus(side * gap[0])[: order + 1])]
        result = compose_first(curve, _entries(gap, k), k)
        return [
            weight * (entry + np.where(side < 0.0, a, b)) for entry, a, b in zip(result, own, extra)
        ]


class BaseRows(NamedTuple):
    """Compiled order-2 and order-3 row evaluators plus a packed order-4 callback for a base family."""

    second: Any
    third: Any
    fourth: Callable[[slice, NDArray], NDArray]


class ZeroRows:
    """Predictor-scale row evaluator composed from a base family's compiled row evaluators.

    Owned by the fit session or gradient pass. ``base`` evaluates positive rows and ``none``
    holds ``BLOCK_ROWS`` unit-weight zero responses; ``value`` recovers ``log P_base(0)`` from
    its homogeneous score; ``limit`` names a base parameter and predictor threshold past which
    its derivatives vanish. Methods return ``False`` (or ``None``) when any row must fall back
    to the natural-coordinate route.
    """

    certified = None  # No entry carries an outward-rounded error bound.

    def __init__(self, law, link, response, weight, carrier, base, none, value, limit) -> None:
        self._law, self._link, self.carrier = law, link, carrier
        self._weight = weight[:, None]
        self._rows = {True: np.flatnonzero(response > 0.0), False: np.flatnonzero(response == 0.0)}
        self._base, self._none, self._value, self._limit = base, none, value, limit
        self.kernels = getattr(base.third, "kernels", ())

    def _spans(self, first: int, last: int):
        """Yield ``(is_positive, sub_slice, row_indices)`` blocks covering ``first:last``."""
        for start in range(first, last, BLOCK_ROWS):
            ends = start, min(start + BLOCK_ROWS, last)
            for above, rows in self._rows.items():
                a, b = (int(place) for place in np.searchsorted(rows, ends))
                if a < b:
                    yield above, slice(a, b), rows[a:b]

    def _jet(self, rows: BaseRows, span: slice, eta, order: int, third=None):
        """Return ``(served, total, jet)`` from ``rows``; per-row order-0 values stay zero because only ``total`` is returned."""
        k, n = eta.shape[1], len(eta)
        pairs = comb(k + 1, 2)
        stack = np.empty((pairs + k, n))
        stack[:k] = eta.T
        served, total = rows.second.evaluate(span.start, 0, n, stack, 2 if order else 0)
        jet = [np.zeros((n, 1)), stack[pairs:].T, -stack[:pairs].T][: order + 1]
        if served and order > 2:
            if third is None:  # Zero-response block needs a full BLOCK_ROWS predictor array.
                whole, third = np.zeros((BLOCK_ROWS, k)), np.empty((k, BLOCK_ROWS, pairs))
                whole[:n] = eta
                served = rows.third.blocks(whole, third, np.empty(BLOCK_ROWS))(0, n)
                third = third[:, :n]
            at = packed_tuples(k, 2).index
            jet.append(
                np.stack([-third[c, :, at((a, b))] for a, b, c in packed_tuples(k, 3)], axis=1)
            )
        if served and order > 3:
            jet.append(rows.fourth(span, eta))
        if self._limit is not None:
            parameter, last = self._limit
            forget(jet, np.flatnonzero(eta[:, parameter] >= last), parameter, k)
        return served, total, jet

    def _none_jet(self, eta, order: int):
        served, _, jet = self._jet(self._none, slice(0, len(eta)), eta, max(order, 1))
        jet[0][:, 0] = jet[1] @ self._value
        return served, jet[: order + 1]

    def _move(self, base: NDArray, share: Jet) -> None:
        """Convert column 0 of ``base`` in place from ``log E[Y]`` to the base law's log-mean."""
        if self._law.overall:

            def at_zero(rows, first):
                moved = base[rows]
                moved[:, 0] = first
                return self._none_jet(moved, 1)[1]

            moved = self._law.base_first(base[:, 0], share, at_zero)
            base[:, 0] = np.minimum(moved, BASE_END)

    def _part(self, above: bool, span: slice, eta, order: int, held=None):
        """Return ``(served, log_likelihood, jet)`` for one sign group (positive or zero rows).

        ``held`` supplies pre-allocated ``(base_eta, third, blocks_fn)`` across positive rows
        during a gradient or Hessian pass.
        """
        law, weight = self._law, self._weight[self._rows[above][span]]
        zero = zero_part(self._link, law.zero_predictor(eta))
        if not above and not law.inflated:
            if law.cut and law.overall and np.any(eta[:, 0] + zero[1][0][:, 0] <= 0.0):
                # No truncated count law has E[Y] <= P(Y > 0), even on a zero-response row.
                return False, 0.0, []
            jet = law.at_zero(None, zero, weight, order)
            return True, float(np.sum(jet[0])), jet
        base = eta[:, : law.k].copy() if held is None else held[0][span]
        base[:, 0] = eta[:, 0]
        self._move(base, zero[1])
        served, total, h, third = not np.any(np.isnan(base[:, 0])), 0.0, None, None
        if served and (law.cut or not above):
            served, h = self._none_jet(base, order)
        if served and above:
            if held is not None:
                served, third = held[2](span.start, span.stop), held[1][:, span]
            more, total, jet = self._jet(self._base, span, base, order, third)
            served = served and more
        if not served:
            return False, 0.0, []
        jet = law.above(jet, h, zero[1], weight) if above else law.at_zero(h, zero, weight, order)
        total += float(np.sum(jet[0]))
        return True, total, law.tie(jet, eta) if law.tied else jet

    def evaluate(self, row_start, first, last, stack, derivative_order) -> tuple[bool, float]:
        """Evaluate order-0 or order-2 predictor-scale rows into ``stack``; matches ``PredictorRows.evaluate``."""
        k, sums = self._law.width, 0.0
        pairs = comb(k + 1, 2)
        with np.errstate(all="ignore"):
            for above, span, rows in self._spans(row_start + first, row_start + last):
                columns = rows - row_start
                served, value, jet = self._part(
                    above, span, stack[:k, columns].T.copy(), derivative_order
                )
                if not served or not all(np.isfinite(entry).all() for entry in (value, *jet)):
                    return False, 0.0
                sums += value
                if derivative_order:
                    stack[:pairs, columns] = -jet[2].T
                    stack[pairs : pairs + k, columns] = jet[1].T
        return True, sums

    def _held(self, eta: NDArray):
        """Allocate shared positive-row predictors, order-3 buffer and block evaluator for one pass."""
        # Non-first base predictors stay fixed here; column 0 is overwritten per block in _part.
        base = np.ascontiguousarray(eta[self._rows[True], : self._law.k])
        third = np.empty((base.shape[1], len(base), comb(base.shape[1] + 1, 2)))
        return base, third, self._base.third.blocks(base, third, np.empty(len(base)))

    def blocks(self, eta, values, error=None) -> Callable[[int, int], bool]:
        """Return a block evaluator filling third-derivative curvature arrays; matches ``PredictorRows.blocks``."""
        k = self._law.width
        pairs, at, held = packed_tuples(k, 2), packed_tuples(k, 3).index, self._held(eta)

        def evaluate(first: int, last: int) -> bool:
            with np.errstate(all="ignore"):
                for above, span, rows in self._spans(first, last):
                    served, _, jet = self._part(above, span, eta[rows], 3, held if above else None)
                    if not served or not np.isfinite(jet[3]).all():
                        return False
                    for q in range(k):
                        for channel, (i, j) in enumerate(pairs):
                            entry = jet[3][:, at(tuple(sorted((i, j, q))))]
                            values[q, rows, channel] = -entry
            return True

        return evaluate

    def fourth(self, eta) -> NDArray | None:
        """Return packed fourth derivatives for all rows, or ``None`` if any block declines."""
        result, held = np.empty((len(eta), comb(self._law.width + 3, 4))), self._held(eta)
        with np.errstate(all="ignore"):
            for above, span, rows in self._spans(0, len(eta)):
                served, _, jet = self._part(above, span, eta[rows], 4, held if above else None)
                if not served:
                    return None
                result[rows] = jet[4]
        return result


__all__ = ["BLOCK_ROWS", "BaseRows", "ZeroLaw", "ZeroRows", "compose_first", "forget", "zero_part"]
