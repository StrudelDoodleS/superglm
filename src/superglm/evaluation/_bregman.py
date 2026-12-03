"""Bregman scores for the mean on the Tweedie power scale.

Every score here is the unit deviance of a Tweedie power ``p``,

    L_p(x, y) = phi_p(y) - phi_p(x) - phi_p'(x) (y - x),   phi_p''(theta) = 2 theta^(-p),

so ``p = 0`` is the squared error ``(y - x)^2``, ``p = 1`` the Poisson deviance and ``p = 2``
the Gamma deviance. Each is consistent for the mean (Gneiting 2011; Wuthrich 2026, section
5.1), and each is a mixture of the elementary scores with weight ``phi_p''``
(Ehm, Gneiting, Jordan and Krueger 2016; Wuthrich 2026, section 5.3). The per-row values come
from the family deviances in :mod:`superglm.distributions`, which avoid the cancellation of
the textbook formula when ``y`` is close to ``x``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

#: Powers a score may take: the squared error, and the Tweedie deviances from Poisson to Gamma.
_SQUARED, _POISSON, _GAMMA = 0.0, 1.0, 2.0
#: Names a caller may give in place of a power.
_NAMED = {"squared_error": _SQUARED, "poisson": _POISSON, "gamma": _GAMMA}


@dataclass(frozen=True)
class BregmanScore:
    """The Tweedie deviance of power ``power``, a consistent score for the mean."""

    power: float

    @property
    def name(self) -> str:
        """``"squared_error"``, ``"poisson"``, ``"gamma"`` or ``"tweedie(p)"``."""
        for name, power in _NAMED.items():
            if self.power == power:
                return name
        return f"tweedie({self.power:g})"

    def undefined(self, x: NDArray, y: NDArray) -> str | None:
        """A sentence saying why the score has no value on these rows, or ``None``."""
        if self.power == _SQUARED:
            return None
        if np.any(x <= 0.0):
            count = int(np.count_nonzero(x <= 0.0))
            return (
                f"the {self.name} score needs positive predictions; {count} rows predict zero or "
                "less, so score them with score='squared_error'"
            )
        floor = "positive" if self.power >= _GAMMA else "nonnegative"
        bad = y <= 0.0 if self.power >= _GAMMA else y < 0.0
        if np.any(bad):
            count = int(np.count_nonzero(bad))
            return (
                f"the {self.name} score needs {floor} outcomes and {count} rows are not; "
                "a Tweedie power below 2 (score=1.5) or 'poisson' scores zero outcomes"
            )
        return None

    def loss(self, x: NDArray, y: NDArray) -> NDArray[np.float64]:
        """Per-row ``L_p(x, y)``; a row with ``x = y = 0`` scores 0, its limit."""
        from superglm.distributions import Gamma, Poisson, Tweedie

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if self.power == _SQUARED:
            return (y - x) ** 2
        out = np.zeros(np.broadcast(x, y).shape, dtype=np.float64)
        x, y = np.broadcast_arrays(x, y)
        live = x > 0.0
        if self.power == _POISSON:
            out[live] = Poisson().deviance_unit(y[live], x[live])
        elif self.power == _GAMMA:
            out[live] = Gamma().deviance_unit(y[live], x[live])
        else:
            out[live] = Tweedie(self.power).deviance_unit(y[live], x[live])
        return out

    def generator(self, theta: NDArray) -> NDArray[np.float64]:
        """``phi_p(theta)`` up to an affine term, which every Bregman difference cancels."""
        theta = np.asarray(theta, dtype=np.float64)
        p = self.power
        if p == _SQUARED:
            return theta * theta
        if p == _GAMMA:
            return -2.0 * np.log(theta)
        out = np.zeros_like(theta)
        live = theta > 0.0
        if p == _POISSON:
            out[live] = 2.0 * theta[live] * np.log(theta[live])
        else:
            out[live] = 2.0 * np.power(theta[live], 2.0 - p) / ((1.0 - p) * (2.0 - p))
        return out

    def slope(self, theta: NDArray) -> NDArray[np.float64]:
        """``phi_p'(theta)``, the derivative of ``generator`` itself."""
        theta = np.asarray(theta, dtype=np.float64)
        p = self.power
        if p == _SQUARED:
            return 2.0 * theta
        if p == _POISSON:
            return 2.0 * np.log(theta) + 2.0
        if p == _GAMMA:
            return -2.0 / theta
        return 2.0 * np.power(theta, 1.0 - p) / (1.0 - p)

    def slope_gap(self, a: NDArray, b: NDArray) -> NDArray[np.float64]:
        """``phi_p'(b) - phi_p'(a)``, formed from ``b - a`` so no common term cancels.

        With ``t = (b - a) / a`` it is ``2 a t`` (squared error), ``2 l`` (Poisson), ``2 t / b``
        (Gamma) and ``2 a^(1 - p) expm1((1 - p) l) / (1 - p)`` otherwise, ``l = log(b / a)``.
        ``l`` is ``log1p(t)`` for ``b >= a / 2``, where its condition number is at most
        ``1 / log 2`` and its error a few ``u``; below, that number grows as ``a / b`` and
        ``log(b) - log(a)`` errs by at most ``u (|log a| + |log b|) / log 2``, however far apart.
        """
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        p = self.power
        if p == _SQUARED:
            return 2.0 * (b - a)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.where(b >= 0.5 * a, np.log1p((b - a) / a), np.log(b) - np.log(a))
        if p == _POISSON:
            return 2.0 * log_ratio
        if p == _GAMMA:
            return 2.0 * ((b - a) / a) / b
        return 2.0 * np.power(a, 1.0 - p) * np.expm1((1.0 - p) * log_ratio) / (1.0 - p)

    def difference(self, a: NDArray, b: NDArray, y: NDArray) -> NDArray[np.float64]:
        """Per-row ``L_p(a, y) - L_p(b, y)``, formed so that no two large terms cancel.

        The squared error factors exactly, ``(b - a) ((y - a) + (y - b))``. Otherwise, when the
        outcome lies outside the two predictions, the three-point identity taken from the
        nearer one, ``L(a, b) + (phi'(b) - phi'(a)) (y - b)`` from ``b``, adds two terms of one
        sign, so it is as accurate as the loss and the slope gap whatever the common location.
        When the outcome lies between them the losses are subtracted, and ``L(a, y) <=
        L(a, b)``, ``L(b, y) <= L(b, a)``. Swapping ``a`` and ``b`` flips the sign exactly.
        """
        a, b, y = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (a, b, y)))
        if self.power == _SQUARED:
            return (b - a) * ((y - a) + (y - b))
        from_b = ((y <= b) & (b <= a)) | ((a <= b) & (b <= y))
        from_a = (((y <= a) & (a <= b)) | ((b <= a) & (a <= y))) & ~from_b
        out = self._from_second(np.where(from_a, b, a), np.where(from_a, a, b), y)
        np.negative(out, out=out, where=from_a)
        between = ~(from_a | from_b)
        if np.any(between):
            out[between] = self.loss(a[between], y[between]) - self.loss(b[between], y[between])
        return out

    def _from_second(self, a: NDArray, b: NDArray, y: NDArray) -> NDArray[np.float64]:
        """``L(a, b) + (phi'(b) - phi'(a)) (y - b)``; its second term is 0 where ``y = b``, even
        where ``phi'(b)`` is infinite (``b = 0``)."""
        residual = y - b
        with np.errstate(invalid="ignore"):
            moved = np.where(residual == 0.0, 0.0, self.slope_gap(a, b) * residual)
        return self.loss(a, b) + moved

    def curvature(self, theta: NDArray) -> NDArray[np.float64]:
        """``phi_p''(theta) = 2 theta^(-p)``, the elementary scores' mixing weight."""
        return 2.0 * np.power(np.asarray(theta, dtype=np.float64), -self.power)

    def variance(self, x: NDArray) -> NDArray[np.float64]:
        """The variance function ``x^p`` whose deviance this is."""
        return np.power(np.asarray(x, dtype=np.float64), self.power)


def bregman_score(score: str | float) -> BregmanScore:
    """Read ``score`` as a name or a Tweedie power, refusing anything else in plain words."""
    if isinstance(score, str):
        if score in _NAMED:
            return BregmanScore(_NAMED[score])
        if score.startswith("tweedie(") and score.endswith(")"):
            try:
                return bregman_score(float(score[len("tweedie(") : -1]))
            except ValueError:
                pass
        raise ValueError(
            f"unknown score {score!r}; give 'squared_error', 'poisson', 'gamma' or a Tweedie "
            "power such as 1.5"
        )
    power = float(score)
    if not math.isfinite(power) or not (power == _SQUARED or _POISSON <= power <= _GAMMA):
        raise ValueError(
            f"score power {score!r} is outside the supported range; give 0 (squared error) or a "
            "Tweedie power from 1 (Poisson) to 2 (Gamma)"
        )
    return BregmanScore(power)


__all__ = ["BregmanScore", "bregman_score"]
