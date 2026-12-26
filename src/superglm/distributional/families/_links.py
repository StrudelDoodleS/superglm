"""Reusable link functions shared by the distributional families.

``BoundedLogitLink`` maps an open interval ``(lower, upper)`` to the real line
with a logit, so a parameter that misbehaves at both edges of its support can
carry an unconstrained linear predictor.  The inverse is strictly interior for
every finite ``eta``, which is what ``_validate_link_support`` requires of a
bounded link at its ``eta = +-20`` probe.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy.special import expit

from superglm.links import CloglogLink, IdentityLink, LogLink, between_walls


def _finite_wall(value: object, *, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} wall must be a finite real number")
    try:
        wall = float(value)  # ty: ignore[invalid-argument-type] -- validated conversion boundary
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} wall must be a finite real number") from exc
    if not math.isfinite(wall):
        raise ValueError(f"{name} wall must be a finite real number")
    return wall


@dataclass(frozen=True)
class BoundedLogitLink:
    """Logit between two configured walls: ``value = lower + (upper - lower) expit(eta)``.

    The represented inverse is clipped to the nearest interior floats. Inverse
    derivatives describe the underlying smooth logistic map, evaluated in
    float64, not the rounded/clipped output. Saturation and underflow can still
    make those analytic derivatives numerically zero.
    """

    lower: float = 0.0
    upper: float = 1.0

    def __post_init__(self) -> None:
        lower = _finite_wall(self.lower, name="lower")
        upper = _finite_wall(self.upper, name="upper")
        if not lower < upper:
            raise ValueError("bounded logit walls must be strictly ordered")
        if not math.isfinite(upper - lower):
            raise ValueError("bounded logit walls must have a finite span")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        if np.nextafter(lower, upper) > np.nextafter(upper, lower):
            raise ValueError(
                "bounded logit walls are too close together for the inverse to stay strictly "
                "inside them in float64"
            )

    @property
    def _span(self) -> float:
        return self.upper - self.lower

    def _interior(self, value: NDArray, *, name: str) -> NDArray[np.float64]:
        try:
            values = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} input must be finite and strictly between the walls") from exc
        if (
            not np.all(np.isfinite(values))
            or np.any(values <= self.lower)
            or np.any(values >= self.upper)
        ):
            raise ValueError(f"{name} input must be finite and strictly between the walls")
        return values

    def link(self, mu: NDArray) -> NDArray[np.float64]:
        values = self._interior(mu, name="link")
        return np.log(values - self.lower) - np.log(self.upper - values)

    def inverse(self, eta: NDArray) -> NDArray[np.float64]:
        probability = expit(np.asarray(eta, dtype=np.float64))
        return np.clip(
            self.lower + self._span * probability,
            np.nextafter(self.lower, self.upper),
            np.nextafter(self.upper, self.lower),
        )

    def delta_inverse(self, eta: NDArray, eta_hat: NDArray) -> NDArray[np.float64]:
        """``inverse``'s tangent at ``eta_hat``, read at ``eta`` and kept between the walls."""
        tangent = self.inverse(eta_hat) + self.deriv_inverse(eta_hat) * (eta - eta_hat)
        return between_walls(tangent, self.lower, self.upper)

    def deriv(self, mu: NDArray) -> NDArray[np.float64]:
        values = self._interior(mu, name="derivative")
        return self._span / ((values - self.lower) * (self.upper - values))

    def deriv_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        values = np.asarray(eta, dtype=np.float64)
        # The complement stays accurate even when expit(values) rounds to one.
        return self._span * expit(values) * expit(-values)

    def deriv2_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        values = np.asarray(eta, dtype=np.float64)
        probability = expit(values)
        complement = expit(-values)
        return self._span * probability * complement * (complement - probability)

    def deriv3_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        """``d^3 mu / d eta^3``; Wood (2011) Appendix D uses it in the REML W-correction."""
        values = np.asarray(eta, dtype=np.float64)
        probability = expit(values)
        complement = expit(-values)
        return self._span * probability * complement * (1.0 - 6.0 * (probability * complement))

    def deriv4_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        """``d^4 mu / d eta^4 = span p q (q - p)(1 - 12 p q)`` with ``q = expit(-eta)``."""
        values = np.asarray(eta, dtype=np.float64)
        probability = expit(values)
        complement = expit(-values)
        product = probability * complement
        return self._span * product * (complement - probability) * (1.0 - 12.0 * product)


class ZeroCloglogLink:
    """Complementary log-log link for a probability of zero: ``eta = log(-log(z))``.

    Equals :class:`CloglogLink` applied to ``1 - z`` (the probability of a positive
    outcome), with inverse values clamped strictly inside ``(0, 1)``. For a Poisson
    count law, ``-log(z)`` is the expected count, so multiplicative effects on
    ``exp(eta)`` scale that rate and a log exposure or observation-period offset enters
    additively; a larger linear predictor means fewer zeros. Unlike a log-log link,
    ``eta`` has the opposite sign.
    """

    _complement = CloglogLink()

    def link(self, mu: NDArray) -> NDArray[np.float64]:
        return np.log(-np.log(np.asarray(mu, dtype=np.float64)))

    def inverse(self, eta: NDArray) -> NDArray[np.float64]:
        with np.errstate(over="ignore"):
            value = np.exp(-np.exp(np.asarray(eta, dtype=np.float64)))
        return between_walls(value, 0.0, 1.0)

    def deriv(self, mu: NDArray) -> NDArray[np.float64]:
        return 1.0 / (mu * np.log(mu))

    def deriv_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        return -self._complement.deriv_inverse(eta)

    def deriv2_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        return -self._complement.deriv2_inverse(eta)

    def deriv3_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        return -self._complement.deriv3_inverse(eta)

    def deriv4_inverse(self, eta: NDArray) -> NDArray[np.float64]:
        return -self._complement.deriv4_inverse(eta)


# The links a compiled row kernel applies, by exact class: each gives the kind of its inverse and
# the open interval its values fill.
ROW_LINKS: dict[type, Callable[..., tuple[str, float, float]]] = {
    IdentityLink: lambda link: ("identity", -math.inf, math.inf),
    LogLink: lambda link: ("log", 0.0, math.inf),
    BoundedLogitLink: lambda link: ("logit", link.lower, link.upper),
}


__all__ = ["BoundedLogitLink", "ZeroCloglogLink", "ROW_LINKS"]
