"""Link-scale to display-scale transforms shared by plotting and the editor.

A term's curve is its additive contribution ``f`` to one linear predictor. On a
log link, or a shifted log ``floor + exp(eta)``, adding ``f`` multiplies the
parameter (above its floor) by ``exp(f)``; on a logit link it multiplies the
odds. On any other link no multiplicative factor exists and the curve is ``f``
itself. A parameter declared with role ``size`` on a plain log link shows the
relativity of its reciprocal ``1 / theta``, ``exp(-f)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from superglm import links
from superglm.links import Link, PowerLink, _is_shifted_log_link, outside_eta_domain

Kind = Literal["relativity", "inverse_theta", "additive"]

# Overflow guard for exp(log_rel ± z * se).  exp(500) ≈ 1.4e217, safely
# within float64 range; quasi-separated levels get large but finite CIs
# instead of inf/nan.
_MAX_LOG_REL = 500.0

# The smallest positive value a relativity is converted from: the log of a value at
# or below zero does not exist, so it is held here.
_SMALLEST = 1.0e-12

# Link-scale points at which a link's inverse is compared with the standard inverses.
_LINK_PROBE = np.linspace(-1.5, 1.5, 7)

# The unit roundoff of float64.
_U = 2.0**-53


@dataclass(frozen=True)
class DisplayTransform:
    """Between a term's link-scale effect and the displayed value for it.

    ``relativity`` shows ``exp(effect)``; ``inverse_theta`` shows ``exp(-effect)``,
    the relativity of the overdispersion ``1 / theta``, which falls as the
    recorded effect rises; ``additive`` shows the effect itself. ``link`` names
    the fitted link for labels only, so two transforms of one kind compare equal.
    """

    kind: Kind = "relativity"
    link: str = field(default="log", compare=False)

    @property
    def _direction(self) -> float:
        return -1.0 if self.kind == "inverse_theta" else 1.0

    def to_display(self, effect: ArrayLike) -> NDArray[np.float64]:
        if self.kind == "additive":
            return np.array(effect, dtype=np.float64)
        return np.exp(self._direction * np.asarray(effect, dtype=np.float64))

    def to_bounded_display(self, effect: ArrayLike) -> NDArray[np.float64]:
        """``to_display`` of ``effect`` that stays finite: a relativity's effect is held within
        +-500 first, as a band end or a refit line no float64 exponential holds is drawn at that
        edge. An added amount is drawn as it is."""
        if self.kind == "additive":
            return self.to_display(effect)
        bounded = np.clip(np.asarray(effect, dtype=np.float64), -_MAX_LOG_REL, _MAX_LOG_REL)
        return self.to_display(bounded)

    def from_display(self, values: ArrayLike) -> NDArray[np.float64]:
        v = np.asarray(values, dtype=np.float64)
        if self.kind == "additive":
            return v.copy()
        return self._direction * np.log(np.maximum(v, _SMALLEST))

    def to_payload(self) -> dict[str, str]:
        return {"kind": self.kind, "link": self.link}

    @property
    def increasing(self) -> bool:
        """Whether the shown value rises with the effect; the overdispersion's falls."""
        return self.kind != "inverse_theta"

    @property
    def no_effect(self) -> float:
        """The shown value of a zero effect: 1 for a relativity, 0 for an added amount."""
        return 0.0 if self.kind == "additive" else 1.0

    @property
    def adds(self) -> bool:
        """Return whether displayed values add (any link except log, floored log and logit)."""
        return self.kind == "additive"

    @property
    def column(self) -> str:
        """Rating-table value column heading: ``"Amount"``, ``"Odds ratio"`` or ``"Relativity"``."""
        return "Amount" if self.adds else "Odds ratio" if self.link == "logit" else "Relativity"

    @property
    def number(self) -> str:
        """Describe the displayed quantity in prose (factor, odds ratio, or additive amount)."""
        if self.kind == "additive":
            return f"an amount added on the scale of the {self.link} link"
        return "an odds ratio" if self.link == "logit" else "a factor"


RELATIVITY = DisplayTransform("relativity", "log")
INVERSE_THETA = DisplayTransform("inverse_theta", "log")
ADDITIVE = DisplayTransform("additive", "identity")


def _inverse_is(link: Link, expected: NDArray[np.float64], rtol: float = 1.0e-10) -> bool:
    """Whether ``link`` maps the probe points to ``expected`` within ``rtol``.

    Returns ``False`` without calling ``link.inverse`` if any probe point falls outside the
    link's declared ``eta`` domain.
    """
    if (outside := outside_eta_domain(link)) is not None and outside(_LINK_PROBE).any():
        return False
    try:
        values = np.asarray(link.inverse(_LINK_PROBE), dtype=np.float64)
    except (AttributeError, TypeError, ValueError, ArithmeticError):
        return False
    return values.shape == _LINK_PROBE.shape and bool(
        np.allclose(values, expected, rtol=rtol, atol=0.0)
    )


def link_name(link: Link) -> str:
    """Return the short display name of ``link`` (``log``, ``floored_log``, ``logit``,
    ``identity``, or snake-case class stem with exponent for :class:`PowerLink`).

    A link is named by what its inverse does, never by its class, so a subclass that
    changes the mapping is not read as its parent.
    """
    # The probe crosses eta = 0, where an inverse link divides by zero.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Within four roundings of exp, so a floor however small reads as a floored log.
        if _inverse_is(link, np.exp(_LINK_PROBE), rtol=4.0 * _U):
            return "log"
        if _is_shifted_log_link(link):
            return "floored_log"
        if _inverse_is(link, 1.0 / (1.0 + np.exp(-_LINK_PROBE))):
            return "logit"
        if _inverse_is(link, _LINK_PROBE):
            return "identity"
    stem = type(link).__name__.removesuffix("Link") or type(link).__name__
    power = f"({float(link.power)})" if isinstance(link, PowerLink) else ""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", stem).lower() + power


def transform_named(name: str) -> DisplayTransform:
    """Return the :class:`DisplayTransform` for a link name returned by :func:`link_name`."""
    if name in ("log", "identity"):
        return RELATIVITY if name == "log" else ADDITIVE
    return DisplayTransform("relativity" if name in ("floored_log", "logit") else "additive", name)


def transform_for_link(link: Link, *, reciprocal: bool = False) -> DisplayTransform:
    """How a term on ``link`` is shown: a relativity on a log, shifted log or logit link,
    the added amount on any other.

    ``reciprocal`` shows the relativity of the parameter's reciprocal, which a plain
    log link alone makes a factor: ``1 / theta`` is ``exp(-eta)``.
    """
    shown = transform_named(link_name(link))
    return INVERSE_THETA if reciprocal and shown is RELATIVITY else shown


def shown_on(model) -> DisplayTransform:
    """Return the :class:`DisplayTransform` for a model's fitted link."""
    return transform_for_link(model._link)


def _inverse_formula(link: Any) -> str:
    """Return the inverse of ``link`` at ``sum`` as a spreadsheet formula.

    Falls back to prose naming the link class for custom links outside the built-in set.
    """
    from superglm.distributional.families._links import BoundedLogitLink, ZeroCloglogLink
    from superglm.distributional.families.tweedie import BoundedPowerLink

    kind = type(link)
    if kind in (BoundedLogitLink, BoundedPowerLink):
        return f"{link.lower!r} + {link.upper - link.lower:.15g} / (1 + EXP(-sum))"
    if kind is links.PowerLink:
        return f"sum ^ (1 / {float(link.power)!r})"
    if kind is links.NegativeBinomialLink:
        return f"{float(link.theta)!r} * EXP(sum) / (1 - EXP(sum))"
    return {
        links.ProbitLink: "NORM.S.DIST(sum, TRUE)",
        links.CloglogLink: "1 - EXP(-EXP(sum))",
        links.CauchitLink: "0.5 + ATAN(sum) / PI()",
        links.InverseLink: "1 / sum",
        links.InverseSquaredLink: "1 / SQRT(sum)",
        links.SqrtLink: "sum ^ 2",
        ZeroCloglogLink: "EXP(-EXP(sum))",
    }.get(kind, f"the inverse of {kind.__name__} applied to sum")


def link_floor(link: Link) -> float:
    """Return the shift ``c`` of a floored log link ``c + exp(eta)``, or ``0.0`` for a log link."""
    return float(getattr(link, "floor", link.inverse(np.zeros(1))[0] - 1.0))


def table_rule(
    link: Link, quantity: str, held: tuple[float, float] | None = None
) -> tuple[str, str]:
    """Return ``(rule, note)`` describing how ``quantity`` is computed from the rating tables.

    ``rule`` is one of ``"identity"``, ``"floor_plus_product"``, ``"odds"``, ``"sum"`` or
    ``"inverse_of_sum"``. ``note`` states the calculation in order for a reader who has only the
    workbook, using a spreadsheet formula for additive links with a non-identity inverse. When
    ``held`` is given as ``(low, high)``, ``note`` appends the working-mean clipping interval.
    """
    from superglm.features.constraint import _fmt

    shown = transform_for_link(link)
    if shown.link == "identity":
        name, said = "sum", f"{quantity} = base + the amount from each table."
    elif shown.adds:
        name = "inverse_of_sum"
        said = f"sum = base + the amount from each table; {quantity} = {_inverse_formula(link)}."
    elif shown.link == "logit":
        name = "odds"
        said = f"odds = base x product of the odds ratios; {quantity} = odds / (1 + odds)."
    elif floor := link_floor(link):
        name = "floor_plus_product"
        said = (
            f"{quantity} = floor + base x product of the relativities; the floor is {_fmt(floor)}."
        )
    else:
        name, said = "identity", f"{quantity} = base x product of the relativities."
    if links.declared_eta_domain(link) is not None:
        said += (
            f" The sum must be {links.eta_domain_text(link)}; "
            "outside that range the model gives no value."
        )
    if held is not None:
        said += " Clip the result to between {!r} and {!r}.".format(*map(float, held))
    return name, said
