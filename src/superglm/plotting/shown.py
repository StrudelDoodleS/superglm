"""NEON: Which numbers ``SuperGLM.plot()`` draws for a term, and what they are called.

NEON: ``shown_as`` decides, from the link and ``scale=``. ``panel_term`` and
``shown_interaction`` put the decided numbers where the panels read a
relativity and its interval, and ``Shown.write`` is how they are written, so
no panel decides for itself.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np

from superglm._link_display import transform_for_link
from superglm.inference._term_types import TermInference, _safe_exp, critical_value
from superglm.links import Link
from superglm.plotting.common import link_interval, piecewise_display_term
from superglm.plotting.group_display import GroupedTermDisplay, project_grouped_term_for_display


@dataclass(frozen=True)
class Shown:
    """NEON: A term drawn as the factor ``exp(effect)`` (``multiplies``) or as the effect itself.

    NEON: ``name`` is what axes, legends and tooltips call the drawn number.
    """

    name: str = "Relativity"
    multiplies: bool = True

    @property
    def no_effect(self) -> float:
        """NEON: The drawn number of a term that changes nothing: 1 for a factor, 0 for an amount."""
        return 1.0 if self.multiplies else 0.0

    @property
    def hover(self) -> str:
        """NEON: Plotly's format for the drawn number in a tooltip: four decimals of a factor, four
        significant digits of an amount."""
        return ".4f" if self.multiplies else ".4r"

    def write(self, value: Any, factor: str = ".4g", digits: int = 3) -> str:
        """NEON: ``value`` as text: a factor in the format ``factor``, an amount to ``digits``
        significant digits, so that a small one does not read as 0."""
        if self.multiplies:
            return format(value, factor)
        return f"{float(f'{value:.{digits}g}') + 0.0:g}"  # NEON: + 0.0 writes -0 as 0


FACTOR = Shown()


def shown_as(link: Link, scale: str | None) -> Shown:
    """NEON: Return how ``plot(scale=scale)`` draws the terms of a model with this link.

    NEON: ``None`` draws what a term does on the link: a factor on a log, floored log or
    logit link, and the amount it adds on any other.
    """
    if scale == "link":
        return Shown("η (link scale)", multiplies=False)
    acts = transform_for_link(link)
    if scale == "response" or acts.kind != "additive":
        return FACTOR
    where = "" if acts.link == "identity" else f" ({acts.link} link)"
    return Shown(f"Added amount{where}", multiplies=False)


def shown_term(ti: TermInference, shown: Shown) -> TermInference:
    """NEON: Return ``ti`` with the drawn numbers in its relativity and interval fields.

    NEON: An added amount is the effect itself, and its interval is built from the standard
    error, because the exponentials on ``ti`` overflow or are clipped for large amounts.
    """
    if shown.multiplies:  # NEON: cut a factor where its interval is cut, at exp(-500) and exp(500)
        ends = _safe_exp(-np.inf), _safe_exp(np.inf)
        return replace(ti, relativity=np.clip(cast(Any, ti.relativity), *ends))
    effect: Any = ti.log_relativity
    drawn: dict[str, Any] = {"relativity": effect}
    if ti.se_log_relativity is not None:
        half = critical_value(ti.alpha, ti.interval_df) * ti.se_log_relativity
        drawn |= {"ci_lower": effect - half, "ci_upper": effect + half}
        if ti.critical_value_simultaneous is not None:
            half = ti.critical_value_simultaneous * ti.se_log_relativity
            drawn |= {
                "ci_lower_simultaneous": effect - half,
                "ci_upper_simultaneous": effect + half,
            }
    if (curve := ti.smooth_curve) is not None:
        drawn["smooth_curve"] = replace(curve, relativity=curve.log_relativity)
    if (level := ti.missing) is not None:
        low, high = link_interval(level, ti.alpha)
        drawn["missing"] = replace(
            level, relativity=level.log_relativity, ci_lower=low, ci_upper=high
        )
    return replace(ti, **drawn)


def panel_term(
    ti: TermInference, shown: Shown, model: Any, grouped_level_display: str
) -> tuple[TermInference, GroupedTermDisplay | None]:
    """NEON: Return ``ti`` as a panel draws it, and the grouping of its levels (``None`` for a curve).

    NEON: A broken line gets a grid between its knots: its interval there is the quadratic form of
    the two nearest knots, not a straight line between their limits.
    """
    display = None
    if ti.kind == "categorical":
        display = project_grouped_term_for_display(model, ti, grouped_level_display)
        ti = display.term
    return shown_term(piecewise_display_term(ti), shown), display


def shown_interaction(raw: dict[str, Any], shown: Shown) -> dict[str, Any]:
    """NEON: Return an interaction's numbers as drawn, with ``shown`` beside them.

    NEON: ``raw`` holds each factor beside its logarithm, whose key has ``log_`` in it. For an
    added amount the logarithm takes the factor's key.
    """
    if shown.multiplies:
        return {**raw, "shown": shown}

    def drawn(values: dict[str, Any]) -> dict[str, Any]:
        return values | {k.replace("log_", ""): v for k, v in values.items() if "log_" in k}

    raw = drawn(raw) | {"shown": shown}
    if "per_level" in raw:
        raw["per_level"] = {level: drawn(curve) for level, curve in raw["per_level"].items()}
    if "relativity_per_unit_unit" in raw:
        raw["relativity_per_unit_unit"] = raw["coef"]
    return raw
