"""Display scale and labels for :meth:`SuperGLM.plot`.

``shown_as`` maps a model's link and ``scale`` to a ``Shown`` descriptor.
``shown_term``, ``panel_term`` and ``shown_interaction`` place the selected
values into the relativity and interval fields that panels read, and
``Shown.write`` formats displayed numbers consistently across renderers.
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
    """Display specification for plotted term values: factors or link-scale amounts.

    ``name`` labels axes, legends and tooltips; ``multiplies`` distinguishes
    exponentiated factors from additive link-scale effects; ``no_effect`` is the
    reference line height (1.0 or 0.0); ``hover`` is the Plotly tooltip format
    (four decimals for factors, four significant figures for amounts).
    """

    name: str = "Relativity"
    multiplies: bool = True
    no_effect: float = 1.0
    hover: str = ".4f"

    def write(self, value: Any, factor: str = ".4g", digits: int = 3) -> str:
        """Format ``value`` for display labels and tooltips.

        Uses format specification ``factor`` for multiplicative factors and
        ``digits`` significant figures for additive amounts so small values do
        not round to ``0.00``.
        """
        if self.multiplies:
            return format(value, factor)
        return f"{float(f'{value:.{digits}g}') + 0.0:g}"  # + 0.0 turns -0.0 into 0


FACTOR = Shown()
EFFECT = Shown("η (link scale)", multiplies=False, no_effect=0.0, hover=".4r")


def shown_as(link: Link, scale: str | None) -> Shown:
    """Return the display specification for ``link`` and ``scale``.

    ``scale=None`` matches the link: multiplicative factors on log, floored log
    and logit links, and additive amounts on all other links. ``"response"``
    forces factors and ``"link"`` forces link-scale effects.
    """
    if scale == "link":
        return EFFECT
    acts = transform_for_link(link)
    if scale == "response" or acts.kind != "additive":
        return FACTOR
    where = "" if acts.link == "identity" else f" ({acts.link} link)"
    return replace(EFFECT, name=f"Added amount{where}")


def shown_term(ti: TermInference, shown: Shown) -> TermInference:
    """Return a copy of ``ti`` with its plotted scale in the relativity and interval fields.

    For additive amounts, intervals are recomputed on the link scale from
    ``se_log_relativity`` so large effects are not distorted by exponentiation
    overflow or clipping.
    """
    if shown.multiplies and ti.kind == "numeric":
        return ti  # Its interval is not clipped: a column in small units has a large slope.
    if shown.multiplies:  # Clip factors to [exp(-500), exp(500)], matching CI limits.
        ends = _safe_exp(-np.inf), _safe_exp(np.inf)
        return replace(ti, relativity=np.clip(cast(Any, ti.relativity), *ends))
    effect: Any = ti.log_relativity
    drawn: dict[str, Any] = {"relativity": effect}
    if ti.se_log_relativity is not None:
        reach = critical_value(ti.alpha, ti.interval_df)
        for z, band in ((reach, ""), (ti.critical_value_simultaneous, "_simultaneous")):
            if z is not None:
                half = z * ti.se_log_relativity
                drawn |= {f"ci_lower{band}": effect - half, f"ci_upper{band}": effect + half}
    if (curve := ti.smooth_curve) is not None:
        drawn["smooth_curve"] = replace(curve, relativity=curve.log_relativity)
    if (at := ti.missing) is not None:
        low, high = link_interval(at, ti.alpha)
        drawn["missing"] = replace(at, relativity=at.log_relativity, ci_lower=low, ci_upper=high)
    return replace(ti, **drawn)


def panel_term(
    ti: TermInference, shown: Shown, model: Any, grouped_level_display: str
) -> tuple[TermInference, GroupedTermDisplay | None]:
    """Prepare ``ti`` for panel rendering and return any categorical level grouping.

    Applies ``grouped_level_display`` to categorical terms, resamples piecewise
    terms onto a display grid using the knot covariance quadratic form for
    between-knot intervals, and converts values to ``shown``.
    """
    display = None
    if ti.kind == "categorical":
        display = project_grouped_term_for_display(model, ti, grouped_level_display)
        ti = display.term
    return shown_term(piecewise_display_term(ti), shown), display


def shown_interaction(raw: dict[str, Any], shown: Shown) -> dict[str, Any]:
    """Return an interaction payload converted to ``shown``, with ``shown`` attached.

    For additive amounts, each ``log_`` entry replaces its matching factor key
    (and ``coef`` replaces ``relativity_per_unit_unit``).
    """

    def drawn(values: dict[str, Any]) -> dict[str, Any]:
        return values | {k.replace("log_", ""): v for k, v in values.items() if "log_" in k}

    if not shown.multiplies:
        raw = drawn(raw)
        if "per_level" in raw:
            raw["per_level"] = {level: drawn(curve) for level, curve in raw["per_level"].items()}
        if "relativity_per_unit_unit" in raw:
            raw["relativity_per_unit_unit"] = raw["coef"]
    return raw | {"shown": shown}
