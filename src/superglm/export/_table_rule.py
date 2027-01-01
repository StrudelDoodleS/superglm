"""NEON: How a prediction follows from its rating tables, in words, for each link.

NEON: ``table_rule`` gives the name of the rule and the sentence the workbook prints. The sentence
is all a reader needs: on a link with no factor or odds ratio it writes the link's inverse as a
spreadsheet formula.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from superglm import links
from superglm._link_display import transform_for_link
from superglm.features.constraint import _fmt


def _inverse_formula(link: Any) -> str:
    """NEON: The link's inverse at ``sum`` as a spreadsheet formula; the link's name if it is not one of ours."""
    from superglm.distributional.families._links import BoundedLogitLink, ZeroCloglogLink
    from superglm.distributional.families.tweedie import BoundedPowerLink

    kind = type(link)
    if kind in (BoundedLogitLink, BoundedPowerLink):
        return f"{link.lower!r} + {link.upper - link.lower!r} / (1 + EXP(-sum))"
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
    }.get(kind, f"the inverse of {kind.__name__} at sum")


def link_floor(link: Any) -> float:
    """NEON: The floor ``c`` of a link whose inverse is ``c + exp(eta)``; 0 for a log link."""
    return float(getattr(link, "floor", link.inverse(np.zeros(1))[0] - 1.0))


def table_rule(
    link: Any, quantity: str, held: tuple[float, float] | None = None
) -> tuple[str, str]:
    """NEON: ``(name, sentence)``: how ``quantity`` follows from a base and one number a block.

    NEON: ``held`` are the two ends the model keeps its prediction between, or ``None``.
    """
    shown = transform_for_link(link)
    if shown.link == "identity":
        name, said = "sum", f"{quantity} = base + every amount."
    elif shown.adds:
        name = "inverse_of_sum"
        said = f"sum = base + every amount; {quantity} = {_inverse_formula(link)}."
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
        said += f" The sum must be {links.eta_domain_text(link)}; elsewhere the model has no value."
    if held is not None:
        said += " The model holds it between {!r} and {!r}.".format(*map(float, held))
    return name, said
