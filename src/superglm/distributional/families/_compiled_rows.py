"""Compiled predictor rows for the families whose law has a row kernel."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.families._links import ROW_LINKS
from superglm.distributional.family import FamilyLikelihoodPlan, ParameterSpec, ParameterSupport
from superglm.distributional.kernels._predictor_rows import LawRows, PredictorRows, predictor_rows
from superglm.links import Link, declared_eta_domain


class _Host(Protocol):
    @property
    def parameters(self) -> tuple[ParameterSpec, ...]: ...

    def _law_rows(self, y: NDArray[np.float64], plan: FamilyLikelihoodPlan) -> LawRows: ...


def compiled_link_eligible(link: Link) -> bool:
    """Whether ``link`` keeps its class's inverse and declares no ``eta_domain``."""
    return declared_eta_domain(link) is None and "inverse" not in getattr(link, "__dict__", {})


def _row_link(link: Link, support: ParameterSupport) -> tuple[str, float, float] | None:
    """``link``'s compiled form, where it keeps every value inside ``support``."""
    if not compiled_link_eligible(link):
        return None
    form = ROW_LINKS.get(type(link))
    if form is None:
        return None
    kind, low, high = form(link)
    above = support.lower is None or low >= support.lower
    below = support.upper is None or high <= support.upper
    return (kind, low, high) if above and below else None


class CompiledRows:
    """Compiled rows for a family whose ``_law_rows`` names its law's kernel."""

    def predictor_rows(
        self: _Host,
        y: NDArray,
        plan: FamilyLikelihoodPlan,
        links: Sequence[Link],
        shared_last: bool,
    ) -> PredictorRows | None:
        """Compiled rows in predictor coordinates, or None where these links or rows need
        ``evaluate_natural``: links with a compiled form, and every row observed exactly.
        ``shared_last`` is not read: the last parameter is a row predictor like the others.
        """
        del shared_last
        forms = [_row_link(link, spec.support) for link, spec in zip(links, self.parameters)]
        known = [form for form in forms if form is not None]
        observation = getattr(plan, "observation", None)
        if len(known) != len(self.parameters) or observation is None or not observation.is_complete:
            return None
        return predictor_rows(known, self._law_rows(np.asarray(y, dtype=np.float64), plan))


class CompiledThirdRows(CompiledRows):
    """:class:`CompiledRows` whose law's kernel has third derivatives too."""

    def predictor_third_rows(
        self: _Host, y: NDArray, plan: FamilyLikelihoodPlan, links: Sequence[Link]
    ) -> PredictorRows | None:
        """:meth:`predictor_rows` for a gradient pass."""
        return CompiledRows.predictor_rows(self, y, plan, links, shared_last=False)


def multiplied_rows(law: str, response: NDArray[np.float64], plan) -> LawRows:
    """``law``'s rows where a plan's whole weight is the row's mass."""
    carrier = float(np.sum(plan.parameter_independent_carrier, dtype=np.float64))
    return LawRows(law, response, carrier, multiplier=plan.multiplier)


__all__ = ["CompiledRows", "CompiledThirdRows", "LawRows", "multiplied_rows"]
