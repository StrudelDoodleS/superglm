"""Leading-order check for random effects with too few rows per level for REML's Laplace approximation.

``thin_level_record`` estimates each random effect's downward standard-deviation bias from the
terminal working Gram diagonal and returns a ``SmoothingIdentificationWarning`` payload when
any term reaches ``_TOLD``.

Method: REML replaces the integral over each level's effect by a Gaussian curve at the mode
(the Laplace approximation). For one random intercept with fitted variance ``s2`` and level
credibilities ``Z``, the next term of the Laplace expansion (Shun and McCullagh 1995,
*JRSS B* 57) biases the fitted standard deviation downwards by a relative fraction
``1 - exp(-s2 * sum(Z (1 - Z)^2 max(a Z, c)) / (4 sum(Z^2)))``, with ``a`` and ``c`` from
``_bend``. Performance iteration (``discrete=True``) also holds working weights fixed during
each smoothing step, replacing ``(1 - Z)^2`` with ``(1 - Z)(1 + Z)``. When several random
effects are present, each is judged with the others held at their fitted values.
"""

from __future__ import annotations

import math
from collections.abc import Collection

import numpy as np

from superglm._weight_units import likelihood_scale, scale_penalties
from superglm.distributions import Binomial, NegativeBinomial, Poisson, Tweedie
from superglm.group_matrix import RandomEffectGroupMatrix
from superglm.links import CloglogLink, LogitLink, LogLink, ProbitLink
from superglm.solvers._structured.operators import compact_operator_diagonal

#: Leading-order relative shortfall in fitted standard deviation at which the warning fires.
_TOLD = 0.1


def _bend(family, link, mean: float) -> tuple[float, float] | None:
    """Return ``(a, c)`` measuring how log working information bends with the linear predictor, or ``None``.

    ``a`` is the squared first derivative and ``c`` the curvature scale, derived analytically for
    binomial logit and log-link count/Tweedie expected information and calibrated empirically for
    probit and cloglog (using the weighted response ``mean``). Returns ``None`` for unchecked pairs
    such as Gaussian (exact REML) and Gamma.
    """
    if isinstance(family, Binomial):
        flat = {LogitLink: 0.5, ProbitLink: 1.5, CloglogLink: 2.0 * mean}.get(type(link))
        return None if flat is None else (1.0, flat)
    if isinstance(family, Poisson | NegativeBinomial | Tweedie) and isinstance(link, LogLink):
        return (2.0 - getattr(family, "p", 1.0)) ** 2, 0.0
    return None


def thin_level_record(
    model, y, gram, estimated_names: Collection[str], observations: float
) -> dict[str, object] | None:
    """Return the thin-level diagnostic record and warning text for ``model``, or ``None`` if no term triggers.

    Reads each estimated ``RandomEffect`` level's working information directly from the diagonal of
    the terminal refit's working Gram ``gram`` (``X'WX``), without revisiting training rows.
    ``observations`` is the statistical observation count used to report ``rows_per_level``.
    """
    from superglm.inference.random_effects import COLLAPSED_EDF
    from superglm.model.reml_finalize import variance_component

    result, found = model._result, {}
    components = [
        component
        for component in model._reml_penalties
        if component.name in estimated_names
        and isinstance(model._dm.group_matrices[component.group_index], RandomEffectGroupMatrix)
    ]
    if not components:
        return None
    bend = _bend(model._distribution, model._link, float(np.average(y, weights=model._fit_weights)))
    if bend is None:
        return None
    slope, flat = bend
    diagonal = np.diag(gram) if isinstance(gram, np.ndarray) else compact_operator_diagonal(gram)
    for component in components:
        given = float(model._reml_lambdas[component.name])
        information = diagonal[component.group_sl]
        z = information / (information + scale_penalties(given, result.weight_exponent))
        if z.sum() < COLLAPSED_EDF:
            continue
        variance = variance_component(likelihood_scale(result), given, result.weight_exponent)
        moved = 1.0 + z if model._discrete else 1.0 - z
        error = np.sum(z * (1.0 - z) * moved * np.maximum(slope * z, flat)) / np.sum(z * z)
        missing = -math.expm1(-0.25 * variance * float(error))
        if missing >= _TOLD:
            found[component.group_name] = {
                "standard_deviation": math.sqrt(variance),
                "rows_per_level": float(observations / np.count_nonzero(information)),
                "missing_share": missing,
            }
    if not found:
        return None
    told = "; ".join(
        f"{name!r}: {term['rows_per_level']:.3g} rows per level, standard deviation "
        f"{term['standard_deviation']:.3g} (likely too small by about "
        f"{5 * round(20 * term['missing_share'])}%)"
        for name, term in found.items()
    )
    binned = " Refitting with discrete=False removes part of the bias." if model._discrete else ""
    note = (
        f"Random effects with too few rows per level for REML's Laplace approximation: {told}. "
        "Level effects are shrunk too far towards the overall mean. Group levels into fewer, "
        f"larger groups.{binned} Where the standard deviation or a binary-model slope is itself "
        "the quantity of interest, use software that integrates each level directly "
        "(such as lme4's glmer with nAGQ > 1)."
    )
    return {"random_effects": found, "note": note}
