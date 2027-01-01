"""Information criteria and the parameter counts they use across every surface.

``counted_parameters`` decomposes a fitted model's parameter count into fit,
smoothing, family and offset-held parts; ``information_criteria`` and
``ebic_term`` evaluate AIC, AICc, BIC and EBIC from that count; and
``carry_estimates`` transfers estimated costs to library-built revisions and
refits on the same data.

Not here: the smoothing-cost formula itself (``reml.smoothing_cost``).
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np

from superglm.distributions import scale_is_known
from superglm.model import fit_method
from superglm.model.fit_state import fitted_lambda2
from superglm.model.reml_setup import fitted_penalties
from superglm.model.state_ops import edf_from_rows
from superglm.types import LambdaPolicy


@dataclass(frozen=True)
class CountedParameters:
    """Parameter counts used by a fitted model's information criteria.

    ``fit`` is ``effective_df``. ``smoothing`` maps each estimated smoothing
    parameter name (matching ``reml_diagnostics()["lambdas"]``) to its
    smoothing cost, or is ``None`` when a search chose the smoothing and the
    cost cannot be recovered. ``family`` names the family parameters estimated
    by the fit (1 each). ``held`` is the ``effective_df`` of terms held in an
    editor refit's offset, or ``None`` for an earlier-release offset refit that
    did not record it. ``rounding`` is the rounding error carried by ``fit``
    plus that of any terms held from a source fit (``0.0`` when nothing is
    penalised).
    """

    fit: float
    smoothing: Mapping[str, float] | None = None
    family: tuple[str, ...] = ()
    held: float | None = 0.0
    rounding: float = 0.0

    @property
    def aic_df(self) -> float:
        """Parameter count used by AIC and AICc (omits smoothing if ``None``)."""
        return self.bic_df + math.fsum((self.smoothing or {}).values())

    @property
    def bic_df(self) -> float:
        """Parameter count used by BIC and EBIC (omits the smoothing's part)."""
        return self.fit + (self.held or 0.0) + len(self.family)

    def summary_info(self, size: float) -> dict[str, Any]:
        """Return summary metadata fields consumed by ``summary.information_notes``."""
        smoothing = None if self.smoothing is None else math.fsum(self.smoothing.values())
        return {
            "aic_df": self.aic_df,
            "smoothing_df": smoothing,
            "family_estimated": self.family,
            "held_df": self.held,
            "likelihood_size": size,
        }


def information_criteria(
    log_likelihood: float, counted: CountedParameters, size: float
) -> dict[str, float]:
    """Compute ``aic``, ``bic`` and ``aicc`` from ``log_likelihood`` and ``counted``.

    ``size`` is the weight contract's observation count (``dispersion.observation_count``).
    ``aicc`` is ``inf`` unless the spare room ``size - counted.aic_df - 1`` exceeds
    ``counted.rounding``.
    """
    df = counted.aic_df
    aic = -2.0 * log_likelihood + 2.0 * df
    spare = size - df - 1.0
    return {
        "aic": float(aic),
        "bic": float(-2.0 * log_likelihood + np.log(size) * counted.bic_df),
        "aicc": float(aic + 2.0 * df * (df + 1.0) / spare)
        if spare > counted.rounding
        else float("inf"),
    }


def ebic_term(groups: int, active: int, gamma: float = 0.5) -> float:
    """Return the EBIC complexity term ``2 * gamma * log(C(groups, active))`` (Chen & Chen 2008)."""
    import scipy.linalg  # noqa: F401  (entered before scipy.special: tests/test_import_compat.py)
    from scipy.special import gammaln

    return 2.0 * gamma * (gammaln(groups + 1) - gammaln(active + 1) - gammaln(groups - active + 1))


# Profiled family parameters beyond dispersion and the model attribute that records each.
# Fixed values passed into a family constructor are not counted.
_PROFILED = {"p": "_tweedie_profile_result", "theta": "_nb_profile_result"}


# AICc divides its finite-sample correction by the spare room ``size - aic_df - 1``, so the
# count's rounding over ``|spare|`` sets that term's relative error; above this threshold the
# slopes' total is read again from the training rows.
_AICC_PRECISION = 1e-6


def counted_parameters(model, size: float | None = None) -> CountedParameters:
    """Return the parameter count for ``model``, including carried source estimates.

    When ``size`` (the observation count AICc divides by) is given and the fit's own EDF
    rounding exceeds ``_AICC_PRECISION`` times ``|size - aic_df - 1|``, re-reads the slopes'
    total from the training rows via :func:`edf_from_rows`, keeping the whole-number
    non-slope part (intercept and held levels). If ``size`` is ``None`` or the rows cannot be
    read (released design, intercept-only fit, or block-solved fit wider than
    ``_WIDEST_EXPANDED``), keeps the fit's own count and rounding.
    """
    carried = fit_method.carried_estimates(model)
    family = () if scale_is_known(model._distribution) else ("dispersion",)
    family += tuple(
        name
        for name, result in _PROFILED.items()
        if getattr(model, result, None) is not None or name in carried.get("family", ())
    )
    own, held = getattr(model.result, "edf_rounding", 0.0), carried.get("rounding", 0.0)
    counted = CountedParameters(
        float(model.result.effective_df),
        _smoothing_shares(model, carried),
        family,
        carried.get("held", None if hasattr(model, "_editor_offset") else 0.0),
        own + held,
    )
    read = edf_from_rows(model) if _unclear(own, counted, size) else None
    if read is None:
        return counted
    _, total, rounding = read
    # Preserve the whole-number non-slope count (intercept and any held levels).
    fit = total + float(np.rint(counted.fit - total))
    return replace(counted, fit=fit, rounding=rounding + held)


def _unclear(rounding: float, counted: CountedParameters, size: float | None) -> bool:
    """Return whether ``rounding`` leaves AICc's spare room on ``size`` observations unsettled.

    ``size`` is the observation count AICc divides by (``None`` returns ``False``); when
    ``True``, the caller re-reads the EDF carrying ``rounding`` from the training rows.
    """
    return size is not None and rounding > _AICC_PRECISION * abs(size - counted.aic_df - 1.0)


def _smoothing_shares(model, carried: Mapping) -> dict[str, float] | None:
    """Return per-parameter smoothing costs, computed once and cached on ``_reml_result``."""
    if "smoothing" in carried:
        held = carried["smoothing"]
    else:  # Earlier-release editor refit that did not record held smoothing costs.
        held = {} if fit_method.smoothing_held_from(model) is None else None
    estimated = _estimated_here(model)
    if held is None or estimated <= held.keys():
        return held
    search = model._reml_result
    if search.smoothing_shares is None:
        # Include held parameters so fixing one back preserves the others' shares.
        search.smoothing_shares = _formed_shares(model, estimated | held.keys())
    return None if search.smoothing_shares is None else {**search.smoothing_shares, **held}


def _estimated_here(model) -> set[str]:
    """Return the smoothing parameter names estimated by ``model``'s own search."""
    if getattr(model, "_reml_result", None) is None:
        return set()
    return {
        component.name
        for component in getattr(model, "_reml_penalties", None) or ()
        if (component.lambda_policy or LambdaPolicy.estimate()).mode == "estimate"
    }


def _formed_shares(model, estimated) -> dict[str, float] | None:
    """Compute ``smoothing_shares`` from ``model``'s retained factor, or ``None`` if unavailable.

    Returns ``None`` when the factor was retired on a released model or the
    coefficients were revised before fits carried their counts.
    """
    from superglm.model.reml_finalize import variance_component_scale
    from superglm.model.retired_state import retained_linear_state
    from superglm.reml.smoothing_cost import smoothing_shares

    solver, family, design = model._solver_pirls_result(), model._distribution, model._dm
    try:
        state = retained_linear_state(model)
    except RuntimeError:
        return None
    if solver.termination_reason == "coefficients_revised":
        return None
    known = scale_is_known(family)
    phi = 1.0 if known else float(variance_component_scale(model).phi)
    if phi == 0.0 or (not known and solver.deviance == 0.0):
        # Constant response fitted without residual variance: smoothing has zero cost.
        return dict.fromkeys(estimated, 0.0)
    return smoothing_shares(
        [None] * len(model._groups) if design is None else design.group_matrices,
        family,
        solver.rank_info.augmented_inverse() if state is None else state.profiled_factor,
        solver.beta,
        dict(model._reml_lambdas),
        model._reml_penalties,
        estimated,
        phi=phi,
        deviance=None if known else float(solver.deviance),
    )


def carry_estimates(source, target, y=None, *, offset: Collection = ()) -> None:
    """Record on ``target`` what ``source`` estimated on the same data and ``target`` holds.

    ``target`` is either a shallow revision copy about to have its coefficients
    modified or a library-built refit on ``y``. Carries every held positive
    smoothing parameter not re-searched by ``target``, any estimated family size
    or power, the ``effective_df`` of terms moved into ``offset``, and the EDF
    ``rounding`` of held terms: a revision keeps the rounding of terms held
    earlier, while moving terms into ``offset`` adds ``source``'s own
    (``counted.rounding``). When moving terms leaves ``target``'s AICc spare
    room on its ``likelihood_size`` unsettled (``_unclear``), re-reads
    ``source``'s EDF via :func:`edf_from_rows` when available, updating the
    moved groups' EDF (keeping the whole-number difference for any REML level
    hold) and ``source``'s own rounding. Records empty estimates when
    ``source`` is unfitted or ``y`` does not begin with ``source``'s training
    responses.
    """
    guard = getattr(source, "_fit_geometry_guard", None)
    others = y is not None and guard is not None and not guard.begins(y)
    if others or source._result is None:
        fit_method.carry(target, smoothing={}, family=(), held=0.0)
        return
    counted, held = counted_parameters(source), None
    recorded = source._group_edf or {}
    moved = {
        group.name: recorded[group.name]
        for group in source._groups
        if group.feature_name in offset and group.name in recorded
    }
    if counted.held is not None:
        held = counted.held + sum(moved.values())
    shares = _held_shares(source, target, counted.smoothing, offset)
    family = tuple(name for name in counted.family if name in _PROFILED)
    # A revision keeps the rounding of terms held earlier; moving terms into ``offset`` adds
    # ``source``'s own (``counted.rounding``).
    earlier = fit_method.carried_estimates(source).get("rounding", 0.0)
    rounding = counted.rounding if offset else earlier
    carry = partial(fit_method.carry, target, smoothing=shares, family=family)
    carry(held=held, rounding=rounding)
    size = getattr(getattr(target, "_fit_stats", None), "likelihood_size", None)
    if moved and held is not None and _unclear(rounding, counted_parameters(target), size):
        read = edf_from_rows(source)
        if read is not None:
            sharp, _, own = read
            # Preserve whole-number REML level-hold counts not in read.
            held += sum(
                sharp[name] - edf + float(np.rint(edf - sharp[name]))
                for name, edf in moved.items()
                if name in sharp
            )
            carry(held=held, rounding=own + earlier)


def _held_shares(source, target, shares: Mapping | None, offset) -> Mapping[str, float] | None:
    """Map ``source``'s carried smoothing ``shares`` to the smoothing-penalty names on ``target``."""

    def plain(name: str) -> str:  # Single penalty: ``x``, or ``x:wiggle`` with a policy.
        return name.removesuffix(":wiggle")

    if shares == {}:  # ``source`` estimated no smoothing, so avoid building penalties.
        return {}
    penalties, values = fitted_penalties(target), fitted_lambda2(target)
    if penalties is not None:
        values = {component.name: value for component, value in penalties}
    elif not isinstance(values, Mapping):  # Scalar smoothing on a fit whose design was released.
        values = dict.fromkeys(shares or [group.name for group in target._groups], values)
    searched = _estimated_here(target)
    named = {plain(k): k for k, value in values.items() if value > 0.0 and k not in searched}
    if shares is None:
        return None if named else {}
    held = {}
    for name, share in shares.items():
        # Match the longest group prefix so an interaction is not mapped to its first main effect.
        inside = [g for g in source._groups if f"{name}:".startswith(f"{g.name}:")]
        term = max(inside, key=lambda group: len(group.name), default=None)
        if term is None or term.feature_name in offset:  # Held in the offset, earlier or here.
            held[name] = share
        elif plain(name) in named:
            held[named[plain(name)]] = share
    return held
