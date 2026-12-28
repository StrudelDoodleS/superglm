"""Profile intervals as summaries and editor payloads report them."""

from __future__ import annotations

from typing import Any

_APPROXIMATE_SIZE = (
    "The interval for Theta is approximate because it takes the fitted means as known. "
    "Call ci() on the result of estimate_theta() to profile the REML criterion by refitting "
    "at each endpoint."
)


def reported_interval(interval: Any, *, caution: bool = False) -> tuple[tuple[float, float], str]:
    """``(lower, upper)`` and its status: "censored" when either side is where its
    search stopped, "caution" when the interval carries a caution
    (``result.warnings`` says which), "censored with caution" for both, else
    "available".

    A censored endpoint is not a likelihood-ratio crossing, so the interval
    may extend beyond it.
    """
    censored = interval.lower_censored or interval.upper_censored
    if censored:
        status = "censored with caution" if caution else "censored"
    else:
        status = "caution" if caution else "available"
    return (interval.lower, interval.upper), status


def profile_cautioned(result: Any, alpha: float) -> bool:
    """Whether the interval at ``alpha`` carries a caution: the estimate's own, or
    one its computation found."""
    cautions = getattr(result, "_ci_cautions", {}).get(float(alpha))
    return getattr(result, "_caution", None) is not None or bool(cautions)


def reported_size(result: Any, alpha: float) -> dict[str, Any]:
    """Return summary fields for an NB2 size estimate without triggering any refit.

    After a REML fit, uses the profiled interval already computed by ``result.ci()`` when present;
    otherwise returns the fixed-mean interval marked ``"approximate"`` with explanatory notes in
    ``nb_theta_notes``.
    """
    refits, notes = result._refits, []
    exact = refits and refits.intervals.get(float(alpha))
    interval = exact or result._interval(alpha)
    ci, status = reported_interval(interval, caution=not exact and profile_cautioned(result, alpha))
    if refits and not exact:
        status = "approximate" if status == "available" else f"{status}, approximate"
        notes = [_APPROXIMATE_SIZE] + [result._traded] * (result._traded is not None)
    return {
        "nb_theta": result.theta_hat,
        "nb_theta_ci": ci,
        "nb_theta_ci_status": status,
        "nb_theta_notes": notes,
    }


def cached_tweedie_profile_ci(
    result: Any, alpha: float = 0.05
) -> tuple[tuple[float, float] | None, str]:
    """The interval already computed at ``alpha``; reporting never evaluates the profile.

    Each point of the p profile is a model refit, so an interval nobody asked
    for is "not computed".
    """
    interval = result._ci_cache.get(float(alpha))
    if interval is None:
        return None, "not computed"
    return reported_interval(interval, caution=profile_cautioned(result, alpha))


def tweedie_profile_report_identity(result: Any, alpha: float) -> tuple[Any, ...]:
    """What a cached summary shows of the profile; an interval computed later refreshes it."""
    interval, status = cached_tweedie_profile_ci(result, alpha)
    return (id(result), result.p_hat, result.phi_hat, result.nll, status, interval)


__all__ = [
    "cached_tweedie_profile_ci",
    "profile_cautioned",
    "reported_interval",
    "reported_size",
    "tweedie_profile_report_identity",
]
