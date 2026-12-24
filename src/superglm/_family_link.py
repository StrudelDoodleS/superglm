"""What is true of a family and a link together.

A family declares what is true of it alone (``distributions``) and a link what
is true of it alone (``links``). ``pair_of`` resolves the two into one object
that answers every question about the pair, so generic code reads a fact and
never names a class. Each fit resolves it once.

Two kinds of fact:

- an *exact* fact is keyed by the exact shipped classes. A subclass may change
  a likelihood or an inverse link, so it never inherits a closed form, a
  curvature claim or a cache key, and a user-defined family or link takes the
  generic path;
- an *inherited* fact follows the members the classes declare and
  ``isinstance``, so a subclass keeps its parent's domain. A class with more
  than one shipped base takes each declared fact from the first base in its
  method resolution order that declares it.

The pair holds the family and the link and reads their parameters (Tweedie
``p``, the negative binomial's ``theta``, a power link's exponent) when asked,
so it is never stale and never stored on a model.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.distributions import (
    SHIPPED_FAMILIES,
    Binomial,
    Gamma,
    Gaussian,
    NegativeBinomial,
    Poisson,
    Tweedie,
    clip_mu,
    mean_domain,
)
from superglm.links import (
    _BINOMIAL_CLIP_MU_EPS,
    SHIPPED_LINKS,
    CauchitLink,
    CloglogLink,
    IdentityLink,
    InverseLink,
    InverseSquaredLink,
    LogitLink,
    LogLink,
    NegativeBinomialLink,
    PowerLink,
    ProbitLink,
    SqrtLink,
    declared_eta_domain,
    interior_eta,
    outside_eta_domain,
    stabilize_eta,
)

_CANONICAL = frozenset(
    {(Gaussian, IdentityLink), (Poisson, LogLink), (Binomial, LogitLink), (Gamma, InverseLink)}
)
# The Fisher weight over the sample weight, where it is one number for every row.
_CONSTANT_FISHER_WEIGHT = {
    (Gaussian, IdentityLink): 1.0,
    (Gamma, LogLink): 1.0,
    (Poisson, SqrtLink): 4.0,
}
_OBSERVED_NEWTON = frozenset({(Gamma, LogLink), (Tweedie, LogLink)})
_CONCAVE_OBSERVED_ROWS = _OBSERVED_NEWTON | {
    (NegativeBinomial, LogLink),
    (Binomial, ProbitLink),
    (Binomial, CloglogLink),
}
# ``M`` with ``|l'''| <= M |l''|`` on every row (``FamilyLinkPair.newton_self_concordance``)
_NEWTON_SELF_CONCORDANCE = {(NegativeBinomial, LogLink): 1.0, (Binomial, LogitLink): 1.0}
_PRESOLVE = frozenset(
    {
        (Poisson, LogLink),
        (Binomial, LogitLink),
        (Binomial, ProbitLink),
        (Binomial, CloglogLink),
        (Gamma, LogLink),
        (Tweedie, LogLink),
        (NegativeBinomial, LogLink),
    }
)
_CONVEX_DEVIANCE_LINKS: dict[type, tuple[type, ...]] = {
    Poisson: (LogLink, IdentityLink),
    Gamma: (InverseLink, LogLink),
    NegativeBinomial: (LogLink,),
    Tweedie: (LogLink,),
    Binomial: (LogitLink, ProbitLink, CloglogLink, LogLink),
}
# The pairs whose state and working rows ``_family_rows`` evaluates in compiled blocks.
_COMPILED_ROWS = frozenset(
    {
        (Poisson, LogLink),
        (Gamma, LogLink),
        (Tweedie, LogLink),
        (NegativeBinomial, LogLink),
        (Binomial, LogitLink),
    }
)
_TAIL_ROWS = frozenset({(Binomial, LogitLink), (Binomial, ProbitLink), (Binomial, CloglogLink)})
_LOG_VARIANCE_POWER = {Gaussian: 0.0, Poisson: 1.0, Gamma: 2.0}
_FIXED_CACHE_LINKS = (LogLink, IdentityLink, LogitLink)
# ``clip_mu`` caps a binomial mean at ``1 - _BINOMIAL_CLIP_MU_EPS``: under the
# log link that cap is reached at ``eta = log1p(-eps)``.
_BINOMIAL_LOG_CAP_ETA = math.log1p(-_BINOMIAL_CLIP_MU_EPS)


def _parameters_match(left: float, right: float) -> bool:
    scale = max(1.0, abs(left), abs(right))
    return abs(left - right) <= 32.0 * np.finfo(np.float64).eps * scale


def _eta_reaches_one(eta_unclipped: NDArray, weights: NDArray) -> bool:
    return bool(np.any((eta_unclipped >= 0.0) & (weights > 0.0)))


_LINK_ARITHMETIC_OVERRIDE_ATTRS = frozenset(
    {
        "link",
        "inverse",
        "deriv",
        "deriv_inverse",
        "deriv2_inverse",
        "deriv3_inverse",
        "deriv4_inverse",
        "clip_eta",
    }
)
_LINK_OVERRIDE_ATTRS = _LINK_ARITHMETIC_OVERRIDE_ATTRS | {"eta_domain"}


def _has_arithmetic_override(link: object) -> bool:
    """Whether ``link`` overrides link arithmetic or clipping on the instance itself."""
    inst = getattr(link, "__dict__", None)
    return bool(inst) and bool(_LINK_ARITHMETIC_OVERRIDE_ATTRS.intersection(inst))


def _has_instance_override(link: object) -> bool:
    """Whether ``link`` overrides link arithmetic, clipping, or domain on the instance itself."""
    inst = getattr(link, "__dict__", None)
    return bool(inst) and bool(_LINK_OVERRIDE_ATTRS.intersection(inst))


def _inverse_owner(link: object) -> type | None:
    """The class in ``link``'s MRO that defines ``inverse``, or ``None`` if set on the instance."""
    if "inverse" in getattr(link, "__dict__", {}):
        return None
    for klass in link.__class__.__mro__:
        if "inverse" in vars(klass):
            return klass
    return None


def _is_identity_link(link: object) -> bool:
    """Whether ``link`` is an identity link or ``PowerLink(1.0)``."""
    return isinstance(link, IdentityLink) or (isinstance(link, PowerLink) and link.power == 1.0)


def _open_interval_outside(low: float, high: float) -> Callable[[NDArray], NDArray]:
    """Rows outside the open interval ``(low, high)`` (including NaN and non-finite bounds)."""

    def outside(eta_unclipped: NDArray) -> NDArray:
        eta = np.asarray(eta_unclipped, dtype=np.float64)
        return ~((eta > low) & (eta < high))

    return outside


def _intersect_intervals(
    a: tuple[float, float] | None,
    b: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Intersection of two optional open intervals."""
    if a is None:
        return b
    if b is None:
        return a
    return (max(a[0], b[0]), min(a[1], b[1]))


def _predictor_clipped(link: Any, eta: NDArray) -> NDArray:
    """Rows where ``stabilize_eta`` moves the linear predictor or where ``eta`` is non-finite."""
    arr = np.asarray(eta, dtype=np.float64)
    stable = np.asarray(stabilize_eta(arr, link), dtype=np.float64)
    return ~np.isfinite(arr) | (stable != arr)


def _has_custom_clip_eta(link: Any) -> bool:
    """Whether ``link`` overrides ``clip_eta`` on the instance or a non-shipped class."""
    if "clip_eta" in getattr(link, "__dict__", {}):
        return True
    for cls in type(link).__mro__:
        if "clip_eta" in cls.__dict__:
            return cls not in SHIPPED_LINKS
    return False


def working_mean_band(family: Any, link: Any) -> tuple[float, float] | None:
    """Working ``(lower, upper)`` mean band held by ``clip_working_mu``, or ``None``."""
    if (
        isinstance(family, Binomial)
        and isinstance(link, LogLink)
        and _inverse_owner(link) not in SHIPPED_LINKS
    ):
        return (1e-15, 1.0 - _BINOMIAL_CLIP_MU_EPS)
    return mean_domain(family).clip


def clip_working_mu(raw_mu: NDArray, family: Any, link: Any) -> NDArray:
    """Clip ``raw_mu`` to the working band, using a continuous ``1e-15`` lower floor on overridden ``LogLink`` subclasses."""
    arr = np.asarray(raw_mu, dtype=np.float64)
    if (
        isinstance(family, Binomial)
        and isinstance(link, LogLink)
        and _inverse_owner(link) not in SHIPPED_LINKS
    ):
        low, high = working_mean_band(family, link) or (1e-15, 1.0 - _BINOMIAL_CLIP_MU_EPS)
        return np.clip(arr, low, high)
    return np.asarray(clip_mu(arr, family), dtype=np.float64)


def working_mean(family: Any, link: Any, eta: NDArray) -> NDArray:
    """Map stabilized ``eta`` to the working mean, preserving valid lower-tail means on overridden ``LogLink`` subclasses."""
    return clip_working_mu(link.inverse(eta), family, link)


@dataclass(frozen=True, slots=True)
class FamilyLinkPair:
    """A family and a link, and what is true of the two together."""

    distribution: Any
    link: Any

    @property
    def _exact(self) -> tuple[type, type]:
        link_type = object if _has_arithmetic_override(self.link) else type(self.link)
        return type(self.distribution), link_type

    # ── Exact facts ──────────────────────────────────────────────

    @property
    def family_is_shipped(self) -> bool:
        return type(self.distribution) in SHIPPED_FAMILIES

    @property
    def link_is_shipped(self) -> bool:
        return type(self.link) in SHIPPED_LINKS and not _has_arithmetic_override(self.link)

    @property
    def is_shipped(self) -> bool:
        return self.family_is_shipped and self.link_is_shipped

    @property
    def keys_fixed_caches(self) -> bool:
        """Whether the family and link may key a cache that outlives one weight vector."""
        return self.family_is_shipped and type(self.link) in _FIXED_CACHE_LINKS

    @property
    def fisher_equals_observed(self) -> bool:
        """Whether the residual term in Wood's Newton rows is identically zero: a canonical link.

        A power link is canonical at the family's own exponent, and the negative
        binomial's link only at the family's ``theta``.
        """
        family, link = self._exact
        if (family, link) in _CANONICAL:
            return True
        if (family, link) == (NegativeBinomial, NegativeBinomialLink):
            theta = self.distribution.theta
            return theta != "auto" and _parameters_match(float(theta), float(self.link.theta))
        if link is not PowerLink or family not in (Gaussian, Gamma, Tweedie):
            return False
        if family is Tweedie:
            return _parameters_match(float(self.link.power), 1.0 - float(self.distribution.p))
        return _parameters_match(float(self.link.power), 1.0 if family is Gaussian else -1.0)

    @property
    def constant_fisher_weight(self) -> float | None:
        """``(dmu/deta)**2 / V(mu)`` where it is one number for every row, else ``None``.

        A fit can reuse ``X'WX`` only then. Deliberately short, so that reuse
        never changes the fitted problem.
        """
        return _CONSTANT_FISHER_WEIGHT.get(self._exact)

    @property
    def linear_model(self) -> bool:
        """Whether the fit is linear least squares: one solve, with no weights to update."""
        return self._exact == (Gaussian, IdentityLink) and declared_eta_domain(self.link) is None

    @property
    def observed_newton(self) -> bool:
        """Whether the pair has its own observed-Newton kernels: Gamma/log and Tweedie/log.

        PIRLS's curvature reads ``observed_rows_concave``; this declaration adds
        the switch to Newton of a pair whose constant Fisher weights keep it on
        Fisher scoring (Gamma/log), and the editor reads these pairs' kernels.
        """
        return self._exact in _OBSERVED_NEWTON

    @property
    def observed_rows_concave(self) -> bool:
        """Whether the pair's observed working rows exist and are never negative.

        Declared for Gamma/log and Tweedie/log (``observed_newton``), NB2/log
        (``w theta mu (y + theta) / (mu + theta)^2`` for ``y >= 0``) and
        binomial probit and cloglog (normal and extreme-value CDFs and their
        complements are log-concave; Pratt 1981, JASA 76(373)), each with rows
        formed in ``eta`` that stay non-negative in floating point. Probit and
        cloglog use closed forms in ``eta``, since the generic row reads the
        clipped mean and goes negative past the clip. Binomial/log stays on
        Fisher rows (its maximum can sit on the mean-space boundary), as does
        Poisson/sqrt (not declared); Gaussian/log and binomial/cauchit rows go
        negative.
        """
        return self._exact in _CONCAVE_OBSERVED_ROWS

    @property
    def newton_self_concordance(self) -> float | None:
        """Return ``M`` with ``|l'''| <= M |l''|`` per row in ``eta``, or ``None`` if undamped.

        Such a row is generalised self-concordant of order 2 (Sun & Tran-Dinh
        2019, Math. Program. 178(1), Definition 1), so the damped fraction
        ``ln(1 + b) / b`` of the Newton step, with ``b`` its largest predictor
        move times ``M``, lowers the objective from any start and tends to the
        full step at the solution (their Theorem 2).

        Declared with ``M = 1`` where a full step is unsafe:

        - ``(NegativeBinomial, LogLink)``: ``l''' = l'' (theta - mu) / (theta + mu)``,
          so ``|l'''| <= |l''|``. Its observed information is
          ``(y + theta) / (mu + theta)`` times Fisher's, which vanishes as ``mu``
          passes ``y + theta``, so one full step can cross the predictor range.
        - ``(Binomial, LogitLink)``: ``l''' = l'' (1 - 2 mu)``, so
          ``|l'''| <= |l''|``. Its information ``mu (1 - mu)`` vanishes as ``mu``
          nears 0 or 1, so a group of rows whose outcomes mostly oppose the
          current prediction gets an enormous full Newton step; that step can
          throw the group to the far side while still lowering the deviance a
          little, so comparing deviances alone does not stop it.

        The other concave pairs' observed rows stay within a fixed factor of
        Fisher's (Tweedie/log ``2 - p``, probit 0.84, cloglog 1/2), and take
        full steps.
        """
        return _NEWTON_SELF_CONCORDANCE.get(self._exact)

    @property
    def presolve_eligible(self) -> bool:
        """Whether a cold exact REML fit may start from the cached-W performance iteration.

        On these pairs the cached-W working model carries the exact loop's
        curvature (Fisher on a canonical link, observed rows where
        ``observed_rows_concave`` declares them) and the pre-solve pays.
        """
        return self._exact in _PRESOLVE

    @property
    def leverage_route_always(self) -> bool:
        """Whether exact REML takes the one-pass leverage route for W(rho) at any work.

        Binomial/logit: its derivative Grams cost several leverage passes.
        """
        return self._exact == (Binomial, LogitLink)

    @property
    def deviance_convex_in_eta(self) -> bool:
        """Whether the unit deviance is convex in the predictor, whatever the response.

        A root of the intercept's score is then the profile's minimum. True on a
        canonical link, where the deviance is twice the convex cumulant less a
        linear term, and where the second derivative in the predictor is
        positive by hand: the Poisson's under the identity link (2y/eta**2), the
        gamma's and the Tweedie's (1 < p < 2) under the log link, the negative
        binomial's under the log link (2(y+t)t e**eta/(t+e**eta)**2), and the
        binomial's under the probit, cloglog and log links, whose probabilities
        and complements are log-concave.
        """
        family, link = self._exact
        return link in _CONVEX_DEVIANCE_LINKS.get(family, ())

    @property
    def tail_rows(self) -> bool:
        """Whether ``clip_rows.tail_rows`` has the pair's likelihood rows in ``eta``."""
        return self._exact in _TAIL_ROWS

    @property
    def starts_on_tail_rows(self) -> bool:
        """Whether a fit reads ``clip_rows.tail_rows`` on held rows from its first iteration.

        True for binomial/logit alone: its damped step is proved on the likelihood's deviance.
        """
        return self.tail_rows and self.newton_self_concordance is not None

    @property
    def compiled_rows(self) -> bool:
        """Whether ``_family_rows`` evaluates the pair's rows, by its classes' own arithmetic.

        Anything set on the family or the link itself beyond the family's one
        parameter may change that arithmetic, so such a pair is left to the
        generic path, as a subclass is.  So is a Tweedie power that is not a
        float64 scalar: the family rounds ``2 - p`` in the power's own type, the
        compiled loops in float64, and the two would report different deviances.
        """
        family, link = self.distribution, self.link
        return (
            (type(family), type(link)) in _COMPILED_ROWS
            and not vars(link)
            and vars(family).keys() <= {"p", "theta"}
            and getattr(family, "theta", None) != "auto"
            and type(getattr(family, "p", 1.5)) in (float, np.float64)
        )

    @property
    def log_link_variance_power(self) -> float | None:
        """``p`` where the link is the log and the variance is ``mu**p``, else ``None``."""
        family, link = self._exact
        if link is not LogLink:
            return None
        if family is Tweedie:
            return float(self.distribution.p)
        return _LOG_VARIANCE_POWER.get(family)

    @property
    def reaches_zero_mean(self) -> bool:
        """Whether a finite predictor gives a mean of exactly zero that the family accepts.

        Poisson with the square-root link: unlike the log, ``mu = eta**2``
        represents zero and arbitrarily small means directly, so the fit takes
        no positive floor and its objective has the response's own scale.
        """
        return self._exact == (Poisson, SqrtLink)

    # ── Inherited facts ──────────────────────────────────────────

    @property
    def mean_space_violation(self) -> Callable[[NDArray, NDArray], bool] | None:
        """The test that a linear predictor leaves the family's mean space, or ``None``.

        ``None`` when every ``eta`` the link accepts maps into the family's
        means. The log link's inverse ``exp(eta)`` covers ``(0, inf)``, which is
        wider than the binomial probability space ``(0, 1)``: a positive-weight
        row with ``eta >= 0`` has no binomial likelihood (``log(1 - mu)`` is
        undefined), so it is not a state at all. ``clip_mu`` would hide it
        behind a mean of ``1 - 1e-7``, whose deviance is finite and flat in
        ``eta`` and whose Fisher weight ``exp(2 eta) / V(mu)`` pins the row
        where it landed: replacing an out-of-range fitted value instead of the
        coefficients is Wacholder's (1986) device, which can return estimates
        whose fitted probabilities are invalid. The feasible set ``{beta : X
        beta + offset < 0}`` is convex and the log-likelihood concave, so a line
        search from a feasible state finds a feasible step by halving, as R's
        ``glm`` and ``glm2`` do (Donoghoe & Marschner 2018, J. Stat. Softw.
        86(9), sections 2 and 3.2).
        """
        if isinstance(self.distribution, Binomial) and _inverse_owner(self.link) is LogLink:
            return _eta_reaches_one
        return None

    @property
    def mean_space_boundary(self) -> Callable[[NDArray], NDArray] | None:
        """The rows whose mean ``clip_mu`` caps at a finite mean-space boundary, or ``None``.

        A binomial/log row with ``exp(eta) >= 1 - 1e-7`` has its mean replaced
        by the cap, so its deviance is flat in ``eta`` there: the fitted
        objective is no longer the binomial likelihood, and a state holding such
        a row is at the boundary of the parameter space ``{beta : X beta +
        offset < 0}``, where the maximum is not a stationary point (Donoghoe &
        Marschner 2018, J. Stat. Softw. 86(9), sections 2 and 4.1). Any other
        binomial link that reaches 0 or 1 at a finite linear predictor
        (identity, power, inverse, inverse-squared, square-root, negative
        binomial) has the same boundary wherever ``clip_mu`` replaces the mean
        at a finite-predictor end (Donoghoe & Marschner 2014, Comput. Stat.
        Data Anal. 80).
        """
        owner = _inverse_owner(self.link)
        link = self.link
        custom_clip = _has_custom_clip_eta(link)
        if not isinstance(self.distribution, Binomial):
            if (
                (owner is PowerLink and self.link.power != 1.0)
                or owner in (NegativeBinomialLink, InverseLink, InverseSquaredLink)
                or custom_clip
            ):
                return lambda eta: _predictor_clipped(link, eta)
            return None
        eps = _BINOMIAL_CLIP_MU_EPS
        cap = 1.0 - eps

        def _with_custom_clip(
            base_fn: Callable[[NDArray], NDArray],
        ) -> Callable[[NDArray], NDArray]:
            if not custom_clip:
                return base_fn
            return lambda eta: base_fn(eta) | _predictor_clipped(link, eta)

        if owner is LogLink:
            return _with_custom_clip(
                lambda eta: ~(np.asarray(eta, dtype=np.float64) < _BINOMIAL_LOG_CAP_ETA)
            )
        if owner is IdentityLink or (owner is PowerLink and self.link.power == 1.0):
            return _with_custom_clip(_open_interval_outside(eps, cap))
        if owner is InverseLink:
            return _with_custom_clip(_open_interval_outside(1.0 / cap, np.inf))
        if owner is InverseSquaredLink:
            return _with_custom_clip(_open_interval_outside(1.0 / (cap * cap), np.inf))
        if owner is PowerLink:
            p = float(self.link.power)
            if p < 0.0:
                return _with_custom_clip(_open_interval_outside(float(cap**p), np.inf))
            mean_bound = _open_interval_outside(float(eps**p), float(cap**p))
            return lambda eta: mean_bound(eta) | _predictor_clipped(link, eta)
        if owner is SqrtLink:
            low, high = math.sqrt(eps), math.sqrt(cap)
            return _with_custom_clip(
                lambda eta: (
                    ~(
                        (np.abs(np.asarray(eta, dtype=np.float64)) > low)
                        & (np.abs(np.asarray(eta, dtype=np.float64)) < high)
                    )
                )
            )
        if owner is NegativeBinomialLink:
            hi = -math.log1p(float(self.link.theta) / cap)
            mean_bound = _open_interval_outside(-np.inf, hi)
            if custom_clip:
                return lambda eta: mean_bound(eta) | _predictor_clipped(link, eta)

            def nb_boundary(eta: NDArray) -> NDArray:
                arr = np.asarray(eta, dtype=np.float64)
                stable = np.asarray(stabilize_eta(arr, link), dtype=np.float64)
                return mean_bound(arr) | (stable < arr)

            return nb_boundary
        if owner in SHIPPED_LINKS:
            if custom_clip:
                return lambda eta: _predictor_clipped(link, eta)
            return None
        if isinstance(self.link, SHIPPED_LINKS):
            declared = outside_eta_domain(link)
            stand_in = interior_eta(link)
            upper_only = isinstance(link, LogLink)

            def overridden_boundary(eta: NDArray) -> NDArray:
                arr = np.array(eta, dtype=np.float64, copy=True)
                clipped = (
                    _predictor_clipped(link, arr)
                    if custom_clip
                    else np.zeros(arr.shape, dtype=bool)
                )
                if declared is not None:
                    bad = declared(arr)
                    safe = np.where(bad, stand_in, arr)
                    with np.errstate(all="ignore"):
                        mean = np.asarray(link.inverse(safe), dtype=np.float64)
                    bound = ~(mean < cap) if upper_only else ~((mean > eps) & (mean < cap))
                    return bad | clipped | bound
                with np.errstate(all="ignore"):
                    mean = np.asarray(link.inverse(arr), dtype=np.float64)
                bound = ~(mean < cap) if upper_only else ~((mean > eps) & (mean < cap))
                return clipped | bound

            return overridden_boundary
        return None

    @property
    def clip_can_hold_against(self) -> bool:
        """Whether the working clip can hold a row of the pair against its outcome.

        True for a binomial fit whenever ``clip_mu`` can clip an infinite-``eta``
        end outside the log-link overlay: logit, probit, cloglog, cauchit, custom
        links with no finite mean-space boundary, and the one-sided links
        (inverse, inverse-squared, negative power, negative binomial) whose
        ``mean_space_boundary`` covers only the finite ``mu -> 1`` end while
        ``mu -> 0`` lies at infinite ``eta``. False for log (owned by the
        mean-space overlay) and for two-sided finite-boundary links (identity,
        positive power, square root).
        """
        if not isinstance(self.distribution, Binomial):
            return False
        owner = _inverse_owner(self.link)
        if owner in (LogLink, IdentityLink, SqrtLink):
            return False
        if owner is PowerLink and float(self.link.power) > 0.0:
            return False
        if owner in SHIPPED_LINKS:
            return True
        if isinstance(self.link, LogLink):
            return True
        return self.mean_space_boundary is None

    @property
    def _link_domain_interval(self) -> tuple[float, float] | None:
        """Single open ``eta`` interval of the link and family domain, or ``None``.

        Intersects any ``eta_domain`` declared on ``self.link`` (including subclasses
        inheriting a shipped ``inverse``) with the shipped inverse's family domain.
        Excludes ``Binomial/LogLink``'s ``eta < 0`` (carried by ``mean_space_violation``)
        and ``SqrtLink`` when its allowed predictors split across zero.
        """
        owner = _inverse_owner(self.link)
        declared = declared_eta_domain(self.link)
        domain = None if self.distribution is None else mean_domain(self.distribution)
        positive = domain is not None and domain.positive
        bounded_above = domain is not None and domain.bounded_above
        upper = np.inf if domain is None else domain.upper
        base: tuple[float, float] | None = None
        if owner is IdentityLink or (owner is PowerLink and self.link.power == 1.0):
            if positive or bounded_above:
                base = (0.0 if positive else -np.inf, upper)
        elif owner is InverseLink:
            base = ((1.0 / upper) if bounded_above else 0.0, np.inf)
        elif owner is InverseSquaredLink:
            base = ((1.0 / (upper * upper)) if bounded_above else 0.0, np.inf)
        elif owner is PowerLink:
            p = float(self.link.power)
            if not bounded_above:
                base = (0.0, np.inf)
            else:
                edge = 1.0 if upper == 1.0 else float(upper**p)
                base = (edge, np.inf) if p < 0.0 else (0.0, edge)
        elif owner is NegativeBinomialLink:
            theta = float(self.link.theta)
            high = -math.log1p(theta / upper) if bounded_above else 0.0
            base = (-np.inf, high)
        elif owner is LogLink:
            if self.mean_space_violation is None and bounded_above:
                base = (-np.inf, math.log(upper))
        elif owner in (LogitLink, ProbitLink, CloglogLink, CauchitLink):
            if bounded_above and upper < 1.0:
                base = (-np.inf, float(self.link.link(np.array([upper]))[0]))
        elif owner is SqrtLink:
            if (
                self.distribution is None
                or self.reaches_zero_mean
                or (not positive and not bounded_above)
            ):
                return declared
            if declared is not None and (declared[0] >= 0.0 or declared[1] <= 0.0):
                limit = (1.0 if upper == 1.0 else math.sqrt(upper)) if bounded_above else np.inf
                side = (0.0, limit) if declared[0] >= 0.0 else (-limit, 0.0)
                return _intersect_intervals(side, declared)
            return None
        else:
            return None
        return _intersect_intervals(base, declared)

    @property
    def bounded_eta_range(self) -> tuple[float, float] | None:
        """The finite open ``eta`` interval ``(low, high)`` when the domain is bounded on both ends."""
        interval = self._link_domain_interval
        if interval is None:
            declared = declared_eta_domain(self.link)
            if self.distribution is not None and _is_identity_link(self.link):
                domain = mean_domain(self.distribution)
                if domain.positive and domain.bounded_above:
                    low, high = np.sort(self.link.link(np.array([0.0, domain.upper])))
                    interval = _intersect_intervals((float(low), float(high)), declared)
                else:
                    interval = declared
            elif _inverse_owner(self.link) not in SHIPPED_LINKS:
                interval = declared
        if self.mean_space_violation is not None:
            interval = _intersect_intervals(interval, (-np.inf, 0.0))
        if (
            interval is not None
            and math.isfinite(interval[0])
            and math.isfinite(interval[1])
            and interval[0] < interval[1]
        ):
            return interval
        return None

    @property
    def link_domain_rows(self) -> Callable[[NDArray], NDArray] | None:
        """The rows whose linear predictor leaves the link inverse's or family's domain, or ``None``.

        Combines the domain the link declares (``links.outside_eta_domain``) with
        the family's ``mean_domain`` wherever the link's inverse can leave it
        (except ``Binomial/LogLink``, carried by ``mean_space_violation``).
        Covers ``IdentityLink`` and ``PowerLink(1.0)`` on positive or bounded
        families, ``InverseLink``, ``InverseSquaredLink``, ``PowerLink``,
        ``SqrtLink`` and ``NegativeBinomialLink`` on ``Binomial`` (and other
        bounded families), and ``SqrtLink`` on positive families that do not
        accept a zero mean. A subclass that inherits a shipped ``inverse`` and
        declares its own ``eta_domain`` keeps both rules; one that overrides
        ``inverse`` keeps the domain of its own inverse, evaluated on a copy of
        ``eta``.
        """
        interval = self._link_domain_interval
        if interval is not None:
            return _open_interval_outside(*interval)
        owner = _inverse_owner(self.link)
        declared = outside_eta_domain(self.link)
        if owner is SqrtLink:
            if self.distribution is None or self.reaches_zero_mean:
                return declared
            domain = mean_domain(self.distribution)
            if not domain.positive and not domain.bounded_above:
                return declared
            if domain.bounded_above:
                limit = 1.0 if domain.upper == 1.0 else math.sqrt(domain.upper)
                if domain.positive:

                    def sqrt_pred(eta_unclipped: NDArray) -> NDArray:
                        eta = np.asarray(eta_unclipped, dtype=np.float64)
                        return ~((eta != 0.0) & (np.abs(eta) < limit))
                else:

                    def sqrt_pred(eta_unclipped: NDArray) -> NDArray:
                        eta = np.asarray(eta_unclipped, dtype=np.float64)
                        return ~(np.abs(eta) < limit)
            else:

                def sqrt_pred(eta_unclipped: NDArray) -> NDArray:
                    eta = np.asarray(eta_unclipped, dtype=np.float64)
                    return ~(np.isfinite(eta) & (eta != 0.0))

            if declared is None:
                return sqrt_pred
            return lambda eta_unclipped: sqrt_pred(eta_unclipped) | declared(eta_unclipped)
        if owner in SHIPPED_LINKS:
            return declared
        if self.distribution is not None:
            domain = mean_domain(self.distribution)
            if isinstance(self.link, SHIPPED_LINKS) and (domain.positive or domain.bounded_above):
                link = self.link
                lower = 0.0 if domain.positive else -np.inf
                upper = domain.upper
                stand_in = interior_eta(link)

                def mean_outside(eta_unclipped: NDArray) -> NDArray:
                    eta = np.array(eta_unclipped, dtype=np.float64, copy=True)
                    if declared is not None:
                        bad = declared(eta)
                        safe = np.where(bad, stand_in, eta)
                        with np.errstate(all="ignore"):
                            mean = np.asarray(link.inverse(safe), dtype=np.float64)
                        return bad | ~((mean > lower) & (mean < upper))
                    with np.errstate(all="ignore"):
                        mean = np.asarray(link.inverse(eta), dtype=np.float64)
                    return ~((mean > lower) & (mean < upper))

                return mean_outside
        return declared

    @property
    def link_domain_violation(self) -> Callable[[NDArray, NDArray], bool] | None:
        """The test that a positive-weight row is one of ``link_domain_rows``, or ``None``."""
        rows = self.link_domain_rows
        if rows is None:
            return None
        return lambda eta_unclipped, weights: bool(np.any(rows(eta_unclipped) & (weights > 0.0)))

    @property
    def predictor_violation(self) -> Callable[[NDArray, NDArray], bool] | None:
        """The test that a linear predictor leaves the family's mean space or the link's own domain.

        ``None`` when the pair declares neither (``mean_space_violation``,
        ``link_domain_violation``). A positive-weight row outside either has no
        likelihood, so the predictor is no state of the model and has no
        objective: ``clip_mu`` would score it on clipped means.
        """
        tests = tuple(
            test
            for test in (self.mean_space_violation, self.link_domain_violation)
            if test is not None
        )
        if not tests:
            return None
        return lambda eta_unclipped, weights: any(test(eta_unclipped, weights) for test in tests)

    @property
    def boundary_violation(self) -> Callable[[NDArray, NDArray], bool] | None:
        """The test that a weighted row leaves the domain or sits in ``mean_space_boundary``, or ``None``.

        Stricter than ``predictor_violation`` where ``clip_mu`` caps a binomial
        mean at a finite-predictor boundary (``mean_space_boundary``): a trial
        there would be scored on the clipped mean, whose deviance is flat in
        ``eta``, so REML cached trials and offset recalibration refuse it.
        """
        tests: list[Callable[[NDArray, NDArray], bool]] = []
        if self.predictor_violation is not None:
            tests.append(self.predictor_violation)
        boundary = self.mean_space_boundary
        if boundary is not None:
            tests.append(
                lambda eta_unclipped, weights: bool(
                    np.any(boundary(eta_unclipped) & (weights > 0.0))
                )
            )
        if not tests:
            return None
        if len(tests) == 1:
            return tests[0]
        return lambda eta_unclipped, weights: any(test(eta_unclipped, weights) for test in tests)


def pair_of(distribution: Any, link: Any) -> FamilyLinkPair:
    """The pair of ``distribution`` and ``link``. Never raises, whatever the two are."""
    return FamilyLinkPair(distribution, link)
