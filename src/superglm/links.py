"""Link functions for GLMs.

Each link provides the mapping between the linear predictor (eta) and the
mean (mu), plus the derivative needed by the PIRLS working weights.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from superglm._utils import declared

if TYPE_CHECKING:
    from superglm.distributions import Distribution


@runtime_checkable
class Link(Protocol):
    """Protocol for GLM link functions.

    Required methods (must be present for isinstance check):
        link, inverse, deriv, deriv_inverse

    Optional methods (detected at runtime via hasattr):
        deriv2_inverse — d²μ/dη², used by REML W(ρ) correction.
        deriv3_inverse — d³μ/dη³, used by second-order W(ρ) correction
        (Wood 2011, Appendix D).
        If absent, the correction is skipped and REML falls back
        to the fixed-W Laplace approximation.
        deriv4_inverse — d⁴μ/dη⁴, used by the distributional families'
        analytic fourth derivatives (Wood, Pya and Säfken 2016, Appendix A);
        without it those derivatives are differenced. A subclass that
        overrides ``inverse`` or a lower derivative must override it too,
        or it is treated as absent (:func:`_own_deriv4_inverse`).

    Optional attribute:
        eta_domain — ``(low, high)``, the open interval of linear predictors
        the inverse has a mean on, for a link whose inverse has none outside
        it; ``None`` or absent for every real eta. ``predict`` gives a row
        outside it NaN, and the fit keeps its rows inside. It counts only
        where it is declared at least as far down the class hierarchy as
        ``inverse`` (:func:`declared_eta_domain`).

    Optional declarations, each with the default a link that omits it takes:
        clip_eta — ``eta -> eta``, the predictors held where the inverse needs
        protection (``stabilize_eta``; a band of plus or minus 20).
        multiplicative — the mean is ``exp(eta)``, so an effect on the predictor
        multiplies it (False).
        delta_inverse — ``(eta, eta_hat) -> theta``, for a link that keeps a
        parameter between two walls: what a posterior draw ``eta`` about the
        fitted ``eta_hat`` becomes (none: the draw goes through ``inverse``).
    Each is read from the link's class (``_utils.declared``), so an object that
    forwards attribute reads to a shipped link takes the defaults.

    A class that inherits from more than one shipped link takes each declared
    fact from the first base in its method resolution order that declares it:
    ``class L(LogLink, IdentityLink)`` clips its predictor as the log link does.
    """

    def link(self, mu: NDArray) -> NDArray:
        """mu -> eta (forward link)."""
        ...

    def inverse(self, eta: NDArray) -> NDArray:
        """eta -> mu (inverse link)."""
        ...

    def deriv(self, mu: NDArray) -> NDArray:
        """d_eta/d_mu — derivative of forward link w.r.t. mu."""
        ...

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        """d_mu/d_eta — derivative of inverse link w.r.t. eta."""
        ...


_LOWER_INVERSE_METHODS = ("inverse", "deriv_inverse", "deriv2_inverse", "deriv3_inverse")


def _own_deriv4_inverse(link: object) -> Callable[[NDArray], NDArray] | None:
    """``link.deriv4_inverse`` when it differentiates the link's own inverse, else ``None``.

    Every built-in link defines ``inverse`` and its four derivatives in one
    class. A subclass that overrides ``inverse`` or a lower derivative but
    inherits ``deriv4_inverse`` would hand its base class's formula to a
    different curve, so the method counts only when it is defined at least
    as far down the class hierarchy (or on the instance) as each of those.
    """
    method = getattr(link, "deriv4_inverse", None)
    if not callable(method):
        return None
    return method if _declared_with(link, "deriv4_inverse", _LOWER_INVERSE_METHODS) else None


def _declared_with(link: object, name: str, methods: tuple[str, ...]) -> bool:
    """Whether ``link``'s ``name`` is defined at least as far down its classes as each of ``methods``.

    A definition on the instance is the lowest. A subclass that overrides one of
    ``methods`` but inherits ``name`` would read its base class's ``name`` for a
    different curve.
    """
    instance = getattr(link, "__dict__", {})
    mro = type(link).__mro__

    def depth(attribute: str) -> int:
        if attribute in instance:
            return -1
        return next(
            (index for index, klass in enumerate(mro) if attribute in vars(klass)), len(mro)
        )

    supplied = depth(name)
    return not any(depth(method) < supplied for method in methods)


def declared_eta_domain(link: object) -> tuple[float, float] | None:
    """The open interval of linear predictors ``link`` declares a mean on, or ``None`` for all.

    The link's ``eta_domain``: ``(0, inf)`` for the inverse, inverse-squared
    and non-identity ``PowerLink``, and ``(-inf, 0)`` for
    ``NegativeBinomialLink``. It counts only where it is declared at least as
    far down the class hierarchy (or on the instance) as ``inverse``, so a
    subclass that overrides the inverse has the domain it declares itself, not
    its base class's.
    """
    domain = getattr(link, "eta_domain", None)
    if domain is None or not _declared_with(link, "eta_domain", ("inverse",)):
        return None
    low, high = domain
    return float(low), float(high)


def outside_eta_domain(link: object) -> Callable[[NDArray], NDArray] | None:
    """The rows whose linear predictor leaves the domain ``link`` declares, or ``None``.

    The inverse, inverse-squared and every non-identity power link
    (``mu = eta**(1/p)`` for ``p != 1``) map only ``0 < eta < inf`` to a
    positive mean, and ``NegativeBinomialLink`` maps only ``-inf < eta < 0``.
    ``stabilize_eta`` clips a predictor past those bounds, so a row that crosses
    gets a clamped mean whose deviance does not reflect the crossing: a line
    search reading that clipped deviance can accept the crossing and pin the row
    at the clip. R's ``glm.fit`` and ``glm2`` halve a step whose linear
    predictor or mean is invalid for the family (``valideta``, ``validmu``;
    Marschner 2011, R Journal 3(2), "inner loop 2"). Each open interval is
    convex, so halving from a state inside it finds a step inside it.
    """
    domain = declared_eta_domain(link)
    if domain is None:
        return None
    low, high = domain
    # An open interval: a NaN predictor is outside it, and so is an overflowed one.
    return lambda eta_unclipped: (
        ~((np.asarray(eta_unclipped) > low) & (np.asarray(eta_unclipped) < high))
    )


def interior_eta(link: object) -> float:
    """A linear predictor inside ``link``'s declared domain (``1.0`` for ``(0, inf)``).

    A reader evaluates a row with no mean here and then discards the value: at the
    row's own predictor, or at its clipped one, the inverse can overflow.
    """
    low, high = declared_eta_domain(link) or (-np.inf, np.inf)
    if np.isfinite(low) and np.isfinite(high):
        return low + 0.5 * (high - low)
    if np.isfinite(low):
        return low + max(1.0, abs(low))
    if np.isfinite(high):
        return high - max(1.0, abs(high))
    return 0.0


def eta_domain_text(link: object) -> str:
    """Where ``link``'s declared domain lies, as a message states it: ``"above zero"`` for ``(0, inf)``."""
    low, high = declared_eta_domain(link) or (-np.inf, np.inf)

    def bound(value: float) -> str:
        return "zero" if value == 0.0 else f"{value:g}"

    if np.isfinite(low) and np.isfinite(high):
        return f"between {bound(low)} and {bound(high)}"
    if np.isfinite(low):
        return f"above {bound(low)}"
    if np.isfinite(high):
        return f"below {bound(high)}"
    return "anywhere"


def between_walls(values: NDArray, lower: float, upper: float) -> NDArray[np.float64]:
    """``values`` clipped at ``lower`` and reflected at ``upper``, strictly inside both.

    Clipping at the upper wall of a generalized Pareto shape would leave many values a rounding
    below 1, where the mean, ``scale / (1 - shape)``, is past ``1e15`` times the scale.
    """
    span = upper - lower
    reflected = upper - np.abs(np.mod(values - lower, 2.0 * span) - span)
    return np.clip(
        np.where(values > upper, reflected, values),
        np.nextafter(lower, upper),
        np.nextafter(upper, lower),
    )


class LogLink:
    """Log link: eta = log(mu), mu = exp(eta)."""

    #: The mean is ``exp(eta)``, so an effect on the predictor multiplies it:
    #: relativities are factors.
    multiplicative = True

    def link(self, mu: NDArray) -> NDArray:
        return np.log(mu)

    def inverse(self, eta: NDArray) -> NDArray:
        return np.exp(eta)

    def deriv(self, mu: NDArray) -> NDArray:
        return 1.0 / mu

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        return np.exp(eta)

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        return np.exp(eta)

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = exp(η). Wood (2011) Appendix D."""
        return np.exp(eta)

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = exp(η)."""
        return np.exp(eta)

    def clip_eta(self, eta: NDArray) -> NDArray:
        # Wide enough for IRLS to reach the MLE of a near-separated category:
        # exp(-80) ≈ 2e-35 is above the float64 subnormal range and well beyond
        # the -37 / -43 regime seen in real actuarial data.
        return np.clip(eta, _LOG_LINK_ETA_MIN, _LOG_LINK_ETA_MAX)


class IdentityLink:
    """Identity link: eta = mu, mu = eta."""

    def link(self, mu: NDArray) -> NDArray:
        return mu.copy()

    def inverse(self, eta: NDArray) -> NDArray:
        return eta.copy()

    def deriv(self, mu: NDArray) -> NDArray:
        return np.ones_like(mu)

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        return np.ones_like(eta)

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        return np.zeros_like(eta)

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = 0. Wood (2011) Appendix D."""
        return np.zeros_like(eta)

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = 0."""
        return np.zeros_like(eta)

    def clip_eta(self, eta: NDArray) -> NDArray:
        return eta


class LogitLink:
    """Logit link: eta = log(mu / (1-mu)), mu = expit(eta)."""

    def link(self, mu: NDArray) -> NDArray:
        mu_safe = np.clip(mu, 1e-15, 1 - 1e-15)
        return np.log(mu_safe / (1 - mu_safe))

    def inverse(self, eta: NDArray) -> NDArray:
        import scipy.linalg
        from scipy.special import expit

        return expit(eta)

    def deriv(self, mu: NDArray) -> NDArray:
        mu_safe = np.clip(mu, 1e-15, 1 - 1e-15)
        return 1.0 / (mu_safe * (1 - mu_safe))

    @staticmethod
    def _probability_and_complement(eta: NDArray) -> tuple[NDArray, NDArray]:
        import scipy.linalg
        from scipy.special import expit

        p = expit(eta)
        # Compute the small tail directly, negating in expit's working dtype.
        q = expit(np.negative(eta, dtype=p.dtype))
        return p, q

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        p, q = self._probability_and_complement(eta)
        return p * q

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        p, q = self._probability_and_complement(eta)
        return p * q * (q - p)

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = p q (1 - 6 p q). Wood (2011) Appendix D."""
        p, q = self._probability_and_complement(eta)
        product = p * q
        return product * (1 - 6 * product)

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = p q (q - p)(1 - 12 p q)."""
        p, q = self._probability_and_complement(eta)
        product = p * q
        return product * (q - p) * (1 - 12 * product)

    def clip_eta(self, eta: NDArray) -> NDArray:
        # Keeps inverse-link derivatives away from numerical zero in IRLS.
        return np.clip(eta, -20.0, 20.0)


class ProbitLink:
    """Probit link: eta = Phi^{-1}(mu), mu = Phi(eta).

    Uses the standard normal CDF.  Canonical link for binomial in some
    traditions (latent-variable / threshold model interpretation).
    """

    def link(self, mu: NDArray) -> NDArray:
        import scipy.spatial
        from scipy.stats import norm

        mu_safe = np.clip(mu, 1e-15, 1 - 1e-15)
        return norm.ppf(mu_safe)

    def inverse(self, eta: NDArray) -> NDArray:
        import scipy.linalg
        from scipy.special import ndtr

        # ``scipy.stats.norm.cdf`` is ``ndtr`` behind argument checks that
        # change no value; calling it directly is the same float64 result.
        return ndtr(_as_float64(eta))

    def deriv(self, mu: NDArray) -> NDArray:
        import scipy.spatial
        from scipy.stats import norm

        mu_safe = np.clip(mu, 1e-15, 1 - 1e-15)
        return 1.0 / _normal_pdf(norm.ppf(mu_safe))

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        return _normal_pdf(_as_float64(eta))

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        eta = _as_float64(eta)
        return -eta * _normal_pdf(eta)

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = (η² - 1)·φ(η). Wood (2011) Appendix D."""
        eta = _as_float64(eta)
        return (eta**2 - 1) * _normal_pdf(eta)

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = (3η - η³)·φ(η)."""
        eta = _as_float64(eta)
        return (3 * eta - eta**3) * _normal_pdf(eta)

    def clip_eta(self, eta: NDArray) -> NDArray:
        # Keeps inverse-link derivatives away from numerical zero in IRLS.
        return np.clip(eta, -20.0, 20.0)


#: ``sqrt(2 pi)`` as ``scipy.stats`` forms it, so the density below is the same float64.
_NORMAL_PDF_C = np.sqrt(2 * np.pi)


def _as_float64(values):
    """The probit kernels' argument as binary64.

    Always float64, never an extended type (``AGENTS.md``, numerical policy):
    ``scipy.stats.norm`` (master) promoted with ``promote_types``, which keeps
    ``longdouble``. The solver passes float64, where the two agree.
    """
    return np.asarray(values, dtype=np.float64)


def _normal_pdf(x):
    """The standard normal density, the same float64 operations as ``scipy.stats.norm.pdf``.

    ``norm.pdf`` evaluates ``exp(-x**2/2) / sqrt(2 pi)`` (``scipy.stats``'s
    ``_norm_pdf``, BSD-3) after argument checks that change no value: the
    standardisation ``(x - 0) / 1`` is exact and the infinite tails give 0
    either way. A 0-d result is returned as a scalar, as ``norm.pdf`` does.
    """
    result = np.exp(-(x**2) / 2.0) / _NORMAL_PDF_C
    return result[()] if np.ndim(result) == 0 else result


class CloglogLink:
    """Complementary log-log link: eta = log(-log(1 - mu)).

    The canonical link for the extreme-value / Gompertz model.
    Asymmetric alternative to logit for binary responses.
    """

    def link(self, mu: NDArray) -> NDArray:
        mu_safe = np.clip(np.asarray(mu, dtype=np.float64), 1e-15, 1 - 1e-15)
        return np.log(-np.log1p(-mu_safe))

    def inverse(self, eta: NDArray) -> NDArray:
        with np.errstate(over="ignore"):
            return -np.expm1(-np.exp(np.asarray(eta, dtype=np.float64)))

    def deriv(self, mu: NDArray) -> NDArray:
        mu_safe = np.clip(np.asarray(mu, dtype=np.float64), 1e-15, 1 - 1e-15)
        return 1.0 / ((1.0 - mu_safe) * (-np.log1p(-mu_safe)))

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        # d/deta [1 - exp(-exp(eta))] = exp(eta) * exp(-exp(eta))
        ee = np.exp(eta)
        return ee * np.exp(-ee)

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        # d²/deta² = exp(eta - exp(eta)) * (1 - exp(eta))
        ee = np.exp(eta)
        return ee * np.exp(-ee) * (1 - ee)

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = exp(η-eη)·((1-eη)² - eη). Wood (2011) Appendix D."""
        ee = np.exp(eta)
        return ee * np.exp(-ee) * ((1 - ee) ** 2 - ee)

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = exp(η-eη)·(1 - 7eη + 6e²η - e³η)."""
        ee = np.exp(eta)
        return ee * np.exp(-ee) * (1 - 7 * ee + 6 * ee**2 - ee**3)

    def clip_eta(self, eta: NDArray) -> NDArray:
        # The positive tail saturates much earlier than logit (dμ/dη = exp(η-e^η) is
        # 0.0 at η = 20), so the band needs its own cap, set by ``clip_mu`` rather than
        # CloglogLink.link()'s 1e-15 endpoint: the eta returned must invert to a mean the
        # family will keep.  A cap at or past clip_mu's boundary lets clip_mu rewrite mu
        # behind this method's back; a cap tighter than the family's floor pins fits
        # whose MLE tail mass lies between the cap and clip_mu.
        return np.clip(np.asarray(eta, dtype=np.float64), -20.0, _CLOGLOG_LINK_ETA_MAX)


class CauchitLink:
    """Cauchit link: eta = tan(pi*(mu - 0.5)), mu = 0.5 + arctan(eta)/pi.

    The quantile function of the standard Cauchy distribution.
    Heavy-tailed alternative to logit for binary responses.
    """

    def link(self, mu: NDArray) -> NDArray:
        mu_safe = np.clip(np.asarray(mu, dtype=np.float64), 1e-15, 1 - 1e-15)
        result = np.empty_like(mu_safe)
        lower = mu_safe < 0.25
        upper = mu_safe > 0.75
        central = ~(lower | upper)
        result[lower] = -1.0 / np.tan(np.pi * mu_safe[lower])
        upper_tail = np.maximum(1.0 - mu_safe[upper], 1e-15)
        result[upper] = 1.0 / np.tan(np.pi * upper_tail)
        result[central] = np.tan(np.pi * (mu_safe[central] - 0.5))
        return result

    def inverse(self, eta: NDArray) -> NDArray:
        eta_values = np.asarray(eta, dtype=np.float64)
        result = np.empty_like(eta_values)
        lower = eta_values < -1.0
        upper = eta_values > 1.0
        central = ~(lower | upper)
        result[lower] = np.arctan(-1.0 / eta_values[lower]) / np.pi
        result[upper] = 1.0 - np.arctan(1.0 / eta_values[upper]) / np.pi
        result[central] = 0.5 + np.arctan(eta_values[central]) / np.pi
        return result

    def deriv(self, mu: NDArray) -> NDArray:
        eta = self.link(mu)
        return np.pi * (1.0 + eta**2)

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        eta_values = np.asarray(eta, dtype=np.float64)
        result = np.empty_like(eta_values)
        large = np.abs(eta_values) > 1.0
        reciprocal = 1.0 / eta_values[large]
        result[large] = reciprocal**2 / (np.pi * (1.0 + reciprocal**2))
        result[~large] = 1.0 / (np.pi * (1.0 + eta_values[~large] ** 2))
        return result

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        eta_values = np.asarray(eta, dtype=np.float64)
        result = np.empty_like(eta_values)
        large = np.abs(eta_values) > 1.0
        reciprocal = 1.0 / eta_values[large]
        result[large] = -2.0 * reciprocal**3 / (np.pi * (1.0 + reciprocal**2) ** 2)
        result[~large] = -2.0 * eta_values[~large] / (np.pi * (1.0 + eta_values[~large] ** 2) ** 2)
        return result

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = 2(3η² - 1) / (π(1+η²)³). Wood (2011) Appendix D."""
        eta_values = np.asarray(eta, dtype=np.float64)
        result = np.empty_like(eta_values)
        large = np.abs(eta_values) > 1.0
        reciprocal = 1.0 / eta_values[large]
        result[large] = (
            2.0 * reciprocal**4 * (3.0 - reciprocal**2) / (np.pi * (1.0 + reciprocal**2) ** 3)
        )
        result[~large] = (
            2.0
            * (3.0 * eta_values[~large] ** 2 - 1.0)
            / (np.pi * (1.0 + eta_values[~large] ** 2) ** 3)
        )
        return result

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = 24η(1 - η²) / (π(1+η²)⁴), in ``1/η`` beyond ``|η| = 1``."""
        eta_values = np.asarray(eta, dtype=np.float64)
        result = np.empty_like(eta_values)
        large = np.abs(eta_values) > 1.0
        reciprocal = 1.0 / eta_values[large]
        result[large] = (
            24.0 * reciprocal**5 * (reciprocal**2 - 1.0) / (np.pi * (1.0 + reciprocal**2) ** 4)
        )
        small = eta_values[~large]
        result[~large] = 24.0 * small * (1.0 - small**2) / (np.pi * (1.0 + small**2) ** 4)
        return result

    def clip_eta(self, eta: NDArray) -> NDArray:
        # Unlike the exponential-tail links, cauchit's inverse approaches the
        # endpoints polynomially.  Its useful eta range is therefore set by the
        # same probability resolution used by link(), not logit's band.
        return np.clip(
            np.asarray(eta, dtype=np.float64), -_CAUCHIT_LINK_ETA_MAX, _CAUCHIT_LINK_ETA_MAX
        )


class InverseLink:
    """Inverse (reciprocal) link: eta = 1/mu, mu = 1/eta.

    Canonical link for the Gamma distribution.
    """

    #: A mean only at ``eta > 0``, the branch the fit uses.
    eta_domain = (0.0, np.inf)

    def link(self, mu: NDArray) -> NDArray:
        return 1.0 / mu

    def inverse(self, eta: NDArray) -> NDArray:
        return 1.0 / eta

    def deriv(self, mu: NDArray) -> NDArray:
        return -1.0 / mu**2

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        return -1.0 / eta**2

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        return 2.0 / eta**3

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = -6/η⁴. Wood (2011) Appendix D."""
        return -6.0 / eta**4

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = 24/η⁵."""
        return 24.0 / eta**5

    def clip_eta(self, eta: NDArray) -> NDArray:
        return np.clip(eta, 1e-12, 1e12)


class InverseSquaredLink:
    """Inverse-squared link: eta = 1/mu^2, mu = 1/sqrt(eta).

    Canonical link for the inverse Gaussian distribution.
    """

    #: A mean only at ``eta > 0``.
    eta_domain = (0.0, np.inf)

    def link(self, mu: NDArray) -> NDArray:
        return 1.0 / mu**2

    def inverse(self, eta: NDArray) -> NDArray:
        return 1.0 / np.sqrt(eta)

    def deriv(self, mu: NDArray) -> NDArray:
        return -2.0 / mu**3

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        return -0.5 * eta ** (-1.5)

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        return 0.75 * eta ** (-2.5)

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = -15/8 · η^{-7/2}. Wood (2011) Appendix D."""
        return -1.875 * eta ** (-3.5)

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = 105/16 · η^{-9/2}."""
        return 6.5625 * eta ** (-4.5)

    def clip_eta(self, eta: NDArray) -> NDArray:
        return np.clip(eta, 1e-12, 1e12)


class SqrtLink:
    """Square-root link: eta = sqrt(mu), mu = eta^2.

    Variance-stabilising link for Poisson data.
    """

    def link(self, mu: NDArray) -> NDArray:
        return np.sqrt(mu)

    def inverse(self, eta: NDArray) -> NDArray:
        return eta**2

    def deriv(self, mu: NDArray) -> NDArray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return 0.5 / np.abs(np.sqrt(np.asarray(mu)))

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        return 2.0 * eta

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        return 2.0 * np.ones_like(eta)

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = 0. Wood (2011) Appendix D."""
        return np.zeros_like(eta)

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = 0."""
        return np.zeros_like(eta)

    def clip_eta(self, eta: NDArray) -> NDArray:
        # The inverse μ = η² has two fitted branches even though the forward link
        # returns the principal square root.  Preserve both and bound only where
        # squaring would overflow, rather than inheriting a binary-link band.
        return np.clip(np.asarray(eta, dtype=np.float64), -_SQRT_LINK_ETA_MAX, _SQRT_LINK_ETA_MAX)


class PowerLink:
    """Power link: ``eta = mu^p``, ``mu = eta^(1/p)``.

    Generalises identity (``p=1``), square root (``p=0.5``), inverse (``p=-1``),
    and inverse-squared (``p=-2``). The log link is the ``p -> 0`` limit and is
    provided separately as :class:`LogLink`.

    Parameters
    ----------
    power : float, default 1.0
        Power exponent. Must be nonzero (use :class:`LogLink` for ``power=0``).
    """

    def __init__(self, power: float = 1.0):
        if power == 0:
            raise ValueError("PowerLink(power=0) is the log link — use LogLink instead.")
        self.power = power

    @property
    def eta_domain(self) -> tuple[float, float] | None:
        """``(0, inf)`` for every power other than 1, whose inverse has no mean at ``eta <= 0``."""
        return (0.0, np.inf) if self.power != 1.0 else None

    def link(self, mu: NDArray) -> NDArray:
        return np.power(mu, self.power)

    def inverse(self, eta: NDArray) -> NDArray:
        if self.power == 1.0:
            return np.asarray(eta).copy()
        return np.power(np.asarray(eta, dtype=np.float64), 1.0 / self.power)

    def deriv(self, mu: NDArray) -> NDArray:
        return self.power * np.power(mu, self.power - 1)

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        p = self.power
        if p == 1.0:
            return np.ones_like(eta)
        return (1.0 / p) * np.power(np.asarray(eta, dtype=np.float64), (1.0 / p) - 1)

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        p = self.power
        if p == 1.0:
            return np.zeros_like(eta)
        q = 1.0 / p
        return q * (q - 1) * np.power(np.asarray(eta, dtype=np.float64), q - 2)

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = q(q-1)(q-2)·η^{q-3}, q=1/p. Wood (2011) Appendix D."""
        p = self.power
        if p == 1.0:
            return np.zeros_like(eta)
        q = 1.0 / p
        return q * (q - 1) * (q - 2) * np.power(np.asarray(eta, dtype=np.float64), q - 3)

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = q(q-1)(q-2)(q-3)·η^{q-4}, q=1/p."""
        p = self.power
        if p == 1.0:
            return np.zeros_like(eta)
        q = 1.0 / p
        return q * (q - 1) * (q - 2) * (q - 3) * np.power(np.asarray(eta, dtype=np.float64), q - 4)

    def clip_eta(self, eta: NDArray) -> NDArray:
        if self.power == 1.0:
            return eta
        return np.clip(eta, 1e-12, 1e12)


class NegativeBinomialLink:
    """Negative binomial link: ``eta = log(mu / (mu + theta))``.

    Canonical link for NB2(theta), mapping ``mu > 0`` to ``eta in (-inf, 0)``.

    Parameters
    ----------
    theta : float, default 1.0
        Positive NB2 size parameter (inverse of overdispersion).
    """

    #: A mean only at ``eta < 0`` (``mu = theta * exp(eta) / (1 - exp(eta))``).
    eta_domain = (-np.inf, 0.0)

    def __init__(self, theta: float = 1.0):
        if theta <= 0:
            raise ValueError(f"theta must be > 0, got {theta}")
        self.theta = theta

    def link(self, mu: NDArray) -> NDArray:
        return np.log(mu / (mu + self.theta))

    @staticmethod
    def _exp_and_complement(eta: NDArray) -> tuple[NDArray, NDArray]:
        eta_values = np.asarray(eta, dtype=np.float64)
        return np.exp(eta_values), -np.expm1(eta_values)

    def inverse(self, eta: NDArray) -> NDArray:
        # mu = theta * exp(eta) / (1 - exp(eta))
        e, complement = self._exp_and_complement(eta)
        return self.theta * e / complement

    def deriv(self, mu: NDArray) -> NDArray:
        return self.theta / (mu * (mu + self.theta))

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        e, complement = self._exp_and_complement(eta)
        return self.theta * e / complement**2

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        e, complement = self._exp_and_complement(eta)
        return self.theta * e * (1 + e) / complement**3

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        """d³μ/dη³ = θe(1 + 4e + e²)/(1-e)⁴. Wood (2011) Appendix D."""
        e, complement = self._exp_and_complement(eta)
        return self.theta * e * (1 + 4 * e + e**2) / complement**4

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        """d⁴μ/dη⁴ = θe(1 + 11e + 11e² + e³)/(1-e)⁵."""
        e, complement = self._exp_and_complement(eta)
        return self.theta * e * (1 + 11 * e + 11 * e**2 + e**3) / complement**5

    def clip_eta(self, eta: NDArray) -> NDArray:
        return np.clip(eta, -30.0, -1e-10)


_LOG_LINK_ETA_MIN = -80.0
_LOG_LINK_ETA_MAX = 80.0
_SQRT_LINK_ETA_MAX = 0.5 * float(np.sqrt(np.finfo(np.float64).max))
_CAUCHIT_PROBABILITY_EPS = 1e-15
_CAUCHIT_LINK_ETA_MAX = float(abs(CauchitLink().link(np.array([_CAUCHIT_PROBABILITY_EPS]))[0]))
# ``clip_mu`` clamps binomial means to [_BINOMIAL_CLIP_MU_EPS, 1 - _BINOMIAL_CLIP_MU_EPS].
# Cloglog's cap must sit strictly inside that band (``CloglogLink.clip_eta``), so use
# twice the family's floor.
_BINOMIAL_CLIP_MU_EPS = 1e-7
_CLOGLOG_PROBABILITY_EPS = 2.0 * _BINOMIAL_CLIP_MU_EPS
_CLOGLOG_LINK_ETA_MAX = float(CloglogLink().link(np.array([1.0 - _CLOGLOG_PROBABILITY_EPS]))[0])


def compiled_link_eligible(link: Link) -> bool:
    """Whether ``link`` keeps its class's inverse and declares no ``eta_domain``."""
    return declared_eta_domain(link) is None and "inverse" not in getattr(link, "__dict__", {})


_STABILIZE_ARITHMETIC_ATTRS = frozenset(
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


def stabilize_eta(eta: NDArray, link: Link) -> NDArray:
    """Clip eta only where the inverse link needs protection: the link's own ``clip_eta``.

    A link that declares none keeps a conservative band. When a non-shipped link
    or instance-overridden link declares an ``eta_domain`` extending past an
    inherited ``clip_eta`` band, an in-domain predictor is kept unclipped rather
    than pushed outside its domain.
    """
    arr = np.asarray(eta, dtype=np.float64)
    clip = declared(link, "clip_eta")
    stable = np.asarray(np.clip(arr, -20.0, 20.0) if clip is None else clip(arr), dtype=np.float64)
    inst = getattr(link, "__dict__", None)
    custom_arithmetic = type(link) not in SHIPPED_LINKS or (
        bool(inst) and bool(_STABILIZE_ARITHMETIC_ATTRS.intersection(inst))
    )
    if custom_arithmetic:
        outside_declared = outside_eta_domain(link)
        if outside_declared is not None:
            pushed_out = ~outside_declared(arr) & outside_declared(stable)
            if np.any(pushed_out):
                stable = np.where(pushed_out, arr, stable)
    return stable


def is_multiplicative(link: object) -> bool:
    """Whether the link declares a mean of ``exp(eta)``, where an effect multiplies the mean."""
    return declared(link, "multiplicative", False)


_LINK_SHORTCUTS: dict[str, type] = {
    "log": LogLink,
    "identity": IdentityLink,
    "logit": LogitLink,
    "probit": ProbitLink,
    "cloglog": CloglogLink,
    "cauchit": CauchitLink,
    "inverse": InverseLink,
    "inverse_squared": InverseSquaredLink,
    "sqrt": SqrtLink,
}

#: The link classes this module ships: every one with a name, and the two with a
#: parameter. Arithmetic is decided by membership of the exact type, so a subclass
#: never inherits a closed form.
SHIPPED_LINKS = (*_LINK_SHORTCUTS.values(), PowerLink, NegativeBinomialLink)


def resolve_link(link: str | Link | None, family: Distribution) -> Link:
    """Resolve a link specification to a Link object.

    Parameters
    ----------
    link : str, Link, or None
        If a Link object, pass through. If a string, look up by name.
        If None, use the family's default link.
    family : Distribution
        The distribution, used to determine the default link.
    """
    if isinstance(link, Link):
        return link
    if link is None:
        link = family.default_link
    if isinstance(link, str):
        if link not in _LINK_SHORTCUTS:
            raise ValueError(
                f"Unknown link '{link}'. Use one of {list(_LINK_SHORTCUTS)} or pass a Link object."
            )
        return _LINK_SHORTCUTS[link]()
    raise TypeError(f"Expected str, Link, or None, got {type(link)}")


#: Probe used to recognise an inverse link of the form ``c + exp(eta)``.
_LOG_LINK_PROBE = np.linspace(-1.5, 1.5, 7)


def _is_shifted_log_link(link: Any) -> bool:
    """True when the inverse link is ``c + exp(eta)`` for some constant ``c``.

    That is the whole family for which adding an effect on the link scale
    multiplies the natural parameter (above its floor) by ``exp(effect)``, so
    it is the exact condition under which a ``multiplier`` view means anything.
    Probing ``inverse`` and ``deriv_inverse`` -- required methods of the
    ``Link`` protocol -- tests the property itself rather than a list of class
    names that a new family would have to remember to join.
    """
    own = getattr(link, "__dict__", {})
    instance_override = "inverse" in own or "deriv_inverse" in own
    if not instance_override:
        if type(link) is LogLink:
            return True
        if type(link) in SHIPPED_LINKS:
            return False
        from superglm.distributional.families.gaussian import LowerBoundedLogLink

        if type(link) is LowerBoundedLogLink:
            return True
    probe = _LOG_LINK_PROBE
    domain = declared_eta_domain(link)
    if domain is not None:
        lo, hi = domain
        # Keep probes inside the declared domain and strictly below float64 exp overflow.
        hi_safe = min(hi, 700.0)
        if not (lo < hi_safe):
            return False
        if not (np.all(probe > lo) and np.all(probe < hi_safe)):
            if math.isfinite(lo) and math.isfinite(hi_safe):
                span = hi_safe - lo
                probe = np.linspace(lo + 0.1 * span, hi_safe - 0.1 * span, 7)
            elif math.isfinite(lo):
                probe = lo + np.linspace(0.25, min(3.25, 0.9 * (hi_safe - lo)), 7)
            else:
                probe = hi_safe - np.linspace(3.25, 0.25, 7)
    try:
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            values = np.asarray(link.inverse(probe), dtype=np.float64)
            derivative = np.asarray(link.deriv_inverse(probe), dtype=np.float64)
            exp_probe = np.exp(probe)
    except (AttributeError, TypeError, ValueError, ArithmeticError):
        return False
    if values.shape != probe.shape or derivative.shape != probe.shape:
        return False
    if not (
        np.all(np.isfinite(values))
        and np.all(np.isfinite(derivative))
        and np.all(np.isfinite(exp_probe))
    ):
        return False
    if not bool(np.allclose(derivative, exp_probe, rtol=1.0e-10, atol=0.0)):
        return False
    return bool(np.allclose(values - values[0], exp_probe - exp_probe[0], rtol=1.0e-10, atol=0.0))
