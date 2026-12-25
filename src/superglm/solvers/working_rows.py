"""Working-response geometry for direct coefficient fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm._family_rows import fisher_rows, observed_rows
from superglm.distributions import (
    _VARIANCE_FLOOR,
    Binomial,
    Distribution,
    Gamma,
    Gaussian,
    NegativeBinomial,
    Poisson,
    Tweedie,
    _weighted_residual_square,
    clip_mu,
    initial_mean,
    mean_domain,
)
from superglm.links import (
    CloglogLink,
    IdentityLink,
    Link,
    LogitLink,
    LogLink,
    ProbitLink,
    SqrtLink,
)
from superglm.solvers.irls_state import bounded_identity_range


@dataclass(frozen=True)
class CoefficientWorkingRows:
    """One coherent quadratic model for a direct coefficient update.

    ``rejection_reason`` is set when the declared rows cannot form a step at
    these coefficients (a non-finite observed row or total): the caller
    rejects the step, never substitutes another curvature.
    """

    weights: NDArray
    response: NDArray
    curvature_source: Literal["fisher", "observed"]
    rejection_reason: str | None = None


def coefficient_initial_intercept(
    *,
    distribution: Distribution,
    link: Link,
    y: NDArray,
    sample_weight: NDArray,
) -> float:
    """Return a link-appropriate intercept before offsets are applied."""
    if pair_of(distribution, link).reaches_zero_mean:
        # Unlike log, sqrt represents zero and arbitrarily small non-negative
        # means directly.  Do not inherit the positive-family initialization
        # floor needed by singular-at-zero links.
        mean = float(np.average(y, weights=sample_weight))
        return float(np.sqrt(max(mean, 0.0)))
    mean = initial_mean(y, sample_weight, distribution)
    return float(link.link(np.atleast_1d(mean))[0])


def null_fit_eta(
    *,
    distribution: Distribution,
    link: Link,
    y: NDArray,
    sample_weight: NDArray,
    offset: NDArray,
    weight_semantics: str,
) -> NDArray | None:
    """The linear predictor of the intercept-only maximum-likelihood fit given the offset.

    The offset is read as ``o~ = o - max o`` over positive-weight rows, so a
    constant shift (absorbed by the intercept) changes nothing.  Closed forms:
    a constant ``o~`` gives the family's initial intercept of the weighted
    mean (the link of the mean for a binomial); a log link with variance
    ``mu**p`` gives ``e^intercept = sum w y e^((1-p) o~) / sum w e^((2-p)
    o~)``.  Any other case is fitted by line-searched direct IRLS on an empty
    design (McCullagh & Nelder 1989, sec. 2.5; Marschner 2011, R Journal
    3(2)), as R's ``glm`` fits its null model.

    None where no valid mode is found: the fit does not converge, the
    intercept is infinite (a binomial mean of 0 or 1), or a positive-weight
    row is held at a clip past which the Fisher weight grows
    (``_clip_raises_information``), where the curvature read is the clip's,
    not the model's.
    """
    weights = np.asarray(sample_weight, dtype=np.float64)
    offset = np.asarray(offset, dtype=np.float64)
    carried = weights > 0.0
    shifted = offset - (float(np.max(offset[carried])) if np.any(carried) else 0.0)
    y = np.asarray(y, dtype=np.float64)
    power = pair_of(distribution, link).log_link_variance_power
    varies = bool(np.any(shifted[carried]))
    rows = None if varies else (y, weights)
    if varies and power is not None:
        rescaled_y, rescaled_weights = y.copy(), weights.copy()
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            rescaled_y[carried] = y[carried] * np.exp(-shifted[carried])
            rescaled_weights[carried] = weights[carried] * np.exp((2.0 - power) * shifted[carried])
        if np.all(np.isfinite(rescaled_y[carried])) and np.all(
            np.isfinite(rescaled_weights[carried])
        ):
            rows = (rescaled_y, rescaled_weights)
    domain = mean_domain(distribution)
    bounded = domain.bounded_above
    if bounded:
        # ``initial_mean`` returns the weighted mean unclamped for an
        # unbounded mean space.  A mean at either end has no finite intercept
        # under any offset, whatever a binary link's own clamp at 1e-15 would
        # make of it.
        mean = initial_mean(y, weights, Gaussian())
        if not 0.0 < mean < domain.upper:
            return None
    if rows is not None and bounded:
        intercept = float(link.link(np.atleast_1d(mean))[0])
    elif rows is not None:
        intercept = coefficient_initial_intercept(
            distribution=distribution, link=link, y=rows[0], sample_weight=rows[1]
        )
    else:
        intercept = _fitted_null_intercept(
            distribution=distribution,
            link=link,
            y=y,
            sample_weight=weights,
            offset=shifted,
            weight_semantics=weight_semantics,
        )
        if intercept is None:
            return None
    if not np.isfinite(intercept):
        return None
    from superglm.solvers.irls_state import working_eta

    eta = intercept + shifted
    stabilized = working_eta(distribution, link, eta, weights)
    mean = link.inverse(stabilized)
    held = clip_mu(mean, distribution)
    clipped = carried & ((stabilized != eta) | (held != mean))
    if np.any(clipped) and _clip_raises_information(
        distribution, link, eta[clipped], held[clipped]
    ):
        return None
    return stabilized


def _clip_raises_information(
    distribution: Distribution, link: Link, eta: NDArray, held_mean: NDArray
) -> bool:
    """Whether the Fisher weight grows past the clip that holds any of these rows.

    The rows are held at the edge ``eta_e = link(held_mean)``; ``I(eta) =
    mu'**2 / V(mu)`` has slope ``(mu' / V) (2 mu'' - mu'**2 V' / V)``.  Where
    ``I`` falls or is flat toward the row's ``eta``, the edge is the band's
    least informative point, so reading the row there overstates it by at most
    the edge's weight.  Where ``I`` grows, the clip sets the weight without
    bound (``1 / eta**2`` for Gamma/inverse at ``eta = 1e-12``).  Each bracket
    term is a product of at most four factors, so a bracket within ``16 eps =
    32 u`` of their magnitudes is flat; a pair without ``deriv2_inverse`` or
    ``variance_derivative`` counts as rising.
    """
    if not (hasattr(link, "deriv2_inverse") and hasattr(distribution, "variance_derivative")):
        return True
    with np.errstate(all="ignore"):
        edge = np.asarray(link.link(held_mean), dtype=np.float64)
        first = np.asarray(link.deriv_inverse(edge), dtype=np.float64)
        second = 2.0 * np.asarray(link.deriv2_inverse(edge), dtype=np.float64)
        variance = np.maximum(distribution.variance(held_mean), _VARIANCE_FLOOR)
        curvature = first**2 * distribution.variance_derivative(held_mean) / variance
        bracket = second - curvature
        rounding = 16.0 * np.finfo(np.float64).eps * (np.abs(second) + np.abs(curvature))
    if not np.all(np.isfinite(edge) & np.isfinite(first) & np.isfinite(rounding)):
        return True
    slope = np.sign(first) * np.sign(bracket) * (np.abs(bracket) > rounding)
    return bool(np.any(slope * np.sign(eta - edge) > 0.0))


def _fitted_null_intercept(
    *,
    distribution: Distribution,
    link: Link,
    y: NDArray,
    sample_weight: NDArray,
    offset: NDArray,
    weight_semantics: str,
) -> float | None:
    """The intercept of the converged intercept-only direct IRLS fit given ``offset``, else None.

    None without fitting when no intercept puts every positive-weight row
    inside the link's domain: an identity link on a bounded mean range
    (``bounded_identity_range``) whose width the offset spans, a
    binomial/identity offset spanning 1 or more.  The line search keeps
    states inside only from a start inside, so that fit could only end
    outside, and its warning would describe this internal fit, not the
    caller's model.
    """
    from superglm.group_matrix import DesignMatrix
    from superglm.solvers.irls_direct import fit_irls_direct

    bounds = bounded_identity_range(distribution, link)
    carried = offset[sample_weight > 0.0]
    if bounds is not None and carried.size and np.ptp(carried) >= bounds[1] - bounds[0]:
        return None
    result, _ = fit_irls_direct(
        X=DesignMatrix([], n=len(y), p=0),
        y=y,
        weights=sample_weight,
        family=distribution,
        link=link,
        groups=[],
        lambda2=0.0,
        offset=offset,
        max_iter=100,
        tol=1e-10,
        direct_solve="gram",
        convergence="deviance",
        compute_rank_info=False,
        _return_working_system=True,
        _compute_fit_statistics=False,
        _compute_reml_geometry=False,
        separation="ignore",
        weight_semantics=weight_semantics,
    )
    if not result.converged:
        return None
    return float(result.intercept)


def binomial_log_lower_fisher(
    result: NDArray,
    eta: NDArray,
    mu: NDArray,
    sample_weight: NDArray,
    probability: NDArray,
    *,
    order: int = 0,
) -> NDArray:
    """Replace lower-clipped rows by the log-binomial Fisher weight or its derivative."""
    lower = probability < mu
    if np.any(lower):
        # W = w p/(1-p), as in mean_space_score_rows, at the same stabilized
        # predictor as the coefficient fit. Keep the upper-wall policy.
        complement = -np.expm1(eta[lower])
        weight = sample_weight[lower] * (probability[lower] / complement)
        if order:
            weight /= complement
        if order == 2:
            weight *= (1.0 + probability[lower]) / complement
        result[lower] = weight
    return result


def _binomial_logit_fisher(
    distribution: Binomial, link: LogitLink, mu: NDArray, eta: NDArray, sample_weight: NDArray
) -> tuple[NDArray, NDArray]:
    """Return the working slope and Fisher weight at the represented probabilities."""
    # For the canonical logit, the working slope is V(p) at the raw fitted
    # probability. It cancels one V(mu) exactly unless clip_mu moved the mean.
    # Using the analytic tail derivative here would mix two different rounded
    # probabilities in one row. Apply mass last to preserve subnormal weights.
    slope = distribution.variance(link.inverse(eta))
    variance = np.maximum(distribution.variance(mu), _VARIANCE_FLOOR)
    return slope, sample_weight * (slope * (slope / variance))


def fisher_working_weights(
    *,
    distribution: object,
    link: object,
    mu: NDArray,
    eta: NDArray,
    sample_weight: NDArray,
    dmu_deta: NDArray | None = None,
    variance: NDArray | None = None,
) -> NDArray:
    """Return expected curvature without premature weighted-product rounding.

    Built-in log pairs use the fitted mean, which is the inverse of stabilized
    eta. Their algebraic reductions keep unweighted curvature in range and
    avoid recomputing the inverse link. Exact types preserve custom variance
    and link overrides. Poisson/sqrt uses the exact 4w curvature, including at
    zero, with the unfloored working response in ``_fisher_rows``. Binomial/logit
    uses the canonical slope at the raw represented probability. Binomial/log
    uses its model probability below the lower clip. Other pairs retain the
    variance floor and use their inverse-link derivative even when the mean has
    been clipped.
    """
    family_type, link_type = type(distribution), type(link)
    if (family_type is Gaussian and link_type is IdentityLink) or (
        family_type is Gamma and link_type is LogLink
    ):
        return np.array(sample_weight, dtype=np.float64, copy=True)
    if family_type is Poisson and link_type is SqrtLink:
        return 4.0 * sample_weight
    if type(distribution) is Binomial and type(link) is LogitLink:
        return _binomial_logit_fisher(distribution, link, mu, eta, sample_weight)[1]
    if link_type is LogLink:
        if family_type is Poisson:
            return sample_weight * mu
        if family_type is Tweedie:
            return sample_weight * np.power(mu, 2.0 - distribution.p)
        if family_type is NegativeBinomial:
            # mu*theta/(mu+theta), with neither an overflowing mu/theta nor
            # an overflowing product. Both temporaries are owned here.
            curvature = np.minimum(mu, distribution.theta)
            ratio = np.maximum(mu, distribution.theta)
            np.divide(curvature, ratio, out=ratio)
            ratio += 1.0
            np.divide(curvature, ratio, out=curvature)
            curvature *= sample_weight
            return curvature
    if dmu_deta is None:
        dmu_deta = link.deriv_inverse(eta)
    if variance is None:
        variance = distribution.variance(mu)
    variance = np.maximum(variance, _VARIANCE_FLOOR)

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        squared = dmu_deta**2
        numerator = sample_weight * squared
        result = numerator / variance
    tiny = np.finfo(np.float64).tiny
    repair = (
        (~np.isfinite(squared) | (squared < tiny))
        | (~np.isfinite(numerator) | (np.abs(numerator) < tiny))
    ) & (
        (sample_weight != 0.0)
        & (dmu_deta != 0.0)
        & np.isfinite(sample_weight)
        & np.isfinite(dmu_deta)
        & np.isfinite(variance)
    )
    if np.any(repair):
        from superglm.distributional.kernels._common import _NumericalEvaluationError
        from superglm.distributional.kernels.gamma import _binary_product_divide

        for index in np.flatnonzero(repair):
            derivative = float(dmu_deta[index])
            try:
                result[index] = _binary_product_divide(
                    (float(sample_weight[index]), derivative, derivative),
                    (float(variance[index]),),
                )
            except _NumericalEvaluationError:
                result[index] = np.inf
    result[sample_weight == 0.0] = 0.0
    if family_type is Binomial and link_type is LogLink:
        return binomial_log_lower_fisher(result, eta, mu, sample_weight, dmu_deta)
    return result


def _fisher_rows(
    *,
    distribution: object,
    link: object,
    y: NDArray,
    mu: NDArray,
    eta: NDArray,
    sample_weight: NDArray,
) -> CoefficientWorkingRows:
    if type(distribution) is Poisson and type(link) is SqrtLink:
        # Analytically, μ=η² and V(μ)=μ cancel from the Fisher geometry:
        #
        #   W = w (2η)² / η² = 4w,
        #   z = η + (y-η²)/(2η) = (η + y/η)/2.
        #
        # Evaluate that identity directly so generic variance/mean floors do
        # not distort genuinely tiny nonzero means.  At the sole singular
        # point η=0, retain the exact 4w limit and enter the branch selected by
        # signed zero at its saturated predictor ±sqrt(y).
        weights = 4.0 * sample_weight
        response = np.empty_like(eta)
        nonzero = eta != 0.0
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            response[nonzero] = 0.5 * (eta[nonzero] + y[nonzero] / eta[nonzero])
        response[~nonzero] = np.copysign(
            np.sqrt(y[~nonzero]),
            eta[~nonzero],
        )
        with np.errstate(invalid="ignore", over="ignore"):
            weighted_response = weights * response
            weighted_response_sum = float(np.sum(weighted_response, dtype=np.float64))
        if (
            not np.all(np.isfinite(response[nonzero]))
            or not np.all(np.isfinite(weighted_response[nonzero]))
            or not np.isfinite(weighted_response_sum)
        ):
            # A nonzero subnormal η can make the exact Fisher response exceed
            # float64 even though its sign branch and optimum are well
            # defined.  In that arithmetic-only case use the branch-preserving
            # finite fixed-point response.  This is a trust response, not an
            # epsilon neighbourhood: every representable Fisher system above
            # remains unchanged.
            response = np.copysign(np.sqrt(y), eta)
        return CoefficientWorkingRows(
            weights=np.asarray(weights, dtype=np.float64),
            response=np.asarray(response, dtype=np.float64),
            curvature_source="fisher",
        )

    # For the exact Gaussian/identity pair the Fisher rows reduce algebraically
    # to the supplied weights and y. Preserve that identity bit-for-bit: the
    # generic ``eta + (y - eta)`` expression introduces iteration-dependent
    # roundoff and defeats constant-geometry factor-certificate reuse.
    if type(distribution) is Gaussian and type(link) is IdentityLink:
        return CoefficientWorkingRows(
            weights=np.array(sample_weight, dtype=np.float64, copy=True),
            response=np.array(y, dtype=np.float64, copy=True),
            curvature_source="fisher",
        )
    if type(distribution) is Gamma and type(link) is LogLink:
        # V(mu)=mu**2 and dmu/deta=mu cancel exactly. Multiplying the
        # supplied weight by mu**2 first can overflow or underflow before
        # that cancellation, even though W=w is representable.
        response = eta.copy()
        active = sample_weight > 0.0
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            response[active] += (y[active] - mu[active]) / mu[active]
        return CoefficientWorkingRows(
            weights=np.array(sample_weight, dtype=np.float64, copy=True),
            response=response,
            curvature_source="fisher",
        )
    if type(distribution) is Binomial and type(link) is LogitLink:
        dmu_deta, weights = _binomial_logit_fisher(distribution, link, mu, eta, sample_weight)
    else:
        reuse_mean = type(link) is LogLink and type(distribution) in (
            Poisson,
            NegativeBinomial,
            Tweedie,
        )
        dmu_deta = mu if reuse_mean else link.deriv_inverse(eta)
        weights = fisher_working_weights(
            distribution=distribution,
            link=link,
            mu=mu,
            eta=eta,
            sample_weight=sample_weight,
            dmu_deta=dmu_deta,
        )
    # A row of zero working weight carries no information and its score
    # w (y - mu) h' / V is exactly zero with it, so its product with the
    # response must be too (Wood, Pya & Saefken 2016, section 3.3: the least
    # squares step needs only w z, finite where z is not).  Where h' = 0 (a
    # square-root link at eta = 0) z itself is infinite and 0 * z would be
    # NaN; the row takes z = eta, whose products with its weight are zeros.
    with np.errstate(divide="ignore", invalid="ignore"):
        if type(distribution) is Binomial and type(link) is LogLink:
            mu = np.minimum(mu, dmu_deta)
        response = eta + (y - mu) / dmu_deta
    response = np.where(weights == 0.0, eta, response)
    return CoefficientWorkingRows(
        weights=np.asarray(weights, dtype=np.float64),
        response=np.asarray(response, dtype=np.float64),
        curvature_source="fisher",
    )


def _tweedie_log_observed_rows(
    p: float, *, y: NDArray, mu: NDArray, eta: NDArray, sample_weight: NDArray
) -> tuple[NDArray, NDArray]:
    """Tweedie/log rows: ``-d2l/deta2`` and ``eta + score / curvature``.

    With ``V = mu**p`` and the log link, ``alpha = c / mu`` where
    ``c = (2 - p) mu + (p - 1) y``, so ``W = w mu**(1 - p) c`` and
    ``z = eta + (y - mu) / c``. For ``1 < p < 2`` and ``y >= 0``,
    ``c >= (2 - p) mu > 0``: every row, zeros included, has positive
    curvature (the row NLL is strictly convex in eta), so no negative-weight
    handling is needed. At ``p = 2`` this is the Gamma/log kernel,
    ``W = w y / mu`` and ``z = eta + (y - mu) / y``.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        curvature = (2.0 - p) * mu + (p - 1.0) * y
        weights = sample_weight * np.power(mu, 1.0 - p) * curvature
        response = eta + (y - mu) / curvature
    return weights, response


def _gamma_log_observed_rows(
    *, y: NDArray, mu: NDArray, eta: NDArray, sample_weight: NDArray, active: NDArray
) -> tuple[NDArray, NDArray]:
    """Gamma/log rows: curvature ``w y / mu`` and score ``w (y / mu - 1)``.

    Applying their ratio in the working response avoids forming a large score
    separately.
    """
    observed_weights = np.zeros_like(sample_weight)
    response = eta.copy()
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        product = sample_weight[active] * y[active]
        observed_weights[active] = product / mu[active]
        response[active] += (y[active] - mu[active]) / y[active]

    # Preserve ordinary vector arithmetic. Only an intermediate outside the
    # normal float range needs exponent composition; a subnormal intermediate
    # can lose relative accuracy before division restores a normal result.
    repair = (~np.isfinite(product) | (product < np.finfo(np.float64).tiny)) & (
        np.isfinite(sample_weight[active])
        & np.isfinite(y[active])
        & (y[active] > 0.0)
        & np.isfinite(mu[active])
        & (mu[active] > 0.0)
    )
    if np.any(repair):
        from superglm.distributional.kernels._common import _NumericalEvaluationError
        from superglm.distributional.kernels.gamma import _binary_product_divide

        for index in np.flatnonzero(active)[repair]:
            try:
                observed_weights[index] = _binary_product_divide(
                    (float(sample_weight[index]), float(y[index])), (float(mu[index]),)
                )
            except _NumericalEvaluationError:
                # The requested curvature itself does not fit: the rows are
                # marked non-finite and the caller rejects the step.
                observed_weights[index] = np.inf

    return observed_weights, response


def _probit_observed_rows(
    *, y: NDArray, eta: NDArray, sample_weight: NDArray
) -> tuple[NDArray, NDArray]:
    """Binomial/probit rows in ``eta``: ``w [y l1 (l1 + eta) + (1 - y) l0 (l0 - eta)]``.

    ``l1 = phi / Phi`` and ``l0 = phi / (1 - Phi)`` are the inverse Mills
    ratios, formed as ``exp(log phi - log_ndtr(+-eta))`` so neither tail
    underflows.  Each factor is non-negative (``l1 > -eta`` and
    ``l0 > eta``, the Mills inequalities), so every row is, and the score
    is ``w [y l1 - (1 - y) l0]``.  Both read ``eta`` alone, never the clipped
    mean.
    """
    from scipy.special import log_ndtr

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        log_phi = -0.5 * eta * eta - 0.5 * np.log(2.0 * np.pi)
        l1 = np.exp(log_phi - log_ndtr(eta))
        l0 = np.exp(log_phi - log_ndtr(-eta))
        curvature = sample_weight * (y * l1 * (l1 + eta) + (1.0 - y) * l0 * (l0 - eta))
        score = sample_weight * (y * l1 - (1.0 - y) * l0)
    return curvature, score


def _cloglog_observed_rows(
    *, y: NDArray, eta: NDArray, sample_weight: NDArray
) -> tuple[NDArray, NDArray]:
    """Binomial/cloglog rows in ``eta``, with ``t = exp(eta)``, so ``1 - mu = exp(-t)``.

    The non-event term is ``t``; the event term is ``r (s - 1)`` with
    ``r = t / expm1(t)`` and ``s = t / -expm1(-t)`` (``s >= 1``).  ``s - 1``
    is formed as ``(t + expm1(-t)) / -expm1(-t)``, with the series
    ``t^2/2 - t^3/6 + ...`` for its numerator below ``t = 0.1``, where the
    difference would cancel.  So the curvature is
    ``w [y r (s - 1) + (1 - y) t] >= 0`` and the score ``w [y r - (1 - y) t]``,
    both read from ``eta`` alone, never the clipped mean.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        t = np.exp(eta)
        survival_gap = -np.expm1(-t)  # mu = 1 - exp(-t)
        r = np.where(t > 0.0, t / np.expm1(t), 1.0)
        small = t < 0.1
        series = np.zeros_like(t)
        term = np.ones_like(t)
        ts = np.where(small, t, 0.0)
        for k in range(1, 13):
            term = term * (-ts) / k
            if k >= 2:
                series = series + term
        numerator = np.where(small, series, t + np.expm1(-t))
        event = np.where(t > 0.0, r * numerator / survival_gap, 0.0)
        curvature = sample_weight * (y * event + (1.0 - y) * t)
        score = sample_weight * (y * r - (1.0 - y) * t)
    return curvature, score


def _concave_observed_rows(
    distribution: object,
    link: object,
    *,
    y: NDArray,
    mu: NDArray,
    eta: NDArray,
    sample_weight: NDArray,
) -> tuple[NDArray, NDArray]:
    """Observed rows of NB2/log and binomial probit and cloglog: ``eta + score / curvature``.

    Probit and cloglog take closed forms in ``eta``. NB2/log takes the REML geometry's observed
    information (``compute_observed_information_weights``,
    ``w theta mu (y + theta) / (mu + theta)^2``) and the Fisher rows' score ``W (z - eta)``,
    or its Fisher rows where that geometry refuses a row (``ObservedGeometryInfeasibleError``);
    a zero-curvature row keeps ``z = eta`` and adds nothing to the update.
    """
    if type(link) is ProbitLink:
        observed_weights, score = _probit_observed_rows(y=y, eta=eta, sample_weight=sample_weight)
    elif type(link) is CloglogLink:
        observed_weights, score = _cloglog_observed_rows(y=y, eta=eta, sample_weight=sample_weight)
    else:
        from superglm.reml.observed_geometry import (
            ObservedGeometryInfeasibleError,
            compute_observed_information_weights,
        )

        fisher = _fisher_rows(
            distribution=distribution,
            link=link,
            y=y,
            mu=mu,
            eta=eta,
            sample_weight=sample_weight,
        )
        try:
            observed_weights = compute_observed_information_weights(
                distribution, link, y, mu, eta, sample_weight
            )
        except ObservedGeometryInfeasibleError:
            # rows float64 cannot form leave the iteration on its Fisher rows: a scoring step
            return fisher.weights, fisher.response
        with np.errstate(over="ignore", invalid="ignore"):
            score = fisher.weights * (fisher.response - eta)
        # NB2's observed information is positive on every row Fisher's is; where
        # float64 rounds it to zero (``theta^2 mu / (mu + theta)^2`` at ``y = 0``)
        # the row keeps its score on its Fisher curvature, a positive metric
        # (Green 1984, JRSSB 46(2), section 1.2), rather than drop it.
        observed_weights = np.where(
            (observed_weights == 0.0) & (fisher.weights > 0.0), fisher.weights, observed_weights
        )
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        step = np.zeros_like(score)
        np.divide(score, observed_weights, out=step, where=observed_weights > 0.0)
    return np.asarray(observed_weights, dtype=np.float64), eta + step


def coefficient_working_rows(
    *,
    distribution: object,
    link: object,
    y: NDArray,
    mu: NDArray,
    eta: NDArray,
    sample_weight: NDArray,
    prefer_observed: bool,
) -> CoefficientWorkingRows:
    """Return the declared rows: Fisher, or the exact observed-Newton quadratic model.

    The observed rows are Wood's (2011, JRSSB 73(1), section 3) full-Newton
    PIRLS weights ``W = alpha * w / (V g'^2)`` and response
    ``z = eta + (y - mu) g' / alpha``, with
    ``alpha = 1 + (y - mu) (V'/V + g''/g')``; Fisher scoring is ``alpha = 1``.
    Which one a fit takes is chosen by the caller from the family and link
    (``prefer_observed`` with an ``observed_rows_concave`` pair), never from
    the rows' values.  Every declared pair's rows are non-negative, as the
    dense working system requires.  A non-finite observed row or total sets
    ``rejection_reason``, and the caller rejects the step rather than mix in
    another curvature.
    """
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    sample_weight = np.asarray(sample_weight, dtype=np.float64)
    if not prefer_observed or not pair_of(distribution, link).observed_rows_concave:
        compiled = fisher_rows(distribution, link, y, mu, eta, sample_weight)
        if compiled is not None:
            weights, response = compiled
            return CoefficientWorkingRows(
                weights=weights, response=response, curvature_source="fisher"
            )
        return _fisher_rows(
            distribution=distribution,
            link=link,
            y=y,
            mu=mu,
            eta=eta,
            sample_weight=sample_weight,
        )

    compiled_observed = observed_rows(distribution, link, y, mu, eta, sample_weight)
    if compiled_observed is not None:
        observed_weights, response, finite = compiled_observed
    else:
        if type(distribution) is Tweedie and type(link) is LogLink:
            observed_weights, response = _tweedie_log_observed_rows(
                distribution.p, y=y, mu=mu, eta=eta, sample_weight=sample_weight
            )
        elif type(distribution) is Gamma and type(link) is LogLink:
            observed_weights, response = _gamma_log_observed_rows(
                y=y, mu=mu, eta=eta, sample_weight=sample_weight, active=sample_weight > 0.0
            )
        else:
            observed_weights, response = _concave_observed_rows(
                distribution, link, y=y, mu=mu, eta=eta, sample_weight=sample_weight
            )
        with np.errstate(over="ignore", invalid="ignore"):
            total_observed_weight = float(np.sum(observed_weights, dtype=np.float64))
        finite = bool(
            np.all(np.isfinite(observed_weights))
            and np.all(np.isfinite(response))
            and np.isfinite(total_observed_weight)
        )
    return CoefficientWorkingRows(
        weights=observed_weights,
        response=response,
        curvature_source="observed",
        rejection_reason=None if finite else "nonfinite_observed_rows",
    )


def score_dispersion(
    *,
    distribution: Distribution,
    link: Link,
    y: NDArray,
    mu: NDArray,
    sample_weight: NDArray,
    copies: bool,
) -> float:
    """Return the score-based row dispersion: summed squared scores over expected Fisher information.

    When ``copies`` is true (frequency weights), a row of weight ``w`` counts
    as ``w`` independent rows; otherwise it counts as one weighted row, and
    zero-weight rows are excluded. Unlike Pearson's estimator, tiny-weight
    rows do not carry the same leverage as unit-weight rows.
    """
    rows = sample_weight > 0.0
    y, mu, sample_weight = y[rows], mu[rows], sample_weight[rows]
    eta, ones = link.link(mu), np.ones_like(mu)
    information = fisher_working_weights(
        distribution=distribution, link=link, mu=mu, eta=eta, sample_weight=ones
    )
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scores = information * (y - mu) / link.deriv_inverse(eta)
        squared = (sample_weight if copies else sample_weight**2) @ scores**2
        return float(squared / (sample_weight @ information))


def pearson_chi2(
    *,
    distribution: Distribution,
    y: NDArray,
    mu: NDArray,
    sample_weight: NDArray,
    variance_floor: float = _VARIANCE_FLOOR,
) -> float:
    """Return the weighted Pearson sum used by retained-fit dispersion."""
    with np.errstate(over="ignore", invalid="ignore"):
        variance = np.maximum(distribution.variance(mu), variance_floor)
    contributions = _weighted_residual_square(y, mu, sample_weight, variance)
    # NB2 can have an unrepresentable unweighted V(mu) even at a clipped mean.
    # Its factored denominator retains the weighted statistic in that case.
    repair = ~np.isfinite(variance) & (sample_weight != 0.0) & (y != mu)
    if type(distribution) is NegativeBinomial and np.any(repair):
        from superglm.distributional.kernels.gamma import _binary_product_divide

        for index in np.flatnonzero(repair):
            delta = float(y[index]) - float(mu[index])
            try:
                contributions[index] = _binary_product_divide(
                    (float(sample_weight[index]), delta, delta, float(distribution.theta)),
                    (float(mu[index]), float(mu[index]) + float(distribution.theta)),
                )
            except ValueError:
                contributions[index] = np.inf
    if type(distribution) in (Gamma, Tweedie):
        # Unfloored reporting can be requested outside the fitted-mean guard.
        # A square-root variance remains representable when V itself does not.
        repair = (
            (~np.isfinite(variance) | (variance == 0.0))
            & (sample_weight != 0.0)
            & (y != mu)
            & (mu > 0.0)
        )
        if np.any(repair):
            from superglm.distributional.kernels.gamma import _binary_product_divide

            roots = (
                mu[repair]
                if type(distribution) is Gamma
                else np.power(mu[repair], distribution.p / 2.0)
            )
            for index, root in zip(np.flatnonzero(repair), roots, strict=True):
                delta = float(y[index]) - float(mu[index])
                try:
                    contributions[index] = _binary_product_divide(
                        (float(sample_weight[index]), delta, delta), (float(root), float(root))
                    )
                except ValueError:
                    contributions[index] = np.inf
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.sum(contributions))
