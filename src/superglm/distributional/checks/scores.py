"""Proper scores for a fitted distributional (location-scale-shape) model.

The **log score** ``-log f(y | theta_hat)`` is the local proper score the fit
optimises; the **CRPS** (Gneiting and Raftery 2007, *JASA* 102(477)) is the
global one, in response units. Closed forms follow Jordan, Krueger and Lerch
(2019), *J. Stat. Softw.* 90(12) (Gaussian: Gneiting and Raftery 2007; gamma:
Scheuerer and Moeller 2015; log-normal: Baran and Lerch 2015; generalized gamma:
theirs in their common form; Tweedie: the
kernel form of Gneiting and Raftery 2007, eq. 21, on the compound Poisson-gamma
series; negative binomial: Wei and Held 2014, with its mean absolute difference
by quadrature); the general route is the quantile-score integral of Laio and Tamea (2007),

    CRPS = 2 * integral_0^1 (1{y < Q(p)} - p) (Q(p) - y) dp,

with a bound or correction for the omitted tails. Clamping ``y`` and ``Q(p)``
to ``t`` gives the threshold-weighted CRPS
``integral_t^infinity (F(z) - 1{y <= z})^2 dz`` (Gneiting and Ranjan 2011;
Allen, Ginsbourger and Ziegel 2023, Proposition 1). The closed forms are keyed
by family name here, keeping scoring conventions out of the families.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import pandas as pd
import scipy.linalg
from numpy.typing import NDArray
from scipy import special

from superglm._count_lattice import negative_binomial_tail
from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._parallel import parallel_config, pooled_row_blocks
from superglm.distributional._common import row_index
from superglm.distributional.families.gb2 import GB2LSS
from superglm.distributional.families.generalized_gamma import GeneralizedGammaLSS
from superglm.distributional.families.generalized_pareto import GeneralizedParetoLSS
from superglm.distributional.families.log_logistic import LogLogisticLSS
from superglm.distributional.families.lomax import LomaxLSS
from superglm.distributional.families.tweedie import (
    _compound_poisson_parameters,
    _poisson_terms,
    _series_blocks,
    _SeriesBlock,
)
from superglm.distributional.families.zeros import _ZeroFamily
from superglm.distributional.family import (
    AtomFamily,
    ClassFamily,
    DistributionFunctionFamily,
    PriorWeightedDistributionFunctionFamily,
    PriorWeightedVarianceFamily,
    VarianceFamily,
    bounded_observation,
    family_label,
    plan_observation,
    validated_parameter_matrix,
)
from superglm.distributional.kernels._common import pooled_rows
from superglm.distributional.kernels._negative_binomial_crps import negative_binomial_crps_rows
from superglm.distributional.kernels._negative_binomial_windows import _pmf_log_jet
from superglm.distributional.kernels.gb2 import GB2Law, upper_index
from superglm.distributional.kernels.generalized_gamma import (
    generalized_gamma_cdf,
    series_l1,
)
from superglm.distributional.kernels.generalized_gamma import (
    location_of_mean as generalized_gamma_location_of_mean,
)
from superglm.distributional.kernels.log_normal import location_of_mean
from superglm.distributional.observation import (
    BoundPair,
    CensoredRows,
    ResponseBounds,
    resolve_response_bounds,
    unvalidated_bound_arrays,
)

# These helpers preserve the model boundary's shape-only-then-slice rule, so a
# row omitted by zero likelihood weight never reaches offset value validation.
from superglm.distributional.offsets import prediction_offsets
from superglm.distributional.predictor import designs_of
from superglm.distributional.response import (
    require_scalar_response,
    response_spec,
    unvalidated_response,
)
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
    resolve_likelihood_weights,
)
from superglm.features.missing import warn_blanks

if TYPE_CHECKING:
    from superglm.evaluation.reliability import MeanReliability

CrpsMethod = Literal["auto", "closed", "numeric"]

#: Finite-variance rows bound the omitted tails at this probit endpoint.
#: Known heavy tails use 4 on the right plus an analytic correction, avoiding
#: the loss of relative precision in probabilities very close to one.
_TAIL_LIMIT = 6.0
_CORRECTED_TAIL_LIMIT = 4.0
#: Rows a worker integrates at a time.
_PANEL_ROWS = 1 << 14
_NUMERIC_RTOL = float(np.sqrt(np.finfo(np.float64).eps))
#: Probabilities are pulled inside ``(0, 1)`` by this margin before the probit.
_PROBABILITY_MARGIN = 1.0e-15
# Interior probability quantiles where ``_bounded_crps`` splits the integral, and the
# number of tanh-sinh quadrature nodes per sub-interval.
_CRPS_CUTS, _CRPS_NODES = (1e-3, 0.999), 65
_INVERSE_SQRT_PI = float(1.0 / np.sqrt(np.pi))
_SQRT_TWO_PI = float(np.sqrt(2.0 * np.pi))
_LOG_TWO = float(np.log(2.0))


def _standard_normal_pdf(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.exp(-0.5 * values * values) / _SQRT_TWO_PI


def _validated_scoring_inputs(
    y: NDArray, theta: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(response, theta)`` with one finite response value per row."""
    parameters = np.asarray(theta, dtype=np.float64)
    if parameters.ndim != 2 or parameters.shape[0] < 1:
        raise ValueError("theta must be a (rows, parameters) matrix with at least one row")
    response = np.asarray(y, dtype=np.float64)
    if response.ndim == 0:
        response = np.full(parameters.shape[0], float(response), dtype=np.float64)
    if response.shape != (parameters.shape[0],):
        raise ValueError("a score needs one response value per row of theta")
    if not np.all(np.isfinite(response)):
        raise ValueError("scoring responses must be finite")
    return response, parameters


# --------------------------------------------------------------------------
# Closed forms, keyed by family class name
# --------------------------------------------------------------------------


def _gaussian_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """Gneiting and Raftery (2007), equation (21), in ``(location, scale)``."""
    response, parameters = _validated_scoring_inputs(y, theta)
    location, scale = parameters[:, 0], parameters[:, 1]
    z = (response - location) / scale
    return scale * (
        z * (2.0 * special.ndtr(z) - 1.0) + 2.0 * _standard_normal_pdf(z) - _INVERSE_SQRT_PI
    )


def _gamma_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """Scheuerer and Moeller (2015) in the family's ``(mean, cv)`` coordinates.

    With shape ``k = 1 / cv^2`` and scale ``s = mean * cv^2``, ``CRPS = y (2 F_k(y/s) - 1) -
    k s (2 F_{k+1}(y/s) - 1) - s / B(1/2, k)``, ``F_k`` the regularised lower incomplete gamma.
    Its first two terms cancel at a large shape, so with ``F_{k+1}(x) = F_k(x) - x^k e^-x / k!``
    they are read as ``(y - mean)(2 F_k(x) - 1) + 2 mean x^k e^-x / k!``: the last factor is the
    Poisson mass of ``k`` at mean ``x`` in Loader's (2000) form, with no floor under ``x``, so 0
    at ``x = 0`` for every shape, and ``F_k`` the family's CDF, which reads a large shape's far
    tail. ``1 / B(1/2, k)`` is ``Gamma(k + 1/2) / Gamma(k)`` over ``sqrt(pi)``, read from the
    stable ``N(a) = a log a - a - log Gamma(a)``.
    """
    from superglm.distributional.kernels.gamma import _gamma_log_normalizer
    from superglm.distributions import _poisson_log_mass

    response, parameters = _validated_scoring_inputs(y, theta)
    mean = parameters[:, 0]
    squared_cv = parameters[:, 1] * parameters[:, 1]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        shape = 1.0 / squared_cv
        scale = mean * squared_cv
        amount = np.maximum(response, 0.0)
        below = np.asarray(family.cdf(amount, parameters), dtype=np.float64)
        mass = np.exp(_poisson_log_mass(shape, amount / scale))
        # log Gamma(k + 1/2) - log Gamma(k), with no large terms to cancel; NaN where the shape
        # overflowed, as the law has no finite CRPS there
        ratio = np.full(len(shape), np.nan)
        finite = np.isfinite(shape)
        if np.any(finite):
            k = shape[finite]
            ratio[finite] = np.exp(
                k * np.log1p(0.5 / k)
                - 0.5
                + 0.5 * np.log(k + 0.5)
                + _gamma_log_normalizer(k)
                - _gamma_log_normalizer(k + 0.5)
            )
        return (
            (response - mean) * (2.0 * below - 1.0)
            + 2.0 * mean * mass
            - scale * ratio / np.sqrt(np.pi)
        )


def _log_normal_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """Baran and Lerch (2015) in ``(mu, sigma)`` of ``log Y``.

    The family reports either ``E[Y]`` or ``mu`` first depending on its
    parametrisation; ``mu = log m - sigma^2 / 2`` converts the mean form, which
    is the kernel's own conversion rather than a restatement of it.
    """
    response, parameters = _validated_scoring_inputs(y, theta)
    sigma = parameters[:, 1]
    location = (
        np.asarray(location_of_mean(parameters[:, 0], sigma), dtype=np.float64)
        if family.parametrisation == "mean"
        else parameters[:, 0]
    )
    z = np.full(response.shape, -np.inf)
    positive = response > 0.0
    z[positive] = (np.log(response[positive]) - location[positive]) / sigma[positive]
    return response * (2.0 * special.ndtr(z) - 1.0) - 2.0 * np.exp(
        location + 0.5 * sigma * sigma
    ) * (special.ndtr(z - sigma) + special.ndtr(sigma / np.sqrt(2.0)) - 1.0)


def _generalized_gamma_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """``(y - m)(2 F(y) - 1) + 2 m (F(y) - G(y)) - m (2 I - 1)``, ``m`` the mean.

    It is ``E|Y - y| - E|Y - Y'|/2`` (Gneiting and Raftery 2007, eq. 21), each expectation read
    from the law weighted by ``y``, the generalized gamma ``G`` of location ``mu + sigma
    log(1 + sigma Q)/Q``, its scale and shape over ``sqrt(1 + sigma Q)``: ``I = P(Y' <= Y*)`` for
    ``Y*`` drawn from ``G``, a ratio of gamma variates, so an incomplete beta function at one
    half. It is the gamma's and the log-normal's closed form at ``Q = sigma`` and ``Q = 0``.

    A row whose mean is not finite, or nearly so (``1 + sigma Q < 2^-10``, where the terms
    cancel), is integrated (:func:`crps_numeric`), and one of ``|Q| > 4``, where the gamma
    variate underflows at a ``y`` the law still reaches.
    """
    response, parameters = _validated_scoring_inputs(y, theta)
    sigma, q = parameters[:, 1], parameters[:, 2]
    with np.errstate(over="ignore"):
        one_v = 1.0 + sigma * q
        mean = np.asarray(family.default_prediction(parameters), dtype=np.float64)
    closed = np.isfinite(mean) & (one_v >= 2.0**-10) & (np.abs(q) <= 4.0)
    out = np.empty(len(response))
    if not np.all(closed):
        out[~closed] = crps_numeric(family, response[~closed], parameters[~closed])
        if not np.any(closed):
            return out
    response, parameters, mean, one_v = (
        values[closed] for values in (response, parameters, mean, one_v)
    )
    sigma, q = parameters[:, 1], parameters[:, 2]
    location = (
        generalized_gamma_location_of_mean(mean, sigma, q)
        if family.parametrisation == "mean"
        else parameters[:, 0]
    )
    below = np.asarray(family.cdf(response, parameters), dtype=np.float64)
    root = np.sqrt(one_v)
    weighted = generalized_gamma_cdf(
        response, location + sigma * sigma * series_l1(sigma * q), sigma / root, q / root
    )
    out[closed] = (
        (response - mean) * (2.0 * below - 1.0)
        + 2.0 * mean * (below - weighted)
        - mean * _generalized_gamma_weighted_excess(sigma, q)
    )
    return out


def _generalized_gamma_weighted_excess(
    sigma: NDArray[np.float64], q: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``2 P(Y' <= Y*) - 1`` for ``Y'`` from the law and ``Y*`` from it weighted by ``y``.

    The gamma variates' shapes are ``k = Q^-2`` and ``k (1 + sigma Q)``.  For ``|Q| < 2e-3``,
    where their difference would lose its digits, the two leading terms in ``Q`` of the
    incomplete beta's uniform expansion (DLMF 8.18.9) leave a relative error below ``1e-12``.
    """
    v = sigma * q
    root = np.sqrt(2.0 + v)
    z = sigma / root * (1.0 + np.square(v / (2.0 + v)) / 12.0)
    out = special.erf(z / np.sqrt(2.0))
    out += 5.0 / 6.0 * sigma * np.square(q / root) / root * _standard_normal_pdf(z)
    beta = np.abs(q) >= 2e-3
    k = 1.0 / np.square(q[beta])
    other = k * (1.0 + v[beta])
    out[beta] = 2.0 * special.betainc(np.minimum(k, other), np.maximum(k, other), 0.5) - 1.0
    return out


def _rows_sharing_value(values: NDArray[np.float64]) -> list[NDArray[np.intp]]:
    """Index arrays of the rows holding each distinct value of ``values``."""
    order = np.argsort(values, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(values[order])) + 1)


def _gamma_pair_distance(alpha: float, first: int, count: int) -> NDArray[np.float64]:
    """``E|U - V| / scale`` for independent gamma jumps of shapes ``alpha * (first + i)``.

    For ``U ~ Gamma(a, s)`` and ``V ~ Gamma(b, s)`` the sum ``U + V`` is independent
    of ``U / (U + V) ~ Beta(a, b)`` (Lukacs 1955), so ``E|U - V| = s (a + b) E|2B - 1|``
    gives ``D(a, b) = (a - b)(1 - 2 I_{1/2}(a, b)) + 4 2^{-(a+b)} / B(a, b)``, with
    ``I`` the regularised incomplete beta function; the second term comes from
    ``I_x(a + 1, b) = I_x(a, b) - x^a (1 - x)^b / (a B(a, b))`` (DLMF §8.17(iv)).
    """
    shape = alpha * (first + np.arange(count, dtype=np.float64))
    a, b = shape[:, None], shape[None, :]
    return (a - b) * (1.0 - 2.0 * special.betainc(a, b, 0.5)) + 4.0 * np.exp(
        -(a + b) * _LOG_TWO - special.betaln(a, b)
    )


def _tweedie_block_crps(
    block: _SeriesBlock, response: NDArray, mean: NDArray, alpha: float
) -> NDArray[np.float64]:
    """CRPS of the rows of one series block, all with jump shape ``alpha``.

    The kernel form ``E|Y - y| - E|Y - Y'| / 2`` (Gneiting and Raftery 2007, eq. 21)
    on ``Y = 0`` with probability ``p_0`` and ``Y | N = n ~ Gamma(n alpha, scale)``
    otherwise, with ``p_n`` the block's Poisson masses:

    * ``E|Y - y| = mean - y + 2 y F(y) - 2 E[Y 1{Y <= y}]`` for ``y > 0`` and
      ``mean - y`` otherwise, where ``F(y) = p_0 + sum p_n P(n alpha, y / scale)``
      and ``E[Y 1{Y <= y}] = scale sum p_n n alpha P(n alpha + 1, y / scale)``;
    * ``E|Y - Y'| = 2 p_0 mean + scale sum_{n,m} p_n p_m D(n alpha, m alpha)``.
    """
    width = block.shape.shape[0]
    ratio = np.maximum(response, 0.0) / block.scale
    cdf = block.atom + np.einsum("ij,ij->j", block.mass, special.gammainc(block.shape, ratio))
    partial = block.scale * np.einsum(
        "ij,ij->j", block.mass * block.shape, special.gammainc(block.shape + 1.0, ratio)
    )
    # E|Y - y| less the mean: the mean enters once, below, as (1 - p_0) mean, so a mean far larger
    # than y never swallows y.
    residual = np.where(response > 0.0, 2.0 * (response * cdf - partial), 0.0) - response

    # A row's window opens at its own first order, so rows sharing one first
    # order share a slice of the distance table.
    first = np.rint(block.shape[0] / alpha)
    base = int(np.min(first))
    table = _gamma_pair_distance(alpha, base, int(np.max(first)) - base + width)
    pairs = np.empty(len(response))
    for rows in _rows_sharing_value(first):
        start = int(first[rows[0]]) - base
        masses = block.mass[:, rows]
        pairs[rows] = np.einsum(
            "ik,ik->k", table[start : start + width, start : start + width] @ masses, masses
        )
    # E|Y - y| - p_0 mean is (1 - p_0) mean plus the residual; 1 - p_0 is read from the rate, so it
    # does not cancel where a claim is so rare that p_0 rounds to one.
    survive = -np.expm1(-block.rate)
    return survive * mean + residual - 0.5 * block.scale * pairs


def _tweedie_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """CRPS of the compound Poisson-gamma law in ``(mean, dispersion, power)``.

    Rows with one power share one table of gamma-pair distances, built per series
    block over the block's Poisson orders; the series window, its tolerance and
    the block width budget are the distribution function's own.  A prior weight
    enters through the dispersion ``phi / w``, as in the family's prior-weighted law.
    """
    response, parameters = _validated_scoring_inputs(y, theta)
    with np.errstate(all="ignore"):
        rate, jump_shape, jump_scale = _compound_poisson_parameters(
            parameters, np.ones(len(parameters))
        )
    if not all(np.all(np.isfinite(v) & (v > 0.0)) for v in (rate, jump_shape, jump_scale)):
        raise ValueError(
            "TweedieLSS CRPS needs a finite compound Poisson-gamma law with 1 < power < 2"
        )
    scores = np.empty(len(parameters))
    terms = _poisson_terms(float(np.max(rate)))
    for rows in _rows_sharing_value(jump_shape):
        for chunk, block in _series_blocks(rate, jump_shape, jump_scale, rows, terms):
            scores[chunk] = _tweedie_block_crps(
                block, response[chunk], parameters[chunk, 0], float(jump_shape[chunk[0]])
            )
    return scores


def _negative_binomial_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """CRPS of the NB2 law in ``(mean, size)``: Wei and Held (2014), at a stable split.

    For any real ``y``, ``CRPS(y) = CRPS(0) - y + 2 E[(y - Y)^+]``.  ``CRPS(0) =
    sum_k P(Y > k)^2`` comes from the quadrature in ``kernels._negative_binomial_crps``
    and the shortfall from its pmf sum or, past it, the incomplete beta function.
    A prior weight is not a reparametrisation of this law; ``_closed_form_scores``
    scales the count instead.
    """
    # CRPS(0) and E|Y - Y'| / 2 integrate nonnegative quantities, so neither a
    # rare claim's score at zero, of order mean^2, nor a large mean's score, of
    # order its standard deviation, cancels.  With k = floor(y), the shortfall
    # is sum_{j <= k} (y - j) f(j) below SHORTFALL_CELLS, else the partial
    # moment of _negative_binomial_shortfall.
    response, parameters = _validated_scoring_inputs(y, theta)
    # The row kernel is compiled for writable contiguous rows (warm-up's); a
    # read-only response, such as a pandas 3 column's, would compile another.
    response, mean, size = (
        np.require(v, np.float64, ("C", "W")) for v in (response, *parameters.T)
    )
    zero, half, below = (np.empty(len(response)) for _ in range(3))
    pooled_rows(
        lambda start, stop: negative_binomial_crps_rows(
            mean, size, response, zero, half, below, start, stop
        ),
        len(response),
    )
    far = np.flatnonzero(np.isnan(below))
    if len(far):
        below[far] = _negative_binomial_shortfall(response[far], mean[far], size[far], far)
    # CRPS(y) = E|Y - y| - E|Y - Y'| / 2, with E|Y - y| = mean - y + 2 E[(y - Y)^+],
    # from whichever of CRPS(0) and E|Y - Y'| / 2 is the smaller.
    scores = zero - response + 2.0 * below
    wide = np.flatnonzero(~np.isnan(half))
    scores[wide] = (mean[wide] - response[wide]) + 2.0 * below[wide] - half[wide]
    unresolved = np.flatnonzero(~np.isfinite(scores))
    if len(unresolved):
        raise ValueError(
            f"NegativeBinomialLS CRPS is not finite in binary64 at rows {unresolved[:10].tolist()} "
            "(a size below about 1e-154 of the mean, for one, is past its range); "
            "score those rows with the log score instead"
        )
    return scores


def _negative_binomial_shortfall(
    response: NDArray, mean: NDArray, size: NDArray, rows: NDArray
) -> NDArray[np.float64]:
    """``E[(y - Y)^+]`` for ``k = floor(y) >= SHORTFALL_CELLS``, in the form that cancels least.

    ``y F(k) - mean G(k - 1)``, ``G`` the NB2 CDF of size ``size + 1``, cancels at
    a central count, where ``size + 1`` also loses its increment at a large size.
    DLMF 8.17.18, ``I_x(a, b) = I_x(a + 1, b - 1) + x^a (1 - x)^(b - 1) / (a B(a, b))``
    at ``a = size``, ``b = k + 1``, ``x = p``, gives ``F(k) - G(k - 1) = (k + size)
    f(k) / size`` and so ``(y - mean) F(k) + mean (k + size) f(k) / size``.  That
    cancels instead where ``G << F`` (a small size, ``y`` far below the mean), so
    each row takes the form with the smaller terms.  ``f`` is the family's
    saddle-point PMF (Loader 2000), its deviance formed from ``k - mean`` itself.
    ``rows`` are these rows' positions in the caller's, for its refusals.
    """
    count = np.floor(response)
    if np.any(count >= 2.0**53):
        named = rows[count >= 2.0**53][:10].tolist()
        raise ValueError(
            f"NegativeBinomialLS CRPS needs responses below 2**53 (rows {named} are not); "
            "the family's counts end there"
        )
    total = mean + size
    p, r = size / total, mean / total
    with np.errstate(all="ignore"):
        cdf = negative_binomial_tail(count, size, p, r)
        shifted = negative_binomial_tail(count - 1.0, size + 1.0, p, r)
    if not np.all(np.isfinite(cdf)):
        named = rows[~np.isfinite(cdf)][:10].tolist()
        raise ValueError(
            "NegativeBinomialLS CRPS cannot evaluate the distribution function at a "
            f"response of 64 or more (rows {named}); score those rows with the log score"
        )
    log_pmf = np.array(
        [_pmf_log_jet(k, m, s, 0)[0] for k, m, s in zip(count, mean, size, strict=True)]
    )
    partial = mean * np.exp(log_pmf + np.log1p(count / size))
    direct, recurrent = response * cdf, mean * shifted
    # A NaN G compares false and leaves the recurrence's form.
    smaller = direct + recurrent < np.abs(response - mean) * cdf + partial
    return np.where(smaller, direct - recurrent, (response - mean) * cdf + partial)


def _poisson_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """Return closed-form CRPS for Poisson counts via scaled Bessel functions (Wei and Held 2014)."""
    response, parameters = _validated_scoring_inputs(y, theta)
    mean, count = parameters[:, 0], np.floor(response)
    below = np.where(count < 0.0, 0.0, special.pdtr(np.maximum(count, 0.0), mean))
    chance = below - np.where(count < 1.0, 0.0, special.pdtr(np.maximum(count - 1.0, 0.0), mean))
    spread = special.ive(0, 2.0 * mean) + special.ive(1, 2.0 * mean)
    return (response - mean) * (2.0 * below - 1.0) + mean * (2.0 * chance - spread)


def _zero_part_crps(
    family: Any,
    y: NDArray,
    theta: NDArray,
    order: int | None = None,
    threshold: float | None = None,
) -> NDArray[np.float64]:
    """Return CRPS for a zero-inflated or hurdle law from its base law's CRPS ``C_t(y)``.

    Above ``start = max(threshold, 0)``, ``S(z) = k * S_base(z)`` gives
    ``k * C_start(max(y, start)) + (1 - k) * (max(y - start, 0) - k * C_start(start))``.
    Because the law puts no mass below 0, responses below 0 add ``max(-max(y, threshold), 0)``
    (or ``-y`` without a threshold). Returns ``inf`` wherever the base score diverges.
    When ``order`` is given, evaluates the base score with ``crps_numeric`` at that node count.
    """
    response, parameters = _validated_scoring_inputs(y, theta)
    _, base, kept = family._parts(parameters)
    law, start = family.base, threshold if threshold is not None and threshold > 0.0 else 0.0
    own = _CLOSED_FORMS.get(type(law).__name__, crps_numeric)
    if order is not None:
        own = partial(crps_numeric, n_nodes=order, threshold=start or None)
    below = np.maximum(-np.maximum(response, -np.inf if threshold is None else threshold), 0.0)
    above = np.maximum(response - start, 0.0)
    none = own(law, np.full(len(response), start), base)
    with np.errstate(invalid="ignore"):
        score = kept * own(law, start + above, base) + (1.0 - kept) * (above - kept * none)
    steep = family.count_response & (kept > _STEEPEST)
    if np.any(steep):
        score[steep] = _steep_hurdle_crps(law, above[steep], base[steep], kept[steep], none[steep])
    return np.where(np.isposinf(none), np.inf, below + score)


#: The ``kept`` past which a count hurdle's score leaves its base's: rounding in the base score
#: grows as ``kept**2``, to about 1e-10 here.
_STEEPEST = 1e3


def _steep_hurdle_crps(
    law: Any, y: NDArray, base: NDArray, kept: NDArray, none: NDArray
) -> NDArray[np.float64]:
    """Return a count hurdle's CRPS at ``y >= 0`` as ``y - 2 k E[min(X, y)] + k^2 C(0)``, where
    ``X`` is a base count, ``k`` is ``kept`` and ``C(0)``, the base score at 0, is the sum of
    ``P(X > j)^2``. ``E[X; X <= j]`` is the mean times the cdf at ``j - 1``, of size + 1 for a
    negative binomial."""
    count, mean = np.floor(y), base[:, 0]
    if base.shape[1] == 1:  # A Poisson mean is under 0.001 here, so five terms are the whole sum.
        none = sum(law.survival(j, base) ** 2 for j in range(5))
        under = np.where(count < 1.0, 0.0, special.pdtr(np.maximum(count - 1.0, 0.0), mean))
    else:
        size, total = base[:, 1], base.sum(axis=1)
        under = negative_binomial_tail(count - 1.0, size + 1.0, size / total, mean / total)
    limited = mean * under + y * law.survival(count, base)
    return y + kept * (kept * none - 2.0 * limited)


def _gamma_mixture_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """Return closed-form CRPS for a two-component gamma mixture.

    Splits ``CRPS(F, y) = E|X - y| - E|X - X'| / 2`` across the two groups: the weighted
    average of the two gamma CRPS values minus ``w * (1 - w)`` times their squared L2
    distance ``E|L - H| - E|L - L'| / 2 - E|H - H'| / 2``. For gammas of shapes ``a, b``
    and scales ``s, t``, ``P(L > H) = I_{s/(s+t)}(b, a)``, ``E[L 1(L > H)]`` multiplies
    ``L``'s mean by the same beta integral at shape ``a + 1``, and
    ``E|L - L'| / 2 = s / B(1/2, a)``.
    """
    from superglm.distributional.families.gamma import GammaLS
    from superglm.distributional.kernels.gamma_mixture import split_groups

    response, parameters = _validated_scoring_inputs(y, theta)
    (low_share, low), (high_share, high) = split_groups(parameters)
    own = low_share * _gamma_crps(GammaLS(), response, low)
    own += high_share * _gamma_crps(GammaLS(), response, high)
    a, b = low[:, 1] ** -2, high[:, 1] ** -2
    s, t = low[:, 0] / a, high[:, 0] / b
    apart = low[:, 0] * (2.0 * special.betainc(b, a + 1.0, s / (s + t)) - 1.0)
    apart += high[:, 0] * (2.0 * special.betainc(a, b + 1.0, t / (s + t)) - 1.0)
    within = s * np.exp(-special.betaln(0.5, a)) + t * np.exp(-special.betaln(0.5, b))
    return own - low_share * high_share * (apart - within)


def _beta_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """Return closed-form CRPS for ``BetaLSS`` with optional point masses at 0 and 1.

    Decomposes ``E|X - y| - E|X - X'| / 2`` across 0, ``(0, 1)`` and 1. On ``(0, 1)``,
    with ``F`` the beta CDF and ``F1`` the ``Beta(a + 1, b)`` CDF:
    ``E|B - y| = y (2 F(y) - 1) + m (1 - 2 F1(y))`` and
    ``E|B - B'| / 2 = 2 B(2a, 2b) / ((a + b) B(a, b)^2)``.
    """
    response, parameters = _validated_scoring_inputs(y, theta)
    m, p, zero, inside, one = family._law(parameters)
    a, b, at = m * p, (1.0 - m) * p, np.clip(response, 0.0, 1.0)
    own = at * (2.0 * special.betainc(a, b, at) - 1.0)
    own += m * (1.0 - 2.0 * special.betainc(a + 1.0, b, at))
    within = 2.0 * np.exp(special.betaln(2.0 * a, 2.0 * b) - 2.0 * special.betaln(a, b)) / p
    apart = zero * at + one * (1.0 - at) + inside * own
    spread = inside * (zero * m + one * (1.0 - m)) + zero * one + inside**2 * within
    return apart - spread + np.abs(response - at)


def _student_t_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """Return closed-form CRPS for a location-scale Student-t row (Jordan, Krüger and Lerch 2019)."""
    from superglm.distributional.kernels.student_t import crps

    return crps(*_validated_scoring_inputs(y, theta))


def _gb2_crps(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """Evaluate the GB2 CRPS ``E|Y - y| - E|Y - Y'| / 2`` per row.

    Rows with upper tail index above ``1.1`` use :meth:`GB2Law.crps`; heavier tails
    (where both terms grow with the mean while the score remains finite above index ``1/2``)
    fall back to :func:`crps_numeric`.
    """
    response, parameters = _validated_scoring_inputs(y, theta)
    closed = upper_index(*parameters[:, 1:].T) > 1.1
    out = np.empty(len(response))
    if closed.any():
        law = GB2Law(family.parametrisation == "mean")
        out[closed] = law.crps(response[closed], parameters[closed])
    if not closed.all():
        out[~closed] = crps_numeric(family, response[~closed], parameters[~closed])
    return out


#: Closed-form CRPS by family class name.  A family absent from the catalogue is
#: scored numerically when an established tail bound or correction is available.
_CLOSED_FORMS: Mapping[str, Callable[[Any, NDArray, NDArray], NDArray[np.float64]]] = {
    "GaussianLS": _gaussian_crps,
    "BetaLSS": _beta_crps,
    "GammaLS": _gamma_crps,
    "GammaMixtureLSS": _gamma_mixture_crps,
    "LogNormalLS": _log_normal_crps,
    "GeneralizedGammaLSS": _generalized_gamma_crps,
    "StudentTLSS": _student_t_crps,
    "GB2LSS": _gb2_crps,
    "TweedieLSS": _tweedie_crps,
    "NegativeBinomialLS": _negative_binomial_crps,
    "PoissonLS": _poisson_crps,
    "_ZeroInflated": _zero_part_crps,
    "_TiedZeroInflated": _zero_part_crps,
    "Hurdle": _zero_part_crps,
}


def has_closed_form_crps(family: Any) -> bool:
    """Report whether the catalogue holds a closed-form CRPS for this family."""
    return type(family).__name__ in _CLOSED_FORMS


def crps_closed_form(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """Evaluate the catalogued closed-form CRPS per row.

    ``theta`` is the ``(n, k)`` natural-parameter matrix in the family's own
    coordinates and must lie inside its support; ``y`` broadcasts to ``n``.
    """
    name = family_label(family)
    formula = _CLOSED_FORMS.get(type(family).__name__)
    if formula is None:
        raise NotImplementedError(
            f"{name} has no catalogued closed-form CRPS; score it with the numeric "
            "quantile-score integral (crps_numeric or method='numeric')"
        )
    values = validated_parameter_matrix(
        theta, n_observations=None, parameters=family.parameters, family_name=name
    )
    return formula(family, y, values)


# --------------------------------------------------------------------------
# The quantile-score integral
# --------------------------------------------------------------------------


def _panel_boundary(
    probability: NDArray[np.float64], upper: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the probit CDF edge clipped to this row's finite panels."""
    probability = np.clip(probability, _PROBABILITY_MARGIN, 1.0 - _PROBABILITY_MARGIN)
    return np.clip(special.ndtri(probability), -_TAIL_LIMIT, upper)


def _score_values(values: Any, n: int, name: str) -> NDArray[np.float64]:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (n,) or not np.all(np.isfinite(result)):
        raise ValueError(
            f"numeric CRPS needs finite row-shaped {name}; numerical evaluation unresolved"
        )
    if name == "CDF" and np.any((result < 0.0) | (result > 1.0)):
        raise ValueError("numeric CRPS CDF values must lie in [0, 1]")
    return result


def _variance_for_score(family: Any, theta: NDArray) -> NDArray[np.float64]:
    """Read the variance of the same predictive law as the quantile panels."""
    if isinstance(family, _PriorWeightedRowLaw):
        if not isinstance(family._family, PriorWeightedVarianceFamily):
            raise NotImplementedError("numeric CRPS needs an established prior-law tail bound")
        variance = family._family.variance_prior_weighted(theta, family._weights)
    elif isinstance(family, VarianceFamily):
        variance = family.variance(theta)
    else:
        raise NotImplementedError(
            "numeric CRPS needs finite variance or a known-law tail correction"
        )
    values = np.asarray(variance, dtype=np.float64)
    if values.shape != (len(theta),) or np.any(np.isnan(values) | (values < 0)):
        raise ValueError("numeric CRPS variance bound is numerically unresolved")
    if not np.all(np.isfinite(values)):
        raise NotImplementedError(
            "numeric CRPS has no established tail bound for infinite variance"
        )
    return values


def _generalized_gamma_tail_gap(theta: NDArray) -> NDArray[np.float64]:
    """Return 2 - sigma*abs(Q), with exact represented-product classification.

    Integer ratios also preserve the small positive denominator of a finite
    tail when the rounded floating product would equal two.
    """
    gap = np.full(len(theta), 2.0)
    for row in np.flatnonzero(theta[:, 2] < 0):
        sn, sd = float(theta[row, 1]).as_integer_ratio()
        qn, qd = float(-theta[row, 2]).as_integer_ratio()
        denominator = sd * qd
        numerator = 2 * denominator - sn * qn
        gap[row] = numerator / denominator if numerator > 0 else 0.0
    return gap


def _positive_score_tail(
    family: Any, theta: NDArray, endpoint: NDArray, gap: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Squared-survival integral R(B) and a bounded series/rounding allowance.

    For negative-Q generalized gamma, S(x)=P(k,z(x)), k=Q^-2. Writing
    H=Gamma(k+1) P(k,z)/z^k gives c_j=(-1)^j k/((k+j) j!). Integrating
    H_16^2 termwise weights each coefficient pair by h/(h+i+j), h=k*gap.
    For z<=1 the alternating remainder is at most z^17/17!, so the tail
    error is bounded by U*(2*r+r*r), plus a floating arithmetic allowance.
    This is a local tail formula, not a certificate for black-box quadrature.
    """
    eps = np.finfo(np.float64).eps
    if type(family) is LogLogisticLSS:
        # With u = S(z), z = scale * ((1 - u) / u)^(1/shape): an incomplete beta integral.
        scale, shape = theta.T
        a, b = gap, 1.0 / shape
        above = special.expit(-shape * np.log(endpoint / scale))
        value = scale * b * special.beta(a, b) * special.betainc(a, b, above)
        error = value * (128 * eps * (1.0 + np.abs(shape * np.log(endpoint / scale))))
    elif type(family) in (GeneralizedParetoLSS, LomaxLSS):
        psi, xi = theta.T
        if type(family) is LomaxLSS:
            psi, xi = psi / xi, 1.0 / xi
        # Remove response units before multiplying by a tiny shape: xi*B can
        # underflow although the dimensionless xi*(B/psi) is representable.
        log_base = np.log1p(xi * (endpoint / psi))
        # Divide the small log1p first: 2/xi can overflow near the exponential
        # limit even though the log tail and score remain representable.
        log_tail = np.log(psi) - np.log(2.0 - xi) + (xi - 2.0) * (log_base / xi)
        value = np.exp(log_tail)
        error = value * (32 * eps * (1.0 + np.abs(log_tail) + np.abs(np.log(psi))))
    elif type(family) is GB2LSS:
        value = GB2Law(family.parametrisation == "mean").squared_survival(endpoint, theta)
        error = 1e-9 * value  # Quadrature error of squared_survival is below 1e-11.
    else:
        location = (
            generalized_gamma_location_of_mean(theta[:, 0], theta[:, 1], theta[:, 2])
            if family.parametrisation == "mean"
            else theta[:, 0]
        )
        value, error = np.empty(len(theta)), np.empty(len(theta))
        for row, (mu, sigma, q) in enumerate(zip(location, theta[:, 1], theta[:, 2], strict=True)):
            k = 1.0 / (q * q)
            log_b = np.log(endpoint[row])
            log_z = np.log(k) + abs(q) / sigma * (mu - log_b)
            z = np.exp(log_z)
            if not np.isfinite(z) or z > 1.0:
                raise ValueError(
                    "numeric CRPS generalized-gamma tail is unresolved (requires z<=1)"
                )
            h = k * gap[row]
            log_denominator = np.log(gap[row]) - np.log(sigma) - np.log(abs(q))
            log_u = log_b + 2.0 * k * log_z - log_denominator - 2.0 * special.gammaln(k + 1.0)
            u = np.exp(log_u)
            terms = np.ones(17)
            for j in range(1, len(terms)):
                terms[j] = -terms[j - 1] * z / j * ((k + j - 1) / (k + j))
            degrees = np.arange(len(terms))
            summands = np.outer(terms, terms) * (h / (h + degrees[:, None] + degrees[None, :]))
            remainder = z**17 / float(special.factorial(17, exact=True))
            arithmetic = (
                128
                * eps
                * (
                    1.0
                    + abs(log_b)
                    + abs(2 * k * log_z)
                    + abs(log_denominator)
                    + abs(2 * special.gammaln(k + 1))
                )
            )
            value[row] = u * np.sum(summands)
            error[row] = u * (2 * remainder + remainder**2 + arithmetic * np.sum(np.abs(summands)))
    if np.any(~np.isfinite(value) | (value <= 0) | ~np.isfinite(error)):
        raise ValueError("numeric CRPS finite tail is outside the representable numerical range")
    return value, error


def _quantile_panels(
    family: Any,
    response: NDArray,
    theta: NDArray,
    edges: NDArray,
    order: int,
    threshold: float | None,
) -> NDArray[np.float64]:
    """Each row's quantile score over its panels, blocks of rows at a time on the worker pool."""
    if len(theta) > _PANEL_ROWS:

        def block(start: int, stop: int) -> NDArray[np.float64]:
            rows = slice(start, stop)
            law = family
            if isinstance(family, _PriorWeightedRowLaw):
                law = _PriorWeightedRowLaw(family._family, family._weights[rows])
            # Every worker has a block already, so the law's kernels start no threads.
            with parallel_config(n_jobs=1):
                return _quantile_panels(
                    law, response[rows], theta[rows], edges[rows], order, threshold
                )

        return np.concatenate(pooled_row_blocks(block, len(theta), _PANEL_ROWS))
    nodes, node_weights = np.polynomial.legendre.leggauss(order)
    total = np.zeros(len(theta), dtype=np.float64)
    for panel in range(edges.shape[1] - 1):
        half = 0.5 * (edges[:, panel + 1] - edges[:, panel])
        centre = 0.5 * (edges[:, panel + 1] + edges[:, panel])
        for node, node_weight in zip(nodes, node_weights, strict=True):
            abscissa = centre + half * node
            probability = special.ndtr(abscissa)
            quantile = _score_values(family.quantile(probability, theta), len(theta), "quantiles")
            if threshold is not None:
                quantile = np.maximum(quantile, threshold)
            # Evaluate 1-Phi(t) without cancellation in the upper panels.
            residual = np.where(response < quantile, special.ndtr(-abscissa), -probability)
            integrand = residual * (quantile - response) * _standard_normal_pdf(abscissa)
            total += (2.0 * half * node_weight) * integrand
    return _score_values(total, len(theta), "panel integrals")


def _bounded_crps(
    family: Any, response: NDArray, theta: NDArray, start: float, lower: float, upper: float
) -> NDArray[np.float64]:
    """Return threshold-weighted CRPS on ``[lower, upper]`` above ``start`` via tanh-sinh quadrature.

    Integrates ``(F(z) - 1{y <= z})^2`` over sub-intervals split at ``response`` and at
    the ``_CRPS_CUTS`` quantiles of the interior law, resolving both endpoint power-law
    singularities and narrow distributions concentrated in a small sub-interval.
    """
    steps = np.linspace(-3.2, 3.2, _CRPS_NODES)
    inner = 0.5 * math.pi * np.sinh(steps)
    share = special.expit(2.0 * inner)
    weight = 0.5 * math.pi * np.cosh(steps) * 0.5 / np.cosh(inner) ** 2 * (steps[1] - steps[0])
    low, n = min(max(start, lower), upper), len(response)
    base, top = (
        read(np.full(n, end), theta)
        for read, end in ((family.cdf, lower), (family.cdf_left_limit, upper))
    )
    levels = np.clip(base + (top - base) * np.array(_CRPS_CUTS)[:, None], 1e-300, 1.0 - 2.0**-53)
    cuts = [response, *(family.quantile(level, theta) for level in levels)]
    edges = np.sort(np.clip([np.full(n, low), *cuts, np.full(n, upper)], low, upper), axis=0)
    # Outside the support F is 0 or 1, so the score there is the response's distance from it.
    total = np.maximum(response - max(start, upper), 0.0)
    total += np.maximum(lower - np.maximum(response, start), 0.0)
    for left, right in itertools.pairwise(edges):
        for at, mass in zip(share, weight, strict=True):
            chance = np.asarray(family.cdf(left + (right - left) * at, theta))
            total += mass * (right - left) * (chance - (left >= response)) ** 2
    return total


def crps_numeric(
    family: Any,
    y: NDArray,
    theta: NDArray,
    *,
    n_nodes: int = 64,
    threshold: float | None = None,
) -> NDArray[np.float64]:
    """Integrate CRPS, optionally with CDF weight ``1{z > threshold}``.

    Response and quantiles are clamped to a finite threshold; ``-inf`` is the
    unweighted path and ``+inf`` scores zero. Probit panels split at ``F(y)``
    and ``F(threshold)``, with up to three doublings of ``n_nodes`` as a
    convergence diagnostic (not a rigorous enclosure). Omitted tails are
    bounded from finite predictive variance or explicit GPD, Lomax, log-logistic and
    negative-Q GG formulas; tail and panel budgets are 1/4 and 1/2 of ``sqrt(eps)`` times
    ``max(IQR, distance from the clamped median, current score)``.

    A law without an established tail bound raises ``NotImplementedError``;
    an unresolved evaluation raises ``ValueError``. Negative-Q GG has infinite
    CRPS when ``sigma * abs(Q) >= 2``, Lomax and log-logistic when
    ``shape <= 1/2``, and ``GB2LSS`` when its upper tail index is at most
    ``1/2``. Hurdle and zero-inflated laws are scored from their base law.
    """
    if not isinstance(family, DistributionFunctionFamily):
        raise NotImplementedError(
            "the numeric CRPS needs a family with a cdf and a quantile function; this one has neither"
        )
    law = family._family if isinstance(family, _PriorWeightedRowLaw) else family
    if getattr(law, "count_response", False):
        raise NotImplementedError(
            f"Numeric quantile-score integration does not support count laws such as "
            f"{type(law).__name__}. Use scores(..., method='auto') or "
            "superglm.distributional.crps_closed_form() for the closed form, or "
            "superglm.crps_by_threshold() to score by threshold."
        )
    order = int(n_nodes)
    if order < 1:
        raise ValueError("n_nodes must be a positive Gauss-Legendre order")
    response, parameters = _validated_scoring_inputs(y, theta)
    if threshold is not None and np.isnan(threshold):
        raise ValueError("threshold must not be NaN")
    if threshold == -np.inf:
        threshold = None
    n = len(parameters)
    # Calling the actual law validates natural parameters (and the mean-form
    # GG domain), including for +infinity thresholds. Responses outside the
    # predictive support are legitimate here; likelihood validation is not.
    cdf_y = _score_values(family.cdf(response, parameters), n, "CDF")
    if threshold == np.inf:
        return np.zeros(n)

    # Delegate to families that integrate their own CRPS for heavy tails.
    if (own := getattr(family, "crps", None)) is not None:
        return own(response, parameters, threshold)

    gap = np.full(n, 2.0)
    corrected = np.full(n, type(family) is GeneralizedParetoLSS)
    if isinstance(family, _ZeroFamily):
        return _zero_part_crps(family, response, parameters, order, threshold)
    if type(family) in (GeneralizedGammaLSS, GB2LSS, LogLogisticLSS, LomaxLSS):
        heavy: Any = True
        if type(family) is GeneralizedGammaLSS:
            q = parameters[:, 2]
            if np.any((q != 0) & (np.abs(q) < 1e-8)):
                raise ValueError(
                    "numeric CRPS tail is unresolved for the near-zero-Q approximation"
                )
            gap, heavy = _generalized_gamma_tail_gap(parameters), q < 0
        elif type(family) is GB2LSS:
            gap = 2.0 - 1.0 / upper_index(*parameters[:, 1:].T)
        else:
            gap = 2.0 - 1.0 / parameters[:, 1]
        divergent = gap <= 0
        if np.any(divergent):
            scores = np.full(n, np.inf)
            if np.any(~divergent):
                scores[~divergent] = crps_numeric(
                    family,
                    response[~divergent],
                    parameters[~divergent],
                    n_nodes=order,
                    threshold=threshold,
                )
            return scores
        # Infinite second moment, not infinite CRPS.
        corrected = heavy & (gap <= 1.5)

    support = getattr(law, "response_support", None)
    if support is not None and support.upper is not None and support.lower is not None:
        start = -np.inf if threshold is None else threshold
        ends = support.lower, support.upper
        return _score_values(_bounded_crps(family, response, parameters, start, *ends), n, "scores")

    # Numeric overflow is an explicit refusal, never a replacement infinity.
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            return _finite_crps_numeric(
                family, response, parameters, cdf_y, corrected, gap, order, threshold
            )
        except FloatingPointError as exc:
            raise ValueError(
                "numeric CRPS finite evaluation is unresolved in the numerical range"
            ) from exc


def _finite_crps_numeric(
    family: Any,
    response: NDArray,
    parameters: NDArray,
    cdf_y: NDArray,
    corrected: NDArray,
    gap: NDArray,
    order: int,
    threshold: float | None,
) -> NDArray[np.float64]:
    n = len(parameters)
    upper = np.where(corrected, _CORRECTED_TAIL_LIMIT, _TAIL_LIMIT)
    delta_l = float(special.ndtr(-_TAIL_LIMIT))
    delta_u = 1.0 - special.ndtr(upper)
    quantiles = [
        _score_values(family.quantile(np.full(n, p), parameters), n, "quantiles")
        for p in (0.25, 0.5, 0.75, delta_l)
    ]
    q25, median, q75, a = quantiles
    b = _score_values(family.quantile(1.0 - delta_u, parameters), n, "quantiles")
    if np.any((a > q25) | (q25 > median) | (median > q75) | (q75 > b)):
        raise ValueError("numeric CRPS quantiles are not ordered; numerical evaluation unresolved")
    response_scale = q75 - q25
    interior = [_panel_boundary(cdf_y, upper)]
    law = family._family if isinstance(family, _PriorWeightedRowLaw) else family
    if isinstance(law, AtomFamily):
        # The quantile is zero up to the zero mass and bends there, so that
        # probability (of the unit or prior-weighted law, as the quantile) is a panel edge.
        # Below power 1.5 it also rises like (u - zero mass)^(1/alpha), alpha > 1, which
        # fixed-order panels may leave unresolved: that refusal stands, the closed form scores them.
        zero_mass = _score_values(family.cdf(np.zeros(n), parameters), n, "CDF")
        interior.append(_panel_boundary(zero_mass, upper))
    lower_cdf_bound = np.zeros(n)
    upper_cdf_bound = np.zeros(n)
    ordinary = ~corrected
    if np.any(ordinary):
        # Wrappers retain all row weights, so never slice their theta here.
        variance = _variance_for_score(
            family, parameters if np.all(ordinary) else parameters[ordinary]
        )
        root_variance = np.sqrt(variance)
        lower_cdf_bound[ordinary] = root_variance * np.sqrt(delta_l**3 / (1.0 - delta_l))
        upper_cdf_bound[ordinary] = root_variance * np.sqrt(
            delta_u[ordinary] ** 3 / (1.0 - delta_u[ordinary])
        )
    lower_cdf_bound[corrected] = np.maximum(a[corrected], 0.0) * delta_l**2
    if threshold is not None:
        cdf_t = _score_values(family.cdf(np.full(n, threshold), parameters), n, "CDF")
        interior.append(_panel_boundary(cdf_t, upper))
        lower_cdf_bound[a <= threshold] = 0.0
        a, b = np.maximum(a, threshold), np.maximum(b, threshold)
        response, median = np.maximum(response, threshold), np.maximum(median, threshold)
    edges = np.column_stack(
        (np.full(n, -_TAIL_LIMIT), np.sort(np.column_stack(interior), axis=1), upper)
    )
    correction = np.zeros(n)
    # These omission bounds remain valid when y lies outside [A,B], including
    # below-support responses and endpoints at the clamp's atom.
    tail_error = (
        lower_cdf_bound
        + delta_l**2 * np.abs(response - a)
        + 2 * delta_l * np.maximum(a - response, 0)
    )
    tail_error[ordinary] += (
        upper_cdf_bound[ordinary]
        + delta_u[ordinary] ** 2 * np.abs(b[ordinary] - response[ordinary])
        + 2 * delta_u[ordinary] * np.maximum(response[ordinary] - b[ordinary], 0)
    )
    if np.any(corrected):
        if np.any(response[corrected] > b[corrected]):
            raise ValueError(
                "numeric CRPS tail is unresolved for a response beyond the upper endpoint"
            )
        tail, error = _positive_score_tail(
            family, parameters[corrected], b[corrected], gap[corrected]
        )
        # R(B) alone is NOT the omitted quantile integral. This endpoint term
        # is essential even when the mean is infinite. Clamped B=t is an atom;
        # y<=t then makes the endpoint term zero and R(t) is the entire score.
        correction[corrected] = tail + delta_u[corrected] ** 2 * (
            b[corrected] - response[corrected]
        )
        tail_error[corrected] += error

    previous = _quantile_panels(family, response, parameters, edges, order, threshold)
    for _ in range(3):
        order *= 2
        current = _quantile_panels(family, response, parameters, edges, order, threshold)
        total = current + correction
        scale = np.maximum.reduce((response_scale, np.abs(response - median), total))
        target = _NUMERIC_RTOL * scale
        if not np.all(np.isfinite(total)) or np.any(tail_error > 0.25 * target):
            raise ValueError(
                "numeric CRPS omitted-tail bound is unresolved at the numerical tolerance"
            )
        if np.all(np.abs(current - previous) <= 0.5 * target):
            return total
        previous = current
    raise ValueError("numeric CRPS finite-panel quadrature is unresolved after bounded refinement")


# --------------------------------------------------------------------------
# Model-facing scores
# --------------------------------------------------------------------------


class _ScoringRows(NamedTuple):
    """Retained call rows with predictive-law and aggregation weights separated."""

    frame: EagerFrame
    response: NDArray[np.float64]
    offsets: Mapping[str, NDArray[np.float64]]
    resolved: ResolvedLikelihoodWeights
    positions: NDArray[np.intp]
    n_observations: int
    aggregation_mass: NDArray[np.float64]
    prior_law: NDArray[np.float64] | None
    bounds: ResponseBounds | None = None


class _PriorWeightedRowLaw:
    """Bind a family's prior-weighted CDF and quantile to retained row weights."""

    def __init__(
        self, family: PriorWeightedDistributionFunctionFamily, weights: NDArray[np.float64]
    ) -> None:
        self._family = family
        self._weights = weights

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray:
        return self._family.cdf_prior_weighted(y, theta, self._weights)

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray:
        return self._family.quantile_prior_weighted(p, theta, self._weights)


def _scoring_rows(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    sample_weight: NDArray | None,
    offsets: Mapping[str, NDArray] | None,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
) -> _ScoringRows:
    """Resolve one scoring call and omit zero-weight rows before any prediction.

    ``truncation`` and ``censored`` resolve as the fit resolves them: shape-checked on
    the call's rows, then taken at the retained positions and checked against
    the retained responses.
    """
    frame = as_eager_frame(X)
    n_observations = len(frame)
    vector = bool(response_spec(fitted.family).shape)
    if vector:
        response = unvalidated_response(
            y,
            family=fitted.family,
            n_rows=n_observations,
            input_index=getattr(frame.native, "index", None),
        )
        if truncation is not None or censored is not None:
            raise UnsupportedLikelihoodContractError(
                "vector responses do not support scalar censoring or truncation"
            )
    else:
        response = np.asarray(y, dtype=np.float64)
        if response.ndim == 0:
            response = np.full(n_observations, float(response), dtype=np.float64)
        if response.shape != (n_observations,):
            raise ValueError("a score needs one response value per row of X")

    retained_offset_templates = fitted.fit_state.predictor_templates
    shaped_bounds = unvalidated_bound_arrays(truncation, censored, n_observations)
    resolved = resolve_likelihood_weights(
        sample_weight,
        n_observations=n_observations,
        contract=fitted.fit_state.weight_contract,
    )
    positions = np.asarray(resolved.input_positions, dtype=np.intp)
    retained_frame = as_eager_frame(frame.take_rows(positions))
    # Emit the same blank-row warning as ``predict``; spliced components warn themselves.
    warn_blanks(retained_frame, designs_of(getattr(fitted, "compiled_predictors", ())))
    retained_response = np.array(response[positions], copy=True)
    if not vector and not np.all(np.isfinite(retained_response)):
        raise ValueError("scoring responses must be finite")
    bounds = resolve_response_bounds(
        retained_response,
        None if shaped_bounds is None else tuple(a[positions] for a in shaped_bounds),
        positions,
    )
    if bounds is not None:
        # The family reads the bounds on its support, as the fit does, and
        # refuses them if it cannot take them; bounds left with no effect are none.
        bounds = plan_observation(
            fitted.family.bind_likelihood(retained_response, resolved, bounded_observation(bounds))
        ).bounds
    retained_offsets = prediction_offsets(
        retained_offset_templates,
        frame,
        offsets,
        positions=positions,
    )
    semantics = resolved.provenance.contract.semantics
    aggregation_mass = (
        np.ones(len(positions), dtype=np.float64)
        if semantics == "prior"
        else np.asarray(resolved.values, dtype=np.float64)
    )
    prior_law = (
        np.asarray(resolved.values, dtype=np.float64)
        if semantics == "prior" and not resolved.provenance.all_unit
        else None
    )
    return _ScoringRows(
        frame=retained_frame,
        response=retained_response,
        offsets=retained_offsets,
        resolved=resolved,
        positions=positions,
        n_observations=n_observations,
        aggregation_mass=aggregation_mass,
        prior_law=prior_law,
        bounds=bounds,
    )


def _row_law(fitted: Any, rows: _ScoringRows) -> DistributionFunctionFamily:
    """Return the retained rows' unit or prior-weighted predictive law."""
    family = fitted.family
    if not isinstance(family, DistributionFunctionFamily):
        raise NotImplementedError(
            "a proper distribution score needs a family with a cdf and a quantile function; "
            "this one has neither"
        )
    if rows.prior_law is None:
        return family
    if not isinstance(family, PriorWeightedDistributionFunctionFamily):
        # Let the family state its own likelihood-contract refusal when it has
        # one.  LogNormalLS, for example, explains why its non-unit prior law
        # does not exist rather than being reduced to a generic score error.
        fitted.family.bind_likelihood(
            rows.response, rows.resolved, bounded_observation(rows.bounds)
        )
        raise UnsupportedLikelihoodContractError(
            f"{family_label(family)} has no prior-weighted distribution function, so "
            "non-unit prior weights cannot be scored"
        )
    return _PriorWeightedRowLaw(family, rows.prior_law)


def _closed_form_scores(
    family: Any,
    response: NDArray[np.float64],
    theta: NDArray[np.float64],
    prior_law: NDArray[np.float64] | None,
) -> NDArray[np.float64] | None:
    """The catalogued closed-form CRPS of the rows' unit or prior-weighted law, if any.

    Prediction validated the raw parameters; prior-law scales may legitimately
    fall below the fitted family's raw parameter floor, so they are not revalidated.
    """
    name = type(family).__name__
    formula = _CLOSED_FORMS.get(name)
    if formula is None:
        return None
    if prior_law is None:
        return formula(family, response, theta)
    parameters = np.array(theta, dtype=np.float64, copy=True)
    if name == "NegativeBinomialLS":
        # The prior law is that of C / w with the count C ~ NB2(w mean, w size), and a
        # CRPS scales with its variable: CRPS(C / w, y) = CRPS(C, w y) / w.
        parameters *= prior_law[:, None]
        return formula(family, prior_law * response, parameters) / prior_law
    if name not in {"GaussianLS", "GammaLS", "StudentTLSS", "TweedieLSS"}:
        return None
    # A Tweedie prior weight is the dispersion phi / w, the others scale by 1 / sqrt(w).
    parameters[:, 1] /= prior_law if name == "TweedieLSS" else np.sqrt(prior_law)
    return formula(family, response, parameters)


def _retained_log_score(fitted: Any, rows: _ScoringRows) -> NDArray[np.float64]:
    """Return compressed likelihood contributions on retained physical rows."""
    observation = bounded_observation(rows.bounds)
    plan = fitted.family.bind_likelihood(rows.response, rows.resolved, observation)
    theta = np.asarray(
        fitted._predict_parameters_resolved(rows.frame, rows.offsets), dtype=np.float64
    )
    evaluation = fitted.family.evaluate_natural(rows.response, theta, plan, derivative_order=0)
    scores = -np.asarray(evaluation.reported_log_likelihood, dtype=np.float64)
    if evaluation.valid is not None:
        invalid = ~np.asarray(evaluation.valid, dtype=bool)
        if np.any(invalid):
            raise ValueError(
                "log score needs a finite and representable likelihood evaluation; "
                f"invalid original rows {rows.positions[invalid].tolist()}"
            )
    return scores


def _class_shares(fitted: Any, rows: _ScoringRows) -> tuple[NDArray, NDArray, NDArray]:
    """Return fitted class probabilities, observed shares (``NaN`` on zero-count rows) and row count totals."""
    plan = fitted.family.bind_likelihood(rows.response, rows.resolved, bounded_observation(None))
    theta = fitted._predict_parameters_resolved(rows.frame, rows.offsets)
    total = plan.exact_response.sum(axis=1)
    with np.errstate(invalid="ignore"):
        return fitted.family.default_prediction(theta), plan.exact_response / total[:, None], total


def _retained_brier(fitted: Any, rows: _ScoringRows) -> NDArray[np.float64]:
    """Return the multiclass Brier score (Brier, 1950) on ``[0, 2]`` for each retained row.

    Aggregated count rows return the mean Brier score across their individual observations;
    zero-count rows return ``NaN``.
    """
    chance, share, _ = _class_shares(fitted, rows)
    return ((chance - share) ** 2 + share * (1.0 - share)).sum(axis=1)


def class_calibration(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    **kwargs: Any,
) -> dict[Hashable, MeanReliability]:
    """Return :func:`~superglm.mean_reliability` per class, comparing observed class shares to fitted probabilities.

    Each row is weighted by its count total (1 for a single label) times its resolved weight.
    Consistency bands redraw binomial counts of size equal to the row count total, multiplied
    by the weight under frequency semantics.
    """
    from superglm.evaluation.reliability import mean_reliability

    rows = _scoring_rows(fitted, X, y, sample_weight=sample_weight, offsets=offsets)
    chance, share, total = _class_shares(fitted, rows)
    weight = total * rows.resolved.values
    repeated = rows.resolved.provenance.contract.semantics == "frequency"
    size = np.maximum(weight if repeated else total, 1.0).astype(np.int64)
    return {
        label: mean_reliability(
            chance[:, c],
            y=share[:, c],
            sample_weight=weight,
            sampler=lambda rng, p=chance[:, c]: rng.binomial(size, p) / size,
            **kwargs,
        )
        for c, label in enumerate(fitted.family.classes)
    }


def _retained_crps(
    fitted: Any,
    rows: _ScoringRows,
    *,
    method: CrpsMethod,
    n_nodes: int,
    threshold: float | None = None,
    theta: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Return the unaggregated CRPS of each retained row's predictive law.

    ``theta`` is the rows' predicted parameters where the caller already has them.
    """
    if rows.bounds is not None:
        raise NotImplementedError(
            "the CRPS family of scores is for complete rows; some rows are truncated or "
            "censored, and only the log score supports them (use which=('log',) in "
            "score_table)"
        )
    from superglm.evaluation._law import _refuse_lss_outside_support

    _refuse_lss_outside_support(fitted.family, rows)
    if theta is None:
        theta = np.asarray(
            fitted._predict_parameters_resolved(rows.frame, rows.offsets), dtype=np.float64
        )
    if threshold is None and method != "numeric":
        closed = _closed_form_scores(fitted.family, rows.response, theta, rows.prior_law)
        if closed is not None:
            return closed
    row_law = _row_law(fitted, rows)
    if threshold is not None:
        return crps_numeric(
            row_law,
            rows.response,
            theta,
            n_nodes=n_nodes,
            threshold=threshold,
        )
    if method == "closed":
        raise NotImplementedError(
            f"{family_label(fitted.family)} has no catalogued prior-weighted closed-form CRPS"
        )
    return crps_numeric(row_law, rows.response, theta, n_nodes=n_nodes)


def _aligned_contributions(
    rows: _ScoringRows, retained_scores: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Restore retained compressed contributions to the input row positions."""
    values = np.asarray(retained_scores, dtype=np.float64)
    if values.shape != rows.aggregation_mass.shape:
        raise ValueError("a retained score must provide one value per retained row")
    scores = np.full(rows.n_observations, np.nan, dtype=np.float64)
    scores[rows.positions] = rows.aggregation_mass * values
    return scores


def log_score(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
) -> NDArray[np.float64]:
    """Return ``-log f(y | theta_hat)`` per row under the fit's weight contract.

    Weights are read exactly as the fit reads them: ``"prior"`` semantics scale
    a row's dispersion, ``"frequency"`` semantics replicate it, and a zero weight
    drops the row from the likelihood altogether.  Dropped rows score ``nan``
    rather than silently disappearing, so the result always aligns with ``X``.

    ``truncation`` and ``censored`` are read as ``SuperLSS.fit`` reads them: a
    truncated row scores its density over the probability of its window and a
    censored row the negative log probability of its observed interval.
    """
    rows = _scoring_rows(
        fitted,
        X,
        y,
        sample_weight=sample_weight,
        offsets=offsets,
        truncation=truncation,
        censored=censored,
    )
    scores = np.full(rows.n_observations, np.nan, dtype=np.float64)
    # The likelihood already reports count × unit log score under frequency
    # semantics, so restoring it directly is essential: multiplying by the
    # aggregation mass here would square the replication count.
    scores[rows.positions] = _retained_log_score(fitted, rows)
    return scores


def crps(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    method: CrpsMethod = "auto",
    n_nodes: int = 64,
) -> NDArray[np.float64]:
    """Return the CRPS per row of ``X``.

    ``method="auto"`` takes a catalogued closed form for the row law when one is
    available and the quantile-score integral otherwise; ``"closed"`` refuses
    rather than falling back, and ``"numeric"`` forces the integral (which is
    how the tests hold the two routes against each other).  Prior weights alter
    the row law; frequency weights multiply the unit-law score by their literal
    replication count.  Zero-weight rows are returned as ``nan``.
    """
    require_scalar_response(fitted.family, "CRPS")
    if method not in ("auto", "closed", "numeric"):
        raise ValueError("method must be 'auto', 'closed' or 'numeric'")
    rows = _scoring_rows(
        fitted,
        X,
        y,
        sample_weight=sample_weight,
        offsets=offsets,
    )
    return _aligned_contributions(
        rows,
        _retained_crps(fitted, rows, method=method, n_nodes=n_nodes),
    )


def threshold_weighted_crps(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    threshold: float,
    *,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    n_nodes: int = 64,
) -> NDArray[np.float64]:
    """Return the tail-weighted CRPS with the indicator weight ``1{z > threshold}``.

    Gneiting and Ranjan (2011).  The weight is a modelling choice made before the
    data are seen; ``threshold=-inf`` recovers the unweighted CRPS exactly.
    Prior weights select the prior-weighted predictive law, while frequency
    weights compress the repeated unit-law score into its source row.
    """
    require_scalar_response(fitted.family, "threshold-weighted CRPS")
    rows = _scoring_rows(
        fitted,
        X,
        y,
        sample_weight=sample_weight,
        offsets=offsets,
    )
    return _aligned_contributions(
        rows,
        _retained_crps(
            fitted,
            rows,
            method="numeric",
            n_nodes=n_nodes,
            threshold=float(threshold),
        ),
    )


def score_table(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    which: Sequence[str] = ("log", "crps"),
    thresholds: Sequence[float] = (),
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    method: CrpsMethod = "auto",
    n_nodes: int = 64,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
) -> pd.DataFrame:
    """Score every row into one frame under the fitted model's weight contract.

    Columns follow ``which`` in ``("log", "brier", "crps")`` order (``"brier"`` is
    supported for class families only), followed by one ``twcrps_<threshold>`` column
    per entry of ``thresholds``.  A frequency row
    contains its compressed ``count × unit_score`` contribution; a zero-weight
    row is ``nan`` in every column.  With truncated or censored rows only the log
    score is defined: asking for a CRPS column, which the default ``which`` does,
    raises rather than dropping it.
    """
    names = tuple(which)
    if not names:
        raise ValueError("score_table needs at least one score name")
    known = ("log", "crps", "brier") if isinstance(fitted.family, ClassFamily) else ("log", "crps")
    unknown = tuple(name for name in names if name not in known)
    if unknown:
        raise ValueError(f"unknown score name: {', '.join(unknown)}")
    if "crps" in names:
        require_scalar_response(fitted.family, "CRPS")
    thresholds = tuple(thresholds)
    if thresholds:
        require_scalar_response(fitted.family, "threshold-weighted CRPS")
    thresholds = tuple(float(value) for value in thresholds)
    threshold_names = [f"twcrps_{value:g}" for value in thresholds]
    if len(threshold_names) != len(set(threshold_names)):
        raise ValueError("thresholds produce duplicate score column names")

    rows = _scoring_rows(
        fitted,
        X,
        y,
        sample_weight=sample_weight,
        offsets=offsets,
        truncation=truncation,
        censored=censored,
    )
    if rows.bounds is None and ("crps" in names or thresholds):
        from superglm.evaluation._law import _refuse_lss_outside_support

        _refuse_lss_outside_support(fitted.family, rows)
    columns: dict[str, NDArray[np.float64]] = {}
    if "log" in names:
        log_values = np.full(rows.n_observations, np.nan, dtype=np.float64)
        log_values[rows.positions] = _retained_log_score(fitted, rows)
        columns["log"] = log_values
    if "brier" in names:
        columns["brier"] = _aligned_contributions(rows, _retained_brier(fitted, rows))
    if "crps" in names:
        if method not in ("auto", "closed", "numeric"):
            raise ValueError("method must be 'auto', 'closed' or 'numeric'")
        columns["crps"] = _aligned_contributions(
            rows,
            _retained_crps(fitted, rows, method=method, n_nodes=n_nodes),
        )
    for threshold in thresholds:
        value = float(threshold)
        columns[f"twcrps_{value:g}"] = _aligned_contributions(
            rows,
            _retained_crps(
                fitted,
                rows,
                method="numeric",
                n_nodes=n_nodes,
                threshold=value,
            ),
        )
    return pd.DataFrame(columns, index=row_index(X, rows.n_observations))


__all__ = [
    "crps",
    "crps_closed_form",
    "crps_numeric",
    "has_closed_form_crps",
    "log_score",
    "score_table",
    "threshold_weighted_crps",
]
