"""Calibration tables for a fitted distributional model.

* **Interval coverage:** realised coverage of the central predictive interval
  per level, overall and by decile of each predicted parameter (Gneiting,
  Balabdaoui and Raftery 2007, *JRSS B* 69(2)).
* **Tail exceedance:** expected ``sum P(Y > t)`` against the realised count,
  with the Poisson-binomial standard error and the binary log score.
* **Quantile calibration:** realised exceedance rate of each predicted
  ``p``-quantile against ``1 - p``.
* **Actual versus expected:** :func:`actual_expected_check`, a ratio of sums
  ``sum w y / sum w mu_hat`` per bin (see
  :func:`~superglm.distributional.checks._aggregate.grouped_ratio`).
* **Reliability:** :func:`reliability_curve`, the CORP diagram with
  consistency bands (Dimitriadis, Gneiting and Jordan 2021, *PNAS* 118(8)),
  via PAV isotonic regression (Ayer et al. 1955; de Leeuw, Hornik and Mair 2009).

When the family has an atom, coverage and quantile calibration read the
randomised PIT ``u ~ U(F(y-), F(y))`` (Dunn and Smyth 1996), which stays
uniform under the model; on the response every interval touching the atom
would count it as covered. Weights follow the fit's contract: prior weights
enter each row's law (a family without a weighted law refuses), frequency
weights replicate rows.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import isotonic_regression

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._utils import score_bins
from superglm.distributional._common import json_number, readonly
from superglm.distributional.checks._aggregate import grouped_ratio

# One binning rule for the whole suite: an actual-versus-expected table and a
# binned residual check must cut a covariate the same way or they cannot be read
# side by side.
from superglm.distributional.checks.binned import _Binning, _covariate_bins
from superglm.distributional.family import (
    AtomFamily,
    DefaultPredictionFamily,
    DistributionFunctionFamily,
    PriorWeightedDistributionFunctionFamily,
    PriorWeightedVarianceFamily,
    ResponseWindowFamily,
    VarianceFamily,
)

# The response and offset shapes are checked before zero-weight rows are
# selected away, exactly as the fit and the residuals check them.
from superglm.distributional.model import (
    _unvalidated_response_shape,
)
from superglm.distributional.offsets import take_prediction_replacements
from superglm.distributional.posterior import _predictive_variance
from superglm.distributional.residuals import (
    ResidualSet,
    _log_windows,
    _residual_rng,
    _sample_residuals,
    _validate_residual_evaluation,
    compute_residuals,
)
from superglm.distributional.response import require_scalar_response
from superglm.distributional.surfaces import (
    SCHEMA_VERSION,
    _json_frame,
    _json_vector,
)
from superglm.distributional.weights import resolve_likelihood_weights
from superglm.evaluation._bregman import BregmanScore
from superglm.evaluation.reliability import corp_decomposition

#: Groups a decile table cuts rows into.
_DECILES = 10
#: Percentiles of the resampling distribution reported as a band.
_BAND_PERCENTILES = (0.025, 0.975)
#: A probability is pulled inside this closed interval before a log score.
_LOG_SCORE_FLOOR = 1.0e-15
#: Default grid for quantile calibration.
_QUANTILE_GRID = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
#: Default interval levels for coverage.
_LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)
#: Default responses drawn per row where a predictive variance is simulated.
_VARIANCE_DRAWS = 200

#: Which law interval coverage and quantile calibration were read on.
CalibrationLaw = Literal["response", "randomised_pit"]


# --------------------------------------------------------------------------- #
# Payloads
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ActualExpected:
    """Realised and predicted totals per bin or level of one covariate.

    ``actual`` is ``sum w y``, ``expected`` is ``sum w mu_hat`` and ``ratio`` is
    the first over the second -- a ratio of sums, so a bin's number is total
    cost over total expected cost and a one-day policy does not get the say of a
    one-year one.  ``ratio_se`` divides the standard deviation of the realised
    total by the predicted total; ``variance_law`` names where each row's
    variance came from:

    ``"family"``
        the family's own ``variance(theta)``, and the row law is the unit law.
    ``"family_prior_weighted"``
        the family's own ``variance_prior_weighted(theta, weights)``, evaluated
        on each row's prior-weighted law.
    ``"family_unit_law"``
        the family's ``variance(theta)`` while the rows carry non-unit prior
        weights, so the number is the unit-weight variance.
    ``"prior_weighted_draws"``
        plug-in predictive draws on the row's own prior-weighted law.
    ``"draws"``
        plug-in predictive draws on the unit law, which is the row's own law.
    ``"unit_law_draws"``
        plug-in predictive draws on the unit law while the rows carry non-unit
        prior weights, because the family cannot express its weighted law.
    """

    covariate: str
    edges: NDArray[np.float64] | None
    levels: tuple[str, ...] | None
    centers: NDArray[np.float64]
    n: NDArray[np.int64]
    weight: NDArray[np.float64]
    actual: NDArray[np.float64]
    expected: NDArray[np.float64]
    ratio: NDArray[np.float64]
    ratio_se: NDArray[np.float64]
    variance_law: str
    weight_semantics: str
    kind: str = "actual_expected"
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "covariate": str(self.covariate),
            "edges": None if self.edges is None else _json_vector(self.edges),
            "levels": None if self.levels is None else [str(level) for level in self.levels],
            "centers": _json_vector(self.centers),
            "n": _json_vector(self.n),
            "weight": _json_vector(self.weight),
            "actual": _json_vector(self.actual),
            "expected": _json_vector(self.expected),
            "ratio": _json_vector(self.ratio),
            "ratio_se": _json_vector(self.ratio_se),
            "variance_law": str(self.variance_law),
            "weight_semantics": str(self.weight_semantics),
        }


@dataclass(frozen=True)
class ReliabilityCurve:
    """The CORP reliability diagram of one binary forecast.

    ``x`` holds the unique forecast probabilities in increasing order and
    ``calibrated`` the isotonic (PAV) estimate of the conditional event
    probability at each of them, with ``count`` rows behind each value.
    ``lower`` and ``upper`` are the 95 % pointwise consistency band: the
    resampled diagram under the assumption that the original forecast is
    calibrated, so a curve leaving the band is evidence of miscalibration.
    ``brier`` is the mean Brier score and ``mcb``, ``dsc`` and ``unc`` its
    CORP parts, ``brier = mcb - dsc + unc`` (Dimitriadis, Gneiting and Jordan
    2021, Theorem 1): miscalibration a recalibration would remove,
    discrimination, and the uncertainty of the events themselves.
    """

    x: NDArray[np.float64]
    calibrated: NDArray[np.float64]
    count: NDArray[np.int64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    n_boot: int
    seed: int
    brier: float = float("nan")
    mcb: float = float("nan")
    dsc: float = float("nan")
    unc: float = float("nan")
    kind: str = "reliability"
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "x": _json_vector(self.x),
            "calibrated": _json_vector(self.calibrated),
            "count": _json_vector(self.count),
            "lower": _json_vector(self.lower),
            "upper": _json_vector(self.upper),
            "n_boot": int(self.n_boot),
            "seed": int(self.seed),
            "brier": json_number(self.brier),
            "mcb": json_number(self.mcb),
            "dsc": json_number(self.dsc),
            "unc": json_number(self.unc),
        }


@dataclass(frozen=True)
class CalibrationPayload:
    """Interval coverage, tail exceedance, quantile calibration and reliability.

    ``calibration_law`` names the law the ``coverage`` and ``quantiles`` tables
    were read on: ``"response"`` (exact without a point mass) or
    ``"randomised_pit"`` (the randomised PIT of ``residuals``, for a family
    with an atom). ``tails`` and :class:`ActualExpected` compare totals and are
    the same under either. Randomised tables count sampled occurrences (capped
    at 100,000); ``n_rows`` counts retained physical input rows.
    """

    coverage: pd.DataFrame
    tails: pd.DataFrame
    quantiles: pd.DataFrame
    reliability: Mapping[float, ReliabilityCurve]
    levels: tuple[float, ...]
    thresholds: tuple[float, ...]
    quantile_grid: tuple[float, ...]
    n_rows: int
    weight_semantics: str
    calibration_law: CalibrationLaw
    seed: int
    kind: str = "calibration"
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "coverage": _json_frame(self.coverage),
            "tails": _json_frame(self.tails),
            "quantiles": _json_frame(self.quantiles),
            "reliability": {
                str(float(threshold)): curve.to_json()
                for threshold, curve in self.reliability.items()
            },
            "levels": [float(value) for value in self.levels],
            "thresholds": [float(value) for value in self.thresholds],
            "quantile_grid": [float(value) for value in self.quantile_grid],
            "n_rows": int(self.n_rows),
            "weight_semantics": str(self.weight_semantics),
            "calibration_law": str(self.calibration_law),
            "seed": int(self.seed),
        }


# --------------------------------------------------------------------------- #
# Isotonic regression and the CORP reliability diagram
# --------------------------------------------------------------------------- #


def _pava(values: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the weighted isotonic (non-decreasing) least-squares fit of ``values``.

    SciPy's pool adjacent violators (:func:`scipy.optimize.isotonic_regression`; Ayer et al.
    1955; de Leeuw, Hornik and Mair 2009).
    """
    return np.asarray(isotonic_regression(values, weights=weights).x, dtype=np.float64)


def _validated_events(probability: NDArray, event: NDArray) -> tuple[NDArray, NDArray]:
    forecast = np.asarray(probability, dtype=np.float64)
    if forecast.ndim != 1 or len(forecast) < 1:
        raise ValueError("a reliability curve needs at least one row")
    outcome = np.asarray(event, dtype=np.float64)
    if outcome.shape != forecast.shape:
        raise ValueError("a reliability curve needs one event per forecast probability")
    if not np.all(np.isfinite(forecast)) or np.any(forecast < 0.0) or np.any(forecast > 1.0):
        raise ValueError("forecast probabilities must be finite and inside [0, 1]")
    if not np.all((outcome == 0.0) | (outcome == 1.0)):
        raise ValueError("events must be zero or one")
    return forecast, outcome


def reliability_curve(
    probability: NDArray,
    event: NDArray,
    *,
    n_boot: int = 200,
    seed: int = 42,
) -> ReliabilityCurve:
    """Return the CORP reliability diagram of a binary forecast.

    The conditional event probability is the isotonic (PAV) regression of the
    events on the forecasts (Dimitriadis, Gneiting and Jordan 2021). The
    consistency band is the 2.5th–97.5th percentiles of ``n_boot`` diagrams
    resampled from events drawn at the forecast probabilities.
    """
    boot = int(n_boot)
    if boot < 1:
        raise ValueError("n_boot must be at least one resample")
    forecast, outcome = _validated_events(probability, event)

    order = np.argsort(forecast, kind="stable")
    sorted_forecast = forecast[order]
    unique, starts, counts = np.unique(sorted_forecast, return_index=True, return_counts=True)
    mass = counts.astype(np.float64)
    observed = np.add.reduceat(outcome[order], starts) / mass
    calibrated = _pava(observed, mass)

    generator = _residual_rng(seed, 5)
    resampled = np.empty((boot, len(unique)), dtype=np.float64)
    draws = (generator.uniform(size=(boot, len(forecast))) < sorted_forecast).astype(np.float64)
    pooled = np.add.reduceat(draws, starts, axis=1) / mass
    for index in range(boot):
        resampled[index] = _pava(pooled[index], mass)
    lower, upper = np.quantile(resampled, _BAND_PERCENTILES, axis=0)
    parts = corp_decomposition(
        forecast,
        outcome,
        np.ones(len(forecast)),
        np.repeat(calibrated, counts)[np.argsort(order, kind="stable")],
        BregmanScore(0.0),
    )

    return ReliabilityCurve(
        x=readonly(unique.astype(np.float64)),
        calibrated=readonly(calibrated),
        count=readonly(counts.astype(np.int64)),
        lower=readonly(lower),
        upper=readonly(upper),
        n_boot=boot,
        seed=int(seed),
        brier=parts.mean_score,
        mcb=parts.mcb,
        dsc=parts.dsc,
        unc=parts.unc,
    )


# --------------------------------------------------------------------------- #
# Rows, weights and the row law
# --------------------------------------------------------------------------- #


class _Rows(NamedTuple):
    """The retained rows of a call, with the two kinds of weight kept apart."""

    frame: EagerFrame
    response: NDArray[np.float64]
    offsets: Mapping[str, NDArray] | None
    weights: NDArray[np.float64]
    prior_law: NDArray[np.float64] | None
    semantics: str
    positions: NDArray[np.intp]


def _retained_rows(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    sample_weight: NDArray | None,
    offsets: Mapping[str, NDArray] | None,
) -> _Rows:
    """Resolve weights and drop the zero-weight rows, as the fit itself does."""
    frame = as_eager_frame(X)
    n_observations = len(frame)
    response = _unvalidated_response_shape(y, n_observations)
    contract = fitted.fit_state.weight_contract
    resolved = resolve_likelihood_weights(
        sample_weight, n_observations=n_observations, contract=contract
    )
    positions = np.asarray(resolved.input_positions, dtype=np.intp)
    resolved_offsets = take_prediction_replacements(
        fitted.fit_state.predictor_templates, frame, offsets, positions
    )
    if len(positions) != n_observations:
        frame = as_eager_frame(frame.take_rows(positions))
        response = response[positions]
    weights = np.asarray(resolved.values, dtype=np.float64)
    if not np.all(np.isfinite(response)):
        raise ValueError("retained diagnostic responses must be finite")
    prior = contract.semantics == "prior"
    return _Rows(
        frame=frame,
        response=np.asarray(response, dtype=np.float64),
        offsets=resolved_offsets,
        weights=weights,
        prior_law=None if not prior or resolved.provenance.all_unit else weights,
        semantics=contract.semantics,
        positions=positions,
    )


def _row_law(family: Any, prior_law: NDArray | None) -> tuple[Any, Any]:
    """Return the ``(cdf, quantile)`` pair of the rows' own law.

    Under non-unit prior weights the weight is part of the distribution, so the
    prior-weighted pair is the only correct one; a family without it refuses
    rather than reading the unit-weight functions.
    """
    if not isinstance(family, DistributionFunctionFamily):
        raise NotImplementedError(
            "calibration needs a family with a distribution function; this one has none"
        )
    if prior_law is None:
        return family.cdf, family.quantile
    if not isinstance(family, PriorWeightedDistributionFunctionFamily):
        raise NotImplementedError(
            f"{type(family).__name__} has no prior-weighted distribution function, so the row "
            "law under non-unit prior weights is unavailable; fit with unit weights, declare "
            "frequency semantics, or implement PriorWeightedDistributionFunctionFamily"
        )

    def weighted_cdf(y: NDArray, theta: NDArray) -> NDArray:
        return family.cdf_prior_weighted(y, theta, prior_law)

    def weighted_quantile(p: NDArray, theta: NDArray) -> NDArray:
        return family.quantile_prior_weighted(p, theta, prior_law)

    return weighted_cdf, weighted_quantile


def _exceedance(
    family: Any,
    cdf: Callable[[NDArray, NDArray], NDArray],
    threshold: float,
    theta: NDArray,
    prior_law: NDArray | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``P(Y > t)`` per row, the chance of the tail table's event ``y > t``, and the logs of it
    and of ``P(Y <= t)``.

    A family with a window probability reads them in logs, each row's smaller one from its own
    window, ``(t, inf]`` or ``(-inf, t]``, and the other from it: one minus a distribution
    function rounds to zero once the chance falls below float64's spacing at one, ``2**-53``.
    A row whose window the family refuses, whatever rows share the call (``_log_windows``), and
    every row of a family without one, read the distribution function ``F(t)``: ``1 - F(t)``
    and the logs of it and of ``F(t)``.
    """
    n_rows = len(theta)
    t = np.full(n_rows, threshold)
    log_above = np.full(n_rows, np.nan)
    log_below = np.full(n_rows, np.nan)
    if isinstance(family, ResponseWindowFamily):
        log_above = _log_windows(family, t, np.full(n_rows, np.inf), theta, prior_law)
        with np.errstate(divide="ignore"):
            log_below = np.log(-np.expm1(log_above))
        likely = np.flatnonzero(log_above > -math.log(2.0))
        if likely.size:
            law = None if prior_law is None else prior_law[likely]
            log_below[likely] = _log_windows(
                family, np.full(likely.size, -np.inf), t[likely], theta[likely], law
            )
    with np.errstate(under="ignore"):
        chance = np.exp(log_above)
    refused = np.isnan(log_above) | np.isnan(log_below)
    if np.any(refused):
        below = np.asarray(cdf(t, theta), dtype=np.float64)[refused]
        chance[refused] = 1.0 - below
        with np.errstate(divide="ignore"):
            log_above[refused], log_below[refused] = np.log(chance[refused]), np.log(below)
    return chance, log_above, log_below


def _log_sums(codes: NDArray[np.intp], logs: NDArray, width: int) -> NDArray[np.float64]:
    """``log sum exp(logs)`` over each group of ``codes``, ``-inf`` for a group whose every term
    is zero: each group's terms are scaled by its largest, so none underflows before the sum."""
    largest = np.full(width, -np.inf)
    np.maximum.at(largest, codes, logs)
    shift = np.where(np.isfinite(largest), largest, 0.0)
    with np.errstate(divide="ignore", under="ignore"):
        return shift + np.log(np.bincount(codes, np.exp(logs - shift[codes]), minlength=width))


def _validated_probability(name: str, value: float) -> float:
    number = float(value)
    if not 0.0 < number < 1.0:
        raise ValueError(f"{name} must lie strictly inside (0, 1)")
    return number


def _binomial_error(rate: NDArray[np.float64], exposure: NDArray[np.float64]) -> NDArray:
    error = np.full(len(rate), np.nan, dtype=np.float64)
    np.divide(rate * (1.0 - rate), exposure, out=error, where=exposure > 0.0)
    return np.sqrt(error)


def _effective_exposure(
    weights: NDArray[np.float64], codes: NDArray[np.intp], width: int
) -> NDArray[np.float64]:
    """Kish effective sample size ``(sum w)^2 / sum w^2`` per group, scaled per group."""
    group_max = np.zeros(width, dtype=np.float64)
    np.maximum.at(group_max, codes, weights)
    denom = group_max[codes]
    scaled = np.zeros_like(weights, dtype=np.float64)
    np.divide(weights, denom, out=scaled, where=denom > 0.0)
    sum_w = np.bincount(codes, weights=scaled, minlength=width)
    sum_w2 = np.bincount(codes, weights=scaled * scaled, minlength=width)
    out = np.zeros(width, dtype=np.float64)
    np.divide(sum_w * sum_w, sum_w2, out=out, where=sum_w2 > 0.0)
    return out


# --------------------------------------------------------------------------- #
# Actual versus expected
# --------------------------------------------------------------------------- #


def _row_variance(
    fitted: Any,
    rows: _Rows,
    theta: NDArray[np.float64],
    *,
    n_draws: int,
    seed: int,
) -> tuple[NDArray[np.float64], str]:
    """Return each row's predictive variance and the law it was read from.

    Under non-unit prior weights: the family's weighted variance, then
    simulation on the weighted law, then the unit-weight variance (reported).
    """
    family = fitted.family
    prior_law = rows.prior_law
    if prior_law is not None:
        if isinstance(family, PriorWeightedVarianceFamily):
            weighted = family.variance_prior_weighted(theta, prior_law)
            return np.asarray(weighted, dtype=np.float64), "family_prior_weighted"
        if isinstance(family, PriorWeightedDistributionFunctionFamily):
            law = "prior_weighted_draws"
        elif isinstance(family, VarianceFamily):
            return np.asarray(family.variance(theta), dtype=np.float64), "family_unit_law"
        else:
            law = "unit_law_draws"
            prior_law = None
    elif isinstance(family, VarianceFamily):
        return np.asarray(family.variance(theta), dtype=np.float64), "family"
    else:
        law = "draws"
    if n_draws < 2:
        raise ValueError("n_draws must be at least two to estimate variance by simulation")
    variance = _predictive_variance(
        fitted, rows.frame, n_draws, offsets=rows.offsets, seed=seed, weights=prior_law
    )
    return variance, law


def actual_expected_check(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    covariate: NDArray,
    *,
    name: str,
    sample_weight: NDArray | None = None,
    n_bins: int = 20,
    offsets: Mapping[str, NDArray] | None = None,
    n_draws: int = _VARIANCE_DRAWS,
    seed: int = 42,
) -> ActualExpected:
    """Return realised against predicted totals per bin or level of ``covariate``.

    ``covariate`` gives one value per row of ``X``. Each group's ratio is
    ``sum w y`` over ``sum w mu_hat``. The standard error is the realised
    total's under the fitted law (``sum w^2 Var(Y)`` under prior weights,
    ``sum w Var(Y)`` under frequency weights) over ``|expected|``, so
    ``|ratio - 1| <= 3 ratio_se`` means within three standard deviations.
    """
    family = fitted.family
    require_scalar_response(family, "actual_expected")
    if not isinstance(family, DefaultPredictionFamily):
        raise NotImplementedError(
            "an actual-versus-expected table needs a family that names a default prediction; "
            "this one has none"
        )
    grouped = np.asarray(covariate)
    if grouped.ndim != 1 or len(grouped) != len(as_eager_frame(X)):
        raise ValueError("covariate must give one value per row of X")

    rows = _retained_rows(fitted, X, y, sample_weight=sample_weight, offsets=offsets)
    binning = _covariate_bins(grouped[rows.positions], n_bins)
    # A row with no value of a parameter is refused by name: its bin's ratio would read it.
    theta = np.asarray(
        fitted.parameters_from_eta(fitted.predict_eta(rows.frame, offsets=rows.offsets)),
        dtype=np.float64,
    )
    variance = functools.partial(
        _row_variance, fitted, rows, theta, n_draws=int(n_draws), seed=int(seed)
    )
    return _actual_expected(fitted, rows, theta, binning, name=name, variance=variance)


def _actual_expected(
    fitted: Any,
    rows: _Rows,
    theta: NDArray[np.float64],
    binning: _Binning,
    *,
    name: str,
    variance: Callable[[], tuple[NDArray[np.float64], str]],
) -> ActualExpected:
    """:func:`actual_expected_check` of the retained ``rows`` at their parameters ``theta``,
    grouped by ``binning``. ``variance`` returns each row's predictive variance and its law, as
    :func:`_row_variance` does; it is asked once the group sums are formed, so a caller building
    several tables of the same rows can compute it once."""
    width = binning.n_groups
    mean = np.asarray(fitted.family.default_prediction(theta), dtype=np.float64)
    weights = rows.weights

    actual, exposure, _ = grouped_ratio(
        weights * rows.response, weights, binning.codes, n_groups=width
    )
    _, expected, ratio = grouped_ratio(
        weights * rows.response, weights * mean, binning.codes, n_groups=width
    )

    row_variance, variance_law = variance()
    if not np.all(np.isfinite(row_variance) & (row_variance >= 0.0)):
        raise ValueError(
            "actual-versus-expected standard errors require finite nonnegative predictive variance"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        if rows.semantics == "frequency":
            total_variance = np.bincount(
                binning.codes, weights=weights * row_variance, minlength=width
            )
            if not np.all(np.isfinite(total_variance)):
                raise ValueError(
                    "actual-versus-expected standard errors require finite representable aggregate variance"
                )
            total_sd = np.sqrt(total_variance)
        else:
            # Scale weights per group by exact powers of two before squaring so
            # extreme prior/case weight scales never underflow to 0 or overflow to inf.
            largest = np.zeros(width, dtype=np.float64)
            np.maximum.at(largest, binning.codes, weights)
            power = np.where(largest > 0.0, np.frexp(largest)[1] - 1, 0)
            scaled_w = np.ldexp(weights, -power[binning.codes])
            scaled_var = np.bincount(
                binning.codes, weights=scaled_w * scaled_w * row_variance, minlength=width
            )
            total_sd = np.ldexp(np.sqrt(scaled_var), power)
            if not np.all(np.isfinite(total_sd)):
                raise ValueError(
                    "actual-versus-expected standard errors require finite representable aggregate variance"
                )
    error = np.full(width, np.nan, dtype=np.float64)
    magnitude = np.abs(expected)
    np.divide(total_sd, magnitude, out=error, where=magnitude > 0.0)

    return ActualExpected(
        covariate=str(name),
        edges=None if binning.edges is None else readonly(binning.edges),
        levels=binning.levels,
        centers=readonly(binning.centers),
        n=readonly(np.bincount(binning.codes, minlength=width).astype(np.int64)),
        weight=readonly(exposure),
        actual=readonly(actual),
        expected=readonly(expected),
        ratio=readonly(ratio),
        ratio_se=readonly(error),
        variance_law=variance_law,
        weight_semantics=rows.semantics,
    )


# --------------------------------------------------------------------------- #
# Calibration tables
# --------------------------------------------------------------------------- #


class _Grouping(NamedTuple):
    """One group code per row beside the label of every group."""

    labels: tuple[str, ...]
    codes: NDArray[np.intp]


def _overall(rows: int) -> _Grouping:
    return _Grouping(("all",), np.zeros(rows, dtype=np.intp))


def _decile_grouping(values: NDArray, name: str) -> _Grouping:
    """The filled equal-count deciles of ``values``; rows of one value share a decile."""
    deciles = score_bins(values, np.ones(len(values)), _DECILES)
    filled, codes = np.unique(deciles, return_inverse=True)
    return _Grouping(
        tuple(f"{name}:decile {index + 1}" for index in filled.tolist()),
        codes.astype(np.intp),
    )


def calibration_payload(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    residuals: ResidualSet | None = None,
    levels: Sequence[float] = _LEVELS,
    thresholds: Sequence[float] = (),
    quantile_grid: Sequence[float] = _QUANTILE_GRID,
    by_parameter_deciles: bool = True,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    seed: int = 42,
) -> CalibrationPayload:
    """Return the coverage, tail, quantile-calibration and reliability tables.

    ``by_parameter_deciles`` adds one row per decile of each predicted
    parameter to the coverage table and per decile of the predicted
    exceedance probability to the tail table. Rows sharing a predicted value
    share a decile, so tied values give uneven deciles, and a decile left empty
    has no row. Passed ``residuals`` are reused after checking they match this
    model, sample and weights. Coverage and quantile calibration read the
    randomised PIT when the family declares an atom (or the residuals are
    randomised), else the response; ``calibration_law`` records which.
    """
    asked_levels = tuple(_validated_probability("level", value) for value in levels)
    asked_grid = tuple(_validated_probability("p", value) for value in quantile_grid)
    asked_thresholds = tuple(float(value) for value in thresholds)
    if any(np.isnan(value) for value in asked_thresholds):
        # No row lies above NaN or below it, so its table would count nothing.
        raise ValueError("calibration thresholds must not be NaN")

    require_scalar_response(fitted.family, "calibration")
    rows = _retained_rows(fitted, X, y, sample_weight=sample_weight, offsets=offsets)
    family = fitted.family
    cdf, quantile = _row_law(family, rows.prior_law)
    if residuals is None:
        residuals = compute_residuals(
            fitted, X, y, sample_weight=sample_weight, offsets=offsets, seed=seed
        )
    elif not isinstance(residuals, ResidualSet):
        raise TypeError("residuals must be a ResidualSet")
    else:
        _validate_residual_evaluation(
            residuals, fitted, X, y, sample_weight=sample_weight, offsets=offsets
        )
    theta = residuals.theta
    response = rows.response
    # A family that declares a point mass reads coverage and quantile
    # exceedance on the randomised PIT; the declared atom decides, not the sample.
    randomised = isinstance(family, AtomFamily) or residuals.randomised_rows > 0
    law: CalibrationLaw = "randomised_pit" if randomised else "response"
    sample = _sample_residuals(residuals, seed=seed)
    transform = sample.pit if randomised else residuals.pit
    # Response-only totals use the row weights. Under frequency weights,
    # randomised coverage and quantiles count independent sampled occurrences
    # (weight 1 each); under case weights, each physical row is retained once
    # with its case weight and SEs use the physical-row variance sum w^2 p(1-p).
    weights = residuals.weights
    n_rows = len(response)
    case_weighted = rows.semantics == "case"
    calibration_weights = (
        weights[sample.rows]
        if (randomised and case_weighted)
        else (np.ones(len(sample.rows)) if randomised else weights)
    )
    calibration_theta = theta[sample.rows] if randomised else theta
    calibration_n = len(calibration_weights)

    groupings = [_overall(calibration_n)]
    if by_parameter_deciles:
        groupings.extend(
            _decile_grouping(calibration_theta[:, index], spec.name)
            for index, spec in enumerate(family.parameters)
        )

    coverage: dict[str, list[Any]] = {
        key: [] for key in ("level", "group", "n", "weight", "realised", "se")
    }
    for level in asked_levels:
        margin = 0.5 * (1.0 - level)
        if randomised:
            covered = ((transform >= margin) & (transform <= 1.0 - margin)).astype(np.float64)
        else:
            lower = np.asarray(quantile(np.full(n_rows, margin), theta), dtype=np.float64)
            upper = np.asarray(quantile(np.full(n_rows, 1.0 - margin), theta), dtype=np.float64)
            covered = ((response >= lower) & (response <= upper)).astype(np.float64)
        for grouping in groupings:
            width = len(grouping.labels)
            _, exposure, realised = grouped_ratio(
                calibration_weights * covered, calibration_weights, grouping.codes, n_groups=width
            )
            counts = np.bincount(grouping.codes, minlength=width).astype(np.int64)
            se_exposure = (
                _effective_exposure(calibration_weights, grouping.codes, width)
                if case_weighted
                else exposure
            )
            error = _binomial_error(realised, se_exposure)
            coverage["level"].extend([level] * width)
            coverage["group"].extend(grouping.labels)
            coverage["n"].extend(int(value) for value in counts)
            coverage["weight"].extend(float(value) for value in exposure)
            coverage["realised"].extend(float(value) for value in realised)
            coverage["se"].extend(float(value) for value in error)

    tails: dict[str, list[Any]] = {
        key: []
        for key in ("threshold", "group", "n", "weight", "expected", "realised", "se", "log_score")
    }
    reliability: dict[float, ReliabilityCurve] = {}
    replication = sample.rows
    for threshold in asked_thresholds:
        exceedance, log_above, log_below = _exceedance(
            family, cdf, threshold, theta, rows.prior_law
        )
        with np.errstate(divide="ignore"):
            log_weight_factor = 2.0 * np.log(weights) if case_weighted else np.log(weights)
            log_variance = log_weight_factor + log_above + log_below
        event = (response > threshold).astype(np.float64)
        clipped = np.clip(exceedance, _LOG_SCORE_FLOOR, 1.0 - _LOG_SCORE_FLOOR)
        score = -(event * np.log(clipped) + (1.0 - event) * np.log1p(-clipped))
        tail_groupings = [_overall(n_rows)]
        if by_parameter_deciles:
            tail_groupings.append(_decile_grouping(exceedance, "exceedance"))
        for grouping in tail_groupings:
            width = len(grouping.labels)
            realised, expected, _ = grouped_ratio(
                weights * event, weights * exceedance, grouping.codes, n_groups=width
            )
            _, exposure, mean_score = grouped_ratio(
                weights * score, weights, grouping.codes, n_groups=width
            )
            counts = np.bincount(grouping.codes, minlength=width).astype(np.int64)
            # Each row's variance is ``w^2 p q`` under case weights and ``w p q`` under
            # frequency weights (unit weights under prior), summed and rooted in logs so
            # an SE float64 holds is not lost to the variance's own underflow.
            error = np.exp(0.5 * _log_sums(grouping.codes, log_variance, width))
            tails["threshold"].extend([threshold] * width)
            tails["group"].extend(grouping.labels)
            tails["n"].extend(int(value) for value in counts)
            tails["weight"].extend(float(value) for value in exposure)
            tails["expected"].extend(float(value) for value in expected)
            tails["realised"].extend(float(value) for value in realised)
            tails["se"].extend(float(value) for value in error)
            tails["log_score"].extend(float(value) for value in mean_score)
        reliability[threshold] = reliability_curve(
            exceedance[replication], event[replication], seed=seed
        )

    quantiles: dict[str, list[Any]] = {
        key: [] for key in ("p", "n", "weight", "expected", "realised_exceedance", "se")
    }
    codes = np.zeros(calibration_n, dtype=np.intp)
    quantile_se_exposure = (
        _effective_exposure(calibration_weights, codes, 1) if case_weighted else None
    )
    for probability in asked_grid:
        if randomised:
            exceeded = (transform > probability).astype(np.float64)
        else:
            predicted = np.asarray(quantile(np.full(n_rows, probability), theta), dtype=np.float64)
            exceeded = (response > predicted).astype(np.float64)
        _, exposure, realised = grouped_ratio(
            calibration_weights * exceeded, calibration_weights, codes, n_groups=1
        )
        se_exposure = exposure if quantile_se_exposure is None else quantile_se_exposure
        quantiles["p"].append(probability)
        quantiles["n"].append(calibration_n)
        quantiles["weight"].append(float(exposure[0]))
        quantiles["expected"].append(1.0 - probability)
        quantiles["realised_exceedance"].append(float(realised[0]))
        quantiles["se"].append(float(_binomial_error(realised, se_exposure)[0]))

    return CalibrationPayload(
        coverage=pd.DataFrame(coverage),
        tails=pd.DataFrame(tails),
        quantiles=pd.DataFrame(quantiles),
        reliability=MappingProxyType(reliability),
        levels=asked_levels,
        thresholds=asked_thresholds,
        quantile_grid=asked_grid,
        n_rows=n_rows,
        weight_semantics=rows.semantics,
        calibration_law=law,
        seed=int(seed),
    )


__all__ = [
    "ActualExpected",
    "CalibrationLaw",
    "CalibrationPayload",
    "ReliabilityCurve",
    "VarianceFamily",
    "actual_expected_check",
    "calibration_payload",
    "reliability_curve",
]
