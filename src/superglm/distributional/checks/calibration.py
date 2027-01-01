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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import isotonic_regression

from superglm._count_lattice import refuse_broken_counts
from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._roundoff import TINY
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
    family_label,
    no_mean,
    point_masses,
)

# The response and offset shapes are checked before zero-weight rows are
# selected away, exactly as the fit and the residuals check them.
from superglm.distributional.model import (
    _unvalidated_response_shape,
)
from superglm.distributional.offsets import prediction_offsets, take_prediction_replacements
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
from superglm.evaluation._law import row_amounts
from superglm.evaluation._tail import row_chance_above
from superglm.evaluation.reliability import corp_decomposition

#: Groups a decile table cuts rows into.
_DECILES = 10
#: Percentiles of the resampling distribution reported as a band.
_BAND_PERCENTILES = (0.025, 0.975)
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
    ``"event"``
        used only with ``above=``: ``p * (1 - p)`` from each row's exceedance
        probability ``p`` under its own law.

    ``ratio_se`` reflects outcome variability given the fitted model, not
    parameter estimation error. ``above`` is ``None`` for totals; otherwise the
    table counts rows whose outcome strictly exceeds the threshold (``actual``)
    against the sum of their exceedance probabilities (``expected``), and
    ``above`` records that scalar threshold or ``"per_row"``. Each row counts
    once under prior weights and ``weight`` times under frequency weights;
    ``edges``, ``levels``, ``centers``, ``n`` and ``weight`` match the totals
    table.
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
    above: float | str | None = None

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
            **({} if self.above is None else {"above": self.above}),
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
            f"{family_label(family)} has no prior-weighted distribution function, so the row "
            "law under non-unit prior weights is unavailable; fit with unit weights, declare "
            "frequency semantics, or implement PriorWeightedDistributionFunctionFamily"
        )

    def weighted_cdf(y: NDArray, theta: NDArray) -> NDArray:
        return family.cdf_prior_weighted(y, theta, prior_law)

    def weighted_quantile(p: NDArray, theta: NDArray) -> NDArray:
        return family.quantile_prior_weighted(p, theta, prior_law)

    return weighted_cdf, weighted_quantile


def _log_zero(fitted: Any, rows: _Rows, theta: NDArray) -> NDArray[np.float64]:
    """The log chance that each retained row's occurrences are all zero, ``-inf`` for a law
    without a mass there, and NaN on every row where a ratio is not read as a gamma: some
    outcome can be negative, so a total can be, or the rows' law cannot be read at zero."""
    family = fitted.family
    support = getattr(family, "response_support", None)
    if support is not None and (support.lower is None or support.lower < 0.0):
        return np.full(len(theta), np.nan)
    zero = np.zeros(len(theta))
    try:
        cdf, _ = _row_law(family, rows.prior_law)
        at_zero = np.asarray(cdf(zero, theta), dtype=np.float64)
        below = at_zero
        if isinstance(family, AtomFamily):
            below = np.asarray(family.cdf_left_limit(zero, theta, weights=rows.prior_law))
    except (NotImplementedError, ValueError):
        return np.full(len(theta), np.nan)
    if not np.all(below == 0.0):
        return np.full(len(theta), np.nan)
    with np.errstate(divide="ignore"):
        logs = np.log(at_zero)
    return rows.weights * logs if rows.semantics == "frequency" else logs


def _count_weights(family: Any, rows: _Rows) -> NDArray[np.float64] | None:
    """Return per-row count weights after validating count outcomes, or ``None`` for non-count families."""
    if not getattr(family, "count_response", False):
        return None
    weights = np.ones(len(rows.response)) if rows.prior_law is None else rows.prior_law
    refuse_broken_counts(rows.response, weights, rows.positions)
    return weights


def _exceedance(
    family: Any,
    cdf: Callable[[NDArray, NDArray], NDArray],
    threshold: float,
    theta: NDArray,
    prior_law: NDArray | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``P(Y > t)``, ``log P(Y > t)`` and ``log P(Y <= t)`` per row.

    Infinite thresholds are clipped to ``±1e300``, beyond any finite outcome.
    """
    t = np.full(len(theta), np.clip(threshold, -1e300, 1e300))
    below = cdf(t, theta)
    chance, log_above = row_chance_above(family, lambda *_: below, t, theta, prior_law)
    with np.errstate(divide="ignore"):
        log_below = np.log(below)
    # Below float64 normal range, cdf(t) loses precision or underflows; read log P(Y <= t) from the law.
    far = np.flatnonzero(below < TINY)
    if far.size and isinstance(family, ResponseWindowFamily):
        law = None if prior_law is None else prior_law[far]
        window = _log_windows(family, np.full(far.size, -np.inf), t[far], theta[far], law)
        log_below[far] = np.where(np.isnan(window), log_below[far], window)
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
    above: ArrayLike | None = None,
    n_draws: int = _VARIANCE_DRAWS,
    seed: int = 42,
) -> ActualExpected:
    """Return realised against predicted totals per bin or level of ``covariate``.

    ``covariate`` gives one value per row of ``X``. Each group's ratio is
    ``sum w y`` over ``sum w mu_hat``. The standard error is the realised
    total's under the fitted law (``sum w^2 Var(Y)`` under prior weights,
    ``sum w Var(Y)`` under frequency weights) over ``|expected|``, so
    ``|ratio - 1| <= 3 ratio_se`` means within three standard deviations.

    With ``above`` set to a scalar or one amount per row of ``X`` (aligned by
    position), counts rows whose outcome strictly exceeds the threshold against
    the sum of their exceedance probabilities under each row's law
    (:class:`ActualExpected`), using the same groups. An outcome equal to the
    threshold is not counted.
    """
    family = fitted.family
    require_scalar_response(family, "actual_expected")
    if above is None and not isinstance(family, DefaultPredictionFamily):
        raise NotImplementedError(
            f"{family_label(family)} {no_mean(family)}, so it has no actual-versus-expected "
            "table; pass above= to compare counts above a threshold"
        )
    grouped = np.asarray(covariate)
    if grouped.ndim != 1 or len(grouped) != len(as_eager_frame(X)):
        raise ValueError("covariate must give one value per row of X")

    rows = _retained_rows(fitted, X, y, sample_weight=sample_weight, offsets=offsets)
    counts = _count_weights(family, rows)
    binning = _covariate_bins(grouped[rows.positions], n_bins)
    new = prediction_offsets(fitted.fit_state.predictor_templates, rows.frame, rows.offsets)
    eta = fitted._predict_eta_resolved(fitted.prediction_coefficients, rows.frame, new)
    # A row with no value of a parameter is refused by name: its bin's ratio would read it.
    theta = np.asarray(fitted.parameters_from_eta(eta), dtype=np.float64)
    if above is not None:
        amounts, label = row_amounts(above, len(grouped), rows.positions, counts)
        return _rows_above(family, rows, theta, binning, amounts, name=name, above=label)
    variance = functools.partial(
        _row_variance, fitted, rows, theta, n_draws=int(n_draws), seed=int(seed)
    )
    mean = np.asarray(family.default_prediction(theta), dtype=np.float64)
    return _actual_expected(rows, mean, binning, name=name, variance=variance)


def _rows_above(
    family: Any,
    rows: _Rows,
    theta: NDArray[np.float64],
    binning: _Binning,
    amounts: NDArray[np.float64],
    *,
    name: str,
    above: float | str,
) -> ActualExpected:
    """Build the ``above=`` table from per-row exceedance indicators and probabilities.

    Prior weights enter each row's law so each row counts once; frequency weights
    replicate each row ``weight`` times.
    """
    cdf, _ = _row_law(family, rows.prior_law)
    # Clamp below at TINY so an observed exceedance with underflowed probability still yields a finite ratio and SE.
    chance = np.maximum(row_chance_above(family, cdf, amounts, theta, rows.prior_law)[0], TINY)
    events = rows._replace(
        response=(rows.response > amounts).astype(np.float64),
        weights=np.ones(len(amounts)) if rows.semantics == "prior" else rows.weights,
    )
    table = _actual_expected(
        events,
        chance,
        binning,
        name=name,
        variance=lambda: (chance * (1.0 - chance), "event"),
    )
    weight = np.bincount(binning.codes, weights=rows.weights, minlength=binning.n_groups)
    return replace(table, weight=readonly(weight), above=above)


def _actual_expected(
    rows: _Rows,
    mean: NDArray[np.float64],
    binning: _Binning,
    *,
    name: str,
    variance: Callable[[], tuple[NDArray[np.float64], str]],
) -> ActualExpected:
    """:func:`actual_expected_check` of the retained ``rows`` at their predicted ``mean``,
    grouped by ``binning``. ``variance`` returns each row's predictive variance and its law, as
    :func:`_row_variance` does; it is asked once the group sums are formed, so a caller building
    several tables of the same rows can compute it once."""
    width = binning.n_groups
    weights = rows.weights
    if endless := np.count_nonzero(~np.isfinite(mean)):
        # NEON: wording of the message.
        raise ValueError(
            f"{endless} of {len(mean)} rows have no finite predicted mean (the fitted tail is too "
            "heavy to have one), so there is no expected total to compare; calibration() and "
            "scores() compare whole distributions"
        )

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
    randomised = bool(point_masses(family)) or residuals.randomised_rows > 0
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
        score = -np.where(event, log_above, log_below)
        tail_groupings = [_overall(n_rows)]
        if by_parameter_deciles:
            tail_groupings.append(_decile_grouping(exceedance, "exceedance"))
        for grouping in tail_groupings:
            width = len(grouping.labels)
            realised, expected, _ = grouped_ratio(
                weights * event, weights * exceedance, grouping.codes, n_groups=width
            )
            exposure = np.bincount(grouping.codes, weights, minlength=width)
            # Infinite when an observed event had probability zero under the fitted law.
            mean_score = np.bincount(grouping.codes, weights * score, minlength=width) / exposure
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
