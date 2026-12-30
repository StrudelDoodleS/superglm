"""Story-telling surfaces for a fitted distributional model.

Built on :mod:`superglm.distributional.posterior`: :func:`risk_curves`
(centile curves with posterior bands; Rigby and Stasinopoulos 2005, *JRSS C*
54(3)), :func:`density_fan` (the conditional density along a sweep),
:func:`parameter_spread` (sharpness, Gneiting, Balabdaoui and Raftery 2007,
and tail spread within predicted-mean bins) and :func:`portfolio`
(simulated total loss). Grouped means are ratios of weighted sums
(:func:`superglm.distributional.checks._aggregate.grouped_ratio`).
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import os
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._utils import bin_rows, score_bins
from superglm._warn import _PACKAGE_PREFIX
from superglm.distributional._common import json_number, readonly
from superglm.distributional.checks._aggregate import _replicated_quantiles, grouped_ratio
from superglm.distributional.family import (
    DefaultPredictionFamily,
    DistributionFunctionFamily,
    family_label,
    no_mean,
    point_masses,
)
from superglm.distributional.offsets import offset_columns, take_prediction_replacements
from superglm.distributional.posterior import (
    CovarianceChoice,
    _prior_weight_law,
    posterior_bounds,
    posterior_draws,
    posterior_predictive,
    resolve_quantity,
)

# ``_required_columns`` is the one reader of which columns a compiled predictor
# needs; a sweep frame that restated the rule would drift from the design it is
# built to feed.
from superglm.distributional.prediction_design import _required_columns
from superglm.distributional.response import require_scalar_response
from superglm.distributional.terms import (
    _column_levels,
    _fitted_level_specs,
    _level_inputs,
    _numeric_range,
    _reference_value,
)
from superglm.distributional.weights import (
    LikelihoodWeightError,
    ResolvedLikelihoodWeights,
    WeightContract,
    resolve_likelihood_weights,
)
from superglm.features.missing import grouped
from superglm.terms import resolve_label

#: Payload schema version shared by the surface serializers.
SCHEMA_VERSION = 1
#: Bins in every sharpness histogram.
_HISTOGRAM_BINS = 30
#: Tail probability bounding the response grid of a density fan.
_DENSITY_TAIL = 0.001
#: Percentiles reported within a predicted-mean bin.
_SPREAD_PERCENTILES = (0.05, 0.95)
#: A differenced density below this multiple of its own scale is round-off.
_DENSITY_NEGATIVE_TOLERANCE = 1.0e-9


# --------------------------------------------------------------------------- #
# Plain-value helpers
# --------------------------------------------------------------------------- #


def _json_scalar(value: Any) -> float | int | bool | str | None:
    """Return one payload value as a JSON leaf; non-finite numbers become null."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, int | np.integer):
        return int(value)
    return json_number(value)


def _json_vector(values: Any) -> list[Any]:
    return [_json_scalar(value) for value in np.asarray(values).tolist()]


def _json_matrix(values: Any) -> list[list[Any]]:
    return [_json_vector(row) for row in np.asarray(values)]


def _json_frame(frame: pd.DataFrame) -> dict[str, list[Any]]:
    return {str(name): _json_vector(frame[name].to_numpy()) for name in frame.columns}


# --------------------------------------------------------------------------- #
# Payloads
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Histogram:
    """Counts over ``len(edges) - 1`` contiguous bins."""

    edges: NDArray[np.float64]
    counts: NDArray[np.int64]

    def to_json(self) -> dict[str, Any]:
        return {"edges": _json_vector(self.edges), "counts": _json_vector(self.counts)}


@dataclass(frozen=True)
class RiskCurves:
    """Predicted quantiles along one covariate with posterior bands.

    ``x`` is the plotting coordinate: the swept numeric values, or ``0 .. L-1``
    for the ``L`` levels named in ``levels``.  ``values`` is the plug-in
    quantile at the fitted coefficients and ``lower``/``upper`` the equal-tailed
    posterior band at ``level``, all shaped ``(len(quantiles), len(x))``.
    """

    covariate: str
    x: NDArray[np.float64]
    levels: tuple[str, ...] | None
    quantiles: tuple[float, ...]
    values: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    reference: Mapping[str, Any]
    level: float
    n_draws: int
    seed: int
    covariance: str
    kind: str = "risk_curves"
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "covariate": str(self.covariate),
            "x": _json_vector(self.x),
            "levels": None if self.levels is None else [str(level) for level in self.levels],
            "quantiles": [float(value) for value in self.quantiles],
            "values": _json_matrix(self.values),
            "lower": _json_matrix(self.lower),
            "upper": _json_matrix(self.upper),
            "reference": {str(key): _json_scalar(value) for key, value in self.reference.items()},
            "level": float(self.level),
            "n_draws": int(self.n_draws),
            "seed": int(self.seed),
            "covariance": str(self.covariance),
        }


@dataclass(frozen=True)
class DensityFan:
    """The conditional density on a response grid along one covariate sweep."""

    covariate: str
    x: NDArray[np.float64]
    levels: tuple[str, ...] | None
    y_grid: NDArray[np.float64]
    density: NDArray[np.float64]
    reference: Mapping[str, Any]
    kind: str = "density_fan"
    schema_version: int = SCHEMA_VERSION
    quantile_levels: tuple[float, ...] | None = None
    quantiles: NDArray[np.float64] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "covariate": str(self.covariate),
            "x": _json_vector(self.x),
            "levels": None if self.levels is None else [str(level) for level in self.levels],
            "y_grid": _json_vector(self.y_grid),
            "density": _json_matrix(self.density),
            "reference": {str(key): _json_scalar(value) for key, value in self.reference.items()},
            "quantile_levels": None
            if self.quantile_levels is None
            else [float(level) for level in self.quantile_levels],
            "quantiles": None if self.quantiles is None else _json_matrix(self.quantiles),
        }


@dataclass(frozen=True)
class Spread:
    """Sharpness of the fitted parameters and tail spread within predicted-mean bins."""

    parameters: Mapping[str, Histogram]
    tail_quantile: Histogram
    tail_p: float
    identically_predicted: pd.DataFrame
    threshold: float
    by: str
    n_bins: int
    kind: str = "spread"
    schema_version: int = SCHEMA_VERSION

    @property
    def identically_priced(self) -> pd.DataFrame:
        """Deprecated name of :attr:`identically_predicted`, the same table."""
        _warn_renamed()
        return self.identically_predicted

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A Spread pickled before the rename stores the table as ``identically_priced``.
        if "identically_priced" in state:
            state = dict(state)
            state["identically_predicted"] = state.pop("identically_priced")
        self.__dict__.update(state)

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "parameters": {
                str(name): histogram.to_json() for name, histogram in self.parameters.items()
            },
            "tail_quantile": self.tail_quantile.to_json(),
            "tail_p": float(self.tail_p),
            "identically_predicted": _json_frame(self.identically_predicted),
            # The pre-rename key, kept so a reader of saved payloads still finds it.
            "identically_priced": _json_frame(self.identically_predicted),
            "threshold": float(self.threshold),
            "by": str(self.by),
            "n_bins": int(self.n_bins),
        }


_UNSET: Any = object()
# The warning lands on the user's line, past superglm and a replace() call's own frames.
# Each module's prefix stops at its stem: under CPython's C warnings module a prefix equal
# to the whole filename does not match it.
_RENAME_SKIP = (
    _PACKAGE_PREFIX,
    *(os.path.splitext(module.__file__)[0] for module in (dataclasses, copy)),
)


def _warn_renamed() -> None:
    warnings.warn(
        "Spread.identically_priced is deprecated; use Spread.identically_predicted, "
        "the same table.",
        DeprecationWarning,
        skip_file_prefixes=_RENAME_SKIP,
    )


_dataclass_init = Spread.__init__


@functools.wraps(_dataclass_init)
def _spread_init(self: Spread, *args: Any, identically_priced: Any = _UNSET, **kwargs: Any) -> None:
    # ``identically_priced=`` is the deprecated keyword for ``identically_predicted``. Given,
    # it is the table, also beside the copied one dataclasses.replace passes.
    if identically_priced is not _UNSET:
        _warn_renamed()
        kwargs["identically_predicted"] = identically_priced
    _dataclass_init(self, *args, **kwargs)


Spread.__init__ = _spread_init  # ty: ignore[invalid-assignment]


@dataclass(frozen=True)
class Portfolio:
    """Simulated total loss for a book of rows, overall and per segment.

    With ``parameter_uncertainty=True``, ``held_rows`` maps each affected
    parameter name to the number of rows kept at their fitted value in every
    draw: for a held mean, the simulated total does not carry the risk of those
    rows; for a held scalar size, draws omit that parameter's uncertainty while
    still drawing the mean and responses. ``held_rows`` is empty when
    ``parameter_uncertainty=False`` (every parameter stays at its fitted value).
    """

    quantiles: tuple[float, ...]
    total_quantiles: Mapping[float, float]
    total_mean: float
    total_sd: float
    total_draws: NDArray[np.float64] | None
    by_segment: pd.DataFrame | None
    by: str | None
    n_draws: int
    seed: int
    parameter_uncertainty: bool
    kind: str = "portfolio"
    schema_version: int = SCHEMA_VERSION
    held_rows: Mapping[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "quantiles": [float(value) for value in self.quantiles],
            "total_quantiles": [float(self.total_quantiles[value]) for value in self.quantiles],
            "total_mean": json_number(self.total_mean),
            "total_sd": json_number(self.total_sd),
            "total_draws": None if self.total_draws is None else _json_vector(self.total_draws),
            "by_segment": None if self.by_segment is None else _json_frame(self.by_segment),
            "by": None if self.by is None else str(self.by),
            "n_draws": int(self.n_draws),
            "seed": int(self.seed),
            "parameter_uncertainty": bool(self.parameter_uncertainty),
            "held_rows": dict(self.held_rows),
        }


# --------------------------------------------------------------------------- #
# The covariate sweep
# --------------------------------------------------------------------------- #


def _model_columns(fitted: Any) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (
                *_required_columns(tuple(fitted.compiled_predictors)),
                *offset_columns(fitted.fit_state.predictor_templates),
            )
        )
    )


def _covariate_grid(
    fitted: Any, frame: EagerFrame, covariate: str, n_points: int
) -> tuple[NDArray, tuple[str, ...] | None, NDArray[np.float64]]:
    """Return the swept values, the level labels if any, and the plot coordinate.

    A column with levels sweeps its :func:`_column_levels` domain, as
    ``term_effect`` does; a numeric one its training range, missing values ignored.
    """
    labels = _column_levels(fitted, frame, covariate)
    if labels is None:
        points = int(n_points)
        if points < 2:
            raise ValueError("a swept covariate needs at least two grid points")
        grid = _numeric_range(frame, covariate, points)
        return grid, None, grid
    return (
        np.array(
            _level_inputs(
                _fitted_level_specs(fitted, covariate), labels, frame.column_array(covariate)
            ),
            dtype=object,
        ),
        tuple(str(label) for label in labels),
        np.arange(len(labels), dtype=float),
    )


def _reference_values(
    fitted: Any,
    frame: EagerFrame,
    reference: Mapping[str, Any] | pd.Series,
    covariate: str,
    columns: tuple[str, ...],
) -> dict[str, Any]:
    if not isinstance(reference, Mapping | pd.Series):
        raise TypeError("reference must be a mapping or a pandas Series of column values")
    supplied = {str(key): value for key, value in reference.items()}

    known = {str(name) for name in frame.columns}
    unknown = sorted(name for name in supplied if name not in known)
    if unknown:
        raise ValueError(f"reference names {unknown}, which is not a column of the training frame")
    # A reference taken from a training row carries the swept covariate as well;
    # the sweep overrides it rather than refusing the row.
    return {
        name: supplied[str(name)]
        if str(name) in supplied
        else _reference_value(fitted, frame, name)
        for name in columns
        if name != covariate
    }


def _sweep_frame(
    frame: EagerFrame,
    columns: tuple[str, ...],
    covariate: str,
    sweep: NDArray,
    reference: Mapping[str, Any],
) -> pd.DataFrame:
    width = len(sweep)
    data: dict[str, NDArray] = {}
    for name in columns:
        if name == covariate:
            data[name] = np.asarray(sweep)
        elif frame.column_kind(name) == "numeric":
            # Not through float: an integer level label past 2**53 would round
            # onto another label.
            data[name] = np.full(width, reference[name])
        else:
            data[name] = np.array([reference[name]] * width, dtype=object)
    return pd.DataFrame(data)


def _sweep(
    fitted: Any,
    X_train: FrameLike | EagerFrame,
    reference: Mapping[str, Any] | pd.Series,
    covariate: str,
    n_points: int,
) -> tuple[pd.DataFrame, tuple[str, ...] | None, NDArray[np.float64], dict[str, Any]]:
    """Build the one-covariate sweep frame every surface is evaluated on."""
    frame = as_eager_frame(X_train)
    columns = _model_columns(fitted)
    # The covariate's label or its text names the column (a label need not be a str).
    covariate = cast(Any, resolve_label(covariate, columns))
    if covariate not in columns:
        raise ValueError(f"the model does not use column {covariate!r}; it reads {list(columns)}")
    frame.require_columns(columns)
    values, levels, positions = _covariate_grid(fitted, frame, covariate, n_points)
    resolved = _reference_values(fitted, frame, reference, covariate, columns)
    return _sweep_frame(frame, columns, covariate, values, resolved), levels, positions, resolved


# --------------------------------------------------------------------------- #
# Risk curves and the density fan
# --------------------------------------------------------------------------- #


def _asked_quantiles(quantiles: Any, *, what: str) -> tuple[float, ...]:
    asked = tuple(float(value) for value in quantiles)
    if not asked:
        raise ValueError(f"{what} need at least one quantile")
    if len(set(asked)) != len(asked):
        raise ValueError(f"{what} need distinct quantiles")
    return asked


def risk_curves(
    fitted: Any,
    X_train: FrameLike | EagerFrame,
    reference: Mapping[str, Any] | pd.Series,
    covariate: str,
    *,
    quantiles: tuple[float, ...] = (0.5, 0.9, 0.99),
    n_points: int = 100,
    level: float = 0.9,
    n_draws: int = 1000,
    covariance: CovarianceChoice = "fixed",
    seed: int = 42,
    offsets: Mapping[str, NDArray] | None = None,
    weights: NDArray | None = None,
) -> RiskCurves:
    """Predicted quantiles along one covariate, with posterior bands.

    The covariate sweeps its training range (or levels) with every other column
    held at ``reference``, or else at its training median or mode as in
    ``term_effect``. One posterior draw set serves every quantile, so the bands
    are coherent. ``offsets`` and ``weights`` are per swept point (``n_points``
    rows, or one per level); without ``weights`` the curve is a reference
    policy at full exposure.
    """
    from superglm.model.base import no_mean_warning_quiet
    from superglm.model.estimability_ops import non_estimable_warning_quiet

    require_scalar_response(fitted.family, "risk_curves")
    asked = _asked_quantiles(quantiles, what="risk curves")
    sweep, levels, positions, resolved = _sweep(fitted, X_train, reference, covariate, n_points)

    draws = posterior_draws(fitted, n_draws, covariance=covariance, seed=seed)
    estimates, lower, upper = [], [], []
    for index, probability in enumerate(asked):
        # One draw set: a point with no posterior value has none at every quantile, and the
        # first quantile's bounds name it once.
        with contextlib.ExitStack() as quiet:
            if index:
                quiet.enter_context(no_mean_warning_quiet())
                quiet.enter_context(non_estimable_warning_quiet())
            bounds = cast(
                "pd.DataFrame",
                posterior_bounds(
                    fitted,
                    sweep,
                    ("quantile", probability),
                    level=level,
                    draws=draws,
                    offsets=offsets,
                    weights=weights,
                ),
            )
        estimates.append(bounds["estimate"].to_numpy())
        lower.append(bounds["lower"].to_numpy())
        upper.append(bounds["upper"].to_numpy())

    return RiskCurves(
        covariate=str(covariate),
        x=readonly(positions),
        levels=levels,
        quantiles=asked,
        values=readonly(np.vstack(estimates)),
        lower=readonly(np.vstack(lower)),
        upper=readonly(np.vstack(upper)),
        reference=MappingProxyType(dict(resolved)),
        level=float(level),
        n_draws=int(draws.n_draws),
        seed=int(seed),
        covariance=draws.covariance_kind,
    )


def _clipped_density(values: NDArray) -> NDArray[np.float64]:
    """Clip differencing round-off to zero and refuse a real negative density."""
    density = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(density)):
        raise ValueError(
            "the response grid did not produce a finite density; use a resolvable grid"
        )
    scale = float(np.max(np.abs(density))) if density.size else 0.0
    tolerance = _DENSITY_NEGATIVE_TOLERANCE * max(scale, 1.0)
    if np.any(density < -tolerance):
        raise ValueError(
            "differencing the family's cdf produced a materially negative density; "
            "the distribution function is not monotone on this response grid"
        )
    return np.where(density < 0.0, 0.0, density)


def density_fan(
    fitted: Any,
    X_train: FrameLike | EagerFrame,
    reference: Mapping[str, Any] | pd.Series,
    covariate: str,
    *,
    n_points: int = 60,
    n_y: int = 200,
    offsets: Mapping[str, NDArray] | None = None,
    weights: NDArray | None = None,
    quantiles: tuple[float, ...] | None = (0.5, 0.9, 0.99),
) -> DensityFan:
    """The conditional density of a continuous family along one covariate sweep.

    The response grid spans the union of the plug-in 0.001 and 0.999 quantiles
    over the sweep, and the density is the central difference of the family's
    distribution function on that grid.  ``offsets`` are offsets of the sweep,
    carrying one row per swept point exactly as :func:`risk_curves` reads them.
    ``weights`` are positive prior-law weights per swept point, defaulting to
    the unit law. Families with atoms are unsupported by this density payload.
    """
    family = fitted.family
    require_scalar_response(family, "density_fan")
    if point_masses(family):
        raise NotImplementedError(
            "density_fan supports continuous families only; this family has point masses. "
            "Use predict_cdf() to inspect its probabilities."
        )
    if not isinstance(family, DistributionFunctionFamily):
        raise NotImplementedError(
            "a density fan needs a family with a cdf and a quantile; this one has neither"
        )
    grid_points = int(n_y)
    if grid_points < 3:
        raise ValueError("a density fan needs at least three response grid points")

    sweep, levels, positions, resolved = _sweep(fitted, X_train, reference, covariate, n_points)
    # A swept point with no value of a parameter is refused by name: the fan's grid spans them all.
    theta = fitted.parameters_from_eta(fitted.predict_eta(sweep, offsets=offsets))
    rows = len(theta)
    prior = _prior_weight_law(weights, rows)
    lower = resolve_quantity(family, ("quantile", _DENSITY_TAIL), weights=prior)(theta)
    upper = resolve_quantity(family, ("quantile", 1.0 - _DENSITY_TAIL), weights=prior)(theta)
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("the density response grid needs finite quantile endpoints")
    if not float(lower.min()) < float(upper.max()):
        raise ValueError("the density response grid must have distinct increasing endpoints")
    with np.errstate(over="ignore", invalid="ignore"):
        y_grid = np.linspace(float(lower.min()), float(upper.max()), grid_points)
        spacing = np.diff(y_grid)
    if not np.all(np.isfinite(y_grid)) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("the density response grid must be finite and strictly increasing")

    cdf = np.column_stack(
        [resolve_quantity(family, ("cdf", float(value)), weights=prior)(theta) for value in y_grid]
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        density = _clipped_density(np.gradient(cdf, y_grid, axis=1))

    quantile_levels = None if quantiles is None else tuple(float(level) for level in quantiles)
    quantile_curves = None
    if quantile_levels:
        quantile_curves = np.vstack(
            [
                resolve_quantity(family, ("quantile", level), weights=prior)(theta)
                for level in quantile_levels
            ]
        )
    return DensityFan(
        covariate=str(covariate),
        x=readonly(positions),
        levels=levels,
        y_grid=readonly(y_grid),
        density=readonly(density),
        quantile_levels=quantile_levels,
        quantiles=None if quantile_curves is None else readonly(quantile_curves),
        reference=MappingProxyType(dict(resolved)),
    )


# --------------------------------------------------------------------------- #
# Parameter spread and the identically priced
# --------------------------------------------------------------------------- #


def _histogram(values: NDArray, counts: NDArray | None = None) -> Histogram:
    counts, edges = np.histogram(
        np.asarray(values, dtype=np.float64), bins=_HISTOGRAM_BINS, weights=counts
    )
    return Histogram(edges=readonly(edges), counts=readonly(counts.astype(np.int64)))


def _resolved_weights(
    sample_weight: NDArray | None,
    rows: int,
    *,
    contract: WeightContract,
    name: str = "sample_weight",
) -> ResolvedLikelihoodWeights:
    """Use the shared weight contract, retaining the surfaces' ValueError boundary."""
    if sample_weight is not None and np.asarray(sample_weight).shape != (rows,):
        raise ValueError(f"{name} must give one weight per row of X")
    try:
        return resolve_likelihood_weights(sample_weight, n_observations=rows, contract=contract)
    except LikelihoodWeightError as exc:
        raise ValueError(str(exc)) from exc


def parameter_spread(
    fitted: Any,
    X: FrameLike | EagerFrame,
    *,
    threshold: float,
    tail_p: float = 0.99,
    n_bins: int = 20,
    by: str = "mean",
    sample_weight: NDArray | None = None,
    weights: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
) -> Spread:
    """Sharpness of the fitted parameters and tail spread within predicted-mean bins.

    Histograms show the spread of fitted parameters and of the predicted
    ``tail_p`` quantile. The ``identically_predicted`` table bins rows into ``n_bins``
    equal-count bins of the predicted mean and reports the weighted mean prediction
    (a ratio of sums) and the 5th and 95th percentiles of ``P(Y > threshold)``
    with their ratio. Rows of one prediction share a bin, so tied predictions give uneven
    bins; only filled bins are reported, under their bin index.

    Under frequency semantics ``sample_weight`` replicates rows everywhere;
    under prior semantics it weighs the ratio of sums only. Zero-weight rows
    are omitted. ``offsets`` belong to ``X``. ``weights`` are prior weights:
    tail quantities read each row's prior-weighted law; the mean does not move.
    """
    require_scalar_response(fitted.family, "parameter_spread")
    if by != "mean":
        raise NotImplementedError(
            f"parameter_spread bins by the predicted mean; pass by='mean', not {by!r}"
        )
    family = fitted.family
    if not isinstance(family, DefaultPredictionFamily):
        raise NotImplementedError(
            f"{family_label(family)} {no_mean(family)}, so there is no predicted mean to bin by"
        )
    if not isinstance(family, DistributionFunctionFamily):
        raise NotImplementedError(
            "an exceedance probability needs a family with a cdf; this one has none"
        )
    bins = int(n_bins)
    if bins < 1:
        raise ValueError("n_bins must be at least one bin")
    tail = float(tail_p)
    if not 0.0 < tail < 1.0:
        raise ValueError("tail_p must lie strictly inside (0, 1)")

    frame = as_eager_frame(X)
    resolved = _resolved_weights(
        sample_weight, len(frame), contract=fitted.fit_state.weight_contract
    )
    positions = resolved.input_positions
    prior = None
    if weights is not None:
        supplied = np.asarray(weights)
        if supplied.shape != (len(frame),):
            raise ValueError("weights must give one weight per row of X")
        prior = _prior_weight_law(supplied[positions], len(positions))
    offsets = take_prediction_replacements(
        fitted.fit_state.predictor_templates, frame, offsets, positions
    )
    frame = as_eager_frame(frame.take_rows(positions))
    # A row with no value of a parameter is refused by name: every bin's ratio reads its rows.
    theta = fitted.parameters_from_eta(fitted.predict_eta(frame, offsets=offsets))
    rows = len(theta)
    frequency = resolved.provenance.contract.semantics == "frequency"
    count = resolved.likelihood_count if frequency else rows
    if count < bins:
        raise ValueError(f"X has fewer rows than bins: {count} rows for {bins} equal-count bins")
    # The two weight vectors mean different things and must not share a name:
    # ``aggregation`` weighs the ratio of sums, ``prior`` is part of the law.
    aggregation = resolved.values
    mean = np.asarray(family.default_prediction(theta), dtype=np.float64)
    tail_values = resolve_quantity(family, ("quantile", tail), weights=prior)(theta)
    exceedance = resolve_quantity(family, ("exceedance", float(threshold)), weights=prior)(theta)

    histogram_counts = aggregation.astype(np.int64) if frequency else None
    # A frequency count is that many copies of one row, all at one price.
    counts = aggregation if frequency else np.ones(rows)
    codes = score_bins(mean, counts, bins)
    filled, groups = bin_rows(codes)
    bin_counts = np.array([counts[group].sum() for group in groups], dtype=np.int64)
    percentiles = np.array(
        [
            _replicated_quantiles(exceedance[group], counts[group], np.asarray(_SPREAD_PERCENTILES))
            for group in groups
        ]
    )
    _, exposure, weighted_mean = grouped_ratio(
        aggregation * mean, aggregation, codes, n_groups=bins
    )
    low = np.array([float(mean[group].min()) for group in groups])
    high = np.array([float(mean[group].max()) for group in groups])
    spread_ratio = np.full(len(filled), np.nan)
    np.divide(percentiles[:, 1], percentiles[:, 0], out=spread_ratio, where=percentiles[:, 0] > 0.0)

    table = pd.DataFrame(
        {
            "bin": filled.astype(np.int64),
            "n": bin_counts,
            "weight": exposure[filled],
            "mean_lo": low,
            "mean_hi": high,
            "mean": weighted_mean[filled],
            "p_lo": percentiles[:, 0],
            "p_hi": percentiles[:, 1],
            "ratio": spread_ratio,
        }
    )
    parameters = {
        spec.name: _histogram(theta[:, index], histogram_counts)
        for index, spec in enumerate(family.parameters)
    }
    return Spread(
        parameters=MappingProxyType(parameters),
        tail_quantile=_histogram(tail_values, histogram_counts),
        tail_p=tail,
        identically_predicted=table,
        threshold=float(threshold),
        by=str(by),
        n_bins=bins,
    )


# --------------------------------------------------------------------------- #
# Portfolio
# --------------------------------------------------------------------------- #


class _Segmentation(NamedTuple):
    """One segment code per row, the segment labels, and the column asked for."""

    name: str | None
    codes: NDArray[np.intp]
    labels: tuple[Any, ...]


def _paid(block: NDArray, weights: NDArray[np.float64] | None, cursor: int) -> NDArray[np.float64]:
    """Return what the chunk's simulated rows cost: a rate times its own weight."""
    if weights is None:
        return np.asarray(block, dtype=np.float64)
    return np.asarray(block, dtype=np.float64) * weights[cursor : cursor + block.shape[1]]


class _WeightedTotal:
    """A predictive reduce that pays each simulated rate by its own row's weight.

    A burn cost is a rate per unit of exposure, so the book's loss is
    ``sum_i w_i y_i`` and not the sum of the rates.  Chunks arrive once each,
    in row order, which is what the cursor consumes.
    """

    def __init__(self, weights: NDArray[np.float64]) -> None:
        self.weights = weights
        self.cursor = 0

    def __call__(self, block: NDArray) -> NDArray[np.float64]:
        width = block.shape[1]
        if self.cursor + width > len(self.weights):
            raise RuntimeError("the predictive reduce was handed more rows than X has")
        paid = _paid(block, self.weights, self.cursor)
        self.cursor += width
        return paid.sum(axis=1)


class _SegmentTotals:
    """A predictive reduce that totals each segment while returning the book total.

    Per-segment totals are additive, not concatenable, so they accumulate here
    while the primitive sees each chunk's overall total; chunks arrive once, in
    row order.
    """

    def __init__(
        self,
        segmentation: _Segmentation,
        n_draws: int,
        weights: NDArray[np.float64] | None = None,
    ) -> None:
        self.segmentation = segmentation
        self.weights = weights
        self.totals = np.zeros((int(n_draws), len(segmentation.labels)), dtype=np.float64)
        self.cursor = 0

    def __call__(self, block: NDArray) -> NDArray[np.float64]:
        width = block.shape[1]
        codes = self.segmentation.codes[self.cursor : self.cursor + width]
        if len(codes) != width:
            raise RuntimeError("the predictive reduce was handed more rows than X has")
        paid = _paid(block, self.weights, self.cursor)
        self.cursor += width
        with np.errstate(over="ignore", invalid="ignore"):
            for index in range(block.shape[0]):
                self.totals[index] += np.bincount(
                    codes, weights=paid[index], minlength=self.totals.shape[1]
                )
        if not np.all(np.isfinite(self.totals)):
            raise ValueError("Portfolio segment accumulation produced non-finite values")
        return paid.sum(axis=1)

    def table(self, columns: list[str], quantiles: tuple[float, ...], *, rows: int) -> pd.DataFrame:
        """Return one row per segment: its size, mean total and total quantiles."""
        if self.cursor != int(rows):
            raise RuntimeError("the predictive reduce did not see every row of X")
        labels = self.segmentation.labels
        with np.errstate(over="ignore", invalid="ignore"):
            mean_total = self.totals.mean(axis=0)
            total_quantiles = np.quantile(self.totals, quantiles, axis=0)
        if not np.all(np.isfinite(mean_total)) or not np.all(np.isfinite(total_quantiles)):
            raise ValueError("Portfolio segment summary produced non-finite values")
        data: dict[str, Any] = {
            "segment": list(labels),
            "n": np.bincount(self.segmentation.codes, minlength=len(labels)).astype(np.int64),
            "mean_total": mean_total,
        }
        for column, values in zip(columns, total_quantiles, strict=True):
            data[column] = values
        return pd.DataFrame(data)


def _segment_column(by: object, frame: EagerFrame) -> Any:
    """The column of ``frame`` that ``by`` names, by its label or its text, else ``None``."""
    try:
        hash(by)
    except TypeError:
        return None  # per-row labels: an array, a pandas or polars Series, a list
    if by is None:
        return None
    column = resolve_label(by, frame.columns)
    return column if column in frame.columns else None


def _resolved_segments(
    frame: EagerFrame, by: str | NDArray | None, rows: int
) -> _Segmentation | None:
    if by is None:
        return None
    column = _segment_column(by, frame)
    if column is not None:
        labels = frame.column_array(column)
        name: str | None = str(column)
    elif isinstance(by, str):
        raise ValueError(f"by={by!r} is not a column of X")
    else:
        labels = np.asarray(by)
        if labels.shape != (rows,):
            raise ValueError("by must give one segment label per row of X")
        name = None
    codes, segments = grouped(labels)
    return _Segmentation(name, codes, tuple(segments))


def portfolio(
    fitted: Any,
    X: FrameLike | EagerFrame,
    *,
    n_draws: int = 500,
    by: str | NDArray | None = None,
    seed: int = 42,
    parameter_uncertainty: bool = True,
    quantiles: tuple[float, ...] = (0.5, 0.9, 0.99),
    return_draws: bool = False,
    chunk_rows: int | None = None,
    weights: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
) -> Portfolio:
    """Summarise the simulated total loss of a book of rows.

    The total is ``posterior_predictive(..., reduce="sum")``. ``by`` (a column
    of ``X`` or an array of labels) adds each segment's total; segment means sum
    to the book mean. ``chunk_rows`` bounds memory; totals are not
    chunk-invariant, since uniforms are drawn per chunk. Nonfinite totals raise.

    ``weights`` are the rows' prior weights (an exposure on a burn-cost model):
    each row is simulated on its prior-weighted law and the book pays
    ``sum_i w_i y_i``. Zero-weight rows are omitted; ``offsets`` give one
    predictor-keyed offset per input row.
    """
    require_scalar_response(fitted.family, "portfolio")
    asked = _asked_quantiles(quantiles, what="a portfolio payload")
    columns = [f"q{value:g}" for value in asked]
    if len(set(columns)) != len(columns):
        raise ValueError("a portfolio payload needs distinct quantiles")
    draws = int(n_draws)
    if draws < 2:
        raise ValueError("n_draws must be at least two to summarise a total")

    frame = as_eager_frame(X)
    resolved = _resolved_weights(
        weights, len(frame), contract=WeightContract("prior"), name="weights"
    )
    positions = resolved.input_positions
    if by is not None and _segment_column(by, frame) is None and not isinstance(by, str):
        labels = np.asarray(by)
        if labels.shape != (len(frame),):
            raise ValueError("by must give one segment label per row of X")
        by = labels[positions]
    offsets = take_prediction_replacements(
        fitted.fit_state.predictor_templates, frame, offsets, positions
    )
    n_given = len(frame)
    frame = as_eager_frame(frame.take_rows(positions))
    segmentation = _resolved_segments(frame, by, len(frame))
    exposure = None if weights is None else resolved.values
    segment_totals = None if segmentation is None else _SegmentTotals(segmentation, draws, exposure)
    accumulator: Any = segment_totals
    if segment_totals is None and exposure is not None:
        accumulator = _WeightedTotal(exposure)
    from superglm.model.base import NoPredictedMeanError

    try:
        totals = np.asarray(
            posterior_predictive(
                fitted,
                frame,
                draws,
                parameter_uncertainty=parameter_uncertainty,
                reduce="sum" if accumulator is None else accumulator,
                seed=seed,
                chunk_rows=chunk_rows,
                weights=exposure,
                offsets=offsets,
            ),
            dtype=np.float64,
        )
    except NoPredictedMeanError as refused:
        # A total cannot leave a row out: the rows are named among the ones ``X`` holds.
        raise refused._restated(
            positions[refused.positions], n_given, what="the portfolio total"
        ) from None

    table = (
        None if segment_totals is None else segment_totals.table(columns, asked, rows=len(frame))
    )

    with np.errstate(over="ignore", invalid="ignore"):
        total_quantiles = np.quantile(totals, asked)
        total_mean = float(totals.mean())
        total_sd = float(totals.std(ddof=1))
    if not np.all(np.isfinite(total_quantiles)) or not np.all(np.isfinite([total_mean, total_sd])):
        raise ValueError("Portfolio summary produced non-finite values")
    if hasattr(fitted.family, "tail_index"):
        # Leave moments blank where any row's fitted law has no finite mean or variance.
        index = fitted.family.tail_index(
            fitted._predicted_parameters(frame, offsets, warn=False)[0]
        )
        total_mean = np.nan if np.any(index <= 1.0) else total_mean
        total_sd = np.nan if np.any(index <= 2.0) else total_sd
        if table is not None:
            assert segmentation is not None
            table.loc[np.unique(segmentation.codes[index <= 1.0]), "mean_total"] = np.nan

    held = {}
    if parameter_uncertainty:
        from superglm.distributional.link_predictors import held_in_draws

        rows = held_in_draws(fitted, frame, said=False, offsets=offsets).sum(axis=0)
        held = {p.name: int(n) for p, n in zip(fitted.family.parameters, rows, strict=True) if n}
    return Portfolio(
        quantiles=asked,
        total_quantiles=MappingProxyType(
            {value: float(result) for value, result in zip(asked, total_quantiles, strict=True)}
        ),
        total_mean=total_mean,
        total_sd=total_sd,
        total_draws=readonly(totals) if return_draws else None,
        by_segment=table,
        by=None if segmentation is None else segmentation.name,
        n_draws=draws,
        seed=int(seed),
        parameter_uncertainty=bool(parameter_uncertainty),
        held_rows=held,
    )


__all__ = [
    "SCHEMA_VERSION",
    "DensityFan",
    "Histogram",
    "Portfolio",
    "RiskCurves",
    "Spread",
    "density_fan",
    "parameter_spread",
    "portfolio",
    "risk_curves",
]
