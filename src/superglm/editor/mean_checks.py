"""The editor's mean cards of a SuperLSS or a splice on one split: Mean reliability, Exceedance
reliability and Edit against fit.

* ``check_mean``: the CORP staircase of the outcome on the predicted Mean, its band for the
  whole staircase and its score's three parts (:func:`superglm.mean_reliability`; Gneiting and
  Resin 2023).
* ``check_exceedance``: the same staircase for the event "at least ``t``" under the Brier score
  (Dimitriadis, Gneiting and Jordan 2021), each row's chance read through its family's tail-safe
  window probability.
* ``check_compare``: the edited model against the fitted one on the split's rows: the paired
  difference of their scores, the mean and quantile Murphy diagrams and the power sweep
  (:func:`superglm.compare`), optionally split by a column of the rows.

**The band.** On the rows the model was fitted on, each replicate redraws every row from the
model's law at its own parameters (``model_law``), the known-parameter level every check keeps
there. On any other split it is a holdout predictive check (Moran, Blei and Ranganath,
Algorithm 1): ``MEAN_DRAWS`` coefficient sets from the fit's posterior at fixed smoothing, each
pushed to the rows, and each row redrawn from its law there. A hand-edited model has no
posterior of its own: it keeps its fit's covariance, so its replicate ``b`` is the fit's draw
``b`` shifted by the edit, ``h(eta_b + delta)`` with ``delta = eta_edited - eta_fit`` on the link
scale, drawn with the fit's seed so the fit and the edit share their random numbers. A splice's
edited pieces each draw around their own edit on their fit's covariance, with the fit's seeds, so
an edited splice's replicates are its own draws, which are the same shift. Where the
posterior refuses its draws or a draw leaves the family's domain, the band keeps the model law
and the body says which, as the other checks do.

A body is JSON-clean: a value with no finite number is ``None``. A card the model or split
cannot answer is the unavailable body, whose ``reason`` is the editor's own sentence; no
library note is shown verbatim.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.distributional._common import require_laws
from superglm.distributional.checks.calibration import _retained_rows, _row_law
from superglm.distributional.family import (
    DefaultPredictionFamily,
    DistributionFunctionFamily,
    MedianPredictionFamily,
    ResponseWindowFamily,
    no_mean,
)
from superglm.distributional.kernels._common import UnrepresentableLawError
from superglm.distributional.posterior import _frame_designs, _spliced, posterior_parameters
from superglm.distributional.response import response_spec
from superglm.editor.checks import (
    _FIT_ROWS,
    _NOT_LSS,
    _UNREPRESENTED_LAW,
    _UNSIMULATED_ROWS,
    CHECK_ALPHA,
    CHECK_DRAWS,
    CHECK_SEED,
    CheckUnavailable,
    _answered,
    _draws,
    _fitted_core,
    _law_model,
    _no_quote,
    _NotSampled,
    _outcomes,
    _rows_reason,
    _unavailable,
    _within_support,
)
from superglm.editor.evaluation import EvaluationDataset
from superglm.evaluation._bregman import BregmanScore
from superglm.evaluation._isotonic import PooledIsotonic
from superglm.evaluation._tail import exceedance_probability
from superglm.evaluation.forecast import (
    _OCCURRENCE_BLOCK,
    Forecast,
    Sampler,
    _direct_sampler,
    _generated,
    _occurrence_sampler,
)
from superglm.evaluation.paired import compare
from superglm.evaluation.reliability import mean_reliability
from superglm.model.base import NoPredictedMeanError

#: The mean cards' replicates and seed: the other checks'.
MEAN_DRAWS = CHECK_DRAWS
MEAN_SEED = CHECK_SEED
#: The seed of a held-out band's outcome draws: a child stream of ``MEAN_SEED``, whose own
#: stream the posterior's coefficient draws read; one stream never serves both, as in
#: ``posterior_predictive`` and the other checks' replicates.
MEAN_OUTCOME_SEED = int(np.random.SeedSequence(MEAN_SEED, spawn_key=(9,)).generate_state(1)[0])
#: Steps a staircase sends at most; one with more is a sentence, never a payload.
MEAN_MAX_STEPS = 2000
#: Bins of the weight strip under a staircase.
MEAN_STRIP_BINS = 40
#: The quantile levels Edit against fit's Quantile mode draws.
COMPARE_QUANTILES = (0.5, 0.75, 0.9, 0.95)
#: Groups "Split the gap by" reads at most; a numeric column of more values is banded.
COMPARE_MAX_SEGMENTS = 30
#: Equal-weight bands of a numeric column of more than ``COMPARE_MAX_SEGMENTS`` values.
COMPARE_NUMBER_BANDS = 5
#: The split response's points Exceedance reliability suggests, read to two figures.
THRESHOLD_SUGGESTIONS = (0.5, 0.9, 0.99)
#: The thresholds suggested for a count.
_COUNT_SUGGESTIONS = (1.0, 2.0, 3.0)
#: The cards this module answers.
MEAN_REPORTS = ("check_mean", "check_exceedance", "check_compare")
#: Floats a block of replicate parameters holds at most: draws are pushed to the rows a block
#: at a time, never all at once (99 replicates of 120,000 rows of two parameters are 190 MB).
_DRAW_BLOCK_FLOATS = 4_000_000
#: A frequency weight is read as repeated rows; prior as part of one row; case as a row weight.
_WEIGHT_READINGS = {"prior": "prior", "frequency": "repeated rows", "case": "case"}
#: The group of the rows whose label is missing, after every level.
_MISSING = "(missing)"

_NO_MEAN = "This model's family {why}, so it has no {card}."
_NO_FINITE_MEAN = (
    "The predicted distribution has no finite Mean on {count:,} rows of {split}, so it has no "
    "{card}."
)
_NO_WINDOW = (
    "This model's family gives no chance of a value above a threshold, so it has no {card}."
)
_TOO_MANY_STEPS = "The staircase has {steps:,} steps, more than the {limit:,} this view draws."
_NO_BAND = (
    "The staircase has no band: these rows' outcomes cannot be redrawn from the model's family."
)
_NO_EVENT = (
    "No row in {split} is at least {threshold}: every step's actual is 0%, and the band says "
    "whether the model's chances allow that."
)
_ALL_EVENTS = (
    "Every row in {split} is at least {threshold}: every step's actual is 100%, and the band "
    "says whether the model's chances allow that."
)
_NO_EDIT = (
    "There is nothing to compare: the current model is the original. Change it in the Editor "
    "and this view shows where these rows prefer the current model or the original."
)
_NO_COLUMN = "These rows have no column {column}. Pick another."
_WIDE_COLUMN = (
    "{column} has {count:,} values; Split the gap by reads at most {limit} groups. Pick a column "
    "with fewer values."
)
_COUNT_QUANTILES = (
    "Quantile mode is left out for counts: their quantiles take one or two values, so the chart "
    "would be one or two steps."
)
_NO_MEAN_MODE = "Mean mode is left out: this model's family {why}."
_NO_QUANTILES = "Quantile mode is left out: this model's family has no quantile function."
_HEAVY_TAIL = (
    "The differences under {score} have a heavy tail, so their SE and t may understate the "
    "uncertainty."
)
_CARDS = {
    "check_mean": "mean reliability",
    "check_exceedance": "exceedance reliability",
    "check_compare": "comparison of the current model with the original",
    "check_threshold_calibration": "calibration by threshold",
    "check_compare_threshold": "By threshold mode",
}


# --------------------------------------------------------------------------- #
# Words and numbers the cards show
# --------------------------------------------------------------------------- #


def score_label(score: BregmanScore) -> str:
    """A score's name as the cards write it."""
    names = {0.0: "Squared error", 1.0: "Poisson deviance", 2.0: "Gamma deviance"}
    return names.get(score.power, f"Tweedie deviance, power {score.power:g}")


def _unit_label(forecast: Forecast | _Weighed) -> str:
    """What a card's averages are per: a row, or a unit of the split's weights when they are
    not all one."""
    return "per row" if np.all(forecast.weight == 1.0) else "per unit of weight"


def number_text(value: float) -> str:
    """A threshold as a card writes it: whole numbers with thousands separators."""
    value = float(value)
    if value == 0.0:
        return "0"
    if value.is_integer() and abs(value) < 1e15:
        return f"{int(value):,}"
    return f"{value:,.6g}"


def _label_text(value: Any) -> str:
    """A level or a band's end as the split's table writes it."""
    if isinstance(value, float | np.floating):
        number = float(value)
        return str(int(number)) if number.is_integer() and abs(number) < 1e15 else f"{number:.6g}"
    return str(value)


def response_kind(family: Any, prior_law: NDArray | None = None) -> Literal["count", "amount"]:
    """Return ``"count"`` for unscaled count responses and ``"amount"`` otherwise.

    When ``prior_law`` carries non-unit prior weights, a count family's outcomes are
    per-unit rates rather than raw counts, so this returns ``"amount"``.
    """
    whole = getattr(family, "count_response", False) and prior_law is None
    return "count" if whole else "amount"


def split_columns(dataset: EvaluationDataset | None) -> list[dict[str, str]]:
    """The split's columns by kind, from their types alone: ``"number"`` for a numeric column,
    ``"levels"`` for any other."""
    if dataset is None:
        return []
    frame = as_eager_frame(dataset.X)
    columns = []
    for name in frame.columns:
        values = np.asarray(frame.column_array(name))
        number = values.dtype.kind in "iuf"
        columns.append({"name": str(name), "kind": "number" if number else "levels"})
    return columns


def _score_reason(score: BregmanScore, forecast: Forecast, split: str) -> str | None:
    """Why ``score`` has no value on ``forecast``'s rows, in the card's words; ``None`` if it has."""
    if score.power == 0.0:
        return None
    name = score_label(score)
    low = forecast.mean <= 0.0
    if np.any(low):
        return (
            f"{name} needs every prediction above zero; {int(np.count_nonzero(low)):,} rows in "
            f"{split} predict zero or less."
        )
    outcome = forecast.response
    if score.power >= 2.0:
        bad = outcome <= 0.0
        if np.any(bad):
            state = "zero" if np.all(outcome[bad] == 0.0) else "zero or less"
            return (
                f"{name} needs every value above zero; {int(np.count_nonzero(bad)):,} rows in "
                f"{split} are {state}."
            )
        return None
    bad = outcome < 0.0
    if np.any(bad):
        return (
            f"{name} needs every value at least zero; {int(np.count_nonzero(bad)):,} rows in "
            f"{split} are below zero."
        )
    return None


# --------------------------------------------------------------------------- #
# The replicate source
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, eq=False)
class ReplicateSource:
    """Where a band's replicates come from on one split, for one model.

    ``kind`` is ``"model_law"`` (every replicate at the model's own parameters) or
    ``"holdout_predictive"`` (replicate ``b`` at the fit's posterior draw ``b``, shifted by the
    model's edit). ``count`` replicates' outcomes are drawn with ``seed``: ``MEAN_SEED`` at the
    model law, ``MEAN_OUTCOME_SEED`` beside the posterior's draws. ``note`` is the page's sentence
    when a held-out split keeps the model law. :meth:`theta` gives replicate ``b``'s parameters
    on the retained rows.
    """

    kind: Literal["model_law", "holdout_predictive"]
    count: int
    seed: int
    note: str | None
    parameters: Callable[[int], NDArray[np.float64]] = field(repr=False)

    def theta(self, b: int) -> NDArray[np.float64]:
        """Replicate ``b``'s ``(n_retained, k)`` parameters."""
        return self.parameters(int(b))

    def fields(self) -> dict[str, Any]:
        """The level fields every check's body carries."""
        simulated = self.kind == "holdout_predictive"
        return {
            "level_source": "simulated" if simulated else "known",
            "n_draws": self.count if simulated else 0,
            "level_note": None if simulated else self.note,
        }


class _DrawBlocks:
    """The fit's posterior draws pushed to the rows a block of draws at a time, each block's
    parameters served one replicate at a time and dropped when the next block is read.

    The rows' prediction design is formed once and read by every block, when it holds no more
    than ``_DRAW_BLOCK_FLOATS`` floats, the size of a block of parameters; a wider one is formed
    again for each block. Either way each block is the same products."""

    def __init__(self, fit: Any, rows: Any, draws: Any, shift: NDArray | None) -> None:
        self.fit, self.rows, self.draws, self.shift = fit, rows, draws, shift
        width = len(rows.positions) * len(fit.layout.predictors)
        self.size = max(1, _DRAW_BLOCK_FLOATS // max(width, 1))
        self.start = -1
        self.block: NDArray[np.float64] | None = None
        self.held = len(rows.positions) * len(fit.layout.coefficient_names) <= _DRAW_BLOCK_FLOATS
        self.designs: list | None = None

    def __call__(self, b: int) -> NDArray[np.float64]:
        start = b - b % self.size
        if start != self.start:
            subset = dataclasses.replace(  # Offset the seed per block so unseen levels draw fresh effects.
                self.draws,
                coefficients=self.draws.coefficients[start : start + self.size],
                seed=self.draws.seed + start,
            )
            if self.held and self.designs is None:
                self.designs = _frame_designs(self.fit, self.rows.frame)
            blocks = posterior_parameters(
                self.fit,
                self.rows.frame,
                subset,
                offsets=self.rows.offsets,
                name_levels=False,
                shift=self.shift,
                designs=self.designs,
            )
            pieces = [theta for _, theta in _within_support(blocks)]
            block = pieces[0] if len(pieces) == 1 else np.concatenate(pieces, axis=1)
            if not np.all(np.isfinite(block)):
                raise _NotSampled(_UNSIMULATED_ROWS)
            self.block, self.start = block, start
        assert self.block is not None
        return self.block[b - start]


class _Split(NamedTuple):
    """A split's retained rows as a mean card reads them, with the scored model's parameters
    there and every row's outcome."""

    rows: Any
    estimate: NDArray[np.float64]
    y: NDArray[np.float64]


def _read(report: str, scored: Any, dataset: EvaluationDataset) -> _Split:
    """Return ``dataset``'s retained rows and ``scored``'s parameters on them.

    Refuses rows without a prediction or finite Mean using the card's wording; families without
    a predicted Mean skip the finite-Mean check.
    """
    y = _outcomes(scored, dataset)
    rows = _retained_rows(
        scored, dataset.X, y, sample_weight=dataset.sample_weight, offsets=dataset.offset
    )
    try:
        eta = scored.predict_eta(rows.frame, offsets=rows.offsets)
        estimate = np.asarray(scored.parameters_from_eta(eta), dtype=np.float64)
        retained = np.arange(len(estimate))
        require_laws(scored.family, estimate, retained, len(estimate), "a mean check")
    except NoPredictedMeanError as refused:
        raise CheckUnavailable(_no_quote(scored, dataset, y, refused)) from None
    if not isinstance(scored.family, DefaultPredictionFamily):
        return _Split(rows, estimate, y)
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.asarray(scored.family.default_prediction(estimate), dtype=np.float64)
    missing = int(np.count_nonzero(~np.isfinite(mean)))
    if missing:
        raise CheckUnavailable(
            _NO_FINITE_MEAN.format(count=missing, split=dataset.label, card=_CARDS[report])
        )
    return _Split(rows, estimate, y)


def _known(split: _Split, note: str | None, count: int = MEAN_DRAWS) -> ReplicateSource:
    """The model law at the scored model's parameters, with the sentence a held-out split keeps."""
    return ReplicateSource("model_law", count, MEAN_SEED, note, lambda b: split.estimate)


def _source(
    scored: Any, fit: Any, dataset: EvaluationDataset, split: _Split, count: int = MEAN_DRAWS
) -> ReplicateSource:
    """``replicate_source`` on a split already read, of ``count`` replicates."""
    if dataset.name == _FIT_ROWS:
        return _known(split, None, count)
    if _spliced(scored):
        # Its stacked parameters take no shift, and its own draws are already the fit's shifted.
        fit = scored
    try:
        draws = _draws(fit, count, MEAN_SEED)
    except _NotSampled as unsampled:
        return _known(split, unsampled.note, count)
    shift = None
    if scored is not fit:
        frame, offsets = split.rows.frame, split.rows.offsets
        shift = np.asarray(scored.predict_eta(frame, offsets=offsets)) - np.asarray(
            fit.predict_eta(frame, offsets=offsets)
        )
        if not np.all(np.isfinite(shift)):
            return _known(split, _UNSIMULATED_ROWS, count)
    blocks = _DrawBlocks(fit, split.rows, draws, shift)
    return ReplicateSource("holdout_predictive", draws.n_draws, MEAN_OUTCOME_SEED, None, blocks)


def replicate_source(model: Any, fit: Any, dataset: EvaluationDataset) -> ReplicateSource:
    """The replicates of ``model``'s band on ``dataset``, drawn from ``fit``'s posterior.

    ``model`` is the model scored (a SuperLSS or a splice, the editor's view of one, or its
    fitted model);
    ``fit`` is the fitted model it was edited from, whose covariance it keeps (``model``'s own
    when ``None``). The rows the model was fitted on, and a held-out split whose posterior
    refuses its draws, keep the model law at ``model``'s parameters; any other split draws a
    holdout predictive check, the fit's draws shifted by ``model``'s change in predictor.
    """
    scored = _scored(model)
    return _source(
        scored, scored if fit is None else fit, dataset, _read("check_mean", scored, dataset)
    )


def _scored(model: Any) -> Any:
    """The fitted model ``model`` is, or holds."""
    law = _law_model(model)
    return model if law is None else _fitted_core(law)


def _library_model(scored: Any) -> Any:
    """``scored`` as the library's readers of a model take it (``Forecast.from_model``,
    ``compare``): a splice's reading as its splice, whose own answers those are, and any other
    fitted model as it is."""
    return scored.splice if _spliced(scored) else scored


def _counted(source: ReplicateSource, build: Callable[[NDArray[np.float64]], Sampler]) -> Sampler:
    """A sampler whose ``b``-th call draws replicate ``b`` of ``source``: one chart's sampler."""
    calls = [0]

    def draw(rng: np.random.Generator) -> NDArray[np.float64]:
        b = calls[0]
        if b >= source.count:
            raise RuntimeError(f"the replicate source holds {source.count} replicates")
        calls[0] = b + 1
        return build(source.theta(b))(rng)

    return draw


# --------------------------------------------------------------------------- #
# Mean reliability and Exceedance reliability
# --------------------------------------------------------------------------- #


def _refusal(report: str, model: Any, scored: Any, dataset: EvaluationDataset) -> str | None:
    """Why ``report`` cannot be read on ``dataset``: the model, its family, then the split's
    rows (``lss_rows_reason``, or a splice's ``splice_rows_reason``, the one refusal every check
    and Validation give)."""
    law = _law_model(model)
    if law is None:
        return _NOT_LSS
    family = scored.family
    card = _CARDS[report]
    # Only Mean reliability requires a mean; comparisons can use quantiles.
    reads = {
        "check_mean": DefaultPredictionFamily,
        "check_exceedance": DefaultPredictionFamily | ResponseWindowFamily,
        "check_compare": DefaultPredictionFamily | MedianPredictionFamily,
    }[report]
    if response_spec(family).shape or not isinstance(family, reads):
        return _NO_MEAN.format(why=no_mean(family), card=card)
    if report == "check_exceedance" and not isinstance(family, ResponseWindowFamily):
        return _NO_WINDOW.format(card=card)
    return _rows_reason(law, dataset, scored)


def _steps(forecast: Forecast) -> None:
    """Refuse a staircase of more steps than a view draws, before any band is drawn."""
    pooled = PooledIsotonic(forecast.mean, forecast.weight)
    steps = len(pooled.fit(forecast.response).block_starts)
    if steps > MEAN_MAX_STEPS:
        raise CheckUnavailable(_TOO_MANY_STEPS.format(steps=steps, limit=MEAN_MAX_STEPS))


def _strip(forecast: Forecast) -> dict[str, Any]:
    """``MEAN_STRIP_BINS`` bins of weight by prediction, on a log axis when every prediction is
    above zero."""
    x, weight = forecast.mean, forecast.weight
    lo, hi = float(np.min(x)), float(np.max(x))
    log = lo > 0.0
    if hi > lo:
        spaced = np.geomspace if log else np.linspace
        edges = spaced(lo, hi, MEAN_STRIP_BINS + 1)
        counts, _ = np.histogram(x, bins=edges, weights=weight)
    else:
        edges, counts = np.array([lo, hi]), np.array([float(np.sum(weight))])
    return {"edges": edges, "weight": counts, "log": log}


def _suggested(forecast: Forecast, kind: str) -> list[float]:
    """Exceedance reliability's suggested thresholds: the outcome's points at
    ``THRESHOLD_SUGGESTIONS`` of the rows, each to two significant figures; 1, 2 and 3 for
    counts."""
    if kind == "count":
        return list(_COUNT_SUGGESTIONS)
    order = np.argsort(forecast.response, kind="stable")
    share = np.cumsum(forecast.mass[order]) / float(np.sum(forecast.mass))
    at = np.minimum(np.searchsorted(share, THRESHOLD_SUGGESTIONS), len(order) - 1)
    rounded = [float(f"{value:.2g}") for value in forecast.response[order][at]]
    return list(dict.fromkeys(rounded))


def _reliability_json(chart: Any, forecast: Forecast) -> dict[str, Any]:
    """The library's staircase JSON, its notes left out and its unit and weight reading in the
    card's words; a count's Pearson dispersion is then read against its own law
    (``_count_dispersion``)."""
    payload = chart.to_json()
    payload["notes"] = []
    payload["unit"] = _unit_label(forecast)
    payload["weight_reading"] = _WEIGHT_READINGS.get(payload["weight_reading"], "prior")
    return payload


def _staircase(
    forecast: Forecast,
    source: ReplicateSource,
    build: Callable[[NDArray[np.float64]], Sampler] | None,
    split: _Split,
    score: str | None,
) -> tuple[Any, ReplicateSource]:
    """The chart with its band drawn from ``source``'s replicates (none when ``build`` is
    ``None``); a held-out pass whose draws leave the family's domain is drawn again from the
    model law, with the sentence that says so."""

    def chart(at: ReplicateSource) -> Any:
        drawn = forecast
        if build is not None:
            drawn = forecast.with_sampler(_counted(at, build), source=at.kind)
        return mean_reliability(
            drawn, score=score, n_redraws=at.count, seed=at.seed, alpha=CHECK_ALPHA
        )

    try:
        return chart(source), source
    except _NotSampled as unsampled:
        fallback = _known(split, unsampled.note)
    except UnrepresentableLawError:
        fallback = _known(split, _UNSIMULATED_ROWS)
    return chart(fallback), fallback


def _law_sampler(
    family: Any, rows: Any, *, each_occurrence: bool = False
) -> Callable[[NDArray[np.float64]], Callable[[np.random.Generator], Any]]:
    """Each replicate's sampler at its parameters, as the forecast's own law draws: the
    family's own generator, else each occurrence through the quantile function. A row of
    frequency weight ``m`` draws the mean of its ``m`` occurrences, or with ``each_occurrence``
    the ``m`` outcomes themselves in turn, all at the row's parameters of that replicate: then
    the sampler gives them in pieces of ``_OCCURRENCE_BLOCK`` occurrences, each drawn at its
    rows' parameters as the next piece of the same stream, so nothing holds every occurrence."""
    raw_weights = np.asarray(rows.weights, dtype=np.float64)
    precision = (
        np.ones(len(raw_weights), dtype=np.float64) if rows.semantics == "case" else raw_weights
    )
    mass = raw_weights if rows.semantics == "frequency" else np.ones(len(raw_weights))
    quantile: list[Any] = []

    def at(theta: NDArray[np.float64], precision: NDArray, mass: NDArray) -> Sampler:
        draw = _direct_sampler(family, theta, precision)
        if draw is not None:
            return draw
        if not quantile:
            quantile.append(_row_law(family, rows.prior_law)[1])
        return _occurrence_sampler(quantile[0], theta, mass)

    if not each_occurrence or np.all(mass == 1.0):
        return lambda theta: at(theta, precision, mass)
    # Whole counts: a split of other frequency weights is refused before it is read.
    ends = np.cumsum(np.rint(mass).astype(np.int64))
    total = int(ends[-1])

    def pieces(theta: NDArray[np.float64]) -> Callable[[np.random.Generator], Any]:
        def draw(rng: np.random.Generator) -> Iterator[NDArray[np.float64]]:
            for start in range(0, total, _OCCURRENCE_BLOCK):
                stop = min(start + _OCCURRENCE_BLOCK, total)
                each = np.searchsorted(ends, np.arange(start, stop), side="right")
                unit = np.ones(stop - start)
                yield np.asarray(at(theta[each], unit, unit)(rng), dtype=np.float64)

        return draw

    return pieces


def _count_dispersion(forecast: Forecast, variance: NDArray[np.float64]) -> float | None:
    """Return Pearson dispersion ``sum w (y - m)^2 / V`` for counts using the family's ``variance``.

    Values near 1 indicate dispersion consistent with the fitted count law (for example
    ``V = m + m^2 / theta`` for NB2); the default Poisson score uses ``V = m``, which an
    overdispersed count model exceeds.
    """
    denom = (
        float(
            np.sum(
                forecast.weight
                if forecast.exposure is None
                else forecast.weight / forecast.exposure
            )
        )
        if forecast.weight_reading == "case"
        else float(np.sum(forecast.mass))
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        squared = forecast.weight * (forecast.response - forecast.mean) ** 2 / variance
        value = float(np.sum(squared) / denom)
    return value if np.isfinite(value) else None


def _band_notes(chart: Any) -> list[str]:
    return [] if chart.lower is not None else [_NO_BAND]


def mean_body(
    model: Any, fit: Any, dataset: EvaluationDataset, *, scored: Any = None
) -> dict[str, Any]:
    """``check_mean``: the staircase of the outcome on ``model``'s predicted Mean on ``dataset``.

    ``model`` is a SuperLSS or the editor's view of one; ``scored``, its fitted model as a caller
    captured it (``model``'s own when omitted), is the model read; ``fit`` is the fit whose
    posterior a held-out band draws (:func:`replicate_source`; ``scored`` when ``None``).
    """
    try:
        return _mean(model, fit, dataset, scored)
    except CheckUnavailable as unavailable:
        return _unavailable(unavailable.reason)
    except UnrepresentableLawError:
        return _unavailable(_UNREPRESENTED_LAW)


def _mean(model: Any, fit: Any, dataset: EvaluationDataset, scored: Any) -> dict[str, Any]:
    scored = _scored(model) if scored is None else scored
    reason = _refusal("check_mean", model, scored, dataset)
    if reason is not None:
        raise CheckUnavailable(reason)
    split = _read("check_mean", scored, dataset)
    forecast = Forecast.from_model(
        _library_model(scored),
        dataset.X,
        split.y,
        sample_weight=dataset.sample_weight,
        offsets=dataset.offset,
    )
    score = forecast.default_score
    undefined = _score_reason(score, forecast, dataset.label)
    if undefined is not None:
        raise CheckUnavailable(undefined)
    _steps(forecast)
    source = _source(scored, scored if fit is None else fit, dataset, split)
    build = None if forecast.sampler is None else _law_sampler(scored.family, split.rows)
    chart, used = _staircase(forecast, source, build, split, None)
    kind = response_kind(scored.family)
    reliability = _reliability_json(chart, forecast)
    if kind == "count":
        variance = np.asarray(scored.family.variance(split.estimate))
        reliability["pearson_dispersion"] = _count_dispersion(forecast, variance)
    body = {
        **used.fields(),
        "reliability": reliability,
        "strip": _strip(forecast),
        "response": {"kind": kind, "suggested": _suggested(forecast, kind)},
        "score_label": score_label(score),
        "unit_label": _unit_label(forecast),
        "notes": _band_notes(chart),
    }
    return _answered(body, outside=int(chart.outside or 0), cells=chart.n_steps)


def _event_sampler(
    family: Any, split: _Split, threshold: float, chance: NDArray, mass: NDArray
) -> Callable[[NDArray[np.float64]], Sampler] | None:
    """Each replicate's events at its parameters, or ``None`` when the rows cannot be redrawn.

    A row of mass 1 redraws its outcome from its law and reads the event of it, which is
    ``Bernoulli(p_b)`` exactly and needs no tail chance per replicate. A row of whole mass ``m``
    stands for ``m`` rows, whose share at least ``t`` is ``Binomial(m, p_b) / m``.
    """
    rows = split.rows
    if np.all(mass == 1.0):
        law = _law_sampler(family, rows)

        def events(theta: NDArray[np.float64]) -> Sampler:
            draw = law(theta)
            return lambda rng: (draw(rng) >= threshold).astype(np.float64)

        return events
    trials = np.rint(mass)
    if not np.array_equal(trials, mass):
        return None
    count = trials.astype(np.int64)

    def shares(theta: NDArray[np.float64]) -> Sampler:
        at = chance
        if theta is not split.estimate:
            at = exceedance_probability(family, theta, threshold, rows.prior_law)
        return lambda rng: _generated(rng.binomial, count, at) / mass

    return shares


def exceedance_body(
    model: Any, fit: Any, dataset: EvaluationDataset, threshold: float, *, scored: Any = None
) -> dict[str, Any]:
    """``check_exceedance``: the staircase of the event "at least ``threshold``" on each row's
    chance of it, read under the Brier score.

    Each retained row is read once, as :func:`reliability_curve` reads a binary forecast: a
    frequency weight is its mass, a prior weight part of its law. Replicate ``b`` of a row of
    mass ``m`` is ``Binomial(m, p_b) / m``, ``p_b`` its chance at replicate ``b``'s parameters
    (``_event_sampler``). ``model``, ``fit`` and ``scored`` are read as :func:`mean_body`
    reads them.
    """
    try:
        return _exceedance(model, fit, dataset, float(threshold), scored)
    except CheckUnavailable as unavailable:
        return _unavailable(unavailable.reason)
    except UnrepresentableLawError:
        return _unavailable(_UNREPRESENTED_LAW)


def _exceedance(
    model: Any, fit: Any, dataset: EvaluationDataset, threshold: float, scored: Any
) -> dict[str, Any]:
    if not np.isfinite(threshold):
        raise ValueError(f"the threshold must be a finite number; got {threshold!r}")
    scored = _scored(model) if scored is None else scored
    reason = _refusal("check_exceedance", model, scored, dataset)
    if reason is not None:
        raise CheckUnavailable(reason)
    split = _read("check_exceedance", scored, dataset)
    rows, family = split.rows, scored.family
    event = (np.asarray(rows.response) >= threshold).astype(np.float64)
    named = {"split": dataset.label, "threshold": number_text(threshold)}
    # Outcomes all on one side of t still test the chances, which say how many should cross it.
    notes = [_NO_EVENT.format(**named)] if not np.any(event) else []
    notes += [_ALL_EVENTS.format(**named)] if np.all(event) else []
    chance = exceedance_probability(family, split.estimate, threshold, rows.prior_law)
    raw_weights = np.asarray(rows.weights, dtype=np.float64)
    if rows.semantics == "frequency":
        mass = raw_weights
        forecast = Forecast.from_arrays(
            chance,
            event,
            sample_weight=None if np.all(mass == 1.0) else mass,
            weight_semantics="frequency",
        )
    elif rows.semantics == "case":
        mass = np.ones(len(raw_weights), dtype=np.float64)
        forecast = Forecast.from_arrays(
            chance,
            event,
            sample_weight=None if np.all(raw_weights == 1.0) else raw_weights,
            weight_semantics="case",
        )
    else:
        mass = np.ones(len(raw_weights), dtype=np.float64)
        forecast = Forecast.from_arrays(
            chance,
            event,
            sample_weight=None,
            weight_semantics="frequency",
        )
    _steps(forecast)
    source = _source(scored, scored if fit is None else fit, dataset, split)
    drawn = _event_sampler(family, split, threshold, chance, mass)
    chart, used = _staircase(forecast, source, drawn, split, "squared_error")
    body = {
        **used.fields(),
        "reliability": _reliability_json(chart, forecast),
        "strip": _strip(forecast),
        "threshold": threshold,
        "event_label": f"at least {named['threshold']}",
        "score_label": "Brier score",
        "unit_label": _unit_label(forecast),
        "notes": notes + _band_notes(chart),
    }
    return _answered(body, outside=int(chart.outside or 0), cells=chart.n_steps)


# --------------------------------------------------------------------------- #
# Edit against fit
# --------------------------------------------------------------------------- #


class _Weighed(NamedTuple):
    """Row positions and weights read by "Split the gap by", matching a :class:`Forecast`."""

    positions: NDArray[np.intp]
    weight: NDArray[np.float64]


def weighed_rows(scored: Any, dataset: EvaluationDataset, split: _Split) -> Forecast | _Weighed:
    """Return row positions and weights for segment splitting.

    Uses a :class:`Forecast` when the family defines a predicted Mean, and the retained rows'
    own weights otherwise.
    """
    if not isinstance(scored.family, DefaultPredictionFamily):
        weight = np.asarray(split.rows.weights, dtype=np.float64)
        return _Weighed(split.rows.positions, weight)
    asked = {"sample_weight": dataset.sample_weight, "offsets": dataset.offset}
    return Forecast.from_model(_library_model(scored), dataset.X, split.y, **asked)


class _Groups(NamedTuple):
    """ "Split the gap by"'s groups: each input row's group, an index into ``names``, the groups'
    names in the table's order, and whether the column was read by level or cut into bands of
    numbers. Rows are grouped by index, never by name, so two groups whose names read alike
    stay apart."""

    codes: NDArray[np.int64]
    names: list[str]
    kind: Literal["levels", "number"]


def _distinct_texts(values: Sequence[Any]) -> list[str]:
    """Each value as the table writes it (``_label_text``); numbers whose short texts coincide
    are written in full, the shortest text that reads back as each."""
    texts = [_label_text(value) for value in values]
    shared = pd.Series(texts).duplicated(keep=False).to_numpy()
    return [
        repr(float(value)) if alike and isinstance(value, float | np.floating) else text
        for value, text, alike in zip(values, texts, shared, strict=True)
    ]


def _groups(dataset: EvaluationDataset, column: str, forecast: Forecast | _Weighed) -> _Groups:
    """Each row's group of ``column``: a level as given, or for a numeric column of more than
    ``COMPARE_MAX_SEGMENTS`` values one of ``COMPARE_NUMBER_BANDS`` bands of equal weight; a
    missing value is ``"(missing)"``, the last group."""
    frame = as_eager_frame(dataset.X)
    if column not in frame.columns:
        raise CheckUnavailable(_NO_COLUMN.format(column=column))
    values = np.asarray(frame.column_array(column))
    missing = np.asarray(pd.isna(values), dtype=bool)
    present = pd.unique(values[~missing])
    codes = np.empty(len(values), dtype=np.int64)
    if len(present) <= COMPARE_MAX_SEGMENTS:
        ordered = sorted(present, key=lambda value: (str(type(value)), value))
        index = {value: code for code, value in enumerate(ordered)}
        codes[~missing] = [index[value] for value in values[~missing]]
        names, kind = _distinct_texts(ordered), "levels"
    elif values.dtype.kind not in "iuf":
        raise CheckUnavailable(
            _WIDE_COLUMN.format(column=column, count=len(present), limit=COMPARE_MAX_SEGMENTS)
        )
    else:
        numbers = values.astype(np.float64)[~missing]
        band = np.searchsorted(_band_cuts(values.astype(np.float64), missing, forecast), numbers)
        used, inverse = np.unique(band, return_inverse=True)
        codes[~missing] = inverse
        ends = [(numbers[band == k].min(), numbers[band == k].max()) for k in used]
        lows, highs = (
            _distinct_texts([lo for lo, _ in ends]),
            _distinct_texts([hi for _, hi in ends]),
        )
        names, kind = [f"{lo} to {hi}" for lo, hi in zip(lows, highs, strict=True)], "number"
    codes[missing] = len(names)
    return _Groups(codes, names + ([_MISSING] if np.any(missing) else []), kind)


def _band_cuts(
    numbers: NDArray, missing: NDArray, forecast: Forecast | _Weighed
) -> NDArray[np.float64]:
    """The values that cut ``COMPARE_NUMBER_BANDS`` bands of equal weight from the retained rows
    with a value; none when no row of weight has one, so every value is one band of no weight."""
    kept = forecast.positions[~missing[forecast.positions]]
    if kept.size == 0:
        return np.empty(0)
    order = np.argsort(numbers[kept], kind="stable")
    share = np.cumsum(forecast.weight[np.searchsorted(forecast.positions, kept)][order])
    steps = np.arange(1, COMPARE_NUMBER_BANDS) / COMPARE_NUMBER_BANDS
    return numbers[kept][order][np.searchsorted(share / share[-1], steps)]


def _segments(
    groups: _Groups, by_segment: Any, forecast: Forecast | _Weighed
) -> list[dict[str, Any]]:
    """A row per group in the table's order: its rows, weight and difference; a group with no
    row of positive weight reads ``None``."""
    kept = groups.codes[forecast.positions]
    weights = pd.Series(forecast.weight).groupby(kept).sum()
    table = {} if by_segment is None else {int(code): row for code, row in by_segment.iterrows()}
    segments = []
    for code, label in enumerate(groups.names):
        row = table.get(code)
        numbers = (
            {"n": 0, "mean_diff": None, "se": None, "t": None}
            if row is None
            else {"n": int(row["n"]), **{key: row[key] for key in ("mean_diff", "se", "t")}}
        )
        segments.append({"label": label, **numbers, "weight": float(weights.get(code, 0.0))})
    return segments


def _pinball_gap(a: NDArray, b: NDArray, y: NDArray, level: float) -> NDArray[np.float64]:
    """``rho(a, y) - rho(b, y)`` for the quantile score ``rho(q, y) = (1{y <= q} - level)(q - y)``,
    which each elementary score integrates to, formed without subtracting two losses: it is
    ``1{y <= a}(a - y) - 1{y <= b}(b - y) - level (a - b)``, whose first part is ``a - b`` or 0
    when ``y`` lies on one side of both quantiles and is at most ``|a - b|`` between them."""
    below_a = (y <= a).astype(np.float64)
    below_b = (y <= b).astype(np.float64)
    near = np.where(below_a == below_b, below_a * (a - b), below_a * (a - y) - below_b * (b - y))
    return near - level * (a - b)


def _quantile_segments(
    segments: list[dict[str, Any]],
    codes: NDArray,
    gap: NDArray,
    mass: NDArray,
    *,
    case_weighted: bool = False,
) -> list[dict[str, Any]]:
    """The split's table under one quantile score: each group's paired difference over its
    rows, as the level's total reads every row; its label and weight are the mean table's."""
    from superglm.distributional.checks.compare import _paired_summary
    from superglm.evaluation._moments import PairedUnits, paired_summary

    table = []
    for code, segment in enumerate(segments):
        inside = codes == code
        numbers: dict[str, Any] = {"n": 0, "mean_diff": None, "se": None, "t": None}
        if np.any(inside):
            if case_weighted:
                summary = paired_summary(
                    gap[inside],
                    PairedUnits(mass[inside], np.ones(int(np.count_nonzero(inside)), dtype=float)),
                )
                numbers = {key: summary[key] for key in ("mean_diff", "se", "t", "n")}
            else:
                numbers = _paired_summary(gap[inside], mass[inside])
        table.append({**segment, **numbers})
    return table


def _quantile_mode(
    scored: Any,
    reference: Any,
    dataset: EvaluationDataset,
    y: NDArray,
    split: tuple[NDArray, list[dict[str, Any]]] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """The quantile Murphy diagram at each of ``COMPARE_QUANTILES`` with its total, the quantile
    score's paired difference, or ``None`` and the reason the mode is left out. Each model's
    rows and parameters are read once and its quantiles once per level, and each diagram is the
    one ``compare(..., murphy_quantile=level)`` draws from them. ``split``, each input row's
    group and the mean table, gives each level its own table (``segments``)."""
    from superglm.distributional.checks.compare import _paired_summary, _quantiles_at
    from superglm.distributional.checks.scores import _scoring_rows
    from superglm.evaluation._moments import PairedUnits, paired_summary
    from superglm.evaluation.murphy import _default_thresholds, _murphy_diagram

    if response_kind(scored.family) == "count":
        return None, _COUNT_QUANTILES
    if not all(isinstance(m.family, DistributionFunctionFamily) for m in (scored, reference)):
        return None, _NO_QUANTILES
    asked = {"sample_weight": dataset.sample_weight, "offsets": dataset.offset}
    rows = [_scoring_rows(model, dataset.X, y, **asked) for model in (scored, reference)]
    response, mass = rows[0].response, rows[0].aggregation_mass
    case_weighted = rows[0].resolved.provenance.contract.semantics == "case"
    obs_mass = np.ones(response.size, dtype=np.float64) if case_weighted else None
    scored_at, reference_at = (
        _quantiles_at(model, at, COMPARE_QUANTILES)
        for model, at in zip((scored, reference), rows, strict=True)
    )
    curves = {}
    for level, a, b in zip(COMPARE_QUANTILES, scored_at, reference_at, strict=True):
        diagram = _murphy_diagram(
            a,
            b,
            response,
            level=level,
            thresholds=_default_thresholds(
                response, a, b, aggregation_mass=mass, continuous_weights=case_weighted
            ),
            aggregation_mass=mass,
            observation_mass=obs_mass,
            alpha=CHECK_ALPHA,
            seed=CHECK_SEED,
        )
        gap = _pinball_gap(a, b, response, level)
        if obs_mass is not None:
            summary = paired_summary(gap, PairedUnits(mass, obs_mass))
            total = {key: summary[key] for key in ("mean_diff", "se", "t", "n")}
        else:
            total = _paired_summary(gap, mass)
        curves[str(level)] = {**diagram.to_json(), "total": total}
        if split is not None:
            codes, segments = split
            table = _quantile_segments(
                segments, codes[rows[0].positions], gap, mass, case_weighted=case_weighted
            )
            curves[str(level)]["segments"] = table
    return {"levels": list(COMPARE_QUANTILES), "curves": curves}, None


def compare_body(
    edited: Any,
    fitted_model: Any,
    dataset: EvaluationDataset,
    by: str | None,
    *,
    scored: Any = None,
) -> dict[str, Any]:
    """``check_compare``: ``edited`` against ``fitted_model`` on ``dataset``'s rows.

    The difference is edited minus fitted per unit of weight under the family's score: below
    zero these rows prefer the edit. The body holds the mean Murphy diagram, the power sweep,
    the quantile diagram at each of ``COMPARE_QUANTILES`` (none for counts), with ``by`` the
    difference per group of that column of the rows, and ``threshold_mode``, whether the By
    threshold mode reads these rows (:func:`~superglm.editor.threshold_checks.threshold_mode`). ``scored`` is ``edited``'s fitted
    model as a caller captured it (``edited``'s own when omitted); one that is ``fitted_model``
    itself has no edit, and the body says so.
    """
    try:
        return _compare(edited, fitted_model, dataset, by, scored)
    except CheckUnavailable as unavailable:
        return _unavailable(unavailable.reason)
    except UnrepresentableLawError:
        return _unavailable(_UNREPRESENTED_LAW)


def _compare_quantiles(
    edited: Any,
    scored: Any,
    reference: Any,
    dataset: EvaluationDataset,
    by: str | None,
    read: _Split,
) -> dict[str, Any]:
    """Build an Edit-against-fit payload for a family without a predicted Mean.

    Scores the comparison using the quantile score at the first level of ``COMPARE_QUANTILES``
    (the median) and leaves ``mean`` as ``None`` with ``mean_reason``.
    """
    from superglm.editor.threshold_checks import threshold_mode  # it imports this module

    weighed, split = weighed_rows(scored, dataset, read), None
    if by is not None:
        groups = _groups(dataset, by, weighed)
        split = (groups.codes, _segments(groups, None, weighed))
    quantile, reason = _quantile_mode(scored, reference, dataset, read.y, split)
    if quantile is None:
        raise CheckUnavailable(reason or _NO_QUANTILES)
    level = COMPARE_QUANTILES[0]
    curve = quantile["curves"][str(level)]
    segments = None
    if by is not None:
        segments = {"column": by, "kind": groups.kind, "segments": curve["segments"]}
    body = {
        "fitted_rows": dataset.name == _FIT_ROWS,
        "score": "quantile",
        "score_label": f"Quantile score at {level:.0%}",
        "unit_label": _unit_label(weighed),
        "overall": curve["total"],
        "power_sweep": [],
        "mean": None,
        "mean_reason": _NO_MEAN_MODE.format(why=no_mean(scored.family)),
        "quantile": quantile,
        "quantile_reason": None,
        "by": segments,
        "threshold_mode": threshold_mode(edited, dataset, scored=scored),
        "notes": [],
    }
    return _answered(body, outside=0, cells=len(curve["thresholds"]))


def _compare(
    edited: Any, fitted_model: Any, dataset: EvaluationDataset, by: str | None, scored: Any
) -> dict[str, Any]:
    from superglm.editor.threshold_checks import threshold_mode  # it imports this module

    scored = _scored(edited) if scored is None else scored
    reference = _scored(fitted_model)
    if scored is reference:
        raise CheckUnavailable(_NO_EDIT)
    reason = _refusal("check_compare", edited, scored, dataset)
    if reason is not None:
        raise CheckUnavailable(reason)
    read = _read("check_compare", scored, dataset)
    _read("check_compare", reference, dataset)
    if not isinstance(scored.family, DefaultPredictionFamily):
        return _compare_quantiles(edited, scored, reference, dataset, by, read)
    y = read.y
    asked = {"sample_weight": dataset.sample_weight, "offsets": dataset.offset}
    forecasts = [
        Forecast.from_model(_library_model(model), dataset.X, y, **asked)
        for model in (scored, reference)
    ]
    score = forecasts[0].default_score
    for forecast in forecasts:
        undefined = _score_reason(score, forecast, dataset.label)
        if undefined is not None:
            raise CheckUnavailable(undefined)
    groups = None if by is None else _groups(dataset, by, forecasts[0])
    comparison = compare(
        *forecasts,
        by=None if groups is None else groups.codes,
        murphy="mean",
        alpha=CHECK_ALPHA,
        seed=CHECK_SEED,
    )
    payload = comparison.to_json()
    segments, split = None, None
    if groups is not None:
        segments = _segments(groups, comparison.by_segment, forecasts[0])
        split = (groups.codes, segments)
    quantile, quantile_reason = _quantile_mode(scored, reference, dataset, y, split)
    sweep = [
        {**entry, "score": score_label(BregmanScore(entry["power"])), "note": None}
        for entry in payload["power_sweep"]
    ]
    heavy = any(entry["heavy_tail"] and entry["power"] == score.power for entry in sweep)
    body = {
        "fitted_rows": dataset.name == _FIT_ROWS,
        "score": payload["score"],
        "score_label": score_label(score),
        "unit_label": _unit_label(forecasts[0]),
        "overall": payload["overall"],
        "power_sweep": sweep,
        "mean": {**payload["murphy"], "unit": _unit_label(forecasts[0])},
        "quantile": quantile,
        "quantile_reason": quantile_reason,
        "by": None if groups is None else {"column": by, "kind": groups.kind, "segments": segments},
        "threshold_mode": threshold_mode(edited, dataset, scored=scored),
        "notes": [_HEAVY_TAIL.format(score=score_label(score))] if heavy else [],
    }
    return _answered(body, outside=0, cells=len(payload["murphy"]["thresholds"]))


def report_body(
    report: str,
    model: Any,
    dataset: EvaluationDataset,
    graph_inputs: Sequence[str],
    *,
    scored: Any = None,
    fit: Any = None,
    against: Any = None,
) -> dict[str, Any]:
    """The body of one of ``MEAN_REPORTS``, as ``checks.check_body`` asks it: a threshold's text
    for Exceedance reliability, a column (or none) for Edit against fit, which compares
    ``model`` with ``against``, the fitted model (no edit when ``None``)."""
    if report == "check_mean":
        return mean_body(model, fit, dataset, scored=scored)
    if report == "check_exceedance":
        return exceedance_body(model, fit, dataset, float(graph_inputs[0]), scored=scored)
    if against is None:
        return _unavailable(_NO_EDIT)
    return compare_body(
        model, against, dataset, graph_inputs[0] if graph_inputs else None, scored=scored
    )


__all__ = [
    "COMPARE_MAX_SEGMENTS",
    "COMPARE_NUMBER_BANDS",
    "COMPARE_QUANTILES",
    "MEAN_DRAWS",
    "MEAN_MAX_STEPS",
    "MEAN_OUTCOME_SEED",
    "MEAN_REPORTS",
    "MEAN_SEED",
    "MEAN_STRIP_BINS",
    "THRESHOLD_SUGGESTIONS",
    "ReplicateSource",
    "compare_body",
    "exceedance_body",
    "exceedance_probability",
    "mean_body",
    "replicate_source",
    "report_body",
    "response_kind",
    "split_columns",
]
