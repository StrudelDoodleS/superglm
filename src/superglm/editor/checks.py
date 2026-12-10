"""The editor's checks of a SuperLSS's or a splice's predicted distribution on one split.

Each check reads the split through the library's own builders and holds its
flag to one band for the whole check, so its chance does not grow with the
points or cells read. Every band is a consistency band: where a model that
fits keeps the whole check (Dimitriadis, Gneiting and Jordan 2021). The five
the overview shows by default:

* ``check_qq``: the sorted randomised quantile residuals (Dunn and Smyth 1996)
  against the equal local levels band, mapped to the normal scale;
* ``check_pit``: the PIT histogram, each bin against its binomial band;
* ``check_calibration``: the realised exceedance of each predicted quantile
  against its binomial band, over the grid;
* ``check_ae``: actual over expected by band of the predicted Mean and by each
  input, each group's ratio scored on a gamma of its own spread, so one ``z`` means
  the same for a group of one row and one of thousands (:func:`_ae_scores`), and its
  interval leaving out 1 where that score passes ``z`` (:func:`_ae_interval`);
* ``check_residuals``: the mean, SD and skewness of the quantile residuals in
  each bin of the predicted Mean and of each input (Fasiolo, Nedellec, Goude
  and Wood 2020), each against its exact null law
  (:func:`superglm.stats.normal_moment_bands`).

``check_mean``, Mean reliability, is also shown by default, and Exceedance reliability
(``check_exceedance``) and Edit against fit (``check_compare``) are added by a user; their
bodies are :mod:`superglm.editor.mean_checks`'s. Calibration by threshold
(``check_threshold_calibration``) is added by a user too, and Edit against fit's By threshold
mode (``check_compare_threshold``) is a facet of its graph (``GRAPH_FACETS``); their bodies are
:mod:`superglm.editor.threshold_checks`'s, read only when their view is opened.

Two more read inputs a user picks (``INPUT_CHECKS``):

* ``check_residual_map``: the mean residual over a grid of two inputs, each
  cell's ``z = mean sqrt(n)`` against one bound for every cell;
* ``check_worm``: one detrended Q-Q plot per group of one input (van Buuren
  and Fredriks 2001), each against the equal local levels band at one local
  level for every panel, beside the groups' Q-statistics.

The bands' levels depend on the rows. On the rows the model was fitted on they
are the known-parameter levels: the equal local levels band
(:func:`superglm.stats.equal_local_levels_band`), Bonferroni's binomial band and
moment bands at ``CHECK_ALPHA / (2 cells)`` in each tail, and ``z = Phi^{-1}(1 -
CHECK_ALPHA / (2 cells))``; the worm plot's local level over several panels is
Barnard's rule over seeded replicates of uniforms at the panels' sizes, and its
Q-statistics' cut the same rule over seeded replicates of normals. The fit
absorbs part of the noise there, so these are conservative (Durbin 1973; Weine,
McPeek and Abney 2023).

On any other split the fit's own noise is shared by every row, so the
known-parameter bands flag a correct model more often than ``CHECK_ALPHA``, by
an amount set by the ratio of the split's rows to the fit's (West 1996). There
each level comes from a holdout predictive check (Moran, Blei and Ranganath
2024; Li and Huggins 2024): :func:`null_replicates` draws ``CHECK_DRAWS``
coefficient sets from the fit's posterior, simulates the split's responses
under each, scores every replicate with the fitted model exactly as the split
is scored, and each check's level is Barnard's Monte Carlo level of its
replicates' statistic (Barnard 1963, as Myllymaki et al. 2017 describe it;
:func:`superglm.stats.monte_carlo_level`). The band is drawn at that level and
the flag is read from the drawn band. A flag on a held-out split means the
model's predictions miss new rows by more than the fit's uncertainty explains:
either the model's form is wrong, or its estimates are too noisy for the data
(many coefficients for the fitted rows, or a very small fit). Noisy estimates
fall back toward the average on new rows, which replicates drawn around the
fitted coefficients do not show. The level holds about ``CHECK_ALPHA`` for a
correctly specified model only when its coefficients are few for its rows.
Where the fit's uncertainty cannot be sampled, or the rows cannot be simulated,
the band keeps the known-parameter level and the body says which.

A body is JSON-clean: a value with no finite number is ``None``. A check the
model or split cannot answer is the unavailable body, whose ``reason`` is a
sentence the page shows.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np
import scipy.linalg
import scipy.spatial
from numpy.typing import NDArray
from scipy import special, stats

from superglm._frame import EagerFrame, as_eager_frame
from superglm._quantile_tails import residual_tails
from superglm.distributional.api import SuperLSS
from superglm.distributional.checks.binned import _Binning, _cell_means, _covariate_bins
from superglm.distributional.checks.calibration import (
    _VARIANCE_DRAWS,
    ActualExpected,
    _actual_expected,
    _retained_rows,
    _row_law,
    _row_variance,
    calibration_payload,
)
from superglm.distributional.checks.pit import pit_payload
from superglm.distributional.family import (
    AtomFamily,
    DefaultPredictionFamily,
    DistributionFunctionFamily,
    VarianceFamily,
)
from superglm.distributional.kernels._common import UnrepresentableLawError
from superglm.distributional.posterior import (
    PosteriorDraws,
    _spliced,
    posterior_draws,
    posterior_parameters,
)
from superglm.distributional.residuals import (
    _PROBABILITY_CEILING,
    _PROBABILITY_FLOOR,
    ResidualSet,
    _law_windows,
    _log_tails,
    _quantiles,
    _residual_rng,
    _ResidualSample,
    _sample_residuals,
    compute_residuals,
    replication_sample,
)
from superglm.distributional.response import response_spec
from superglm.distributional.weights import resolve_likelihood_weights
from superglm.editor.errors import no_quote_message
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.lss.validation import lss_rows_reason
from superglm.editor.lss.view import LSSModelView, is_lss, lss_key
from superglm.editor.splice.rows import splice_outcomes, splice_predictors, splice_rows_reason
from superglm.editor.splice.view import SpliceModelView, is_splice
from superglm.evaluation._law import distribution_function_reason
from superglm.features.categorical import Categorical
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.random_effect import RandomEffect
from superglm.model.base import NoPredictedMeanError
from superglm.stats.bands import (
    _EPS,
    _LEAST_NORMAL,
    _LOG_BELOW,
    MOMENT_MIN_ROWS,
    _binomial_cell_levels,
    _dagostino,
    _frozen,
    _log_band_lower,
    _log_chi2_tails,
    _monte_carlo_order_statistic_level,
    _monte_carlo_rank,
    _order_statistic_levels,
    _sd_edges,
    _stored_median,
    band_at_level,
    bonferroni_binomial_band,
    equal_local_levels_band,
    monte_carlo_level,
    normal_moment_bands,
    normal_moment_levels,
)

#: The checks the overview shows by default, in the order it asks them: cheapest first. Actual
#: over expected and Mean reliability read no simulated replicates; the first simulated check
#: pays for the replicates the others share.
CHECK_REPORTS = (
    "check_ae",
    "check_mean",
    "check_pit",
    "check_residuals",
    "check_calibration",
    "check_qq",
)
#: The checks a user adds, each with the number of the model's inputs it reads.
INPUT_CHECKS: Mapping[str, int] = MappingProxyType({"check_residual_map": 2, "check_worm": 1})
#: The checks a user adds, each with what its arguments are and how many it takes: the model's
#: inputs, a threshold's text, or a column of the split's rows.
GRAPH_ARGUMENTS: Mapping[str, tuple[str, int, int]] = MappingProxyType(
    {
        "check_residual_map": ("columns", 2, 2),
        "check_worm": ("columns", 1, 1),
        "check_exceedance": ("threshold", 1, 1),
        "check_compare": ("split", 0, 1),
        "check_threshold_calibration": ("none", 0, 0),
    }
)
#: Views a graph holds beside its own body, each the graph it belongs to: it reads that graph's
#: arguments, is never offered or added on its own, and is asked only while it is shown.
GRAPH_FACETS: Mapping[str, str] = MappingProxyType({"check_compare_threshold": "check_compare"})
#: The checks :mod:`superglm.editor.mean_checks` answers, which draw their own replicates.
_MEAN_REPORTS = frozenset({"check_mean", "check_exceedance", "check_compare"})
#: The views :mod:`superglm.editor.threshold_checks` answers (its ``THRESHOLD_REPORTS``), which
#: draw their own redraws.
_THRESHOLD_REPORTS = frozenset({"check_threshold_calibration", "check_compare_threshold"})
#: The default checks whose held-out level the split's one simulation gives
#: (:func:`null_replicates`).
SIMULATED_REPORTS = tuple(report for report in CHECK_REPORTS if report not in _MEAN_REPORTS)
#: Global level of each check: a calibrated model is flagged with chance at most this.
CHECK_ALPHA = 0.05
#: Seed of the randomised residuals, any simulated variance and the replicates, for every model.
CHECK_SEED = 42
#: Replicates behind a held-out split's levels: at ``CHECK_ALPHA`` Barnard's rule reads the 5th.
CHECK_DRAWS = 99
#: Bins of the PIT histogram.
PIT_BINS = 20
#: Bins of the predicted Mean and of each numeric input in actual over expected.
AE_BINS = 10
#: Bins of the predicted Mean and of each numeric input in residuals by input: actual over
#: expected's, so the two views read bin for bin.
RESIDUAL_BINS = AE_BINS
#: Bins of each numeric axis of the residual map; an axis by level has one per level.
MAP_BINS = (8, 8)
#: Cells the residual map draws at most: a 256 by 256 grid, whose cells are 4 px a side, the
#: least a colour can be told and a pointer land on, in a 1,024 px square, the plot of a
#: full-HD window. A grid of two inputs by level past it is refused before it is allocated.
MAP_MAX_CELLS = 256 * 256
#: Equal-count groups of a numeric input in the worm plot; an input by level has one per level.
WORM_GROUPS = 4
#: Order statistics a worm panel sends evenly spaced, beside its ends; it sends at most as many
#: of those outside its band, beside the farthest beyond each edge.
WORM_DISPLAY_POINTS = 200
#: Panels the worm plot draws at most: ten rows of three at the least panel height, a page of
#: about 1,700 px with the Q-statistics table, past which its panels are no longer compared. An
#: input of more levels is refused before its panels are cut.
WORM_MAX_PANELS = 30
#: Lowest and highest order statistics a worm panel always sends.
_WORM_ENDS = 5
#: Rows a worm group needs for its kurtosis to be read: Anscombe and Glynn's transform is stated
#: from 20 rows (D'Agostino, Belanger and D'Agostino 1990).
_KURTOSIS_MIN_ROWS = 20
#: The worm plot's Q-statistics, each a moment's score under its null.
_Q_COLUMNS = ("mean_z", "variance_z", "skewness_z", "kurtosis_z")
#: The Q-statistics row of every point, after a row per panel.
_Q_OVERALL = "all"
#: Probabilities whose predicted quantiles quantile calibration reads.
QUANTILE_GRID = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99, 0.995)
#: Order statistics a Q-Q body sends evenly spaced, beside its ends; it sends at most as many
#: of those outside the band, beside the farthest beyond each edge.
QQ_DISPLAY_POINTS = 800
#: Lowest and highest order statistics a Q-Q body always sends.
_QQ_ENDS = 10
#: The ``name`` of the split that holds the rows the model was fitted on, supplied or retained.
_FIT_ROWS = "train"
#: Stream of the replicates' uniforms; the residuals' own streams are domains 0 to 5.
_RESPONSE_STREAM = 6
#: Stream of the uniforms behind the worm plot's known-parameter level over several panels.
_WORM_STREAM = 7
#: Stream of the normals behind the worm plot's known-parameter Q-statistics cut.
_Q_STREAM = 8
#: Replicate counts that level may use, most first. Barnard's rule is exact at each over the
#: seed, and more replicates hold one seed's level closer to ``CHECK_ALPHA``: its standard
#: deviation over seeds is about 0.7% at 999 replicates and 2.2% at 99.
_WORM_KNOWN_DRAWS = (999, 399, 199)
#: Uniforms that level draws at most, about a second on one core; past it it keeps
#: ``CHECK_DRAWS`` replicates.
_WORM_UNIFORMS = 4_000_000
#: Replicates of uniforms drawn and sorted at once.
_UNIFORM_BLOCK = 100
#: Replicates whose transforms are binned at once, so the moments' temporaries stay a small
#: block of ``(replicates, occurrences)`` floats.
_REPLICATE_BLOCK = 16
#: Rows simulated at once: the posterior pushforward and the responses hold this many rows of
#: ``(draws, rows, parameters)`` floats at a time; the transforms kept are one ``(draws, read)``
#: array over the occurrences Q-Q and PIT read, at most the residual sampler's cap.
_SIMULATION_ROWS = 1024
#: Simulated uniforms lie strictly inside (0, 1) by this margin, as ``posterior_predictive``'s do.
_PROBABILITY_MARGIN = 1.0e-12

_LABELS = {
    "check_qq": "Q-Q plot",
    "check_pit": "PIT histogram",
    "check_ae": "actual over expected",
    "check_calibration": "quantile calibration",
    "check_residuals": "residuals by input",
    "check_residual_map": "residual map",
    "check_worm": "worm plot",
    "check_mean": "mean reliability",
    "check_exceedance": "exceedance reliability",
    "check_compare": "comparison of the edit with the fit",
    "check_threshold_calibration": "calibration by threshold",
    "check_compare_threshold": "By threshold mode",
}
_NOT_LSS = "This check is available for SuperLSS models."
_NO_DISTRIBUTION_FUNCTION = (
    "This model's family has no distribution function, so it has no {label}."
)
_DROPPED_INPUT = (
    "This graph reads {name}, which the model no longer uses. Add the input back to read it."
)
_REPEATED_INPUT = "This graph reads {name} twice. Choose two different inputs."
_MAP_TOO_LARGE = (
    "The residual map of {x} by {y} would have {cells:,} cells, more than the {limit:,} it can "
    "draw. Choose inputs with fewer levels."
)
_WORM_TOO_LARGE = (
    "The worm plot of {name} would have {panels:,} panels, one per group, more than the "
    "{limit} it can draw. Choose an input with fewer levels."
)
_NO_INPUT = "This model has no input that reads one column, so it has no {label}."
_NO_MEAN = "This model's family names no predicted Mean, so it has no actual over expected."
_NO_VARIANCE_LAW = (
    "This model's family has no predicted variance, so actual over expected has no interval."
)
_AE_TOO_LARGE = (
    "A group's actual over expected, or one of its totals, is too large to represent. "
    "Rescale the response and refit."
)
#: The group of the rows whose label is missing, after every level in a table by level.
_MISSING_GROUP = "(missing)"
#: What the library's grouped ratio says when a row's weighted sum term is not finite.
_OVERFLOWED_SUMS = frozenset({"numerator must be finite", "denominator must be finite"})
_NO_FINITE_MEAN = (
    "The predicted distribution has no finite Mean at these parameters, "
    "so actual over expected has no expected total."
)
_NO_VARIANCE = (
    "The predicted distribution has no finite variance at these parameters, "
    "so actual over expected has no interval."
)
_UNSAMPLED_FIT = (
    "The band treats the fitted parameters as exact, because the fit's uncertainty could not "
    "be sampled."
)
_UNSIMULATED_ROWS = (
    "The band treats the fitted parameters as exact, because these rows could not be simulated."
)
_UNREPRESENTED_LAW = (
    "These rows lie where this model's family cannot compute the predicted distribution, so "
    "this check cannot be read on them. Look for inputs far outside the data the model was "
    "fitted on."
)
#: The pushforward's refusal of a draw that puts a parameter outside its support on some row.
_OUTSIDE_SUPPORT = "outside its supported range"
#: The families' refusals of a law at parameters each in its own support: together outside the
#: joint domain (the generalized gamma's mean form needs ``1 + sigma Q > 0``), a quantile,
#: distribution function, mean or variance past float64's range, or a law whose evaluation
#: passes the family's work budget (Tweedie's series terms). A simulation whose law is so
#: refused, at a draw or at the fit on a replicate's rows, has no replicate, as a response that
#: is not finite has none.
_UNDRAWN_REFUSALS = UnrepresentableLawError


class CheckUnavailable(Exception):  # noqa: N818 - a reason the page shows, not a fault
    """A check this model or split cannot answer; ``reason`` is the sentence the page shows."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _law_model(model: Any) -> Any:
    """The SuperLSS or Splice ``model`` is or views; ``None`` for any other model."""
    if is_lss(model):
        return model.lss if isinstance(model, LSSModelView) else model
    if is_splice(model):
        return model.splice if isinstance(model, SpliceModelView) else model
    return None


def _fitted_core(law: Any) -> Any:
    """The fitted model the checks read of ``law``, a SuperLSS or a Splice: a SuperLSS's own,
    and a splice's reading as one law over its pieces
    (:class:`~superglm.distributional.splice_law.SplicedFit`), which is the same object while
    the splice publishes the same fit."""
    if isinstance(law, SuperLSS):
        return law._require_fitted()
    from superglm.distributional.splice_law import SplicedFit  # loaded with any splice

    return SplicedFit.of(law)


def _rows_reason(law: Any, dataset: EvaluationDataset, fitted: Any) -> str | None:
    """Why ``law`` cannot read ``dataset``'s rows as ``fitted`` reads them; None if it can."""
    if isinstance(law, SuperLSS):
        return lss_rows_reason(law, dataset, fitted)
    return splice_rows_reason(law, dataset, fitted)


def _outcomes(fitted: Any, dataset: EvaluationDataset) -> NDArray[np.float64]:
    """``dataset``'s outcomes as the checks hand them to the library, one per row: a splice
    reading's as :meth:`~superglm.Splice.scores` reads them, the counted rows' amounts alone
    (``splice_outcomes``), and any other fitted model's as given."""
    if _spliced(fitted):
        return splice_outcomes(fitted, dataset)
    return np.asarray(dataset.y, dtype=np.float64).ravel()


def _predictors(fitted: Any) -> Sequence[Any]:
    """``fitted``'s compiled predictors; a splice reading's are every piece's, each named as the
    splice's ``offsets=`` key (``splice_predictors``)."""
    return splice_predictors(fitted) if _spliced(fitted) else fitted.compiled_predictors


def _unsupported(report: str, family: Any) -> str | None:
    """Why ``family`` cannot give ``report``; ``None`` when it can."""
    if report == "check_compare":
        # Offered for every SuperLSS and splice; its body says why a family without a Mean has
        # no gap.
        return None
    if report in _THRESHOLD_REPORTS:
        if response_spec(family).shape or distribution_function_reason(family, None) is not None:
            return _NO_DISTRIBUTION_FUNCTION.format(label=_LABELS[report])
        return None
    if report in ("check_mean", "check_exceedance"):
        if response_spec(family).shape or not isinstance(family, DefaultPredictionFamily):
            return f"This model's family names no predicted Mean, so it has no {_LABELS[report]}."
        return None
    if report == "check_ae":
        if response_spec(family).shape or not isinstance(family, DefaultPredictionFamily):
            return _NO_MEAN
        # Its interval reads each row's predicted variance: the family's own, or simulated
        # through its quantile function.
        if not isinstance(family, VarianceFamily | DistributionFunctionFamily):
            return _NO_VARIANCE_LAW
        return None
    if response_spec(family).shape or not isinstance(family, DistributionFunctionFamily):
        return f"This model's family has no distribution function, so it has no {_LABELS[report]}."
    return None


def graph_arguments(report: str) -> tuple[str, int, int]:
    """What ``report``'s arguments are and how many it takes: its own ``GRAPH_ARGUMENTS`` entry,
    a facet's graph's, and none for any other report."""
    return GRAPH_ARGUMENTS.get(GRAPH_FACETS.get(report, report), ("", 0, 0))


def offered_checks(model: Any) -> list[str]:
    """The checks ``model``'s family supports: ``CHECK_REPORTS`` in order, then the checks a
    user adds (``GRAPH_ARGUMENTS``); none for a SuperGLM. A splice's family is its whole law."""
    law = _law_model(model)
    if law is None:
        return []
    family = law.family if isinstance(law, SuperLSS) else _fitted_core(law).family
    reports = (*CHECK_REPORTS, *GRAPH_ARGUMENTS)
    return [report for report in reports if _unsupported(report, family) is None]


def check_inputs(model: Any, terms: Iterable[str]) -> list[str]:
    """The distinct data columns of ``terms`` that read one column each, in term order.

    An interaction reads several columns and is left out. A SuperLSS term is keyed
    ``<parameter>:<column>`` and a splice term ``<predictor>:<column>``, across every piece.
    """
    law = _law_model(model)
    if law is None:
        single = {name: name for name in getattr(model, "_feature_order", ())}
    else:
        single = {
            lss_key(predictor.name, feature): feature
            for predictor in _predictors(_fitted_core(law))
            for feature in predictor.compiled.feature_order
        }
    return list(dict.fromkeys(single[term] for term in terms if term in single))


def check_input_kinds(model: Any, terms: Iterable[str]) -> list[dict[str, str]]:
    """Each of ``check_inputs``, with how the checks bin it: ``"levels"``, one bin per level, for
    an input the fit reads by level, and ``"number"`` for any other. None for a SuperGLM, which
    no check reads. A splice reads an input by level where any of its pieces does."""
    law = _law_model(model)
    if law is None:
        return []
    levelled = _levelled(_fitted_core(law))
    return [
        {"name": name, "kind": "levels" if name in levelled else "number"}
        for name in check_inputs(model, terms)
    ]


def _levelled(fitted: Any) -> frozenset[str]:
    """The inputs ``fitted`` reads by level: its categorical, ordered and random-effect terms,
    in any piece of a splice."""
    return frozenset(
        name
        for predictor in _predictors(fitted)
        for name, spec in predictor.compiled.specs.items()
        if isinstance(spec, Categorical | OrderedCategorical | RandomEffect)
    )


def _json_clean(value: Any) -> Any:
    """``value`` with every number a Python one, and ``None`` where it is not finite."""
    if isinstance(value, dict):
        return {key: _json_clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_clean(item) for item in value.tolist()]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def _unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason, "flagged": False, "outside": 0, "cells": 0}


def _answered(body: dict[str, Any], *, outside: int, cells: int) -> dict[str, Any]:
    return _json_clean(
        {
            **body,
            "available": True,
            "reason": None,
            "flagged": outside > 0,
            "outside": int(outside),
            "cells": int(cells),
        }
    )


def qq_from_residuals(
    quantile: NDArray[np.float64], *, local_level: float | None = None, log: bool = False
) -> dict[str, Any]:
    """The Q-Q body of the quantile residuals ``quantile``, in any order.

    The band holds for all ``n`` order statistics at once, and ``outside``
    counts every one that leaves it. Its local level is ``local_level``, as
    :func:`null_replicates` calibrates it, or by default the known-parameter
    level of :func:`superglm.stats.equal_local_levels_band`. ``index`` names
    the order statistics the body sends: ``QQ_DISPLAY_POINTS`` evenly spaced,
    the ``10`` lowest and highest, and those outside the band: every one up to
    ``QQ_DISPLAY_POINTS`` of them, else that many evenly by rank, the lowest and
    highest included, with the farthest beyond each edge on the normal scale.

    With ``log``, ``local_level`` is the level's natural log. Below twice the
    least normal float each edge is found in logs and mapped to the normal
    scale from its log (``ndtri_exp``), so an edge float64 cannot place as a
    probability is still drawn where it is. The body then sends that log as
    ``log_local_level`` and ``local_level`` as ``None``.
    """
    z = np.sort(np.asarray(quantile, dtype=np.float64).ravel())
    n = len(z)
    lower, upper, median, stated = _normal_band(n, local_level, log=log)
    outside = (z < lower) | (z > upper)
    index = _shown(z, lower, upper, outside, budget=QQ_DISPLAY_POINTS, ends=_QQ_ENDS)
    body = {
        "n": n,
        "alpha": CHECK_ALPHA,
        **stated,
        "index": index,
        "theoretical": special.ndtri(median[index]),
        "observed": z[index],
        "band_lower": lower[index],
        "band_upper": upper[index],
    }
    return _answered(body, outside=int(np.count_nonzero(outside)), cells=n)


def _normal_band(
    n: int, local_level: float | None, *, log: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    """The equal local levels band of ``n`` order statistics on the normal scale, its Beta
    medians and its level's body fields, at ``local_level`` (with ``log``, its natural log) or
    by default at the known-parameter level; below twice the least normal float each edge is
    found in logs and mapped from its log (``ndtri_exp``), however the level is given."""
    if not log and local_level is not None and 0.0 < local_level < _LOG_BELOW:
        local_level, log = math.log(local_level), True
    if log and local_level is not None and local_level < math.log(_LOG_BELOW):
        lower = special.ndtri_exp(_log_band_lower(n, local_level))
        median = _frozen(_stored_median(n))
        return lower, -lower[::-1], median, _level_fields(local_level, log=True)
    band = (
        equal_local_levels_band(n, alpha=CHECK_ALPHA)
        if local_level is None
        else band_at_level(n, math.exp(local_level) if log else local_level, alpha=CHECK_ALPHA)
    )
    # The upper edge of rank i is the negated lower edge of rank n + 1 - i, so an upper edge
    # within u of 1, which reads 1 as a probability, keeps its place on the normal scale.
    lower = special.ndtri(band.lower)
    return lower, -lower[::-1], band.median, _level_fields(float(band.local_level), log=False)


def _shown(z, lower, upper, outside, *, budget: int, ends: int) -> NDArray[np.intp]:
    """The order statistics a body sends of ``z``, sorted: ``budget`` evenly spaced, the
    ``ends`` lowest and highest, and those ``outside`` the band, ``budget`` of them evenly by
    rank beside the farthest beyond each edge, on the sides some point leaves."""
    n = len(z)
    tails = np.r_[np.arange(min(ends, n)), np.arange(max(n - ends, 0), n)]
    farthest = [np.argmax(gap) for gap in (lower - z, z - upper) if np.any(gap > 0.0)]
    shown = np.r_[_evenly(np.flatnonzero(outside), budget), np.asarray(farthest, dtype=np.intp)]
    return np.union1d(np.union1d(_evenly(np.arange(n), budget), tails), shown).astype(np.intp)


def _evenly(positions: NDArray[np.intp], budget: int = QQ_DISPLAY_POINTS) -> NDArray[np.intp]:
    """``positions``, or ``budget`` of them evenly by rank, the first and last kept."""
    if len(positions) <= budget:
        return positions
    return positions[np.rint(np.linspace(0, len(positions) - 1, budget)).astype(np.intp)]


def _level_fields(level: float, *, log: bool) -> dict[str, Any]:
    """A body's level: ``local_level``, or below float64's range its natural log as
    ``log_local_level``, with ``local_level`` ``None``."""
    return {"local_level": None, "log_local_level": level} if log else {"local_level": level}


def _pit_body(residuals: Any, level: _Level) -> dict[str, Any]:
    payload = pit_payload(residuals, n_bins=PIT_BINS, alpha=CHECK_ALPHA / PIT_BINS)
    body = {**payload.to_json(), "alpha": CHECK_ALPHA, "local_level": CHECK_ALPHA / (2 * PIT_BINS)}
    cut, log = level.band_level()
    if cut is not None:
        lower, upper = bonferroni_binomial_band(payload.n_rows, 1.0 / PIT_BINS, cut=cut, log=log)
        body.update(band_lower=float(lower), band_upper=float(upper), **_level_fields(cut, log=log))
    counts = payload.counts
    outside = int(np.count_nonzero((counts < body["band_lower"]) | (counts > body["band_upper"])))
    return _answered({**body, **level.fields()}, outside=outside, cells=PIT_BINS)


def _residuals(fitted: Any, dataset: EvaluationDataset, y) -> ResidualSet:
    """The split's residuals; the family's refusal of the fitted law on its rows is a reason."""
    try:
        return compute_residuals(
            fitted,
            dataset.X,
            y,
            sample_weight=dataset.sample_weight,
            offsets=dataset.offset,
            seed=CHECK_SEED,
        )
    except UnrepresentableLawError:
        raise CheckUnavailable(_UNREPRESENTED_LAW) from None


def _calibration_body(
    fitted: Any, dataset: EvaluationDataset, y, residuals, level: _Level
) -> dict[str, Any]:
    try:
        payload = calibration_payload(
            fitted,
            dataset.X,
            y,
            residuals=residuals,
            thresholds=(),
            quantile_grid=QUANTILE_GRID,
            by_parameter_deciles=False,
            sample_weight=dataset.sample_weight,
            offsets=dataset.offset,
            seed=CHECK_SEED,
        )
    except UnrepresentableLawError:
        # The fitted law's quantiles at the grid's levels are what the check reads.
        raise CheckUnavailable(_UNREPRESENTED_LAW) from None
    table = payload.quantiles
    p = table["p"].to_numpy(dtype=np.float64)
    trials = np.rint(table["weight"].to_numpy(dtype=np.float64))
    cut, log = level.band_level()
    if cut is None:
        low, high = bonferroni_binomial_band(trials, 1.0 - p, alpha=CHECK_ALPHA)
        cut = CHECK_ALPHA / (2 * len(QUANTILE_GRID))
    else:
        low, high = bonferroni_binomial_band(trials, 1.0 - p, cut=cut, log=log)
    with np.errstate(divide="ignore", invalid="ignore"):
        band_lower, band_upper = low / trials, high / trials
    shares = table["realised_exceedance"].to_numpy(dtype=np.float64)
    outside = int(np.count_nonzero((shares < band_lower) | (shares > band_upper)))
    body = {
        "quantiles": {
            name: table[name].to_numpy()
            for name in ("p", "n", "weight", "expected", "realised_exceedance")
        },
        "band_lower": band_lower,
        "band_upper": band_upper,
        **_level_fields(cut, log=log),
        "calibration_law": payload.calibration_law,
        **level.fields(),
    }
    return _answered(body, outside=outside, cells=len(QUANTILE_GRID))


def _ae_covariate(column: NDArray, levelled: bool) -> NDArray:
    """``column``'s retained values as actual over expected groups them, read as the fit reads
    them: by level, as objects, so integer labels sort as numbers and are never cut into
    ranges; otherwise as numbers, so text-backed numbers are cut into ranges and never read as
    levels."""
    return np.asarray(column, dtype=object if levelled else np.float64)


def _ae_bins(values: NDArray, bins: int = AE_BINS) -> int:
    """``bins``, or fewer for a numeric covariate with fewer distinct values.

    Equal-count edges interpolated between fewer values than bins would leave bins empty.
    """
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.number) or array.dtype.kind == "b":
        return bins
    return max(1, min(bins, np.unique(array).size))


def _binning(values: NDArray, bins: int) -> _Binning:
    """``values`` cut as the checks cut a covariate: ``bins`` equal-count bins of a number, or
    fewer when it has fewer distinct values; one bin per level, a missing label last."""
    return _covariate_bins(values, _ae_bins(values, bins), missing=_MISSING_GROUP)


class _AETable(NamedTuple):
    """One actual-over-expected table, with the cell of each retained row and the log chance
    that each cell's total is zero, NaN where its ratio is read as a normal (``_log_zero``)."""

    check: ActualExpected
    codes: NDArray[np.intp]
    by: str
    log_zero: NDArray[np.float64]


def _log_zero(fitted, rows, theta) -> NDArray[np.float64]:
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


def _ae_table(fitted, rows, theta, covariate, name: str, by: str, variance, zero) -> _AETable:
    """The table of the retained ``rows`` by ``covariate``, one value per retained row; ``zero``
    is each row's ``_log_zero``."""
    # A missing label, which a fit with an unseen-level rule accepts, is a group of its own.
    binning = _binning(covariate, AE_BINS)
    try:
        table = _actual_expected(fitted, rows, theta, binning, name=name, variance=variance)
    except NoPredictedMeanError:
        raise
    except UnrepresentableLawError:
        # Each row's Mean is read before the tables, so the law refused here is the variance.
        raise CheckUnavailable(_NO_VARIANCE) from None
    except ValueError as exc:
        # A law without finite variance is a reason, and so is a row's weighted response or
        # Mean past float64's range: both are finite, so only their product can overflow.
        # Any other error is a fault.
        if "finite" in str(exc) and "variance" in str(exc):
            raise CheckUnavailable(_NO_VARIANCE) from None
        if str(exc) in _OVERFLOWED_SUMS:
            raise CheckUnavailable(_AE_TOO_LARGE) from None
        raise
    log_zero = np.bincount(binning.codes, weights=zero, minlength=binning.n_groups)
    return _AETable(table, binning.codes, by, log_zero)


def _ae_tables(fitted, dataset: EvaluationDataset, y, inputs: Sequence[str]) -> list[_AETable]:
    """The band table of the predicted Mean, then a table for each input in the split."""
    rows = _retained_rows(
        fitted, dataset.X, y, sample_weight=dataset.sample_weight, offsets=dataset.offset
    )
    theta = np.asarray(
        fitted.parameters_from_eta(fitted.predict_eta(rows.frame, offsets=rows.offsets)),
        dtype=np.float64,
    )
    try:
        band = np.asarray(fitted.family.default_prediction(theta), dtype=np.float64)
    except UnrepresentableLawError:
        # A Mean past float64's range is not a finite Mean.
        raise CheckUnavailable(_NO_FINITE_MEAN) from None
    if not np.all(np.isfinite(band)):
        raise CheckUnavailable(_NO_FINITE_MEAN)
    # Each input is grouped as the fit reads it, by level or as a number, whatever its dtype.
    levelled = _levelled(fitted)
    # Only the retained rows are read, so a value in a row the split ignores is never parsed.
    covariates = [(band, "predicted Mean", "band")] + [
        (_ae_covariate(rows.frame.column_array(name), name in levelled), name, "input")
        for name in inputs
        if name in rows.frame.columns
    ]
    # Every table reads the same rows at the same seed, so each row's variance is the same for
    # all of them: computed once, by the first table once its sums are formed, and kept for
    # this call alone.
    variance = functools.cache(
        functools.partial(
            _row_variance, fitted, rows, theta, n_draws=_VARIANCE_DRAWS, seed=CHECK_SEED
        )
    )
    zero = _log_zero(fitted, rows, theta)
    return [
        _ae_table(fitted, rows, theta, covariate, name, by, variance, zero)
        for covariate, name, by in covariates
    ]


def _ae_read(se: NDArray[np.float64]) -> NDArray[np.bool_]:
    """The cells actual over expected reads: those whose ratio has a finite, positive SE."""
    return np.isfinite(se) & (se > 0.0)


def _ae_gamma(se: NDArray, log_zero: NDArray) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """The cells whose ratio is read as a gamma, and the gamma's shape in each, ``se^-2``.

    A total of outcomes that cannot be negative is skewed, the more so the fewer its rows. Its
    ratio is matched to the gamma of mean 1 and variance ``se^2``, as Fay and Feuer (1997,
    Statistics in Medicine 16, 791-801) match a weighted sum's. The gamma's skewness is ``2
    se``, so below an SE of ``sqrt(eps)`` it is the normal to float64, and is read as one.
    """
    cells = _ae_read(se) & (se >= math.sqrt(_EPS)) & ~np.isnan(log_zero)
    return cells, np.maximum(se[cells] ** -2.0, _EPS)


def _ae_scores(ratio: NDArray, se: NDArray, log_zero: NDArray) -> NDArray[np.float64]:
    """Each cell's score, the normal score of the chance of a ratio at least this far from 1 on
    its own side; ``ratio`` may hold a row of cells per replicate, every one of them read
    (:func:`_ae_read`).

    A ratio read as a gamma (:func:`_ae_gamma`) has the gamma's upper tail above 1, and its
    lower tail otherwise, never below the chance that the cell's total is zero: without that, a
    cell whose outcomes are mostly zero would score without limit whenever they all are. Any
    other scores ``|ratio - 1| / se``. The replicates' largest score is the single-step min-p
    statistic of Westfall and Young (1993), which puts cells of unequal skew on one scale.
    """
    scores = np.abs(ratio - 1.0) / se
    cells, shape = _ae_gamma(se, log_zero)
    if np.any(cells):
        # A total that underflowed to zero is read at the least normal float, so its log is finite.
        at = np.maximum(ratio[..., cells], _LEAST_NORMAL)
        low, high = _log_chi2_tails(2.0 * shape * at, 2.0 * shape, np.log(2.0 * shape) + np.log(at))
        tail = np.where(at > 1.0, high, np.maximum(low, log_zero[cells]))
        scores[..., cells] = -special.ndtri_exp(tail)
    return scores


def _ae_interval(
    ratio: NDArray, se: NDArray, log_zero: NDArray, z: float | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each cell's interval, which leaves out 1 exactly where its score is above ``z``; NaN in a
    cell that is not read.

    With ``b`` the ratio above 1 and ``a`` the one below whose scores are ``z``, it is
    ``[ratio - (b - 1), ratio + (1 - a)]``, ``ratio -/+ z se`` where the ratio is read as a
    normal. ``a`` is zero where the chance of a zero total keeps every low ratio's score at or
    below ``z``, and an interval of outcomes that cannot be negative stops at zero.
    """
    read = _ae_read(se)
    if z is None or not np.any(read):
        return np.full(ratio.shape, np.nan), np.full(ratio.shape, np.nan)
    ratio, se = np.where(read, ratio, np.nan), np.where(read, se, np.nan)
    below, above = z * se, z * se
    cells, shape = _ae_gamma(se, log_zero)
    if np.any(cells):
        log_cut = float(special.log_ndtr(-z))
        # The gamma's edges are the squares of an SD's on ``2 shape`` degrees of freedom.
        a, b = (edge**2 for edge in _sd_edges(2.0 * shape, math.exp(log_cut), log_cut))
        below[cells] = np.where(log_zero[cells] >= log_cut, 1.0, np.maximum(1.0 - a, 0.0))
        above[cells] = np.maximum(b - 1.0, 0.0)
    least = np.where(np.isnan(log_zero), -np.inf, 0.0)
    lower, upper = np.maximum(ratio - above, least), ratio + below
    # The score decides, so an edge whose rounding puts 1 on its other side is moved to 1's side.
    outside = _ae_scores(ratio, se, log_zero) > z
    high, low = outside & (ratio > 1.0), outside & (ratio < 1.0)
    lower = np.where(high, np.maximum(lower, np.nextafter(1.0, 2.0)), np.minimum(lower, 1.0))
    upper = np.where(low, np.minimum(upper, np.nextafter(1.0, 0.0)), np.maximum(upper, 1.0))
    return lower, upper


def _ae_body(
    fitted, dataset: EvaluationDataset, y, inputs: Sequence[str], level: Callable[[], _Level]
) -> dict[str, Any]:
    built = _ae_tables(fitted, dataset, y, inputs)
    with np.errstate(over="ignore", invalid="ignore"):
        actual = float(np.sum(built[0].check.actual))
        expected = float(np.sum(built[0].check.expected))
    fields = ("actual", "expected", "ratio")
    overflowed = any(np.isinf(getattr(t.check, field)).any() for t in built for field in fields)
    # Finite responses can still sum past float64's range, and finite totals can still have a
    # ratio past it: neither is a number the page can show or compare.
    if overflowed or not (math.isfinite(actual) and math.isfinite(expected)):
        return _unavailable(_AE_TOO_LARGE)
    tables = [{**table.check.to_json(), "by": table.by} for table in built]
    ratios = [np.asarray(t["ratio"], dtype=np.float64) for t in tables]
    errors = [np.asarray(t["ratio_se"], dtype=np.float64) for t in tables]
    # A cell is read when its SE is finite and positive, as the replicates' maximum reads it.
    cells = int(sum(np.count_nonzero(_ae_read(se)) for se in errors))
    found = level()
    z = found.value
    if z is None and cells:
        z = float(stats.norm.isf(CHECK_ALPHA / (2.0 * cells)))
    outside = 0
    for table, own, ratio, se in zip(tables, built, ratios, errors, strict=True):
        # A cell that is not read has no interval, so the page draws nothing it does not count.
        lower, upper = _ae_interval(ratio, se, own.log_zero, z)
        table["lower"], table["upper"] = lower, upper
        outside += int(np.count_nonzero((lower > 1.0) | (upper < 1.0)))
    # A zero expected total has no ratio: NaN, as the library's grouped ratios, sent as null.
    ratio = actual / expected if expected != 0.0 else math.nan
    body = {
        "tables": tables,
        "z": z,
        "overall": {"actual": actual, "expected": expected, "ratio": ratio},
        **found.fields(),
    }
    return _answered(body, outside=outside, cells=cells)


_MOMENTS = ("mean", "sd", "skew")


def _residual_binnings(
    fitted: Any, frame: EagerFrame, theta: NDArray, inputs: Sequence[str]
) -> list[tuple[str, str, _Binning]]:
    """The panels of residuals by input over the retained rows, each its role, its name and one
    bin code per row: the predicted Mean's bins (role ``prediction``) where the family names a
    Mean finite on every row, then each input's (role ``input``), cut as actual over expected
    cuts them. An input may be named ``predicted Mean`` too, so the role tells them apart. A
    Mean the family refuses past float64's range is not finite, and has no panel."""
    family = fitted.family
    covariates: list[tuple[str, str, NDArray]] = []
    if isinstance(family, DefaultPredictionFamily) and not response_spec(family).shape:
        try:
            mean = np.asarray(family.default_prediction(theta), dtype=np.float64)
        except UnrepresentableLawError:
            mean = None
        if mean is not None and np.all(np.isfinite(mean)):
            covariates.append(("prediction", "predicted Mean", mean))
    levelled = _levelled(fitted)
    covariates += [
        ("input", name, _ae_covariate(frame.column_array(name), name in levelled))
        for name in inputs
        if name in frame.columns
    ]
    return [(role, name, _binning(values, RESIDUAL_BINS)) for role, name, values in covariates]


def _bin_moments(z: NDArray, codes: NDArray[np.intp], width: int) -> tuple[NDArray, ...]:
    """Each bin's count, mean, sample SD and moment-ratio skewness of ``z``'s rows, one row of
    bins per row of ``z``; the mean NaN in an empty bin, the SD and skewness below
    ``MOMENT_MIN_ROWS``. Central moments are summed about each bin's mean."""
    z = np.atleast_2d(z)
    count = len(z)
    cells = (codes[None, :] + width * np.arange(count)[:, None]).ravel()
    n = np.bincount(codes, minlength=width).astype(np.float64)

    def sums(values: NDArray) -> NDArray:
        return np.bincount(cells, weights=values.ravel(), minlength=count * width).reshape(
            count, width
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        mean = sums(z) / n
        centred = z - mean[:, codes]
        m2, m3 = sums(centred**2) / n, sums(centred**3) / n
        read = n >= MOMENT_MIN_ROWS
        sd = np.where(read, np.sqrt(m2 * n / (n - 1.0)), np.nan)
        skew = np.where(read, m3 / m2**1.5, np.nan)
    return n, np.where(n >= 1.0, mean, np.nan), sd, skew


def _residual_statistics(
    quantiles: NDArray[np.float64], panels: Sequence[tuple[NDArray[np.intp], int]]
) -> NDArray[np.float64]:
    """Each replicate's least log level over every cell of residuals by input: ``quantiles``
    is ``(replicates, occurrences)``, and each panel the bin of every occurrence and its
    count of bins."""
    least = np.full(len(quantiles), np.inf)
    for start in range(0, len(quantiles), _REPLICATE_BLOCK):
        z = quantiles[start : start + _REPLICATE_BLOCK]
        for codes, width in panels:
            n, mean, sd, skew = _bin_moments(z, codes, width)
            levels = normal_moment_levels(n, mean, sd, skew, log=True)
            least[start : start + len(z)] = np.minimum(least[start : start + len(z)], levels.min(1))
    return least


def _residuals_body(
    fitted, frame: EagerFrame, theta, sample: _ResidualSample, inputs, level: Callable[[], _Level]
) -> dict[str, Any]:
    binnings = _residual_binnings(fitted, frame, theta, inputs)
    if not binnings:
        raise CheckUnavailable(_NO_INPUT.format(label=_LABELS["check_residuals"]))
    found = level()
    read = []
    for role, name, binning in binnings:
        moments = _bin_moments(sample.quantile, binning.codes[sample.rows], binning.n_groups)
        read.append((role, name, binning, *(values.ravel() for values in moments)))
    # Each bin reads its mean from one row, and its SD and skewness from MOMENT_MIN_ROWS.
    cells = sum(
        int(np.count_nonzero(n >= 1) + 2 * np.count_nonzero(n >= MOMENT_MIN_ROWS))
        for _, _, _, n, *_ in read
    )
    cut, log = found.band_level()
    if cut is None:
        cut, log = CHECK_ALPHA / (2.0 * max(cells, 1)), False
    panels, counts = [], dict.fromkeys(_MOMENTS, 0)
    for role, name, binning, n, mean, sd, skew in read:
        band = normal_moment_bands(n, cut=cut, log=log)
        few = n < MOMENT_MIN_ROWS
        sd_lower, sd_upper = (
            np.where(few, np.nan, edge) for edge in (band.sd_lower, band.sd_upper)
        )
        with np.errstate(invalid="ignore"):
            outside = {
                "mean": np.flatnonzero(np.abs(mean) > band.mean_half),
                "sd": np.flatnonzero((sd < sd_lower) | (sd > sd_upper)),
                "skew": np.flatnonzero(np.abs(skew) > band.skew_half),
            }
        for moment in _MOMENTS:
            counts[moment] += len(outside[moment])
        panels.append(
            {
                "role": role,
                "name": name,
                "edges": binning.edges,
                "levels": binning.levels,
                "n": n,
                "mean": mean,
                "sd": sd,
                "skew": skew,
                "mean_half": band.mean_half,
                "sd_lower": sd_lower,
                "sd_upper": sd_upper,
                "skew_half": band.skew_half,
                "outside": outside,
            }
        )
    outside = sum(counts.values())
    # The moment with the most cells outside, the first in order on a tie, names the card's note.
    worst = max(_MOMENTS, key=counts.__getitem__) if outside else None
    body = {
        "panels": panels,
        "worst": worst,
        "alpha": CHECK_ALPHA,
        **_level_fields(cut, log=log),
        **found.fields(),
    }
    return _answered(body, outside=outside, cells=cells)


def _input_axis(frame: EagerFrame, sample: _ResidualSample, name: str, levelled, bins: int):
    """The bins of input ``name`` over the occurrences ``sample`` reads, as the fit reads it."""
    return _binning(_ae_covariate(frame.column_array(name), name in levelled)[sample.rows], bins)


def _replicate_level(
    simulated: Callable[[], NullReplicates | None],
    statistic: Callable[[NDArray[np.float64]], tuple[float, float | None]],
) -> _Level:
    """The level ``statistic`` reads from the split's replicates' quantile residuals, as
    ``(level, log level or None)``; the known-parameter level on the rows the model was fitted
    on, and with the replicates' note where none were simulated or the level cannot be formed."""
    replicates = simulated()
    if replicates is None:
        return _Level(None, 0, None)
    if replicates.quantiles is None:
        return _Level(None, replicates.n_draws, replicates.note)
    try:
        value, log_value = statistic(replicates.quantiles)
    except ValueError:
        return _Level(None, replicates.n_draws, _UNSIMULATED_ROWS)
    if not math.isfinite(value):
        return _Level(None, replicates.n_draws, _UNSIMULATED_ROWS)
    return _Level(value, replicates.n_draws, None, log_value)


def _map_body(
    fitted, frame: EagerFrame, sample: _ResidualSample, names: Sequence[str], simulated
) -> dict[str, Any]:
    levelled = _levelled(fitted)
    x_bins, y_bins = (
        _input_axis(frame, sample, name, levelled, bins)
        for name, bins in zip(names, MAP_BINS, strict=True)
    )
    if x_bins.n_groups * y_bins.n_groups > MAP_MAX_CELLS:
        raise CheckUnavailable(
            _MAP_TOO_LARGE.format(
                x=names[0], y=names[1], cells=x_bins.n_groups * y_bins.n_groups, limit=MAP_MAX_CELLS
            )
        )
    mean, count = _cell_means(sample.quantile, x_bins, y_bins)
    with np.errstate(invalid="ignore"):
        z = mean * np.sqrt(count)
    cells = int(np.count_nonzero(count))
    flat = x_bins.codes * y_bins.n_groups + y_bins.codes
    size, rows = x_bins.n_groups * y_bins.n_groups, count.ravel()

    def largest(quantiles: NDArray[np.float64]) -> tuple[float, None]:
        # Each replicate's largest |z| over the cells some row falls in, read as the split's.
        values = np.empty(len(quantiles))
        for start in range(0, len(quantiles), _REPLICATE_BLOCK):
            block = quantiles[start : start + _REPLICATE_BLOCK]
            offsets = flat[None, :] + size * np.arange(len(block))[:, None]
            totals = np.bincount(offsets.ravel(), block.ravel(), minlength=size * len(block))
            totals = totals.reshape(len(block), size)[:, rows > 0]
            values[start : start + len(block)] = np.max(np.abs(totals) / np.sqrt(rows[rows > 0]), 1)
        return monte_carlo_level(values, alpha=CHECK_ALPHA, larger_is_extreme=True), None

    found = _replicate_level(simulated, largest)
    z_band = found.value
    if z_band is None:
        z_band = float(stats.norm.isf(CHECK_ALPHA / (2.0 * max(cells, 1))))
    with np.errstate(invalid="ignore"):
        outside = np.argwhere(np.abs(z) > z_band)
    body = {
        "inputs": list(names),
        "x_edges": x_bins.edges,
        "x_levels": x_bins.levels,
        "x_keys": x_bins.keys,
        "y_edges": y_bins.edges,
        "y_levels": y_bins.levels,
        "y_keys": y_bins.keys,
        "count": count,
        "mean": mean,
        "z": z,
        "z_band": z_band,
        "outside_cells": outside,
        "alpha": CHECK_ALPHA,
        **found.fields(),
    }
    return _answered(body, outside=len(outside), cells=cells)


def _panel_levels(blocks: Iterable[NDArray[np.float64]], *, log: bool) -> float:
    """Barnard's level at ``CHECK_ALPHA`` of each replicate's least equal-local-levels statistic
    over its panels, each block one panel's ``(replicates, n)`` sorted quantile residuals, whose
    two tails it reads; with ``log``, of their logs. Exact: each panel resolves the rank
    Barnard's rule reads, and a row a panel leaves at a floor stands above every resolved row of
    the least."""
    levels = []
    for block in blocks:
        pit, log_p, log_q = residual_tails(block)
        rank = max(_monte_carlo_rank(len(block), CHECK_ALPHA), 1)
        levels.append(_order_statistic_levels(pit, resolve=rank, log=log, log_q=log_q, log_p=log_p))
    return monte_carlo_level(np.min(levels, axis=0), alpha=CHECK_ALPHA)


# The cache belongs to this module and lives for the process. Its key, the panels' sizes, is the
# whole input: the seed is fixed and no model state enters, so nothing invalidates an entry. It
# holds one float per entry.
@functools.lru_cache(maxsize=64)
def _worm_known_level(sizes: tuple[int, ...]) -> float:
    """The worm plot's local level on the rows the model was fitted on, for panels of ``sizes``
    points: one panel's equal-local-levels level, and over several Barnard's rule on as many
    replicates of uniforms at those sizes as ``_WORM_UNIFORMS`` allows, drawn from
    ``CHECK_SEED``, each replicate's statistic its least level over its panels. The published
    local level covers one sample at three global levels; Barnard's rule holds any number of
    panels at ``CHECK_ALPHA`` exactly, over the seed. Each block of replicates resolves the
    rank the rule reads, so the level is exact, as in ``_panel_levels``."""
    if len(sizes) == 1:
        return float(equal_local_levels_band(sizes[0], alpha=CHECK_ALPHA).local_level)
    total = sum(sizes)
    draws = next((b for b in _WORM_KNOWN_DRAWS if b * total <= _WORM_UNIFORMS), CHECK_DRAWS)
    rank = _monte_carlo_rank(draws, CHECK_ALPHA)
    uniforms = _residual_rng(CHECK_SEED, _WORM_STREAM)
    least = np.full(draws, np.inf)
    for n in sizes:
        for start in range(0, draws, _UNIFORM_BLOCK):
            rows = slice(start, min(start + _UNIFORM_BLOCK, draws))
            block = np.sort(uniforms.uniform(size=(rows.stop - start, n)), axis=1)
            least[rows] = np.minimum(least[rows], _order_statistic_levels(block, resolve=rank))
    return monte_carlo_level(least, alpha=CHECK_ALPHA)


def _anscombe_glynn(n: NDArray, kurtosis: NDArray) -> NDArray[np.float64]:
    """Anscombe and Glynn's (1983) normal score of the moment-ratio kurtosis of ``n`` iid normal
    values, as ``scipy.stats.kurtosistest`` forms it; NaN below ``_KURTOSIS_MIN_ROWS``. Past the
    pole of its cube root, where a kurtosis near its least value, 1, lies in a group of more
    than about 30, the transform reads nothing, and the score is its limit there, ``-inf``."""
    m = np.where(n >= _KURTOSIS_MIN_ROWS, n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.sqrt(
            24.0 * m * (m - 2.0) * (m - 3.0) / ((m + 1.0) ** 2 * (m + 3.0) * (m + 5.0))
        )
        x = (kurtosis - 3.0 * (m - 1.0) / (m + 1.0)) / spread
        # The skewness of the kurtosis's own null, and the shape Anscombe and Glynn match to it.
        root_beta1 = (
            6.0
            * (m * m - 5.0 * m + 2.0)
            / ((m + 7.0) * (m + 9.0))
            * np.sqrt(6.0 * (m + 3.0) * (m + 5.0) / (m * (m - 2.0) * (m - 3.0)))
        )
        a = 6.0 + 8.0 / root_beta1 * (2.0 / root_beta1 + np.sqrt(1.0 + 4.0 / root_beta1**2))
        denominator = 1.0 + x * np.sqrt(2.0 / (a - 4.0))
        z = (1.0 - 2.0 / (9.0 * a) - np.cbrt((1.0 - 2.0 / a) / denominator)) / np.sqrt(
            2.0 / (9.0 * a)
        )
    return np.where(denominator > 0.0, z, np.where(np.isnan(denominator), np.nan, -np.inf))


def _q_scores(n, mean, variance, skewness, kurtosis) -> NDArray[np.float64]:
    """Royston and Wright's (2000) Q-statistics of groups of ``n`` rows: each moment read through
    its null under iid N(0, 1) as a standard normal score, positive where the moment is too
    large. The mean's is ``sqrt(n) mean``, exact; the unbiased variance's comes from ``(n - 1)
    variance`` on chi-square with ``n - 1`` degrees, exact and read in logs below float64's
    range; the moment-ratio skewness's is D'Agostino's ``Z`` from ``MOMENT_MIN_ROWS`` rows, and
    the kurtosis's Anscombe and Glynn's from ``_KURTOSIS_MIN_ROWS``. A moment not read is NaN.
    The arrays broadcast together, and the last axis of the result holds the four scores."""
    n, mean, variance, skewness, kurtosis = np.broadcast_arrays(
        np.asarray(n, dtype=np.float64), mean, variance, skewness, kurtosis
    )
    spread = np.full(n.shape, np.nan)
    read = (n >= 2.0) & np.isfinite(variance)
    if np.any(read):
        k = n[read] - 1.0
        below, above = _log_chi2_tails(k * variance[read], k)
        with np.errstate(divide="ignore"):
            spread[read] = np.where(
                below < above, special.ndtri_exp(below), -special.ndtri_exp(above)
            )
    scale, delta, alpha = _dagostino(n)
    with np.errstate(invalid="ignore"):
        skew = delta * np.arcsinh(skewness * scale / alpha)
    return np.stack([mean * np.sqrt(n), spread, skew, _anscombe_glynn(n, kurtosis)], axis=-1)


def _q_moments(z: NDArray, codes: NDArray[np.intp], width: int) -> tuple[NDArray, ...]:
    """Each group's count, mean, unbiased variance, and moment-ratio skewness and kurtosis of
    ``z``'s rows, one row of ``width`` groups per row of ``z``, as ``q_statistics`` forms them.
    Central moments are summed about each group's mean."""
    count = len(z)
    cells = (codes[None, :] + width * np.arange(count)[:, None]).ravel()
    n = np.bincount(codes, minlength=width).astype(np.float64)

    def sums(values: NDArray) -> NDArray:
        return np.bincount(cells, weights=values.ravel(), minlength=count * width).reshape(
            count, width
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        mean = sums(z) / n
        centred = z - mean[:, codes]
        m2, m3, m4 = (sums(centred**power) / n for power in (2, 3, 4))
        return n, mean, m2 * n / (n - 1.0), m3 / m2**1.5, m4 / m2**2


def _q_table(z: NDArray, codes: NDArray[np.intp], width: int) -> NDArray[np.float64]:
    """The Q-statistics of each row of ``z`` (``_q_scores``): a row per group of ``codes``, then,
    over several groups, one of every value, ``(rows of z, rows of the table, 4)``."""
    table = _q_scores(*_q_moments(z, codes, width))
    if width == 1:
        return table
    overall = _q_scores(*_q_moments(z, np.zeros(z.shape[1], dtype=np.intp), 1))
    return np.concatenate([table, overall], axis=1)


def _q_largest(
    block: Callable[[slice], NDArray], count: int, codes: NDArray[np.intp], width: int
) -> NDArray[np.float64]:
    """Each of ``count`` replicates' largest ``|score|`` over its Q-statistics table, read in
    blocks of ``_REPLICATE_BLOCK``: ``block(rows)`` gives the replicates ``rows``' residuals,
    one row each, over the occurrences ``codes`` groups."""
    largest = np.empty(count)
    for start in range(0, count, _REPLICATE_BLOCK):
        rows = slice(start, min(start + _REPLICATE_BLOCK, count))
        largest[rows] = np.nanmax(np.abs(_q_table(block(rows), codes, width)), axis=(1, 2))
    return largest


# The cache belongs to this module and lives for the process. Its key, the panels' sizes, is the
# whole input, as ``_worm_known_level``'s is: the seed is fixed and no model state enters, so
# nothing invalidates an entry. It holds one float per entry.
@functools.lru_cache(maxsize=64)
def _q_known_band(sizes: tuple[int, ...]) -> float:
    """The worm plot's Q-statistics cut on ``|score|`` on the rows the model was fitted on, for
    panels of ``sizes`` points: Barnard's rule at ``CHECK_ALPHA`` over as many replicates of iid
    N(0, 1) residuals at those sizes as ``_WORM_UNIFORMS`` allows, drawn from ``CHECK_SEED``,
    each replicate's statistic its largest score over its table. The skewness's and kurtosis's
    scores are approximate where a Bonferroni cut over a table falls, at tails of about 1e-3 to
    1e-4, and Anscombe and Glynn's leaves its tail up to twice the nominal there; the rule holds
    the table at ``CHECK_ALPHA`` exactly, over the seed, whatever its scores' accuracy."""
    total = sum(sizes)
    draws = next((b for b in _WORM_KNOWN_DRAWS if b * total <= _WORM_UNIFORMS), CHECK_DRAWS)
    normals = _residual_rng(CHECK_SEED, _Q_STREAM)
    codes = np.repeat(np.arange(len(sizes)), sizes)

    def block(rows: slice) -> NDArray[np.float64]:
        return normals.standard_normal((rows.stop - rows.start, total))

    largest = _q_largest(block, draws, codes, len(sizes))
    return monte_carlo_level(largest, alpha=CHECK_ALPHA, larger_is_extreme=True)


def _interval_labels(intervals: Sequence[tuple[float, float]]) -> list[str]:
    """``low to high`` for each interval, every edge at the fewest significant figures from four
    that print the distinct edges distinctly, so no two panels read alike. Seventeen print every
    float64 distinctly."""
    edges = {edge for interval in intervals for edge in interval}
    digits = next(d for d in range(4, 18) if len({f"{e:.{d}g}" for e in edges}) >= len(edges))
    return [f"{low:.{digits}g} to {high:.{digits}g}" for low, high in intervals]


def _worm_body(
    fitted, frame: EagerFrame, sample: _ResidualSample, name: str, simulated
) -> dict[str, Any]:
    groups = _input_axis(frame, sample, name, _levelled(fitted), WORM_GROUPS)
    # A group no occurrence falls in has no panel.
    kept = np.flatnonzero(np.bincount(groups.codes, minlength=groups.n_groups)).tolist()
    if len(kept) > WORM_MAX_PANELS:
        raise CheckUnavailable(
            _WORM_TOO_LARGE.format(name=name, panels=len(kept), limit=WORM_MAX_PANELS)
        )
    members = [np.flatnonzero(groups.codes == p) for p in kept]
    if groups.levels is None:
        intervals = [(float(groups.edges[p]), float(groups.edges[p + 1])) for p in kept]
        labels = _interval_labels(intervals)
    else:
        intervals, labels = [None] * len(kept), [groups.levels[p] for p in kept]
    # Compare pairs a panel with the fit's by its identity: its level's, or its distinct title.
    keys = labels if groups.keys is None else [groups.keys[p] for p in kept]

    def least(quantiles: NDArray[np.float64]) -> tuple[float, float | None]:
        def blocks():
            return (np.sort(quantiles[:, rows], axis=1) for rows in members)

        level = _panel_levels(blocks(), log=False)
        return level, _panel_levels(blocks(), log=True) if level < _LOG_BELOW else None

    replicates = simulated()
    found = _replicate_level(lambda: replicates, least)
    sizes = tuple(len(rows) for rows in members)
    if found.value is None:
        local_level, log = _worm_known_level(sizes), False
    else:
        local_level, log = found.band_level()
    panels, outside = [], 0
    for label, key, interval, rows in zip(labels, keys, intervals, members, strict=True):
        z = np.sort(sample.quantile[rows])
        lower, upper, median, stated = _normal_band(len(z), local_level, log=log)
        leaves = (z < lower) | (z > upper)
        index = _shown(z, lower, upper, leaves, budget=WORM_DISPLAY_POINTS, ends=_WORM_ENDS)
        theoretical = special.ndtri(median)
        outside += int(np.count_nonzero(leaves))
        panels.append(
            {
                "label": label,
                "key": key,
                "n": len(z),
                "interval": interval,
                "index": index,
                "z": theoretical[index],
                "deviation": (z - theoretical)[index],
                "band_lower": (lower - theoretical)[index],
                "band_upper": (upper - theoretical)[index],
                "outside": int(np.count_nonzero(leaves)),
            }
        )
    # The table is keyed by panel, so panels that print alike keep a row each, and the labels
    # are attached after.
    ordered = np.concatenate(members)
    codes = np.repeat(np.arange(len(members)), sizes)
    scores = _q_table(sample.quantile[ordered][None, :], codes, len(members))[0]
    if found.value is None:
        q_band = _q_known_band(sizes)
    else:

        def block(rows: slice) -> NDArray[np.float64]:
            return replicates.quantiles[rows][:, ordered]

        largest = _q_largest(block, len(replicates.quantiles), codes, len(members))
        q_band = monte_carlo_level(largest, alpha=CHECK_ALPHA, larger_is_extreme=True)
    with np.errstate(invalid="ignore"):
        flagged = np.any(np.abs(scores) > q_band, axis=1)
    named = [*zip(labels, sizes, strict=True), (_Q_OVERALL, len(ordered))][: len(scores)]
    # JSON sends an infinite score and a moment not read alike, as null, so each row names its
    # infinite scores, low or high: a variance of zero's, or a kurtosis past its transform's pole.
    rows_out = [
        {
            "group": str(group),
            "n": n,
            **dict(zip(_Q_COLUMNS, row, strict=True)),
            "extreme": {
                column: "low" if score < 0 else "high"
                for column, score in zip(_Q_COLUMNS, row, strict=True)
                if np.isinf(score)
            },
            "flagged": bool(flag),
        }
        for (group, n), row, flag in zip(named, scores, flagged, strict=True)
    ]
    body = {
        "input": name,
        "panels": panels,
        "q_statistics": rows_out,
        "q_band": q_band,
        "alpha": CHECK_ALPHA,
        **stated,
        **found.fields(),
    }
    return _answered(body, outside=outside, cells=len(ordered))


def _no_quote(fitted, dataset: EvaluationDataset, y, refused: NoPredictedMeanError) -> str:
    """The page's sentence for ``refused``, its rows named among the split's own."""
    positions = resolve_likelihood_weights(
        dataset.sample_weight,
        n_observations=y.size,
        contract=fitted.fit_state.weight_contract,
    ).input_positions
    return no_quote_message(refused._restated(np.asarray(positions)[refused.positions], y.size))


class _Level(NamedTuple):
    """Where a body's band level comes from: replicates of a held-out split, or known parameters.

    ``value`` is the level the check's replicates give, or ``None`` for the known-parameter
    level; ``note`` is the page's sentence when a held-out split keeps that level.
    ``log_value`` is the level's natural log where it lies below twice the least normal float,
    and ``None`` elsewhere.
    """

    value: float | None
    n_draws: int
    note: str | None
    log_value: float | None = None

    def band_level(self) -> tuple[float | None, bool]:
        """The level a band is drawn at, and whether it is a natural log."""
        if self.log_value is not None:
            return self.log_value, True
        return self.value, False

    def fields(self) -> dict[str, Any]:
        simulated = self.value is not None
        return {
            "level_source": "simulated" if simulated else "known",
            "n_draws": self.n_draws if simulated else 0,
            "level_note": None if simulated else self.note,
        }


def _level(
    report: str,
    model: Any,
    dataset: EvaluationDataset,
    inputs: Sequence[str],
    replicates: NullReplicates | None,
    fitted: Any,
) -> _Level:
    """The level of ``report``'s band on ``dataset``: known on the fitted rows, else simulated."""
    if dataset.name == _FIT_ROWS:
        return _Level(None, 0, None)
    if replicates is None:
        replicates = null_replicates(model, dataset, inputs=inputs, fitted=fitted)
    return _Level(
        replicates.levels.get(report),
        replicates.n_draws,
        replicates.note,
        replicates.log_levels.get(report),
    )


def _graph_reason(report: str, graph_inputs: Sequence[str], inputs: Sequence[str]) -> str | None:
    """Why the inputs a user picked for ``report`` cannot be read; ``None`` when they can."""
    if report not in INPUT_CHECKS:
        return None
    picked = list(graph_inputs)
    repeated = [name for name in dict.fromkeys(picked) if picked.count(name) > 1]
    if repeated:
        return _REPEATED_INPUT.format(name=repeated[0])
    if not inputs:
        return _NO_INPUT.format(label=_LABELS[report])
    dropped = [name for name in picked if name not in inputs]
    return _DROPPED_INPUT.format(name=dropped[0]) if dropped else None


def _replicates_of(
    model: Any,
    dataset: EvaluationDataset,
    inputs: Sequence[str],
    replicates: NullReplicates | None,
    fitted: Any,
) -> NullReplicates | None:
    """``dataset``'s replicates, simulated here when none are given; ``None`` on the rows the
    model was fitted on, whose bands keep their known level."""
    if dataset.name == _FIT_ROWS:
        return None
    if replicates is None:
        return null_replicates(model, dataset, inputs=inputs, fitted=fitted)
    return replicates


def _body(
    report: str,
    model: Any,
    dataset: EvaluationDataset,
    inputs: Sequence[str],
    graph_inputs: Sequence[str],
    replicates: NullReplicates | None,
    fitted: Any,
    drawn: tuple[Any, Any] = (None, None),
):
    law = _law_model(model)
    if law is None:
        raise CheckUnavailable(_NOT_LSS)
    fitted = _fitted_core(law) if fitted is None else fitted
    if report in _MEAN_REPORTS or report in _THRESHOLD_REPORTS:
        from superglm.editor import mean_checks, threshold_checks  # they import this module

        module = mean_checks if report in _MEAN_REPORTS else threshold_checks
        posterior, against = drawn
        return module.report_body(
            report, model, dataset, graph_inputs, scored=fitted, fit=posterior, against=against
        )
    reason = (
        _unsupported(report, fitted.family)
        or _rows_reason(law, dataset, fitted)
        or _graph_reason(report, graph_inputs, inputs)
    )
    if reason is not None:
        raise CheckUnavailable(reason)
    y = _outcomes(fitted, dataset)
    # The level is read once the body's own rows are known to be scorable.
    level = functools.partial(_level, report, model, dataset, inputs, replicates, fitted)
    simulated = functools.partial(_replicates_of, model, dataset, inputs, replicates, fitted)
    try:
        if report == "check_ae":
            return _ae_body(fitted, dataset, y, inputs, level)
        residuals = _residuals(fitted, dataset, y)
        if report == "check_qq":
            found = level()
            quantile = _sample_residuals(residuals, seed=CHECK_SEED).quantile
            cut, log = found.band_level()
            return {**qq_from_residuals(quantile, local_level=cut, log=log), **found.fields()}
        if report == "check_pit":
            return _pit_body(residuals, level())
        if report == "check_calibration":
            return _calibration_body(fitted, dataset, y, residuals, level())
        frame = _retained_rows(
            fitted, dataset.X, y, sample_weight=dataset.sample_weight, offsets=dataset.offset
        ).frame
        sample = _sample_residuals(residuals, seed=CHECK_SEED)
        if report == "check_residuals":
            return _residuals_body(fitted, frame, residuals.theta, sample, inputs, level)
        if report == "check_residual_map":
            return _map_body(fitted, frame, sample, graph_inputs, simulated)
        return _worm_body(fitted, frame, sample, graph_inputs[0], simulated)
    except NoPredictedMeanError as refused:
        raise CheckUnavailable(_no_quote(fitted, dataset, y, refused)) from None


def check_body(
    report: str,
    model: Any,
    dataset: EvaluationDataset,
    *,
    inputs: Sequence[str],
    graph_inputs: Sequence[str] = (),
    replicates: NullReplicates | None = None,
    fitted: Any = None,
    posterior: Any = None,
    against: Any = None,
) -> dict[str, Any]:
    """One model's body of ``report`` on ``dataset``; ``inputs`` are the model's inputs that
    read one column (:func:`check_inputs`), which actual over expected and residuals by input
    group by. ``graph_inputs`` are the arguments a check of ``GRAPH_ARGUMENTS`` reads, as many
    as it takes: the residual map's two axes, the worm plot's one, Exceedance reliability's
    threshold as text, or the column Edit against fit splits its gap by (or none), which its
    By threshold facet reads too (``graph_arguments``). An input given twice, or one
    ``inputs`` lacks, gives the unavailable body with its sentence.

    The mean cards (:mod:`superglm.editor.mean_checks`) draw their own replicates, so they read
    no ``replicates``. ``posterior`` is the fitted model whose posterior their held-out band
    draws (``fitted`` when omitted): the fit a hand edit was made on. ``against`` is the fitted
    model Edit against fit compares ``model`` with; without one there is no edit to compare.

    On the rows the model was fitted on (the split named ``"train"``) the band
    has its known-parameter level. On any other split the level is read from ``replicates``,
    :func:`null_replicates` of this model, split and inputs, which one simulation gives every
    check; with none given the body simulates its own. Each available body says which in
    ``level_source`` (``"simulated"`` or ``"known"``), ``n_draws`` (0 when known) and
    ``level_note`` (the page's sentence when a held-out split keeps the known level, else
    ``None``).

    ``fitted``, the fitted model ``model`` held when the caller captured it (``model``'s own
    when omitted), is the fit scored, as :func:`null_replicates` simulates it: a refit in place
    replaces ``model``'s, so a body read against a captured fit's levels reads that fit too.
    """
    reports = (*CHECK_REPORTS, *GRAPH_ARGUMENTS, *GRAPH_FACETS)
    if report not in reports:
        raise ValueError(f"report must be one of {reports}; got {report!r}")
    _, least, most = graph_arguments(report)
    if not least <= len(graph_inputs) <= most:
        takes = least if least == most else f"{least} or {most}"
        raise ValueError(f"{report} reads {takes} inputs; got {list(graph_inputs)!r}")
    try:
        return _body(
            report,
            model,
            dataset,
            inputs,
            graph_inputs,
            replicates,
            fitted,
            (posterior, against),
        )
    except CheckUnavailable as unavailable:
        return _unavailable(unavailable.reason)


class _NotSampled(Exception):  # noqa: N818 - the level falls back, not a fault
    """The split's replicates cannot be simulated, so its bands keep the known-parameter level.

    ``note`` is the page's sentence for why: the fit's uncertainty, or the rows.
    """

    def __init__(self, note: str) -> None:
        super().__init__(note)
        self.note = note


class SimulationCancelled(Exception):  # noqa: N818 - the caller stopped it, not a fault
    """A simulation stopped at a block boundary because its caller asked it to; it keeps
    nothing."""


def _unless_cancelled(
    blocks: Iterator[tuple[slice, NDArray[np.float64]]], cancelled: Callable[[], bool]
) -> Iterator[tuple[slice, NDArray[np.float64]]]:
    """``blocks``, asking ``cancelled`` before each is drawn and once more after the last, so
    nothing is scored once it answers true: the stream raises :class:`SimulationCancelled`
    instead."""
    while not cancelled():
        block = next(blocks, None)
        if block is None:
            if cancelled():  # asked again once the blocks end, before the final scoring
                break
            return
        yield block
    raise SimulationCancelled


# Compared and hashed by identity: a cache holds it as a value, keyed by what it was drawn from.
@dataclass(frozen=True, eq=False)
class NullReplicates:
    """One split's simulated null: each check's level, read from ``n_draws`` replicates.

    ``levels`` maps each of ``SIMULATED_REPORTS`` to the level its band is drawn at, Barnard's rule
    at ``CHECK_ALPHA`` over its replicate statistics: Q-Q's local level, the PIT and quantile
    per-cell cuts, and actual over expected's ``z``. Each is one float, exactly the statistic of
    the replicate at that rank. A check maps to ``None`` when it has no level: it is
    unavailable on its own (actual over expected without a finite variance, or with tables the
    rows refuse), its replicate statistics give no finite level, or nothing was simulated.

    ``note`` is the page's sentence for each check that keeps the known-parameter level on this
    split for want of a replicate: the fit's uncertainty could not be sampled, or these rows
    could not be simulated (for every check, for the checks a capped split's sample does not
    reach, or for a check whose level could not be formed). It is ``None`` when every check
    that answers was simulated, when the known level is the right one (the rows the model was
    fitted on), or when no check can answer. Nothing simulated leaves ``n_draws`` 0.

    ``log_levels`` maps Q-Q, PIT, quantile calibration and residuals by input to the natural log
    of their level where it lies below twice the least normal float, read by Barnard's rule from
    the statistics' logs. ``levels`` then holds float64's rounding of it, zero or a subnormal,
    and the band is drawn at the log. Every other check maps to ``None``.

    ``transforms`` are each replicate's transforms of the occurrences Q-Q and PIT read,
    randomised and clipped as the split's are, and ``quantiles`` their quantile residuals,
    scored as the split's are: read-only ``(n_draws, occurrences)`` blocks in the order of the
    split's residual sample (``_sample_residuals`` at ``CHECK_SEED``), or ``None`` when nothing
    was simulated. The checks of ``INPUT_CHECKS`` read their levels from ``quantiles``, binned as
    their own view bins the split; a residual past the clip keeps its place there, which its
    clipped transform does not. Each block holds ``8 n_draws`` bytes per occurrence: 1.6 MB at
    2,000 rows, 79 MB at the sampler's cap of 100,000. A caller that gives ``transforms`` alone
    has ``quantiles`` read as ``ndtri(transforms)``.
    """

    levels: Mapping[str, float | None]
    n_draws: int
    seed: int
    note: str | None = None
    log_levels: Mapping[str, float | None] = field(default_factory=dict)
    transforms: NDArray[np.float64] | None = None
    quantiles: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        for name in ("levels", "log_levels"):
            given = getattr(self, name)
            floats = {
                report: None if (level := given.get(report)) is None else float(level)
                for report in SIMULATED_REPORTS
            }
            object.__setattr__(self, name, MappingProxyType(floats))
        if self.transforms is not None:
            transforms = np.asarray(self.transforms, dtype=np.float64)
            transforms.setflags(write=False)
            object.__setattr__(self, "transforms", transforms)
            if self.quantiles is None:
                object.__setattr__(self, "quantiles", special.ndtri(transforms))
        if self.quantiles is not None:
            quantiles = np.asarray(self.quantiles, dtype=np.float64)
            quantiles.setflags(write=False)
            object.__setattr__(self, "quantiles", quantiles)


class _Split(NamedTuple):
    """A split's retained rows as every check scores them and as each replicate draws them.

    A replicate draws one response per simulated occurrence. Under prior or unit weights these
    are the retained rows, of which Q-Q and PIT read ``read``, the rows ``replication_sample``
    selects (``None`` for all). Under other frequency weights they are the occurrences
    ``replication_sample`` selects, all read; ``per_occurrence`` marks them, each occurrence's
    atom randomised on its own. ``complete`` says they are every occurrence that quantile
    calibration of the response and actual over expected read. ``rows`` is each occurrence's
    retained row, ``prior_law`` its prior weight where the row law carries one, and
    ``total_weights`` each retained row's weight on one occurrence's response in an actual
    total: its prior weight, or one under frequency weights. ``retained`` is the retained rows.
    """

    fitted: Any
    residuals: ResidualSet
    retained: EagerFrame
    frame: EagerFrame
    offsets: Mapping[str, NDArray] | None
    rows: NDArray[np.intp]
    read: NDArray[np.intp] | None
    prior_law: NDArray[np.float64] | None
    total_weights: NDArray[np.float64]
    per_occurrence: bool
    complete: bool


def _split(fitted: Any, dataset: EvaluationDataset) -> _Split:
    """``dataset``'s rows as the checks score them; ``_NotSampled`` when no replicate can.

    A replicate can be drawn for every row under prior weights, and under frequency weights
    for the occurrences ``replication_sample`` selects, which it never expands in full. A
    fractional weight has no literal occurrence, and a truncated or censored row no law a
    replicate draws, so neither is drawn.
    """
    y = _outcomes(fitted, dataset)
    residuals = compute_residuals(
        fitted,
        dataset.X,
        y,
        sample_weight=dataset.sample_weight,
        offsets=dataset.offset,
        seed=CHECK_SEED,
    )
    if residuals.bounds is not None:
        raise _NotSampled(_UNSIMULATED_ROWS)
    retained = _retained_rows(
        fitted, dataset.X, y, sample_weight=dataset.sample_weight, offsets=dataset.offset
    )
    sample = replication_sample(residuals, seed=CHECK_SEED)
    counts = residuals.weights
    # The rule ``_sample_residuals`` follows: such weights read each occurrence on its own.
    per_occurrence = residuals.weight_semantics == "frequency" and bool(np.any(counts != 1.0))
    if per_occurrence:
        if not np.array_equal(counts, np.rint(counts)):
            raise _NotSampled(_UNSIMULATED_ROWS)
        rows, read, total_weights = sample, None, np.ones(residuals.n_rows)
        frame = as_eager_frame(retained.frame.take_rows(rows))
        complete = len(sample) == float(np.sum(counts))
    else:
        rows = np.arange(residuals.n_rows, dtype=np.intp)
        read = None if np.array_equal(sample, rows) else sample
        total_weights, frame, complete = retained.weights, retained.frame, True
    offsets = retained.offsets
    if offsets is not None:
        offsets = {name: np.asarray(values)[rows] for name, values in offsets.items()}
    law = retained.prior_law
    return _Split(
        fitted=fitted,
        residuals=residuals,
        retained=retained.frame,
        frame=frame,
        offsets=offsets,
        rows=rows,
        read=read,
        prior_law=None if law is None else law[rows],
        total_weights=total_weights,
        per_occurrence=per_occurrence,
        complete=complete,
    )


def _draws(fitted: Any, n_draws: int, seed: int) -> PosteriorDraws:
    """The replicates' coefficients, ``N(beta_hat, V)``; ``_NotSampled`` when ``V`` refuses."""
    try:
        return posterior_draws(fitted, n_draws, covariance="fixed", seed=seed)
    except ValueError as refused:
        raise _NotSampled(_UNSAMPLED_FIT) from refused


def _simulated_responses(
    split: _Split, draws: PosteriorDraws, seed: int
) -> Iterator[tuple[slice, NDArray[np.float64]]]:
    """Yield ``(occurrences, responses)`` blocks, one response row per draw.

    Each draw is pushed to the occurrences' parameters and each response drawn through the
    family's quantile function at a uniform, as ``posterior_predictive`` draws them. A draw
    that leaves a parameter without a value or outside its support on some row, or a response
    that is not finite, is ``_NotSampled``; the family's refusal of a draw's law propagates.
    """
    family = split.fitted.family
    uniforms = _residual_rng(seed, _RESPONSE_STREAM)
    blocks = posterior_parameters(
        split.fitted,
        split.frame,
        draws,
        offsets=split.offsets,
        chunk_rows=_SIMULATION_ROWS,
        name_levels=False,
    )
    for span, theta in _within_support(blocks):
        if not np.all(np.isfinite(theta)):
            raise _NotSampled(_UNSIMULATED_ROWS)
        count, width, k = theta.shape
        levels = uniforms.uniform(_PROBABILITY_MARGIN, 1.0 - _PROBABILITY_MARGIN, (count, width))
        flat = theta.reshape(-1, k)
        drawn = (
            family.quantile(levels.ravel(), flat)
            if split.prior_law is None
            else family.quantile_prior_weighted(
                levels.ravel(), flat, np.tile(split.prior_law[span], count)
            )
        )
        responses = np.asarray(drawn, dtype=np.float64).reshape(count, width)
        if not np.all(np.isfinite(responses)):
            raise _NotSampled(_UNSIMULATED_ROWS)
        yield span, responses


def _within_support(blocks: Iterator[tuple[slice, NDArray]]) -> Iterator[tuple[slice, NDArray]]:
    """``posterior_parameters``' blocks; a draw it refuses as outside a support is
    ``_NotSampled``, and any other refusal a fault."""
    try:
        yield from blocks
    except ValueError as refused:
        if _OUTSIDE_SUPPORT not in str(refused):
            raise
        raise _NotSampled(_UNSIMULATED_ROWS) from refused


def _transforms(
    split: _Split,
    span: slice,
    responses: NDArray,
    randomise: Callable[[NDArray, NDArray], tuple[NDArray, NDArray]] | None,
) -> tuple[NDArray, NDArray]:
    """Each response's transform under the fitted law, randomised and clipped as the split's,
    and its quantile residual, read past the clip from its log tails as the split's are."""
    family = split.fitted.family
    count, width = responses.shape
    theta = np.tile(split.residuals.theta[split.rows[span]], (count, 1))
    values = responses.ravel()
    law = None if split.prior_law is None else np.tile(split.prior_law[span], count)
    upper = np.asarray(
        family.cdf(values, theta) if law is None else family.cdf_prior_weighted(values, theta, law),
        dtype=np.float64,
    ).reshape(count, width)
    lower, drawn, r = upper, upper, np.ones(upper.shape)
    if randomise is not None:
        lower = np.asarray(
            family.cdf_left_limit(values, theta, weights=law), dtype=np.float64
        ).reshape(count, width)
        drawn, r = randomise(lower, upper)
    windows = _law_windows(family, values, theta, law)
    quantiles = _quantiles(
        drawn.ravel(), r.ravel(), _log_tails(lower.ravel(), upper.ravel(), windows)
    )[0]
    return np.clip(drawn, _PROBABILITY_FLOOR, _PROBABILITY_CEILING), quantiles.reshape(count, width)


def _atom_randomiser(
    split: _Split, count: int
) -> Callable[[NDArray, NDArray], tuple[NDArray, NDArray]]:
    """Each replicate's transforms, each atom ``lower < upper`` drawn as the split's own are.

    ``compute_residuals`` draws ``uniform(lower, upper)`` for every row, atom or not, from
    stream 0 of ``CHECK_SEED``, and ``_sample_residuals`` keeps those under prior or unit
    weights. Under other frequency weights it draws each selected occurrence at an atom anew,
    in order, from stream 1, and nothing for the others. Each replicate continues its own copy
    of that stream block by block, so it is randomised as a split with its responses would be.
    """
    streams = [_residual_rng(CHECK_SEED, 1 if split.per_occurrence else 0) for _ in range(count)]

    def randomise(lower: NDArray, upper: NDArray) -> tuple[NDArray, NDArray]:
        drawn = np.array(upper, dtype=np.float64)
        r = np.ones(drawn.shape)
        for stream, row, at, low, high in zip(streams, drawn, r, lower, upper, strict=True):
            atoms = low < high
            if split.per_occurrence:
                at[atoms] = stream.uniform(size=np.count_nonzero(atoms))
            else:
                at[atoms] = stream.uniform(size=len(low))[atoms]
            row[atoms] = low[atoms] + (high[atoms] - low[atoms]) * at[atoms]
        return drawn, r

    return randomise


def _cell_totals(codes: NDArray[np.intp], values: NDArray, width: int) -> NDArray:
    """Per draw, the sum of ``values`` over each cell: ``codes`` is ``(rows, tables)``."""
    count = len(values)
    cells = codes[None, :, :] + (width * np.arange(count))[:, None, None]
    weights = np.broadcast_to(values[:, :, None], cells.shape)
    return np.bincount(cells.ravel(), weights=weights.ravel(), minlength=count * width).reshape(
        count, width
    )


def _quantile_thresholds(split: _Split) -> NDArray[np.float64]:
    """Each retained row's predicted quantile at each level of ``QUANTILE_GRID``."""
    law = None if split.prior_law is None else split.residuals.prior_weights
    _, quantile = _row_law(split.fitted.family, law)
    theta = split.residuals.theta
    return np.column_stack(
        [
            np.asarray(quantile(np.full(len(theta), p), theta), dtype=np.float64)
            for p in QUANTILE_GRID
        ]
    )


def _ae_statistics(tables: list[_AETable], totals: NDArray) -> NDArray[np.float64] | None:
    """Per replicate, the largest score (:func:`_ae_scores`) over the cells read."""
    expected = np.concatenate([table.check.expected for table in tables])
    se = np.concatenate([table.check.ratio_se for table in tables])
    log_zero = np.concatenate([table.log_zero for table in tables])
    cells = _ae_read(se)
    if not np.any(cells):
        return None
    ratio = totals[:, cells] / expected[cells]
    return np.max(_ae_scores(ratio, se[cells], log_zero[cells]), axis=1)


class _Scores(NamedTuple):
    """What the replicates give: each replicate's sorted quantile residuals the Q-Q plot reads,
    a ``(replicates, n)`` block; each other check's statistic per replicate, or ``None`` where it
    has none; each replicate's PIT histogram; each actual-over-expected table's
    ``(replicates, cells)`` actual totals by name; the natural logs of the PIT, quantile
    calibration and residual statistics; and the quantile residuals and the transforms
    unsorted, in the sample's order."""

    quantiles: NDArray[np.float64]
    statistics: dict[str, NDArray[np.float64] | None]
    counts: NDArray[np.int64]
    totals: dict[str, NDArray[np.float64]]
    log_statistics: dict[str, NDArray[np.float64] | None]
    occurrences: NDArray[np.float64] | None = None
    transforms: NDArray[np.float64] | None = None

    def levels(self) -> tuple[dict[str, float | None], dict[str, float], bool]:
        """Each check's level by Barnard's rule at ``CHECK_ALPHA``, Q-Q's read exactly; the
        natural log of each level below twice the least normal float, read by the same rule
        from the statistics' logs; and whether some check's level could not be formed.

        Each level is selected on its own: a check whose replicate statistics give no finite
        level (one undefined, too few replicates) has none, and the others keep theirs.
        """
        # Each residual's tails, so one whose PIT rounds to 1, or to 0, keeps them.
        pit, log_p, log_q = residual_tails(self.quantiles)
        selections = {
            "check_qq": functools.partial(
                _monte_carlo_order_statistic_level, pit, alpha=CHECK_ALPHA, log_q=log_q
            )
        }
        for report, values in self.statistics.items():
            if values is not None:
                # Actual over expected's statistic is large when extreme, the others small.
                selections[report] = functools.partial(
                    monte_carlo_level,
                    values,
                    alpha=CHECK_ALPHA,
                    larger_is_extreme=report == "check_ae",
                )
        in_logs = {
            "check_qq": functools.partial(
                _monte_carlo_order_statistic_level,
                pit,
                alpha=CHECK_ALPHA,
                log=True,
                log_q=log_q,
                log_p=log_p,
            )
        }
        for report, values in self.log_statistics.items():
            if values is not None:
                in_logs[report] = functools.partial(monte_carlo_level, values, alpha=CHECK_ALPHA)
        levels: dict[str, float | None] = dict.fromkeys(self.statistics)
        log_levels: dict[str, float] = {}
        for report, select in selections.items():
            with contextlib.suppress(ValueError):
                level = select()
                levels[report] = level if math.isfinite(level) else None
                if report in in_logs and level < _LOG_BELOW:
                    log_levels[report] = in_logs[report]()
        refused = any(levels.get(report) is None for report in selections)
        return levels, log_levels, refused


def _scores(
    split: _Split,
    blocks: Iterable[tuple[slice, NDArray[np.float64]]],
    count: int,
    tables: list[_AETable],
    binnings: Sequence[_Binning] = (),
) -> _Scores:
    """Each check's statistic on every replicate, each scored as the split's rows are.

    ``blocks`` are ``(occurrences, responses)`` with one response row per replicate. One pass
    keeps each replicate's transforms, its exceedance counts of the predicted quantiles and its
    actual-over-expected cell totals; Q-Q and PIT then read the transforms of the occurrences
    they read. Quantile calibration of the response and actual over expected read every
    occurrence, so they have no statistic unless the split's are all simulated, and ``tables``
    are empty unless they are. ``binnings`` are residuals by input's panels over the retained
    rows, whose statistic reads the transforms Q-Q and PIT read.
    """
    occurrences = len(split.rows)
    randomised = isinstance(split.fitted.family, AtomFamily)
    randomise = _atom_randomiser(split, count) if randomised else None
    grid = np.asarray(QUANTILE_GRID)
    thresholds = _quantile_thresholds(split) if split.complete and not randomised else None
    starts = np.cumsum([0] + [table.check.expected.size for table in tables])
    codes = np.column_stack(
        [table.codes + start for table, start in zip(tables, starts[:-1], strict=True)]
        or [np.zeros(split.residuals.n_rows, dtype=np.intp)]
    )
    width = max(int(starts[-1]), 1)
    # Only the occurrences Q-Q and PIT read are kept, in ``split.read``'s order: ``order`` sorts
    # them by occurrence, so each block finds its own by a search.
    chosen = np.arange(occurrences, dtype=np.intp) if split.read is None else split.read
    order = np.argsort(chosen, kind="stable")
    by_occurrence = chosen[order]
    read = np.empty((count, len(chosen)))
    read_quantiles = np.empty((count, len(chosen)))
    exceeded = np.zeros((count, grid.size), dtype=np.int64)
    totals = np.zeros((count, width))
    for span, responses in blocks:
        rows = split.rows[span]
        lo, hi = np.searchsorted(by_occurrence, (span.start, span.stop))
        transforms, quantiles = _transforms(split, span, responses, randomise)
        read[:, order[lo:hi]] = transforms[:, by_occurrence[lo:hi] - span.start]
        read_quantiles[:, order[lo:hi]] = quantiles[:, by_occurrence[lo:hi] - span.start]
        if thresholds is not None:
            exceeded += np.count_nonzero(responses[:, :, None] > thresholds[rows], axis=1)
        if tables:
            totals += _cell_totals(codes[rows], split.total_weights[rows] * responses, width)

    # Binned as ``pit_payload`` bins the split, one replicate at a time.
    pit = np.stack([np.histogram(row, bins=PIT_BINS, range=(0.0, 1.0))[0] for row in read])
    calibration = log_calibration = None
    if randomised:
        # A family with an atom reads quantile calibration on the randomised transform.
        exceeded = np.column_stack([np.count_nonzero(read > p, axis=1) for p in grid])
        calibration, log_calibration = _cell_statistics(exceeded, read.shape[1], 1.0 - grid)
    elif thresholds is not None:
        calibration, log_calibration = _cell_statistics(exceeded, occurrences, 1.0 - grid)
    # Residuals by input reads each occurrence read in the bins of its retained row.
    retained = split.rows[chosen]
    panels = [(binning.codes[retained], binning.n_groups) for binning in binnings]
    occurrences = read_quantiles.copy()
    residual = _residual_statistics(occurrences, panels) if panels else None
    read_quantiles.sort(axis=1)
    pit_levels, log_pit_levels = _cell_statistics(pit, read.shape[1], 1.0 / PIT_BINS)
    statistics = {
        "check_pit": pit_levels,
        "check_calibration": calibration,
        "check_ae": _ae_statistics(tables, totals) if tables else None,
        "check_residuals": None if residual is None else np.exp(residual),
    }
    by_table = {
        table.check.covariate: totals[:, start:end]
        for table, start, end in zip(tables, starts[:-1], starts[1:], strict=True)
    }
    log_statistics = {
        "check_pit": log_pit_levels,
        "check_calibration": log_calibration,
        "check_residuals": residual,
    }
    return _Scores(read_quantiles, statistics, pit, by_table, log_statistics, occurrences, read)


def _cell_statistics(
    counts: NDArray, trials: Any, probability: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each replicate's binomial cell level and its natural log."""
    return (
        _binomial_cell_levels(counts, trials, probability),
        _binomial_cell_levels(counts, trials, probability, log=True),
    )


def _replicates(
    fitted: Any,
    dataset: EvaluationDataset,
    inputs: Sequence[str],
    *,
    n_draws: int,
    seed: int,
    responses: NDArray[np.float64] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[_Split, _Scores, int]:
    """The split, what its replicates give and how many there are; ``_NotSampled`` when none.

    ``responses``, one row per replicate over the occurrences the replicates draw, stand in for
    simulated ones. ``cancelled`` is asked before each block is drawn (see ``null_replicates``).
    """
    y = _outcomes(fitted, dataset)
    split = _split(fitted, dataset)
    tables: list[_AETable] = []
    # Actual over expected reads every occurrence, so its tables are built only when every one
    # is simulated. Its preparation stands alone: tables the rows refuse, or a law without a
    # finite variance, leave it without a statistic and the other checks simulated, and its
    # own body meets the same refusal on the same rows.
    if split.complete and _unsupported("check_ae", fitted.family) is None:
        with contextlib.suppress(CheckUnavailable, ValueError):
            tables = _ae_tables(fitted, dataset, y, inputs)
    # So do residuals by input's panels: bins the rows refuse leave it without a statistic.
    binnings: list[_Binning] = []
    with contextlib.suppress(ValueError):
        found = _residual_binnings(fitted, split.retained, split.residuals.theta, inputs)
        binnings = [binning for _, _, binning in found]
    if responses is None:
        draws = _draws(fitted, n_draws, seed)
        count, blocks = draws.n_draws, _simulated_responses(split, draws, seed)
        if cancelled is not None:
            blocks = _unless_cancelled(blocks, cancelled)
    else:
        given = np.atleast_2d(np.asarray(responses, dtype=np.float64))
        spans = (
            slice(start, min(start + _SIMULATION_ROWS, given.shape[1]))
            for start in range(0, given.shape[1], _SIMULATION_ROWS)
        )
        count, blocks = len(given), ((span, given[:, span]) for span in spans)
    return split, _scores(split, blocks, count, tables, binnings), count


def null_replicates(
    model: Any,
    dataset: EvaluationDataset,
    *,
    inputs: Sequence[str],
    n_draws: int = CHECK_DRAWS,
    seed: int = CHECK_SEED,
    fitted: Any = None,
    cancelled: Callable[[], bool] | None = None,
) -> NullReplicates:
    """Simulate the null of ``dataset``'s checks once and read each check's level from it.

    ``n_draws`` coefficient sets are drawn from ``N(beta_hat, V)``, the fit's posterior
    (:func:`superglm.distributional.posterior.posterior_draws`, fixed smoothing), and each is
    pushed to the split's rows. Each replicate draws one response per occurrence the checks
    read through the family's quantile function (prior weights and offsets as the split's rows
    carry them; each frequency occurrence its own response), and is scored with the fitted
    model exactly as the split is: the same transform, the same randomisation of atoms, the
    same cells. Each check's level is Barnard's rule over its replicates' statistics, and only
    the levels are kept. ``inputs`` are the columns actual over expected groups by.

    The rows the model was fitted on (the split named ``"train"``) keep the known-parameter
    bands, so nothing is simulated for them, nor for a model or split no check can answer.
    Where the posterior refuses its draws, or the rows have no law a replicate can draw
    (truncated or censored rows, a draw that leaves a parameter outside its link's domain, a
    law the family refuses at a draw or at the fit on these rows, a family with no distribution
    function), nothing is simulated and ``note`` says which.
    Beyond the residual sampler's cap a frequency-weighted split draws the occurrences that
    sampler selects, the ones Q-Q, PIT and a randomised quantile calibration read; quantile
    calibration of the response and actual over expected read every occurrence, so they keep
    the known level and ``note`` says why.

    ``fitted``, the fitted model ``model`` held when the caller captured it (``model``'s own
    when omitted), is the fit simulated: a refit in place replaces ``model``'s, so a caller
    that keys the result on a captured fit simulates that fit. ``cancelled`` is asked before
    each block of rows is drawn, and once it answers true the simulation stops there with
    :class:`SimulationCancelled`.
    """
    nothing = NullReplicates(levels={}, n_draws=0, seed=int(seed))
    law = _law_model(model)
    if law is None or dataset.name == _FIT_ROWS:
        return nothing
    fitted = _fitted_core(law) if fitted is None else fitted
    if _rows_reason(law, dataset, fitted) is not None:
        return nothing
    family = fitted.family
    if not isinstance(family, DistributionFunctionFamily) or response_spec(family).shape:
        return NullReplicates(levels={}, n_draws=0, seed=int(seed), note=_UNSIMULATED_ROWS)
    try:
        split, scores, count = _replicates(
            fitted, dataset, inputs, n_draws=int(n_draws), seed=int(seed), cancelled=cancelled
        )
    except NoPredictedMeanError:
        return nothing
    except _NotSampled as unsampled:
        return NullReplicates(levels={}, n_draws=0, seed=int(seed), note=unsampled.note)
    except _UNDRAWN_REFUSALS:
        return NullReplicates(levels={}, n_draws=0, seed=int(seed), note=_UNSIMULATED_ROWS)
    levels, log_levels, refused = scores.levels()
    return NullReplicates(
        levels=levels,
        n_draws=count,
        seed=int(seed),
        note=_UNSIMULATED_ROWS if refused or not split.complete else None,
        log_levels=log_levels,
        transforms=scores.transforms,
        quantiles=scores.occurrences,
    )


def _replicate_responses(
    model: Any, dataset: EvaluationDataset, *, n_draws: int = CHECK_DRAWS, seed: int = CHECK_SEED
) -> NDArray[np.float64]:
    """The responses :func:`null_replicates` scores, one row per replicate, for tests to read."""
    fitted = _fitted_core(_law_model(model))
    split = _split(fitted, dataset)
    blocks = _simulated_responses(split, _draws(fitted, n_draws, seed), seed)
    return np.concatenate([responses for _, responses in blocks], axis=1)


def _scored_replicates(
    model: Any,
    dataset: EvaluationDataset,
    *,
    inputs: Sequence[str],
    responses: NDArray[np.float64] | None = None,
    n_draws: int = CHECK_DRAWS,
    seed: int = CHECK_SEED,
) -> _Scores:
    """What :func:`null_replicates` reads its levels from, PIT histograms and cell totals too,
    for tests.

    ``responses``, one row per replicate over the occurrences the replicates draw, are scored
    in place of simulated ones.
    """
    fitted = _fitted_core(_law_model(model))
    return _replicates(fitted, dataset, inputs, n_draws=n_draws, seed=seed, responses=responses)[1]


def check_report_payload(
    report: str,
    *,
    dataset: EvaluationDataset | None,
    compares_edit: bool,
    edited: dict[str, Any],
    original: dict[str, Any] | None,
    inputs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The ``/report`` payload of ``report``: the edited model's body and the fitted one's.

    ``split`` is ``None`` for a session with no rows to read, whose bodies are unavailable; its
    ``rows_id`` names the rows (``EvaluationDataset.rows_id``), which the page's zoom is kept on,
    and ``left_out``, where present, the sentence for the counted rows a splice leaves out.
    A check of ``GRAPH_ARGUMENTS`` names the ``inputs`` it read, so the page files the reply
    under its graph.
    """
    split = (
        None
        if dataset is None
        else {
            "name": dataset.name,
            "label": dataset.label,
            "n_obs": dataset.n_obs,
            "rows_id": dataset.rows_id,
            **({} if dataset.left_out is None else {"left_out": dataset.left_out}),
        }
    )
    named = {} if inputs is None else {"inputs": list(inputs)}
    return {
        "report": report,
        **named,
        "available": edited["available"],
        "reason": edited["reason"],
        "split": split,
        "compares_edit": bool(compares_edit),
        "models": {"edited": edited, "original": original},
    }


__all__ = [
    "AE_BINS",
    "CHECK_ALPHA",
    "CHECK_DRAWS",
    "CHECK_REPORTS",
    "CHECK_SEED",
    "GRAPH_ARGUMENTS",
    "GRAPH_FACETS",
    "INPUT_CHECKS",
    "MAP_BINS",
    "MAP_MAX_CELLS",
    "PIT_BINS",
    "QQ_DISPLAY_POINTS",
    "QUANTILE_GRID",
    "RESIDUAL_BINS",
    "SIMULATED_REPORTS",
    "WORM_DISPLAY_POINTS",
    "WORM_GROUPS",
    "WORM_MAX_PANELS",
    "CheckUnavailable",
    "NullReplicates",
    "SimulationCancelled",
    "check_body",
    "check_input_kinds",
    "check_inputs",
    "check_report_payload",
    "graph_arguments",
    "null_replicates",
    "offered_checks",
    "qq_from_residuals",
]
