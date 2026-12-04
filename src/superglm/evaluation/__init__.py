"""Mean checks for any fitted model: reliability, paired comparison and Murphy diagrams.

Every function here takes a fitted :class:`~superglm.SuperGLM`, :class:`~superglm.SuperLSS`
or :class:`~superglm.Splice`, a :class:`Forecast`, or arrays of stored predictions, and
returns a frozen payload with ``kind``, ``schema_version`` and ``to_json()``. Nothing here
draws.

* :func:`mean_reliability`: the CORP mean reliability diagram, its whole-graph band and the
  score's split into miscalibration, discrimination and uncertainty.
* :func:`compare`: the paired difference of two models' scores, per unit of weight, with
  clusters, segments, the mean Murphy diagram and a sweep over Tweedie powers.
* :func:`refit_undo`: the share of an edit a refit of the other terms undid.
* :func:`crps_by_threshold`: each model's Brier score of "outcome at most z" over every z,
  whose area is its CRPS, with the difference's band and the split into miscalibration,
  discrimination and uncertainty.
* :func:`score_ladder`: candidate bodies ranked by held-out log score under the rows'
  truncation or censoring, each with its paired gap to the best.
* :func:`gg_map`: a generalized gamma fit placed on the map of its named special cases.
"""

import typing as _typing

from superglm._lazy import attach

if _typing.TYPE_CHECKING:
    from superglm.evaluation.forecast import Forecast, as_forecast
    from superglm.evaluation.ladder import GGMap, ScoreLadder, gg_map, score_ladder
    from superglm.evaluation.murphy import MurphyPayload, elementary_mean_scores
    from superglm.evaluation.paired import compare
    from superglm.evaluation.refit import RefitUndo, refit_undo
    from superglm.evaluation.reliability import MeanReliability, mean_reliability
    from superglm.evaluation.threshold import ThresholdScores, crps_by_threshold

_LAZY_EXPORTS: dict[str, tuple[str, ...]] = {
    "superglm.evaluation.forecast": ("Forecast", "as_forecast"),
    "superglm.evaluation.ladder": ("GGMap", "ScoreLadder", "gg_map", "score_ladder"),
    "superglm.evaluation.murphy": ("MurphyPayload", "elementary_mean_scores"),
    "superglm.evaluation.paired": ("compare",),
    "superglm.evaluation.refit": ("RefitUndo", "refit_undo"),
    "superglm.evaluation.reliability": ("MeanReliability", "mean_reliability"),
    "superglm.evaluation.threshold": ("ThresholdScores", "crps_by_threshold"),
}

__getattr__, __dir__ = attach(__name__, __path__, _LAZY_EXPORTS)

__all__ = [
    "Forecast",
    "GGMap",
    "MeanReliability",
    "MurphyPayload",
    "RefitUndo",
    "ScoreLadder",
    "ThresholdScores",
    "as_forecast",
    "compare",
    "crps_by_threshold",
    "elementary_mean_scores",
    "gg_map",
    "mean_reliability",
    "refit_undo",
    "score_ladder",
]
