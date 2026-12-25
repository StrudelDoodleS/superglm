"""Bounded scalar evaluation cache for one editor widget."""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass
from typing import Any, Literal

from superglm._weight_units import likelihood_scale
from superglm.editor._types import EditableTerm
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.lss.validation import lss_metric_signature
from superglm.editor.lss.view import is_lss
from superglm.editor.splice.view import is_splice
from superglm.inference.information import counted_parameters


@dataclass(frozen=True)
class EvaluationKey:
    """Identify one model/split metric dictionary."""

    role: Literal["original", "current"]
    model_revision: int
    dataset_epoch: int
    split: str
    metric_signature: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class EditMaterializationRequest:
    """Immutable plot-scale snapshot needed to construct one edited model."""

    model_revision: int
    edit_epoch: int
    base_model: Any
    base_fit: Any
    terms: dict[str, EditableTerm]
    dataset: EvaluationDataset | None
    statistics_fallback: str | None = None


@dataclass(frozen=True, slots=True)
class DatasetMetricRequest:
    """Immutable model/dataset references for one scalar metric calculation."""

    key: EvaluationKey
    model: Any
    dataset: EvaluationDataset


def model_metric_signature(model) -> tuple[Any, ...]:
    """Return the fitted state that can change scalar model metrics."""
    if is_lss(model):
        return lss_metric_signature(model)
    if is_splice(model):
        from superglm.editor.splice.validation import splice_metric_signature

        return splice_metric_signature(model)
    family = model._distribution
    link = model._link
    counted = counted_parameters(model)
    return (
        type(family).__module__,
        type(family).__qualname__,
        getattr(family, "p", None),
        getattr(family, "theta", None),
        type(link).__module__,
        type(link).__qualname__,
        # The likelihood scale: every cached scalar is a density or a deviance.
        float(likelihood_scale(model.result).phi),
        counted.fit,
        counted.aic_df,
        counted.bic_df,
    )


class EvaluationCache:
    """Retain original scalars and scalars for at most one current revision.

    The current map also holds, per held-out split, the edit's paired changes against the
    reference model (``metrics.paired_metrics``), keyed by both models' metric signatures and
    cleared with the revision's scalars. Beside a SuperLSS's scalars on a held-out split sit
    the per-row scores they sum (``metrics.compute_dataset_metrics``), under the same key and
    for the same lifetime, which the paired changes read rather than score the rows again.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._original: dict[EvaluationKey, dict[str, float | str]] = {}
        self._current: dict[EvaluationKey, dict[str, float | str]] = {}
        self._scores: dict[str, dict[EvaluationKey, Any]] = {"original": {}, "current": {}}
        self._current_revision: int | None = None

    def advance_current_revision(self, revision: int) -> None:
        """Select a revision and discard all prior current-model values."""
        revision = int(revision)
        with self._lock:
            if self._current_revision != revision:
                self._current.clear()
                self._scores["current"].clear()
                self._current_revision = revision

    def get(self, key: EvaluationKey) -> dict[str, Any] | None:
        """Return an isolated copy of a cached metric dictionary, if present."""
        with self._lock:
            target = self._original if key.role == "original" else self._current
            payload = target.get(key)
            return None if payload is None else copy.deepcopy(payload)

    def scores(self, key: EvaluationKey) -> Any:
        """The per-row scores stored beside ``key``'s scalars, or ``None``; never written to."""
        with self._lock:
            return self._scores[key.role].get(key)

    def put(self, key: EvaluationKey, values: dict[str, Any], scores: Any = None) -> bool:
        """Store scalarized values unless a current-model key is superseded.

        A text value is kept as text: it is the reason a split has no scores. A mapping is
        kept as a copy: a metric's paired change and SE (``metrics.paired_metrics``).
        ``scores``, the per-row scores the scalars sum, are kept beside them as given.
        """
        payload = {
            str(name): value
            if isinstance(value, str)
            else copy.deepcopy(value)
            if isinstance(value, dict)
            else float(value)
            for name, value in values.items()
        }
        with self._lock:
            if key.role == "current" and key.model_revision != self._current_revision:
                return False
            target = self._original if key.role == "original" else self._current
            target[key] = payload
            if scores is not None:
                self._scores[key.role][key] = scores
            return True


__all__ = [
    "DatasetMetricRequest",
    "EditMaterializationRequest",
    "EvaluationCache",
    "EvaluationKey",
    "model_metric_signature",
]
