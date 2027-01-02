"""Evaluation split inputs for editor reports and metrics."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from superglm._frame import as_eager_frame
from superglm.editor.lss.view import parameter_offsets
from superglm.model.fit_state import given_weights

_SPLIT_LABELS = {
    "train": "Train",
    "validation": "Validation",
    "test": "Test",
}

#: Why a split without rows has no scores and no report.
NO_ROWS = "There are no rows to check."

_ROWS_IDS = itertools.count(1)


@dataclass(frozen=True)
class EvaluationDataset:
    """A user-supplied or retained-data evaluation split.

    ``rows_id`` names its set of rows: each dataset made takes a new one, and one made again on
    the same rows passes the old one on (``follow_training_rows``), so a split replaced by other
    rows under its name, the same size included, reads as another. ``left_out`` is the sentence
    that says which counted rows a splice's computations leave out (``splice.levels``).
    """

    name: str
    label: str
    X: Any
    y: Any
    sample_weight: Any = None
    offset: Any = None
    source: str = "supplied"
    left_out: str | None = None
    rows_id: int = field(default_factory=lambda: next(_ROWS_IDS), compare=False, repr=False)

    @property
    def n_obs(self) -> int:
        return len(self.X)


def _validate_evaluation_weights(sample_weight, n_obs: int, *, family=None, weight_semantics):
    """Normalize split weights and enforce the family-specific public contract."""
    if sample_weight is None:
        return None

    from superglm._utils import contract_weights

    return contract_weights(sample_weight, n_obs, family=family, weight_semantics=weight_semantics)


def coerce_evaluation_data(
    *,
    train_data=None,
    validation_data=None,
    test_data=None,
    family=None,
    weight_semantics: str,
    offset_parameters: Sequence[str] | None = None,
) -> dict[str, EvaluationDataset]:
    """Normalize plain ``(X, y[, w[, offset]])`` tuples by split name.

    ``offset_parameters`` names the parameters of a SuperLSS model, whose offsets
    are a dict keyed by those names rather than one array.
    """
    datasets: dict[str, EvaluationDataset] = {}
    for name, data in (
        ("train", train_data),
        ("validation", validation_data),
        ("test", test_data),
    ):
        dataset = coerce_dataset(
            name,
            data,
            family=family,
            weight_semantics=weight_semantics,
            offset_parameters=offset_parameters,
        )
        if dataset is not None:
            datasets[name] = dataset
    return datasets


def coerce_dataset(
    name: str,
    data,
    *,
    family=None,
    weight_semantics: str,
    offset_parameters: Sequence[str] | None = None,
) -> EvaluationDataset | None:
    """Convert a split tuple into an :class:`EvaluationDataset`."""
    if data is None:
        return None
    if not isinstance(data, tuple | list):
        raise TypeError(f"{name}_data must be a tuple like (X, y, sample_weight).")
    if len(data) not in {2, 3, 4}:
        raise ValueError(f"{name}_data must contain 2, 3, or 4 values.")

    X, y = data[0], data[1]
    sample_weight = data[2] if len(data) >= 3 else None
    offset = data[3] if len(data) == 4 else None
    n_obs = int(np.asarray(y).shape[0])
    frame = as_eager_frame(X)
    if len(frame) != n_obs:
        raise ValueError(f"{name}_data X and y lengths differ.")
    from superglm.model.input_validation import contract_rows

    # A validation or test table with no rows has no positive weight to ask for either.
    empty = name in ("validation", "test") and not n_obs and np.size(sample_weight) == 0
    given = None if empty else sample_weight
    y, weights = contract_rows(y, given, family=family, weight_semantics=weight_semantics)
    sample_weight = None if sample_weight is None else weights
    if offset_parameters is not None:
        offset = parameter_offsets(name, offset, offset_parameters, frame)
    elif offset is not None:
        from superglm.model.input_validation import check_offset_index

        check_offset_index(offset, frame, name=f"{name}_data offset")
        if len(offset) != n_obs:
            raise ValueError(f"{name}_data offset length differs from y.")
    return EvaluationDataset(
        name=name,
        label=_SPLIT_LABELS.get(name, name.title()),
        X=frame.native,
        y=y,
        sample_weight=sample_weight,
        offset=offset,
    )


def evaluation_datasets(session) -> list[EvaluationDataset]:
    """Return explicit splits, with retained fit data as a train fallback."""
    explicit = getattr(session, "_evaluation_data", {})
    datasets: list[EvaluationDataset] = []
    retained = retained_fit_dataset(session)
    if "train" in explicit:
        datasets.append(explicit["train"])
    elif retained is not None:
        datasets.append(retained)
    for name in ("validation", "test"):
        if name in explicit:
            datasets.append(explicit[name])
    return [_as_read(session, dataset) for dataset in datasets]


def default_metrics_dataset(session) -> EvaluationDataset | None:
    """Prefer validation metrics, otherwise train/retained fit metrics."""
    explicit = getattr(session, "_evaluation_data", {})
    if "validation" in explicit:
        return _as_read(session, explicit["validation"])
    for dataset in evaluation_datasets(session):
        return dataset
    return None


def _as_read(session, dataset: EvaluationDataset) -> EvaluationDataset:
    """``dataset`` as the session's model reads its rows: a splice's without the rows some
    piece cannot read (``splice.levels.readable_split``), any other model's as it is."""
    from superglm.editor.splice.view import SpliceModelView

    if not isinstance(session.model, SpliceModelView):
        return dataset
    from superglm.editor.splice.levels import readable_split

    return readable_split(session.model, dataset)


def training_export_dataset(session) -> EvaluationDataset | None:
    """Return training data suitable for rating-table export.

    Validation and test splits are deliberately excluded: rating tables describe
    the fitted portfolio, so callers must provide ``train_data`` or retain fit data.
    """
    explicit = getattr(session, "_evaluation_data", {})
    if "train" in explicit:
        return explicit["train"]
    return retained_fit_dataset(session)


def edited_statistics_dataset(session) -> EvaluationDataset | None:
    """Use the in-force fit's training rows, or a holdout when training is unavailable."""
    explicit = session._evaluation_data
    for dataset in (
        explicit.get("train"),
        _retained_fit_dataset(session.model),
        explicit.get("validation"),
        explicit.get("test"),
    ):
        if dataset is not None and dataset.n_obs:
            return dataset
    return None


def named_metrics_dataset(session, name: str | None) -> EvaluationDataset | None:
    """Resolve an optional split name for metric/report calls."""
    if name in (None, "", "default"):
        return default_metrics_dataset(session)
    for dataset in evaluation_datasets(session):
        if dataset.name == name:
            return dataset
    return None


def retained_fit_dataset(session) -> EvaluationDataset | None:
    """Expose the reference model's fit rows for split comparisons."""
    return _retained_fit_dataset(getattr(session, "reference_model", session.model))


def _retained_fit_dataset(model) -> EvaluationDataset | None:
    X = getattr(model, "_fit_X_ref", None)
    y = getattr(model, "_fit_y_ref", None)
    if X is None or y is None:
        return None
    return EvaluationDataset(
        name="train",
        label="Train",
        X=X,
        y=y,
        sample_weight=given_weights(model),
        offset=getattr(model, "_fit_offset", None),
        source="retained_fit_data",
    )


__all__ = [
    "EvaluationDataset",
    "coerce_dataset",
    "coerce_evaluation_data",
    "default_metrics_dataset",
    "edited_statistics_dataset",
    "evaluation_datasets",
    "named_metrics_dataset",
    "retained_fit_dataset",
    "training_export_dataset",
]
