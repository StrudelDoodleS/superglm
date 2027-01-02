"""Validation scores and Final fit rows for SuperLSS models.

A SuperLSS has no single mean predictor, so deviance and AIC do not describe
it. Its splits are scored by the log score and the CRPS (Gneiting and Raftery,
2007), both lower-is-better, and by actual over expected, which reads the mean
alone.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import partial
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.distributional.checks.scores import (
    _aligned_contributions,
    _retained_crps,
    _retained_log_score,
    _scoring_rows,
    has_closed_form_crps,
)
from superglm.distributional.family import (
    COMPLETE_OBSERVATION,
    DefaultPredictionFamily,
    DistributionFunctionFamily,
)
from superglm.distributional.response import require_scalar_response
from superglm.distributional.weights import (
    LikelihoodWeightError,
    UnsupportedLikelihoodContractError,
    resolve_likelihood_weights,
)
from superglm.editor.errors import no_quote_message
from superglm.editor.evaluation import NO_ROWS
from superglm.editor.lss.view import LSSModelView
from superglm.features.categorical import Categorical
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.random_effect import RandomEffect
from superglm.model.base import NoPredictedMeanError

LSS_METRIC_LABELS = {
    "log_score": "Log score",
    "crps": "CRPS",
    "actual_expected": "Actual / expected",
}
UNSEEN_LEVELS = (
    "{job}'s rows hold levels of {term!r} the fit never saw, {levels}; fit the model on rows "
    "that hold them, or leave those rows out."
)
# A refusal names at most this many labels.
_NAMED_LABELS = 5


def _fitted(model: Any):
    return model.lss if isinstance(model, LSSModelView) else model


def lss_split_reason(model: Any, dataset) -> str | None:
    """Why ``dataset`` cannot be scored by a SuperLSS (or the editor's view of one); None if it can.

    The split's weights are resolved under the fit's weight contract and bound
    to its family, as scoring does: a family with no law for those weights,
    such as non-unit prior weights on the log-normal, refuses them.
    """
    if not dataset.n_obs:
        return NO_ROWS
    lss = _fitted(model)
    y = np.asarray(dataset.y, dtype=np.float64).ravel()
    try:
        resolved = resolve_likelihood_weights(
            dataset.sample_weight,
            n_observations=y.size,
            contract=lss._require_fitted().fit_state.weight_contract,
        )
    except LikelihoodWeightError as exc:
        return (
            f"The {dataset.label} split cannot be scored with its weights: {exc}. Pass weights "
            "of the kind the model was fitted with, or the split without weights."
        )
    try:
        lss.family.bind_likelihood(y[resolved.input_positions], resolved, COMPLETE_OBSERVATION)
    except UnsupportedLikelihoodContractError:
        return (
            f"The {dataset.label} split cannot be scored with its weights: the model's family "
            "has no likelihood for weights like these. Pass the split without weights to score it."
        )
    except ValueError:
        # The family's own response check: a value outside its support.
        return (
            f"The {dataset.label} split cannot be scored: its responses include values the "
            "model's family does not take. Remove those rows from the split to score it."
        )
    return None


def lss_rows_reason(model: Any, dataset, fitted: Any = None) -> str | None:
    """Why a SuperLSS (or the editor's view of one) cannot read ``dataset``'s rows as fitted; None
    if it can.

    Beside ``lss_split_reason``'s weights and responses, a term reading its column as labels may
    refuse a value when it predicts: a missing one, or a level the fit never saw that its
    ``unseen=`` does not take. Each such term of ``fitted`` (the model's own fit by default) is
    asked by its own prediction rule, so a label a fit's ``unseen=`` takes is read. The first
    refusing column, by name, gives the sentence; a refit that covers the split's levels, as
    Final fit does, reads ``lss_split_reason`` alone.
    """
    reason = lss_split_reason(model, dataset)
    if reason is not None:
        return reason
    fitted = _fitted(model)._require_fitted() if fitted is None else fitted
    return labels_reason(fitted.compiled_predictors, fitted.fit_state.weight_contract, dataset)


def labels_reason(predictors: Iterable[Any], contract: Any, dataset) -> str | None:
    """Why a term of ``predictors`` that reads its column as labels refuses ``dataset``'s rows;
    None if none does. Only the rows scoring keeps under the weight ``contract`` are asked, each
    column by its term's own prediction rule, and the first refusing column, by name, gives the
    sentence (``lss_rows_reason``). ``predictors`` are compiled predictors, each with
    ``compiled.specs`` and ``compiled.interaction_specs``."""
    from superglm.editor.cv import MISSING_LEVELS  # cv imports this module

    frame = as_eager_frame(dataset.X)
    # Scoring omits a zero-weight row before it predicts (``_scoring_rows``): only the rows it
    # keeps are asked.
    scored = resolve_likelihood_weights(
        dataset.sample_weight, n_observations=len(frame), contract=contract
    ).input_positions
    job = f"The {dataset.label} split"
    readers = sorted(
        ((column, read) for column, read in _label_readers(predictors) if column in frame.columns),
        key=lambda pair: str(pair[0]),
    )
    for column, read in readers:
        refused = _refused_labels(read, np.asarray(frame.column_array(column)).ravel()[scored])
        if refused is None:
            continue
        if any(pd.api.types.is_scalar(label) and pd.isna(label) for label in refused):
            return MISSING_LEVELS.format(job=job, term=column)
        named = sorted({str(label) for label in refused})[:_NAMED_LABELS]
        levels = f"{named} and others" if len(refused) > _NAMED_LABELS else str(named)
        return UNSEEN_LEVELS.format(job=job, term=column, levels=levels)
    return None


def _label_readers(predictors: Iterable[Any]) -> Iterator[tuple[Any, Callable[[NDArray], object]]]:
    """Each column ``predictors`` read as labels, with the prediction rule that refuses a label
    (a ``ValueError``): a level term's, and a factor smooth's for its groups."""
    for predictor in predictors:
        for name, spec in predictor.compiled.specs.items():
            if isinstance(spec, Categorical):
                yield name, spec._scored_codes
            elif isinstance(spec, OrderedCategorical):
                yield name, spec._resolved_labels
            elif isinstance(spec, RandomEffect):
                yield name, spec._prediction_codes
        for spec in predictor.compiled.interaction_specs.values():
            if isinstance(spec, FactorSmooth):
                yield spec.group, partial(_read_groups, spec)


def _read_groups(spec: FactorSmooth, values: NDArray) -> object:
    """``spec``'s rule for the groups ``values``, read beside a numeric value every group takes."""
    return spec.validate_prediction_values(np.zeros(len(values)), values)


def _reads(read: Callable[[NDArray], object], values: NDArray) -> bool:
    try:
        read(values)
    except ValueError:
        return False
    return True


def _refused_labels(read: Callable[[NDArray], object], values: NDArray) -> list | None:
    """None where ``read`` takes ``values``; else up to one more than ``_NAMED_LABELS`` of the
    distinct labels it refuses. The rule reads each label alone, so it is asked of each distinct
    label once."""
    try:
        distinct = pd.unique(values)
    except TypeError:  # an unhashable label: read every value
        distinct = values
    if _reads(read, distinct):
        return None
    return _refused_among(read, np.asarray(distinct, dtype=object), _NAMED_LABELS + 1)


def _refused_among(read: Callable[[NDArray], object], values: NDArray, limit: int) -> list:
    """Up to ``limit`` of ``values`` that ``read`` refuses, found by halving: the rule reads each
    label alone, so a part it takes holds none."""
    if limit <= 0 or len(values) == 0 or _reads(read, values):
        return []
    if len(values) == 1:
        return [values[0]]
    half = len(values) // 2
    head = _refused_among(read, values[:half], limit)
    return [*head, *_refused_among(read, values[half:], limit - len(head))]


class RowScores(NamedTuple):
    """A split's per-row scores as ``compare`` pairs them, on the rows scoring retains: the log
    score per replicated row and the CRPS (``None`` for a family without one), with what two
    such scores must share to be paired: the rows, their aggregation mass, the weight
    semantics and the family."""

    positions: NDArray[np.intp]
    aggregation_mass: NDArray[np.float64]
    semantics: str
    family: str
    log_score: NDArray[np.float64]
    crps: NDArray[np.float64] | None


def lss_dataset_metrics(model: Any, dataset) -> dict[str, Any]:
    """Score ``dataset`` with a SuperLSS (or the editor's view of one).

    ``log_score`` is the negative log-likelihood and ``crps`` the CRPS, each the
    sum of ``model.scores`` contributions over the library's aggregation mass:
    the total weight under frequency weights, the number of scored rows under
    prior weights, whose rows already score their own weighted law.
    ``actual_expected`` is ``sum(w * y) / sum(w * mean)``. Every metric reads
    the rows scoring retains, so a zero-weight row is never predicted. A family
    whose CRPS has no closed form and either no distribution function or an
    integral that cannot be resolved has no CRPS, which is then NaN. A split
    ``lss_rows_reason`` refuses has no scores: the result is ``{"error": reason}``.

    Where a weighted row has no value of a parameter (its predictor outside the
    link's declared domain), the split has no scores: the result is
    ``{"error": reason}``, as a SuperGLM's split with rows that have no prediction.
    """
    return lss_dataset_scores(model, dataset)[0]


def lss_dataset_scores(model: Any, dataset) -> tuple[dict[str, Any], RowScores | None]:
    """``lss_dataset_metrics`` with the per-row scores it sums, for the paired SE to read
    rather than score the rows again; ``None`` beside a split with no scores."""
    lss = _fitted(model)
    reason = lss_rows_reason(lss, dataset)
    if reason is not None:
        return {"error": reason}, None
    weights = dataset.sample_weight
    y = np.asarray(dataset.y, dtype=np.float64).ravel()
    w = np.ones(y.size) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    kwargs = {"sample_weight": weights, "offsets": dataset.offset}
    rows = _scoring_rows(lss._require_fitted(), dataset.X, y, **kwargs)
    try:
        return _scored_split(lss, dataset, y, w, kwargs, rows)
    except NoPredictedMeanError as refused:
        # The scores read the split's rows of positive weight: named among the split's own.
        framed = refused._restated(rows.positions[refused.positions], dataset.n_obs)
        return {"error": no_quote_message(framed)}, None


def _scored_split(lss, dataset, y, w, kwargs, rows) -> tuple[dict[str, float], RowScores]:
    """``lss_dataset_scores`` for a split whose scored rows each have every parameter.

    The scores are ``lss.scores``' columns, formed from the rows already resolved: the log
    score first, so a bad row raises from it, then the CRPS, dropped alone if it fails."""
    mass = float(rows.aggregation_mass.sum())
    fitted = lss._require_fitted()
    family = fitted.family
    retained_log = _retained_log_score(fitted, rows)
    log = np.full(rows.n_observations, np.nan, dtype=np.float64)
    log[rows.positions] = retained_log
    retained_crps = None
    # A family with neither a closed form nor a distribution function has no CRPS to try.
    if has_closed_form_crps(family) or isinstance(family, DistributionFunctionFamily):
        try:
            require_scalar_response(family, "CRPS")
            retained_crps = _retained_crps(fitted, rows, method="auto", n_nodes=64)
        except (NotImplementedError, ValueError):
            retained_crps = None
    crps_score = (
        float("nan")
        if retained_crps is None
        else float(np.nansum(_aligned_contributions(rows, retained_crps)) / mass)
    )
    actual_expected = float("nan")
    if isinstance(family, DefaultPredictionFamily):
        theta = fitted._predict_parameters_resolved(rows.frame, rows.offsets)
        mean = np.asarray(family.default_prediction(theta), dtype=np.float64)
        kept = w[rows.positions]
        actual_expected = float(np.sum(kept * rows.response) / np.sum(kept * mean))
    metrics = {
        "log_score": float(np.nansum(log) / mass),
        "crps": crps_score,
        "actual_expected": actual_expected,
    }
    row_scores = RowScores(
        rows.positions,
        rows.aggregation_mass,
        fitted.fit_state.weight_contract.semantics,
        repr((type(lss.family).__qualname__, lss.family.to_config())),
        retained_log / rows.aggregation_mass,
        retained_crps,
    )
    return metrics, row_scores


def lss_metric_signature(model: Any) -> tuple[Any, ...]:
    """The fitted state that can change a SuperLSS's scores: its family and coefficients."""
    lss = _fitted(model)
    coefficients = np.asarray(lss._require_fitted().coefficients, dtype=np.float64)
    return (type(lss.family).__qualname__, repr(lss.family.to_config()), coefficients.tobytes())


def offset_departs(column: Any, neutral: float) -> bool:
    """Whether a split's offsets (an array, or arrays by parameter) hold anything but ``neutral``."""
    arrays = column.values() if isinstance(column, Mapping) else (column,)
    return any(bool(np.any(np.asarray(a, dtype=np.float64) != neutral)) for a in arrays)


def stack_offsets(datasets: Sequence[Any]) -> dict[str, NDArray] | None:
    """The splits' per-parameter offsets stacked in order, zero where a split lacks one."""
    columns = [dataset.offset for dataset in datasets]
    parameters = dict.fromkeys(key for column in columns if column for key in column)
    if not parameters:
        return None
    stacked = {}
    for key in parameters:
        parts = [
            np.asarray(column[key]) if column and key in column else np.zeros(dataset.n_obs)
            for dataset, column in zip(datasets, columns, strict=True)
        ]
        # Keep ordinary numeric splits fast. Any other raw type must survive
        # concatenation: bool beside float must not become accepted 0/1.
        if any(part.dtype.kind not in "iuf" for part in parts):
            # A NumPy object cast can turn datetime64[ns] into Python ints.
            # Iteration owns the actual scalar objects without that cast.
            parts = [np.fromiter(part, dtype=object, count=len(part)) for part in parts]
        stacked[key] = np.concatenate(parts)
    return stacked
