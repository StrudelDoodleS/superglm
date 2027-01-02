"""What one fitted rule costs: two private refits of the model, with the rule and without it.

``rule_cost_job`` reads the session and returns the work, which fits and scores both and touches
nothing of the session. Both sides are rebuilt and refitted the same way, by the editor's own
Refit, so neither the solver's settings nor its start is read as the rule's effect.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.distributional.family import MedianPredictionFamily
from superglm.editor.errors import EditorClientError, EditorValueError
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.lss.availability import refit_reason
from superglm.editor.lss.binding import binding_current
from superglm.editor.lss.rules import declared_data
from superglm.editor.lss.view import is_lss, rows_describe_fit
from superglm.editor.metrics import compute_dataset_metrics
from superglm.editor.refit import fit_refit_model
from superglm.editor.rules import rules_feature_spec
from superglm.editor.terms import resolve_refit_method
from superglm.features.constraint import declared_rules
from superglm.features.rebuild import clone_with_replaced_features
from superglm.model import fit_method
from superglm.reml.observed_geometry import ObservedModeNotCertifiedError

# A row counts as moved once its predicted mean changes by more than this share of itself.
MOVED = 0.01

_WAITING = "Refit or undo the waiting changes before comparing a rule."
_EDITED = "Undo the hand edits, or refit without them, before comparing a rule."
_NO_RULE = "Pick a rule of the fitted term to compare."
_POSTFIT = "This rule repairs the curve after the fit, so the fit has no cost to compare."
_UNRULED = "This model's fit enforced no rules. Refit it with fit() or fit_reml() to compare one."
_NO_DATA = (
    "Comparing a rule refits the model, which needs its training data: open the editor with "
    "train_data, or from a model fitted with its data kept."
)
_OTHER_ROWS = (
    "The editor's training rows, responses, weights or offsets are not the ones this model was "
    "fitted on. Refit on them before comparing a rule."
)
_NOT_COMPARED = (
    "The model could not be fitted and scored both with and without this rule on these rows."
)
_NO_WEIGHT = "A split has no rows of positive weight to compare."
_NOT_FINITE = "A score or a prediction is not finite, so the rule cannot be compared."
_NOTE = (
    "Both refits use the editor's Refit and keep every other rule. A change is the model without "
    "the rule less the model with it. Rows count by their sample weight."
)
_UNCONVERGED = " At least one refit did not converge, and its last values are shown."


def rule_cost_job(session, name: str, index: int) -> Callable[[], dict[str, Any]]:
    """The comparison of rule ``index`` of the fitted term ``name``, as work to run off the lock.

    ``index`` is the rule's among those the term declares (``marks.declared.rules``). Refused
    where the model in force is not the fit alone, or the training rows are not the fit's.
    """
    model = session.model
    if session.pending:
        raise EditorValueError(_WAITING)
    spec = model._specs[session._require_term(name).name]
    rules = tuple(declared_rules(spec))
    if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(rules):
        raise EditorValueError(_NO_RULE)
    if rules[index].mode != "fit":
        raise EditorValueError(_POSTFIT)
    if session.edited_terms() or not all(binding_current(model, term) for term in session.terms):
        raise EditorValueError(_EDITED)
    train = _training_rows(session)
    declared = declared_data(model, session.terms[name], spec)
    without = {**declared, "rules": [r for i, r in enumerate(declared["rules"]) if i != index]}
    sides = [
        _unfitted(model, name, rules_feature_spec(model, session.terms[name], each, X=train.X)[0])
        for each in (declared, without)
    ]
    source = model.lss if is_lss(model) else model
    median = isinstance(source.family, MedianPredictionFamily)
    validation = session._evaluation_data.get("validation")
    if validation is not None and not validation.n_obs:
        validation = None
    splits = {"training": train, "validation": validation}

    def run() -> dict[str, Any]:
        try:
            for side in sides:
                fit_refit_model(
                    source,
                    side,
                    method="auto",
                    X=train.X,
                    y=train.y,
                    sample_weight=train.sample_weight,
                    offset=train.offset,
                )
            converged = [_converged(side) for side in sides]
            return {
                "available": True,
                "term": name,
                "index": int(index),
                "deviance_label": "−2 log likelihood" if is_lss(source) else "Deviance",
                "prediction_label": f"Predicted {'median' if median else 'mean'}",
                **{key: split and _split(sides, split) for key, split in splits.items()},
                "effective_df": _change(*map(_effective_df, sides)),
                "moved": MOVED,
                "converged": dict(zip(("with_rule", "without_rule"), converged, strict=True)),
                "note": _NOTE + ("" if all(converged) else _UNCONVERGED),
            }
        except EditorClientError:
            raise
        except (
            ValueError,
            ArithmeticError,
            NotImplementedError,
            ObservedModeNotCertifiedError,
        ) as exc:
            raise EditorValueError(_NOT_COMPARED) from exc

    return run


def _training_rows(session) -> EvaluationDataset:
    """The rows a Refit reads, refused unless they are the ones the model in force was fitted on."""
    model = session.model
    try:
        X, y, weights, offset = session._resolve_refit_data(None, None, None, None)
    except RuntimeError as exc:
        raise EditorValueError(_NO_DATA) from exc
    if X is None or y is None:
        raise EditorValueError(_NO_DATA)
    train = EvaluationDataset("train", "Train", X, y, weights, offset)
    if is_lss(model):
        reason = refit_reason(model, weights, offset, y)
        if reason is not None:
            raise EditorValueError(reason)
        same = rows_describe_fit(model.lss, train)
    else:
        if not fit_method.traits_of(model).enforces_caps:
            raise EditorValueError(_UNRULED)
        guard = model._fit_geometry_guard
        same = guard is not None and guard.matches_training(
            X,
            y,
            np.ones(train.n_obs) if weights is None else weights,
            np.zeros(train.n_obs) if offset is None else offset,
        )
    if not same:
        raise EditorValueError(_OTHER_ROWS)
    return train


def _unfitted(model: Any, name: str, spec: Any) -> Any:
    """A copy of ``model`` to refit with ``spec`` for term ``name``, as a Refit makes one."""
    if is_lss(model):
        return model.lss._clone_with_replaced_terms({name: spec})
    held = resolve_refit_method(model, "auto") == "fit"
    return clone_with_replaced_features(model, {name: spec}, smoothing_resolved=held)


def _converged(model: Any) -> bool:
    if is_lss(model):
        return bool(model.result_.converged)
    outer = getattr(model, "_reml_result", None)
    return bool(model.result.converged and (outer is None or outer.converged))


def _effective_df(model: Any) -> float:
    if is_lss(model):
        return float(model._require_fitted().inference.total_edf)
    return float(model.result.effective_df)


def _change(with_rule: float, without_rule: float) -> dict[str, float]:
    if not np.isfinite(without_rule - with_rule):
        raise EditorValueError(_NOT_FINITE)
    return {
        "with_rule": with_rule,
        "without_rule": without_rule,
        "delta": without_rule - with_rule,
    }


def _split(sides: list[Any], split: EvaluationDataset) -> dict[str, Any]:
    """Both models' scores on ``split``, and how far its predicted means move without the rule."""
    given = split.sample_weight
    weights = np.ones(split.n_obs) if given is None else np.asarray(given, dtype=np.float64)
    counted = np.flatnonzero(weights > 0)
    if not counted.size:
        raise EditorValueError(_NO_WEIGHT)
    weights = weights[counted]
    before, after = (_means(side, split, counted) for side in sides)
    moved = np.abs(after - before)
    size = np.abs(before)
    affected = weights[moved > MOVED * size]
    # From a mean of zero any move is without bound.
    share = np.divide(moved, size, out=np.where(moved > 0, np.inf, 0.0), where=size > 0)
    largest = float(np.max(share))
    return {
        "deviance": _change(*(_deviance(side, split, counted) for side in sides)),
        "movement": {
            "max_absolute": float(np.max(moved)),
            "max_relative": largest if np.isfinite(largest) else None,
            "affected_exposure": float(np.sum(affected)),
            "total_exposure": float(np.sum(weights)),
            "affected_fraction": float(np.sum(affected) / np.sum(weights)),
        },
    }


def _means(model: Any, split: EvaluationDataset, counted: NDArray[np.intp]) -> NDArray[np.float64]:
    """The predicted means of the rows ``counted``."""
    rows, offset = as_eager_frame(split.X).take_rows(counted), split.offset
    if is_lss(model):
        given = offset and {name: np.asarray(each)[counted] for name, each in offset.items()}
        means = model.predict(rows, offsets=given)
    else:
        means = model.predict(rows, offset=None if offset is None else np.asarray(offset)[counted])
    means = np.asarray(means, dtype=np.float64)
    if not np.all(np.isfinite(means)):
        raise EditorValueError(_NOT_FINITE)
    return means


def _deviance(model: Any, split: EvaluationDataset, counted: NDArray[np.intp]) -> float:
    """A SuperGLM's deviance on ``split``, or minus twice a SuperLSS's log likelihood."""
    if is_lss(model):
        scores = model.scores(
            split.X,
            split.y,
            which=("log",),
            sample_weight=split.sample_weight,
            offsets=split.offset,
        )
        return 2.0 * float(np.sum(np.asarray(scores["log"], dtype=np.float64)[counted]))
    metrics = compute_dataset_metrics(model, split)
    if "error" in metrics:
        raise EditorValueError(metrics["error"])
    return float(metrics["deviance"])
