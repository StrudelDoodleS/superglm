"""Persistence helpers for editor sessions and edited model copies."""

from __future__ import annotations

import copy
import io
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from superglm._frame import as_eager_frame
from superglm.distributional.api import SuperLSS
from superglm.editor.errors import EditorValueError
from superglm.editor.evaluation import EvaluationDataset, default_metrics_dataset
from superglm.editor.io import (
    jsonable,
    record_from_payload,
    record_to_payload,
    term_to_payload,
    validate_loaded_term,
)
from superglm.editor.lss.availability import require_available
from superglm.editor.lss.view import LSSModelView, is_lss
from superglm.editor.splice.view import SpliceModelView, is_splice
from superglm.model import SuperGLM


@dataclass(frozen=True)
class ModelArtifactValidation:
    """Successful checks performed on serialized model bytes."""

    artifact_round_trip: bool
    prediction_rows: int
    scope: str


def joblib_load_bytes(data: bytes):
    """Load joblib bytes through the monkeypatchable artifact boundary."""
    import joblib

    return joblib.load(io.BytesIO(data))


def _spread_row_indices(n_rows: int, max_rows: int) -> np.ndarray:
    """Choose deterministic rows spread across the complete dataset."""
    if max_rows < 1:
        raise ValueError("max_rows must be at least 1")
    if n_rows <= 0:
        return np.empty(0, dtype=np.intp)
    n_selected = min(int(n_rows), int(max_rows))
    if n_selected == n_rows:
        return np.arange(n_rows, dtype=np.intp)
    return np.linspace(0, n_rows - 1, num=n_selected, dtype=np.intp)


def _slice_rows(values: Any, indices: np.ndarray):
    """Take only selected rows from pandas or array-like inputs."""
    try:
        frame = as_eager_frame(values)
    except ValueError:
        pass
    else:
        return frame.take_rows(indices)
    return np.asarray(values)[indices]


def _complete_rows(values: Any, offsets: dict[str, np.ndarray] | None) -> np.ndarray:
    """The indices of the rows of ``values`` with no missing value and finite offsets."""
    import pandas as pd

    frame = as_eager_frame(values)
    complete = np.ones(len(frame), dtype=bool)
    for column in frame.columns:
        complete &= np.asarray(pd.notna(frame.column_array(column)), dtype=bool)
    for values_ in (offsets or {}).values():
        complete &= np.isfinite(np.asarray(values_, dtype=np.float64))
    return np.flatnonzero(complete)


def _validate_artifact_contract(model, loaded_model) -> None:
    """Validate cheap fitted-model invariants after a joblib round trip."""
    if isinstance(model, SuperLSS):
        from superglm.editor.lss.persistence import validate_lss_artifact

        validate_lss_artifact(model, loaded_model)
        return
    if is_splice(model):
        # A splice answers only while its pieces come from its one fit, which its own reading
        # checks; its answers are compared row by row below.
        if type(loaded_model) is not type(model):
            raise ValueError("artifact validation failed: loaded object has the wrong model type")
        try:
            loaded_model._current()
        except (RuntimeError, ValueError) as exc:
            raise ValueError("artifact validation failed: loaded splice does not answer") from exc
        return
    try:
        if not isinstance(loaded_model, SuperGLM) or type(loaded_model) is not type(model):
            raise ValueError("loaded object has the wrong model type")

        original_result = model.result
        loaded_result = loaded_model.result
        if loaded_result is None:
            raise ValueError("loaded model has no fitted result")
        if not callable(getattr(loaded_model, "predict", None)):
            raise ValueError("loaded model has no callable predict")
        if not np.isfinite(loaded_result.intercept):
            raise ValueError("loaded model intercept is non-finite")

        original_beta = np.asarray(original_result.beta)
        loaded_beta = np.asarray(loaded_result.beta)
        if loaded_beta.shape != original_beta.shape:
            raise ValueError("loaded model beta shape differs")
        if not np.all(np.isfinite(loaded_beta)):
            raise ValueError("loaded model beta is non-finite")

        if list(loaded_model._feature_order) != list(model._feature_order):
            raise ValueError("loaded model feature order differs")
        original_specs = model._specs
        loaded_specs = loaded_model._specs
        if list(loaded_specs) != list(original_specs):
            raise ValueError("loaded model feature spec keys/order differ")
        if any(type(loaded_specs[name]) is not type(spec) for name, spec in original_specs.items()):
            raise ValueError("loaded model feature spec type differs")
    except ValueError as exc:
        raise ValueError(f"artifact validation failed: {exc}") from exc
    except Exception as exc:
        raise ValueError("artifact validation failed: invalid fitted model contract") from exc


def serialize_validated_model(
    model,
    *,
    dataset: EvaluationDataset | None = None,
    max_rows: int = 512,
) -> tuple[bytes, ModelArtifactValidation]:
    """Serialize and reload a fitted model, optionally comparing bounded predictions."""
    import joblib

    if max_rows < 1:
        raise ValueError("max_rows must be at least 1")

    buffer = io.BytesIO()
    try:
        joblib.dump(model, buffer)
        data = bytes(buffer.getvalue())
        loaded_model = joblib_load_bytes(data)
    except Exception as exc:
        raise ValueError("artifact validation failed: joblib round trip failed") from exc

    _validate_artifact_contract(model, loaded_model)

    if dataset is None or dataset.n_obs == 0:
        return data, ModelArtifactValidation(
            artifact_round_trip=True,
            prediction_rows=0,
            scope="artifact",
        )

    if not isinstance(model, SuperLSS) and not is_splice(model) and dataset.offset is not None:
        from superglm.model.input_validation import check_offset_index

        check_offset_index(dataset.offset, as_eager_frame(dataset.X))
    indices = _spread_row_indices(dataset.n_obs, max_rows)
    try:
        # The rows with no quote are read from the raw predictor, apart from the NaNs checked
        # here: they must be NaN after the round trip as before it, and every other row a
        # finite price.
        if isinstance(model, SuperLSS):
            from superglm.editor.lss.persistence import lss_no_value_rows, lss_prediction_rows

            original_predictions = lss_prediction_rows(model, dataset, max_rows)
            loaded_predictions = lss_prediction_rows(loaded_model, dataset, max_rows)
            no_quote = lss_no_value_rows(model, dataset, max_rows)
        elif is_splice(model):
            from superglm.editor.lss.persistence import _spread_rows

            # The rows of positive count with their offsets, as a splice scores them, less any
            # with a missing value: a piece fitted on some rows only (the tail on those above
            # the threshold) may read a column missing elsewhere, and prediction refuses it.
            X_rows, offsets = _spread_rows(dataset, max_rows)
            complete = _complete_rows(X_rows, offsets)
            X_rows = _slice_rows(X_rows, complete)
            offsets = None if offsets is None else {k: v[complete] for k, v in offsets.items()}
            original_predictions = np.asarray(model.predict(X_rows, offsets=offsets))
            loaded_predictions = np.asarray(loaded_model.predict(X_rows, offsets=offsets))
            # The rows a splice cannot answer read NaN, before the round trip as after it.
            no_quote = np.isnan(original_predictions)
        else:
            from superglm.model.base import _no_mean_rows, predict_eta_raw_exact, predict_priced

            X_rows = _slice_rows(dataset.X, indices)
            offset_rows = None if dataset.offset is None else _slice_rows(dataset.offset, indices)
            original_predictions = np.asarray(
                predict_priced(model, X_rows, offset_rows), dtype=np.float64
            )
            loaded_predictions = np.asarray(
                predict_priced(loaded_model, X_rows, offset_rows), dtype=np.float64
            )
            no_quote = _no_mean_rows(
                model, predict_eta_raw_exact(model, X_rows, offset_rows, warn=False)
            )
        valid_predictions = (
            original_predictions.shape == loaded_predictions.shape == no_quote.shape
            and np.array_equal(np.isnan(original_predictions), no_quote)
            and np.array_equal(np.isnan(loaded_predictions), no_quote)
            and np.all(np.isfinite(original_predictions[~no_quote]))
            and np.all(np.isfinite(loaded_predictions[~no_quote]))
            and np.allclose(
                original_predictions[~no_quote],
                loaded_predictions[~no_quote],
                rtol=1e-12,
                atol=1e-12,
            )
        )
    except Exception as exc:
        raise ValueError("prediction validation failed: model scoring failed") from exc
    if not valid_predictions:
        raise ValueError("prediction validation failed: round-trip predictions differ")

    return data, ModelArtifactValidation(
        artifact_round_trip=True,
        prediction_rows=len(indices),
        scope="artifact+predictions",
    )


def save_model(session, path: str | Path, *, model_override=None) -> Path:
    """Write the edited model copy as a joblib artifact."""
    target = Path(path)
    if not target.suffix:
        target = target.with_suffix(".joblib")
    revision = session.model_revision
    dataset = default_metrics_dataset(session)
    history = session.editor_history_records()
    model = with_editor_history(
        edited_model_for_export(session, model_override=model_override),
        history,
    )
    data, _ = serialize_validated_model(
        model,
        dataset=dataset,
    )
    if revision != session.model_revision:
        from superglm.editor.errors import EditorSupersededError

        raise EditorSupersededError("Export request was superseded by a newer model revision.")
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_bytes(data)
    return target


def edited_model_for_export(session, *, model_override=None):
    """Return the shared training-first model for the current edit."""
    if model_override is not None:
        return model_override
    request = session.capture_materialization_request()
    if request is None:
        return session.model
    model = session._materialize_current_statistics(request)
    if not session.materialization_request_is_current(request):
        from superglm.editor.errors import EditorSupersededError

        raise EditorSupersededError("Export request was superseded by a newer model revision.")
    return model


def with_editor_history(model, records: list[dict[str, Any]]):
    """A shallow copy of ``model`` carrying the editor's timeline as ``_editor_history``.

    The copy shares every fitted attribute and owns only the new one, so the
    in-force or cached model the editor holds is never changed. The editor's view of a
    SuperLSS or a splice exports the model it views.
    """
    if isinstance(model, LSSModelView):
        model = model.lss
    elif isinstance(model, SpliceModelView):
        model = model.splice
    exported = copy.copy(model)
    exported._editor_history = [dict(record) for record in records]
    return exported


def export_structure(session, path: str | Path | None = None) -> str:
    """The in-force model's structure file as JSON text, written to ``path`` too when given.

    The in-force model is the last Refit, so changes still waiting are not in
    it, and the file holds no coefficients and no hand edits. The training
    rows, when the session has them, give a grouped term's levels their native
    types (``Structure.from_model``).
    """
    from superglm.editor.evaluation import training_export_dataset
    from superglm.structure import Structure, StructureError

    dataset = training_export_dataset(session)
    try:
        structure = Structure.from_model(session.model, X=None if dataset is None else dataset.X)
    except StructureError as exc:
        # Each refusal is one fixed sentence naming the feature, written to be shown.
        raise EditorValueError(str(exc)) from exc
    return structure.to_json(path)


_WAITING = "{count} changes waiting for Refit are not in this text. Refit first to include them."
_ONE_WAITING = "1 change waiting for Refit is not in this text. Refit first to include it."
_SPLICE_TEXT = "# A splice is not written as Python yet. Save the model to keep it.\n"


def export_python(session, path: str | Path | None = None) -> str:
    """The in-force model as Python, as ``to_python`` writes it, written to ``path`` too when given.

    It fits on the rows, weights and offset a Refit reads. Its head names the hand edits and
    the changes waiting for Refit, which it leaves out; a splice is not written yet.
    """
    model = session.model
    if is_splice(model):
        text = _SPLICE_TEXT
    else:
        from superglm.model_code import python_text

        waiting = len(session.pending)
        head = [_ONE_WAITING if waiting == 1 else _WAITING.format(count=waiting)] if waiting else []
        # A Refit reads the session's rows where it has them, else the model's own fit's.
        train = session._evaluation_data.get("train")
        reads = train and (train.sample_weight is not None, train.offset is not None)
        lss = isinstance(model, LSSModelView)
        source = model.lss if lss else model
        text = python_text(source, reads=reads, edited=session.edited_terms(), head=head)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


REPORT_NEEDS_ROWS = (
    "There are no rows to check. Open the editor with rows in validation_data=(X, y), or "
    "train_data=(X, y) without an empty validation table."
)


def report_off(session) -> str | None:
    """Return why Export does not offer the model report on the session's rows, or ``None``."""
    rows = default_metrics_dataset(session)
    return None if rows is not None and rows.n_obs else REPORT_NEEDS_ROWS


def report_html(session, model, clusters: str | bool | None) -> str:
    """Render the HTML page ``model.report()`` saves for the session's default rows.

    Compares against the model as opened once ``model`` differs from it.
    ``clusters`` is passed straight to ``report()``: a column name, ``False`` or ``None``.
    """
    from superglm.plotting.report import page

    rows, opened = default_metrics_dataset(session), session.reference_model
    if (reason := report_off(session)) or rows is None:
        raise EditorValueError(str(reason))
    given = {"offsets" if is_lss(model) else "offset": rows.offset, "clusters": clusters}
    given |= {"sample_weight": rows.sample_weight, "held_out": rows.name != "train"}
    given["against"] = None if model is opened else getattr(opened, "lss", opened)
    try:
        report = getattr(model, "lss", model).report(rows.X, rows.y, **given)
    except (ValueError, NotImplementedError) as error:  # Surface report()'s own error message.
        raise EditorValueError(str(error)) from error
    return page(report, "Model report")


_LEFT_OUT = (
    "The edit file holds curve edits only, so these changes were not restored: {changes}. "
    "Pass the model they produced to load, or make them again."
)


def save_session(session, path: str | Path) -> None:
    """Write an auditable JSON edit artifact.

    It holds the curve edits. A New levels choice and a structural step
    change the model, which the artifact does not hold (the model passed to
    load does), so they are left out; the artifact names them under
    ``left_out``, and load warns that they were not restored.
    """
    from superglm.editor.unseen import UnseenChoice

    require_available(session.model, "save_session")
    payload = {
        "format": "superglm.editor.v1",
        "n_points": session.n_points,
        "centering": session.centering,
        "terms": [term_to_payload(term) for term in session.terms.values()],
        "level_orders": {name: list(labels) for name, labels in session._level_orders.items()},
        "selection": {
            name: session._selection[name].astype(int).tolist() for name in session.terms
        },
        "history": [
            record_to_payload(record)
            for record in session.history
            if not isinstance(record, UnseenChoice)
        ],
        "left_out": _left_out(session),
    }
    Path(path).write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")


def _left_out(session) -> list[str]:
    """The model changes an edit artifact does not hold, by label, oldest first.

    The structural steps the in-force model was refitted through, each with
    the New levels choices made before it; then those made since, and the
    changes still waiting. Hand edits carried over a Refit are not named:
    they are curve edits, saved with the terms. A step's earlier choices sit
    in the state it kept: a step starts the live history afresh. A revert
    to the original model puts the opened model back in force, so it and
    everything before it are not named: load against that model restores them.
    """
    from superglm.editor.unseen import UnseenChoice

    def choices(history) -> list[str]:
        return [
            f"{record.label} in {record.term}"
            for record in history
            if isinstance(record, UnseenChoice)
        ]

    steps = session.structure_history
    reverts = [i for i, step in enumerate(steps) if step.operation == "revert_to_original"]
    changes: list[str] = []
    for step in steps[reverts[-1] + 1 :] if reverts else steps:
        changes += choices(step.state.history)
        if step.operation == "carry_edits":
            # The carried curves are curve edits, which the artifact holds.
            continue
        changes += [change.label for change in step.changes] or [step.label]
    changes += choices(session.history)
    changes += [f"{step.label} (waiting)" for step in session.pending]
    return changes


def load_session(session_cls, path: str | Path, *, model):
    """Load an edit artifact against a fitted model."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != "superglm.editor.v1":
        raise ValueError(f"Unsupported editor artifact format: {payload.get('format')!r}")

    term_payloads = payload["terms"]
    session = session_cls.from_model(
        model,
        terms=[term["name"] for term in term_payloads],
        # Restore each curve's saved grid size because the rows that chose it may not be present.
        n_points={
            term["name"]: term["metadata"].get("n_points", payload.get("n_points", 200))
            for term in term_payloads
        },
        centering=str(payload.get("centering", "native")),
    )
    session.n_points = int(payload.get("n_points", 200))
    session._level_orders = {
        str(name): [str(label) for label in labels]
        for name, labels in payload.get("level_orders", {}).items()
    }
    session._reapply_level_orders()
    levels: dict[str, float] = {}
    for term_payload in term_payloads:
        term = session.terms[term_payload["name"]]
        level = levels[term.name] = validate_loaded_term(term, term_payload)
        edited = np.asarray(term_payload["edited_log_effect"], dtype=np.float64)
        term.edited_log_effect = edited + level
        if term_payload.get("weights") is not None:
            term.weights = np.asarray(term_payload["weights"], dtype=np.float64)
        for band in ("ci_lower_log_effect", "ci_upper_log_effect"):
            # A baseline-shifted curve keeps the freshly computed model band rather than the saved one.
            if level == 0.0 and term_payload.get(band) is not None:
                setattr(term, band, np.asarray(term_payload[band], dtype=np.float64))

    selection = payload.get("selection", {})
    for name, indices in selection.items():
        if name in session.terms:
            session.select_indices(name, indices)

    session._timeline.load_history(
        [
            record_from_payload(record, levels.get(record["term"], 0.0))
            for record in payload.get("history", [])
        ]
    )
    left_out = [str(change) for change in payload.get("left_out", [])]
    if left_out:
        warnings.warn(_LEFT_OUT.format(changes="; ".join(left_out)), UserWarning, stacklevel=3)
    return session
