"""Structural changes that wait for one Refit, and the time order of the editor history.

Each function takes the :class:`~superglm.editor.session.EditorSession` first;
the session keeps one-line methods that delegate here. A
waiting change is built on its term's draft, the last waiting change's spec,
so changes to one term compose, and nothing is fitted while it waits. Undo
and Redo take edits, waiting changes and applied steps back in time order.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from superglm.editor._types import (
    EditableTerm,
    EditRecord,
    PendingStep,
    SessionState,
    StructuralStep,
)
from superglm.editor.basis import basis_feature_spec
from superglm.editor.carry import carried_curve
from superglm.editor.collapse import (
    collapsed_feature_spec,
    reference_feature_spec,
    ungroup_label,
    ungrouped_feature_spec,
)
from superglm.editor.errors import (
    EditorClientError,
    EditorKeyError,
    EditorTypeError,
    EditorValueError,
)
from superglm.editor.knots import (
    LEVEL_OPERATIONS,
    knots_feature_spec,
    pending_knots,
    probe_build,
    stated_knots_refusal,
)
from superglm.editor.lss.availability import require_available
from superglm.editor.lss.refit import lss_probe_build
from superglm.editor.lss.view import column_of, is_lss, predictor_of
from superglm.editor.rules import rules_feature_spec
from superglm.editor.shapes import shaped_feature_spec
from superglm.editor.specials import special_feature_spec
from superglm.editor.unseen import require_group_kept
from superglm.features._spline_ranges import (
    ConstantRangesError,
    NarrowGapError,
    RangeError,
    UndeterminedRangeError,
    UndeterminedStretchError,
)
from superglm.features.ordered_categorical import GroupNamedAsSpecialError
from superglm.model_code import term_block
from superglm.offset_input import OFFSET, offset_frame

if TYPE_CHECKING:
    from superglm.editor.session import EditorSession

_SHAPE_REFUSED = (
    "That range cannot be shaped. Choose a range with more distinct values, or a lower degree."
)
_CONSTANT_REFUSED = (
    "A Flat range over the whole axis would set this term to 1 at every value: the intercept "
    "already carries any constant, so the term would have no effect left. To take the term "
    "out of the model, remove it in code; here, leave part of the axis free or choose a Line."
)
_STRETCH_REFUSED = (
    "That range leaves too few values beside it to fit the rest of the curve. "
    "Widen it to the end of the axis or to the next shaped range."
)

_NARROW_REFUSED = (
    "That range's edge falls too close to the end of the axis, another range or a knot "
    "to fit stably. Move the edge, or let it meet the next range."
)
_COLLAPSE_IN_RANGE_REFUSED = (
    "Collapsing those bands leaves a shaped range too few bands for its shape. "
    "Collapse bands outside it, or undo the range first."
)
_COLLAPSE_STRETCH_REFUSED = (
    "Collapsing those bands leaves too few bands beside a shaped range to fit the rest "
    "of the curve. Collapse fewer bands, or undo the range first."
)
# Most specific first: every range refusal is a RangeError.
_SHAPE_SENTENCES = (
    (UndeterminedStretchError, _STRETCH_REFUSED),
    (ConstantRangesError, _CONSTANT_REFUSED),
    (NarrowGapError, _NARROW_REFUSED),
    (RangeError, _SHAPE_REFUSED),
)
_COLLAPSE_NAMED_AS_SPECIAL = (
    "That group name is how a free level of this term is spelled, so the free level "
    "would claim the group's rows. Give the group another name."
)
_COLLAPSE_SENTENCES = (
    (UndeterminedRangeError, _COLLAPSE_IN_RANGE_REFUSED),
    (UndeterminedStretchError, _COLLAPSE_STRETCH_REFUSED),
    (GroupNamedAsSpecialError, _COLLAPSE_NAMED_AS_SPECIAL),
)
_SPECIAL_SENTENCES = (
    (
        UndeterminedRangeError,
        "Taking those levels off the curve leaves a shaped range too few bands for its shape. "
        "Choose levels outside it, or undo the range first.",
    ),
    (
        UndeterminedStretchError,
        "Taking those levels off the curve leaves too few bands beside a shaped range to fit the "
        "rest of the curve. Choose fewer levels, or undo the range first.",
    ),
)
_STAGED_SENTENCES = {
    "collapse": _COLLAPSE_SENTENCES,
    "shape": _SHAPE_SENTENCES,
    "special": _SPECIAL_SENTENCES,
    "on_curve": _SPECIAL_SENTENCES,
    # The library's own.
    "rules": ((ValueError, str), (NotImplementedError, str)),
}
# A waiting change's operation, and the operation its step carries when a
# legacy call refits it at once (``replace_with_*``).
_REFIT_AT_ONCE = {
    "collapse": "collapse_levels",
    "ungroup": "ungroup_levels",
    "set_reference": "set_reference",
    "shape": "shape_range",
    "special": "special_levels",
    "on_curve": "on_curve_levels",
    "knots": "set_knots",
    "basis": "set_basis",
    "rules": "set_rules",
}
# The operations a SuperLSS refuses, by the tool whose sentence says why.
_LSS_TOOL = {"special": "special", "on_curve": "special"}
_CANNOT_FIT = (
    "{change} cannot be fitted on the data the refit reads. Undo the change it builds on, "
    "or choose another."
)
_CANNOT_FIT_SHAPE = (
    "{change} cannot be fitted on the data the refit reads. Choose another range or shape, "
    "or undo the change it builds on."
)
_REFIT_NAMED = "The refit was refused: {sentence} Undo that change and try again."
_UNKNOWN_ENTRY = "Unknown history entry."
_NOTE_LIMIT = 2000
_REFIT_REFUSED = "The refit was refused. Undo the last waiting change and try again."
_NOTHING_WAITING = "No changes are waiting for a refit."
_MOVED_ON = (
    "The model or its waiting changes moved on while the refit ran, so it was not kept. "
    "Refit again if any still wait."
)


def _refit_label(count: int) -> str:
    return f"Refit · {count} change{'' if count == 1 else 's'}"


def _range_refusal(exc: BaseException, sentences) -> str | None:
    """The sentence for the first refusal ``sentences`` names on ``exc``'s cause chain, or None.

    The fit re-raises a term's build refusal to name the term, so the
    library's own error can sit one or more causes down. Anything else, a
    solver failure say, is not one of these refusals and keeps its own error.
    """
    return next(filter(None, (_sentence_for(cause, sentences) for cause in _causes(exc))), None)


def _sentence_for(exc: BaseException, sentences) -> str | None:
    said = next((said for kind, said in sentences if isinstance(exc, kind)), None)
    return said(exc) if callable(said) else said


def _causes(exc: BaseException | None):
    while exc is not None:
        yield exc
        exc = exc.__cause__


def draft_spec(session: EditorSession, term: str):
    """``term``'s spec as waiting changes leave it: the last one's draft, else the fitted spec."""
    session._require_term(term)
    waiting = _waiting_draft(session, term)
    return session.model._specs[term] if waiting is None else waiting


def _term_rows(session: EditorSession, term: str, X, offset):
    """``X`` as ``term`` reads it: a smooth of the model's own offset reads ``offset`` (``offset_frame``)."""
    if not is_lss(session.model) and offset is not None and X is not None:
        from superglm._frame import as_eager_frame
        from superglm.model.input_validation import check_offset_index

        check_offset_index(offset, as_eager_frame(X))
    if is_lss(session.model) or term != OFFSET:
        return X
    return offset_frame(session.model, X, offset)


def stage_structural(
    session: EditorSession,
    operation: str,
    term: str,
    params: dict[str, Any],
    *,
    keep_reference: bool = True,
    X=None,
    sample_weight=None,
    offset=None,
) -> PendingStep:
    """Stage one structural change to wait for a Refit.

    ``operation`` is ``"collapse"`` (``levels``, optional ``group_label``),
    ``"ungroup"`` (``levels``), ``"set_reference"`` (``level``),
    ``"shape"`` (``lo``, ``hi``, ``degree``, optional ``join``), ``"special"``
    (``levels``, taken off an ordered term's curve), ``"on_curve"``
    (``levels``, put back on it), ``"knots"`` (``count`` and ``strategy``
    with an optional ``alpha``, ``positions`` in chart coordinates, or
    ``reset``), ``"basis"`` (``kind``, or ``select``) or ``"rules"``
    (``rules`` and ``points``, all the term is to have); levels are display
    labels. A change its builder refuses is refused now. Nothing is fitted:
    the model, curves and model revision stay as they are. ``X``,
    ``sample_weight`` and ``offset`` are the rows, weights and offset the refit
    will read (default: the session's refit data).

    Each of ``rules`` has a ``kind`` (``"increasing"``, ``"decreasing"``,
    ``"convex"``, ``"concave"``, ``"flat"``, ``"cap"`` or ``"max_step"``), read
    on the curve the chart draws; the ends of its stretch, ``lo`` and ``hi``,
    None where it is open; the two ``bounds`` of a cap or a step, with a step's
    ``per``; and ``interactions``, true where it reaches them. Each of
    ``points`` has a ``kind``, ``"jump"`` or ``"kink"``, and a place ``at``. An
    end or a place is a number, a level, or ``{"find": None | [lo, hi]}`` for
    the fit to find, whole or between two; those with one ``"name"`` are one
    place. A term's ``marks`` say what it ``declared`` in this form.
    """
    editable = session._require_term(term)
    if operation not in _REFIT_AT_ONCE:
        raise EditorValueError(f"Unknown structural change: {operation!r}")
    if not isinstance(params, dict):
        raise EditorValueError("params must be an object.")
    if X is None:
        # The session's frame with the caller's weights and offset, if given, as the refit reads them.
        X_ref, _y, weights, offset = session._resolve_refit_data(None, None, sample_weight, offset)
    else:
        X_ref, weights = X, sample_weight
    X_ref = _term_rows(session, term, X_ref, offset)
    try:
        replacement, metadata = _draft_for(
            session,
            operation,
            editable,
            params,
            keep_reference=keep_reference,
            X=X_ref,
            sample_weight=weights,
        )
    except EditorClientError:
        raise
    except (ValueError, NotImplementedError) as exc:
        sentence = _range_refusal(exc, _STAGED_SENTENCES.get(operation, ()))
        if sentence is None:
            raise
        raise EditorValueError(sentence) from exc
    require_group_kept(term, replacement)
    metadata["python"] = term_block(column_of(session.model, term), replacement)
    _require_fits(session, operation, term, replacement, metadata, X_ref, weights)
    step = PendingStep(
        operation=operation,
        term=term,
        label=str(metadata["label"]),
        params={**_label_params(operation, metadata), "python": metadata["python"]},
        draft_spec=replacement,
        history_position=len(session.history),
        metadata=dict(metadata),
        predictor=predictor_of(session.model, term),
    )
    session.pending.append(step)
    session._end_redo()
    return step


def refit_pending(
    session: EditorSession, *, method: str = "auto", **refit_kwargs: Any
) -> StructuralStep:
    """Apply every waiting change in one fit, as one structural step.

    Undo of the step brings the changes back as waiting; Redo puts the refit
    back without fitting. Hand edits on terms no change restructured are
    carried over as one more entry. A fit-time refusal leaves the
    waiting changes and the model as they were and raises one fixed
    sentence; Python callers keep the library's error as its cause.
    ``refit_kwargs`` are ``X``, ``y``, ``sample_weight``, ``offset``,
    ``lambda1``, ``lambda2`` and fit keywords.
    """
    fit, apply = begin_refit(session, method=method, **refit_kwargs)
    return apply(fit())


def begin_refit(
    session: EditorSession, **refit_kwargs: Any
) -> tuple[Callable[[], Any], Callable[[Any], StructuralStep]]:
    """:func:`refit_pending` in two halves: the fit, and what puts it in force.

    The fit reads the session as it is now. One whose model or waiting changes have moved on by
    its end refuses it.
    """
    if not session.pending:
        raise EditorValueError(_NOTHING_WAITING)
    begun = copy.copy(session)
    begun.pending = list(session.pending)

    def fit():
        try:
            return begun._refit_with_drafts(_drafts(begun), **refit_kwargs)
        except EditorClientError:
            raise
        except (ValueError, NotImplementedError) as exc:
            raise EditorValueError(_refit_refusal(begun, refit_kwargs) or _REFIT_REFUSED) from exc

    def apply(fitted) -> StructuralStep:
        moved = session.model is not begun.model or session._terms_fit is not begun._terms_fit
        if moved or session.pending != begun.pending:
            raise EditorValueError(_MOVED_ON)
        return _apply_pending(session, fitted, train_data=_refit_train_dataset(begun, refit_kwargs))

    return fit, apply


def stage_and_refit(
    session: EditorSession,
    operation: str,
    term: str,
    params: dict[str, Any],
    *,
    keep_reference: bool = True,
    **refit_kwargs: Any,
):
    """Stage one change and refit every waiting change at once: the legacy ``replace_with_*`` calls.

    The step keeps the state from before the change was staged, so one Undo
    takes the whole call back and any earlier waiting changes wait again. A
    refusal leaves nothing staged; a library range refusal reads as the
    operation's own fixed sentence. An ungroup that reproduces the fit from
    before the latest step puts that fit back instead of refitting
    (:func:`_restore_pre_collapse`).
    """
    before = session._capture_state()
    future = (list(session.redo_stack), list(session.pending_redo), list(session.structure_redo))
    change = None
    try:
        if operation == "ungroup":
            restored = _restore_pre_collapse(
                session, term, params, keep_reference=keep_reference, **refit_kwargs
            )
            if restored is not None:
                return restored
        change = stage_structural(
            session,
            operation,
            term,
            params,
            keep_reference=keep_reference,
            X=refit_kwargs.get("X"),
            sample_weight=refit_kwargs.get("sample_weight"),
            offset=refit_kwargs.get("offset"),
        )
        fitted = session._refit_with_drafts(_drafts(session), **refit_kwargs)
        _apply_pending(
            session,
            fitted,
            before=before,
            alone=change,
            train_data=_refit_train_dataset(session, refit_kwargs),
        )
    except BaseException as exc:
        if change is not None and session.pending and session.pending[-1] is change:
            session.pending.pop()
            session.redo_stack, session.pending_redo, session.structure_redo = future
        refused = isinstance(exc, ValueError) and not isinstance(exc, EditorClientError)
        sentence = _range_refusal(exc, _STAGED_SENTENCES.get(operation, ())) if refused else None
        if sentence is None:
            raise
        raise EditorValueError(sentence) from exc
    return session.model


def _restore_pre_collapse(
    session: EditorSession,
    term: str,
    params: dict[str, Any],
    *,
    keep_reference: bool,
    **refit_kwargs: Any,
):
    """Put back the fit from before the latest step when this ungroup reproduces it exactly.

    With nothing waiting and no New levels choice since the latest step, an
    ungroup that removes the model's last collapsed group reuses the fit from
    before that step, when that model had none and its term is the one the
    ungroup would fit, reference included, on the same rows, with the same
    method and at the penalties the ungroup would record as given. Returns
    the model put in force, or None when the ungroup must refit.
    """
    if session.pending:
        return None
    editable = session._require_term(term)
    idx = np.unique(_level_indices(editable, _param(params, "levels")))
    model = session._pre_collapse_model(term, idx, keep_reference=keep_reference, **refit_kwargs)
    if model is None:
        return None
    # In the sorted display order the ungrouped spec uses.
    label = ungroup_label(term, [str(editable.levels[int(index)]) for index in idx])
    put_in_force(
        session,
        model,
        restructured={term},
        at_once=True,
        operation="ungroup_levels",
        term=term,
        label=label,
    )
    return model


def put_in_force(
    session: EditorSession,
    model,
    *,
    restructured: set[str],
    at_once: bool = False,
    **step: Any,
) -> StructuralStep:
    """Push ``model`` as one structural step, then carry over edits on the terms it left alone.

    ``step`` goes to the session's ``_push_structure``: ``operation``,
    ``term``, ``label`` and optionally ``state``, ``changes`` and ``step_id``.
    A change refitted at once (``at_once``, the legacy ``replace_with_*``
    calls) is one step that one Undo takes back, so its carry-over is part of
    that step; a Refit's carry-over is an entry of its own.
    """
    previous = session.terms
    held = [name for name in session.edited_terms() if name not in restructured]
    session._push_structure(model, **step)
    pushed = session.structure_history[-1]
    _carry_edits(session, {name: previous[name] for name in held}, own_entry=not at_once)
    return pushed


def selected_labels(session: EditorSession, term: str) -> list[str]:
    """The selected levels' labels in display order: how a waiting change names them."""
    editable = session._require_term(term)
    idx = np.unique(session._require_selection(term))
    if editable.levels is None:
        raise EditorTypeError(f"Term {term!r} does not expose categorical levels.")
    return [str(editable.levels[int(index)]) for index in idx]


def undo_target(session: EditorSession) -> EditRecord | PendingStep | StructuralStep | None:
    """What a plain undo takes next: the latest edit or waiting change, else a step."""
    if session.pending and session.pending[-1].history_position >= len(session.history):
        return session.pending[-1]
    if session.history:
        return session.history[-1]
    return session.structure_history[-1] if session.structure_history else None


def redo_target(session: EditorSession) -> EditRecord | PendingStep | StructuralStep | None:
    """What a plain redo puts back next, in the reverse of the order Undo took."""
    if session.pending_redo and (
        not session.redo_stack or session.pending_redo[-1].history_position <= len(session.history)
    ):
        return session.pending_redo[-1]
    if session.redo_stack:
        return session.redo_stack[-1]
    return session.structure_redo[-1] if session.structure_redo else None


def timeline_items(
    session: EditorSession,
) -> tuple[list[tuple[Any, str]], list[tuple[Any, str]]]:
    """Every action, oldest first, split at the current position, each with its status.

    Done: for each applied step, the edits made before it and the waiting
    changes it applied, as they happened, then the step; then the live
    edits and the changes still waiting. Undone: what Redo would put back,
    in the order it would. A change refitted at once on its own shares its
    step's id and is listed once, as the step. Statuses are ``"edit"``,
    ``"waiting"`` and ``"applied"``.
    """
    done: list[tuple[Any, str]] = []
    for step in session.structure_history:
        applied = [change for change in step.changes if change.step_id != step.step_id]
        done += _with_status(_in_time_order(step.state.history, applied), "applied")
        done.append((step, "applied"))
    done += _with_status(_in_time_order(session.history, session.pending), "waiting")
    undone = _with_status(
        _redo_order(len(session.history), session.redo_stack, session.pending_redo), "waiting"
    )
    for step in reversed(session.structure_redo):
        undone.append((step, "applied"))
        state = step.state
        undone += _with_status(
            _redo_order(len(state.history), state.redo_stack, state.pending_redo), "waiting"
        )
    return done, undone


def set_step_note(session: EditorSession, step_id: str, note: str | None) -> None:
    """Write ``note`` on the timeline entry ``step_id``; an empty note removes it.

    Notes survive undo and redo, and travel with an exported model
    (:func:`editor_history_records`).
    """
    # The session's own timeline: a splice session lists every piece's under one history.
    done, undone = session.timeline_items()
    if step_id not in {item.step_id for item, _ in (*done, *undone)}:
        raise EditorKeyError(_UNKNOWN_ENTRY)
    text = "" if note is None else str(note).strip()
    if len(text) > _NOTE_LIMIT:
        raise EditorValueError(f"A note can be at most {_NOTE_LIMIT} characters.")
    if text:
        session.step_notes[step_id] = text
    else:
        session.step_notes.pop(step_id, None)


def editor_history_records(session: EditorSession) -> list[dict[str, Any]]:
    """The timeline up to now, oldest first, as an exported model's ``_editor_history``.

    One dict per edit, waiting change and applied step: id, time (ISO 8601,
    UTC), operation, term, message, note, status and predictor (the SuperLSS
    parameter of the term, else None). What Redo would put back is not history.
    """
    done, _ = timeline_items(session)
    return [
        {
            "id": item.step_id,
            "time": datetime.fromtimestamp(item.created_at, tz=UTC).isoformat(timespec="seconds"),
            "operation": item.operation,
            "term": item.term,
            "message": item.label,
            "note": session.step_notes.get(item.step_id),
            "status": status,
            "predictor": predictor_of(session.model, item.term),
        }
        for item, status in done
    ]


def _drafts(session: EditorSession) -> dict[str, Any]:
    """Each term's draft: a later change on it was built on the earlier ones', so holds them."""
    return {change.term: change.draft_spec for change in session.pending}


def _refit_train_dataset(session: EditorSession, refit_kwargs: dict[str, Any]):
    """The training EvaluationDataset for a refit when ``refit_kwargs`` overrides data, else None."""
    if is_lss(session.model):
        return None
    X = refit_kwargs.get("X")
    y = refit_kwargs.get("y")
    sample_weight = refit_kwargs.get("sample_weight")
    offset = refit_kwargs.get("offset")
    if X is None and y is None and sample_weight is None and offset is None:
        return None
    from superglm._frame import as_eager_frame
    from superglm.editor.evaluation import EvaluationDataset

    X_ref, y_ref, w_ref, base_offset = session._resolve_refit_data(X, y, sample_weight, offset)
    if X_ref is None or y_ref is None:
        return None
    return EvaluationDataset(
        name="train",
        label="Train",
        X=as_eager_frame(X_ref).native,
        y=y_ref.copy() if hasattr(y_ref, "copy") else y_ref,
        sample_weight=w_ref.copy() if hasattr(w_ref, "copy") else w_ref,
        offset=base_offset.copy() if hasattr(base_offset, "copy") else base_offset,
        source="explicit",
    )


def _apply_pending(
    session: EditorSession,
    fitted: tuple[Any, str],
    *,
    before: SessionState | None = None,
    alone: PendingStep | None = None,
    train_data=None,
) -> StructuralStep:
    """Put ``fitted``, the fit of every waiting change, in force as one structural step.

    ``before`` and ``alone`` come from a change refitted at once: the step
    keeps the state from before that change was staged and, when it is the
    only change, is that change, under its id, operation and label.
    """
    changes, drafts = tuple(session.pending), _drafts(session)
    refit_model, method_used = fitted
    if alone is not None and len(changes) == 1 and changes[0] is alone:
        identity = {
            "operation": _REFIT_AT_ONCE[alone.operation],
            "label": alone.label,
            "step_id": alone.step_id,
        }
        refit_model._editor_step = {**alone.metadata, "method": method_used}
    else:
        label = _refit_label(len(changes))
        identity = {"operation": "refit_pending", "label": label, "step_id": None}
        refit_model._editor_step = {
            "format": "superglm.editor.refit.v1",
            "label": label,
            "changes": [dict(change.metadata) for change in changes],
            "method": method_used,
            "message": "The waiting structural changes were applied and the full model was refit.",
        }
    term = next(iter(drafts)) if len(drafts) == 1 else None
    return put_in_force(
        session,
        refit_model,
        restructured=set(drafts),
        at_once=before is not None,
        state=before,
        term=term,
        changes=changes,
        **({"train_data": train_data} if train_data is not None else {}),
        **identity,
    )


def _carry_edits(
    session: EditorSession, edited: dict[str, EditableTerm], *, own_entry: bool = True
) -> None:
    """Re-apply hand-edited curves over a refit, as one entry Undo takes back.

    ``edited`` holds the edited terms the refit did not restructure. Each
    keeps its rows and ``n_points``, so its curve goes back exactly
    (``carried_curve``); a term whose grid moved anyway is left at the refit.
    Undo of the entry returns the carried terms to the refitted curves; Undo
    of the refit then puts back every edit, restructured terms' included.

    Without ``own_entry`` the curves join the step just pushed, and Undo of
    that step takes the carry-over back with the change.
    """
    carried = {}
    for name, term in edited.items():
        curve = carried_curve(term, session.terms[name])
        if curve is not None:
            carried[name] = curve
    if not carried:
        return
    if not own_entry:
        for name, curve in carried.items():
            session.terms[name].edited_log_effect = curve
        return
    refitted = session._capture_state()
    # A fresh dict of copies: the entry's state keeps the refitted terms.
    session.terms = {name: term.copy() for name, term in session.terms.items()}
    for name, curve in carried.items():
        session.terms[name].edited_log_effect = curve
    label = f"Hand edits carried over: {', '.join(carried)}"
    session.structure_history.append(StructuralStep(refitted, "carry_edits", None, label))
    session._advance_model_revision()


def _require_fits(session, operation, term, replacement, metadata, X, sample_weight) -> None:
    """Refuse now, in its sentence, a change whose draft the fit would refuse at Refit.

    The fit's first step places the term's knots and certifies its shaped
    ranges on the refit's data; doing that here moves the refusal from the
    Refit, where it could only say the refit was refused, to the change.
    """
    if operation in LEVEL_OPERATIONS:
        refusal = stated_knots_refusal(term, replacement)
        if refusal is not None:
            raise EditorValueError(refusal)
    try:
        probe = lss_probe_build if is_lss(session.model) else probe_build
        held = {"rules_must_hold": True} if operation == "rules" else {}
        probe(session.model, term, replacement, X, sample_weight, **held)
    except EditorClientError:
        raise
    except (ValueError, NotImplementedError) as exc:
        sentence = _range_refusal(exc, _STAGED_SENTENCES.get(operation, ())) or _range_refusal(
            exc, _SHAPE_SENTENCES
        )
        change = str(metadata["label"])
        generic = _CANNOT_FIT_SHAPE if operation == "shape" else _CANNOT_FIT
        raise EditorValueError(
            sentence or generic.format(change=change[:1].upper() + change[1:])
        ) from exc


def _refit_refusal(session: EditorSession, refit_kwargs: dict[str, Any]) -> str | None:
    """The refusal of the first waiting change whose draft the fit refuses, named, or None."""
    X, _y, weights, offset = session._resolve_refit_data(
        refit_kwargs.get("X"),
        refit_kwargs.get("y"),
        refit_kwargs.get("sample_weight"),
        refit_kwargs.get("offset"),
    )
    for step in session.pending:
        try:
            rows = _term_rows(session, step.term, X, offset)
            _require_fits(
                session, step.operation, step.term, step.draft_spec, step.metadata, rows, weights
            )
        except EditorValueError as exc:
            return _REFIT_NAMED.format(sentence=str(exc))
    return None


def _waiting_draft(session: EditorSession, term: str):
    """The last waiting change's draft for ``term``, or None when none waits."""
    return next((step.draft_spec for step in reversed(session.pending) if step.term == term), None)


def _draft_for(
    session: EditorSession,
    operation: str,
    editable: EditableTerm,
    params,
    *,
    keep_reference,
    X,
    sample_weight=None,
):
    """``operation``'s builder on the term's draft: the replacement spec and its metadata."""
    if operation in _LSS_TOOL:
        require_available(session.model, _LSS_TOOL[operation])
    draft = _waiting_draft(session, editable.name)
    if operation == "collapse":
        return collapsed_feature_spec(
            session.model,
            editable,
            _level_indices(editable, _param(params, "levels")),
            X=X,
            group_label=params.get("group_label"),
            draft_spec=draft,
            keep_reference=keep_reference,
        )
    if operation == "ungroup":
        return ungrouped_feature_spec(
            session.model,
            editable,
            _level_indices(editable, _param(params, "levels")),
            X=X,
            draft_spec=draft,
            keep_reference=keep_reference,
        )
    if operation == "set_reference":
        level = str(_param(params, "level"))
        return reference_feature_spec(session.model, editable, level, X=X, draft_spec=draft)
    if operation == "knots":
        waiting = [step.operation for step in session.pending if step.term == editable.name]
        return knots_feature_spec(
            session.model,
            editable,
            params,
            X=X,
            sample_weight=sample_weight,
            draft_spec=draft,
            reference_model=session.reference_model,
            levels_waiting=bool(LEVEL_OPERATIONS.intersection(waiting)),
            waiting_positions=(pending_knots(session, editable.name) or {}).get("positions", ()),
        )
    if operation == "basis":
        waiting = [step.operation for step in session.pending if step.term == editable.name]
        return basis_feature_spec(
            session.model,
            editable,
            params,
            X=X,
            draft_spec=draft,
            reference_model=session.reference_model,
            levels_waiting=bool(LEVEL_OPERATIONS.intersection(waiting)),
        )
    if operation == "rules":
        return rules_feature_spec(session.model, editable, params, X=X, draft_spec=draft)
    if operation in {"special", "on_curve"}:
        levels = _param(params, "levels")
        if not isinstance(levels, list | tuple):
            raise EditorValueError("levels must be a list of level labels.")
        return special_feature_spec(
            session.model,
            editable,
            [str(level) for level in levels],
            special=operation == "special",
            X=X,
            sample_weight=sample_weight,
            draft_spec=draft,
        )
    return shaped_feature_spec(
        session.model,
        editable.name,
        lo=_param(params, "lo"),
        hi=_param(params, "hi"),
        degree=_param(params, "degree"),
        join=params.get("join", "tangent"),
        X=X,
        sample_weight=sample_weight,
        draft_spec=draft,
    )


def _level_indices(editable: EditableTerm, labels) -> NDArray[np.intp]:
    """Display indices of ``labels``, which a waiting change names its levels by."""
    if editable.levels is None:
        raise EditorTypeError(f"Term {editable.name!r} does not expose categorical levels.")
    if not isinstance(labels, list | tuple):
        raise EditorValueError("levels must be a list of level labels.")
    position = {level: index for index, level in enumerate(editable.levels)}
    missing = [label for label in labels if str(label) not in position]
    if missing:
        raise EditorKeyError(f"Unknown level(s) for term {editable.name!r}: {missing}")
    return np.array([position[str(label)] for label in labels], dtype=np.intp)


def _param(params: dict[str, Any], name: str) -> Any:
    if name not in params:
        raise EditorValueError(f"Missing required field: {name}.")
    return params[name]


def _label_params(operation: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """A waiting change's parameters by label, as its builder resolved them."""
    if operation == "collapse":
        return {"levels": list(metadata["levels"]), "group_label": metadata["group_label"]}
    if operation in {"ungroup", "special", "on_curve"}:
        return {"levels": list(metadata["levels"])}
    if operation == "set_reference":
        return {"level": metadata["level"]}
    if operation == "knots":
        return {
            "count": metadata["count"],
            "strategy": metadata["strategy"],
            "alpha": metadata["alpha"],
            "positions": list(metadata["chart_positions"]),
        }
    if operation == "basis":
        return {"kind": metadata["kind"], "select": metadata["select"]}
    if operation == "rules":
        return {name: metadata[name] for name in ("rules", "points")}
    return {name: metadata[name] for name in ("lo", "hi", "degree", "join")}


def _in_time_order(records, waiting) -> list:
    """Edits and waiting changes as they happened: one staged after k edits follows the k-th."""
    queue = list(waiting)
    ordered: list = []
    for index, record in enumerate(records):
        while queue and queue[0].history_position <= index:
            ordered.append(queue.pop(0))
        ordered.append(record)
    return [*ordered, *queue]


def _redo_order(n_live: int, records, waiting) -> list:
    """What Redo would put back, in order: ``redo_target``'s rule run forward."""
    records, waiting, ordered = list(records), list(waiting), []
    while records or waiting:
        if waiting and (not records or waiting[-1].history_position <= n_live):
            ordered.append(waiting.pop())
        else:
            ordered.append(records.pop())
            n_live += 1
    return ordered


def _with_status(items, status: str) -> list[tuple[Any, str]]:
    """Each item with its timeline status: an edit is an ``"edit"``, a change ``status``."""
    return [(item, "edit" if isinstance(item, EditRecord) else status) for item in items]
