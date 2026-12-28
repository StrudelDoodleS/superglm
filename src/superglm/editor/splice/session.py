"""The editor session of a fitted Splice: one session per piece, under one history.

A splice is a body, a chance above the threshold (the split method's own model) and a tail,
each an ordinary fitted model. :class:`SpliceSession` opens each piece in a session of its own
kind (``open_splice_pieces``) and answers the editor's calls under splice keys such as
``"body.mean:age"``. ``SPLICE_ROUTES`` declares the route every public method of
``EditorSession`` takes:

- ``forward``: a per-term call goes to the piece that holds the term, under that piece's own
  key, so a splice term behaves exactly as its piece's term does;
- ``compose``: Undo, Redo, Revert, the timeline and the edited model read across the pieces,
  with one history (``HISTORY_MOVES``): Undo takes back the latest action whichever piece it
  was in, and a new action ends every piece's Redo;
- ``inherit``: what reads only the composite's own state runs as on any session;
- ``refuse``: the changes that refit a piece are not offered yet, each with its sentence
  (``SPLICE_UNAVAILABLE``).

``SpliceFollow`` is what the session does when it next acts after its splice changed
underneath it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np

from superglm.editor import apply, persistence
from superglm.editor._types import EditableTerm, new_step_id
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.editor.session import (
    OPEN_SPLICE,
    EditorFitReplacedWarning,
    EditorSession,
    _each_public_method_follows_its_model,
)
from superglm.editor.splice.availability import SPLICE_UNAVAILABLE
from superglm.editor.splice.open import (
    _refuse_other_rows,
    _refuse_unopenable,
    cv_rows,
    open_splice_pieces,
    piece_sessions,
    refuse_other_folds,
)
from superglm.editor.splice.view import SpliceModelView, _current, global_key, piece_key

FORWARD, COMPOSE, INHERIT, REFUSE = "forward", "compose", "inherit", "refuse"

#: The tool of ``SPLICE_UNAVAILABLE`` whose sentence each refused method raises.
_REFUSED_AS: Mapping[str, str] = MappingProxyType(
    {
        "set_unseen": "unseen",
        "stage_structural": "structural",
        "refit_pending": "refit",
        "edited_offset": "refit_offset",
        "edited_offset_factor": "refit_offset",
        "refit_with_edited_offset": "refit_offset",
        "reprofile_distribution": "profile_distribution",
        "refit_with_collapsed_levels": "structural",
        "replace_with_collapsed_levels": "structural",
        "refit_with_ungrouped_levels": "structural",
        "replace_with_ungrouped_levels": "structural",
        "replace_with_reference_level": "structural",
        "replace_with_special_levels": "structural",
        "replace_with_knots": "structural",
        "replace_with_basis": "structural",
        "replace_with_shaped_range": "structural",
        "replace_in_force_model": "structural",
        "export_structure": "export_structure",
        "save": "save_session",
        "load": "save_session",
    }
)

#: The route each public method of ``EditorSession`` takes on a splice, and the private ones
#: a page calls by term. A test walks it, and fails on a method it does not classify.
SPLICE_ROUTES: Mapping[str, str] = MappingProxyType(
    {
        **dict.fromkeys(
            (
                "selection",
                "select_indices",
                "select_x",
                "select_levels",
                "clear_selection",
                "reset",
                "additive_step",
                "shift",
                "set_value",
                "set_values",
                "weighted_average",
                "linear_interpolate",
                "level_left",
                "level_right",
                "snap_highest",
                "snap_lowest",
                "reorder_levels",
                "reset_level_order",
                "level_order_changed",
                "isotonic",
                "smooth",
                "control_points",
                "ordered_spline",
                "ordered_spline_coefficients",
                "move_control_point",
                "draft_spec",
                "_prepare_edit",
                "_require_term",
                "_expand_collapsed_level_indices",
            ),
            FORWARD,
        ),
        **dict.fromkeys(
            (
                "undo",
                "redo",
                "undo_target",
                "redo_target",
                "timeline_items",
                "editor_history_records",
                "revert_to_reference_model",
                "to_model",
                "save_model",
            ),
            COMPOSE,
        ),
        **dict.fromkeys(
            (
                "edited_terms",
                "capture_materialization_request",
                "materialization_request_is_current",
                "cached_materialized_model",
                "publish_materialized_model",
                # Notes are the composite's own, on its timeline's ids.
                "set_step_note",
                "export_python",
                "widget",
                "from_model",
            ),
            INHERIT,
        ),
        **dict.fromkeys(_REFUSED_AS, REFUSE),
    }
)

NO_CV_REPORT = (
    "A splice session does not take cv_report=. Pass a cross_validate result as cv= to view it "
    "in Cross-validation, under Assess."
)
SCORED_ON_ITS_ROWS = (
    "A splice's edits are scored on the rows each piece was fitted on; call to_model() "
    "without X, y, sample_weight or offset."
)
_NOT_FOLLOWED = (
    "The splice was refitted in place, and this session cannot follow the new fit: {reason} "
    "Open the refitted splice again with superglm.editor.edit(splice, train_data=…)."
)
_EDITS_NOT_CARRIED = (
    "The splice was refitted in place, so the edits and selection made on its earlier fit "
    "could not be moved onto the new parts. The editor has started again from the refitted "
    "splice. Undo cannot bring them back: the splice no longer holds the fit they were made on."
)
_OUT_OF_STEP = "The splice session's history is out of step with its pieces."


class SpliceFollow(Enum):
    """What a splice session does when it next acts after its splice changed underneath it.

    ``SpliceSession._follow_fit_in_place`` is the one move, run at the entry and exit of every
    public method and when a widget takes its lock; ``SPLICE_FOLLOW_CHANGES`` says what each
    outcome changes. A piece session never follows on its own: the composite answers first.
    """

    IN_STEP = "in_step"  # the splice publishes the fit the pieces were opened on
    RESTARTED = "restarted"  # refitted in place: every piece starts again on the new fit
    REFUSED = "refused"  # a piece refitted outside the splice, or a refit it cannot open


#: The parts of a splice session each outcome changes. A restart also leaves a notice, which
#: the warning and the page's next state carry, when it dropped edits or a selection. A
#: refusal changes nothing and raises, in the library's words, on every public method.
SPLICE_FOLLOW_CHANGES: Mapping[SpliceFollow, frozenset[str]] = MappingProxyType(
    {
        SpliceFollow.IN_STEP: frozenset(),
        SpliceFollow.RESTARTED: frozenset(
            {"pieces", "terms", "history", "selection", "model_revision"}
        ),
        SpliceFollow.REFUSED: frozenset(),
    }
)


class Place(Enum):
    """Where an entry of the one history stands."""

    DONE = "done"  # Undo takes it back; the latest action is last
    UNDONE = "undone"  # Redo puts it back; the next to put back is last


#: The one history's moves, as (place, event) -> place; ``None`` is outside the history. A
#: piece's new action enters it, Undo and Redo move an entry across, and an entry its pieces no
#: longer hold (a reset, or the Redo a new action ended) leaves it.
HISTORY_MOVES: Mapping[tuple[Place | None, str], Place | None] = MappingProxyType(
    {
        (None, "act"): Place.DONE,
        (Place.DONE, "undo"): Place.UNDONE,
        (Place.UNDONE, "redo"): Place.DONE,
        (Place.DONE, "forget"): None,
        (Place.UNDONE, "forget"): None,
    }
)
_ACROSS = {Place.DONE: Place.UNDONE, Place.UNDONE: Place.DONE}


@dataclass(frozen=True, eq=False)
class _Entry:
    """One action on the history, and the step it took in each piece it reached, in piece
    order: an edit is one piece's step under that step's own id; a revert is one step in every
    piece, under an id of its own."""

    entry_id: str
    steps: tuple[tuple[str, str], ...]


#: Forward routes that can change a curve without taking a step of their own (a reset puts
#: values back and drops their history). One that changes the curve is still a new action,
#: which ends every piece's Redo, as an edit does.
_ACTS_WITHOUT_A_STEP = frozenset({"reset"})


def _forwarded(name: str) -> Callable[..., Any]:
    """``EditorSession.<name>`` for a splice term: the call goes to the term's piece, under the
    piece's own key, and the history follows that piece. Returns the composite where the piece
    returned itself."""

    def forward(self: SpliceSession, term: str, *args: Any, **kwargs: Any) -> Any:
        piece, local = self._owner(term)
        session = self.pieces[piece]

        def call() -> Any:
            return getattr(session, name)(local, *args, **kwargs)

        if name in _ACTS_WITHOUT_A_STEP:
            result = self._through(
                tuple(self.pieces), lambda: self._ending_redo_on_change(session, local, call)
            )
        else:
            result = self._through((piece,), call)
        return self if result is session else result

    forward.__name__ = name
    forward.__qualname__ = f"SpliceSession.{name}"
    forward.__doc__ = getattr(EditorSession, name).__doc__
    return forward


def _refused(name: str, tool: str) -> Callable[..., Any]:
    """``EditorSession.<name>``, refused on a splice with ``tool``'s sentence."""

    def refuse(self: SpliceSession, *args: Any, **kwargs: Any) -> Any:
        raise EditorValueError(SPLICE_UNAVAILABLE[tool])

    refuse.__name__ = name
    refuse.__qualname__ = f"SpliceSession.{name}"
    refuse.__doc__ = f"Not offered for a splice: {SPLICE_UNAVAILABLE[tool]}"
    return refuse


def _routed[C: type](cls: C) -> C:
    """``cls`` with its forward and refuse routes (``SPLICE_ROUTES``) written in; a method its
    class body writes is kept."""
    for name, route in SPLICE_ROUTES.items():
        if name in vars(cls):
            continue
        if route == FORWARD:
            setattr(cls, name, _forwarded(name))
        elif route == REFUSE:
            setattr(cls, name, _refused(name, _REFUSED_AS[name]))
    return cls


@_each_public_method_follows_its_model
@_routed
class SpliceSession(EditorSession):
    """An editor session of a fitted splice: its pieces' sessions under one history.

    ``model`` and ``reference_model`` are the :class:`SpliceModelView`; ``pieces`` holds one
    ``EditorSession`` per piece, in piece order (body, chance above, tail). Open one with
    :func:`superglm.editor.edit`.
    """

    _composes_pieces: ClassVar[bool] = True

    def __init__(
        self,
        view: SpliceModelView,
        pieces: Mapping[str, EditorSession],
        *,
        evaluation_data: Mapping[str, Any],
        n_points: Any = None,
        with_se: bool = True,
        cv: Any = None,
        cv_data: Any = None,
    ) -> None:
        if not isinstance(view, SpliceModelView):
            raise EditorValueError(OPEN_SPLICE)
        super().__init__(
            view,
            {},
            n_points=n_points,
            centering="native",
            reference_model=view,
            evaluation_data=dict(evaluation_data),
            with_se=with_se,
            cv=cv,
            cv_data=cv_data,
        )
        # The view reads its rows here, the session's one store of them.
        view.share_splits(self._evaluation_data)
        self.pieces: dict[str, EditorSession] = dict(pieces)
        self._done: list[_Entry] = []
        self._undone: list[_Entry] = []
        # The published fit the pieces were opened on (``SpliceFollow``).
        self._opened_state = _current(view.splice)

    @property
    def terms(self) -> dict[str, EditableTerm]:
        """Every piece's terms under splice keys, in piece order: the pieces' own objects."""
        return {
            global_key(piece, local): term
            for piece, session in self.pieces.items()
            for local, term in session.terms.items()
        }

    @terms.setter
    def terms(self, terms: dict[str, EditableTerm]) -> None:
        # The pieces hold the terms; the base constructor only stamps the fit they are read on.
        self._terms_fit = self._fit_identity(self.model)

    # ------------------------------------------------------------------ following the splice

    def _follow_outcome(self) -> tuple[SpliceFollow, Any]:
        """Which ``SpliceFollow`` the splice calls for now, with the fit it publishes, or the
        sentence that refuses it."""
        splice = self.model.splice
        try:
            state = _current(splice)
        except EditorValueError as error:
            return SpliceFollow.REFUSED, str(error)
        if state is self._opened_state:
            return SpliceFollow.IN_STEP, state
        train = self._evaluation_data["train"]
        try:
            _refuse_unopenable(splice, train, "native")
            _refuse_other_rows(splice, state, train)
        except EditorValueError as error:
            return SpliceFollow.REFUSED, _NOT_FOLLOWED.format(reason=error)
        return SpliceFollow.RESTARTED, state

    def _follow_fit_in_place(self) -> SpliceFollow:  # ty: ignore[invalid-method-override] -- a splice session follows its splice
        """Follow the splice when it changed underneath the session.

        The one move of ``SpliceFollow``: nothing while the splice publishes the fit the
        pieces were opened on; after a refit in place, every piece starts again on the new
        fit and the history empties, with a warning when that dropped edits or a selection;
        a piece refitted outside the splice, or a refit the editor would not open, refuses.
        """
        if self._acting:
            return SpliceFollow.IN_STEP
        outcome, reading = self._follow_outcome()
        if outcome is SpliceFollow.REFUSED:
            raise EditorValueError(reading)
        if outcome is SpliceFollow.RESTARTED:
            self._acting = True
            try:
                self._restart(reading)
            finally:
                self._acting = False
        return outcome

    def _restart(self, state: Any) -> None:
        dropped = bool(self._done or self._undone) or any(
            np.size(chosen)
            for session in self.pieces.values()
            for chosen in session._selection.values()
        )
        keys = {piece: list(session.terms) for piece, session in self.pieces.items()}
        self.pieces = piece_sessions(
            self.model, keys, n_points=self._chart_points, with_se=self.with_se
        )
        for entry in [*self._done, *self._undone]:
            self._move(entry, "forget")
        self._opened_state = state
        self._advance_model_revision()
        if dropped:
            self._notice = _EDITS_NOT_CARRIED
            warnings.warn(self._notice, EditorFitReplacedWarning, stacklevel=4)

    # ------------------------------------------------------------------ routing to the pieces

    def _owner(self, term: str) -> tuple[str, str]:
        """The piece that holds the opened term ``term``, and that piece's own key for it."""
        piece, local = piece_key(term)
        session = self.pieces.get(piece)
        if session is None or local not in session.terms:
            raise EditorKeyError(f"Unknown editable term: {term!r}")
        return piece, local

    def _revisions(self) -> tuple[int, ...]:
        return tuple(session.model_revision for session in self.pieces.values())

    def _through(self, pieces: Sequence[str], act: Callable[[], Any]) -> Any:
        """``act()``, then the history brought in step with ``pieces``; the model revision
        moves on when any piece's moved."""
        revisions = self._revisions()
        try:
            return act()
        finally:
            self._reconcile(*pieces)
            if self._revisions() != revisions:
                self._advance_model_revision()

    # ------------------------------------------------------------------ the one history

    def _ending_redo_on_change(
        self, session: EditorSession, local: str, call: Callable[[], Any]
    ) -> Any:
        """``call()`` on ``session``'s term ``local``; when it changed that term's curve, every
        piece's Redo ends, as after an edit (``_ACTS_WITHOUT_A_STEP``)."""
        curve = session.terms[local].edited_log_effect.copy()
        result = call()
        if not np.array_equal(curve, session.terms[local].edited_log_effect):
            for piece in self.pieces.values():
                piece._end_redo()
        return result

    def _stacks(self) -> dict[Place, list[_Entry]]:
        return {Place.DONE: self._done, Place.UNDONE: self._undone}

    def _place(self, entry: _Entry) -> Place | None:
        for place, stack in self._stacks().items():
            if any(held is entry for held in stack):
                return place
        return None

    def _move(self, entry: _Entry, event: str) -> None:
        """Move ``entry`` by ``event`` (``HISTORY_MOVES``): the one writer of the history."""
        place = self._place(entry)
        if (place, event) not in HISTORY_MOVES:
            where = "outside the history" if place is None else place.value
            raise RuntimeError(f"A history entry {where} has no {event!r} move.")
        stacks = self._stacks()
        if place is not None:
            stack = stacks[place]
            del stack[next(i for i, held in enumerate(stack) if held is entry)]
        target = HISTORY_MOVES[place, event]
        if target is not None:
            stacks[target].append(entry)

    def _held(self, place: Place, piece: str) -> dict[str, _Entry]:
        """The entries at ``place`` with a step in ``piece``, by that step's id."""
        return {
            step: entry
            for entry in self._stacks()[place]
            for owner, step in entry.steps
            if owner == piece
        }

    def _reconcile(self, *pieces: str) -> None:
        """Bring the history in step with what ``pieces`` hold now, by step id.

        Each piece's own timeline is the truth: what it took across Undo or Redo moves across,
        what it no longer holds leaves, and a step it took that did not come back from its Redo
        is a new action, which ends every other piece's Redo. An action across pieces (a
        revert) stands or falls whole: when one piece no longer holds its step, it leaves, and
        when it was undone the other pieces' Redo ends with it.
        """
        work = list(dict.fromkeys(pieces))
        while work:
            piece = work.pop(0)
            acted, torn = self._follow_piece(piece)
            ended = [other for other in self.pieces if other != piece] if acted else []
            for entry, place in torn:
                others = [owner for owner, _ in entry.steps if owner != piece]
                (ended if place is Place.UNDONE else work).extend(others)
            for other in dict.fromkeys(ended):
                self.pieces[other]._end_redo()
            work = list(dict.fromkeys([*work, *ended]))

    def _follow_piece(self, piece: str) -> tuple[bool, list[tuple[_Entry, Place]]]:
        """Move the history's entries of ``piece`` to where the piece holds their steps; whether
        it took a new action, and the entries across pieces this tore."""
        done, undone = self.pieces[piece].timeline_items()
        done_ids = [item.step_id for item, _ in done]
        # The piece's timeline lists what Redo puts back next first; the history, last.
        stack_ids = [item.step_id for item, _ in reversed(undone)]
        holds = {Place.DONE: set(done_ids), Place.UNDONE: set(stack_ids)}
        torn: list[tuple[_Entry, Place]] = []
        for place in Place:
            for step, entry in self._held(place, piece).items():
                if step in holds[place]:
                    continue
                if len(entry.steps) > 1:
                    torn.append((entry, place))
                    self._move(entry, "forget")
                elif step not in holds[_ACROSS[place]]:
                    self._move(entry, "forget")
        # What the piece moved across on its own (an undo or redo of one term), in its order.
        held = self._held(Place.DONE, piece)
        for step in stack_ids:
            if step in held:
                self._move(held[step], "undo")
        held, known = self._held(Place.UNDONE, piece), self._held(Place.DONE, piece)
        acted = False
        for step in done_ids:
            if step in held:
                self._move(held[step], "redo")
            elif step not in known:
                self._move(_Entry(step, ((piece, step),)), "act")
                acted = True
        return acted, torn

    def _step(self, entry: _Entry, event: str) -> None:
        """Take ``entry`` across Undo (``"undo"``) or Redo (``"redo"``) in each of its pieces,
        the latest step first on an undo, then move it on the history."""
        steps = entry.steps if event == "redo" else tuple(reversed(entry.steps))
        for piece, step in steps:
            session = self.pieces[piece]
            target = session.undo_target() if event == "undo" else session.redo_target()
            if target is None or target.step_id != step:
                raise RuntimeError(_OUT_OF_STEP)
            getattr(session, event)()
        self._move(entry, event)

    def _pieces_of(self, entry: _Entry) -> tuple[str, ...]:
        return tuple(piece for piece, _ in entry.steps)

    def undo(self, term: str | None = None) -> SpliceSession:
        """Undo the latest action, whichever piece it was in: an edit, or a whole revert.

        ``term`` limits the undo to that term's latest edit.
        """
        if term is not None:
            piece, local = self._owner(term)
            self._through((piece,), lambda: self.pieces[piece].undo(local))
        elif self._done:
            entry = self._done[-1]
            self._through(self._pieces_of(entry), lambda: self._step(entry, "undo"))
        return self

    def redo(self, term: str | None = None) -> SpliceSession:
        """Redo the latest undone action, in the order Undo took them back."""
        if term is not None:
            piece, local = self._owner(term)
            self._through((piece,), lambda: self.pieces[piece].redo(local))
        elif self._undone:
            entry = self._undone[-1]
            self._through(self._pieces_of(entry), lambda: self._step(entry, "redo"))
        return self

    def timeline_items(self) -> tuple[list[tuple[Any, str]], list[tuple[Any, str]]]:
        """Every action across the pieces, oldest first, split at the current position.

        Each is its piece's own timeline item under the splice key of its term, with that
        piece's status; a revert shows once, as its first piece's step under the revert's id.
        Undone: what Redo would put back, in the order it would.
        """
        found: dict[tuple[str, str], tuple[Any, str]] = {}
        for piece, session in self.pieces.items():
            done, undone = session.timeline_items()
            for item, status in (*done, *undone):
                found[piece, item.step_id] = (item, status)

        def shown(entry: _Entry) -> tuple[Any, str]:
            piece, step = entry.steps[0]
            item, status = found[piece, step]
            changes: dict[str, Any] = {}
            if entry.entry_id != step:
                changes["step_id"] = entry.entry_id
            if item.term is not None:
                changes["term"] = global_key(piece, item.term)
            return (replace(item, **changes) if changes else item), status

        return [shown(entry) for entry in self._done], [
            shown(entry) for entry in reversed(self._undone)
        ]

    def undo_target(self) -> Any:
        """What a plain :meth:`undo` takes next: the latest action across the pieces."""
        done, _ = self.timeline_items()
        return done[-1][0] if done else None

    def redo_target(self) -> Any:
        """What a plain :meth:`redo` puts back next."""
        _, undone = self.timeline_items()
        return undone[0][0] if undone else None

    def editor_history_records(self) -> list[dict[str, Any]]:
        """The timeline up to now as an exported splice's ``_editor_history``: as a session's,
        with each entry's predictor the splice's own (``body.mean``, ``exceedance``)."""
        done, _ = self.timeline_items()
        return [
            {
                "id": item.step_id,
                "time": datetime.fromtimestamp(item.created_at, tz=UTC).isoformat(
                    timespec="seconds"
                ),
                "operation": item.operation,
                "term": item.term,
                "message": item.label,
                "note": self.step_notes.get(item.step_id),
                "status": status,
                "predictor": None if item.term is None else item.term.partition(":")[0],
            }
            for item, status in done
        ]

    def revert_to_reference_model(self) -> SpliceModelView:
        """Put every piece's opened fit back in force as one action, which one Undo takes back."""
        steps: list[tuple[str, str]] = []

        def revert() -> None:
            try:
                for piece, session in self.pieces.items():
                    session.revert_to_reference_model()
                    steps.append((piece, session.structure_history[-1].step_id))
            finally:
                if steps:
                    self._move(_Entry(new_step_id(), tuple(steps)), "act")

        self._through(tuple(self.pieces), revert)
        return self.reference_model

    # ------------------------------------------------------------------ the edited splice

    def to_model(self, *, X=None, y=None, sample_weight=None, offset=None) -> Any:
        """The edited splice: each piece with its edited curves, scored on the rows it was
        fitted on; the opened splice itself while nothing is edited."""
        if any(value is not None for value in (X, y, sample_weight, offset)):
            raise EditorValueError(SCORED_ON_ITS_ROWS)
        request = self.capture_materialization_request()
        if request is None:
            return self.model.splice
        # Python callers may refit or otherwise change this copy.
        return apply.materialize_edit_request(request)

    def save_model(self, path: str | Path) -> Path:
        """Write the edited splice, with the editor's history, as a joblib artifact."""
        request = self.capture_materialization_request()
        model = (
            self.model.splice if request is None else self._materialize_current_statistics(request)
        )
        return persistence.save_model(self, path, model_override=model)

    @classmethod
    def load(cls, path: str | Path, *, model: Any) -> EditorSession:
        """Not offered for a splice: its edits are exported as joblib, with their history."""
        raise EditorValueError(SPLICE_UNAVAILABLE[_REFUSED_AS["load"]])


def open_splice(
    splice: Any,
    terms: Sequence[str] | None = None,
    *,
    n_points: int | None = None,
    centering: str = "native",
    with_se: bool = True,
    train_data: Any = None,
    validation_data: Any = None,
    test_data: Any = None,
    cv_report: Any = None,
    cv: Any = None,
    cv_data: Any = None,
    amount_unit: str | None = None,
) -> SpliceSession:
    """A splice session of a fitted ``splice`` on the rows it was fitted on (``train_data``);
    the refusals are ``open_splice_pieces``'s, after a ``cv_report``'s."""
    if cv_report is not None:
        raise EditorValueError(NO_CV_REPORT)
    view, splits, pieces = open_splice_pieces(
        splice,
        terms,
        train_data=train_data,
        validation_data=validation_data,
        test_data=test_data,
        n_points=n_points,
        with_se=with_se,
        amount_unit=amount_unit,
        centering=centering,
    )
    refuse_other_folds(splice, cv)
    return SpliceSession(
        view,
        pieces,
        evaluation_data=splits,
        n_points=n_points,
        with_se=with_se,
        cv=cv,
        cv_data=cv_rows(splice, cv_data),
    )


__all__ = [
    "HISTORY_MOVES",
    "SPLICE_FOLLOW_CHANGES",
    "SPLICE_ROUTES",
    "Place",
    "SpliceFollow",
    "SpliceSession",
    "open_splice",
]
