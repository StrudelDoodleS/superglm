"""Edit, waiting and applied timeline for an editor session.

Owns the six undo/redo lists (live edits, waiting structural changes and
applied structural steps) so the ordering, history-position shifting and
redo-clearing invariants live in one place.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.editor._types import EditRecord, PendingStep, SessionState, StructuralStep
from superglm.editor.unseen import UnseenChoice

RedoSnapshot = tuple[list[EditRecord], list[PendingStep], list[StructuralStep]]
LiveSnapshot = tuple[list[EditRecord], list[EditRecord], list[PendingStep], list[PendingStep]]


@dataclass(eq=False)
class Timeline:
    """The six undo/redo lists of an :class:`EditorSession` and every move across them."""

    history: list[EditRecord] = field(default_factory=list)
    redo_stack: list[EditRecord] = field(default_factory=list)
    pending: list[PendingStep] = field(default_factory=list)
    pending_redo: list[PendingStep] = field(default_factory=list)
    structure_history: list[StructuralStep] = field(default_factory=list)
    structure_redo: list[StructuralStep] = field(default_factory=list)

    def copy(self) -> Timeline:
        """Shallow copy with independent list containers."""
        return Timeline(
            history=list(self.history),
            redo_stack=list(self.redo_stack),
            pending=list(self.pending),
            pending_redo=list(self.pending_redo),
            structure_history=list(self.structure_history),
            structure_redo=list(self.structure_redo),
        )

    def has_live_work(self) -> bool:
        """Whether any live edit, redo or waiting change is held since the last step."""
        return bool(self.history or self.redo_stack or self.pending or self.pending_redo)

    def clear_redo(self) -> None:
        """A new action ends the future of whatever was undone."""
        self.redo_stack.clear()
        self.pending_redo.clear()
        self.structure_redo.clear()

    def clear_structural_redo(self) -> None:
        """Clear undone waiting and structural steps after a term reset."""
        self.structure_redo.clear()
        self.pending_redo.clear()

    def clear_structure(self) -> None:
        """Drop structural undo and redo history after a model-replacing operation."""
        self.structure_history.clear()
        self.structure_redo.clear()

    def record_edit(self, record: EditRecord) -> None:
        """Append one live edit (or New levels choice) and clear all redo stacks."""
        self.history.append(record)
        self.clear_redo()

    def stage_pending(self, step: PendingStep) -> None:
        """Append one waiting structural change and clear all redo stacks."""
        self.pending.append(step)
        self.clear_redo()

    def push_step(self, step: StructuralStep) -> None:
        """Append one applied structural step and clear undone structural steps."""
        self.structure_history.append(step)
        self.structure_redo.clear()

    def snapshot_redo(self) -> RedoSnapshot:
        """Copy the three redo stacks so a failed stage-and-refit can restore them."""
        return (list(self.redo_stack), list(self.pending_redo), list(self.structure_redo))

    def rollback_staged(self, change: PendingStep, saved_redo: RedoSnapshot) -> None:
        """Pop a just-staged change and put back the redo stacks it cleared."""
        if self.pending and self.pending[-1] is change:
            self.pending.pop()
            self.redo_stack, self.pending_redo, self.structure_redo = saved_redo

    def snapshot_live(self) -> LiveSnapshot:
        """Return the four live lists (without copying) for transactional replacement."""
        return (self.history, self.redo_stack, self.pending, self.pending_redo)

    def begin_fresh_live(self) -> None:
        """Install empty live lists before applying a replacement model."""
        self.history = []
        self.redo_stack = []
        self.pending = []
        self.pending_redo = []

    def restore_live_snapshot(self, saved: LiveSnapshot) -> None:
        """Restore the exact live list objects saved by :meth:`snapshot_live`."""
        self.history, self.redo_stack, self.pending, self.pending_redo = saved

    def commit_cleared_live(self, saved: LiveSnapshot) -> None:
        """Clear the saved ``history`` and ``redo_stack`` in place and re-attach them."""
        old_history, old_redo_stack, _, _ = saved
        old_history.clear()
        old_redo_stack.clear()
        self.history = old_history
        self.redo_stack = old_redo_stack

    def replace_edits(self, history: list[EditRecord], redo_stack: list[EditRecord]) -> None:
        """Install rebuilt ``history`` and ``redo_stack`` lists after following a refit."""
        self.history = history
        self.redo_stack = redo_stack

    def restore_live_from_state(self, state: SessionState) -> None:
        """Restore live edit and waiting stacks from a saved :class:`SessionState`."""
        self.history = state.history
        self.redo_stack = state.redo_stack
        self.pending = list(state.pending)
        self.pending_redo = list(state.pending_redo)

    def load_history(self, records: list[EditRecord]) -> None:
        """Replace live edit history from a loaded artefact and clear edit redo."""
        self.history = list(records)
        self.redo_stack = []

    def undo_pending(self) -> PendingStep:
        """Move the latest waiting change onto ``pending_redo``."""
        step = self.pending.pop()
        self.pending_redo.append(step)
        return step

    def redo_pending(self) -> PendingStep:
        """Move the latest undone waiting change back onto ``pending``."""
        step = self.pending_redo.pop()
        self.pending.append(step)
        return step

    def swap_step(self, *, undo: bool, capture_state: Callable[[], SessionState]) -> StructuralStep:
        """Pop one structural step, store ``capture_state()`` on the far stack and return it."""
        source, target = (
            (self.structure_history, self.structure_redo)
            if undo
            else (self.structure_redo, self.structure_history)
        )
        step = source.pop()
        target.append(replace(step, state=capture_state()))
        self.restore_live_from_state(step.state)
        return step

    def undo_target(self) -> EditRecord | PendingStep | StructuralStep | None:
        """What a plain undo takes next: the latest edit or waiting change, else a step."""
        if self.pending and self.pending[-1].history_position >= len(self.history):
            return self.pending[-1]
        if self.history:
            return self.history[-1]
        return self.structure_history[-1] if self.structure_history else None

    def redo_target(self) -> EditRecord | PendingStep | StructuralStep | None:
        """What a plain redo puts back next, in the reverse of the order Undo took."""
        if self.pending_redo and (
            not self.redo_stack or self.pending_redo[-1].history_position <= len(self.history)
        ):
            return self.pending_redo[-1]
        if self.redo_stack:
            return self.redo_stack[-1]
        return self.structure_redo[-1] if self.structure_redo else None

    def latest_edit_index(self, term: str | None) -> int | None:
        """Index of the latest live edit, or of ``term``'s latest; None when there is none."""
        if term is None:
            return len(self.history) - 1 if self.history else None
        return next(
            (i for i in range(len(self.history) - 1, -1, -1) if self.history[i].term == term),
            None,
        )

    def undo_edit(
        self, index: int, *, apply: Callable[[EditRecord], None] | None = None
    ) -> EditRecord:
        """Remove ``history[index]``, run optional ``apply``, then push onto ``redo_stack``."""
        record = self.history[index]
        self.rewrite_history(
            [None if i == index else kept for i, kept in enumerate(self.history)],
            undone=True,
        )
        if apply is not None:
            apply(record)
        self.redo_stack.append(record)
        return record

    def redo_edit(
        self, term: str | None, *, apply: Callable[[EditRecord], None] | None = None
    ) -> EditRecord | None:
        """Pop the latest redo edit, run optional ``apply``, then append to ``history``."""
        record = _pop_record(self.redo_stack, term)
        if record is None:
            return None
        if apply is not None:
            apply(record)
        self.history.append(record)
        return record

    def rewrite_history(
        self, records: Sequence[EditRecord | None], *, undone: bool = False
    ) -> None:
        """Keep ``records``' survivors as the history; waiting changes keep their place.

        ``records`` is the history with each dropped record replaced by None. A
        change staged after k records now follows the survivors among them.
        A record Undo takes back (``undone``) is not lost: it is redone before
        any change Undo took back earlier, so those changes keep their places.
        """
        kept = np.cumsum([0, *(record is not None for record in records)])
        dropped = np.arange(kept.size) - kept

        def moved(step: PendingStep) -> PendingStep:
            shift = int(dropped[min(step.history_position, len(records))])
            return (
                step
                if shift == 0
                else replace(step, history_position=step.history_position - shift)
            )

        self.pending = [moved(step) for step in self.pending]
        if not undone:
            self.pending_redo = [moved(step) for step in self.pending_redo]
        self.history = [record for record in records if record is not None]

    def clear_term_history(self, term: str) -> None:
        """Drop all curve edits for ``term`` (keeping New levels choices in ``history``)."""
        self.rewrite_history(
            [
                None if record.term == term and not isinstance(record, UnseenChoice) else record
                for record in self.history
            ]
        )
        self.redo_stack = [record for record in self.redo_stack if record.term != term]

    def trim_term_history(self, term: str, reset_indices: NDArray[np.intp]) -> None:
        """Remove ``reset_indices`` from every curve edit of ``term`` across history and redo."""
        reset = set(np.asarray(reset_indices, dtype=np.intp).tolist())
        self.rewrite_history(
            [_record_without_indices(record, term, reset) for record in self.history]
        )
        trimmed = (_record_without_indices(record, term, reset) for record in self.redo_stack)
        self.redo_stack = [record for record in trimmed if record is not None]

    def remap_term_indices(self, term: str, inverse: Mapping[int, int]) -> None:
        """Re-index ``term``'s edit records after a display level reorder."""
        for stack in (self.history, self.redo_stack):
            for record in stack:
                if record.term == term:
                    record.indices = np.array(
                        [inverse[int(i)] for i in record.indices], dtype=np.intp
                    )

    def items(self) -> tuple[list[tuple[Any, str]], list[tuple[Any, str]]]:
        """Every action, oldest first, split at the current position, each with its status.

        Done: for each applied step, the edits made before it and the waiting
        changes it applied, as they happened, then the step; then the live
        edits and the changes still waiting. Undone: what Redo would put back,
        in the order it would. A change refitted at once on its own shares its
        step's id and is listed once, as the step. Statuses are ``"edit"``,
        ``"waiting"`` and ``"applied"``.
        """
        done: list[tuple[Any, str]] = []
        for step in self.structure_history:
            applied = [change for change in step.changes if change.step_id != step.step_id]
            done += _with_status(_in_time_order(step.state.history, applied), "applied")
            done.append((step, "applied"))
        done += _with_status(_in_time_order(self.history, self.pending), "waiting")
        undone = _with_status(
            _redo_order(len(self.history), self.redo_stack, self.pending_redo), "waiting"
        )
        for step in reversed(self.structure_redo):
            undone.append((step, "applied"))
            state = step.state
            undone += _with_status(
                _redo_order(len(state.history), state.redo_stack, state.pending_redo), "waiting"
            )
        return done, undone


def _pop_record(records: list[EditRecord], term: str | None) -> EditRecord | None:
    if term is None:
        return records.pop() if records else None
    for i in range(len(records) - 1, -1, -1):
        if records[i].term == term:
            return records.pop(i)
    return None


def _record_without_indices(record: EditRecord, term: str, reset: set[int]) -> EditRecord | None:
    """``record`` less ``term``'s reset points, keeping its id; None when nothing is left."""
    if record.term != term or isinstance(record, UnseenChoice):
        return record
    keep = np.array([int(index) not in reset for index in record.indices], dtype=bool)
    if not bool(np.any(keep)):
        return None
    return replace(
        record,
        indices=record.indices[keep].copy(),
        before=record.before[keep].copy(),
        after=record.after[keep].copy(),
        params=dict(record.params),
    )


def _in_time_order(
    records: Sequence[EditRecord], waiting: Sequence[PendingStep]
) -> list[EditRecord | PendingStep]:
    """Edits and waiting changes as they happened: one staged after k edits follows the k-th."""
    queue = list(waiting)
    ordered: list[EditRecord | PendingStep] = []
    for index, record in enumerate(records):
        while queue and queue[0].history_position <= index:
            ordered.append(queue.pop(0))
        ordered.append(record)
    return [*ordered, *queue]


def _redo_order(
    n_live: int, records: Sequence[EditRecord], waiting: Sequence[PendingStep]
) -> list[EditRecord | PendingStep]:
    """What Redo would put back, in order: ``redo_target``'s rule run forward."""
    pending_edits = list(records)
    pending_steps = list(waiting)
    ordered: list[EditRecord | PendingStep] = []
    while pending_edits or pending_steps:
        if pending_steps and (not pending_edits or pending_steps[-1].history_position <= n_live):
            ordered.append(pending_steps.pop())
        else:
            ordered.append(pending_edits.pop())
            n_live += 1
    return ordered


def _with_status(items: Sequence[Any], status: str) -> list[tuple[Any, str]]:
    """Each item with its timeline status: an edit is an ``"edit"``, a change ``status``."""
    return [(item, "edit" if isinstance(item, EditRecord) else status) for item in items]


__all__ = ["LiveSnapshot", "RedoSnapshot", "Timeline"]
