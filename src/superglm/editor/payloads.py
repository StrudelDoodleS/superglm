"""JSON state payloads for the editor frontend."""

from __future__ import annotations

import functools
import hashlib
import json
import pickle
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np

from superglm.editor._types import PendingStep, StructuralStep
from superglm.editor.basis import basis_payload, pending_basis
from superglm.editor.collapse import KEPT_REFERENCE_ATTRIBUTE
from superglm.editor.controls import (
    CONTROL_HANDLE_TERM_TYPES,
    OrderedSplineGeometry,
    ordered_control_points,
    spline_fits_levels,
)
from superglm.editor.cv import _fit_in_force
from superglm.editor.display import DisplayTransform, display_for, is_edited, y_label_for
from superglm.editor.group_display import build_group_display
from superglm.editor.interaction_view import reached_payload
from superglm.editor.knots import knots_payload, pending_knots
from superglm.editor.lss import is_lss, lss_term_fields
from superglm.editor.lss.availability import lss_availability
from superglm.editor.lss.display import lss_history_fields
from superglm.editor.lss.rules import (
    marks_payload,
    point_index,
    point_payload,
    rule_payload,
    waiting_marks,
)
from superglm.editor.rules import rule_tools
from superglm.editor.shapes import shape_payload, waiting_ranges
from superglm.editor.smoothing import smoothing_components
from superglm.editor.splice.view import is_splice
from superglm.editor.terms import grid_edges, term_from_inference
from superglm.editor.unseen import unseen_payload
from superglm.editor.unsmoothed import unsmoothed_available
from superglm.features._spline_runtime import period_of
from superglm.features.categorical import Categorical
from superglm.features.constraint import reaches_interactions
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.points import TermPoint
from superglm.features.rebuild import base_names_level

_MAX_INTERACTIVE_HANDLES = 420


class KeptTerms:
    """Per-term cache of built editor payloads keyed by their input objects and values.

    A stored payload is returned unchanged while its identity-checked inputs (models, fits,
    waiting changes and term history) and equality-checked inputs (term state, selection,
    handle count and display settings) match. Splice sessions also store each piece's cache in
    ``pieces``.
    """

    def __init__(self) -> None:
        self._kept: dict[str, tuple[tuple[Any, ...], tuple[Any, ...], dict[str, Any]]] = {}
        self.pieces: defaultdict[str, KeptTerms] = defaultdict(KeptTerms)

    def payload(
        self,
        name: str,
        objects: tuple[Any, ...],
        values: tuple[Any, ...],
        build: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """Return ``name``'s cached payload, or call ``build`` when inputs differ.

        Reuses the stored payload only when every entry in ``objects`` is identical (``is``) to
        the previous call and ``values`` compares equal.
        """
        kept = self._kept.get(name)
        if (
            kept is None
            or len(kept[0]) != len(objects)
            or any(a is not b for a, b in zip(kept[0], objects, strict=True))
            or kept[1] != values
        ):
            kept = self._kept[name] = (objects, values, build())
        return kept[2]


def session_payload(
    session, control_counts: dict[str, int] | None = None, kept: KeptTerms | None = None
) -> dict[str, dict[str, Any]]:
    """Return every term's editor payload, keyed by term name.

    When ``kept`` is supplied, an unchanged term returns the same dict object as the previous call
    (terms whose rules reach interactions or whose state cannot be pickled are always rebuilt).
    Callers must treat payloads returned through ``kept`` as read-only.
    """
    # This is the sole shape consumed by the browser. It intentionally converts
    # link-scale session state to relativity-scale display arrays and includes
    # only JSON-safe primitives.
    kept = KeptTerms() if kept is None else kept
    if is_splice(session.model):
        from superglm.editor.splice.payloads import splice_session_payload

        return splice_session_payload(session, control_counts, kept)
    session._follow_fit_in_place()
    counts = control_counts or {}
    # Shared inputs every term reads: both models, their active fits (an in-place refit keeps
    # the model object) and all waiting changes.
    models = (session.model, getattr(session, "reference_model", session.model))
    shared = (*models, *map(_fit_in_force, models), *getattr(session, "pending", ()))
    records = defaultdict(list)
    for record in getattr(session, "history", ()):
        records[record.term].append(record)
    smoothing = functools.cache(lambda: smoothing_components(session))
    payload: dict[str, dict[str, Any]] = {}
    for name, term in session.terms.items():
        build = functools.partial(_term_payload, session, name, term, counts.get(name), smoothing)
        if reaches_interactions(session.model._specs[name]):
            payload[name] = build()  # Slices read interaction partners too.
            continue
        values = (
            _fingerprint(term),
            session.selection(name).tobytes(),
            counts.get(name),
            session.centering,
            session.n_points,
        )
        payload[name] = kept.payload(name, (*shared, *records[name]), values, build)
    return payload


def _fingerprint(term) -> Any:
    """Return a comparable snapshot of ``term``'s content, or a unique sentinel if unpicklable.

    A term whose labels cannot be pickled (such as a class defined inside a function) receives
    a fresh ``object()`` each time, so it never matches a cached entry and is always rebuilt.
    """
    try:
        return pickle.dumps(term)
    except (pickle.PicklingError, AttributeError, TypeError):
        return object()


def _term_payload(
    session, name: str, term, n_handles: int | None, smoothing: Callable[[], dict]
) -> dict[str, Any]:
    """Build the frontend payload dict for ``term`` from the current session state."""
    lss = is_lss(session.model)
    display = display_for(session.model, name)
    draft = _draft(session, name)
    edited = is_edited(display, term.original_log_effect, term.edited_log_effect)
    x_values = list(range(term.size)) if term.x is None else [float(v) for v in term.x]
    weights = _term_weights(term)
    edit_delta = np.asarray(term.edited_log_effect - term.original_log_effect, dtype=np.float64)
    reference_log_effect = _reference_log_effect(session, name, term)
    ci_lower, ci_upper = _ci_payload(term, edit_delta, display)
    ordered_controls, spline_view = _ordered_spline_payloads(
        session, name, term, n_handles, display
    )
    term_payload = {
        "kind": term.kind,
        "term_type": str(term.metadata.get("term_type", term.kind)),
        "x": x_values,
        "x_domain": _x_domain(x_values, pad_discrete=term.levels is not None),
        "y": [float(v) for v in display.to_display(term.edited_log_effect)],
        "original_y": [float(v) for v in display.to_display(reference_log_effect)],
        "previous_y": _previous_y(session, name, term, display),
        "controls": (
            ordered_controls
            if spline_view is not None
            else _controls_payload(session, name, term, n_handles, display)
        ),
        "spline_view": spline_view,
        "ci_lower_y": ci_lower,
        "ci_upper_y": ci_upper,
        "weights": weights,
        "exposure": _exposure_payload(term, x_values, weights),
        "handle_indices": _handle_indices(term).astype(int).tolist(),
        "impact": _impact_payload(
            term, weights, session.selection(name), reference_log_effect, display
        ),
        "n_points": int(term.size),
        "levels": term.levels,
        "level_groups": _level_groups(session, name, term),
        "level_order_changed": _level_order_changed(session, name),
        "reference": _reference_payload(session, name),
        "shape": shape_payload(session.model, name, term.metadata.get("shape_support"), draft),
        "rules": rule_payload(session.model, name),
        "marks": marks_payload(session.model, term, as_fitted=not edited and draft is None),
        "knots": {**knots_payload(session, name, term), **basis_payload(session, name)},
        "pending": _pending_term_payload(session, name),
        "unseen": None if lss else unseen_payload(session, name),
        "unsmoothed": False if lss else unsmoothed_available(session.model._specs[name]),
        "effective_df": _finite_float(term.metadata.get("edf")),
        "edited": edited,
        "x_label": name,
        "y_label": y_label_for(display, "mean"),
        "title": name,
    }
    if (period := period_of(session.model._specs[name])) is not None:
        term_payload["period"] = period
    if name in (penalties := smoothing()):
        term_payload["smoothing"] = penalties[name]
    if not lss and display.kind != "relativity":
        # A relativity is what a term without ``display`` shows.
        term_payload["display"] = display.to_payload()
    if "points" in term.metadata:
        term_payload["points"] = [
            {
                **point_payload(TermPoint(**point), display),
                "index": point_index(term_payload["marks"], point["kind"], point["at"]),
            }
            for point in term.metadata["points"]
        ]
    term_payload["rule_tools"] = rule_tools(session.model, term, draft)
    if reached := reached_payload(session, name):
        term_payload["reached"] = reached
    if draft is not None:
        waiting = waiting_marks(session.model, term, draft, term_payload)
        term_payload["pending"].update(waiting)
    if lss:
        term_payload.update(lss_term_fields(session.model, name))
        term_payload = lss_availability(term_payload)
    term_payload["group_display"] = build_group_display(term_payload)
    return term_payload


def timeline_payload(session) -> list[dict[str, Any]]:
    """Every action in the session, oldest first, with a marker at the current position.

    The order is the session's own (``EditorSession.timeline_items``). Before
    the marker comes what Undo would take back, latest last; after it, what
    Redo would put back, in the order it would. Each action carries its id,
    its time (seconds since the epoch), its note and its status: ``"edit"``,
    ``"waiting"`` or ``"applied"``. A structural change a Refit applies, or
    that still waits for one, is a ``"pending"`` entry.
    """
    done, undone = session.timeline_items()
    notes = getattr(session, "step_notes", {})
    history_fields = _history_fields(getattr(session, "model", None))
    entries: list[dict[str, Any]] = []
    parent: str | None = None
    for position, pair in enumerate([*done, None, *undone]):
        if pair is None:
            entries.append({"kind": "marker"})
            continue
        item, status = pair
        entry = _timeline_entry(item, parent, redo=position > len(done))
        entry.update(
            id=item.step_id,
            time=float(item.created_at),
            note=notes.get(item.step_id),
            status=status,
        )
        parent = entry.get("hash", parent)
        if history_fields is not None:
            entry.update(history_fields(session.model, entry.get("term")))
        entries.append(entry)
    return entries


def pending_payload(session) -> list[dict[str, Any]]:
    """The structural changes waiting for a Refit, oldest first."""
    notes = getattr(session, "step_notes", {})
    history_fields = _history_fields(getattr(session, "model", None))
    return [
        {
            "id": step.step_id,
            "operation": step.operation,
            "term": step.term,
            "label": step.label,
            "params": _json_safe(step.params),
            "note": notes.get(step.step_id),
            "time": float(step.created_at),
            **({} if history_fields is None else history_fields(session.model, step.term)),
        }
        for step in getattr(session, "pending", ())
    ]


def _history_fields(model):
    """What names the predictor of a history entry of ``model``'s session: a SuperLSS's
    parameter, a splice's piece and predictor; None for a SuperGLM."""
    if is_splice(model):
        from superglm.editor.splice.payloads import splice_history_fields

        return splice_history_fields
    return lss_history_fields if is_lss(model) else None


def _timeline_entry(item, parent_hash: str | None, *, redo: bool) -> dict[str, Any]:
    if isinstance(item, StructuralStep):
        # A change refitted at once is the step itself, and shows its term's Python.
        own = [c.params.get("python") for c in item.changes if c.step_id == item.step_id]
        return {
            "kind": "structural",
            "operation": item.operation,
            "term": item.term,
            "label": item.label,
            **({"params": {"python": own[0]}} if own else {}),
            "redo": redo,
        }
    if isinstance(item, PendingStep):
        return {
            "kind": "pending",
            "operation": item.operation,
            "term": item.term,
            "label": item.label,
            "params": _json_safe(item.params),
            "redo": redo,
        }
    # The hash chains through the edits in timeline order, so it names an edit
    # by its place in the session and survives its moves across the marker.
    return {
        "kind": "edit",
        "operation": str(item.operation),
        "term": str(item.term),
        "label": item.label,
        "n_points": int(np.asarray(item.indices, dtype=np.intp).size),
        "params": _json_safe(item.params),
        "hash": _record_hash(item, parent_hash),
        "redo": redo,
    }


def _draft(session, name: str):
    """``name``'s spec as its waiting changes leave it, or None while none waits."""
    waiting = [step for step in getattr(session, "pending", ()) if step.term == name]
    return waiting[-1].draft_spec if waiting else None


def _pending_term_payload(session, name: str) -> dict[str, Any]:
    """What the term's waiting changes would put in force; None or empty where they change nothing.

    ``groups`` is the draft's whole grouping once a waiting collapse or
    ungroup touches the term; ``ranges`` are the shaped ranges the draft adds
    or changes; ``reference`` is the level or group the draft pins in place of
    the fitted reference; ``specials`` are the draft's special levels once a
    waiting step takes levels off the curve or puts them back; ``knots`` are
    the knots a waiting knot change places (``superglm.editor.knots.pending_knots``);
    ``basis`` is the draft's ``{kind, select}`` while it differs from the one in
    force (``superglm.editor.basis.pending_basis``). A waiting rules change adds ``marks`` and
    ``points`` (``superglm.editor.lss.rules.waiting_marks``).
    """
    waiting = [step for step in getattr(session, "pending", ()) if step.term == name]
    if not waiting:
        return {
            "groups": None,
            "ranges": [],
            "reference": None,
            "specials": None,
            "knots": None,
            "basis": None,
        }
    draft, fitted = waiting[-1].draft_spec, session.model._specs[name]
    regrouped = any(step.operation in {"collapse", "ungroup"} for step in waiting)
    respecified = any(step.operation in {"special", "on_curve"} for step in waiting)
    return {
        "groups": _draft_groups(draft) if regrouped else None,
        "ranges": waiting_ranges(draft, fitted),
        "reference": _waiting_reference(draft, fitted),
        "specials": [str(level) for level in draft._special_display] if respecified else None,
        "knots": pending_knots(session, name),
        "basis": pending_basis(session, name),
    }


def _draft_groups(draft) -> dict[str, list[str]]:
    grouping = getattr(draft, "_grouping", None)
    if grouping is None:
        return {}
    members = {
        str(label): [str(member) for member in grouping.group_to_originals.get(label, [])]
        for label in grouping.grouped_levels
    }
    return {label: levels for label, levels in members.items() if len(levels) > 1}


def _waiting_reference(draft, fitted) -> str | None:
    """The level or group a draft pins in place of the fitted reference, or None."""
    if not isinstance(draft, Categorical | OrderedCategorical):
        return None
    base = str(draft.base)
    if not base_names_level(draft) or base == str(getattr(fitted, "_base_level", "")):
        return None
    return base


def undo_redo_payload(session) -> dict[str, str | None]:
    """What Undo and Redo would take next, for their popovers; None leaves one disabled."""
    undo, redo = session.undo_target(), session.redo_target()
    return {
        "undo": None if undo is None else undo.label,
        "redo": None if redo is None else redo.label,
    }


def _record_hash(record, parent_hash: str | None) -> str:
    data = {
        "parent": parent_hash,
        "term": str(record.term),
        "operation": str(record.operation),
        "indices": np.asarray(record.indices, dtype=np.intp).tolist(),
        "before": np.round(np.asarray(record.before, dtype=np.float64), 12).tolist(),
        "after": np.round(np.asarray(record.after, dtype=np.float64), 12).tolist(),
        "params": _json_safe(record.params),
    }
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:7]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(value[key]) for key in sorted(value)}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, int | str | bool) or value is None:
        return value
    return str(value)


def _previous_y(session, name: str, term, display: DisplayTransform) -> list[float] | None:
    for record in reversed(getattr(session, "history", [])):
        if record.term != name:
            continue
        previous = np.asarray(term.edited_log_effect, dtype=np.float64).copy()
        previous[np.asarray(record.indices, dtype=np.intp)] = np.asarray(
            record.before, dtype=np.float64
        )
        return [float(v) for v in display.to_display(previous)]
    return None


def _level_order_changed(session, name: str) -> bool:
    checker = getattr(session, "level_order_changed", None)
    return bool(checker(name)) if checker is not None else False


def _level_groups(session, name: str, term) -> list[dict[str, Any]]:
    if term.levels is None:
        return []
    spec = getattr(session.model, "_specs", {}).get(name)
    grouping = getattr(spec, "_grouping", None)
    if grouping is None:
        return []
    level_to_index = {str(level): i for i, level in enumerate(term.levels)}
    groups = []
    for label in grouping.grouped_levels:
        levels = [str(level) for level in grouping.group_to_originals.get(label, [])]
        indices = [level_to_index[level] for level in levels if level in level_to_index]
        if len(indices) < 2:
            continue
        groups.append(
            {
                "label": str(label),
                "indices": indices,
                "levels": [levels[i] for i, level in enumerate(levels) if level in level_to_index],
            }
        )
    return groups


def _reference_log_effect(session, name: str, term) -> np.ndarray:
    reference_model = getattr(session, "reference_model", session.model)
    if reference_model is session.model:
        return np.asarray(term.original_log_effect, dtype=np.float64)
    try:
        ti = reference_model.term_inference(
            name,
            with_se=False,
            n_points=term.metadata.get("n_points", session.n_points),
            centering=session.centering,
        )
    except Exception:
        return np.asarray(term.original_log_effect, dtype=np.float64)
    reference = term_from_inference(ti)
    values = np.asarray(reference.original_log_effect, dtype=np.float64)
    if term.levels is not None and reference.levels is not None:
        by_level = {level: float(values[i]) for i, level in enumerate(reference.levels)}
        current = _reference_payload(session, name) if session.centering == "native" else None
        # A native curve is zero at its own reference, so express the opened
        # model's curve against the CURRENT one; a mean-centred curve needs no
        # anchor. A reference that is a new group label has no value in the
        # opened model.
        anchor = by_level.get(current["level"], 0.0) if current else 0.0
        return np.array(
            [
                by_level[level] - anchor if level in by_level else term.original_log_effect[i]
                for i, level in enumerate(term.levels)
            ]
        )
    if term.x is not None and reference.x is not None and values.size != term.size:
        return np.interp(
            np.asarray(term.x, dtype=np.float64),
            np.asarray(reference.x, dtype=np.float64),
            values,
        )
    if values.size == term.size:
        return values
    return np.asarray(term.original_log_effect, dtype=np.float64)


def _reference_payload(session, name: str) -> dict[str, str] | None:
    """The term's reference level and how it was chosen; None without levels."""
    spec = session.model._specs[name]
    level = getattr(spec, "_base_level", None)
    if level is None or level == "":
        return None
    if getattr(spec, KEPT_REFERENCE_ATTRIBUTE, False):
        policy = "kept"
    else:
        policy = "pinned" if base_names_level(spec) else spec.base
    return {"level": str(level), "policy": policy}


def _term_weights(term) -> list[float]:
    if term.weights is None:
        return [1.0] * term.size
    return [float(v) for v in np.asarray(term.weights, dtype=np.float64)]


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _ci_payload(
    term, edit_delta: np.ndarray, display: DisplayTransform
) -> tuple[list[float | None] | None, list[float | None] | None]:
    # CI bands come from the reference fit. After a manual edit, shift the band
    # by the edit delta for visual reference only; summaries suppress edited
    # inference separately.
    if term.ci_lower_log_effect is None or term.ci_upper_log_effect is None:
        return None, None
    ci_lower = np.asarray(term.ci_lower_log_effect, dtype=np.float64) + edit_delta
    ci_upper = np.asarray(term.ci_upper_log_effect, dtype=np.float64) + edit_delta
    # A display that falls as the effect rises (1/theta) swaps the ends. A
    # relativity's ends are held where its exponential is finite; an added
    # amount that is not finite has no band to draw.
    shown = display.to_bounded_display(ci_lower), display.to_bounded_display(ci_upper)
    finite = np.isfinite(shown[0]) & np.isfinite(shown[1])
    if np.all(finite):
        return [float(v) for v in np.minimum(*shown)], [float(v) for v in np.maximum(*shown)]
    if term.levels is None or not np.any(finite):
        return None, None
    # A level with no interval (a separated level's is blank) draws no whisker; the
    # other levels keep theirs.
    with np.errstate(invalid="ignore"):
        lower, upper = np.minimum(*shown), np.maximum(*shown)
    return (
        [float(v) if ok else None for v, ok in zip(lower, finite, strict=True)],
        [float(v) if ok else None for v, ok in zip(upper, finite, strict=True)],
    )


def _x_domain(x_values: list[float], *, pad_discrete: bool = False) -> list[float]:
    if not x_values:
        return [0.0, 1.0]
    x_min = min(x_values)
    x_max = max(x_values)
    if abs(x_max - x_min) > 1e-15 and not pad_discrete:
        return [float(x_min), float(x_max)]
    if len(x_values) > 1:
        sorted_x = sorted(x_values)
        positive_spacings = [
            abs(sorted_x[i + 1] - sorted_x[i])
            for i in range(len(sorted_x) - 1)
            if abs(sorted_x[i + 1] - sorted_x[i]) > 1e-15
        ]
        if positive_spacings:
            pad = min(positive_spacings) * 0.5
        else:
            pad = max(abs(float(x_min)) * 0.1, 0.5)
    else:
        pad = max(abs(float(x_min)) * 0.1, 0.5)
    return [float(x_min - pad), float(x_max + pad)]


def _controls_payload(
    session,
    name: str,
    term,
    n_handles: int | None,
    display: DisplayTransform,
) -> dict[str, Any] | None:
    if str(term.metadata.get("term_type", term.kind)) not in CONTROL_HANDLE_TERM_TYPES:
        return None
    if term.x is None or term.levels is not None:
        return None
    try:
        controls = session.control_points(name, n_handles=n_handles)
    except TypeError:
        return None
    return _control_payload(controls, display)


def _control_payload(controls: dict[str, Any], display: DisplayTransform) -> dict[str, Any]:
    payload = {
        "x": [float(v) for v in controls["x"]],
        "y": [float(v) for v in display.to_display(controls["log_effect"])],
        "log_effect": [float(v) for v in controls["log_effect"]],
        "basis_index": [int(v) for v in controls["basis_index"]],
        "count": int(len(controls["x"])),
        "min_count": int(controls["min_handles"]),
        "max_count": int(controls["max_handles"]),
    }
    if "basis" in controls:
        basis = np.asarray(controls["basis"], dtype=np.float64)
        payload["basis"] = [[float(v) for v in row] for row in basis]
    if "build_basis" in controls:
        build_basis = np.asarray(controls["build_basis"], dtype=np.float64)
        payload["build_basis"] = [[float(v) for v in row] for row in build_basis]
        payload["build_log_effect"] = [
            float(v) for v in np.asarray(controls["build_log_effect"], dtype=np.float64)
        ]
    if "grid_x" in controls:
        payload["grid_x"] = [float(v) for v in controls["grid_x"]]
    return payload


def _ordered_spline_payloads(
    session, name: str, term, n_handles: int | None, display: DisplayTransform
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """``(controls, spline_view)`` for an ordered term with a spline basis.

    ``(None, None)`` for every other term, and no controls with a
    ``spline_view`` that carries the reason when the handles are off.  The
    geometry and the coefficients are worked out once for both.
    """
    geometry = session.ordered_spline(name)
    if geometry is None:
        return None, None
    if not isinstance(geometry, OrderedSplineGeometry):
        return None, {
            "available": False,
            "reason": geometry,
            "x": None,
            "y": None,
            "original_y": None,
            "level_indices": None,
            "fits_levels": False,
        }
    coefficients = session.ordered_spline_coefficients(name, geometry)
    controls = ordered_control_points(geometry, coefficients, n_handles=n_handles)
    # The fitted curve is the opened model's only while no structural step has
    # replaced it; after one, the chart joins the original levels instead.
    in_force_is_original = getattr(session, "reference_model", session.model) is session.model
    original = geometry.grid_basis @ geometry.fitted if in_force_is_original else None
    return _control_payload(controls, display), {
        "available": True,
        "reason": None,
        "x": [float(v) for v in geometry.grid_x],
        "y": [float(v) for v in display.to_display(geometry.grid_basis @ coefficients)],
        "original_y": None
        if original is None
        else [float(v) for v in display.to_display(original)],
        "level_indices": geometry.level_index.astype(int).tolist(),
        "fits_levels": spline_fits_levels(geometry, coefficients, term.edited_log_effect),
    }


def _handle_indices(term) -> np.ndarray:
    # Large spline grids stay interactive by drawing/editing a representative
    # subset of point markers while the full curve is still rendered.
    if term.levels is not None or term.size <= _MAX_INTERACTIVE_HANDLES:
        return np.arange(term.size, dtype=np.intp)
    return np.unique(np.linspace(0, term.size - 1, _MAX_INTERACTIVE_HANDLES, dtype=np.intp)).astype(
        np.intp
    )


def _exposure_payload(term, x_values: list[float], weights: list[float]) -> dict[str, Any]:
    # Discrete terms use bars; continuous terms use a smoothed density so the
    # exposure layer reads as a distribution instead of thousands of columns.
    w = _positive_weights(term, weights)
    if term.levels is not None or term.size <= 2:
        return {
            "kind": "bars",
            "x": [float(v) for v in x_values],
            "y": [float(v) for v in w],
            "label": "exposure",
        }
    if "points" in term.metadata:
        # The grid is finer at a jump or a kink, so the exposure is read on an even one.
        edges, even = grid_edges(term.x), np.linspace(term.x[0], term.x[-1], w.size)
        w = np.diff(np.interp(grid_edges(even), edges, np.append(0.0, np.cumsum(w))))
        x_values = even.tolist()
    closed = "period" in (term.metadata.get("spline") or {})
    return {
        "kind": "density",
        "x": [float(v) for v in x_values],
        "y": [float(v) for v in _smoothed_exposure_density(w, closed)],
        "label": "exposure",
    }


def _positive_weights(term, weights: list[float]) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.size != term.size or not np.any(w > 0):
        return np.ones(term.size, dtype=np.float64)
    return w


def _smoothed_exposure_density(weights: np.ndarray, closed: bool = False) -> np.ndarray:
    """Smooth grid ``weights`` with a Gaussian kernel, wrapping round the circle when ``closed`` is True."""
    weights = np.asarray(weights, dtype=np.float64)
    if weights.size < 3:
        return weights.copy()
    if closed:
        weights = np.append(weights[0] + weights[-1], weights[1:-1])
    sigma = max(weights.size / 55.0, 1.25)
    radius = int(max(3, np.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= np.sum(kernel)
    padded = np.pad(weights, (radius, radius), mode="wrap" if closed else "edge")
    smooth = np.convolve(padded, kernel, mode="valid")
    return np.append(smooth, smooth[0]) if closed else smooth


def _impact_payload(
    term,
    weights: list[float],
    selection: np.ndarray,
    reference_log_effect: np.ndarray,
    display: DisplayTransform,
) -> dict[str, float]:
    w = _positive_weights(term, weights)
    reference = np.asarray(reference_log_effect, dtype=np.float64)
    if reference.shape != term.edited_log_effect.shape:
        reference = np.asarray(term.original_log_effect, dtype=np.float64)
    delta = np.asarray(term.edited_log_effect - reference, dtype=np.float64)
    total = float(np.sum(w))
    selected = np.zeros(term.size, dtype=bool)
    if selection.size:
        selected[np.asarray(selection, dtype=np.intp)] = True
    impact = {
        "total_weight": total,
        "weighted_mean_link_delta": float(np.average(delta, weights=w)),
        "weighted_mean_relativity": float(np.average(display.to_display(delta), weights=w)),
        "max_abs_link_delta": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "selected_weight_share": float(np.sum(w[selected]) / total) if total > 0 else 0.0,
    }
    if display.kind == "additive":
        # The mean amount the edits add, in the curve's own units; no relativity exists.
        impact["weighted_mean_display"] = impact["weighted_mean_relativity"]
    return impact
