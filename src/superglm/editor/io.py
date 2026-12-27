"""Serialization helpers for editor sessions and JSON APIs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from superglm.editor._types import EditableTerm, EditRecord


def term_to_payload(term: EditableTerm) -> dict[str, Any]:
    return {
        "name": term.name,
        "kind": term.kind,
        "x": None if term.x is None else term.x.tolist(),
        "levels": term.levels,
        "original_log_effect": term.original_log_effect.tolist(),
        "edited_log_effect": term.edited_log_effect.tolist(),
        "weights": None if term.weights is None else term.weights.tolist(),
        "ci_lower_log_effect": (
            None if term.ci_lower_log_effect is None else term.ci_lower_log_effect.tolist()
        ),
        "ci_upper_log_effect": (
            None if term.ci_upper_log_effect is None else term.ci_upper_log_effect.tolist()
        ),
        "metadata": term.metadata,
    }


def term_from_payload(payload: dict[str, Any]) -> EditableTerm:
    """Rebuild an :class:`EditableTerm` from a dict written by :func:`term_to_payload`."""
    arrays = {
        key: None if payload[key] is None else np.asarray(payload[key], dtype=np.float64)
        for key in payload.keys() - {"name", "kind", "levels", "metadata"}
    }
    return EditableTerm(
        name=payload["name"],
        kind=payload["kind"],
        levels=payload["levels"] and list(payload["levels"]),
        metadata=dict(payload["metadata"]),
        **arrays,
    )


def record_to_payload(record: EditRecord) -> dict[str, Any]:
    return {
        "term": record.term,
        "operation": record.operation,
        "indices": record.indices.astype(int).tolist(),
        "before": record.before.tolist(),
        "after": record.after.tolist(),
        "params": record.params,
    }


def record_from_payload(payload: dict[str, Any], level: float = 0.0) -> EditRecord:
    """Reconstruct an ``EditRecord`` from a saved payload, shifting its curve values by ``level``."""
    return EditRecord(
        term=str(payload["term"]),
        operation=str(payload["operation"]),
        indices=np.asarray(payload["indices"], dtype=np.intp),
        before=np.asarray(payload["before"], dtype=np.float64) + level,
        after=np.asarray(payload["after"], dtype=np.float64) + level,
        params=dict(payload.get("params", {})),
    )


def validate_loaded_term(term: EditableTerm, payload: dict[str, Any]) -> float:
    """Validate a saved term payload against ``term`` and return any constant baseline shift.

    Returns ``0.0`` when the saved baseline matches directly, or the constant shift
    for a continuous curve saved under an older intercept convention; raises
    ``ValueError`` on any shape, level, grid or baseline-shape mismatch.
    """
    # Loaded artifacts are only valid against the same term shape/levels/grid.
    # Reject mismatches before mutating the fresh session.
    if term.kind != payload["kind"]:
        raise ValueError(
            f"Loaded term {term.name!r} has kind {payload['kind']!r}, "
            f"but model exposes {term.kind!r}."
        )
    edited = np.asarray(payload["edited_log_effect"], dtype=np.float64)
    if edited.shape != term.edited_log_effect.shape:
        raise ValueError(
            f"Loaded term {term.name!r} has shape {edited.shape}, "
            f"but model exposes {term.edited_log_effect.shape}."
        )
    original = np.asarray(payload.get("original_log_effect"), dtype=np.float64)
    shown, level = term.original_log_effect, 0.0
    if original.shape == shown.shape and term.x is not None:
        gap = shown - original
        level = float(np.mean(gap)) if np.max(np.abs(gap)) > 1e-8 else 0.0
    if original.shape != shown.shape or not np.allclose(
        original + level,
        shown,
        rtol=1e-8,
        atol=1e-10,
    ):
        raise ValueError(f"Loaded baseline for term {term.name!r} does not match the fitted model.")
    for key in ("ci_lower_log_effect", "ci_upper_log_effect"):
        if payload.get(key) is None:
            continue
        ci = np.asarray(payload[key], dtype=np.float64)
        if ci.shape != term.edited_log_effect.shape:
            raise ValueError(f"Loaded {key} for term {term.name!r} does not match the model.")
    if term.levels is not None and list(payload.get("levels") or []) != term.levels:
        raise ValueError(f"Loaded levels for term {term.name!r} do not match the model.")
    if term.x is not None:
        loaded_x = np.asarray(payload.get("x"), dtype=np.float64)
        if loaded_x.shape != term.x.shape or not np.allclose(loaded_x, term.x):
            raise ValueError(f"Loaded x grid for term {term.name!r} does not match the model.")
    return level


#: Exact built-in types that ``json.dumps`` writes without conversion.
_PLAIN = frozenset({str, int, bool, type(None)})


def jsonable(value):
    # Shared conversion for session artifacts and HTTP JSON responses.
    # State replies are mostly plain numbers and strings, so check exact built-ins first.
    kind = type(value)
    if kind is float:
        return value if math.isfinite(value) else None
    if kind in _PLAIN:
        return value
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    return value
