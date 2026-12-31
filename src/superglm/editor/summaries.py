"""Summary payloads for the editor side panel."""

from __future__ import annotations

from typing import Any

import numpy as np

from superglm.editor.display import display_for
from superglm.editor.terms import native_log_effect_values
from superglm.inference.summary import editor_shape_notes, information_notes
from superglm.inference.summary_levels import validate_level_display
from superglm.model.fit_state import edited_statistics_fallback_note, edited_statistics_unavailable


def summary_payload(
    widget,
    source: str,
    *,
    model_override=None,
    offset_terms_override: list[str] | None = None,
    offset_labels_override: list[dict[str, Any]] | None = None,
    level_display: str = "expanded",
) -> dict[str, Any]:
    level_display = validate_level_display(level_display)
    # The editor has one working lane: the in-force editable model. The
    # immutable original remains available as a reference payload for plots,
    # deltas, and explicit audit calls.
    if source == "selected":
        source = "in_force"
    if source in {"edited", "collapse"}:
        source = "in_force"
    source = source if source in {"original", "in_force", "refit"} else "in_force"
    if source == "original":
        model = widget.session.reference_model if model_override is None else model_override
        label = "Original"
        offset_terms: list[str] = []
        offset_labels: list[dict[str, Any]] = []
    elif source == "in_force":
        model = _in_force_summary_model(widget.session, model_override=model_override)
        label = "In-force edit model"
        offset_terms = []
        offset_labels = []
    else:
        model = widget._offset_refit_model if model_override is None else model_override
        label = "Fixed-offset refit"
        offset_terms = (
            list(widget._offset_refit_terms)
            if offset_terms_override is None
            else list(offset_terms_override)
        )
        offset_labels = (
            list(widget._offset_refit_labels)
            if offset_labels_override is None
            else list(offset_labels_override)
        )
        if model is None:
            return {
                "available": False,
                "source": "refit",
                "label": label,
                "level_display": level_display,
                "error": "No fixed-offset refit has been run for the current edits.",
            }

    if model is None or getattr(model, "_result", None) is None:
        return {
            "available": False,
            "source": source,
            "label": label,
            "level_display": level_display,
            "error": "No fitted model is available.",
        }

    statistics_reason = edited_statistics_unavailable(model)
    if statistics_reason is not None or getattr(model, "_fit_stats", False) is None:
        return {
            "available": False,
            "source": source,
            "label": label,
            "level_display": level_display,
            "deviance": None,
            "error": statistics_reason or "This model has no fit statistics.",
            **({"notice": statistics_reason} if source == "in_force" and statistics_reason else {}),
        }

    summary = model.summary(level_display=level_display)
    compact = _compact_summary_payload(summary, source, offset_terms, offset_labels)
    notes = [_summary_note(source), *editor_shape_notes(summary._info)]
    notes.extend(note for _, note in information_notes(summary._info))
    fallback = edited_statistics_fallback_note(model)
    if fallback:
        notes.insert(0, fallback)
    return {
        "available": True,
        "source": source,
        "label": label,
        "level_display": level_display,
        "html": summary._repr_html_(),
        "compact": compact,
        "offset_terms": offset_terms,
        "offset_labels": offset_labels,
        "note": " ".join(notes),
        # The share of the edit the refit undid, kept with the refit (``widget._refit_share``).
        **(
            {"refit_undo": getattr(widget, "_offset_refit_undo", None)} if source == "refit" else {}
        ),
    }


def _in_force_summary_model(session, *, model_override=None):
    if model_override is not None:
        return model_override
    request = session.capture_materialization_request()
    return session.model if request is None else session._materialize_current_statistics(request)


def offset_label_payload(session, terms: list[str]) -> list[dict[str, Any]]:
    """Each edited term's fixed offset, shown as its curve is (``display_for``).

    Edited offset terms are absent from the refit coefficient table, so their
    values are listed here: a relativity term's as its log offset and the
    relativity, an additive term's as the amount it adds to the linear predictor.
    """
    labels: list[dict[str, Any]] = []
    held = session._held_terms(terms)
    for name in terms:
        term = held[name]
        additive = display_for(session.model, name).kind == "additive"
        values, omitted = _offset_values(term, additive=additive)
        labels.append(
            {
                "term": name,
                "kind": term.kind,
                "scale": "edited added amount" if additive else "log edited relativity",
                "values": values,
                "omitted": omitted,
            }
        )
    return labels


def _shown(value: float, *, additive: bool) -> dict[str, float]:
    if additive:
        return {"effect": float(value)}
    return {"log_offset": float(value), "relativity": float(np.exp(value))}


def _offset_values(term, *, additive: bool) -> tuple[list[dict[str, Any]], int]:
    log_effect = native_log_effect_values(term)
    if term.levels is not None:
        return [
            {"label": str(label), **_shown(value, additive=additive)}
            for label, value in zip(term.levels, log_effect, strict=False)
        ], 0

    if term.x is not None:
        x = np.asarray(term.x, dtype=np.float64).ravel()
        if x.size > 80:
            idx = np.unique(np.linspace(0, x.size - 1, 80, dtype=np.intp))
        else:
            idx = np.arange(x.size, dtype=np.intp)
        return [{"x": float(x[i]), **_shown(log_effect[i], additive=additive)} for i in idx], int(
            x.size - idx.size
        )

    return [
        {"index": int(i), **_shown(value, additive=additive)} for i, value in enumerate(log_effect)
    ], 0


def _compact_summary_payload(
    summary,
    source: str,
    offset_terms: list[str],
    offset_labels: list[dict[str, Any]],
) -> dict[str, Any]:
    # The browser renders this typed payload instead of scraping the notebook
    # HTML. The raw HTML remains available behind the "Full summary" disclosure.
    info = getattr(summary, "_info", {})
    display_rows = getattr(summary, "_display_rows", getattr(summary, "_coef_rows", []))
    rows = [_compact_summary_row(row) for row in display_rows]
    level_groups = getattr(summary, "_level_groups", ())
    return {
        "source": source,
        "level_display": getattr(summary, "_level_display", "expanded"),
        "has_level_groups": bool(level_groups),
        "level_groups": [
            {
                "feature": item.feature,
                "group_id": item.group_id,
                "members": list(item.members),
            }
            for item in level_groups
        ],
        "model": {
            "family": _compact_scalar(info.get("family")),
            "link": _compact_scalar(info.get("link")),
            "method": _display_method(info.get("method", "ML")),
            "penalty": _compact_scalar(info.get("penalty")),
            "n_obs": _compact_scalar(info.get("n_obs")),
            "effective_df": _compact_scalar(info.get("effective_df")),
            "aic_df": _compact_scalar(info.get("aic_df")),
            "deviance": _compact_scalar(info.get("deviance")),
            "aic": _compact_scalar(info.get("aic")),
            "bic": _compact_scalar(info.get("bic")),
            "log_likelihood": _compact_scalar(info.get("log_likelihood")),
            "tweedie_p": _compact_scalar(info.get("tweedie_p")),
            "tweedie_p_ci": _compact_profile_ci(info.get("tweedie_p_ci")),
            "tweedie_p_ci_status": _compact_scalar(info.get("tweedie_p_ci_status")),
            "nb_theta": _compact_scalar(info.get("nb_theta")),
            "nb_theta_ci": _compact_profile_ci(info.get("nb_theta_ci")),
            "nb_theta_ci_status": _compact_scalar(info.get("nb_theta_ci_status")),
        },
        "rows": rows,
        "offset_terms": offset_terms,
        "offset_labels": offset_labels,
    }


def _compact_summary_row(row) -> dict[str, Any]:
    # Spline rows are group-level Wald tests, not coefficient rows. They get a
    # p-value/significance class but no coefficient SE cell.
    is_reference = bool(getattr(row, "is_reference", False))
    p_value = None if is_reference else _finite_float(row.wald_p if row.is_spline else row.p)
    stat = None if is_reference else _finite_float(row.wald_chi2 if row.is_spline else row.z)
    return {
        "name": str(row.name),
        "group": str(row.group or ""),
        "level_group": str(getattr(row, "level_group", "") or ""),
        # Kind comes from `subgroup_type`: `is_spline` only marks a group-level
        # Wald row, and would mislabel a piecewise term as a smooth.
        "kind": (
            "reference"
            if is_reference
            else ("piecewise" if row.subgroup_type == "piecewise" else "spline")
            if row.is_spline
            else "coef"
        ),
        "coef": _finite_float(row.coef),
        "se": None if row.is_spline or is_reference else _finite_float(row.se),
        "se_label": "ref" if is_reference else ("curve" if row.is_spline else ""),
        "stat": stat,
        "stat_label": (
            ""
            if is_reference
            else (
                "chi2"
                if row.is_spline
                else (("t" if row.student else "z") if stat is not None else "")
            )
        ),
        "p_value": p_value,
        "sig_code": _summary_sig_code(p_value),
        "sig_class": "sig-reference" if is_reference else _summary_sig_class(p_value),
        "advisory_code": _summary_advisory_code(row),
        "advisory_kind": _summary_advisory_kind(row, bool(row.quasi_separated)),
        "quasi_separated": bool(row.quasi_separated),
        "active": bool(row.active),
        "n_params": int(row.n_params or 0),
        "ref_df": _finite_float(row.ref_df),
        "edf": None if is_reference else _row_edf(row),
    }


def _compact_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, int | str | bool):
        return value
    return str(value)


def _compact_profile_ci(value: Any) -> list[Any] | None:
    if not isinstance(value, tuple | list) or len(value) < 2:
        return None
    return [_compact_scalar(value[0]), _compact_scalar(value[1])]


def _display_method(value: Any) -> str:
    method = str(_compact_scalar(value) or "")
    return "MLE" if method == "ML" else method


def _row_edf(row) -> float | None:
    edf = _finite_float(row.edf)
    if edf is not None:
        return edf
    if str(row.name) == "Intercept":
        return 1.0
    return None


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _summary_sig_code(p_value: float | None) -> str:
    """The p-value's own significance code.

    The low-credibility advisory never reads the p-value, so it travels in its
    own column and does not replace this code.
    """
    if p_value is None:
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.1:
        return "."
    return ""


def _summary_advisory_code(row) -> str:
    """The advisory marker, matching the console's ``LC`` column: ``SEP`` or ``?``."""
    if getattr(row, "separated", False):
        return "SEP"
    return "?" if row.quasi_separated else ""


def _summary_advisory_kind(row, quasi_separated: bool) -> str:
    """Which trigger fired on this row: a separated level, or one of the two advisories.

    A separated level or cell has no finite estimate. A thin level is short of experience; an outsized standard error can be a
    predictor on a much smaller scale with the whole sample behind it, so the
    tooltip differs. Read off ``advisory_trigger``, recorded where the flag is
    set: ``_display_rows`` strips per-level diagnostics from all but the first
    member of a grouped level, so ``level_n_obs`` cannot be re-derived here.
    """
    if getattr(row, "separated", False):
        return "separated"
    if not quasi_separated:
        return ""
    # Read directly, not through a defaulting ``getattr``, which would fail open
    # and label every flagged row thin. An unrecognised value gets "unknown".
    kind = str(row.advisory_trigger or "")
    return kind if kind in {"thin_level", "outsized_se"} else "unknown"


def _summary_sig_class(p_value: float | None) -> str:
    if p_value is None:
        return "sig-unknown"
    if p_value < 0.001:
        return "sig-strong"
    if p_value < 0.01:
        return "sig-medium"
    if p_value < 0.05:
        return "sig-standard"
    if p_value < 0.1:
        return "sig-weak"
    return "sig-none"


def _summary_note(source: str) -> str:
    if source == "in_force":
        return (
            "The model as it stands now. Where you moved a curve by hand, standard errors "
            "still describe the fit before the move; a refit brings them up to date."
        )
    if source == "edited":
        return "Where you moved a curve by hand, standard errors still describe the fit before the move."
    if source == "refit":
        return (
            "Edited terms are fixed as offset factors on the link scale; "
            "intervals are conditional for the remaining fitted terms."
        )
    if source == "collapse":
        return (
            "Selected categorical levels were collapsed in the feature definition; "
            "the full model was refit, so summary inference is for the collapsed model."
        )
    return "Original fitted model summary."
