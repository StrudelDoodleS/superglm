"""What a splice session does not offer yet, each tool with the sentence that says so.

A splice's pieces are fitted together, so every change that refits one is a refit of the
splice, which the editor brings with a later stage. Until then the session refuses those tools
(``SpliceSession``'s ``refuse`` routes) and the page hides them, in these same words.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

STRUCTURAL = "Changes that refit are not offered for a splice yet."
_JOBLIB = "Export a splice as joblib; it keeps its history."
_FINAL_FIT = "A final fit is not offered for a splice yet."

#: Each tool a splice session does not offer, with its sentence: the session's tools first
#: (stage 5b plan §6.1), then a term's.
SPLICE_UNAVAILABLE: Mapping[str, str] = MappingProxyType(
    {
        "refit": STRUCTURAL,
        "final_fit": _FINAL_FIT,
        "structural": STRUCTURAL,
        "metrics": "Compare splice fits in Validation, under Assess.",
        "refit_offset": "Refitting with an edited offset is not offered for a splice.",
        "profile_distribution": (
            "A splice fits its parts' distribution parameters in the fit itself."
        ),
        "export_structure": _JOBLIB,
        "export_python": "A splice is not written as Python yet. " + _JOBLIB,
        "export_xlsx": _JOBLIB,
        "export_final": _FINAL_FIT,
        "export_report": (
            "A splice has no report of its own. In Python, call report() on splice.body_, "
            "splice.tail_ or (in the split method) splice.exceedance_."
        ),
        "save_session": "Session files hold SuperGLM models. Export the edited splice as joblib.",
        "rating_table": "A table of factors is not offered for a splice.",
        "special": STRUCTURAL,
        "free_levels": STRUCTURAL,
        "unsmoothed": STRUCTURAL,
        "unseen": STRUCTURAL,
    }
)

#: The tools tied to one term, listed on each splice term's payload.
TERM_TOOLS = ("special", "free_levels", "unsmoothed", "unseen")
#: The tools of the whole session, listed on a splice session's editor state.
SESSION_TOOLS = tuple(tool for tool in SPLICE_UNAVAILABLE if tool not in TERM_TOOLS)


def splice_availability(session: Any = None) -> dict[str, str]:
    """The reason for each tool of the whole session that is off, for a splice's editor state.

    Every one is off for any splice, so the session is not read; the argument keeps the
    SuperLSS signature (``lss.availability.session_availability``).
    """
    return {tool: SPLICE_UNAVAILABLE[tool] for tool in SESSION_TOOLS}


def term_availability() -> dict[str, str]:
    """The reason for each term tool that is off, for a splice term's payload."""
    return {tool: SPLICE_UNAVAILABLE[tool] for tool in TERM_TOOLS}


def splice_unavailable_evidence(tool: str, **fields: Any) -> dict[str, Any]:
    """The calm payload an evidence route answers for a tool a splice does not offer.

    ``fields`` (the revision, request sequence and source) are echoed so the page files the
    answer like any other; ``error`` is the tool's sentence.
    """
    return {"available": False, **fields, "error": SPLICE_UNAVAILABLE[tool]}


__all__ = [
    "SESSION_TOOLS",
    "SPLICE_UNAVAILABLE",
    "STRUCTURAL",
    "TERM_TOOLS",
    "splice_availability",
    "splice_unavailable_evidence",
    "term_availability",
]
