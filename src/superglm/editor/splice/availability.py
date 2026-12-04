"""What a splice session does not offer yet, each tool with the sentence that says so.

A splice's pieces are fitted together, so every change that refits one is a refit of the
splice, which the editor brings with a later stage. Until then the session refuses those tools
(``SpliceSession``'s ``refuse`` routes) and the page hides them, in these same words.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

STRUCTURAL = "Changes that refit are not offered for a splice yet."
_JOBLIB = "Export a splice as joblib; it keeps its history."
_FINAL_FIT = "A final fit is not offered for a splice yet."

#: Each tool a splice session does not offer, with its sentence: the session's tools first
#: (stage 5b plan §6.1), then a term's.
SPLICE_UNAVAILABLE: Mapping[str, str] = MappingProxyType(
    {
        "refit": STRUCTURAL,
        "final_fit": _FINAL_FIT,
        "cv": "Cross-validation is not offered for a splice yet.",
        "structural": STRUCTURAL,
        "metrics": "Compare splice fits in Validation, under Assess.",
        "refit_offset": "Refitting with an edited offset is not offered for a splice.",
        "profile_distribution": (
            "A splice fits its pieces' distribution parameters in the fit itself."
        ),
        "export_structure": _JOBLIB,
        "export_xlsx": _JOBLIB,
        "export_final": _FINAL_FIT,
        "save_session": "Session files hold SuperGLM models. Export the edited splice as joblib.",
        "rating_table": "A table of factors is not offered for a splice.",
        "special": STRUCTURAL,
        "free_levels": STRUCTURAL,
        "unsmoothed": STRUCTURAL,
        "unseen": STRUCTURAL,
    }
)

__all__ = ["SPLICE_UNAVAILABLE", "STRUCTURAL"]
