"""No message superglm shows a user calls a fitted value a price.

A fitted value, such as a pure premium, is an expected loss cost or a
prediction, never a price. Every prose string a running fit can show (a
warning, an exception, printed or returned text, a plot title) is a string
literal in ``src/superglm`` that is not a docstring, so this scans those for
"price", "priced", "prices", "pricing" and "charged". Docstrings and comments,
where "charged" can mean a memory or rounding budget and "prices" what a
penalty assigns to a group, are not scanned; identifiers such as
``group_pricing`` hold no space and are not prose.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "src" / "superglm"
WORDS = re.compile(r"\b(?:pric(?:e|ed|es|ing)|charged)\b", re.IGNORECASE)


def _prose_hits(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    docstrings = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    return [
        f"{path.relative_to(SOURCE.parent)}:{node.lineno}: {node.value!r}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
        and " " in node.value
        and WORDS.search(node.value)
    ]


def test_no_user_message_calls_a_fitted_value_a_price():
    hits = [hit for path in sorted(SOURCE.rglob("*.py")) for hit in _prose_hits(path)]
    assert not hits, (
        "Say prediction, predicted, fitted value, estimate or level, never price, priced, "
        "pricing or charged:\n" + "\n".join(hits)
    )
