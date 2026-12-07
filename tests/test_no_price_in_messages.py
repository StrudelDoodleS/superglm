"""No message superglm shows a user calls a fitted value a price or a quote.

A fitted value, such as a pure premium, is an expected loss cost or a
prediction, never a price. Every text a running fit can show (a warning, an
exception, printed or returned text, a plot title) is a string expression in
``src/superglm`` that is not a docstring, so this reads each one and fails on
the stems ``pric`` (price, pricing, unpriced, underpriced, overpriced,
mispriced), ``quote`` and ``charged``, matched inside words and in any case.

A text is read whole: an implicit concatenation is one literal already, a ``+``
chain of literals and f-strings is joined, and an f-string reads as its
constant parts with ``{}`` for each placeholder. A string inside a placeholder
is read as a text of its own. A file is parsed only when its raw text holds a
stem, so a word split across a ``+`` or a ``%`` argument (``"Pri" + "ce"``,
``"Pri%s" % "ce"``) is not caught; that is contrived.

The senses that are allowed are the phrases in ``ALLOWED``, removed before the
stems are matched, the same wherever the text sits. Docstrings and comments are
outside the scan: they document code rather than speak to a user at run time.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SOURCE = Path(__file__).parents[1] / "src" / "superglm"
STEMS = re.compile(r"pric|quote|charged", re.IGNORECASE)
ALLOWED = re.compile(
    r"pricing models?"  # the field the package serves
    r"|price per unit of wiggle|group_pricing"  # what a penalty charges a curve or a group
    r"|charged (?:to|against)"  # a memory or rounding budget
    r"|identically_priced",  # Spread's deprecated attribute, kept for code that reads it
    re.IGNORECASE,
)


def _text(node: ast.AST) -> str | None:
    """The constant text of a string expression, or ``None`` when it is not one."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value if isinstance(part, ast.Constant) else "{}" for part in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left), _text(node.right)
        return None if left is None or right is None else left + right
    return None


def _placeholders(node: ast.AST) -> list[ast.AST]:
    """The expressions inside a text's f-string placeholders."""
    if isinstance(node, ast.JoinedStr):
        return [part.value for part in node.values if isinstance(part, ast.FormattedValue)]
    if isinstance(node, ast.BinOp):
        return _placeholders(node.left) + _placeholders(node.right)
    return []


def _hits(source: str, name: str = "<source>") -> list[str]:
    """Each text in ``source`` that uses a stem outside an allowed phrase."""
    if not STEMS.search(source):
        return []
    tree = ast.parse(source, filename=name)
    docstrings = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    hits, stack = [], [tree]
    while stack:
        node = stack.pop()
        if id(node) in docstrings:
            continue
        text = _text(node)
        if text is None:
            stack.extend(ast.iter_child_nodes(node))
            continue
        if STEMS.search(ALLOWED.sub("", text)):
            hits.append(f"{name}:{getattr(node, 'lineno', 0)}: {text!r}")
        stack.extend(_placeholders(node))
    return hits


def test_no_user_message_calls_a_fitted_value_a_price():
    hits = [
        hit
        for path in sorted(SOURCE.rglob("*.py"))
        for hit in _hits(path.read_text(encoding="utf-8"), str(path.relative_to(SOURCE.parent)))
    ]
    assert not hits, (
        "Say prediction, predicted, fitted value, estimate or level, never price, quote or "
        "charged:\n" + "\n".join(hits)
    )


@pytest.mark.parametrize(
    "message",
    [
        "Fit insurance pricing models with smooth terms.",
        "Lambda is the price per unit of wiggle.",
        "group_pricing must be 'rank' or 'spanned'.",
        "Memory charged to the budget exceeds max_memory.",
        "Rounding charged against the bound.",
    ],
)
@pytest.mark.pins_behaviour
def test_an_allowed_sense_passes_in_a_warning(message):
    """Pins the allowlist: each allowed phrase passes inside a real ``warnings.warn`` call."""
    assert _hits(f"import warnings\nwarnings.warn({message!r})\n") == []


@pytest.mark.parametrize(
    "call",
    [
        'warnings.warn("The fitted price for each level")',
        'warnings.warn("A PRICING error")',
        'warnings.warn("Unpriced rows read NaN")',
        'warnings.warn("rows are underpriced")',
        'warnings.warn("rows are overpriced")',
        'warnings.warn("the floor misprices every row")',
        'warnings.warn("These rows have no quote")',
        'warnings.warn("Each row is charged")',
        'warnings.warn(f"{n} rows" f" are priced at {mean}")',
        'warnings.warn("rows are " + f"{kind}ly " + "priced")',
        "print(f\"{'Price'}: {mean}\")",
    ],
)
@pytest.mark.pins_behaviour
def test_each_stem_fails_in_a_warning(call):
    """Pins the stems: each fails inside a message, however the message is assembled."""
    assert len(_hits(f"import warnings\n{call}\n")) == 1
