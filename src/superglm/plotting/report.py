"""Self-contained HTML rendering for :class:`superglm.Report`: ``page_one``, ``page``, ``pictures``."""

from __future__ import annotations

import base64
import html
import io
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from superglm.inference.explanation import Explanation
from superglm.inference.report import OVER, PERCENT, Report, _Asked
from superglm.inference.report_about import many
from superglm.plotting.distributional import plot_comparison
from superglm.plotting.editor_style import off_screen
from superglm.plotting.explanation import _number

#: Maximum groups shown per check in the HTML table (furthest off kept, in original order).
_MOST_GROUPS = 100
#: Half-width of each SVG bar in multiples of the limit (grey zone spans +/- 1 limit).
_REACH = 6.0
_BANDS = (
    "Confidence bands here hold point by point and treat rows as unrelated, so some points "
    "leave them by luck; judge by the ranges on page one."
)
_EFFECTS = "Each input's fitted effect alone, from the fit rather than these rows."
_SIDES = "Model a is this model and b is the current one; values below zero favour this model."
_CODE = "Needs the same training data, and leaves out any changes made by hand."
_TAGS = re.compile(r"<style>.*?</style>|<[^>]*>", re.S)
_CSS = """.sgr{font:15px/1.5 system-ui,sans-serif;color:#15171c;background:#fff;max-width:980px;
margin:auto;padding:20px}.sgr h1{font-size:25px;margin:0}.sgr h2{font-size:18px;margin:32px 0 8px;
border-top:1px solid #e2e0d9;padding-top:16px}.sgr .soft,.sgr small,.sgr .plain th{color:#5c6068}
.sgr .plain{border-collapse:collapse;width:100%}.sgr .plain td,.sgr .plain th{text-align:left;
vertical-align:top;padding:8px 14px 8px 0;border-bottom:1px solid #e2e0d9;font-weight:400}
.sgr svg{display:block;width:170px;height:16px;margin-top:4px}.sgr i{display:inline-block;
width:9px;height:9px;border-radius:5px;margin-right:9px;border:1.5px solid #8c8a83}
.sgr i.clear{background:#15171c;border-color:#15171c}.sgr i.none{border-color:transparent}.sgr .over{color:#c2410c;font-weight:600}
.sgr img{max-width:100%}.sgr .wide{overflow-x:auto}.sgr summary{cursor:pointer}
.sgr .whole{white-space:nowrap}.sgr pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12.5px}
@media print{.sgr{max-width:none;print-color-adjust:exact}.sgr tr,.sgr img{break-inside:avoid}
.sgr details::details-content{content-visibility:visible;height:auto}}"""


@off_screen()
def pictures(
    asked: _Asked, some: np.ndarray, compared: Any, rows: Mapping[int, int]
) -> list[tuple[str, str, str, Any]]:
    """Return ``(title, note, html_body, text_or_json)`` for each section plot or table.

    ``some`` are the rows that the overview draws; ``rows`` maps each row named to its position.
    """
    model, n, its = asked.model, len(asked.y), {"seed": asked.seed, **asked.own}
    of = f"{len(some):,} of the {n:,} rows, drawn at random." * (len(some) < n)
    wanted: list[tuple[str, str, Callable[[], Any]]] = [
        ("Spread and shape", _BANDS, lambda: model.plot_diagnostics(asked.X, asked.y, **its)),
        (
            "What moves the predictions",
            of,
            lambda: asked.explain(some).plot(start="the reference row"),
        ),
        ("Each input's effect", _EFFECTS, model.plot),
        ("Table of terms", "", model.summary),
    ]
    if compared is not None:
        wanted.append(("Against the current model", _SIDES, lambda: plot_comparison(compared)))
    wanted += [
        (f"Row {row:,}", "", partial(asked.explain, np.array([at]))) for row, at in rows.items()
    ]
    wanted.append(("To fit this model again", _CODE, model.to_python))
    drawn = []
    for title, note, draw in wanted:
        if (made := asked.attempt(title, draw)) is None:
            continue
        numbers = None
        if isinstance(made, Explanation):
            numbers, made = made.to_json(), made.plot(start="Reference row", end=title)
        body = _shown(made, title)
        if "<img" not in body:
            numbers = html.unescape(_TAGS.sub(" ", body)).strip()
        drawn.append((title, note, body, numbers))
    return drawn


def _shown(found: Any, title: str) -> str:
    """Render a figure, dict of figures, HTML-capable object or text as inline HTML."""
    if isinstance(found, dict):
        return "".join(f"<h3>{html.escape(k)}</h3>{_shown(v, k)}" for k, v in found.items())
    if isinstance(found, Figure):
        out = io.BytesIO()
        found.savefig(out, format="png", dpi=110, bbox_inches="tight")
        data = base64.b64encode(out.getvalue()).decode()
        return f'<img alt="{html.escape(title)}" src="data:image/png;base64,{data}">'
    table = found._repr_html_() if hasattr(found, "_repr_html_") else None
    return table or f"<pre>{html.escape(str(found))}</pre>"


def _signed(value: float, unit: str) -> str:
    """Format a signed miss value, writing percentages from 1,000 up as ``over +1,000``."""
    if unit == PERCENT and value >= 999.5:
        return "over +1,000"
    if not unit:
        return ("+" if value > 0 else "") + _number(value)
    digits = 0 if abs(value) >= 9.95 else 1 if abs(value) >= 0.15 else 2
    return f"{value:+,.{digits}f}".replace("-", "−")


def _bar(line: Mapping[str, Any], limit: float) -> str:
    """Return an inline SVG showing a miss range against the grey limit zone."""

    def at(value: float) -> float:
        return 125.0 + 120.0 * float(np.clip(value / limit, -_REACH, _REACH)) / _REACH

    colour = "#c2410c" if line.get("answer") == OVER else "#15171c"
    low, high, zone = at(line["low"]), at(line["high"]), 120.0 / _REACH
    dot = f'<circle cx="{at(line["size"]):.1f}" cy="8" r="4" fill="{colour}"/>'
    return (
        f'<svg viewBox="0 0 250 16"><rect x="{125.0 - zone:.1f}" y="1" width="{2.0 * zone:.1f}" '
        'height="14" fill="#e6e3da"/><path d="M5 8H245M125 0V16" stroke="#bbb8ae"/>'
        f'<path d="M{low:.1f} 8H{max(high, low + 1.5):.1f}" stroke="{colour}" stroke-width="3"/>'
        f"{'' if np.isnan(line['size']) else dot}</svg>"
    )


def _size(line: Mapping[str, Any]) -> str:
    """Format a miss and its 95% range, or the ranges' reach when no group is clear."""
    unit, ends = line["unit"], (line["low"], line["high"])
    if np.isnan(line["low"]):
        return "<small>no range</small>"
    after = unit if unit == PERCENT else f" {unit}".rstrip()
    if np.isnan(line["size"]):
        most = max(map(abs, ends))
        said = f"up to {_signed(most, unit).lstrip('+')}{after}"
        said = "more than double" if most > 100.0 and unit == PERCENT else said
        return f"<small>none clear; {said} is possible</small>"
    size = f"{_signed(line['size'], unit)}{after}"
    span = " to ".join(_signed(end, unit) for end in ends)
    return f"{f'<b>{size}</b>' if line['clear'] else size} <small>({span})</small>"


def _table(head: Sequence[str], rows: Iterable[Iterable[str]]) -> str:
    """Wrap pre-escaped HTML header and body cells in a ``plain`` table."""
    top = "".join(f"<th>{cell}</th>" for cell in head)
    body = "".join(f"<tr>{''.join(f'<td>{cell}</td>' for cell in row)}</tr>" for row in rows)
    top = f"<thead><tr>{top}</tr></thead>" if head else ""
    return f'<table class="plain">{top}<tbody>{body}</tbody></table>'


def _misses(table: pd.DataFrame, head: Mapping[str, str]) -> str:
    """Render a findings or groups table with dots, ranges, limit bars and answers."""
    rows, answers = [], "answer" in table and bool(table["answer"].any())
    for line in table.to_dict("records"):
        kinds = {str: html.escape, int: "{:,}".format, float: _number}
        cells = [kinds[type(line[name])](line[name]) for name in head]
        limit = line.get("limit", np.nan)
        bar = "" if pd.isna(limit) or np.isnan(line["low"]) else _bar(line, limit)
        dot = "none" if np.isnan(line["low"]) else "clear" if line["clear"] else ""
        cells[0] = f'<span class="whole"><i class="{dot}"></i>{cells[0]}</span>'
        cells.append(_size(line) + bar)
        if answers:
            over = " over" if line["answer"] == OVER else ""
            cells.append(f'<span class="whole{over}">{line["answer"]}</span>')
        rows.append(cells)
    last = ["Size of the miss (95% range)", *(["Against your limit"] if answers else [])]
    return _table([*head.values(), *last], rows)


def page_one(report: Report, title: str) -> str:
    """Render page one (lead, notes, findings, held, not checked, metadata) as HTML."""
    say = html.escape
    parts = [f"<h1>{say(title)}</h1>", f'<p class="soft">{say(report.about["lead"])}</p>']
    parts += [f"<p>{say(note)}</p>" for note in report.notes]
    if len(report.findings):
        parts.append(_misses(report.findings, {"check": "Checked", "finding": "Found"}))
    if len(report.held):
        said = "Set or shaped by choice, for reasons rows cannot show; not judged against limits."
        its = report.held.assign(clear=report.held["clear"].eq(True))
        if report.held["parameter"].nunique() > 1:
            its["part"] += " (" + its["parameter"] + ")"
        head = {"part": "Part", "reason": "Why", "check": "Checked", "finding": "Found"}
        parts += [f'<h2>Held by choice</h2><p class="soft">{said}</p>', _misses(its, head)]
    if len(report.not_checked):
        why = [map(say, row) for row in report.not_checked.to_numpy()]
        parts += ["<h2>Not checked</h2>", _table(["Check", "Why"], why)]
    who = [map(say, pair) for pair in report.about["about"].items()]
    parts += ["<h2>What this report is about</h2>", _table([], who)]
    return f'<style>{_CSS}</style><div class="sgr">{"".join(parts)}</div>'


def page(report: Report, title: str) -> str:
    """Render the full self-contained HTML report with embedded JSON."""
    luck = f'<p class="soft">{html.escape(report.about["luck"])}</p>'
    parts = ["<h2>Every group</h2>", luck] if len(report.groups) else []
    limits = report.findings.set_index("check")["limit"]
    head = {"group": "Group", "rows": "Rows", "found": "Found", "due": "Expected"}
    for check, table in report.groups.groupby("check", sort=False):
        near = np.maximum(table["low"], -table["high"]).clip(lower=0.0)
        reach = np.maximum(table["low"].abs(), table["high"].abs())
        kept = table.assign(clear=near > 0.0, limit=limits.get(check))
        worst = np.lexsort((reach.fillna(-1.0), near.fillna(-1.0)))
        kept = kept.iloc[np.sort(worst[-_MOST_GROUPS:])]
        kept["group"] = (kept["input"] + " " + kept["group"]).str.strip()
        some = f"the {len(kept)} furthest off of " * (len(kept) < len(table))
        said = html.escape(f"{check}: {some}{many(len(table), 'group')}")
        parts.append(f"<details><summary>{said}</summary>")
        parts.append(f'<div class="wide">{_misses(kept, head)}</div></details>')
    for name, note, body, _ in report._pictures:
        parts.append(f'<h2>{html.escape(name)}</h2><p class="soft">{html.escape(note)}</p>')
        parts.append(f'<div class="wide">{body}</div>')
    numbers = json.dumps(report.to_json(), allow_nan=False).replace("</", "<\\/")
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}'
        '</title><meta name="viewport" content="width=device-width"></head><body>'
        f'{page_one(report, title)}<div class="sgr">{"".join(parts)}</div>'
        f'<script type="application/json" id="numbers">{numbers}</script></body></html>'
    )
