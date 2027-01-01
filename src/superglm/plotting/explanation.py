"""Matplotlib figures for ``Explanation`` on the link scale: ``draw_row`` and ``draw_overview``."""

from __future__ import annotations

import html  # noqa: F401  Import before matplotlib (test_import_compat.py).
import textwrap
from collections.abc import Callable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from numpy.typing import NDArray

from superglm.inference.explanation import Explanation, ParameterMoves, label
from superglm.plotting.editor_style import LABEL_PT, TOKENS, matplotlib_context

_UP, _DOWN, _MUTED = TOKENS["map_p_edge"], TOKENS["blue"], TOKENS["muted"]
_LOW_TO_HIGH = LinearSegmentedColormap.from_list("", [TOKENS["yellow"], "#9a6a8f", "#2e1f66"])
_OPEN = "not settled by\nthe training rows"
_HELD = "Held: set as an offset, edited by hand, or fitted within a shape rule."
_RULES = {
    "log": ("each bar multiplies", "factor"),
    "floored_log": (
        "each bar multiplies the part above the floor",
        "factor of the part above the floor",
    ),
    "logit": ("each bar multiplies the odds", "factor of the odds"),
    "identity": ("each bar adds", "amount added"),
}


def _number(value: float, unit: str = "") -> str:
    if np.isnan(value):
        return "not defined"
    whole = 99.95 <= abs(value) < 999_999.5  # A million or more is written compactly.
    return (f"{value:,.0f}" if whole else f"{value:.3g}").replace("-", "−") + unit


def _effect(part: ParameterMoves, move: float) -> str:
    """Format a link-scale ``move`` as a bounded factor or signed additive amount."""
    shown = float(part.shown.to_bounded_display(move)) + 0.0  # Minus zero becomes zero.
    if part.shown.adds:
        return ("+" if shown >= 0.0 else "") + _number(shown)
    return f"×{shown:.2f}" if 0.1 <= shown < 99.95 else f"×{_number(shown)}"


def _value(value: Any) -> str:
    if pd.isna(value):
        return "blank"
    if isinstance(value, float | np.floating):
        return f"{value:.0f}" if value.is_integer() else f"{value:.4g}"
    return str(value).removesuffix(" 00:00:00").removesuffix("T00:00:00.000000")


def _step(key: tuple) -> str:
    alone = len(key) == 1
    return (
        str(label(key)) if alone else f"Extra from {label(key[:1])} and {label(key[1:])} together"
    )


def _mark(ax: Axes, amount: Callable[[NDArray], NDArray], sign: str = "") -> None:
    """Mark the link-scale axis at five round values, using the fewest digits that separate them."""
    at = np.linspace(*ax.get_xlim(), 2001)
    with np.errstate(all="ignore"):
        seen = amount(at)
        seen[~np.isfinite(seen)] = np.nan
        ways = np.sign(np.diff(seen, append=np.nan))
    # Mark one monotonic range: on a square-root link the mean turns round at 0.
    one_way = ways == np.sign(np.nansum(ways))
    if not one_way.any():  # No value exists here, so the axis stays on the link scale.
        return
    at, seen = at[one_way], seen[one_way]
    near = seen[len(seen) // 10 :: len(seen) // 5 + 1]
    tries = [np.unique([float(f"{v:.{figures}g}") for v in near]) for figures in range(1, 11)]
    marks = next((marks for marks in tries if len(marks) == len(near)), tries[-1])
    marks = marks[(marks >= seen.min()) & (marks <= seen.max())]
    order, signs = np.argsort(seen, kind="stable"), str.maketrans("-", "−")
    if len(marks):  # Else the axis is too narrow for ten digits to tell apart.
        said = [f"{sign}{mark:,.10g}".translate(signs) for mark in marks]
        ax.set_xticks(np.interp(marks, seen[order], at[order]), said)


def _finish(fig: Figure, axes: Sequence[Axes], title: str, notes: Sequence[str]) -> Figure:
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.grid(False)
    text = "\n".join(textwrap.fill(note, int(13 * fig.get_figwidth())) for note in notes)
    fig.suptitle(title, x=0.012, ha="left", fontsize=14, fontweight="bold")
    fig.supxlabel(text, x=0.012, ha="left", fontsize=LABEL_PT, color=_MUTED, linespacing=1.35)
    return fig


def _notes(e: Explanation, pairs: bool) -> list[str]:
    def span(part: ParameterMoves) -> str:  # An offset can move it from row to row.
        alone = len(e.rows) == 1
        every = e._amounts(part, 0, np.zeros(0)) if alone else part.amount(part.start)
        ends = np.sort(every)[[0, -1]]
        return f"{part.label} {' to '.join(dict.fromkeys(map(_number, ends)))}"

    fixed = [span(part) for part in e.parameters if not part.moves]
    return [
        *(["Striped: the extra that comes only when two inputs both change."] if pairs else []),
        *([f"No inputs, so no steps: {', '.join(fixed)}."] if fixed else []),
        *([f"This model was edited by hand: {', '.join(e.edited)}."] if e.edited else []),
    ]


def _waterfall(ax: Axes, e: Explanation, part: ParameterMoves, keys: list, unit: str) -> None:
    """Draw one parameter's chained waterfall bars (reversing ``eta`` for overdispersion)."""
    way = 1.0 if part.shown.increasing else -1.0
    moves = np.array([part.moves[key][0] if key in part.moves else 0.0 for key in keys])
    eta = part.start[0] + np.cumsum(np.r_[0.0, moves])
    x, amounts, last = way * eta, part.amount(eta), len(keys) + 1
    first, final = e._amounts(part, 0, moves)[[0, -1]]

    def write(at: float, row: int, text: str, drop: int = 0, **style: Any) -> None:
        ax.annotate(text, (at, row), (8, drop), textcoords="offset points", va="center", **style)

    for i, key in enumerate(keys):
        ax.plot([x[i], x[i]], [i, i + 1.31], color=_MUTED, lw=0.7, zorder=0)
        if key not in part.moves:
            write(x[i], i + 1, "not used here", color=_MUTED)
            continue
        settled = not part.unsettled[key][0]
        fill = "none" if not settled else _UP if amounts[i + 1] > amounts[i] else _DOWN
        edge, hatch = "white" if settled else _MUTED, "////" if len(key) > 1 else None
        look: Any = {"color": fill, "edgecolor": edge, "lw": float(not settled), "hatch": hatch}
        ax.barh(i + 1, x[i + 1] - x[i], 0.62, x[i], **look)
        write(max(x[i], x[i + 1]), i + 1, _effect(part, moves[i]) if settled else _OPEN)
    ax.plot([x[-1], x[-1]], [last - 1, last], color=_MUTED, lw=0.7, zorder=0)
    ax.plot(x[[0, -1]], [0, last], "o", ms=8, color=TOKENS["text"])
    unit = unit if part.name == e.average else ""
    write(x[0], 0, _number(first, unit), fontweight="bold")
    write(x[-1], last, _number(final, unit), fontweight="bold")
    if e.interval is not None and part.name == e.average:
        low, high = e.interval.iloc[0, 1:]
        write(x[-1], last, f"95% range: {_number(low)} to {_number(high)}", -14, color=_MUTED)
    room = float(np.ptp(x)) or 1.0
    ax.set(xlim=(x.min() - 0.07 * room, x.max() + 0.42 * room), ylim=(last + 0.7, -0.6))
    _mark(ax, lambda at: part.amount(way * at))
    rule = _RULES.get(part.shown.link, (f"each bar adds on the {part.shown.link} scale", ""))[0]
    ax.set_xlabel(f"{part.label}: {rule}")


def draw_row(e: Explanation, *, unit: str | None, start: str, end: str) -> Figure:
    """Return a single-row waterfall figure with one panel per parameter that uses inputs."""
    every, unit = e._ranked(lambda p, key: abs(p.moves[key][0])), f" {unit}" if unit else ""
    keys = [key for key in every if e._moved(key)[0]]
    parts = [part for part in e.parameters if part.moves] or list(e.parameters[:1])

    def named(key: tuple) -> str:
        where = ", ".join(part.label for part in parts if key in part.held)
        mark = "" if not where else " (held)" if len(parts) == 1 else f" (held in {where})"
        if len(key) > 1 or key[0] not in e.rows:
            return _step(key) + mark
        its, own = (_value(side[key[0]].iloc[0]) for side in (e.reference, e.rows))
        return f"{label(key)}: {its} → {own}{mark}"

    notes = _notes(e, pairs=any(len(key) > 1 for key in keys))
    notes += [_HELD] if any(key in part.held for part in parts for key in keys) else []
    if same := [str(label(key)) for key in every if len(key) == 1 and key not in keys]:
        notes.insert(0, f"The same in both, or no effect here, so no bar: {', '.join(same)}.")
    if e.interval is not None and e.average not in [part.name for part in parts]:
        mean, low, high = map(_number, e.interval.iloc[0])
        notes.insert(0, f"Predicted average: {mean}{unit}, 95% range {low} to {high}.")
    across, down = min(2, len(parts)), -(-len(parts) // 2)
    size = 9.6 if across == 1 else 13.0, 0.9 + down * (0.38 * len(keys) + 1.4)
    with matplotlib_context():
        fig = plt.figure(figsize=size, layout="constrained")
        axes = [fig.add_subplot(down, across, i + 1) for i in range(len(parts))]
        for i, (ax, part) in enumerate(zip(axes, parts, strict=True)):
            _waterfall(ax, e, part, keys, unit)
            names = [start, *map(named, keys), end]
            ax.set_yticks(range(len(names)), names if i % across == 0 else [""] * len(names))
        return _finish(fig, axes, f"Why this prediction differs: {start} to {end}", notes)


def _strips(ax: Axes, e: Explanation, part: ParameterMoves, keys: list, tones: dict) -> None:
    """Draw one parameter's strips (height ~ sqrt(count), coloured by input rank)."""
    way = 1.0 if part.shown.increasing else -1.0
    moves = np.array([way * part.moves[key] for key in keys if key in part.moves])
    room = 0.04 * (float(np.ptp(moves)) or max(1.0, float(np.abs(moves).max())))
    edges = np.linspace(moves.min() - room, moves.max() + room, 181)
    beside: dict[str, Any] = {"transform": ax.get_yaxis_transform(), "va": "center"}
    ax.axvline(0.0, color=TOKENS["text"], lw=0.8)
    ax.text(1.02, -0.7, "middle 90% of rows", color=_MUTED, **beside)
    for i, key in enumerate(keys):
        if key not in part.moves:
            ax.text(0.02, i, "not used here", color=_MUTED, **beside)
            continue
        slot = np.minimum(np.digitize(way * part.moves[key], edges), 180) - 1
        count = np.bincount(slot, minlength=180)
        half = 0.42 * np.sqrt(count / count.max())
        tone = np.bincount(slot, tones[key], 180) / np.maximum(count, 1) if key in tones else None
        colour = _MUTED if tone is None else _LOW_TO_HIGH(tone)
        ax.bar(edges[:-1], 2 * half, np.diff(edges), i - half, align="edge", color=colour, lw=0)
        ends = [_effect(part, move) for move in part.middle(key)[:: int(way)]]
        ax.text(1.02, i, _OPEN if part.unsettled[key].all() else " to ".join(ends), **beside)
    rule = _RULES.get(part.shown.link, ("", f"amount added on the {part.shown.link} scale"))[1]
    ax.set(xlim=edges[[0, -1]], ylim=(len(keys) - 0.4, -1.0), xlabel=f"{part.label}: {rule}")
    _mark(ax, lambda at: part.shown.to_display(way * at), "" if part.shown.adds else "×")


def draw_overview(e: Explanation, *, start: str) -> Figure:
    """Return a multi-row strip figure, one panel per parameter, inputs widest 90% spread first."""
    ranked = e._ranked(lambda part, key: float(np.ptp(part.middle(key))))
    keys = [key for key in ranked if e._moved(key).any()]
    ranks = {(c,): pd.Series(v).rank(pct=True).fillna(0.5) for c, v in e._numbers.items()}
    parts = [part for part in e.parameters if any(key in part.moves for key in keys)]
    size = 9.6, 1.9 + len(parts) * (0.5 * len(keys) + 0.9)
    with matplotlib_context():
        fig = plt.figure(figsize=size, layout="constrained")
        axes = [fig.add_subplot(len(parts), 1, i + 1) for i in range(len(parts))]
        names = list(map(_step, keys))
        for ax, part in zip(axes, parts, strict=True):
            _strips(ax, e, part, keys, ranks)
            ax.set_yticks(range(len(keys)), names)
        if axes and ranks:
            scale = ScalarMappable(cmap=_LOW_TO_HIGH)
            bar = fig.colorbar(scale, ax=axes, location="bottom", shrink=0.25, aspect=30)
            bar.set_ticks([0.0, 1.0], labels=["low value of the input", "high"])
        about = "inputs widest spread first. Each input is moved alone from"
        notes = [f"{len(e.rows):,} rows, {about} {start}.", *_notes(e, pairs=False)]
        counts = [np.any([p.unsettled[k] for p in parts if k in p.moves], 0).sum() for k in keys]
        rows = [f"{name} ({n:,} row{'s' if n > 1 else ''})" for name, n in zip(names, counts) if n]
        said = f"Not settled by the training rows, left out of the middle 90%: {', '.join(rows)}."
        notes += [said] if rows else []
        return _finish(fig, axes, "Which inputs move the predictions most, and which way", notes)
