"""The notebook editor's design tokens and chart grammar as a style module.

The editor draws its chart as hand-written SVG over the custom properties in
``superglm/editor/app/styles/tokens.css`` and the classes in
``superglm/editor/app/styles.css``.  This module restates both as Python
constants, a matplotlib ``rc_context`` and a plotly template, so a figure from
the distributional suite and a chart in the editor read as one product.

The CSS is the source of truth.  :func:`css_tokens` and
:func:`css_chart_classes` parse the two packaged files, and
``tests/test_lss_editor_style.py`` asserts the constants below still equal what
they say, so a change to the editor's blue turns the plotting suite red instead
of silently forking the look.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.resources import files
from pathlib import Path
from threading import RLock
from typing import Any

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

__all__ = [
    "BODY_PT",
    "CHART",
    "CHART_SELECTORS",
    "COLORWAY",
    "DIVERGING",
    "FONT_CSS",
    "FONT_STACK",
    "LABEL_PT",
    "PANEL",
    "SEQUENTIAL",
    "TOKENS",
    "apply_panel_frame",
    "css_chart_classes",
    "css_tokens",
    "diverging_cmap",
    "matplotlib_context",
    "new_figure",
    "off_screen",
    "plotly_template",
    "register_plotly_template",
    "sequential_cmap",
]

# ── The design tokens: editor/app/styles/tokens.css ────────────────
TOKENS: dict[str, str] = {
    "text": "#15171c",
    "muted": "#5c6068",
    "surface": "#ffffff",
    "surface_subtle": "#f7f5f0",
    "border": "#e2e0d9",
    "border_strong": "#8c8a83",
    "grid": "rgba(140, 149, 159, 0.16)",
    "blue": "#2457c5",
    "blue_soft": "#e3ebfa",
    "red": "#d6402b",
    "orange": "#ea580c",
    "yellow": "#f4b942",
    "yellow_border": "#d9a12c",
    "danger": "#b42318",
    # The residual map's diverging scale: pastel blue below zero, plum above, each with a
    # darker same-hue edge.
    "map_n1": "#e3ebfa",
    "map_n2": "#c0d6fa",
    "map_n3": "#93b3f1",
    "map_n4": "#6f93e4",
    "map_n_edge": "#2457c5",
    "map_p1": "#f7e3ef",
    "map_p2": "#f1bfcc",
    "map_p3": "#e39bbf",
    "map_p4": "#d277b0",
    "map_p_edge": "#8a2b60",
    # Edit against fit's band at each cut-off, inside its band for every cut-off: a deeper
    # pastel blue with the editor's blue edge.
    "check_band_inner": "#c9d8f5",
    "check_band_inner_edge": "#2457c5",
}

# ── The chart grammar: the SVG classes in editor/app/styles.css ────
# Colours given as an ``(r, g, b)`` triple carry a separate ``alpha``, matching
# the ``rgba(...)`` the CSS writes; hex strings are opaque.
CHART: dict[str, dict[str, Any]] = {
    "edited": dict(color="#2457c5", width=2.2),
    "original": dict(color="#8c959f", alpha=0.45, width=4.0),
    "previous_edit": dict(color="#f59e0b", width=1.6),
    "ci": dict(color=(36, 87, 197), alpha=0.13),
    "ci_whisker": dict(color=(36, 87, 197), alpha=0.5, width=1.2),
    "exposure": dict(fill="#f4b942", alpha=0.6, edge="#d9a12c", width=0.0),
    "point": dict(face="#2457c5", edge="#ffffff", width=1.5),
    "point_selected": dict(face="#ea580c", edge="#ffffff"),
    "basis_contribution": dict(color=(92, 96, 104), alpha=0.3, width=1.2, dash=(4, 4)),
    "zero": dict(color=(21, 23, 28), alpha=0.28, width=1.5, dash=(6, 5)),
    "axis": dict(color="#8c959f", width=1.0),
    "grid": dict(color=(140, 149, 159), alpha=0.16, width=1.0),
}

# Matplotlib resolves the first family it can find; the editor's own stack is
# the CSS system stack, unavailable to a headless renderer.
FONT_STACK = ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
FONT_CSS = "-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
BODY_PT = 13
LABEL_PT = 11
PANEL: dict[str, Any] = dict(width_in=9.4, height_in=5.2, frame="#e2e0d9", radius_px=6)
SEQUENTIAL = ["#e3ebfa", "#2457c5"]
DIVERGING = ["#d6402b", "#ffffff", "#2457c5"]
COLORWAY = [
    TOKENS["blue"],
    TOKENS["orange"],
    TOKENS["red"],
    TOKENS["border_strong"],
    CHART["previous_edit"]["color"],
]

# ── CSS parsing ────────────────────────────────────────────────────
_PACKAGE = "superglm"
_TOKENS_CSS = ("editor", "app", "styles", "tokens.css")
_STYLES_CSS = ("editor", "app", "styles.css")

#: The chart selectors :func:`css_chart_classes` reads, as written in the CSS.
CHART_SELECTORS: tuple[str, ...] = (
    ".axis",
    ".tick",
    ".grid",
    ".zero",
    ".original",
    ".previous-edit",
    ".edited",
    ".ci",
    ".ci-whisker",
    ".exposure",
    ".exposure-density",
    ".exposure-axis",
    ".basis-contribution",
    ".basis-active",
    ".point",
    ".point.selected",
    ".level-group-label",
)

_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CUSTOM_PROPERTY_RE = re.compile(r"--([\w-]+)\s*:\s*([^;{}]+);")
_RULE_RE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_VAR_RE = re.compile(r"var\(\s*--([\w-]+)\s*\)")


def _read_css(path: str | Path | None, parts: tuple[str, ...]) -> str:
    """Read a CSS file, defaulting to the one packaged with ``superglm``."""
    if path is not None:
        return Path(path).read_text(encoding="utf-8")
    return files(_PACKAGE).joinpath(*parts).read_text(encoding="utf-8")


def _key(name: str) -> str:
    """CSS name to Python name: ``--surface-subtle`` -> ``surface_subtle``."""
    return name.lstrip(".").replace(".", "_").replace("-", "_")


def css_tokens(path: str | Path | None = None) -> dict[str, str]:
    """Parse the ``--name: value`` declarations of the editor's ``tokens.css``.

    Keys are the CSS names with hyphens replaced by underscores; values are the
    declaration text verbatim, so ``grid`` is ``"rgba(140, 149, 159, 0.22)"``.
    """
    text = _COMMENT_RE.sub("", _read_css(path, _TOKENS_CSS))
    return {_key(name): value.strip() for name, value in _CUSTOM_PROPERTY_RE.findall(text)}


def css_chart_classes(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    """Parse the editor's chart rules from ``styles.css``.

    Returns one dict of declarations per selector in :data:`CHART_SELECTORS`,
    keyed the Python way (``.ci-whisker`` -> ``ci_whisker``, ``.point.selected``
    -> ``point_selected``), with every ``var(--x)`` resolved through
    :func:`css_tokens`.
    """
    text = _COMMENT_RE.sub("", _read_css(path, _STYLES_CSS))
    tokens = css_tokens()
    rules: dict[str, dict[str, str]] = {}
    for selectors, body in _RULE_RE.findall(text):
        for selector in (part.strip() for part in selectors.split(",")):
            if selector not in CHART_SELECTORS:
                continue
            declarations: dict[str, str] = {}
            for declaration in body.split(";"):
                name, separator, value = declaration.partition(":")
                if separator:
                    declarations[name.strip()] = _resolve_vars(value, tokens)
            rules[_key(selector)] = declarations
    return rules


def _resolve_vars(value: str, tokens: dict[str, str]) -> str:
    """Substitute ``var(--name)`` with the token's value, if it is known."""
    return _VAR_RE.sub(lambda m: tokens.get(_key(m.group(1)), m.group(0)), value).strip()


def _hex(rgb: tuple[int, int, int]) -> str:
    """An ``(r, g, b)`` triple as ``#rrggbb``."""
    return "#{:02x}{:02x}{:02x}".format(*rgb)


# ── matplotlib ─────────────────────────────────────────────────────
#: Held while the editor's style is active or a report is drawn: matplotlib keeps rcParams
#: process-wide, so overlapping rc_context blocks can restore each other's settings.
_DRAWING = RLock()
_OFF_SCREEN: ContextVar[bool] = ContextVar("_OFF_SCREEN", default=False)


@contextmanager
def off_screen() -> Iterator[None]:
    """Draw figures privately on this thread while serialising report and styled plots.

    Inside this context, ``new_figure`` creates detached Agg figures instead of calling
    ``pyplot``, so nothing plotted on another thread lands in the report or opens a window.
    The module lock ensures only one report or ``matplotlib_context`` runs at a time,
    leaving matplotlib's process-wide ``rcParams`` intact when the context exits.
    """
    with _DRAWING:
        token = _OFF_SCREEN.set(True)
        try:
            yield
        finally:
            _OFF_SCREEN.reset(token)


def new_figure(**options: Any) -> Figure:
    """Return a private Agg figure inside ``off_screen()``, otherwise ``plt.figure(**options)``."""
    if _OFF_SCREEN.get():
        return FigureCanvasAgg(Figure(**options)).figure
    import matplotlib.pyplot as plt

    return plt.figure(**options)


@contextmanager
def matplotlib_context() -> Iterator[None]:
    """An ``rc_context`` carrying the editor's type, colours and grid."""
    axis = CHART["axis"]
    grid = CHART["grid"]
    settings = mpl.rc_context(
        rc={
            "font.family": FONT_STACK,
            "font.size": LABEL_PT,
            "axes.titlesize": BODY_PT,
            "axes.labelsize": BODY_PT,
            "axes.edgecolor": axis["color"],
            "axes.linewidth": axis["width"],
            "axes.grid": True,
            "axes.facecolor": TOKENS["surface"],
            "grid.color": _hex(grid["color"]),
            "grid.alpha": grid["alpha"],
            "grid.linewidth": grid["width"],
            "figure.facecolor": TOKENS["surface"],
            "figure.edgecolor": TOKENS["border"],
            "figure.dpi": 100,
            "savefig.facecolor": TOKENS["surface"],
            "legend.frameon": False,
            "xtick.color": axis["color"],
            "ytick.color": axis["color"],
            "xtick.labelcolor": TOKENS["text"],
            "ytick.labelcolor": TOKENS["text"],
            "text.color": TOKENS["text"],
        }
    )
    with _DRAWING, settings:
        yield


def apply_panel_frame(ax: Axes) -> None:
    """Give ``ax`` the editor's panel: two spines, its grid, its frame."""
    axis = CHART["axis"]
    grid = CHART["grid"]
    for side, spine in ax.spines.items():
        if side in ("top", "right"):
            spine.set_visible(False)
        else:
            spine.set_color(axis["color"])
            spine.set_linewidth(axis["width"])
    ax.grid(
        True,
        color=_hex(grid["color"]),
        alpha=grid["alpha"],
        linewidth=grid["width"],
    )
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=LABEL_PT, color=axis["color"], labelcolor=TOKENS["text"])
    figure = ax.get_figure()
    if figure is not None:
        figure.patch.set_edgecolor(PANEL["frame"])
        figure.patch.set_linewidth(1.0)


def sequential_cmap() -> LinearSegmentedColormap:
    """Single-hue soft-blue to blue, for counts and densities."""
    return LinearSegmentedColormap.from_list("superglm_editor_sequential", SEQUENTIAL)


def diverging_cmap() -> LinearSegmentedColormap:
    """Red to white to blue, for signed quantities centred at zero."""
    return LinearSegmentedColormap.from_list("superglm_editor_diverging", DIVERGING)


# ── plotly (imported lazily: it is the optional `plotting` extra) ──
_PLOTLY_MISSING = (
    "plotly is required for the editor's plotly template. "
    "Install it with: pip install 'superglm[plotting]'"
)


def plotly_template() -> Any:
    """The editor's grammar as a ``plotly.graph_objects.layout.Template``."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(_PLOTLY_MISSING) from None

    axis = dict(
        gridcolor=TOKENS["grid"],
        linecolor=TOKENS["border_strong"],
        zerolinecolor=TOKENS["border"],
        showline=True,
        zeroline=True,
        ticks="outside",
        tickcolor=TOKENS["border_strong"],
        tickfont=dict(size=LABEL_PT, color=TOKENS["text"]),
    )
    return go.layout.Template(
        layout=go.Layout(
            paper_bgcolor=TOKENS["surface"],
            plot_bgcolor=TOKENS["surface"],
            font=dict(family=FONT_CSS, size=BODY_PT, color=TOKENS["text"]),
            colorway=COLORWAY,
            xaxis=axis,
            yaxis=axis,
            legend=dict(font=dict(size=LABEL_PT, color=TOKENS["text"])),
            hoverlabel=dict(
                bgcolor=TOKENS["surface"],
                bordercolor=TOKENS["border"],
                font=dict(family=FONT_CSS, size=LABEL_PT, color=TOKENS["text"]),
            ),
        )
    )


def register_plotly_template(name: str = "superglm_editor") -> str:
    """Register :func:`plotly_template` under ``name``; idempotent."""
    try:
        import plotly.io as pio
    except ImportError:
        raise ImportError(_PLOTLY_MISSING) from None

    if name not in pio.templates:
        pio.templates[name] = plotly_template()
    return name
