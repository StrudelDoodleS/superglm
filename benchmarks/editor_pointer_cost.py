"""Main-thread cost per pointer move in the browser editor, old source tree against new.

    uv run python benchmarks/editor_pointer_cost.py \\
        --tree old=.claude/worktrees/stage1-base --tree new=. \\
        [--check-bundle saved.joblib] --out FILE

Each tree is served from its own subprocesses, with ``PYTHONPATH=<tree>/src:<head>``
and this interpreter, so only the editor's source differs between the two. Every
tree serves the same two sessions from this head: ``poisson_cv_session()`` from
``tests.editor.assess_table``, and for the check plots a SuperLSS session, the
saved bundle ``--check-bundle`` (``bundle_session``) or else
``pareto_lss_session()``. One headless Chromium drives them.

A run opens a fresh page on one tree, sets the CPU slowdown with
``Emulation.setCPUThrottlingRate`` and measures seven scenarios. The cost of a
scenario is the change in ``Performance.getMetrics`` ``TaskDuration``, the
renderer main thread's busy time, over its gestures:

- a point drag on the Editor chart with the Move tool, 120 pointer moves;
- a box drawn across the Editor chart with the Select tool, 120 pointer moves;
- hovering across the fold legend of the Cross-validation report, 120 moves;
- hovering across the Assess overview cards, 120 moves (a page with no overview
  reads "—");
- hovering across a check's large view on the SuperLSS session, 60 moves over the
  Q-Q plot, then 60 over Actual over expected (a page with no checks reads "—");
- zooming the Q-Q plot, once clicked, with 20 wheel steps in and 20 out, each let draw
  before the next, as ms per step; then, zoomed in, panning it with a 60-move drag, as
  ms per move (a page with no check zoom reads "—");
- switching Validation and Cross-validation 20 times after each has been visited
  once, as ms per switch, with the ``/report`` requests those switches send;
- hovering across Residuals by input, 120 moves (a page without it reads "—");
- hovering across a residual map of the first two inputs, added from "+", 120 moves
  (a page or model that cannot add one reads "—");
- opening the choice of graphs with "+" and closing it with Escape 20 times, as ms
  per open or close (a page with no "+" reads "—");
- on a third session, ``mean_cards_session()`` (a SuperLSS with an edit), Mean
  reliability's staircase at 42 steps and at 2,000 steps, the view's cap: 120 hover
  moves, then the zoom and pan above. The step count is forced: a route answers the
  page's ``/report`` for Mean reliability with the session's own body cut into that
  many steps, each step of the body split evenly, so both trees draw the same staircase
  (a page with no Mean reliability reads "—");
- hovering across Edit against fit, added from "+", 120 moves; and switching its Mode
  between Mean and Quantile 20 times, as ms per switch, one redraw each (a page without
  it reads "—");
- on ``mean_cards_session()`` again, the two threshold views added from "+" and read on
  open: Calibration by threshold, and Edit against fit in its By threshold mode, 120 hover
  moves each, at the session's own 200 thresholds and at 2,048 count bars, the views'
  cap. The bars are forced: a route answers the page's ``/report`` for both views with
  the session's own body read at 2,048 whole numbers, each curve's values taken at the
  nearest of its thresholds, so every tree draws the same bars (a page without the views
  reads "—").

``--only threshold`` runs the last scenario alone, and ``--only gesture`` the Editor chart's
point drag and box alone. ``--only rules`` runs the point drag and, on the term ``age``, a
drag of a picked rule's end along the axis, 120 moves, read against the point drag: the
rule (``increasing`` on the middle of the curve) is staged once per session and the drag
cancelled, so each run starts from the same waiting rule.

``--only splice`` measures a fitted splice on one tree, ``--tree new=PATH`` alone, served as
``splice_session("layer")`` and ``splice_session("split")`` (the stage-5 mock-up's generator,
24,000 training rows), each scenario read against the same gesture on ``gamma_lss_session()``,
a gamma SuperLSS on the same rows:

- a point drag on a body term (the layer splice's Mean by ``group``), 120 moves;
- a point drag on the chance above the threshold (the split splice's, by ``group``), read
  against the SuperLSS Mean's drag;
- Explain: a drag of the line across the plots, 120 moves, and a hover across both plots;
- the distribution panel's preview while a body term's spline is dragged, 120 moves, once the
  panel has drawn its ridges. At 1,278 x 860 the ridges sit below the fold, so their redraw is
  counted and their paint is not; a taller page never lets the chart settle at its panel's size;
- hovering across Calibration by threshold, added from "+", 120 moves.

The runs go SuperLSS, splice, SuperLSS again, ``--pairs`` times per CPU rate, so the drift is
the median gap between the two SuperLSS runs of a pair. The gate the table reads: at 1x each
splice scenario within 16.7 ms per move; at 4x no more than the SuperLSS figure plus that drift.
Each drag is cancelled, not released, and the API requests sent during its moves are counted.

For each CPU rate, the runs go old, new, old again, ``--pairs`` times. The table
gives the median old and new figures and the old-against-old drift, the median
gap between the two old runs of a pair, against which an old-to-new difference
can be judged. The headless browser uses a software renderer and the metric
counts main-thread tasks only, so raster and GPU work are not measured.

This is a benchmark, not a test: nothing here asserts on time.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

HEAD = Path(__file__).resolve().parents[1]
if str(HEAD) not in sys.path:
    sys.path.insert(0, str(HEAD))

from tests.editor._chart_layout import wait_for_chart_to_fit  # noqa: E402
from tests.editor.assess_table import open_report, wait_for_report  # noqa: E402

MOVES = 120
SWITCHES = 20
WHEEL_STEPS = 40
PAN_MOVES = 60
PAN_ZOOM_STEPS = 6
BUDGET_MS = 16.7
VIEWPORT = {"width": 1278, "height": 860}
DRAG_TERM = "region"
DRAG_LEVEL = 2
MISSING = "—"
SCENARIOS = (
    ("drag", "Point drag, Editor chart (Move tool)", "ms/move"),
    ("brush", "Box select, Editor chart (Select tool)", "ms/move"),
    ("rules", "Drag a picked rule's end, Editor chart", "ms/move"),
    ("legend", "Hover across the Cross-validation fold legend", "ms/move"),
    ("cards", "Hover across the Assess overview cards", "ms/move"),
    ("check", "Hover across a check plot (Q-Q, then A/E)", "ms/move"),
    ("zoom_wheel", "Zoom a check plot (Q-Q), per wheel step", "ms/step"),
    ("zoom_pan", "Pan a zoomed check plot (Q-Q), per drag move", "ms/move"),
    ("switch", "Switch Validation ↔ Cross-validation", "ms/switch"),
    ("residuals", "Hover across Residuals by input", "ms/move"),
    ("map", "Hover across a residual map", "ms/move"),
    ("choice", 'Open and close the choice of graphs ("+", Escape)', "ms/toggle"),
    ("mean_42", "Hover across Mean reliability, 42 steps", "ms/move"),
    ("mean_42_wheel", "Zoom Mean reliability, 42 steps, per wheel step", "ms/step"),
    ("mean_42_pan", "Pan Mean reliability, 42 steps, per drag move", "ms/move"),
    ("mean_2000", "Hover across Mean reliability, 2,000 steps", "ms/move"),
    ("mean_2000_wheel", "Zoom Mean reliability, 2,000 steps, per wheel step", "ms/step"),
    ("mean_2000_pan", "Pan Mean reliability, 2,000 steps, per drag move", "ms/move"),
    ("compare", "Hover across Edit against fit", "ms/move"),
    ("mode", "Switch Edit against fit's Mode (Mean ↔ Quantile)", "ms/redraw"),
    ("threshold_200", "Hover across Calibration by threshold, 200 thresholds", "ms/move"),
    ("threshold_2048", "Hover across Calibration by threshold, 2,048 bars", "ms/move"),
    ("gain_200", "Hover across Edit against fit, By threshold, 200 thresholds", "ms/move"),
    ("gain_2048", "Hover across Edit against fit, By threshold, 2,048 bars", "ms/move"),
)
MEAN_STEPS = (42, 2000)
THRESHOLD_BARS = (None, 2048)
THRESHOLD_REPORTS = ("check_threshold_calibration", "check_compare_threshold")

CHECK_PLOTS = ("check_qq", "check_ae")
SPLICE_SCENARIOS = (
    ("body_drag", "Point drag, a body term (layer splice)", "ms/move"),
    ("exceedance_drag", "Point drag, the chance above threshold (split splice)", "ms/move"),
    ("explain_line", "Explain: drag the line across the plots", "ms/move"),
    ("explain_hover", "Explain: hover across both plots", "ms/move"),
    ("panel_preview", "Distribution panel preview, a body spline dragged", "ms/move"),
    ("threshold_hover", "Hover across Calibration by threshold", "ms/move"),
)
# The session and term each drag reads, on a splice and on the gamma SuperLSS it is read against.
SPLICE_DRAGS = {
    "splice": {
        "body_drag": ("layer", "body.mean:group"),
        "exceedance_drag": ("split", "exceedance:group"),
        "panel_preview": ("layer", "body.mean:age"),
    },
    "lss": {
        "body_drag": ("lss", "mean:group"),
        "exceedance_drag": ("lss", "mean:group"),
        "panel_preview": ("lss", "mean:age"),
    },
}

# Build the session named on the command line, print the URL and the superglm it imported,
# serve until stdin closes.
_SERVE = """
import sys
import superglm
from tests.editor import assess_table

builder, *args = sys.argv[1:]
widget = getattr(assess_table, builder)(*args).widget(mode="server")
print("URL", widget.app_url, superglm.__file__, flush=True)
sys.stdin.read()
widget.close()
"""


@contextmanager
def serve(tree: Path, session: list[str]) -> Iterator[str]:
    """Serve ``tree``'s editor on ``session``, a builder in ``assess_table`` and its
    arguments; yield the page URL."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tree / "src"), str(HEAD)]))
    process = subprocess.Popen(
        [sys.executable, "-c", _SERVE, *session],
        cwd=HEAD,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        line = process.stdout.readline().split()
        if len(line) != 3 or line[0] != "URL":
            raise RuntimeError(f"the server for {tree} did not start: {line!r}")
        _, url, imported = line
        expected = (tree / "src" / "superglm").resolve()
        if Path(imported).resolve().parent != expected:
            raise RuntimeError(f"the server for {tree} imported superglm from {imported}")
        yield url
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def head_sha(tree: Path) -> str:
    run = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "--short=9", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    dirty = subprocess.run(
        ["git", "-C", str(tree), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return run.stdout.strip() + (" (with uncommitted changes)" if dirty else "")


def task_seconds(cdp) -> float:
    metrics = cdp.send("Performance.getMetrics")["metrics"]
    return next(metric["value"] for metric in metrics if metric["name"] == "TaskDuration")


def settle(page) -> None:
    """Let the frames the gestures queued draw before the busy time is read."""
    page.evaluate(
        "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
    )


def sweep(points: list[tuple[float, float]], n: int) -> list[tuple[float, float]]:
    """``n`` positions along the path through ``points``, there and back twice."""
    segments = list(zip(points, points[1:], strict=False)) or [(points[0], points[0])]
    lengths = [math.dist(a, b) for a, b in segments]
    total = sum(lengths)
    out = []
    for step in range(n):
        phase = (2.0 * step / max(n - 1, 1)) % 1.0
        along = total * (1.0 - abs(2.0 * phase - 1.0))
        for index, ((a, b), length) in enumerate(zip(segments, lengths, strict=True)):
            if along <= length or index == len(segments) - 1:
                t = 0.0 if length == 0 else min(along / length, 1.0)
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
                break
            along -= length
    return out


def centre(box: dict[str, float]) -> tuple[float, float]:
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def hover_cost(page, cdp, points: list[tuple[float, float]], moves: int = MOVES) -> float:
    """Main-thread ms per move over ``moves`` pointer moves along ``points``."""
    path = sweep(points, moves)
    page.mouse.move(*path[0])
    settle(page)
    before = task_seconds(cdp)
    for x, y in path:
        page.mouse.move(x, y)
    settle(page)
    return (task_seconds(cdp) - before) * 1000.0 / moves


def measure_legend(page, cdp) -> float:
    open_report(page, "cv")
    wait_for_report(page, "cv")
    keys = page.locator("#reportPanel [data-cv-chart]").first.locator("[data-cv-fold-key]")
    keys.first.wait_for(state="visible")
    keys.first.scroll_into_view_if_needed()
    boxes = [key.bounding_box() for key in keys.all()]
    first, last = boxes[0], boxes[-1]
    y = first["y"] + first["height"] / 2
    return hover_cost(page, cdp, [(first["x"] + 2, y), (last["x"] + last["width"] - 2, y)])


def measure_cards(page, cdp) -> float | None:
    if page.locator("#assessTab").count() == 0:
        return None
    if page.locator("#assessView").is_hidden():
        page.locator("#assessTab").click()
    page.locator('[data-assess-entry="assess"]').click()
    cards = page.locator("#assessCards [data-card]")
    cards.first.wait_for(state="visible")
    page.locator(
        ", ".join(
            f'#assessCards [data-card][data-freshness="{status}"]'
            for status in ("idle", "loading", "updating")
        )
    ).first.wait_for(state="detached")
    cards.first.scroll_into_view_if_needed()
    return hover_cost(page, cdp, [centre(card.bounding_box()) for card in cards.all()])


def open_check(page, name: str) -> None:
    """Open check ``name`` from the Assess list and wait until its plot is drawn."""
    page.locator(f'#assessList [data-assess-entry="{name}"]').click()
    page.locator(f'#checkPanel[data-report="{name}"]').wait_for(state="visible")
    page.locator('#checkFrame[aria-busy="false"][data-freshness="current"] svg').first.wait_for(
        state="visible"
    )
    settle(page)


def plot_diagonal(page) -> list[tuple[float, float]]:
    """Bottom left to top right of the part of the check's plot the frame shows, inset 5%."""
    frame = page.locator("#checkFrame").bounding_box()
    plot = page.locator("#checkFrame svg").first.bounding_box()
    left, top = max(frame["x"], plot["x"]), max(frame["y"], plot["y"])
    right = min(frame["x"] + frame["width"], plot["x"] + plot["width"])
    bottom = min(frame["y"] + frame["height"], plot["y"] + plot["height"])
    dx, dy = 0.05 * (right - left), 0.05 * (bottom - top)
    return [(left + dx, bottom - dy), (right - dx, top + dy)]


def measure_check(page, cdp) -> float | None:
    """ms per move over ``MOVES`` moves: half over the Q-Q plot, half over A/E."""
    if page.locator(f'[data-assess-entry="{CHECK_PLOTS[0]}"]').count() == 0:
        return None
    if page.locator("#assessView").is_hidden():
        page.locator("#assessTab").click()
    half = MOVES // len(CHECK_PLOTS)
    costs = []
    for name in CHECK_PLOTS:
        open_check(page, name)
        costs.append(hover_cost(page, cdp, plot_diagonal(page), moves=half))
        page.mouse.move(0, 0)
    return statistics.mean(costs)


def measure_zoom(page, cdp, name: str = CHECK_PLOTS[0]) -> tuple[float | None, float | None]:
    """ms per wheel step zooming check ``name`` (the Q-Q plot) in and out, and per move of a
    drag panning it."""
    if page.locator(f'[data-assess-entry="{name}"]').count() == 0:
        return None, None
    if page.locator("#assessView").is_hidden():
        page.locator("#assessTab").click()
    open_check(page, name)
    if page.locator("#checkHome").count() == 0:
        return None, None
    x, y = centre(page.locator("#checkFrame svg").first.bounding_box())
    # A click makes the plot the chart the wheel works on.
    page.mouse.click(x, y)
    settle(page)
    before = task_seconds(cdp)
    for step in range(WHEEL_STEPS):
        page.mouse.wheel(0, -100 if step < WHEEL_STEPS // 2 else 100)
        settle(page)
    wheel = (task_seconds(cdp) - before) * 1000.0 / WHEEL_STEPS
    for _ in range(PAN_ZOOM_STEPS):
        page.mouse.wheel(0, -100)
        settle(page)
    page.mouse.move(x, y)
    page.mouse.down()
    pan = hover_cost(page, cdp, [(x - 60, y - 30), (x + 60, y + 30)], moves=PAN_MOVES)
    page.mouse.up()
    page.locator("#checkHome").click()
    settle(page)
    return wheel, pan


def measure_residuals(page, cdp) -> float | None:
    """ms per move over Residuals by input, where the page offers it."""
    if page.locator('[data-assess-entry="check_residuals"]').count() == 0:
        return None
    open_check(page, "check_residuals")
    cost = hover_cost(page, cdp, plot_diagonal(page))
    page.mouse.move(0, 0)
    return cost


def _open_overview(page) -> None:
    if page.locator("#assessView").is_hidden():
        page.locator("#assessTab").click()
    page.locator('[data-assess-entry="assess"]').click()
    page.locator("#assessOverview").wait_for(state="visible")


def measure_map(page, cdp) -> float | None:
    """ms per move over a residual map of the model's first two inputs, added from "+"."""
    if page.locator("#assessTab").count() == 0:
        return None
    _open_overview(page)
    plus = page.locator("#assessCards [data-plus]")
    if plus.count() == 0:
        return None
    plus.click()
    picker = page.locator("#graphPicker")
    row = picker.locator('[data-pick-kind="check_residual_map"]')
    if row.count() == 0 or row.get_attribute("aria-disabled") == "true":
        page.keyboard.press("Escape")
        return None
    row.click()
    for slot, index in ((0, 0), (1, 1)):
        picker.locator(f'.graph-input[data-slot="{slot}"]').nth(index).click()
    picker.locator('[data-picker="add"]').click()
    page.keyboard.press("Escape")
    entry = page.locator('#assessList [data-assess-entry^="check_residual_map:"]').first
    open_check(page, entry.get_attribute("data-assess-entry"))
    cost = hover_cost(page, cdp, plot_diagonal(page))
    page.mouse.move(0, 0)
    return cost


def measure_choice(page, cdp) -> float | None:
    """ms per open or close of the choice of graphs, ``SWITCHES`` times each."""
    if page.locator("#assessTab").count() == 0:
        return None
    _open_overview(page)
    plus = page.locator("#assessCards [data-plus]")
    if plus.count() == 0:
        return None
    picker = page.locator("#graphPicker")
    settle(page)
    before = task_seconds(cdp)
    for _ in range(SWITCHES):
        plus.click()
        picker.wait_for(state="visible")
        page.keyboard.press("Escape")
        picker.wait_for(state="hidden")
    settle(page)
    return (task_seconds(cdp) - before) * 1000.0 / (2 * SWITCHES)


def _split_steps(blocks: dict, steps: int) -> dict:
    """``blocks`` (a reliability body's steps, one list per field) cut into ``steps`` steps:
    each step split evenly across its x range, its weight and rows shared out, its other
    fields kept."""
    n = len(blocks["x_lo"])
    parts = [steps // n + (1 if j < steps % n else 0) for j in range(n)]
    out: dict[str, list] = {key: [] for key in blocks}
    for j, count in enumerate(parts):
        lo, hi = blocks["x_lo"][j], blocks["x_hi"][j]
        for k in range(count):
            for key, values in blocks.items():
                if key == "x_lo":
                    out[key].append(lo + (hi - lo) * k / count)
                elif key == "x_hi":
                    out[key].append(lo + (hi - lo) * (k + 1) / count)
                elif key in ("weight", "rows", "expected") and values[j] is not None:
                    out[key].append(values[j] / count)
                else:
                    out[key].append(values[j])
    return out


def force_mean_steps(page, steps: int) -> None:
    """Answer the page's ``/report`` for Mean reliability with its own body in ``steps`` steps."""

    def answer(route) -> None:
        if (route.request.post_data_json or {}).get("report") != "check_mean":
            route.continue_()
            return
        response = route.fetch()
        payload = response.json()
        for body in (payload.get("models") or {}).values():
            blocks = ((body or {}).get("reliability") or {}).get("blocks")
            if blocks and blocks.get("x_lo"):
                body["reliability"]["blocks"] = _split_steps(blocks, steps)
                body["cells"] = steps
                body["outside"] = sum(bool(v) for v in body["reliability"]["blocks"]["flagged"])
        route.fulfill(response=response, json=payload)

    page.route("**/report", answer)


def measure_mean(page, cdp) -> tuple[float | None, float | None, float | None]:
    """ms per move over Mean reliability, then per wheel step and per pan move zooming it."""
    if page.locator('[data-assess-entry="check_mean"]').count() == 0:
        return None, None, None
    if page.locator("#assessView").is_hidden():
        page.locator("#assessTab").click()
    open_check(page, "check_mean")
    hover = hover_cost(page, cdp, plot_diagonal(page))
    page.mouse.move(0, 0)
    wheel, pan = measure_zoom(page, cdp, "check_mean")
    return hover, wheel, pan


def measure_compare(page, cdp) -> tuple[float | None, float | None]:
    """ms per move over Edit against fit, added from "+", and per switch of its Mode."""
    if page.locator("#assessTab").count() == 0:
        return None, None
    _open_overview(page)
    plus = page.locator("#assessCards [data-plus]")
    if plus.count() == 0:
        return None, None
    plus.click()
    row = page.locator('#graphPicker [data-pick-kind="check_compare"]')
    if row.count() == 0 or row.get_attribute("aria-disabled") == "true":
        page.keyboard.press("Escape")
        return None, None
    row.click()
    page.keyboard.press("Escape")
    open_check(page, "check_compare:")
    hover = hover_cost(page, cdp, plot_diagonal(page))
    page.mouse.move(0, 0)
    modes = page.locator("#checkMeanControls button[data-mode]")
    if modes.count() < 2:
        return hover, None
    settle(page)
    before = task_seconds(cdp)
    for step in range(SWITCHES):
        mode = ("quantile", "mean")[step % 2]
        page.locator(f'#checkMeanControls button[data-mode="{mode}"]').click()
        page.locator(
            f'#checkMeanControls button[data-mode="{mode}"][aria-pressed="true"]'
        ).wait_for()
        settle(page)
    return hover, (task_seconds(cdp) - before) * 1000.0 / SWITCHES


def _as_counts(scores: dict, bars: int) -> dict:
    """``scores`` (a threshold body's ``ThresholdScores`` JSON) read at the whole numbers
    0 … ``bars`` − 1: each per-threshold curve takes its value at the nearest of the
    thresholds where every curve the body fills has one, so every bar is drawn, and UNC
    makes the last count the largest outcome."""
    n = len(scores["z"])
    curves = [
        values
        for key, values in scores.items()
        if key != "z" and isinstance(values, list) and len(values) == n
    ]
    filled = [values for values in curves if any(v is not None for v in values)]
    live = [j for j in range(n) if all(values[j] is not None for values in filled)]
    pick = [live[(i * len(live)) // bars] for i in range(bars)]
    out = dict(scores, z=list(range(bars)), lattice=True)
    for key, values in scores.items():
        if key != "z" and isinstance(values, list) and len(values) == n:
            out[key] = [values[j] for j in pick]
    if isinstance(scores.get("unc"), list):
        # UNC is zero from the largest outcome on, which the chart reads as the last count.
        out["unc"] = [0.25] * (bars - 1) + [0.0]
    return out


def force_threshold_bars(page, bars: int) -> None:
    """Answer the page's ``/report`` for both threshold views with their own body read at
    ``bars`` count thresholds (``_as_counts``)."""

    def answer(route) -> None:
        if (route.request.post_data_json or {}).get("report") not in THRESHOLD_REPORTS:
            route.continue_()
            return
        response = route.fetch()
        payload = response.json()
        for body in (payload.get("models") or {}).values():
            if body and body.get("scores"):
                body["scores"] = _as_counts(body["scores"], bars)
                body["cells"], body["kind"] = bars, "count"
                if "largest_count" in body:
                    body["largest_count"] = bars - 1
        route.fulfill(response=response, json=payload)

    page.route("**/report", answer)


def measure_threshold(page, cdp) -> tuple[float | None, float | None]:
    """ms per move over Calibration by threshold and over Edit against fit's By threshold
    mode, both added from "+" and read on open."""
    if page.locator("#assessTab").count() == 0:
        return None, None
    _open_overview(page)
    plus = page.locator("#assessCards [data-plus]")
    if plus.count() == 0:
        return None, None
    plus.click()
    card = page.locator('#graphPicker [data-pick-kind="check_threshold_calibration"]')
    if card.count() == 0:
        page.keyboard.press("Escape")
        return None, None
    card.click()
    page.locator('#graphPicker [data-pick-kind="check_compare"]').click()
    page.keyboard.press("Escape")
    open_check(page, "check_threshold_calibration:")
    calibration = hover_cost(page, cdp, plot_diagonal(page))
    page.mouse.move(0, 0)
    open_check(page, "check_compare:")
    page.locator('#checkMeanControls button[data-mode="threshold"]').click()
    page.locator('#checkFrame[aria-busy="false"][data-freshness="current"] svg').first.wait_for(
        state="visible"
    )
    page.locator("#checkFrame svg path.check-band-inner").first.wait_for(state="attached")
    settle(page)
    gain = hover_cost(page, cdp, plot_diagonal(page))
    page.mouse.move(0, 0)
    return calibration, gain


def run_threshold(browser, urls: dict[str, str], rate: float) -> dict[str, float | None]:
    """The threshold views at their own thresholds and at ``THRESHOLD_BARS``' count bars."""
    out = {}
    for bars in THRESHOLD_BARS:
        page = open_check_page(browser, urls["mean"])
        if bars is not None:
            force_threshold_bars(page, bars)
        with throttled(page, rate) as cdp:
            tag = bars or 200
            out[f"threshold_{tag}"], out[f"gain_{tag}"] = measure_threshold(page, cdp)
    return out


def measure_switch(page, cdp) -> tuple[float, int]:
    """ms per switch, and the ``/report`` requests the switches sent."""
    for name in ("validation", "cv"):
        open_report(page, name)
        wait_for_report(page, name)
    sent = []

    def count(request) -> None:
        if request.method == "POST" and request.url.split("?", 1)[0].endswith("/report"):
            sent.append(request.url)

    page.on("request", count)
    settle(page)
    before = task_seconds(cdp)
    for step in range(SWITCHES):
        name = ("validation", "cv")[step % 2]
        open_report(page, name)
        wait_for_report(page, name)
    settle(page)
    cost = (task_seconds(cdp) - before) * 1000.0 / SWITCHES
    page.remove_listener("request", count)
    return cost, len(sent)


def measure_drag(page, cdp) -> tuple[float, int]:
    """ms per move of a held Move-tool drag, and the ``/drag`` requests it sent.

    The drag is cancelled, not released, so the session keeps its curve for the next run.
    """
    page.locator("#editorTab").click()
    page.locator("#chart path.edited").first.wait_for()
    page.get_by_role("radiogroup", name="Chart tools").get_by_role(
        "radio", name="Move", exact=True
    ).click()
    wait_for_chart_to_fit(page)
    point = page.locator(f'#chart circle.point[data-index="{DRAG_LEVEL}"]')
    x, y = centre(point.bounding_box())
    sent = []

    def count(request) -> None:
        if request.method == "POST" and request.url.split("?", 1)[0].endswith("/drag"):
            sent.append(request.url)

    page.on("request", count)
    page.mouse.move(x, y)
    page.mouse.down()
    cost = hover_cost(page, cdp, [(x, y - 40), (x, y + 40)])
    page.dispatch_event("#chart", "pointercancel")
    page.mouse.up()
    settle(page)
    page.remove_listener("request", count)
    return cost, len(sent)


def measure_brush(page, cdp) -> float:
    """ms per move of a held Select-tool box from the plot's top left corner across the chart.

    The box is cancelled, not released, so the selection stays as it was for the next run.
    """
    page.get_by_role("radiogroup", name="Chart tools").get_by_role(
        "radio", name="Select", exact=True
    ).click()
    wait_for_chart_to_fit(page)
    plot = page.evaluate(
        """() => {
            const svg = document.querySelector('#chart');
            const box = svg.getBoundingClientRect();
            const { margin, innerW, innerH } = svg._scale;
            return { x: box.left + margin.left, y: box.top + margin.top, width: innerW, height: innerH };
        }"""
    )
    x, y = plot["x"] + 4, plot["y"] + 4
    page.mouse.move(x, y)
    page.mouse.down()
    cost = hover_cost(
        page, cdp, [(x + 20, y + 20), (x + plot["width"] - 8, y + plot["height"] - 8)]
    )
    page.dispatch_event("#chart", "pointercancel")
    page.mouse.up()
    settle(page)
    return cost


def measure_rule_drag(page, cdp) -> tuple[float, int]:
    """ms per move of a held drag of a picked rule's end, and the ``/stage`` requests it sent."""
    page.get_by_role("radiogroup", name="Chart tools").get_by_role(
        "radio", name="Select", exact=True
    ).click()
    page.locator('#featureList [data-term="age"]').click()
    page.wait_for_function("() => document.querySelector('#status')?.dataset.term === 'age'")
    wait_for_chart_to_fit(page)
    if page.locator("#chart .rule-bracket").count() == 0:
        box = page.evaluate(
            """() => {
                const svg = document.querySelector('#chart');
                const box = svg.getBoundingClientRect();
                const { margin, innerW, innerH } = svg._scale;
                return { x: box.left + margin.left, y: box.top + margin.top, width: innerW, height: innerH };
            }"""
        )
        page.mouse.move(box["x"] + 0.35 * box["width"], box["y"] + 2)
        page.mouse.down()
        page.mouse.move(box["x"] + 0.65 * box["width"], box["y"] + box["height"] - 2, steps=4)
        page.mouse.up()
        page.locator('button[data-rule="increasing"]').click()
    page.locator("#chart .rule-bracket").click()
    end = page.locator('#chart .rule-end[data-rule-end="hi"]')
    x, y = centre(end.bounding_box())
    sent = []

    def count(request) -> None:
        if _api(request) == "stage":
            sent.append(request.url)

    page.on("request", count)
    page.mouse.move(x, y)
    page.mouse.down()
    cost = hover_cost(page, cdp, [(x - 150, y), (x + 150, y)])
    page.dispatch_event("#chart", "pointercancel")
    page.mouse.up()
    settle(page)
    page.remove_listener("request", count)
    return cost, len(sent)


def _api(request) -> str | None:
    """The editor API route ``request`` names, None for one of the page's own files."""
    path = request.url.split("?", 1)[0].rsplit("/", 1)[-1]
    return path if request.method == "POST" or path == "state" else None


def open_term_page(browser, url: str, term: str, viewport: dict[str, int] = VIEWPORT):
    """A page on ``url`` with ``term`` selected and drawn."""
    page = browser.new_page(viewport=viewport)
    page.goto(f"{url}&test=1", wait_until="domcontentloaded")
    page.locator("#chart path.edited").first.wait_for()
    if page.locator("#status").get_attribute("data-term") != term:
        page.locator(f'#featureList [data-term="{term}"]').click()
        page.wait_for_function(
            "term => document.querySelector('#status')?.dataset.term === term", arg=term
        )
        page.locator("#chart path.edited").first.wait_for()
    try:
        wait_for_chart_to_fit(page, timeout=5000)
    except PlaywrightTimeoutError:
        # A SuperLSS switched from a categorical term to a spline keeps its drawing 4 px short
        # of its box, and never fits; the drags read the points' own screen positions.
        print(f"  the chart for {term} never fitted its box; measured as drawn", file=sys.stderr)
    return page


def measure_term_drag(page, cdp, *, panel: bool = False) -> tuple[float, list[str]]:
    """ms per move of a held Move-tool drag of the selected term's middle point, and the API
    requests sent during the moves; with ``panel``, once the distribution panel has drawn its
    ridges, which then preview the drag. The drag is cancelled, not released."""
    page.get_by_role("radiogroup", name="Chart tools").get_by_role(
        "radio", name="Move", exact=True
    ).click()
    wait_for_chart_to_fit(page)
    if panel:
        page.locator("#distributionPanel svg.distribution-ridges path").first.wait_for()
    points = page.locator("#chart circle.point")
    x, y = centre(points.nth(points.count() // 2).bounding_box())
    sent = []

    def count(request) -> None:
        if route := _api(request):
            sent.append(route)

    page.mouse.move(x, y)
    page.mouse.down()
    page.on("request", count)
    cost = hover_cost(page, cdp, [(x, y - 40), (x, y + 40)])
    page.remove_listener("request", count)
    page.dispatch_event("#chart", "pointercancel")
    page.mouse.up()
    settle(page)
    return cost, sent


def measure_explain(page, cdp) -> tuple[float, float, list[str]]:
    """ms per move of a drag of Explain's line across the plots, then of a hover across both
    plots, and the API requests sent during the drag's moves."""
    page.locator("#explainTab").click()
    page.locator("#riskPanel .risk-plots path.risk-line").first.wait_for()
    settle(page)
    box = page.locator("#riskPanel svg.risk-plots").bounding_box()
    left, right = box["x"] + 0.15 * box["width"], box["x"] + 0.85 * box["width"]
    y = box["y"] + 0.3 * box["height"]
    sent = []

    def count(request) -> None:
        if route := _api(request):
            sent.append(route)

    page.mouse.move(left, y)
    page.mouse.down()
    page.on("request", count)
    line = hover_cost(page, cdp, [(left, y), (right, y)])
    page.remove_listener("request", count)
    page.mouse.up()
    settle(page)
    top, bottom = box["y"] + 0.05 * box["height"], box["y"] + 0.95 * box["height"]
    hover = hover_cost(page, cdp, [(left, top), (right, bottom)])
    page.mouse.move(0, 0)
    return line, hover, sent


def measure_threshold_hover(page, cdp) -> float:
    """ms per move over Calibration by threshold, added from "+" and read on open."""
    _open_overview(page)
    page.locator("#assessCards [data-plus]").click()
    page.locator('#graphPicker [data-pick-kind="check_threshold_calibration"]').click()
    page.keyboard.press("Escape")
    open_check(page, "check_threshold_calibration:")
    cost = hover_cost(page, cdp, plot_diagonal(page))
    page.mouse.move(0, 0)
    return cost


def run_splice(browser, urls: dict[str, str], rate: float, side: str) -> dict[str, float]:
    """Every splice scenario on ``side``, "splice" or "lss", at CPU slowdown ``rate``."""
    out: dict[str, float] = {}
    for key, (session, term) in SPLICE_DRAGS[side].items():
        panel = key == "panel_preview"
        print(f"{rate:g}x {side}: {key} on {session} {term}", file=sys.stderr, flush=True)
        page = open_term_page(browser, urls[session], term)
        with throttled(page, rate) as cdp:
            out[key], out[f"{key}_requests"] = measure_term_drag(page, cdp, panel=panel)
    url = urls["layer" if side == "splice" else "lss"]
    page = open_check_page(browser, url)
    with throttled(page, rate) as cdp:
        out["explain_line"], out["explain_hover"], out["explain_line_requests"] = measure_explain(
            page, cdp
        )
    page = open_check_page(browser, url)
    with throttled(page, rate) as cdp:
        out["threshold_hover"] = measure_threshold_hover(page, cdp)
    return out


def splice_table(results: dict[float, dict[str, list[dict]]], sha: str, pairs: int) -> str:
    lines = [
        "| Scenario | CPU | gamma SuperLSS ms/move | splice ms/move | SuperLSS drift "
        "| gate | within |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, label, _unit in SPLICE_SCENARIOS:
        for rate, runs in results.items():
            lss, splice = _median(runs["lss"], key), _median(runs["splice"], key)
            drift = _drift(runs["lss"], runs["lss again"], key)
            if rate == 1:
                gate, within = f"≤ {BUDGET_MS}", splice <= BUDGET_MS
            else:
                bound = lss + drift
                gate, within = f"≤ {bound:.2f}", splice <= bound
            lines.append(
                f"| {label} | {rate:g}x | {_fmt(lss)} | {_fmt(splice)} | {_fmt(drift)} "
                f"| {gate} | {'yes' if within else 'no'} |"
            )
    sent = {
        key: Counter(
            route
            for runs in results.values()
            for side in runs.values()
            for run in side
            for route in run[f"{key}_requests"]
        )
        for key in ("body_drag", "exceedance_drag", "panel_preview", "explain_line")
    }
    lines += [
        "",
        "API requests sent from the press through the moves, by route, over every run: "
        + "; ".join(
            f"{key} " + (", ".join(f"/{route} {n}" for route, n in sorted(found.items())) or "none")
            for key, found in sent.items()
        )
        + ".",
        "",
        f"Tree {sha}; {pairs} SuperLSS/splice/SuperLSS runs per CPU rate, {MOVES} moves per "
        "drag or hover. Main-thread `TaskDuration` only, in headless Chromium's software "
        "renderer: raster and GPU work are not measured.",
    ]
    return "\n".join(lines) + "\n"


def open_page(browser, url: str):
    page = browser.new_page(viewport=VIEWPORT)
    page.goto(f"{url}&test=1", wait_until="domcontentloaded")
    page.locator("#chart path.edited").first.wait_for()
    if page.locator("#status").get_attribute("data-term") != DRAG_TERM:
        page.locator(f'#featureList [data-term="{DRAG_TERM}"]').click()
        page.wait_for_function(
            "term => document.querySelector('#status')?.dataset.term === term", arg=DRAG_TERM
        )
        page.locator("#chart path.edited").first.wait_for()
    wait_for_chart_to_fit(page)
    return page


@contextmanager
def throttled(page, rate: float):
    """A CDP session on ``page`` with metrics on and the CPU slowed by ``rate``."""
    with ExitStack() as resources:
        resources.callback(page.close)
        cdp = page.context.new_cdp_session(page)
        resources.callback(cdp.detach)
        cdp.send("Performance.enable")
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": rate})
        yield cdp
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": 1})


def open_check_page(browser, url: str):
    page = browser.new_page(viewport=VIEWPORT)
    page.goto(f"{url}&test=1", wait_until="domcontentloaded")
    page.locator("#chart path.edited").first.wait_for()
    return page


def run_once(
    browser, urls: dict[str, str], rate: float, only: str | None = None
) -> dict[str, float | int | None]:
    """Fresh pages on one tree's ``urls`` at CPU slowdown ``rate``: every scenario's cost,
    or with ``only`` the threshold views' or the Editor chart's gestures alone."""
    if only == "gesture":
        page = open_page(browser, urls["glm"])
        with throttled(page, rate) as cdp:
            drag, drags = measure_drag(page, cdp)
            brush = measure_brush(page, cdp)
        rest = {key: None for key, _label, _unit in SCENARIOS}
        return {**rest, "drag": drag, "brush": brush, "reports": 0, "drags": drags}
    if only == "rules":
        page = open_page(browser, urls["glm"])
        with throttled(page, rate) as cdp:
            drag, drags = measure_drag(page, cdp)
            rules, staged = measure_rule_drag(page, cdp)
        rest = {key: None for key, _label, _unit in SCENARIOS}
        return {**rest, "drag": drag, "rules": rules, "reports": 0, "drags": drags + staged}
    threshold = run_threshold(browser, urls, rate)
    if only == "threshold":
        rest = {key: None for key, _label, _unit in SCENARIOS if key not in threshold}
        return {**rest, **threshold, "reports": 0, "drags": 0}
    page = open_page(browser, urls["glm"])
    with throttled(page, rate) as cdp:
        legend = measure_legend(page, cdp)
        cards = measure_cards(page, cdp)
        switch, reports = measure_switch(page, cdp)
        drag, drags = measure_drag(page, cdp)
        brush = measure_brush(page, cdp)
    page = open_check_page(browser, urls["check"])
    with throttled(page, rate) as cdp:
        check = measure_check(page, cdp)
        zoom_wheel, zoom_pan = measure_zoom(page, cdp)
        residuals = measure_residuals(page, cdp)
        added_map = measure_map(page, cdp)
        choice = measure_choice(page, cdp)
    mean = {}
    for steps in MEAN_STEPS:
        page = open_check_page(browser, urls["mean"])
        force_mean_steps(page, steps)
        with throttled(page, rate) as cdp:
            hover, wheel, pan = measure_mean(page, cdp)
            mean |= {f"mean_{steps}": hover, f"mean_{steps}_wheel": wheel, f"mean_{steps}_pan": pan}
            if steps == MEAN_STEPS[0]:
                mean["compare"], mean["mode"] = measure_compare(page, cdp)
    return {
        **mean,
        **threshold,
        "drag": drag,
        "brush": brush,
        "legend": legend,
        "cards": cards,
        "check": check,
        "zoom_wheel": zoom_wheel,
        "zoom_pan": zoom_pan,
        "switch": switch,
        "residuals": residuals,
        "map": added_map,
        "choice": choice,
        "reports": reports,
        "drags": drags,
    }


def _median(runs: list[dict], key: str) -> float | None:
    values = [run[key] for run in runs if run[key] is not None]
    return statistics.median(values) if values else None


def _drift(first: list[dict], second: list[dict], key: str) -> float | None:
    gaps = [
        abs(a[key] - b[key])
        for a, b in zip(first, second, strict=True)
        if a[key] is not None and b[key] is not None
    ]
    return statistics.median(gaps) if gaps else None


def _fmt(value: float | None) -> str:
    return MISSING if value is None else f"{value:.2f}"


def table(
    results: dict[float, dict[str, list[dict]]], shas: dict[str, str], pairs: int, check: str
) -> str:
    lines = [
        "| Scenario | CPU | old ms/move | new ms/move | old-vs-old drift | budget 16.7 |",
        "|---|---|---|---|---|---|",
    ]
    for key, label, unit in SCENARIOS:
        for rate, runs in results.items():
            old, new, again = runs["old"], runs["new"], runs["old again"]
            new_median = _median(new, key)
            if unit in ("ms/switch", "ms/toggle", "ms/redraw"):
                within = "n/a, one click"
            elif new_median is None:
                within = MISSING
            else:
                within = "yes" if new_median <= BUDGET_MS else "no"
            name = label if unit == "ms/move" else f"{label} ({unit})"
            lines.append(
                f"| {name} | {rate:g}x | {_fmt(_median(old, key))} | {_fmt(new_median)} "
                f"| {_fmt(_drift(old, again, key))} | {within} |"
            )
    notes = []
    for rate, runs in results.items():
        counts = {
            side: [run["reports"] / SWITCHES for run in runs[side]] for side in ("old", "new")
        }
        notes.append(
            f"{rate:g}x: old {_fmt(statistics.median(counts['old']))}, "
            f"new {_fmt(statistics.median(counts['new']))}"
        )
    drags = sum(run["drags"] for runs in results.values() for side in runs.values() for run in side)
    lines += [
        "",
        "`/report` requests per switch, after each report's first visit (median over "
        f"{pairs} run{'s' if pairs != 1 else ''} a side): {'; '.join(notes)}.",
        "",
        f"Old tree {shas['old']}, new tree {shas['new']}, driver head {shas['head']}; "
        f"{pairs} old/new/old runs per CPU rate, {MOVES} moves per hover or drag, "
        f"{SWITCHES} switches, {WHEEL_STEPS} wheel steps and a {PAN_MOVES}-move pan; "
        f"the check plots on `{check}`, the mean cards on `mean_cards_session`. Main-thread `TaskDuration` only, in headless Chromium's "
        "software renderer: raster and GPU work are not measured."
        + (
            ""
            if drags == 0
            else f" The cancelled drags still sent {drags} `/drag` or `/stage` requests."
        ),
    ]
    return "\n".join(lines) + "\n"


def _tree(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not sep or name not in ("old", "new"):
        raise argparse.ArgumentTypeError("expected old=PATH or new=PATH")
    tree = Path(path).expanduser().resolve()
    if not (tree / "src" / "superglm").is_dir():
        raise argparse.ArgumentTypeError(f"{tree} has no src/superglm")
    return name, tree


def main_splice(args, trees: dict[str, Path], parser) -> int:
    if set(trees) != {"new"}:
        parser.error("--only splice reads one tree: give --tree new=PATH alone")
    from playwright.sync_api import sync_playwright

    tree = trees["new"]
    sessions = {
        "layer": ["splice_session", "layer"],
        "split": ["splice_session", "split"],
        "lss": ["gamma_lss_session"],
    }
    results: dict[float, dict[str, list[dict]]] = {}
    with ExitStack() as resources:
        urls = {
            kind: resources.enter_context(serve(tree, session))
            for kind, session in sessions.items()
        }
        playwright = resources.enter_context(sync_playwright())
        browser = playwright.chromium.launch(headless=True)
        resources.callback(browser.close)
        for rate in args.rates:
            runs: dict[str, list[dict]] = {"lss": [], "splice": [], "lss again": []}
            for pair in range(args.pairs):
                for name, side in (("lss", "lss"), ("splice", "splice"), ("lss again", "lss")):
                    runs[name].append(run_splice(browser, urls, rate, side))
                print(f"{rate:g}x: pair {pair + 1} of {args.pairs} done", file=sys.stderr)
            results[rate] = runs
    text = splice_table(results, head_sha(tree), args.pairs)
    print(text, end="")
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tree",
        type=_tree,
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="the old and the new source tree, as old=PATH and new=PATH",
    )
    parser.add_argument("--pairs", type=int, default=5, help="old/new/old runs per CPU rate")
    parser.add_argument(
        "--rates", type=float, nargs="+", default=[1.0, 4.0], help="CPU slowdowns to run at"
    )
    parser.add_argument(
        "--check-bundle",
        metavar="PATH",
        help="a saved SuperLSS {model, train, validation, cv} bundle for the check plots",
    )
    parser.add_argument(
        "--only",
        choices=["threshold", "gesture", "rules", "splice"],
        help="run the threshold views' or the Editor chart's gestures alone, a rule end's drag"
        " beside the point drag, or the splice's on --tree new=PATH",
    )
    parser.add_argument("--out", metavar="PATH", help="also write the table here as Markdown")
    args = parser.parse_args(argv)
    trees = dict(args.tree)
    if args.only == "splice":
        return main_splice(args, trees, parser)
    sessions = {
        "glm": ["poisson_cv_session"],
        "check": (
            ["bundle_session", str(Path(args.check_bundle).expanduser().resolve())]
            if args.check_bundle
            else ["pareto_lss_session"]
        ),
        "mean": ["mean_cards_session"],
    }
    if set(trees) != {"old", "new"}:
        parser.error("give both --tree old=PATH and --tree new=PATH")

    from playwright.sync_api import sync_playwright

    shas = {name: head_sha(tree) for name, tree in trees.items()} | {"head": head_sha(HEAD)}
    results: dict[float, dict[str, list[dict]]] = {}
    with ExitStack() as resources:
        urls = {
            name: {
                kind: resources.enter_context(serve(tree, session))
                for kind, session in sessions.items()
            }
            for name, tree in trees.items()
        }
        playwright = resources.enter_context(sync_playwright())
        browser = playwright.chromium.launch(headless=True)
        resources.callback(browser.close)
        for rate in args.rates:
            runs: dict[str, list[dict]] = {"old": [], "new": [], "old again": []}
            for pair in range(args.pairs):
                for side, tree in (("old", "old"), ("new", "new"), ("old again", "old")):
                    runs[side].append(run_once(browser, urls[tree], rate, args.only))
                print(f"{rate:g}x: pair {pair + 1} of {args.pairs} done", file=sys.stderr)
            results[rate] = runs
    text = table(results, shas, args.pairs, " ".join(sessions["check"]))
    print(text, end="")
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
