"""Main-thread cost of a drag while the editor's distribution panel previews it.

Opens the editor tests' GammaLS case in headless Chromium, chooses the CV's
``age`` curve in the Handles tool, scrolls the distribution panel into view
with the handles still on screen, and drags one handle: 30 warm-up moves, then
``--moves`` timed ones, one per animation frame. It runs once at each CPU
throttling rate (CDP ``Emulation.setCPUThrottlingRate``), on a fresh page.

Before the press the page must be ready to preview, as the page itself checks
before it draws a drag frame (``preview`` in
``app/views/distribution_controller.js``): the panel in view by
the page's own rule (an IntersectionObserver on the column, 60 px off its
foot), a readout drawn, the term in force, and the panel's last reply the one
for that term, answered, with nothing else asked or changing. Each condition
is read from the page and the network, never from the app's own variables, and
recorded at the press (``at_press``); ``--no-gate`` presses without waiting, to
show which one a page misses.

The cost of a move is the growth of Chromium's ``TaskDuration`` metric (CDP
``Performance.getMetrics``: wall time of every task on the renderer's main
thread) from just before the move to the first task after the frame it
produced, less the same loop's cost with no move (``idle``). Headless software
rendering does not measure raster or GPU work, so this is script, style,
layout and paint recording only. Compare against the 16.7 ms frame budget.

A page whose curve moved while its panel did not redraw measured no preview:
it is marked, left out of ``summary``, and fails the run unless
``--allow-no-preview``.

Run it from the tree under test, which supplies ``tests/_lss_editor_fixtures.py``::

    uv run python benchmarks/editor_panel_drag.py --out drag.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from playwright.sync_api import sync_playwright  # noqa: E402
from tests._lss_editor_fixtures import gamma_case, open_case  # noqa: E402

import superglm  # noqa: E402

TERM = "scale:age"
WARM_UP = 30
GATE_SECONDS = 20.0
PINS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "SUPERGLM_BLAS_THREADS",
)
READOUTS = (
    "() => [...document.querySelectorAll('#distributionPanel text.dist-readout')]"
    ".map(e => e.textContent).join('|')"
)
CURVE = "() => document.querySelector('#chart path.edited')?.getAttribute('d')"
# The first task after the frame that follows: the frame's script, style, layout and paint are done.
AFTER_FRAME = "() => new Promise(done => requestAnimationFrame(() => setTimeout(done, 0)))"
# What the page shows of its readiness to preview. A new observer with the page's root and margin
# reports at once whether the panel is in view by the page's rule.
PROBE = """term => new Promise(done => {
  const column = document.querySelector('.plot-column');
  const panel = document.querySelector('#distributionPanel');
  const io = new IntersectionObserver(([entry]) => {
    io.disconnect();
    done({
      in_view: entry.isIntersecting,
      scroll_top: column.scrollTop,
      column_bottom: column.getBoundingClientRect().bottom,
      panel_top: panel.getBoundingClientRect().top,
      panel_hidden: panel.hidden,
      readouts: panel.querySelectorAll('text.dist-readout').length,
      term: document.querySelector('#status')?.dataset.term ?? null,
      term_listed: Boolean(document.querySelector(`#featureList [data-term="${CSS.escape(term)}"]`)),
      mutation: window.__superglmTest?.mutationStatus() ?? null,
    });
  }, { root: column, rootMargin: '0px 0px -60px 0px' });
  io.observe(panel);
})"""


class _Network:
    """Every /distribution request the page sends, in order, with its term and answer."""

    def __init__(self, page) -> None:
        self.sent: list[dict] = []
        self._open: dict[object, dict] = {}
        self.errors: list[str] = []
        page.on("request", self._request)
        page.on("requestfinished", self._finished)
        page.on("requestfailed", self._failed)
        page.on("pageerror", lambda error: self.errors.append(str(error)))

    def _request(self, request) -> None:
        if request.method != "POST" or not request.url.split("?")[0].endswith("/distribution"):
            return
        entry = {"term": (request.post_data_json or {}).get("feature"), "t": time.monotonic()}
        entry["status"] = None
        self.sent.append(entry)
        self._open[request] = entry

    def _finished(self, request) -> None:
        entry = self._open.pop(request, None)
        if entry is not None:
            response = request.response()
            entry["status"] = None if response is None else response.status

    def _failed(self, request) -> None:
        entry = self._open.pop(request, None)
        if entry is not None:
            entry["status"] = "failed"

    def matches(self) -> bool:
        """The panel's last reply answered ``TERM``, and nothing is still asked."""
        return (
            not self._open
            and bool(self.sent)
            and self.sent[-1]["term"] == TERM
            and self.sent[-1]["status"] == 200
        )


def _state(page, network: _Network) -> dict:
    state = page.evaluate(PROBE, TERM)
    state["request_matches"] = network.matches()
    state["requests"] = [(entry["term"], entry["status"]) for entry in network.sent]
    state["ready"] = bool(
        state["in_view"]
        and not state["panel_hidden"]
        and state["readouts"] > 0
        and state["term"] == TERM
        and state["term_listed"]
        and state["mutation"] != "running"
        and state["request_matches"]
    )
    return state


def _gate(page, network: _Network) -> float:
    """Seconds until the page is ready to preview; raises if it never is."""
    start = time.monotonic()
    while not _state(page, network)["ready"]:
        if time.monotonic() - start > GATE_SECONDS:
            raise RuntimeError(f"the page was never ready to preview: {_state(page, network)}")
        page.evaluate(AFTER_FRAME)
    # Whatever the page scheduled when it became ready has run.
    page.evaluate(AFTER_FRAME)
    page.evaluate(AFTER_FRAME)
    return time.monotonic() - start


def _open(page, widget) -> None:
    page.goto(f"{widget.app_url}&test=1", wait_until="domcontentloaded")
    page.locator("#chart path.edited").first.wait_for()
    toggle = page.locator("#featureList").get_attribute("data-open") == "false"
    if toggle:
        page.locator("#featureListToggle").click()
    page.locator(f'#featureList [data-term="{TERM}"]').click()
    if toggle:
        page.locator("#featureListToggle").click()
    page.wait_for_function(
        "term => document.querySelector('#status')?.dataset.term === term", arg=TERM
    )
    page.get_by_role("radiogroup", name="Chart tools").get_by_role(
        "radio", name="Handles", exact=True
    ).click()
    page.locator("#chart .control-handle").first.wait_for()
    page.evaluate(
        "document.querySelector('.plot-column').scrollTo({top: 200, behavior: 'instant'})"
    )
    page.locator("#distributionPanel text.dist-readout").first.wait_for()
    page.evaluate(AFTER_FRAME)


def _task_seconds(cdp) -> dict[str, float]:
    metrics = {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}
    return {k: metrics[k] for k in ("TaskDuration", "ScriptDuration", "LayoutDuration")}


def _loop(page, cdp, positions, move: bool) -> list[dict[str, float]]:
    costs = []
    for x, y in positions:
        before = _task_seconds(cdp)
        if move:
            page.mouse.move(x, y)
        page.evaluate(AFTER_FRAME)
        after = _task_seconds(cdp)
        costs.append({k: 1e3 * (after[k] - before[k]) for k in before})
    return costs


def _costs(costs: list[dict[str, float]], idle: float) -> dict:
    task = [c["TaskDuration"] - idle for c in costs]
    ordered = sorted(task)
    return {
        "mean_ms": statistics.fmean(task),
        "median_ms": statistics.median(task),
        "p95_ms": ordered[int(0.95 * (len(ordered) - 1))],
        "max_ms": ordered[-1],
        "script_mean_ms": statistics.fmean(c["ScriptDuration"] for c in costs),
        "layout_mean_ms": statistics.fmean(c["LayoutDuration"] for c in costs),
        "over_budget": sum(t > 1e3 / 60 for t in task),
    }


def _measure(browser, rate: float, moves: int, gate: bool) -> dict:
    session = open_case(gamma_case())
    widget = session.widget(mode="server")
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    try:
        network = _Network(page)
        _open(page, widget)
        opened = _state(page, network)
        cdp = page.context.new_cdp_session(page)
        cdp.send("Performance.enable")
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": rate})
        gate_seconds = _gate(page, network) if gate else None
        idle = _loop(page, cdp, [(0.0, 0.0)] * 40, move=False)
        idle_ms = statistics.median(c["TaskDuration"] for c in idle)
        box = page.locator("#chart .control-handle").nth(2).bounding_box()
        x, y0 = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        # A triangle wave of 20 px either way, 2 px a move, so the handle stays on the chart.
        path = [(x, y0 + 2.0 * (10 - abs((i + 10) % 40 - 20))) for i in range(WARM_UP + moves)]
        at_press = _state(page, network)
        before, curve, asked = page.evaluate(READOUTS), page.evaluate(CURVE), len(network.sent)
        page.mouse.move(x, y0)
        page.mouse.down()
        _loop(page, cdp, path[:WARM_UP], move=True)
        timed = _loop(page, cdp, path[WARM_UP:], move=True)
        redrawn = page.evaluate(READOUTS) != before
        curve_moved = page.evaluate(CURVE) != curve
        during = len(network.sent) - asked
        at_release = _state(page, network)
        page.mouse.up()
        return {
            "rate": rate,
            "moves": moves,
            "gated": gate,
            "gate_seconds": gate_seconds,
            "idle_loop_ms": idle_ms,
            "curve_moved_during_drag": curve_moved,
            "panel_redrawn_during_drag": redrawn,
            "no_preview": curve_moved and not redrawn,
            "requests_during_drag": during,
            "page_errors": network.errors,
            "opened": opened,
            "at_press": at_press,
            "at_release": at_release,
            **_costs(timed, idle_ms),
            "per_move_task_ms": [c["TaskDuration"] for c in timed],
        }
    finally:
        page.close()
        widget.close()


def _summary(runs: list[dict]) -> dict:
    """Each rate's previewed pages, averaged; a page that did not preview is left out."""
    summary = {}
    for rate in sorted({run["rate"] for run in runs}):
        kept = [run for run in runs if run["rate"] == rate and not run["no_preview"]]
        summary[f"{rate:g}x"] = {
            "pages": len(kept),
            "left_out": sum(run["rate"] == rate and run["no_preview"] for run in runs),
            **(
                {
                    key: statistics.fmean(run[key] for run in kept)
                    for key in ("mean_ms", "median_ms", "p95_ms", "max_ms")
                }
                if kept
                else {}
            ),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--moves", type=int, default=120)
    parser.add_argument("--rates", type=float, nargs="*", default=[1.0, 4.0])
    parser.add_argument("--no-gate", action="store_true", help="press without waiting to be ready")
    parser.add_argument("--allow-no-preview", action="store_true")
    args = parser.parse_args()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    gamma_case()
    report = {
        "commit": commit,
        "superglm": superglm.__file__,
        "python": sys.executable,
        "pins": {name: os.environ.get(name) for name in PINS},
        "runs": [],
    }
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            for rate in args.rates:
                run = _measure(browser, rate, args.moves, gate=not args.no_gate)
                report["runs"].append(run)
                press = run["at_press"]
                print(
                    f"{rate:.0f}x  mean {run['mean_ms']:.2f}  median {run['median_ms']:.2f}  "
                    f"p95 {run['p95_ms']:.2f}  max {run['max_ms']:.2f} ms/move  "
                    f"over 16.7 ms: {run['over_budget']}  idle {run['idle_loop_ms']:.2f}  "
                    f"curve moved {run['curve_moved_during_drag']}  "
                    f"panel redrawn {run['panel_redrawn_during_drag']}  "
                    f"errors {len(run['page_errors'])}  requests {run['requests_during_drag']}  "
                    f"at press: in view {press['in_view']} request matches "
                    f"{press['request_matches']} term {press['term']}"
                    + ("  NO PREVIEW" if run["no_preview"] else ""),
                    flush=True,
                )
        finally:
            browser.close()
    report["summary"] = _summary(report["runs"])
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    failed = sum(run["no_preview"] for run in report["runs"])
    if failed and not args.allow_no_preview:
        sys.exit(f"{failed} page(s) did not preview the drag; see {args.out}")


if __name__ == "__main__":
    main()
