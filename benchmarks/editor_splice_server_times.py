"""Server times of a splice in the browser editor, against a gamma SuperLSS on the same rows.

    uv run python benchmarks/editor_splice_server_times.py [--methods split layer] [--out FILE]

Informational, not a gate: nothing here asserts on time. Each session is the one the browser
suite and ``editor_pointer_cost.py --only splice`` serve, from ``tests.editor.assess_table``:
``splice_session("split")`` and ``splice_session("layer")`` (the stage-5 mock-up's generator,
24,000 training rows, 6,000 held out) and ``gamma_lss_session()`` on the same rows. The fits
are made before any clock starts.

For each session, twice in one process (round 1 pays one-time costs such as numba's first
compile; round 2 is warm), it times, over the widget's own local server:

- ``sg.edit``: opening the fitted model;
- the first ``GET /state`` and its bytes;
- an edit commit: ``POST /drag`` on a body term, then ``POST /summary`` (the card's payload);
- materialising the edited splice, statistics and predictor variants, called directly so no
  cache answers them;
- Explain's first requests: ``POST /distribution`` on the edited term and ``POST /risk``;
- ``POST /report`` Validation on the 6,000 held-out rows;
- the overview's six checks on the 6,000 held-out rows, first ask and cached.

The thread settings the process sees are printed beside the table, so a pinned run and an
unpinned one can be told apart.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
import warnings
from pathlib import Path

HEAD = Path(__file__).resolve().parents[1]
if str(HEAD) not in sys.path:
    sys.path.insert(0, str(HEAD))

from tests.editor.assess_table import (  # noqa: E402
    _fitted_splice,
    fit_gamma_lss,
    gamma_lss_session,
    splice_session,
)

CHECKS = ("check_ae", "check_mean", "check_pit", "check_residuals", "check_calibration", "check_qq")
TERM = {"split": "body.mean:group", "layer": "body.mean:group", "lss": "mean:group"}
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def _send(widget, path: str, payload=None) -> tuple[float, int, object]:
    """Seconds, response bytes and decoded JSON of one request to ``widget``'s server."""
    request = urllib.request.Request(
        f"{widget.url}{path}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"X-SuperGLM-Editor-Token": widget._token, "Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        body = response.read()
    seconds = time.perf_counter() - start
    if response.status != 200:
        raise RuntimeError(f"{path} answered {response.status}")
    return seconds, len(body), json.loads(body)


def _clock(call):
    start = time.perf_counter()
    result = call()
    return time.perf_counter() - start, result


def measure(kind: str) -> dict[str, float | int | None]:
    """One round of every timing on a new session of ``kind``: "split", "layer" or "lss"."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "lss":
            fit_gamma_lss()
            opened, session = _clock(gamma_lss_session)
        else:
            _fitted_splice(kind)
            opened, session = _clock(lambda: splice_session(kind))
    out: dict[str, float | int | None] = {"open_s": opened}
    widget = session.widget(mode="server")
    try:
        out["state_s"], out["state_bytes"], _state = _send(widget, "/state")
        term = TERM[kind]
        out["drag_s"], _n, _body = _send(
            widget, "/drag", {"term": term, "indices": [2], "delta": 0.05}
        )
        out["summary_s"], out["summary_bytes"], _body = _send(
            widget, "/summary", {"source": "in_force"}
        )
        out["materialise_statistics_s"] = out["materialise_predictor_s"] = None
        if kind != "lss":
            from superglm.editor.apply import model_for_split_scoring

            request = session.capture_materialization_request()
            out["materialise_statistics_s"], _model = _clock(
                lambda: session._materialize_current_statistics(request)
            )
            out["materialise_predictor_s"], _model = _clock(
                lambda: model_for_split_scoring(request.base_model, request.terms, request.dataset)
            )
        out["distribution_s"], _n, _body = _send(widget, "/distribution", {"feature": term})
        out["risk_s"], _n, _body = _send(widget, "/risk", {"risks": [{}]})
        out["validation_s"], _n, _body = _send(widget, "/report", {"report": "validation"})
        for ask in ("first", "cached"):
            total = 0.0
            for check in CHECKS:
                seconds, _n, _body = _send(widget, "/report", {"report": check})
                out[f"{check}_{ask}_s"] = seconds
                total += seconds
            out[f"checks_{ask}_s"] = total
    finally:
        widget.close()
    return out


ROWS = (
    ("open_s", "`sg.edit` open", "s"),
    ("state_s", "first `/state`", "s"),
    ("state_bytes", "first `/state` bytes", "bytes"),
    ("drag_s", "edit commit: `/drag`", "s"),
    ("summary_s", "edit commit: `/summary` (the card)", "s"),
    ("summary_bytes", "`/summary` bytes", "bytes"),
    ("materialise_statistics_s", "materialise the edit, statistics", "s"),
    ("materialise_predictor_s", "materialise the edit, predictor", "s"),
    ("distribution_s", "Explain: `/distribution`", "s"),
    ("risk_s", "Explain: `/risk`", "s"),
    ("validation_s", "Validation, 6,000 rows", "s"),
    ("checks_first_s", "six checks, 6,000 rows, first ask", "s"),
    ("checks_cached_s", "six checks, cached", "s"),
    *(
        (f"{check}_{ask}_s", f"`{check}`, {ask}", "s")
        for check in CHECKS
        for ask in ("first", "cached")
    ),
)


def _cell(value, unit: str) -> str:
    if value is None:
        return "—"
    return f"{int(value):,}" if unit == "bytes" else f"{value:.3f}"


def table(results: dict[str, list[dict]]) -> str:
    kinds = list(results)
    head = " | ".join(f"{kind} round {n}" for kind in kinds for n in (1, 2))
    lines = [f"| Server step | {head} |", "|---|" + "---|" * (2 * len(kinds))]
    for key, label, unit in ROWS:
        cells = " | ".join(_cell(run[key], unit) for kind in kinds for run in results[kind])
        lines.append(f"| {label} ({unit}) | {cells} |")
    threads = ", ".join(f"{name}={os.environ.get(name, 'unset')}" for name in THREADS)
    lines += [
        "",
        f"Rounds 1 and 2 in one process each; round 1 pays one-time costs. {threads}; "
        f"{os.cpu_count()} CPUs seen.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--methods", nargs="+", default=["split", "layer"], choices=["split", "layer"]
    )
    parser.add_argument("--no-lss", action="store_true", help="leave out the SuperLSS column")
    parser.add_argument("--out", metavar="PATH", help="also write the table here as Markdown")
    args = parser.parse_args(argv)
    kinds = [*args.methods, *([] if args.no_lss else ["lss"])]
    results = {kind: [measure(kind), measure(kind)] for kind in kinds}
    text = table(results)
    print(text, end="")
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
