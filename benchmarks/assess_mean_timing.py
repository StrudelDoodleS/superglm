"""Process time of Assess's evidence at 120,000 held-out rows, old source tree against new.

    benchboard run-timed assess_mean 30 -- uv run python benchmarks/assess_mean_timing.py \\
        --tree old=.claude/worktrees/master --tree new=. --out FILE

Each tree runs in its own subprocesses, with ``PYTHONPATH=<tree>/src`` and this interpreter,
every thread pool pinned to one core, so only the editor's source differs. A run builds the
same seeded books (fitted on 8,000 rows, read on ``--rows`` held-out rows) and, for each, an
editor session with an edit, and times on a fresh widget each time, as ``time.process_time``
of the widget's own ``/report`` call:

- **first open**: Validation, then every default check the model offers, in the tree's
  ``CHECK_REPORTS`` order, one after another on one widget, as the overview asks them; each
  item and the running total to the last default card;
- **Validation**: the first item of that sequence, with the edit compared, so a tree that
  pairs the change (the ± SE) pays for it there;
- **mean cards** (a tree that has them): Mean reliability, Exceedance reliability at the 90th
  percentile of the response, and Edit against fit, each alone on a fresh widget, the fitted
  model's held-out pass included.

The books are a GammaLS, a LogNormalLS and a negative binomial SuperLSS of the same Mean
(``x`` smooth, ``g`` four levels), and a Poisson SuperGLM of the same shape for Validation.
The edit halves the Mean's curve in ``x`` about its mean (the GLM's curve in ``x``).

Each run first does the same on 2,000 rows, untimed, so one-off costs fall outside. The runs
go old, new, old again, ``--repeats`` times; the table gives each side's best and
the old-against-old drift, the median gap between an old run and the one after its new run.
This is a benchmark, not a test: nothing here asserts on time.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HEAD = Path(__file__).resolve().parents[1]
ONE_CORE = {
    name: "1"
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
        "RAYON_NUM_THREADS",
    )
}
FIT_ROWS = 8_000
FAMILIES = ("GammaLS", "LogNormalLS", "NegativeBinomialLS")


def _child(rows: int) -> dict[str, float]:
    """Every timed item of one run on the tree this interpreter imports, after the same run on
    2,000 rows has paid the process's one-off costs (imports, compiled kernels)."""
    _measure(2_000)
    return _measure(rows)


def _measure(rows: int) -> dict[str, float]:
    """Every timed item on books of ``rows`` held-out rows."""
    import time
    import warnings

    import numpy as np
    import pandas as pd

    import superglm as sg
    from superglm.editor import EditorSession, checks
    from superglm.editor.cv import InForce
    from superglm.editor.widget import EditorWidget

    warnings.simplefilter("ignore")
    rng = np.random.default_rng(20261203)
    n = FIT_ROWS + rows
    X = pd.DataFrame({"x": rng.uniform(0, 1, n), "g": rng.choice(list("abcd"), n)})
    mean = np.exp(1.0 + 0.5 * np.sin(2 * np.pi * X["x"]) + 0.3 * (X["g"] == "b")).to_numpy()
    responses = {
        "GammaLS": rng.gamma(1 / 0.36, mean * 0.36),
        "LogNormalLS": mean * np.exp(0.5 * rng.normal(size=n) - 0.125),
        "NegativeBinomialLS": rng.negative_binomial(2.0, 2.0 / (2.0 + mean / 10)).astype(float),
        "Poisson GLM": rng.poisson(mean).astype(float),
    }
    fit_X, held_X = X.iloc[:FIT_ROWS], X.iloc[FIT_ROWS:].reset_index(drop=True)
    graph_arguments = getattr(checks, "GRAPH_ARGUMENTS", {})
    timed: dict[str, float] = {}

    def model_for(name):
        y = responses[name][:FIT_ROWS]
        if name == "Poisson GLM":
            features = {"x": sg.Spline(n_knots=8), "g": sg.Categorical(base="first")}
            return sg.SuperGLM(family="poisson", selection_penalty=0.0, features=features).fit(
                fit_X, y
            ), "x"
        family = getattr(sg, name)()
        spread = family.theta if name == "NegativeBinomialLS" else family.scale
        spec = sg.SuperLSS(family, family.mean(sg.s("x", k=8), sg.cat("g")), spread(sg.cat("g")))
        return spec.fit(fit_X, y, lambdas={"mean:x#wiggle": 1.0}), "mean:x"

    def widget_for(name, model, term):
        y = responses[name]
        session = EditorSession.from_model(
            model,
            train_data=(fit_X, y[:FIT_ROWS]),
            validation_data=(held_X, y[FIT_ROWS:]),
        )
        curve = np.asarray(session.terms[term].edited_log_effect, dtype=float)
        session.set_values(term, np.arange(curve.size), curve.mean() + 0.5 * (curve - curve.mean()))
        return EditorWidget(session)

    def ask(widget, report, inputs=None):
        with widget._lock:
            revision = widget.session.model_revision
            token = InForce.of(widget.session).token
        extra = {} if inputs is None else {"inputs": inputs}
        started = time.process_time()
        payload = widget._report(
            report, model_revision=revision, in_force=token, request_sequence=1, **extra
        )
        return time.process_time() - started, payload

    for name in (*FAMILIES, "Poisson GLM"):
        model, term = model_for(name)
        widget = widget_for(name, model, term)
        try:
            offered = set(checks.offered_checks(model))
            total = 0.0
            for report in ("validation", *[r for r in checks.CHECK_REPORTS if r in offered]):
                seconds, _ = ask(widget, report)
                total += seconds
                timed[f"{name} · open · {report}"] = seconds
            timed[f"{name} · open · total to the last default card"] = total
        finally:
            widget.close()
        threshold = float(np.quantile(responses[name][FIT_ROWS:], 0.9))
        for report, inputs in (
            ("check_mean", None),
            ("check_exceedance", [repr(threshold)]),
            ("check_compare", []),
        ):
            if report not in offered or (inputs is not None and report not in graph_arguments):
                continue
            widget = widget_for(name, model, term)
            try:
                timed[f"{name} · alone · {report}"] = ask(widget, report, inputs)[0]
            finally:
                widget.close()
    return timed


def _run(tree: Path, rows: int) -> dict[str, float]:
    env = dict(os.environ, PYTHONPATH=str(tree / "src"), **ONE_CORE)
    done = subprocess.run(
        [sys.executable, __file__, "--child", str(rows)],
        cwd=HEAD,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def _table(runs: dict[str, list[dict[str, float]]], trees: dict[str, Path], rows: int) -> str:
    order = (*runs["new"], *runs["old"])
    items = list(dict.fromkeys(key for run in order for key in run))
    lines = [
        "| Item | old best s | new best s | new − old | old-vs-old drift |",
        "|---|---|---|---|---|",
    ]
    for item in items:
        best = {
            side: min((run[item] for run in side_runs if item in run), default=None)
            for side, side_runs in runs.items()
        }
        gaps = [
            abs(a[item] - b[item])
            for a, b in zip(runs["old"], runs["old again"], strict=True)
            if item in a and item in b
        ]
        diff = None if best["old"] is None or best["new"] is None else best["new"] - best["old"]
        lines.append(
            f"| {item} | {_fmt(best['old'])} | {_fmt(best['new'])} | "
            f"{'—' if diff is None else f'{diff:+.2f}'} | "
            f"{_fmt(statistics.median(gaps) if gaps else None)} |"
        )
    lines += [
        "",
        f"Process time, one core, {rows:,} held-out rows; old {trees['old']}, new {trees['new']}; "
        f"best of {len(runs['new'])} runs a side, old and new interleaved.",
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tree", type=_tree, action="append", metavar="NAME=PATH")
    parser.add_argument("--rows", type=int, default=120_000, help="held-out rows")
    parser.add_argument("--repeats", type=int, default=3, help="old/new/old runs")
    parser.add_argument("--child", type=int, metavar="ROWS", help=argparse.SUPPRESS)
    parser.add_argument("--out", metavar="PATH", help="also write the table here as Markdown")
    args = parser.parse_args(argv)
    if args.child is not None:
        print(json.dumps(_child(args.child)))
        return 0
    trees = dict(args.tree or [])
    if set(trees) != {"old", "new"}:
        parser.error("give both --tree old=PATH and --tree new=PATH")
    runs: dict[str, list[dict[str, float]]] = {"old": [], "new": [], "old again": []}
    for repeat in range(args.repeats):
        for side, tree in (("old", "old"), ("new", "new"), ("old again", "old")):
            runs[side].append(_run(trees[tree], args.rows))
        print(f"run {repeat + 1} of {args.repeats} done", file=sys.stderr)
    text = _table(runs, trees, args.rows)
    print(text, end="")
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
