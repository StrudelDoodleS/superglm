"""Time the editor's distribution panel and one-risk requests for every scalar SuperLSS family.

Each family of the editor tests' example table is fitted once on 400 rows: a
smooth of ``age`` and a ``region`` factor of twelve levels on the first
parameter, a smooth of ``age`` on the second, and an intercept on any other.
The script opens the fit in the editor and times, as the server answers them,
``widget._distribution("region")`` (a twelve-row panel) and ``widget._risk`` on
eight risks, unedited and after one edit to the second parameter's ``age``
curve. Each is run once to warm up and then timed ``--repeats`` times; the
median, the minimum and the payload's JSON size are written to ``--out``.

It calls only the widget's methods, so it runs on any tree with the editor;
run it from the tree under test, whose ``tests/_lss_editor_fixtures.py``
supplies the family table::

    uv run python benchmarks/editor_panel_request.py --out panel.json

Pin every thread pool to one (see docs/development/benchmark-baselines.md).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from tests._lss_editor_fixtures import _SCALAR_LAWS  # noqa: E402

import superglm  # noqa: E402
from superglm import SuperLSS, cat, s  # noqa: E402
from superglm.editor import edit  # noqa: E402
from superglm.editor.io import jsonable  # noqa: E402

N_ROWS = 400
REGIONS = tuple(f"R{index:02d}" for index in range(12))
# Unequal frequencies, so the panel's rows carry unequal weight; they sum to one.
_FREQUENCIES = np.array([20, 15, 12, 10, 9, 8, 7, 6, 5, 4, 2, 2], dtype=np.float64) / 100.0
_LOCATION = np.linspace(-0.4, 0.5, len(REGIONS))
RISKS = [
    {"age": age, "region": region}
    for age, region in zip(
        (20.0, 28.0, 35.0, 44.0, 52.0, 61.0, 73.0, 86.0),
        ("R00", "R03", "R05", "R07", "R01", "R09", "R11", "R04"),
        strict=True,
    )
]


def _fit(name: str) -> tuple[SuperLSS, pd.DataFrame, np.ndarray]:
    """``name``'s family fitted on rows drawn from its own law, as the editor tests draw them."""
    cls, options, natural, sampler = _SCALAR_LAWS[name]
    family = cls(**options)
    rng = np.random.default_rng(20261114)
    X = pd.DataFrame({"age": rng.uniform(18.0, 90.0, N_ROWS)})
    region = rng.choice(len(REGIONS), size=N_ROWS, p=_FREQUENCIES)
    X["region"] = np.array(REGIONS)[region]
    wave = np.sin(np.pi * (X["age"].to_numpy() - 18.0) / 72.0)
    theta = np.tile(np.asarray(natural, dtype=np.float64), (N_ROWS, 1))
    theta[:, 0] *= np.exp(0.3 * wave + 0.5 * _LOCATION[region])
    theta[:, 1] *= np.exp(0.2 * wave)
    if sampler is None:
        y = np.asarray(family.quantile(rng.uniform(0.005, 0.995, N_ROWS), theta), np.float64)
    else:
        y = sampler(rng, theta)
    terms = ((s("age", k=5), cat("region")), (s("age", k=4),))
    helpers = getattr(family, "_predictor_helpers", {})
    predictors = [
        getattr(family, helpers.get(spec.name, spec.name))(*(terms[i] if i < len(terms) else ()))
        for i, spec in enumerate(family.parameters)
    ]
    model = SuperLSS(family, *predictors).fit_reml(X, y, outer="efs+newton")
    return model, X, y


def _time(call, repeats: int) -> dict:
    """One warm-up call, then ``repeats`` timed ones; the payload's size as the server sends it.

    After an edit the warm-up call (``first_ms``) also builds the edited model, as the first
    request after every landed edit does.
    """
    start = time.perf_counter()
    payload = call()
    first = 1e3 * (time.perf_counter() - start)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        payload = call()
        times.append(1e3 * (time.perf_counter() - start))
    body = json.dumps(jsonable(payload), allow_nan=False).encode("utf-8")
    return {
        "first_ms": first,
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "times_ms": times,
        "bytes": len(body),
        "drawn": _drawn(payload),
    }


def _drawn(payload: dict) -> bool:
    """Whether the reply carries something to draw rather than one sentence."""
    return not (payload.get("empty_reason") or payload.get("reason"))


def _edit(session, family) -> str:
    """Raise the second parameter's ``age`` curve by 0.2 on the link scale everywhere."""
    second = family.parameters[1].name
    key = next(k for k in session.terms if k.split(":", 1) == [second, "age"])
    session.select_indices(key, list(range(session.terms[key].size)))
    session.shift(key, 0.2)
    return key


def _run(name: str, repeats: int) -> dict:
    model, X, y = _fit(name)
    session = edit(model, train_data=(X, y, None, None))
    widget = session.widget(mode="server")
    try:
        result = {
            "unedited": {
                "panel": _time(lambda: widget._distribution("region"), repeats),
                "risk": _time(lambda: widget._risk(RISKS), repeats),
            }
        }
        result["edited_term"] = _edit(session, model.family)
        result["edited"] = {
            "panel": _time(lambda: widget._distribution("region"), repeats),
            "risk": _time(lambda: widget._risk(RISKS), repeats),
        }
    finally:
        widget.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--families", nargs="*", default=list(_SCALAR_LAWS))
    args = parser.parse_args()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    report = {
        "commit": commit,
        "python": platform.python_version(),
        "interpreter": sys.executable,
        "superglm": superglm.__file__,
        "pins": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "NUMBA_NUM_THREADS",
                "POLARS_MAX_THREADS",
                "SUPERGLM_BLAS_THREADS",
            )
        },
        "rows": N_ROWS,
        "levels": len(REGIONS),
        "risks": len(RISKS),
        "repeats": args.repeats,
        "families": {},
    }
    for name in args.families:
        report["families"][name] = _run(name, args.repeats)
        row = report["families"][name]
        print(
            f"{name:24s} "
            + "  ".join(
                f"{state[:2]}-{kind} {row[state][kind]['median_ms']:7.1f} ms "
                f"(first {row[state][kind]['first_ms']:6.1f}) "
                f"{row[state][kind]['bytes'] / 1e3:6.1f} kB"
                + ("" if row[state][kind]["drawn"] else " (empty)")
                for state in ("unedited", "edited")
                for kind in ("panel", "risk")
            ),
            flush=True,
        )
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
