"""Time a 50-fold walk-forward run for ``docs/how-to/test-a-forecast-over-time.md``.

Uses 1,000 rows per date, three smooth curves, ``cluster="date"``, ``horizon=21`` and
``discrete=True``. Each fold trains on 750 dates (750,000 rows), leaves 20 dates out and tests one
date. Run from the repository root on a quiet machine with the fit mode (pin ``OMP_NUM_THREADS=1``
and matching BLAS variables for one-core timings)::

    uv run python docs/scripts/walk_forward_time.py update     # about 20 s
    uv run python docs/scripts/walk_forward_time.py fit_reml   # about 2.5 min
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import superglm as sg

DATES, ROWS = 750 + 20 + 50, 1000


def main(mode: str, folds: int = 50) -> None:
    rng = np.random.default_rng(4)
    date, n = np.repeat(np.arange(DATES), ROWS), DATES * ROWS
    df = pd.DataFrame({"date": date, **{name: rng.random(n) for name in "abc"}})
    curves = (0.3 * np.sin(6 * df["a"]) + 0.2 * df["b"] ** 2).to_numpy()
    y = curves + 0.3 * rng.standard_normal(DATES)[date] + rng.standard_normal(n)
    terms = [sg.s(name) for name in "abc"]
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster="date", horizon=21, discrete=True)

    def walk(rows, cv) -> tuple[float, float]:
        wall, processor = time.perf_counter(), time.process_time()
        sg.cross_validate(model, df[rows], y[rows], cv=cv, fit_mode=mode)
        return time.perf_counter() - wall, time.process_time() - processor

    walk(date < 60, sg.WalkForward(test=1, train=35))  # Compiles.
    wall, processor = walk(date < DATES - 50 + folds, sg.WalkForward(test=1, train=750))
    print(f"{mode}: {folds} folds in {wall:.1f} s, processor time {processor:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
