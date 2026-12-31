"""Time a full refit against ``SuperGLM.update``: the table in ``docs/how-to/update-with-new-rows.md``.

750 dates of simulated rows, three curves, ``cluster="date"`` and ``horizon=21``. Each run fits on
749 dates, takes the 750th with ``update`` (the first time it also squeezes the rows it holds) and
then takes that date again several times with ``replace=True``, which costs what a later night
costs. Run from the repository root, on a quiet machine, with the number of rows a date::

    uv run python docs/scripts/nightly_update.py 1000   # 750,000 rows, about 15 s
    uv run python docs/scripts/nightly_update.py 4000   # 3 million rows, about 1 min
"""

from __future__ import annotations

import pickle
import sys
import time

import numpy as np
import pandas as pd

import superglm as sg

DATES = 750


def simulated(rows: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return ``rows`` rows a date of three columns, and a response with noise shared by a date."""
    rng = np.random.default_rng(4)
    date, n = np.repeat(np.arange(DATES), rows), DATES * rows
    frame = pd.DataFrame({"date": date, **{name: rng.random(n) for name in "abc"}})
    curve = 0.3 * np.sin(6 * frame["a"]) + 0.2 * frame["b"] ** 2
    noise = 0.3 * rng.standard_normal(DATES)[date] + rng.standard_normal(n)
    return frame, curve.to_numpy() + noise


def seconds(run) -> float:
    start = time.perf_counter()
    run()
    return time.perf_counter() - start


def main(rows: int) -> None:
    frame, y = simulated(rows)
    old, new = frame["date"] < DATES - 1, frame["date"] == DATES - 1
    terms = [sg.s(name) for name in "abc"]
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster="date", horizon=21, discrete=True)
    whole = min(seconds(lambda: model.fit_reml(frame, y)) for _ in range(3))
    for _ in range(2):  # The first round also compiles.
        model.fit_reml(frame[old], y[old])
        first = seconds(lambda: model.update(frame[new], y[new], last=DATES))
    later = min(seconds(lambda: model.update(frame[new], y[new], replace=True)) for _ in range(5))
    print(f"rows {DATES * rows:,}")
    print(f"fit_reml on all of them  {whole:.2f} s")
    print(f"the first update         {first:.2f} s")
    print(f"each later update        {later:.2f} s")
    size = len(pickle.dumps(model)) / 1e6
    print(
        f"the saved model          {size:.0f} MB, for a frame of {frame.memory_usage().sum() / 1e6:,.0f} MB"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
