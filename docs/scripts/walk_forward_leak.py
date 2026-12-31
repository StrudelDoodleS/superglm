"""NEON: What the gap of ``WalkForward`` is for, in ``docs/how-to/test-a-forecast-over-time.md``.

facts: simulated tables of 240 dates of 20 shares. Three signals of each share move slowly and pay
nothing; the response is the share's return over the next 21 days, so a share's responses on
neighbouring dates share most of their days. One model is walked over the last 100 dates twice, on
120 dates a fold: with ``gap=0`` and with 20 dates left out. The score is the correlation of the
held-out predictions with what happened, over the 20 shares of a date, averaged over the dates. Run
from the repository root with the model (``horizon`` or ``plain``) and the number of tables; 60 take
about 5 minutes on one core::

    uv run python docs/scripts/walk_forward_leak.py horizon 60
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Iterable

import numpy as np
import pandas as pd

import superglm as sg

DATES, SHARES, AHEAD = 240, 20, 21
SIGNALS = ["value", "size", "trend"]
MODELS = {"horizon": {"cluster": "date", "horizon": AHEAD}, "plain": {}}


def simulated(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    signals = rng.normal(size=(DATES, SHARES, 3))
    for t in range(1, DATES):
        signals[t] = 0.98 * signals[t - 1] + 0.2 * signals[t]
    daily = rng.normal(0, 0.01, (DATES + AHEAD, SHARES)) + rng.normal(0, 0.006, (DATES + AHEAD, 1))
    total = np.vstack([np.zeros(SHARES), daily.cumsum(axis=0)])
    df = pd.DataFrame(signals.reshape(-1, 3), columns=SIGNALS)
    df["date"] = np.repeat(pd.bdate_range("2024-01-01", periods=DATES), SHARES)
    df["ahead"] = (total[AHEAD:] - total[:-AHEAD])[:DATES].ravel()
    return df


def score(df: pd.DataFrame, model: str, gap: int) -> float:
    """Mean correlation, over the shares of a date, of held-out predictions with the outcome."""
    asked = sg.SuperGLM(family="gaussian", terms=[*map(sg.s, SIGNALS)], **MODELS[model])
    found = sg.cross_validate(
        asked,
        df,
        df["ahead"],
        cv=sg.WalkForward(test=5, train=120, gap=gap),
        groups=df["date"],
        fit_mode="fit_reml",
        return_oof=True,
    )
    last = df["date"] > df["date"].unique()[-101]  # The same dates with either gap.
    dates = df[last].assign(predicted=found.oof_predictions[last]).groupby("date")
    return float(np.mean([one["predicted"].corr(one["ahead"]) for _, one in dates]))


def study(model: str, seeds: Iterable[int]) -> np.ndarray:
    """One row a table: the score without a gap and with 20 dates left out."""
    return np.array([[score(df, model, gap) for gap in (0, 20)] for df in map(simulated, seeds)])


def report(found: np.ndarray) -> None:
    for name, scores in zip(("gap=0", "20 dates left out"), found.T, strict=True):
        error = scores.std(ddof=1) / np.sqrt(len(scores))
        print(f"{name:18} correlation {scores.mean():6.3f}, standard error {error:.3f}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")  # NEON: few equal clusters carry each curve; not the point.
    report(study(sys.argv[1], range(int(sys.argv[2]))))
