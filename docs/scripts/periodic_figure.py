"""Draw the figure of *Months, weekdays and hours* in ``docs/how-to/specify-features.md``.

Simulates the 5,000-policy monthly book with the median year-end step among 20 seeds
(seed 1003) and draws two years side by side, comparing an open ``Spline()`` against
a closed ``Spline(period=12)``. Run from the repository root::

    uv run --extra plotting python docs/scripts/periodic_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import superglm as sg

ROOT = Path(__file__).resolve().parents[2]
IMAGE = ROOT / "docs" / "images" / "periodic" / "two_years.png"
BLUE, RED, LIGHT = "#2E5AAC", "#C0392B", "#9AA0A6"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _truth(month: np.ndarray) -> np.ndarray:
    """Return the simulated true log-relativity at ``month``."""
    return 0.35 * np.cos(2.0 * np.pi * (month - 0.5) / 12.0)


def main() -> None:
    rng = np.random.default_rng(1003)
    n = 5_000
    month = rng.integers(1, 13, n).astype(float)
    exposure = rng.uniform(0.2, 1.0, n)
    claims = rng.poisson(exposure * 0.12 * np.exp(_truth(month)))
    df = pd.DataFrame({"month": month})
    offset = np.log(exposure)

    open_model = sg.SuperGLM(
        family="poisson", features={"month": sg.Spline()}, selection_penalty=0.0
    ).fit_reml(df, claims, offset=offset)
    closed_model = sg.SuperGLM(
        family="poisson", features={"month": sg.Spline(period=12)}, selection_penalty=0.0
    ).fit_reml(df, claims, offset=offset)

    x = np.linspace(1.0, 24.0, 700)
    at = np.arange(1.0, 13.0)

    def log_curve(fitted, values):
        frame = pd.DataFrame({"month": np.asarray(values, dtype=float)})
        return np.log(np.asarray(fitted.predict(frame, offset=np.zeros(len(frame)))))

    wrapped = (x - 1e-9) % 12.0 + 1e-9
    open_mean = log_curve(open_model, at).mean()
    closed_mean = log_curve(closed_model, at).mean()
    open_y = log_curve(open_model, wrapped) - open_mean
    open_y[(x > 12.0) & (x < 13.0)] = np.nan
    closed_y = log_curve(closed_model, x) - closed_mean

    with plt.style.context(str(ROOT / "docs" / "_static" / "superglm.mplstyle")):
        fig, ax = plt.subplots(figsize=(8.6, 3.8), layout="constrained")
        ax.plot(x, np.exp(_truth(x)), color=LIGHT, lw=2.5, label="True season")
        ax.plot(x, np.exp(open_y), color=RED, ls="--", label="Open Spline(), repeated across years")
        ax.plot(x, np.exp(closed_y), color=BLUE, label="Closed Spline(period=12)")
        ax.axvline(12.5, color="#B9BEC7", ls=":", lw=1.2)
        ax.text(12.65, 0.56, "New Year join", color="#6B7280", fontsize=9, va="bottom")
        ax.set_xticks(np.arange(1, 25), [MONTHS[(i - 1) % 12][0] for i in range(1, 25)])
        ax.set_ylim(0.52, 2.15)
        ax.set(
            title="Monthly relativity across two years (5,000 simulated policies)",
            xlabel="Month (Year 1, then Year 2)",
            ylabel="Relativity",
        )
        ax.legend(loc="upper center", ncol=3)
        IMAGE.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(IMAGE, dpi=150)

    open_ends = np.exp(log_curve(open_model, [12.0, 1.0]) - open_mean)
    closed_ends = np.exp(log_curve(closed_model, [12.0, 1.0]) - closed_mean)
    print(
        f"open Dec={open_ends[0]:.3f} Jan={open_ends[1]:.3f} "
        f"(log step {np.log(open_ends[1] / open_ends[0]):.4f}); "
        f"closed Dec={closed_ends[0]:.3f} Jan={closed_ends[1]:.3f} "
        f"(log step {np.log(closed_ends[1] / closed_ends[0]):.4f})"
    )


if __name__ == "__main__":
    main()
