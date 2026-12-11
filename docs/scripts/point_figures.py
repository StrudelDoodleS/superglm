"""Draw the figure of *A jump or a kink* in ``docs/how-to/specify-features.md``.

Runs that section's own Python block and prints its summary. Run from the repository root::

    uv run --extra plotting python docs/scripts/point_figures.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import superglm as sg

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "how-to" / "specify-features.md"
IMAGE = ROOT / "docs" / "images" / "points" / "jump_and_kink.png"
BLUE, GREY, LIGHT = "#2E5AAC", "#6B7280", "#B9BEC7"


def main() -> None:
    section = PAGE.read_text(encoding="utf-8").split("\n### A jump or a kink\n")[1]
    block = re.search(r"^```python\n(.*?)^```", section, re.MULTILINE | re.DOTALL)
    page: dict = {}
    exec(compile(block.group(1), str(PAGE), "exec"), page)
    df, y, model = page["df"], page["y"], page["model"]
    plain = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[sg.s("age")])
    plain.fit_reml(df, y)

    curve, alone = (m.term_inference("age", with_se=False) for m in (model, plain))
    jump = model.change_points[0].position
    x = np.insert(curve.x, np.searchsorted(curve.x, jump), np.nan)
    relativity = np.insert(curve.relativity, np.searchsorted(curve.x, jump), np.nan)
    average = df.assign(y=y).groupby("age").y.mean() / np.exp(model.result.intercept)
    with plt.style.context(str(ROOT / "docs" / "_static" / "superglm.mplstyle")):
        fig, ax = plt.subplots(figsize=(8.0, 3.8))
        ax.plot(average.index, average, "o", ms=4, color=LIGHT, label="Average at each age")
        ax.plot(alone.x, alone.relativity, "--", color=GREY, label="The spline alone")
        ax.plot(x, relativity, color=BLUE, label="With a jump at 25 and a kink at 65")
        ax.set(title="Relativity of age (simulated)", xlabel="age")
        ax.legend(loc="upper center")
        IMAGE.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(IMAGE)


if __name__ == "__main__":
    main()
