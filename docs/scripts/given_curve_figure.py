"""Draw the figure of *A cap against last year's curve* in ``docs/how-to/constrain-a-smooth.md``.

Runs that section's own Python block and draws the model it fits. Run from the repository root::

    uv run --extra plotting python docs/scripts/given_curve_figure.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import superglm as sg

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "how-to" / "constrain-a-smooth.md"
IMAGE = ROOT / "docs" / "images" / "given-curve" / "cap.png"


def main() -> None:
    section = PAGE.read_text(encoding="utf-8").split("\n### A cap against last year's curve\n")[1]
    block = re.search(r"^```python\n(.*?)^```", section, re.MULTILINE | re.DOTALL)
    page = {"np": np, "pd": pd, "C": sg.Constraint.fit}
    exec(compile(block[1], str(PAGE), "exec"), page)
    print(page["ratio"].min(), page["ratio"].max())
    free = sg.SuperGLM(family="poisson", terms=[sg.s("age")]).fit_reml(
        page["drivers"], page["y_this"]
    )
    with plt.style.context(str(ROOT / "docs" / "_static" / "superglm.mplstyle")):
        fig, ax = plt.subplots(figsize=(8.0, 3.8), layout="constrained")
        x, last = page["then"].x, page["then"].relativity
        ax.fill_between(x, 0.9 * last, 1.1 * last, color="#d7d9de", label="Within 10% of last year")
        without = free.term_inference("age", with_se=False).relativity
        ax.plot(x, without, color="#6B7280", linestyle="--", label="This year, without the cap")
        ax.plot(x, page["now"].relativity, color="#2E5AAC", label="This year, with the cap")
        ax.set(title="Relativity of age (simulated)", xlabel="age")
        ax.legend()
        IMAGE.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(IMAGE)


if __name__ == "__main__":
    main()
