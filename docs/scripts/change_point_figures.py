"""Draw the figures of *A stretch end the fit finds* in ``docs/how-to/constrain-a-smooth.md``.

Runs that section's own Python blocks, on the book they simulate, and draws the model each
one fits. Run from the repository root::

    uv run --extra plotting python docs/scripts/change_point_figures.py

The figures go to ``docs/images/change-points/``, and the paragraphs the page quotes are printed.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "how-to" / "constrain-a-smooth.md"
STYLE = ROOT / "docs" / "_static" / "superglm.mplstyle"
IMAGES = ROOT / "docs" / "images" / "change-points"
BLUE, INK, GREY = "#2E5AAC", "#15171C", "#6B7280"
# The most a position may be worse than the best and still be drawn in its place.
TOP = 12.0
# Each block's figure, and what its curve does on either side of the position.
FIGURES = {
    "turn": ("falls", "rises"),
    "bend": ("speeds up", "slows down"),
    "knee": ("rises", "level"),
}


def fitted_models() -> list:
    """The model each block of the section fits, in the page's order."""
    section = PAGE.read_text(encoding="utf-8").split("\n## A stretch end the fit finds\n")[1]
    section = section.split("\n## ")[0]
    namespace, models = {}, []
    for block in re.findall(r"^```python\n(.*?)^```", section, re.MULTILINE | re.DOTALL):
        exec(compile(block, str(PAGE), "exec"), namespace)
        if "model" in namespace:
            models.append(namespace.pop("model"))
    return models


def draw(model, words: tuple[str, str], path: Path) -> None:
    (found,) = model.change_points
    (name,) = found.terms
    term = model.term_inference(name, with_se=False)
    near = np.array([x in found.about_as_well for x in found.candidates])
    at, worse = np.array(found.candidates), np.array(found.criterion)

    fig, (curve, search) = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
    curve.plot(term.x, term.relativity, color=BLUE)
    curve.margins(y=0.14)
    curve.axvline(found.position, color=INK, linewidth=1.2)
    foot = curve.get_xaxis_transform()
    curve.plot(at[near], np.zeros(near.sum()), "|", ms=14, mew=2, color=INK, transform=foot)
    for x, word in zip((term.x[0], term.x[-1]), words, strict=True):
        curve.text(0.5 * (x + found.position), 0.93, word, color=GREY, ha="center", transform=foot)
    curve.set(title=f"Relativity of {name} (simulated)", xlabel=name)

    in_place = worse <= TOP
    search.axhline(found.cutoff, color=GREY, linewidth=1.0, linestyle="--")
    x, side = (at[0], "left") if near[-1] else (at[-1], "right")
    search.text(x, found.cutoff + 0.2, "3.84 worse than the best", color=GREY, ha=side)
    above = in_place & ~near
    search.plot(at[above], worse[above], "o", ms=7, mfc="white", mec=GREY)
    search.plot(at[~in_place], np.full((~in_place).sum(), TOP), "^", ms=7, mfc="white", mec=GREY)
    search.plot(at[near], worse[near], "o", ms=8, color=BLUE)
    used = worse[found.candidates.index(found.position)]
    search.plot([found.position], [used], "o", ms=15, mfc="none", mec=INK, mew=1.5)
    search.annotate("used", (found.position, used), (12, -3), textcoords="offset points", color=INK)
    search.set(title="How much worse each position fits", xlabel=f"position on {name}")
    search.set_ylim(-0.9, TOP + 0.6)
    search.set_xlim(*curve.get_xlim())
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    with plt.style.context(str(STYLE)):
        for model, (name, words) in zip(fitted_models(), FIGURES.items(), strict=True):
            print(f"{name}: {' '.join(model.change_points[0].sentences)}")
            draw(model, words, IMAGES / f"{name}.png")


if __name__ == "__main__":
    main()
