"""Draw the figures of ``docs/how-to/explain-one-prediction.md`` from that page's own code.

Run from the repository root::

    uv run --extra plotting python docs/scripts/explain_figures.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "how-to" / "explain-one-prediction.md"
IMAGES = ROOT / "docs" / "images" / "explain"


def main() -> None:
    blocks = re.findall(r"^```python\n(.*?)^```", PAGE.read_text(encoding="utf-8"), re.M | re.S)
    page: dict = {}
    exec(compile("\n".join(blocks), str(PAGE), "exec"), page)
    found, model = page["found"], page["model"]
    print(found.table().round(3).to_string(), page["both"].table(parameter="theta").to_string())
    IMAGES.mkdir(parents=True, exist_ok=True)
    one = found.plot(unit="rides", start="Reference hour", end="Saturday 14:00")
    one.savefig(IMAGES / "one_row.png", dpi=120)
    many = model.explain(page["X"], reference=page["reference"]).plot(start="the reference hour")
    many.savefig(IMAGES / "many_rows.png", dpi=120)


if __name__ == "__main__":
    main()
