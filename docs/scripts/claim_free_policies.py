"""Run the Python blocks of ``docs/how-to/check-claim-free-policies.md`` and print their outputs.

Reads the ``python`` fences directly from the page, executes them sequentially in one
namespace, and prints each block followed by the value of its final expression. The
``text`` blocks on the page are copied from this output, and
``tests/docs/test_claim_free_policies_guide.py`` verifies that the page matches the stored
output in ``tests/fixtures/claim_free_policies_output.txt``.

Fetch both public datasets first from the repository root (about five minutes on one core)::

    uv run python scripts/fetch_fremtpl.py --dest data/
    uv run python scripts/fetch_spanish_books.py --dest data/
    uv run python docs/scripts/claim_free_policies.py > tests/fixtures/claim_free_policies_output.txt

The page's blocks receive three preloaded datasets: ``train`` and ``test`` (the French
motor dataset ``freMTPL2freq``, OpenML 41214 CC0, with claims recounted from
``freMTPL2sev``, OpenML 41215 CC0, split 80%/20% at random); ``people`` and ``held_out``
(the Spanish health portfolio from ``spanish_books.py``, split 80%/20% by whole policy);
and ``book`` (60,000 simulated policies with known claim frequency and severity).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import spanish_books

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "how-to" / "check-claim-free-policies.md"
CODE = re.compile(r"^```python\n(.*?)^```$", re.S | re.M)
SEED = 20261224


def motor(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = ROOT / "examples" / "fremtpl2_data.py"
    spec = importlib.util.spec_from_file_location("fremtpl2_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = module.load_corrected_freq(str(data_dir))
    numeric = ["DrivAge", "VehAge", "BonusMalus", "VehPower", "Exposure"]
    book = raw[numeric].astype(float)
    book["LogDensity"], book["LogExposure"] = np.log(raw["Density"]), np.log(raw["Exposure"])
    for column in ("Area", "VehBrand", "VehGas", "Region"):
        book[column] = raw[column].astype(str)
    book["claims"] = raw["ClaimNb"].astype(float)
    return split(book, np.arange(len(book)))


def health(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    spanish_books.DATA = data_dir
    book = spanish_books.load_health()
    frame = book.X.assign(services=book.y, policy=book.keys["policy"])
    frame["Exposure"], frame["LogExposure"] = book.exposure, np.log(book.exposure)
    return split(frame, book.keys["policy"])


def split(frame: pd.DataFrame, key: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``frame`` 80%/20% by unique ``key`` values so every key stays on one side."""
    names, code = np.unique(key, return_inverse=True)
    out = (np.random.default_rng(SEED).permutation(len(names)) % 5 == 0)[code]
    return frame[~out].reset_index(drop=True), frame[out].reset_index(drop=True)


def made_up(n: int = 60_000) -> pd.DataFrame:
    """Simulate ``n`` policies with quarter-, half- or full-year exposure and gamma claim costs (CV 0.9)."""
    rng = np.random.default_rng(11)
    age, area = rng.uniform(18, 80, n), rng.choice(list("ABCD"), n)
    exposure = rng.choice([0.25, 0.5, 1.0], n)
    level = pd.Series(area)
    rate = np.exp(-2.0 + 0.9 * np.exp(-(((age - 18) / 12) ** 2)))
    rate *= np.exp(level.map({"A": 0.0, "B": 0.2, "C": 0.4, "D": 0.6}).to_numpy())
    mean = 1.5 * np.exp(0.004 * (age - 18))
    mean *= level.map({"A": 1.0, "B": 1.1, "C": 1.0, "D": 1.3}).to_numpy()
    claimed = rng.random(n) < -np.expm1(-exposure * rate)
    cost = np.where(claimed, rng.gamma(1 / 0.9**2, mean * 0.9**2), 0.0)
    return pd.DataFrame({"age": age, "area": area, "exposure": exposure, "cost": cost})


def run(code: str, names: dict[str, Any]) -> None:
    """Run one block in ``names`` and print its last expression."""
    tree = ast.parse(code)
    last = tree.body.pop() if isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, PAGE.name, "exec"), names)
    if last is not None:
        value = eval(compile(ast.Expression(last.value), PAGE.name, "eval"), names)
        if value is not None:
            print(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="freMTPL2's files")
    parser.add_argument(
        "--health-dir", type=Path, default=None, help="if the health file is elsewhere"
    )
    args = parser.parse_args()
    pd.set_option("display.width", 110, "display.max_columns", 12, "display.max_rows", 60)
    names: dict[str, Any] = {"book": made_up()}
    names["train"], names["test"] = motor(args.data_dir)
    names["people"], names["held_out"] = health(args.health_dir or args.data_dir)
    for number, code in enumerate(CODE.findall(PAGE.read_text(encoding="utf-8")), start=1):
        print(f"=== block {number}\n{code}--- output", flush=True)
        run(code, names)


if __name__ == "__main__":
    main()
