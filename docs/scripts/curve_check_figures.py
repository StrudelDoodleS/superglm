"""Build the figure and print the numbers for *Check the size of a curve*.

Uses the public French motor dataset ``freMTPL2freq`` (OpenML 41214, CC0) with
claims recounted from ``freMTPL2sev`` (OpenML 41215, CC0) via
``examples/fremtpl2_data.py``. From the repository root::

    uv run python scripts/fetch_fremtpl.py --dest data/
    uv run python docs/scripts/curve_check_figures.py

Pass ``--data-dir`` if the parquet files live elsewhere. Fits a Poisson GAM of
claim counts with log exposure as offset, four 10-function curves, and brand,
region and fuel as categorical factors. Writes
``docs/images/curve-check/curve_check.png`` and reports five-fold held-out
deviance savings (seed 20261224).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import superglm as sg

ROOT = Path(__file__).resolve().parents[2]
IMAGE = ROOT / "docs" / "images" / "curve-check" / "curve_check.png"
CURVES = ["DrivAge", "VehAge", "BonusMalus", "LogDensity"]
FACTORS = ["VehBrand", "Region", "VehGas"]
SEED = 20261224
GREY, BLUE, ORANGE, INK = "#8a8a8a", "#257de0", "#f47230", "#191919"


def load_book(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    path = ROOT / "examples" / "fremtpl2_data.py"
    spec = importlib.util.spec_from_file_location("fremtpl2_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    df = module.load_corrected_freq(str(data_dir)).reset_index(drop=True)
    X = df[["DrivAge", "VehAge", "BonusMalus"]].astype(float)
    X["LogDensity"] = np.log(df.Density.to_numpy(float))
    X[FACTORS] = df[FACTORS].astype(str)
    return X, df.ClaimNb.to_numpy(float), np.log(df.Exposure.to_numpy(float))


def fit(X: pd.DataFrame, y: np.ndarray, offset: np.ndarray, **typed) -> sg.SuperGLM:
    features = {column: sg.Spline(k=10) for column in CURVES}
    features |= {column: sg.Categorical() for column in FACTORS} | typed
    model = sg.SuperGLM(family="poisson", selection_penalty=0, features=features, discrete=True)
    return model.fit_reml(X, y, offset=offset)


def held_off(X: pd.DataFrame, values: list[str]) -> pd.DataFrame:
    """Add the categorical factor ``apart`` beside the unchanged curve for named ``BonusMalus`` values."""
    label = X["BonusMalus"].map("{:.10g}".format)
    return X.assign(apart=label.where(label.isin(values), "other"))


def deviance(y: np.ndarray, mu: np.ndarray) -> float:
    log_term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return 2.0 * float(np.sum(log_term - (y - mu)))


def named(table: pd.DataFrame) -> list[str]:
    text = table.set_index("term").loc["BonusMalus", "try"]
    return json.loads(text.removeprefix("specials="))


def left_out(X: pd.DataFrame, y: np.ndarray, offset: np.ndarray, out: np.ndarray) -> list[float]:
    """Return held-out deviance saved on ``out`` by holding off named values and by a 115-function curve."""
    small = fit(X[~out], y[~out], offset[~out])
    apart = held_off(X, named(small.curve_check()))
    typed = fit(apart[~out], y[~out], offset[~out], apart=sg.Categorical(base="other"))
    large = fit(X[~out], y[~out], offset[~out], BonusMalus=sg.Spline(k=115))
    base = deviance(y[out], small.predict(X[out], offset=offset[out]))
    return [
        base - deviance(y[out], model.predict(rows[out], offset=offset[out]))
        for model, rows in ((typed, apart), (large, X))
    ]


def rings(ax: plt.Axes, boxes: list[tuple[str, tuple[float, float, float, float]]]) -> None:
    """Print pixel ring geometry for ``marked-chart.js`` from ``(kind, (x0, x1, y0, y1))`` data boxes."""
    height = ax.figure.canvas.get_width_height()[1]
    for number, (kind, (x0, x1, y0, y1)) in enumerate(boxes, start=1):
        (left, low), (right, high) = ax.transData.transform([(x0, y0), (x1, y1)])
        cx, cy = (left + right) / 2, height - (low + high) / 2
        rx, ry = (right - left) / 2 + 14, (high - low) / 2 + 14
        ring = {"id": number, "kind": kind, "cx": cx, "cy": cy, "rx": rx, "ry": ry}
        ring |= {"r": 0, "bx": cx, "by": cy - ry - 24}
        print(json.dumps({key: v if isinstance(v, str) else round(v) for key, v in ring.items()}))


def draw(X: pd.DataFrame, y: np.ndarray, offset: np.ndarray, small, large, specials) -> None:
    """Draw the two-panel Bonus-Malus figure (actual-to-expected left, refitted curve and held-off values right)."""
    rows = pd.DataFrame({"v": X["BonusMalus"], "y": y, "mu": small.predict(X, offset=offset)})
    book = rows.assign(years=np.exp(offset)).groupby("v").sum().loc[50:100]
    ratio, off = book.y / book.mu, book.index.map("{:g}".format).isin(specials)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for mask, colour in ((~off, GREY), (off, ORANGE)):
        ax.vlines(
            book.index[mask],
            (ratio - 2 * np.sqrt(book.y) / book.mu)[mask],
            (ratio + 2 * np.sqrt(book.y) / book.mu)[mask],
            color=colour,
            lw=1.2,
        )
        ax.scatter(book.index[mask], ratio[mask], 8 + np.sqrt(book.years[mask]) / 4, color=colour)
    # Annotate the four values standing farthest above and below the curve.
    apart = [value for value in map(float, specials) if value in ratio.index]
    for side in (ratio[apart] > 1, ratio[apart] < 1):
        for value in ratio[apart][side].index[:4]:
            ax.annotate(f"{value:g}", (value, ratio[value]), (4, 4), textcoords="offset points")
    ax.axhline(1.0, color=INK, lw=0.8)
    ax.set_ylim(0.3, 3.2)
    ax.set_xlabel("Bonus-Malus")
    ax.set_ylabel("Claims over what the curve expects")
    base = X.iloc[[0]].drop(columns="BonusMalus")
    grid = pd.concat([base] * len(book), ignore_index=True).assign(BonusMalus=book.index)
    curve = small.predict(grid)
    levels = large.predict(held_off(grid, specials))
    ground = curve[0]
    bx.plot(book.index, curve / ground, color=GREY, lw=2, label="Original curve (k=10)")
    bx.plot(book.index[~off], levels[~off] / ground, color=BLUE, lw=2, label="Refitted curve")
    bx.plot(
        book.index[off], levels[off] / ground, "o", color=ORANGE, label="Values held off the curve"
    )
    bx.set_xlabel("Bonus-Malus")
    bx.set_ylabel("Claim frequency relative to 50")
    bx.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    IMAGE.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(IMAGE, dpi=fig.dpi)
    print("figure size", fig.canvas.get_width_height())
    rings(
        ax,
        [
            ("problem", (57.5, 62.5, ratio[58], ratio[62])),
            ("problem", (64, 76, ratio[68], ratio[76])),
            ("note", (49.5, 50.5, ratio[50], ratio[50])),
            ("fine", (95, 100, ratio[95], ratio[100])),
        ],
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    X, y, offset = load_book(parser.parse_args().data_dir)
    model = fit(X, y, offset)
    table = model.curve_check()
    print(table.to_string(), "\n", table.attrs)
    apart = held_off(X, named(table))
    typed = fit(apart, y, offset, apart=sg.Categorical(base="other"))
    print(f"degrees of freedom {model.result.effective_df:.1f} -> {typed.result.effective_df:.1f}")
    aic = model.metrics(X, y, offset=offset).aic
    print(f"AIC falls by {aic - typed.metrics(apart, y, offset=offset).aic:,.1f}")
    for k in (20, 40):
        said = model.curve_check(k=k).set_index("term").loc["BonusMalus"]
        larger = fit(X, y, offset, BonusMalus=sg.Spline(k=k))
        falls = aic - larger.metrics(X, y, offset=offset).aic
        print(f"k={k}: {said['saves']:.1f} ± {said['saves_se']:.1f}, AIC falls by {falls:.1f}")
    draw(X, y, offset, model, typed, named(table))
    fold = np.random.default_rng(SEED).integers(0, 5, len(y))
    saved = np.sum([left_out(X, y, offset, fold == number) for number in range(5)], axis=0)
    print(f"five folds: held off {saved[0]:,.0f}, 115 functions {saved[1]:,.0f}")


if __name__ == "__main__":
    main()
