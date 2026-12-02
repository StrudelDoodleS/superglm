"""Build the figure and numbers for the how-to *Read the offset check*.

Uses the public French motor book ``freMTPL2freq`` (OpenML 41214, CC0) with
claims recounted from ``freMTPL2sev`` (OpenML 41215, CC0) by
``examples/fremtpl2_data.py``. Fetch both parquet files first from the
repository root::

    uv run python scripts/fetch_fremtpl.py --dest data/
    uv run python docs/scripts/offset_check_figures.py

Pass ``--data-dir`` if the parquet files live elsewhere. The model is a
banded Poisson GLM of claim counts with offset log exposure, fitted on a
random 80% of policies (seed 20261202) and checked on the other 20%, before
and after adding ``sg.offset_smooth``. The figure is written to
``docs/images/offset-check/offset_check.png`` and every number the page
quotes is printed here. The check says the offset's fixed slope does not fit
these data; it does not say why.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import superglm as sg

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data"
IMAGES = ROOT / "docs" / "images" / "offset-check"
SEED = 20261202
BANDED = ["age", "bm", "vage", "pow", "dens", "Area", "VehBrand", "VehGas", "Region"]
CALENDAR = [0.0, 1 / 12, 3 / 12, 6 / 12, 9 / 12, 0.999, 1.0]
CALENDAR_LABELS = [
    "under 1 month",
    "1-3 months",
    "3-6 months",
    "6-9 months",
    "9-12 months",
    "a full year",
]
GREY, BLUE, ORANGE, INK, INK2 = "#8a8a8a", "#257de0", "#f47230", "#191919", "#666666"


def load_book(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    path = ROOT / "examples" / "fremtpl2_data.py"
    spec = importlib.util.spec_from_file_location("fremtpl2_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    df = module.load_corrected_freq(str(data_dir))
    X = pd.DataFrame(index=df.index)
    X["age"] = pd.cut(df.DrivAge, [17, 21, 25, 30, 40, 50, 60, 70, 120]).astype(str)
    X["bm"] = pd.cut(df.BonusMalus, [0, 50, 55, 60, 70, 80, 100, 250]).astype(str)
    X["vage"] = pd.cut(df.VehAge, [-1, 0, 2, 5, 10, 15, 200]).astype(str)
    X["pow"] = df.VehPower.clip(upper=12).astype(str)
    X["dens"] = pd.cut(np.log(df.Density), 8).astype(str)
    for column in ["Area", "VehBrand", "VehGas", "Region"]:
        X[column] = df[column].astype(str)
    X["Exposure"] = df.Exposure.to_numpy(float)
    return X, df.ClaimNb.to_numpy(float), np.log(X["Exposure"].to_numpy())


def model(extra=None) -> sg.SuperGLM:
    features = {column: sg.Categorical(base="first") for column in BANDED}
    features.update(extra or {})
    return sg.SuperGLM(family="poisson", selection_penalty=0, features=features)


def deviance(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return 2.0 * (log_term - (y - mu))


def print_check(title: str, check: sg.OffsetCheck, labels=None) -> None:
    print(f"\n{title}: {check.headline}")
    print(f"  interval {check.interval}, each band at level {check.band_level:.5f}")
    for index, band in check.bands.iterrows():
        label = (
            labels[index]
            if labels
            else f"{12 * np.exp(band.o_lo):.2f}-{12 * np.exp(band.o_hi):.2f} months"
        )
        mark = "OUTSIDE" if band.outside else "inside"
        print(
            f"  {label:>18}: rows {band.rows:>7,}  A/E {band.ratio:.3f}  "
            f"({band.lower:.3f}-{band.upper:.3f})  {mark}"
        )
    for note in check.notes:
        print(f"  note: {note}")


def draw(before: sg.OffsetCheck, after: sg.OffsetCheck, curves: dict, path: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for check, colour, shift, label in (
        (before, GREY, 0.96, "offset only"),
        (after, BLUE, 1.04, "offset + smooth of it"),
    ):
        bands = check.bands
        x = 12 * np.exp(0.5 * (bands.o_lo + bands.o_hi)) * shift
        ax.vlines(x, bands.lower, bands.upper, color=colour, lw=2)
        ax.plot(
            x,
            bands.ratio,
            "o",
            ms=6,
            color=colour,
            mec="white",
            mew=1.2,
            label=f"{label}: {check.n_outside} of {check.n_bands} outside",
        )
        if check is before:
            out = bands.outside.to_numpy()
            ax.plot(x[out], bands.ratio[out], "o", ms=11, mfc="none", mec=ORANGE, mew=1.6)
    grid = np.linspace(np.log(0.03 / 12), 0.0, 100)
    ax.plot(
        12 * np.exp(grid),
        np.exp(before.level_shift + (before.slope - 1) * grid),
        "--",
        color=GREY,
        lw=1.5,
    )
    ax.text(
        0.02,
        0.04,
        f"free slope before: {before.slope:.2f} ± {before.slope_se:.2f}; "
        f"after: {after.slope:.2f} ± {after.slope_se:.2f} (the offset assumes 1)",
        transform=ax.transAxes,
        color=INK2,
        fontsize=8,
    )
    ax.axhline(1.0, color=INK, lw=0.8)
    for axis in (ax, bx):
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks([0.1, 0.25, 0.5, 1, 3, 6, 12], ["0.1", "0.25", "0.5", "1", "3", "6", "12"])
        axis.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axis.set_xlabel("exposure in months (log scale)")
    ax.set_yticks([0.5, 0.75, 1, 1.5, 2, 3], ["0.5", "0.75", "1", "1.5", "2", "3"])
    ax.set_ylim(0.5, 4)
    ax.set_ylabel("actual over expected (log scale)")
    ax.set_title("Actual over expected by offset band, held-out 20%", loc="left", fontsize=10)
    ax.legend(loc="upper right", frameon=False, fontsize=8)

    months = 12 * np.exp(curves["o"])
    bx.plot(months, np.exp(curves["o"]), color=INK, lw=2, label="offset, fixed at 1 (locked)")
    bx.plot(months, np.exp(curves["fixed"]), color=BLUE, lw=2, label="offset + smooth of it")
    bx.set_ylabel("factor relative to a full year (log scale)")
    bx.set_title("The offset term, before and after the fix", loc="left", fontsize=10)
    bx.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"\nwrote {path.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    X, y, o = load_book(args.data_dir)
    print(f"book: {len(y):,} policies, {y.sum():,.0f} claims, {np.exp(o).sum():,.0f} policy-years")

    in_sample = model().fit(X, y, offset=o)
    calendar = in_sample.offset_check(X, y, offset=o, offset_source="Exposure", edges=CALENDAR)
    print_check("In sample, calendar bands", calendar, CALENDAR_LABELS)

    held = np.random.default_rng(SEED).random(len(y)) < 0.2
    train = ~held
    before_model = model().fit(X[train], y[train], offset=o[train])
    after_model = model({sg.OFFSET: sg.Spline(k=10, select=True)}).fit_reml(
        X[train], y[train], offset=o[train]
    )
    before = before_model.offset_check(X[held], y[held], offset=o[held])
    after = after_model.offset_check(X[held], y[held], offset=o[held])
    print(f"\nheld out: {int(held.sum()):,} policies, trained on {int(train.sum()):,}")
    print_check("Held out, offset only", before)
    print_check("Held out, offset + smooth of it", after)

    years = float(np.exp(o[held]).sum())
    gain = deviance(y[held], after_model.predict(X[held], offset=o[held])) - deviance(
        y[held], before_model.predict(X[held], offset=o[held])
    )
    se = np.std(gain, ddof=1) * np.sqrt(len(gain)) / years
    print(
        f"\nheld-out Poisson deviance change per policy-year: {gain.sum() / years:+.4f} ± {se:.4f}"
    )

    grid = np.linspace(o.min(), 0.0, 61)
    row = X[train].iloc[[0] * len(grid)].reset_index(drop=True)
    eta = np.log(after_model.predict(row, offset=grid))
    curves = {"o": grid, "fixed": eta - eta[-1]}
    for months in (0.1, 1.0, 3.0, 6.0):
        at = np.interp(np.log(months / 12), grid, curves["fixed"])
        print(
            f"  fix's factor at {months:>4} months: {np.exp(at):.3f} (the offset alone: {months / 12:.3f})"
        )
    draw(before, after, curves, IMAGES / "offset_check.png")


if __name__ == "__main__":
    main()
