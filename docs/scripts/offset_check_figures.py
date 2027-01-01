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
and after adding ``sg.offset_smooth``. It also compares held-out claims
against each model's full-year prediction multiplied by time on cover, over
every policy and over policies that ran the full year. The figure is written
to ``docs/images/offset-check/offset_check.png`` and every number the page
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


def _data_to_pixel(ax: plt.Axes, x: float, y: float, height_px: int) -> tuple[float, float]:
    disp_x, disp_y = ax.transData.transform((x, y))
    return float(disp_x), float(height_px - disp_y)


def _box_to_ring(
    ax: plt.Axes,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    height_px: int,
    *,
    pad_x: float = 14.0,
    pad_y: float = 14.0,
    min_rx: float = 28.0,
    min_ry: float = 28.0,
) -> tuple[int, int, int, int]:
    p00 = _data_to_pixel(ax, x_lo, y_lo, height_px)
    p11 = _data_to_pixel(ax, x_hi, y_hi, height_px)
    cx = 0.5 * (p00[0] + p11[0])
    cy = 0.5 * (p00[1] + p11[1])
    rx = max(0.5 * abs(p11[0] - p00[0]) + pad_x, min_rx)
    ry = max(0.5 * abs(p11[1] - p00[1]) + pad_y, min_ry)
    return int(round(cx)), int(round(cy)), int(round(rx)), int(round(ry))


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
    bx.set_title("The offset term, alone and with a smooth of it", loc="left", fontsize=10)
    bx.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    width_px, height_px = fig.canvas.get_width_height()
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path, dpi=fig.dpi)

    # Ring positions in exact top-left PNG pixel coordinates, matching marked-chart.js.
    before_x = 12 * np.exp(0.5 * (before.bands.o_lo + before.bands.o_hi)) * 0.96
    after_x = 12 * np.exp(0.5 * (after.bands.o_lo + after.bands.o_hi)) * 1.04
    cx1, cy1, rx1, ry1 = _box_to_ring(
        ax,
        float(before_x.iloc[0]),
        float(before_x.iloc[0]),
        float(before.bands.lower.iloc[0]),
        float(before.bands.upper.iloc[0]),
        height_px,
        pad_x=26.0,
        pad_y=12.0,
    )
    cx2, cy2, rx2, ry2 = _box_to_ring(
        ax,
        float(after_x.iloc[0]),
        float(after_x.iloc[3]),
        float(after.bands.lower.iloc[:4].min()),
        float(after.bands.upper.iloc[:4].max()),
        height_px,
        pad_x=30.0,
        pad_y=12.0,
    )
    cx3, cy3, rx3, ry3 = _box_to_ring(
        ax,
        float(before_x.iloc[7]),
        float(after_x.iloc[8]),
        float(before.bands.lower.iloc[7:].min()),
        float(after.bands.upper.iloc[8]),
        height_px,
        pad_x=16.0,
        pad_y=14.0,
    )
    plateau_mask = (months >= 0.1) & (months <= 1.2)
    plateau_y = np.exp(curves["fixed"][plateau_mask])
    cx4, cy4, rx4, ry4 = _box_to_ring(
        bx,
        0.1,
        1.2,
        float(plateau_y.min()),
        float(plateau_y.max()),
        height_px,
        pad_x=18.0,
        pad_y=18.0,
    )
    edge_mask = months <= 0.06
    edge_y = np.exp(curves["fixed"][edge_mask])
    cx5, cy5, rx5, ry5 = _box_to_ring(
        bx,
        float(months[edge_mask].min()),
        float(months[edge_mask].max()),
        float(edge_y.min()),
        float(edge_y.max()),
        height_px,
        pad_x=14.0,
        pad_y=12.0,
    )
    rings = [
        {
            "id": 1,
            "kind": "note",
            "cx": cx1,
            "cy": cy1,
            "rx": rx1,
            "ry": ry1,
            "r": 0,
            "bx": cx1 - rx1 - 30,
            "by": cy1,
        },
        {
            "id": 2,
            "kind": "fine",
            "cx": cx2,
            "cy": cy2,
            "rx": rx2,
            "ry": ry2,
            "r": 0,
            "bx": cx2 - 58,
            "by": cy2 - ry2 - 28,
        },
        {
            "id": 3,
            "kind": "note",
            "cx": cx3,
            "cy": cy3,
            "rx": rx3,
            "ry": ry3,
            "r": 0,
            "bx": cx3 - 10,
            "by": cy3 - ry3 - 42,
        },
        {
            "id": 4,
            "kind": "note",
            "cx": cx4,
            "cy": cy4,
            "rx": rx4,
            "ry": ry4,
            "r": 0,
            "bx": cx4 + 12,
            "by": cy4 - ry4 - 28,
        },
        {
            "id": 5,
            "kind": "ignore",
            "cx": cx5,
            "cy": cy5,
            "rx": rx5,
            "ry": ry5,
            "r": 0,
            "bx": cx5 + rx5 + 28,
            "by": cy5 + 32,
        },
    ]
    plt.close(fig)
    print(f"\nfigure {path.name}: size={int(width_px)}x{int(height_px)}")
    for ring in rings:
        print(
            f"  ring {ring['id']} ({ring['kind']}): "
            f"cx={ring['cx']} cy={ring['cy']} rx={ring['rx']} ry={ring['ry']} "
            f"r={ring['r']} bx={ring['bx']} by={ring['by']}"
        )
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

    time_on_cover = np.exp(o[held])
    full_year = time_on_cover == 1.0
    print(
        f"\nheld out, claims over the full-year prediction times the time on cover "
        f"({int(full_year.sum()):,} policies, {full_year.mean():.1%}, ran the full year)"
    )
    lengths = X.assign(time=pd.cut(X["Exposure"], CALENDAR, labels=CALENDAR_LABELS).astype(str))
    factor_model = model({"time": sg.Categorical()}).fit(lengths[train], y[train])
    a_year, no_offset = lengths[held].assign(time=CALENDAR_LABELS[-1]), np.zeros(int(held.sum()))
    for label, yearly in (
        ("offset only", before_model.predict(X[held], offset=no_offset)),
        ("offset + smooth of it", after_model.predict(X[held], offset=no_offset)),
        ("factor, no offset", factor_model.predict(a_year)),
    ):
        predicted = yearly * time_on_cover
        for rows_label, rows in (("every policy", time_on_cover > 0), ("a full year", full_year)):
            claims, expected = y[held][rows], predicted[rows]
            ratio = claims.sum() / expected.sum()
            spread = np.sqrt(np.sum((claims - ratio * expected) ** 2)) / expected.sum()
            print(f"  {label:>22}, {rows_label:>12}: {ratio:.3f} ± {spread:.3f}")

    rate_model = model().fit(X[train], y[train] / np.exp(o[train]), sample_weight=np.exp(o[train]))
    count_rate, rate = before_model.predict(X[held], offset=no_offset), rate_model.predict(X[held])
    print(
        f"\ncount with an offset against rate with a weight: {abs(count_rate / rate - 1).max():.1e}"
    )

    grid = np.linspace(o.min(), 0.0, 61)
    row = X[train].iloc[[0] * len(grid)].reset_index(drop=True)
    eta = np.log(after_model.predict(row, offset=grid))
    curves = {"o": grid, "fixed": eta - eta[-1]}
    for months in (0.1, 1.0, 3.0, 6.0):
        at = np.interp(np.log(months / 12), grid, curves["fixed"])
        print(
            f"  with the smooth, factor at {months:>4} months: {np.exp(at):.3f} "
            f"(the offset alone: {months / 12:.3f})"
        )
    draw(before, after, curves, IMAGES / "offset_check.png")


if __name__ == "__main__":
    main()
