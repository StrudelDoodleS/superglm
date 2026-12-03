"""Build the figures and quoted numbers for the "CRPS by threshold" guide (model-checking stage 5).

Follows ``docs/scripts/model_checks_figures.py``, whose simulated-book and ring helpers it
reuses: every figure is saved to ``docs/images/model-checks/`` and every number and ring
position the page may quote is printed to stdout.

* **Splice against one log-normal** (simulated gallery book, known truth): a log-normal body
  with a generalized Pareto tail above 25,000 against a single log-normal whose spread varies
  with driver age, fitted on the training book and scored on the held-out one.
* **Calibration by threshold** (simulated gallery book): the CORP split of two log-normal
  severities, one spread for every age against a spread that varies with age, with each
  model's luck line.
* **Counts** (freMTPL2, recounted claims): a Poisson against a negative binomial claim
  frequency, drawn as bars over the claim counts. Fetch the data first::

      uv run python scripts/fetch_fremtpl.py --dest data/
      uv run python docs/scripts/model_checks_threshold_figures.py

The simulated sections run without the data; pass ``--skip-fremtpl2`` to leave the counts out.
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parents[1]
for entry in (ROOT, Path(__file__).resolve().parent):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import model_checks_figures as base  # noqa: E402

import superglm as sg  # noqa: E402

U = 25_000.0
BLUE, BLUE_FILL = "#3b6ea8", "#d6e4f3"
ORANGE, ORANGE_FILL = "#f08c00", "#fde3bd"
INK, MUTED = "#1f2328", "#57606a"


def _amounts_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")
    )


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    index = np.flatnonzero(mask)
    return np.split(index, np.flatnonzero(np.diff(index) > 1) + 1) if len(index) else []


def _book_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The gallery's training and held-out claims (the lessons' seeds)."""
    return base.simulated_gallery_claims(base._SIM_SEED), base.simulated_gallery_claims(
        base._SIM_SEED + 1
    )


def _log_normal(claims: pd.DataFrame, *, spread_by_age: bool) -> sg.SuperLSS:
    family = sg.LogNormalLS()
    scale = family.scale(sg.s("driver_age", kind="cr", k=8)) if spread_by_age else family.scale()
    model = sg.SuperLSS(family, family.mean(sg.s("driver_age", kind="cr", k=10)), scale)
    return model.fit_reml(claims[["driver_age"]], claims["amount"].to_numpy())


def _splice(claims: pd.DataFrame) -> sg.Splice:
    body, tail = sg.LogNormalLS(), sg.GeneralizedParetoLSS()
    model = sg.Splice.from_models(
        threshold=U,
        body=sg.SuperLSS(
            body,
            body.mean(sg.s("driver_age", kind="cr", k=8)),
            body.scale(sg.s("driver_age", kind="cr", k=6)),
        ),
        exceedance=sg.SuperGLM(
            family="binomial",
            terms=[sg.s("driver_age", kind="cr", k=6), sg.s("vehicle_power", kind="cr", k=6)],
        ),
        tail=sg.SuperLSS(tail, tail.scale(sg.s("driver_age", kind="cr", k=5)), tail.shape()),
    )
    return model.fit_reml(claims[["driver_age", "vehicle_power"]], claims["amount"].to_numpy())


# =============================================================================
# 1. A splice against one log-normal
# =============================================================================


def build_splice_against_log_normal(out_dir: Path) -> None:
    train, held = _book_split()
    lognormal, splice = _log_normal(train, spread_by_age=True), _splice(train)
    X, y = held[["driver_age", "vehicle_power"]], held["amount"].to_numpy()
    chart = sg.crps_by_threshold(splice, X, y, b=lognormal)
    crps = sg.compare(splice, lognormal, X, y, which="crps").overall
    tail_s = splice.scores(X, y, which=("crps",), thresholds=(U,))[f"twcrps_{U:g}"].to_numpy()
    tail_a = lognormal.scores(X[["driver_age"]], y, which=("crps",), thresholds=(U,))[
        f"twcrps_{U:g}"
    ].to_numpy()
    d = tail_s - tail_a
    tail_t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))

    z = chart.z[1:]
    gain = -chart.difference[1:]  # above zero: the splice wins at z
    half = chart.sup_t * chart.difference_se[1:]
    pointwise = 1.96 * chart.difference_se[1:]
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(9.6, 6.6), dpi=150, sharex=True, gridspec_kw={"height_ratios": [1, 1.25]}
    )
    top.fill_between(z, 0, z * chart.brier_b[1:], color=BLUE_FILL, lw=0)
    top.plot(z, z * chart.brier_b[1:], color=BLUE, lw=1.6, label="one log-normal, spread by age")
    top.plot(z, z * chart.brier_a[1:], color=ORANGE, lw=1.8, ls=(0, (4, 2)), label="splice")
    top.set_ylabel("z x Brier score at z\n(area = mean CRPS)")
    top.legend(frameon=False, loc="upper left", fontsize=9)
    bottom.fill_between(z, z * (gain - half), z * (gain + half), color=ORANGE_FILL, lw=0)
    bottom.plot(z, z * (gain - pointwise), color=MUTED, lw=0.7, ls=":")
    bottom.plot(z, z * (gain + pointwise), color=MUTED, lw=0.7, ls=":")
    bottom.plot(z, z * gain, color=ORANGE, lw=2.0)
    bottom.axhline(0.0, color=INK, lw=0.9)
    for ax in (top, bottom):
        ax.axvline(U, color=MUTED, lw=0.9, ls=(0, (2, 3)))
        _amounts_axis(ax)
    bottom.set_xlim(150, y.max() * 1.05)
    bottom.set_ylabel(
        "Gain from the splice, z x (A - S):\nwhole-graph band (fill), pointwise (dots)"
    )
    bottom.set_xlabel("Threshold z: claim amount (log scale)")
    top.set_title(
        f"CRPS by threshold on {len(y):,} held-out claims: splice against one log-normal; simulated",
        loc="left",
        fontsize=11,
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.93, bottom=0.09, hspace=0.08)
    path = out_dir / "crps-by-threshold-splice.png"
    width, height = base.save_exact(fig, path)

    clear = (gain - half) > 0
    drawn = (z >= 150) & (z <= y.max() * 1.05)
    runs = [r for r in _runs(clear & drawn) if len(r) > 1]
    peak_all = int(np.argmax(z * gain))
    body_mask = (z >= 1_500) & (z <= 6_000)
    body_idx = np.flatnonzero(body_mask)
    body_peak = int(body_idx[np.argmax(z[body_idx] * gain[body_idx])])

    # Ring 1 (fine): splice win around the 25k threshold where the whole-graph band clears zero.
    cx1, cy1, rx1, ry1 = base.box_to_ring(
        bottom,
        float(z[runs[0][0]]),
        float(z[runs[-1][-1]]),
        0.0,
        float(z[peak_all] * (gain[peak_all] + half[peak_all])),
        height,
        pad_x=16,
        pad_y=12,
    )
    # Ring 2 (note): top panel Brier curve whose area equals mean CRPS.
    cx2, cy2, rx2, ry2 = base.box_to_ring(
        top, 1_800.0, 7_000.0, 380.0, 585.0, height, pad_x=16, pad_y=12
    )
    # Ring 3 (note): body hump where pointwise dots peek above zero while sup-t still covers it.
    cx3, cy3, rx3, ry3 = base.box_to_ring(
        bottom, 1_900.0, 4_600.0, -1.1, 2.65, height, pad_x=14, pad_y=12
    )
    # Ring 4 (note): splice threshold line at 25,000 in the top panel.
    cx4, cy4, rx4, ry4 = base.box_to_ring(
        top, 20_000.0, 31_000.0, 250.0, 420.0, height, pad_x=14, pad_y=12
    )
    # Ring 5 (ignore): far-tail region where both curves flatten to near zero.
    cx5, cy5, rx5, ry5 = base.box_to_ring(
        bottom, 80_000.0, 165_000.0, -0.35, 0.55, height, pad_x=12, pad_y=12, min_ry=28
    )

    rings = [
        {
            "id": 1,
            "kind": "fine",
            "cx": cx1,
            "cy": cy1,
            "rx": rx1,
            "ry": ry1,
            "r": 0,
            "bx": cx1 + rx1 + 28,
            "by": cy1 - 32,
        },
        {
            "id": 2,
            "kind": "note",
            "cx": cx2,
            "cy": cy2,
            "rx": rx2,
            "ry": ry2,
            "r": 0,
            "bx": cx2 + rx2 + 28,
            "by": cy2 - 10,
        },
        {
            "id": 3,
            "kind": "note",
            "cx": cx3,
            "cy": cy3,
            "rx": rx3,
            "ry": ry3,
            "r": 0,
            "bx": cx3 - rx3 - 28,
            "by": cy3 - 20,
        },
        {
            "id": 4,
            "kind": "note",
            "cx": cx4,
            "cy": cy4,
            "rx": rx4,
            "ry": ry4,
            "r": 0,
            "bx": cx4 + rx4 + 28,
            "by": cy4 - 16,
        },
        {
            "id": 5,
            "kind": "ignore",
            "cx": cx5,
            "cy": cy5,
            "rx": rx5,
            "ry": ry5,
            "r": 0,
            "bx": cx5,
            "by": cy5 - ry5 - 28,
        },
    ]
    plt.close(fig)

    print("\n=== 1. Splice against one log-normal (simulated gallery book) ===")
    print(f"held_out_claims={len(y):,} above_threshold={int((y > U).sum())} largest={y.max():,.0f}")
    for name, label in (("a", "splice"), ("b", "log-normal")):
        entry = chart.totals[name]
        print(
            f"{label}: mean_crps={entry['crps']:.4f} curve_area={entry['area']:.4f} "
            f"gap={entry['gap']:.2e}"
        )
    print(
        f"paired_crps_splice_minus_lognormal={crps['mean_diff']:.4f} se={crps['se']:.4f} "
        f"t={crps['t']:.3f}"
    )
    print(
        f"tail_crps_above_25k: splice={tail_s.mean():.4f} lognormal={tail_a.mean():.4f} "
        f"difference={d.mean():.4f} t={tail_t:.3f}"
    )
    print(f"thresholds={len(chart.z)} sup_t={chart.sup_t:.3f}")
    print(
        f"peak_gain: z={z[peak_all]:,.0f} z_times_gain={z[peak_all] * gain[peak_all]:.2f} "
        f"body_peak_z={z[body_peak]:,.0f}"
    )
    for run in runs:
        print(
            f"whole-graph band clear of zero (splice wins): {z[run[0]]:,.0f} to {z[run[-1]]:,.0f}"
        )
    base.print_rings(path.name, width, height, rings)


# =============================================================================
# 2. Calibration by threshold: one spread against a spread that moves with age
# =============================================================================


def build_spread_decomposition(out_dir: Path) -> None:
    train, held = _book_split()
    moving, flat = _log_normal(train, spread_by_age=True), _log_normal(train, spread_by_age=False)
    X, y = held[["driver_age"]], held["amount"].to_numpy()
    chart = sg.crps_by_threshold(moving, X, y, b=flat, decompose=True, n_points=900)
    z = chart.z[1:]
    fig, ax = plt.subplots(figsize=(9.6, 6.0), dpi=150)
    for name, colour, fill, label in (
        ("b", BLUE, BLUE_FILL, "one spread for every age"),
        ("a", ORANGE, ORANGE_FILL, "spread varies with age"),
    ):
        mcb, luck = getattr(chart, f"mcb_{name}")[1:], getattr(chart, f"luck_{name}")[1:]
        ax.fill_between(z, 0, z * mcb, color=fill, lw=0, alpha=0.8)
        ax.plot(z, z * mcb, color=colour, lw=1.8, label=f"{label}: MCB(z)")
        ax.plot(z, z * luck, color=colour, lw=1.0, ls=(0, (3, 2)), label=f"{label}: luck line")
    ax.axvline(U, color=MUTED, lw=0.9, ls=(0, (2, 3)))
    _amounts_axis(ax)
    ax.set_xlim(150, y.max() * 1.05)
    ax.set_ylim(0, None)
    ax.set_xlabel("Threshold z: claim amount (log scale)")
    ax.set_ylabel("z x miscalibration at z (area = MCB)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(
        f"Calibration by threshold on {len(y):,} held-out claims; simulated",
        loc="left",
        fontsize=11,
    )
    fig.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.1)
    path = out_dir / "crps-calibration-by-threshold.png"
    width, height = base.save_exact(fig, path)

    # Ring 1 (problem): constant-spread model's MCB(z) punches above its dashed blue luck line.
    cx1, cy1, rx1, ry1 = base.box_to_ring(
        ax, 15_500.0, 31_000.0, 2.2, 4.65, height, pad_x=14, pad_y=12
    )
    # Ring 2 (fine): age-varying spread model stays below its luck line across the body.
    cx2, cy2, rx2, ry2 = base.box_to_ring(
        ax, 2_200.0, 7_500.0, 1.5, 3.9, height, pad_x=14, pad_y=12
    )
    # Ring 3 (note): whole-curve luck line drawn from each model's own law (39 redraws read at every threshold).
    cx3, cy3, rx3, ry3 = base.box_to_ring(
        ax, 13_000.0, 31_000.0, 9.0, 14.0, height, pad_x=16, pad_y=12
    )
    # Ring 4 (ignore): far-tail drop where sparse large claims carry little CRPS area.
    cx4, cy4, rx4, ry4 = base.box_to_ring(
        ax, 75_000.0, 165_000.0, 0.0, 2.2, height, pad_x=12, pad_y=12, min_ry=28
    )
    rings = [
        {
            "id": 1,
            "kind": "problem",
            "cx": cx1,
            "cy": cy1,
            "rx": rx1,
            "ry": ry1,
            "r": 0,
            "bx": cx1 - rx1 - 28,
            "by": cy1 - 26,
        },
        {
            "id": 2,
            "kind": "fine",
            "cx": cx2,
            "cy": cy2,
            "rx": rx2,
            "ry": ry2,
            "r": 0,
            "bx": cx2 - rx2 - 28,
            "by": cy2 - 20,
        },
        {
            "id": 3,
            "kind": "note",
            "cx": cx3,
            "cy": cy3,
            "rx": rx3,
            "ry": ry3,
            "r": 0,
            "bx": cx3 - rx3 - 28,
            "by": cy3 - 20,
        },
        {
            "id": 4,
            "kind": "ignore",
            "cx": cx4,
            "cy": cy4,
            "rx": rx4,
            "ry": ry4,
            "r": 0,
            "bx": cx4,
            "by": cy4 - ry4 - 28,
        },
    ]
    plt.close(fig)

    print("\n=== 2. Calibration by threshold (simulated gallery book, 900 thresholds) ===")
    for name, label in (("a", "spread varies with age"), ("b", "one spread for every age")):
        e = chart.totals[name]
        above = np.flatnonzero(getattr(chart, f"mcb_{name}") > getattr(chart, f"luck_{name}"))
        reach = f"{chart.z[above[0]]:,.0f} to {chart.z[above[-1]]:,.0f}" if len(above) else "none"
        print(
            f"{label}: crps={e['crps']:.4f} mcb={e['mcb']:.3f} dsc={e['dsc']:.3f} "
            f"unc={e['unc']:.3f} mcb_luck={e['mcb_luck']:.3f} mcb_p={e['mcb_p']:.3f} "
            f"luck_thresholds_above={e['outside']} of {len(chart.z)}; thresholds_above_line={reach}"
        )
    print(f"redraws={chart.n_redraws}")
    base.print_rings(path.name, width, height, rings)


# =============================================================================
# 3. Counts: Poisson against negative binomial claim frequency (freMTPL2)
# =============================================================================


def build_fremtpl2_counts(data_dir: Path, out_dir: Path) -> None:
    freq = base.load_corrected_freq(data_dir)
    frame = pd.DataFrame(
        {
            "DrivAge": np.clip(freq["DrivAge"], 18, 90).astype(float),
            "VehPower": np.clip(freq["VehPower"], 4, 12).astype(float),
            "Area": freq["Area"].astype(str),
            "BonusMalus": np.clip(freq["BonusMalus"], 50, 150).astype(float),
        }
    )
    y = freq["ClaimNb"].to_numpy(dtype=float)
    offset = np.log(freq["Exposure"].to_numpy(dtype=float))
    held = np.random.default_rng(5).random(len(y)) < 0.2
    terms = [sg.s("DrivAge", kind="cr", k=8), sg.s("BonusMalus", kind="cr", k=6), sg.cat("Area")]
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, family in (("poisson", "poisson"), ("nb", sg.NegativeBinomial(theta=1.0))):
            model = sg.SuperGLM(family=family, terms=list(terms), selection_penalty=0.0)
            model.fit_reml(frame[~held], y[~held], offset=offset[~held])
            models[name] = model
    Xh, yh, oh = frame[held].reset_index(drop=True), y[held], offset[held]
    chart = sg.crps_by_threshold(
        models["poisson"], Xh, yh, b=models["nb"], offset=oh, decompose=True
    )
    crps = sg.compare(models["poisson"], models["nb"], Xh, yh, which="crps", offset=oh).overall
    log = sg.compare(models["poisson"], models["nb"], Xh, yh, which="log", offset=oh).overall

    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=150)
    width_bar = 0.38
    ax.bar(
        chart.z - width_bar / 2,
        chart.brier_a,
        width_bar,
        color=BLUE_FILL,
        edgecolor=BLUE,
        label="Poisson",
    )
    ax.bar(chart.z + width_bar / 2, chart.brier_b, width_bar, color=ORANGE_FILL, edgecolor=ORANGE,
           label="negative binomial")  # fmt: skip
    ax.set_xlabel("Threshold z: claims in the period")
    ax.set_ylabel("Brier score of 'at most z claims'\n(the bars sum to the mean CRPS)")
    ax.legend(frameon=False)
    ax.set_title(
        f"CRPS by count on {len(yh):,} held-out policies (freMTPL2)", loc="left", fontsize=11
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.92, bottom=0.12)
    path = out_dir / "crps-by-count-fremtpl2.png"
    width, height = base.save_exact(fig, path)
    plt.close(fig)

    print("\n=== 3. Counts: Poisson against negative binomial (freMTPL2, recounted claims) ===")
    print(f"held_out_policies={len(yh):,} thresholds={chart.z.astype(int).tolist()}")
    for name, label in (("a", "Poisson"), ("b", "negative binomial")):
        e = chart.totals[name]
        print(
            f"{label}: mean_crps={e['crps']:.6f} bars_sum={e['area']:.6f} gap={e['gap']:.1e} "
            f"mcb={e['mcb']:.2e} dsc={e['dsc']:.2e} unc={e['unc']:.6f} mcb_luck={e['mcb_luck']:.2e} "
            f"mcb_p={e['mcb_p']:.3f} outside={e['outside']}"
        )
    brier_rows = {
        int(k): (round(float(a), 7), round(float(b), 7))
        for k, a, b in zip(chart.z, chart.brier_a, chart.brier_b, strict=True)
    }
    print("brier_by_count:", brier_rows)
    print(
        f"paired_crps_poisson_minus_nb={crps['mean_diff']:.3e} se={crps['se']:.3e} t={crps['t']:.2f}"
    )
    print(f"paired_log_poisson_minus_nb={log['mean_diff']:.3e} se={log['se']:.3e} t={log['t']:.2f}")
    print("notes:", chart.notes)
    base.print_rings(path.name, width, height, [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=base.DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=base.IMAGES)
    parser.add_argument("--skip-fremtpl2", action="store_true")
    args: Any = parser.parse_args(argv)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=sg.ExperimentalWarning)
    build_splice_against_log_normal(args.out_dir)
    build_spread_decomposition(args.out_dir)
    if not args.skip_fremtpl2:
        build_fremtpl2_counts(args.data_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
