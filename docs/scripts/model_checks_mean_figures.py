"""Build the mean-reliability, Murphy and two-step figures, and print every quoted number.

Two books:

* the public French motor book ``freMTPL2freq`` (OpenML 41214, CC0) with claims recounted from
  ``freMTPL2sev`` (OpenML 41215, CC0; ``examples/fremtpl2_data.py``), split 80/20 by a fixed
  seed. A Poisson model of the claim frequency (claims per policy-year, exposure as the
  weight) is checked on the held-out 20%, and compared with the same model without
  ``BonusMalus``;
* a simulated two-period book for the two-step recipe (freMTPL2 has no dates): the deployed
  model on old data, the same specification refitted on new data, and a new specification.

Fetch the data first from the repository root::

    uv run python scripts/fetch_fremtpl.py --dest data/
    uv run python docs/scripts/model_checks_mean_figures.py

Pass ``--data-dir`` if the parquet files live elsewhere. Figures are written to
``docs/images/model-checks/``.
"""

from __future__ import annotations

import argparse
import importlib.util
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import superglm as sg
from superglm import Categorical, Numeric, Spline, SuperGLM

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data"
IMAGES = ROOT / "docs" / "images" / "model-checks"
#: Seed of the 80% training split.
SPLIT_SEED = 20261202
#: Seed of the simulated two-period book.
BOOK_SEED = 20261203


def load_book(data_dir: Path) -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location(
        "fremtpl2_data", ROOT / "examples" / "fremtpl2_data.py"
    )
    data = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(data)
    freq = data.load_corrected_freq(data_dir)
    freq["LogDensity"] = np.log1p(freq["Density"].to_numpy(dtype=np.float64))
    return freq


def frequency_model(with_bonus_malus: bool = True) -> SuperGLM:
    features = {
        "DrivAge": Spline(n_knots=8),
        "VehAge": Spline(n_knots=8),
        "LogDensity": Numeric(),
        "VehBrand": Categorical(),
        "Region": Categorical(),
    }
    if with_bonus_malus:
        features["BonusMalus"] = Spline(n_knots=8)
    return SuperGLM(family="poisson", features=features)


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def draw_reliability(chart: sg.MeanReliability, path: Path, title: str) -> None:
    """The staircase over its whole-graph band, log axes, a zero step drawn in a strip."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    live = ~chart.zero
    edges = np.column_stack((chart.x_lo[live], chart.x_hi[live])).ravel()
    heights = np.repeat(chart.recalibrated[live], 2)
    lower = np.repeat(chart.lower[live], 2)
    upper = np.repeat(chart.upper[live], 2)
    ax.fill_between(edges, np.maximum(lower, 1e-4), upper, color="0.85", lw=0, label="95% band")
    ax.plot(edges, heights, color="#1f5fa8", lw=2.0, label="observed (staircase)")
    span = (chart.x_lo.min(), chart.x_hi.max())
    ax.plot(span, span, color="0.4", lw=1.0, ls=(0, (3, 3)), label="calibrated")
    out = chart.flagged & live
    ax.scatter(chart.x_lo[out], chart.recalibrated[out], color="#d9822b", zorder=5, s=18)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Predicted claims per policy-year")
    ax.set_ylabel("Observed claims per policy-year")
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    save_figure(fig, path)


def draw_murphy(result, path: Path) -> None:
    murphy = result.murphy
    gain = -murphy.difference  # B minus A: above zero, the model with BonusMalus wins
    reach = murphy.sup_t * murphy.difference_se
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.fill_between(murphy.thresholds, gain - reach, gain + reach, color="#c8daf0", lw=0)
    ax.plot(murphy.thresholds, gain, color="#1f5fa8", lw=1.8)
    ax.axhline(0.0, color="0.2", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Cut-off: predicted claims per policy-year")
    ax.set_ylabel("Gain from BonusMalus (sup-t 95% band)")
    save_figure(fig, path)


def frequency_numbers(data_dir: Path) -> None:
    freq = load_book(data_dir)
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(freq))
    is_train = np.zeros(len(freq), dtype=bool)
    is_train[perm[: int(round(0.8 * len(freq)))]] = True
    train, test = freq[is_train].reset_index(drop=True), freq[~is_train].reset_index(drop=True)
    e_train, e_test = (part["Exposure"].to_numpy(dtype=np.float64) for part in (train, test))
    y_train = train["ClaimNb"].to_numpy(dtype=np.float64) / e_train
    y_test = test["ClaimNb"].to_numpy(dtype=np.float64) / e_test

    print("=== freMTPL2 frequency, held-out 20% ===")
    print(f"policies: train {len(train):,}, held out {len(test):,}")
    print(f"held-out claims {int(test['ClaimNb'].sum()):,}, policy-years {e_test.sum():,.1f}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = frequency_model(True).fit(train, y_train, sample_weight=e_train)
        reduced = frequency_model(False).fit(train, y_train, sample_weight=e_train)

    chart = sg.mean_reliability(full, test, y_test, sample_weight=e_test)
    print("\n--- Mean reliability, model with BonusMalus ---")
    print(f"score {chart.score}, unit {chart.unit}, band {chart.band_source} {chart.band_level}")
    print(f"steps {chart.n_steps}, outside the band {chart.outside}")
    print(f"zero steps {int(chart.zero.sum())}")
    print(
        f"mean score {chart.mean_score:.6f}; MCB {chart.mcb:.6f} (luck line {chart.mcb_luck:.6f},"
        f" p {chart.mcb_p:.3f}); DSC {chart.dsc:.6f}; UNC {chart.unc:.6f}; R* {chart.r_star:.4f}"
    )
    print(f"Pearson dispersion {chart.pearson_dispersion:.4f}")
    top = int(np.argmax(chart.recalibrated))
    print(
        f"top step: predictions {chart.x_lo[top]:.4f} to {chart.x_hi[top]:.4f}, observed "
        f"{chart.recalibrated[top]:.4f}, band {chart.lower[top]:.4f} to {chart.upper[top]:.4f}, "
        f"policy-years {chart.weight[top]:,.1f}, claims {chart.actual[top]:.1f}"
    )
    draw_reliability(
        chart,
        IMAGES / "mean-reliability-fremtpl2.png",
        "Claim frequency on held-out freMTPL2 policies",
    )

    reduced_chart = sg.mean_reliability(reduced, test, y_test, sample_weight=e_test)
    print("\n--- Mean reliability, model without BonusMalus ---")
    print(
        f"steps {reduced_chart.n_steps}, outside {reduced_chart.outside}; MCB "
        f"{reduced_chart.mcb:.6f} (luck {reduced_chart.mcb_luck:.6f}); DSC "
        f"{reduced_chart.dsc:.6f}; R* {reduced_chart.r_star:.4f}"
    )

    result = sg.compare(full, reduced, test, y_test, sample_weight=e_test, murphy="mean")
    print("\n--- Compare: with minus without BonusMalus ---")
    overall = result.overall
    print(
        f"Poisson deviance difference {overall['mean_diff']:.6f} per policy-year, se "
        f"{overall['se']:.6f}, t {overall['t']:.2f}, n {overall['n']:,}"
    )
    murphy = result.murphy
    print(f"Murphy cut-offs {len(murphy.thresholds)}, sup-t critical value {murphy.sup_t:.3f}")
    clears = np.abs(murphy.difference) > murphy.sup_t * murphy.difference_se
    print(f"cut-offs where the sup-t band clears zero: {int(clears.sum())}")
    print("power sweep (power, score, mean difference, se, t, note):")
    for entry in result.power_sweep:
        if entry["defined"]:
            print(
                f"  {entry['power']:.1f} {entry['score']}: {entry['mean_diff']:.6f} "
                f"{entry['se']:.6f} {entry['t']:.2f}"
                + (" [heavy tail]" if entry["heavy_tail"] else "")
            )
        else:
            print(f"  {entry['power']:.1f} {entry['score']}: undefined ({entry['note']})")
    for note in result.notes:
        print(f"note: {note}")
    draw_murphy(result, IMAGES / "murphy-fremtpl2.png")


def two_period_book(n: int, period: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulated policies; in period 1 the level has drifted up 10% and young drivers in
    powerful cars claim more (an interaction the old specification lacks)."""
    # Each policy appears once per period here; a real book's repeated policy-years are
    # what clusters= is for.
    age = rng.uniform(18.0, 80.0, n)
    power = rng.integers(4, 13, n).astype(float)
    region = rng.choice(list("ABCDE"), n)
    exposure = rng.uniform(0.1, 1.0, n)
    young = np.exp(-(age - 18.0) / 9.0)
    log_rate = np.log(0.07) + 0.9 * young + 0.04 * (power - 7.0)
    log_rate += np.where(region == "D", 0.25, 0.0)
    if period == 1:
        log_rate += np.log(1.10) + 0.6 * young * (power - 7.0) / 4.0
    claims = rng.poisson(np.exp(log_rate) * exposure)
    return pd.DataFrame(
        {
            "age": age,
            "power": power,
            "region": region,
            "exposure": exposure,
            "claims": claims,
            "policy": np.arange(n) + period * n,
            "young_power": young * (power - 7.0),
        }
    )


def two_step_numbers() -> None:
    rng = np.random.default_rng(BOOK_SEED)
    old = two_period_book(120_000, 0, rng)
    new = two_period_book(240_000, 1, rng)
    new_train, held = new.iloc[:120_000], new.iloc[120_000:]

    def spec(extra: bool) -> SuperGLM:
        features = {"age": Spline(n_knots=8), "power": Numeric(), "region": Categorical()}
        if extra:
            features["young_power"] = Numeric()
        return SuperGLM(family="poisson", features=features)

    def fit(model: SuperGLM, rows: pd.DataFrame) -> SuperGLM:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.fit(rows, rows["claims"] / rows["exposure"], sample_weight=rows["exposure"])

    deployed = fit(spec(False), old)
    refitted = fit(deployed.clone_unfitted(), new_train)
    extended = fit(spec(True), new_train)
    y = held["claims"].to_numpy(dtype=float) / held["exposure"].to_numpy()
    e = held["exposure"].to_numpy()

    print("\n=== Two-step recipe, simulated two-period book ===")
    print(f"old rows {len(old):,}; new training rows {len(new_train):,}; held out {len(held):,}")
    drift = sg.compare(refitted, deployed, held, y, sample_weight=e, clusters="policy")
    feature = sg.compare(extended, refitted, held, y, sample_weight=e, clusters="policy")
    direct = sg.compare(extended, deployed, held, y, sample_weight=e, clusters="policy")
    for label, result in (
        ("drift: refitted minus deployed", drift),
        ("features: new specification minus refitted", feature),
        ("mixed: new specification minus deployed", direct),
    ):
        o = result.overall
        print(
            f"{label}: {o['mean_diff']:.6f} per policy-year, se {o['se']:.6f}, t {o['t']:.2f}, "
            f"clusters {result.clusters['groups']:,}"
        )
    for label, model in (("deployed", deployed), ("refitted", refitted), ("new", extended)):
        chart = sg.mean_reliability(model, held, y, sample_weight=e)
        print(
            f"mean reliability {label}: steps {chart.n_steps}, outside {chart.outside}, MCB "
            f"{chart.mcb:.6f} (luck {chart.mcb_luck:.6f}), DSC {chart.dsc:.6f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args(argv)
    frequency_numbers(args.data_dir)
    two_step_numbers()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
