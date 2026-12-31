"""Generate the figure for ``docs/how-to/fit-related-rows.md`` and print its quoted numbers.

Uses half-hourly French electricity demand for 2017 and 2018 (RTE, "Données éCO2mix nationales
consolidées et définitives") and regional daily mean temperature (Weathernews France, "Température
quotidienne régionale"), downloaded from https://odre.opendatasoft.com under the Licence Ouverte
2.0 (Etalab). Raw CSV files are downloaded once to ``data/`` (git-ignored) and never redistributed.
Rows without a reading are dropped, and each half hour takes its day's mean temperature. Models
are fitted on 2017 and scored on 2018 days whose temperature falls within the 2017 range. Run from
the repository root::

    uv run --extra plotting python docs/scripts/related_rows_figure.py
"""

from __future__ import annotations

import warnings
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import superglm as sg

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "french_demand"
STYLE = ROOT / "docs" / "_static" / "superglm.mplstyle"
IMAGE = ROOT / "docs" / "images" / "related-rows" / "demand_by_temperature.png"
PORTAL = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
FILES = {
    "demand": (
        "eco2mix-national-cons-def",
        {
            "select": "date,heure,consommation",
            "where": "date_heure>=date'2017-01-01' and date_heure<date'2019-01-01'",
            "order_by": "date_heure",
        },
    ),
    "temperature": (
        "temperature-quotidienne-regionale",
        {"select": "date,avg(tmoy) as tmoy", "group_by": "date", "order_by": "date"},
    ),
}
RED, BLUE, GREY = "#D6402B", "#2E5AAC", "#6B7280"


def load() -> pd.DataFrame:
    """Load fitted rows with date, week (Monday), hour, temperature, day_type and demand (GW)."""
    DATA.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, (dataset, query) in FILES.items():
        path = DATA / f"{name}.csv"
        if not path.exists():
            with urlopen(f"{PORTAL}/{dataset}/exports/csv?{urlencode(query)}", timeout=120) as page:
                path.write_bytes(page.read())
        tables[name] = pd.read_csv(path, sep=";", encoding="utf-8-sig").dropna()
    demand, temperature = tables["demand"], tables["temperature"]
    by_day = temperature.set_index(temperature["date"].str[:10])["tmoy"]
    demand = demand.assign(temperature=demand["date"].map(by_day)).dropna()
    date = pd.to_datetime(demand["date"])
    clock = demand["heure"].str.split(":", expand=True).astype(float)
    day = date.dt.dayofweek
    return pd.DataFrame(
        {
            "date": date,
            "week": date - pd.to_timedelta(day, unit="D"),
            "hour": clock[0] + clock[1] / 60,
            "temperature": demand["temperature"],
            "day_type": np.select([day == 5, day == 6], ["saturday", "sunday"], "weekday"),
            "demand": demand["consommation"] / 1000,
        }
    ).reset_index(drop=True)


def fit(df: pd.DataFrame, cluster: str | None, *, levels: bool = False) -> sg.SuperGLM:
    terms = [sg.s("temperature", k=30), sg.s("hour", k=12, period=24), sg.cat("day_type")]
    terms += [sg.re("week")] if levels else []
    return sg.SuperGLM(family="gaussian", terms=terms, cluster=cluster).fit_reml(df, df["demand"])


def said(model: sg.SuperGLM, new: pd.DataFrame) -> str:
    """Format the temperature curve's summary metrics and error on ``new`` as one line."""
    term = model.term_inference("temperature", n_points=300)
    width = np.median(2 * (np.log(term.ci_upper) - term.log_relativity))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 2018 weeks are unseen random effect levels.
        miss = np.sqrt(np.mean((model.predict(new) - new["demand"]) ** 2))
    return (
        f"{term.edf:.1f} degrees of freedom, band {width:.2f} GW wide, "
        f"curve spans {np.ptp(term.log_relativity):.0f} GW, error on 2018 {miss:.2f} GW"
    )


def main() -> None:
    table = load()
    seen = table[table["date"].dt.year == 2017].reset_index(drop=True)
    new = table[table["date"].dt.year == 2018]
    new = new[new["temperature"].between(seen["temperature"].min(), seen["temperature"].max())]
    print(f"{len(seen):,} half hours of 2017 in {seen['week'].nunique()} weeks")
    plt.style.use(STYLE)
    figure, panels = plt.subplots(1, 2, figsize=(9.0, 3.9), sharey=True)
    for panel, cluster, colour, title in zip(
        panels,
        (None, "week"),
        (RED, BLUE),
        ("Rows taken as independent", 'cluster="week"'),
        strict=True,
    ):
        model = fit(seen, cluster)
        term = model.term_inference("temperature", n_points=300)
        height = term.log_relativity
        reach = np.log(term.ci_upper) - height
        left = seen["demand"] - model.predict(seen)
        left += np.interp(seen["temperature"], term.x, height)
        daily = left.groupby(seen["date"]).mean()
        warmth = seen.groupby("date")["temperature"].first()
        panel.scatter(warmth, daily, s=9, color=GREY, alpha=0.35, linewidths=0)
        panel.fill_between(term.x, height - reach, height + reach, color=colour, alpha=0.2, lw=0)
        panel.plot(term.x, height, color=colour)
        panel.set(title=title, xlabel="Daily mean temperature (°C)")
        print(f"cluster={cluster!r}: {said(model, new)}")
        if cluster is not None:
            print(model.summary()["clusters"])
    panels[0].set_ylabel("Effect on demand (GW)")
    figure.tight_layout()
    IMAGE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(IMAGE)
    for cluster in (None, "week"):
        model = fit(seen, cluster, levels=True)
        print(f're("week"), cluster={cluster!r}: {said(model, new)}')


if __name__ == "__main__":
    main()
