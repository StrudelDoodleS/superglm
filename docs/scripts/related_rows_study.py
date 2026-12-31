"""Reproduce the three simulation tables in ``docs/how-to/fit-related-rows.md``.

``ways`` simulates 60 clusters of 25 ordered rows with two smooth covariates: ``day`` (constant
within each cluster) and ``row`` (varying per row). Unit-variance noise is generated in three
forms: independent per row, half from a shared cluster shift, and 80% from a within-cluster AR(1)
drift (coefficient 0.9). Every method fits the same datasets. Error is RMSE against the true curve
at 200 grid points (both centred to zero mean over the rows); band is pointwise 95% confidence
band coverage.

``signals`` simulates 750 dates of 30 shares with a persistent per-share signal (AR(1) coefficient
0.98) and overlapping 21-day cumulative returns sharing 30% common daily variance. The signal has
no true effect, so nominal 5% rejection should stay near 5%.

``limits`` asks the same of a straight line over 1,512 dates (six years), where the assumptions
behind ``horizon=21`` fail. The first four cases hold a baseline, half-year spells that double or
halve volatility, and half-year spells whose payoff per unit of signal is drawn anew around zero
(small or large). In the others the signal follows the price as a yield does: it is an AR(1)
(coefficient 0.9995) whose shocks have correlation -0.95 with the day's return. Run from the
repository root::

    uv run python docs/scripts/related_rows_study.py ways           # 200 datasets, about 7 min
    uv run python docs/scripts/related_rows_study.py signals        # 200 datasets, about 3 min
    uv run python docs/scripts/related_rows_study.py limits         # 600 datasets, about 25 min
    uv run python docs/scripts/related_rows_study.py signals 20 40  # datasets 20-39 as CSV rows
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

import superglm as sg

GROUPS, ROWS = 60, 25
TRUTH = {
    "day": lambda x: 0.6 * np.sin(2 * np.pi * x),
    "row": lambda x: 0.6 * np.cos(3 * np.pi * x),
}
SHAPES = ("each row its own", "one shift a group", "drift inside a group")
WAYS = {
    "neither": {},
    're("group")': {"levels": True},
    'cluster="group"': {"cluster": "group"},
    "both": {"levels": True, "cluster": "group"},
    "fit_ncv(groups=)": {"held_out": True},
}
DATES, SHARES, AHEAD = 750, 30, 21
YEARS_6, SPELL = 1512, 126
READS = {
    "neither": {},
    'cluster="date"': {"cluster": "date"},
    'cluster="date", horizon=21': {"cluster": "date", "horizon": AHEAD},
}


def drifting(rng: np.random.Generator, steps: int, series: int, kept: float) -> np.ndarray:
    """Simulate ``series`` unit-variance AR(1) columns with persistence ``kept`` over ``steps``."""
    found = rng.standard_normal((steps, series))
    for t in range(1, steps):
        found[t] = kept * found[t - 1] + np.sqrt(1 - kept**2) * found[t]
    return found


def grouped(shape: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng([SHAPES.index(shape), seed])
    noise = rng.standard_normal((GROUPS, ROWS))
    if shape == "one shift a group":
        noise = np.sqrt(0.5) * (noise + rng.standard_normal((GROUPS, 1)))
    elif shape == "drift inside a group":
        noise = np.sqrt(0.2) * noise + np.sqrt(0.8) * drifting(rng, ROWS, GROUPS, 0.9).T
    group = np.repeat(np.arange(GROUPS), ROWS)
    day, row = rng.random(GROUPS)[group], rng.random(len(group))
    y = TRUTH["day"](day) + TRUTH["row"](row) + noise.ravel()
    return pd.DataFrame({"group": group, "day": day, "row": row, "y": y})


def ways(seeds: range) -> pd.DataFrame:
    found = []
    for shape in SHAPES:
        for seed in seeds:
            table = grouped(shape, seed)
            for way, options in WAYS.items():
                terms = [sg.s(name, k=14) for name in TRUTH]
                terms += [sg.re("group")] if options.get("levels") else []
                model = sg.SuperGLM(family="gaussian", terms=terms, cluster=options.get("cluster"))
                if options.get("held_out"):
                    model.fit_ncv(table, table["y"], groups=table["group"])
                else:
                    model.fit_reml(table, table["y"])
                for name, curve in TRUTH.items():
                    term = model.term_inference(name)
                    gap = term.log_relativity - curve(term.x) + np.mean(curve(table[name]))
                    held = np.abs(gap) <= np.log(term.ci_upper) - term.log_relativity
                    found.append((shape, name, way, np.sqrt(np.mean(gap**2)), np.mean(held)))
    return pd.DataFrame(found, columns=["noise", "curve", "way", "error", "band"])


def signals(seeds: range) -> pd.DataFrame:
    found = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        signal = drifting(rng, DATES, SHARES, 0.98)
        days = DATES + AHEAD
        daily = np.sqrt(0.3) * rng.standard_normal((days, 1))
        daily = daily + np.sqrt(0.7) * rng.standard_normal((days, SHARES))
        total = np.vstack([np.zeros(SHARES), np.cumsum(daily, axis=0)])
        table = pd.DataFrame(
            {
                "date": np.repeat(np.arange(DATES), SHARES),
                "signal": signal.ravel(),
                "ahead": (total[AHEAD:] - total[:-AHEAD])[:DATES].ravel(),
            }
        )
        for way, options in READS.items():
            model = sg.SuperGLM(family="gaussian", terms=[sg.s("signal", k=10)], **options)
            model.fit_reml(table, table["ahead"])
            row = next(row for row in model.summary()._coef_rows if row.is_spline)
            found.append((way, row.wald_p < 0.05, row.edf))
    return pd.DataFrame(found, columns=["way", "called real", "degrees of freedom"])


def called_real(signal: np.ndarray, daily: np.ndarray, horizon: int) -> bool:
    """Return whether a straight line in ``signal`` is significant at 5% for ``AHEAD`` returns."""
    total = np.cumsum(daily, axis=0)
    table = pd.DataFrame(
        {
            "date": np.repeat(np.arange(YEARS_6), signal.shape[1]),
            "signal": signal[:YEARS_6].ravel(),
            "ahead": (total[AHEAD:] - total[:-AHEAD])[:YEARS_6].ravel(),
        }
    )
    model = sg.SuperGLM(family="gaussian", terms=["signal"], cluster="date", horizon=horizon)
    model.fit(table, table["ahead"])
    return next(row for row in model.summary()._coef_rows if row.name == "signal").p < 0.05


def limits(seeds: range) -> pd.DataFrame:
    found, days = [], YEARS_6 + AHEAD
    spell = np.arange(days) // SPELL
    for seed in seeds:
        rng = np.random.default_rng([7, seed])
        signal = drifting(rng, days, 20, 0.98)
        daily = rng.standard_normal((days, 1)) + rng.standard_normal((days, 20))
        pays = rng.standard_normal((spell[-1] + 1, 1))[spell]
        for case, moves in (
            ("nothing special", daily),
            ("volatility by spell", daily * 2.0 ** np.sign(pays)),
            ("payoff by spell, small", daily + 0.016 * pays * signal),
            ("payoff by spell, large", daily + 0.05 * pays * signal),
        ):
            for reach in (AHEAD, SPELL):
                found.append((case, f"horizon={reach}", called_real(signal, moves, reach)))
        for shares in (1, 20, 100):
            own = rng.standard_normal((days, shares)) if shares > 1 else 0.0
            daily = (rng.standard_normal((days, 1)) + own) / np.sqrt(1 + (shares > 1))
            shock = -0.95 * daily + np.sqrt(1 - 0.95**2) * rng.standard_normal(daily.shape)
            follows = rng.standard_normal((days, shares))
            for t in range(1, days):
                follows[t] = 0.9995 * follows[t - 1] + np.sqrt(1 - 0.9995**2) * shock[t]
            case, ranks = f"follows the price, {shares}", np.argsort(np.argsort(follows, axis=1))
            found.append((case, "horizon=21", called_real(follows, daily, AHEAD)))
            if shares == 1:
                found.append((case, "horizon=126", called_real(follows, daily, SPELL)))
            else:
                found.append((case, "ranked in the day", called_real(ranks, daily, AHEAD)))
    return pd.DataFrame(found, columns=["case", "way", "called real"])


def main(part: str, first: str = "", last: str = "") -> None:
    warnings.simplefilter("ignore")
    studies = {"ways": (ways, 200), "signals": (signals, 200), "limits": (limits, 600)}
    study, sets = studies[part]
    if first:
        study(range(int(first), int(last))).to_csv(sys.stdout, index=False)
        return
    table = study(range(sets))
    by = [name for name in ("noise", "curve", "case", "way") if name in table]
    print(table.groupby(by, sort=False).mean().round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
