"""Synthetic policy and claim tables shared by the agent-skill snippet tests.

Builds a motor book split by customer alongside synthetic claim amounts using the
documentation's column names. Region ``R12`` has no claims and ``VehValue`` is blank
on 6% of rows, keeping the fixture small enough for quick fits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
REGIONS = [f"R{i:02d}" for i in range(1, 13)]
REGION_SHARES = np.array([20, 16, 13, 11, 9, 8, 7, 6, 4, 3, 2, 1]) / 100


def policies(n: int, seed: int) -> pd.DataFrame:
    """Return a synthetic policy book of ``n`` rows (about three per customer) with Poisson counts from a known yearly rate."""
    rng = np.random.default_rng(seed)
    book = pd.DataFrame(
        {
            "Customer": rng.integers(0, n // 3, n).astype(str),
            "Year": rng.choice([2023, 2024, 2025], n),
            "Exposure": np.round(rng.uniform(0.05, 1, n) ** 0.5, 3),
            "DrivAge": np.clip(np.round(18 + rng.gamma(3.2, 9.5, n)), 18, 90),
            "VehAge": np.clip(np.round(rng.gamma(1.9, 4, n)), 0, 30),
            "VehPower": rng.choice(np.arange(4.0, 13), n),
            "BonusMalus": np.clip(np.round(50 + rng.exponential(18, n)), 50, 150),
            "Density": np.round(np.exp(rng.normal(5.5, 1.6, n))) + 1,
            "Region": rng.choice(REGIONS, n, p=REGION_SHARES),
            "VehBrand": rng.choice([f"B{i}" for i in range(1, 9)], n),
            "VehGas": rng.choice(["Diesel", "Regular"], n),
            "Month": rng.choice(MONTHS, n),
            "Hour": rng.integers(0, 24, n).astype(float),
        }
    )
    bands = pd.cut(
        book["VehAge"], [-1, 1, 4, 9, 14, 99], labels=["0-1", "2-4", "5-9", "10-14", "15+"]
    )
    book["VehAgeBand"] = bands.astype(str)
    book.loc[rng.random(n) < 0.03, "VehAgeBand"] = "MISSING"
    book["LogDensity"] = np.log(book["Density"])
    month = book["Month"].map(MONTHS.index)
    rate = np.exp(
        -1.5
        + 0.9 * np.exp(-(book["DrivAge"] - 18) / 8)
        - 0.02 * book["VehAge"]
        + 0.012 * (book["BonusMalus"] - 60)
        + 0.08 * (book["LogDensity"] - 5.5)
        + book["Region"].map(dict(zip(REGIONS, rng.normal(0, 0.2, 12))))
        + 0.2 * np.cos(2 * np.pi * month / 12)
        + 0.3 * (book["DrivAge"] < 30) * (book["VehPower"] - 8) / 4
    )
    book["ClaimNb"] = rng.poisson(rate * book["Exposure"]).astype(float)
    book.loc[book["Region"] == "R12", "ClaimNb"] = 0.0
    return book


def claim_amounts(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a synthetic claim table and positive amounts with wider spread for diesel and a 3% heavy tail."""
    rng = np.random.default_rng(seed)
    claims = policies(n, seed).drop(columns=["ClaimNb", "Exposure"])
    spread = np.where(claims["VehGas"] == "Diesel", 1.3, 0.9)
    mean = np.exp(7.4 + 0.4 * np.exp(-(claims["DrivAge"] - 18) / 10) - 0.02 * claims["VehAge"])
    amount = np.exp(np.log(mean) - spread**2 / 2 + spread * rng.standard_normal(n))
    large = rng.random(n) < 0.03
    amount[large] = 20_000 * (1 + rng.pareto(2.2, large.sum()))
    return claims, np.asarray(amount)


def snippet_names(n: int = 9_000, n_claims: int = 5_000) -> dict[str, Any]:
    """Return a fresh namespace holding training and holdout policy tables (``df``, ``test``) and claim tables (``claims``, ``claims_test``)."""
    rng = np.random.default_rng(9)
    book = policies(n, seed=1)
    book["VehValue"] = np.round(np.exp(rng.normal(9.4, 0.5, n)), -2)
    book.loc[rng.random(n) < 0.06, "VehValue"] = np.nan
    split = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=2)
    fitted, kept = next(split.split(book, groups=book["Customer"]))
    df, test = book.iloc[fitted].reset_index(drop=True), book.iloc[kept].reset_index(drop=True)
    claims, amount = claim_amounts(n_claims, seed=2)
    first = np.arange(n_claims) % 10 < 7
    return {
        "book": book,
        "df": df,
        "y": df["ClaimNb"].to_numpy(),
        "exposure": df["Exposure"],
        "test": test,
        "y_test": test["ClaimNb"].to_numpy(),
        "exposure_test": test["Exposure"],
        "claims": claims[first].reset_index(drop=True),
        "amount": amount[first],
        "claims_test": claims[~first].reset_index(drop=True),
        "amount_test": amount[~first],
    }
