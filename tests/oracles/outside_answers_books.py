"""Generate the two simulated datasets shared by superglm and the outside scripts.

Writes ``policies.csv`` (1,200 rows with counts, binary outcomes, claim amounts, pure premiums
and dealers nested inside brokers) and ``losses.csv`` (800 rows with one response column per
continuous distributional family) under ``tests/fixtures/outside_answers/``. Values are rounded
before writing so every library reads the same numbers from disk.

    python tests/oracles/outside_answers_books.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

BOOKS = Path(__file__).resolve().parents[1] / "fixtures" / "outside_answers"


def policies(n=1200):
    r = np.random.default_rng(2712)
    age, value, idle = (
        r.integers(18, 81, n),
        r.gamma(3, 6, n).round(1) + 2,
        r.uniform(0, 1, n).round(3),
    )
    region = r.choice(list("ABCDE"), n, p=[0.35, 0.25, 0.2, 0.12, 0.08])
    group, dealer, months = r.integers(1, 9, n), r.integers(0, 40, n), r.integers(1, 13, n)
    of_broker, of_dealer = r.normal(0, 0.35, 8), r.normal(0, 0.35, 40)
    level, turn = np.array([0.0, 0.2, -0.2, 0.3, 0.1]), np.array([0.0, 0.7, -0.7, 0.9, 0.3])
    of_region = np.searchsorted(list("ABCDE"), region)
    a, v = (age - 18) / 62, np.minimum(value, 50) / 50
    eta = 0.7 * np.cos(4.5 * a) + 0.12 * np.sin(6 * v) + 0.4 * np.sin(group * 0.75)
    eta = eta + level[of_region] + turn[of_region] * np.sin(5 * a) + 1.5 * np.sin(3 * a) * (v - 0.4)
    eta = eta + of_broker[dealer // 5] + of_dealer[dealer]
    mean = np.exp(eta) * months / 12
    many = np.exp(eta + 0.3)
    amount = np.exp(6 + 0.6 * eta)
    k = r.poisson(mean / 0.75)
    return pd.DataFrame(
        {
            "age": age, "value": value, "idle": idle, "region": region, "band": group,
            "broker": [f"b{d // 5}" for d in dealer], "dealer": [f"d{d:02d}" for d in dealer], "months": months,
            "claims": r.poisson(mean), "many": r.negative_binomial(2.0, 2.0 / (2.0 + many)),
            "sale": (r.random(n) < 1 / (1 + np.exp(0.8 - eta))).astype(int),
            "amount": r.gamma(1 / 0.6**2, amount * 0.6**2).round(2),
            "cost": np.where(k > 0, r.gamma(np.maximum(k, 1) * 1.0, 120.0), 0.0).round(2),
        }
    )  # fmt: skip


def losses(n=800):
    r = np.random.default_rng(2713)
    x, z = r.uniform(-1, 1, n).round(3), r.uniform(-1, 1, n).round(3)
    sigma, skew, tail = np.exp(-0.3 + 0.3 * z), 0.35 + 0.2 * x, 1 / (1 + np.exp(0.6 - 0.5 * z))
    shape = 0.6 + 0.3 * x
    k = shape**-2
    gengamma = np.exp(1 + 0.5 * x + sigma * np.log(r.gamma(k) / k) / shape)
    side = np.where(r.random(n) < (1 + skew) / 2, 1 + skew, skew - 1)
    logistic = r.random(n)
    book = {
        "gengamma": gengamma,
        "pareto": np.exp(0.4 + 0.7 * x) * np.expm1(-tail * np.log(r.random(n))) / tail,
        "lognormal": np.exp(1 + 0.5 * x + sigma * r.normal(size=n)),
        "two_piece": 0.4 + 0.9 * x + sigma * side * np.abs(r.normal(size=n)),
        "loglogistic": np.exp(1 + 0.5 * x) * (logistic / (1 - logistic)) ** np.exp(-0.7 - 0.2 * z),
    }
    return pd.DataFrame({"x": x, "z": z} | {name: y.round(6) for name, y in book.items()})


if __name__ == "__main__":
    BOOKS.mkdir(exist_ok=True)
    policies().to_csv(BOOKS / "policies.csv", index=False)
    losses().to_csv(BOOKS / "losses.csv", index=False)
