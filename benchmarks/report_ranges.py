"""Empirical coverage simulation for ``report()``'s 95% group ranges.

    uv run python benchmarks/report_ranges.py --tables 2000
    uv run python benchmarks/report_ranges.py --tables 200 --rows 400 --outcome rate

Each table has ``--rows`` rows in 37 groups (all rows, two continuous columns in ten bins, a
six-level uneven factor, and ten prediction bins), under right, slightly wrong or clearly wrong
models, either unrelated or in 146 or 20 clusters. Nominal simultaneous coverage is 95%;
``wrong`` counts false "over your limit" calls with the limit set at the largest true miss.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy import special, stats

from superglm.inference.ranges import Ranges

OUTCOMES = ("count", "rare", "amount", "yesno", "rate", "copies", "counted")
MODELS = ("right", "slight", "clear")


def design(n: int, rng: np.random.Generator) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return each row's predicted average, about 1, and its group in every input."""
    a, b = rng.uniform(size=(2, n))
    level = rng.choice(6, n, p=[0.35, 0.25, 0.2, 0.1, 0.06, 0.04])
    mean = np.exp(0.8 * np.sin(2 * np.pi * a) + 0.4 * b + 0.1 * level)
    mean /= mean.mean()

    def bands(values: np.ndarray) -> np.ndarray:
        return np.argsort(np.argsort(values)) * 10 // n

    codes = [np.zeros(n, dtype=int), bands(a), bands(b), np.unique(level, return_inverse=True)[1]]
    return mean, [*codes, bands(mean)]


def law(outcome: str, mean: np.ndarray, wide: np.ndarray):
    """Return the law with average ``mean`` and spread ``wide`` times the usual one."""
    if outcome in ("amount", "copies", "counted"):
        return stats.gamma(1.0 / wide**2, scale=mean * wide**2)
    variance = np.maximum((mean + mean**2 / 4.0) * wide**2, mean * (1.0 + 1e-6))
    size = mean**2 / (variance - mean)
    return stats.nbinom(size, size / (size + mean))


def table(outcome: str, model: str, clusters: int, n: int, rng: np.random.Generator):
    """Draw one table; return the ranges, then outcome, prediction, truth, weight and place."""
    mean, codes = design(n, rng)
    weight, one = np.ones(n), np.ones(n)
    off = {"right": one, "slight": np.where(codes[1] < 3, 0.98, 1.0)}
    ratio = off.get(model, np.where(codes[1] == 2, 0.88, 1.0))
    wide = {"right": one, "slight": 1.03 * one}
    wide = wide.get(model, np.where(codes[4] < 5, 1 / 1.20, 1 / 0.82))
    cluster = np.arange(n) if not clusters else rng.integers(0, clusters, n)
    shared = rng.normal(size=cluster.max() + 1)[cluster]
    part = 0.15 if clusters else 0.0
    u = stats.norm.cdf(np.sqrt(part) * shared + np.sqrt(1.0 - part) * rng.normal(size=n))
    u = np.clip(u, 1e-15, 1 - 1e-15)
    if outcome == "yesno":
        mean = special.expit(-1.5 + np.log(mean))
        return (
            Ranges(codes, cluster),
            (u > 1 - ratio * mean) * 1.0,
            mean,
            ratio * mean,
            weight,
            None,
        )
    if outcome == "rare":
        mean = 0.1 * mean
        y = stats.poisson.ppf(u, ratio * mean)
        return Ranges(codes, cluster), y, mean, ratio * mean, weight, None
    if outcome == "rate":
        weight = rng.uniform(0.2, 3.0, n)
        y = stats.poisson.ppf(u, weight * ratio * mean) / weight
        return Ranges(codes, cluster), y, mean, ratio * mean, weight, None
    mean = 20.0 * mean
    y, said = law(outcome, ratio * mean, wide).ppf(u), law(outcome, mean, one)
    place = said.cdf(y)
    if outcome == "count":
        below = said.cdf(y - 1.0)
        place = below + rng.uniform(size=n) * (place - below)
    if outcome == "counted":
        weight = rng.integers(1, 4, n)
        return Ranges(codes, cluster, weight), y, mean, ratio * mean, weight, place
    if outcome == "copies":
        copies = np.repeat(np.arange(n), rng.integers(1, 4, n))
        codes, y, mean, ratio, weight, place = (
            [code[copies] for code in codes],
            *(values[copies] for values in (y, mean, ratio, weight, place)),
        )
        cluster = cluster[copies]
    return Ranges(codes, cluster), y, mean, ratio * mean, weight, place


def main() -> None:
    parse = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parse.add_argument("--tables", type=int, default=200)
    parse.add_argument("--rows", type=int, default=3_474)
    parse.add_argument("--outcome", choices=OUTCOMES, action="append")
    parse.add_argument("--seed", type=int, default=0)
    asked = parse.parse_args()
    print("outcome    model   clusters  averages hold  wrong     spread holds  surprises hold")
    for outcome in asked.outcome or OUTCOMES:
        for model in MODELS:
            for clusters in (0, 146, 20):
                rng = np.random.default_rng([asked.seed, OUTCOMES.index(outcome), clusters])
                line(outcome, model, clusters, asked.tables, asked.rows, rng)


def line(outcome: str, model: str, clusters: int, tables: int, n: int, rng) -> None:
    """Draw the tables of one case and print how often each line's ranges hold."""
    held, wrong, spread, far = 0, 0, 0, 0
    for _ in range(tables):
        ranges, y, mean, truth, weight, place = table(outcome, model, clusters, n, rng)
        _, low, high = ranges.averages(weight * y, weight * mean, never_below_zero=True)
        true = ranges.total(weight * truth) / ranges.total(weight * mean)
        held += bool(np.all(np.isnan(low) | ((low <= true) & (true <= high))))
        most = np.abs(true - 1.0).max() + 1e-9
        wrong += bool(np.any((low - 1.0 > most) | (high - 1.0 < -most)))
        if place is not None and model == "right":
            for name, hit, due in (
                ("spread", np.abs(place - 0.5) < 0.25, 0.5),
                ("far", np.abs(place - 0.5) > 0.495, 0.01),
            ):
                _, low, high = ranges.shares(ranges.copies * hit)
                good = bool(np.all((low <= due) & (due <= high)))
                spread, far = spread + good * (name == "spread"), far + good * (name == "far")
    shares = f"{100 * spread / tables:13.1f} {100 * far / tables:15.1f}"
    if model != "right" or outcome in ("rare", "yesno", "rate"):
        shares = f"{'-':>13} {'-':>15}"
    rows = f"{outcome:10} {model:7} {clusters or 'none':>8} {100 * held / tables:14.1f}"
    print(f"{rows} {100 * wrong / tables:6.1f} {shares}", flush=True)


if __name__ == "__main__":
    main()
