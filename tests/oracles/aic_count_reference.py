"""Generate the synthetic books for ``tests/test_information_criteria.py`` and ``aic_count_reference.R``.

    uv run python tests/oracles/aic_count_reference.py DIR
    Rscript tests/oracles/aic_count_reference.R DIR

Writes ``tests/fixtures/aic_count_books.npz`` (fixed seeds) and ``DIR/six.csv``
for the six-family comparison. The R script prints the numbers pinned by the test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

FIXTURE = Path(__file__).parents[1] / "fixtures" / "aic_count_books.npz"


def six_families() -> dict[str, np.ndarray]:
    """Generate 3,000 rows with a linear term, 40 levels and responses for six families."""
    rng, n = np.random.default_rng(11), 3000
    g, x = rng.integers(0, 40, n), rng.uniform(0, 1, n)
    eta = 0.8 * x + rng.normal(0, 0.25, 40)[g]
    mu = np.exp(eta - 1)
    book = {"g": g, "x": x, "poisson": rng.poisson(mu)}
    book["gaussian"] = eta + rng.normal(0, 1, n)
    book["nb"] = rng.poisson(mu * rng.gamma(1, 1, n))
    book["gamma"] = rng.gamma(2, np.exp(eta) / 2)
    book["tweedie"] = np.array([rng.gamma(1.0, 1, k).sum() for k in book["poisson"]])
    book["binomial"] = rng.binomial(1, 1 / (1 + np.exp(1.5 - eta)))
    return book


def two_curves() -> dict[str, np.ndarray]:
    """Generate 1,500 positive count rows driven by two smooth curves."""
    rng, n = np.random.default_rng(20261224), 1500
    x, z = rng.uniform(0, 1, n).round(2), rng.uniform(0, 1, n).round(2)
    rng.integers(0, 30, n), rng.normal(0, 0.06, 30)
    claims = rng.poisson(np.exp(1.6 + 0.25 * np.sin(5 * x) + 0.10 * np.cos(4 * z)))
    return {"x": x, "z": z, "y": np.maximum(claims, 1)}


def ruled(seed: int) -> dict[str, np.ndarray]:
    """Generate 150 count rows where ``z`` is increasing for odd ``seed`` and flat otherwise."""
    rng = np.random.default_rng(4000 + seed)
    x, z = rng.uniform(size=150).round(3), rng.uniform(size=150).round(3)
    rise = 0.5 * z**3 if seed % 2 else 0.0
    return {"x": x, "z": z, "y": rng.poisson(np.exp(0.8 + 0.5 * np.sin(5 * x) + rise))}


def ruled_effect() -> dict[str, np.ndarray]:
    """Generate 150 count rows on a wave and six levels for a monotone-curve test."""
    rng = np.random.default_rng(20261224)
    x = rng.uniform(size=150).round(3)
    rng.uniform(size=150)
    g = rng.integers(0, 6, 150)
    eta = 1.0 + 0.5 * np.sin(2 * np.pi * x) + rng.normal(0, 0.3, 6)[g]
    return {"x": x, "g": g, "y": rng.poisson(np.exp(eta))}


def small(values: np.ndarray) -> np.ndarray:
    """Store counts as uint8 and floats as float32; tests cast both back to float64."""
    return values.astype(np.uint8 if values.dtype.kind in "iu" else np.float32)


if __name__ == "__main__":
    books = {"six": six_families(), "curves": two_curves(), "ruled": ruled_effect()}
    books |= {f"ruled{seed}": ruled(seed) for seed in (0, 1, 3)}
    np.savez_compressed(
        FIXTURE, **{f"{k}_{name}": small(v) for k, b in books.items() for name, v in b.items()}
    )
    stored = {name: small(v).astype(np.float64) for name, v in books["six"].items()}
    pd.DataFrame(stored).to_csv(Path(sys.argv[1]) / "six.csv", index=False, float_format="%.17g")
