"""Cost of the all-pairs row kernel on a made-up wide table: one JSON line for one arm.

    uv run python benchmarks/all_pairs_cost.py --rows 100000 --threads 1

The table has 60 correlated columns, 1,770 pairs: yes/no columns with a rare level, factors with
uneven levels, ten even bands, and three near-copies.

What was compared (31 December 2026, one core of a busy EPYC 9645, 16 vectors). The row loops
alone, without joint keys, sums into the tables plus reads back, best of five:

    plain Numba loops, partner lists by level       0.91 s
    vector code (block_ops), lists by level         0.086 s   kept
    vector code, lists by row (no list per level)   0.189 s   half the memory for lists
    vector code, row blocks 16 bytes off a line     0.152 s   where NumPy's own arrays start
    single precision, lists by level                0.064 s   products off by 1e-5: too coarse

Whole products with the loops kept:

    every pair of uncommon levels visited           28.7 million partner entries, twice
    joint keys (row_keys)                           9.9 million; kept
    sorting the rows so that neighbours share keys  no faster
    huge pages for the work space                   no faster

Eight threads: one that read each key once and wrote the values down for another pass beat one
that let every thread unfold every key for its own rows, and gave the same bits.
"""

from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np
from scipy.special import ndtri

from superglm.all_pairs.columns import pair_columns
from superglm.all_pairs.kernel import PairKernel


def made_up_table(rows: int, seed: int = 0, columns: int = 60):
    """Codes and level counts of correlated columns cut from six shared normal factors."""
    noise = np.random.default_rng(seed)
    factors = noise.normal(size=(rows, 6))
    loadings = np.random.default_rng(12345).normal(size=(6, columns)) * 0.5
    latent = factors @ loadings + noise.normal(size=(rows, columns))
    shape = np.random.default_rng(54321)
    codes, levels = np.empty((rows, columns), np.int64), np.empty(columns, np.int64)
    for c in range(columns):
        if c < columns // 2:
            count, cuts = 2, [1 - shape.choice([0.01, 0.03, 0.1, 0.2, 0.4])]
        elif c < columns * 5 // 6:
            count = int(shape.integers(4, 13))
            shares = np.sort(shape.dirichlet(np.full(count, 0.6)))[::-1]
            cuts = np.cumsum(shares)[:-1]
        else:
            count, cuts = 10, np.arange(1, 10) / 10
        spread = np.sqrt((loadings[:, c] ** 2).sum() + 1)
        codes[:, c] = np.digitize(latent[:, c] / spread, ndtri(np.clip(cuts, 1e-6, 1 - 1e-6)))
        levels[c] = count
    for c in (5, 11, 17):
        codes[:, c + 1] = np.where(noise.random(rows) < 0.98, codes[:, c], codes[:, c + 1])
    return codes, levels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--vectors", type=int, default=16)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=9)
    options = parser.parse_args()
    small = pair_columns(*made_up_table(2_000))
    warm = PairKernel(small, threads=options.threads)  # compiles
    warm.product(np.ones((2_000, options.vectors)))
    warm.signs(options.vectors, 0)
    codes, levels = made_up_table(options.rows)
    started = time.perf_counter()
    kernel = PairKernel(pair_columns(codes, levels), threads=options.threads)
    built = time.perf_counter() - started
    rows = np.random.default_rng(1).normal(size=(options.rows, options.vectors))
    products = []
    for _ in range(options.repeats):
        started = time.perf_counter()
        kernel.product(rows)
        products.append(time.perf_counter() - started)
    started = time.perf_counter()
    kernel.signs(options.vectors, 0)
    signs = time.perf_counter() - started
    line = dict(
        rows=options.rows,
        vectors=options.vectors,
        threads=options.threads,
        entries=kernel.entries,
        visited=kernel.visited,
        product_min_s=round(min(products), 4),
        product_median_s=round(float(np.median(products)), 4),
        signs_s=round(signs, 4),
        build_s=round(built, 3),
        kernel_mb=round(kernel.memory(options.vectors) / 1e6),
        peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    )
    print(json.dumps(line))


if __name__ == "__main__":
    main()
