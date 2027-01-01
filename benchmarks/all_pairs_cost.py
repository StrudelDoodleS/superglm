"""Cost of the all-pairs row kernel and of whole fits on a made-up wide table: one JSON line for one arm.

    uv run python benchmarks/all_pairs_cost.py --rows 100000 --threads 1
    uv run python benchmarks/all_pairs_cost.py --part fit --ridges each --effects 2500

The table has 60 correlated columns, 1,770 pairs: yes/no columns with a rare level, factors with
uneven levels, ten even bands, and three near-copies.

What was compared (31 December 2026, one core of a busy EPYC 9645, 16 vectors). The row loops
alone, without joint keys, sums into the tables plus reads back, best of five:

    plain Numba loops, nothing fetched ahead        0.91 s
    vector code (block_ops), lists by level         0.086 s   kept
    vector code, one list a row, found by index     0.189 s
    vector code, row blocks 16 bytes off a line     0.152 s   where NumPy's own arrays start
    single precision, lists by level                0.064 s   products off by 1e-5: too coarse

Whole products with the loops kept, 0.050 s on one thread and 0.021 s on eight when the machine
was quiet:

    every pair of uncommon levels visited           28.7 million partner entries, twice
    joint keys (row_keys)                           9.9 million; kept
    sorting the rows so that neighbours share keys  no faster
    huge pages for the work space                   no faster

Whole fits of 100,000 rows with 11 probes (1 January 2027; the first two rows one core beside other
work, the last two the machine to themselves). The named terms are every column's own effects with
one ridge, 328 coefficients, or those and factors of 100 to 1,000 levels, 2,828. Before, each turn
settled the smoothing and inverted the named block to do so, and the design was a SciPy sparse one:

                                     328 coefficients           2,828 coefficients
    before, one core                 6.1 s, 59 factorisations   119 s, 58 factorisations
    now, one core                    2.4 s, 7 factorisations    5.6 s, 8 factorisations
    now, one core, machine quiet     2.3 s                      not timed
    now, eight threads, quiet        1.0 s                      not timed

Both take 16 and 15 kernel calls before and now. On eight threads a loop of pure arithmetic ran at
full speed on this machine, but one that only reads memory did 1.5 times the work of one thread.
The first fit's kernel calls took 1.0 s on one thread and 0.4 s on eight.

Tried for the whole fit and dropped:

    rounds on a sample of the rows first            a perfect start saved no kernel call
    spare places for parts of the residual          no fewer kernel calls, more vectors
    single precision for the small matrices         15 ms a pass and not 39, but wrong "no pairs"
    each thread reading tables onto its own rows    slower: each repeats every key's set-up
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy.special import ndtri

from superglm.all_pairs import named
from superglm.all_pairs.columns import pair_columns
from superglm.all_pairs.designs import DenseColumns, LevelEffects, StackedDesign
from superglm.all_pairs.kernel import PairKernel
from superglm.all_pairs.named import Penalty
from superglm.all_pairs.reml import fit_pairs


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


def made_up_response(codes, levels, seed: int = 0):
    """An effect for every level, tables for 60 pairs drawn at random, and unit noise."""
    rng = np.random.default_rng(seed + 99)
    rows, columns = codes.shape
    mean = np.zeros(rows)
    for c in range(columns):
        mean += 0.1 * rng.normal(size=levels[c])[codes[:, c]]
    for _ in range(60):
        a, b = rng.choice(columns, 2, replace=False)
        table = 0.15 * rng.normal(size=(levels[a], levels[b]))
        mean += table[codes[:, a], codes[:, b]]
    return mean + rng.normal(size=rows)


def kernel_line(options) -> dict:
    """The kernel's set-up, products and random signs."""
    small = pair_columns(*made_up_table(2_000, columns=options.columns))
    warm = PairKernel(small, threads=options.threads)  # compiles
    warm.product(np.ones((2_000, options.vectors)))
    warm.signs(options.vectors, 0)
    codes, levels = made_up_table(options.rows, columns=options.columns)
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
    return dict(
        vectors=options.vectors,
        entries=kernel.entries,
        visited=kernel.visited,
        product_min_s=round(min(products), 4),
        product_median_s=round(float(np.median(products)), 4),
        signs_s=round(signs, 4),
        build_s=round(built, 3),
        kernel_mb=round(kernel.memory(options.vectors) / 1e6),
    )


def whole_fit(rows: int, columns: int, threads: int, ridges: str, effects: int, probes: int):
    """A fit on a made-up table and a dict of its seconds and work counts.

    The named terms are an intercept, every column's own levels, and for ``effects`` above zero a
    factor of that many levels. ``ridges`` is ``"one"`` for all of them or ``"each"`` for one a column.
    """
    codes, levels = made_up_table(rows, columns=columns)
    response = made_up_response(codes, levels)
    parts = [DenseColumns(np.ones((rows, 1)))]
    own = pair_columns(codes, levels)
    parts.append(LevelEffects(own, threads=threads))
    sizes = [int(count) for count in levels]
    if effects:
        factor = np.random.default_rng(7).integers(0, effects, (rows, 1))
        parts.append(LevelEffects(pair_columns(factor, np.array([effects])), threads=threads))
        sizes.append(effects)
    ends = 1 + np.r_[0, np.cumsum(sizes)]
    spans = zip(ends[:-1], ends[1:], strict=True) if ridges == "each" else [(1, ends[-1])]
    penalties = [Penalty(slice(a, b), np.ones(b - a), int(b - a)) for a, b in spans]
    kernel = PairKernel(own, threads=threads)
    seconds, calls, product = [0.0], [0], kernel.product

    def timed(block):
        started = time.perf_counter()
        out = product(block)
        seconds[0] += time.perf_counter() - started
        calls[0] += 1
        return out

    kernel.product = timed
    factorisations, factor = [0], named.lower_factor

    def counted(matrix):
        factorisations[0] += 1
        return factor(matrix)

    named.lower_factor = counted
    try:
        started = time.perf_counter()
        fit = fit_pairs(StackedDesign(parts), penalties, kernel, response, probes=probes)
        whole = time.perf_counter() - started
    finally:
        named.lower_factor = factor
    return fit, dict(
        named=int(ends[-1]),
        ridges=len(penalties),
        fit_s=round(whole, 2),
        kernel_s=round(seconds[0], 2),
        kernel_calls=calls[0],
        factorisations=factorisations[0],
        turns=fit.rounds,
        shrinkage=round(fit.shrinkage, 1),
        converged=fit.converged,
    )


def main() -> None:
    import resource  # Unix only; kept local so tests on all platforms can import made_up_table

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=["kernel", "fit"], default="kernel")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--columns", type=int, default=60)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--vectors", type=int, default=16, help="kernel: vectors a product")
    parser.add_argument("--repeats", type=int, default=9, help="kernel: products timed")
    parser.add_argument("--ridges", choices=["one", "each"], default="one", help="fit")
    parser.add_argument("--effects", type=int, default=0, help="fit: levels of one more factor")
    parser.add_argument("--probes", type=int, default=15, help="fit")
    options = parser.parse_args()
    if options.part == "kernel":
        line = kernel_line(options)
    else:
        settings = options.threads, options.ridges, options.effects, options.probes
        whole_fit(3_000, options.columns, *settings)  # compiles
        line = whole_fit(options.rows, options.columns, *settings)[1]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    shared = dict(rows=options.rows, columns=options.columns, threads=options.threads)
    print(json.dumps({**shared, **line, "peak_rss_mb": round(peak)}))


if __name__ == "__main__":
    main()
