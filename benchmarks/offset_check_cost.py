"""Cost of the offset check, and of its fix, on a simulated book.

The check is two band sums and a two-parameter recalibration (a few Fisher
scoring steps on two columns), so its cost should be a small multiple of one
prediction pass. The fix is a refit: a model with ``sg.offset_smooth()``
fitted by ``fit_reml``, reported beside a plain ``fit_reml`` of the same model
without the smooth on the same rows.

The book has ``--rows`` rows, a 9-level and a 6-level categorical, a spline,
and offset log exposure with a quarter of rows tied at a full year; its true
exposure slope is 0.7. Times are wall seconds, the minimum of ``--repeats``.
Run it on one core, as the programme's timing rule asks::

    benchboard run-timed o1-offset-check 2 -- env OMP_NUM_THREADS=1 \\
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \\
        SUPERGLM_BLAS_THREADS=1 uv run python benchmarks/offset_check_cost.py --rows 120000

It prints one JSON object: the times, the work (Newton steps are not exposed,
so the prediction-pass count is reported instead), and the numbers read, so a
second run can be compared value for value.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import superglm as sg


def book(rows: int, seed: int = 20261202):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "region": rng.choice([f"r{i}" for i in range(9)], rows),
            "band": rng.choice([f"b{i}" for i in range(6)], rows),
            "age": rng.uniform(18.0, 80.0, rows),
        }
    )
    exposure = np.round(rng.uniform(0.01, 1.0, rows), 3)
    exposure[rng.random(rows) < 0.25] = 1.0
    level = np.exp(0.1 * X["region"].str[1:].astype(int) - 0.01 * (X["age"] - 45.0))
    y = rng.poisson(0.15 * level * exposure**0.7).astype(float)
    return X, y, np.log(exposure)


def model(with_smooth: bool) -> sg.SuperGLM:
    features = {"region": sg.Categorical(), "band": sg.Categorical(), "age": sg.Spline(k=8)}
    if with_smooth:
        features[sg.OFFSET] = sg.Spline(k=10, select=True)
    return sg.SuperGLM(family="poisson", features=features)


def best(fn, repeats: int):
    times, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=120_000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    X, y, o = book(args.rows)
    half = args.rows // 2
    train, held = slice(0, half), slice(half, None)
    Xt, yt, ot = X.iloc[train], y[train], o[train]
    Xh, yh, oh = X.iloc[held], y[held], o[held]

    plain_seconds, plain = best(lambda: model(False).fit_reml(Xt, yt, offset=ot), args.repeats)
    fix_seconds, fixed = best(lambda: model(True).fit_reml(Xt, yt, offset=ot), args.repeats)
    predict_seconds, _ = best(lambda: plain.predict(Xh, offset=oh), args.repeats)
    check_seconds, check = best(lambda: plain.offset_check(Xh, yh, offset=oh), args.repeats)
    _, fixed_check = best(lambda: fixed.offset_check(Xh, yh, offset=oh), 1)

    print(
        json.dumps(
            {
                "rows": args.rows,
                "held_out_rows": len(yh),
                "repeats": args.repeats,
                "seconds": {
                    "offset_check": check_seconds,
                    "predict_held_out": predict_seconds,
                    "fit_reml_plain": plain_seconds,
                    "fit_reml_with_offset_smooth": fix_seconds,
                },
                "ratios": {
                    "check_over_predict": check_seconds / predict_seconds,
                    "fix_over_plain_fit": fix_seconds / plain_seconds,
                },
                "read": {
                    "plain": {
                        "bands": check.n_bands,
                        "outside": check.n_outside,
                        "slope": check.slope,
                        "slope_se": check.slope_se,
                    },
                    "fixed": {
                        "bands": fixed_check.n_bands,
                        "outside": fixed_check.n_outside,
                        "slope": fixed_check.slope,
                        "slope_se": fixed_check.slope_se,
                    },
                },
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
