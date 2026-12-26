"""Generate the superglm 0.45.0 saved-model fixture for ``tests/test_saved_thin_groups.py``.

Run with release v0.45.0 (commit 98c49753a) on ``PYTHONPATH``, for example from
``git worktree add --detach <dir> v0.45.0``::

    PYTHONPATH=<dir>/src python scripts/make_saved_v045_thin_groups_fixture.py \\
        tests/fixtures/saved_v0_45_0

Writes ``thin_groups.pkl.xz``, an xz-compressed pickle containing one record each for
``SuperGLM`` (Poisson) and ``SuperLSS`` (negative binomial): an age-by-region
``FactorSmooth(basis="sz")`` fitted to 700 policies (region ``R4`` has 4 policies and 1 claim;
``R5`` has 30 policies and none), the training data, a prediction grid covering every region
plus an unseen region across ages 18 to 80, and the predictions, summaries, and tables
produced by v0.45.0.
"""

from __future__ import annotations

import lzma
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import superglm as sg


def book(n: int = 700) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(45)
    region = rng.choice(["R0", "R1", "R2", "R3"], size=n).astype(object)
    region[:4], region[4:34] = "R4", "R5"
    age = np.round(18.0 + 62.0 * rng.beta(2.0, 2.5, size=n))
    claims = rng.poisson(np.exp(-1.2 + 0.7 * np.exp(-(age - 18.0) / 12.0))).astype(float)
    claims[:4], claims[4:34] = [1.0, 0.0, 0.0, 0.0], 0.0
    return pd.DataFrame({"age": age, "region": region}), claims


def fit(kind: str, X: pd.DataFrame, y: np.ndarray):
    curves = sg.FactorSmooth("age", group="region", basis="sz", k=5)
    terms = [sg.s("age", kind="ps", k=8), sg.interaction(curves)]
    if kind == "SuperGLM":
        return sg.SuperGLM(family="poisson", terms=terms).fit_reml(X, y)
    family = sg.NegativeBinomialLS()
    return sg.SuperLSS(family, family.mean(*terms), family.theta()).fit_reml(X, y)


def main(out_dir: str) -> None:
    assert sg.__version__ == "0.45.0", sg.__version__
    X, y = book()
    ages, regions = np.arange(18.0, 81.0, 2.0), ["R0", "R1", "R2", "R3", "R4", "R5", "never seen"]
    quotes = pd.DataFrame(
        {"age": np.tile(ages, len(regions)), "region": np.repeat(regions, len(ages))}
    )
    records = {}
    for kind in ("SuperGLM", "SuperLSS"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fit(kind, X, y)
            records[kind] = {
                "version": sg.__version__,
                "model": model,
                "X": X,
                "y": y,
                "quotes": quotes,
                "prediction": np.asarray(model.predict(quotes)),
                "summary": str(model.summary()) if kind == "SuperGLM" else model.summary(),
            }
            if kind == "SuperGLM":
                found, checks = model.factor_smooth("age:region:sz", grid=ages), model.metrics(X, y)
                records[kind] |= {
                    "table": found.table,
                    "curves": found.curves,
                    "average": model.relativities(with_se=True)["age"],
                    "leverage": np.asarray(checks.leverage),
                    "cooks_distance": np.asarray(checks.cooks_distance),
                    "sandwich": np.asarray(model.sandwich_covariance().se),
                }
    os.makedirs(out_dir, exist_ok=True)
    with lzma.open(os.path.join(out_dir, "thin_groups.pkl.xz"), "wb") as handle:
        pickle.dump(records, handle, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main(sys.argv[1])
