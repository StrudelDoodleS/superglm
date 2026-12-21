"""Write the saved built-tabmat-split fixture with superglm v0.45.0.

Run it with the v0.45.0 release on the path (commit 98c49753a), for example from
``git archive v0.45.0 src | tar -x -C <dir>``:

    PYTHONPATH=<dir>/src python scripts/make_saved_v045_tabmat_fixture.py \\
        tests/fixtures/saved_v0_45_0

It writes ``tabmat_built_split.pkl.xz``, an xz-compressed pickle of a record
holding a converged Poisson ``SuperGLM`` fitted with one ``Numeric`` feature
and a 105-level ``Categorical`` feature (triggering v0.45.0's eager
``tabmat.SplitMatrix`` build), a quote frame, and the predictions v0.45.0 made
on those quotes.
"""

from __future__ import annotations

import lzma
import os
import pickle
import sys

import numpy as np
import pandas as pd

import superglm as sg


def book(n: int = 315, n_levels: int = 105) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(20261220)
    x = rng.normal(size=n)
    codes = np.resize(np.arange(n_levels, dtype=np.int64), n)
    rng.shuffle(codes)
    levels = [f"L{code:03d}" for code in range(n_levels)]
    cat = pd.Categorical.from_codes(codes, categories=levels)
    effect = (codes % 7 - 3) * 0.08
    y = rng.poisson(np.exp(-0.2 + 0.25 * x + effect)).astype(float)
    # Guarantee every level has positive response so the fit converges cleanly.
    for code in range(n_levels):
        idx = np.flatnonzero(codes == code)
        if y[idx].sum() == 0.0:
            y[idx[0]] = 1.0
    return pd.DataFrame({"x": x, "region": cat}), y


def main(out_dir: str) -> None:
    X, y = book()
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"x": sg.Numeric(), "region": sg.Categorical(base="first")},
        direct_solve="gram",
    )
    model.fit(X, y)
    assert model.result.converged
    assert model._dm._tabmat_holder.built is True
    assert model._dm._tabmat_holder.split is not None

    quotes = pd.DataFrame(
        {
            "x": np.linspace(-1.5, 1.5, 15),
            "region": [f"L{(i * 7) % 105:03d}" for i in range(15)],
        }
    )
    record = {
        "version": sg.__version__,
        "model": model,
        "quotes": quotes,
        "prediction": model.predict(quotes),
    }
    os.makedirs(out_dir, exist_ok=True)
    with lzma.open(os.path.join(out_dir, "tabmat_built_split.pkl.xz"), "wb") as handle:
        pickle.dump(record, handle, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main(sys.argv[1])
