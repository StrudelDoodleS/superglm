"""Write the saved held-level fixture of ``tests/test_spline_cat_separation.py`` with superglm v0.45.0.

Run it with the v0.45.0 release on the path (commit 98c49753a), for example from
``git worktree add --detach <dir> v0.45.0``:

    PYTHONPATH=<dir>/src python scripts/make_saved_v045_held_level_fixture.py \\
        tests/fixtures/saved_v0_45_0

It writes ``held_level.pkl.xz``, an xz-compressed pickle of a record holding a
Poisson ``fit_reml`` of ``DrivAge`` by ``Area`` on 5,000 rows whose level B has
no claims from age 60 up, so its curve is held at age 59, with a grid of quotes
over every level and ages 16 to 95, the predictions v0.45.0 made on them, and
the level's main effect and curve as that release reported them.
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


def book(n: int = 5000) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(20261209)
    young = rng.uniform(size=n) < 0.35
    age = np.where(young, rng.integers(18, 30, size=n), rng.integers(30, 91, size=n)).astype(float)
    area = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    eta = -0.3 + 0.6 * np.exp(-(age - 18) / 12.0)
    eta += np.where(area == "B", np.log(1.10), np.where(area == "C", np.log(0.9), 0.0))
    y = rng.poisson(np.exp(eta)).astype(float)
    y[(area == "B") & (age >= 60.0)] = 0.0
    return pd.DataFrame({"DrivAge": age, "Area": area}), y


def main(out_dir: str) -> None:
    X, y = book()
    model = sg.SuperGLM(
        family="poisson",
        features={"DrivAge": sg.Spline(n_knots=10), "Area": sg.Categorical(base="A")},
        interactions=[("DrivAge", "Area")],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sg.SeparationWarning)
        model.fit_reml(X, y)
    ages = np.arange(16.0, 96.0)
    quotes = pd.DataFrame(
        {"DrivAge": np.tile(ages, 3), "Area": np.repeat(["A", "B", "C"], ages.size)}
    )
    relativities = model.relativities()
    record = {
        "version": sg.__version__,
        "model": model,
        "quotes": quotes,
        "prediction": model.predict(quotes),
        "main_effect": relativities["Area"],
        "curve": relativities["DrivAge:Area[B]"],
    }
    os.makedirs(out_dir, exist_ok=True)
    with lzma.open(os.path.join(out_dir, "held_level.pkl.xz"), "wb") as handle:
        pickle.dump(record, handle, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main(sys.argv[1])
