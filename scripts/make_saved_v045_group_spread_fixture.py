"""Generate the v0.45.0 saved-model fixture for ``tests/test_group_errors.py``.

Run with the v0.45.0 release on ``PYTHONPATH`` (commit ``98c49753a``), as for
``make_saved_v045_held_level_fixture.py``:

    PYTHONPATH=<dir>/src python scripts/make_saved_v045_group_spread_fixture.py \\
        tests/fixtures/saved_v0_45_0

Writes ``group_spread.pkl.xz``: 500 synthetic log-normal responses by age and
region fitted with a Gamma ``fit_reml`` model and a ``RandomEffect`` for region,
saved both with and without retained fit state after caching ``summary()``, ``relativities()`` and
``metrics()`` errors, together with v0.45.0 predictions, errors and a robust
covariance of the retained model.
"""

from __future__ import annotations

import lzma
import os
import pickle
import sys

import numpy as np
import pandas as pd

import superglm as sg


def book(n: int = 500) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(11)
    X = pd.DataFrame(
        {"age": rng.integers(18, 80, n).astype(float), "region": rng.integers(0, 8, n)}
    )
    eta = 7.0 + 0.4 * np.exp(-(X.age - 18) / 15) + rng.normal(0, 0.4, 8)[X.region]
    return X, np.exp(eta).to_numpy() * rng.lognormal(-0.98, 1.4, n)


def main(out_dir: str) -> None:
    X, y = book()
    record = {"version": sg.__version__, "frame": X, "y": y}
    for name in ("kept", "released"):
        features = {"age": sg.Spline(kind="ps", k=6), "region": sg.RandomEffect()}
        model = sg.SuperGLM(family="gamma", features=features, retain_fit_state=name == "kept")
        model.fit_reml(X, y).summary()
        model.relativities(with_se=True)
        errors = model.metrics(X, y).coefficient_se
        record[name] = {"model": model, "prediction": model.predict(X), "errors": errors}
    record["robust"] = record["kept"]["model"].sandwich_covariance()
    os.makedirs(out_dir, exist_ok=True)
    with lzma.open(os.path.join(out_dir, "group_spread.pkl.xz"), "wb") as handle:
        pickle.dump(record, handle, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main(sys.argv[1])
