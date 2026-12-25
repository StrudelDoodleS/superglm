"""Write the saved date-column fixture of ``tests/test_date_columns.py`` with superglm v0.45.0.

Run with the v0.45.0 release on the path (commit 98c49753a), for example from
``git worktree add --detach <dir> v0.45.0``:

    PYTHONPATH=<dir>/src python scripts/make_saved_v045_dates_fixture.py \\
        tests/fixtures/saved_v0_45_0

Writes ``dates.pkl.xz``, an xz-compressed pickle holding 150 synthetic counts by a
start date, a birth date (both stored as ``datetime64[us]``), and an area, together
with three fitted models — a default ``SuperGLM``, a ``SuperGLM(retain_fit_state=False)``,
and a ``SuperLSS`` — and the predictions v0.45.0 produced for each.
"""

from __future__ import annotations

import lzma
import os
import pickle
import sys

import numpy as np
import pandas as pd

import superglm as sg


def book(n: int = 150) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(45)
    days = rng.integers(0, 3650, n), rng.integers(0, 18250, n)
    start = pd.Timestamp("2015-01-01") + pd.to_timedelta(days[0], unit="D")
    born = pd.Timestamp("1950-01-01") + pd.to_timedelta(days[1], unit="D")
    X = pd.DataFrame({"start": start, "born": born, "area": rng.choice(["a", "b"], n)})
    X = X.astype({"start": "datetime64[us]", "born": "datetime64[us]"})
    eta = 0.5 + np.sin(days[0] / 900) + days[1] / 20000 + 0.3 * (X.area == "b")
    return X, rng.poisson(np.exp(eta)).astype(float)


def main(out_dir: str) -> None:
    X, y = book()
    terms = [sg.s("start", k=5), sg.term("born", sg.Numeric()), sg.cat("area")]
    glm = {"family": "poisson", "selection_penalty": 0.0, "terms": terms}
    family = sg.NegativeBinomialLS()
    models = {
        "kept": sg.SuperGLM(**glm),
        "released": sg.SuperGLM(**glm, retain_fit_state=False),
        "lss": sg.SuperLSS(family, family.mean(*terms), family.theta()),
    }
    record = {"version": sg.__version__, "frame": X}
    for name, model in models.items():
        record[name] = {"model": model.fit_reml(X, y), "prediction": np.asarray(model.predict(X))}
    os.makedirs(out_dir, exist_ok=True)
    with lzma.open(os.path.join(out_dir, "dates.pkl.xz"), "wb") as handle:
        pickle.dump(record, handle, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main(sys.argv[1])
