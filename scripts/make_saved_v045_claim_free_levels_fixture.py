"""Write the claim-free-levels fixture for ``tests/test_information_criteria.py`` using superglm v0.45.0.

Run the same way as ``scripts/make_saved_v045_held_level_fixture.py``. Writes
``claim_free_levels.pkl.xz``: 400 rows where factor ``a`` has two claim-free
levels out of six, a Poisson ``fit_reml`` fit retaining its rows (``kept``),
and an editor Refit offsets fit holding curve ``z`` from a released fit
(``refit``).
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
from superglm.editor import EditorSession


def main(out_dir: str) -> None:
    rng, n = np.random.default_rng(45), 400
    columns = {name: rng.uniform(size=n).round(2) for name in "xz"}
    columns["a"] = rng.choice(list("123456"), n)
    y = rng.poisson(np.exp(0.5 + np.sin(3 * columns["x"]) + 0.5 * np.cos(5 * columns["z"])))
    y = np.where(np.isin(columns["a"], ["5", "6"]), 0.0, y)
    X = pd.DataFrame(columns)
    features = {"x": sg.Spline(k=6), "z": sg.Spline(k=6), "a": sg.Categorical()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sg.SeparationWarning)
        kept, released = (
            sg.SuperGLM(family="poisson", features=features, retain_fit_state=keep).fit_reml(
                X, y, reml_tol=1e-10, pirls_tol=1e-12, max_reml_iter=300
            )
            for keep in (True, False)
        )
        session = EditorSession.from_model(released, terms=list(features), train_data=(X, y))
        session.select_indices("z", [10, 11])
        session.shift("z", 0.5)
        refit = session.refit_with_edited_offset("z")
        refit.summary()  # Populate summary caches as in a model read before saving.
    record = {"version": sg.__version__, "columns": columns, "y": y, "kept": kept, "refit": refit}
    with lzma.open(os.path.join(out_dir, "claim_free_levels.pkl.xz"), "wb") as handle:
        pickle.dump(record, handle, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main(sys.argv[1])
