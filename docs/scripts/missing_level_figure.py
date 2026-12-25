"""Draw the vehicle-age figure for ``docs/how-to/rate-blank-values.md``.

Fits a Poisson model to half of ``freMTPL2`` with 10% of vehicle ages blanked at
random, using ``missing="level"`` on ``VehAge``, and saves ``model.plot("VehAge")``
showing the curve beside the blank rows' level.
Both data files must be in ``data/`` (``scripts/fetch_fremtpl.py``). Run from the repository root::

    uv run --extra plotting python docs/scripts/missing_level_figure.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import superglm as sg

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
IMAGE = ROOT / "docs" / "images" / "missing-level" / "vehicle_age.png"


def main(data: str = str(ROOT / "data")) -> None:
    from fremtpl2_data import load_corrected_freq

    policies = load_corrected_freq(data)
    rng = np.random.default_rng(2024)
    n = len(policies)
    claims = policies.ClaimNb.to_numpy(float)
    offset = np.log(policies.Exposure.to_numpy(float))
    X = pd.DataFrame(
        {
            "VehAge": policies.VehAge.clip(0, 20).astype(float),
            "DrivAge": policies.DrivAge.clip(18, 85).astype(float),
            "BonusMalus": policies.BonusMalus.clip(50, 150).astype(float),
            "VehBrand": policies.VehBrand.astype(str),
        }
    )
    X["VehAge"] = X["VehAge"].mask(rng.random(n) < 0.10)
    train = rng.random(n) < 0.5
    model = sg.SuperGLM(
        family="poisson",
        terms=[
            sg.s("VehAge", missing="level"),
            sg.s("DrivAge"),
            sg.s("BonusMalus"),
            sg.cat("VehBrand"),
        ],
        discrete=True,
    )
    model.fit_reml(X[train], claims[train], offset=offset[train])
    with plt.style.context(str(ROOT / "docs" / "_static" / "superglm.mplstyle")):
        fig = model.plot("VehAge", X=X[train], sample_weight=np.exp(offset[train]))
        IMAGE.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(IMAGE, dpi=150)
    print(model.term_inference("VehAge").missing)


if __name__ == "__main__":
    main(*sys.argv[1:])
