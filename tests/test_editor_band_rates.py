"""False-flag rates of the editor's 95% simultaneous checks on well-specified GammaLS fits.

Calibration by threshold, Mean reliability and Exceedance reliability share the same fitted datasets.
"""

from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from superglm import GammaLS, SuperLSS, s
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.mean_checks import exceedance_body, mean_body
from superglm.editor.threshold_checks import calibration_body
from tests._one_system import one_system

BOOKS = 200


def _known_truth_book(seed: int, n_fit: int = 200, n_held: int = 2000):
    """A GammaLS whose log Mean is linear in ``x`` (in the spline's null space), fitted on
    ``n_fit`` rows, with those rows and ``n_held`` more from the same law."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n_fit + n_held)})
    y = rng.gamma(1.0 / 0.36, np.exp(0.5 + X["x"].to_numpy()) * 0.36)
    family = GammaLS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lss = SuperLSS(family, family.mean(s("x", k=4)), family.scale()).fit(
            X.iloc[:n_fit], y[:n_fit], lambdas={"mean:x#wiggle": 1.0}
        )
    train = EvaluationDataset(name="train", label="Train", X=X.iloc[:n_fit], y=y[:n_fit])
    held = EvaluationDataset(
        name="validation", label="Validation", X=X.iloc[n_fit:].reset_index(drop=True), y=y[n_fit:]
    )
    return lss, train, held


@pytest.mark.slow
@one_system
def test_each_check_flags_about_one_calibrated_book_in_twenty():
    """Well-specified GammaLS fits must be flagged near the nominal 5% rate, not over-flagged by
    pointwise bands or missing fit uncertainty; ``n_held = 10 * n_fit`` exposes estimation noise."""
    flags = Counter()
    for seed in range(BOOKS):
        lss, train, held = _known_truth_book(20261203 + seed)
        bodies = {
            "calibration, fitted rows": calibration_body(lss, None, train),
            "calibration, held out": calibration_body(lss, None, held),
            "mean": mean_body(lss, None, held),
            "exceedance": exceedance_body(lss, None, held, 4.0),
        }
        for name, body in bodies.items():
            known = name == "calibration, fitted rows"
            assert body["level_source"] == ("known" if known else "simulated"), name
            flags[name] += body["flagged"]
    for name, highest in (
        ("calibration, fitted rows", 0.12),
        ("calibration, held out", 0.12),
        ("mean", 0.09),
        ("exceedance", 0.09),
    ):
        assert 0.02 <= flags[name] / BOOKS <= highest, (name, flags)
