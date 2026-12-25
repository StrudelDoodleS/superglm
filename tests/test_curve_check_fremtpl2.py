"""Curve-check regression tests anchored to the real freMTPL2 motor book.

Uses claims recounted from the severity file (``examples/fremtpl2_data.py``) with
four 10-function curves, three categorical factors and log exposure as offset.
Checks both fixed-size estimates against mgcv 1.9-5 refits and held-off value
remedies against a single four-fifths train, one-fifth holdout split.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from superglm import Categorical, OrderedCategorical, Spline, SuperGLM

from . import _datasets

_FREQ_SKIP_REASON = _datasets.skip_reason("freMTPL2freq.parquet")
_SEV_SKIP_REASON = _datasets.skip_reason("freMTPL2sev.parquet")

BOOK_SKIP = pytest.mark.skipif(
    _FREQ_SKIP_REASON is not None or _SEV_SKIP_REASON is not None,
    reason=_FREQ_SKIP_REASON or _SEV_SKIP_REASON or "",
)

CURVES = ["DrivAge", "VehAge", "BonusMalus", "LogDensity"]
FACTORS = ["VehBrand", "Region", "VehGas"]


def _deviance(y, mu):
    log_term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return 2.0 * float(np.sum(log_term - (y - mu)))


def _book():
    """Load the corrected freMTPL2 covariates, claim counts and log exposure."""
    book = _datasets.load_freq_corrected()
    X = book[CURVES[:3] + FACTORS].assign(LogDensity=np.log(book["Density"].to_numpy(float)))
    return X, book["ClaimNb"].to_numpy(float), np.log(book["Exposure"].to_numpy(float))


def _model(**typed):
    features = {c: Spline(k=10) for c in CURVES} | {c: Categorical() for c in FACTORS} | typed
    return SuperGLM(family="poisson", features=features, discrete=True)


@BOOK_SKIP
def test_a_size_saves_what_aic_falls_by_on_a_refit_in_mgcv():
    """A user asking for k=20 or k=40 on freMTPL2 would get wrong savings if they disagreed with mgcv 1.9-5 ``bam`` fREML refits (natural cubic splines on the same even knots, each curve refitted alone)."""
    X, y, offset = _book()
    model = _model().fit_reml(X, y, offset=offset)
    falls = {
        20: {"BonusMalus": 246.34, "DrivAge": 10.50, "VehAge": -0.33},
        40: {"BonusMalus": 293.58, "DrivAge": 7.88, "VehAge": -1.16},
    }
    for k, fall in falls.items():
        table = model.curve_check(k=k).set_index("term").loc[list(fall)]
        assert (np.abs(table["saves"] - list(fall.values())) < table["saves_se"] / 4).all()


@BOOK_SKIP
def test_bonus_malus_is_told_the_values_off_its_curve():
    """A user checking freMTPL2 would miss Bonus-Malus values standing off the curve or get a saving misaligned with held-out deviance."""
    X, y, offset = _book()
    out = np.random.default_rng(20261224).integers(0, 5, len(y)) == 0

    def fit(rows, **typed):
        model = _model(**typed).fit_reml(rows[~out], y[~out], offset=offset[~out])
        return model, _deviance(y[out], model.predict(rows[out], offset=offset[out]))

    model, before = fit(X)
    table = model.curve_check()
    # Only BonusMalus misses a pattern; the other three curves stay silent.
    assert table["term"][0] == "BonusMalus" and table["try"][1:].tolist() == ["", "", ""]
    row = table.iloc[0]
    text = X["BonusMalus"].astype(int).astype(str)
    values = {label: float(label) for label in text.unique()}
    specials = json.loads(row["try"].removeprefix("specials="))
    # 62 and 58 are one and two years after a claim from 50 on the French scale.
    assert specials[:2] == ["62", "58"]
    typed = OrderedCategorical(values=values, basis=Spline(k=10), specials=specials)
    bigger, after = fit(X.assign(BonusMalus=text), BonusMalus=typed)
    # Holding values off keeps effective_df well below a 115-function spline (106 df).
    assert bigger.result.effective_df < 75
    share = np.exp(offset[out]).sum() / np.exp(offset[~out]).sum()
    said, error = row["saves"] * share, row["saves_se"] * share
    # Combine estimate SE with held-out deviance variance (roughly 4 * saving).
    assert abs(before - after - said) < 2 * np.hypot(error, 2 * np.sqrt(said))
