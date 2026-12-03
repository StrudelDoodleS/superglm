"""The offset check and its fix on the real freMTPL2 book (rows O4 and O11).

The book is freMTPL2 with claims recounted from the severity file
(``examples/fremtpl2_data.py``), the banded Poisson GLM of the design's
evidence (nine categoricals, no selection penalty) and offset log exposure.
Every pinned number comes from the design's evidence run
(``check_results.json`` and ``fix_results.json``), whose banded fit matched
statsmodels to 3.7e-6 relative; they are compared at the fit's tolerance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import superglm as sg

from . import _datasets

_FREQ_SKIP_REASON = _datasets.skip_reason("freMTPL2freq.parquet")
_SEV_SKIP_REASON = _datasets.skip_reason("freMTPL2sev.parquet")

BOOK_SKIP = pytest.mark.skipif(
    _FREQ_SKIP_REASON is not None or _SEV_SKIP_REASON is not None,
    reason=_FREQ_SKIP_REASON or _SEV_SKIP_REASON or "",
)

_BANDED = ["age", "bm", "vage", "pow", "dens", "Area", "VehBrand", "VehGas", "Region"]
#: The calendar bands in years of exposure: under a month, 1-3, 3-6, 6-9 and 9-12
#: months, and a full year.
_CALENDAR = [0.0, 1 / 12, 3 / 12, 6 / 12, 9 / 12, 0.999, 1.0]
#: The fit's convergence tolerance, which every pinned number is read at.
_FIT_RTOL = 1e-4

# (rows, actual over expected, lower, upper) per calendar band, in sample.
_IN_SAMPLE_CALENDAR = [
    (114790, 1.856453, 1.706136, 2.015968),
    (108019, 1.537455, 1.455813, 1.622309),
    (131299, 1.142531, 1.100176, 1.186036),
    (92494, 1.027110, 0.988076, 1.067233),
    (62056, 0.971039, 0.931197, 1.012083),
    (169349, 0.827988, 0.805477, 0.850944),
]
# The same per equal-weight band of the offset: ten asked for, nine filled.
_IN_SAMPLE_BANDS = [
    (70122, 2.911879, 2.605608, 3.242772),
    (61987, 1.522456, 1.368270, 1.688544),
    (71334, 1.547200, 1.441218, 1.658585),
    (66725, 1.281724, 1.204509, 1.362382),
    (71443, 1.102719, 1.046343, 1.161214),
    (64962, 1.024762, 0.973927, 1.077451),
    (68376, 1.016246, 0.972450, 1.061422),
    (33709, 0.935195, 0.881036, 0.991672),
    (169349, 0.827988, 0.804340, 0.852124),
]
_IN_SAMPLE_SLOPE = (0.6657802343038877, 0.008771722721035251)

# Held out: (rows, actual over expected, outside) per equal-weight band.
_HELD_OUT_OFFSET_ONLY = [
    (14037, 2.551729, True),
    (12393, 1.576265, True),
    (14332, 1.543593, True),
    (13298, 1.241428, True),
    (14354, 1.117583, False),
    (12946, 0.975023, False),
    (13522, 1.029976, False),
    (6781, 0.865207, True),
    (33791, 0.830395, True),
]
_HELD_OUT_FIXED = [
    (14037, 0.956971, False),
    (12393, 0.991645, False),
    (14332, 0.989865, False),
    (13298, 0.986387, False),
    (14354, 0.983431, False),
    (12946, 0.914123, False),
    (13522, 1.093462, False),
    (6781, 1.025030, False),
    (33791, 0.967213, False),
]
_HELD_OUT_SLOPES = {"offset_only": (0.6723984, 0.0197854), "fixed": (1.0058694, 0.0187703)}
_DEVIANCE_GAIN = (-0.0048296596, 0.0006248640)


def _banded(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["age"] = pd.cut(df.DrivAge, [17, 21, 25, 30, 40, 50, 60, 70, 120]).astype(str)
    X["bm"] = pd.cut(df.BonusMalus, [0, 50, 55, 60, 70, 80, 100, 250]).astype(str)
    X["vage"] = pd.cut(df.VehAge, [-1, 0, 2, 5, 10, 15, 200]).astype(str)
    X["pow"] = df.VehPower.clip(upper=12).astype(str)
    X["dens"] = pd.cut(np.log(df.Density), 8).astype(str)
    for column in ["Area", "VehBrand", "VehGas", "Region"]:
        X[column] = df[column].astype(str)
    return X.assign(Exposure=df.Exposure.to_numpy(float))


def _model(extra=None) -> sg.SuperGLM:
    features = {column: sg.Categorical(base="first") for column in _BANDED}
    features.update(extra or {})
    return sg.SuperGLM(family="poisson", selection_penalty=0, features=features)


@pytest.fixture(scope="module")
def book():
    df = _datasets.load_freq_corrected()
    X = _banded(df)
    y = df.ClaimNb.to_numpy(float)
    return X, y, np.log(X["Exposure"].to_numpy())


def _assert_table(bands: pd.DataFrame, pinned) -> None:
    rows, ratio, *limits = (np.array(column) for column in zip(*pinned, strict=True))
    np.testing.assert_array_equal(bands["rows"], rows)
    np.testing.assert_allclose(bands["ratio"], ratio, rtol=_FIT_RTOL, atol=0)
    if limits and limits[0].dtype != bool:
        np.testing.assert_allclose(bands["lower"], limits[0], rtol=_FIT_RTOL, atol=0)
        np.testing.assert_allclose(bands["upper"], limits[1], rtol=_FIT_RTOL, atol=0)
    else:
        np.testing.assert_array_equal(bands["outside"], limits[0])


@BOOK_SKIP
def test_in_sample_the_check_reproduces_the_exposure_finding(book):
    X, y, o = book
    model = _model().fit(X, y, offset=o)

    calendar = model.offset_check(X, y, offset=o, offset_source="Exposure", edges=_CALENDAR)
    assert calendar.relation == "per_unit"
    _assert_table(calendar.bands, _IN_SAMPLE_CALENDAR)
    assert calendar.slope == pytest.approx(_IN_SAMPLE_SLOPE[0], rel=_FIT_RTOL, abs=0)
    assert calendar.slope_se == pytest.approx(_IN_SAMPLE_SLOPE[1], rel=_FIT_RTOL, abs=0)
    assert calendar.rows_fitted

    bands = model.offset_check(X, y, offset=o)
    _assert_table(bands.bands, _IN_SAMPLE_BANDS)
    assert bands.n_outside == 7


def _deviance(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return 2.0 * (log_term - (y - mu))


@pytest.mark.slow
@BOOK_SKIP
def test_held_out_the_smooth_of_the_offset_takes_every_band_inside(book):
    X, y, o = book
    held = np.random.default_rng(20261202).random(len(y)) < 0.2
    train = ~held
    offset_only = _model().fit(X[train], y[train], offset=o[train])
    fixed = _model({sg.OFFSET: sg.Spline(k=10, select=True)}).fit_reml(
        X[train], y[train], offset=o[train]
    )

    checks = {
        name: model.offset_check(X[held], y[held], offset=o[held])
        for name, model in (("offset_only", offset_only), ("fixed", fixed))
    }
    _assert_table(checks["offset_only"].bands, _HELD_OUT_OFFSET_ONLY)
    _assert_table(checks["fixed"].bands, _HELD_OUT_FIXED)
    assert (checks["offset_only"].n_outside, checks["fixed"].n_outside) == (6, 0)
    for name, (slope, se) in _HELD_OUT_SLOPES.items():
        assert checks[name].slope == pytest.approx(slope, rel=1e-3, abs=0)
        assert checks[name].slope_se == pytest.approx(se, rel=1e-3, abs=0)
        assert not checks[name].rows_fitted

    years = float(np.exp(o[held]).sum())
    gain = _deviance(y[held], fixed.predict(X[held], offset=o[held])) - _deviance(
        y[held], offset_only.predict(X[held], offset=o[held])
    )
    assert gain.sum() / years == pytest.approx(_DEVIANCE_GAIN[0], rel=1e-3, abs=0)
    paired_se = np.std(gain, ddof=1) * np.sqrt(len(gain)) / years
    assert paired_se == pytest.approx(_DEVIANCE_GAIN[1], rel=1e-3, abs=0)
