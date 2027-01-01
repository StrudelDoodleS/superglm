"""NEON: The smoothing search's lower limit on knots that follow a very skewed column."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import Spline, SuperGLM
from superglm._lambda_box import LambdaBox, bound_warning_message


def _money(seed: int = 5, n: int = 2_000):
    """NEON: A column as skewed as raw money amounts, and a wave over its logarithm."""
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0.0, 2.5, n)
    wave = np.sin(1.5 * np.log(x + 1e-3))
    return pd.DataFrame({"x": x, "label": rng.integers(0, 100, n)}), wave, rng


def _curve(**options):
    return {"x": Spline(k=12, knot_strategy="quantile", **options)}


@pytest.mark.parametrize(
    ("method", "options"),
    [
        ("fit_reml", {}),
        ("fit_reml", {"discrete": True}),
        ("fit_ncv", {}),
    ],
)
def test_quantile_knots_follow_a_wave_over_a_money_column(method, options):
    """NEON: Stopping at the unlowered limit, a fit warns and is 0.46 off the wave, not 0.25."""
    X, wave, rng = _money()
    y = wave + rng.normal(0.0, 0.5, len(X))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(SuperGLM(family="gaussian", features=_curve(), **options), method)(X, y)
    assert np.sqrt(np.mean((model.predict(X) - wave) ** 2)) < 0.35


@pytest.mark.pins_behaviour
def test_clusters_keep_a_money_curves_standard_errors():
    """NEON: Pin finite errors: a check at the unlowered limit would call the curve empty."""
    X, wave, rng = _money(seed=4)
    y = wave + rng.normal(0.0, 0.2, 100)[X["label"]] + rng.normal(0.0, 0.5, len(X))
    model = SuperGLM(family="gaussian", features=_curve(), cluster="label").fit_reml(X, y)
    assert np.all(np.isfinite(model.term_inference("x").se_log_relativity))


@pytest.mark.parametrize(
    ("options", "lowered"),
    [
        ({}, False),
        ({"kind": "ps", "knot_strategy": "quantile"}, False),
        ({"kind": "ns", "knot_strategy": "quantile"}, False),
        ({"m": 3, "knot_strategy": "quantile"}, False),
        ({"knot_strategy": "quantile"}, True),
    ],
)
def test_only_uneven_derivative_penalties_lower_the_limit(options, lowered):
    """NEON: Default knots and P-splines, whose penalty is already scaled, keep the limit."""
    from superglm.features._spline_penalties import knot_stiffness

    X, wave, _ = _money()
    model = SuperGLM(family="gaussian", features={"x": Spline(k=12, **options)}).fit_reml(X, wave)
    assert (knot_stiffness(model._specs.values()) > 1.0) is lowered
    assert (model._reml_result.lambda_box.floor < LambdaBox().floor / 1e6) is lowered


def test_the_limit_warning_names_the_limit_in_force():
    """NEON: Quoting 1e-06 on a lowered limit would name a number the search passed."""
    box = LambdaBox(unit=0.5, stiffness=2.0**20)
    message = bound_warning_message([("x", "floor", box.floor, box.floor, box.unit)])
    assert message is not None and "1e-12 times" in message
