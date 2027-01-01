"""Search box floor for uneven knots on heavily skewed columns."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import Spline, SuperGLM
from superglm._lambda_box import LambdaBox, bound_warning_message


def _money(seed: int = 5, n: int = 2_000):
    """Return a heavily skewed column with cluster labels, a log-scale wave, and the RNG."""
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
    """Lowering the floor removes the bound warning and cuts RMSE from 0.46 to 0.25."""
    X, wave, rng = _money()
    y = wave + rng.normal(0.0, 0.5, len(X))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(SuperGLM(family="gaussian", features=_curve(), **options), method)(X, y)
    assert np.sqrt(np.mean((model.predict(X) - wave) ** 2)) < 0.35


@pytest.mark.pins_behaviour
def test_clusters_keep_a_money_curves_standard_errors():
    """Pin finite standard errors under cluster= so the empty-curve check matches the floor."""
    X, wave, rng = _money(seed=4)
    y = wave + rng.normal(0.0, 0.2, 100)[X["label"]] + rng.normal(0.0, 0.5, len(X))
    model = SuperGLM(family="gaussian", features=_curve(), cluster="label").fit_reml(X, y)
    assert np.all(np.isfinite(model.term_inference("x").se_log_relativity))


@pytest.mark.pins_behaviour
def test_clusters_withhold_errors_of_a_flat_curve_beside_a_money_curve():
    """Pin NaN standard errors for a nearly flat curve beside a skewed curve under cluster=."""
    X, wave, rng = _money()
    X["flat"] = 1.0 + 1e-7 * rng.uniform(size=len(X))
    y = wave + rng.normal(0.0, 0.2, 100)[X["label"]] + rng.normal(0.0, 0.5, len(X))
    curves = {**_curve(), "flat": Spline(k=8, boundary=(0.0, 2.0))}
    model = SuperGLM(family="gaussian", features=curves, cluster="label").fit_reml(X, y)
    assert np.all(np.isnan(model.term_inference("flat").se_log_relativity))
    assert np.all(np.isfinite(model.term_inference("x").se_log_relativity))


@pytest.mark.pins_behaviour
def test_a_third_order_curve_keeps_the_limit_for_the_whole_fit():
    """Pin the standard floor when a skewed order-2 curve joins an uneven order-3 curve,
    so its clustered standard errors stay finite."""
    X, wave, rng = _money()
    X["z"] = rng.lognormal(0.0, 2.5, len(X))
    y = wave + np.sin(1.5 * np.log(X["z"] + 1e-3)) + rng.normal(0.0, 0.5, len(X))
    curves = {**_curve(m=3), "z": Spline(k=12, knot_strategy="quantile")}
    model = SuperGLM(family="gaussian", features=curves, cluster="label").fit_reml(X, y)
    assert model._reml_result.lambda_box == LambdaBox()
    assert np.all(np.isfinite(model.term_inference("x").se_log_relativity))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("knots", [{"k": 5, "knot_strategy": "quantile"}, {"knots": [5.0]}])
def test_a_constant_column_has_no_knot_widths_to_compare(knots):
    """Pin that a B-spline on a constant column fits cleanly with the standard floor."""
    X, wave, rng = _money()
    X["constant"] = 5.0
    curves = {"x": Spline(k=8), "constant": Spline(kind="bs", **knots)}
    model = SuperGLM(family="gaussian", features=curves).fit_reml(X, rng.normal(size=len(X)))
    assert model._reml_result.lambda_box == LambdaBox()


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
    """Default knots, difference penalties, and order-3 penalties keep the standard floor."""
    from superglm.features._spline_penalties import knot_stiffness

    X, wave, rng = _money()
    y = wave + rng.normal(0.0, 0.5, len(X))
    model = SuperGLM(family="gaussian", features={"x": Spline(k=12, **options)}).fit_reml(X, y)
    assert (knot_stiffness(model._specs.values()) > 1.0) is lowered
    assert (model._reml_result.lambda_box.floor < LambdaBox().floor / 1e6) is lowered


def test_the_limit_warning_names_the_limit_in_force():
    """The bound warning quotes the lowered search box floor rather than 1e-06."""
    box = LambdaBox(unit=0.5, stiffness=2.0**20)
    message = bound_warning_message([("x", "floor", box.floor, box.floor, box.unit)])
    assert message is not None and "1e-12 times" in message
