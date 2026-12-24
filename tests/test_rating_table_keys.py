"""Printed interval keys of banded rating tables partition all training values without gaps or overlaps.

If these tests fail, a downstream consumer parsing printed interval keys misses
rows sitting at the largest value or matches them to the wrong rating band.
"""

import re

import numpy as np
import pandas as pd
import pytest

import superglm as sg

N = 2_000
STRATEGIES = ("exposure_quantile", "winsorized", "uniform", "exact")


@pytest.fixture(scope="module", params=["decimals", "whole numbers"])
def fitted(request):
    """Fit a Poisson model whose covariate and exposure both have mass at their upper caps."""
    rng = np.random.default_rng(20)
    x = rng.gamma(4.0, 7.0, N)
    x = np.minimum(x if request.param == "decimals" else np.floor(x), 40.0)
    X = pd.DataFrame({"x": x, "area": rng.choice(["A", "B"], N)})
    offset = np.log(np.minimum(rng.uniform(0.2, 1.3, N), 1.0))
    eta = offset + 0.5 * np.sin(x / 8.0) + 0.02 * x * (X["area"] == "B")
    features = {"x": sg.Spline(k=6), "area": sg.Categorical(base="A")}
    model = sg.SuperGLM(family="poisson", features=features, interactions=[("x", "area")])
    y = rng.poisson(np.exp(eta)).astype(float)
    return model.fit_reml(X, y, offset=offset), X, y, offset


def _rows(table, x):
    """Map each value in ``x`` to its single matching row index from printed interval keys alone."""
    parts = [re.fullmatch(r"\[(.+), (.+)([)\]])", key).groups() for key in table.iloc[:, 0]]
    low, high = (np.array([float(part[end]) for part in parts]) for end in (0, 1))
    closed = np.array([part[2] == "]" for part in parts])
    x = np.asarray(x, dtype=float)[:, None]
    holds = (low <= x) & ((x < high) | (closed & (x == high)))
    assert np.all(holds.sum(axis=1) == 1)
    return holds.argmax(axis=1)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_reader_of_the_keys_finds_the_factors_the_package_uses(fitted, strategy):
    """Parsing printed main-effect and interaction keys reproduces the package's banded predictions."""
    model, X, y, offset = fitted
    options = {"offset": offset, "n_bins": 20, "bin_strategy": strategy}
    payload = model.rating_table_payload(X, y, impact_bins=(), **options)
    tables = {block.name: block.table for block in (*payload.main_effects, *payload.interactions)}
    curve, pair = tables["x"], tables["x:area"]
    assert 1 < len(curve) <= 20 < X["x"].nunique()

    rows, in_b = _rows(curve, X["x"]), (X["area"] == "B").to_numpy()
    np.testing.assert_array_equal(np.bincount(rows, minlength=len(curve)), curve["Weight"])
    read = payload.base_relativity * np.exp(offset) * curve["Relativity"].to_numpy()[rows]
    read *= pair[["A", "B"]].to_numpy()[_rows(pair, X["x"]), in_b.astype(int)]
    read *= tables["area"].set_index("area")["Relativity"].loc[X["area"]].to_numpy()
    used = model.discretization_impact(X, y, features=["x", "x:area"], **options).predictions
    np.testing.assert_allclose(read, used, rtol=1e-12)


@pytest.mark.parametrize("strategy", STRATEGIES[:3])
def test_a_reader_of_a_banded_offset_finds_every_multiplier(fitted, strategy):
    """Parsing printed banded-offset keys assigns every multiplier to one band matching its mean factor."""
    model, X, y, offset = fitted
    payload = model.rating_table_payload(
        X, y, offset=offset, offset_kind="binned", n_bins=20, bin_strategy=strategy, impact_bins=()
    )
    table = next(block.table for block in payload.main_effects if block.kind == "offset")
    rows = _rows(table, np.exp(offset))
    weight = np.bincount(rows, minlength=len(table))
    np.testing.assert_array_equal(weight, table["Weight"])
    held = weight > 0
    mean = np.bincount(rows, np.exp(offset), len(table))[held] / weight[held]
    np.testing.assert_allclose(table["Relativity"][held], mean, rtol=1e-12)
