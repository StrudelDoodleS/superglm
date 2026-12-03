"""Size and power of the offset check on simulated books (rows O2 and O3; slow).

Each book is drawn from a known law, fitted on half its rows and checked on
the other half, the held-out reading the check is built for. Where the offset
is right, the slope's 95% interval should exclude 1 about one time in twenty,
and the bands, held for the whole graph by Bonferroni, should flag at most
about that often. Counts here are overdispersed in the negative binomial
books (theta = 1), which a Poisson GLM's model-based standard error ignores
and the HC0 sandwich does not. Where the true slope is 0.7, the check should
find it nearly always, and its interval should cover 0.7 about 95 times in 100.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributions import NegativeBinomial

pytestmark = pytest.mark.slow

_Z = 1.959963984540054


def _book(rng, n: int, slope: float, theta: float | None):
    """One book: three areas, exposure with a quarter of rows tied at a full year."""
    area = rng.choice(["a", "b", "c"], n)
    exposure = np.round(rng.uniform(0.05, 1.0, n), 2)
    exposure[rng.random(n) < 0.25] = 1.0
    mean = 2.0 * exposure**slope * np.select([area == "b", area == "c"], [1.3, 0.8], 1.0)
    if theta is None:
        y = rng.poisson(mean)
    else:
        y = rng.negative_binomial(theta, theta / (theta + mean))
    return pd.DataFrame({"area": area}), y.astype(float), np.log(exposure)


def _checked(family, X, y, o, half: int):
    model = sg.SuperGLM(family=family, selection_penalty=0, features={"area": sg.Categorical()})
    model.fit(X.iloc[:half], y[:half], offset=o[:half])
    return model.offset_check(X.iloc[half:], y[half:], offset=o[half:])


def _rejects(check) -> bool:
    return abs(check.slope - 1.0) > _Z * check.slope_se


def test_a_right_offset_is_calm_on_poisson_books():
    rng = np.random.default_rng(20261202)
    books = 400
    slope_rejects = band_flags = 0
    for _ in range(books):
        X, y, o = _book(rng, 4_000, 1.0, None)
        check = _checked("poisson", X, y, o, 2_000)
        assert not check.rows_fitted
        slope_rejects += _rejects(check)
        band_flags += check.n_outside > 0
    assert 0.02 <= slope_rejects / books <= 0.08, slope_rejects
    assert 0.02 <= band_flags / books <= 0.09, band_flags


def test_a_right_offset_is_calm_on_overdispersed_books():
    rng = np.random.default_rng(20261203)
    books = 400
    slope_rejects = band_flags = 0
    for _ in range(books):
        X, y, o = _book(rng, 4_000, 1.0, 1.0)
        # A Poisson GLM's slope stays valid on overdispersed counts through the sandwich.
        slope_rejects += _rejects(_checked("poisson", X, y, o, 2_000))
        # The bands read the fitted law, so they need the model whose law is right.
        band_flags += _checked(NegativeBinomial(theta=1.0), X, y, o, 2_000).n_outside > 0
    assert 0.02 <= slope_rejects / books <= 0.08, slope_rejects
    assert 0.02 <= band_flags / books <= 0.09, band_flags


def test_a_slope_of_seven_tenths_is_found_and_covered():
    rng = np.random.default_rng(20261204)
    books = 200
    rejects = covered = 0
    for _ in range(books):
        X, y, o = _book(rng, 20_000, 0.7, None)
        check = _checked("poisson", X, y, o, 10_000)
        rejects += _rejects(check)
        covered += abs(check.slope - 0.7) <= _Z * check.slope_se
    assert rejects / books >= 0.95, rejects
    assert 0.90 <= covered / books <= 0.98, covered
