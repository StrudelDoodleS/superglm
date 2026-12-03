"""``plot_diagnostics``' figure against arrays stored from master.

A control that collects and passes on master too: it reads the public API alone.
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from superglm import Numeric, Spline, SuperGLM
from superglm.distributions import Binomial, Gamma

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "plot_diagnostics_master_arrays.npz"


def _master_cases():
    """The fits whose figures were stored from master, in the order and draws they were made."""
    rng = np.random.default_rng(20261202)
    n = 600
    x = rng.uniform(0, 5, n)
    y = rng.poisson(np.exp(0.5 + 0.3 * x)).astype(float)
    m = SuperGLM(family="poisson", features={"x": Spline(n_knots=5)}, selection_penalty=0.0)
    X = pd.DataFrame({"x": x})
    m.fit(X, y)
    yield "poisson", m, X, y, None, {"n_sim": 20, "seed": 3}

    n = 500
    x = rng.uniform(0, 5, n)
    w = rng.uniform(0.5, 3.0, n)
    mu = np.exp(1.0 + 0.2 * x)
    shape = 4.0 * w
    y = rng.gamma(shape, mu / shape)
    m = SuperGLM(family=Gamma(), features={"x": Spline(n_knots=5)}, selection_penalty=0.0)
    X = pd.DataFrame({"x": x})
    m.fit(X, y, sample_weight=w)
    yield "gamma_prior", m, X, y, w, {"n_sim": 20, "seed": 4}

    n = 400
    x = rng.uniform(0, 3, n)
    w = rng.integers(1, 5, n).astype(float)
    y = rng.poisson(np.exp(0.2 + 0.4 * x)).astype(float)
    m = SuperGLM(family="poisson", features={"x": Numeric()}, weight_semantics="frequency")
    X = pd.DataFrame({"x": x})
    m.fit(X, y, sample_weight=w)
    yield "poisson_frequency", m, X, y, w, {"n_sim": 20, "seed": 5}

    n = 500
    x = rng.uniform(-2, 2, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.5 + 0.8 * x)))).astype(float)
    m = SuperGLM(family=Binomial(), features={"x": Numeric()})
    X = pd.DataFrame({"x": x})
    m.fit(X, y)
    yield "binomial", m, X, y, None, {"n_sim": 20, "seed": 6}

    n = 110_000
    x = rng.uniform(0, 3, n)
    y = rng.poisson(np.exp(-1.0 + 0.4 * x)).astype(float)
    m = SuperGLM(family="poisson", features={"x": Numeric()})
    X = pd.DataFrame({"x": x})
    m.fit(X, y)
    yield "poisson_large", m, X, y, None, {"n_sim": 4, "seed": 7}


def _figure_arrays(fig):
    a1, a2, a3, _ = fig.axes
    return {
        "qq_observed": np.asarray(a1.lines[0].get_xydata()),
        "qq_median": np.asarray(a1.lines[1].get_xydata()),
        "qq_fill": np.asarray(a1.collections[0].get_paths()[0].vertices),
        "calibration_points": np.asarray(a2.collections[0].get_offsets()),
        "calibration_diagonal": np.asarray(a2.lines[0].get_xydata()),
        "trend": np.asarray(a3.lines[-1].get_xydata()),
    }


def master_figure_arrays():
    """Each stored case's model, rows, call and its figure's arrays and titles, drawn now."""
    figures = {}
    for name, model, X, y, w, kwargs in _master_cases():
        fig = model.plot_diagnostics(X, y, sample_weight=w, **kwargs)
        figures[name] = (
            model,
            X,
            y,
            w,
            kwargs,
            _figure_arrays(fig),
            [a.get_title() for a in fig.axes],
        )
        plt.close(fig)
    return figures


@pytest.fixture(scope="module")
def master_figures():
    return master_figure_arrays()


@pytest.mark.pins_behaviour
def test_plot_diagnostics_figure_matches_master_arrays(master_figures):
    """Pins ``plot_diagnostics``' figure to arrays stored from master at 87f939f0c: the Q-Q
    panel's observed and median lines and envelope fill, the calibration panel's points and
    diagonal, the trend line and every title, for unweighted, prior- and frequency-weighted,
    binomial and subsampled (110,000-row) fits.

    The fits converge to a tolerance, which other BLAS builds reach by other roundings, so the
    arrays agree to ``1e-8`` relative rather than to the bit; a figure drawn from other rows,
    draws or streams moves its points by the envelope's sampling spread, about ``1e-2``.
    """
    stored = np.load(FIXTURE)
    for name, (_, _, _, _, _, arrays, titles) in master_figures.items():
        for key, value in arrays.items():
            np.testing.assert_allclose(
                value, stored[f"{name}__{key}"], rtol=1e-8, atol=1e-12, err_msg=f"{name} {key}"
            )
        assert titles == list(stored[f"{name}__titles"]), name
