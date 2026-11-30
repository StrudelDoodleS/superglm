"""The exact REML search's start when its cold seeds lie on the criterion's plateau (#759)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import SuperGLM
from superglm.features.spline import Spline
from superglm.model.reml_execute import NEWTON_REML_TOL_DEFAULT

_INPUTS = 9  # with k=10 and select=True: 81 coefficients and an intercept


def _rows(seed: int, n: int) -> tuple[pd.DataFrame, np.ndarray]:
    """The first ``n`` rows of the issue's draws, which also held 5000 test rows."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n + 5000, _INPUTS))
    y = np.sin(2 * np.pi * x[:, 0]) + 0.5 * x[:, 1] + rng.normal(size=n + 5000)
    return pd.DataFrame(x[:n], columns=[f"x{j}" for j in range(_INPUTS)]), y[:n]


def _model(family: str = "gaussian") -> SuperGLM:
    features = {
        f"x{j}": Spline(kind="ps", k=10, knot_strategy="quantile_tempered", select=True)
        for j in range(_INPUTS)
    }
    return SuperGLM(family=family, features=features, discrete=False)


@pytest.mark.parametrize("seed", [1002, 1008])
def test_more_coefficients_than_rows_reaches_the_criterion_minimum(seed):
    """82 coefficients on 50 Gaussian rows: the default search converges to the
    REML minimum the search reaches from every lambda at 1, not to a fit through
    the rows. Unfixed, seed 1002 stops certified on the plateau at 98.4 (the
    minimum is 72.3, 48.9 degrees of freedom of 50) and seed 1008 reaches 74.8
    but stops at max_reml_iter. Both searches stop on the same rule, so their
    minima agree to sqrt(reml_tol) relative; the plateau sits 26 units above.
    """
    X, y = _rows(seed, 50)
    reference = _model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        names = list(_model().fit_reml(X, y, max_reml_iter=1).reml_diagnostics()["lambdas"])
        reference.fit_reml(X, y, lambda2_init=dict.fromkeys(names, 1.0))
    assert reference.reml_diagnostics()["converged"]

    model = _model()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y)
    diagnostics = model.reml_diagnostics()
    assert diagnostics["converged"], diagnostics["termination_reason"]
    assert not caught, [str(w.message) for w in caught]
    minimum = reference.reml_diagnostics()["objective"]
    assert diagnostics["objective"] <= minimum + np.sqrt(NEWTON_REML_TOL_DEFAULT) * (
        1 + abs(minimum)
    )
    assert model.training_telemetry()["edf"]["total"] < len(y) / 2


@pytest.mark.parametrize(
    ("family", "n", "zero_weight_rows", "starts"),
    [
        ("gaussian", 50, 0, True),  # 82 coefficients >= 50 rows, scale profiled
        ("gaussian", 100, 60, True),  # 40 rows carry weight
        ("gaussian", 100, 0, False),  # fewer coefficients than rows
        ("poisson", 50, 0, False),  # known scale: no plateau
    ],
)
def test_the_plateau_start_runs_only_where_the_cold_seeds_reproduce_every_row(
    family, n, zero_weight_rows, starts, monkeypatch
):
    """The start replaces the cold seeds only with the scale profiled out and at
    least as many coefficients as positive-weight rows; elsewhere it returns
    nothing and the search runs as before. Where it runs it names every
    estimated component, and it is in the information's units: weights times
    2**8 give starts 2**8 times larger, to rounding (n u relative). Mutations:
    counting every row misses the zero-weight case, and dropping the scale
    clause starts the Poisson fit.
    """
    import superglm.reml.direct as direct

    X, y = _rows(1008, n)
    if family == "poisson":
        y = np.random.default_rng(1).poisson(np.exp(0.3 * y)).astype(float)
    returned: list[dict[str, float]] = []
    real = direct.plateau_start_lambdas

    def spy(*args, **kwargs):
        returned.append(real(*args, **kwargs))
        return returned[-1]

    monkeypatch.setattr(direct, "plateau_start_lambdas", spy)
    weight = np.ones(n)
    weight[:zero_weight_rows] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for scale in (1.0, 2.0**8):
            model = _model(family)
            model.fit_reml(X, y, sample_weight=scale * weight, max_reml_iter=1)
    assert bool(returned[0]) is starts
    if starts:
        assert set(returned[0]) == set(model.reml_diagnostics()["lambdas"])
        for name, value in returned[0].items():
            assert returned[1][name] == pytest.approx(2.0**8 * value, rel=n * np.finfo(float).eps)
