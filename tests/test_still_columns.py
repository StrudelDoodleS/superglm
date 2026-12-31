"""NEON: A curve on a column that stands still: one value, or one value but for its own rounding.

NEON: It says nothing, so a fit with it must be the fit without it. The curve is centred, so its
columns are zero but for rounding (1e-17 of the basis); the smoothing search took that rounding
for data, stopped early, and could leave the other curves, and with SuperLSS every parameter, far
from their answer. Which fits went wrong depended on the processor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.model.estimability_ops import NonEstimablePredictionWarning

ROWS = 260
KNOTS = {"knots": [0.2, 0.4, 0.6, 0.8], "boundary": (0, 1)}
# NEON: One value, and one value with the rounding a rolling mean of it can carry.
NOISE = (0.0, 1e-15)


def curve(column, **options):
    return sg.s(column, **{**KNOTS, **options})


def pair(first, second):
    return [first, second, sg.interaction(first, second)]


# NEON: The terms with the still column "k", and those the fit must agree with.
KINDS = {
    "curve": lambda: ([curve("k")], []),
    "rising curve": lambda: ([curve("k", kind="ps", constraint=sg.Constraint.fit.increasing)], []),
    "curve by factor": lambda: (pair(curve("k"), sg.cat("g")), [sg.cat("g")]),
    "curve by number": lambda: (pair(curve("k"), sg.term("z", sg.Numeric())), ["z"]),
    "surface": lambda: ([curve("k"), sg.ti("a", "k")], []),
}


def book(seed, still, noise):
    """NEON: Rows whose column ``k`` stands still at ``still``, with a response that follows ``a``."""
    rng = np.random.default_rng(seed)
    columns = {
        "a": rng.random(ROWS),
        "z": rng.normal(2, 1, ROWS),
        "g": rng.choice(list("pqr"), ROWS),
    }
    frame = pd.DataFrame(columns).assign(k=still + noise * rng.random(ROWS))
    return frame, np.sin(5 * frame.a) + rng.standard_normal(ROWS), rng


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_a_still_column_leaves_the_rest_of_the_fit_alone(kind, discrete):
    """NEON: Converged, with the predictions and errors of the fit without it; none off its value."""
    terms, without = KINDS[kind]()
    for seed, still in enumerate((0.3, 0.71, 0.137)):
        frame, y, _ = book(seed, still, 0.0)

        def fit(rows, terms):
            model = sg.SuperGLM(family="gaussian", terms=[curve("a"), *terms], discrete=discrete)
            return model.fit_reml(rows, y)

        mean, error = fit(frame, without).predict_link(frame, se_fit=True)
        for noise in NOISE:
            rows = book(seed, still, noise)[0]
            found = fit(rows, terms)
            assert found.reml_diagnostics()["converged"]
            its, own = found.predict_link(rows, se_fit=True)
            np.testing.assert_allclose(own, error, rtol=1e-6)
            assert np.max(np.abs(its - mean) / error) < 1e-6
            with pytest.warns(NonEstimablePredictionWarning, match="'k'"):
                assert np.isnan(found.predict_link(rows.assign(k=0.9), se_fit=True)[1]).all()


@pytest.mark.parametrize("where", ["location", "scale"])
def test_a_still_column_leaves_every_parameter_alone(where):
    """NEON: The mean and spread of ``SuperLSS`` are those of the fit without it."""
    for seed, still in enumerate((0.3, 0.71, 0.137)):
        frame, y, rng = book(seed, still, NOISE[seed % 2])
        y = np.sin(5 * frame.a) + np.exp(0.6 * frame.a - 0.5) * rng.standard_normal(ROWS)

        def fit(extra):
            terms = {name: [curve("a")] for name in ("location", "scale")}
            terms[where].extend(extra)
            return sg.SuperLSS(sg.GaussianLS(), **terms).fit_reml(frame, y)

        expected, found = fit([]), fit([curve("k")])
        assert found.result_.converged
        mean, spread = (np.asarray(m.predict_parameters(frame)).T for m in (expected, found))
        np.testing.assert_allclose(spread[1], mean[1], rtol=1e-3)
        np.testing.assert_allclose(spread[0], mean[0], atol=1e-3 * mean[1].min())


@pytest.mark.pins_behaviour
def test_a_column_that_hardly_moves_keeps_its_slope():
    """NEON: Pins the other side: over 1e-7 of its range a curve still finds the line in the rows."""
    frame, y, rng = book(0, 0.3, 0.0)
    place = rng.random(ROWS)
    rows, y = frame.assign(k=0.3 + 1e-7 * place, p=place), y + place
    found, line = (
        sg.SuperGLM(family="gaussian", terms=[curve("a"), term]).fit_reml(rows, y).predict(rows)
        for term in (curve("k"), "p")
    )
    np.testing.assert_allclose(found, line, atol=1e-4)
