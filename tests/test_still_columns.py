"""Tests for curves on columns that stand still.

A column stands still when it holds one value over the positive-weight rows, or one value up to
its own rounding. Such a curve carries no information, so a fit with it must match the fit
without it. Because a curve is centred, its columns on one value are zero up to rounding (about
1e-17 of the basis). Previously the smoothing search treated that rounding as data, stopped
early, and could leave other curves, and every ``SuperLSS`` parameter, far from the right
answer, depending on the processor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.model.estimability_ops import NonEstimablePredictionWarning

ROWS = 260
KNOTS = {"knots": [0.2, 0.4, 0.6, 0.8], "boundary": (0, 1)}
# Each entry gives the constant value of ``k``, the rounding jitter it carries (as a rolling mean
# of one value may), and whether zero-weight rows hold other values.
STILL = [(0.3, 0.0, False), (0.71, 1e-15, False), (0.137, 0.0, True)]


def curve(column, **options):
    return sg.s(column, **{**KNOTS, **options})


def surface():
    return [curve("b", kind="ps"), curve("d", kind="ps"), sg.ti("b", "d")]


def pair(first, second):
    return [first, second, sg.interaction(first, second)]


# Each case returns (terms using the still column "k", matching terms without "k").
KINDS = {
    "curve": lambda: ([curve("k")], []),
    "rising curve": lambda: ([curve("k", kind="ps", constraint=sg.Constraint.fit.increasing)], []),
    "curve by factor": lambda: (pair(curve("k"), sg.cat("g")), [sg.cat("g")]),
    "curve by number": lambda: (pair(curve("k"), sg.term("z", sg.Numeric())), ["z"]),
    "surface": lambda: (
        [curve("b", kind="ps"), curve("k", kind="ps"), sg.ti("b", "k")],
        [curve("b", kind="ps")],
    ),
    "beside another surface": lambda: (
        [*surface(), curve("c", kind="ps"), curve("k", kind="ps"), sg.ti("c", "k")],
        [*surface(), curve("c", kind="ps")],
    ),
}


def book(seed):
    """Return synthetic rows, a response from ``a``, and sample weights for ``STILL[seed]``."""
    rng, (at, rounding, elsewhere) = np.random.default_rng(seed), STILL[seed]
    few = np.linspace(0.05, 0.95, 10)  # Small b:d grid exercises the binned channel cross-Gram.
    columns = {
        "a": rng.random(ROWS),
        "b": rng.choice(few, ROWS),
        "c": rng.random(ROWS),
        "d": rng.choice(few, ROWS),
        "z": rng.normal(2, 1, ROWS),
        "g": rng.choice(list("pqr"), ROWS),
    }
    frame = pd.DataFrame(columns).assign(k=at + rounding * rng.random(ROWS))
    y = np.sin(5 * frame.a) + rng.standard_normal(ROWS)
    # Large weights (monetary scale) ensure rounding at k's value is not read as a move.
    weights = np.full(ROWS, 1e10 if rounding else 1.0)
    if elsewhere:
        frame.loc[::9, "k"], weights[::9] = rng.random(len(frame[::9])), 0.0
    return frame, y, weights


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_a_still_column_leaves_the_rest_of_the_fit_alone(kind, discrete):
    """A still column (one value on positive-weight rows) leaves the rest of the fit unchanged.

    Checks convergence, exact-zero design columns on the still curve and tensor terms, predictions
    and standard errors matching the fit without ``k``, and withheld errors away from its value.
    """
    for seed in range(len(STILL)):
        frame, y, weights = book(seed)
        without, found = (
            sg.SuperGLM(family="gaussian", terms=[curve("a"), *terms], discrete=discrete).fit_reml(
                frame, y, sample_weight=weights
            )
            for terms in reversed(KINDS[kind]())
        )
        assert found.reml_diagnostics()["converged"]
        for group, matrix in zip(found._groups, found._dm.group_matrices, strict=True):
            if group.feature_name in (
                "k",
                "k:z",
                "b:k",
                "c:k",
            ):  # Exact zeros leave no rounding to fit.
                assert not np.any(matrix.gram(weights)) and not np.any(matrix.rmatvec(y))
        (penalty,) = (each for each in found._reml_penalties if each.group_name == "k")
        assert np.sum(~np.any(penalty.omega_ssp, axis=1)) == 1  # Its linear part is unpenalised.
        rows = frame[weights > 0]
        (mean, error), (its, own) = (m.predict_link(rows, se_fit=True) for m in (without, found))
        np.testing.assert_allclose(own, error, rtol=1e-6)
        assert np.max(np.abs(its - mean) / error) < 1e-6
        with pytest.warns(NonEstimablePredictionWarning, match="'k'"):
            assert np.isnan(found.predict_link(rows.assign(k=0.9), se_fit=True)[1]).all()


@pytest.mark.parametrize("own_knots", [False, True])
@pytest.mark.parametrize("where", ["location", "scale"])
def test_a_still_column_leaves_every_parameter_alone(where, own_knots):
    """``SuperLSS`` with a still column (one value over the rows) matches the fit without it.

    Checks convergence and agreement of both fitted ``GaussianLS`` parameters (location and scale).
    """
    # With own knots, seed 1's 1e-15 jitter would become the knot range, so only seed 0 tests it.
    for seed in range(1 if own_knots else 2):
        frame, y, _ = book(seed)
        fits, still = [], sg.s("k", kind="ps") if own_knots else curve("k")
        for extra in ([], [still]):
            terms = {name: [curve("a")] for name in ("location", "scale")}
            terms[where].extend(extra)
            fits.append(sg.SuperLSS(sg.GaussianLS(), **terms).fit_reml(frame, y))
        assert fits[1].result_.converged
        without, found = (np.asarray(m.predict_parameters(frame)).T for m in fits)
        np.testing.assert_allclose(found[1], without[1], rtol=1e-3)
        np.testing.assert_allclose(found[0], without[0], atol=1e-3 * without[1].min())


@pytest.mark.pins_behaviour
def test_a_column_that_hardly_moves_keeps_its_slope():
    """Pins that a column varying on a 1e-7 span of the curve's range keeps its slope.

    A still column holds one value over the rows. Here ``k`` moves on the scale of 1e-7 of its
    boundary range, staying above the ``STILL`` cut-off so the curve recovers the linear effect.
    """
    frame, y, _ = book(0)
    place = frame.z - frame.z.min()
    rows, y = frame.assign(k=0.3 + 1e-7 * place, p=place), y + place
    found, line = (
        sg.SuperGLM(family="gaussian", terms=[curve("a"), term]).fit_reml(rows, y).predict(rows)
        for term in (curve("k"), "p")
    )
    np.testing.assert_allclose(found, line, atol=1e-4)


@pytest.mark.pins_behaviour
def test_a_moving_column_with_its_average_at_both_ends_keeps_its_slope():
    """Pins that a moving column with its first and last rows at its average is not still.

    A still column holds one value over the rows. On a piecewise-linear basis inside one knot
    interval, rows at the average project to zero, so ``stands_still`` cannot stop after its
    two-row check and must inspect the interior rows to keep the slope.
    """
    k = 0.5 + np.r_[0.0, np.linspace(-0.05, 0.05, ROWS - 2), 0.0]
    frame, y = pd.DataFrame({"k": k}), 3 * k
    model = sg.SuperGLM(family="gaussian", terms=[curve("k", kind="bs", degree=1, m=1)])
    np.testing.assert_allclose(model.fit_reml(frame, y).predict(frame), y, atol=1e-3)
