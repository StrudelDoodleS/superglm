"""``SuperLSS`` smoothing searches on skewed columns where a spread curve can follow one row."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional.smoothing import loop


def _skewed(family, seed):
    """Return a skewed covariate and responses with rising mean and constant spread.

    For ``MultinomialLSS``, returns three balanced classes independent of the covariate.
    """
    rng, rows = np.random.default_rng(seed), (300, 600, 1500)[seed % 3]
    x = np.exp(rng.normal(0.0, 0.8, rows))
    mean = np.exp(0.3 + 0.4 * np.log(x + 0.05))
    if isinstance(family, sg.Hurdle):
        y = np.where(rng.random(rows) < 0.25, 0.0, rng.gamma(4.0, mean / 4.0))
    elif isinstance(family, sg.TweedieLSS):
        claims = rng.poisson(np.sqrt(mean) / 0.75)
        y = np.where(claims > 0, rng.gamma(np.maximum(claims, 1), 0.75 * np.sqrt(mean)), 0.0)
    elif isinstance(family, sg.MultinomialLSS):
        y = np.eye(3)[rng.integers(3, size=rows)]
    else:
        y = mean * np.exp(rng.logistic(0.0, 0.25, rows))
    return pd.DataFrame({"x": x}), y


@pytest.mark.parametrize(
    "family, spread, truth, seed",
    [
        (sg.Hurdle(sg.GammaLS()), "scale", 0.5, 11),
        (sg.Hurdle(sg.GammaLS()), "scale", 0.5, 13),
        (sg.TweedieLSS(), "dispersion", 1.5, 11),
        (sg.TweedieLSS(), "dispersion", 1.5, 13),
        (sg.LogLogisticLSS(), "shape", 4.0, 13),
        (sg.LogLogisticLSS(), "shape", 4.0, 28),
    ],
    ids=lambda value: type(value).__name__ if hasattr(value, "parameters") else None,
)
def test_a_lone_row_at_the_end_of_a_column_does_not_take_the_spread(family, spread, truth, seed):
    """Pin that spread curves on skewed columns converge near the constant true spread.

    Without the smoother retry and curvature stop, these fits fail to converge with spreads off
    by up to 1e70 or raise ``CurvaturePolicyError``.
    """
    frame, y = _skewed(family, seed)
    terms = {family.parameters[0].name: [sg.s("x", k=7)], spread: [sg.s("x", k=7)]}
    model = sg.SuperLSS(family, **terms).fit_reml(frame, y)
    assert model.result_.converged
    found = model.predict_parameters(frame)[spread]
    np.testing.assert_allclose(np.log10(found / truth), 0.0, atol=1.0)


def _unsettled(monkeypatch, objectives, family=sg.Hurdle(sg.GammaLS()), **start):
    """Run ``fit_reml()`` with forced unsettled searches returning the given ``objectives``."""
    real, ends = loop._SmoothingSearch.run, []

    def run(search):
        end = replace(
            real(search),
            converged=False,
            convergence_reason="coefficient_not_converged",
            objective=objectives[len(ends)],
        )
        ends.append(end)
        return end

    monkeypatch.setattr(loop._SmoothingSearch, "run", run)
    frame, y = _skewed(family, 1)
    terms = {each.name: [sg.s("x", k=7)] for each in family.parameters}
    with pytest.warns(sg.ConvergenceWarning, match="did not converge"):
        model = sg.SuperLSS(family, **terms).fit_reml(frame, y, **start)
    return model._model.smoothing, ends


@pytest.mark.parametrize(
    "family, objectives, kept",
    [(sg.Hurdle(sg.GammaLS()), (9.0, 7.0), 1), (sg.LogLogisticLSS(), (7.0, 9.0), 0)],
)
def test_of_two_searches_that_do_not_settle_the_lower_criterion_is_kept(
    monkeypatch, family, objectives, kept
):
    """Pin that an unsettled retry rescales only spread curves and keeps the lower-scoring search.

    Without this rule, a better retry is dropped, work counts miss it, or mean curves flatten.
    """
    smoothing, ends = _unsettled(monkeypatch, objectives, family)
    assert len(ends) == 2 and smoothing.objective == objectives[kept]
    assert smoothing.set_aside == loop.SearchWork.of(ends[1 - kept])
    first, second = (end.initial_lambdas for end in ends)
    spread = f"{family.parameters[1].name}:x#wiggle"
    assert second == {**first, spread: 1000.0 * first[spread]}


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "how",
    [
        {"initial_lambda": 1.0},
        {"lambdas": {"scale:x#wiggle": 1.0}},
        {"max_lambda": 0.1},
        {"family": sg.MultinomialLSS(("a", "b", "scale"))},
    ],
)
def test_a_start_the_user_gives_is_searched_once(monkeypatch, how):
    """Pin a single search when a start is supplied, capped by ``max_lambda``, or user-labelled.

    A class named ``"scale"`` in ``MultinomialLSS`` is not a spread; without these guards, an
    unwanted second search overrides caller starts or wastes work.
    """
    smoothing, ends = _unsettled(monkeypatch, (9.0, 7.0), **how)
    assert len(ends) == 1 and smoothing.set_aside is None


@pytest.mark.pins_behaviour
def test_the_stop_for_a_runaway_spread_reads_no_units():
    """Pin that large or shifted covariates and tiny responses do not trigger the runaway stop.

    Their unscaled curvature is 1e18 times larger; without scaling by column spread and
    predictor size, well-behaved fits would abort unconverged.
    """
    rng = np.random.default_rng(3)
    x = rng.uniform(size=400)
    y = 1.0 + x + (0.2 + 0.2 * x) * rng.normal(size=400)
    fits = []
    units = [(1.0, 0.0, 1.0), (1e9, 0.0, 1.0), (1.0, 1e5, 1.0), (1.0, 0.0, 1e-9)]
    for scale, start, size in units:
        frame = pd.DataFrame({"x": start + scale * x})
        model = sg.SuperLSS(sg.GaussianLS(scale_floor=0.0), location=["x"], scale=["x"]).fit(
            frame, size * y
        )
        assert model.result_.converged
        fits.append(model.predict_parameters(frame) / size)
    for fit in fits[1:]:
        np.testing.assert_allclose(fit, fits[0], rtol=1e-5)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("link", ["inverse", sg.PowerLink(-2)])
def test_pounds_and_pence_give_one_fit_under_every_link(link):
    """Pin that rescaled responses fit identically on inverse and negative-power mean links.

    Those links carry response units in curvature; without exempting them from ``_drowned``,
    large-unit responses trigger the runaway stop and fail to converge.
    """
    x = np.arange(400) % 2
    y = np.random.default_rng(42).gamma(40.0, 1e5 * (1.0 + 0.4 * x) / 40.0)
    family, frame = sg.GammaLS(), pd.DataFrame({"x": x.astype(float)})
    means = []
    for unit in (1.0, 100.0):
        model = sg.SuperLSS(family, family.mean("x", link=link))
        model.fit(frame, unit * y, sample_weight=np.full(400, 10.0))
        assert model.result_.converged
        means.append(model.predict(frame) / unit)
    np.testing.assert_allclose(*means, rtol=1e-6)
