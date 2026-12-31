"""Regression tests for the lower-basin second search in ``SuperLSS.fit_reml()``."""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

import superglm as sg
from superglm.distributional.family import ObservationContract
from superglm.distributional.layout import unpenalised
from superglm.distributional.results.smoothing import SearchWork
from superglm.distributional.smoothing import initialization, loop
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
from superglm.types import LambdaPolicy


def _book(seed: int = 34, waves: int = 3):
    """Return 400 rows with a bend in the mean over ``z`` and waves in log scale over ``x``."""
    r = np.random.default_rng(seed)
    x, z = r.uniform(size=(2, 400))
    wave = 0.45 * np.sin(2 * waves * np.pi * x)
    y = np.sin(2 * np.pi * z) + np.exp(wave) * r.normal(size=400)
    return pd.DataFrame({"x": x, "z": z}), wave, y


def _model(discrete=False, **curves):
    law = sg.GaussianLS()
    terms = law.location(sg.s("z", k=8, **curves)), law.scale(sg.s("x", k=12, **curves))
    return sg.SuperLSS(law, *terms, discrete=discrete)


def _never_checked(monkeypatch, model, *rows):
    """Fit ``model`` with the lower-basin check disabled via its coefficient limit."""
    with monkeypatch.context() as never:
        never.setattr(initialization, "_SECOND_SEARCH_MAX_COEFFICIENTS", 0)
        return model.fit_reml(*rows)


def _values(model):
    """Return all published fit arrays and terminal smoothing fields except ``set_aside``."""
    fitted = model._require_fitted()
    ended, arrays = fitted.smoothing, [fitted.coefficients, fitted.covariance]
    arrays += [ended.terminal_fit.theta, ended.terminal_fit.terminal_penalized_curvature]
    return arrays, repr(
        (dict(ended.lambdas), ended.objective, ended.convergence_reason, ended.history)
    )


def _assert_same(model, other):
    (ours, rest), (theirs, others) = _values(model), _values(other)
    for one, another in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(one, another)
    assert rest == others


@pytest.mark.parametrize(
    ("kwargs", "book"),
    [({}, ()), ({"discrete": True}, ()), ({"kind": "ps", "m": (2, 3)}, (976, 4))],
    ids=["exact", "binned", "two penalty orders"],
)
def test_a_wave_in_the_spread_that_the_first_search_loses_is_found(kwargs, book):
    """Match a fit started at ``1.0`` instead of stopping straight 20 to 28 REML units higher.

    For two penalty orders one order is redundant; starting the basin grid above the search box
    floor prevents the second search from pinning on the floor and failing to converge.
    """
    X, wave, y = _book(*book)
    model = _model(**kwargs).fit_reml(X, y)
    other = _model(**kwargs).fit_reml(X, y, initial_lambda=1.0)
    ended, best = model._require_fitted().smoothing, other._require_fitted().smoothing
    assert model.result_.converged and ended.objective <= best.objective + 0.01
    spread = model.predict_link(X)["scale"]
    np.testing.assert_allclose(spread, other.predict_link(X)["scale"], atol=5e-3)
    assert np.std(spread) > 0.8 * np.std(wave)


def test_the_pull_on_a_curve_held_straight_is_the_datas(monkeypatch):
    """Verify the working-model pull on an exact-face scale curve equals the log-density score."""
    X, _, y = _book()
    asked = []
    monkeypatch.setattr(initialization, "agreed_basin", lambda *args: asked.append(args))
    fitted = _model().fit_reml(X, y)._require_fitted()
    ((curvature, target, *_),), fit, layout = asked, fitted.smoothing.terminal_fit, fitted.layout
    assert fit.coefficient_face.component_names == ("scale:x#wiggle",)
    (location, scale), predictor = fit.theta.T, layout.predictors[1]
    design = predictor.design.group_matrices[0].toarray()
    slope = predictor.link.deriv_inverse(fit.eta[:, 1]) / scale
    own = layout.term_slices["scale:x"]
    curved = ~unpenalised(layout)[own]
    pull = (target - curvature @ fit.coefficients)[own][curved]
    expected = (design.T @ (slope * (((y - location) / scale) ** 2 - 1.0)))[curved]
    np.testing.assert_allclose(pull, expected, atol=1e-6 * np.abs(expected).max())


def test_a_curve_drawn_through_noise_the_law_does_not_expect_is_not_taken(monkeypatch):
    """Keep a flat scale on Student-t(4) rows even when unscaled REML prefers a wavy spread.

    Without ``shown_noise``, the second search takes a wavy scale 4.8 REML units lower; with it,
    the fit skips the second search and stays bit-identical to one search.
    """
    r = np.random.default_rng(25)
    x, z = r.uniform(size=(2, 600))
    X, y = pd.DataFrame({"x": x, "z": z}), np.sin(2 * np.pi * z) + r.standard_t(4, size=600)
    model = _model().fit_reml(X, y)
    assert model._require_fitted().smoothing.set_aside is None
    _assert_same(model, _never_checked(monkeypatch, _model(), X, y))
    monkeypatch.setattr(initialization, "shown_noise", lambda *_: np.ones(2))
    wavy = _model().fit_reml(X, y)
    ended, first = wavy._require_fitted().smoothing, model._require_fitted().smoothing
    assert ended.converged and ended.objective < first.objective - 4.0
    flat, bent = (np.std(fit.predict_link(X)["scale"]) for fit in (model, wavy))
    assert flat < 0.03 and bent > 0.14


def test_a_penalty_on_the_straight_part_does_not_let_a_false_wave_through():
    """With ``select=True`` both questions stiffen the scale's line; only REML alone bends its curve.

    The mean moves by itself and the fit ends at 11 effective degrees of freedom, not 19.
    """
    r = np.random.default_rng(7251)
    x, z = r.uniform(size=(2, 600))
    noise = r.standard_t(4, 600) * np.exp(0.15 * np.sin(6 * np.pi * x))
    X, y = pd.DataFrame({"x": x, "z": z}), 0.39 * np.sin(6 * np.pi * z) + noise
    scale = sg.s("x", k=12, select=True)
    model = sg.SuperLSS(sg.GaussianLS(), location=[sg.s("z", k=12)], scale=[scale]).fit_reml(X, y)
    assert model._require_fitted().smoothing.set_aside
    assert model.result_.total_effective_df < 13.0


@pytest.mark.pins_behaviour
def test_adding_a_constant_to_the_response_does_not_change_the_answer():
    """Pin that an intercept is no signal: a flat spread under Student-t rows stays flat at any level.

    A check that scales the mean's intercept with its curves bends the spread at 100 and not at 0.
    """
    r = np.random.default_rng(7204)
    x, z = r.uniform(size=(2, 600))
    X, y = pd.DataFrame({"x": x, "z": z}), np.sin(2 * np.pi * z) + r.standard_t(4, 600)
    curves = [_model().fit_reml(X, y + level).predict_link(X)["scale"] for level in (0.0, 100.0)]
    np.testing.assert_allclose(*curves, atol=1e-5)
    assert np.std(curves[0]) < 0.05


def test_a_search_that_starts_wavy_leaves_a_wave_that_only_noise_holds_up():
    """Smooth a noise-driven ZIP ``extra_zero`` curve when the noise-scaled criterion slopes down.

    ``ZIP`` starts flexible on overdispersed counts. Under ``shown_noise`` the wavy first stop is
    not a minimum, so comparing against the first search's strengths moves it to a smooth curve
    (under 10 total EDF rather than remaining trapped near 17).
    """
    r = np.random.default_rng(7110)
    x, z = r.uniform(size=(2, 500))
    X, none = pd.DataFrame({"x": x, "z": z}), r.uniform(size=500) < 0.25
    y = np.where(none, 0.0, r.negative_binomial(0.8, 0.2, size=500))
    law = sg.ZIP()
    model = sg.SuperLSS(law, mean=[sg.s("z", k=8)], extra_zero=[sg.s("x", k=12)]).fit_reml(X, y)
    ended = model._require_fitted().smoothing
    assert (
        model.result_.converged and ended.set_aside and ended.lambdas["extra_zero:x#wiggle"] > 1e4
    )
    assert model.result_.total_effective_df < 10.0


def test_a_search_that_stops_on_a_slope_goes_on_down_it():
    """Continue into a wavy spread when the first search stops on a slope with no nearby minimum.

    The first search stops 36 REML units above the true wavy spread; comparing against the answer
    in hand triggers a second search that recovers it.
    """
    x = (np.arange(2_000) + 0.5) / 2_000
    spread = 0.4 * np.sin(3 * x) + 0.294 * np.sin(14 * np.pi * x)
    y = np.exp(spread) * t.ppf((0.5 + np.arange(2_000) * 0.7548776662466927) % 1, 10)
    X, law = pd.DataFrame({"x": x}), sg.GaussianLS()
    model = sg.SuperLSS(law, law.location(), law.scale(sg.s("x", k=28)), discrete=True)
    model.fit_reml(X, y)
    assert model.result_.converged and model._require_fitted().smoothing.set_aside
    assert np.corrcoef(model.predict_link(X)["scale"], spread)[0, 1] > 0.95


def test_a_false_wave_in_the_spread_does_not_ride_in_on_a_real_one_in_the_mean(monkeypatch):
    """Recover a missed mean wave while keeping a flat scale flat on Student-t(4) rows.

    Only the location curve moves the same way under ``shown_noise``, so the scale keeps its
    first-search smoothing; starting from unscaled REML's own basin bends both curves.
    """
    r = np.random.default_rng(1461)
    x, z = r.uniform(size=(2, 600))
    wave = 0.35 * np.sin(6 * np.pi * z)
    X, y = pd.DataFrame({"x": x, "z": z}), wave + r.standard_t(4, size=600)

    def curves():
        law = sg.GaussianLS()
        terms = law.location(sg.s("z", k=12)), law.scale(sg.s("x", k=12))
        model = sg.SuperLSS(law, *terms).fit_reml(X, y)
        assert model.result_.converged and model._require_fitted().smoothing.set_aside
        link = model.predict_link(X)
        return np.corrcoef(link["location"], wave)[0, 1], np.std(link["scale"])

    found, spread = curves()
    assert found > 0.7 and spread < 0.01
    monkeypatch.setattr(initialization, "shown_noise", lambda *_: np.ones(2))
    assert curves()[1] > 0.15


def test_the_noise_of_a_predictor_is_its_squared_scores_against_the_laws_information():
    """Match ``shown_noise`` on ``GaussianLS`` against closed forms and repeated frequency rows."""
    r = np.random.default_rng(6)
    X = pd.DataFrame({"x": r.uniform(size=80)})
    y, count = 3.0 * r.standard_t(3, size=80), r.integers(1, 5, size=80).astype(float)
    each = np.repeat(np.arange(80), count.astype(int))

    def noise(rows, **weights):
        law = sg.GaussianLS()
        model = sg.SuperLSS(law, law.location(), law.scale(), weight_semantics="frequency")
        model.fit(X.iloc[rows], y[rows], **weights)
        state = model._require_fitted().fit_state
        kept, links = state.retained_rows, tuple(p.link for p in state.compiled_predictors)
        plan = law.bind_likelihood(y[rows], kept.likelihood_weights, kept.observation)
        eta, theta = kept.fitted_eta, kept.fitted_parameters
        return theta, initialization.shown_noise(law, y[rows], plan, links, eta, theta)

    theta, shown = noise(np.arange(80))
    residual = (y - theta[:, 0]) / theta[:, 1]
    spread = np.mean((residual**2 - 1.0) ** 2) / 2.0
    assert spread > 1.5
    np.testing.assert_allclose(shown, [max(np.mean(residual**2), 1.0), spread], rtol=1e-6)
    (_, counted), (_, repeated) = noise(np.arange(80), sample_weight=count), noise(each)
    np.testing.assert_allclose(counted, repeated, rtol=1e-6)


@pytest.mark.parametrize("law", [sg.GaussianLS(), sg.LogLogisticLSS()], ids=["expected", "none"])
def test_the_noise_is_read_against_the_information_each_row_has(law):
    """Match ``shown_noise`` on row-varying parameters against finite differences of log density.

    Uses Fisher expected information for ``GaussianLS`` and falls back to row observed curvature
    for ``LogLogisticLSS``, which provides no expected information.
    """
    r = np.random.default_rng(7003)
    log = 1.5 * r.logistic(size=600)
    gaussian = isinstance(law, sg.GaussianLS)
    y = log if gaussian else np.exp(log)
    eta = np.column_stack([0.3 * r.normal(size=600), 0.4 * r.normal(size=600)])
    links = tuple(parameter.default_link for parameter in law.parameters)
    weights = resolve_likelihood_weights(
        None, n_observations=600, contract=WeightContract(semantics="prior")
    )
    plan = law.bind_likelihood(y, weights, ObservationContract("complete", 1))

    def theta(at):
        return np.column_stack([link.inverse(at[:, k]) for k, link in enumerate(links)])

    def density(at):
        value = law.evaluate_natural(y, theta(at), plan, derivative_order=0)
        return value.optimizing_log_likelihood + value.parameter_independent_carrier

    expected = []
    for k, step in enumerate(1e-4 * np.eye(2)):
        up, here, down = (density(eta + sign * step) for sign in (1.0, 0.0, -1.0))
        slope, bend = (up - down) / 2e-4, (up - 2.0 * here + down) / 1e-8
        scale = theta(eta)[:, 1] if gaussian else None
        known = -bend
        if gaussian:
            known = (links[k].deriv_inverse(eta[:, k]) / scale) ** 2 * (1.0 + k)
        expected.append(max(np.sum(slope**2) / np.sum(known), 1.0))
    shown = initialization.shown_noise(law, y, plan, links, eta, theta(eta))
    assert min(expected) > 1.3
    np.testing.assert_allclose(shown, expected, rtol=1e-4)


def test_the_expected_information_is_asked_where_the_fits_own_curvature_falls(monkeypatch):
    """Fall back to expected information when observed curvature is indefinite on 40 groups."""
    r = np.random.default_rng(31)
    g = np.repeat(np.arange(40), 8)
    x, z = r.uniform(size=(2, 320))
    wave = 0.5 * np.sin(6 * np.pi * x)
    mean, spread = 0.5 * r.normal(size=40)[g], 0.3 * r.normal(size=40)[g]
    X = pd.DataFrame({"x": x, "z": z, "g": pd.Categorical([f"g{i:02d}" for i in g])})
    r.normal(size=320)
    y = 100 * np.exp(0.3 * (np.sin(2 * np.pi * z) + mean))
    cv = 0.5 * np.exp(wave + spread)
    y = y * r.gamma(1 / cv**2, cv**2)
    law, raised = sg.GammaLS(), []
    ask = initialization.agreed_basin

    def noted(*args):
        try:
            return ask(*args)
        except np.linalg.LinAlgError:
            raised.append(args)
            raise

    monkeypatch.setattr(initialization, "agreed_basin", noted)
    terms = law.mean(sg.s("z", k=8), sg.re("g")), law.scale(sg.s("x", k=12), sg.re("g"))
    model = sg.SuperLSS(law, *terms).fit_reml(X, y)
    assert len(raised) == 1 and model.result_.converged
    line = model.predict_link(X.assign(g="g00"))["scale"]
    assert np.corrcoef(line, wave)[0, 1] > 0.9 and np.std(line) > 0.5 * np.std(wave)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("case", ["skewed columns", "small groups"])
def test_a_fit_without_a_lower_basin_is_left_as_it_was(monkeypatch, case):
    """Pin that fits without a lower basin stay bit-identical to one search."""
    law = sg.GammaLS()
    if case == "skewed columns":
        r = np.random.default_rng(1)
        X = pd.DataFrame(np.exp(r.normal(size=(300, 2))), columns=["x", "z"])
        log = np.log(X["x"].to_numpy())
        mean, cv = 0.3 * np.tanh(log), 0.5 * np.exp(0.25 * np.sin(2 * log))
        terms = law.mean(sg.s("x"), sg.s("z")), law.scale(sg.s("x"), sg.s("z"))
    else:
        r = np.random.default_rng(17)
        x, g, cv = r.uniform(size=200), np.repeat(np.arange(40), 5), 0.5
        X = pd.DataFrame({"x": x, "g": pd.Categorical([f"g{i:02d}" for i in g])})
        mean = 0.4 * np.sin(2 * np.pi * x) + 0.5 * r.normal(size=40)[g]
        terms = law.mean(sg.s("x", k=8), sg.re("g")), law.scale(sg.s("x", k=8), sg.re("g"))
    y = 100 * np.exp(mean) * r.gamma(1 / cv**2, cv**2, size=len(X))
    model = sg.SuperLSS(law, *terms).fit_reml(X, y)
    assert model.result_.converged and model._require_fitted().smoothing.set_aside is None
    _assert_same(model, _never_checked(monkeypatch, sg.SuperLSS(law, *terms), X, y))


@pytest.mark.pins_behaviour
def test_a_flat_spread_with_a_curve_per_level_is_searched_once():
    """Pin that a flat factor-smooth scale runs one search because held coefficients stay fixed.

    Allowing the held scale intercept (whose stored score is zero) to move in the working model
    creates a spurious 46-unit gain across the unpenalised level constants.
    """
    r = np.random.default_rng(3)
    x, g = r.uniform(size=300), r.integers(0, 4, size=300)
    X = pd.DataFrame({"x": x, "g": pd.Categorical([f"g{i}" for i in g])})
    law, curves = sg.GaussianLS(), sg.interaction(sg.FactorSmooth("x", group="g", k=6))
    model = sg.SuperLSS(law, law.location(sg.s("x", k=8)), law.scale(curves))
    model.fit_reml(X, np.sin(2 * np.pi * x) + r.normal(size=300))
    assert model.result_.converged and model._require_fitted().smoothing.set_aside is None


def test_a_second_search_has_its_own_round_limit(monkeypatch):
    """Cap the second search at ``min(max_reml_iter, 50)`` and report ``max_reml_iter``."""
    X, _, y = _book()
    limits, run = [], loop._SmoothingSearch.run

    def noted(search):
        limits.append(search.outer_config.max_iterations)
        return run(search)

    monkeypatch.setattr(loop._SmoothingSearch, "run", noted)
    for most in (100, 30):
        ended = _model().fit_reml(X, y, max_reml_iter=most)._require_fitted().smoothing
        assert ended.converged and ended.set_aside and ended.config.max_iterations == most
    assert limits == [100, 50, 30, 30]


@pytest.mark.parametrize("event", ["lost", "unconverged", "raises", "raises late"])
def test_a_second_search_that_is_not_kept_leaves_the_first_answer(monkeypatch, event):
    """Leave the first fit bit-identical and silent when the second search loses or fails."""
    X, _, y = _book()
    alone = _never_checked(monkeypatch, _model(), X, y)
    start = dict.fromkeys(alone._require_fitted().lambdas, np.nan if event == "raises" else 1.0)
    monkeypatch.setattr(loop, "lower_start", lambda *_: start)
    monkeypatch.setattr(loop, "_SAME_OBJECTIVE", np.inf if event == "lost" else 0.01)
    run, runs = loop._SmoothingSearch.run, []

    def twice(search):
        runs.append(run(search))
        if len(runs) == 1:
            return runs[0]
        warnings.warn("said by the second search")
        if event == "raises late":
            raise FloatingPointError
        return replace(runs[1], converged=event != "unconverged")

    monkeypatch.setattr(loop._SmoothingSearch, "run", twice)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _model().fit_reml(X, y)
    assert len(runs) == (1 if event == "raises" else 2)
    _assert_same(model, alone)


def test_only_a_search_that_the_library_started_is_followed_by_another(monkeypatch):
    """Skip user starts and truncated rows; hold fixed and group smoothing penalties constant."""
    X, _, y = _book()
    asked = []
    monkeypatch.setattr(initialization, "agreed_basin", lambda *args: asked.append(args[6]))
    _model().fit_reml(X, y, lambdas={"scale:x#wiggle": 10.0})
    _model().fit_reml(X, y, initial_lambda=10.0)
    # A family without an information-scaled start still searches truncated rows once.
    amounts = sg.LogLogisticLSS()
    amounts = sg.SuperLSS(amounts, amounts.scale(sg.s("z", k=8)), amounts.shape(sg.s("x", k=12)))
    amounts.fit_reml(X, np.exp(y), truncation=(None, 1e6))
    assert not asked
    law, held = sg.GaussianLS(), LambdaPolicy.fixed(10.0)
    X["g"] = pd.Categorical(np.arange(len(X)) % 20)
    level = law.location(sg.s("z", k=8, lambda_policy=held), sg.re("g"))
    sg.SuperLSS(law, level, law.scale(sg.s("x", k=12))).fit_reml(X, y)
    # Responses scaled by 1,000 push the curve near 2.4e-6 under a lambda cap below ten times the
    # search box floor.
    sg.SuperLSS(law, law.location(sg.s("z", k=8))).fit_reml(X, 1000.0 * y, max_lambda=3e-6)
    (fixed, groups, free), ((lowest, highest),) = asked
    assert fixed is None and groups is None and free is not None and lowest <= highest


def test_the_work_of_both_searches_is_counted(monkeypatch):
    """Record the discarded first search in ``set_aside`` and include it in ``diagnose()`` totals."""
    X, _, y = _book()
    alone = _never_checked(monkeypatch, _model(), X, y)._require_fitted().smoothing
    model = _model().fit_reml(X, y)
    ended, work = model._require_fitted().smoothing, model.diagnose().profile
    assert ended.set_aside == SearchWork.of(alone)
    assert work.outer_iterations == ended.iterations + alone.iterations
    assert work.coefficient_fits == len(ended.coefficient_fits) + len(alone.coefficient_fits)
