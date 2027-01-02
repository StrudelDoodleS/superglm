"""Tests for ``SuperLSS`` overdispersion (excess score-spread) warnings and summary notes.

Verifies per-parameter ratio computation, warning emission once per SE-returning call,
lazy caching on first read or save, and suppression on small or concentrated samples.
"""

import pickle
import warnings
from functools import cache

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import SuperLSS
from superglm.distributional import fit_state

from ._prediction_reference import said_by

N = 4000


def _rows(seed=4, n=N):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.uniform(size=n)})
    return rng, X, np.exp(7.0 + 0.5 * X["x"].to_numpy())


def _gamma(X, y, weight_semantics="prior", **fit):
    family = sg.GammaLS()
    model = SuperLSS(family, family.mean("x"), family.scale(), weight_semantics=weight_semantics)
    return model.fit(X, y, **fit)


def _heavy():
    """Generate heavy-tailed log-normal responses (CV about 2.5) on a uniform covariate."""
    rng, X, mean = _rows()
    return X, mean * np.exp(1.4 * rng.normal(size=N) - 0.98)


@cache
def _gamma_of_heavy():
    return _gamma(*_heavy())


def _heard(call):
    """Return overdispersion warning messages emitted by ``call()``."""
    return [text for text in map(str, said_by(call)[1]) if "vary more than the law" in text]


def _said(model, X):
    """Return excess-spread warnings from ``mean_interval`` and first-row summary notes per parameter."""
    summary = model.summary().set_index(["parameter", "term"])
    notes = {name: summary.loc[name, "note"].iloc[0] for name in model.parameter_names_}
    return _heard(lambda: model.mean_interval(X.head())), notes


def _number(model):
    fitted = model._require_fitted()
    return fitted.fit_state.know_spread(fitted.family)


def _squared_misses(model, X, y, weight=None):
    """Compute the mean squared Gamma Pearson residual across rows."""
    at = model.predict_parameters(X)
    return np.average(((y - at["mean"]) / (at["scale"] * at["mean"])) ** 2, weights=weight)


def test_the_factor_named_is_the_root_of_the_squared_misses_over_the_fitted_variance():
    (X, y), model = _heavy(), _gamma_of_heavy()
    factor = np.sqrt(_squared_misses(model, X, y))
    assert factor > 1.5
    said, notes = _said(model, X)
    assert len(said) == 1 and f"mean: about {factor:.1f} times too narrow" in said[0]
    assert "scale" not in said[0] and f"mean: about {factor:.1f} times too narrow" in notes["mean"]
    np.testing.assert_allclose(_number(model)[0], factor**2, 1e-5)


def test_every_method_that_returns_the_error_says_it_once():
    """Every SE-returning method must warn once for the affected parameters, while non-SE calls stay silent."""
    rng, X, mean = _rows()
    y = mean * np.where(rng.uniform(size=N) < 0.02, 20.0, 1.0) * rng.gamma(1.0, 1.0, N)
    model, rows = _gamma(X, y), X.head()
    typical = {"reference": X.iloc[0]}
    both, one, other = ("mean", "scale"), ("mean",), ("scale",)
    calls = {
        "errors": (lambda: model.predict_link(rows, se_fit=True), both),
        "a difference": (lambda: model.predict_link(rows, **typical, se_fit=True), both),
        "parts": (lambda: model.term_contributions(rows, **typical, se_fit=True), both),
        "the mean": (lambda: model.posterior_bounds(rows, "mean", n_draws=9), one),
        "the CV": (lambda: model.posterior_bounds(rows, ("parameter", "scale"), n_draws=9), other),
        "a quantile": (lambda: model.posterior_bounds(rows, ("quantile", 0.9), n_draws=9), ()),
        "no error": (lambda: model.predict_link(rows), ()),
        "no error of a part": (lambda: model.term_contributions(rows, **typical), ()),
    }
    for name, (call, named) in calls.items():
        said = _heard(call)
        assert len(said) == bool(named), name
        assert all((f"{which}: about" in said[0]) == (which in named) for which in both if said), (
            name
        )


def test_a_parameter_without_an_intercept_has_its_note_on_its_first_term():
    X, y = _heavy()
    family = sg.GammaLS()
    model = SuperLSS(family, family.mean("x", intercept=False), family.scale()).fit(X + 7.0, y)
    assert "mean: about" in _said(model, X + 7.0)[1]["mean"]


def test_amounts_drawn_from_the_law_say_nothing():
    rng, X, mean = _rows()
    said, notes = _said(_gamma(X, rng.gamma(1.0 / 1.2**2, 1.2**2 * mean)), X)
    assert not said and not any(notes.values())


def test_one_large_amount_in_three_hundred_is_no_evidence_against_the_law():
    rng, X, mean = _rows(n=300)
    y = rng.gamma(1.0, mean)
    y[0] = 20.0 * mean[0]
    model = _gamma(X, y)
    assert _squared_misses(model, X, y) > fit_state.SPREAD_LIMIT
    said, notes = _said(model, X)
    assert not said and not any(notes.values())


def test_two_averages_that_hold_the_information_are_no_evidence_against_the_law():
    """When almost all curvature concentrates in two heavily weighted rows, excess spread must stay silent on a true Gamma law."""
    rng = np.random.default_rng(202612)
    weight = np.r_[1e4, 1e4, np.ones(998)]
    X, y = pd.DataFrame({"x": np.zeros(1000)}), rng.gamma(weight / 0.49, 500.0 * 0.49 / weight)
    y[:2] = 509.80, 494.64
    family = sg.GammaLS()
    model = SuperLSS(family, family.mean(), family.scale()).fit(X, y, sample_weight=weight)
    at = model.predict_parameters(X)
    score = weight / at["scale"] ** 2 * (y / at["mean"] - 1.0)
    curvature = weight / at["scale"] ** 2 * y / at["mean"]
    assert (score**2).sum() / curvature.sum() > 4.0
    said, notes = _said(model, X)
    assert not said and not any(notes.values())


def test_a_level_of_one_row_leaves_the_number_of_the_other_rows():
    """Pin that a single-row level leaves the remaining rows' excess-spread ratio unchanged.

    Without excluding a row whose spread has no estimate, its near-zero spread dominates the
    curvature sum and suppresses the excess-spread note on the remaining rows.
    """
    X, y = _heavy()
    X["g"], numbers = pd.Categorical(np.where(X["x"] < 0.5, "a", "b"), list("abc")), []
    X.loc[0, "g"] = "c"
    terms = {"mean": [sg.cat("g")], "scale": [sg.cat("g")]}
    for kept in (X.index[1:], X.index):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperLSS(sg.GammaLS(), **terms).fit_reml(X.loc[kept], y[kept])
        numbers.append(_number(model))
        assert "mean: about" in _said(model, X)[1]["mean"]
    np.testing.assert_allclose(*numbers, rtol=1e-3)


@pytest.mark.pins_behaviour
def test_a_shape_at_its_limit_leaves_no_row_out():
    """Pin that a non-spread parameter at a limit leaves all rows in the excess-spread ratio.

    Uniform noise sends Student-t ``df`` to infinity on every row; excluding non-spread
    parameters in ``layout.lost`` would drop every row and suppress the scale's ratio near 1.5.
    """
    rng, X, _ = _rows(seed=42, n=3000)
    y = X["x"] + np.where(X["x"] < 0.5, 0.1, 1.0) * rng.uniform(-1.0, 1.0, len(X))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperLSS(sg.StudentTLSS(), mean=["x"], scale=[], df=[]).fit_reml(X, y)
    assert model._require_fitted().layout.lost.shape[1] == 1
    assert _number(model)[1] > 1.4


def test_the_number_of_another_parameter_is_not_said_of_the_mean():
    """For a multi-parameter mean, ``mean_interval`` must not emit a single other parameter's spread warning."""
    rng, X, mean = _rows()
    family = sg.LogNormalLS(parametrisation="location")
    model = SuperLSS(family, family.location("x"), family.scale()).fit(
        X, mean * np.exp(rng.standard_t(4.0, size=N))
    )
    said, notes = _said(model, X)
    assert not said and notes["location"] == "" and "scale: about" in notes["scale"]


def test_a_row_of_weight_three_is_three_rows():
    X, y = _heavy()
    weight = np.random.default_rng(1).integers(1, 4, N)
    weighted = _gamma(X, y, sample_weight=weight, weight_semantics="frequency")
    repeated = _gamma(X.loc[X.index.repeat(weight)].reset_index(drop=True), np.repeat(y, weight))
    found, want = map(_number, (weighted, repeated))
    np.testing.assert_allclose(found, want, rtol=1e-6)


def test_a_case_weight_is_no_repeat_of_the_misfit():
    """Under case weights, the score-spread ratio must equal the case-weighted mean squared Pearson residual."""
    X, y = _heavy()
    weight = np.random.default_rng(1).integers(1, 4, N).astype(float)
    model = _gamma(X, y, sample_weight=weight, weight_semantics="case")
    np.testing.assert_allclose(_number(model)[0], _squared_misses(model, X, y, weight), rtol=1e-5)


def test_the_number_is_formed_once_by_a_reader_a_save_or_an_edit(monkeypatch):
    """Score spread must never compute during fitting, compute once on first read/save/edit, and stay silent when ``retain_rows=False``."""
    whole, formed = fit_state._score_spread, []
    monkeypatch.setattr(
        fit_state, "_score_spread", lambda *of: formed.append(whole(*of)) or formed[-1]
    )
    X, y = _heavy()
    models = [_gamma(X, y) for _ in range(3)]
    assert not formed
    saved = pickle.loads(pickle.dumps(models[0]))
    bent = np.fromiter(models[1].coef_.values(), dtype=np.float64) * [1.0, 2.0, 1.0]
    edited = models[1]._with_revised_coefficients(bent, edited_terms=["mean:x"])
    assert len(formed) == 2
    assert _number(saved) == _number(edited) == _number(models[2]) and len(formed) == 3
    assert len(_said(models[2], X)[0]) == 1 and len(formed) == 3
    assert not _said(_gamma(X, y, retain_rows=False), X)[0] and len(formed) == 3
    del saved._require_fitted().fit_state.__dict__["score_spread"]  # Simulate a 0.45 saved model.
    assert _number(saved) == formed[0]


def test_rows_without_a_score_are_read_as_the_law_and_numpy_stays_silent():
    """When all rows have zero score and zero curvature (fully censored), score spread must return 1.0 without numpy divide warnings."""
    _, X, mean = _rows(n=40)
    family = sg.GaussianLS()
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        model = SuperLSS(family, family.location(), family.scale()).fit(X, mean, censored=True)
    assert not [str(one.message) for one in found if "encountered in" in str(one.message)]
    assert _number(model) == (1.0, 1.0)


def test_a_large_book_is_read_at_a_fixed_number_of_rows(monkeypatch):
    model, read, found = _gamma_of_heavy(), [], []
    whole = _number(model)
    natural = sg.GammaLS.evaluate_natural

    def counted(self, y, theta, plan, *, derivative_order=2):
        read.append(len(y))
        return natural(self, y, theta, plan, derivative_order=derivative_order)

    monkeypatch.setattr(fit_state, "_SPREAD_ROWS", 1500)
    monkeypatch.setattr(sg.GammaLS, "evaluate_natural", counted)
    for _ in range(2):
        monkeypatch.delitem(model._require_fitted().fit_state.__dict__, "score_spread")
        found.append(_number(model))
    assert found[0] == found[1] != whole and read == [1500, 1500]
    np.testing.assert_allclose(found[0], whole, rtol=0.5)
