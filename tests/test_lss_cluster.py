"""Verify ``cluster=`` and ``horizon=`` in ``SuperLSS``: fits, covariances, readers and refusals.

Numerical outputs are checked against dense cluster sums (``tests._stacked_reference``), closed
forms and invariance properties (expanded weights, date formats, shuffled rows, rescaled units).
Coverage and rejection rates on simulated books live outside the test suite.
"""

from __future__ import annotations

import copy
import dataclasses
import pickle
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import superglm as sg
from superglm._frame import as_eager_frame
from superglm.distributional import cluster_fit, splice
from superglm.distributional import model as model_module
from superglm.distributional.link_predictors import link_predictors
from superglm.distributional.prediction_design import map_design_blocks
from superglm.distributional.rebuild import unfitted_clone
from superglm.distributional.smoothing import loop
from superglm.distributional.smoothing.loop import fit_distributional_efs
from superglm.distributional.solver.solver import DenseSolverError
from superglm.distributional.terms import summary_table
from superglm.model import cluster_ops, cluster_search
from superglm.types import LambdaPolicy
from tests._cluster_reference import beside_a_copy
from tests._lss_cluster_book import LABELS, _book, _curves, _fit, _fitted, _model, _noise, _same
from tests._stacked_reference import Stacked, StackedFit

# ── the fit ───────────────────────────────────────────────────────────────────


def test_noise_that_labels_share_smooths_the_curves_and_widens_their_bands():
    """Pin smoother cluster curves and wider bands in location and scale under ``cluster=``."""
    _, _, model, plain = _fitted()
    noise = _noise(model)
    assert noise.settled and noise.steps > 0
    assert model.smoothing_convergence_reason_ == "shared_noise_settled"
    for parameter in ("location", "scale"):
        name = f"{parameter}:day#wiggle"
        assert model.smoothing_parameters_[name] > 2 * plain.smoothing_parameters_[name]
        its, own = (m.term_inference(parameter, "day", simultaneous=False) for m in (model, plain))
        assert np.mean(its.upper - its.lower) > 1.3 * np.mean(own.upper - own.lower)
    assert {name for own in noise.parameters for name in own.factors} == set(
        model.smoothing_parameters_
    )


def test_a_label_a_row_leaves_unrelated_rows_as_they_were():
    """Pin that one cluster per independent row keeps noise factors near 1 and fits near REML."""
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"row": rng.random(600), "other": rng.random(600)})
    y = np.sin(6 * frame["row"]) + np.exp(0.5 * np.cos(6 * frame["row"])) * rng.normal(size=600)
    frame["label"] = np.arange(600)
    terms = {"location": [sg.s("row", k=8)], "scale": [sg.s("row", k=8)]}
    model, plain = (_fit(frame, y, cluster=c, **terms) for c in ("label", None))
    for own in _noise(model).parameters:
        assert all(0.6 < factor < 1.7 for factor in own.factors.values())
    its, own = (m.predict_parameters(frame).to_numpy() for m in (model, plain))
    assert np.max(np.abs(its - own)) < 0.12
    ratio = np.sqrt(np.diag(model.covariance_) / np.diag(plain.covariance_))
    assert 0.7 < np.median(ratio) < 1.4


def _dates(labels):
    return pd.Timestamp("2024-01-01") + pd.to_timedelta(labels, unit="D")


@pytest.mark.parametrize("horizon", [None, 3])
@pytest.mark.parametrize("change", ["dates", "text", "shuffled"])
def test_how_labels_are_written_and_rows_are_ordered_changes_nothing(change, horizon):
    frame, y, model, _ = _fitted()
    if horizon is not None:
        model = _fit(frame, y, horizon=horizon)
    if change == "shuffled":
        order = np.random.default_rng(2).permutation(len(y))
        frame, y = frame.iloc[order].reset_index(drop=True), y[order]
    else:
        labels = _dates(frame["label"])
        text = pd.Series(labels).dt.strftime("%Y-%m-%d").to_numpy()
        frame = frame.assign(label=labels if change == "dates" else text)
    found = _fit(frame, y, horizon=horizon)
    _same(found, model)
    assert _noise(found).horizon == horizon


@pytest.mark.parametrize(
    ("semantics", "given"), [("frequency", None), ("frequency", 3.0), ("case", 3.0)]
)
def test_whole_number_weights_equal_the_rows_written_out(semantics, given):
    """Pin equivalence between integer weights and expanded rows (case weights at fixed smoothing).

    Case weights use fixed smoothing because ``fit_reml`` counts likelihood rows differently.
    """
    frame, y = _book(labels=20, rows=10)
    weight = np.random.default_rng(3).integers(1, 4, len(y))
    twice = np.repeat(np.arange(len(y)), weight)
    # The columns of a curve are placed by its own rows, so both fits are given the same knots.
    knots = {"knots": [0.25, 0.5, 0.75], "boundary": (0, 1)}
    settings = {"location": [sg.s("day", **knots)], "scale": [sg.s("day", **knots)]}
    settings |= {"method": "fit_reml" if given is None else "fit", "given": given}
    settings["weight_semantics"] = semantics
    model = _fit(frame, y, weight=weight.astype(float), **settings)
    written = _fit(frame.iloc[twice].reset_index(drop=True), y[twice], **settings)
    # Case weights centre a curve elsewhere, so its coefficients differ while its fit does not.
    its, own = (m.predict_link(frame, se_fit=True) for m in (model, written))
    np.testing.assert_allclose(its[0], own[0], atol=1e-8)
    np.testing.assert_allclose(its[1], own[1], rtol=1e-8)


@pytest.mark.parametrize("law", [sg.GammaLS(), sg.GaussianLS()], ids=["gamma", "gaussian"])
def test_columns_that_never_change_leave_the_errors_alone(law):
    """Pin standard errors beside constant columns across twelve representative float values.

    Without zeroing columns whose centred sum of squares sits within rounding noise, their
    residual curvature inflates the intercept standard error to ~1e14 and corrupts link SEs.
    """
    frame, y = _book(rows=20)
    y, first = (np.exp(y) if isinstance(law, sg.GammaLS) else y), law.parameters[0].name
    values = [3.0, 0.1, 2024.0, 1e-5, 7.3, -0.37, 1e6, 0.3, 11.7, 1.1, 5.6, 123.4]
    frame = frame.assign(**{f"still{i}": value for i, value in enumerate(values)})
    still = [sg.term(f"still{i}", sg.Numeric()) for i in range(len(values))]
    with_them, without = (
        sg.SuperLSS(law, **{first: [sg.term("row", sg.Numeric()), *more]}, cluster="label").fit(
            frame, y
        )
        for more in (still, [])
    )
    found, wanted = (np.sqrt(np.diag(m.covariance_)) for m in (with_them, without))
    np.testing.assert_allclose(found[[0, 1, -1]], wanted, rtol=1e-6)
    assert not np.any(found[2:-1])
    shown, right = (m.predict_link(frame, se_fit=True)[1][first] for m in (with_them, without))
    np.testing.assert_allclose(shown, right, rtol=1e-6)


def test_offsets_and_the_unit_of_the_response_move_with_the_fit():
    """Pin invariance to a mean offset and equivariance under rescaling the response by 1e6."""
    frame, y, model, _ = _fitted()
    known = np.linspace(-2, 2, len(y))
    offset = _fit(frame.assign(known=known), y + known, location=[*_curves(), sg.offset("known")])
    _same(offset, model, rtol=1e-3)
    # Without the floor a spread has by default, which is in the response's own unit.
    law = sg.GaussianLS(scale_floor=0.0)
    small, large = (
        sg.SuperLSS(law, location=_curves(), scale=_curves(), cluster="label").fit_reml(frame, r)
        for r in (y, 1e6 * y)
    )
    its, own = (m.mean_interval(frame).to_numpy() for m in (large, small))
    np.testing.assert_allclose(its, 1e6 * own, atol=1.0)
    spreads = [m.predict_link(frame, se_fit=True)[1]["scale"] for m in (large, small)]
    np.testing.assert_allclose(*spreads, rtol=1e-7)


def test_the_unit_of_a_tweedie_response_decides_no_error():
    """Pin scale invariance of Tweedie link standard errors under response rescaling.

    Projecting indefinite rows in raw coordinates previously shifted standard errors by about 1%.
    """
    rng, label = np.random.default_rng(42), np.repeat(np.arange(32), 12)
    frame = pd.DataFrame({"label": label, "x": rng.normal(size=len(label))})
    mean = np.exp(0.5 * frame["x"].to_numpy() + 0.45 * rng.normal(size=32)[label])
    y = rng.gamma(rng.poisson(2 * np.sqrt(mean)), 0.5 * np.sqrt(mean))
    found = []
    for unit in (1.0, 100.0):
        model = sg.SuperLSS(sg.TweedieLSS(), mean=["x"], cluster="label").fit(frame, unit * y)
        found.append(model.predict_link(frame, se_fit=True)[1][["mean", "power"]].to_numpy())
    # Curvature of the bounded power link leaves a residual difference around 1e-4.
    np.testing.assert_allclose(found[1], found[0], rtol=1e-3)


def test_smoothing_the_user_gave_is_kept_and_adds_no_allowance():
    frame, y, model, _ = _fitted()
    given = dict(model.smoothing_parameters_)
    fixed = _fit(frame, y, method="fit", given=given)
    noise = _noise(fixed)
    assert dict(fixed._model.lambdas) == given and noise.steps == 0 and noise.settled is None
    size = np.max(np.diag(noise.tests))
    np.testing.assert_allclose(noise.errors, noise.tests, atol=1e-12 * size, rtol=0)
    assert not any(own.priors for own in noise.parameters)
    searched = _noise(model)
    assert np.all(np.diag(searched.errors) >= np.diag(searched.tests) * (1 - 1e-9))
    assert np.max(np.diag(searched.errors - searched.tests)) > 0.0


@pytest.mark.parametrize("horizon", [None, 3])
def test_the_covariance_joins_the_parameters_as_dense_label_sums_do(horizon):
    """Pin the joint fixed-smoothing covariance (including cross-parameter blocks) on dense sums."""
    frame, y, model, _ = _fitted()
    fixed = _fit(frame, y, method="fit", given=dict(model.smoothing_parameters_), horizon=horizon)
    fit = StackedFit(fixed)
    dense = Stacked(fit, fit.beta, fit.lambdas, frame["label"].to_numpy(), horizon or 1)
    expected = dense.left_out() + dense.B @ dense.S @ dense.B
    size = np.sqrt(np.diag(expected))
    np.testing.assert_allclose(
        fixed.covariance_ / np.outer(size, size), expected / np.outer(size, size), atol=1e-8
    )
    at, beside = (state.coefficient_slice for state in fit.layout.predictors)
    assert np.max(np.abs(fixed.covariance_[at, beside]) / np.outer(size[at], size[beside])) > 0.1


def _without_expected_curvature(case):
    """Return ``(frame, y, family, terms, bounds)`` for an observed-curvature or bounded fixture.

    ``"both"`` truncates below 1 and censors above 4; ``"mixture"`` mixes in a 10% second
    component at eight times the first mean.
    """
    frame, noise = _book(rows=20)
    rank = stats.norm.cdf((noise - np.sin(6 * frame["day"]) - 0.5 * np.cos(5 * frame["row"])) / 1.1)
    laws = {"ZIP": sg.ZIP(), "tied": sg.ZIP(tied=True), "mixture": sg.GammaMixtureLSS()}
    law = laws.get(case, sg.LogLogisticLSS() if case == "LogLogisticLSS" else sg.GammaLS())
    one, wide = np.ones(len(frame)), np.exp(0.6 * frame["day"] - 0.5)
    others = {"ZIP": [0.3], "tied": [0.5, 1.0], "mixture": [0.1, 8.0, 0.6]}.get(case, [wide])
    mean = 3 * np.exp(0.5 * frame["row"] - 0.5 * frame["day"])
    theta = np.column_stack([mean, *(one * each for each in others)])
    low = law.cdf(one, theta) if case in ("truncated", "both") else 0.0
    y, bounds = np.array(law.quantile(low + (1 - low) * rank, theta)), {}
    if case in ("truncated", "both"):
        bounds["truncation"] = (1.0, None)
    if case in ("censored", "both"):
        bounds["censored"], y = y > 4.0, np.minimum(y, 4.0)
    day, row = (sg.term(name, sg.Numeric()) for name in ("day", "row"))
    second = {} if case == "mixture" else {law.parameters[1].name: [day]}
    return frame, y, law, {law.parameters[0].name: [day, row], **second}, bounds


@pytest.mark.parametrize("case", ["ZIP", "truncated", "censored"])
@pytest.mark.parametrize("horizon", [None, 3])
def test_steps_without_expected_curvature_are_taken_in_the_fits_own(case, horizon):
    """Pin observed-curvature and bounded-row covariances against dense label sums.

    Without ``Mode.bread`` taking the first-order step in the full-fit observed curvature while
    leaving the leverage correction in projected positive-semidefinite rows, covariances shift.
    """
    frame, y, law, terms, bounds = _without_expected_curvature(case)
    terms = {name: [sg.s("row", k=6), each[0]] for name, each in terms.items()}
    span = {"cluster": "label"} if horizon is None else {"horizon": horizon, "cluster": "label"}
    model = sg.SuperLSS(law, **terms, **span).fit(frame, y, lambdas=3.0, **bounds)
    fit, label = StackedFit(model), frame["label"].to_numpy()
    cut, own = (
        Stacked(fit, fit.beta, fit.lambdas, label, horizon or 1, observed)
        for observed in (False, True)
    )
    beyond = [np.linalg.solve(cut.H + cut.S - h, s) - cut.B @ s for h, s in zip(cut.Hg, cut.sg)]
    moved = np.array([own.B @ s + more for s, more in zip(cut.sg, beyond)])
    expected = cut.left / cut.share * moved.T @ moved + own.B @ cut.S @ own.B
    size = np.sqrt(np.diag(expected))
    np.testing.assert_allclose(
        model.covariance_ / np.outer(size, size), expected / np.outer(size, size), atol=1e-7
    )
    alone = np.sqrt(np.diag(cut.left_out() + cut.B @ cut.S @ cut.B))
    assert np.max(np.abs(size / alone - 1)) > 0.02


@pytest.mark.parametrize(
    "case", ["ZIP", "tied", "LogLogisticLSS", "mixture", "censored", "truncated", "both"]
)
def test_the_errors_are_those_of_fits_without_each_label(case):
    """Pin cluster standard errors against real leave-one-label-out refits and expanded weights.

    Without combining full-fit observed curvature with projected row leverage (and applying
    frequency weights to both), errors deviate from real refits by 40% or disagree with expansion.
    """
    frame, y, law, terms, bounds = _without_expected_curvature(case)

    def fit(kept, weight=None, **options):
        given = {name: each[kept] if name == "censored" else each for name, each in bounds.items()}
        model = sg.SuperLSS(law, **terms, weight_semantics="frequency", **options)
        model.fit(frame.iloc[kept].reset_index(drop=True), y[kept], sample_weight=weight, **given)
        return np.array(model.result_.coefficients), model

    label, rows = frame["label"].to_numpy(), np.arange(len(y))
    times = np.random.default_rng(4).integers(1, 5, len(y))
    at, model = fit(rows, times, cluster="label")
    others = [rows[label != its] for its in range(LABELS)]
    away = np.array([fit(kept, times[kept])[0] - at for kept in others])
    real = np.sqrt((LABELS - 1) / LABELS * np.sum(away**2, axis=0))
    errors = np.sqrt(np.diag(model.covariance_))
    assert np.all((0.85 < errors / real) & (errors / real < 1.15))
    written = fit(np.repeat(rows, times), cluster="label")[1]
    np.testing.assert_allclose(np.sqrt(np.diag(written.covariance_)), errors, rtol=1e-6)


@pytest.mark.parametrize("zeros", [0, 2])
def test_a_zero_part_with_nothing_to_tell_leaves_the_mean_alone(zeros):
    """Pin ``ZIP`` mean-curve standard errors against ``PoissonLS`` when data have few or no zeros.

    Without bounding ``extra_zero`` smoothing below at its REML value, the zero curve diverges
    along the flat boundary and blanks standard errors on the mean.
    """
    rng = np.random.default_rng(7)
    label = np.repeat(np.arange(40), 25)
    day, row = rng.random(40)[label], rng.random(len(label))
    frame = pd.DataFrame({"label": label, "day": day, "row": row})
    shared = rng.normal(0, 0.4, 40)[label]
    rate = 10 * np.exp(0.4 * np.sin(6 * day) + 0.3 * np.cos(6 * row) + shared)
    y = np.maximum(rng.poisson(rate), 1.0)
    y[rng.choice(len(y), zeros, replace=False)] = 0.0
    terms = {"mean": _curves(8), "extra_zero": [sg.s("day", k=8)]}
    wide = []
    for law, given in ((sg.ZIP(), terms), (sg.PoissonLS(), {"mean": terms["mean"]})):
        model = sg.SuperLSS(law, **given, cluster="label").fit_reml(frame, y)
        wide.append(model.term_inference("mean", "day", simultaneous=False).se)
    np.testing.assert_allclose(wide[0], wide[1], rtol=0.3)


_HOLDS = "a power that fit_reml holds"


@pytest.mark.parametrize("case", ["extra zeros", "a power", _HOLDS, f"{_HOLDS}, on light rows"])
def test_a_level_whose_parameter_runs_to_its_limit_has_no_error(case):
    """Pin that clustered and sandwich standard errors are withheld for levels at a flat limit.

    Without flagging both large terminal steps and diverging ``fit_reml``-held predictors, scores
    and observed curvature vanish together and yield small, false standard errors (~0.3 vs >50).
    Includes a limit level with case weight ``1e-4`` whose standard error must still be withheld.
    """
    rng, label = np.random.default_rng(5), np.repeat(np.arange(40), 25)
    b, way = rng.random(1000) < 0.5, "fit_reml" if "holds" in case else "fit"
    frame = pd.DataFrame({"label": label, "kind": np.where(b, "b", "a")})
    mu = 4.0 * np.exp(rng.normal(0.0, 0.3, 40)[label])
    y, zero = rng.poisson(mu).astype(float), rng.random(1000) < 0.3
    if case == "extra zeros":
        law, parameter = sg.ZIP(), "extra_zero"
        y = np.where(b, np.maximum(y, 1.0), np.where(zero, 0.0, y))
    else:
        law, parameter = sg.ZIT() if way == "fit" else sg.TweedieLSS(), "power"
        y = np.where(b, y, np.where(rng.random(1000) < np.exp(-mu / 3), 0.0, rng.gamma(2, mu / 2)))
        y = np.where(zero & (way == "fit"), 0.0, y)
    terms = {"mean": [], parameter: [sg.cat("kind", base="a")]}
    if way == "fit_reml":
        terms["dispersion"] = terms[parameter]
    terms["weight_semantics"] = "case"
    weights = np.where(b & ("light" in case), 1e-4, 1.0)
    plain, clustered = (
        getattr(sg.SuperLSS(law, **terms, **its), way)(frame, y, sample_weight=weights)
        for its in ({}, {"cluster": "label"})
    )
    robust = plain.sandwich_covariance(cluster=label)
    assert plain.term_inference(parameter, "kind", simultaneous=False).se[1] > 50.0
    for model, given in ((clustered, {}), (plain, {"covariance": robust})):
        assert np.isnan(model.term_inference(parameter, "kind", simultaneous=False, **given).se[1])
        errors = model.predict_link(frame, se_fit=True, **given)[1][parameter]
        np.testing.assert_array_equal(np.isnan(errors), b)


@pytest.mark.parametrize("law", [sg.Hurdle(sg.PoissonLS()), sg.Hurdle(sg.GammaLS())], ids=str)
def test_a_level_with_zeros_only_leaves_the_other_errors_alone(law):
    """Pin other levels' standard errors beside an all-zero hurdle level against dropping its rows.

    Without zeroing zero-curvature columns in ``StackedRows.gram`` and symmetric fallback in
    ``_alone``, count SEs drop by half and gamma smoothing allowance raises ``LinAlgError``.
    """
    rng, label = np.random.default_rng(5), np.repeat(np.arange(40), 25)
    kind = np.where(rng.random(1000) < 0.35, "b", rng.choice(["a", "c"], 1000))
    frame = pd.DataFrame({"label": label, "kind": kind, "row": rng.random(1000)})
    amount = 4.0 * np.exp(0.3 * frame["row"] + rng.normal(0.0, 0.3, 40)[label])
    y = np.maximum(rng.poisson(amount), 1.0) if law.count_response else rng.gamma(4.0, amount / 4)
    y, others = np.where((kind == "b") | (rng.random(1000) < 0.25), 0.0, y), kind != "b"
    for way, curve, rtol in (("fit", sg.Numeric(), 1e-6), ("fit_reml", sg.Spline(k=5), 0.02)):
        found = []
        for rows in (slice(None), others):
            terms = {"mean": [sg.term("row", curve), sg.cat("kind", base="a")]}
            model = sg.SuperLSS(law, **terms, zero=[sg.cat("kind", base="a")], cluster="label")
            getattr(model, way)(frame[rows], y[rows])
            found.append(model.predict_link(frame[others], se_fit=True)[1].to_numpy())
        np.testing.assert_allclose(*found, rtol=rtol)


def test_interactions_and_a_parameter_without_terms():
    frame, y = _book()
    model = _fit(frame, y, location=[*_curves(4), sg.ti("day", "row", n_knots=(3, 3))], scale=[])
    (location, scale), noise = _noise(model).parameters, _noise(model)
    assert noise.settled and not scale.factors
    assert {name.split("#")[0] for name in location.factors} == {
        "location:day",
        "location:row",
        "location:day:row",
    }
    assert len(scale.clusters) == 1 and 2.0 < scale.clusters[0] <= LABELS
    bounds = model.posterior_bounds(frame.iloc[:3], ("parameter", "scale"))
    assert np.all(bounds["lower"] < bounds["estimate"]) and bounds["lower"].nunique() == 1


def test_a_binned_fit_agrees_with_the_unbinned_one():
    frame, y, model, _ = _fitted()
    binned = _fit(frame, y, discrete=True)
    its, own = (m.predict_link(frame, se_fit=True)[1].to_numpy() for m in (binned, model))
    np.testing.assert_allclose(its, own, rtol=0.1)


@pytest.mark.parametrize("where", ["location", "scale"])
def test_a_curve_no_row_tells_leaves_the_rest_as_the_model_without_it(where):
    """Pin that a smooth spanned by a factor is excluded from noise measurement and search."""
    frame, y = _book()
    frame["at"] = frame["kind"].map({"a": 0.0, "b": 0.5, "c": 1.0})
    curve = sg.s("at", knots=[0.25, 0.5, 0.75], boundary=(0, 1))
    beside = {name: [sg.s("day", k=6), sg.cat("kind")] for name in ("location", "scale")}
    model, without = (
        _fit(frame, y, **{**beside, where: [*beside[where], *more]}) for more in ([curve], [])
    )
    assert _noise(model).settled
    name = f"{where}:at#wiggle"
    own = next(each for each in _noise(model).parameters if name in each.factors)
    assert name not in own.priors
    its, expected = (m.predict_link(frame, se_fit=True) for m in (model, without))
    # REML itself stops 0.002 apart where the curve is the spread's.
    apart, wider = (1e-4, 1e-3) if where == "location" else (0.02, 0.05)
    np.testing.assert_allclose(its[0], expected[0], atol=apart)
    # As without ``cluster=``, a level whose place in the spread the curve could take is blank.
    shown = np.isfinite(its[1].to_numpy())
    assert np.all(shown[:, 0]) and np.any(shown[:, 1])
    np.testing.assert_allclose(its[1].to_numpy()[shown], expected[1].to_numpy()[shown], rtol=wider)


# ── the search ────────────────────────────────────────────────────────────────


def test_a_refit_that_fails_is_closed_instead_and_the_search_goes_on(monkeypatch):
    frame, y, model, _ = _fitted()

    def fails(*args, **kwargs):
        raise DenseSolverError("forced")

    monkeypatch.setattr(cluster_fit, "_fit_dense_fixed_lambda_score_only", fails)
    found = _fit(frame, y)
    assert _noise(found).settled
    its, own = (m.predict_link(frame, se_fit=True) for m in (found, model))
    np.testing.assert_allclose(its[0], own[0], atol=0.01)
    np.testing.assert_allclose(its[1], own[1], rtol=0.02)


def test_the_answer_does_not_depend_on_the_way_there(monkeypatch):
    """Pin agreement between warm score-only refits with a final closed check and full refits.

    Without re-checking at a closed fit, count-model smoothing differed by 16% and errors by 2.5%.
    """
    rng = np.random.default_rng(7)
    label = np.repeat(np.arange(40), 25)
    frame = pd.DataFrame({"label": label, "day": rng.random(40)[label], "row": rng.random(1000)})
    far = np.sqrt(0.4) * rng.standard_normal(40)[label] + np.sqrt(0.6) * rng.standard_normal(1000)
    rank = 0.5 + 0.5 * stats.norm.cdf(far) * rng.choice([-1, 1], 1000)
    size = 2 * np.exp(0.35 * np.cos(6 * frame["day"]))
    mean = 4 * np.exp(0.5 * np.sin(6 * frame["day"]))
    y = stats.nbinom.ppf(rank, size, size / (size + mean))
    ends = []
    for closes in (False, True):
        if closes:
            monkeypatch.setattr(
                cluster_fit, "_fit_dense_fixed_lambda_score_only", lambda *a, **k: None
            )
        model = sg.SuperLSS(
            sg.NegativeBinomialLS(), mean=_curves(12), theta=_curves(12), cluster="label"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ends.append(model.fit_reml(frame, y))
        assert _noise(ends[-1]).settled
    one, other = (dict(each.smoothing_parameters_) for each in ends)
    assert one == pytest.approx(other, rel=0.02)
    errors = [np.sqrt(np.diag(each.covariance_)) for each in ends]
    np.testing.assert_allclose(*errors, rtol=0.005)


def test_the_search_goes_on_where_the_closed_fit_asks_for_another_step(monkeypatch):
    """Pin that ``settle`` continues searching when ``published`` reports a non-zero step."""
    frame, y, model, _ = _fitted()
    published, closed = cluster_fit.LssRows.published, []

    def louder_once(rows, near, clusters):
        found = published(rows, near, clusters)
        closed.append(found)
        if len(closed) > 1:
            return found
        fit, mode, noise = found
        return fit, mode, dataclasses.replace(noise, factor=1.5 * noise.factor)

    monkeypatch.setattr(cluster_fit.LssRows, "published", louder_once)
    again = _fit(frame, y)
    assert _noise(again).settled and _noise(again).steps > _noise(model).steps
    smoothing = dict(model.smoothing_parameters_)
    assert again.smoothing_parameters_ == pytest.approx(smoothing, rel=0.02)


def test_a_search_without_a_fit_keeps_the_last_good_one_and_says_so(monkeypatch):
    frame, y, _, plain = _fitted()

    def fails(*args, **kwargs):
        raise cluster_search.NoFitError

    monkeypatch.setattr(cluster_fit.LssRows, "closed", fails)
    monkeypatch.setattr(cluster_fit, "_fit_dense_fixed_lambda_score_only", lambda *a, **k: None)
    with pytest.warns(sg.ConvergenceWarning, match="shared_noise_unsettled"):
        model = _model().fit_reml(frame, y)
    assert _noise(model).settled is False and not model.result_.converged
    assert dict(model.smoothing_parameters_) == dict(plain.smoothing_parameters_)
    assert np.all(np.isfinite(model.covariance_))
    assert np.max(np.diag(model.covariance_) / np.diag(plain.covariance_)) > 2.0


def test_a_closing_fit_whose_steps_go_on_ends_with_its_rounds(monkeypatch):
    """Pin that fixed-smoothing outer held-column rounds stop at ``_MOST_ROUNDS``.

    Without a round limit, a closing fit whose held columns cycle runs indefinitely.
    """
    fit, begun = StackedFit(_fitted()[2]), []

    def goes_on(search):
        begun.append(search)
        assert len(begun) <= 5
        return True

    monkeypatch.setattr(loop, "_MOST_ROUNDS", 5, raising=False)
    monkeypatch.setattr(loop._SmoothingSearch, "_move_held", goes_on)
    fit.fit(fit.lambdas, fit.beta)
    assert len(begun) == 5


def test_a_search_that_reml_left_unfinished_gives_its_reason():
    """Pin that an unconverged REML start keeps its convergence reason after cluster search."""
    frame, y = _book()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _model().fit_reml(frame, y, max_reml_iter=1, outer="efs")
    assert _noise(model).settled and not model.result_.converged
    assert model.smoothing_convergence_reason_ == "max_iterations"
    assert "max_reml_iter" in repr(model.diagnose())


def test_the_level_of_a_spread_is_where_fit_reml_puts_it():
    """Pin that the terminal fit closes held spread columns on LAML rather than bare ML."""
    frame, y, model, _ = _fitted()
    state = model._model.fit_state
    rows = state.retained_rows
    plan = model._family.bind_likelihood(rows.response, rows.likelihood_weights, rows.observation)
    lambdas = dict(state.lambdas)
    fixed = [
        dataclasses.replace(part, lambda_policy=LambdaPolicy.fixed(lambdas[part.name]))
        for part in state.layout.penalties
    ]
    none = dict.fromkeys(("held_slopes", "held_bend", "lost", "informed"))
    layout = dataclasses.replace(state.layout, penalties=tuple(fixed), **none)
    again = fit_distributional_efs(
        model._family,
        layout,
        rows.response,
        plan,
        lambdas=lambdas,
        initial=np.array(model.result_.coefficients),
    )
    np.testing.assert_allclose(
        again.terminal_fit.coefficients, model.result_.coefficients, atol=1e-5
    )
    likeliest = _fit(frame, y, method="fit", given=lambdas)
    log_scale = [m.predict_link(frame)["scale"].mean() for m in (model, likeliest)]
    assert log_scale[0] > log_scale[1] + 0.005


def test_the_allowance_for_the_smoothing_starts_at_the_fit(monkeypatch):
    """Pin that ``Mode.tilt`` carries the held-column LAML score so ``Mode.right`` matches the fit.

    Omitting that tilt shifted the starting curve of the smoothing allowance by 4% on a spread term.
    """
    kept, build = [], cluster_fit.stacked_mode
    monkeypatch.setattr(
        cluster_fit, "stacked_mode", lambda *rows: kept.append(build(*rows)) or kept[-1]
    )
    frame, y = _book()
    _fit(frame, y, scale=[sg.term("row", sg.Numeric()), sg.s("day", k=6)])
    mode = kept[-1]
    size = np.sqrt(np.maximum(np.diag(mode.told + mode.penalty), 1.0))
    away = mode.right - (mode.told + mode.penalty) @ mode._fitted
    assert np.max(np.abs(mode.tilt)) > 1.0
    np.testing.assert_allclose((away / size)[1:], 0.0, atol=1e-4)  # Column 0 is empty.


@pytest.mark.parametrize("case", ["a tail", "zeros tied to the mean"])
def test_a_curve_that_can_run_off_is_never_smoothed_less_than_reml_smoothed_it(case, monkeypatch):
    """Pin the REML lower bound on smoothing for shape and zero-part curves under ``cluster=``.

    Without placing them in ``Start.limited``, curves on flat-tail parameters (such as a tied
    ``zero_level``) diverge under cluster noise adjustments.
    """
    seen = []
    real = cluster_search.settle
    monkeypatch.setattr(
        cluster_fit,
        "settle",
        lambda rows, start, clusters: seen.append(start) or real(rows, start, clusters),
    )
    frame, _ = _book(rows=20)
    rng = np.random.default_rng(5)
    level = np.exp(0.5 * np.sin(6 * frame["day"]))
    if case == "a tail":
        law, first, second = sg.GeneralizedParetoLSS(), "scale", "shape"
        y = level * (rng.random(len(frame)) ** -0.2 - 1) / 0.2
    else:
        law, first, second = sg.ZIP(tied=True), "mean", "zero_level"
        y = np.where(rng.random(len(frame)) < 0.3, 0.0, rng.poisson(3 * level))
    terms = {first: [sg.s("day", k=6)], second: [sg.s("day", k=6)]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperLSS(law, cluster="label", **terms).fit_reml(frame, y)
    name = f"{second}:day#wiggle"
    assert seen[0].limited == {name}
    assert model.smoothing_parameters_[name] >= seen[0].lambdas[name] * (1 - 1e-9)


# ── the readers ───────────────────────────────────────────────────────────────


def test_every_reader_takes_its_error_from_the_joint_covariance():
    frame, _, model, _ = _fitted()
    rows = frame.iloc[:5]
    noise, state = _noise(model), model._model.layout.predictor("scale")
    at = state.coefficient_slice
    np.testing.assert_array_equal(model.covariance_, noise.errors)
    np.testing.assert_array_equal(model.result_.covariance, noise.errors)
    errors = model.predict_link(rows, se_fit=True)[1]
    corrected = model.predict_link(rows, se_fit=True, covariance="corrected")[1]
    np.testing.assert_array_equal(errors, corrected)
    parts, own = model.term_contributions(rows, reference=None, se_fit=True)
    effect = model.term_inference("scale", "day", simultaneous=False)
    np.testing.assert_allclose(
        own["scale"]["day"], np.interp(rows["day"], effect.x, effect.se), rtol=1e-2
    )
    fitted = model._model
    read = map_design_blocks(
        as_eager_frame(rows),
        fitted.compiled_predictors,
        fitted.layout,
        lambda _, local: np.asarray(local["scale"]),
    )
    x = np.vstack(read)
    expected = np.sqrt(np.sum(x @ noise.errors[at, at] * x, axis=1))
    np.testing.assert_allclose(errors["scale"], expected, rtol=1e-9)
    draws = model.posterior_draws(4000).coefficients
    np.testing.assert_allclose(draws.std(axis=0), np.sqrt(np.diag(noise.errors)), rtol=0.06)


def test_intervals_reach_students_t_on_the_labels_behind_them():
    frame, _, model, _ = _fitted()
    rows = frame.iloc[::40]
    noise = _noise(model)
    each = model.mean_interval(rows)
    error = model.predict_link(rows, se_fit=True)[1]["location"]
    reach = (each["mean_upper"] - each["mean"]) / error
    assert np.all((reach > stats.t.ppf(0.975, LABELS)) & (reach < stats.t.ppf(0.975, 3)))
    # Read from draws, the same interval comes out within their noise.
    drawn = model.posterior_bounds(rows, ("parameter", "location"), level=0.95, n_draws=20_000)
    np.testing.assert_allclose(drawn["upper"], each["mean_upper"], atol=0.06 * np.max(error))
    np.testing.assert_allclose(drawn["sd"], error, rtol=0.05)
    for term in ("day", "kind"):
        frame, y = _book()
        its = _fit(frame, y, scale=[sg.s("day", k=6), sg.cat("kind")]) if term == "kind" else model
        effect = its.term_inference("scale", term)
        at = its._model.layout.term_slices[f"scale:{term}"]
        freedom = _noise(its).each_freedom(np.arange(at.start, at.stop))
        shown = effect.se > 0.0
        reach = ((effect.upper - effect.effect) / effect.se)[shown]
        wanted = np.min(freedom) if term == "day" else freedom
        np.testing.assert_allclose(reach, stats.t.ppf(0.975, wanted), rtol=1e-9)
        assert effect.critical_value > np.max(reach) * (1 - 1e-9)
    assert noise.freedom(np.arange(3)) < LABELS


def test_a_quantile_takes_the_link_between_mean_and_spread():
    """Pin that quantile posterior uncertainty includes the cross-parameter location-scale block."""
    frame, _, model, _ = _fitted()
    rows, fitted = frame.iloc[::60], model._model
    found = model.posterior_bounds(rows, ("quantile", 0.05), n_draws=20_000)
    one, two = (state.coefficient_slice for state in fitted.layout.predictors)
    read = map_design_blocks(
        as_eager_frame(rows),
        fitted.compiled_predictors,
        fitted.layout,
        lambda _, local: (np.asarray(local["location"]), np.asarray(local["scale"])),
    )
    x, z = (np.vstack(part) for part in zip(*read, strict=True))
    spread = model.predict_parameters(rows)["scale"].to_numpy()[:, None]
    ways = np.hstack([x, stats.norm.ppf(0.05) * spread * z])
    apart = np.array(model.covariance_)
    apart[one, two], apart[two, one] = 0.0, 0.0
    joint, alone = (
        np.sqrt(np.sum(ways @ matrix * ways, axis=1)) for matrix in (model.covariance_, apart)
    )
    np.testing.assert_allclose(found["sd"], joint, rtol=0.12)
    assert np.max(np.abs(joint / alone - 1.0)) > 0.03


def test_tests_rest_on_the_labels_behind_each_term():
    frame, y = _book()
    terms = [sg.s("day", k=6), sg.cat("kind")]
    model, plain = (_fit(frame, y, location=terms, scale=terms, cluster=c) for c in ("label", None))
    noise, layout = _noise(model), model._model.layout
    block = model.term_test("scale", "kind")
    at = layout.term_slices["scale:kind"]
    carried, size = noise.freedom(np.arange(at.start, at.stop)), at.stop - at.start
    left = carried - size + 1
    beta = model.result_.coefficients[at]
    wald = beta @ np.linalg.solve(noise.errors[at, at], beta)
    assert block.statistic == pytest.approx(wald, rel=1e-8)
    assert block.p_value == pytest.approx(stats.f.sf(wald * left / (carried * size), size, left))
    # A curve's test leaves out the allowance for its smoothing and rests on its labels.
    curve = model.term_test("location", "day")
    assert curve.p_value > plain.term_test("location", "day").p_value
    many = [
        dataclasses.replace(own, clusters=np.full_like(own.clusters, 1e9))
        for own in noise.parameters
    ]
    for change in ({"tests": noise.errors}, {"parameters": tuple(many)}):
        other = copy.deepcopy(model)
        changed = dataclasses.replace(noise, **change)
        object.__setattr__(other._model.fit_state, "shared_noise", changed)
        its = other.term_test("location", "day")
        ratio = its.p_value / curve.p_value
        assert ratio > 1.1 if "tests" in change else ratio < 0.9
    table = summary_table(model._model, frame)
    row = table[(table["parameter"] == "scale") & (table["term"] == "kind")]
    assert row["p_value"].item() == pytest.approx(block.p_value)


def test_a_random_effect_is_tested_against_the_noise_of_its_labels():
    """Pin multi-cluster random-effect Wald tests and ``c / lambda`` between-level priors."""
    frame, y = _book(labels=40, rows=12)
    frame["name"] = np.tile(np.arange(12), 40)
    given = {"location": [sg.s("day", k=6), sg.re("name")], "scale": [sg.re("name")]}
    model = _fit(frame, y, **given)
    assert all(0.0 <= model.term_test(p, "name").p_value <= 1.0 for p in ("location", "scale"))
    effect = np.random.default_rng(1).normal(size=12)[frame["name"]]
    strong = _fit(frame, y + effect, **given)
    found = strong.term_test("location", "name")
    assert found.p_value < 1e-3
    at, noise = strong._model.layout.term_slices["location:name"], _noise(strong)
    beta = strong.result_.coefficients[at]
    wald = beta @ np.linalg.solve(noise.tests[at, at], beta)
    assert found.statistic == pytest.approx(wald, rel=1e-6)
    own = _noise(strong).parameters[0].priors["location:name#wiggle"]
    predictor = link_predictors(strong._model)[0]
    root = predictor.priors["name"].root
    level = own / strong.smoothing_parameters_["location:name#wiggle"]
    np.testing.assert_allclose(np.asarray(root) ** 2, level)


def test_a_curve_a_level_has_no_test():
    """Pin that ``basis="fs"`` smooths withhold p-values under ``cluster=`` while keeping SE."""
    frame, y = _book(labels=20, rows=12)
    frame["name"] = np.tile(list("abcd"), 60)
    curves = sg.interaction(sg.FactorSmooth("row", group="name", basis="fs"))
    model = _fit(frame, y, location=[sg.s("day", k=5), curves], scale=[])
    name = next(n for n in model._model.layout.term_slices if "name" in n).split(":", 1)[1]
    found = model.term_test("location", name)
    assert np.isnan(found.p_value) and "cluster" in found.note
    assert np.all(model.predict_link(frame, se_fit=True)[1]["location"] > 0.0)


def _seen_on(few):
    """Return ``(frame, y, mask)`` where categorical level ``"d"`` appears in ``few`` clusters."""
    frame, y = _book()
    on = (frame["label"] < few) & (np.arange(len(y)) % 3 == 0)
    return frame.assign(kind=np.where(on, "d", frame["kind"])), y, on


def test_a_level_that_one_label_settles_shows_no_error():
    frame, y, on = _seen_on(1)
    model = _fit(frame, y, location=[sg.s("day", k=6), sg.cat("kind")], scale=[sg.cat("kind")])
    with pytest.warns(UserWarning, match="cluster") as said:
        errors = model.predict_link(frame, se_fit=True)[1].to_numpy()
    assert len([each for each in said if "cluster" in str(each.message)]) == 1
    assert np.all(np.isnan(errors[on])) and np.all(errors[~on] > 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.all(np.isnan(model.mean_interval(frame)["mean_lower"][on]))
        bounds = model.posterior_bounds(frame, ("quantile", 0.1), n_draws=50)
    assert np.all(np.isnan(bounds["sd"][on])) and np.all(np.isfinite(bounds["sd"][~on]))
    effect = model.term_inference("scale", "kind")
    blank = np.isnan(effect.se)
    assert [level for level, none in zip(effect.levels, blank, strict=True) if none] == ["d"]


def test_a_level_without_an_error_has_none_in_the_summary_and_widens_no_band():
    """Pin that single-cluster levels omit summary SEs and do not inflate other levels' bands.

    Without excluding unjudged levels, a single-cluster level made the simultaneous band six times
    too wide.
    """
    frame, y, _ = _seen_on(1)
    model = _fit(frame, y, location=[sg.s("day", k=6), sg.cat("kind")], scale=[sg.cat("kind")])
    for parameter, name in enumerate(["location", "scale"]):
        lines = model.summary()._report.parameters[parameter].lines
        printed = {each.name: each.figures for each in lines if each.name in ("a", "b", "c", "d")}
        assert len(printed["d"]) == 1 and len(printed["b"]) == 6
        effect = model.term_inference(name, "kind")
        assert effect.critical_value < stats.t.ppf(1 - 0.025 / 3, 10)


@pytest.mark.parametrize("beside", [[], [sg.term("row", sg.Numeric())]], ids=["alone", "number"])
def test_a_base_level_seen_on_one_label_costs_the_other_terms_nothing(beside):
    """Pin nonnegative diagonal variances and finite draws when a single-cluster base sits in scale.

    Rounding-negative variances on zero-variance single-cluster directions previously broke draws
    and term bands.
    """
    frame, y, _ = _seen_on(1)
    kind = sg.cat("kind", base="d")
    for origin in (0.0, 1.0, 3.0, 10.0):
        moved, terms = frame.assign(row=frame["row"] + origin), [sg.s("day", k=6), kind, *beside]
        model = _fit(moved, y, location=terms, scale=[kind], method="fit", given=1.0)
        size, at = np.diag(model.covariance_), model._model.layout.predictors[1].intercept_index
        assert (size[at] == 0.0) == (not beside) and np.min(size) >= 0.0
        assert np.all(np.isfinite(model.posterior_draws(20).coefficients))
        assert np.all(model.term_inference("location", "day").se > 0.0)


def test_a_level_beside_its_own_slopes_is_tested_on_the_labels_of_the_others():
    """Pin that testing a factor beside per-level slopes uses df from its identified levels only.

    Previously, an unjudged single-cluster level pulled the test's df down and blanked its p-value.
    """
    frame, y, _ = _seen_on(1)
    each = sg.interaction(sg.NumericCategorical("row", "kind"))
    terms = [sg.cat("kind"), sg.term("row", sg.Numeric()), each]
    test = _fit(frame, y, location=terms, scale=[]).term_test("location", "kind")
    without = frame["kind"] != "d"
    rest = _fit(frame[without], y[without], location=terms, scale=[])
    assert test.rank == 2.0
    assert test.p_value == pytest.approx(rest.term_test("location", "kind").p_value, rel=0.2)


def test_the_origin_of_a_slope_beside_each_level_decides_no_test():
    """Pin origin invariance of factor tests and intervals beside per-level numeric slopes.

    Counting clusters away from the numeric training average previously tied a level to a
    single-cluster slope.
    """
    rng, label = np.random.default_rng(42), np.repeat(np.arange(30), 30)
    kind = np.tile(np.repeat(["a", "b", "c"], 10), 30)
    x = np.where((kind == "b") & (label > 0), 0.0, np.tile([1.0, -1.0], 450))
    y = 0.5 * (kind == "b") + 0.2 * x + rng.normal(size=len(x))
    slopes = sg.interaction(sg.NumericCategorical("x", "kind"))
    terms, seen = [sg.cat("kind", base="a"), sg.term("x", sg.Numeric()), slopes], []
    for origin in (0.0, 5.0):
        frame = pd.DataFrame({"label": label, "kind": kind, "x": x + origin})
        model = _fit(frame, y, location=terms, scale=[], method="fit")
        its = model.term_inference("location", "kind")
        lines = {each.name: each for each in model.summary()._report.parameters[0].lines[:5]}
        seen.append((its.upper, model.term_test("location", "kind").p_value, lines["b"].figures))
    np.testing.assert_allclose(seen[1][0], seen[0][0], rtol=1e-6)
    assert seen[1][1] == pytest.approx(seen[0][1], rel=1e-6) and seen[1][2] == seen[0][2]
    assert seen[0][1] < 1e-4 and len(seen[0][2]) == 6


def test_a_mean_far_surer_than_its_neighbour_keeps_its_error():
    """Pin that a small real variance beside a 1e15-times-larger variance is not zeroed as noise."""
    label, other = np.repeat(np.arange(30), 20), np.arange(600) % 2
    rng = np.random.default_rng(42)
    y = np.where(other == 0, 10 + rng.normal(size=600), 6e7 * rng.normal(size=600))
    frame = pd.DataFrame({"label": label, "other": other})
    law = sg.GaussianLS(scale_floor=0)
    model = sg.SuperLSS(law, location=["other"], scale=[], cluster="label").fit(frame, y)
    sure = np.array([y[(other == 0) & (label != out)].mean() for out in range(30)])
    wanted = np.sqrt(29 / 30 * np.sum((sure - y[other == 0].mean()) ** 2))
    found = model.predict_link(frame.iloc[:1], se_fit=True)[1]["location"].iloc[0]
    assert found == pytest.approx(wanted, rel=0.5)  # Its digits went with the difference.


def test_errors_beside_a_near_copy_are_those_of_what_tells_it_apart():
    """Check errors and a curve's p-value beside a 1e-6 near-copy, as in ``test_cluster_fit``."""
    seen = []
    for gap, name in ((1e-6, "near"), (1e-6, "u"), (1e-4, "near")):
        frame, y = beside_a_copy(gap)
        law, terms = sg.GaussianLS(), [name, sg.s("x", k=6)]
        model = sg.SuperLSS(law, location=terms, scale=[], cluster="group").fit_reml(frame, y)
        seen.append((np.sqrt(model.covariance_[1, 1]), model.term_test("location", "x").p_value))
    near, known, wider = seen
    assert 1e-6 * near[0] == pytest.approx(known[0], rel=0.01)
    assert wider[1] < 1e-4 and near[1] == pytest.approx(wider[1], rel=0.05)


@pytest.mark.parametrize("horizon", [None, 3])
@pytest.mark.parametrize("law", [sg.Hurdle(sg.GammaLS()), sg.GammaMixtureLSS()], ids=str)
def test_steps_in_the_fits_own_curvature_keep_what_tells_a_near_copy_apart(law, horizon):
    """Check errors beside a 1e-7 near-copy where a family has no expected curvature.

    Carrying the first-order step through raw ``H + S`` loses the near-copy's difference.
    """
    frame, noise = beside_a_copy(1e-7)
    y = np.exp(0.4 * noise)
    if isinstance(law, sg.Hurdle):
        y[::4] = 0.0
    seen = []
    for name in ("near", "u"):
        terms = [sg.term(each, sg.Numeric()) for each in ("x", name)]
        model = sg.SuperLSS(law, mean=terms, cluster="group", horizon=horizon).fit(frame, y)
        seen.append(np.sqrt(model.covariance_[2, 2]))
    assert 1e-7 * seen[0] == pytest.approx(seen[1], rel=0.005)


@pytest.mark.parametrize("gap", [5e-5, 1e-7])
def test_a_curve_drawn_straight_restarts_beside_a_near_copy(gap):
    """Check the curve and its p-value where REML first puts the smoothing at its lambda cap.

    The noise cancels within each cluster, so the clusters show a curve that REML takes for noise.
    With the curve at its lambda cap beside a near-copy, raw-column sums round the curve away.
    """
    rng = np.random.default_rng(42)
    x, s = np.tile(np.linspace(-1, 1, 10), 30), np.tile(np.linspace(0, 1, 5), 60)
    u, pair = rng.normal(size=300), 8.0 * rng.normal(size=(30, 5))
    noise = np.hstack([pair, -pair]).ravel() + 0.05 * rng.normal(size=300)
    y = 0.5 * x + 0.3 * u + 0.4 * np.sin(2 * np.pi * s) + noise
    group = np.arange(300) // 10
    frame = pd.DataFrame({"x": x, "near": x + gap * u, "u": u, "s": s, "group": group})
    seen = []
    for name in ("near", "u"):
        terms = ["x", name, sg.s("s", k=8)]
        law = sg.SuperLSS(sg.GaussianLS(), location=terms, scale=[], cluster="group")
        model = law.fit_reml(frame, y)
        (smoothing,) = model.smoothing_parameters_.values()
        seen.append((smoothing, model.term_test("location", "s").p_value))
    (near, p_value), (known, wanted) = seen
    assert known < 10 and near == pytest.approx(known, rel=0.01)
    assert p_value == pytest.approx(wanted, rel=0.01)


def test_a_curve_is_tested_beside_a_calibration_its_clusters_share():
    """Check a curve's p-value beside a copy of its column that each cluster shifts by its own 1e-7.

    The covariance then spans 1e16, past what its rounded entries keep of the curve. The p-value no
    longer depends on the gap once it is small, so a gap of 1e-4 judges it.
    """
    seen, label = [], np.arange(720) // 30
    for gap in (1e-7, 1e-4):
        rng = np.random.default_rng(10)
        x, own = rng.uniform(-1, 1, 720), rng.normal(size=24)[label]
        y = 0.4 * x + rng.normal(size=24)[label] + rng.normal(size=720) + 0.2 * np.cos(5 * x)
        frame = pd.DataFrame({"x": x, "near": x + gap * own, "label": label})
        terms = [sg.term("near", sg.Numeric()), sg.s("x", k=10)]
        law = sg.SuperLSS(sg.GaussianLS(), location=terms, scale=[], cluster="label")
        seen.append(law.fit(frame, y, lambdas=1.0).term_test("location", "x").p_value)
    assert 1e-3 < seen[1] < 0.02 and seen[0] == pytest.approx(seen[1], rel=0.01)


def test_a_curve_with_indefinite_information_is_tested_beside_a_near_copy():
    """Check a zero part's curve whose observed information is negative along one direction.

    What is negative is left out in units of the covariance, which rounding spoils near the copy.
    """
    rng, n = np.random.default_rng(133), 360
    group, (x, z) = np.arange(n) // 12, rng.normal(size=(2, n))
    y = rng.poisson(np.exp(-0.4 + 0.3 * z + 0.3 * rng.normal(size=30)[group])).astype(float)
    y[rng.random(n) < 1 / (1 + np.exp(1.4 - 0.95 * x))] = 0.0
    u, seen = rng.normal(size=n), []
    frame = pd.DataFrame({"x": x, "z": z, "g": group, "u": u, "near": z + 1e-6 * u})
    for name in ("near", "u"):
        model = sg.SuperLSS(sg.ZIP(), mean=["z", name], extra_zero=[sg.s("x", k=9)], cluster="g")
        seen.append(model.fit(frame, y, lambdas=1.0).term_test("extra_zero", "x").p_value)
    # By hand: the curve's leading direction in units of its covariance, F on 1 and 19.1496.
    assert seen == pytest.approx([0.03948, 0.03948], rel=0.01)


def test_a_near_copy_keeps_its_error_where_the_fit_drops_another_direction():
    """Check a fit whose zero part is at its edge: of what it drops, none is the near-copy's."""
    frame, noise = beside_a_copy(1e-6)
    y, seen = np.round(np.exp(0.4 * noise)), []
    y[::4] = 0.0
    for name in ("near", "u"):
        model = sg.SuperLSS(sg.ZIP(), mean=[name, "x"], cluster="group").fit(frame, y)
        seen.append(np.sqrt(model.covariance_[1, 1]))
    assert 1e-6 * seen[0] == pytest.approx(seen[1], rel=0.01)


def test_a_level_seen_on_few_labels_takes_their_degrees_of_freedom():
    frame, y, on = _seen_on(4)
    model = _fit(frame, y, location=[sg.s("day", k=6), sg.cat("kind")], scale=[sg.cat("kind")])
    effect = model.term_inference("location", "kind")
    reach = dict(zip(effect.levels, (effect.upper - effect.effect) / effect.se, strict=True))
    assert reach["d"] > stats.t.ppf(0.975, 10) > reach["b"]
    its = model.mean_interval(frame)
    error = model.predict_link(frame, se_fit=True)[1]["location"]
    wide = ((its["mean_upper"] - its["mean"]) / error).to_numpy()
    assert np.min(wide[on]) > np.max(wide[~on])


def test_the_blank_level_takes_the_labels_behind_it():
    """Pin that a blank-row level uses its own cluster df rather than a rare sibling level's df."""
    label = np.repeat(np.arange(30), 30)
    blank = np.arange(len(label)) % 3 == 0
    kind = np.where(blank, None, np.where(label < 2, "rare", "a"))
    frame = pd.DataFrame({"label": label, "kind": kind})
    y = np.random.default_rng(42).normal(size=len(label))
    term = sg.cat("kind", base="a", missing="level")
    model = sg.SuperLSS(sg.GaussianLS(), location=[term], cluster="label").fit(frame, y)
    its = model.term_inference("location", "kind", simultaneous=False)
    at, missing = its.levels.index("(missing)"), its.missing
    found = missing.ci_lower, missing.ci_upper
    np.testing.assert_allclose(found, [its.lower[at], its.upper[at]])
    reach = (its.upper[at] - its.effect[at]) / its.se[at]
    assert stats.t.ppf(0.975, missing.interval_df) == pytest.approx(reach)
    assert missing.interval_df > 28


def test_the_chances_of_a_class_take_students_t():
    frame, y = _book(labels=20)
    kinds = np.array(["low", "middle", "high"])[np.digitize(y, [-0.3, 0.6])]
    law = sg.MultinomialLSS(["low", "middle", "high"])
    terms = {name: [sg.s("day", k=5)] for name in (p.name for p in law.parameters)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperLSS(law, cluster="label", **terms).fit_reml(frame, kinds)
    its = model.mean_interval(frame.iloc[::30])["low"]
    logit = np.log(its["mean"] / (1 - its["mean"]))
    upper = np.log(its["mean_upper"] / (1 - its["mean_upper"]))
    reach = (upper - logit) * its["mean"] * (1 - its["mean"]) / its["mean_se"]
    assert np.all((reach > stats.t.ppf(0.975, 20)) & (reach < stats.t.ppf(0.975, 3)))


def test_a_parameter_without_an_intercept_reads_its_own_columns():
    frame, y = _book()
    law = sg.GaussianLS()
    location = law.location("row", intercept=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperLSS(law, location, scale=[sg.s("day", k=6)], cluster="label")
        model.fit_reml(frame, y)
    rows, noise = frame.iloc[:4], _noise(model)
    slope = np.sqrt(noise.errors[0, 0])
    error = model.predict_link(rows, se_fit=True)[1]["location"]
    np.testing.assert_allclose(error, rows["row"] * slope, rtol=1e-9)
    its = model.mean_interval(rows)
    assert np.all((its["mean_upper"] - its["mean"]) / error > stats.t.ppf(0.975, LABELS))
    assert model.term_test("location", "row").p_value < 1.0


def test_a_parameter_through_the_origin_reaches_as_far_at_every_size():
    """Pin scale-invariant cluster df for a no-intercept predictor across covariate magnitudes.

    Unnormalised shares previously overstated the cluster count by 100x at ``x = 0.1`` and narrowed
    the interval by a third.
    """
    label = np.repeat(np.arange(8), 20)
    frame = pd.DataFrame({"label": label, "x": np.where(label < 4, 0.1, 1.0)})
    y, law = frame["x"] + np.random.default_rng(42).normal(size=len(label)), sg.GaussianLS()
    location = law.location("x", intercept=False)
    model = sg.SuperLSS(law, location, scale=[], cluster="label").fit(frame, y)
    rows = pd.DataFrame({"x": [0.1, 1.0, 7.0]})
    its = model.mean_interval(rows)
    error = model.predict_link(rows, se_fit=True)[1]["location"]
    equal = (4 * 0.01 + 4) ** 2 / (4 * 0.01**2 + 4)  # The labels' information on the slope.
    reach = (its["mean_upper"] - its["mean"]) / error
    np.testing.assert_allclose(reach, stats.t.ppf(0.975, equal - 1), rtol=1e-6)


def test_a_slope_through_the_origin_does_not_ask_which_way_its_rows_point():
    """Pin sign-flip invariance of cluster df for a no-intercept slope across signed ``x`` rows.

    Summing signed row shares previously cancelled when ``x`` took opposite signs within clusters.
    """
    label, rng = np.repeat(np.arange(6), 12), np.random.default_rng(42)
    y, law = 3 + rng.normal(size=6)[label], sg.GaussianLS(scale_floor=0)
    reach = []
    for turned in (0, 5, 6):
        x = np.where((label < turned) & (np.arange(len(label)) % 2 == 0), -1.0, 1.0)
        frame = pd.DataFrame({"label": label, "x": x})
        model = sg.SuperLSS(law, law.location("x", intercept=False), scale=[], cluster="label")
        its = model.fit(frame, x * y).mean_interval(pd.DataFrame({"x": [1.0]}))
        error = model.predict_link(pd.DataFrame({"x": [1.0]}), se_fit=True)[1]["location"]
        reach.append(float((its["mean_upper"] - its["mean"])[0] / error[0]))
        own = stats.t.ppf(0.975, _noise(model).freedom([0]))
        assert reach[-1] == pytest.approx(own, rel=1e-6)
    np.testing.assert_allclose(reach, reach[0], rtol=1e-6)


def test_levels_told_by_uneven_labels_reach_as_far_without_an_intercept():
    """Pin matching intervals with and without an intercept under uneven cluster sizes.

    Without normalising shares by their sum, one large cluster previously collapsed no-intercept df
    to 1.
    """
    label = np.concatenate([np.zeros(100, dtype=int), np.repeat(np.arange(1, 6), 20)])
    rng, law, found = np.random.default_rng(1), sg.GaussianLS(), []
    frame = pd.DataFrame({"label": label, "kind": rng.choice(["a", "b"], len(label))})
    y = rng.standard_normal(6)[label] + rng.standard_normal(len(label))
    for intercept in (True, False):
        location = law.location(sg.re("kind"), intercept=intercept)
        model = sg.SuperLSS(law, location, scale=[], cluster="label").fit(frame, y, lambdas=0.0)
        found.append(model.mean_interval(frame.iloc[:5]))
    np.testing.assert_allclose(found[1], found[0], rtol=1e-6)


@pytest.mark.parametrize("term", ["re", "cat and slope"])
def test_a_level_seen_on_few_labels_is_as_wide_without_an_intercept(term):
    """Pin per-level cluster df without an intercept beside random effects or shifted numeric terms.

    Treating uncentred column means as zero previously collapsed level counts or leaked the numeric
    column's count.
    """
    frame, y, on = _seen_on(3)
    law, frame = sg.GaussianLS(), frame.assign(far=100.0 + frame["row"])
    terms = [sg.re("kind")] if term == "re" else [sg.cat("kind"), sg.term("far", sg.Numeric())]
    location, y = law.location(*terms, intercept=False), y + 2.0 * on
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperLSS(law, location, scale=[], cluster="label").fit_reml(frame, y)
        its = model.mean_interval(frame)
        error = model.predict_link(frame, se_fit=True)[1]["location"]
        effect = model.term_inference("location", "kind", simultaneous=False)
    reach, rare = ((its["mean_upper"] - its["mean"]) / error).to_numpy(), effect.levels.index("d")
    shown = np.flatnonzero(effect.se)
    level = dict(zip(shown, ((effect.upper - effect.effect)[shown] / effect.se[shown])))
    for few, others in (
        (np.min(reach[on]), np.max(reach[~on])),
        (level.pop(rare), max(level.values())),
    ):
        assert few > stats.t.ppf(0.975, 4) and others < stats.t.ppf(0.975, 10)


@pytest.mark.parametrize("name", ["b", "scale", "power", "size"])
def test_shares_may_come_in_any_order_and_under_any_name(name):
    """Pin that ``DirichletLSS`` share names and order never trigger spread or power role logic."""
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({"label": np.repeat(np.arange(20), 8), "x": rng.normal(size=160)})
    shares, found = rng.dirichlet([5, 3, 10], len(frame)), []
    for order, names in (([0, 1, 2], ["a", "b", "c"]), ([1, 0, 2], [name, "a", "c"])):
        law = sg.DirichletLSS(tuple(names))
        slope = law.alpha(names[order.index(1)], "x")
        model = sg.SuperLSS(law, slope, cluster="label").fit(frame, shares[:, order])
        its = model.predict_link(frame, se_fit=True)[1].to_numpy()
        found.append(its[:, np.argsort(order)])
    np.testing.assert_allclose(found[1], found[0], rtol=1e-6)


def test_a_robust_covariance_is_read_as_without_clusters():
    """Pin that ``sandwich_covariance()`` keeps its bread and normal bands under ``cluster=``."""
    frame, y, model, _ = _fitted()
    given = dict(model.smoothing_parameters_)
    its, own = (_fit(frame, y, method="fit", given=given, cluster=c) for c in ("label", None))
    robust = [m.sandwich_covariance(frame["label"]) for m in (its, own)]
    np.testing.assert_allclose(robust[0].covariance, robust[1].covariance, rtol=1e-9)
    bands = [
        m.mean_interval(frame.iloc[:5], covariance=r).to_numpy() for m, r in zip((its, own), robust)
    ]
    np.testing.assert_allclose(*bands, rtol=1e-9)


def test_the_family_is_not_blamed_for_noise_the_errors_allow_for():
    rng = np.random.default_rng(6)
    frame = pd.DataFrame({"row": rng.random(2000), "label": np.arange(2000)})
    y = rng.standard_t(4, 2000)
    model, plain = (
        _fit(frame, y, location=[], scale=[sg.s("row", k=6)], cluster=c) for c in ("label", None)
    )
    assert plain._model.fit_state.excess_spread(plain._model.family) != ""
    assert model._model.fit_state.excess_spread(model._model.family) == ""


# ── kept, copied, refused ─────────────────────────────────────────────────────


def test_a_curve_that_may_be_selected_away_takes_the_clusters_noise():
    """Pin that ``select=True`` adjusts both penalties to cluster noise and shrinks null curves."""
    frame, y = _book()
    frame["idle"] = np.random.default_rng(3).random(LABELS)[frame["label"]]
    curves = [sg.s("day", k=6, select=True), sg.s("idle", k=6, select=True)]
    model, plain = (_fit(frame, y, location=curves, cluster=c) for c in ("label", None))
    noise = _noise(model).parameters[0]
    assert _noise(model).settled
    own = [(noise.factors[name], noise.carried[name]) for name in noise.owned["location:day"]]
    factors, equal = zip(*own, strict=True)
    assert min(factors) < max(factors)
    assert noise.noise_of("location:day") == (min(factors), max(factors), min(equal))
    edf, own = (dict(m._model.fit_state.inference.term_edf) for m in (model, plain))
    assert edf["location:day"] > 1.0 and edf["location:idle"] < max(0.5, own["location:idle"])
    its, theirs = (m.term_inference("location", "day", simultaneous=False) for m in (model, plain))
    assert np.mean(its.upper - its.lower) > 1.2 * np.mean(theirs.upper - theirs.lower)


def test_the_same_numbers_after_saving_and_copying():
    frame, y, model, _ = _fitted()
    rows = frame.iloc[:6]
    for kept in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model), copy.copy(model)):
        np.testing.assert_array_equal(kept.covariance_, model.covariance_)
        pd.testing.assert_frame_equal(kept.mean_interval(rows), model.mean_interval(rows))
        assert (kept._cluster, kept._horizon) == ("label", None)
    unfitted = unfitted_clone(_model(horizon=3))
    assert (unfitted._cluster, unfitted._horizon) == ("label", 3)
    released = _model().fit_reml(frame, y, retain_rows=False)
    np.testing.assert_allclose(released.covariance_, model.covariance_, rtol=1e-12)


def test_a_model_saved_before_clusters_reads_as_one_without():
    frame, _, _, plain = _fitted()
    old = copy.deepcopy(plain)
    for held, names in ((old, ("_cluster", "_horizon")), (old._model.fit_state, ("shared_noise",))):
        for name in names:
            held.__dict__.pop(name, None)
    old = pickle.loads(pickle.dumps(old))
    assert old._cluster is None and _noise(old) is None
    rows = frame.iloc[:6]
    pd.testing.assert_frame_equal(old.mean_interval(rows), plain.mean_interval(rows))
    np.testing.assert_array_equal(old.covariance_, plain.covariance_)


@pytest.mark.parametrize(
    ("options", "said"),
    [
        ({"horizon": 0}, "horizon must be an integer"),
        ({"cluster": None, "horizon": 2}, "horizon requires cluster"),
    ],
)
def test_the_arguments_are_checked_as_superglm_checks_them(options, said):
    with pytest.raises(ValueError, match=said):
        _model(**options)


def _refused():
    """Yield ``(name, family, terms, match)`` cases refused before solving under ``cluster=``."""
    curve = [sg.s("day", k=5)]
    inside = {"mean": curve, "scale": [sg.re("label")]}
    yield "a level inside a label", sg.GammaLS(), inside, "'scale:label'"
    crossed = sg.interaction(sg.FactorSmooth("row", group="label", basis="sz"))
    yield "sz curves inside labels", sg.GammaLS(), {"mean": ["row", crossed]}, "merge such"
    rule = [sg.s("day", k=5, constraint=sg.Constraint.fit.increasing)]
    yield "a rule in the fit", sg.GammaLS(), {"scale": rule}, "scale:day"
    after = [sg.s("day", k=5, constraint=sg.Constraint.postfit.increasing)]
    yield "a rule after the fit", sg.GammaLS(), {"mean": after}, "mean:day"


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("case", ["a timestamp in milliseconds", "a spread on a reciprocal scale"])
def test_a_change_of_units_takes_no_error_away(case):
    """Pin that ``fit_reml``-held scale standard errors survive rescaling of covariates or links.

    Equilibrating the held covariance in ``held_errors`` and restricting link-scale limit checks
    to dimensionless links (and held-error checks to bounded ranges) prevent millisecond
    timestamps or reciprocal-scale spreads from blanking standard errors.
    """
    rng = np.random.default_rng(1)
    day, risk = rng.uniform(-1.0, 1.0, 1000), rng.normal(size=1000)
    frame = pd.DataFrame({"label": np.repeat(np.arange(40), 25), "risk": risk})
    y = rng.normal(size=1000) * np.exp(0.1 * day + 0.12 * risk)
    family, errors = sg.GaussianLS(scale_floor=0.0), []
    for unit in (1.0, 1000.0):
        if case == "a timestamp in milliseconds":
            frame["stamp"] = (1.65e9 + 3e7 * day) * unit
            scale, size = family.scale("stamp", "risk"), 1.0
        else:
            scale, size = family.scale(link="inverse_squared"), (0.03 * unit) ** 2
        response = y if size == 1.0 else y * 0.03 * unit
        model = sg.SuperLSS(family, scale, cluster="label").fit_reml(frame, response)
        errors.append(model.predict_link(frame, se_fit=True)[1]["scale"].to_numpy() * size)
    np.testing.assert_allclose(errors[1], errors[0], rtol=1e-4)


def test_a_small_chance_on_the_cauchit_link_keeps_its_error():
    """Pin the link-scale standard error for a 0.004 extra-zero probability on the cauchit link.

    Keeping negative-curvature row scores in ``row_factor`` prevents the error from being
    understated, and scaling ``held_errors`` by ``tail_rate`` in ``rows_at_walls`` (an SE near 40
    is half a log unit there) keeps it from being withheld.
    """
    y = np.tile([16.0, 24.0], 500)
    y[[0, 251, 500, 751]] = 0.0
    law = sg.ZIP(parametrisation="base")
    model = sg.SuperLSS(law, law.extra_zero(link="cauchit"), cluster="label")
    frame = pd.DataFrame({"label": np.repeat(np.arange(40), 25)})
    fitted = model.fit_reml(frame, y)
    chance = 0.004
    right = np.pi * np.sqrt(chance * (1.0 - chance) / 1000) / np.sin(np.pi * chance) ** 2
    for options in ({}, {"covariance": fitted.sandwich_covariance(cluster=frame["label"])}):
        error = fitted.predict_link(frame[:1], se_fit=True, **options)[1]["extra_zero"]
        assert error.iloc[0] == pytest.approx(right, rel=0.1)


def test_small_case_weights_take_no_error_away():
    """Small case weights must not blank clustered or sandwich errors on an interior ``power``.

    A case weight of 0.001 on one level inflates the model-based standard error even though the
    fitted ``TweedieLSS`` power sits near 1.46 (well inside its 1.05 to 1.95 range). If a large
    error alone counted as a limit, users would get blank clustered and sandwich standard errors
    under either reference level, even though rescaling those weights does not move them.
    """
    rng = np.random.default_rng(557)
    y = rng.gamma(rng.poisson(2.0 * np.sqrt(2.0) / 0.55, 320), 0.55 * np.sqrt(2.0) / 2.0)
    light = (np.arange(320) >= 30) & (np.arange(320) < 46)
    frame = pd.DataFrame({"label": np.arange(320) % 40, "kind": np.where(light, "b", "a")})
    shown = []
    for base in "ab":
        terms = {"power": [sg.cat("kind", base=base)]}
        model = sg.SuperLSS(sg.TweedieLSS(), **terms, cluster="label", weight_semantics="case")
        fitted = model.fit_reml(frame, y, sample_weight=np.where(light, 0.001, 1.0))
        for options in ({}, {"covariance": fitted.sandwich_covariance(cluster=frame["label"])}):
            errors = fitted.predict_link(frame[light], se_fit=True, **options)[1]["power"]
            shown.append(errors.iloc[0])
    np.testing.assert_allclose(shown, [4.626, 2.804] * 2, rtol=1e-3)


@pytest.mark.parametrize(
    ("law", "given", "said"),
    [
        (sg.ZIT(), {}, "ZIT can have more .* errors of the dispersion and the power"),
        (
            sg.TweedieLSS(),
            {"truncation": (0.0, None)},
            "TweedieLSS on truncated .* errors of every",
        ),
        (sg.TweedieLSS(), {}, None),
    ],
)
def test_a_law_with_two_maxima_is_fitted_with_a_warning(law, given, said):
    """Pin that ``ZIT`` and truncated ``TweedieLSS`` fit under ``cluster=`` with a warning.

    Without ``second_maximum_note``, users are not warned that leaving out a cluster can shift the
    fit to another maximum and make the named parameters' standard errors several times too small.
    """
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"label": np.repeat(np.arange(20), 20)})
    y = rng.gamma(2.0, 1.0, 400)
    if not given:
        y[rng.random(400) < 0.3] = 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sg.SuperLSS(law, mean=[], cluster="label").fit(frame, y, **given)
    found = [str(w.message) for w in caught if "more than one maximum" in str(w.message)]
    assert len(found) == (said is not None) and (said is None or re.search(said, found[0]))
    assert np.isfinite(model.predict_link(frame[:1], se_fit=True)[1].to_numpy()[0, 0])


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("case", list(_refused()), ids=lambda c: c[0])
def test_what_clusters_cannot_do_yet_is_refused_before_a_solve(case, monkeypatch):
    """Pin that terms ``cluster=`` cannot take raise ``ValueError`` naming the term, before a solve."""

    def solves(*args, **kwargs):
        raise AssertionError("a solve began")

    for name in ("fit_distributional_efs", "fit_dense_fixed_lambda"):
        monkeypatch.setattr(model_module, name, solves)
    _, law, terms, said = case
    frame, y = _book()
    y = np.exp(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=said):
            sg.SuperLSS(law, cluster="label", **terms).fit_reml(frame, y)


def test_a_class_named_cluster_is_declared_before_the_keywords():
    """Pin refusal of ambiguous ``cluster="x"`` on a ``"cluster"`` class unless bound first."""
    law = sg.MultinomialLSS(("none", "cluster", "other"))
    with pytest.raises(TypeError, match="positionally"):
        sg.SuperLSS(law, cluster="x", other=[])
    model = sg.SuperLSS(law, sg.bind_predictor(law, "cluster", "x"), cluster="label")
    assert model._cluster == "label"
    assert [list(each.features) for each in model.predictors if each.name == "cluster"] == [["x"]]


def test_too_many_coefficients_for_the_memory_are_refused(monkeypatch):
    frame, y = _book()
    monkeypatch.setattr(cluster_ops, "resolve_max_memory", lambda: 1000)
    with pytest.raises(ValueError, match="max_memory"):
        _fit(frame, y)


@pytest.mark.parametrize("piece", ["body", "tail", "exceedance"])
def test_a_splice_refuses_a_piece_with_clusters(piece):
    own = {name: {"cluster": "label"} if name == piece else {} for name in splice._PIECES}
    body = sg.SuperLSS(sg.GammaLS(), mean=[], **own["body"])
    tail = sg.SuperLSS(sg.GeneralizedParetoLSS(), scale=[], **own["tail"])
    above = sg.SuperGLM(family="binomial", terms=[sg.s("day")], **own["exceedance"])
    with pytest.raises(ValueError, match=f"splice does not support cluster=.*{piece}"):
        sg.Splice.from_models(body=body, tail=tail, exceedance=above, threshold=2.0)


def test_a_level_in_one_cluster_has_a_settled_difference_and_no_error():
    """Its error needs a second cluster; the difference does not, so asking for that alone
    says nothing, as in SuperGLM."""
    rng = np.random.default_rng(0)
    day = rng.integers(0, 30, 600)
    level = np.where(day == 0, "rare", rng.choice(["a", "b"], 600))
    rows = pd.DataFrame({"level": level, "x": rng.normal(size=600), "day": day})
    y = rng.poisson(np.exp(0.2 + 0.3 * rows.x + 0.5 * (rows.level == "a"))).astype(float)
    with pytest.warns(UserWarning, match="depend on a single cluster"):
        model = sg.SuperLSS(sg.PoissonLS(), mean=[sg.cat("level"), "x"], cluster="day")
        model.fit_reml(rows, y)
    new, asked = (
        pd.DataFrame({"level": ["rare"], "x": [0.0]}),
        {"reference": {"level": "a", "x": 0}},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        link = model.predict_link(new, **asked)
        parts = model.term_contributions(new, **asked)
    for read, figures in ((model.predict_link, link), (model.term_contributions, parts)):
        with pytest.warns(UserWarning, match="left with NaN standard errors"):
            same, errors = read(new, se_fit=True, **asked)
        pd.testing.assert_frame_equal(same, figures)
        assert np.isnan(errors.to_numpy()).any()
