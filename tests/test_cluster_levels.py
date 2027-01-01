"""Tests for solving out wide factors and random effects under ``cluster=``.

Checks numerical agreement against dense label sums (``tests/_cluster_reference`` and
``tests/_stacked_reference``) and against carrying every level as a dense column. Structural
assertions count carried columns or padded level slots rather than wall-clock time.
"""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.model import cluster_finish
from superglm.model.cluster_search import curves_of
from superglm.reml import cluster_levels, cluster_noise
from superglm.reml.cluster_noise import Clusters, measure
from superglm.types import LambdaPolicy
from tests._cluster_reference import Dense
from tests._stacked_reference import Stacked, StackedFit

LABELS, NAMES = 24, 60


@cache
def _book():
    """Return synthetic ``(frame, y, weight)`` for 60 names across 24 labels.

    ``area`` nests ``name`` (each name lies in one area), while ``place`` crosses it.
    """
    rng = np.random.default_rng(5)
    label = np.repeat(np.arange(LABELS), rng.integers(20, 60, LABELS))
    count = len(label)
    name = rng.permutation(np.arange(count) % NAMES)
    frame = pd.DataFrame(
        {
            "label": label,
            "day": rng.random(LABELS)[label],
            "row": rng.random(count),
            "name": [f"n{k:02d}" for k in name],
            "area": [f"a{k % 4}" for k in name],
            "place": [f"p{k}" for k in rng.integers(0, 6, count)],
        }
    )
    level = 0.4 * rng.standard_normal(NAMES)[name] + 0.4 * rng.standard_normal(LABELS)[label]
    wide = np.exp(0.3 * rng.standard_normal(NAMES)[name] + 0.3 * np.cos(5 * frame["row"]))
    y = np.sin(6 * frame["day"]) + level + wide * rng.standard_normal(count)
    return frame, y.to_numpy(), rng.choice([1.0, 1.0, 2.0], count)


def _curves():
    return [sg.s("day", k=5), sg.s("row", k=5)]


def _fit(model, frame, y, weight=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", RuntimeWarning)
        return model.fit_reml(frame, y, sample_weight=weight)


def _seen(monkeypatch, model, *rows):
    """Fit ``model`` and return ``(fitted, mode)`` with the last ``Mode`` passed to ``measure``."""
    seen = []

    def seeing(mode, *args, **options):
        seen.append(mode)
        return measure(mode, *args, **options)

    with monkeypatch.context() as patched:
        patched.setattr(cluster_finish, "measure", seeing)
        return _fit(model, *rows), seen[-1]


def _apart(found, wanted):
    """Return the largest absolute covariance gap relative to ``wanted``'s standard errors."""
    size = np.sqrt(np.diag(wanted))
    size = np.where(size > 0.0, size, 1.0)
    return np.max(np.abs(found - wanted) / size / size[:, None])


def test_a_label_that_meets_every_level_widens_no_other(monkeypatch):
    """Pin that a cluster meeting every level does not pad narrow clusters summed beside it.

    Without sorting and budgeting batches by padded width, one wide cluster (such as an unknown
    customer) forced every narrow cluster in its batch to pad to all levels.
    """
    few, counted, sums_of = 600, [], cluster_noise._from_sums
    name = np.r_[np.arange(NAMES), np.repeat(np.arange(few) % NAMES, 2)]
    label = np.r_[np.zeros(NAMES, dtype=int), np.repeat(1 + np.arange(few), 2)]
    y = np.random.default_rng(3).standard_normal(len(label))

    def counting(mode, directions, sums, *args):
        counted.append(sums.level.size)
        return sums_of(mode, directions, sums, *args)

    monkeypatch.setattr(cluster_noise, "_from_sums", counting)
    terms = {"location": [sg.re("name")], "scale": [sg.re("name")]}
    model = sg.SuperLSS(sg.GaussianLS(), **terms, cluster="label")
    model.fit(pd.DataFrame({"label": label, "name": name}), y, lambdas=2.0)
    assert sum(counted) == NAMES + few


# ── against dense sums over labels ────────────────────────────────────────────


@pytest.mark.parametrize("horizon", [None, 3])
@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_a_factors_levels_are_not_carried_as_columns(family, horizon, monkeypatch):
    frame, y, weight = _book()
    y = y if family == "gaussian" else np.random.default_rng(0).poisson(np.exp(0.3 * y)) * 1.0
    terms = [sg.cat("name"), *_curves()]
    model = sg.SuperGLM(family=family, terms=terms, cluster="label", horizon=horizon)
    model, mode = _seen(monkeypatch, model, frame, y, weight)
    curves = sum(g.size for g in model._groups if g.feature_name != "name")
    assert (len(mode.data), mode.levels.count) == (1 + curves, NAMES - 1)

    dense = Dense(model, frame["label"].to_numpy(), y, weight, horizon or 1)
    shared, prior = model._shared_noise, np.zeros_like(dense.B)
    for name, columns, penalty, lam in dense.parts:
        factor, equal, _ = dense.judged(dense.root(columns, penalty))
        assert shared.factors[name] == pytest.approx(factor, rel=1e-5)
        assert shared.carried[name] == pytest.approx(equal, rel=1e-5)
        at = slice(1 + columns.start, 1 + columns.stop)
        prior[at, at] += dense.phi * factor * lam * penalty
    levels = np.eye(len(prior))[1:NAMES]
    equal = [dense.judged(level[None])[1] for level in levels]
    np.testing.assert_allclose(shared.clusters[1:NAMES], equal, rtol=1e-5)
    back = np.eye(len(prior))
    back[0, 1:] = -dense.centre
    want = back @ (dense.left_out() + dense.B @ prior @ dense.B) @ back.T
    assert _apart(shared.tests, want) < 1e-5


@pytest.mark.parametrize("horizon", [1, 3])
@pytest.mark.parametrize("term", [sg.cat, sg.re])
@pytest.mark.parametrize("where", ["location", "scale", "both"])
def test_the_levels_of_several_predictors_are_not_carried_as_columns(where, term, horizon):
    frame, y, _ = _book()
    terms = {
        at: [*_curves(), *([term("name")] if where in (at, "both") else [])]
        for at in ("location", "scale")
    }
    fit = StackedFit(sg.SuperLSS(sg.GaussianLS(), **terms).fit(frame, y, lambdas=3.0))
    lambdas, label = dict.fromkeys(fit.lambdas, 3.0), frame["label"].to_numpy()
    mode = fit.mode(fit.beta, lambdas)
    levels = NAMES - (term is sg.cat)
    every = 1 + sum(1 + state.design.p for state in fit.layout.predictors)
    assert mode.levels.count == levels
    assert len(mode.data) == every - levels * (2 if where == "both" else 1)

    dense, inside = Stacked(fit, fit.beta, lambdas, label, horizon), fit.unseen(mode)
    parts = [curve.whole for curve in curves_of(fit.design, fit.penalties, inside)]
    plain = np.ones(len(inside), dtype=bool)
    for part in parts:
        plain[part.at] = False
    plain = np.flatnonzero(plain)[1:]
    single = [cluster_finish.Part(np.array([at]), np.ones((1, 1))) for at in plain]
    clusters = Clusters(label, LABELS, horizon).repeated(2)
    noise, left = measure(mode, clusters, parts + single, leave_out=True)
    unit = np.linalg.inv(dense.raw)
    wanted = [dense.judged(dense.root(part)) for part in fit.penalties]
    wanted += [dense.judged(unit[at - 1][None]) for at in plain]
    found = np.column_stack([noise.factor, noise.clusters, noise.absorbed])
    np.testing.assert_allclose(found, wanted, rtol=1e-8)
    assert _apart(dense.raw @ left.covariance[1:, 1:] @ dense.raw.T, dense.left_out()) < 1e-9
    data, penalty, _ = mode.dense()
    turned = dense.raw.T @ dense.H @ dense.raw
    np.testing.assert_allclose(data[1:, 1:], turned, atol=1e-10 * np.max(turned))
    np.testing.assert_allclose(penalty[1:, 1:], dense.S, atol=1e-12)


# ── against the same fit with every level carried ─────────────────────────────


def _awkward():
    """Return ``_book()`` modified with a single-row, single-label and zero-weight level."""
    frame, y, weight = _book()
    name = frame["name"].to_numpy(dtype=object)
    name[frame["label"] == 3] = "alone"
    name[100], weight = "once", np.where(name == "n07", 0.0, weight)
    return frame.assign(name=name), y, weight


def _both_ways(monkeypatch, make, *rows):
    """Return ``(model, Mode)`` fitted normally and again with ``_WIDE`` raised to disable it."""
    found = _seen(monkeypatch, make(), *rows)
    with monkeypatch.context() as patched:
        patched.setattr(cluster_levels, "_WIDE", 10**9)
        return found, _seen(patched, make(), *rows)


def _same(monkeypatch, make, *rows, rtol=1e-8):
    """Assert ``_both_ways`` fits agree on all published outputs and return both ``Mode`` values."""
    (model, mode), (wanted, carried) = _both_ways(monkeypatch, make, *rows)
    noise = [getattr(m, "_shared_noise", None) for m in (model, wanted)]
    if noise[0] is None:
        noise = [m._model.fit_state.shared_noise for m in (model, wanted)]
        smoothing = [dict(m.smoothing_parameters_) for m in (model, wanted)]
    else:
        smoothing = [dict(m._reml_lambdas) for m in (model, wanted)]
    assert smoothing[0] == pytest.approx(smoothing[1], rel=rtol)
    for own, want in zip(*(getattr(its, "parameters", (its,)) for its in noise), strict=True):
        assert own.factors == pytest.approx(want.factors, rel=rtol)
        assert own.carried == pytest.approx(want.carried, rel=rtol)
        np.testing.assert_allclose(own.clusters[1:], want.clusters[1:], rtol=rtol)
        assert own.alone.null.shape == want.alone.null.shape
    assert np.array_equal(noise[0].silent, noise[1].silent)
    shown = ~noise[1].silent
    for name in ("errors", "tests", "scatter"):
        found, want = (getattr(its, name)[np.ix_(shown, shown)] for its in noise)
        assert _apart(found, want) < rtol
    assert rtol > 1e-8 or str(model.summary()) == str(wanted.summary())
    return mode, carried


@pytest.mark.parametrize("horizon", [None, 2])
@pytest.mark.parametrize("beside", ["curves", "a base", "a random effect", "a slope a level"])
def test_levels_that_few_rows_tell_of_read_as_when_carried(beside, horizon, monkeypatch):
    """Pin agreement with dense columns on single-label, single-row and zero-weight levels.

    Covers curves, a single-label base (which settles every level contrast), a companion random
    effect and per-level numeric slopes. Mishandling ``alone`` or centring shifts errors or which
    levels are silenced.
    """
    frame, y, weight = _awkward()
    name = sg.cat("name", base="alone" if beside == "a base" else "n00")
    number, terms = sg.term("row", sg.Numeric()), _curves()
    if beside == "a random effect":
        terms.append(sg.re("place"))
    if beside == "a slope a level":
        # A slope needs rows to tell of it: every level comes on several labels.
        frame["name"] = frame["name"].where(~frame["name"].isin(["once", "alone"]), "n01")
        terms = [sg.s("day", k=5), number, sg.interaction(name, number)]

    def make():
        terms_ = [name, *terms]
        return sg.SuperGLM(family="gaussian", terms=terms_, cluster="label", horizon=horizon)

    mode, carried = _same(monkeypatch, make, frame, y, weight)
    assert len(mode.data) < len(carried.data)


@pytest.mark.parametrize("where", ["location", "scale", "both"])
def test_levels_of_a_spread_read_as_when_carried(where, monkeypatch):
    """Pin ``SuperLSS`` wide factors on location, scale or both against carrying all columns.

    Scale-parameter levels sit on LAML rather than the bare likelihood so their scores are
    non-zero at the mode, and dropping their tilt corrupts the smoothing allowance.
    """
    frame, y, weight = _awkward()
    terms = {
        at: [*_curves(), *([sg.cat("name", base="n00")] if where in (at, "both") else [])]
        for at in ("location", "scale")
    }

    def make():
        return sg.SuperLSS(sg.GaussianLS(), **terms, cluster="label")

    mode, carried = _same(monkeypatch, make, frame, y, weight)
    assert len(mode.data) < len(carried.data)


def test_levels_beside_extra_zeros_read_as_when_carried(monkeypatch):
    """Pin wide-factor elimination in ``ZIP`` against carrying all columns densely.

    Without mapping both ``change`` and ``first`` through ``Mode.bread``, solved-out wide factors
    in families without expected information disagree with the dense covariance.
    """
    frame, y, weight = _book()
    terms = {"mean": [*_curves(), sg.cat("name", base="n00")], "extra_zero": [sg.s("day", k=5)]}

    def make():
        return sg.SuperLSS(sg.ZIP(), **terms, cluster="label", weight_semantics="frequency")

    extra = np.random.default_rng(6).random(len(y)) < 0.3
    counts = np.where(extra, 0.0, np.floor(np.exp(0.5 * y + 1.0)))
    mode, carried = _same(monkeypatch, make, frame, counts, weight)
    assert len(mode.data) < len(carried.data)


@pytest.mark.parametrize("spread", [False, True])
def test_a_factor_that_another_repeats_is_carried(spread, monkeypatch):
    """Pin fallback to dense columns when another factor nests the wide factor.

    Nested factors have non-unique coefficients, so eliminating the wide factor would alter which
    coordinate representation the fit reports.
    """
    frame, y, weight = _book()
    terms = [sg.cat("name"), sg.cat("area"), *_curves()]

    def make():
        if spread:
            return sg.SuperLSS(sg.GaussianLS(), location=terms, scale=_curves(), cluster="label")
        return sg.SuperGLM(family="gaussian", terms=terms, cluster="label")

    mode, carried = _same(monkeypatch, make, frame, y, weight)
    assert len(mode.data) == len(carried.data)


@pytest.mark.parametrize("spread", [False, True])
@pytest.mark.parametrize("given", [None, 1e8])
def test_a_random_effect_of_nothing_reads_as_when_carried(given, spread, monkeypatch):
    """Pin a zero-signal wide random effect under estimated and extreme fixed smoothing.

    Estimated smoothing hits the straight-curve bound on centred or uncentred level blocks, and
    extreme fixed smoothing hits the unbent-block path. Wrong level blocks shift the bound.
    """
    frame, y, weight = _book()
    rng = np.random.default_rng(3)
    frame = frame.assign(place=[f"q{k:02d}" for k in rng.permutation(np.arange(len(y)) % 55)])
    y = y - pd.Series(y).groupby(frame["place"]).transform("mean").to_numpy()
    place = sg.re("place", lambda_policy=None if given is None else LambdaPolicy.fixed(given))

    def make():
        if spread:
            terms = [place, *_curves()]
            return sg.SuperLSS(sg.GaussianLS(), location=terms, scale=_curves(), cluster="label")
        terms = [sg.cat("name"), place, *_curves()]
        return sg.SuperGLM(family="gaussian", terms=terms, cluster="label")

    # The bound on centred levels solves an eigenproblem with a direction of no information, which
    # leaves four of its digits to rounding.
    rtol = 1e-3 if spread and given is None else 1e-8
    mode, carried = _same(monkeypatch, make, frame, y, weight, rtol=rtol)
    assert len(mode.data) < len(carried.data)


@pytest.mark.parametrize("term", [sg.cat, sg.re])
def test_a_wide_factor_may_be_all_there_is(term, monkeypatch):
    """Pin a no-intercept model consisting solely of a wide factor or random effect.

    Eliminating the term leaves no core columns (``len(mode.data) == 1``), where an unguarded
    empty eigendecomposition in ``_inverse`` would fail.
    """
    frame, y, weight = _book()
    law = sg.GaussianLS()

    def make():
        its = {at: getattr(law, at)(term("name"), intercept=False) for at in ("location", "scale")}
        return sg.SuperLSS(law, **its, cluster="label")

    mode, _ = _same(monkeypatch, make, frame, y, weight)
    assert len(mode.data) == 1


@pytest.mark.parametrize("rows", [6, 20])
def test_a_random_level_under_one_label_is_held_by_its_penalty(rows):
    """Pin that a single-label random-effect level is held by its smoothing penalty, not settled.

    Leaving out its only label leaves the level to its smoothing penalty however small, unlike a
    factor level. Both small clusters (row path) and large clusters (summed path) agree with
    ``Dense`` and avoid marking the level settled alone.
    """
    rng = np.random.default_rng(2)
    label = np.repeat(np.arange(40), rows)
    y = rng.standard_normal(40)[label] + rng.standard_normal(len(label))
    name = np.where(label < 2, label, 2 + label % 6)
    frame = pd.DataFrame({"label": label, "name": name, "row": rng.random(len(label))})
    found = []
    for given in (0.0, 1e-8):
        name = sg.re("name", lambda_policy=LambdaPolicy.fixed(given))
        model = sg.SuperGLM(family="gaussian", terms=[name, sg.s("row", k=8)], cluster="label")
        found.append(_fit(model, frame, y))
    assert all(m._shared_noise.alone.null.shape[1] == 0 for m in found)
    dense = Dense(found[1], label, y, np.ones(len(y)))
    back = np.eye(len(dense.B))
    back[0, 1:] = -dense.centre
    assert _apart(found[1]._shared_noise.scatter, back @ dense.left_out() @ back.T) < 1e-4
    means = [m.predict_link(frame.iloc[[0, rows, 4 * rows]], se_fit=True)[1] for m in found]
    np.testing.assert_allclose(means[0], means[1], rtol=1e-3)
