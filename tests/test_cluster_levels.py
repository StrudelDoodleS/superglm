"""NEON: ``cluster=`` beside a factor or random effect of many levels, whose levels are solved out.

The numbers are those of dense sums over labels (``tests/_cluster_reference``,
``tests/_stacked_reference``) or of the same fit with every level carried as a column; the work is
counted in the columns that a fit carries, never in time.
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
    """NEON: Rows of 60 names on 24 labels; ``area`` groups the names, ``place`` crosses them."""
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
        return model.fit_reml(frame, y, sample_weight=weight)


def _seen(monkeypatch, model, *rows):
    """NEON: Fit ``model`` and return it with the last ``Mode`` its noise was measured at."""
    seen = []

    def seeing(mode, *args, **options):
        seen.append(mode)
        return measure(mode, *args, **options)

    with monkeypatch.context() as patched:
        patched.setattr(cluster_finish, "measure", seeing)
        return _fit(model, *rows), seen[-1]


def _apart(found, wanted):
    """NEON: the largest difference of two covariances, in standard errors."""
    size = np.sqrt(np.diag(wanted))
    size = np.where(size > 0.0, size, 1.0)
    return np.max(np.abs(found - wanted) / size / size[:, None])


def test_a_label_that_meets_every_level_widens_no_other(monkeypatch):
    """NEON: Labels are padded to the widest they are summed beside. One that meets every level, as
    the rows of an unknown customer do, used to make each of the others pay for its width."""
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
    """NEON: a level that comes once, one under one label and one whose rows have no weight."""
    frame, y, weight = _book()
    name = frame["name"].to_numpy(dtype=object)
    name[frame["label"] == 3] = "alone"
    name[100], weight = "once", np.where(name == "n07", 0.0, weight)
    return frame.assign(name=name), y, weight


def _both_ways(monkeypatch, make, *rows):
    """NEON: The fit as it is and with every level carried, each with its last ``Mode``."""
    found = _seen(monkeypatch, make(), *rows)
    with monkeypatch.context() as patched:
        patched.setattr(cluster_levels, "_WIDE", 10**9)
        return found, _seen(patched, make(), *rows)


def _same(monkeypatch, make, *rows, rtol=1e-8):
    """NEON: Every number read is the one with the levels carried; return the two modes."""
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
    """NEON: One label settles two levels alone; where one of them is the base it settles all."""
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
    """NEON: a spread's levels sit on another criterion than the likelihood: their scores are not 0
    at the fit, and the allowance for the smoothing has to take them as they are."""
    frame, y, weight = _awkward()
    terms = {
        at: [*_curves(), *([sg.cat("name", base="n00")] if where in (at, "both") else [])]
        for at in ("location", "scale")
    }

    def make():
        return sg.SuperLSS(sg.GaussianLS(), **terms, cluster="label")

    mode, carried = _same(monkeypatch, make, frame, y, weight)
    assert len(mode.data) < len(carried.data)


@pytest.mark.parametrize("spread", [False, True])
def test_a_factor_that_another_repeats_is_carried(spread, monkeypatch):
    """NEON: a name lies in one area, so their coefficients have no single value: the fit reports the
    one it did before, and carries every column for it."""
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
    """NEON: Where the clusters show no spread between levels the search ends at a bound worked out
    on the levels, centred or not, and smoothing given beyond it is measured on the whole block."""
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
    """NEON: Without a curve or an intercept no column is left beside the levels solved out."""
    frame, y, weight = _book()
    law = sg.GaussianLS()

    def make():
        its = {at: getattr(law, at)(term("name"), intercept=False) for at in ("location", "scale")}
        return sg.SuperLSS(law, **its, cluster="label")

    mode, _ = _same(monkeypatch, make, frame, y, weight)
    assert len(mode.data) == 1


@pytest.mark.parametrize("rows", [6, 20])
def test_a_random_level_under_one_label_is_held_by_its_penalty(rows):
    """NEON: Leaving the label out leaves such a level to its penalty, however little that weighs
    beside the rows: it is not settled by one label, as a factor's would be. Labels with fewer rows
    than columns, which are summed in another way, say the same."""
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
