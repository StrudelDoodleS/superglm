"""Verify cluster noise factors, equal clusters and covariances against dense definitions.

The definitions are written out over dense rows in ``tests/_cluster_reference.py``, and the
smoothing-estimation allowance is found by refitting on a grid.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional.prediction_design import DesignRows
from superglm.model import cluster_finish
from superglm.reml import cluster_noise
from superglm.reml.cluster_allowance import smoothing_allowance
from tests._cluster_reference import Dense, components

G, M = 40, 15


@pytest.fixture(scope="module")
def book():
    """40 weekly clusters of up to 15 rows with cluster-level, row-level and random-effect terms."""
    rng = np.random.default_rng(7)
    week = np.repeat(np.arange(G), rng.integers(4, M + 1, G))
    n = len(week)
    frame = pd.DataFrame(
        {
            "week": week,
            "temp": rng.random(G)[week],
            "x": rng.random(n),
            "kind": rng.choice(list("abc"), n),
            "who": rng.integers(0, 12, n),
        }
    )
    frame["steady"] = rng.standard_normal(12)[frame["who"]]
    # 40 additional random effect levels, each spanning two neighbouring weeks (few met per week).
    frame["pair"] = (week + frame.groupby("week").cumcount() % 2) % G
    eta = 0.5 * np.sin(6 * frame["temp"]) + 0.4 * np.cos(5 * frame["x"])
    eta = eta + 0.3 * rng.standard_normal(12)[frame["who"]]
    eta = (eta + 0.5 * rng.standard_normal(G)[week]).to_numpy()
    return SimpleNamespace(
        frame=frame,
        weights=rng.choice([0.0, 1.0, 1.0, 2.0], n),
        gaussian=eta + 0.6 * rng.standard_normal(n),
        poisson=rng.poisson(np.exp(eta)).astype(float),
    )


def _reference(model, frame, y, weights, horizon=1, offset=0.0):
    """Compute noise factors, equal clusters and test covariance directly from their definitions."""
    dense = Dense(model, frame["week"].to_numpy(), y, weights, horizon, offset)
    factors, clusters, prior = {}, {}, np.zeros_like(dense.B)
    # Equal clusters (or runs) behind the first rows' means, with every curve at its average, and
    # behind the mean at each random effect level: how far a cluster moves it by moving one unit.
    rows = np.array(dense.Z[:8])
    for part, (name, columns, penalty, weight) in zip(
        model._reml_penalties, dense.parts, strict=True
    ):
        factors[name], clusters[name], _ = dense.judged(dense.root(columns, penalty))
        at = slice(1 + columns.start, 1 + columns.stop)
        prior[at, at] += dense.phi * factors[name] * weight * penalty
        if part.omega_ssp is None:
            level = np.zeros((columns.stop - columns.start, len(prior)))
            level[:, 0], level[:, at] = 1.0, np.eye(len(level)) - dense.centre[columns]
            rows = np.vstack([rows, level])
        else:
            rows[:, at] = 0.0
    # Transform from centred-intercept coordinates to the uncentred intercept.
    back = np.eye(len(prior))
    back[0, 1:] = -dense.centre
    errors = dense.left_out() + dense.B @ prior @ dense.B
    return factors, clusters, dense.behind(rows), back @ errors @ back.T


CURVES = [sg.s("temp", k=8), sg.s("x", k=8), sg.cat("kind")]
# Fewer columns than rows per week forces the cross-product path alongside cross-cluster levels.
LEVELS = [sg.s("temp", k=5), sg.re("who")]


@pytest.mark.parametrize(
    ("family", "terms", "options"),
    [
        ("gaussian", CURVES, {}),
        ("poisson", CURVES, {}),
        ("poisson", CURVES, {"discrete": True}),
        ("poisson", CURVES, {"offset": "x"}),
        ("gaussian", CURVES, {"horizon": 3}),
        # Runs of 14 weeks start two apart, and the last start has one week of the 39.
        ("gaussian", LEVELS, {"horizon": 7, "weeks": 39}),
        ("gaussian", [*CURVES, sg.re("who")], {}),
        ("poisson", LEVELS, {}),
        ("gaussian", LEVELS, {"horizon": 3}),
        ("gaussian", [sg.s("temp", k=5), sg.re("pair")], {}),
    ],
    ids=[
        "curves",
        "poisson",
        "binned",
        "offset",
        "horizon",
        "long horizon",
        "levels",
        "levels, sums",
        "levels, horizon",
        "few levels a week",
    ],
)
def test_noise_and_errors_match_their_definition(book, family, terms, options):
    options = dict(options)
    on = (book.frame["week"] < options.pop("weeks", G)).to_numpy()
    frame, y, weights = book.frame[on], getattr(book, family)[on], book.weights[on]
    offset = frame[options.pop("offset")].to_numpy() if "offset" in options else None
    model = sg.SuperGLM(family=family, terms=terms, cluster="week", **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y, sample_weight=weights, offset=offset)

    factors, clusters, behind, tests = _reference(
        model, frame, y, weights, options.get("horizon", 1), 0.0 if offset is None else offset
    )

    shared = model._shared_noise
    assert shared.factors == pytest.approx(factors, rel=1e-5)
    assert shared.carried == pytest.approx(clusters, rel=1e-5)
    raw = np.column_stack([np.ones(8), np.asarray(model._dm.toarray())[:8]])
    rows = DesignRows(raw, np.arange(raw.shape[1]), (), raw.shape[1])
    found = [shared.means.clusters(rows)]
    for component in model._reml_penalties:
        if component.omega_ssp is None:
            at = component.group_sl
            found.append(shared.clusters[1 + at.start : 1 + at.stop])
    np.testing.assert_allclose(np.concatenate(found), behind, rtol=1e-5)
    errors = np.sqrt(np.diag(shared.tests))
    np.testing.assert_allclose(errors, np.sqrt(np.diag(tests)), rtol=2e-4)
    np.testing.assert_allclose(shared.tests, tests, atol=2e-4 * np.outer(errors, errors).max())


def test_long_runs_starting_at_sevenths_give_the_errors_of_every_run(monkeypatch):
    """101 dates of 21-day overlap: 23 runs, the end ones shorter, in place of 142."""
    rng = np.random.default_rng(4)
    dates, shares, ahead = 101, 10, 21
    noise = rng.standard_normal((dates + ahead, shares)) + rng.standard_normal((dates + ahead, 1))
    total = np.vstack([np.zeros(shares), noise.cumsum(axis=0)])
    y = (total[ahead:] - total[:-ahead])[:dates].ravel()
    date = np.repeat(np.arange(dates), shares)
    frame = pd.DataFrame({"date": date, "x": rng.standard_normal(dates).cumsum()[date]})
    clusters = cluster_noise.Clusters(date, dates, ahead)
    assert (clusters.run, clusters.cover, clusters.merged.count) == (42, 7, 17)
    errors = []
    for starts in (7, 1000):
        monkeypatch.setattr(cluster_noise, "_STARTS", starts)
        model = sg.SuperGLM(family="gaussian", terms=["x"], cluster="date", horizon=ahead)
        errors.append(np.sqrt(np.diag(model.fit(frame, y)._shared_noise.errors)))
    np.testing.assert_allclose(errors[0], errors[1], rtol=0.03)


def test_an_event_that_few_runs_settle_leaves_the_noise_factors_as_the_search_saw_them(monkeypatch):
    """The errors are then read from a run at every label, the curve's factor from every sixth."""
    rng = np.random.default_rng(4)
    day = np.repeat(np.arange(300), 6)
    daily = rng.standard_normal(321).cumsum()
    y = daily[day + 21] - daily[day] + 3.0 * rng.standard_normal(1800)
    frame = pd.DataFrame({"day": day, "event": 1.0 * (day // 25 == 5), "x": rng.random(300)[day]})
    terms = ["event", sg.s("x")]
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster="day", horizon=21)
    mode, clusters, parts = _seen(monkeypatch, model, frame, y)
    seen, every = (
        cluster_noise.measure(mode, runs, parts)[0].factor[0]
        for runs in (clusters, replace(clusters, every=True))
    )
    assert clusters.step == 6 and abs(every / seen - 1.0) > 1e-4
    assert model._shared_noise.factors["x"] == pytest.approx(seen, rel=1e-9)


@pytest.mark.parametrize("many", [False, True], ids=["40 weeks", "400 small groups"])
def test_smoothing_is_where_the_step_with_the_measured_noise_stands_still(book, many):
    """With many small clusters, low absorption allows the search to refresh shares periodically."""
    frame, y = book.frame, book.gaussian
    if many:
        rng = np.random.default_rng(12)
        week = np.repeat(np.arange(400), 6)
        frame = pd.DataFrame({"week": week, "temp": rng.random(400)[week], "x": rng.random(2400)})
        y = np.cos(5 * frame["x"]) + 0.6 * np.sin(6 * frame["temp"])
        y = (y + 0.6 * rng.standard_normal(400)[week] + 0.6 * rng.standard_normal(2400)).to_numpy()
    model = sg.SuperGLM(family="gaussian", terms=[sg.s("temp"), sg.s("x")], cluster="week")
    model.fit_reml(frame, y)

    raw = np.asarray(model._dm.toarray())
    Z = np.column_stack([np.ones(len(raw)), raw - raw.mean(axis=0)])
    A = Z.T @ Z
    parts = list(components(model))
    for _, columns, penalty, weight in parts:
        at = slice(1 + columns.start, 1 + columns.stop)
        A[at, at] += weight * penalty
    B = np.linalg.inv(A)
    residual = y - np.asarray(model.predict(frame))
    phi = residual @ residual / (len(residual) - np.trace(B @ Z.T @ Z))
    beta = model._solver_pirls_result().beta
    for name, columns, penalty, weight in parts:
        at = slice(1 + columns.start, 1 + columns.stop)
        taken = weight * np.trace(B[at, at] @ penalty)
        size = beta[columns] @ penalty @ beta[columns]
        rank = np.linalg.matrix_rank(penalty, tol=1e-9 * np.linalg.norm(penalty))
        step = phi * model._shared_noise.factors[name] * (rank - taken) / size
        assert step == pytest.approx(weight, rel=0.006)


def test_with_the_noise_reml_assumes_the_smoothing_is_remls(book, monkeypatch):
    """Reproduce REML on gamma/log when measured noise matches REML's profile dispersion.

    On gamma/log rows, REML's profile dispersion differs from Pearson's ``mode.phi``, and each
    cluster-search step holds working weights fixed.
    """
    terms = [sg.s("temp"), sg.s("x")]
    y = np.exp(book.gaussian)
    plain = sg.SuperGLM(family="gamma", link="log", terms=terms).fit_reml(book.frame, y)
    assumed = plain.result.phi_likelihood

    def counted(mode, *given):
        return np.full(len(given[-1]), assumed / mode.phi)

    monkeypatch.setattr(cluster_noise, "_counted", counted)
    model = sg.SuperGLM(family="gamma", link="log", terms=terms, cluster="week")
    model.fit_reml(book.frame, y)
    assert model._reml_lambdas == pytest.approx(plain._reml_lambdas, rel=0.01)


def _seen(monkeypatch, model, frame, y, **options):
    """Capture the ``(mode, clusters, parts)`` passed to the final ``measure`` call of a fit."""
    given = []
    measure = cluster_finish.measure
    monkeypatch.setattr(
        cluster_finish, "measure", lambda *a, **k: given.append(a) or measure(*a, **k)
    )
    model.fit_reml(frame, y, **options)
    return given[-1]


SURFACE = [sg.s("temp", k=6), sg.s("x", k=6)]


def _refitted(data, right, phi, penalties, weights, j):
    """Compute the smoothing allowance for component ``j`` by refitting across a 900-point grid.

    ``penalties`` holds ``(slice, unscaled_penalty)`` for each smoothing component. Any other
    penalty sharing the same columns (such as a tensor's second margin) enters the same prior,
    so the log-determinant and Jeffreys' information are formed from their sum.
    """
    wide = np.zeros((len(penalties), *data.shape))
    for k, (at, penalty) in enumerate(penalties):
        wide[k][at, at] = penalty
    rest = data + sum(w * p for k, (w, p) in enumerate(zip(weights, wide, strict=True)) if k != j)
    fitted = np.linalg.inv(rest + weights[j] * wide[j])
    own = np.arange(len(data))[penalties[j][0]]
    outside = np.setdiff1d(np.arange(len(rest)), own)
    told = rest[np.ix_(own, own)] - rest[np.ix_(own, outside)] @ np.linalg.solve(
        rest[np.ix_(outside, outside)], rest[np.ix_(outside, own)]
    )
    at, penalty = penalties[j]
    beside = np.zeros_like(penalty)
    for k, (where, other) in enumerate(penalties):
        if k != j and where == at:
            beside += weights[k] * other
    norm = np.linalg.norm
    values, axes = np.linalg.eigh(penalty / norm(penalty) + beside / max(norm(beside), 1e-300))
    axes = axes[:, values > 1e-9 * values[-1]]
    grid = np.log(weights[j]) + np.linspace(-14, 20, 900)
    height, places, spreads = [], [], []
    for x in grid:
        inverse = np.linalg.inv(rest + np.exp(x) * wide[j])
        places.append(inverse @ right)
        spreads.append(inverse)
        pull = np.exp(x) * penalty
        prior = axes.T @ (beside + pull) @ axes
        moved = (axes @ np.linalg.solve(prior, axes.T) - np.linalg.inv(told + pull)) @ pull
        height.append(
            0.5 * right @ places[-1] / phi
            + 0.5 * np.linalg.slogdet(inverse)[1]
            + 0.5 * np.linalg.slogdet(prior)[1]
            + 0.5 * np.log(max(np.trace(moved @ moved), 1e-300))
        )
    chance = np.exp(np.array(height) - max(height))
    chance /= chance.sum()
    away = np.array(places) - fitted @ right
    # Retain the fitted variance along directions where averaging would reduce it.
    root = np.linalg.cholesky(fitted)
    rise = np.linalg.solve(root, np.tensordot(chance, np.array(spreads), axes=1) - fitted)
    values, axes = np.linalg.eigh(np.linalg.solve(root, rise.T))
    back = root @ (axes * np.sqrt(np.maximum(values, 0.0)))
    return (away * chance[:, None]).T @ away + phi * back @ back.T


@pytest.mark.parametrize(
    "terms",
    [
        [sg.s("temp", k=8), sg.s("x", k=8)],
        # "steady" is constant within each level, leaving no data information along that direction.
        [sg.s("temp", k=8), "steady", sg.re("who")],
        [*SURFACE, sg.interaction(*SURFACE)],
    ],
    ids=["curves", "levels beside a column constant within them", "surface"],
)
def test_allowance_for_estimated_smoothing_matches_refitting_on_a_grid(book, terms, monkeypatch):
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster="week")
    mode, _, parts = _seen(monkeypatch, model, book.frame, book.gaussian)
    raw = np.asarray(model._dm.toarray())
    Z = np.column_stack([np.ones(len(raw)), raw - raw.mean(axis=0)])
    penalties, weights = [], []
    for _, columns, penalty, weight in components(model):
        penalties.append((slice(1 + columns.start, 1 + columns.stop), penalty))
        weights.append(weight)
    data = Z.T @ Z
    right = Z.T @ (book.gaussian - book.gaussian.mean())
    A = data.copy()
    for (at, penalty), weight in zip(penalties, weights, strict=True):
        A[at, at] += weight * penalty
    base = mode.phi * np.diag(np.linalg.inv(A))

    for j in range(len(weights)):
        only = [k == j for k in range(len(weights))]
        noise = [mode.phi] * len(weights)
        found = smoothing_allowance(mode, parts[: len(weights)], weights, noise, only)
        want = _refitted(data, right, mode.phi, penalties, weights, j)
        errors = np.sqrt(base + np.diag(found))
        np.testing.assert_allclose(errors, np.sqrt(base + np.diag(want)), rtol=2e-4)


@pytest.mark.parametrize("binned", [False, True])
def test_scores_summed_from_compact_forms_match_the_dense_rows(book, binned, monkeypatch):
    x, kind, temp = sg.s("x", k=8), sg.cat("kind"), sg.s("temp", k=8)
    pairs = [sg.interaction(x, kind), sg.interaction(temp, x)]
    terms = [x, temp, kind, "steady", sg.re("who"), *pairs]
    model = sg.SuperGLM(family="gaussian", terms=terms, discrete=binned, cluster="week")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mode, clusters, _ = _seen(
            monkeypatch, model, book.frame, book.gaussian, sample_weight=book.weights
        )

    found = np.concatenate(list(cluster_noise._cluster_sums(mode, clusters, mode.score)))

    # Centred columns of the non-level terms followed by the random effect levels.
    raw = np.asarray(model._dm.toarray())
    group = next(g for g in model._groups if g.name == "who")
    levels, others = raw[:, group.sl], np.delete(raw, np.arange(group.start, group.end), axis=1)
    centre = mode.curvature @ others / mode.curvature.sum()
    Z = np.column_stack([np.ones(len(raw)), others - centre, levels])
    weeks = [book.frame["week"].to_numpy() == week for week in range(G)]
    want = np.array([mode.score[on] @ Z[on] for on in weeks])
    np.testing.assert_allclose(found, want, atol=1e-9)
