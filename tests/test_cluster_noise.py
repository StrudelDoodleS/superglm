"""Verify cluster noise factors, equal clusters and covariances against dense definitions.

``_reference`` shares no implementation with ``superglm.reml.cluster_noise``: it uses a dense
design matrix, forms per-cluster cross-products directly, and refits on a grid for the
smoothing-estimation allowance.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.model import cluster_ops
from superglm.model.reml_finalize import _paired_scale
from superglm.reml import cluster_noise
from superglm.reml.cluster_allowance import smoothing_allowance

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


def _penalties(model):
    """Yield ``(name, slice, unscaled_penalty, smoothing_lambda)`` for each smoothing component."""
    for part in model._reml_penalties:
        columns = part.group_sl
        width = columns.stop - columns.start
        penalty = np.eye(width) if part.omega_ssp is None else np.asarray(part.omega_ssp)
        yield part.name, columns, penalty, model._reml_lambdas[part.name]


def _reference(model, frame, y, weights, horizon=1, offset=0.0):
    """Compute noise factors, equal clusters and test covariance directly from their definitions."""
    raw = np.asarray(model._dm.toarray())
    fit = model._solver_pirls_result()
    poisson = type(model._distribution).__name__ == "Poisson"
    mu = fit.intercept + raw @ fit.beta + offset
    mu = np.exp(mu) if poisson else mu
    curvature = weights * (mu if poisson else 1.0)
    score = weights * (y - mu)
    centre = curvature @ raw / curvature.sum()
    Z = np.column_stack([np.ones(len(y)), raw - centre])
    H = Z.T @ (curvature[:, None] * Z)
    S = np.zeros_like(H)
    parts = list(_penalties(model))
    for _, columns, penalty, weight in parts:
        at = slice(1 + columns.start, 1 + columns.stop)
        S[at, at] += weight * penalty
    A = H + S
    B = np.linalg.inv(A)
    phi = 1.0 if poisson else score @ (y - mu) / ((weights > 0).sum() - np.trace(B @ H))

    labels = np.unique(frame["week"][weights > 0])
    each = [(frame["week"] == label).to_numpy() & (weights > 0) for label in labels]
    Hg = [Z[on].T @ (curvature[on, None] * Z[on]) for on in each]
    sg_ = [Z[on].T @ score[on] for on in each]
    share = 1.0
    if horizon > 1:
        run, count = 2 * horizon, len(labels)
        spans = [range(max(0, i - run + 1), min(count, i + 1)) for i in range(count + run - 1)]
        Hg = [sum(Hg[i] for i in span) for span in spans]
        sg_ = [sum(sg_[i] for i in span) for span in spans]
        lag = np.arange(1, horizon) / horizon
        long_run = 1 + 2 * np.sum(1 - lag)
        share = run * (1 + 2 * np.sum((1 - lag) * (1 - lag / 2))) / long_run

    def judged(root):
        """Return noise factor and equal clusters for directions ``root``."""
        U = B @ root.T
        carried = np.array([np.trace(U.T @ h @ U) for h in Hg])
        gone = np.array([np.trace(U.T @ h @ B @ h @ U) for h in Hg])
        divisor = 1 if horizon == 1 else 2 * horizon
        expected = (carried.sum() - gone.sum()) / divisor
        shown = sum(np.sum((U.T @ s) ** 2) for s in sg_) / (phi * share)
        equal = min(a.sum() ** 2 / (a @ a) for a in (carried, carried - gone))
        equal /= 1 if horizon == 1 else 4 * horizon / 3
        told = equal if equal >= 2 else 0.0
        factor = (1 + told * shown / expected) / (1 + told)
        return factor, equal

    factors, clusters, prior = {}, {}, np.zeros_like(A)
    for component, (name, columns, penalty, weight) in zip(
        model._reml_penalties, parts, strict=True
    ):
        at = slice(1 + columns.start, 1 + columns.stop)
        values, axes = np.linalg.eigh(penalty)
        on = values > 1e-9 * values[-1]
        root = np.zeros((on.sum(), len(A)))
        root[:, at] = (axes[:, on] * np.sqrt(values[on])).T
        factors[name], clusters[name] = judged(root)
        # Random-effect variance components carry their own dispersion (before the noise factor).
        scale = phi if poisson else _paired_scale(model, component).phi
        prior[at, at] += scale * factors[name] * weight * penalty
    # Leave out each week (or each run of 2 * horizon weeks) in full.
    run = 1 if horizon == 1 else 2 * horizon
    moved = [np.linalg.solve(A - h, s) for h, s in zip(Hg, sg_, strict=True)]
    spread = (1 - run / len(labels)) * sum(np.outer(v, v) for v in moved) / share
    # Transform from centred-intercept coordinates to the uncentred intercept.
    back = np.eye(len(A))
    back[0, 1:] = -centre
    # Equal clusters (or stretches) backing the overall mean.
    weigh = np.array([h[0, 0] for h in Hg])
    overall = weigh.sum() ** 2 / (weigh @ weigh) / (1 if horizon == 1 else 4 * horizon / 3)
    return factors, clusters, overall, back @ (spread + B @ prior @ B) @ back.T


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
        "levels",
        "levels, sums",
        "levels, horizon",
        "few levels a week",
    ],
)
def test_noise_and_errors_match_their_definition(book, family, terms, options):
    y = getattr(book, family)
    options = dict(options)
    offset = book.frame[options.pop("offset")].to_numpy() if "offset" in options else None
    model = sg.SuperGLM(family=family, terms=terms, cluster="week", **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(book.frame, y, sample_weight=book.weights, offset=offset)

    factors, clusters, overall, tests = _reference(
        model,
        book.frame,
        y,
        book.weights,
        options.get("horizon", 1),
        0.0 if offset is None else offset,
    )

    shared = model._shared_noise
    assert shared.factors == pytest.approx(factors, rel=1e-5)
    assert shared.carried == pytest.approx(clusters, rel=1e-5)
    assert shared.means.overall == pytest.approx(overall, rel=1e-5)
    errors = np.sqrt(np.diag(shared.tests))
    np.testing.assert_allclose(errors, np.sqrt(np.diag(tests)), rtol=2e-4)
    np.testing.assert_allclose(shared.tests, tests, atol=2e-4 * np.outer(errors, errors).max())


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
    parts = list(_penalties(model))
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
    """Verify unit noise factors match REML on gamma/log despite fixed working weights per step."""
    terms = [sg.s("temp"), sg.s("x")]
    y = np.exp(book.gaussian)
    plain = sg.SuperGLM(family="gamma", link="log", terms=terms).fit_reml(book.frame, y)
    monkeypatch.setattr(cluster_noise, "_counted", lambda *given: np.ones(len(given[-1])))
    model = sg.SuperGLM(family="gamma", link="log", terms=terms, cluster="week")
    model.fit_reml(book.frame, y)
    assert model._reml_lambdas == pytest.approx(plain._reml_lambdas, rel=0.01)


def _seen(monkeypatch, model, frame, y, **options):
    """Capture the ``(mode, clusters, parts)`` passed to the final ``measure`` call of a fit."""
    given = []
    measure = cluster_ops.measure
    monkeypatch.setattr(cluster_ops, "measure", lambda *a, **k: given.append(a) or measure(*a, **k))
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
    for _, columns, penalty, weight in _penalties(model):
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

    found = np.concatenate(list(cluster_noise._score_sums(mode, clusters)))

    # Centred columns of the non-level terms followed by the random effect levels.
    raw = np.asarray(model._dm.toarray())
    group = next(g for g in model._groups if g.name == "who")
    levels, others = raw[:, group.sl], np.delete(raw, np.arange(group.start, group.end), axis=1)
    centre = mode.curvature @ others / mode.curvature.sum()
    Z = np.column_stack([np.ones(len(raw)), others - centre, levels])
    weeks = [book.frame["week"].to_numpy() == week for week in range(G)]
    want = np.array([mode.score[on] @ Z[on] for on in weeks])
    np.testing.assert_allclose(found, want, atol=1e-9)
