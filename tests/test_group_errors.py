"""Tests for two-dispersion model standard errors beside random effects and factor smooths.

Checks ``phi * (B + k * B @ S_g @ B)`` with ``k = phi_spread / phi - 1`` over
grouped penalties against independent dense algebra built from indicator designs,
family working weights and penalty square roots.
"""

from __future__ import annotations

import copy
import lzma
import pickle
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.linalg
import scipy.sparse

from superglm import (
    Categorical,
    FactorSmooth,
    LambdaPolicy,
    Numeric,
    RandomEffect,
    Spline,
    SuperGLM,
    families,
)
from superglm.inference import covariance as covariance_module
from superglm.inference.checks import _coefficient_deltas, _drawn_columns
from superglm.inference.covariance import covariance_factor_smooth_raw_level_block
from superglm.model.reml_finalize import variance_component_scale
from superglm.solvers._structured.nested import NestedSchurFactor
from superglm.stats.wood_pvalue import shrunk_tail

from ._prediction_reference import (
    columns_of,
    design_by_predict,
    errors_of,
    penalised_rows,
    penalty_matrix,
    said_by,
    solved,
)
from .test_prediction_errors import _independent_design

BROKERS = 40
SAVED = Path(__file__).parent / "fixtures" / "saved_v0_45_0"


@cache
def _book(law):
    """Generate synthetic counts, log-normal amounts (sigma=1) or compound loss costs across 40 brokers, schemes and regions.

    Includes schemes nested within the 40 brokers and broker-specific slopes in ``x``.
    """
    rng = np.random.default_rng(5)
    n = 2000
    broker = rng.integers(0, BROKERS, n)
    scheme = broker * 4 + rng.integers(0, 4, n)
    X = pd.DataFrame(
        {
            "x": rng.uniform(size=n),
            "broker": broker,
            "scheme": scheme,
            "region": rng.integers(0, 6, n),
        }
    )
    eta = 0.5 + 0.4 * np.sin(4 * X.x) + rng.normal(0, 0.3, BROKERS)[X.broker]
    eta += rng.normal(0, 0.2, 4 * BROKERS)[X.scheme] + rng.normal(0, 0.3, 6)[X.region]
    eta += rng.normal(0, 0.4, BROKERS)[X.broker] * (X.x - 0.5)
    mean = np.exp(eta).to_numpy()
    if law == "count":
        return X, rng.poisson(mean).astype(float)
    if law == "amount":
        return X, mean * rng.lognormal(-0.5, 1.0, n)
    claims = rng.poisson(0.5 * mean)
    return X, np.array([rng.lognormal(0.0, 1.0, k).sum() for k in claims])


_LAWS = {
    "count": ("poisson", 1.0),
    "amount": ("gamma", 2.0),
    "loss": (families.tweedie(p=1.5), 1.5),
}


@cache
def _fitted(kind, law="count", stated=None, **settings):
    """Fit a crossed model with a small ``region`` random effect and a larger eliminated grouping.

    ``kind`` selects a single random effect (``alone``), nested effects (``nested``),
    factor smooths (``fs``, ``sz``) or the small dense-only effect (``few``); ``alone``
    and ``nested`` declare a 41st empty broker, and ``stated`` fixes the large term's
    smoothing parameter.
    """
    X, y = _book(law)
    policy = None if stated is None else LambdaPolicy.fixed(stated)
    features = {"x": Spline(kind="ps", k=8), "region": RandomEffect()}
    curves = []
    if kind in ("fs", "sz"):
        curves = [FactorSmooth("x", group="broker", basis=kind, k=6, lambda_policy=policy)]
    elif kind != "few":
        levels = list(range(BROKERS + 1))
        features["broker"] = RandomEffect(levels=levels, lambda_policy=policy)
        if kind == "nested":
            features["scheme"] = RandomEffect()
    model = SuperGLM(family=_LAWS[law][0], features=features, interactions=curves, **settings)
    return model.fit_reml(X, y)


def _dense(model, X, power=1.0):
    """Build the public design matrix and ``B = (X' W X + S)^-1`` by QR of weighted rows over penalty roots."""
    design = _independent_design(model, X)
    rows = penalised_rows(model, X, design, power=power)
    R = scipy.linalg.qr(rows, mode="r")[0][: design.shape[1]]
    half = scipy.linalg.solve_triangular(R, np.eye(len(R)))
    return design, half @ half.T


@pytest.mark.parametrize("kind", ["alone", "nested", "fs", "sz"])
def test_a_factor_reads_a_weighted_penalty_between_its_inverses(monkeypatch, kind) -> None:
    """Structured covariance views must evaluate ``B + B M B`` accurately across rows, blocks, diagonals and solves.

    Tests signed penalty weights across all four structured fit layouts (on three
    factor classes, with an omitted component for ``nested`` and ``fs`` and small
    row blocks forced for ``sz``) against a dense QR and Kronecker reference.
    """
    monkeypatch.setattr(covariance_module, "_SOLVED_BYTES", 1 << 16)
    model = _fitted(kind)
    design, B = _dense(model, _book("count")[0])
    state = model._fit_inference_info["XtWX_inv_aug"]
    grouped = [c for c in model._reml_penalties if c.group_name != "x"]
    assert state.backend == "structured" and len(grouped) == {"nested": 3, "fs": 4}.get(kind, 2)
    weights = [-0.6, 1.7, 0.0, 0.8][: len(grouped)]
    weighted = [(c, w * model._reml_lambdas[c.name]) for c, w in zip(grouped, weights) if w]
    V = B + B @ sum(w * penalty_matrix(c, len(B)) for c, w in weighted) @ B
    pieces = [
        (replace(c, group_sl=slice(c.group_sl.start + 1, c.group_sl.stop + 1)), w)
        for c, w in weighted
    ]
    covariance = state.with_group_part(pieces).scaled(2.0)

    region = next(g for g in model._groups if g.feature_name == "region")
    without = design[:300].copy()
    without[:, region.start + 1 : region.end + 1] = 0.0
    x = next(g for g in model._groups if g.feature_name == "x")
    no_level = without.copy()
    no_level[:, x.end + 1 :] = 0.0
    contrasts = [design[:300], design[:300] - design[300:600], without, no_level, np.eye(len(B))]
    for T in contrasts:
        expected = 2.0 * np.einsum("ij,jk,ik->i", T, V, T)
        np.testing.assert_allclose(
            covariance.row_forms(scipy.sparse.csr_array(T)), expected, rtol=1e-7
        )
    every = np.arange(len(B))
    np.testing.assert_allclose(covariance.selected_diagonal(every), 2.0 * np.diag(V), rtol=1e-7)
    np.testing.assert_allclose(
        covariance.slopes.selected_diagonal(every[:-1]), 2.0 * np.diag(V)[1:], rtol=1e-7
    )
    some = np.r_[0, 3, region.start + 1 : region.end + 1, len(B) - 7 : len(B)]
    size = np.max(np.abs(V))
    for actual, expected in (
        (covariance.selected_block(some), V[np.ix_(some, some)]),
        (covariance.slopes.selected_block(some[1:] - 1), V[np.ix_(some[1:], some[1:])]),
        (covariance.solve(design[:5].T), V @ design[:5].T),
        (covariance.slopes.solve(design[0, 1:]), V[1:, 1:] @ design[0, 1:]),
        (covariance.intercept_cross(some[1:] - 1), V[0, some[1:]]),
        (covariance.intercept_variance(), V[0, 0]),
    ):
        np.testing.assert_allclose(actual, 2.0 * expected, atol=1e-7 * size)
    if kind == "sz":
        group = next(g for g in model._groups if g.feature_name not in ("x", "region"))
        at = np.arange(group.start, group.end) + 1
        for level in (0, 17, 39):
            C = np.zeros((6, len(B)))
            picked = at.reshape(39, 6)
            for block in picked[[level]] if level < 39 else picked:
                C[np.arange(6), block] = 1.0 if level < 39 else -1.0
            block = covariance_factor_smooth_raw_level_block(
                covariance, at, level=level, n_levels=40, block_size=6, term_name=group.name
            )
            np.testing.assert_allclose(block, 2.0 * C @ V @ C.T, atol=1e-7 * size)


def _on_two_dispersions(model, X, y, power=2.0, stated=()):
    """Compute the dense design, two-dispersion covariance ``V``, and per-component spreads.

    Uses Pearson's ``phi`` for row noise and fixed terms in ``stated``, and REML's
    ``phi_likelihood`` for REML-estimated grouped terms; spreads are ``phi_term / lambda``.
    """
    (design, B), mean = _dense(model, X, power), model.predict(X)
    edf = np.sum((design.T @ (mean[:, None] ** (2.0 - power) * design)) * B)
    phi = np.sum((y - mean) ** 2 / mean**power) / (len(y) - edf)
    reml = model.result.phi_likelihood
    assert abs(reml / phi - 1.0) > 0.03
    V, spread = phi * B, {}
    for component in model._reml_penalties:
        term = model._groups[component.group_index].feature_name
        spec = {**model._specs, **model._interaction_specs}[term]
        if not isinstance(spec, RandomEffect | FactorSmooth):
            continue
        its = phi if term in stated else reml
        weight = model._reml_lambdas[component.name]
        V = V + (its - phi) * weight * B @ penalty_matrix(component, len(B)) @ B
        spread[component.name] = its / weight
    return design, V, spread


class _UnitDraws:
    """Deterministic substitute for a random generator whose ``i``-th draw is the ``i``-th unit vector."""

    def standard_normal(self, shape):
        return np.eye(*shape)


@pytest.mark.parametrize(
    ("kind", "law", "stated"),
    [
        ("few", "amount", None),
        ("alone", "amount", None),
        ("alone", "loss", None),
        ("nested", "amount", None),
        ("fs", "amount", None),
        ("sz", "amount", None),
        ("alone", "amount", 12.0),
        ("fs", "amount", 12.0),
    ],
)
def test_every_reader_shows_one_error(kind, law, stated) -> None:
    """Every Gamma and Tweedie error reader must report the same two-dispersion covariance.

    Checks predictions, differences, term contributions, tables, ``summary()``,
    ``metrics()``, term reports, unseen and empty levels, and released pickled fits
    against ``_on_two_dispersions`` (catching any reader left on ``phi * B``, a fixed
    constant put on REML's scale, or an omitted border block).
    """
    X, y = _book(law)
    fitted = _fitted(kind, law, stated)
    typed = () if stated is None else ("broker", "x:broker:fs")
    design, V, spread = _on_two_dispersions(fitted, X, y, _LAWS[law][1], typed)
    # Without a component, variance_component_scale returns the REML search scale even beside fixed terms.
    assert float(variance_component_scale(fitted).phi) == fitted.result.phi_likelihood
    released = pickle.loads(pickle.dumps(_fitted(kind, law, stated, retain_fit_state=False)))
    rows, other, T, Z = (
        X.iloc[:40],
        X.iloc[40:80].set_index(X.index[:40]),
        design[:40],
        design[40:80],
    )
    at = {group.feature_name: np.arange(group.start, group.end) + 1 for group in fitted._groups}
    own, near = np.sqrt(np.diag(V)), {"rtol": 1e-7, "atol": 1e-10}

    for model in (fitted, released):
        np.testing.assert_allclose(
            model.predict_link(rows, se_fit=True)[1], errors_of(T, V), **near
        )
        moved = model.predict_link(rows, reference=other, se_fit=True)[1]
        np.testing.assert_allclose(moved, errors_of(T - Z, V), **near)
        parts = model.term_contributions(rows, reference=None, se_fit=True)[1]
        summary, tables = model.summary(), model.relativities(with_se=True)
        shown = summary["standard_errors"]["coefficient_se"]
        intercept = next(row for row in summary._coef_rows if row.name == "Intercept")
        np.testing.assert_allclose(intercept.se, own[0], **near)
        for name, columns in at.items():
            only = np.zeros_like(T)
            only[:, columns] = T[:, columns]
            np.testing.assert_allclose(parts[name], errors_of(only, V), **near)
            np.testing.assert_allclose(shown[name], own[columns], **near)
            if name in model._specs and isinstance(model._specs[name], RandomEffect):
                report = model.random_effects(name)
                np.testing.assert_allclose(report.table.posterior_se, own[columns], **near)
                np.testing.assert_allclose(tables[name].se_log_relativity, own[columns], **near)
                np.testing.assert_allclose(report.tau_squared, spread[name], rtol=1e-9)
        unseen, without = T.copy(), rows.assign(region=99)
        unseen[:, at["region"]] = 0.0
        error = said_by(lambda: model.predict_link(without, se_fit=True))[0][1]
        expected = np.hypot(errors_of(unseen, V), np.sqrt(spread["region"]))
        np.testing.assert_allclose(error, expected, **near)
        if kind in ("fs", "sz"):
            curve = next(name for name in at if name not in ("x", "region"))
            # Stay inside every level's observed range, outside which an sz curve is held flat.
            grid = np.linspace(0.15, 0.85, 7)
            report = model.factor_smooth(curve, grid=grid)
            asked = pd.DataFrame(
                {"x": report.curves.x, "broker": report.curves.level.astype(int), "region": 0}
            )
            only = np.zeros((len(asked), len(V)))
            only[:, at[curve]] = _independent_design(fitted, asked)[:, at[curve]]
            np.testing.assert_allclose(report.curves.posterior_se, errors_of(only, V), **near)
            listed = {name.split(":")[-1]: value for name, value in spread.items()}
            for name, value in report.variance_components.items():
                np.testing.assert_allclose(value, listed[name], rtol=1e-9)
            # Level EDFs come from the fit inverse and must reconcile with the term EDF before adjustment.
            apart = report.diagnostics.get("level_edf_numerical_reconciliation", 0.0)
            assert abs(apart) < 1e-8
    if kind not in ("few", "fs", "sz"):
        empty = fitted.random_effects("broker").table.posterior_se.iloc[-1]
        np.testing.assert_allclose(empty**2, spread["broker"], rtol=1e-9)

    for model in (fitted, released):
        metrics = model.metrics(X, y)
        np.testing.assert_allclose(metrics.intercept_se, own[0], **near)
        for name, columns in at.items():
            np.testing.assert_allclose(metrics.coefficient_se[name], own[columns], **near)
        table = metrics.summary()
        intercept = next(row for row in table._coef_rows if row.name == "Intercept")
        np.testing.assert_allclose(intercept.se, own[0], **near)
        detail = [row.se for row in table._basis_detail["x"]]
        np.testing.assert_allclose(detail, own[at["x"]], **near)
        if kind not in ("fs", "sz"):
            curve = metrics.feature_se("x", n_points=9)
            only = np.zeros((9, len(V)))
            asked = X.iloc[:9].assign(x=curve["x"])
            only[:, at["x"]] = _independent_design(fitted, asked)[:, at["x"]]
            np.testing.assert_allclose(curve["se_log_relativity"], errors_of(only, V), **near)

    # Passing unit vectors as normal draws recovers a square root of the model-check covariance.
    root = _coefficient_deltas(fitted, _drawn_columns(fitted), len(V), _UnitDraws())
    np.testing.assert_allclose(errors_of(T, root.T @ root), errors_of(T, V), **near)


@pytest.mark.parametrize(
    ("curve", "solve"), [("a season", "gram"), ("a season", "structured"), ("no curve", "gram")]
)
def test_tables_beside_brokers_show_one_fit_and_two_dispersions(curve, solve) -> None:
    """Tables and tests beside mixed fixed and estimated random effects must keep fit EDFs while applying two dispersions.

    ``metrics()`` on a subset of rows reports the training fit's own standard errors and tests,
    matching the full training rows. Checks ``summary()`` and ``metrics()`` (on both training
    and subset rows) for scaled SEs, raw (``phi=1``) SEs, EDFs, unseen-level errors and the
    closed-curve Wood test whose null variance is ``V - phi * B @ S_season @ B``.
    """
    X, y = _book("amount")
    # Restrict each broker to a third of the cycle so the closed curve and brokers share information.
    X = X.assign(x=(X.broker / 40 + X.x / 3) % 1.0, cover=np.array(list("ABCD"))[X.scheme % 4])
    features = {
        "x": Spline(kind="cr", k=8, period=1.0) if curve == "a season" else Numeric(),
        "cover": Categorical(),
        "broker": RandomEffect(lambda_policy=LambdaPolicy.fixed(12.0)),
        "region": RandomEffect(lambda_policy=LambdaPolicy.estimate()),
    }
    model = SuperGLM(family="gamma", features=features, direct_solve=solve).fit_reml(X, y)
    phi, reml = model.result.phi, model.result.phi_likelihood
    at = {name: columns_of(model, name) for name in features}
    design, B = _dense(model, X, power=2.0)
    S = {
        c.group_name: model._reml_lambdas[c.name] * penalty_matrix(c, len(B))
        for c in model._reml_penalties
    }
    V = phi * B + (reml - phi) * B @ S["region"] @ B
    shares = 1.0 - np.diag(B @ sum(S.values()))
    for rows in (slice(1500), slice(None)):
        metrics = model.metrics(X.iloc[rows], y[rows])
        for name, columns in at.items():
            for shown, true in (
                (metrics.coefficient_se[name], V),
                (metrics.coefficient_se_raw[name], B),
            ):
                np.testing.assert_allclose(shown, np.sqrt(np.diag(true))[columns], rtol=1e-7)
        for table in [metrics.summary(), *([model.summary()] if rows == slice(None) else [])]:
            rows_of = {row.name: row for row in table._coef_rows}
            for name in ("broker", "region"):
                np.testing.assert_allclose(rows_of[name].edf, np.sum(shares[at[name]]), rtol=1e-6)
            if curve == "a season":
                season, its, b = (
                    rows_of["x"],
                    np.ix_(at["x"], at["x"]),
                    model.result.beta[at["x"] - 1],
                )
                statistic = b @ np.linalg.solve(V[its], b)
                null = (V - phi * B @ S["x"] @ B)[its]
                left = len(design) - np.sum(shares)
                p = shrunk_tail(statistic, scipy.linalg.eigvalsh(null, V[its]), left)
                np.testing.assert_allclose(season.wald_chi2, statistic, rtol=1e-6)
                np.testing.assert_allclose(season.wald_p, p, rtol=1e-5)
                np.testing.assert_allclose(season.ref_df, np.sum(shares[at["x"]]), rtol=1e-6)
    assert model.random_effects("broker").phi == phi and model.random_effects("region").phi == reml
    raw = model.summary()["standard_errors"]["coefficient_se_raw"]
    np.testing.assert_allclose(raw["region"], np.sqrt(np.diag(B))[at["region"]], rtol=1e-7)
    T = design[:40].copy()
    T[:, at["broker"]] = 0.0
    asked = X.iloc[:40].assign(broker=999)
    error = said_by(lambda: model.predict_link(asked, se_fit=True))[0][1]
    np.testing.assert_allclose(error, np.hypot(errors_of(T, V), np.sqrt(phi / 12.0)), rtol=1e-7)


def test_a_quote_after_the_first_solves_no_levels_again(monkeypatch) -> None:
    """Structured penalty halves must be computed once per fit rather than rebuilt on each prediction call."""
    X, _ = _book("amount")
    model = _fitted("nested", "amount")
    first = model.predict_link(X.iloc[:1], se_fit=True)[1]
    monkeypatch.setattr(NestedSchurFactor, "penalty_halves", None)
    again = model.predict_link(X.iloc[:1], se_fit=True)[1]
    np.testing.assert_allclose(again, first, rtol=1e-12)


def test_a_region_beside_thin_ones_keeps_its_error() -> None:
    """Well-observed ``sz`` levels beside one-row levels must keep positive, accurate deviation standard errors.

    Verifies ``predict(region) - predict(population)`` errors within 1e-3 of an
    independent SVD reference; forming level covariances before subtracting the
    population contrast cancelled to zero at 50 of 1,500 grid points.
    """
    rng = np.random.default_rng(27)
    share = rng.gamma(2.0, size=40)
    region = rng.choice(40, 9000, p=share / share.sum())
    for level in (0, 1):
        region[np.flatnonzero(region == level)[1:]] = 39
    x = rng.uniform(size=9000)
    rng.choice(4, 9000)
    level, slope = rng.normal(0, 0.3, 40), rng.normal(0, 0.5, 40)
    y = rng.poisson(np.exp(-0.5 + np.sin(4 * x) + level[region] + slope[region] * (x - 0.5)))
    X = pd.DataFrame({"x": x, "region": region})
    curves = FactorSmooth("x", group="region", basis="sz", k=6)
    model = SuperGLM(features={"x": Spline(kind="ps", k=8)}, interactions=[curves])
    model.fit_reml(X, y.astype(float))

    grid = np.linspace(0.0, 1.0, 50)
    seen = model.factor_smooth("x:region:sz", grid=grid).curves
    size = np.bincount(region, minlength=40)
    large = seen[size[seen.level.astype(int)] >= 100]
    assert len(large) > 25 * len(grid)
    asked = pd.DataFrame({"x": large.x, "region": large.level.astype(int)})
    moved = design_by_predict(model, asked) - design_by_predict(model, asked.assign(region=99))
    left_open, error = solved(penalised_rows(model, X, _independent_design(model, X)))(moved)
    assert not left_open.any() and np.all(large.posterior_se > 0.0)
    np.testing.assert_allclose(large.posterior_se, error, rtol=1e-3)


@pytest.mark.parametrize("state", ["kept", "released"])
def test_a_model_saved_by_0_45_shows_its_groups_on_both_dispersions(state) -> None:
    """A Gamma random-effect model saved by v0.45.0 must open with two-dispersion errors without refitting.

    Checks both retained-state and released-state saves from
    ``scripts/make_saved_v045_group_spread_fixture.py``: predictions stay unchanged,
    every reader shows the two-dispersion errors, and copies retain their caches.
    """
    with lzma.open(SAVED / "group_spread.pkl.xz", "rb") as handle:
        record = pickle.load(handle)
    X, y, saved = record["frame"], record["y"], record[state]
    model = saved["model"]
    np.testing.assert_allclose(model.predict(X), saved["prediction"], rtol=1e-12)
    design, V, _ = _on_two_dispersions(model, X, y)
    region = next(g for g in model._groups if g.feature_name == "region")
    own, at = np.sqrt(np.diag(V)), slice(region.start + 1, region.end + 1)
    assert np.all(np.abs(own[at] / saved["errors"][region.name] - 1.0) > 0.02)

    def errors(fitted):
        yield fitted.predict_link(X, se_fit=True)[1], errors_of(design, V)
        yield fitted.random_effects("region").table.posterior_se, own[at]
        yield fitted.relativities(with_se=True)["region"].se_log_relativity, own[at]
        yield fitted.summary()["standard_errors"]["coefficient_se"][region.name], own[at]
        yield fitted.metrics(X, y).coefficient_se[region.name], own[at]

    for fitted in (model, copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        for actual, expected in errors(fitted):
            np.testing.assert_allclose(actual, expected, rtol=1e-7)
    twin = copy.deepcopy(model)
    assert twin._summary_cache and "_coef_covariance" in twin.__dict__


def test_rows_far_noisier_than_the_law_are_said_where_a_group_is_read() -> None:
    """``random_effects()`` and ``factor_smooth(basis='fs')`` must warn when row noise overstates an estimated spread.

    Verifies the warning ratio under unit, prior, frequency and zero weights against
    the direct score-dispersion formula, and confirms silence when levels truly differ,
    when extreme values are capped, on clean Gamma data, at a fixed lambda, on counts,
    on short-exposure Tweedie loss costs and on models saved before ``row_noise``.
    """
    with lzma.open(SAVED / "group_spread.pkl.xz", "rb") as handle:
        record = pickle.load(handle)
    X, amounts, rng = record["frame"], record["y"] ** 1.5, np.random.default_rng(3)
    dealt, again = (
        X.assign(region=np.random.default_rng(seed).permutation(X["region"])) for seed in (4, 5)
    )
    ages = {"age": Spline(kind="ps", k=6)}

    def fit(y, family="gamma", weights=None, X=dealt, ages=ages, policy=None, **settings):
        features = {**ages, "region": RandomEffect(lambda_policy=policy)}
        model = SuperGLM(family=family, features=features, **settings)
        return model.fit_reml(X, y, sample_weight=weights)

    def said(model, reader="random_effects", name="region"):
        found = said_by(lambda: getattr(model, reader)(name))[1]
        return [str(warning) for warning in found if "times as much" in str(warning)]

    def told(model, X, weights, each):
        off = (amounts / model.predict(X) - 1.0) ** 2
        times = each @ off / np.sum(weights) / model.result.phi_likelihood
        (message,) = said(model)
        return f"'region': the rows vary {times:.1f} times" in message

    heavy, ones = fit(amounts), np.ones(len(X))
    assert told(heavy, dealt, ones, ones)
    weights = rng.integers(1, 5, len(X)).astype(float)
    assert told(fit(amounts, weights=weights), dealt, weights, weights**2)
    copies = fit(amounts, weights=weights, X=again, weight_semantics="frequency")
    assert told(copies, again, weights, weights)
    curves = [FactorSmooth("age", group="region", basis="fs", k=5)]
    by_region = SuperGLM(family="gamma", features=ages, interactions=curves).fit_reml(X, amounts)
    (of_curves,) = said(by_region, "factor_smooth", "age:region:fs")
    assert "less than half" in said(heavy)[0] and "less than half" not in of_curves
    seen = np.where(np.arange(len(X)) == 7, 0.0, 1.0)
    without, far = (fit(np.where(seen, amounts, y), weights=seen) for y in (amounts, 1e300))
    assert said(without) == said(far) != []

    exposure = np.where(rng.random(len(X)) < 0.04, 0.002, 1.0)
    claims = np.where(exposure < 1.0, rng.random(len(X)) < 0.3, rng.poisson(0.5, len(X)))
    cost = claims * rng.gamma(2.0, 0.5, len(X)) / exposure
    loss, old = fit(cost, families.tweedie(p=1.6), exposure), pickle.loads(pickle.dumps(heavy))
    assert loss.result.phi > 2.0 * loss.result.phi_likelihood
    del old._fit_stats.__dict__["row_noise"]
    uneven = np.where(np.arange(len(X)) % 10 == 0, 50.0, 1.0)
    chance = np.exp(7 + 0.01 * X.age) * np.random.default_rng(48).gamma(2.0, 0.5, len(X))
    silent = {
        "regions that differ": fit(amounts, X=X),
        "a cap": fit(np.minimum(amounts, np.quantile(amounts, 0.9))),
        "the right law": fit(chance, X=X, ages={}),
        "a stated constant": fit(record["y"], weights=uneven, policy=LambdaPolicy.fixed(20)),
        "counts": fit(3.0 * rng.poisson(0.5, len(X)), "poisson"),
        "a loss cost": loss,
        "saved before": old,
    }
    assert {name: said(model) for name, model in silent.items()} == dict.fromkeys(silent, [])
