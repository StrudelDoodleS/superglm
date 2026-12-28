"""Tests for penalised robust covariances by row and by cluster beside grouped terms.

Verifies the by-row penalty contribution and the clustered information-share rule
``W [sum s_j s_j' + phi (sum A_j W A_j' + T - sum T_j T^+ T_j)] W + V - phi W``
against direct dense linear algebra and exact linear-model expectations over a
square root of the response covariance.
"""

from __future__ import annotations

import lzma
import pickle
import tracemalloc
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import scipy.stats

from superglm import (
    Categorical,
    FactorSmooth,
    LambdaPolicy,
    Numeric,
    RandomEffect,
    Spline,
    SuperGLM,
)

from ._prediction_reference import (
    columns_of,
    design_by_predict,
    errors_of,
    penalty_matrix,
    said_by,
)
from .test_group_errors import _LAWS, SAVED, _book, _fitted
from .test_prediction_errors import _independent_design

held = LambdaPolicy.fixed


def _asked(model, clusters):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return model.sandwich_covariance(clusters).covariance


def _same(shown, true, atol):
    size = np.sqrt(np.outer(np.diag(true), np.diag(true)))
    np.testing.assert_allclose(shown / size, true / size, atol=atol)


def _terms(model):
    return {**model._specs, **model._interaction_specs}


def _pulls(model, X, stated):
    """Build penalty square-root rows ``R`` (``R' R = S``), level ownership, row indicators and dispersions.

    Ordinary smooths act as one level across all rows (or one factor level's rows),
    and the last ``sz`` level is minus the sum of the others.
    """
    rows, of, at_level, phi = [], [], [], []
    for group in model._groups:
        spec = _terms(model)[group.feature_name]
        its = isinstance(spec, RandomEffect | FactorSmooth)
        name = spec.group if isinstance(spec, FactorSmooth) else group.feature_name
        here, held = np.ones((len(X), 1)), group.subgroup_type == "level"
        if its:
            here = X[name].to_numpy()[:, None] == np.asarray(spec._levels)
        if isinstance(spec, FactorSmooth):  # Select curved levels or curveless-level columns.
            here = here[:, list(spec._level_columns) if held else spec._curved]
        elif group.name.endswith("]"):  # Factor-by-spline level group such as ``x:region[3]``.
            here = X["region"].astype(str).to_numpy()[:, None] == group.name[-2]
        first = sum(block.shape[1] for block in at_level)
        for component in (c for c in model._reml_penalties if c.group_name == group.name):
            at = np.arange(component.group_sl.start, component.group_sl.stop) + 1
            if component.penalty_kind == "identity" or held:
                root, level = np.eye(len(at)), np.arange(len(at)) // (len(at) // here.shape[1])
            else:
                values, vectors = np.linalg.eigh(np.asarray(component.omega_ssp))
                kept = values > 1e-10 * values[-1]
                half = np.sqrt(values[kept, None]) * vectors[:, kept].T
                across = np.eye(len(at) // len(vectors))
                if component.penalty_kind == "sum_to_zero":
                    across = np.vstack([across, -np.ones(len(across))])
                root, level = np.kron(across, half), np.repeat(np.arange(len(across)), len(half))
            full = np.zeros((len(root), len(model.result.beta) + 1))
            full[:, at] = np.sqrt(model._reml_lambdas[component.name]) * root
            rows, of = [*rows, full], [*of, first + level]
        searched = its and name not in stated and not held
        own = model.result.phi_likelihood if searched else model.result.phi
        at_level, phi = [*at_level, here], [*phi, np.full(here.shape[1], own)]
    return (
        np.vstack(rows),
        np.concatenate(of),
        np.hstack(at_level).astype(float),
        np.concatenate(phi),
    )


def _robust(model, X, y, power, *, stated=(), design=None):
    """Return the dense design and a cluster-to-covariance evaluator for a log-link model with ``V(mu) = mu**power``.

    Passing ``None`` (or a model without grouped terms) evaluates the centred
    observed-bread sandwich ``B (sum g g' + sum l_c S_c) B``.
    """
    design = _independent_design(model, X) if design is None else design
    mean, phi = model.predict(X), model.result.phi
    b = np.r_[model.result.intercept, model.result.beta]
    score, fisher = (y - mean) * mean ** (1.0 - power), mean ** (2.0 - power)
    F = (design.T * fisher) @ design
    R, of, at_level, its_phi = _pulls(model, X, stated)
    S, spread = R.T @ R, (its_phi[of, None] * R).T @ R
    bread = np.linalg.inv((design.T * (fisher + (power - 1.0) * score)) @ design + S)
    own = np.linalg.inv(F + S)
    own = own @ (phi * F + spread) @ own
    # Rescale penalties against row noise and take one Fisher working step towards that mode.
    R = np.sqrt(phi / its_phi[of, None]) * R
    T = R.T @ R
    W = np.linalg.inv(F + T)
    step = W @ (score @ design - T @ b)
    after = (score - fisher * (design @ step))[:, None] * design
    apart = R @ np.linalg.pinv(T, rcond=1e-11, hermitian=True) @ R.T
    information = fisher[:, None] * at_level
    information = information / np.where(np.any(at_level, axis=0), information.sum(axis=0), 1.0)
    groups = [isinstance(spec, RandomEffect | FactorSmooth) for spec in _terms(model).values()]

    def by(clusters):
        if clusters is None or not any(groups):
            G = score[:, None] * design
            G = G if clusters is None else (np.unique(clusters)[:, None] == clusters) @ G
            G = G - G.mean(axis=0)
            return bread @ (G.T @ G + spread) @ bread
        each = [clusters == cluster for cluster in np.unique(clusters)]
        shares = np.array([information[its].sum(axis=0) for its in each])
        middle = phi * (T - R.T @ (apart * (shares.T @ shares)[np.ix_(of, of)]) @ R)
        for its, share in zip(each, shares, strict=True):
            on = share[of] > 0.0
            pulls = share[of[on], None] * R[on]
            A = (design[its].T * fisher[its]) @ design[its] + pulls.T @ R[on]
            s = after[its].sum(axis=0) - pulls.T @ (R[on] @ (b + step))
            t = np.ix_(*[np.flatnonzero(A.any(axis=0))] * 2)
            middle += np.outer(s, s)
            middle[t] += phi * A[t] @ W[t] @ A[t].T
        return W @ middle @ W + own - phi * W

    return design, by


def _areas(X, elsewhere):
    """Assign each row to one of ten areas, moving a fraction ``elsewhere`` off its broker's home area."""
    rng, home = np.random.default_rng(3), X.broker.to_numpy() % 10
    return np.where(rng.random(len(X)) < elsewhere, rng.integers(0, 10, len(X)), home)


@pytest.mark.parametrize(
    ("kind", "law", "stated"),
    [
        ("few", "amount", None),
        ("alone", "count", None),
        ("alone", "loss", None),
        ("nested", "amount", None),
        ("fs", "amount", None),
        ("sz", "amount", None),
        ("alone", "amount", 12.0),
    ],
)
def test_a_robust_covariance_is_its_dense_formula(monkeypatch, kind, law, stated) -> None:
    """Every entry of the robust covariance must match the dense formula across families, groupings and cluster layouts.

    Tests unclustered, mixed-area, broker-level, covariate-split and mixed-size
    policy clusters with small chunk sizes to catch dropped rule terms, missing
    penalties, wrong dispersions or truncated chunk boundaries.
    """
    monkeypatch.setattr("superglm.inference.sandwich._MAX_CHUNK_ROWS", 61)
    X, y = _book(law)
    model = _fitted(kind, law, stated)
    by = _robust(model, X, y, _LAWS[law][1], stated=() if stated is None else ("broker",))[1]
    _same(_asked(model, None), by(None), atol=1e-8)
    policies = np.minimum(np.arange(len(X)) // 3, 300)
    for clusters in (_areas(X, 0.1), X.broker.to_numpy(), X.x.to_numpy() > 0.5, policies):
        _same(_asked(model, clusters), by(clusters), atol=1e-6)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("law", ["count", "loss"])
def test_a_broker_without_a_curve_is_a_level_of_its_term(law, discrete) -> None:
    """Sparse brokers without a curve would get wrong robust standard errors or be double-counted in cluster messages if curveless level blocks were misread."""
    X, y = _book(law)
    X, y = X.assign(x=np.round(X.x, 2)), y.copy()
    for broker in range(6):
        its = np.flatnonzero(X.broker == broker)
        y[its[broker % 3 :]] = 0.0
    model = SuperGLM(
        family=_LAWS[law][0],
        features={"x": Spline(kind="ps", k=8), "region": RandomEffect()},
        interactions=[FactorSmooth("x", group="broker", basis="sz", k=6)],
        discrete=discrete,
    )
    said_by(lambda: model.fit_reml(X, y))
    assert model._interaction_specs["x:broker:sz"]._level_columns == tuple(range(6))
    by = _robust(model, X, y, _LAWS[law][1])[1]
    _same(_asked(model, None), by(None), atol=1e-8)
    for clusters in (_areas(X, 0.1), X.broker.to_numpy(), np.arange(len(X)) // 3):
        _same(_asked(model, clusters), by(clusters), atol=1e-6)
    alone = said_by(lambda: model.sandwich_covariance(X.broker))[0].message
    assert "40 of the 40 levels of 'x:broker:sz'" in alone and alone.count("x:broker:sz") == 1


@pytest.mark.parametrize("pair", ["a trend that varies", "a surface", "a curve a region"])
def test_a_pair_beside_brokers_is_pulled_on_the_noise_s_dispersion(pair) -> None:
    """Non-group interaction penalties beside a random effect must use Pearson's dispersion while brokers use REML's.

    Checks varying slopes, tensor surfaces and factor-by-spline curves across model,
    by-row and clustered prediction and step errors, catching wrong dispersion
    pairing, dropped second penalties or misattributed cluster shares.
    """
    X, y = _book("amount")
    X = X.assign(year=2018.0 + X.scheme % 4 + X.region / 6)
    features = {"x": Spline(kind="cr", k=6), "broker": RandomEffect(), "year": Numeric()}
    other = "year"
    if pair == "a surface":
        features["year"] = Spline(kind="cr", k=5)
    elif pair == "a curve a region":
        features["region"], other = Categorical(), "region"
    model = SuperGLM(family="gamma", features=features, interactions=[("x", other)])
    model.fit_reml(X, y)
    by = _robust(model, X, y, 2.0, design=design_by_predict(model, X))[1]
    rows, before = X.iloc[:60], X.iloc[:60].assign(year=2018.0)
    T = design_by_predict(model, rows)
    step, one = T - design_by_predict(model, before), np.zeros(len(X))
    for clusters in (one, None, _areas(X, 0.1)):
        asked = None if clusters is one else said_by(lambda: model.sandwich_covariance(clusters))[0]
        V, settings = by(clusters), {"se_fit": True, "covariance": asked}
        shown = model.predict_link(rows, **settings)[1]
        np.testing.assert_allclose(shown, errors_of(T, V), rtol=1e-6)
        shown = model.predict_link(rows, reference=before, **settings)[1]
        np.testing.assert_allclose(shown, errors_of(step, V), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(("kind", "law"), [("alone", "loss"), ("fs", "amount")])
def test_every_reader_shows_one_robust_error(kind, law) -> None:
    """Every reader passed a clustered ``covariance=`` must report standard errors from one shared matrix.

    Checks predictions, differences, intervals, term contributions, unseen levels,
    relativity tables and ``summary()`` against ``_robust``.
    """
    X, y = _book(law)
    model, power, clusters = _fitted(kind, law), _LAWS[law][1], _areas(X, 0.02)
    robust = said_by(lambda: model.sandwich_covariance(clusters))[0]
    design, by = _robust(model, X, y, power)
    V = by(clusters)
    rows, other = X.iloc[:40], X.iloc[40:80].set_index(X.index[:40])
    T, own, near = design[:40], np.sqrt(np.diag(V)), {"rtol": 1e-6, "atol": 1e-8}

    def quoted(asked, **settings):
        return model.predict_link(asked, se_fit=True, covariance=robust, **settings)[1]

    np.testing.assert_allclose(quoted(rows), errors_of(T, V), **near)
    moved = errors_of(T - design[40:80], V)
    np.testing.assert_allclose(quoted(rows, reference=other), moved, **near)
    band = model.mean_interval(rows, covariance=robust)
    half = np.log(band["mean_upper"] / band["mean_lower"]) / 2 / scipy.stats.norm.ppf(0.975)
    np.testing.assert_allclose(half, errors_of(T, V), **near)
    parts = model.term_contributions(rows, reference=None, se_fit=True, covariance=robust)[1]
    shown = model.summary(covariance=robust)["standard_errors"]["coefficient_se"]
    tables = model.relativities(with_se=True, covariance=robust)
    unseen = T.copy()
    for group in model._groups:
        name, columns = group.feature_name, np.arange(group.start, group.end) + 1
        only = np.zeros_like(T)
        only[:, columns] = T[:, columns]
        np.testing.assert_allclose(parts[name], errors_of(only, V), **near)
        np.testing.assert_allclose(shown[name], own[columns], **near)
        if isinstance(model._specs.get(name), RandomEffect):
            np.testing.assert_allclose(tables[name].se_log_relativity, own[columns], **near)
        if name == "region":
            unseen[:, columns] = 0.0
    error = said_by(lambda: quoted(rows.assign(region=99)))[0]
    spread = model.random_effects("region").tau_squared
    np.testing.assert_allclose(error, np.hypot(errors_of(unseen, V), np.sqrt(spread)), **near)


def test_a_robust_covariance_of_0_45_says_so_and_is_refused_for_a_quote() -> None:
    """A v0.45.0 penalised sandwich covariance must warn of its age in ``summary()`` and fail on grouped prediction errors.

    Checks the saved fixture from ``scripts/make_saved_v045_group_spread_fixture.py``,
    confirms a recomputed covariance works and round-trips cleanly, and verifies that
    unpenalised or unavailable older covariances keep their original messages.
    """
    with lzma.open(SAVED / "group_spread.pkl.xz", "rb") as handle:
        record = pickle.load(handle)
    X, y, model, old = record["frame"], record["y"], record["kept"]["model"], record["robust"]
    report = model.summary(covariance=old)
    assert "0.45" in old.message and old.message in str(report)
    region = next(group for group in model._groups if group.feature_name == "region")
    at = slice(region.start + 1, region.end + 1)
    shown = report["standard_errors"]["coefficient_se"][region.name]
    np.testing.assert_allclose(shown, np.sqrt(np.diag(old.covariance))[at], rtol=1e-12)
    with pytest.raises(ValueError, match=r"region.*sandwich_covariance\("):
        model.predict_link(X, se_fit=True, covariance=old)
    design, by = _robust(model, X, y, 2.0)
    V = by(None)
    fresh = model.sandwich_covariance()
    for now in (fresh, pickle.loads(pickle.dumps(fresh))):
        error = model.predict_link(X, se_fit=True, covariance=now)[1]
        np.testing.assert_allclose(error, errors_of(design, V), rtol=1e-7)
        assert now.message is None
    state = {name: value for name, value in vars(fresh).items() if name != "with_priors"}
    for others in ({"penalized": False}, {"status": "unavailable", "message": "why"}):
        opened = object.__new__(type(fresh))
        opened.__setstate__({**state, **others})
        assert opened.message == others.get("message")


def _expected(fitted, spread, layouts):
    """Compute the exact expectation of clustered covariances for a fixed-lambda Gaussian fit under variance ``spread``.

    Because the covariance is a constant plus a quadratic form in ``y``, averaging over
    the ``n`` columns of a Cholesky factor of ``n * spread`` evaluates its expectation directly.
    """
    total = dict.fromkeys(layouts, 0.0)
    for column in np.linalg.cholesky(len(spread) * spread).T:
        model = fitted(column)
        for name, labels in layouts.items():
            total[name] = total[name] + _asked(model, labels) / len(spread)
    return total


@pytest.mark.parametrize("noisier", [3.0, 20.0])
def test_a_clustered_covariance_is_right_on_average_whatever_the_clusters(noisier) -> None:
    """Under a correctly specified linear model, the clustered covariance must match the model covariance in expectation.

    Checks five cluster layouts and two dispersion ratios (3 and 20) across crossed,
    nested, collapsed and factor-smooth terms with unequal weights without referencing
    the clustered-rule formula.
    """
    rng = np.random.default_rng(1)
    broker = rng.permutation(np.repeat(np.arange(7), [2, 4, 6, 8, 10, 14, 16]))
    n = len(broker)
    X = pd.DataFrame({"broker": broker, "firm": broker // 3, "age": rng.uniform(size=n)})
    X["make"], X["region"], X["agent"] = (rng.integers(0, levels, n) for levels in (4, 3, 5))
    X["cover"] = np.where(np.isin(broker, (1, 4, 5)), "full", "basic")
    weights = rng.choice([0.5, 1.0, 2.0], n)
    layouts = {
        "a broker an area": broker % 5,
        "one policy in five elsewhere": np.where(
            rng.random(n) < 0.2, rng.integers(0, 5, n), broker % 5
        ),
        "half the ages in each": X.age.to_numpy() > 0.5,
        "pairs of policies": rng.permutation(n) // 2,
        "by agent": X.agent.to_numpy(),
    }

    def fitted(y):
        features = {"age": Spline(kind="ps", k=6, lambda_policy=held(0.5)), "cover": Categorical()}
        pulls = {"firm": 4.0, "broker": 3.0, "make": 6.0, "agent": 1e7}
        features |= {name: RandomEffect(lambda_policy=held(pull)) for name, pull in pulls.items()}
        curves = [FactorSmooth("age", group="region", basis="fs", k=5, lambda_policy=held(2.0))]
        model = SuperGLM(family="gaussian", features=features, interactions=curves)
        model = model.fit_reml(X, y, sample_weight=weights)
        # Set known dispersions (noise 1, group spread 1 / noisier) as though REML estimated them.
        for name in ("_result", "_solver_result"):
            known = replace(getattr(model, name), phi=1.0, phi_likelihood=1.0 / noisier)
            setattr(model, name, known)
        for component in model._reml_penalties:
            if component.group_name != "age":
                component.lambda_policy = None
        return model

    model = fitted(rng.normal(size=n))
    design = _independent_design(model, X)
    S = np.array(
        [
            model._reml_lambdas[c.name] * penalty_matrix(c, design.shape[1])
            for c in model._reml_penalties
        ]
    )
    own = [1.0 if c.group_name == "age" else 1.0 / noisier for c in model._reml_penalties]
    F = (design.T * weights) @ design
    B = np.linalg.inv(F + S.sum(axis=0))
    truth = B @ (F + np.tensordot(own, S, 1)) @ B
    effects = np.linalg.pinv(np.tensordot(np.reciprocal(own), S, 1), rcond=1e-12, hermitian=True)
    spread = np.diag(1.0 / weights) + design @ effects @ design.T
    average = np.zeros((2, design.shape[1]))
    average[0], average[1, columns_of(model, "broker")] = design.mean(axis=0), 1.0 / 7.0
    for shown in _expected(fitted, spread, layouts).values():
        _same(shown, truth, atol=1e-5)
        np.testing.assert_allclose(errors_of(average, shown), errors_of(average, truth), rtol=1e-5)


def test_a_slope_between_clusters_reads_what_the_clusters_show() -> None:
    """A cluster-level slope beside brokers must reflect an unmodelled cluster shock across wide and near-zero spreads.

    Checks that area-clustered standard errors stay within 5% of the true sampling
    error across three penalty strengths (1, 10 and 1,000), while at the strongest
    penalty the model-based error falls below 35% of truth.
    """
    area, weights = np.repeat(np.arange(30), 2), np.full(60, 20.0)
    X = pd.DataFrame({"coast": (area % 2).astype(float), "broker": np.arange(60)})
    shock = 0.2 * (area[:, None] == area)
    for pull in (1.0, 10.0, 1000.0):

        def fitted(y, pull=pull):
            features = {"coast": Numeric(), "broker": RandomEffect(lambda_policy=held(pull))}
            model = SuperGLM(family="gaussian", features=features)
            return model.fit_reml(X, y, sample_weight=weights)

        spread = np.diag(1.0 / weights + 1.0 / pull) + shock
        design = _independent_design(fitted(np.arange(60.0) % 7), X)
        pulls = np.diag(np.r_[0.0, 0.0, np.full(60, pull)])
        B = np.linalg.inv((design.T * weights) @ design + pulls)
        truth = (B @ (design.T * weights) @ spread @ (weights[:, None] * design) @ B)[1, 1]
        shown = _expected(fitted, spread, {"by area": area})["by area"][1, 1]
        assert 0.95 < np.sqrt(shown / truth) < 1.05
    assert np.sqrt(B[1, 1] / truth) < 0.35


@pytest.mark.parametrize("law", ["amount", "loss", "count"])
def test_one_cluster_of_all_the_rows_shows_the_models_own_errors(law) -> None:
    """Placing virtually all rows in one cluster must reproduce the model's own standard errors across every family.

    Checks coefficient SEs, prediction SEs and difference SEs against ``summary()``
    and ``predict_link()`` with one row carrying weight ``1e-9`` as the second cluster.
    """
    X, y = (part[:1500] for part in _book(law))
    features = {"x": Spline(kind="ps", k=6)}
    features |= {name: RandomEffect() for name in ("broker", "scheme")}
    curves = [FactorSmooth("x", group="region", basis="fs", k=5)]
    weights = np.where(np.arange(len(X)) == 7, 1e-9, 1.0)
    model = SuperGLM(family=_LAWS[law][0], features=features, interactions=curves)
    model.fit_reml(X, y, sample_weight=weights)
    V, T = _asked(model, weights < 1.0), _independent_design(model, X.iloc[:300])
    table, errors = model.summary()["standard_errors"]["coefficient_se"], np.sqrt(np.diag(V))
    for name, shown in table.items():
        np.testing.assert_allclose(errors[columns_of(model, name)], shown, rtol=1e-6)
    own = model.predict_link(X.iloc[:300], se_fit=True)[1]
    np.testing.assert_allclose(errors_of(T, V), own, rtol=1e-6)
    moved = model.predict_link(X.iloc[:300], reference=dict(X.iloc[4]), se_fit=True)[1]
    np.testing.assert_allclose(errors_of(T - T[4], V), moved, rtol=1e-6, atol=1e-8)


def _firms(claims):
    """Generate ten two-broker firms and return a helper fitting and clustering subsets by area."""
    rng = np.random.default_rng(2)
    broker = np.repeat(np.arange(20), claims)
    X = pd.DataFrame({"firm": broker // 2, "broker": broker})
    y = rng.gamma(2.0, np.exp(rng.normal(0, 0.4, 10)[X.firm] + rng.normal(0, 0.3, 20)[broker]))
    n = len(X)

    def shown(at=slice(None), weights=np.ones(n), areas=broker):
        effects = {name: RandomEffect(lambda_policy=held(4.0)) for name in X}
        rows, model = X.iloc[at].reset_index(drop=True), SuperGLM(family="gamma", features=effects)
        return _asked(model.fit_reml(rows, y[at], sample_weight=weights[at]), areas[at])

    return broker, shown


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("change", "atol"),
    [("labels renamed", 1e-6), ("rows shuffled", 1e-6), ("a weight up 8 in a million", 1e-4)],
)
def test_no_error_turns_on_a_name_an_order_or_a_last_digit(change, atol) -> None:
    """Pins invariance of clustered errors to cluster names, row order and a weight moved by 8 in a million.

    Assigning a level's whole pull to whichever cluster holds most of it, with ties
    broken by cluster name, would shift standard errors under each of these changes.
    """
    broker, shown = _firms(4)
    at = np.arange(len(broker))
    changed = {
        "labels renamed": {"areas": np.array([f"area {19 - i:02d}" for i in broker])},
        "rows shuffled": {"at": np.random.default_rng(3).permutation(at)},
        "a weight up 8 in a million": {"weights": np.where(at == 5, 1.0 + 8e-6, 1.0)},
    }[change]
    _same(shown(**changed), shown(), atol=atol)


def test_a_few_policies_written_elsewhere_move_no_error_far() -> None:
    """Moving 1% of a broker's rows to another cluster must change every standard error smoothly (within 10%).

    An all-or-nothing containment rule jumped by 14% to 33% on the same perturbation.
    """
    broker, shown = _firms(100)
    elsewhere = np.where(np.arange(len(broker)) % 200 == 5, broker + 1, broker)
    first, moved = np.sqrt(np.diag(shown())), np.sqrt(np.diag(shown(areas=elsewhere)))
    assert np.all(np.abs(moved / first - 1.0) < 0.1)


def test_a_broker_of_two_claims_has_an_error_whatever_the_curvature() -> None:
    """A thin identity-link Gamma broker with negative observed curvature must keep a positive, accurate clustered error.

    Observed-information bread yielded a negative variance (-0.06) for this two-row
    broker; expected information keeps the matrix positive definite and within 5% of model SE.
    """
    rng = np.random.default_rng(42)
    broker = np.r_[np.repeat(np.arange(20), 100), 20, 20]
    centres = np.linspace(0.65, 1.35, 20)
    amounts = [c * np.r_[30.0, 70.0 * rng.dirichlet(np.full(99, 12.0))] for c in centres]
    y, X = np.r_[np.concatenate(amounts), 0.1, 0.1], pd.DataFrame({"broker": broker})
    model = SuperGLM(family="gamma", link="identity", features={"broker": RandomEffect()})
    model.fit_reml(X, y)
    mean = model.predict(X.tail(1))[0]
    assert np.sum(2.0 * y[-2:] - mean) + model._reml_lambdas["broker"] * mean**3 > 0.0 > 0.2 - mean
    V = _asked(model, broker)
    own = said_by(lambda: model.random_effects("broker"))[0].table.posterior_se.iloc[-1]
    np.testing.assert_allclose(np.sqrt(V[-1, -1]), own, rtol=0.05)
    assert np.linalg.eigvalsh(V)[0] > 0.0


def _message_book():
    """Generate 2,000 Gamma responses across 20 brokers and five regions for cluster-note tests."""
    rng = np.random.default_rng(4)
    broker, region = np.arange(2000) % 20, np.array(list("ABCDE"))[rng.integers(0, 5, 2000)]
    X = pd.DataFrame({"x": rng.uniform(size=2000), "broker": broker, "region": region})
    return X, rng.gamma(2.0, np.exp(0.3 * X.x + rng.normal(0, 0.3, 20)[broker]) / 2.0)


@pytest.mark.parametrize("region", ["factor", "sz", "curves by factor"])
def test_a_covariance_says_which_levels_its_clusters_cannot_see(region) -> None:
    """Beside a random effect, ``message`` and ``summary()`` must report levels concentrated in one or two clusters without warning.

    Verifies that single-cluster and 30/70 two-cluster levels are counted while even
    50/50 splits, three-way splits and empty declared levels are excluded, and that a
    clustered factor beside brokers matches the model's own error within 5%.
    """
    X, y = _message_book()
    features = {"x": Spline(kind="ps", k=6), "broker": RandomEffect(levels=list(range(21)))}
    curves = []
    if region == "factor":
        features["region"], name = Categorical(), "region"
    elif region == "sz":
        curves, name = [FactorSmooth("x", group="region", basis="sz", k=5)], "x:region:sz"
    else:
        features["region"], curves, name = Categorical(), [("x", "region")], "x:region"
    model = SuperGLM(family="gamma", features=features, interactions=curves).fit_reml(X, y)

    def asked(cluster):
        covariance, said = said_by(lambda: model.sandwich_covariance(cluster))
        note = str(model.summary(covariance=covariance))
        assert not said and (covariance.message is None or note.count(covariance.message) == 1)
        return covariance

    message = asked(X.broker).message
    assert "20 of the 20 levels of 'broker'" in message and name not in message
    nth, kind = np.arange(len(X)) // 20, X.broker.to_numpy() % 4
    split = np.select([kind == 0, kind == 1, kind == 2], [0 * nth, nth % 10 < 3, nth % 2], nth % 3)
    message = asked(100 * X.broker.to_numpy() + split).message
    assert "10 of the 20 levels of 'broker'" in message
    by_region = asked(X.region)
    assert f"5 of the 5 levels of '{name}'" in by_region.message
    assert "'broker'" not in by_region.message
    assert asked(np.arange(len(X)) // 2).message is None
    if region == "factor":
        own = model.summary()["standard_errors"]["coefficient_se"]["region"]
        np.testing.assert_allclose(by_region.se[columns_of(model, "region")], own, rtol=0.05)


def test_without_groups_a_covariance_warns_whose_errors_are_too_small() -> None:
    """Without grouped terms, clustering by a factor must emit one warning naming affected terms and (when base-level) the intercept.

    Confirms the warning matches ``robust.message``, mentions the intercept only when
    the base level sits in one or two clusters, and matches the dense clustered formula
    ``B (sum g g' + phi S) B``.
    """
    X, y = _message_book()
    X = X.assign(kind=np.array(list("KLM"))[np.arange(len(X)) % 7 % 3])
    features = {"x": Spline(kind="ps", k=6), "region": Categorical(base="A"), "kind": Categorical()}
    model = SuperGLM(family="gamma", features=features, interactions=[("region", "kind")])
    model.fit_reml(X, y)
    by = _robust(model, X, y, 2.0, design=design_by_predict(model, X))[1]
    own = model.summary()["standard_errors"]["coefficient_se"]["region"]
    policies = np.array([f"policy {i // 2}" for i in range(len(X))])
    for clusters, count in ((X.region, 5), (np.where(X.region == "A", policies, X.region), 4)):
        robust, said = said_by(lambda clusters=clusters: model.sandwich_covariance(clusters))
        assert [str(warning) for warning in said] == [robust.message]
        assert f"{count} of the 5 levels of 'region'" in robust.message
        assert "8 of the 8 levels of 'region:kind'" in robust.message
        assert ("intercept" in robust.message) == (count == 5)
        _same(robust.covariance, by(np.asarray(clusters)), atol=1e-6)
        if count == 5:
            assert np.all(robust.se[columns_of(model, "region")] < 0.1 * own)


def test_a_clustered_covariance_stays_within_its_memory(monkeypatch) -> None:
    """Clustered covariance beside grouped terms must stay inside its reported peak memory budget and honour ``max_memory``.

    Tests both large-cluster and small-cluster paths against ``tracemalloc`` peak
    allocations and verifies that one byte below the minimum workspace budget returns
    ``workspace_budget_exceeded``.
    """
    monkeypatch.setattr("superglm.inference.sandwich._MAX_CHUNK_ROWS", 30)
    rng = np.random.default_rng(6)
    broker, make = np.arange(1500) % 300, rng.integers(0, 12, 1500)
    X = pd.DataFrame({"broker": broker, "make": make, "x": rng.uniform(size=1500)})
    y = rng.gamma(2.0, np.exp(rng.normal(0, 0.4, 300)[broker] + rng.normal(0, 0.3, 12)[make]))
    features = {"broker": RandomEffect(), "make": RandomEffect(), "x": Spline(kind="ps", k=40)}
    model = SuperGLM(family="gamma", features=features, direct_solve="gram").fit_reml(X, y)

    def asked(clusters, **budget):
        return said_by(lambda: model.sandwich_covariance(clusters, **budget))[0]

    for clusters in (rng.permutation(np.arange(1500) // 300 % 2), np.arange(1500) // 2):
        free = asked(clusters)
        tracemalloc.start()
        try:
            asked(clusters)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        counted = free.telemetry.peak_bytes
        assert peak <= counted + 200 * len(X)
        least = counted - 29 * 48 * len(free.se)
        np.testing.assert_allclose(asked(clusters, max_memory=least).se, free.se, rtol=1e-10)
        refused = asked(clusters, max_memory=least - 1)
        assert refused.unavailable_reason == "workspace_budget_exceeded"


def test_a_level_without_rows_reads_its_spread_and_a_smoothing_of_zero_is_a_factor() -> None:
    """An empty declared level must read ``sqrt(tau_squared)`` robustly, and ``LambdaPolicy.off()`` must match model errors when clustered by level."""
    X, y = _message_book()
    levels = list(range(21))
    model = SuperGLM(family="gamma", features={"broker": RandomEffect(levels=levels)}).fit_reml(
        X, y
    )
    spread = model.random_effects("broker").tau_squared
    for clusters in (None, X.broker // 2):
        np.testing.assert_allclose(_asked(model, clusters)[21, 21], spread, rtol=1e-9)
    features = {"z": Numeric(), "broker": RandomEffect(lambda_policy=LambdaPolicy.off())}
    X = X.assign(z=X.x)
    free = SuperGLM(family="gamma", features=features).fit_reml(X, y)
    asked = said_by(lambda: free.sandwich_covariance(X.broker))[0]
    own, shown = (
        free.predict_link(X.iloc[:40], se_fit=True, covariance=which)[1] for which in (None, asked)
    )
    np.testing.assert_allclose(shown, own, rtol=0.05)
