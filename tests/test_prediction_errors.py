"""Tests for ``SuperGLM`` prediction standard errors, term contributions, row differences, and mean intervals.

Independent references form dense designs from unit coefficients and dense covariances
directly from the working problem and penalty square roots.
"""

from __future__ import annotations

import copy
import dataclasses
import pickle
from functools import cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.linalg
import scipy.sparse
import scipy.stats

from superglm import (
    Categorical,
    Constraint,
    FactorSmooth,
    NonEstimablePredictionWarning,
    Numeric,
    OrderedCategorical,
    Polynomial,
    RandomEffect,
    Spline,
    SuperGLM,
)
from superglm.distributional import prediction_design

from ._prediction_reference import (
    columns_of,
    dense_covariance,
    design_by_predict,
    errors_of,
    penalised_rows,
    said_by,
)


def _independent_design(model, X):
    """Build the public design matrix (intercept first) directly from level indicators and term bases."""
    blocks = [np.ones((len(X), 1))]
    for group in model._groups:
        name = group.feature_name
        if name in model._interaction_specs:
            spec = model._interaction_specs[name]
            levels = np.asarray(spec._levels)
            codes = (X[spec.group].to_numpy()[:, None] == levels).astype(float)
            if group.subgroup_type == "level":
                blocks.append(codes[:, list(spec._level_columns)])
                continue
            codes = codes[:, spec._curved]
            if spec.basis == "sz":
                codes = codes[:, :-1] - codes[:, [-1]]
            basis = spec.marginal_basis(X[spec.variable].to_numpy())
            blocks.append((codes[:, :, None] * basis[:, None, :]).reshape(len(X), -1))
        elif isinstance(model._specs[name], RandomEffect):
            levels = np.asarray(model._specs[name]._levels)
            blocks.append((X[name].to_numpy()[:, None] == levels).astype(float))
        else:
            block = model._specs[name].transform(X[name].to_numpy())
            blocks.append(np.asarray(block, dtype=float).reshape(len(X), -1))
    return np.hstack(blocks)


def _independent_factor(model, X, design):
    """Return upper-triangular ``R`` with ``R' R = X' W X + S`` via QR of weighted rows and penalty roots."""
    return scipy.linalg.qr(penalised_rows(model, X, design), mode="r")[0][: design.shape[1]]


@cache
def _crossed(kind):
    """Fit a structured Poisson model crossing 32 brokers and 5 regions (case ``"nested"`` uses two crossed random effects; others use a factor smooth)."""
    rng = np.random.default_rng(77)
    n, brokers, regions = 1200, 32, 5
    X = pd.DataFrame(
        {
            "x": rng.uniform(size=n),
            "broker": rng.integers(0, brokers, n),
            "region": rng.integers(0, regions, n),
        }
    )
    eta = -0.7 + 0.3 * np.sin(4 * X.x) + rng.normal(0, 0.35, brokers)[X.broker]
    eta += rng.normal(0, 0.4, brokers)[X.broker] * (X.x - 0.5)
    eta += rng.normal(0, 0.4, regions)[X.region]
    basis, _, group = kind.partition(" by ")
    group = "broker" if basis == kind else group
    if group == "region":
        eta += rng.normal(0, 0.6, regions)[X.region] * np.sin(4 * X.x)
    y = rng.poisson(np.exp(eta)).astype(float)
    features = {"x": Numeric() if kind == "nested" else Spline(kind="ps", k=8)}
    features |= {name: RandomEffect() for name in ("region", "broker") if name != group}
    curves = []
    if kind == "nested":
        features["broker"] = RandomEffect()
    else:
        curves = [FactorSmooth("x", group=group, basis=basis, k=6)]
    model = SuperGLM(
        family="poisson", features=features, interactions=curves, direct_solve="structured"
    ).fit_reml(X, y)
    design = _independent_design(model, X)
    return model, X, design, _independent_factor(model, X, design)


def test_signed_rows_give_what_their_matrix_gives() -> None:
    """Signed ``DesignRows`` arithmetic must match its dense matrix across differences, slices, and quadratic forms.

    If signs or shared-level cancellation are wrong, row differences and per-term standard
    errors will silently disagree with the dense contrast formula.
    """
    from superglm.distributional.prediction_design import DesignRows

    rng = np.random.default_rng(3)
    n, width, dense = 40, 13, np.array([0, 1, 7])

    def rows(m):
        levels = (rng.integers(1, 7, m), rng.integers(7, 12, m))
        levels = tuple(np.where(level == low, -1, level) for level, low in zip(levels, (1, 7)))
        return DesignRows(rng.normal(size=(m, 3)), dense, levels, width)

    V = np.cov(rng.normal(size=(width, 30)))
    values, draws = rng.normal(size=width), rng.normal(size=(5, width))
    left, taken = rows(n), [0, 1, 2, 3, 9, 10, 11, 12]
    for right in (rows(n), rows(1)):
        apart = left.minus(right)
        own = np.arange(width) < 8
        added = rng.normal(size=(n, 2))
        T = np.asarray(left) - np.asarray(right)
        extra = np.zeros_like(T)
        extra[:, [1, 12]] = added
        for signed, matrix in (
            (apart, T),
            (apart.only(own), T * own),
            (apart.plus(np.array([1, 12]), added), T + extra),
            (apart.part(slice(0, 4), slice(9, 13)), T[:, taken]),
        ):
            at = taken if matrix.shape[1] < width else range(width)
            block = V[np.ix_(at, at)]
            np.testing.assert_allclose(np.asarray(signed), matrix, atol=1e-14)
            np.testing.assert_allclose(signed.tocsr().toarray(), matrix, atol=1e-14)
            np.testing.assert_allclose(signed @ values[at], matrix @ values[at], atol=1e-13)
            np.testing.assert_allclose(
                signed.predictors(draws[:, at]), draws[:, at] @ matrix.T, atol=1e-13
            )
            forms = np.einsum("ij,jk,ik->i", matrix, block, matrix)
            np.testing.assert_allclose(signed.quadratic_forms(block), forms, atol=1e-12)
            np.testing.assert_allclose(np.asarray(signed.squares()), matrix**2, atol=1e-13)
    same = left.minus(left)
    assert not same.nonzero().any() and not np.asarray(same).any()
    assert left.minus(rows(1)).nonzero().all()


@cache
def _book():
    """Return a synthetic dataset covering all term types, offsets, counts, amounts, and weights."""
    rng = np.random.default_rng(11)
    n = 600
    X = pd.DataFrame(
        {
            "age": rng.integers(18, 80, n).astype(float),
            "value": rng.uniform(1.0, 50.0, n),
            "power": rng.uniform(4.0, 15.0, n),
            "density": rng.normal(size=n),
            "region": rng.choice(list("ABCD"), n),
            "fuel": rng.choice(["d", "p"], n),
            "band": rng.choice(list("12345"), n),
            "broker": rng.choice([f"b{i}" for i in range(9)], n),
        }
    )
    X["half"] = np.where(X.band < "3", "low", "high")
    offset = np.log(rng.uniform(0.1, 1.0, n))
    eta = -0.4 + 0.5 * np.sin(X.age / 12) + 0.02 * X.value + 0.3 * (X.region == "B")
    eta += 0.2 * X.density + 0.1 * X.band.astype(int)
    eta += X.broker.map(dict(zip([f"b{i}" for i in range(9)], rng.normal(0, 0.3, 9))))
    eta = eta.to_numpy() + offset
    counts = rng.poisson(np.exp(eta)).astype(float)
    return X, offset, counts, rng.gamma(2.0, np.exp(eta) / 2.0), rng.integers(1, 4, n).astype(float)


#: Fitting routes exercised: ``(constructor_kwargs, fit_method, omitted_terms)``.
_PATHS = {
    "fit_reml": ({}, "fit_reml", ()),
    "discrete": ({"discrete": True}, "fit_reml", ()),
    "fit": ({"spline_penalty": 2.0}, "fit", ("broker",)),
    "fit_ncv": ({}, "fit_ncv", ("broker", "age:value")),
    "selection": ({"selection_penalty": 20.0}, "fit", ("broker",)),
    "select": ({}, "fit_reml", ("age:value",)),
    "gamma, weights": ({"family": "gamma", "direct_solve": "structured"}, "fit_reml", ()),
    "released, reloaded": ({"retain_fit_state": False}, "fit_reml", ()),
}


@cache
def _fitted(path):
    settings, method, left_out = _PATHS[path]
    X, offset, counts, amounts, weights = _book()
    features = {
        "age": Spline(k=6, select=path == "select"),
        "value": Spline(kind="ps", k=6),
        "power": Polynomial(2),
        "density": Numeric(),
        "region": Categorical(),
        "fuel": Categorical(),
        "band": OrderedCategorical(order=list("12345"), basis=Spline(kind="ps", k=5)),
        "broker": RandomEffect(),
    }
    pairs = [("age", "region"), ("region", "fuel"), ("density", "fuel"), ("age", "value")]
    model = SuperGLM(
        **{"family": "poisson"} | settings,
        features={name: spec for name, spec in features.items() if name not in left_out},
        interactions=[pair for pair in pairs if ":".join(pair) not in left_out],
    )
    gamma = settings.get("family") == "gamma"
    model = getattr(model, method)(
        X, amounts if gamma else counts, sample_weight=weights if gamma else None, offset=offset
    )
    if path == "released, reloaded":
        model = pickle.loads(pickle.dumps(model))
    return model


@pytest.mark.parametrize("path", _PATHS)
def test_rows_parts_and_differences_are_the_dense_contrasts(path) -> None:
    """Whole-row, per-term, and row-difference predictions and SEs must match dense contrasts across every fit route.

    Failure would mean ``predict_link`` or ``term_contributions`` mis-computes values or
    standard errors on REML, binned, NCV, selection, structured, or reloaded models.
    """
    X, offset, *_ = _book()
    model = _fitted(path)
    rows, other = X.iloc[:40], X.iloc[40:80].set_index(X.index[:40])
    V, beta = dense_covariance(model), np.append(model.result.intercept, model.result.beta)
    band = columns_of(model, "band")
    pair = columns_of(model, "density:fuel")
    base_row = rows.iloc[:1].assign(band=model._specs["band"]._base_level)
    avg_rows = rows.assign(density=X["density"].mean())
    stacked = design_by_predict(
        model, pd.concat([rows, other, base_row, avg_rows], ignore_index=True)
    )
    n_rows = len(rows)
    T = stacked[:n_rows]
    Z = stacked[n_rows : 2 * n_rows]
    base = np.zeros(len(beta))
    base[band] = stacked[2 * n_rows, band]
    if path == "selection":
        assert np.any(np.diag(V) == 0.0)
    # With reference=None, fuel is evaluated at the training average of density, matching relativities().
    at_average = stacked[2 * n_rows + 1 :, pair]

    link, error = model.predict_link(rows, offset[:40], se_fit=True)
    np.testing.assert_allclose(link, T @ beta + offset[:40], atol=1e-10)
    np.testing.assert_allclose(error, errors_of(T, V), rtol=1e-9)
    change, moved = model.predict_link(rows, offset[:40], reference=other, se_fit=True)
    np.testing.assert_allclose(change, (T - Z) @ beta, atol=1e-10)
    np.testing.assert_allclose(moved, errors_of(T - Z, V), rtol=1e-9)

    for reference, contrast in ((None, T - base), (other, T - Z), (dict(other.iloc[0]), T - Z[0])):
        parts, errors = model.term_contributions(rows, reference=reference, se_fit=True)
        own = [*model._feature_order, *model._interaction_order]
        assert list(parts) == ([] if reference is not None else ["Intercept"]) + own
        for term in own:
            only = np.zeros_like(contrast)
            only[:, columns_of(model, term)] = contrast[:, columns_of(model, term)]
            if reference is None and term in ("fuel", "density:fuel"):
                only[:, pair] += at_average if term == "fuel" else -at_average
            np.testing.assert_allclose(parts[term], only @ beta, atol=1e-10)
            np.testing.assert_allclose(errors[term], errors_of(only, V), rtol=1e-8, atol=1e-13)
        whole = model.predict_link(rows, reference=reference)
        np.testing.assert_allclose(parts.sum(axis=1), whole, atol=1e-10)
        if reference is None:
            first = np.append(1.0, base[1:])
            np.testing.assert_allclose(errors["Intercept"], errors_of(first[None], V)[0], rtol=1e-9)


def _assert_parts_are_the_tables(model, X):
    """Check ``term_contributions(reference=None)`` against ``relativities(with_se=True)`` and the summary intercept."""
    tables = model.relativities(with_se=True)
    for name in model._feature_order:
        table = tables[name]
        points = table["level"] if "level" in table else table["x"] if "x" in table else [1.0]
        rows = pd.DataFrame([X.iloc[0]] * len(points)).assign(**{name: list(points)})
        parts, errors = model.term_contributions(rows, reference=None, se_fit=True)
        np.testing.assert_allclose(parts[name], table["log_relativity"], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(errors[name], table["se_log_relativity"], rtol=1e-7, atol=1e-12)
    row = next(row for row in model.summary()._coef_rows if row.name == "Intercept")
    np.testing.assert_allclose(errors["Intercept"], row.se, rtol=1e-7)
    np.testing.assert_allclose(parts["Intercept"], row.coef, rtol=1e-9)


@pytest.mark.parametrize("path", ["fit_reml", "discrete", "select", "gamma, weights"])
def test_parts_without_a_reference_are_the_tables(path) -> None:
    _assert_parts_are_the_tables(_fitted(path), _book()[0])


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_errors_of_a_curve_a_shape_rule_holds_flat(discrete) -> None:
    """When a fit-time monotonicity rule binds, prediction and per-term SEs must match the constrained covariance and tables."""
    X, offset, *_ = _book()
    rng = np.random.default_rng(2)
    y = rng.poisson(np.exp(-0.2 + 0.8 * np.sin(X.age / 12.0) + offset)).astype(float)
    rule = Spline(kind="ps", k=8, constraint=Constraint.fit.increasing)
    features = {"age": rule, "region": Categorical()}
    model = SuperGLM(family="poisson", features=features, discrete=discrete)
    model.fit_reml(X, y, offset=offset)
    along = X.iloc[np.zeros(40, dtype=int)].assign(age=np.linspace(18.0, 79.0, 40))
    assert np.sum(np.abs(np.diff(model.predict_link(along))) < 1e-8) > 5
    _assert_parts_are_the_tables(model, X)
    rows, other = X.iloc[:20], X.iloc[20:40].set_index(X.index[:20])
    T, Z = design_by_predict(model, rows), design_by_predict(model, other)
    V = dense_covariance(model)
    for reference, contrast in ((None, T), (other, T - Z)):
        error = model.predict_link(rows, reference=reference, se_fit=True)[1]
        np.testing.assert_allclose(error, errors_of(contrast, V), rtol=1e-7, atol=1e-9)


def test_an_unpenalised_gamma_by_hand() -> None:
    """An unpenalised weighted Gamma fit's link predictions and SEs must match IRLS and Pearson dispersion written from scratch."""
    X, offset, _, amounts, weights = _book()
    features = {
        "density": Numeric(),
        "region": Categorical(base="A"),
        "fuel": Categorical(base="d"),
    }
    model = SuperGLM(family="gamma", selection_penalty=0, features=features, tol=1e-13)
    model.fit(X, amounts, sample_weight=weights, offset=offset)
    levels = [X.region == one for one in "BCD"] + [X.fuel == "p"]
    D = np.column_stack([np.ones(len(X)), X.density, *levels]).astype(float)
    beta, root = np.zeros(D.shape[1]), np.sqrt(weights)
    for _ in range(60):
        miss = amounts / np.exp(D @ beta + offset) - 1.0
        beta += np.linalg.lstsq(root[:, None] * D, root * miss, rcond=None)[0]
    dispersion = np.sum(weights * miss**2) / (len(X) - D.shape[1])
    link, error = model.predict_link(X, offset, se_fit=True)
    np.testing.assert_allclose(link, D @ beta + offset, atol=1e-6)
    V = dispersion * np.linalg.inv(D.T @ (weights[:, None] * D))
    np.testing.assert_allclose(error, errors_of(D, V), rtol=1e-5)


@pytest.mark.parametrize("kind", ["nested", "fs", "sz", "fs by region", "sz by region"])
def test_quotes_and_their_parts_in_a_fit_with_two_crossed_groupings(kind) -> None:
    """Structured crossed-grouping fits must match independent QR standard errors across rows, parts, differences, and population mode.

    Population mode must also score unseen levels even when ``unseen="error"`` is configured,
    matching ``predict``.
    """
    model, X, design, R = _crossed(kind)

    def expected(T):
        return np.linalg.norm(scipy.linalg.solve_triangular(R.T, T.T, lower=True), axis=0)

    rows, other = X.iloc[:20], X.iloc[20:40].set_index(X.index[:20])
    T, Z = design[:20], design[20:40]
    np.testing.assert_allclose(model.predict_link(rows, se_fit=True)[1], expected(T), rtol=1e-7)
    change = model.predict_link(rows, reference=other, se_fit=True)[1]
    np.testing.assert_allclose(change, expected(T - Z), rtol=1e-7)
    shrunk = [name for name in (*model._feature_order, *model._interaction_order) if name != "x"]
    fixed = T.copy()
    fixed[:, np.concatenate([columns_of(model, name) for name in shrunk])] = 0.0
    population = model.predict_link(rows, se_fit=True, random_effects="population")
    np.testing.assert_allclose(population[1], expected(fixed), rtol=1e-7)
    for reference, contrast in ((None, T), (other, T - Z)):
        parts, errors = model.term_contributions(rows, reference=reference, se_fit=True)
        for name in ("x", *shrunk):
            only = np.zeros_like(contrast)
            only[:, columns_of(model, name)] = contrast[:, columns_of(model, name)]
            read = only.any(axis=1)
            np.testing.assert_allclose(errors[name][read], expected(only[read]), rtol=1e-7)
            assert not errors[name][~read].any() and not parts[name][~read].any()
    alone = model.term_contributions(rows, reference=None, se_fit=True)[1]["Intercept"]
    np.testing.assert_allclose(alone, expected(np.eye(1, design.shape[1]))[0], rtol=1e-7)

    strict = copy.deepcopy(model)
    for name in shrunk:
        (strict._specs.get(name) or strict._interaction_specs[name]).unseen = "error"
    unknown, everyone = rows.assign(broker=-1, region=-1), {"random_effects": "population"}
    with pytest.raises(ValueError, match="unseen"):
        strict.predict_link(unknown, se_fit=True)
    for reference in (None, other.assign(region=-2)):
        asked = {"reference": reference, "se_fit": True, **everyone}
        for call in ("predict_link", "term_contributions"):
            own, want = getattr(strict, call)(unknown, **asked), getattr(model, call)(rows, **asked)
            for found, its in zip(own, want, strict=True):
                np.testing.assert_array_equal(found, its)
    band = strict.mean_interval(unknown, **everyone)
    np.testing.assert_allclose(band["mean"], strict.predict(unknown, **everyone), rtol=1e-12)
    half = np.log(band["mean_upper"] / band["mean_lower"]) / 2 / scipy.stats.norm.ppf(0.975)
    np.testing.assert_allclose(half, expected(fixed), rtol=1e-7)


def test_a_structured_fits_inverse_is_never_written_out(monkeypatch) -> None:
    """Prediction SEs on a structured fit must use row quadratic forms without densifying or solving the full inverse."""
    from superglm.inference.covariance import StructuredCovarianceAccessor

    model, X, *_ = _crossed("nested")
    for name in ("solve", "__array__"):
        monkeypatch.setattr(StructuredCovarianceAccessor, name, None)
    assert np.all(model.predict_link(X.head(), se_fit=True)[1] > 0.0)
    model.term_contributions(X.head(), reference=dict(X.iloc[9]), se_fit=True)


def test_five_regions_that_differ_have_a_spread() -> None:
    """A random effect with real spread between levels must report between-level spread (not collapse) for an unseen level."""
    model, X, *_ = _crossed("nested")
    said = said_by(lambda: model.predict_link(X.iloc[:2].assign(region=99), se_fit=True))[1]
    assert "spread between levels" in str(said[0]) and "no spread" not in str(said[0])
    table, said = said_by(lambda: model.random_effects("region"))
    assert not table.collapsed and not said


def test_an_interval_holds_its_mean_under_every_link() -> None:
    """``mean_interval`` must match ``predict`` bit for bit and map link intervals properly across increasing, decreasing, square-root, and domain-limited links."""
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"x": rng.uniform(size=250)})
    counts = rng.poisson(1.0 + X.x).astype(float)
    amounts = rng.gamma(3.0, 1.0 / (1.0 + X.x))
    claims = (rng.uniform(size=250) < 0.3 * np.exp(-X.x)).astype(float)
    q = scipy.stats.norm.ppf(0.95)

    @cache
    def fitted(family, link):
        model = SuperGLM(family=family, link=link, features={"x": Numeric()})
        return model.fit_reml(X, {"gamma": amounts, "poisson": counts, "binomial": claims}[family])

    rows = X.iloc[:6]
    for family, link, mean_at in (
        ("poisson", "log", np.exp),
        ("binomial", "logit", lambda eta: 1.0 / (1.0 + np.exp(-eta))),
        ("gamma", "inverse", lambda eta: 1.0 / eta),
        ("poisson", "sqrt", np.square),
    ):
        model = fitted(family, link)
        eta, se = model.predict_link(rows, se_fit=True)
        band = model.mean_interval(rows, level=0.9)
        np.testing.assert_array_equal(band["mean"], model.predict(rows))
        ends = np.sort([mean_at(eta - q * se), mean_at(eta + q * se)], axis=0)
        np.testing.assert_allclose(band[["mean_lower", "mean_upper"]].T, ends, rtol=1e-12)

    # Offsets shift the link interval across 0 (sqrt) and across/past the positive domain edge (inverse).
    eta, se = model.predict_link(rows, se_fit=True)
    band = model.mean_interval(rows, -eta + 0.5 * se)
    assert (band["mean_lower"] == 0.0).all() and (band["mean"] <= band["mean_upper"]).all()
    model = fitted("gamma", "inverse")
    eta, se = model.predict_link(rows, se_fit=True)
    band = model.mean_interval(rows, -eta + 0.5 * se)
    assert band["mean_upper"].isna().all() and (band["mean_lower"] < band["mean"]).all()
    with pytest.warns(UserWarning, match="no predicted mean|has no mean"):
        band = model.mean_interval(rows, -eta - 0.5 * se)
    assert band.isna().all(axis=None)
    model = fitted("binomial", "log")
    eta, se = model.predict_link(rows, se_fit=True)
    band = model.mean_interval(rows, -eta - 1e-9)
    assert (band["mean"] <= 1.0).all() and (band["mean_lower"] < band["mean"]).all()
    assert (band["mean_upper"].isna() | (band["mean_upper"] >= band["mean"])).all()


@pytest.mark.parametrize("level", [0.0, 1.0, 95])
def test_a_level_outside_its_range_is_refused(level) -> None:
    with pytest.raises(ValueError, match="level"):
        _fitted("fit_reml").mean_interval(_book()[0].iloc[:2], level=level)


@cache
def _exposure_model():
    from superglm import offset_smooth
    from superglm.offset_input import OFFSET

    X, offset, counts, *_ = _book()
    rows = X[["density", "region"]].rename(columns={"density": "Offset"})
    features = {"Offset": Numeric(), "region": Categorical(), OFFSET: offset_smooth(k=6).spec}
    counts = np.random.default_rng(5).poisson(np.exp(-0.2 + 0.6 * offset)).astype(float)
    return SuperGLM(family="poisson", features=features).fit_reml(rows, counts, offset=offset), rows


def test_a_difference_across_two_offsets() -> None:
    """Row differences with distinct offsets must include both offset-smooth and linear offset differences, even beside a term named ``"Offset"``.

    Without ``reference_offset``, the reference evaluates at ``X``'s offset; passing
    ``reference_offset`` without ``reference`` raises ``ValueError``.
    """
    from superglm.offset_input import OFFSET

    model, X = _exposure_model()
    rows, half, year = X.iloc[:6], np.full(6, np.log(0.5)), np.zeros(6)
    other = X.iloc[6:12].set_index(rows.index)
    both = model.predict_link(rows, half) - model.predict_link(other, year)
    probed = design_by_predict(
        model, pd.concat([rows, other], ignore_index=True), np.concatenate([half, year])
    )
    contrast = probed[: len(rows)] - probed[len(rows) :]
    V = dense_covariance(model)
    for its in (year, 0.0):
        change, moved = model.predict_link(
            rows, half, reference=other, reference_offset=its, se_fit=True
        )
        np.testing.assert_allclose(change, both, atol=1e-12)
        np.testing.assert_allclose(moved, errors_of(contrast, V), rtol=1e-9)
    parts, errors = model.term_contributions(
        rows, half, reference=other, reference_offset=year, se_fit=True
    )
    assert list(parts) == ["Offset", "region", OFFSET, "Offset"]
    np.testing.assert_allclose(parts.sum(axis=1), both, atol=1e-12)
    np.testing.assert_allclose(parts.iloc[:, 3], half, atol=1e-15)
    assert not errors.iloc[:, 3].any()
    curve = np.zeros_like(contrast)
    curve[:, columns_of(model, OFFSET)] = contrast[:, columns_of(model, OFFSET)]
    np.testing.assert_allclose(errors[OFFSET], errors_of(curve, V), rtol=1e-7)
    assert (errors[OFFSET] > 0.0).all()

    same = model.term_contributions(rows, half, reference=other)
    assert list(same) == ["Offset", "region", OFFSET] and not same[OFFSET].any()
    at_half = model.predict_link(rows, half) - model.predict_link(other, half)
    np.testing.assert_allclose(same.sum(axis=1), at_half, atol=1e-12)

    own, one = np.log(np.linspace(0.2, 1.0, 6)), other.iloc[[0]]
    against_one = model.term_contributions(rows, own, reference=one)
    assert not against_one[OFFSET].any()
    each = one.iloc[[0] * 6].set_axis(rows.index)
    change = model.predict_link(rows, own) - model.predict_link(each, own)
    np.testing.assert_allclose(against_one.sum(axis=1), change, atol=1e-12)
    alone, errors = model.term_contributions(rows, own, reference=None, se_fit=True)
    np.testing.assert_allclose(alone.iloc[:, -1], own, atol=1e-15)
    assert not errors.iloc[:, -1].any()
    np.testing.assert_allclose(alone.sum(axis=1), model.predict_link(rows, own), atol=1e-12)
    with pytest.raises(ValueError, match="reference"):
        model.predict_link(rows, half, reference_offset=year)


def test_frames_and_references_as_a_user_passes_them() -> None:
    """Prediction methods must accept pandas, Polars, duplicate indexes, empty frames, and every reference form while refusing invalid inputs cleanly."""
    polars = pytest.importorskip("polars")
    model = _fitted("fit_reml")
    X = _book()[0]
    rows = X.iloc[:5].set_index(pd.Index(["P1", "P2", "P2", "P3", "P4"], name="policy"))
    band, frame = model.mean_interval(rows), polars.from_pandas(rows.reset_index(drop=True))
    assert band.index.equals(rows.index) and list(band) == ["mean", "mean_lower", "mean_upper"]
    np.testing.assert_array_equal(model.mean_interval(frame), band)
    one = X.iloc[7]
    change, moved = model.predict_link(rows, reference=X.iloc[[7]], se_fit=True)
    for reference in (one, dict(one), frame.clear().vstack(polars.from_pandas(X.iloc[[7]]))):
        again = model.predict_link(rows, reference=reference, se_fit=True)
        np.testing.assert_array_equal(again, (change, moved))
    parts, errors = model.term_contributions(rows, reference=None, se_fit=True)
    assert parts.index.equals(rows.index) and errors.index.equals(rows.index)
    none = X.iloc[:0]
    assert model.predict_link(none).shape == (0,) and model.mean_interval(none).shape == (0, 3)
    assert model.term_contributions(none, reference=one).shape == (0, parts.shape[1] - 1)
    same = model.predict_link(rows, reference=rows, se_fit=True)
    assert not np.any(same)

    with pytest.raises(ValueError, match="index"):
        model.predict_link(X.iloc[:5], reference=X.iloc[[1, 0, 2, 3, 4]])
    with pytest.raises(ValueError, match="reference.*'fuel'"):
        model.predict_link(rows, reference=X.iloc[[7]].drop(columns="fuel"))
    with pytest.raises(ValueError, match="reference has 3 rows"):
        model.predict_link(rows, reference=X.iloc[:3])
    for unread in ("typical", [dict(one)]):
        with pytest.raises(ValueError, match="reference: a dictionary"):
            model.predict_link(rows, reference=unread)
    for absent in (None, [one["value"]]):
        with pytest.raises(ValueError, match="reference column 'value'"):
            model.predict_link(rows, reference=dict(one, value=absent))
    for bad in (np.inf, np.nan):
        with pytest.raises(ValueError, match="value"):
            model.mean_interval(rows.assign(value=bad))
        with pytest.raises(ValueError, match="reference.*value"):
            model.predict_link(rows, reference=dict(one, value=bad))
    with pytest.raises(TypeError, match="reference"):
        model.term_contributions(rows)


def test_an_error_reads_no_training_row_and_leaves_predict_alone(monkeypatch) -> None:
    """Computing prediction errors must read no training rows, leave ``predict`` bit-identical, and skip design construction when ``se_fit=False`` without a reference."""
    X, offset, *_ = _book()
    model = copy.deepcopy(_fitted("fit_reml"))
    before = model.predict(X, offset=offset).tobytes()
    design = model._dm
    opaque = [SimpleNamespace(shape=one.shape) for one in design.group_matrices]
    model._dm = SimpleNamespace(group_matrices=opaque, n=design.n, p=design.p)
    shown = [
        said_by(lambda one=one: one.term_contributions(X, reference=dict(X.iloc[3]), se_fit=True))[
            0
        ]
        for one in (model, _fitted("fit_reml"))
    ]
    for frame, expected in zip(*shown, strict=True):
        pd.testing.assert_frame_equal(frame, expected, check_exact=True)
    assert model.predict(X, offset=offset).tobytes() == before
    link = model.predict_link(X, offset=offset, se_fit=True)[0]
    monkeypatch.setattr(prediction_design, "_predictor_rows", None)
    np.testing.assert_array_equal(model.predict_link(X, offset=offset), link)


def _changed_after_the_fit(how):
    """Return a fitted model alongside its post-fit edited or shape-repaired copy (with aliased ``band`` and ``half``)."""
    from superglm.editor import edit

    X, offset, _, amounts, weights = _book()
    features = {
        "value": Spline(kind="ps", k=6, constraint=Constraint.postfit.increasing),
        "density": Numeric(),
        "region": Categorical(),
        "band": Categorical(),
        "half": Categorical(),
    }
    settings = {}
    if how == "edited":
        features["broker"], settings["direct_solve"] = RandomEffect(), "structured"
    model = SuperGLM(family="gamma", features=features, **settings)
    amounts = amounts * np.exp(0.6 * np.sin(X.value / 8.0))
    model.fit_reml(X, amounts, sample_weight=weights, offset=offset)
    if how == "edited":
        session = edit(model)
        key = next(key for key in session.terms if key.endswith("value"))
        first = np.argmin(np.abs(session.terms[key].x - X["value"].iloc[0]))
        session.set_values(key, [int(first)], [0.5])
        return model, session.to_model()
    changed = copy.deepcopy(model)
    changed.apply_shape_postfit(X, sample_weight=weights, offset=offset)
    return model, changed


@pytest.mark.parametrize("how", ["edited", "repaired"])
def test_errors_after_a_curve_was_changed_by_hand_or_repaired(how) -> None:
    """Post-fit edits and shape repairs must warn, blank changed-term-only contrasts, keep other errors, and preserve undetermined-row blanks.

    Edited models keep the original fit's covariance while repaired ``SuperGLM`` models
    recompute it at the repaired coefficients; if no covariance record survives, all SEs
    are blanked with a warning.
    """
    model, changed = _changed_after_the_fit(how)
    X = _book()[0]
    rows, one = X.iloc[:5], dict(X.iloc[9])
    assert np.abs(changed.predict(rows) - model.predict(rows)).max() > 0.0
    # Keep the reference row outside the batch to exercise single-row prediction.
    T, first = design_by_predict(model, rows), design_by_predict(model, pd.DataFrame([one]))
    V = dense_covariance(model if how == "edited" else changed)
    if how == "repaired":
        levels = pd.DataFrame([one] * 4).assign(region=list("ABCD"))
        part = said_by(lambda: changed.term_contributions(levels, reference=None, se_fit=True))[0][
            1
        ]
        table = said_by(lambda: changed.relativities(with_se=True))[0]["region"].set_index("level")
        shown = table["se_log_relativity"].loc[list("ABCD")]
        np.testing.assert_allclose(part["region"], shown, rtol=1e-9, atol=1e-14)
    for asked in (changed, pickle.loads(pickle.dumps(changed))):
        (link, error), said = said_by(lambda: asked.predict_link(rows, se_fit=True))
        assert len(said) == 1 and "value" in str(said[0])
        assert ("again" in str(said[0])) == (how == "repaired")
        np.testing.assert_allclose(np.exp(link), changed.predict(rows), rtol=1e-12)
        np.testing.assert_allclose(error, errors_of(T, V), rtol=1e-9)
        for reference, contrast in ((None, T), (one, T - first)):
            (_, errors), said = said_by(
                lambda: asked.term_contributions(rows, reference=reference, se_fit=True)
            )
            assert sum("'value'" in str(one) for one in said) == 1
            assert errors["value"].isna().all()
            for name in ("density", "region"):
                only = np.zeros_like(contrast)
                only[:, columns_of(model, name)] = contrast[:, columns_of(model, name)]
                np.testing.assert_allclose(errors[name], errors_of(only, V), rtol=1e-9)
        moved = rows.assign(value=30.0)
        (_, error), _ = said_by(lambda: asked.predict_link(rows, reference=moved, se_fit=True))
        assert np.isnan(error).all()
        torn = rows.assign(half=np.where(rows["half"] == "low", "high", "low"))
        (_, error), said = said_by(lambda: asked.predict_link(torn, se_fit=True))
        assert np.isnan(error).all() and "'band', 'half' (5 rows)" in str(said[1])
        said = said_by(lambda: asked.predict(torn))[1]
        assert [type(one) for one in said] == [NonEstimablePredictionWarning]
    assert not said_by(lambda: changed.predict_link(rows))[1]
    for name in ("_result", "_solver_result"):
        setattr(changed, name, dataclasses.replace(getattr(changed, name), rank_info=None))
    changed.__dict__.pop("_fit_inference_info", None)
    (_, error), said = said_by(lambda: changed.predict_link(rows, se_fit=True))
    assert np.isnan(error).all() and len(said) == 1


def test_robust_errors_are_the_robust_tables() -> None:
    """Passing ``sandwich_covariance()`` must match robust rating tables across rows, term contributions and interval bounds, including beside a random effect."""
    X, offset, counts, *_ = _book()
    features = {"value": Spline(kind="cr", k=5), "density": Numeric(), "region": Categorical()}
    model = SuperGLM(family="poisson", features=features).fit_reml(X, counts, offset=offset)
    robust = model.sandwich_covariance()
    tables = model.relativities(with_se=True, covariance=robust)
    rows = X.iloc[:20]
    T, V = design_by_predict(model, rows), np.asarray(robust.covariance)
    error = model.predict_link(rows, se_fit=True, covariance=robust)[1]
    np.testing.assert_allclose(error, errors_of(T, V), rtol=1e-9)
    band = model.mean_interval(rows, covariance=robust)
    half = np.log(band["mean_upper"] / band["mean_lower"]) / 2 / scipy.stats.norm.ppf(0.975)
    np.testing.assert_allclose(half, error, rtol=1e-9)
    levels = pd.DataFrame([X.iloc[0]] * 4).assign(region=list(tables["region"]["level"]))
    parts = model.term_contributions(levels, reference=None, se_fit=True, covariance=robust)[1]
    np.testing.assert_allclose(
        parts["region"], tables["region"]["se_log_relativity"], rtol=1e-9, atol=1e-14
    )

    shrunk = _fitted("fit_reml")
    robust = shrunk.sandwich_covariance()
    brokers = shrunk.relativities(with_se=True, covariance=robust)["broker"].set_index("level")
    parts = shrunk.term_contributions(rows, reference=None, se_fit=True, covariance=robust)[1]
    np.testing.assert_allclose(
        parts["broker"], brokers["se_log_relativity"][rows["broker"]], rtol=1e-9
    )
