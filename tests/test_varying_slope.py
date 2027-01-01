"""End-to-end tests for varying-slope interactions (``interaction(value, year)``):
fitting, reporting, plotting, rating-table export and fit-time rules."""

import dataclasses
import functools
import pickle
import re
import warnings

import numpy as np
import openpyxl
import pandas as pd
import pytest
import sklearn.base
from scipy.interpolate import BSpline
from scipy.linalg import null_space
from scipy.stats import norm
from sklearn.model_selection import LeaveOneGroupOut

import superglm as sg
from superglm import Constraint, Numeric, SuperGLM, SuperLSS
from superglm.group_matrix import DiscretizedTensorGroupMatrix

C = Constraint.fit
YEAR = sg.term("year", Numeric())
VALUES = np.linspace(2.0, 50.0, 97)
FOUR, SIX = ["low", "mid", "high", "top"], [f"B{i}" for i in range(6)]


def stated():
    """Return a year term whose explicit boundary extends beyond the training years."""
    return sg.term("year", Numeric(boundary=(2019, 2026)))


def trend(value):
    """True yearly log-rate trend in the synthetic book: 2% on cheap cars, 10% on dear ones."""
    return 0.02 + 0.08 / (1.0 + np.exp(-(np.asarray(value) - 18.0) / 4.0))


def wave(value):
    return 0.3 * np.sin(np.asarray(value) / 9.0)


def book(n=4000, seed=3, first=2019, scale=1.0, curve=wave, varies=trend):
    """Generate a five-year synthetic dataset returning ``(X, rate, exposure)``."""
    r = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "value": r.gamma(4.0, 5.0, n).clip(1.0, 60.0).round(),
            "year": r.integers(first, first + 5, n),
            "area": r.choice(list("ABC"), n, p=[0.1, 0.3, 0.6]),
        }
    )
    w = r.uniform(0.2, 1.0, n)
    eta = 0.3 + curve(X["value"]) + varies(X["value"]) * (X["year"] - 2021.0)
    return X, r.poisson(scale * w * np.exp(eta)) / (scale * w), scale * w


def declared(value=None, year=YEAR, pair=None, **options):
    """Build a Poisson SuperGLM with value, year, area and the value:year pair."""
    value = sg.s("value", k=10) if value is None else value
    pair = sg.interaction(value, year) if pair is None else pair
    return SuperGLM(family="poisson", terms=[value, year, sg.cat("area"), pair], **options)


def grid(year, value=VALUES):
    return pd.DataFrame({"value": value, "year": float(year), "area": "C"})


def banded(X, names, rule=None):
    """Bin ``value`` into ordered levels ``names`` and return ``(X, ordered_term)``."""
    cuts = {4: [0, 12, 20, 30, 61], 6: [0, 8, 13, 18, 24, 32, 61]}[len(names)]
    basis = sg.Spline(k=min(len(names), 5), constraint=rule)
    levels = sg.OrderedCategorical(order=names, basis=basis)
    X = X.assign(value=pd.cut(X["value"], cuts, labels=names).astype(str))
    return X, sg.term("value", levels)


def log_at(m, year, value=VALUES):
    return np.log(m.predict(grid(year, value)))


def slope(m, value=VALUES):
    """Return the yearly change in log prediction at each value."""
    return log_at(m, 2022, value) - log_at(m, 2021, value)


def coefficient(m, name):
    (group,) = (g for g in m._groups if g.feature_name == name)
    return float(m.result.beta[group.sl][0])


def said(figure):
    """Join all figure-level text objects in a matplotlib figure onto one line."""
    return " ".join(" ".join(text.get_text() for text in figure.texts).split())


@pytest.fixture(scope="module")
def data():
    return book(2000, scale=5.0)


@pytest.fixture(scope="module")
def fitted(data):
    X, y, w = data
    return declared().fit_reml(X, y, sample_weight=w)


@pytest.fixture(scope="module")
def binned(data):
    X, y, w = data
    return declared(discrete=True).fit_reml(X, y, sample_weight=w)


@pytest.fixture(scope="module")
def below_20(data):
    """Fitted model whose yearly trend varies only below value 20."""
    X, y, w = data
    value = sg.s("value", k=10)
    pair = sg.interaction(value.below(20), YEAR)
    return declared(value, pair=pair).fit_reml(X, y, sample_weight=w)


@pytest.fixture(scope="module")
def in_four(data):
    X, y, w = data
    X, bands = banded(X, FOUR)
    return X, declared(bands).fit_reml(X, y, sample_weight=w)


@pytest.fixture(scope="module")
def one_year(data):
    X, y, w = data
    one = X["year"] == 2020.0
    X, y, w = X[one].reset_index(drop=True), y[one], w[one]
    return X, y, w, declared().fit_reml(X, y, sample_weight=w)


# ── Fitting the term ──────────────────────────────────────────────────────


def test_a_trend_that_rises_with_value_is_found():
    X, y, w = book(10_000, scale=20.0)
    m = declared().fit_reml(X, y * w, offset=np.log(w))
    at = np.array([6.0, 12.0, 18.0, 24.0, 32.0])
    assert np.max(np.abs(slope(m, at) - trend(at))) < 0.015


@pytest.mark.parametrize("engine", ["fitted", "binned"])
@pytest.mark.parametrize(
    "written, per_year, step",
    [
        (lambda t: t - 2019.0, 1.0, 1.0),
        (lambda t: 365.25 * t, 365.25, 100.0),
        (lambda t: -t, -1.0, 1.0),
    ],
    ids=["since 2019", "days", "reversed"],
)
def test_how_the_year_is_written_changes_nothing(data, written, per_year, step, engine, request):
    X, y, w = data
    plain, other = request.getfixturevalue(engine), declared(discrete=engine == "binned")
    other.fit_reml(X.assign(year=written(X["year"])), y, sample_weight=w)
    new = grid(2026)
    moved = other.predict(new.assign(year=written(new["year"])))
    assert np.allclose(moved, plain.predict(new), rtol=1e-8)
    assert np.isclose(other.result.effective_df, plain.result.effective_df, rtol=1e-8)
    assert np.isclose(per_year * coefficient(other, "year"), coefficient(plain, "year"), rtol=1e-8)
    read, moved = (m.relativities(with_se=True)["value:year"] for m in (plain, other))
    assert np.all(moved["per"] == step)
    for part in ("total", "extra"):
        log, se = (f"{word}log_{part}_relativity" for word in ("", "se_"))
        assert np.allclose(per_year / step * moved[log], read[log], rtol=0.0, atol=1e-9)
        assert np.allclose(abs(per_year) / step * moved[se], read[se], rtol=1e-7)


def test_the_years_coefficient_is_the_average_change_over_exposure(data, fitted):
    X, y, w = data
    cells = X.assign(claims=y * w, w=w).groupby(["value", "year", "area"], as_index=False).sum()
    added_up = declared().fit_reml(cells, cells["claims"] / cells["w"], sample_weight=cells["w"])
    for m, rows, weight in ((fitted, X, w), (added_up, cells, cells["w"])):
        average = np.average(slope(m, rows["value"].to_numpy()), weights=weight)
        assert np.isclose(coefficient(m, "year"), average, rtol=1e-10)
    assert abs(coefficient(added_up, "year") - coefficient(fitted, "year")) < 0.001


def test_the_fit_and_its_errors_are_those_of_a_dense_solve(data):
    """Check the fitted curve, slope, EDF and standard errors against a direct dense P-spline solve.

    If this failed, fitted trends, their confidence bands or reported effective
    degrees of freedom would disagree with penalised likelihood equations.
    """
    X, y, w = data
    m = declared(sg.s("value", kind="ps", k=10), tol=1e-12).fit_reml(X, y, sample_weight=w)
    z, mu = (X["year"] - X["year"].mean()).to_numpy(), m.predict(X)

    def columns(value):
        value = np.asarray(value, dtype=float)
        return BSpline.design_matrix(value, m._specs["value"]._knots, 3).toarray()

    B, at = columns(X["value"]), np.linspace(X["value"].min(), X["value"].max(), 60)
    second = np.diff(np.eye(B.shape[1]), 2, axis=0)
    S, lambdas = second.T @ second, []
    for read, rows in ((log_at(m, X["year"].mean(), at), B), (slope(m, at), z[:, None] * B)):
        bent = S @ np.linalg.lstsq(columns(at), read)[0]
        left = rows.T @ (w * (y - mu))
        lambdas.append(bent @ left / (bent @ bent))
        assert np.allclose(left, lambdas[-1] * bent, rtol=0.0, atol=1e-5 * np.abs(left).max())
    # Remove the constant direction absorbed by the intercept and numeric main effect.
    free = null_space(np.ones((1, B.shape[1])))
    k, area = free.shape[1], pd.get_dummies(X["area"]).to_numpy(float)
    M = np.column_stack([B @ free, z[:, None] * (B @ free), z, area])
    P = np.zeros((M.shape[1], M.shape[1]))
    for i, penalty in enumerate(lambdas):
        P[i * k : (i + 1) * k, i * k : (i + 1) * k] = penalty * free.T @ S @ free
    H = M.T @ ((w * mu)[:, None] * M) + P
    frame = m.relativities(with_se=True)["value:year"].iloc[[5, 60, 120, 190]]
    of_slope = np.zeros((4, len(H)))
    of_slope[:, k : 2 * k], of_slope[:, 2 * k] = columns(frame["x"]) @ free, 1.0
    errors = np.sqrt(np.einsum("ij,ji->i", of_slope, np.linalg.solve(H, of_slope.T)))
    assert np.allclose(frame["se_log_total_relativity"], errors, rtol=1e-5)
    edf = k - np.trace(np.linalg.solve(H, P)[k : 2 * k, k : 2 * k])
    (row,) = (row for row in m.summary()._coef_rows if row.name == "value:year")
    assert np.isclose(row.edf, edf, rtol=1e-4)


def test_a_binned_fit_loses_nothing_where_the_columns_repeat(data, fitted):
    X, y, w = data
    # Compare at fixed lambdas because binned REML uses performance iteration.
    kept = fitted.reml_diagnostics()["lambdas"]
    exact, binned = (
        declared(discrete=discrete, spline_penalty=kept).fit(X, y, sample_weight=w)
        for discrete in (False, True)
    )
    assert np.allclose(binned.predict(X), exact.predict(X), rtol=1e-8)
    for m in (exact, binned):  # Training predictions must match the fitted linear predictor.
        eta = m.result.intercept + m._dm.matvec(m.result.beta)
        assert np.allclose(np.log(m.predict(X)), eta, rtol=0.0, atol=1e-10)


def test_a_binned_number_is_still_scored_at_its_own_value():
    X, y, w = book()
    r = np.random.default_rng(1)
    X["year"] = np.exp(r.normal(0.0, 1.0, len(X)))  # More distinct values than n_bins.
    m = declared(discrete=True, n_bins=16).fit_reml(X, y, sample_weight=w)
    assert any(isinstance(gm, DiscretizedTensorGroupMatrix) for gm in m._dm.group_matrices)
    low, mid, high = (log_at(m, z) for z in (1.01, 1.02, 1.03))
    assert np.max(np.abs(high - mid)) > 1e-6
    assert np.allclose(high - mid, mid - low, rtol=0.0, atol=1e-12)


def test_weights_are_repeated_rows_and_a_weight_of_nought_is_no_row(data):
    X, y, w = data
    X, y = X[:1500], y[:1500]
    times = np.random.default_rng(2).integers(1, 4, len(X))
    counts = np.round(y)
    weighted = declared(weight_semantics="frequency").fit_reml(X, counts, sample_weight=times)
    rows = np.repeat(np.arange(len(X)), times)
    repeated = declared().fit_reml(X.iloc[rows].reset_index(drop=True), counts[rows])
    assert np.allclose(weighted.predict(X), repeated.predict(X), rtol=1e-10)

    beyond = pd.DataFrame({"value": [0.2, 99.0], "year": [1990.0, 2060.0], "area": "A"})
    value, year = sg.s("value", k=10), stated()
    capped = sg.interaction(value, year, constraint=C.cap(0.98, 1.02))  # Enforced to 2026.
    left_in = declared(value, year, capped).fit_reml(
        pd.concat([X, beyond], ignore_index=True), np.append(y[:1500], [5.0, 5.0]),
        sample_weight=np.append(w[:1500], [0.0, 0.0]),
    )  # fmt: skip
    left_out = declared(value, year, capped).fit_reml(X, y[:1500], sample_weight=w[:1500])
    assert np.allclose(left_in.predict(X), left_out.predict(X), rtol=1e-10)


def test_a_number_with_one_value_adds_nothing(one_year, fitted):
    X, y, w, plain = one_year
    without = SuperGLM(family="poisson", terms=[sg.s("value", k=10), YEAR, sg.cat("area")])
    without.fit_reml(X, y, sample_weight=w)
    value, cap = sg.s("value", k=10), C.cap(0.9, 1.1, against=fitted)
    capped = [
        declared(value, year, sg.interaction(value, year, constraint=cap))
        for year in (YEAR, stated())
    ]
    for pair in (plain, *(m.fit_reml(X, y, sample_weight=w) for m in capped)):
        for at in (2020, 2025):
            assert np.allclose(log_at(pair, at), log_at(without, at), rtol=0.0, atol=1e-9)
        assert np.isclose(pair.result.effective_df, without.result.effective_df, rtol=1e-7)
    for strategy in ("exposure_quantile", "exact"):
        tables = plain.rating_table_payload(
            X, y, sample_weight=w, bin_strategy=strategy, impact_bins=()
        )
        assert np.allclose(tables.interactions[0].table["Relativity"], 1.0, rtol=0.0, atol=1e-12)


def test_a_rule_on_the_pair_holds_its_slope():
    """Check ``increasing_differences`` and ``max_step`` on a falling synthetic trend.

    If this failed, a trend constrained to rise along value or move by at most
    2% between adjacent ordered bands would violate its fit-time rule.
    """
    X, y, w = book(scale=5.0, varies=lambda v: 0.12 - trend(v))
    value = sg.s("value", k=10)
    rises = sg.interaction(value, YEAR, constraint=C.increasing_differences)
    m = declared(value, pair=rises).fit_reml(X, y, sample_weight=w)
    assert np.diff(slope(m)).min() > -1e-9
    X, value = banded(X, SIX)
    slow = sg.interaction(value, YEAR, constraint=C.max_step(0.02))
    m = declared(value, pair=slow).fit_reml(X, y, sample_weight=w)
    steps = np.outer(np.diff(slope(m, SIX)), np.array([2019.0, 2023.0]) - X["year"].mean())
    assert np.log(0.98) - 1e-9 < steps.min() and steps.max() < np.log(1.02) + 1e-9
    assert steps.max() > 0.015  # Unconstrained fit moves by ~3%, so the rule binds.


def test_select_can_take_the_varying_part_away(data):
    X, y, w = data
    strong = {"value:year": 1e9}
    straight, gone = (
        declared(sg.s("value", k=10, select=select), spline_penalty={"value": 1.0, **strong})
        for select in (False, True)
    )
    line = slope(straight.fit(X, y, sample_weight=w))
    assert np.ptp(line) > 0.02 and np.max(np.abs(np.diff(line, 2))) < 1e-6
    assert np.ptp(slope(gone.fit(X, y, sample_weight=w))) < 0.01 * np.ptp(line)


def test_the_pair_is_fitted_in_the_mean_and_the_scale():
    X, _, _ = book(6000)
    r = np.random.default_rng(4)
    shape = np.exp(1.0 - 0.5 * trend(X["value"]) * (X["year"] - 2021.0))
    y = r.gamma(shape, np.exp(1.0 + trend(X["value"]) * (X["year"] - 2021.0)) / shape)
    family, value = sg.GammaLS(), sg.s("value", k=8)
    terms = [value, YEAR, sg.interaction(value, YEAR)]
    exact, binned = (
        SuperLSS(family, family.mean(*terms), family.scale(*terms), discrete=discrete).fit_reml(X, y)
        for discrete in (False, True)
    )  # fmt: skip
    for name in exact.parameter_names_:
        a, b, c = (exact.predict_link(grid(t))[name].to_numpy() for t in (2020, 2022, 2026))
        assert np.ptp(b - a) > 0.01
        assert np.allclose(c - b, 2.0 * (b - a), rtol=0.0, atol=1e-9)
        assert np.allclose(binned.predict_link(grid(2022))[name], b, rtol=0.0, atol=1e-6)


def test_folds_by_year_hold_only_what_two_years_can_say(data):
    X, y, w = data
    two = X["year"] < 2021.0
    X, y, w = X[two].reset_index(drop=True), y[two], w[two]
    value = sg.s("value", k=8)
    without, *beside = (
        sg.cross_validate(
            SuperGLM(family="poisson", terms=[value, sg.cat("area"), *terms]), X, y,
            cv=LeaveOneGroupOut(), groups=X["year"], sample_weight=w, fit_mode="fit_reml",
        ).fold_scores["deviance"]
        for terms in ([YEAR], *([year, sg.interaction(value, year)] for year in (YEAR, stated())))
    )  # fmt: skip
    assert np.allclose(beside, [without] * 2, rtol=1e-9)


def test_dropping_a_parent_drops_the_pair(data, fitted):
    X, y, w = data
    kept = {"value": fitted.reml_diagnostics()["lambdas"]["value"]}
    terms = [sg.s("value", k=10), sg.cat("area")]
    reduced = SuperGLM(family="poisson", terms=terms, spline_penalty=kept)
    reduced.fit(X, y, sample_weight=w)
    row = fitted.drop1(X, y, sample_weight=w).set_index("feature").loc["year"]
    assert np.isclose(row["deviance_reduced"], reduced.result.deviance, rtol=1e-9)


# ── Reading and plotting the slope ────────────────────────────────────────

FRAME = [
    "x", "per", "total_relativity", "log_total_relativity", "se_log_total_relativity",
    "extra_relativity", "log_extra_relativity", "se_log_extra_relativity",
]  # fmt: skip


def by_coefficient(m, change):
    """Finite-difference sensitivity of ``change(model)`` to each coefficient in ``m``."""
    at, beta, moved = change(m), m.result.beta, pickle.loads(pickle.dumps(m))
    rows = np.empty((len(beta), *at.shape))
    for j, nudge in enumerate(1e-4 * np.eye(len(beta))):
        moved._result = dataclasses.replace(m.result, beta=beta + nudge)
        rows[j] = (change(moved) - at) / 1e-4
    return rows


def by_prediction(m, X, w, values, curve="value", step=1.0):
    """Compute total and extra slopes and their delta-method standard errors directly from ``predict``."""
    at = pd.concat([*(X.assign(**{curve: value}) for value in values), X])
    at = pd.concat([at, at.assign(year=at["year"] + step)])
    row, at = at.groupby([*at], sort=False).ngroup().to_numpy(), at.drop_duplicates()

    def change(model):
        now, later = np.log(model.predict(at))[row].reshape(2, -1, len(X))
        *slopes, average = (later - now) @ w / w.sum()
        return np.array([slopes, np.subtract(slopes, average)])

    rows, (covariance, _) = by_coefficient(m, change), m._coef_covariance
    errors = np.sqrt(np.einsum("jpi,jk,kpi->pi", rows, covariance, rows))
    return dict(zip(("total", "extra"), zip(change(m), errors)))


def with_others(X, y):
    """Add mileage, driver age and ordered power columns with their own yearly trends."""
    r = np.random.default_rng(8)
    miles = r.gamma(3.0, 4.0, len(X)) + (X["year"] - 2019.0)
    age, power = r.uniform(18.0, 80.0, len(X)).round(), r.integers(0, 6, len(X))
    rise = 0.004 * np.maximum(age - 40.0, 0.0) + 0.05 * np.maximum(power - 2, 0)
    power = np.array(POWERS)[power]
    return X.assign(miles=miles, age=age, power=power), y * np.exp(rise * (X["year"] - 2021.0))


MILES, AGE, AREA = sg.term("miles", Numeric()), sg.s("age", k=6), sg.cat("area")
POWERS = [f"P{i}" for i in range(6)]


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside every kind of pair"])
@pytest.mark.parametrize("months", [False, True], ids=["years", "months, binned"])
def test_the_slope_read_is_what_a_step_does_to_the_predictions(beside, months, monkeypatch):
    # Force three row chunks (the final chunk shorter) to exercise chunked averaging.
    monkeypatch.setattr("superglm.features.interaction._TENSOR_SCORE_CHUNK_SIZE", 200)
    X, y, w = book(500)
    X, y = with_others(X, y)
    step = 10.0 if months else 1.0
    if months:
        X["year"] = 12.0 * (X["year"] - 2019.0)
    value = sg.s("value", k=10)
    grouping = sg.collapse_levels(list("ABC"), groups={"A or B": ["A", "B"]})
    area = sg.cat("area", grouping=grouping)
    power = sg.term("power", sg.OrderedCategorical(order=POWERS, basis=sg.Spline(k=5)))
    terms = [value, YEAR, area, sg.interaction(value, YEAR)]
    if beside:
        terms += [MILES, AGE, power, sg.interaction(YEAR, MILES), sg.interaction(YEAR, area)]
        terms += [sg.interaction(AGE, YEAR), sg.interaction(power.above("P2"), YEAR)]
        terms += [sg.interaction(sg.NumericInteraction("year", "year"))]
    # With 12 bins each bin holds several values; averages must still use exact row values.
    m = SuperGLM(family="poisson", terms=terms, discrete=months, n_bins=12)
    m.fit_reml(X, y, sample_weight=w)
    for curve in ("value", "age")[: 1 + beside]:
        frame = m.relativities(with_se=True)[f"{curve}:year"]
        assert list(frame.columns) == FRAME and np.all(frame["per"] == step)
        at = frame.iloc[[5, 60, 120, 190]]
        read = by_prediction(m, X, w, at["x"], curve, step)
        # Binned splines centre over bin representatives rather than rows, so check total only.
        for part in ("total", "extra")[: 2 - months]:
            slopes, errors = read[part]
            assert np.allclose(at[f"log_{part}_relativity"], slopes, rtol=0.0, atol=1e-10)
            assert np.allclose(at[f"se_log_{part}_relativity"], errors, rtol=1e-6)
    later = X.assign(year=X["year"] + step)
    dashed = np.average(np.log(m.predict(later) / m.predict(X)), weights=w)
    figure = m.plot("value:year")
    drawn = [line.get_ydata() for line in figure.axes[0].lines]
    assert any(np.allclose(line, np.exp(dashed), rtol=1e-10) for line in drawn)
    assert figure.axes[0].get_ylabel().endswith(f" {step:g}")
    others = [name for name in m._interaction_specs if name != "value:year"]
    assert all(name in said(figure) for name in others)
    if not (beside or months):
        assert np.isclose(dashed, step * coefficient(m, "year"), rtol=1e-10)


def test_a_curve_of_the_number_for_each_area_is_named_as_left_out(data):
    X, y, w = data
    value, by_area = sg.s("value", k=10), sg.interaction(sg.FactorSmooth("year", group="area", k=5))
    m = SuperGLM(family="poisson", terms=[value, YEAR, sg.interaction(value, YEAR), by_area])
    m.fit_reml(X, y, sample_weight=w)
    frame = m.relativities()["value:year"]
    own = frame["log_total_relativity"] - frame["log_extra_relativity"]
    assert np.allclose(own, coefficient(m, "year"), rtol=0.0, atol=1e-12)
    assert f"without {by_area.name}" in said(m.plot("value:year"))


@pytest.mark.parametrize("why", ["no finite trend", "sold in one year", "a cap holds its trend"])
def test_an_area_that_states_no_trend_is_left_out_of_every_average(data, why):
    """Check that levels without an identified trend are excluded from all slope averages.

    If this failed, a separated or single-year factor level would corrupt the
    reported total slope, its standard errors or the plot caption; when a cap
    stabilises the level, its rows rejoin the average.
    """
    X, y, w = data
    small = X.index < 40
    X = X.assign(year=X["year"] - 2021.0, area=np.where(small, "Z", X["area"]))
    X["age"] = np.where(small, 75.0, np.random.default_rng(8).uniform(18.0, 80.0, len(X)).round())
    if why == "sold in one year":
        X.loc[small, "year"] = 2.0
    else:
        y = np.where(small, X["year"] == 2.0, y)
    capped = why == "a cap holds its trend"
    area = sg.cat("area", constraint=C.cap(0.2, 5.0).with_interactions if capped else None)
    pairs = [sg.interaction(value := sg.s("value", k=10), YEAR), sg.interaction(YEAR, area)]
    m = SuperGLM(
        family="poisson", terms=[value, YEAR, area, AGE, *pairs, sg.interaction(AGE, YEAR)]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit_reml(X, y, sample_weight=w)
    counted = np.ones(len(X), dtype=bool) if capped else ~small
    at = m.relativities(with_se=True)["value:year"].iloc[[60, 120]]
    slopes, errors = by_prediction(m, X[counted], w[counted], at["x"])["total"]
    assert np.allclose(at["log_total_relativity"], slopes, rtol=0.0, atol=1e-10)
    assert np.allclose(at["se_log_total_relativity"], errors, rtol=1e-6)
    assert ("area 'Z'" in said(m.plot("value:year"))) is not capped


def test_two_stretches_of_a_curve_are_read_as_one_slope(data):
    """Check that two stretched pairs on the same curve and number report the combined slope
    without listing each other as averaged-over partner terms in the plot caption."""
    X, y, w = data
    value = sg.s("value", k=10)
    cheap = sg.interaction(value.below(20), YEAR, name="cheap")
    dear = sg.interaction(value.above(20), YEAR, name="dear")
    m = SuperGLM(family="poisson", terms=[value, YEAR, sg.cat("area"), cheap, dear])
    m.fit_reml(X, y, sample_weight=w)
    for name, other in (("cheap", "dear"), ("dear", "cheap")):
        at = m.relativities(with_se=True)[name].iloc[[5, 60, 120, 190]]
        slopes, errors = by_prediction(m, X, w, at["x"])["total"]
        assert np.allclose(at["log_total_relativity"], slopes, rtol=0.0, atol=1e-10)
        assert np.allclose(at["se_log_total_relativity"], errors, rtol=1e-6)
        assert other not in said(m.plot(name))


def test_every_reader_gives_the_same_slope(data, fitted):
    frame = fitted.relativities(with_se=True)["value:year"]
    read = fitted.term_inference("value:year")
    drawn = fitted.plot_data("value:year")
    assert (read.kind, drawn["plot_kind"], read.per) == ("spline_numeric",) * 2 + (1.0,)
    pd.testing.assert_frame_equal(drawn["effect"], frame, check_exact=True)
    assert len(fitted.plot_data("value:year", n_points=50)["effect"]) == 50
    for name in set(FRAME) - {"per"}:
        assert np.array_equal(getattr(read, name), frame[name]), name
    assert not any(name.startswith("se_") for name in fitted.relativities()["value:year"])
    own = fitted.reconstruct_feature("value:year")
    assert own["centre"] == round(data[0]["year"].mean(), 9)
    at = np.interp(own["x"], frame["x"], frame["log_extra_relativity"])
    assert np.allclose(own["log_relativity_per_unit"], at, rtol=0.0, atol=1e-4)


def drawn_by(m, name, engine, **options):
    """Plot ``name`` with ``engine`` and extract plotted lines, band edges, visible text and figure."""
    if engine == "plotly":
        pytest.importorskip("plotly")
    figure = m.plot(name, engine=engine, **options)
    if engine == "plotly":
        lines = [np.asarray(trace.y) for trace in figure.data if not trace.fill]
        edges = [np.asarray(trace.y) for trace in figure.data if trace.fill]
        words = [figure.layout.title.text.replace("<br>", " "), figure.layout.yaxis.title.text]
        words += [trace.name for trace in figure.data if trace.name]
    else:
        ax = figure.axes[0]
        lines = [line.get_ydata() for line in ax.lines]
        edges = [path.vertices[:, 1] for band in ax.collections for path in band.get_paths()]
        words = [ax.get_ylabel(), *ax.get_legend_handles_labels()[1], said(figure)]
    return lines, edges, " ".join(words), figure


@pytest.mark.parametrize(("curve", "period"), [("value", None), ("month", 12)])
def test_a_step_of_a_varying_trend_has_the_trends_own_error(curve, period) -> None:
    """Check a one-year ``predict_link`` step against the pair's ``relativities(with_se=True)``.

    If this failed, stepping the numeric term by one in ``predict_link`` or
    ``term_contributions`` would disagree with the slope and standard error
    reported for an open or closed curve, or attribute part of the step to the
    unchanged curve.
    """
    rng = np.random.default_rng(5)
    X = pd.DataFrame(
        {"value": rng.uniform(5.0, 60.0, 3000), "year": rng.integers(2018, 2024, 3000)}
    )
    X["month"] = rng.uniform(0.0, 12.0, len(X))
    y = rng.poisson(np.exp(0.002 * X["value"] * (X["year"] - 2020) + 0.3 * np.cos(X["month"])))
    model = SuperGLM(
        family="poisson",
        features={curve: sg.Spline(kind="cr", k=6, period=period), "year": Numeric()},
        interactions=[(curve, "year")],
    ).fit_reml(X, y.astype(float))
    trend = model.relativities(with_se=True)[f"{curve}:year"]
    rows = pd.DataFrame({curve: trend["x"], "year": 2021.0})
    step, error = model.predict_link(rows, reference=rows.assign(year=2020.0), se_fit=True)
    np.testing.assert_allclose(step, trend["log_total_relativity"], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(error, trend["se_log_total_relativity"], rtol=1e-8)
    parts = model.term_contributions(rows, reference=rows.assign(year=2020.0))
    np.testing.assert_allclose(parts.sum(axis=1), step, rtol=0.0, atol=1e-10)
    assert np.all(parts[curve] == 0.0)


@pytest.mark.parametrize("engine", ["matplotlib", "plotly"])
def test_the_plot_draws_the_slope_and_its_band(fitted, engine):
    frame = fitted.relativities(with_se=True)["value:year"]
    log, se = frame["log_total_relativity"], frame["se_log_total_relativity"]
    for options, level in (({}, 95), ({"alpha": 0.2}, 80)):
        lines, edges, words, _ = drawn_by(fitted, "value:year", engine, **options)
        assert any(
            len(line) == len(log) and np.allclose(line, np.exp(log), rtol=1e-12) for line in lines
        )
        z = norm.ppf(0.5 + level / 200.0)
        for edge in (np.exp(log - z * se), np.exp(log + z * se)):
            near = [np.isclose(line[:, None], edge, rtol=1e-12).any(axis=0).all() for line in edges]
            assert any(near)
        assert f"{level}% pointwise CI" in words
    assert not drawn_by(fitted, "value:year", engine, ci=None)[1]
    # Only the average horizontal line is dashed (1.0 is dotted), matching the caption.
    if engine == "matplotlib":
        lines = fitted.plot("value:year", engine=engine).axes[0].lines
        level = [line for line in lines if np.ptp(line.get_ydata()) == 0]
        assert sorted(line.get_linestyle() for line in level) == ["--", ":"]
    with pytest.raises(NotImplementedError, match="pointwise"):
        fitted.plot("value:year", engine=engine, ci="simultaneous")


@pytest.fixture(scope="module")
def tailed(data):
    X, y, w = data
    tail = X.assign(value=np.where(X.index == 0, 1e9, X["value"]))
    return tail, w, declared().fit_reml(tail, y, sample_weight=w)


@pytest.mark.parametrize("engine", ["matplotlib", "plotly"])
def test_rows_put_a_strip_under_the_plot_and_end_its_axis(tailed, engine):
    """Check that supplying ``X`` adds a density strip and trims the axis to 0.1%–99.9% quantiles,
    even when a single extreme outlier would otherwise empty an even grid over the bulk."""
    if engine == "plotly":
        pytest.importorskip("plotly")
    tail, w, m = tailed
    w = np.where(tail["value"] > 40.0, 1e-4 * w, w)
    order = np.argsort(tail["value"].to_numpy(), kind="stable")
    share = np.cumsum(w[order]) / w.sum()
    first, last = tail["value"].to_numpy()[order][np.searchsorted(share, [0.001, 0.999])]
    figure = m.plot("value:year", X=tail, sample_weight=w, engine=engine)
    if engine == "matplotlib":
        assert len(figure.axes) == 2
        lines = [line.get_data() for line in figure.axes[0].lines]
    else:
        assert "yaxis2" in figure.layout
        lines = [(np.asarray(t.x), t.y) for t in figure.data if t.name == "Relativity"]
    x = max((line[0] for line in lines), key=len)
    assert first <= x.min() < x.max() <= last and np.ptp(x) > 0.9 * (last - first)
    drawn = [line for at, line in lines if len(at) == len(x)]
    assert any(np.allclose(line, np.exp(slope(m, x)), rtol=1e-10) for line in drawn)


def test_a_stretch_is_read_where_it_applies(data, below_20):
    X, m = data[0], below_20
    frame, own = m.relativities()["value:year"], coefficient(m, "year")
    assert np.ptp(frame["x"]) == np.ptp(X["value"])  # Plotted across the whole curve range.
    above = frame["x"] >= 20.0
    assert np.allclose(frame["log_extra_relativity"][above], 0.0, rtol=0.0, atol=1e-12)
    assert np.allclose(frame["log_total_relativity"], slope(m, frame["x"]), rtol=0.0, atol=1e-10)
    assert abs(frame["log_total_relativity"][0] - own) > 0.005


@pytest.mark.parametrize("engine", ["matplotlib", "plotly"])
def test_a_banding_is_read_level_by_level(data, in_four, engine):
    if engine == "plotly":
        pytest.importorskip("plotly")
    (_, _, w), (X, m) = data, in_four
    frame = m.relativities(with_se=True)["value:year"]
    assert list(frame["x"]) == FOUR
    for part, (slopes, errors) in by_prediction(m, X, w, FOUR).items():
        assert np.allclose(frame[f"log_{part}_relativity"], slopes, rtol=0.0, atol=1e-10)
        assert np.allclose(frame[f"se_log_{part}_relativity"], errors, rtol=1e-6)
    assert np.all(np.diff(frame["log_total_relativity"]) > 0.0)
    share = pd.Series(w).groupby(X["value"]).sum().reindex(FOUR) / w.sum()
    average = coefficient(m, "year")
    assert np.isclose(share @ frame["log_total_relativity"].to_numpy(), average, rtol=1e-10)
    figure = m.plot("value:year", X=X, sample_weight=w, engine=engine)
    if engine == "plotly":
        (dashed,) = (shape.y0 for shape in figure.layout.shapes if shape.line.dash == "dash")
        assert np.isclose(dashed, np.exp(average), rtol=1e-12)
        (marks,) = (trace for trace in figure.data if trace.name == "Relativity")
        z = norm.ppf(0.975)
        upper = np.exp(frame["log_total_relativity"] + z * frame["se_log_total_relativity"])
        assert np.allclose(marks.y + marks.error_y.array, upper, rtol=1e-12)
        (strip,) = (trace.y for trace in figure.data if trace.type == "bar")
        assert np.allclose(np.divide(strip, np.sum(strip)), share, rtol=1e-12)


@pytest.mark.parametrize(
    "z, step",
    [
        (np.arange(2012, 2024), 1.0),
        (np.arange(50, 231), 10.0),
        (np.linspace(50_000, 1_000_000, 400), 100_000.0),
        (np.linspace(-0.1, 0.1, 50), 0.01),
        (np.array([0, 0, 0, 0, 1]), 1.0),
        (np.array([13.503949729988793, 33.50394972998879]), 10.0),
    ],
    ids=["years", "Bonus-Malus", "sum insured", "price change", "yes or no", "ten less a rounding"],
)
def test_the_step_is_a_round_number_the_column_spans(z, step):
    from superglm.features.numeric import number_scale

    assert number_scale(z.astype(float), None).step == step


def test_the_centre_prints_as_a_year():
    from superglm.features.numeric import number_scale

    r = np.random.default_rng(1)
    years = np.repeat(np.arange(2019.0, 2024.0) + 0.1, 400_003)
    centre = number_scale(r.permutation(years), None).centre
    assert repr(centre) == "2021.1"


def test_errors_are_blank_where_they_would_not_be_the_models(data, one_year):
    from superglm.editor import EditorSession

    X, y, w = data
    short = declared(sg.s("value", k=4), stated()).fit_reml(X, y, sample_weight=w)
    session = EditorSession.from_model(short)
    session.set_values("area", [1], [session.terms["area"].edited_log_effect[1] + 0.3])
    edited = session.to_model()
    value = sg.s("value", k=10, constraint=Constraint.postfit.increasing)
    repaired = declared(value).fit_reml(X, y, sample_weight=w).monotonize(X, w)
    for m, words, size in ((edited, "reference-only", 3), (repaired, "shape projection", 9)):
        with pytest.warns(UserWarning, match=words):
            frame = m.relativities(with_se=True)["value:year"]
        assert list(frame.columns) == [name for name in FRAME if not name.startswith("se_")]
        with pytest.warns(UserWarning, match=words):
            read = m.term_inference("value:year")
        assert read.se_log_total_relativity is None and read.se_log_extra_relativity is None
        # Summary keeps one row for the pair even when k - 1 equals the number of numeric endpoints.
        (row,) = (row for row in m.summary()._coef_rows if row.name.startswith("value:year"))
        assert (row.name, row.n_params) == ("value:year", size)

    # Strong selection penalty zeros every term, leaving zero log slopes and zero SEs.
    m = declared(selection_penalty=1e6).fit(X, y, sample_weight=w)
    assert np.all(m.relativities(with_se=True)["value:year"].filter(like="log_") == 0.0)

    X, _, w, m = one_year
    with pytest.warns(UserWarning, match="'value:year'"):
        robust = m.relativities(with_se=True, covariance=m.sandwich_covariance())["value:year"]
    for frame in (robust, m.relativities(with_se=True)["value:year"]):
        assert frame.filter(like="se_").isna().all(axis=None)
        assert np.allclose(frame["extra_relativity"], 1.0, rtol=0.0, atol=1e-12)
    m.plot("value:year", X=X, sample_weight=w)


@pytest.fixture(scope="module")
def without_own_trend(data):
    X, y, w = data
    each_year = X.assign(calendar=X["year"].astype(int).astype(str))
    fits = []
    for frame, beside in ((each_year, [sg.cat("calendar")]), (X.assign(year=X["value"] - 1.0), [])):
        value = sg.s("value", k=10)
        m = SuperGLM(family="poisson", terms=[value, YEAR, sg.interaction(value, YEAR), *beside])
        fits.append(m.fit_reml(frame, y, sample_weight=w))
    return fits


@pytest.mark.parametrize("engine", ["matplotlib", "plotly"])
def test_where_another_term_holds_the_numbers_own_trend_the_extra_is_read(
    without_own_trend, engine
):
    """Check extra-only reporting and plotting when another term absorbs the overall trend.

    If this failed, plots beside a year factor or collinear column would show a
    misleading arbitrary overall level or clipped captions instead of the extra relativity.
    """
    for m in without_own_trend:
        for covariance in (None, m.sandwich_covariance()):
            read = m.relativities(with_se=True, covariance=covariance)["value:year"]
            assert read["se_log_total_relativity"].isna().all()
            assert read["se_log_extra_relativity"].between(0.0, 1.0, inclusive="neither").all()
        assert np.isnan(m.term_inference("value:year").se_log_total_relativity).all()
        read = m.relativities(with_se=True)["value:year"]
        lines, edges, words, figure = drawn_by(m, "value:year", engine)
        along = [line for line in lines if len(line) == len(read)]
        assert any(np.allclose(line, read["extra_relativity"], rtol=1e-12) for line in along)
        upper = read["log_extra_relativity"] + norm.ppf(0.975) * read["se_log_extra_relativity"]
        near = [np.isclose(line[:, None], np.exp(upper), rtol=1e-12).any(axis=0) for line in edges]
        assert any(found.all() for found in near)
        assert "extra relativity" in words and "averaged over" not in words
        if engine == "plotly":
            assert not [shape for shape in figure.layout.shapes if shape.line.dash == "dash"]
            assert not figure.layout.updatemenus  # Scale buttons would overlap the caption.
            assert max(map(len, figure.layout.title.text.split("<br>"))) < 100
        else:
            assert all(text.get_window_extent().x1 < figure.bbox.x1 for text in figure.texts)


def test_a_distributional_model_says_a_pair_with_a_number_is_a_slope():
    X, y, _ = book(2000)
    family, value = sg.GammaLS(), sg.s("value", k=6)
    pairs = sg.interaction(YEAR, AREA), sg.interaction(value, YEAR)
    m = SuperLSS(family, family.mean(value, YEAR, AREA, *pairs), family.scale(YEAR))
    m.fit_reml(X, np.maximum(y, 0.1))
    with pytest.raises(NotImplementedError, match="slope.*'year'.*'value'"):
        m.plot("mean", "value:year")
    tables = m.rating_table_payload(X)
    assert "'year:area' is a NumericCategorical, a slope of a number" in tables.omitted["mean"]
    assert "Relativity ^ year" in tables.blocks()["scale:year"].note


# ── Rating tables ─────────────────────────────────────────────────────────


def shown(cell):
    """Return the float value as rounded by an Excel cell's number format."""
    decimals, _, power = cell.number_format.partition(".")[2].partition("E")
    return float(format(cell.value, f".{len(decimals)}{'e' if power else 'f'}"))


def rated(path, X, shown=shown, **groups):
    """Score ``X`` using only the cell values and block notes in an exported workbook.

    ``groups`` maps raw factor levels to grouped display labels where applicable;
    ``shown`` extracts a cell's numeric value (rounding to the sheet's display format by default).
    """
    sheet = openpyxl.load_workbook(path).worksheets[0]
    columns = {name: X[name].to_numpy() for name in X}
    total = np.full(len(X), shown(sheet["C2"]))
    for head in [c for row in sheet.iter_rows() for c in row if c.value == "Relativity"]:
        key = sheet.cell(head.row, head.column - 1)
        factors = {}
        while key.offset(1 + len(factors)).value is not None:
            row = 1 + len(factors)
            factors[str(key.offset(row).value)] = shown(head.offset(row))
        at = columns.get(key.value)
        if "per_unit" in factors:
            factor = factors["per_unit"]
        else:
            factor = np.array([factors[v if v in factors else groups[v]] for v in at])
        note = key.offset(-1).value or ""
        rule, taken = note.partition("Relativity ^ ")[2].partition(",")[0], dict(columns)
        for number, low, high, level in re.findall(r"'(\w+)' to (\S+) to (\S+) at (\w+)", note):
            held = np.clip(taken[number], float(low), float(high))
            taken[number] = np.where(at == level, held, taken[number])
        total *= factor ** (eval(rule, {}, taken) if rule else 1.0)
    return total


@pytest.mark.parametrize("pairs", [(), ("year",), ("year", "insured")])
def test_next_year_is_rated_from_the_workbooks_own_words(tmp_path, pairs):
    X, y, w = book()
    X, bands = banded(X, FOUR)
    X["insured"] = np.random.default_rng(9).lognormal(12.0, 0.8, len(X)).round()
    if pairs == ("year",):
        X["year"] -= 2026.0  # Shift below zero to exercise the ``+`` sign in the power note.
    number = {"year": YEAR, "insured": sg.term("insured", Numeric())}
    beside = [number[name] for name in dict.fromkeys(("year", *pairs))]
    crossed = [sg.interaction(bands, number[name]) for name in pairs]
    m = SuperGLM(family="poisson", terms=[bands, *beside, sg.cat("area"), *crossed])
    m.fit_reml(X, y, sample_weight=w)
    m.export_rating_tables(tmp_path / "tables.xlsx", X, y, sample_weight=w)
    later = X.assign(year=X["year"].max() + 1.0)
    # Large insured amounts magnify rounding in the tenth decimal place of insured's per-unit factor.
    rtol = 1e-3 if "insured" in pairs else 2e-6
    off = rated(tmp_path / "tables.xlsx", later) / m.predict(later)
    assert np.allclose(off, 1.0, rtol=rtol)
    # That rounding factor cancels across bands, so relative pricing between bands stays tight.
    other = later.assign(value=np.roll(later["value"], 1))
    assert np.allclose(off, rated(tmp_path / "tables.xlsx", other) / m.predict(other), rtol=3e-6)


@pytest.mark.parametrize("beside", [True, False], ids=["a channel by value", "no other pair"])
def test_exact_bands_hold_at_both_ends_of_the_number_beside_every_partner(beside):
    """Check that exact rating bands stay within their error limits at training ends, boundary ends
    and the average year, including beside a categorical partner observed only in early years."""
    X, _, w = book(6000, seed=4)
    r = np.random.default_rng(11)
    X["channel"] = np.where((X["year"] < 2021) & (r.uniform(size=len(X)) < 0.6), "new", "old")
    away = X["value"] - 20.0
    eta = 0.006 * away + (0.04 + 0.007 * away) * (X["year"] - 2021.0)
    y = r.poisson(20.0 * w * np.exp(eta + 0.022 * away * (X["channel"] == "new"))) / (20.0 * w)
    value, channel = sg.s("value", k=8), sg.cat("channel", base="old")
    year = sg.term("year", Numeric(boundary=(2022, 2030)))
    pairs = [sg.interaction(value, year), sg.interaction(value, channel)][: 1 + beside]
    m = SuperGLM(family="poisson", terms=[value, year, channel, *pairs])
    m.fit_reml(X, y, sample_weight=w)
    tables = m.rating_table_payload(
        X, y, sample_weight=w, bin_strategy="exact", band_se=0.5, band_max_error=0.1,
        impact_bins=(),
    )  # fmt: skip
    main = {
        block.name: block.table.set_index(block.name)["Relativity"] for block in tables.main_effects
    }
    pair, *by_channel = tables.interactions
    values = np.unique(X["value"])
    lower = [float(key[1:].partition(",")[0]) for key in main["value"].index]
    band = np.searchsorted(lower, values, side="right") - 1
    along = [
        j for g in m._groups if g.feature_name.startswith("value") for j in range(g.start, g.end)
    ]
    covariance = m._coef_covariance[0][np.ix_(along, along)]
    for name in ("old", "new"):
        for t in (2019.0, pair.centre, 2022.0, 2023.0, 2030.0):
            total = tables.base_relativity * main["year"].iloc[0] ** t * main["channel"][name]
            total = total * main["value"].to_numpy()[band]
            total *= pair.table["Relativity"].to_numpy()[band] ** ((t - pair.centre) / pair.per)
            for block in by_channel:
                total *= block.table[name].to_numpy()[band]
            at = grid(t, values).assign(channel=name)
            rows = by_coefficient(m, lambda model: np.log(model.predict(at)))[along]
            error = np.sqrt(np.einsum("ji,jk,ki->i", rows, covariance, rows))
            limit = np.minimum(0.5 * error, np.log(1.1))
            assert np.all(np.abs(np.log(total / m.predict(at))) < limit + 1e-9)
    assert len(lower) < 0.8 * len(values)


@pytest.mark.parametrize("strategy", ["exposure_quantile", "exact"])
@pytest.mark.parametrize("model", ["fitted", "below_20"])
def test_the_impact_sheet_reads_the_table_that_is_exported(data, model, strategy, request):
    (X, y, w), m = data, request.getfixturevalue(model)
    options = {"sample_weight": w, "n_bins": 60, "bin_strategy": strategy}
    tables = m.rating_table_payload(X, y, impact_bins=(20,), **options)
    assert set(tables.discretization_impact["feature"]) == {"value", "value:year"}
    assert {row.term: row.kind for row in tables.summary.terms}["value:year"] == "smooth"
    main = {b.name: b.table.set_index(b.name)["Relativity"] for b in tables.main_effects}
    pair = tables.interactions[0]
    lower = np.array([float(key[1:].partition(",")[0]) for key in pair.table["value"]])
    factor = pair.table["Relativity"].to_numpy()
    if model == "below_20":
        assert 20.0 in lower and np.all(factor[lower >= 20.0] == 1.0)
    assert np.all(factor[lower < 12.0] < 1.0)
    sheet = tables.discretization_impact.query("exported and feature == 'value:year'")
    assert list(sheet["actual_bins"]) == [len(factor)]
    impact = m.discretization_impact(X, y, features=["value", "value:year"], **options)
    row = np.searchsorted(lower, X["value"], side="right") - 1
    total = tables.base_relativity * main["value"].to_numpy()[row] * X["area"].map(main["area"])
    total *= main["year"].iloc[0] ** X["year"] * factor[row] ** (X["year"] - pair.centre)
    assert np.allclose(impact.predictions, total, rtol=1e-10)


def test_a_number_by_a_factor_is_rated_from_the_workbook_too(tmp_path, data):
    """Check workbook rating of numeric-by-factor interactions with grouped and separated levels.

    If this failed, exported factor relativities would reflect year 0 instead of
    the average year, or separated levels would omit their observed-range note.
    """
    X, y, w = data
    insured = np.random.default_rng(9).lognormal(12.0, 0.8, len(X)).round()
    area = np.where((X["area"] == "A") & (X["year"] < 2022), "D", X["area"])
    X, y = X.assign(area=area, insured=insured), np.where(area == "D", 0.0, y)
    grouping = sg.collapse_levels(list("ABCD"), groups={"A or B": ["A", "B"]})
    insured, area = sg.term("insured", Numeric()), sg.cat("area", base="C", grouping=grouping)
    pairs = [sg.interaction(YEAR, area), sg.interaction(insured, area)]
    with pytest.warns(UserWarning, match="separat"):
        m = SuperGLM(family="poisson", terms=[YEAR, insured, area, *pairs])
        m.fit(X, y, sample_weight=w)
    path, sold = tmp_path / "tables.xlsx", X[X["area"] != "D"].assign(year=2024.0)
    groups, own = dict.fromkeys("AB", "A or B"), {}
    for centering in ("native", "mean"):
        m.export_rating_tables(path, X, y, sample_weight=w, centering=centering)
        assert np.allclose(rated(path, sold, **groups), m.predict(sold), rtol=1e-3)
        # Six-decimal rounding at separated level D gives an absolute tolerance of 1e-5.
        assert np.allclose(rated(path, X, **groups), m.predict(X), rtol=1e-3, atol=1e-5)
        tables = m.rating_table_payload(X, y, sample_weight=w, centering=centering)
        (table,) = (block.table for block in tables.main_effects if block.name == "area")
        own[centering] = table.set_index("area")["Relativity"][list("ABC")]
    by_year, by_insured = tables.interactions
    assert (by_year.per, by_insured.per) == (1.0, 100_000.0)
    assert "'year' to 2019 to 2021 at D" in by_year.note
    # Main-effect area factors must match predictions at the average year and sum insured.
    at = pd.DataFrame({"year": by_year.centre, "insured": by_insured.centre, "area": list("ABC")})
    apart = m.predict(at) / m.predict(at.assign(area="C"))
    assert np.allclose(own["native"], apart, rtol=1e-9)
    assert np.allclose(own["mean"], apart / np.sqrt(apart[0]), rtol=1e-9)


def beside_a_held_level(centre, held, semantics):
    """Fit a weighted Poisson model with a factor and two per-level numeric slopes, including one held level.

    ``x`` spans ``centre - 3`` to ``centre + 3`` with weights increasing in ``x``; level ``b``
    appears only at the two outermost values on one side (high if ``held > 0``, low otherwise)
    with zero response at the extreme, so its ``x`` range is held.
    """
    rng = np.random.default_rng(705)
    step = np.repeat(np.arange(-3, 4), 200)
    g = rng.choice(["a", "c"], step.size)
    g[(step == 2 * held) & (np.arange(step.size) % 5 == 0)] = "b"
    g[(step == 3 * held) & (np.arange(step.size) % 5 == 0)] = "b"
    X = pd.DataFrame({"x": step + centre, "z": rng.normal(size=step.size) - 1.0, "g": g})
    w = 4.0 + step
    y = rng.poisson(w * np.exp(-0.4 + 0.12 * step + 0.2 * X["z"] + 0.3 * (g == "c"))) / w
    y[(g == "b") & (step == 3 * held)] = 0.0
    x, z, factor = sg.term("x", Numeric()), sg.term("z", Numeric()), sg.cat("g", base="a")
    terms = [x, z, factor, sg.interaction(x, factor), sg.interaction(z, factor)]
    m = SuperGLM(family="poisson", terms=terms, selection_penalty=0.0, weight_semantics=semantics)
    with pytest.warns(UserWarning, match="separat"):
        m.fit(X, y, sample_weight=w)
    mass = w if semantics == "frequency" else None
    at = {name: np.average(X[name], weights=mass) for name in ("x", "z")}
    return X, y, w, m, pd.DataFrame({**at, "g": ["a", "b", "c"]})


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
@pytest.mark.parametrize("held", [1, -1], ids=["held above", "held below"])
@pytest.mark.parametrize("centre", [0.0, -30.0, 2020.0])
def test_every_reader_of_a_factor_beside_its_own_slopes_agrees_with_predict(
    tmp_path, centre, held, semantics
):
    """Exported rating tables (including exports on a row subset) must multiply back to ``predict`` inside and beyond a held level's range, and every reader and editor update must match ``predict`` and its standard errors at the numeric training averages."""
    from superglm.editor import edit

    X, y, w, m, at = beside_a_held_level(centre, held, semantics)
    for centering, rows in (("native", slice(None)), ("mean", slice(900, None))):
        options = {"sample_weight": w[rows], "centering": centering, "impact_bins": ()}
        m.export_rating_tables(tmp_path / "t.xlsx", X[rows], y[rows], **options)
        beyond = pd.concat([X, X.assign(x=X["x"] + 9.0), X.assign(x=X["x"] - 9.0)])
        total = rated(tmp_path / "t.xlsx", beyond, shown=lambda cell: cell.value)
        assert np.allclose(total, m.predict(beyond), rtol=1e-8)

    def of_summary(model):
        rows = [row for row in model.summary()._coef_rows if row.group == "g"]
        return np.array([[row.coef, row.se or np.nan] for row in rows if not row.is_reference])

    def of_predict(model):
        log = np.log(model.predict(at))
        return log[1:] - log[0]

    levels = m.relativities(with_se=True)["g"].set_index("level").loc[["b", "c"]]
    term, evaluated = m.term_inference("g"), m.metrics(X, y, sample_weight=w)
    pearson = evaluated.coefficient_se["x"] / evaluated.coefficient_se_raw["x"]
    effects = m.reconstruct_feature("g")["log_relativities"]
    parts, its_errors = m.term_contributions(at, reference=None, se_fit=True)
    from_base = m.predict_link(at, reference=dict(at.iloc[0]), se_fit=True)[1]
    np.testing.assert_allclose(its_errors["g"][1:], from_base[1:], rtol=1e-7)
    whole = m.term_contributions(beyond, reference=None).sum(axis=1)
    np.testing.assert_allclose(whole, m.predict_link(beyond), atol=1e-8)
    read = of_summary(m)
    for effect in (
        read[:, 0], levels["log_relativity"], term.log_relativity[1:], [effects["b"], effects["c"]],
        parts["g"][1:],
    ):  # fmt: skip
        np.testing.assert_allclose(effect, of_predict(m), rtol=1e-9)
    rows = by_coefficient(m, of_predict)
    error = np.sqrt(np.einsum("ji,jk,ki->i", rows, m._coef_covariance[0], rows))
    for se in (
        read[:, 1], levels["se_log_relativity"], term.se_log_relativity[1:],
        evaluated.feature_se("g")["se_log_relativity"] / pearson,
    ):  # fmt: skip
        # The held level has no finite estimate, so no error.
        np.testing.assert_allclose(se, [np.nan, error[1]], rtol=1e-6)

    session = edit(m, train_data=(X, y, w), with_se=False)
    session.select_indices("g", [[str(v) for v in session.terms["g"].levels].index("c")])
    session.set_value("g", 0.5)
    edited = session.to_model()
    np.testing.assert_allclose(of_predict(edited)[1], 0.5, rtol=1e-9)
    np.testing.assert_allclose(of_summary(edited)[:, 0], of_predict(edited), rtol=1e-9)


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_every_distributional_reader_of_such_a_factor_agrees_with_predict(semantics):
    """``SuperLSS`` readers (``summary()``, ``term_inference()``, ``term_contributions(reference=None)``) and editor updates must evaluate a factor with per-level numeric slopes at the geometry-weighted training average, unchanged by prior weights."""
    from superglm.editor import edit

    rng = np.random.default_rng(11)
    step = np.repeat(np.arange(-3, 4), 200)
    X = pd.DataFrame({"x": step + 2020.0, "g": rng.choice(["a", "b", "c"], step.size)})
    w = 4.0 + step
    log = 0.12 * step + (0.3 + 0.1 * step) * (X["g"] == "c")
    y, family = rng.gamma(2.0 * w, np.exp(log) / (2.0 * w)), sg.GammaLS()
    x, factor = sg.term("x", Numeric()), sg.cat("g", base="a")
    mean = family.mean(x, factor, sg.interaction(x, factor))
    m = SuperLSS(family, mean, family.scale(), weight_semantics=semantics)
    m.fit(X, y, sample_weight=w)
    average = np.average(X["x"], weights=w if semantics == "frequency" else None)
    at = pd.DataFrame({"x": average, "g": ["a", "b", "c"]})

    def of_predict(model):
        log = np.log(np.ravel(model.predict(at)))
        return log - log[0]

    def of_summary(model):
        lines = model.summary()._report.parameters[0].lines
        return {line.name: line.coef for line in reversed(lines)}

    term, read = m.term_inference("mean", "g", simultaneous=False), of_summary(m)
    np.testing.assert_allclose(term.effect, of_predict(m), rtol=1e-9)
    np.testing.assert_allclose([read["b"], read["c"]], of_predict(m)[1:], rtol=1e-9)
    parts = m.term_contributions(at, reference=None)["mean"]
    np.testing.assert_allclose(parts["g"], of_predict(m), rtol=1e-9)
    np.testing.assert_allclose(parts.sum(axis=1), np.log(np.ravel(m.predict(at))), rtol=1e-9)
    session = edit(m, train_data=(X, y, w), with_se=False)
    levels = [str(level) for level in session.terms["mean:g"].levels]
    session.select_indices("mean:g", [levels.index("c")])
    session.set_value("mean:g", 0.5)
    np.testing.assert_allclose(of_predict(session.to_model())[2], 0.5, rtol=1e-9)


# ── Rules and enforced numeric ranges ─────────────────────────────────────


def falling():
    """Synthetic book where claims rise with value initially but turn downward near 20 by 2025."""
    return book(6000, 5, scale=5.0, curve=lambda v: 0.012 * v,
                varies=lambda v: 0.05 - 0.12 / (1.0 + np.exp(-(v - 20.0) / 5.0)))  # fmt: skip


@pytest.mark.parametrize("stretch", [False, True], ids=["whole", "on a stretch"])
def test_a_rule_reaches_every_year_the_number_is_said_to_take(stretch):
    X, y, w = falling()
    value = sg.s("value", k=10, constraint=C.increasing.with_interactions)
    on = value.above(12) if stretch else value
    year = sg.term("year", Numeric(boundary=(2019, 2025)))
    with pytest.warns(UserWarning, match=r"sg\.Numeric\(boundary=\(2019, 2024\)\)") as said:
        near = declared(value, pair=sg.interaction(on, YEAR)).fit_reml(X, y, sample_weight=w)
    assert sum("boundary=" in str(each.message) for each in said) == 1
    with warnings.catch_warnings(record=True) as said:
        far = declared(value, year, sg.interaction(on, year)).fit_reml(X, y, sample_weight=w)
    assert not any("boundary=" in str(each.message) for each in said)
    for m, last in ((near, 2023), (far, 2025)):
        assert min(np.diff(log_at(m, t)).min() for t in range(2019, last + 1)) > -1e-9
    assert np.diff(log_at(near, 2025)).min() < -1e-4


def test_a_boundary_changes_no_fit_without_a_rule(data, fitted, binned):
    X, y, w = data
    year = sg.term("year", Numeric(boundary=(2000, 2030)))
    for plain, discrete in ((fitted, False), (binned, True)):
        wider = declared(year=year, discrete=discrete).fit_reml(X, y, sample_weight=w)
        assert np.array_equal(plain.predict(X), wider.predict(X))


def compared(m, last, X, w, year):
    """Return centred log differences between ``m`` and ``last`` at this year's average and at ``year``."""
    centre = X["year"].mean()
    at = X["value"].to_numpy()
    main = log_at(m, centre) - log_at(last, centre)
    main -= np.mean(log_at(m, centre, at) - log_at(last, centre, at))
    own = slope(m) - slope(last)
    own -= np.average(slope(m, at) - slope(last, at), weights=w)
    return main, (year - centre) * own


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_a_cap_against_last_year_is_read_at_this_years_centre(discrete):
    before, now = book(5000, 6, first=2018, scale=4.0), book(5000, 7, scale=4.0)
    last = declared(discrete=discrete).fit_reml(before[0], before[1], sample_weight=before[2])
    X, y, w = now
    cap = C.cap(0.98, 1.02, against=last)
    year = sg.term("year", Numeric(boundary=(2019, 2024)))
    value, capped = (sg.s("value", k=10, constraint=rule) for rule in (None, cap))
    limits = np.log([0.98, 1.02]) + [-1e-9, 1e-9]
    free = declared(value, year, discrete=discrete).fit_reml(X, y, sample_weight=w)
    main, own = compared(free, last, X, w, 2024)
    assert np.ptp(main) > np.log(1.02 / 0.98) and np.ptp(own) > np.log(1.02 / 0.98)

    both = declared(capped, year, sg.interaction(capped, year, constraint=cap), discrete=discrete)
    with warnings.catch_warnings(record=True) as said:
        both.fit_reml(X, y, sample_weight=w)
    needless = "boundary=", "in common"
    assert not any(words in str(each.message) for each in said for words in needless)
    for part in compared(both, last, X, w, 2024):
        assert limits[0] <= part.min() and part.max() <= limits[1]

    # Without year in this model, the reference curve stays evaluated at its own average year.
    alone = SuperGLM(family="poisson", terms=[capped, sg.cat("area")], discrete=discrete)
    alone.fit_reml(X, y, sample_weight=w)
    centre, at = before[0]["year"].mean(), X["value"].to_numpy()
    main = log_at(alone, centre) - log_at(last, centre)
    main -= np.mean(log_at(alone, centre, at) - log_at(last, centre, at))
    assert limits[0] <= main.min() and main.max() <= limits[1]


@pytest.mark.parametrize("banding", [False, True], ids=["curve", "banding"])
def test_a_tight_cap_against_last_year_is_its_curve_at_this_years_centres(banding):
    """Check that capping a curve against a prior model with two shifted numeric partners
    evaluates the reference curve at this model's frequency-weighted averages."""

    def moved(first, miles):
        X, y, _ = book(5000, first=first)
        X["miles"] = np.random.default_rng(6).gamma(3.0, 4.0, len(X)) + miles
        y = np.round(3.0 * y * np.exp(0.002 * (X["value"] - 20.0) * (X["miles"] - 12.0)))
        times = np.where(X["year"] > first + 2, 5, 1)
        return banded(X, SIX)[0] if banding else X, y, times

    def model(rule=None):
        value = sg.s("value", k=8, constraint=rule)
        if banding:
            value = banded(book(9)[0], SIX, rule)[1]
        terms = [value, YEAR, MILES, sg.interaction(value, YEAR), sg.interaction(value, MILES)]
        return SuperGLM(family="poisson", terms=terms, weight_semantics="frequency")

    last = model().fit_reml(*moved(2014, 0.0))
    X, y, times = moved(2019, 15.0)
    m = model(C.cap(0.999, 1.001, against=last)).fit_reml(X, y, sample_weight=times)
    at = pd.DataFrame({"value": SIX if banding else VALUES})
    for number in ("year", "miles"):
        at[number] = np.average(X[number], weights=times)
    assert np.ptp(np.log(m.predict(at) / last.predict(at))) < np.log(1.001 / 0.999) + 1e-9


def test_a_cap_against_a_model_of_other_years_says_so(data, fitted):
    """Check that disjoint numeric ranges between models warn once and point at the fit call,
    even when parallel workers compile the interaction."""
    X, y, w = data
    earlier = X.assign(year=X["year"] - 8.0)
    early = declared().fit_reml(earlier, y, sample_weight=w)
    for last, now, words, on_pair in (
        (early, X, "from 2019 to 2023 here and from 2011 to 2015", False),
        (fitted, earlier, "from 2011 to 2015 here and from 2019 to 2023", True),
    ):
        cap = C.cap(0.9, 1.1, against=last)
        value = sg.s("value", k=10, constraint=None if on_pair else cap)
        pair = sg.interaction(value, YEAR, constraint=cap if on_pair else None)
        area = sg.cat("area")
        terms = [value, YEAR, area, pair, sg.interaction(value, area)]
        with pytest.warns(UserWarning, match=words) as said:
            SuperGLM(family="poisson", terms=terms, n_jobs=2).fit_reml(now, y, sample_weight=w)
        (one,) = (each for each in said if "in common" in str(each.message))
        assert one.filename == __file__


def test_a_cap_on_the_pair_says_where_it_ends(data):
    X, y, w = data
    value = sg.s("value", k=10)
    pair = sg.interaction(value, YEAR, constraint=C.cap(0.95, 1.05))
    with pytest.warns(UserWarning, match=r"sg\.Numeric\(boundary=\(2019, 2024\)\)") as said:
        m = declared(value, pair=pair).fit_reml(X, y, sample_weight=w)
    assert sum("boundary=" in str(each.message) for each in said) == 1
    own = np.outer([-2.0, 2.0], slope(m) - coefficient(m, "year"))
    centre = X["year"].mean() - 2021.0
    own -= centre * (slope(m) - coefficient(m, "year"))
    assert np.exp(own).min() > 0.95 - 1e-9 and np.exp(own).max() < 1.05 + 1e-9
    # A boundary inside the training range still enforces over the full training range.
    inside = sg.term("year", Numeric(boundary=(2020, 2022)))
    pair = sg.interaction(value, inside, constraint=C.cap(0.95, 1.05))
    same = declared(value, inside, pair).fit_reml(X, y, sample_weight=w)
    assert np.array_equal(same.predict(X), m.predict(X))
    flat = sg.interaction(value.below(20), YEAR, constraint=C.cap(1.0, 1.2))
    with pytest.raises(ValueError, match="averages 1.0 along 'year'"):
        declared(value, pair=flat).fit_reml(X, y, sample_weight=w)


def test_a_cap_on_a_factor_holds_in_the_years_the_number_is_said_to_take(data):
    X, y, w = data
    X = X.assign(year=X["year"] - 2021.0)
    y = np.where(X["area"] == "A", y * np.exp(0.2 * X["year"]), y)
    area = sg.cat("area", base="C", constraint=C.cap(0.9, 1.1).with_interactions)

    def in_2026(year):
        m = SuperGLM(family="poisson", terms=[year, area, sg.interaction(year, area)])
        m.fit(X, y, sample_weight=w)
        a, base = m.predict(pd.DataFrame({"year": 5.0, "area": ["A", "C"]}))
        return a / base

    with pytest.warns(UserWarning, match="training range"):
        assert in_2026(YEAR) > 1.2
    assert in_2026(sg.term("year", Numeric(boundary=(-2, 5)))) < 1.1 + 1e-9


# ── Numeric boundary validation and unsupported declarations ──────────────


def test_the_number_keeps_its_boundary(data):
    X, y, w = data
    year = sg.term("year", Numeric(boundary=(2019, 2025)))
    m = declared(year=year).fit_reml(X, y, sample_weight=w)
    text = m.to_python()
    assert "sg.Numeric(boundary=(2019.0, 2025.0))" in text
    names = {"X": X, "y": y, "sample_weight": w}
    exec(compile(text, "to_python", "exec"), names)
    for other in (names["model"], pickle.loads(pickle.dumps(m))):
        assert np.array_equal(other.predict(X), m.predict(X))
        assert repr(other._specs["year"]) == "Numeric(boundary=(2019.0, 2025.0))"
    assert sklearn.base.clone(Numeric(boundary=(0, 1)), safe=False).boundary == (0.0, 1.0)


@pytest.mark.parametrize(
    "ends",
    [(2025, 2019), (2019, np.inf), (np.nan, 2025), 2025, (), (2019, 2020, 2025), "2019-2025"],
)
def test_a_boundary_is_two_numbers_in_order(ends):
    with pytest.raises(ValueError, match=r"boundary=.*\(2019, 2025\)"):
        Numeric(boundary=ends)


def test_what_the_pair_does_not_take_is_said(data):
    X, y, _ = data
    with pytest.raises(NotImplementedError, match=r"value.*m=\(1, 2\)"):
        declared(sg.s("value", kind="ps", k=8, m=(1, 2))).fit_reml(X, y)
    value = sg.s("value", k=8)
    with pytest.raises(TypeError, match="interaction"):
        SuperGLM(family="poisson", terms=[value, YEAR, sg.ti("value", "year")])
    with pytest.raises(ValueError, match=r"sg\.term\('year', sg\.Numeric\(\)\)"):
        SuperGLM(family="poisson", terms=[value, sg.interaction(value, YEAR)])


@functools.cache
def _sloped(distributional):
    """Fit a gamma model with per-level slopes in ``year`` on raw years and on mean-centred years."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame(
        {
            "year": rng.integers(2018, 2025, 1500),
            "area": rng.choice(["north", "south", "city"], 1500),
        }
    )
    height = X["area"].map({"north": 0.0, "south": 0.25, "city": 0.45})
    y = rng.gamma(4.0, np.exp(6.0 + 0.03 * (X["year"] - 2021) + height) / 4.0)
    area, average = sg.cat("area", base="north"), X["year"].mean()
    terms, family = [YEAR, area, sg.interaction(YEAR, area)], sg.GammaLS()

    def fitted(frame):
        if distributional:
            return SuperLSS(family, family.mean(*terms), family.scale()).fit(frame, y)
        return SuperGLM(family="gamma", link="log", selection_penalty=0.0, terms=terms).fit(
            frame, y
        )

    return X, y, fitted(X), fitted(X.assign(year=X["year"] - average)), average


@pytest.mark.parametrize("distributional", [False, True])
def test_a_factor_with_its_own_slopes_is_read_at_the_average_year(distributional):
    """Reported levels, standard errors, term tests and summary tables for a factor with per-level numeric slopes match fitting on mean-centred years in both ``SuperGLM`` and ``SuperLSS``."""
    _, _, dates, steps, _ = _sloped(distributional)

    def read(model):
        if distributional:
            levels = model.term_inference("mean", "area", simultaneous=False)
            test, table = model.term_test("mean", "area"), model.summary()._report.parameters[0]
            shown = [(line.coef, line.se) for line in table.lines if line.name in ("south", "city")]
            return levels.effect, levels.se, [test.statistic], np.ravel(shown)
        levels = model.relativities(with_se=True)["area"]
        rows = [row for row in model.summary()._coef_rows if row.group == "area"]
        return (
            np.log(levels["relativity"]),
            levels["se_log_relativity"],
            [next(row.heading.wald_chi2 for row in rows if row.heading is not None)],
            [value for row in rows if not row.is_reference for value in (row.coef, row.se)],
        )

    for of_dates, of_steps in zip(read(dates), read(steps), strict=True):
        np.testing.assert_allclose(of_dates, of_steps, rtol=1e-6, atol=1e-9)
    assert "2020.9" in str(dates.summary()) or "2021.0" in str(dates.summary())


@pytest.mark.parametrize("distributional", [False, True])
def test_a_level_with_its_own_slope_is_edited_at_the_average_year(distributional):
    """Editing a factor level with a per-level numeric slope draws and prices the edited level at the numeric column's training average in both ``SuperGLM`` and ``SuperLSS``."""
    from superglm.editor import edit

    X, y, model, _, average = _sloped(distributional)
    session = edit(model, train_data=(X, y), with_se=False)
    name = "mean:area" if distributional else "area"
    drawn = session.terms[name]
    session.select_indices(name, [[str(level) for level in drawn.levels].index("south")])
    session.set_value(name, 0.5)
    asked = pd.DataFrame({"year": average, "area": ["north", "south", "city"]})
    before, after = (np.log(np.ravel(m.predict(asked))) for m in (model, session.to_model()))
    np.testing.assert_allclose(after[1] - after[0], 0.5, atol=1e-9)
    np.testing.assert_allclose(after[[0, 2]], before[[0, 2]], atol=1e-9)
