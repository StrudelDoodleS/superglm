"""Regression tests for closed-curve hypothesis tests in ``summary()``, ``SuperLSS``, and ``drop1()``."""

import functools

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.integrate import quad

import superglm as sg
from superglm import LambdaPolicy, OrderedCategorical, Spline, SuperGLM
from superglm.distributional import terms as lss_terms
from superglm.distributional.solver import chunks
from superglm.inference.covariance import _active_penalty_matrix
from superglm.model.fit_state import fitted_lambda2
from superglm.solvers._structured.arrow import ArrowProduct, kept
from superglm.stats.wood_pvalue import shrunk_tail

N = 2500


@functools.cache
def _book(family="poisson", regional=0.0):
    """Return synthetic rows with a weak season, correlated age and broker, and optional regional/broker effects."""
    rng = np.random.default_rng(12)
    month = rng.integers(1, 13, N).astype(float)
    turn = np.cos(2 * np.pi * (month - 1) / 12)
    X = pd.DataFrame(
        {
            "month": month,
            "age": np.clip(45 + 12 * turn + rng.normal(0, 7, N), 18, 80),
            "region": rng.choice(["North", "South", "West"], N),
            "broker": rng.choice(12, N),
        }
    )
    X["broker"] = X["broker"].where(X["broker"] >= 6, month - 1).astype(int)
    own = X["region"].map({"North": -1.0, "South": 1.0, "West": 0.0}) * np.sin(np.pi * month / 6)
    own += np.cos(2 * X["broker"])
    mean = np.exp(
        -0.5 + 0.09 * turn + regional * own + 0.01 * (X["age"] - 45) + 0.1 * (X["region"] == "West")
    )
    y = rng.poisson(mean) if family == "poisson" else rng.normal(3 * mean, 4.0)
    return X, np.asarray(y, dtype=float)


def _month(**settings):
    return sg.s("month", period=12, **settings)


NAMES = [f"m{i:02d}" for i in range(1, 13)]


def _month_by_name(**settings):
    basis = Spline(period=12, **settings)
    return sg.term("month", OrderedCategorical(order=NAMES, basis=basis))


def _named(X):
    return X.assign(month=np.array(NAMES)[X["month"].to_numpy(dtype=int) - 1])


@functools.cache
def _held(family="poisson", regions=100.0, rows=N, within=None):
    """Fit month, age, region, and month-by-region with fixed smoothing (``regions`` on regional curves)."""
    X, y = (each[:rows] for each in _book(family))
    month, region = _month(), sg.cat("region")
    crossed = sg.interaction(month.within(*within) if within else month, region)
    model = SuperGLM(
        family=family,
        terms=[month, sg.s("age"), region, crossed],
        selection_penalty=0.0,
        spline_penalty={
            "month": 100.0,
            "age": 100.0,
            "month:region[North]": regions,
            "month:region[South]": regions,
        },
    )
    return model.fit(X, y)


@functools.cache
def _by_reml(**settings):
    """Fit REML with a month-by-region interaction and a broker random effect."""
    X, y = _book(regional=0.35)
    month, region = _month(), sg.cat("region")
    terms = [month, sg.s("age"), region, sg.interaction(month, region), sg.re("broker")]
    return SuperGLM(family="poisson", terms=terms, **settings).fit_reml(X, y)


def _rows(model):
    """Return tested summary rows for the month main effect and its interactions."""
    return {
        row.name: row
        for row in model.summary()._coef_rows
        if str(row.name).startswith("month") and row.wald_p is not None
    }


def _blocks(model):
    """Compute per-group ``(V, F, cross_trace)`` directly from the dense design and penalty matrices."""
    X, S = model._dm.toarray(), _penalty(model)
    W = model._fit_inference_info["W"]
    X = X - W @ X / W.sum()
    D = X.T * W @ X
    V = np.linalg.inv(D + S)
    F = np.eye(len(S)) - V @ S
    lent = {
        g.name: np.trace((F @ F)[g.sl, g.sl]) - np.trace(F[g.sl, g.sl] @ F[g.sl, g.sl])
        for g in model._groups
    }
    return {g.name: (V[g.sl, g.sl], F[g.sl, g.sl], lent[g.name]) for g in model._groups}


def _penalty(model):
    groups = model._groups
    return _active_penalty_matrix(model._dm.group_matrices, groups, groups, fitted_lambda2(model))


def _tail(statistic, shrinkage, residual_df=None):
    """Compute ``P(sum(w_j chi2_1) > statistic)`` over eigenvalues of ``shrinkage`` via Imhof (1961).

    When ``residual_df`` is given, evaluates the estimated-scale ratio by appending a negative
    chi-square term (Imhof 1961, *Biometrika* 48, 419-426).
    """
    w = np.linalg.eigvals(shrinkage).real
    d = np.ones(len(w))
    if residual_df is not None:
        w, d, statistic = np.append(w, -statistic / residual_df), np.append(d, residual_df), 0.0

    def height(u):
        angle = (d @ np.arctan(w * u) - statistic * u) / 2
        return np.sin(angle) * np.exp(-(d @ np.log1p((w * u) ** 2)) / 4) / u

    return pytest.approx(0.5 + quad(height, 0, np.inf, limit=2000)[0] / np.pi, abs=1e-6)


@pytest.mark.parametrize("statistic", [20.0, 80.0, 400.0])
@pytest.mark.parametrize("residual_df", [None, 60.0])
def test_the_tail_of_a_clear_season_is_a_sum_of_exponentials(statistic, residual_df):
    """Near-equal harmonic eigenvalue pairs agree with the closed-form tail instead of dropping to approximation.

    Without rounding close pairs, Davies inversion failed on estimated-scale fits and underestimated p by 20%.
    """
    shares = np.array([0.95, 0.7, 0.2])
    part = shares**2 / np.where(np.eye(3, dtype=bool), 1.0, shares[:, None] - shares).prod(axis=1)
    if residual_df is None:
        exact = part @ np.exp(-statistic / (2 * shares))
    else:
        exact = part @ (1 + statistic / (shares * residual_df)) ** (-residual_df / 2)
    computed = np.repeat(shares, 2) * (1 + 1e-14 * np.array([0, 1, 0, 1, 0, 1]))
    got = shrunk_tail(statistic, computed, residual_df or -1.0)
    if exact > 1e-4:
        assert got == pytest.approx(exact, rel=1e-6)
    else:  # Deep tail uses the moment-matched chi-square or F fallback.
        assert np.log(got) == pytest.approx(np.log(exact), rel=0.25)


@pytest.mark.parametrize("family, count", [("poisson", N), ("gaussian", 60)])
def test_the_season_and_each_regions_row_are_tested_as_a_shrunk_curve(family, count):
    """Closed main and regional rows report ``b' V^-1 b``, ``tr(F_tt)``, and the exact mixture p-value.

    Using 60 rows in the Gaussian case verifies that the estimated-scale tail differs from the known-scale tail.
    """
    model = _held(family, rows=count)
    scale = model.result.phi if family == "gaussian" else 1.0
    residual_df = count - model.result.effective_df if family == "gaussian" else None
    rows, blocks = _rows(model), _blocks(model)
    assert len(rows) == 3  # Month main effect plus two non-base regional curves.
    for name, row in rows.items():
        (group,) = (g for g in model._groups if g.name == name)
        V, F, _ = blocks[name]
        b = model.result.beta[group.sl]
        statistic = b @ np.linalg.solve(scale * V, b)
        assert row.wald_chi2 == pytest.approx(statistic, rel=1e-7)
        assert row.ref_df == pytest.approx(np.trace(F), rel=1e-7)
        assert row.wald_p == _tail(statistic, F, residual_df)
    if family == "gaussian":
        known = [_tail(row.wald_chi2, blocks[name][1]) for name, row in rows.items()]
        assert [row.wald_p for row in rows.values()] != known


def test_what_a_curve_lends_other_terms_is_not_in_its_own_test():
    """A strongly shrunk regional curve uses its own ``F_tt`` block rather than ``2*edf - edf1``, which includes leakage."""
    model = _held(regions=1e6)
    name = "month:region[North]"
    row, (_, F, lent) = _rows(model)[name], _blocks(model)[name]
    own, mean = np.trace(F @ F), np.trace(F)
    assert lent > own
    borrowed = stats.chi2.sf(row.wald_chi2 * mean / (own + lent), mean**2 / (own + lent))
    assert row.wald_p == _tail(row.wald_chi2, F)
    assert abs(row.wald_p - borrowed) > 0.05


def test_a_crossing_on_part_of_the_circle_is_tested_as_the_open_curve_it_is():
    """An interaction restricted to a stretch of the circle uses the open-curve test in summary and ``drop1``."""
    model = _held(regions=1.0, within=(3, 9))
    for name, row in _rows(model).items():
        assert (row.ref_df > 1.05 * row.edf) == (":" in name)
    region = model.drop1(*_book()).set_index("feature").loc["region"]
    open_curve = stats.chi2.sf(region["statistic"], region["delta_df"])
    assert region["p_value"] == pytest.approx(open_curve)


@pytest.mark.parametrize("retained", [True, False], ids=["kept", "released"])
def test_a_released_fit_and_the_solver_for_many_levels_print_the_same_test(retained):
    expected = _rows(_by_reml())
    assert all(row.ref_df > 0.5 for row in expected.values())
    dense = _by_reml(retain_fit_state=retained)
    structured = _by_reml(retain_fit_state=retained, direct_solve="structured")
    assert not retained or structured._fit_inference_info["structured_covariance"]
    for fitted in (dense, structured):
        rows = _rows(fitted)
        assert rows.keys() == expected.keys()
        for name, row in rows.items():
            assert row.wald_chi2 == pytest.approx(expected[name].wald_chi2, rel=1e-5)
            assert row.ref_df == pytest.approx(expected[name].ref_df, rel=1e-5)
            assert row.wald_p == pytest.approx(expected[name].wald_p, rel=1e-4)


def test_metrics_on_other_rows_shows_the_fits_test():
    """``metrics(other_X, other_y).summary()`` reports the training fit's closed-curve test and reference d.f. rather than recomputing them on a subset of rows."""
    X, y = _book()
    model = _held()
    rows = {r.name: r for r in model.metrics(X.copy(), y).summary()._coef_rows}
    for name, row in _rows(model).items():
        assert rows[name].wald_p == pytest.approx(row.wald_p, rel=1e-6)
    half = {r.name: r for r in model.metrics(X[::2], y[::2]).summary()._coef_rows}
    assert (half["month"].ref_df, half["month"].wald_p) == pytest.approx(
        (rows["month"].ref_df, rows["month"].wald_p), rel=1e-6
    )


@pytest.mark.parametrize("held", [2e9, 1e12])
def test_a_season_shrunk_to_nothing_has_a_p_value_of_one(held):
    """A curve shrunk below ``1e-6`` reports p-value 1.0 consistently in both ``summary()`` and ``drop1()``."""
    X, y = _book()
    none = _month(lambda_policy=LambdaPolicy.fixed(held))
    model = SuperGLM(family="poisson", terms=[none, sg.s("age")]).fit_reml(X, y)
    largest = np.linalg.eigvals(_blocks(model)["month"][1]).real.max()
    assert largest < 1e-6 and (2 * largest > 1e-6) == (held == 2e9)
    assert _rows(model)["month"].wald_p == 1.0
    assert model.drop1(X, y).set_index("feature").loc["month", "p_value"] == 1.0


# -- SuperLSS ------------------------------------------------------------------------


@functools.cache
def _amounts():
    """Return synthetic Gamma responses with a weak seasonal mean and regional seasonal differences."""
    X, _ = _book()
    turn = np.pi * X["month"] / 6
    own = X["region"].map({"North": -1.0, "South": 1.0, "West": 0.0}) * np.sin(turn)
    return X, np.random.default_rng(4).gamma(3.0, np.exp(0.05 * np.cos(turn) + 0.08 * own) / 3.0)


@functools.cache
def _lss_pair():
    """Fit paired numeric and named-level Gamma SuperLSS models with active mean and shrunk scale seasons."""
    X, amounts = _amounts()
    models = []
    for spelled, rows in ((_month, X), (_month_by_name, _named(X))):
        family, region = sg.GammaLS(), sg.cat("region")
        month = spelled(lambda_policy=LambdaPolicy.fixed(30.0))
        mean = family.mean(month, sg.s("age"), region, sg.interaction(month, region))
        scale = family.scale(spelled(lambda_policy=LambdaPolicy.fixed(1e12)))
        models.append(sg.SuperLSS(family, mean, scale).fit_reml(rows, amounts))
    return models


def test_a_season_is_tested_the_same_way_in_a_superlss_by_number_and_by_name():
    model, named = _lss_pair()
    fitted = model._require_fitted()
    table = model.summary().set_index(["parameter", "term"])
    seasons = [key for key in table.index if str(key[1]).startswith("month")]
    assert len(seasons) == 4  # Month in mean and scale, plus two non-base regional curves.
    left = {}
    for parameter, term in seasons:
        test = model.term_test(parameter, term)
        at = fitted.layout.term_slices[f"{parameter}:{term}"]
        V = fitted.inference.covariance[at, at]
        F = fitted.inference.influence[at, at]
        b = fitted.coefficients[at]
        assert table.loc[(parameter, term), "p_value"] == test.p_value
        by_name = named.term_test(parameter, term)
        assert by_name.p_value == pytest.approx(test.p_value, rel=1e-4)
        left[parameter, term] = largest = np.linalg.eigvals(F).real.max()
        if largest <= 1e-6:  # Fully shrunk curve reports p-value 1.0.
            assert test.p_value == 1.0
            continue
        statistic = b @ np.linalg.solve(V, b)
        assert test.statistic == pytest.approx(statistic, rel=1e-6)
        assert test.p_value == _tail(statistic, F)
    assert left.pop(("scale", "month")) <= 1e-6 < 0.1 < min(left.values())


def test_a_season_in_a_superlss_is_tested_without_a_design_over_the_rows(monkeypatch):
    """``SuperLSS.term_test`` tests closed curves from ``b``, ``V``, and ``F`` without rebuilding row designs."""
    monkeypatch.setattr(lss_terms, "_term_design", None)
    for parameter, term in (("mean", "month"), ("mean", "month:region[North]"), ("scale", "month")):
        assert 0.0 < _lss_pair()[0].term_test(parameter, term).p_value <= 1.0


def test_a_season_beside_a_large_random_effect_is_tested_as_on_full_matrices(monkeypatch):
    """Closed curves beside compact structured random effects give the same p-value as on dense matrices."""
    X, amounts = _amounts()
    p_values = {}
    for threshold in (13, 12):
        monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", threshold)
        family, month = sg.GammaLS(), _month(lambda_policy=LambdaPolicy.fixed(30.0))
        model = sg.SuperLSS(
            family, family.mean(month, sg.re("broker")), family.scale(), discrete=True
        ).fit_reml(X, amounts)
        influence = kept(model._require_fitted().inference, "influence")
        p_values[isinstance(influence, ArrowProduct)] = model.term_test("mean", "month").p_value
    assert p_values[True] == pytest.approx(p_values[False], rel=1e-5)


# -- drop1 ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "test, family, held", [("Chisq", "poisson", 100.0), ("F", "gaussian", 1e4)]
)
def test_dropping_a_season_is_referred_to_its_own_shrinkage(test, family, held):
    """``drop1`` refers closed curves to ``sum(F_j (2 - F_j) chi2_1)`` while leaving other terms on ``max(delta_df, 1)`` for both the printed F statistic and its p-value (here ``age`` has ``delta_df`` 0.98 and uses 1 d.f.)."""
    X, y = _book(family)
    month = _month(lambda_policy=LambdaPolicy.fixed(held))
    model = SuperGLM(family=family, terms=[month, sg.s("age"), sg.cat("region")]).fit_reml(X, y)
    table = model.drop1(X, y, test=test).set_index("feature")
    F = _blocks(model)["month"][1]
    residual_df = N - model.result.effective_df
    estimated = residual_df if test == "F" else None
    for name, row in table.iterrows():
        df = max(row["delta_df"], 1.0)
        per = row["delta_df"] if name == "month" else df
        change = row["statistic"] * (per if test == "F" else 1.0)
        plain = stats.chi2.sf(change, df)
        if test == "F":
            plain = stats.f.sf(change / df, df, residual_df)
        if name == "month":
            expected = _tail(change, 2 * F - F @ F, estimated)
            assert row["p_value"] == expected and plain != expected
        else:
            assert row["p_value"] == pytest.approx(plain, rel=1e-9)


def test_months_by_name_have_the_tests_of_the_numbers():
    """Named ordered months and numeric months produce identical tests in ``summary()`` and ``drop1()``."""
    X, y = _book()
    tests = []
    for spelled, rows in ((_month, X), (_month_by_name, _named(X))):
        month = spelled(lambda_policy=LambdaPolicy.fixed(100.0))
        model = SuperGLM(family="poisson", terms=[month, sg.s("age")]).fit_reml(rows, y)
        row = _rows(model)["month"]
        dropped = model.drop1(rows, y).set_index("feature").loc["month"]
        tests.append(
            [row.wald_chi2, row.ref_df, row.wald_p]
            + [dropped[column] for column in ("statistic", "delta_df", "p_value")]
        )
    np.testing.assert_allclose(tests[1], tests[0], rtol=1e-6)
