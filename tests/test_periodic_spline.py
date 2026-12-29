"""Regression tests for closed splines (``Spline(period=...)``) on numeric columns."""

import datetime
import functools
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import BSpline, PPoly

import superglm as sg
from superglm import Constraint, Spline, SuperGLM, change_point, s
from superglm.features import _basis_kernels
from superglm.features._spline_ranges import PolynomialRange

C = Constraint.fit
N = 3000


@functools.cache
def _book(n=None):
    """Synthetic rows (3,000 or first ``n``) with months 1..12, 1..120, hours and exposure."""
    rng = np.random.default_rng(5)
    month = rng.integers(1, 13, N).astype(float)
    X = pd.DataFrame(
        {
            "month": month,
            "counted": month + 12.0 * rng.integers(0, 10, N),
            "hour": rng.uniform(0.0, 24.0, N),
        }
    )
    exposure = rng.uniform(0.3, 1.0, N)
    season = 0.5 * np.cos(2 * np.pi * (month - 0.3) / 12) + 0.2 * np.sin(np.pi * X["hour"] / 12)
    claims = rng.poisson(exposure * np.exp(season)).astype(float)
    return X.iloc[:n], claims[:n], np.log(exposure)[:n]


def _fit(
    spec, column="month", *, values=None, y=None, offset=None, method="fit_reml", rows=None, **model
):
    X, claims, exposure = _book(rows)
    X = pd.DataFrame({"x": X[column] if values is None else values})
    fitted = SuperGLM(family="poisson", features={"x": spec}, **model)
    getattr(fitted, method)(
        X, claims if y is None else y, offset=exposure if offset is None else offset
    )
    return fitted


def _predict(model, at):
    return model.predict(pd.DataFrame({"x": np.asarray(at, dtype=float)}))


def _curve(model):
    """Return the fitted term's log curve on its own knots as a SciPy ``BSpline``."""
    spec = model._specs["x"]
    beta = np.concatenate([model.result.beta[g.sl] for g in model._groups])
    return BSpline(spec._knots, spec._R_inv @ beta, spec.degree)


def _closes(model, join=12.0, turn=12.0):
    """Assert predictions repeat one turn on and have no step across the join."""
    at = np.linspace(join - turn + 0.01, join, 400)
    np.testing.assert_allclose(_predict(model, at + turn), _predict(model, at), rtol=1e-12)
    before, after = np.log(_predict(model, [join - 1e-6, join + 1e-6]))
    assert abs(after - before) < 1e-5


def _said(action):
    """Run ``action`` and return all captured warning messages as strings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        action()
    return [str(each.message) for each in caught]


@functools.cache
def _months(discrete=False):
    return _fit(Spline(period=12), discrete=discrete)


def _lss(discrete=False):
    family = sg.GammaLS()
    mean = family.mean(s("month", period=12))
    return sg.SuperLSS(family, mean, family.scale(), discrete=discrete)


@functools.cache
def _amounts(discrete=False):
    X, claims, _ = _book()
    return _lss(discrete).fit_reml(X, claims + 1.0)


@pytest.mark.parametrize("discrete", [False, True])
def test_december_runs_into_january(discrete):
    model = _months(discrete)
    _closes(model)
    spec, curve = model._specs["x"], _curve(model)
    np.testing.assert_allclose(spec.fitted_knots, np.arange(1.0, 12.0), rtol=1e-14)
    assert len(model.result.beta) == 11  # 12 free values less the centred intercept
    grid = np.linspace(0, 12, 400)
    for order in range(3):
        size = np.max(np.abs(curve(grid, order)))
        assert abs(curve(12.0, order) - curve(0.0, order)) < 1e-9 * size


def test_a_period_can_be_given_to_s():
    """Verify ``s(..., period=...)`` accepts integer columns such as ``.dt.month`` without error."""
    X, y, offset = _book()
    model = SuperGLM(family="poisson", terms=[s("month", period=12)])
    model.fit_reml(X[["month"]].astype("int32"), y, offset=offset)
    np.testing.assert_allclose(model.predict(X), _predict(_months(), X["month"]), rtol=1e-9)


def test_the_curve_is_mgcvs():
    """Verify REML predictions and EDF match mgcv 1.9.5 ``s(month, bs='cc', k=13)`` on knots 0..12."""
    month = np.tile(np.arange(1.0, 13.0), 2)
    claims = [61, 52, 47, 33, 30, 22, 25, 21, 31, 40, 48, 57]
    claims += [70, 49, 40, 41, 26, 27, 19, 28, 29, 37, 55, 66]
    exposure = [200, 190, 210, 205, 215, 200, 195, 205, 210, 200, 190, 185]
    exposure += [220, 205, 200, 215, 210, 205, 200, 215, 205, 190, 200, 195]
    offset = np.log(np.array(exposure, dtype=float))
    model = _fit(Spline(period=12), values=month, y=np.array(claims, float), offset=offset)
    np.testing.assert_allclose(np.log(_predict(model, MGCV_AT)), MGCV_ETA, atol=2e-4)
    assert model.result.effective_df == pytest.approx(MGCV_EDF, abs=0.01)


MGCV_AT = [*range(1, 13), 0.5, 11.75]
MGCV_ETA = [
    -1.18000679,
    -1.33573938,
    -1.54466827,
    -1.76912390,
    -1.98397996,
    -2.12961898,
    -2.18028697,
    -2.10854450,
    -1.90610279,
    -1.61808639,
    -1.33674987,
    -1.16708861,
    -1.15105360,
    -1.19370938,
]
MGCV_EDF = 5.222722


@pytest.mark.parametrize("cut", [3, 6, 9])
def test_the_curve_does_not_depend_on_where_the_circle_is_cut(cut):
    at = np.linspace(0.0, 24.0, 97)
    moved = _fit(Spline(period=12, boundary=(cut, cut + 12)))
    np.testing.assert_allclose(_predict(moved, at), _predict(_months(), at), rtol=1e-6)


@pytest.mark.parametrize(
    "period, column, discrete",
    [
        pytest.param(12, lambda X: X["counted"], False, id="months 1 to 120-False"),
        pytest.param(360, lambda X: 15.0 * X["hour"] - 180.0, False, id="bearings below 0-False"),
        pytest.param(365, lambda X: np.floor(366 * X["hour"] / 24) + 1, False, id="day 366-False"),
        pytest.param(12, lambda X: X["counted"], True, id="months 1 to 120-True"),
    ],
)
def test_a_value_beyond_the_circle_is_read_round_it(period, column, discrete):
    """Values outside one turn match wrapped inputs with one warning; ``wrap`` silences it and ``error`` refuses."""
    n = 300
    X = _book(n)[0]
    values = np.asarray(column(X), dtype=float)
    round_first = period - np.mod(-values, period)
    method = "fit_reml" if discrete else "fit"
    models = []
    for each, lines in ((values, 1), (round_first, 0)):
        said = _said(
            lambda each=each: models.append(
                _fit(Spline(period=period), values=each, rows=n, method=method, discrete=discrete)
            )
        )
        assert len(said) == lines, said
    np.testing.assert_allclose(
        _predict(models[0], values), _predict(models[1], round_first), rtol=1e-9
    )
    quiet = Spline(period=period, extrapolation="wrap")
    assert not _said(lambda: _fit(quiet, values=values, rows=n, method=method, discrete=discrete))
    with pytest.raises(ValueError, match="extrapolation='error'"):
        _fit(
            Spline(period=period, extrapolation="error"),
            values=values,
            rows=n,
            method=method,
            discrete=discrete,
        )


@pytest.mark.parametrize("count", [16, 1000, 8192])
def test_each_way_to_evaluate_the_basis_reads_a_turn_more_as_the_same_place(count):
    """Sparse, dense, and kernel basis evaluators and learned knots stay invariant to whole-turn shifts."""
    x = np.random.default_rng(4).integers(1, 49, count) / 4
    counted_on = x + 12.0 * (np.arange(count) % 7 - 3)
    spec, other = (Spline(period=12, knot_strategy="quantile_rows") for _ in range(2))
    spec.build(x)
    other.build(counted_on)
    np.testing.assert_array_equal(other.fitted_knots, spec.fitted_knots)
    for basis in (
        lambda at: spec._basis_matrix(at).toarray(),
        lambda at: _basis_kernels.dense_basis(spec, at),
        spec._raw_basis_matrix,
    ):
        np.testing.assert_array_equal(basis(counted_on), basis(x))


def test_under_error_the_two_ends_are_one_place():
    model = _fit(Spline(period=24, extrapolation="error"), "hour")
    assert _predict(model, [0.0]) == pytest.approx(_predict(model, [24.0]), rel=1e-12)
    with pytest.raises(ValueError, match="extrapolation='error'"):
        _predict(model, [25.0])


@pytest.mark.parametrize(
    "strategy, binned",
    [
        ("uniform", {}),
        ("quantile_rows", {}),
        ("quantile", {}),
        ("quantile_tempered", {}),
        ("quantile_rows", {"discrete": True, "n_bins": 24}),
    ],
)
def test_midnight_is_one_place_however_it_is_written(strategy, binned):
    """Coding midnight as 0, 24, or a mix produces identical knots and predictions.

    Data-driven knots crowded onto the join fall back to uniform spacing so the curve stays closed.
    """
    n = 300
    X = _book(n)[0]
    hour = np.where(np.arange(n) % 11 == 0, 24.0, X["hour"])
    midnight = np.flatnonzero(hour == 24.0)
    models = []
    for zeros in (midnight[:0], midnight[::2], midnight):
        written = hour.copy()
        written[zeros] = 0.0
        models.append(
            _fit(
                Spline(period=24, knot_strategy=strategy, extrapolation="wrap"),
                values=written,
                rows=n,
                method="fit",
                **binned,
            )
        )
    at = np.linspace(0.0, 48.0, 193)
    first = models[0]._specs["x"]
    for model in models:
        spec = model._specs["x"]
        _closes(model, join=24.0, turn=24.0)
        np.testing.assert_allclose(spec.fitted_knots, first.fitted_knots, rtol=1e-12)
        np.testing.assert_allclose(_predict(model, at), _predict(models[0], at), rtol=1e-9)
        gaps = np.diff([0.0, *spec.fitted_knots, 24.0])
        assert gaps.min() > 24 * 1e-4
        used = "uniform" if strategy == "quantile_rows" else strategy
        assert spec._knot_strategy_actual == used


def _with(rows, values):
    """Return the month column with a ``rows`` fraction replaced cyclically by ``values``."""
    month = _book()[0]["month"].to_numpy().copy()
    month[:: round(1 / rows)] = np.resize(values, len(month[:: round(1 / rows)]))
    return month


@pytest.mark.parametrize(
    "period, values, facts",
    [
        (11, None, ["12 as 1 ("]),
        (6, None, ["7 as 1 (", "8 as 2 ("]),
        (4, None, ["5 as 1 ("]),
        (1, None, ["2 as 1 (", "cover 0 of"]),
        (365, None, ["cover 11 of the 365"]),
        (12, [0.0], ["0 as 12 (91 rows)"]),
        (12, [13.0], ["13 as 1 (91 rows)"]),
        (12, [99.0, -1.0], ["-1 as 11 (45 rows)", "99 as 3 (46 rows)"]),
        (12, "13 months", ["13 as 1 ("]),
    ],
)
def test_the_fit_says_what_it_read_elsewhere(period, values, facts):
    if values == "13 months":
        month = _book()[0]["counted"].clip(upper=13.0)
    else:
        month = None if values is None else _with(0.03, values)
    said = _said(lambda: _fit(Spline(period=period), values=month, method="fit"))
    assert len(said) == 1, said
    assert "'x'" in said[0]
    for fact in facts:
        assert fact in said[0]
    # extrapolation='error' accepts 0 because it sits on the join itself.
    assert ("extrapolation='error' to refuse" in said[0]) == (
        values != [0.0] and " as " in facts[0]
    )
    # A lone 0 beside 12 may stand for a missing value.
    assert ("missing value, recode it" in said[0]) == (values == [0.0])


@pytest.mark.parametrize("discrete", [False, True])
def test_the_usual_columns_say_nothing(discrete):
    """Standard month, hour, weekday, day-of-year, and half-year columns fit without warnings."""
    n = 600
    usual = [(12, 1, 13), (24, 0, 24), (7, 0, 7), (366, 1, 367), (12, 1, 7)]
    rng = np.random.default_rng(2)
    X = pd.DataFrame({f"x{i}": rng.integers(a, b, n) for i, (_, a, b) in enumerate(usual)})
    features = {f"x{i}": Spline(period=period) for i, (period, _, _) in enumerate(usual)}
    model = SuperGLM(family="poisson", features=features, discrete=discrete)
    assert not _said(lambda: model.fit_reml(X, _book(n)[1]))


def test_one_column_closes_over_a_day_in_the_mean_and_over_a_week_in_the_scale():
    rng = np.random.default_rng(3)
    hour = rng.integers(1, 169, 800).astype(float)
    mean = np.exp(0.4 * np.cos(np.pi * hour / 12))
    cv = 0.5 * np.exp(0.4 * np.cos(np.pi * hour / 84))
    X, amounts = pd.DataFrame({"hour": hour}), rng.gamma(1 / cv**2, mean * cv**2)
    family = sg.GammaLS()
    day, week = s("hour", period=24, extrapolation="wrap"), s("hour", period=168)
    model = sg.SuperLSS(family, family.mean(day), family.scale(week)).fit_reml(X, amounts)
    here, a_day_on, a_week_on = (
        model.predict_parameters(pd.DataFrame({"hour": np.linspace(0.5, 24.0, 48) + turn}))
        for turn in (0.0, 24.0, 168.0)
    )
    np.testing.assert_allclose(a_day_on["mean"], here["mean"], rtol=1e-11)
    np.testing.assert_allclose(a_week_on, here, rtol=1e-11)
    assert np.max(np.abs(a_day_on["scale"] / here["scale"] - 1)) > 0.05


@pytest.mark.parametrize(
    "values, give",
    [
        (pd.date_range("2025-01-01", periods=N, freq="3h"), ".dt.month"),
        (pd.date_range("2025-01-01", periods=N, freq="3h", tz="Europe/London"), ".dt.month"),
        ([datetime.date(2025, 1 + i % 12, 1) for i in range(N)], ".dt.month"),
        ([datetime.time(i % 24) for i in range(N)], "t.hour"),
        (pd.to_timedelta(np.arange(N), "h"), ".dt.total_seconds() / 3600"),
        (np.resize(["Jan", "Feb"], N), "OrderedCategorical"),
        ([None, *np.resize(["Jan", "Feb"], N - 1)], "OrderedCategorical"),
    ],
    ids=["times", "with a zone", "dates", "hours", "differences", "names", "a name missing"],
)
def test_a_column_that_is_not_a_number_is_refused_with_what_to_give(values, give):
    """Non-numeric dates, times, durations, and strings are refused with the conversion to use at fit and predict."""
    rows = pd.DataFrame({"x": values, "month": values})
    for reads in (
        lambda: _fit(Spline(period=12), values=values),
        lambda: _months().predict(rows),
        lambda: _amounts().predict_parameters(rows),
    ):
        with pytest.raises(ValueError, match=re.escape(give)):
            reads()


@pytest.mark.parametrize("discrete", [False, True])
def test_a_missing_or_infinite_value_has_no_place_on_the_circle(discrete):
    """Missing and infinite values raise a column-named error at fit and predict instead of wrapping silently."""
    X, claims, _ = _book()
    for reads in (
        _amounts(discrete).predict,
        lambda rows: _lss(discrete).fit_reml(rows, claims + 1.0),
    ):
        for value in (np.nan, np.inf, -np.inf):
            rows = X.assign(month=np.where(np.arange(N) == 7, value, X["month"]))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with pytest.raises(ValueError, match="'month' must contain only finite values"):
                    reads(rows)


@pytest.mark.parametrize(
    "settings, says",
    [
        ({"kind": "cc"}, "period="),
        ({"kind": "cp"}, "period="),
        ({"kind": "cyclic"}, "period="),
        ({"extrapolation": "periodic"}, "period="),
        ({"extrapolation": "wrap"}, "period="),
        ({"kind": "ps", "period": 12}, "leave kind= out"),
        ({"degree": 2, "period": 12}, "cubic"),
        ({"m": 4, "period": 12}, "cubic"),
        ({"extrapolation": "extend", "period": 12}, "extend"),
        ({"boundary": (1, 12), "period": 12}, "boundary=(1, 13)"),
        ({"k": 2, "period": 12}, "k=3"),
        ({"knots": [6], "period": 12}, "2 interior knots"),
        ({"period": 0}, "above 0"),
        ({"period": np.inf}, "above 0"),
        ({"period": "12"}, "a number"),
        ({"constraint": C.increasing, "period": 12}, "whole circle"),
        ({"constraint": C.concave & C.cap(0.5, 2), "period": 12}, "whole circle"),
        ({"constraint": Constraint.postfit.decreasing, "period": 12}, "whole circle"),
        ({"period": 12, "select": True, "polynomial_ranges": [PolynomialRange(5, 8, 3)]}, "select"),
    ],
)
def test_what_a_closed_curve_cannot_take_is_refused_where_it_is_written(settings, says):
    with pytest.raises((ValueError, TypeError), match=re.escape(says)):
        Spline(**settings)


@pytest.mark.parametrize(
    "rules, at",
    [
        (C.flat.within(11, 2), (11, 14)),
        (C.flat.within(11, 14), (11, 14)),
        (C.flat.within(-1, 2), (-1, 2)),
        (C.flat.within(9, 12) & C.flat.within(1, 3), (9, 15)),
        (C.flat.within(9, 11) & C.flat.within(1, 3), (9, 15)),
        (C.cap(0.5, 2) & C.flat.within(10, 1), (10, 13)),
        (C.flat.within(8, change_point(within=(10, 13))), (8, 10)),
        (C.flat.within(change_point(within=(9, 11)), 2), (11, 14)),
    ],
)
def test_a_rule_across_the_join_is_refused_with_the_cut_that_holds_it(rules, at):
    """Rules crossing the join are refused in ``s()`` and ``features=`` with a shifted boundary that fits cleanly."""
    for declare in (
        lambda: s("month", period=12, constraint=rules),
        lambda: SuperGLM(features={"month": Spline(period=12, constraint=rules)}),
    ):
        with pytest.raises(ValueError) as refused:
            declare()
    cut, rule = re.search(r"write (.*) with (Constraint\..*)$", str(refused.value)).groups()
    spec = eval(f"Spline(period=12, {cut}, constraint={rule})", dict(vars(sg)))
    fitted = []
    method = "fit_reml" if "change_point" in rule else "fit"
    assert not _said(lambda: fitted.append(_fit(spec, rows=300, method=method)))
    _closes(fitted[0], join=spec._explicit_boundary[1])
    assert np.ptp(np.log(_predict(fitted[0], np.linspace(*at, 101)))) < 1e-9


@pytest.mark.parametrize("rule", [C.increasing, C.convex, C.flat])
def test_a_rule_that_leaves_a_closed_curve_no_room_is_refused(rule):
    """Rules leaving no room to close, or stretching a full turn or more, are refused instead of fitting flat."""
    for whole in (rule.within(0, 12), rule.within(1, 12)):
        with pytest.raises(ValueError, match="only a flat curve|no effect"):
            _fit(Spline(period=12, constraint=whole))
    for turn in (rule.within(-1, 13), C.max_step(0.05, per=1).within(3, 15)):
        with pytest.raises(ValueError, match="not a part of one turn"):
            s("month", period=12, constraint=turn)


@pytest.mark.parametrize(
    "ranges",
    [
        [PolynomialRange(11, 14, 1)],
        [PolynomialRange(9, 12, 0, join="kink")],
        [PolynomialRange(0, 2, 0), PolynomialRange(10, 12, 2)],
    ],
    ids=["across", "up to", "on both sides"],
)
def test_a_range_at_the_join_is_refused_with_the_cut_that_holds_it(ranges):
    """Polynomial ranges reaching or crossing the join are refused with a shifted boundary that keeps the join closed."""
    with pytest.raises(ValueError, match="the join of the circle") as refused:
        sg.term("month", Spline(period=12, polynomial_ranges=ranges))
    cut, held = re.search(r"write (.*) with (.*)$", str(refused.value)).groups()
    spec = eval(
        f"Spline(period=12, {cut}, {held})", vars(sg) | {"PolynomialRange": PolynomialRange}
    )
    model = _fit(spec, rows=300)
    _closes(model, join=spec._explicit_boundary[1])
    assert np.ptp(_extremes(_curve(model), *spec._explicit_boundary)) > 0.1
    for each in spec.polynomial_ranges:
        inside = np.linspace(each.lo + 0.01, each.hi - 0.01, 50)
        assert np.max(np.abs(_curve(model)(inside, each.degree + 1))) < 1e-8


def test_a_range_of_one_turn_is_refused():
    with pytest.raises(ValueError, match="shorter than one turn"):
        sg.term("month", Spline(period=12, polynomial_ranges=[PolynomialRange(0, 12, 1)]))


@pytest.mark.parametrize("last", [9, 10])
def test_a_rise_that_leaves_room_to_come_back_is_fitted(last):
    model = _fit(Spline(period=12, constraint=C.increasing.within(1, last)), rows=800)
    curve = _curve(model)
    assert _extremes(curve, 1, last, order=1).min() > -1e-6
    assert np.ptp(_extremes(curve, 0, 12)) > 0.05


@pytest.mark.parametrize(
    "rule",
    [C.flat.below(3), C.max_step(0.1, per=1).above(9), C.flat.below(change_point(within=(2, 5)))],
)
def test_a_stretch_open_at_one_end_is_refused(rule):
    """One-sided stretches on a numeric circle are refused so they cannot silently constrain the join."""
    with pytest.raises(ValueError, match="open at one end.*0 and 12 are one place"):
        s("month", period=12, constraint=rule)


@pytest.mark.parametrize("kind", ["jump", "kink"])
def test_a_jump_or_a_kink_is_refused(kind):
    with pytest.raises(ValueError, match="period="):
        getattr(s("month", period=12), kind)(at=6)


def _extremes(curve, a, b, order=0):
    """Return values of ``curve``'s ``order``-th derivative at ends, knots, and turning points on ``[a, b]``."""
    turns = PPoly.from_spline(curve.derivative(order + 1)).roots(extrapolate=False)
    knots = curve.t[(curve.t > a) & (curve.t < b)]
    at = np.concatenate([[a, b], knots, turns[(turns > a) & (turns < b)]])
    return curve(at, order)


@pytest.mark.parametrize("discrete", [False, True])
def test_rules_hold_on_a_closed_curve(discrete):
    n = 400
    fit = functools.partial(_fit, rows=n, discrete=discrete)
    month = _book(n)[0]["month"]
    capped = fit(Spline(period=12, constraint=C.cap(0.8, 1.25)))
    level = np.exp(_extremes(_curve(capped), 0, 12) - np.mean(_curve(capped)(month)))
    assert level.min() > 0.8 - 1e-6 and level.max() < 1.25 + 1e-6
    summer = fit(Spline(period=12, constraint=C.flat.within(5, 8)))
    assert np.ptp(_extremes(_curve(summer), 5, 8)) < 1e-9
    winter = fit(Spline(period=12, constraint=C.flat.within(1, 3)))
    assert np.ptp(_extremes(_curve(winter), 1, 3)) < 1e-9
    assert abs(_curve(winter)(12) - _curve(winter)(1)) > 1e-3  # December stays free of [1, 3]
    autumn = fit(Spline(period=12, constraint=C.increasing.within(6, 11)))
    assert _extremes(_curve(autumn), 6, 11, order=1).min() > -1e-6
    steps = fit(Spline(period=12, constraint=C.max_step(0.05, per=1)))
    slopes = _extremes(_curve(steps), 0, 12, order=1)
    assert slopes.min() > np.log(0.95) - 1e-6 and slopes.max() < np.log(1.05) + 1e-6
    for model in (capped, summer, winter, autumn, steps):
        _closes(model)


def test_selection_and_repeated_rows_change_nothing():
    at = np.linspace(0.1, 12, 50)
    selected = _fit(Spline(period=12, select=True))
    np.testing.assert_allclose(_predict(selected, at), _predict(_months(), at), rtol=1e-9)

    n = 600
    X, y, offset = _book(600)
    counts = 1.0 + np.arange(n) % 3
    rows = np.repeat(np.arange(n), counts.astype(int))
    weighted, repeated = (
        SuperGLM(family="poisson", features={"x": Spline(period=12)}, weight_semantics="frequency")
        for _ in range(2)
    )
    weighted.fit_reml(X[["month"]].set_axis(["x"], axis=1), y, sample_weight=counts, offset=offset)
    repeated.fit_reml(X[["month"]].set_axis(["x"], axis=1).iloc[rows], y[rows], offset=offset[rows])
    np.testing.assert_allclose(_predict(weighted, at), _predict(repeated, at), rtol=1e-9)


def test_binned_months_are_the_exact_fit():
    at = np.linspace(0.1, 12, 50)
    exact, binned = (
        _fit(Spline(period=12), method="fit", spline_penalty=1.0, discrete=discrete)
        for discrete in (False, True)
    )
    np.testing.assert_allclose(_predict(binned, at), _predict(exact, at), rtol=1e-9)


def test_months_never_seen_close_and_say_how_little_is_known():
    """With data for January to June only, the curve still closes and reports wider uncertainty on unseen months."""
    X, y, offset = _book()
    seen = X["month"].to_numpy() <= 6
    model = _fit(Spline(period=12), values=X["month"][seen], y=y[seen], offset=offset[seen])
    _closes(model)
    drawn = model.term_inference("x")
    error = np.interp(np.arange(1, 13), drawn.x, drawn.se_log_relativity)
    assert error[6:].max() > 2 * error[:6].max()


def test_a_curve_without_a_period_reads_as_it_did():
    """Open splines keep their default knot count, repr, and three extrapolation policies unchanged."""
    plain = Spline()
    assert plain.period is None and plain.n_knots == 10 and "period" not in repr(plain)
    assert repr(Spline(period=12)) == "CubicRegressionSpline(n_knots=11, period=12)"
    with pytest.raises(ValueError, match=r"one of \('clip', 'extend', 'error'\), got 'hold'"):
        Spline(extrapolation="hold")
    assert sg.Spline(period=7, k=5).n_knots == 4
