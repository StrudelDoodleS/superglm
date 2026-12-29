"""Regression tests for interactions with closed splines (factors, curves, stretches, and rules)."""

import functools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import Constraint, FactorSmooth, OrderedCategorical, Spline, SuperGLM, ti
from superglm._frame import as_eager_frame
from superglm.features._spline_ranges import PolynomialRange
from superglm.features._spline_runtime import closes
from superglm.plotting.number_slope import slope_panel
from tests.test_periodic_against import _round
from tests.test_periodic_readers import WEIGHT, _counted_on, _drawn, _rows, _same
from tests.test_periodic_spline import _said

C = Constraint.fit
REGIONS = ["North", "South", "West"]


def _month(cut=0, **settings):
    return sg.s("month", period=12, boundary=(cut, cut + 12), **settings)


def _fit(
    crossed,
    *,
    within=None,
    constraint=None,
    month=None,
    cut=0,
    y=None,
    rows=250,
    method="fit_reml",
    **model,
):
    """Fit four main effects (circles cut at ``cut``) plus ``crossed`` as a parent pair or interaction spec."""
    X, claims, offset, _ = _rows(rows)
    terms = {
        "month": month or _month(cut),
        "hour": sg.s("hour", period=24, boundary=(cut, cut + 24)),
        "age": sg.s("age"),
        "region": sg.cat("region"),
    }
    if isinstance(crossed, tuple):
        first, second = (terms[name] for name in crossed)
        first = first.within(*within) if within else first
        crossed = sg.interaction(first, second, constraint=constraint)
    model = SuperGLM(family="poisson", terms=[*terms.values(), crossed], **model)
    return getattr(model, method)(X, claims if y is None else y, offset=offset)


# Grid of companion ages, hours, and regions used to probe predictions across months.
BESIDE = {
    "hour": np.tile([0.5, 6.0, 13.25, 23.5], 3),
    "age": np.repeat([20.0, 41.5, 77.0], 4),
    "region": REGIONS * 4,
}


def _at(**given):
    return pd.DataFrame(BESIDE | given)


def _closes(predict):
    """Assert predictions repeat after one turn and have no step across either join."""
    for month in (0.25, 3.0, 11.5, 12.0):
        here = predict(_at(month=month))
        for on in ({"month": month + 12}, {"month": month, "hour": BESIDE["hour"] - 24}):
            np.testing.assert_allclose(predict(_at(**on)), here, rtol=1e-11)
    for join in ({"month": 12.0}, {"month": 5.0, "hour": 24.0}):
        column = list(join)[-1]
        before, after = (
            np.log(predict(_at(**join | {column: join[column] + step}))) for step in (-1e-6, 1e-6)
        )
        assert np.max(np.abs(after - before)) < 1e-5


CROSSED = {
    "a region": (("month", "region"), {}),
    "an age": (("month", "age"), {}),
    "an age, the month second": (("age", "month"), {}),
    "an hour": (("month", "hour"), {}),
    "an age, fewer knots": (ti("month", "age", n_knots=(6, 5)), {}),
    "a region, March to August": (("month", "region"), {"within": (3, 8)}),
}


@functools.cache
def _crossed(with_what, discrete=False):
    crossed, settings = CROSSED[with_what]
    return _fit(crossed, discrete=discrete, **settings)


@pytest.mark.parametrize(
    "with_what, discrete",
    [(what, False) for what in list(CROSSED)[:4]]
    + [("a region", True), ("an age, the month second", True)],
)
def test_a_crossed_month_closes(with_what, discrete):
    _closes(_crossed(with_what, discrete).predict)


@pytest.mark.parametrize("with_what", ["a region", "an hour"])
def test_a_crossed_month_does_not_depend_on_where_the_circles_are_cut(with_what):
    X = _rows(250)[0]
    moved = _fit(CROSSED[with_what][0], cut=6)
    np.testing.assert_allclose(moved.predict(X), _crossed(with_what).predict(X), rtol=1e-6)


# Check both margin orders: each margin indexes its own bins when the partner is periodic.
@pytest.mark.parametrize("with_what", ["an age", "an age, the month second"])
def test_a_binned_surface_is_near_the_exact_one(with_what):
    exact, binned = (_crossed(with_what, by).predict(_rows(250)[0]) for by in (False, True))
    np.testing.assert_allclose(binned, exact, rtol=0.01)


def test_a_surface_has_one_p_value_whichever_name_comes_first():
    ages, months = (
        next(row for row in _crossed(how).summary()._coef_rows if row.name in names)
        for how, names in (
            ("an age", {"age:month", "month:age"}),
            ("an age, the month second", {"age:month", "month:age"}),
        )
    )
    assert months.wald_p == pytest.approx(ages.wald_p, rel=1e-5)


def test_a_surface_is_mgcvs():
    """Verify month-by-age REML predictions and EDF agree with mgcv 1.9.5 on the reference fixture."""
    path = Path(__file__).parent / "fixtures" / "periodic_tensor_mgcv_reference.json"
    given = json.loads(path.read_text(encoding="utf-8"))
    X = pd.DataFrame(given["rows"], dtype=float)
    month = sg.s("month", period=12, boundary=(0.5, 12.5), knots=[2.5, 4.5, 6.5, 8.5, 10.5])
    age = sg.s("age", boundary=(18, 80), knots=[28, 42, 60])
    model = SuperGLM(family="poisson", terms=[month, age, sg.interaction(month, age)])
    model.fit_reml(X, X["y"], offset=np.log(X["exposure"]))
    logs = np.log(model.predict(pd.DataFrame(given["at"])))
    np.testing.assert_allclose(logs, given["eta"], atol=5e-4)
    assert model.result.effective_df == pytest.approx(given["edf"], abs=0.01)


def test_a_surface_held_level_does_not_depend_on_where_the_circle_is_cut():
    """A flat stretch reaching a tensor interaction keeps predictions invariant to where the circle is cut."""
    X, level = _rows()[0], C.flat.within(4, 7).with_interactions
    here, moved = (
        _fit(("month", "age"), month=_month(cut, constraint=level), cut=cut, rows=None).predict(X)
        for cut in (0, 3)
    )
    np.testing.assert_allclose(moved, here, rtol=1e-5)


def test_a_crossing_of_a_closed_curve_with_a_range_is_refused_in_a_superlss_too():
    X, amounts = _rows(250)[0], _rows(250)[3]
    ranged = Spline(period=12, polynomial_ranges=[PolynomialRange(3, 8, 3)])
    family = sg.GammaLS()
    mean = family.mean(sg.term("month", ranged), sg.s("age"), ti("month", "age"))
    with pytest.raises(NotImplementedError, match="'month' has polynomial_ranges"):
        sg.SuperLSS(family, mean, family.scale()).fit_reml(X, amounts)


@pytest.mark.parametrize("beside, within", [("region", (3, 8)), ("age", (0, 4))])
def test_outside_its_stretch_a_crossing_is_exactly_1(beside, within):
    model = _fit(("month", beside), within=within)
    (name,) = model._interaction_specs
    drawn = model.reconstruct_feature(name)
    if beside == "region":
        x, curves = drawn["x"], [each["relativity"] for each in drawn["per_level"].values()]
    else:
        x, curves = drawn["x1"], drawn["relativity"]
    curves, outside = np.array(curves), (x <= within[0]) | (x >= within[1])
    assert outside.any() and np.all(curves[:, outside] == 1.0)
    assert np.ptp(curves[:, ~outside]) > 1e-6


# -- Reports -------------------------------------------------------------------------


def _reports(X, discrete):
    """Collect screening, SuperGLM, and SuperLSS interaction reports on rows ``X``."""
    (_, claims, offset, amounts), weight = _rows(len(X)), WEIGHT[: len(X)]
    given = {"sample_weight": weight, "offset": offset}
    month, region = _month(extrapolation="wrap"), sg.cat("region")
    hour, by_region = sg.s("hour", period=24, extrapolation="wrap"), sg.interaction(month, region)
    main = [month, hour, region]
    model = SuperGLM(
        family="poisson",
        terms=[*main, by_region, ti("hour", "month", n_knots=(4, 4))],
        discrete=discrete,
    ).fit_reml(X, claims, **given)
    crossings = list(model._interaction_specs)
    out = {
        "predict": model.predict(X, offset=offset),
        "summary": str(model.summary()),
        "term_inference": [model.term_inference(name) for name in crossings],
        "bands": model.rating_table_payload(X, claims, n_bins=30, **given),
        "pieces": model.rating_table_payload(X, claims, continuous_kind="ppform", **given),
        "plot_data": [model.plot_data(name, X=X, sample_weight=weight) for name in crossings],
    }
    if not discrete:
        family = sg.GammaLS()
        parameters = sg.SuperLSS(
            family, family.mean(*main, by_region), family.scale(), discrete=discrete
        ).fit(X, amounts, sample_weight=weight, lambdas=1.0)
        main_only = SuperGLM(family="poisson", terms=main, discrete=discrete)
        out |= {
            "screen_interactions": main_only.fit_reml(X, claims, **given).screen_interactions(
                X, claims, **given
            ),
            "term_importance": model.term_importance(X, **given),
            "term_drop_diagnostics": model.term_drop_diagnostics(X, claims, **given),
            "discretization_impact": model.discretization_impact(X, claims, n_bins=30, **given),
            "plot": [_drawn(model.plot(name, X=X, sample_weight=weight)) for name in crossings],
            "SuperLSS predict": parameters.predict_parameters(X),
            "SuperLSS summary": parameters.summary(X_train=X),
            "SuperLSS tables": parameters.rating_table_payload(X, sample_weight=weight),
            "SuperLSS plot": _drawn(parameters.plot(X_train=X)),
        }
    return out


@pytest.mark.parametrize("discrete", [False, True])
def test_every_report_of_a_crossing_reads_the_column_round_the_circle(discrete):
    """Multi-turn months and hours produce the same interaction reports, tables, and plots as single-turn inputs."""
    X = _rows(200)[0]
    _same(_reports(_counted_on(X), discrete), _reports(X, discrete))


# -- A trend that varies round the year --------------------------------------------


@functools.cache
def _trend_book(seed, years):
    """Simulate 3,000 policies across months 1–12 and ``years``.

    Claims grow by about 11% a year in January and stay flat in July.
    """
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"month": rng.integers(1, 13, 1_200), "year": rng.choice(years, 1_200)})
    turn = np.cos(2 * np.pi * (X["month"] - 1) / 12)
    log_rate = 0.4 * turn + (0.055 + 0.055 * turn) * (X["year"] - 2021)
    return X, rng.poisson(np.exp(log_rate)).astype(float)


def _trend(X, y, *, month=None, constraint=None, year=None, **model):
    month, year = month or _month(), year or sg.term("year", sg.Numeric())
    terms = [month, year, sg.interaction(month, year, constraint=constraint)]
    return SuperGLM(family="poisson", terms=terms, **model).fit_reml(X, y)


THIS_YEAR = functools.partial(_trend_book, 5, range(2019, 2025))
_this_trend = functools.cache(lambda discrete=False: _trend(*THIS_YEAR(), discrete=discrete))


def _log_at(model, month, year):
    return np.log(model.predict(pd.DataFrame({"month": month, "year": float(year)})))


@pytest.mark.parametrize("discrete", [False, True])
def test_a_trend_by_month_closes(discrete):
    model = _this_trend(discrete)
    assert closes(model._specs, model._interaction_specs, "month:year")
    for year in (2019, 2026):
        whole = np.array([0.25, 3.0, 12.0])
        np.testing.assert_allclose(
            _log_at(model, whole + 12, year), _log_at(model, whole, year), atol=1e-11
        )
        before, at, after = _log_at(model, np.array([12 - 1e-4, 12.0, 12 + 1e-4]), year)
        assert abs(after - before) < 1e-3 and abs(after + before - 2 * at) < 1e-7
    moved = _trend(*THIS_YEAR(), month=_month(6), discrete=discrete)
    X = THIS_YEAR()[0]
    np.testing.assert_allclose(moved.predict(X), model.predict(X), rtol=1e-6)


def test_the_tables_of_a_trend_by_month_give_the_prediction():
    """Scoring a closed-month trend from its rating table matches ``predict()``.

    The interaction's note states both the power rule and how to bring months into the table's range.
    """
    (X, y), model = THIS_YEAR(), _this_trend()
    tables = model.rating_table_payload(X, y)
    blocks = {block.name: block for block in (*tables.main_effects, *tables.interactions)}
    pair = blocks["month:year"]
    assert "factor = Relativity ^ (year - " in pair.note
    assert "bring month by whole turns of 12 into the table's range first" in pair.note
    row = (X["month"] - 1).to_numpy()
    by_month, by_pair = (
        blocks[name].table["Relativity"].to_numpy(float)[row] for name in ("month", "month:year")
    )
    per_year = float(blocks["year"].table["Relativity"].iloc[0])
    priced = tables.base_relativity * by_month * per_year ** X["year"]
    priced *= by_pair ** ((X["year"] - pair.centre) / pair.per)
    np.testing.assert_allclose(priced, model.predict(X), rtol=1e-9)


@pytest.mark.parametrize("engine", ["matplotlib", "plotly"])
def test_the_plot_of_a_trend_by_month_reads_the_rows_round_the_circle(engine):
    """Plotting a closed-month trend draws the full turn and gives the same figure for months 13–24 as for 1–12."""
    X, model = THIS_YEAR()[0], _this_trend()
    later = X.assign(month=X["month"] + 12)
    here, there = (_drawn(model.plot("month:year", X=rows, engine=engine)) for rows in (X, later))
    _same(there, here)
    panel = slope_panel(model, "month:year", 50, True, 0.05, as_eager_frame(X), None)
    np.testing.assert_allclose(panel["slope"].x[[0, -1]], [0.0, 12.0], atol=1e-12)


CUT_AT_3 = {"period": 12, "boundary": (3, 15)}


@functools.cache
def _prior_trend(closed):
    last = CUT_AT_3 if closed else {}
    return _trend(*_trend_book(6, range(2016, 2022)), month=sg.s("month", **last))


@pytest.mark.parametrize(
    "last, now", [(CUT_AT_3, {"period": 12}), ({}, {"period": 12}), (CUT_AT_3, {})]
)
def test_a_cap_against_a_trend_by_month_is_read_at_this_years_centre(last, now):
    """A cap on ``month`` holds it to a prior model's curve at this model's average year.

    The cap holds round the circle whether the prior model, the new model or both are closed.
    """
    before = _prior_trend(bool(last))
    (X, y), cap = THIS_YEAR(), C.cap(0.97, 1.03, against=before)
    year = sg.term("year", sg.Numeric(boundary=(2016, 2024)))
    model = _trend(X, y, month=sg.s("month", constraint=cap, **now), year=year)
    centre, months = X["year"].mean(), X["month"].to_numpy(float)
    at = np.linspace(0, 12, 601) if now else np.linspace(1, 12, 551)
    given = functools.partial(_log_at, before, year=centre)
    given = given if last else _round(given)
    own = _log_at(model, at, centre) - _log_at(model, months, centre).mean()
    ratio = np.exp(own - given(at) + given(months).mean())
    assert 0.97 * (1 - 1e-6) < ratio.min() and ratio.max() < 1.03 * (1 + 1e-6)
    assert ratio.max() - ratio.min() > 0.05  # Confirm the cap actually binds.


# -- Empty seasons -------------------------------------------------------------------


def _no_winter_in_west():
    X, claims, _, _ = _rows(250)
    return np.where((X["region"] == "West") & X["month"].isin([11, 12, 1, 2, 3]), 0.0, claims)


@pytest.mark.parametrize("discrete", [False, True])
def test_a_region_without_a_winter_claim_has_no_step_at_the_join(discrete):
    fitted = []
    method = "fit_reml" if discrete else "fit"
    said = _said(
        lambda: fitted.append(
            _fit(("month", "region"), y=_no_winter_in_west(), discrete=discrete, method=method)
        )
    )
    _closes(fitted[0].predict)
    (told,) = [text for text in said if "'West'" in text]
    assert "Past the first or last value" not in told


def test_a_region_without_a_winter_claim_has_no_step_in_a_superlss():
    X = _rows(250)[0]
    family = sg.NegativeBinomialLS()
    month, region = _month(), sg.cat("region")
    model = sg.SuperLSS(
        family,
        family.mean(month, region, sg.s("age"), sg.interaction(month, region)),
        family.theta(sg.s("hour", period=24)),
    )
    _said(lambda: model.fit_reml(X, _no_winter_in_west()))
    _closes(lambda rows: np.asarray(model.predict_parameters(rows)))


@pytest.mark.parametrize(
    "period, first, last, kept", [(None, 9, 12, True), (12, 9, 12, False), (None, 4, 8, False)]
)
def test_a_curve_is_said_to_keep_its_last_value_only_where_it_does(period, first, last, kept):
    """Separation notices state that a curve is held past its end only when an empty stretch actually reaches an open end."""
    X, claims, _, _ = _rows()
    claims = np.where((X["region"] == "West") & X["month"].between(first, last), 0.0, claims)
    month = sg.s("month", period=period)
    said = _said(lambda: _fit(("month", "region"), month=month, y=claims, rows=None, method="fit"))
    (told,) = [text for text in said if "'West'" in text]
    assert ("Past the first or last value" in told) == kept


# -- Rules ---------------------------------------------------------------------------


@pytest.mark.parametrize("discrete", [False, True])
def test_a_months_rules_hold_in_every_region(discrete):
    rules = C.cap(0.8, 1.2) & C.flat.within(1, 3) & C.increasing.within(6, 11)
    month = _month(constraint=rules.with_interactions)
    method = "fit_reml" if discrete else "fit"
    model = _fit(("month", "region"), month=month, discrete=discrete, method=method)
    _closes(model.predict)
    at = np.linspace(0.0, 12.0, 1201)
    curves = [
        np.log(model.predict(pd.DataFrame({"month": at, "hour": 6.0, "age": 40.0, "region": each})))
        for each in REGIONS
    ]
    assert np.max(np.ptp(np.array(curves)[:, (at >= 1) & (at <= 3)], axis=1)) < 1e-6
    assert np.min(np.diff(np.array(curves)[:, (at >= 6) & (at <= 11)], axis=1)) > -1e-9
    own = model.term_inference("month").relativity
    assert own.min() > 0.8 - 1e-6 and own.max() < 1.2 + 1e-6


def test_a_crossings_own_step_limit_holds_across_the_join():
    """An interaction's own step limit binds across December to January when the steepest swing sits at New Year."""
    X, _, offset, _ = _rows()
    swing = X["region"].map({"North": 0.0, "South": 0.6, "West": -0.6})
    season = swing * np.sin(np.pi * X["month"] / 6)
    claims = np.random.default_rng(4).poisson(np.exp(offset + season)).astype(float)
    model = _fit(("month", "region"), constraint=C.max_step(0.02, per=1), y=claims, rows=None)
    at = np.linspace(6.0, 18.0, 1201)
    for region, limit in (("South", np.log(1.02)), ("West", np.log(0.98))):
        frame = pd.DataFrame({"month": at, "hour": 6.0, "age": 40.0, "region": region})
        north = frame.assign(region="North")
        steps = np.diff(np.log(model.predict(frame) / model.predict(north))) / 0.01
        assert np.log(0.98) - 1e-6 < steps.min() and steps.max() < np.log(1.02) + 1e-6
        np.testing.assert_allclose(steps[580:620], limit, atol=1e-6)


@pytest.mark.parametrize(
    "stretch, beside, said",
    [
        (lambda month: month.within(11, 2), "region", r"boundary=\(6, 18\).*within\(11, 14\)"),
        (lambda month: month.above(9), "region", "give both"),
        (lambda month: month.below(3), "age", "give both"),
        (lambda month: month.within(0, 12), "region", "whole term"),
    ],
)
def test_a_stretch_the_circle_cannot_hold_is_refused(stretch, beside, said):
    with pytest.raises(ValueError, match=said):
        sg.interaction(stretch(_month()), sg.s("age") if beside == "age" else sg.cat("region"))


def test_the_cut_named_for_a_stretch_across_the_join_fits():
    with pytest.raises(ValueError) as refused:
        _fit(("month", "region"), within=(11, 2))
    said = re.search(
        r"boundary=\((\d+), .*, (extrapolation='wrap') with within\((.*), (.*)\)",
        str(refused.value),
    )
    low, start, end = map(int, said.group(1, 3, 4))
    month, fitted = _month(low, extrapolation="wrap"), []
    assert not _said(
        lambda: fitted.append(_fit(("month", "region"), month=month, within=(start, end)))
    )
    _closes(fitted[0].predict)


def test_a_difference_that_only_grows_round_a_circle_is_refused():
    with pytest.raises(ValueError, match="'month' leaves only 1.0"):
        _fit(("month", "age"), constraint=C.increasing_differences)


DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@pytest.mark.parametrize("days, start", [(DAYS[:5], None), (DAYS, "Tue")])
def test_a_difference_may_grow_along_levels_that_do_not_close(days, start):
    """Monotone differences succeed on open weekday lists and stretches that do not return across the join."""
    at = np.tile(np.arange(len(days)), 150)
    X = pd.DataFrame({"day": np.array(days)[at], "region": np.repeat(["A", "B"], len(at) // 2)})
    claims = np.random.default_rng(5).poisson(np.exp(0.15 * at * (X["region"] == "B")))
    day = sg.term("day", OrderedCategorical(order=days, basis=Spline(period=7, k=5)))
    region = sg.cat("region")
    crossed = sg.interaction(
        day if start is None else day.above(start), region, constraint=C.increasing_differences
    )
    model = SuperGLM(family="poisson", terms=[day, region, crossed]).fit_reml(
        X, claims.astype(float)
    )
    a, b = (np.log(model.predict(pd.DataFrame({"day": days, "region": name}))) for name in "AB")
    assert np.diff(b - a).min() > -1e-8 and np.ptp(b - a) > 0.3


def test_a_decomposed_crossing_is_fitted_without_a_line():
    fitted = []
    said = _said(lambda: fitted.append(_fit(ti("month", "age", decompose=True))))
    assert len([text for text in said if ":bilinear" in text and "period=" in text]) == 1
    _closes(fitted[0].predict)
    np.testing.assert_allclose(
        fitted[0].predict(_rows(250)[0]), _crossed("an age").predict(_rows(250)[0]), rtol=1e-9
    )


# -- FactorSmooth --------------------------------------------------------------------


def test_a_factor_smooth_beside_a_closed_month_says_so_once():
    X, claims, _, amounts = _rows(500)
    smooth = sg.interaction(FactorSmooth("month", group="region"))

    def glm(month):
        SuperGLM(family="poisson", terms=[month, smooth]).fit_reml(X, claims, max_reml_iter=1)

    def lss(month):
        family = sg.GammaLS()
        sg.SuperLSS(family, family.mean(month, smooth), family.scale()).fit_reml(
            X, amounts, max_reml_iter=1
        )

    for fit in (glm, lss):
        said = [text for text in _said(lambda: fit(_month())) if "FactorSmooth" in text]
        assert len(said) == 1 and "interaction(month, region)" in said[0]
        assert "interactions=[('month', 'region')]" in said[0]
        assert not [text for text in _said(lambda: fit(sg.s("month"))) if "FactorSmooth" in text]
