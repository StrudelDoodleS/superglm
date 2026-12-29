"""Pin superglm outputs against reference numbers from outside libraries.

Eight tests cover one kind of output each: linear predictors and standard errors
(with effective degrees of freedom or log-likelihood), a constant REML sigma, term p-values, negative
binomial size and Tweedie power with 95% intervals, NB2 size beside curves and a
random effect, spreads of two random
effects, portfolio totals and quantile intervals, and policies rated from
exported Excel workbooks.

Reference numbers, library versions and generating calls live in
``tests/fixtures/outside_answers.json``, and the two simulated books live in
``tests/fixtures/outside_answers/``. The scripts under
``tests/oracles/outside_answers_*`` regenerate both.
"""

from __future__ import annotations

import json
import re
from functools import cache
from math import exp, isfinite
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

import superglm as sg
from superglm import Constraint, LambdaPolicy, cat, s, ti
from superglm import interaction as pair
from superglm import re as effect

from .conftest import scales_at_the_fitted_means

# Linear-predictor differences are scaled by the outside standard error; standard errors,
# EDF and random-effect spreads use relative tolerances. SOLVED applies when no smoothing
# search runs; SEARCHED applies when REML or NCV chooses smoothing (see test_outside_pins.py).
SOLVED, SEARCHED = 1e-5, 1e-3
FIXTURES = Path(__file__).parent / "fixtures"
KEPT = json.loads((FIXTURES / "outside_answers.json").read_text(encoding="utf-8"))
AT = pd.DataFrame(
    {
        "age": [19, 33, 47, 58, 71, 80],
        "value": [5.0, 12.0, 20.0, 9.0, 33.0, 60.0],
        "idle": [0.05, 0.4, 0.9, 0.6, 0.2, 0.77],
        "region": list("ABCDEB"),
        "band": ["g1", "g8", "g3", "g5", "g6", "g2"],
        "broker": ["b0", "b3", "b7", "b1", "b5", "b2"],
        "dealer": ["d01", "d17", "d38", "d09", "d27", "d12"],
        "cover": np.log(np.array([12, 6, 12, 3, 12, 1]) / 12),
    }
)
LOSSES_AT = pd.DataFrame({"x": [-0.9, -0.2, 0.3, 0.8], "z": [0.5, -0.7, 0.9, 0.0]})


@cache
def _policies():
    d = pd.read_csv(FIXTURES / "outside_answers" / "policies.csv")
    logs = {"cover": np.log(d.months / 12), "lamount": np.log(d.amount)}
    # Synthetic responses whose spread grows along the tested column.
    fan = (logs["lamount"] - 5.6) * np.exp(d.value / 15)
    wave = np.sin(40 * d.idle) * np.exp(d.band / 3)
    return d.assign(band=d.band.map("g{}".format), fan=fan, wave=wave, **logs)


@cache
def _losses():
    return pd.read_csv(FIXTURES / "outside_answers" / "losses.csv")


def _curve(x, k=8, **options):
    return s(x, kind="cr", k=k, **options)


REGION = cat("region", base="A")
AGE, VALUE, IDLE = (_curve(x) for x in ("age", "value", "idle"))
BAND = sg.term(
    "band",
    sg.OrderedCategorical(order=[f"g{i}" for i in range(1, 9)], basis=sg.Spline(kind="cr", k=6)),
)
SURFACE = [_curve("age", 6), _curve("value", 6), ti("age", "value")]
GROUPS = sg.FactorSmooth("age", group="region", basis="sz", k=6)
GIVEN = {"null": LambdaPolicy.fixed(5.0), "wiggle": LambdaPolicy.fixed(2.0)}


def _shrunk(**options):
    return [_curve(x, select=True, **options) for x in ("age", "value", "idle")] + [REGION]


def _ruled(rule):
    return [_curve("age", constraint=rule), VALUE, REGION]


CLAIMS, AMOUNT = ("poisson", "claims"), ("gamma", "amount")
# SuperGLM cases: (family, response column, terms, fitting route).
ONE_NUMBER = {
    ("statsmodels", "sale_plain"): ("binomial", "sale", ["age", REGION], "fit"),
    ("mgcv", "sale"): ("binomial", "sale", [AGE, REGION], "reml"),
    ("mgcv", "by"): (*CLAIMS, [AGE, REGION, pair(AGE, REGION)], "reml"),
    ("mgcv", "tensor"): (*CLAIMS, SURFACE, "reml"),
    ("mgcv", "ordered"): (*CLAIMS, [BAND, AGE], "reml"),
    ("mgcv", "crossed"): (*CLAIMS, [AGE, effect("dealer"), effect("band")], "reml"),
    ("mgcv", "nested"): (*CLAIMS, [AGE, effect("broker"), effect("dealer")], "reml"),
    ("mgcv", "crossed_gamma"): (*AMOUNT, [AGE, effect("dealer"), effect("band")], "reml"),
    ("mgcv", "nested_gamma"): (*AMOUNT, [AGE, effect("broker"), effect("dealer")], "reml"),
    ("mgcv", "select_gamma"): (*AMOUNT, _shrunk(), "reml"),
    ("mgcv", "select_given"): (*CLAIMS, _shrunk(lambda_policy=GIVEN), "reml"),
    ("mgcv", "falling"): (*CLAIMS, _ruled(Constraint.fit.decreasing), "reml"),
    ("mgcv", "convex"): (*CLAIMS, _ruled(Constraint.fit.convex), "reml"),
    ("mgcv", "curves_gaussian"): ("gaussian", "lamount", [AGE, VALUE, IDLE, REGION], "reml"),
    ("mgcv", "ncv_rows"): (*CLAIMS, [AGE, VALUE, REGION], "ncv"),
    ("mgcv", "ncv_brokers"): (*CLAIMS, [AGE, VALUE, REGION], "ncv by broker"),
}
GAUSS = sg.GaussianLS(scale_floor=0.0)
NORMAL = sg.LogNormalLS("location", scale_floor=0.0)
GAMMA = sg.GeneralizedGammaLSS("location", scale_floor=0.0)
SKEWED = sg.TwoPieceNormalLSS(scale_floor=0.0)
COUNTS, PAID = sg.Hurdle(sg.NegativeBinomialLS()), sg.Hurdle(sg.GammaLS())
PAID_LOG = sg.Hurdle(sg.LogNormalLS(scale_floor=0.0))


def _paid(family):
    zero = family.zero(REGION, "value", offset="cover", link="cloglog")
    return sg.SuperLSS(family, mean=["age", REGION, sg.offset("cover")], scale=["age"], zero=zero)


def _gauss(*terms, scale=()):
    return lambda: sg.SuperLSS(GAUSS, location=list(terms), scale=list(scale))


# SuperLSS cases: (response, predictor map, family) for gamlss, or (response, model factory).
EVERY_PARAMETER = {
    ("gamlss", "lognormal"): ("lognormal", {"location": "x", "scale": "z"}, NORMAL),
    ("gamlss", "gengamma"): ("gengamma", {"location": "x", "shape": "x"}, GAMMA),
    ("gamlss", "pareto"): ("pareto", {"scale": "x"}, sg.GeneralizedParetoLSS()),
    ("gamlss", "two_piece"): ("two_piece", {"location": "x", "scale": "z"}, SKEWED),
    ("gamlss", "gengamma_all"): (
        "gengamma",
        {"location": "x", "scale": "z", "shape": "x"},
        GAMMA,
    ),
    ("gamlss", "loglogistic_all"): (
        "loglogistic",
        {"scale": "x", "shape": "z"},
        sg.LogLogisticLSS(),
    ),
    ("gamlss", "pareto_all"): ("pareto", {"scale": "x", "shape": "z"}, sg.GeneralizedParetoLSS()),
    ("gamlss", "two_piece_all"): (
        "two_piece",
        {"location": "x", "scale": "z", "skew": "x"},
        SKEWED,
    ),
    ("R", "hurdle_counts"): (
        "many",
        lambda: sg.SuperLSS(COUNTS, mean=["age", REGION], zero=["value", REGION]),
    ),
    ("R", "hurdle_gamma"): ("cost", lambda: _paid(PAID)),
    ("R", "hurdle_lognormal"): ("cost", lambda: _paid(PAID_LOG)),
    ("mgcv", "lss_curves"): ("lamount", _gauss(AGE, VALUE, IDLE, REGION, scale=[VALUE, AGE])),
    ("mgcv", "lss_effects"): (
        "lamount",
        _gauss(AGE, effect("dealer"), effect("band"), scale=[effect("broker")]),
    ),
    ("mgcv", "lss_tensor"): ("lamount", _gauss(*SURFACE)),
    ("mgcv", "lss_by"): ("lamount", _gauss(AGE, REGION, pair(AGE, REGION))),
    ("mgcv", "lss_groups"): ("idle", _gauss(AGE, pair(GROUPS))),
    ("mgcv", "lss_fan"): ("fan", _gauss(AGE, VALUE, IDLE, scale=[VALUE, AGE])),
    ("mgcv", "lss_wave"): ("wave", _gauss(BAND, scale=[BAND])),
    ("mgcv", "lss_gamma"): (
        "amount",
        lambda: sg.SuperLSS(sg.GammaLS(), mean=[AGE, VALUE], scale=[AGE, VALUE]),
    ),
}


@cache
def _one_number(case):
    family, y, terms, how = ONE_NUMBER[case]
    d = _policies()
    model = sg.SuperGLM(family, terms=terms, link="log" if family == "gamma" else None)
    rows = {"offset": d.cover} if y == "claims" else {}
    if how == "fit":
        return model.fit(d, d[y], tol=1e-13)
    if how == "reml":
        return model.fit_reml(d, d[y], **rows, reml_tol=1e-9, pirls_tol=1e-12, max_reml_iter=300)
    return model.fit_ncv(d, d[y], **rows, **({"groups": d.broker} if "broker" in how else {}))


@cache
def _every_parameter(case):
    y, build, *family = EVERY_PARAMETER[case]
    if family:
        model = sg.SuperLSS(family[0], **{name: [column] for name, column in build.items()})
        return model.fit(_losses(), _losses()[y], inner_tol=1e-9)
    if case[0] == "R":
        return build().fit(_policies(), _policies()[y], inner_tol=1e-9)
    # mgcv's gaulss and gammals estimate the scale at the joint mode, given the fitted means.
    with scales_at_the_fitted_means():
        return build().fit_reml(_policies(), _policies()[y], reml_tol=1e-9, max_reml_iter=300)


def _agree(link, error, kept_link, kept_error, part):
    unit = np.array(kept_error)
    np.testing.assert_allclose(link / unit, kept_link / unit, rtol=0.0, atol=part)
    np.testing.assert_allclose(error, unit, rtol=part)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("case", [*ONE_NUMBER, *EVERY_PARAMETER], ids="-".join)
def test_predictors_and_their_errors(case):
    """Linear predictors, standard errors, probabilities, EDF or log-likelihood would drift.

    Pins each SuperGLM and SuperLSS case against its stored outside fit on the evaluation rows.
    """
    kept = KEPT[case[0]][case[1]]
    if case in ONE_NUMBER:
        m = _one_number(case)
        rows = {"offset": AT.cover} if ONE_NUMBER[case][1] == "claims" else {}
        link, error = m.predict_link(AT, se_fit=True, **rows)
        part = SOLVED if case[1] in ("sale_plain", "select_given") else SEARCHED
        _agree(link, error, kept["link"], kept["error"], part)
        if "chance" in kept:
            np.testing.assert_allclose(m.predict(AT), kept["chance"], rtol=1e-6)
        if "edf" in kept:
            assert m.result.effective_df == pytest.approx(kept["edf"], rel=part)
        return
    m = _every_parameter(case)
    link, error = m.predict_link(LOSSES_AT if case[0] == "gamlss" else AT, se_fit=True)
    assert set(link) == set(kept["link"])
    # pscl's standard errors come from optim()'s finite-difference Hessian (accurate to ~1e-4).
    part = SEARCHED if case[0] == "mgcv" or case[1] == "hurdle_counts" else SOLVED
    for name in link:
        _agree(link[name], error[name], kept["link"][name], kept["error"][name], part)
    if "loglik" in kept:
        assert m.result_.log_likelihood == pytest.approx(kept["loglik"], rel=1e-8)


def test_one_sigma_is_the_one_mgcv_has_by_reml():
    """A ``SuperLSS`` Gaussian model with a constant sigma would disagree with mgcv's ``gaussian()`` under ``method = "REML"``.

    Verifies the fitted curves, their standard errors and ``sigma^2 = RSS / (n - edf)`` against mgcv.
    """
    kept, d = KEPT["mgcv"]["curves_gaussian"], _policies()
    model = sg.SuperLSS(GAUSS, location=[AGE, VALUE, IDLE, REGION])
    model.fit_reml(d, d.lamount, reml_tol=1e-9, max_reml_iter=300)
    link, error = model.predict_link(AT, se_fit=True)
    _agree(link["location"], error["location"], kept["link"], kept["error"], SEARCHED)
    assert model.predict_parameters(AT)["scale"].iloc[0] ** 2 == pytest.approx(kept["scale"], 1e-5)


# (model key, superglm term name, mgcv table row). Smooth terms with mgcv p-values below
# about 1e-5 are omitted because mgcv prints 0 or a coarse value there.
P_VALUES = [
    ("lss_curves", "value", "s(value)"),
    ("lss_tensor", "value", "s(value)"),
    ("tensor", "age:value", "ti(age2,value2)"),
    ("curves_gaussian", "value", "s(value)"),
    ("curves_gaussian", "idle", "s(idle)"),
    ("lss_curves", "idle", "s(idle)"),
    ("lss_curves", "region", "region"),
    ("lss_effects", "scale:broker", "s.1(broker)"),
    ("lss_tensor", "age:value", "ti(age2,value2)"),
    ("lss_by", "age:region[B]", "s(age2):ownB"),
    ("lss_by", "age:region[E]", "s(age2):ownE"),
    ("lss_groups", "age:region:sz", "s(age2,region)"),
    ("lss_curves", "scale:value", "s.1(value)"),
    ("lss_curves", "scale:age", "s.1(age)"),
    ("lss_fan", "value", "s(value)"),
    ("lss_fan", "idle", "s(idle)"),
    ("lss_fan", "scale:age", "s.1(age)"),
    ("lss_wave", "band", "s(group)"),
    ("lss_gamma", "value", "s(value)"),
    ("lss_gamma", "scale:age", "s.1(age)"),
    ("lss_gamma", "scale:value", "s.1(value)"),
]
LOOSER = {
    ("lss_fan", "value"): 2e-2,
    ("lss_by", "age:region[B]"): 5e-3,
    ("lss_curves", "idle"): 5e-3,
    ("lss_effects", "scale:broker"): 5e-3,
}


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("model, term, name", P_VALUES)
def test_p_values(model, term, name):
    """Term p-values in summary() or term_test() would disagree with mgcv.

    Pins SuperGLM p-values within 0.5% and SuperLSS p-values (Gaussian and gamma, including
    varying-spread columns ``lss_fan`` and ``lss_wave``, ordered splines, tensors, curves by
    group and ``"sz"``) within 0.1% (0.03% observed). ``LOOSER`` widens the tolerance for
    terms sensitive to REML's stopping point: p near 1e-4, a random effect and an idle curve.
    """
    if model.startswith("lss"):
        m = _every_parameter(("mgcv", model))
        where = "scale" if term.startswith("scale:") else m.parameter_names_[0]
        found = m.term_test(where, term.removeprefix("scale:")).p_value
    else:
        rows = _one_number(("mgcv", model)).summary()._coef_rows
        found = next(row.wald_p for row in rows if row.name == term and row.wald_p is not None)
    within = LOOSER.get((model, term), 1e-3 if model.startswith("lss") else 5e-3)
    assert found == pytest.approx(KEPT["mgcv"][model]["p"][name], rel=within)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("name", ["size", "power"])
def test_the_size_and_the_power(name):
    """Estimated negative binomial size, Tweedie power or their 95% intervals would be wrong.

    Pins ``estimate_theta`` and ``estimate_p`` without smooth terms against MASS and R's
    ``tweedie`` profile likelihood.
    """
    d, kept, options = _policies(), KEPT["R"][name], {"ci_alpha": 0.05, "xatol": 1e-9}
    if name == "size":
        model = sg.SuperGLM(sg.families.nb2(), terms=["age", REGION])
        found = model.estimate_theta(d, d.many, **options)
        value = found.theta_hat
    else:
        model = sg.SuperGLM(sg.Tweedie(p=1.5), terms=["age", REGION])
        found = model.estimate_p(d, d.cost, **options)
        value = found.p_hat
    assert value == pytest.approx(kept["value"], rel=1e-5)
    # superglm's size interval holds the fitted mean fixed, whereas R refits the mean at each size.
    part = 1e-3 if name == "size" else 1e-5
    np.testing.assert_allclose(found.ci(0.05), kept["interval"], rtol=part)


def test_the_power_beside_curves():
    """A user calling ``estimate_p()`` after ``fit_reml()`` with smooth curves would get a power differing from mgcv's by more than 0.01%."""
    d, kept = _policies(), KEPT["mgcv"]["power"]
    model = sg.SuperGLM(sg.Tweedie(p=1.5), terms=[AGE, VALUE, REGION]).fit_reml(d, d.cost)
    found = model.estimate_p(d, d.cost, xatol=1e-6)
    assert found.p_hat == pytest.approx(kept["value"], rel=1e-4)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("name, dealers", [("size", []), ("size_dealers", [effect("dealer")])])
def test_the_size_beside_curves_and_a_random_effect(name, dealers):
    """Pins that a negative binomial REML fit beside curves, with or without a random effect,
    matches mgcv's size within 0.1% and linear predictors within 0.1% of mgcv's standard error.
    """
    d, kept = _policies(), KEPT["mgcv"][name]
    model = sg.SuperGLM(sg.families.nb2("auto"), terms=[AGE, VALUE, REGION, *dealers])
    model.fit_reml(d, d.many, reml_tol=1e-9, pirls_tol=1e-12, max_reml_iter=300)
    assert model.theta_ == pytest.approx(kept["value"], rel=SEARCHED)
    unit = np.array(kept["error"])
    np.testing.assert_allclose(
        model.predict_link(AT) / unit, kept["link"] / unit, rtol=0.0, atol=SEARCHED
    )


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("name", ["crossed", "nested", "crossed_gaussian", "crossed_gamma"])
def test_spreads_of_two_random_effects(name):
    """Random-effect standard deviations or predictions with two random effects would be wrong.

    Pins crossed and nested REML random-effect spreads and linear predictors for Poisson,
    Gaussian and gamma models against glmmTMB.
    """
    d, kept = _policies(), KEPT["glmmTMB"][name]
    family = {"crossed_gaussian": "gaussian", "crossed_gamma": "gamma"}.get(name, "poisson")
    y = d[{"gaussian": "lamount", "gamma": "amount", "poisson": "claims"}[family]]
    terms = ["age", REGION, *(effect(column) for column in kept["spread"])]
    model = sg.SuperGLM(family, terms=terms, link="log" if family == "gamma" else None)
    counts = family == "poisson"
    model.fit_reml(d, y, offset=d.cover if counts else None, reml_tol=1e-9, max_reml_iter=300)
    link = model.predict_link(AT, offset=AT.cover if counts else None)
    np.testing.assert_allclose(link, kept["link"], rtol=0.0, atol=1e-4)
    for column, spread in kept["spread"].items():
        assert model.random_effects(column).standard_deviation == pytest.approx(
            spread, rel=SEARCHED
        )


@pytest.mark.pins_behaviour
def test_the_total_of_a_book_and_the_interval_of_a_quantile():
    """Portfolio totals or posterior quantile intervals for a hurdle gamma model would be wrong.

    Pins ``portfolio`` (mean, standard deviation and quantiles) and ``posterior_bounds`` for
    the 95% quantile within four Monte Carlo standard errors (4,000 draws) of R's simulation.
    """
    model, draws = _every_parameter(("R", "hurdle_gamma")), 4_000
    total, kept = model.portfolio(_policies(), n_draws=draws), KEPT["R"]["total"]
    error = kept["sd"] / np.sqrt(draws)
    assert total.total_mean == pytest.approx(kept["mean"], abs=4 * error)
    assert total.total_sd == pytest.approx(kept["sd"], rel=4 / np.sqrt(2 * draws))
    # Asymptotic standard error of a sample quantile: sqrt(q (1 - q) / draws) / density.
    for (q, height), value in zip(((0.5, 0.399), (0.9, 0.175), (0.99, 0.0267)), kept["quantiles"]):
        near = 4 * error * np.sqrt(q * (1 - q)) / height
        assert total.total_quantiles[q] == pytest.approx(value, abs=near)
    bounds = model.posterior_bounds(AT, ("quantile", 0.95), n_draws=draws, level=0.9)
    kept = {name: np.array(v) for name, v in KEPT["R"]["quantile"].items() if name != "call"}
    np.testing.assert_allclose(bounds["sd"], kept["sd"], rtol=4 / np.sqrt(2 * draws))
    near = 4 * np.sqrt(0.05 * 0.95 / draws) / 0.103
    for end in ("lower", "upper"):
        np.testing.assert_allclose(
            bounds[end] / kept["sd"], kept[end] / kept["sd"], rtol=0.0, atol=near
        )


# Workbook reader using only openpyxl and the rating formulas stated in each sheet's notes.


def _interval(key):
    ends = re.fullmatch(r"[\[(](.+), (.+)[\])]", str(key))
    return ends and (float(ends[1]), float(ends[2]))


def _tables(sheet):
    """Yield ``(title, note, header, rows)`` for each table on a rating sheet.

    Main-effect tables start on Excel row 5; interaction tables start below row 7 where
    column A alone holds a ``":"`` title.
    """
    grid = [[cell.value for cell in row] for row in sheet.iter_rows()]
    alone = (i for i, r in enumerate(grid) if i > 6 and ":" in str(r[0]) and not any(r[1:]))
    for i in (4, *alone):
        starts = [j for j, v in enumerate(grid[i]) if v is not None]
        for j, end in zip(starts, [*starts[1:], len(grid[i])], strict=True):
            header = [h for h in grid[i + 2][j:end] if h is not None]
            rows = []
            for row in grid[i + 3 :]:
                if row[j] is None:
                    break
                rows.append(row[j : j + len(header)])
            yield grid[i][j], grid[i + 1][j] or "", header, rows


def _row(rows, x):
    if _interval(rows[0][0]):
        return [r for r in rows if _interval(r[0]) and _interval(r[0])[0] <= x][-1]
    named = {str(r[0]): r for r in rows}
    return named.get(str(x)) or named["(any other level)"]


def _factor(table, policy):
    title, note, header, rows = table
    first, *second = title.split(":")
    if second:
        slope = re.match(r"factor = Relativity \^ \(\((\w+) - ([\d.e-]+)\) / ([\d.e-]+)\)", note)
        if slope:
            size = (policy[slope[1]] - float(slope[2])) / float(slope[3])
            return _row(rows, policy[header[0]])[1] ** size
        row = _row(rows, policy[header[0] if header[0] in policy else first])
        return row[[str(h) for h in header].index(str(policy[second[0]]))]
    if rows[0][0] == "per_unit":
        assert note == f"factor = Relativity ^ {title}"
        return rows[0][1] ** policy[title]
    row = _row(rows, policy[title])
    ends = _interval(row[0])
    if "a" in header and ends and all(map(isfinite, ends)):
        assert note.startswith(f"Evaluate this block: u = ({title} - lower) / (upper - lower)")
        a, b, c, d = row[header.index("a") :]
        u = (policy[title] - ends[0]) / (ends[1] - ends[0])
        return exp(a + u * (b + u * (c + u * d)))
    return row[header.index("Relativity")]


def _rated(sheet, policies):
    base, floor, tables = sheet["C2"].value, 0.0, list(_tables(sheet))
    assert sheet["A2"].value == "Base"
    assert tables
    if sheet["A3"].value == "Floor":
        assert "= floor + base x product of the relativities" in sheet["A4"].value
        floor = sheet["C3"].value
    return [floor + base * np.prod([_factor(t, p) for t in tables]) for p in policies]


def _all_terms():
    slope = sg.term("idle", sg.Numeric())
    terms = [AGE, VALUE, REGION, BAND, slope, pair(REGION, slope), pair(AGE, REGION)]
    d = _policies()
    model = sg.SuperGLM("poisson", terms=[*terms, effect("dealer")])
    return model.fit_reml(d, d.claims, offset=d.cover, reml_tol=1e-9, max_reml_iter=300)


def _two_curves():
    family = sg.GammaLS()
    model = sg.SuperLSS(family, mean=[AGE, REGION, effect("dealer")], scale=[VALUE])
    with scales_at_the_fitted_means():  # Match mgcv's gammals joint-mode scale.
        return model.fit_reml(_policies(), _policies().amount, reml_tol=1e-8)


def _counts():
    family = sg.NegativeBinomialLS()
    model = sg.SuperLSS(family, mean=["age", REGION], theta=[REGION, sg.term("idle", sg.Numeric())])
    return model.fit(_policies(), _policies().many, inner_tol=1e-9)


def _amounts():
    model = sg.SuperLSS(sg.LogNormalLS(), mean=["age", REGION], scale=[REGION])
    return model.fit(_policies(), _policies().amount, inner_tol=1e-9)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "library, name, build, part",
    [
        ("mgcv", "book", _all_terms, 5e-4),
        ("mgcv", "book_lss", _two_curves, 1e-5),
        ("glmmTMB", "book_counts", _counts, 1e-5),
        ("R", "book_lognormal", _amounts, 1e-5),
    ],
    ids=["all terms", "gamma", "counts", "log-normal"],
)
def test_policies_rated_from_the_workbook(library, name, build, part, tmp_path):
    """Policies rated from an exported Excel workbook would disagree with the outside model.

    Pins 300 policies rated directly from the workbook's cells and notes across Poisson, gamma,
    negative binomial and log-normal models, and checks that the banded Poisson sheet stays
    within its own reported maximum prediction change.
    """
    d, kept, policies = _policies(), KEPT[library][name], _policies().head(300).to_dict("records")
    model, file = build(), tmp_path / "book.xlsx"
    if name != "book":
        model.export_rating_tables(file, d)
        book = openpyxl.load_workbook(file)
        for sheet in set(kept) - {"call"}:
            np.testing.assert_allclose(_rated(book[sheet], policies), kept[sheet], rtol=part)
        return
    rows = {"offset": d.cover, "offset_source": "months"}
    model.export_rating_tables(file, d, d.claims, **rows, continuous_kind="ppform")
    rated = _rated(openpyxl.load_workbook(file)["Rating Tables"], policies)
    np.testing.assert_allclose(rated, kept["rows"], rtol=part)
    model.export_rating_tables(file, d, d.claims, **rows)
    book = openpyxl.load_workbook(file)
    header, *lines = book["Discretization Impact"].values
    impact = pd.DataFrame(lines, columns=header)
    stated = impact.max_abs_prediction_change_pct[impact.exported.astype(bool)].max() / 100
    np.testing.assert_allclose(
        _rated(book["Rating Tables"], policies), kept["rows"], rtol=stated + part
    )
