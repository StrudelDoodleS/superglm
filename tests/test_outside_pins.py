"""Pin five features against numbers from outside statistical programs.

The five features are closed curves, a trend that varies along a curve, standard errors of
predictions and of their differences, chances and row tables above an amount, and the joint
chi-square test of a factor and an interaction in ``SuperGLM.summary()``. Fourteen tests
cover them: thirteen compare against stored numbers, and one calls SciPy inside the test.

``tests/oracles/outside_pins_reference.R`` and ``tests/oracles/outside_pins_reference.py``
print the stored numbers, one block per test under the test's name. The stored numbers come
from R 4.5.0, mgcv 1.9-5, glmmTMB 1.1.15.2, sandwich 3.1-3, pscl 1.5.9, statsmodels 0.15.0 and
patsy 1.0.3 on four small made-up tables in ``tests/fixtures/outside_pins/``. All tests fit and
query through public methods (the joint factor-test pin reads ``summary()._coef_rows`` for
unrounded statistics).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import CubicSpline

import superglm as sg
from superglm.links import CloglogLink

# Tolerance where a REML search chooses the smoothing: 0.001 of the outside standard error for a
# slope or linear predictor, and 0.001 relative for a standard error, spread, p-value or EDF.
# superglm's own stopping rule sets this bar: ``SuperGLM.fit_reml`` may stop 0.001 away in log
# smoothing parameter, and ``SuperLSS.fit_reml`` may stop at an objective gradient of 3e-5 under
# ``reml_tol=1e-7`` (3e-4 at its default). Moving smoothing that far in mgcv or glmmTMB shifts
# these numbers by at most 0.0006 of a standard error or 0.0005 of themselves; the outside
# searches ran on to 2e-8 in log smoothing parameter.
SEARCHED = 1e-3
# Tolerance where no smoothing search runs: 1e-6 in the same units. ``SuperGLM.fit`` stops on the
# relative change in deviance, leaving below 1e-10 of a standard error at ``tol=1e-12`` (its
# default 1e-6 may leave 1e-5). ``SuperLSS.fit`` at its default leaves below 2e-7 of a chance,
# and the outside programs ran far past their defaults to leave at most 3e-8.
SOLVED = 1e-6

BOOKS = Path(__file__).parent / "fixtures" / "outside_pins"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
VALUES = 2 + 58 * np.array([0, 40, 80, 120, 160, 199]) / 199
QUOTES = pd.DataFrame(
    {
        "dealer": ["d00", "d11", "new", "d05"],
        "area": ["A", "B", "A", "C"],
        "age": [30, 45, 30, 72],
        "exposure": [1, 0.5, 1, 0.25],
    }
)
POLICIES = pd.DataFrame(
    {
        "region": ["A", "B", "C", "A"],
        "age": [30, 45, 72, 60],
        "le": np.log(np.array([12, 6, 3, 24]) / 12),  # Log of policy years on risk.
    }
)


def _book(name):
    return pd.read_csv(BOOKS / f"{name}.csv")


def _agree(estimate, error, outside, outside_error, part):
    """Assert estimates and standard errors agree with outside values.

    Each estimate lies within ``part`` of the outside standard error, and each standard error
    lies within ``part`` of the outside one.
    """
    unit = np.array(outside_error)
    np.testing.assert_allclose(estimate / unit, outside / unit, rtol=0.0, atol=part)
    np.testing.assert_allclose(error, outside_error, rtol=part)


def _by_month(basis, claims, **model):
    """Return an unfitted Poisson model of named months with its rows, claims and offset."""
    d = _book("months")
    season = sg.OrderedCategorical(order=MONTHS, basis=basis)
    named = pd.DataFrame({"month": np.array(MONTHS)[d["month"] - 1]})
    model = sg.SuperGLM("poisson", features={"month": season}, **model)
    return model, named, d[claims], np.log(d["exposure"])


def _month_errors(model):
    """Return each month's standard error about the curve mean, from January to December."""
    table = model.relativities(with_se=True, centering="mean")["month"].set_index("level")
    return table.loc[MONTHS, "se_log_relativity"]


@pytest.mark.pins_behaviour
def test_a_closed_seasons_errors_and_p_value_are_mgcvs():
    """Monthly standard errors on a closed curve, or a weak season's p-value, would be wrong.

    Pins each month's standard error on a closed seasonal curve, plus the p-value and EDF of a
    weak season, against mgcv 1.9-5. Call:
    ``gam(clear ~ s(month, bs="cc", k=13) + offset(log(exposure)), poisson, knots=list(month=0:12), method="REML")``,
    and the same call with ``weak``.
    """
    model, X, claims, offset = _by_month(sg.Spline(period=12), "clear")
    errors = _month_errors(model.fit_reml(X, claims, offset=offset))
    mgcv = [0.06188721552, 0.06423872334, 0.06667579659, 0.06927832034, 0.07230356378]
    mgcv += [0.07532824125, 0.07640135174, 0.07448064703, 0.0714241602, 0.06807718953]
    mgcv += [0.06464921911, 0.06267711974]
    np.testing.assert_allclose(errors, mgcv, rtol=SEARCHED)

    model, X, claims, offset = _by_month(sg.Spline(period=12), "weak")
    model.fit_reml(X, claims, offset=offset)
    # Read the rating-table workbook's p-value; summary() rounds p-values to three decimals.
    summary = model.rating_table_payload(X, claims, offset=offset).summary
    (p,) = (row.p_value for row in summary.terms if row.kind == "smooth")
    assert p == pytest.approx(0.2075388964, rel=SEARCHED)
    assert model.result.effective_df == pytest.approx(1.771244861, rel=SEARCHED)


@pytest.mark.pins_behaviour
def test_a_closed_season_with_nothing_smoothed_is_patsys():
    """An unpenalised closed curve would misstate seasonal predictions or monthly standard errors.

    Pins a closed curve with inner knots 3, 6 and 9 and zero smoothing penalty against patsy 1.0.3
    in statsmodels 0.15.0. Compares the linear predictor by month number (also between two months
    and just before the join) and each month's standard error by name against a Poisson ``GLM`` of
    ``clear`` on ``cc(month, knots=[3, 6, 9], lower_bound=0, upper_bound=12) - 1`` with offset
    ``log(exposure)``.
    """
    d = _book("months")
    closed = sg.Spline(period=12, knots=[3.0, 6.0, 9.0], boundary=(0.0, 12.0))
    model = sg.SuperGLM("poisson", features={"month": closed}, spline_penalty=0.0)
    model.fit(d[["month"]], d["clear"], offset=np.log(d["exposure"]), tol=1e-12)
    predictor = model.predict_link(pd.DataFrame({"month": [*range(1, 13), 0.5, 11.75]}))
    patsy = [-1.155506632, -1.322751662, -1.561313201, -1.797085447, -1.994712559]
    patsy += [-2.12852619, -2.174499236, -2.115169569, -1.934716301, -1.640835784]
    patsy += [-1.335293309, -1.143371406, -1.124813213, -1.173848565]
    np.testing.assert_allclose(predictor, patsy, rtol=SOLVED)

    model, X, claims, offset = _by_month(closed, "clear", spline_penalty=0.0)
    errors = _month_errors(model.fit(X, claims, offset=offset, tol=1e-12))
    patsy = [0.04975289013, 0.05353399622, 0.06498799689, 0.04861714958, 0.05809331977]
    patsy += [0.07630811553, 0.05643046106, 0.05186219049, 0.07090826655, 0.05656674686]
    patsy += [0.04788279168, 0.06032777728]
    np.testing.assert_allclose(errors, patsy, rtol=SOLVED)


@pytest.mark.pins_behaviour
def test_a_closed_curve_between_and_beyond_its_knots_is_scipys():
    """Reading a closed curve between knots or wrapping past the join would distort predictions.

    Pins the curve shape between its knots and past the join against SciPy's periodic cubic spline,
    ``CubicSpline(knots, values, bc_type="periodic")``, through its own values at knots 0 to 12,
    evaluated every quarter month from -6 to 18. Tolerance is 1e-9 because both sides compute the
    same cubic, leaving only rounding (about 1e-15).
    """
    d = _book("months")
    closed = sg.Spline(period=12, extrapolation="wrap")
    model = sg.SuperGLM("poisson", features={"month": closed})
    model.fit_reml(d[["month"]], d["clear"], offset=np.log(d["exposure"]))

    def curve(month):
        return model.predict_link(pd.DataFrame({"month": month}))

    knots, quarters = np.arange(13.0), np.arange(-6.0, 18.25, 0.25)
    values = curve(knots)
    values[-1] = values[0]  # SciPy requires equal endpoints to the last bit.
    scipys = CubicSpline(knots, values, bc_type="periodic")
    np.testing.assert_allclose(curve(quarters), scipys(quarters), rtol=0.0, atol=1e-9)


def _varying_trend():
    """Return a value curve, a numeric year term and the year's slope along that curve."""
    value = sg.s("value", kind="cr", knots=[6, 10, 15, 21, 28, 38], boundary=(2, 60))
    year = sg.term("year", sg.Numeric())
    return [value, year, sg.interaction(value, year)]


def _trend_table(model):
    """Return the yearly log slope and its standard error at ``VALUES`` from the pair's table."""
    table = model.relativities(with_se=True)["value:year"].iloc[[0, 40, 80, 120, 160, 199]]
    np.testing.assert_allclose(table["x"], VALUES)
    return table["log_total_relativity"], table["se_log_total_relativity"]


@pytest.mark.pins_behaviour
def test_a_trend_along_a_curve_and_its_error_are_mgcvs():
    """A yearly trend varying along a curve would report the wrong slope, standard error or EDF.

    Pins the yearly trend at six values of a second variable, its standard error and total EDF
    against mgcv 1.9-5. Call:
    ``gam(claims ~ s(value, bs="cr", k=8) + s(value, by=since, bs="cr", k=8) + offset(log(exposure)), poisson, method="REML")``
    with ``since`` equal to the year minus its mean and the same knots.
    """
    d = _book("trends")
    model = sg.SuperGLM("poisson", terms=_varying_trend())
    model.fit_reml(d, d["claims"], offset=np.log(d["exposure"]))
    slope = [0.01198649362, 0.05258670627, 0.1184214528, 0.1813028739, 0.1907252837, 0.1713298646]
    error = [0.03024379317, 0.01497366902, 0.01594112902, 0.01764310972, 0.01673709091]
    error += [0.02669315356]
    _agree(*_trend_table(model), slope, error, SEARCHED)
    assert model.result.effective_df == pytest.approx(10.33527293, rel=SEARCHED)


@pytest.mark.pins_behaviour
def test_a_trend_along_a_curve_with_nothing_smoothed_is_statsmodels():
    """An unpenalised varying trend would report biased slopes or standard errors along the curve.

    Pins the same yearly trend and its standard error with zero smoothing penalty against
    statsmodels 0.15.0 with patsy 1.0.3. Call: a Poisson ``GLM`` of ``claims`` on
    ``wave + since:wave - 1``, where ``wave`` is
    ``cr(value, knots=[6, 10, 15, 21, 28, 38], lower_bound=2, upper_bound=60)``, with offset
    ``log(exposure)``.
    """
    d = _book("trends")
    model = sg.SuperGLM("poisson", terms=_varying_trend(), spline_penalty=0.0)
    model.fit(d, d["claims"], offset=np.log(d["exposure"]), tol=1e-12)
    slope = [0.02659227909, 0.05923983746, 0.1181092962, 0.1989054039, 0.1830046231, 0.1707244131]
    error = [0.05059737559, 0.02291133904, 0.02193599692, 0.02028519797, 0.02071337054]
    error += [0.02950527797]
    _agree(*_trend_table(model), slope, error, SOLVED)


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.pins_behaviour
def test_a_trend_in_the_mean_and_in_the_spread_is_mgcvs():
    """Mean and log-spread trends along a curve would report wrong slopes or standard errors.

    Pins the yearly trend (2022 minus 2021) of the mean and of the log spread, with their standard
    errors, against mgcv 1.9-5. Call:
    ``gam(list(loss ~ s(value, bs="cr", k=8) + s(value, by=since, bs="cr", k=8), ~ s(value, bs="cr", k=8) + s(value, by=since, bs="cr", k=8)), gaulss(b=0), method="REML")``.
    """
    d = _book("trends")
    law = sg.GaussianLS(scale_floor=0.0)
    model = sg.SuperLSS(law, law.location(*_varying_trend()), law.scale(*_varying_trend()))
    model.fit_reml(d, d["loss"], reml_tol=1e-7)
    at = pd.DataFrame({"value": VALUES})
    slope, error = model.predict_link(
        at.assign(year=2022), reference=at.assign(year=2021), se_fit=True
    )
    mean = [0.1010929815, 0.4572342068, 0.8111774416, 1.129297865, 1.396965965, 1.633180035]
    mean_error = [0.1539230684, 0.09632939554, 0.08824295124, 0.09203795085, 0.1100384924]
    mean_error += [0.1745913887]
    _agree(slope["location"], error["location"], mean, mean_error, SEARCHED)
    spread = [0.006713618982, 0.1204378002, 0.2334363511, 0.3404726964, 0.4419606991, 0.5384492253]
    spread_error = [0.0917412361, 0.06306357484, 0.04794246546, 0.04720839016, 0.06255375765]
    spread_error += [0.09193549014]
    _agree(slope["scale"], error["scale"], spread, spread_error, SEARCHED)


@pytest.mark.pins_behaviour
def test_a_dealer_never_seen_has_glmmtmbs_error():
    """A quote for an unseen dealer would understate uncertainty without between-dealer spread.

    Pins the between-dealer spread, linear predictors and prediction standard errors (adding that
    spread for an unseen dealer) against glmmTMB 1.1.15.2. Call:
    ``glmmTMB(claims ~ age + offset(log(exposure)) + (1 | dealer), poisson, REML=TRUE)``; standard
    errors come from a refit holding the spread fixed at its REML estimate, because glmmTMB's own
    errors add uncertainty in the spread whereas superglm's do not. Without the spread, the third
    standard error would be 0.158.
    """
    d = _book("dealers")
    model = sg.SuperGLM("poisson", features={"dealer": sg.RandomEffect(), "age": sg.Numeric()})
    model.fit_reml(d, d["claims"], offset=np.log(d["exposure"]))
    spread = model.random_effects("dealer").variance_component ** 0.5
    assert spread == pytest.approx(0.490490251, rel=SEARCHED)
    with pytest.warns(UserWarning, match="unseen level"):
        quoted = model.predict_link(QUOTES, np.log(QUOTES["exposure"]), se_fit=True)
    predictor = [-0.808631985, -2.445221742, -1.461241451, -3.44934638]
    _agree(*quoted, predictor, [0.2235236691, 0.1101345786, 0.5151636809, 0.1845683257], SEARCHED)


def _apart(model, **options):
    """Return log differences (quote 1 minus 2, quote 2 minus 4) and their standard errors."""
    left, right = (QUOTES.iloc[rows].reset_index(drop=True) for rows in ([0, 1], [1, 3]))
    offsets = {"offset": np.log(left["exposure"]), "reference_offset": np.log(right["exposure"])}
    return model.predict_link(left, reference=right, se_fit=True, **offsets, **options)


@pytest.mark.pins_behaviour
def test_errors_when_a_dealers_rows_move_together_are_sandwichs():
    """Clustered standard errors and mean limits would drift when a dealer's rows move together.

    Pins dealer-clustered standard errors of quotes and of two quote differences, plus 95% limits
    of the mean, against R's ``glm`` with sandwich 3.1-3. Call:
    ``vcovCL(glm(claims ~ area + age + offset(log(exposure)), poisson), cluster=dealer, type="HC0", cadjust=FALSE)``.
    The first difference has standard error 0.094 under the ordinary covariance and 0.176 with
    rows taken one by one.
    """
    d = _book("dealers")
    model = sg.SuperGLM("poisson", features={"area": sg.Categorical(base="A"), "age": sg.Numeric()})
    model.fit(d, d["claims"], offset=np.log(d["exposure"]), tol=1e-12)
    clustered = model.sandwich_covariance(cluster=d["dealer"])
    offset = np.log(QUOTES["exposure"])
    _, error = model.predict_link(QUOTES, offset, se_fit=True, covariance=clustered)
    sandwich = [0.1790791247, 0.1862329213, 0.1790791247, 0.2422017804]
    np.testing.assert_allclose(error, sandwich, rtol=SOLVED)
    apart = _apart(model, covariance=clustered)
    _agree(*apart, [0.7991900272, 1.265207783], [0.1341163378, 0.3441635586], SOLVED)
    ends = model.mean_interval(QUOTES, offset, covariance=clustered)
    lower = [0.1535162408, 0.06807398672, 0.1535162408, 0.01721343911]
    np.testing.assert_allclose(ends["mean_lower"], lower, rtol=SOLVED)
    upper = [0.3097556108, 0.1412617836, 0.3097556108, 0.0444828604]
    np.testing.assert_allclose(ends["mean_upper"], upper, rtol=SOLVED)


def test_errors_with_each_dealer_left_out_in_turn_are_sandwichs():
    """Pin ``cluster=`` standard errors without curves against R ``lm`` with sandwich 3.1-3.

    Reference call: ``vcovCL(lm(claims ~ area + age), cluster=dealer, type="HC3", cadjust=FALSE)``.
    Removing 99.9% of each left-out cluster shifts these values by at most 0.014%.
    """
    d = _book("dealers")
    model = sg.SuperGLM("gaussian", terms=[sg.cat("area", base="A"), "age"], cluster="dealer")
    model.fit(d, d["claims"])
    errors = [row.se for row in model.summary()._coef_rows if row.se is not None]
    sandwich = [1.390123129, 1.073139788, 1.702795678, 0.01479701577]
    np.testing.assert_allclose(errors, sandwich, rtol=2e-4)


@pytest.mark.pins_behaviour
def test_a_curves_part_and_a_difference_at_a_stated_smoothing_are_mgcvs():
    """Quotes, differences, curve contributions or EDF would drift at a fixed smoothing penalty.

    Pins four quotes, two differences, the age curve's contribution (each with its standard error)
    and total EDF at a stated smoothing penalty against mgcv 1.9-5. Call:
    ``gam(claims ~ s(age, bs="cr", k=6) + area + offset(log(exposure)), poisson, sp=...)`` with
    knots 18, 26, 36, 50, 65 and 80, where ``sp`` is the same smoothing penalty as
    ``spline_penalty=2.0`` in mgcv's units (converted in ``outside_pins_reference.R``).
    """
    d = _book("dealers")
    age = sg.Spline(kind="cr", knots=[26, 36, 50, 65], boundary=(18.0, 80.0))
    features = {"age": age, "area": sg.Categorical(base="A")}
    model = sg.SuperGLM("poisson", features=features, spline_penalty=2.0)
    model.fit(d, d["claims"], offset=np.log(d["exposure"]), tol=1e-12)
    offset = np.log(QUOTES["exposure"])
    predictor = [-1.760666421, -2.444775671, -1.760666421, -3.497399232]
    error = [0.1043799029, 0.08898837314, 0.1043799029, 0.1719931797]
    _agree(*model.predict_link(QUOTES, offset, se_fit=True), predictor, error, SOLVED)
    _agree(*_apart(model), [0.6841092504, 1.05262356], [0.136185477, 0.209429635], SOLVED)
    parts, errors = model.term_contributions(QUOTES, offset, reference=None, se_fit=True)
    part = [-0.09606134876, -0.0952965379, -0.09606134876, -0.04186312267]
    error = [0.08511181489, 0.06204540249, 0.08511181489, 0.06330421571]
    _agree(parts["age"], errors["age"], part, error, SOLVED)
    assert model.result.effective_df == pytest.approx(6.963573535, rel=SOLVED)


def _policies():
    """Return the policy table with ``le``, the log of policy years on risk."""
    d = _book("policies")
    return d.assign(le=np.log(d["months"] / 12))


def _above(model, d, count, chances, by_region):
    """Check quote chances and expected policies by region for more than ``count`` claims."""
    np.testing.assert_allclose(1 - model.predict_cdf(POLICIES, count), chances, rtol=SOLVED)
    table = model.actual_expected(d, d["claims"], "region", above=count)
    np.testing.assert_allclose(table.expected, by_region, rtol=SOLVED)


@pytest.mark.pins_behaviour
def test_chances_where_the_size_has_terms_and_exposure_are_glmmtmbs():
    """A size predictor with terms and exposure would misstate tail chances or high quantiles.

    Pins the chance of a claim and of two or more, the 99% quantile and expected policies above 0
    and 1 by region against glmmTMB 1.1.15.2. Call:
    ``glmmTMB(claims ~ age + region + offset(le), dispformula=~ region + offset(le), nbinom2)``,
    then R's ``pnbinom`` and ``qnbinom``. Leaving exposure out of the size predictor reads 0.310,
    0.238, 0.090 and 0.386 for two or more claims.
    """
    d, nb = _policies(), sg.NegativeBinomialLS()
    region = sg.cat("region", base="A")
    model = sg.SuperLSS(nb, nb.mean("age", region, offset="le"), nb.theta(region, offset="le"))
    model.fit(d, d["claims"])
    np.testing.assert_array_equal(model.predict_quantile(POLICIES, 0.99), [8, 9, 5, 8])
    chances = [0.563885313, 0.386493306, 0.1896615846, 0.7009809523]
    by_region = [41.38419889, 45.26439807, 26.38306599]
    _above(model, d, 0, chances, by_region)
    chances = [0.3217830955, 0.2177944008, 0.08416658395, 0.4331645798]
    by_region = [20.17484645, 30.1099629, 17.93292882]
    _above(model, d, 1, chances, by_region)


@pytest.mark.pins_behaviour
def test_the_two_models_for_claims_are_pscls_hurdle():
    """Pairing an occurrence model with a truncated count model would misstate expected claims.

    Pins the claim-free guide's two-model pair (any claim, and count given a claim) against pscl
    1.5.9. Call:
    ``hurdle(claims ~ age + region + offset(le) | age + region + offset(le), dist="negbin", zero.dist="binomial", link="cloglog")``.
    The second model fits the parent law to rows with a claim truncated at zero, so its outputs
    are divided by its own chance of a claim; without that division, expected claims read 0.772,
    0.435, 0.097 and 1.350.
    """
    d, nb = _policies(), sg.NegativeBinomialLS()
    used, terms = d["claims"] > 0, ["age", sg.cat("region", base="A")]
    any_claim = sg.SuperGLM("binomial", link=CloglogLink(), terms=terms)
    any_claim.fit(d, used, offset=d["le"], tol=1e-12)
    given = sg.SuperLSS(nb, nb.mean(*terms, offset="le"), nb.theta())
    given.fit(d[used], d.loc[used, "claims"], truncation=(0, None))
    chance = any_claim.predict(POLICIES, offset=POLICIES["le"])
    pscl = [0.5401841533, 0.373692689, 0.1880285227, 0.6927899767]
    np.testing.assert_allclose(chance, pscl, rtol=SOLVED)
    share = chance / (1 - given.predict_cdf(POLICIES, 0))
    pscl = [1.319486978, 0.8133764955, 0.2863338072, 2.055452289]
    np.testing.assert_allclose(share * given.predict(POLICIES), pscl, rtol=SOLVED)
    pscl = [0.3182380908, 0.2015328825, 0.06445454047, 0.458039846]
    np.testing.assert_allclose(share * (1 - given.predict_cdf(POLICIES, 1)), pscl, rtol=SOLVED)


def test_the_tests_of_two_factors_and_their_cells_are_mgcvs():
    """The joint test line above a factor or categorical interaction in ``SuperGLM.summary()`` would disagree with mgcv.

    Pins the Wald chi-square (divided by its degrees of freedom) for ``region``, ``span`` and
    ``region:span`` against ``anova.gam`` in mgcv 1.9-5 for ``gam(y ~ age + region * span, ...)``:
    Poisson with ``offset(le)``, and Gaussian and log-link Gamma where mgcv reports F = chi2 / df.
    """
    d = _policies()
    d["span"] = np.where(d["months"] < 12, "short", "year")
    region, span = sg.cat("region", base="A"), sg.cat("span", base="year")
    terms = ["age", region, span, sg.interaction(region, span)]
    mgcv = {
        "poisson": [25.75120121 / 2, 0.6022360436, 2.369676913 / 2],
        "gaussian": [6.512532877, 1.034253082, 2.409073114],
        "gamma": [5.789799672, 3.073075535, 1.362520988],
    }
    for family, outside in mgcv.items():
        claims = d["claims"] + (family == "gamma")
        model = sg.SuperGLM(family, link="identity" if family == "gaussian" else "log", terms=terms)
        model.fit(d, claims, offset=d["le"] if family == "poisson" else None, tol=1e-12)
        rows = [row.heading for row in model.summary()._coef_rows if row.heading is not None]
        assert [row.name for row in rows] == ["region", "span", "region:span"]
        ratio = [row.wald_chi2 / row.ref_df for row in rows]
        np.testing.assert_allclose(ratio, outside, rtol=SOLVED)


@pytest.mark.pins_behaviour
def test_limits_for_policies_with_two_or_more_claims_are_rs_binom_test():
    """An exceedance table would miscount multi-claim policies or print wrong ratio limits.

    Pins observed and expected policies with two or more claims by region, and the simultaneous
    confidence limits on their ratio, against R 4.5.0. Call:
    ``glm(claims ~ age + region + offset(le), poisson)``, ``ppois(1, mean, lower.tail=FALSE)`` and
    ``binom.test(seen, policies, conf.level=1 - 0.05 / 3)`` for three regions at once. Normal
    limits would read 0.706 to 1.587, 0.552 to 1.020 and 0.503 to 1.048.
    """
    d = _policies()
    model = sg.SuperGLM("poisson", terms=["age", sg.cat("region", base="A")])
    model.fit(d, d["claims"], offset=d["le"], tol=1e-12)
    table = sg.actual_expected_table(model, d, d["claims"], d["region"], offset=d["le"], above=1)
    np.testing.assert_array_equal(table.actual, [23, 31, 20])
    expected = [20.06313081, 39.43042721, 25.79661373]
    np.testing.assert_allclose(table.expected, expected, rtol=SOLVED)
    lower, upper = [0.682940243, 0.5240027118, 0.466206854], [1.733027458, 1.078863548, 1.109165159]
    np.testing.assert_allclose(table.lower, lower, rtol=SOLVED)
    np.testing.assert_allclose(table.upper, upper, rtol=SOLVED)
