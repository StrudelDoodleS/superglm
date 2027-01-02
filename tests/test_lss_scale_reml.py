"""REML estimation of scale, dispersion, size, shape and power parameters in ``SuperLSS.fit_reml``.

Verifies estimates, standard errors and search behaviour against Gaussian closed forms and against
glmmTMB 1.1.15.2 (``REML = TRUE``), nlme 3.1-168 and mgcv 1.9-5 run as black boxes on the same
rows (``oracles/scale_reml_reference.R``).
"""

from __future__ import annotations

import tracemalloc
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, special

import superglm as sg
from superglm.distributional import model as model_module
from superglm.distributional.layout import StackedLayout
from superglm.distributional.posterior import link_standard_errors
from superglm.distributional.smoothing import derivatives, held, loop, newton
from superglm.distributional.smoothing.held import HeldPace, HeldStep, slopes_left
from superglm.distributional.solver.solver import _holding


def _normal():
    return sg.GaussianLS(scale_floor=0.0)


def _spread(model, term, parameter="location"):
    """Return the fitted standard deviation of a random-effect term."""
    return float(model.smoothing_parameters_[f"{parameter}:{term}#wiggle"]) ** -0.5


def _named(numbers):
    return [f"k{number:04d}" for number in numbers]


def _gradient_passes(monkeypatch):
    passes, one = [], derivatives._gradient_pass
    monkeypatch.setattr(
        derivatives, "_gradient_pass", lambda *a, **k: passes.append(1) or one(*a, **k)
    )
    return passes


def test_one_sigma_is_the_residual_sum_over_its_degrees_of_freedom():
    """A user fitting a Gaussian ``SuperLSS`` model with ``fit_reml`` would get the biased likelihood scale ``RSS / n`` instead of REML's ``RSS / (n - p)``, unweighted or with frequency weights.

    Also verifies that ``fit`` keeps the maximum-likelihood variance ``RSS / n``.
    """
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    y = (1 + frame["a"] - 0.5 * frame["b"] + rng.normal(size=60)).to_numpy()
    count = rng.integers(1, 4, 60).astype(float)
    design = np.column_stack([np.ones(60), frame])

    def model(**options):
        return sg.SuperLSS(_normal(), location=["a", "b", "c"], **options)

    def rss(weights):
        root = np.sqrt(weights)
        return float(np.linalg.lstsq(root[:, None] * design, root * y, rcond=None)[1][0])

    def sigma(fitted):
        return float(fitted.predict_parameters(frame[:1])["scale"].iloc[0])

    ones = np.ones(60)
    assert sigma(model().fit_reml(frame, y)) == pytest.approx((rss(ones) / 56) ** 0.5, rel=1e-4)
    counted = model(weight_semantics="frequency").fit_reml(frame, y, sample_weight=count)
    exact = (rss(count) / (count.sum() - 4)) ** 0.5
    assert sigma(counted) == pytest.approx(exact, rel=1e-4)
    assert sigma(model().fit(frame, y)) == pytest.approx((rss(ones) / 60) ** 0.5, rel=1e-5)


@pytest.mark.parametrize(("groups", "rows", "discrete"), [(100, 2, False), (600, 3, True)])
def test_balanced_groups_end_at_their_closed_form(groups, rows, discrete):
    """A user fitting balanced random-effect groups by ``fit_reml`` would get biased residual or group-effect spreads, or a wrong log-sigma standard error, instead of the ANOVA closed form.

    Checks ``sigma^2`` (within-group mean square), the between-group variance, and the log-sigma
    standard error ``1 / sqrt(2 * groups * (rows - 1))``, including on the structured arrow route
    in the second case.
    """
    rng = np.random.default_rng(groups)
    group = np.repeat(np.arange(groups), rows)
    y = 3.0 + rng.normal(size=groups)[group] + rng.normal(size=len(group))
    frame = pd.DataFrame({"g": _named(group)})
    fitted = sg.SuperLSS(_normal(), location=[sg.re("g")], discrete=discrete).fit_reml(frame, y)

    means = np.bincount(group, y) / rows
    within = np.sum((y - means[group]) ** 2) / (groups * (rows - 1))
    between = rows * np.var(means, ddof=1)
    sigma = float(fitted.predict_parameters(frame[:1])["scale"].iloc[0])
    assert sigma == pytest.approx(within**0.5, rel=1e-4)
    assert _spread(fitted, "g") == pytest.approx(((between - within) / rows) ** 0.5, rel=1e-3)
    error = link_standard_errors(fitted._model, frame[:1], covariance="corrected")[0, 1]
    assert error == pytest.approx((2 * groups * (rows - 1)) ** -0.5, rel=1e-3)


@pytest.mark.parametrize("rows", [[5, 8, 12, 30], [10] * 100], ids=["four", "hundred"])
def test_a_sigma_for_each_group_has_the_groups_own_degrees_of_freedom(rows, monkeypatch):
    """A user fitting per-group scales beside per-group means by ``fit_reml`` would get variances biased below ``RSS / (rows - 1)`` or a pass count that grows with the number of groups.

    A hundred equal-sized groups converge within the same pass limit as four groups.
    """
    rng = np.random.default_rng(5)
    group = np.repeat(np.arange(len(rows)), rows)
    sigma = np.resize([0.4, 1.0, 2.0, 0.7], len(rows))
    y = group % 4 + sigma[group] * rng.normal(size=len(group))
    frame = pd.DataFrame({"g": _named(group)})
    passes = _gradient_passes(monkeypatch)
    fitted = sg.SuperLSS(_normal(), location=[sg.cat("g")], scale=[sg.cat("g")])
    found = fitted.fit_reml(frame, y).predict_parameters(frame)["scale"].groupby(group).first()
    exact = pd.Series(y).groupby(group).std(ddof=1)
    # Stopping tolerance is 1e-3 of a log-sigma standard error (at most 0.35 here, for 5 rows).
    np.testing.assert_allclose(found, exact, rtol=3.5e-4)
    assert len(passes) <= 8


@pytest.mark.parametrize("scale", [[], ["z"]], ids=["one", "line"])
def test_with_nothing_to_smooth_the_correction_costs_one_refit(scale, monkeypatch):
    """A user calling ``fit_reml`` with no smooth terms would pay extra full refits or see chunked and binned fits reach different criteria if the one-refit REML start failed.

    Verifies one likelihood fit, one derivative pass for the determinant slope, one short warm
    refit, and agreement between chunked unbinned and binned (``discrete=True``) fits.
    """
    rng = np.random.default_rng(8)
    frame = pd.DataFrame(rng.normal(size=(4000, 2)), columns=["x", "z"])
    y = frame["x"] + rng.normal(size=4000) * np.exp(0.2 * frame["z"])
    model = sg.SuperLSS(_normal(), location=["x"], scale=scale)
    plain = model.fit(frame, y.to_numpy())._require_fitted().result
    passes = _gradient_passes(monkeypatch)
    found = model.fit_reml(frame, y.to_numpy())._require_fitted().smoothing
    fits = found.coefficient_fits
    assert len(fits) == 2 and len(passes) == 1
    assert sum(fit.iterations for fit in fits) <= plain.iterations + 1
    binned = sg.SuperLSS(_normal(), location=["x"], scale=scale, discrete=True)
    again = binned.fit_reml(frame, y.to_numpy())._require_fitted().smoothing
    assert again.objective == pytest.approx(found.objective, abs=1e-6)
    assert len(again.coefficient_fits) == 2


@pytest.mark.parametrize("mean", [["x"], [sg.s("x", k=7)]], ids=["line", "curve"])
def test_a_date_beside_the_days_since_a_start_leaves_the_scale_where_it_is(mean):
    """A user putting two collinear scale columns of large raw magnitude (such as a date near 45,000 beside a spread of three) in ``fit_reml`` would see the search stop falsely converged at its start, raise an error beside a smooth, or give different predictions and standard errors than with one column alone."""
    rng = np.random.default_rng(16)
    x, z = rng.normal(size=(2, 300))
    frame = pd.DataFrame({"x": x, "z": z, "date": 45_000 + z, "seconds": (20_000 + z) * 86_400})
    y = 0.7 * x + rng.normal(size=300) * np.exp(0.3 * z)

    def links(*terms):
        fitted = sg.SuperLSS(_normal(), location=mean, scale=list(terms)).fit_reml(frame, y)
        assert fitted.result_.converged
        return fitted.predict_link(frame, se_fit=True)

    expected, errors = links("z")
    assert np.ptp(expected["scale"]) > 1.0
    for terms in (("date", "z"), ("date", "seconds")):
        found, own = links(*terms)
        assert np.max(np.abs(found - expected) / errors) < 1e-3
        np.testing.assert_allclose(own, errors, rtol=1e-4)


def test_a_slope_that_cannot_be_computed_is_not_called_an_optimum(monkeypatch):
    """A user whose smoothing search cannot compute the held-scale derivative would receive a silently converged fit or an unhandled exception instead of ``converged=False`` with reason ``"derivative_unavailable"`` and a warning.

    Tested both with a smooth mean term and with nothing to smooth.
    """

    def refused(*args, **options):
        raise np.linalg.LinAlgError("no axes")

    monkeypatch.setattr("superglm.distributional.smoothing.held.eigh", refused)
    rng = np.random.default_rng(16)
    frame = pd.DataFrame(rng.normal(size=(200, 2)), columns=["x", "z"])
    y = frame["x"] + rng.normal(size=200) * np.exp(0.3 * frame["z"])
    for mean in (["x"], [sg.s("x", k=7)]):
        fitted = sg.SuperLSS(_normal(), location=mean, scale=["z"])
        with pytest.warns(sg.ConvergenceWarning, match="did not converge"):
            fitted.fit_reml(frame, y.to_numpy())
        assert not fitted.result_.converged
        assert fitted.smoothing_convergence_reason_ == "derivative_unavailable"


@pytest.mark.pins_behaviour
def test_a_site_beside_many_groups_in_a_scale_forms_no_square_of_the_groups(monkeypatch):
    """Pins that ``with_held()`` builds the held-column metric from only the held columns rather than forming a quadratic Gram matrix over all scale columns.

    Beside an 800-level random effect in the scale, peak memory stays small because only the three unpenalised ``site`` columns are multiplied.
    """
    held, peaks = model_module.with_held, []

    def measured(*args, **options):
        tracemalloc.start()
        try:
            return held(*args, **options)
        finally:
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()

    monkeypatch.setattr(model_module, "with_held", measured)
    rng = np.random.default_rng(6)
    group = np.repeat(np.arange(800), 4)
    frame = pd.DataFrame({"g": _named(group), "site": rng.choice(list("abc"), len(group))})
    scale = np.exp(0.35 * rng.normal(size=800)[group])
    terms = [sg.cat("site"), sg.re("g")]
    sg.SuperLSS(_normal(), scale=terms, discrete=True).fit_reml(
        frame, scale * rng.normal(size=len(group))
    )
    assert max(peaks) < 0.1 * 8 * 800**2


@pytest.mark.parametrize(
    "family", [sg.GaussianLS(), _normal(), sg.GammaLS()], ids=["gaussian", "no floor", "gamma"]
)
def test_a_group_with_equal_readings_is_named_and_moves_no_other(family, monkeypatch):
    """A user fitting per-group scales when one group has identical responses would see the fit fail to converge, emit an overflow warning, corrupt other groups' scales, or publish a spurious standard error for the degenerate group.

    Verifies that the fit converges in at most 15 gradient passes, names the degenerate group in a
    warning, leaves only its scale standard error blank, and matches the other groups' scales from
    a fit without that group.
    """
    rng = np.random.default_rng(7)
    group = np.repeat(np.arange(5), [2, 9, 12, 7, 20])
    y = np.exp(0.3 * group) * rng.gamma(9.0, 1 / 9.0, len(group))
    y[1] = y[0]
    frame, rest = pd.DataFrame({"g": _named(group)}), group > 0
    terms = {name: [sg.cat("g")] for name in (family.parameters[0].name, "scale")}
    passes = _gradient_passes(monkeypatch)
    with pytest.warns(sg.ConvergenceWarning, match=r"no estimate for 'scale:g\[0\]'\.") as said:
        fitted = sg.SuperLSS(family, **terms).fit_reml(frame, y)
    assert not any("overflow" in str(warning.message) for warning in said)
    assert fitted.result_.converged and len(passes) <= 15
    with pytest.warns(sg.NonEstimablePredictionWarning, match="2 rows"):
        blank = np.isnan(link_standard_errors(fitted._model, frame))
    np.testing.assert_array_equal(blank, np.column_stack([0 * rest, ~rest]))
    without = sg.SuperLSS(family, **terms).fit_reml(frame[rest], y[rest])
    np.testing.assert_allclose(
        fitted.predict_parameters(frame)["scale"][rest],
        without.predict_parameters(frame[rest])["scale"],
        rtol=3.5e-4,  # Stopping tolerance of 1e-3 standard errors, as above.
    )


@pytest.mark.parametrize("readings", [[0.3], [0.3, 0.3]], ids=["one", "two equal"])
def test_only_a_group_without_scatter_lacks_a_scale_s_error_whatever_the_reference(readings):
    """A user changing the reference level of a scale factor when one group has zero scatter (one reading or two equal readings) would get blanked or distorted standard errors on the other groups, or spurious variation in posterior draws for the degenerate group.

    In every coding, only the degenerate group has a blank scale standard error and fixed posterior
    draws, while the others match ``1 / sqrt(2 (rows - 1))`` for log sigma.
    """
    rng, group = np.random.default_rng(712), np.repeat(np.arange(3), [len(readings), 12, 8])
    y, frame = np.r_[readings, rng.normal(size=20)], pd.DataFrame({"g": _named(group)})
    rows, exact = frame.drop_duplicates(), [np.nan, 22**-0.5, 14**-0.5]
    for number, base in enumerate(_named(range(3))):
        terms = {"location": [sg.cat("g")], "scale": [sg.cat("g", base=base)]}
        level = "reference level" if number == 0 else "0"
        with pytest.warns(sg.ConvergenceWarning, match=rf"no estimate for 'scale:g\[{level}\]'\."):
            fitted = sg.SuperLSS(_normal(), **terms).fit_reml(frame, y)
        assert fitted.result_.total_effective_df == pytest.approx(5.0, abs=1e-6)
        with pytest.warns(sg.NonEstimablePredictionWarning, match="1 row"):
            errors = link_standard_errors(fitted._model, rows)[:, 1]
        np.testing.assert_allclose(errors, exact, rtol=1e-3)
        drawn = fitted.posterior_draws(50).coefficients[:, fitted._model.layout.held]
        levels = np.eye(3)[:, np.arange(3) != number]
        spread = np.std(drawn @ np.column_stack([np.ones(3), levels]).T, axis=0)
        assert spread[0] < 1e-6 < 0.1 < np.min(spread[1:])


@pytest.mark.parametrize("base", _named([0, 2]))
def test_a_column_beside_twice_itself_is_not_lost_with_a_lone_row_among_many(base):
    """A user with both a single-row group (1 of 211 rows) and a collinear numeric column in the scale would see non-degenerate scale standard errors blanked or altered if collinearity were confused with a zero-scatter group.

    Only the single-row group is named and blanked, and adding ``x2 = 2 * x + 3`` leaves the
    remaining standard errors unchanged under either reference level.
    """
    rng, group = np.random.default_rng(3), np.repeat(np.arange(4), [1, 60, 80, 70])
    x = rng.uniform(size=211)
    y = 0.5 * group + (0.4 + 0.1 * group) * np.exp(0.5 * x) * rng.normal(size=211)
    frame = pd.DataFrame({"g": _named(group), "x": x, "x2": 2 * x + 3})
    rows, errors = frame.drop_duplicates("g"), []
    for columns in (["x"], ["x", "x2"]):
        terms = {"location": [sg.cat("g")], "scale": [sg.cat("g", base=base), *columns]}
        with pytest.warns(
            sg.ConvergenceWarning, match=r"no estimate for 'scale:g\[[a-z0-9 ]+\]'\."
        ):
            fitted = sg.SuperLSS(sg.GaussianLS(), **terms).fit_reml(frame, y)
        with pytest.warns(sg.NonEstimablePredictionWarning, match="1 row"):
            errors.append(link_standard_errors(fitted._model, rows)[:, 1])
    assert np.isnan(errors[0]).tolist() == [True, False, False, False]
    np.testing.assert_allclose(errors[1], errors[0], rtol=1e-3)


@pytest.mark.parametrize("floor", [0.0, 0.3, 0.49])
def test_a_floor_under_the_scale_changes_no_standard_error(floor):
    """A user fitting ``GaussianLS(scale_floor=...)`` by ``fit_reml`` would get a wrong standard error for sigma if the shifted log link's curvature were omitted.

    With thirty group means and sigma at 0.5, the standard error of sigma matches
    ``sigma / sqrt(2 (n - p))`` across all three scale floors.
    """
    rng, group = np.random.default_rng(625), np.repeat(np.arange(30), 2)
    noise = rng.normal(size=60)
    noise -= (np.bincount(group, noise) / 2)[group]
    y = rng.normal(size=30)[group] + 0.5 * noise / np.sqrt(noise @ noise / 30)
    frame, family = pd.DataFrame({"g": _named(group)}), sg.GaussianLS(scale_floor=floor)
    fitted = sg.SuperLSS(family, location=[sg.cat("g")]).fit_reml(frame, y)
    sigma = float(fitted.predict_parameters(frame[:1])["scale"].iloc[0])
    error = link_standard_errors(fitted._model, frame[:1])[0, 1] * (sigma - floor)
    # Stopping tolerance is 1e-3 of the link standard error (6.5 at the highest scale floor, 0.49).
    assert (sigma, error) == pytest.approx((0.5, 0.5 / 60**0.5), rel=6.5e-3)


@pytest.mark.parametrize("base", ["a", "b"])
def test_a_scale_just_above_its_floor_keeps_its_error(base):
    """A well-determined scale just above ``scale_floor`` must keep its standard error ``sigma / sqrt(2 (n - 1))`` under either reference.

    If this fails, a group whose real spread sits just above the floor has its scale standard error falsely blanked.
    """
    rng = np.random.default_rng(1)
    narrow, wide = rng.normal(size=600), rng.normal(size=400)
    y = np.r_[0.01006 * (narrow - narrow.mean()) / narrow.std(), 3.0 + 0.5 * wide]
    frame = pd.DataFrame({"g": np.repeat(["a", "b"], [600, 400])})
    terms = {"location": [sg.cat("g", base=base)], "scale": [sg.cat("g", base=base)]}
    fitted = sg.SuperLSS(sg.GaussianLS(), **terms).fit_reml(frame, y)
    sigma = float(fitted.predict_parameters(frame[:1])["scale"].iloc[0])
    error = link_standard_errors(fitted._model, frame[:1])[0, 1] * (sigma - 0.01)
    assert error == pytest.approx(sigma / (2 * 599) ** 0.5, rel=2e-2)


@pytest.mark.parametrize(
    ("family", "seed"), [(sg.GaussianLS(), 6), (sg.GammaLS(), 2)], ids=["gaussian", "gamma"]
)
def test_groups_met_almost_exactly_by_a_curve_end_in_a_few_passes(family, seed, monkeypatch):
    """A user fitting a scale per group beside a curve and a mean per group, on eight groups of
    two to six rows, would see a search that does not converge or takes several times the
    gradient passes if steps were measured in raw coefficients rather than link changes, or if
    trial starts followed the smoothing without a step limit."""
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(8), rng.integers(2, 7, 8))
    x = rng.uniform(size=len(group))
    y = rng.normal(size=8)[group] + np.sin(4 * x)
    y += np.exp(rng.normal(-0.7, 0.5, 8))[group] * rng.normal(size=len(group))
    level = family.parameters[0].name
    terms = {level: [sg.s("x", k=8), sg.cat("g")], "scale": [sg.cat("g")]}
    passes = _gradient_passes(monkeypatch)
    fitted = sg.SuperLSS(family, **terms).fit_reml(
        pd.DataFrame({"g": _named(group), "x": x}), y if level == "location" else np.exp(y)
    )
    assert fitted.result_.converged and len(passes) <= 20


def test_a_sigma_of_logarithms_has_their_closed_form_and_its_standard_error():
    """A user fitting a mean-parametrised log-normal model by ``fit_reml`` would get a biased sigma or log-sigma standard error if the deterministic ``sigma^2 / 2`` coupling between mean and scale were treated as noise.

    Verifies that ``sigma^2`` equals ``RSS / (n - p)`` on the log responses and the standard error
    of log sigma equals ``1 / sqrt(2 (n - p))``.
    """
    rng = np.random.default_rng(6)
    group = np.repeat(np.arange(30), 5)
    logs = 0.1 * group + 1.5 * rng.normal(size=150)
    frame = pd.DataFrame({"g": _named(group)})
    model = sg.SuperLSS(sg.LogNormalLS(scale_floor=0.0), mean=[sg.cat("g")])
    fitted = model.fit_reml(frame, np.exp(logs))
    within = np.sum((logs - pd.Series(logs).groupby(group).transform("mean")) ** 2) / 120
    sigma = float(fitted.predict_parameters(frame[:1])["scale"].iloc[0])
    assert sigma == pytest.approx(within**0.5, rel=1e-4)
    error = link_standard_errors(fitted._model, frame[:1])[0, 1]
    assert error == pytest.approx(240**-0.5, rel=1e-3)


def test_a_generalised_gamma_counts_the_groups_means_in_its_location_form_only():
    """A user fitting ``GeneralizedGammaLSS`` by ``fit_reml`` would get the wrong scale if the location form omitted the REML determinant correction or if the mean form held its scale out of the coefficient fit.

    At fixed scale and shape each group's location has a closed form with information
    ``n_g / scale^2``, so the location form minimises minus the log-likelihood less
    ``groups * log(scale)``, whereas the mean form keeps the scale at the likelihood peak given the
    fitted shape.
    """
    rng = np.random.default_rng(8)
    group = np.repeat(np.arange(30), 5)
    logs = 0.1 * group + 0.6 / 0.8 * np.log(rng.gamma(0.8**-2, 0.8**2, 150))
    frame = pd.DataFrame({"g": _named(group)})

    def criterion(scale, shape, counted):
        ratio = np.exp(shape / scale * logs)
        ratio /= (np.bincount(group, ratio) / 5)[group]
        a = shape**-2
        rows = np.log(shape / scale) + a * np.log(a) - special.gammaln(a) - a
        return -150 * rows - a * np.sum(np.log(ratio)) - counted * np.log(scale)

    def found(form):
        law = sg.GeneralizedGammaLSS(parametrisation=form, scale_floor=0.0)
        fitted = sg.SuperLSS(law, **{form: [sg.cat("g")]}).fit_reml(frame, np.exp(logs))
        assert fitted.result_.converged
        return fitted.predict_parameters(frame[:1])[["scale", "shape"]].iloc[0]

    best = optimize.minimize(
        lambda at: criterion(np.exp(at[0]), at[1], 30), [-0.5, 0.5], method="Nelder-Mead"
    )
    np.testing.assert_allclose(found("location"), [np.exp(best.x[0]), best.x[1]], rtol=1e-3)
    scale, shape = found("mean")
    peak = optimize.minimize_scalar(lambda at: criterion(at, shape, 0), bounds=(0.3, 1.0))
    assert scale == pytest.approx(peak.x, rel=1e-4)


@pytest.mark.pins_behaviour
def test_a_scale_has_no_limit_whatever_a_replay_of_its_fit_asks_for():
    """Pins corrected covariance for a random effect on a Gaussian ``SuperLSS`` scale.

    Requesting ``covariance="corrected"`` returns corrected draws and link standard errors on
    the scale predictor wider than the fixed-smoothing ones. The treatment of parameters that
    can run to a limit, such as negative binomial sizes, must not reach a Gaussian scale, which
    has no such limit.
    """
    rng = np.random.default_rng(0)
    group, x = np.repeat(np.arange(24), 3), rng.random(72)
    y = np.sin(5 * x) + 0.7 * rng.normal(size=24)[group]
    y += rng.normal(size=72) * np.exp(0.5 * rng.normal(size=24)[group])
    frame = pd.DataFrame({"g": _named(group), "x": x})
    model = sg.SuperLSS(sg.GaussianLS(), location=[sg.re("g"), "x"], scale=[sg.re("g")])
    fitted = model.fit_reml(frame, y)
    draws = fitted.posterior_draws(n_draws=20, covariance="corrected")
    assert draws.covariance_kind == "corrected"
    fixed, corrected = (
        fitted.predict_link(frame, covariance=kind, se_fit=True)[1]["scale"].to_numpy()
        for kind in ("fixed", "corrected")
    )
    # Accounting for smoothing-parameter uncertainty strictly widens the fixed-lambda SEs.
    assert np.all(corrected > 1.001 * fixed)


@pytest.mark.parametrize(("curve", "anchored"), [(1.0, True), (0.0, True), (-1.0, False)])
def test_the_last_refit_is_anchored_only_where_the_criterion_curves_upwards(curve, anchored):
    """A user calling ``fit_reml()`` on sparse data would see an error rather than a fit
    marked as not converged.

    Checks that ``slopes_left`` sets the refit anchor ``held_bend`` for non-negative criterion
    curvature, and leaves it out where the criterion curves materially downwards.
    """
    rng = np.random.default_rng(5)
    frame = pd.DataFrame({"x": rng.random(60)})
    family = sg.GaussianLS()
    model = sg.SuperLSS(family, location=["x"], scale=["x"]).fit_reml(frame, rng.normal(size=60))
    state = model._model._fit_state
    held = SimpleNamespace(curvature=np.diag([1.0, curve]), gradient=np.zeros(2))
    rows = state.retained_rows
    plan = family.bind_likelihood(rows.response, rows.likelihood_weights, rows.observation)
    left = slopes_left(family, state.layout, state.solver_result, rows.response, plan, held)
    assert (left.held_bend is not None) == anchored


@pytest.mark.parametrize(
    ("slope", "scale", "taken"), [(0.5, True, 2.0), (4.0, True, 1.0), (4.0, False, 2.0)]
)
def test_a_scale_s_even_steps_are_doubled_only_within_a_standard_error(slope, scale, taken):
    """A user fitting a scale far from its peak would see over-stepped, rejected trials if flat-tail step doubling fired above one standard error.

    When successive Newton steps stay the same length, a held scale doubles only within one
    standard error (as on a tail towards a boundary), whereas a held size still doubles further out.
    """
    one, none = np.eye(1), np.zeros((1, 0))
    step, gradient = np.ones(1), np.full(1, -slope)
    held = HeldStep(one, one, step, none, gradient, slope**0.5, none.T @ none, none, one, scale)
    np.testing.assert_allclose(HeldPace(last=(step, step)).step(held, held).step, taken)


def test_a_step_that_had_to_be_cut_is_not_asked_for_again_at_its_full_length(monkeypatch):
    """A user whose scale step must be shortened to stay inside a valid starting region (such as a small Tweedie dispersion) would suffer repeated backtracking on every round if the search did not remember the shortened step length.

    With two rows per group, a first step of 0.08, and trial starts limited to a log-sigma shift
    below 0.003, the fit still reaches the within-group variance in at most 100 trials.
    """
    trial, asked = loop._SmoothingSearch._trial_fit, []

    def near(search, lambdas, shift):
        asked.append(abs(shift[search.layout.held[0]]))
        return trial(search, lambdas, shift if asked[-1] < 0.003 else 0.0 * shift)

    monkeypatch.setattr(loop._SmoothingSearch, "_trial_fit", near)
    group = np.repeat(np.arange(30), 2)
    y, frame = np.random.default_rng(3).normal(size=60), pd.DataFrame({"g": _named(group)})
    fitted = sg.SuperLSS(_normal(), location=[sg.cat("g")]).fit_reml(frame, y)
    within = np.sum((y - (np.bincount(group, y) / 2)[group]) ** 2) / 30
    assert fitted.predict_parameters(frame[:1])["scale"].iloc[0] ** 2 == pytest.approx(within, 1e-3)
    assert len(asked) <= 100


def _one_curve_fitted(seed, **options):
    """Fit a Gaussian model with one smooth location curve and a constant sigma, returning the model and ``sigma² / (RSS / (n - edf))``."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=120)
    y, frame = np.sin(5 * x) + 0.6 * rng.normal(size=120), pd.DataFrame({"x": x})
    fitted = sg.SuperLSS(_normal(), location=[sg.s("x", k=8)]).fit_reml(frame, y, **options)
    at = fitted.predict_parameters(frame)
    left = 121 - fitted.result_.total_effective_df
    return fitted, at["scale"].iloc[0] ** 2 * left / np.sum((y - at["location"]) ** 2)


def test_the_finish_too_asks_for_no_start_that_could_not_be_read(monkeypatch):
    """A user whose Newton finish hits a narrow valid step region for a held scale would waste hundreds of trial fits (311 instead of 13 here, with a 0.001 limit) if the finish did not carry forward the shortened step length."""
    fit, asked = newton._TrialFitter.fit, []

    def near(fitter, lambdas, *, initial, reuse_source):
        at, known = fitter.layout.held[0], reuse_source.coefficients
        asked.append(abs(initial[at] - known[at]))
        start = initial if asked[-1] < 0.001 else known
        return fit(fitter, lambdas, initial=start, reuse_source=reuse_source)

    monkeypatch.setattr(newton._TrialFitter, "fit", near)
    assert _one_curve_fitted(4)[1] == pytest.approx(1.0, abs=1e-3)
    assert len(asked) <= 40


def test_after_a_shortened_step_a_scale_takes_its_own_second_derivative(monkeypatch):
    """After a shortened step, a held scale takes full second derivatives once without losing its
    step limits, and does not repeat full passes if that step is shortened too.

    Trials 1 and 3 are inflated by 1 so the endgame's first two steps are halved: the first
    Hessian pass averages scale curvature, the second clears ``held_scales`` for full second
    derivatives, and later passes do not clear it again, while ``HeldPace`` keeps ``scale=True``
    throughout. Mutation checks: without the refresh the second step reuses memory; without
    clearing ``held_scales`` it stays averaged; without suppressing a second refresh a later pass
    clears ``held_scales`` again.
    """
    fit, form, trials, passes = newton._TrialFitter.fit, newton.laml_derivatives, [], []
    pace, of_scale = HeldPace.step, []

    def two_refused(fitter, lambdas, **how):
        result, objective = fit(fitter, lambdas, **how)
        trials.append(objective)
        return result, objective + (len(trials) in (1, 3))

    def recorded(family, layout, *rows, **how):
        found = form(family, layout, *rows, **how)
        if how["want_hessian"]:
            passes.append((len(trials), layout.held_scales))
        return found

    monkeypatch.setattr(newton._TrialFitter, "fit", two_refused)
    monkeypatch.setattr(newton, "laml_derivatives", recorded)
    monkeypatch.setattr(
        HeldPace,
        "step",
        lambda own, held, *now: of_scale.append(held.scale) or pace(own, held, *now),
    )
    fitted, ratio = _one_curve_fitted(4, outer="efs+newton")
    assert fitted.result_.converged and ratio == pytest.approx(1.0, abs=1e-3)
    before = [scales for tried, scales in passes if tried == 0]
    assert before and all(before)
    assert [scales for tried, scales in passes if tried == 2] == [()]
    assert () not in [scales for tried, scales in passes if tried >= 4]
    assert of_scale and all(of_scale)


def test_rows_read_for_averaged_scales_do_not_serve_a_scale_s_own_curvature(monkeypatch):
    """A Hessian pass requesting full scale curvature ignores cached workspace rows built for
    averaged scales, so it never returns stale averaged curvature.

    At the search's last point, full scale curvature computed with a workspace seeded by an
    averaged-scale gradient pass matches a fresh full pass (and differs from the averaged value).
    Mutation check: ignoring ``held_scales`` in ``_GradientPass.matches`` returns the averaged
    curvature instead.
    """
    form, calls = newton.laml_derivatives, []

    def recorded(*rows, **how):
        calls.append((rows, how))
        return form(*rows, **how)

    monkeypatch.setattr(newton, "laml_derivatives", recorded)
    _one_curve_fitted(4, outer="efs+newton")
    (family, layout, *rows), how = calls[-1]

    def curvature(scales, want_hessian=True, reuse=None):
        given = {**how, "want_hessian": want_hessian, "reuse": reuse}
        found = form(family, replace(layout, held_scales=scales), *rows, **given)
        return found.held.curvature

    workspace = derivatives.LamlDerivativeWorkspace()
    curvature(layout.held_scales, want_hessian=False, reuse=workspace)
    own = curvature(())
    assert abs(own / curvature(layout.held_scales) - 1.0) > 1e-6
    np.testing.assert_allclose(curvature((), reuse=workspace), own, rtol=1e-10)


@pytest.mark.pins_behaviour
def test_a_smoothing_step_that_was_too_long_does_not_shorten_the_scales(monkeypatch):
    """Pins that smoothing backtracking does not shrink a held scale's step limit and slow fitting.

    Every second finish smoothing step is stretched 40 times so it is refused and halved; every
    share ``HeldPace.learn`` records stays 1 because the scale's own start stays readable.
    """
    propose, proposed = newton._NewtonEndgame._propose_step, []

    def far(search, **facts):
        proposal = propose(search, **facts)
        proposed.append(proposal)
        long = len(proposed) % 2 and hasattr(proposal, "step")
        return replace(proposal, step=40 * proposal.step) if long else proposal

    monkeypatch.setattr(newton._NewtonEndgame, "_propose_step", far)
    learn, shares = HeldPace.learn, []
    monkeypatch.setattr(HeldPace, "learn", lambda pace, x: shares.append(x) or learn(pace, x))
    fitted, ratio = _one_curve_fitted(3)
    assert ratio == pytest.approx(1.0, abs=1e-3)
    search = fitted._require_fitted().smoothing
    assert len(search.coefficient_fits) > len(search.history) + 5  # Steps were refused and halved.
    assert set(shares) == {1.0}


@pytest.mark.parametrize(
    ("family", "first", "strict", "seed"),
    [
        (sg.GammaLS(), "mean", False, 36),
        (sg.GammaLS(), "mean", True, 36),
        (sg.GeneralizedGammaLSS(parametrisation="location"), "location", False, 22),
    ],
    ids=["gamma", "gamma-strict", "shape-beside-scales"],
)
def test_smoothing_far_from_settled_is_not_left_to_the_finish(family, first, strict, seed):
    """A fit with held scales could end at a worse optimum with a curve flattened to a line.

    Checks 300 gamma rows with a curve per group and per-group scales: gamma (default and strict,
    seed 36) and generalised gamma with one common shape beside the scales (seed 22). All three
    must match ``outer="efs"`` within 0.01 (early hand-off left them 1.34, 1.34 and 3.36 higher).
    """
    rng, n = np.random.default_rng(seed), 300
    g, x, z = rng.integers(0, 4, n), rng.uniform(size=n), rng.uniform(size=n)
    mean = np.exp(1 + np.sin(5 * x) * (g == 1) + 0.5 * x * (g == 2) + 0.4 * np.cos(4 * z))
    cv = np.exp(-0.3 + 0.5 * (g == 3))
    y, frame = rng.gamma(1 / cv**2, mean * cv**2), pd.DataFrame({"g": _named(g), "x": x, "z": z})
    curve, groups = sg.s("x", k=8), sg.cat("g")
    terms = [curve, groups, sg.s("z", k=8), sg.interaction(curve, groups)]

    def least(**options):
        model = sg.SuperLSS(family, **{first: terms}, scale=[sg.cat("g")])
        return model.fit_reml(frame, y, **options)._require_fitted().smoothing.objective

    assert least(practical_reml=not strict) == pytest.approx(least(outer="efs"), abs=0.01)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scales_far_from_their_starting_values_add_no_smoothing_rounds(seed):
    """A fit whose group scales lie far from the family's rough start would waste smoothing rounds.

    On 600 log-normal rows fitted with ``GammaLS`` (one curve, four groups with log-scale SDs from
    0.010 to 0.020 while the response spans several log units), the fit converges in at most 6
    rounds (4 or 5 with a warmed scale level, vs 7 or 8 without).
    """
    rng, n = np.random.default_rng(seed), 600
    group, x = rng.integers(0, 4, n), rng.uniform(size=n)
    sigma = np.array([0.010, 0.012, 0.015, 0.020])[group]
    y = np.exp(5 + 3 * np.sin(5 * x) + sigma * rng.normal(size=n))
    model = sg.SuperLSS(sg.GammaLS(), mean=[sg.s("x", k=8)], scale=[sg.cat("g")])
    fitted = model.fit_reml(pd.DataFrame({"g": _named(group), "x": x}), y)
    assert fitted.result_.converged
    assert len(fitted._require_fitted().smoothing.history) <= 6


@pytest.mark.parametrize(
    ("within", "converged"),
    [(9.0, False), pytest.param(0.01, True, marks=pytest.mark.pins_behaviour)],
)
def test_a_refused_step_with_something_to_gain_is_not_called_converged(
    within, converged, monkeypatch
):
    """A user whose held-scale step is rejected at every length while meaningful criterion gain remains would receive a falsely converged fit.

    Every sigma step under ``within`` standard errors is flipped uphill (bypassing the direct
    likelihood-start shortcut); the search reports ``converged=False`` when gain remains above the
    stopping bar, and the ``pins_behaviour`` control (``within=0.01``) pins that a refused step
    below the bar still converges.
    """
    direct = "start_from_the_likelihood"
    monkeypatch.setattr(loop._SmoothingSearch, direct, lambda *start: False)
    step = HeldPace.step

    def uphill(pace, held, likelihood):
        taken = step(pace, held, likelihood)
        return replace(taken, step=-taken.step) if held.length < within else taken

    monkeypatch.setattr(HeldPace, "step", uphill)
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    model = sg.SuperLSS(_normal(), location=["a", "b", "c"])
    fitted = model.fit_reml(frame, (1 + frame["a"] + rng.normal(size=60)).to_numpy())
    assert fitted.result_.converged is converged


@pytest.mark.parametrize("book", [35, 46, 55, 82])
def test_a_tail_s_shape_ends_where_the_criterion_is_least(book):
    """A user fitting an unpenalised generalised Pareto tail shape by ``fit_reml`` on 50 tail values across six scale groups would see the fit stall at zero shape (dataset 35), reject every step on flat likelihood curvature (datasets 46 and 82), or wander off during the final refit when the likelihood has no interior shape peak (dataset 55).

    Compares the fitted shape against the explicit per-group LAML criterion and checks that the
    shape standard error reflects criterion curvature.
    """
    rng = np.random.default_rng(50_000 + book)
    group = np.r_[np.arange(6), np.arange(6), rng.integers(0, 6, 38)]
    y = 5000 * np.exp(0.16 * group) * ((1 - rng.random(50)) ** -0.7 - 1) / 0.7

    def criterion(shape):
        total = 0.0
        for level in range(6):
            own = y[group == level]

            def loss(log_scale, own=own):
                rows = np.log1p(shape * own * np.exp(-log_scale))
                return len(own) * log_scale + (1 + 1 / shape) * rows.sum()

            middle = np.log(np.median(own))
            box = {"bounds": (middle - 4, middle + 4), "method": "bounded"}
            at = optimize.minimize_scalar(loss, **box, options={"xatol": 1e-9}).x
            ratio = shape * own * np.exp(-at)
            total += loss(at) + 0.5 * np.log((1 + 1 / shape) * np.sum(ratio / (1 + ratio) ** 2))
        return total

    model = sg.SuperLSS(sg.GeneralizedParetoLSS(), scale=[sg.cat("g")], shape=[])
    frame = pd.DataFrame({"g": _named(group)})
    fitted = model.fit_reml(frame, y)
    shape = float(fitted.predict_parameters(frame[:1])["shape"].iloc[0])
    assert fitted.result_.converged
    assert criterion(shape) - min(map(criterion, np.linspace(0.02, 0.98, 49))) < 1e-4
    # Standard error uses criterion curvature, not the flat likelihood (103 in dataset 46).
    assert 1.0 < link_standard_errors(fitted._model, frame[:1])[0, 1] < 5.0


def test_two_instruments_that_read_every_item_once_end_at_grubbs_estimates():
    """A user estimating two instrument variances beside an item random effect by ``fit_reml`` would see one instrument's sigma collapse to zero on the final refit—where the likelihood has no interior peak—instead of matching Grubbs (1948, *JASA* 43).

    With ``s`` the sample covariance of the paired readings, the item variance is ``s_12`` and
    each instrument's variance is ``s_kk - s_12``.
    """
    rng = np.random.default_rng(4)
    readings = rng.normal(size=60)[:, None] + 0.6 * rng.normal(size=(60, 2))
    frame = pd.DataFrame({"item": _named(np.repeat(np.arange(60), 2)), "by": list("ab") * 60})
    terms = {"location": [sg.re("item"), sg.cat("by")], "scale": [sg.cat("by")]}
    fitted = sg.SuperLSS(_normal(), **terms).fit_reml(frame, readings.ravel())
    (own_a, shared), (_, own_b) = np.cov(readings.T)
    sigma = fitted.predict_parameters(frame[:2])["scale"]
    np.testing.assert_allclose(sigma, [(own_a - shared) ** 0.5, (own_b - shared) ** 0.5], rtol=1e-3)
    assert _spread(fitted, "item") == pytest.approx(shared**0.5, rel=1e-3)


def _site_of(rng, rows):
    return rng.choice(list("abc"), rows, p=[0.5, 0.3, 0.2])


def _book(name):
    """Return a simulated dataset with group column ``g`` and scale covariate ``z`` (categorical site or numeric)."""
    rng = np.random.default_rng(1100)
    by_site = pd.Series({"a": 0.6, "b": 1.0, "c": 1.7})
    if name == "gamma":
        g, z = np.repeat(np.arange(60), 3), _site_of(rng, 180)
        variation = 0.5 * by_site[z].to_numpy()
        mean = np.exp(1.0 + 0.5 * rng.normal(size=60)[g])
        y = mean * variation**2 * rng.gamma(variation**-2.0)
    else:
        g = np.repeat(np.arange(40), 5)
        z = _site_of(rng, 200) if name == "site" else rng.uniform(-1.0, 1.0, 200)
        sigma = by_site[z].to_numpy() if name == "site" else np.exp(0.1 + 0.6 * z)
        y = 0.8 * rng.normal(size=40)[g] + sigma * rng.normal(size=200)
    return pd.DataFrame({"g": _named(g), "z": z, "y": y})


# Reference values from glmmTMB (``REML = TRUE``): scale at the first row of each site (or first
# three rows for ``"number"``) and the random-effect standard deviation of ``g``.
OUTSIDE = {
    "site": ([0.611299678, 1.10354405, 1.54207521], 0.852871887),
    "number": ([0.767473163, 0.796041244, 1.48642152], 0.832580531),
    "gamma": ([0.333912258, 0.481689712, 0.78653356], 0.477404824),
}


@pytest.mark.parametrize("name", OUTSIDE)
def test_a_scale_that_differs_between_rows_is_the_outside_engines_reml(name):
    """A user modelling a covariate-varying Gaussian sigma or Gamma CV beside a random effect by ``fit_reml`` would get scales or a random-effect spread disagreeing with glmmTMB (``REML = TRUE``)."""
    book, (scales, spread) = _book(name), OUTSIDE[name]
    family = sg.GammaLS() if name == "gamma" else _normal()
    level, scale = [sg.re("g")], ["z" if name == "number" else sg.cat("z")]
    terms = {"mean" if name == "gamma" else "location": level, "scale": scale}
    fitted = sg.SuperLSS(family, **terms).fit_reml(book[["g", "z"]], book["y"].to_numpy())
    assert fitted.result_.converged
    found = fitted.predict_parameters(book)["scale"]
    found = found[:3] if name == "number" else found.groupby(book["z"]).first()
    np.testing.assert_allclose(found, scales, rtol=1e-4)
    assert _spread(fitted, "g", next(iter(terms))) == pytest.approx(spread, rel=1e-3)


def _counts():
    """Return 40 groups of six rows with negative binomial counts and compound Poisson-gamma totals."""
    rng = np.random.default_rng(1101)
    group = np.repeat(np.arange(40), 6)
    mean = np.exp(1.0 + 0.6 * rng.normal(size=40)[group])
    counts = rng.poisson(mean * rng.gamma(1.5, 1 / 1.5, 240))
    claims = rng.poisson(mean)
    totals = np.where(claims > 0, rng.gamma(np.maximum(claims, 1)), 0.0)
    return pd.DataFrame({"g": _named(group), "counts": counts, "totals": totals})


# Reference values from mgcv REML with factor ``g``: ``nb()`` size, ``tw()`` dispersion and power.
@pytest.mark.parametrize(
    ("name", "family", "outside"),
    [
        ("counts", sg.NegativeBinomialLS, {"theta": 2.09949761}),
        ("totals", sg.TweedieLSS, {"dispersion": 1.38025149, "power": 1.48661272}),
    ],
)
def test_a_constant_size_or_power_is_so_with_nothing_to_smooth(name, family, outside):
    """A user fitting a constant negative binomial size or Tweedie dispersion and power beside 40 group means on 240 rows with ``fit_reml`` would get parameters disagreeing with mgcv (the size is half as large again when estimated at the fitted means)."""
    book = _counts()
    fitted = sg.SuperLSS(family(), mean=[sg.cat("g")]).fit_reml(book[["g"]], book[name])
    found = fitted.predict_parameters(book[:1])[list(outside)].iloc[0]
    np.testing.assert_allclose(found, list(outside.values()), rtol=5e-4)


def _thin():
    """Return negative binomial counts for 200 groups of one or two rows each (mean 3, size 2, group-effect spread 0.5)."""
    rng = np.random.default_rng([71, 2])
    group = np.repeat(np.arange(200), rng.integers(1, 3, 200))
    mean = 3.0 * np.exp(0.5 * rng.normal(size=200)[group])
    y = rng.poisson(mean * rng.gamma(2.0, 0.5, len(group)))
    return pd.DataFrame({"g": _named(group), "y": y})


def test_a_size_beside_groups_of_one_or_two_rows_is_mgcvs():
    """A user fitting a negative binomial size beside a random effect with one or two rows per group would hit ``"did not converge"`` near a size of 23 if the size and group spread alternated instead of stepping jointly, because the size absorbs half the curvature of the group spread."""
    book, family = _thin(), sg.NegativeBinomialLS()
    fitted = sg.SuperLSS(family, mean=[sg.re("g")]).fit_reml(book[["g"]], book["y"])
    assert fitted.result_.converged
    size = fitted.predict_parameters(book[:1])["theta"].iloc[0]
    # Reference size and group-effect spread from mgcv:
    # gam(y ~ s(g, bs = "re"), family = nb(), method = "REML").
    assert (size, _spread(fitted, "g", "mean")) == pytest.approx((2.370859, 0.3422597), rel=1e-3)


def _at_a_limit(name):
    """Return ``(family, first, limited, y)`` for three groups of 300 rows, the first at the limit."""
    rng = np.random.default_rng(764)
    if name == "size":
        mild = [rng.negative_binomial(k, k / (k + 3.0), 300) for k in (2, 4)]
        return sg.NegativeBinomialLS(), "mean", "theta", np.r_[rng.binomial(6, 0.5, 300), *mild]
    heavy = [scale * rng.pareto(shape, 300) for scale, shape in ((3.0, 3.0), (2.0, 2.5))]
    return sg.LomaxLSS(), "scale", "shape", np.r_[rng.gamma(3.0, 1.0, 300), *heavy]


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("name, clock", [("size", []), ("size", ["clock"]), ("tail", [])])
def test_a_level_at_its_limit_blanks_only_itself_whatever_the_reference(name, clock, method):
    """A size or tail factor with one level at its limit must blank only that level's standard error and keep the other levels' errors identical under every reference.

    If this fails, choosing the limit level as reference blanks every other level's standard error and posterior interval, or a large-origin covariate distorts them.
    """
    family, first, limited, y = _at_a_limit(name)
    seconds = 5e5 + np.random.default_rng(1).uniform(-0.5, 0.5, 900)
    frame = pd.DataFrame({"g": _named(np.repeat(np.arange(3), 300)), "clock": seconds})
    rows, errors = frame.drop_duplicates("g").assign(clock=5e5), []
    for base in rows["g"]:
        terms = {each: [sg.cat("g", base=base), *clock] for each in (first, limited)}
        with pytest.warns(sg.ConvergenceWarning):
            fitted = getattr(sg.SuperLSS(family, **terms), method)(frame, y.astype(float))
        with pytest.warns(sg.NonEstimablePredictionWarning, match="1 row"):
            errors.append(link_standard_errors(fitted._model, rows))
        assert fitted.posterior_bounds(rows[1:], ("quantile", 0.9), n_draws=50)["sd"].min() > 0
    assert np.isnan(errors[0]).tolist() == [[False, True], [False, False], [False, False]]
    np.testing.assert_allclose(
        errors[1:], [errors[0]] * 2, rtol=2e-3
    )  # The clock's origin costs digits.


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("readings", [[3.3], [3.3, 3.3]], ids=["one", "two equal"])
def test_a_scale_on_its_floor_has_no_error_and_stops_no_other(readings, method):
    """A level whose scale sits on ``scale_floor`` with no scatter must blank its own scale error (and its mean error on a single observation) without affecting other levels or raising on ``posterior_bounds``.

    If this fails, users see a spurious floor-set error or a crash on quantile intervals, or other groups lose accuracy under a different reference.
    """
    rng = np.random.default_rng(764)
    y = np.exp(np.r_[1.0 + 0.5 * rng.normal(size=300), 1.4 + 0.6 * rng.normal(size=300)])
    frame = pd.DataFrame({"g": _named(np.repeat(np.arange(3), [300, 300, len(readings)]))})
    rows, y = frame.drop_duplicates(), np.r_[y, readings]

    def fitted(base, kept):
        terms = {name: [sg.cat("g", base=base)] for name in ("mean", "scale")}
        model = sg.SuperLSS(sg.GeneralizedGammaLSS(), **terms)
        return getattr(model, method)(frame[:kept], y[:kept])

    without = link_standard_errors(fitted("k0000", 600)._model, rows[:2])
    for base, level in (("k0000", "1"), ("k0002", "reference level")):
        with pytest.warns(sg.ConvergenceWarning, match=rf"no estimate for 'scale:g\[{level}\]'\."):
            model = fitted(base, len(y))
        assert len(model.result_.warnings) == 1  # A smaller scale_floor would change nothing.
        with pytest.warns(sg.NonEstimablePredictionWarning, match="1 row"):
            errors = link_standard_errors(model._model, rows)
        np.testing.assert_allclose(errors[:2], without, rtol=2e-3)
        assert np.isnan(errors[2]).tolist() == [len(readings) == 1, True, False]
        with pytest.warns(sg.NonEstimablePredictionWarning, match="1 row"):
            spread = model.posterior_bounds(rows, ("quantile", 0.9), n_draws=50)["sd"]
        assert np.isfinite(spread).tolist() == [True, True, False]


def test_beside_a_level_of_one_row_the_search_does_nothing_twice(monkeypatch):
    """Pin that a factor-only ``fit_reml()`` beside a single-row level avoids redundant work.

    Verifies that the failing free-scale start runs once, ``moving_only`` runs once per
    predictor and row mask, and leverages use lookup tables instead of dense arrays; without
    these, repeated passes and dense leverages multiply fit time on wide factors.
    """
    starts, asked = [], []
    fit, moving = loop.fit_dense_fixed_lambda, held.moving_only

    def fitted(family, layout, *rest, **how):
        starts.append(layout.held)
        return fit(family, layout, *rest, **how)

    def moved(state, moves, rows):
        asked.append((state.name, rows.tobytes()))
        return moving(state, moves, rows)

    monkeypatch.setattr(loop, "fit_dense_fixed_lambda", fitted)
    monkeypatch.setattr(held, "moving_only", moved)
    monkeypatch.setattr(derivatives, "_leverage_blocks", None)
    frame = pd.DataFrame({"g": _named(np.r_[np.repeat(np.arange(4), 50), 4])})
    y = np.r_[np.random.default_rng(13).gamma(4.0, 0.25, 200), 1.7]
    model = sg.SuperLSS(sg.GammaLS(), mean=[sg.cat("g")], scale=[sg.cat("g")])
    with pytest.warns(sg.ConvergenceWarning, match="no estimate for 'scale:g"):
        model.fit_reml(frame, y)
    assert model.result_.converged
    assert starts.count(()) == 1
    assert len(asked) == len(set(asked)) > 0


@pytest.mark.parametrize("family", [sg.GaussianLS(), sg.SHASHLSS()], ids=["normal", "shash"])
def test_each_note_is_about_its_own_rows(family):
    """A single-observation level beside a group near ``scale_floor`` must produce separate warnings, each counting only its own rows.

    If this fails, the ``scale_floor`` warning miscounts the lone row and omits the scatter warning explaining why its errors are blank.
    """
    rng = np.random.default_rng(23)
    y = np.r_[3.0, 0.02 * rng.normal(size=200), 0.5 * rng.normal(size=200)]
    frame = pd.DataFrame({"g": _named(np.repeat(np.arange(3), [1, 200, 200]))})
    model = sg.SuperLSS(family, location=[sg.cat("g")], scale=[sg.cat("g")]).fit(frame, y)
    scatter, floor = model.result_.warnings
    assert "no estimate for 'scale:g[0]'." in scatter
    assert "200 of 401 rows" in floor and "Refit with a smaller scale_floor" in floor


def test_a_floor_under_every_row_or_below_real_scatter_gets_the_floor_note_alone():
    """When ``scale_floor`` sits above real scatter in every row or one group, only the ``scale_floor`` warning must be emitted.

    If this fails, ``fit_reml()`` emits a duplicate no-scatter warning alongside advice to lower ``scale_floor``.
    """
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"g": _named(np.repeat(np.arange(2), 200))})
    for spread in ([1e-4, 1e-4], [1.0, 1e-3]):
        y = np.repeat(spread, 200) * rng.normal(size=400)
        model = sg.SuperLSS(sg.GaussianLS(), location=[sg.cat("g")], scale=[sg.cat("g")])
        model.fit_reml(frame, y)
        (note,) = model.result_.warnings
        assert "Refit with a smaller scale_floor" in note


def test_a_verdict_does_not_depend_on_the_pass_that_ended_the_search(monkeypatch):
    """Ending a REML search on a gradient pass must form one Hessian pass before blanking a held parameter's standard error.

    If this fails, a thin-group Box-Cox fit blanks a well-determined power standard error depending on which pass ended the search.
    """
    read_held = loop._SmoothingSearch._read_held

    def after_a_gradient_pass(search):
        ended, search.endgame_outcome, search.entry = search.endgame_outcome, None, None
        layout = read_held(search)
        search.endgame_outcome = ended
        return layout

    monkeypatch.setattr(loop._SmoothingSearch, "_read_held", after_a_gradient_pass)
    rng = np.random.default_rng(0)
    group, x = rng.integers(0, 200, 400), rng.uniform(size=400)
    level = 1 + np.sin(4 * x) / 2 + 0.5 * rng.normal(size=200)[group]
    frame = pd.DataFrame({"x": x, "g": group.astype(str)})
    model = sg.SuperLSS(sg.BoxCoxTLSS(False), location=[sg.s("x", k=6), sg.re("g")])
    fitted = model.fit_reml(frame, np.exp(level + 0.3 * rng.normal(size=400)))
    assert fitted.result_.warnings == ()
    assert link_standard_errors(fitted._model, frame[:1])[0, 2] == pytest.approx(0.217, rel=0.05)


@pytest.mark.pins_behaviour
def test_a_slope_saved_as_nan_reads_as_zero():
    """Pins that models saved before 0.47 with ``NaN`` entries in ``held_slopes`` still yield finite penalised scores."""
    layout = SimpleNamespace(
        held=(1,), held_slopes=(np.nan,), held_bend=None, informed=None, n_coefficients=2
    )
    layout.tilt_slopes = partial(StackedLayout.tilt_slopes, layout)
    known = {"score_data": np.ones(2), "score_penalized": np.ones(2), "penalty": np.zeros((2, 2))}
    geometry = SimpleNamespace(data_curvature=np.eye(2), formation=None, **known)
    found = _holding(SimpleNamespace(layout=layout), geometry, np.zeros(2))
    np.testing.assert_array_equal(found.score_penalized, [1.0, 1.0])


@pytest.mark.pins_behaviour
def test_a_fit_stopped_early_is_not_judged_by_its_curvature():
    """Pins that an unconverged fit stopped at ``max_inner_iter`` is returned unconverged without a post-fit refit that would report convergence."""
    flat = np.random.default_rng(4).uniform(-1, 1, 3000)
    model = sg.SuperLSS(sg.SHASHLSS(), location=[])
    model.fit(pd.DataFrame({"row": flat}), flat, max_inner_iter=3)
    assert not model.result_.converged and model.result_.n_inner_iter == 3
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 400)
    model = sg.SuperLSS(sg.StudentTLSS(), mean=["x"])
    model.fit(pd.DataFrame({"x": x}), 1 + 3 * x + rng.normal(size=400), max_inner_iter=2)
    assert not model.result_.converged and model.result_.n_inner_iter == 2


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_size_slope_is_blank_only_where_the_likelihood_has_no_peak(method):
    """A negative binomial size slope must blank errors only on underdispersed rows where the likelihood has no finite peak, not where an extreme covariate sits on a finite slope.

    If this fails, underdispersed rows keep spurious size errors or a single large covariate value blanks every row's size error.
    """
    x = np.repeat([0.0, 1.0, 11.0], [600, 100, 10])
    y = np.r_[np.tile([0.0, 1.0, 2.0, 3.0, 5.0, 7.0], 100), np.tile([2.0, 4.0], 55)]
    with pytest.warns(sg.ConvergenceWarning, match="110 of 710 rows .* Poisson limit"):
        fitted = getattr(sg.SuperLSS(sg.NegativeBinomialLS(), theta=["x"]), method)(
            pd.DataFrame({"x": x}), y
        )
    with pytest.warns(sg.NonEstimablePredictionWarning, match="2 rows"):
        errors = link_standard_errors(fitted._model, pd.DataFrame({"x": [0.0, 1.0, 11.0]}))[:, 1]
    assert errors[0] == pytest.approx(0.1207, rel=3e-3) and np.isnan(errors[1:]).all()

    rng = np.random.default_rng(0)
    x = np.r_[60.0, rng.normal(size=899)]
    size = np.minimum(np.exp(0.3 + 0.6 * x), 1e8)
    y = rng.poisson(3.0 * rng.gamma(size) / size).astype(float)
    fitted = getattr(sg.SuperLSS(sg.NegativeBinomialLS(), theta=["x"]), method)(
        pd.DataFrame({"x": x}), y
    )
    errors = link_standard_errors(fitted._model, pd.DataFrame({"x": [-1.0, 0.0, 1.0]}))[:, 1]
    assert np.all((errors > 0.05) & (errors < 0.2))


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_rows_a_family_calls_near_a_limit_are_judged_by_their_error(method, monkeypatch):
    """Rows flagged by ``limited_rows`` must be blanked only where their link standard error exceeds ``LOOSE_END``, leaving other levels' errors unchanged under any reference.

    If this fails, ``limited_rows`` blanks well-determined groups or shrinks other parameters' standard errors by dropping curvature.
    """
    rng, group = np.random.default_rng(3), np.repeat(np.arange(3), 300)
    y = np.exp(rng.normal(size=900) - 0.6 * rng.exponential(size=900))
    frame = pd.DataFrame({"g": _named(group)})
    rows = frame.drop_duplicates()

    def errors(base):
        terms = {"scale": [sg.cat("g", base=base)], "shape": []}
        model = sg.SuperLSS(sg.GeneralizedGammaLSS("location"), location=[], **terms)
        return link_standard_errors(getattr(model, method)(frame, y)._model, rows)

    def marked(self, theta, response, plan):
        return np.column_stack([np.zeros(900, dtype=bool), group == 0, np.zeros(900, dtype=bool)])

    whole = errors("k0000")
    monkeypatch.setattr(sg.GeneralizedGammaLSS, "limited_rows", marked, raising=False)
    monkeypatch.setattr(sg.GeneralizedGammaLSS, "limit_notes", lambda *_, **__: (), raising=False)
    np.testing.assert_array_equal(errors("k0000"), whole)
    monkeypatch.setattr(held, "LOOSE_END", 0.01)
    whole[0, 1] = np.nan
    for base in ("k0000", "k0001"):
        with pytest.warns(sg.NonEstimablePredictionWarning, match="1 row"):
            np.testing.assert_allclose(errors(base), whole, rtol=1e-4)


def _one_reading(case):
    """Return ``(family, third group's readings, fit method, fit keywords)`` for ``case``."""
    if case == "a hurdle's zeros":
        family = sg.Hurdle(sg.LogNormalLS(), parametrisation="base")
        return family, [2.3] + [0.0] * 6, "fit", {}
    if case == "censored rows":
        return sg.GeneralizedGammaLSS(), [2.3] + [1.5] * 20, "fit", {"censored": 20}
    if case == "two pieces":
        return sg.TwoPieceNormalLSS(), [2.3], "fit_reml", {}
    if case == "a share":
        return sg.BetaLSS(), [0.38], "fit_reml", {}
    if case == "many others":
        return sg.GeneralizedGammaLSS(), [2.3], "fit", {"rows": 5000}
    if case == "five in one row":
        return sg.GeneralizedGammaLSS(), [2.3], "fit", {"times": 5.0}
    if case == "a precise group":
        return sg.GaussianLS(), [2.3], "fit", {"spread": 0.04}
    if case == "a scale without its role":
        return sg.SHASHLSS(), [2.3], "fit", {}
    if case == "a scale that runs off":
        return sg.GammaLS(), [2.3], "fit_reml", {}
    return sg.GaussianLS(), [2.3], case, {}


@pytest.mark.parametrize(
    "case",
    ["fit", "a hurdle's zeros", "censored rows", "a share", "many others", "two pieces"]
    + ["a precise group", "a scale without its role", "a scale that runs off"]
    + [
        pytest.param(kept, marks=pytest.mark.pins_behaviour)
        for kept in ("fit_reml", "five in one row")
    ],
)
def test_a_mean_that_one_reading_sets_has_no_error(case):
    """A single observation with its own runaway scale must have its mean standard error and interval blanked too, while other groups keep their errors under either reference.

    Hurdle zeros and uninformative censored rows do not count as observations. Pins that ``fit_reml()`` keeps the mean error when the scale stays near the other groups' scale, and that frequency weight 5 counts as five observations.
    """
    family, readings, method, how = _one_reading(case)
    rng, rows = np.random.default_rng(190), how.get("rows", 300)
    draw = (
        (lambda n: rng.beta(2, 3, n)) if case == "a share" else (lambda n: rng.lognormal(1, 0.4, n))
    )
    y = np.r_[draw(rows), draw(rows), readings]
    y[:rows] = 3.0 + how.get("spread", 1.0) * (y[:rows] - 3.0)
    group = np.repeat(np.arange(3), [rows, rows, len(readings)])
    frame, times = pd.DataFrame({"g": _named(group)}), np.where(group == 2, how.get("times", 1), 1)
    censored = (
        {"censored": np.arange(len(y)) >= len(y) - how["censored"]} if "censored" in how else {}
    )
    first, second = (parameter.name for parameter in family.parameters[:2])
    for base in ("k0000", "k0002"):
        terms = {name: [sg.cat("g", base=base)] for name in (first, second)}
        model = sg.SuperLSS(family, weight_semantics="frequency", **terms)
        with pytest.warns(sg.ConvergenceWarning, match=f"no estimate for '{second}:g"):
            getattr(model, method)(frame, y, sample_weight=times.astype(float), **censored)
        with pytest.warns(sg.NonEstimablePredictionWarning):
            errors = link_standard_errors(model._model, frame.drop_duplicates())[:, :2]
            ends = model.mean_interval(frame.drop_duplicates()).to_numpy()[2, 1:]
        kept = np.nan
        if case in ("fit_reml", "five in one row"):  # Its scale is the others', or read five times.
            kept = model.predict_parameters(frame[-1:])[second].iloc[0] / times[-1] ** 0.5
        blank = np.array([[False, False], [False, False], [np.isnan(kept), True]])
        np.testing.assert_array_equal(np.isnan(errors), blank)
        assert np.isnan(ends).all() == blank[2, 0]
        assert errors[2, 0] == pytest.approx(kept, rel=0.01, nan_ok=True)


@pytest.mark.pins_behaviour
def test_two_lone_readings_leave_the_errors_of_healthy_groups_alone():
    """Pins that healthy groups keep their precision standard errors beside single-observation groups in ``BetaLSS``.

    If this fails, a trace component of the runaway precision direction blanks healthy groups' standard errors too.
    """
    rng = np.random.default_rng(13)
    g = np.repeat(list("cdab"), (1, 1, 40, 200))
    X = pd.DataFrame({"g": g, "x": rng.uniform(-1, 1, len(g))})
    share, precision = 1.0 / (1.0 + np.exp(0.3 * X["x"])), np.where(g == "a", 8.0, 14.0)
    y = rng.beta(share * precision, (1.0 - share) * precision)
    healthy, rows = np.isin(g, ["a", "b"]), pd.DataFrame({"g": ["a", "b"], "x": 0.0})

    def errors(own):
        model = sg.SuperLSS(sg.BetaLSS(), mean=["x"], precision=[sg.cat("g", base="b")])
        return np.asarray(model.fit_reml(X[own], y[own]).predict_link(rows, se_fit=True)[1])[:, 1]

    np.testing.assert_allclose(errors(np.full(len(g), True)), errors(healthy), rtol=0.01)


def test_a_lone_reading_whose_scale_runs_off_leaves_the_shared_locations_error_alone():
    """A single-observation group whose own scale runs off must leave a shared Box-Cox location standard error matching the fit without that group.

    If this fails, dropping or mis-conditioning the runaway scale shrinks the shared location standard error by an order of magnitude.
    """
    g, family = np.repeat(list("cab"), (1, 60, 60)), sg.BoxCoxTLSS(heavy_tails=False)
    X, terms = pd.DataFrame({"g": g}), {k: [sg.cat("g", base="b")] for k in ("scale", "power")}

    def error(own, y):
        model = sg.SuperLSS(family, location=[], **terms).fit_reml(X[own], y[own])
        return np.asarray(model.predict_link(X[-1:], se_fit=True)[1])[0, 0]

    for seed in (0, 3):
        chance = np.random.default_rng(seed).uniform(size=len(g))
        y = family.quantile(chance, np.tile([1.6, 0.3, 0.4], (len(g), 1)))
        beside = error(np.full(len(g), True), y)
        np.testing.assert_allclose(beside, error(g != "c", y), rtol=0.05)


@pytest.mark.pins_behaviour
def test_a_lone_reading_with_its_scale_on_the_floor_leaves_the_other_groups_bounds():
    """Pins that a single-observation group whose ``SHASHLSS`` scale sits on ``scale_floor`` has a blank scale standard error while healthy groups keep finite quantile bounds.

    If this fails, the flat logarithm on ``scale_floor`` hides the missing estimate, leaving that group with a spurious standard error or leaving healthy groups without finite ``posterior_bounds()``.
    """
    rng = np.random.default_rng(5)
    g = np.repeat(list("cab"), (1, 60, 100))
    X = pd.DataFrame({"g": g, "x": rng.uniform(-1, 1, len(g))})
    y = 0.6 * X["x"] + 1.0 * (g == "a") + np.where(g == "a", 0.4, 0.9) * rng.normal(size=len(g))
    level = [sg.cat("g")]
    model = sg.SuperLSS(sg.SHASHLSS(), location=[*level, "x"], scale=level, tail=level)
    rows = pd.DataFrame({"g": list("cab"), "x": 0.0})
    model.fit_reml(X, y)
    assert np.isnan(np.asarray(model.predict_link(rows, se_fit=True)[1])[0, 1])
    bounds = model.posterior_bounds(rows, ("quantile", 0.9), seed=3, n_draws=200)
    assert np.isfinite(np.asarray(bounds, dtype=float)[1:]).all()


def test_a_lone_reading_beside_a_curve_leaves_the_others_errors_and_edf_alone():
    """A single-observation group beside a spline must leave other groups' fixed and corrected standard errors and total EDF invariant to the reference level.

    If this fails, standard errors and total EDF shift with factor coding or corrected covariance moves the unestimated level.
    """
    rng = np.random.default_rng(189)
    y = np.r_[2.3, rng.lognormal(1, 0.35, 175), rng.lognormal(0.9, 0.5, 175)]
    frame = pd.DataFrame({"g": _named(np.repeat(np.arange(3), [1, 175, 175]))})
    frame["x"] = np.random.default_rng(42).uniform(-1, 1, 351)
    rows, found = frame[:1].assign(x=0.0), []
    rows = pd.concat([rows, rows.assign(g="k0001"), rows.assign(g="k0002")])
    for base in ("k0000", "k0001"):
        terms = [sg.cat("g", base=base), sg.s("x", k=5)]
        with pytest.warns(sg.ConvergenceWarning, match="no estimate for 'scale:g"):
            model = sg.SuperLSS(sg.GeneralizedGammaLSS(), mean=terms, scale=terms).fit_reml(
                frame, y
            )
        spread = []
        for kind in ("fixed", "corrected"):
            with pytest.warns(sg.NonEstimablePredictionWarning):
                spread.append(link_standard_errors(model._model, rows[1:], covariance=kind)[:, 1])
                assert np.isnan(link_standard_errors(model._model, rows, covariance=kind)[0, 1])
        found.append(np.r_[np.ravel(spread), model.result_.total_effective_df])
    np.testing.assert_allclose(found[1], found[0], rtol=1e-4)


def test_an_interaction_cell_without_an_estimate_is_named_under_every_reference():
    """An interaction cell at the Lomax exponential limit must be warned and blanked under every choice of reference levels.

    If this fails, setting one parent level as reference hides the limit warning or blames an unrelated coefficient.
    """
    rng = np.random.default_rng(182)
    heavy = [scale * rng.pareto(shape, 175) for scale, shape in ((4, 3), (3, 2), (1, 2))]
    y = np.r_[rng.gamma(3.0, 1.0, 300), np.concatenate(heavy)]
    cell = np.repeat(np.arange(4), [300, 175, 175, 175])
    frame = pd.DataFrame({"g": _named(cell // 2), "h": _named(cell % 2)})
    for ends in ((0, 0), (0, 1), (1, 0), (1, 1)):
        g, h = (sg.cat(name, base=f"k000{end}") for name, end in zip("gh", ends, strict=True))
        terms = [g, h, sg.interaction(g, h)]
        with pytest.warns(sg.ConvergenceWarning) as said:
            fitted = sg.SuperLSS(sg.LomaxLSS(), scale=terms, shape=terms).fit(frame, y)
        (message,) = fitted.result_.warnings
        assert [str(each.message) for each in said] == [message]
        assert "no finite estimate for" in message and "shape:g:h" in message
        with pytest.warns(sg.NonEstimablePredictionWarning, match="1 row"):
            errors = link_standard_errors(fitted._model, frame.drop_duplicates())[:, 1]
        assert np.isnan(errors).tolist() == [True, False, False, False]


@pytest.mark.parametrize("case", ["alone", "one fold", "the base level"])
def test_a_tweedie_whose_power_runs_to_its_limit_is_read_as_the_gamma_it_is(case):
    """Pin a zero-truncated TweedieLSS dispersion standard error at the power limit to GammaLS.

    If rounding could turn the refit's curvature negative at the limit, ``fit_reml()`` would raise
    ``CurvaturePolicyError`` or understate the dispersion standard error.
    """
    rng, n = np.random.default_rng({"alone": 0, "one fold": 5}.get(case, 1)), 400
    if case == "one fold":  # Its rows are those on which the fit ended in an error.
        x = rng.random(600)
        rng.choice(list("ab"), 600)
        kept = np.sort(np.random.RandomState(2).permutation(600)[200:])
        x = x + rng.normal(0.0, 0.2, 600)
        y = np.ceil(rng.gamma(4.0, np.exp(1.0 + x) / 4.0))[kept]
    else:
        y = np.ceil(rng.gamma(4.0, np.exp(1.0 + rng.random(n)) / 4.0))
    frame, terms = pd.DataFrame({"group": ["A"] * n}), {"mean": []}
    gamma = sg.SuperLSS(sg.GammaLS(), mean=[]).fit_reml(frame, y)
    if case == "the base level":
        frame = pd.DataFrame({"group": ["A"] * n + ["B"] * n})
        y = np.r_[y, rng.gamma(np.maximum(rng.poisson(5.0, n), 1))]
        terms = {name: [sg.cat("group", base="A")] for name in ("mean", "dispersion", "power")}
    model = sg.SuperLSS(sg.TweedieLSS(), **terms).fit_reml(frame, y, truncation=(0.0, None))
    assert model.result_.converged and model.predict_parameters(frame[:1])["power"][0] > 1.94
    found = model.predict_link(frame[:1], se_fit=True)[1]["dispersion"][0]
    cv = gamma.predict_link(frame[:1], se_fit=True)[1]["scale"][0]
    assert found == pytest.approx(2.0 * cv, rel=0.02)


def test_two_tweedie_powers_at_their_limit_leave_each_group_its_own_errors():
    """Pin each group's dispersion standard error at the power limit to its single-group fit.

    If rounding could turn the refit's curvature negative at the limit, ``fit_reml()`` would raise
    ``CurvaturePolicyError`` or fall back to nearest-semidefinite curvature, understating both.
    """
    rng, n = np.random.default_rng(808), 300
    amounts = np.ceil(rng.gamma(4.0, np.exp(1.0 + rng.random(n)) / 4.0))
    y = np.r_[amounts, rng.gamma(2.0 * np.maximum(rng.poisson(2.5, n), 1))]
    frame, censored = pd.DataFrame({"group": np.repeat(["A", "B"], n)}), y >= 12.0

    def errors(rows, terms):
        of, own = {name: terms for name in ("mean", "dispersion", "power")}, frame[rows]
        model = sg.SuperLSS(sg.TweedieLSS(), **of).fit_reml(
            own, np.minimum(y[rows], 12.0), censored=censored[rows]
        )
        return model.predict_link(own.drop_duplicates(), se_fit=True)[1]["dispersion"].to_numpy()

    alone = np.r_[errors(slice(0, n), []), errors(slice(n, None), [])]
    together = errors(slice(None), [sg.cat("group", base="A")])
    np.testing.assert_allclose(together, alone, rtol=0.01)
