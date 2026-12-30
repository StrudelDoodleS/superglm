"""Tests for ``GammaMixtureLSS``: row law against mpmath and SciPy, fit outputs, warnings and limits."""

from dataclasses import replace
from itertools import combinations_with_replacement

import joblib
import mpmath as mp
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, special, stats

import superglm as sg
from superglm.diagnostics.convergence import lss_semidefinite_curvature_message
from superglm.distributional.checks.scores import crps_closed_form
from superglm.distributional.families import gamma_mixture
from superglm.distributional.family import COMPLETE_OBSERVATION, ExpectedInformationFamily
from superglm.distributional.fit_state import _curvature_disclosures
from superglm.distributional.weights import UnsupportedLikelihoodContractError
from superglm.links import CloglogLink, LogitLink, ProbitLink
from tests.test_declared_scalar_adapter import weights

SHARED, SEPARATE = sg.GammaMixtureLSS(), sg.GammaMixtureLSS(shared_scale=False)
# Hospital lengths of stay: ordinary groups, well-separated groups, a rare group, equal means, wide groups.
THETA = np.array(
    [
        [3.0, 0.3, 4.0, 0.5, 0.8],
        [900.0, 0.5, 30.0, 0.1, 0.3],
        [2.0, 1e-4, 12.0, 0.4, 0.2],
        [5.0, 0.6, 1.0, 0.3, 1.2],
        [0.02, 0.8, 1.2, 2.5, 1.7],
    ]
)


def _own(family):
    """Return ``THETA`` sliced to ``family``'s parameter count, using the smaller CV when shared."""
    return THETA[:, : len(family.parameters)]


def _groups(theta):
    """Return ``((low_weight, low_gamma), (high_weight, high_gamma))`` as SciPy gammas for one row."""
    mean, share, ratio, *cv = theta
    low = mean / (1.0 - share + share * ratio)
    ends = ((1.0 - share, low, cv[0]), (share, low * ratio, cv[-1]))
    return [(w, stats.gamma(s**-2, scale=m * s**2)) for w, m, s in ends]


def _book(seed=1, n=3000, *, share=(0.3, 0.6), ratio=5.0, cv=(0.4, 0.4), slope=0.5):
    """Simulate positive amounts by age and region with true parameters; ``share`` sets each region's larger-group share."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, n), "region": rng.choice(["a", "b"], n)})
    mean = np.exp(2.0 + slope * X["age"].to_numpy())
    chance = np.where(X["region"] == "b", share[1], share[0])
    high = rng.random(n) < chance
    amount = mean / (1.0 + chance * (ratio - 1.0)) * np.where(high, ratio, 1.0)
    s = np.where(high, cv[1], cv[0])
    truth = np.column_stack([mean, chance, *np.tile([[ratio], *([c] for c in cv)], n)])
    return X, rng.gamma(s**-2.0, amount * s**2), truth


def _fit(X, y, family=SHARED, **options):
    terms = {"mean": ["age"], "high_share": [sg.cat("region")]}
    return sg.SuperLSS(family, **terms, **options).fit(X, y)


def _wards(seed=1, n=2000, *, few=None):
    """Simulate lengths of stay across two wards where ward ``a`` has only one group (``few`` overrides its row count)."""
    X, y, _ = _book(seed, n)
    a = (np.arange(n) < few) if few else (X["region"] == "a").to_numpy()
    X["region"] = np.where(a, "a", "b")
    y[a] = np.random.default_rng(5).gamma(6.25, 0.4, a.sum())
    return X, y, a


def _ward_fit(X, y, family=SHARED, weight=1.0):
    own, each = [sg.cat("region")], np.full(len(y), weight)
    model = sg.SuperLSS(family, mean=own, high_share=own, weight_semantics="case")
    return model.fit(X, y, sample_weight=each)


def _upto(count):
    """Return ``1..count`` for factorial denominators of repeated-index Taylor terms."""
    return range(1, count + 1)


@pytest.mark.parametrize("family", [SHARED, SEPARATE], ids=["shared", "separate"])
def test_the_law_and_its_derivatives_are_the_mixtures_to_order_four(family):
    """Checks row log-density and derivatives to order 4 against 60-digit mpmath; failure would corrupt fits, REML smoothing and standard errors."""
    theta, y = _own(family), np.array([7.0, 45.0, 30.0, 5.5, 1e-4])
    rng, k = np.random.default_rng(0), theta.shape[1]
    plan = family.bind_likelihood(y, weights(np.full(len(y), 2)), COMPLETE_OBSERVATION)
    out = family.evaluate_natural(y, theta, plan)
    third, fourth = family._higher(y, theta, plan, 4)
    np.testing.assert_allclose(out.parameter_independent_carrier, -2.0 * np.log(y))
    for i, row in enumerate(theta):

        def law(mean, share, ratio, *cv):
            low, amount = mean / (1 - share + share * ratio), mp.mpf(float(y[i]))
            total = mp.mpf(0)
            for w, m, s in ((1 - share, low, cv[0]), (share, low * ratio, cv[-1])):
                k = s**-2
                total += w * mp.exp(k * mp.log(k * amount / m) - k * amount / m - mp.loggamma(k))
            return 2 * mp.log(total)

        packed = (out.optimizing_log_likelihood, out.score, out.hessian_packed, third, fourth)
        for way in rng.normal(size=(3, k)) * row:
            with mp.workdps(60):
                start, step = ([mp.mpf(float(v)) for v in part] for part in (row, way))
                series = mp.taylor(lambda t: law(*(a + t * b for a, b in zip(start, step))), 0, 4)
            for order, (jet, term) in enumerate(zip(packed, series, strict=True)):
                powers = [
                    np.prod([way[j] / used for j in set(at) for used in _upto(at.count(j))])
                    for at in combinations_with_replacement(range(k), order)
                ]
                parts = np.ravel(jet[i]) * powers
                assert parts.sum() == pytest.approx(
                    float(term), abs=2.0**-40 * max(1.0, np.abs(parts).max())
                )


@pytest.mark.parametrize("family", [SHARED, SEPARATE], ids=["shared", "separate"])
def test_predictions_are_the_two_groups_averaged(family):
    """Checks fitted means, variances, quantiles, survival, expected shortfall and group summaries; failure would return wrong distributional predictions."""
    theta = _own(family)
    y = 1.3 * theta[:, 0]
    read = family.groups(theta, y)
    for i, row in enumerate(theta):
        (below, low), (share, high) = _groups(row)
        ours = np.array([below * low.pdf(y[i]), share * high.pdf(y[i])])
        assert read["high_chance"][i] == pytest.approx(ours[1] / ours.sum(), rel=1e-9)
        first = below * low.mean() + share * high.mean()
        second = below * low.moment(2) + share * high.moment(2)
        assert family.default_prediction(theta)[i] == pytest.approx(first, rel=1e-12)
        assert family.variance(theta)[i] == pytest.approx(second - first**2, rel=1e-10)
        assert read["high_mean"][i] == pytest.approx(high.mean(), rel=1e-12)
        assert read["high_share_of_total"][i] == pytest.approx(share * high.mean() / first)
        for p in (1e-12, 0.01, 0.5, 0.7, 0.999):  # Levels near 0 and 1 check tail accuracy.
            at = family.quantile(p, row[None])
            assert below * low.cdf(at[0]) + share * high.cdf(at[0]) == pytest.approx(
                p, rel=1e-10, abs=0
            )
            above = below * low.sf(at[0]) + share * high.sf(at[0])
            assert family.survival(at, row[None])[0] == pytest.approx(above, rel=1e-10, abs=0)
        top = family.quantile(1.0 - 2.0**-40, row[None])[0]
        assert below * low.sf(top) + share * high.sf(top) == pytest.approx(
            2.0**-40, rel=1e-9, abs=0
        )
        tail = family.expected_shortfall(0.9, row[None])[0]
        levels = 1.0 - 0.1 * (np.arange(20_000) + 0.5) / 20_000
        assert tail == pytest.approx(
            family.quantile(levels, np.tile(row, (20_000, 1))).mean(), rel=1e-3
        )


@pytest.mark.parametrize("family", [SHARED, SEPARATE], ids=["shared", "separate"])
def test_simulated_responses_and_the_crps_are_the_laws(family):
    """Checks simulated draws (including a degenerate share) and closed-form CRPS against numerical integration.

    Failure would bias posterior predictive simulations or model-comparison CRPS scores.
    Mutation check: omitting the between-group term from CRPS fails this test.
    """
    theta, u = _own(family), (np.arange(40_000) + 0.5) / 40_000
    y = family.quantile(0.8, theta)
    score = crps_closed_form(family, y, theta)
    with np.errstate(all="raise", under="ignore"):
        assert family.draw(
            np.array([0.5]), np.array([[3.0, 0.0, 4.0, 0.5, 0.8]])[:, : theta.shape[1]]
        )
    for i, row in enumerate(theta):
        drawn = family.draw(u, np.tile(row, (len(u), 1)))
        at = family.quantile(np.array([0.1, 0.4, 0.75, 0.99]), np.tile(row, (4, 1)))
        shares = np.searchsorted(np.sort(drawn), at) / len(u)
        np.testing.assert_allclose(shares, [0.1, 0.4, 0.75, 0.99], atol=2e-4)

        def missed(log_v, row=row, amount=y[i]):
            v = np.exp(log_v)
            chance = sum(w * (law.cdf(v) if v < amount else law.sf(v)) for w, law in _groups(row))
            return chance**2 * v

        cuts = np.log(y[i]) + np.array([-30.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 7.0])
        pieces = [integrate.quad(missed, *ends)[0] for ends in zip(cuts[:-1], cuts[1:])]
        assert score[i] == pytest.approx(sum(pieces), rel=1e-6)


def test_a_median_between_two_groups_far_apart_is_found():
    """Checks median inversion across a flat CDF plateau between well-separated narrow groups.

    Failure would stall or return a biased median whenever ``high_share`` equals 0.5 between
    nearly disjoint groups.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, 1000)})
    X.loc[0, "age"] = 0.0
    y = rng.gamma(400.0, np.where(rng.random(1000) < 0.5, 10.0, 1.0) / 400.0)
    share = SHARED.high_share("age", intercept=False)
    model = sg.SuperLSS(SHARED, high_share=share).fit(X, y)
    theta = np.vstack([model.predict_parameters(X[:1]), [5.5, 0.5, 10.0, 0.05]])
    for row, at in zip(theta, SHARED.quantile(0.5, theta), strict=True):
        assert row[1] == 0.5
        (_, low), (_, high) = _groups(row)
        met = optimize.brentq(lambda y: low.logsf(y) - high.logcdf(y), low.mean(), high.mean())
        assert at == pytest.approx(met, rel=1e-6)


def test_a_fit_finds_the_groups_and_predicts_the_overall_mean():
    """Checks parameter recovery, overall-mean prediction and frequency-weight equivalence; failure would misestimate group shares, ratios or means."""
    X, y, truth = _book()
    model = _fit(X, y)
    theta = model.predict_parameters(X)
    np.testing.assert_array_equal(model.predict(X), theta["mean"])
    assert np.mean(np.abs(model.predict(X) / truth[:, 0] - 1.0)) < 0.05
    shares = theta["high_share"].groupby(X["region"]).first()
    np.testing.assert_allclose(shares, [0.3, 0.6], atol=0.05)
    np.testing.assert_allclose(theta[["mean_ratio", "scale"]].iloc[0], [5.0, 0.4], rtol=0.06)
    one = sg.SuperLSS(sg.GammaLS(), mean=["age"], scale=[sg.cat("region")]).fit(X, y)
    assert model.result_.log_likelihood > one.result_.log_likelihood + 100.0
    assert not model.result_.warnings
    counts = np.random.default_rng(3).integers(1, 4, len(y))
    repeated = np.repeat(np.arange(len(y)), counts)
    weighted = sg.SuperLSS(
        SHARED, mean=["age"], high_share=[sg.cat("region")], weight_semantics="frequency"
    ).fit(X, y, sample_weight=counts)
    rows = _fit(X.iloc[repeated].reset_index(drop=True), y[repeated])
    np.testing.assert_allclose(weighted.predict(X), rows.predict(X), rtol=1e-8)


@pytest.mark.parametrize("family", [SHARED, SEPARATE], ids=["shared", "separate"])
def test_one_gamma_reports_one_group_and_keeps_its_mean(family):
    """Checks that one-gamma data warn via BIC while keeping valid mean predictions (standalone and inside a ``Hurdle``).

    Uses a sample whose log-likelihood gain clears AIC but not BIC; failure would leave a spurious group split unflagged.
    """
    rng = np.random.default_rng(11)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, 2000)})
    y = rng.gamma(4.0, np.exp(2.0 + 0.5 * X["age"]) / 4.0)
    model = sg.SuperLSS(family, mean=["age"]).fit(X, y)
    plain = sg.SuperLSS(sg.GammaLS(), mean=["age"]).fit(X, y)
    np.testing.assert_allclose(model.predict(X), plain.predict(X), rtol=1e-2)
    (note,) = model.result_.warnings
    assert "one gamma" in note and "GammaLS()" in note and "log-likelihood difference +" in note
    zeros = np.where(np.arange(len(y)) % 4 == 0, 0.0, y)
    (note,) = sg.SuperLSS(sg.Hurdle(family), mean=["age"]).fit(X, zeros).result_.warnings
    assert "in 1500 rows above zero" in note and "Hurdle(GammaLS())" in note


def test_a_group_on_a_minimum_charge_is_named_and_counted():
    """Checks that a floor-bound narrow group reports its CV, nearby count and repeated value across weight semantics.

    Failure would hide a floor-bound group or miscount repeats under frequency versus case weights.
    """
    X, y, _ = _book()
    y = np.maximum(y, 3.0)
    least = np.flatnonzero(y == 3.0)

    def note(y, semantics="case", weight=1):
        model = sg.SuperLSS(SEPARATE, mean=[], weight_semantics=semantics)
        (only,) = model.fit(X, y, sample_weight=np.full(len(y), weight)).result_.warnings
        return only

    assert "low_scale is 0.05, within 1% of scale_floor=0.05, in 3000 of 3000 rows" in note(y)
    assert "Lower scale_floor and refit" in note(y)
    assert f"{len(least)} of them are exactly 3" in note(y)
    y[least] *= np.linspace(0.97, 1.03, len(least))
    assert "none repeated" in note(y, "case", 2) and "exactly" not in note(y)
    assert "2 of them are exactly" in note(y, "frequency", 2)


def test_two_cvs_with_close_means_are_told_apart_by_their_cvs():
    """Checks that equal-mean separate-CV groups warn about differing CVs rather than one gamma, and keep ``raising='neither'``.

    Failure would mislabel separate-CV mixtures as one group or give misleading spread guidance.
    """
    X, y, _ = _book(ratio=1.0, cv=(0.3, 1.2))
    model = sg.SuperLSS(SEPARATE, mean=["age"]).fit(X, y)
    assert model.predict_parameters(X)["mean_ratio"].iloc[0] < 1.1
    (note,) = model.result_.warnings
    assert "in 3000 of 3000 rows" in note and "differ in CV" in note and "one gamma" not in note
    # Raising mean_ratio shifts weight off the wider low group, lowering variance; ratio has no single spread direction.
    wide_low = np.array([[3.0, 0.4, 1.2, 1.3, 0.2], [3.0, 0.4, 1.5, 1.3, 0.2]])
    assert np.diff(SEPARATE.variance(wide_low)) < 0.0
    assert SEPARATE.parameters[2].raising == "neither"


def test_a_ward_whose_groups_have_one_mean_is_counted():
    """Checks that rows with close group means are counted and disclosed; failure would leave unreadable group ratios unflagged."""
    X, y, ward = _wards()
    own = [sg.cat("region")]
    model = sg.SuperLSS(SHARED, mean=own, mean_ratio=own).fit(X, y)
    ratio = model.predict_parameters(X)["mean_ratio"].to_numpy()
    assert ratio[ward][0] < 1.2 < 4.0 < ratio[~ward][0]
    (note,) = model.result_.warnings
    assert f"in {ward.sum()} of {len(y)} rows" in note and "cannot be read there" in note


@pytest.mark.parametrize("few", [None, 5])
@pytest.mark.parametrize("scale", [1.0, 1.0 / 1600.0])
def test_a_level_without_the_second_group_is_named(few, scale):
    """Checks wall warnings for one-group levels across row counts, rescaled case weights and ``Hurdle`` fits; failure would hide boundary ``high_share`` estimates."""
    X, y, ward = _wards(few=few)
    (note,) = _ward_fit(X, y, weight=scale).result_.warnings
    assert "high_share went to" in note and f"in {ward.sum()} of {len(y)} rows" in note
    y[~ward & (np.arange(len(y)) % 5 == 0)] = 0.0
    (note,) = _ward_fit(X, y, sg.Hurdle(SHARED), scale).result_.warnings
    assert f"in {ward.sum()} of {np.sum(y > 0.0)} rows above zero" in note


@pytest.mark.parametrize(
    ("link", "far", "weight"),
    [("logit", 0, 1.0 / 1600.0), ("logit", 5, 1.0), ("probit", 0, 1.0), ("cloglog", 0, 1.0)],
)
def test_the_far_end_of_a_slope_is_not_called_one_group(link, far, weight):
    """Checks that extreme shares rounding to 0 or 1 along a well-estimated slope emit no boundary warning across links and weight scales.

    ``far`` sets rows whose age pushes a logit prediction onto the last float below 1, matching
    what probit and cloglog reach naturally on the rest of the sample.
    """
    rng = np.random.default_rng(34)
    X = pd.DataFrame({"age": rng.normal(size=1600)})
    X.loc[: far - 1, "age"] = 10.5
    law, level, slope = {
        "logit": (LogitLink(), -2.0, 4.0),
        "probit": (ProbitLink(), -0.65, 3.4),
        "cloglog": (CloglogLink(), -0.65, 2.2),
    }[link]
    share = law.inverse(level + slope * X["age"].to_numpy())
    amount = np.where(rng.random(1600) < share, 4.0, 1.0) / (1.0 + 3.0 * share)
    own = SHARED.high_share("age", link=link if link != "logit" else None)
    model = sg.SuperLSS(SHARED, high_share=own, weight_semantics="case")
    model.fit(X, rng.gamma(16.0, amount / 16.0), sample_weight=np.full(1600, weight))
    fitted = model.predict_parameters(X)["high_share"]
    assert (
        (fitted.max() >= np.nextafter(1.0, 0.0)) if far or link != "logit" else fitted.min() < 1e-6
    )
    assert model.coef_["high_share:age"] == pytest.approx(slope, rel=0.1)
    assert not model.result_.warnings


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog", "cauchit"])
def test_a_ward_of_one_group_fits_and_simulates_under_every_link(link):
    """Checks fitting, wall warnings and posterior draws across all four probability links; failure would break non-logit ``high_share`` links."""
    X, y, _ = _wards()
    own = sg.cat("region")
    model = sg.SuperLSS(SHARED, mean=[own], high_share=SHARED.high_share(own, link=link)).fit(X, y)
    assert any("high_share" in note for note in model.result_.warnings)
    np.testing.assert_allclose(
        model.predict(X), pd.Series(y).groupby(X["region"]).transform("mean"), rtol=0.05
    )
    assert np.all(np.isfinite(model.posterior_predictive(X.iloc[:20], 20)))


@pytest.mark.parametrize(("link", "age"), [("probit", 2.0), ("cloglog", 1.0)])
def test_every_row_of_a_ward_of_one_group_is_counted_beside_a_slope(link, age):
    """Checks that a one-group ward beside an age slope counts every row (including shares rounded to 1), standalone and inside a ``Hurdle``.

    Mutation check: using a tail rate of 1 for rounded rows counts only 93 of 320 rows under cloglog.
    """
    rng = np.random.default_rng(612)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, 1600), "ward": np.arange(1600) % 5 == 0})
    ward = X["ward"].to_numpy()
    share = np.where(ward, 1.0, special.ndtr(-0.4 + age * X["age"].to_numpy()))
    amount = np.where(rng.random(1600) < share, 4.0, 1.0) / (1.0 + 3.0 * share)
    y, X = rng.gamma(16.0, amount / 16.0), X.replace({True: "a", False: "b"})
    for family, kept in ((SEPARATE, np.ones(1600)), (sg.Hurdle(SEPARATE), rng.random(1600) < 0.8)):
        own = family.high_share("age", sg.cat("ward"), link=link)
        (note,) = sg.SuperLSS(family, high_share=own).fit(X, y * kept).result_.warnings
        assert f"high_share went to 1 in {np.sum(kept[ward] > 0)} of" in note


def test_the_familys_warnings_never_hide_the_curvatures_or_fail_a_fit(monkeypatch):
    """Checks that family limit notes coexist with curvature disclosures and never abort a converged fit if a note raises."""
    X, y, _ = _wards()
    fitted = _ward_fit(X, y)._require_fitted()
    result, state = fitted.fit_state.solver_result, fitted.fit_state
    projected = replace(result.terminal_curvature, actual_source="nearest_semidefinite")
    plan = SHARED.bind_likelihood(y, weights(np.ones(len(y))), COMPLETE_OBSERVATION)
    read = replace(result, terminal_curvature=projected)
    messages = _curvature_disclosures(SHARED, read, y, plan, state.layout)
    assert any("high_share went to" in m for m in messages)
    assert lss_semidefinite_curvature_message("GammaMixtureLSS") in messages

    def fails(*_, **__):
        raise ZeroDivisionError

    monkeypatch.setattr(sg.GammaMixtureLSS, "limit_notes", fails)
    assert _fit(X, y).result_.converged


@pytest.mark.parametrize(
    ("base", "hurdle", "book"),
    [
        (SHARED, False, {"seed": 13, "cv": (0.5, 0.5), "slope": 3.0}),
        (SEPARATE, True, {"seed": 4, "cv": (0.5, 0.3), "slope": 1.5}),
        (SEPARATE, False, {"seed": 42, "share": (0.05, 0.6), "cv": (0.25, 0.35)}),
        (SHARED, True, {"seed": 42, "share": (0.05, 0.6), "cv": (0.25, 0.25)}),
    ],
    ids=["mean", "mean-hurdle", "share", "share-hurdle"],
)
def test_the_start_reads_each_rows_mean_and_each_regions_share(base, hurdle, book):
    """Checks that multi-start initialisation reaches at least the generating likelihood when means or shares vary sharply, including inside a ``Hurdle``.

    Mutation check: omitting the mean-only start, the varying-share start or ``Hurdle`` start
    delegation ends more than 50 log-likelihood units lower.
    """
    X, y, truth = _book(n=1500, ratio=3.0, **book)
    kept = np.arange(len(y)) % 3 > 0 if hurdle else np.ones(len(y), dtype=bool)
    plan = base.bind_likelihood(y[kept], weights(np.ones(kept.sum())), COMPLETE_OBSERVATION)
    theta = truth[kept, : len(base.parameters)]
    law = base.evaluate_natural(y[kept], theta, plan, derivative_order=0)
    chances = np.sum(np.log(np.where(kept, 2.0, 1.0) / 3.0)) if hurdle else 0.0
    result = _fit(X, np.where(kept, y, 0.0), sg.Hurdle(base) if hurdle else base).result_
    assert result.converged
    assert result.log_likelihood > law.reported_log_likelihood.sum() + chances


@pytest.mark.parametrize("discrete", [False, True])
def test_a_curve_in_the_share_is_found_beside_another_term(discrete):
    """Checks that a smooth and random effect together in ``high_share`` recover true shares on unbinned and binned routes.

    Mutation check: using only constant-share starts settles at a lower log-likelihood.
    """
    rng = np.random.default_rng([8, 0])
    X = pd.DataFrame({"age": rng.uniform(-1, 1, 3000)})
    clinic = rng.integers(0, 15, 3000)
    X["clinic"] = [f"c{i:02d}" for i in clinic]
    effect = rng.normal(0, 0.4, 15)[clinic]
    share = special.expit(4.0 * np.sin(2.2 * X["age"].to_numpy()) + effect - 1.0)
    amount = np.where(rng.random(3000) < share, 4.0, 1.0) / (1.0 + 3.0 * share)
    terms = [sg.s("age", k=8), sg.re("clinic")]
    model = sg.SuperLSS(SHARED, high_share=terms, discrete=discrete)
    model.fit_reml(X, rng.gamma(6.25, amount / 6.25))
    fitted = model.predict_parameters(X)["high_share"]
    assert np.sqrt(np.mean((fitted - share) ** 2)) < 0.05


@pytest.mark.parametrize("family", [SHARED, SEPARATE], ids=["shared", "separate"])
def test_a_curve_per_clinic_in_the_share_is_found(family):
    """Checks that an age curve interacting with clinic in ``high_share`` recovers opposite shapes across clinics.

    Mutation check: starting the curve, factor and interaction separately flips one clinic's shares.
    """
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"age": rng.uniform(-1.5, 1.5, 1500), "clinic": rng.choice(list("abc"), 1500)})
    age, clinic = X["age"].to_numpy(), X["clinic"].to_numpy()
    turn = np.select([clinic == "a", clinic == "b"], [3.0, -3.0], 1.0)
    share = special.expit(turn * np.cos(2.0 * age))
    amount = np.where(rng.random(1500) < share, 4.0, 1.0) / (1.0 + 3.0 * share)
    curve, own = sg.s("age", k=6), sg.cat("clinic")
    model = sg.SuperLSS(family, high_share=[curve, own, sg.interaction(curve, own)])
    model.fit(X, rng.gamma(9.0, amount / 9.0), lambdas=0.25)
    fitted = model.predict_parameters(X)["high_share"]
    assert np.sqrt(np.mean((fitted - share) ** 2)) < 0.1


@pytest.mark.parametrize(("ends", "level", "slope"), [((-2, 2), 0.0, 2.0), ((-2, 6), -1.0, 7.0)])
def test_a_slope_in_the_share_is_found_in_any_unit(ends, level, slope):
    """Checks that gentle and steep slopes in ``high_share`` fit identically after shifting and rescaling the covariate.

    Mutation check: an unscaled coefficient ridge fails on ``2020 + 3 x``, and pooling the ends misses steep slopes.
    """
    rng = np.random.default_rng(60000)
    x = rng.uniform(*ends, 1600)
    share = special.expit(level + slope * x)
    amount = np.where(rng.random(1600) < share, 4.0, 1.0) / (1.0 + 3.0 * share)
    y = rng.gamma(16.0, amount / 16.0)
    fits = [
        sg.SuperLSS(SHARED, high_share=["x"]).fit(pd.DataFrame({"x": own}), y)
        for own in (x, 2020.0 + 3.0 * x)
    ]
    assert fits[0].coef_["high_share:x"] == pytest.approx(slope, rel=0.2)
    one, other = (fit.result_.log_likelihood for fit in fits)
    assert one == pytest.approx(other, rel=1e-7)


def test_amounts_apart_in_the_last_digit_start_like_equal_ones():
    """Checks that covariates differing only in float64 rounding (``0.1 + 0.2`` vs ``0.3``) finish and match the rounded column.

    Mutation check: a cell whose rows become identical after centring would split indefinitely.
    """
    rng = np.random.default_rng(907)
    spend = np.tile([0.3, 0.1 + 0.2, 10.0], 100)
    share = np.where(spend < 1.0, 0.12, 0.65)
    amount = np.where(rng.random(300) < share, 4.0, 1.0) / (1.0 + 3.0 * share)
    y = rng.gamma(16.0, amount / 16.0)
    fits = [
        sg.SuperLSS(SHARED, high_share=["x"]).fit(pd.DataFrame({"x": x}), y).result_
        for x in (spend, spend.round(1))
    ]
    assert fits[0].log_likelihood == pytest.approx(fits[1].log_likelihood, rel=1e-9)


def test_a_start_without_derivatives_leaves_the_other_start(monkeypatch):
    """Checks that a start with finite likelihood but underflowing derivatives falls back to the constant start on both unbinned and binned routes.

    Mutation check: letting the first start's derivative error propagate aborts the binned fit.
    """
    X, y, _ = _book(n=400)
    ends = np.array([-27.0, 0.0]), 1.0, 5.0, np.array([0.4, 0.4])
    monkeypatch.setattr(gamma_mixture, "varying_share_start", lambda *_, **__: ends)
    own = SEPARATE.high_share(sg.cat("region"), link="probit")
    fits = [
        sg.SuperLSS(SEPARATE, high_share=own, discrete=d).fit(X, y).result_ for d in (False, True)
    ]
    assert fits[0].converged and fits[1].converged
    assert fits[1].log_likelihood == pytest.approx(fits[0].log_likelihood, rel=1e-8)


@pytest.mark.parametrize("family", [SEPARATE, sg.GammaMixtureLSS(scale_floor=1.0)])
def test_a_saved_model_predicts_as_it_did(family, tmp_path):
    """Checks joblib round-tripping of family configuration, mean predictions and tail quantiles."""
    X, y, _ = _book(n=800)
    model = _fit(X, y, family)
    joblib.dump(model, tmp_path / "model.joblib")
    loaded = joblib.load(tmp_path / "model.joblib")
    assert loaded.family == family
    assert loaded.family.to_config()["scale_floor"] == family.scale_floor
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    np.testing.assert_array_equal(loaded.predict_quantile(X, 0.99), model.predict_quantile(X, 0.99))


def test_what_the_family_refuses():
    """Checks refusal of invalid ``scale_floor``, non-positive responses, non-unit prior weights, Fisher scoring and unknown ``Hurdle`` bases."""
    assert not isinstance(SHARED, ExpectedInformationFamily)
    with pytest.raises(ValueError, match="scale_floor"):
        sg.GammaMixtureLSS(scale_floor=0.0)
    with pytest.raises(ValueError, match="above 0"):
        SHARED.bind_likelihood(np.zeros(1), weights([1]), COMPLETE_OBSERVATION)
    with pytest.raises(UnsupportedLikelihoodContractError, match="prior"):
        SHARED.bind_likelihood(np.ones(1), weights([2.0], "prior"), COMPLETE_OBSERVATION)
    with pytest.raises(UnsupportedLikelihoodContractError, match="prior"):
        SHARED.survival(np.ones(1), _own(SHARED)[:1], np.array([2.0]))

    class OwnCounts(type(sg.PoissonLS())):
        """Count-family subclass that ``Hurdle`` refuses because only exact built-in types are accepted."""

    with pytest.raises(TypeError, match="Hurdle requires"):
        sg.Hurdle(OwnCounts())


@pytest.mark.parametrize("discrete", [False, True])
def test_smooth_and_random_terms_with_weights_agree_with_repeated_rows(discrete):
    """Checks REML fits with smooths and random effects under frequency and case weights against explicitly repeated rows."""
    X, y, _ = _book(n=1500)
    X["clinic"] = [f"c{i}" for i in np.random.default_rng(2).integers(0, 12, len(y))]
    counts = np.random.default_rng(3).integers(1, 4, len(y))
    rows = np.repeat(np.arange(len(y)), counts)

    def predicted(X_fit, y_fit, semantics="frequency", **weight):
        terms = {"mean": [sg.s("age", k=6)], "high_share": [sg.cat("region"), sg.re("clinic")]}
        model = sg.SuperLSS(SHARED, **terms, discrete=discrete, weight_semantics=semantics)
        return model.fit_reml(X_fit, y_fit, **weight).predict_parameters(X)

    repeated = predicted(X.iloc[rows].reset_index(drop=True), y[rows])
    for semantics in ("frequency", "case"):
        weighted = predicted(X, y, semantics, sample_weight=counts)
        np.testing.assert_allclose(weighted, repeated, rtol=1e-3)


def test_a_hurdle_reads_the_groups_of_the_rows_above_zero():
    """Checks ``Hurdle.groups`` means, zero-row NaN handling in ``high_chance`` and rating-table group-CV notes."""
    X, y, _ = _book(n=1500)
    y[::3] = 0.0
    model = _fit(X, y, sg.Hurdle(SEPARATE))
    theta = model.predict_parameters(X)
    read, positive = sg.Hurdle(SEPARATE).groups(theta, y), y > 0.0
    above = theta["mean"] / (1.0 - theta["zero"])
    share = theta["high_share"]
    np.testing.assert_allclose((1 - share) * read["low_mean"] + share * read["high_mean"], above)
    np.testing.assert_array_equal(np.isnan(read["high_chance"]), ~positive)
    frame = sg.Hurdle(SEPARATE).groups(theta, pd.DataFrame({"spend": y}))
    np.testing.assert_array_equal(frame["high_chance"], read["high_chance"])
    for wrong in (y[:3], np.column_stack((y, y))):
        with pytest.raises(ValueError, match="shape"):
            SEPARATE.groups(theta.iloc[:, :5], wrong)
    np.testing.assert_allclose(np.mean(read["high_chance"][positive]), share.mean(), atol=0.02)
    tables = {table.parameter: table for table in model.rating_table_payload(X).parameters}
    assert all(
        "inside one of the two groups" in table.note
        for name, table in tables.items()
        if "scale" in name
    )
