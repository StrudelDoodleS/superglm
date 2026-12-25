"""Verify ``above=`` exceedance tables on ``SuperLSS.actual_expected`` and ``actual_expected_table``.

Checks observed counts, expected survival sums, standard errors and Clopper-Pearson/normal
limits against SciPy's upper tails for scalar and per-row thresholds across count, rate and
continuous families.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import superglm as sg
from superglm import GammaLS, NegativeBinomialLS, SuperGLM, SuperLSS, TweedieLSS
from superglm._count_lattice import between_counts
from superglm._weight_units import likelihood_scale
from superglm.distributional.weights import LikelihoodWeightError

RNG = np.random.default_rng(20261224)
N = 1_500
X = pd.DataFrame(
    {
        "x": RNG.uniform(0.0, 1.0, N),
        "region": RNG.choice(["north", "south", "east", "west"], N, p=[0.5, 0.3, 0.17, 0.03]),
        "exposure": RNG.uniform(0.1, 1.0, N),
    }
)
E = X["exposure"].to_numpy()
X["log_e"] = np.log(E)
RATE = np.exp(-0.7 + X["x"].to_numpy())
COUNT = RNG.negative_binomial(1.5 * E, 1.5 / (1.5 + RATE)).astype(float)
COST = RNG.gamma(1.25, 800.0 * np.exp(0.4 * X["x"].to_numpy()))
REGIONS = sorted(X["region"].unique())


def _by_region(values, weights=None) -> np.ndarray:
    """Sum ``values`` (optionally multiplied by ``weights``) per region in canonical order."""
    total = values if weights is None else weights * values
    return pd.Series(total).groupby(X["region"].to_numpy()).sum().loc[REGIONS].to_numpy()


def _holds(table, event, chance, weights=None) -> None:
    """Assert ``table`` matches hand-summed exceedance counts, expected probabilities and event SEs."""
    np.testing.assert_array_equal(table.actual, _by_region(event.astype(float), weights))
    expected = _by_region(chance, weights)
    np.testing.assert_allclose(table.expected, expected, rtol=1e-10)
    np.testing.assert_allclose(table.ratio, table.actual / expected, rtol=1e-10)
    error = np.sqrt(_by_region(chance * (1.0 - chance), weights)) / expected
    np.testing.assert_allclose(table.ratio_se, error, rtol=1e-10)
    assert table.variance_law == "event"


def _limits(table, chance) -> None:
    """Assert ``table`` uses Clopper-Pearson limits where event variance < 30 and normal limits otherwise."""
    level, seen, rows, expected = 0.05 / len(REGIONS), table.actual, table.n, _by_region(chance)
    variance = _by_region(chance * (1.0 - chance))
    half = stats.norm.isf(level / 2) * np.sqrt(variance)
    share = (
        np.nan_to_num(stats.beta.ppf(level / 2, seen, rows - seen + 1)),
        np.nan_to_num(stats.beta.isf(level / 2, seen + 1, rows - seen), nan=1.0),
    )
    few = variance < 30.0
    low, high = (
        np.where(few, rows * share[0], seen - half),
        np.where(few, rows * share[1], seen + half),
    )
    np.testing.assert_allclose(table.lower * expected, low, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(table.upper * expected, high, rtol=1e-9)
    assert table.interval == "binomial_or_normal"
    assert table.outside == np.count_nonzero((low > expected) | (high < expected))


@pytest.fixture(scope="module")
def counted():
    family = NegativeBinomialLS()
    predictors = family.mean("x", offset="log_e"), family.theta(offset="log_e")
    return SuperLSS(family, *predictors).fit(X, COUNT)


@pytest.fixture(scope="module")
def yearly():
    family = NegativeBinomialLS()
    model = SuperLSS(family, family.mean("x"), family.theta())
    return model.fit(X, COUNT / E, sample_weight=E)


COPIES = np.where(X["x"] < 0.5, 3.0, 1.0)


@pytest.fixture(scope="module")
def copied():
    family = NegativeBinomialLS()
    predictors = family.mean("x"), family.theta()
    model = SuperLSS(family, *predictors, weight_semantics="frequency")
    return model.fit(X, COUNT, sample_weight=COPIES)


@pytest.mark.parametrize("above", [0, 1, 2.5])
def test_policies_above_a_number_of_claims(counted, above):
    """If this fails, ``SuperLSS.actual_expected(..., above=...)`` miscounts rows above a count or changes totals-table bins.

    Verifies counts, expected sums, event SEs and bin edges against hand sums and SciPy for
    ``above`` in ``(0, 1, 2.5)``; outcomes equal to ``above`` are excluded, so counting
    boundary counts as above fails every case.
    """
    table = counted.actual_expected(X, COUNT, "region", above=above)
    assert table.above == above
    assert list(table.levels) == REGIONS
    law = counted.predict_parameters(X)
    mean, size = law["mean"].to_numpy(), law["theta"].to_numpy()
    _holds(table, COUNT > above, stats.nbinom.sf(above, size, size / (size + mean)))
    rows, totals = (counted.actual_expected(X, COUNT, "x", above=a) for a in (above, None))
    for name in ("edges", "centers", "n", "weight"):
        np.testing.assert_array_equal(getattr(rows, name), getattr(totals, name))


def test_a_yearly_model_is_asked_about_the_policy_by_an_amount_per_row(counted, yearly):
    """If this fails, a prior-weighted rate model gives wrong expected counts under scalar ``above`` or per-row ``1 / w``.

    Verifies agreement with the equivalent offset count model, ``calibration(thresholds=(0,))``
    and ``predict_cdf`` with future log-exposure offsets. Mutation check: evaluating the unit
    law instead of the prior-weighted law breaks every expected-count check.
    """
    table = yearly.actual_expected(X, COUNT / E, "region", sample_weight=E, above=1.0 / E)
    assert table.above == "per_row"
    law = yearly.predict_parameters(X)
    mean, size = law["mean"].to_numpy(), law["theta"].to_numpy()
    _holds(table, COUNT > 1, stats.nbinom.sf(1, E * size, size / (size + mean)))
    np.testing.assert_allclose(table.weight, _by_region(E), rtol=1e-12)
    policies = counted.actual_expected(X, COUNT, "region", above=1)
    np.testing.assert_allclose(table.expected, policies.expected, rtol=1e-4)
    cover = {"mean": X["log_e"], "theta": X["log_e"]}
    to_come = np.sum(1.0 - yearly.predict_cdf(X, 1, offsets=cover))
    assert to_come == pytest.approx(table.expected.sum(), rel=1e-10)

    a_year = yearly.actual_expected(X, COUNT / E, "region", sample_weight=E, above=1)
    np.testing.assert_array_equal(a_year.actual, _by_region((COUNT / E > 1).astype(float)))
    claims = yearly.actual_expected(X, COUNT / E, "region", sample_weight=E, above=0)
    tails = yearly.calibration(X, COUNT / E, sample_weight=E, thresholds=(0,)).tails
    whole = tails[tails["group"] == "all"].iloc[0]
    assert claims.expected.sum() == pytest.approx(whole["expected"], rel=1e-12)
    assert claims.actual.sum() == whole["realised"]


def _made():
    """Construct float32, day-count and rounded-decimal rate variants of the same underlying counts."""
    single, days = E.astype(np.float32), np.maximum(np.round(365.0 * E), 1.0)
    return {
        "both columns float32": (COUNT.astype(np.float32) / single, single),
        "the exposure float32": (COUNT / single, single),
        "claims * 365 / days": (COUNT * 365.0 / days, days / 365.0),
        "claims / days * 365.25": (COUNT / days * 365.25, days / 365.25),
        "six decimals": (np.round(COUNT / E, 6), E),
    }


def test_a_rate_is_read_as_its_count_however_it_was_made(yearly):
    """Float32, day-count and six-decimal rates all count and expect two-or-more events identically under ``1 / w`` and ``1.5 / w``.

    Mutation check: comparing stored rates directly against ``1 / w`` miscounts one-event rows
    whenever rate rounding tips above the threshold.
    """
    poisson = _poisson_rates()[0]
    mean, size = yearly.predict_parameters(X).to_numpy().T
    for how, (rate, exposure) in _made().items():
        w = exposure.astype(float)
        chances = (
            stats.nbinom.sf(1, w * size, size / (size + mean)),
            stats.poisson.sf(1, w * poisson.predict(X)),
        )
        for above in (1.0 / exposure, 1.5 / exposure):
            asked = {"sample_weight": exposure, "above": above}
            lss = yearly.actual_expected(X, rate, "region", **asked)
            glm = sg.actual_expected_table(poisson, X, rate, X["region"], **asked)
            for table, chance in zip((lss, glm), chances, strict=True):
                seen = _by_region((COUNT > 1).astype(float))
                np.testing.assert_array_equal(table.actual, seen, err_msg=how)
                np.testing.assert_allclose(table.expected, _by_region(chance), rtol=1e-10)


def test_an_amount_halfway_between_two_counts_stays_there():
    """``between_counts`` keeps both ``k / w`` and ``(k + 0.5) / w`` at ``(k + 0.5) / w`` across weights up to 1e9.

    Mutation check: a half-count tolerance pushes ``k + 0.5`` up to ``k + 1.5`` at large
    weights or counts.
    """
    weight, count = np.meshgrid([0.01, 1.0, 1e4, 1e6, 1e9], [0.0, 1.0, 500.0, 1e6])
    for events in (count, count + 0.5):
        read = between_counts(events / weight, weight) * weight
        np.testing.assert_allclose(read, count + 0.5, rtol=1e-12)


def test_outcomes_that_are_no_counts_are_refused(counted, yearly, copied):
    """If this fails, a forgotten ``sample_weight`` or non-integer count outcome silently produces wrong count diagnostics.

    Checks that ``fit``, ``actual_expected``, ``residual_set``, ``calibration``,
    ``offset_check``, ``actual_expected_table(above=...)``, CRPS ``scores``/``compare`` and
    ``crps_by_threshold`` refuse non-integer count rows with guidance naming
    ``sample_weight=weight``, while ignoring zero-weight rows.
    """
    rate, half, says = COUNT / E, np.where(COUNT > 0, 0.5, 0.0), "sample_weight=weight"
    family = NegativeBinomialLS()
    for model, y, w in (
        (yearly, rate, None),
        (yearly, COUNT, E),
        (counted, COUNT, E),
        (copied, half, COPIES),
    ):
        for above in (None, 0):
            with pytest.raises(ValueError, match=says):
                model.actual_expected(X, y, "region", sample_weight=w, above=above)
    for refused in (
        lambda: copied.residual_set(X, half, sample_weight=COPIES),
        lambda: copied.calibration(X, half, sample_weight=COPIES),
        lambda: counted.offset_check(X, COUNT, sample_weight=E, parameter="mean"),
        lambda: sg.actual_expected_table(_poisson_rates()[0], X, rate, X["region"], above=0),
        lambda: SuperLSS(family, family.mean("x"), family.theta()).fit(X, rate),
        lambda: yearly.scores(X, rate, which=("crps",)),
        lambda: yearly.compare(yearly, X, COUNT, sample_weight=E, which="crps"),
        lambda: sg.crps_by_threshold(yearly, X, rate),
    ):
        with pytest.raises((ValueError, LikelihoodWeightError), match=says):
            refused()
    y, w = COUNT.copy(), np.ones(N)
    y[7], w[7] = 0.5, 0.0
    assert counted.actual_expected(X, y, "region", sample_weight=w, above=0).n.sum() == N - 1


def test_a_policy_the_model_thinks_impossible_is_the_first_a_reader_sees(counted):
    """An extreme count (expected probability ~1e-28 or below float64 range) still produces a finite ratio and top z-score.

    Verifies ``actual_expected``, ``calibration`` and ``posterior_bounds`` against SciPy's
    upper tail. Mutation check: subtracting ``cdf`` from 1 rounds to 0 and drops the group's
    standard error.
    """
    mean, size = counted.predict_parameters(X).to_numpy().T
    y = COUNT.copy()
    y[0] = 91.0
    chance = stats.nbinom.sf(90, size, size / (size + mean))
    table = counted.actual_expected(X, y, "region", above=90)
    _holds(table, y > 90, chance)
    tails = counted.calibration(X, y, thresholds=(90,)).tails
    whole = tails[tails["group"] == "all"].iloc[0]
    assert whole["expected"] == pytest.approx(chance.sum(), rel=1e-10)
    bounds = counted.posterior_bounds(X.iloc[:1], ("exceedance", 90), seed=3).iloc[0]
    assert bounds["estimate"] == pytest.approx(chance[0], rel=1e-10)
    y[0] = 9_001.0
    beyond = counted.actual_expected(X, y, "region", above=9_000)
    for table in (table, beyond):
        out = (table.ratio - 1.0) / table.ratio_se
        assert np.isfinite(out).all() and REGIONS[np.argmax(np.abs(out))] == X["region"][0]


def _cost_above(amount, w, mean, phi, p):
    """Evaluate reference Tweedie ``P(Y > amount)`` under prior weight ``w`` via Poisson-weighted gamma upper tails."""
    claims, shape = w * mean ** (2 - p) / (phi * (2 - p)), (2 - p) / (p - 1)
    scale = phi * (p - 1) * mean ** (p - 1) / w
    return sum(
        stats.poisson.pmf(n, claims) * special.gammaincc(n * shape, amount / scale)
        for n in range(1, 80)
    )


def test_policies_with_a_cost_of_a_tweedie_model(monkeypatch):
    """Tweedie ``above=`` and ``calibration`` match direct Poisson-gamma tails without calling ``log_window_probability``.

    Guards against slow per-row window fallbacks on large datasets and against counting zero
    outcomes when ``above=0``. Mutation check: ``>=`` instead of ``>`` counts zero-cost rows.
    """
    family = TweedieLSS()
    cost = np.where(COUNT > 0, COUNT * COST / 1_000.0, 0.0) / E
    model = SuperLSS(family, family.mu("x"), family.phi(), family.p())
    model.fit(X, cost, sample_weight=E)
    table = model.actual_expected(X, cost, "region", sample_weight=E, above=0)
    law = model.predict_parameters(X)
    mean, phi, p = (law[name].to_numpy() for name in ("mean", "dispersion", "power"))
    _holds(table, cost > 0, -np.expm1(-E * mean ** (2 - p) / (phi * (2 - p))))

    def no_window(*_):
        raise AssertionError("a window a row")

    residuals = model.residual_set(X, cost, sample_weight=E)
    monkeypatch.setattr(TweedieLSS, "log_window_probability", no_window)
    limit = np.where(X["x"] < 0.1, 1e9, 2.0 / E)
    table = model.actual_expected(X, cost, "region", sample_weight=E, above=limit)
    _holds(table, cost > limit, _cost_above(limit, E, mean, phi, p))
    options = {"sample_weight": E, "thresholds": (0.0, 2.0), "residuals": residuals}
    tails = model.calibration(X, cost, **options).tails
    whole = tails[tails["group"] == "all"]
    chances = [_cost_above(a, E, mean, phi, p).sum() for a in (0.0, 2.0)]
    np.testing.assert_allclose(whole["expected"], chances, rtol=1e-10)


def test_large_losses_of_a_severity_model():
    """Gamma severity ``above=`` counts match SciPy gamma upper tails for both a scalar threshold and per-row excesses."""
    family = GammaLS()
    model = SuperLSS(family, family.mean("x"), family.scale()).fit(X, COST)
    law = model.predict_parameters(X)
    mean, shape = law["mean"].to_numpy(), law["scale"].to_numpy() ** -2.0
    excess = np.where(X["region"] == "north", 500.0, 4_000.0)
    for above in (2_500.0, excess):
        table = model.actual_expected(X, COST, "region", above=above)
        _holds(table, COST > above, special.gammaincc(shape, shape * above / mean))


@pytest.mark.parametrize("kind", ["SuperLSS", "SuperGLM"])
def test_a_frequency_weight_of_three_is_three_policies(kind, copied):
    """Frequency-weighted ``above=`` tables equal the same tables built on explicitly replicated rows."""
    read = copied.actual_expected
    if kind == "SuperGLM":
        model = SuperGLM("poisson", features={"x": sg.Numeric()}, weight_semantics="frequency")
        model.fit(X, COUNT, sample_weight=COPIES)

        def read(X, y, by, **kwargs):
            return sg.actual_expected_table(model, X, y, X[by], **kwargs)

    copies = np.repeat(np.arange(N), COPIES.astype(int))
    weighted = read(X, COUNT, "region", sample_weight=COPIES, above=0)
    written = read(X.iloc[copies], COUNT[copies], "region", above=0)
    np.testing.assert_array_equal(weighted.actual, written.actual)
    names = ("expected", "ratio_se") if kind == "SuperLSS" else ("expected", "lower", "upper")
    for name in names:
        np.testing.assert_allclose(getattr(weighted, name), getattr(written, name), rtol=1e-12)


def _glm(family, y, **fit):
    return SuperGLM(family, features={"x": sg.Numeric()}).fit(X, y, **fit)


def _poisson_counts():
    model = _glm("poisson", COUNT, offset=np.log(E))
    mean = model.predict(X, offset=np.log(E))
    return model, COUNT, {"offset": np.log(E)}, (0, 40), lambda a: stats.poisson.sf(a, mean)


def _poisson_rates():
    model = _glm("poisson", COUNT / E, sample_weight=E)
    mean, asked = E * model.predict(X), (1.0 / E, 40.0 / E)
    law = lambda a: stats.poisson.sf(np.rint(a * E), mean)  # noqa: E731
    return model, COUNT / E, {"sample_weight": E}, asked, law


def _negative_binomial():
    model = _glm(sg.families.nb2(theta=2.0), COUNT)
    success = 2.0 / (2.0 + model.predict(X))
    return model, COUNT, {}, (1, 90), lambda a: stats.nbinom.sf(a, 2.0, success)


def _gamma():
    model = _glm("gamma", COST, sample_weight=E)
    shape = E / likelihood_scale(model.result).phi
    rate = shape / model.predict(X)
    law = lambda a: special.gammaincc(shape, rate * a)  # noqa: E731
    return model, COST, {"sample_weight": E}, (2_500.0, 1e6), law


def _tweedie():
    cost = np.where(COUNT > 0, COUNT * COST / 1_000.0, 0.0) / E
    model = _glm(sg.families.tweedie(p=1.5), cost, sample_weight=E)
    mean, phi = model.predict(X), likelihood_scale(model.result).phi
    law = lambda a: _cost_above(a, E, mean, phi, 1.5)  # noqa: E731
    return model, cost, {"sample_weight": E}, (0, 200.0 / E), law


def _binomial():
    event = (COUNT > 0).astype(float)
    model = _glm("binomial", event)
    return model, event, {}, (0,), lambda a: model.predict(X)


@pytest.mark.parametrize(
    "book", [_poisson_counts, _poisson_rates, _negative_binomial, _gamma, _tweedie, _binomial]
)
def test_rows_above_an_amount_of_a_superglm(book):
    """If this fails, ``actual_expected_table(above=...)`` miscomputes expected counts or limits on ``SuperGLM`` models.

    Checks six books across five GLM families (Poisson counts and rates, NB2, Gamma, Tweedie
    and binomial), including sub-1e-17 tails under prior weights and fitted dispersion.
    Mutation check: unit-weight tails, ``1 - cdf`` cancellation, or retaining family
    dispersion inside exceedance limits each fail.
    """
    model, y, options, asked, law = book()
    for above in asked:
        table = sg.actual_expected_table(model, X, y, X["region"], above=above, **options)
        chance = law(above)
        np.testing.assert_array_equal(table.actual, _by_region((y > above).astype(float)))
        np.testing.assert_allclose(table.expected, _by_region(chance), rtol=1e-10)
        assert table.overall["expected"] == pytest.approx(chance.sum(), rel=1e-10)
        _limits(table, chance)
    rows, totals = (
        sg.actual_expected_table(model, X, y, above=a, **options) for a in (asked[0], None)
    )
    for name in ("lo", "hi", "center", "n", "weight"):
        np.testing.assert_array_equal(getattr(rows, name), getattr(totals, name))


def test_the_rows_table_of_a_superglm_answers_where_its_totals_do(monkeypatch):
    """If this fails, ``actual_expected_table(above=...)`` predicts a ``SuperGLM`` twice, breaks on non-positive Gamma rows or misses bad inputs.

    Verifies that non-positive Gamma outcomes answer without calling ``SuperGLM.predict`` a
    second time, while NaN outcomes and fractional binomial weights are refused.
    """
    model, _, options, (above, _), law = _gamma()
    binomial, event, *_ = _binomial()
    cost = COST.copy()
    cost[:2] = 0.0, -50.0

    def again(*_, **__):
        raise AssertionError("the frame was predicted again")

    monkeypatch.setattr(SuperGLM, "predict", again)
    table = sg.actual_expected_table(model, X, cost, X["region"], above=above, **options)
    np.testing.assert_array_equal(table.actual, _by_region((cost > above).astype(float)))
    np.testing.assert_allclose(table.expected, _by_region(law(above)), rtol=1e-10)
    cost[2] = np.nan
    with pytest.raises(ValueError, match="finite outcome"):
        sg.actual_expected_table(model, X, cost, X["region"], above=above, **options)
    with pytest.raises(ValueError, match="without above="):
        sg.actual_expected_table(binomial, X, event, X["region"], sample_weight=E, above=0)


def test_a_region_that_expects_few_policies_takes_the_exact_limits():
    """If this fails, small-variance groups in ``actual_expected_table(above=...)`` are over-flagged by normal limits or never flagged at all.

    In a small region expecting 3.4 events, 8 observed is not falsely flagged under
    Clopper-Pearson limits while 35 is rightly flagged. Mutation check: normal limits
    everywhere, never flagging small groups, or switching on observed count each fail.
    """
    model, _, options, _, _ = _poisson_counts()
    chance = stats.poisson.sf(1, model.predict(X, **options))
    expected = _by_region(chance)
    assert (expected < 30.0).any() and not (expected < 30.0).all()
    half = stats.norm.isf(0.05 / len(REGIONS) / 2) * np.sqrt(_by_region(chance * (1.0 - chance)))
    for in_the_west, outside in ((8, 0), (35, 1)):
        seen = np.where(np.array(REGIONS) == "west", in_the_west, np.round(expected)).astype(int)
        assert (np.abs(seen - expected) > half).tolist() == [name == "west" for name in REGIONS]
        y = np.zeros(N)
        for region, count in zip(REGIONS, seen):
            y[np.flatnonzero(X["region"] == region)[:count]] = 2.0
        table = sg.actual_expected_table(model, X, y, X["region"], above=1, **options)
        np.testing.assert_array_equal(table.actual, seen)
        _limits(table, chance)
        assert table.outside == outside


@pytest.mark.parametrize(
    "book, mean, above",
    [
        (_poisson_counts, 6.5, (0, 0)),
        (_poisson_counts, 2.0, (0, 0)),
        (_poisson_counts, 0.05, (0, 0)),
        (_poisson_counts, 6.5, (0, 16)),
        (_binomial, 0.04, None),
    ],
    ids=["nearly every row", "most rows", "few rows", "two amounts", "a binomial's own total"],
)
def test_a_right_model_is_flagged_no_more_often_than_the_level_says(book, mean, above):
    """True false-flag probability under the Poisson-binomial law never exceeds the stated local level (0.0025).

    Enumerates all 0..60 event counts in a 60-row region across extreme and mixed
    probabilities. Mutation check: normal limits flag up to 1 in 12 when probabilities are near
    1 or mixed.
    """
    model, rows = book()[0], 60
    regions = np.repeat(np.arange(rows + 1), rows)
    X = pd.DataFrame({"x": np.zeros(len(regions))})
    if above is None:
        link, chance, options, floor = special.logit, np.full(rows, mean), {}, 0.0
    else:
        above = np.tile(above, rows // 2)
        link, chance, floor = np.log, stats.poisson.sf(above, mean), np.tile(above, rows + 1)
        options = {"above": floor}
    options["offset"] = link(mean) - link(model.predict(X))
    y = np.where(np.tile(np.arange(rows), rows + 1) < regions, floor + 1.0, 0.0)
    names = np.array([f"{k:02d}" for k in regions])
    table = sg.actual_expected_table(model, X, y, names, local_level=0.0025, **options)
    np.testing.assert_array_equal(table.actual, np.arange(rows + 1))
    np.testing.assert_allclose(table.expected, chance.sum(), rtol=1e-10)
    law = np.ones(1)
    for p in chance:
        law = np.convolve(law, [1.0 - p, p])
    flagged = (table.lower > 1.0) | (table.upper < 1.0)
    assert 0 < table.outside == flagged.sum()
    assert law @ flagged <= 0.0025


def test_a_small_region_far_from_its_expected_number_is_flagged():
    """A small region with 38 of 49 outcomes above threshold (24.9 expected) is flagged by Clopper-Pearson limits (1.092 to 1.815).

    Mutation check: Poisson limits ignore the 49-row trial cap, stretching from 0.88 to 2.45
    and missing the signal.
    """
    model, X = _poisson_counts()[0], pd.DataFrame({"x": np.zeros(49)})
    offset = np.log(-np.log1p(-24.9 / 49)) - np.log(model.predict(X))
    options = {"offset": offset, "above": 0, "local_level": 0.05 / 22}
    table = sg.actual_expected_table(model, X, 1.0 * (np.arange(49) < 38), **options)
    limits = [table.expected[0], table.lower[0], table.upper[0]]
    np.testing.assert_allclose(limits, [24.9, 1.092, 1.815], atol=0.0005)
    assert table.flagged


def test_a_case_weight_scales_a_row_of_a_superlss():
    """Case weights scale each ``SuperLSS`` exceedance row, giving ``sum w [N > 1]`` and SE ``sqrt(sum w^2 p(1-p)) / expected``.

    Mutation check: treating case weights as prior weights counts each row once and fails.
    """
    family, w = NegativeBinomialLS(), np.where(X["x"] < 0.5, 3.0, 1.0)
    model = SuperLSS(family, family.mean("x"), family.theta(), weight_semantics="case")
    table = model.fit(X, COUNT, sample_weight=w).actual_expected(
        X, COUNT, "region", sample_weight=w, above=1
    )
    mean, size = model.predict_parameters(X).to_numpy().T
    chance = stats.nbinom.sf(1, size, size / (size + mean))
    np.testing.assert_array_equal(table.actual, _by_region((COUNT > 1).astype(float), w))
    np.testing.assert_allclose(table.expected, _by_region(chance, w), rtol=1e-10)
    sd = np.sqrt(_by_region(w * chance * (1.0 - chance), w))
    np.testing.assert_allclose(table.ratio_se, sd / table.expected, rtol=1e-10)


def test_case_weights_scale_a_row_and_keep_the_normal_interval():
    """Case-weighted ``SuperGLM`` exceedance tables use ``sqrt(sum w^2 p(1-p))`` and keep ``normal_approximation`` limits."""
    w = np.where(X["x"] < 0.5, 3.0, 1.0)
    model = SuperGLM("poisson", features={"x": sg.Numeric()}, weight_semantics="case")
    model.fit(X, COUNT, sample_weight=w)
    table = sg.actual_expected_table(model, X, COUNT, X["region"], sample_weight=w, above=3)
    chance = stats.poisson.sf(3, model.predict(X))
    np.testing.assert_allclose(table.expected, _by_region(chance, w), rtol=1e-10)
    assert table.expected.min() < 30.0
    sd = np.sqrt(_by_region(w * chance * (1.0 - chance), w))
    half = stats.norm.isf(0.05 / len(REGIONS) / 2) * sd / table.expected
    np.testing.assert_allclose(table.upper - table.lower, 2 * half, rtol=1e-10)
    assert table.interval == "normal_approximation"


def test_an_amount_per_row_lines_up_by_position(counted):
    """Per-row ``above`` aligns by position, ignores zero-weight rows, and refuses bad shapes, string column names, NaNs and ``replicates``.

    Mutation check: misaligning retained indices reads the wrong row's threshold whenever a
    zero-weight row is dropped.
    """
    model = _poisson_counts()[0]
    offset = np.log(E)

    def lss(above, rows=slice(None), **kwargs):
        return counted.actual_expected(X[rows], COUNT[rows], "region", above=above, **kwargs)

    def glm(above, rows=slice(None), **kwargs):
        kept = X[rows], COUNT[rows], X["region"][rows]
        return sg.actual_expected_table(model, *kept, offset=offset[rows], above=above, **kwargs)

    amounts = np.where(X["x"] < 0.5, 0.0, 1.0)
    missing = amounts.copy()
    missing[7] = np.nan
    for read in (lss, glm):
        by_position = read(pd.Series(amounts, index=np.arange(N)[::-1]))
        np.testing.assert_array_equal(by_position.expected, read(amounts).expected)
        for wrong in (amounts[:-1], pd.DataFrame({"a": amounts})):
            with pytest.raises(ValueError, match="one per row"):
                read(wrong)
        with pytest.raises(ValueError, match=r"finite.*\[7\]"):
            read(missing)
        with pytest.raises(ValueError, match=r"X\['excess'\]"):
            read("excess")
        kept = np.arange(N) != 7
        left_out, alone = read(missing, sample_weight=1.0 * kept), read(missing[kept], kept)
        np.testing.assert_array_equal(left_out.n, alone.n)
        np.testing.assert_allclose(left_out.expected, alone.expected, rtol=1e-12)
    rows = sg.glm_residual_rows(model, X, COUNT, offset=offset)
    replicates = sg.glm_null_replicates(model, X, rows, n_draws=19)
    with pytest.raises(ValueError, match="replicates"):
        glm(0, replicates=replicates)


def test_an_amount_no_outcome_or_every_outcome_is_above_flags_no_region(counted):
    """Extreme thresholds (none expected or all expected) produce valid JSON without false flags."""
    model, y, options, _, _ = _poisson_counts()
    for above, chance in ((90, 0.0), (-1, 1.0)):
        glm = sg.actual_expected_table(model, X, y, X["region"], above=above, **options)
        lss = counted.actual_expected(X, COUNT, "region", above=above)
        for table in (glm, lss):
            np.testing.assert_array_equal(table.actual, chance * table.n)
            np.testing.assert_allclose(table.expected, chance * table.n, atol=1e-12)
            json.dumps(table.to_json(), allow_nan=False)
        assert glm.outside == 0


def test_the_payload_names_the_amount_only_where_one_was_asked(counted):
    """JSON payloads include ``above`` only when requested, leaving totals-table keys unchanged."""
    model, y, options, _, _ = _poisson_counts()
    for read in (
        lambda above: counted.actual_expected(X, COUNT, "x", above=above),
        lambda above: sg.actual_expected_table(model, X, y, above=above, **options),
    ):
        totals, rows, own = (read(a).to_json() for a in (None, 0, np.zeros(N)))
        assert "above" not in totals
        assert (rows["above"], own["above"]) == (0.0, "per_row")
        assert rows.keys() == totals.keys() | {"above"}
        json.dumps(rows, allow_nan=False)
    data = model.diagnostics_data("actual_expected", X, y, covariate="region", above=0, **options)
    assert data["above"] == 0.0
