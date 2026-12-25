"""The editor's four SuperLSS checks on one split, against SciPy laws and exact counts."""

from __future__ import annotations

import copy
import dataclasses
import functools
import json
import math
import threading
import tracemalloc
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from superglm import (
    Categorical,
    GammaLS,
    GaussianLS,
    GeneralizedParetoLSS,
    LomaxLSS,
    NegativeBinomialLS,
    Spline,
    SuperGLM,
    SuperLSS,
    TweedieLSS,
    TwoPieceNormalLSS,
    bind_predictor,
    cat,
    collapse_levels,
    re,
    s,
    term,
    ti,
)
from superglm.distributional.checks import calibration
from superglm.distributional.kernels.generalized_pareto import (
    GeneralizedParetoInitializationWarning,
)
from superglm.distributional.posterior import PosteriorDraws, posterior_parameters
from superglm.distributional.residuals import (
    compute_residuals,
    replication_sample,
)
from superglm.editor import EditorSession, checks
from superglm.editor import widget as widget_module
from superglm.editor.checks import (
    CHECK_REPORTS,
    CHECK_SEED,
    GRAPH_ARGUMENTS,
    QQ_DISPLAY_POINTS,
    QUANTILE_GRID,
    SIMULATED_REPORTS,
    check_body,
    check_inputs,
    check_report_payload,
    null_replicates,
    offered_checks,
    qq_from_residuals,
)
from superglm.editor.cv import InForce
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.evidence import EvidenceKey
from superglm.editor.lss.validation import lss_dataset_metrics
from superglm.model.base import NoPredictedMeanError
from superglm.stats import (
    UniformBand,
    band_at_level,
    binomial_cell_level,
    bonferroni_binomial_band,
    equal_local_levels_band,
    monte_carlo_level,
)
from tests._beta_tail_oracle import log_beta_tail, lower_edge_z, mp

SEED = 20261127
#: ``.fit`` holds each smooth's penalty fixed, so each smooth names its own.
LAMBDA = 1.0
GROUPS = np.array(["a", "b", "c"])
CV = {"a": 0.4, "b": 0.6, "c": 0.8}


class Case(NamedTuple):
    lss: Any
    validation: EvaluationDataset
    train: EvaluationDataset | None = None


def _rows(n: int, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n), "g": rng.choice(GROUPS, n)})
    mean = np.exp(1.0 + 0.5 * np.sin(2.0 * np.pi * X["x"]) + 0.3 * (X["g"] == "b"))
    return X, mean.to_numpy(), X["g"].map(CV).to_numpy()


def _gamma_spec(**kwargs) -> SuperLSS:
    family = GammaLS()
    return SuperLSS(family, family.mean(s("x", k=6), cat("g")), family.scale(cat("g")), **kwargs)


def _validation(X, y, sample_weight=None) -> EvaluationDataset:
    return EvaluationDataset(
        name="validation", label="Validation", X=X, y=y, sample_weight=sample_weight
    )


def _fitted_case(y_of, *, n_validation: int = 200, spec=_gamma_spec) -> Case:
    rng = np.random.default_rng(SEED)
    X, mean, cv = _rows(600 + n_validation, rng)
    y = y_of(rng, mean, cv)
    lss = spec().fit(X.iloc[:600], y[:600], lambdas={"mean:x#wiggle": LAMBDA})
    train = EvaluationDataset(
        name="train", label="Train", X=X.iloc[:600], y=y[:600], source="retained_fit_data"
    )
    return Case(lss, _validation(X.iloc[600:].reset_index(drop=True), y[600:]), train)


def _calm_case() -> Case:
    return _fitted_case(lambda rng, mean, cv: rng.gamma(1.0 / cv**2, mean * cv**2))


def _wrong_case() -> Case:
    """Log-normal amounts under a Gamma fit, read on 1,000 rows.

    At 200 rows the PIT histogram's Bonferroni band over 20 bins holds this misfit
    (no bin outside, measured); at 1,000 four bins leave it.
    """
    sigma = 1.4
    return _fitted_case(
        lambda rng, mean, cv: mean * np.exp(sigma * rng.standard_normal(len(mean)) - sigma**2 / 2),
        n_validation=1_000,
    )


def _wrong_mean_case() -> Case:
    """CALM's amounts under a Mean without ``g``, read on 1,000 rows.

    Group b's Mean is 1.35 times the others', which the fit spreads over all three: on the
    split b's actual over expected leaves its interval above 1 and a's below (measured), and
    the distribution and calibration checks hold.
    """
    family = GammaLS()
    return _fitted_case(
        lambda rng, mean, cv: rng.gamma(1.0 / cv**2, mean * cv**2),
        n_validation=1_000,
        spec=lambda: SuperLSS(family, family.mean(s("x", k=6)), family.scale(cat("g"))),
    )


@pytest.fixture(scope="module")
def calm() -> Case:
    return _calm_case()


@pytest.fixture(scope="module")
def wrong() -> Case:
    return _wrong_case()


@pytest.fixture(scope="module")
def wrong_mean() -> Case:
    return _wrong_mean_case()


@pytest.fixture(scope="module")
def heavy_gpd() -> Case:
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 600)})
    y = stats.genpareto.rvs(0.7, scale=np.exp(0.5 * X["x"].to_numpy()), random_state=rng)
    family = GeneralizedParetoLSS(shape_lower=0.55)
    # A method-of-moments start needs a finite variance, which shape 0.7 lacks.
    with pytest.warns(GeneralizedParetoInitializationWarning):
        lss = SuperLSS(family, family.scale(s("x", k=5)), family.shape()).fit(
            X.iloc[:400], y[:400], lambdas={"scale:x#wiggle": LAMBDA}
        )
    return Case(lss, _validation(X.iloc[400:].reset_index(drop=True), y[400:]))


@pytest.fixture(scope="module")
def prior_weighted() -> Case:
    """Gamma amounts whose prior weight divides each row's squared CV."""
    rng = np.random.default_rng(SEED)
    X, mean, cv = _rows(800, rng)
    w = rng.uniform(0.5, 3.0, 800)
    y = rng.gamma(w / cv**2, mean * cv**2 / w)
    lss = _gamma_spec().fit(
        X.iloc[:600], y[:600], sample_weight=w[:600], lambdas={"mean:x#wiggle": LAMBDA}
    )
    held = X.iloc[600:].reset_index(drop=True)
    return Case(lss, _validation(held, y[600:], sample_weight=w[600:]))


@pytest.fixture(scope="module")
def with_offset() -> Case:
    """Gamma amounts whose Mean carries a log exposure the model reads as an offset column."""
    rng = np.random.default_rng(SEED)
    X, mean, cv = _rows(800, rng)
    X["log_exposure"] = np.log(rng.uniform(0.5, 2.0, 800))
    y = rng.gamma(1 / cv**2, mean * np.exp(X["log_exposure"].to_numpy()) * cv**2)
    family = GammaLS()
    spec = SuperLSS(
        family,
        family.mean(s("x", k=6), cat("g"), offset="log_exposure"),
        family.scale(cat("g")),
    )
    lss = spec.fit(X.iloc[:600], y[:600], lambdas={"mean:x#wiggle": LAMBDA})
    return Case(lss, _validation(X.iloc[600:].reset_index(drop=True), y[600:]))


@pytest.fixture(scope="module")
def zeros() -> Case:
    """Compound Poisson-gamma amounts, 16% zero: a family with an atom, randomised at zero."""
    rng = np.random.default_rng(SEED)
    X, mean, _ = _rows(600, rng)
    events = rng.poisson(1.2 * np.sqrt(mean))
    y = np.zeros(600)
    y[events > 0] = rng.gamma(events[events > 0], np.sqrt(mean[events > 0]) / 1.2)
    family = TweedieLSS()
    lss = SuperLSS(family, family.mu(s("x", k=5), cat("g")), family.phi(), family.p()).fit(
        X.iloc[:400], y[:400], lambdas={"mean:x#wiggle": LAMBDA}
    )
    return Case(lss, _validation(X.iloc[400:].reset_index(drop=True), y[400:]))


@pytest.fixture(scope="module")
def zeros_frequency() -> Case:
    """ZEROS's compound Poisson-gamma amounts under frequency weights of 1 to 3."""
    rng = np.random.default_rng(SEED)
    X, mean, _ = _rows(600, rng)
    events = rng.poisson(1.2 * np.sqrt(mean))
    y = np.zeros(600)
    y[events > 0] = rng.gamma(events[events > 0], np.sqrt(mean[events > 0]) / 1.2)
    counts = rng.integers(1, 4, 600).astype(np.float64)
    family = TweedieLSS()
    spec = SuperLSS(
        family,
        family.mu(s("x", k=5), cat("g")),
        family.phi(),
        family.p(),
        weight_semantics="frequency",
    )
    lss = spec.fit(
        X.iloc[:400], y[:400], sample_weight=counts[:400], lambdas={"mean:x#wiggle": LAMBDA}
    )
    held = X.iloc[400:].reset_index(drop=True)
    return Case(lss, _validation(held, y[400:], counts[400:]))


@pytest.fixture(scope="module")
def calm_frequency() -> tuple[Case, Case]:
    rng = np.random.default_rng(SEED)
    X, mean, cv = _rows(800, rng)
    y = rng.gamma(1.0 / cv**2, mean * cv**2)
    counts = rng.integers(1, 4, 800).astype(np.float64)
    lss = _gamma_spec(weight_semantics="frequency").fit(
        X.iloc[:600], y[:600], sample_weight=counts[:600], lambdas={"mean:x#wiggle": LAMBDA}
    )
    held, held_y, held_counts = X.iloc[600:].reset_index(drop=True), y[600:], counts[600:]
    repeat = np.repeat(np.arange(200), held_counts.astype(int))
    weighted = Case(lss, _validation(held, held_y, held_counts))
    duplicated = Case(lss, _validation(held.iloc[repeat].reset_index(drop=True), held_y[repeat]))
    return weighted, duplicated


@pytest.fixture(scope="module")
def poisson_glm() -> SuperGLM:
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 300), "g": rng.choice(GROUPS, 300)})
    y = rng.poisson(np.exp(0.5 + np.sin(2.0 * np.pi * X["x"]))).astype(np.float64)
    features = {"x": Spline(n_knots=6), "g": Categorical(base="first")}
    return SuperGLM(family="poisson", selection_penalty=0.0, features=features).fit(X, y)


def _reference_u(lss, X, y):
    theta = lss.predict_parameters(X)
    cv, mean = theta["scale"].to_numpy(), theta["mean"].to_numpy()
    return stats.gamma.cdf(y, a=1 / cv**2, scale=mean * cv**2), mean, cv


def test_the_qq_body_is_the_sorted_residuals_against_the_simultaneous_band(calm):
    body = check_body("check_qq", calm.lss, calm.validation, inputs=["x", "g"])
    u, _, _ = _reference_u(calm.lss, calm.validation.X, calm.validation.y)
    z = np.sort(special.ndtri(u))
    n = len(z)
    band = band_at_level(n, body["local_level"])
    k = np.asarray(body["index"])
    scale = np.max(np.abs(z))
    np.testing.assert_allclose(body["observed"], z[k], rtol=0, atol=64 * 2.0**-53 * scale)
    np.testing.assert_allclose(body["band_lower"], special.ndtri(band.lower[k]), rtol=1e-12)
    np.testing.assert_allclose(body["theoretical"], special.ndtri(band.median[k]), rtol=1e-12)
    assert body["outside"] == int(
        np.sum((z < special.ndtri(band.lower)) | (z > special.ndtri(band.upper)))
    )
    assert body["n"] == n == body["cells"] and body["flagged"] == (body["outside"] > 0)


def test_the_pit_body_counts_each_bin_against_the_band_for_all_twenty(calm):
    body = check_body("check_pit", calm.lss, calm.validation, inputs=[])
    u, _, _ = _reference_u(calm.lss, calm.validation.X, calm.validation.y)
    assert body["counts"] == np.histogram(u, bins=20, range=(0, 1))[0].tolist()
    (lo,), (hi,) = bonferroni_binomial_band([len(u)], [1 / 20], cut=body["local_level"])
    assert (body["band_lower"], body["band_upper"]) == (lo, hi)
    counts = np.asarray(body["counts"])
    assert body["outside"] == int(np.sum((counts < lo) | (counts > hi)))


def test_the_calibration_body_reads_each_quantile_against_its_binomial_band(calm):
    body = check_body("check_calibration", calm.lss, calm.validation, inputs=[])
    # The page draws no coverage, so the body sends none.
    assert "coverage" not in body
    _, mean, cv = _reference_u(calm.lss, calm.validation.X, calm.validation.y)
    y, n = calm.validation.y, len(calm.validation.y)
    for i, p in enumerate(QUANTILE_GRID):
        share = np.mean(y > stats.gamma.ppf(p, a=1 / cv**2, scale=mean * cv**2))
        assert body["quantiles"]["realised_exceedance"][i] == pytest.approx(share, abs=1e-12)
    q = 1 - np.asarray(QUANTILE_GRID)
    lower, upper = bonferroni_binomial_band(np.full(len(q), n), q, cut=body["local_level"])
    np.testing.assert_array_equal(body["band_lower"], lower / n)
    np.testing.assert_array_equal(body["band_upper"], upper / n)
    shares = np.asarray(body["quantiles"]["realised_exceedance"])
    assert body["outside"] == int(
        np.sum((shares < body["band_lower"]) | (shares > body["band_upper"]))
    )


def test_the_ae_body_sums_to_the_split_and_reads_its_interval_from_the_gamma_law(calm):
    body = check_body("check_ae", calm.lss, calm.validation, inputs=["x", "g"])
    _, mean, cv = _reference_u(calm.lss, calm.validation.X, calm.validation.y)
    y, g = calm.validation.y, np.asarray(calm.validation.X["g"])
    band, by_x, by_g = body["tables"]
    assert [t["by"] for t in body["tables"]] == ["band", "input", "input"]
    assert sum(band["actual"]) == pytest.approx(y.sum())
    assert sum(band["expected"]) == pytest.approx(mean.sum())
    assert body["overall"]["ratio"] == pytest.approx(y.sum() / mean.sum(), rel=1e-12)
    for level, actual, expected, se in zip(
        by_g["levels"], by_g["actual"], by_g["expected"], by_g["ratio_se"], strict=True
    ):
        rows = g == level
        assert actual == pytest.approx(y[rows].sum()) and expected == pytest.approx(
            mean[rows].sum()
        )
        assert se == pytest.approx(
            np.sqrt(np.sum((mean[rows] * cv[rows]) ** 2)) / mean[rows].sum(), rel=1e-9
        )


@pytest.mark.parametrize(
    ("name", "sides"), [("calm", set()), ("wrong", {-1}), ("wrong_mean", {-1, 1})]
)
def test_the_ae_flag_counts_the_intervals_that_exclude_one(name, sides, request):
    """``outside`` counts the intervals that leave out 1, on either side: those of the groups
    whose score on SciPy's gamma is above the split's simulated ``z``. Each interval reaches
    below its ratio as far as the gamma's ``z`` quantile lies above 1, and above it as far as
    the other quantile lies below 1.

    WRONG_MEAN's group b lies above its interval and group a below, so A/E flags; CALM leaves
    none out, and WRONG one, where its Mean's curve follows a few of its large amounts.
    Mutation check: a count of one side alone fails.
    """
    case = request.getfixturevalue(name)
    body = check_body("check_ae", case.lss, case.validation, inputs=["x", "g"])
    z = body["z"]
    assert body["level_source"] == "simulated"
    found = []
    for table in body["tables"]:
        for ratio, se, lower, upper in zip(
            table["ratio"], table["ratio_se"], table["lower"], table["upper"], strict=True
        ):
            low, high = (
                _gamma_ratio(se).ppf(special.ndtr(-z)),
                _gamma_ratio(se).isf(special.ndtr(-z)),
            )
            assert lower == pytest.approx(max(0.0, ratio - (high - 1.0)), rel=1e-9)
            assert upper == pytest.approx(ratio + (1.0 - low), rel=1e-9)
            if _ae_scores(ratio, se) > z:
                found.append(1 if ratio > 1.0 else -1)
    assert set(found) == sides
    assert body["outside"] == len(found) and body["flagged"] == bool(found)
    assert body["cells"] == sum(len(t["ratio_se"]) for t in body["tables"])


#: One group of 400 rows, and 60 groups of two.
_TINY_GROUPS = np.repeat(["big", *(f"t{i:02d}" for i in range(60))], [400] + [2] * 60)


def _planted_miss(family, predictors, draw, size) -> tuple[SuperLSS, EvaluationDataset]:
    """A fit to ``draw``'s outcomes over ``_TINY_GROUPS``, and as many held out, the big
    group's scaled until their total is ``size`` times its predicted one."""
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"g": _TINY_GROUPS})
    lss = SuperLSS(family, *predictors).fit(X, draw(rng), lambdas={"mean:g#wiggle": 1e3})
    y, big = draw(rng), _TINY_GROUPS == "big"
    y[big] *= size * lss.predict(X)[big].sum() / y[big].sum()
    return lss, _validation(X, y)


def _groups_outside(body: dict[str, Any], name: str) -> list[str]:
    (table,) = [table for table in body["tables"] if table["covariate"] == name]
    edges = zip(table["levels"], table["lower"], table["upper"], strict=True)
    return [level for level, lower, upper in edges if lower > 1.0 or upper < 1.0]


def test_a_big_group_that_misses_is_flagged_beside_many_tiny_ones():
    """A group of 400 gamma outcomes whose total is 22% below its predicted one, beside 60
    groups of two, whose ratios are very skewed: it is the one group outside its interval, and
    no interval reaches below zero. Mutation check: scoring each group by ``|ratio - 1| /
    ratio_se`` lets the groups of two set ``z`` at 6.0, where the 400 rows score 4.4."""
    family = GammaLS()
    lss, held = _planted_miss(
        family,
        (family.mean(re("g")), family.scale()),
        lambda rng: rng.gamma(1.0, 100.0, len(_TINY_GROUPS)),
        0.78,
    )
    body = check_body("check_ae", lss, held, inputs=["g"])
    assert body["level_source"] == "simulated" and _groups_outside(body, "g") == ["big"]
    assert all(lower >= 0.0 for table in body["tables"] for lower in table["lower"])


def test_groups_with_no_outcome_at_all_leave_a_big_groups_miss_flagged():
    """Tweedie outcomes, about three in four of them zero: every replicate has a group of two
    whose total is zero, whose lower tail on the gamma is far past any other's. Read at the
    chance of that zero, it sets no ``z``: the group of 400 at half its predicted total is the
    one group outside its interval. Mutation check: without that floor ``z`` is 21, and nothing
    is outside."""
    family = TweedieLSS()

    def draw(rng):
        count = rng.poisson(0.3, len(_TINY_GROUPS))
        return np.where(count > 0, rng.gamma(np.maximum(count, 1), 100.0), 0.0)

    predictors = (family.mu(re("g")), family.phi(), family.p())
    lss, held = _planted_miss(family, predictors, draw, 0.5)
    replicates = checks._scored_replicates(lss, held, inputs=["g"])
    assert np.all(np.any(replicates.totals["g"] == 0.0, axis=1))
    body = check_body("check_ae", lss, held, inputs=["g"])
    assert body["level_source"] == "simulated" and _groups_outside(body, "g") == ["big"]


@pytest.mark.parametrize("log_zero", [-np.inf, -3.0, np.nan], ids=["no-zero", "zero", "normal"])
@pytest.mark.parametrize("z", [0.5, 2.0, 5.0, 45.0])
def test_an_ae_interval_leaves_out_one_exactly_where_its_score_is_above_z(z, log_zero):
    """Groups of every spread, from a gamma of shape 0.0025 to one of 1e16, at a ratio of zero
    and just inside and past each edge: the interval leaves out 1 exactly where the score is
    above ``z``, holds its own ratio, and goes below zero only where the ratio is read as a
    normal, as a total that may be negative is. A group with no spread, or none finite, has
    none. Mutation check: edges taken from the normal fail at every spread above 0.01."""
    se = np.array([20.0, 4.0, 1.0, 0.3, 0.1, 1e-2, 1e-4, 1e-6, 1e-8, 0.0, np.nan, np.inf])
    read = np.isfinite(se) & (se > 0.0)
    zero = np.full(se.shape, log_zero)
    lower, upper = checks._ae_interval(np.ones(se.shape), se, zero, z)
    # At a ratio of 1 the interval's reach each side is the other edge's distance from 1.
    edges = np.where(read, 2.0 - upper, 1.0), np.where(read, 2.0 - lower, 1.0)
    steps = [1.0 + (edge - 1.0) * by for edge in edges for by in (0.9, 1.1)]
    for ratio in (np.zeros(se.shape), np.ones(se.shape), *(np.maximum(r, 0.0) for r in steps)):
        lower, upper = checks._ae_interval(ratio, se, zero, z)
        scores = checks._ae_scores(ratio[read], se[read], zero[read])
        assert np.all(np.isfinite(scores))
        outside = (lower > 1.0) | (upper < 1.0)
        np.testing.assert_array_equal(outside[read], scores > z)
        assert np.all((lower <= ratio)[read] & (ratio <= upper)[read])
        assert np.isnan(log_zero) or np.all(lower[read] >= 0.0)
        assert np.all(np.isnan(lower[~read])) and np.all(np.isnan(upper[~read]))


def test_an_ae_interval_of_little_spread_is_the_normals():
    """As a group's ``ratio_se`` falls its interval becomes ``ratio -/+ z ratio_se``: the
    gamma's skewness, ``2 ratio_se``, moves each edge by a share of at most about ``z ratio_se /
    3`` of its reach. Mutation check: a gamma of shape ``1 / ratio_se`` fails."""
    se = np.array([1e-3, 1e-4, 1e-6, 1e-9])
    ratio, z = 1.0 + np.array([6.0, -6.0, 2.0, 0.0]) * se, 4.0
    lower, upper = checks._ae_interval(ratio, se, np.full(4, -np.inf), z)
    for reach in (ratio - lower, upper - ratio):
        assert np.all(np.abs(reach / (z * se) - 1.0) <= 0.5 * z * se + 1e-6)
    assert [*((lower > 1.0) | (upper < 1.0))] == [True, True, False, False]


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("mean", [1.0, 100.0])
def test_an_ae_interval_of_outcomes_that_can_be_negative_is_symmetric(mean):
    """Pins ``ratio -/+ z ratio_se`` for a Gaussian's groups, whose totals can be negative and
    are not skewed, also where the chance of a negative outcome underflows to zero."""
    family = GaussianLS()
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"x": np.zeros(80)})
    lss = SuperLSS(family, family.location(), family.scale()).fit(X, rng.normal(mean, 2.0, 80))
    body = check_body("check_ae", lss, _validation(X, rng.normal(mean, 2.0, 80)), inputs=[])
    (table,) = body["tables"]
    assert body["z"] * table["ratio_se"][0] > 0.0
    reach = body["z"] * table["ratio_se"][0]
    assert table["lower"][0] == pytest.approx(table["ratio"][0] - reach, rel=1e-12)
    assert table["upper"][0] == pytest.approx(table["ratio"][0] + reach, rel=1e-12)


def test_a_wrong_family_is_flagged_on_distribution_and_calibration(wrong):
    flags = {
        r: check_body(r, wrong.lss, wrong.validation, inputs=["x", "g"])["flagged"]
        for r in CHECK_REPORTS
    }
    assert flags["check_qq"] and flags["check_pit"] and flags["check_calibration"]


def test_a_band_that_lets_everything_in_flags_nothing(wrong, monkeypatch):
    """Mutation check: the Q-Q flag is read from the band, not from the residuals alone."""

    def open_band(n, alpha=0.05):
        return UniformBand(
            lower=np.zeros(n),
            upper=np.ones(n),
            median=np.full(n, 0.5),
            local_level=0.05,
            alpha=0.05,
        )

    assert check_body("check_qq", wrong.lss, wrong.validation, inputs=[])["flagged"]
    monkeypatch.setattr(checks, "equal_local_levels_band", open_band)
    monkeypatch.setattr(checks, "band_at_level", lambda n, local_level, alpha=0.05: open_band(n))
    body = check_body("check_qq", wrong.lss, wrong.validation, inputs=[])
    assert not body["flagged"]
    # The open band's edges are infinite on the normal scale, and JSON has no infinity.
    assert body["band_lower"][0] is None and body["band_upper"][-1] is None
    json.dumps(body, allow_nan=False)


def _far_misfit(rows: int) -> tuple[Any, EvaluationDataset]:
    """An intercept-only GaussianLS fitted to twenty standard normals, read on ``rows``
    responses of 100: every response lies far above every predicted quantile."""
    family = GaussianLS()
    y = np.random.default_rng(123).normal(size=20)
    lss = SuperLSS(family, family.location(), family.scale()).fit(
        pd.DataFrame({"x": np.zeros(20)}), y
    )
    return lss, _validation(pd.DataFrame({"x": np.zeros(rows)}), np.full(rows, 100.0))


def test_levels_below_float64s_range_still_flag_a_far_misfit():
    """Ten thousand responses of 100 against a fit to twenty normals: at 500 held-out rows per
    fitted row the replicates' Q-Q and quantile calibration levels fall below float64's range.

    Each level is read in logs, and each check leaves its band at exactly the cells and points
    whose log tail is below it. Quantile calibration's tails have the closed form
    ``n log(1 - p)``, since every response exceeds every quantile. Each Q-Q residual lies
    ``(100 - mu) / sigma`` standard deviations up, past the farthest float64 holds, so it is
    drawn there, at ``-Phi^-1(2**-1074)``, and each order statistic's upper tail at it is read to
    60 digits. The band each body draws is the band it counts, and its
    extreme Q-Q edges are finite. Demonstration: at a71b72274 both levels were 0 and neither
    check flagged. Mutation checks: reading Q-Q's or quantile
    calibration's level from the probabilities alone, dropping the continued fraction, or mapping the edges
    to the normal scale through their probabilities, which underflow, each fails it.
    """
    lss, held = _far_misfit(10_000)
    replicates = null_replicates(lss, held, inputs=[])
    least_normal = math.log(np.finfo(np.float64).tiny)
    bodies = {}
    for report in ("check_qq", "check_calibration"):
        body = check_body(report, lss, held, inputs=[], replicates=replicates)
        level = replicates.log_levels[report]
        assert replicates.levels[report] == 0.0 and level < least_normal
        assert body["local_level"] is None and body["log_local_level"] == level
        assert body["flagged"]
        json.dumps(body, allow_nan=False)
        bodies[report] = body

    calibration = bodies["check_calibration"]
    tails = len(held.y) * np.log1p(-np.asarray(QUANTILE_GRID))
    beyond = tails < calibration["log_local_level"]
    shares = np.asarray(calibration["quantiles"]["realised_exceedance"])
    drawn = (shares < np.asarray(calibration["band_lower"])) | (
        shares > np.asarray(calibration["band_upper"])
    )
    np.testing.assert_array_equal(drawn, beyond)
    assert calibration["outside"] == np.count_nonzero(beyond) == 9

    qq = bodies["check_qq"]
    n, level = qq["n"], qq["log_local_level"]
    theta = np.asarray(lss._require_fitted().predict_parameters(held.X), dtype=np.float64)
    assert (100.0 - theta[0, 0]) / theta[0, 1] > 100.0
    far = -special.ndtri(2.0**-1074)
    np.testing.assert_allclose(qq["observed"], far, rtol=1e-12)
    # Order statistic ``n + 1 - m`` leaves upward when ``log 2 + log P(Bin(n, 1 - u) >= m)`` is
    # below the level; the tail falls with ``m``, so past ``m = 100`` every one leaves.
    with mp.workdps(60):
        above = mp.ncdf(-mp.mpf(far))
    tails = np.array([math.log(2.0) + log_beta_tail(m, n + 1 - m, above) for m in range(1, 101)])
    assert tails[-1] < level
    expected = n - 100 + int(np.count_nonzero(tails < level))
    observed = np.asarray(qq["observed"])
    low = np.array([-np.inf if v is None else v for v in qq["band_lower"]])
    high = np.array([np.inf if v is None else v for v in qq["band_upper"]])
    assert qq["outside"] == expected
    # Each point sent is outside its drawn band exactly when it is counted outside.
    m = n - np.asarray(qq["index"])
    leaves = (m > 100) | (tails[np.minimum(m, 100) - 1] < level)
    np.testing.assert_array_equal((observed < low) | (observed > high), leaves)
    # No edge is infinite. The extreme order statistics, ``Beta(1, n)`` and ``Beta(n, 1)``, have
    # edges at ``x = 1 - (1 - p / 2)^(1 / n)`` from either end, ``p / (2 n)`` to float64 here.
    edge = -special.ndtri_exp(level - math.log(2.0 * n))
    assert np.all(np.isfinite(low)) and np.all(np.isfinite(high))
    assert low[0] == pytest.approx(-edge, rel=1e-12) and high[-1] == pytest.approx(edge, rel=1e-12)


def test_a_pit_level_below_float64s_range_is_read_and_drawn_in_logs():
    """Barnard's rule reads PIT's level from its statistics' logs once five replicates' levels
    underflow to 0, and the body draws its band at that log cut.

    The band's counts are the least ``k`` with ``log P(X <= k) >= cut`` and the least with
    ``log P(X > k) < cut``, each tail read to 60 digits, for twenty thousand rows of 100, every
    one in the last bin. Mutation checks: reading the level from the probabilities alone draws
    the band at 0, which holds every count; comparing SciPy's tails with ``exp(cut)`` does the
    same.
    """
    rng = np.random.default_rng(3)
    logs = np.r_[-rng.uniform(800.0, 3000.0, 5), np.log(rng.uniform(1e-30, 1.0, 94))]
    probabilities = np.exp(logs)
    scores = checks._Scores(
        quantiles=special.ndtri(np.sort(rng.uniform(size=(99, 30)), axis=1)),
        statistics={"check_pit": probabilities, "check_calibration": None, "check_ae": None},
        counts=np.zeros((99, 20), dtype=np.int64),
        totals={},
        log_statistics={"check_pit": logs, "check_calibration": None},
    )
    levels, log_levels, refused = scores.levels()
    assert levels["check_pit"] == 0.0 and not refused
    assert log_levels == {"check_pit": np.sort(logs)[4]}

    lss, held = _far_misfit(20_000)
    cut = -900.0
    replicates = checks.NullReplicates(
        levels={"check_pit": 0.0}, n_draws=99, seed=42, log_levels={"check_pit": cut}
    )
    body = check_body("check_pit", lss, held, inputs=[], replicates=replicates)
    assert body["local_level"] is None and body["log_local_level"] == cut
    trials, share = len(held.y), mp.mpf(1) / 20
    lower, upper = int(body["band_lower"]), int(body["band_upper"])

    def at_most(k):
        return log_beta_tail(trials - k, k + 1, 1 - share)

    def above(k):
        return log_beta_tail(k + 1, trials - k, share)

    assert at_most(lower) >= cut > at_most(lower - 1)
    assert above(upper) < cut <= above(upper - 1)
    counts = np.asarray(body["counts"])
    assert body["outside"] == np.count_nonzero((counts < lower) | (counts > upper)) == 20


def test_a_law_without_finite_variance_has_no_ae_interval(heavy_gpd):
    # GeneralizedParetoLSS(shape_lower=0.55): every fitted shape is above 1/2.
    ae = check_body("check_ae", heavy_gpd.lss, heavy_gpd.validation, inputs=["x"])
    assert ae == {
        "available": False,
        "flagged": False,
        "outside": 0,
        "cells": 0,
        "reason": "The predicted distribution has no finite variance at these parameters, "
        "so actual over expected has no interval.",
    }
    replicates = null_replicates(heavy_gpd.lss, heavy_gpd.validation, inputs=["x"])
    assert replicates.levels["check_ae"] is None
    for report in ("check_qq", "check_pit", "check_calibration"):
        body = check_body(
            report, heavy_gpd.lss, heavy_gpd.validation, inputs=["x"], replicates=replicates
        )
        assert body["available"] and body["level_source"] == "simulated"
        assert body["n_draws"] == 99 and body["local_level"] == replicates.levels[report]


def test_integer_category_labels_are_grouped_by_level():
    """A categorical input labelled 0 and 1 is grouped by level, as string labels are: the two
    groups, one held out at half its prediction and one at about five and a half times it, are
    each outside, with the same tables either way. Mutation check: grouping the raw integer
    column cuts it into numeric ranges, merges both levels and finds none outside."""
    family = GaussianLS()
    g = np.repeat([0, 1], [360, 40])
    y = 10.0 + np.random.default_rng(123).normal(size=400)
    held_g = np.repeat([0, 1], [180, 20])
    held_y = np.where(held_g == 0, 5.0, 55.0)
    bodies = []
    for labels in (g, g.astype(str)):
        held_labels = held_g if labels.dtype.kind == "i" else held_g.astype(str)
        lss = SuperLSS(family, family.location(cat("g")), family.scale()).fit(
            pd.DataFrame({"g": labels}), y
        )
        held = _validation(pd.DataFrame({"g": held_labels}), held_y)
        bodies.append(check_body("check_ae", lss, held, inputs=["g"]))
    integer, string = bodies
    tables = {table["covariate"]: table for table in integer["tables"]}
    assert tables["g"]["levels"] == ["0", "1"]
    assert np.all(
        (np.asarray(tables["g"]["lower"]) > 1.0) | (np.asarray(tables["g"]["upper"]) < 1.0)
    )
    assert integer["flagged"] and integer["outside"] == string["outside"]
    assert [t["levels"] for t in integer["tables"]] == [t["levels"] for t in string["tables"]]


def test_text_backed_numbers_are_grouped_as_numbers():
    """A numeric input held as text is fitted as the same numbers, so actual over expected cuts
    it into the same ranges: groups held out below and above their prediction on either side of
    zero are flagged alike in both forms. Mutation check: grouping the text column by its dtype
    makes each of its 200 values a group of one and flags none."""
    family = GaussianLS()
    x = np.linspace(-1.0, 1.0, 400)
    y = 10.0 + np.random.default_rng(123).normal(size=400)
    lss = SuperLSS(family, family.location(), family.scale(s("x", k=5))).fit(
        pd.DataFrame({"x": x}), y, lambdas={"scale:x#wiggle": 1.0}
    )
    held_x = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 200)})
    held_y = lss.predict(held_x) + np.where(held_x["x"] < 0.0, -0.8, 0.8)
    numbers = check_body("check_ae", lss, _validation(held_x, held_y), inputs=["x"])
    text = check_body("check_ae", lss, _validation(held_x.astype(str), held_y), inputs=["x"])
    assert numbers["flagged"] and numbers["outside"] > 0
    assert text["outside"] == numbers["outside"] and text["cells"] == numbers["cells"]
    assert text["tables"] == numbers["tables"]


def test_a_value_in_a_row_the_split_ignores_is_never_read_as_a_number():
    """A zero-weight row holds text in a numeric input. Actual over expected reads only the rows
    the split keeps, as the other three checks and the replicates do, so every check answers as
    on the kept rows alone. Mutation check: converting the whole column raises ``ValueError``
    on the text."""
    family = GaussianLS()
    x = np.linspace(-1.0, 1.0, 100)
    y = 10.0 + np.random.default_rng(123).normal(size=100)
    lss = SuperLSS(family, family.location(s("x", k=5)), family.scale()).fit(
        pd.DataFrame({"x": x}), y, lambdas={"location:x#wiggle": 1.0}
    )
    held = _validation(
        pd.DataFrame({"x": [0, 0.5, "unused"]}), np.full(3, 10.0), np.array([1.0, 1.0, 0.0])
    )
    kept = _validation(pd.DataFrame({"x": [0.0, 0.5]}), np.full(2, 10.0))
    for report in CHECK_REPORTS:
        body = check_body(report, lss, held, inputs=["x"])
        assert body["available"] and body == check_body(report, lss, kept, inputs=["x"]), report


def test_any_label_the_fit_accepts_is_grouped():
    """A categorical input fitted with ``unseen="base"`` accepts a missing label on new rows, so
    actual over expected groups those rows by themselves, as it does any label the fit has not
    seen, and answers as the other three checks do. The missing group comes after every label,
    whose order is its own, and stays apart from a fitted level spelled like it. Labels of types
    with no common order are ordered by their text. Mutation checks: grouping the labels as given
    raises ``ValueError`` on the missing one, grouping them under the missing group's text merges
    it with that level, and sorting labels of no common order raises ``TypeError``."""
    family = GaussianLS()
    y = 10.0 + np.random.default_rng(123).normal(size=100)
    for labels, held, levels in (
        (np.tile(["a", "b"], 50), ["a", pd.NA, "b"], ["a", "b", "(missing)"]),
        (np.tile([2, 10], 50), [2, pd.NA, 10], ["2", "10", "(missing)"]),
        (
            np.tile(["a", "b"], 50),
            [1, pd.Timestamp("2020-01-01"), pd.NA],
            ["1", "2020-01-01 00:00:00", "(missing)"],
        ),
    ):
        lss = SuperLSS(family, family.location(cat("g", unseen="base")), family.scale()).fit(
            pd.DataFrame({"g": labels}), y
        )
        split = _validation(pd.DataFrame({"g": pd.Series(held, dtype=object)}), np.full(3, 10.0))
        bodies = {report: check_body(report, lss, split, inputs=["g"]) for report in CHECK_REPORTS}
        assert all(body["available"] for body in bodies.values()), bodies
        tables = {table["covariate"]: table for table in bodies["check_ae"]["tables"]}
        assert tables["g"]["levels"] == levels
    lss = SuperLSS(family, family.location(cat("g", unseen="base")), family.scale()).fit(
        pd.DataFrame({"g": np.tile(["a", "(missing)"], 50)}), y
    )
    held = pd.DataFrame({"g": pd.Series([pd.NA, "(missing)"] * 2, dtype=object)})
    body = check_body("check_ae", lss, _validation(held, np.array([5.0, 15.0] * 2)), inputs=["g"])
    (table,) = [table for table in body["tables"] if table["covariate"] == "g"]
    assert table["levels"] == ["(missing)", "(missing)"]
    assert table["actual"] == [30.0, 10.0]


def test_each_rows_variance_is_simulated_once_for_every_table(monkeypatch):
    """A two-piece normal has a quantile function but no closed-form variance, so actual over
    expected simulates each row's predictive variance. Every table reads the same rows at the
    same seed, so the body draws them once for its band table and its two input tables, and each
    table's interval is the library's own. Mutation check: drawing per table draws three times."""
    family = TwoPieceNormalLSS()
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 300), "g": rng.choice(GROUPS, 300)})
    y = rng.normal(size=300)
    lss = SuperLSS(
        family, family.location(s("x", k=5), cat("g")), family.scale(), family.skew()
    ).fit(X.iloc[:200], y[:200], lambdas={"location:x#wiggle": LAMBDA})
    held = EvaluationDataset(
        name="train", label="Train", X=X.iloc[200:].reset_index(drop=True), y=y[200:]
    )
    drawn = []
    library = calibration._predictive_variance

    def counted(*args, **kwargs):
        drawn.append(args[2])
        return library(*args, **kwargs)

    monkeypatch.setattr(calibration, "_predictive_variance", counted)
    body = check_body("check_ae", lss, held, inputs=["x", "g"])
    assert body["available"] and [t["covariate"] for t in body["tables"]] == [
        "predicted Mean",
        "x",
        "g",
    ]
    assert drawn == [200]
    for table in body["tables"][1:]:
        name = table["covariate"]
        alone = lss.actual_expected(held.X, held.y, name, n_bins=10, seed=CHECK_SEED)
        assert table["ratio_se"] == alone.to_json()["ratio_se"]


def test_an_infinite_predicted_mean_has_no_expected_total():
    """An intercept-only Lomax fit whose shape is below one predicts an infinite Mean on every
    row, so actual over expected has no expected total: it answers unavailable with the page's
    sentence. Mutation check: without that answer, binning the infinite means raises
    ``ValueError`` and the report fails."""
    family = LomaxLSS()
    y = np.random.default_rng(123).pareto(0.65, 240)
    X = pd.DataFrame({"x": np.zeros(240)})
    predictors = [bind_predictor(family, parameter.name) for parameter in family.parameters]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lss = SuperLSS(family, *predictors).fit(X.iloc[:200], y[:200])
    held = _validation(X.iloc[200:].reset_index(drop=True), y[200:])
    assert check_body("check_ae", lss, held, inputs=[]) == {
        "available": False,
        "reason": "The predicted distribution has no finite Mean at these parameters, "
        "so actual over expected has no expected total.",
        "flagged": False,
        "outside": 0,
        "cells": 0,
    }


def test_a_total_too_large_to_represent_has_no_ratio():
    """Four held-out responses of 1e308 are each finite, but their total is not, so actual over
    expected has no ratio and answers unavailable with the page's sentence, as it does when a
    weight takes one row's own term past the range, or when one such response over a Mean below
    one gives a finite total but no finite ratio. Mutation check: without that answer the body
    reads its null total as available, the weighted row raises ``ValueError``, and the single row
    is available with nothing outside."""
    family = GaussianLS()
    y = np.random.default_rng(123).normal(size=30)
    lss = SuperLSS(family, family.location(), family.scale()).fit(
        pd.DataFrame({"x": np.zeros(30)}), y
    )
    X, held = pd.DataFrame({"x": np.zeros(4)}), np.full(4, 1e308)
    weighted = SuperLSS(
        family, family.location(), family.scale(), weight_semantics="frequency"
    ).fit(pd.DataFrame({"x": np.zeros(40)}), 10.0 + np.random.default_rng(123).normal(size=40))
    unavailable = {
        "available": False,
        "reason": "A group's actual over expected, or one of its totals, is too large to "
        "represent. Rescale the response and refit.",
        "flagged": False,
        "outside": 0,
        "cells": 0,
    }
    assert check_body("check_ae", lss, _validation(X, held), inputs=[]) == unavailable
    # A weight of two takes one row's own term past the range before any total is summed.
    doubled = _validation(X, held, sample_weight=np.array([2.0, 1.0, 1.0, 1.0]))
    assert check_body("check_ae", weighted, doubled, inputs=[]) == unavailable
    single = _validation(X.iloc[:1], held[:1])
    assert check_body("check_ae", lss, single, inputs=[]) == unavailable


def test_a_family_without_a_predicted_variance_offers_no_ae():
    """A count family with neither variance nor quantile hides actual-expected in the editor.

    When requested directly via the body or widget lane, ``check_ae`` reports unavailable
    instead of crashing. Mutation check: omitting the capability guard in ``_unsupported``
    causes the variance fallback to raise ``NotImplementedError``.
    """

    class CountsWithoutAVariance(NegativeBinomialLS):
        quantile = variance = None

    family = CountsWithoutAVariance()
    X = pd.DataFrame({"x": np.arange(100.0)})
    y = np.random.default_rng(123).negative_binomial(2, 0.3, 100).astype(np.float64)
    lss = SuperLSS(family, family.mean(), family.theta()).fit(X.iloc[:80], y[:80])
    held = X.iloc[80:].reset_index(drop=True)
    unavailable = {
        "available": False,
        "reason": "This model's family has no predicted variance, "
        "so actual over expected has no interval.",
        "flagged": False,
        "outside": 0,
        "cells": 0,
    }
    mean_cards = ["check_mean", "check_exceedance", "check_compare"]
    assert offered_checks(lss) == mean_cards
    assert check_body("check_ae", lss, _validation(held, y[80:]), inputs=[]) == unavailable
    session = EditorSession.from_model(
        lss, train_data=(X.iloc[:80], y[:80]), validation_data=(held, y[80:])
    )
    try:
        widget = session.widget()
        assert widget._state()["checks"] == mean_cards
        assert _ask(widget, "check_ae")["models"]["edited"] == unavailable
    finally:
        _close_widgets(session)


def test_a_count_model_opens_every_check():
    """A fitted ``NegativeBinomialLS`` enables all eleven editor checks and matches Python payloads.

    Verifies that all seven distribution-based checks produce valid JSON agreeing with
    direct Python calls, and that simulated replicates with far-tail counts score identically
    to observed splits.
    """
    rng = np.random.default_rng(SEED)
    n = 900
    X = pd.DataFrame(
        {"x": rng.uniform(size=n), "z": rng.uniform(size=n), "g": rng.choice(GROUPS, n)}
    )
    mean = np.exp(0.8 * X["x"] - 0.5)
    y = rng.negative_binomial(1.5, 1.5 / (1.5 + mean)).astype(np.float64)
    family = NegativeBinomialLS()
    lss = SuperLSS(family, family.mean("x", "z", cat("g")), family.theta()).fit(X[:500], y[:500])
    held, observed = X[500:].reset_index(drop=True), y[500:]
    split, inputs = _validation(held, observed), ["x", "z", "g"]
    assert offered_checks(lss) == [*CHECK_REPORTS, *GRAPH_ARGUMENTS]
    picked = {**dict.fromkeys(SIMULATED_REPORTS, ()), "check_residual_map": ("x", "z")}
    picked["check_worm"] = ("g",)
    levels = null_replicates(lss, split, inputs=inputs)
    body = {
        report: check_body(
            report, lss, split, inputs=inputs, graph_inputs=columns, replicates=levels
        )
        for report, columns in picked.items()
    }
    assert len(body) == 7
    for report, answer in body.items():
        assert answer["available"], (report, answer)
        json.dumps(answer, allow_nan=False)

    own = compute_residuals(lss._require_fitted(), held, observed, seed=CHECK_SEED)
    predicted = lss.predict(held)
    assert body["check_ae"]["overall"]["ratio"] == pytest.approx(observed.sum() / predicted.sum())
    pit = np.histogram(own.pit, bins=checks.PIT_BINS, range=(0.0, 1.0))[0]
    assert body["check_pit"]["counts"] == pit.tolist()
    by_group = next(p for p in body["check_residuals"]["panels"] if p["name"] == "g")
    first = own.quantile[held["g"].to_numpy() == by_group["levels"][0]]
    assert by_group["mean"][0] == pytest.approx(first.mean(), rel=1e-12)
    at_median = body["check_calibration"]["quantiles"]["p"].index(0.5)
    passed = body["check_calibration"]["quantiles"]["realised_exceedance"][at_median]
    assert passed == np.mean(own.pit > 0.5)
    assert np.sum(body["check_residual_map"]["count"]) == len(held)
    assert body["check_worm"]["panels"][0]["n"] == len(first)
    ends = body["check_qq"]["observed"][0], body["check_qq"]["observed"][-1]
    assert ends == (own.quantile.min(), own.quantile.max())

    observed[:40] = 60.0
    scored = checks._scored_replicates(lss, split, inputs=inputs, responses=observed[None, :])
    own = compute_residuals(lss._require_fitted(), held, observed, seed=CHECK_SEED)
    np.testing.assert_array_equal(scored.occurrences[0], own.quantile)


@pytest.mark.parametrize(
    ("name", "source"), [("train", "retained_fit_data"), ("validation", "supplied")]
)
def test_a_zero_expected_total_has_no_overall_ratio(name, source):
    """An intercept-only Gaussian fit to alternating -1 and +1: its Mean is 0 on every row.

    Actual over expected of the whole split is then undefined, NaN as the library's grouped
    ratios are, which the body sends as ``null``; the card still answers, on the rows the
    model was fitted on and on a held-out split.
    """
    family = GaussianLS()
    X = pd.DataFrame({"x": np.arange(40.0)})
    y = np.tile([-1.0, 1.0], 20)
    lss = SuperLSS(family, family.location(), family.scale()).fit(X, y)
    split = EvaluationDataset(name=name, label=name.title(), X=X, y=y, source=source)
    body = check_body("check_ae", lss, split, inputs=["x"])
    assert body["available"] and body["overall"]["expected"] == 0.0
    assert body["overall"]["ratio"] is None
    json.dumps(body, allow_nan=False)


def test_an_error_that_is_not_about_variance_still_raises(calm, monkeypatch):
    """Mutation check: only the finite-variance refusal becomes a reason; other faults raise."""

    def broken(*args, **kwargs):
        raise ValueError("covariate must give one value per row of X")

    monkeypatch.setattr(checks, "_actual_expected", broken)
    with pytest.raises(ValueError, match="one value per row"):
        check_body("check_ae", calm.lss, calm.validation, inputs=[])


def test_a_cell_without_spread_is_read_by_neither_the_count_nor_the_replicates(calm, monkeypatch):
    """A cell whose ratio has a standard error of zero, at a ratio of 3: the body neither counts
    it nor draws its interval, and the replicates' maximum skips it alike. Mutation check:
    counting every cell with a finite SE in the body counts it, and flags it outside.
    """
    library = checks._actual_expected

    def spreadless(*args, **kwargs):
        table = library(*args, **kwargs)
        if kwargs["name"] != "g":
            return table
        ratio, se = table.ratio.copy(), table.ratio_se.copy()
        ratio[0], se[0] = 3.0, 0.0
        return dataclasses.replace(table, ratio=ratio, ratio_se=se)

    monkeypatch.setattr(checks, "_actual_expected", spreadless)
    body = check_body("check_ae", calm.lss, calm.validation, inputs=["x", "g"])
    by_g = body["tables"][2]
    assert by_g["ratio"][0] == 3.0 and by_g["lower"][0] is None and by_g["upper"][0] is None
    assert body["cells"] == sum(len(t["ratio_se"]) for t in body["tables"]) - 1
    assert body["outside"] == 0 and body["flagged"] is False
    own = np.asarray(calm.validation.y, dtype=np.float64)
    scored = checks._scored_replicates(
        calm.lss, calm.validation, inputs=["x", "g"], responses=own[None, :]
    )
    assert scored.statistics["check_ae"][0] == pytest.approx(_ae_statistic(body), rel=1e-12)


def test_a_split_of_five_rows_draws_every_check(calm):
    five = dataclasses.replace(
        calm.validation, X=calm.validation.X.iloc[:5], y=calm.validation.y[:5]
    )
    bodies = {r: check_body(r, calm.lss, five, inputs=["x", "g"]) for r in CHECK_REPORTS}
    assert all(body["level_source"] == "simulated" for body in bodies.values())
    assert bodies["check_qq"]["n"] == 5 and sum(bodies["check_pit"]["counts"]) == 5
    assert all(len(t["ratio"]) <= 5 for t in bodies["check_ae"]["tables"])
    json.dumps(bodies, allow_nan=False)


def test_frequency_weights_read_as_repeated_rows(calm_frequency):
    # The same fit; a split with integer weights, and its rows repeated.
    weighted, duplicated = calm_frequency
    a = check_body("check_pit", weighted.lss, weighted.validation, inputs=[])
    b = check_body("check_pit", duplicated.lss, duplicated.validation, inputs=[])
    assert a["counts"] == b["counts"] and a["n_rows"] == b["n_rows"]
    qq_a = check_body("check_qq", weighted.lss, weighted.validation, inputs=[])
    qq_b = check_body("check_qq", duplicated.lss, duplicated.validation, inputs=[])
    assert qq_a["n"] == qq_b["n"] == int(np.sum(weighted.validation.sample_weight))


def test_frequency_weights_and_repeated_rows_give_the_same_levels_and_flags(calm_frequency):
    """Each occurrence of a weighted row is simulated as a repeated row is.

    Actual over expected keeps the library's cells, the ones its card shows. A categorical
    input's cells are its levels in both splits, and each level's replicate totals are the
    same. The band table of the predicted Mean is left out: its equal-count cells are cut over
    physical rows, so a weighted split and its repeated rows fall into different cells. Mutation
    check: one response per weighted row instead of one per occurrence fails it.
    """
    weighted, duplicated = calm_frequency
    for report in ("check_qq", "check_pit", "check_calibration"):
        a = check_body(report, weighted.lss, weighted.validation, inputs=[])
        b = check_body(report, duplicated.lss, duplicated.validation, inputs=[])
        assert a["level_source"] == b["level_source"] == "simulated"
        assert a["local_level"] == pytest.approx(b["local_level"], rel=1e-9)
        assert (a["outside"], a["flagged"]) == (b["outside"], b["flagged"])
    totals = [
        checks._scored_replicates(case.lss, case.validation, inputs=["g"]).totals["g"]
        for case in (weighted, duplicated)
    ]
    assert totals[0].shape == (99, len(GROUPS))
    np.testing.assert_array_equal(*totals)


_UNSIMULATED_ROWS = (
    "The band treats the fitted parameters as exact, because these rows could not be simulated."
)


def test_rows_no_replicate_can_draw_keep_the_known_level_and_say_so(calm, monkeypatch):
    """A draw outside the links' domain leaves the rows no law for a replicate to draw from.

    The draw scales every coefficient a millionfold, so the log links overflow. Mutation check:
    naming the fit's uncertainty, as a refused draw does, fails it.
    """
    fitted = calm.lss._require_fitted()

    def beyond(model, n_draws, *, covariance, seed):
        beta = np.tile(fitted.prediction_coefficients * 1e6, (n_draws, 1))
        names = tuple(fitted.layout.coefficient_names)
        return PosteriorDraws(beta, covariance_kind="fixed", seed=seed, coefficient_names=names)

    monkeypatch.setattr(checks, "posterior_draws", beyond)
    replicates = null_replicates(calm.lss, calm.validation, inputs=["x", "g"])
    assert (replicates.n_draws, replicates.note) == (0, _UNSIMULATED_ROWS)
    for report in CHECK_REPORTS:
        body = check_body(report, calm.lss, calm.validation, inputs=["x", "g"])
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            "known",
            0,
            _UNSIMULATED_ROWS,
        )


#: The residual sampler's cap: the Q-Q plot and the PIT histogram read at most this many.
_OCCURRENCE_CAP = 100_000


def test_a_split_beyond_the_occurrence_cap_draws_the_sample_the_checks_read(calm_frequency):
    """A hundred million occurrences: the replicates draw the 100,000 the Q-Q plot and PIT
    histogram read, as the library selects them, and never hold an index of every occurrence.

    The split's own responses at that sample, scored as a replicate, give the PIT histogram
    bin by bin. Quantile calibration of the response and actual over expected read every
    occurrence, which no replicate draws, so they keep the known level and say why. The
    sample spans 98 blocks of 1,024 given responses, the last ragged. Mutation checks:
    expanding every occurrence before taking the sample allocates an 800 MB index and breaks
    the envelope; scoring only the first block, or dropping the ragged last one, fails the PIT
    histogram.
    """
    weighted, _ = calm_frequency
    counts = weighted.validation.sample_weight * 250_000
    split = dataclasses.replace(weighted.validation, sample_weight=counts)
    assert np.sum(counts) > 9.0e7
    tracemalloc.start()
    try:
        replicates = null_replicates(weighted.lss, split, inputs=["x", "g"], n_draws=19)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # An index of every occurrence alone is 8 bytes each, 800 MB.
    assert peak < 200e6
    bodies = {
        r: check_body(r, weighted.lss, split, inputs=["x", "g"], replicates=replicates)
        for r in CHECK_REPORTS
    }
    for report in ("check_qq", "check_pit"):
        body = bodies[report]
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            "simulated",
            19,
            None,
        )
    for report in ("check_calibration", "check_ae"):
        body = bodies[report]
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            "known",
            0,
            _UNSIMULATED_ROWS,
        )
    fitted = weighted.lss._require_fitted()
    residuals = compute_residuals(fitted, split.X, split.y, sample_weight=counts, seed=42)
    sample = replication_sample(residuals, seed=42)
    own = np.asarray(split.y, dtype=np.float64)[sample]
    scored = checks._scored_replicates(weighted.lss, split, inputs=[], responses=own[None, :])
    pit = bodies["check_pit"]
    assert pit["n_rows"] == len(own) == _OCCURRENCE_CAP
    assert scored.counts[0].tolist() == pit["counts"]


@pytest.mark.parametrize("name", ["calm", "zeros"])
def test_a_capped_split_scores_the_sample_it_reads_across_blocks(name, request, monkeypatch):
    """Under unit weights beyond the cap, a replicate keeps the transforms of the rows Q-Q and
    PIT read, as the split's own sample selects them, each read from the block that holds it.

    The cap is 50 rows and a block 64, so the sample spans four blocks. The split's own
    responses, scored as a replicate, give its own transforms at the sample, an atom's
    randomised from the stream every row draws. Mutation check: reading each block's columns
    without its start fails it.
    """
    case = request.getfixturevalue(name)
    monkeypatch.setattr(checks, "_SIMULATION_ROWS", 64)
    monkeypatch.setattr(
        checks, "replication_sample", functools.partial(replication_sample, max_rows=50)
    )
    own = np.asarray(case.validation.y, dtype=np.float64)
    scored = checks._scored_replicates(
        case.lss, case.validation, inputs=["x", "g"], responses=own[None, :]
    )
    fitted = case.lss._require_fitted()
    residuals = compute_residuals(fitted, case.validation.X, own, seed=42)
    sample = replication_sample(residuals, max_rows=50, seed=42)
    assert len(sample) == 50 and sample.max() >= 3 * 64
    # The family's distribution function over a block or over every row: equal within rounding.
    np.testing.assert_allclose(
        special.ndtr(scored.quantiles[0]), np.sort(residuals.pit[sample]), rtol=64 * _U
    )


@pytest.mark.pins_behaviour
def test_a_capped_split_holds_the_transforms_of_its_sample_alone(calm, monkeypatch):
    """Pins the memory of 40,000 held-out rows read through a cap of 1,000: the replicates
    keep a ``(99, 1000)`` block of transforms, not one for every row.

    A ``(99, 40000)`` block alone is 32 MB; the envelope allows the split's own arrays and one
    simulated block's temporaries, about 30 MB measured. Mutation check: keeping every row's
    transforms and then copying the sample's breaks it.
    """
    monkeypatch.setattr(
        checks, "replication_sample", functools.partial(replication_sample, max_rows=1000)
    )
    rng = np.random.default_rng(SEED + 1)
    X, mean, cv = _rows(40_000, rng)
    split = _validation(X, rng.gamma(1.0 / cv**2, mean * cv**2))
    # The first replicates compile their kernels, and the trace would count the compiler.
    null_replicates(calm.lss, split, inputs=["x", "g"])
    tracemalloc.start()
    try:
        replicates = null_replicates(calm.lss, split, inputs=["x", "g"])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert replicates.n_draws == 99 and replicates.levels["check_qq"] is not None
    assert peak < 45e6


def test_a_split_beyond_the_cap_whose_total_overflows_still_simulates_qq_and_pit(
    calm_frequency, monkeypatch
):
    """The review's probe: among 104 million occurrences one response of 1e305 on 750,000 of
    them overflows actual over expected's weighted total.

    Beyond the cap actual over expected keeps the known level, so the replicates build none of
    its tables, and the Q-Q plot and the PIT histogram are simulated. Mutation check: building
    the tables before the cap is tested builds them for the replicates to discard.
    """
    weighted, _ = calm_frequency
    counts = weighted.validation.sample_weight * 250_000
    y = np.array(weighted.validation.y, dtype=np.float64)
    y[np.flatnonzero(counts == 750_000)[0]] = 1e305
    split = dataclasses.replace(weighted.validation, y=y, sample_weight=counts)
    assert np.sum(counts) == 104_000_000
    built = []
    library = checks._actual_expected

    def counted(*args, **kwargs):
        built.append(kwargs["name"])
        return library(*args, **kwargs)

    monkeypatch.setattr(checks, "_actual_expected", counted)
    replicates = null_replicates(weighted.lss, split, inputs=["x", "g"], n_draws=19)
    assert built == []
    for report in ("check_qq", "check_pit"):
        body = check_body(report, weighted.lss, split, inputs=["x", "g"], replicates=replicates)
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            "simulated",
            19,
            None,
        )


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
def test_a_total_the_rows_refuse_leaves_the_other_checks_simulated(calm_frequency):
    """One response of 1e306 on 1,000 occurrences overflows actual over expected's weighted
    total on a split whose occurrences are all simulated.

    That check's replicate preparation stands alone: it has no level, and the Q-Q plot, the PIT
    histogram and quantile calibration are simulated. Mutation check: letting the refusal out
    of the preparation raises it out of all three bodies.
    """
    weighted, _ = calm_frequency
    counts = np.array(weighted.validation.sample_weight, dtype=np.float64)
    y = np.array(weighted.validation.y, dtype=np.float64)
    counts[0], y[0] = 1_000.0, 1e306
    split = dataclasses.replace(weighted.validation, y=y, sample_weight=counts)
    replicates = null_replicates(weighted.lss, split, inputs=["x", "g"])
    assert (replicates.n_draws, replicates.note, replicates.levels["check_ae"]) == (99, None, None)
    for report in ("check_qq", "check_pit", "check_calibration"):
        body = check_body(report, weighted.lss, split, inputs=["x", "g"], replicates=replicates)
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            "simulated",
            99,
            None,
        )


def test_a_level_that_cannot_be_formed_keeps_that_check_alone_at_the_known_level(calm, monkeypatch):
    """An undefined replicate statistic of actual over expected, forced: one NaN among its 99.

    Each check's level is selected on its own, so actual over expected keeps the known level
    and says why, and the Q-Q plot, the PIT histogram and quantile calibration are simulated.
    Mutation check: selecting every level in one step raises the refusal out of all four bodies.
    """
    library = checks._ae_statistics

    def undefined(*args, **kwargs):
        values = np.array(library(*args, **kwargs), dtype=np.float64)
        values[0] = np.nan
        return values

    monkeypatch.setattr(checks, "_ae_statistics", undefined)
    replicates = null_replicates(calm.lss, calm.validation, inputs=["x", "g"])
    assert (replicates.n_draws, replicates.levels["check_ae"]) == (99, None)
    for report in CHECK_REPORTS:
        body = check_body(report, calm.lss, calm.validation, inputs=["x", "g"])
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            ("known", 0, _UNSIMULATED_ROWS) if report == "check_ae" else ("simulated", 99, None)
        )


def test_a_large_split_sends_at_most_800_points_and_flags_on_all():
    z = np.random.default_rng(1).standard_normal(30_000) * 1.02
    body = qq_from_residuals(z)
    k = np.asarray(body["index"])
    assert np.all(np.diff(k) > 0) and k[0] == 0 and k[-1] == 29_999
    assert len(k) <= 800 + 20 + body["outside"]
    assert len(json.dumps(body)) < 200_000 and body["cells"] == 30_000


def test_the_qq_body_keeps_every_point_outside_the_band():
    """Mutation check: every order statistic outside the band is among the points sent."""
    z = np.random.default_rng(2).standard_normal(5_000)
    z[:40] -= 3.0  # forty low points far outside the band
    body = qq_from_residuals(z)
    band = equal_local_levels_band(5_000)
    order = np.sort(z)
    outside = np.flatnonzero(
        (order < special.ndtri(band.lower)) | (order > special.ndtri(band.upper))
    )
    assert body["outside"] == len(outside) >= 40
    assert set(outside.tolist()) <= set(body["index"])


@pytest.mark.parametrize(
    "misfit",
    [lambda z: 1.6 * z, lambda z: z + 0.3, lambda z: z - 0.3],
    ids=["wide", "high", "low"],
)
def test_a_far_misfit_sends_its_outside_points_thinned_to_the_budget(misfit):
    """20,000 residuals too wide, too high or too low leave the band almost everywhere. The body
    sends ``QQ_DISPLAY_POINTS`` of those outside, evenly by rank, beside the ends and the
    farthest beyond each edge it leaves, and ``outside`` still counts every one. Shifted, the
    farthest lies between the points sent evenly. Mutation checks: sending every point outside
    sends about 19,000 points and 1.6 MiB; leaving out the farthest drops it when shifted."""
    n = 20_000
    z = misfit(np.random.default_rng(3).standard_normal(n))
    body = qq_from_residuals(z)
    band = equal_local_levels_band(n)
    order = np.sort(z)
    lower, upper = special.ndtri(band.lower), special.ndtri(band.upper)
    outside = np.flatnonzero((order < lower) | (order > upper))
    assert body["outside"] == len(outside) > 10 * QQ_DISPLAY_POINTS
    index = np.asarray(body["index"])
    assert np.all(np.diff(index) > 0) and len(index) <= 2 * QQ_DISPLAY_POINTS + 22
    assert {*range(10), *range(n - 10, n)} <= set(index.tolist())
    for gap in (lower - order, order - upper):
        if np.any(gap > 0.0):
            assert np.argmax(gap) in index
    # Evenly by rank: no run of the points outside is skipped longer than the budget's step.
    ranks = np.searchsorted(outside, np.intersect1d(index, outside))
    assert ranks[0] == 0 and ranks[-1] == len(outside) - 1
    assert np.max(np.diff(ranks)) <= math.ceil((len(outside) - 1) / (QQ_DISPLAY_POINTS - 1))
    assert body["observed"] == order[index].tolist()
    assert len(json.dumps(body)) < 300_000


def test_a_held_out_qq_band_draws_its_upper_edges_where_they_round_to_one():
    """An intercept-only GaussianLS fitted on 10 rows and read on 2,000: the fit's own noise
    puts the local level near 1e-130, so the top order statistics' upper Beta quantiles round
    to 1 as probabilities. Each upper edge is still drawn where it lies, finite, minus the lower
    edge of the mirrored rank, which a 60-digit inverse of the Beta tail places, and ``outside``
    counts the band drawn. Demonstration: at 42b5ed6f6 those edges were infinite, sent as
    null. Mutation check: reading the upper edges from the band's probabilities again sends
    them as null."""
    rng = np.random.default_rng(0)
    y = rng.standard_normal(2_010)
    X = pd.DataFrame({"x": np.zeros(2_010)})
    family = GaussianLS()
    lss = SuperLSS(family, family.location(), family.scale()).fit(X.iloc[:10], y[:10])
    held = _validation(X.iloc[10:].reset_index(drop=True), y[10:])
    body = check_body("check_qq", lss, held, inputs=[])
    json.dumps(body, allow_nan=False)
    n, level = body["n"], body["local_level"]
    assert body["level_source"] == "simulated" and n == 2_000
    band = band_at_level(n, level)
    assert np.count_nonzero(band.upper == 1.0) > 1
    assert None not in body["band_upper"]
    index = list(body["index"])
    lower, upper = dict(zip(index, body["band_lower"])), dict(zip(index, body["band_upper"]))
    for i in (1, 2, 3):
        edge = lower_edge_z(i, n + 1 - i, level)
        assert lower[i - 1] == pytest.approx(edge, rel=1e-9)
        assert upper[n - i] == pytest.approx(-edge, rel=1e-9)
    theta = lss.predict_parameters(held.X)
    z = np.sort((held.y - theta["location"].to_numpy()) / theta["scale"].to_numpy())
    edges = special.ndtri(band.lower)
    assert body["outside"] == int(np.sum((z < edges) | (z > -edges[::-1])))


def test_a_qq_point_beyond_an_upper_edge_that_rounds_to_one_leaves_the_band():
    """Residuals given unclipped: 1,000 standard normals with the largest set to 40 and the
    smallest to -40, at a local level of 1e-20. Each of those two order statistics' two-sided
    Beta tail, ``2 (1 - (1 - Phi(-40))^n)`` at 60 digits, is far below the level, and every
    other's, read from SciPy's Beta law, is far above it. So both leave the band and no other
    does, and the top edge is drawn where it
    lies. Demonstration: at 42b5ed6f6 the top edges were ``Phi^-1(1)``, infinite, so the point
    at 40 stayed in while the one at -40 left: ``outside`` was 1. Mutation check: reading the
    upper edges from the band's probabilities again counts only the low point."""
    n, level = 1_000, 1e-20
    z = np.random.default_rng(6).standard_normal(n)
    z[np.argmax(z)], z[np.argmin(z)] = 40.0, -40.0
    body = qq_from_residuals(z, local_level=level)
    json.dumps(body, allow_nan=False)
    order = np.sort(z)
    with mp.workdps(60):
        far = -2 * mp.expm1(n * mp.log1p(-mp.ncdf(-40)))
    rank = np.arange(2.0, n)
    u = special.ndtr(order[1:-1])
    near = 2.0 * np.minimum(
        stats.beta.cdf(u, rank, n + 1 - rank), stats.beta.sf(u, rank, n + 1 - rank)
    )
    assert far < 1e-300 * level and near.min() > 1e10 * level
    assert (body["outside"], body["flagged"]) == (2, True)
    index = list(body["index"])
    upper = dict(zip(index, body["band_upper"]))
    assert upper[n - 1] == pytest.approx(-lower_edge_z(1, n, level), rel=1e-9)
    assert upper[n - 1] < 40.0


def test_offered_checks_and_inputs(calm, poisson_glm):
    offered = [*CHECK_REPORTS, *GRAPH_ARGUMENTS]
    assert offered_checks(calm.lss) == offered and offered_checks(poisson_glm) == []
    assert check_inputs(calm.lss, ["mean:x", "mean:g", "scale:g"]) == ["x", "g"]


def test_an_interaction_is_not_an_input():
    """Mutation check: a term that reads two columns gives no A/E table of its own."""
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 300), "w": rng.uniform(0.0, 1.0, 300)})
    y = rng.gamma(4.0, np.exp(X["x"] + X["w"]).to_numpy() / 4.0)
    family = GammaLS()
    lss = SuperLSS(
        family, family.mean(s("x", k=5), s("w", k=5), ti("x", "w")), family.scale()
    ).fit_reml(X, y)
    assert check_inputs(lss, ["mean:x", "mean:x:w", "mean:w"]) == ["x", "w"]


def test_a_superglm_and_a_split_the_model_cannot_score_are_unavailable(calm, poisson_glm):
    glm_split = _validation(calm.validation.X, np.ones(len(calm.validation.y)))
    assert check_body("check_pit", poisson_glm, glm_split, inputs=[]) == {
        "available": False,
        "reason": "This check is available for SuperLSS models.",
        "flagged": False,
        "outside": 0,
        "cells": 0,
    }
    negative = dataclasses.replace(calm.validation, y=-np.asarray(calm.validation.y))
    for report in CHECK_REPORTS:
        body = check_body(report, calm.lss, negative, inputs=["x"])
        assert not body["available"]
        assert body["reason"] == (
            "The Validation split cannot be scored: its responses include values the model's "
            "family does not take. Remove those rows from the split to score it."
        )


def test_a_split_with_a_missing_label_is_unavailable_on_every_check(calm):
    """A held-out split whose level column holds a missing value, which the fit refuses to
    predict, gives every check, the three a user adds among them, Run CV's sentence naming the
    column, and simulates nothing. Before, each check raised the library's refusal, which the
    page shows as an internal editor error."""
    X = calm.validation.X.astype({"g": object})
    X.loc[::5, "g"] = None
    split = dataclasses.replace(calm.validation, X=X)
    assert checks.null_replicates(calm.lss, split, inputs=["x", "g"]).n_draws == 0
    graphs = {"check_residual_map": ("x", "g"), "check_worm": ("g",)}
    for report in (*CHECK_REPORTS, *checks.INPUT_CHECKS):
        body = check_body(
            report, calm.lss, split, inputs=["x", "g"], graph_inputs=graphs.get(report, ())
        )
        assert body["available"] is False, report
        assert body["reason"] == (
            "The Validation split's rows hold missing values of 'g'; code them as a level of "
            "their own, or leave those rows out."
        )


def _grouped_calm() -> SuperLSS:
    """The calm case's fit with ``g`` grouped, sending new levels to the base."""
    rng = np.random.default_rng(SEED)
    X, mean, cv = _rows(600, rng)
    y = rng.gamma(1.0 / cv**2, mean * cv**2)
    family = GammaLS()
    g = Categorical(grouping=collapse_levels(X["g"], groups={"ab": ["a", "b"]}), unseen="base")
    return SuperLSS(family, family.mean(s("x", k=6), term("g", g)), family.scale()).fit(
        X, y, lambdas={"mean:x#wiggle": LAMBDA}
    )


_NEVER_SAW = (
    "The Validation split's rows hold levels of 'g' the fit never saw, {}; fit the model on "
    "rows that hold them, or leave those rows out."
)
_MISSING = (
    "The Validation split's rows hold missing values of 'g'; code them as a level of their own, "
    "or leave those rows out."
)


@pytest.mark.parametrize(
    ("grouped", "labels", "reason"),
    [
        (False, ["zz"], _NEVER_SAW.format("['zz']")),
        (
            False,
            [f"n{i}" for i in range(7)],
            _NEVER_SAW.format("['n0', 'n1', 'n2', 'n3', 'n4'] and others"),
        ),
        (False, [pd.NA], _MISSING),
        (True, [pd.NA], _MISSING),
    ],
    ids=["unseen", "many-unseen", "na-as-unseen", "na-grouped"],
)
def test_every_split_the_fit_refuses_is_unavailable_with_its_reason(calm, grouped, labels, reason):
    """A held-out split holding a label the fit refuses to predict gives every check, the three a
    user adds among them, a sentence naming the column, the labels where there are few, and what
    to do, and simulates nothing: a level the fit never saw under ``unseen="error"``, ``pd.NA``,
    which such a term reads as a level it never saw, and ``pd.NA`` in a grouped categorical,
    whose grouping refuses it even where ``unseen="base"`` takes a new level. Before, each check
    raised the library's refusal, which the page shows as an internal editor error."""
    lss = _grouped_calm() if grouped else calm.lss
    X = calm.validation.X.astype({"g": object})
    for start, label in enumerate(labels):
        X.loc[start :: 3 * len(labels), "g"] = label
    split = dataclasses.replace(calm.validation, X=X)
    assert checks.null_replicates(lss, split, inputs=["x", "g"]).n_draws == 0
    graphs = {"check_residual_map": ("x", "g"), "check_worm": ("g",)}
    for report in (*CHECK_REPORTS, *checks.INPUT_CHECKS):
        body = check_body(
            report, lss, split, inputs=["x", "g"], graph_inputs=graphs.get(report, ())
        )
        assert body["available"] is False, report
        assert body["reason"] == reason, report


def test_a_label_on_a_zero_weight_row_leaves_the_split_answered(calm):
    """Scoring omits a zero-weight row before it predicts, so a level the fit never saw on that
    row alone stops nothing: every check answers as it does with a level the fit saw there, and
    the Validation scores are those of the split without the row. Before, the split was
    unavailable everywhere, naming the level."""
    weights = np.ones(calm.validation.n_obs)
    weights[0] = 0.0
    seen = dataclasses.replace(
        calm.validation, X=calm.validation.X.astype({"g": object}), sample_weight=weights
    )
    X = seen.X.copy()
    X.loc[X.index[0], "g"] = "zz"
    split = dataclasses.replace(seen, X=X)
    kept = dataclasses.replace(
        seen, X=seen.X.iloc[1:], y=np.asarray(seen.y)[1:], sample_weight=weights[1:]
    )
    # The same sums over the same rows, added in another order.
    assert lss_dataset_metrics(calm.lss, split) == pytest.approx(
        lss_dataset_metrics(calm.lss, kept), rel=1e-12
    )
    graphs = {"check_residual_map": ("x", "g"), "check_worm": ("g",)}
    for report in (*CHECK_REPORTS, *checks.INPUT_CHECKS):
        body, want = (
            check_body(
                report, calm.lss, case, inputs=["x", "g"], graph_inputs=graphs.get(report, ())
            )
            for case in (split, seen)
        )
        assert body["available"] is not False, (report, body.get("reason"))
        assert body == want, report


def test_rows_without_a_parameter_value_are_named_among_the_split(calm, monkeypatch):
    """Mutation check: a refused row is the page's sentence, its position among the split's rows."""
    refusal = NoPredictedMeanError(
        "no value",
        positions=np.array([2]),  # the third retained row
        n_rows=3,
        link="PowerLink",
        what="the scores",
        advice="",
        value="value of 'mean'",
    )

    def refuse(*args, **kwargs):
        raise refusal

    monkeypatch.setattr(checks, "compute_residuals", refuse)
    weights = np.array([1.0, 0.0, 1.0, 1.0])  # so the third retained row is the split's fourth
    split = _validation(
        calm.validation.X.iloc[:4], np.asarray(calm.validation.y[:4]), sample_weight=weights
    )
    body = check_body("check_pit", calm.lss, split, inputs=[])
    assert not body["available"]
    assert body["reason"].startswith(
        "1 of 4 rows have no prediction under this model (row positions 3)"
    )


def test_the_report_payload_carries_both_bodies(calm):
    edited = check_body("check_pit", calm.lss, calm.validation, inputs=[])
    payload = check_report_payload(
        "check_pit", dataset=calm.validation, compares_edit=False, edited=edited, original=None
    )
    assert payload == {
        "report": "check_pit",
        "available": True,
        "reason": None,
        "split": {
            "name": "validation",
            "label": "Validation",
            "n_obs": 200,
            "rows_id": calm.validation.rows_id,
        },
        "compares_edit": False,
        "models": {"edited": edited, "original": None},
    }


def test_a_payload_without_rows_names_no_split(poisson_glm):
    body = check_body("check_qq", poisson_glm, None, inputs=[])
    payload = check_report_payload(
        "check_qq", dataset=None, compares_edit=False, edited=body, original=None
    )
    assert payload["split"] is None and payload["reason"] == body["reason"]


def _gamma_ratio(se):
    """SciPy's gamma of mean 1 and variance ``se^2``, the law a group's ratio is read on."""
    return stats.gamma(np.asarray(se) ** -2.0, scale=np.asarray(se) ** 2.0)


def _ae_scores(ratio, se):
    """Each group's score: the normal score of the gamma's upper tail above 1, else of its
    lower. A law with a mass at zero floors the lower tail, which no group here reaches."""
    law = _gamma_ratio(se)
    return -special.ndtri_exp(np.where(ratio > 1.0, law.logsf(ratio), law.logcdf(ratio)))


def _ae_statistic(body: dict[str, Any]) -> float:
    """The largest score over every cell of every table of an A/E body."""
    ratio = np.concatenate([np.asarray(t["ratio"], dtype=np.float64) for t in body["tables"]])
    se = np.concatenate([np.asarray(t["ratio_se"], dtype=np.float64) for t in body["tables"]])
    cells = np.isfinite(se) & (se > 0)
    return float(np.max(_ae_scores(ratio[cells], se[cells])))


def _statistics(bodies: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Each check's statistic, read from its body alone."""
    qq, pit, cal = bodies["check_qq"], bodies["check_pit"], bodies["check_calibration"]
    assert qq["index"] == list(range(qq["n"]))  # a small split sends every point
    trials = np.rint(cal["quantiles"]["weight"])
    exceeded = np.rint(np.asarray(cal["quantiles"]["realised_exceedance"]) * trials)
    return {
        "check_qq": _direct_qq_levels(np.asarray(qq["observed"], dtype=np.float64)[None, :])[0],
        "check_pit": binomial_cell_level(pit["counts"], pit["n_rows"], 1 / 20),
        "check_calibration": binomial_cell_level(exceeded, trials, 1 - np.asarray(QUANTILE_GRID)),
        "check_ae": _ae_statistic(bodies["check_ae"]),
    }


def _direct_qq_levels(quantiles: np.ndarray) -> np.ndarray:
    """Each row's least two-sided tail, every order statistic read from SciPy's Beta law: below
    at the residual's ``Phi(z)``, above at its own upper tail, ``exp(log Phi(-z))``."""
    n = quantiles.shape[1]
    i = np.arange(1, n + 1)
    lower = stats.beta.cdf(special.ndtr(quantiles), i, n + 1 - i)
    upper = stats.beta.cdf(np.exp(special.log_ndtr(-quantiles)), n + 1 - i, i)
    return np.min(2 * np.minimum(lower, upper), axis=1)


def _replicate_statistics(scored: Any) -> dict[str, np.ndarray]:
    """Each check's statistic on every replicate ``_scored_replicates`` scores, Q-Q's direct."""
    return {**scored.statistics, "check_qq": _direct_qq_levels(scored.quantiles)}


def test_a_held_out_split_reads_each_level_from_99_replicates(calm):
    """Barnard's rule at 99 replicates: the 5th smallest level, or the 5th largest score.

    The replicates keep each check's level alone, one float, and it is the statistic of the
    replicate at that rank: for Q-Q, read here from every point's Beta tail. Mutation check: a
    Q-Q level read from a screen that resolves only the least replicate fails it.
    """
    replicates = null_replicates(calm.lss, calm.validation, inputs=["x", "g"])
    assert (replicates.n_draws, replicates.seed, replicates.note) == (99, 42, None)
    fields = [field.name for field in dataclasses.fields(replicates)]
    assert fields == ["levels", "n_draws", "seed", "note", "log_levels", "transforms", "quantiles"]
    assert all(type(replicates.levels[report]) is float for report in SIMULATED_REPORTS)
    statistics = _replicate_statistics(
        checks._scored_replicates(calm.lss, calm.validation, inputs=["x", "g"])
    )
    bodies = {
        r: check_body(r, calm.lss, calm.validation, inputs=["x", "g"], replicates=replicates)
        for r in SIMULATED_REPORTS
    }
    for report, body in bodies.items():
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            "simulated",
            99,
            None,
        )
        assert body == check_body(report, calm.lss, calm.validation, inputs=["x", "g"])
    qq = bodies["check_qq"]
    eta = monte_carlo_level(statistics["check_qq"], alpha=0.05)
    assert qq["local_level"] == replicates.levels["check_qq"] == eta
    band = band_at_level(qq["n"], eta)
    k = np.asarray(qq["index"])
    np.testing.assert_array_equal(qq["band_lower"], special.ndtri(band.lower[k]))
    # The upper edge of rank i is minus the lower edge of rank n + 1 - i; SciPy's own upper
    # inverse agrees to its accuracy, about 1e-12.
    np.testing.assert_array_equal(qq["band_upper"], -special.ndtri(band.lower[::-1][k]))
    np.testing.assert_allclose(qq["band_upper"], special.ndtri(band.upper[k]), rtol=1e-10)
    for report in ("check_pit", "check_calibration"):
        level = monte_carlo_level(statistics[report], alpha=0.05)
        assert bodies[report]["local_level"] == replicates.levels[report] == level
    ae = bodies["check_ae"]
    assert ae["z"] == replicates.levels["check_ae"] == np.sort(statistics["check_ae"])[-5]
    for table in ae["tables"]:
        ratio, law = np.asarray(table["ratio"]), _gamma_ratio(table["ratio_se"])
        tail = special.ndtr(-ae["z"])
        np.testing.assert_allclose(table["lower"], ratio + 1.0 - law.isf(tail), rtol=1e-9)
        np.testing.assert_allclose(table["upper"], ratio + 1.0 - law.ppf(tail), rtol=1e-9)


def test_a_supplied_training_split_keeps_the_known_parameter_bands(calm):
    """The session stores a user's ``train_data`` as a supplied split named ``"train"``.

    Those are the rows the model was fitted on, so they keep the known-parameter bands and
    nothing is simulated for them. Mutation check: deciding by the split's ``source`` instead
    simulates 99 replicates on them.
    """
    train = _session(calm)._evaluation_data["train"]
    assert (train.name, train.source) == ("train", "supplied")
    assert null_replicates(calm.lss, train, inputs=["x", "g"]).n_draws == 0
    for report in CHECK_REPORTS:
        body = check_body(report, calm.lss, train, inputs=["x", "g"])
        assert (body["level_source"], body["n_draws"], body["level_note"]) == ("known", 0, None)


def test_the_training_rows_keep_the_known_parameter_bands(calm):
    bodies = {r: check_body(r, calm.lss, calm.train, inputs=["x", "g"]) for r in CHECK_REPORTS}
    for body in bodies.values():
        assert (body["level_source"], body["n_draws"], body["level_note"]) == ("known", 0, None)
    n = calm.train.n_obs
    assert bodies["check_qq"]["local_level"] == equal_local_levels_band(n).local_level
    pit = bodies["check_pit"]
    lo, hi = stats.binom.ppf([0.025 / 20, 1 - 0.025 / 20], n, 1 / 20)
    assert (pit["band_lower"], pit["band_upper"], pit["local_level"]) == (lo, hi, 0.05 / 40)
    cal = bodies["check_calibration"]
    q = 1 - np.asarray(QUANTILE_GRID)
    lower, _ = bonferroni_binomial_band(np.full(len(q), n), q, alpha=0.05)
    np.testing.assert_array_equal(cal["band_lower"], lower / n)
    assert cal["local_level"] == 0.05 / 22
    ae = bodies["check_ae"]
    assert ae["z"] == pytest.approx(stats.norm.isf(0.025 / ae["cells"]), rel=1e-12)


def _assert_same_statistics(scored: dict[str, Any], j: int, observed: dict[str, float]) -> None:
    """Replicate ``j``'s statistics are ``observed``: the counts' exactly, Q-Q's and A/E's to
    the rounding of a normal round trip and of a sum in another order."""
    for report in ("check_pit", "check_calibration"):
        assert scored[report][j] == observed[report]
    for report in ("check_qq", "check_ae"):
        assert scored[report][j] == pytest.approx(observed[report], rel=1e-9)


@pytest.mark.parametrize(
    "name", ["calm", "prior_weighted", "with_offset", "zeros", "zeros_frequency"]
)
def test_a_replicate_is_scored_as_the_split_is(name, request):
    """The split's own responses, scored as a replicate, give each body's statistic.

    Prior weights enter each law and each total, an offset each draw's parameters, and a
    response at an atom is randomised as the split's is: from one stream across the rows, or
    under frequency weights per occurrence from the occurrences' own. Where each row has one
    response, a replicate is also a split of its own: the one whose Q-Q statistic is the Q-Q
    level gives its bodies' statistics, and every replicate gives its PIT histogram's. A
    frequency-weighted row's occurrences share one response in a split but not
    in a replicate, so there the first check stands alone. Mutation checks: scoring each
    replicate under the draw it was simulated from, totals without the prior weights, and atoms
    randomised from another stream, or weighted occurrences' atoms from the rows' stream, each
    fail it.
    """
    case = request.getfixturevalue(name)
    replicates = null_replicates(case.lss, case.validation, inputs=["x", "g"])
    own = np.asarray(case.validation.y, dtype=np.float64)
    if name == "zeros_frequency":
        own = np.repeat(own, case.validation.sample_weight.astype(np.int64))
    scored = checks._scored_replicates(
        case.lss, case.validation, inputs=["x", "g"], responses=own[None, :]
    )
    bodies = {
        r: check_body(r, case.lss, case.validation, inputs=["x", "g"], replicates=replicates)
        for r in CHECK_REPORTS
    }
    _assert_same_statistics(_replicate_statistics(scored), 0, _statistics(bodies))
    # Bin by bin, so a randomised atom drawn otherwise shows wherever it lands.
    assert scored.counts[0].tolist() == bodies["check_pit"]["counts"]
    if name == "zeros_frequency":
        return
    responses = checks._replicate_responses(case.lss, case.validation)
    assert responses.shape == (99, case.validation.n_obs)
    statistics = _replicate_statistics(
        checks._scored_replicates(case.lss, case.validation, inputs=["x", "g"])
    )
    j = int(np.argsort(statistics["check_qq"])[4])
    assert statistics["check_qq"][j] == replicates.levels["check_qq"]
    copy = dataclasses.replace(case.validation, y=responses[j])
    bodies = {
        r: check_body(r, case.lss, copy, inputs=["x", "g"], replicates=replicates)
        for r in CHECK_REPORTS
    }
    _assert_same_statistics(statistics, j, _statistics(bodies))
    # The PIT histogram reads every transform, so every replicate's is its own split's.
    for i, y in enumerate(responses):
        split = dataclasses.replace(case.validation, y=y)
        pit = check_body("check_pit", case.lss, split, inputs=[], replicates=replicates)
        level = binomial_cell_level(pit["counts"], pit["n_rows"], 1 / 20)
        assert statistics["check_pit"][i] == level


def test_the_replicates_follow_the_fitted_law_with_its_offset(with_offset):
    """Over the replicates, the rows of high and of low exposure each average their fitted Mean.

    Monte Carlo error is under 1% here. Mutation check: drawing the responses without the
    offset leaves the low-exposure rows about 40% high and the high-exposure ones 30% low.
    """
    case = with_offset
    responses = checks._replicate_responses(case.lss, case.validation)
    predicted = case.lss.predict_parameters(case.validation.X)["mean"].to_numpy()
    high = case.validation.X["log_exposure"].to_numpy() > 0
    for rows in (high, ~high):
        assert responses[:, rows].mean() / predicted[rows].mean() == pytest.approx(1.0, abs=0.05)


_REFUSAL = (
    "the posterior covariance is not positive semidefinite at arithmetic resolution; "
    "its square root reconstruction is unresolved"
)


def test_a_refused_draw_falls_back_to_the_known_parameter_band(calm, monkeypatch):
    """Mutation check: without the fallback the refusal raises out of every body."""

    def refuse(*args, **kwargs):
        raise ValueError(_REFUSAL)

    monkeypatch.setattr(checks, "posterior_draws", refuse)
    replicates = null_replicates(calm.lss, calm.validation, inputs=["x", "g"])
    assert replicates.n_draws == 0 and all(v is None for v in replicates.levels.values())
    for report in CHECK_REPORTS:
        body = check_body(report, calm.lss, calm.validation, inputs=["x", "g"])
        assert (body["level_source"], body["n_draws"]) == ("known", 0)
        assert body["level_note"] == (
            "The band treats the fitted parameters as exact, because the fit's uncertainty "
            "could not be sampled."
        )
        json.dumps(body, allow_nan=False)
    qq = check_body("check_qq", calm.lss, calm.validation, inputs=[])
    assert qq["local_level"] == equal_local_levels_band(calm.validation.n_obs).local_level


#: Held-out rows of the calibration check: twice CALM's 600 fitted rows, so the fitting noise
#: is large against the split's own and the known-parameter bands flag a correct model often.
_HELD_OUT = 1_200
#: Independent held-out splits, each with its own replicates.
_SPLITS = 40
#: Replicates per split: Barnard's rule at 5% is exact at 19 (the smallest) as at 99.
_DRAWS = 19


def _posterior_splits(case: Case) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """``_SPLITS`` response vectors on one set of new rows, each from its own coefficient draw.

    The coefficients are drawn with NumPy from ``N(beta_hat, V)`` and the responses from
    ``scipy.stats.gamma``: the holdout predictive check's own null, built without its sampler.
    """
    fitted = case.lss._require_fitted()
    rng = np.random.default_rng(SEED + 1)
    X, _, _ = _rows(_HELD_OUT, rng)
    values, vectors = np.linalg.eigh(fitted.inference.covariance)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    beta = fitted.prediction_coefficients + rng.standard_normal((_SPLITS, len(values))) @ root.T
    draws = PosteriorDraws(
        coefficients=beta,
        covariance_kind="fixed",
        seed=0,
        coefficient_names=tuple(fitted.layout.coefficient_names),
    )
    theta = np.concatenate(
        [block for _, block in posterior_parameters(fitted, X, draws, name_levels=False)], axis=1
    )
    mean, cv = theta[..., 0], theta[..., 1]
    y = stats.gamma.rvs(a=1 / cv**2, scale=mean * cv**2, random_state=rng)
    return X, list(y)


def test_a_correct_model_is_flagged_at_its_level_on_a_held_out_split(calm):
    """Over independent splits each check flags about 5% of the time.

    Each split's responses come from a fresh posterior draw, so its rows and the replicates
    share one law, and each flag holds its level exactly: the count of flags is
    ``Binomial(40, 0.05)`` or, for the discrete PIT and quantile statistics, a little below.
    The limits hold 99.8% of that law. Mutation check: replicates simulated at the fitted
    coefficients alone, as the known-parameter bands assume, flag more than the limit allows.
    """
    X, responses = _posterior_splits(calm)
    flags = {report: 0 for report in CHECK_REPORTS}
    for seed, y in enumerate(responses):
        split = _validation(X, y)
        replicates = null_replicates(calm.lss, split, inputs=["x", "g"], n_draws=_DRAWS, seed=seed)
        for report in CHECK_REPORTS:
            body = check_body(report, calm.lss, split, inputs=["x", "g"], replicates=replicates)
            flags[report] += body["flagged"]
    low, high = stats.binom.ppf([0.001, 0.999], _SPLITS, 0.05)
    assert all(low <= count <= high for count in flags.values()), (flags, low, high)


# The /report route: each check for the model as edited and, after an edit, as fitted.

FIXTURE = Path(__file__).parent / "editor_frontend" / "fixtures" / "assess_checks.json"
#: The checks the fixture holds: PR A's four, whose payloads it pins as master gave them.
FIXTURE_REPORTS = ("check_pit", "check_ae", "check_calibration", "check_qq")
#: What the widget adds to ``check_report_payload``; the fixture holds the payload alone.
_WIDGET_FIELDS = ("model_revision", "request_sequence", "in_force")
_U = 2.0**-53


def _session(case: Case) -> EditorSession:
    return EditorSession.from_model(
        case.lss,
        train_data=(case.train.X, case.train.y),
        validation_data=(case.validation.X, case.validation.y),
    )


def _close_widgets(session: EditorSession) -> None:
    for widget in [w for w in widget_module._LIVE_WIDGETS if w.session is session]:
        widget.close()


@pytest.fixture
def calm_session(calm):
    session = _session(calm)
    yield session
    _close_widgets(session)


@pytest.fixture
def glm_session(poisson_glm):
    session = EditorSession.from_model(poisson_glm)
    yield session
    _close_widgets(session)


def _ask(widget, report, **extra):
    with widget._lock:
        rev, token = widget.session.model_revision, InForce.of(widget.session).token
    return widget._report(report, model_revision=rev, in_force=token, request_sequence=5, **extra)


def _average(session: EditorSession, count: int) -> None:
    session.select_indices("mean:x", list(range(count)))
    session.weighted_average("mean:x")


def test_each_check_report_answers_with_the_model_as_edited(calm_session):
    widget = calm_session.widget()
    assert widget._state()["checks"] == [*CHECK_REPORTS, *GRAPH_ARGUMENTS]
    for report in CHECK_REPORTS:
        payload = _ask(widget, report)
        assert payload["report"] == report and payload["request_sequence"] == 5
        rows_id = calm_session._evaluation_data["validation"].rows_id
        split = {"name": "validation", "label": "Validation", "n_obs": 200, "rows_id": rows_id}
        assert payload["split"] == split
        assert payload["compares_edit"] is False and payload["models"]["original"] is None
        assert payload["in_force"] == InForce.of(calm_session).token
        assert payload["models"]["edited"] == check_body(
            report,
            calm_session.model,
            calm_session._evaluation_data["validation"],
            inputs=["x", "g"],
        )


def test_after_an_edit_the_report_carries_the_model_as_fitted(calm_session):
    widget = calm_session.widget()
    before = _ask(widget, "check_ae")["models"]["edited"]
    _average(calm_session, 6)
    after = _ask(widget, "check_ae")
    assert after["compares_edit"] is True and after["models"]["original"] == before
    assert after["models"]["edited"] != before


def test_the_fitted_half_is_computed_once_across_edits(calm_session, monkeypatch):
    calls = []
    real = checks.check_body
    monkeypatch.setattr(
        widget_module, "check_body", lambda *a, **k: calls.append(a[1]) or real(*a, **k)
    )
    widget = calm_session.widget()
    for k in (2, 4):
        _average(calm_session, k)
        _ask(widget, "check_pit")
    reference = calm_session.reference_model
    assert sum(model is reference for model in calls) == 1 and len(calls) == 3


def test_the_four_checks_share_one_simulation(calm_session, monkeypatch):
    """Counted wherever a body may draw them: the widget, or a body given none.

    Mutation checks: drawing the replicates for every body, or giving a body none, makes four
    calls per model.
    """
    drawn = []
    real = checks.null_replicates

    def counted(*a, **k):
        drawn.append(a[0])
        return real(*a, **k)

    monkeypatch.setattr(widget_module, "null_replicates", counted)
    monkeypatch.setattr(checks, "null_replicates", counted)
    widget = calm_session.widget()
    for report in CHECK_REPORTS:
        _ask(widget, report)
    assert len(drawn) == 1
    for k in (2, 4):
        _average(calm_session, k)
        for report in CHECK_REPORTS:
            assert _ask(widget, report)["compares_edit"] is True
    # Each hand edit reads the fitted model's simulation from before the edits.
    assert drawn == [calm_session.reference_model]
    calm_session.undo()
    calm_session.undo()
    for report in CHECK_REPORTS:
        _ask(widget, report)
    assert len(drawn) == 1


def test_a_hand_edit_reads_its_checks_against_the_fitted_models_levels(
    calm, calm_session, monkeypatch
):
    """A hand edit keeps the fit's covariance, so its checks read the fitted model's simulation
    on the split: the same levels, and its own statistics against them. The Mean's curve made
    flat leaves every check's band on the validation split, where the fit leaves none. Mutation
    check: simulating each edit again calls the simulation for the edited model.
    """
    drawn = []
    real = checks.null_replicates

    def counted(*a, **k):
        drawn.append(a[0])
        return real(*a, **k)

    monkeypatch.setattr(widget_module, "null_replicates", counted)
    monkeypatch.setattr(checks, "null_replicates", counted)
    widget = calm_session.widget()
    curve = calm_session.terms["mean:x"].edited_log_effect
    calm_session.set_values("mean:x", np.arange(curve.size), np.full(curve.size, curve.mean()))
    payloads = {report: _ask(widget, report) for report in SIMULATED_REPORTS}
    reference = calm_session.reference_model
    assert drawn == [reference]
    split = calm_session._evaluation_data["validation"]
    fitted = real(reference, split, inputs=["x", "g"])
    edited, _ = widget._current_model_for_evidence(statistics=False)
    for report, payload in payloads.items():
        ours, theirs = payload["models"]["edited"], payload["models"]["original"]
        level = "z" if report == "check_ae" else "local_level"
        assert ours["level_source"] == "simulated" and ours[level] == theirs[level]
        assert ours["flagged"] and ours["outside"] > 0 and not theirs["flagged"]
        assert ours == check_body(report, edited, split, inputs=["x", "g"], replicates=fitted)


def test_a_hand_edit_after_a_refit_reads_the_refits_levels(calm_session, monkeypatch):
    """A structural refit has a covariance of its own, so one simulation of its own; the hand
    edits made on it then read that simulation, as edits of the opened fit read the opened
    fit's. Mutation check: keying the edit's simulation on the opened reference simulates the
    refit again for every hand edit, with other levels.
    """
    drawn = []
    real = checks.null_replicates

    def counted(*a, **k):
        drawn.append(a[0])
        return real(*a, **k)

    monkeypatch.setattr(widget_module, "null_replicates", counted)
    monkeypatch.setattr(checks, "null_replicates", counted)
    widget = calm_session.widget()
    calm_session.replace_with_knots("mean:x", {"count": 5, "strategy": "uniform"})
    refit, reference = calm_session.model, calm_session.reference_model
    assert refit is not reference
    refitted = {report: _ask(widget, report)["models"]["edited"] for report in SIMULATED_REPORTS}
    assert sorted(map(id, drawn)) == sorted([id(refit), id(reference)])
    _average(calm_session, 6)
    for report in SIMULATED_REPORTS:
        ours = _ask(widget, report)["models"]["edited"]
        level = "z" if report == "check_ae" else "local_level"
        assert ours["level_source"] == "simulated" and ours[level] == refitted[report][level]
    assert sorted(map(id, drawn)) == sorted([id(refit), id(reference)])


def test_a_split_replaced_under_its_name_is_read_again(calm_session, calm):
    """Mutation checks: a body or a simulation kept by the split's name alone reads old rows."""
    widget = calm_session.widget()
    _average(calm_session, 6)
    _ask(widget, "check_pit")
    rows = calm.validation
    half = _validation(rows.X.iloc[:100].reset_index(drop=True), rows.y[:100])
    calm_session._evaluation_data["validation"] = half
    payload = _ask(widget, "check_pit")
    assert payload["split"]["n_obs"] == 100
    reference = calm_session.reference_model
    assert payload["models"]["original"] == check_body(
        "check_pit", reference, half, inputs=["x", "g"]
    )
    edited, _ = widget._current_model_for_evidence(statistics=False)
    assert payload["models"]["edited"] == check_body("check_pit", edited, half, inputs=["x", "g"])


def test_undo_returns_to_no_comparison(calm_session):
    widget = calm_session.widget()
    _average(calm_session, 2)
    assert _ask(widget, "check_qq")["compares_edit"] is True
    calm_session.undo()
    payload = _ask(widget, "check_qq")
    assert payload["compares_edit"] is False and payload["models"]["original"] is None


def test_a_split_replaced_by_other_rows_of_its_size_names_other_rows(calm):
    """A train-only session's checks read the training split, which a refit in place on other
    rows of the same size replaces under the same name and size. The split's ``rows_id`` names
    the rows, so it moves then and holds through a refit on the same rows: the page keeps a
    check's zoom on the rows it was made on alone. Fails on the unfixed code, whose split had
    only its name, label and size, the same before and after.
    """
    lss = copy.deepcopy(calm.lss)
    X, y = calm.train.X, calm.train.y
    session = EditorSession.from_model(lss, train_data=(X, y))
    widget = session.widget()

    def refit_and_ask(response) -> dict[str, Any]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lss.fit(X, response, lambdas={"mean:x#wiggle": LAMBDA})
            widget._state()  # the session follows the refit
        return _ask(widget, "check_pit")["split"]

    try:
        opened = _ask(widget, "check_pit")["split"]
        same = refit_and_ask(y)
        other = refit_and_ask(y[::-1].copy())
    finally:
        _close_widgets(session)
    assert opened["name"] == same["name"] == other["name"] == "train"
    assert opened["n_obs"] == other["n_obs"] == 600
    assert same["rows_id"] == opened["rows_id"]
    assert other["rows_id"] != opened["rows_id"]


@pytest.mark.pins_behaviour
def test_a_stale_request_is_superseded(calm_session):
    """Pins that a check named for a model no longer in force is answered superseded."""
    widget = calm_session.widget()
    answer = widget._report("check_qq", model_revision=-1, in_force="gone", request_sequence=1)
    assert answer["status"] == "superseded"


def test_an_edit_while_the_check_is_drawn_supersedes_its_answer(calm_session, monkeypatch):
    """Mutation check: without the closing test the answer names a model no longer in force."""
    real = checks.check_body

    def edit_then_draw(*a, **k):
        if calm_session.model_revision == 0:
            _average(calm_session, 3)
        return real(*a, **k)

    monkeypatch.setattr(widget_module, "check_body", edit_then_draw)
    widget = calm_session.widget()
    asked = InForce.of(calm_session).token
    answer = _ask(widget, "check_pit")
    assert answer["status"] == "superseded" and answer["in_force"] == asked


def test_an_edit_while_a_superglm_check_is_answered_cannot_outlive_it(glm_session, monkeypatch):
    """An edit tried, from another thread, while the body is built: either it waits for the
    answer, or the answer is superseded. Mutation check: building the body after the lock is
    released lets the edit in, and the answer names a model no longer in force."""
    real = checks.check_body
    widget = glm_session.widget()
    term = next(iter(glm_session.terms))

    def edit_elsewhere():
        if widget._lock.acquire(blocking=False):
            try:
                glm_session.select_indices(term, [0, 1, 2])
                glm_session.weighted_average(term)
            finally:
                widget._lock.release()

    def edit_then_build(*a, **k):
        editor = threading.Thread(target=edit_elsewhere)
        editor.start()
        editor.join()
        return real(*a, **k)

    monkeypatch.setattr(widget_module, "check_body", edit_then_build)
    answer = _ask(widget, "check_qq")
    if answer.get("status") != "superseded":
        assert answer["in_force"] == InForce.of(glm_session).token
        assert answer["model_revision"] == glm_session.model_revision


#: How long a test waits for another thread before it calls that thread stuck: a bound on the
#: wait, never a measurement.
_STUCK = 60.0


def _held_simulation(monkeypatch):
    """The widget's simulation, made to wait for ``release`` once it has ``started``; ``drawn``
    lists the models it was asked for. Only the test's cleanup sets ``release``, and the test
    sees a failure through its own bounded wait on the caller, so no second deadline races it."""
    started, release, drawn = threading.Event(), threading.Event(), []
    real = checks.null_replicates

    def held(*a, **k):
        drawn.append(a[0])
        started.set()
        release.wait()
        return real(*a, **k)

    monkeypatch.setattr(widget_module, "null_replicates", held)
    return started, release, drawn


def _in_thread(call):
    """``call`` on a thread of its own: the thread, an event set once it answers, and the
    answer under ``"value"`` (or what it raised under ``"error"``)."""
    done, answer = threading.Event(), {}

    def run():
        try:
            answer["value"] = call()
        except BaseException as exc:
            answer["error"] = exc
        finally:
            done.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, done, answer


def test_the_editor_answers_while_a_check_is_simulated(calm_session, monkeypatch):
    """A check's first simulation on a held-out split runs for seconds (18 s at 200,000 rows),
    on the check lane: while it is held, an edit answers and so does the Validation report, a
    SuperLSS's metrics, which materialises the edit and scores it. Mutation check: check jobs
    on the Editor's lane leave the Validation report waiting behind the simulation.
    """
    started, release, _ = _held_simulation(monkeypatch)
    widget = calm_session.widget()
    try:
        check, checked, held = _in_thread(lambda: _ask(widget, "check_qq"))
        assert started.wait(_STUCK)
        state = widget._drag("mean:x", [0, 1, 2], delta=0.2)
        assert state["in_force"] == InForce.of(calm_session).token
        _, reported, scores = _in_thread(lambda: _ask(widget, "validation"))
        assert reported.wait(_STUCK), "the Validation report waited behind the check"
        assert not checked.is_set()
    finally:
        release.set()
    assert "error" not in scores
    report = scores["value"]
    assert report["report"] == "validation" and report["in_force"] == state["in_force"]
    assert report["compares_edit"] is True and report["splits"]
    check.join(_STUCK)
    assert held["value"]["status"] == "superseded"


def test_a_newer_check_replaces_the_one_waiting_on_the_check_lane(calm_session, monkeypatch):
    """The check lane keeps the Editor lane's rules: one check runs and one waits, and a newer
    model in force replaces the one waiting, which answers superseded at once while the running
    one is held. The newest answers for its model, from the one simulation of the fit its edits
    are made on. Mutation check: a check key without the model in force's token shares the
    running job, and the replaced request never answers while that job is held.
    """
    started, release, drawn = _held_simulation(monkeypatch)
    widget = calm_session.widget()
    lane, submitted = widget._check_evidence, threading.Semaphore(0)
    real_submit = lane.submit

    def counted(key, compute):
        future = real_submit(key, compute)
        submitted.release()
        return future

    monkeypatch.setattr(lane, "submit", counted)
    try:
        first, first_done, first_answer = _in_thread(lambda: _ask(widget, "check_qq"))
        assert started.wait(_STUCK) and submitted.acquire(timeout=_STUCK)
        with widget._lock:
            _average(calm_session, 2)
            replaced = InForce.of(calm_session).token
        _, second_done, second_answer = _in_thread(lambda: _ask(widget, "check_qq"))
        assert submitted.acquire(timeout=_STUCK)
        with widget._lock:
            _average(calm_session, 4)
            newest = InForce.of(calm_session).token
        third, third_done, third_answer = _in_thread(lambda: _ask(widget, "check_qq"))
        assert second_done.wait(_STUCK), "the replaced check never answered"
        assert not first_done.is_set()
    finally:
        release.set()
    assert second_answer["value"]["status"] == "superseded"
    assert second_answer["value"]["in_force"] == replaced
    first.join(_STUCK)
    third.join(_STUCK)
    assert first_answer["value"]["status"] == "superseded"
    answer = third_answer["value"]
    assert "status" not in answer and answer["in_force"] == newest
    assert answer["compares_edit"] is True
    assert drawn == [calm_session.reference_model]


def test_a_check_another_window_displaced_from_the_lane_says_so(calm_session, monkeypatch):
    """While one check runs, a check for another report asked for the same model takes the
    lane's waiting place from the one waiting there, which answers ``displaced`` for its model
    still in force, so the page asks it again rather than show it failed. Mutation check: the
    answer of the old lane, ``superseded``, is the one a model no longer in force gets.
    """
    started, release, _ = _held_simulation(monkeypatch)
    widget = calm_session.widget()
    submitted, _ = _counted_submits(monkeypatch, widget._check_evidence)
    token = InForce.of(calm_session).token
    try:
        _, running_done, _ = _in_thread(lambda: _ask(widget, "check_qq"))
        assert started.wait(_STUCK) and submitted.acquire(timeout=_STUCK)
        _, waiting_done, waiting_answer = _in_thread(lambda: _ask(widget, "check_pit"))
        assert submitted.acquire(timeout=_STUCK)
        _, newer_done, newer_answer = _in_thread(lambda: _ask(widget, "check_ae"))
        assert waiting_done.wait(_STUCK), "the displaced check never answered"
        assert not running_done.is_set()
    finally:
        release.set()
    assert running_done.wait(_STUCK) and newer_done.wait(_STUCK)
    assert waiting_answer["value"] == {
        "status": "displaced",
        "model_revision": 0,
        "request_sequence": 5,
        "in_force": token,
    }
    assert newer_answer["value"]["report"] == "check_ae"


def test_closing_the_widget_closes_both_lanes(calm_session, monkeypatch):
    """Closed while a check is held, the widget takes no more evidence work, and once the held
    job ends no worker of either lane is left running. Mutation check: a check lane left open
    keeps its worker thread after its job ends.
    """
    started, release, _ = _held_simulation(monkeypatch)
    widget = calm_session.widget()
    _average(calm_session, 2)  # so the check materialises the edit on the Editor lane
    lanes = {f"superglm-editor-{id(widget):x}", f"superglm-checks-{id(widget):x}"}
    try:
        check, checked, _ = _in_thread(lambda: _ask(widget, "check_qq"))
        assert started.wait(_STUCK)
        workers = [t for t in threading.enumerate() if t.name.rsplit("_", 1)[0] in lanes]
        assert {t.name.rsplit("_", 1)[0] for t in workers} == lanes
        # On a thread of its own, so a close that waited for the held job still reaches the
        # cleanup that releases it.
        _, closed, _ = _in_thread(widget.close)
        assert closed.wait(_STUCK), "close waited for the check"
        for lane in (widget._evidence, widget._check_evidence):
            with pytest.raises(RuntimeError, match="closed"):
                lane.submit(EvidenceKey(0, "check", "after close"), dict)
    finally:
        release.set()
    check.join(_STUCK)
    assert checked.is_set()
    for worker in workers:
        worker.join(_STUCK)
    assert not [worker.name for worker in workers if worker.is_alive()]


def _counted_submits(monkeypatch, lane):
    """``lane.submit``, counted: a semaphore released once per submission, and the in-force
    token of each key submitted, in order."""
    submitted, tokens = threading.Semaphore(0), []
    real = lane.submit

    def counted(key, compute):
        tokens.append(key.model)
        future = real(key, compute)
        submitted.release()
        return future

    monkeypatch.setattr(lane, "submit", counted)
    return submitted, tokens


def test_closing_the_widget_stops_a_simulation_at_its_next_block(calm_session, monkeypatch):
    """``close`` returns while a check's simulation is held inside its first block, and the
    check waiting behind it answers superseded at once. Released, the simulation stops at the
    next block boundary: its worker thread ends after at most one more block, and nothing is
    cached. Mutation check: without the cancel check at each block the simulation scores every
    block and caches its levels.
    """
    monkeypatch.setattr(checks, "_SIMULATION_ROWS", 20)  # ten blocks of the 200 rows
    entered, hold, blocks = threading.Event(), threading.Event(), []
    real = checks._transforms

    def held(*a, **k):
        blocks.append(a[1])
        entered.set()
        hold.wait()  # only the cleanup below releases it
        return real(*a, **k)

    monkeypatch.setattr(checks, "_transforms", held)
    widget = calm_session.widget()
    submitted, _ = _counted_submits(monkeypatch, widget._check_evidence)
    lane = f"superglm-checks-{id(widget):x}"
    try:
        check, checked, running = _in_thread(lambda: _ask(widget, "check_qq"))
        assert entered.wait(_STUCK) and submitted.acquire(timeout=_STUCK)
        with widget._lock:
            _average(calm_session, 2)
        _, dropped, waiting = _in_thread(lambda: _ask(widget, "check_qq"))
        assert submitted.acquire(timeout=_STUCK)
        _, closed, _ = _in_thread(widget.close)
        assert closed.wait(_STUCK), "close waited for the simulation"
        assert dropped.wait(_STUCK), "the check waiting on the lane was kept"
        workers = [t for t in threading.enumerate() if t.name.rsplit("_", 1)[0] == lane]
        assert workers and all(t.is_alive() for t in workers) and len(blocks) == 1
        assert not checked.is_set()
    finally:
        hold.set()
    for worker in workers:
        worker.join(_STUCK)
    assert not [worker.name for worker in workers if worker.is_alive()]
    assert len(blocks) <= 2
    assert widget._check_replicates == {}
    check.join(_STUCK)
    assert running["value"]["status"] == "superseded"
    assert waiting["value"]["status"] == "superseded"


def _published(widget) -> dict[tuple[str, ...], int]:
    """What the widget's two check caches hold: each entry's key and its value's identity."""
    held = {("replicates", *key): id(entry[-1]) for key, entry in widget._check_replicates.items()}
    return held | {
        ("bodies", *key): id(entry[-1]) for key, entry in widget._original_checks.items()
    }


@pytest.mark.parametrize(
    "point", ["after_the_last_block", "final_scoring", "the_edited_body", "the_fitted_body"]
)
def test_a_check_closed_after_its_last_block_publishes_nothing(point, calm_session, monkeypatch):
    """Closed while a check is held after its simulation has drawn every block (once the blocks
    end, inside the final scoring, or once a body is read), the check answers superseded and
    neither cache gains an entry; closed once the blocks end, the final scoring never runs.
    Mutation checks: without the cancel check after the last block the final scoring runs;
    without the closing check before either cache is written that cache keeps an entry; without
    it before the answer the check answers completed.
    """
    entered, hold, scored, bodies = threading.Event(), threading.Event(), [], []

    def pause():
        entered.set()
        hold.wait()  # only the cleanup below releases it

    real_levels, real_blocks = checks._Scores.levels, checks._simulated_responses
    real_body = checks.check_body

    def levels(self):
        scored.append(self)
        answer = real_levels(self)
        if point == "final_scoring":
            pause()
        return answer

    def blocks(*a, **k):
        yield from real_blocks(*a, **k)
        pause()

    def body(*a, **k):
        answer = real_body(*a, **k)
        bodies.append(a[1])
        # Without an edit the one body is the edited model's; after a hand edit the fitted
        # model's body follows it.
        if len(bodies) == (2 if point == "the_fitted_body" else 1):
            pause()
        return answer

    monkeypatch.setattr(checks._Scores, "levels", levels)
    if point == "after_the_last_block":
        monkeypatch.setattr(checks, "_simulated_responses", blocks)
    if point in ("the_edited_body", "the_fitted_body"):
        monkeypatch.setattr(widget_module, "check_body", body)
    if point == "the_fitted_body":
        _average(calm_session, 2)
    widget = calm_session.widget()
    lane = f"superglm-checks-{id(widget):x}"
    try:
        check, _, answer = _in_thread(lambda: _ask(widget, "check_qq"))
        assert entered.wait(_STUCK)
        published = _published(widget)
        _, closed, _ = _in_thread(widget.close)
        assert closed.wait(_STUCK), "close waited for the check"
        workers = [t for t in threading.enumerate() if t.name.rsplit("_", 1)[0] == lane]
    finally:
        hold.set()
    for worker in workers:
        worker.join(_STUCK)
    check.join(_STUCK)
    assert answer["value"]["status"] == "superseded"
    assert _published(widget) == published
    if point == "after_the_last_block":
        assert scored == []


def test_a_check_delayed_before_the_lane_never_displaces_a_newer_one(calm_session, monkeypatch):
    """A check whose model stopped being in force while it was on its way to the check lane
    answers superseded without taking the lane's waiting slot, so the newer check waiting there
    still answers. The older one is held between its materialisation and the lane while a newer
    edit's check reaches the lane first. Mutation check: without the check of the model in
    force at admission, the older check replaces the newer one, which answers superseded.
    """
    started, release, drawn = _held_simulation(monkeypatch)
    widget = calm_session.widget()
    submitted, tokens = _counted_submits(monkeypatch, widget._check_evidence)
    materialise = widget._current_model_for_evidence
    paused, resume = threading.Event(), threading.Event()

    def pause_once(**kwargs):
        answer = materialise(**kwargs)
        if not paused.is_set():
            paused.set()
            resume.wait()  # only the test releases it
        return answer

    try:
        _, running_done, _ = _in_thread(lambda: _ask(widget, "check_qq"))
        assert started.wait(_STUCK) and submitted.acquire(timeout=_STUCK)
        monkeypatch.setattr(widget, "_current_model_for_evidence", pause_once)
        with widget._lock:
            _average(calm_session, 2)
            older = InForce.of(calm_session).token
        _, older_done, older_answer = _in_thread(lambda: _ask(widget, "check_qq"))
        assert paused.wait(_STUCK)
        with widget._lock:
            _average(calm_session, 4)
            newer = InForce.of(calm_session).token
        _, newer_done, newer_answer = _in_thread(lambda: _ask(widget, "check_qq"))
        assert submitted.acquire(timeout=_STUCK)
    finally:
        resume.set()
        release.set()
    assert older_done.wait(_STUCK) and newer_done.wait(_STUCK) and running_done.wait(_STUCK)
    answer = newer_answer["value"]
    assert "status" not in answer and answer["in_force"] == newer
    assert answer["compares_edit"] is True
    assert older_answer["value"]["status"] == "superseded"
    assert older_answer["value"]["in_force"] == older and older not in tokens
    assert drawn == [calm_session.reference_model]


def test_a_fit_replaced_while_its_check_runs_is_never_cached_under_the_old_key(calm, monkeypatch):
    """The check's simulation is keyed on the fit its request captured and runs on that same
    fit, even when the model's fit is replaced in place between the hash and the simulation:
    each simulation kept holds the levels of the fit its key names, and the fitted model's body
    is kept only while the fit it was read from stands. Mutation checks: simulating the model
    again, rather than the captured fit, keeps the new fit's levels under the old fit's key;
    keeping the fitted body without that test keeps a body read from the new fit.
    """
    lss = copy.deepcopy(calm.lss)
    session = _session(calm._replace(lss=lss))
    opened = lss._require_fitted()
    swapped = _with_covariance(lss, 9.0)
    real = widget_module._check_signature
    hashed = []

    def swap_after_hashing(fit):
        signature = real(fit)
        # The first hash on the check lane, the replicate cache's: the job's key was hashed
        # from the same captured fit before the job was admitted.
        on_the_lane = threading.current_thread().name.startswith("superglm-checks")
        if on_the_lane and not hashed:
            lss._model = swapped  # a refit in place, between the hash and the simulation
        if on_the_lane:
            hashed.append(fit)
        return signature

    monkeypatch.setattr(widget_module, "_check_signature", swap_after_hashing)
    try:
        widget = session.widget()
        _average(session, 6)
        assert _ask(widget, "check_qq")["status"] == "superseded"
        assert hashed and lss._require_fitted() is swapped
        fits = {real(opened): opened, real(swapped): swapped}
        assert widget._check_replicates
        for (signature, inputs), _, dataset, replicates in widget._check_replicates.values():
            kept = null_replicates(lss, dataset, inputs=inputs, fitted=fits[signature])
            assert replicates.levels == kept.levels
        other = null_replicates(lss, dataset, inputs=inputs, fitted=swapped)
        assert other.levels != replicates.levels
        assert widget._original_checks == {}
    finally:
        _close_widgets(session)


def _with_covariance(lss, scale: float):
    """``lss``'s fit with its coefficients and ``scale`` times its covariance."""
    fitted = lss._require_fitted()
    state = fitted.fit_state
    covariance = scale * state.inference.covariance
    state = dataclasses.replace(
        state,
        inference=dataclasses.replace(state.inference, covariance=covariance),
        result=dataclasses.replace(state.result, covariance=covariance),
    )
    return dataclasses.replace(fitted, _fit_state=state)


def test_a_refit_that_moves_only_the_covariance_is_drawn_again(calm):
    """Both caches warm, then the fit replaced in place by one with the same coefficients and
    another covariance: each check answers as a fresh widget does. Mutation check: keyed by the
    scoring signature alone, the caches serve the old covariance's levels."""
    lss = copy.deepcopy(calm.lss)
    session = _session(calm._replace(lss=lss))
    try:
        widget = session.widget()
        for report in CHECK_REPORTS:
            _ask(widget, report)
        _average(session, 6)
        before = {report: _ask(widget, report) for report in CHECK_REPORTS}
        lss._model = _with_covariance(lss, 9.0)
        coefficients = lss._require_fitted().coefficients
        assert np.array_equal(coefficients, calm.lss._require_fitted().coefficients)
        fresh = session.widget()
        for report in CHECK_REPORTS:
            answer = _ask(widget, report)
            assert answer == _ask(fresh, report)
            assert answer["compares_edit"] is True
        assert answer["models"]["original"] != before[report]["models"]["original"]
    finally:
        _close_widgets(session)


def _swapped_design_session():
    """Two Gaussian fits whose training labels and reference levels are swapped, so their
    training designs, coefficients and covariances are identical and their held-out designs
    are not, and a session opened on the first."""
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"g": rng.choice(["a", "b"], 300)})
    y = np.where(X["g"] == "b", 1.0, 0.0) + rng.standard_normal(300)
    family = GaussianLS()
    fit, swapped = X.iloc[:200], X.iloc[:200].replace({"g": {"a": "b", "b": "a"}})
    first = SuperLSS(family, family.location(cat("g", base="a")), family.scale()).fit(fit, y[:200])
    second = SuperLSS(family, family.location(cat("g", base="b")), family.scale()).fit(
        swapped, y[:200]
    )
    signature = widget_module._check_signature
    assert signature(first._require_fitted()) == signature(second._require_fitted())
    session = EditorSession.from_model(
        first,
        train_data=(fit, y[:200]),
        validation_data=(X.iloc[200:].reset_index(drop=True), y[200:]),
    )
    return first, second, session


def test_a_fit_with_the_same_arrays_and_another_design_is_drawn_again():
    """Two Gaussian fits whose training labels and reference levels are swapped have the same
    design on their training rows, so the same coefficients and covariance, and other designs
    on the held-out rows. With the caches warm on the first, the second put in force answers
    each check as a fresh widget does, and so does the opened model refitted in place to a copy
    of the second's fit. Mutation checks: a simulation read on the signature alone, without the
    captured fit's identity, serves the first fit's levels; a fitted body read so serves the
    first fit's body."""
    first, second, session = _swapped_design_session()
    try:
        widget = session.widget()
        before = {report: _ask(widget, report) for report in CHECK_REPORTS}
        session.replace_in_force_model(second)
        fresh = session.widget()
        after = {report: _ask(widget, report) for report in CHECK_REPORTS}
        for report in CHECK_REPORTS:
            assert after[report] == _ask(fresh, report) and after[report]["compares_edit"]
        level = after["check_qq"]["models"]["edited"]["local_level"]
        assert level != before["check_qq"]["models"]["edited"]["local_level"]
        # The opened model refitted in place: the fitted half is read from the new fit.
        first._model = dataclasses.replace(second._require_fitted())
        fresh = session.widget()
        for report in CHECK_REPORTS:
            answer = _ask(widget, report)
            assert answer == _ask(fresh, report)
            assert answer["models"]["original"] != after[report]["models"]["original"]
    finally:
        _close_widgets(session)


@pytest.mark.parametrize("refit", ["kept", "undone"])
def test_a_comparison_never_mixes_two_fits_of_the_opened_model(refit, calm, monkeypatch):
    """After a structural edit a check compares the refit with the opened model, whose fit the
    request captured. The opened model is refitted in place while the edited model is simulated.
    Kept, the fit compared is no longer the opened model's in force, so the answer is
    superseded; undone before the answer, the fitted body is the captured fit's alone, its
    statistics and its band together. Mutation checks: without the test of the opened model's
    fit at the answer, the kept refit answers with a fit no longer in force; scoring the fitted
    body from the opened model's live fit mixes the refit's statistics with the captured fit's
    band.
    """
    lss = copy.deepcopy(calm.lss)
    session = _session(calm._replace(lss=lss))
    opened = lss._require_fitted()
    refitted = (
        _gamma_spec()
        .fit(calm.train.X.iloc[:400], calm.train.y[:400], lambdas={"mean:x#wiggle": LAMBDA})
        ._require_fitted()
    )
    real_draw, real_body = checks.null_replicates, checks.check_body
    swaps = []

    def draw(model, *a, **k):
        if model is not session.reference_model and not swaps:
            lss._model = refitted  # a refit in place, during the edited model's simulation
            swaps.append(model)
        return real_draw(model, *a, **k)

    def body(report, model, *a, **k):
        answer = real_body(report, model, *a, **k)
        if model is session.reference_model and refit == "undone":
            lss._model = opened
        return answer

    monkeypatch.setattr(widget_module, "null_replicates", draw)
    monkeypatch.setattr(widget_module, "check_body", body)
    try:
        widget = session.widget()
        session.replace_with_knots("mean:x", {"count": 5, "strategy": "uniform"})
        reference = session.reference_model
        assert session.model is not reference
        answer = _ask(widget, "check_qq")
        assert swaps
        if refit == "kept":
            assert lss._require_fitted() is refitted
            assert answer["status"] == "superseded"
            return
        assert lss._require_fitted() is opened
        assert "status" not in answer and answer["compares_edit"] is True
        split, inputs = session._evaluation_data["validation"], ["x", "g"]
        band = real_draw(reference, split, inputs=inputs)
        clean = real_body("check_qq", reference, split, inputs=inputs, replicates=band)
        assert answer["models"]["original"] == clean
        lss._model = refitted
        mixed = real_body("check_qq", reference, split, inputs=inputs, replicates=band)
        assert mixed != clean  # the refit's statistics differ, so a mixed body is seen
    finally:
        lss._model = opened
        _close_widgets(session)


def test_a_request_after_a_refit_of_the_opened_model_shares_no_earlier_work(calm, monkeypatch):
    """After a structural edit a first check is held in its simulation, the opened model is
    refitted in place, and a second check arrives for the same edited model. The first answers
    superseded; the second answers with the opened model's body read from the refit, as a
    clean calculation on that fit gives. Mutation check: a check job keyed without the opened
    model's fit lets the second request share the first job and return its body, read from the
    fit that was replaced.
    """
    lss = copy.deepcopy(calm.lss)
    session = _session(calm._replace(lss=lss))
    opened = lss._require_fitted()
    refitted = (
        _gamma_spec()
        .fit(calm.train.X.iloc[:400], calm.train.y[:400], lambdas={"mean:x#wiggle": LAMBDA})
        ._require_fitted()
    )
    real_draw, real_body = checks.null_replicates, checks.check_body
    first = second = None
    try:
        widget = session.widget()
        session.replace_with_knots("mean:x", {"count": 5, "strategy": "uniform"})
        reference = session.reference_model
        assert session.model is not reference
        started, release, _ = _held_simulation(monkeypatch)
        coordinator = widget._check_evidence
        real_submit, submitted = coordinator.submit, []
        second_submitted = threading.Event()

        def submit(key, compute):
            work = real_submit(key, compute)
            submitted.append(key)
            if len(submitted) == 2:
                second_submitted.set()
            return work

        monkeypatch.setattr(coordinator, "submit", submit)
        first = _in_thread(lambda: _ask(widget, "check_qq"))
        assert started.wait(_STUCK), "the first check never reached its simulation"
        lss._model = refitted  # a refit in place while the first check is simulated
        second = _in_thread(lambda: _ask(widget, "check_qq"))
        assert second_submitted.wait(_STUCK), "the second check never reached the lane"
        release.set()
        assert first[1].wait(_STUCK) and second[1].wait(_STUCK), "a check never answered"
        assert first[2]["value"]["status"] == "superseded"
        answer = second[2]["value"]
        assert "status" not in answer and answer["compares_edit"] is True
        split, inputs = session._evaluation_data["validation"], ["x", "g"]
        band = real_draw(reference, split, inputs=inputs, fitted=refitted)
        clean = real_body(
            "check_qq", reference, split, inputs=inputs, replicates=band, fitted=refitted
        )
        assert answer["models"]["original"] == clean
        band = real_draw(reference, split, inputs=inputs, fitted=opened)
        stale = real_body(
            "check_qq", reference, split, inputs=inputs, replicates=band, fitted=opened
        )
        assert stale != clean  # the replaced fit's body differs, so a shared job is seen
    finally:
        if first is not None or second is not None:
            release.set()
        lss._model = opened
        _close_widgets(session)


def test_a_check_after_a_refit_to_the_same_arrays_and_another_design_shares_no_job(monkeypatch):
    """The second fit put in force, a first check is held in its simulation, the opened model
    is refitted in place to a copy of the second's fit, whose arrays equal the first's, and a
    second check arrives for the same edited model. The two land on separate jobs: the first
    answers superseded, the second as a fresh widget does. Mutation check: a job key that names
    the opened model's fit by its signature alone lets the second request share the first job
    and return the body read from the replaced fit."""
    first, second, session = _swapped_design_session()
    opened = first._require_fitted()
    one = two = None
    try:
        widget = session.widget()
        session.replace_in_force_model(second)
        started, release, _ = _held_simulation(monkeypatch)
        coordinator = widget._check_evidence
        real_submit, submitted = coordinator.submit, []
        second_submitted = threading.Event()

        def submit(key, compute):
            work = real_submit(key, compute)
            submitted.append(key)
            if len(submitted) == 2:
                second_submitted.set()
            return work

        monkeypatch.setattr(coordinator, "submit", submit)
        one = _in_thread(lambda: _ask(widget, "check_qq"))
        assert started.wait(_STUCK), "the first check never reached its simulation"
        first._model = dataclasses.replace(second._require_fitted())  # a refit in place
        two = _in_thread(lambda: _ask(widget, "check_qq"))
        assert second_submitted.wait(_STUCK), "the second check never reached the lane"
        release.set()
        assert one[1].wait(_STUCK) and two[1].wait(_STUCK), "a check never answered"
        assert one[2]["value"]["status"] == "superseded"
        answer = two[2]["value"]
        assert "status" not in answer and answer["compares_edit"] is True
        assert answer == _ask(session.widget(), "check_qq")
        assert submitted[0] != submitted[1]
    finally:
        if one is not None or two is not None:
            release.set()
        first._model = opened
        _close_widgets(session)


def test_a_training_only_session_keeps_the_known_parameter_bands(calm):
    """A session opened with train_data alone reads its checks on the rows the model was fitted
    on. Mutation check: deciding held out by ``source == "retained_fit_data"`` simulates them."""
    session = EditorSession.from_model(calm.lss, train_data=(calm.train.X, calm.train.y))
    try:
        widget = session.widget()
        for report in CHECK_REPORTS:
            payload = _ask(widget, report)
            assert payload["split"]["name"] == "train"
            body = payload["models"]["edited"]
            assert body["available"] is True
            assert body["level_source"] == "known" and body["n_draws"] == 0
    finally:
        _close_widgets(session)


def test_a_superglm_session_offers_no_checks_and_says_why(glm_session):
    widget = glm_session.widget()
    assert widget._state()["checks"] == []
    payload = _ask(widget, "check_qq")
    assert payload["available"] is False
    assert payload["reason"] == "This check is available for SuperLSS models."


def _reports(session: EditorSession) -> dict[str, Any]:
    widget = session.widget()
    try:
        answers = {report: _ask(widget, report) for report in FIXTURE_REPORTS}
    finally:
        widget.close()
    return {
        report: {key: value for key, value in answer.items() if key not in _WIDGET_FIELDS}
        for report, answer in answers.items()
    }


def _assess_checks_fixture(calm: Case, wrong: Case, wrong_mean: Case) -> dict[str, Any]:
    """PR A's four check payloads the editor's Assess graphs draw, by case.

    ``calm``, ``wrong`` and ``wrong_mean`` read the validation split (simulated levels), where
    ``wrong`` flags the distribution and calibration checks and ``wrong_mean`` actual over
    expected; ``edited`` is the calm
    fit with ``mean:x``'s curve scaled by half about its mean, an edit every check can see, with
    the fitted model beside it; ``train`` is the calm fit on the rows it was fitted on (known
    levels).
    """
    edited = _session(calm)
    curve = edited.terms["mean:x"].edited_log_effect
    edited.set_values("mean:x", np.arange(curve.size), curve.mean() + 0.5 * (curve - curve.mean()))
    train = {
        report: check_report_payload(
            report,
            dataset=calm.train,
            compares_edit=False,
            edited=check_body(report, calm.lss, calm.train, inputs=["x", "g"]),
            original=None,
        )
        for report in FIXTURE_REPORTS
    }
    cases = {
        "calm": _reports(_session(calm)),
        "wrong": _reports(_session(wrong)),
        "wrong_mean": _reports(_session(wrong_mean)),
        "edited": _reports(edited),
        "train": train,
    }
    fixture = json.loads(json.dumps(cases, allow_nan=False))
    for payloads in fixture.values():
        for payload in payloads.values():
            del payload["split"]["rows_id"]  # an identity within one process, not data
    return fixture


def _assert_close_json(stored: Any, fresh: Any, path: str = "$", scale: float | None = None):
    """Floats within ``1e-9 M``, ``M`` the largest magnitude of their list; the rest equal.

    The simulated levels pass through BLAS, so their last bits differ by OpenBLAS kernel;
    ``1e-9`` relative is the accepted across-kernel difference.
    """
    if isinstance(stored, dict):
        assert isinstance(fresh, dict) and stored.keys() == fresh.keys(), path
        for key in stored:
            _assert_close_json(stored[key], fresh[key], f"{path}.{key}")
    elif isinstance(stored, list):
        assert isinstance(fresh, list) and len(stored) == len(fresh), path
        numbers = [abs(x) for x in stored if type(x) is float]
        largest = max(numbers, default=0.0)
        for i, (a, b) in enumerate(zip(stored, fresh, strict=True)):
            _assert_close_json(a, b, f"{path}[{i}]", largest)
    elif type(stored) is float and type(fresh) is float:
        bound = 1e-9 * (abs(stored) if scale is None else max(scale, abs(stored)))
        assert abs(stored - fresh) <= bound, (path, stored, fresh)
    else:
        assert type(stored) is type(fresh) and stored == fresh, (path, stored, fresh)


def test_the_assess_checks_fixture_is_current(calm, wrong, wrong_mean):
    stored = json.loads(FIXTURE.read_text(encoding="utf-8"))
    fresh = _assess_checks_fixture(calm, wrong, wrong_mean)
    assert {case["check_qq"]["models"]["edited"]["level_source"] for case in fresh.values()} == {
        "simulated",
        "known",
    }
    _assert_close_json(stored, fresh)
    # The edit shows on all four checks, so the compare overlay has two series to tell apart.
    edited, fitted = (
        {report: body["models"][side] for report, body in fresh["edited"].items()}
        for side in ("edited", "original")
    )
    assert edited["check_pit"]["counts"] != fitted["check_pit"]["counts"]
    ratios = [
        abs(a - b)
        for ours, theirs in zip(
            edited["check_ae"]["tables"], fitted["check_ae"]["tables"], strict=True
        )
        for a, b in zip(ours["ratio"], theirs["ratio"], strict=False)
        if a is not None and b is not None
    ]
    assert max(ratios) >= 0.05
    observed = zip(edited["check_qq"]["observed"], fitted["check_qq"]["observed"], strict=True)
    assert max(abs(a - b) for a, b in observed) >= 0.05
    shares = (
        body["check_calibration"]["quantiles"]["realised_exceedance"] for body in (edited, fitted)
    )
    assert next(shares) != next(shares)


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        _assess_checks_fixture(_calm_case(), _wrong_case(), _wrong_mean_case()),
        indent=1,
        sort_keys=True,
        allow_nan=False,
    )
    FIXTURE.write_text(text + "\n", encoding="utf-8")


def test_a_qq_level_below_the_normal_range_given_as_a_number_draws_its_edges():
    """A local level of 1e-322, given as a number rather than its log: its band edges are
    found in logs, as the same level given by its log is, so the edges are finite and the
    points at -40 and +40 leave the band. Demonstration: at 0c73636d1 the number path read the
    band's probabilities, which round to 0, and sent both outer edges as null with 0 outside."""
    n = 100
    z = special.ndtri((np.arange(1, n + 1) - 0.5) / n)
    z[0], z[-1] = -40.0, 40.0
    by_number = qq_from_residuals(z, local_level=1e-322)
    by_log = qq_from_residuals(z, local_level=math.log(1e-322), log=True)
    json.dumps(by_number, allow_nan=False)
    assert by_number["outside"] == by_log["outside"] == 2
    np.testing.assert_array_equal(by_number["band_upper"], by_log["band_upper"])
    np.testing.assert_array_equal(by_number["band_lower"], by_log["band_lower"])


def test_a_replicate_level_reads_the_upper_tail_of_a_residual_whose_pit_rounds_to_one():
    """Ninety-nine replicates of 30 residuals, twenty with their largest at 9 standard
    deviations, whose PIT rounds to 1. Each replicate's Q-Q statistic, and each worm panel's,
    reads that residual's upper tail from the residual itself, so Barnard's level is the 5th
    smallest of the statistics read from SciPy's Beta law at both tails, about ``7e-18``, not 0.

    Demonstration: at f16f470f5 the replicates carried clipped PITs, and a worm panel read its
    block as PITs. Mutation check: reading the levels from the PIT alone reads those twenty
    statistics as 0, and the level as 0.
    """
    z = np.sort(np.random.default_rng(8).normal(size=(99, 30)), axis=1)
    z[:20, -1] = 9.0
    assert np.all(special.ndtr(z[:20, -1]) == 1.0)
    scores = checks._Scores(
        quantiles=z,
        statistics={"check_pit": None, "check_calibration": None, "check_ae": None},
        counts=np.zeros((99, 20), dtype=np.int64),
        totals={},
        log_statistics={"check_pit": None, "check_calibration": None},
    )
    expected = monte_carlo_level(_direct_qq_levels(z), alpha=checks.CHECK_ALPHA)
    assert 0.0 < expected < 1e-16
    assert scores.levels()[0]["check_qq"] == expected
    assert checks._panel_levels([z], log=False) == expected


def test_a_replicate_level_reads_the_lower_tail_of_a_residual_whose_pit_underflows():
    """Ninety-nine replicates of 30 residuals, twenty with their least between -38.4 and -37.7
    standard deviations, where ``ndtr`` rounds ``Phi(z)`` to 0. Each of those replicates'
    statistic is its least point's two-sided tail, ``2 (1 - (1 - Phi(z))^30)``, whose log is
    ``log 60 + log Phi(z)`` to float64, ``log Phi(z)`` SciPy's ``log_ndtr``; every other point and
    replicate lies far above it. Barnard's level at 99 replicates is the 5th smallest, read in
    logs, by Q-Q's replicates and by a worm panel alike.

    Demonstration: at 3205a31ff each such tail was read at ``2**-1074``, so the level sat at
    ``log 60 - 744.44`` wherever the twenty residuals lay. Mutation check: reading ``pit`` as
    ``2**-1074`` where ``ndtr`` rounds to 0, and the lower tail as its log, does the same.
    """
    z = np.sort(np.random.default_rng(8).normal(size=(99, 30)), axis=1)
    z[:20, 0] = np.linspace(-38.4, -37.7, 20)
    assert np.all(special.ndtr(z[:20, 0]) == 0.0)
    expected = np.sort(math.log(60.0) + special.log_ndtr(z[:20, 0]))[4]
    scores = checks._Scores(
        quantiles=z,
        statistics={"check_pit": None, "check_calibration": None, "check_ae": None},
        counts=np.zeros((99, 20), dtype=np.int64),
        totals={},
        log_statistics={"check_pit": None, "check_calibration": None},
    )
    assert scores.levels()[1]["check_qq"] == pytest.approx(expected, rel=1e-12)
    assert checks._panel_levels([z], log=True) == pytest.approx(expected, rel=1e-12)


def test_null_replicates_keep_their_transforms_beside_their_residuals(calm):
    """Five replicates of the calm split: ``transforms`` are each replicate's randomised and
    clipped PITs, a read-only ``(5, occurrences)`` block as callers had it, beside
    ``quantiles``, their residuals. Every transform of this well-fitted split lies inside the
    clip, where the residual is ``ndtri`` of it.

    Demonstration: at 3205a31ff ``transforms`` was ``None``. Mutation check: dropping it from
    ``null_replicates`` does the same.
    """
    replicates = null_replicates(calm.lss, calm.validation, inputs=["x", "g"], n_draws=5)
    transforms, quantiles = replicates.transforms, replicates.quantiles
    assert transforms.shape == quantiles.shape == (5, len(calm.validation.y))
    assert not transforms.flags.writeable and not quantiles.flags.writeable
    assert np.all((transforms > 1e-12) & (transforms < 1.0 - 1e-12))
    np.testing.assert_array_equal(quantiles, special.ndtri(transforms))
