"""Tests for ``SuperLSS.sandwich_covariance``: values, inference readers and refusals.

Checks parity with ``SuperGLM`` on equivalent single-predictor models and against numerical
central-difference scores of SciPy densities on multi-parameter models with curves.
"""

from __future__ import annotations

import pickle
import tracemalloc
from functools import cache, partial

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import superglm as sg

from ._prediction_reference import designs_by_predict, errors_of, said_by
from .test_distributional_separation import _separated_tweedie_fixture, _tweedie_model


def _patients(n=1500, clinics=40, seed=0):
    """Simulate clustered clinic visits with shared cluster effects in both mean and spread."""
    rng = np.random.default_rng(seed)
    clinic = rng.integers(0, clinics, n)
    dose = rng.normal(size=clinics)[clinic] + 0.5 * rng.normal(size=n)
    X = pd.DataFrame({"dose": dose, "age": rng.uniform(0, 1, n), "ward": rng.choice([*"abc"], n)})
    level = rng.normal(0, 0.3, clinics)[clinic]
    return X, np.exp(0.6 + 0.2 * dose + np.sin(5 * X.age) * 0.3 + level), clinic, rng


_SAME = {
    "poisson": (sg.PoissonLS, "mean", lambda rng, mean: rng.poisson(mean).astype(float)),
    "gamma": (sg.GammaLS, "mean", lambda rng, mean: rng.gamma(2.0, mean / 2.0)),
    "gaussian": (sg.GaussianLS, "location", lambda rng, mean: rng.normal(mean, 1.0 + mean)),
}


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("law", _SAME)
def test_the_means_errors_are_superglms_where_the_spread_is_constant(law, weighted):
    family, mean, drawn = _SAME[law]
    X, level, clinic, rng = _patients()
    y, terms = drawn(rng, level), lambda: [sg.term("dose", sg.Numeric()), sg.cat("ward")]
    options = {"weight_semantics": "frequency"} if weighted else {}
    weight = rng.integers(0, 4, len(y)).astype(float) if weighted else None
    lss = sg.SuperLSS(family(), **{mean: terms()}, **options).fit(X, y, sample_weight=weight)
    glm = sg.SuperGLM(family=law, terms=terms(), selection_penalty=0.0, **options)
    glm.fit(X, y, sample_weight=weight)
    for cluster in (None, clinic):
        own, theirs = lss.sandwich_covariance(cluster), glm.sandwich_covariance(cluster)
        p = len(theirs.se)
        np.testing.assert_allclose(own.se[:p], theirs.se, rtol=1e-4)
        assert (own.method_label, own.n_units) == (theirs.method_label, theirs.n_units)
        # The spread's coefficient is one more parameter in the small-sample factor.
        corrected = lss.sandwich_covariance(cluster, correction=True)
        wanted = glm.sandwich_covariance(cluster, correction=True).correction_factor
        left = own.n_units - p
        size = wanted * left / (left - (own.n_params - p))
        assert corrected.correction_factor == pytest.approx(size)
        np.testing.assert_allclose(corrected.se, own.se * np.sqrt(size), rtol=1e-12)


def _hurdle(y, mean, zero):
    count = stats.poisson.logpmf(y, mean) - np.log(-np.expm1(-mean))
    return np.where(y == 0, np.log(zero), np.log1p(-zero) + count)


_LAWS = {
    "gaussian": (sg.GaussianLS(), stats.norm.logpdf),
    "gamma": (sg.GammaLS(), lambda y, m, cv: stats.gamma.logpdf(y, cv**-2.0, scale=m * cv**2)),
    "hurdle": (sg.Hurdle(sg.PoissonLS()), _hurdle),
}


@cache
def _modelled(law):
    """Fit a multi-parameter model with a fixed-smoothing spline and categorical terms."""
    X, level, clinic, rng = _patients()
    y = {
        "gaussian": lambda: rng.normal(level, np.exp(0.3 * X.dose)),
        "gamma": lambda: rng.gamma(2.0, level / 2.0),
        "hurdle": lambda: rng.poisson(level) * (rng.uniform(size=len(X)) > 0.2) * 1.0,
    }[law]()
    family = _LAWS[law][0]
    first, second = (parameter.name for parameter in family.parameters)
    terms = {first: [sg.term("dose", sg.Numeric()), sg.s("age", k=7)], second: ["dose"]}
    terms[second] = [sg.term("dose", sg.Numeric()), sg.cat("ward")]
    model = sg.SuperLSS(family, **terms).fit(X, y, lambdas={f"{first}:age#wiggle": 2.0})
    return model, X, y, clinic


def _derivative(of, at, k, step=2e-3):
    """Compute fourth-order central differences of ``of`` with respect to column ``k`` of ``at``."""
    move = np.zeros(at.shape[1])
    move[k] = step
    near, far = of(at + move) - of(at - move), of(at + 2 * move) - of(at - 2 * move)
    return (8.0 * near - far) / (12.0 * step)


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("law", _LAWS)
def test_every_parameters_errors_are_the_sandwich_of_numerical_scores(law, clustered):
    model, X, y, clinic = _modelled(law)
    fitted, density = model._require_fitted(), _LAWS[law][1]
    parts = fitted.layout.predictors
    design = list(designs_by_predict(model, X).values())

    def row(eta):
        return density(y, *(part.link.inverse(eta[:, k]) for k, part in enumerate(parts)))

    eta = model.predict_link(X).to_numpy()
    scores, curvature = [], []
    for k, own in enumerate(design):
        scores.append(_derivative(row, eta, k)[:, None] * own)
        second = [
            _derivative(lambda at, k=k: _derivative(row, at, k), eta, j) for j in range(len(parts))
        ]
        curvature.append([own.T @ (w[:, None] * other) for w, other in zip(second, design)])
    penalty = np.asarray(fitted.result.penalty)
    bread = np.linalg.inv(penalty - np.block(curvature))
    units = np.hstack(scores)
    if clustered:
        units = pd.DataFrame(units).groupby(clinic).sum().to_numpy()
    units = units - units.mean(axis=0)
    wanted = bread @ (units.T @ units + penalty) @ bread
    shown = model.sandwich_covariance(clinic if clustered else None)
    size = np.sqrt(np.outer(np.diag(wanted), np.diag(wanted)))
    np.testing.assert_allclose(shown.covariance / size, wanted / size, atol=2e-5)
    np.testing.assert_allclose(shown.se, np.sqrt(np.diag(wanted)), rtol=2e-5)


@pytest.mark.parametrize("clustered", [False, True])
def test_a_frequency_row_is_its_copies_and_chunks_change_nothing(clustered):
    X, level, clinic, rng = _patients(600)
    y, copies = rng.gamma(2.0, level / 2.0), rng.integers(0, 4, 600)
    at = np.repeat(np.arange(600), copies)

    def errors(rows, weight, **options):
        terms = {"mean": [sg.s("age", k=6)], "scale": [sg.term("dose", sg.Numeric())]}
        model = sg.SuperLSS(sg.GammaLS(), **terms, weight_semantics="frequency")
        model.fit(X.iloc[rows], y[rows], sample_weight=weight, lambdas={"mean:age#wiggle": 2.0})
        return model.sandwich_covariance(clinic[rows] if clustered else None, **options)

    whole, spread = errors(np.arange(600), copies.astype(float)), errors(at, None)
    np.testing.assert_allclose(whole.se, spread.se, rtol=1e-6)
    assert whole.n_units == spread.n_units == len(at) and whole.centered
    small = errors(np.arange(600), copies.astype(float), max_memory="48KB")
    assert small.telemetry.n_chunks > whole.telemetry.n_chunks
    np.testing.assert_allclose(small.se, whole.se, rtol=1e-9)
    refused = errors(np.arange(600), copies.astype(float), max_memory="1KB")
    assert refused.unavailable_reason == "workspace_budget_exceeded"


@pytest.mark.pins_behaviour
def test_a_scale_s_robust_error_is_that_of_the_contrasts_the_means_leave():
    """Pins that row- and cluster-robust standard errors of a REML scale match the closed-form pair-contrast errors (0.0399 here, rather than 0.0812 from uncorrected likelihood scores at the REML sigma).

    Fifty pairs with one mean each leave one contrast per pair with log-sigma score ``q - 1``, and frequency weights match replicated rows.
    """
    rng, pair = np.random.default_rng(555), np.repeat(np.arange(50), 2)
    gap, blocks = rng.uniform(0.5, 1.5, 50), np.repeat(np.arange(20), [1, 4] * 10)
    y = (rng.normal(size=50)[:, None] + gap[:, None] * [-1.0, 1.0]).ravel()
    X, score = pd.DataFrame({"g": pair.astype(str)}), gap**2 / np.mean(gap**2) - 1.0

    def errors(rows, weight=None):
        family, terms = sg.GaussianLS(scale_floor=0.0), {"location": [sg.cat("g")]}
        model = sg.SuperLSS(family, **terms, weight_semantics="frequency")
        model.fit_reml(X.iloc[rows], y[rows], sample_weight=weight)
        clusters = pair[rows], blocks[pair[rows]], None
        return [model.sandwich_covariance(cluster).se[-1] for cluster in clusters]

    # Each row of a pair carries half of its contrast's score.
    units = score, np.bincount(blocks, score), np.repeat(score / 2.0, 2)
    wanted = [np.linalg.norm(own) / 100.0 for own in units]
    np.testing.assert_allclose(errors(np.arange(100)), wanted, rtol=1e-4)
    copies = np.tile([1, 3, 2, 1], 25)
    spread = errors(np.repeat(np.arange(100), copies))
    np.testing.assert_allclose(errors(np.arange(100), copies.astype(float)), spread, rtol=1e-4)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("law", ["gamma", "log-normal", "tweedie", "size", "tail shape"])
def test_a_held_parameter_s_scores_add_up_to_zero_where_fit_reml_ends(law):
    """Pins that criterion-adjusted row scores for held scales, sizes and tail shapes sum to zero at the ``fit_reml()`` optimum.

    Because the scores are already centred, ``sandwich_covariance(center="none")`` matches ``center="mean"`` beside forty group means.
    """
    X, level, clinic, rng = _patients(600)
    family, y = {
        "gamma": lambda: (sg.GammaLS(), rng.gamma(2.0, level / 2.0)),
        "log-normal": lambda: (sg.LogNormalLS(), level * np.exp(0.6 * rng.normal(size=600))),
        "tweedie": lambda: (sg.TweedieLSS(), rng.poisson(level) * rng.gamma(2.0, 0.5, 600)),
        "size": lambda: (sg.NegativeBinomialLS(), 1.0 * rng.poisson(rng.gamma(2.0, level / 2.0))),
        "tail shape": lambda: (sg.GeneralizedParetoLSS(), level * rng.pareto(3.0, 600)),
    }[law]()
    first, second = (parameter.name for parameter in family.parameters[:2])
    model = sg.SuperLSS(family, **{first: [sg.cat("clinic")], second: [sg.cat("ward")]})
    model.fit_reml(X.assign(clinic=clinic.astype(str)), y)
    raw, centred = (model.sandwich_covariance(center=center).se for center in ("none", "mean"))
    np.testing.assert_allclose(raw[40:43], centred[40:43], rtol=1e-5)


def test_every_reader_reads_the_robust_errors():
    model, X, y, clinic = _modelled("gaussian")
    robust = model.sandwich_covariance(clinic)
    V, rows = robust.covariance, X.iloc[:50]
    designs = designs_by_predict(model, rows)
    slices = {
        part.name: part.coefficient_slice for part in model._require_fitted().layout.predictors
    }
    wanted = {name: errors_of(T, V[slices[name], slices[name]]) for name, T in designs.items()}
    _, errors = model.predict_link(rows, se_fit=True, covariance=robust)
    np.testing.assert_allclose(errors, pd.DataFrame(wanted), rtol=1e-9)
    mean = model.mean_interval(rows, covariance=robust)
    half = stats.norm.ppf(0.975) * wanted["location"]
    np.testing.assert_allclose(mean["mean_upper"] - mean["mean"], half, rtol=1e-6)
    _, parts = model.term_contributions(rows, reference=None, se_fit=True, covariance=robust)
    ward = model.term_inference("scale", "ward", covariance=robust, simultaneous=False)
    at = pd.Index(ward.levels).get_indexer(rows.ward)
    np.testing.assert_allclose(parts["scale", "ward"], ward.se[at], rtol=1e-9)
    draws = model.posterior_draws(4000, covariance=robust)
    assert draws.covariance_kind == ward.covariance_kind == "robust"
    np.testing.assert_allclose(draws.coefficients.std(axis=0), robust.se, rtol=0.06)


def test_the_summary_tests_what_a_robust_covariance_can_and_names_it():
    model, _, _, clinic = _modelled("gaussian")
    robust = model.sandwich_covariance(clinic)
    table, names = model.summary(covariance=robust), model.result_.coefficient_names
    shown = table.set_index(["parameter", "term"])
    slope = names.index("location:dose")
    assert shown.se["location", "dose"] == pytest.approx(robust.se[slope], rel=1e-12)
    block = [k for k, name in enumerate(names) if name.startswith("scale:ward")]
    beta = np.asarray(model.result_.coefficients)[block]
    wald = beta @ np.linalg.solve(robust.covariance[np.ix_(block, block)], beta)
    assert shown.statistic["scale", "ward"] == pytest.approx(wald, rel=1e-9)
    own = model.term_test("scale", "ward", covariance=robust)
    assert own.p_value == pytest.approx(stats.chi2.sf(wald, len(block)), rel=1e-9)
    # A penalised curve's test is the Bayesian covariance's: withheld, as in ``SuperGLM``.
    assert np.isnan(shown.p_value["location", "age"]) and "robust" in shown.note["location", "age"]
    text = str(table)
    assert robust.method_label in text and "No. Clusters" in text
    assert "corrected" not in text and "unavailable" not in text


def test_robust_errors_are_not_called_too_narrow():
    """Robust covariance suppresses the model-based excess-spread warning across all readers."""
    X, level, _, rng = _patients()
    y = level * np.exp(rng.normal(0, 1.2, len(X)))
    model = sg.SuperLSS(sg.GammaLS(), mean=[sg.term("dose", sg.Numeric())]).fit(X, y)
    robust = model.sandwich_covariance()
    kinds, readers = (
        ("fixed", robust),
        [
            lambda c: str(model.summary(covariance=c)),
            lambda c: model.summary(covariance=c).note.tolist(),
            lambda c: model.predict_link(X, se_fit=True, covariance=c),
            lambda c: model.term_contributions(X, reference=None, se_fit=True, covariance=c),
            lambda c: model.mean_interval(X, covariance=c),
            lambda c: model.posterior_bounds(X, "mean", covariance=c, n_draws=50),
        ],
    )
    for read in readers:
        told = [f"{value} {said}" for value, said in (said_by(partial(read, c)) for c in kinds)]
        assert ["too narrow" in " ".join(text.split()) for text in told] == [True, False]


def test_what_the_fit_does_not_determine_stays_blank():
    X, level, clinic, rng = _patients()
    X["twice"], X["bare"] = 2.0 * X.dose, np.where(np.arange(len(X)) < 30, "none", X.ward)
    y = rng.poisson(level) * (X.bare != "none") * 1.0
    terms = [
        sg.term("dose", sg.Numeric()),
        sg.term("twice", sg.Numeric()),
        sg.cat("bare", base="a"),
    ]
    model, _ = said_by(lambda: sg.SuperLSS(sg.NegativeBinomialLS(), mean=terms).fit(X, y))
    robust, names = model.sandwich_covariance(clinic), model.result_.coefficient_names
    blank = {name for name, error in zip(names, robust.se, strict=True) if np.isnan(error)}
    at = X.bare.drop_duplicates().sort_values().tolist()
    assert at == ["a", "b", "c", "none"]
    assert blank == {"mean:dose", "mean:twice", names[5]}
    table, _ = said_by(lambda: model.summary(covariance=robust).set_index("term"))
    plain, _ = said_by(lambda: model.summary().set_index("term"))
    np.testing.assert_array_equal(np.isnan(table.se), np.isnan(plain.se))
    with pytest.raises(ValueError, match="full-rank"):
        model.sandwich_covariance(clinic, correction=True)


def test_a_parameter_at_its_limit_keeps_the_small_sample_correction():
    """``sandwich_covariance(correction=True)`` scales mean and dispersion SEs at a power limit.

    The fit has full rank (power keeps its column); blanking its SE must not raise a rank error.
    """
    X = pd.DataFrame({"g": np.arange(40) % 20})
    y = np.random.default_rng(1).gamma(2.0, 1.0, 40)
    model = sg.SuperLSS(sg.TweedieLSS(), mean=[], dispersion=[], power=[])
    said_by(partial(model.fit_reml, X, y))
    plain, corrected = (model.sandwich_covariance(X.g, correction=on).se for on in (False, True))
    np.testing.assert_allclose(corrected, np.sqrt(20 / 19 * 39 / 37) * plain, rtol=1e-12)
    assert np.isnan(corrected).tolist() == [False, False, True]


@pytest.mark.pins_behaviour
def test_a_level_at_a_limit_has_no_robust_error_whatever_the_tolerance():
    """Pins that a zero-free ZIP level at its parameter limit keeps blank robust standard errors across solver tolerances (1e-7 and 1e-9).

    The level stays blank in ``sandwich_covariance()``, ``term_inference()`` and ``predict_link()`` whether the tighter tolerance drops its curvature or the looser one leaves a trace.
    """
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"area": rng.choice([*"ABC"], 3000)})
    zero = rng.random(3000) < X.area.map({"A": 0.3, "B": 0.35, "C": 0.0})
    y = np.where(zero, 0.0, rng.poisson(1.5, 3000))
    y[(X.area == "C") & (y == 0.0)] = 1.0
    ranks, statistics, rows = set(), [], pd.DataFrame({"area": [*"ABC"]})
    for tol in (1e-7, 1e-9):
        model = sg.SuperLSS(sg.ZIP(), extra_zero=[sg.cat("area", base="A")])
        said_by(partial(model.fit, X, y, inner_tol=tol))
        ranks.add(model.result_.rank)
        robust = model.sandwich_covariance()
        assert np.isnan(robust.se).tolist() == [False, False, False, True]
        test = model.term_test("extra_zero", "area", covariance=robust)
        effect = model.term_inference("extra_zero", "area", covariance=robust)
        np.testing.assert_allclose(effect.se, [0.0, robust.se[2], np.nan], rtol=1e-12)
        ((_, errors), said) = said_by(
            lambda model=model, robust=robust: model.predict_link(
                rows, se_fit=True, covariance=robust
            )
        )
        assert np.isnan(errors.extra_zero).tolist() == [False, False, True]
        assert np.isfinite(errors["mean"]).all() and "limit of its range" in str(said)
        wald = (model.result_.coefficients[2] / robust.se[2]) ** 2
        assert (test.rank, test.statistic) == (1.0, pytest.approx(wald, rel=1e-9))
        assert "leaves out 1 level" in str(model.summary(covariance=robust))
        statistics.append(test.statistic)
    assert ranks == {3, 4} and statistics[0] == pytest.approx(statistics[1], rel=1e-5)


@pytest.mark.parametrize("kind", ["fixed", "robust"])
def test_terms_the_rows_cannot_tell_apart_have_no_error_or_test_in_any_reader(kind):
    X, _, clinic, _ = _patients()
    _, X, y, _ = _modelled("gaussian")
    twins = X.assign(twice=2.0 * X.dose, unit=X.ward.str.upper())
    number, factor = lambda name: sg.term(name, sg.Numeric()), lambda name: sg.cat(name)
    both = [number("dose"), number("twice"), factor("ward"), factor("unit")]
    model = sg.SuperLSS(sg.GaussianLS(), location=both).fit(twins, y)
    alone = sg.SuperLSS(sg.GaussianLS(), location=[both[0], both[2]]).fit(X, y)
    kinds = [kind if kind == "fixed" else its.sandwich_covariance(clinic) for its in (model, alone)]
    table = model.summary(covariance=kinds[0]).set_index("term")
    for term in ("dose", "twice", "ward", "unit"):
        test = model.term_test("location", term, covariance=kinds[0])
        assert np.isnan([test.p_value, table.p_value[term], table.se[term]]).all()
        assert table.note[term].startswith(test.note) and test.note.startswith("no test")
        effect = model.term_inference("location", term, covariance=kinds[0], n_points=20)
        moved = effect.effect != 0.0 if term in ("dose", "ward") else effect.se != 0.0
        assert moved.sum() >= 2 and np.isnan(effect.se[moved]).all()
    # Identified quantities keep their errors: predictions and the spread intercept.
    (_, own), (_, wanted) = (
        its.predict_link(twins, se_fit=True, covariance=covariance)
        for its, covariance in zip((model, alone), kinds, strict=True)
    )
    np.testing.assert_allclose(own, wanted, rtol=1e-6)


@pytest.mark.parametrize("kind", ["fixed", "robust"])
def test_a_parameter_held_at_its_limit_has_no_error_in_the_table(kind):
    X, y = pd.DataFrame(index=range(400)), np.repeat(np.arange(4.0), [280, 102, 17, 1])
    model = sg.SuperLSS(sg.NegativeBinomialLS(), mean=[])
    said_by(partial(model.fit, X, y))
    robust = model.sandwich_covariance()
    table = model.summary(covariance="fixed" if kind == "fixed" else robust)
    assert np.isnan(robust.se).tolist() == np.isnan(table.se).tolist() == [False, True]
    assert np.isnan(table.p_value).tolist() == [False, True]


def test_a_robust_covariance_is_not_ignored_beside_draws():
    model, X, _, clinic = _modelled("gaussian")
    robust, rows = model.sandwich_covariance(clinic), X.iloc[:5]
    plain, wide = (model.posterior_draws(500, covariance=c) for c in ("fixed", robust))
    with pytest.raises(ValueError, match="posterior_draws"):
        model.posterior_bounds(rows, "mean", draws=plain, covariance=robust)
    drawn, asked = (
        model.posterior_bounds(rows, "mean", **given)
        for given in ({"draws": wide}, {"covariance": robust, "n_draws": 500})
    )
    pd.testing.assert_frame_equal(drawn, asked)


def test_the_workspace_limit_covers_what_is_kept_of_every_row():
    X, level, clinic, rng = _patients(16000)
    terms = {"location": [sg.term("dose", sg.Numeric())], "scale": [sg.term("age", sg.Numeric())]}
    model = sg.SuperLSS(sg.GaussianLS(), **terms).fit(X, rng.normal(level, 1.0))
    every = len(X) * 2 * 8  # One float64 per row and parameter.
    tracemalloc.start()
    robust = model.sandwich_covariance(max_memory="64KB")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # Row-level replay streams scores without holding per-row information arrays.
    assert robust.available and robust.telemetry.n_chunks > 10 and peak < 2 * every
    # Clustered replay retains per-row information for thin-level notes and counts it in max_memory.
    refused = model.sandwich_covariance(clinic, max_memory="64KB")
    assert refused.unavailable_reason == "workspace_budget_exceeded"
    assert model.sandwich_covariance(clinic, max_memory="1MB").telemetry.peak_bytes > every


def test_a_block_with_more_coefficients_than_the_clusters_allow_has_no_test():
    model, _, _, clinic = _modelled("gaussian")
    robust, _ = said_by(lambda: model.sandwich_covariance(clinic % 2))
    found = model.term_test("scale", "ward", covariance=robust)
    assert np.isnan(found.p_value) and "2 clusters" in found.note
    assert "2 clusters" in str(model.summary(covariance=robust))
    assert np.isfinite(model.term_test("scale", "dose", covariance=robust).p_value)


def _refused(kind):
    """Build a fitted model triggering refusal ``kind`` and return it with cluster labels."""
    X, level, clinic, rng = _patients(400)
    X["clinic"], y = clinic, rng.gamma(4.0, level / 4.0)
    rules, terms = sg.Constraint, [sg.term("dose", sg.Numeric())]
    if kind == "clustered_groups":
        terms.append(sg.term("clinic", sg.RandomEffect()))
    if kind == "shape_repaired":
        terms = [sg.s("dose", k=6, constraint=rules.postfit.decreasing)]
    if kind == "active_constraints":
        terms = [sg.s("dose", k=6, constraint=rules.fit.decreasing)]
    model = sg.SuperLSS(sg.GammaLS(), mean=terms)
    if kind == "not_converged":
        return model.fit(X, y, max_inner_iter=1), clinic
    model.fit_reml(X, y, retain_rows=kind != "missing_fit_state")
    if kind == "indefinite_bread":  # Forced: which fits end on a fallback varies by platform.
        inference = model._model.inference
        object.__setattr__(inference, "covariance_curvature_source", "nearest_semidefinite")
    if kind == "shape_repaired":
        model.apply_shape_postfit(X)
    if kind == "editor_stale":
        beta = np.array(model.result_.coefficients)
        beta[1] += 0.1
        model = model._with_revised_coefficients(beta, edited_terms=("mean:dose",), X_train=X)
    return model, clinic


@pytest.mark.parametrize(
    "reason",
    [
        "missing_fit_state",
        "not_converged",
        "indefinite_bread",
        "clustered_groups",
        "shape_repaired",
        "active_constraints",
        "editor_stale",
    ],
)
def test_a_fit_without_a_robust_covariance_says_why(reason):
    (model, clinic), _ = said_by(lambda: _refused(reason))
    found = model.sandwich_covariance(clinic)
    assert (found.status, found.unavailable_reason) == ("unavailable", reason)
    with pytest.raises(RuntimeError, match=reason):
        model.summary(covariance=found)
    if reason in ("active_constraints", "indefinite_bread"):
        assert "refit" in found.message and "summary() without covariance=" in found.message
    if reason == "clustered_groups":  # By row, the same terms have one.
        assert model.sandwich_covariance().available


def test_a_level_without_an_estimate_leaves_the_others_robust_errors_alone():
    """A separated all-zero level must blank its own robust standard errors while leaving other levels matching the fit without it."""
    X, y, exposure = _separated_tweedie_fixture()

    def errors(regions):
        rows, lambdas = X["region"].isin(regions).to_numpy(), {"mean:x#wiggle": 1.0}
        frame = X[rows].reset_index(drop=True)
        model = _tweedie_model().fit(frame, y[rows], sample_weight=exposure[rows], lambdas=lambdas)
        at = pd.DataFrame({"x": 0.5, "region": regions})
        robust = model.sandwich_covariance()
        return np.asarray(model.predict_link(at, se_fit=True, covariance=robust)[1])

    whole, _ = said_by(lambda: errors([*"abcd"]))
    np.testing.assert_allclose(whole[:3], errors([*"abc"]), rtol=2e-3)
    assert np.isnan(whole[3]).tolist() == [True, True, False]


def test_a_result_belongs_to_one_fit_and_outlives_a_save():
    model, X, y, clinic = _modelled("gamma")
    robust = model.sandwich_covariance(clinic)
    saved, kept = pickle.loads(pickle.dumps((model, robust)))
    wanted = model.predict_link(X, se_fit=True, covariance=robust)[1]
    np.testing.assert_array_equal(saved.predict_link(X, se_fit=True, covariance=kept)[1], wanted)
    np.testing.assert_array_equal(saved.sandwich_covariance(clinic).se, robust.se)
    other = sg.SuperLSS(sg.GammaLS(), mean=[sg.term("dose", sg.Numeric())]).fit(X, y)
    with pytest.raises(ValueError, match="different fit"):
        other.summary(covariance=robust)
    glm = sg.SuperGLM(family="gamma", terms=[sg.term("dose", sg.Numeric())]).fit(X, y)
    for reader, covariance in ((glm, robust), (model, glm.sandwich_covariance())):
        with pytest.raises(ValueError, match="built for"):
            reader.predict_link(X, se_fit=True, covariance=covariance)
    with pytest.raises(ValueError, match="slope_covariance"):
        robust.slope_covariance
    with pytest.raises(ValueError, match="sandwich_covariance"):
        model.predict_link(X, se_fit=True, covariance="robust")
