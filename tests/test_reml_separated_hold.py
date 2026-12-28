"""Tests for the REML level hold excluding separated rows and anchoring them to the first fit."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    Constraint,
    LambdaPolicy,
    Numeric,
    RandomEffect,
    Spline,
    SuperGLM,
    cat,
    generate_tweedie_cpg,
    interaction,
    s,
)
from superglm.diagnostics.separation import SeparationWarning
from superglm.distributions import NegativeBinomial, Tweedie
from superglm.model.telemetry_ops import edf_by_term


@pytest.fixture
def first_fits(monkeypatch):
    """Capture the linear predictor of each REML search's first fit in call order."""
    import superglm.reml.direct as direct
    import superglm.reml.discrete as binned

    solve, seen = direct.fit_irls_direct, []

    def record(**kw):
        out = solve(**kw)
        if kw.get("trace_purpose") == "reml_bootstrap":
            fitted = out[0].intercept + kw["X"].matvec(out[0].beta)
            seen.append(fitted if kw.get("offset") is None else fitted + kw["offset"])
        return out

    monkeypatch.setattr(direct, "fit_irls_direct", record)
    monkeypatch.setattr(binned, "fit_irls_direct", record)
    return seen


def _held_to(first, model, X, rows, response=0.0):
    """Assert every row in ``rows`` stays at or closer to ``response`` than its ``first``-fit predictor.

    Allows a small margin for binned fits, whose training predictor evaluates at bin centres.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        away = (model.predict_link(X) - first)[rows] * (1.0 if response == 0.0 else -1.0)
    assert -1.0 < away.min() and away.max() <= (0.01 if model._discrete else 1e-9)


def test_refused_and_accepted_trials_use_the_cold_price(monkeypatch, first_fits):
    import superglm.model.reml_finalize as final
    import superglm.reml.direct as direct

    rng = np.random.default_rng(39)
    x = rng.uniform(size=1300)
    mask = np.arange(x.size) < 15
    y = rng.poisson(np.exp(np.sin(8 * x)))
    y[mask] = 0
    X = pd.DataFrame({"r": np.where(mask, "Z", "A"), "x": x})
    model = SuperGLM(
        family="poisson",
        selection_penalty=0,
        features={"r": Categorical(base="A"), "x": Spline(n_knots=5)},
    )
    solve = direct.fit_irls_direct
    objective = direct.reml_laml_objective
    phases = []
    prices = []
    rejected = False

    def record(**kw):
        phase = (kw.get("debug_context") or {}).get("phase", "terminal")
        phases.append(phase)
        result = solve(**kw)
        if phase == "bootstrap":
            prices.append(result[0].beta[0])
        else:
            assert result[0].beta[0] == 0
            np.testing.assert_array_equal(kw["offset"], np.where(mask, prices[0], 0))
        return result

    def reject_once(*args, **kw):
        nonlocal rejected
        evaluation = objective(*args, **kw)
        if phases[-1] == "line_search" and not rejected:
            rejected = True
            return np.inf
        return evaluation

    monkeypatch.setattr(direct, "fit_irls_direct", record)
    monkeypatch.setattr(final, "fit_irls_direct", record)
    monkeypatch.setattr(direct, "reml_laml_objective", reject_once)
    model.fit_reml(X, y)
    assert rejected and phases.count("line_search") >= 2 and "candidate" in phases
    assert phases[-1] == "terminal" and model._reml_result.converged
    _held_to(first_fits[0], model, X, mask)


def test_only_the_group_without_a_positive_weight_event_is_held():
    from superglm import collapse_levels

    rng = np.random.default_rng(86)
    x = rng.uniform(size=1500)
    r = np.where(x < 0.5, "A", "B")
    r[:12], r[12:22], r[22:45] = "C", "D", "E"
    y = rng.poisson(0.6 + x)
    y[:45] = 0
    y[0] = y[23] = 1
    weights = np.ones(x.size)
    weights[0] = 0
    X = pd.DataFrame({"r": r, "x": x})
    grouping = collapse_levels(sorted(set(r)), groups={"CD": ["C", "D"]})

    def fit(mode, k):
        return SuperGLM(
            family="poisson",
            selection_penalty=0,
            separation=mode,
            features={"r": Categorical(base="A", grouping=grouping), "x": Spline(n_knots=5)},
        ).fit_reml(X, y, sample_weight=weights, max_reml_iter=k)

    m = fit("warn", 20)
    term = m.term_inference("r")
    assert list(np.asarray(term.levels)[term.separated]) == ["C", "D"]
    price = _effect(m, "r", "C")
    assert _effect(m, "r", "D") == price
    assert m.result.separated_rows.tolist() == [*range(1, 22)]  # Row 0 has zero weight.
    assert _effect(fit("ignore", 20), "r", "C") < price - 1


def _effect(model, name, level):
    term = model.term_inference(name)
    return term.log_relativity[list(term.levels).index(level)]


def _cross_book():
    rng = np.random.default_rng(73)
    # B:Q is absent and pruned before B:R. C:Q is an occupied, healthy cross.
    cells = [(a, b) for a in "ABC" for b in "PQR" if (a, b) != ("B", "Q")]
    a, b = np.repeat(cells, 100, axis=0).T
    x = rng.uniform(size=len(a))
    y = rng.poisson(np.exp(np.sin(5 * x) + 0.6 * ((a == "C") & (b == "Q"))))
    y[(a != "A") & (b == "R")] = 0
    return pd.DataFrame({"a": a, "b": b, "x": x}), y


def _cross_features():
    return {"a": Categorical(base="A"), "b": Categorical(base="P"), "x": Spline(n_knots=5)}


@pytest.mark.parametrize("discrete", [False, True])
def test_separated_crosses_match_the_book_without_their_rows(first_fits, discrete):
    X, y = _cross_book()
    model = SuperGLM(
        family="poisson", discrete=discrete, features=_cross_features(), interactions=[("a", "b")]
    )
    gone = ((X.a != "A") & (X.b == "R")).to_numpy()
    for budget in (1, 5, 20):
        model.fit_reml(X, y, max_reml_iter=budget)
        _held_to(first_fits[-1], model, X, gone)
        rows = {r.name: r for r in model.summary()._coef_rows}
        for row in (rows["a:b[B:R]"], rows["a:b[C:R]"]):
            assert row.separated and (row.se, row.z, row.p, row.ci_low, row.ci_high) == (None,) * 5
        assert rows["a:b[C:Q]"].se > 0

    # Encode the healthy cell explicitly and zero out separated rows' weights to preserve knots and bins.
    frame, rest = X.assign(cq=((X.a == "C") & (X.b == "Q")).astype(float)), (~gone).astype(float)
    oracle = SuperGLM(
        family="poisson", discrete=discrete, features=_cross_features() | {"cq": Numeric()}
    )
    oracle.fit_reml(frame, y, sample_weight=rest)
    np.testing.assert_allclose(model.predict(X)[~gone], oracle.predict(frame)[~gone], rtol=2e-6)
    assert model._reml_lambdas["x"] == pytest.approx(oracle._reml_lambdas["x"], rel=1e-6)
    # The two held cells count 1 df each; the oracle excludes both.
    assert model.result.effective_df == pytest.approx(oracle.result.effective_df + 2, rel=2e-6)

    restored = pickle.loads(pickle.dumps(model))
    holdout = np.arange(0, len(y), 3)
    np.testing.assert_array_equal(restored.predict(X.iloc[holdout]), model.predict(X.iloc[holdout]))
    for rows in (np.flatnonzero(~gone), holdout):
        actual = restored.metrics(X.iloc[rows], y[rows]).leverage
        expected = oracle.metrics(frame.iloc[rows], y[rows], sample_weight=rest[rows]).leverage
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-6)


def test_held_cross_allows_export_on_a_low_exposure_policy(tmp_path):
    from .test_rating_table_prediction_equivalence import _predict_from_payload

    X, y = _cross_book()
    # A small positive exposure in B:R puts its predictor below the export
    # guard when the cross walks, but within range at the cold price.
    offset = np.zeros(len(X))
    offset[np.flatnonzero((X.a == "B") & (X.b == "R"))[0]] = -55
    X["exposure"] = np.exp(offset)
    model = SuperGLM(family="poisson", features=_cross_features(), interactions=[("a", "b")])
    model.fit_reml(X, y, offset=offset)
    options = dict(offset=offset, offset_source="exposure", continuous_kind="ppform")
    payload = model.rating_table_payload(X, y, **options)
    np.testing.assert_allclose(
        _predict_from_payload(payload, X, per_unit_offsets={"exposure": X.exposure}),
        model.predict(X, offset=offset),
        rtol=1e-12,
    )
    model.export_rating_tables(tmp_path / "cells.xlsx", X, y, **options)


def _fit_with_separated_z(base, family="poisson"):
    from superglm import PSpline

    rng = np.random.default_rng(42)
    x = rng.uniform(0, 10, 2000)
    r = rng.choice(list("ABC"), len(x), p=[0.4, 0.4, 0.2])
    r[:30] = "Z"
    y = rng.poisson(np.exp(-1.5 + 0.3 * np.sin(x) + 0.4 * (r == "B") - 0.3 * (r == "C")))
    y[:30] = 0
    if family == "binomial":
        y = (y > 0).astype(float)
    X = pd.DataFrame({"x": x, "r": r})
    model = SuperGLM(family=family, features={"x": PSpline(n_knots=8), "r": Categorical(base=base)})
    return model.fit_reml(X, y), X, y


@pytest.mark.parametrize("base", ["A", "Z"])
def test_metrics_blank_only_contrasts_that_move_under_separation(base):
    model, X, y = _fit_with_separated_z(base)
    metrics = model.metrics(X, y)
    feature = metrics.feature_se("r")
    blank = np.array([base == "Z" or level == "Z" for level in feature["levels"]])
    for se in (
        metrics.coefficient_se["r"],
        metrics.coefficient_se_raw["r"],
        feature["se_log_relativity"],
    ):
        np.testing.assert_array_equal(np.isnan(se), blank)
        assert (se[~blank] > 0).all()
    assert np.isnan(metrics.intercept_se) == (base == "Z")
    assert np.isnan(metrics.intercept_se_raw) == (base == "Z")
    native = model.term_inference("r", centering="native")
    raw = dict(zip(native.levels, native.se_log_relativity, strict=True))
    np.testing.assert_allclose(
        metrics.coefficient_se_raw["r"], [raw[lvl] for lvl in feature["levels"]]
    )


@pytest.mark.parametrize("family", ["poisson", "binomial"])
@pytest.mark.pins_behaviour
def test_healthy_reference_for_separated_base_is_not_a_weak_level(family):
    """Pin master's disclosure of the occupied, healthy treatment levels."""
    model, _, _ = _fit_with_separated_z("Z", family)
    diagnostics = model.diagnostics()
    assert diagnostics["r"]["weakly_identified"] == []
    assert diagnostics["_model"]["weakly_identified"] == []
    assert diagnostics["_model"].get("weakly_identified_note") is None


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize(
    "family,link",
    [
        ("poisson", "log"),
        ("binomial", "logit"),
        ("binomial", "log"),
        (NegativeBinomial(theta=5), "log"),
        (Tweedie(p=1.5), "log"),
    ],
)
def test_a_separated_price_is_never_beyond_the_first_fits(first_fits, family, link, discrete):
    rng = np.random.default_rng(42)
    n = 2400
    x = rng.uniform(size=n)
    region = rng.choice(list("AB"), n)
    region[:12] = "Z"
    y = rng.binomial(1, 0.10 + 0.15 * np.sin(3 * x) ** 2).astype(float)
    y[:12] = 0
    if link == "logit":
        region[12:22] = "Y"
        y[12:22] = 1
    frame = pd.DataFrame({"r": region, "x": x})
    model = SuperGLM(
        family=family,
        link=link,
        discrete=discrete,
        selection_penalty=0,
        features={"r": Categorical(base="A"), "x": Spline(n_knots=5)},
    )
    levels = ["Z", "Y"] if link == "logit" else ["Z"]
    offset = np.zeros(n) if family == "binomial" else np.log(rng.uniform(0.1, 1.0, n))
    model.fit(frame, y, offset=offset)
    ordinary = [_effect(model, "r", level) for level in levels]
    for budget in (1, 20):
        model.fit_reml(frame, y, offset=offset, max_reml_iter=budget)
        held = [_effect(model, "r", level) for level in levels]
        np.testing.assert_allclose(held, ordinary, atol=1.0, rtol=0)
        for response, level in enumerate(levels):
            _held_to(first_fits[-1] - offset, model, frame, region == level, response)
    ti = model.term_inference("r")
    assert np.isnan(ti.se_log_relativity[ti.separated]).all()
    assert model.result.converged and model._reml_result.converged
    from superglm.model.estimability_ops import NonEstimablePredictionWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", NonEstimablePredictionWarning)
        model.predict(frame)


@pytest.mark.parametrize("discrete", [False, True])
def test_a_flag_with_a_curve_and_no_claim_is_priced_below_the_others(first_fits, discrete):
    """With a claim-free flag carrying a spline-by-flag curve, flagged rows must stay at or below the first fit and below unflagged predictions, adding 2 df."""
    rng = np.random.default_rng(3)
    n = 4000
    age, gone = rng.integers(18, 80, n).astype(float), rng.random(n) < 0.02
    y = rng.poisson(np.exp(-1.0 + 0.4 * np.sin(age / 9))).astype(float)
    y[gone] = 0.0
    X = pd.DataFrame({"age": age, "flag": gone.astype(float)})

    def fit(X, y, **terms):
        model = SuperGLM(
            family="poisson",
            discrete=discrete,
            features={"age": Spline(kind="cr", k=8)} | terms,
            interactions=[("age", "flag")] if terms else [],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.fit_reml(X, y, reml_tol=1e-10)

    model, others = fit(X, y, flag=Numeric()), fit(X[~gone], y[~gone])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prices, without = model.predict(X), model.predict(X.assign(flag=0.0))
    # Allow a small margin on discrete fits where training uses bin centres and predict uses raw values.
    assert (
        np.max(np.log(prices) - first_fits[0], where=gone, initial=-1) < (discrete and 0.01) + 1e-9
    )
    assert np.all(prices[gone] < without[gone])
    np.testing.assert_allclose(prices[~gone], others.predict(X[~gone]), rtol=1e-5)
    assert model.result.effective_df == pytest.approx(others.result.effective_df + 2, abs=1e-3)


def test_a_second_round_leaves_no_row_of_the_first_dearer(first_fits):
    """When a second scan round finds another separated direction whose shift raises rows from round one, lifting in reverse order must keep every excluded row at or below its first fit."""
    rng = np.random.default_rng(1)
    age, flag = rng.integers(18, 80, 3000).astype(float), rng.random(3000) < 0.03
    code = np.where(flag & (rng.random(3000) < 0.5), 0.0, 1.0 + (rng.random(3000) < 0.04))
    gone = flag | (code == 2)
    y = rng.poisson(np.exp(-1.0 + 0.4 * np.sin(age / 9))).astype(float)
    y[gone] = 0.0
    X = pd.DataFrame({"age": age, "flag": flag.astype(float), "code": code})
    terms = {"age": Spline(kind="cr", k=8), "flag": Numeric(), "code": Numeric()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(family="poisson", features=terms).fit_reml(X, y)
    _held_to(first_fits[0], model, X, gone)
    np.testing.assert_array_equal(model.result.separated_rows, np.flatnonzero(gone))


@pytest.mark.parametrize("solve", ["auto", "structured"])
def test_random_effect_reml_matches_the_book_without_the_levels_rows(first_fits, solve):
    rng = np.random.default_rng(0)
    n = 20000
    lev = rng.choice(list("ABCDE"), n, p=[0.4, 0.3, 0.2, 0.098, 0.002])
    grp = rng.integers(0, 30, n)
    u = rng.normal(0, 0.2, 30)
    y = rng.poisson(0.08 * np.where(lev == "B", 1.3, 1) * np.exp(u[grp])).astype(float)
    hit = lev == "E"
    y[hit] = 0
    frame = pd.DataFrame({"lev": lev, "grp": grp.astype(str)})

    def fit(frame, weight=None):
        return SuperGLM(
            family="poisson",
            selection_penalty=0,
            direct_solve=solve,
            features={"lev": Categorical(base="A"), "grp": RandomEffect()},
        ).fit_reml(frame, y, sample_weight=weight)

    model = fit(frame)
    assert _effect(model, "lev", "E") == pytest.approx(-7.89027, abs=0.1)  # first cold fit on #694
    _held_to(first_fits[0], model, frame, hit)
    healthy = frame.assign(lev=np.where(hit, "A", lev))
    reference = fit(healthy, np.where(hit, 0.0, 1.0))
    assert model._reml_result.lambdas["grp"] == pytest.approx(
        reference._reml_result.lambdas["grp"], rel=1e-7
    )
    np.testing.assert_allclose(
        model.predict(frame)[~hit], reference.predict(healthy)[~hit], rtol=1e-7
    )
    assert model.result.effective_df == pytest.approx(reference.result.effective_df + 1, rel=1e-7)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(frame), model.predict(frame))
    model.fit_reml(healthy, y)
    assert not np.any(model.term_inference("lev").separated)
    np.testing.assert_allclose(model.predict(healthy), fit(healthy).predict(healthy), rtol=1e-12)


@pytest.mark.parametrize("family", ["poisson", "binomial"])
def test_an_exact_presolve_holds_the_same_first_cold_contrast(monkeypatch, family):
    import superglm.reml.direct as direct

    monkeypatch.setattr(direct, "_PRESOLVE_MIN_ESTIMATED", 1)
    rng = np.random.default_rng(68)
    x = rng.uniform(size=1800)
    a = rng.choice(list("ABC"), len(x))
    b = rng.choice(list("PQ"), len(x))
    a[:18], b[12:24] = "Z", "R"  # Six rows carry both held contributions.
    if family == "binomial":
        y = rng.binomial(1, 0.45 + 0.25 * np.sin(5 * x))
    else:
        y = rng.poisson(np.exp(0.6 * np.sin(5 * x)))
    y[(a == "Z") | (b == "R")] = 0
    X = pd.DataFrame({"a": a, "b": b, "x": x})
    model = SuperGLM(
        family=family,
        selection_penalty=0,
        features={"a": Categorical(base="Z"), "b": Categorical(base="P"), "x": Spline(n_knots=5)},
    )
    model.fit_reml(X, y, max_reml_iter=1)
    a_price, b_price = _effect(model, "a", "A"), _effect(model, "b", "R")
    model.fit_reml(X, y, max_reml_iter=20)
    assert model._reml_profile["reml_presolve_n_iter"] > 0
    assert _effect(model, "a", "A") == pytest.approx(a_price, abs=1e-6)
    assert _effect(model, "b", "R") == pytest.approx(b_price, abs=1e-6)
    frame = X.assign(a=np.where(a == "Z", "A", a), b=np.where(b == "R", "P", b))
    rest = (a != "Z") & (b != "R")
    oracle = SuperGLM(
        family=family,
        selection_penalty=0,
        features={"a": Categorical(base="A"), "b": Categorical(base="P"), "x": Spline(n_knots=5)},
    ).fit_reml(frame, y, sample_weight=rest.astype(float))
    np.testing.assert_allclose(model.predict(X)[rest], oracle.predict(frame)[rest], rtol=2e-6)


def test_logit_with_no_healthy_reference_keeps_the_cold_odds_ratio(monkeypatch):
    import superglm.reml.direct as direct

    rng = np.random.default_rng(45)
    x = rng.uniform(size=800)
    y = rng.binomial(1, 0.45, size=x.size)
    X = pd.DataFrame({"r": np.where(y, "events", "zeros"), "x": x})
    model = SuperGLM(
        family="binomial",
        selection_penalty=0,
        features={"r": Categorical(base="zeros"), "x": Spline(n_knots=4)},
    )
    solve = direct.fit_irls_direct
    cold = []

    def record(**kw):
        out = solve(**kw)
        if (kw.get("debug_context") or {}).get("phase") == "bootstrap":
            cold.append(out[0].beta[0])
        return out

    monkeypatch.setattr(direct, "fit_irls_direct", record)
    model.fit_reml(X, y, max_reml_iter=1)
    assert _effect(model, "r", "events") == cold[0]
    model.fit_reml(X, y, max_reml_iter=20)
    assert _effect(model, "r", "events") == cold[0]
    assert model.term_inference("r").separated.all()
    probabilities = model.predict(X)
    assert np.all((probabilities > 0) & (probabilities < 1))


def _margin_book():
    """A logit cross with two single-row margin cells (a level by ``b``'s base), one all 0, one all 1.

    Neither cell has an indicator of its own, so no label hold reaches it.
    """
    rng = np.random.default_rng(3)
    n = 3000
    a, b = rng.choice(list("ABCDE"), n), rng.choice(list("PQRST"), n)
    b[a != "A"] = rng.choice(list("QRST"), int((a != "A").sum()))
    x, z = rng.uniform(size=n), rng.uniform(size=n)
    eta = -1 + np.sin(4 * x) + 0.5 * z + 0.3 * (a == "B") - 0.4 * (b == "R")
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float)
    a[:2], b[:2], y[:2] = ["B", "C"], "P", [0.0, 1.0]
    return pd.DataFrame({"a": a, "b": b, "x": x, "z": z}), y


@pytest.mark.parametrize("discrete", [False, True])
def test_a_separated_margin_cell_is_held_and_the_search_converges(first_fits, discrete):
    """Left free, the margin cells' rows drift toward their boundaries, the trial solves
    and the candidate's take different ranks on that direction, and the exact search
    stopped as line_search_failed (credit default, #604). Their sets' pivots are held
    whatever the budget, as a labelled cell's own column is, keeping every excluded row at
    or closer to the boundary than the first fit while ``predict`` names each cell once.
    """
    X, y = _margin_book()
    model = SuperGLM(
        family="binomial",
        discrete=discrete,
        features={
            "a": Categorical(base="A"),
            "b": Categorical(base="P"),
            "x": Spline(n_knots=8),
            "z": Spline(n_knots=6),
        },
        interactions=[("a", "b")],
    )
    model.fit_reml(X, y, max_reml_iter=1)
    held = list(model.result.held_level_columns)
    model.fit_reml(X, y)
    assert model._reml_result.converged
    assert len(model._reml_profile["reml_held_separated_labels"]) == 2
    assert held and list(model.result.held_level_columns) == held
    for row in (0, 1):
        _held_to(first_fits[-1], model, X, [row], response=y[row])
    with pytest.warns(SeparationWarning, match="'a:b' cells B x P, C x P") as caught:
        model.predict(X)
    assert len(caught) == 1


def _bridge_book(cells, bridge, seed, rows):
    """A logit book on ``cells`` with mixed responses, ``rows`` each, and one all-one row in ``bridge``."""
    rng = np.random.default_rng(seed)
    a, b = np.repeat(cells, rows, axis=0).T
    a, b = np.append(a, bridge[0]), np.append(b, bridge[1])
    x = rng.uniform(size=a.size)
    y = (rng.uniform(size=a.size) < 1 / (1 + np.exp(1 - np.sin(4 * x)))).astype(float)
    y[-1] = 1.0
    return pd.DataFrame({"a": a, "b": b, "x": x}), y


def _bridge_model(insured=None, **options):
    features = {"a": Categorical(base="A"), "b": Categorical(base="P"), "x": Spline(n_knots=6)}
    if insured is not None:
        features["insured"] = insured
    return SuperGLM(family="binomial", features=features, **options)


_TWO_BLOCKS = [(a, b) for a in "AB" for b in "PQ"] + [(a, b) for a in "CD" for b in "RS"]


def test_a_set_no_term_scan_names_is_held_and_disclosed():
    """Cell (B, R) is the only link between two blocks of levels, so the main effects move
    it alone; its one row is 1, yet every level of ``a`` and of ``b`` holds both responses.
    """
    X, y = _bridge_book(_TWO_BLOCKS, "BR", 5, 150)
    model = _bridge_model()
    with pytest.warns(
        SeparationWarning, match=r"a\[B\] x b\[R\]: 1 rows?, every response 1"
    ) as said:
        model.fit_reml(X, y)
    assert len(said) == 1
    assert model._reml_result.converged
    assert model._reml_profile["reml_held_separated_labels"] == ("a[B] x b[R]",)


def test_a_held_direction_is_not_estimable(monkeypatch):
    """The held bridge (B, R) leaves b[R] and b[S] up with a[C] and a[D] down undetermined:
    the data never see that direction (Geyer's direction of constancy). Those coefficients
    show no standard error, and a row it moves warns, the unseen (A, S) and the set's own
    (B, R), as when master's search drifted along it; a training cell does not.
    """
    from superglm._frame import as_eager_frame
    from superglm.model import estimability_ops
    from superglm.model.base import _prediction_plan

    X, y = _bridge_book(_TWO_BLOCKS, "BR", 5, 150)
    model = _bridge_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(X, y)
    for term in "ab":
        errors = np.asarray(model.term_inference(term).se_log_relativity)
        assert np.isfinite(errors[1]) and np.isnan(errors[2:]).all()
    new = pd.DataFrame({"a": list("ABCA"), "b": list("SRRQ"), "x": 0.5})
    with pytest.warns(estimability_ops.NonEstimablePredictionWarning) as caught:
        model.predict(new)
    assert [w.message.rows.tolist() for w in caught if hasattr(w.message, "rows")] == [[0, 1]]
    frame, plan = as_eager_frame(new), _prediction_plan(model)
    whole = estimability_ops.held_direction_rows(model, frame, plan, "conditional")
    monkeypatch.setattr(estimability_ops, "_BLOCK_ENTRIES", 1)  # a row per block
    rows = estimability_ops.held_direction_rows(model, frame, plan, "conditional")
    np.testing.assert_array_equal(rows, whole)


def test_every_row_a_held_direction_moves_has_no_error():
    """Rows moved by a REML-held separated bridge direction must have blank SEs even beside a large-scale numeric column or after dropping ``_dm``."""
    from superglm.inference.undetermined import _SAID

    X, y = _bridge_book(_TWO_BLOCKS, "BR", 5, 150)
    X = X.assign(insured=np.random.default_rng(2).uniform(1e6, 9e6, len(X)))
    model = _bridge_model(insured=Numeric())
    new = pd.DataFrame({"a": list("ABCA"), "b": list("SRRQ"), "x": 0.5, "insured": 5e6})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y)
        del caught[:]
        model.predict(new)
        _, error = model.predict_link(new, se_fit=True)
        del model.__dict__["_unclaimed_directions"]
        model._dm = None
        _, old = model.predict_link(new, se_fit=True)
    assert [one.message.rows.tolist() for one in caught] == [[0, 1]] * 3
    np.testing.assert_array_equal(np.isnan([error, old]), [[True, True, False, False]] * 2)
    assert all(_SAID["unclaimed"] in str(one.message) for one in caught[1:])


@pytest.mark.parametrize("discrete", [False, True])
def test_an_aliased_pivot_is_pinned_again_until_no_set_moves_alone(first_fits, discrete):
    """Cell (C, S) joins two blocks of levels no reference reaches, so every column that moves
    it is aliased: pinning a[D] leaves a[B] and a[C] up with b[Q] and b[R] down moving it
    alone, and the bridge drifted. The hold pins again until its free design moves no set.
    """
    from superglm.model.reml_level_hold import inference_design
    from superglm.reml.identified import separated_directions

    cells = (
        [("A", "P")] + [(a, b) for a in "BC" for b in "QR"] + [(a, b) for a in "DE" for b in "ST"]
    )
    X, y = _bridge_book(cells, "CS", 7, 120)
    fits = []
    for budget in (1, 25):
        fits.append(_bridge_model(discrete=discrete))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits[-1].fit_reml(X, y, max_reml_iter=budget)
    first, model = fits
    assert model._reml_result.converged
    assert model._reml_profile["reml_held_separated_labels"] == ("a[C] x b[S]",)
    assert model.result.held_level_columns == first.result.held_level_columns
    _held_to(first_fits[-1], model, X, [y.size - 1], response=1.0)
    free = inference_design(model)
    weights, unpenalized = np.ones(y.size), np.zeros(free.p, dtype=bool)
    assert (
        separated_directions(free, y, weights, unpenalized, np.zeros(0, dtype=np.intp))[0].size == 0
    )


def test_a_pivot_is_a_column_that_holds_a_row():
    """Pinning a column no positive-weight row reaches holds nothing, and the hold would pin
    it round after round: a reference set's direction stands for its first occupied level.
    """
    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
    from superglm.reml.identified import separated_directions

    dm = DesignMatrix([CategoricalGroupMatrix(np.repeat([1, 2, 3], 4), 3)], n=12, p=3)
    y, weights = np.r_[np.tile([0.0, 1.0], 4), np.ones(4)], np.ones(12)
    free, none = np.zeros(3, dtype=bool), np.zeros(0, dtype=np.intp)
    assert separated_directions(dm, y, weights, free, none)[0].tolist() == [1]  # level 0 is empty
    weights[:4] = 0.0
    assert separated_directions(dm, y, weights, free, none)[0].tolist() == [2]


@pytest.mark.parametrize("raised", [1, 2])
def test_a_tied_pivot_is_the_first_column_whatever_the_rounding(monkeypatch, raised):
    """Three binary factors on cells 000, 011, 101 and 110: the direction that moves 000 alone
    adds one half to each slope, a tie the cells' SVD leaves to rounding, so BLAS kernels held
    different columns. Whichever entry rounding raises by an ulp, the first column is the pivot.
    """
    from dataclasses import replace

    from scipy import sparse

    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
    from superglm.reml.identified import separated_directions
    from superglm.solvers import mode_score

    codes = np.repeat([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], 4, axis=0)
    dm = DesignMatrix([CategoricalGroupMatrix(c, 1) for c in codes.T], n=16, p=3)
    y = np.r_[np.ones(4), np.tile([0.0, 1.0], 6)]
    found = mode_score.row_sets(dm)
    exact = np.round(2.0 * found.cell_directions.toarray()) / 2.0  # each entry is +-1/2
    exact[:, raised] = np.nextafter(exact[:, raised], 2.0 * exact[:, raised])
    tilted = replace(found, cell_directions=sparse.csr_matrix(exact))
    monkeypatch.setattr(mode_score, "row_sets", lambda _: tilted)
    none = np.zeros(0, dtype=np.intp)
    assert separated_directions(dm, y, np.ones(16), np.zeros(3, dtype=bool), none)[0].tolist() == [
        0
    ]


def test_a_count_response_is_separated_at_zero_only():
    """``boundaries`` names where a set may sit: a count level of all ones or more is no set."""
    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
    from superglm.reml.identified import separated_directions

    dm = DesignMatrix([CategoricalGroupMatrix(np.repeat([0, 1, 2], 4), 2)], n=12, p=2)
    y = np.array([0, 0, 0, 0, 1, 1, 2, 3, 0, 2, 0, 1], dtype=float)
    w, free, none = np.ones(12), np.zeros(2, dtype=bool), np.zeros(0, dtype=np.intp)
    for boundaries, pivots in ((("zero", "one"), [0, 1]), (("zero",), [0])):
        found, _ = separated_directions(dm, y, w, free, none, boundaries=boundaries)
        assert found.tolist() == pivots
    y[0] = 1.0
    for boundaries, pivots in ((("zero", "one"), [1]), (("zero",), [])):
        found, _ = separated_directions(dm, y, w, free, none, boundaries=boundaries)
        assert found.tolist() == pivots


@pytest.mark.parametrize("route", ["smooth", "ordinary", "fixed_qp"])
@pytest.mark.pins_behaviour
def test_power_profile_publishes_the_separated_price_at_its_selected_power(route):
    """Pin agreement with the standalone coefficient fit at the winning power."""
    from superglm import BSplineSmooth, Constraint, LambdaPolicy, Numeric

    rng = np.random.default_rng(240)
    n = 800
    x = rng.uniform(size=n)
    r = np.where(np.arange(n) < 8, "Z", "A")
    count = rng.poisson(np.exp(np.sin(6 * x)))
    y = rng.gamma(np.maximum(count, 1), 0.8)
    y[(count == 0) | (r == "Z")] = 0
    X = pd.DataFrame({"r": r, "x": x})

    def model(p):
        if route == "ordinary":
            x_term = Numeric()
        elif route == "fixed_qp":
            x_term = BSplineSmooth(
                n_knots=4,
                constraint=Constraint.fit.increasing,
                lambda_policy=LambdaPolicy.fixed(1.0),
            )
        else:
            x_term = Spline(n_knots=4)
        return SuperGLM(
            family=Tweedie(p=p),
            selection_penalty=0,
            features={"r": Categorical(base="A"), "x": x_term},
        )

    m = model(1.5)
    result = m.estimate_p(X, y, fit_mode="reml", p_bounds=(1.3, 1.7), xatol=0.03)
    direct = model(result.p_hat).fit_reml(X, y)
    relativity = [np.exp(_effect(fitted, "r", "Z")) for fitted in (m, direct)]
    assert relativity[0] == pytest.approx(relativity[1], abs=1e-6)
    assert m.result.effective_df == pytest.approx(direct.result.effective_df)


def test_power_profile_with_a_zero_level_matches_same_knot_deletion():
    from superglm import PSpline

    rng = np.random.default_rng(123)
    x = rng.uniform(0, 10, 2000)
    r = rng.choice(list("ABC"), len(x), p=[0.4, 0.4, 0.2])
    r[:80] = "Z"
    p, phi = 1.85, 1.5
    mu = np.exp(0.5 + 0.4 * np.sin(x) + 0.5 * (r == "B") - 0.3 * (r == "C"))
    count = rng.poisson(mu ** (2 - p) / (phi * (2 - p)))
    pos = count > 0
    y = np.zeros_like(x)
    y[pos] = rng.gamma(count[pos] * (2 - p) / (p - 1), phi * (p - 1) * mu[pos] ** (p - 1))
    y[r == "Z"] = 0
    X = pd.DataFrame({"x": x, "r": r})

    def profile(frame, response, spline, lower_bound):
        model = SuperGLM(family=Tweedie(p=1.5), features={"x": spline, "r": Categorical(base="A")})
        fit = model.estimate_p(
            frame, response, fit_mode="reml", p_bounds=(lower_bound, 1.95), xatol=0.005
        )
        return model, fit

    full, fit = profile(X, y, PSpline(n_knots=8), 1.05)
    keep = r != "Z"
    spec = full._specs["x"]
    knots = {"knots": spec.fitted_knots, "boundary": spec.fitted_boundary}
    deleted, reference = profile(X.loc[keep], y[keep], PSpline(**knots), 1.05)
    narrow, narrow_fit = profile(X, y, PSpline(**knots), 1.60)
    for model, result in ((full, fit), (narrow, narrow_fit)):
        # Within the power search tolerance, including the likelihood-ratio interval.
        np.testing.assert_allclose(
            [result.p_hat, *result.ci(0.05)], [reference.p_hat, *reference.ci(0.05)], atol=0.005
        )
        assert result.phi_hat == pytest.approx(reference.phi_hat, rel=0.005)
        assert model._reml_lambdas["x"] == pytest.approx(deleted._reml_lambdas["x"], rel=0.02)


def test_a_qp_refit_keeps_the_separated_price(monkeypatch, first_fits):
    import superglm.model.reml_finalize as final
    from superglm import BSplineSmooth, Constraint

    rng = np.random.default_rng(12)
    x = rng.uniform(size=1200)
    r = np.where(np.arange(x.size) < 9, "Z", "A")
    y = rng.poisson(0.5 + x)
    y[r == "Z"] = 0
    X = pd.DataFrame({"r": r, "x": x})
    qp_offsets = []
    solve = final.fit_irls_direct

    def record(**kw):
        if kw.get("trace_purpose") == "reml_qp_final":
            qp_offsets.append(kw["offset"].copy())
        return solve(**kw)

    monkeypatch.setattr(final, "fit_irls_direct", record)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0,
        features={
            "r": Categorical(base="A"),
            "x": BSplineSmooth(n_knots=5, constraint=Constraint.fit.increasing),
        },
    )
    model.fit_reml(X, y)
    price = qp_offsets[-1][0]
    np.testing.assert_array_equal(qp_offsets[-1], np.where(r == "Z", price, 0.0))
    assert _effect(model, "r", "Z") == pytest.approx(price, abs=0.1)
    _held_to(first_fits[-1], model, X, r == "Z")
    ref = SuperGLM(
        family="poisson",
        selection_penalty=0,
        features={"x": BSplineSmooth(n_knots=5, constraint=Constraint.fit.increasing)},
    ).fit_reml(X[["x"]], y, sample_weight=np.where(r == "Z", 0.0, 1.0))
    np.testing.assert_allclose(model.predict(X)[9:], ref.predict(X[["x"]])[9:], rtol=2e-6)


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_fixed_lambda_tweedie_leaves_the_rows_out_of_the_profile(semantics):
    from superglm import LambdaPolicy

    rng = np.random.default_rng(45)
    n = 420
    x = rng.uniform(size=n)
    r = np.where(np.arange(n) < 30, "Z", "A")
    weights = rng.choice([1.0, 2.0], n)
    counts = rng.poisson(0.6 + x)
    y = rng.gamma(np.maximum(counts, 1), 0.8)
    y[(counts == 0) | (r == "Z")] = 0
    X = pd.DataFrame({"r": r, "x": x})
    for lam in (0.5, 20.0):

        def fit(features, rows, **knots):
            features["x"] = Spline(lambda_policy=LambdaPolicy.fixed(lam), **knots)
            return SuperGLM(
                family=Tweedie(p=1.4),
                selection_penalty=0,
                weight_semantics=semantics,
                features=features,
            ).fit_reml(X[rows:], y[rows:], sample_weight=weights[rows:])

        m = fit({"r": Categorical(base="A")}, 0, n_knots=5)
        own = m._specs["x"]
        reference = fit({}, 30, knots=own.fitted_knots, boundary=own.fitted_boundary)
        for scale in ("phi", "phi_likelihood"):
            own, others = getattr(m.result, scale), getattr(reference.result, scale)
            assert own == pytest.approx(others, rel=1e-7)
        assert m.result.effective_df == pytest.approx(reference.result.effective_df + 1, rel=1e-7)
        np.testing.assert_allclose(m.predict(X)[30:], reference.predict(X[30:]), rtol=1e-7)


def test_auto_theta_uses_the_cold_reml_price_at_the_published_theta(first_fits):
    rng = np.random.default_rng(25)
    x = rng.uniform(size=1600)
    r = np.where(np.arange(x.size) < 18, "Z", "A")
    mu = np.exp(np.sin(6 * x))
    y = rng.negative_binomial(2.0, 2.0 / (2 + mu)).astype(float)
    y[r == "Z"] = 0.0
    X = pd.DataFrame({"r": r, "x": x})
    model = SuperGLM(
        family=NegativeBinomial(theta="auto"),
        selection_penalty=0,
        features={"r": Categorical(base="A"), "x": Spline(n_knots=5)},
        spline_penalty=1e4,
    ).fit_reml(X, y)
    assert len(first_fits) > 1
    _held_to(first_fits[-1], model, X, r == "Z")


@pytest.mark.pins_behaviour
def test_a_capped_level_at_zero_is_left_to_the_constrained_fit():
    """A cap bounds level Z's relativity, so its all-zero rows have a finite constrained
    optimum, the cap's lower end; the hold must not freeze the unconstrained REML stage's
    drift there. Mutation: holding Z publishes about 2e-6. Pins master's capped answer,
    which has no separated-set hold to override it.
    """
    from superglm import Constraint
    from superglm.solvers.irls_direct._qp import _QP_FEASIBILITY_TOL

    rng = np.random.default_rng(0)
    x = rng.uniform(size=1200)
    r = rng.choice(["A", "B", "Z"], size=x.size, p=[0.6, 0.3, 0.1])
    y = rng.poisson(np.exp(0.3 * np.sin(6 * x) + 0.2 * (r == "B"))).astype(float)
    y[r == "Z"] = 0.0
    model = SuperGLM(
        family="poisson",
        selection_penalty=0,
        features={
            "r": Categorical(base="A", constraint=Constraint.fit.cap(0.7, 1.5)),
            "x": Spline(n_knots=6),
        },
    ).fit_reml(pd.DataFrame({"r": r, "x": x}), y)
    term = model.term_inference("r", with_se=False)
    printed = float(term.relativity[list(term.levels).index("Z")])
    # The QP certifies a scaled slack within its tolerance plus a dot-product rounding
    # allowance over the p coefficients; exp adds a few roundings.
    assert printed == pytest.approx(0.7, rel=_QP_FEASIBILITY_TOL + (model._dm.p + 4) * 2.0**-53)
    assert model.result.held_level_columns == ()


def test_a_held_direction_is_zero_on_columns_held_in_earlier_rounds():
    """Round one pins columns the next round's free design leaves empty; a basis found there
    may carry entries on them, which on the full design would move their rows. Only the
    separated cells (B, Q, Z), (B, R, Z) and (C, P, Y) are along a held direction; the
    balanced (A, S, W) is not. Mutation: lifting the basis unchanged moves (A, S, W) by -1
    and leaves (B, R, Z) unmoved. Because ``predict`` already warns on levels R and Y, its
    non-estimable warning names only the first cell.
    """
    from superglm._frame import as_eager_frame
    from superglm.model.base import _prediction_plan
    from superglm.model.estimability_ops import NonEstimablePredictionWarning, held_direction_rows

    cells = [("A", "S", "W"), ("B", "P", "Z"), ("B", "Q", "X")]
    cells += [("B", "Q", "Z"), ("B", "R", "Z"), ("C", "P", "Y")]
    response = [None, None, None, 0.0, 1.0, 1.0]  # None: half 0, half 1
    frame = pd.DataFrame(np.repeat(cells, 40, axis=0), columns=list("abc"))
    frame["x"] = np.random.default_rng(1).uniform(size=len(frame))
    y = np.concatenate([np.arange(40) % 2.0 if v is None else np.full(40, v) for v in response])
    model = SuperGLM(
        family="binomial",
        selection_penalty=0,
        features={
            "a": Categorical(base="C"),
            "b": Categorical(base="S"),
            "c": Categorical(base="Z"),
            "x": Spline(n_knots=5),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y)
    quotes = frame.iloc[::40]
    plan = _prediction_plan(model)
    moved = held_direction_rows(model, as_eager_frame(quotes), plan, "conditional")
    assert np.flatnonzero(moved).tolist() == [3, 4, 5]
    with pytest.warns(NonEstimablePredictionWarning) as caught:
        model.predict(quotes)
    assert [w.message.rows.tolist() for w in caught if hasattr(w.message, "rows")] == [[3]]


def _claim_free_book():
    """Synthetic 4,000-row count book with three claim-free levels of ``g`` and nested factors.

    ``h`` merges two claim-free levels into one level, ``zone`` groups all levels of
    ``g`` (two claim-free levels alone and one with claim-bearing levels), ``pair``
    groups ``g`` two by two, and ``x`` carries no signal.
    """
    rng = np.random.default_rng(0)
    n = 4000
    share = [0.3, 0.2, 0.12, 0.1, 0.08, 0.06, 0.05, 0.04, 0.02, 0.01, 0.01, 0.01]
    g = rng.choice([f"L{i}" for i in range(12)], n, p=share)
    y = rng.poisson(0.06, n).astype(float)
    y[np.isin(g, ["L9", "L10", "L11"])] = 0.0
    h = np.where(np.isin(g, ["L9", "L10"]), "Z", rng.choice(["P", "Q"], n))
    X = pd.DataFrame({"g": g, "h": h, "x": rng.uniform(size=n), "e": rng.uniform(0.2, 1, n)})
    zones = {level: "ABC"[(level > 3) + (level > 9)] for level in range(12)}
    level = X["g"].str[1:].astype(int)
    return X.assign(zone=level.map(zones), pair=(level // 2).astype(str)), y


def _unheld_twin(X, y, features, offset=None, **options):
    """Return a ``fit_reml`` model and an unheld ``fit`` model at the same smoothing."""
    options = {"family": "poisson", "selection_penalty": 0} | options
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        held = SuperGLM(features=features(), **options).fit_reml(X, y, offset=offset)
        lambdas = held.reml_diagnostics()["lambdas"]
        free = SuperGLM(features=features(), spline_penalty=lambdas, **options).fit(
            X, y, offset=offset
        )
    assert held.result.held_level_columns and not free.result.held_level_columns
    return held, free


@pytest.mark.parametrize(
    "terms, options",
    [
        ("g x", {}),
        ("g x", {"discrete": True}),
        ("g x", {"offset": True}),
        ("base x", {}),
        ("g h x", {}),
        ("h g x", {}),
        ("g zone x", {}),
        ("zone g x", {}),
        ("g pair x", {}),
        ("pair g x", {}),
    ],
    ids=[
        "exact",
        "bins",
        "offset",
        "base without a claim",
        "level inside a level",
        "a level's part before it",
        "levels, then their groups",
        "groups, then their levels",
        "levels, then pairs of them",
        "pairs of levels, then the levels",
    ],
)
def test_a_level_without_a_claim_counts_in_the_edf_as_in_an_unheld_fit(terms, options):
    """A REML fit with claim-free levels must report the same total and per-term EDF as ``fit()``.

    If broken, each held claim-free level drops out of ``effective_df`` and the
    factor's own EDF (or double-counts redundant nested levels instead of matching
    an unheld rank record).
    """
    X, y = _claim_free_book()
    options = dict(options)
    offset = np.log(X["e"].to_numpy()) if options.pop("offset", False) else None
    known = {
        "g": lambda: Categorical(base="L0"),
        "base": lambda: Categorical(base="L9"),
        "h": lambda: Categorical(base="P"),
        "zone": lambda: Categorical(base="A"),
        "pair": lambda: Categorical(base="0"),
        "x": lambda: Spline(kind="cr", k=8),
    }
    names = {"base": "g"}
    held, free = _unheld_twin(
        X, y, lambda: {names.get(t, t): known[t]() for t in terms.split()}, offset, **options
    )
    assert held.result.effective_df == pytest.approx(free.result.effective_df, abs=1e-6)
    own, unheld = (edf_by_term(m) for m in (held, free))
    assert 1.0 + own["total"] == pytest.approx(held.result.effective_df, abs=1e-9)
    assert own["by_feature"] == pytest.approx(unheld["by_feature"], abs=1e-6)


def test_a_held_set_no_level_names_counts_one_in_the_edf():
    """Pivoted separated cell sets must count 1 per independent set in total and per-term EDF.

    Covers a bridge cell between disconnected blocks and an aliased cell requiring
    two pivots that still represents one independent direction.
    """
    chain = (
        [("A", "P")] + [(a, b) for a in "BC" for b in "QR"] + [(a, b) for a in "DE" for b in "ST"]
    )
    for cells, bridge, seed, rows in ((_TWO_BLOCKS, "BR", 5, 150), (chain, "CS", 7, 120)):
        X, y = _bridge_book(cells, bridge, seed, rows)
        held, free = _unheld_twin(X, y, lambda: _bridge_model().features, family="binomial")
        assert held.result.effective_df == pytest.approx(free.result.effective_df, abs=1e-4)
        own, unheld = (edf_by_term(m)["by_feature"] for m in (held, free))
        assert own == pytest.approx(unheld, abs=1e-4)


@pytest.mark.parametrize(
    "terms, whole", [("g zone", (11, 0)), ("zone g", (2, 9)), ("g pair zone", None)]
)
def test_a_level_without_a_claim_counts_beside_an_effect_solved_in_blocks(terms, whole):
    """Structured REML fits beside claim-free levels must preserve total factor EDF without negatives.

    Without a full rank record, redundant held columns split their deduction across
    copies so total factor EDF equals column rank (11) and each non-redundant case
    matches ``fit()``.
    """
    X, y = _claim_free_book()
    X["r"] = np.random.default_rng(1).integers(0, 40, len(X)).astype(str)
    bases = {"g": "L0", "zone": "A", "pair": "0"}
    features = {term: Categorical(base=bases[term]) for term in terms.split()}
    options = {"family": "poisson", "selection_penalty": 0, "direct_solve": "structured"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(features=features | {"r": RandomEffect()}, **options).fit_reml(X, y)
    edf = edf_by_term(model)
    own = [edf["by_feature"][term] for term in features]
    assert sum(own) == pytest.approx(11.0, abs=1e-6)
    assert 1.0 + edf["total"] == pytest.approx(model.result.effective_df, abs=1e-9)
    assert min(own) > -1e-9
    assert whole is None or own == pytest.approx(whole, abs=1e-6)


def test_a_level_without_a_claim_counts_in_pearson_dispersion_and_drop1():
    """Claim-free levels must be counted in Pearson dispersion, both summaries and ``drop1()``.

    If broken, Tweedie's ``phi`` uses the wrong residual degrees of freedom, the
    factor's EDF row is too low in ``metrics().summary()``, and ``drop1()``
    subtracts held levels from other terms' ``delta_df`` (producing false small
    p-values for an inactive spline).
    """
    X, y = _claim_free_book()

    def features():
        return {"g": Categorical(base="L0"), "x": Spline(kind="cr", k=8)}

    def factor(summary):  # Combined EDF reported for factor ``g``.
        return next(row.edf for row in summary._coef_rows if row.name.startswith("g"))

    held, _ = _unheld_twin(X, y, features, family=Tweedie(p=1.5))
    rest, x = ~X["g"].isin(["L9", "L10", "L11"]), held._specs["x"]
    knots = Spline(kind="cr", knots=x.fitted_knots, boundary=x.fitted_boundary)
    others = SuperGLM(
        features=features() | {"x": knots}, family=Tweedie(p=1.5), selection_penalty=0
    ).fit_reml(X[rest], y[rest])
    assert held.result.phi == pytest.approx(others.result.phi, rel=1e-6)
    for summary in (held.summary(), held.metrics(X, y).summary()):
        assert factor(summary) == pytest.approx(11.0, abs=1e-6)
    held, _ = _unheld_twin(X, y, features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = held.drop1(X, y).set_index("feature")
    own = edf_by_term(held)["by_feature"]["x"]
    assert table.loc["x", "delta_df"] == pytest.approx(own, abs=1e-3)
    assert table.loc["x", "p_value"] > 0.01


def test_a_repair_counts_a_level_without_a_claim_as_an_unheld_fit_does():
    """Post-fit ``monotonize()`` on a REML fit with claim-free levels must succeed and keep their EDF.

    Guards against writing into a read-only array when adding held-level EDF on a
    repaired fit.
    """
    X, y = _claim_free_book()
    rising = Spline(kind="cr", k=8, constraint=Constraint.postfit.increasing)
    held, free = _unheld_twin(X, y, lambda: {"g": Categorical(base="L0"), "x": rising})
    own, unheld = (edf_by_term(model.monotonize(X))["by_feature"] for model in (held, free))
    assert own == pytest.approx(unheld, abs=1e-4)
    assert own["g"] == pytest.approx(11.0, abs=1e-6)


@pytest.mark.pins_behaviour
def test_a_repair_keeps_the_scale_of_the_policies_with_claims():
    """Post-fit ``monotonize()`` on a Tweedie model with a claim-free level must keep the dispersion of the retained rows."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.uniform(size=3000), "g": rng.choice(list("ABZ"), 3000)})
    count = rng.poisson(np.exp(-0.5 + np.sin(6 * X["x"])))
    y = np.where(X["g"].eq("Z") | (count == 0), 0.0, rng.gamma(2.0 * np.maximum(count, 1), 0.5))
    rising = Spline(kind="cr", k=8, constraint=Constraint.postfit.increasing)
    scales = []
    for rows in (np.ones(3000, bool), X["g"].ne("Z").to_numpy()):
        features = {"g": Categorical(base="A"), "x": rising}
        model = SuperGLM(family=Tweedie(p=1.5), selection_penalty=0, features=features)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = model.fit_reml(X[rows], y[rows], reml_tol=1e-10)
            scales.append(fitted.monotonize(X[rows]).result.phi)
    assert scales[0] == pytest.approx(scales[1], rel=1e-5)


def test_two_sets_that_separate_only_together_are_held():
    """When two zero-only cells disconnect the design only together, ``fit_reml()`` would miss them and drift to extreme predictions; holding both keeps healthy rows equal to the fit without them."""
    rng = np.random.default_rng(1)
    pair = rng.choice(["AP", "AR", "BP", "BR", "BQ"], 3000)
    X = pd.DataFrame({"a": [p[0] for p in pair], "b": [p[1] for p in pair]})
    X["x"] = rng.uniform(0.0, 1.0, len(X))
    healthy = ~np.isin(pair, ["BP", "BR"])
    y = rng.poisson(0.3 * np.exp(np.sin(5.0 * X.x))) * healthy.astype(float)

    def fitted(rows):
        a, b = Categorical(base="A"), Categorical(base="P")
        model = SuperGLM(family="poisson", features={"a": a, "b": b, "x": Spline(n_knots=6)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.fit_reml(X[rows], y[rows])

    model = fitted(np.ones(len(y), dtype=bool))
    held = model._reml_profile["reml_held_separated_labels"]
    assert sorted(held) == ["a[B] x b[P]", "a[B] x b[R]"] and model._reml_result.converged
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        price, alone = model.predict(X[healthy]), fitted(healthy).predict(X[healthy])
        assert model.predict(X[~healthy]).max() < 1e-4
    np.testing.assert_allclose(price, alone, rtol=1e-3)  # Each REML search stops at its own lambda.


@pytest.mark.parametrize("bounds", [(None, 100.0), (0.5, 2.0)], ids=["ceiling", "both"])
def test_a_cap_reaching_cells_without_a_claim_leaves_the_smoothing_its_optimum(bounds):
    """Under ``Constraint.fit.cap(...).with_interactions``, zero-only crossed cells would stop the unconstrained REML search short and end unconverged; holding them until the capped refit converges to the same smoothing."""
    rng = np.random.default_rng(2)
    X = pd.MultiIndex.from_product([list("ABCDE"), list("PQRST"), range(40)]).to_frame(index=False)
    X = X.set_axis(["a", "b", "x"], axis=1).assign(x=rng.uniform(18, 85, 1000))
    y = rng.poisson(0.1 * np.exp(0.7 * np.sin(X["x"] / 11))).astype(float)
    cap = Constraint.fit.cap(*bounds).with_interactions

    def model(rule, **options):
        a, b = cat("a", base="A", constraint=rule), cat("b", base="P")
        terms = [s("x", k=8), a, b, interaction(a, b)]
        return SuperGLM(family="poisson", selection_penalty=0.0, terms=terms, **options)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        free, capped = model(None).fit_reml(X, y), model(cap).fit_reml(X, y)
        smoothing = capped.reml_diagnostics()["lambdas"]["x"]
        alone = model(cap, spline_penalty=smoothing).fit(X, y)
        prices = capped.predict(X), alone.predict(X)
    assert capped.result.converged
    assert smoothing == pytest.approx(free.reml_diagnostics()["lambdas"]["x"], rel=1e-6)
    np.testing.assert_allclose(*prices, rtol=1e-4, atol=1e-5)


def _unshrunk(family, features, X, y, **options):
    """Fit ``features`` alongside an unshrunk random effect ``h`` by REML with warnings suppressed."""
    features = {**features, "h": RandomEffect(lambda_policy=LambdaPolicy.off())}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SuperGLM(family, features=features, **options).fit_reml(X, y)


def test_the_power_beside_an_unshrunk_effect_is_that_of_the_data_without_the_zero_groups():
    """All-zero groups in an unshrunk ``RandomEffect`` would enter the dispersion and shift the estimated Tweedie power (from 1.479 to 1.494 on this fixture)."""
    rng = np.random.default_rng(311)
    h, x = np.repeat(np.arange(80), 3), rng.normal(size=240)
    mean = np.exp(4.5 + 0.4 * x + rng.normal(0, 0.3, 80)[h])
    y = generate_tweedie_cpg(240, mean, 25.0, 1.5, rng=rng)
    X = pd.DataFrame({"h": h.astype(str), "x": x})
    healthy = np.bincount(h, y)[h] > 0.0
    assert 0 < np.count_nonzero(~healthy) < 60

    def power(rows):
        model = _unshrunk(Tweedie(p=1.5), {"x": Numeric()}, X[rows], y[rows])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = model.estimate_p(X[rows], y[rows], fit_mode="reml")
        ends = found.interval(0.05)
        return found.p_hat, ends.lower, ends.upper

    assert power(np.ones(240, dtype=bool)) == pytest.approx(power(healthy), abs=1e-5)


@pytest.mark.parametrize(
    "groups, levels, each, discrete", [(20, 200, 3, False), (40, 100, 4, True)]
)
def test_a_yes_no_fit_beside_an_unshrunk_effect_is_that_of_the_data_without_the_one_sided_groups(
    groups, levels, each, discrete
):
    """All-0 and all-1 groups in an unshrunk ``RandomEffect`` would stay in the binomial REML criterion, making unbinned fits raise and binned fits shift."""
    rng = np.random.default_rng(2)
    h = rng.permutation(np.repeat(np.arange(levels), each))
    g = np.repeat(np.arange(groups), len(h) // groups)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(0.5 - rng.normal(size=groups)[g]))).astype(float)
    X = pd.DataFrame({"g": g.astype(str), "h": h.astype(str)})
    healthy = np.isin(np.bincount(h, y), [0, each], invert=True)[h]
    assert 0 < np.count_nonzero(~healthy) < len(h) // 2
    whole, alone = (
        _unshrunk("binomial", {"g": RandomEffect()}, X[rows], y[rows], discrete=discrete)
        for rows in (np.ones(len(h), dtype=bool), healthy)
    )
    assert whole.result.converged and alone.result.converged
    spread = [m.random_effects("g").standard_deviation for m in (whole, alone)]
    assert spread[0] == pytest.approx(spread[1], rel=1e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = whole.predict(X[healthy]), alone.predict(X[healthy])
    np.testing.assert_allclose(*fitted, rtol=1e-5)


def test_an_unshrunk_effect_scores_and_reports_as_the_factor_does():
    """An unshrunk ``RandomEffect`` would report a REML criterion shifted by ``0.5 * log(K)`` relative to ``Categorical()`` and give a finite standard error to an all-zero level."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"h": rng.choice(list("ABCDEFGH"), 600), "x": rng.uniform(size=600)})
    y = rng.poisson(np.exp(np.sin(5 * X.x))).astype(float)

    def pair(y):
        off = _unshrunk("poisson", {"x": Spline(n_knots=6)}, X, y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            factor = SuperGLM("poisson", features={"x": Spline(n_knots=6), "h": Categorical()})
            factor.fit_reml(X, y)
        assert off._reml_result.objective == pytest.approx(factor._reml_result.objective, abs=1e-6)
        assert off.result.effective_df == pytest.approx(factor.result.effective_df, abs=1e-4)
        return off, factor

    pair(y)
    y[X.h == "C"] = 0.0
    pairs = pair(y)
    off, factor = (m.term_inference("h", centering="mean") for m in pairs)
    assert off.levels == factor.levels
    np.testing.assert_allclose(off.se_log_relativity, factor.se_log_relativity, rtol=1e-6)
    error = pairs[0].random_effects("h").table.set_index("level").posterior_se
    assert np.isnan(error["C"]) and error.drop("C").between(0.0, 1.0).all()


def test_a_silenced_separation_stays_silent_for_an_unshrunk_effect():
    """Fitting an unshrunk ``RandomEffect`` with an all-zero level under ``separation='ignore'`` would emit spurious noise-level warnings instead of staying silent like ``Categorical()``."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"h": np.repeat(list("ABCDEF"), 80), "x": rng.uniform(size=480)})
    y = rng.poisson(np.exp(np.sin(4.0 * X["x"]) - 1.0)) * (X["h"] != "C").to_numpy(dtype=float)
    features = {"x": Spline(n_knots=6), "h": RandomEffect(lambda_policy=LambdaPolicy.off())}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SuperGLM("poisson", features=features, separation="ignore").fit_reml(X, y)


@pytest.mark.pins_behaviour
def test_a_shrunken_effect_keeps_a_zero_only_level_in_its_fit():
    """Pins that an ordinary shrunken ``RandomEffect`` keeps an all-zero level in the fit with finite posterior standard errors and ridge shrinkage, rather than holding it out."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"h": rng.choice(list("ABCDEFGH"), 600), "x": rng.uniform(size=600)})
    level = rng.normal(0.0, 0.5, 8)[X.h.map("ABCDEFGH".index)]
    y = rng.poisson(np.exp(level + X.x)).astype(float)
    y[X.h == "C"] = 0.0
    model = SuperGLM("poisson", features={"x": Numeric(), "h": RandomEffect()})
    model.fit_reml(X, y)
    assert model.result.converged and model.result.separated_rows is None
    table = model.random_effects("h").table.set_index("level")
    score = pd.Series(y - model.predict(X)).groupby(X.h).sum()
    ridge = model.reml_diagnostics()["lambdas"]["h"] * table.effect
    np.testing.assert_allclose(score, ridge, atol=1e-5)
    assert table.posterior_se.between(0.0, 1.0).all()
