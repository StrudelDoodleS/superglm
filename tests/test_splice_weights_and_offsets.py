"""Tests for Splice weight semantics ('case', 'prior', 'frequency'), offsets, and Editor."""

from __future__ import annotations

import copy
import pickle
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from superglm import (
    FractionalFrequencyWeightWarning,
    GammaLS,
    GaussianLS,
    GeneralizedGammaLSS,
    GeneralizedParetoLSS,
    LogNormalLS,
    NegativeBinomialLS,
    PriorWeightLatticeWarning,
    Splice,
    SuperGLM,
    SuperLSS,
    TweedieLSS,
    cat,
    chance_above,
    compare,
    crps_by_threshold,
    mean_reliability,
    s,
    splice_mean_excess,
    tail_qq,
    threshold_stability,
)
from superglm.distributional.checks.qq import qq_payload
from superglm.distributional.residuals import compute_residuals
from superglm.distributional.splice_law import SplicedFit
from superglm.distributional.splice_scores import splice_variance
from superglm.distributional.weights import (
    LikelihoodWeightError,
    UnsupportedLikelihoodContractError,
)
from superglm.editor import edit
from superglm.editor.checks import (
    CHECK_REPORTS,
    check_body,
    check_inputs,
)
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.splice.payloads import splice_session_payload
from superglm.editor.splice.rows import splice_rows_reason
from superglm.editor.splice.summary import splice_summary_payload
from superglm.editor.splice.validation import splice_dataset_scores, splice_paired_metrics


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _synthetic_splice_data(n: int = 1200, seed: int = 20261211):
    """Synthetic positive spliced data with covariates, fractional case weights, and offsets."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    group = pd.Categorical(rng.choice(["A", "B", "C"], size=n), categories=["A", "B", "C"])
    col_off = rng.normal(0.0, 0.15, n)
    arr_off = rng.normal(0.0, 0.12, n)
    exc_off = rng.normal(0.0, 0.2, n)
    u = 100.0

    # True exceedance probability depends on x and exc_off
    q = 1.0 / (1.0 + np.exp(-(-1.3 + 0.5 * x + exc_off)))
    above = rng.random(n) < q

    # Truncated gamma body below u, GPD excess above u
    body_mean = 45.0 * np.exp(0.25 * x + col_off)
    shape = 4.0
    body_cdf_u = stats.gamma.cdf(u, a=shape, scale=body_mean / shape)
    y_body = stats.gamma.ppf(
        np.clip(rng.random(n) * body_cdf_u, 1e-9, 1.0 - 1e-9),
        a=shape,
        scale=body_mean / shape,
    )
    tail_scale = 35.0 * np.exp(0.2 * x + arr_off)
    y_tail = u + stats.genpareto.rvs(0.2, scale=tail_scale, random_state=rng)
    y = np.where(above, y_tail, y_body)

    # Fractional observation weights with explicit zero-weight rows
    weights = rng.uniform(0.25, 2.75, n)
    weights[::40] = 0.0

    X = pd.DataFrame(
        {
            "x": x,
            "group": group,
            "col_off": col_off,
            "exc_col": exc_off,
        }
    )
    return X, y, weights, arr_off, exc_off, u


# --------------------------------------------------------------------------- #
# 1. Weight semantics contract & validation on Splice and SuperLSS / SuperGLM
# --------------------------------------------------------------------------- #


def test_splice_from_models_respects_and_validates_weight_semantics():
    """from_models defaults all-'prior' pieces to 'frequency', preserves 'case'/'frequency', and validates explicit weight_semantics."""
    X, y, weights, _, _, u = _synthetic_splice_data(n=500, seed=101)

    # Default (all-'prior') pieces without explicit weight_semantics match Splice(...) ('frequency')
    g_def = GammaLS()
    gp_def = GeneralizedParetoLSS()
    b_def = SuperLSS(g_def, g_def.mean("x"), g_def.scale())
    t_def = SuperLSS(gp_def, gp_def.scale("x"), gp_def.shape())
    e_def = SuperGLM(family="binomial", terms=["x"])
    sp_default = Splice.from_models(body=b_def, tail=t_def, exceedance=e_def, threshold=u)
    assert sp_default.weight_semantics == "frequency"
    _quiet(sp_default.fit, X, y, np.ceil(weights))
    assert b_def.weight_semantics == "prior"
    assert sp_default.body_.weight_semantics == "frequency"
    assert sp_default.tail_.weight_semantics == "frequency"
    assert sp_default.exceedance_._weight_semantics == "frequency"

    # Explicit weight_semantics='prior' preserves strict unit-only prior semantics
    for sem in ("prior", "frequency", "case"):
        g = GammaLS()
        gp = GeneralizedParetoLSS()
        body = SuperLSS(g, g.mean("x"), g.scale(), weight_semantics=sem)
        tail = SuperLSS(gp, gp.scale("x"), gp.shape(), weight_semantics=sem)
        exc = SuperGLM(family="binomial", terms=["x"], weight_semantics=sem)

        kwargs = {"weight_semantics": "prior"} if sem == "prior" else {}
        split_splice = Splice.from_models(
            body=body, tail=tail, exceedance=exc, threshold=u, **kwargs
        )
        layer_splice = Splice.from_models(
            body=body, tail=tail, threshold=u, method="layer", **kwargs
        )
        assert split_splice.weight_semantics == sem
        assert layer_splice.weight_semantics == sem

        fit_w = None if sem == "prior" else (np.ceil(weights) if sem == "frequency" else weights)
        _quiet(split_splice.fit, X, y, fit_w)
        _quiet(layer_splice.fit, X, y, fit_w)
        assert split_splice.body_.weight_semantics == sem
        assert split_splice.tail_.weight_semantics == sem
        assert split_splice.exceedance_._weight_semantics == sem
        assert layer_splice.body_.weight_semantics == sem
        assert layer_splice.tail_.weight_semantics == sem

    # Explicit weight_semantics contradicting piece semantics is refused
    with pytest.raises(ValueError, match="received weight_semantics='case'.*body='prior'"):
        Splice.from_models(
            body=b_def, tail=t_def, exceedance=e_def, threshold=u, weight_semantics="case"
        )

    # Mismatched body vs tail
    g_case = GammaLS()
    b_case = SuperLSS(g_case, g_case.mean(), g_case.scale(), weight_semantics="case")
    gp_freq = GeneralizedParetoLSS()
    t_freq = SuperLSS(gp_freq, gp_freq.scale(), gp_freq.shape(), weight_semantics="frequency")
    e_case = SuperGLM(family="binomial", terms=[], weight_semantics="case")
    with pytest.raises(
        ValueError, match="share one weight_semantics.*body='case'.*tail='frequency'"
    ):
        Splice.from_models(body=b_case, tail=t_freq, exceedance=e_case, threshold=u)

    # Mismatched exceedance
    gp_case = GeneralizedParetoLSS()
    t_case = SuperLSS(gp_case, gp_case.scale(), gp_case.shape(), weight_semantics="case")
    e_prior = SuperGLM(family="binomial", terms=[], weight_semantics="prior")
    with pytest.raises(ValueError, match="share one weight_semantics.*exceedance='prior'"):
        Splice.from_models(body=b_case, tail=t_case, exceedance=e_prior, threshold=u)

    # Invalid weight_semantics on constructor and from_models
    with pytest.raises(UnsupportedLikelihoodContractError, match="unsupported"):
        Splice(GammaLS(), threshold=u, weight_semantics="analytic")  # type: ignore[arg-type]
    with pytest.raises(UnsupportedLikelihoodContractError, match="unsupported"):
        Splice.from_models(
            body=b_def,
            tail=t_def,
            exceedance=e_def,
            threshold=u,
            weight_semantics="analytic",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("body_cls", [GammaLS, LogNormalLS, GeneralizedGammaLSS])
@pytest.mark.parametrize("method", ["split", "layer"])
def test_splice_prior_weights_accepts_unit_and_refuses_non_unit(body_cls, method):
    """weight_semantics='prior' allows unit weights {0, 1} and refuses non-unit weights everywhere."""
    X, y, _, _, _, u = _synthetic_splice_data(n=600, seed=102)
    unit_w = np.ones(len(y), dtype=np.float64)
    unit_w[::25] = 0.0
    non_unit_int = np.full(len(y), 2.0)
    non_unit_frac = np.full(len(y), 0.75)

    splice = Splice(body_cls(), threshold=u, terms=["x"], method=method, weight_semantics="prior")
    assert splice.weight_semantics == "prior"

    for bad_w in (non_unit_int, non_unit_frac):
        with pytest.raises(
            UnsupportedLikelihoodContractError,
            match="arithmetic averaging.*weight_semantics='case'.*weight_semantics='frequency'",
        ):
            _quiet(splice.fit, X, y, bad_w)

    # Unit weights {0, 1} fit cleanly
    _quiet(splice.fit, X, y, unit_w)
    assert splice.body_.weight_semantics == "prior"
    assert splice.tail_.weight_semantics == "prior"
    assert "prior (unit weights only)" in str(_quiet(splice.summary))

    # Scoring, residuals, A/E, forecast, and SplicedFit work on unit weights and refuse non-unit
    scores = splice.scores(X, y, sample_weight=unit_w)
    assert np.all(np.isnan(scores["log"].to_numpy()[unit_w == 0.0]))
    assert np.all(np.isfinite(scores["log"].to_numpy()[unit_w == 1.0]))
    res = splice.residuals(X, y, sample_weight=unit_w)
    assert len(res) == int(np.count_nonzero(unit_w > 0.0))
    ae = splice.actual_expected(X, y, "group", sample_weight=unit_w)
    assert ae.weight_semantics == "prior"
    assert np.all(np.isfinite(ae.ratio_se))
    reading = SplicedFit.of(splice)
    assert reading.fit_state.weight_contract.semantics == "prior"
    rset = compute_residuals(reading, X, y, sample_weight=unit_w)
    assert rset.weight_semantics == "prior"

    for bad_w in (non_unit_int, non_unit_frac):
        with pytest.raises(UnsupportedLikelihoodContractError, match="arithmetic averaging"):
            splice.scores(X, y, sample_weight=bad_w)
        with pytest.raises(UnsupportedLikelihoodContractError, match="arithmetic averaging"):
            splice.residuals(X, y, sample_weight=bad_w)
        with pytest.raises(UnsupportedLikelihoodContractError, match="arithmetic averaging"):
            splice.actual_expected(X, y, "group", sample_weight=bad_w)
        with pytest.raises(UnsupportedLikelihoodContractError, match="arithmetic averaging"):
            mean_reliability(splice, X, y, sample_weight=bad_w, n_redraws=5)
        with pytest.raises(UnsupportedLikelihoodContractError, match="arithmetic averaging"):
            compute_residuals(reading, X, y, sample_weight=bad_w)


def test_lss_families_support_case_weights_and_non_reproductive_refuse_non_unit_prior():
    """SuperLSS families accept fractional case weights; non-reproductive ones refuse non-unit prior."""
    rng = np.random.default_rng(103)
    n = 300
    X = pd.DataFrame({"x": rng.uniform(-1.0, 1.0, n)})
    y_pos = np.exp(1.0 + 0.3 * X["x"].to_numpy() + rng.normal(0.0, 0.35, n))
    y_real = 2.0 + 0.5 * X["x"].to_numpy() + rng.normal(0.0, 0.8, n)
    y_count = rng.negative_binomial(3.0, 3.0 / (3.0 + np.exp(0.5 + 0.3 * X["x"].to_numpy())))
    y_tw = np.where(rng.random(n) < 0.25, 0.0, y_pos)
    w = rng.uniform(0.2, 2.5, n)
    w[::30] = 0.0

    # Non-reproductive families: refuse non-unit prior, accept fractional case weights
    for fam, resp in (
        (LogNormalLS(), y_pos),
        (GeneralizedGammaLSS(), y_pos),
        (GeneralizedParetoLSS(), y_pos),
    ):
        p0, p1 = fam.parameters[0].name, fam.parameters[1].name
        preds = [getattr(fam, p0)("x"), getattr(fam, p1)()]
        if len(fam.parameters) == 3:
            preds.append(getattr(fam, fam.parameters[2].name)())

        prior_model = SuperLSS(fam, *preds, weight_semantics="prior")
        with pytest.raises(
            UnsupportedLikelihoodContractError,
            match="arithmetic averaging.*weight_semantics='case'",
        ):
            _quiet(prior_model.fit, X, resp, w)

        case_model = SuperLSS(fam, *preds, weight_semantics="case")
        _quiet(case_model.fit, X, resp, w)
        assert case_model.weight_semantics == "case"
        assert np.all(np.isfinite(case_model.predict(X)))
        sc = case_model.scores(X, resp, sample_weight=w)
        assert np.all(np.isnan(sc["log"].to_numpy()[w == 0.0]))
        assert np.all(np.isfinite(sc["log"].to_numpy()[w > 0.0]))

    # Reproductive families also support case weights cleanly
    g_fam = GammaLS()
    norm_fam = GaussianLS()
    tw_fam = TweedieLSS()
    nb_fam = NegativeBinomialLS()
    for fam, preds, resp in (
        (g_fam, (g_fam.mean("x"), g_fam.scale()), y_pos),
        (norm_fam, (norm_fam.location("x"), norm_fam.scale()), y_real),
        (tw_fam, (tw_fam.mu("x"), tw_fam.phi(), tw_fam.p()), y_tw),
        (nb_fam, (nb_fam.mean("x"), nb_fam.theta()), y_count.astype(float)),
    ):
        model = SuperLSS(fam, *preds, weight_semantics="case")
        _quiet(model.fit, X, resp, w)
        assert model.weight_semantics == "case"
        assert np.all(np.isfinite(model.predict(X)))


def test_superglm_binomial_case_weights_fit_quietly_and_match_weighted_ll():
    """SuperGLM(binomial, weight_semantics='case') accepts fractional weights with no lattice/frequency warnings."""
    rng = np.random.default_rng(104)
    n = 400
    X = pd.DataFrame({"x": rng.uniform(-1.0, 1.0, n)})
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.5 + 0.8 * X["x"].to_numpy())))).astype(float)
    w = rng.uniform(0.15, 2.35, n)
    w[::20] = 0.0

    model = SuperGLM(family="binomial", terms=["x"], weight_semantics="case")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y, sample_weight=w)
    bad_warns = [
        item
        for item in caught
        if issubclass(item.category, (PriorWeightLatticeWarning, FractionalFrequencyWeightWarning))
    ]
    assert bad_warns == []

    mu = model.predict(X)
    expected_ll = float(np.sum(w * (y * np.log(mu) + (1.0 - y) * np.log1p(-mu))))
    assert model.metrics(X, y, sample_weight=w).log_likelihood == pytest.approx(
        expected_ll, rel=1e-11
    )

    # Physical-row knot geometry: spline knots under case match unweighted positive rows
    spline_case = SuperGLM(
        family="binomial",
        terms=[s("x", k=6, knot_strategy="quantile_rows")],
        weight_semantics="case",
    )
    spline_unit = SuperGLM(
        family="binomial",
        terms=[s("x", k=6, knot_strategy="quantile_rows")],
        weight_semantics="prior",
    )
    heavy = np.where(w == 0.0, 0.0, np.where(X["x"] > 0, 50.0, 0.1))
    _quiet(spline_case.fit, X, y, sample_weight=heavy)
    _quiet(spline_unit.fit, X, y, sample_weight=(heavy > 0.0).astype(float))
    np.testing.assert_allclose(
        spline_case._specs["x"]._knots,
        spline_unit._specs["x"]._knots,
        rtol=0.0,
        atol=0.0,
    )


# --------------------------------------------------------------------------- #
# 2. Exact mathematical parity, variance, scores, and checks under 'case'
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("body_cls", [GammaLS, LogNormalLS, GeneralizedGammaLSS])
@pytest.mark.parametrize("method", ["split", "layer"])
def test_splice_case_weights_parity_with_manual_pieces_and_persistence(body_cls, method, tmp_path):
    """Splice(..., weight_semantics='case') matches independently fitted case-weighted pieces and round-trips."""
    X, y, weights, _, _, u = _synthetic_splice_data(n=700, seed=201)
    # Put an invalid negative loss at a zero-weight row to prove zero-weight rows are dropped first
    y_dirty = y.copy()
    y_dirty[weights == 0.0] = -999.0
    right = np.zeros(len(y), dtype=bool)
    # Right-censor a few rows above u
    above_pos = np.flatnonzero((y > u) & (weights > 0.0))[:8]
    right[above_pos] = True
    y_dirty[above_pos] = np.minimum(y_dirty[above_pos], u + 40.0)

    splice = Splice(
        body_cls(),
        threshold=u,
        terms=["x"],
        method=method,
        weight_semantics="case",
    )
    _quiet(splice.fit, X, y_dirty, sample_weight=weights, censored=right)
    assert splice.weight_semantics == "case"

    # Fit manual pieces independently with weight_semantics='case'
    pos = np.flatnonzero(weights > 0.0)
    X_pos, y_pos, w_pos, r_pos = X.iloc[pos], y_dirty[pos], weights[pos], right[pos]
    is_tail = (y_pos > u) | r_pos

    bf = body_cls()
    body_manual = SuperLSS(
        bf,
        bf.mean("x"),
        bf.scale(),
        *((bf.shape(),) if isinstance(bf, GeneralizedGammaLSS) else ()),
        weight_semantics="case",
    )
    if method == "split":
        _quiet(
            body_manual.fit,
            X_pos.iloc[~is_tail],
            y_pos[~is_tail],
            w_pos[~is_tail],
            truncation=(None, u),
        )
        exc_manual = SuperGLM(family="binomial", terms=["x"], weight_semantics="case")
        _quiet(exc_manual.fit, X_pos, is_tail.astype(float), sample_weight=w_pos)
    else:
        _quiet(
            body_manual.fit,
            X_pos,
            np.minimum(y_pos, u),
            w_pos,
            censored=is_tail | r_pos,
        )
        exc_manual = None

    tf = GeneralizedParetoLSS()
    tail_manual = SuperLSS(tf, tf.scale("x"), tf.shape(), weight_semantics="case")
    _quiet(
        tail_manual.fit,
        X_pos.iloc[is_tail],
        y_pos[is_tail] - u,
        w_pos[is_tail],
        censored=r_pos[is_tail],
    )

    X_test = X.iloc[:50]
    np.testing.assert_allclose(
        splice.body_.predict_parameters(X_test).to_numpy(),
        body_manual.predict_parameters(X_test).to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        splice.tail_.predict_parameters(X_test).to_numpy(),
        tail_manual.predict_parameters(X_test).to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    if exc_manual is not None:
        np.testing.assert_allclose(
            splice.exceedance_.predict(X_test),
            exc_manual.predict(X_test),
            rtol=1e-12,
            atol=1e-12,
        )

    # Summary discloses case weights
    report = _quiet(splice.summary)
    assert report.weight_semantics == "case"
    assert "Weights: case" in str(report)
    assert "information mass" in str(report)

    # Pickle, deepcopy, and joblib round-trip preserve weight_semantics='case' and predictions
    blob = tmp_path / f"splice_{body_cls.__name__}_{method}.joblib"
    joblib.dump(splice, blob)
    for restored in (
        pickle.loads(pickle.dumps(splice)),
        copy.deepcopy(splice),
        joblib.load(blob),
    ):
        assert restored.weight_semantics == "case"
        np.testing.assert_array_equal(restored.predict(X_test), splice.predict(X_test))
        np.testing.assert_array_equal(
            restored.predict_quantile(X_test, 0.9), splice.predict_quantile(X_test, 0.9)
        )
        np.testing.assert_array_equal(
            restored.predict_layer(X_test, 50.0, 200.0),
            splice.predict_layer(X_test, 50.0, 200.0),
        )
        restored_summary = _quiet(restored.summary, X_train=X)
        assert restored_summary.weight_semantics == "case"


def test_splice_case_actual_expected_uses_w_squared_variance_and_physical_knots():
    """Case weights use sum(w^2 Var) in actual_expected and physical rows for spline knots."""
    X, y, _, _, _, u = _synthetic_splice_data(n=800, seed=202)
    # Integer weights > 1 so we can compare case vs frequency directly on the same weights
    int_w = np.where(X["x"] > 0.0, 4.0, 1.0)

    sp_case = Splice(
        GammaLS(),
        threshold=u,
        terms=[s("x", k=6, knot_strategy="quantile_rows")],
        weight_semantics="case",
    )
    sp_freq = Splice(
        GammaLS(),
        threshold=u,
        terms=[s("x", k=6, knot_strategy="quantile_rows")],
        weight_semantics="frequency",
    )
    sp_unit = Splice(
        GammaLS(),
        threshold=u,
        terms=[s("x", k=6, knot_strategy="quantile_rows")],
        weight_semantics="case",
    )
    _quiet(sp_case.fit_reml, X, y, int_w)
    _quiet(sp_freq.fit_reml, X, y, int_w)
    _quiet(sp_unit.fit_reml, X, y, np.ones(len(y)))

    # Knots under case match unweighted physical rows (not replication-weighted knots)
    np.testing.assert_allclose(
        sp_case.body_.predictors_[0].features["x"]._knots,
        sp_unit.body_.predictors_[0].features["x"]._knots,
        rtol=0.0,
        atol=0.0,
    )

    # Verify exact sum(w^2 * Var_unit) vs sum(w * Var_unit) in actual_expected
    ae_case = sp_case.actual_expected(X, y, "group", sample_weight=int_w)
    assert ae_case.weight_semantics == "case"
    law = sp_case._law(X, None)
    var_unit = splice_variance(law, u)
    mean_unit = sp_case._mean(law)
    for idx, lvl in enumerate(ae_case.levels):
        mask = X["group"].to_numpy() == lvl
        expected_se = np.sqrt(np.sum((int_w[mask] ** 2) * var_unit[mask])) / np.sum(
            int_w[mask] * mean_unit[mask]
        )
        assert ae_case.ratio_se[idx] == pytest.approx(expected_se, rel=1e-12)

    ae_freq = sp_freq.actual_expected(X, y, "group", sample_weight=int_w)
    assert ae_freq.weight_semantics == "frequency"
    law_f = sp_freq._law(X, None)
    var_f = splice_variance(law_f, u)
    mean_f = sp_freq._mean(law_f)
    for idx, lvl in enumerate(ae_freq.levels):
        mask = X["group"].to_numpy() == lvl
        expected_se_f = np.sqrt(np.sum(int_w[mask] * var_f[mask])) / np.sum(
            int_w[mask] * mean_f[mask]
        )
        assert ae_freq.ratio_se[idx] == pytest.approx(expected_se_f, rel=1e-12)


def test_splice_case_weights_scores_residuals_compare_crps_and_reliability():
    """Scores, residuals, QQ, scale-invariant compare, crps_by_threshold, and mean_reliability work for case weights."""
    X, y, w, _, _, u = _synthetic_splice_data(n=700, seed=203)
    sp_a = _quiet(Splice(GammaLS(), threshold=u, terms=["x"], weight_semantics="case").fit, X, y, w)
    sp_b = _quiet(
        Splice(LogNormalLS(), threshold=u, terms=["x"], weight_semantics="case").fit, X, y, w
    )

    # Scores: per-row weight * unit score, zero-weight rows NaN
    sc = sp_a.scores(X, y, sample_weight=w)
    sc_unit = sp_a.scores(X, y, sample_weight=(w > 0.0).astype(float))
    pos = w > 0.0
    np.testing.assert_allclose(
        sc["log"].to_numpy()[pos], w[pos] * sc_unit["log"].to_numpy()[pos], rtol=1e-12
    )
    np.testing.assert_allclose(
        sc["crps"].to_numpy()[pos], w[pos] * sc_unit["crps"].to_numpy()[pos], rtol=1e-12
    )
    assert np.all(np.isnan(sc["log"].to_numpy()[~pos]))

    # Residuals & posterior draws on SplicedFit with case weights (physical rows, no replication)
    from superglm.distributional.posterior import posterior_draws, posterior_parameters

    reading = SplicedFit.of(sp_a)
    rset = compute_residuals(reading, X, y, sample_weight=w)
    assert rset.weight_semantics == "case"
    assert rset.n_rows == int(np.count_nonzero(pos))
    draws = posterior_draws(reading, 5, seed=13)
    blocks = [blk for _, blk in posterior_parameters(reading, X.iloc[pos], draws)]
    drawn = np.concatenate(blocks, axis=1)
    assert drawn.shape[0] == 5 and drawn.shape[1] == int(np.count_nonzero(pos))
    assert np.all(np.isfinite(drawn))

    # QQ envelope and posterior_predictive on a case-weighted SuperLSS piece (physical rows)
    body_rows = pos & (y <= u)
    body_rset = compute_residuals(
        sp_a.body_._require_fitted(), X.iloc[body_rows], y[body_rows], sample_weight=w[body_rows]
    )
    assert body_rset.weight_semantics == "case"
    assert body_rset.n_rows == int(np.count_nonzero(body_rows))
    qq = qq_payload(sp_a.body_._require_fitted(), body_rset, X=X.iloc[body_rows], n_sim=19)
    assert qq.n_rows == int(np.count_nonzero(body_rows))
    assert np.all(np.isfinite(qq.observed))
    pp = sp_a.body_.posterior_predictive(X.iloc[:20], n_draws=5, seed=13)
    assert pp.shape == (5, 20)
    assert np.all(np.isfinite(pp))

    # Paired compare: exact scale invariance when multiplying all case weights by 10.0!
    for which in ("log", "crps", None):
        cmp_1 = compare(sp_a, sp_b, X, y, which=which, sample_weight=w)
        cmp_10 = compare(sp_a, sp_b, X, y, which=which, sample_weight=10.0 * w)
        assert cmp_1.overall["n"] == int(np.count_nonzero(pos))
        assert cmp_10.overall["n"] == int(np.count_nonzero(pos))
        assert cmp_1.overall["mean_diff"] == pytest.approx(cmp_10.overall["mean_diff"], rel=1e-12)
        assert cmp_1.overall["se"] == pytest.approx(cmp_10.overall["se"], rel=1e-12)
        assert cmp_1.overall["t"] == pytest.approx(cmp_10.overall["t"], rel=1e-12)

    # Mixing case and frequency splices with non-unit weights is refused
    sp_freq = _quiet(
        Splice(GammaLS(), threshold=u, terms=["x"], weight_semantics="frequency").fit, X, y
    )
    with pytest.raises((ValueError, LikelihoodWeightError)):
        compare(sp_a, sp_freq, X, y, which="log", sample_weight=np.full(len(y), 2.0))

    # crps_by_threshold with case weights: weighted curves, exact 1-draw-per-row luck line,
    # and scale-invariant two-model SE when case weights are scaled by 10.0
    thresh = crps_by_threshold(sp_a, X, y, sample_weight=w, decompose=True, n_redraws=19, seed=7)
    assert thresh.weight_reading == "case"
    assert thresh.n_rows == int(np.count_nonzero(pos))
    assert thresh.luck_a is not None
    assert thresh.mcb_a is not None
    assert np.all(np.isfinite(thresh.mcb_a))
    assert np.all(np.isfinite(thresh.luck_a))
    thresh_cmp_1 = crps_by_threshold(sp_a, X, y, b=sp_b, sample_weight=w)
    thresh_cmp_10 = crps_by_threshold(sp_a, X, y, b=sp_b, sample_weight=10.0 * w)
    np.testing.assert_allclose(thresh_cmp_1.difference_se, thresh_cmp_10.difference_se, rtol=1e-12)

    # mean_reliability with case weights: exact 1-draw-per-row model_law band
    rel = mean_reliability(sp_a, X, y, sample_weight=w, n_redraws=19, seed=7)
    assert rel.weight_reading == "case"
    assert rel.band_source == "model_law"
    assert rel.n_rows == int(np.count_nonzero(pos))
    assert rel.lower is not None and np.all(np.isfinite(rel.lower))


def test_splice_case_weights_tail_checks_and_threshold_stability():
    """tail_qq, chance_above, splice_mean_excess, and threshold_stability work cleanly under case weights."""
    X, y, w, _, _, u = _synthetic_splice_data(n=800, seed=204)
    sp = _quiet(Splice(GammaLS(), threshold=u, terms=["x"], weight_semantics="case").fit, X, y, w)
    pos = w > 0.0
    n_pos = int(np.count_nonzero(pos))
    n_above_pos = int(np.count_nonzero(pos & (y > u)))

    # splice_mean_excess: weighted observed curve + exchangeable band, figure=None for non-unit case
    sme = _quiet(splice_mean_excess, sp, X, y, sample_weight=w, redraws=19, seed=11)
    assert sme.figure is None
    assert sme.band_points > 0
    assert np.all(sme.table["n_above"].to_numpy() <= n_pos)

    # tail_qq: physical exceedances + explicit case-weight disclosure
    tqq = _quiet(
        tail_qq, sp, X, y, sample_weight=w, redraws=19, parameter_uncertainty=True, seed=11
    )
    assert tqq.n == n_above_pos
    assert tqq.note is not None
    assert "Case weights entered the fit" in tqq.note
    assert "Hessian" in tqq.note

    # chance_above: physical rows, exact weighted shares, explicit case-weight disclosure
    ca = _quiet(
        chance_above,
        sp,
        X,
        y,
        sample_weight=w,
        steps=5,
        redraws=19,
        parameter_uncertainty=True,
        seed=11,
    )
    assert ca.n_rows == n_pos
    assert ca.n_above == n_above_pos
    expected_obs_share = float(np.sum(w[pos] * (y[pos] > u)) / np.sum(w[pos]))
    assert ca.observed_share == pytest.approx(expected_obs_share, rel=1e-12)
    assert ca.note is not None
    assert "Case-weighted exceedance shares" in ca.note
    assert "Hessian" in ca.note

    # threshold_stability accepts fractional case weights on a case-weighted splice
    stab = _quiet(threshold_stability, X, y, [80.0, 100.0, 120.0], tail=sp, sample_weight=w)
    assert len(stab.table) >= 1
    assert stab.table.loc[stab.table["threshold"] == 100.0, "n_above"].iloc[0] == n_above_pos


# --------------------------------------------------------------------------- #
# 3. Ergonomic offsets=, threshold-u interaction, and both bug regressions
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["split", "layer"])
def test_splice_constructor_offsets_mapping_matches_explicit_declarations(method):
    """Splice(..., offsets=...) matches BoundPredictor(..., offset=...) + exceedance_offset= bit for bit."""
    X, y, w, arr_off, exc_off, u = _synthetic_splice_data(n=600, seed=301)

    off_map: dict[str, object] = {
        "body.mean": ["col_off", arr_off],
        "body.scale": "col_off",
        "tail.scale": arr_off,
    }
    if method == "split":
        off_map["exceedance"] = ["exc_col", exc_off]

    # Via ergonomic offsets= mapping (also mixing a BoundPredictor without offset)
    bf1, tf1 = GammaLS(), GeneralizedParetoLSS()
    sp_map = Splice(
        bf1,
        bf1.scale(cat("group")),
        threshold=u,
        terms=["x"],
        method=method,
        tail=tf1,
        offsets=off_map,
        weight_semantics="case",
    )

    # Via explicit BoundPredictor(..., offset=...) + exceedance_offset=
    bf2, tf2 = GammaLS(), GeneralizedParetoLSS()
    sp_explicit = Splice(
        bf2,
        bf2.mean("x", offset=["col_off", arr_off]),
        bf2.scale(cat("group"), offset="col_off"),
        tf2.scale("x", offset=arr_off),
        threshold=u,
        terms=["x"],
        method=method,
        tail=tf2,
        exceedance_offset=["exc_col", exc_off] if method == "split" else None,
        weight_semantics="case",
    )

    _quiet(sp_map.fit, X, y, w)
    _quiet(sp_explicit.fit, X, y, w)

    pred_offsets: dict[str, object] = {
        "body.mean": arr_off,
        "tail.scale": arr_off,
    }
    if method == "split":
        pred_offsets["exceedance"] = exc_off

    np.testing.assert_array_equal(
        sp_map.predict(X, offsets=pred_offsets),
        sp_explicit.predict(X, offsets=pred_offsets),
    )
    np.testing.assert_array_equal(
        sp_map.predict_quantile(X, 0.9, offsets=pred_offsets),
        sp_explicit.predict_quantile(X, 0.9, offsets=pred_offsets),
    )
    pd.testing.assert_frame_equal(
        sp_map.scores(X, y, sample_weight=w, offsets=pred_offsets),
        sp_explicit.scores(X, y, sample_weight=w, offsets=pred_offsets),
    )

    # fit() and fit_reml() stay offset-free (matching SuperLSS)
    with pytest.raises(TypeError):
        sp_map.fit(X, y, offsets=pred_offsets)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        sp_map.fit_reml(X, y, offsets=pred_offsets)  # type: ignore[call-arg]


def test_splice_constructor_offsets_validation_and_collisions():
    """Unknown keys, layer exceedance offset, non-mappings, and collisions are refused clearly."""
    bf, tf = GammaLS(), GeneralizedParetoLSS()
    with pytest.raises(TypeError, match="offsets must be a mapping"):
        Splice(bf, threshold=100.0, offsets="col_off")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unknown offsets keys 'mean'"):
        Splice(bf, threshold=100.0, offsets={"mean": "col_off"})

    with pytest.raises(ValueError, match="exceedance model belongs to the split method"):
        Splice(bf, threshold=100.0, method="layer", offsets={"exceedance": "exc_col"})

    with pytest.raises(ValueError, match="both as exceedance_offset= and in offsets"):
        Splice(
            bf,
            threshold=100.0,
            exceedance_offset="exc_col",
            offsets={"exceedance": "exc_col"},
        )

    with pytest.raises(ValueError, match="'body.mean' offset was declared both"):
        Splice(
            bf,
            bf.mean("x", offset="col_off"),
            threshold=100.0,
            offsets={"body.mean": "col_off"},
        )

    with pytest.raises(ValueError, match="'tail.scale' offset was declared both"):
        Splice(
            bf,
            tf.scale("x", offset="col_off"),
            threshold=100.0,
            tail=tf,
            offsets={"tail.scale": "col_off"},
        )


def test_splice_threshold_u_offset_interaction():
    """A log-link body offset moves q = 1 - F_body(u) in layer mode, not in split mode."""
    X, y, _, _, _, u = _synthetic_splice_data(n=500, seed=302)
    off = np.zeros(len(X))
    sp_layer = _quiet(
        Splice(GammaLS(), threshold=u, method="layer", offsets={"body.mean": off}).fit, X, y
    )
    sp_split = _quiet(
        Splice(GammaLS(), threshold=u, method="split", offsets={"body.mean": off}).fit, X, y
    )

    q_layer_0 = sp_layer.predict_survival(X.iloc[:10], u, offsets={"body.mean": np.zeros(10)})
    q_layer_hi = sp_layer.predict_survival(X.iloc[:10], u, offsets={"body.mean": np.full(10, 0.5)})
    assert np.all(q_layer_hi > q_layer_0)

    q_split_0 = sp_split.predict_survival(X.iloc[:10], u, offsets={"body.mean": np.zeros(10)})
    q_split_hi = sp_split.predict_survival(X.iloc[:10], u, offsets={"body.mean": np.full(10, 0.5)})
    np.testing.assert_array_equal(q_split_0, q_split_hi)


def test_regression_splice_forecast_uses_kept_offset():
    """Bug #1 regression: _splice_forecast checks pandas Series index, strings, and length via _kept_offset."""
    X, y, w, arr_off, _, u = _synthetic_splice_data(n=400, seed=303)
    X.index = np.arange(1000, 1000 + len(X))
    sp = _quiet(
        Splice(
            GammaLS(),
            threshold=u,
            terms=["x"],
            offsets={"body.mean": arr_off},
            weight_semantics="case",
        ).fit,
        X,
        y,
        w,
    )

    # Misaligned pandas Series index is refused cleanly
    bad_series = pd.Series(arr_off, index=X.index[::-1])
    with pytest.raises(ValueError, match="index must match X"):
        mean_reliability(sp, X, y, sample_weight=w, offsets={"body.mean": bad_series}, n_redraws=5)

    # Column name string in prediction offsets= is refused with ValueError (not IndexError)
    with pytest.raises(ValueError, match="replacement"):
        mean_reliability(sp, X, y, sample_weight=w, offsets={"body.mean": "col_off"}, n_redraws=5)

    # Wrong length is refused with ValueError (not IndexError)
    with pytest.raises(ValueError, match="length"):
        mean_reliability(
            sp, X, y, sample_weight=w, offsets={"body.mean": arr_off[:10]}, n_redraws=5
        )

    # Aligned Series works cleanly
    good_series = pd.Series(arr_off, index=X.index)
    rel = mean_reliability(
        sp, X, y, sample_weight=w, offsets={"body.mean": good_series}, n_redraws=19
    )
    assert rel.band_source == "model_law"


def test_regression_layer_fit_object_dtype_offset_with_invalid_zero_weight_row():
    """Bug #2 regression: layer-method _fit coerces object-dtype array offsets via sum_offset_sources."""
    X, y, w, arr_off, _, u = _synthetic_splice_data(n=400, seed=304)
    # Build an object-dtype array offset with an invalid non-numeric value on a zero-weight row
    zero_row = int(np.flatnonzero(w == 0.0)[0])
    dirty_arr = np.empty(len(arr_off), dtype=object)
    dirty_arr[:] = arr_off
    dirty_arr[zero_row] = "invalid_at_zero_weight"

    sp = Splice(
        GammaLS(),
        threshold=u,
        terms=["x"],
        method="layer",
        offsets={"body.mean": dirty_arr},
        weight_semantics="case",
    )
    _quiet(sp.fit, X, y, w)

    # Compare against clean float64 offset on positive rows
    clean_arr = arr_off.copy()
    clean_arr[zero_row] = 0.0
    sp_clean = Splice(
        GammaLS(),
        threshold=u,
        terms=["x"],
        method="layer",
        offsets={"body.mean": clean_arr},
        weight_semantics="case",
    )
    _quiet(sp_clean.fit, X, y, w)

    pos = w > 0.0
    np.testing.assert_allclose(
        sp.predict(X.iloc[pos], offsets={"body.mean": arr_off[pos]}),
        sp_clean.predict(X.iloc[pos], offsets={"body.mean": arr_off[pos]}),
        rtol=1e-12,
    )


# --------------------------------------------------------------------------- #
# 4. Editor integration with case weights, unit prior weights, and offsets
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["split", "layer"])
def test_editor_splice_case_weights_and_offsets_end_to_end(method, tmp_path):
    """EditorSession opens, scores, runs Assess checks, edits, and exports case-weighted splices with offsets."""
    X, y, w, arr_off, exc_off, u = _synthetic_splice_data(n=700, seed=401)
    X_tr, y_tr, w_tr = X.iloc[:500].reset_index(drop=True), y[:500], w[:500]
    X_va, y_va, w_va = X.iloc[500:].reset_index(drop=True), y[500:], w[500:]
    arr_tr, arr_va = arr_off[:500], arr_off[500:]
    exc_tr, exc_va = exc_off[:500], exc_off[500:]

    off_decl: dict[str, object] = {"body.mean": ["col_off", arr_tr], "tail.scale": arr_tr}
    tr_off: dict[str, object] = {"body.mean": arr_tr, "tail.scale": arr_tr}
    va_off: dict[str, object] = {"body.mean": arr_va, "tail.scale": arr_va}
    if method == "split":
        off_decl["exceedance"] = exc_tr
        tr_off["exceedance"] = exc_tr
        va_off["exceedance"] = exc_va

    splice = _quiet(
        Splice(
            GammaLS(),
            threshold=u,
            terms=[cat("group"), s("x", k=5)],
            method=method,
            offsets=off_decl,
            weight_semantics="case",
        ).fit_reml,
        X_tr,
        y_tr,
        w_tr,
    )

    session = edit(
        splice,
        train_data=(X_tr, y_tr, w_tr, tr_off),
        validation_data=(X_va, y_va, w_va, va_off),
        with_se=False,
    )
    payload = splice_session_payload(session)
    assert payload
    # Case weights label the weight bar 'weight' rather than 'rows'
    labelled = [
        term["exposure"]["label"] for term in payload.values() if term.get("exposure") is not None
    ]
    assert labelled and all(lbl == "weight" for lbl in labelled)

    # Validation & Summary payloads
    val_ds = session._evaluation_data["validation"]
    val_scores = splice_dataset_scores(session.model, val_ds)
    assert "error" not in val_scores
    assert all(np.isfinite(val_scores[k]) for k in ("log_score", "crps", "actual_expected"))
    summary_payload = splice_summary_payload(session.model, session.model)
    assert summary_payload["available"] is True

    # Assess checks on validation split with fractional case weights
    inputs = check_inputs(session.model, session.terms)
    for report in CHECK_REPORTS:
        body = check_body(report, session.model, val_ds, inputs=inputs)
        assert body["available"] is True, f"{report} failed: {body}"
    for report, g_inputs in (
        ("check_exceedance", (str(int(u)),)),
        ("check_threshold_calibration", ()),
    ):
        body = check_body(report, session.model, val_ds, inputs=inputs, graph_inputs=g_inputs)
        assert body["available"] is True, f"{report} failed: {body}"

    # Edit a term, compare against reference, and export + joblib round-trip
    group_key = "body.mean:group"
    session.select_levels(group_key, ["B"]).shift(group_key, 0.05)
    edited_splice = session.to_model()
    assert edited_splice.weight_semantics == "case"

    paired = splice_paired_metrics(edited_splice, splice, val_ds)
    assert np.isfinite(paired["log_score"]["difference"])
    assert np.isfinite(paired["crps"]["difference"])

    # Compare Assess check (mean + quantile Murphy modes) on edited vs reference case-weighted splice
    cmp_body = check_body(
        "check_compare",
        edited_splice,
        val_ds,
        inputs=inputs,
        against=session.reference_model,
    )
    assert cmp_body["available"] is True

    out_file = tmp_path / f"edited_case_{method}.joblib"
    joblib.dump(edited_splice, out_file)
    loaded = joblib.load(out_file)
    assert loaded.weight_semantics == "case"
    np.testing.assert_array_equal(
        loaded.predict(X_va, offsets=va_off),
        edited_splice.predict(X_va, offsets=va_off),
    )


def test_editor_splice_prior_unit_opens_and_refuses_non_unit_validation_weights():
    """A unit-prior splice opens in edit() and refuses non-unit weights in a validation split."""
    X, y, _, _, _, u = _synthetic_splice_data(n=500, seed=402)
    X_tr, y_tr = X.iloc[:350].reset_index(drop=True), y[:350]
    X_va, y_va = X.iloc[350:].reset_index(drop=True), y[350:]
    unit_tr = np.ones(len(y_tr))
    unit_tr[::25] = 0.0

    splice = _quiet(
        Splice(
            GammaLS(),
            threshold=u,
            terms=[cat("group")],
            weight_semantics="prior",
        ).fit,
        X_tr,
        y_tr,
        unit_tr,
    )
    session = edit(
        splice,
        train_data=(X_tr, y_tr, unit_tr),
        validation_data=(X_va, y_va, np.ones(len(y_va))),
        with_se=False,
    )
    val_scores = splice_dataset_scores(session.model, session._evaluation_data["validation"])
    assert "error" not in val_scores

    bad_val = EvaluationDataset(
        name="validation",
        label="Validation",
        X=X_va,
        y=y_va,
        sample_weight=np.full(len(y_va), 2.5),
    )
    from superglm.editor.splice.rows import PRIOR_WEIGHTS

    reason = splice_rows_reason(session.model, bad_val)
    assert reason == PRIOR_WEIGHTS.format(split="Validation")


def test_superglm_tweedie_case_weights_fit_stats_match_weighted_unit_ll():
    """SuperGLM(Tweedie, weight_semantics='case') computes stored fit-stat log-likelihoods on the unit law."""
    from superglm._tweedie import tweedie_logpdf
    from superglm.distributions import Tweedie, weighted_log_likelihood

    rng = np.random.default_rng(501)
    n = 120
    x = rng.uniform(-1.0, 1.0, n)
    X = pd.DataFrame({"x": x})
    w = rng.uniform(0.3, 3.2, n)
    mu_true = np.exp(0.4 + 0.35 * x)
    n_comp = rng.poisson(1.4 * mu_true**0.5)
    y = np.array(
        [rng.gamma(2.0 * k, scale=0.5) if k > 0 else 0.0 for k in n_comp],
        dtype=np.float64,
    )

    fam = Tweedie(p=1.5)
    model = SuperGLM(family=fam, terms=["x"], weight_semantics="case")
    _quiet(model.fit, X, y, sample_weight=w)

    mu = model.predict(X)
    phi = float(model.result.phi_likelihood)
    expected_ll = float(np.sum(w * tweedie_logpdf(y, mu, phi, 1.5, weights=np.ones(n))))
    prior_ll = float(np.sum(tweedie_logpdf(y, mu, phi, 1.5, weights=w)))
    assert abs(expected_ll - prior_ll) > 5.0

    assert model._fit_stats.log_likelihood == pytest.approx(expected_ll, rel=1e-11)
    assert model.metrics(X, y, sample_weight=w).log_likelihood == pytest.approx(
        expected_ll, rel=1e-11
    )
    assert model._fit_stats.log_likelihood == pytest.approx(
        weighted_log_likelihood(fam, y, mu, w, phi, weight_semantics="case"), rel=1e-12
    )

    null_mu = np.full(n, float(np.sum(w * y) / np.sum(w)))
    expected_null_ll = float(np.sum(w * tweedie_logpdf(y, null_mu, phi, 1.5, weights=np.ones(n))))
    assert model._fit_stats.null_log_likelihood == pytest.approx(expected_null_ll, rel=1e-11)


def test_lss_calibration_case_weights_uses_kish_neff_and_w_squared_tail_se():
    """SuperLSS.calibration() under case weights is scale-invariant and matches Kish n_eff / sum w^2 p(1-p)."""
    from superglm.export.lss_rating_tables import _family_notes

    rng = np.random.default_rng(502)
    n = 400
    x = rng.uniform(-1.0, 1.0, n)
    X = pd.DataFrame({"x": x})
    w = rng.uniform(0.2, 3.8, n)
    w[::25] = 0.0
    pos = w > 0.0
    w_pos = w[pos]
    y_gauss = rng.normal(2.0 + 0.6 * x, np.exp(0.2 + 0.15 * x))

    g_fam = GaussianLS()
    g_model = SuperLSS(g_fam, g_fam.location("x"), g_fam.scale("x"), weight_semantics="case")
    _quiet(g_model.fit, X, y_gauss, w)

    cal_1 = g_model.calibration(
        X, y_gauss, sample_weight=w, thresholds=(2.5,), by_parameter_deciles=True
    )
    cal_10 = g_model.calibration(
        X, y_gauss, sample_weight=10.0 * w, thresholds=(2.5,), by_parameter_deciles=True
    )

    # Coverage and quantile SEs are 100% scale-invariant and match Kish n_eff = (sum w)^2 / sum w^2
    np.testing.assert_allclose(cal_1.coverage["realised"], cal_10.coverage["realised"], rtol=1e-12)
    np.testing.assert_allclose(cal_1.coverage["se"], cal_10.coverage["se"], rtol=1e-12)
    np.testing.assert_allclose(
        cal_1.quantiles["realised_exceedance"], cal_10.quantiles["realised_exceedance"], rtol=1e-12
    )
    np.testing.assert_allclose(cal_1.quantiles["se"], cal_10.quantiles["se"], rtol=1e-12)

    n_eff_all = float(np.sum(w_pos) ** 2 / np.sum(w_pos**2))
    cov_all = cal_1.coverage[cal_1.coverage["group"] == "all"]
    expected_cov_se = np.sqrt(cov_all["realised"] * (1.0 - cov_all["realised"]) / n_eff_all)
    np.testing.assert_allclose(cov_all["se"], expected_cov_se, rtol=1e-12)
    expected_q_se = np.sqrt(
        cal_1.quantiles["realised_exceedance"]
        * (1.0 - cal_1.quantiles["realised_exceedance"])
        / n_eff_all
    )
    np.testing.assert_allclose(cal_1.quantiles["se"], expected_q_se, rtol=1e-12)

    # Tail total SE uses sqrt(sum w^2 p (1 - p)), scaling linearly with weight scale
    params = g_model.predict_parameters(X.iloc[pos])
    p_above = stats.norm.sf(2.5, loc=params["location"], scale=params["scale"])
    expected_tail_se = float(np.sqrt(np.sum((w_pos**2) * p_above * (1.0 - p_above))))
    tail_all_1 = cal_1.tails[cal_1.tails["group"] == "all"].iloc[0]
    tail_all_10 = cal_10.tails[cal_10.tails["group"] == "all"].iloc[0]
    assert tail_all_1["se"] == pytest.approx(expected_tail_se, rel=1e-11)
    assert tail_all_10["se"] == pytest.approx(10.0 * tail_all_1["se"], rel=1e-12)
    assert (tail_all_1["realised"] - tail_all_1["expected"]) / tail_all_1["se"] == pytest.approx(
        (tail_all_10["realised"] - tail_all_10["expected"]) / tail_all_10["se"], rel=1e-12
    )

    # Randomised atom family (TweedieLSS) under case weights preserves case weights & Kish SE
    tw_fam = TweedieLSS()
    n_comp = rng.poisson(1.1 * np.exp(0.3 * x))
    y_tw = np.array(
        [rng.gamma(2.0 * k, scale=0.6) if k > 0 else 0.0 for k in n_comp],
        dtype=np.float64,
    )
    tw_model = SuperLSS(tw_fam, tw_fam.mu("x"), tw_fam.phi(), tw_fam.p(), weight_semantics="case")
    _quiet(tw_model.fit, X, y_tw, w)
    tw_cal_1 = tw_model.calibration(
        X, y_tw, sample_weight=w, thresholds=(1.5,), by_parameter_deciles=False, seed=19
    )
    tw_cal_10 = tw_model.calibration(
        X, y_tw, sample_weight=10.0 * w, thresholds=(1.5,), by_parameter_deciles=False, seed=19
    )
    assert tw_cal_1.calibration_law == "randomised_pit"
    assert tw_cal_1.coverage["weight"].iloc[0] == pytest.approx(float(np.sum(w_pos)), rel=1e-12)
    np.testing.assert_allclose(tw_cal_1.coverage["se"], tw_cal_10.coverage["se"], rtol=1e-12)
    np.testing.assert_allclose(tw_cal_1.quantiles["se"], tw_cal_10.quantiles["se"], rtol=1e-12)
    np.testing.assert_allclose(tw_cal_10.tails["se"], 10.0 * tw_cal_1.tails["se"], rtol=1e-12)

    # Export notes for TweedieLSS under case weights use unit-law rate without w* scaling
    notes = _family_notes("TweedieLSS", tw_model)
    assert notes and "w * mean" not in notes[0] and "case weight" in notes[0]


def test_glm_actual_expected_case_weights_uses_squared_weight_variance():
    """SuperGLM actual_expected_table under case weights uses w^2 phi V(mu) and is scale-invariant."""
    from superglm.inference.checks import actual_expected_table

    rng = np.random.default_rng(503)
    n = 120
    x = rng.uniform(-1.0, 1.0, n)
    X = pd.DataFrame({"x": x, "band": np.where(x < 0.0, "lo", "hi")})
    w_var = rng.uniform(0.4, 3.6, n)
    w_const = np.full(n, 4.0)

    # Poisson: non-unit case weights use normal approximation with Var(w Y) = w^2 mu
    y_pois = rng.poisson(np.exp(0.7 + 0.4 * x)).astype(float)
    pois = SuperGLM(family="poisson", terms=["x"], weight_semantics="case")
    _quiet(pois.fit, X, y_pois, sample_weight=w_var)

    ae_1 = actual_expected_table(pois, X, y_pois, X["band"], sample_weight=w_var, name="band")
    ae_4 = actual_expected_table(pois, X, y_pois, X["band"], sample_weight=4.0 * w_var, name="band")
    assert ae_1.interval == "normal_approximation"
    assert ae_4.interval == "normal_approximation"
    np.testing.assert_allclose(ae_1.ratio, ae_4.ratio, rtol=1e-12)
    np.testing.assert_allclose(ae_1.lower, ae_4.lower, rtol=1e-12)
    np.testing.assert_allclose(ae_1.upper, ae_4.upper, rtol=1e-12)

    # Constant weight 4.0 matches analytic 2*z*sqrt(sum w^2 mu)/sum(w mu) = 2*z*sqrt(sum mu)/sum(mu)
    ae_c = actual_expected_table(pois, X, y_pois, X["band"], sample_weight=w_const, name="band")
    mu_p = pois.predict(X)
    for idx, label in enumerate(ae_c.label):
        mask = X["band"].to_numpy() == label
        expected_half = (
            ae_c.z
            * np.sqrt(np.sum((w_const[mask] ** 2) * mu_p[mask]))
            / np.sum(w_const[mask] * mu_p[mask])
        )
        assert (ae_c.upper[idx] - ae_c.lower[idx]) / 2.0 == pytest.approx(expected_half, rel=1e-12)

    # Gamma: non-Poisson GLM under case weights is also 100% scale-invariant
    y_gam = rng.gamma(shape=5.0, scale=np.exp(1.2 + 0.3 * x) / 5.0)
    gam = SuperGLM(family="gamma", terms=["x"], weight_semantics="case")
    _quiet(gam.fit, X, y_gam, sample_weight=w_var)
    g_1 = actual_expected_table(gam, X, y_gam, X["band"], sample_weight=w_var, name="band")
    g_4 = actual_expected_table(gam, X, y_gam, X["band"], sample_weight=4.0 * w_var, name="band")
    np.testing.assert_allclose(g_1.ratio, g_4.ratio, rtol=1e-12)
    np.testing.assert_allclose(g_1.lower, g_4.lower, rtol=1e-12)
    np.testing.assert_allclose(g_1.upper, g_4.upper, rtol=1e-12)


def test_glm_null_replicates_integer_case_weights_scale_one_unit_draw():
    """glm_null_replicates multiplies one unit-law draw by w even when case weights are integers > 1."""
    from superglm.inference.checks import (
        actual_expected_table,
        glm_null_replicates,
        glm_residual_rows,
    )

    rng = np.random.default_rng(504)
    n = 60
    x = rng.uniform(-0.5, 0.5, n)
    X = pd.DataFrame({"x": x, "band": np.where(x < 0.0, "lo", "hi")})
    y = rng.poisson(3.1 * np.exp(0.2 * x)).astype(float)
    w = np.full(n, 4.0)
    w[0] = 0.0

    model = SuperGLM(family="poisson", terms=["x"], weight_semantics="case")
    _quiet(model.fit, X, y, sample_weight=w)

    rows = glm_residual_rows(model, X, y, sample_weight=w, seed=17)
    assert rows.n_rows == n - 1
    assert rows.expanded is False

    reps = glm_null_replicates(model, X, rows, n_draws=400, parameter_uncertainty=False, seed=17)
    # Zero-weight row contributes 0; every positive-weight row's total is 4 * integer Poisson draw
    assert np.all(reps.totals[:, 0] == 0.0)
    pos_totals = reps.totals[:, 1:]
    np.testing.assert_array_equal(pos_totals % 4.0, 0.0)
    # Empirical variance is w^2 * mu = 16 * mu, not w * mu = 4 * mu
    mu_pos = model.predict(X)[1:]
    emp_var = np.var(pos_totals, axis=0, ddof=1)
    assert float(np.mean(emp_var / mu_pos)) > 12.0

    # Replicate-calibrated A/E table matches under w and 4*w scaling
    rows_16 = glm_residual_rows(model, X, y, sample_weight=4.0 * w, seed=17)
    reps_16 = glm_null_replicates(
        model, X, rows_16, n_draws=99, parameter_uncertainty=False, seed=17
    )
    reps_4 = glm_null_replicates(model, X, rows, n_draws=99, parameter_uncertainty=False, seed=17)
    ae_4 = actual_expected_table(
        model, X, y, X["band"], sample_weight=w, replicates=reps_4, name="band"
    )
    ae_16 = actual_expected_table(
        model, X, y, X["band"], sample_weight=4.0 * w, replicates=reps_16, name="band"
    )
    np.testing.assert_allclose(ae_4.lower, ae_16.lower, rtol=1e-12)
    np.testing.assert_allclose(ae_4.upper, ae_16.upper, rtol=1e-12)


def test_lss_offset_check_case_weights_is_scale_invariant():
    """SuperLSS offset_check() under case weights retains w^2 score meat so slope_se is scale-invariant."""
    from superglm.offset_diagnostics import offset_check

    rng = np.random.default_rng(505)
    n = 300
    x = rng.uniform(-1.0, 1.0, n)
    off = rng.normal(0.0, 0.35, n)
    X = pd.DataFrame({"x": x, "off": off})
    w = rng.uniform(0.3, 2.7, n)
    w[::30] = 0.0
    y = rng.gamma(shape=4.0, scale=np.exp(2.0 + 0.4 * x + 1.0 * off) / 4.0)

    fam = GammaLS()
    model = SuperLSS(fam, fam.mean("x", offset="off"), fam.scale(), weight_semantics="case")
    _quiet(model.fit, X, y, w)

    chk_1 = offset_check(model, X, y, sample_weight=w)
    chk_4 = offset_check(model, X, y, sample_weight=4.0 * w)
    assert chk_1.slope == pytest.approx(chk_4.slope, rel=1e-11)
    assert chk_1.slope_se == pytest.approx(chk_4.slope_se, rel=1e-11)
    assert chk_1.z == pytest.approx(chk_4.z, rel=1e-11)
    np.testing.assert_allclose(chk_1.bands["lower"], chk_4.bands["lower"], rtol=1e-11)
    np.testing.assert_allclose(chk_1.bands["upper"], chk_4.bands["upper"], rtol=1e-11)


def test_splice_column_only_offsets_work_in_spliced_fit_and_editor_compare():
    """Column-only Splice offsets work in SplicedFit._predict_parameters_resolved and Editor check_compare; layer accepts exceedance=None."""
    from superglm.distributional.checks.compare import _quantiles_at
    from superglm.distributional.checks.scores import _scoring_rows

    X, y, w, _, _, u = _synthetic_splice_data(n=500, seed=506)
    X_tr, y_tr, w_tr = X.iloc[:350].reset_index(drop=True), y[:350], w[:350]
    X_va, y_va, w_va = X.iloc[350:].reset_index(drop=True), y[350:], w[350:]

    # Split splice with column-only offsets on body and exceedance
    sp_split = _quiet(
        Splice(
            GammaLS(),
            threshold=u,
            terms=[cat("group"), "x"],
            offsets={"body.mean": "col_off", "exceedance": "exc_col"},
            weight_semantics="case",
        ).fit,
        X_tr,
        y_tr,
        w_tr,
    )
    # Layer splice accepts offsets={"exceedance": None} cleanly
    sp_layer = _quiet(
        Splice(
            GammaLS(),
            threshold=u,
            terms=[cat("group"), "x"],
            method="layer",
            offsets={"body.mean": "col_off", "exceedance": None},
            weight_semantics="case",
        ).fit,
        X_tr,
        y_tr,
        w_tr,
    )

    for sp in (sp_split, sp_layer):
        reading = SplicedFit.of(sp)
        rows = _scoring_rows(reading, X_va, y_va, sample_weight=w_va, offsets=None)
        qs = _quantiles_at(reading, rows, (0.5, 0.9))
        assert all(np.all(np.isfinite(q)) for q in qs)

        session = edit(
            sp,
            train_data=(X_tr, y_tr, w_tr),
            validation_data=(X_va, y_va, w_va),
            with_se=False,
        )
        session.select_levels("body.mean:group", ["B"]).shift("body.mean:group", 0.08)
        edited = session.to_model()
        val_ds = session._evaluation_data["validation"]
        inputs = check_inputs(session.model, session.terms)
        cmp_body = check_body(
            "check_compare", edited, val_ds, inputs=inputs, against=session.reference_model
        )
        assert cmp_body["available"] is True


def test_case_weights_murphy_quantile_and_score_ladder_normalized_and_scale_invariant():
    """compare(..., murphy_quantile=...) and score_ladder handle normalized sub-unit case weights and are scale-invariant."""
    from superglm import score_ladder

    rng = np.random.default_rng(507)
    n = 300
    x = rng.uniform(-1.0, 1.0, n)
    X = pd.DataFrame({"x": x})
    y = rng.gamma(shape=4.0, scale=np.exp(1.5 + 0.35 * x) / 4.0)
    w = rng.uniform(0.2, 2.8, n)
    w[::30] = 0.0
    w_norm = w / float(np.sum(w))
    n_pos = int(np.count_nonzero(w > 0.0))

    g1, g2 = GammaLS(), GammaLS()
    m1 = _quiet(SuperLSS(g1, g1.mean("x"), g1.scale(), weight_semantics="case").fit, X, y, w)
    m2 = _quiet(SuperLSS(g2, g2.mean(), g2.scale(), weight_semantics="case").fit, X, y, w)

    cmp_1 = m1.compare(m2, X, y, sample_weight=w, murphy_quantile=0.5)
    cmp_10 = m1.compare(m2, X, y, sample_weight=10.0 * w, murphy_quantile=0.5)
    cmp_norm = m1.compare(m2, X, y, sample_weight=w_norm, murphy_quantile=0.5)
    assert cmp_norm.murphy is not None and cmp_1.murphy is not None and cmp_10.murphy is not None
    np.testing.assert_allclose(cmp_1.murphy.thresholds, cmp_10.murphy.thresholds, rtol=1e-12)
    np.testing.assert_allclose(cmp_1.murphy.thresholds, cmp_norm.murphy.thresholds, rtol=1e-12)
    np.testing.assert_allclose(cmp_1.murphy.difference_se, cmp_10.murphy.difference_se, rtol=1e-12)
    np.testing.assert_allclose(
        cmp_1.murphy.difference_se, cmp_norm.murphy.difference_se, rtol=1e-12
    )

    lad_1 = score_ladder({"x": m1, "const": m2}, X, y, sample_weight=w)
    lad_10 = score_ladder({"x": m1, "const": m2}, X, y, sample_weight=10.0 * w)
    lad_norm = score_ladder({"x": m1, "const": m2}, X, y, sample_weight=w_norm)
    assert lad_1.n_observations == n_pos
    assert lad_10.n_observations == n_pos
    assert lad_norm.n_observations == n_pos
    for r1, r10, rn in zip(lad_1.rungs, lad_10.rungs, lad_norm.rungs, strict=True):
        assert r1.name == r10.name == rn.name
        assert r1.gap == pytest.approx(r10.gap, rel=1e-12)
        assert r1.gap == pytest.approx(rn.gap, rel=1e-12)
        if np.isfinite(r1.se):
            assert r1.se == pytest.approx(r10.se, rel=1e-12)
            assert r1.se == pytest.approx(rn.se, rel=1e-12)
        if np.isfinite(r1.t):
            assert r1.t == pytest.approx(r10.t, rel=1e-12)
            assert r1.t == pytest.approx(rn.t, rel=1e-12)


def test_case_weights_pearson_dispersion_and_editor_weight_reading():
    """mean_reliability().pearson_dispersion and Editor check_mean/check_exceedance stay scale-invariant and report weight_reading='case'."""
    rng = np.random.default_rng(508)
    n = 350
    x = rng.uniform(-1.0, 1.0, n)
    exp = rng.uniform(0.5, 2.5, n)
    X = pd.DataFrame({"x": x})
    w = rng.uniform(0.3, 3.2, n)

    # SuperGLM Poisson with and without exposure
    y_pois = rng.poisson(exp * np.exp(0.3 + 0.4 * x)).astype(float)
    pois = SuperGLM(family="poisson", terms=["x"], weight_semantics="case")
    _quiet(pois.fit, X, y_pois, sample_weight=w, offset=np.log(exp))
    rel_p1 = mean_reliability(pois, X, y_pois, sample_weight=w, offset=np.log(exp), n_redraws=19)
    rel_p100 = mean_reliability(
        pois, X, y_pois, sample_weight=100.0 * w, offset=np.log(exp), n_redraws=19
    )
    assert rel_p1.pearson_dispersion == pytest.approx(rel_p100.pearson_dispersion, rel=1e-12)
    rel_pe1 = mean_reliability(
        pois, X, y_pois, sample_weight=w, offset=np.log(exp), exposure=exp, n_redraws=19
    )
    rel_pe100 = mean_reliability(
        pois, X, y_pois, sample_weight=100.0 * w, offset=np.log(exp), exposure=exp, n_redraws=19
    )
    assert rel_pe1.pearson_dispersion == pytest.approx(rel_pe100.pearson_dispersion, rel=1e-12)

    # Editor check_mean and check_exceedance on case-weighted NegativeBinomialLS
    nb = NegativeBinomialLS()
    y_nb = rng.negative_binomial(3, 3.0 / (3.0 + np.exp(0.5 + 0.3 * x))).astype(float)
    nb_model = _quiet(
        SuperLSS(nb, nb.mean("x"), nb.theta(), weight_semantics="case").fit, X, y_nb, w
    )
    ds_1 = EvaluationDataset("validation", "Validation", X, y_nb, sample_weight=w)
    ds_10 = EvaluationDataset("validation", "Validation", X, y_nb, sample_weight=10.0 * w)
    m_1 = check_body("check_mean", nb_model, ds_1, inputs=["x"])
    m_10 = check_body("check_mean", nb_model, ds_10, inputs=["x"])
    assert m_1["reliability"]["weight_reading"] == "case"
    assert m_1["reliability"]["pearson_dispersion"] == pytest.approx(
        m_10["reliability"]["pearson_dispersion"], rel=1e-12
    )
    e_1 = check_body("check_exceedance", nb_model, ds_1, inputs=["x"], graph_inputs=("2",))
    e_10 = check_body("check_exceedance", nb_model, ds_10, inputs=["x"], graph_inputs=("2",))
    assert e_1["reliability"]["weight_reading"] == "case"
    assert e_1["reliability"]["pearson_dispersion"] == pytest.approx(
        e_10["reliability"]["pearson_dispersion"], rel=1e-12
    )


def test_superglm_and_superlss_case_weights_extreme_scales_and_reml_guidance():
    """Case weights preserve Pearson phi, positive BIC, and LSS convergence across extreme weight scales and give clear REML guidance."""
    from superglm.distributions import Tweedie
    from superglm.offset_diagnostics import offset_check

    rng = np.random.default_rng(509)
    n = 160
    x = rng.uniform(-1.0, 1.0, n)
    off = rng.normal(0.0, 0.25, n)
    X = pd.DataFrame({"x": x})
    w = rng.uniform(0.3, 2.7, n)
    w_norm = w / float(np.sum(w))
    w_tiny = np.ldexp(w, -600)

    # SuperGLM Gamma: Pearson phi, phi_likelihood, and BIC under w, w_norm, and 2**-600 * w
    y_gam = rng.gamma(shape=4.0, scale=np.exp(1.0 + 0.4 * x) / 4.0)
    m_1 = _quiet(SuperGLM(family="gamma", terms=["x"], weight_semantics="case").fit, X, y_gam, w)
    m_norm = _quiet(
        SuperGLM(family="gamma", terms=["x"], weight_semantics="case").fit, X, y_gam, w_norm
    )
    m_tiny = _quiet(
        SuperGLM(family="gamma", terms=["x"], weight_semantics="case").fit, X, y_gam, w_tiny
    )
    assert m_1.result.phi == pytest.approx(m_norm.result.phi, rel=1e-11)
    assert m_1.result.phi == pytest.approx(m_tiny.result.phi, rel=1e-11)
    assert m_1.result.phi_likelihood == pytest.approx(m_tiny.result.phi_likelihood, rel=1e-10)
    # Lifted case weights keep exact 2**300 SE scaling for both estimated-scale and known-scale families
    se_1 = m_1.metrics(X, y_gam, sample_weight=w).coefficient_se["x"]
    se_tiny = m_tiny.metrics(X, y_gam, sample_weight=w_tiny).coefficient_se["x"]
    np.testing.assert_allclose(se_tiny, np.ldexp(se_1, 300), rtol=1e-10)
    met_norm = m_norm.metrics(X, y_gam, sample_weight=w_norm)
    assert met_norm.bic > met_norm.aic  # log(n_pos) > 2 for n = 160

    # SuperGLM unknown-dispersion fit_reml with sum(w) below profile threshold gives actionable rescale guidance
    for fam, w_bad in (("gaussian", w_norm), ("gamma", w_norm), (Tweedie(p=1.5), 0.4 * w_norm)):
        y_fit = y_gam if fam != "gaussian" else rng.normal(1.0 + 0.5 * x, 0.5)
        with pytest.raises(ValueError, match="(?i)rescale positive case weights to have mean 1"):
            _quiet(
                SuperGLM(family=fam, terms=[s("x", k=5)], weight_semantics="case").fit_reml,
                X,
                y_fit,
                w_bad,
            )

    # SuperGLM Poisson fit_reml at sum(w) = 1.0 on n = 160 does not warn about "1 observations"
    y_pois = rng.poisson(np.exp(0.4 + 0.3 * x + off)).astype(float)
    p_1 = _quiet(SuperGLM(family="poisson", terms=["x"], weight_semantics="case").fit, X, y_pois, w)
    p_tiny = _quiet(
        SuperGLM(family="poisson", terms=["x"], weight_semantics="case").fit, X, y_pois, w_tiny
    )
    np.testing.assert_allclose(
        p_tiny.metrics(X, y_pois, sample_weight=w_tiny).coefficient_se["x"],
        np.ldexp(p_1.metrics(X, y_pois, sample_weight=w).coefficient_se["x"], 300),
        rtol=1e-10,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SuperGLM(family="poisson", terms=[s("x", k=5)], weight_semantics="case").fit_reml(
            X, y_pois, sample_weight=w_norm
        )
    assert not any("1 observations" in str(item.message) for item in caught)

    # SuperGLM Poisson non-integer response warns under case weights; {0,1} case offset_check uses garwood
    with pytest.warns(PriorWeightLatticeWarning, match='weight_semantics="case"'):
        SuperGLM(family="poisson", terms=["x"], weight_semantics="case").fit(
            X, y_gam, sample_weight=w
        )
    w_unit0 = np.ones(n)
    w_unit0[0] = 0.0
    pois_off = _quiet(
        SuperGLM(family="poisson", terms=["x"], weight_semantics="case").fit,
        X,
        y_pois,
        sample_weight=w_unit0,
        offset=off,
    )
    assert (
        offset_check(pois_off, X, y_pois, sample_weight=w_unit0, offset=off).interval == "garwood"
    )

    # Tweedie estimate_p refusal under case weights does not mention expanding replication counts
    tw_glm = SuperGLM(family=Tweedie(p=1.5), terms=["x"], weight_semantics="case")
    with pytest.raises(ValueError, match='weight_semantics="case"') as exc_info:
        tw_glm.estimate_p(X, y_gam, sample_weight=w)
    assert "replication counts" not in str(exc_info.value)

    # SuperLSS GammaLS and GaussianLS stay accurate and converged at tiny (1e-9) and huge (1e9) case weights
    g1, g2, g3 = GammaLS(), GammaLS(), GammaLS()
    lss_1 = _quiet(SuperLSS(g1, g1.mean("x"), g1.scale(), weight_semantics="case").fit, X, y_gam, w)
    lss_small = _quiet(
        SuperLSS(g2, g2.mean("x"), g2.scale(), weight_semantics="case").fit, X, y_gam, 1e-9 * w
    )
    lss_large = _quiet(
        SuperLSS(g3, g3.mean("x"), g3.scale(), weight_semantics="case").fit, X, y_gam, 1e9 * w
    )
    assert lss_small.result_.converged and lss_large.result_.converged
    np.testing.assert_allclose(lss_1.predict(X), lss_small.predict(X), rtol=1e-6)
    np.testing.assert_allclose(lss_1.predict(X), lss_large.predict(X), rtol=1e-6)


def test_case_weights_extreme_scale_overflow_underflow_safety():
    """Vuong, actual_expected (LSS & Splice), offset_check, and threshold_stability handle extreme scales cleanly."""
    from superglm.offset_diagnostics import offset_check
    from superglm.stats import vuong_test

    X, y, w, _, _, u = _synthetic_splice_data(n=300, seed=510)
    pos = w > 0.0
    w_small = 1e-170 * w
    w_large = 1e160 * w

    # Vuong test under case weights is exact and invariant across 1e-170 .. 1e160
    m_a = _quiet(SuperGLM(family="gamma", terms=["x"], weight_semantics="case").fit, X, y, w)
    m_b = _quiet(SuperGLM(family="gamma", terms=[], weight_semantics="case").fit, X, y, w)
    v_1 = vuong_test(m_a, m_b, X, y, sample_weight=w)
    v_s = vuong_test(m_a, m_b, X, y, sample_weight=w_small)
    v_l = vuong_test(m_a, m_b, X, y, sample_weight=w_large)
    assert v_1.preferred == v_s.preferred == v_l.preferred
    assert v_1.statistic == pytest.approx(v_s.statistic, rel=1e-11)
    assert v_1.statistic == pytest.approx(v_l.statistic, rel=1e-11)
    assert np.isfinite(v_s.omega) and v_s.omega > 0.0
    assert np.isfinite(v_l.omega) and v_l.omega > 0.0

    # SuperLSS.actual_expected and Splice.actual_expected stay finite & invariant at 1e-170 and 1e160
    g = GammaLS()
    lss = _quiet(SuperLSS(g, g.mean("x"), g.scale(), weight_semantics="case").fit, X, y, w)
    ae_lss_1 = lss.actual_expected(X, y, "group", sample_weight=w)
    ae_lss_s = lss.actual_expected(X, y, "group", sample_weight=w_small)
    ae_lss_l = lss.actual_expected(X, y, "group", sample_weight=w_large)
    np.testing.assert_allclose(ae_lss_1.ratio_se, ae_lss_s.ratio_se, rtol=1e-11)
    np.testing.assert_allclose(ae_lss_1.ratio_se, ae_lss_l.ratio_se, rtol=1e-11)

    sp = _quiet(Splice(GammaLS(), threshold=u, terms=["x"], weight_semantics="case").fit, X, y, w)
    ae_sp_1 = sp.actual_expected(X, y, "group", sample_weight=w)
    ae_sp_s = sp.actual_expected(X, y, "group", sample_weight=w_small)
    ae_sp_l = sp.actual_expected(X, y, "group", sample_weight=w_large)
    np.testing.assert_allclose(ae_sp_1.ratio_se, ae_sp_s.ratio_se, rtol=1e-11)
    np.testing.assert_allclose(ae_sp_1.ratio_se, ae_sp_l.ratio_se, rtol=1e-11)

    # GLM offset_check stays finite & scale-invariant at 1e-170 and 1e160
    off = X["col_off"].to_numpy()
    m_off = _quiet(
        SuperGLM(family="gamma", terms=["x"], weight_semantics="case").fit, X, y, w, offset=off
    )
    oc_1 = offset_check(m_off, X, y, sample_weight=w, offset=off)
    oc_s = offset_check(m_off, X, y, sample_weight=w_small, offset=off)
    oc_l = offset_check(m_off, X, y, sample_weight=w_large, offset=off)
    assert oc_1.slope_se == pytest.approx(oc_s.slope_se, rel=1e-10)
    assert oc_1.slope_se == pytest.approx(oc_l.slope_se, rel=1e-10)
    np.testing.assert_allclose(oc_1.bands["lower"], oc_s.bands["lower"], rtol=1e-10)
    np.testing.assert_allclose(oc_1.bands["lower"], oc_l.bands["lower"], rtol=1e-10)

    # threshold_stability with tail=None and fractional weights guides to weight_semantics='case'
    with pytest.raises(LikelihoodWeightError, match="weight_semantics='case'"):
        threshold_stability(X.iloc[pos], y[pos], [u], sample_weight=w[pos])
