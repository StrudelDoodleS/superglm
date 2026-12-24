"""Real-data mgcv parity tests on freMTPL2.

Compares SuperGLM against reference values from mgcv::gam() (method="REML")
on prepared subsets of freMTPL2freq and freMTPL2sev.

Tests are organized as:
  - **Parity tests** compare against mgcv reference values with tight
    tolerances (deviance <0.1%, prediction correlation >0.95).
  - **Sanity checks** verify fit() and group-lasso paths converge and
    produce reasonable predictions.  These use wider tolerances because
    they lack REML-estimated smoothing parameters.

Fitting paths tested:
  1. fit_reml(discrete=False) — exact REML       [parity]
  2. fit_reml(discrete=True)  — fREML, 256 bins  [parity vs exact]
  3. fit(selection_penalty=0)           — direct IRLS       [sanity]
  4. fit(lambda1>0)           — group lasso BCD   [sanity]

Data:
  Uses tests/_datasets.py to locate freMTPL2 parquet files (checks
  $SUPERGLM_DATA_DIR, ~/.cache/superglm/, and <project>/data/ in order).
  All tests skip when data is absent, so CI is unaffected.  No derived
  data blobs are committed.

  NB2: deterministic 50k subsample (sorted by IDpol, first 50k)
  Gamma: all claims joined with freq features (~25k rows)

Reference values (hardcoded below):
  MGCV_GAMMA and MGCV_NB2 are printed by tests/oracles/realdata_parity_reference.R
  (R 4.5.0, mgcv 1.9-5). Both fit bs="cr" (cubic regression spline).

Basis alignment:
  mgcv bs="cr" with k=K gives K-1 free basis columns after absorbing the
  identifiability constraint.  SuperGLM Spline(kind="cr", k=K) produces
  K-1 built columns (identifiability direction physically removed).
  The integrated-f'' penalty matches mgcv's default m=2 for cr.
"""

import numpy as np
import pytest

from superglm import SuperGLM
from superglm.distributions import NegativeBinomial
from superglm.features.categorical import Categorical
from superglm.features.spline import Spline

from . import _datasets

# ── mgcv reference values ────────────────────────────────────────────
# bs="cr", method="REML"

# Every value printed by tests/oracles/realdata_parity_reference.R; pred_mean and
# pred_cor_y are evaluated at unit exposure (without the offset), matching predict(df).
MGCV_NB2 = {
    # mgcv nb() with outer theta estimation.  theta=17541 means
    # near-Poisson (V(mu) ≈ mu).  At large theta, NB2 deviance
    # converges to Poisson deviance.
    "theta": 17541.1,
    "deviance": 39679.83,
    "edf_smooth": {"DrivAge": 7.00, "VehAge": 8.89, "BonusMalus": 6.91},
    "edf_total": 28.80,
    "intercept": -0.9837,
    "pred_mean": 0.5341,
    "pred_cor_y": 0.382,
}

# Every value printed by tests/oracles/realdata_parity_reference.R.
MGCV_GAMMA = {
    "deviance": 39083.21,
    # mgcv "scale" is Pearson-based: sum((y-mu)^2/V(mu)) / (n-edf).
    # This differs from deviance-based phi = deviance/(n-edf).
    # For Gamma, deviance phi ≈ 1.57 while Pearson phi ≈ 22.47.
    "pearson_scale": 22.47,
    "edf_smooth": {"DrivAge": 13.63, "VehAge": 8.63, "BonusMalus": 8.62},
    "edf_total": 36.88,
    "intercept": 7.792,
    "pred_mean": 2333.6,
    "pred_cor_y": 0.09024,
}

# NB2 with theta=1000 is near-Poisson on this data, so predictions
# should match mgcv closely.  NB2 deviance uses a theta-dependent
# formula, so we compare predictions and EDF rather than deviance.
NB2_THETA = 1000


_FREQ_SKIP_REASON = _datasets.skip_reason("freMTPL2freq.parquet")
_SEV_SKIP_REASON = _datasets.skip_reason("freMTPL2sev.parquet")


def _freq_available():
    return _FREQ_SKIP_REASON is None


def _sev_available():
    return _SEV_SKIP_REASON is None


def _prep_freq(df):
    """Standard freMTPL2freq preparation (must match R script exactly)."""
    df = df.copy()
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
    df["Exposure"] = df["Exposure"].clip(lower=0.01)
    df["DrivAge"] = df["DrivAge"].clip(18, 90)
    df["VehAge"] = df["VehAge"].clip(0, 20)
    df["BonusMalus"] = df["BonusMalus"].clip(50, 150)
    return df


def _load_nb2_data():
    """Load 50k NB2 subsample: sort by IDpol, take first 50k."""
    df = _datasets.load_freq()
    df = _prep_freq(df)
    df = df.sort_values("IDpol").reset_index(drop=True).iloc[:50000]
    y = df["ClaimNb"].values.astype(float)
    offset = np.log(df["Exposure"].values)
    return df, y, offset


def _load_gamma_data():
    """Load Gamma severity: join freq features with aggregated claims."""
    freq = _datasets.load_freq()
    freq = _prep_freq(freq)
    sev = _datasets.load_sev()
    sev_agg = sev.groupby("IDpol")["ClaimAmount"].sum().reset_index()
    merged = freq.merge(sev_agg, on="IDpol", how="inner")
    y = merged["ClaimAmount"].values.astype(float)
    return merged, y


def _features(discrete=False):
    return {
        "DrivAge": Spline(kind="cr", k=15, discrete=discrete),
        "VehAge": Spline(kind="cr", k=10, discrete=discrete),
        "BonusMalus": Spline(kind="cr", k=10, discrete=discrete),
        "Area": Categorical(),
    }


# ═══════════════════════════════════════════════════════════════════════
# NB2 parity — freMTPL2freq (50k subsample)
#
# mgcv estimates theta=17541 (near-Poisson).  We use NB2 with
# theta=1000 which exercises the full NB2 fit path while producing
# predictions nearly identical to Poisson.  NB2 deviance formula
# differs from Poisson (depends on theta), so parity is measured
# via predictions and EDF, not deviance.
# ═══════════════════════════════════════════════════════════════════════

NB2_SKIP = pytest.mark.skipif(
    _FREQ_SKIP_REASON is not None,
    reason=_FREQ_SKIP_REASON or "",
)


@NB2_SKIP
class TestNB2ExactREML:
    """NB2 fit_reml(discrete=False) — parity vs mgcv."""

    @pytest.fixture(scope="class")
    @classmethod
    def model(cls):
        df, y, offset = _load_nb2_data()
        m = SuperGLM(
            features=_features(),
            family=NegativeBinomial(theta=NB2_THETA),
            selection_penalty=0,
        )
        m.fit_reml(df, y, offset=offset, max_reml_iter=30)
        return m, df, y, offset

    def test_convergence(self, model):
        m, *_ = model
        assert m._reml_result.converged

    def test_edf_total(self, model):
        """Total EDF within ±2 of mgcv."""
        m, *_ = model
        diff = abs(m.result.effective_df - MGCV_NB2["edf_total"])
        assert diff < 2.0, (
            f"EDF {m.result.effective_df:.1f} vs mgcv {MGCV_NB2['edf_total']:.1f} (diff {diff:.1f})"
        )

    def test_prediction_mean(self, model):
        """Mean prediction within 5% of mgcv."""
        m, df, *_ = model
        mu = m.predict(df)
        assert np.all(mu > 0)
        rel = abs(mu.mean() - MGCV_NB2["pred_mean"]) / MGCV_NB2["pred_mean"]
        assert rel < 0.05, (
            f"pred_mean {mu.mean():.4f} vs mgcv {MGCV_NB2['pred_mean']:.4f} (rel diff {rel:.4f})"
        )

    def test_prediction_correlation_with_y(self, model):
        m, df, y, *_ = model
        mu = m.predict(df)
        r = np.corrcoef(y, mu)[0, 1]
        assert r > 0.30, f"pred-response correlation {r:.3f} too low"


@NB2_SKIP
class TestNB2DiscreteREML:
    """NB2 fit_reml(discrete=True) — parity vs exact REML."""

    @pytest.fixture(scope="class")
    @classmethod
    def models(cls):
        df, y, offset = _load_nb2_data()
        m_exact = SuperGLM(
            features=_features(),
            family=NegativeBinomial(theta=NB2_THETA),
            selection_penalty=0,
        )
        m_exact.fit_reml(df, y, offset=offset, max_reml_iter=30)
        m_disc = SuperGLM(
            features=_features(discrete=True),
            family=NegativeBinomial(theta=NB2_THETA),
            selection_penalty=0,
            discrete=True,
            n_bins=256,
        )
        m_disc.fit_reml(df, y, offset=offset, max_reml_iter=30)
        return m_exact, m_disc, df, y

    def test_convergence(self, models):
        _, m_disc, *_ = models
        assert m_disc._reml_result.converged

    def test_edf_vs_exact(self, models):
        """Discrete EDF within ±2 of exact REML."""
        m_exact, m_disc, *_ = models
        diff = abs(m_disc.result.effective_df - m_exact.result.effective_df)
        assert diff < 2.0, (
            f"Discrete EDF {m_disc.result.effective_df:.1f} vs "
            f"exact {m_exact.result.effective_df:.1f} (diff {diff:.1f})"
        )

    def test_prediction_correlation(self, models):
        """Discrete predictions should correlate >0.999 with exact."""
        m_exact, m_disc, df, *_ = models
        mu_exact = m_exact.predict(df)
        mu_disc = m_disc.predict(df)
        r = np.corrcoef(mu_exact, mu_disc)[0, 1]
        assert r > 0.999, f"exact-discrete pred corr {r:.6f}"


@NB2_SKIP
class TestNB2ThetaEstimation:
    """NB2 theta estimation via MASS-style alternating."""

    def test_theta_near_poisson(self):
        """mgcv gets theta=17541.  Our estimator should find theta > 100."""
        df, y, offset = _load_nb2_data()
        m = SuperGLM(
            features=_features(),
            family=NegativeBinomial(theta=1.0),
            selection_penalty=0,
        )
        result = m.estimate_theta(df, y, offset=offset, theta_bounds=(0.1, 100000))
        assert result.theta_hat > 100, f"Theta {result.theta_hat:.1f} should be >100 (near-Poisson)"


# ── NB2 sanity checks (wider tolerances, no REML) ────────────────────


@NB2_SKIP
class TestNB2DirectFitSanity:
    """NB2 fit(selection_penalty=0) — convergence and rough prediction check."""

    @pytest.fixture(scope="class")
    @classmethod
    def model(cls):
        df, y, offset = _load_nb2_data()
        m = SuperGLM(
            features=_features(),
            family=NegativeBinomial(theta=NB2_THETA),
            selection_penalty=0,
            spline_penalty=1.0,
        )
        m.fit(df, y, offset=offset)
        return m, df, y

    def test_convergence(self, model):
        m, *_ = model
        assert m.result.converged

    def test_predictions_positive(self, model):
        m, df, *_ = model
        mu = m.predict(df)
        assert np.all(mu > 0)

    def test_prediction_mean(self, model):
        """Mean prediction within 10% of mgcv."""
        m, df, *_ = model
        mu = m.predict(df)
        rel = abs(mu.mean() - MGCV_NB2["pred_mean"]) / MGCV_NB2["pred_mean"]
        assert rel < 0.10, f"pred_mean {mu.mean():.4f} vs mgcv {MGCV_NB2['pred_mean']:.4f}"


@NB2_SKIP
class TestNB2GroupLassoSanity:
    """NB2 fit(lambda1>0) — convergence and rough prediction check."""

    @pytest.fixture(scope="class")
    @classmethod
    def model(cls):
        df, y, offset = _load_nb2_data()
        m = SuperGLM(
            features=_features(),
            family=NegativeBinomial(theta=NB2_THETA),
            penalty="group_lasso",
            selection_penalty=0.001,
        )
        m.fit(df, y, offset=offset)
        return m, df, y

    def test_convergence(self, model):
        m, *_ = model
        assert m.result.converged

    def test_predictions_positive(self, model):
        m, df, *_ = model
        mu = m.predict(df)
        assert np.all(mu > 0)

    def test_prediction_correlation_with_y(self, model):
        m, df, y, *_ = model
        mu = m.predict(df)
        r = np.corrcoef(y, mu)[0, 1]
        assert r > 0.20, f"pred-response correlation {r:.3f} too low"


# ═══════════════════════════════════════════════════════════════════════
# Gamma parity — freMTPL2sev (~25k policies with claims)
# ═══════════════════════════════════════════════════════════════════════

#: ``_load_gamma_data`` reads BOTH files -- it joins freq's features onto sev's
#: aggregated claims -- but this guard named only sev.  A machine holding sev and
#: not freq therefore ran the Gamma tests and died in ``_prep_freq(None)``:
#: measured, 5 errors on ``TestGammaExactREML`` where a skip was meant, blaming
#: an AttributeError inside a helper rather than the absent file.  Harmless while
#: nothing fetched the two separately; this is the branch that makes the freq/sev
#: pairing a CI property, so the guard has to name the pair.
_GAMMA_SKIP_REASON = _SEV_SKIP_REASON or _FREQ_SKIP_REASON

GAMMA_SKIP = pytest.mark.skipif(
    _GAMMA_SKIP_REASON is not None,
    reason=_GAMMA_SKIP_REASON or "",
)


@GAMMA_SKIP
class TestGammaExactREML:
    """Gamma fit_reml(discrete=False) — parity vs mgcv."""

    @pytest.fixture(scope="class")
    @classmethod
    def model(cls):
        df, y = _load_gamma_data()
        m = SuperGLM(features=_features(), family="gamma", selection_penalty=0)
        m.fit_reml(df, y, max_reml_iter=30)
        return m, df, y

    def test_convergence(self, model):
        m, *_ = model
        assert m._reml_result.converged

    def test_deviance(self, model):
        """Deviance within 0.1% of mgcv."""
        m, *_ = model
        rel = abs(m.result.deviance - MGCV_GAMMA["deviance"]) / MGCV_GAMMA["deviance"]
        assert rel < 0.001, (
            f"Deviance {m.result.deviance:.1f} vs mgcv {MGCV_GAMMA['deviance']:.1f} "
            f"(rel diff {rel:.5f})"
        )

    def test_edf_total(self, model):
        """Total EDF within ±2 of mgcv."""
        m, *_ = model
        diff = abs(m.result.effective_df - MGCV_GAMMA["edf_total"])
        assert diff < 2.0, (
            f"EDF {m.result.effective_df:.1f} vs mgcv {MGCV_GAMMA['edf_total']:.1f} "
            f"(diff {diff:.1f})"
        )

    def test_pearson_scale(self, model):
        """Pearson scale within 10% of mgcv.

        mgcv reports Pearson-based scale: sum((y-mu)^2/V(mu)) / (n-edf).
        SuperGLM's result.phi is deviance-based.  We compute Pearson phi
        manually for comparison.
        """
        m, df, y = model
        mu = m.predict(df)
        pearson_chi2 = float(np.sum((y - mu) ** 2 / mu**2))
        pearson_phi = pearson_chi2 / (len(y) - m.result.effective_df)
        rel = abs(pearson_phi - MGCV_GAMMA["pearson_scale"]) / MGCV_GAMMA["pearson_scale"]
        assert rel < 0.10, (
            f"Pearson phi {pearson_phi:.2f} vs mgcv {MGCV_GAMMA['pearson_scale']:.2f} "
            f"(rel diff {rel:.4f})"
        )

    def test_prediction_mean(self, model):
        """Mean prediction within 5% of mgcv."""
        m, df, *_ = model
        mu = m.predict(df)
        assert np.all(mu > 0)
        rel = abs(mu.mean() - MGCV_GAMMA["pred_mean"]) / MGCV_GAMMA["pred_mean"]
        assert rel < 0.05, (
            f"pred_mean {mu.mean():.1f} vs mgcv {MGCV_GAMMA['pred_mean']:.1f} (rel diff {rel:.4f})"
        )


@GAMMA_SKIP
class TestGammaDiscreteREML:
    """Gamma fit_reml(discrete=True) — parity vs exact REML."""

    @pytest.fixture(scope="class")
    @classmethod
    def models(cls):
        df, y = _load_gamma_data()
        m_exact = SuperGLM(features=_features(), family="gamma", selection_penalty=0)
        m_exact.fit_reml(df, y, max_reml_iter=30)
        m_disc = SuperGLM(
            features=_features(discrete=True),
            family="gamma",
            selection_penalty=0,
            discrete=True,
            n_bins=256,
        )
        m_disc.fit_reml(df, y, max_reml_iter=30)
        return m_exact, m_disc, df, y

    def test_convergence(self, models):
        _, m_disc, *_ = models
        assert m_disc._reml_result.converged

    def test_deviance_vs_exact(self, models):
        """Discrete deviance within 0.5% of exact REML."""
        m_exact, m_disc, *_ = models
        rel = abs(m_disc.result.deviance - m_exact.result.deviance) / m_exact.result.deviance
        assert rel < 0.005, (
            f"Discrete dev {m_disc.result.deviance:.1f} vs "
            f"exact {m_exact.result.deviance:.1f} (rel diff {rel:.5f})"
        )

    def test_edf_vs_exact(self, models):
        """Discrete EDF within ±2 of exact REML."""
        m_exact, m_disc, *_ = models
        diff = abs(m_disc.result.effective_df - m_exact.result.effective_df)
        assert diff < 2.0, (
            f"Discrete EDF {m_disc.result.effective_df:.1f} vs "
            f"exact {m_exact.result.effective_df:.1f} (diff {diff:.1f})"
        )

    def test_prediction_correlation(self, models):
        """Discrete predictions should correlate >0.999 with exact."""
        m_exact, m_disc, df, *_ = models
        mu_exact = m_exact.predict(df)
        mu_disc = m_disc.predict(df)
        r = np.corrcoef(mu_exact, mu_disc)[0, 1]
        assert r > 0.999, f"exact-discrete pred corr {r:.6f}"


# ── Gamma sanity checks (wider tolerances, no REML) ──────────────────


@GAMMA_SKIP
class TestGammaDirectFitSanity:
    """Gamma fit(selection_penalty=0) — convergence and rough prediction check."""

    @pytest.fixture(scope="class")
    @classmethod
    def model(cls):
        df, y = _load_gamma_data()
        m = SuperGLM(features=_features(), family="gamma", selection_penalty=0, spline_penalty=1.0)
        m.fit(df, y)
        return m, df, y

    def test_convergence(self, model):
        m, *_ = model
        assert m.result.converged

    def test_predictions_positive(self, model):
        m, df, *_ = model
        mu = m.predict(df)
        assert np.all(mu > 0)

    def test_prediction_mean(self, model):
        """Mean prediction within 10% of mgcv."""
        m, df, *_ = model
        mu = m.predict(df)
        rel = abs(mu.mean() - MGCV_GAMMA["pred_mean"]) / MGCV_GAMMA["pred_mean"]
        assert rel < 0.10, f"pred_mean {mu.mean():.1f} vs mgcv {MGCV_GAMMA['pred_mean']:.1f}"


@GAMMA_SKIP
class TestGammaGroupLassoSanity:
    """Gamma fit(lambda1>0) — convergence and rough prediction check."""

    @pytest.fixture(scope="class")
    @classmethod
    def model(cls):
        df, y = _load_gamma_data()
        m = SuperGLM(
            features=_features(),
            family="gamma",
            penalty="group_lasso",
            selection_penalty=0.001,
        )
        m.fit(df, y)
        return m, df, y

    def test_convergence(self, model):
        m, *_ = model
        assert m.result.converged

    def test_predictions_positive(self, model):
        m, df, *_ = model
        mu = m.predict(df)
        assert np.all(mu > 0)

    def test_prediction_correlation_with_y(self, model):
        """The selection fit reads as much of the claim amounts as mgcv's REML fit.

        Severity is noisy: mgcv's fit of the same terms correlates 0.0902 with
        the amounts. This fit smooths by a fixed penalty and shrinks by
        ``selection_penalty=0.001`` instead, so it differs from mgcv's by its
        smoothing, not by rounding: measured 0.0912, 0.0010 above, its
        predictions correlating 0.998 with mgcv's. The bar, 0.005, is five times
        the measured gap and a twentieth of the correlation; the 0.01 floor it
        replaces passed any fit with a signal.
        """
        m, df, y, *_ = model
        mu = m.predict(df)
        r = np.corrcoef(y, mu)[0, 1]
        assert abs(r - MGCV_GAMMA["pred_cor_y"]) < 0.005, f"pred-response correlation {r:.4f}"


# ═══════════════════════════════════════════════════════════════════════
# Shrinkage on the book's skewed quantile_rows knots
#
# Li and Cao's general penalty on these knots reaches 1e8 against the
# standard penalty's 16, and select=True found one null eigenvalue where the
# straight line gives two, blaming the P-spline kind. 0.39 fitted all three.
# ═══════════════════════════════════════════════════════════════════════


@NB2_SKIP
@pytest.mark.parametrize(("column", "n_knots"), [("VehAge", 12), ("Density", 10), ("Density", 12)])
def test_select_on_the_books_quantile_rows_knots_fits(column, n_knots):
    df, y, offset = _load_nb2_data()
    spline = Spline(kind="ps", n_knots=n_knots, knot_strategy="quantile_rows", select=True)
    frame = df[[column]].astype(float)
    model = SuperGLM(family="poisson", features={column: spline}).fit_reml(frame, y, offset=offset)
    assert np.all(np.isfinite(model.predict(frame, offset=offset)))


@NB2_SKIP
@pytest.mark.parametrize("kind", [None, "bs"])
def test_discrete_select_reml_on_the_books_density_quantile_rows_knots_fits(kind):
    """kind=None is cr since 0.39 and raised PenaltyNumericalError here, at the
    discrete start (null penalty at its cap beside a small wiggle weight); 0.39's
    kindless P-spline fitted it."""
    df, y, offset = _load_nb2_data()
    kw = {} if kind is None else {"kind": kind}
    spline = Spline(n_knots=10, knot_strategy="quantile_rows", select=True, **kw)
    frame = df[["Density"]].astype(float)
    model = SuperGLM(
        family="poisson", selection_penalty=0, discrete=True, features={"Density": spline}
    ).fit_reml(frame, y, offset=offset)
    assert set(model._reml_lambdas) == {"Density:null", "Density:wiggle"}
    assert np.all(np.isfinite(model.predict(frame, offset=offset)))


@NB2_SKIP
@pytest.mark.slow
@pytest.mark.parametrize(
    ("kind", "n_knots", "penalty"), [(None, 15, {"selection_penalty": 0}), ("ps", 10, {})]
)
def test_discrete_density_by_area_on_the_whole_book_fits(kind, n_knots, penalty, monkeypatch):
    """The Density x Area spline-by-factor fit on the whole frequency book.

    Area A and B each fall in one Density bin, so each level's constant is
    aliased with its dummy and the cached REML trial Hessian is singular in
    exact arithmetic.  The Categorical x spline-by-categorical cross summed
    each row's product while the level's other blocks scaled its summed
    weight; over 678,013 rows the alias came out at ``-1.8e-12`` (kindless,
    now cr) and ``-1.1e-12`` (ps, 10 knots, default selection penalty)
    against an eigensolver bar of ``2.4e-13`` and ``3.5e-13``, refused at
    6eb42f3f (the second on 0.39 as well) and solved under the formation
    bound at 94879f33.  Formed from the one weight sum, no trial's Hessian
    falls past the bar, so none needs the bound.
    """
    import superglm.reml.discrete as discrete_module

    from .test_discrete_reml_profiled_cache import _spy_old_refusals

    refused = _spy_old_refusals(monkeypatch, discrete_module)
    df = _datasets.load_freq()
    frame = df[["Density", "Area"]].reset_index(drop=True)
    frame["Density"] = frame["Density"].astype(float)
    frame["Area"] = frame["Area"].astype(str)
    exposure = df["Exposure"].to_numpy(float)
    y = df["ClaimNb"].clip(upper=4).to_numpy(float) / exposure
    kw = {} if kind is None else {"kind": kind}
    model = SuperGLM(
        family="poisson",
        discrete=True,
        features={"Density": Spline(n_knots=n_knots, **kw), "Area": Categorical()},
        interactions=[("Density", "Area")],
        **penalty,
    ).fit_reml(frame, y, sample_weight=exposure)
    diagnostics = model.reml_diagnostics()
    assert diagnostics["converged"]
    assert not any(refused)
    assert diagnostics["profile"]["reml_n_formation_limited_trials"] == 0
    assert np.all(np.isfinite(model.predict(frame)))


@NB2_SKIP
@pytest.mark.slow
def test_brand_b12_past_vehicle_age_22_is_held_not_priced_at_the_floor():
    """The screening guide's VehAge x VehBrand curve for B12 on its 80% training split.

    A regression anchor on the book's uncorrected claim counts (a fixed input,
    deliberately not the corrected book of ``examples/fremtpl2_data.py``).
    B12 has no claims past VehAge 22 (21 training rows, 23 to 48).  On these
    counts its curve took a smoothing parameter near 1e-3 from a jump at
    VehAge 0 that is an artefact of the corrupted block (``IDpol <= 24500``),
    and past 22 it fell to the log link's floor: those rows were priced at
    ``exp(-80)``, and the runtime warning named ``VehAge:BonusMalus``.  The
    curve is now held at its value at 22, so each such row prices as the same
    policy at 22.  On the corrected counts the jump is gone (B12's smoothing
    parameter is near 7), and the tail is still held: VehAge 23 to 49, 24
    training rows.
    """
    import warnings

    import pandas as pd

    from superglm import Numeric, SeparationWarning

    df = _datasets.load_freq()
    df["Exposure"] = df["Exposure"].clip(lower=0.01)
    df["LogDensity"] = np.log1p(df["Density"].to_numpy(dtype=np.float64))
    perm = np.random.default_rng(20261012).permutation(len(df))
    train = df.iloc[np.sort(perm[: int(round(0.8 * len(df)))])].reset_index(drop=True)
    exposure = train["Exposure"].to_numpy(dtype=np.float64)
    y = train["ClaimNb"].to_numpy(dtype=np.float64) / exposure
    model = SuperGLM(
        family="poisson",
        features={
            "DrivAge": Spline(n_knots=8),
            "VehAge": Spline(n_knots=12),
            "BonusMalus": Spline(n_knots=12, knot_strategy="quantile_tempered", knot_alpha=0.2),
            "LogDensity": Numeric(),
            "VehBrand": Categorical(),
            "Region": Categorical(),
        },
        interactions=[("VehAge", "VehBrand")],
        weight_semantics="frequency",
        discrete=True,
        n_bins=256,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(train, y, sample_weight=exposure)
    lines = [
        line
        for c in caught
        if issubclass(c.category, SeparationWarning)
        for line in str(c.message).splitlines()
        if "'VehAge:VehBrand', level 'B12'" in line
    ]
    assert len(lines) == 1
    assert "VehAge 23 to 48 (21 rows" in lines[0]
    assert "held at its value at VehAge 22" in lines[0]

    def b12_relativity(rows):
        """B12's log relativity to the base brand B1 for the same policies."""
        base = rows.assign(VehBrand=pd.Categorical(["B1"] * len(rows), categories=brands))
        return np.log(model.predict(rows)) - np.log(model.predict(base))

    brands = train["VehBrand"].cat.categories
    tail = train[(train["VehBrand"] == "B12").to_numpy() & (train["VehAge"] >= 23).to_numpy()]
    # B12's curve on each such policy is its value at 22: one basis row on
    # both sides, so the relativities agree to the roundings of sums of a few
    # terms of size below 16.
    unit = np.finfo(np.float64).eps / 2
    np.testing.assert_allclose(
        b12_relativity(tail),
        b12_relativity(tail.assign(VehAge=22)),
        rtol=0,
        atol=64 * unit * 16,
    )


@GAMMA_SKIP
@pytest.mark.slow
def test_sz_regions_whose_lines_separate_are_not_priced_along_their_walk():
    """The 0.41 compile census's trigger: an ``sz`` term on 3,000 rows of the corrected book.

    The first 3,000 rows of ``benchmarks/books.py``'s 80% training split, a
    Poisson frequency fit with a VehAge by Region ``sz`` term, binned.  Twelve
    of its 22 regions separate: eight have no claim, and four hold their claims
    at one VehAge with their other rows to one side.  On master (3681b0c1) the
    fit walked each one's line to the log link's guard and ``predict`` priced
    the walk: R43, 13 policies without a claim at VehAge 0, 4 and 5, at
    ``eta = +80`` from VehAge 8 up, and the test book's mean predicted rate was
    2.8e31.  A region whose every row separates now predicts the population
    curve exactly, and moving any separated region's line along its span of
    directions of recession, the walk itself, moves no prediction
    (``_assert_rule_follows``).
    """
    import warnings

    from superglm import FactorSmooth

    from .test_factor_smooth_sz_thin_and_influence import (
        _assert_rule_follows,
        _recession_oracle,
        _walk,
    )

    df = _datasets.load_freq_corrected()
    for column in ("DrivAge", "VehAge", "BonusMalus"):
        df[column] = df[column].astype(np.float64)
    df["Region"] = df["Region"].astype(str)
    perm = np.random.default_rng(20261012).permutation(len(df))
    is_train = np.zeros(len(df), dtype=bool)
    is_train[perm[: int(round(0.8 * len(df)))]] = True
    train = df[is_train].reset_index(drop=True).iloc[:3000]
    test = df[~is_train].reset_index(drop=True)
    exposure = train["Exposure"].to_numpy(dtype=np.float64)
    model = SuperGLM(
        family="poisson",
        features={
            "DrivAge": Spline(n_knots=8),
            "BonusMalus": Spline(n_knots=10),
            "VehAge": Spline(n_knots=8),
        },
        interactions=[FactorSmooth("VehAge", group="Region", basis="sz", k=5)],
        weight_semantics="frequency",
        discrete=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(
            train, train["ClaimNb"].to_numpy(dtype=np.float64) / exposure, sample_weight=exposure
        )
        eta = np.log(model.predict(test))
        population = np.log(model.predict(test, random_effects="population"))
    spec = model._interaction_specs["VehAge:Region:sz"]
    separated = [spec._levels[code] for code in spec._separated_levels]
    assert "R43" in separated
    # Read from the data, not the scan: a region without a claim has every
    # row on the boundary, along the constant; one whose claims sit at one
    # VehAge leaves the line through zero there.
    claims = train.loc[train["ClaimNb"] > 0, ["Region", "VehAge"]]
    no_claim = sorted(set(train["Region"]) - set(claims["Region"]))
    assert set(no_claim) <= set(separated)
    rows = test["Region"].isin(no_claim).to_numpy()
    assert np.array_equal(eta[rows], population[rows])
    assert np.all(np.isfinite(eta))

    group = next(g for g in model._groups if g.name == "VehAge:Region:sz")
    blocks = spec._level_blocks(np.asarray(model.result.beta[group.sl]))
    scale = float(np.max(np.abs(blocks)))
    wiggle = np.diag(dict(spec._base_penalty_components)["wiggle"])
    null_space = np.eye(len(wiggle))[:, wiggle == 0.0]
    rng = np.random.default_rng(0)
    moves = {}
    for code in spec._separated_levels:
        region = spec._levels[code]
        at = claims.loc[claims["Region"] == region, "VehAge"].unique()
        if len(at) == 0:
            move = null_space @ rng.normal(size=null_space.shape[1])
            moves[code] = scale * move / np.linalg.norm(move)
        elif len(at) == 1:
            moves[code] = scale * _recession_oracle(spec, float(at[0]))
    assert len(moves) == len(separated)
    shifted, step = _walk(spec, blocks, moves)
    _assert_rule_follows(spec, blocks, shifted, step)
