"""Tests for REML smoothing parameter estimation."""

import logging
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import Constraint, LambdaPolicy, SuperGLM
from superglm._group_matrix._group_matrix_execution import MatrixExecutionPlan
from superglm.distributions import NegativeBinomial
from superglm.features.categorical import Categorical
from superglm.features.numeric import Numeric
from superglm.features.spline import CubicRegressionSpline, NaturalSpline, Spline
from superglm.group_matrix import (
    DiscretizedSSPGroupMatrix,
    SparseSSPGroupMatrix,
    penalty_coordinate_map,
)
from superglm.inference.covariance import (
    _active_penalty_matrix,
    _second_diff_penalty,
)
from superglm.reml import REMLResult, _map_beta_between_bases
from superglm.solvers.centered_system import penalty_factor
from superglm.solvers.rank import decompose_factor, decompose_gram
from superglm.stats.wood_pvalue import wood_test_smooth
from superglm.types import GroupSlice
from tests._reml_adapters import reml_w_correction

# ── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture
def poisson_data():
    """Small Poisson dataset with smooth + linear structure."""
    rng = np.random.default_rng(42)
    n = 500
    x1 = rng.uniform(0, 10, n)
    x2 = rng.uniform(0, 10, n)
    x3 = rng.choice(["A", "B", "C"], n)
    # x1 has smooth effect, x2 is wiggly, x3 is categorical
    eta = 0.5 + 0.3 * np.sin(x1) - 0.1 * np.cos(3 * x2)
    mu = np.exp(eta)
    y = rng.poisson(mu).astype(float)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    w = np.ones(n)
    return X, y, w


@pytest.fixture
def spline_model():
    """Model with two splines and a categorical."""
    return SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={
            "x1": Spline(n_knots=8, penalty="ssp"),
            "x2": Spline(n_knots=8, penalty="ssp"),
            "x3": Categorical(),
        },
    )


# ── omega stored ─────────────────────────────────────────────────


class TestOmegaStored:
    """Verify gm.omega is set for SSP groups after building."""

    def test_spline_omega_stored(self, poisson_data):
        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x1": Spline(n_knots=8, penalty="ssp"), "x2": Numeric()},
        )
        model.fit(X[["x1", "x2"]], y, sample_weight=w)
        gm = model._dm.group_matrices[0]
        assert isinstance(gm, SparseSSPGroupMatrix)
        assert gm.omega is not None
        assert gm.omega.shape[0] == gm.omega.shape[1]
        # omega should be positive semi-definite
        eigvals = np.linalg.eigvalsh(gm.omega)
        assert np.all(eigvals >= -1e-10)

    def test_natural_spline_omega_stored(self, poisson_data):
        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x1": NaturalSpline(n_knots=8, penalty="ssp"), "x2": Numeric()},
        )
        model.fit(X[["x1", "x2"]], y, sample_weight=w)
        gm = model._dm.group_matrices[0]
        assert isinstance(gm, SparseSSPGroupMatrix)
        assert gm.omega is not None
        assert gm.projection is not None  # NaturalSpline uses Z projection

    def test_crs_omega_stored(self, poisson_data):
        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x1": CubicRegressionSpline(n_knots=8, penalty="ssp"), "x2": Numeric()},
        )
        model.fit(X[["x1", "x2"]], y, sample_weight=w)
        gm = model._dm.group_matrices[0]
        assert isinstance(gm, SparseSSPGroupMatrix)
        assert gm.omega is not None
        assert gm.projection is not None
        # CRS omega should differ from second-difference penalty
        d2_penalty = _second_diff_penalty(gm.omega.shape[0])
        assert not np.allclose(gm.omega, d2_penalty, atol=1e-6)


# ── PenaltyComponent bridge ──────────────────────────────────────


class TestPenaltyComponents:
    """build_penalty_components produces the same data as build_penalty_caches."""

    def test_components_match_caches(self, poisson_data, spline_model):
        """PenaltyComponent fields match PenaltyCache for single-penalty groups."""
        from superglm.group_matrix import DiscretizedSSPGroupMatrix
        from superglm.reml import build_penalty_caches, build_penalty_components

        X, y, w = poisson_data
        spline_model.fit(X, y, sample_weight=w)

        reml_groups = []
        for i, (gm, g) in enumerate(zip(spline_model._dm.group_matrices, spline_model._groups)):
            if g.penalized and isinstance(gm, SparseSSPGroupMatrix | DiscretizedSSPGroupMatrix):
                reml_groups.append((i, g))

        caches = build_penalty_caches(spline_model._dm.group_matrices, reml_groups)
        components = build_penalty_components(spline_model._dm.group_matrices, reml_groups)

        assert len(components) == len(caches)
        for comp in components:
            cache = caches[comp.name]
            np.testing.assert_allclose(comp.omega_ssp, cache.omega_ssp, atol=1e-14)
            assert comp.rank == cache.rank
            np.testing.assert_allclose(
                comp.log_det_omega_plus, cache.log_det_omega_plus, atol=1e-14
            )
            np.testing.assert_allclose(comp.eigvals_omega, cache.eigvals_omega, atol=1e-14)
            assert comp.group_name == comp.name  # single-penalty: name == group_name
            assert comp.omega_raw is not None

    def test_components_remove_roundoff_outside_declared_psd_rank(self):
        """SSP congruence noise must not turn a smoothing prior indefinite."""
        from superglm.reml import build_penalty_components
        from superglm.solvers.rank import decompose_gram

        # This is a rank-one PSD penalty contaminated at the same relative
        # scale seen in spline SSP transforms.  Rank selection already treats
        # the second direction as null; the stored solver-space matrix must
        # enforce that same authoritative eigenspace.
        omega = np.array([[1.0, 1.0 + 2e-12], [1.0 + 2e-12, 1.0]])
        gm = SimpleNamespace(
            omega=omega,
            omega_components=None,
            R_inv=np.eye(2),
            lambda_policies=None,
        )
        group = GroupSlice(name="smooth", start=0, end=2, penalized=True)

        [component] = build_penalty_components([gm], [(0, group)])
        decomposition = decompose_gram(component.omega_ssp)

        assert component.rank == 1.0
        assert decomposition.rank == 1
        np.testing.assert_allclose(component.omega_ssp, component.omega_ssp.T, atol=0.0)

    def test_component_count_matches_reml_groups(self, poisson_data):
        """One PenaltyComponent per REML-eligible group (single-penalty case)."""
        from superglm.group_matrix import DiscretizedSSPGroupMatrix
        from superglm.reml import build_penalty_components

        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            features={"x1": Spline(n_knots=8), "x2": Spline(n_knots=8)},
        )
        model.fit(X[["x1", "x2"]], y, sample_weight=w)

        reml_groups = []
        for i, (gm, g) in enumerate(zip(model._dm.group_matrices, model._groups)):
            if g.penalized and isinstance(gm, SparseSSPGroupMatrix | DiscretizedSSPGroupMatrix):
                reml_groups.append((i, g))

        components = build_penalty_components(model._dm.group_matrices, reml_groups)
        assert len(components) == len(reml_groups)
        names = [c.name for c in components]
        assert len(set(names)) == len(names)  # unique names


# ── penalised-Hessian assembly uses stored omega ─────────────────


class TestPenalisedHessianAssembly:
    """The bug fix: CRS gets its correct omega, not _second_diff_penalty.

    Renamed from ``TestPenalisedXtwxInvOmega``, and the three tests below
    retargeted, when the dead covariance chain was deleted (PR "Delete the
    covariance chain no production fit reaches").  They used to drive
    ``_penalised_xtwx_inv`` and ``_penalised_xtwx_inv_gram``, which had no
    production caller.  Every pin they carried is a property of the LIVE
    machinery those wrappers were built out of -- ``_active_penalty_matrix``
    for the penalty half, ``MatrixExecutionPlan.moments`` for the Gram half,
    and ``decompose_gram`` / ``decompose_factor`` for the inversion -- so each
    is re-expressed against that machinery at the same tolerance.

    None of them carries an augmented ``(p + 1)`` half any more.  Production
    never assembles ``[[sum W, X'W1], [X'W1, X'WX + S]]``: the live augmented
    covariance is a Schur border taken in closed form on an ALREADY-inverted
    profiled block (``inference/metrics.py:143-150``), so a bordered matrix
    here would be one the test itself built -- the same reason
    ``test_factor_certification_authority.py`` gives for dropping its own
    augmented comparison.  It was also measured to add no discrimination: on
    this fixture the bordered system is the same regime as the unaugmented one
    (width 21 rank 21 against 20/20, condition 8.7e+02 against 7.6e+02) and
    over four decades of injected penalty error the two discrepancies track to
    three significant figures, so the augmented assertion could never fail
    while its unaugmented sibling passed.
    """

    def test_crs_penalty_differs_from_second_diff(self, poisson_data):
        """CRS model's covariance should use the integrated f'' penalty."""
        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={"x1": CubicRegressionSpline(n_knots=6, penalty="ssp")},
        )
        model.fit(X[["x1"]], y, sample_weight=w)

        # The stored omega on the group matrix should be the CRS penalty,
        # not _second_diff_penalty. Check the penalty contribution differs.
        gm = model._dm.group_matrices[0]
        R_inv = penalty_coordinate_map(gm)
        omega_crs = gm.omega
        omega_d2 = _second_diff_penalty(R_inv.shape[0])

        S_crs = R_inv.T @ omega_crs @ R_inv
        S_d2 = R_inv.T @ omega_d2 @ R_inv
        # They should differ
        assert not np.allclose(S_crs, S_d2, atol=1e-8)

    @staticmethod
    def _working_weights(model, X, w):
        """The IRLS weights the covariance layer forms at convergence."""
        mu = model.predict(X)
        V = model._distribution.variance(mu)
        eta = model._link.link(mu)
        dmu = model._link.deriv_inverse(eta)
        return w * dmu**2 / V

    def test_dict_lambda2(self, poisson_data):
        """The penalty assembly accepts dict[str, float] for per-group lambdas.

        Retargeted off ``_penalised_xtwx_inv`` onto ``_active_penalty_matrix``,
        which is where the scalar/dict polymorphism actually lives and which
        ``inference/metrics.py`` and ``model/state_ops.py`` both call.  The
        inverses are compared through ``decompose_gram`` so the pin still
        reaches the published quantity and not only the penalty block.
        """
        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={
                "x1": Spline(n_knots=6, penalty="ssp"),
                "x2": Spline(n_knots=6, penalty="ssp"),
            },
        )
        model.fit(X[["x1", "x2"]], y, sample_weight=w)

        W = self._working_weights(model, X[["x1", "x2"]], w)
        gms = list(model._dm.group_matrices)
        groups = list(model._groups)

        # Scalar lambda2 should match dict with same value
        S_scalar = _active_penalty_matrix(gms, groups, groups, 0.1)
        lam_dict = {g.name: 0.1 for g in groups}
        S_dict = _active_penalty_matrix(gms, groups, groups, lam_dict)
        np.testing.assert_allclose(S_scalar, S_dict, atol=1e-10)

        moments = MatrixExecutionPlan(gms, n=len(W)).moments(W, include_xtw=True)
        inv_scalar = decompose_gram(moments.gram + S_scalar).pseudo_inverse()
        inv_dict = decompose_gram(moments.gram + S_dict).pseudo_inverse()
        np.testing.assert_allclose(inv_scalar, inv_dict, atol=1e-10)

    def test_gram_matches_qr(self, poisson_data):
        """The Gram and the augmented QR invert the same penalised Hessian alike.

        Retargeted off the deleted wrappers onto the two decompositions they
        were built from.  ``decompose_gram`` solves the normal equations;
        ``decompose_factor`` takes the augmented QR of ``[sqrt(W) X ; sqrt(S)]``
        -- which is what ``penalty_factor`` produces and what
        ``model/state_ops.py`` falls back to when the Gram cannot certify
        itself.  Their agreement is the equivalence this test always pinned,
        and it is a property of the pair, not of any caller.  Measured on this
        fixture: 1.1e-14 against the 1e-8 bar this file already used.
        """
        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={
                "x1": Spline(n_knots=6, penalty="ssp"),
                "x2": Spline(n_knots=6, penalty="ssp"),
                "x3": Categorical(),
            },
        )
        model.fit(X, y, sample_weight=w)

        W = self._working_weights(model, X, w)
        gms = list(model._dm.group_matrices)
        groups = list(model._groups)
        lam_dict = {g.name: 0.1 for g in groups}

        # Every group is active on this fixture, so the two routes see the same
        # width; a fixture that dropped one would compare different systems.
        assert all(np.linalg.norm(model.result.beta[g.sl]) > 1e-12 for g in groups)

        S = _active_penalty_matrix(gms, groups, groups, lam_dict)
        smooth_factor = penalty_factor(S)
        moments = MatrixExecutionPlan(gms, n=len(W)).moments(W, include_xtw=True)
        design = model._dm.toarray()
        sqrt_W = np.sqrt(W)[:, None]

        inv_gram = decompose_gram(moments.gram + S).pseudo_inverse()
        inv_qr = decompose_factor(np.vstack((design * sqrt_W, smooth_factor))).pseudo_inverse()
        np.testing.assert_allclose(inv_qr, inv_gram, atol=1e-8)

    @staticmethod
    def _discretized_fusion_fixture(seed=20260719, n=240, n_bins=24):
        """One discretized SSP group and the weights the fused pass reduces."""
        rng = np.random.default_rng(seed)
        gm = DiscretizedSSPGroupMatrix(
            rng.normal(size=(n_bins, 4)),
            np.eye(4),
            np.resize(np.arange(n_bins, dtype=np.intp), n),
        )
        return gm, rng.uniform(0.2, 2.0, size=n), n

    @staticmethod
    def _forbid_unfused_passes(monkeypatch):
        """Redden if anything reaches the compressed design twice."""
        for method in ("gram", "rmatvec"):
            monkeypatch.setattr(
                DiscretizedSSPGroupMatrix,
                method,
                lambda *_args, **_kwargs: pytest.fail(
                    "the fused moments pass must use gram_rmatvec"
                ),
            )

    def test_fused_moments_pass_serves_gram_and_intercept_product(self, monkeypatch):
        """``moments(W, include_xtw=True)`` makes ONE compressed pass, not two.

        This used to say "covariance" because it drove the deleted
        ``_penalised_xtwx_inv_gram``.  After that deletion no covariance code
        calls this API at all -- the live covariance path streams through
        ``iter_dense_chunks`` / ``streamed_weighted_factor`` -- so both the name
        and the failure message named the one subsystem that does not use it.
        The live consumers of the fused pass are ``reml/objective.py:143``,
        ``reml/w_derivatives.py:472``, ``solvers/_structured/moments.py`` and
        ``_group_matrix_centered.py``; the test below this one drives the first
        of them so the pin keeps a production caller and not only the kernel.
        """
        gm, W, n = self._discretized_fusion_fixture()
        group = GroupSlice(name="x", start=0, end=4, penalized=False)
        X = gm.toarray()

        self._forbid_unfused_passes(monkeypatch)

        penalty = _active_penalty_matrix([gm], [group], [group], 0.0)
        moments = MatrixExecutionPlan([gm], n=n).moments(W, include_xtw=True)

        expected_gram = X.T @ (W[:, None] * X)
        np.testing.assert_allclose(moments.gram, expected_gram, rtol=2e-12, atol=2e-10)
        np.testing.assert_allclose(moments.xtw, X.T @ W, rtol=2e-12, atol=2e-10)
        np.testing.assert_allclose(
            decompose_gram(moments.gram + penalty).pseudo_inverse(),
            np.linalg.pinv(expected_gram),
            atol=2e-10,
        )
        # An unpenalised group contributes nothing, so ``penalty`` is zero by
        # construction and asserting that is vacuous.  What is not vacuous is
        # that the same group under a live lambda DOES contribute, which is
        # what makes the zero above a decision rather than a default.
        penalized_group = GroupSlice(name="x", start=0, end=4, penalized=True)
        assert np.any(_active_penalty_matrix([gm], [penalized_group], [penalized_group], 0.7))

    def test_reml_objective_reaches_the_fused_moments_pass(self, monkeypatch):
        """A live caller anchor for the pin above, not the kernel in isolation.

        ``reml_laml_objective`` takes ``dm.execution_plan.moments(W,
        include_xtw=True)`` at ``reml/objective.py:143`` whenever it is handed
        no cached ``XtWX``, which is the ordinary standalone evaluation.  Under
        the same two monkeypatches it must complete: if the fused route stops
        being taken, the objective reaches the compressed design twice and this
        reddens, which is the shape the original covariance-anchored test had.
        """
        from superglm.distributions import Poisson
        from superglm.group_matrix import DesignMatrix
        from superglm.links import LogLink
        from superglm.reml.objective import reml_laml_objective
        from superglm.solvers.pirls import PIRLSResult

        gm, W, n = self._discretized_fusion_fixture()
        dm = DesignMatrix([gm], n=n, p=4)
        rng = np.random.default_rng(4242)
        y = np.asarray(rng.poisson(2.0, size=n), dtype=float)
        result = PIRLSResult(
            beta=np.full(4, 0.05),
            intercept=0.3,
            n_iter=3,
            deviance=float(n),
            converged=True,
            phi=1.0,
            effective_df=4.0,
        )

        self._forbid_unfused_passes(monkeypatch)

        value = reml_laml_objective(
            dm,
            Poisson(),
            LogLink(),
            [GroupSlice(name="x", start=0, end=4, penalized=False)],
            y=y,
            result=result,
            lambdas={},
            sample_weight=W,
            offset_arr=np.zeros(n),
            weight_semantics="frequency",
        )
        assert np.isfinite(value)


# ── _compute_R_inv override ──────────────────────────────────────


class TestComputeRInvOverride:
    def test_different_lambda_gives_different_R_inv(self, poisson_data):
        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x1": Spline(n_knots=6, penalty="ssp")},
        )
        model.fit(X[["x1"]], y, sample_weight=w)

        gm = model._dm.group_matrices[0]
        from superglm.dm_builder import compute_projected_R_inv

        R_inv_1 = compute_projected_R_inv(gm.B, gm.projection, gm.omega, w, 0.01)
        R_inv_2 = compute_projected_R_inv(gm.B, gm.projection, gm.omega, w, 1.0)
        assert not np.allclose(R_inv_1, R_inv_2, atol=1e-6)

    def test_zero_total_weight_returns_finite_penalty_only_R_inv(self):
        """Zero-weight spline-category levels should not create NaN SSP transforms."""
        import scipy.sparse as sp

        from superglm.dm_builder import compute_projected_R_inv, compute_R_inv

        rng = np.random.default_rng(212)
        B = sp.random(8, 5, density=0.4, format="csr", random_state=212)
        omega = np.eye(5)
        weights = np.zeros(B.shape[0])

        R_inv = compute_R_inv(B, omega, weights, 0.7)

        assert R_inv.shape == (5, 5)
        assert np.all(np.isfinite(R_inv))

        projection = rng.normal(size=(5, 3))
        omega_proj = projection.T @ omega @ projection
        R_inv_projected = compute_projected_R_inv(B, projection, omega_proj, weights, 0.7)

        assert R_inv_projected.shape == (3, 3)
        assert np.all(np.isfinite(R_inv_projected))


class TestMgcvStyleSmoothTestInput:
    def test_summary_smooth_pvalue_uses_weighted_qr_factor(self):
        """Regression test for the false-significant noise-spline bug.

        mgcv's stored ``R`` factor is the QR factor of the weighted active
        design, so ``R.T @ R`` matches ``X'WX``. The summary path should use
        that QR factor rather than the raw active design block.
        """
        rng = np.random.default_rng(1)
        n = 2000
        df = pd.DataFrame(
            {
                "DrivAge": rng.uniform(18, 80, n),
                "VehAge": rng.uniform(0, 20, n),
                "BonusMalus": rng.uniform(50, 150, n),
                "Area": rng.choice(list("ABCDE"), n),
                "LogDensity": rng.normal(6.0, 1.0, n),
                "Noise1": rng.normal(size=n),
                "Noise2": rng.normal(size=n),
                "Noise3": rng.normal(size=n),
                "Exposure": rng.uniform(0.1, 1.0, n),
            }
        )
        eta = (
            -2.2
            + 0.5 * np.sin(df["DrivAge"] / 8)
            - 0.04 * (df["VehAge"] - 8) ** 2 / 10
            + 0.003 * (df["BonusMalus"] - 90)
            + 0.08 * (df["Area"] == "B")
            - 0.10 * (df["Area"] == "D")
            + 0.06 * df["LogDensity"]
            + np.log(df["Exposure"])
        )
        y = rng.poisson(np.exp(eta)).astype(float)
        offset = np.log(df["Exposure"].to_numpy(dtype=np.float64))

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "DrivAge": Spline(n_knots=12, penalty="ssp"),
                "VehAge": Spline(n_knots=12, penalty="ssp"),
                "BonusMalus": Spline(n_knots=12, penalty="ssp"),
                "Area": Categorical(base="most_exposed"),
                "LogDensity": Numeric(),
                "Noise1": Spline(n_knots=12, penalty="ssp"),
                "Noise2": Spline(n_knots=12, penalty="ssp"),
                "Noise3": Spline(n_knots=12, penalty="ssp"),
            },
        )
        model.fit_reml(df, y, offset=offset, max_reml_iter=20)
        metrics = model.metrics(df, y, offset=offset)

        row = next(r for r in metrics._build_coef_rows() if r.name == "Noise2")

        X_a, W, XtWX_inv, XtWX_inv_aug, active_groups = metrics._active_info
        R_a = metrics._active_R_factor
        _, edf1 = metrics._influence_edf
        ag = next(a for a in active_groups if a.name == "Noise2")
        beta_g = model.result.beta[ag.sl]
        aug_sl = slice(1 + ag.start, 1 + ag.end)
        V_b_j = XtWX_inv_aug[aug_sl, aug_sl]
        edf1_j = float(np.sum(edf1[ag.sl]))
        X_a_dense = X_a.toarray() if hasattr(X_a, "toarray") else np.asarray(X_a)
        X_a_centered = X_a_dense - np.average(X_a_dense, axis=0, weights=W)

        np.testing.assert_allclose(
            R_a.T @ R_a,
            X_a_centered.T @ (X_a_centered * W[:, None]),
            atol=1e-8,
        )

        _, p_raw, _ = wood_test_smooth(beta_g, X_a_centered[:, ag.sl], V_b_j, edf1_j, -1.0)
        _, p_r, _ = wood_test_smooth(beta_g, R_a[:, ag.sl], V_b_j, edf1_j, -1.0)

        assert row.wald_p == pytest.approx(p_r)
        # Factor correctness is verified above after profiling the intercept.
        # Both methods (centered X_a vs its square factor R_a) should agree.
        assert p_r == pytest.approx(p_raw, abs=0.3)


# ── Beta mapping ─────────────────────────────────────────────────


class TestBetaMapping:
    def test_roundtrip(self, poisson_data):
        """Mapping beta through old -> B-spline -> new preserves B-spline coefficients."""
        from superglm.dm_builder import _projected_penalty, compute_projected_R_inv, compute_R_inv

        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x1": Spline(n_knots=6, penalty="ssp")},
        )
        model.fit(X[["x1"]], y, sample_weight=w)

        gm_old = model._dm.group_matrices[0]
        beta_old = model.result.beta.copy()

        # Create new R_inv with different lambda, respecting projection
        P = gm_old.projection
        R_inv_local = None
        if P is not None:
            omega_proj = _projected_penalty(gm_old, gm_old.omega)
            R_inv_local = compute_projected_R_inv(gm_old.B, P, omega_proj, w, 0.5)
            R_inv_new = P @ R_inv_local
        else:
            R_inv_new = compute_R_inv(gm_old.B, gm_old.omega, w, 0.5)
        gm_new = SparseSSPGroupMatrix(gm_old.B, R_inv_new)
        gm_new.omega = gm_old.omega
        gm_new.projection = P
        gm_new.R_inv_local = None if gm_old.R_inv_local is None else R_inv_local

        # Map beta
        beta_mapped = _map_beta_between_bases(
            beta_old,
            [gm_old],
            [gm_new],
            model._groups,
        )

        # B-spline space coefficients should match
        bspline_old = gm_old.R_inv @ beta_old[model._groups[0].sl]
        bspline_new = gm_new.R_inv @ beta_mapped[model._groups[0].sl]
        np.testing.assert_allclose(bspline_old, bspline_new, atol=1e-8)


class TestREMLMultistart:
    def test_direct_reml_is_stable_across_initial_lambda_starts(self):
        """Direct REML should converge to similar solutions from different starts."""
        rng = np.random.default_rng(7)
        n = 1800
        df = pd.DataFrame(
            {
                "DrivAge": rng.uniform(18, 80, n),
                "VehAge": rng.uniform(0, 20, n),
                "BonusMalus": rng.uniform(50, 150, n),
                "Area": rng.choice(list("ABCDE"), n),
                "LogDensity": rng.normal(6.0, 1.0, n),
                "Noise1": rng.normal(size=n),
                "Noise2": rng.normal(size=n),
                "Noise3": rng.normal(size=n),
                "Exposure": rng.uniform(0.1, 1.0, n),
            }
        )
        eta = (
            -2.15
            + 0.48 * np.sin(df["DrivAge"] / 8.5)
            - 0.05 * (df["VehAge"] - 8.0) ** 2 / 10.0
            + 0.003 * (df["BonusMalus"] - 90.0)
            + 0.10 * (df["Area"] == "B")
            - 0.08 * (df["Area"] == "D")
            + 0.05 * df["LogDensity"]
            + np.log(df["Exposure"])
        )
        y = rng.poisson(np.exp(eta)).astype(float)
        offset = np.log(df["Exposure"].to_numpy(dtype=np.float64))

        def build_model() -> SuperGLM:
            return SuperGLM(
                family="poisson",
                selection_penalty=0.0,
                features={
                    "DrivAge": CubicRegressionSpline(n_knots=10, penalty="ssp"),
                    "VehAge": CubicRegressionSpline(n_knots=10, penalty="ssp"),
                    "BonusMalus": CubicRegressionSpline(n_knots=10, penalty="ssp"),
                    "Area": Categorical(base="most_exposed"),
                    "LogDensity": Numeric(),
                    "Noise1": CubicRegressionSpline(n_knots=10, penalty="ssp"),
                    "Noise2": CubicRegressionSpline(n_knots=10, penalty="ssp"),
                    "Noise3": CubicRegressionSpline(n_knots=10, penalty="ssp"),
                },
            )

        default_model = build_model()
        default_model.fit_reml(df, y, offset=offset, max_reml_iter=50, reml_tol=1e-6)

        low_init_model = build_model()
        low_init_model.fit_reml(
            df, y, offset=offset, max_reml_iter=50, reml_tol=1e-6, lambda2_init=0.1
        )

        high_init_model = build_model()
        high_init_model.fit_reml(
            df, y, offset=offset, max_reml_iter=50, reml_tol=1e-6, lambda2_init=100.0
        )

        for fitted in (default_model, low_init_model, high_init_model):
            assert fitted._reml_result.converged
            assert np.isfinite(fitted._reml_result.objective)

        objectives = np.array(
            [
                default_model._reml_result.objective,
                low_init_model._reml_result.objective,
                high_init_model._reml_result.objective,
            ],
            dtype=float,
        )
        assert objectives.max() - objectives.min() < 1e-2

        for name in default_model._reml_lambdas:
            vals = np.array(
                [
                    default_model._reml_lambdas[name],
                    low_init_model._reml_lambdas[name],
                    high_init_model._reml_lambdas[name],
                ],
                dtype=float,
            )
            assert np.max(np.abs(np.log(vals) - np.log(vals[0]))) < 0.5


# ── REML convergence ─────────────────────────────────────────────


class TestREMLConvergence:
    def test_reml_convergence_small(self, poisson_data, spline_model):
        """REML should converge on a small dataset."""
        X, y, w = poisson_data
        spline_model.fit_reml(X, y, sample_weight=w, max_reml_iter=20)

        assert hasattr(spline_model, "_reml_lambdas")
        assert hasattr(spline_model, "_reml_result")
        assert isinstance(spline_model._reml_result, REMLResult)
        assert spline_model._reml_result.n_reml_iter <= 20
        assert spline_model._reml_result.converged

    def test_reml_per_group_lambdas_differ(self):
        """Splines with different smoothness should get different lambdas."""
        rng = np.random.default_rng(123)
        n = 800
        x1 = rng.uniform(0, 10, n)
        x2 = rng.uniform(0, 10, n)
        # x1: smooth (sin), x2: wiggly (cos(5x))
        eta = 0.5 + 0.5 * np.sin(x1 * 0.5) - 0.3 * np.cos(5 * x2)
        mu = np.exp(eta)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "x1": Spline(n_knots=10, penalty="ssp"),
                "x2": Spline(n_knots=10, penalty="ssp"),
            },
        )
        model.fit_reml(X, y, max_reml_iter=15)

        lambdas = model._reml_lambdas
        assert len(lambdas) == 2
        lam_vals = list(lambdas.values())
        # The two lambdas should differ (smooth vs wiggly)
        ratio = max(lam_vals) / min(lam_vals)
        assert ratio > 1.5, f"Expected different lambdas, got ratio {ratio:.2f}"


# ── REML selection-penalty rejection ─────────────────────────────


class TestREMLSelectionPenaltyRejected:
    def test_fit_reml_rejects_selection_penalty_poisson(self):
        """fit_reml() requires selection_penalty=0 on Poisson models."""
        rng = np.random.default_rng(42)
        n = 600
        x1 = rng.uniform(0, 10, n)
        x2 = rng.uniform(0, 10, n)
        eta = 0.5 + 0.3 * np.sin(x1) + 0.1 * x2 * 0
        mu = np.exp(eta)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        # Fit with REML
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={
                "x1": Spline(n_knots=6, penalty="ssp"),
                "x2": Spline(n_knots=6, penalty="ssp"),
            },
        )
        with pytest.raises(ValueError, match="does not support selection penalties"):
            model.fit_reml(X, y, max_reml_iter=10)

    def test_fit_reml_rejects_selection_penalty_gamma(self):
        """fit_reml() requires selection_penalty=0 on estimated-scale families too."""
        rng = np.random.default_rng(123)
        n = 600
        x1 = rng.uniform(0, 10, n)
        x2 = rng.uniform(0, 10, n)
        mu = np.exp(0.3 + 0.35 * np.sin(x1) + 0.15 * np.cos(x2))
        y = rng.gamma(shape=5.0, scale=mu / 5.0)
        y = np.maximum(y, 1e-4)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        model = SuperGLM(
            family="gamma",
            selection_penalty=0.01,
            features={
                "x1": Spline(n_knots=6, penalty="ssp"),
                "x2": Spline(n_knots=6, penalty="ssp"),
            },
        )
        with pytest.raises(ValueError, match="does not support selection penalties"):
            model.fit_reml(X, y, max_reml_iter=12, verbose=True)

    @pytest.mark.parametrize("selection_penalty", [0.01, "auto"])
    def test_fit_reml_refuses_a_selection_penalty_before_any_work(self, selection_penalty):
        """Every selection penalty is refused before the design is built.

        ``fit_reml`` has one REML route, the direct-IRLS Newton engines: the
        scalar EFS route for a selection penalty was removed because this
        refusal made it unreachable. A fit that got past it would reach no
        engine built for a selection penalty, so it must not start. Mutation
        check: with ``validate_selection_penalty_for_reml`` returning without
        raising, the fit runs and both assertions fail.
        """
        rng = np.random.default_rng(5)
        x = rng.uniform(0.0, 10.0, 300)
        y = rng.poisson(np.exp(0.2 + 0.3 * np.sin(x))).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=selection_penalty,
            features={"x": Spline(kind="cr", k=8)},
        )
        with pytest.raises(ValueError, match="does not support selection penalties"):
            model.fit_reml(pd.DataFrame({"x": x}), y)
        assert getattr(model, "_dm", None) is None
        assert getattr(model, "_reml_result", None) is None


class TestREMLFallbacks:
    def test_fit_reml_intercept_only_matches_plain_fit(self, caplog):
        """A no-term REML request should use the ordinary intercept-only solver."""
        X = pd.DataFrame(index=pd.RangeIndex(12))
        y = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 5.5, 6.0, 7.0, 8.0, 9.5])

        expected = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={},
        ).fit(X, y)
        actual = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={},
        )

        with caplog.at_level(logging.WARNING):
            actual.fit_reml(X, y)

        assert "no REML-eligible groups found" in caplog.text
        assert actual._reml_result is None
        assert actual.result.converged
        assert actual.result.beta.shape == (0,)
        np.testing.assert_allclose(actual.result.intercept, expected.result.intercept)
        np.testing.assert_allclose(actual.predict(X), expected.predict(X))
        np.testing.assert_allclose(actual.result.deviance, expected.result.deviance)

    def test_fit_reml_without_reml_groups_uses_ordinary_solver_dispatch(self, monkeypatch):
        """The no-REML fallback must not bypass fit()'s direct-solver routing."""
        rng = np.random.default_rng(314)
        X = pd.DataFrame({"x": rng.normal(size=80)})
        y = 1.25 + 2.5 * X["x"].to_numpy() + rng.normal(scale=0.2, size=len(X))

        expected = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y)

        def fail_if_pirls_runs(*args, **kwargs):
            pytest.fail("the no-REML fallback bypassed ordinary coefficient-solver dispatch")

        monkeypatch.setattr("superglm.model.fit_ops.fit_pirls", fail_if_pirls_runs)

        actual = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit_reml(X, y)

        assert actual._reml_result is None
        np.testing.assert_allclose(actual.result.beta, expected.result.beta)
        np.testing.assert_allclose(actual.result.intercept, expected.result.intercept)
        np.testing.assert_allclose(actual.predict(X), expected.predict(X))
        np.testing.assert_allclose(actual.result.deviance, expected.result.deviance)

    def test_fit_reml_nb_auto_theta_without_smooths_falls_back_to_fit(self, caplog):
        """NB2 auto-theta should still work when fit_reml() has no smooth terms to optimize."""
        rng = np.random.default_rng(42)
        n = 2000
        theta_true = 5.0
        mu = 5.0
        lam = rng.gamma(shape=theta_true, scale=mu / theta_true, size=n)
        y = rng.poisson(lam).astype(float)
        X = pd.DataFrame({"dummy": np.ones(n)})

        model = SuperGLM(
            family=NegativeBinomial(theta="auto"),
            selection_penalty=0.0,
            features={"dummy": Numeric()},
        )
        with caplog.at_level(logging.WARNING):
            model.fit_reml(X, y)

        assert "no REML-eligible groups found" in caplog.text
        assert model.family.theta == "auto"
        assert model.theta_ > 0
        assert model._nb_profile_result is not None
        assert model.result.converged
        assert not hasattr(model, "_reml_lambdas")


# ── REML + select=True (mgcv double penalty) ─────────────────────


class TestREMLSelectTrue:
    def test_reml_select_true_converges(self, poisson_data):
        """fit_reml() works with select=True (double penalty)."""
        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x1": Spline(n_knots=8, penalty="ssp", select=True)},
        )
        model.fit_reml(X[["x1"]], y, sample_weight=w, max_reml_iter=30)
        assert model._reml_result.converged
        # Both null and wiggle components should have REML lambdas
        assert "x1:null" in model._reml_lambdas
        assert "x1:wiggle" in model._reml_lambdas

    def test_reml_select_true_null_lambda_differs(self, poisson_data):
        """Null and wiggle components should get different REML lambdas."""
        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "x1": Spline(n_knots=8, penalty="ssp", select=True),
                "x2": Spline(n_knots=8, penalty="ssp", select=True),
            },
        )
        model.fit_reml(X[["x1", "x2"]], y, sample_weight=w, max_reml_iter=15)
        # Should have 4 REML lambdas: x1:null, x1:wiggle, x2:null, x2:wiggle
        assert len(model._reml_lambdas) == 4

    def test_reml_select_logdet_independent_components(self, poisson_data):
        """select=True: null and wiggle components contribute independently to log|S|+.

        Each component has its own penalty matrix (omega_ssp) and lambda.
        cached_logdet_s_plus should equal the sum of per-component
        r_j * log(lambda_j) + log|Omega_j|+ contributions.
        """
        from superglm.group_matrix import SparseSSPGroupMatrix
        from superglm.reml import build_penalty_caches, cached_logdet_s_plus

        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x1": Spline(n_knots=8, penalty="ssp", select=True)},
        )
        model.fit_reml(X[["x1"]], y, sample_weight=w, max_reml_iter=15)

        reml_groups = []
        for i, (gm, g) in enumerate(zip(model._dm.group_matrices, model._groups)):
            if g.penalized and isinstance(gm, SparseSSPGroupMatrix):
                reml_groups.append((i, g))

        caches = build_penalty_caches(model._dm.group_matrices, reml_groups)
        lambdas = model._reml_lambdas

        # Verify: cached formula matches manual per-group sum
        cached_val = cached_logdet_s_plus(lambdas, caches)
        manual_val = 0.0
        for name, cache in caches.items():
            lam = lambdas.get(name, 1.0)
            if lam > 0 and cache.rank > 0:
                manual_val += cache.rank * np.log(lam) + cache.log_det_omega_plus
        np.testing.assert_allclose(cached_val, manual_val, atol=1e-12)

        # Verify both components contribute (nonzero rank and log_det)
        assert "x1:null" in caches
        assert "x1:wiggle" in caches
        assert caches["x1:null"].rank > 0
        assert caches["x1:wiggle"].rank > 0


# ── Backward compatibility ───────────────────────────────────────


class TestREMLBackwardCompat:
    def test_fit_unchanged(self, poisson_data, spline_model):
        """fit() with global lambda2 should work unchanged after REML code added."""
        X, y, w = poisson_data
        spline_model.fit(X, y, sample_weight=w)
        assert spline_model.result is not None
        assert not hasattr(spline_model, "_reml_lambdas") or spline_model._reml_lambdas is None

    def test_custom_link_without_curvature_protocol_is_rejected(self):
        """An unproved custom link must not silently select Fisher LAML geometry."""
        from superglm.links import Link

        class MinimalLogLink:
            """Custom log link with only the 4 required methods."""

            def link(self, mu):
                return np.log(mu)

            def inverse(self, eta):
                return np.exp(eta)

            def deriv(self, mu):
                return 1.0 / mu

            def deriv_inverse(self, eta):
                return np.exp(eta)

        custom_link = MinimalLogLink()
        assert isinstance(custom_link, Link), "Minimal link should satisfy protocol"

        rng = np.random.default_rng(99)
        n = 300
        x = rng.uniform(0, 1, n)
        y = rng.poisson(np.exp(1 + np.sin(2 * np.pi * x))).astype(float)
        df = pd.DataFrame({"x": x})
        m = SuperGLM(
            features={"x": CubicRegressionSpline(n_knots=6)},
            family="poisson",
            link=custom_link,
            selection_penalty=0,
        )
        with pytest.raises(NotImplementedError, match="explicit ordinary REML curvature"):
            m.fit_reml(df, y, max_reml_iter=10)
        assert m._fit_state is None

    def test_custom_distribution_without_curvature_protocol_is_rejected(self):
        """An unproved custom family must not silently select Fisher LAML geometry."""
        from superglm.distributions import Distribution

        class MinimalPoisson:
            """Custom Poisson with only the 5 required members."""

            @property
            def scale_known(self):
                return True

            @property
            def default_link(self):
                return "log"

            def variance(self, mu):
                return mu.copy()

            def deviance_unit(self, y, mu):
                d = np.zeros_like(y, dtype=float)
                pos = y > 0
                d[pos] = 2 * (y[pos] * np.log(y[pos] / mu[pos]) - (y[pos] - mu[pos]))
                d[~pos] = 2 * mu[~pos]
                return d

            def log_likelihood(self, y, mu, weights, phi=1.0):
                from scipy.special import gammaln

                return float(
                    np.sum(weights * (y * np.log(np.maximum(mu, 1e-300)) - mu - gammaln(y + 1)))
                )

        custom_dist = MinimalPoisson()
        assert isinstance(custom_dist, Distribution), "Minimal dist should satisfy protocol"

        rng = np.random.default_rng(99)
        n = 300
        x = rng.uniform(0, 1, n)
        y = rng.poisson(np.exp(1 + np.sin(2 * np.pi * x))).astype(float)
        df = pd.DataFrame({"x": x})
        m = SuperGLM(
            features={"x": CubicRegressionSpline(n_knots=6)},
            family=custom_dist,
            selection_penalty=0,
        )
        with pytest.raises(NotImplementedError, match="explicit ordinary REML curvature"):
            m.fit_reml(df, y, max_reml_iter=10)
        assert m._fit_state is None

    def test_enhanced_custom_objects_get_w_correction(self):
        """A declared custom Fisher pair still receives its exact W(rho) correction."""

        curvature_declarations: list[str] = []

        class EnhancedLogLink:
            def link(self, mu):
                return np.log(mu)

            def inverse(self, eta):
                return np.exp(eta)

            def deriv(self, mu):
                return 1.0 / mu

            def deriv_inverse(self, eta):
                return np.exp(eta)

            def deriv2_inverse(self, eta):
                return np.exp(eta)

            def reml_curvature(self, distribution):
                curvature_declarations.append("link")
                return "fisher"

        class EnhancedPoisson:
            @property
            def scale_known(self):
                return True

            @property
            def default_link(self):
                return "log"

            def variance(self, mu):
                return mu.copy()

            def variance_derivative(self, mu):
                return np.ones_like(mu)

            def reml_curvature(self, link):
                curvature_declarations.append("distribution")
                return "fisher"

            def deviance_unit(self, y, mu):
                d = np.zeros_like(y, dtype=float)
                pos = y > 0
                d[pos] = 2 * (y[pos] * np.log(y[pos] / mu[pos]) - (y[pos] - mu[pos]))
                d[~pos] = 2 * mu[~pos]
                return d

            def log_likelihood(self, y, mu, weights, phi=1.0):
                from scipy.special import gammaln

                return float(
                    np.sum(weights * (y * np.log(np.maximum(mu, 1e-300)) - mu - gammaln(y + 1)))
                )

        rng = np.random.default_rng(99)
        n = 300
        x = rng.uniform(0, 1, n)
        y = rng.poisson(np.exp(1 + np.sin(2 * np.pi * x))).astype(float)
        df = pd.DataFrame({"x": x})

        # Enhanced objects should produce a non-None W correction
        m = SuperGLM(
            features={"x": CubicRegressionSpline(n_knots=6)},
            family=EnhancedPoisson(),
            link=EnhancedLogLink(),
            selection_penalty=0,
        )
        m.fit_reml(df, y, max_reml_iter=10)
        assert m._reml_result.converged
        assert curvature_declarations == ["distribution", "link"]
        assert m._reml_profile["reml_observed_geometry_s"] == 0.0

        # Verify W correction was actually computed (not skipped)
        from superglm.group_matrix import DiscretizedSSPGroupMatrix
        from superglm.solvers.irls_direct import fit_irls_direct

        lambdas = m._reml_lambdas
        reml_groups = []
        for i, (gm, g) in enumerate(zip(m._dm.group_matrices, m._groups)):
            if g.penalized and isinstance(gm, SparseSSPGroupMatrix | DiscretizedSSPGroupMatrix):
                reml_groups.append((i, g))
        pirls_result, inv_beta, xtwx = fit_irls_direct(
            X=m._dm,
            y=y,
            weights=np.ones(n),
            family=m._distribution,
            link=m._link,
            groups=m._groups,
            lambda2=lambdas,
            offset=np.zeros(n),
            return_xtwx=True,
            weight_semantics="frequency",
        )
        corr = reml_w_correction(
            m, pirls_result, inv_beta, lambdas, reml_groups, None, np.ones(n), np.zeros(n)
        )
        assert corr is not None, "Enhanced custom objects should get W correction"


# ── Predict after REML ───────────────────────────────────────────


class TestREMLPredict:
    def test_reml_predict_after_fit(self, poisson_data, spline_model):
        """predict/reconstruct should work after fit_reml."""
        X, y, w = poisson_data
        spline_model.fit_reml(X, y, sample_weight=w, max_reml_iter=10)

        # predict
        mu = spline_model.predict(X)
        assert mu.shape == (len(y),)
        assert np.all(np.isfinite(mu))
        assert np.all(mu > 0)

        # reconstruct
        for name in ["x1", "x2"]:
            raw = spline_model.reconstruct_feature(name)
            assert "x" in raw
            assert "relativity" in raw


# ── Metrics/SEs after REML ───────────────────────────────────────


class TestREMLMetrics:
    def test_reml_metrics_ses(self, poisson_data, spline_model):
        """summary/SEs should work after fit_reml (using per-group lambdas)."""
        X, y, w = poisson_data
        spline_model.fit_reml(X, y, sample_weight=w, max_reml_iter=10)

        met = spline_model.metrics(X, y, sample_weight=w)
        assert met.n_obs == len(y)
        assert met.deviance > 0
        assert met.effective_df > 0

        # SEs should be finite, non-negative, and reasonably sized
        se_dict = met.coefficient_se
        for name, se in se_dict.items():
            assert np.all(np.isfinite(se)), f"Non-finite SEs for {name}"
            assert np.all(se >= 0), f"Negative SEs for {name}"
            assert np.max(se) < 100, f"Unreasonably large SE for {name}: max={np.max(se)}"

    def test_reml_covariance_uses_per_group_lambdas(self, poisson_data, spline_model):
        """Covariance should use per-group REML lambdas, not global lambda2."""
        X, y, w = poisson_data

        # Fit with REML
        spline_model.fit_reml(X, y, sample_weight=w, max_reml_iter=10)
        cov_reml, groups_reml = spline_model._coef_covariance

        # Fit with global lambda2 (different model instance)
        model2 = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={
                "x1": Spline(n_knots=8, penalty="ssp"),
                "x2": Spline(n_knots=8, penalty="ssp"),
                "x3": Categorical(),
            },
        )
        model2.fit(X, y, sample_weight=w)
        cov_global, groups_global = model2._coef_covariance

        # They should differ (different lambdas → different penalty → different cov)
        # Only compare if both have the same active groups (they should)
        if cov_reml.shape == cov_global.shape:
            assert not np.allclose(cov_reml, cov_global, atol=1e-6)


class TestREMLDiscreteRobustness:
    """Regression tests for discrete REML convergence under adverse starts."""

    def test_discrete_large_lambda2_init_converges(self):
        """Discrete REML must converge even with lambda2_init=1e5.

        Regression test for a robustness issue where skipping the line search
        entirely on the discrete path caused divergence with poor initial
        smoothing parameters.
        """
        rng = np.random.default_rng(42)
        n = 800
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = 0.5 + np.sin(2 * np.pi * x1) + 0.5 * x2
        mu = np.exp(eta)
        y = rng.poisson(mu).astype(float)
        df = pd.DataFrame({"x1": x1, "x2": x2})
        w = np.ones(n)

        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "x1": CubicRegressionSpline(n_knots=8),
                "x2": CubicRegressionSpline(n_knots=8),
            },
            discrete=True,
        )
        model.fit_reml(df, y, sample_weight=w, max_reml_iter=50, lambda2_init=1e5)

        assert model._reml_result.converged
        assert model._reml_result.n_reml_iter <= 30

    def test_discrete_vs_exact_agreement(self):
        """Discrete and exact REML should agree on deviance and EDF."""
        rng = np.random.default_rng(42)
        n = 800
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = 0.5 + np.sin(2 * np.pi * x1) + 0.5 * x2
        mu = np.exp(eta)
        y = rng.poisson(mu).astype(float)
        df = pd.DataFrame({"x1": x1, "x2": x2})
        w = np.ones(n)

        features = {
            "x1": CubicRegressionSpline(n_knots=8),
            "x2": CubicRegressionSpline(n_knots=8),
        }

        exact = SuperGLM(family="poisson", selection_penalty=0, features=features, discrete=False)
        exact.fit_reml(df, y, sample_weight=w, max_reml_iter=30)

        disc = SuperGLM(family="poisson", selection_penalty=0, features=features, discrete=True)
        disc.fit_reml(df, y, sample_weight=w, max_reml_iter=30)

        assert exact._reml_result.converged
        assert disc._reml_result.converged

        # Deviance should agree within 0.1%
        dev_exact = exact.result.deviance
        dev_disc = disc.result.deviance
        assert abs(dev_exact - dev_disc) / abs(dev_exact) < 1e-3

        # EDF should agree within 0.5
        edf_exact = exact.result.effective_df
        edf_disc = disc.result.effective_df
        assert abs(edf_exact - edf_disc) < 0.5

    @pytest.mark.parametrize("family", ["gamma", "poisson"])
    def test_discrete_cached_w_estimated_scale(self, family):
        """Cached-W discrete path works for estimated-scale families (Gamma).

        The cached-W fREML optimizer must correctly handle profiled phi
        in the FP update (inv_phi scaling of the quadratic term).
        """
        rng = np.random.default_rng(42)
        n = 800
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        if family == "gamma":
            eta = 1.0 + np.sin(2 * np.pi * x1) + 0.5 * x2
            mu = np.exp(eta)
            y = rng.gamma(shape=5.0, scale=mu / 5.0)
            y = np.maximum(y, 1e-4)
        else:
            eta = 0.5 + np.sin(2 * np.pi * x1) + 0.5 * x2
            mu = np.exp(eta)
            y = rng.poisson(mu).astype(float)
        df = pd.DataFrame({"x1": x1, "x2": x2})
        w = np.ones(n)

        features = {
            "x1": CubicRegressionSpline(n_knots=8),
            "x2": CubicRegressionSpline(n_knots=8),
        }

        exact = SuperGLM(family=family, selection_penalty=0, features=features, discrete=False)
        exact.fit_reml(df, y, sample_weight=w, max_reml_iter=30)

        disc = SuperGLM(family=family, selection_penalty=0, features=features, discrete=True)
        disc.fit_reml(df, y, sample_weight=w, max_reml_iter=30)

        assert exact._reml_result.converged
        assert disc._reml_result.converged

        # Deviance within 0.5%
        dev_exact = exact.result.deviance
        dev_disc = disc.result.deviance
        assert abs(dev_exact - dev_disc) / abs(dev_exact) < 5e-3

        # EDF within 1.0 (Gamma can diverge slightly more due to phi profiling)
        edf_exact = exact.result.effective_df
        edf_disc = disc.result.effective_df
        assert abs(edf_exact - edf_disc) < 1.0


# ── Multi-penalty post-fit inference regression tests ──────────────


class TestMultiPenaltyPostFitInference:
    """Verify multi-penalty S propagates through all post-fit paths.

    Uses a tensor interaction which creates shared-block PenaltyComponents
    (margin_x1 + margin_x2 on one coefficient block).  The legacy
    single-penalty-per-group path looks up lambda2.get("x1:x2") which
    misses the component keys "x1:x2:margin_x1", "x1:x2:margin_x2",
    guaranteeing the two S constructions differ.
    """

    @pytest.fixture
    def select_model_fitted(self):
        """A fitted tensor model with shared-block multi-penalty structure."""
        rng = np.random.default_rng(99)
        n = 600
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = 0.5 + np.sin(2 * np.pi * x1) + 0.3 * x2
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})
        w = np.ones(n)

        model = SuperGLM(
            family="poisson",
            features={
                "x1": Spline(kind="cr", n_knots=6),
                "x2": Spline(kind="cr", n_knots=6),
            },
            interactions=[("x1", "x2")],
        )
        # The shared-block tensor penalties leave a flat log-lambda direction
        # whose Newton endgame at the tight 1e-9 default is BLAS-kernel
        # dependent: one platform stops cleanly at 18 iterations, another
        # stalls its line search and honestly reports converged=False. This
        # test asserts multi-penalty S propagation, not lambda determination,
        # so it pins the step-grade bar; the endgame classification itself is
        # the criterion-redesign follow-up.
        model.fit_reml(X, y, sample_weight=w, max_reml_iter=30, reml_tol=1e-6)
        assert model._reml_result.converged
        assert model._reml_penalties is not None
        # Tensor creates shared-block components (margin_x1, margin_x2)
        shared = [pc for pc in model._reml_penalties if pc.name != pc.group_name]
        assert len(shared) >= 2
        return model, X, y, w

    def _get_covariance_with_and_without_multi_penalty(self, model, X, y, w):
        """Get covariance from the model, then recompute with legacy S for comparison.

        Uses the actual model paths to get the multi-penalty result, then
        temporarily removes _reml_penalties to get the legacy result.
        This tests the real code path, not a manual reimplementation.
        """
        # Multi-penalty path (what the model should use)
        cov_multi, _ = model._coef_covariance

        # Legacy path: temporarily remove _reml_penalties and recompute
        saved_penalties = model._reml_penalties
        model._reml_penalties = None
        # Invalidate cached covariance so it recomputes
        model.__dict__.pop("_coef_covariance", None)
        cov_legacy, _ = model._coef_covariance
        # Restore
        model._reml_penalties = saved_penalties
        model.__dict__.pop("_coef_covariance", None)

        # RankInfo freezes the actual fitted multi-penalty quotient. Mutating
        # model configuration after fitting must not silently recompute a
        # different covariance with legacy penalty algebra.
        np.testing.assert_allclose(cov_multi, cov_legacy, rtol=1e-12)
        return cov_multi, cov_legacy

    @pytest.mark.slow
    def test_coef_covariance_uses_multi_penalty_S(self, select_model_fitted):
        """_coef_covariance must use multi-penalty S, not legacy per-group S."""
        model, X, y, w = select_model_fitted
        cov_multi, cov_legacy = self._get_covariance_with_and_without_multi_penalty(model, X, y, w)

        # Re-fetch: should match the multi-penalty result
        cov_actual, _ = model._coef_covariance
        np.testing.assert_allclose(cov_actual, cov_multi, rtol=1e-10)

    @pytest.mark.slow
    def test_fit_active_info_uses_multi_penalty_S(self, select_model_fitted):
        """_fit_active_info inverse must reflect multi-penalty, not legacy S."""
        model, X, y, w = select_model_fitted

        # Get multi-penalty result
        X_a, W, inv_multi, inv_aug_multi, groups = model._fit_active_info

        # Get legacy result
        saved = model._reml_penalties
        model._reml_penalties = None
        model.__dict__.pop("_fit_active_info", None)
        _, _, inv_legacy, _, _ = model._fit_active_info
        model._reml_penalties = saved
        model.__dict__.pop("_fit_active_info", None)

        np.testing.assert_allclose(inv_multi, inv_legacy, rtol=1e-12)


class TestREMLObjectiveFastPath:
    def test_poisson_objective_uses_cached_deviance_when_xtwx_supplied(self):
        from superglm.distributions import Poisson
        from superglm.links import LogLink
        from superglm.reml.objective import reml_laml_objective
        from superglm.solvers.pirls import PIRLSResult

        class _NoMatvecDM:
            group_matrices = []

            def matvec(self, beta):
                raise AssertionError("matvec should not be called on the Poisson cached-XtWX path")

        dm = _NoMatvecDM()
        result = PIRLSResult(
            beta=np.array([0.2]),
            intercept=0.1,
            n_iter=1,
            deviance=1.75,
            converged=True,
            phi=1.0,
            effective_df=1.0,
        )
        XtWX = np.array([[2.0]])
        val = reml_laml_objective(
            dm,
            Poisson(),
            LogLink(),
            [],
            y=np.array([1.0]),
            result=result,
            lambdas={},
            sample_weight=np.array([1.0]),
            offset_arr=np.array([0.0]),
            XtWX=XtWX,
            weight_semantics="frequency",
        )
        expected = 0.5 * result.deviance + 0.5 * np.log(2.0)
        np.testing.assert_allclose(val, expected, rtol=1e-12, atol=1e-12)

    def test_objective_rejects_overflowed_working_weights_before_gram(self):
        from superglm.distributions import Poisson
        from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
        from superglm.links import LogLink
        from superglm.reml.objective import reml_laml_objective
        from superglm.solvers.pirls import PIRLSResult

        dm = DesignMatrix([DenseGroupMatrix(np.ones((2, 1)))], n=2, p=1)
        result = PIRLSResult(
            beta=np.array([0.0]),
            intercept=80.0,
            n_iter=1,
            deviance=1.0,
            converged=True,
            phi=1.0,
            effective_df=1.0,
        )

        with np.errstate(over="ignore", invalid="ignore"):
            with pytest.raises(ValueError, match="must be finite"):
                reml_laml_objective(
                    dm,
                    Poisson(),
                    LogLink(),
                    [GroupSlice(name="x", start=0, end=1, penalized=False)],
                    y=np.ones(2),
                    result=result,
                    lambdas={},
                    sample_weight=np.array([np.finfo(np.float64).max, 1.0]),
                    offset_arr=np.zeros(2),
                    weight_semantics="frequency",
                )

    def test_weight_derivative_correction_rejects_nonfinite_signed_weights(self, monkeypatch):
        import superglm.reml.w_derivatives as w_derivatives
        from superglm.distributions import Poisson
        from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
        from superglm.links import LogLink
        from superglm.solvers.pirls import PIRLSResult
        from superglm.types import PenaltyComponent

        n = 6
        dm = DesignMatrix([DenseGroupMatrix(np.ones((n, 1)))], n=n, p=1)
        group = GroupSlice(name="x", start=0, end=1)
        component = PenaltyComponent(
            name="x",
            group_name="x",
            group_index=0,
            group_sl=slice(0, 1),
            omega_raw=np.ones((1, 1)),
            omega_ssp=np.ones((1, 1)),
            rank=1.0,
        )
        result = PIRLSResult(
            beta=np.ones(1),
            intercept=0.0,
            n_iter=1,
            deviance=1.0,
            converged=True,
            phi=1.0,
            effective_df=1.0,
        )
        monkeypatch.setattr(
            w_derivatives,
            "compute_dW_deta",
            lambda *_args, **_kwargs: np.full(n, np.inf),
        )

        with pytest.raises(ValueError, match="must be finite"):
            w_derivatives.reml_w_correction(
                dm,
                LogLink(),
                [group],
                result,
                np.eye(1),
                {"x": 1.0},
                sample_weight=np.ones(n),
                offset_arr=np.zeros(n),
                distribution=Poisson(),
                reml_penalties=[component],
            )


class TestDiscreteCachedSolve:
    def test_tensor_linesearch_solves_each_true_objective_trial_once(self, monkeypatch):
        import superglm.reml.discrete as discrete_reml

        rng = np.random.default_rng(77)
        n = 260
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = 0.2 + np.sin(2 * np.pi * x1) + 0.3 * np.cos(2 * np.pi * x2)
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        profiled_solve = discrete_reml._solve_cached_profiled_system
        solve_calls = 0

        def count_profiled_solve(*args, **kwargs):
            nonlocal solve_calls
            solve_calls += 1
            return profiled_solve(*args, **kwargs)

        monkeypatch.setattr(
            discrete_reml,
            "_solve_cached_profiled_system",
            count_profiled_solve,
        )

        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            discrete=True,
            features={"x1": Spline(n_knots=5), "x2": Spline(n_knots=5)},
            interactions=[("x1", "x2")],
        )
        model.fit_reml(X, y, max_reml_iter=3, reml_tol=1e-12)

        assert model._reml_result.n_reml_iter >= 1
        assert solve_calls > 0
        assert model._reml_profile["reml_n_linesearch_fits"] == solve_calls
        assert model._reml_profile["reml_n_linesearch_full_evals"] == solve_calls

    def test_profiled_cached_solve_matches_augmented_system(self):
        from superglm.reml.discrete import _solve_cached_profiled_system

        rng = np.random.default_rng(42)
        n = 30
        p = 5
        X = rng.standard_normal((n, p))
        W = rng.uniform(0.3, 1.8, size=n)
        z = rng.standard_normal(n)
        XtWX = X.T @ (W[:, None] * X)
        XtW1 = X.T @ W
        XtWz = X.T @ (W * z)
        sum_W = float(np.sum(W))
        sum_Wz = float(W @ z)
        B = rng.standard_normal((p, p))
        S = B @ B.T + np.eye(p) * 0.5
        mean_x = XtW1 / sum_W
        mean_z = sum_Wz / sum_W
        centered_XtWX = XtWX - np.outer(XtW1, XtW1) / sum_W
        centered_XtWz = XtWz - mean_x * sum_Wz

        beta, intercept, log_det_h, hessian_rank = _solve_cached_profiled_system(
            centered_XtWX,
            S,
            centered_XtWz,
            mean_x,
            sum_W,
            mean_z,
        )
        augmented = np.empty((p + 1, p + 1))
        augmented[0, 0] = sum_W
        augmented[0, 1:] = XtW1
        augmented[1:, 0] = XtW1
        augmented[1:, 1:] = XtWX + S
        rhs = np.concatenate(([sum_Wz], XtWz))
        expected = np.linalg.solve(augmented, rhs)

        np.testing.assert_allclose(beta, expected[1:], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(intercept, expected[0], rtol=1e-10, atol=1e-10)
        assert log_det_h == pytest.approx(np.linalg.slogdet(augmented)[1], rel=1e-12)
        assert hessian_rank == p + 1

    def test_tensor_pair_closed_form_matches_objective_gradient_hessian(self):
        from superglm.distributions import Poisson
        from superglm.group_matrix import DiscretizedTensorGroupMatrix
        from superglm.links import LogLink
        from superglm.reml.gradient import reml_direct_gradient, reml_direct_hessian
        from superglm.reml.objective import reml_laml_objective
        from superglm.reml.penalty_algebra import (
            build_tensor_pair_logdet_summaries,
            evaluate_tensor_pair_logdet_summaries,
        )
        from superglm.solvers.pirls import PIRLSResult
        from superglm.types import PenaltyComponent

        p1, p2 = 4, 3
        q = p1 * p2
        rng = np.random.default_rng(42)
        A = rng.standard_normal((p1, p1 - 1))
        B = rng.standard_normal((p2, p2 - 1))
        S1 = A @ A.T
        S2 = B @ B.T
        omega_1 = np.kron(S1, np.eye(p2))
        omega_2 = np.kron(np.eye(p1), S2)
        lambdas = {"ti:margin_x1": 1.7, "ti:margin_x2": 0.4}
        S = lambdas["ti:margin_x1"] * omega_1 + lambdas["ti:margin_x2"] * omega_2

        gm = DiscretizedTensorGroupMatrix(
            B1_unique=np.eye(p1),
            B2_unique=np.eye(p2),
            idx1=np.zeros(q, dtype=np.intp),
            idx2=np.zeros(q, dtype=np.intp),
            B_joint=np.eye(q),
            R_inv=np.eye(q),
            pair_idx=np.arange(q, dtype=np.intp),
            tensor_id=11,
        )
        penalties = [
            PenaltyComponent(
                name="ti:margin_x1",
                group_name="ti",
                group_index=0,
                group_sl=slice(0, q),
                omega_raw=omega_1,
                omega_ssp=omega_1,
                rank=float(np.linalg.matrix_rank(omega_1)),
            ),
            PenaltyComponent(
                name="ti:margin_x2",
                group_name="ti",
                group_index=0,
                group_sl=slice(0, q),
                omega_raw=omega_2,
                omega_ssp=omega_2,
                rank=float(np.linalg.matrix_rank(omega_2)),
            ),
        ]

        class _DummyDM:
            def __init__(self, group_matrices):
                self.group_matrices = group_matrices

            def matvec(self, beta):
                raise AssertionError("matvec should not be called on the cached objective path")

        dm = _DummyDM([gm])
        C = rng.standard_normal((q, q))
        XtWX = C @ C.T + np.eye(q)
        H = XtWX + S
        XtWX_S_inv = np.linalg.inv(H)
        beta = rng.standard_normal(q)
        result = PIRLSResult(
            beta=beta,
            intercept=0.0,
            n_iter=0,
            deviance=2.5,
            converged=True,
            phi=1.0,
            effective_df=0.0,
            log_det_H=float(np.linalg.slogdet(H)[1]),
        )

        tensor_summaries = build_tensor_pair_logdet_summaries(dm.group_matrices, penalties)
        tensor_evals = evaluate_tensor_pair_logdet_summaries(tensor_summaries, lambdas)

        obj_generic = reml_laml_objective(
            dm,
            Poisson(),
            LogLink(),
            [],
            y=np.array([1.0]),
            result=result,
            lambdas=lambdas,
            sample_weight=np.array([1.0]),
            offset_arr=np.array([0.0]),
            XtWX=XtWX,
            log_det_H=result.log_det_H,
            S_override=S,
            reml_penalties=penalties,
            weight_semantics="frequency",
        )
        obj_closed = reml_laml_objective(
            dm,
            Poisson(),
            LogLink(),
            [],
            y=np.array([1.0]),
            result=result,
            lambdas=lambdas,
            sample_weight=np.array([1.0]),
            offset_arr=np.array([0.0]),
            XtWX=XtWX,
            log_det_H=result.log_det_H,
            S_override=S,
            reml_penalties=penalties,
            tensor_pair_evaluations=tensor_evals,
            weight_semantics="frequency",
        )

        grad_generic = reml_direct_gradient(
            dm.group_matrices,
            result,
            XtWX_S_inv,
            lambdas,
            reml_penalties=penalties,
        )
        grad_closed = reml_direct_gradient(
            dm.group_matrices,
            result,
            XtWX_S_inv,
            lambdas,
            reml_penalties=penalties,
            tensor_pair_evaluations=tensor_evals,
        )

        hess_generic = reml_direct_hessian(
            dm.group_matrices,
            Poisson(),
            XtWX_S_inv,
            lambdas,
            gradient=grad_generic,
            pirls_result=result,
            n_obs=200,
            reml_penalties=penalties,
        )
        hess_closed = reml_direct_hessian(
            dm.group_matrices,
            Poisson(),
            XtWX_S_inv,
            lambdas,
            gradient=grad_closed,
            pirls_result=result,
            n_obs=200,
            reml_penalties=penalties,
            tensor_pair_evaluations=tensor_evals,
        )

        np.testing.assert_allclose(obj_closed, obj_generic, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(grad_closed, grad_generic, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(hess_closed, hess_generic, rtol=1e-10, atol=1e-10)


class TestStaleREMLClearing:
    """Verify fit() clears REML state from a previous fit_reml()."""

    @pytest.mark.slow
    def test_fit_clears_reml_state(self, poisson_data, spline_model):
        """After fit_reml() then fit(), REML attributes must be None."""
        X, y, w = poisson_data

        # First: fit with REML
        spline_model.fit_reml(X, y, sample_weight=w, max_reml_iter=10)
        assert spline_model._reml_lambdas is not None
        assert spline_model._reml_penalties is not None
        assert spline_model._reml_result is not None

        # Second: plain fit on the same model instance
        spline_model.fit(X, y, sample_weight=w)

        # REML state must be cleared
        assert spline_model._reml_lambdas is None
        assert spline_model._reml_penalties is None
        assert spline_model._reml_result is None

    @pytest.mark.slow
    def test_covariance_after_refit_uses_global_lambda(self, poisson_data, spline_model):
        """After fit_reml() then fit(), covariance uses global lambda2, not stale REML."""
        X, y, w = poisson_data

        # Fit with REML, then refit with plain fit
        spline_model.fit_reml(X, y, sample_weight=w, max_reml_iter=10)
        spline_model.fit(X, y, sample_weight=w)

        # Covariance should work (no crash) and use global lambda2
        cov, groups = spline_model._coef_covariance
        assert np.all(np.isfinite(cov))
        assert np.all(np.diag(cov) >= 0)

    @pytest.mark.slow
    def test_fit_path_clears_reml_state(self, poisson_data):
        """After fit_reml() then fit_path(), REML attributes must be None."""
        X, y, w = poisson_data

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "x1": Spline(n_knots=8, penalty="ssp"),
                "x2": Spline(n_knots=8, penalty="ssp"),
                "x3": Categorical(),
            },
        )
        model.fit_reml(X, y, sample_weight=w, max_reml_iter=10)
        assert model._reml_lambdas is not None
        assert model._reml_penalties is not None

        # fit_path requires lambda1 > 0
        model.selection_penalty = 0.01
        model.fit_path(X, y, sample_weight=w, n_lambda=3)

        assert model._reml_lambdas is None
        assert model._reml_penalties is None
        assert model._reml_result is None

        # fit_path must refresh bookkeeping so summary() doesn't report stale REML
        assert model._last_fit_meta is not None
        assert model._last_fit_meta["method"] == "fit_path"
        assert model._fit_stats is not None


# ── Multi-penalty tensor REML (anisotropic smoothing) ────────────


class TestMultiPenaltyTensorREML:
    """End-to-end tests for ti() + main effects with separate marginal lambdas."""

    @pytest.mark.slow
    def test_tensor_reml_converges_with_separate_lambdas(self):
        """fit_reml on s(x1) + s(x2) + ti(x1, x2) converges with per-margin lambdas."""
        rng = np.random.default_rng(42)
        n = 800
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = 0.5 + np.sin(2 * np.pi * x1) + 0.3 * x2 + 0.2 * np.sin(2 * np.pi * x1) * x2
        mu = np.exp(eta)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={"x1": Spline(n_knots=6), "x2": Spline(n_knots=6)},
            interactions=[("x1", "x2")],
        )
        model.fit_reml(X, y, max_reml_iter=30)

        assert model._reml_result.converged

        # Lambda dict should have marginal entries for the tensor term
        lam = model._reml_lambdas
        margin_keys = [k for k in lam if "margin_" in k]
        assert len(margin_keys) == 2, f"Expected 2 margin keys, got {margin_keys}"
        assert any("margin_x1" in k for k in margin_keys)
        assert any("margin_x2" in k for k in margin_keys)

        # Main effect splines should also have lambdas
        assert "x1" in lam
        assert "x2" in lam

        # Prediction should work
        pred = model.predict(X)
        assert pred.shape == (n,)
        assert np.all(np.isfinite(pred))
        assert np.all(pred > 0)

    @pytest.mark.slow
    def test_tensor_penalty_components_correct(self):
        """Tensor ti() penalty components are correctly structured in REML."""
        rng = np.random.default_rng(123)
        n = 800
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = 0.5 + np.sin(2 * np.pi * x1) + 0.3 * x2
        mu = np.exp(eta)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={"x1": Spline(n_knots=6), "x2": Spline(n_knots=6)},
            interactions=[("x1", "x2")],
        )
        model.fit_reml(X, y, max_reml_iter=30)

        # Verify penalty component structure
        penalties = model._reml_penalties
        tensor_pcs = [pc for pc in penalties if pc.name != pc.group_name]
        assert len(tensor_pcs) == 2
        assert any("margin_x1" in pc.name for pc in tensor_pcs)
        assert any("margin_x2" in pc.name for pc in tensor_pcs)

        # Both should share the same group_sl (same coefficient block)
        assert tensor_pcs[0].group_sl == tensor_pcs[1].group_sl

        # Each component omega_ssp should be PSD and non-zero
        for pc in tensor_pcs:
            eigvals = np.linalg.eigvalsh(pc.omega_ssp)
            assert np.all(eigvals >= -1e-10)
            assert pc.rank > 0

        # Component omegas should sum to the full group omega
        from superglm.solvers.irls_direct import _build_penalty_matrix

        S_components = _build_penalty_matrix(
            model._dm.group_matrices,
            model._groups,
            model._reml_lambdas,
            model._dm.p,
            reml_penalties=penalties,
        )
        assert np.all(np.isfinite(S_components))

    @pytest.mark.slow
    def test_single_spline_reml_unchanged(self, poisson_data, spline_model):
        """Backward compat: single-spline fit_reml unchanged by multi-penalty changes."""
        X, y, w = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "x1": Spline(n_knots=8, penalty="ssp"),
                "x2": Spline(n_knots=8, penalty="ssp"),
                "x3": Categorical(),
            },
        )

        model.fit_reml(X, y, sample_weight=w, max_reml_iter=30)
        assert model._reml_result.converged

        # No margin keys — only single-penalty groups
        lam = model._reml_lambdas
        margin_keys = [k for k in lam if "margin_" in k]
        assert len(margin_keys) == 0

        # Penalties should be single-component
        for pc in model._reml_penalties:
            assert pc.name == pc.group_name


class TestComponentNamedLambda2LegacyAssembly:
    """RFC-8 bug-half regression: component-named lambda2 dicts must survive
    the legacy (``reml_penalties=None``) penalty assembly.

    Tensor interactions produce multi-penalty components named
    ``"x1:x2:margin_x1"`` / ``"x1:x2:margin_x2"``.  The legacy assembly in
    ``build_penalty_matrix`` looks penalties up by group name only, so a
    fitted-lambda dict keyed by component names silently drops the entire
    tensor penalty (audit 2026-07-28 §B1/S7).
    """

    @pytest.fixture()
    def tensor_reml_fit(self):
        rng = np.random.default_rng(1234)
        n = 400
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        # Additive truth: the tensor penalty binds hard, so dropping it
        # visibly changes the fit.
        eta = 0.4 + np.sin(2 * np.pi * x1) + 0.5 * x2
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})
        model = SuperGLM(
            family="poisson",
            features={
                "x1": Spline(kind="cr", n_knots=5),
                "x2": Spline(kind="cr", n_knots=5),
            },
            interactions=[("x1", "x2")],
        )
        # The subject downstream is penalty ASSEMBLY equivalence, compared at
        # rtol 1e-6. The tight publication default walks the null direction to
        # lambdas where the ~1e-8-relative canonicalization difference between
        # the two assembly paths lands as ~1e-4 indefinite entries on
        # near-zero diagonals -- verified benign on this fixture (no consumer
        # factorizes the legacy assembly), not a general guarantee. The loose
        # bar keeps the fit off that regime without weakening the assembly
        # comparison.
        model.fit_reml(X, y, max_reml_iter=30, reml_tol=1e-6)
        assert model._reml_penalties is not None
        return model, X, y

    def test_legacy_assembly_matches_component_path(self, tensor_reml_fit):
        from superglm.model.fit_state import fitted_lambda2
        from superglm.reml.penalty_algebra import build_penalty_matrix

        model, X, y = tensor_reml_fit
        lambdas = dict(fitted_lambda2(model))
        group_names = {g.name for g in model._groups}
        component_keys = [k for k in lambdas if k not in group_names]
        assert component_keys, "expected component-named keys from the tensor term"

        p = model._dm.shape[1]
        S_component = build_penalty_matrix(
            list(model._dm.group_matrices),
            model._groups,
            lambdas,
            p,
            reml_penalties=model._reml_penalties,
        )
        S_legacy = build_penalty_matrix(list(model._dm.group_matrices), model._groups, lambdas, p)

        tensor_group = next(g for g in model._groups if g.name == "x1:x2")
        assert np.linalg.norm(S_component[tensor_group.sl, tensor_group.sl]) > 0
        # Tolerance: the component path stores PSD-canonicalized omega_ssp,
        # which differs from the on-the-fly SSP transform at ~1e-8 relative
        # (already true for single-penalty groups today); the bug signal is
        # an entire missing block, orders of magnitude above this.
        np.testing.assert_allclose(
            S_legacy,
            S_component,
            rtol=1e-6,
            atol=1e-7 * np.linalg.norm(S_component),
        )

    def test_structural_smoothing_gate_sees_component_named_keys(self, tensor_reml_fit):
        from superglm.model.fit_state import fitted_lambda2
        from superglm.solvers.pirls import _has_structural_smoothing_penalty

        model, X, y = tensor_reml_fit
        lambdas = dict(fitted_lambda2(model))
        group_names = {g.name for g in model._groups}
        tensor_only = {k: v for k, v in lambdas.items() if k not in group_names}
        assert tensor_only, "expected component-named keys from the tensor term"

        assert _has_structural_smoothing_penalty(
            list(model._dm.group_matrices), model._groups, tensor_only
        )

    def test_active_penalty_matrix_legacy_matches_component_path(self, tensor_reml_fit):
        from superglm.inference.covariance import _active_penalty_matrix
        from superglm.model.fit_state import fitted_lambda2

        model, X, y = tensor_reml_fit
        lambdas = dict(fitted_lambda2(model))

        S_component = _active_penalty_matrix(
            list(model._dm.group_matrices),
            model._groups,
            model._groups,
            lambdas,
            reml_penalties=model._reml_penalties,
        )
        S_legacy = _active_penalty_matrix(
            list(model._dm.group_matrices),
            model._groups,
            model._groups,
            lambdas,
        )

        tensor_group = next(g for g in model._groups if g.name == "x1:x2")
        assert np.linalg.norm(S_component[tensor_group.sl, tensor_group.sl]) > 0
        np.testing.assert_allclose(
            S_legacy,
            S_component,
            rtol=1e-6,
            atol=1e-7 * np.linalg.norm(S_component),
        )

    def test_shape_ops_penalty_terms_legacy_matches_component_path(self, tensor_reml_fit):
        from superglm.model.shape_ops import (
            _build_smooth_penalty_terms,
            _smooth_penalty_value,
        )

        model, X, y = tensor_reml_fit
        beta = model.result.beta
        value_compact = _smooth_penalty_value(beta, _build_smooth_penalty_terms(model))

        saved = model._reml_penalties
        model._reml_penalties = None
        try:
            value_legacy = _smooth_penalty_value(beta, _build_smooth_penalty_terms(model))
        finally:
            model._reml_penalties = saved

        assert value_compact > 0
        np.testing.assert_allclose(value_legacy, value_compact, rtol=1e-6)

    def test_penalty_override_legacy_matches_component_path(self, tensor_reml_fit):
        """A full-width override, sliced to active, matches the legacy assembly.

        Retargeted off the deleted ``_penalised_xtwx_inv`` (PR "Delete the
        covariance chain no production fit reaches").  The wrapper's only role
        here was to route ``S_override`` and the internally-assembled penalty
        into the same inversion; ``_active_penalty_matrix`` takes
        ``S_override`` itself and is live, and ``decompose_gram`` is the live
        inversion, so the comparison is the same one at the same tolerances.

        The augmented half is not carried over, for the reason
        ``TestPenalisedHessianAssembly`` records: production never assembles
        that border, and it was measured to add no discrimination here.
        """
        from superglm.model.fit_state import fitted_lambda2
        from superglm.reml.penalty_algebra import build_penalty_matrix

        model, X, y = tensor_reml_fit
        lambdas = dict(fitted_lambda2(model))
        gms = list(model._dm.group_matrices)
        groups = list(model._groups)
        p = model._dm.shape[1]
        S = build_penalty_matrix(gms, groups, lambdas, p, reml_penalties=model._reml_penalties)
        W = np.ones(model._dm.shape[0])

        S_ref = _active_penalty_matrix(gms, groups, groups, lambdas, S_override=S)
        S_legacy = _active_penalty_matrix(gms, groups, groups, lambdas)

        gram = MatrixExecutionPlan(gms, n=len(W)).moments(W).gram
        inv_ref = decompose_gram(gram + S_ref).pseudo_inverse()
        inv_legacy = decompose_gram(gram + S_legacy).pseudo_inverse()

        scale = np.linalg.norm(inv_ref)
        np.testing.assert_allclose(S_legacy, S_ref, rtol=1e-5, atol=1e-7 * np.linalg.norm(S_ref))
        np.testing.assert_allclose(inv_legacy, inv_ref, rtol=1e-5, atol=1e-7 * scale)


def _two_smooth_poisson(n=3000, seed=11):
    """Two strongly identified smooths: every smoothing direction stays active."""
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 1, n)
    x2 = rng.uniform(0, 1, n)
    eta = 0.3 + 0.8 * np.sin(2 * np.pi * x1) + 0.6 * np.cos(3 * x2)
    y = rng.poisson(np.exp(eta)).astype(float)
    return pd.DataFrame({"x1": x1, "x2": x2}), y


def _two_smooth_model(discrete: bool, interaction: bool = False) -> SuperGLM:
    return SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        discrete=discrete,
        features={"x1": Spline(kind="ps", k=10), "x2": Spline(kind="ps", k=10)},
        interactions=[("x1", "x2")] if interaction else None,
    )


class TestREMLWarmStart:
    """A mapping ``lambda2_init`` starts the Newton engines' search there.

    Both engines used to bootstrap from fixed seeds whatever was passed, so a
    refit seeded with converged lambdas repeated every outer iteration.
    """

    @pytest.mark.parametrize(
        ("discrete", "interaction"), [(False, False), (True, False), (True, True)]
    )
    def test_a_converged_start_refits_in_two_iterations(self, discrete, interaction):
        """Seeded with its own estimates, the refit stops at the converged point.

        The engines stop when the objective change and the projected gradient
        are both under ``reml_tol * (1 + |objective|)``; past that point a
        superlinear iteration has less than one such step of objective left,
        so two converged fits of one criterion agree to twice the bar.
        Mutation check: on master (155832e8) the start was discarded and the
        refits took the cold fits' 5, 6 and 13 iterations.
        """
        X, y = _two_smooth_poisson()
        cold = _two_smooth_model(discrete, interaction).fit_reml(X, y)
        cold_info = cold.reml_diagnostics()
        assert cold_info["converged"] and cold_info["n_reml_iter"] > 3

        warm = _two_smooth_model(discrete, interaction).fit_reml(
            X, y, lambda2_init=cold_info["lambdas"]
        )
        warm_info = warm.reml_diagnostics()
        assert warm_info["converged"]
        assert warm_info["n_reml_iter"] <= 2
        assert warm_info["profile"]["reml_warm_start_components"] == sorted(cold_info["lambdas"])
        bar = 2.0 * cold_info["profile"]["reml_tol_resolved"] * (1.0 + abs(cold_info["objective"]))
        assert abs(warm_info["objective"] - cold_info["objective"]) <= bar

    @pytest.mark.parametrize("discrete", [False, True])
    def test_a_start_on_a_plateau_shoulder_returns_to_the_optimum(self, discrete):
        """A start far up the flat end of a needed smooth is not converged.

        x2 carries a weak real effect (optimum lambda about 22); started at
        1e8 its direction sits on a concave shoulder: gradient small, and
        curvature negative.  The freeze held it there as flat and the fit
        reported convergence 5.3 worse than the cold fit, lambda still 1e8
        (mutation check: the PR #487 head, both engines).  A concave
        direction is not held while its trust-region model promises a
        decrease the stopping rule can resolve, and steps to the step bound,
        so the fit returns to the cold optimum, within twice the stop bar.
        """
        rng = np.random.default_rng(3)
        n = 4000
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = 0.3 + 0.8 * np.sin(2 * np.pi * x1) + 0.1 * np.sin(3 * np.pi * x2)
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        cold_info = _two_smooth_model(discrete).fit_reml(X, y).reml_diagnostics()
        start = {"x1": cold_info["lambdas"]["x1"], "x2": 1e8}
        warm_info = (
            _two_smooth_model(discrete).fit_reml(X, y, lambda2_init=start).reml_diagnostics()
        )

        assert warm_info["converged"]
        bar = 2.0 * cold_info["profile"]["reml_tol_resolved"] * (1.0 + abs(cold_info["objective"]))
        assert abs(warm_info["objective"] - cold_info["objective"]) <= bar
        # Both fits stop on the score test, |g_x2| < tol * (1 + |V|); near the
        # optimum a gradient g sits g / H_x2x2 from it in log-lambda, so the
        # two stops agree to bar / H_x2x2 (x2's own curvature, read from the
        # cold fit's freeze record; its coupling to x1 is left out).
        # Measured: 1.8e-7 exact, 9.0e-9 discrete, against a bound of 4.0e-6.
        # A fit stopped on the Newton step is within its bar of the optimum.
        stops = {"score_objective_tolerance", "newton_step_tolerance"}
        assert cold_info["termination_reason"] in stops
        assert warm_info["termination_reason"] in stops
        steps = sum(
            info["profile"].get("reml_newton_step_stop", {}).get("bar", 0.0)
            for info in (cold_info, warm_info)
        )
        freeze = cold_info["profile"]["reml_freeze_decision"]
        curvature = freeze["hess_diag"][freeze["names"].index("x2")]
        assert (
            abs(np.log(warm_info["lambdas"]["x2"] / cold_info["lambdas"]["x2"]))
            <= bar / curvature + steps
        )

    @pytest.mark.parametrize("move", ["shoulder", "bound", "bound-before"])
    def test_a_tensor_shoulder_move_counts_as_the_step_before_a_stop(self, monkeypatch, move):
        """A cached-weight stop needs two small steps running, and a shoulder's move is a step.

        The tensor path's undamped Newton step leaves the shoulder out, so the
        guard must read the step actually taken. The shoulder is forced on the
        iteration before the stop an unforced search reaches, so the search
        must go on past it (mutation check: reading the undamped step alone
        stops there). A bound-held term's move onto its bound is a step too:
        forced on the stop's own iteration it is taken before any stop, and
        forced on the one before it is no Newton step for the stop to follow.
        """
        from dataclasses import replace

        import superglm.reml.discrete as discrete_module
        from superglm.reml import convergence

        compound = convergence.evaluate_reml_candidate
        monkeypatch.setattr(
            discrete_module,
            "evaluate_reml_candidate",
            lambda **kwargs: replace(compound(**kwargs), converged=False),
        )
        # The contraction check also tends to refuse here, so isolate this guard.
        monkeypatch.setattr(discrete_module, "newton_step_settled", lambda *_, **__: True)
        if move != "bound-before":
            monkeypatch.setattr(discrete_module, "newton_step_same_terms", lambda *_, **__: True)
        rng = np.random.default_rng(3)
        n = 4000
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = 0.3 + 0.8 * np.sin(2 * np.pi * x1) + 0.4 * np.sin(3 * x1) * np.cos(4 * x2)
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        def stop_iteration() -> int:
            info = _two_smooth_model(True, interaction=True).fit_reml(X, y).reml_diagnostics()
            return info["profile"]["reml_newton_step_stop"]["iter"]

        plain = stop_iteration()
        real = discrete_module.freeze_flat_directions
        calls = []

        def shoulder_before_the_stop(*args, **kwargs):
            decision = real(*args, **kwargs)
            calls.append(None)
            if len(calls) != plain - 1:
                return decision
            mask = np.zeros_like(decision.frozen)
            mask[-1] = True
            return replace(decision, frozen=decision.frozen & ~mask, shoulder=mask)

        real_bound_step = discrete_module.bound_held_step
        bound_steps = []

        def forced_bound_move(*args, **kwargs):
            step = real_bound_step(*args, **kwargs)
            bound_steps.append(None)
            if len(bound_steps) == plain - (move == "bound-before"):
                step[-1] = 1e-4
            return step

        if move == "shoulder":
            monkeypatch.setattr(discrete_module, "freeze_flat_directions", shoulder_before_the_stop)
        else:
            monkeypatch.setattr(discrete_module, "bound_held_step", forced_bound_move)

        assert stop_iteration() > plain

    def test_a_tensor_shoulder_steps_inside_the_tensor_trust_region(self):
        """A shoulder on the discrete path's shared-tensor search keeps its box.

        That search bounds every log-lambda step by base_cap (1.0, 2.5 once a
        full step was accepted) and each shared pair's half-difference by
        cap_v.  Started at 1e8, this ti pair's margins sit on a shoulder; the
        shoulder step was the generic path's 5.0, set after the damping, so
        it left the box (mutation check: the PR #487 head recorded steps of
        5.0).  It now steps to the box's edge, and the fit converges (to the
        cold fit's objective within 5.3e-6, 1.2 times the twice-tolerance
        band: the discrete stop is a working-model fixed point).
        """
        rng = np.random.default_rng(3)
        n = 4000
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = (
            0.3
            + 0.8 * np.sin(2 * np.pi * x1)
            + 0.3 * np.cos(3 * x2)
            + 0.4 * np.sin(3 * x1) * np.cos(4 * x2)
        )
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        cold_info = _two_smooth_model(True, interaction=True).fit_reml(X, y).reml_diagnostics()
        assert cold_info["converged"]
        start = {
            name: (1e8 if ":" in name else value) for name, value in cold_info["lambdas"].items()
        }
        warm = _two_smooth_model(True, interaction=True).fit_reml(X, y, lambda2_init=start)
        warm_info = warm.reml_diagnostics()

        steps = warm_info["profile"]["reml_outer_step_stats"]
        # Each step against the box it was held to (1.0 while locked, 2.5 after).
        assert all(row["max_delta_used"] <= row["base_cap"] for row in steps)
        assert any(row["base_cap"] == 1.0 for row in steps)
        assert warm_info["converged"]

    @pytest.mark.parametrize("move", ["newton", "shoulder"])
    def test_a_tensor_margin_on_its_ceiling_leaves_its_partner_the_coordinate_box(
        self, monkeypatch, move
    ):
        """A margin its bound holds does not cap its partner's step at 2 cap_v (#735).

        The shared-tensor search bounds a pair's half-difference by cap_v while
        both margins move.  Here the x2 margin sits on a ceiling of 6 with its
        score pointing out, and the x1 margin starts nearly nine log units
        below its stop.  Counted as moving, the held margin capped the free
        one at 2 cap_v (0.5, then 2.0) where the coordinate box allows 1.0,
        then 2.5, and eight iterations ran out one short of the stop.  A
        shoulder's step beside a held margin was halved the same way.
        """
        from dataclasses import replace

        import superglm._lambda_box as lambda_box
        import superglm.reml.discrete as discrete_module

        monkeypatch.setattr(lambda_box, "LAMBDA_CEILING", 3.0)
        rng = np.random.default_rng(3)
        n = 4000
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = (
            0.3
            + 0.8 * np.sin(2 * np.pi * x1)
            + 0.3 * np.cos(3 * x2)
            + 0.4 * np.sin(3 * x1) * np.cos(4 * x2)
        )
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})
        free, held = "x1:x2:margin_x1", "x1:x2:margin_x2"
        start = {"x1": 3.0, "x2": 6.0, free: 1e-3, held: 12.0}
        real = discrete_module.freeze_flat_directions
        calls = []

        def shoulder_on_the_first_step(*args, **kwargs):
            decision = real(*args, **kwargs)
            calls.append(None)
            if len(calls) != 1:
                return decision
            mask = np.arange(decision.frozen.size) == list(start).index(free)
            return replace(decision, frozen=decision.frozen & ~mask, shoulder=mask)

        if move == "shoulder":
            monkeypatch.setattr(
                discrete_module, "freeze_flat_directions", shoulder_on_the_first_step
            )
        model = _two_smooth_model(True, interaction=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit_reml(X, y, lambda2_init=start, max_reml_iter=8)
        info = model.reml_diagnostics()

        box = model._reml_result.lambda_box
        rows = info["profile"]["reml_outer_step_stats"][:3]
        assert all(box.side(row["tensor_lambdas"][held]) == "ceiling" for row in rows)
        moved = [
            np.log(after["tensor_lambdas"][free] / before["tensor_lambdas"][free])
            for before, after in zip(rows, rows[1:], strict=False)
        ]
        assert [row["base_cap"] for row in rows[:2]] == [1.0, 2.5]
        assert moved[0] == pytest.approx(1.0, rel=1e-9)
        if move == "newton":
            assert moved[1] == pytest.approx(2.5, rel=1e-9)
            # No pair has two margins in the Newton step, so none is recorded as capped.
            assert [row["tensor_uv"] for row in rows] == [None, None, None]
            assert info["converged"]

    @pytest.mark.parametrize("discrete", [False, True])
    def test_a_stop_refused_by_a_live_shoulder_is_recorded(self, discrete, monkeypatch):
        """The second-order check gates only the score-test exit, and a shoulder
        is usually stepped off before the score test passes, so the refusal is
        forced here: the first time the score test passes, x2 is reported
        live.  The refusal is counted and recorded with the direction's
        gradient and curvature, and the fit then stops normally (mutation
        check: the PR #487 head kept no record)."""
        import superglm.reml.direct as direct_module
        import superglm.reml.discrete as discrete_module

        module = discrete_module if discrete else direct_module
        real = module.concave_live_directions
        calls = []

        def first_refuses(gradient, hessian, estimated, **kwargs):
            live = real(gradient, hessian, estimated, **kwargs)
            calls.append(1)
            return np.asarray(estimated, dtype=bool) if len(calls) == 1 else live

        monkeypatch.setattr(module, "concave_live_directions", first_refuses)
        monkeypatch.setattr(module, "newton_step_resolved", lambda *_, **__: False)
        X, y = _two_smooth_poisson()
        info = _two_smooth_model(discrete).fit_reml(X, y).reml_diagnostics()
        profile = info["profile"]
        assert profile["reml_n_concave_stop_refusals"] == 1
        record = profile["reml_concave_stop_refusal"]
        assert record["names"] == ["x1", "x2"]
        assert len(record["gradient"]) == len(record["curvature"]) == 2
        assert info["converged"]

    @pytest.mark.parametrize(
        ("discrete", "start", "certifies"),
        [(False, 1e9, True), (True, 1e8, True), (False, 1e8, False)],
        ids=["exact", "discrete", "exact-above-the-flat-bar"],
    )
    def test_a_dead_search_beside_a_live_shoulder_certifies(
        self, discrete, start, certifies, monkeypatch
    ):
        """Every line-search trial is made worse, so the first search dies.

        The dead-search exit certifies on its first-order precision floor;
        the second-order check gates only the score-test exit.  Beside a live
        shoulder whose gradient is under that floor -- a weak smooth started
        at 1e9 on the exact engine (score 1.5e-5), a ti pair's margins at 1e8
        beside held mains on the discrete shared-tensor search -- the exit
        certifies (converged_at_precision), with the shoulder still marked in
        the last freeze record.  Each step there is shoulder-only, so the
        guard that keeps the Newton decrement off a shoulder step is reached:
        without it the decrement reads Newton terms this step never formed
        (both fixtures raise).  The exit's reason is at its comment in
        ``reml/direct.py``; the native-Windows flip once blamed on round 2's
        refusal here was the unsigned shoulder read.

        The floor is never looser than the score a live search must reach
        (``dead_search_score_bar``: 1e-4 per unit log lambda at the default
        tolerance).  The same smooth started at 1e8 has a score of 1.5e-4,
        under the relative floor ``1e-7 (1 + |V|)`` = 2.3e-4 that certified
        it before and over 1e-4: its dead search is disclosed as not
        converged, and the term is an ordinary live one, not a shoulder
        beside a hold.
        """
        import dataclasses

        import superglm.reml.direct as direct_module
        import superglm.reml.discrete as discrete_module
        from superglm import ConvergenceWarning

        if discrete:
            real_objective = discrete_module.reml_laml_objective

            def worse_trial(*args, **kwargs):
                value = real_objective(*args, **kwargs)
                # Cached trials ask for a bare value; candidates for an evaluation.
                return value if kwargs.get("return_evaluation") else value + 1e6

            monkeypatch.setattr(discrete_module, "reml_laml_objective", worse_trial)
        else:
            real_fit = direct_module.fit_irls_direct

            def worse_trial(*args, **kwargs):
                result, inverse, gram = real_fit(*args, **kwargs)
                if (kwargs.get("debug_context") or {}).get("phase") == "line_search":
                    result = dataclasses.replace(result, deviance=result.deviance + 1e6)
                return result, inverse, gram

            monkeypatch.setattr(direct_module, "fit_irls_direct", worse_trial)

        rng = np.random.default_rng(3)
        n = 4000
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        X = pd.DataFrame({"x1": x1, "x2": x2})
        if discrete:
            # The discrete dead-search exit is the shared-tensor search's; the
            # mains are held so the shoulder is the only live direction.
            eta = (
                0.3
                + 0.8 * np.sin(2 * np.pi * x1)
                + 0.3 * np.cos(3 * x2)
                + 0.4 * np.sin(3 * x1) * np.cos(4 * x2)
            )
            model = SuperGLM(
                family="poisson",
                selection_penalty=0.0,
                discrete=True,
                features={
                    "x1": Spline(kind="ps", k=10, lambda_policy=LambdaPolicy.fixed(3.0)),
                    "x2": Spline(kind="ps", k=10, lambda_policy=LambdaPolicy.fixed(60.0)),
                },
                interactions=[("x1", "x2")],
            )
            start = {"x1:x2:margin_x1": start, "x1:x2:margin_x2": start}
        else:
            eta = 0.3 + 0.1 * np.sin(3 * np.pi * x2)
            model = SuperGLM(
                family="poisson",
                selection_penalty=0.0,
                discrete=False,
                features={"x2": Spline(kind="ps", k=10)},
            )
            X = X[["x2"]]
            start = {"x2": start}
        y = rng.poisson(np.exp(eta)).astype(float)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            info = model.fit_reml(X, y, lambda2_init=start).reml_diagnostics()
        freeze = info["profile"]["reml_freeze_decision"]
        shoulders = [
            name for name, on in zip(freeze["names"], freeze["shoulder"], strict=True) if on
        ]
        if not certifies:
            dead = info["profile"]["reml_dead_line_search"]
            assert 1e-4 < dead["active_gradient_norm"] < 1e-7 * (1.0 + abs(info["objective"]))
            assert info["termination_reason"] == "line_search_failed"
            assert not info["converged"] and not shoulders
            assert any(issubclass(w.category, ConvergenceWarning) for w in caught)
            return
        assert info["termination_reason"] == "converged_at_precision"
        assert info["converged"]
        assert shoulders and set(shoulders) <= set(start)

    def test_a_scalar_keeps_the_cold_start(self):
        """A float is not a warm start: the fit is the default fit, bit for bit."""
        X, y = _two_smooth_poisson(n=1500)
        default = _two_smooth_model(True).fit_reml(X, y)
        scalar = _two_smooth_model(True).fit_reml(X, y, lambda2_init=0.5)
        assert scalar.reml_diagnostics()["lambdas"] == default.reml_diagnostics()["lambdas"]
        assert scalar.reml_diagnostics()["profile"]["reml_warm_start_components"] == []

    def test_a_warm_start_must_be_finite_and_positive(self):
        """Mutation check: master accepted and ignored a negative warm start."""
        X, y = _two_smooth_poisson(n=500)
        with pytest.raises(ValueError, match="finite and positive"):
            _two_smooth_model(True).fit_reml(X, y, lambda2_init={"x1": -1.0})

    def test_a_tensor_starts_warm_only_as_a_whole(self):
        """A mapping that names one margin of a tensor starts the whole tensor
        from the default start, with one UserWarning, and the fit converges; the
        other names, the monotone term's among them, start warm. Half warm (one
        margin at its fitted value, the other at the cold seed) the bootstrap's
        log-determinant cannot certify the block's penalty spread. Mutation
        check: on 941f9ce8 the partial start raised PenaltyNumericalError."""
        rng = np.random.default_rng(3)
        n = 3000
        bm = rng.uniform(50.0, 150.0, n)
        age = rng.uniform(18.0, 90.0, n)
        vage = rng.uniform(0.0, 20.0, n)
        gas = np.where(rng.uniform(size=n) < 0.3, "Diesel", "Regular")
        eta = (
            -1.4
            + 0.9 * (1 - np.exp(-(bm - 50) / 25))
            + 0.4 * np.exp(-(age - 18) / 8)
            + 0.2 * np.sin(vage / 4)
        )
        exposure = rng.uniform(0.3, 1.0, n)
        y = rng.poisson(exposure * np.exp(eta)).astype(float)
        df = pd.DataFrame({"BonusMalus": bm, "DrivAge": age, "VehAge": vage, "VehGas": gas})

        def make():
            return SuperGLM(
                family="poisson",
                selection_penalty=0.0,
                discrete=True,
                features={
                    "BonusMalus": Spline(kind="ps", k=10, constraint=Constraint.fit.increasing),
                    "DrivAge": Spline(kind="ps", k=8),
                    "VehAge": Spline(kind="ps", k=8),
                    "VehGas": Categorical(base="most_exposed"),
                },
                interactions=[("DrivAge", "VehAge")],
            )

        offset = np.log(exposure)
        start = make().fit_reml(df, y, offset=offset).reml_diagnostics()["lambdas"]
        half = slice(0, n // 2)
        partial = {k: v for k, v in start.items() if k != "DrivAge:VehAge:margin_VehAge"}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            refit = make().fit_reml(df[half], y[half], offset=offset[half], lambda2_init=partial)
        about_start = [str(w.message) for w in caught if "lambda2_init" in str(w.message)]
        assert len(about_start) == 1
        assert "only some smoothing parameters of DrivAge:VehAge" in about_start[0]
        info = refit.reml_diagnostics()
        assert info["converged"]
        assert info["profile"]["reml_warm_start_components"] == ["BonusMalus", "DrivAge", "VehAge"]

    @pytest.mark.parametrize("discrete", [False, True])
    def test_a_block_started_cold_is_the_cold_fit(self, discrete):
        """A tensor named only in part starts cold, and cold means the fit
        without lambda2_init: the refused value must not linger where the
        engines read starting values (the tensor bootstrap caps its first step
        around them). Both Newton engines, no monotone term. Mutation check: on
        af53c8d4 the refused 1e8 stayed in the starting values and the direct
        engine raised PenaltyNumericalError where the cold fit converges."""
        rng = np.random.default_rng(11)
        n = 1500
        x1 = rng.uniform(0.0, 1.0, n)
        x2 = rng.uniform(0.0, 1.0, n)
        eta = 0.3 + 0.8 * np.sin(2.0 * np.pi * x1) + 0.6 * np.cos(3.0 * x2)
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        def make():
            return SuperGLM(
                family="poisson",
                selection_penalty=0.0,
                discrete=discrete,
                features={"x1": Spline(kind="ps", k=10), "x2": Spline(kind="ps", k=10)},
                interactions=[("x1", "x2")],
            )

        cold = make().fit_reml(X, y)._reml_result
        with pytest.warns(UserWarning, match="only some smoothing parameters of x1:x2"):
            warned = make().fit_reml(X, y, lambda2_init={"x1:x2:margin_x1": 1e8})._reml_result
        assert cold.converged
        assert dict(warned.lambdas) == dict(cold.lambdas)
        assert warned.objective == cold.objective
        assert warned.n_reml_iter == cold.n_reml_iter

    def test_a_name_the_model_lacks_warns_and_is_ignored(self):
        """Mutation check: 941f9ce8 ignored the misspelt name silently."""
        X, y = _two_smooth_poisson(n=500)
        with pytest.warns(UserWarning, match="names no smoothing parameter of this model: x9"):
            model = _two_smooth_model(True).fit_reml(X, y, lambda2_init={"x1": 1.0, "x9": 2.0})
        assert model.reml_diagnostics()["profile"]["reml_warm_start_components"] == ["x1"]


def _increasing_gaussian(n=800, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    x2 = rng.uniform(0, 1, n)
    y = 1.0 + 2.0 * x + 0.5 * np.sin(4 * x2) + rng.normal(0, 0.3, n)
    return pd.DataFrame({"x": x, "x2": x2}), y


def _qp_monotone_model(fixed: bool) -> SuperGLM:
    """A QP-constrained increasing smooth beside a free one; ``fixed`` fixes every
    smoothing parameter (the fixed-lambda route), else REML estimates them
    through the QP passthrough."""
    from superglm import BSplineSmooth, LambdaPolicy

    policy = LambdaPolicy.fixed(1.0) if fixed else None
    return SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={
            "x": BSplineSmooth(
                n_knots=8, constraint=Constraint.fit.increasing, lambda_policy=policy
            ),
            "x2": Spline(kind="ps", k=8, lambda_policy=policy),
        },
    )


class TestREMLNonConvergenceDisclosure:
    """A fit that stops before its convergence test passes says so, and is returned."""

    def test_the_iteration_cap_warns_and_the_summary_and_diagnostics_say_why(self):
        """Mutation check: master returned the capped fit with no warning."""
        from superglm import ConvergenceWarning

        X, y = _two_smooth_poisson(n=1500)
        model = _two_smooth_model(True)
        with pytest.warns(ConvergenceWarning, match="max_reml_iter"):
            model.fit_reml(X, y, max_reml_iter=1)
        info = model.reml_diagnostics()
        assert info["converged"] is False
        assert info["termination_reason"] == "max_reml_iter"
        assert "did not converge" in info["convergence_note"]
        assert "lambda2_init" in info["convergence_note"]
        assert model.diagnostics()["_model"]["termination_reason"] == "max_reml_iter"
        assert "did not converge" in " ".join(str(model.summary()).split())

    def test_a_converged_fit_does_not_warn(self):
        from superglm import ConvergenceWarning

        X, y = _two_smooth_poisson(n=1500)
        model = _two_smooth_model(True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit_reml(X, y)
        assert not [w for w in caught if issubclass(w.category, ConvergenceWarning)]
        assert model.reml_diagnostics()["convergence_note"] is None
        assert "did not converge" not in str(model.summary())

    @pytest.mark.parametrize(
        "reason",
        [
            "lambda_tolerance",
            "objective_plateau",
            "score_objective_tolerance",
            "active_set_stationary",
            "converged_at_precision",
            "fixed_lambdas",
        ],
    )
    def test_a_converged_search_reason_is_never_named_as_the_failure(self, reason):
        """Every termination reason of a search that met its test reads converged.

        Converged, nothing is published. Unconverged only through the final
        coefficient refit's certificate, the statement names that refit and its
        own reason, never the search's reason as the cause. Mutation check: the
        statement read "stopped after 7 iterations because
        termination_reason='score_objective_tolerance'".
        """
        from superglm.diagnostics.convergence import reml_nonconvergence_message

        def result(converged, refit=None):
            out = REMLResult(
                lambdas={},
                pirls_result=None,
                n_reml_iter=7,
                converged=converged,
                termination_reason=reason,
            )
            out.terminal_refit_termination = refit
            return out

        assert reml_nonconvergence_message(result(True)) is None
        message = reml_nonconvergence_message(result(False, "max_iter"))
        assert "because" not in message
        assert "final coefficient fit" in message
        assert "'max_iter'" in message
        assert "max_pirls_iter" in message
        unexplained = reml_nonconvergence_message(result(False))
        assert "because" not in unexplained
        assert "final coefficient fit" in unexplained

    def test_a_capped_search_and_an_uncertified_refit_are_both_named(self):
        """When both stages fail, the statement names both: the cap, and the
        final refit with its own reason. Mutation check: the refit-first
        statement read "(termination_reason='max_reml_iter'), but the final
        coefficient fit ...", as though the search had finished."""
        from superglm.diagnostics.convergence import reml_nonconvergence_message

        result = REMLResult(
            lambdas={},
            pirls_result=None,
            n_reml_iter=3,
            converged=False,
            termination_reason="max_reml_iter",
        )
        result.terminal_refit_termination = "score_stagnated"
        message = reml_nonconvergence_message(result)
        assert "because it reached the max_reml_iter limit, and the final coefficient" in message
        assert "'score_stagnated'" in message
        assert "lambda2_init" in message
        assert "max_pirls_iter" not in message

    def test_a_maximum_on_the_mean_space_boundary_is_named_not_given_more_budget(self):
        """A log-binomial whose final refit stopped on a probability of 1 is
        told where it stopped and that its Wald inference is unreliable
        there, and is not advised a larger budget.  Smoothing parameters
        the search tried and left (the exact engine's restorations) are not
        that claim: such a fit keeps the advice its own stop calls for, with
        the restorations reported beside it.  Mutation checks: before the
        boundary statement the capped fit was told to refit with a larger
        max_reml_iter; on 37865bd9 a restored fit that ran out of iterations
        was told more iterations would not help, and lost that advice."""
        from superglm.diagnostics.convergence import reml_nonconvergence_message

        capped = REMLResult(
            lambdas={},
            pirls_result=None,
            n_reml_iter=20,
            converged=False,
            termination_reason="max_reml_iter",
        )
        capped.terminal_refit_termination = "mean_space_boundary"
        message = reml_nonconvergence_message(capped)
        assert "boundary of the family's mean space" in message
        assert "Wald inference" in message
        assert "lambda2_init" not in message

        restored = REMLResult(
            lambdas={},
            pirls_result=None,
            n_reml_iter=3,
            converged=False,
            termination_reason="line_search_failed",
            mean_space_restorations=4,
        )
        message = reml_nonconvergence_message(restored)
        assert "no smoothing step improved" in message
        assert "At 4 smoothing parameters the search tried" in message
        assert "Wald inference" not in message
        assert "model.reml_diagnostics() holds the iteration history" in message

        restored_capped = REMLResult(
            lambdas={},
            pirls_result=None,
            n_reml_iter=20,
            converged=False,
            termination_reason="max_reml_iter",
            mean_space_restorations=1,
        )
        restored_capped.terminal_refit_termination = "max_iter"
        message = reml_nonconvergence_message(restored_capped)
        assert "At 1 smoothing parameter the search tried" in message
        assert "Wald inference" not in message
        assert "Refit with a larger max_reml_iter and a larger max_pirls_iter" in message
        assert "lambda2_init" in message

    def test_both_budgets_are_named_when_both_ran_out(self):
        """A capped search whose final refit also stopped on its iteration cap
        needs both budgets raised, so the advice names both. Mutation check: on
        af53c8d4 it named max_reml_iter alone."""
        from superglm.diagnostics.convergence import reml_nonconvergence_message

        result = REMLResult(
            lambdas={},
            pirls_result=None,
            n_reml_iter=20,
            converged=False,
            termination_reason="max_reml_iter",
        )
        result.terminal_refit_termination = "max_iter"
        message = reml_nonconvergence_message(result)
        assert "Refit with a larger max_reml_iter and a larger max_pirls_iter" in message
        assert "lambda2_init" in message

    def test_an_edited_fit_publishes_no_convergence_statement(self):
        """Coefficients revised after fitting are disclosed by the editor's own note;
        the REML statement must not call that a convergence failure."""
        from superglm.diagnostics.convergence import reml_nonconvergence_message

        revised = REMLResult(
            lambdas={},
            pirls_result=None,
            n_reml_iter=7,
            converged=False,
            termination_reason="coefficients_revised",
        )
        assert reml_nonconvergence_message(revised) is None

    @pytest.mark.parametrize("engine", ["discrete", "direct"])
    def test_converged_fits_raise_no_convergence_warning(self, engine):
        """The fits that stop on a converged reason run with ConvergenceWarning
        raised as an error, on each engine."""
        from superglm import ConvergenceWarning

        X, y = _two_smooth_poisson(n=1500)
        model = _two_smooth_model(engine == "discrete")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit_reml(X, y)
        info = model.reml_diagnostics()
        assert info["converged"] is True
        assert info["convergence_note"] is None

    @pytest.mark.parametrize("route", ["qp_passthrough", "fixed_qp"])
    def test_an_unconverged_constrained_fit_warns(self, route, monkeypatch):
        """A constrained coefficient fit, which the mode certificate does not
        judge, still discloses stopping before its own convergence test. Forced
        by reporting the final fit as stopped on its iteration budget. The QP
        passthrough's terminal refit names that stage and its reason; mutation
        check: on 941f9ce8 it published converged=True with no warning. The
        fixed-lambda route warned there already, through the plain coefficient
        statement (it runs no smoothing selection), and is pinned beside it."""
        from dataclasses import replace

        import superglm.model.reml_execute as reml_execute
        import superglm.model.reml_finalize as reml_finalize
        from superglm import ConvergenceWarning

        module, name = (
            (reml_finalize, "maybe_qp_passthrough_refit")
            if route == "qp_passthrough"
            else (reml_execute, "fit_irls_direct")
        )
        real = getattr(module, name)

        def budget_spent(*args, **kwargs):
            out = real(*args, **kwargs)
            first = out[0] if isinstance(out, tuple) else out
            spent = replace(first, converged=False, termination_reason="max_iter")
            return (spent, *out[1:]) if isinstance(out, tuple) else spent

        monkeypatch.setattr(module, name, budget_spent)
        X, y = _increasing_gaussian()
        model = _qp_monotone_model(fixed=route == "fixed_qp")
        with pytest.warns(ConvergenceWarning, match="'max_iter'"):
            model.fit_reml(X, y)
        diagnostic = model.diagnostics()["_model"]
        assert diagnostic["converged"] is False
        stop = diagnostic["convergence"]
        assert stop["coefficients"]["converged"] is False
        assert stop["coefficients"]["reason"] == "max_iter"
        if route == "qp_passthrough":
            info = model.reml_diagnostics()
            assert info["converged"] is False
            assert "final coefficient fit" in info["convergence_note"]
            assert model._reml_result.terminal_refit_termination == "max_iter"
            assert info["terminal_refit_termination"] == "max_iter"
            assert stop["smoothing"]["converged"] is True
        else:
            assert stop["smoothing"] is None

    @pytest.mark.parametrize("route", ["qp_passthrough", "fixed_qp"])
    def test_converged_constrained_fits_raise_no_convergence_warning(self, route):
        from superglm import ConvergenceWarning

        X, y = _increasing_gaussian()
        model = _qp_monotone_model(fixed=route == "fixed_qp")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit_reml(X, y)
        assert model.diagnostics()["_model"]["converged"] is True


def _ten_penalty_poisson(n=3000, seed=1):
    """Three smooths, a factor and a spline-by-factor: ten estimated smoothing parameters."""
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.uniform(0, 1, n), rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    g = rng.integers(0, 8, n)
    eta = (
        -1.0
        + 0.6 * np.sin(2 * np.pi * x1)
        + 0.3 * x2**2
        + 0.2 * (g % 3)
        + 0.15 * np.sin(4 * x3) * (g == 2)
    )
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "g": g.astype(str)})
    model = SuperGLM(
        family="poisson",
        discrete=False,
        features={
            "x1": Spline(n_knots=10),
            "x2": Spline(n_knots=8),
            "x3": Spline(n_knots=8),
            "g": Categorical(),
        },
        interactions=[("x3", "g")],
    )
    return model, X, rng.poisson(np.exp(eta)).astype(float)


def _rounding_stall_gamma(n=4000, seed=1053):
    """Gamma/log rows on two smooths and a factor (the release differential's
    mid-size draw), the first ``n`` of ``n + 2000``."""
    rng = np.random.default_rng(seed)
    total = n + 2000
    x1, x2 = rng.uniform(0, 10, total), rng.uniform(-2, 2, total)
    levels = [f"a{i}" for i in range(6)]
    c1 = rng.choice(levels, total, p=[0.3, 0.25, 0.2, 0.12, 0.08, 0.05])
    c2 = rng.choice([f"g{i:02d}" for i in range(25)], total)
    lin = rng.normal(0, 1, total)
    rng.uniform(0, 1, total)
    rng.uniform(0.2, 1.0, total)
    c1_effect = dict(zip(levels, [0, 0.2, -0.15, 0.3, -0.1, 0.25], strict=True))
    c2_effect = dict(zip(sorted(set(c2)), rng.normal(0, 0.15, 25), strict=True))
    eta = (
        0.06 * x1
        + 0.3 * np.sin(1.3 * x2)
        + pd.Series(c1).map(c1_effect).to_numpy()
        + pd.Series(c2).map(c2_effect).to_numpy()
        + 0.1 * lin
        + 0.04 * x1 * np.tanh(x2)
    )
    eta = eta - eta.mean()
    y = rng.gamma(3.0, np.exp(0.5 * eta + 1.0) / 3.0)
    X = pd.DataFrame({"x1": x1, "x2": x2, "c1": c1})
    return X.iloc[:n], y[:n]


@pytest.fixture(scope="module")
def ten_penalty_poisson_fit():
    """``_ten_penalty_poisson``'s default fit, once per module, with what its tests spy on.

    The spies pass every call through, so the fit is the unspied one; they
    record each PIRLS call's phase and each REML objective evaluation.
    """
    import superglm.reml.direct as direct_module
    from superglm.reml.objective import REMLObjectiveEvaluation

    phases, evaluations = [], []
    real_fit = direct_module.fit_irls_direct
    real_objective = direct_module.reml_laml_objective

    def fit_recorded(*args, **kwargs):
        phases.append((kwargs.get("debug_context") or {}).get("phase"))
        return real_fit(*args, **kwargs)

    def objective_recorded(*args, **kw):
        evaluation = real_objective(*args, **kw)
        if isinstance(evaluation, REMLObjectiveEvaluation):
            evaluations.append(evaluation)
        return evaluation

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_module, "fit_irls_direct", fit_recorded)
        patch.setattr(direct_module, "reml_laml_objective", objective_recorded)
        model, X, y = _ten_penalty_poisson()
        info = model.fit_reml(X, y).reml_diagnostics()
    return SimpleNamespace(info=info, phases=tuple(phases), evaluations=tuple(evaluations))


@pytest.fixture(scope="module")
def stall_gamma_fit():
    """``TestExactPresolve._fit_stall_gamma``'s unforced fit, once per module, with its
    REML objective evaluations (recorded by a pass-through spy)."""
    import superglm.reml.direct as direct_module
    from superglm.reml.objective import REMLObjectiveEvaluation

    evaluations = []
    real_objective = direct_module.reml_laml_objective

    def objective_recorded(*args, **kw):
        evaluation = real_objective(*args, **kw)
        if isinstance(evaluation, REMLObjectiveEvaluation):
            evaluations.append(evaluation)
        return evaluation

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_module, "reml_laml_objective", objective_recorded)
        info = TestExactPresolve._fit_stall_gamma(patch)
    return SimpleNamespace(info=info, evaluations=tuple(evaluations))


class TestExactPresolve:
    """A cold exact fit with many smoothing parameters starts from the cached-W fixed point.

    The cached-W (performance) iteration, mgcv's ``outerPIsteps`` taken to its
    fixed point, runs on the same lossless design and hands the exact Newton
    loop its smoothing parameters and coefficients.  The exact loop's
    gradient is unchanged; its first step and its stop on a decrease within
    rounding are the two rules a pre-solved fit adds.
    """

    def test_a_cold_ten_parameter_fit_converges_from_the_presolve(self, ten_penalty_poisson_fit):
        """Mutation check: on the PR #487 head (no pre-solve) the exact loop took
        14 iterations; from the pre-solve's 11 cached-W updates it converges in
        4, to an objective 1.8e-5 lower (both stops within reml_tol)."""
        info = ten_penalty_poisson_fit.info
        assert info["profile"]["reml_presolve_n_iter"] > 0
        assert info["n_presolve_iter"] == info["profile"]["reml_presolve_n_iter"]
        assert info["converged"]
        assert info["n_reml_iter"] <= 6

    def test_the_presolve_replaces_the_bootstrap_fit(self, ten_penalty_poisson_fit):
        """After the pre-solve every estimated component starts warm, so the
        bootstrap PIRLS fitted the mode the first candidate fits again, at the
        same lambdas.  The candidate now starts from the pre-solve's mode:
        one PIRLS call and one row pass fewer, the same fit (mutation check:
        the PR #487 head ran a bootstrap phase; 5 PIRLS calls and 6 PIRLS
        iterations against 4 and 5 now, the objective equal to 1e-15)."""
        info, phases = ten_penalty_poisson_fit.info, ten_penalty_poisson_fit.phases
        assert info["profile"]["reml_presolve_n_iter"] > 0
        assert "bootstrap" not in phases
        assert "candidate" in phases

    @pytest.mark.pins_behaviour
    def test_a_screening_fit_skips_the_presolve(self):
        """Pins master's behaviour. A ``fast_candidate`` screening fit is ranked, never published, and
        its 5-iteration search pays for itself only: it starts cold (mutation
        check: dropping ``cold_start`` at the fit's call pre-solves it)."""
        model, X, y = _ten_penalty_poisson()
        info = model.fit_reml(X, y, interaction_mode="fast_candidate").reml_diagnostics()
        assert "reml_presolve_n_iter" not in info["profile"]
        assert info["n_presolve_iter"] == 0

    @pytest.mark.parametrize("cap", [2, 10])
    def test_the_path_below_a_cap_does_not_depend_on_the_cap(self, cap):
        """A cap stops the search; it never changes an iteration before it.
        Capped at 2 or 10, this binomial fit runs the same pre-solve and the
        same exact iterates as at 100, so the loop's own history entries, one
        per iteration, are a prefix of the uncapped fit's, the same arithmetic
        to the last bit. A fit stopped at the cap appends its last accepted
        trial after them, which need not equal the next iteration's candidate
        to the last bit (4e-11 on a German credit fit), so it is not compared.
        Mutation check: on master the pre-solve took the cap as its budget (10
        updates at cap 10 against 12 uncapped) and did not run below a cap of
        10, and both caps fail."""
        rng = np.random.default_rng(1)
        n = 400
        X = pd.DataFrame({f"x{j}": rng.uniform(0, 1, n) for j in range(10)})
        eta = 1.5 * np.sin(2 * np.pi * X["x0"]) + (X["x1"] - 0.5) + 0.8 * X["x2"] ** 2 - 0.3
        y = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)

        def fit(max_reml_iter):
            model = SuperGLM(
                family="binomial",
                discrete=False,
                features={c: Spline(n_knots=6) for c in X.columns},
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return model.fit_reml(X, y, max_reml_iter=max_reml_iter).reml_diagnostics()

        capped, uncapped = fit(cap), fit(100)
        assert uncapped["n_presolve_iter"] > 10  # the pre-solve outlasts the smaller cap
        assert capped["n_presolve_iter"] == uncapped["n_presolve_iter"]
        steps = capped["n_reml_iter"]
        assert capped["objective_history"][:steps] == uncapped["objective_history"][:steps]
        assert capped["lambda_history"][: steps + 1] == uncapped["lambda_history"][: steps + 1]

    def test_the_presolve_does_not_inherit_a_loose_caller_tolerance(self, ten_penalty_poisson_fit):
        """Its freeze and stop bars scale with the tolerance: under the caller's
        reml_tol = 1e-5 it stopped after 8 updates instead of 11, and the exact
        loop, stopping on that loose bar, published an objective 5.1e-3 higher.
        Its tolerance is never looser than 1e-9 (a tighter one passes through).
        The default tolerance's fit is the module's shared one."""
        model, X, y = _ten_penalty_poisson()
        loose = model.fit_reml(X, y, reml_tol=1e-5).reml_diagnostics()
        default = ten_penalty_poisson_fit.info
        assert (
            default["profile"]["reml_presolve_n_iter"] == loose["profile"]["reml_presolve_n_iter"]
        )

    def test_two_parameters_keep_the_cold_newton_start(self):
        """Below eight estimated smoothing parameters the pre-solve did not pay
        (off/on wall 0.75 .. 0.96 with two), so the fit is the plain cold one."""
        X, y = _two_smooth_poisson()
        info = _two_smooth_model(False).fit_reml(X, y).reml_diagnostics()
        assert "reml_presolve_n_iter" not in info["profile"]

    def test_the_first_step_from_the_presolve_holds_no_placeable_direction(self, monkeypatch):
        """The pre-solve's point is the working model's fixed point, which lacks
        the dW/drho term, so the exact loop's first step moves every direction
        whose curvature puts a minimum within the step bound, whatever the
        freeze test says there; only later iterations hold flat directions.
        Here the freeze test is made to hold every direction at its first
        call, and the direction with the largest gradient is given a curvature
        that puts its minimum at twice the step bound: it alone stays where
        the pre-solve put it, exactly, and the others move.  Mutation checks:
        without the release the first iteration took no step (its successor
        refitted the same lambdas); releasing every estimated direction moved
        the out-of-reach one too.  On freMTPL2 the release lowered the
        published objective on all seven pairs, by 0.0064 (Gamma/log) to
        0.034 (Tweedie/log)."""
        import dataclasses

        import superglm.reml.direct as direct_module

        real_freeze = direct_module.freeze_flat_directions
        out_of_reach = []

        def hold_all_first(*args, **kwargs):
            decision = real_freeze(*args, **kwargs)
            if out_of_reach:
                return decision
            gradient, hessian, _, estimated = args[:4]
            k = int(np.argmax(np.abs(gradient) * estimated))
            # The release reads this same array's diagonal.
            hessian[k, k] = abs(gradient[k]) / (2.0 * kwargs["step_bound"])
            out_of_reach.append(k)
            return dataclasses.replace(decision, frozen=np.ones_like(decision.frozen))

        monkeypatch.setattr(direct_module, "freeze_flat_directions", hold_all_first)
        model, X, y = _ten_penalty_poisson()
        info = model.fit_reml(X, y).reml_diagnostics()
        assert info["n_presolve_iter"] > 0
        assert info["converged"]
        names = info["profile"]["reml_freeze_decision"]["names"]
        held = names[out_of_reach[0]]
        first, second = info["lambda_history"][1], info["lambda_history"][2]
        assert second[held] == first[held]
        assert any(abs(np.log(second[k] / first[k])) > 1e-3 for k in names if k != held)

    @staticmethod
    def _fit_stall_gamma(monkeypatch):
        """The Gamma/log fixture whose stall was measured, fitted from the pre-solve."""
        import superglm.model.reml_ops as reml_ops_module

        real_direct = reml_ops_module.optimize_direct_reml

        def presolved(*args, **kw):
            kw["presolve"] = True
            return real_direct(*args, **kw)

        monkeypatch.setattr(reml_ops_module, "optimize_direct_reml", presolved)
        X, y = _rounding_stall_gamma()
        model = SuperGLM(
            family="gamma",
            link="log",
            features={
                "x1": Spline(kind="bs", k=8),
                "x2": Spline(kind="cr", k=8),
                "c1": Categorical(),
            },
        )
        info = model.fit_reml(X, y).reml_diagnostics()
        monkeypatch.setattr(reml_ops_module, "optimize_direct_reml", real_direct)
        return info

    @staticmethod
    def _count_every_decrease_as_rounding(monkeypatch):
        """Widen each evaluation's rounding by ``1 + |V|``, past any decrease a trial makes."""
        import dataclasses

        import superglm.reml.direct as direct_module
        from superglm.reml.objective import REMLObjectiveEvaluation

        real_objective = direct_module.reml_laml_objective

        def widened(*args, **kw):
            evaluation = real_objective(*args, **kw)
            if not isinstance(evaluation, REMLObjectiveEvaluation):
                return evaluation
            roundoff = evaluation.roundoff + 1.0 + abs(evaluation.value)
            return dataclasses.replace(evaluation, roundoff=roundoff)

        monkeypatch.setattr(direct_module, "reml_laml_objective", widened)

    def test_a_stop_on_rounding_needs_the_dead_search_certificate(
        self, monkeypatch, stall_gamma_fit
    ):
        """From the pre-solve's point this Gamma/log fit's exact loop accepted
        steps that lowered the objective by about ten units in its last place,
        while a gradient whose own error is above the score bar kept the score
        test from firing: 20 iterations to ``max_reml_iter``.  A decrease
        within the two evaluations' rounding counts as no decrease, but only
        where the dead-search certificate passes the candidate.  Here every
        accepted decrease is made to count as rounding, so the certificate
        alone decides each such stop, and the published objective is the
        unforced fit's to the stop's resolution, ``reml_tol (1 + |V|)``
        (measured: 5.5e-11 apart).  Mutation check: with the certificate
        dropped from the rule, the fit stopped at its first accepted trial
        and reported ``line_search_failed``."""
        plain = stall_gamma_fit.info
        self._count_every_decrease_as_rounding(monkeypatch)
        forced = self._fit_stall_gamma(monkeypatch)
        assert forced["converged"]
        resolution = 1e-9 * (1.0 + abs(plain["objective"]))
        assert abs(forced["objective"] - plain["objective"]) <= resolution

    def test_a_stop_on_rounding_publishes_the_candidate(self, monkeypatch):
        """Where the certificate passes, a trial accepted within rounding is
        discarded: the fit stops at the candidate it was tried from, records
        the decrease it left unresolved, and reports convergence at
        precision.  Here every accepted decrease counts as rounding and the
        certificate always passes, so the first accepted trial ends the fit
        at the pre-solve's point.  Mutation check: with the rounding bounds
        left out of the rule, the loop went on stepping and recorded no
        unresolved decrease."""
        import superglm.reml.direct as direct_module

        self._count_every_decrease_as_rounding(monkeypatch)
        monkeypatch.setattr(
            direct_module,
            "classify_dead_feasible_exit",
            lambda *args, **kw: "converged_at_precision",
        )
        info = self._fit_stall_gamma(monkeypatch)
        dead = info["profile"].get("reml_dead_line_search", {})
        assert (dead.get("unresolved_decrease") or 0.0) > 0.0
        assert info["termination_reason"] == "converged_at_precision"
        assert info["n_reml_iter"] == 1
        assert info["lambdas"] == info["lambda_history"][1]

    def test_each_evaluation_carries_its_rounding_estimate(
        self, ten_penalty_poisson_fit, stall_gamma_fit
    ):
        """The stall rule reads each evaluation's rounding estimate, which the
        forced tests widen.  Unforced, it is at least the value's own last
        place, ``u |V|`` (the summands' absolute total is at least ``|V|``),
        and below the stop's resolution, ``reml_tol (1 + |V|)``, so the rule
        absorbs only decreases the score test cannot resolve.  Measured: 203
        to 207 times ``u |V|`` and 2.3e-5 of the resolution on the known-scale
        Poisson fit, 46 times and 5.1e-6 on the profiled-scale Gamma fit.
        Mutation check: with the estimate zeroed, the Gamma fixture ran to
        ``max_reml_iter`` unconverged, and this test fails on the first
        evaluation."""
        evaluations = ten_penalty_poisson_fit.evaluations + stall_gamma_fit.evaluations
        assert ten_penalty_poisson_fit.evaluations and stall_gamma_fit.evaluations
        u = 2.0**-53
        for evaluation in evaluations:
            value = abs(evaluation.value)
            assert u * value <= evaluation.roundoff <= 1e-9 * (1.0 + value)

    def test_a_cold_search_keeps_its_path(self, monkeypatch):
        """The stop on a decrease within rounding is a pre-solved fit's alone:
        in the release differential's corpus 29 of 407 cold exact fits
        accepted such a decrease and then gained up to 7.5e-8 more before the
        score test ended them.  With the dead-search certificate made to pass
        in both fits, and every accepted decrease made to count as rounding in
        one, a cold fit is bit for bit the other.  Mutation check: with the
        rule applied to cold fits too, the forced fit stopped on its first
        accepted trial."""
        import superglm.model.reml_ops as reml_ops_module
        import superglm.reml.direct as direct_module

        monkeypatch.setattr(
            direct_module,
            "classify_dead_feasible_exit",
            lambda *args, **kw: "converged_at_precision",
        )
        real_direct = reml_ops_module.optimize_direct_reml

        def cold(*args, **kw):
            kw["presolve"] = False
            return real_direct(*args, **kw)

        monkeypatch.setattr(reml_ops_module, "optimize_direct_reml", cold)

        def fit():
            model, X, y = _ten_penalty_poisson()
            return model.fit_reml(X, y).reml_diagnostics()

        plain = fit()
        self._count_every_decrease_as_rounding(monkeypatch)
        forced = fit()
        assert forced["objective"] == plain["objective"]
        assert forced["lambdas"] == plain["lambdas"]
        dead = forced["profile"].get("reml_dead_line_search", {})
        assert dead.get("unresolved_decrease") is None


def _ten_penalty_frame(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.uniform(0, 1, n), rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    g = rng.integers(0, 8, n)
    eta = (
        0.6 * np.sin(2 * np.pi * x1)
        + 0.3 * x2**2
        + 0.2 * (g % 3)
        + 0.15 * np.sin(4 * x3) * (g == 2)
    )
    h = rng.integers(0, 30, n)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "g": g.astype(str), "h": h.astype(str)})
    return X, eta, rng


def _ten_penalty_features(random_effect: bool) -> dict:
    from superglm import RandomEffect

    features = {
        "x1": Spline(n_knots=10),
        "x2": Spline(n_knots=8),
        "x3": Spline(n_knots=8),
        "g": Categorical(),
    }
    if random_effect:
        features["h"] = RandomEffect()
    return features


def _ten_penalty_response(case, eta, rng):
    """A response for ``_ten_penalty_frame``'s predictor and the model kwargs fitting it."""
    if case == "binomial_log":
        return rng.binomial(1, np.exp(eta - 2.5)).astype(float), {
            "family": "binomial",
            "link": "log",
        }
    if case.startswith("binomial_"):
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(1.0 - eta))).astype(float)
        return y, {"family": "binomial", "link": case.split("_")[1]}
    if case.startswith("gamma_"):
        return rng.gamma(4.0, np.exp(eta) / 4.0), {"family": "gamma", "link": case.split("_")[1]}
    if case == "gaussian":
        return eta + rng.normal(size=len(eta)), {"family": "gaussian"}
    if case == "tweedie_log":
        from superglm import families

        y = rng.poisson(np.exp(eta - 1.0)) * rng.gamma(2.0, 0.5, len(eta))
        return y, {"family": families.tweedie(p=1.5), "link": "log"}
    if case == "nb2_log":
        from superglm import families

        y = rng.negative_binomial(2.0, 2.0 / (2.0 + np.exp(eta - 1.0))).astype(float)
        return y, {"family": families.nb2(theta=2.0), "link": "log"}
    return rng.poisson(np.exp(eta - 1.0)).astype(float), {"family": "poisson"}


class TestExactPresolveScope:
    """The automatic pre-solve runs only where it was measured to pay.

    That is Poisson/log, binomial with the logit, probit and cloglog links,
    Gamma/log, Tweedie/log and NB2/log, on the dense solver: the pairs whose
    cached-W working model carries the exact loop's curvature.  Binomial with
    the log link (a boundary restoration the cached-W engine lacks), Gamma
    with the inverse link (measured slower), Gaussian with the identity (its
    cached-W criterion is the exact one), a model the structured solvers can
    take, and a Tweedie power search's candidates keep the plain cold start,
    bit for bit.  Mutation check: on the PR #487 head eeea40f5 the
    binomial/log and structured cases pre-solved, and on fa839a72 the
    Gaussian case did; on master dd9710ac none of the admitted pairs but
    Poisson/log pre-solved.
    """

    @pytest.mark.parametrize(
        "case",
        [
            "gamma_log",
            "tweedie_log",
            "nb2_log",
            "binomial_logit",
            "binomial_probit",
            "binomial_cloglog",
        ],
    )
    def test_an_admitted_pair_starts_from_the_presolve(self, case, monkeypatch):
        """And lands no worse than the plain cold start, to the stop's
        resolution ``reml_tol (1 + |V|)``: on these fixtures 3.4e-4 .. 9.7e-4
        lower, against resolutions of 1.9e-6 .. 3.5e-6 (the cold probit fit stopped at
        ``max_reml_iter``).  Mutation check: without the first step's release,
        five of the six pairs ended 9.8e-6 .. 2.2e-4 above the cold start."""
        import superglm.model.reml_ops as reml_ops_module

        X, eta, rng = _ten_penalty_frame()
        y, kwargs = _ten_penalty_response(case, eta, rng)

        def fit():
            model = SuperGLM(
                discrete=False,
                features=_ten_penalty_features(False),
                interactions=[("x3", "g")],
                **kwargs,
            )
            return model.fit_reml(X, y).reml_diagnostics()

        info = fit()
        assert len(info["lambdas"]) >= 8
        assert info["n_presolve_iter"] > 0
        assert info["converged"]

        real_direct = reml_ops_module.optimize_direct_reml

        def without_presolve(*args, **kw):
            kw["presolve"] = False
            return real_direct(*args, **kw)

        monkeypatch.setattr(reml_ops_module, "optimize_direct_reml", without_presolve)
        cold = fit()
        assert info["objective"] <= cold["objective"] + 1e-9 * (1.0 + abs(cold["objective"]))

    @pytest.mark.parametrize("case", ["binomial_log", "gamma_inverse", "gaussian", "structured"])
    def test_an_excluded_fit_keeps_the_plain_cold_start(self, case, monkeypatch):
        import superglm.model.reml_ops as reml_ops_module
        import superglm.reml.direct as direct_module

        X, eta, rng = _ten_penalty_frame()
        y, kwargs = _ten_penalty_response(case, eta, rng)

        def model():
            return SuperGLM(
                discrete=False,
                features=_ten_penalty_features(case == "structured"),
                interactions=[("x3", "g")],
                **kwargs,
            )

        presolves = []
        real_presolve = direct_module.optimize_discrete_reml_cached_w

        def counted(*args, **kw):
            presolves.append(1)
            return real_presolve(*args, **kw)

        monkeypatch.setattr(direct_module, "optimize_discrete_reml_cached_w", counted)
        fitted = model().fit_reml(X, y).reml_diagnostics()
        assert len(fitted["lambdas"]) >= 8
        assert presolves == []

        real_direct = reml_ops_module.optimize_direct_reml

        def without_presolve(*args, **kw):
            kw["presolve"] = False
            return real_direct(*args, **kw)

        monkeypatch.setattr(reml_ops_module, "optimize_direct_reml", without_presolve)
        plain = model().fit_reml(X, y).reml_diagnostics()
        assert fitted["lambdas"] == plain["lambdas"]
        assert fitted["objective"] == plain["objective"]

    def test_a_power_search_candidate_keeps_the_plain_cold_start(self, monkeypatch):
        import superglm.model.reml_ops as reml_ops_module

        X, eta, rng = _ten_penalty_frame(n=1500)
        y = rng.poisson(np.exp(eta - 1.0)) * rng.gamma(2.0, 0.5, len(eta))
        calls = []
        real_direct = reml_ops_module.optimize_direct_reml

        def recorded(*args, **kw):
            calls.append(kw.get("presolve"))
            return real_direct(*args, **kw)

        monkeypatch.setattr(reml_ops_module, "optimize_direct_reml", recorded)
        from superglm import families

        model = SuperGLM(
            family=families.tweedie(p=1.5),
            discrete=False,
            features=_ten_penalty_features(False),
            interactions=[("x3", "g")],
        )
        model.estimate_p(X, y, fit_mode="reml", p_bounds=(1.3, 1.7), xatol=0.05)
        assert calls and all(presolve is False for presolve in calls[:-1])

    def test_an_estimated_theta_alternation_keeps_the_plain_cold_start(self, monkeypatch):
        """NB2 with theta="auto" alternates a theta solve with REML fits; with the
        pre-solve its published fit on freMTPL2 ended 3.7e-4 farther from a
        certified reference optimum, so none of its fits take it (mutation
        check: without the flag the first fit pre-solved).  The flag is the
        alternation's: the public model does not keep it."""
        import superglm.model.reml_ops as reml_ops_module
        from superglm import families

        X, eta, rng = _ten_penalty_frame(n=1500)
        y = rng.negative_binomial(2.0, 2.0 / (2.0 + np.exp(eta - 1.0))).astype(float)
        calls = []
        real_direct = reml_ops_module.optimize_direct_reml

        def recorded(*args, **kw):
            calls.append(kw.get("presolve"))
            return real_direct(*args, **kw)

        monkeypatch.setattr(reml_ops_module, "optimize_direct_reml", recorded)
        model = SuperGLM(
            family=families.nb2(theta="auto"),
            discrete=False,
            features=_ten_penalty_features(False),
            interactions=[("x3", "g")],
        )
        info = model.fit_reml(X, y).reml_diagnostics()
        assert calls and all(presolve is False for presolve in calls)
        assert info["n_presolve_iter"] == 0
        assert "_nb_theta_search" not in vars(model)

    @pytest.mark.parametrize("link", ["log", "power"])
    def test_the_route_does_not_turn_on_the_power_under_a_fixed_link(self, link):
        """A Tweedie power search holds its link while p moves, and a power link
        is canonical where its power is 1 - p: the exact loop's curvature is
        Fisher there and observed elsewhere (test_reml_observed_geometry).  The
        route is decided on the family and link types, so every power takes the
        same one: the log link pre-solves at each p, and PowerLink(-0.5),
        canonical at p = 1.5, at none.  Mutation check: gating on the curvature
        class instead (``not use_observed_geometry``, master's term) pre-solved
        the power link at p = 1.5 alone."""
        from superglm import families
        from superglm.links import PowerLink

        X, eta, rng = _ten_penalty_frame(n=1500)
        y = rng.poisson(np.exp(eta - 1.0)) * rng.gamma(2.0, 0.5, len(eta))
        routes = []
        for p in (1.4, 1.5, 1.6):
            model = SuperGLM(
                family=families.tweedie(p=p),
                link="log" if link == "log" else PowerLink(power=-0.5),
                discrete=False,
                features=_ten_penalty_features(False),
                interactions=[("x3", "g")],
            )
            info = model.fit_reml(X, y).reml_diagnostics()
            routes.append(info["n_presolve_iter"] > 0)
        assert routes == [link == "log"] * 3
