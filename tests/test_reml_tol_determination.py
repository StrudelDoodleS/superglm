"""The published REML fit must be lambda-determined; searches may run looser.

Wood's compound stopping criterion accepts when the projected gradient and the
objective change both fall below ``reml_tol * (1 + |objective|)``. That bar
scales with the magnitude of the REML objective -- which grows with the data --
while the gradient along a flat log-lambda direction does not. At the
historical default of 1e-6 a fit can stop with ``converged=True`` while the
smoothing parameter, and with it every published standard error, is still
moving: on the fixture below the worst coefficient SE shifts by ~92% between
the default fit and a tight one, with predictions essentially unchanged.

The Newton engines (exact and discrete cached-W) use the compound bar and get
a tight default. Power
search candidate fits only rank powers (their objective is determined to ~1e-8
even at the loose bar), so they keep the loose tolerance explicitly and the
publication refit repays determination once.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from superglm import Spline, SuperGLM, families
from superglm.model import state_ops

from ._tweedie_profile_fixtures import flat_lambda_fixture as _flat_lambda_fixture
from ._tweedie_profile_fixtures import search_fixture as _small_search_fixture


def _standard_errors(model: SuperGLM) -> np.ndarray:
    cov = state_ops.coef_covariance(model)
    cov = cov[0] if isinstance(cov, tuple) else cov
    return np.sqrt(np.clip(np.diag(np.asarray(cov, dtype=float)), 0.0, None))


def _spy_optimizer_tols(monkeypatch) -> list[float]:
    """Record the reml_tol every Newton-engine invocation actually receives."""
    from superglm.model import reml_ops

    real = reml_ops.optimize_direct_reml
    seen: list[float] = []

    def wrapper(*args, **kwargs):
        seen.append(float(kwargs["reml_tol"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(reml_ops, "optimize_direct_reml", wrapper)
    return seen


def _replace_dc(instance, **changes):
    from dataclasses import replace

    return replace(instance, **changes)


class TestPublishedFitDetermination:
    def test_default_fit_publishes_determined_standard_errors(self):
        """A converged default fit's SEs must match a tight fit's to <0.5%.

        At reml_tol=1e-6 this fixture publishes a worst-coefficient SE 92%
        away from the tight answer, converged=True. The default must sit past
        the determination elbow (1e-9 measures 0.011% here).
        """
        frame, y, weights, offset, features = _flat_lambda_fixture()

        default_fit = SuperGLM(family=families.tweedie(p=1.5), features=features)
        default_fit.fit_reml(frame, y, sample_weight=weights, offset=offset)
        tight = SuperGLM(family=families.tweedie(p=1.5), features=features)
        tight.fit_reml(
            frame,
            y,
            sample_weight=weights,
            offset=offset,
            reml_tol=1e-11,
        )

        assert default_fit._reml_result.converged
        assert tight._reml_result.converged
        se_default = _standard_errors(default_fit)
        se_tight = _standard_errors(tight)
        worst = float(np.max(np.abs(se_default - se_tight) / np.maximum(se_tight, 1e-300)))
        assert worst < 5e-3


class TestEngineScopedTolerance:
    def test_resolver_maps_the_sentinel_to_the_newton_default(self):
        from superglm.model.reml_execute import NEWTON_REML_TOL_DEFAULT, resolve_reml_tol

        assert NEWTON_REML_TOL_DEFAULT == 1e-9
        assert resolve_reml_tol(None) == NEWTON_REML_TOL_DEFAULT
        assert resolve_reml_tol(2.5e-7) == 2.5e-7

    def test_newton_engine_receives_the_tight_default(self, monkeypatch):
        seen = _spy_optimizer_tols(monkeypatch)
        frame, y, features = _small_search_fixture()

        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        model.fit_reml(frame, y)

        assert seen == [1e-9]

    def test_discrete_engine_floors_explicit_tolerances_at_1e_12(self):
        """The discrete engine clamps reml_tol at 1e-12 (disclosed in the
        docstring); pinned here on the real backend, not a wrapper spy."""
        from superglm import Spline as _Spline

        rng = np.random.default_rng(5)
        n = 1_500
        frame = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 1, n)})
        eta = 0.4 * np.sin(5.0 * frame["x1"].to_numpy()) + 0.2 * frame["x2"].to_numpy()
        y = rng.poisson(np.exp(eta)).astype(float)

        def fit(tol):
            model = SuperGLM(
                family="poisson",
                selection_penalty=0,
                discrete=True,
                n_bins=32,
                features={
                    "x1": _Spline(kind="cr", n_knots=6),
                    "x2": _Spline(kind="cr", n_knots=6),
                },
            )
            model.fit_reml(frame, y, reml_tol=tol)
            return model._reml_result

        floored = fit(1e-15)
        at_floor = fit(1e-12)

        assert floored.n_reml_iter == at_floor.n_reml_iter
        assert floored.lambdas == at_floor.lambdas

    def test_an_explicit_tolerance_is_honored_verbatim(self, monkeypatch):
        seen = _spy_optimizer_tols(monkeypatch)
        frame, y, features = _small_search_fixture()

        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        model.fit_reml(frame, y, reml_tol=2.5e-7)

        assert seen == [2.5e-7]


class TestCandidateGradePaths:
    """Every candidate-grade fit runs at the search tolerance, not the default.

    interaction_mode='fast_candidate' caps outer iterations at 5 and exists to
    rank interaction candidates; under that cap the tight publication default
    cannot buy determination -- it only burns an extra Newton iteration and
    flips converged flags in screening logs.
    """

    @staticmethod
    def _interaction_fixture(n: int = 800, seed: int = 3):
        rng = np.random.default_rng(seed)
        frame = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 1, n)})
        eta = 0.3 * np.sin(6.0 * frame["x1"].to_numpy()) + 0.2 * frame["x2"].to_numpy()
        y = rng.poisson(np.exp(eta)).astype(float)
        return frame, y

    def test_fast_candidate_screening_runs_at_search_tolerance(self, monkeypatch):
        from superglm import Spline as _Spline

        seen = _spy_optimizer_tols(monkeypatch)
        frame, y = self._interaction_fixture()
        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={"x1": _Spline(kind="cr", n_knots=6), "x2": _Spline(kind="cr", n_knots=6)},
            interactions=[("x1", "x2")],
        )
        model.fit_reml(frame, y, interaction_mode="fast_candidate")

        assert seen == [1e-6]

    def test_fast_candidate_honors_an_explicit_tolerance(self, monkeypatch):
        from superglm import Spline as _Spline

        seen = _spy_optimizer_tols(monkeypatch)
        frame, y = self._interaction_fixture()
        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={"x1": _Spline(kind="cr", n_knots=6), "x2": _Spline(kind="cr", n_knots=6)},
            interactions=[("x1", "x2")],
        )
        model.fit_reml(frame, y, interaction_mode="fast_candidate", reml_tol=3e-8)

        assert seen == [3e-8]


class TestEngineSeamSentinels:
    """Every model-bound engine wrapper resolves the sentinel for the engine
    it actually forwards to.

    It forwards to an engine whose loop would TypeError on a verbatim None
    (direct.py floats the tolerance), so the wrapper owns the resolution.
    ``model_optimize_direct_reml`` is injected into ``optimize_reml_best``,
    which is how production fits reach it.
    """

    @staticmethod
    def _seam_model():
        import types

        return types.SimpleNamespace(
            _dm="DM0",
            _distribution=None,
            _link=None,
            _groups=[],
            _active_set=None,
            _discrete=False,
        )

    def test_direct_seam_resolves_the_newton_default(self, monkeypatch):
        from superglm.model import reml_ops

        captured: list[float] = []

        def fake_optimize(*args, **kwargs):
            captured.append(kwargs["reml_tol"])
            return "RESULT"

        monkeypatch.setattr(reml_ops, "optimize_direct_reml", fake_optimize)
        for reml_tol in (None, 3e-7):
            reml_ops.model_optimize_direct_reml(
                self._seam_model(),
                None,
                None,
                None,
                [],
                {},
                {},
                max_reml_iter=1,
                reml_tol=reml_tol,
                verbose=False,
            )
        assert captured == [1e-9, 3e-7]


class TestPublicationDispersion:
    def test_discrete_publication_describes_the_public_mean(self, subtests):
        """On a binned model the internal design's mean is an approximation;
        the published dispersion must be profiled at the mean callers get
        from predict(), not at the binned matvec. One published fit, one
        mean: the summary statistics must be computed at that same public
        mean, not left as a hybrid of public-mean phi inside binned-mean
        likelihood/deviance. Both are claims about one search."""
        from superglm import Spline as _Spline
        from superglm.model.fit_ops import _compute_fit_stats, _compute_null_mu
        from superglm.profiling.tweedie import profile_phi_at

        rng = np.random.default_rng(11)
        # 1500 rows keep the binned and public means ~1e-2 apart, and the
        # dispersion profiled at each ~5e-5 apart: far above either claim's
        # resolution (measured 2026-09-23).
        n = 1_500
        frame = pd.DataFrame({"x1": rng.uniform(0.0, 1.0, n), "x2": rng.uniform(0.0, 1.0, n)})
        eta = 0.4 * np.sin(4.0 * frame["x1"].to_numpy()) + 0.3 * frame["x2"].to_numpy() - 0.6
        y = np.where(rng.random(n) < 0.5, 0.0, rng.gamma(1.4, np.exp(eta) * 3.0, n))

        model = SuperGLM(
            family=families.tweedie(p=1.5),
            selection_penalty=0,
            discrete=True,
            n_bins=64,
            features={"x1": _Spline(kind="cr", n_knots=8), "x2": _Spline(kind="cr", n_knots=8)},
        )
        result = model.estimate_p(frame, y, fit_mode="reml")
        mu = np.asarray(model.predict(frame), dtype=float)
        y_arr = np.asarray(y, dtype=float)
        ones = np.ones(n)

        with subtests.test("the published phi is profiled at the public mean"):
            oracle = profile_phi_at(y_arr, mu, ones, float(result.p_hat))
            assert float(result.phi_hat) == pytest.approx(float(oracle.phi), rel=1e-8)

        with subtests.test("the published statistics describe the public mean"):
            null_mu = _compute_null_mu(
                y_arr, ones, None, model._distribution, model._link, weight_semantics="prior"
            )
            oracle = _compute_fit_stats(
                y_arr,
                mu,
                ones,
                None,
                model._distribution,
                model._link,
                float(result.phi_hat),
                null_mu=null_mu,
                weight_semantics="prior",
            )

            np.testing.assert_allclose(model._fit_mu, mu, rtol=0, atol=0)
            assert model._fit_stats.log_likelihood == pytest.approx(
                oracle.log_likelihood, rel=1e-12
            )
            assert model._fit_stats.pearson_chi2 == pytest.approx(oracle.pearson_chi2, rel=1e-12)
            assert model._fit_stats.explained_deviance == pytest.approx(
                oracle.explained_deviance, rel=1e-12
            )

    def test_the_coupled_publication_runs_tight_and_owns_its_dispersion_story(self, subtests):
        """One coupled search, then every claim about what it published.

        The search is the expensive part and is identical for every claim, so
        it runs once. Each scenario below re-profiles a private deep copy of
        the published (model, result) under its own monkeypatch, so no
        scenario's mutations reach the next.
        """
        with pytest.MonkeyPatch.context() as mp:
            seen = _spy_optimizer_tols(mp)
            frame, y, features = _small_search_fixture()
            model = SuperGLM(family=families.tweedie(p=1.5), features=features)
            result = model.estimate_p(frame, y, fit_mode="reml")

        with subtests.test("coupled candidates run loose and the publication runs tight"):
            # Candidate fits rank powers; only the published refit pays for
            # determination. Every optimizer call before the last must carry
            # the loose search tolerance, and the last -- the publication fit
            # at p_hat -- the tight default.
            assert len(seen) >= 3
            assert set(seen[:-1]) == {1e-6}
            assert seen[-1] == 1e-9

        with subtests.test("the aggregate judges the publication refit, not the candidate"):
            # Candidates run at the loose search bar and the publication runs
            # tight, so the two can disagree on exactly the flat-lambda designs
            # the tolerance split was built for; the candidate's green flags
            # must not mask a stalled publication.
            from superglm.model import profile_ops

            published, searched = copy.deepcopy((model, result))
            assert searched.converged
            published._reml_result = _replace_dc(published._reml_result, converged=False)
            profile_ops._install_tweedie_profile(
                published, X=frame, y=y, offset=None, result=searched
            )
            assert searched.converged is False

    def test_a_decoupled_publication_reports_its_reml_convergence(self):
        """A decoupled run's search is ML, but it publishes a REML fit: the
        published convergence must describe that fit, not the ML candidates."""
        frame, y, features = _small_search_fixture()
        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        result = model.estimate_p(frame, y, fit_mode="reml", search_fit_mode="fit")

        assert result.fit_mode == "fit_reml"
        assert model._reml_result is not None and model._reml_result.converged
        assert result.converged is True

    def test_coupled_publication_profiles_phi_against_the_published_fit(self):
        """The published likelihood scale must describe the published fit, not the candidate.

        Candidates run at the search tolerance; the publication refit runs
        tight. Carrying the candidate's phi onto the tight refit puts every
        published density at the wrong fit's scale: a relative phi gap of
        2.1e-6 on this fixture, 200x what the assertion resolves (measured
        2026-09-23). Weights and an offset keep the re-profile's weighted,
        offset mean in play.
        """
        from superglm.profiling.tweedie import profile_phi_at

        frame, y, features = _small_search_fixture()
        rng = np.random.default_rng(12)
        weights = rng.uniform(0.2, 1.0, len(y))
        offset = np.log(rng.choice([0.5, 1.0, 2.0], len(y)))
        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        result = model.estimate_p(frame, y, sample_weight=weights, offset=offset, fit_mode="reml")

        mu = np.asarray(model.predict(frame, offset=offset), dtype=float)
        oracle = profile_phi_at(np.asarray(y, dtype=float), mu, weights, float(result.p_hat))
        searched_phi = result.evaluations.set_index("p").loc[result.p_hat, "phi"]

        assert float(result.phi_hat) == pytest.approx(float(oracle.phi), rel=1e-12)
        assert float(result.phi_hat) != float(searched_phi)
        # The searched objective's value survives for the CI and the plots,
        # and the published nll refers to the published dispersion.
        assert np.isfinite(result.search_nll)
        assert result.nll == pytest.approx(oracle.criterion / len(y), rel=1e-12)
        assert model.result.phi_likelihood == pytest.approx(float(result.phi_hat), rel=1e-12)


class TestSearchPublishSplit:
    def test_decoupled_publication_is_the_only_reml_fit_and_is_tight(self, monkeypatch):
        seen = _spy_optimizer_tols(monkeypatch)
        frame, y, features = _small_search_fixture()

        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        model.estimate_p(frame, y, fit_mode="reml", search_fit_mode="fit")

        assert seen == [1e-9]


class TestCertificationBar:
    def test_the_bar_moves_with_the_reml_tolerance_and_nothing_else(self):
        """The certificate's bar is what the REML stop needs (one-engine design §3.8).

        ``REML_TOL_BAR_RATIO * reml_tol`` (the forcing-term scaling of an inexact
        Newton method): a caller who asks the outer iteration for more asks
        PIRLS for proportionally more, and the tensor endgame below at
        ``reml_tol=1e-11`` needs it (with a fixed bar its line search failed).
        ``pirls_tol`` does not move it: a point that certified as a candidate
        cannot fail publication because the caller tightened ``pirls_tol``.
        The observed-geometry reading is the bar at the default tolerance.
        """
        import inspect

        from superglm.reml.observed_geometry import observed_mode_certification_bar
        from superglm.solvers.mode_score import (
            MODE_CERTIFICATION_BAR,
            REML_TOL_BAR_RATIO,
            mode_certification_bar,
        )

        assert mode_certification_bar(1e-9) == REML_TOL_BAR_RATIO * 1e-9
        assert mode_certification_bar(1e-11) == REML_TOL_BAR_RATIO * 1e-11
        assert mode_certification_bar() == MODE_CERTIFICATION_BAR
        assert observed_mode_certification_bar() == MODE_CERTIFICATION_BAR
        assert not inspect.signature(observed_mode_certification_bar).parameters
        # never below what float64 can express, never looser than a candidate fit's
        assert mode_certification_bar(1e-20) == 100.0 * np.finfo(float).eps
        assert mode_certification_bar(1.0) == mode_certification_bar(1e-6)


class TestFreezeDiagnostics:
    @pytest.mark.pins_behaviour
    def test_the_profile_records_the_last_freeze_decision(self):
        """The active-set freeze is the mechanism that separates informative
        directions from inferentially flat ones; calibrating its bar needs
        the per-direction gradient and curvature it judged, recorded on the
        profile the way the resolved tolerance already is."""
        frame, y, features = _small_search_fixture()
        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        model.fit_reml(frame, y)

        profile = model._reml_profile
        freeze = profile["reml_freeze_decision"]
        assert set(freeze) == {
            "names",
            "proj_grad",
            "hess_diag",
            "row_curvature",
            "penalty_rank",
            "normalized_curvature",
            "curvature_bar",
            "score_scale",
            "estimated",
            "frozen",
            "shoulder",
            "proj_grad_signed",
        }
        assert len(freeze["names"]) == len(freeze["proj_grad"]) == len(freeze["hess_diag"])
        assert [abs(v) for v in freeze["proj_grad_signed"]] == freeze["proj_grad"]
        assert len(freeze["frozen"]) == len(freeze["names"])
        assert len(freeze["row_curvature"]) == len(freeze["penalty_rank"]) == len(freeze["names"])
        assert len(freeze["normalized_curvature"]) == len(freeze["names"])
        assert float(freeze["score_scale"]) > 0.0
        assert float(freeze["curvature_bar"]) > 0.0
        assert all(np.isfinite(v) for v in freeze["proj_grad"])
        # The audit reconstructs the verdict from the recorded quantities:
        # fixed directions freeze definitionally; estimated ones by the
        # judged symmetric per-dimension curvature against the bar and the
        # gradient against scale, unless they read as a concave shoulder,
        # which needs a positive signed gradient and negative curvature.
        for g, signed, hess_ii, norm, est, fz, sh in zip(
            freeze["proj_grad"],
            freeze["proj_grad_signed"],
            freeze["hess_diag"],
            freeze["normalized_curvature"],
            freeze["estimated"],
            freeze["frozen"],
            freeze["shoulder"],
        ):
            gradient_flat = g < 1e-4
            curvature_flat = norm < float(freeze["curvature_bar"])
            assert fz == ((not est) or (gradient_flat and curvature_flat and not sh))
            assert not sh or (signed > 0.0 and hess_ii < 0.0)


class TestFreezeRevalidation:
    @pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
    def test_the_tolerance_exit_revalidates_a_live_masked_gradient(self, discrete):
        """benign_3k's frozen x2 keeps a raw gradient far above the default
        reml_tol*scale, so the accepting iteration cannot trust the stale
        mask blindly: a coupled partner's update can re-activate a masked
        direction through its CURVATURE, which the mask's gradient arm
        cannot see. The engine recomputes the freeze decision against the
        current Hessian before accepting, records that it did, and stops
        only because the mask survives -- with the calibrated behavior
        unchanged.  Both engines pass their stop mask to ``revalidate_stop``;
        mutation check: passing ``None`` from either engine accepts the stop
        unrevalidated, and the record below is never written."""
        rng = np.random.default_rng(5)
        n = 3_000
        frame = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 1, n)})
        eta = 0.4 * np.sin(5.0 * frame["x1"].to_numpy()) + 0.2 * frame["x2"].to_numpy()
        y = rng.poisson(np.exp(eta)).astype(float)
        model = SuperGLM(
            family="poisson",
            discrete=discrete,
            features={
                "x1": Spline(kind="cr", n_knots=8),
                "x2": Spline(kind="cr", n_knots=8),
            },
        )
        model.fit_reml(frame, y, max_reml_iter=200)

        r = model._reml_result
        assert r.converged
        assert model._reml_profile.get("reml_freeze_revalidated") is True
        assert int(r.n_reml_iter) <= 12
        # 0.0809 over x; the penalty is measured in knot intervals of about 1/9.
        assert float(r.lambdas["x1"]) == pytest.approx(58.9, rel=0.05)

    @pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
    def test_the_published_record_is_the_revalidation_itself(self, monkeypatch, discrete):
        """The revalidation is the last freeze decision made -- the one
        that authorized score_objective_tolerance -- so the published
        record must carry ITS quantities, not iteration k-1's."""
        import superglm.reml.direct as direct_module
        import superglm.reml.discrete as discrete_module

        engine = discrete_module if discrete else direct_module
        captured = []
        real = engine.freeze_flat_directions

        def spy(*args, **kwargs):
            decision = real(*args, **kwargs)
            captured.append(decision)
            return decision

        monkeypatch.setattr(engine, "freeze_flat_directions", spy)
        rng = np.random.default_rng(5)
        n = 3_000
        frame = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 1, n)})
        eta = 0.4 * np.sin(5.0 * frame["x1"].to_numpy()) + 0.2 * frame["x2"].to_numpy()
        y = rng.poisson(np.exp(eta)).astype(float)
        model = SuperGLM(
            family="poisson",
            discrete=discrete,
            features={
                "x1": Spline(kind="cr", n_knots=8),
                "x2": Spline(kind="cr", n_knots=8),
            },
        )
        model.fit_reml(frame, y, max_reml_iter=200)

        assert model._reml_profile.get("reml_freeze_revalidated") is True
        freeze = model._reml_profile["reml_freeze_decision"]
        last = captured[-1]
        np.testing.assert_array_equal(freeze["frozen"], [bool(v) for v in last.frozen])
        np.testing.assert_array_equal(
            freeze["normalized_curvature"], [float(v) for v in last.normalized_curvature]
        )
        assert float(freeze["curvature_bar"]) == float(last.curvature_bar)

    @pytest.mark.pins_behaviour
    def test_an_all_null_discrete_fit_settles_before_the_stationary_exit(self):
        """Pin objective stability at the all-null stop across different proposals."""
        rng = np.random.default_rng(21)
        n = 2_000
        frame = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 1, n)})
        y = rng.poisson(1.4, n).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            discrete=True,
            n_bins=32,
            features={
                "x1": Spline(kind="cr", n_knots=8),
                "x2": Spline(kind="cr", n_knots=8),
            },
        )
        model.fit_reml(frame, y)

        r = model._reml_result
        assert r.converged
        assert str(r.termination_reason) == "score_objective_tolerance"
        previous, current = r.objective_history[r.n_reml_iter - 2 : r.n_reml_iter]
        assert abs(previous - current) < 1e-9 * (1.0 + abs(current))

    @pytest.mark.pins_behaviour
    def test_the_exact_stationary_exit_requires_a_stationary_mode(self):
        """The Fisher path admits a PIRLS-exhausted candidate, so the
        all-frozen exit could publish converged=True from a nonstationary
        beta. The gate requires a converged current mode with a stable
        objective. Pin the certified coefficient mode and the fitted curve
        under a one-iteration PIRLS budget. On an all-null tail several large
        lambdas give the same curve to the requested precision."""
        rng = np.random.default_rng(21)
        n = 1_500
        frame = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 1, n)})
        y = rng.poisson(1.4, n).astype(float)

        def fit(**kwargs):
            model = SuperGLM(
                family="poisson",
                features={
                    "x1": Spline(kind="cr", n_knots=8),
                    "x2": Spline(kind="cr", n_knots=8),
                },
                **kwargs,
            )
            model.fit_reml(frame, y)
            return model

        limited = fit(max_iter=1)
        full = fit()
        exhausted = limited._reml_result
        reference = full._reml_result

        assert exhausted.converged and reference.converged
        # The gate defers the stationary exit until the mode is honest;
        # here the settle hands the exit to the compound criterion.
        assert str(exhausted.termination_reason) in {
            "score_objective_tolerance",
            "active_set_stationary",
        }
        assert exhausted.pirls_result.converged
        # Two held tails each contribute at most 1e-4 to the local score.
        assert abs(exhausted.objective - reference.objective) < 2e-4
        np.testing.assert_allclose(limited.predict(frame), full.predict(frame), rtol=1e-4)

    def test_the_compound_exit_requires_a_certified_candidate_mode(self):
        """A loose reml_tol accepts only at a certified candidate mode.

        Under the deviance stop, max_pirls_iter=1 with pirls_tol below the
        achievable floor left every candidate uncertified, and the gate
        deferred the compound exit to a warm-started settle.  Every Fisher
        REML PIRLS now stops on the certificate's centred score (one-engine
        design §3.8), which pirls_tol does not move: here one Newton step
        certifies the late candidates, so the accept is a certified one and
        the published lambdas sit within the precision reml_tol=1e-5 asks
        for.  At a stationary accept the gradient is within ``tol (1 + |V|)``
        of zero, so ``rho`` is within that over the criterion's curvature of
        the optimum (the terminal freeze decision's ``hess_diag``); the
        reference fit adds its own, tighter share."""
        rng = np.random.default_rng(9)
        n = 2_000
        frame = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 1, n)})
        eta = (
            0.3
            + 0.8 * np.sin(4.0 * frame["x1"].to_numpy())
            + 0.5 * (frame["x2"].to_numpy() - 0.5) ** 2
        )
        y = rng.poisson(np.exp(eta)).astype(float)

        def fit(**kwargs):
            model = SuperGLM(
                family="poisson",
                features={
                    "x1": Spline(kind="cr", n_knots=8),
                    "x2": Spline(kind="cr", n_knots=8),
                },
            )
            model.fit_reml(frame, y, **kwargs)
            return model._reml_result

        reference = fit()
        starved_model = SuperGLM(
            family="poisson",
            features={
                "x1": Spline(kind="cr", n_knots=8),
                "x2": Spline(kind="cr", n_knots=8),
            },
        )
        starved_model.fit_reml(frame, y, reml_tol=1e-5, max_pirls_iter=1, pirls_tol=1e-15)
        starved = starved_model._reml_result

        assert starved.converged and reference.converged
        assert str(starved.termination_reason) == "score_objective_tolerance"
        decision = starved_model._reml_profile["reml_freeze_decision"]
        for position, name in enumerate(decision["names"]):
            bound = 2.0 * 1e-5 * decision["score_scale"] / decision["hess_diag"][position]
            gap = abs(np.log(starved.lambdas[name]) - np.log(reference.lambdas[name]))
            assert gap <= bound, (name, gap, bound)

    def test_a_mixed_policy_fit_records_the_estimated_status(self):
        """A fixed direction freezes definitionally: its recorded gradient
        is projected to zero while its coupled curvature can exceed the
        bar, so without the estimated flag the published quantities imply
        it should be active. The record carries the flag and the audit
        reconstructs the verdict."""
        from superglm import LambdaPolicy

        rng = np.random.default_rng(9)
        n = 500
        frame = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 1, n)})
        eta = 0.3 + 0.6 * frame["x1"].to_numpy() + 0.4 * np.sin(4.0 * frame["x2"].to_numpy())
        y = rng.poisson(np.exp(eta)).astype(float)
        model = SuperGLM(
            family="poisson",
            features={
                "x1": Spline(
                    kind="cr", n_knots=6, lambda_policy=LambdaPolicy(mode="fixed", value=1.5)
                ),
                "x2": Spline(kind="cr", n_knots=6),
            },
        )
        model.fit_reml(frame, y)

        freeze = model._reml_profile["reml_freeze_decision"]
        status = dict(zip(freeze["names"], zip(freeze["estimated"], freeze["frozen"])))
        # The fixed policy attaches to the spline's wiggle component.
        assert status["x1:wiggle"] == (False, True)
        assert status["x2"][0] is True


class TestAllFixedLambdaDiagnostics:
    """An all-fixed fit exits before the Newton machinery, but the public
    contract promises the freeze decision on the profile: fixed lambdas
    freeze definitionally (the projection zeroes their scores), and the
    record must exist for that path too."""

    @pytest.mark.parametrize("discrete", [False, True])
    def test_all_fixed_lambdas_still_record_the_freeze_decision(self, discrete):
        from superglm import LambdaPolicy

        rng = np.random.default_rng(9)
        n = 400
        frame = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n)})
        y = rng.poisson(np.exp(0.3 + 0.8 * frame["x"].to_numpy())).astype(float)
        kwargs = {"discrete": True, "n_bins": 32, "selection_penalty": 0} if discrete else {}
        model = SuperGLM(
            family="poisson",
            features={
                "x": Spline(
                    kind="cr", n_knots=6, lambda_policy=LambdaPolicy(mode="fixed", value=1.5)
                )
            },
            **kwargs,
        )
        model.fit_reml(frame, y)

        assert model._reml_result.termination_reason == "fixed_lambdas"
        freeze = model._reml_profile["reml_freeze_decision"]
        assert set(freeze) == {
            "names",
            "proj_grad",
            "hess_diag",
            "row_curvature",
            "penalty_rank",
            "normalized_curvature",
            "curvature_bar",
            "score_scale",
            "estimated",
            "frozen",
            "shoulder",
            "proj_grad_signed",
        }
        assert freeze["frozen"] == [True] * len(freeze["names"])
        assert float(freeze["score_scale"]) > 0.0


class TestFlatDirectionFloor:
    """The freeze bar classifies geometry, not precision.

    freeze_tol = 0.1 * reml_tol coupled "is this direction informative"
    (a property of the curvature) to "how precisely locate the optimum".
    Tightening the default to 1e-9 dragged the bar to 1e-10 and un-froze
    the inferentially flat directions the historical 1e-6 default froze at
    1e-7 -- which then march geometrically toward the lambda cap, paying
    8-15 extra iterations, publishing platform-dependent lambda values, and
    exhausting the line search at tight tolerances. Measured separation at
    the endgame: null directions |H_ii|/scale <= 3.3e-9, the tightest
    informative direction 1.5e-6 -- three orders of magnitude around the
    1e-7 floor.
    """

    def test_null_directions_freeze_at_the_default_tolerance(self):
        """benign_3k's x2 smooth is inferentially null (max SE identical at
        every tolerance); it must freeze instead of marching to the cap."""
        rng = np.random.default_rng(5)
        n = 3_000
        frame = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 1, n)})
        eta = 0.4 * np.sin(5.0 * frame["x1"].to_numpy()) + 0.2 * frame["x2"].to_numpy()
        y = rng.poisson(np.exp(eta)).astype(float)

        model = SuperGLM(
            family="poisson",
            features={
                "x1": Spline(kind="cr", n_knots=8),
                "x2": Spline(kind="cr", n_knots=8),
            },
        )
        model.fit_reml(frame, y, max_reml_iter=200)

        r = model._reml_result
        freeze = model._reml_profile["reml_freeze_decision"]
        frozen = dict(zip(freeze["names"], freeze["frozen"]))
        assert r.converged
        assert frozen["x2"], "the null direction must freeze, not march"
        assert not frozen["x1"]
        # No march: the loose-default iteration count, not 16+.
        assert int(r.n_reml_iter) <= 12
        # The informative lambda is where every tolerance rung puts it.
        # 0.0809 over x; the penalty is measured in knot intervals of about 1/9.
        assert float(r.lambdas["x1"]) == pytest.approx(58.9, rel=0.05)

    def test_the_tensor_endgame_no_longer_exhausts_the_line_search(self):
        """tensor_600 at reml_tol=1e-11 previously marched its null margins
        until line_search_failed with converged=False; with the flat
        directions frozen the active set is determined and the fit
        converges cleanly.

        At this tolerance the endgame is decided by the last bits of the
        iterates.  Over seeds 80-111 the one-engine stop rule converges on 31
        of 32 (the stage-1 tree failed seed 104 among 97-104), and removing
        the freeze floor (``FLAT_DIRECTION_FREEZE_FLOOR = 0``) fails 9 of them,
        seed 100 among them: that is the draw pinned here.  The one draw the
        stop rule does not converge (seed 99, this test's former draw) ends a
        different way, not by marching: every trial along the still-moving
        margin, at lambda about 3e8, raises ``PenaltyNumericalError`` (the
        penalty determinant's certified resolution) before its gradient
        reaches the freeze bar.  That exit is recorded as a follow-up."""
        rng = np.random.default_rng(100)
        n = 600
        x1 = rng.uniform(0, 1, n)
        x2 = rng.uniform(0, 1, n)
        eta = 0.5 + np.sin(2 * np.pi * x1) + 0.3 * x2
        y = rng.poisson(np.exp(eta)).astype(float)
        frame = pd.DataFrame({"x1": x1, "x2": x2})

        model = SuperGLM(
            family="poisson",
            features={"x1": Spline(kind="cr", n_knots=6), "x2": Spline(kind="cr", n_knots=6)},
            interactions=[("x1", "x2")],
        )
        model.fit_reml(
            frame,
            y,
            sample_weight=np.ones(n),
            reml_tol=1e-11,
            max_reml_iter=200,
        )

        r = model._reml_result
        assert r.converged
        assert str(getattr(r, "termination_reason", "")) != "line_search_failed"

    @pytest.mark.slow
    def test_large_n_keeps_the_informative_directions_active(self):
        """score_scale = 1+|objective| grows with the row count while
        log-lambda curvature saturates (measured f6: 0.25 at 12k, 0.62 at
        1e6, on the pre-0.29.0 criterion). Judged against score_scale, the
        old bar froze f7 at 400k rows and everything at 1e6 rows by
        iteration 3, publishing lambdas a factor e^5.6 from the floor-off
        optimum with SEs off by up to 87%. The curvature-relative arm keeps
        the bar n-free.

        Re-derived for 0.29.0: the informative_smooths realisation gives the
        two smooths penalty-visible curvature, because the default
        realisation's smooth directions are informative only under the
        reduced Tweedie criterion this release removes (see the fixture's
        docstring; per-dimension curvature measured here 1.3e-1 and 2.6e-1
        against the 1e-3 bar). The lambda pins are the exact-criterion
        determined answer.

        Marked slow for its 400k rows: the n-free bar itself is pinned in
        microseconds by test_reml_convergence.py's
        test_freeze_judges_curvature_relative_to_the_strongest_direction."""
        frame, y, weights, offset, features = _flat_lambda_fixture(
            400_000, informative_smooths=True
        )
        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        model.fit_reml(frame, y, sample_weight=weights, offset=offset)

        r = model._reml_result
        freeze = model._reml_profile["reml_freeze_decision"]
        frozen = dict(zip(freeze["names"], freeze["frozen"]))
        assert r.converged
        assert not frozen["f6"]
        assert not frozen["f7"]
        # The determined answer, pinned. Timing/memory/dispatch comparisons
        # live in the complete-fit baseline (PR record), tested
        # separately from numerical correctness per the test policy.
        assert str(r.termination_reason) == "score_objective_tolerance"
        # 16.928 and 0.47106 over the level positions on [0, 1]; the penalties
        # are measured in their knot intervals, 1/15 and 1/23.
        assert float(r.lambdas["f6"]) == pytest.approx(16.928 * 15**3, rel=0.05)
        assert float(r.lambdas["f7"]) == pytest.approx(0.47106 * 23**3, rel=0.05)
        assert int(r.n_reml_iter) <= 25

    def test_a_high_rank_random_effect_does_not_freeze_the_low_rank_spline(self):
        """Row curvature scales with penalty rank (measured: a random
        effect's curvature goes 112 -> 255 -> 391 across 300 -> 600 -> 1000
        levels, ~0.4 per rank, while an informative cr-5 spline holds
        ~2.5). At 600 levels the raw relative bar swallowed the spline --
        real signal, frozen. Per-rank judgment keeps the two commensurate
        at any level count."""
        from superglm import RandomEffect

        rng = np.random.default_rng(17)
        n, n_levels = 100_000, 600
        levels = [f"g{j:03d}" for j in range(n_levels)]
        idx = rng.integers(0, n_levels, n)
        re_effects = rng.normal(0.0, 0.3, n_levels)
        x = rng.uniform(0.0, 1.0, n)
        eta = -0.2 + re_effects[idx] + 0.5 * np.sin(4.0 * x)
        y = rng.poisson(np.exp(eta)).astype(float)
        frame = pd.DataFrame({"g": np.array(levels)[idx], "x": x})

        model = SuperGLM(
            family="poisson",
            features={"g": RandomEffect(), "x": Spline(kind="cr", n_knots=5)},
        )
        model.fit_reml(frame, y)

        r = model._reml_result
        freeze = model._reml_profile["reml_freeze_decision"]
        frozen = dict(zip(freeze["names"], freeze["frozen"]))
        assert r.converged
        assert not frozen["x"]
        # 0.182 over x; the penalty is measured in knot intervals of about 1/6.
        assert float(r.lambdas["x"]) == pytest.approx(39.3, rel=0.25)

    def test_informative_slow_directions_do_not_freeze(self):
        """The tightest informative curvature must stay active: it is exactly
        what the determination work exists to pin, and the floor must not
        freeze it.

        Re-derived for 0.29.0 with the informative_smooths realisation: on
        the default realisation these directions were informative only under
        the reduced Tweedie criterion (see the fixture's docstring). Here f6
        measures 5.9e-3 per penalty dimension against the 1e-3 bar — the
        informative-but-slow band this class characterises as the tightest
        real signal — and f7 5.5e-2."""
        frame, y, weights, offset, features = _flat_lambda_fixture(informative_smooths=True)
        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        model.fit_reml(frame, y, sample_weight=weights, offset=offset)

        r = model._reml_result
        freeze = model._reml_profile["reml_freeze_decision"]
        frozen = dict(zip(freeze["names"], freeze["frozen"]))
        assert r.converged
        assert not frozen["f6"]
        assert not frozen["f7"]


class TestPublicationREMLBudget:
    """estimate_p owns its publication refit budget.

    The publication REML refit ran at a fixed max_reml_iter=20 no caller
    could change: passing max_reml_iter into estimate_p died with a
    TypeError inside the search machinery instead of reaching the refit.
    The budget routes to the PUBLICATION refit alone -- candidate search
    fits keep their own loose-bar budget -- and a non-REML publication
    mode refuses it rather than letting it sit inert.
    """

    @pytest.mark.parametrize("search_fit_mode", ["fit", "reml"])
    def test_the_budget_reaches_the_publication_refit(self, search_fit_mode, monkeypatch):
        """The unconverged publication refit is a fit_reml fit the caller
        receives, so it warns once, at the caller, as fit_reml does; the
        search's REML candidates (``search_fit_mode="reml"``, capped here at one
        iteration too) are discarded and stay silent. Mutation check: on
        af53c8d4 the publication installed silently."""
        from superglm import ConvergenceWarning

        candidates = []
        real_fit_reml = SuperGLM.fit_reml

        def capped_candidates(self, *args, **kwargs):
            if getattr(self, "_suppress_convergence_warning", False):
                candidates.append(1)
                kwargs["max_reml_iter"] = 1
            return real_fit_reml(self, *args, **kwargs)

        monkeypatch.setattr(SuperGLM, "fit_reml", capped_candidates)
        frame, y, features = _small_search_fixture()
        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        with pytest.warns(ConvergenceWarning, match="max_reml_iter") as record:
            result = model.estimate_p(
                frame, y, fit_mode="reml", search_fit_mode=search_fit_mode, max_reml_iter=1
            )

        # One outer iteration can never satisfy the two-evaluation
        # convergence contract: the budget provably bound the refit.
        assert int(model._reml_result.n_reml_iter) == 1
        assert result.converged is False
        disclosed = [w for w in record if issubclass(w.category, ConvergenceWarning)]
        assert len(disclosed) == 1
        assert disclosed[0].filename == __file__
        assert bool(candidates) == (search_fit_mode == "reml")

    def test_a_pure_ml_publication_refuses_the_reml_budget(self):
        frame, y, features = _small_search_fixture()
        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        with pytest.raises(ValueError, match=r"fit_mode='fit'"):
            model.estimate_p(frame, y, fit_mode="fit", max_reml_iter=5)

    def test_the_budget_rejects_non_integral_counts(self):
        """int() before validation silently truncated 1.9 to one iteration
        and accepted True and '5' as budgets -- a shortened publication
        refit with a changed convergence verdict, not an error. The budget
        is a non-boolean integer via the integer-index protocol."""
        frame, y, features = _small_search_fixture()
        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        # np.bool_ is not a Python bool but carries __index__ on the
        # supported NumPy floor (1.24); it must not become a one-iteration
        # budget there either.
        for bad in (1.9, True, "5", np.bool_(True)):
            with pytest.raises(ValueError, match="max_reml_iter"):
                model.estimate_p(frame, y, fit_mode="reml", max_reml_iter=bad)

    def test_the_budget_rejects_a_nonpositive_iteration_count(self):
        """max_reml_iter=0 slid through int() into the Newton loop and died
        as an internal RuntimeError; the budget's floor is one iteration
        and the refusal belongs at the API boundary."""
        frame, y, features = _small_search_fixture()
        model = SuperGLM(family=families.tweedie(p=1.5), features=features)
        with pytest.raises(ValueError, match=r"max_reml_iter.*>= 1"):
            model.estimate_p(frame, y, fit_mode="reml", max_reml_iter=0)
        with pytest.raises(ValueError, match=r"max_reml_iter.*>= 1"):
            model.estimate_p(frame, y, fit_mode="reml", max_reml_iter=-3)


def _panel_459(ordering: int | None, *, xshift: float):
    """#439's review panel book (Poisson, 4000 rows, exposure offset).

    ``x`` sits at ``xshift`` plus noise, so with ``xshift=1e4`` the centred
    columns of ``s2`` and ``x:s2`` correlate at 0.99999998. Rows are permuted
    by ``default_rng(ordering).permutation``; None keeps the drawn order.
    """
    rng = np.random.default_rng(4242)
    n = 4000
    s1 = rng.uniform(18, 80, n)
    s2 = rng.gamma(2.0, 3.0, n)
    s3 = rng.uniform(0, 1, n)
    c1 = rng.integers(0, 4, n)
    c2 = rng.integers(0, 3, n)
    make = rng.integers(0, 20, n)
    model_code = make * 8 + rng.integers(0, 8, n)
    region = rng.integers(0, 50, n)
    z = rng.normal(0.0, 1.0, n)
    effects = np.random.default_rng(4242 + 17)
    make_effect = effects.normal(0, 0.25, 20)
    model_effect = effects.normal(0, 0.15, 160)
    region_effect = effects.normal(0, 0.1, 50)
    eta = (
        -1.0
        + 0.4 * np.sin((s1 - 18) / 20)
        + 0.05 * np.log1p(s2)
        + 0.3 * (s3 - 0.5) ** 2
        + 0.1 * c1
        - 0.1 * c2
        + make_effect[make]
        + model_effect[model_code]
        + region_effect[region]
        + 0.15 * z
    )
    offset = np.log(rng.uniform(0.1, 1.0, n))
    y = rng.poisson(np.exp(eta + 0.8 + offset)).astype(float)
    frame = pd.DataFrame(
        {
            "s1": s1,
            "s2": s2,
            "c1": np.array([f"a{v}" for v in c1], dtype=object),
            "make": np.array([f"m{v:02d}" for v in make], dtype=object),
            "x": xshift + z,
        }
    )
    order = np.arange(n) if ordering is None else np.random.default_rng(ordering).permutation(n)
    return frame.iloc[order].reset_index(drop=True), y[order], offset[order]


class TestDeadSearchNewtonDecrement:
    """#459: a dead line search whose Newton model predicts a decrease below
    the stop resolution is a resolved optimum, not a failure."""

    @pytest.mark.pins_behaviour
    @pytest.mark.parametrize("ordering", [None, 9, 20])
    def test_a_negligible_predicted_decrease_converges_with_unchanged_numbers(
        self, monkeypatch, ordering
    ):
        """A control: these row orders of the panel model converge, and the decrement
        arm only names the exit.

        On 0.37.1 they ended ``line_search_failed`` with ``converged=False`` and a
        ConvergenceWarning (measured on Linux x86-64 OpenBLAS, identical at 1 and
        4 threads; 6 of 22 orders), while the other orders converged to the same
        answer: at iteration 6-8 the active gradient sat 1.009 to 2.03 times its
        bar, but the Newton model predicted a decrease of at most 1.2e-8 against a
        resolution of 2.06e-6 and evaluation noise of 4.2e-7, so rounding decided
        whether the full step was accepted. Rounding now takes these orders
        through the compound criterion, so dropping the decrement arm no longer
        fails this test; ``test_a_forced_dead_search_converges_on_the_decrement_arm``
        forces the dead search the arm decides.

        The second fit runs the 0.37.1 rule in place of the classifier: every
        published number must match bitwise, since the rule only names the exit.
        """
        import warnings

        import superglm.reml.direct as direct
        from superglm import Categorical, ConvergenceWarning, Numeric, RandomEffect

        X, y, offset = _panel_459(ordering, xshift=1e4)
        real = direct.classify_dead_feasible_exit

        def gradient_rule_only(*args, **kwargs):
            kwargs.pop("predicted_decrease", None)
            return real(*args, **kwargs)

        def fit():
            model = SuperGLM(
                family="poisson",
                features={
                    "x": Numeric(),
                    "s2": Numeric(),
                    "c1": Categorical(),
                    "s1": Spline(kind="ps", k=8),
                    "make": RandomEffect(),
                },
                interactions=[("x", "s2"), ("x", "c1")],
                discrete=False,
                selection_penalty=0,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit_reml(X, y, offset=offset)
            return model, [w for w in caught if issubclass(w.category, ConvergenceWarning)]

        fixed, convergence_warnings = fit()
        with monkeypatch.context() as patch:
            patch.setattr(direct, "classify_dead_feasible_exit", gradient_rule_only)
            reference, _ = fit()

        assert fixed._reml_result.converged, fixed._reml_result.termination_reason
        assert fixed.reml_diagnostics()["converged"]
        assert not convergence_warnings
        assert fixed._reml_result.lambdas == reference._reml_result.lambdas
        assert fixed._reml_result.objective == reference._reml_result.objective
        np.testing.assert_array_equal(fixed.result.beta, reference.result.beta)
        np.testing.assert_array_equal(
            fixed.predict(X, offset=offset), reference.predict(X, offset=offset)
        )

    def test_a_forced_dead_search_converges_on_the_decrement_arm(self, monkeypatch):
        """A dead search the Newton model says has a negligible decrease left converges.

        Every lambda move is rejected by a stand-in objective (0 at the start,
        1 elsewhere, so the score scale is 1) on a one-spline Poisson fit, so its
        first search dies. The classifier is then handed an active gradient of
        twice the bar of ``reml_tol=5e-3``, inside the decade the decrement arm
        allows, and a predicted decrease of a fortieth of the stop resolution,
        whatever the data gave: the exit is the decrement arm's alone,
        ``converged_at_precision``, where the gradient rule alone (the 0.37.1
        rule, ``predicted_decrease`` withheld) ends ``line_search_failed``, with
        the same numbers. The search must still hand the classifier the decrease
        it computed. Mutation: dropping the ``predicted_decrease`` arm from
        ``classify_dead_feasible_exit`` fails it the same way, and a search that
        stops computing the decrease (``newton_predicted_decrease`` returning
        ``None``) fails it too.
        """
        import warnings

        import superglm.reml.direct as direct
        from superglm import ConvergenceWarning
        from superglm._frame import as_eager_frame
        from superglm.model.base import _prediction_plan
        from tests.test_saved_fs_models import _gamma, _se_tolerance, _term_magnitude

        rng = np.random.default_rng(20260727)
        x = rng.uniform(0.0, 1.0, 240)
        y = rng.poisson(np.exp(0.2 + np.sin(2.0 * np.pi * x))).astype(float)
        tol = 5e-3
        real = direct.classify_dead_feasible_exit

        def fit(gradient_rule_only: bool):
            evaluated: list[dict[str, float]] = []
            classified: list[tuple] = []

            def reject_every_move(*args, **kwargs):
                evaluated.append(dict(args[6]))
                return 0.0 if evaluated[-1] == evaluated[0] else 1.0

            def classify(_active_gradient, **kwargs):
                classified.append(kwargs)
                decrease = None if gradient_rule_only else tol / 40.0
                return real(2.0 * tol, **(kwargs | {"predicted_decrease": decrease}))

            with monkeypatch.context() as patch:
                patch.setattr(direct, "reml_laml_objective", reject_every_move)
                patch.setattr(direct, "classify_dead_feasible_exit", classify)
                model = SuperGLM(
                    family="poisson", features={"x": Spline(kind="ps", k=7)}, selection_penalty=0
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit_reml(
                        pd.DataFrame({"x": x}),
                        y,
                        lambda2_init={"x": 0.152},
                        reml_tol=tol,
                        max_reml_iter=5,
                    )
            warned = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
            return model, classified, warned

        fixed, classified, fixed_warnings = fit(gradient_rule_only=False)
        reference, _, reference_warnings = fit(gradient_rule_only=True)

        [inputs] = classified
        assert inputs["objective"] == 0.0 and inputs["evaluated_trial"] is True
        # the search hands the classifier the decrease its Newton model predicts
        assert inputs["predicted_decrease"] is not None and inputs["predicted_decrease"] > 0.0
        assert fixed._reml_result.termination_reason == "converged_at_precision"
        assert fixed._reml_result.converged and not fixed_warnings
        assert reference._reml_result.termination_reason == "line_search_failed"
        assert not reference._reml_result.converged and reference_warnings
        # Both publish the one inner solve at the starting lambda, so their linear predictors
        # agree within that solve's forward error, gamma_n kappa of the absolute terms a_i,
        # and two evaluations' rounding, 2 gamma_{p+1} a_i.
        assert fixed._reml_result.lambdas == reference._reml_result.lambdas
        frame = pd.DataFrame({"x": x})
        beta = np.asarray(fixed.result.beta, dtype=np.float64)
        plan = _prediction_plan(fixed)
        magnitude = abs(float(fixed.result.intercept)) + sum(
            _term_magnitude(term, as_eager_frame(frame), beta)
            for term in plan["features"] + plan["interactions"]
        )
        allowance = (_se_tolerance(fixed) + 2.0 * _gamma(beta.size + 1)) * magnitude
        eta_fixed = fixed._predict_eta_raw_exact(frame)
        assert np.all(np.abs(eta_fixed - reference._predict_eta_raw_exact(frame)) <= allowance)

    def test_a_capped_newton_step_withholds_the_decrement(self, monkeypatch):
        """The decrement is the quadratic model's prediction for the Newton
        step; a step longer than the solver's cap of 5 log-lambda units
        extrapolates the model past where the solver trusts it, so the arm is
        withheld (``predicted_decrease=None``).

        Every lambda move is rejected by a stand-in objective, from
        ``lambda=1e-3`` where the first Newton step is capped: the first
        trial sits exactly 5 units from the candidate (measured; the
        uncapped step from ``lambda=0.1`` is 0.48). The search evaluates and
        rejects its trials, so the cap guard alone withholds the decrement.
        Mutation: dropping the ``max_delta > max_newton_step`` guard passes
        the decrement of the capped step instead of None.
        """
        import superglm.reml.direct as direct
        from superglm import ConvergenceWarning

        rng = np.random.default_rng(20260727)
        x = rng.uniform(0.0, 1.0, 240)
        y = rng.poisson(np.exp(0.2 + np.sin(2.0 * np.pi * x))).astype(float)
        evaluated: list[dict[str, float]] = []
        classified: list[dict] = []
        real = direct.classify_dead_feasible_exit

        def reject_every_move(*args, **kwargs):
            evaluated.append(dict(args[6]))
            return 0.0 if evaluated[-1] == evaluated[0] else 1.0

        def spy(*args, **kwargs):
            classified.append(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(direct, "reml_laml_objective", reject_every_move)
        monkeypatch.setattr(direct, "classify_dead_feasible_exit", spy)
        model = SuperGLM(
            family="poisson", features={"x": Spline(kind="ps", k=7)}, selection_penalty=0
        )
        with pytest.warns(ConvergenceWarning, match="no smoothing step improved"):
            model.fit_reml(
                pd.DataFrame({"x": x}),
                y,
                lambda2_init={"x": 1e-3},
                max_reml_iter=5,
            )

        first_trial = max(abs(np.log(evaluated[1][k] / evaluated[0][k])) for k in evaluated[0])
        assert first_trial == pytest.approx(5.0, rel=1e-9)
        assert len(classified) == 1
        assert classified[0]["evaluated_trial"] is True
        assert classified[0]["predicted_decrease"] is None
        assert model._reml_result.termination_reason == "line_search_failed"

    @staticmethod
    def _forced_endgame(
        monkeypatch,
        *,
        quarter=None,
        inflate=False,
        certified=False,
        full_step_evidence=True,
        horizon=None,
    ):
        """A fit whose line search ends on a discarded quarter step, unless a case stops it.

        Every trial of at least half the Newton step has its evaluated
        objective raised by the stop resolution ``tau = reml_tol (1 + |V|)``,
        an evaluation error of the size the inner solves are certified to,
        while candidates are evaluated exactly.  The quarter step then
        decreases the objective by about ``7 P / 16`` (exact) against the
        bound ``2 P alpha (1 - (1 - c) alpha)``, about ``3 P / 8``, for the
        Newton model's predicted decrease ``P``, and leaves a quarter of the
        gradient less an iteration.  An early full step decreases the
        objective by far more and is accepted.  The cases move one input of
        the rule: ``quarter(P, tau)`` sets the quarter step's decrease,
        ``inflate`` raises ``P`` to ``1.5 tau``, ``certified`` has the
        dead-search certificate hold wherever it is asked (its own decrement
        arm reads ``P`` too), ``full_step_evidence=False`` has the full-step
        trial count as no precision evidence, as an exhausted inner solve's
        does, and ``horizon`` moves the linear-rate horizon
        (``direct._LINEAR_RATE_HORIZON``, 20) the rule reads.
        Returns the model and each iteration's trial steps.
        """
        import dataclasses

        import superglm.reml.direct as direct

        rng = np.random.default_rng(20260727)
        x = rng.uniform(0.0, 1.0, 240)
        y = rng.poisson(np.exp(0.2 + np.sin(2.0 * np.pi * x))).astype(float)
        tol = 1e-9
        state: dict[str, float | None] = {"alpha": None, "pending": None, "obj": None, "P": None}
        trials: list[tuple[int, float]] = []
        real_fit, real_objective = direct.fit_irls_direct, direct.reml_laml_objective
        real_decrease = direct.newton_predicted_decrease
        real_evidence = direct.trial_counts_as_precision_evidence

        def resolution() -> float:
            return tol * (1.0 + abs(state["obj"]))

        def fit(*args, **kwargs):
            context = kwargs.get("debug_context") or {}
            state["alpha"] = None
            if context.get("phase") == "line_search":
                state["alpha"] = state["pending"] = context["trial_alpha"]
                trials.append((context["reml_iteration"], context["trial_alpha"]))
            return real_fit(*args, **kwargs)

        def objective(*args, **kwargs):
            evaluation = real_objective(*args, **kwargs)
            alpha, state["pending"] = state["pending"], None
            if alpha is None:
                state["obj"] = evaluation.value
                return evaluation
            if alpha >= 0.5:
                value = evaluation.value + tol * (1.0 + abs(evaluation.value))
            elif alpha == 0.25 and quarter is not None:
                value = state["obj"] - quarter(state["P"], resolution())
            else:
                return evaluation
            return dataclasses.replace(evaluation, value=value)

        def decrease(*args, **kwargs):
            predicted = real_decrease(*args, **kwargs)
            if inflate and predicted is not None:
                predicted = max(predicted, 1.5 * resolution())
            state["P"] = predicted
            return predicted

        def evidence(converged, value):
            return real_evidence(converged, value) and (full_step_evidence or state["alpha"] != 1.0)

        monkeypatch.setattr(direct, "fit_irls_direct", fit)
        monkeypatch.setattr(direct, "newton_step_resolved", lambda *_, **__: False)
        monkeypatch.setattr(direct, "reml_laml_objective", objective)
        monkeypatch.setattr(direct, "newton_predicted_decrease", decrease)
        monkeypatch.setattr(direct, "trial_counts_as_precision_evidence", evidence)
        if horizon is not None:
            monkeypatch.setattr(direct, "_LINEAR_RATE_HORIZON", horizon)
        if certified:
            monkeypatch.setattr(
                direct, "classify_dead_feasible_exit", lambda *a, **k: "converged_at_precision"
            )
        model = SuperGLM(
            family="poisson", features={"x": Spline(kind="ps", k=7)}, selection_penalty=0
        )
        model.fit_reml(
            pd.DataFrame({"x": x}),
            y,
            reml_tol=tol,
            max_reml_iter=20,
        )
        by_iteration: dict[int, list[float]] = {}
        for iteration, alpha in trials:
            by_iteration.setdefault(iteration, []).append(alpha)
        return model, by_iteration

    @pytest.mark.pins_behaviour
    def test_a_decrease_no_quadratic_criterion_allows_ends_the_search(self, monkeypatch):
        """Pins master's behaviour. After a stationary trial rejects the full step, a shorter step whose
        decrease exceeds what any quadratic criterion rejecting the full step
        allows, ``2 P alpha (1 - (1 - c) alpha)``, and is within the stop
        resolution is discarded where ``P`` is below that resolution, the
        dead-search certificate holds and steps at that fraction cannot reach
        the score bar by the linear-rate horizon: the search ends there,
        ``converged_at_precision`` (event forced by ``_forced_endgame``).  With
        the horizon at 20 it ends at iteration 5, its gradient 433 times the
        score bar: steps at a quarter need 21.1 iterations against 15 left, a
        margin each crawling iteration keeps, as it takes one from both.
        Mutation: without the rule the search accepts the quarter step, and
        crawls at a rate of 3/4 to ``max_reml_iter``.
        """
        model, by_iteration = self._forced_endgame(monkeypatch)

        result = model._reml_result
        assert result.converged, result.termination_reason
        assert result.termination_reason == "converged_at_precision"
        assert model._reml_profile["reml_dead_line_search"]["inconsistent_decrease"] is not None
        dead = model._reml_profile["reml_dead_line_search"]
        report = model.diagnostics()["_model"]["convergence"]["smoothing"]
        evidence = report["evidence"]
        assert report["reason"] == "converged_at_precision"
        assert evidence["test"] == "dead_line_search"
        assert evidence["active_gradient_norm"] == dead["active_gradient_norm"]
        assert (
            evidence["bar"] < evidence["active_gradient_norm"] < evidence["decrement_gradient_bar"]
        )
        assert evidence["predicted_decrease"] < evidence["decrease_bar"]
        assert evidence["objective_change"] == dead["inconsistent_decrease"]
        assert evidence["objective_roundoff"] > 0.0
        assert evidence["objective_change"] > evidence["objective_roundoff"]
        assert evidence["within_objective_roundoff"] is False
        assert "Smoothing selection stopped at numerical precision" in str(model.summary())
        # an earlier iteration took its full step; the last discarded its quarter step
        assert any(
            alphas == [1.0] for it, alphas in by_iteration.items() if it < result.n_reml_iter
        )
        assert by_iteration[result.n_reml_iter] == [1.0, 0.5, 0.25]

    @pytest.mark.parametrize(
        "case",
        [
            # a decrease below the bound: what a quadratic criterion allows
            dict(quarter=lambda P, tau: 0.3 * P),
            # a decrease past the stop resolution: more than a stop may discard
            dict(quarter=lambda P, tau: 1.2 * tau),
            # a predicted decrease at the stop resolution: progress is left, and
            # with the certificate held the guard on P alone keeps the rule off
            dict(quarter=lambda P, tau: 0.8 * tau, inflate=True, certified=True),
            # iterations to spare: steps at a quarter reach the score bar within
            # the horizon, which the cap of 20 does not shorten
            dict(horizon=200),
            # a full-step trial that is no precision evidence rejected nothing
            dict(full_step_evidence=False),
        ],
        ids=["below_bound", "past_resolution", "progress_left", "budget_left", "no_evidence"],
    )
    @pytest.mark.filterwarnings("ignore:fit_reml did not converge")
    def test_the_shorter_step_is_taken_outside_the_rule(self, monkeypatch, case):
        """Each case moves one input of the rule outside it, all else forced as
        in ``test_a_decrease_no_quadratic_criterion_allows_ends_the_search``:
        the quarter step is taken, never discarded, and some iteration that
        tried it is followed by another.  Which exit then ends the search (the
        score test, a dead search at precision, or the iteration cap) turns on
        the evaluations' rounding, so only the rule's own record is read: a
        discard always ends the search as a dead one, whose profile carries
        it.  Mutation: the bound replaced by ``> 0`` fails ``below_bound``; the
        cap on the discarded decrease removed fails ``past_resolution``; ``P``
        below the resolution removed fails ``progress_left``; the
        iterations-left test removed fails ``budget_left``; any rejected full
        step counted fails ``no_evidence``.
        """
        model, by_iteration = self._forced_endgame(monkeypatch, **case)

        dead = model._reml_profile.get("reml_dead_line_search") or {}
        assert dead.get("inconsistent_decrease") is None
        quarter_steps = [it for it, alphas in by_iteration.items() if alphas[-1:] == [0.25]]
        assert quarter_steps and min(quarter_steps) < model._reml_result.n_reml_iter, by_iteration

    def test_a_backtracked_rate_finishes_only_within_its_budget(self):
        """Steps at a fraction ``alpha`` of the Newton step leave ``1 - alpha``
        of the gradient, so the score bar is ``ln(bar / |g|) / ln(1 - alpha)``
        iterations away: 16.0 for a gradient 100 times the bar at a quarter
        step.  A gradient at the bar, or a full or empty step, has no crawl."""
        from superglm.reml.direct import _backtracked_rate_cannot_finish

        needed = np.log(0.01) / np.log(0.75)
        assert _backtracked_rate_cannot_finish(100.0, 1.0, 0.25, int(np.floor(needed)))
        assert not _backtracked_rate_cannot_finish(100.0, 1.0, 0.25, int(np.ceil(needed)))
        assert not _backtracked_rate_cannot_finish(1.0, 1.0, 0.25, 0)
        assert not _backtracked_rate_cannot_finish(100.0, 1.0, 1.0, 0)
        assert not _backtracked_rate_cannot_finish(100.0, 1.0, 0.0, 0)

    def test_an_undetermined_dead_search_still_reports_not_converged(self):
        """#439's documented undetermined model: the panel book under a
        noncanonical sqrt link. Its search dies at the first iteration with
        the active gradient at 9.5 against a bar of 3.3e-4, the Newton step
        over the step cap and no trial objective evaluated (measured), so
        neither arm of the classifier has anything to grant: it stays
        ``line_search_failed`` with ``converged=False`` and warns."""
        from superglm import ConvergenceWarning, Numeric, RandomEffect

        X, y, offset = _panel_459(None, xshift=0.0)
        model = SuperGLM(
            family="poisson",
            link="sqrt",
            features={"x": Numeric(), "s1": Spline(kind="ps", k=8), "make": RandomEffect()},
            selection_penalty=0,
        )
        with pytest.warns(ConvergenceWarning, match="no smoothing step improved"):
            model.fit_reml(X, y, offset=offset)

        assert model._reml_result.termination_reason == "line_search_failed"
        assert not model._reml_result.converged
        assert not model.reml_diagnostics()["converged"]


@pytest.mark.parametrize(
    "case, evidence, stop",
    [
        ("small", True, "converged_at_precision"),
        ("large", False, "line_search_failed"),
        ("roundoff", False, "line_search_failed"),
        ("still_stagnated", False, "line_search_failed"),
        ("earlier_uncertified", True, "converged_at_precision"),
        ("improves_after_uncertified", False, "max_reml_iter"),
        ("indefinite", True, "line_search_failed"),
        ("reactivated", True, "line_search_failed"),
        ("improves", False, "max_reml_iter"),
        ("step_rejected", False, "line_search_failed"),
        ("later_scorable", True, "converged_at_precision"),
        ("nonfinite_initial", False, "line_search_failed"),
        ("nonfinite_refit", False, "line_search_failed"),
        ("projected_limit", True, "converged_at_precision"),
    ],
)
def test_stagnated_trial_needs_a_measured_profile_correction(monkeypatch, case, evidence, stop):
    """Force #604 on exact NB2. Only the observed determinant carries the injected error."""
    from superglm.model import reml_ops
    from superglm.reml import direct

    rng = np.random.default_rng(604)
    frame = pd.DataFrame(rng.uniform(size=(160, 2)), columns=["x", "z"])
    y = rng.poisson(np.exp(np.sin(6 * frame.x))).astype(float)
    start = {"x": 1.0, "z": 1.0}
    earlier_uncertified = case in {"earlier_uncertified", "improves_after_uncertified"}
    improves = case in {"improves", "improves_after_uncertified"}
    dead_round = 2 if case == "reactivated" or earlier_uncertified else 1
    trial_fits = {}
    trial_scores = []
    actual_fit = direct.fit_irls_direct

    def fit(**kwargs):
        result, inv, gram = actual_fit(**kwargs)
        context = kwargs.get("debug_context") or {}
        if (
            earlier_uncertified
            and context.get("phase") == "candidate"
            and context["reml_iteration"] == 1
        ):
            result = replace(result, converged=False, termination_reason="max_iter")
        if context.get("phase") == "line_search" and context["reml_iteration"] == dead_round:
            key = tuple(kwargs["lambda2"].items())
            visits = trial_fits.setdefault(key, [])
            if visits:
                assert kwargs["max_iter"] <= 2
                np.testing.assert_array_equal(kwargs["beta_init"], visits[0].beta)
                assert kwargs["intercept_init"] == visits[0].intercept
            if case == "step_rejected":
                result = replace(result, converged=False, termination_reason="step_rejected")
            elif case == "later_scorable" and len(trial_fits) == 2:
                assert result.converged
            elif not visits or case == "still_stagnated":
                result = replace(result, converged=False, termination_reason="score_stagnated")
            else:
                assert result.converged
            visits.append(result)
        return result, inv, gram

    actual_geometry = direct.build_observed_reml_geometry

    def geometry(**kwargs):
        result = kwargs["result"]
        geometry = actual_geometry(**kwargs)
        if any(result is r for visits in trial_fits.values() for r in visits):
            # The trial is uphill by one nat, except for an improving refit.
            # At fixed lambda, log|H|/2 contributes the whole imposed correction.
            extra = 1.0
            if not result.converged:
                extra += 0.01 if case == "large" else 1e-9
            elif improves:
                extra = -1.0
            return replace(geometry, log_det_H=geometry.log_det_H + 2.0 * extra)
        return geometry

    actual_objective = direct.reml_laml_objective

    def objective(*args, **kwargs):
        evaluation = actual_objective(*args, **kwargs)
        if any(args[5] is r for visits in trial_fits.values() for r in visits):
            if (not args[5].converged and case == "nonfinite_initial") or (
                args[5].converged and case == "nonfinite_refit"
            ):
                evaluation = replace(evaluation, value=-np.inf)
            trial_scores.append((args[5].converged, evaluation.value))
            if case == "roundoff":
                return replace(evaluation, roundoff=0.01)
        elif earlier_uncertified and not args[5].converged:
            # An unconverged first candidate has an artificially low objective.
            return replace(evaluation, value=evaluation.value - 5.0)
        # Force the first move before reactivating z. Keep its new candidate
        # on the same objective as the accepted trial.
        if case == "reactivated" and args[6] != start:
            return replace(evaluation, value=evaluation.value - 2.0)
        return evaluation

    active_sets = []
    actual_freeze = direct.freeze_flat_directions

    def freeze(*args, **kwargs):
        decision = actual_freeze(*args, **kwargs)
        frozen = np.array([False, case == "reactivated" and not active_sets])
        if earlier_uncertified and not active_sets:
            frozen[:] = True
        active_sets.append(frozen.tolist())
        return replace(decision, frozen=frozen, shoulder=np.zeros(2, dtype=bool))

    # Above the gradient arm, below its decade ceiling, with a tiny Newton
    # decrease unless curvature is indefinite or the large score on z is free.
    def gradient(*args, **kwargs):
        return np.array([6e-5, 0.5 if case == "reactivated" else 0.0])

    monkeypatch.setattr(direct, "fit_irls_direct", fit)
    monkeypatch.setattr(direct, "build_observed_reml_geometry", geometry)
    monkeypatch.setattr(direct, "reml_laml_objective", objective)
    monkeypatch.setattr(direct, "reml_direct_gradient", gradient)
    monkeypatch.setattr(direct, "_usable_w_correction", lambda *args: None)
    monkeypatch.setattr(
        direct,
        "reml_direct_hessian",
        lambda *args, **kw: np.diag(
            [3e6 if case == "projected_limit" else 1, -1 if case == "indefinite" else 1]
        ),
    )
    monkeypatch.setattr(direct, "freeze_flat_directions", freeze)
    # Publication performs its own terminal fit. Capture the coefficients and
    # profile value actually returned by the search before that refit.
    returned = []
    optimize = reml_ops.optimize_direct_reml

    def search(*args, **kwargs):
        result = optimize(*args, **kwargs)
        returned.append((result.pirls_result.converged, result.objective))
        return result

    monkeypatch.setattr(reml_ops, "optimize_direct_reml", search)
    model = SuperGLM(
        family=families.nb2(theta=2.0),
        features={name: Spline(kind="cr", k=5) for name in start},
        discrete=False,
    ).fit_reml(frame, y, lambda2_init=start, max_reml_iter=dead_round)
    assert model._reml_result.termination_reason == stop
    refits = sum(len(v) - 1 for v in trial_fits.values())
    expected_refits = int(case not in {"step_rejected", "later_scorable", "nonfinite_initial"})
    assert refits == expected_refits
    assert model._reml_result.pirls_result.converged
    [(certified, search_objective)] = returned
    assert certified
    if improves:
        assert model._reml_result.lambdas != start
        assert search_objective == trial_scores[-1][1]
        return
    dead = model._reml_profile["reml_dead_line_search"]
    assert dead["evaluated_trial"] is evidence
    if case in {"still_stagnated", "step_rejected", "nonfinite_initial"}:
        assert all(not certified for certified, _ in trial_scores)
    else:
        assert [certified for certified, _ in trial_scores] == [False, True]
        before, after = (value for _, value in trial_scores)
        if case != "later_scorable":  # Only a same-lambda refit measures the correction.
            assert (abs(after - before) < dead["decrease_bar"]) == (
                case not in {"large", "nonfinite_refit"}
            )
    if case == "reactivated":
        assert active_sets == [[False, True], [False, False]]
        assert dead["active_gradient_norm"] == 0.5
    if case == "indefinite":
        assert dead["predicted_decrease"] is None


def _compound_test_never_accepts(monkeypatch) -> None:
    """Force the only stop left to be the Newton step, whatever path a BLAS takes."""
    from superglm.reml import convergence, direct, discrete

    real = convergence.evaluate_reml_candidate

    def never(**kwargs):
        return replace(real(**kwargs), converged=False)

    monkeypatch.setattr(direct, "evaluate_reml_candidate", never)
    monkeypatch.setattr(discrete, "evaluate_reml_candidate", never)


def _fit_informative_fixture(*, discrete: bool, **fit_kwargs) -> SuperGLM:
    frame, y, weights, offset, features = _flat_lambda_fixture(informative_smooths=True)
    model = SuperGLM(family=families.tweedie(p=1.5), features=features, discrete=discrete)
    model.fit_reml(frame, y, sample_weight=weights, offset=offset, **fit_kwargs)
    return model


class TestNewtonStepStop:
    """A fit stops once the Newton step left on its free terms is negligible.

    The step is curvature-scaled, so the test reads the same whatever the size
    of the objective, and fixed-W ``e**-d H <= H' <= e**d H`` bounds what a step
    of ``d`` in log lambda can do to a standard error by ``d / 2``.
    """

    def test_the_bar_is_a_thousandth_unless_the_caller_tightens_the_tolerance(self):
        from superglm.reml.convergence import newton_step_stop_bar

        assert newton_step_stop_bar(1e-9) == pytest.approx(1e-3)
        assert newton_step_stop_bar(1e-6) == pytest.approx(1e-3)
        assert newton_step_stop_bar(1e-12) == pytest.approx(1e-6)

    @pytest.mark.parametrize(
        ("step_left", "taken_step", "settled"),
        [
            pytest.param(1e-6, 1e-3, True, id="fast-contraction"),
            pytest.param(9e-4, 1e-3, False, id="slow-contraction-reads-the-distance"),
            pytest.param(1e-3, 1e-3, False, id="no-contraction"),
            pytest.param(2e-3, 1e-3, False, id="growing"),
        ],
    )
    def test_the_distance_left_follows_the_contraction_rate(self, step_left, taken_step, settled):
        from superglm.reml.convergence import newton_step_settled

        assert newton_step_settled(step_left, taken_step, bar=1e-3) is settled

    @pytest.mark.parametrize(
        ("hessian", "gradient", "resolved"),
        [
            pytest.param(np.diag([2.0, 4.0]), [1e-4, 1e-4], True, id="small-step"),
            pytest.param(np.diag([2.0, 4.0]), [1e-2, 1e-4], False, id="step-above-bar"),
            pytest.param(np.diag([2.0, -4.0]), [1e-4, 1e-4], False, id="indefinite"),
            pytest.param(np.diag([1.0, 1e-14]), [0.0, 0.0], False, id="under-the-floor"),
        ],
    )
    def test_the_step_resolves_only_on_an_unmodified_hessian(self, hessian, gradient, resolved):
        from superglm.reml.convergence import newton_step_resolved

        assert newton_step_resolved(hessian, np.array(gradient), bar=1e-3) is resolved

    def test_a_non_finite_hessian_never_reaches_the_eigensolver(self, monkeypatch):
        """Whether LAPACK raises or returns NaN on it depends on the build."""
        from superglm.reml.convergence import newton_step_resolved

        monkeypatch.setattr(np.linalg, "eigh", lambda *_: pytest.fail("eigh was called"))

        assert newton_step_resolved(np.diag([np.inf, 4.0]), np.zeros(2), bar=1e-3) is False

    @pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
    def test_the_stop_alone_publishes_determined_standard_errors(self, monkeypatch, discrete):
        tight = _fit_informative_fixture(discrete=discrete, reml_tol=1e-11)
        _compound_test_never_accepts(monkeypatch)
        model = _fit_informative_fixture(discrete=discrete)

        diagnostics = model.reml_diagnostics()
        assert diagnostics["converged"] is True
        assert diagnostics["termination_reason"] == "newton_step_tolerance"
        evidence = model.diagnostics()["_model"]["convergence"]["smoothing"]["evidence"]
        assert evidence["test"] == "newton_step"
        assert evidence["remaining_distance"] <= evidence["bar"]
        assert model._reml_profile["reml_newton_step_stop"]["step_left"] <= 1e-3
        se, reference = _standard_errors(model), _standard_errors(tight)
        worst = np.max(np.abs(se - reference) / np.maximum(reference, 1e-300))
        assert worst < model._reml_profile["reml_newton_step_stop"]["bar"]

    def test_the_stop_takes_the_step_it_has_already_paid_for(self, monkeypatch):
        _compound_test_never_accepts(monkeypatch)
        model = _fit_informative_fixture(discrete=False)

        record = model._reml_profile["reml_newton_step_stop"]
        assert record["step_taken"] is True
        assert record["iter"] == model.reml_diagnostics()["n_reml_iter"]
        # The step taken and the step left at the published point are separate readings.
        assert record["taken_step"] <= record["bar"]
        assert record["step_left"] < record["taken_step"]

    @pytest.mark.pins_behaviour
    def test_a_gradient_that_did_not_settle_keeps_searching(self, monkeypatch):
        """Pin continuation past the refused Newton stop, whichever certificate ends the fit."""
        from superglm.reml import direct

        _compound_test_never_accepts(monkeypatch)
        plain = _fit_informative_fixture(discrete=False)._reml_profile["reml_newton_step_stop"]
        real = direct.newton_step_left
        calls = []

        def first_read_refuses(*args, **kwargs):
            calls.append(None)
            return np.inf if len(calls) == 1 else real(*args, **kwargs)

        monkeypatch.setattr(direct, "newton_step_left", first_read_refuses)
        model = _fit_informative_fixture(discrete=False)

        assert calls
        assert model.reml_diagnostics()["n_reml_iter"] > plain["iter"]

    def test_a_frozen_term_that_came_back_to_life_refuses_the_stop(self, monkeypatch):
        """The step reads the free terms only, so a frozen term must still be flat."""
        from superglm.reml import direct

        _compound_test_never_accepts(monkeypatch)
        real = direct.mask_frozen_stop_gradient
        frozen_seen = []

        def live(projected_gradient, previously_frozen, **kwargs):
            stop = real(projected_gradient, previously_frozen, **kwargs)
            if previously_frozen is None or not np.any(previously_frozen):
                return stop
            frozen_seen.append(True)
            return np.where(previously_frozen, 1.0, stop)

        monkeypatch.setattr(direct, "mask_frozen_stop_gradient", live)
        real_resolved = direct.newton_step_resolved
        held = []

        def spy(*args, **kwargs):
            held.append(real_resolved(*args, **kwargs))
            return held[-1]

        monkeypatch.setattr(direct, "newton_step_resolved", spy)
        rng = np.random.default_rng(11)
        n = 4000
        frame = pd.DataFrame({"signal": rng.uniform(size=n), "noise": rng.uniform(size=n)})
        y = rng.poisson(np.exp(0.3 + 0.8 * np.sin(2.0 * np.pi * frame["signal"]))).astype(float)
        features = {name: Spline(kind="cr", k=10) for name in frame.columns}
        model = SuperGLM(family=families.poisson(), features=features)
        model.fit_reml(frame, y, max_reml_iter=14)

        # Only the stop after a taken step leans on an older freeze; a search that
        # cannot verify its step read the freeze at this very candidate.
        assert frozen_seen
        assert any(held)
        assert model._reml_profile.get("reml_newton_step_stop", {}).get("step_taken") is not True

    def test_a_slow_contraction_does_not_stop_on_the_taken_step(self, monkeypatch):
        """The next gradient must show the distance is small, not only the step."""
        from superglm.reml import direct

        _compound_test_never_accepts(monkeypatch)
        real = direct.newton_step_left
        reads = []

        def slow(*args):
            reads.append(None)
            return max(real(*args), 9.9e-4)

        monkeypatch.setattr(direct, "newton_step_left", slow)
        model = _fit_informative_fixture(discrete=False, max_reml_iter=14)

        assert reads
        assert model._reml_profile.get("reml_newton_step_stop", {}).get("step_taken") is not True

    @pytest.mark.pins_behaviour
    def test_a_bound_that_lets_go_refuses_the_stop_on_the_held_hessian(self, monkeypatch):
        """Pin the search reaching the minimum once a bound lets a term go (#735).

        The outer criterion is a quadratic in log lambda about the start, where
        ``z`` sits on the floor with its score pointing out. The first step is
        then a negligible Newton step on ``x`` alone, and the coupling turns the
        score of ``z`` into the box. The held Hessian covers ``x`` only and
        reads no step left there, so a stop that looks no further returns ``z``
        on the floor, 0.05 log units short of the quadratic's minimum. A step
        solved with ``z`` in it, as before the projected step, went straight to
        that minimum; the stop must see score outside its block to keep that.
        """
        from superglm.reml import direct

        rng = np.random.default_rng(11)
        frame = pd.DataFrame({"x": rng.uniform(size=300), "z": rng.uniform(size=300)})
        y = np.sin(6.0 * frame["x"]) + 0.5 * frame["z"] + 0.1 * rng.normal(size=300)
        start = {"x": 1.0, "z": 1e-6}
        score = np.array([-4e-5, 5e-6])
        hessian = np.array([[1.0, -0.25], [-0.25, 0.0626]])
        real_objective, real_gradient = direct.reml_laml_objective, direct.reml_direct_gradient

        def displacement(lambdas):
            return np.array([np.log(lambdas[name] / start[name]) for name in start])

        def objective(*args, **kwargs):
            d = displacement(args[6])
            value = float(score @ d + 0.5 * d @ hessian @ d)
            return replace(real_objective(*args, **kwargs), value=value)

        def gradient(*args, **kwargs):
            real_gradient(*args, **kwargs)
            return score + hessian @ displacement(args[3])

        monkeypatch.setattr(direct, "reml_laml_objective", objective)
        monkeypatch.setattr(direct, "reml_direct_gradient", gradient)
        monkeypatch.setattr(direct, "reml_direct_hessian", lambda *_, **__: hessian.copy())
        monkeypatch.setattr(direct, "reml_w_correction", lambda *_, **__: None)
        model = SuperGLM(
            family="gaussian", features={name: Spline(kind="cr", k=6) for name in frame.columns}
        )
        model.fit_reml(frame, y, lambda2_init=start, reml_tol=1e-9)

        result = model._reml_result
        assert result.lambda_box.floor == start["z"]
        assert result.converged
        np.testing.assert_allclose(
            displacement(result.lambdas), -np.linalg.solve(hessian, score), rtol=0.0, atol=1e-9
        )

    def test_a_search_that_never_contracted_stays_a_failure(self, monkeypatch):
        """A dead search also needs a taken step the small one contracted from."""
        from superglm.reml import direct

        _compound_test_never_accepts(monkeypatch)
        monkeypatch.setattr(
            direct, "classify_dead_feasible_exit", lambda *_, **__: "line_search_failed"
        )
        monkeypatch.setattr(direct, "newton_step_settled", lambda *_, **__: False)
        real_resolved, real_objective = direct.newton_step_resolved, direct.reml_laml_objective
        held = []

        def spy(*args, **kwargs):
            held.append(real_resolved(*args, **kwargs))
            return held[-1]

        def objective(*args, **kwargs):
            evaluation = real_objective(*args, **kwargs)
            return replace(evaluation, value=evaluation.value + 1.0) if any(held) else evaluation

        monkeypatch.setattr(direct, "newton_step_resolved", spy)
        monkeypatch.setattr(direct, "reml_laml_objective", objective)
        model = _fit_informative_fixture(discrete=False)

        assert any(held)
        assert model.reml_diagnostics()["termination_reason"] == "line_search_failed"

    @pytest.mark.parametrize(
        "move",
        ["shoulder", "restoration", "capped", "bound", "freezes", "reactivates", "certificate"],
    )
    def test_dead_search_checks_the_certificate_and_a_valid_newton_predecessor(
        self, monkeypatch, move
    ):
        """The certificate reads first; a remaining failure needs a matching predecessor."""
        from superglm.reml import direct

        _compound_test_never_accepts(monkeypatch)
        monkeypatch.setattr(
            direct,
            "classify_dead_feasible_exit",
            lambda *_, **__: (
                "converged_at_precision" if move == "certificate" else "line_search_failed"
            ),
        )
        real_hessian = direct.reml_direct_hessian
        # Make the current Newton step negligible even after a non-Newton move;
        # the invalid preceding step must still withhold the convergence verdict.
        monkeypatch.setattr(direct, "newton_step_left", lambda *_: 0.0)
        real_freeze, real_objective = direct.freeze_flat_directions, direct.reml_laml_objective
        freezes = []
        real_resolved = direct.newton_step_resolved
        holds = []

        def hessian(*args, **kwargs):
            result = 1e8 * np.eye(real_hessian(*args, **kwargs).shape[0])
            if not freezes and move == "reactivates":
                result[0, 0] = -1e8
            return result

        def resolved(*args, **kwargs):
            result = real_resolved(*args, **kwargs)
            if len(freezes) == 1 and move in {"freezes", "reactivates", "certificate"}:
                # Reach the dead-exit check, rather than the main confirmation.
                result = False
            holds.append((len(freezes), result))
            return result

        def freeze(*args, **kwargs):
            decision = real_freeze(*args, **kwargs)
            shoulder = np.zeros_like(decision.frozen)
            frozen = np.zeros_like(decision.frozen)
            if not freezes and move == "shoulder":
                shoulder[0] = True
            if (len(freezes) == 1 and move in {"freezes", "shoulder"}) or (
                not freezes and move == "reactivates"
            ):
                frozen[0] = True
            freezes.append(None)
            return replace(decision, frozen=frozen, shoulder=shoulder)

        def objective(*args, **kwargs):
            evaluation = real_objective(*args, **kwargs)
            # Accept the first step, then force a dead search at candidate two.
            shift = -1e6 if len(freezes) == 1 else 1e6 if len(freezes) > 1 else 0.0
            return replace(evaluation, value=evaluation.value + shift)

        real_fit = direct.fit_irls_direct
        real_solve = np.linalg.solve
        caps = []

        def solve(matrix, rhs):
            if move == "capped" and len(freezes) == 1 and matrix.shape == (2, 2):
                caps.append(None)
                return np.array([-10.0, -5.5e-4])
            return real_solve(matrix, rhs)

        def fit(*args, **kwargs):
            result, inverse, gram = real_fit(*args, **kwargs)
            context = kwargs.get("debug_context") or {}
            if (
                move == "restoration"
                and context.get("phase") == "line_search"
                and context.get("reml_iteration") == 1
            ):
                result = replace(result, termination_reason="mean_space_boundary")
            return result, inverse, gram

        if move == "bound":
            # The first term is held by a bound throughout and steps onto it first.
            monkeypatch.setattr(
                direct, "bound_held_directions", lambda *_, **__: np.array([True, False])
            )
            monkeypatch.setattr(
                direct,
                "bound_held_step",
                lambda *_, **__: np.array([1e-4 if len(freezes) == 1 else 0.0, 0.0]),
            )
        if move == "restoration":
            from superglm._family_link import FamilyLinkPair

            class BoundaryPair(FamilyLinkPair):
                """The search's pair declares a mean space, as the forced exit's binomial/log."""

                __slots__ = ()

                @property
                def mean_space_violation(self):
                    return lambda *_: False

            monkeypatch.setattr(direct, "pair_of", BoundaryPair)
        monkeypatch.setattr(direct, "freeze_flat_directions", freeze)
        monkeypatch.setattr(direct, "reml_direct_hessian", hessian)
        monkeypatch.setattr(direct, "reml_laml_objective", objective)
        monkeypatch.setattr(direct, "fit_irls_direct", fit)
        monkeypatch.setattr(direct, "newton_step_resolved", resolved)
        monkeypatch.setattr(np.linalg, "solve", solve)
        rng = np.random.default_rng(11)
        frame = pd.DataFrame({"x": rng.uniform(size=400), "z": rng.uniform(size=400)})
        y = rng.poisson(np.exp(0.3 + 0.8 * np.sin(6 * frame["x"]))).astype(float)
        model = SuperGLM(
            family="poisson", features={name: Spline(kind="cr", k=6) for name in frame.columns}
        ).fit_reml(frame, y, max_reml_iter=2)

        assert len(freezes) == 2
        assert (2, True) in holds
        if move == "restoration":
            assert (1, True) in holds
            assert model._reml_profile["reml_mean_space_restorations"] == 1
        elif move == "shoulder":
            assert len(model._reml_profile["reml_shoulder_reads"]) == 1
        elif move == "capped":
            assert caps
        elif move == "bound":
            # A step that moved a bound-held term is never read as Newton's own.
            assert all(candidate != 1 for candidate, _ in holds)
        if move == "certificate":
            assert model.reml_diagnostics()["termination_reason"] == "converged_at_precision"
            assert "reml_newton_step_stop" not in model._reml_profile
        else:
            assert model.reml_diagnostics()["termination_reason"] == "line_search_failed"
            assert not model.reml_diagnostics()["converged"]

    def test_a_step_no_trial_can_verify_stops_where_it_stands(self, monkeypatch):
        """At the noise floor every trial is rejected, which is no evidence against the point."""
        from superglm.reml import direct

        _compound_test_never_accepts(monkeypatch)
        real_resolved, real_objective = direct.newton_step_resolved, direct.reml_laml_objective
        held = []

        def spy(*args, **kwargs):
            held.append(real_resolved(*args, **kwargs))
            return held[-1]

        def objective(*args, **kwargs):
            evaluation = real_objective(*args, **kwargs)
            return replace(evaluation, value=evaluation.value + 1.0) if any(held) else evaluation

        monkeypatch.setattr(direct, "newton_step_resolved", spy)
        monkeypatch.setattr(direct, "reml_laml_objective", objective)
        # The certificate reads first, so force the verdict it cannot settle.
        monkeypatch.setattr(
            direct, "classify_dead_feasible_exit", lambda *_, **__: "line_search_failed"
        )
        model = _fit_informative_fixture(discrete=False)

        assert model.reml_diagnostics()["converged"] is True
        assert model._reml_profile["reml_newton_step_stop"]["step_taken"] is False
        assert model._reml_profile["reml_newton_step_stop"]["taken_step"] is None
        stop = model._reml_profile["reml_newton_step_stop"]
        previous = stop["previous_step"]
        assert 0.0 <= stop["step_left"] < previous
        assert stop["step_left"] / (1.0 - stop["step_left"] / previous) <= stop["bar"]
        # A dead search keeps its evidence record whichever way it ends.
        dead = model._reml_profile["reml_dead_line_search"]
        assert dead["termination_reason"] == "newton_step_tolerance"
        evidence = model.diagnostics()["_model"]["convergence"]["smoothing"]["evidence"]
        assert evidence["test"] == "newton_step"
        assert evidence["step_left"] == stop["step_left"]
        assert evidence["remaining_distance"] <= stop["bar"]

    def test_a_tightened_tolerance_tightens_the_stop(self, monkeypatch):
        _compound_test_never_accepts(monkeypatch)
        model = _fit_informative_fixture(discrete=False, reml_tol=1e-10)

        record = model._reml_profile["reml_newton_step_stop"]
        assert record["bar"] == pytest.approx(1e-4)
        assert record["step_left"] <= 1e-4

    def test_a_cached_weight_fit_waits_for_two_small_steps_running(self, monkeypatch):
        """One working-weight update per step, so one small step can precede a weight move."""
        _compound_test_never_accepts(monkeypatch)
        model = _fit_informative_fixture(discrete=True)

        record = model._reml_profile["reml_newton_step_stop"]
        assert record["previous_step"] <= record["bar"]
        assert record["step_taken"] is False

    def test_a_cached_weight_stop_needs_the_same_free_terms(self, monkeypatch):
        """A newly active smooth has no preceding step on which to read a rate."""
        from superglm.reml import discrete

        _compound_test_never_accepts(monkeypatch)
        monkeypatch.setattr(discrete, "newton_step_stop_bar", lambda *_: 1e9)
        monkeypatch.setattr(discrete, "newton_step_resolved", lambda *_, **__: True)
        monkeypatch.setattr(discrete, "newton_step_settled", lambda *_, **__: True)
        monkeypatch.setattr(
            discrete, "classify_dead_feasible_exit", lambda *_, **__: "line_search_failed"
        )
        real_fit = discrete.fit_irls_direct
        real_freeze = discrete.freeze_flat_directions
        freezes = []

        def fit(*args, **kwargs):
            result, *rest = real_fit(*args, **kwargs)
            if (kwargs.get("debug_context") or {}).get("phase") == "candidate":
                result = replace(result, converged=True)
            return result, *rest

        def freeze(*args, **kwargs):
            decision = real_freeze(*args, **kwargs)
            frozen = np.zeros_like(decision.frozen)
            if not freezes:
                frozen[0] = True
            freezes.append(None)
            return replace(decision, frozen=frozen, shoulder=np.zeros_like(frozen))

        monkeypatch.setattr(discrete, "fit_irls_direct", fit)
        monkeypatch.setattr(discrete, "freeze_flat_directions", freeze)
        rng = np.random.default_rng(11)
        frame = pd.DataFrame({"x": rng.uniform(size=400), "z": rng.uniform(size=400)})
        y = rng.poisson(np.exp(0.3 + 0.8 * np.sin(6 * frame["x"]))).astype(float)
        model = SuperGLM(
            family="poisson",
            features={name: Spline(kind="cr", k=6) for name in frame.columns},
            discrete=True,
        ).fit_reml(frame, y, max_reml_iter=2)

        assert len(freezes) == 2
        assert "reml_newton_step_stop" not in model._reml_profile
        assert not model.reml_diagnostics()["converged"]

    @pytest.mark.pins_behaviour
    def test_a_cached_weight_stop_waits_for_a_settled_working_mode(self, monkeypatch):
        """Small steps at weights still moving prove nothing: the stop waits for a settled mode.

        Each candidate is one working-weight update, and its convergence flag
        says the working model has settled at those lambdas. Every other gate is
        held open, and the candidates read unsettled for three iterations, so the
        stop is the first settled candidate's, the fourth. Mutation: no
        ``candidate_mode_stationary`` gate stops at the second.
        """
        from superglm.reml import discrete

        _compound_test_never_accepts(monkeypatch)
        monkeypatch.setattr(discrete, "newton_step_stop_bar", lambda *_: 1e9)
        monkeypatch.setattr(discrete, "newton_step_resolved", lambda *_, **__: True)
        monkeypatch.setattr(discrete, "newton_step_settled", lambda *_, **__: True)
        real_fit = discrete.fit_irls_direct
        real_freeze = discrete.freeze_flat_directions

        def fit(*args, **kwargs):
            result, *rest = real_fit(*args, **kwargs)
            context = kwargs.get("debug_context") or {}
            if context.get("phase") == "candidate":
                result = replace(result, converged=context["reml_iteration"] > 3)
            return result, *rest

        def freeze(*args, **kwargs):
            decision = real_freeze(*args, **kwargs)
            frozen = np.zeros_like(decision.frozen)
            return replace(decision, frozen=frozen, shoulder=frozen)

        monkeypatch.setattr(discrete, "fit_irls_direct", fit)
        monkeypatch.setattr(discrete, "freeze_flat_directions", freeze)
        rng = np.random.default_rng(3)
        frame = pd.DataFrame({"x": rng.uniform(size=500), "z": rng.uniform(size=500)})
        y = rng.binomial(1, np.exp(-30.0 * (1.0 + 0.95 * np.sin(6.0 * frame["x"])))).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(
                family=families.binomial(),
                link="log",
                discrete=True,
                selection_penalty=0,
                features={name: Spline(kind="cr", k=12) for name in frame.columns},
            ).fit_reml(frame, y, max_reml_iter=10)

        assert model._reml_profile["reml_newton_step_stop"]["iter"] == 4
        assert model.reml_diagnostics()["termination_reason"] == "newton_step_tolerance"
        assert model.reml_diagnostics()["converged"]

    def test_an_uncertified_mode_cannot_stop(self, monkeypatch):
        from superglm.reml import direct

        _compound_test_never_accepts(monkeypatch)
        monkeypatch.setattr(direct, "trial_counts_as_precision_evidence", lambda *_: False)
        model = _fit_informative_fixture(discrete=False, max_reml_iter=12)

        assert model.reml_diagnostics()["termination_reason"] != "newton_step_tolerance"

    @pytest.mark.parametrize("term", ["mains", "re", "splcat", "select"])
    def test_nb2_fits_at_the_line_search_floor_preserve_the_fitted_answer(self, monkeypatch, term):
        """Three stops certify; select's changing free set supplies no contraction."""
        from benchmarks import release_differential

        from superglm.reml import direct

        def fit():
            return release_differential.run_glm(
                "nb2auto", "log", "sparse", term, "exact", "fit_reml"
            )

        record = fit()
        monkeypatch.setattr(direct, "newton_step_resolved", lambda *_, **__: False)
        reference = fit()

        if term != "select":
            assert record["converged"] is True
        assert record["edf"] == pytest.approx(reference["edf"], rel=1e-3)
        assert record["objective"] == pytest.approx(reference["objective"], rel=1e-6)
        assert record["test_deviance"] == pytest.approx(reference["test_deviance"], rel=1e-3)

    def test_a_stopped_search_reads_as_converged_and_in_words(self):
        from superglm.diagnostics.convergence import _REML_CONVERGED_REASONS
        from superglm.editor.diagnose import _stop_text

        assert "newton_step_tolerance" in _REML_CONVERGED_REASONS
        assert _stop_text("newton_step_tolerance") == (
            "the next step would change the smoothing parameters by less than the set tolerance"
        )
