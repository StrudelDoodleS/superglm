"""Tweedie profile likelihood: density checks, p estimation and publication."""

import inspect
import math
import pickle
import re
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

import superglm.profiling.tweedie as tweedie_module
from superglm import Categorical, RandomEffect, SuperGLM, generate_tweedie_cpg, tweedie_logpdf
from superglm.distributions import Tweedie as TweedieDistribution
from superglm.distributions import clip_mu
from superglm.features.interaction import TensorInteraction
from superglm.features.numeric import Numeric
from superglm.features.spline import Spline
from superglm.links import LogLink, stabilize_eta
from superglm.model import fit_ops as fit_ops_module
from superglm.model import profile_ops as profile_ops_module
from superglm.penalties.base import penalty_has_targets
from superglm.penalties.group_lasso import GroupLasso
from superglm.profiling._scalar import Interval, RecordedObjective
from superglm.profiling.tweedie import TweedieProfileResult, profile_phi_at, search_power
from superglm.solvers.pirls import PIRLSResult


def _generate_weighted_tweedie(mu, phi, p, weights, rng):
    """Simulate Tweedie responses under the prior-weight convention phi / w."""
    mu = np.asarray(mu, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    return generate_tweedie_cpg(len(mu), mu=mu, phi=phi / weights, p=p, rng=rng)


def _profile_solver_result(dm, *, effective_df=1.0):
    """Minimal converged solver result for one-point profile dispatch spies."""
    return SimpleNamespace(
        beta=np.zeros(dm.shape[1], dtype=np.float64),
        intercept=0.0,
        effective_df=effective_df,
        n_iter=1,
        converged=True,
        iteration_log=[],
    )


def _snapshot_fitted_model(model, X, *, offset=None):
    """Capture exact caller state plus important top-level object identities."""
    prediction = model.predict(X, offset=offset).copy()
    return {
        "prediction": prediction,
        "identity": {name: id(value) for name, value in model.__dict__.items()},
        "state": pickle.dumps(model.__dict__, protocol=5),
    }


def _assert_fitted_model_unchanged(model, X, snapshot, *, offset=None):
    """Assert profiling preserved values, aliases, caches, and predictions."""
    np.testing.assert_allclose(model.predict(X, offset=offset), snapshot["prediction"])
    assert {name: id(value) for name, value in model.__dict__.items()} == snapshot["identity"]
    assert pickle.dumps(model.__dict__, protocol=5) == snapshot["state"]


# =====================================================================
# TestGenerateTweedieCPG
# =====================================================================


class TestGenerateTweedieCPG:
    def test_heterogeneous_mu(self):
        rng = np.random.default_rng(42)
        mu = rng.uniform(5, 50, size=10_000)
        y = generate_tweedie_cpg(10_000, mu=mu, phi=3.0, p=1.6, rng=rng)
        assert y.shape == (10_000,)
        assert np.all(y >= 0)

    @pytest.mark.slow
    def test_insurance_like(self):
        """High zero-rate typical of motor insurance claims."""
        rng = np.random.default_rng(42)
        mu, phi, p = 341.0, 30_000.0, 1.89
        y = generate_tweedie_cpg(100_000, mu=mu, phi=phi, p=p, rng=rng)
        lam = mu ** (2 - p) / ((2 - p) * phi)
        expected_zero = np.exp(-lam)
        actual_zero = np.mean(y == 0)
        np.testing.assert_allclose(actual_zero, expected_zero, atol=0.01)

    @pytest.mark.parametrize(
        ("poisson", "gamma", "message"),
        [
            # Fractional counts are no Poisson draw.
            (lambda lam: lam, None, "rng.poisson"),
            # One count broadcast over every row.
            (lambda lam: np.int64(1), None, "rng.poisson"),
            # One Gamma draw broadcast over every positive row.
            (lambda lam: np.ones(lam.shape, dtype=np.int64), lambda k, scale: 1.0, "rng.gamma"),
        ],
    )
    def test_a_supplied_sampler_that_does_not_draw_per_row_is_refused(
        self, poisson, gamma, message
    ):
        real = np.random.default_rng(0)
        rng = SimpleNamespace(poisson=poisson, gamma=gamma or real.gamma)
        with pytest.raises(RuntimeError, match=message):
            generate_tweedie_cpg(5, mu=2.0, phi=1.5, p=1.5, rng=rng)


# =====================================================================
# TestTweedieLogpdf
# =====================================================================


class TestTweedieLogpdf:
    def test_zero_obs_point_mass(self):
        """y=0 formula: logpdf = -mu^(2-p) / ((2-p) * phi)."""
        y = np.array([0.0, 0.0])
        mu = np.array([5.0, 10.0])
        phi, p = 2.0, 1.5
        result = tweedie_logpdf(y, mu, phi, p)
        expected = -np.power(mu, 2 - p) / ((2 - p) * phi)
        np.testing.assert_allclose(result, expected, rtol=1e-12)

    def test_logpdf_finite_positive(self):
        """All logpdf values should be finite for y > 0 from CPG."""
        rng = np.random.default_rng(42)
        mu_val, phi, p = 10.0, 3.0, 1.6
        y = generate_tweedie_cpg(5_000, mu=mu_val, phi=phi, p=p, rng=rng)
        pos = y > 0
        mu = np.full_like(y, mu_val)
        lp = tweedie_logpdf(y[pos], mu[pos], phi, p)
        assert np.all(np.isfinite(lp))

    def test_nll_minimized_at_true_mu(self):
        """NLL should be lower at the true mu than at a wrong mu."""
        rng = np.random.default_rng(42)
        mu_true, phi, p = 10.0, 3.0, 1.6
        y = generate_tweedie_cpg(10_000, mu=mu_true, phi=phi, p=p, rng=rng)
        mu_arr_true = np.full_like(y, mu_true)
        mu_arr_wrong = np.full_like(y, 20.0)
        nll_true = -np.mean(tweedie_logpdf(y, mu_arr_true, phi, p))
        nll_wrong = -np.mean(tweedie_logpdf(y, mu_arr_wrong, phi, p))
        assert nll_true < nll_wrong

    def test_weights_scale_phi(self):
        """logpdf(y, mu, phi, p, weights=2) == logpdf(y, mu, phi/2, p)."""
        rng = np.random.default_rng(42)
        y = generate_tweedie_cpg(1_000, mu=10.0, phi=3.0, p=1.6, rng=rng)
        mu = np.full_like(y, 10.0)
        phi, p = 3.0, 1.6

        lp_weighted = tweedie_logpdf(y, mu, phi, p, weights=np.full_like(y, 2.0))
        lp_half_phi = tweedie_logpdf(y, mu, phi / 2.0, p)
        np.testing.assert_allclose(lp_weighted, lp_half_phi, rtol=1e-10)

    def test_distribution_log_likelihood_matches_weighted_logpdf(self):
        """Tweedie.log_likelihood should sum weighted logpdf once, not twice."""
        rng = np.random.default_rng(123)
        n = 2_000
        mu = np.full(n, 10.0)
        weights = rng.uniform(0.5, 2.0, n)
        phi, p = 3.0, 1.6
        y = _generate_weighted_tweedie(mu, phi, p, weights, rng)

        dist = TweedieDistribution(p)
        ll_direct = float(np.sum(tweedie_logpdf(y, mu, phi, p, weights=weights)))
        ll_dist = dist.log_likelihood(y, mu, weights, phi=phi)
        np.testing.assert_allclose(ll_dist, ll_direct, rtol=1e-10)

    @pytest.mark.parametrize(
        "invalid_weight",
        [
            pytest.param(0.0, id="zero"),
            pytest.param(-1.0, id="negative"),
            pytest.param(np.nan, id="nan"),
            pytest.param(np.inf, id="inf"),
        ],
    )
    def test_invalid_weight_value_is_rejected(self, invalid_weight):
        y = np.array([0.0, 1.0, 2.0])
        mu = np.array([1.0, 1.5, 2.5])
        weights = np.array([1.0, invalid_weight, 1.0])

        with pytest.raises(ValueError, match="weights must be finite and strictly positive"):
            tweedie_logpdf(y, mu, 2.0, 1.5, weights=weights)

    @pytest.mark.parametrize(
        "invalid_weights",
        [
            pytest.param(np.ones((3, 1)), id="two-dimensional"),
            pytest.param(np.ones(2), id="mismatched-length"),
        ],
    )
    def test_invalid_weight_shape_is_rejected(self, invalid_weights):
        y = np.array([0.0, 1.0, 2.0])
        mu = np.array([1.0, 1.5, 2.5])

        with pytest.raises(ValueError, match="one-dimensional with the same shape"):
            tweedie_logpdf(y, mu, 2.0, 1.5, weights=invalid_weights)

    @pytest.mark.parametrize(
        "invalid_y",
        [
            pytest.param(-1.0, id="negative"),
            pytest.param(np.nan, id="nan"),
            pytest.param(np.inf, id="inf"),
        ],
    )
    def test_invalid_input_y_is_rejected(self, invalid_y):
        y = np.array([0.0, invalid_y, 2.0])
        mu = np.array([1.0, 1.5, 2.5])

        with pytest.raises(ValueError, match="y must be finite and non-negative"):
            tweedie_logpdf(y, mu, 2.0, 1.5)

    @pytest.mark.parametrize(
        "invalid_mu",
        [
            pytest.param(0.0, id="zero"),
            pytest.param(-1.0, id="negative"),
            pytest.param(np.nan, id="nan"),
            pytest.param(np.inf, id="inf"),
        ],
    )
    def test_invalid_input_mu_is_rejected(self, invalid_mu):
        y = np.array([0.0, 1.0, 2.0])
        mu = np.array([1.0, invalid_mu, 2.5])

        with pytest.raises(ValueError, match="mu must be finite and strictly positive"):
            tweedie_logpdf(y, mu, 2.0, 1.5)

    @pytest.mark.parametrize(
        "invalid_p",
        [
            pytest.param(1.0, id="lower-bound"),
            pytest.param(2.0, id="upper-bound"),
            pytest.param(np.nan, id="nan"),
            pytest.param(np.inf, id="inf"),
        ],
    )
    def test_invalid_input_p_is_rejected(self, invalid_p):
        y = np.array([0.0, 1.0, 2.0])
        mu = np.array([1.0, 1.5, 2.5])

        with pytest.raises(ValueError, match="p must be in the open interval"):
            tweedie_logpdf(y, mu, 2.0, invalid_p)

    @pytest.mark.parametrize(
        ("y", "mu"),
        [
            pytest.param(np.array([0.0, 1.0, 2.0]), np.ones(2), id="different-lengths"),
            pytest.param(np.array([[0.0], [1.0]]), np.ones((2, 1)), id="two-dimensional"),
        ],
    )
    def test_invalid_input_y_mu_shape_is_rejected(self, y, mu):
        with pytest.raises(ValueError, match="one-dimensional with the same shape"):
            tweedie_logpdf(y, mu, 2.0, 1.5)

    @pytest.mark.parametrize(
        "invalid_phi",
        [
            pytest.param(0.0, id="zero"),
            pytest.param(-1.0, id="negative"),
            pytest.param(np.nan, id="nan"),
            pytest.param(np.inf, id="inf"),
        ],
    )
    def test_invalid_input_phi_is_rejected(self, invalid_phi):
        y = np.array([0.0, 1.0, 2.0])
        mu = np.array([1.0, 1.5, 2.5])

        with pytest.raises(ValueError, match="phi must be finite and strictly positive"):
            tweedie_logpdf(y, mu, invalid_phi, 1.5)


# =====================================================================
# TestMaximumLikelihoodPhi
# =====================================================================


class TestMaximumLikelihoodPhi:
    """The dispersion at a known mean is the maximiser of the density's likelihood."""

    def test_weighted_phi_recovery(self):
        rng = np.random.default_rng(123)
        n = 12_000
        mu = np.full(n, 10.0)
        phi_true, p = 3.0, 1.6
        weights = rng.uniform(0.5, 2.0, n)
        y = _generate_weighted_tweedie(mu, phi_true, p, weights, rng)

        phi_hat = profile_phi_at(y, mu, weights, p).phi
        np.testing.assert_allclose(phi_hat, phi_true, rtol=0.12)

    def test_mle_phi_recovery(self):
        rng = np.random.default_rng(456)
        n = 20_000
        mu = np.full(n, 10.0)
        phi_true, p = 3.0, 1.6
        y = generate_tweedie_cpg(n, mu=mu, phi=phi_true, p=p, rng=rng)

        phi_hat = profile_phi_at(y, mu, np.ones(n), p).phi
        np.testing.assert_allclose(phi_hat, phi_true, rtol=0.12)

    def test_near_one_multimodal_dispersion_reaches_the_global_minimum(self):
        """The Newton root from the saddlepoint start is the local minimum at phi = 35.94."""
        p = 1.0181533410437358
        y = np.array([1.81787899, 11275.9262, 0.0, 0.00306563885, 0.0000232882792, 1.18207511])
        mu = np.array(
            [0.0000253947806, 44091.7359, 198.869667, 0.000051937831, 331.859132, 0.0054422757]
        )
        weights = np.array(
            [83.2444169, 0.17590785, 2.31976211, 463.433307, 2.50852264, 0.416322332]
        )

        solved = profile_phi_at(y, mu, weights, p)

        # Master's pinned global optimum of the exact profile.
        np.testing.assert_allclose(solved.phi, 31.731271940671984, rtol=2e-7)
        np.testing.assert_allclose(solved.criterion / y.size, 185.18683913586867, atol=1e-9)

    def test_a_power_too_close_to_one_is_skipped_as_infeasible(self):
        """The power search routes around a power whose phi profile it cannot search."""
        import pandas as pd

        from superglm.profiling.tweedie import _PowerProfile

        rng = np.random.default_rng(1)
        x = rng.normal(size=400)
        y = rng.poisson(np.exp(0.3 + 0.2 * x)).astype(float)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5), selection_penalty=0, features={"x": Numeric()}
        )
        profile = _PowerProfile(model, pd.DataFrame({"x": x}), y, np.ones(y.size), None, "fit")
        assert profile(1.0 + 1e-8) == math.inf
        assert "too close to 1" in profile.infeasible[1.0 + 1e-8]

    def test_a_reml_candidate_too_close_to_one_is_skipped_as_infeasible(self):
        """The refusal rises from inside the candidate's fit_reml, through its scale term."""
        import pandas as pd

        from superglm.features.spline import Spline
        from superglm.profiling.tweedie import _PowerProfile

        rng = np.random.default_rng(1)
        x = rng.uniform(0.0, 1.0, 400)
        y = rng.poisson(np.exp(0.3 + 0.4 * np.sin(4 * x))).astype(float)
        model = SuperGLM(family=TweedieDistribution(p=1.5), features={"x": Spline(n_knots=6)})
        frame = pd.DataFrame({"x": x})
        profile = _PowerProfile(model, frame, y, np.ones(y.size), None, "fit_reml")
        assert profile(1.0 + 1e-8) == math.inf
        assert "too close to 1" in profile.infeasible[1.0 + 1e-8]

    def test_a_reml_candidate_with_an_uncertified_terminal_qp_refit_is_infeasible(
        self, monkeypatch
    ):
        """A QP-constrained candidate whose terminal refit has no KKT certificate is routed around.

        fit_reml publishes that fit as not converged
        (``terminal_refit_termination="constraint_kkt_incomplete"``). Its
        constrained mode is not certified optimal, so it has no REML objective
        to rank the power by, and the search scores the power infeasible, as it
        did while finalize raised. Mutation check: without the routing in
        ``_PowerProfile._fit_reml`` the power is scored with a finite NLL.
        """
        from dataclasses import replace

        from superglm import Constraint
        from superglm.model import reml_finalize
        from superglm.profiling.tweedie import _PowerProfile

        def uncertified_terminal(work_model, *, qp_saved_state, pirls_result, **_kwargs):
            reml_finalize.restore_qp_group_state(work_model, qp_saved_state)
            return replace(
                pirls_result, converged=False, termination_reason="constraint_kkt_incomplete"
            )

        monkeypatch.setattr(reml_finalize, "maybe_qp_passthrough_refit", uncertified_terminal)
        rng = np.random.default_rng(1)
        x = rng.uniform(0.0, 1.0, 400)
        y = rng.poisson(np.exp(0.3 + 0.8 * x)).astype(float)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0.0,
            features={"x": Spline(kind="cr", k=8, constraint=Constraint.fit.increasing)},
        )
        profile = _PowerProfile(model, pd.DataFrame({"x": x}), y, np.ones(y.size), None, "fit_reml")
        assert profile(1.5) == math.inf
        assert 1.5 not in profile.candidates
        assert "KKT certificate" in profile.infeasible[1.5]

    def test_a_fixed_lambda_uncertified_qp_has_no_power_score(self, monkeypatch):
        from dataclasses import replace

        from superglm import Constraint, LambdaPolicy
        from superglm.profiling.tweedie import _PowerProfile

        x = np.linspace(0.0, 1.0, 100)
        y = np.random.default_rng(8).poisson(np.exp(x)).astype(float)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={
                "x": Spline(
                    kind="cr",
                    k=6,
                    constraint=Constraint.fit.increasing,
                    lambda_policy=LambdaPolicy.fixed(1.0),
                )
            },
        )
        profile = _PowerProfile(model, pd.DataFrame({"x": x}), y, np.ones(len(y)), None, "fit_reml")
        fit = profile.clone.fit_reml

        def publish_uncertified(*args, **kwargs):
            fit(*args, **kwargs)
            clone = profile.clone
            assert clone._reml_result is None
            clone._result = replace(
                clone.result, converged=False, termination_reason="constraint_kkt_incomplete"
            )

        monkeypatch.setattr(profile.clone, "fit_reml", publish_uncertified)
        assert profile(1.5) == math.inf
        assert 1.5 not in profile.candidates
        assert "KKT certificate" in profile.infeasible[1.5]

    def test_a_search_with_every_power_refused_names_the_refusal_not_reml(self):
        """Both bounds and every Brent point sit too close to 1 under plain ML fits."""
        import pandas as pd

        rng = np.random.default_rng(1)
        x = rng.normal(size=400)
        y = rng.poisson(np.exp(0.3 + 0.2 * x)).astype(float)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5), selection_penalty=0, features={"x": Numeric()}
        )
        with pytest.raises(RuntimeError, match="No evaluated power") as raised:
            model.estimate_p(
                pd.DataFrame({"x": x}), y, fit_mode="fit", p_bounds=(1 + 1e-9, 1 + 1e-8)
            )
        assert "too close to 1" in str(raised.value)
        assert "REML" not in str(raised.value)

    def test_an_unconverged_winner_still_gets_an_interval_with_a_caution(self):
        """One coefficient iteration per candidate, at a tolerance one cannot meet even from
        the previous candidate's warm start: p_hat's profile value is no optimum."""
        import pandas as pd

        rng = np.random.default_rng(3)
        x = rng.normal(size=500)
        y = generate_tweedie_cpg(500, np.exp(0.5 + 0.8 * x), 1.2, 1.5, rng=rng)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x": Numeric()},
            max_iter=1,
            tol=1e-12,
        )
        with pytest.warns(UserWarning, match="raise max_iter"):
            result = model.estimate_p(pd.DataFrame({"x": x}), y, ci_alpha=0.05)
        assert not result.converged
        # Recorded once each, however often the interval is read: the winner's
        # caution, and the interval's own for the powers it evaluated.
        for caution in ("rests on a coefficient fit", "interval rests on coefficient fits at p="):
            assert sum(caution in message for message in result.warnings) == 1
        with pytest.warns(UserWarning, match="raise max_iter"):
            interval = result.interval(0.05)
        for caution in ("rests on a coefficient fit", "interval rests on coefficient fits at p="):
            assert sum(caution in message for message in result.warnings) == 1
        assert interval.lower < result.p_hat < interval.upper
        # Reports show the interval with its caution, not as plainly available.
        from superglm.profiling._reporting import cached_tweedie_profile_ci

        assert cached_tweedie_profile_ci(result, 0.05)[1] == "caution"
        assert "] caution" in str(model.summary())

    @staticmethod
    def _settled_search(tol=1e-6):
        import pandas as pd

        rng = np.random.default_rng(3)
        x = rng.normal(size=500)
        y = generate_tweedie_cpg(500, np.exp(0.5 + 0.8 * x), 1.2, 1.5, rng=rng)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x": Numeric()},
            tol=tol,
        )
        result = model.estimate_p(pd.DataFrame({"x": x}), y)
        assert result.converged and not result.warnings
        return result

    def test_an_interval_resting_on_unsettled_probe_fits_says_so(self):
        """The winner settled; only the powers the interval evaluates later do not."""
        from superglm.profiling._reporting import cached_tweedie_profile_ci

        result = self._settled_search()
        profile = result._objective._objective
        fit = profile._fit

        def stopped_short(p):
            mu, _, reml = fit(p)
            return mu, False, reml

        profile._fit = stopped_short
        with pytest.warns(UserWarning, match="interval rests on coefficient fits at p="):
            result.interval(0.05)
        assert cached_tweedie_profile_ci(result, 0.05)[1] == "caution"
        # The estimate's own caution stays absent: the winner did settle.
        assert result._caution is None

    def test_an_interval_that_finds_a_lower_power_is_inverted_from_it(self):
        """A searched point below p_hat's value makes p_hat a local minimum only."""
        from superglm.profiling._reporting import cached_tweedie_profile_ci

        result = self._settled_search()
        lower = result.p_hat + 0.05
        # As if an interval's evaluation had found it: below p_hat's value by more
        # than the two fits' tolerances resolve.
        result._candidates[lower] = result._candidates[result.p_hat]
        assert 1e-4 > 2.0 * result._evaluation_error(result.p_hat)
        result._objective.values[lower] = result.search_nll - 1e-4
        with pytest.warns(UserWarning, match=f"found p={lower:.6g} below p_hat"):
            interval = result.interval(0.05)
        assert interval.lower < lower < interval.upper
        assert cached_tweedie_profile_ci(result, 0.05)[1] == "caution"

    def test_a_lower_power_within_the_fits_error_changes_nothing(self):
        """A drop within the candidate fits' tolerances is refitted from cold, which shows
        it is evaluation error: the power lies above p_hat."""
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from superglm.profiling._reporting import cached_tweedie_profile_ci

        expected = self._settled_search().interval(0.05)
        result = self._settled_search()
        profile = result._objective._objective
        lower = result.p_hat + 0.05
        # Two Fisher-scoring fits erring in opposite directions by the worst
        # measured for their route, 9.0e-4 of the certificate each.
        certificate = profile.clone._tol * (1.0 + abs(profile.n * result.search_nll)) / profile.n
        result._candidates[lower] = result._candidates[result.p_hat]
        result._objective.values[lower] = result.search_nll - 2.0 * 9.0e-4 * certificate
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            interval = result.interval(0.05)
        assert interval == expected
        assert set(result._refits) == {result.p_hat, lower}
        assert result._ci_cautions[0.05] == []
        assert cached_tweedie_profile_ci(result, 0.05)[1] == "available"
        # The plot measures from p_hat as well, the point the shaded interval is inverted from.
        ax = result.profile_plot(0.05)
        powers, statistic = ax.lines[0].get_data()
        assert statistic[list(powers).index(result.p_hat)] == 0.0
        plt.close(ax.figure)

    def test_a_lower_power_the_refits_cannot_tell_from_p_hat_leaves_p_hat_with_a_caution(
        self, monkeypatch
    ):
        """Refits that cannot tell the two powers apart decide nothing: the interval stays
        inverted from p_hat and says that the fits cannot confirm it is the minimum."""
        from superglm.profiling._reporting import cached_tweedie_profile_ci

        expected = self._settled_search().interval(0.05)
        result = self._settled_search()
        profile = result._objective._objective
        lower = result.p_hat + 0.05
        result._candidates[lower] = result._candidates[result.p_hat]
        # Within the pair's bounds, so both powers are refitted; forced to a tie.
        result._objective.values[lower] = result.search_nll - result._evaluation_error(lower)
        monkeypatch.setattr(profile, "refit", lambda p, tol: (result.search_nll, 1.0))
        caution = "the fits cannot confirm that p_hat is not the minimum, so the interval is"
        with pytest.warns(UserWarning, match=caution):
            interval = result.interval(0.05)
        assert interval == expected
        assert cached_tweedie_profile_ci(result, 0.05)[1] == "caution"

    def test_a_fit_that_did_not_converge_is_refitted_however_far_its_value_drops(self):
        """A recorded value whose fit did not converge bounds nothing, so a drop ten times
        its nominal bound is refitted, not taken as real: the refits put the planted
        power above p_hat, and the interval stays inverted from p_hat."""
        expected = self._settled_search().interval(0.05)
        result = self._settled_search()
        lower = result.p_hat + 0.05
        unsettled = replace(result._candidates[result.p_hat], pirls_converged=False)
        result._candidates[result.p_hat] = result._candidates[lower] = unsettled
        result._objective.values[lower] = result.search_nll - 10.0 * unsettled.error
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            interval = result.interval(0.05)
        assert set(result._refits) == {result.p_hat, lower}
        assert result._ci_centres[0.05] == (result.p_hat, result.search_nll)
        assert result._ci_cautions[0.05] == []
        assert interval == expected

    def test_a_refit_that_did_not_converge_is_tried_again_by_the_next_interval(self, monkeypatch):
        """A refit that did not converge bounds nothing, so it is not kept: the next
        interval refits both powers, and refits that converge decide."""
        unplanted = self._settled_search()
        unplanted.interval(0.05)
        expected = unplanted.interval(0.1)
        result = self._settled_search()
        profile = result._objective._objective
        lower = result.p_hat + 0.05
        result._candidates[lower] = result._candidates[result.p_hat]
        # Within the pair's bounds, so both powers are refitted.
        result._objective.values[lower] = result.search_nll - result._evaluation_error(lower)
        refit, failing = profile.refit, [True]
        monkeypatch.setattr(
            profile, "refit", lambda p, tol: (math.nan, math.inf) if failing[0] else refit(p, tol)
        )
        with pytest.warns(UserWarning, match="to tell the two apart did not converge"):
            result.interval(0.05)
        assert result._refits == {}

        failing[0] = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            interval = result.interval(0.1)
        assert set(result._refits) == {result.p_hat, lower}
        assert result._ci_cautions[0.1] == []
        assert interval == expected

    def test_an_interval_out_of_re_centrings_says_a_lower_power_remains(self, monkeypatch):
        from superglm.profiling import _scalar
        from superglm.profiling._reporting import cached_tweedie_profile_ci

        monkeypatch.setattr(_scalar, "_MAX_RECENTRINGS", 0)
        result = self._settled_search()
        profile = result._objective._objective

        def reads_low_once(p):
            # The interval's first fit reads below p_hat by more than the fits resolve.
            profile(p)
            result._objective._objective = profile
            return result.search_nll - 1e-4

        result._objective._objective = reads_low_once
        stopped = rf"stopped re-centring with p=\S+ still below p={result.p_hat:.6g}"
        with pytest.warns(UserWarning, match=stopped):
            result.interval(0.05)
        # Inverted from p_hat, which the interval never left.
        assert not any("below p_hat" in message for message in result.warnings)
        assert cached_tweedie_profile_ci(result, 0.05)[1] == "caution"

    def test_a_material_lower_power_on_a_fisher_scoring_fit_moves_the_centre(self):
        """Fisher-scoring values err far below the REML ratio's allowance, so a drop of
        0.5 in the statistic, about an eighth of the 95% cutoff, is resolved there."""
        from superglm.profiling._reporting import cached_tweedie_profile_ci

        result = self._settled_search(tol=1e-4)
        lower, drop = result.p_hat + 0.05, 0.5
        result._candidates[lower] = result._candidates[result.p_hat]
        result._objective.values[lower] = result.search_nll - drop / (2.0 * result._ll_scale)
        resolved = 2.0 * result._ll_scale * 2.0 * result._candidates[result.p_hat].error
        # The candidate ratio would have left it to refits on this book.
        ratio = tweedie_module._CANDIDATE_ERROR_RATIO / tweedie_module._SCORING_ERROR_RATIO
        assert resolved < drop < ratio * resolved
        caution = f"by {drop:.3g} in the likelihood-ratio statistic, more than its fits resolve"
        with pytest.warns(UserWarning, match=re.escape(caution)):
            interval = result.interval(0.05)
        # Decided by the recorded values: a refit would have shown this drop is planted.
        assert result._refits == {}
        assert interval.lower < lower < interval.upper
        assert cached_tweedie_profile_ci(result, 0.05)[1] == "caution"

    @staticmethod
    def _premium_book():
        """Pure premium over exposure with a random brand intercept, the freMTPL2
        witness's model on 4,000 policies, a third of them with claims."""
        rng = np.random.default_rng(4)
        brand = rng.integers(0, 20, 4000)
        effect = rng.normal(0.0, 0.3, 20)
        exposure = rng.uniform(0.1, 1.0, 4000)
        mu = 800.0 * np.exp(effect)[brand]
        y = generate_tweedie_cpg(4000, mu, 100.0, 1.55, rng=rng) / exposure
        return pd.DataFrame({"brand": np.char.add("B", brand.astype(str))}), y, exposure

    def _premium_profile(self, currency, **search):
        frame, y, exposure = self._premium_book()
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            features={"brand": RandomEffect()},
            selection_penalty=0,
            tol=1e-10,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model.estimate_p(
                frame, currency * y, sample_weight=exposure, fit_mode="reml", **search
            )
            return result, result.interval(0.05)

    @staticmethod
    def _plotted(result, alpha=0.05):
        """The plot's centre line and its statistic at each evaluated power."""
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ax = result.profile_plot(alpha)
        powers, statistic = ax.lines[0].get_data()
        centre = ax.lines[2].get_xdata()[0]
        plt.close(ax.figure)
        return centre, dict(zip(powers, statistic, strict=True))

    def _premium_search(self, currency):
        """The premium book's searched profile in ``currency``, before any interval."""
        frame, y, exposure = self._premium_book()
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            features={"brand": RandomEffect()},
            selection_penalty=0,
            tol=1e-10,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.estimate_p(frame, currency * y, sample_weight=exposure, fit_mode="reml")

    @staticmethod
    def _pair_bound(result):
        """Two candidates' summed bounds at p_hat's error, in the likelihood-ratio statistic."""
        return 2.0 * result._ll_scale * 2.0 * result._candidates[result.p_hat].error

    @staticmethod
    def _plant_lower(result, drop, offset, *, converged=True):
        """Record a power ``offset`` below p_hat, ``drop`` below it in the statistic, with
        p_hat's fit record (its error bound; marked unsettled unless ``converged``)."""
        p_low = result.p_hat - offset
        candidate = result._candidates[result.p_hat]
        if not converged:
            candidate = replace(candidate, pirls_converged=False)
            result._candidates[result.p_hat] = candidate
        result._candidates[p_low] = candidate
        result._objective.values[p_low] = result.search_nll - drop / (2.0 * result._ll_scale)
        return p_low

    @staticmethod
    def _drive_refits(result, planted=None, *, converged=True):
        """Run the profile's real refits, recording each (p, tol), but report ``planted``
        values where given, and no bound (inf) unless ``converged``. Undo with
        ``del result._objective._objective.refit``."""
        profile = result._objective._objective
        real = type(profile).refit.__get__(profile)
        calls = []

        def refit(p, tol):
            calls.append((p, tol))
            nll, error = real(p, tol)
            return (planted or {}).get(p, nll), error if converged else math.inf

        profile.refit = refit
        return calls

    @staticmethod
    def _expected_refit_tol(result, p_low):
        """The tolerance `_refined_value` asks of a refit to a quarter of the planted drop:
        linear in its fit's tolerance, never looser than the candidate's own."""
        tolerance = result._objective._objective.tolerance
        target = (result.search_nll - result._objective.values[p_low]) / 4.0
        wanted = tolerance * target / result._candidates[result.p_hat].error
        return min(max(tweedie_module._REFIT_TOL_FLOOR, wanted), tolerance)

    @staticmethod
    def _assert_rooted(result, alpha):
        """Each end is a root of the statistic measured from the recorded centre, to the
        rooting tolerance times the secant slope to the end's bracket partner (an upper
        bound on the slope there for a profile convex beyond its centre)."""
        centre, centre_nll = result._ci_centres[alpha]
        interval = result._ci_cache[alpha]
        assert not (interval.lower_censored or interval.upper_censored)
        assert interval.lower < centre < interval.upper
        values = result._objective.values
        cutoff = chi2.isf(alpha, 1)

        def statistic(p):
            return 2.0 * result._ll_scale * (values[p] - centre_nll)

        for end, outward in ((interval.lower, -1.0), (interval.upper, 1.0)):
            partner = min(
                (p for p in values if (p - end) * outward > 0.0 and math.isfinite(values[p])),
                key=lambda p: abs(p - end),
            )
            slope = abs(statistic(partner) - statistic(end)) / abs(partner - end)
            assert abs(statistic(end) - cutoff) <= 2.0 * slope * tweedie_module._CI_XTOL

    def test_a_lower_power_moves_the_interval_alike_in_euros_and_cents(self, monkeypatch):
        """Cents add n_positive log 100 to the NLL and the REML objective at every power,
        which no likelihood ratio sees but the candidate fits' bounds, read from each
        REML stop's level, do: the cents bounds are the wider.  A power planted below
        p_hat by a drop between the two units' pair bounds (their geometric mean, a
        deliberate margin to each) is resolved by the euros bounds alone and needs
        refits in cents; the refits run for real, at the tolerance a quarter of the
        drop asks, and report the planted value at the lower power, so they confirm
        it.  Both intervals are then inverted from that power, rooted on the real
        profile, and agree to their rooting; each says once that it moved.  Mutation
        check: an interval without refits (``_refiner`` returning None, the rule before
        #672) inverts the cents interval from p_hat."""
        # Force the full interval walk (used after an infeasible power or censored surrogate end).
        monkeypatch.setattr(tweedie_module._PowerProfile, "near", lambda *_: None)
        euros, cents = self._premium_search(1.0), self._premium_search(100.0)
        assert self._pair_bound(euros) < self._pair_bound(cents)
        drop = math.sqrt(self._pair_bound(euros) * self._pair_bound(cents))
        received, calls, lows = [], {}, {}
        fit_reml = SuperGLM.fit_reml

        def spy(model, *args, reml_tol=None, pirls_tol=None, **kwargs):
            received.append((reml_tol, pirls_tol))
            return fit_reml(model, *args, reml_tol=reml_tol, pirls_tol=pirls_tol, **kwargs)

        for name, result in (("euros", euros), ("cents", cents)):
            lows[name] = self._plant_lower(result, drop, 0.01)
            planted = {lows[name]: result._objective.values[lows[name]]}
            calls[name] = self._drive_refits(result, planted)
            with monkeypatch.context() as patch, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                patch.setattr(SuperGLM, "fit_reml", spy)
                if name == "cents":
                    received.clear()
                result.interval(0.05)
            del result._objective._objective.refit

        for name, result in (("euros", euros), ("cents", cents)):
            p_low = lows[name]
            assert result._ci_centres[0.05] == (p_low, result._objective.values[p_low])
            self._assert_rooted(result, 0.05)
            (caution,) = result._ci_cautions[0.05]
            assert f"p={p_low:.6g}" in caution and f"p_hat={result.p_hat:.6g}" in caution
            assert "inverted from that lower power" in caution
        np.testing.assert_allclose(
            [cents._ci_cache[0.05].lower, cents._ci_cache[0.05].upper],
            [euros._ci_cache[0.05].lower, euros._ci_cache[0.05].upper],
            rtol=0,
            atol=2 * tweedie_module._CI_XTOL,
        )
        # Only the cents comparison needed refits, of the two powers it compared, each at
        # the tolerance a quarter of the drop asks, its REML stop there and its inner
        # fits at that or the model's tighter tol.
        assert calls["euros"] == [] and euros._refits == {}
        wanted = self._expected_refit_tol(cents, lows["cents"])
        assert sorted(p for p, _ in calls["cents"]) == sorted([cents.p_hat, lows["cents"]])
        assert [tol for _, tol in calls["cents"]] == pytest.approx([wanted, wanted], rel=1e-12)
        assert set(cents._refits) == {cents.p_hat, lows["cents"]}
        assert sorted(call for call in received if call[1] is not None) == sorted(
            (tol, min(1e-10, tol)) for tol, _, _ in cents._refits.values()
        )
        # Saved and loaded, each plot measures from the power its interval is inverted from.
        for result, p_low in ((euros, lows["euros"]), (cents, lows["cents"])):
            centre, statistic = self._plotted(pickle.loads(pickle.dumps(result)))
            assert centre == p_low
            assert min(statistic.values()) == 0.0

    def test_an_interval_saved_before_centres_were_recorded_keeps_its_plot(self, monkeypatch):
        """Saved before intervals recorded their centres, a result's intervals were inverted
        from the centre the fits' bounds alone chose: in cents, p_hat. Its plot measures
        from p_hat, so the shaded ends still sit on the cutoff."""
        # Simulate a legacy result computed without refits and with likelihood-ranked REML candidates.
        monkeypatch.setattr(TweedieProfileResult, "_refiner", lambda self: None)
        absent = property(lambda _: False, lambda _, value: None)
        monkeypatch.setattr(tweedie_module._PowerProfile, "by_criterion", absent)
        saved, interval = self._premium_profile(100.0, p_bounds=(1.3, 1.7), xatol=0.05)
        monkeypatch.undo()
        lower = saved._objective.best()[0]
        assert lower != saved.p_hat and saved._ci_centres[0.05][0] == saved.p_hat
        del saved._ci_centres, saved._refits

        loaded = pickle.loads(pickle.dumps(saved))

        assert loaded._ci_cache[0.05] == interval
        centre, statistic = self._plotted(loaded)
        assert centre == loaded.p_hat and statistic[loaded.p_hat] == 0.0
        # Measured from the lower power, the ends would sit 0.586 above the cutoff.
        cutoff = chi2.isf(0.05, 1)
        for end in (interval.lower, interval.upper):
            assert statistic[end] == pytest.approx(cutoff, abs=0.05)

    def test_euros_and_cents_agree_where_the_fits_bounds_sit_under_a_small_drop(self):
        """120 intercept-only records at model tol 2e-3, and the 10% interval before the
        95% one: a power planted 1e-3 below p_hat (where the profile has risen far less
        than the 10% cutoff, 0.016, so each end is a crossing of the profile rather than
        of the planted point) by a drop between the euros and the cents
        pair bounds (their geometric mean) is resolved by the euros bounds and refitted in
        cents, whose real refits report the planted value and confirm it.  Both units
        then invert both intervals from that power, with one caution each, and agree to
        their rooting.  Mutation check: an interval without refits (``_refiner``
        returning None) inverts the cents intervals from p_hat."""
        rng = np.random.default_rng(13)
        y = generate_tweedie_cpg(120, 10.0, 3.0, 1.55, rng=rng)
        frame = pd.DataFrame(index=np.arange(120))
        results = []
        for currency in (1.0, 100.0):
            model = SuperGLM(
                family=TweedieDistribution(p=1.5), features={}, selection_penalty=0, tol=2e-3
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results.append(model.estimate_p(frame, currency * y))
        euros, cents = results
        assert self._pair_bound(euros) < self._pair_bound(cents)
        drop = math.sqrt(self._pair_bound(euros) * self._pair_bound(cents))
        lows, calls = [], []
        for result in results:
            p_low = self._plant_lower(result, drop, 1e-3)
            lows.append(p_low)
            calls.append(self._drive_refits(result, {p_low: result._objective.values[p_low]}))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result.interval(0.9)
                result.interval(0.05)
            del result._objective._objective.refit

        assert calls[0] == [] and euros._refits == {}
        assert set(cents._refits) == {cents.p_hat, lows[1]}
        for alpha in (0.9, 0.05):
            for result, p_low in zip(results, lows, strict=True):
                assert result._ci_centres[alpha] == (p_low, result._objective.values[p_low])
                self._assert_rooted(result, alpha)
                (caution,) = result._ci_cautions[alpha]
                assert f"found p={p_low:.6g} below p_hat" in caution
            np.testing.assert_allclose(
                [euros._ci_cache[alpha].lower, euros._ci_cache[alpha].upper],
                [cents._ci_cache[alpha].lower, cents._ci_cache[alpha].upper],
                rtol=0,
                atol=2 * tweedie_module._CI_XTOL,
            )

    def test_a_lower_power_that_cold_refits_put_above_p_hat_leaves_the_interval(self):
        """Loose coefficient fits (tol 0.02, a selection penalty): a power planted 0.05
        below p_hat, recorded below it by half the pair bound, is within the fits'
        noise, so both powers are refitted from cold, for real: to a quarter of the drop,
        which cannot tell them apart, then at the 1e-12 floor, whose bounds sit far
        inside the profile's real rise 0.05 from p_hat.  The refits put the planted
        power above p_hat and both intervals stay inverted from p_hat, without a
        caution.  The 95% interval is
        checked against the profile with every power fitted at tol 1e-12, minimised and
        rooted to 1e-9: [1.417440, 1.568783].  Mutation check: a comparison that takes
        any recorded drop as resolved (``drop > 0`` in ``credible_lower_point``) moves
        the centre to the planted power."""
        rng = np.random.default_rng(9)
        x = rng.uniform(0.0, 1.0, 500)
        level = rng.integers(0, 5, 500)
        effects = np.array([0.0, 0.2, -0.3, 0.1, 0.4])
        mu = np.exp(-2.4 + 0.5 * np.sin(2.0 * np.pi * x) + 0.8 * x + effects[level])
        y = generate_tweedie_cpg(500, mu, 6.0, 1.5, rng=rng)
        frame = pd.DataFrame({"x": x, "level": np.char.add("L", level.astype(str))})

        def model(p, tol):
            return SuperGLM(
                family=TweedieDistribution(p=p),
                features={"x": Spline(n_knots=10), "level": Categorical()},
                tol=tol,
                selection_penalty=1e-4,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model(1.5, 0.02).estimate_p(frame, y, p_bounds=(1.3, 1.7))
        lower = self._plant_lower(result, 0.5 * self._pair_bound(result), 0.05)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result.interval(0.9)
            interval = result.interval(0.05)

        def tight(p):
            fitted = model(p, 1e-12).fit(frame, y)
            assert fitted.result.converged
            return profile_phi_at(y, fitted.predict(frame), np.ones(500), p).criterion

        assert tight(result.p_hat) < tight(lower)
        for alpha in (0.9, 0.05):
            assert result._ci_cautions[alpha] == []
            assert result._ci_centres[alpha] == (result.p_hat, result.search_nll)
        # Each refit is as accurate as it claims: within its bound of a fit at 1e-12.
        assert {result.p_hat, lower} <= set(result._refits)
        for p, (_, nll, error) in result._refits.items():
            assert abs(500 * nll - tight(p)) <= 500 * error
        # The recorded curve's fits err by up to about 0.07 in the statistic, which
        # moves an end by up to 1.5e-3 where the statistic climbs about 100 per unit p.
        np.testing.assert_allclose(
            [interval.lower, interval.upper], [1.417440, 1.568783], rtol=0, atol=1.5e-3
        )

    @staticmethod
    def _slope_book(seed, slope):
        """120 records with one numeric term, mean 10 exp(slope x)."""
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1.0, 1.0, 120)
        y = generate_tweedie_cpg(120, 10.0 * np.exp(slope * x), 3.0, 1.55, rng=rng)
        return pd.DataFrame({"x": x}), y

    @staticmethod
    def _slope_search(frame, y, fit_mode, feature=None):
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            features={"x": Numeric() if feature is None else feature},
            selection_penalty=0,
            tol=2e-3,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.estimate_p(frame, y, fit_mode=fit_mode, p_bounds=(1.3, 1.7))

    def test_fit_reml_without_a_reml_term_refits_at_the_tolerance_its_bounds_are_read_from(
        self,
    ):
        """A user running a REML power search on a shape-constrained model with fixed smoothing
        would see ``search_fit_mode`` misreported or interval refits requested 2,000 times too
        tightly if candidate error bounds used the REML tolerance instead of the model's ``tol``.

        With fixed smoothing beside a shape rule, ``fit_reml`` produces no REML criterion, runs
        an ordinary fit at the model's ``tol`` and reports ``search_fit_mode="fit"``. Mutation
        check: removing the REML-objective check from ``_PowerProfile.tolerance`` asks for refits
        2,000 times tighter at ``tol=2e-3``."""
        from superglm import Constraint, LambdaPolicy

        frame, y = self._slope_book(17, 1.5)
        policy = LambdaPolicy.fixed(1.0)
        rule = Spline(kind="cr", constraint=Constraint.fit.increasing, lambda_policy=policy)
        euros = self._slope_search(frame, y, "reml", rule)
        cents = self._slope_search(frame, 100.0 * y, "reml", rule)
        drop = 0.5 * min(self._pair_bound(result) for result in (euros, cents))
        lows, calls = {}, {}
        for name, result in (("euros", euros), ("cents", cents)):
            assert (result.fit_mode, result.search_fit_mode) == ("fit_reml", "fit")
            assert result._objective._objective.tolerance == 2e-3
            lows[name] = self._plant_lower(result, drop, 0.01)
            planted = {lows[name]: result._objective.values[lows[name]]}
            calls[name] = self._drive_refits(result, planted)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result.interval(0.9)
            del result._objective._objective.refit

        for name, result in (("euros", euros), ("cents", cents)):
            wanted = self._expected_refit_tol(result, lows[name])
            assert sorted(p for p, _ in calls[name]) == sorted([result.p_hat, lows[name]])
            assert [tol for _, tol in calls[name]] == pytest.approx([wanted, wanted], rel=1e-12)
            assert all(math.isfinite(error) for _, _, error in result._refits.values())
            assert result._ci_centres[0.9] == (lows[name], result._objective.values[lows[name]])
            (caution,) = result._ci_cautions[0.9]
            assert "more than its fits resolve" in caution
        np.testing.assert_allclose(
            [cents._ci_cache[0.9].lower, cents._ci_cache[0.9].upper],
            [euros._ci_cache[0.9].lower, euros._ci_cache[0.9].upper],
            rtol=0,
            atol=2 * tweedie_module._CI_XTOL,
        )

    def test_fits_that_did_not_converge_certify_no_lower_power(self):
        """A fit that stopped at its iteration limit bounds nothing, so a power recorded
        below p_hat is refitted however far its value drops.  Both candidates are marked
        unsettled, the lower one planted twice the cents pair bound below p_hat (a drop
        their recorded bounds would resolve), and every refit, run for real, reports no
        bound, as one that also stopped at its limit does.  The interval stays inverted
        from p_hat in both units, and its one caution names the lower power, says the
        refits did not converge and how to make them.  The refits are asked at the
        candidate's own tolerance (a quarter of the drop exceeds its bound), then at the
        floor, and none is kept.  Mutation check:
        reading an unsettled candidate's error as a bound (``_evaluation_error``
        ignoring ``fit_converged``) resolves the drop and moves the centre."""
        from superglm.profiling._reporting import cached_tweedie_profile_ci

        frame, y = self._slope_book(13, 2.25)
        euros = self._slope_search(frame, y, "reml")
        cents = self._slope_search(frame, 100.0 * y, "reml")
        drop = 2.0 * self._pair_bound(cents)
        for result in (euros, cents):
            lower = self._plant_lower(result, drop, 0.01, converged=False)
            calls = self._drive_refits(result, converged=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result.interval(0.9)
            del result._objective._objective.refit
            assert result._ci_centres[0.9] == (result.p_hat, result.search_nll)
            assert calls and {p for p, _ in calls} == {result.p_hat, lower}
            tolerance = result._objective._objective.tolerance
            floor = tweedie_module._REFIT_TOL_FLOOR
            # Each time the comparison is asked (each side's re-centring check and the
            # caution's), unkept refits run again in that order.
            cycle = [tolerance, tolerance, floor, floor]
            assert len(calls) % 4 == 0
            assert [tol for _, tol in calls] == cycle * (len(calls) // 4)
            assert result._refits == {}
            (caution,) = result._ci_cautions[0.9]
            assert f"p={lower:.6g}" in caution
            assert "did not converge" in caution and "raise max_iter" in caution
            assert cached_tweedie_profile_ci(result, 0.9)[1] == "caution"
        np.testing.assert_allclose(
            [cents._ci_cache[0.9].lower, cents._ci_cache[0.9].upper],
            [euros._ci_cache[0.9].lower, euros._ci_cache[0.9].upper],
            rtol=0,
            atol=2 * tweedie_module._CI_XTOL,
        )

    @pytest.mark.pins_behaviour
    def test_a_default_search_in_cents_keeps_the_euros_interval(self):
        """Pins master's default search, which the refit rule leaves alone: both units
        invert from the same centre, with the same cautions, to the same interval.  The
        centre is the rule's, whatever powers the search sampled: p_hat, or a recorded
        power below the searched value at p_hat, which a caution then names."""
        euros, in_euros = self._premium_profile(1.0)
        cents, in_cents = self._premium_profile(100.0)
        for result in (euros, cents):
            centre, centre_nll = result._ci_centres[0.05]
            below = {p for p, nll in result._objective.values.items() if nll < result.search_nll}
            assert centre in {result.p_hat} | below
            assert centre_nll == result._objective.values[centre]
            assert len(result._ci_cautions[0.05]) == int(centre != result.p_hat)
        assert cents._ci_centres[0.05][0] == pytest.approx(euros._ci_centres[0.05][0], abs=1e-9)
        assert len(cents._ci_cautions[0.05]) == len(euros._ci_cautions[0.05])
        np.testing.assert_allclose(
            [in_cents.lower, in_cents.upper], [in_euros.lower, in_euros.upper], rtol=0, atol=1e-4
        )

    def test_a_candidate_bounds_its_error_by_its_routes_ratio(self):
        """error = ratio tol (1 + |objective|) / n: the REML objective at the search
        tolerance, or n nll at the model's tol with its solver route's ratio."""
        from superglm import Constraint, LambdaPolicy

        rng = np.random.default_rng(1)
        x = rng.uniform(0.0, 1.0, 400)
        y = generate_tweedie_cpg(400, np.exp(0.3 + 0.4 * np.sin(4 * x)), 1.2, 1.5, rng=rng)
        frame, weights = pd.DataFrame({"x": x}), np.ones(400)

        def candidate(fit_mode, feature, **settings):
            model = SuperGLM(family=TweedieDistribution(p=1.5), features={"x": feature}, **settings)
            profile = tweedie_module._PowerProfile(model, frame, y, weights, None, fit_mode)
            nll = profile(1.5)
            return profile, nll, profile.candidates[1.5].error

        scoring, other = tweedie_module._SCORING_ERROR_RATIO, tweedie_module._CANDIDATE_ERROR_RATIO
        for feature in (Spline(n_knots=6), Numeric()):
            reml, _, error = candidate("fit_reml", feature)
            objective = reml.clone._reml_result.objective
            assert error == tweedie_module._SEARCH_REML_TOL * (1.0 + abs(objective)) / 400

        rule = {"kind": "cr", "constraint": Constraint.fit.increasing}
        cases = [
            ("fit", Spline(n_knots=6), {}, scoring),
            # A selection penalty's proximal route, and a shape constraint's active set.
            ("fit", Spline(n_knots=6), {"selection_penalty": "auto"}, other),
            ("fit", Spline(**rule), {}, other),
            # Fixed smoothing beside a shape rule runs an ordinary fit at the model's tol.
            (
                "fit_reml",
                Spline(**rule, lambda_policy=LambdaPolicy.fixed(1.0)),
                {"tol": 1e-4},
                other,
            ),
        ]
        for fit_mode, feature, settings, ratio in cases:
            profile, nll, error = candidate(fit_mode, feature, **settings)
            certified = ratio * profile.clone._tol * (1.0 + abs(400 * nll)) / 400
            # n nll is the recorded criterion to two roundings.
            assert error == pytest.approx(certified, rel=2 * np.finfo(float).eps)

    def test_an_unconverged_winner_is_disclosed_with_the_estimate(self):
        """Without ci_alpha, not only once an interval is asked for."""
        import pandas as pd

        rng = np.random.default_rng(3)
        x = rng.normal(size=500)
        y = generate_tweedie_cpg(500, np.exp(0.5 + 0.8 * x), 1.2, 1.5, rng=rng)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x": Numeric()},
            max_iter=1,
            tol=1e-12,
        )
        with pytest.warns(UserWarning, match="raise max_iter"):
            result = model.estimate_p(pd.DataFrame({"x": x}), y)
        assert any("raise max_iter" in message for message in result.warnings)

    @pytest.mark.parametrize("group", [pytest.param(False, marks=pytest.mark.pins_behaviour), True])
    def test_an_unsettled_reml_winner_names_its_cause_and_keeps_the_interval(
        self, monkeypatch, group
    ):
        """An unsettled REML Tweedie power winner would misattribute the stall to ``max_iter`` or advise ``search_fit_mode='fit'`` on a model with random effects that ``fit()`` refuses.

        Pins that models without random effects still receive the ``search_fit_mode='fit'`` advice.
        """
        import pandas as pd

        from superglm import RandomEffect
        from superglm.features.spline import Spline

        fit_reml = SuperGLM.fit_reml

        def short_candidates(self, *args, **kwargs):
            # Candidate fits skip the reporting tables; the publication refit does not.
            if getattr(self, "_suppress_reporting_support", False):
                kwargs["max_reml_iter"] = 1
            return fit_reml(self, *args, **kwargs)

        monkeypatch.setattr(SuperGLM, "fit_reml", short_candidates)
        rng = np.random.default_rng(6)
        x = rng.uniform(0.0, 1.0, 800)
        y = generate_tweedie_cpg(800, np.exp(0.3 + 0.5 * np.sin(4 * x)), 1.3, 1.5, rng=rng)
        features = {"x": Spline(n_knots=8)} | ({"u": RandomEffect()} if group else {})
        model = SuperGLM(family=TweedieDistribution(p=1.5), features=features)
        frame = pd.DataFrame({"x": x, "u": [f"u{k % 20}" for k in range(800)]})
        with pytest.warns(UserWarning, match="smoothing parameters did not converge"):
            result = model.estimate_p(frame, y, fit_mode="reml", ci_alpha=0.05)
        assert any("search_fit_mode" in message for message in result.warnings) is not group
        assert sum("smoothing parameters did not converge" in msg for msg in result.warnings) >= 2
        assert not any("budget" in message for message in result.warnings)
        assert not any("max_iter" in message for message in result.warnings)
        # Disclosed, not refused: the interval exists.
        assert 0.05 in result._ci_cache

    @pytest.mark.pins_behaviour
    def test_power_search_candidates_keep_their_own_reml_budget(self, monkeypatch):
        """Pins master's behaviour (20 iterations). A candidate fit only ranks a power, so it keeps the search's budget of
        20 outer iterations while the publication refit resolves fit_reml's
        default. Mutation check: dropping ``max_reml_iter`` from the candidate's
        fit_reml call gives the candidates the publication default."""
        from superglm.model.reml_execute import NEWTON_MAX_REML_ITER_DEFAULT

        real_fit = fit_ops_module._fit_reml_in_workspace
        budgets = []

        def recorded(model, *args, **kwargs):
            out = real_fit(model, *args, **kwargs)
            budgets.append(
                (
                    bool(getattr(model, "_in_power_search", False)),
                    model._reml_profile["effective_max_reml_iter"],
                )
            )
            return out

        monkeypatch.setattr(fit_ops_module, "_fit_reml_in_workspace", recorded)
        rng = np.random.default_rng(6)
        x = rng.uniform(0.0, 1.0, 800)
        y = generate_tweedie_cpg(800, np.exp(0.3 + 0.5 * np.sin(4 * x)), 1.3, 1.5, rng=rng)
        model = SuperGLM(family=TweedieDistribution(p=1.5), features={"x": Spline(n_knots=8)})
        model.estimate_p(pd.DataFrame({"x": x}), y, fit_mode="reml")
        assert {budget for search, budget in budgets if search} == {20}
        assert [budget for search, budget in budgets if not search] == [
            NEWTON_MAX_REML_ITER_DEFAULT
        ]

    def test_a_decoupled_search_keeps_its_own_fit_mode(self):
        import pandas as pd

        from superglm.features.spline import Spline

        rng = np.random.default_rng(4)
        x = rng.uniform(0.0, 1.0, 800)
        y = generate_tweedie_cpg(800, np.exp(0.3 + 0.5 * np.sin(4 * x)), 1.3, 1.5, rng=rng)
        model = SuperGLM(family=TweedieDistribution(p=1.5), features={"x": Spline(n_knots=6)})
        result = model.estimate_p(pd.DataFrame({"x": x}), y, fit_mode="reml", search_fit_mode="fit")
        # The interval, search_nll and the plot describe the ML search, not the REML fit.
        assert (result.fit_mode, result.search_fit_mode) == ("fit_reml", "fit")

    def test_each_progress_phase_gets_its_own_payload(self):
        import pandas as pd

        rng = np.random.default_rng(5)
        x = rng.normal(size=400)
        y = generate_tweedie_cpg(400, np.exp(0.5 + 0.3 * x), 1.2, 1.5, rng=rng)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5), selection_penalty=0, features={"x": Numeric()}
        )
        events = []

        def annotate(phase, payload):
            events.append((phase, payload))
            if phase == "best_found":
                payload["profile_estimate"]["value"] = -1.0
                payload["seen"] = True

        result = model.estimate_p(pd.DataFrame({"x": x}), y, progress_callback=annotate)
        final = next(payload for phase, payload in events if phase == "final_refit")
        assert final["profile_estimate"]["value"] == result.p_hat and "seen" not in final

    def test_rows_sharing_a_peak_index_bend_the_profile_together(self):
        """Tiled 600 times, Q is 600 times the fixture's: the same minima, the same answer.

        Its 3,000 positive rows are past the 0.878 / (p - 1)^2 a single row's lattice
        term needs, but each row shares its phase with 599 others, and together
        they bend Q as the fixture's single rows do.
        """
        p = 1.0181533410437358
        y = np.array([1.81787899, 11275.9262, 0.0, 0.00306563885, 0.0000232882792, 1.18207511])
        mu = np.array(
            [0.0000253947806, 44091.7359, 198.869667, 0.000051937831, 331.859132, 0.0054422757]
        )
        weights = np.array(
            [83.2444169, 0.17590785, 2.31976211, 463.433307, 2.50852264, 0.416322332]
        )

        solved = profile_phi_at(np.tile(y, 600), np.tile(mu, 600), np.tile(weights, 600), p)

        np.testing.assert_allclose(solved.phi, 31.731271940671984, rtol=2e-7)
        np.testing.assert_allclose(solved.criterion / (600 * y.size), 185.18683913586867, atol=1e-9)


# =====================================================================
# TestProfileLikelihood
# =====================================================================


def _make_intercept_model(p=1.6, lambda1=0.0):
    """Create a minimal intercept-only Tweedie model."""
    m = SuperGLM(family=TweedieDistribution(p=1.5), penalty=GroupLasso(lambda1=lambda1))
    return m


def _make_model_with_covariates(lambda1=0.0):
    """Create a Tweedie model with numeric covariates."""
    return SuperGLM(
        family=TweedieDistribution(p=1.5),
        penalty=GroupLasso(lambda1=lambda1),
        features={"x1": Numeric(), "x2": Numeric()},
    )


class TestProfileLikelihood:
    def test_recovers_p_simple(self):
        """Intercept-only model recovers p from simulated data."""
        import pandas as pd

        rng = np.random.default_rng(42)
        p_true = 1.6
        n = 5_000
        y = generate_tweedie_cpg(n, mu=10.0, phi=3.0, p=p_true, rng=rng)
        X = pd.DataFrame({"dummy": np.ones(n)})

        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            penalty=GroupLasso(lambda1=0.0),
            features={"dummy": Numeric()},
        )

        result = model.estimate_p(X, y, p_bounds=(1.1, 1.9))
        assert isinstance(result, TweedieProfileResult)
        np.testing.assert_allclose(result.p_hat, p_true, atol=0.15)

    def test_recovers_p_covariates(self):
        """Model with covariates recovers p."""
        import pandas as pd

        rng = np.random.default_rng(123)
        p_true = 1.7
        n = 3_000
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        log_mu = 2.0 + 0.3 * x1 - 0.2 * x2
        mu = np.exp(log_mu)
        y = generate_tweedie_cpg(n, mu=mu, phi=3.0, p=p_true, rng=rng)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        model = _make_model_with_covariates(lambda1=0.0)
        result = model.estimate_p(X, y, p_bounds=(1.1, 1.9))
        np.testing.assert_allclose(result.p_hat, p_true, atol=0.2)

    def test_prior_weight_mle_p_phi_recovery(self):
        """Exact-MLE profiling should recover p when prior weights act through phi / w."""
        rng = np.random.default_rng(321)
        p_true = 1.6
        phi_true = 3.0
        n = 4_000
        x1 = rng.normal(0, 1, n)
        sample_weight = rng.uniform(0.5, 2.0, n)
        mu = np.exp(1.5 + 0.25 * x1)
        y = _generate_weighted_tweedie(mu, phi_true, p_true, sample_weight, rng)
        X = pd.DataFrame({"x1": x1})

        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            penalty=GroupLasso(lambda1=0.0),
            features={"x1": Numeric()},
        )

        result = model.estimate_p(X, y, sample_weight=sample_weight, p_bounds=(1.1, 1.9))
        np.testing.assert_allclose(result.p_hat, p_true, atol=0.15)
        np.testing.assert_allclose(result.phi_hat, phi_true, rtol=0.2)
        assert result.converged

    def test_notebook_style_profile_recovers_true_p_under_prior_weights(self):
        """Notebook-style exposure weights should not bias the profile downward."""
        rng = np.random.default_rng(42)
        p_true = 1.6
        phi_true = 2.0
        n = 12_000

        x = rng.uniform(0.0, 1.0, n)
        sample_weight = rng.uniform(0.5, 2.0, n)
        mu_rate = np.exp(np.log(5.0) + 0.5 * np.sin(2.0 * np.pi * x))
        mu_total = mu_rate * sample_weight
        y = _generate_weighted_tweedie(mu_total, phi_true, p_true, sample_weight, rng)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(
            family=TweedieDistribution(p=1.2),
            penalty=GroupLasso(lambda1=0.0),
            features={"x": Spline(n_knots=10)},
        )

        result = model.estimate_p(X, y, sample_weight=sample_weight, p_bounds=(1.1, 1.9))
        np.testing.assert_allclose(result.p_hat, p_true, atol=0.06)
        np.testing.assert_allclose(result.phi_hat, phi_true, rtol=0.12)

    @pytest.mark.slow
    def test_insurance_like(self):
        """Insurance-like data with sample_weight and high zero rate."""
        import pandas as pd

        rng = np.random.default_rng(77)
        p_true = 1.85
        n = 20_000
        sample_weight = rng.uniform(0.5, 1.5, n)
        x1 = rng.normal(0, 1, n)
        log_mu = np.log(300) + 0.1 * x1
        mu = np.exp(log_mu) * sample_weight
        y = generate_tweedie_cpg(n, mu=mu, phi=20_000.0, p=p_true, rng=rng)

        # Scale down for numerical stability
        scale = 1000.0
        y_scaled = y / scale
        exposure_scaled = sample_weight  # sample_weight is unitless

        X = pd.DataFrame({"x1": x1})
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            penalty=GroupLasso(lambda1=0.0),
            features={"x1": Numeric()},
        )

        result = model.estimate_p(
            X,
            y_scaled,
            sample_weight=exposure_scaled,
            offset=np.log(sample_weight),
            p_bounds=(1.2, 1.95),
        )
        np.testing.assert_allclose(result.p_hat, p_true, atol=0.15)

    def test_family_must_be_tweedie(self):
        """Raises ValueError if family is not tweedie."""
        import pandas as pd

        model = SuperGLM(
            family="poisson", penalty=GroupLasso(lambda1=0.0), features={"x": Numeric()}
        )
        X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        y = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="tweedie"):
            model.estimate_p(X, y)


class TestWeightedPhiConvention:
    @staticmethod
    def _make_weighted_dataset(seed: int = 2026, n: int = 4_000):
        rng = np.random.default_rng(seed)
        p_true = 1.6
        phi_true = 2.0
        x = rng.uniform(0.0, 1.0, n)
        sample_weight = rng.uniform(0.5, 2.0, n)
        mu = np.exp(1.2 + 0.7 * x) * sample_weight
        y = _generate_weighted_tweedie(mu, phi_true, p_true, sample_weight, rng)
        X = pd.DataFrame({"x": x})
        return X, y, sample_weight

    @staticmethod
    def _assert_prior_weight_phi(model, X, y, sample_weight):
        mu = np.asarray(model.predict(X), dtype=np.float64)
        edf = float(model.result.effective_df)
        pearson_chi2 = float(np.sum(sample_weight * (y - mu) ** 2 / np.maximum(mu, 1e-10) ** 1.6))
        expected_phi = pearson_chi2 / max(len(y) - edf, 1.0)
        wrong_phi = pearson_chi2 / max(float(np.sum(sample_weight)) - edf, 1.0)
        np.testing.assert_allclose(model.result.phi, expected_phi, rtol=0.02)
        assert abs(model.result.phi - wrong_phi) / expected_phi > 0.10

    def test_direct_irls_uses_observation_count_df_for_weighted_phi(self):
        X, y, sample_weight = self._make_weighted_dataset()
        model = SuperGLM(
            family=TweedieDistribution(p=1.6),
            penalty=GroupLasso(lambda1=0.0),
            features={"x": Numeric()},
        )
        model.fit(X, y, sample_weight=sample_weight)
        self._assert_prior_weight_phi(model, X, y, sample_weight)

    def test_pirls_uses_observation_count_df_for_weighted_phi(self):
        X, y, sample_weight = self._make_weighted_dataset()
        model = SuperGLM(
            family=TweedieDistribution(p=1.6),
            penalty=GroupLasso(lambda1=0.05),
            features={"x": Numeric()},
        )
        model.fit(X, y, sample_weight=sample_weight)
        self._assert_prior_weight_phi(model, X, y, sample_weight)


# =====================================================================
# TestNumericalStability
# =====================================================================


class TestNumericalStability:
    def test_all_zero_response(self):
        """logpdf should handle all-zero y without NaN/Inf."""
        y = np.zeros(100)
        mu = np.full(100, 5.0)
        lp = tweedie_logpdf(y, mu, phi=2.0, p=1.5)
        assert np.all(np.isfinite(lp))
        assert np.all(lp < 0)  # log-probabilities are negative

    def test_very_small_mu(self):
        """Small mu should not cause overflow/NaN."""
        y = np.array([0.0, 0.001, 0.0, 0.0005])
        mu = np.array([0.001, 0.001, 0.002, 0.001])
        lp = tweedie_logpdf(y, mu, phi=1.0, p=1.5)
        assert np.all(np.isfinite(lp))

    def test_p_near_lower_bound(self):
        """p close to 1 (Poisson-like)."""
        rng = np.random.default_rng(42)
        y = generate_tweedie_cpg(5_000, mu=10.0, phi=3.0, p=1.02, rng=rng)
        mu = np.full_like(y, 10.0)
        lp = tweedie_logpdf(y, mu, phi=3.0, p=1.02)
        assert np.all(np.isfinite(lp))

    def test_p_near_upper_bound(self):
        """p close to 2 (Gamma-like)."""
        rng = np.random.default_rng(42)
        y = generate_tweedie_cpg(5_000, mu=10.0, phi=3.0, p=1.98, rng=rng)
        # Filter to positive only since p~2 has very few zeros
        pos = y > 0
        mu = np.full(pos.sum(), 10.0)
        lp = tweedie_logpdf(y[pos], mu, phi=3.0, p=1.98)
        assert np.all(np.isfinite(lp))


# =====================================================================
# Fit metadata tracking
# =====================================================================


class TestFitMetadata:
    def test_fit_records_metadata(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame({"x": rng.uniform(0, 1, 200)})
        y = rng.poisson(1.0, 200).astype(float)
        model = SuperGLM(family="poisson", selection_penalty=0.01, features={"x": Numeric()})
        model.fit(X, y)
        assert model._last_fit_meta is not None
        assert model._last_fit_meta["method"] == "fit"
        assert model._last_fit_meta["discrete"] is False

    def test_fit_reml_records_metadata(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame({"x": rng.uniform(0, 1, 200)})
        y = rng.poisson(1.0, 200).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={"x": Spline(n_knots=6, penalty="ssp")},
        )
        model.fit_reml(X, y)
        assert model._last_fit_meta is not None
        assert model._last_fit_meta["method"] == "fit_reml"

    def test_fit_reml_discrete_records_metadata(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame({"x": rng.uniform(0, 1, 500)})
        y = rng.poisson(1.0, 500).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            discrete=True,
            features={"x": Spline(n_knots=6, penalty="ssp")},
        )
        model.fit_reml(X, y)
        assert model._last_fit_meta["method"] == "fit_reml"
        assert model._last_fit_meta["discrete"] is True


# =====================================================================
# Tweedie p profiling with fit_mode
# =====================================================================


def _tweedie_data(n=3000, p_true=1.6, seed=42):
    """Synthetic Tweedie data with one covariate."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    log_mu = 2.0 + 0.3 * x1
    mu = np.exp(log_mu)
    y = generate_tweedie_cpg(n, mu=mu, phi=3.0, p=p_true, rng=rng)
    X = pd.DataFrame({"x1": x1})
    return X, y, p_true


def _offset_spline_tweedie_data(n=72, seed=20260720):
    """Small offset-aware Tweedie sample for final-refit state tests."""
    rng = np.random.default_rng(seed)
    x1 = np.linspace(-1.0, 1.0, n)
    offset = 0.25 * np.sin(np.pi * x1)
    mu = np.exp(0.6 + 0.35 * x1 + offset)
    y = generate_tweedie_cpg(n, mu=mu, phi=0.8, p=1.47, rng=rng)
    sample_weight = rng.uniform(0.75, 1.25, n)
    return pd.DataFrame({"x1": x1}), y, sample_weight, offset


def _deterministic_profile_result(objective=None):
    return TweedieProfileResult(
        p_hat=1.47,
        phi_hat=7.25,
        nll=0.0,
        converged=True,
        fit_mode="fit",
        evaluations=pd.DataFrame({"p": [1.47], "nll": [0.0], "phi": [7.25]}),
        warnings=[],
        search_nll=0.0,
        _objective=objective,
        _ll_scale=1.0,
        _ci_bounds=(1.02, 1.98),
    )


def _reference_offset_tweedie_null_mu(y, sample_weight, offset, distribution):
    """Evaluate the closed-form Tweedie log-link intercept-score root."""
    y_arr = np.asarray(y, dtype=np.float64)
    weights = np.asarray(sample_weight, dtype=np.float64)
    offset_arr = np.asarray(offset, dtype=np.float64)
    p = float(distribution.p)
    numerator = np.sum(weights * y_arr * np.exp((1.0 - p) * offset_arr))
    denominator = np.sum(weights * np.exp((2.0 - p) * offset_arr))
    intercept = float(np.log(numerator / denominator))
    link = LogLink()
    eta = stabilize_eta(intercept + offset_arr, link)
    return clip_mu(link.inverse(eta), distribution)


@pytest.mark.parametrize("function", [SuperGLM.estimate_p, profile_ops_module.estimate_p])
def test_public_tweedie_profile_entry_points_default_to_lazy_ci(function):
    signature = inspect.signature(function)

    assert signature.parameters["ci_alpha"].default is None


class TestEstimatePFitMode:
    def test_the_power_beside_a_thin_random_effect_matches_mgcv(self):
        """A user estimating Tweedie power after ``fit_reml()`` beside a random effect with three
        rows per group would get a power pulled far below the truth instead of matching mgcv 1.9-5
        (``gam(y ~ x + s(g, bs = "re"), tw(1.02, 1.98), method = "REML")``) and its 95% cutoff.

        Ranking by fitted-mean likelihood gave about 1.40 here on data drawn at p = 1.5."""
        rng = np.random.default_rng(1)
        g, x = np.repeat(np.arange(300), 3), rng.uniform(size=900)
        mu = 100.0 * np.exp(rng.normal(0.0, 0.5, 300)[g] + 0.3 * x)
        y = generate_tweedie_cpg(900, mu, 20.0, 1.5, rng=rng)
        X = pd.DataFrame({"g": np.char.add("g", g.astype(str)), "x": x})
        features = {"x": Numeric(), "g": RandomEffect()}
        model = SuperGLM(family=TweedieDistribution(p=1.4), features=features).fit_reml(X, y)
        result = model.estimate_p(X, y)
        assert result.p_hat == pytest.approx(1.51481, abs=1e-3)
        assert 900 * result.search_nll == pytest.approx(4244.4336, abs=1e-3)
        assert len(result.evaluations) <= 5
        for end in result.ci(0.05):
            statistic = 2 * 900 * (result._objective(end) - result.search_nll)
            assert statistic == pytest.approx(chi2.isf(0.05, 1), rel=0.02)

    @staticmethod
    def _small_book(seed, groups, rows, spread, power, phi, *, start, redraw=None, slope=True):
        """Build a small grouped dataset and a callable running its REML power search from ``start``."""
        rng = np.random.default_rng(seed)
        n, g = groups * rows, np.repeat(np.arange(groups), rows)
        x = rng.uniform(size=n)
        offset = np.log(rng.uniform(0.25, 1.3, n)) if seed % 2 == 0 else np.zeros(n)
        effect = spread * rng.standard_normal(groups)
        if redraw is not None:
            effect = redraw * rng.standard_normal(groups)
        mu = 100.0 * np.exp(0.8 * x + offset + effect[g])
        y = generate_tweedie_cpg(n, mu, phi, power, rng=rng)
        X = pd.DataFrame({"g": np.char.add("g", g.astype(str)), "x": x})
        features = {"g": RandomEffect()} | ({"x": Numeric()} if slope else {})
        model = SuperGLM(family=TweedieDistribution(p=start), features=features)

        def search(y=y, **options):
            return model.estimate_p(X, y, offset=offset, fit_mode="reml", **options)

        return search, y

    @pytest.mark.parametrize(
        ("book", "bounds", "power", "interval"),
        [
            (dict(seed=4465, groups=60, rows=2, spread=1.3, power=1.08, phi=60.0, start=1.5),
             (1.05, 1.95), 1.06631, (1.0430, 1.1177)),
            (dict(seed=4465, groups=60, rows=2, spread=1.3, power=1.08, phi=60.0, start=1.5),
             (1.02, 1.98), 1.06631, (1.0430, 1.1177)),
            (dict(seed=4452, groups=25, rows=4, spread=0.75, redraw=0.26, power=1.52, phi=25.0,
                  start=1.85), (1.05, 1.95), 1.54722, (1.4520, 1.6495)),
            (dict(seed=4472, groups=25, rows=4, spread=0.3, power=1.5, phi=340.0, start=1.1,
                  slope=False), (1.05, 1.95), 1.33533, (1.1379, 1.7195)),
            (dict(seed=4473, groups=60, rows=2, spread=0.75, power=1.5, phi=340.0, start=1.85),
             (1.05, 1.95), 1.45399, (1.2445, 1.7294)),
        ],
        ids=["low", "low-wide", "shrunk-start", "rare", "shrunk-interval"],
    )  # fmt: skip
    def test_a_reml_search_reaches_the_minimum(self, book, bounds, power, interval):
        """A user running a REML power search on small grouped datasets would get an estimate up
        to one standard error away from the REML minimum, or an interval shifted by a collapsed
        group effect, instead of matching the fresh-fit REML score of mgcv 1.9-5
        (``gam(family = Tweedie(p), method = "REML")``)."""
        result = self._small_book(**book)[0](p_bounds=bounds)
        found = result.interval(0.05)
        assert result.converged
        assert result.p_hat == pytest.approx(power, abs=2e-3)
        assert (found.lower, found.upper) == pytest.approx(interval, abs=1e-3)
        assert not found.lower_censored and not found.upper_censored

    @pytest.mark.pins_behaviour
    def test_a_reml_search_fits_a_bound_within_its_tolerance(self):
        """Pins that a search bound closer to a fitted power than ``xatol`` is still evaluated
        before stopping so an optimum on the bound is reported as converged and censored."""
        search, _ = self._small_book(4454, 35, 6, 0.3, 1.9, 1.7, start=1.5)
        for upper, xatol in ((1.5005, 1e-3), (1.51, 0.02)):
            result = search(p_bounds=(1.05, upper), xatol=xatol)
            found = result.interval(0.05)
            assert (result.p_hat, result.converged) == (upper, True)
            assert (found.upper, found.upper_censored, found.lower_censored) == (upper, True, False)

    def test_an_interval_end_moved_onto_a_bound_is_fitted_there(self):
        """A user whose 95% interval endpoint reaches a search bound before crossing the
        chi-squared cutoff (3.833 vs 3.841 at p = 1.98) would see the endpoint reported closed
        instead of censored."""
        search, y = self._small_book(4454, 35, 6, 0.3, 1.9, 1.7, start=1.5)
        found = search(100.0 * (y / 100.0) ** 1.12).interval(0.05)
        assert (found.upper, found.upper_censored, found.lower_censored) == (1.98, True, False)

    def test_free_groups_have_the_reml_power_of_mgcv(self):
        """A user running a REML power search on unpenalised free groups (80 groups of three rows)
        would get the biased profile-likelihood power (1.433) instead of mgcv 1.9-5's REML power
        and 95% interval (``gam(y ~ x + g, Tweedie(p), method = "REML")``); all-zero groups leave
        the estimate unchanged."""
        rng = np.random.default_rng(311)
        g, x = np.repeat(np.arange(80), 3), rng.normal(size=240)
        mu = np.exp(4.5 + 0.4 * x + rng.normal(0.0, 0.3, 80)[g])
        y = generate_tweedie_cpg(240, mu, 10.0, 1.5, rng=rng)
        X = pd.DataFrame({"g": np.char.add("g", g.astype(str)), "x": x})
        model = SuperGLM(TweedieDistribution(p=1.5), features={"x": Numeric(), "g": Categorical()})
        result = model.estimate_p(X, y, fit_mode="reml")
        assert result.p_hat == pytest.approx(1.51109, abs=1e-3)
        assert result.ci(0.05) == pytest.approx((1.4384, 1.5859), abs=1e-3)
        empty = X.assign(g=np.char.add("none", (g // 4).astype(str)))
        both = pd.concat([X, empty[:60]], ignore_index=True)
        again = model.estimate_p(both, np.append(y, np.zeros(60)), fit_mode="reml")
        assert again.p_hat == pytest.approx(result.p_hat, abs=1e-3)

    def test_one_fit_never_ends_a_reml_search(self):
        """A user whose first fitted power happens to minimise the held-mean likelihood would see
        the REML search stop after one fit away from the criterion's true minimum."""

        class Profile(tweedie_module._PowerProfile):
            def __init__(self):
                self.n, self.mu = 1, np.ones(1)

            def __call__(self, p):
                return 1000.0 * (p - 1.52) ** 2

            def _at_mean(self, mu, p):
                return SimpleNamespace(criterion=1000.0 * (p - 1.5) ** 2)

        objective, limits = RecordedObjective(Profile()), {"xatol": 1e-3, "maxiter": 50}
        assert tweedie_module._search_at_held_means(objective, 1.5, (1.05, 1.95), **limits)
        assert objective.best()[0] == pytest.approx(1.52, abs=1e-3)

    def test_the_search_uses_the_published_fits_automatic_penalty(self):
        """A user running ``estimate_p()`` with ``selection_penalty="auto"`` and an offset would
        search under a different automatic penalty than the published fit uses."""
        X, y, sample_weight, offset = _offset_spline_tweedie_data()
        features = {"x1": Spline(n_knots=4)}
        model = SuperGLM(
            family=TweedieDistribution(p=1.5), selection_penalty="auto", features=features
        )
        profile = tweedie_module._PowerProfile(model, X, y, sample_weight, offset, "fit")
        model.fit(X, y, sample_weight=sample_weight, offset=offset)
        assert profile.penalty.lambda1 == pytest.approx(model._selection_penalty_fitted, rel=1e-12)

    def test_reml_mode_rejects_selection_before_profile_work(self, monkeypatch):
        X, y, _ = _tweedie_data(n=24, seed=20260721)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty="auto",
            features={"x1": Numeric()},
        )
        profile_calls = []

        def unexpected_profile(*args, **kwargs):
            profile_calls.append(True)
            raise AssertionError("profile work must not start")

        monkeypatch.setattr(tweedie_module, "search_power", unexpected_profile)

        with pytest.raises(ValueError, match="does not support selection penalties"):
            model.estimate_p(X, y, fit_mode="reml")

        assert profile_calls == []

    @pytest.mark.parametrize("already_fitted", [False, True])
    def test_profile_publication_preserves_subclass_configuration_aliases(
        self, monkeypatch, already_fitted
    ):
        class ConfigAliasedSuperGLM(SuperGLM):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.config_alias = self._config
                self.family_alias = self._family_config

        X, y, sample_weight, offset = _offset_spline_tweedie_data()
        model = ConfigAliasedSuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        result = _deterministic_profile_result()
        monkeypatch.setattr(tweedie_module, "search_power", lambda *args, **kwargs: result)
        if already_fitted:
            model.fit(X, y, sample_weight=sample_weight, offset=offset)
        config_revision = model._config_revision

        model.estimate_p(
            X,
            y,
            sample_weight=sample_weight,
            offset=offset,
            fit_mode="fit",
        )

        assert model.config_alias is model._config
        assert model.family_alias is model._family_config
        assert model._config_revision == config_revision + 1
        assert model.family.p == pytest.approx(result.p_hat)

    @pytest.mark.parametrize("fit_mode", ["fit", "reml"])
    @pytest.mark.parametrize("retain_fit_state", [True, False])
    def test_final_profile_refit_atomically_synchronizes_model_state(
        self, monkeypatch, fit_mode, retain_fit_state
    ):
        X, y, sample_weight, offset = _offset_spline_tweedie_data()
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            retain_fit_state=retain_fit_state,
            features={"x1": Spline(n_knots=5, penalty="ssp")},
        )
        result = _deterministic_profile_result()
        monkeypatch.setattr(tweedie_module, "search_power", lambda *args, **kwargs: result)

        fit_name = "_fit_reml_in_workspace" if fit_mode == "reml" else "_fit_in_workspace"
        real_final_fit = getattr(fit_ops_module, fit_name)
        captured = {}

        def final_fit_with_primed_caches(candidate, *args, **kwargs):
            captured["retain_during_fit"] = candidate._retain_fit_state
            if fit_mode == "reml":
                kwargs["max_reml_iter"] = 3
            fitted = real_final_fit(candidate, *args, **kwargs)
            captured["public_result"] = candidate.result
            captured["solver_result"] = candidate._solver_pirls_result()
            captured["reml_result"] = candidate._reml_result
            captured["reml_lambdas"] = candidate._reml_lambdas
            captured["reml_penalties"] = candidate._reml_penalties
            captured["fit_meta"] = candidate._last_fit_meta
            captured["runtime_state"] = candidate._runtime_canonical_state
            captured["prediction_plan"] = candidate._prediction_plan
            # Before the fix, retain=False has already released these rows.  Skip
            # cache priming so the regression fails at the production access.
            if candidate._dm is None:
                return fitted

            solver = captured["solver_result"]
            # Keep the metadata comparison independent of publication's
            # intentional ownership copy; the unit test below checks that the
            # phi-only replacement itself preserves dynamic values by identity.
            captured["public_dynamic_metadata"] = ("public-profile-metadata",)
            captured["solver_dynamic_metadata"] = (1.0, 2.0)
            candidate.result.profile_sync_metadata = captured["public_dynamic_metadata"]
            solver.profile_sync_metadata = captured["solver_dynamic_metadata"]
            if candidate._reml_result is not None:
                captured["reml_dynamic_metadata"] = ("reml-profile-metadata",)
                candidate._reml_result.profile_sync_metadata = captured["reml_dynamic_metadata"]
            eta = candidate._dm.matvec(solver.beta) + solver.intercept + candidate._fit_offset
            eta = stabilize_eta(eta, candidate._link)
            captured["solver_mu"] = clip_mu(candidate._link.inverse(eta), candidate._distribution)
            captured["old_covariance"] = candidate._coef_covariance
            captured["old_active_info"] = candidate._fit_active_info
            captured["old_inference_info"] = candidate._fit_inference_info
            captured["old_group_edf"] = candidate._group_edf
            captured["old_metrics"] = candidate.metrics(
                X, y, sample_weight=sample_weight, offset=offset
            )
            captured["old_summary"] = candidate.summary()
            return fitted

        monkeypatch.setattr(fit_ops_module, fit_name, final_fit_with_primed_caches)
        real_release = fit_ops_module._maybe_release_fit_state
        release_events = []

        def release_spy(candidate):
            release_events.append(candidate._retain_fit_state)
            if not candidate._retain_fit_state:
                captured["pre_release_null_mu"] = candidate._fit_null_mu.copy()
                captured["pre_release_fit_stats"] = candidate._fit_stats
                captured["pre_release_summary"] = candidate.summary()
            return real_release(candidate)

        monkeypatch.setattr(fit_ops_module, "_maybe_release_fit_state", release_spy)

        returned = model.estimate_p(
            X,
            y,
            sample_weight=sample_weight,
            offset=offset,
            fit_mode=fit_mode,
        )

        assert returned is result
        assert captured["retain_during_fit"] is True
        assert model._retain_fit_state is retain_fit_state
        assert model._tweedie_profile_result is not result
        assert model._tweedie_profile_result._ci_cache is not result._ci_cache
        assert model._tweedie_profile_result._ci_centres is not result._ci_centres
        # The model's compaction runs after the published dispersion is
        # restated, so the released covariance is scaled at that phi.
        expected_release_flags = [True] if retain_fit_state else [True, False]
        assert release_events == expected_release_flags

        assert model.family.p == pytest.approx(result.p_hat)
        assert model.distribution_.p == pytest.approx(result.p_hat)
        assert model._fit_state.distribution is model._distribution
        # The profiled ML is the likelihood scale; phi stays the refit's Pearson scale.
        assert model.result.phi_likelihood == pytest.approx(result.phi_hat)
        assert model._solver_pirls_result().phi_likelihood == pytest.approx(result.phi_hat)
        assert model.result.phi == captured["public_result"].phi
        assert model.result is not captured["public_result"]
        assert model._solver_pirls_result() is not captured["solver_result"]
        np.testing.assert_array_equal(model.result.beta, captured["public_result"].beta)
        np.testing.assert_array_equal(
            model._solver_pirls_result().beta, captured["solver_result"].beta
        )
        assert not np.shares_memory(model.result.beta, captured["public_result"].beta)
        assert not np.shares_memory(
            model._solver_pirls_result().beta, captured["solver_result"].beta
        )
        assert model.result.profile_sync_metadata == captured["public_dynamic_metadata"]
        assert (
            model._solver_pirls_result().profile_sync_metadata
            == captured["solver_dynamic_metadata"]
        )
        assert captured["public_result"].phi != pytest.approx(result.phi_hat)
        assert captured["solver_result"].phi != pytest.approx(result.phi_hat)

        assert model._last_fit_meta is captured["fit_meta"]
        assert model._runtime_canonical_state is captured["runtime_state"]
        assert model._prediction_plan is captured["prediction_plan"]
        if fit_mode == "reml":
            assert model._reml_result is not captured["reml_result"]
            assert model._reml_result.pirls_result is model._solver_pirls_result()
            assert model._reml_result.pirls_result.phi_likelihood == pytest.approx(result.phi_hat)
            assert model._reml_result.lambdas == captured["reml_result"].lambdas
            assert model._reml_result.lambda_history is captured["reml_result"].lambda_history
            assert model._reml_lambdas is captured["reml_lambdas"]
            assert model._reml_penalties is captured["reml_penalties"]
            assert model._reml_result.profile_sync_metadata == captured["reml_dynamic_metadata"]
        else:
            assert model._reml_result is None

        np.testing.assert_allclose(
            model.predict(X, offset=offset), captured["solver_mu"], rtol=1e-10, atol=1e-10
        )
        expected_ll = model._distribution.log_likelihood(
            y, captured["solver_mu"], sample_weight, result.phi_hat
        )
        assert model._fit_stats.log_likelihood == pytest.approx(expected_ll)
        reference_null_mu = _reference_offset_tweedie_null_mu(
            y, sample_weight, offset, model._distribution
        )
        expected_null_ll = model._distribution.log_likelihood(
            y, reference_null_mu, sample_weight, result.phi_hat
        )
        expected_null_deviance = float(
            np.sum(sample_weight * model._distribution.deviance_unit(y, reference_null_mu))
        )
        expected_deviance = float(
            np.sum(sample_weight * model._distribution.deviance_unit(y, captured["solver_mu"]))
        )
        expected_explained_deviance = 1.0 - expected_deviance / expected_null_deviance
        assert model._fit_stats.null_log_likelihood == pytest.approx(expected_null_ll)
        assert model._fit_stats.null_deviance == pytest.approx(expected_null_deviance)
        assert model._fit_stats.explained_deviance == pytest.approx(expected_explained_deviance)

        if retain_fit_state:
            np.testing.assert_allclose(model._fit_mu, captured["solver_mu"])
            np.testing.assert_allclose(
                model._fit_null_mu, reference_null_mu, rtol=1e-10, atol=1e-10
            )
            for cache_name in (
                "_coef_covariance",
                "_fit_active_info",
                "_fit_inference_info",
                "_group_edf",
            ):
                assert cache_name not in model.__dict__
            # Standard errors keep the refit's Pearson scale; only densities move to the ML.
            expected_covariance = captured["old_covariance"][0]
            np.testing.assert_allclose(model._coef_covariance[0], expected_covariance)
        else:
            np.testing.assert_allclose(
                captured["pre_release_null_mu"], reference_null_mu, rtol=1e-10, atol=1e-10
            )
            assert captured["pre_release_fit_stats"] is model._fit_stats
            pre_release_summary = captured["pre_release_summary"]
            assert pre_release_summary["information_criteria"][
                "null_log_likelihood"
            ] == pytest.approx(expected_null_ll)
            assert pre_release_summary["deviance"]["null_deviance"] == pytest.approx(
                expected_null_deviance
            )
            assert pre_release_summary["deviance"]["explained_deviance"] == pytest.approx(
                expected_explained_deviance
            )
            for released_name in (
                "_dm",
                "_fit_weights",
                "_fit_offset",
                "_fit_mu",
                "_fit_null_mu",
                "_fit_X_ref",
                "_fit_y_ref",
                "_fit_sample_weight_ref",
                "_fit_offset_ref",
            ):
                assert getattr(model, released_name) is None
            assert model.__dict__["_fit_inference_info"] is not captured["old_inference_info"]
            expected_covariance = (
                captured["solver_result"].phi
                * captured["old_inference_info"]["XtWX_inv_aug"][1:, 1:]
            )
            np.testing.assert_allclose(model._coef_covariance[0], expected_covariance)

        assert model._fit_metrics_cache is None
        assert model._fit_metrics_cache_signature is None
        assert model._summary_cache is None
        fresh_metrics = model.metrics(X, y, sample_weight=sample_weight, offset=offset)
        assert fresh_metrics is not captured["old_metrics"]
        assert np.isfinite(fresh_metrics.log_likelihood)
        fresh_summary = model.summary()
        assert fresh_summary is not captured["old_summary"]
        assert fresh_summary["information_criteria"]["null_log_likelihood"] == pytest.approx(
            expected_null_ll
        )
        assert fresh_summary["deviance"]["null_deviance"] == pytest.approx(expected_null_deviance)
        assert fresh_summary["deviance"]["explained_deviance"] == pytest.approx(
            expected_explained_deviance
        )

        # The returned handle may remain convenient and cache-compatible, but
        # mutating its public estimate fields must not rewrite installed fit
        # provenance or the model's reporting state. The installed phi is the
        # dispersion re-profiled against the published refit, not the stub's
        # 7.25 -- capture it symbolically rather than pinning the stub value.
        installed_phi = float(model._tweedie_profile_result.phi_hat)
        returned.p_hat = 1.91
        returned.phi_hat = 91.0
        returned._ci_cache[0.05] = (1.85, 1.95)
        assert model._tweedie_profile_result.p_hat == pytest.approx(1.47)
        assert model._tweedie_profile_result.phi_hat == pytest.approx(installed_phi)
        assert model._tweedie_profile_result._ci_cache == {}
        immutable_summary = model.summary()
        assert immutable_summary._info["tweedie_p"] == pytest.approx(1.47)
        assert immutable_summary._info["tweedie_phi"] == pytest.approx(installed_phi)
        assert immutable_summary._info["tweedie_p_ci_status"] == "not computed"

    @pytest.mark.parametrize("fit_mode", ["fit", "reml"])
    @pytest.mark.parametrize("retain_fit_state", [True, False])
    def test_final_profile_refit_failure_restores_retention_without_installing_result(
        self, monkeypatch, fit_mode, retain_fit_state
    ):
        X, y, sample_weight, offset = _offset_spline_tweedie_data(n=24)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            retain_fit_state=retain_fit_state,
            features={"x1": Spline(n_knots=5, penalty="ssp")},
        )
        result = _deterministic_profile_result()
        monkeypatch.setattr(tweedie_module, "search_power", lambda *args, **kwargs: result)
        seen_retain_flags = []
        config_before = model._config
        family_before = model._family_config
        config_revision_before = model._config_revision
        fit_revision_before = model._fit_revision

        def failing_final_fit(candidate, *args, **kwargs):
            seen_retain_flags.append(candidate._retain_fit_state)
            raise RuntimeError("final refit failed")

        fit_name = "_fit_reml_in_workspace" if fit_mode == "reml" else "_fit_in_workspace"
        monkeypatch.setattr(fit_ops_module, fit_name, failing_final_fit)

        with pytest.raises(RuntimeError, match="final refit failed"):
            model.estimate_p(
                X,
                y,
                sample_weight=sample_weight,
                offset=offset,
                fit_mode=fit_mode,
            )

        assert seen_retain_flags == [True]
        assert model._retain_fit_state is retain_fit_state
        assert model._tweedie_profile_result is None
        assert model._config is config_before
        assert model._family_config is family_before
        assert model._config_revision == config_revision_before
        assert model._fit_revision == fit_revision_before

    def test_pirls_phi_replacement_preserves_declared_and_dynamic_state(self):
        beta = np.array([0.25, -0.5])
        original = PIRLSResult(
            beta=beta,
            intercept=1.25,
            n_iter=4,
            deviance=3.5,
            converged=True,
            phi=0.75,
            effective_df=2.0,
            iteration_log=[],
        )
        original.scop_states = {"smooth": np.array([1.0, 2.0])}
        original.future_metadata = np.array([3.0, 4.0])

        replacement = profile_ops_module._replace_pirls_phi(
            original, 7.25, TweedieDistribution(p=1.5)
        )

        assert replacement is not original
        # The profiled ML becomes the likelihood scale; phi stays the SE scale.
        assert replacement.phi_likelihood == pytest.approx(7.25)
        assert replacement.phi == pytest.approx(0.75)
        assert original.phi == pytest.approx(0.75)
        assert original.phi_likelihood is None
        assert replacement.beta is beta
        assert replacement.iteration_log is original.iteration_log
        assert replacement.scop_states is original.scop_states
        assert replacement.future_metadata is original.future_metadata

    def test_public_estimate_is_lazy_about_ci_and_profile_evaluations(self, monkeypatch):
        X, y, _ = _tweedie_data(n=48, seed=20260804)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        objective_calls = []

        def objective(p):
            objective_calls.append(float(p))
            return (float(p) - 1.5) ** 2

        recorded = RecordedObjective(objective)
        recorded(1.4)
        recorded(1.5)
        objective_calls.clear()
        result = TweedieProfileResult(
            p_hat=1.5,
            phi_hat=1.0,
            nll=0.0,
            converged=True,
            fit_mode="fit",
            evaluations=pd.DataFrame({"p": [1.4, 1.5], "nll": [0.01, 0.0]}),
            warnings=[],
            search_nll=0.0,
            _objective=recorded,
            _ll_scale=float(len(y)),
            _ci_bounds=(1.02, 1.98),
            # An exact objective: its recorded values carry no evaluation error.
            _candidates={1.5: tweedie_module._Candidate(1.0, True, error=0.0)},
        )
        profiler_kwargs = {}

        def fake_search_power(*args, **kwargs):
            profiler_kwargs.update(kwargs)
            return result

        def unexpected_interval(*args, **kwargs):
            raise AssertionError("public estimate_p must not compute a profile CI eagerly")

        monkeypatch.setattr(tweedie_module, "search_power", fake_search_power)
        monkeypatch.setattr(result, "interval", unexpected_interval)
        progress_events = []

        returned = model.estimate_p(
            X,
            y,
            progress_callback=lambda phase, payload: progress_events.append((phase, payload)),
        )

        assert returned is result
        assert profiler_kwargs["fit_mode"] == "fit"
        assert [phase for phase, _ in progress_events] == ["best_found", "final_refit"]
        assert all(
            payload["profile_estimate"]["ci_status"] == "not computed"
            for _, payload in progress_events
        )
        assert result._ci_cache == {}
        assert objective_calls == []

        interval = TweedieProfileResult.interval(result, alpha=0.05)
        assert result._ci_cache[0.05] is interval

        summary = model.summary(alpha=0.05)
        assert summary._info["tweedie_p_ci"] is None
        assert summary._info["tweedie_p_ci_status"] == "not computed"

        installed_interval = TweedieProfileResult.interval(
            model._tweedie_profile_result,
            alpha=0.05,
        )
        # The two share the recorded objective, so the second root search
        # starts from more evaluations; both roots are located to 1e-4.
        assert (installed_interval.lower, installed_interval.upper) == pytest.approx(
            (interval.lower, interval.upper), abs=2e-4
        )
        assert installed_interval is not interval
        summary = model.summary(alpha=0.05)
        assert summary._info["tweedie_p_ci"] == (installed_interval.lower, installed_interval.upper)
        assert summary._info["tweedie_p_ci_status"] == "available"

    def test_explicit_ci_alpha_populates_returned_and_installed_summary_caches(
        self,
        monkeypatch,
    ):
        X, y, _ = _tweedie_data(n=48, seed=20260805)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        result = _deterministic_profile_result()
        ci_calls = []
        expected_interval = (1.31, 1.62)

        def compute_interval(alpha=0.05):
            alpha_value = float(alpha)
            ci_calls.append(alpha_value)
            result._ci_cache[alpha_value] = Interval(*expected_interval, False, False)
            result._ci_cautions[alpha_value] = []
            return result._ci_cache[alpha_value]

        monkeypatch.setattr(tweedie_module, "search_power", lambda *args, **kwargs: result)
        # estimate_p's eager interval reads the quiet accessor.
        monkeypatch.setattr(result, "_interval", compute_interval)

        returned = model.estimate_p(X, y, ci_alpha=0.05)
        installed = model._tweedie_profile_result

        assert returned is result
        assert ci_calls == [0.05]
        assert installed._ci_cache[0.05] == returned._ci_cache[0.05]
        assert returned._ci_cache is not installed._ci_cache

        returned._ci_cache[0.05] = Interval(1.8, 1.9, False, False)
        summary = model.summary(alpha=0.05)
        assert summary._info["tweedie_p_ci"] == pytest.approx(expected_interval)
        assert summary._info["tweedie_p_ci_status"] == "available"
        other_alpha = model.summary(alpha=0.10)
        assert other_alpha._info["tweedie_p_ci"] is None
        assert other_alpha._info["tweedie_p_ci_status"] == "not computed"

    @pytest.mark.parametrize(
        "ci_alpha",
        [0.0, 1.0, np.nan, np.inf, True, np.array([0.05, 0.10])],
    )
    def test_invalid_ci_alpha_is_rejected_before_profile_work(
        self,
        monkeypatch,
        ci_alpha,
    ):
        X, y, _ = _tweedie_data(n=24, seed=20260806)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        profile_calls = []

        def unexpected_profile(*args, **kwargs):
            profile_calls.append(True)
            raise AssertionError("profile work must not start")

        monkeypatch.setattr(tweedie_module, "search_power", unexpected_profile)

        with pytest.raises(ValueError):
            model.estimate_p(X, y, ci_alpha=ci_alpha)

        assert profile_calls == []

    @pytest.mark.parametrize("xatol", [0.0, -1e-3, np.nan, np.inf])
    def test_invalid_xatol_is_rejected_before_profile_work(self, monkeypatch, xatol):
        X, y, _ = _tweedie_data(n=24, seed=20260806)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )

        def unexpected_profile(*args, **kwargs):
            raise AssertionError("profile work must not start")

        monkeypatch.setattr(tweedie_module, "search_power", unexpected_profile)

        with pytest.raises(ValueError, match="xatol must be finite and strictly positive"):
            model.estimate_p(X, y, xatol=xatol)

    def test_ci_failure_preserves_previously_fitted_revision(self, monkeypatch):
        X, y, _ = _tweedie_data(n=48, seed=20260808)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        model.fit(X, y)
        snapshot = _snapshot_fitted_model(model, X)
        result = _deterministic_profile_result()

        def failing_interval(alpha=0.05):
            raise RuntimeError(f"CI failed at alpha={alpha}")

        monkeypatch.setattr(tweedie_module, "search_power", lambda *args, **kwargs: result)
        # estimate_p's eager interval reads the quiet accessor.
        monkeypatch.setattr(result, "_interval", failing_interval)

        with pytest.raises(RuntimeError, match="CI failed"):
            model.estimate_p(X, y, ci_alpha=0.05)

        _assert_fitted_model_unchanged(model, X, snapshot)

    def test_invalid_complex_weight_is_rejected_before_feature_auto_detection(self):
        X, y, _ = _tweedie_data(n=24, seed=20260719)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            splines=[],
        )
        invalid_weights = np.ones(len(y), dtype=np.complex128)
        invalid_weights[3] = 1.0 + 1.0j
        family_before = model._family_config
        config_before = model._config

        with pytest.raises(ValueError, match="weights must be finite and strictly positive"):
            model.estimate_p(
                X,
                y,
                sample_weight=invalid_weights,
                fit_mode="fit",
            )

        assert model._family_config is family_before
        assert model._config is config_before
        assert model._specs == {}
        assert model._feature_order == []

    @pytest.mark.parametrize("fit_mode", ["fit", "reml"])
    def test_invalid_weight_is_rejected_before_feature_auto_detection(self, fit_mode):
        X, y, _ = _tweedie_data(n=24, seed=20260716)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            splines=[],
        )
        invalid_weights = np.ones(len(y) - 1)
        family_before = model._family_config
        config_before = model._config
        result_before = model._result
        distribution_before = model._distribution
        specs_before = dict(model._specs)
        feature_order_before = list(model._feature_order)

        with pytest.raises(ValueError, match="weights must be finite and strictly positive"):
            model.estimate_p(
                X,
                y,
                sample_weight=invalid_weights,
                fit_mode=fit_mode,
            )

        assert model._family_config is family_before
        assert model._config is config_before
        assert model._result is result_before
        assert model._distribution is distribution_before
        assert model._specs == specs_before
        assert model._feature_order == feature_order_before

    @pytest.mark.parametrize("fit_mode", ["fit", "reml"])
    def test_invalid_weight_preserves_existing_profile_model_state(self, fit_mode):
        X, y, _ = _tweedie_data(n=80, seed=20260717)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        model.fit(X, y)
        invalid_weights = np.ones(len(y) - 1)
        family_before = model._family_config
        config_before = model._config
        result_before = model._result
        distribution_before = model._distribution
        profile_result_before = model._tweedie_profile_result
        prediction_before = model.predict(X)

        with pytest.raises(ValueError, match="weights must be finite and strictly positive"):
            model.estimate_p(
                X,
                y,
                sample_weight=invalid_weights,
                fit_mode=fit_mode,
            )

        assert model._family_config is family_before
        assert model._config is config_before
        assert model._result is result_before
        assert model._distribution is distribution_before
        assert model._tweedie_profile_result is profile_result_before
        np.testing.assert_allclose(model.predict(X), prediction_before)

    def test_invalid_zero_weight_is_rejected_by_ordinary_tweedie_fit(self):
        X, y, _ = _tweedie_data(n=40, seed=20260718)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        weights = np.ones(len(y))
        weights[5] = 0.0

        with pytest.raises(ValueError, match="weights must be finite and strictly positive"):
            model.fit(X, y, sample_weight=weights)

    def test_invalid_tweedie_weight_rule_does_not_reject_poisson_zero_weight(self):
        X = pd.DataFrame({"x1": np.linspace(-1.0, 1.0, 12)})
        y = np.array([0.0, 1.0, 0.0, 2.0, 1.0, 3.0, 0.0, 1.0, 2.0, 1.0, 0.0, 2.0])
        weights = np.ones(len(y))
        weights[5] = 0.0
        model = SuperGLM(family="poisson", selection_penalty=0, features={"x1": Numeric()})

        model.fit(X, y, sample_weight=weights)

        assert np.all(np.isfinite(model.predict(X)))

    def test_unweighted_cpg_default_mle_p_phi_recovery(self):
        """The real public default-MLE fit path should recover p."""
        X, y, p_true = _tweedie_data()
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        result = model.estimate_p(X, y, fit_mode="fit")
        assert isinstance(result, TweedieProfileResult)
        np.testing.assert_allclose(result.p_hat, p_true, atol=0.2)
        np.testing.assert_allclose(result.phi_hat, 3.0, rtol=0.15)
        assert result.converged
        assert result.warnings == []
        # Model should be refitted with estimated p
        assert model.family.p == result.p_hat
        assert model._result is not None
        assert model._last_fit_meta["method"] == "fit"

    @pytest.mark.slow
    def test_fit_mode_reml_recovers_p(self):
        """fit_mode='reml' should recover p using REML fits, agreeing with fit."""
        X, y, p_true = _tweedie_data(n=600)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Spline(n_knots=6, penalty="ssp")},
        )
        result = model.estimate_p(X, y, fit_mode="reml")
        assert isinstance(result, TweedieProfileResult)
        np.testing.assert_allclose(result.p_hat, p_true, atol=0.2)
        # Model should be refitted with REML
        assert model.family.p == result.p_hat
        assert model._last_fit_meta["method"] == "fit_reml"
        assert hasattr(model, "_reml_result")

        # The truth is log-linear, inside the spline penalty's null space, so
        # REML shrinks the spline to the Numeric fit and the two profiles are one
        # curve: measured gap 3.9e-6.  Each Brent search resolves its optimum to
        # xatol=1e-3, so 5e-3 bounds the pair.  A REML side that profiles phi
        # differently, or at a power 0.02 off, opens a ~0.02 gap while p still
        # recovers within 0.2; the old 0.3 bound let both through.
        result_fit = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        ).estimate_p(X, y, fit_mode="fit")
        np.testing.assert_allclose(result_fit.p_hat, result.p_hat, atol=5e-3)

    @pytest.mark.slow
    def test_flexible_spline_reml_mle_p_phi_recovery(self):
        """fit_mode='reml' recovers p and the maximum-likelihood phi."""
        X, y, p_true = _tweedie_data(n=1_500, seed=11)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Spline(n_knots=6, penalty="ssp")},
        )
        result = model.estimate_p(X, y, fit_mode="reml")
        assert isinstance(result, TweedieProfileResult)
        np.testing.assert_allclose(result.p_hat, p_true, atol=0.25)
        np.testing.assert_allclose(result.phi_hat, 3.0, rtol=0.20)
        assert result.converged
        winning_row = result.evaluations.iloc[result.evaluations["nll"].to_numpy().argmin()]
        assert winning_row["p"] == pytest.approx(result.p_hat)
        assert model.result.phi_likelihood == pytest.approx(result.phi_hat, rel=1e-12, abs=1e-12)
        assert model._last_fit_meta["method"] == "fit_reml"

    @pytest.mark.slow
    def test_fit_mode_reml_profile_ci_leaves_final_fit_state(self):
        """An explicit later CI should not leave the fitted model at a CI probe p."""
        X, y, _ = _tweedie_data(n=600, seed=17)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Spline(n_knots=5, penalty="ssp")},
        )

        result = model.estimate_p(
            X,
            y,
            fit_mode="reml",
            p_bounds=(1.3, 1.75),
            xatol=1e-4,
        )

        assert result._ci_cache == {}
        result.ci(alpha=0.05)
        assert 0.05 in result._ci_cache
        assert model.family.p == pytest.approx(result.p_hat)
        assert model._distribution.p == pytest.approx(result.p_hat)

    def test_fit_mode_inherit_from_fit(self):
        """After fit(), inherit should use the fit path."""
        X, y, p_true = _tweedie_data()
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        model.fit(X, y)
        assert model._last_fit_meta["method"] == "fit"

        result = model.estimate_p(X, y, fit_mode="inherit")
        assert model._last_fit_meta["method"] == "fit"
        np.testing.assert_allclose(result.p_hat, p_true, atol=0.2)

    def test_fit_mode_inherit_from_fit_path_falls_back_to_fit(self, monkeypatch):
        """After fit_path(), inherit should profile with ordinary ML fits."""
        X, y, _ = _tweedie_data(n=80, seed=20260803)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        model._last_fit_meta = {"method": "fit_path", "discrete": False}
        calls: list[str] = []

        def fake_search_power(*args, **kwargs):
            calls.append(kwargs["fit_mode"])
            result = _deterministic_profile_result()
            result.p_hat = 1.45
            return result

        monkeypatch.setattr("superglm.profiling.tweedie.search_power", fake_search_power)

        result = model.estimate_p(X, y, fit_mode="inherit")

        assert result.p_hat == 1.45
        assert calls == ["fit"]
        assert model._last_fit_meta["method"] == "fit"

    def test_reverse_coupling_preflights_the_publication_regime(self, monkeypatch):
        """fit_mode='fit' with search_fit_mode='reml' on a model whose
        features require REML (a lambda_policy here) is a guaranteed
        publication failure: the ordinary final fit rejects them. That must
        be refused before the multi-candidate REML search burns its whole
        budget, not discovered after it."""
        from superglm import LambdaPolicy, Spline

        def search_must_not_run(*args, **kwargs):
            raise AssertionError("the REML search ran before the publication preflight")

        monkeypatch.setattr(tweedie_module, "search_power", search_must_not_run)
        rng = np.random.default_rng(3)
        X = pd.DataFrame({"x1": rng.uniform(0.0, 1.0, 200)})
        y = rng.gamma(1.2, 2.0, 200)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            features={
                "x1": Spline(
                    kind="cr", n_knots=5, lambda_policy=LambdaPolicy(mode="fixed", value=1.0)
                )
            },
        )

        with pytest.raises(NotImplementedError, match="lambda_policy"):
            model.estimate_p(X, y, fit_mode="fit", search_fit_mode="reml")

    @pytest.mark.slow
    def test_fit_mode_inherit_from_reml(self):
        """After fit_reml(), inherit should use the REML path."""
        X, y, p_true = _tweedie_data(n=600)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Spline(n_knots=6, penalty="ssp")},
        )
        model.fit_reml(X, y)
        assert model._last_fit_meta["method"] == "fit_reml"

        result = model.estimate_p(X, y, fit_mode="inherit")
        assert model._last_fit_meta["method"] == "fit_reml"
        np.testing.assert_allclose(result.p_hat, p_true, atol=0.2)

    def test_fit_mode_inherit_no_prior_fit_falls_back(self):
        """inherit with no prior fit falls back to 'fit'."""
        X, y, _ = _tweedie_data()
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )
        assert model._last_fit_meta is None
        model.estimate_p(X, y, fit_mode="inherit")
        assert model._last_fit_meta["method"] == "fit"

    def test_invalid_fit_mode_raises(self):
        """Invalid fit_mode should raise immediately."""
        X, y, _ = _tweedie_data()
        model = SuperGLM(
            family=TweedieDistribution(p=1.5), selection_penalty=0, features={"x1": Numeric()}
        )
        with pytest.raises(ValueError, match="fit_mode"):
            model.estimate_p(X, y, fit_mode="bogus")

    def test_wrong_family_raises(self):
        """Non-Tweedie model should raise immediately."""
        X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        y = np.array([1.0, 2.0, 3.0])
        model = SuperGLM(family="poisson", selection_penalty=0, features={"x": Numeric()})
        with pytest.raises(ValueError, match="tweedie"):
            model.estimate_p(X, y)

    def test_a_reml_search_names_a_kept_near_copy_from_the_published_fit_alone(self, monkeypatch):
        """#749: the kept near-copy reader runs on the published fit, not on each candidate.

        ``z = x + 3e-6 noise`` beside a held random effect keeps its border direction
        about five times the rank cut, so the published fit names ``x`` and ``z``.  The
        search's eight discarded candidates keep it too; read there, they gave eight more
        warnings and eight more eigendecompositions.  Mutation: the reader run on every
        candidate.
        """
        from superglm import LambdaPolicy
        from superglm.reml.identified import WeakIdentificationWarning
        from superglm.solvers._structured.border import BorderFactor

        # the reader counts its eigendecompositions; a renamed reader reads none, and fails
        reads = []
        spectrum = getattr(BorderFactor, "near_cut_spectrum", None)
        monkeypatch.setattr(
            BorderFactor,
            "near_cut_spectrum",
            lambda self: reads.append(1) or spectrum(self),
            raising=False,
        )
        rng = np.random.default_rng(42)
        n = 1800
        region = rng.integers(16, size=n)
        x, noise = rng.normal(size=(2, n))
        mu = np.exp(0.5 + 0.2 * x + rng.normal(0, 0.3, size=16)[region])
        y = generate_tweedie_cpg(n, mu, 1.8, 1.5, rng=rng)
        X = pd.DataFrame({"region": region.astype(str), "x": x, "z": x + 3e-6 * noise})
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            features={
                "x": Numeric(),
                "z": Numeric(),
                "region": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0)),
            },
            selection_penalty=0,
            direct_solve="structured",
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.estimate_p(X, y, fit_mode="reml", p_bounds=(1.35, 1.65), xatol=0.025)

        named = [str(w.message) for w in caught if w.category is WeakIdentificationWarning]
        assert len(named) == 1 and ": x[0], z[0]." in named[0]
        assert len(reads) == 1


class TestDecoupledSearchFitMode:
    """The power search and the published fit can use different regimes."""

    @staticmethod
    def _reml_model():
        return SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Spline(n_knots=4)},
        )

    def test_ml_search_publishes_a_reml_fit_without_searching_under_reml(self):
        X, y, sample_weight, offset = _offset_spline_tweedie_data()
        model = self._reml_model()

        result = model.estimate_p(
            X,
            y,
            sample_weight=sample_weight,
            offset=offset,
            fit_mode="reml",
            search_fit_mode="fit",
        )

        # The published convergence describes the publication refit -- a REML
        # fit -- even though the search itself was ML.
        assert result.converged is True
        assert result.fit_mode == "fit_reml"
        # The publication is a REML fit, and the model agrees.
        assert model.reml_diagnostics()["converged"] is True
        assert model.reml_diagnostics()["lambdas"]

    def test_published_dispersion_matches_the_returned_estimate(self):
        """The result must describe the model it published, not the search."""
        X, y, sample_weight, offset = _offset_spline_tweedie_data()
        model = self._reml_model()

        result = model.estimate_p(
            X,
            y,
            sample_weight=sample_weight,
            offset=offset,
            fit_mode="reml",
            search_fit_mode="fit",
        )

        assert model.result.phi_likelihood == pytest.approx(result.phi_hat)
        assert model.family.p == pytest.approx(result.p_hat)

    def test_decoupled_dispersion_is_reprofiled_off_the_published_fit(self):
        """Carrying the ML search's phi across the mode switch would be wrong."""
        X, y, sample_weight, offset = _offset_spline_tweedie_data()

        searched = self._reml_model().estimate_p(
            X, y, sample_weight=sample_weight, offset=offset, fit_mode="fit"
        )
        decoupled = self._reml_model().estimate_p(
            X,
            y,
            sample_weight=sample_weight,
            offset=offset,
            fit_mode="reml",
            search_fit_mode="fit",
        )

        assert decoupled.p_hat == pytest.approx(searched.p_hat)
        assert decoupled.phi_hat != pytest.approx(searched.phi_hat, rel=1e-12)

    def test_a_coupled_run_defaults_reprofiles_and_still_inverts(self, subtests):
        """Three properties of a coupled REML run, checked on one search.

        The search is the expensive part, and each of these used to pay for
        its own copy of the same one.
        """
        X, y, sample_weight, offset = _offset_spline_tweedie_data()
        result = self._reml_model().estimate_p(
            X, y, sample_weight=sample_weight, offset=offset, fit_mode="reml"
        )

        with subtests.test("the default leaves the coupled REML path unchanged"):
            # An omitted search_fit_mode resolves to the publication mode.
            assert result.fit_mode == "fit_reml"

        with subtests.test("a coupled search also reprofiles against its publication"):
            # The publication refit runs at the tight publication tolerance
            # while candidates ran at the search bar, so the published
            # dispersion is re-profiled in coupled mode too; the searched value
            # stays behind as the reference the CI and plots measure against.
            assert result.search_nll == result._objective(result.p_hat)
            assert result.nll != result.search_nll

        with subtests.test("the lazy CI works when search and publication agree"):
            lower, upper = result.ci(alpha=0.05)
            assert lower < result.p_hat < upper

    def test_invalid_search_fit_mode_is_rejected(self):
        X, y, sample_weight, offset = _offset_spline_tweedie_data()
        model = self._reml_model()

        with pytest.raises(ValueError, match="search_fit_mode"):
            model.estimate_p(
                X, y, sample_weight=sample_weight, offset=offset, search_fit_mode="nonsense"
            )


class TestDecoupledSearchConfidenceInterval:
    """A decoupled run can still be inverted -- against the profile it searched.

    ``p_hat`` comes from the search, so inverting the search's own objective
    around its own value at ``p_hat`` is the standard construction and is
    internally consistent. The publication moves ``nll`` to the published
    fit's value; the interval and the plot measure against ``search_nll``.
    """

    @staticmethod
    def _reml_model():
        return SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Spline(n_knots=4)},
        )

    def _decoupled(self):
        X, y, sample_weight, offset = _offset_spline_tweedie_data()
        model = self._reml_model()
        result = model.estimate_p(
            X,
            y,
            sample_weight=sample_weight,
            offset=offset,
            fit_mode="reml",
            search_fit_mode="fit",
        )
        return result

    def test_a_decoupled_search_still_yields_an_interval(self):
        result = self._decoupled()

        lower, upper = result.ci(alpha=0.05)

        assert lower < result.p_hat < upper

    def test_the_interval_inverts_the_profile_that_produced_p_hat(self):
        """The reference must be the searched objective at ``p_hat``, not the
        published dispersion's likelihood.

        Subtracting the published value is what produced the negative
        likelihood ratio that motivated the original refusal: the search's own
        minimum then appears to sit *above* the reference, and the interval
        code reports "found a better profile value" against a search that did
        nothing wrong.
        """
        result = self._decoupled()

        reference = result.search_nll
        at_optimum = float(result._objective(float(result.p_hat)))

        # The reference IS the searched objective's value at p_hat, so the
        # likelihood ratio there is zero rather than negative.
        assert at_optimum == pytest.approx(reference, rel=1e-12)
        assert 2.0 * result._ll_scale * (at_optimum - reference) >= -1e-9

    def test_the_published_dispersion_is_still_reported_separately(self):
        """Fixing the CI reference must not silently restore the search's phi."""
        result = self._decoupled()

        assert result.search_nll != result.nll

    def test_eager_ci_alpha_matches_the_lazy_interval_on_a_decoupled_run(self):
        """`ci_alpha=` and `result.ci()` are one computation and must agree.

        7d2f745 withdrew the lazy refusal but the eager gate in
        `profile_ops.estimate_p` predates it; left in place it refuses at the
        call site the very interval the returned object hands out. The eager
        interval is computed after publication records `search_nll`, so it has
        the same searched reference the lazy path uses.
        """
        X, y, sample_weight, offset = _offset_spline_tweedie_data()
        model = self._reml_model()

        result = model.estimate_p(
            X,
            y,
            sample_weight=sample_weight,
            offset=offset,
            fit_mode="reml",
            search_fit_mode="fit",
            ci_alpha=0.05,
        )

        lower, upper = result.ci(alpha=0.05)
        assert lower < result.p_hat < upper
        assert 0.05 in result._ci_cache

    def test_the_profile_plot_measures_the_searched_curve_against_its_own_optimum(self):
        """The plotted statistic is the same subtraction the CI makes.

        `profile_plot` draws searched values minus a reference. Against the
        published `nll` the whole curve is displaced by the gap between the two
        regimes, which puts the search's own optimum below zero -- a likelihood
        ratio that cannot happen.
        """
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        result = self._decoupled()

        fig, ax = plt.subplots()
        try:
            result.profile_plot(ax=ax)
            plotted = np.concatenate(
                [np.asarray(line.get_ydata(), dtype=float) for line in ax.get_lines()]
            )
        finally:
            plt.close(fig)

        finite = plotted[np.isfinite(plotted)]
        assert finite.size > 0
        assert finite.min() >= -1e-6


# =====================================================================
# Profile inputs, candidate-fit parity and low powers
# =====================================================================


class TestProfileContextInputOwnership:
    """Lazy profile probes must use the data supplied when estimation began."""

    @staticmethod
    def _problem():
        x = np.linspace(-1.0, 1.0, 12)
        X = pd.DataFrame({"x": x})
        y = np.exp(0.4 + 0.2 * x)
        sample_weight = np.linspace(0.5, 1.5, len(x))
        offset = 0.1 * x
        return X, y, sample_weight, offset

    @staticmethod
    def _model():
        return SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x": Numeric()},
        )

    def test_fit_profile_owns_arrays_used_by_lazy_profile_probes(self):
        X, y, sample_weight, offset = self._problem()
        profile = tweedie_module._PowerProfile(self._model(), X, y, sample_weight, offset, "fit")
        expected_design = profile.clone._dm.toarray().copy()
        expected_y = profile.y.copy()
        expected_weight = profile.w.copy()
        expected_offset = profile.offset.copy()

        assert not np.shares_memory(profile.y, y)
        assert not np.shares_memory(profile.w, sample_weight)
        assert not np.shares_memory(profile.offset, offset)

        X.iloc[:, 0] = 99.0
        y[:] = 101.0
        sample_weight[:] = 103.0
        offset[:] = 107.0

        np.testing.assert_array_equal(profile.clone._dm.toarray(), expected_design)
        np.testing.assert_array_equal(profile.y, expected_y)
        np.testing.assert_array_equal(profile.w, expected_weight)
        np.testing.assert_array_equal(profile.offset, expected_offset)

    def test_reml_profile_owns_all_inputs_used_by_lazy_profile_probes(self):
        X, y, sample_weight, offset = self._problem()
        profile = tweedie_module._PowerProfile(
            self._model(), X, y, sample_weight, offset, "fit_reml"
        )
        expected_X = profile.X.copy(deep=True)
        expected_y = profile.y.copy()
        expected_weight = profile.w.copy()
        expected_offset = profile.offset.copy()

        assert profile.X is not X
        assert not np.shares_memory(profile.X["x"].to_numpy(), X["x"].to_numpy())
        assert not np.shares_memory(profile.y, y)
        assert not np.shares_memory(profile.w, sample_weight)
        assert not np.shares_memory(profile.offset, offset)

        X.iloc[:, 0] = 99.0
        y[:] = 101.0
        sample_weight[:] = 103.0
        offset[:] = 107.0

        pd.testing.assert_frame_equal(profile.X, expected_X)
        np.testing.assert_array_equal(profile.y, expected_y)
        np.testing.assert_array_equal(profile.w, expected_weight)
        np.testing.assert_array_equal(profile.offset, expected_offset)


class TestProfileFitParity:
    """Fixed-p profile fits must be identical to the ordinary fit regimes."""

    @staticmethod
    def _custom_tensor_problem():
        rng = np.random.default_rng(20260717)
        n = 40
        t = np.linspace(0.0, 1.0, n)
        x1 = np.linspace(-1.0, 1.0, n)
        x2 = np.sin(4.0 * np.pi * t) + 0.35 * np.cos(9.0 * np.pi * t) + 0.1 * t
        X = pd.DataFrame({"x1": x1, "x2": x2})
        mu = np.exp(0.6 + 0.25 * x1 - 0.2 * x2 + 0.3 * x1 * x2)
        y = generate_tweedie_cpg(n, mu=mu, phi=0.8, p=1.5, rng=rng)
        return X, y

    @staticmethod
    def _custom_tensor_model():
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            spline_penalty=2.0,
            features={
                "x1": Spline(kind="ps", n_knots=5, penalty="ssp"),
                "x2": Spline(kind="ps", n_knots=6, penalty="ssp"),
            },
        )
        model._add_interaction(
            "x1",
            "x2",
            name="custom_surface",
            n_knots=(3, 4),
            decompose=True,
        )
        return model

    @staticmethod
    def _group_signature(groups):
        return [(group.name, group.end - group.start) for group in groups]

    @staticmethod
    def _fixed_p_metrics(model, y):
        """The profile's quantities at p = 1.5 computed from an ordinary fit."""
        assert model._fit_mu is not None
        mu = np.asarray(model._fit_mu, dtype=np.float64)
        solved = profile_phi_at(y, mu, np.ones_like(y), 1.5)
        return solved.phi, solved.criterion / y.size

    @staticmethod
    def _profile_at_one_point(model, X, y, fit_mode, offset=None):
        """One candidate evaluation at p = 1.5 of the search's own profile."""
        profile = tweedie_module._PowerProfile(model, X, y, np.ones(len(y)), offset, fit_mode)
        nll = profile(1.5)
        return profile, profile.candidates[1.5].phi, nll

    @classmethod
    def _resolved_custom_tensor_model(cls):
        X, y = cls._custom_tensor_problem()
        model = cls._custom_tensor_model()
        model._build_design_matrix(X, y, None, None)
        return model, X

    def test_profile_clone_preserves_resolved_custom_tensor_interaction(self):
        model, X = self._resolved_custom_tensor_model()
        original = model._interaction_specs["custom_surface"]

        clone = tweedie_module._clone_profile_model(model, X, None)

        assert clone._interaction_order == ["custom_surface"]
        assert clone._pending_interactions == ()
        cloned = clone._interaction_specs["custom_surface"]
        assert isinstance(cloned, TensorInteraction)
        assert cloned.parent_names == ("x1", "x2")
        assert cloned._n_knots == (3, 4)
        assert cloned._decompose is True
        assert (cloned._p1, cloned._p2) == (original._p1, original._p2)
        assert cloned._marginal1 is not None
        assert cloned._marginal2 is not None
        assert cloned._R_inv is not None

        rematerialized = clone._config.materialize(type(clone))
        assert rematerialized._interaction_order == ["custom_surface"]
        assert rematerialized._pending_interactions == ()
        configured = rematerialized._interaction_specs["custom_surface"]
        assert configured.parent_names == ("x1", "x2")
        assert configured._n_knots == (3, 4)
        assert configured._decompose is True

    def test_profile_clone_deep_copies_resolved_custom_tensor_state(self):
        model, X = self._resolved_custom_tensor_model()
        original = model._interaction_specs["custom_surface"]
        assert original._marginal1 is not None
        assert original._marginal2 is not None
        assert original._R_inv is not None

        clone = tweedie_module._clone_profile_model(model, X, None)

        cloned = clone._interaction_specs["custom_surface"]
        assert cloned is not original
        assert cloned._marginal1 is not original._marginal1
        assert cloned._marginal2 is not original._marginal2
        assert cloned._R_inv is not original._R_inv
        np.testing.assert_allclose(cloned._marginal1.projection, original._marginal1.projection)
        np.testing.assert_allclose(cloned._marginal2.projection, original._marginal2.projection)
        np.testing.assert_allclose(cloned._R_inv, original._R_inv)

        original_projection = original._marginal1.projection.copy()
        original_R_inv = original._R_inv.copy()
        cloned._marginal1.projection[0, 0] += 1.0
        cloned._R_inv[0, 0] += 1.0
        cloned._n_knots = (8, 9)
        cloned._decompose = False

        np.testing.assert_array_equal(original._marginal1.projection, original_projection)
        np.testing.assert_array_equal(original._R_inv, original_R_inv)
        assert original._n_knots == (3, 4)
        assert original._decompose is True

    def test_fit_profile_custom_tensor_matches_independent_fixed_p_fit(self):
        X, y = self._custom_tensor_problem()
        independent = self._custom_tensor_model()
        independent.fit(X, y)
        independent_phi, independent_nll = self._fixed_p_metrics(independent, y)
        expected_groups = [
            ("x1", 8),
            ("x2", 9),
            ("custom_surface:bilinear", 1),
            ("custom_surface:wiggly", 41),
        ]
        assert self._group_signature(independent._groups) == expected_groups

        profile, phi, nll = self._profile_at_one_point(self._custom_tensor_model(), X, y, "fit")

        assert self._group_signature(profile.clone._groups) == expected_groups
        assert phi == pytest.approx(independent_phi, rel=1e-10, abs=1e-10)
        assert nll == pytest.approx(independent_nll, rel=1e-10, abs=1e-10)

    @pytest.mark.slow
    def test_reml_profile_custom_tensor_matches_independent_fixed_p_fit(self):
        X, y = self._custom_tensor_problem()
        independent = self._custom_tensor_model()
        # Candidate evaluations run at the search tolerance; a 1e-8 parity
        # claim against them requires the independent fit at the same bar.
        independent.fit_reml(X, y, reml_tol=tweedie_module._SEARCH_REML_TOL)
        independent_phi = independent.result.phi_likelihood
        independent_nll = independent._reml_result.objective / len(y)
        expected_groups = [
            ("x1", 8),
            ("x2", 9),
            ("custom_surface:bilinear", 1),
            ("custom_surface:wiggly", 41),
        ]
        assert self._group_signature(independent._groups) == expected_groups

        profile, phi, nll = self._profile_at_one_point(
            self._custom_tensor_model(), X, y, "fit_reml"
        )

        assert profile.clone._interaction_order == ["custom_surface"]
        assert self._group_signature(profile.clone._groups) == expected_groups
        assert phi == pytest.approx(independent_phi, rel=1e-8, abs=1e-8)
        assert nll == pytest.approx(independent_nll, rel=1e-8, abs=1e-8)

    @pytest.mark.parametrize(
        ("fit_mode", "fit_method"),
        [
            pytest.param("fit", "fit", id="fit"),
            pytest.param(
                "fit_reml",
                "fit_reml",
                id="fit_reml",
                marks=pytest.mark.slow,
            ),
        ],
    )
    def test_custom_tensor_profile_and_later_probe_leave_caller_unchanged(
        self,
        fit_mode,
        fit_method,
    ):
        X, y = self._custom_tensor_problem()
        model = self._custom_tensor_model()
        getattr(model, fit_method)(X, y)
        snapshot = _snapshot_fitted_model(model, X)

        result = search_power(
            model, X, y, np.ones(len(y)), None, fit_mode=fit_mode, p_bounds=(1.45, 1.55), xatol=0.05
        )
        result._objective(1.6)

        _assert_fitted_model_unchanged(model, X, snapshot)

    def test_a_search_out_of_iterations_warns_and_is_not_converged(self):
        X, y, _ = _tweedie_data(n=200, seed=20260928)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )

        with pytest.warns(UserWarning, match="iteration limit"):
            result = search_power(model, X, y, np.ones(len(y)), None, fit_mode="fit", maxiter=1)

        assert not result.converged
        assert any("iteration limit" in message for message in result.warnings)

    def test_profile_clone_keeps_shorthand_interaction_pending_until_build(self):
        X, y = self._custom_tensor_problem()
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            spline_penalty=2.0,
            splines=["x1", "x2"],
            n_knots=[5, 6],
            interactions=[("x1", "x2")],
        )
        caller_state = pickle.dumps(model.__dict__, protocol=5)
        assert model._specs == {}
        assert model._interaction_specs == {}
        assert model._pending_interactions == (("x1", "x2"),)

        clone = tweedie_module._clone_profile_model(model, X, None)

        assert clone._interaction_specs == {}
        assert clone._interaction_order == []
        assert clone._pending_interactions == (("x1", "x2"),)
        assert list(clone._specs) == ["x1", "x2"]
        clone._build_design_matrix(X, y, None, None)
        assert clone._pending_interactions == ()
        assert clone._interaction_order == ["x1:x2"]
        assert isinstance(clone._interaction_specs["x1:x2"], TensorInteraction)

        profiled = search_power(
            model, X, y, np.ones(len(y)), None, fit_mode="fit", p_bounds=(1.45, 1.55), xatol=0.05
        )

        assert np.isfinite(profiled.nll)
        assert pickle.dumps(model.__dict__, protocol=5) == caller_state

    def test_pirls_profile_forwards_model_controls_and_lambda2(self, monkeypatch):
        X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 12)})
        y = np.linspace(0.5, 2.0, len(X))
        captured = {}

        def fake_fit_pirls(**kwargs):
            captured.update(kwargs)
            return _profile_solver_result(kwargs["X"])

        monkeypatch.setattr(fit_ops_module, "fit_pirls", fake_fit_pirls)
        with pytest.warns(UserWarning, match="convergence='coefficients' is experimental"):
            model = SuperGLM(
                family=TweedieDistribution(p=1.5),
                selection_penalty=0.2,
                spline_penalty=7.5,
                active_set=True,
                tol=2e-5,
                max_iter=17,
                convergence="coefficients",
                features={"x": Numeric()},
            )
            profile = tweedie_module._PowerProfile(model, X, y, np.ones(len(y)), None, "fit")
        profile(1.5)

        assert captured["lambda2"] == 7.5
        assert captured["max_iter_outer"] == 17
        assert captured["tol"] == pytest.approx(2e-5)
        assert captured["active_set"] is True
        assert captured["convergence"] == "coefficients"
        assert captured["penalty"] is profile.penalty

    @pytest.mark.parametrize(
        ("selection_penalty", "expects_auto"),
        [
            pytest.param(None, False, id="none-disabled"),
            pytest.param(0.0, False, id="zero-disabled"),
            pytest.param("auto", True, id="explicit-auto"),
        ],
    )
    def test_profile_context_resolves_selection_intent_numerically(
        self,
        selection_penalty,
        expects_auto,
    ):
        X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 24)})
        y = np.linspace(0.5, 2.0, len(X))
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=selection_penalty,
            features={"x": Numeric()},
        )

        profile = tweedie_module._PowerProfile(model, X, y, np.ones(len(y)), None, "fit")

        assert isinstance(profile.penalty.lambda1, float)
        if expects_auto:
            assert profile.penalty.lambda1 > 0.0
            assert profile.has_lambda1_targets is True
        else:
            assert profile.penalty.lambda1 == pytest.approx(0.0)

    def test_direct_profile_forwards_model_controls_and_lambda2(self, monkeypatch):
        X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 12)})
        y = np.linspace(0.5, 2.0, len(X))
        captured = {}

        def fake_fit_irls_direct(**kwargs):
            captured.update(kwargs)
            return _profile_solver_result(kwargs["X"]), None

        monkeypatch.setattr(fit_ops_module, "fit_irls_direct", fake_fit_irls_direct)
        with pytest.warns(UserWarning, match="convergence='coefficients' is experimental"):
            model = SuperGLM(
                family=TweedieDistribution(p=1.5),
                selection_penalty=0,
                spline_penalty=8.5,
                direct_solve="qr",
                tol=3e-5,
                max_iter=19,
                convergence="coefficients",
                features={"x": Numeric()},
            )
            profile = tweedie_module._PowerProfile(model, X, y, np.ones(len(y)), None, "fit")
        profile(1.5)

        assert captured["lambda2"] == 8.5
        assert captured["max_iter"] == 19
        assert captured["tol"] == pytest.approx(3e-5)
        assert captured["direct_solve"] == "qr"
        assert captured["convergence"] == "coefficients"

    def test_positive_lambda1_without_targets_dispatches_to_direct(self, monkeypatch):
        X = pd.DataFrame(index=np.arange(12))
        y = np.linspace(0.5, 2.0, len(X))
        direct_calls = []

        def fake_fit_irls_direct(**kwargs):
            direct_calls.append(kwargs)
            return _profile_solver_result(kwargs["X"], effective_df=0.0), None

        def fail_pirls(**kwargs):
            raise AssertionError("no-target profile incorrectly dispatched to PIRLS")

        monkeypatch.setattr(fit_ops_module, "fit_irls_direct", fake_fit_irls_direct)
        monkeypatch.setattr(fit_ops_module, "fit_pirls", fail_pirls)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0.25,
            features={},
        )

        profile = tweedie_module._PowerProfile(model, X, y, np.ones(len(y)), None, "fit")
        assert profile.penalty.lambda1 > 0.0
        assert not penalty_has_targets(profile.penalty, profile.clone._groups)

        profile(1.5)

        assert len(direct_calls) == 1

    def test_flexible_spline_profile_matches_independent_fixed_p_fit(self):
        rng = np.random.default_rng(20260716)
        n = 120
        x = np.linspace(0.0, 1.0, n)
        X = pd.DataFrame({"x": x})
        mu = np.exp(1.2 + 0.8 * np.sin(2.0 * np.pi * x))
        y = generate_tweedie_cpg(n, mu=mu, phi=1.5, p=1.5, rng=rng)
        model_kwargs = dict(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0.01,
            spline_penalty=1000.0,
            features={"x": Spline(n_knots=20)},
        )

        independent = SuperGLM(**model_kwargs)
        independent.fit(X, y)
        independent_phi = profile_phi_at(y, independent.predict(X), np.ones(n), 1.5).phi

        _, phi, _ = self._profile_at_one_point(SuperGLM(**model_kwargs), X, y, "fit")

        assert phi == pytest.approx(independent_phi, rel=1e-10, abs=1e-10)

    def test_reml_profile_uses_offset_aware_fitted_mean(self):
        rng = np.random.default_rng(20260716)
        n = 120
        x = np.linspace(-1.0, 1.0, n)
        X = pd.DataFrame({"x": x})
        offset = 1.2 * np.sin(np.pi * x) + 0.3 * x
        mu = np.exp(0.7 + 0.25 * x + offset)
        y = generate_tweedie_cpg(n, mu=mu, phi=1.2, p=1.5, rng=rng)
        model_kwargs = dict(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x": Spline(n_knots=6, penalty="ssp")},
        )

        independent = SuperGLM(**model_kwargs)
        # Candidate fits run at the search tolerance; parity at 1e-9
        # requires the independent fit at the same bar.
        independent.fit_reml(X, y, offset=offset, reml_tol=tweedie_module._SEARCH_REML_TOL)
        independent_mu = independent._fit_mu
        assert independent_mu is not None
        independent_phi = independent.result.phi_likelihood
        independent_nll = independent._reml_result.objective / n
        offset_free = profile_phi_at(y, independent.predict(X), np.ones(n), 1.5)

        _, phi, nll = self._profile_at_one_point(
            SuperGLM(**model_kwargs), X, y, "fit_reml", offset=offset
        )

        assert phi == pytest.approx(independent_phi, rel=1e-9, abs=1e-9)
        assert nll == pytest.approx(independent_nll, rel=1e-9, abs=1e-9)
        # Dropping the offset from the candidate mean is a gross error, not round-off.
        assert abs(phi - offset_free.phi) > 1.0
        assert abs(nll - offset_free.criterion / n) > 0.5

    def test_low_level_ordinary_profile_and_later_probe_leave_caller_unchanged(self):
        rng = np.random.default_rng(20260716)
        n = 48
        x = np.linspace(-1.0, 1.0, n)
        X = pd.DataFrame({"x": x})
        offset = 0.3 * x
        mu = np.exp(0.5 + 0.2 * x + offset)
        y = generate_tweedie_cpg(n, mu=mu, phi=1.0, p=1.5, rng=rng)
        model = SuperGLM(
            family=TweedieDistribution(p=1.4),
            selection_penalty=0,
            features={"x": Numeric()},
        )
        model.fit(X, y, offset=offset)
        snapshot = _snapshot_fitted_model(model, X, offset=offset)

        result = search_power(
            model, X, y, np.ones(n), offset, fit_mode="fit", p_bounds=(1.4, 1.6), xatol=0.05
        )
        result._objective(1.7)

        _assert_fitted_model_unchanged(model, X, snapshot, offset=offset)

    def test_low_level_profile_keeps_unfitted_shorthand_configuration_immutable(self):
        rng = np.random.default_rng(20260716)
        n = 40
        X = pd.DataFrame({"x": np.linspace(0.0, 1.0, n)})
        y = generate_tweedie_cpg(
            n,
            mu=np.exp(0.5 + 0.2 * X["x"].to_numpy()),
            phi=1.0,
            p=1.5,
            rng=rng,
        )
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            spline_penalty=2.0,
            splines=["x"],
            n_knots=7,
            degree=2,
        )
        assert model._specs == {}
        snapshot = pickle.dumps(model.__dict__, protocol=5)

        result = search_power(
            model, X, y, np.ones(n), None, fit_mode="fit", p_bounds=(1.45, 1.55), xatol=0.05
        )

        assert np.isfinite(result.nll)
        assert pickle.dumps(model.__dict__, protocol=5) == snapshot

    def test_low_level_reml_profile_and_later_probe_leave_caller_unchanged(self):
        rng = np.random.default_rng(20260716)
        n = 48
        x = np.linspace(-1.0, 1.0, n)
        X = pd.DataFrame({"x": x})
        offset = 0.4 * np.sin(np.pi * x)
        mu = np.exp(0.4 + 0.3 * x + offset)
        y = generate_tweedie_cpg(n, mu=mu, phi=1.0, p=1.5, rng=rng)
        model = SuperGLM(
            family=TweedieDistribution(p=1.4),
            selection_penalty=0,
            spline_penalty=0.25,
            features={"x": Spline(n_knots=5, penalty="ssp")},
        )
        model.fit_reml(X, y, offset=offset, max_reml_iter=5)
        snapshot = _snapshot_fitted_model(model, X, offset=offset)

        result = search_power(
            model, X, y, np.ones(n), offset, fit_mode="fit_reml", p_bounds=(1.4, 1.6), xatol=0.05
        )
        result._objective(1.7)

        _assert_fitted_model_unchanged(model, X, snapshot, offset=offset)

    def test_reml_profile_clone_uses_configured_lambda2_not_previous_reml_lambdas(self):
        rng = np.random.default_rng(20260716)
        n = 40
        X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, n)})
        y = generate_tweedie_cpg(
            n,
            mu=np.exp(0.4 + 0.2 * X["x"].to_numpy()),
            phi=1.0,
            p=1.5,
            rng=rng,
        )
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            spline_penalty=0.25,
            features={"x": Spline(n_knots=5, penalty="ssp")},
        )
        model.fit_reml(X, y, max_reml_iter=5)
        assert model._reml_lambdas is not None

        profile = tweedie_module._PowerProfile(model, X, y, np.ones(n), None, "fit_reml")

        assert profile.clone.lambda2 == model.lambda2 == 0.25


class TestLowPowerProfiles:
    """The Brent search near p = 1, where rounded data can fake an edge maximum."""

    @pytest.mark.slow
    def test_low_p_boundary_regression(self):
        """Low-p profiles should not spuriously prefer the lower bound."""
        # With every row forced onto the saddlepoint -- the leak this pinned on
        # master -- the search landed on the 1.10 bound at this size.
        X, y, _ = _tweedie_data(n=1_100, p_true=1.25, seed=7)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )

        result = model.estimate_p(X, y, p_bounds=(1.1, 1.9))

        assert result.p_hat > 1.15
        assert not any("search bound" in warning for warning in result.warnings)

    def test_low_p_profile_completes_without_warning(self):
        """A power near 1 is estimated from the exact series with nothing to disclose."""
        X, y, _ = _tweedie_data(n=2_500, p_true=1.08, seed=4)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = model.estimate_p(X, y, p_bounds=(1.05, 1.9))

        messages = [str(item.message) for item in caught]
        assert not messages
        assert result.warnings == []
        assert result.converged

    def test_regular_profile_has_no_warning(self):
        """Typical interior fits should not warn."""
        X, y, _ = _tweedie_data(n=2_500, p_true=1.25, seed=7)
        model = SuperGLM(
            family=TweedieDistribution(p=1.5),
            selection_penalty=0,
            features={"x1": Numeric()},
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = model.estimate_p(X, y, p_bounds=(1.05, 1.9))

        assert not caught
        assert result.warnings == []
