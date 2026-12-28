"""NB2 theta estimation correctness fixtures (2026-08-20 audit, findings B1/B2).

Every test here fails against v0.28.0 and passes with the safeguarded,
data-started theta solve (B2) and the post-REML joint theta/lambda fixed
point (B1). The mgcv reference values are printed by
``tests/oracles/dispersion_mgcv_reference.R`` (R 4.5.0, mgcv 1.9-5) run as a
black box on the committed fixture CSVs; the cases are documented in
``notes/audit/2026-08-20-distribution-estimation/README.md`` (sections 3.3-3.4).

Fixture provenance (all synthetic):
- ``nb_clamp005.csv``: n=4000, mu = exp(1.2 + 0.8 sin(2 pi x)), theta_true=0.05
  (heavy but realistic overdispersion). mgcv ``nb()`` theta: 0.05068.
  v0.28.0 published theta_hat = 50.0 with converged=True and no warning.
- ``nb_worst.csv``: n=3000, mu = exp(0.8 + 1.5 sin(6 pi x)), theta_true=1.0
  (high-frequency truth the pre-REML calibration smoothing cannot follow).
  mgcv ``nb()`` theta: 0.99574. v0.28.0 published theta_hat = 0.5541 (-45%).
"""

import html
import math
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from superglm import Constraint, LambdaPolicy, Numeric, PSpline, RandomEffect, SuperGLM
from superglm.distributions import NegativeBinomial
from superglm.features.spline import CubicRegressionSpline
from superglm.profiling.nb import NBThetaBoundWarning

FIXTURES = Path(__file__).parent / "fixtures"

MGCV_THETA_CLAMP005 = 0.05067559
MGCV_THETA_HIFREQ = 0.9957376


def _fit_auto_theta(csv_name: str, n_knots: int) -> SuperGLM:
    data = pd.read_csv(FIXTURES / csv_name)
    model = SuperGLM(
        features={"x": CubicRegressionSpline(n_knots=n_knots)},
        family=NegativeBinomial("auto"),
    )
    model.fit_reml(data[["x"]], data["y"].to_numpy(dtype=np.float64))
    return model


class TestThetaWrongRootAndClamp:
    """Finding B2: the fixed-start Newton took the wrong root and the
    (0.1, 50.0) clamp published it silently with converged=True."""

    def test_heavy_overdispersion_recovers_mgcv_theta(self):
        """theta_true=0.05 must publish ~0.0507, not the 50.0 upper clamp.

        On v0.28.0 this exact fit publishes theta_hat = 50.0 (the wrong end
        of the parameter space, three orders of magnitude off, 17209 nats
        worse than the profile optimum) with converged=True and no warning.
        """
        model = _fit_auto_theta("nb_clamp005.csv", n_knots=10)
        theta_hat = float(model._distribution.theta)
        assert theta_hat == pytest.approx(MGCV_THETA_CLAMP005, rel=0.10)
        result = model._nb_profile_result
        assert result.converged
        # Published family and profile result must describe the same fit.
        assert float(result.theta_hat) == theta_hat

    def test_near_poisson_data_escapes_the_legacy_ceiling(self):
        """theta_true=150: the free profile optimum (~340) must be reachable.

        On v0.28.0 the (0.1, 50.0) clamp stops at theta_hat = 50.0 exactly,
        overstating V(mu_bar) by ~6.5% and stopping the NB fit ~9 AIC short
        of the Poisson fit it should approach (audit section 3.4).
        """
        n, seed, theta_true = 4000, 29, 150.0
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 1, n)
        mu_true = np.exp(1.2 + 0.8 * np.sin(2 * np.pi * x))
        y = rng.negative_binomial(theta_true, theta_true / (theta_true + mu_true))
        model = SuperGLM(
            features={"x": CubicRegressionSpline(n_knots=10)},
            family=NegativeBinomial("auto"),
        )
        model.fit_reml(pd.DataFrame({"x": x}), y.astype(np.float64))
        theta_hat = float(model._distribution.theta)
        # The audit's wide-bounds reference optimum on this design is ~340.
        assert theta_hat > 100.0
        assert theta_hat == pytest.approx(340.0, rel=0.35)
        assert model._nb_profile_result.converged

    def test_theta_ml_walks_downhill_from_the_legacy_start(self):
        """The inner solve from theta=1.0 must descend toward the optimum.

        On v0.28.0 the unsafeguarded Newton from 1.0 ascends the NLL and the
        clip converts the runaway into the 50.0 upper bound (returned here as
        a bare float), so the value assertion below reads 50.0.
        """
        from superglm.profiling.nb import solve_theta

        data = pd.read_csv(FIXTURES / "nb_clamp005.csv")
        y = data["y"].to_numpy(dtype=np.float64)
        weights = np.ones(len(y))
        mu = np.full(len(y), y.mean())
        solve = solve_theta(y, mu, weights, 1.0, weight_semantics="frequency", bounds=(1e-8, 1e8))
        assert solve.theta < 0.2
        assert not solve.at_bound

    def test_user_bounds_bind_loudly_and_honestly(self):
        """A user-supplied bound that binds must warn and report converged=False.

        On v0.28.0 the same call publishes theta_hat = 50.0 (the *upper*
        bound, on the wrong side of the optimum) with converged=True and no
        warning; NBThetaBoundWarning does not exist there.
        """
        from superglm.profiling.nb import NBThetaBoundWarning, estimate_nb_theta

        data = pd.read_csv(FIXTURES / "nb_clamp005.csv")
        y = data["y"].to_numpy(dtype=np.float64)
        model = SuperGLM(
            features={"x": CubicRegressionSpline(n_knots=10)},
            family=NegativeBinomial(theta=1.0),
        )
        with pytest.warns(NBThetaBoundWarning, match="lower search bound"):
            result = estimate_nb_theta(model, data[["x"]], y, theta_bounds=(0.1, 50.0))
        # The bracketed solve stops at the *near* end of the constraint.
        assert result.theta_hat == pytest.approx(0.1, rel=1e-6)
        assert not result.converged

    @pytest.mark.parametrize("fit_mode", ["fit", "reml"])
    def test_a_bound_the_user_set_says_nothing_about_the_data(self, fit_mode):
        """A narrow caller-supplied ``theta_bounds`` reports where the search stopped, not a data limit.

        If this fails, an overdispersed dataset (optimum near 1.0) is misreported as at most
        Poisson-dispersed when capped at 0.2, or as beyond the searchable range when floored at 5.
        """
        from superglm.profiling.nb import NBThetaBoundWarning

        data = pd.read_csv(FIXTURES / "nb_worst.csv")
        for bounds, best in (((0.05, 0.2), "above"), ((5.0, 9.0), "below")):
            model = SuperGLM(
                features={"x": CubicRegressionSpline(n_knots=20)}, family=NegativeBinomial(1.0)
            )
            with pytest.warns(NBThetaBoundWarning, match=f"best size is {best} it") as caught:
                result = model.estimate_theta(
                    data[["x"]], data["y"], fit_mode=fit_mode, theta_bounds=bounds
                )
            assert not result.converged
            assert not re.search(
                "Poisson|searchable range", " ".join(str(w.message) for w in caught)
            )


class TestLargeThetaScoreStability:
    """Review round 2, P1: the naive profile score cancels catastrophically
    in the near-Poisson decades the widened bounds newly admit."""

    @staticmethod
    def _poisson_rows():
        rng = np.random.default_rng(29)
        n = 4000
        mu = np.exp(1.2 + 0.8 * np.sin(2 * np.pi * rng.uniform(0, 1, n)))
        y = rng.poisson(mu).astype(np.float64)
        return y, mu, np.ones(n)

    def test_large_theta_score_is_likelihood_geometry_not_roundoff(self):
        """theta^2 * score must be a stable positive constant on Poisson data.

        The true profile score on exactly-Poisson data is positive for every
        theta (the likelihood increases toward the Poisson limit) and decays
        as theta^-2. The naive digamma/log/ratio form obtains that O(th^-2)
        value by cancelling O(th^-1) pieces computed from O(log th)-sized
        intermediates: measured on this fixture it drifts to +661/th^2 at
        1e7 and flips sign to -4854/th^2 at 1e8 - a bracketing solve reads
        that flip as a root and publishes an arbitrary interior estimate
        with converged=True, silently, exactly in the regime the widened
        bounds enabled. The stable large-theta expansion holds
        theta^2 * score at +316.88 through 1e9.
        """
        from superglm.profiling.nb import theta_score

        y, mu, weights = self._poisson_rows()
        scaled = {
            theta: theta * theta * theta_score(y, mu, weights, theta, weight_semantics="frequency")
            for theta in (1e6, 1e7, 1e8)
        }
        for theta, value in scaled.items():
            assert value > 0.0, f"score sign lost to roundoff at theta={theta:g}"
        reference = scaled[1e6]
        for theta, value in scaled.items():
            assert value == pytest.approx(reference, rel=0.02), (
                f"theta^2 * score is not stable at theta={theta:g}"
            )

    def test_branches_agree_where_both_are_accurate(self):
        """The expansion must join the naive form seamlessly at the switch."""
        from scipy.special import digamma

        from superglm.profiling import nb as nb_module

        y, mu, weights = self._poisson_rows()
        theta = 2.0e4  # naive form still accurate; force the expansion here

        def naive(theta_value):
            return float(
                np.sum(
                    weights
                    * (
                        digamma(y + theta_value)
                        - digamma(theta_value)
                        + np.log(theta_value)
                        + 1.0
                        - np.log(theta_value + mu)
                        - (y + theta_value) / (mu + theta_value)
                    )
                )
            )

        original = nb_module._THETA_SCORE_ASYMPTOTIC_MIN
        try:
            nb_module._THETA_SCORE_ASYMPTOTIC_MIN = 1.0
            expansion = nb_module.theta_score(y, mu, weights, theta, weight_semantics="frequency")
        finally:
            nb_module._THETA_SCORE_ASYMPTOTIC_MIN = original
        assert expansion == pytest.approx(naive(theta), rel=1e-6)

    def test_poisson_data_reports_the_ceiling_honestly(self):
        """With a trustworthy sign the solve walks to the bound and says so."""
        from superglm.profiling.nb import solve_theta

        y, mu, weights = self._poisson_rows()
        solve = solve_theta(y, mu, weights, 1.0, weight_semantics="frequency", bounds=(1e-8, 1e8))
        assert solve.at_upper
        assert solve.theta == 1e8

    def test_one_light_policy_does_not_put_every_row_on_the_cancelling_form(self):
        """A user estimating NB2 size on under-dispersed weighted counts would see a spurious finite converged size near 1e7 if one light row forced every row onto the cancelling digamma form.

        With 0 or 1 events per row at a common rate, the exact score is positive at every finite
        size; the search must stop at the upper bound (1e8) with ``converged=False`` and warn on
        the Poisson limit.
        """
        w = np.tile(np.r_[0.003, np.full(9, 0.25), np.full(20, 0.5), np.ones(70)], 2)
        claims = np.tile(np.r_[0.0, np.ones(4), np.zeros(95)], 2)
        X = pd.DataFrame({"x": np.repeat([0.0, 1.0], 100)})
        model = SuperGLM(
            family=NegativeBinomial(1.0), features={"x": Numeric()}, selection_penalty=0.0
        )
        with pytest.warns(NBThetaBoundWarning, match="Poisson limit"):
            result = model.estimate_theta(X, claims / w, sample_weight=w)
        assert result.theta_hat == 1e8
        assert not result.converged


class TestAlternationToleranceIsRelative:
    """Review round 2, P2: an absolute xatol=1e-2 accepts order-of-magnitude
    jumps below theta=0.01 now that the search range admits them."""

    def test_small_theta_steps_do_not_satisfy_the_absolute_reading(self, monkeypatch):
        from types import SimpleNamespace

        from superglm.features import Numeric
        from superglm.model import fit_ops
        from superglm.profiling import nb as nb_module

        X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 24)})
        y = np.resize(np.array([1.0, 2.0, 3.0]), len(X))
        model = SuperGLM(
            family=NegativeBinomial(theta=1.0),
            selection_penalty=0.0,
            features={"x": Numeric()},
        )

        def result_for(dm):
            return SimpleNamespace(
                beta=np.zeros(dm.p),
                intercept=float(np.log(np.mean(y))),
                n_iter=1,
                converged=True,
            )

        monkeypatch.setattr(
            fit_ops, "fit_irls_direct", lambda **kwargs: (result_for(kwargs["X"]), None)
        )
        monkeypatch.setattr(fit_ops, "fit_pirls", lambda **kwargs: result_for(kwargs["X"]))
        # A scripted alternation still moving 60% per step at theta ~ 0.002:
        # the absolute reading (|0.002 - 0.005| = 0.003 < 0.01) stops on the
        # second iterate; the relative reading continues to the settled one.
        script = iter([0.005, 0.002, 0.0019998, 0.0019998])
        monkeypatch.setattr(
            nb_module,
            "solve_theta",
            lambda *args, **kwargs: nb_module.ThetaSolve(
                theta=next(script), at_lower=False, at_upper=False
            ),
        )
        result = nb_module.estimate_nb_theta(model, X, y, maxiter=10)
        assert result.theta_hat == pytest.approx(0.0019998, rel=1e-9)


class TestProfilePlotSmallTheta:
    """Review round 2, P2: the plot grid's fixed 0.01 floor made every
    estimate in the newly admitted (1e-8, 0.01) band unplottable."""

    def test_profile_plot_reaches_a_small_theta_estimate(self):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")

        from superglm.features import Numeric
        from superglm.profiling.nb import estimate_nb_theta

        rng = np.random.default_rng(41)
        n = 4000
        x = rng.uniform(-1.0, 1.0, n)
        mu_true = np.exp(1.0 + 0.2 * x)
        theta_true = 0.003
        y = rng.negative_binomial(theta_true, theta_true / (theta_true + mu_true)).astype(
            np.float64
        )
        model = SuperGLM(
            family=NegativeBinomial(theta=1.0),
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        result = estimate_nb_theta(model, pd.DataFrame({"x": x}), y)
        assert result.theta_hat < 0.01, "fixture must land in the sub-0.01 band"
        axis = result.profile_plot()
        try:
            # The profile CURVE itself must reach below the estimate; the
            # axes' xlim is no instrument (the MLE axvline extends it even
            # when the curve's grid never gets there).
            curve_grid_lo = float(np.min(axis.get_lines()[0].get_xdata()))
            assert curve_grid_lo < float(result.theta_hat)
        finally:
            import matplotlib.pyplot as plt

            plt.close(axis.figure)


class TestSmallThetaSurvivability:
    """Review round 3, P2s: absolute-scale leftovers of the (0.1, 50) era in
    the CI root find and the iteration cache, below theta = 1e-4."""

    @staticmethod
    def _tiny_theta_rows(theta_true=3e-5, n=30_000, seed=53):
        rng = np.random.default_rng(seed)
        mu = np.full(n, 2.0)
        y = rng.negative_binomial(theta_true, theta_true / (theta_true + mu)).astype(np.float64)
        return y, mu, np.ones(n)

    def test_ci_endpoints_sit_on_the_lrt_crossing_at_tiny_theta(self):
        """The theta interval must return the chi-squared crossing, not an
        arbitrary in-bracket point.

        With theta_hat ~ 3e-5 the whole lower bracket is narrower than the
        historical absolute xtol=1e-4, so brentq declared convergence
        anywhere inside it; the defining property |LRT(endpoint) - cutoff|
        was violated by orders of magnitude. Relative tolerances restore it
        at every scale.
        """
        from scipy.stats import chi2

        from superglm.profiling.nb import NBProfileResult, nb_nll, solve_theta

        y, mu, weights = self._tiny_theta_rows()
        solve = solve_theta(y, mu, weights, 1.0, weight_semantics="frequency", bounds=(1e-8, 1e8))
        assert not solve.at_bound and solve.theta < 1e-4
        theta_hat = solve.theta
        w_sum = float(np.sum(weights))
        nll_hat = nb_nll(y, mu, weights, theta_hat, weight_semantics="frequency")
        result = NBProfileResult(
            theta_hat,
            nll_hat,
            True,
            _y=y,
            _mu=mu,
            _weights=weights,
            _weight_semantics="frequency",
        )
        ci_lo, ci_hi = result.ci()
        assert 0.0 < ci_lo < theta_hat < ci_hi
        cutoff = float(chi2.ppf(0.95, 1))
        for endpoint in (ci_lo, ci_hi):
            lrt = (
                2.0
                * w_sum
                * (nb_nll(y, mu, weights, endpoint, weight_semantics="frequency") - nll_hat)
            )
            assert lrt == pytest.approx(cutoff, rel=0.02), (
                f"endpoint {endpoint:g} is not on the LRT crossing: {lrt:.4f}"
            )


class TestJointConvergenceHonesty:
    """Review round 3, P2 (most serious): theta stationarity at an
    unfinished REML fit is not a joint fixed point."""

    def test_budget_exhausted_reml_is_not_published_as_converged(self):
        """A max_reml_iter budget that exhausts must surface in the NB flag.

        Warm-started alternation can bring theta to stationarity across
        refits whose final REML attempt still reports converged=False (here:
        the hi-freq fixture under max_reml_iter=1 reaches theta = 1.006, the
        joint answer, while lambda's optimizer never finished). Publishing
        converged=True there is the defect class this release exists to
        remove - an unfinished estimate reporting success - reintroduced one
        level up.
        """
        data = pd.read_csv(FIXTURES / "nb_worst.csv")
        model = SuperGLM(
            features={"x": CubicRegressionSpline(n_knots=20)},
            family=NegativeBinomial("auto"),
        )
        model.fit_reml(data[["x"]], data["y"].to_numpy(dtype=np.float64), max_reml_iter=1)
        assert model._reml_result.converged is False
        result = model._nb_profile_result
        assert result.converged is False


class TestJointRefitLimit:
    def test_an_exhausted_joint_refit_is_warned_about_and_recorded(self, monkeypatch):
        """The hi-freq fixture's theta moves at the REML fit; a limit of no refits stops it."""
        import superglm.model.fit_ops as fit_ops

        monkeypatch.setattr(fit_ops, "_NB_JOINT_MAX_REFITS", 0)
        data = pd.read_csv(FIXTURES / "nb_worst.csv")
        # The start is the fit at the configured penalty, 0.1 over x when the
        # fixture was calibrated: 0.1 / hbar**3 in the knot intervals it is
        # now measured in.
        hbar = float(np.ptp(data["x"])) / 21
        model = SuperGLM(
            features={"x": CubicRegressionSpline(n_knots=20)},
            family=NegativeBinomial("auto"),
            spline_penalty=0.1 / hbar**3,
        )
        with pytest.warns(UserWarning, match="did not reach a joint fixed point"):
            model.fit_reml(data[["x"]], data["y"].to_numpy(dtype=np.float64))
        result = model._nb_profile_result
        assert result.converged is False
        assert any("did not reach a joint fixed point" in message for message in result.warnings)
        # theta_hat (about 0.55) is far off the score root at the published mean
        # (about 1.0): the interval is inverted from that root, and says so.
        with pytest.warns(UserWarning, match="not the optimum at the published mean"):
            interval = result.interval(0.05)
        _, optimum_nll = result._optimum()
        cutoff = chi2.ppf(0.95, 1)
        for end, censored in (
            (interval.lower, interval.lower_censored),
            (interval.upper, interval.upper_censored),
        ):
            if censored:
                continue
            # The statistic from the optimum crosses the cutoff at each end, to the
            # interval's 1e-6 in log theta times its slope there.
            h = 1e-4
            slope = (
                result._size
                * (result._profile_nll(end * math.exp(h)) - result._profile_nll(end * math.exp(-h)))
                / h
            )
            statistic = 2.0 * result._size * (result._profile_nll(end) - optimum_nll)
            assert abs(statistic - cutoff) <= 2.0 * abs(slope) * 1e-6
        assert model.summary()._info["nb_theta_ci_status"] == "caution"
        # The plot measures the statistic from the same optimum: it never dips
        # below zero, and is zero there (theta_hat's baseline would sit below it).
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with pytest.warns(UserWarning, match="not the optimum at the published mean"):
            ax = result.profile_plot(0.05)
        statistic = ax.lines[0].get_ydata()
        assert min(statistic) == 0.0
        plt.close(ax.figure)


class TestThetaBesideARandomEffect:
    """Joint NB2 theta and REML alternation beside a thin random effect (two rows per level).

    Theta and the random effect compete to explain the same dispersion, so plain
    alternation contracts linearly and can exhaust the refit budget.
    """

    @staticmethod
    def _book() -> tuple[pd.DataFrame, np.ndarray]:
        rng = np.random.default_rng(1)
        x = rng.uniform(size=600)
        broker = rng.permutation(np.arange(600) % 300).astype(str)
        mu = np.exp(0.4 * np.sin(6 * x))
        y = rng.poisson(mu * rng.gamma(1.2, 1 / 1.2, 600)).astype(float)
        return pd.DataFrame({"broker": broker}), y

    @staticmethod
    def _brokers(rows: int, brokers: int) -> tuple[pd.DataFrame, np.ndarray]:
        """Generate ``brokers`` groups of ``rows`` count observations each, with spread 0.3 and true NB2 size 1.2."""
        rng = np.random.default_rng([1, rows, 5, 3])
        broker = np.repeat(np.arange(brokers), rows)
        mu = 0.5 * np.exp(rng.normal(0.0, 0.3, brokers)[broker])
        y = rng.poisson(mu * rng.gamma(1.2, 1 / 1.2, broker.size)).astype(float)
        return pd.DataFrame({"broker": broker.astype(str)}), y

    @staticmethod
    def _fit(X, y, theta) -> SuperGLM:
        family = NegativeBinomial(theta)
        return SuperGLM(features={"broker": RandomEffect()}, family=family).fit_reml(X, y)

    @pytest.mark.parametrize("rows, brokers", [(2, 200), (20, 60)])
    def test_the_size_minimises_the_criterion_that_chose_the_smoothing(self, rows, brokers):
        """Under ``fit_reml``, the estimated NB2 size minimises the REML criterion across fixed-size fits.

        If this fails, overfitted random-effect means bias theta sharply upward (13.84 instead of
        1.18 at 2 rows per level, and 1.079 instead of 0.967 at 20 rows per level). The 0.02 bound
        allows for the quadratic interpolation step.
        """
        X, y = self._brokers(rows, brokers)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model = self._fit(X, y, "auto")
        assert model._nb_profile_result.converged
        below, at, above = (
            self._fit(X, y, model.theta_ * math.exp(step))._reml_result.objective
            for step in (-0.1, 0.0, 0.1)
        )
        least = 0.05 * (below - above) / (below - 2.0 * at + above)
        assert abs(least) < 0.02
        # Published predictions match a fixed-theta fit_reml at the estimated size.
        given = self._fit(X, y, model.theta_)
        np.testing.assert_allclose(given.predict(X), model.predict(X), rtol=1e-4)

    def test_the_reported_objective_compares_two_sizes_under_prior_weights(self):
        """A user comparing REML objectives across NB2 sizes under prior weights would see the largest size look best if the objective dropped the theta-dependent prior-weight normaliser."""
        rng = np.random.default_rng(3)
        broker = np.repeat(np.arange(60), 10)
        w = rng.integers(1, 6, broker.size).astype(float)
        mu = 0.8 * np.exp(rng.normal(0.0, 0.3, 60)[broker])
        y = rng.poisson(w * mu * rng.gamma(1.5 * w, 1 / (1.5 * w))) / w
        X = pd.DataFrame({"broker": broker.astype(str)})

        def fit(theta):
            model = SuperGLM(features={"broker": RandomEffect()}, family=NegativeBinomial(theta))
            return model.fit_reml(X, y, sample_weight=w)

        size = fit("auto").theta_
        below, at, above = (
            fit(size * math.exp(step)).reml_diagnostics()["objective"] for step in (-0.1, 0.0, 0.1)
        )
        assert abs(0.05 * (below - above) / (below - 2.0 * at + above)) < 0.02

    def test_a_size_the_rows_cannot_tell_from_the_random_effect_is_said(self):
        """Thin random-effect count models emit one warning kept on the result; dense ones stay quiet.

        If this fails, users either miss the disclosure when rows barely separate the NB2 size
        from a random effect (2 rows per level) or receive a spurious warning with 20 rows per level.
        """
        with pytest.warns(
            UserWarning, match=r"barely separate the negative binomial size.*from 'broker'"
        ) as caught:
            thin = self._fit(*self._brokers(2, 200), "auto")
        assert [str(w.message) for w in caught] == thin._nb_profile_result.warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            ordinary = self._fit(*self._brokers(20, 60), "auto")
        assert ordinary._nb_profile_result.warnings == []

    @pytest.mark.parametrize("seed, scatter", [(1, 0.5), (6, 0.15)], ids=["varied", "flat"])
    def test_the_interval_chooses_the_smoothing_anew(self, seed, scatter):
        """A user requesting a 95% NB2 size interval after ``fit_reml()`` on thin random-effect levels would get a fixed-mean interval 1.4 to 1.8 times too narrow (or too short at the top when the effect collapses) if smoothing were not re-selected at each endpoint."""
        rng = np.random.default_rng(seed)
        broker = np.repeat(np.arange(200), 2)
        mu = np.exp(rng.normal(0.0, scatter, 200)[broker])
        X = pd.DataFrame({"broker": broker.astype(str)})
        y = rng.poisson(mu * rng.gamma(1.2, 1 / 1.2, 400)).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model = self._fit(X, y, "auto")
        result = model._nb_profile_result
        assert (model.result.effective_df < 1.1) == (scatter < 0.5)
        least = model.reml_diagnostics()["objective"]
        for end in result.ci():
            rise = self._fit(X, y, end).reml_diagnostics()["objective"] - least
            assert 2.0 * rise == pytest.approx(chi2.isf(0.05, 1), rel=0.01)

    @pytest.mark.parametrize("lost", ["released", "changed", "returned"])
    def test_an_interval_without_its_rows_is_said_not_to_be_profiled(self, lost):
        """A user fitting with ``retain_fit_state=False`` or mutating the training frame would either retain unwanted row copies on ``estimate_theta()``'s result or receive an unwarned fixed-mean interval from ``ci()``."""
        X, y = self._brokers(5, 40)
        X["unused"] = "a text to look for"
        family = NegativeBinomial(1.0 if lost == "returned" else "auto")
        kept = lost == "changed"
        model = SuperGLM(features={"broker": RandomEffect()}, family=family, retain_fit_state=kept)
        if lost == "returned":
            result = model.estimate_theta(X, y, fit_mode="reml")
        else:
            result = model.fit_reml(X, y)._nb_profile_result
        assert (b"a text to look for" in pickle.dumps(result)) == kept
        if lost == "changed":
            X["broker"] = X["broker"].to_numpy()[::-1]
        with pytest.warns(UserWarning, match="interval could not be profiled"):
            lower, upper = result.ci()
        assert lower < model.theta_ < upper
        assert model.summary()._info["nb_theta_ci"] == (lower, upper)
        assert model.summary()._info["nb_theta_ci_status"] == "censored, approximate"

    @staticmethod
    def _three_rows_a_broker(seed: int) -> tuple[pd.DataFrame, np.ndarray]:
        rng = np.random.default_rng(seed)
        broker = np.tile(np.arange(30), 3)
        mu = np.exp(rng.normal(0.0, 0.5, 30)[broker])
        y = rng.negative_binomial(1.2, 1.2 / (1.2 + mu)).astype(float)
        return pd.DataFrame({"broker": broker.astype(str)}), y

    def test_rows_that_say_nothing_do_not_narrow_the_interval(self):
        """A user with zero-weight rows alongside thin levels would get a narrowed fixed-mean interval (0.373 to 1.267 instead of 0.365 to 1.701) if row counts gated REML profiling."""
        X, y = self._three_rows_a_broker(42)
        padded = pd.concat([X] + [X.iloc[:30]] * 97, ignore_index=True)
        counts, weights = np.r_[y, np.zeros(2910)], np.r_[np.ones(90), np.zeros(2910)]
        model = SuperGLM(features={"broker": RandomEffect()}, family=NegativeBinomial("auto"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            alone = self._fit(X, y, "auto")._nb_profile_result.ci()
            model.fit_reml(padded, counts, sample_weight=weights)
        np.testing.assert_allclose(model._nb_profile_result.ci(), alone, rtol=1e-3)
        np.testing.assert_allclose(alone, (0.3645, 1.7007), rtol=1e-3)

    def test_the_intervals_refits_converge_or_are_said_not_to(self):
        """A user who passed a tight ``max_reml_iter`` to ``fit_reml()`` would get a biased size interval (0.774 instead of 0.728 at the lower end) from unconverged refits, or no warning when a refit fails to converge."""
        X, y = self._three_rows_a_broker(6)
        short, full = (
            SuperGLM(features={"broker": RandomEffect()}, family=NegativeBinomial("auto"))
            .fit_reml(X, y, max_reml_iter=allowed)
            ._nb_profile_result
            for allowed in (2, None)
        )
        assert short.converged
        np.testing.assert_allclose(short.ci(), full.ci(), rtol=2e-3)
        full._refits.limits["max_pirls_iter"] = 1
        with pytest.warns(UserWarning, match="90% interval could not be profiled"):
            full.ci(alpha=0.1)

    def test_a_summary_never_refits_and_ci_refits_once(self, monkeypatch):
        """A user calling ``summary()``, ``metrics().summary()``, workbook export or editor summary after ``fit_reml()`` would pay unexpected refits or see unmarked narrow intervals before ``ci()`` has run, or repeat refits on a second ``ci()``."""
        import superglm.model.fit_ops as fit_ops
        from superglm.editor.widget import _profile_estimate_payload
        from superglm.export.summary import build_summary_export_payload

        X, y = self._brokers(2, 200)
        model = self._fit(X, y, 1.0)
        with pytest.warns(UserWarning, match="times as wide") as caught:
            result = model.estimate_theta(X, y, fit_mode="reml")
        fits, fit = [], fit_ops._fit_reml_in_workspace
        monkeypatch.setattr(
            fit_ops, "_fit_reml_in_workspace", lambda *a, **k: fits.append(1) or fit(*a, **k)
        )

        def shown():
            summaries = model.summary(), model.metrics(X, y).summary()
            book = build_summary_export_payload(model)
            row = {row.metric: row.value for row in book.overview}
            editor = _profile_estimate_payload(result, "nb2_theta")
            seen = {
                (*each._info["nb_theta_ci"], each._info["nb_theta_ci_status"]) for each in summaries
            }
            seen.add(tuple(row[f"NB2 Theta CI {part}"] for part in ("Lower", "Upper", "Status")))
            seen.add(tuple(editor[part] for part in ("ci_low", "ci_high", "ci_status")))
            assert len(seen) == 1
            page = html.unescape(summaries[0]._repr_html_())
            texts = " ".join(str(summaries[0]).split()), page
            return *seen.pop(), (*texts, " ".join(book.notes))

        lower, upper, status, texts = shown()
        assert status == "approximate"
        assert all("] approximate" in text for text in texts[:2])
        for text in texts:
            assert "takes the fitted means as known" in text and str(caught[0].message) in text
        assert not fits
        ends, paid = result.ci(), len(fits)
        assert ends[0] < lower and upper < ends[1]
        *exact, texts = shown()
        assert exact == [*ends, "available"]
        assert not any("approximate" in text or "times as wide" in text for text in texts)
        assert result.ci() == ends and len(fits) == paid > 0

    def test_estimate_theta_by_reml_finds_the_size_fit_reml_does(self):
        """``estimate_theta(fit_mode="reml")`` matches ``fit_reml`` with ``NegativeBinomial("auto")``.

        If this fails, ``estimate_theta`` publishes the biased ordinary-fit size (5.77 here)
        instead of solving jointly under the REML criterion.
        """
        X, y = self._brokers(5, 200)
        model = self._fit(X, y, 1.0)
        result = model.estimate_theta(X, y, fit_mode="reml")
        auto = self._fit(X, y, "auto")
        assert result.converged
        assert model.family.theta == result.theta_hat == pytest.approx(auto.theta_, rel=1e-3)
        np.testing.assert_allclose(model.predict(X), auto.predict(X), rtol=1e-3)

    def test_a_poisson_limit_the_reml_fit_keeps_is_warned_about_once(self):
        """When the refitted REML model still places theta on the upper search bound, the fit
        must emit one ``NBThetaBoundWarning`` naming the Poisson limit and mark
        ``converged=False``.
        """
        from superglm.profiling.nb import NBThetaBoundWarning

        X, _ = self._book()
        y = np.random.default_rng(2).binomial(3, 0.4, len(X)).astype(float)
        model = SuperGLM(features={"broker": RandomEffect()}, family=NegativeBinomial("auto"))
        with pytest.warns(UserWarning) as caught:
            model.fit_reml(X, y)
        bound = [str(w.message) for w in caught if issubclass(w.category, NBThetaBoundWarning)]
        assert bound == model._nb_profile_result.warnings and len(bound) == 1
        assert "Poisson limit" in bound[0]
        assert not model._nb_profile_result.converged

    @staticmethod
    def _single_policy_brokers(seed: int) -> tuple[pd.DataFrame, np.ndarray]:
        """Simulate 64 broker levels (57 single-row, 7 two-row) with true size 3 and log-SD 0.6."""
        rng = np.random.default_rng([810, 1, seed])
        broker = np.r_[np.arange(64), np.arange(7)]
        rng.random(broker.size)
        mu = 6.0 * np.exp(rng.normal(0.0, 0.6, 64)[broker])
        y = rng.negative_binomial(3, 3 / (3 + mu)).astype(float)
        return pd.DataFrame({"broker": broker.astype(str)}), y

    @pytest.mark.pins_behaviour
    @pytest.mark.parametrize("seed, warns", [(2, False), (3, True)])
    def test_the_interval_factor_is_the_solutions_not_the_searchs(self, seed, warns):
        """The warning's interval factor reflects local curvature at the solution, independent of start.

        If this fails, the factor depends on the starting smoothing strength: a collapsed random
        effect (seed 2, local factor 1.008) warns with 2.6x-3.0x, and seed 3 (local factor 2.1)
        shifts between 1.9x and 2.8x. The profiled interval from ``ci()`` must also be independent of the starting smoothing strength.
        """
        X, y = self._single_policy_brokers(seed)

        def fit(theta, start=0.1):
            features = {"broker": RandomEffect()}
            family = NegativeBinomial(theta)
            return SuperGLM(features=features, family=family, spline_penalty=start).fit_reml(X, y)

        ends = []
        for start in (2.0, 100.0):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                result = fit("auto", start)._nb_profile_result
            assert result.converged
            near = [result.theta_hat * math.exp(step) for step in (-0.015, 0.0, 0.015)]
            joint = np.diff([fit(theta)._reml_result.objective for theta in near], n=2)[0]
            fixed_mean = result._size * np.diff([result._profile_nll(t) for t in near], n=2)[0]
            told = re.findall(r"about ([\d.]+) times as wide", " ".join(result.warnings))
            assert len(told) == len(result.warnings) == int(warns)
            for factor in told:
                assert float(factor) == pytest.approx(math.sqrt(fixed_mean / joint), rel=0.05)
            ends.append(result.ci())
        np.testing.assert_allclose(ends[0], ends[1], rtol=0.01)

    def test_an_unfinished_search_gives_no_factor(self, monkeypatch):
        """An unfinished joint search warns that size and levels barely separate, omitting any factor.

        If this fails, a search that exhausts its refit budget still prints a spurious widening
        factor (10.0x here) or tells the user the fit can still be used.
        """
        import superglm.model.fit_ops as fit_ops

        monkeypatch.setattr(fit_ops, "_NB_JOINT_MAX_REFITS", 2)
        X, y = self._single_policy_brokers(3)
        with pytest.warns(UserWarning, match="did not reach a joint fixed point"):
            model = self._fit(X, y, "auto")
        result = model._nb_profile_result
        assert not result.converged
        (said,) = (text for text in result.warnings if "barely separate" in text)
        assert "times as wide" not in said and "can still be used" not in said


class TestTheSizeSearchSmoothsAsTheFit:
    """The starting mean fits in an NB2 size search use the same smoothing parameters as the published fit."""

    @staticmethod
    def _curve() -> tuple[pd.DataFrame, np.ndarray]:
        rng = np.random.default_rng(863)
        x = rng.random(380)
        mu = np.exp(-1 + 4 / (1 + np.exp(-30 * (x - 0.5))))
        return pd.DataFrame({"x": x}), rng.negative_binomial(5, 5 / (mu + 5)).astype(float)

    @staticmethod
    def _model(theta="auto", spline_penalty=0.1, held=None, **spline) -> SuperGLM:
        if held is not None:
            spline["lambda_policy"] = LambdaPolicy.fixed(held)
        return SuperGLM(
            features={"x": PSpline(n_knots=10, **spline)},
            family=NegativeBinomial(theta),
            spline_penalty=spline_penalty,
        )

    @pytest.mark.parametrize("rule", [Constraint.fit.increasing, Constraint.fit.cap(0.8, 1.3)])
    @pytest.mark.parametrize("method", ["fit_reml", "estimate_theta"])
    def test_a_fixed_strength_under_a_shape_rule_is_searched_at(self, rule, method):
        """A shape-constrained spline with a fixed smoothing parameter ignores ``spline_penalty`` in the size search.

        If this fails, the search uses ``spline_penalty`` instead of ``LambdaPolicy.fixed`` (giving
        theta 5.51 instead of 1.53 under an increasing rule), leaving ``theta_hat`` outside its own
        confidence interval while reporting ``converged=True``.
        """
        X, y = self._curve()
        sizes = []
        for start in (0.1, 1e4):
            theta = "auto" if method == "fit_reml" else 1.0
            model = self._model(theta, start, held=1e4, constraint=rule).fit_reml(X, y)
            if method == "estimate_theta":
                model.estimate_theta(X, y)
            result = model._nb_profile_result
            assert result.converged
            assert result._optimum()[0] == pytest.approx(result.theta_hat, rel=1e-3)
            sizes.append(result.theta_hat)
        assert sizes[0] == pytest.approx(sizes[1], rel=1e-3)

    def test_a_fixed_strength_under_a_shape_rule_has_its_interval_refitted(self):
        """A user combining a fixed smoothing strength with an inactive shape rule would get the narrower fixed-mean interval (1.247 to 1.878 instead of 1.238 to 1.896) if the REML criterion were not profiled."""
        X, y = self._curve()
        free, ruled = (
            self._model(held=1e4, **rule).fit_reml(X, y)._nb_profile_result.ci()
            for rule in ({}, {"constraint": Constraint.fit.increasing})
        )
        np.testing.assert_allclose(ruled, free, rtol=1e-3)
        np.testing.assert_allclose(free, (1.238, 1.896), rtol=1e-3)

    def test_a_size_that_misses_at_the_published_fit_is_not_converged(self, monkeypatch):
        """With every smoothing parameter fixed under a shape rule, theta is checked at the published fit.

        ``xatol=10.0`` stops the starting alternation after one mean fit. If this fails, that
        unrefined starting size is published as converged without checking the constrained fit.
        """
        import superglm.model.fit_ops as fit_ops

        X, y = self._curve()
        given = {"held": 1e4, "constraint": Constraint.fit.increasing}
        settled = self._model(**given).fit_reml(X, y).theta_
        result = self._model(1.0, **given).fit_reml(X, y).estimate_theta(X, y, xatol=10.0)
        assert result.converged
        assert result.theta_hat == pytest.approx(settled, rel=2e-3)
        monkeypatch.setattr(fit_ops, "_NB_JOINT_MAX_REFITS", 0)
        model = self._model(1.0, **given).fit_reml(X, y)
        with pytest.warns(UserWarning, match="did not reach a joint fixed point"):
            assert not model.estimate_theta(X, y, xatol=10.0).converged

    @pytest.mark.parametrize(
        "method, term",
        [
            ("fit", {"select": True}),
            ("fit_reml", {"select": True}),
            ("fit_reml", {"held": 21.0}),
        ],
    )
    def test_a_smoothing_dictionary_names_terms(self, method, term):
        """A term-keyed ``spline_penalty`` dictionary matches the equivalent scalar in NB2 size searches.

        If this fails, models with multi-component or fixed-policy splines crash during the
        starting size search with ``KeyError: 'x:null'`` or ``'x:wiggle'``.
        """
        X, y = self._curve()
        sizes = [
            getattr(self._model("auto", penalty, **term), method)(X, y).theta_
            for penalty in (15.0, {"x": 15.0})
        ]
        assert sizes[0] == sizes[1]


class TestThetaFrozenBeforeReml:
    """Finding B1: theta was calibrated before REML at the configured
    smoothing and never revisited, converting lack-of-fit at lambda2=0.1
    into spurious overdispersion."""

    def test_hifreq_design_reaches_the_joint_fixed_point(self):
        """theta_true=1 with a high-frequency truth must land near mgcv.

        On v0.28.0 the pre-REML freeze publishes theta_hat = 0.5541 (-45%):
        the calibration fit at lambda2=0.1 cannot follow sin(6 pi x) and the
        misfit is absorbed into theta. mgcv nb() on the same CSV: 0.99574.
        """
        model = _fit_auto_theta("nb_worst.csv", n_knots=20)
        theta_hat = float(model._distribution.theta)
        assert theta_hat == pytest.approx(MGCV_THETA_HIFREQ, rel=0.05)
        result = model._nb_profile_result
        assert result.converged
        assert float(result.theta_hat) == theta_hat
        # The profile CI must be evaluated at the REML fit and bracket the
        # published estimate.
        ci_lo, ci_hi = result.ci()
        assert ci_lo < theta_hat < ci_hi
