"""Tests for Davies' algorithm and Wood (2013) Bayesian p-values."""

import inspect
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import chi2 as chi2_dist
from scipy.stats import exponnorm, norm
from scipy.stats import f as f_dist

from superglm.stats import davies as davies_module
from superglm.stats import wood_pvalue as wood_pvalue_module
from superglm.stats.davies import psum_chisq, satterthwaite
from superglm.stats.wood_pvalue import (
    _fallback_tail,
    _fractional_tail,
    wood_test_smooth,
)

# ── Davies algorithm ─────────────────────────────────────────────


class TestDavies:
    def test_single_weight_one_is_standard_chi2(self):
        """A single chi²(1) with weight 1 should match scipy chi²(1)."""
        q = 3.84
        p, ifault = psum_chisq(q, np.array([1.0]))
        expected = 1.0 - chi2_dist.cdf(q, 1)
        assert ifault == 0
        np.testing.assert_allclose(p, expected, atol=0.01)

    def test_single_weight_matches_scaled_chi2(self):
        """Single weight w: P[w*chi²(1) > q] = P[chi²(1) > q/w]."""
        w = 2.5
        q = 5.0
        p, ifault = psum_chisq(q, np.array([w]))
        expected = 1.0 - chi2_dist.cdf(q / w, 1)
        assert ifault == 0
        np.testing.assert_allclose(p, expected, atol=0.01)

    def test_equal_weights_is_scaled_chi2(self):
        """k equal weights w: P[w*chi²(k) > q] = P[chi²(k) > q/w]."""
        k = 5
        w = 1.5
        q = 12.0
        weights = np.full(k, w)
        p, ifault = psum_chisq(q, weights)
        expected = 1.0 - chi2_dist.cdf(q / w, k)
        assert ifault == 0
        np.testing.assert_allclose(p, expected, atol=0.01)

    def test_unit_weights_chi2_k(self):
        """k unit weights = chi²(k) distribution."""
        k = 10
        q = 18.31  # chi²(10) 95th percentile
        weights = np.ones(k)
        p, ifault = psum_chisq(q, weights)
        expected = 1.0 - chi2_dist.cdf(q, k)
        assert ifault == 0
        np.testing.assert_allclose(p, expected, atol=0.01)

    def test_zero_q_gives_one(self):
        """P[Q > 0] should be 1 (or very close)."""
        p, ifault = psum_chisq(0.0, np.array([1.0, 2.0]))
        assert p >= 0.99

    def test_large_q_gives_zero(self):
        """Very large q should give p ≈ 0."""
        p, ifault = psum_chisq(1000.0, np.array([1.0, 0.5]))
        assert p < 0.001

    def test_empty_weights(self):
        """The degenerate zero form respects the strict upper-tail event."""
        p1, _ = psum_chisq(0.0, np.array([]))
        assert p1 == 0.0
        p0, _ = psum_chisq(-1.0, np.array([]))
        assert p0 == 1.0
        p2, _ = psum_chisq(5.0, np.array([]))
        assert p2 == 0.0

    def test_higher_df(self):
        """Weights with df > 1."""
        q = 10.0
        weights = np.array([1.0, 1.0])
        df = np.array([3.0, 2.0])
        p, ifault = psum_chisq(q, weights, df=df)
        # sum of chi²(3) + chi²(2) = chi²(5)
        expected = 1.0 - chi2_dist.cdf(q, 5)
        assert ifault == 0
        np.testing.assert_allclose(p, expected, atol=0.01)

    def test_mixed_positive_negative_weights(self):
        """Mixed sign weights should still produce valid probability."""
        q = 2.0
        weights = np.array([2.0, -1.0, 1.5])
        p, ifault = psum_chisq(q, weights)
        assert 0.0 <= p <= 1.0

    def test_equal_unit_weight_far_tail_is_exact_and_monotone(self):
        """Equal weights are the certified chi-square oracle across the tail."""
        q_values = np.logspace(-1.0, np.log10(5e4), 80)
        actual = []
        for q in q_values:
            p_value, ifault = psum_chisq(q, np.ones(5))
            assert ifault == 0
            actual.append(p_value)

        actual = np.asarray(actual)
        expected = chi2_dist.sf(q_values, 5)
        assert np.all(np.diff(actual) <= 0.0)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=100.0 * np.finfo(np.float64).eps,
            atol=0.0,
        )

    def test_unequal_weight_oscillatory_tail_matches_hypoexponential_oracle(self):
        """Two chi-square(2) terms give a closed-form convolution oracle."""
        weights = np.array([1.0, 0.5])
        df = np.array([2.0, 2.0])
        accuracy = 1e-11
        for q in (1.0, 10.0, 30.0):
            p_value, ifault = psum_chisq(q, weights, df=df, acc=accuracy)
            expected = 2.0 * np.exp(-q / 2.0) - np.exp(-q)
            assert ifault == 0
            assert abs(p_value - expected) <= 10.0 * accuracy

    def test_far_tail_is_invariant_to_the_units_of_the_weights(self):
        """Scaling every weight and q by one factor cannot move the tail.

        P[sum(w_j * chi2_j) > q] depends only on the ratios w_j / q, so the
        answer must not depend on the units the caller happens to work in.
        """
        weights = np.array([1.0, 2.0])
        q = 30.0
        reference, reference_ifault = psum_chisq(q, weights)
        assert reference_ifault == 0

        for scale in (1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9):
            p_value, ifault = psum_chisq(q * scale, weights * scale)
            assert ifault == 0, f"weights scaled by {scale:g} were flagged: {p_value}"
            np.testing.assert_allclose(
                p_value,
                reference,
                rtol=1e-8,
                atol=0.0,
                err_msg=f"the tail moved when the weights were scaled by {scale:g}",
            )

    def test_far_tail_matches_hypoexponential_oracle_at_every_weight_magnitude(self):
        """Two chi-square(2) terms keep their closed form at any magnitude.

        The tail is followed down to 6e-7 at the tolerance that can certify it,
        which is where an oscillatory quadrature stops being able to hide.
        """
        for scale in (1.0, 1e4, 1e6, 1e8):
            weights = np.array([scale, 0.5 * scale])
            df = np.array([2.0, 2.0])
            for accuracy, multiples in ((1e-4, (1.0, 10.0, 15.2)), (1e-12, (20.0, 25.0, 30.0))):
                for multiple in multiples:
                    q = multiple * scale
                    expected = 2.0 * np.exp(-q / (2.0 * scale)) - np.exp(-q / scale)
                    p_value, ifault = psum_chisq(q, weights, df=df, acc=accuracy)
                    assert ifault == 0, f"scale {scale:g} at q = {q:g} was flagged: {p_value}"
                    np.testing.assert_allclose(
                        p_value,
                        expected,
                        rtol=1e-8,
                        atol=0.0,
                        err_msg=f"oscillatory tail is wrong at scale {scale:g}, q = {q:g}",
                    )

    def test_ifault_marks_a_tail_that_cannot_be_resolved(self):
        """A tiny unequal-weight tail may be returned only if exact or flagged."""
        q = 100.0
        p_value, ifault = psum_chisq(
            q,
            np.array([1.0, 0.5]),
            df=np.array([2.0, 2.0]),
        )
        expected = 2.0 * np.exp(-q / 2.0) - np.exp(-q)
        if ifault == 0:
            np.testing.assert_allclose(
                p_value,
                expected,
                rtol=100.0 * np.finfo(np.float64).eps,
                atol=0.0,
            )
        else:
            assert ifault == 1

    def test_mixed_form_lower_tail_complement_is_exact_or_flagged(self):
        """A representable complement must be exact; an underflowed one flagged.

        chi-square(2) is chi-square(1) + chi-square(1), so the four unit-df
        components below are the same distribution as the two chi-square(2)
        components of the exact asymmetric-Laplace form -- written so that the
        closed-form early return cannot answer them. That leaves the numerical
        inversion carrying the lower tail, which is what this guards.
        """
        positive_weight = 1.0
        negative_weight = 1e5
        weights = np.array([positive_weight, positive_weight, -negative_weight, -negative_weight])
        df = np.ones(4)
        negative_share = negative_weight / (positive_weight + negative_weight)

        q = -1e6
        expected_complement = negative_share * np.exp(0.5 * q / negative_weight)
        p_value, ifault = psum_chisq(q, weights, df=df)
        assert ifault == 0, f"an exactly resolvable lower tail was flagged: {p_value}"
        np.testing.assert_allclose(
            1.0 - p_value,
            expected_complement,
            rtol=1e-8,
            atol=0.0,
            err_msg="lower-tail complement is wrong",
        )

        # Further down the lower tail the complement (about 1.9e-22 here)
        # underflows the double that carries it. Reporting 1.0 is then the only
        # available answer, and it must not be certified.
        underflowed, underflowed_ifault = psum_chisq(-1e7, weights, df=df)
        assert underflowed == 1.0
        assert underflowed_ifault == 1

    @pytest.mark.parametrize(
        ("weights", "df", "sigma", "lim", "acc"),
        [
            (np.array([1.0]), np.array([1.0, 1.0]), 0.0, 100, 1e-6),
            (np.array([1.0]), np.array([0.0]), 0.0, 100, 1e-6),
            (np.array([np.nan]), None, 0.0, 100, 1e-6),
            (np.array([1.0]), None, -1.0, 100, 1e-6),
            (np.array([1.0]), None, 0.0, 2, 1e-6),
            (np.array([1.0]), None, 0.0, 3.5, 1e-6),
            (np.array([1.0]), None, 0.0, np.inf, 1e-6),
            (np.array([1.0]), None, 0.0, 100, 0.0),
        ],
    )
    def test_invalid_inputs_have_documented_ifault_four(
        self,
        weights,
        df,
        sigma,
        lim,
        acc,
    ):
        p_value, ifault = psum_chisq(
            1.0,
            weights,
            df=df,
            sigma=sigma,
            lim=lim,
            acc=acc,
        )
        assert np.isnan(p_value)
        assert ifault == 4

    def test_documented_accuracy_and_ifault_contract_matches_behaviour(self):
        """`acc` is clamped and ifault=1 is broader than non-convergence.

        Both are deliberate, and both differ from what a caller reading the
        signature would assume, so the docstring has to state them.
        """
        weights = np.array([1.0, 0.5])
        df = np.array([2.0, 2.0])
        q = 30.0
        floor = 1e-10
        ceiling = 50.0 * np.finfo(np.float64).eps

        # Anything looser than the internal floor is ignored, ...
        assert psum_chisq(q, weights, df=df, acc=1e-2) == psum_chisq(q, weights, df=df, acc=floor)
        # ... anything tighter than the resolution of the integrand is too, ...
        assert psum_chisq(q, weights, df=df, acc=1e-16) == psum_chisq(
            q, weights, df=df, acc=ceiling
        )
        # ... and in between the request is honoured: this tail is certifiable
        # at 1e-12 and not at 1e-10.
        assert psum_chisq(q, weights, df=df, acc=1e-12)[1] == 0
        assert psum_chisq(q, weights, df=df, acc=floor)[1] == 1

        documentation = inspect.getdoc(psum_chisq)
        assert "1e-10" in documentation, "the acc clamp is not documented"
        assert "certified" in documentation, (
            "ifault=1 is documented as non-convergence alone, but it also covers "
            "converged integrals whose value cannot be certified"
        )

    @pytest.mark.parametrize("q", [-5.0, -1.0, 0.0, 1.0, 5.0, 20.0])
    def test_mixed_sign_tail_orientation_matches_asymmetric_laplace(self, q):
        """A difference of chi-square(2) terms has an exact two-sided oracle."""
        positive_weight = 2.0
        negative_weight = 0.7
        p_value, ifault = psum_chisq(
            q,
            np.array([positive_weight, -negative_weight]),
            df=np.array([2.0, 2.0]),
            acc=1e-12,
        )
        if q < 0.0:
            expected = 1.0 - negative_weight / (positive_weight + negative_weight) * np.exp(
                q / (2.0 * negative_weight)
            )
        else:
            expected = (
                positive_weight
                / (positive_weight + negative_weight)
                * np.exp(-q / (2.0 * positive_weight))
            )

        assert ifault == 0
        np.testing.assert_allclose(p_value, expected, rtol=2e-11, atol=2e-13)

    @pytest.mark.parametrize("direction", [-1.0, 1.0])
    def test_mixed_sign_tail_is_continuous_at_numerically_nonzero_q(self, direction):
        """Tiny nonzero q must not enter an ill-conditioned inversion limit.

        Split into unit-df components so that the exact two-term early return
        cannot answer it: the oracle stays closed-form while the direct
        inversion is the code actually under test, at every weight magnitude.
        """
        for scale in (1.0, 1e4, 1e6, 1e8):
            positive_weight = 0.15 * scale
            negative_weight = 7.0 * scale
            weights = np.array(
                [positive_weight, positive_weight, -negative_weight, -negative_weight]
            )
            q = direction * 32.0 * np.finfo(np.float64).eps * negative_weight
            p_value, ifault = psum_chisq(q, weights, df=np.ones(4), acc=1e-12)
            if q < 0.0:
                expected = 1.0 - negative_weight / (positive_weight + negative_weight) * np.exp(
                    q / (2.0 * negative_weight)
                )
            else:
                expected = (
                    positive_weight
                    / (positive_weight + negative_weight)
                    * np.exp(-q / (2.0 * positive_weight))
                )

            assert ifault == 0, f"scale {scale:g} was flagged: {p_value}"
            np.testing.assert_allclose(
                p_value,
                expected,
                rtol=1e-10,
                atol=0.0,
                err_msg=f"tail is discontinuous at q = {q:g} for scale {scale:g}",
            )

    def test_mixed_sign_small_q_between_direct_and_fourier_scales(self):
        """A q far below the weight scale must still be resolved exactly.

        Unit-df components again keep the exact early return out of the way, so
        the small-frequency inversion branch is the one being measured.
        """
        for scale in (1.0, 1e4, 1e6, 1e8):
            positive_weight = 1.0 * scale
            negative_weight = 0.1 * scale
            weights = np.array(
                [positive_weight, positive_weight, -negative_weight, -negative_weight]
            )
            q = 5e-8 * scale
            p_value, ifault = psum_chisq(q, weights, df=np.ones(4))
            expected = (
                positive_weight
                / (positive_weight + negative_weight)
                * np.exp(-q / (2.0 * positive_weight))
            )

            assert ifault == 0, f"scale {scale:g} was flagged: {p_value}"
            np.testing.assert_allclose(
                p_value,
                expected,
                rtol=1e-10,
                atol=0.0,
                err_msg=f"small-q tail is wrong at scale {scale:g}",
            )

    @pytest.mark.parametrize("q", [-3.168e-4, -1e-4, 1e-4, 3.168e-4])
    def test_mixed_sign_small_q_matches_asymmetric_laplace_oracle(self, q):
        positive_weight = 2.0
        negative_weight = 0.7
        p_value, ifault = psum_chisq(
            q,
            np.array([positive_weight, -negative_weight]),
            df=np.array([2.0, 2.0]),
            acc=1e-12,
        )
        if q < 0.0:
            expected = 1.0 - negative_weight / (positive_weight + negative_weight) * np.exp(
                q / (2.0 * negative_weight)
            )
        else:
            expected = (
                positive_weight
                / (positive_weight + negative_weight)
                * np.exp(-q / (2.0 * positive_weight))
            )

        assert ifault == 0
        np.testing.assert_allclose(
            p_value,
            expected,
            rtol=100.0 * np.finfo(np.float64).eps,
            atol=0.0,
        )

    @pytest.mark.parametrize("q", [-1e308, 1e308])
    def test_asymmetric_laplace_exact_path_avoids_finite_scale_overflow(self, q):
        weight = 1e308
        p_value, ifault = psum_chisq(
            q,
            np.array([weight, -weight]),
            df=np.array([2.0, 2.0]),
        )
        if q < 0.0:
            expected = 1.0 - 0.5 * np.exp(0.5 * q / weight)
        else:
            expected = 0.5 * np.exp(-0.5 * q / weight)

        assert ifault == 0
        np.testing.assert_allclose(p_value, expected, rtol=1e-15, atol=0.0)

    def test_mixed_sign_zero_tail_resolves_widely_separated_component_scales(self):
        """Direct inversion must visit the reciprocal scale of every component."""
        positive_weight = 1.0
        negative_weight = 1e-5
        p_value, ifault = psum_chisq(
            0.0,
            np.array([positive_weight, -negative_weight]),
            df=np.array([2.0, 2.0]),
        )
        expected = positive_weight / (positive_weight + negative_weight)

        assert ifault == 0
        np.testing.assert_allclose(p_value, expected, rtol=2e-11, atol=2e-13)

    @pytest.mark.parametrize("negative_weight", [1e-12, 1e-6, 1.0, 1e6, 1e12])
    @pytest.mark.parametrize(("positive_df", "negative_df"), [(4.0, 4.0), (3.0, 90.0)])
    def test_zero_tail_two_component_mixture_matches_exact_f_ratio(
        self,
        negative_weight,
        positive_df,
        negative_df,
    ):
        """The exact q=0 F identity remains stable across component scales."""
        positive_weight = 1.0
        p_value, ifault = psum_chisq(
            0.0,
            np.array([positive_weight, -negative_weight]),
            df=np.array([positive_df, negative_df]),
            acc=1e-12,
        )
        threshold = negative_weight * negative_df / (positive_weight * positive_df)
        expected = f_dist.sf(threshold, positive_df, negative_df)

        assert ifault == 0
        np.testing.assert_allclose(
            p_value,
            expected,
            rtol=1e-12,
            atol=0.0,
        )

    @pytest.mark.parametrize(
        ("q", "weights"),
        [
            (5e-5, np.array([1.0, 0.9])),
            (-5e-5, np.array([-1.0, -0.9])),
        ],
    )
    def test_one_sided_near_support_tail_is_not_silently_certified(self, q, weights):
        """Direct inversion must flag a support-boundary tail it cannot resolve."""
        _, ifault = psum_chisq(
            q,
            weights,
            df=np.array([1.0, 1.0]),
            acc=1e-12,
        )

        assert ifault == 1

    @pytest.mark.parametrize("q", [-3.0, 0.0, 1.0, 3.0, 10.0])
    def test_normal_component_matches_exponentially_modified_normal(self, q):
        """chi-square(2) plus a Gaussian is scipy's exponnorm exactly."""
        weight = 1.3
        sigma = 0.8
        p_value, ifault = psum_chisq(
            q,
            np.array([weight]),
            df=np.array([2.0]),
            sigma=sigma,
            acc=1e-12,
        )
        expected = exponnorm.sf(q, 2.0 * weight / sigma, loc=0.0, scale=sigma)

        assert ifault == 0
        np.testing.assert_allclose(p_value, expected, rtol=2e-10, atol=2e-13)


# ── Satterthwaite fallback ───────────────────────────────────────


class TestSatterthwaite:
    def test_unit_weights_matches_chi2(self):
        """Unit weights: c*chi²(d) where c=1, d=k."""
        k = 5
        q = 11.07
        p, c, d = satterthwaite(q, np.ones(k))
        expected = 1.0 - chi2_dist.cdf(q, k)
        np.testing.assert_allclose(p, expected, atol=0.02)
        np.testing.assert_allclose(c, 1.0, rtol=0.01)
        np.testing.assert_allclose(d, float(k), rtol=0.01)

    def test_equal_weights(self):
        """Equal weights w: c=w, d=k."""
        w = 3.0
        k = 4
        _, c, d = satterthwaite(5.0, np.full(k, w))
        np.testing.assert_allclose(c, w, rtol=0.01)
        np.testing.assert_allclose(d, float(k), rtol=0.01)


# ── Wood (2013) testStat ─────────────────────────────────────────


class TestWoodTestSmooth:
    def test_distinct_eigenvalues_near_rank_cutoff_keep_their_p_value(self):
        """A declared basis can orient the distinct boundary axes only by sign."""
        t = np.finfo(float).eps ** 0.9
        eigenvalues = np.array([1.0, 2.0 * t, 1.1 * t])
        beta = np.sqrt(eigenvalues) * [1, 2, 2]
        args = (beta, np.eye(3), np.diag(eigenvalues), 2.5)
        _, reference, _ = wood_test_smooth(*args)
        c, s = np.cos(0.7), np.sin(0.7)
        basis = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        _, p, _ = wood_test_smooth(*args, term_basis=basis)
        assert p == pytest.approx(reference, rel=1e-12)

    def test_fractional_interaction_is_invariant_to_a_rotation_of_its_tied_eigenspace(
        self, monkeypatch
    ):
        """The same covariance may return any orthonormal pair for the grid's tied directions."""
        import superglm.stats.wood_pvalue as wood
        from superglm import Spline, SuperGLM

        x, z = (a.ravel() for a in np.meshgrid(np.linspace(-1, 1, 12), np.linspace(-1, 1, 12)))
        y = 2 + 0.4 * x * z + 1.2 * (1.8 * x * z**2 + 0.2 * z * x**2)
        y += np.random.default_rng(0).normal(size=x.size)

        def interaction_test():
            model = SuperGLM(
                family="gaussian",
                selection_penalty=0,
                spline_penalty=100,
                discrete=False,
                features={name: Spline(kind="cr", n_knots=2) for name in ("x", "z")},
                interactions=[("x", "z")],
            ).fit(pd.DataFrame({"x": x, "z": z}), y)
            row = next(r for r in model.summary()._coef_rows if r.name == "x:z")
            return row.wald_chi2, row.wald_p

        original = wood._ordered_eigensystem

        def rotate(matrix):
            values, vectors = original(matrix)
            if len(values) == 9:
                assert values[1] == pytest.approx(values[2], rel=1e-12)
                angle = 0.7
                c, s = np.cos(angle), np.sin(angle)
                vectors[:, 1:3] = vectors[:, 1:3] @ np.array([[c, -s], [s, c]])
            return values, vectors

        reference = interaction_test()
        monkeypatch.setattr(wood, "_ordered_eigensystem", rotate)
        np.testing.assert_allclose(interaction_test(), reference, rtol=1e-11)

    def test_rotation_when_one_boundary_axis_is_orthogonal_to_the_first_column(self):
        """mgcv's statistic on diag(4, 1) in the declared identity basis."""
        beta = np.array([2.0, 1.0])
        covariance = np.diag([4.0, 1.0])
        for angle in (0.0, 0.1, 0.7):
            c, s = np.cos(angle), np.sin(angle)
            basis = np.array([[c, s], [-s, c]])
            stat, _, _ = wood_test_smooth(
                basis.T @ beta,
                basis,
                basis.T @ covariance @ basis,
                1.5,
                term_basis=basis.T,
            )
            assert stat == pytest.approx(1.5 + np.sqrt(0.5))

    def test_full_rank_similar_to_naive_wald(self):
        """When edf1 = p_g, Wood test should approximately equal naive Wald."""
        rng = np.random.default_rng(42)
        p_g = 5
        n = 200

        # Generate a simple design
        X_j = rng.standard_normal((n, p_g))
        beta_j = rng.standard_normal(p_g) * 0.5

        # Build a plausible covariance
        XtX = X_j.T @ X_j
        V_b_j = np.linalg.inv(XtX + 0.01 * np.eye(p_g))

        # Full rank = p_g
        stat, p_val, ref_df = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=float(p_g))

        # Naive Wald
        wald = float(beta_j @ np.linalg.solve(V_b_j, beta_j))

        # They should be in the same order of magnitude
        assert stat > 0
        assert 0 <= p_val <= 1
        np.testing.assert_allclose(ref_df, float(p_g), atol=0.5)
        # Stat should be close to Wald when rank = full
        np.testing.assert_allclose(stat, wald, rtol=0.5)

    @pytest.mark.parametrize(
        ("p_g", "rank", "target_p"),
        [(5, 5, None), (10, 5, None), (8, 3, None), (10, 5, 0.04), (8, 3, 0.04)],
    )
    def test_integer_rank_statistic_is_the_rank_r_wald_statistic(self, p_g, rank, target_p):
        """At integer edf the statistic is Wood's rank-r Wald statistic f' (R V R')_r^- f with
        f = R beta, R from the QR of the term's design and (.)_r^- the pseudo-inverse of the
        r leading eigenpairs, and at full rank beta' V^-1 beta (Wood, Biometrika 100, 2013,
        section 3); the p-value is its chi-squared tail on r degrees of freedom. With
        ``target_p`` the coefficients are rescaled so that tail is moderate, where a tail
        taken on the wrong degrees of freedom is a different decision, not a rounding."""
        from scipy import stats

        rng = np.random.default_rng(42)
        X_j = rng.standard_normal((200, p_g))
        beta_j = rng.standard_normal(p_g) * 0.5
        # A penalty with spread eigenvalues separates the spectrum of R V R', so the
        # rank-r truncation is well determined.
        V_b_j = np.linalg.inv(X_j.T @ X_j + np.diag(np.geomspace(1e-2, 1e3, p_g)))

        R = np.linalg.qr(X_j, mode="r")
        V_f = R @ V_b_j @ R.T
        values, vectors = np.linalg.eigh(V_f)
        lead = np.argsort(values)[::-1][:rank]
        f = R @ beta_j
        projected = vectors[:, lead].T @ f
        expected = float(np.sum(projected**2 / values[lead]))
        if target_p is not None:
            # T is quadratic in beta, so this scale puts T at the target's quantile.
            beta_j = beta_j * np.sqrt(stats.chi2.isf(target_p, rank) / expected)
            f = R @ beta_j
            projected = vectors[:, lead].T @ f
            expected = float(np.sum(projected**2 / values[lead]))
            assert stats.chi2.sf(expected, rank) == pytest.approx(target_p, rel=1e-6)
        if rank == p_g:
            assert expected == pytest.approx(
                float(beta_j @ np.linalg.solve(V_b_j, beta_j)), rel=1e-10
            )
        # Eigenvalues of V_f err by u ||V_f||, and the retained eigenvectors by u ||V_f||
        # over their separation from the rest of the spectrum (Davis-Kahan), which moves
        # T by up to ||f||^2 / lambda_r times that; a few hundred roundings cover both.
        u = np.finfo(float).eps / 2
        ordered = values[np.argsort(values)[::-1]]
        separation = ordered[rank - 1] - (ordered[rank] if rank < p_g else 0.0)
        drift = np.linalg.norm(V_f, 2) * (1.0 / ordered[rank - 1] + 1.0 / separation)
        rtol = 256.0 * p_g * u * drift * (1.0 + float(f @ f) / ordered[rank - 1] / expected)

        stat, p_val, ref_df = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=float(rank))
        assert ref_df == rank
        assert stat == pytest.approx(expected, rel=rtol)
        # A statistic error of rtol moves the tail by pdf(T) T rtol.
        p_tol = stats.chi2.pdf(expected, rank) * expected * rtol + 64.0 * np.finfo(float).eps
        assert p_val == pytest.approx(stats.chi2.sf(expected, rank), rel=0, abs=p_tol)
        # Relative to the tail itself, that is pdf(T) T rtol / sf(T), beside the
        # incomplete gamma function's own error of a few tens of roundings.
        tail = stats.chi2.sf(expected, rank)
        p_rel = stats.chi2.pdf(expected, rank) * expected * rtol / tail + 64.0 * u
        assert p_val == pytest.approx(tail, rel=p_rel, abs=0)

    def test_reduced_edf_smaller_stat(self):
        """With edf1 < p_g, the test stat should generally be smaller."""
        rng = np.random.default_rng(42)
        p_g = 10
        n = 500

        X_j = rng.standard_normal((n, p_g))
        beta_j = rng.standard_normal(p_g) * 0.3

        XtX = X_j.T @ X_j
        V_b_j = np.linalg.inv(XtX + 0.1 * np.eye(p_g))

        # Full rank
        stat_full, _, _ = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=float(p_g))
        # Reduced rank
        stat_reduced, _, ref_df = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=5.0)

        assert ref_df == 5.0
        # reduced stat may differ from full, but p-value should be valid
        assert stat_reduced > 0

    def test_fractional_edf(self):
        """Fractional edf1 should produce valid results."""
        rng = np.random.default_rng(123)
        p_g = 8
        n = 300

        X_j = rng.standard_normal((n, p_g))
        beta_j = rng.standard_normal(p_g) * 0.4

        XtX = X_j.T @ X_j
        V_b_j = np.linalg.inv(XtX + 0.05 * np.eye(p_g))

        stat, p_val, ref_df = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=5.7)

        assert stat > 0
        assert 0 <= p_val <= 1
        np.testing.assert_allclose(ref_df, 5.7, atol=0.01)

    def test_edf_zero_returns_no_effect(self):
        """edf1=0 should return stat=0, p=1."""
        beta_j = np.array([0.1, 0.2])
        X_j = np.eye(2)
        V_b_j = np.eye(2)

        stat, p_val, ref_df = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=0.0)
        assert stat == 0.0
        assert p_val == 1.0
        assert ref_df == 0.0

    def test_f_test_with_res_df(self):
        """Positive res_df should use F-test (estimated scale)."""
        rng = np.random.default_rng(42)
        p_g = 5
        n = 200

        X_j = rng.standard_normal((n, p_g))
        beta_j = rng.standard_normal(p_g) * 0.5
        XtX = X_j.T @ X_j
        V_b_j = np.linalg.inv(XtX + 0.01 * np.eye(p_g))

        stat, p_val, ref_df = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=float(p_g), res_df=190.0)

        assert stat > 0
        assert 0 <= p_val <= 1

    def test_single_eigenvalue(self):
        """Single parameter (p_g=1) should still work."""
        rng = np.random.default_rng(42)
        n = 100

        X_j = rng.standard_normal((n, 1))
        beta_j = np.array([0.5])
        XtX = X_j.T @ X_j
        V_b_j = np.linalg.inv(XtX + 0.01 * np.eye(1))

        stat, p_val, ref_df = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=1.0)

        assert stat > 0
        assert 0 <= p_val <= 1

    def test_all_results_finite(self):
        """All outputs should be finite for typical inputs."""
        rng = np.random.default_rng(99)
        for p_g in [3, 7, 15]:
            n = 500
            X_j = rng.standard_normal((n, p_g))
            beta_j = rng.standard_normal(p_g) * 0.2
            XtX = X_j.T @ X_j
            V_b_j = np.linalg.inv(XtX + 0.1 * np.eye(p_g))
            edf1 = float(p_g) * 0.6

            stat, p_val, ref_df = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=edf1)

            assert np.isfinite(stat), f"Non-finite stat for p_g={p_g}"
            assert np.isfinite(p_val), f"Non-finite p_val for p_g={p_g}"
            assert np.isfinite(ref_df), f"Non-finite ref_df for p_g={p_g}"


# ── Mixture failure handling ─────────────────────────────────────


class TestMixtureFailureHandling:
    def test_quad_failure_status_preserves_wood_fallback_and_warnings(self, monkeypatch):
        def failed_quad(*args, full_output, **kwargs):
            assert full_output == 1
            warnings.warn("independent of QUADPACK status", RuntimeWarning)
            # With no failure message this would give a certified probability.
            return 0.0, 0.0, {}, "forced QUADPACK convergence failure"

        monkeypatch.setattr("scipy.integrate.quad", failed_quad)
        stat, stat_alt = 2.5, 3.0
        weights = np.array([1.0, 0.65, 0.2])
        with pytest.warns(RuntimeWarning, match="independent of QUADPACK status"):
            actual = _fractional_tail(stat, stat_alt, weights, res_df=-1.0)
        primary, _, _ = satterthwaite(stat, weights)
        alternate, _, _ = satterthwaite(stat_alt, weights)
        assert actual == pytest.approx(0.5 * (primary + alternate))

    def test_known_scale_fractional_tail_uses_satterthwaite_on_each_fault(
        self,
        monkeypatch,
    ):
        calls = []

        def failed_tail(q, weights, df=None, **kwargs):
            calls.append((q, np.asarray(weights), df))
            return np.nan, 1

        monkeypatch.setattr(wood_pvalue_module, "psum_chisq", failed_tail)
        stat = 9.0
        stat_alt = 7.0
        weights = np.array([1.0, 0.65, 0.2])
        actual = _fractional_tail(stat, stat_alt, weights, res_df=-1.0)
        primary, _, _ = satterthwaite(stat, weights)
        alternate, _, _ = satterthwaite(stat_alt, weights)

        assert len(calls) == 2
        assert actual == pytest.approx(0.5 * (primary + alternate))

    def test_estimated_scale_fractional_tail_falls_back_if_either_call_faults(
        self,
        monkeypatch,
    ):
        calls = []

        def failed_tail(q, weights, df=None, **kwargs):
            calls.append((q, np.asarray(weights), df))
            return np.nan, 1 if len(calls) == 1 else 0

        monkeypatch.setattr(wood_pvalue_module, "psum_chisq", failed_tail)
        stat = 8.0
        stat_alt = 6.5
        weights = np.array([1.0, 0.55])
        res_df = 90.0
        actual = _fractional_tail(stat, stat_alt, weights, res_df)
        expected = _fallback_tail(
            stat,
            stat_alt,
            float(np.sum(weights)),
            res_df,
        )

        assert len(calls) == 2
        assert all(call[2] is not None for call in calls)
        assert actual == pytest.approx(expected)

    def test_estimated_scale_extreme_component_ratio_triggers_live_fallback(self):
        residual_df = 90.0
        stat = residual_df * 1e-12
        weights = np.array([1.0, 1.0, 1.20707142, 0.49292858])

        actual = _fractional_tail(stat, stat, weights, residual_df)
        expected = _fallback_tail(
            stat,
            stat,
            float(np.sum(weights)),
            residual_df,
        )

        assert actual == pytest.approx(expected)


# ── F-correction for estimated scale ─────────────────────────────


class TestFCorrection:
    """Verify Wood's live estimated-scale paths use an F reference."""

    def test_fractional_residual_df_is_not_rounded(self):
        """The denominator chi-square must retain its fractional fitted df."""
        from scipy.stats import f as f_dist

        numerator_df = 3.0
        residual_df = 2.5
        stat = 12.0
        actual = _fractional_tail(
            stat,
            stat,
            np.ones(int(numerator_df)),
            residual_df,
        )
        expected = f_dist.sf(stat / numerator_df, numerator_df, residual_df)
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-13)

    def test_subunit_rank_fault_falls_back_to_the_live_one_df_mixture(
        self,
        monkeypatch,
    ):
        """A displayed fractional rank must not replace the mixture's test df."""
        from scipy.stats import f as f_dist

        monkeypatch.setattr(
            wood_pvalue_module,
            "psum_chisq",
            lambda *args, **kwargs: (np.nan, 1),
        )
        stat = 8.0
        residual_df = 90.0
        beta = np.array([np.sqrt(stat)])
        X = np.ones((12, 1))
        covariance = np.ones((1, 1))

        actual_stat, actual_p, displayed_ref_df = wood_test_smooth(
            beta,
            X,
            covariance,
            edf1_j=0.5,
            res_df=residual_df,
        )

        assert actual_stat == pytest.approx(stat)
        assert displayed_ref_df == pytest.approx(0.5)
        assert actual_p == pytest.approx(f_dist.sf(stat, 1.0, residual_df))

    def test_wood_test_integer_rank_f_matches_scipy(self):
        """Integer rank path: F(k, res_df) should match scipy directly."""
        from scipy.stats import f as f_dist

        rng = np.random.default_rng(42)
        p_g = 5
        n = 200

        X_j = rng.standard_normal((n, p_g))
        beta_j = rng.standard_normal(p_g) * 0.5
        XtX = X_j.T @ X_j
        V_b_j = np.linalg.inv(XtX + 0.01 * np.eye(p_g))

        # Known scale
        stat_chi, p_chi, _ = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=float(p_g), res_df=-1.0)
        # Estimated scale
        stat_f, p_f, _ = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=float(p_g), res_df=190.0)

        # Same test statistic (doesn't depend on scale)
        np.testing.assert_allclose(stat_f, stat_chi, rtol=1e-10)
        # F p-value should be more conservative
        assert p_f >= p_chi - 1e-6

        # Verify F p-value directly: stat/k ~ F(k, res_df)
        expected_f = 1.0 - f_dist.cdf(stat_f / p_g, p_g, 190.0)
        np.testing.assert_allclose(p_f, expected_f, rtol=1e-6)

    def test_wood_test_fractional_rank_f_more_conservative(self):
        """Fractional rank path: F p-value should be >= chi² p-value."""
        rng = np.random.default_rng(123)
        p_g = 8
        n = 300

        X_j = rng.standard_normal((n, p_g))
        beta_j = rng.standard_normal(p_g) * 0.4
        XtX = X_j.T @ X_j
        V_b_j = np.linalg.inv(XtX + 0.05 * np.eye(p_g))

        _, p_chi, _ = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=5.7, res_df=-1.0)
        _, p_f, _ = wood_test_smooth(beta_j, X_j, V_b_j, edf1_j=5.7, res_df=290.0)

        assert p_f >= p_chi - 1e-6, (
            f"F p={p_f:.6f} should be >= chi² p={p_chi:.6f} for fractional rank"
        )


# ── Integration: summary shows fractional ref_df ─────────────────


class TestWoodIntegration:
    def test_statistic_uses_the_constrained_term_basis_in_every_solver_basis(self, monkeypatch):
        """Match mgcv 1.9-5's ``summary.gam()`` statistic across solver bases and whitenings.

        The reference value is printed by ``tests/oracles/wood_pvalue_mgcv_reference.R`` on the
        same cubic P-spline with its columns centred by the IRLS working weights, with both
        engines converged to ``tol=1e-12``. At fractional reference rank the reported statistic
        uses one sign of the trailing eigenvectors while the p-value averages both.
        """
        from superglm import SuperGLM, dm_builder
        from superglm.features.spline import PSpline

        class MixedBasis(PSpline):
            """Keep the declared coordinates instead of exposing the penalty null space."""

        rng = np.random.default_rng(42)
        x = rng.uniform(0, 1, 160)
        frame = pd.DataFrame({"x": x})
        y = rng.poisson(np.exp(0.2 * np.sin(7 * x)))
        whiten = dm_builder.compute_projected_R_inv

        def rotated_whitening(*args, **kwargs):
            transform = whiten(*args, **kwargs)
            rotation, _ = np.linalg.qr(np.random.default_rng(17).normal(size=transform.shape))
            return transform @ rotation

        def rescaled_whitening(*args, **kwargs):
            transform = whiten(*args, **kwargs)
            return transform * np.linspace(0.5, 2.0, transform.shape[1])

        p_values = []
        for spline, whitening, retain in (
            (MixedBasis, whiten, True),
            (PSpline, whiten, True),
            (MixedBasis, rotated_whitening, True),
            (PSpline, rescaled_whitening, False),
        ):
            monkeypatch.setattr(dm_builder, "compute_projected_R_inv", whitening)
            model = SuperGLM(
                family="poisson",
                selection_penalty=0.0,
                features={"x": spline(n_knots=5)},
                retain_fit_state=retain,
            ).fit(frame, y, tol=1e-12)
            row = next(row for row in model.summary()._coef_rows if row.is_spline)
            assert row.wald_chi2 == pytest.approx(9.557803890708374)
            p_values.append(row.wald_p)
        np.testing.assert_allclose(p_values, p_values[0])

    @pytest.fixture
    def spline_model(self):
        """Fit a spline model for integration testing."""
        from superglm import SuperGLM
        from superglm.features.spline import Spline

        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(0, 10, n)
        y = rng.poisson(np.exp(0.1 * x)).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x": Spline(n_knots=8, penalty="ssp")},
        )
        model.fit(X, y)
        return model, X, y

    def test_summary_shows_fractional_ref_df(self, spline_model):
        """Summary should show fractional ref_df like chi2(5.3)=..."""
        model, X, y = spline_model
        m = model.metrics(X, y)
        text = str(m.summary())

        # Should contain chi2( with a decimal ref_df
        assert "chi2(" in text
        # Should NOT contain "Wald chi2" anymore
        assert "Wald chi2" not in text

    def test_summary_html_shows_chi2(self, spline_model):
        """HTML should show chi² with fractional ref_df."""
        model, X, y = spline_model
        html = model.metrics(X, y).summary()._repr_html_()
        assert "chi2" in html or "χ²" in html or "&chi;" in html

    def test_poisson_uses_chi2_reference(self, spline_model):
        """Poisson (known scale) should use chi² reference dist."""
        model, X, y = spline_model
        m = model.metrics(X, y)
        # Known scale check
        assert m._known_scale is True

    def test_p_values_finite_and_valid(self, spline_model):
        """All p-values in summary should be finite and in [0,1]."""
        model, X, y = spline_model
        m = model.metrics(X, y)
        summary = m.summary()
        for row in summary._coef_rows:
            if row.is_spline and row.active:
                assert np.isfinite(row.wald_chi2), f"Non-finite stat for {row.name}"
                assert np.isfinite(row.wald_p), f"Non-finite p for {row.name}"
                assert 0 <= row.wald_p <= 1, f"Invalid p for {row.name}"
                assert row.ref_df is not None
                assert row.ref_df > 0

    def test_ref_df_less_than_n_params(self, spline_model):
        """ref_df (edf1) should be <= n_params for penalised splines."""
        model, X, y = spline_model
        m = model.metrics(X, y)
        summary = m.summary()
        for row in summary._coef_rows:
            if row.is_spline and row.active:
                assert row.ref_df <= row.n_params + 0.1

    def test_edf_properties_available(self, spline_model):
        """_influence_edf should return valid edf and edf1 vectors."""
        model, X, y = spline_model
        m = model.metrics(X, y)
        edf, edf1 = m._influence_edf
        assert len(edf) > 0
        assert len(edf1) > 0
        assert np.all(np.isfinite(edf))
        assert np.all(np.isfinite(edf1))
        # EDF should be between 0 and 1 per coefficient
        assert np.all(edf >= -0.01)
        assert np.all(edf <= 1.01)

    def test_gamma_uses_f_reference(self):
        """Gamma (estimated scale) should use F reference dist."""
        from superglm import SuperGLM
        from superglm.features.spline import Spline

        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(1, 5, n)
        mu = np.exp(0.3 * x)
        y = rng.gamma(shape=2.0, scale=mu / 2.0)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="gamma",
            selection_penalty=0.01,
            features={"x": Spline(n_knots=6, penalty="ssp")},
        )
        model.fit(X, y)
        m = model.metrics(X, y)
        assert m._known_scale is False

        summary = m.summary()
        for row in summary._coef_rows:
            if row.is_spline and row.active:
                assert np.isfinite(row.wald_p)

    def test_wood_note_in_footer(self, spline_model):
        """Footer should reference Wood (2013)."""
        model, X, y = spline_model
        text = str(model.metrics(X, y).summary())
        assert "Wood (2013)" in text

    def test_multi_spline_model(self):
        """Multiple splines should each get their own Wood test."""
        from superglm import SuperGLM
        from superglm.features.spline import Spline

        rng = np.random.default_rng(42)
        n = 500
        x1 = rng.uniform(0, 10, n)
        x2 = rng.uniform(0, 5, n)
        mu = np.exp(0.1 * x1 - 0.2 * x2)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={
                "x1": Spline(n_knots=8, penalty="ssp"),
                "x2": Spline(n_knots=6, penalty="ssp"),
            },
        )
        model.fit(X, y)
        m = model.metrics(X, y)
        summary = m.summary()

        spline_rows = [r for r in summary._coef_rows if r.is_spline and r.active]
        assert len(spline_rows) == 2
        for row in spline_rows:
            assert np.isfinite(row.wald_chi2)
            assert np.isfinite(row.wald_p)
            assert row.ref_df is not None
            assert row.ref_df > 0


def test_davies_fourier_passes_share_their_abscissae(monkeypatch):
    """Each abscissa of one p-value is evaluated once, not once per Fourier pass.

    Counted on every ``atan`` call (one per term per evaluation, at distinct
    weights so a repeated argument is a repeated evaluation): master's sine
    pass repeated every abscissa the cosine pass had visited.
    """
    arguments = []
    atan = math.atan

    def recorded(x):
        arguments.append(x)
        return atan(x)

    monkeypatch.setattr(davies_module.math, "atan", recorded)
    weights = np.array([3.1, 1.7, 0.9, 0.35, 0.12])
    p, ifault = psum_chisq(4.0, weights)
    assert ifault == 0
    assert 0.0 < p < 1.0
    # distinct weights: a repeated argument is a repeated evaluation
    assert len(arguments) == len(set(arguments))


@pytest.mark.parametrize("rank", [12.5, 11.0], ids=["fractional", "a whole rank inside a tie"])
def test_a_tied_eigenspace_gives_one_statistic_whatever_the_last_digits(rank, monkeypatch):
    """Four levels on one grid repeat eigenvalues; 16 u of covariance rounding must leave the
    statistic and p-value unchanged rather than shifting them by up to a third."""
    x = np.linspace(0.0, 1.0, 40)
    curve = np.exp(-0.5 * ((x[:, None] - np.linspace(0, 1, 6)) / 0.2) ** 2)
    rows, bend = np.kron(np.eye(4), curve), np.diff(np.eye(6), 2, axis=0)
    whole = np.column_stack([np.ones(160), rows])
    penalty = np.kron(np.eye(4), 3.0 * bend.T @ bend + 0.3 * np.eye(6))
    inverse = np.linalg.inv(whole.T @ whole + np.pad(penalty, ((1, 0), (1, 0))))
    rng = np.random.default_rng(0)
    beta = rng.normal(0, 0.3, 24)
    eigensystem, printed = wood_pvalue_module._ordered_eigensystem, []

    def rounded(covariance):
        noise = rng.normal(size=covariance.shape)
        noise *= 16 * 2.0**-53 * np.linalg.norm(covariance, 2) / np.linalg.norm(noise, 2)
        return eigensystem(covariance + noise)

    monkeypatch.setattr(wood_pvalue_module, "_ordered_eigensystem", rounded)
    for _ in range(8):
        printed.append(wood_test_smooth(beta, rows, inverse[1:, 1:], rank)[:2])
    np.testing.assert_allclose(printed, np.tile(printed[0], (8, 1)), rtol=1e-9)


@pytest.mark.parametrize(
    "rank", [0.6, 1.6, 2.0, 2.4], ids=["below one", "above", "whole", "across"]
)
def test_a_repeated_eigenvalue_at_the_cut_gives_the_average_of_woods_statistic(rank):
    """A double eigenvalue at the rank cut (the largest below rank 1, else the middle pair)
    matches the mean of Wood (2013) section 2.3's statistic over pair rotations, and its p-value
    matches ``chi2_1 + b chi2_2`` (``b chi2_2`` below rank 1) by numerical integration."""
    evals = np.array([0.5, 0.5, 0.2] if rank < 1 else [1.0, 0.5, 0.5, 0.2])
    scores = np.array([1.1, 0.4, 1.9, 0.7])[-evals.size :]
    stat, p_value, _ = wood_test_smooth(
        np.sqrt(evals) * scores, np.eye(evals.size), np.diag(evals), rank
    )

    whole, part = int(max(rank, 1)), max(rank, 1) % 1
    pair, read = slice(int(rank > 1), int(rank > 1) + 2), []
    for angle in np.arange(8) * np.pi / 4:
        z, (c, d) = scores.copy(), (np.cos(angle), np.sin(angle))
        z[pair] = np.array([[c, -d], [d, c]]) @ scores[pair]
        cross = np.sqrt(2 * part * (1 - part)) * z[whole - 1] * z[whole]
        read.append(z[:whole] @ z[:whole] + part * z[whole] ** 2 + cross)
    assert stat == pytest.approx(np.mean(read), rel=1e-12)

    b = (max(rank, 1) - float(rank > 1)) / 2
    tail = np.exp(-stat / (2 * b))
    if rank > 1:
        tail = (
            chi2_dist.sf(stat, 1)
            + quad(lambda z: 2 * norm.pdf(z) * np.exp((z * z - stat) / (2 * b)), 0, np.sqrt(stat))[
                0
            ]
        )
    assert p_value == pytest.approx(tail, rel=1e-8)


@pytest.mark.parametrize("linked", [False, True], ids=["levels apart", "an intercept beside them"])
@pytest.mark.parametrize("alike", [False, True], ids=["weights of their own", "all weights one"])
@pytest.mark.parametrize("seed", range(6))
def test_columns_of_one_length_give_one_statistic(seed, alike, linked):
    """Equal-norm columns break orientation ties by declared order rather than rounding noise.

    If this fails, reordering rows of a full factor-smooth table can change the printed
    test statistic when rounding flips which column has the largest norm.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, 40)
    curve = np.exp(-0.5 * ((x[:, None] - np.linspace(0, 1, 6)) / 0.2) ** 2)
    rows, bend = np.kron(np.eye(4), curve), np.diff(np.eye(6), 2, axis=0)
    own = np.repeat([1.0, 1.6, 0.6, 2.3], 40) * np.tile(np.exp(-x), 4)
    weight = np.ones(160) if alike else own
    penalty = np.kron(np.eye(4), 3.0 * bend.T @ bend + 0.3 * np.eye(6))
    whole = np.column_stack([np.full(160, float(linked)), rows])
    gram = whole.T @ (weight[:, None] * whole)
    gram[0, 0] += float(not linked)
    inverse = np.linalg.inv(gram + np.pad(penalty, ((1, 0), (1, 0))))
    influence = inverse @ gram
    edf1 = 2 * np.trace(influence[1:, 1:]) - np.trace(influence[1:, :] @ influence[:, 1:])
    beta = rng.normal(0, 0.3, 24)
    longest = int(np.argmax(np.linalg.norm(curve, axis=0)))
    printed = []
    for level in range(4):
        nudge = np.ones(24)
        nudge[6 * level + longest] += 2.0**-50
        printed.append(wood_test_smooth(beta, rows * nudge, inverse[1:, 1:], edf1)[0])
    np.testing.assert_allclose(printed, printed[0], rtol=1e-9)


def test_a_curve_beside_a_near_copy_of_its_column_is_tested_on_all_its_columns():
    """Unpenalised curve p-value beside a 1.5e-8 near-copy matches the partial F test.

    Along the linear direction shared with the copy, fitted variance is about 1e15 times the
    other five directions'. Reference: partial F test from orthonormal QR residual sums of
    squares, replacing ``near`` with its difference from ``x`` in the full model.
    """
    from superglm import Numeric, Spline, SuperGLM

    rng = np.random.default_rng(1)
    x, apart = rng.uniform(size=400), rng.normal(size=400)
    X = pd.DataFrame({"x": x, "near": x + 1.5e-8 * apart})
    y = 0.35 * np.sin(6.0 * x) + rng.normal(size=400)
    terms = {"x": Spline(n_knots=5), "near": Numeric()}
    model = SuperGLM(family="gaussian", features=terms, spline_penalty=0.0).fit(X, y)
    row = next(row for row in model.metrics(X, y)._build_coef_rows() if row.is_spline)

    def left(*columns):
        basis = np.linalg.qr(np.column_stack([np.ones(400), *columns]))[0]
        return np.sum((y - basis @ (basis.T @ y)) ** 2)

    curve = model._dm.group_matrices[0].toarray()
    size, spare = curve.shape[1], 400 - curve.shape[1] - 2
    full = left(curve, apart)
    ratio = (left(X["near"] - x.mean()) - full) / size / (full / spare)
    assert row.ref_df == pytest.approx(size)
    assert row.wald_p == pytest.approx(f_dist.sf(ratio, size, spare), rel=1e-3)
