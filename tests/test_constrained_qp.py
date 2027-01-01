"""Tests for the active-set constrained penalized least-squares solver."""

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import scipy.optimize

from superglm._fit_trace import MemoryTraceSink, NullTraceSink, TraceRun
from superglm.solvers.constrained_qp import (
    BLOCKING_TRACE_CHANNEL,
    _certifies_kkt_point,
    _consistency_floor,
    _constraint_blocks,
    _constraint_structure,
    _feasibility_scale,
    _feasibility_slack,
    _full_column_rank,
    _homogeneous_feasible_start,
    _is_feasible,
    _null_space_mass,
    _project_feasible,
    _solve_saddle_least_squares,
    _stationarity_certificate,
    _WorkingBasis,
    _zero_block_faces,
    solve_constrained_qp,
)
from superglm.solvers.rank import decompose_gram, needs_factor_certification


class TestUnconstrainedFallback:
    """When no constraints are active, QP reduces to unconstrained solve."""

    def test_unconstrained_matches_direct_solve(self):
        """With no binding constraints, QP = Cholesky solve."""
        rng = np.random.default_rng(42)
        p = 5
        H = rng.standard_normal((p, p))
        H = H.T @ H + np.eye(p)  # PD
        g = rng.standard_normal(p)

        # No constraints
        A = np.zeros((0, p))
        b = np.zeros(0)

        result = solve_constrained_qp(H, g, A, b)
        expected = np.linalg.solve(H, g)
        np.testing.assert_allclose(result.beta, expected, atol=1e-10)

    def test_interior_solution_ignores_constraints(self):
        """If unconstrained solution is feasible, return it."""
        H = np.eye(3)
        g = np.array([2.0, 3.0, 1.0])
        # Constraint: beta >= 0 (all nonneg)
        A = np.eye(3)
        b = np.zeros(3)

        result = solve_constrained_qp(H, g, A, b)
        # Unconstrained solution is [2, 3, 1] which satisfies beta >= 0
        np.testing.assert_allclose(result.beta, g, atol=1e-10)
        assert len(result.active_set) == 0


class TestSimpleConstraints:
    """Known-answer constrained QP problems."""

    def test_single_binding_constraint(self):
        """min 0.5 * (x1^2 + x2^2) - [-1, 2]^T x  s.t. x1 >= 0.

        Unconstrained: x* = [-1, 2]. But x1 >= 0, so x* = [0, 2].
        """
        H = np.eye(2)
        g = np.array([-1.0, 2.0])
        A = np.array([[1.0, 0.0]])  # x1 >= 0
        b = np.array([0.0])

        result = solve_constrained_qp(H, g, A, b)
        np.testing.assert_allclose(result.beta, [0.0, 2.0], atol=1e-10)
        assert 0 in result.active_set

    def test_monotone_constraint(self):
        """min 0.5 * ||beta - target||^2  s.t. beta monotone increasing.

        target = [3, 1, 2, 4] -> constrained solution is isotonic regression.
        """
        target = np.array([3.0, 1.0, 2.0, 4.0])
        H = np.eye(4)
        g = target
        # Adjacent differences: beta_{i+1} - beta_i >= 0
        A = np.diff(np.eye(4), axis=0)  # (3, 4)
        b = np.zeros(3)

        result = solve_constrained_qp(H, g, A, b)
        beta = result.beta
        # Must be monotone increasing
        assert np.all(np.diff(beta) >= -1e-10)
        # Known isotonic regression: [2, 2, 2, 4]
        np.testing.assert_allclose(beta, [2.0, 2.0, 2.0, 4.0], atol=1e-8)

    def test_penalized_monotone(self):
        """Penalized monotone: min 0.5 * beta^T (I + lambda*D'D) beta - g^T beta
        s.t. D @ beta >= 0.
        """
        p = 5
        lam = 0.1
        D = np.diff(np.eye(p), n=2, axis=0)
        H = np.eye(p) + lam * D.T @ D
        g = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
        A = np.diff(np.eye(p), axis=0)  # monotone increasing
        b = np.zeros(p - 1)

        result = solve_constrained_qp(H, g, A, b)
        # Must be feasible
        assert np.all(np.diff(result.beta) >= -1e-10)


class TestWarmStart:
    """Warm-starting from a previous active set."""

    def test_warm_start_speeds_convergence(self):
        """With correct warm start, solver should converge immediately or nearly."""
        H = np.eye(3)
        g = np.array([-1.0, 2.0, 5.0])
        A = np.array([[1.0, 0.0, 0.0]])  # x1 >= 0
        b = np.array([0.0])

        # Cold start
        result_cold = solve_constrained_qp(H, g, A, b)
        # Warm start with known active set
        result_warm = solve_constrained_qp(H, g, A, b, active_set_init=result_cold.active_set)
        np.testing.assert_allclose(result_cold.beta, result_warm.beta, atol=1e-12)
        assert result_warm.n_iter <= result_cold.n_iter


class TestFeasibleStart:
    """A start the caller knows meets the rows (Nocedal and Wright 2006, Algorithm 16.3)."""

    def _isotonic(self):
        target = np.array([3.0, 1.0, 2.0, 4.0])
        return np.eye(4), target, np.diff(np.eye(4), axis=0), np.zeros(3)

    def test_a_feasible_start_replaces_the_repair_of_the_unconstrained_optimum(self, monkeypatch):
        import superglm.solvers.constrained_qp as qp

        H, g, A, b = self._isotonic()
        monkeypatch.setattr(
            qp, "_project_feasible", lambda *a, **k: pytest.fail("repaired a feasible start")
        )

        result = qp.solve_constrained_qp(H, g, A, b, beta_start=np.array([0.0, 1.0, 1.0, 5.0]))

        assert result.converged
        np.testing.assert_allclose(result.beta, [2.0, 2.0, 2.0, 4.0], atol=1e-12)

    def test_a_start_that_breaks_a_row_is_ignored(self):
        H, g, A, b = self._isotonic()

        cold = solve_constrained_qp(H, g, A, b)
        started = solve_constrained_qp(H, g, A, b, beta_start=np.array([3.0, 1.0, 2.0, 4.0]))

        assert started.converged
        np.testing.assert_allclose(started.beta, cold.beta, rtol=0.0, atol=1e-12)


class TestFeasibilityRestoration:
    """Solver handles infeasible starting points."""

    def test_infeasible_start_finds_feasible(self):
        """Even with infeasible initial beta, solver finds feasible solution."""
        H = np.eye(3)
        g = np.array([3.0, 2.0, 1.0])
        A = np.diff(np.eye(3), axis=0)  # monotone increasing
        b = np.zeros(2)

        # g = [3, 2, 1] is the unconstrained solution, which is decreasing
        result = solve_constrained_qp(H, g, A, b)
        assert np.all(np.diff(result.beta) >= -1e-10)

    def test_feasibility_with_rhs(self):
        """Constraints with nonzero b: A @ beta >= b."""
        H = np.eye(2)
        g = np.array([0.5, 0.5])
        A = np.eye(2)
        b = np.array([1.0, 1.0])  # beta >= 1

        result = solve_constrained_qp(H, g, A, b)
        np.testing.assert_allclose(result.beta, [1.0, 1.0], atol=1e-10)


class TestEdgeCases:
    """Edge cases and numerical stability."""

    def test_all_constraints_active(self):
        """All constraints binding at solution."""
        H = np.eye(3)
        g = np.array([0.0, 0.0, 0.0])
        A = np.eye(3)
        b = np.array([1.0, 2.0, 3.0])

        result = solve_constrained_qp(H, g, A, b)
        np.testing.assert_allclose(result.beta, [1.0, 2.0, 3.0], atol=1e-10)

    def test_singular_penalty(self):
        """H is positive semidefinite (not definite) -- regularization needed."""
        p = 4
        D = np.diff(np.eye(p), n=2, axis=0)
        H = D.T @ D  # rank-deficient
        H += 1e-8 * np.eye(p)  # small regularization
        g = np.array([1.0, 2.0, 3.0, 4.0])
        A = np.diff(np.eye(p), axis=0)
        b = np.zeros(p - 1)

        result = solve_constrained_qp(H, g, A, b)
        assert np.all(np.diff(result.beta) >= -1e-10)

    def test_returns_active_set(self):
        """Result includes the active constraint indices."""
        H = np.eye(2)
        g = np.array([-1.0, -2.0])
        A = np.eye(2)
        b = np.zeros(2)

        result = solve_constrained_qp(H, g, A, b)
        np.testing.assert_allclose(result.beta, [0.0, 0.0], atol=1e-10)
        assert set(result.active_set) == {0, 1}


class TestRankDeficientHessian:
    """Singular H is rank-truncated by the shared policy, not raised on."""

    def test_unconstrained_singular_h_solves_the_normal_equations(self):
        """m == 0 with rank-deficient H must not raise."""
        H = np.array([[1.0, 1.0], [1.0, 1.0]])  # rank 1
        g = np.array([1.0, 1.0])  # in range(H), so a solution exists

        result = solve_constrained_qp(H, g, np.zeros((0, 2)), np.zeros(0))

        assert np.all(np.isfinite(result.beta))
        # A rank-truncated solve of a consistent singular system is still an
        # exact solution of the normal equations, just not the minimum-norm one.
        np.testing.assert_allclose(H @ result.beta, g, atol=1e-12)
        assert result.converged

    def test_singular_h_returns_finite_solution_instead_of_raising(self):
        """Rank-deficient H must go through the rank policy, not raise LinAlgError."""
        H = np.array([[1.0, 1.0], [1.0, 1.0]])  # rank 1
        g = np.array([1.0, 1.0])
        A = np.array([[1.0, 0.0]])
        b = np.array([-10.0])  # inactive at the unconstrained solution

        result = solve_constrained_qp(H, g, A, b)

        assert np.all(np.isfinite(result.beta))
        np.testing.assert_allclose(H @ result.beta, g, atol=1e-12)
        assert np.all(A @ result.beta - b >= -1e-10)
        assert result.converged

    def test_singular_h_with_a_binding_constraint_reaches_the_optimum(self):
        """The active-set loop must also survive a rank-deficient H.

        Objective 0.5*(x1 + x2)^2 - (x1 + x2) subject to x1 >= 5 is minimized
        by any point with x1 == 5 and x1 + x2 == 1.
        """
        H = np.array([[1.0, 1.0], [1.0, 1.0]])  # rank 1
        g = np.array([1.0, 1.0])
        A = np.array([[1.0, 0.0]])
        b = np.array([5.0])  # binding

        result = solve_constrained_qp(H, g, A, b)

        assert np.all(np.isfinite(result.beta))
        assert result.beta[0] >= 5.0 - 1e-10
        np.testing.assert_allclose(float(np.sum(result.beta)), 1.0, atol=1e-10)
        assert result.converged

    def test_singular_h_checks_the_step_again_after_a_full_face_step(self, monkeypatch):
        """A flat face still takes the small-step saddle check after its full step."""
        import superglm.solvers.constrained_qp as qp

        solve = qp._solve_saddle_least_squares
        rhs_rows = []

        def record(KKT, rhs):
            rhs_rows.append(rhs.copy())
            return solve(KKT, rhs)

        monkeypatch.setattr(qp, "_solve_saddle_least_squares", record)
        # x = 0 already binds, y moves from 0 to 2 in one feasible step, z is flat.
        H = np.diag([1.0, 1.0, 0.0])
        A = np.array([[1.0, 0.0, 0.0]])
        result = solve_constrained_qp(
            H,
            np.array([-1.0, 2.0, 0.0]),
            A,
            np.zeros(1),
            beta_start=np.zeros(3),
            active_set_init=[0],
            _dual_method=False,
        )
        assert result.converged and list(result.active_set) == [0]
        tolerance = 32 * 2.0**-53 * 2.0
        np.testing.assert_allclose(result.beta[:2], [0.0, 2.0], rtol=0, atol=tolerance)
        assert len(rhs_rows) == 2
        first, second = rhs_rows
        assert first[1] == 2.0
        assert abs(second[1]) <= tolerance

    def test_indefinite_h_error_names_this_function(self):
        """The rank policy's ValueError must be re-labelled for the caller."""
        H = np.array([[1.0, 0.0], [0.0, -1.0]])  # materially indefinite
        g = np.array([1.0, 1.0])

        with pytest.raises(ValueError, match="solve_constrained_qp requires a usable PSD H"):
            solve_constrained_qp(H, g, np.zeros((0, 2)), np.zeros(0))

    def test_well_conditioned_solution_is_unchanged_by_the_rank_policy(self):
        """The rank policy must not perturb a well-conditioned unconstrained solve."""
        H = np.array([[4.0, 1.0], [1.0, 3.0]])
        g = np.array([1.0, 2.0])
        A = np.array([[1.0, 0.0]])
        b = np.array([-10.0])  # inactive

        result = solve_constrained_qp(H, g, A, b)

        np.testing.assert_allclose(result.beta, np.linalg.solve(H, g), rtol=1e-12)
        assert result.converged


class TestConvergenceFlag:
    """``QPResult.converged`` reports what its name says."""

    def test_iteration_starved_qp_reports_non_convergence(self):
        H = np.eye(3)
        g = np.array([5.0, 5.0, 5.0])
        A = -np.eye(3)
        b = np.array([-0.1, -0.1, -0.1])

        result = solve_constrained_qp(H, g, A, b, max_iter=1)

        assert not result.converged
        assert result.n_iter == 1
        # Exhaustion outranks feasibility.  This truncated point happens to be
        # feasible, and must still report non-convergence: the loop never
        # reached its stationarity/multiplier test, so nothing is certified.
        assert np.all(A @ result.beta - b >= -1e-12)

    def test_infeasible_projection_reports_non_convergence(self):
        """Mutually contradictory constraints cannot be projected onto."""
        H = np.eye(1)
        g = np.array([0.0])
        A = np.array([[1.0], [-1.0]])
        b = np.array([1.0, 1.0])  # x >= 1 and -x >= 1

        result = solve_constrained_qp(H, g, A, b)

        assert not result.converged
        # The flag is not merely "ran out of iterations": the active-set loop
        # terminated on its own KKT test, at a point that is still infeasible.
        assert result.n_iter < 200
        assert np.min(A @ result.beta - b) < -1e-6

    def test_feasible_solve_still_reports_convergence(self):
        """The projection path must not report spurious non-convergence."""
        H = np.eye(3)
        g = np.array([3.0, 2.0, 1.0])
        A = np.diff(np.eye(3), axis=0)  # monotone increasing; g is decreasing
        b = np.zeros(2)

        result = solve_constrained_qp(H, g, A, b)

        assert result.converged
        assert np.all(np.diff(result.beta) >= -1e-10)

    def test_projection_budget_overrun_that_the_loop_repairs_reports_convergence(self):
        """``converged`` describes the point returned, not the starting point.

        With more non-negativity constraints than the 100 projection sweeps
        can repair -- the ``A = np.eye(q)`` shape used by SCOP's solver-space
        ``qp_initialize`` -- the projection hands the active-set loop an
        infeasible start, and the loop then reaches a genuine feasible KKT
        point.  Latching the projection's own verdict reports a spurious
        non-convergence here and makes both call sites warn misleadingly.
        """
        p = 130
        rng = np.random.default_rng(32)
        M = rng.standard_normal((p, p))
        H = M.T @ M / p + np.eye(p)
        g = rng.standard_normal(p) - 0.6  # bias so >100 constraints are violated
        A = np.eye(p)
        b = np.zeros(p)

        # Precondition: the projection really does exhaust its sweep budget.
        beta_unc = np.linalg.solve(H, g)
        projected = _project_feasible(beta_unc, A, b, 1e-12)
        assert np.min(A @ projected - b) < -1e-9, "projection did not overrun its budget"

        # An explicit generous max_iter: the property under test is "a
        # projection overrun that the loop repairs reports converged", not
        # "it repairs it within the default 200 iterations", and the
        # stationarity test is absolute (filed follow-up) so the count moves
        # with BLAS.
        result = solve_constrained_qp(H, g, A, b, max_iter=5000)

        # The loop terminated on its own KKT test, not on max_iter...
        assert result.n_iter < 5000
        # ...at a point that is genuinely feasible...
        assert np.all(A @ result.beta - b >= -1e-12)
        # ...so this is a converged solve.
        assert result.converged


class TestCallSiteWarnings:
    """QP call sites distinguish KKT uncertainty from primal infeasibility."""

    @staticmethod
    def _non_converging(calls):
        """Wrap the real solver, forcing ``converged=False`` on every call.

        ``calls`` counts them.
        """
        from superglm.solvers.constrained_qp import solve_constrained_qp as real_solve

        def fake_solve(*args, **kwargs):
            calls.append(1)
            result = real_solve(*args, **kwargs)
            result.converged = False
            return result

        return fake_solve

    def test_irls_direct_reports_incomplete_kkt_as_terminal_nonconvergence(
        self,
        caplog,
        monkeypatch,
    ):
        import logging

        import pandas as pd

        import superglm.solvers.irls_direct._qp as irls_direct_qp
        from superglm import Constraint, SuperGLM
        from superglm.families import Gaussian
        from superglm.features.spline import BSplineSmooth

        calls: list[int] = []
        monkeypatch.setattr(irls_direct_qp, "solve_constrained_qp", self._non_converging(calls))

        rng = np.random.default_rng(0)
        x = np.sort(rng.uniform(0, 1, 80))
        y = 2.0 * x + rng.normal(0, 0.1, 80)
        df = pd.DataFrame({"x": x, "y": y})
        model = SuperGLM(
            family=Gaussian(),
            selection_penalty=0,
            features={"x": BSplineSmooth(n_knots=6, constraint=Constraint.fit.increasing)},
        )

        with caplog.at_level(logging.INFO, logger="superglm.solvers.irls_direct"):
            model.fit(df[["x"]], df["y"], max_iter=3)

        assert len(calls) == 3
        assert not model.result.converged
        assert model.result.termination_reason == "constraint_kkt_incomplete"

        x_grid = pd.DataFrame({"x": np.linspace(0.0, 1.0, 200)})
        assert np.min(np.diff(model.predict(x_grid))) >= -1e-10

        qp_records = [
            record
            for record in caplog.records
            if "constrained QP did not converge" in record.getMessage()
        ]
        assert len(qp_records) == 1
        assert qp_records[0].levelno == logging.INFO
        assert "KKT certificate is incomplete" in qp_records[0].getMessage()
        terminal_records = [
            record
            for record in caplog.records
            if "no complete constrained-QP KKT certificate" in record.getMessage()
        ]
        assert len(terminal_records) == 1
        assert terminal_records[0].levelno == logging.WARNING
        assert "approximately satisfied" not in caplog.text
        assert "violates hard constraints" not in caplog.text

    def test_irls_direct_qp_kkt_info_is_latched_to_one_per_fit(self, caplog, monkeypatch):
        """The KKT note lives inside the IRLS loop; it must not repeat per iteration.

        Without a latch, a fit whose QP never obtains a complete certificate
        emits one identical INFO record per IRLS
        iteration, up to ``max_iter`` (default 200).
        """
        import logging

        import pandas as pd

        import superglm.solvers.irls_direct._qp as irls_direct_qp
        from superglm import Constraint, SuperGLM
        from superglm.families import Binomial
        from superglm.features.spline import BSplineSmooth

        calls: list[int] = []
        monkeypatch.setattr(irls_direct_qp, "solve_constrained_qp", self._non_converging(calls))

        # Binomial needs several IRLS iterations, so the unlatched code would
        # report several times; Gaussian converges in ~2 and barely discriminates.
        rng = np.random.default_rng(0)
        x = np.sort(rng.uniform(0, 1, 200))
        y = (rng.uniform(size=200) < 1.0 / (1.0 + np.exp(-8.0 * (x - 0.5)))).astype(float)
        df = pd.DataFrame({"x": x, "y": y})
        model = SuperGLM(
            family=Binomial(),
            selection_penalty=0,
            features={"x": BSplineSmooth(n_knots=8, constraint=Constraint.fit.increasing)},
        )

        with caplog.at_level(logging.INFO, logger="superglm.solvers.irls_direct"):
            model.fit(df[["x"]], df["y"], max_iter=6)

        # Precondition: enough non-converging QP solves that an unlatched
        # INFO record would be clearly visible as a repeat.
        assert len(calls) >= 5, f"only {len(calls)} QP solves; test cannot discriminate"

        records = [
            record
            for record in caplog.records
            if "constrained QP did not converge" in record.getMessage()
        ]
        assert len(records) == 1, f"expected exactly 1 KKT note, got {len(records)}"
        assert records[0].levelno == logging.INFO
        assert "KKT certificate is incomplete" in records[0].getMessage()
        assert not model.result.converged
        assert model.result.termination_reason == "constraint_kkt_incomplete"
        assert "approximately satisfied" not in caplog.text
        assert "violates hard constraints" not in caplog.text


class TestInconsistentNormalEquations:
    """A rank-deficient H with g outside range(H) must not answer silently.

    ``decomposition.solve`` is a pseudo-inverse, so it returns a projection for
    a system that has no solution at all.  Routing the pure-H solves through
    the rank policy turned the pre-branch ``LinAlgError`` into a plausible
    wrong answer for this case; these tests pin the loud behaviour back.
    """

    # H = diag(1, 0) has null direction e2, and g = (0, 1) has all of its mass
    # there, so the objective 0.5*x1^2 - x2 decreases without bound as x2 grows.
    H_INCONSISTENT = np.diag([1.0, 0.0])
    G_INCONSISTENT = np.array([0.0, 1.0])

    def test_unconstrained_inconsistent_system_raises(self):
        with pytest.raises(ValueError, match="component in null\\(H\\)"):
            solve_constrained_qp(
                self.H_INCONSISTENT, self.G_INCONSISTENT, np.zeros((0, 2)), np.zeros(0)
            )

    def test_constrained_inconsistent_system_raises_rather_than_projecting(self):
        """The bounded-by-constraints case must raise too, not return H+g.

        With ``x2 <= 1`` the true optimum is ``[0, 1]`` with objective -1, but
        the pseudo-inverse answer ``[0, 0]`` has objective 0 and is feasible,
        so it would sail through the unconstrained-probe early return.  The
        active-set loop cannot recover it either: from an empty active set the
        only direction it forms is ``H+g - beta``, which lies in range(H) and
        is exactly zero here, so the loop stalls at the wrong point.
        """
        A = np.array([[0.0, -1.0]])  # -x2 >= -1, i.e. x2 <= 1
        b = np.array([-1.0])

        with pytest.raises(ValueError, match="unbounded below along that direction"):
            solve_constrained_qp(self.H_INCONSISTENT, self.G_INCONSISTENT, A, b)

    def test_error_names_the_rank_and_the_null_mass(self):
        with pytest.raises(ValueError) as excinfo:
            solve_constrained_qp(
                self.H_INCONSISTENT, self.G_INCONSISTENT, np.zeros((0, 2)), np.zeros(0)
            )
        message = str(excinfo.value)
        assert "rank 1 of 2" in message
        assert "Regularize H" in message

    def test_consistent_rank_deficient_system_still_solves(self):
        """The rank-truncation behaviour this branch added must be preserved.

        Same rank-deficient H, but g in range(H): the pseudo-inverse answer is
        a genuine solution of the normal equations and must not raise.
        """
        H = self.H_INCONSISTENT
        g = np.array([2.0, 0.0])  # orthogonal to null(H) = span(e2)

        result = solve_constrained_qp(H, g, np.zeros((0, 2)), np.zeros(0))

        np.testing.assert_allclose(H @ result.beta, g, atol=1e-12)
        assert result.converged

    @staticmethod
    def _ill_conditioned_rank_deficient(retained_condition, seed, *, null_mass=0.0):
        """H with an exact null direction and a controlled retained condition.

        ``g`` is built inside the retained span with O(1) coefficients, so it
        is consistent yet drives a large ``beta`` -- which is exactly what
        inflates a solve residual without making the system inconsistent.
        """
        p = 4
        rng = np.random.default_rng(seed)
        basis, _ = np.linalg.qr(rng.standard_normal((p, p)))
        eigenvalues = np.concatenate([[1.0], np.full(p - 2, 1.0 / retained_condition), [0.0]])
        H = basis @ np.diag(eigenvalues) @ basis.T
        H = 0.5 * (H + H.T)
        g = basis[:, : p - 1] @ rng.standard_normal(p - 1)
        if null_mass:
            g = g + null_mass * np.linalg.norm(g) * basis[:, p - 1]
        return H, g

    @pytest.mark.parametrize("retained_condition", [1e9, 1e10, 1e12])
    def test_consistent_but_ill_conditioned_systems_still_solve(self, retained_condition):
        """The gate must not refuse systems the rank policy can solve.

        ``decompose_gram`` truncates at ``max(gram_rcond, n eps) * lambda_max``
        -- version 3 floors the bare ``eps`` this used to say at the
        eigensolver's bar, issue #356 -- so it still retains blocks
        conditioned far beyond ``factor_rcond``.  The ceiling on a retained
        Gram condition moved with it, from ``1/eps = 4.5e+15`` to
        ``1/(4 eps) = 1.1e+15`` at this fixture's width of 4, which is still
        **1126x above** the largest condition swept here.  A residual-based
        gate refused almost all of these, because a residual is amplified by
        exactly that retained condition number.
        """
        refused = 0
        checked = 0
        for seed in range(20):
            H, g = self._ill_conditioned_rank_deficient(retained_condition, seed)
            if decompose_gram(H).rank >= H.shape[0]:
                continue  # gate not reached; nothing to assert
            checked += 1
            try:
                result = solve_constrained_qp(H, g, np.zeros((0, 4)), np.zeros(0))
            except ValueError:
                refused += 1
                continue
            assert np.all(np.isfinite(result.beta))

        assert checked >= 15, f"only {checked} systems reached the gate"
        assert refused == 0, f"{refused}/{checked} consistent systems refused"

    @pytest.mark.parametrize("retained_condition", [1e9, 1e10, 1e12])
    def test_inconsistent_systems_are_still_caught_at_the_same_conditions(self, retained_condition):
        """Loosening the threshold must not blind the gate."""
        caught = 0
        checked = 0
        for seed in range(20):
            H, g = self._ill_conditioned_rank_deficient(retained_condition, seed, null_mass=0.25)
            if decompose_gram(H).rank >= H.shape[0]:
                continue
            checked += 1
            with pytest.raises(ValueError, match="component in null"):
                solve_constrained_qp(H, g, np.zeros((0, 4)), np.zeros(0))
            caught += 1

        assert checked >= 15, f"only {checked} systems reached the gate"
        assert caught == checked

    def test_ridge_regularization_is_a_workable_escape(self):
        """The remedy the error message recommends must actually work."""
        H = self.H_INCONSISTENT + 1e-6 * np.eye(2)

        result = solve_constrained_qp(H, self.G_INCONSISTENT, np.zeros((0, 2)), np.zeros(0))

        assert np.all(np.isfinite(result.beta))
        np.testing.assert_allclose(H @ result.beta, self.G_INCONSISTENT, atol=1e-9)


class TestNullMassSurvivesExtremeGradientScale:
    """The breach test is a ratio of two norms, and both of them can saturate.

    ``np.linalg.norm`` forms ``sqrt(x.dot(x))``, so the squaring leaves the
    representable range an octave before the value does.  Underflow drives the
    ratio to ``0.0`` (both norms zero, denominator clamped to ``tiny``);
    overflow drives it to ``nan`` (``inf / inf``).  Neither is greater than the
    floor, so the guard this branch added to stop returning ``H+g`` as a
    stationary point is bypassed by its own arithmetic at both extremes.
    """

    H_STRUCTURAL = np.diag([1.0, 0.0])

    @staticmethod
    def _spectral_fixture():
        """Rank-deficient with the null direction *rotated off* the axes, so
        the deficiency is spectral rather than structural."""
        basis = np.linalg.qr(np.random.default_rng(0).standard_normal((3, 3)))[0]
        H = basis @ np.diag([1.0, 1.0, 0.0]) @ basis.T
        return 0.5 * (H + H.T), basis[:, 2]

    @pytest.mark.parametrize(
        "magnitude", [1e-300, 1e-200, 1e-170, 1e-160, 1.0, 1e160, 1e200, 1e300]
    )
    def test_a_structural_breach_is_caught_at_every_representable_scale(self, magnitude):
        """The mass is scale-free in exact arithmetic, so the answer must be
        the same at every magnitude: all of ``g`` is on the null direction."""
        g = np.array([0.0, magnitude])

        structural, _ = _null_space_mass(decompose_gram(self.H_STRUCTURAL), g)
        assert structural == pytest.approx(1.0, rel=1e-12)

        with pytest.raises(ValueError, match="structurally aliased column"):
            solve_constrained_qp(self.H_STRUCTURAL, g, np.zeros((0, 2)), np.zeros(0))

    @pytest.mark.parametrize("magnitude", [1e-300, 1e-200, 1.0, 1e200, 1e300])
    def test_a_spectral_breach_is_caught_at_every_representable_scale(self, magnitude):
        """Pre-fix, ``1e200`` returned ``max|beta| = 2.4e202`` instead."""
        H, null_direction = self._spectral_fixture()
        g = null_direction * magnitude

        _, spectral = _null_space_mass(decompose_gram(H), g)
        assert spectral == pytest.approx(1.0, rel=1e-12)

        with pytest.raises(ValueError, match="truncated spectral direction"):
            solve_constrained_qp(H, g, np.zeros((0, 3)), np.zeros(0))

    @pytest.mark.parametrize("magnitude", [1e-300, 1e-200, 1.0, 1e200, 1e300])
    def test_a_consistent_gradient_still_solves_at_every_scale(self, magnitude):
        """The converse: rescaling must not manufacture a breach either."""
        g = np.array([magnitude, 0.0])

        structural, spectral = _null_space_mass(decompose_gram(self.H_STRUCTURAL), g)
        assert (structural, spectral) == (0.0, 0.0)

        result = solve_constrained_qp(self.H_STRUCTURAL, g, np.zeros((0, 2)), np.zeros(0))
        np.testing.assert_array_equal(result.beta, [magnitude, 0.0])

    def test_a_zero_gradient_reports_zero_mass_without_dividing(self):
        """``g == 0`` has no exponent to normalize by and no inconsistency to
        report; it is the one input the old ``max(norm, tiny)`` clamp existed
        for, and it must keep giving exactly the same answer."""
        masses = _null_space_mass(decompose_gram(self.H_STRUCTURAL), np.zeros(2))
        assert masses == (0.0, 0.0)

        result = solve_constrained_qp(self.H_STRUCTURAL, np.zeros(2), np.zeros((0, 2)), np.zeros(0))
        np.testing.assert_array_equal(result.beta, [0.0, 0.0])

    def test_the_saturating_norm_is_the_mechanism(self):
        """Pin the mechanism alongside the outcome, so a numpy release that
        gave ``norm`` a scaled inner product would show up as a changed premise
        rather than as a silently redundant guard."""
        decomposition = decompose_gram(self.H_STRUCTURAL)
        underflowed = np.array([0.0, 1e-200])
        overflowed = np.array([0.0, 1e200])
        null_row = np.array([False, True])

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            # The squaring saturates; the true magnitude is representable.
            assert float(underflowed.dot(underflowed)) == 0.0
            assert float(np.hypot(*underflowed)) == 1e-200
            assert not np.isfinite(overflowed.dot(overflowed))
            assert float(np.hypot(*overflowed)) == 1e200

            # So the unscaled ratio reads 0.0 at one end and nan at the other,
            # and ``mass > floor`` is false for both.
            def naive_ratio(g):
                return float(np.linalg.norm(g[null_row])) / max(
                    float(np.linalg.norm(g)), np.finfo(float).tiny
                )

            assert naive_ratio(underflowed) == 0.0
            assert np.isnan(naive_ratio(overflowed))

        # The shipped ratio reports the true mass at both extremes.
        assert _null_space_mass(decomposition, underflowed)[0] == pytest.approx(1.0)
        assert _null_space_mass(decomposition, overflowed)[0] == pytest.approx(1.0)


class TestLowConditionConsistency:
    """The spectral floor must clear the eigensolver's own null-basis roundoff.

    The retained-condition term models error *amplification*, which vanishes as
    the retained block becomes well conditioned -- but ``eigh``'s backward
    error does not, so at low condition the floor bottomed out below the noise
    it was meant to sit above and refused consistent systems.
    """

    def test_well_conditioned_rank_one_system_is_not_refused(self):
        """Reported by review; reproduces platform-dependently.

        On this box the spectral mass measures ~5e-16 against the old 7.1e-15
        floor and passes; on the reporter's it measured 8.819e-15 and raised.
        That the same input lands either side of the floor depending on the
        eigensolver is itself the argument that the floor was inside the noise.
        """
        R = np.array([[-1.3181547011385448, 0.00814244848194327, 0.47345700571580956]])
        H = R.T @ R  # rank 1 of 3
        g = H @ np.array([0.3183325456193874, 0.4026397715796121, 0.9365457438408186])

        decomposition = decompose_gram(H)
        assert decomposition.rank < decomposition.width, "gate not reached"
        _, spectral = _null_space_mass(decomposition, g)
        floor = _consistency_floor(decomposition)
        assert floor > 20 * spectral, (
            f"floor {floor:.3e} leaves only {floor / max(spectral, 1e-300):.1f}x "
            f"over a measured roundoff of {spectral:.3e}"
        )

        result = solve_constrained_qp(H, g, np.zeros((0, 3)), np.zeros(0))

        np.testing.assert_allclose(H @ result.beta, g, atol=1e-12)
        assert result.converged

    @pytest.mark.parametrize("width", [3, 5, 8, 16, 32, 64, 120, 180])
    def test_consistent_systems_at_unit_condition_are_not_refused(self, width):
        """The floor's dimension term, checked across the production range.

        ``decomposition.width`` is the full parameter count, and the monotone
        ``irls_direct`` caller builds ``A`` over the whole coefficient vector,
        so in-tree widths reach 105-180.  Measured: the null-basis roundoff is
        *flat* in absolute terms across 16-180 (0.2-2.5 eps) rather than linear
        in width, so a linear floor over-provisions at the top of the range --
        the binding case is small widths, where it reaches 86.5 eps at width 5.
        """
        refused = 0
        checked = 0
        for seed in range(20):
            rng = np.random.default_rng(seed)
            direction = rng.standard_normal(width)
            direction = direction / np.linalg.norm(direction)
            H = np.outer(direction, direction)
            H = 0.5 * (H + H.T)
            g = H @ rng.standard_normal(width)  # in range(H) by construction
            try:
                result = solve_constrained_qp(H, g, np.zeros((0, width)), np.zeros(0))
            except ValueError:
                checked += 1
                refused += 1
                continue
            if result.rank >= width:
                continue
            checked += 1

        assert checked >= 15, f"only {checked} systems reached the gate"
        assert refused == 0, f"{refused}/{checked} consistent systems refused"


class TestSymmetrization:
    """H is symmetrized once and used consistently on both solve paths."""

    def test_asymmetric_h_minimizes_its_symmetric_part(self):
        """Before the fix the decomposition saw 0.5*(H+H') but the KKT blocks
        saw raw H, so the two paths minimized different quadratics."""
        H = np.array([[2.0, 2.0], [0.0, 2.0]])  # symmetric part [[2,1],[1,2]]
        g = np.zeros(2)
        A = np.array([[1.0, 0.0]])  # x1 >= 1, binding
        b = np.array([1.0])

        result = solve_constrained_qp(H, g, A, b)

        # Optimum of 0.5 x' sym(H) x subject to x1 >= 1 is [1, -0.5].
        np.testing.assert_allclose(result.beta, [1.0, -0.5], atol=1e-10)
        assert result.converged

    def test_symmetric_input_is_untouched(self):
        """0.5*(H + H.T) must be bitwise identity for an exactly symmetric H."""
        rng = np.random.default_rng(11)
        M = rng.standard_normal((5, 5))
        H = M.T @ M + np.eye(5)
        H = 0.5 * (H + H.T)  # force exact symmetry
        g = rng.standard_normal(5)

        result = solve_constrained_qp(H, g, np.zeros((0, 5)), np.zeros(0))

        assert np.array_equal(0.5 * (H + H.T), H)
        np.testing.assert_allclose(result.beta, np.linalg.solve(H, g), rtol=1e-12)


class TestFeasibilityToleranceScaling:
    """The feasibility test is relative, so large constraint rows do not
    read as violations at a genuine KKT point."""

    def test_badly_scaled_constraints_do_not_report_spurious_non_convergence(self):
        """A blocking step lands on a constraint only to ~eps*|A_i @ beta|.

        With rows of order 1e5 that rounding already exceeds an absolute 1e-12
        tolerance, so the unscaled test called a genuine KKT point infeasible
        and made all three call sites warn.
        """
        rng = np.random.default_rng(0)
        p = 6
        M = rng.standard_normal((p, p))
        H = M.T @ M + 0.5 * np.eye(p)
        scale = 1e5
        g = rng.standard_normal(p) * scale
        A = np.diff(np.eye(p), axis=0)  # monotone increasing
        b = rng.standard_normal(p - 1) * scale

        result = solve_constrained_qp(H, g, A, b)

        raw_slack = A @ result.beta - b
        # Precondition: one rounding of the binding rows' action exceeds an
        # absolute 1e-12, whatever its sign on this BLAS, so the test exercises
        # the scaling rather than passing for free.
        assert np.finfo(np.float64).eps / 2 * np.max(np.abs(A @ result.beta)) > 1e-12
        # ...but it is a rounding-level violation relative to the row scale.
        row_scale = np.maximum(1.0, np.maximum(np.abs(b), np.abs(A @ result.beta)))
        assert np.min(raw_slack / row_scale) >= -1e-12
        assert result.converged

    def test_scaling_does_not_mask_a_real_violation(self):
        """A genuinely infeasible point must still report non-convergence."""
        H = np.eye(1)
        g = np.array([0.0])
        A = np.array([[1.0], [-1.0]])
        b = np.array([1e6, 1e6])  # x >= 1e6 and -x >= 1e6, badly scaled

        result = solve_constrained_qp(H, g, A, b)

        assert not result.converged

    def test_projection_and_convergence_share_one_feasibility_rule(self):
        """``_project_feasible`` hardcoded ``-1e-12`` while the caller used
        ``-tol``; they must now apply one predicate, since disagreement about
        what "feasible" means is what produced the spurious-warning class.

        The probe point sits a rounding-level distance below its constraint:
        1e-9 in absolute terms, which an absolute 1e-12 test rejects, but
        1e-13 relative to the row scale, which the shared rule accepts.
        """
        A = np.array([[1.0e4]])
        b = np.array([1.0e4])
        beta = np.array([1.0 - 1.0e-13])  # A @ beta - b == -1e-9

        raw_slack = float((A @ beta - b)[0])
        assert raw_slack < -1e-12, f"probe slack {raw_slack:.3e} is not tight enough"

        # Both the projection's stopping test and the caller's convergence
        # test must accept it -- so the projection leaves the point alone.
        assert _is_feasible(A, beta, b, 1e-12)
        np.testing.assert_array_equal(_project_feasible(beta, A, b, 1e-12), beta)


class TestToleranceDomain:
    """``tol`` is a relative tolerance, and its predicate has a real domain.

    The normalized slack saturates at ``-1``, so ``slack >= -tol`` accepts
    every finite violation once ``tol >= 1``.  The absolute test this replaced
    could not become vacuous, so the domain arrived with the scale-aware slack
    and is checked at the public boundary.
    """

    H = np.array([[1.0]])
    G = np.array([-100.0])
    A = np.array([[1.0]])
    B = np.array([0.0])

    def test_the_slack_saturates_which_is_why_the_domain_exists(self):
        """The premise, measured rather than asserted: two violations three
        orders of magnitude apart normalize to the same ``-1.0``."""
        near = _feasibility_slack(self.A, np.array([-100.0]), self.B)
        far = _feasibility_slack(self.A, np.array([-1e30]), self.B)
        np.testing.assert_array_equal(near, [-1.0])
        np.testing.assert_array_equal(far, [-1.0])
        # ...so at tol = 1 the predicate accepts a violation of 1e30.
        assert _is_feasible(self.A, np.array([-1e30]), self.B, 1.0)

    @pytest.mark.parametrize("tol", [1.0, 1.0000000000000002, 2.0, 1e6, np.inf])
    def test_a_tolerance_at_or_above_one_is_rejected(self, tol):
        """Pre-fix ``tol = 1.0`` returned ``beta = [-100]`` -- the
        unconstrained answer, violating ``beta >= 0`` by 100 -- with
        ``converged=True`` and ``n_iter=0``."""
        with pytest.raises(ValueError, match=r"requires 0 < tol < 1"):
            solve_constrained_qp(self.H, self.G, self.A, self.B, tol=tol)

    @pytest.mark.parametrize("tol", [0.0, -1e-12, -1.0, -np.inf, np.nan])
    def test_a_non_positive_or_undefined_tolerance_is_rejected(self, tol):
        """``tol <= 0`` makes the step-norm test ``||step|| < tol`` unreachable,
        so the loop can only ever exhaust ``max_iter``; NaN is rejected by the
        same negated-range spelling."""
        with pytest.raises(ValueError, match=r"requires 0 < tol < 1"):
            solve_constrained_qp(self.H, self.G, self.A, self.B, tol=tol)

    @pytest.mark.parametrize("tol", [1e-15, 1e-12, 1e-8, 0.5, 0.999999])
    def test_the_open_interval_is_accepted_and_still_binds_the_constraint(self, tol):
        """The boundary is at 1, not below it: everything short of it must
        still solve, and solve to the constrained optimum."""
        result = solve_constrained_qp(self.H, self.G, self.A, self.B, tol=tol)

        np.testing.assert_array_equal(result.beta, [0.0])
        assert result.converged

    def test_the_default_lies_inside_the_domain(self):
        """The validated domain must not exclude the value every in-tree
        caller relies on; no caller passes ``tol`` at all."""
        default = inspect.signature(solve_constrained_qp).parameters["tol"].default
        assert 0.0 < default < 1.0
        assert default == 1e-12


class TestProjectionSelectsTheWorstViolation:
    """The scale-aware slack is a stopping test, not a ranking.

    Its per-row scale is ``max(1, |b|, |A_i| @ |beta|)`` -- the dot product's
    own error scale, issue #359 -- which depends on the row's *inputs* and not
    on the size of its violation.  So a row violated far worse than another can
    carry a far larger scale and rank below it, and feeding the scaled slack to
    ``argmin`` selects the wrong row to repair.  Selection therefore comes from
    the raw violations; only the stopping test stays scale-aware.

    Before #359 the scale was ``max(1, |b|, |A_i @ beta|)``, a monotone
    function of the violation itself, and the two orderings parted only where
    that clamp *saturated* at ``-1``.  They now part generically, which makes
    this class's decision more necessary rather than less.
    """

    A = np.diff(np.eye(7), axis=0)  # rows e_{i+1} - e_i, the monotone shape
    B = np.zeros(6)
    # First differences -1.5, -14, -1.5, -14, -1.5, -14: three rows violated
    # more than nine times worse than the other three.
    BETA = np.array([0.0, -1.5, -15.5, -17.0, -31.0, -32.5, -46.5])

    def test_the_row_scale_reorders_the_violations(self):
        """Precondition: the worst raw violation is not the worst scaled one."""
        raw = self.A @ self.BETA - self.B
        np.testing.assert_array_equal(raw, [-1.5, -14.0, -1.5, -14.0, -1.5, -14.0])
        # The scale grows along the rows -- |beta_i| + |beta_{i+1}| -- entirely
        # independently of which rows are violated worst.
        np.testing.assert_allclose(
            np.abs(self.A) @ np.abs(self.BETA), [1.5, 17.0, 32.5, 48.0, 63.5, 79.0]
        )
        scaled = _feasibility_slack(self.A, self.BETA, self.B)
        np.testing.assert_allclose(
            scaled,
            [
                -1.0,
                -0.8235294117647058,
                -0.046153846153846156,
                -0.2916666666666667,
                -0.023622047244094488,
                -0.17721518987341772,
            ],
        )
        # Row 1 is violated 9.3x worse than row 0 and still ranks second.
        assert int(np.argmin(raw)) == 1
        assert int(np.argmin(scaled)) == 0

    def test_the_two_orderings_agree_when_every_row_shares_one_scale(self):
        """A common action denominator preserves the raw violation ordering."""
        A = np.eye(3)
        b = np.array([0.0, 0.25, 0.0])
        beta = np.full(3, -0.5)
        raw = A @ beta - b
        scaled = _feasibility_slack(A, beta, b)
        np.testing.assert_array_equal(scaled, 2.0 * raw)
        assert int(np.argmin(raw)) == int(np.argmin(scaled)) == 1

    def test_the_sweep_budget_is_spent_on_the_worst_row(self):
        """The outcome the ranking buys, not the internal it is spelled with.

        Each sweep repairs one row and pushes part of that row's violation into
        its two neighbours, so the 100-sweep budget is finite currency and
        spending it on the worst row is what converts it into feasibility.
        Measured on this fixture: selecting on the raw violations leaves a
        worst residual violation of ``-2.84e-01``; selecting on the clamped
        slack leaves ``-4.70e+00``, 16.6x worse, because it cycles between rows
        0 and 1 -- both stuck at ``-1.0`` -- while rows 3 and 5, violated by 14,
        wait.  The 1.0 threshold below sits between the two, with ``3.5x``
        margin to the passing value and ``4.7x`` to the failing one.
        """
        projected = _project_feasible(self.BETA, self.A, self.B, 1e-12)
        residual = float(np.min(self.A @ projected - self.B))
        assert residual > -1.0, f"worst residual violation {residual:.3e} is the clamped ordering's"

    def test_the_stopping_test_still_means_every_row(self):
        """Selection moved to the raw pair; the *stopping* test must not.

        Taking the stopping test from the selected row -- ``scaled[argmin(raw)]
        >= -tol`` -- is equivalent at ``b = 0``, where clamping is monotone in
        the raw violation so the raw argmin also attains the minimum slack.  It
        is not equivalent for a nonzero ``b``, and this is the case that
        separates them: row 1 is the worse raw violation (-1) but, against a
        row scale of 1000, is already satisfied to ``tol``, while row 0 is
        violated by half its scale.  Reading the stopping test off row 1 exits
        immediately and returns a point ``_is_feasible`` rejects.
        """
        A = np.eye(2)
        b = np.array([0.0, 1000.0])
        beta = np.array([-0.5, 999.0])

        raw = A @ beta - b
        scaled = _feasibility_slack(A, beta, b)
        np.testing.assert_array_equal(raw, [-0.5, -1.0])
        np.testing.assert_allclose(scaled, [-1.0, -0.001], rtol=0, atol=0)
        assert int(np.argmin(raw)) == 1 and int(np.argmin(scaled)) == 0

        projected = _project_feasible(beta, A, b, 0.01)
        assert _is_feasible(A, projected, b, 0.01), (
            f"projection returned {projected}, which its own caller calls infeasible"
        )

    def test_projection_is_invariant_to_a_common_constraint_unit(self):
        """Projection's budget and row actions survive a common rescaling."""
        A = np.diff(np.eye(3), axis=0)
        b = np.zeros(2)
        beta = np.array([3.0, 0.0, -3.0])
        reference = _project_feasible(beta, A, b, 1e-12)
        # Each sweep is a nonexpansive orthogonal projection. Propagate
        # dot-product/update arithmetic across the fixed 100-sweep budget.
        ku = 100 * (A.shape[1] + 8) * np.finfo(float).eps / 2
        allowance = ku / (1 - ku) * np.linalg.norm(beta)
        for unit in (1e-14, 1.0, 1e14):
            result = _project_feasible(beta, unit * A, unit * b, 1e-12)
            np.testing.assert_allclose(result, reference, rtol=0.0, atol=allowance)
            assert np.max(np.abs(result)) <= allowance

    def test_a_cancelling_row_is_measured_against_its_own_bound(self):
        """The gain #359 buys, on a row built to cancel.

        ``A @ beta`` here is ``1e8 - 1e8 - 5e-12``: every term exact, the
        leading pair cancelling completely, and a result 20 orders under the
        terms that produced it.  The absolute predicate reads the ``-5e-12``
        output against a scale of 1 and calls it a violation five times its
        tolerance.  The dot product's own error bound is
        ``n * eps * (|A| @ |beta|) = 6.7e-08``, so the point is feasible to
        every digit the arithmetic has -- ``5e-12`` is ``7.5e-05`` of it.
        """
        # The operands are given rather than computed, deliberately.  A row
        # that cancels this hard has NO summation order it agrees with itself
        # on -- ``5e-12`` is far under ``ulp(1e8) = 1.5e-08``, so a BLAS that
        # adds the small term before the cancelling pair loses it entirely and
        # returns ``0.0``.  Measured: SKYLAKEX, HASWELL, SANDYBRIDGE, NEHALEM
        # and ZEN return ``-5e-12`` here while PRESCOTT and CORE2 return
        # ``0.0``.  Asserting a computed product would pin one BLAS's
        # associativity, which is the class of fixture this repository keeps
        # having to repair, so the products are supplied and only the scale
        # rule -- the thing #359 changed -- is under test.
        products = np.array([-5e-12])
        b = np.array([0.0])
        magnitude = np.array([2e8])  # |A_i| @ |beta| for that row

        absolute_scale = np.maximum(1.0, np.maximum(np.abs(b), np.abs(products)))
        np.testing.assert_array_equal(absolute_scale, [1.0])
        np.testing.assert_array_equal(
            _feasibility_scale(products, b, abs_products=magnitude), magnitude
        )

        # The old scale collapses to the max(1, .) floor, so the test is
        # absolute and refuses; the dot-product scale accepts.
        assert float((products - b)[0] / absolute_scale[0]) < -1e-12
        assert float((products - b)[0] / magnitude[0]) > -1e-12

        bound = 3 * float(np.finfo(float).eps) * float(magnitude[0])
        assert abs(products[0]) < bound / 1000.0, (
            f"violation {abs(products[0]):.3e} is not comfortably inside the "
            f"dot-product bound {bound:.3e}; the fixture no longer makes its point"
        )


class TestStructuralAliasConsistency:
    """A structurally zero column's null vector is exact at every conditioning.

    ``rank._null_basis`` stacks exact unit vectors (for structurally zero
    columns) together with computed spectral directions whose accuracy decays
    as ``eps * retained condition``.  Measuring both against the spectral floor
    let an ill-conditioned retained block desensitize the exact half, so a
    genuinely unbounded objective was accepted as converged.
    """

    @staticmethod
    def _structural_alias_with_ill_conditioned_block(retained_condition, structural_mass, seed=0):
        """``blkdiag(K, 0)``: ``K`` carries a spectral truncation at the given
        retained condition, and the last column is structurally zero -- an
        exact unit null vector.  ``g`` is consistent on the ``K`` block and
        carries ``structural_mass`` on the exact null direction.
        """
        rng = np.random.default_rng(seed)
        basis, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        block = basis @ np.diag([1.0, 1.0 / retained_condition, 0.0]) @ basis.T
        block = 0.5 * (block + block.T)
        H = np.zeros((4, 4))
        H[:3, :3] = block
        g = np.zeros(4)
        g[:3] = basis[:, :2] @ rng.standard_normal(2)
        g[3] = structural_mass * np.linalg.norm(g[:3])
        return H, g

    @pytest.mark.parametrize(
        ("retained_condition", "structural_mass"),
        [(1e10, 1e-6), (1e11, 1e-5), (1e13, 1e-3)],
    )
    def test_structural_alias_caught_despite_ill_conditioned_retained_block(
        self, retained_condition, structural_mass
    ):
        H, g = self._structural_alias_with_ill_conditioned_block(
            retained_condition, structural_mass
        )
        decomposition = decompose_gram(H)

        # Preconditions. Without these the test could pass under a single
        # shared floor and prove nothing.
        assert decomposition.rank < decomposition.width, "gate not reached"
        assert _consistency_floor(decomposition) > structural_mass, (
            "the spectral floor is tighter than the injected mass here, so a "
            "shared floor would have caught this anyway"
        )
        structural, spectral = _null_space_mass(decomposition, g)
        assert spectral < structural, "the injected mass must be structural, not spectral"

        with pytest.raises(ValueError, match="structurally aliased column"):
            solve_constrained_qp(H, g, np.zeros((0, 4)), np.zeros(0))

    @pytest.mark.parametrize("retained_condition", [1e10, 1e11, 1e13])
    def test_exact_alias_consistency_and_nonzero_null_score_have_distinct_certificates(
        self, retained_condition
    ):
        """The former nonzero 1e-17 score on an exact zero row was unbounded.

        Null-score admission may yield a finite candidate, but a nonzero score
        on a structural zero cannot satisfy componentwise stationarity.
        """
        for structural_mass in (0.0, 1e-17):
            H, g = self._structural_alias_with_ill_conditioned_block(
                retained_condition, structural_mass=structural_mass
            )
            assert decompose_gram(H).rank < H.shape[0]
            result = solve_constrained_qp(H, g, np.zeros((0, 4)), np.zeros(0))
            assert np.all(np.isfinite(result.beta))
            assert result.converged == (structural_mass == 0.0)
            if structural_mass:
                assert g[-1] != 0.0 and np.all(H[-1] == 0.0)


class TestLoopFeasibilityRouting:
    """The active-set loop uses the same feasibility measure as its boundaries.

    While the boundaries were relative and the loop body absolute, the loop
    treated rows as violated that ``_is_feasible`` considered satisfied, then
    blocked on them with a negative slack -- a backward step, which widens the
    deferred negative-``alpha`` bug rather than merely inheriting it.
    """

    def test_blocking_gate_is_scaled_so_a_numerically_still_row_is_skipped(self):
        """The *gate* is scaled: that is the half of the routing that changed.

        A directional derivative that is numerically zero relative to its row
        must not make the row a blocking candidate.  Under the absolute gate it
        did, and the row then contributed a negative ``alpha`` -- a backward
        step.  Pure arithmetic, so no BLAS can move it.
        """
        products = np.array([1.0e6])
        b = np.array([0.0])
        raw_step = np.array([-1.0e-9])
        tol = 1e-12

        scale = _feasibility_scale(products, b)
        assert scale[0] == 1.0e6, "fixture no longer exercises a scale above 1"
        assert raw_step[0] < -tol, "the absolute gate would make this a candidate"
        assert (raw_step / scale)[0] > -tol, "the scaled gate must skip it"

    def test_blocking_ratio_is_taken_from_the_raw_pair(self):
        """The *ratio* is not scaled: that half must stay bitwise as it was.

        Dividing numerator and denominator by the same row scale is
        algebraically neutral and numerically is not -- it rounds twice where
        the raw quotient rounds once.  On a row with slack above 1 the scaled
        numerator collapses to exactly 1.0.  These are measured values where
        the two forms genuinely disagree in the last bit.
        """
        products, b_i, raw_step = 3.0086616993496036, 0.0, -0.13181179586621902
        scale = max(1.0, abs(b_i), abs(products))

        raw_quotient = (products - b_i) / -raw_step
        scaled_quotient = ((products - b_i) / scale) / -(raw_step / scale)

        assert scale > 1.0
        assert (products - b_i) / scale == 1.0, "the scaled numerator collapses"
        assert raw_quotient != scaled_quotient, "fixture no longer demonstrates the double rounding"
        # The solver must use the raw form; see the ratio block's comment.
        assert raw_quotient == 22.825435914728093
        assert scaled_quotient == 22.82543591472809

    def test_an_infeasible_returned_point_is_never_reported_converged(self):
        """The converse implication, which is not a tautology.

        Asserting ``converged -> feasible`` would be: ``converged`` *is* that
        same ``_is_feasible`` call on the same arrays, so it can only agree
        with itself.  ``infeasible -> not converged`` is different, because the
        exhaustion return reaches ``False`` without consulting feasibility at
        all, and because a regression that hardcoded ``converged=True`` at
        either in-loop return would violate it.  No iteration count and no
        convergence outcome is asserted, so nothing here moves with BLAS.
        """
        fixtures = []

        # Mutually infeasible: returns an infeasible point, must report False.
        fixtures.append(
            (np.eye(1), np.array([0.0]), np.array([[1.0], [-1.0]]), np.array([1.0, 1.0]))
        )
        # Badly scaled, nonzero b: the scaling is observable here.
        rng = np.random.default_rng(8)
        p = 5
        M = rng.standard_normal((p, p))
        for scale in (1e2, 1e4):
            H = M.T @ M + 0.5 * np.eye(p)
            fixtures.append(
                (
                    H,
                    rng.standard_normal(p) * scale,
                    np.diff(np.eye(p), axis=0),
                    rng.standard_normal(p - 1) * scale,
                )
            )

        saw_infeasible = False
        for H, g, A, b in fixtures:
            result = solve_constrained_qp(H, g, A, b)
            assert np.all(np.isfinite(result.beta))
            if not _is_feasible(A, result.beta, b, 1e-12):
                saw_infeasible = True
                assert not result.converged, "an infeasible point was reported as a converged solve"

        assert saw_infeasible, "no fixture returned an infeasible point; the implication is vacuous"

    def test_zero_rhs_uses_its_actual_row_action_below_one(self):
        """A small row action is retained rather than replaced by unit scale."""
        rng = np.random.default_rng(3)
        p = 5
        M = rng.standard_normal((p, p))
        H = M.T @ M + 0.5 * np.eye(p)
        g = rng.standard_normal(p)
        A = np.diff(np.eye(p), axis=0)
        b = np.zeros(p - 1)
        result = solve_constrained_qp(H, g, A, b)
        products = A @ result.beta
        magnitude = np.abs(A) @ np.abs(result.beta)
        assert np.all((magnitude > 0.0) & (magnitude < 1.0))
        np.testing.assert_array_equal(
            _feasibility_scale(products, b, abs_products=magnitude), magnitude
        )
        np.testing.assert_array_equal(_feasibility_slack(A, result.beta, b), products / magnitude)


class TestConstraintBoundedInconsistentSystem:
    """The bounded-but-inconsistent case is refused, deliberately.

    ``H = diag(1, 0)``, ``g = (0, 1)``, ``x2 <= 1`` has the finite optimum
    ``(0, 1)``.  Reaching it needs a null-space descent direction, which is a
    filed follow-up rather than a capability this solver has; master refused
    the same input with ``LinAlgError``, so refusing is not a regression.
    This test exists so that implementing the solve shows up as a deliberate
    change rather than a silent one.
    """

    def test_constraint_bounded_case_is_refused_and_says_so(self):
        H = np.diag([1.0, 0.0])
        g = np.array([0.0, 1.0])
        A = np.array([[0.0, -1.0]])  # -x2 >= -1, i.e. x2 <= 1
        b = np.array([-1.0])

        # The finite optimum exists and is strictly better than the projection.
        optimum = np.array([0.0, 1.0])
        assert 0.5 * optimum @ H @ optimum - g @ optimum == -1.0

        with pytest.raises(ValueError) as excinfo:
            solve_constrained_qp(H, g, A, b)

        message = str(excinfo.value)
        # The message must not claim the problem itself is unbounded: the
        # constraints here do bound it.
        assert "unconstrained objective is unbounded below" in message
        assert "constraints may still bound the problem" in message
        assert "null-space descent direction" in message


class TestBlockingDecisionTrace:
    """Pin the routing *mechanism* through the house tracing seam.

    Routing the loop's gates through ``_feasibility_scale`` is not observable
    as a numeric outcome: with the raw ratio it is bitwise inert on every
    nonzero-``b`` probe, and the only population that differs is ``b = 0``
    exhausted solves whose paths are chaotic.  Asserting anything there is how
    a fixture that passed locally exhausted ``max_iter`` on CI's BLAS.

    So these tests assert *properties of each decision*, re-derived by the
    hook rather than echoed from the loop.  A property must hold whatever path
    the search takes, so no assertion here can depend on BLAS: only the
    preconditions count records, and they carry wide margins.
    """

    @staticmethod
    def _decisions(scale=100.0, seeds=range(8), p=5, zero_rhs=False, order=1):
        """Aggregate blocking decisions over several small, fast fixtures.

        Aggregating rather than pinning one fixture is deliberate: a different
        BLAS may shift an individual search, but the batch still produces
        decisions, so the preconditions stay satisfied.
        """
        records = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            M = rng.standard_normal((p, p))
            H = M.T @ M + 0.5 * np.eye(p)
            g = rng.standard_normal(p) * scale
            A = np.diff(np.eye(p), n=order, axis=0)
            b = np.zeros(A.shape[0]) if zero_rhs else rng.standard_normal(A.shape[0]) * scale
            sink = MemoryTraceSink()
            solve_constrained_qp(H, g, A, b, _trace_run=TraceRun(f"qp-{seed}", sink=sink))
            for event in sink.events:
                assert event.event_kind == "step_decision"
                assert event.channel == BLOCKING_TRACE_CHANNEL
                records.append(event.payload)
        return records

    def test_no_step_the_convergence_test_accepts_reaches_the_blocking_search(self):
        """The full-step gate must be the convergence test, not an absolute one.

        Where the two disagree, the loop blocks on a row ``_is_feasible``
        considers satisfied and takes a negative ``alpha`` -- a backward step.

        The two can only disagree when ``tol * |b_i|`` exceeds ``tol``, so this
        needs a large ``b``; at ``1e2`` the absolute and scaled full-step tests
        agree on every fixture and the assertion would hold for either
        implementation.  Measured: every seed here witnesses the disagreement
        when the gate is reverted.
        """
        records = self._decisions(scale=1e6, seeds=range(6))

        assert len(records) >= 10, f"only {len(records)} decisions; no margin"
        accepted = [r for r in records if r["full_step_is_feasible"]]
        assert not accepted, (
            f"{len(accepted)} of {len(records)} blocking searches were entered "
            "for a step the convergence test accepts"
        )

    def test_recorded_alpha_is_the_raw_quotient_for_the_blocking_row(self):
        """The ratio must be the raw quotient, not the doubly-rounded one.

        Recomputed from the inputs the hook recorded, so this asserts the
        documented relation rather than a stored number.
        """
        records = self._decisions()

        checked = 0
        scaled_rows = 0
        distinguishing = 0
        for record in records:
            blocking = record["blocking_row"]
            if blocking < 0:
                continue
            index = record["considered_rows"].index(blocking)
            products = record["row_products"][index]
            b_i = record["row_b"][index]
            raw_step = record["row_raw_step"][index]
            row_scale = max(1.0, abs(b_i), abs(products))
            if row_scale > 1.0:
                scaled_rows += 1
                if (products - b_i) / -raw_step != ((products - b_i) / row_scale) / -(
                    raw_step / row_scale
                ):
                    distinguishing += 1
            assert record["alpha"] == (products - b_i) / -raw_step, (
                f"alpha {record['alpha']!r} is not the raw quotient "
                f"{(products - b_i) / -raw_step!r} for row {blocking}"
            )
            checked += 1

        assert checked >= 10, f"only {checked} blocking decisions; no margin"
        # Without a row whose scale exceeds 1 the two forms agree bitwise and
        # the assertion above is satisfied by any implementation.
        # Sharper than counting rows with scale > 1: require that the two
        # quotient forms actually disagree in floating point on some recorded
        # row, which is the thing the assertion above distinguishes.
        assert distinguishing >= 1, (
            f"scale > 1 on {scaled_rows} blocking rows but the raw and scaled "
            "quotients agree bitwise on all of them; the fixtures no longer "
            "distinguish the two forms"
        )

    def test_recorded_operands_agree_with_an_independent_slack(self):
        """Cross-check the ratio's *operands*, not just the ratio.

        ``products`` and ``raw_step`` are handed to the hook by the loop, so
        the alpha test -- which recomputes its expectation from those same
        recorded operands -- is self-consistent under any mutation of them.
        A slip such as ``products = A @ beta_new`` would give the loop a wrong
        slack, a wrong alpha and a wrong step, and that test would still pass.

        ``row_scaled_slack`` comes from an independent ``_feasibility_slack``
        call on the loop's *current* iterate, so reconstructing the raw slack
        from it and comparing against the recorded operands catches exactly
        that class of slip.
        """
        records = self._decisions(scale=1e6, seeds=range(6))

        checked = 0
        for record in records:
            for products, b_i, scaled_slack, row_scale in zip(
                record["row_products"],
                record["row_b"],
                record["row_scaled_slack"],
                record["row_scale"],
            ):
                # Since #359 the scale is `max(1, |b|, |A_i| @ |beta|)` and is
                # not recoverable from the product, so it is read from the
                # trace.  That still cross-checks the operands: the slack comes
                # from an independent `_feasibility_slack` call and the scale
                # from the loop's own, so a slip that fed one a different
                # iterate breaks the reconstruction.
                reconstructed = scaled_slack * row_scale
                raw_slack = products - b_i
                # (x / s) * s is within an ulp of x; anything larger means the
                # two came from different iterates.
                assert abs(reconstructed - raw_slack) <= 8 * np.finfo(float).eps * max(
                    abs(raw_slack), row_scale
                ), (
                    f"recorded slack {raw_slack!r} disagrees with the "
                    f"independent measurement {reconstructed!r}"
                )
                checked += 1

        assert checked >= 10, f"only {checked} considered rows; no margin"

    def test_the_blocked_row_always_passes_the_scaled_gate(self):
        """The blocking gate must be scaled too, not only the full-step gate.

        A directional derivative that is numerically zero *relative to its row*
        must not make the row a blocking candidate; under the unscaled gate it
        did, and the row then contributed a negative ``alpha``.  The hook
        derives the scale itself, so a loop gating on the raw derivative
        records a ``blocking_row`` outside its own considered set.
        """
        # Needs a row whose derivative is numerically still *relative to its
        # row* while its slack is negative -- only then does the unscaled gate
        # select it, at a hugely negative alpha.  Measured to occur on the
        # ``b = 0`` first-difference shape the monotone spline path uses.
        records = self._decisions(scale=1e6, seeds=range(25), p=6, zero_rhs=True)

        blocked = [r for r in records if r["blocking_row"] >= 0]
        assert len(blocked) >= 10, f"only {len(blocked)} blocking decisions; no margin"
        offenders = [r for r in blocked if not r["blocking_is_considered"]]
        assert not offenders, (
            f"{len(offenders)} of {len(blocked)} decisions blocked on a row the "
            "scaled gate excludes"
        )
        for record in blocked:
            assert record["blocking_scaled_step"] < -1e-12, (
                f"row {record['blocking_row']} was blocked on with scaled "
                f"derivative {record['blocking_scaled_step']!r}"
            )

    def test_the_seam_is_off_by_default_and_inert_when_disabled(self):
        """Default off, and an attached-but-disabled run changes nothing."""
        rng = np.random.default_rng(2)
        p = 5
        M = rng.standard_normal((p, p))
        H = M.T @ M + 0.5 * np.eye(p)
        g = rng.standard_normal(p) * 100.0
        A = np.diff(np.eye(p), axis=0)
        b = rng.standard_normal(p - 1) * 100.0

        default = solve_constrained_qp(H, g, A, b)
        disabled_sink = NullTraceSink()
        disabled = solve_constrained_qp(H, g, A, b, _trace_run=TraceRun("off", sink=disabled_sink))
        enabled_sink = MemoryTraceSink()
        enabled = solve_constrained_qp(H, g, A, b, _trace_run=TraceRun("on", sink=enabled_sink))

        assert not disabled_sink.enabled
        assert enabled_sink.events, "the fixture must actually produce decisions"
        for other in (disabled, enabled):
            np.testing.assert_array_equal(default.beta, other.beta)
            assert default.n_iter == other.n_iter
            assert default.converged == other.converged
            assert default.active_set == other.active_set


class TestProductionShapedConsistency:
    """The floor must clear a *cancelling* ``g``, not just a single matvec.

    Both the original calibration and the unit-condition sweep build
    ``g = H @ x`` -- one matvec of roundoff.  In production
    ``g_vec = XtWz - rhs0 * XtW1 / sum_W`` is a cancelling combination whose
    relative error can sit orders above eps, and ``_null_space_mass`` projects
    the *computed* ``g``, so the measured mass carries ``g``'s own error on top
    of the basis error that ``_consistency_floor`` models.
    """

    @staticmethod
    def _profiled_fit(width, seed):
        """``H = X'WX`` with an exactly collinear column; ``g`` profiled.

        Consistent by construction: ``H v = 0`` implies ``X v = 0``, and the
        profiled ``g`` then satisfies ``g . v = 0`` identically.
        """
        rng = np.random.default_rng(seed)
        n = 4 * width
        X = rng.standard_normal((n, width))
        X[:, -1] = X[:, 0]  # exact null direction e_last - e_0
        W = rng.gamma(2.0, 1.0, n)
        z = X @ rng.standard_normal(width) + 0.1 * rng.standard_normal(n)
        H = X.T @ (W[:, None] * X)
        g = X.T @ (W * z) - ((W * z).sum() / W.sum()) * (X.T @ W)
        return H, g

    @pytest.mark.parametrize("width", [16, 64, 180])
    def test_profiled_rhs_at_production_width_is_not_refused(self, width):
        refused = 0
        checked = 0
        for seed in range(10):
            H, g = self._profiled_fit(width, seed)
            decomposition = decompose_gram(H)
            if decomposition.rank >= decomposition.width:
                continue
            checked += 1
            _, spectral = _null_space_mass(decomposition, g)
            assert _consistency_floor(decomposition) > 100 * spectral, (
                f"floor leaves under 100x over a measured roundoff of {spectral:.3e}"
            )
            try:
                solve_constrained_qp(H, g, np.zeros((0, width)), np.zeros(0))
            except ValueError:
                refused += 1

        assert checked >= 5, f"only {checked} systems reached the gate"
        assert refused == 0, f"{refused}/{checked} consistent profiled fits refused"


class TestRankDeficientKKT:
    """A truncated H can leave a null direction in the KKT system.

    ``np.linalg.solve`` *numerically succeeds* on such a system rather than
    raising, so the ``LinAlgError`` fallback never fires and the step drifts
    along the flat direction.  Admitting rank-deficient H is what routed
    singular systems into that solve: before this branch the pure-H solve
    raised first and the KKT system never saw one.
    """

    def test_binding_constraint_with_rank_one_h_stays_bounded_and_feasible(self):
        """Measured pre-fix: 200 iterations, ``|beta| ~ 4.1e43``, constraint
        violated by 1.0. ``converged`` was already ``False``, so a test that
        only checked the flag would have passed on that answer."""
        H = np.outer([2.0, 3.0, 5.0], [2.0, 3.0, 5.0])  # rank 1
        g = H @ np.array([-3.0, -3.0, -3.0])
        A = np.array([[1.0, 3.0, 2.0]])
        b = np.array([1.0])

        assert decompose_gram(H).rank == 1, "fixture must be rank deficient"

        result = solve_constrained_qp(H, g, A, b)

        # Property 1: the returned point satisfies the constraints.
        assert np.all(A @ result.beta - b >= -1e-9), (
            f"constraint violated by {np.min(A @ result.beta - b):.3e}"
        )
        # Property 2: the magnitude is bounded -- this is what a `converged`
        # check alone would miss.
        assert np.max(np.abs(result.beta)) < 1e3, (
            f"max|beta| = {np.max(np.abs(result.beta)):.3e} has drifted"
        )
        # And it is the optimum: 0.5 s^2 + 30 s at s = v @ beta is minimal at
        # s = -30, giving -450.
        objective = 0.5 * result.beta @ H @ result.beta - g @ result.beta
        np.testing.assert_allclose(objective, -450.0, rtol=1e-9)
        assert result.converged

    def test_the_rank_deficient_branch_is_reachable_from_a_production_fit(self):
        """A retraction, pinned: this branch was described as synthetic-only.

        It is not.  A monotone ``BSplineSmooth`` on a covariate with a wide gap
        leaves whole B-spline basis functions with empty support, so ``XtWX``
        has exactly zero rows and columns -- and with the spline penalty at
        zero, ``S`` adds nothing back.  Every ingredient then lines up:
        ``g_vec`` is exactly ``0.0`` on those coordinates because ``XtWz`` and
        ``XtW1`` both are, the structural null mass is exactly ``0.0`` so the
        consistency gate passes rather than raising, and the constraint rows
        are binding, so the fit routes into ``kkt_may_be_singular = True`` with
        a non-empty active set.  Measured on the fixture below: 4 QP calls, all
        at rank 13 of 19, 6 exactly zero rows, active set 6, ``max|beta| <
        0.42``, worst slack ``-0.0``.

        What this does *not* claim: that the branch is load-bearing here.
        Pinning ``kkt_may_be_singular = False`` returns bitwise identical
        coefficients on this fixture -- ``np.linalg.solve`` has no rank cutoff
        and handles this particular singular saddle.  The branch's necessity is
        pinned by the rank-one fixture above; this one pins only that
        production reaches it, which is what the earlier claim got wrong.
        """
        import pandas as pd

        import superglm.solvers.irls_direct._qp as irls_direct_qp
        from superglm import Constraint, SuperGLM
        from superglm.features.spline import BSplineSmooth

        real_solve = irls_direct_qp.solve_constrained_qp
        observed: list[dict] = []

        def recording_solve(H, g, A, b, **kwargs):
            H_sym = 0.5 * (np.asarray(H, dtype=float) + np.asarray(H, dtype=float).T)
            decomposition = decompose_gram(H_sym)
            zero_rows = np.flatnonzero(np.all(H_sym == 0.0, axis=1))
            result = real_solve(H, g, A, b, **kwargs)
            observed.append(
                {
                    "rank": decomposition.rank,
                    "width": decomposition.width,
                    "zero_rows": zero_rows,
                    "g_on_zero_rows": np.asarray(g, dtype=float)[zero_rows],
                    "structural_mass": _null_space_mass(decomposition, np.asarray(g, float))[0],
                    "n_active": len(result.active_set),
                    "beta": result.beta,
                    "slack": float(np.min(A @ result.beta - b)),
                }
            )
            return result

        # A 0.6-wide gap in x with 16 knots empties the support of six basis
        # functions.  Poisson so the fit takes several IRLS iterations.
        x = np.concatenate([np.linspace(0.0, 0.2, 60), np.linspace(0.8, 1.0, 60)])
        y = np.round(np.exp(0.5 + 2.0 * x)).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            spline_penalty=0.0,
            features={"x": BSplineSmooth(n_knots=16, constraint=Constraint.fit.increasing)},
        )
        try:
            irls_direct_qp.solve_constrained_qp = recording_solve
            model.fit(pd.DataFrame({"x": x}), y)
        finally:
            irls_direct_qp.solve_constrained_qp = real_solve

        assert observed, "the constrained QP never ran"
        singular = [row for row in observed if row["rank"] < row["width"]]
        assert singular, (
            f"no QP solve was rank deficient; ranks {[(r['rank'], r['width']) for r in observed]}"
        )

        for row in singular:
            # The mechanism, not just the outcome: a structurally empty column.
            assert row["zero_rows"].size > 0, "rank deficiency is not structural"
            np.testing.assert_array_equal(row["g_on_zero_rows"], np.zeros(row["zero_rows"].size))
            # ...so the consistency gate sees exactly no structural mass and
            # admits the system instead of raising.
            assert row["structural_mass"] == 0.0
            # ...and the constraints are binding, which is what puts a
            # constraint-tangent direction into the KKT system at all.
            assert row["n_active"] > 0, "no constraint was active"
            # The answer stays usable.
            assert np.all(np.isfinite(row["beta"]))
            assert np.max(np.abs(row["beta"])) < 1e3, (
                f"max|beta| = {np.max(np.abs(row['beta'])):.3e} has drifted"
            )
            assert row["slack"] >= -1e-8, f"constraint violated by {row['slack']:.3e}"

        assert np.all(np.isfinite(model._result.beta))

    def test_full_rank_path_still_uses_the_direct_kkt_solve(self):
        """The rank-aware branch must not touch the full-rank majority."""
        rng = np.random.default_rng(4)
        p = 5
        M = rng.standard_normal((p, p))
        H = M.T @ M + np.eye(p)
        g = rng.standard_normal(p)
        A = np.eye(p)
        b = np.full(p, 0.5)  # binding, so the KKT branch is exercised

        decomposition = decompose_gram(H)
        assert decomposition.rank == decomposition.width, "fixture must be full rank"

        result = solve_constrained_qp(H, g, A, b)

        assert result.converged
        assert np.all(A @ result.beta - b >= -1e-10)


class TestStationarityIsRealNotATruncationArtifact:
    """``||step|| < tol`` means stationarity even when ``step`` comes from ``lstsq``.

    The loop terminates on a small step and then reports the KKT certificate.
    That inference is immediate for ``np.linalg.solve``, which either returns
    *the* solution or raises; it is not immediate for
    ``_solve_saddle_least_squares``, whose minimum-norm answer is small exactly
    when ``lstsq`` discards a direction the right-hand side needed.  Every early
    return on a rank-deficient ``H`` with a non-empty active set takes that
    path, so the distinction covers the whole rank-deficient population rather
    than a corner of it.

    The saddle system is nonetheless always consistent, for a structural reason
    recorded beside the early return: for PSD ``H = L L^T`` the range of
    ``P H Q`` sits inside the range of ``P H P``, so a right-hand side whose
    first block lies in ``range(H)`` and whose second lies in ``range(A_eq)``
    is always reachable.  These tests pin both halves -- the property, and the
    hypothesis it needs -- so that the argument beside the code cannot go stale
    silently.
    """

    @staticmethod
    def _kkt_violation(H, g, A, result, tol=1e-12):
        """Largest KKT violation of ``result``, derived from scratch.

        Returns ``(stationarity, dual, primal)`` as scale-free quantities.
        Nothing here reuses the solver's own arrays or predicates: the point of
        the test is to witness the certificate independently, and a check fed
        the loop's own arithmetic would agree with it by construction.
        """
        beta = result.beta
        gradient = H @ beta - g
        scale = max(np.linalg.norm(H @ beta), np.linalg.norm(g))
        if not result.active_set:
            # No active constraints: stationarity is the bare gradient.
            outside = np.linalg.norm(gradient)
            dual = 0.0
        else:
            A_eq = A[result.active_set]
            # Stationarity asks that the gradient lie in range(A_eq^T).  Its
            # component outside that range is what the projection at the drop
            # test silently discards, so measure it rather than the projection.
            multipliers = np.linalg.lstsq(A_eq.T, gradient, rcond=None)[0]
            outside = np.linalg.norm(A_eq.T @ multipliers - gradient)
            dual = float(-np.min(multipliers)) / max(np.linalg.norm(multipliers), 1.0)
        # A gradient that is itself negligible is stationary with zero
        # multipliers whatever its direction does, so normalise by the scale it
        # came from and not by the cancelled gradient.
        stationarity = outside / scale if scale > 0.0 else 0.0
        primal = float(-np.min(_feasibility_slack(A, beta, np.zeros(A.shape[0]))))
        return stationarity, dual, primal

    def test_a_converged_result_satisfies_the_kkt_conditions(self):
        """``converged=True`` is checked from outside, over a population.

        The non-tautological halves are stationarity and dual feasibility: the
        loop asserts both and this re-derives them from ``H``, ``g`` and the
        returned active set.  Primal feasibility is *not* asserted here, since
        ``converged`` is defined through the same predicate and re-testing it
        would prove nothing -- ``test_an_infeasible_returned_point_is_never_
        reported_converged`` carries that direction.
        """
        rng = np.random.default_rng(20260730)
        certified = 0
        rank_deficient = 0
        for _ in range(300):
            p = int(rng.integers(3, 10))
            rank = int(rng.integers(1, p))
            basis = np.linalg.qr(rng.standard_normal((p, p)))[0]
            spectrum = np.zeros(p)
            spectrum[:rank] = 10.0 ** rng.uniform(-2, 2, rank)
            H = basis @ np.diag(spectrum) @ basis.T
            H = 0.5 * (H + H.T)
            g = H @ rng.standard_normal(p)  # in range(H) by construction
            A = np.diff(np.eye(p), axis=0) if rng.random() < 0.5 else np.eye(p)
            b = np.zeros(A.shape[0])

            try:
                result = solve_constrained_qp(H, g, A, b)
            except ValueError:
                continue
            # Do not skip KKT checks when rank == p, so a rank-inflating solver still fails.
            rank_deficient += result.rank < p
            if not result.converged:
                continue
            certified += result.rank < p
            stationarity, dual, _ = self._kkt_violation(H, g, A, result)
            assert stationarity < 1e-8, (
                f"converged=True on a point whose gradient is {stationarity:.3e} "
                f"outside range(A_eq^T) -- the small step was a truncation "
                f"artifact, not stationarity (active set {result.active_set})"
            )
            assert dual < 1e-6, f"converged=True with a negative multiplier: {dual:.3e}"

        # Liveness: the sweep must actually reach the path under test, or the
        # assertions above are vacuous.
        assert rank_deficient >= 150, f"only {rank_deficient} rank-deficient cases"
        assert certified >= 80, f"only {certified} converged solves to check"

    def test_the_saddle_system_is_consistent_whenever_g_is_in_range_h(self):
        """The structural claim, brute-forced away from the loop.

        ``lstsq`` on the assembled saddle leaves a rounding-level residual for
        every PSD ``H``, whatever its rank, provided the first block lies in
        ``range(H)``.  That is what licenses reading a small minimum-norm step
        as stationarity.
        """
        rng = np.random.default_rng(4242)
        worst = 0.0
        truncated = 0
        deficient_and_truncated = 0
        for _ in range(400):
            p = int(rng.integers(2, 8))
            rank = int(rng.integers(1, p + 1))
            factor = rng.standard_normal((p, rank))
            H = factor @ factor.T  # PSD, rank <= rank
            n_eq = int(rng.integers(1, p + 2))
            A_eq = rng.standard_normal((n_eq, p))
            if rng.random() < 0.5:  # linearly dependent active rows
                k = int(rng.integers(0, n_eq))
                A_eq[k] = A_eq[(k + 1) % n_eq] * float(rng.choice([-1.0, 2.0]))
            beta = rng.standard_normal(p)
            g = H @ rng.standard_normal(p)

            KKT = np.zeros((p + n_eq, p + n_eq))
            KKT[:p, :p] = H
            KKT[:p, p:] = -A_eq.T
            KKT[p:, :p] = A_eq
            rhs = np.concatenate([g - H @ beta, -(A_eq @ beta)])  # b_eq = 0

            sol, _, retained, _ = np.linalg.lstsq(KKT, rhs, rcond=None)
            was_truncated = int(retained < p + n_eq)
            truncated += was_truncated
            deficient_and_truncated += was_truncated * int(rank < p)
            residual = np.linalg.norm(KKT @ sol - rhs)
            scale = np.linalg.norm(KKT) * np.linalg.norm(sol) + np.linalg.norm(rhs)
            worst = max(worst, residual / scale if scale > 0 else 0.0)

        # Liveness, twice.  ``lstsq`` must really be truncating, otherwise
        # consistency is trivial; and the truncation must reach the population
        # the argument is about -- a rank-deficient ``H``, not merely a
        # rank-deficient ``A_eq``, which truncates for its own reason and would
        # keep the first assertion alive on a full-rank sweep.
        assert truncated >= 100, f"only {truncated} of 400 saddles were truncated"
        assert deficient_and_truncated >= 50, (
            f"only {deficient_and_truncated} truncated saddles had a rank-deficient H"
        )
        assert worst < 1e-12, f"worst relative saddle residual {worst:.3e}"

    def test_a_g_outside_range_h_would_make_the_saddle_inconsistent(self):
        """The contrast, so the test above is not passing for a trivial reason.

        This is the case the consistency gate above the loop refuses outright.
        If that gate ever stopped refusing it, the saddle system would become
        inconsistent, ``lstsq`` would truncate a needed direction, and a small
        step would no longer mean stationarity.
        """
        H = np.diag([1.0, 0.0])  # range(H) = span(e0)
        A_eq = np.array([[1.0, 0.0]])
        beta = np.zeros(2)
        g = np.array([0.0, 1.0])  # entirely outside range(H)

        KKT = np.zeros((3, 3))
        KKT[:2, :2] = H
        KKT[:2, 2:] = -A_eq.T
        KKT[2:, :2] = A_eq
        rhs = np.concatenate([g - H @ beta, -(A_eq @ beta)])

        sol = np.linalg.lstsq(KKT, rhs, rcond=None)[0]
        residual = np.linalg.norm(KKT @ sol - rhs)
        scale = np.linalg.norm(KKT) * np.linalg.norm(sol) + np.linalg.norm(rhs)
        assert residual / scale > 0.1, "fixture no longer exercises an inconsistent saddle"

        # And the solver refuses it rather than returning the artifact.
        with pytest.raises(ValueError, match="component in null"):
            solve_constrained_qp(H, g, np.array([[1.0, 0.0]]), np.zeros(1))


class TestInfeasibleEarlyReturnIsProjected:
    """A return-side projection repairs feasibility, then requires a new certificate."""

    @staticmethod
    def _exhaust_initial_projection(monkeypatch):
        calls = []
        original = _project_feasible

        def project(beta, A, b, tol, **kwargs):
            calls.append(beta.copy())
            if len(calls) == 1:
                # A zero initial sweep budget leaves the unconstrained point.
                # This directly exercises the same boundary as budget exhaustion,
                # without counting a changing population of LAPACK roundoff.
                return beta.copy()
            return original(beta, A, b, tol, **kwargs)

        monkeypatch.setattr("superglm.solvers.constrained_qp._project_feasible", project)
        H = np.array([[2.0, 1.0], [1.0, 2.0]])
        g = np.array([-1.0, 1.0])
        result = solve_constrained_qp(H, g, np.eye(2), np.zeros(2))
        return result, calls, H, g

    def test_an_infeasible_early_return_is_repaired_where_the_projection_reaches(self, monkeypatch):
        result, calls, _, _ = self._exhaust_initial_projection(monkeypatch)
        assert len(calls) == 2
        assert np.min(calls[-1]) < -0.5
        assert np.all(result.beta >= 0.0)
        np.testing.assert_allclose(result.beta, [0.0, 1.0], rtol=16 * np.finfo(float).eps)

    def test_a_repaired_point_requires_stationarity_before_success(self, monkeypatch):
        result, calls, H, g = self._exhaust_initial_projection(monkeypatch)
        assert len(calls) == 2
        assert np.all(result.beta >= 0.0)
        # Euclidean projection gives (0,1), whereas this coupled QP's optimum
        # is (0,1/2). A feasible point alone is therefore a false certificate.
        optimum = np.array([0.0, 0.5])
        gap = 0.5 * result.beta @ H @ result.beta - g @ result.beta
        gap -= 0.5 * optimum @ H @ optimum - g @ optimum
        assert gap > 0.2
        assert not result.converged

    def test_return_projection_only_receives_an_infeasible_point(self, monkeypatch):
        calls = []
        original = _project_feasible

        def recording(beta, A, b, tol, **kwargs):
            calls.append(_is_feasible(A, beta, b, tol))
            return original(beta, A, b, tol, **kwargs)

        monkeypatch.setattr("superglm.solvers.constrained_qp._project_feasible", recording)
        rng = np.random.default_rng(11)
        converged_solves = 0
        for _ in range(120):
            p = int(rng.integers(2, 9))
            M = rng.standard_normal((p, p))
            H = M.T @ M + (0.1 + rng.random()) * np.eye(p)
            g = rng.standard_normal(p) * float(rng.choice([1.0, 1e2, 1e4]))
            A = np.diff(np.eye(p), axis=0) if rng.random() < 0.5 else np.eye(p)
            b = np.zeros(A.shape[0])
            calls.clear()
            result = solve_constrained_qp(H, g, A, b)
            assert not any(calls[1:]), "return-side projection received a feasible point"
            if result.converged:
                converged_solves += 1
                assert _is_feasible(A, result.beta, b, 1e-12)
        assert converged_solves >= 60


class TestKKTEquilibration:
    """``lstsq``'s cutoff is relative to the matrix it is handed.

    Routing rank-deficient systems to ``lstsq`` fixed the drift above, but on
    the *unscaled* saddle matrix the cutoff measures the constraint block
    against the norm of ``H``.  When ``H`` dwarfs the constraint rows every
    constraint direction reads as noise and is discarded, and the answer
    ignores the constraints.  The matrix is nonsingular in these cases; only
    the tolerance was wrong.
    """

    def test_dominant_hessian_does_not_discard_the_constraint_block(self):
        """Measured pre-fix: ``beta = (-1, 0.5)``, violating ``A @ beta >= 0``
        by ``0.5``, from KKT singular values ``[1e16, 1, 1]`` against an
        ``rcond=None`` cutoff of ``3 * eps * 1e16 = 6.66`` -- both unit values
        truncated, rank 1 of 3 retained.  The feasible optimum attains the same
        objective, so the wrong answer was not even cheaper."""
        H = np.diag([1e16, 0.0])
        g = np.array([-1e16, 0.0])
        A = np.array([[1.0, 1.0]])
        b = np.array([0.0])

        assert decompose_gram(H).rank == 1, "fixture must take the lstsq branch"

        result = solve_constrained_qp(H, g, A, b)

        assert np.all(A @ result.beta - b >= -1e-9), (
            f"constraint violated by {np.min(A @ result.beta - b):.3e}"
        )
        objective = 0.5 * result.beta @ H @ result.beta - g @ result.beta
        np.testing.assert_allclose(objective, -5e15, rtol=1e-12)
        np.testing.assert_allclose(result.beta, [-1.0, 1.0], rtol=1e-9)
        # ``converged`` is unchanged in meaning and now reports True on its own
        # terms: the loop reached its termination test and the point it
        # returned is feasible, which is the whole certificate.  Pre-fix it was
        # False *because* the point was infeasible.
        assert result.converged

    @pytest.mark.parametrize("exponent", [-20, -16, -12, -8, -4, 0, 4, 8, 12, 16, 20])
    def test_feasibility_survives_hessian_constraint_scale_mismatch(self, exponent):
        """One passing example is not evidence that a scaling is right.

        Pre-fix this is feasible up to ``1e12`` and infeasible by ``0.5`` at
        ``1e16`` and ``1e20``; the cutoff crosses the constraint rows somewhere
        in between.  Post-fix every scale returns the exact optimum
        ``(-1, 1) * 1`` with the objective ``-0.5 * scale``.
        """
        scale = 10.0**exponent
        H = np.diag([scale, 0.0])
        g = np.array([-scale, 0.0])
        A = np.array([[1.0, 1.0]])
        b = np.array([0.0])

        assert decompose_gram(H).rank == 1, "fixture must take the lstsq branch"

        result = solve_constrained_qp(H, g, A, b)

        slack = float((A @ result.beta - b)[0])
        assert slack >= -1e-9, f"infeasible by {slack:.3e} at scale {scale:.0e}"
        # Below about eps, H rounds away in a saddle matrix beside A; the dual method
        # avoids forming a saddle matrix, so every scale reaches the optimum.
        objective = 0.5 * result.beta @ H @ result.beta - g @ result.beta
        np.testing.assert_allclose(objective, -0.5 * scale, rtol=1e-12)

    def test_retained_in_band_direction_is_not_truncated_by_the_kkt_solve(self):
        """The rank policy retains eigenvalues down to ``max(gram_rcond, n eps)
        * lambda_max``, which version 3 made ``n * eps * lambda_max`` (issue
        #356, where it was ``eps * lambda_max``);
        ``lstsq(rcond=None)`` drops singular values below
        ``max(M, N) * eps * sigma_max``.  The two are now the same SHAPE and
        still not the same number -- they are taken on different matrices, the
        Gram here and the KKT system there, so the band below is narrower than
        it was but has not closed.  A direction in between is retained by
        the policy -- ``decomposition.solve`` uses it -- but discarded by the
        KKT solve, so the two solves inside one function disagree about what
        the retained subspace is.

        This is only reachable when the active rows leave the direction free:
        an in-band direction that an active constraint *pins* keeps a KKT
        singular value of order that constraint row's norm, not of order its
        ``H`` eigenvalue, so it never approaches either cutoff.  Here
        ``A_eq = [[1, 0, 0]]`` leaves ``e2`` free and ``H[1, 1] = eps`` puts it
        squarely in the band.

        Asserted on the saddle solve rather than end to end because
        ``decomposition.solve`` plus the feasibility projection happen to
        resolve ``e2`` before the loop's first KKT step in every end-to-end
        fixture tried, which would make an outer assertion pass against the
        unequilibrated solve too.

        Measured: unequilibrated, the KKT singular ratios are
        ``[1, 0.38, 1.4e-16, 0]`` against a cutoff of ``4 * eps = 8.9e-16``, so
        the direction is dropped and the step along ``e2`` is exactly ``0``.
        An explicit ``rcond=gram_rcond`` does *not* rescue it -- ``1.4e-16`` is
        below ``eps`` too -- but equilibration lifts the ratio to ``0.38``.
        """
        eps = np.finfo(float).eps
        target = -1.0e3
        H = np.diag([1.0, eps, 0.0])
        g = np.array([-1.0, eps * target, 0.0])
        A_eq = np.array([[1.0, 0.0, 0.0]])

        decomposition = decompose_gram(H)
        assert decomposition.rank == 2, "fixture must take the lstsq branch"
        # The policy itself uses the in-band direction, so the KKT solve must.
        np.testing.assert_allclose(decomposition.solve(g), [-1.0, target, 0.0], rtol=1e-9)

        KKT = np.zeros((4, 4))
        KKT[:3, :3] = H
        KKT[:3, 3:] = -A_eq.T
        KKT[3:, :3] = A_eq
        rhs = np.concatenate([g, [0.0]])

        solution = _solve_saddle_least_squares(KKT, rhs)

        np.testing.assert_allclose(solution[1], target, rtol=1e-9)

    def test_equilibration_is_bitwise_inert_on_an_already_balanced_saddle(self):
        """The scaling must not perturb systems that did not need it: every row
        inf-norm is 1 here, so the scale is exactly 1.0 and each multiply is
        exact.  This is what keeps the change confined to badly scaled saddles
        rather than spreading last-bit drift across the rank-deficient path."""
        KKT = np.array(
            [[1.0, 1.0, -1.0], [1.0, 1.0, -0.0], [1.0, 0.0, 0.0]],
        )
        rhs = np.array([0.25, -0.5, 0.125])
        assert np.all(np.abs(KKT).max(axis=1) == 1.0), "fixture must be balanced"

        equilibrated = _solve_saddle_least_squares(KKT, rhs)
        plain = np.linalg.lstsq(KKT, rhs, rcond=None)[0]

        assert equilibrated.tobytes() == plain.tobytes()

    def test_degenerate_blocks_do_not_produce_non_finite_scales(self):
        """A structurally empty row has inf-norm 0 and must not be divided by.

        It keeps scale ``1.0`` rather than being clamped to ``tiny``, which
        would manufacture a ``6.7e153`` scale for a row carrying no
        information.  A denormal row is a real row and *is* normalized.
        """
        empty = np.zeros((3, 3))
        empty[0, 0] = 1.0
        assert _solve_saddle_least_squares(empty, np.array([1.0, 0.0, 0.0])).tolist() == [
            1.0,
            0.0,
            0.0,
        ]

        for H, g, A, b in [
            (np.zeros((2, 2)), np.zeros(2), np.array([[1.0, 1.0]]), np.array([1.0])),
            (
                np.diag([1e-300, 0.0]),
                np.array([-1e-300, 0.0]),
                np.array([[1.0, 1.0]]),
                np.array([0.0]),
            ),
            (np.diag([1.0, 0.0]), np.array([-1.0, 0.0]), np.array([[1e18, 1e18]]), np.array([0.0])),
        ]:
            result = solve_constrained_qp(H, g, A, b)
            assert np.all(np.isfinite(result.beta)), f"non-finite beta for {np.diag(H)}"

    def test_equilibrated_entries_are_bounded_by_one(self):
        """The no-overflow argument, exercised rather than asserted in prose:
        ``|K[i, j]| <= min(m_i, m_j) <= sqrt(m_i * m_j)``, so every scaled entry
        is at most 1 whatever the dynamic range of the input.

        The bound is exact in real arithmetic; the two multiplies that apply it
        round, so the test allows a few ulps.  What matters for overflow is the
        magnitude, not the last bit -- the measured worst case is 1 + 2 ulp.
        """
        rng = np.random.default_rng(3)
        worst = 0.0
        for _ in range(200):
            n = int(rng.integers(2, 9))
            raw = rng.standard_normal((n, n)) * 10.0 ** rng.uniform(-200, 200, (n, 1))
            raw = np.where(rng.random((n, n)) < 0.3, 0.0, raw)
            # |K| symmetric, as the saddle assembly guarantees.
            saddle = np.triu(np.abs(raw)) - np.triu(np.abs(raw), 1).T
            row_norm = np.abs(saddle).max(axis=1)
            nonzero = row_norm > 0.0
            scale = np.where(nonzero, 1.0 / np.sqrt(np.where(nonzero, row_norm, 1.0)), 1.0)
            scaled = saddle * scale[:, None] * scale[None, :]
            assert np.all(np.isfinite(scaled))
            worst = max(worst, float(np.abs(scaled).max()))
        assert worst <= 1.0 + 8.0 * np.finfo(float).eps, f"scaled entry reached {worst}"


class TestRankGateSeesCollinearityNotScale:
    """The gate keys off the *equilibrated* rank, so scale never reaches it.

    ``decompose_gram`` divides by ``sqrt(diag(H))`` before deciding rank, so
    ``H = diag(1, 1e-20)`` equilibrates to the identity and is reported full
    rank.  That is a real property of the rank policy, not a bug in it -- but
    it means a sweep that plants its small eigenvalue diagonally never leaves
    the ``np.linalg.solve`` side of the gate, whatever it scores.
    """

    @pytest.mark.parametrize("delta", [1e-20, 1e-18, 1e-16, 2.220446049250313e-16, 1e-12, 1e-8])
    @pytest.mark.parametrize("width", [2, 6, 12])
    def test_a_diagonally_planted_eigenvalue_never_drops_the_rank(self, delta, width):
        H = np.diag([1.0] * (width - 1) + [delta])

        decomposition = decompose_gram(H)

        assert decomposition.rank == decomposition.width, (
            f"raw condition {1.0 / delta:.1e} dropped the rank; the gate's "
            "scale-blindness no longer holds and the rationale beside it is stale"
        )

    def test_the_same_eigenvalue_planted_after_equilibration_reaches_the_gate(self):
        """The contrast that makes the point above a property rather than an
        accident: identical raw conditioning, opposite gate decision.

        **THIS ASSERTION USED TO PASS BY LUCK, AND VERSION 3 IS WHAT MAKES IT
        A PROPERTY -- ISSUE #356.**  The planted eigenvalue equilibrates into
        pure round-off, and under version 2 the cut sat at ``eps * lambda_max``,
        which is BENEATH the eigensolver's own ``n eps lambda_max`` error bar.
        The residue landed either side of that cut depending on the machine --
        measured over 7 ``OPENBLAS_CORETYPE`` microkernels at ``0.10x to 1.47x``
        of it -- and ``np.maximum(w, 0.0)`` then dropped it only when round-off
        happened to come out NEGATIVE.  So the rank here was decided by a sign
        that is not data: 5 on six kernels and 6 on SKYLAKEX under numpy 2.5.2,
        and the mirror image under 2.4.2.

        With the cut floored at the bar, the residue is inside it on every
        configuration, so the drop is now a function of the data and this reads
        5 everywhere.

        **Two sweeps measure that residue and only one of them is the
        portability margin.**  Over 7 microkernels x both numpy generations it
        runs ``0.017x to 0.245x`` of the bar, i.e. 4.1x of clearance.  Over 7
        microkernels x {this matrix, this matrix with the residue reflected
        through its own eigenvector} it runs ``0.017x to 0.488x`` -- **2.05x**
        -- which is the figure ``rank.py``'s ``_eigensolver_relative_bar``
        records, and it is the one to quote: that module chose reflection
        precisely because it is the conservative stand-in for a BLAS this
        machine cannot run, where a numpy generation is not.  Quote 2.05x.
        """
        rng = np.random.default_rng(11)
        width = 6
        basis = np.linalg.qr(rng.standard_normal((width, width)))[0]
        equilibrated = basis @ np.diag([1.0] * (width - 1) + [1e-20]) @ basis.T
        scale = np.sqrt(np.diag(equilibrated))
        correlation = equilibrated / np.outer(scale, scale)
        H = 0.5 * (correlation + correlation.T)

        # ``eigh`` and NOT ``eigvalsh``: the with-vectors driver is the one
        # ``decompose_gram`` runs, the two are different LAPACK paths, and they
        # do not agree here.  Over the sweep ``eigvalsh`` reaches -7.252e-16 on
        # SANDYBRIDGE where ``eigh`` peaks at +5.504e-16, so a precondition
        # written on the wrong one would be describing a spectrum the gate
        # never sees.
        eigenvalues, _ = np.linalg.eigh(H)
        eigensolver_bar = width * np.finfo(np.float64).eps * float(np.max(np.abs(eigenvalues)))

        diagonal = np.diag([1.0] * (width - 1) + [1e-20])
        diagonal_scale = np.sqrt(np.diag(diagonal))
        diagonal_correlation = diagonal / np.outer(diagonal_scale, diagonal_scale)

        # PRECONDITIONS.  Neither of these is the assertion -- they establish
        # that the fixture still shows the gate what the contrast requires,
        # which is a clean 1.0 on one side and something under the
        # eigensolver's own resolution on the other.
        assert np.linalg.eigvalsh(diagonal_correlation).min() == pytest.approx(1.0, abs=1e-12), (
            "the diagonal plant no longer equilibrates to the identity, so the "
            "contrast this test draws has lost one of its two sides"
        )
        assert abs(float(eigenvalues.min())) < eigensolver_bar, (
            "the planted direction is no longer inside the eigensolver's "
            f"resolution: |{eigenvalues.min():.6e}| against a bar of "
            f"{eigensolver_bar:.6e}, so the gate is now being shown something "
            "it can resolve and the contrast no longer holds"
        )

        # THE ASSERTION, AND IT GOES THROUGH THE GATE.  An earlier revision of
        # this test stopped at the two preconditions above, which was a
        # mistake worth naming: they are arithmetic on arrays the test builds
        # itself, so ``decompose_gram`` was never called at all.  Under that
        # revision, deleting the rank truncation outright -- forcing
        # ``retained_mask`` all-True, a gate that can never drop a direction --
        # left this whole class green, and so did replacing ``decompose_gram``
        # with an unconditional ``raise``.  The old ``rank < width`` caught
        # both.  Removing a coin-flip assertion is right; removing the call is
        # not.
        #
        # ``needs_factor_certification`` is asserted BESIDE the rank, not
        # instead of it, and it is the module's OWN answer to this ambiguity --
        # its docstring is about normal equations that "retain a different
        # direction while reporting the same rank", which is this fixture.  The
        # diagonal plant declines to certify on all 14 configurations, and that
        # pair is the contrast this class is named for.
        #
        # **SUPERSEDED, VERSION 2:** the reason for reaching for certification
        # was that it "holds on BOTH sides of the rank flip -- the collinear
        # plant certifies on all 14 while its rank reads 5 on six kernels and 6
        # on SKYLAKEX".  Under version 3 there is no rank flip to hold on both
        # sides of; the rank reads 5 everywhere, which is what the paragraph
        # below the assertions records.
        #
        # **And on this fixture the certification assertion is now IMPLIED by
        # the rank one, so it is documentation rather than an independent
        # observation.**  All six columns are active and ``psd_semantics`` is
        # True here, so ``rank < 6`` forces ``resolution_limited`` through its
        # first clause, and ``_certification_required`` then returns True on
        # ``rank < width and resolution_limited``.  It cannot fail unless the
        # rank assertion already has.  Kept because it names the contrast in
        # the module's own vocabulary, not because it adds coverage.
        #
        # **AND ITS TEETH ARE STATED RATHER THAN ASSUMED.**  Mutation-checked:
        # replacing ``decompose_gram`` with a ``raise`` reds this, which is
        # what the revision that stopped at the preconditions failed to do.
        # Forcing ``retained_mask`` all-True -- a gate that never truncates --
        # does not red the certification assertion either, which is why the
        # rank assertion below is kept rather than replaced by it.
        #
        # **THAT GAP CLOSED WITH POLICY VERSION 3, AND THE RANK IS ASSERTED
        # AGAIN BECAUSE OF IT.**  The paragraph above was written against
        # version 2, where the gate dropped a direction only when
        # ``eigenvalue <= gram_rcond * max`` with ``gram_rcond = eps`` -- so
        # everything it could drop lay beneath the eigensolver's own
        # ``n eps max`` bar, no fixture could make truncation fire against a
        # RESOLVED eigenvalue, and the rank was round-off on every input.
        # Version 3 floors the cut AT that bar, so truncation now fires exactly
        # where the arithmetic can tell, and ``rank < width`` is a property of
        # the fixture rather than of the machine: measured 5 on all 7
        # microkernels under both numpy generations.  It is asserted first
        # because it is the one that catches the never-truncate mutation, which
        # certification alone does not.
        collinear = decompose_gram(H)
        assert collinear.rank < collinear.width, (
            f"the equilibrated plant was retained (rank {collinear.rank} of "
            f"{collinear.width}); under version 3 the residue sits at 0.017x to "
            "0.488x of the eigensolver bar on the conservative sweep, so dropping "
            "it is a property here"
        )
        assert needs_factor_certification(collinear), (
            "the equilibrated plant no longer reaches the certification band, "
            f"so the Gram route now believes it resolved this direction (rank "
            f"{collinear.rank} of {collinear.width})"
        )
        assert not needs_factor_certification(decompose_gram(diagonal_correlation)), (
            "the diagonal plant now demands certification, so the gate is "
            "seeing scale where the class docstring says it sees nothing"
        )


class TestIntegerHessian:
    """``H + H.T`` evaluates in the input dtype, so an integer H can wrap."""

    def test_large_integer_hessian_does_not_overflow(self):
        """``[[2**62]]`` as int64 sums to a negative number, and the PSD guard
        then rejects a valid one-dimensional problem."""
        H = np.array([[2**62]])
        assert (H + H.T)[0, 0] < 0, "fixture no longer demonstrates the wrap"
        g = np.array([1.0])

        result = solve_constrained_qp(H, g, np.zeros((0, 1)), np.zeros(0))

        np.testing.assert_allclose(result.beta, [1.0 / 2**62], rtol=1e-12)
        assert result.converged

    def test_integer_hessian_matches_its_float_cast(self):
        H = np.array([[4, 1], [1, 3]])
        g = np.array([1.0, 2.0])

        integer_result = solve_constrained_qp(H, g, np.zeros((0, 2)), np.zeros(0))
        float_result = solve_constrained_qp(H.astype(float), g, np.zeros((0, 2)), np.zeros(0))

        np.testing.assert_array_equal(integer_result.beta, float_result.beta)


class TestLargeFiniteHessian:
    """The float cast fixed integer wrap; the sum still overflows in floats."""

    def test_large_finite_hessian_is_solved_rather_than_refused(self):
        """``[[1e308]] + [[1e308]].T`` is ``inf``, so the PSD guard refused a
        matrix that ``master``'s ``np.linalg.solve(H, g)`` answered exactly."""
        H = np.array([[1e308]])
        with np.errstate(over="ignore"):
            assert not np.isfinite(H + H.T).all(), "fixture no longer overflows"
        g = np.array([1.0])

        result = solve_constrained_qp(H, g, np.zeros((0, 1)), np.zeros(0))

        np.testing.assert_array_equal(result.beta, [1e-308])
        assert result.converged

    def test_large_finite_hessian_solves_the_constrained_problem(self):
        """The KKT blocks carry ``H_sym`` too, so the active-set path has to
        survive the same magnitude, not just the early unconstrained return."""
        H = np.diag([1e308, 1e308])
        g = np.array([-1e308, 1e308])
        A = np.eye(2)
        b = np.zeros(2)

        result = solve_constrained_qp(H, g, A, b)

        assert np.all(np.isfinite(result.beta))
        # Unconstrained optimum is ``g / diag(H) = (-1, 1)``; clipping the
        # violated first row to its bound gives ``(0, 1)``.
        np.testing.assert_allclose(result.beta, [0.0, 1.0], atol=1e-12, rtol=1e-12)
        assert _is_feasible(A, result.beta, b, 1e-12)
        assert result.converged

    def test_a_dense_hessian_past_the_overflow_bound_matches_the_scaled_problem(self):
        """Scaling ``H`` and ``g`` by a common constant leaves the optimum
        fixed, so the overflow regime has a reference answer to be checked
        against -- on a dense ``H`` with a binding active set, not the diagonal
        one-liner above.  Pre-fix the scaled solve returns all zeros: the
        symmetrization saturates to ``inf`` and equilibration turns that into
        ``nan``."""
        rng = np.random.default_rng(21)
        factor = rng.standard_normal((4, 4))
        H = factor.T @ factor + np.eye(4)
        H *= 1.5 / np.abs(H).max()
        g = rng.standard_normal(4)
        A = np.eye(4)
        b = np.zeros(4)

        reference = solve_constrained_qp(H, g, A, b)
        assert reference.active_set, "fixture must bind a constraint"

        # ``H`` and ``g`` are scaled by *different* powers of two, so ``H``
        # crosses the bound while ``H_sym @ beta`` stays representable.  That
        # matvec overflows for a dense ``H`` at this magnitude with an O(1)
        # ``beta``, which is a separate exposure this fix does not address.
        # ``b = 0`` makes the feasible cone scale-invariant, so the optimum
        # moves by exactly ``g_scale / H_scale``.
        h_scale, g_scale = 2.0**1023, 2.0**1000
        scaled_H = H * h_scale
        assert np.abs(scaled_H).max() > np.finfo(float).max / 2.0, "fixture is inside the bound"
        with np.errstate(over="ignore"):
            assert not np.isfinite(scaled_H + scaled_H.T).all(), "fixture no longer overflows"

        scaled = solve_constrained_qp(scaled_H, g * g_scale, A, b)

        assert np.all(np.isfinite(scaled.beta))
        np.testing.assert_allclose(
            scaled.beta * (h_scale / g_scale), reference.beta, rtol=1e-9, atol=1e-10
        )
        assert scaled.active_set == reference.active_set
        assert scaled.converged == reference.converged


class TestFaceMinimumAboveTheStepGate:
    """A face minimizer whose next step is rounding, not zero, is still certified.

    After a full step the iterate minimizes the QP on its active face, so in
    exact arithmetic the next step is zero.  In floating point it is the saddle
    solve's rounding, about ``u`` times the KKT system's condition number,
    which a Hessian with widely spread curvature (thin random-effect levels at
    a small penalty) lifts above the ``tol`` step gate.  The loop used to step
    along that rounding until ``max_iter`` and report no certificate, and each
    IRLS iteration of a monotone fit with random effects then lacked one.
    """

    @staticmethod
    def _ill_scaled_problem(seed: int, spread: float, p: int = 60, k: int = 8):
        """``H = R C R`` with ``C`` well conditioned and ``R`` spread over ``spread``.

        The unconstrained optimum decreases across the first ``k + 1``
        coordinates, so the ``k`` increasing rows bind.
        """
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(p, p)))
        eig = np.exp(rng.uniform(0.0, np.log(10.0), p))
        C = (q * eig) @ q.T
        d = np.sqrt(C.diagonal())
        C = C / np.outer(d, d)
        root = np.sqrt(np.exp(rng.uniform(-np.log(spread) / 2, np.log(spread) / 2, p)))
        target = rng.normal(size=p)
        target[: k + 1] = np.linspace(1.0, -1.0, k + 1)
        A = np.zeros((k, p))
        A[np.arange(k), np.arange(k)] = -1.0
        A[np.arange(k), np.arange(k) + 1] = 1.0
        return C, root, target, A

    @pytest.mark.parametrize(("seed", "spread"), [(33, 1e6), (20, 1e10)])
    def test_a_widely_scaled_face_minimum_is_certified_at_the_optimum(self, seed, spread):
        """Certified, within the certificate's tolerance of the Lagrangian dual's (NNLS) point.

        Both are compared in ``gamma = root * beta``, where the Hessian is
        ``C`` (condition below 10) and the oracle is accurate. The certificate
        admits a stationarity residual of ``tol`` times each coefficient's
        absolute terms, which ``C``'s least eigenvalue bounds in coefficient
        error, plus a rounding model of ``p u`` times ``C``'s condition with a
        safety factor. An outcome check only: which faces the loop visits, and
        whether a face minimum on the way carries a negative multiplier (#472,
        seed 20 on one BLAS), depend on the saddle solve's rounding, so the
        forced tests in ``TestFaceRelease`` carry the mutation checks.
        """
        C, root, target, A = self._ill_scaled_problem(seed=seed, spread=spread)
        H = C * np.outer(root, root)
        g = H @ target
        b = np.zeros(A.shape[0])

        result = solve_constrained_qp(H, g, A, b)
        assert result.converged
        gamma, lam = TestDegenerateVertex._dual_oracle(C, g / root, A / root)
        terms = np.abs(C) @ np.abs(gamma) + np.abs(g / root) + np.abs(A / root).T @ lam
        unit = np.finfo(np.float64).eps / 2
        rounding = 64 * len(g) * unit * np.linalg.cond(C) * np.max(np.abs(gamma))
        bound = 2 * TestDegenerateVertex._TOL * np.linalg.norm(terms) / np.linalg.eigvalsh(C)[0]
        assert np.linalg.norm(root * result.beta - gamma) <= bound + rounding


class TestFaceRelease:
    """#472: a face minimum with a negative multiplier releases its row; saddle solves are equilibrated."""

    _H = np.array(
        [
            [7.780802171408732e-9, 0.1531965503633448, 3.8391297350947284],
            [0.1531965503633448, 27018222.15463324, 267095962.64557153],
            [3.8391297350947284, 267095962.64557153, 13791900060.023077],
        ]
    )
    _G = np.array([-2.560515372904948, 0.8732164923565644, -0.2883062753863353])

    def test_a_face_minimum_releases_a_negative_multiplier_above_the_step_gate(self, monkeypatch):
        """Forced tangent rounding above ``tol``; the warm face ``x0 = x1 = 0`` must release ``x0``.

        The optimum ``(1, 0, 2)`` has ``x1``'s row alone active. Mutation:
        reading the face-minimum certificate as a pass or fail re-solves the
        wrong face until the eight iterations run out.
        """
        H, g = np.eye(3), np.array([1.0, -1.0, 2.0])
        A, b = np.eye(3)[:2], np.zeros(2)
        solve, calls = np.linalg.solve, [0]

        def rounded_solve(matrix, rhs):
            sol = solve(matrix, rhs)
            if matrix.shape == (5, 5):
                calls[0] += 1
                sol[2] += (-1.0) ** calls[0] * 1e-9
            return sol

        monkeypatch.setattr(np.linalg, "solve", rounded_solve)
        result = solve_constrained_qp(H, g, A, b, active_set_init=[0, 1], max_iter=8)
        assert result.converged and result.active_set == [1]
        np.testing.assert_allclose(
            result.beta, [1.0, 0.0, 2.0], rtol=0, atol=64 * np.finfo(np.float64).eps
        )

    def test_a_certified_face_minimum_solves_no_further_saddle(self, monkeypatch):
        """Work count: the face minimum is certified before its next, unused, saddle solve."""
        H, g = np.array([[2.0, 1.0], [1.0, 2.0]]), np.array([-1.0, 1.0])
        A, b = np.array([[1.0, 0.0]]), np.zeros(1)
        solve, saddles = np.linalg.solve, []

        def counted(matrix, rhs):
            saddles.extend([None] * (matrix.shape == (3, 3)))
            return solve(matrix, rhs)

        monkeypatch.setattr(np.linalg, "solve", counted)
        result = solve_constrained_qp(H, g, A, b)
        assert result.converged and len(saddles) == 1
        reference, _ = TestDegenerateVertex._dual_oracle(H, g, A)
        np.testing.assert_allclose(
            result.beta, reference, rtol=0, atol=32 * np.finfo(np.float64).eps
        )

    def _assert_certified_at_the_exact_optimum(self, objective_power, row_power):
        """``H``'s diagonal spans 1e18 but its Jacobi-scaled condition is below 4.

        The reference solves the face's saddle system over the rationals (the
        NNLS dual is not accurate enough at this spread); a positive multiplier
        makes it the optimum. The tolerance is a rounding model, normwise in
        ``root * beta`` units, where ``H``'s condition is below 4.
        """
        sympy = pytest.importorskip("sympy")
        H, g = np.ldexp(self._H, objective_power), np.ldexp(self._G, objective_power)
        A, b = np.ldexp(np.array([[1.0, -1.0, -1.0]]), row_power), np.zeros(1)
        result = solve_constrained_qp(H, g, A, b)
        assert result.converged and result.rank == 3 and result.active_set == [0]
        saddle = sympy.Matrix(np.block([[H, -A.T], [A, np.zeros((1, 1))]]).tolist())
        rhs = sympy.Matrix([*g, 0.0]).applyfunc(sympy.Rational)
        exact = saddle.applyfunc(sympy.Rational).LUsolve(rhs)
        assert exact[3] > 0
        reference = np.array([float(value) for value in exact[:3]])
        root = np.sqrt(H.diagonal())
        model = 64 * 3 * 4 * (np.finfo(np.float64).eps / 2) * np.max(np.abs(root * reference))
        assert np.max(np.abs(root * (result.beta - reference))) <= model

    @pytest.mark.parametrize("objective_power", [-40, 0, 40])
    @pytest.mark.parametrize("row_power", [-40, 0, 40])
    def test_a_feasible_qp_with_spread_curvature_is_certified(self, objective_power, row_power):
        """Certified at the exact optimum under every power-of-two rescaling."""
        self._assert_certified_at_the_exact_optimum(objective_power, row_power)

    def test_a_normwise_backward_stable_saddle_solve_is_enough(self, monkeypatch):
        """Each saddle solve is replaced by the exact solve of ``K + u max|K| E``.

        LU guarantees no more than that normwise backward error, on any BLAS.
        On the raw saddle matrix it moves the small rows' equations by about
        1e-6 of their own size, and the certificate refuses every iterate;
        equilibrated, it is ``u`` of each row's size. Mutation: the raw solve
        stops uncertified after 200 iterations.
        """
        solve = np.linalg.solve
        signs = np.where(np.random.default_rng(0).random((4, 4)) < 0.5, -1.0, 1.0)

        def backward_stable(matrix, rhs):
            if matrix.shape == (4, 4):
                matrix = matrix + np.finfo(np.float64).eps / 2 * np.max(np.abs(matrix)) * signs
            return solve(matrix, rhs)

        monkeypatch.setattr(np.linalg, "solve", backward_stable)
        self._assert_certified_at_the_exact_optimum(0, 0)


_ISSUE_472_QP = Path(__file__).parent / "fixtures" / "issue472_terminal_qp.json"
_SCALED_BLOCK_QPS = Path(__file__).parent / "fixtures" / "shape_block_scaled_terminal_qp.json"
_DEPENDENT_STALL_QP = Path(__file__).parent / "fixtures" / "qp_dependent_working_set_stall.npz"
_WEIGHTED_MULTIPLIER_POINT = Path(__file__).parent / "fixtures" / "qp_weighted_multiplier_point.npz"
_CAPPED_VERTEX_QP = Path(__file__).parent / "fixtures" / "qp_capped_vertex_drop.npz"


class TestDegenerateVertex:
    """Issue #472: a flat monotone term at zero with more active rows than coefficients.

    ``b = 0`` makes ``beta = 0`` feasible and ``H`` is positive definite, so the
    optimum exists and is unique. On 0.37.1, rows linearly dependent on the
    working set entered it. The per-row relative slack also read the flat
    block's rounding residue as a violation. So the warm and cold solves both
    returned uncertified, and REML refused the fit. The oracle is the Lagrangian
    dual solved by Lawson-Hanson NNLS, which shares no code with the active-set
    loop.
    """

    _TOL = 1e-12  # solve_constrained_qp's default certificate tolerance

    @staticmethod
    def _dual_oracle(H, g, A):
        """``(x, lam)`` for ``min x'Hx/2 - g'x`` subject to ``A x >= 0``, through its dual.

        ``lam >= 0`` minimises ``||L^-1 (g + A' lam)||^2 / 2`` with ``H = L L'``,
        and ``x = H^-1 (g + A' lam)``. Scaling ``H``'s diagonal by powers of two
        first is exact, and leaves ``lam`` in the units of ``A``'s rows.
        """
        scale = np.exp2(-np.round(np.log2(np.sqrt(np.diag(H)))))
        L = np.linalg.cholesky(H * np.outer(scale, scale))
        M = scipy.linalg.solve_triangular(L, (A * scale).T, lower=True)
        h = scipy.linalg.solve_triangular(L, scale * g, lower=True)
        lam, _ = scipy.optimize.nnls(M, -h, maxiter=50 * A.shape[0])
        return scale * scipy.linalg.solve_triangular(L.T, h + M @ lam, lower=False), lam

    @classmethod
    def _assert_agrees_with_dual_oracle(cls, H, g, A, b, result):
        """The certified point and the dual oracle certify each other's objective.

        The certified point passes the solver's own feasibility rule. The
        oracle need not: its flat block keeps rounding residue, which that
        per-row relative rule reads as a violation (the issue's second
        defect). It must instead be feasible to ``tol + gamma_(p+2)`` against
        the whole coefficient vector, ``max|A_i| max|x|``. Let ``eps_i`` be
        row ``i``'s larger violation by the two points, plus the
        ``gamma_p |A_i| |x|`` rounding of computing it. Both points then lie
        in ``{A x >= -eps}``. On that set convexity gives, for any ``x``,
        multipliers ``mu >= 0`` and ``r = H x - g - A' mu``,
        ``f(x) - f(y) <= mu'|A x| + mu'eps + |r|'|y - x|`` for every feasible
        ``y``. Applied in both directions, this bounds ``|f(x_qp) - f(x_dual)|``
        by a gap that counts the errors of both points: the QP's multipliers
        come from least squares on its working set, and the oracle's are the
        NNLS multipliers. The gap must close to the certificate tolerance
        relative to the objective's absolute terms. Evaluating ``f`` adds at
        most ``gamma_(2p+m+2)`` of those terms.
        """
        p, m = H.shape[0], A.shape[0]
        unit = np.finfo(np.float64).eps / 2

        def gamma(n):
            return n * unit / (1 - n * unit)

        x_qp = result.beta
        x_dual, lam_dual = cls._dual_oracle(H, g, A)
        assert _is_feasible(A, x_qp, b, cls._TOL)
        reach = np.max(np.abs(A), axis=1) * max(np.max(np.abs(x_qp)), np.max(np.abs(x_dual)))
        assert np.all(A @ x_dual >= -(cls._TOL + gamma(p + 2)) * reach)
        violation = np.maximum(0.0, -np.minimum(A @ x_qp, A @ x_dual))
        action = np.maximum(np.abs(A) @ np.abs(x_qp), np.abs(A) @ np.abs(x_dual))
        eps = violation + gamma(p) * action
        working = list(result.active_set)
        mu_qp = np.zeros(m)
        if working:
            mu_qp[working] = np.linalg.lstsq(A[working].T, H @ x_qp - g, rcond=None)[0]
        mu_qp = np.maximum(mu_qp, 0.0)

        def one_sided_gap(x, mu, y):
            residual = H @ x - g - A.T @ mu
            return mu @ np.abs(A @ x) + mu @ eps + np.abs(residual) @ np.abs(y - x)

        def energy(x, mu):
            return (
                np.abs(x) @ np.abs(H) @ np.abs(x)
                + np.abs(g) @ np.abs(x)
                + mu @ np.abs(A) @ np.abs(x)
            )

        gap = max(one_sided_gap(x_qp, mu_qp, x_dual), one_sided_gap(x_dual, lam_dual, x_qp))
        scale = max(energy(x_qp, mu_qp), energy(x_dual, lam_dual))
        assert gap <= 2 * (cls._TOL + gamma(p + m)) * scale

        def objective(x):
            return 0.5 * x @ H @ x - g @ x

        rounding = gamma(2 * p + m + 2) * scale
        assert abs(objective(x_qp) - objective(x_dual)) <= gap + rounding

    @staticmethod
    def _degenerate_vertex_problem(seed):
        """A QP whose optimum is a degenerate vertex of one block.

        Block ``Z`` has 4 coefficients and 6 homogeneous rows: a random basis
        ``B`` plus ``2 B[0]`` and ``B[3] / 2``. Those two rows are exactly
        dependent, since scaling by a power of two is exact. The issue's
        monotone spline rows include pairs like these. Its cone is
        ``{B z >= 0}``, so at the planted optimum ``z = 0`` all 6 rows are
        active but only 4 are independent. Block ``Y`` lies strictly inside its
        own cone of 5 rows on 3 coefficients, and 8 coefficients are free.
        ``H`` is dense, with condition number at most 50.
        """
        rng = np.random.default_rng(seed)
        free, width, y_width = 8, 4, 3
        p = free + width + y_width
        rotation, _ = np.linalg.qr(rng.standard_normal((p, p)))
        H = rotation @ np.diag(np.exp(rng.uniform(0.0, np.log(50.0), p))) @ rotation.T
        H = 0.5 * (H + H.T)
        z_basis = rng.standard_normal((width, width))
        y_basis = rng.standard_normal((y_width, y_width))
        y_combinations = rng.uniform(0.1, 1.0, (2, y_width))
        A = np.zeros((11, p))
        A[:6, free : free + width] = np.vstack([z_basis, 2.0 * z_basis[0], 0.5 * z_basis[3]])
        A[6:, free + width :] = np.vstack([y_basis, y_combinations @ y_basis])
        beta = np.zeros(p)
        beta[:free] = rng.standard_normal(free)
        beta[free + width :] = np.linalg.solve(y_basis, rng.uniform(0.5, 1.5, y_width))
        multipliers = np.zeros(11)
        multipliers[:6] = rng.uniform(0.5, 2.0, 6)
        return H, H @ beta - A.T @ multipliers, A, np.zeros(11)

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_a_degenerate_vertex_is_certified_by_the_ordinary_solve(self, order):
        """The ordinary solve certifies the degenerate vertex: the regression for #472.

        Rows ``2 B[0]`` and ``B[3] / 2`` are exactly dependent on the rest, so
        the working set's independence is a decision of geometry, not of
        rounding. Mutation: 0.37.1, and the solver before every solve kept its
        working set independent, exhaust 200 iterations here uncertified.
        Without the dependent-row test a dependent row reaches the basis
        update, whose ``qr_insert`` raises ``LinAlgError``; without the
        per-block zero face (``_zero_block_faces``) the solve ends uncertified.
        All of these hold in both memory orders; the parametrization is a
        portability check.
        """
        H, g, A, b = self._degenerate_vertex_problem(seed=113)
        H, A = np.asarray(H, order=order), np.asarray(A, order=order)
        result = solve_constrained_qp(H, g, A, b)
        assert result.converged
        assert result.n_iter <= 12
        self._assert_agrees_with_dual_oracle(H, g, A, b, result)

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_a_captured_dependent_working_set_is_certified(self, order):
        """A stretched U-shape's junction rows certify within 30 iterations: a portability check.

        The fixture is a 32-coefficient sub-problem of a shape-rule fit's first
        QP (provenance inside), with 25 homogeneous rows. Six of them state the
        sign of one quadratic piece of the U's derivative, on the knot span
        holding its turning point, and span three dimensions there. Whether the
        solver before this fix fails on it depends on the BLAS rounding path:
        with native AVX-512 OpenBLAS kernels it cycles on one dependent row
        for 200 iterations in both orders, ending on a rank-deficient working
        set; with ``OPENBLAS_CORETYPE=Haswell`` it certifies in 18. The
        regression for the mechanism is the designed degenerate vertex above.
        """
        doc = np.load(_DEPENDENT_STALL_QP)
        H, g, A, b = (doc[key] for key in ("H", "g", "A", "b"))
        A = np.asarray(A, order=order)
        result = solve_constrained_qp(H, g, A, b)
        assert result.converged
        assert result.n_iter <= 30
        working = A[result.active_set]
        working = working / np.linalg.norm(working, axis=1)[:, None]
        assert np.linalg.matrix_rank(working) == len(result.active_set)
        self._assert_agrees_with_dual_oracle(H, g, A, b, result)

    @pytest.mark.parametrize("problem", ["designed", "captured"])
    def test_every_blocking_row_raises_the_working_set_rank(self, problem, monkeypatch):
        """Each row the ratio test adds lies off the span of the rows already working.

        Checked on every blocking decision with this test's own SVD. A
        dependent row's distance from that span, relative to its norm, is
        rounding (below 1e-13 on these fixtures) and an independent row's is
        1e-3 or more, so ``sqrt(u)``, about 1e-8, lies orders of magnitude
        from both. Mutation: without the dependent-row test the captured
        problem's working set takes a row at rounding distance.
        """
        # The primal loop's decisions, which the dual method would leave none of.
        monkeypatch.setattr("superglm.solvers.constrained_qp._dual_active_set", lambda *args: None)
        unit_roundoff = np.finfo(np.float64).eps / 2
        if problem == "designed":
            H, g, A, b = self._degenerate_vertex_problem(seed=113)
        else:
            doc = np.load(_DEPENDENT_STALL_QP)
            H, g, A, b = (doc[key] for key in ("H", "g", "A", "b"))
        sink = MemoryTraceSink()
        solve_constrained_qp(H, g, A, b, _trace_run=TraceRun("independence", sink=sink))
        blocked = [event.payload for event in sink.events if event.payload["blocking_row"] >= 0]
        assert blocked, "no blocking decision: the fixture no longer reaches the ratio test"
        unit = A / np.linalg.norm(A, axis=1)[:, None]
        separation = np.sqrt(unit_roundoff)
        for record in blocked:
            candidate = unit[record["blocking_row"]]
            if record["working_rows"]:
                _, singular, right = np.linalg.svd(unit[list(record["working_rows"])])
                span = right[: int(np.sum(singular > separation * singular[0]))]
                candidate = candidate - span.T @ (span @ candidate)
            assert np.linalg.norm(candidate) > separation, (
                f"row {record['blocking_row']} entered the working set "
                f"{record['working_rows']} at distance {np.linalg.norm(candidate):.1e}"
            )

    def test_the_multiplier_fit_certifies_a_kkt_point_across_a_wide_weight_spread(self):
        """A captured KKT point whose coordinate weights span about 2e32 passes the certificate.

        One categorical level without claims has curvature 1.85e-32 at this
        point (provenance in the fixture), so its coefficient's own actions
        are about 1e-33. An independent NNLS fit on the working rows leaves a
        relative residual below ``64 u``: the point is KKT. Mutations: fitted
        unweighted, the certificate releases working row 14 on a multiplier it
        reads as negative; fitted weighted through an SVD (the #472 retry
        before this fix), row 9 reads -2.08e-4 and is released.
        """
        unit_roundoff = np.finfo(np.float64).eps / 2
        doc = np.load(_WEIGHTED_MULTIPLIER_POINT)
        H, g, A, b, x = (doc[key] for key in ("H", "g", "A", "b", "x"))
        H = 0.5 * (H + H.T)
        rows = A / np.max(np.abs(A), axis=1)[:, None]
        _, residual = scipy.optimize.nnls(rows.T, H @ x - g, maxiter=50 * len(A))
        scale = np.linalg.norm(np.abs(H) @ np.abs(x) + np.abs(g))
        assert residual <= 64 * unit_roundoff * scale, "the fixture is no longer a KKT point"
        assert _stationarity_certificate(H, g, x, A, self._TOL)[:2] == (True, None)
        assert _certifies_kkt_point(H, g, x, A, b, list(range(len(A))), self._TOL, np.abs(A))[0]

    def test_row_sorting_keeps_a_light_equation_in_the_multiplier_fit(self):
        """Powell and Reid's matrix as a vertex: its multipliers need the light equation.

        Coefficients 1 and 2 have actions ``2**-62`` of coefficient 0's, so
        the weighted system the multipliers are fitted from is Powell and
        Reid's example (Cox and Higham 1998, eq. 1.3),
        ``[[0, 1, 1], [lam, -lam/2, 0], [lam, 0, -lam]]`` with
        ``lam = 2**62``. The heavy equations leave the multipliers' direction
        ``(1, 2, 1)`` free, so the light one fixes their size. The three rows
        meet at the planted point, where ``H beta - g = A' (1, 2, 1)`` exactly:
        the vertex is the optimum, with multipliers ``(1, 2, 1) / 4`` in the
        certificate's units. Column pivoting takes column 0 first, whose entry
        in the light equation is zero. Unless the equations are sorted by
        decreasing infinity norm, that first reflection mixes the light
        equation into the heavy ones and loses it once ``lam > 2 sqrt(2) / u``
        (Cox and Higham, section 1 and Lemma 4.2). Mutation: unsorted, the
        multipliers come out about 300 times too small, stationarity fails at
        coefficient 0, and the solve runs its 200 iterations uncertified.

        The multipliers' tolerance is ``64 u`` times the infinity-norm
        condition number of the row-equilibrated weighted system, 4, against
        which the fit is row-wise backward stable (4 u measured).
        The iteration bound is twice the 4 measured (three adds and the
        certifying step); the mutation runs to 200.
        """
        unit_roundoff = np.finfo(np.float64).eps / 2
        light = 2.0**-60
        A = np.array([[0.0, 1.0, 1.0], [1.0, -0.5, 0.0], [1.0, 0.0, -1.0]])
        H = np.diag([4.0, 1.0, 1.0])
        x = np.array([1.0, light, light])
        g = H @ x - A.T @ np.array([1.0, 2.0, 1.0])
        b = A @ x
        assert np.array_equal(H @ x - g, [3.0, 0.0, 0.0]), "the planted point is no longer KKT"
        stationary, drop, multipliers = _stationarity_certificate(H, g, x, A, self._TOL)
        assert (stationary, drop) == (True, None)
        weighted = A.T * np.array([1.0, 2.0**62, 2.0**62])[:, None]
        equilibrated = weighted / np.max(np.abs(weighted), axis=1)[:, None]
        condition = np.linalg.cond(equilibrated, np.inf)
        np.testing.assert_allclose(
            multipliers, [0.25, 0.5, 0.25], rtol=64 * condition * unit_roundoff
        )
        assert _certifies_kkt_point(H, g, x, A, b, [0, 1, 2], self._TOL, np.abs(A))[0]
        result = solve_constrained_qp(H, g, A, b)
        assert result.converged
        assert result.n_iter <= 8
        np.testing.assert_allclose(result.beta, x, rtol=0.0, atol=16 * unit_roundoff)

    def test_an_exactly_dependent_row_does_not_raise_the_working_rank(self):
        """The independence decision is geometry, independent of rounding in any solve.

        ``2 B[0]`` (row 4) is exactly dependent on ``B[0]``, and ``B[1]`` is
        not; ``B[3] / 2`` (row 5) is dependent on the four basis rows. Once
        ``B[0]`` leaves the working set, ``2 B[0]`` is independent again, so
        the basis follows a drop as well as an add. A warm set that repeats a
        row keeps its first occurrence only.
        """
        _, _, A, _ = self._degenerate_vertex_problem(seed=113)
        basis = _WorkingBasis(_constraint_structure(A).unit_rows)
        assert basis.raises_rank(4)
        assert basis.start([0]) == [0]
        assert not basis.raises_rank(4)
        assert basis.raises_rank(1)
        for row in (1, 2, 3):
            basis.insert(row)
        assert not basis.raises_rank(5)
        basis.delete(0)
        assert basis.raises_rank(4)
        assert not basis.raises_rank(2)
        warm = _WorkingBasis(_constraint_structure(A).unit_rows).start([0, 1, 4, 2, 3, 5])
        assert warm == [0, 1, 2, 3]

    @pytest.mark.parametrize("entry", ["insert", "warm"])
    def test_the_basis_follows_a_drop_from_as_many_rows_as_coefficients(self, entry):
        """After a drop from p working rows on p coefficients, the basis spans the rows left.

        The thin QR factor of p rows on p coefficients is square, and
        ``scipy.linalg.qr_delete`` reads a square factor as a full one. The rows
        are a hard cap's (``qp_capped_vertex_drop.npz``, provenance inside):
        lower rows 0-4 and upper rows 16-19, nine of the ten basis coefficients.
        The ten rows of one side have one dependency, with every weight
        nonzero, so these nine are independent. Once row 0 leaves, rows 0, 5,
        10 and 15 lie off the span of the eight left and the other rows lie on
        it. Each decision is checked against this test's own SVD, where every
        distance is either below 1e-13 or above 1e-2. Mutation: with
        ``qr_delete``'s square ``Q`` kept, every row reads as dependent after
        the drop.
        """
        separation = np.sqrt(np.finfo(np.float64).eps / 2)
        A = np.load(_CAPPED_VERTEX_QP)["A"]
        working = [0, 1, 2, 3, 4, 16, 17, 18, 19]
        basis = _WorkingBasis(_constraint_structure(A).unit_rows)
        if entry == "warm":
            assert basis.start(working) == working
        else:
            for row in working:
                assert basis.raises_rank(row)
                basis.insert(row)
        assert not any(basis.raises_rank(row) for row in range(len(A)))
        basis.delete(0)
        unit = A / np.linalg.norm(A, axis=1)[:, None]
        span = np.linalg.svd(unit[working[1:]])[2][: len(working) - 1]
        distance = np.linalg.norm(unit - (unit @ span.T) @ span, axis=1)
        assert np.all((distance < 1e-13) | (distance > 1e-2))
        assert np.flatnonzero(distance > separation).tolist() == [0, 5, 10, 15]
        assert [basis.raises_rank(row) for row in range(len(A))] == list(distance > separation)

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_a_hard_cap_vertex_is_certified(self, order):
        """A captured hard-cap QP certifies at its vertex: a portability check.

        The fixture is the first QP of a fit whose data push hard against
        ``cap(0.95, 1.05)`` (provenance inside). Its optimum is a vertex, nine
        cap rows on nine coefficients. The solve reaches a vertex at
        iteration 9 and leaves it by a drop, so the next ratio test runs
        against a basis just downdated from as many rows as coefficients. The
        oracle shares no code with the solver: the solution is feasible, and
        the rows tight there carry Lawson-Hanson NNLS multipliers that leave a
        stationarity residual of rounding size. With ``H`` positive definite
        that is the unique optimum. Tight slacks are below 1e-13 and the rest
        above 4e-2, so ``sqrt(u)`` separates them. Mutation: with
        ``qr_delete``'s square ``Q`` kept after the drop, the ratio test reads
        both candidate rows as dependent, the full step leaves the cap by
        8.9e-4 and the solve ends uncertified after 12 iterations, which
        ``converged`` catches. The iteration bound, twice the 14 measured,
        only catches a regression to a stall. The regression for the
        mechanism is the basis test above.
        """
        unit_roundoff = np.finfo(np.float64).eps / 2
        doc = np.load(_CAPPED_VERTEX_QP)
        H, g, A, b = (doc[key] for key in ("H", "g", "A", "b"))
        A = np.asarray(A, order=order)
        result = solve_constrained_qp(H, g, A, b)
        assert result.converged
        assert result.n_iter <= 28
        x = result.beta
        assert _is_feasible(A, x, b, self._TOL)
        tight = np.flatnonzero(_feasibility_slack(A, x, b) <= np.sqrt(unit_roundoff))
        assert sorted(result.active_set) == tight.tolist()
        rows = A[tight] / np.max(np.abs(A[tight]), axis=1)[:, None]
        H = 0.5 * (H + H.T)
        _, residual = scipy.optimize.nnls(rows.T, H @ x - g, maxiter=50 * len(A))
        scale = np.linalg.norm(np.abs(H) @ np.abs(x) + np.abs(g))
        assert residual <= 64 * unit_roundoff * scale

    def test_a_full_rank_homogeneous_block_face_is_exactly_zero(self):
        """Four independent homogeneous rows on four coefficients fix them at zero.

        Rounding residue in the block is replaced by exact zeros, and the other
        coordinates are untouched. Three rows leave the block free.
        """
        _, _, A, b = self._degenerate_vertex_problem(seed=113)
        blocks = _constraint_blocks(A)
        residue = np.linspace(-1.0, 1.0, A.shape[1]) * 1e-17
        residue[:8] = np.arange(1.0, 9.0)
        for active, zeroed in (([0, 1, 2, 3], True), ([0, 1, 2], False)):
            A_eq = A[active] / np.max(np.abs(A[active]), axis=1)[:, None]
            zero_meets = np.ones(blocks.width.size, dtype=bool)
            out = _zero_block_faces(residue, A_eq, b, active, blocks, {}, zero_meets)
            assert bool(np.all(out[8:12] == 0.0)) is zeroed
            np.testing.assert_array_equal(out[:8], residue[:8])
            np.testing.assert_array_equal(out[12:], residue[12:])

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_issue_472_terminal_qp_is_certified_by_the_ordinary_solve(self, order):
        """A refused sweep fit's terminal QP is certified: a portability check.

        The fixture is the QP reduced exactly onto its 12 constrained
        coefficients (provenance inside the file). Its rows include nearly,
        not exactly, parallel pairs. Whether 0.37.1 fails on it depends on
        the BLAS rounding path. Without an independent working set it
        exhausts 200 iterations with Fortran-ordered ``A`` here and certifies
        in 12 with C order, so ``C`` is a control. The regression for the
        mechanism is the designed degenerate vertex above.
        """
        doc = json.loads(_ISSUE_472_QP.read_text())
        H, g, A, b = (np.asarray(doc[key], dtype=float) for key in ("H", "g", "A", "b"))
        A = np.asarray(A, order=order)
        result = solve_constrained_qp(H, g, A, b)
        assert result.converged
        self._assert_agrees_with_dual_oracle(H, g, A, b, result)

    @pytest.mark.parametrize("face", ["ray", "vertex"])
    def test_a_shape_term_far_below_the_rest_is_certified_by_the_ordinary_solve(self, face):
        """A shape term at a smoothing parameter near 1e7 has a terminal QP the solve certifies.

        In its penalty-scaled coordinates the term's columns of ``A`` are
        about 1e-4 against 0.4 for its unpenalized direction (provenance in
        the fixture). The stationarity test is per coefficient, against that
        coefficient's own actions, and an unweighted multiplier fit leaves a
        residual of rounding size against the largest. Mutation: with the
        multipliers fitted unweighted, both exhaust 200 iterations
        uncertified, and the fits they came from raised
        ``ObservedModeNotConvergedError``.
        """
        doc = json.loads(_SCALED_BLOCK_QPS.read_text())[face]
        H, g, A, b = (np.asarray(doc[key], dtype=float) for key in ("H", "g", "A", "b"))
        result = solve_constrained_qp(H, g, A, b)
        assert result.converged
        self._assert_agrees_with_dual_oracle(H, g, A, b, result)

    @pytest.mark.parametrize("stiff_force", [-1e-12, -1e-16])
    def test_the_multipliers_are_fitted_in_each_coefficients_own_units(self, stiff_force):
        """At the dual oracle's optimum the certificate passes, which an unweighted fit cannot.

        Row ``u + s >= 0`` is active with multiplier 1e-9 on a coefficient
        ``s`` whose actions are near 1e-9, beside ``u`` near 1: an unweighted
        least-squares fit leaves ``s`` a residual of ``u``'s rounding, about
        1e4 times ``tol`` times its own action. Row ``t >= 0`` holds an
        independent coefficient with ``H = 1`` and force ``stiff_force``,
        whose weight is near ``1 / |stiff_force|``. At 1e-16 that weight puts
        a cutoff relative to the largest weighted singular value above the
        genuine one of row ``w >= 0``. Mutations: fitted unweighted, both
        fail; with the rank decided on the weighted rows (as ec377777 did),
        1e-16 fails.
        """
        H = np.diag([1.0, 1.0, 1e-9, 1.0, 1.0])
        H[0, 1] = H[1, 0] = 0.5
        A = np.zeros((3, 5))
        A[0, 1] = A[0, 2] = A[1, 3] = A[2, 4] = 1.0
        g = H @ np.array([0.7, 0.3, -0.3, 0.0, 0.0]) - A.T @ np.array([1e-9, 0.5, 0.0])
        g[4] = stiff_force
        x, _ = self._dual_oracle(H, g, A)
        residual = H @ x - g
        unweighted = np.linalg.lstsq(A.T, residual, rcond=None)[0]
        miss = np.abs(residual - A.T @ np.maximum(unweighted, 0.0))
        own = np.maximum(np.abs(H) @ np.abs(x), np.abs(g))
        assert miss[2] > 100 * self._TOL * own[2], "the fixture no longer separates the scales"
        assert _stationarity_certificate(H, g, x, A, self._TOL)[:2] == (True, None)

    def test_a_stiff_independent_row_leaves_the_degenerate_vertex_certified(self):
        """The degenerate vertex plus a coefficient with ``H = 1``, force -1e-12 and ``x >= 0``.

        Its row's weight, near 1e12, would discard a genuine singular value of
        the vertex's rows if the rank were decided on the weighted system.
        Mutation: decided there (as ec377777 did), the solve exhausts 200
        iterations; decided unweighted it certifies in 8.
        """
        H0, g0, A0, b0 = self._degenerate_vertex_problem(seed=113)
        p, m = H0.shape[0], A0.shape[0]
        H, A = np.zeros((p + 1, p + 1)), np.zeros((m + 1, p + 1))
        H[:p, :p], H[p, p] = H0, 1.0
        A[:m, :p], A[m, p] = A0, 1.0
        g, b = np.append(g0, -1e-12), np.append(b0, 0.0)
        result = solve_constrained_qp(H, g, A, b)
        assert result.converged
        self._assert_agrees_with_dual_oracle(H, g, A, b, result)

    @pytest.mark.parametrize("touched", [False, True], ids=["free", "row"])
    @pytest.mark.parametrize("force", [1e-308, -1e-308, 1e-310, 1e-200, 2.0**-1074])
    def test_the_weighted_certificate_stays_finite_across_the_exponent_range(self, force, touched):
        """The solve beside a coefficient whose only action is ``force``.

        Seed 1's vertex plus a coefficient with ``H = 1``, force ``g`` and
        either no row or ``x >= 0``. Its own action, divided into a weight,
        overflows below about 1e-308; zero constraint entries times that
        weight make NaN, and the factorization fails. Mutation: without the
        ``sqrt(TINY)`` floor (17b69145), +-1e-308 and 1e-310 raise; with it
        the solve certifies all ten in 9 to 10 iterations. A force below the
        smallest normal double may be flushed to zero by the BLAS, so there
        the solve must certify or refuse, never raise or certify a point the
        dual oracle rejects.
        """
        H0, g0, A0, b0 = self._degenerate_vertex_problem(seed=1)
        p, m = H0.shape[0], A0.shape[0]
        H, A = np.zeros((p + 1, p + 1)), np.zeros((m + int(touched), p + 1))
        H[:p, :p], H[p, p], A[:m, :p] = H0, 1.0, A0
        if touched:
            A[m, p] = 1.0
        g, b = np.append(g0, force), np.zeros(A.shape[0])
        result = solve_constrained_qp(H, g, A, b)
        assert result.converged or abs(force) < np.finfo(float).tiny
        if result.converged:
            self._assert_agrees_with_dual_oracle(H, g, A, b, result)


def test_feasible_start_with_nonhomogeneous_rows():
    """A violated block whose rows all hold at zero restarts there; one with ``b > 0`` cannot.

    Cap rows ``log lo <= x <= log hi`` contain zero, so ``b <= 0``. The second
    coefficient has no rows and keeps its value. Mutation: the rule "every
    ``b`` is zero" returns ``None`` for the cap block.
    """
    cap = np.array([[1.0, 0.0], [-1.0, 0.0]])
    bounds = np.array([np.log(0.6), -np.log(1.8)])
    beta = np.array([3.0, 5.0])
    np.testing.assert_array_equal(_homogeneous_feasible_start(beta, cap, bounds, 1e-12), [0.0, 5.0])
    # Satisfied blocks keep their coefficients.
    inside = np.array([0.25, 5.0])
    np.testing.assert_array_equal(_homogeneous_feasible_start(inside, cap, bounds, 1e-12), inside)
    # Zero violates ``x >= 1``: no phase-one point without an LP.
    assert _homogeneous_feasible_start(beta * -1.0, cap[:1], np.array([1.0]), 1e-12) is None


class TestDegenerateFaceRecovery:
    """A rounded face minimum must not repeat the same unsuccessful saddle solve."""

    def test_a_feasible_face_minimum_with_a_residual_tangent_score_is_recovered(self, monkeypatch):
        """Force a failed face certificate without ever violating a row."""
        import superglm.solvers.constrained_qp as qp

        original = qp._solve_saddle_direct

        def rounded_saddle(matrix, rhs):
            solved = original(matrix, rhs)
            solved[1] += 2.0**-20
            return solved

        monkeypatch.setattr(qp, "_solve_saddle_direct", rounded_saddle)
        result = qp.solve_constrained_qp(
            np.eye(2),
            np.array([-1.0, 2.0]),
            np.array([[1.0, 0.0]]),
            np.zeros(1),
            active_set_init=[0],
            beta_start=np.zeros(2),
            max_iter=12,
        )

        assert result.converged
        np.testing.assert_allclose(result.beta, [0.0, 2.0], rtol=1e-12, atol=1e-12)

    def test_a_small_step_recovers_a_residual_infeasibility_before_projecting_again(
        self, monkeypatch
    ):
        """A phase-one rounding residue near the apex must not prevent certification."""
        import superglm.solvers.constrained_qp as qp

        residue = np.full(2, -(2.0**-50))
        monkeypatch.setattr(qp, "_project_feasible", lambda *a, **k: residue.copy())
        result = qp.solve_constrained_qp(
            np.eye(2),
            -np.ones(2),
            np.ones((1, 2)),
            np.zeros(1),
            active_set_init=[0],
            max_iter=12,
        )

        assert result.converged
        np.testing.assert_allclose(result.beta, np.zeros(2), atol=1e-14)

    def test_a_changed_working_set_tries_its_ordinary_solve_before_recovery(self, monkeypatch):
        """A recovered face must not replace later Schur updates with full QR solves."""
        import superglm.solvers.constrained_qp as qp

        original = qp._solve_saddle_direct
        recover = qp._coordinate_face_minimum
        recovered_widths = []

        def rounded_first_face(matrix, rhs):
            solved = original(matrix, rhs)
            if len(rhs) == 4:
                solved[1] += 2.0
            return solved

        def counted_recovery(H, g, rows, bounds):
            recovered_widths.append(len(rows))
            return recover(H, g, rows, bounds)

        monkeypatch.setattr(qp, "_solve_saddle_direct", rounded_first_face)
        monkeypatch.setattr(qp, "_coordinate_face_minimum", counted_recovery)
        result = qp.solve_constrained_qp(
            np.eye(3),
            np.array([-1.0, -1.0, 2.0]),
            np.eye(3)[:2],
            np.zeros(2),
            active_set_init=[0],
            beta_start=np.zeros(3),
            max_iter=12,
        )

        assert result.converged
        np.testing.assert_allclose(result.beta, [0.0, 0.0, 2.0], atol=1e-12)
        assert recovered_widths == [1]

    @pytest.mark.parametrize("affine", [False, True])
    @pytest.mark.parametrize("powers", [(0, 0), (-500, 500), (500, -500)])
    def test_roundoff_off_the_working_face_does_not_exhaust_the_budget(
        self, monkeypatch, affine, powers
    ):
        """Force the off-face step seen beside nearly dependent derivative cuts.

        The optimum and positive multipliers are planted independently. Every
        saddle solve receives a small normal error, so repeating it cannot
        repair the point. The unfixed loop exhausts its budget on that same
        working set. This forces the event on every LAPACK implementation.
        """
        import superglm.solvers.constrained_qp as qp

        H = np.diag([2.0, 3.0, 4.0])
        if affine:
            A = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
            expected = np.array([1.0, 2.0, 3.0])
        else:
            delta = 2.0**-20
            A = np.array([[1.0, delta, -delta], [1.0, -delta, delta]])
            expected = np.array([0.0, 1.0, 1.0])
        b = A @ expected
        g = H @ expected - A.T @ np.array([1.0, 2.0])
        row_power, objective_power = powers
        A, b = np.ldexp(A, row_power), np.ldexp(b, row_power)
        H, g = np.ldexp(H, objective_power), np.ldexp(g, objective_power)
        original = qp._solve_saddle_direct

        def rounded_saddle(matrix, rhs):
            solved = original(matrix, rhs)
            solved[0 if affine else 1] -= 1e-8
            return solved

        monkeypatch.setattr(qp, "_solve_saddle_direct", rounded_saddle)
        result = qp.solve_constrained_qp(
            H, g, A, b, active_set_init=[0, 1], beta_start=expected, max_iter=12
        )

        assert result.converged
        np.testing.assert_allclose(result.beta, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            np.ldexp(A @ result.beta, -row_power), np.ldexp(b, -row_power), rtol=1e-12, atol=1e-12
        )

    @pytest.mark.parametrize("case", ["concave", "monotone"])
    @pytest.mark.parametrize("order", ["C", "F"])
    def test_captured_postfit_faces_certify_against_the_independent_dual(self, case, order):
        """Replay #626's scaled QPs; the forced-rounding test pins the failure mechanism."""
        path = Path(__file__).parent / "fixtures" / "qp_postfit_degenerate_faces.npz"
        with np.load(path) as fixture:
            H, g, A, b = (
                np.array(fixture[f"{case}_{key}"], order=order) for key in ("H", "g", "A", "b")
            )
            start = fixture[f"{case}_start"]
            active = fixture[f"{case}_active"].tolist()
        result = solve_constrained_qp(H, g, A, b, active_set_init=active, beta_start=start)

        assert result.converged
        assert _is_feasible(A, result.beta, b, 1e-12)
        # The NNLS oracle supplies a dual-feasible lower bound, even when
        # its reconstructed primal point is inaccurate beside dependent cuts.
        dual_beta, _ = TestDegenerateVertex._dual_oracle(H, g, A)
        primal_value = 0.5 * result.beta @ H @ result.beta - g @ result.beta
        dual_value = -0.5 * dual_beta @ H @ dual_beta
        scale = np.abs(result.beta) @ (np.abs(H) @ np.abs(result.beta) + np.abs(g))
        # The independent Cholesky solve's forward error scales with cond(H).
        allowance = 64 * (len(g) + len(A)) * np.finfo(float).eps * np.linalg.cond(H) * scale
        assert abs(primal_value - dual_value) <= allowance


class TestStalledPostfitFaces:
    """Captured repair QPs that exhausted their budget on an optimal or stationary face.

    ``degenerate``: the face holds an extra row whose multiplier is negative inside its sign
    band; clipping it breaks stationarity, so the face neither certified nor released.
    ``unresolved``: a clearly negative multiplier was never read, because the full step broke
    a row no candidate could block and stayed above the step gate. ``vertex``: the exact optimum
    ``beta = 0`` failed stationarity from the explicit inverse's rounding of its multipliers.
    Each fails against the unfixed solver; the optima are 60-digit KKT solves (provenance inside).
    """

    @pytest.mark.parametrize("case", ["degenerate", "unresolved", "vertex"])
    def test_a_captured_stall_certifies_the_exact_optimum_within_its_budget(self, case):
        path = Path(__file__).parent / "fixtures" / "qp_postfit_stalled_faces.npz"
        with np.load(path) as fixture:
            H, g, A, b, start, optimum, rows = (
                np.array(fixture[f"{case}_{key}"])
                for key in ("H", "g", "A", "b", "start", "optimum", "optimal_rows")
            )
            active = fixture[f"{case}_active"].tolist()
            max_iter = int(fixture[f"{case}_max_iter"])
        result = solve_constrained_qp(
            H, g, A, b, active_set_init=active, beta_start=start, max_iter=max_iter
        )

        assert result.converged
        assert result.n_iter < max_iter
        assert _is_feasible(A, result.beta, b, 1e-12)
        # Forward error on the optimal face: rounding times the reduced Hessian's condition.
        null = np.linalg.svd(A[rows])[2][len(rows) :].T
        condition = np.linalg.cond(null.T @ H @ null) if null.shape[1] else 1.0
        unit = np.finfo(np.float64).eps / 2
        bound = 64 * len(g) * unit * condition * np.max(np.abs(optimum))
        assert np.max(np.abs(result.beta - optimum)) <= bound


class TestSaddleUpdates:
    """A long solve on a large saddle system reuses one factorization, by Schur complement."""

    @staticmethod
    def _monotone_projection(frequency, noise):
        # A wiggly sequence projected onto the monotone cone in a well-conditioned H. A
        # noisy fast wiggle binds most of the 159 difference rows, a smooth slow one about
        # a third: either way the working set changes row by row, from empty or from all.
        rng = np.random.default_rng(7)
        p = 160
        t = np.linspace(0.0, 1.0, p)
        target = t + 0.3 * np.sin(frequency * t) + noise * rng.normal(size=p)
        M = rng.normal(size=(p, p)) / np.sqrt(p)
        H = np.eye(p) + 0.1 * (M @ M.T)
        A = np.diff(np.eye(p), axis=0)
        return H, H @ target, A, np.zeros(p - 1)

    @pytest.mark.parametrize(
        ("start", "frequency", "noise"), [("empty", 40.0, 0.05), ("every row", 8.0, 0.0)]
    )
    def test_updated_solves_match_the_direct_solve(self, monkeypatch, start, frequency, noise):
        """Rows entering (from an empty set) and leaving (from every row) both take the updates."""
        import superglm.solvers.constrained_qp as constrained_qp

        H, g, A, b = self._monotone_projection(frequency, noise)
        init = None if start == "empty" else list(range(A.shape[0]))
        kwargs = dict(active_set_init=init, max_iter=2000, beta_start=np.zeros(H.shape[0]))
        real_step, real_factor = (
            constrained_qp._SaddleUpdates.step,
            constrained_qp._SaddleUpdates._factor,
        )
        count = {"steps": 0, "factors": 0}

        def step(self, active, rhs):
            result = real_step(self, active, rhs)
            count["steps"] += result is not None
            return result

        def factor(self, active):
            count["factors"] += 1
            return real_factor(self, active)

        monkeypatch.setattr(constrained_qp._SaddleUpdates, "step", step)
        monkeypatch.setattr(constrained_qp._SaddleUpdates, "_factor", factor)
        updated = solve_constrained_qp(H, g, A, b, **kwargs)
        monkeypatch.setattr(constrained_qp, "_UPDATE_MIN_SIZE", 10**9)
        direct = solve_constrained_qp(H, g, A, b, **kwargs)

        assert updated.converged and direct.converged
        assert count["steps"] > constrained_qp._UPDATE_LIMIT
        assert count["factors"] >= 2
        assert sorted(updated.active_set) == sorted(direct.active_set)
        scale = np.max(np.abs(direct.beta))
        np.testing.assert_allclose(updated.beta, direct.beta, rtol=0.0, atol=1e-10 * scale)

    @staticmethod
    def _dense_rows_qp(seed, decades):
        # Dense rows on an H whose eigenvalues span ``decades``: K0 stays well
        # conditioned while the complement of the rows that change grows ill-conditioned.
        rng = np.random.default_rng(seed)
        p, m = 150, 225
        Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
        H = (Q * np.logspace(0.0, -decades, p)) @ Q.T
        H = 0.5 * (H + H.T)
        A = rng.normal(size=(m, p))
        b = A @ (0.01 * rng.normal(size=p)) - 0.1 * np.abs(rng.normal(size=m))
        return H, H @ np.linspace(0.0, 1.0, p), A, b

    def test_a_solve_through_an_ill_conditioned_complement_certifies(self, monkeypatch):
        """A K0 of cond 4e3 bordered into a complement of cond 1e9, as the review found.

        The updated step was rounding, 3.1e-9 against 6.1e-5; the working set stopped
        changing, so no refactor came, and the solve ran to its budget uncertified.
        """
        import superglm.solvers.constrained_qp as constrained_qp

        H, g, A, b = self._dense_rows_qp(seed=1, decades=8)
        updated = solve_constrained_qp(H, g, A, b, max_iter=1500)
        monkeypatch.setattr(constrained_qp, "_UPDATE_MIN_SIZE", 10**9)
        direct = solve_constrained_qp(H, g, A, b, max_iter=1500)

        assert direct.converged
        assert updated.converged
        assert sorted(updated.active_set) == sorted(direct.active_set)
        # Two certified minimizers of one strictly convex QP, cond(H) = 1e8 apart at most.
        scale = np.max(np.abs(direct.beta))
        np.testing.assert_allclose(updated.beta, direct.beta, rtol=0.0, atol=1e-6 * scale)

    @pytest.mark.parametrize("fault", ["working rows missed", "complement singular"])
    def test_an_updated_step_that_fails_its_check_is_solved_on_a_refactored_k0(
        self, monkeypatch, fault
    ):
        """Each failure the check reads, forced: K0 is refactored on the working set."""
        from types import SimpleNamespace

        import superglm.solvers.constrained_qp as constrained_qp

        H, g, A, _ = self._monotone_projection(40.0, 0.05)
        p = H.shape[0]
        updates = constrained_qp._SaddleUpdates(H, A, 1e-12)
        updates.step([0, 2, 4], np.concatenate([g, np.zeros(3)]))
        if fault == "complement singular":
            lapack = constrained_qp._LAPACK
            names = ("dsyequb", "dgetrf", "dgetrs")
            singular = SimpleNamespace(**{name: getattr(lapack, name) for name in names})
            singular.dgecon = lambda lu, anorm: (2.0**-54, 0)
            monkeypatch.setattr(constrained_qp, "_LAPACK", singular)
        else:
            bordered = constrained_qp._SaddleUpdates._bordered
            noise = 1e-6 * np.random.default_rng(0).normal(size=p)

            def missed(self, active, rhs, added, dropped):
                step = bordered(self, active, rhs, added, dropped)
                return step + noise if added or dropped else step

            monkeypatch.setattr(constrained_qp._SaddleUpdates, "_bordered", missed)
        active = [0, 2, 4, 6]
        rhs = np.concatenate([g, np.zeros(len(active))])

        step = updates.step(active, rhs)

        assert sorted(updates.base) == active
        KKT = np.block([[H, -A[active].T], [A[active], np.zeros((len(active),) * 2)]])
        direct = constrained_qp._solve_saddle_direct(KKT, rhs)[:p]
        np.testing.assert_allclose(step, direct, rtol=0.0, atol=1e-12 * np.max(np.abs(direct)))


class TestDegenerateCycle:
    """A release a zero step undoes is a cycle; Bland's rule breaks it."""

    def test_a_release_re_blocked_at_one_point_certifies_within_the_warm_budget(self):
        """A captured repair QP whose working set cycled until it exhausted its budget.

        ``qp_postfit_degenerate_cycle.npz`` is the warm attempt of one continued post-fit
        repair (P-spline, 25 knots with selection, exponential axis, bump, Poisson,
        decreasing; 2,500 rows, seed 7): 28 coefficients, 42 homogeneous rows, a warm set
        of 28 and a budget of 50. The most negative multiplier releases row 23, the next
        step re-blocks it at a zero step, and the objective never moves, so master reports
        it unconverged at 50 iterations and the repair re-solves from a cold start (34
        iterations). Once the guard sees a working set recur at one objective, the working
        set keeps only its binding rows and releases follow the least index, and the warm
        attempt certifies the cold start's optimum. Mutation: with the guard never switching
        rules, the solve is unconverged at its budget again.
        """
        path = Path(__file__).parent / "fixtures" / "qp_postfit_degenerate_cycle.npz"
        with np.load(path) as fixture:
            H, g, A, b, start = (np.array(fixture[key]) for key in ("H", "g", "A", "b", "start"))
            active = fixture["active"].tolist()
            max_iter = int(fixture["max_iter"])
        result = solve_constrained_qp(
            H, g, A, b, active_set_init=active, beta_start=start, max_iter=max_iter
        )
        cold = solve_constrained_qp(H, g, A, b, beta_start=np.zeros_like(g))

        assert cold.converged
        assert result.converged
        assert result.n_iter < max_iter
        assert _is_feasible(A, result.beta, b, 1e-12)
        # The certified optimum is unique (H is positive definite): both solves reach it.
        scale = np.max(np.abs(cold.beta))
        assert np.max(np.abs(result.beta - cold.beta)) <= 1e-9 * scale

    def test_a_working_set_met_again_after_the_objective_rose_is_not_a_cycle(self):
        """A warm set whose rows are slack at the start lets the objective rise.

        From ``beta_start = 0`` with rows 2 and 4 slack in the warm set, the loop meets a
        working set again at a higher objective. That is no cycle: a cycle leaves the
        objective unchanged. Switching to least-index releases on it made row 1 release and
        re-block for the whole budget (unconverged at 200 and at 1,000 iterations), where
        master certifies in 10. The warm solve must reach the cold solve's optimum.
        """
        H = np.array(
            [
                [35.0, -10.0, -8.0, -9.0],
                [-10.0, 10.0, -6.0, 6.0],
                [-8.0, -6.0, 46.0, 5.0],
                [-9.0, 6.0, 5.0, 16.0],
            ]
        )
        g = np.array([2.0, 2.0, -5.0, 5.0])
        A = np.array(
            [
                [0.0, -2.0, -2.0, -2.0],
                [3.0, 3.0, 2.0, -3.0],
                [1.0, 1.0, 3.0, -1.0],
                [-3.0, 2.0, 1.0, 3.0],
                [-3.0, 0.0, -1.0, 0.0],
            ]
        )
        b = np.array([0.0, -2.0, -3.0, -1.0, -3.0])
        warm = solve_constrained_qp(H, g, A, b, active_set_init=[4, 2, 1], beta_start=np.zeros(4))
        cold = solve_constrained_qp(H, g, A, b, beta_start=np.zeros(4))
        assert cold.converged and warm.converged
        assert np.max(np.abs(warm.beta - cold.beta)) <= 1e-9 * np.max(np.abs(cold.beta))

    def test_a_working_set_met_again_at_an_infeasible_point_is_not_a_cycle(self):
        """Bland's rule needs a feasible iterate, so a recurrence off the feasible set keeps
        the most negative multiplier.

        The warm set ``{0, 3, 4, 5}`` spans all four coefficients with rows 3 to 5 slack at
        the start, so its step goes to their vertex. No row can block that step, because
        none raises the working rank, and the vertex breaks rows 1 and 2. There every step is
        zero and ``{3, 4}`` recurs at one objective. Switching to least-index releases at
        that point alternated ``{4, 5}`` and ``{5}`` for the whole budget (unconverged at
        200), where master certifies in 20. The warm solve must reach the cold optimum.
        """
        H = np.array(
            [
                [4.704204961924791, -2.1668326988343445, 1.4305922331709306, -0.6157765094921662],
                [-2.1668326988343445, 11.747618394735717, -3.575449125951901, 5.5492243223561095],
                [1.4305922331709306, -3.575449125951901, 2.7288050182256334, -1.5337439682963547],
                [-0.6157765094921662, 5.5492243223561095, -1.5337439682963547, 2.965964565453327],
            ]
        )
        g = np.array(
            [2.1393127432145826, -0.3263846106621498, -1.5141860534853333, -2.974730509506798]
        )
        A = np.array(
            [
                [0.7970436659581418, -1.3459689518194633, -0.3466738914851225, -0.7666375952538457],
                [
                    -0.33661417075312594,
                    -1.1616840864571083,
                    -0.20523229542811142,
                    -0.4326622278343266,
                ],
                [-1.862564772316009, 0.234822205321499, -0.19945346458701843, -0.6015767844794636],
                [-0.3935333026523445, 0.7459098940153647, -1.6960776063261989, 0.3529980719152415],
                [
                    0.18230451324936425,
                    -0.40552301007670943,
                    -0.07306946942809887,
                    -0.013248528973330918,
                ],
                [-0.7224139668079244, -0.614991329647574, 2.3494339336113836, 0.23242644903863155],
            ]
        )
        b = np.array(
            [
                0.40068158300971424,
                -0.06457766023075551,
                0.011737351076779826,
                -1.1305963982582847,
                0.06771481942169114,
                -2.2018687609993783,
            ]
        )
        start = np.array(
            [-0.07673587618315648, -0.3880921615499818, 0.10239106955436739, 0.032636362261246096]
        )
        warm = solve_constrained_qp(H, g, A, b, active_set_init=[0, 3, 4, 5], beta_start=start)
        cold = solve_constrained_qp(H, g, A, b, beta_start=start)
        assert cold.converged and warm.converged
        assert np.max(np.abs(warm.beta - cold.beta)) <= 1e-9 * np.max(np.abs(cold.beta))

    def test_the_switch_leaves_out_the_working_rows_that_do_not_bind(self):
        """Bland's rule assumes every working row binds, so the switch keeps only those that do.

        Rows 0 and 1 of the warm set are slack at the start (0.89 and 0.60 relative), and
        rows 0 and 4 share one normal. The face's step heads for rows 0 and 1, so binding row
        3 blocks it at a zero step, and releasing row 3 gives the same step again. Master
        goes round that until its budget (unconverged at 200). Least-index releases with
        row 1 kept in the set cycle as well, between ``{1, 3, 4, 5}`` and ``{1, 4, 5}``
        (unconverged at 200). Left with the binding rows ``{3, 5}``, the loop moves and
        certifies in 7 iterations.
        """
        H = np.array(
            [
                [6.519326504394573, -2.2233675716636534, -1.6698268719439393, 2.237082105214462],
                [-2.2233675716636534, 3.874658058404873, 1.1249545473273665, -1.3093368407264854],
                [-1.6698268719439393, 1.1249545473273665, 1.1840078683426603, -0.4153037356120347],
                [2.237082105214462, -1.3093368407264854, -0.4153037356120347, 1.1953239497990815],
            ]
        )
        g = np.array(
            [0.639324684817228, -1.8370118903233374, 1.8835466834907044, -0.7881950019588705]
        )
        normal = [1.2179530838044796, -0.7662420583121464, -1.122483642037905, 0.8828382332783097]
        A = np.array(
            [
                normal,
                [0.2011586773794434, 0.3915272257643113, 0.558467352752357, 1.9223007366059035],
                [-0.5224616914968726, 1.096229063686409, -1.4760588323019659, 0.81479448716741],
                [0.2215445345645556, 0.606293411006732, 1.1406074879582937, 2.1973533259563784],
                normal,
                [0.3200441583987149, 0.39837639581045725, -1.129590167716258, -0.2284222950198743],
            ]
        )
        b = np.array(
            [
                -1.195873678460709,
                -1.6822223228311892,
                0.772540359763651,
                -0.6940378487596185,
                0.6923859152733784,
                0.727835398396044,
            ]
        )
        start = np.array(
            [0.15533183600670944, 0.0810513855795039, -0.5588415831725093, -0.06379165020744285]
        )
        warm = solve_constrained_qp(H, g, A, b, active_set_init=[0, 1, 4, 5], beta_start=start)
        cold = solve_constrained_qp(H, g, A, b, beta_start=start)
        assert cold.converged and warm.converged
        assert np.max(np.abs(warm.beta - cold.beta)) <= 1e-9 * np.max(np.abs(cold.beta))

    def test_the_cycle_check_holds_a_finite_problem_near_the_exponent_range(self):
        """The guard compares objectives in powers of two scaled out of the problem.

        ``H`` near 2**400 and ``g`` near 2**800 put ``beta' H beta`` past the float64 range
        although every input and the optimum are finite. Master certifies this solve; the
        guard's unscaled objective overflowed at the first release. The optimum scales as
        ``beta(s) = s beta(1)``, so the solve at ``s`` must reach the scaled solve at 1.
        """
        A = np.array([[3.0, 3.0], [1.0, -1.0], [1.0, -1.0]])

        def solve(s):
            H = s * np.array([[2.0, 1.0], [1.0, 3.0]])
            g = s * s * np.array([-3.0, -1.0])
            b = s * np.array([-4.0, -2.0, 0.0])
            return solve_constrained_qp(H, g, A, b, active_set_init=[1], beta_start=np.zeros(2))

        s = 2.0**400
        with np.errstate(over="raise", invalid="raise"):
            result = solve(s)
        unit = solve(1.0)
        assert result.converged and unit.converged
        assert np.max(np.abs(result.beta / s - unit.beta)) <= 1e-12 * np.max(np.abs(unit.beta))


class TestNonbindingWarmRows:
    """A warm working row need not bind at the start, as the shape repairs pass them.

    Its step then moves the working rows, so a row they span can block it. That row
    replaces a working row that does not bind (Gill and Wong, Math. Prog. Comp. 7, 2015,
    section 3, Result 3.5), and the iterate stays feasible. Each case below fails on master,
    which skips a blocker that does not raise the working rank and steps past it.
    """

    @staticmethod
    def _solve_both(H, g, A, b, active, start):
        warm = solve_constrained_qp(H, g, A, b, active_set_init=active, beta_start=start)
        cold = solve_constrained_qp(H, g, A, b, beta_start=start)
        return warm, cold

    @pytest.mark.parametrize("active", [[0, 1], [1, 0]])
    def test_a_row_the_slack_warm_rows_span_blocks_the_step_to_their_vertex(self, active):
        """Rows 0 and 1 span both coefficients and are slack at zero, so the face's step goes
        to their vertex ``(-1, -1)``, which breaks row 2. Row 2 lies in their span, so it
        cannot raise the working rank: master steps past it and is unconverged. It blocks at
        ``(-0.5, -0.5)`` and replaces one of them. Mutation: with no exchange, the solve is
        unconverged again.
        """
        A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        b = np.array([-1.0, -1.0, -1.0])
        warm, cold = self._solve_both(np.eye(2), np.array([-3.0, -3.0]), A, b, active, np.zeros(2))
        assert cold.converged and warm.converged
        np.testing.assert_allclose(warm.beta, [-0.5, -0.5], rtol=1e-12)
        np.testing.assert_allclose(warm.beta, cold.beta, rtol=1e-12)
        assert warm.active_set == [2]

    def test_a_row_parallel_to_a_slack_warm_row_blocks_it(self):
        """Row 1 shares row 0's normal and lies ahead of it. Row 0 is slack at zero and in the
        warm set, so the step heads for ``x_0 = -1`` and passes ``x_0 = -0.5``, where row 1
        binds. Master skips row 1 as dependent and is unconverged; row 1 replaces row 0.
        """
        A = np.array([[1.0, 0.0], [1.0, 0.0]])
        b = np.array([-1.0, -0.5])
        warm, cold = self._solve_both(np.eye(2), np.array([-3.0, 0.0]), A, b, [0], np.zeros(2))
        assert cold.converged and warm.converged
        np.testing.assert_allclose(warm.beta, [-0.5, 0.0], rtol=1e-12, atol=1e-15)
        assert warm.active_set == [1]

    def test_the_exact_zero_face_is_taken_only_where_zero_meets_every_row(self):
        """Homogeneous warm rows of full rank fix their block at zero, which row 2
        (``x_0 + x_1 >= 1``) does not allow. Jumping there left the iterate infeasible and the
        solve unconverged on master. The zero point is now taken only where zero meets every
        row of the block, and the step to it goes through the ratio test, where row 2 blocks.
        Mutation: jumping to zero regardless, the solve is unconverged again.
        """
        A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        b = np.array([0.0, 0.0, 1.0])
        warm, cold = self._solve_both(np.eye(2), np.array([0.2, 0.3]), A, b, [0, 1], np.ones(2))
        assert cold.converged and warm.converged
        np.testing.assert_allclose(warm.beta, [0.45, 0.55], rtol=1e-12)
        np.testing.assert_allclose(warm.beta, cold.beta, rtol=1e-12)


class TestNearlyDependentBlockers:
    """A row the rank cutoff calls dependent still blocks when the step breaks it.

    ``_raises_rank`` calls a row within about ``sqrt(eps)`` of the working rows' span
    dependent, yet in exact arithmetic it is independent, and a long step can break it. It
    replaces a working row (qpOASES's exchange, Ferreau et al. 2014, section 2.2, step 6(b)),
    or joins them where none may leave and ``matrix_rank`` counts it independent. A warm row
    that does not bind stops a step that would reach beyond return at the objective's minimum
    along it (Gill and Wong 2015, section 3). A solve those moves lose is solved again on the
    plain path (qpOASES's fallback, section 3.12). The search cases in ``qp_warm_exchange_cases.npz`` come from a
    random search of warm-started problems (nearly parallel rows, column scaling over twelve
    decades, data near the exponent range); each holds the exact optimum, found by
    enumerating working sets in 400-digit arithmetic.
    """

    @staticmethod
    def _search_case(name):
        path = Path(__file__).parent / "fixtures" / "qp_warm_exchange_cases.npz"
        with np.load(path) as data:
            case = {key[len(name) + 1 :]: data[key] for key in data.files if key.startswith(name)}
        warm = solve_constrained_qp(
            case["H"],
            case["g"],
            case["A"],
            case["b"],
            active_set_init=case["active"].tolist(),
            beta_start=case["start"],
        )
        return case, warm

    @staticmethod
    def _assert_optimal(case, result):
        """The objective matches the exact one within rounding of its terms, and the rows hold
        in ``_is_feasible``'s band: observables that stay stable at any conditioning of H."""
        H, g, A, b, beta = case["H"], case["g"], case["A"], case["b"], result.beta
        objective = 0.5 * beta @ H @ beta - g @ beta
        magnitude = np.abs(beta) @ np.abs(H) @ np.abs(beta) + np.abs(g) @ np.abs(beta)
        assert result.converged
        assert abs(objective - case["objective"]) <= 1e-10 * magnitude
        scale = np.maximum(np.abs(b), np.abs(A) @ np.abs(beta))
        assert np.all((A @ beta - b) >= -1e-10 * scale)

    @pytest.mark.parametrize("active, start", [([0, 1], [1e-8, 1.0]), (None, [1.0, 1.0])])
    def test_a_row_nearly_parallel_to_a_working_row_blocks_it(self, active, start):
        """``x_0 >= 0`` and ``x_0 + 1e-8 x_1 >= 2e-8`` are parallel to within the rank cutoff,
        and the optimum ``(0, 3)`` lies on the first. With the second in the working set, the
        step along it breaks the first at ``x_1 = 2``; that row cannot raise the working rank,
        so it was skipped and the solve exhausted its budget at ``(0, 4)``, warm (from the
        slack set ``{0, 1}``, after the second had replaced row 0) on 42cbb8434 and cold from
        ``(1, 1)`` on master as well. Mutation: neither exchange nor join for such a row
        (and no plain re-solve), and both are unconverged again.
        """
        A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1e-8]])
        b = np.array([0.0, -1.0, 2e-8])
        result = solve_constrained_qp(
            np.eye(2),
            np.array([-1e8, 3.0]),
            A,
            b,
            active_set_init=active,
            beta_start=np.array(start),
        )
        assert result.converged
        np.testing.assert_allclose(result.beta, [0.0, 3.0], rtol=1e-12, atol=1e-14)
        assert result.active_set == [0]

    def test_a_nearly_parallel_blocker_replaces_a_binding_row(self):
        """Search case ``parallel``: rows 1 and 4 lie 7.7e-13 apart as unit vectors. The step
        on a face holding row 4 breaks row 1, which replaces it; 42cbb8434 skipped it and
        exhausted its budget. Mutation: neither exchange nor join for such a row (and no
        plain re-solve), and it is unconverged again.
        """
        case, warm = self._search_case("parallel")
        self._assert_optimal(case, warm)
        np.testing.assert_allclose(warm.beta, case["beta"], rtol=1e-10)

    def test_a_warm_row_far_from_its_bound_stops_the_step_at_the_line_minimum(self):
        """Search case ``far_warm``: H is of order 1e95 and the warm row's bound lies 1e130
        away in its units. The face's step heads there with the objective rising all the way,
        and the way back lost every digit: 42cbb8434 ended unconverged at an infeasible
        point. A step reaching that far past the minimum along it (``u`` times the reach
        above ``tol``) now stops there, here at once, and the warm row, which does not bind,
        leaves the working set. Mutation: the full step (and no plain re-solve), and it is
        unconverged again.
        """
        case, warm = self._search_case("far_warm")
        self._assert_optimal(case, warm)
        np.testing.assert_allclose(warm.beta, case["beta"], rtol=1e-10)

    def test_a_blocker_no_working_row_can_make_room_for_joins_them(self):
        """Search case ``slab``: columns scaled over twelve decades leave every unit row within
        1e-8 of one axis, some facing the other way (a thin slab). Row 5, which the step
        breaks, is ``-0.08`` and ``-0.92`` times the two working rows, so neither may leave
        for it, and it joins them; 42cbb8434 exhausted its budget. Mutation: no join (and no
        plain re-solve), and it is unconverged again.
        """
        case, warm = self._search_case("slab")
        self._assert_optimal(case, warm)

    def test_a_binding_row_is_replaced_again_only_after_the_objective_falls(self):
        """Search case ``descent``: rows 1 and 4, 2.5e-9 from the span of the others, would
        replace each other at zero steps for the whole budget. A second exchange of a binding
        row needs the objective to have fallen past its rounding since the first, so row 1
        joins instead. Mutation: exchanges without that test (and no plain re-solve), and it
        is unconverged at 200 iterations.
        """
        case, warm = self._search_case("descent")
        self._assert_optimal(case, warm)

    def test_a_blocker_below_the_rank_margin_joins_where_matrix_rank_counts_it(self):
        """Sol's review: the blocker lies 2e-14 from the working rows, below the 1024-times
        margin that shows independence without an SVD, yet ``matrix_rank`` counts it. Rejected
        on the margin alone, the solve cycled at zero; below the margin the SVD now decides.
        Mutation: the margin as the final word (and no plain re-solve), and it is unconverged.
        """
        H, g = np.diag([1e12, 1e8, 1e-16]), np.array([0.0, 2e11, -0.5])
        A = np.array([[-0.9, -1.0, 0.0], [-1.0, 0.0, 1e-14], [-1.0, -0.004, 3e-14]])
        result = solve_constrained_qp(
            H, g, A, np.zeros(3), active_set_init=[2, 1], beta_start=np.zeros(3)
        )
        assert result.converged
        np.testing.assert_allclose(
            result.beta, [-15.1177631, 13.6059868, -5.02111305e14], rtol=1e-8
        )

        from superglm.solvers.constrained_qp import _RANK_CUTOFF_MARGIN, _WorkingBasis

        # Forced: a unit row 1e-13 from the span of e0 and e1, below the margin's floor.
        rows = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1e-13]])
        basis = _WorkingBasis(rows / np.linalg.norm(rows, axis=1)[:, None])
        basis.start([0, 1])
        floor = _RANK_CUTOFF_MARGIN * 3 * np.finfo(np.float64).eps
        assert basis.distance(2) < floor
        assert np.linalg.matrix_rank(rows) == 3
        assert basis.rank_counts(2, floor)

    def test_a_coordinate_the_step_leaves_alone_cannot_hide_its_reach(self):
        """Sol's review: case ``far_warm`` with a fifth, unconstrained coordinate at 1e140,
        which the step does not move. Over every coordinate the reach read 1 and the step ran
        to 1e130 in the constrained block, as on 42cbb8434; over the moved ones it is caught.
        Mutation: the maximum over every coordinate (and no plain re-solve), and it is
        unconverged again.
        """
        from superglm.solvers.constrained_qp import _beyond_return

        assert _beyond_return(np.array([0.1, 1e140]), np.array([1e130, 0.0]), 0.0, 1e-12)
        assert not _beyond_return(np.array([0.1, 1e140]), np.array([0.2, 0.0]), 0.5, 1e-12)
        case = dict(self._search_case("far_warm")[0])
        H = np.zeros((5, 5))
        H[:4, :4], H[4, 4] = case["H"], 1.0
        A = np.c_[case["A"], np.zeros(len(case["b"]))]
        result = solve_constrained_qp(
            H,
            np.r_[case["g"], 1e140],
            A,
            case["b"],
            active_set_init=case["active"].tolist(),
            beta_start=np.r_[case["start"], 1e140],
        )
        block = result.beta[:4]
        assert result.converged
        objective = 0.5 * block @ case["H"] @ block - case["g"] @ block
        np.testing.assert_allclose(objective, case["objective"], rtol=1e-10)

    def test_the_line_minimum_cannot_overflow_near_the_exponent_range(self):
        """Sol's review: the line minimum is ``2**-280``, but slope over curvature reads
        ``2**1029`` before its exponent is applied. Under ``over='raise'`` the overflow escaped
        the solve, past the plain re-solve. The mantissas' quotient now carries the exponent.
        Mutation: the full quotient, and the solve raises ``FloatingPointError``.
        """
        H, g = np.diag([2.0**-1020, 2.0**10]), np.full(2, 2.0**-900)
        A, b = np.array([[-1.0, 0.0], [0.0, 1.0]]), np.array([-(2.0**400), 2.0**-909])
        with np.errstate(over="raise"):
            result = solve_constrained_qp(
                H, g, A, b, active_set_init=[0], beta_start=np.array([0.0, 2.0**-909])
            )
        assert result.converged
        np.testing.assert_allclose(result.beta, [2.0**120, 2.0**-909], rtol=1e-12)

    def test_a_warm_solve_those_moves_lose_is_solved_again_on_the_plain_path(self):
        """Search case ``plain``, from Sol's review: seven coefficients, H's diagonal from 3e-14
        to 6e15 (condition 1e28), and the warm path (on 42cbb8434 too) exhausts its budget
        where master certifies in 13 iterations. The plain loop then solves from the same
        start, and the result reports both attempts' iterations. Mutation: no second solve,
        and it is unconverged.
        """
        case, warm = self._search_case("plain")
        self._assert_optimal(case, warm)

    def test_the_plain_solve_runs_only_after_a_departed_solve_fails(self, monkeypatch):
        """Forced: a first attempt that left the plain path and failed is solved again with
        those moves off; one that certified, or never left the path, is returned as it is."""
        import superglm.solvers.constrained_qp as constrained_qp

        real, calls = constrained_qp._solve_qp, []

        def first_fails(*args, conservative, departed, dual_method):
            calls.append(conservative)
            result = real(
                *args, conservative=conservative, departed=departed, dual_method=dual_method
            )
            if conservative:
                return result
            departed.append(True)
            return constrained_qp.QPResult(beta=result.beta, n_iter=7, converged=False)

        monkeypatch.setattr(constrained_qp, "_solve_qp", first_fails)
        H, g, A, b = np.eye(2), np.array([1.0, 1.0]), np.array([[-1.0, 0.0]]), np.array([-0.5])
        result = solve_constrained_qp(H, g, A, b)
        assert calls == [False, True]
        assert result.converged
        np.testing.assert_allclose(result.beta, [0.5, 1.0], rtol=1e-12)
        assert result.n_iter > 7

        def first_certifies(*args, conservative, departed, dual_method):
            calls.append(conservative)
            departed.append(True)
            return real(
                *args, conservative=conservative, departed=departed, dual_method=dual_method
            )

        calls.clear()
        monkeypatch.setattr(constrained_qp, "_solve_qp", first_certifies)
        assert solve_constrained_qp(H, g, A, b).converged
        assert calls == [False]

    def test_an_exchange_whose_dual_rows_overflow_when_squared_still_certifies(self):
        """The exchange measures each dual row of the working basis; entries near 1e161 are
        finite but their squares are not. Formed without scaling, that norm raised under
        ``over='raise'`` before the plain re-solve could run. Whether the warm solve then
        certifies the unique optimum ``[-0.5] * 24 + [1e146]`` depends on the BLAS kernel, on
        master too (certified under SkylakeX, unconverged under Haswell and SandyBridge), so the
        claim is the one every kernel shares: no overflow, and a result that is either that
        optimum or disclosed as unconverged. The cold solve certifies it on every kernel."""
        p = 24
        W = 1e-7 * np.eye(p)
        W[0, 0] = 1.0
        W[np.arange(1, p), np.arange(p - 1)] = 1.0
        H = np.eye(p + 1)
        g = np.r_[-np.ones(p), 1e146]
        A = np.c_[np.vstack([W, np.ones(p), -np.ones(p)]), np.zeros(p + 2)]
        b = np.r_[-W @ np.ones(p), -12.0, -12.0]
        start = np.r_[np.zeros(p), np.nextafter(1e146, 0.0)]
        with np.errstate(over="raise", invalid="raise"):
            result = solve_constrained_qp(
                H, g, A, b, active_set_init=list(range(p)), beta_start=start
            )
            cold = solve_constrained_qp(H, g, A, b, beta_start=start)
        optimum = np.r_[np.full(p, -0.5), 1e146]
        assert cold.converged
        assert np.max(np.abs(cold.beta[:p] - optimum[:p])) <= 1e-9
        if result.converged:
            assert np.max(np.abs(result.beta[:p] - optimum[:p])) <= 1e-9
            assert result.beta[p] == pytest.approx(optimum[p], rel=1e-15)


class TestCertificateRank:
    """The certificate decides full rank from its own inverse, and its SVD only otherwise."""

    @staticmethod
    def _count_rank(monkeypatch):
        calls = []
        real = np.linalg.matrix_rank

        def counted(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(np.linalg, "matrix_rank", counted)
        return calls

    def test_independent_rows_need_no_svd_and_dependent_ones_still_get_it(self, monkeypatch):
        """Working rows are independent, so the SVD is skipped where the inverse shows it.

        Five independent rows on eight coefficients certify full rank from the left
        inverse the certificate builds anyway; a repeated row cannot, and its rank is
        then ``matrix_rank``'s, as before. Against master, which takes the SVD on every
        call, the first count is 1.
        """
        rng = np.random.default_rng(3)
        M = rng.standard_normal((8, 8))
        H = M @ M.T + 8 * np.eye(8)
        g = rng.standard_normal(8)
        beta = rng.standard_normal(8)
        rows = rng.standard_normal((5, 8))
        calls = self._count_rank(monkeypatch)
        _, _, independent = _stationarity_certificate(H, g, beta, rows, 1e-12)
        assert calls == []
        _, _, repeated = _stationarity_certificate(H, g, beta, np.vstack([rows, rows[:1]]), 1e-12)
        assert calls == [1]
        assert np.all(np.isfinite(independent)) and np.all(np.isfinite(repeated))

    def test_the_bound_agrees_with_matrix_rank(self):
        """``_full_column_rank`` claims full rank only where ``matrix_rank`` finds it.

        Columns at angles from 1 down to 1e-17: the bound shows full rank on the
        clearly independent pairs and declines the nearly parallel ones, never the
        reverse. A left inverse from ``pinv`` stands in for the certificate's.
        """
        for angle in (1.0, 1e-4, 1e-8, 1e-12, 1e-14, 1e-17):
            M = np.array([[1.0, np.cos(angle)], [0.0, np.sin(angle)], [0.0, 0.0]])
            shown = _full_column_rank(np.linalg.pinv(M), M)
            if shown:
                assert np.linalg.matrix_rank(M) == 2
            if angle >= 1e-8:
                assert shown
        assert not _full_column_rank(np.zeros((2, 3)), np.ones((3, 2)))


class TestWarmBasisFactorization:
    """A warm working set is factored in one QR up to its first dependent row."""

    def test_a_warm_set_longer_than_the_coefficients_needs_no_row_by_row_inserts(self, monkeypatch):
        """Thirteen warm rows on eight coefficients: the leading eight span them all.

        One QR decides the eight; the five after them are dependent once the basis
        spans every coefficient. A row repeated inside the leading block stops the QR's
        prefix there, and the rows after it are decided one at a time. Either way the
        rows kept are the sequential decision's. Against master, which inserts every
        row of a set longer than the coefficients one at a time, the first count is 8.
        """
        import superglm.solvers.constrained_qp as qp

        rng = np.random.default_rng(5)
        A = rng.standard_normal((13, 8))
        unit_rows = _constraint_structure(A).unit_rows
        inserts = []
        real = qp._qr_insert

        def counted(*args, **kwargs):
            inserts.append(1)
            return real(*args, **kwargs)

        def sequential(working):
            basis, kept = _WorkingBasis(unit_rows), []
            for row in working:
                if basis.raises_rank(row):
                    basis.insert(row)
                    kept.append(row)
            return kept

        everything = list(range(13))
        expected = sequential(everything)
        repeated = [0, 1, 2, 1, 3, 4, 5, 6, 7, 8]
        expected_repeated = sequential(repeated)
        monkeypatch.setattr(qp, "_qr_insert", counted)
        assert _WorkingBasis(unit_rows).start(everything) == expected == list(range(8))
        assert inserts == []
        assert _WorkingBasis(unit_rows).start(repeated) == expected_repeated
        assert len(inserts) == len(expected_repeated) - 3


class TestEqualities:
    """Rows in opposite pairs bounded by zero are solved out of the working set."""

    @staticmethod
    def _draw(rng, n: int):
        factor = rng.normal(size=(n, n))
        return factor @ factor.T + 0.1 * np.eye(n), rng.normal(size=n)

    @staticmethod
    def _solve(H, g, A, equal, **start):
        structure = _constraint_structure(A, equal)
        return solve_constrained_qp(H, g, A, np.zeros(len(A)), _structure=structure, **start)

    def test_a_level_run_beside_a_coefficient_nothing_sees(self):
        """Fifteen equal coefficients, and one that neither the objective nor any row reads.

        The least point with the fifteen equal has them all at ``sum(g) / sum(H)``. A path
        that meets the equalities one side at a time circles in some of these draws.
        """
        rng = np.random.default_rng(0)
        steps = np.diff(np.eye(15), axis=0)
        rows = np.hstack([np.vstack([steps, -steps]), np.zeros((28, 1))])
        for _ in range(8):
            H, g = self._draw(rng, 15)
            unseen = scipy.linalg.block_diag(H, 0.0), np.append(g, 0.0)
            result = self._solve(*unseen, rows, list(range(28)))
            assert result.converged
            np.testing.assert_allclose(result.beta[:15], g.sum() / H.sum(), rtol=1e-10)

    def test_the_answer_is_the_optimum_and_starts_its_next_solve(self):
        """Beside inequalities, the last of which the equalities imply.

        The rows it reports active can carry the optimum's multipliers.
        """
        rng = np.random.default_rng(1)
        steps = np.diff(np.eye(8), axis=0)
        implied = steps[4:].sum(axis=0)
        bound = []
        for _ in range(8):
            H, g = self._draw(rng, 8)
            A = np.vstack([steps[:4], steps[4:], -steps[4:], implied]) @ rng.normal(size=(8, 8))
            equal = list(range(4, 10))
            result = self._solve(H, g, A, equal)
            assert result.converged
            assert _is_feasible(A, result.beta, np.zeros(len(A)), 1e-12)
            active = set(result.active_set)
            bound.append(len(active - set(equal)))
            assert active >= set(equal) and 10 not in active
            _, short = scipy.optimize.nnls(A[result.active_set].T, H @ result.beta - g)
            assert short <= 1e-9 * np.linalg.norm(g)
            for start in ({"active_set_init": result.active_set}, {"beta_start": result.beta}):
                again = self._solve(H, g, A, equal, **start)
                assert again.converged and again.n_iter < result.n_iter
                assert set(again.active_set) == active
                np.testing.assert_allclose(again.beta, result.beta, rtol=1e-9)
        assert max(bound) > 0


def test_an_unsmoothed_binding_rule_beside_a_near_copy_fits_as_without_the_copy():
    """NEON: The fit beside a copy 3e-9 apart converges and predicts as the fit without it does.

    NEON: The rank rule drops the copy, and the gradient along the dropped direction is about
    3e-9 of its length, not zero. Reference: the same fit on the table without the copy.
    """
    import pandas as pd

    from superglm import Constraint, Numeric, Piecewise, SuperGLM

    rng = np.random.default_rng(0)
    x, z = rng.uniform(0.0, 5.0, 300), rng.normal(size=300)
    X = pd.DataFrame({"x": x, "z": z, "copy": z + 3e-9 * rng.normal(size=300)})
    y = -x + 3.0 * np.maximum(x - 2.0, 0.0) + 0.3 * z + 0.3 * rng.normal(size=300)

    def fit(*numbers):
        rule = Constraint.fit.increasing
        curve = Piecewise([2.0], lower=0.0, upper=5.0, base=2.0, constraint=rule)
        terms = {"x": curve} | {name: Numeric() for name in numbers}
        return SuperGLM(family="gaussian", features=terms, spline_penalty=0.0).fit(X, y)

    beside, alone = fit("z", "copy"), fit("z")
    assert beside.result.converged
    assert beside.result.effective_df == pytest.approx(alone.result.effective_df, abs=1e-6)
    np.testing.assert_allclose(beside.predict(X), alone.predict(X), atol=1e-6)
