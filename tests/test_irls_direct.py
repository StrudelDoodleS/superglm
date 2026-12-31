"""Tests for the direct IRLS solver (no BCD)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from superglm._family_link import FamilyLinkPair, pair_of
from superglm.features.categorical import Categorical
from superglm.features.numeric import Numeric
from superglm.features.random_effect import RandomEffect
from superglm.features.spline import Spline
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, SparseGroupMatrix
from superglm.model import SuperGLM
from superglm.types import GroupSlice, LambdaPolicy, LinearConstraintSet


# ── Fixtures ───────────────────────────────────────────────────
@pytest.fixture
def poisson_data():
    """Synthetic Poisson dataset with one nonlinear and one categorical feature."""
    rng = np.random.default_rng(42)
    n = 1000
    x1 = rng.uniform(18, 80, n)
    area = rng.choice(["A", "B", "C", "D"], n)
    area_effect = {"A": 0.0, "B": 0.2, "C": -0.1, "D": 0.3}
    mu = np.exp(-0.5 + 0.01 * (x1 - 40) ** 2 / 100 + np.array([area_effect[a] for a in area]))
    y = rng.poisson(mu)
    sample_weight = np.ones(n)
    X = pd.DataFrame({"DrivAge": x1, "Area": area})
    return X, y, sample_weight


@pytest.fixture
def select_data():
    """Synthetic data with signal spline and noise spline (for select=True)."""
    rng = np.random.default_rng(42)
    n = 500
    x1 = rng.uniform(18, 80, n)
    x2 = rng.uniform(0, 10, n)  # noise
    mu = np.exp(-0.5 + 0.01 * (x1 - 40) ** 2 / 100)
    y = rng.poisson(mu)
    sample_weight = np.ones(n)
    X = pd.DataFrame({"signal": x1, "noise": x2})
    return X, y, sample_weight


class _LevelTwoRecorder:
    enabled_level = 2

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    def append_jsonl(self, name: str, payload: dict[str, object]) -> None:
        assert name == "pirls"
        self.rows.append(payload)


def _count_gram_decompositions(monkeypatch) -> list:
    """Record every Gram decomposition the direct solver takes, in whichever of its modules.

    ``decompose_gram_if_authoritative`` is patched in each module of the
    package that binds it, so a call site that moves between modules is
    still counted.
    """
    import importlib
    import pkgutil

    import superglm.solvers.irls_direct as package
    from superglm.solvers import rank

    original = rank.decompose_gram_if_authoritative
    calls: list = []

    def counted(matrix, *args, **kwargs):
        calls.append(matrix)
        return original(matrix, *args, **kwargs)

    for info in pkgutil.iter_modules(package.__path__):
        module = importlib.import_module(f"{package.__name__}.{info.name}")
        if getattr(module, "decompose_gram_if_authoritative", None) is original:
            monkeypatch.setattr(module, "decompose_gram_if_authoritative", counted)
    return calls


def _force_constant_working_rows(monkeypatch, response, weights=None):
    """Every PIRLS solve sees the same working rows, whatever the state.

    The solve is then a function of ``(W, z)`` alone, so its second iteration
    returns the first one's coefficients bit for bit on any BLAS: a forced
    float64 fixed point.  For Gaussian/identity ``z = y`` is the working
    response ``eta + (y - eta)`` without its rounding.
    """
    from dataclasses import replace

    import superglm.solvers.irls_direct._fit as irls_direct

    real = irls_direct.coefficient_working_rows

    def constant_rows(**kwargs):
        rows = real(**kwargs)
        return replace(
            rows,
            response=np.array(response, dtype=np.float64),
            weights=rows.weights if weights is None else np.array(weights, dtype=np.float64),
        )

    monkeypatch.setattr(irls_direct, "coefficient_working_rows", constant_rows)


def _force_unresolved_score(monkeypatch, *, resolved=False):
    """The capped score reads twice the bar (a fit to rounding), the floor-resolved one is real.

    Returns the list of the real verdicts read at ``resolve_cap = inf``.
    """
    import math
    from dataclasses import replace

    import superglm.solvers.irls_direct._fit as irls_direct

    real = irls_direct.penalized_mode_residual
    floor_verdicts: list[float] = []

    def residual(**kwargs):
        result = real(**kwargs)
        if math.isinf(kwargs["resolve_cap"]):
            floor_verdicts.append(result.ratio())
            return result
        return replace(
            result,
            relative=np.full_like(result.relative, 2.0 * result.bar),
            bar_effective=np.full_like(result.bar_effective, result.bar),
            resolved=resolved,
        )

    monkeypatch.setattr(irls_direct, "penalized_mode_residual", residual)
    return floor_verdicts


# ── Basic solver tests ─────────────────────────────────────────
def _within_a_newton_step_of_the_intercept_mle(result, y, offset) -> bool:
    """Whether an intercept-only Poisson/log fit iterated to its maximum, to its last step's square.

    The maximum is ``log(sum(y) / sum(exp(offset)))``.  Newton's method (Fisher
    scoring, on the canonical link) leaves an error of about half its last
    step squared, so the fit is within that step squared, plus rounding.
    """
    log = result.iteration_log
    if len(log) < 2:
        return False
    mle = np.log(y.sum() / np.exp(offset).sum())
    last_step = log[-1].intercept - log[-2].intercept
    return abs(result.intercept - mle) <= last_step**2 + 64 * np.finfo(float).eps * abs(mle)


def _fit_on_a_face_that_cancels_its_heavy_rows():
    """A Gaussian fit whose face cancels its heavy rows, its weights, and its face's rounding allowance.

    Two rows of weight ``1e34`` are ``v = (9, 7, 7)`` and ``-v``.  They ask for
    ``v'beta = -1`` against the binding row ``v'beta >= 0``.  Six unit rows,
    ``I`` and ``-I``, carry weight 1, and ``S = I``.  The exact face
    ``null(v)`` cancels the heavy rows.  The computed face is ``null(v)`` to
    within ``u``, which at a row scale of ``1e17`` leaves the heavy rows a
    projection ``c`` of order 100, inside its own rounding.  The light rows
    give the face the curvature ``2I``, so for every ``c`` the face fit's
    influence is ``I - (cc' + 3I)^-1``.  The weighted mean is zero, and its
    rounding is below half an ulp of the heavy rows' entries.  The face's
    Gram is refused by its formation bound, so the factor decides the face
    whatever the rounding.

    The allowance: each projected row is within ``gamma_(p + T + 3) |a|' |Z|``
    of its projection, so ``|c|`` is at most that for the heavy rows.  The
    factorisation's backward error, ``gamma ||B||_F``, moves each of the
    face's 2 directions by at most twice that over ``sigma_min(B) >=
    sqrt(3)`` (Wedin).
    """
    from superglm._roundoff import gamma
    from superglm.distributions import Gaussian
    from superglm.links import IdentityLink
    from superglm.solvers.irls_direct import fit_irls_direct

    v = np.array([9.0, 7.0, 7.0])
    X = np.vstack((v, -v, np.eye(3), -np.eye(3)))
    y = np.array([-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    weights = np.array([1e34, 1e34, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    constraint = LinearConstraintSet(A=v[None, :], b=np.zeros(1))
    result, _ = fit_irls_direct(
        DesignMatrix([DenseGroupMatrix(X)], n=8, p=3),
        y,
        weights,
        Gaussian(),
        IdentityLink(),
        [GroupSlice("x", 0, 3, constraints=constraint)],
        lambda2=0.0,
        S_override=np.eye(3),
        weight_semantics="frequency",
    )
    assert result.rank_info.face.shape == (3, 2)
    assert result.rank_info.face_augmented.method == "qr_svd"
    n, p, width = 8, 3, 2
    heavy = np.sqrt(2.0) * gamma(p + 4) * np.sqrt(weights[0]) * np.sum(np.abs(v))
    slack = 2 * width * gamma(n + width) * (heavy + np.sqrt(3.0 * width)) / np.sqrt(3.0)
    return result, weights, slack


class TestDirectSolverBasic:
    def test_state_evaluation_accepts_in_place_custom_link(self):
        """Custom link methods may mutate writable arrays supplied by the solver."""
        from superglm.distributions import Poisson
        from superglm.solvers.irls_state import _evaluate_irls_state

        class InPlaceLogLink:
            def link(self, mu):
                return np.log(mu)

            def inverse(self, eta):
                eta[...] = np.exp(eta)
                return eta

            def deriv(self, mu):
                return 1.0 / mu

            def deriv_inverse(self, eta):
                return np.exp(eta)

        x = np.linspace(-1.0, 1.0, 12)
        dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=len(x), p=1)
        state = _evaluate_irls_state(
            dm,
            np.ones_like(x),
            np.ones_like(x),
            Poisson(),
            InPlaceLogLink(),
            np.zeros_like(x),
            np.array([0.25]),
            0.0,
        )

        assert np.all(np.isfinite(state.mu))
        assert not state.eta.flags.writeable
        assert not state.mu.flags.writeable

    def test_can_skip_rank_metadata_for_intermediate_reml_fit(self, monkeypatch):
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink
        from superglm.solvers.irls_direct import fit_irls_direct

        x = np.linspace(-1.0, 1.0, 40)
        y = 1.0 + 0.5 * x
        dm = DesignMatrix(
            [DenseGroupMatrix(np.column_stack((x, x)))],
            n=len(y),
            p=2,
        )
        groups = [GroupSlice(name="x", start=0, end=2)]
        common = {
            "X": dm,
            "y": y,
            "weights": np.ones_like(y),
            "family": Gaussian(),
            "link": IdentityLink(),
            "groups": groups,
            "lambda2": 0.0,
            "max_iter": 5,
            "return_xtwx": True,
            "S_override": 0.25 * np.eye(2),
        }

        retained, retained_inverse, retained_gram = fit_irls_direct(
            **common, weight_semantics="frequency"
        )
        assert retained.rank_info is not None
        assert retained.rank_info.data.rank == 1
        assert retained.rank_info.augmented.rank == 2

        monkeypatch.setattr(
            np.linalg,
            "eigh",
            lambda _matrix: pytest.fail("intermediate fit should skip data-rank spectrum"),
        )
        intermediate, intermediate_inverse, intermediate_gram = fit_irls_direct(
            **common,
            compute_rank_info=False,
            weight_semantics="frequency",
        )

        assert intermediate.rank_info is None
        np.testing.assert_allclose(intermediate.beta, retained.beta)
        assert intermediate.intercept == pytest.approx(retained.intercept)
        assert intermediate.deviance == pytest.approx(retained.deviance)
        assert intermediate.effective_df == pytest.approx(retained.effective_df)
        assert intermediate.phi == pytest.approx(retained.phi)
        assert intermediate.log_det_H == pytest.approx(retained.log_det_H)
        assert intermediate.converged is retained.converged
        assert intermediate.n_iter == retained.n_iter
        np.testing.assert_allclose(intermediate_inverse, retained_inverse)
        np.testing.assert_allclose(intermediate_gram, retained_gram)

    def test_reml_geometry_is_the_full_intercept_profiled_hessian(self):
        """The REML inverse/logdet contract includes the unpenalized intercept."""
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink
        from superglm.solvers.irls_direct import fit_irls_direct

        x = np.linspace(-1.3, 1.7, 31)
        X = np.column_stack((x + 7.0, x**2 - 4.0))
        y = 0.4 + 0.8 * x - 0.2 * x**2
        penalty = np.diag([0.7, 1.4])
        dm = DesignMatrix([DenseGroupMatrix(X)], n=len(y), p=2)
        groups = [GroupSlice(name="x", start=0, end=2)]

        result, slope_inverse, raw_gram = fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones_like(y),
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=1.0,
            S_override=penalty,
            return_xtwx=True,
            weight_semantics="frequency",
        )

        augmented_penalty = np.zeros((3, 3))
        augmented_penalty[1:, 1:] = penalty
        augmented_design = np.column_stack((np.ones(len(y)), X))
        full_hessian = augmented_design.T @ augmented_design + augmented_penalty
        expected_full_inverse = np.linalg.inv(full_hessian)

        np.testing.assert_allclose(raw_gram, X.T @ X, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            slope_inverse,
            expected_full_inverse[1:, 1:],
            rtol=1e-12,
            atol=1e-12,
        )
        assert result.log_det_H == pytest.approx(np.linalg.slogdet(full_hessian)[1], rel=1e-12)
        assert result.reml_hessian_rank == 3

        shifted = X + np.array([-11.0, 5.5])
        shifted_result, shifted_inverse, _ = fit_irls_direct(
            X=DesignMatrix([DenseGroupMatrix(shifted)], n=len(y), p=2),
            y=y,
            weights=np.ones_like(y),
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=1.0,
            S_override=penalty,
            return_xtwx=True,
            weight_semantics="frequency",
        )
        assert shifted_result.log_det_H == pytest.approx(result.log_det_H, rel=1e-12)
        np.testing.assert_allclose(shifted_inverse, slope_inverse, rtol=1e-12, atol=1e-12)

    def test_reml_hessian_rank_excludes_unidentified_unpenalized_aliases(self):
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink
        from superglm.solvers.irls_direct import fit_irls_direct

        x = np.linspace(-1.0, 1.0, 24)
        X = np.column_stack((x, x))
        result, _, _ = fit_irls_direct(
            X=DesignMatrix([DenseGroupMatrix(X)], n=len(x), p=2),
            y=0.5 + x,
            weights=np.ones_like(x),
            family=Gaussian(),
            link=IdentityLink(),
            groups=[GroupSlice(name="aliased", start=0, end=2)],
            lambda2=0.0,
            S_override=np.zeros((2, 2)),
            return_xtwx=True,
            weight_semantics="frequency",
        )

        assert result.reml_hessian_rank == 2  # intercept plus one identifiable slope

    def test_reml_working_system_avoids_rebuilding_one_step_crossproducts(self, monkeypatch):
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Poisson
        from superglm.links import LogLink

        x = np.linspace(-1.0, 1.0, 60)
        y = np.array([0.0, 1.0, 0.0, 2.0, 1.0] * 12)
        initial_mu = np.full_like(y, np.mean(y), dtype=float)
        initial_deviance = float(np.sum(Poisson().deviance_unit(y, initial_mu)))

        class CountingPoisson(Poisson):
            def __init__(self):
                self.deviance_calls = 0

            def deviance_unit(self, y, mu):
                self.deviance_calls += 1
                return super().deviance_unit(y, mu)

        family = CountingPoisson()
        dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=len(y), p=1)
        groups = [GroupSlice(name="x", start=0, end=1)]
        original_build = irls_direct.build_centered_system
        build_calls = 0

        def counted_build(**kwargs):
            nonlocal build_calls
            build_calls += 1
            return original_build(**kwargs)

        monkeypatch.setattr(irls_direct, "build_centered_system", counted_build)

        result, inverse, gram = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones_like(y),
            family=family,
            link=LogLink(),
            groups=groups,
            lambda2=0.25,
            max_iter=1,
            return_xtwx=True,
            compute_rank_info=False,
            _return_working_system=True,
            _compute_fit_statistics=False,
            _deviance_init=initial_deviance,
            weight_semantics="frequency",
        )

        assert build_calls == 1
        assert result.rank_info is None
        # Stats-skipping fits poison the unevaluated statistics so accidental
        # publication fails visibly instead of presenting 0 EDF or unit
        # dispersion as if either had been computed.
        assert np.isnan(result.effective_df)
        assert np.isnan(result.phi)
        assert family.deviance_calls == 1
        assert np.all(np.isfinite(result.beta))
        assert np.all(np.isfinite(inverse))
        assert np.all(np.isfinite(gram))

    def test_reml_working_system_decomposes_its_hessian_once(self, monkeypatch):
        """The finaliser reads the decomposition the solve took of the same frozen Hessian."""
        from superglm.distributions import Poisson
        from superglm.links import LogLink
        from superglm.solvers.irls_direct import fit_irls_direct
        from superglm.solvers.rank import decompose_gram

        rng = np.random.default_rng(3)
        raw = rng.normal(size=(200, 4))
        y = rng.poisson(np.exp(0.2 * raw[:, 0])).astype(float)
        dm = DesignMatrix([DenseGroupMatrix(raw)], n=len(y), p=raw.shape[1])
        groups = [GroupSlice(name="x", start=0, end=raw.shape[1])]
        decomposed = _count_gram_decompositions(monkeypatch)
        cache: dict = {}
        result, inverse, _ = fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones_like(y),
            family=Poisson(),
            link=LogLink(),
            groups=groups,
            lambda2=0.25,
            max_iter=1,
            return_xtwx=True,
            compute_rank_info=False,
            _return_working_system=True,
            _compute_fit_statistics=False,
            cache_out=cache,
            weight_semantics="frequency",
        )

        hessian = cache["centered_hessian"]
        assert len(decomposed) == 1 and decomposed[0] is hessian
        fresh = decompose_gram(hessian)
        scale = np.linalg.norm(fresh.pseudo_inverse(), ord=1)
        tolerance = 64 * raw.shape[1] * np.finfo(float).eps * scale * np.linalg.cond(hessian)
        np.testing.assert_allclose(inverse, fresh.pseudo_inverse(), rtol=0.0, atol=tolerance)
        assert result.reml_hessian_rank == 1 + fresh.rank

    def test_fit_statistics_read_the_inverse_the_reml_geometry_formed(self, monkeypatch):
        """One pseudo-inverse per finalise: the EDF trace reads the REML geometry's."""
        from superglm.distributions import Poisson
        from superglm.links import LogLink
        from superglm.solvers import rank
        from superglm.solvers.irls_direct import fit_irls_direct

        rng = np.random.default_rng(4)
        raw = rng.normal(size=(200, 4))
        y = rng.poisson(np.exp(0.2 * raw[:, 0])).astype(float)
        dm = DesignMatrix([DenseGroupMatrix(raw)], n=len(y), p=raw.shape[1])
        groups = [GroupSlice(name="x", start=0, end=raw.shape[1])]
        original = rank.RankDecomposition.pseudo_inverse
        formed = []

        def counted(self):
            formed.append(self)
            return original(self)

        monkeypatch.setattr(rank.RankDecomposition, "pseudo_inverse", counted)
        cache: dict = {}
        result, _ = fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones_like(y),
            family=Poisson(),
            link=LogLink(),
            groups=groups,
            lambda2=0.25,
            compute_rank_info=False,
            cache_out=cache,
            weight_semantics="frequency",
        )

        assert len(formed) == 1
        hessian, data_gram = cache["centered_hessian"], cache["centered_XtWX"]
        expected = 1.0 + np.trace(np.linalg.solve(hessian, data_gram))
        tolerance = 64 * raw.shape[1] * np.finfo(float).eps * np.linalg.cond(hessian)
        assert result.effective_df == pytest.approx(expected, rel=tolerance)

    def test_scop_candidate_can_skip_unused_generic_reml_decomposition(self, monkeypatch):
        """A private SCOP candidate may omit geometry replaced by its joint Hessian."""
        import superglm.solvers.irls_direct._finalise as irls_finalise
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink

        x = np.linspace(-1.0, 1.0, 80)
        raw = np.column_stack((x, x**2, x**3))
        y = 0.3 + 0.8 * x - 0.2 * x**2
        dm = DesignMatrix([DenseGroupMatrix(raw)], n=len(y), p=raw.shape[1])
        groups = [GroupSlice(name="x", start=0, end=raw.shape[1])]
        common = {
            "X": dm,
            "y": y,
            "weights": np.ones_like(y),
            "family": Gaussian(),
            "link": IdentityLink(),
            "groups": groups,
            "lambda2": 0.25,
            "max_iter": 3,
            "return_xtwx": True,
        }

        decomposition_calls = 0

        # A terminal decomposition the candidate fit skips is skipped whether
        # or not the retained fit would have had to certify it against the
        # observation factor.
        def _counting(name):
            original = getattr(irls_finalise, name)

            def counted(matrix, *args, **kwargs):
                nonlocal decomposition_calls
                decomposition_calls += 1
                return original(matrix, *args, **kwargs)

            return counted

        # The data rank's entry point (``rank.decide_data_rank``) counts too,
        # and so does every Gram decomposition, in whichever module takes it.
        gram_calls = _count_gram_decompositions(monkeypatch)
        monkeypatch.setattr(irls_finalise, "decide_data_rank", _counting("decide_data_rank"))
        retained, _, _ = irls_direct.fit_irls_direct(**common, weight_semantics="frequency")
        retained_geometry_calls = decomposition_calls + len(gram_calls)
        assert retained.rank_info is not None

        with pytest.raises(
            ValueError,
            match="requires rank metadata and fit statistics to be disabled",
        ):
            irls_direct.fit_irls_direct(
                **common, _compute_reml_geometry=False, weight_semantics="frequency"
            )

        decomposition_calls = 0
        gram_calls.clear()
        candidate, omitted_inverse, candidate_gram = irls_direct.fit_irls_direct(
            **common,
            compute_rank_info=False,
            _compute_fit_statistics=False,
            _compute_reml_geometry=False,
            weight_semantics="frequency",
        )

        # The retained fit's REML slope decomposition is its last solve's (a
        # Gaussian identity Hessian is one object every iteration), so the
        # candidate skips the coefficient and data-rank decompositions.
        assert retained_geometry_calls - (decomposition_calls + len(gram_calls)) == 2
        assert omitted_inverse.shape == (0, 0)
        assert candidate.log_det_H is None
        assert candidate.reml_hessian_rank is None
        assert candidate.rank_info is None
        assert np.isnan(candidate.effective_df)
        assert np.isnan(candidate.phi)
        assert np.all(np.isfinite(candidate_gram))

    def test_skips_extrema_scans_when_diagnostics_disabled(self, monkeypatch):
        import superglm.solvers.irls_direct._fit as irls_direct
        import superglm.solvers.irls_direct._recorder as irls_recorder
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink

        x = np.linspace(-1.0, 1.0, 20)
        X_raw = x[:, None]
        y = 1.0 + 0.5 * x
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=len(y), p=1)
        groups = [GroupSlice(name="x", start=0, end=1)]

        class NumpyExtremaSpy:
            def __init__(self, delegate):
                self._delegate = delegate
                self.min_calls = 0
                self.max_calls = 0

            def __getattr__(self, name):
                return getattr(self._delegate, name)

            def min(self, *args, **kwargs):
                self.min_calls += 1
                return self._delegate.min(*args, **kwargs)

            def max(self, *args, **kwargs):
                self.max_calls += 1
                return self._delegate.max(*args, **kwargs)

        original_stats = irls_direct._positive_working_weight_stats
        stats_calls = 0

        def counting_stats(W):
            nonlocal stats_calls
            stats_calls += 1
            return original_stats(W)

        extrema_spy = NumpyExtremaSpy(np)
        monkeypatch.setattr(irls_direct, "_positive_working_weight_stats", counting_stats)
        # the fit and its recorder, which takes the extrema
        monkeypatch.setattr(irls_direct, "np", extrema_spy)
        monkeypatch.setattr(irls_recorder, "np", extrema_spy)

        irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones_like(y),
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=0.0,
            max_iter=1,
            record_diagnostics=False,
            weight_semantics="frequency",
        )

        assert stats_calls == 1
        assert extrema_spy.min_calls == 0
        assert extrema_spy.max_calls == 0

    def test_level_two_recorder_keeps_extrema_without_iteration_diagnostics(self):
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink

        x = np.linspace(-1.0, 1.0, 20)
        X_raw = x[:, None]
        y = 1.0 + 0.5 * x
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=len(y), p=1)
        groups = [GroupSlice(name="x", start=0, end=1)]
        recorder = _LevelTwoRecorder()

        irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones_like(y),
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=0.0,
            max_iter=1,
            record_diagnostics=False,
            debug_recorder=recorder,
            weight_semantics="frequency",
        )

        assert len(recorder.rows) == 1
        assert {
            "eta_min_unclipped",
            "eta_max_unclipped",
            "working_eta_min_unclipped",
            "working_eta_max_unclipped",
        } <= recorder.rows[0].keys()

    def test_level_two_recorder_decision_is_frozen_before_iterations(self):
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink

        class ChangingLevelRecorder(_LevelTwoRecorder):
            def __init__(self) -> None:
                super().__init__()
                self.level_reads = 0

            @property
            def enabled_level(self) -> int:
                self.level_reads += 1
                return 2 if self.level_reads <= 2 else 1

        x = np.linspace(-1.0, 1.0, 20)
        X_raw = x[:, None]
        y = 1.0 + 0.5 * x
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=len(y), p=1)
        groups = [GroupSlice(name="x", start=0, end=1)]
        recorder = ChangingLevelRecorder()

        result, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones_like(y),
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=0.0,
            max_iter=2,
            tol=0.0,
            record_diagnostics=False,
            debug_recorder=recorder,
            weight_semantics="frequency",
        )

        assert result.n_iter == 2
        assert len(recorder.rows) == 2
        assert recorder.level_reads == 1

    def test_one_step_return_xtwx_returns_h_inverse_and_gram(self):
        """A one-step fit with ``return_xtwx`` returns the final H inverse and weighted Gram."""
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Poisson
        from superglm.links import LogLink

        rng = np.random.default_rng(321)
        n = 120
        X_raw = np.column_stack([rng.normal(size=n), rng.normal(size=n)])
        eta = -0.1 + X_raw @ np.array([0.2, -0.15])
        y = rng.poisson(np.exp(eta)).astype(float)
        weights = np.ones(n)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=2)
        groups = [GroupSlice(name="x", start=0, end=2)]

        result, H_inv, XtWX = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=weights,
            family=Poisson(),
            link=LogLink(),
            groups=groups,
            lambda2=0.1,
            max_iter=1,
            return_xtwx=True,
            weight_semantics="frequency",
        )

        assert result.n_iter == 1
        assert H_inv.shape == (2, 2)
        assert XtWX.shape == (2, 2)

    def test_safe_decompose_h_uses_unpivoted_cholesky_for_spd(self, monkeypatch):
        import superglm.solvers.irls_direct._fit as irls_direct

        rng = np.random.default_rng(11)
        A = rng.standard_normal((6, 6))
        H = A @ A.T + np.eye(6)

        def fail_svd(*args, **kwargs):
            raise AssertionError("SVD should not be used for SPD fast path")

        monkeypatch.setattr(irls_direct.np.linalg, "svd", fail_svd)

        H_inv, log_det, cholesky_ok = irls_direct._safe_decompose_H(H)

        np.testing.assert_allclose(H_inv, np.linalg.inv(H), rtol=1e-10, atol=1e-10)
        assert log_det == pytest.approx(np.linalg.slogdet(H)[1], abs=1e-10)
        assert cholesky_ok

    def test_gram_decomposition_uses_cholesky_for_spd(self, monkeypatch):
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.solvers.rank import decompose_gram

        rng = np.random.default_rng(13)
        A = rng.standard_normal((6, 6))
        M = A @ A.T + np.eye(6)
        rhs = rng.standard_normal(6)

        def fail_svd(*args, **kwargs):
            raise AssertionError("SVD should not be used for SPD fast path")

        monkeypatch.setattr(irls_direct.np.linalg, "svd", fail_svd)

        decomposition = decompose_gram(M)

        np.testing.assert_allclose(
            decomposition.solve(rhs), np.linalg.solve(M, rhs), rtol=1e-10, atol=1e-10
        )
        assert decomposition.pre_truncation_condition > 0
        assert decomposition.method in {"cholesky", "pivoted_cholesky"}

    def test_constant_weight_fit_reuses_weighted_gram(self, monkeypatch):
        """Gaussian identity fits reuse X'WX across IRLS iterations."""
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink

        rng = np.random.default_rng(123)
        n = 80
        X_raw = np.column_stack(
            [
                rng.normal(size=n),
                rng.normal(size=n),
            ]
        )
        weights = rng.uniform(0.5, 2.0, size=n)
        y = 1.3 + X_raw @ np.array([0.4, -0.25]) + rng.normal(scale=0.05, size=n)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=2)
        groups = [GroupSlice(name="x", start=0, end=2)]

        original_centered = irls_direct.build_centered_system
        centered_calls = 0

        def counting_centered_system(*args, **kwargs):
            nonlocal centered_calls
            centered_calls += 1
            return original_centered(*args, **kwargs)

        monkeypatch.setattr(irls_direct, "build_centered_system", counting_centered_system)

        result, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=weights,
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=0.0,
            max_iter=5,
            tol=1e-12,
            weight_semantics="frequency",
        )

        assert result.n_iter > 1
        assert centered_calls == 1

    def test_constant_weight_cache_preserves_solution(self, monkeypatch):
        """Reusing X'WX does not change the fitted coefficients."""
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink

        rng = np.random.default_rng(456)
        n = 90
        X_raw = np.column_stack(
            [
                rng.normal(size=n),
                rng.normal(size=n),
                rng.normal(size=n),
            ]
        )
        weights = rng.uniform(0.5, 2.0, size=n)
        y = 0.8 + X_raw @ np.array([0.2, -0.35, 0.5]) + rng.normal(scale=0.1, size=n)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=3)
        groups = [GroupSlice(name="x", start=0, end=3)]

        cached, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=weights,
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=0.0,
            max_iter=5,
            tol=1e-12,
            weight_semantics="frequency",
        )

        monkeypatch.setattr(FamilyLinkPair, "constant_fisher_weight", None)
        uncached, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=weights,
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=0.0,
            max_iter=5,
            tol=1e-12,
            weight_semantics="frequency",
        )

        np.testing.assert_allclose(cached.beta, uncached.beta, rtol=0, atol=1e-12)
        assert cached.intercept == pytest.approx(uncached.intercept, abs=1e-12)
        assert cached.deviance == pytest.approx(uncached.deviance, abs=1e-12)

    def test_poisson_sqrt_reuses_constant_weighted_gram(self, monkeypatch):
        """Exact Poisson/sqrt Fisher weights reuse X'WX without changing the fit."""
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Poisson
        from superglm.links import SqrtLink

        rng = np.random.default_rng(20260804)
        n = 160
        x = np.linspace(-1.0, 1.0, n)
        X_raw = np.column_stack((x, x**2))
        offset = 0.12 * np.sin(2.0 * x)
        eta = 1.4 + 0.25 * x - 0.08 * x**2 + offset
        y = rng.poisson(eta**2).astype(np.float64)
        weights = rng.uniform(0.5, 2.0, size=n)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=2)
        groups = [GroupSlice(name="x", start=0, end=2)]

        original_centered = irls_direct.build_centered_system
        centered_calls = 0

        def counting_centered_system(*args, **kwargs):
            nonlocal centered_calls
            centered_calls += 1
            return original_centered(*args, **kwargs)

        assert pair_of(Poisson(), SqrtLink()).constant_fisher_weight is not None
        monkeypatch.setattr(irls_direct, "build_centered_system", counting_centered_system)
        cached, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=weights,
            family=Poisson(),
            link=SqrtLink(),
            groups=groups,
            lambda2=0.0,
            offset=offset,
            max_iter=20,
            tol=1e-10,
            direct_solve="gram",
            weight_semantics="frequency",
        )
        cached_centered_calls = centered_calls

        monkeypatch.setattr(FamilyLinkPair, "constant_fisher_weight", None)
        uncached, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=weights,
            family=Poisson(),
            link=SqrtLink(),
            groups=groups,
            lambda2=0.0,
            offset=offset,
            max_iter=20,
            tol=1e-10,
            direct_solve="gram",
            weight_semantics="frequency",
        )

        assert cached.n_iter > 1
        assert cached_centered_calls == 1
        assert centered_calls > cached_centered_calls + 1
        np.testing.assert_allclose(cached.beta, uncached.beta, rtol=0.0, atol=1e-12)
        assert cached.intercept == pytest.approx(uncached.intercept, abs=1e-12)
        assert cached.deviance == pytest.approx(uncached.deviance, abs=1e-12)

    def test_poisson_sqrt_constant_weight_cache_is_exact_type_gated(self):
        from superglm.distributions import Poisson
        from superglm.links import SqrtLink

        class DerivedPoisson(Poisson):
            pass

        class DerivedSqrtLink(SqrtLink):
            pass

        assert pair_of(DerivedPoisson(), SqrtLink()).constant_fisher_weight is None
        assert pair_of(Poisson(), DerivedSqrtLink()).constant_fisher_weight is None

    def test_sqrt_null_shortcut_skips_only_unused_terminal_working_rows(self, monkeypatch):
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Poisson
        from superglm.links import SqrtLink

        offset = np.tile([-0.4, -0.2, 0.0, 0.2, 0.4], 12)
        y = np.tile([1.0, 2.0, 4.0, 3.0, 1.0], 12)
        weights = np.linspace(0.5, 1.5, len(y))
        dm = DesignMatrix([], n=len(y), p=0)
        original_rows = irls_direct.coefficient_working_rows
        row_calls = 0

        def counted_rows(*args, **kwargs):
            nonlocal row_calls
            row_calls += 1
            return original_rows(*args, **kwargs)

        monkeypatch.setattr(irls_direct, "coefficient_working_rows", counted_rows)
        shortcut, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=weights,
            family=Poisson(),
            link=SqrtLink(),
            groups=[],
            lambda2=0.0,
            offset=offset,
            max_iter=100,
            tol=1e-10,
            direct_solve="gram",
            compute_rank_info=False,
            _return_working_system=True,
            _compute_fit_statistics=False,
            _compute_reml_geometry=False,
            weight_semantics="frequency",
        )
        shortcut_row_calls = row_calls

        ordinary, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=weights,
            family=Poisson(),
            link=SqrtLink(),
            groups=[],
            lambda2=0.0,
            offset=offset,
            max_iter=100,
            tol=1e-10,
            direct_solve="gram",
            compute_rank_info=False,
            _compute_fit_statistics=False,
            _compute_reml_geometry=False,
            weight_semantics="frequency",
        )
        ordinary_row_calls = row_calls - shortcut_row_calls

        assert shortcut_row_calls == shortcut.n_iter
        assert ordinary_row_calls == ordinary.n_iter + 1
        assert shortcut.n_iter == ordinary.n_iter
        assert shortcut.converged == ordinary.converged
        assert shortcut.intercept == ordinary.intercept
        assert shortcut.deviance == ordinary.deviance

    def test_distribution_subclass_cannot_inherit_constant_weight_cache(self, monkeypatch):
        """Behavior-changing family subclasses must rebuild their weighted Gram."""
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Gaussian, Poisson
        from superglm.links import IdentityLink

        class PoissonVarianceGaussian(Gaussian):
            variance = Poisson.variance
            variance_derivative = Poisson.variance_derivative
            variance_second_derivative = Poisson.variance_second_derivative
            deviance_unit = Poisson.deviance_unit

        rng = np.random.default_rng(77)
        n = 200
        x = np.linspace(-1.0, 1.0, n)
        X_raw = np.column_stack((x, x**2))
        mean = 3.0 + 0.8 * x + 0.3 * x**2
        y = rng.poisson(mean).astype(np.float64)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=2)
        groups = [GroupSlice(name="x", start=0, end=2)]
        family = PoissonVarianceGaussian()
        link = IdentityLink()
        original_centered = irls_direct.build_centered_system
        centered_calls = 0

        def counting_centered_system(*args, **kwargs):
            nonlocal centered_calls
            centered_calls += 1
            return original_centered(*args, **kwargs)

        assert pair_of(family, link).constant_fisher_weight is None
        monkeypatch.setattr(irls_direct, "build_centered_system", counting_centered_system)
        actual, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(n),
            family=family,
            link=link,
            groups=groups,
            lambda2=0.0,
            max_iter=50,
            tol=1e-10,
            weight_semantics="frequency",
        )
        assert centered_calls > 1

        monkeypatch.setattr(FamilyLinkPair, "constant_fisher_weight", None)
        reference, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(n),
            family=family,
            link=link,
            groups=groups,
            lambda2=0.0,
            max_iter=50,
            tol=1e-10,
            weight_semantics="frequency",
        )

        assert actual.converged and reference.converged
        np.testing.assert_allclose(actual.beta, reference.beta, rtol=0.0, atol=1e-13)
        assert actual.intercept == pytest.approx(reference.intercept, abs=1e-13)
        assert actual.deviance == pytest.approx(reference.deviance, abs=1e-13)

    def test_gamma_log_reuses_centered_gram_when_working_response_changes(self, monkeypatch):
        """Constant Gamma-log weights must not rebuild the invariant Gram."""
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Gamma
        from superglm.links import LogLink

        rng = np.random.default_rng(458)
        n = 120
        X_raw = rng.normal(size=(n, 3))
        y = rng.gamma(shape=2.0, scale=np.exp(0.2 + X_raw @ np.array([0.1, -0.2, 0.3])) / 2.0)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=3)
        groups = [GroupSlice(name="x", start=0, end=3)]

        original_centered = irls_direct.build_centered_system
        centered_calls = 0

        def counting_centered_system(*args, **kwargs):
            nonlocal centered_calls
            centered_calls += 1
            return original_centered(*args, **kwargs)

        monkeypatch.setattr(irls_direct, "build_centered_system", counting_centered_system)

        profile: dict[str, float | int] = {}
        result, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(n),
            family=Gamma(),
            link=LogLink(),
            groups=groups,
            lambda2=0.1,
            max_iter=4,
            tol=0.0,
            profile=profile,
            weight_semantics="frequency",
        )

        assert result.n_iter == 4
        assert centered_calls == 1
        assert "irls_observed_newton_rescues" not in profile
        assert "irls_observed_newton_iters" not in profile

    def test_gamma_log_mode_score_solve_that_reaches_the_bar_keeps_fisher_and_one_gram(
        self, monkeypatch
    ):
        """A ``mode_score`` Gamma/log solve whose Fisher score reaches the bar never switches.

        The switch to Newton is for a Fisher iteration measured to stall or
        to contract too slowly for its budget.  One that reaches the bar
        keeps Fisher steps, and with them its constant-weight Gram, built
        once.  Mutation check: a rate test that fired on every resolved,
        unconverged score (``rate_exhausts_budget`` returning True) switched
        this solve and rebuilt the Gram on each Newton iteration.
        """
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Gamma
        from superglm.links import LogLink

        rng = np.random.default_rng(458)
        n = 120
        X_raw = rng.normal(size=(n, 3))
        y = rng.gamma(shape=2.0, scale=np.exp(0.2 + X_raw @ np.array([0.1, -0.2, 0.3])) / 2.0)
        original_centered = irls_direct.build_centered_system
        centered_calls = 0

        def counting_centered_system(*args, **kwargs):
            nonlocal centered_calls
            centered_calls += 1
            return original_centered(*args, **kwargs)

        monkeypatch.setattr(irls_direct, "build_centered_system", counting_centered_system)
        profile: dict = {}
        latch = [False]
        result, _ = irls_direct.fit_irls_direct(
            X=DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=3),
            y=y,
            weights=np.ones(n),
            family=Gamma(),
            link=LogLink(),
            groups=[GroupSlice(name="x", start=0, end=3)],
            lambda2=0.1,
            convergence="mode_score",
            profile=profile,
            weight_semantics="frequency",
            _newton_latch=latch,
        )
        assert result.converged
        assert result.n_iter > 2
        assert "irls_fisher_newton_switches" not in profile
        assert "irls_observed_newton_iters" not in profile
        assert latch == [False]
        assert centered_calls == 1

    def test_exact_reml_passes_one_newton_latch_to_every_pirls_solve(self, monkeypatch):
        """One exact Gamma/log REML fit shares a single ``_newton_latch`` across its PIRLS solves.

        The latch is what carries a Newton switch from one solve of the fit
        to the next (bootstrap, candidates, line-search trials), so every
        solve the optimizer makes must hold the same list.  Mutation check:
        dropping ``_newton_latch=newton_latch`` at any call site in
        ``reml.direct`` leaves that solve with ``None``.
        """
        import superglm.reml.direct as reml_direct
        from superglm.features.spline import Spline

        real = reml_direct.fit_irls_direct
        latches: list = []

        def spy(*args, **kwargs):
            latches.append(kwargs.get("_newton_latch"))
            return real(*args, **kwargs)

        monkeypatch.setattr(reml_direct, "fit_irls_direct", spy)
        rng = np.random.default_rng(11)
        n = 600
        x = rng.uniform(0.0, 1.0, n)
        level = rng.choice(["a", "b", "c"], n)
        mu = np.exp(0.5 + np.sin(4.0 * x) + 0.3 * (level == "b"))
        y = rng.gamma(2.0, mu / 2.0)
        model = SuperGLM(
            family="gamma",
            link="log",
            features={"x": Spline(n_knots=8), "c": Categorical()},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit_reml(pd.DataFrame({"x": x, "c": level}), y)
        assert len(latches) >= 3
        assert latches[0] is not None
        assert all(latch is latches[0] for latch in latches)

    def test_gamma_log_switches_to_newton_when_fisher_cannot_reach_the_bar(self):
        """Fisher scoring that contracts too slowly for the budget finishes on Newton steps.

        The response is built so the mode is known (beta = 0.2) and the
        observed information ``y / mu`` is 0.01 on the six high-leverage rows:
        along the slope it is about 0.14 of the Fisher information, so
        Fisher's error map ``1 - F^-1 H`` contracts at about 0.86 an
        iteration and its 100-iteration budget ends short of the bar (before
        the fix: ``max_iter``, not converged).  The resolved score's measured
        rate shows it, and the iterations left take Newton steps.
        """
        from superglm.distributions import Gamma
        from superglm.links import LogLink
        from superglm.solvers.irls_direct import fit_irls_direct

        n, far = 200, 6
        x = np.zeros(n)
        x[:far] = 8.0
        x[far:] = np.linspace(-1.0, 1.0, n - far)
        design = np.column_stack([np.ones(n), x])
        ratio = np.ones(n)
        ratio[:far] = 0.01
        # the near rows take the correction that makes the mode exact
        correction = np.linalg.lstsq(
            design[far:].T, -design[:far].T @ (ratio[:far] - 1.0), rcond=None
        )[0]
        ratio[far:] = 1.0 + correction
        assert np.all(ratio > 0.0)
        y = ratio * np.exp(1.0 + 0.2 * x)
        profile: dict = {}
        result, _ = fit_irls_direct(
            X=DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1),
            y=y,
            weights=np.ones(n),
            family=Gamma(),
            link=LogLink(),
            groups=[GroupSlice(name="x", start=0, end=1)],
            lambda2=0.0,
            convergence="mode_score",
            profile=profile,
            weight_semantics="frequency",
        )
        assert result.converged
        assert profile["irls_fisher_newton_switches"] == 1
        np.testing.assert_allclose(result.beta, [0.2], rtol=1e-7)

        # One REML fit's later solves start where the switch left them: a set
        # latch begins on Newton steps, and a switching solve sets it.
        def solve(latch, profile):
            return fit_irls_direct(
                X=DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1),
                y=y,
                weights=np.ones(n),
                family=Gamma(),
                link=LogLink(),
                groups=[GroupSlice(name="x", start=0, end=1)],
                lambda2=0.0,
                convergence="mode_score",
                profile=profile,
                weight_semantics="frequency",
                _newton_latch=latch,
            )[0]

        latch = [False]
        solve(latch, {})
        assert latch == [True]
        latched: dict = {}
        started = solve(latch, latched)
        assert started.converged
        assert "irls_fisher_newton_switches" not in latched
        assert latched["irls_observed_newton_iters"] == started.n_iter < result.n_iter

    def test_a_switch_on_a_stagnated_score_takes_newton_steps_judged_afresh(self, monkeypatch):
        """The Gamma/log switch that stagnation triggers goes on to Newton steps, on a new history.

        The fixture is the slow-Fisher one above.  Until the switch the capped
        score is forced to twice the bar, resolved, and the rate test never
        fires, so Fisher's score stagnates after the window and the switch is
        the stagnation's; from the switch on the score is the real one.  The
        stagnation that triggered the switch must not end the solve, and the
        Newton iterates' ratios must not join Fisher's flat history: a Newton
        iterate is resolved and above the bar before the last, and a history
        still holding Fisher's ratios would call it stagnated.  Mutation
        checks: keeping ``score_stagnated`` ended the solve at the switch, and
        keeping the ratios at that Newton iterate, neither converged.
        """
        import math
        from dataclasses import replace

        import superglm.solvers.irls_direct._convergence as irls_direct_convergence
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Gamma
        from superglm.links import LogLink

        n, far = 200, 6
        x = np.zeros(n)
        x[:far] = 8.0
        x[far:] = np.linspace(-1.0, 1.0, n - far)
        design = np.column_stack([np.ones(n), x])
        ratio = np.ones(n)
        ratio[:far] = 0.01
        correction = np.linalg.lstsq(
            design[far:].T, -design[:far].T @ (ratio[:far] - 1.0), rcond=None
        )[0]
        ratio[far:] = 1.0 + correction
        y = ratio * np.exp(1.0 + 0.2 * x)

        real_residual = irls_direct.penalized_mode_residual
        real_switch = irls_direct._IRLSDirectCurvaturePolicy.switch_to_newton
        switched: list[bool] = []
        newton_scores: list[tuple[float, bool]] = []

        def residual(**kwargs):
            result = real_residual(**kwargs)
            capped = math.isfinite(kwargs["resolve_cap"])
            if switched:
                if capped:
                    newton_scores.append((result.ratio(), result.resolved))
                return result
            if not capped:
                return result
            return replace(
                result,
                relative=np.full_like(result.relative, 2.0 * result.bar),
                bar_effective=np.full_like(result.bar_effective, result.bar),
                resolved=True,
            )

        def switch(self, recorder):
            switched.append(True)
            real_switch(self, recorder)

        monkeypatch.setattr(irls_direct, "penalized_mode_residual", residual)
        monkeypatch.setattr(irls_direct._IRLSDirectCurvaturePolicy, "switch_to_newton", switch)
        monkeypatch.setattr(irls_direct_convergence, "rate_exhausts_budget", lambda *_args: False)
        profile: dict = {}
        result, _ = irls_direct.fit_irls_direct(
            X=DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1),
            y=y,
            weights=np.ones(n),
            family=Gamma(),
            link=LogLink(),
            groups=[GroupSlice(name="x", start=0, end=1)],
            lambda2=0.0,
            convergence="mode_score",
            profile=profile,
            weight_semantics="frequency",
        )
        assert profile["irls_fisher_newton_switches"] == 1
        assert result.converged
        assert result.termination_reason == "converged"
        assert profile["irls_observed_newton_iters"] == len(newton_scores)
        # what made the fresh history matter: an unconverged, resolved Newton score
        assert any(resolved and score > 1.0 for score, resolved in newton_scores[:-1])

    def test_inverse_link_line_search_keeps_every_row_inside_the_domain(self):
        """A Gamma/inverse step that would carry a row to eta <= 0 is halved, not clipped.

        ``stabilize_eta`` would turn a crossing row into a mean of 1e12 whose
        deviance grows only like ``log mu``, so the line search accepted it
        and the row stayed pinned there (before the fix: two rows at
        eta < 0, ``step_rejected``).  Every accepted state now keeps
        ``eta > 0`` on every row, and the fit converges.
        """
        from superglm.distributions import Gamma
        from superglm.links import InverseLink
        from superglm.solvers.irls_direct import fit_irls_direct

        rng = np.random.default_rng(0)
        n = 300
        x = rng.uniform(0.0, 1.0, n)
        y = rng.gamma(0.3, (1.0 / (0.05 + 2.0 * x)) / 0.3)
        columns = np.column_stack([x, x**2])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result, _ = fit_irls_direct(
                X=DesignMatrix([DenseGroupMatrix(columns)], n=n, p=2),
                y=y,
                weights=np.ones(n),
                family=Gamma(),
                link=InverseLink(),
                groups=[GroupSlice(name="x", start=0, end=2)],
                lambda2=0.0,
                convergence="mode_score",
                weight_semantics="frequency",
            )
        eta = result.intercept + columns @ result.beta
        assert np.all(eta > 0.0)
        assert result.converged

    def test_the_fixed_point_stop_reads_the_centred_intercept(self, monkeypatch):
        """A step that moves ``alpha`` but not the raw intercept's reading is not a fixed point.

        A column at 1e8 puts ``|c' beta|`` near 5e7, where the raw intercept
        ``alpha - c' beta`` has a spacing of 7.5e-9, so a start whose
        ``alpha`` is 1e-9 off the solve's own reads the same raw intercept.
        The solve is forced to one answer and the score above its bar, so
        the first iteration moves ``alpha`` by that 1e-9 and leaves ``beta``
        and the raw intercept bitwise unchanged; only the second repeats
        itself.  Mutation check: comparing the raw intercept alone stopped
        on the first iteration.
        """
        import math

        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink
        from superglm.solvers.irls_direct import fit_irls_direct
        from superglm.solvers.mode_score import centred_warm_start

        n = 64
        x = 1e8 + np.random.default_rng(1).uniform(0.0, 1.0, n)
        y = 2.0 + 0.5 * (x - 1e8)
        _force_constant_working_rows(monkeypatch, y)
        floor_verdicts = _force_unresolved_score(monkeypatch)

        def solve(**start):
            return fit_irls_direct(
                X=DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1),
                y=y,
                weights=np.ones(n),
                family=Gaussian(),
                link=IdentityLink(),
                groups=[GroupSlice(name="x", start=0, end=1)],
                lambda2=0.0,
                convergence="mode_score",
                weight_semantics="frequency",
                **start,
            )[0]

        cold = solve()
        assert cold.converged and cold.n_iter == 2
        alpha, centre = centred_warm_start(cold)
        moved = alpha + 1e-9
        assert moved != alpha
        assert moved - math.fsum(centre * cold.beta) == cold.intercept
        warm = solve(
            beta_init=cold.beta.copy(),
            intercept_init=cold.intercept,
            _centred_init=(moved, centre),
        )
        assert warm.centred_intercept == alpha
        assert warm.n_iter == 2
        assert warm.converged
        assert floor_verdicts and max(floor_verdicts) <= 1.0

    def test_a_newton_switch_and_a_fixed_point_in_one_iteration_take_the_newton_step(
        self, monkeypatch
    ):
        """The iteration that switches Gamma/log to Newton is not a fixed point of the new map.

        The working rows are forced constant, so the second iteration repeats
        the first bit for bit, and the rate test is forced to fire on that
        same iteration.  The switch clears the score history; the fixed-point
        stop then wrote its last entry (before the fix: ``IndexError``), and
        would have ended the solve before the Newton map it chose ran.  The
        solve now takes the Newton iteration and stops at its fixed point.
        """
        import superglm.solvers.irls_direct._convergence as irls_direct_convergence
        from superglm.distributions import Gamma
        from superglm.links import LogLink
        from superglm.solvers.irls_direct import fit_irls_direct

        rng = np.random.default_rng(5)
        n = 120
        x = np.linspace(-1.0, 1.0, n)
        y = np.exp(0.5 + 0.3 * x) * rng.gamma(50.0, 1.0 / 50.0, n)
        _force_constant_working_rows(monkeypatch, np.log(y), weights=np.ones(n))
        floor_verdicts = _force_unresolved_score(monkeypatch, resolved=True)
        monkeypatch.setattr(
            irls_direct_convergence,
            "rate_exhausts_budget",
            lambda ratios, window, done, max_iter: done >= 2,
        )
        profile: dict = {}
        result, _ = fit_irls_direct(
            X=DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1),
            y=y,
            weights=np.ones(n),
            family=Gamma(),
            link=LogLink(),
            groups=[GroupSlice(name="x", start=0, end=1)],
            lambda2=0.0,
            convergence="mode_score",
            profile=profile,
            weight_semantics="frequency",
        )
        assert profile["irls_fisher_newton_switches"] == 1
        assert profile["irls_observed_newton_iters"] == 1
        assert result.n_iter == 3
        assert result.converged
        assert floor_verdicts and max(floor_verdicts) <= 1.0

    @pytest.mark.parametrize("convergence", ["deviance", "coefficients"])
    def test_a_rejected_step_is_never_recorded_as_converged(self, monkeypatch, convergence):
        """The iteration that rejects its step records no stop, though its criterion reads zero.

        Every trial is refused, so the retained state is the committed one and
        the criterion reads a change of exactly zero, below any tolerance.  A
        rejected step bounds nothing, so the stop rule vetoes the stop
        (``_IRLSDirectConvergence._criterion``): the iteration's published
        verdict is not converged, and its reason is ``step_rejected``.
        Mutation check: without the veto the trace recorded the rejected
        iteration as converged.
        """
        import superglm.solvers.irls_direct._search as irls_direct_search
        from superglm._fit_trace import MemoryTraceSink, TraceRun
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink
        from superglm.solvers.irls_direct import fit_irls_direct
        from superglm.solvers.irls_state import _IRLSStepDecision

        def reject_every_trial(**_kwargs):
            return _IRLSStepDecision(
                alpha=0.0, step_halvings=20, step_rejected=True, trials_attempted=20
            )

        monkeypatch.setattr(irls_direct_search, "_select_irls_trial", reject_every_trial)
        rng = np.random.default_rng(11)
        n = 60
        x = rng.uniform(-1.0, 1.0, (n, 2))
        y = 0.5 + x @ np.array([0.7, -0.4]) + 0.1 * rng.normal(size=n)
        sink = MemoryTraceSink()
        result, _ = fit_irls_direct(
            DesignMatrix([DenseGroupMatrix(x)], n=n, p=2),
            y,
            np.ones(n),
            Gaussian(),
            IdentityLink(),
            [GroupSlice("x", 0, 2)],
            lambda2=0.1,
            convergence=convergence,
            weight_semantics="frequency",
            trace_run=TraceRun("rejected-step", sink=sink),
        )
        assert not result.converged
        assert result.termination_reason == "step_rejected"
        (decision,) = [e.payload for e in sink.events if e.event_kind == "step_decision"]
        assert decision["step_rejected"]
        assert decision["convergence_value"] == 0.0
        assert not decision["fit_converged"]
        assert decision["termination_reason"] == "step_rejected"

    def test_a_zero_crossing_proposal_takes_the_first_halving_inside_the_domain(self):
        """The line search accepts the first halving that keeps every weighted row at eta > 0.

        The committed state has eta = 1 on every row and the proposal
        ``1 - 3x`` crosses zero for x > 1/3.  The merit is made to accept
        every trial, so only the domain test decides: without it the
        crossing full step is taken; with it alpha = 1/2 (``1 - 1.5x``, still
        crossing for x > 2/3) is refused and alpha = 1/4 accepted.  A row
        with zero weight may sit outside.  Only the two inverse links
        declare the domain.
        """
        from superglm.distributions import Gamma
        from superglm.links import (
            CauchitLink,
            CloglogLink,
            IdentityLink,
            InverseLink,
            InverseSquaredLink,
            LogitLink,
            LogLink,
            NegativeBinomialLink,
            ProbitLink,
            SqrtLink,
        )
        from superglm.solvers.irls_state import _evaluate_irls_state, _select_irls_trial

        n = 41
        x = np.linspace(0.0, 1.0, n)
        dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1)
        y = np.full(n, 0.8)
        weights = np.ones(n)
        weights[-1] = 0.0
        offset = np.zeros(n)
        offset[-1] = -5.0  # a zero-weight row outside the domain throughout

        def state(slope: float):
            return _evaluate_irls_state(
                dm, y, weights, Gamma(), InverseLink(), offset, np.array([slope]), 1.0
            )

        committed, proposal = state(0.0), state(-3.0)
        outside = pair_of(None, InverseLink()).link_domain_violation
        assert outside is not None
        assert not outside(committed.eta_unclipped, weights)
        assert outside(proposal.eta_unclipped, weights)
        evaluated: list[float] = []

        def evaluate(alpha: float):
            evaluated.append(alpha)
            return state(-3.0 * alpha)

        def select(invalid_state):
            evaluated.clear()
            return _select_irls_trial(
                committed=committed,
                proposal=proposal,
                evaluate_state=evaluate,
                invalid_state=invalid_state,
                merit_delta=lambda candidate, base: -1.0,
            )

        assert select(None).alpha == 1.0
        decision = select(lambda candidate: outside(candidate.eta_unclipped, weights))
        assert decision.alpha == 0.25 and decision.step_halvings == 2
        assert not decision.step_rejected
        assert evaluated == [0.5, 0.25]
        assert outside(state(-1.5).eta_unclipped, weights)
        assert not outside(state(-0.75).eta_unclipped, weights)

        from superglm.links import PowerLink

        for bounded_link in (
            InverseSquaredLink(),
            PowerLink(0.5),
            PowerLink(-0.5),
            NegativeBinomialLink(theta=1.0),
        ):
            assert pair_of(None, bounded_link).link_domain_violation is not None
        for link in (
            LogLink(),
            IdentityLink(),
            PowerLink(1.0),
            LogitLink(),
            ProbitLink(),
            CloglogLink(),
            CauchitLink(),
            SqrtLink(),
        ):
            assert pair_of(None, link).link_domain_violation is None

    def test_inverse_link_default_start_is_raised_inside_the_domain(self):
        """A negative offset that puts the default start at eta <= 0 has its intercept raised.

        The default intercept ``1 / mean(y)`` is chosen before the offset, so
        an offset of -10 on 30% of the rows starts them at eta < 0, outside
        the inverse link's domain, where the domain guard is not installed:
        the clipped rows (mean 1e12) are accepted and the state crawls back
        from the clip (before the fix: ``max_iter`` at 20 iterations, every
        such row at eta ~ 1e-6; 45 iterations to converge without a cap).
        The start is now raised until the smallest eta is the default
        intercept, as the log-binomial start is lowered.
        """
        from superglm.distributions import Gamma
        from superglm.links import InverseLink, LogLink
        from superglm.solvers.irls_direct import fit_irls_direct
        from superglm.solvers.irls_state import interior_start_intercept

        rng = np.random.default_rng(0)
        n = 300
        x = rng.uniform(0.0, 1.0, n)
        offset = np.where(rng.uniform(size=n) < 0.3, -10.0, 0.0)
        y = rng.gamma(0.5, (1.0 / (10.5 + x + offset)) / 0.5)
        start = 1.0 / float(np.mean(y))
        assert np.any(start + offset <= 0.0)
        raised = interior_start_intercept(
            Gamma(), InverseLink(), start + offset, np.ones(n), start, level=start
        )
        assert raised == start + 10.0
        # a start already inside, and a link without the domain, are left alone
        assert (
            interior_start_intercept(
                Gamma(), InverseLink(), start + 0 * offset, np.ones(n), start, level=start
            )
            == start
        )
        assert (
            interior_start_intercept(
                Gamma(), LogLink(), start + offset, np.ones(n), start, level=start
            )
            == start
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result, _ = fit_irls_direct(
                X=DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1),
                y=y,
                weights=np.ones(n),
                family=Gamma(),
                link=InverseLink(),
                groups=[GroupSlice(name="x", start=0, end=1)],
                lambda2=0.0,
                offset=offset,
                max_iter=20,
                convergence="mode_score",
                weight_semantics="frequency",
            )
        assert result.converged
        assert np.all(result.intercept + x * result.beta[0] + offset > 0.0)

    def test_identity_link_holds_a_positive_mean_family_to_eta_above_zero(self):
        """Given the family, the identity link's domain is the family's mean space.

        A positive-weight row at ``eta <= 0`` is outside it for every family
        ``clip_mu`` floors, and a binomial row at ``eta >= 1`` as well;
        Gaussian means are not held, and the link alone keeps no domain.
        """
        from superglm.distributions import (
            Binomial,
            Gamma,
            Gaussian,
            NegativeBinomial,
            Poisson,
            Tweedie,
        )
        from superglm.links import IdentityLink

        for family in (Poisson(), Gamma(), Tweedie(p=1.5), NegativeBinomial(theta=2.0)):
            outside = pair_of(family, IdentityLink()).link_domain_violation
            assert outside is not None
            assert outside(np.array([0.5, 0.0]), np.array([1.0, 1.0]))
            assert not outside(np.array([0.5, -1.0]), np.array([1.0, 0.0]))
        outside = pair_of(Binomial(), IdentityLink()).link_domain_violation
        assert outside(np.array([0.5, 1.0]), np.array([1.0, 1.0]))
        assert not outside(np.array([0.5, 1.5]), np.array([1.0, 0.0]))
        assert pair_of(Gaussian(), IdentityLink()).link_domain_violation is None
        assert pair_of(None, IdentityLink()).link_domain_violation is None

    def test_an_identity_subclass_keeps_the_domain_of_its_own_inverse(self):
        """The domain is ``inverse(eta) > 0``, not ``eta > 0``, for a link that shifts it.

        ``mu = eta + 1`` is the identity link with an offset of 1, so the fit
        must match that one: both form ``eta`` then add 1, and both start from
        the same mean, 1.5, so they agree to a few roundings. Mutation: held
        to ``eta > 0`` (as ec377777 did), every mean is pinned above 1, the
        deviance is 4.1% higher and the means differ by up to 74%.
        """
        from superglm.distributions import Poisson
        from superglm.links import IdentityLink
        from superglm.solvers.irls_direct import fit_irls_direct

        class ShiftedIdentity(IdentityLink):
            def link(self, mu):
                return mu - 1.0

            def inverse(self, eta):
                return eta + 1.0

        outside = pair_of(Poisson(), ShiftedIdentity()).link_domain_violation
        assert not outside(np.array([-0.5]), np.ones(1))
        assert outside(np.array([-1.0]), np.ones(1))

        n = 300
        x = np.linspace(-1.0, 1.0, n)
        y = np.random.default_rng(3).poisson(1.5 + x).astype(float)
        dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1)
        fits = []
        for link, shift in ((ShiftedIdentity(), 0.0), (IdentityLink(), 1.0)):
            result, _ = fit_irls_direct(
                X=dm,
                y=y,
                weights=np.ones(n),
                family=Poisson(),
                link=link,
                groups=[GroupSlice(name="x", start=0, end=1)],
                lambda2=0.0,
                offset=np.full(n, shift),
                intercept_init=0.5,
                weight_semantics="frequency",
            )
            fits.append(link.inverse(result.intercept + x * result.beta[0] + shift))
        assert np.min(fits[0]) < 1.0
        np.testing.assert_allclose(fits[0], fits[1], rtol=1e-12)

    def test_an_identity_subclass_may_write_its_inverse_in_place(self):
        """The domain guard evaluates a custom inverse on its own copy of ``eta``.

        A state's ``eta`` is read-only; an inverse that writes into its argument
        computes the same means as ``IdentityLink``, so the two fits run the
        same arithmetic and agree to a few roundings.  Mutation: the guard
        passing the state's array raises ``ValueError: output array is
        read-only``.
        """
        from superglm.distributions import Poisson
        from superglm.links import IdentityLink
        from superglm.solvers.irls_direct import fit_irls_direct

        class InPlaceIdentity(IdentityLink):
            def inverse(self, eta):
                return np.multiply(eta, 1.0, out=eta)

        n = 300
        x = np.linspace(-1.0, 1.0, n)
        y = np.random.default_rng(3).poisson(1.5 + x).astype(float)
        dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1)
        fits = []
        for link in (InPlaceIdentity(), IdentityLink()):
            result, _ = fit_irls_direct(
                X=dm,
                y=y,
                weights=np.ones(n),
                family=Poisson(),
                link=link,
                groups=[GroupSlice(name="x", start=0, end=1)],
                lambda2=0.0,
                weight_semantics="frequency",
            )
            assert result.converged
            fits.append(result.intercept + x * result.beta[0])
        np.testing.assert_allclose(fits[0], fits[1], rtol=1e-12)

    def test_identity_link_poisson_line_search_keeps_every_mean_positive(self):
        """A Poisson/identity step that would carry a row to ``mu = eta <= 0`` is halved.

        ``clip_mu`` floors such a row at ``1e-50``, where a row without events
        has deviance ``2 mu``, about zero, and Fisher weight ``1 / mu = 1e50``.
        Mutation: without the identity link's domain (and before the fix) the
        fit reports convergence with 32 rows at ``eta < 0``, the lowest at
        ``-0.192``.  The maximum likelihood estimate here is on the boundary,
        so the fit only approaches it; every published mean stays positive up
        to the rounding of forming ``eta``.
        """
        from superglm._roundoff import gamma
        from superglm.distributions import Poisson
        from superglm.links import IdentityLink
        from superglm.solvers.irls_direct import fit_irls_direct
        from superglm.solvers.mode_score import linear_predictor

        rng = np.random.default_rng(0)
        n = 300
        x = rng.uniform(0.0, 1.0, n)
        y = rng.poisson(np.maximum(0.01, 3.0 * x - 0.5)).astype(float)
        columns = np.column_stack([x, x**2])
        dm = DesignMatrix([DenseGroupMatrix(columns)], n=n, p=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result, _ = fit_irls_direct(
                X=dm,
                y=y,
                weights=np.ones(n),
                family=Poisson(),
                link=IdentityLink(),
                groups=[GroupSlice(name="x", start=0, end=2)],
                lambda2=0.0,
                convergence="mode_score",
                weight_semantics="frequency",
            )
        eta = linear_predictor(dm, result, None)
        reach = abs(result.intercept) + np.abs(columns) @ np.abs(result.beta)
        assert np.all(eta >= -gamma(4) * reach), float(np.min(eta))

    def test_a_warm_start_outside_the_link_domain_is_raised_inside(self):
        """A caller's Gamma/inverse warm start at ``eta <= 0`` starts inside the domain.

        The step halving keeps states inside only from a state inside, so a
        warm start outside was never guarded.  Mutation: left where it is (as
        before the fix), the first step is rejected and the fit returns the
        warm start itself, 216 of 300 rows at ``eta <= 0``.
        """
        from superglm.distributions import Gamma
        from superglm.links import InverseLink
        from superglm.solvers.irls_direct import fit_irls_direct
        from superglm.solvers.mode_score import linear_predictor

        rng = np.random.default_rng(0)
        n = 300
        x = rng.uniform(0.0, 1.0, n)
        y = rng.gamma(2.0, (1.0 / (1.0 + 2.0 * x)) / 2.0)
        dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result, _ = fit_irls_direct(
                X=dm,
                y=y,
                weights=np.ones(n),
                family=Gamma(),
                link=InverseLink(),
                groups=[GroupSlice(name="x", start=0, end=1)],
                lambda2=0.0,
                beta_init=np.array([-3.0]),
                intercept_init=1.0,
                convergence="mode_score",
                weight_semantics="frequency",
            )
        assert result.converged
        assert np.all(linear_predictor(dm, result, None) > 0.0)

    def test_gamma_log_keeps_fisher_scoring_while_steps_are_accepted(self):
        """Accepted Fisher steps must not trigger a clock-based curvature switch."""
        from superglm.distributions import Gamma
        from superglm.links import LogLink
        from superglm.solvers.irls_direct import fit_irls_direct

        rng = np.random.default_rng(122)
        n = 500
        p = 3
        X_raw = rng.normal(size=(n, p))
        beta = rng.normal(scale=1.2, size=p)
        mu = np.exp(np.clip(0.2 + X_raw @ beta, -4.0, 4.0))
        y = rng.gamma(shape=0.2, scale=mu / 0.2)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=p)
        groups = [GroupSlice(name="x", start=0, end=p)]

        fisher, _ = fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(n),
            family=Gamma(),
            link=LogLink(),
            groups=groups,
            lambda2=0.0,
            tol=1e-10,
            _use_observed_newton=False,
            weight_semantics="frequency",
        )
        profile = {}
        controlled, controlled_inverse = fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(n),
            family=Gamma(),
            link=LogLink(),
            groups=groups,
            lambda2=0.0,
            tol=1e-10,
            profile=profile,
            weight_semantics="frequency",
        )

        assert controlled.n_iter == fisher.n_iter
        assert "irls_observed_newton_rescues" not in profile
        assert "irls_observed_newton_iters" not in profile
        np.testing.assert_allclose(controlled.beta, fisher.beta, rtol=0, atol=0)
        assert controlled.intercept == fisher.intercept
        assert controlled.deviance == fisher.deviance
        centered_X = X_raw - np.mean(X_raw, axis=0)
        expected_fisher_inverse = np.linalg.inv(centered_X.T @ centered_X)
        np.testing.assert_allclose(
            controlled_inverse,
            expected_fisher_inverse,
            rtol=2e-12,
            atol=2e-13,
        )

    def test_tweedie_log_takes_observed_newton_steps_from_the_first_iteration(self):
        """Tweedie/log PIRLS is full Newton throughout: quadratic, not Fisher's linear rate."""
        from superglm._tweedie import generate_tweedie_cpg
        from superglm.distributions import Tweedie
        from superglm.links import LogLink
        from superglm.solvers.irls_direct import fit_irls_direct

        rng = np.random.default_rng(1818)
        n = 4000
        X_raw = rng.normal(size=(n, 3))
        mu = np.exp(0.3 + X_raw @ np.array([0.4, -0.3, 0.2]))
        # p near 2 has many small positive responses and the slowest Fisher
        # contraction: observed/Fisher row curvature is (2-p) + (p-1) y/mu.
        y = generate_tweedie_cpg(n, mu, 1.8, 1.8, rng=rng)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=3)
        groups = [GroupSlice(name="x", start=0, end=3)]

        def fit(use_observed_newton: bool):
            profile: dict[str, float | int] = {}
            result, _ = fit_irls_direct(
                X=dm,
                y=y,
                weights=np.ones(n),
                family=Tweedie(1.8),
                link=LogLink(),
                groups=groups,
                lambda2=0.0,
                tol=1e-10,
                convergence="coefficients",
                profile=profile,
                _use_observed_newton=use_observed_newton,
                weight_semantics="frequency",
            )
            return result, profile

        newton, newton_profile = fit(True)
        fisher, fisher_profile = fit(False)

        assert newton.converged and fisher.converged
        # Every iteration, the first included, used the observed rows.
        assert newton_profile["irls_observed_newton_iters"] == newton.n_iter
        assert "irls_observed_newton_iters" not in fisher_profile
        assert newton.n_iter < fisher.n_iter

        # Both stop on a last step s with |s_i| <= tol max(1, |b_i|). Near the mode
        # Fisher scoring maps the error by G = I - F^-1 H (F, H the Fisher and
        # observed information), so the error left after s is -(H^-1 F - I) s;
        # Newton's is second order in s. Each fixed point also rounds by F^-1
        # times the rounding of A'Wz, eps log2(n) sum |A| W |z|.
        design = np.column_stack([np.ones(n), X_raw])
        coefficients = np.r_[newton.intercept, newton.beta]
        mu_hat = np.exp(design @ coefficients)
        fisher_w = mu_hat ** (2.0 - 1.8)
        observed_w = mu_hat ** (1.0 - 1.8) * ((2.0 - 1.8) * mu_hat + 0.8 * y)
        fisher_info = design.T @ (fisher_w[:, None] * design)
        observed_info = design.T @ (observed_w[:, None] * design)
        contraction = np.linalg.solve(observed_info, fisher_info) - np.eye(4)
        step_bound = 1e-10 * np.abs(contraction) @ np.maximum(1.0, np.abs(coefficients))
        working = np.log(mu_hat) + (y - mu_hat) / mu_hat
        eps = np.finfo(np.float64).eps
        rounded = eps * np.log2(n) * np.abs(design).T @ np.abs(fisher_w * working)
        round_off = 2.0 * np.abs(np.linalg.inv(fisher_info)) @ rounded
        gap = np.abs(coefficients - np.r_[fisher.intercept, fisher.beta])
        np.testing.assert_array_less(gap, step_bound + round_off)

    @pytest.mark.parametrize("pair", ["nb2_log", "probit", "cloglog"])
    def test_concave_observed_pairs_take_observed_newton_steps_from_the_first_iteration(self, pair):
        """NB2/log, probit and cloglog PIRLS is full Newton throughout, as Tweedie/log's is.

        Their observed rows are never negative (NB2/log: w theta mu (y + theta)
        / (mu + theta)^2; probit and cloglog: log-concave CDFs and complements,
        Pratt 1981) and their Fisher weights vary, so Fisher scoring buys no
        Gram reuse and converges only linearly.
        """
        from scipy.special import ndtr

        from superglm.distributions import Binomial, NegativeBinomial
        from superglm.links import CloglogLink, LogLink, ProbitLink
        from superglm.solvers.irls_direct import fit_irls_direct

        rng = np.random.default_rng(1819)
        n = 4000
        X_raw = rng.normal(size=(n, 3))
        slopes = np.array([1.0, -0.8, 0.6])
        theta = 0.5

        def nb2_rows(eta, y):
            mu = np.exp(eta)
            fisher = theta * mu / (mu + theta)
            observed = theta * mu * (y + theta) / (mu + theta) ** 2
            return fisher, observed, eta + (y - mu) / mu

        def probit_rows(eta, y):
            cdf, pdf = ndtr(eta), np.exp(-0.5 * eta**2) / np.sqrt(2.0 * np.pi)
            l1, l0 = pdf / cdf, pdf / (1.0 - cdf)
            observed = y * l1 * (l1 + eta) + (1.0 - y) * l0 * (l0 - eta)
            return pdf**2 / (cdf * (1.0 - cdf)), observed, eta + (y - cdf) / pdf

        def cloglog_rows(eta, y):
            t = np.exp(eta)
            mu, dmu = -np.expm1(-t), t * np.exp(-t)
            r, s = t / np.expm1(t), t / mu  # the event row's score and 1 + its curvature / r
            observed = y * r * (s - 1.0) + (1.0 - y) * t
            return dmu**2 / (mu * (1.0 - mu)), observed, eta + (y - mu) / dmu

        family, link, rows = {
            "nb2_log": (NegativeBinomial(theta=theta), LogLink(), nb2_rows),
            "probit": (Binomial(), ProbitLink(), probit_rows),
            "cloglog": (Binomial(), CloglogLink(), cloglog_rows),
        }[pair]
        if pair == "nb2_log":
            mu_true = np.exp(0.2 + X_raw @ slopes)
            y = rng.negative_binomial(theta, theta / (theta + mu_true)).astype(float)
        elif pair == "probit":
            y = (rng.uniform(size=n) < ndtr(0.2 + X_raw @ slopes)).astype(float)
        else:
            # fitted eta stays below the mean guard's 2.7, so no row is clipped
            y = (rng.uniform(size=n) < -np.expm1(-np.exp(-1.0 + X_raw @ slopes / 2))).astype(float)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=3)
        groups = [GroupSlice(name="x", start=0, end=3)]

        def fit(use_observed_newton: bool):
            profile: dict[str, float | int] = {}
            result, _ = fit_irls_direct(
                X=dm,
                y=y,
                weights=np.ones(n),
                family=family,
                link=link,
                groups=groups,
                lambda2=0.0,
                tol=1e-10,
                convergence="coefficients",
                profile=profile,
                _use_observed_newton=use_observed_newton,
                weight_semantics="frequency",
            )
            return result, profile

        newton, newton_profile = fit(True)
        fisher, fisher_profile = fit(False)

        assert newton.converged and fisher.converged
        # Every iteration, the first included, used the observed rows.
        assert newton_profile.get("irls_observed_newton_iters", 0) == newton.n_iter
        assert "irls_observed_newton_iters" not in fisher_profile
        assert newton.n_iter < fisher.n_iter

        # Both stop on a last step within tol, and land on one mode: Fisher's
        # error left after its last step s is -(H^-1 F - I) s, and each fixed
        # point rounds by F^-1 times the rounding of A'Wz (the Tweedie test's bound).
        design = np.column_stack([np.ones(n), X_raw])
        coefficients = np.r_[newton.intercept, newton.beta]
        fisher_w, observed_w, working = rows(design @ coefficients, y)
        assert np.all(observed_w > 0.0)
        fisher_info = design.T @ (fisher_w[:, None] * design)
        observed_info = design.T @ (observed_w[:, None] * design)
        contraction = np.linalg.solve(observed_info, fisher_info) - np.eye(4)
        step_bound = 1e-10 * np.abs(contraction) @ np.maximum(1.0, np.abs(coefficients))
        eps = np.finfo(np.float64).eps
        rounded = eps * np.log2(n) * np.abs(design).T @ np.abs(fisher_w * working)
        round_off = 2.0 * np.abs(np.linalg.inv(fisher_info)) @ rounded
        gap = np.abs(coefficients - np.r_[fisher.intercept, fisher.beta])
        np.testing.assert_array_less(gap, step_bound + round_off)

    @staticmethod
    def _one_slope_fit(x, y, offset, family, link, weights=None, **options):
        """``fit_irls_direct`` on an intercept and one slope; the result and its profile."""
        from superglm.solvers.irls_direct import fit_irls_direct

        n, profile = len(y), {}
        result, _ = fit_irls_direct(
            X=DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1),
            y=y,
            weights=np.ones(n) if weights is None else weights,
            family=family,
            link=link,
            groups=[GroupSlice(name="x", start=0, end=1)],
            lambda2=0.0,
            offset=offset,
            profile=profile,
            weight_semantics="frequency",
            **options,
        )
        return result, profile

    @staticmethod
    def _newton_distance(x, score, curvature):
        """The exact Newton step from ``coefficients``: the score over the observed curvature."""
        design = np.column_stack([np.ones(len(x)), x])
        return np.linalg.solve(design.T @ (curvature[:, None] * design), design.T @ score)

    @pytest.mark.parametrize(("theta", "offset"), [(10.0, 10.0), (1.0, 20.0), (10.0, 90.0)])
    def test_nb2_newton_steps_from_a_far_offset_reach_the_mode(self, theta, offset):
        """NB2/log Newton steps from a start an offset puts far above the data reach the mode.

        The observed information is ``(y + theta) / (mu + theta)`` times Fisher's,
        so from ``mu >> y + theta`` the full Newton step crosses the predictor
        range (to a mean of 1e-18 at offset 10, onto the guard at 90).  The
        damped step of the row's self-concordance (Sun & Tran-Dinh 2019,
        Theorem 2; ``damped_newton_step``) keeps every step a descent, and
        the fit reaches the mode in fewer iterations than Fisher scoring.
        """
        from superglm.distributions import NegativeBinomial
        from superglm.links import LogLink

        rng = np.random.default_rng(7)
        x = rng.normal(size=100)
        y = np.tile([0.0, 1.0, 2.0, 4.0], 25)
        options = {"tol": 1e-10, "convergence": "coefficients"}
        family = NegativeBinomial(theta=theta)
        newton, profile = self._one_slope_fit(
            x, y, np.full(100, offset), family, LogLink(), **options
        )
        fisher, _ = self._one_slope_fit(
            x, y, np.full(100, offset), family, LogLink(), _use_observed_newton=False, **options
        )
        assert newton.converged and fisher.converged
        assert profile.get("irls_observed_newton_iters", 0) == newton.n_iter < fisher.n_iter
        coefficients = np.r_[newton.intercept, newton.beta]
        mu = np.exp(coefficients[0] + coefficients[1] * x + offset)
        step = self._newton_distance(
            x,
            theta * (y - mu) / (mu + theta),
            theta * mu * (y + theta) / (mu + theta) ** 2,
        )
        # the coefficient stop's last relative step bounds a quadratic rate's error
        np.testing.assert_array_less(
            np.abs(step), 10 * 1e-10 * np.maximum(1.0, np.abs(coefficients))
        )

    @pytest.mark.pins_behaviour
    def test_an_nb2_solve_compares_every_step(self):
        """Pins that an NB2 solve compares short steps too against the damped step's bound.

        The second step's largest predictor move is 0.955.  Taken whole without comparison, as a
        logit step with ``b <= 1`` is, three iterations leave the fitted mean at 1.000256 instead
        of converging to 1.0 within ``1e-6``.  Mutation: set ``compare_every_step=False`` in
        ``irls_direct._search.damped_newton_step``.
        """
        from superglm.distributions import NegativeBinomial

        y = np.tile([0.0, 1.0, 2.0, 1.0], 10)
        frame, offset = pd.DataFrame(index=range(40)), np.full(40, np.log(0.5))
        model = SuperGLM(family=NegativeBinomial(theta=10.0), features={}, selection_penalty=0.0)
        model.fit(frame, y, offset=offset, max_iter=3)
        assert model.result.converged
        assert model.predict(frame, offset=offset).mean() == pytest.approx(1.0, abs=1e-6)

    @pytest.mark.parametrize("route", ["plain", "exact", "binned", "selection"])
    def test_a_yes_no_fit_reaches_a_small_group_the_start_gets_wrong(self, route):
        """A binomial logit fit reaches a rare category whose outcomes oppose the starting rate.

        Nine rows in one category hold one positive and eight negatives beside a 99% positive rate
        elsewhere. From the common start, the full Newton step for that category's coefficient
        throws those rows to the far side while still lowering the deviance a little, so comparing
        deviances alone does not stop it; damping keeps every step a descent so the fit converges
        across all four solver routes and matches the unpenalised category's actual total at the
        mode. Mutation: remove ``(Binomial, LogitLink)`` from ``_NEWTON_SELF_CONCORDANCE``.
        """
        rng = np.random.default_rng(1)
        n, small = 4000, slice(0, 9)
        x, g = rng.uniform(0, 1, n), rng.choice(list("abcde"), n).astype(object)
        g[small] = "rare"
        eta = 4.5 + 3 * (x - 0.5) + np.where(g == "b", 1.0, 0) - np.where(g == "c", 1.0, 0)
        y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
        y[small] = np.r_[1.0, np.zeros(8)]
        frame = pd.DataFrame({"x": x, "g": g.astype(str)})
        model = SuperGLM(
            family="binomial",
            features={"x": Spline(k=8), "g": Categorical()},
            selection_penalty=1e-4 if route == "selection" else 0.0,
            discrete=route == "binned",
        )
        if route in ("plain", "selection"):
            converged = model.fit(frame, y).result.converged
        else:
            converged = model.fit_reml(frame, y).reml_diagnostics()["converged"]
        predicted = model.predict(frame)
        assert converged and model.result.clip_rows == "working"  # no row is held at the mode
        assert predicted.mean() == pytest.approx(y.mean(), abs=1e-6)
        assert predicted[small].sum() == pytest.approx(1.0, abs=0.01)

    @pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
    def test_a_yes_no_smooth_that_almost_separates_the_outcomes_converges(self, discrete):
        """A binomial logit smooth over a near-threshold with two exceptions converges under REML.

        Tested on both exact and binned REML routes. Because logit fits read held rows from the
        likelihood from the first iteration, the mode score reaches the convergence certificate
        instead of stalling at the clip's false score (unfixed code ended ``score_stagnated`` on
        both routes). Mutation: drop ``note_solve`` from ``_IRLSDirectClipOverlay``.
        """
        rng = np.random.default_rng(7)
        x = np.sort(rng.uniform(-1, 1, 200))
        y = (x > 0.3).astype(float)
        y[rng.choice(np.flatnonzero(x < 0.1), 2, replace=False)] = 1.0
        frame = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="binomial",
            features={"x": Spline(k=8)},
            selection_penalty=0.0,
            discrete=discrete,
        ).fit_reml(frame, y)
        result = model.result
        assert model.reml_diagnostics()["converged"] and result.converged
        eta = model._dm.matvec(np.asarray(result.beta)) + result.intercept
        assert np.ptp(eta) > 20 and result.clip_rows == "likelihood"
        exact = 2.0 * float(np.sum(np.logaddexp(0.0, (1.0 - 2.0 * y) * eta)))
        assert result.deviance == pytest.approx(exact, rel=1e-9)
        assert model.predict(frame).mean() == pytest.approx(y.mean(), abs=1e-9)

    @pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
    def test_a_smoothing_search_solves_an_eventless_level_to_its_own_mode(self, discrete):
        """A smoothing search solves an eventless random-effect level to its penalised mode.

        Three levels of 40 rows under a fixed ridge penalty of ``1e-10``, with level ``"a"``
        holding 40 non-events.  At the penalised maximum, near predictor -24, the level's score
        (40 times its predicted probability) equals the ridge pull (``-1e-10 * beta[0]``).
        Because REML reads ``log|H|`` at the mode, its solves keep every held row's exact score
        (unfixed code stops near -17).  Mutation: allow rows to settle under ``mode_score`` in
        ``_IRLSDirectClipOverlay`` (the level then stops near -20, uncertified).
        """
        ridge = 1e-10
        y = np.concatenate([np.zeros(40), np.tile([0.0, 1.0], 40)])
        frame = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 40)})
        model = SuperGLM(
            family="binomial",
            features={"g": RandomEffect(lambda_policy=LambdaPolicy.fixed(ridge))},
            selection_penalty=0.0,
            discrete=discrete,
        ).fit_reml(frame, y)
        beta = np.asarray(model.result.beta)
        eta = model._dm.matvec(beta) + model.result.intercept
        assert model.result.converged
        assert 40.0 * np.exp(eta[0]) == pytest.approx(-ridge * beta[0], rel=1e-3)

    @pytest.mark.pins_behaviour
    def test_a_selection_fit_reaches_one_event_repeated_many_times(self):
        """Pins that a selection-penalised logit fit with a heavily weighted event converges.

        One event of frequency weight 100,000 among 237 rows with one penalised slope on the
        proximal BCD route. With step damping alone and held rows still read at the clip, this
        fit ended ``clip_held`` far from the maximum; reading held rows from the likelihood from
        the first iteration preserves convergence at the mode. Mutation: drop ``note_solve`` from
        ``_fit_pirls_inner``.
        """
        rng = np.random.default_rng(32)
        x = rng.normal(size=240)
        y = (rng.uniform(size=240) < 1 / (1 + np.exp(2 - 0.8 * x))).astype(float)
        y[1:4] = [1.0, 1.0, 0.0]
        weights = np.resize([1.0, 2.0, 3.0, 5.0], 240)
        weights[1] = 100000.0
        rows = slice(1, 238)
        frame = pd.DataFrame({"x": x[rows]})
        model = SuperGLM(
            family="binomial",
            features={"x": Numeric()},
            selection_penalty=0.03,
            weight_semantics="frequency",
        ).fit(frame, y[rows], sample_weight=weights[rows])
        assert model.result.converged
        gap = np.average(model.predict(frame) - y[rows], weights=weights[rows])
        assert gap == pytest.approx(0.0, abs=1e-8)
        assert model.result.deviance == pytest.approx(3334.53, abs=0.01)

    @pytest.mark.parametrize("convergence", ["mode_score", "coefficients"])
    def test_a_perfectly_separated_logit_solve_ends_by_itself(self, convergence):
        """A perfectly separated logit solve stops once its deviance falls to float64 eps.

        With no finite maximum, each further step moves the slope while lowering a deviance
        already at or below ``eps``.  A ``coefficients`` solve ends converged there, while a
        ``mode_score`` solve ends ``score_stagnated`` (not converged), both well before the
        iteration limit.  Mutation: drop the ``_objective_vanished`` stop from
        ``_IRLSDirectConvergence._criterion``; both solves then exhaust ``max_iter``.
        """
        from superglm.distributions import Binomial
        from superglm.links import LogitLink
        from superglm.solvers.irls_direct import fit_irls_direct

        x = np.linspace(-1.0, 1.0, 40)
        y = (x > 0.0).astype(float)
        dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=40, p=1)
        result, _ = fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(40),
            family=Binomial(),
            link=LogitLink(),
            groups=[GroupSlice(name="x", start=0, end=1, weight=1.0, penalized=False)],
            lambda2=0.0,
            max_iter=200,
            convergence=convergence,
            separation="ignore",
            weight_semantics="prior",
        )
        ends = {"coefficients": (True, "converged"), "mode_score": (False, "score_stagnated")}
        assert (result.converged, result.termination_reason) == ends[convergence]
        assert result.n_iter < 60
        assert result.deviance <= np.finfo(np.float64).eps

    @pytest.mark.pins_behaviour
    def test_a_coefficient_stop_reaches_the_mean_whatever_the_weights_unit(self):
        """Pins that tiny prior weights do not stop a coefficient solve on its first iteration.

        Eight rows, half events, each carry prior weight ``1e-17`` with one row at offset -25.
        The whole deviance starts below float64 ``eps`` even though nothing is separated;
        ``_objective_vanished`` also compares the penalised objective against ``eps`` times the
        total prior weight, so the ``coefficients`` solve reaches the mode (predicted mean 0.5).
        Mutation: drop the total prior weight check from ``_objective_vanished``; the solve then
        ends on iteration one at a mean of about ``0.465``.
        """
        x, y = np.tile([0.0, 1.0], 4), np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0])
        frame, offset = pd.DataFrame({"x": x}), np.r_[-25.0, np.zeros(7)]
        model = SuperGLM(family="binomial", features={"x": Numeric()}, selection_penalty=0.0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "convergence='coefficients' is experimental")
            model.fit(
                frame, y, sample_weight=np.full(8, 1e-17), offset=offset, convergence="coefficients"
            )
        assert model.result.converged
        assert model.predict(frame, offset=offset).mean() == pytest.approx(0.5, abs=1e-6)

    def test_an_nb2_row_past_the_guard_is_damped_by_its_guarded_move(self):
        """An NB2 step is damped by its guarded move; a logit step is damped by its full move.

        The log link's guard holds the predictor at -80.  A row at -78 whose proposal lands at
        -1078 moves only 2 inside the guard, below the damped reach ``ln(1 + 1000)`` (about
        6.91), so an NB2 step (``compare_every_step=True``) is left undamped.  A logit fit
        reads the likelihood past its ``-20`` guard, so the same 1000-unit move from -18 is
        damped to ``ln(1 + 1000) / 1000``.  Mutation: drop the ``compare_every_step`` branch
        that recomputes ``gap`` in ``irls_state.damped_newton_step``; the NB2 step is then
        damped too.
        """
        from superglm.distributions import Binomial, NegativeBinomial
        from superglm.links import LogitLink, LogLink
        from superglm.solvers.irls_state import _evaluate_irls_state, damped_newton_step

        dm = DesignMatrix([DenseGroupMatrix(np.array([[0.0], [1.0]]))], n=2, p=1)

        def step(family, link, start, **options):
            here, there = (
                _evaluate_irls_state(
                    dm, np.zeros(2), np.ones(2), family, link, np.zeros(2), np.array([slope]), 0.0
                )
                for slope in (start, start - 1000.0)
            )
            return damped_newton_step(
                1.0, np.ones(2), np.ones(2), here, there, np.zeros_like, **options
            )

        assert step(NegativeBinomial(theta=2.0), LogLink(), -78.0, compare_every_step=True) is None
        fraction, _ = step(Binomial(), LogitLink(), -18.0)
        assert fraction == pytest.approx(np.log1p(1000.0) / 1000.0, rel=1e-12)

    def test_a_damped_logit_step_lowers_the_deviance_by_what_it_proves(self):
        """The damped logit Newton bound with ``M = 1`` holds on random binomial problems.

        Checks Sun & Tran-Dinh (2019, Theorem 2): a damped step lowers the deviance by at least
        the promised amount, and a full step whose largest predictor move is at most 1 returns
        ``None`` and lowers the deviance by at least ``2 * (3 - e)`` times the squared Newton
        decrement (``(3 - e)`` in half-deviance units).
        """
        from superglm.distributions import Binomial
        from superglm.links import LogitLink
        from superglm.solvers.irls_state import _evaluate_irls_state, damped_newton_step

        rng = np.random.default_rng(0)
        damped, full = 0, 0
        for trial in range(80):
            n = 40
            X = np.column_stack([np.ones(n), rng.normal(size=n)])
            # half the outcomes are drawn at the start itself, so their step is short
            start = rng.normal(size=2) * (3.0 if trial % 2 else 0.2)
            chance = rng.uniform(0.05, 0.95) if trial % 2 else 1 / (1 + np.exp(-X @ start))
            y = (rng.random(n) < chance).astype(float)
            dm = DesignMatrix([DenseGroupMatrix(X[:, 1:])], n=n, p=1)

            def state(coefficients):
                return _evaluate_irls_state(
                    dm,
                    y,
                    np.ones(n),
                    Binomial(),
                    LogitLink(),
                    np.zeros(n),
                    coefficients[1:],
                    float(coefficients[0]),
                )

            mu = 1 / (1 + np.exp(-X @ start))
            W = mu * (1 - mu)
            step = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (y - mu))
            here, there = state(start), state(start + step)
            decrement = float(np.sum(W * (X @ step) ** 2))
            choice = damped_newton_step(1.0, np.ones(n), W, here, there, np.zeros_like)
            if np.max(np.abs(X @ step)) <= 1.0:
                assert choice is None
                full += 1
                promised, end = 2 * (3 - np.e) * decrement, there
            else:
                assert choice is not None
                damped += 1
                promised, end = choice[1], state(start + choice[0] * step)
            assert here.deviance - end.deviance >= promised * (1 - 1e-9) - 1e-10
        assert damped >= 10 and full >= 10

    def test_a_stop_on_a_guard_pinned_state_needs_the_newton_decrement(self, monkeypatch):
        """A deviance stop where the guard pins every row is not convergence.

        The full Newton step on the unguarded rows from offset 90 lands every
        row on the lower predictor guard, where the deviance is flat; the next
        accepted trial changes it by nothing while the step's own model
        predicts a decrease of order the deviance.  Forced here by switching
        the damping off (``_change_stop_uncertified``).
        """
        import superglm.solvers.irls_direct._search as search
        from superglm.distributions import NegativeBinomial
        from superglm.links import LogLink

        monkeypatch.setattr(search, "damped_newton_step", lambda *args: None)
        rng = np.random.default_rng(7)
        x = rng.normal(size=100)
        y = np.tile([0.0, 1.0, 2.0, 4.0], 25)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result, _ = self._one_slope_fit(
                x, y, np.full(100, 90.0), NegativeBinomial(theta=10.0), LogLink()
            )
        assert np.abs(result.intercept) > 1e30  # pinned, far past the guard
        assert not result.converged
        assert result.termination_reason != "converged"

    def test_a_change_stop_on_a_damped_nb2_step_needs_the_newton_decrement(self, monkeypatch):
        """A change stop on a damped NB2 step, far from the mode, is not convergence.

        From offset 10 the full Newton step crosses the predictor range, so the
        fit takes the damped fraction ``ln(1 + b) / b``, ``b`` the largest
        predictor move.  The row of weight 1e-30 at ``x = 1e10`` sets it, about
        5e-12, and the deviance changes by 2e-9 of itself while the step's model
        predicts 200 times the deviance; the fit stopped converged there at a
        deviance of 4,690.  Forced here by shrinking the first damped fraction a
        thousandfold (``_change_stop_uncertified``).  The fit reaches the mode
        Fisher scoring finds.
        """
        import superglm.solvers.irls_direct._search as search
        from superglm.distributions import NegativeBinomial
        from superglm.links import LogLink

        damped_from, shrunk = search.damped_newton_step, []

        def shrink_first(fit, committed, proposal):
            damped = damped_from(fit, committed, proposal)
            if shrunk or damped is None:
                return damped
            shrunk.append(damped[0])
            return damped[0] * 1e-3, damped[1]

        monkeypatch.setattr(search, "damped_newton_step", shrink_first)
        x = np.r_[np.tile([-1.0, 0.0, 1.0], 10), 1e10]
        y = np.r_[np.tile([0.0, 1.0, 4.0], 10), 1.0]
        weights = np.r_[np.ones(30), 1e-30]
        offset, family = np.full(31, 10.0), NegativeBinomial(theta=10.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result, _ = self._one_slope_fit(x, y, offset, family, LogLink(), weights=weights)
            mode, _ = self._one_slope_fit(
                x,
                y,
                offset,
                family,
                LogLink(),
                weights=weights,
                _use_observed_newton=False,
                tol=1e-13,
                convergence="coefficients",
                max_iter=400,
            )
        assert shrunk and shrunk[0] < 1e-9  # the first step was damped
        assert result.converged and mode.converged
        # a deviance stop at tol 1e-8 leaves at most that relative gap, and
        # predictions within its square root's order
        assert abs(result.deviance - mode.deviance) <= 1e-8 * mode.deviance
        levels = np.array([-1.0, 0.0, 1.0])
        np.testing.assert_allclose(
            np.exp(result.intercept + result.beta[0] * levels + 10.0),
            np.exp(mode.intercept + mode.beta[0] * levels + 10.0),
            rtol=1e-4,
        )

    def test_a_change_stop_on_a_damped_logit_step_needs_the_newton_decrement(self, monkeypatch):
        """A small deviance change on a damped logit step far from the mode does not stop the fit.

        Monkeypatching the first damped step to ``1e-12`` makes the deviance change fall below
        tolerance far from the mode while the quadratic model still predicts a decrease, so
        ``_change_stop_uncertified`` keeps iterating until the mode equations hold.  Mutation:
        drop ``damped and self_concordant`` from ``_change_stop_uncertified``.
        """
        import superglm.solvers.irls_direct._search as search
        from superglm.distributions import Binomial
        from superglm.links import LogitLink

        damped_from, cut = search.damped_newton_step, []

        def cut_first(*args, **options):
            if cut:
                return damped_from(*args, **options)
            cut.append(1e-12)
            return cut[0], np.inf

        monkeypatch.setattr(search, "damped_newton_step", cut_first)
        x = np.tile([-1.0, 0.0, 1.0, 1.0], 10)
        y = np.r_[np.tile([0.0, 0.0, 1.0, 1.0], 9), 1.0, 1.0, 0.0, 0.0]
        result, _ = self._one_slope_fit(x, y, np.zeros(40), Binomial(), LogitLink())
        assert cut and result.converged
        fitted = 1.0 / (1.0 + np.exp(-(result.intercept + result.beta[0] * x)))
        assert fitted.sum() == pytest.approx(y.sum(), abs=1e-4)
        assert (fitted * x).sum() == pytest.approx((y * x).sum(), abs=1e-4)

    @staticmethod
    def _intercept_only_nb2(theta, y, offset=None, weights=None):
        """An intercept-only NB2/log ``SuperGLM`` fit's result, warnings silenced."""
        from superglm.distributions import NegativeBinomial

        model = SuperGLM(
            family=NegativeBinomial(theta=theta),
            link="log",
            features={},
            weight_semantics="frequency",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(
                pd.DataFrame(index=range(len(y))),
                np.asarray(y, dtype=float),
                offset=None if offset is None else np.asarray(offset, dtype=float),
                sample_weight=None if weights is None else np.asarray(weights, dtype=float),
            )
        return model.result

    def test_nb2_rows_past_opposite_guards_never_stop_converged(self, monkeypatch):
        """A step that leaves NB2 rows past the guard stops the fit only where its model agrees.

        Counts 1 and 4 at offsets -96.14 and 274.77 (``theta = 1``) start past
        opposite guards at +-80, with scores +1 and -1 on curvatures near 1e-34.
        The first step's right-hand side is their cancelling sum, which rounds
        to 0 without a fused multiply-add and to about 1e-16 with one; the
        second sends the intercept to 3e17, both rows past the upper guard,
        where the deviance reads them flat.  That jump is forced here, at the
        intercept OpenBLAS's SkylakeX kernel solves to.  Its model decrease is
        ``sum W s^2 = 13``; as the difference of two quadratics whose responses
        are of order 1e34 it rounded to 0, and the fit stopped converged there.
        """
        import superglm.solvers.irls_direct._search as search

        search_from = search._IRLSDirectTrialSearch.search

        def jump_first(self, fit, it):
            if it == 0:
                fit.intercept = 3.2125522273709536e17
                if fit.proposal_centred_intercept is not None:
                    fit.proposal_centred_intercept = fit.intercept
            search_from(self, fit, it)

        monkeypatch.setattr(search._IRLSDirectTrialSearch, "search", jump_first)
        result = self._intercept_only_nb2(1.0, [1.0, 4.0], offset=[-96.14, 274.77])
        assert np.isfinite(result.intercept)
        assert not result.converged

    @pytest.mark.pins_behaviour
    @pytest.mark.parametrize(("theta", "offset"), [(1e-300, 0.0), (1e-162, 0.0), (1e-300, 60.0)])
    def test_nb2_fits_whose_observed_curvature_underflows_keep_fisher_scorings_outcome(
        self, theta, offset
    ):
        """Pins master's outcome where float64 cannot hold NB2's observed information.

        At ``y = 0`` the observed information is ``theta^2 mu / (mu + theta)^2``
        and the score ``-theta mu / (mu + theta)``.  With the score dropped
        alongside its underflowed curvature, the zero-offset fits solved a
        model without the ``y = 0`` row, and at offset 60 every row underflowed
        and the fit raised.  Fisher scoring solves the first and returns from
        the second; so does the Newton fit, each row keeping its score on its
        Fisher curvature.  The deviance is of order ``theta``, so the stop is
        the coefficients'.
        """
        from superglm.distributions import NegativeBinomial
        from superglm.links import LogLink

        x = np.array([-1.0, 1.0, -1.0, 1.0])
        y = np.array([0.0, 1.0, 2.0, 4.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result, _ = self._one_slope_fit(
                x,
                y,
                np.full(4, offset),
                NegativeBinomial(theta=theta),
                LogLink(),
                tol=1e-10,
                convergence="coefficients",
            )
        mean = np.exp(result.intercept + result.beta[0] * x + offset)
        assert np.all(np.isfinite(mean))
        if offset == 0.0:
            # each level's score sum (y - mu) theta / (mu + theta) vanishes at its mean
            np.testing.assert_allclose(mean, [1.0, 2.5, 1.0, 2.5], rtol=1e-6)

    @pytest.mark.pins_behaviour
    @pytest.mark.parametrize(
        "case",
        [
            "model_decrease_past_float64",
            "observed_ratio_underflows",
            "ignored_row_overflows",
            "tiny_weight_row_overflows",
        ],
    )
    def test_nb2_newton_quantities_past_float64_keep_masters_outcome(self, case):
        """Pins master's outcome, converged, where float64 cannot hold an NB2 Newton quantity.

        - Weights of 1.5e278 put the step's model decrease past float64: it
          reads as infinite and the damped step is taken.
        - At ``theta = 1e-300`` and counts of 1e25, ``theta / (theta + mu)``
          underflows while each weighted row (1e-55) is a float64 value.
        - At ``theta = y = 1e308``, ``theta + y`` overflows on a row of weight 0
          or 1e-310: that iteration takes its Fisher rows, master's step.

        Each raised on the Newton fit.  The means are the weighted score's roots
        (``(y - mu) theta / (mu + theta)`` sums to zero at the weighted mean).
        """
        if case == "observed_ratio_underflows":
            from superglm.distributions import NegativeBinomial

            x = np.linspace(0.0, 1.0, 80)
            model = SuperGLM(
                family=NegativeBinomial(theta=1e-300),
                link="log",
                features={"x": Spline(n_knots=5)},
                weight_semantics="frequency",
            )
            frame = pd.DataFrame({"x": x})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit_reml(
                    frame,
                    np.round(1e25 * np.exp(0.2 * np.cos(7.0 * x))),
                    sample_weight=np.full(80, 1e245),
                )
            assert model.reml_diagnostics()["converged"] and model.result.converged
            assert np.all(np.isfinite(model.predict(frame)))
            return
        y, offset, weights, mean = {
            "model_decrease_past_float64": ([0.0, 1.0], [70.0, 70.0], [1.5e278, 1.5e278], 0.5),
            "ignored_row_overflows": ([2.0, 3.0, 1e308], [0.0] * 3, [1.0, 1.0, 0.0], 2.5),
            "tiny_weight_row_overflows": ([2.0, 3.0, 1e308], [0.0] * 3, [1.0, 1.0, 1e-310], 2.505),
        }[case]
        theta = 1.0 if case == "model_decrease_past_float64" else 1e308
        result = self._intercept_only_nb2(theta, y, offset=offset, weights=weights)
        assert result.converged
        np.testing.assert_allclose(np.exp(result.intercept + offset[0]), mean, rtol=1e-6)

    def test_cloglog_newton_steps_with_events_past_the_guard_reach_the_likelihoods_root(self):
        """Cloglog Newton steps with event rows held at the upper guard end at the likelihood's root.

        The deviance reads a held row at the guard, flat in its predictor; an
        event held there is on the side of its outcome and takes no score
        (``held_rows_guarded``), so each step descends that deviance.  With
        the rows' own score the sixth proposal was uphill (directional
        derivative +4.5e-8) and the fit ended ``step_rejected``.  The event at
        ``eta = 2.84`` still carries a likelihood score the stop's tolerance
        sees, so the fit then reads the held rows from the likelihood
        (``_clip._flat_scores_matter``); read flat, it stopped at the guarded
        deviance's stationary point, 2e-6 from the root in the coefficients.
        """
        from superglm.distributions import Binomial, clip_mu
        from superglm.links import CloglogLink, stabilize_eta
        from superglm.solvers.clip_rows import held_rows, tail_rows

        y = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
        offset = np.array([-4.62, 5.33, 2.59, -1.4, 5.46, 2.53, 5.38, -2.63, -0.01, 1.97])
        x = np.array([-0.43, -1.13, 0.67, -1.11, 2.01, 0.92, -0.36, 0.57, 1.61, 2.83])
        link = CloglogLink()
        result, profile = self._one_slope_fit(
            x, y, offset, Binomial(), link, tol=1e-10, convergence="coefficients"
        )
        assert result.converged
        assert profile.get("irls_observed_newton_iters", 0) == result.n_iter
        coefficients = np.r_[result.intercept, result.beta]
        eta = coefficients[0] + coefficients[1] * x + offset
        guarded = stabilize_eta(eta, link)
        low, high = held_rows(
            Binomial(), link, eta, guarded, clip_mu(link.inverse(guarded), Binomial())
        )
        assert np.any(high & (y == 1.0))
        assert result.clip_rows == "likelihood"
        # the likelihood's own Newton step, every row read at its unclipped predictor
        _, score, _, curvature = tail_rows(link, y, eta)
        step = self._newton_distance(x, score, curvature)
        np.testing.assert_array_less(
            np.abs(step), 10 * 1e-10 * np.maximum(1.0, np.abs(coefficients))
        )

    @pytest.mark.parametrize(
        ("family_name", "declared"), [("gamma", False), ("tweedie", True)], ids=["gamma", "tweedie"]
    )
    def test_the_curvature_is_the_pairs_declaration_and_never_switches(
        self, monkeypatch, family_name, declared
    ):
        """One-engine design §3.11: Gamma/log takes Fisher rows and Tweedie/log
        observed rows on every iteration; a rejected step ends the fit in the
        same curvature, with no observed rescue and no Fisher latch."""
        import superglm.solvers.irls_direct._fit as irls_direct
        import superglm.solvers.irls_direct._search as irls_direct_search
        from superglm.distributions import Gamma, Tweedie
        from superglm.links import LogLink
        from superglm.solvers.irls_state import _IRLSStepDecision

        rng = np.random.default_rng(459)
        n = 160
        X_raw = rng.normal(size=(n, 3))
        mu = np.exp(0.1 + X_raw @ np.array([0.2, -0.3, 0.4]))
        y = rng.gamma(shape=2.0, scale=mu / 2.0)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=3)
        groups = [GroupSlice(name="x", start=0, end=3)]

        original_rows = irls_direct.coefficient_working_rows
        curvature_requests: list[bool] = []

        def recording_rows(*args, **kwargs):
            curvature_requests.append(bool(kwargs["prefer_observed"]))
            return original_rows(*args, **kwargs)

        original_select = irls_direct_search._select_irls_trial
        selection_calls = 0

        def reject_the_second_proposal(*args, **kwargs):
            nonlocal selection_calls
            selection_calls += 1
            if selection_calls == 2:
                return _IRLSStepDecision(0.0, 0, True, trials_attempted=21)
            return original_select(*args, **kwargs)

        monkeypatch.setattr(irls_direct, "coefficient_working_rows", recording_rows)
        monkeypatch.setattr(irls_direct_search, "_select_irls_trial", reject_the_second_proposal)

        profile: dict[str, float | int] = {}
        result, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(n),
            family=Gamma() if family_name == "gamma" else Tweedie(p=1.5),
            link=LogLink(),
            groups=groups,
            lambda2=0.0,
            tol=1e-10,
            max_iter=30,
            profile=profile,
            record_diagnostics=True,
            weight_semantics="frequency",
        )

        # Gamma/log never asks for observed rows (no rescue); Tweedie/log takes
        # them on both iterations the loop runs (no Fisher latch)
        assert (True in curvature_requests) is declared
        assert profile.get("irls_observed_newton_iters", 0) == (2 if declared else 0)
        assert not any(key.startswith("irls_observed_newton_re") for key in profile)
        assert "irls_observed_newton_fallbacks" not in profile
        assert result.iteration_log is not None
        assert [row.termination_reason for row in result.iteration_log] == [
            "continue",
            "step_rejected",
        ]

    @staticmethod
    def _tweedie_log_problem():
        rng = np.random.default_rng(459)
        n = 160
        X_raw = rng.normal(size=(n, 3))
        mu = np.exp(0.1 + X_raw @ np.array([0.2, -0.3, 0.4]))
        y = rng.gamma(shape=2.0, scale=mu / 2.0)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=3)
        return dm, y, [GroupSlice(name="x", start=0, end=3)]

    def test_a_trial_without_finite_observed_rows_is_rejected_by_the_line_search(self, monkeypatch):
        """One-engine design §3.11: finiteness is the one condition observed rows
        keep, so a full step to a state whose rows the declared curvature cannot
        form is halved, never accepted and never answered with Fisher rows."""
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Tweedie
        from superglm.links import LogLink
        from superglm.solvers.working_rows import CoefficientWorkingRows

        dm, y, groups = self._tweedie_log_problem()
        original_rows = irls_direct.coefficient_working_rows
        committed_eta: list[np.ndarray] = []

        def rows(*args, **kwargs):
            result = original_rows(*args, **kwargs)
            if kwargs["prefer_observed"] and not committed_eta:
                committed_eta.append(np.array(kwargs["eta"]))
                return result
            if kwargs["prefer_observed"] and not np.array_equal(kwargs["eta"], committed_eta[0]):
                # every state other than the start is declared unrepresentable
                weights = np.array(result.weights)
                weights[0] = np.inf
                return CoefficientWorkingRows(
                    weights, result.response, "observed", "nonfinite_observed_rows"
                )
            return result

        monkeypatch.setattr(irls_direct, "coefficient_working_rows", rows)
        result, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(dm.n),
            family=Tweedie(p=1.5),
            link=LogLink(),
            groups=groups,
            lambda2=0.0,
            max_iter=5,
            record_diagnostics=True,
            weight_semantics="frequency",
        )
        first = result.iteration_log[0]
        assert first.step_rejected
        assert first.trials_attempted > 1
        assert first.termination_reason == "step_rejected"

    def test_non_finite_observed_rows_at_the_start_raise(self, monkeypatch):
        """No Fisher substitute: a declared observed pair whose rows are not finite
        at the starting coefficients has no step, and says so."""
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Tweedie
        from superglm.links import LogLink
        from superglm.solvers.working_rows import CoefficientWorkingRows

        dm, y, groups = self._tweedie_log_problem()
        original_rows = irls_direct.coefficient_working_rows

        def rows(*args, **kwargs):
            result = original_rows(*args, **kwargs)
            if kwargs["prefer_observed"]:
                return CoefficientWorkingRows(
                    result.weights, result.response, "observed", "nonfinite_observed_rows"
                )
            return result

        monkeypatch.setattr(irls_direct, "coefficient_working_rows", rows)
        with pytest.raises(ValueError, match="observed-Newton rows .* not finite"):
            irls_direct.fit_irls_direct(
                X=dm,
                y=y,
                weights=np.ones(dm.n),
                family=Tweedie(p=1.5),
                link=LogLink(),
                groups=groups,
                lambda2=0.0,
                weight_semantics="frequency",
            )

    def test_qp_constraints_are_assembled_once_across_iterations(self, monkeypatch):
        """Large constrained fits dispatch raw moments through their cached plan."""
        import superglm.solvers.irls_direct._fit as irls_direct
        import superglm.solvers.irls_direct._qp as irls_direct_qp
        from superglm._group_matrix._group_matrix_execution import MatrixExecutionPlan
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink

        rng = np.random.default_rng(457)
        n = 50_000
        X_raw = np.column_stack([rng.normal(size=n), rng.normal(size=n)])
        y = 0.3 + X_raw @ np.array([0.1, -0.2]) + rng.normal(scale=0.1, size=n)
        # a type the raw-moment rung admits: a dense column never takes it
        dm = DesignMatrix([SparseGroupMatrix(sparse.csr_matrix(X_raw))], n=n, p=2)
        groups = [
            GroupSlice(
                name="x",
                start=0,
                end=2,
                constraints=LinearConstraintSet(
                    A=np.array([[1.0, 0.0]], dtype=np.float64),
                    b=np.array([-100.0], dtype=np.float64),
                ),
            )
        ]

        original_qp = irls_direct_qp.solve_constrained_qp
        original_moments = MatrixExecutionPlan._moments_prevalidated
        constraint_matrices = []
        moment_plan_ids = []

        def recording_qp(H, g, A, b, *args, **kwargs):
            constraint_matrices.append(A)
            return original_qp(H, g, A, b, *args, **kwargs)

        def recording_moments(self, *args, **kwargs):
            moment_plan_ids.append(id(self))
            return original_moments(self, *args, **kwargs)

        monkeypatch.setattr(irls_direct_qp, "solve_constrained_qp", recording_qp)
        monkeypatch.setattr(
            MatrixExecutionPlan,
            "_moments_prevalidated",
            recording_moments,
        )

        profile = {}
        result, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(n),
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=0.0,
            max_iter=3,
            tol=0.0,
            profile=profile,
            weight_semantics="frequency",
        )

        assert dm.n * dm.p == 100_000
        assert result.n_iter == 3
        assert len({id(A) for A in constraint_matrices}) == 1
        assert moment_plan_ids == [id(dm.execution_plan)]
        assert profile["centered_raw_moment_hits"] == 1

        # Compare the dispatched path with the stable chunked baseline. The
        # Gaussian working Gram is fit-invariant, so both paths build it once.
        original_centered = irls_direct.build_centered_system

        def force_chunked_centering(*args, **kwargs):
            kwargs["_force_chunked"] = True
            return original_centered(*args, **kwargs)

        monkeypatch.setattr(irls_direct_qp, "solve_constrained_qp", original_qp)
        monkeypatch.setattr(
            irls_direct,
            "build_centered_system",
            force_chunked_centering,
        )
        baseline_profile = {}
        baseline, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(n),
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=0.0,
            max_iter=3,
            tol=0.0,
            profile=baseline_profile,
            weight_semantics="frequency",
        )

        assert moment_plan_ids == [id(dm.execution_plan)]
        assert baseline_profile.get("centered_raw_moment_hits", 0) == 0
        np.testing.assert_allclose(result.beta, baseline.beta, rtol=2e-12, atol=2e-13)
        assert result.intercept == pytest.approx(baseline.intercept, rel=2e-12, abs=2e-13)
        assert result.deviance == pytest.approx(baseline.deviance, rel=2e-12, abs=2e-13)

    def test_variable_weight_fit_rebuilds_weighted_gram(self, monkeypatch):
        """Poisson log fits do not reuse X'WX because W changes with mu."""
        import superglm.solvers.irls_direct._fit as irls_direct
        from superglm.distributions import Poisson
        from superglm.links import LogLink

        rng = np.random.default_rng(789)
        n = 100
        X_raw = np.column_stack(
            [
                rng.normal(size=n),
                rng.normal(size=n),
            ]
        )
        eta = -0.2 + X_raw @ np.array([0.25, -0.1])
        y = rng.poisson(np.exp(eta))
        weights = rng.uniform(0.5, 1.5, size=n)
        dm = DesignMatrix([DenseGroupMatrix(X_raw)], n=n, p=2)
        groups = [GroupSlice(name="x", start=0, end=2)]

        original_centered = irls_direct.build_centered_system
        centered_calls = 0

        def counting_centered_system(*args, **kwargs):
            nonlocal centered_calls
            centered_calls += 1
            return original_centered(*args, **kwargs)

        monkeypatch.setattr(irls_direct, "build_centered_system", counting_centered_system)

        result, _ = irls_direct.fit_irls_direct(
            X=dm,
            y=y,
            weights=weights,
            family=Poisson(),
            link=LogLink(),
            groups=groups,
            lambda2=0.0,
            max_iter=20,
            tol=1e-12,
            weight_semantics="frequency",
        )

        assert result.n_iter > 1
        assert centered_calls == result.n_iter + 1

    def test_matches_bcd_ridge(self, poisson_data):
        """Direct solver with selection_penalty=0 should give similar deviance as BCD with tiny lambda1."""
        X, y, w = poisson_data

        # Direct solver (selection_penalty=0)
        m_direct = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "DrivAge": Spline(n_knots=10),
                "Area": Categorical(),
            },
        )
        m_direct.fit(X, y, sample_weight=w)

        # BCD solver with near-zero lambda1 (effectively ridge)
        m_bcd = SuperGLM(
            family="poisson",
            selection_penalty=1e-8,
            features={
                "DrivAge": Spline(n_knots=10),
                "Area": Categorical(),
            },
        )
        m_bcd.fit(X, y, sample_weight=w)

        # Deviances should be very close
        assert abs(m_direct.result.deviance - m_bcd.result.deviance) / m_bcd.result.deviance < 0.01

    def test_all_group_types(self, poisson_data):
        """Direct solver handles Dense (numeric), Sparse (categorical), SparseSSP (spline)."""
        X, y, w = poisson_data
        m = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "DrivAge": Spline(n_knots=8),
                "Area": Categorical(),
            },
        )
        m.fit(X, y, sample_weight=w)
        assert m.result.converged
        assert m.result.deviance < np.sum(y) * 10  # reasonable deviance

    def test_warm_start(self, poisson_data):
        """Warm-started direct solver should converge in fewer iterations."""
        X, y, w = poisson_data

        # Cold start
        m1 = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "DrivAge": Spline(n_knots=10),
                "Area": Categorical(),
            },
        )
        m1.fit(X, y, sample_weight=w)

        # Warm start via re-fit (same model object, beta is reused internally)
        # We can't easily warm-start through .fit(), so test via direct solver import
        from superglm.solvers.irls_direct import fit_irls_direct

        result_warm, _ = fit_irls_direct(
            X=m1._dm,
            y=y,
            weights=w,
            family=m1._distribution,
            link=m1._link,
            groups=m1._groups,
            lambda2=m1.lambda2,
            beta_init=m1.result.beta,
            intercept_init=m1.result.intercept,
            weight_semantics="frequency",
        )
        # Warm start should need <= 2 iterations
        assert result_warm.n_iter <= 2

    def test_exact_edf(self, poisson_data):
        """Effective df from trace formula should be reasonable."""
        X, y, w = poisson_data
        m = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "DrivAge": Spline(n_knots=10),
                "Area": Categorical(),
            },
        )
        m.fit(X, y, sample_weight=w)

        # edf should be between 1 (intercept-only) and total params + 1
        total_params = sum(g.size for g in m._groups) + 1
        assert 1 < m.result.effective_df < total_params

    def test_an_edf_below_the_traces_resolution_is_published_as_zero(self, monkeypatch):
        """A coefficient whose penalty swamps its data publishes an EDF of exactly zero.

        A ridge of 1e20 on one of two columns gives that coefficient an EDF of
        about ``D_bb / 1e20``, near 1e-19: positive, but far below the rounding
        of a trace whose other entry is of order one.  The finaliser publishes
        every EDF within ``100 eps`` of zero as zero, so the coefficient, its
        group and the effective degrees of freedom read no data in it.
        Mutation check: without the cut the rank metadata published the 1e-19.
        """
        import superglm.solvers.irls_direct._finalise as irls_direct_finalise
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink
        from superglm.solvers.irls_direct import fit_irls_direct
        from superglm.types import PenaltyComponent

        traces = []
        real_edf = irls_direct_finalise._feature_edf

        def recorded(*args, **kwargs):
            read = real_edf(*args, **kwargs)
            traces.append(read.edf.copy())
            return read

        monkeypatch.setattr(irls_direct_finalise, "_feature_edf", recorded)
        rng = np.random.default_rng(3)
        n = 50
        a, b = rng.uniform(-1.0, 1.0, n), rng.uniform(-1.0, 1.0, n)
        y = 0.5 + a + 0.3 * b + 0.1 * rng.normal(size=n)
        ridge = PenaltyComponent(
            name="b",
            group_name="b",
            group_index=1,
            group_sl=slice(1, 2),
            omega_raw=None,
            penalty_kind="identity",
        )
        result, _ = fit_irls_direct(
            DesignMatrix([DenseGroupMatrix(a[:, None]), DenseGroupMatrix(b[:, None])], n=n, p=2),
            y,
            np.ones(n),
            Gaussian(),
            IdentityLink(),
            [GroupSlice("a", 0, 1), GroupSlice("b", 1, 2)],
            lambda2={"b": 1e20},
            reml_penalties=[ridge],
            weight_semantics="frequency",
        )
        (trace,) = traces
        assert 0.0 < trace[1] < 100.0 * np.finfo(np.float64).eps
        assert result.rank_info is not None
        assert result.rank_info.feature_edf[1] == 0.0
        assert result.rank_info.group_edf["b"] == 0.0
        assert result.effective_df == 1.0 + result.rank_info.feature_edf[0]

    def test_predict_after_direct_fit(self, poisson_data):
        """predict/reconstruct should work after direct solver fit."""
        X, y, w = poisson_data
        m = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "DrivAge": Spline(n_knots=10),
                "Area": Categorical(),
            },
        )
        m.fit(X, y, sample_weight=w)

        mu_hat = m.predict(X)
        assert mu_hat.shape == y.shape
        assert np.all(mu_hat > 0)

        rec = m.reconstruct_feature("DrivAge")
        assert "relativity" in rec

    @pytest.mark.parametrize("direct_solve", ["auto", "qr"])
    @pytest.mark.parametrize("convergence", ["deviance", "coefficients", "mode_score"])
    def test_a_design_with_no_columns_fits_its_intercept(self, convergence, direct_solve):
        """With no column there is no coefficient to change and no factor to take.

        The offset moves the maximum off the default start, ``log(mean(y))``,
        which is chosen before it, so the intercept has to iterate.
        """
        from superglm.distributions import Poisson
        from superglm.links import LogLink
        from superglm.solvers.irls_direct import fit_irls_direct

        n = 30
        rng = np.random.default_rng(0)
        y = rng.poisson(3.0, n).astype(float)
        offset = rng.normal(0.0, 0.5, n)
        result, _ = fit_irls_direct(
            DesignMatrix([], n=n, p=0),
            y,
            np.ones(n),
            Poisson(),
            LogLink(),
            [],
            lambda2=0.0,
            offset=offset,
            weight_semantics="frequency",
            convergence=convergence,
            direct_solve=direct_solve,
            record_diagnostics=True,
        )
        assert result.converged
        assert _within_a_newton_step_of_the_intercept_mle(result, y, offset)

    @pytest.mark.filterwarnings("ignore:convergence='coefficients' is experimental")
    def test_a_model_with_no_features_fits_under_the_coefficient_criterion(self):
        n = 30
        rng = np.random.default_rng(0)
        y = rng.poisson(3.0, n).astype(float)
        offset = rng.normal(0.0, 0.5, n)
        model = SuperGLM(
            family="poisson",
            link="log",
            features={},
            convergence="coefficients",
            selection_penalty=0.0,
        )
        model.fit(pd.DataFrame({"x": np.zeros(n)}), y, offset=offset, record_diagnostics=True)
        assert model.result.converged
        assert _within_a_newton_step_of_the_intercept_mle(model.result, y, offset)

    @pytest.mark.pins_behaviour
    @pytest.mark.parametrize("history", ["halves_exactly", "never_finite"])
    @pytest.mark.parametrize("rule", ["mode_score", "true_score"])
    def test_both_stagnation_rules_judge_a_score_history_alike(self, monkeypatch, rule, history):
        """A score that exactly halves each window is progress; one never finite is not.

        Each rule is fed the scripted scores its certificate would read, on the
        QR route, where the binomial/log Newton steps are unavailable and a
        stagnated window ends the fit.  The mode-score rule reads them as
        resolved, the true-score rule keeps its own resolved flag.
        """
        from types import SimpleNamespace

        import superglm.solvers.irls_direct._fit as fit_module
        import superglm.solvers.irls_direct._mean_space as mean_space_module
        from superglm.distributions import Binomial, Poisson
        from superglm.links import LogLink
        from superglm.solvers.irls_direct import fit_irls_direct
        from superglm.solvers.mode_score import MODE_CERTIFICATION_BAR, stagnation_window

        max_iter, n = 6, 60
        window = stagnation_window(max_iter, MODE_CERTIFICATION_BAR)
        calls: list[int] = []

        def score() -> float:
            calls.append(0)
            if history == "never_finite":
                return float("inf")
            return 8.0 * 2.0 ** (-((len(calls) - 1) // window))

        rng = np.random.default_rng(1)
        x = rng.uniform(-1.0, 1.0, n)
        dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1)
        groups = [GroupSlice("x", 0, 1)]
        if rule == "mode_score":
            y = rng.poisson(np.exp(0.3 + 0.8 * x)).astype(float)

            def residual(self, beta, intercept, mu, eta, centred_intercept=None, resolve_cap=None):
                value = score()
                return SimpleNamespace(ratio=lambda: value, resolved=True)

            monkeypatch.setattr(fit_module._IRLSDirectFit, "mode_residual", residual)
            kwargs = dict(
                family=Poisson(), link=LogLink(), convergence="mode_score", offset=np.zeros(n)
            )
        else:
            y = (rng.uniform(size=n) < np.exp(-1.0 + 0.5 * x)).astype(float)
            certify = mean_space_module._IRLSDirectMeanSpaceOverlay.certify

            def stub(self, fit, beta, intercept, eta, inputs):
                certify(self, fit, beta, intercept, eta, inputs)  # the overlay's side effects
                return score(), False

            monkeypatch.setattr(mean_space_module._IRLSDirectMeanSpaceOverlay, "certify", stub)
            kwargs = dict(family=Binomial(), link=LogLink(), offset=np.full(n, 2.0), tol=10.0)
        result, _ = fit_irls_direct(
            dm,
            y,
            np.ones(n),
            groups=groups,
            lambda2=0.0,
            weight_semantics="frequency",
            direct_solve="qr",
            max_iter=max_iter,
            **kwargs,
        )
        # the scripted scores were read on every iteration
        assert len(calls) == result.n_iter
        expected = "max_iter" if history == "halves_exactly" else "score_stagnated"
        assert result.termination_reason == expected

    def test_a_trial_is_refused_for_each_domain_the_committed_state_is_inside(self):
        """The line search's shared refusal: mean space, link domain, then the route's own."""
        from types import SimpleNamespace

        from superglm.distributions import Binomial, Gamma, Poisson
        from superglm.links import InverseLink, LogLink
        from superglm.solvers.irls_direct._search import trial_refusal

        weights = np.array([1.0, 1.0, 0.0])

        def state(*eta):
            return SimpleNamespace(eta_unclipped=np.array(eta))

        # binomial/log: the mean space is eta < 0, on rows that carry weight
        refusal = trial_refusal(Binomial(), LogLink(), state(-1.0, -2.0, -1.0), weights, None)
        assert refusal(state(-1.0, 0.5, -1.0)) and not refusal(state(-1.0, -0.5, 3.0))
        # a committed state outside a domain tests nothing of it
        assert trial_refusal(Binomial(), LogLink(), state(-1.0, 0.5, -1.0), weights, None) is None
        # gamma/inverse: the link's domain is eta > 0, and the route's refusal still applies
        other = lambda candidate: bool(candidate.eta_unclipped[0] > 5.0)  # noqa: E731
        refusal = trial_refusal(Gamma(), InverseLink(), state(1.0, 2.0, 1.0), weights, other)
        assert refusal(state(1.0, -0.1, 1.0)) and refusal(state(6.0, 1.0, 1.0))
        assert not refusal(state(1.0, 1.0, -1.0))
        # no domain to keep: the route's refusal itself
        assert trial_refusal(Poisson(), LogLink(), state(1.0, 2.0, 1.0), weights, other) is other

    def test_a_face_gram_that_forming_left_indefinite_is_decided_by_the_factor(self):
        """A Gram of nonnegative weights cannot be refused as indefinite on its active face.

        With weights near ``1e15`` the formed Hessian carries rounding as large as
        the face's own entries, and ``Z' M Z`` comes out with a negative
        eigenvalue ``-1e-3`` beside its unit diagonal.  The Gram then cannot
        certify its spectrum, and the decomposition of the observation factor
        on the face stands in its place.
        """
        from superglm.solvers.irls_direct._finalise import _face_decomposition
        from superglm.solvers.rank import decompose_factor

        delta = 1e-3
        face = np.eye(3)[:, 1:]
        matrix = np.array([[1e15, 0.0, 0.0], [0.0, 1.0, 1.0 + delta], [0.0, 1.0 + delta, 1.0]])
        factor = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1e-2]])
        decomposition = _face_decomposition(matrix, face, lambda: factor, len(factor))
        expected = decompose_factor(factor @ face)
        exact = np.linalg.inv((factor @ face).T @ (factor @ face))
        assert decomposition.rank == expected.rank == 2
        scale = np.linalg.norm(exact, 2)
        error = np.linalg.norm(decomposition.pseudo_inverse() - exact, 2)
        # forward error of an inverse: kappa(A'A) eps, with kappa = |A'A| |inv(A'A)|
        assert error <= 64 * np.finfo(float).eps * scale * np.linalg.cond(exact)

    def test_a_face_gram_that_forming_left_a_negative_diagonal_is_decided_by_the_factor(self):
        """A face Gram of nonnegative weights with a negative diagonal is decided by the factor.

        A diagonal of ``Z' M Z`` is ``z' M z``, and on a face that cancels
        weights near ``1e15`` its rounding is as large as the face's own
        curvature.  The event is forced: the face Gram's second diagonal is
        ``-1e-3`` beside a unit one, where the factor gives ``0.2501``.  That
        Gram cannot certify its spectrum, so the factor on the face decides.
        A Gram not semidefinite by construction is still refused.  Mutation:
        without the diagonal's refusal in the authoritative check, the face
        decomposition raises "materially negative diagonal".
        """
        from superglm.solvers.irls_direct._finalise import _face_decomposition
        from superglm.solvers.rank import decompose_factor, decompose_gram_if_authoritative

        face = np.eye(3)[:, 1:]
        matrix = np.array([[1e15, 0.0, 0.0], [0.0, 1.0, 0.5], [0.0, 0.5, -1e-3]])
        factor = np.array([[0.0, 1.0, 0.5], [0.0, 0.0, 1e-2]])
        with pytest.raises(ValueError, match="materially negative diagonal"):
            decompose_gram_if_authoritative(face.T @ matrix @ face)
        decomposition = _face_decomposition(matrix, face, lambda: factor, len(factor))
        assert decomposition.method == decompose_factor(factor @ face).method == "qr_svd"
        assert decomposition.rank == 2
        exact = np.linalg.inv((factor @ face).T @ (factor @ face))
        error = np.linalg.norm(decomposition.pseudo_inverse() - exact, 2)
        # forward error of an inverse: kappa(A'A) eps, with kappa = |A'A| |inv(A'A)|
        bound = 64 * np.finfo(float).eps * np.linalg.norm(exact, 2) * np.linalg.cond(exact)
        assert error <= bound

    @pytest.mark.parametrize("diagonal", [-1e-16, 0.0])
    def test_a_face_gram_with_a_zero_diagonal_beside_a_nonzero_row_is_decided_by_the_factor(
        self, diagonal
    ):
        """A face Gram of nonnegative weights with a zero diagonal and a nonzero row is decided by the factor.

        A semidefinite matrix with a zero diagonal entry has a zero row
        (Cauchy-Schwarz).  Equilibration takes a diagonal within ``100 eps``
        below zero as zero, so such a diagonal beside an off-diagonal entry of
        rounding is formation rounding, as a materially negative one is.  The
        event is forced: the face Gram is ``[[1, 1e-16], [1e-16, d]]``, ``d``
        at or just below zero, where the factor gives ``1e-4``.  A Gram not
        semidefinite by construction is still refused.  Mutation: an
        authoritative check that refuses only a materially negative diagonal
        raises "nonzero offdiagonal entry on a zero diagonal".
        """
        from superglm.solvers.irls_direct._finalise import _face_decomposition
        from superglm.solvers.rank import decompose_factor, decompose_gram_if_authoritative

        face = np.eye(3)[:, 1:]
        matrix = np.array([[1e15, 0.0, 0.0], [0.0, 1.0, 1e-16], [0.0, 1e-16, diagonal]])
        factor = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e-2]])
        with pytest.raises(ValueError, match="nonzero offdiagonal entry on a zero diagonal"):
            decompose_gram_if_authoritative(face.T @ matrix @ face)
        decomposition = _face_decomposition(matrix, face, lambda: factor, len(factor))
        assert decomposition.method == decompose_factor(factor @ face).method == "qr_svd"
        assert decomposition.rank == 2
        exact = np.linalg.inv((factor @ face).T @ (factor @ face))
        error = np.linalg.norm(decomposition.pseudo_inverse() - exact, 2)
        # forward error of an inverse: kappa(A'A) eps, with kappa = |A'A| |inv(A'A)|
        bound = 64 * np.finfo(float).eps * np.linalg.norm(exact, 2) * np.linalg.cond(exact)
        assert error <= bound

    def test_a_face_gram_that_forming_may_have_moved_by_its_spectrum_is_decided_by_the_factor(
        self,
    ):
        """A face Gram that factors is still refused when its formation bound reaches its spectrum.

        Two rows with weight-scale ``1e7`` columns give a formed Gram with
        entries of ``1e15`` whose difference along the face ``(1, -1)`` is the
        face's whole curvature, about 1.  The face Gram is positive, so it
        factors, but forming it is uncertain by ``gamma_n 2e15``, more than
        that curvature, and the factor on the face decides.  Mutation: the
        formation check removed takes the Gram's Cholesky factor.
        """
        from superglm.solvers.irls_direct._finalise import _face_decomposition

        rows, big, small = 10, 3.0e7, 0.75
        factor = np.array([[big, big], [small, -small]])
        face = np.array([[1.0], [-1.0]]) / np.sqrt(2.0)
        decomposition = _face_decomposition(factor.T @ factor, face, lambda: factor, rows)
        assert decomposition.method == "qr_svd"
        on_face = float(np.sum((factor @ face) ** 2))
        inverse = float(decomposition.pseudo_inverse()[0, 0])
        assert abs(inverse * on_face - 1.0) <= 64 * np.finfo(float).eps

    @pytest.mark.pins_behaviour
    def test_a_face_the_factor_decided_reads_its_edf_off_the_factor(self):
        """The EDF on a face whose Gram could not certify itself never reads the formed Gram.

        The Hessian handed in is indefinite on the face, as forming it with
        weights near ``1e15`` leaves it, and the data Gram carries a
        perturbation of ``1/2`` on every entry, the size of that rounding
        against the face's entries.  The EDF is the face fit's own, read off
        the data rows projected on the face: ``diag(Z M Z')``, ``M = (Z'HZ)^-1
        Z'DZ``.  Mutation: the factor's inverse times the data Gram handed in
        (2b67e8dd) is off by the perturbation's share, 0.25 on one coefficient.

        Pins reading the EDF from the projected rows, not from the data Gram handed in,
        on a face whose rank the row factor decided.
        """
        from types import SimpleNamespace

        from superglm.solvers.centered_system import penalty_factor
        from superglm.solvers.irls_direct._finalise import _face_decomposition, _feature_edf

        face = np.eye(3)[:, 1:]
        data = np.array([[1.0, 0.5, 0.25], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        penalty = np.diag([0.0, 0.5, 2.0])
        factor = np.vstack((data, penalty_factor(penalty)))
        hessian = np.array([[1e15, 0.0, 0.0], [0.0, 1.0, 1.001], [0.0, 1.001, 1.0]])
        centered = SimpleNamespace(data_gram=data.T @ data + 0.5, hessian=hessian, penalty=penalty)
        decomposition = _face_decomposition(hessian, face, lambda: factor, len(data))
        assert decomposition.method == "qr_svd"
        edf, *_ = _feature_edf(centered, decomposition, lambda exponent=0: data @ face, face, n=3)
        on_face = (factor @ face).T @ (factor @ face)
        exact = np.diag(face @ np.linalg.solve(on_face, (data @ face).T @ (data @ face)) @ face.T)
        # an inverse's forward error, kappa eps, on entries of order max |exact|
        bound = 64 * np.finfo(float).eps * np.linalg.cond(on_face) * np.max(np.abs(exact))
        assert np.max(np.abs(edf - exact)) <= bound

    @pytest.mark.pins_behaviour
    def test_a_rescaled_face_gram_that_cannot_certify_itself_reads_the_factor(self):
        """The overflow rescale treats a face Gram as the face decomposition does.

        At a data scale of ``1e-310`` the face inverse overflows and the EDF is
        formed again on the Hessian scaled by a power of two.  The event is
        forced: that Hessian is indefinite on the face, as forming it with
        weights far apart leaves it, while the decomposition handed in is
        certified.  The rescaled Gram then cannot certify itself, and the EDF
        is the face fit's own, ``diag(Z M Z')``, read off the data rows
        projected on the face, which the scale leaves unchanged.  Mutation:
        without ``psd_by_construction`` there the scaled Gram raises
        "materially indefinite".

        Pins reading the EDF from the projected rows when the face inverse overflows
        and the rescaled Gram cannot certify itself.
        """
        from types import SimpleNamespace

        from superglm.solvers.centered_system import penalty_factor
        from superglm.solvers.irls_direct._finalise import _face_decomposition, _feature_edf

        scale, face = 1e-310, np.eye(3)[:, 1:]
        data = np.array([[1.0, 0.5, 0.25], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        penalty = np.diag([0.0, 0.5, 2.0])
        factor = np.vstack((data, penalty_factor(penalty)))
        indefinite = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 1.001], [0.0, 1.001, 1.0]])
        centered = SimpleNamespace(
            data_gram=scale * (data.T @ data), hessian=scale * indefinite, penalty=scale * penalty
        )

        def scaled_factor() -> np.ndarray:
            return np.vstack((np.sqrt(scale) * data, penalty_factor(scale * penalty)))

        def projected_rows(exponent: int = 0) -> np.ndarray:
            return np.sqrt(np.ldexp(scale, -exponent)) * data @ face

        certified = _face_decomposition(scale * (factor.T @ factor), face, scaled_factor, len(data))
        assert certified.method != "qr_svd"
        edf, *_ = _feature_edf(centered, certified, projected_rows, face, n=3)
        on_face = (factor @ face).T @ (factor @ face)
        exact = np.diag(face @ np.linalg.solve(on_face, (data @ face).T @ (data @ face)) @ face.T)
        # an inverse's forward error, kappa eps, on entries of order max |exact|
        bound = 64 * np.finfo(float).eps * np.linalg.cond(on_face) * np.max(np.abs(exact))
        assert np.max(np.abs(edf - exact)) <= bound

    def test_a_face_whose_rows_the_weights_cancel_publishes_a_trace_its_rows_allow(self):
        """A face's EDF is the face fit's influence trace, never a sum of shares that cancel.

        The face fit's influence ``I - (cc' + 3I)^-1``
        (``_fit_on_a_face_that_cancels_its_heavy_rows``) has eigenvalues
        ``2/3`` and ``1 - 1/(|c|^2 + 3)``.  With the intercept, the EDF lies in
        ``[7/3, 8/3]``, and ``7/3`` is the exact face's.  The influence is
        symmetric, so each coefficient's share lies in ``[0, 1]``.

        Mutation: f0077903, whose shares carry the coupling to the curvature
        off the face, publishes shares of ``6e15`` that sum to 3.0 (2.0 under
        the Haswell kernel).  The certified factor of the whole design read on
        the face, in place of the projected rows, publishes 2.666761, above
        ``8/3``, under the default kernel.
        """
        result, _, slack = _fit_on_a_face_that_cancels_its_heavy_rows()
        record = result.rank_info
        assert 7.0 / 3.0 - slack <= result.effective_df <= 8.0 / 3.0 + slack
        assert np.all(record.feature_edf >= -slack)
        assert np.all(record.feature_edf <= 1.0 + slack)

    def test_a_face_the_factor_decided_reads_its_edf1_off_the_same_rows(self):
        """Wood's ``edf1`` on such a face is read off the projected rows, never the formed Gram.

        The face fit's influence ``F = I - (cc' + 3I)^-1`` on the face
        (``_fit_on_a_face_that_cancels_its_heavy_rows``) has eigenvalues
        ``mu`` of ``2/3`` and ``1 - 1/(|c|^2 + 3)``.  ``2F - F^2`` then has
        eigenvalues ``2 mu - mu^2`` of ``8/9`` and at most 1, so ``1 + sum
        edf1`` lies in ``[25/9, 26/9]``, and each share in ``[0, 1]``.
        Inference reads ``edf1`` with the Gram the fit formed, as
        ``fit_inference_info`` hands it over.  Mutation: f0077903 forms it
        from that Gram, whose entries of ``1e36`` round away the face's
        curvature.
        """
        from superglm.model.state_ops import _rank_edf1

        result, weights, slack = _fit_on_a_face_that_cancels_its_heavy_rows()
        record = result.rank_info
        edf = record.feature_edf[record.selected_columns].copy()
        edf1 = _rank_edf1(record, record.take_data_gram(weights), edf)
        assert 25.0 / 9.0 - 2 * slack <= 1.0 + np.sum(edf1) <= 26.0 / 9.0 + 2 * slack
        assert np.all(edf1 >= -2 * slack) and np.all(edf1 <= 1.0 + 2 * slack)

    def test_a_face_the_heavy_rows_reach_once_is_fitted_when_its_gram_rounds_a_zero_diagonal(
        self, monkeypatch
    ):
        """A face whose Gram rounds a diagonal to zero beside a nonzero row is decided by its rows.

        Two rows of weight ``1e15`` are ``v = (9, 7, 7, 5)`` and ``-v``, the
        binding row is ``c = (9, 7, 7, 0)``, eight unit rows are ``I`` and
        ``-I``, and ``S = I``.  On the face ``null(c)`` the heavy rows project
        to ``a``, ``5 sqrt(w) e_4`` exactly: they reach one direction and
        cancel the other two, where the formed ``Z' M Z`` keeps rounding of
        the order of their curvature.  The event is forced: every face Gram's
        smallest diagonal is set to ``-eps`` times its largest, which
        equilibration takes as zero, beside an entry of that size in its row.
        The face fit's influence is ``I - (2aa' + 3I)^-1``, with eigenvalues
        ``2/3`` twice and ``1 - 1/(2|a|^2 + 3)`` whatever direction rounding
        turns ``a``, so with the intercept the EDF is ``10/3`` to within
        ``1/(2|a|^2 + 3)``, below ``1e-16``, and the factor's error: its
        backward error ``gamma ||B||_F`` moves each of the face's 3 directions
        by at most twice that over ``sigma_min(B) >= sqrt(3)`` (Wedin).
        Mutation: an authoritative check that refuses only a materially
        negative diagonal raises "nonzero offdiagonal entry on a zero
        diagonal".
        """
        import superglm.solvers.irls_direct._finalise as irls_finalise
        from superglm._roundoff import gamma
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink
        from superglm.solvers.irls_direct import fit_irls_direct

        eps = np.finfo(float).eps
        on_face = irls_finalise._on_face
        forced = []

        def rounded_to_zero(matrix, face):
            out = on_face(matrix, face)
            if face is None:
                return out
            out = out.copy()
            k = int(np.argmin(np.diag(out)))
            j = (k + 1) % len(out)
            size = eps * np.max(np.abs(np.diag(out)))
            out[k, k], out[k, j], out[j, k] = -size, size, size
            forced.append(k)
            return out

        monkeypatch.setattr(irls_finalise, "_on_face", rounded_to_zero)
        v = np.array([9.0, 7.0, 7.0, 5.0])
        X = np.vstack((v, -v, np.eye(4), -np.eye(4)))
        y = np.r_[-1.0, 1.0, np.zeros(8)]
        weights = np.r_[1e15, 1e15, np.ones(8)]
        constraint = LinearConstraintSet(A=np.array([[9.0, 7.0, 7.0, 0.0]]), b=np.zeros(1))
        result, _ = fit_irls_direct(
            DesignMatrix([DenseGroupMatrix(X)], n=10, p=4),
            y,
            weights,
            Gaussian(),
            IdentityLink(),
            [GroupSlice("x", 0, 4, constraints=constraint)],
            lambda2=0.0,
            S_override=np.eye(4),
            weight_semantics="frequency",
        )
        record = result.rank_info
        assert forced
        assert record.face.shape == (4, 3)
        assert record.face_augmented.method == "qr_svd"
        n, p, width = 10, 4, 3
        rows = np.sqrt(2.0 * weights[0]) * (5.0 + gamma(p + 4) * np.sum(np.abs(v)))
        slack = 2 * width * gamma(n + width) * (rows + np.sqrt(3.0 * width)) / np.sqrt(3.0)
        assert abs(result.effective_df - 10.0 / 3.0) <= slack
        assert np.all(record.feature_edf >= -slack)
        assert np.all(record.feature_edf <= 1.0 + slack)

    def test_a_face_reads_its_edf_off_its_own_rows_whatever_layout_the_certified_factor_has(
        self, monkeypatch
    ):
        """A face's EDF and edf1 never read the rows of the fit's certified factor.

        That factor is promised only as a factor of the Hessian.  Certified
        with a response, as the dense step certifies it and the cache then
        hands to later callers, its rows mix data and penalty.  Both events
        are forced on a well-conditioned constrained fit.  Every
        certification carries a response, and the face's Gram is refused, so
        the factor decides the face.  The EDF and edf1 are then those of the
        face fit's own influence ``F = Z M Z'``, ``M = B^+ [AZ; 0]``, ``B =
        [AZ; PZ]``, formed here from the centred rows.  Mutation: f0077903
        zeroes the factor's last rows as its penalty and is off by 0.98 on
        one coefficient.  Reading the certified factor's first ``p`` rows on
        the face as its data rows is off by 4e-4, and right only when the
        certification carries no response.
        """
        import superglm.solvers.irls_direct._finalise as irls_finalise
        import superglm.solvers.irls_direct._fit as irls_fit
        from superglm._roundoff import gamma
        from superglm.distributions import Gaussian
        from superglm.links import IdentityLink
        from superglm.solvers.centered_system import penalty_factor
        from superglm.solvers.irls_direct import fit_irls_direct

        real_certify = irls_fit._certify_centered_factor
        responses: list[bool] = []

        def certify_with_a_response(dm, reuse, cache, system, W, *, response=None):
            responses.append(response is None)
            given = np.ones(dm.n) if response is None else response
            return real_certify(dm, reuse, cache, system, W, response=given)

        monkeypatch.setattr(irls_fit, "_certify_centered_factor", certify_with_a_response)
        monkeypatch.setattr(irls_finalise, "_face_formation_unresolved", lambda *_: True)
        rng = np.random.default_rng(5)
        n, p = 40, 3
        X = rng.normal(size=(n, p))
        y = X @ np.array([0.5, -0.5, 0.2]) + 0.1 * rng.normal(size=n)
        penalty = 0.5 * np.eye(p)
        # binding: the data put beta_2 below beta_1
        constraint = LinearConstraintSet(A=np.array([[-1.0, 1.0, 0.0]]), b=np.zeros(1))
        result, _ = fit_irls_direct(
            DesignMatrix([DenseGroupMatrix(X)], n=n, p=p),
            y,
            np.ones(n),
            Gaussian(),
            IdentityLink(),
            [GroupSlice("x", 0, p, constraints=constraint)],
            lambda2=0.0,
            S_override=penalty,
            weight_semantics="frequency",
        )
        record = result.rank_info
        assert any(responses) and record.face_augmented.method == "qr_svd"
        face = record.face
        rows = (X - X.mean(axis=0)) @ face
        B = np.vstack((rows, penalty_factor(penalty) @ face))
        M = np.linalg.pinv(B) @ np.vstack((rows, np.zeros((p, face.shape[1]))))
        F = face @ M @ face.T
        edf = np.diag(F)
        # the rows' and the SVD's backward errors over sigma_min(B), per direction (Wedin)
        bound = 8 * face.shape[1] * gamma(n + p) * np.linalg.cond(B)
        assert np.max(np.abs(record.feature_edf - edf)) <= bound
        assert np.max(np.abs(record.feature_edf1 - (2.0 * edf - np.diag(F @ F)))) <= 2 * bound


# ── Select=True tests ──────────────────────────────────────────
class TestDirectSolverSelect:
    def test_select_no_aliasing(self, select_data):
        """select=True with direct solver should converge in <= 10 IRLS iters."""
        X, y, w = select_data
        m = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "signal": Spline(n_knots=10, select=True),
                "noise": Spline(n_knots=10, select=True),
            },
        )
        m.fit(X, y, sample_weight=w)
        # Direct solver: no BCD aliasing → should converge fast
        assert m.result.n_iter <= 10
        assert m.result.converged


# ── REML + direct solver tests ────────────────────────────────
class TestREMLDirect:
    def test_reml_direct_convergence(self):
        """fit_reml() with selection_penalty=0 should converge using the direct solver."""
        # Use data with strong nonlinearity so REML finds a finite lambda
        rng = np.random.default_rng(123)
        n = 2000
        x1 = rng.uniform(18, 80, n)
        # Strong U-shape so REML doesn't push lambda→∞
        mu = np.exp(-2.0 + 0.002 * (x1 - 50) ** 2)
        y = rng.poisson(mu)
        X = pd.DataFrame({"DrivAge": x1})
        w = np.ones(n)

        m = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={"DrivAge": Spline(n_knots=10)},
        )
        m.fit_reml(X, y, sample_weight=w, max_reml_iter=50)

        assert hasattr(m, "_reml_lambdas")
        assert m._reml_result.converged

    def test_reml_direct_select_true(self, select_data):
        """REML + select=True + selection_penalty=0: should estimate both null and wiggle lambdas."""
        X, y, w = select_data
        m = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "signal": Spline(n_knots=10, select=True),
                "noise": Spline(n_knots=10, select=True),
            },
        )
        m.fit_reml(X, y, sample_weight=w, max_reml_iter=15)

        assert hasattr(m, "_reml_lambdas")
        lambdas = m._reml_lambdas

        # Should have entries for null and wiggle penalty components
        null_keys = [k for k in lambdas if ":null" in k]
        wiggle_keys = [k for k in lambdas if ":wiggle" in k]
        assert len(null_keys) >= 1
        assert len(wiggle_keys) >= 1

    def test_reml_direct_all_lambdas_estimated(self, select_data):
        """With direct solver, ALL lambdas are REML-estimated including 1-col groups."""
        X, y, w = select_data
        m = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "signal": Spline(n_knots=10, select=True),
                "noise": Spline(n_knots=10, select=True),
            },
        )
        m.fit_reml(X, y, sample_weight=w, max_reml_iter=15)

        lambdas = m._reml_lambdas
        # Null-space components (rank-1) should have been estimated (not stuck at initial value)
        null_keys = [k for k in lambdas if ":null" in k]
        for key in null_keys:
            # Lambda should differ from the initial value (0.1 default)
            # It may be close, but shouldn't be exactly the default
            assert lambdas[key] > 0

    def test_reml_direct_predict_after_fit(self, poisson_data):
        """predict/reconstruct work after REML + direct solver."""
        X, y, w = poisson_data
        m = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "DrivAge": Spline(n_knots=10),
                "Area": Categorical(),
            },
        )
        m.fit_reml(X, y, sample_weight=w, max_reml_iter=10)

        mu_hat = m.predict(X)
        assert mu_hat.shape == y.shape
        assert np.all(mu_hat > 0)

        rec = m.reconstruct_feature("DrivAge")
        assert "relativity" in rec

    def test_reml_direct_keeps_basis_fixed(self, poisson_data, monkeypatch):
        """The direct optimizer updates lambda weights without rebuilding the design matrix."""
        X, y, w = poisson_data
        m = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={
                "DrivAge": Spline(n_knots=10),
                "Area": Categorical(),
            },
        )

        def fail_rebuild(*args, **kwargs):
            raise AssertionError("The direct optimizer should not rebuild the design matrix")

        monkeypatch.setattr("superglm.model.base.rebuild_dm_with_lambdas", fail_rebuild)
        m.fit_reml(X, y, sample_weight=w, max_reml_iter=20)

        assert hasattr(m, "_reml_lambdas")
        assert "DrivAge" in m._reml_lambdas

    def test_exact_fit_gaussian_stops_at_its_fixed_point(self, monkeypatch):
        """A response the model fits to rounding ends each PIRLS solve in two iterations.

        Gaussian/identity is one penalised least-squares solve.  When the
        model reproduces its response exactly (a level effect plus the
        rounding a log-ratio leaves, |noise| <= 2.2e-16) the residuals and so
        the score's own scale are rounding, the relative score sits near 1,
        and the floors that would read it are never evaluated.  Both events
        are forced, so no BLAS or libm rounding decides them: the working
        response is ``y`` itself (``eta + (y - eta)`` without its rounding),
        so the second iteration of every solve returns the first one's
        coefficients bit for bit, and the capped score reads twice its bar.
        That second iteration is a fixed point: the solve stops there, with
        the floors resolved (``resolve_cap = inf``), instead of running every
        iteration of its budget at each smoothing parameter (2,802 iterations
        over 29 solves before the fix).
        """
        from superglm.features.numeric import Numeric
        from superglm.features.random_effect import RandomEffect

        rng = np.random.default_rng(0)
        n = 48
        level = np.tile(["x", "y"], n // 2)
        base = rng.uniform(1.0, 2.0, n)
        noise = np.log(base * 3.0) - np.log(3.0) - np.log(base)
        y = np.where(level == "y", np.log(0.6), 0.0) + noise
        assert np.max(np.abs(noise)) <= 4 * np.finfo(float).eps
        _force_constant_working_rows(monkeypatch, y)
        floor_verdicts = _force_unresolved_score(monkeypatch)
        X = pd.DataFrame(
            {
                "num": np.tile([4.0, 5.5, 6.5], n // 3),
                "a": level,
                "fam": np.repeat(["f1", "f2"], n // 2),
            }
        )
        m = SuperGLM(
            family="gaussian",
            features={"num": Numeric(), "a": Categorical(), "fam": RandomEffect()},
        )
        with warnings.catch_warnings():
            # the smoothing parameter of a family with no effect is not
            # identified by rounding residuals; its disclosure is not tested here
            warnings.simplefilter("ignore")
            m.fit_reml(X, y)
        profile = m._reml_profile
        # every solve ended at its fixed point, at most two iterations in (a
        # solve warm-started at its own fixed point stops on the first)
        assert len(floor_verdicts) == profile["irls_calls"]
        assert profile["irls_iters"] <= 2 * profile["irls_calls"]
        # the published verdict is the floor-resolved one: certified within
        # the floor, the limiting accuracy (not converged) above it
        np.testing.assert_allclose(
            profile["irls_mode_score"], profile["irls_mode_bar"] * floor_verdicts[-1], rtol=1e-15
        )
        stagnated = m._reml_result.terminal_refit_termination == "score_stagnated"
        assert stagnated == (floor_verdicts[-1] > 1.0)


# ── Rows across groups ─────────────────────────────────────────
def _orthonormal_pair(n: int = 200, seed: int = 0):
    """Two centred, orthonormal columns and a response whose least-squares slopes are both negative."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, 2))]))
    columns = q[:, 1:]
    y = 1.0 + columns @ np.array([-3.0, -1.0]) + 0.1 * rng.normal(size=n)
    return columns, y


@pytest.mark.parametrize("owner", [0, 1])
def test_qp_honours_a_row_across_two_groups(owner):
    """``beta_1 + beta_2 >= 0`` carried by either group holds both, where the free fit breaks it.

    With orthonormal columns the constrained least-squares fit is the Euclidean
    projection of the free one onto the row: ``((b_1 - b_2)/2, (b_2 - b_1)/2)``.
    """
    from superglm.distributions import Gaussian
    from superglm.links import IdentityLink
    from superglm.solvers.irls_direct import fit_irls_direct

    columns, y = _orthonormal_pair()
    free = columns.T @ y
    assert free.sum() < -1.0
    names = ["g1", "g2"]
    one = np.ones((1, 1))
    rows = LinearConstraintSet(one, np.zeros(1), linked=((names[1 - owner], one),))
    groups = [GroupSlice(name, i, i + 1) for i, name in enumerate(names)]
    groups[owner].constraints = rows
    result, _ = fit_irls_direct(
        DesignMatrix(
            [DenseGroupMatrix(columns[:, [0]]), DenseGroupMatrix(columns[:, [1]])], 200, 2
        ),
        y,
        np.ones(200),
        Gaussian(),
        IdentityLink(),
        groups,
        lambda2=0.0,
        weight_semantics="frequency",
    )
    half = (free[0] - free[1]) / 2.0
    np.testing.assert_allclose(result.beta, [half, -half], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.rank_info.face_rows @ result.beta, 0.0, atol=1e-12)
    assert np.count_nonzero(result.rank_info.face_rows) == 2


def _per_group_stack(groups, p):
    """The constraint system as one block per constrained group, each at its own columns."""
    blocks, bounds = [], []
    for g in groups:
        if g.constraints is not None:
            block = np.zeros((g.constraints.n_constraints, p))
            block[:, g.sl] = g.constraints.A
            blocks.append(block)
            bounds.append(g.constraints.b)
    return np.vstack(blocks), np.concatenate(bounds)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_constrained_fits_hand_the_qp_the_per_group_stack(monkeypatch, method):
    """Pins the constraint system an existing constrained fit hands its QP.

    A model whose rows each stay inside one group (a monotone spline, a capped
    categorical, a free term between them) solves under ``A beta >= b`` with one
    block per constrained group at that group's columns, in group order. The QP
    is a function of that system, so equal arrays are an equal fit.
    """
    import superglm.solvers.irls_direct._qp as irls_qp
    from superglm import Constraint, Numeric

    build = irls_qp._IRLSDirectQPStep.__init__
    seen = []

    def recording(self, groups, p, family, link):
        build(self, groups, p, family, link)
        seen.append((self.A_all, self.b_all, *_per_group_stack(groups, p)))

    monkeypatch.setattr(irls_qp._IRLSDirectQPStep, "__init__", recording)
    rng = np.random.default_rng(11)
    n = 600
    X = pd.DataFrame(
        {"x": rng.uniform(0, 10, n), "z": rng.normal(size=n), "r": rng.choice(list("NSE"), n)}
    )
    y = rng.poisson(np.exp(-0.5 + 0.05 * X["x"] + 0.4 * (X["r"] == "S"))).astype(float)
    C = Constraint.fit
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={
            "x": Spline(kind="ps", k=8, constraint=C.increasing),
            "z": Numeric(),
            "r": Categorical(constraint=C.cap(0.9, 1.1)),
        },
    )
    getattr(model, method)(X, y)
    assert seen
    for A_all, b_all, A_groups, b_groups in seen:
        assert A_all.dtype == A_groups.dtype and b_all.dtype == b_groups.dtype
        np.testing.assert_array_equal(A_all, A_groups)
        np.testing.assert_array_equal(b_all, b_groups)
        assert np.any(A_all[:, -2:]) and not np.any(A_all[:, model._groups[1].sl])


@pytest.mark.parametrize("owner", ["u", "v"])
def test_a_binding_row_across_two_terms_reports_closed_form_edf_and_standard_errors(
    monkeypatch, owner
):
    """EDF and standard errors under a binding row across two terms, against a closed form.

    Two centred orthonormal columns, an intercept and the row ``beta_u + beta_v
    >= 0``, which binds. The fit keeps one slope direction, ``(1, -1)``: its
    influence on the coefficients is ``[[1/2, -1/2], [-1/2, 1/2]]``, so each
    term has half a degree of freedom and the model two with the intercept.
    The covariance is the rule-free one, ``phi I``, with ``phi`` the residual
    sum of squares over ``n - 2``.

    Mutation: with the row embedded at its owner's column only, the owner's
    coefficient is held at zero, and the terms report 0 and 1.
    """
    import superglm.model.base as model_base
    from superglm import Numeric

    columns, y = _orthonormal_pair()
    other = "v" if owner == "u" else "u"
    build = model_base.model_build_design_matrix

    def build_with_the_row(model, *args, **kwargs):
        built = build(model, *args, **kwargs)
        group = next(g for g in model._groups if g.name == owner)
        one = np.ones((1, 1))
        group.constraints = LinearConstraintSet(one, np.zeros(1), linked=((other, one),))
        group.monotone_engine = "qp"
        return built

    monkeypatch.setattr(model_base, "model_build_design_matrix", build_with_the_row)
    X = pd.DataFrame(columns, columns=["u", "v"])
    model = SuperGLM(
        family="gaussian", selection_penalty=0.0, features={"u": Numeric(), "v": Numeric()}
    ).fit(X, y)

    free = columns.T @ y
    half = (free[0] - free[1]) / 2.0
    residual = y - y.mean() - half * (columns[:, 0] - columns[:, 1])
    phi = residual @ residual / (len(y) - 2)
    tight = {"rtol": 1e-9, "atol": 1e-12}
    np.testing.assert_allclose(model.result.beta, [half, -half], **tight)
    np.testing.assert_allclose(model.predict(X), y - residual, **tight)
    np.testing.assert_allclose(model.result.effective_df, 2.0, **tight)
    np.testing.assert_allclose(model.result.phi, phi, **tight)
    for name in ("u", "v"):
        term = model.term_inference(name)
        np.testing.assert_allclose(term.edf, 0.5, **tight)
        np.testing.assert_allclose(term.se_log_relativity, np.sqrt(phi), **tight)
    covariance, _ = model._coef_covariance
    np.testing.assert_allclose(covariance, phi * np.eye(2), rtol=1e-9, atol=1e-9 * phi)
    np.testing.assert_allclose(np.sqrt(np.ones(2) @ covariance @ np.ones(2)), np.sqrt(2.0 * phi))
