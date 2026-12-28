"""Integration regressions for family-correct REML scale profiling."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from superglm.distributions import Gamma, Gaussian, Tweedie
from superglm.links import IdentityLink, LogLink
from superglm.model import reml_finalize
from superglm.reml.gradient import reml_direct_gradient, reml_direct_hessian
from superglm.reml.objective import REMLObjectiveEvaluation, reml_laml_objective
from superglm.reml.scale import (
    prepare_gamma_reml_scale_data,
    profile_gaussian_reml_scale,
)
from superglm.solvers.pirls import PIRLSResult
from superglm.types import GroupSlice, PenaltyComponent


class _CachedDesign:
    def __init__(self, group_matrices=None, p: int = 1):
        self.group_matrices = [] if group_matrices is None else group_matrices
        self.p = p

    def matvec(self, beta):
        del beta
        raise AssertionError("cached objective must not expand the design")


def _result(
    *,
    beta: np.ndarray | None = None,
    deviance: float = 4.1,
    hessian_rank: int = 2,
) -> PIRLSResult:
    if beta is None:
        beta = np.array([0.4])
    return PIRLSResult(
        beta=beta,
        intercept=0.2,
        n_iter=1,
        deviance=deviance,
        converged=True,
        phi=1.0,
        effective_df=0.0,
        log_det_H=float(np.log(7.0)),
        reml_hessian_rank=hessian_rank,
    )


def _cached_gaussian_objective(
    y: np.ndarray,
    weights: np.ndarray,
    semantics: str = "frequency",
) -> REMLObjectiveEvaluation:
    evaluation = reml_laml_objective(
        _CachedDesign(),
        Gaussian(),
        IdentityLink(),
        [],
        y,
        _result(),
        {},
        weights,
        np.zeros_like(y),
        XtWX=np.array([[5.0]]),
        log_det_H=float(np.log(7.0)),
        S_override=np.array([[2.0]]),
        return_evaluation=True,
        weight_semantics=semantics,
    )
    assert isinstance(evaluation, REMLObjectiveEvaluation)
    return evaluation


def test_gaussian_objective_uses_full_wood_scale_criterion_and_frequency_size() -> None:
    y = np.array([0.3, 0.9, 1.7])
    weights = np.array([2.0, 1.0, 3.0])

    evaluation = _cached_gaussian_objective(y, weights)

    penalty_quad = 0.4 * 2.0 * 0.4
    expected_scale = profile_gaussian_reml_scale(
        penalized_deviance=4.1 + penalty_quad,
        likelihood_size=float(np.sum(weights)),
        penalty_nullity=1.0,
    )
    expected = expected_scale.criterion + 0.5 * (np.log(7.0) - np.log(2.0))
    assert evaluation.value == pytest.approx(expected, rel=1e-13)
    assert evaluation.profiled_scale == expected_scale
    assert evaluation.penalty_nullity == 1.0


def test_gaussian_objective_prior_weights_use_the_row_count_and_the_weight_constant() -> None:
    y = np.array([0.3, 0.9, 1.7])
    weights = np.array([2.0, 1.0, 3.0])

    evaluation = _cached_gaussian_objective(y, weights, semantics="prior")

    penalty_quad = 0.4 * 2.0 * 0.4
    expected_scale = profile_gaussian_reml_scale(
        penalized_deviance=4.1 + penalty_quad,
        likelihood_size=float(len(y)),
        penalty_nullity=1.0,
        saturated_log_weight=float(0.5 * np.sum(np.log(weights))),
    )
    expected = expected_scale.criterion + 0.5 * (np.log(7.0) - np.log(2.0))
    assert evaluation.value == pytest.approx(expected, rel=1e-13)
    assert evaluation.profiled_scale == expected_scale


def test_gaussian_objective_frequency_weights_match_expanded_rows() -> None:
    y = np.array([0.3, 0.9, 1.7])
    weights = np.array([2, 1, 3], dtype=np.float64)
    repeated_y = np.repeat(y, weights.astype(int))

    weighted = _cached_gaussian_objective(y, weights)
    expanded = _cached_gaussian_objective(repeated_y, np.ones_like(repeated_y))

    assert weighted.value == pytest.approx(expanded.value, rel=1e-14)
    assert weighted.profiled_scale == expanded.profiled_scale


def _single_penalty_inputs():
    omega = np.array([[1.5]])
    group_matrix = SimpleNamespace(R_inv=np.eye(1), omega=omega)
    penalty = PenaltyComponent(
        name="smooth",
        group_name="smooth",
        group_index=0,
        group_sl=slice(0, 1),
        omega_raw=omega,
        omega_ssp=omega,
        rank=1.0,
    )
    return group_matrix, penalty


def test_gradient_and_hessian_use_profile_inverse_scale_and_its_fd_curvature() -> None:
    group_matrix, penalty = _single_penalty_inputs()
    result = _result(beta=np.array([0.7]), deviance=3.2)
    lambdas = {"smooth": 1.8}
    inverse = np.array([[0.31]])
    profile = profile_gaussian_reml_scale(4.5, 9.0, 1.0)

    gradient = reml_direct_gradient(
        [group_matrix],
        result,
        inverse,
        lambdas,
        phi_hat=123.0,
        inverse_phi=profile.inverse_phi,
        reml_penalties=[penalty],
    )
    q = lambdas["smooth"] * float(result.beta @ penalty.omega_ssp @ result.beta)
    trace = float(np.trace(inverse @ penalty.omega_ssp))
    expected_gradient = 0.5 * (profile.inverse_phi * q + lambdas["smooth"] * trace - 1.0)
    assert gradient[0] == pytest.approx(expected_gradient)

    baseline = reml_direct_hessian(
        [group_matrix],
        SimpleNamespace(scale_known=True),
        inverse,
        lambdas,
        gradient=gradient,
        pirls_result=result,
        inverse_phi=profile.inverse_phi,
        reml_penalties=[penalty],
    )
    corrected = reml_direct_hessian(
        [group_matrix],
        Gaussian(),
        inverse,
        lambdas,
        gradient=gradient,
        pirls_result=result,
        inverse_phi=profile.inverse_phi,
        d_inverse_phi_d_penalized_deviance=(profile.d_inverse_phi_d_penalized_deviance),
        reml_penalties=[penalty],
    )

    step = 1.0e-5
    inverse_lo = profile_gaussian_reml_scale(4.5 - step * q, 9.0, 1.0).inverse_phi
    inverse_hi = profile_gaussian_reml_scale(4.5 + step * q, 9.0, 1.0).inverse_phi
    fd_profile_curvature = 0.5 * q * (inverse_hi - inverse_lo) / (2.0 * step)
    assert (corrected - baseline)[0, 0] == pytest.approx(
        fd_profile_curvature,
        rel=2.0e-10,
        abs=2.0e-12,
    )


@pytest.mark.pins_behaviour
def test_finalize_profiles_phi_from_post_qp_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Control: phi is profiled from the post-QP state, as on master.

    Only the model double changed (it gains the ``_specs`` the label reader reads).
    """
    initial = _result(beta=np.array([0.2]), deviance=8.0)
    post_qp = _result(beta=np.array([0.8]), deviance=2.5)
    best = SimpleNamespace(
        pirls_result=initial,
        lambdas={"smooth": 1.0},
        n_reml_iter=2,
        converged=True,
        curvature_source="fisher",
    )
    dm = SimpleNamespace(p=1, group_matrices=[], matvec=lambda beta: np.zeros(3))
    model = SimpleNamespace(
        _distribution=Gaussian(),
        _link=IdentityLink(),
        _dm=dm,
        _groups=[],
        _specs={},
        _interaction_specs={},
        _discrete=False,
        _direct_solve="auto",
    )
    monkeypatch.setattr(
        reml_finalize,
        "build_penalty_context",
        lambda *args, **kwargs: ([], {}, {}),
    )
    monkeypatch.setattr(
        reml_finalize,
        "maybe_qp_passthrough_refit",
        lambda *args, **kwargs: post_qp,
    )
    # The terminal unconstrained refit: the optimizer's state, unchanged.
    monkeypatch.setattr(reml_finalize, "rebuild_dm_with_lambdas", lambda *args, **kwargs: dm)
    monkeypatch.setattr(reml_finalize, "_map_beta_between_bases", lambda beta, *args: beta)
    monkeypatch.setattr(reml_finalize, "_map_centred_state_between_bases", lambda *args: None)
    monkeypatch.setattr(reml_finalize, "centred_warm_start", lambda *args: None)
    monkeypatch.setattr(
        reml_finalize.IdentifiedLaplace,
        "for_design",
        classmethod(lambda cls, *args, **kwargs: cls()),
    )
    monkeypatch.setattr(
        reml_finalize, "fit_irls_direct", lambda *args, **kwargs: (initial, None, None)
    )

    monkeypatch.setattr(
        reml_finalize,
        "compute_profiled_phi",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("coherent QP evaluation must own its profiled scale")
        ),
    )
    monkeypatch.setattr(reml_finalize, "update_reml_r_inv", lambda *args, **kwargs: None)
    monkeypatch.setattr(reml_finalize, "restore_qp_group_state", lambda *args, **kwargs: None)

    reml_finalize.finalize_reml_fit(
        model,
        best=best,
        reml_groups=[],
        reml_penalties=[],
        y=np.array([0.5, 1.0, 1.5]),
        sample_weight=np.ones(3),
        offset=None,
        offset_arr=np.zeros(3),
        max_pirls_iter=2,
        pirls_tol=1.0e-6,
        qp_passthrough=True,
        qp_saved_state=[],
        profile={},
        total_start=0.0,
        compute_fit_stats=lambda *args, **kwargs: {},
    )

    evaluation = reml_laml_objective(
        dm,
        model._distribution,
        model._link,
        [],
        np.array([0.5, 1.0, 1.5]),
        post_qp,
        best.lambdas,
        np.ones(3),
        np.zeros(3),
        log_det_H=post_qp.log_det_H,
        hessian_rank=post_qp.reml_hessian_rank,
        S_override=np.zeros((1, 1)),
        reml_penalties=[],
        return_evaluation=True,
        weight_semantics="frequency",
    )
    assert isinstance(evaluation, REMLObjectiveEvaluation)
    assert evaluation.profiled_scale is not None
    assert best.curvature_source == "fisher"
    assert best.objective == pytest.approx(evaluation.value)
    assert model._result.phi_likelihood == pytest.approx(evaluation.profiled_scale.phi)


def test_reduced_tweedie_phi_uses_penalty_nullity_not_penalty_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    penalty_matrix = np.diag([2.0, 0.0])
    penalty = PenaltyComponent(
        name="smooth",
        group_name="smooth",
        group_index=0,
        group_sl=slice(0, 2),
        omega_raw=penalty_matrix,
        omega_ssp=penalty_matrix,
        rank=1.0,
    )
    result = _result(beta=np.array([0.5, 0.25]), deviance=4.0, hessian_rank=3)
    model = SimpleNamespace(
        _distribution=Tweedie(p=1.5),
        _dm=SimpleNamespace(p=2, group_matrices=[]),
        _groups=[],
    )
    monkeypatch.setattr(
        reml_finalize,
        "build_penalty_matrix",
        lambda *args, **kwargs: penalty_matrix,
    )
    y = np.ones(10)

    phi = reml_finalize.compute_profiled_phi(
        model,
        y=y,
        sample_weight=np.ones_like(y),
        lambdas={"smooth": 1.0},
        reml_penalties=[penalty],
        pirls_result=result,
    )

    penalized_deviance = result.deviance + float(result.beta @ penalty_matrix @ result.beta)
    # Full coefficient rank 3 minus penalty rank 1 leaves intercept plus one
    # unpenalized slope: M_p=2, not the penalty rank of one.
    assert phi == pytest.approx(penalized_deviance / (len(y) - 2.0))


def test_direct_gamma_prepares_rows_once_and_reuses_reduced_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import superglm.reml.direct as direct

    group_matrix, penalty = _single_penalty_inputs()
    dm = _CachedDesign([group_matrix])
    y = np.array([0.4, 0.8, 1.2, 2.0, 3.0])
    weights = np.ones_like(y)
    prepare_calls = 0
    forwarded_ids: list[int] = []
    real_prepare = prepare_gamma_reml_scale_data
    real_objective = reml_laml_objective

    def counted_prepare(distribution, actual_y, actual_weights, *, weight_semantics):
        nonlocal prepare_calls
        prepare_calls += 1
        return real_prepare(actual_y, actual_weights, weight_semantics=weight_semantics)

    fit_calls = 0

    def fake_fit(*args, lambda2, **kwargs):
        nonlocal fit_calls
        del args, kwargs
        fit_calls += 1
        lam = float(lambda2["smooth"])
        result = _result(beta=np.array([0.3 + 0.01 * lam]), deviance=2.4)
        return result, np.eye(1), np.eye(1)

    def captured_objective(*args, **kwargs):
        forwarded_ids.append(id(kwargs["scale_profile"]))
        return real_objective(*args, **kwargs)

    monkeypatch.setattr(direct, "prepare_reml_scale_data", counted_prepare)
    monkeypatch.setattr(direct, "fit_irls_direct", fake_fit)
    monkeypatch.setattr(direct, "reml_laml_objective", captured_objective)
    monkeypatch.setattr(
        direct,
        "build_penalty_matrix",
        lambda *args, **kwargs: np.array(
            [[float(args[2]["smooth"] if len(args) > 2 else kwargs["lambdas"]["smooth"])]]
        ),
    )
    monkeypatch.setattr(direct, "reml_direct_gradient", lambda *args, **kwargs: np.ones(1))
    monkeypatch.setattr(direct, "reml_direct_hessian", lambda *args, **kwargs: np.ones((1, 1)))
    monkeypatch.setattr(direct, "reml_w_correction", lambda *args, **kwargs: None)

    direct.optimize_direct_reml(
        dm,
        Gamma(),
        LogLink(),
        [GroupSlice(name="smooth", start=0, end=1)],
        False,
        y,
        weights,
        np.zeros_like(y),
        [(0, GroupSlice(name="smooth", start=0, end=1))],
        {"smooth": 1.0},
        {"smooth": 1.0},
        max_reml_iter=1,
        reml_tol=1.0e-8,
        verbose=False,
        reml_penalties=[penalty],
        weight_semantics="prior",
    )

    assert fit_calls >= 3
    assert prepare_calls == 1
    assert len(forwarded_ids) >= 2
    assert len(set(forwarded_ids)) == 1


@pytest.mark.parametrize("value", [3.0, 0.0, -2e5])
@pytest.mark.parametrize("discrete", [False, True])
def test_a_constant_gaussian_response_fits_under_reml(value: float, discrete: bool) -> None:
    """A user calling ``fit_reml()`` on a constant Gaussian response (exact or binned) would hit a positive-deviance ValueError instead of fitting the constant cleanly with zero deviance."""
    import pandas as pd

    from superglm import RandomEffect, Spline, SuperGLM

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.uniform(size=400), "g": rng.integers(0, 8, 400).astype(str)})
    model = SuperGLM(
        family="gaussian",
        features={"x": Spline(n_knots=6), "g": RandomEffect()},
        discrete=discrete,
    )
    model.fit_reml(X, np.full(400, value))
    np.testing.assert_allclose(model.predict(X), value, rtol=1e-12, atol=1e-12)
    assert model.reml_diagnostics()["converged"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        str(model.summary())


@pytest.mark.pins_behaviour
def test_gaussian_fit_publishing_its_scale_reads_no_weight_logarithms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins that a prior-weighted Gaussian ``fit`` publishes both scales without the
    REML criterion's saturated ``sum(log w)``: its scale reads the likelihood size
    alone. ``fit_reml``, whose criterion reads that term, forms it, which shows the
    count sees the call."""
    import sys

    import pandas as pd

    import superglm.reml.scale as scale
    from superglm import Spline, SuperGLM

    real_terms = scale.gaussian_saturated_log_weight
    calls = 0

    def counted_terms(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_terms(*args, **kwargs)

    for module in list(sys.modules.values()):
        if getattr(module, "gaussian_saturated_log_weight", None) is real_terms:
            monkeypatch.setattr(module, "gaussian_saturated_log_weight", counted_terms)

    rng = np.random.default_rng(3)
    x = rng.uniform(-2.0, 2.0, 400)
    weights = rng.uniform(0.5, 2.0, 400)
    y = np.sin(x) + rng.normal(0.0, 1.0, 400) / np.sqrt(weights)
    X = pd.DataFrame({"x": x})

    def fitted(method: str):
        model = SuperGLM(
            family="gaussian", features={"x": Spline(n_knots=6)}, weight_semantics="prior"
        )
        getattr(model, method)(X, y, sample_weight=weights)
        return model.result

    result = fitted("fit")
    assert calls == 0
    assert np.isfinite(result.phi_likelihood) and result.phi_likelihood > 0.0
    fitted("fit_reml")
    assert calls >= 1


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_gaussian_reml_fit_reduces_the_weights_once_for_its_scale(
    monkeypatch: pytest.MonkeyPatch, semantics: str
) -> None:
    """Over a complete Gaussian ``fit_reml``, the scale profile reduces the weights
    no more than master did: the likelihood size once per profile, where the
    family prepares it, and the saturated term's ``sum(log w)`` once more under
    prior weights. ``reml.scale`` reduces no weight to a size, and under
    frequency weights, whose saturated term is zero, it reads none."""
    import os
    import sys

    import pandas as pd

    from superglm import Spline, SuperGLM

    n = 400
    rng = np.random.default_rng(3)
    x = rng.uniform(-2.0, 2.0, n)
    # Replication counts are integral; precisions need not be.
    if semantics == "prior":
        weights = rng.uniform(0.5, 2.0, n)
    else:
        weights = rng.integers(1, 4, n).astype(np.float64)
    y = np.sin(x) + rng.normal(0.0, 1.0, n) / np.sqrt(weights)
    scale_file = os.path.join("superglm", "reml", "scale.py")
    reductions: list[str] = []

    def counted(name, real):
        def reduction(a, *args, **kwargs):
            caller = sys._getframe(1).f_code.co_filename
            if caller.endswith(scale_file) and np.shape(a) == (n,):
                reductions.append(name)
            return real(a, *args, **kwargs)

        return reduction

    monkeypatch.setattr(np, "sum", counted("sum", np.sum))
    monkeypatch.setattr(np, "count_nonzero", counted("count_nonzero", np.count_nonzero))
    real_profile = Gaussian.scale_profile
    profiles = 0

    def counted_profile(self, *args, **kwargs):
        nonlocal profiles
        profiles += 1
        return real_profile(self, *args, **kwargs)

    monkeypatch.setattr(Gaussian, "scale_profile", counted_profile)
    model = SuperGLM(
        family="gaussian", features={"x": Spline(n_knots=6)}, weight_semantics=semantics
    )
    model.fit_reml(pd.DataFrame({"x": x}), y, sample_weight=weights)
    assert profiles >= 1
    assert np.isfinite(model.result.phi) and model.result.phi > 0.0
    # Under prior weights every reduction left in ``reml.scale`` is a log-weight sum.
    expected = ["sum"] * profiles if semantics == "prior" else []
    assert reductions == expected


@pytest.mark.pins_behaviour
def test_a_family_forwarding_to_gamma_publishes_pearsons_scale() -> None:
    """Pins the likelihood scale of a custom family that forwards its reads to Gamma: Pearson's.

    Such a family is not a Gamma and declares no scale profile of its own, so its
    fit publishes Pearson's estimate, not Gamma's maximum-likelihood one.
    """
    import pandas as pd

    from superglm import Spline, SuperGLM

    class Forwards:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    n = 100
    x = np.linspace(0.0, 1.0, n)
    y = np.random.default_rng(13).gamma(3.0, np.exp(x) / 3.0)
    frame = pd.DataFrame({"x": x})
    model = SuperGLM(
        family=Forwards(Gamma()),
        link="log",
        features={"x": Spline(n_knots=5)},
        weight_semantics="frequency",
    )
    model.fit(frame, y, sample_weight=np.ones(n))
    result = model.result
    mu = np.asarray(model.predict(frame))
    pearson = float(np.sum((y - mu) ** 2 / mu**2)) / (n - result.effective_df)
    assert result.phi_likelihood_method == "pearson"
    np.testing.assert_allclose(result.phi_likelihood, pearson, rtol=1e-10)


@pytest.mark.pins_behaviour
def test_a_proxy_presenting_gaussian_fits_as_a_gaussian() -> None:
    """Pins the fit of a family proxy that presents Gaussian's class: least squares.

    ``isinstance`` reads the class the proxy presents, so its means are
    unbounded and a negative response fits by ordinary least squares.
    """
    import pandas as pd

    from superglm import Numeric, SuperGLM

    class Presents:
        def __init__(self, inner):
            self._inner = inner

        @property
        def __class__(self):
            return type(self._inner)

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    x = np.arange(20.0)
    y = -5.0 + 0.05 * x + 0.1 * np.sin(x)
    frame = pd.DataFrame({"x": x})
    model = SuperGLM(
        family=Presents(Gaussian()),
        link="identity",
        features={"x": Numeric()},
        selection_penalty=0,
        weight_semantics="frequency",
    )
    model.fit(frame, y, sample_weight=np.ones(20))
    least_squares = np.polyval(np.polyfit(x, y, 1), x)
    np.testing.assert_allclose(model.predict(frame), least_squares, rtol=1e-9)
