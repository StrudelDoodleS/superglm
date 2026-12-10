"""What a distributional fit's stops compare its score and its gains with (#918)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from superglm import NegativeBinomialLS, SuperLSS, cat, s

from .test_distributional_newton_curvature_refresh import _controlled_endgame


class _ShiftedNegativeBinomial(NegativeBinomialLS):
    """Negative binomial rows whose log-likelihood each carry a constant the stops can see."""

    constant = 0.0

    def evaluate_natural(self, y, theta, plan, *, derivative_order=2):
        natural = super().evaluate_natural(y, theta, plan, derivative_order=derivative_order)
        return replace(
            natural,
            optimizing_log_likelihood=natural.optimizing_log_likelihood + self.constant,
            parameter_independent_carrier=natural.parameter_independent_carrier - self.constant,
        )


class _FarShiftedNegativeBinomial(_ShiftedNegativeBinomial):
    constant = 1e9


def _counts(scale):
    """Twenty overdispersed counts whose mean falls from ``200 scale`` to ``2 scale``."""
    x = np.linspace(0, 1, 20)
    return pd.DataFrame({"x": x}), np.round(scale * (100 - 99 * x) * np.tile([1, 3], 10))


def _fitted(scale, method, *, family=None, discrete=False, **options):
    X, y = _counts(scale)
    family = NegativeBinomialLS() if family is None else family
    model = SuperLSS(family, family.mean(s("x", k=8)), family.theta(), discrete=discrete)
    if method == "fit":
        options["lambdas"] = {"mean:x#wiggle": 3.0}
    getattr(model, method)(X, y, **options)
    parameters = model.predict_parameters(X)
    return model, np.column_stack([parameters["mean"], parameters["theta"]])


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("scale", [100.0, 1000.0])
@pytest.mark.parametrize(
    ("method", "options", "settled"),
    [
        ("fit", {}, {"inner_tol": 1e-12}),
        ("fit_reml", {}, {"inner_tol": 1e-10, "reml_tol": 1e-8}),
        ("fit_reml", {"outer": "efs"}, {"inner_tol": 1e-10, "practical_reml": False}),
    ],
    ids=["fit", "fit_reml", "fit_reml-efs"],
)
def test_a_fit_to_large_counts_settles_before_it_stops(method, options, settled, scale, discrete):
    """The default fit is the settled one to a tenth of a percent, whatever the counts' size."""
    model, fitted = _fitted(scale, method, discrete=discrete, **options)
    _, reference = _fitted(scale, method, discrete=discrete, **options, **settled)
    assert model.result_.converged
    np.testing.assert_allclose(fitted, reference, rtol=1e-3)
    if method == "fit_reml" and not options:
        assert model.smoothing_convergence_reason_ == "stationary"


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_constant_in_the_log_likelihood_does_not_move_the_fit(method):
    """Log-likelihoods a constant apart describe the same data, so they stop at the same fit."""
    _, fitted = _fitted(1.0, method, family=_ShiftedNegativeBinomial())
    _, shifted = _fitted(1.0, method, family=_FarShiftedNegativeBinomial())
    np.testing.assert_allclose(shifted, fitted, rtol=1e-4)


@pytest.mark.parametrize("curvature", [1.0, 1e-3], ids=["curved", "flat"])
def test_a_search_follows_a_slope_a_far_larger_objective_would_hide(monkeypatch, curvature):
    """An objective of 1e9 hides no slope, of a curved direction or of an almost flat one."""
    slope, hessian = np.array([0.0, 0.01]), np.diag([1.0, curvature])
    _, steps, _ = _controlled_endgame(
        monkeypatch,
        lambda r: 1e9 + slope @ r + 0.5 * r @ hessian @ r,
        lambda r: slope + hessian @ r,
        lambda r: hessian,
        certificate=0.0,
        budget=1,
        penalty_hessian=lambda r: hessian,
        handed_off=True,
    )
    assert steps and steps[0].accepted


@pytest.mark.pins_behaviour
def test_a_slope_within_its_own_error_is_settled_however_large_the_objective():
    """Pin the report of a search that ends at the error its slope is computed to."""
    model, _ = _fitted(100.0, "fit_reml")
    smoothing = model._require_fitted().smoothing
    (name,) = smoothing.terminal_gradient_certificate
    ended = replace(
        smoothing,
        objective=-1e9,
        terminal_projected_gradient_norm=1e-4,
        terminal_gradient_certificate={name: 2e-4},
    )
    assert ended.terminal_evidence_fresh


@pytest.mark.pins_behaviour
def test_a_fit_that_runs_away_still_stops():
    """Pin the length of a fit whose level has no response: its coefficient has no finite value."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"level": rng.choice(list("abcd"), 500)})
    y = np.where(X["level"] == "d", 0, rng.negative_binomial(1.5, 0.6, 500)).astype(float)
    family = NegativeBinomialLS()
    model = SuperLSS(family, family.mean(cat("level")), family.theta(), separation="ignore")
    model.fit(X, y)
    assert model.result_.converged
    assert model.result_.n_inner_iter < 30
