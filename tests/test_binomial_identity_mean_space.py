"""Binomial/identity fits stay inside the binomial mean space.

The identity link maps the line onto itself, so the parameter space is
``{beta : 0 < X beta + offset < 1}`` and the maximum can lie on its boundary
(Donoghoe & Marschner 2014, Comput. Stat. Data Anal. 80).  Step halving keeps
every trial inside, as R's glm and glm2 halve a step with an invalid mean
(Marschner 2011, R Journal 3(2)), and a state holding rows at a clipped
probability is reported as not converged, never refused.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import LinearConstraint, minimize
from scipy.special import xlogy

from superglm import (
    BSplineSmooth,
    Categorical,
    Constraint,
    ConvergenceWarning,
    Numeric,
    Spline,
    SuperGLM,
)
from superglm.links import IdentityLink


def _eta(model):
    return model._dm.matvec(model.result.beta) + model.result.intercept


def _constrained_mle(x, y):
    """Fitted probabilities of ``a + b x`` maximising the binomial likelihood inside (0, 1)."""
    design = np.column_stack([np.ones(len(x)), x])

    def negative(beta):
        mu = design @ beta
        return -np.mean(xlogy(y, mu) + xlogy(1.0 - y, 1.0 - mu))

    def gradient(beta):
        mu = design @ beta
        return design.T @ ((1.0 - y) / (1.0 - mu) - y / mu) / len(y)

    result = minimize(
        negative,
        np.array([0.5, 0.0]),
        jac=gradient,
        constraints=LinearConstraint(design, 1e-12, 1.0 - 1e-12),
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert result.success, result.message
    return design @ result.x


@pytest.mark.parametrize(
    ("direct_solve", "selection_penalty"),
    [("auto", 0.0), ("qr", 0.0), ("auto", 0.01)],
    ids=["direct", "qr", "selection"],
)
def test_a_maximum_on_the_boundary_is_feasible_and_not_converged(direct_solve, selection_penalty):
    # The constrained maximum of y = (0, 0, 1, 1) on x = (0, 1/3, 2/3, 1) is
    # p = x: rows 0 and 3 sit on the boundary, where the score does not vanish.
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 4)})
    model = SuperGLM(
        family="binomial",
        link="identity",
        selection_penalty=selection_penalty,
        direct_solve=direct_solve,
        features={"x": Numeric()},
    )
    with pytest.warns(ConvergenceWarning, match="probability of 0 or 1") as caught:
        model.fit(X, np.array([0.0, 0.0, 1.0, 1.0]))
    assert [item.filename for item in caught] == [__file__]
    assert "logit link" in model.diagnostics()["_model"]["convergence_note"]
    assert not model.result.converged
    assert model.result.termination_reason == "mean_space_boundary"
    assert model.result.mean_space_boundary_rows == 2
    eta = _eta(model)
    assert np.all((eta > 0.0) & (eta < 1.0))
    np.testing.assert_allclose(model.predict(X), X["x"].to_numpy(), atol=1e-6)


def test_fit_reml_without_smoothing_gives_the_boundary_advice():
    # No term carries a smoothing parameter, so fit_reml fits the coefficients once.
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 4)})
    model = SuperGLM(
        family="binomial", link="identity", selection_penalty=0, features={"x": Numeric()}
    )
    with pytest.warns(ConvergenceWarning, match="logit link") as caught:
        model.fit_reml(X, np.array([0.0, 0.0, 1.0, 1.0]))
    assert model.result.termination_reason == "mean_space_boundary"
    assert {item.filename for item in caught} == {__file__}


@pytest.mark.parametrize(("seed", "interior"), [(0, False), (2, True)])
def test_a_fit_reaches_the_constrained_maximum_inside_the_space(seed, interior):
    # p = x puts the maximum on the boundary for seed 0 and just inside it for seed 2
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, 2000)
    y = rng.binomial(1, x).astype(float)
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = SuperGLM(
            family="binomial", link="identity", selection_penalty=0, features={"x": Numeric()}
        ).fit(X, y)
    assert model.result.converged is interior
    eta = _eta(model)
    assert np.all((eta > 0.0) & (eta < 1.0))
    # the default deviance tolerance, 1e-6, leaves the probabilities about 2e-4 short
    np.testing.assert_allclose(model.predict(X), _constrained_mle(x, y), atol=1e-3)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_reml_returns_a_boundary_maximum_disclosed_rather_than_refused(discrete):
    # Level c's responses are all 0, so every smoothing parameter leaves its
    # lowest row on the boundary.
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 1.0, 1500)
    g = rng.choice(["a", "b", "c"], 1500)
    y = rng.binomial(1, 0.3 + 0.3 * x).astype(float)
    y[g == "c"] = 0.0
    model = SuperGLM(
        family="binomial",
        link="identity",
        discrete=discrete,
        features={"x": Spline(n_knots=8), "g": Categorical()},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(pd.DataFrame({"x": x, "g": g}), y)
    assert not model.result.converged
    assert model.result.termination_reason == "mean_space_boundary"
    assert np.all((_eta(model) > 0.0) & (_eta(model) < 1.0))
    assert any(
        issubclass(item.category, ConvergenceWarning) and "boundary" in str(item.message)
        for item in caught
    )


class _ShiftedIdentity(IdentityLink):
    """``link(mu) = mu - 1``, so the probability is ``eta + 1``."""

    def link(self, mu):
        return mu - 1.0

    def inverse(self, eta):
        return eta + 1.0


def test_a_shifted_identity_link_reads_the_boundary_on_its_mean():
    # The optimum predicts 0.5 on every row, an interior maximum, at eta = -0.5.
    X = pd.DataFrame({"x": [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0]})
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    model = SuperGLM(
        family="binomial", link=_ShiftedIdentity(), selection_penalty=0, features={"x": Numeric()}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, y)
    np.testing.assert_allclose(model.predict(X), 0.5, atol=1e-8)
    assert model.result.converged
    assert model.result.mean_space_boundary_rows == 0


def _forced_end_of_fit_qp_failure(monkeypatch, stop):
    """The retained mode fails its shape constraint; the steps before it are untouched."""
    import sys

    from superglm.solvers.irls_direct._qp import _IRLSDirectQPStep

    if stop == "constraint_kkt_incomplete":
        monkeypatch.setattr(
            _IRLSDirectQPStep, "retained_converged", property(lambda self: False, lambda *_: None)
        )
    else:
        feasible = _IRLSDirectQPStep.feasible
        monkeypatch.setattr(
            _IRLSDirectQPStep,
            "feasible",
            lambda self, beta: (
                sys._getframe(1).f_code.co_name != "_finish" and feasible(self, beta)
            ),
        )


@pytest.mark.parametrize("stop", ["constraint_infeasible", "constraint_kkt_incomplete"])
def test_a_constraint_failure_on_the_boundary_keeps_its_own_stop(monkeypatch, stop):
    # Level c's responses are all 0, so the mode holds rows on the boundary;
    # a broken shape constraint there is named as such, not as a boundary maximum.
    from superglm.reml.observed_geometry import ObservedModeNotConvergedError

    _forced_end_of_fit_qp_failure(monkeypatch, stop)
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 1.0, 1500)
    g = rng.choice(["a", "b", "c"], 1500)
    y = rng.binomial(1, 0.3 + 0.3 * x).astype(float)
    y[g == "c"] = 0.0
    model = SuperGLM(
        family="binomial",
        link="identity",
        features={
            "x": BSplineSmooth(n_knots=8, constraint=Constraint.fit.increasing),
            "g": Categorical(),
        },
    )
    X = pd.DataFrame({"x": x, "g": g})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if stop == "constraint_infeasible":
            with pytest.raises(ObservedModeNotConvergedError, match="infeasible"):
                model.fit_reml(X, y)
            return
        model.fit_reml(X, y)
    assert not model.result.converged
    assert model.result.termination_reason == stop


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_reml_with_no_coefficients_inside_the_space_has_no_criterion(discrete):
    """Offsets 1.1 apart on equal design rows leave no coefficients inside ``(0, 1)``.

    The coefficient fit then returns a state outside the link's domain, where
    the REML criterion does not exist, and both searches raise the typed error
    a power search routes around. The binned search used to score that state
    on clipped means and publish a finite objective.
    """
    from superglm.reml.observed_geometry import ObservedModeNotConvergedError

    rng = np.random.default_rng(42)
    x = np.repeat(np.linspace(0.0, 1.0, 50), 2)
    offset = np.tile([0.0, 1.1], 50)
    y = (rng.random(x.size) < np.clip(0.1 + 0.6 * x + offset, 0.05, 0.95)).astype(float)
    model = SuperGLM(
        family="binomial",
        link="identity",
        discrete=discrete,
        features={"x": Spline(kind="cr", n_knots=6)},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        with pytest.raises(ObservedModeNotConvergedError):
            model.fit_reml(pd.DataFrame({"x": x}), y, offset=offset)


def test_binned_reml_moves_a_working_update_inside_the_space_unscored(monkeypatch):
    """A binned working update outside ``(0, 1)`` is repeated from itself, never scored.

    The offset ``1.01 x`` spans more than ``(0, 1)``, so no intercept-only
    start is inside and the first working update ends outside; the spline's
    linear part can cancel the offset, so a fit inside exists. Repeating the
    update from that state, whose span now fits, moves it inside, and the
    search converges without reading the criterion at any state outside the
    space. Raising there, or scoring the state outside on clipped means, were
    the alternatives.
    """
    import superglm.reml.discrete as discrete_reml
    from superglm.solvers.mode_score import linear_predictor

    rng = np.random.default_rng(0)
    x = np.repeat(np.linspace(0.0, 1.0, 80), 2)
    y = rng.binomial(1, 0.55 + 0.2 * (x - 0.5) + 0.035 * np.sin(6 * x)).astype(float)
    offset = 1.01 * x
    objective = discrete_reml.reml_laml_objective
    scored_ranges: list[tuple[float, float]] = []

    def spy(dm, distribution, link, groups, y, result, lambdas, weights, offset, **kwargs):
        scored = linear_predictor(dm, result, offset)[weights > 0.0]
        scored_ranges.append((float(np.min(scored)), float(np.max(scored))))
        return objective(
            dm, distribution, link, groups, y, result, lambdas, weights, offset, **kwargs
        )

    monkeypatch.setattr(discrete_reml, "reml_laml_objective", spy)
    model = SuperGLM(
        family="binomial",
        link="identity",
        discrete=True,
        features={"x": Spline(kind="cr", n_knots=6)},
    )
    with warnings.catch_warnings():
        # the bootstrap and the first update warn that they end outside
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(pd.DataFrame({"x": x}), y, offset=offset)

    assert model._reml_result.converged
    assert model.result.converged
    assert scored_ranges
    assert all(0.0 < low and high < 1.0 for low, high in scored_ranges)
    fitted = model.predict(pd.DataFrame({"x": x}), offset=offset)
    assert np.all((0.0 < fitted) & (fitted < 1.0))


def test_a_start_spanning_past_one_is_centred_inside_the_space():
    # The default start, the mean response 0.455 plus the offset, spans
    # (0.455, 1.255); aligning its smallest row with the mean leaves it there,
    # while a span of 0.8 fits inside (0, 1).
    rng = np.random.default_rng(5)
    offset = rng.uniform(0.0, 0.8, 2000)
    x = rng.uniform(0.0, 1.0, 2000)
    y = rng.binomial(1, 0.02 + offset + 0.1 * x).astype(float)
    X = pd.DataFrame({"x": x})
    model = SuperGLM(
        family="binomial", link="identity", selection_penalty=0, features={"x": Numeric()}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, y, offset=offset)
    assert model.result.converged
    mean = model.predict(X, offset=offset)
    assert np.all((mean > 0.0) & (mean < 1.0))
