"""Fit-time shape rules on SuperLSS terms (``solver/shape.py``).

Smoothing is chosen without the rules and the coefficients are refitted under them at that
smoothing, by sequential QP. Each fit is checked against an independent optimizer on the same
penalized likelihood and rows, and its covariance against the null-space formula.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from superglm import (
    Constraint,
    GammaLS,
    GaussianLS,
    NegativeBinomialLS,
    OrderedCategorical,
    Spline,
    SuperLSS,
    TweedieLSS,
    cat,
    interaction,
    s,
    term,
)
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.predictor import ShapeConstraintIgnoredWarning
from superglm.distributional.smoothing.penalty_face import PenaltyFace
from superglm.distributional.solver.assembly import (
    _evaluate_predictors_from_matrices,
    dense_predictor_matrices,
)
from superglm.distributional.solver.shape import shape_rows
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
from superglm.features import _shape_rule_rows

INCREASING = Constraint.fit.increasing
# Pointwise coverage the seeded test demands of a nominal 95% band where a rule holds a fit flat.
COVERAGE_FLOOR = 0.92
_GRID = pd.DataFrame({"x": np.linspace(0.02, 9.98, 500)})


def _dip(x):
    return 0.4 + 0.18 * x - 0.8 * np.exp(-(((x - 6.0) / 0.9) ** 2))


def _rtweedie(mu, phi, power, rng):
    count = rng.poisson(mu ** (2 - power) / (phi * (2 - power)))
    shape = (2 - power) / (power - 1)
    scale = phi * (power - 1) * mu ** (power - 1)
    return np.where(count > 0, rng.gamma(np.maximum(count, 1) * shape, scale), 0.0)


def _data(kind: str, *, n: int = 400, seed: int = 3):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, n)
    mu = np.exp(_dip(x))
    if kind == "gamma":
        y = rng.gamma(6.0, mu / 6.0)
    elif kind == "tweedie":
        y = _rtweedie(mu, 1.2, 1.5, rng)
    elif kind == "nb":
        y = rng.negative_binomial(4.0, 4.0 / (4.0 + mu)).astype(float)
    else:  # gamma with a dip in the scale
        y = rng.gamma(1.0 / np.exp(_dip(x) - 1.0), mu * np.exp(_dip(x) - 1.0))
    return pd.DataFrame({"x": x}), y


def _model(kind: str, constraint=None, *, k: int = 8, basis: str = "cr") -> SuperLSS:
    rule = {} if constraint is None else {"constraint": constraint}
    term = s("x", kind=basis, k=k, **rule)
    if kind == "gamma":
        f = GammaLS()
        return SuperLSS(f, f.mean(term), f.scale())
    if kind == "tweedie":
        f = TweedieLSS()
        return SuperLSS(f, f.mu(term), f.phi(), f.p())
    if kind == "nb":
        f = NegativeBinomialLS()
        return SuperLSS(f, f.mean(term), f.theta())
    f = GammaLS()
    return SuperLSS(f, f.mean(), f.scale(term))


def _curve(model: SuperLSS, parameter: str) -> np.ndarray:
    return model.predict_link(_GRID)[parameter].to_numpy()


def _state(model: SuperLSS):
    return model._model.fit_state


def _oracle(model: SuperLSS, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the minimum penalised negative log-likelihood and coefficients under the compiled shape rows via ``trust-constr``.

    Minimises minus the family log-likelihood plus half the fitted penalty quadratic and any
    terminal held-column tilt (``held_slopes`` and ``held_bend``).
    """
    state = _state(model)
    layout, family = state.layout, model.family
    penalty = np.asarray(state.solver_result.penalty)
    rows = shape_rows(layout, state.compiled_predictors)
    matrices = dense_predictor_matrices(layout)
    weights = resolve_likelihood_weights(
        None, n_observations=len(y), contract=WeightContract("prior")
    )
    plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
    links = [predictor.link for predictor in layout.predictors]

    def objective(beta: np.ndarray) -> float:
        eta = _evaluate_predictors_from_matrices(layout, beta, matrices)
        theta = np.column_stack([link.inverse(eta[:, j]) for j, link in enumerate(links)])
        natural = family.evaluate_natural(y, theta, plan, derivative_order=0)
        loglik = float(np.sum(natural.optimizing_log_likelihood))
        return -(loglik - 0.5 * float(beta @ penalty @ beta) - layout.tilt(beta))

    start = np.zeros(layout.n_coefficients)
    for predictor in layout.predictors:
        start[predictor.intercept_index] = 0.0
    start[layout.predictors[0].intercept_index] = float(np.log(max(np.mean(y), 1e-3)))
    result = optimize.minimize(
        objective,
        start,
        method="trust-constr",
        constraints=[optimize.LinearConstraint(rows.A, rows.b, np.inf)],
        options={"maxiter": 3000, "gtol": 1e-10, "xtol": 1e-12},
    )
    return float(result.fun), result.x


def _objective(model: SuperLSS) -> float:
    return -float(_state(model).solver_result.penalized_optimizing_log_likelihood)


@pytest.mark.parametrize(
    ("kind", "parameter"),
    [("gamma", "mean"), ("tweedie", "mean"), ("nb", "mean"), ("gamma_scale", "scale")],
)
@pytest.mark.parametrize("basis", ["cr", "ps"])
def test_a_rule_fit_matches_an_independent_optimizer_and_is_monotone(kind, parameter, basis):
    X, y = _data(kind)
    free = _model(kind, basis=basis).fit_reml(X, y)
    assert np.min(np.diff(_curve(free, parameter))) < -1e-3, "the data must dip for this to test"

    with warnings.catch_warnings():
        warnings.simplefilter("error", ShapeConstraintIgnoredWarning)
        held = _model(kind, INCREASING, basis=basis).fit_reml(X, y)
    shape = _state(held).shape_fit
    assert shape.applied and shape.converged and shape.n_binding > 0
    assert held.result_.converged

    # the same smoothing, chosen without the rules
    assert held.smoothing_parameters_ == pytest.approx(free.smoothing_parameters_, rel=0, abs=0)
    # monotone to rounding on a dense grid
    assert np.min(np.diff(_curve(held, parameter))) >= -1e-9

    oracle_value, oracle_beta = _oracle(held, y)
    ours = _objective(held)
    assert ours <= oracle_value + 1e-6 * (1.0 + abs(oracle_value))
    assert ours >= oracle_value - 1e-5 * (1.0 + abs(oracle_value))
    state = _state(held)
    spread = np.max(np.abs(state.solver_result.coefficients)) + 1.0
    np.testing.assert_allclose(
        state.solver_result.coefficients, oracle_beta, rtol=0, atol=2e-3 * spread
    )
    # the constrained fit pays for the rule: a worse penalized likelihood than the free one
    assert ours > _objective(free)


@pytest.mark.parametrize("kind", ["gamma", "tweedie", "nb"])
def test_the_kkt_conditions_hold_at_the_constrained_fit(kind):
    """Stationarity on the face, nonnegative multipliers on the binding rows, feasibility."""
    X, y = _data(kind)
    held = _model(kind, INCREASING).fit_reml(X, y)
    state = _state(held)
    rows = shape_rows(state.layout, state.compiled_predictors)
    beta = np.asarray(state.solver_result.coefficients)
    score = np.asarray(state.solver_result.terminal_score)
    slack = (rows.A @ beta - rows.b) / (np.abs(rows.A) @ np.abs(beta))
    assert slack.min() >= -1e-12
    binding = np.flatnonzero(slack <= 1e-9)
    assert binding.size
    # the penalized score is a nonnegative combination of the binding rows
    multipliers = optimize.nnls(rows.A[binding].T, -score)[0]
    residual = score + rows.A[binding].T @ multipliers
    assert np.linalg.norm(residual) <= 1e-6 * (1.0 + np.linalg.norm(score)) + 1e-6 * np.linalg.norm(
        rows.A[binding].T @ multipliers
    )
    free_direction = np.linalg.svd(rows.A[binding])[2][binding.size :].T
    assert np.max(np.abs(free_direction.T @ score)) <= 1e-5 * (1.0 + np.abs(score).max())


def test_an_already_monotone_fit_is_the_unconstrained_fit():
    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 10.0, 400)
    y = rng.gamma(6.0, np.exp(0.3 + 0.2 * x) / 6.0)
    X = pd.DataFrame({"x": x})
    free = _model("gamma").fit_reml(X, y)
    held = _model("gamma", INCREASING).fit_reml(X, y)
    shape = _state(held).shape_fit
    assert not shape.applied and shape.n_binding == 0 and shape.converged
    assert np.array_equal(held.result_.coefficients, free.result_.coefficients)
    assert np.array_equal(held.result_.covariance, free.result_.covariance)
    assert held.result_.total_effective_df == free.result_.total_effective_df
    # no row binds, so there is nothing for the sentence to say but that
    assert "did not bind" in held.diagnose().render(detail="full")


def test_neither_a_fit_time_nor_a_postfit_rule_warns_and_only_the_fit_time_one_refits():
    X, y = _data("gamma")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShapeConstraintIgnoredWarning)
        _model("gamma", INCREASING).fit_reml(X, y)
        post = _model("gamma", Constraint.postfit.increasing).fit_reml(X, y)
    assert _state(post).shape_fit is None


def _face_covariance(model: SuperLSS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``Z (Z' G Z)^+ Z'`` from the rows that bind, formed here from the penalized curvature."""
    state = _state(model)
    rows = shape_rows(state.layout, state.compiled_predictors)
    solver = state.solver_result
    beta = np.asarray(solver.coefficients)
    slack = (rows.A @ beta - rows.b) / (np.abs(rows.A) @ np.abs(beta))
    held = rows.A[slack <= 1e-9]
    unit = held / np.linalg.norm(held, axis=1)[:, None]
    _, singular, vt = np.linalg.svd(unit)
    rank = int(np.sum(singular > 1e-10 * singular[0]))
    basis = vt[rank:].T
    curvature = np.asarray(solver.terminal_penalized_curvature)
    covariance = basis @ np.linalg.pinv(basis.T @ curvature @ basis) @ basis.T
    return covariance, curvature, held


@pytest.mark.parametrize("kind", ["gamma", "tweedie"])
def test_a_binding_rule_reports_the_covariance_of_the_fit_without_it(kind):
    """Which rows bind is estimated, so the covariance is not the one conditional on them."""
    X, y = _data(kind)
    free = _model(kind).fit_reml(X, y)
    held = _model(kind, INCREASING).fit_reml(X, y)
    assert _state(held).shape_fit.n_binding > 0
    reported = np.asarray(held.result_.covariance)
    np.testing.assert_allclose(reported, np.asarray(free.result_.covariance), rtol=1e-10, atol=0.0)
    # a binding row keeps its variance: the face's covariance gives it none
    face, _, binding = _face_covariance(held)
    scale = np.abs(reported).max() * np.max(np.abs(binding)) ** 2
    assert np.max(np.abs(binding @ face @ binding.T)) <= 1e-9 * scale
    assert np.min(np.diag(binding @ reported @ binding.T)) > 1e-6 * scale
    # so some standard error is materially larger than the face's
    se, face_se = np.sqrt(np.diag(reported)), np.sqrt(np.maximum(np.diag(face), 0.0))
    assert np.max(se / np.maximum(face_se, 1e-300)) > 1.05


@pytest.mark.parametrize("fit", ["fit", "fit_reml"])
def test_a_level_only_a_cap_settles_ends_at_its_bound_without_an_error(fit):
    """A cap settles a zero-spread scale level at its bound without reporting an SE of zero for it.

    Every response in level E equals 1, so only the cap bounds its spread under both ``fit``
    and ``fit_reml``, while the other levels keep their unconstrained SEs; without this,
    ``fit_reml`` leaves E unconverged at the base spread and ``fit`` reports a zero SE for E.
    E's SE is blank, except where rounding left the unconstrained ``fit`` some curvature at a spread
    of about ``exp(-167)``; the model then says that fit did not converge.
    """
    rng = np.random.default_rng(5)
    g = rng.choice(list("ABCDE"), 2000)
    y = np.where(g == "E", 1.0, rng.gamma(4.0, np.where(g == "B", 3.0, 1.0) / 4.0))
    family, effects = GammaLS(), []
    for rule in None, Constraint.fit.cap(0.5, 2.0):
        scale = family.scale(cat("g", base="A", constraint=rule))
        model = SuperLSS(family, family.mean(cat("g", base="A")), scale)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            getattr(model, fit)(pd.DataFrame({"g": g}), y)
        effects.append(model.term_inference("scale", "g"))
    free, capped = effects
    assert model.result_.converged
    assert capped.effect[4] == pytest.approx(np.log(0.5), abs=1e-9)
    np.testing.assert_allclose(capped.se[:4], free.se[:4], rtol=0.01)
    warned = any("unconstrained fit did not converge" in text for text in model.result_.warnings)
    assert np.isnan(capped.se[4]) or (fit == "fit" and capped.se[4] > 0.0 and warned)


def test_errors_of_a_rule_free_fit_that_did_not_converge_are_called_so():
    """An unconverged rule-free fit behind a binding shape rule emits a convergence warning.

    Pins that stopping the rule-free fit short triggers the warning while a converged one does
    not; without this, unreliable unconstrained SEs appear beside a converged status silently.
    """
    X, y = _data("gamma")
    family = GammaLS()
    said = []
    for steps in 1, 100:
        term = s("x", kind="cr", k=10, constraint=INCREASING)
        model = SuperLSS(family, family.mean(term), family.scale())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y, lambdas=1.0, max_inner_iter=steps)
        assert _state(model).shape_fit.n_binding > 0
        said.append(any("without the shape rules" in text for text in model.result_.warnings))
    assert said == [True, False]


def test_a_rule_beside_levels_without_events_converges_to_superglms_fit():
    """A shape rule beside all-zero levels converges quickly and matches ``SuperGLM``.

    Pins convergence, iteration count, and predictions on non-zero levels when separated levels
    have zero curvature; without damping, the QP resets them to zero and stalls convergence.
    """
    from superglm import LambdaPolicy, PoissonLS, SuperGLM

    rng = np.random.default_rng(1)
    g, x = rng.integers(0, 60, 8000), rng.uniform(0.0, 1.0, 8000)
    y = np.where(g < 12, 0.0, rng.poisson(0.3 * np.exp(0.8 * np.sin(5.0 * x)))).astype(float)
    X = pd.DataFrame({"g": [f"L{level:02d}" for level in g], "x": x})
    curve = s("x", k=8, constraint=INCREASING, lambda_policy=LambdaPolicy.fixed(1.0))
    terms, family = [cat("g", base="L59"), curve], PoissonLS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperLSS(family, mean=terms).fit_reml(X, y)
        other = SuperGLM(family="poisson", selection_penalty=0.0, terms=terms).fit_reml(X, y)
    assert model.result_.converged
    assert _state(model).shape_fit.iterations <= 8
    seen = g >= 12
    np.testing.assert_allclose(model.predict(X)[seen], other.predict(X)[seen], rtol=1e-6)


@pytest.mark.slow
def test_bands_cover_a_rising_curve_where_the_rule_holds_the_fit_flat():
    """Seeded coverage of the pointwise 95% band at the points an increasing rule holds flat.

    The truth rises everywhere, so every flat stretch of a fit is the rule binding by chance.
    The smoothing is fixed and light, which makes that happen in every fit. A band conditional
    on the binding rows covers the truth at 80% of those points; the band has to cover it about
    as often as its level says, and the floor leaves room for a few points either way.
    """
    from superglm import LambdaPolicy

    family = GaussianLS()
    hits = points = binding_fits = 0
    for replicate in range(40):
        rng = np.random.default_rng([616, replicate])
        x = rng.uniform(0.0, 10.0, 200)
        y = 1.0 + 0.06 * x + 0.3 * rng.standard_normal(200)
        term = s("x", kind="cr", k=10, constraint=INCREASING, lambda_policy=LambdaPolicy.fixed(1.0))
        model = SuperLSS(family, family.location(term), family.scale()).fit(
            pd.DataFrame({"x": x}), y
        )
        if _state(model).shape_fit.n_binding == 0:
            continue
        binding_fits += 1
        effect = model.term_inference("location", "x", n_points=200, simultaneous=False)
        truth = 0.06 * effect.x - float(np.mean(0.06 * x))
        step = np.abs(np.diff(effect.effect)) <= 1e-9 * np.ptp(effect.effect)
        held = np.zeros(effect.x.size, dtype=bool)
        held[:-1] |= step
        held[1:] |= step
        hits += int(np.sum(((truth >= effect.lower) & (truth <= effect.upper))[held]))
        points += int(np.sum(held))
    assert binding_fits >= 30, "the rule must bind in most fits for this to test anything"
    assert points >= 150, "the fits must hold enough of the grid flat"
    assert hits / points >= COVERAGE_FLOOR


def test_effective_degrees_of_freedom_are_those_of_the_face():
    X, y = _data("gamma")
    held = _model("gamma", INCREASING).fit_reml(X, y)
    state = _state(held)
    solver = state.solver_result
    covariance, curvature, _ = _face_covariance(held)
    influence = covariance @ np.asarray(solver.terminal_data_curvature)
    np.testing.assert_allclose(
        np.diag(influence), state.inference.coefficient_edf, rtol=1e-6, atol=1e-8
    )
    assert held.result_.total_effective_df == pytest.approx(np.trace(influence), rel=1e-8)
    free = _model("gamma").fit_reml(X, y)
    assert held.result_.total_effective_df < free.result_.total_effective_df


def test_diagnose_says_what_a_binding_rule_did_in_one_sentence_per_term():
    X, y = _data("gamma")
    held = _model("gamma", INCREASING).fit_reml(X, y)
    text = held.diagnose().render(detail="full")
    assert "The rule 'increasing' on mean:x binds at" in text
    assert "bands are those of the fit without the rule" in text


def test_diagnose_describes_the_covariance_a_saved_model_holds():
    """A record saved by 0.43.0 has no ``ShapeFit.covariance`` and holds the face's covariance,
    which it keeps until refit; Diagnose says so, and that a refit gives the new bands. Made
    here by deleting the stamp before saving. Against ``d4d43fed5`` the legacy record read
    "bands are those of the fit without the rule", the bands it does not have.
    """
    import pickle

    X, y = _data("gamma")
    for legacy in (False, True):
        held = _model("gamma", INCREASING).fit_reml(X, y)
        assert _state(held).shape_fit.binds
        if legacy:
            vars(_state(held).shape_fit).pop("covariance", None)
        text = pickle.loads(pickle.dumps(held)).diagnose().render(detail="full")
        assert "The rule 'increasing' on mean:x binds at" in text
        new = "bands are those of the fit without the rule" in text
        old = "standard errors treat those checkpoints as fixed" in text
        assert (new, old) == ((False, True) if legacy else (True, False))
        assert ("refit it to get the bands of the fit without the rule" in text) is legacy


def test_a_direction_and_a_curvature_rule_hold_together_and_match_the_optimizer():
    X, y = _data("gamma")
    rules = Constraint.fit.increasing & Constraint.fit.concave
    held = _model("gamma", rules).fit_reml(X, y)
    eta = _curve(held, "mean")
    assert np.min(np.diff(eta)) >= -1e-9
    assert np.max(np.diff(eta, 2)) <= 1e-7
    oracle_value, _ = _oracle(held, y)
    assert _objective(held) <= oracle_value + 1e-6 * (1.0 + abs(oracle_value))


def test_the_face_of_binding_rows_sits_inside_an_exact_penalty_face():
    """Binding rows hold a face inside the exact-infinity penalty face, which keeps its names."""
    from superglm.distributional.smoothing.penalty_face import build_penalty_face
    from superglm.distributional.solver.shape import _face_of

    X, y = _data("gamma")
    state = _state(_model("gamma", INCREASING).fit_reml(X, y))
    layout = state.layout
    base = build_penalty_face(layout, [layout.penalty_names[0]])
    rows = shape_rows(layout, state.compiled_predictors)
    anchor = np.asarray(state.solver_result.coefficients)
    held = rows.A[:2]
    face = _face_of(held, anchor, base, layout.coefficient_names)
    assert face.component_names == base.component_names
    basis = face.null_basis
    np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-12)
    assert np.max(np.abs(held @ basis)) <= 1e-12 * np.abs(held).max()
    assert np.max(np.abs(base.constraint_matrix @ basis)) <= 1e-12
    assert face.reduced_width < base.reduced_width
    # a step off the face is projected back through the anchor, not through the origin
    np.testing.assert_allclose(face.project(anchor), anchor, atol=1e-12)


def test_a_damped_qp_step_is_the_damped_newton_step_from_the_current_point(monkeypatch):
    """Damping shifts the QP target with the curvature, so the step is not pulled toward zero."""
    from superglm.distributional.results.solver import DenseSolverConfig
    from superglm.distributional.solver import shape
    from superglm.solvers.constrained_qp import _constraint_structure

    curvature = np.array([[2.0, 0.3], [0.3, 1.0]])
    anchor = np.array([1.5, -2.0])
    score = np.array([0.4, -0.1])
    rows, bound = np.array([[1.0, 0.0]]), np.array([-1.0e6])  # never binds
    solve = shape._solve_constrained_qp_with_cold_retry
    systems = []

    def damped_only(system, target, *args, **kwargs):
        # The undamped solve is refused, as an indefinite curvature's is, to force the damping.
        systems.append(system)
        if len(systems) == 1:
            raise np.linalg.LinAlgError("indefinite")
        return solve(system, target, *args, **kwargs)

    monkeypatch.setattr(shape, "_solve_constrained_qp_with_cold_retry", damped_only)
    found = shape._qp_step(
        curvature,
        curvature @ anchor + score,
        anchor,
        rows,
        bound,
        None,
        _constraint_structure(rows),
        DenseSolverConfig(initial_levenberg_shift=0.5),
    )
    damped = systems[1]
    assert not np.allclose(damped, curvature)
    np.testing.assert_allclose(damped @ (found.beta - anchor), score, rtol=0.0, atol=1e-10)


def test_a_refit_with_no_feasible_start_is_disclosed_as_the_fit_without_the_rules(monkeypatch):
    """The fit keeps no rule then: it must not report converged, nor call its curve the refit's."""
    from superglm.distributional.solver import shape

    monkeypatch.setattr(shape, "_MAX_PROJECTIONS", 0)  # no projection: the start stays infeasible
    X, y = _data("gamma")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        held = _model("gamma", INCREASING).fit_reml(X, y)
    record = _state(held).shape_fit
    assert record.applied and not record.converged and record.unruled
    assert record.reason == "no_feasible_start"
    assert not held.result_.converged
    assert np.min(np.diff(_curve(held, "mean"))) < 0.0
    said = " ".join(str(w.message) for w in caught)
    assert "the fit without the rules" in said and "the last the refit reached" not in said
    diagnosed = held.diagnose().render(detail="full")
    assert "could not be applied" in diagnosed
    assert "held the fit in place nowhere" not in diagnosed and "refitted under it" not in diagnosed


def test_a_refinement_that_crosses_a_rule_steps_back_and_holds_it(monkeypatch):
    """Refining on the binding face must keep the rows that do not bind: one it crosses is held
    from where the move meets it, and the refinement runs again."""
    from superglm.distributional.solver import shape

    class FirstRefinementHoldsNoRow:
        # The first refinement runs off the face, as one that crosses a row would.
        def __init__(self, solver):
            self.solver, self.calls = solver, 0

        def __getattr__(self, name):
            return getattr(self.solver, name)

        def fit_dense_fixed_lambda(self, *args, coefficient_face=None, **kwargs):
            self.calls += 1
            face = None if self.calls == 1 else coefficient_face
            return self.solver.fit_dense_fixed_lambda(*args, coefficient_face=face, **kwargs)

    proxy = FirstRefinementHoldsNoRow(shape._solver)
    monkeypatch.setattr(shape, "_solver", proxy)
    X, y = _data("gamma")
    held = _model("gamma", INCREASING).fit_reml(X, y)
    record = _state(held).shape_fit
    assert proxy.calls >= 2
    assert record.applied and record.converged
    assert record.max_violation <= 1e-9
    assert np.min(np.diff(_curve(held, "mean"))) >= -1e-9


def test_the_feasible_start_reaches_the_rules_whatever_the_response_units():
    """An identity-link curve far from increasing is projected onto the rules in one move; the
    solver's cap on a predictor step (a few units) must not leave it unconstrained."""
    from superglm import GaussianLS, LambdaPolicy

    x = np.linspace(0.0, 1.0, 100)
    y = 100.0 * (2.0 - 4.0 * x + 0.1 * np.sin(np.arange(100)))
    family = GaussianLS()
    model = SuperLSS(
        family,
        family.location(
            s("x", kind="cr", k=6, constraint=INCREASING, lambda_policy=LambdaPolicy.fixed(0.1))
        ),
        family.scale(),
    ).fit(pd.DataFrame({"x": x}), y)
    record = _state(model).shape_fit
    assert record.applied and record.converged and not record.unruled
    assert model.result_.converged
    location = model.predict_parameters(pd.DataFrame({"x": np.linspace(0, 1, 200)}))["location"]
    assert np.min(np.diff(location.to_numpy())) >= -1e-9 * np.abs(location).max()


@pytest.mark.parametrize("basis", ["cr", "ps", "bs"])
def test_a_cap_the_curve_meets_changes_nothing(basis):
    """A cap the curve already stays inside leaves the fitted parameters as they were, on every kind."""
    X, y = _data("gamma")
    free = _model("gamma", basis=basis).fit_reml(X, y)
    eta = free.predict_link(X)["mean"].to_numpy()
    relativity = np.exp(eta - eta.mean())
    cap = Constraint.fit.cap(0.98 * relativity.min(), 1.02 * relativity.max())
    met = _model("gamma", cap, basis=basis).fit_reml(X, y)
    pd.testing.assert_frame_equal(
        met.predict_parameters(X), free.predict_parameters(X), check_exact=False, rtol=1e-6
    )


def _counted_rows(n: int = 900):
    """Rows with counts that lean on one end of ``x``, and the same rows written out."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": np.round(rng.uniform(0, 10, n), 2), "z": rng.uniform(0, 1, n)})
    X["band"] = [f"B{int(x // 2)}" for x in X["x"]]
    counts = np.where(X["x"] > 5.0, 9, 1)
    counts[:5] = 0
    cv = np.exp(-2.0 + 0.2 * X["x"])
    y = rng.gamma(cv**-2.0, np.exp(1.0 + 0.15 * X["x"]) * cv**2.0)
    rows = X.index.repeat(counts)
    return X, y, counts.astype(float), X.loc[rows].reset_index(drop=True), y[rows]


def _capped(ruled, parameter, **kw):
    family = GammaLS()
    terms = {"mean": [s("z", k=5)], "scale": [s("z", k=5)], parameter: [ruled]}
    return SuperLSS(family, family.mean(*terms["mean"]), family.scale(*terms["scale"]), **kw)


@pytest.mark.parametrize(
    ("parameter", "discrete", "reml"),
    [("mean", False, True), ("mean", True, False), ("scale", False, False), ("scale", True, True)],
)
def test_a_cap_holds_on_the_curve_printed_under_counts(parameter, discrete, reml):
    """A row with a count is that many rows, in the average a cap and the printed curve leave out."""
    X, y, counts, written_out, y_out = _counted_rows()
    capped = s("x", kind="cr", k=8, constraint=Constraint.fit.cap(0.8, 1.25))

    def fitted(X, y, weight=None):
        model = _capped(capped, parameter, weight_semantics="frequency", discrete=discrete)
        if reml:
            return model.fit_reml(X, y, sample_weight=weight)
        other = "scale" if parameter == "mean" else "mean"
        lambdas = {f"{parameter}:x#wiggle": 1.0, f"{other}:z#wiggle": 1.0}
        return model.fit(X, y, sample_weight=weight, lambdas=lambdas)

    model, rows = fitted(X, y, counts), fitted(written_out, y_out)
    saved = pickle.loads(pickle.dumps(model))
    table = next(
        t for t in saved.rating_table_payload(X, counts).parameters if t.parameter == parameter
    )
    segments = next(block for block in table.main_effects if block.name == "x").table
    printed = [
        model.term_inference(parameter, "x").multiplier,
        saved.term_inference(parameter, "x", X_train=X).multiplier,
        segments["Relativity"].to_numpy(),
    ]
    for curve in printed:
        assert curve.min() >= 0.8 - 1e-9 and curve.max() <= 1.25 + 1e-9

    pd.testing.assert_frame_equal(
        model.predict_parameters(X), rows.predict_parameters(X), check_exact=False, rtol=1e-6
    )
    (said,), (meant,) = (_state(m).shape_fit.terms for m in (model, rows))
    assert said.n_binding > 0, "the cap must bind for this to test anything"
    assert said.largest_change == pytest.approx(meant.largest_change, rel=1e-6)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("kind", ["cat", "ordered"])
def test_a_cap_on_levels_holds_under_counts(kind):
    """Pins that levels are read against their base, whatever the counts: a cap on them held."""
    X, y, counts, *_ = _counted_rows()
    cap = Constraint.fit.cap(0.8, 1.25)
    levels = sorted(X["band"].unique())
    basis = Spline(kind="cr", k=4, constraint=cap)
    ordered = term("band", OrderedCategorical(order=levels, base="B2", basis=basis))
    band = cat("band", base="B2", constraint=cap) if kind == "cat" else ordered
    model = _capped(band, "mean", weight_semantics="frequency")
    printed = model.fit_reml(X, y, sample_weight=counts).term_inference("mean", "band").multiplier
    assert printed.min() >= 0.8 - 1e-9 and printed.max() <= 1.25 + 1e-9
    assert printed.max() > 1.2


@pytest.mark.pins_behaviour
def test_a_cap_is_centred_on_the_rows_under_prior_weights():
    """Pins that a prior weight, which says how precise a row is, leaves the cap's average alone."""
    X, y, weight, *_ = _counted_rows()
    model = _capped(s("x", kind="cr", k=8, constraint=Constraint.fit.cap(0.8, 1.25)), "mean")
    printed = model.fit_reml(X, y, sample_weight=weight).term_inference("mean", "x").multiplier
    assert printed.min() >= 0.8 - 1e-9 and 1.2 < printed.max() <= 1.25 + 1e-9


def test_a_cap_on_a_link_that_adds_bounds_the_amount_beside_the_shape():
    """An additive cap on an identity-link parameter bounds the centred curve beside a shape rule.

    Without non-log cap support, ``SuperLSS`` drops the cap with a warning and fits unconstrained.
    """
    from superglm import GaussianLS, LambdaPolicy

    x = np.linspace(0.0, 1.0, 100)
    y = 2.0 + 4.0 * x + 0.1 * np.sin(np.arange(100))
    family = GaussianLS()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShapeConstraintIgnoredWarning)
        model = SuperLSS(
            family,
            family.location(
                s(
                    "x",
                    kind="cr",
                    k=6,
                    constraint=INCREASING & Constraint.fit.cap(-0.5, 1),
                    lambda_policy=LambdaPolicy.fixed(0.1),
                )
            ),
            family.scale(),
        ).fit(pd.DataFrame({"x": x}), y)
    location = model.predict_parameters(pd.DataFrame({"x": x}))["location"].to_numpy()
    shown = location - location.mean()
    assert shown.min() == pytest.approx(-0.5, abs=1e-8) and shown.max() <= 1 + 1e-8
    assert np.min(np.diff(location)) >= -1e-9 * np.abs(location).max()


def test_a_slope_limit_on_the_scale_holds_and_is_named_and_kept_by_a_refit():
    """The scale's own curve stays inside the limit, at the rule's own best fit."""
    X, y = _data("gamma_scale")
    rule = Constraint.fit.max_step(0.1, 0.02, per=0.5)
    least, most = 0.98**2, 1.1**2  # over one unit

    def per_unit(model):
        scale = model.predict_parameters(_GRID)["scale"].to_numpy()
        return np.exp(np.diff(np.log(scale)) / np.diff(_GRID["x"].to_numpy()))

    free = per_unit(_model("gamma_scale").fit_reml(X, y))
    assert free.min() < least - 0.05 and free.max() > most + 0.05
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShapeConstraintIgnoredWarning)
        held = _model("gamma_scale", rule).fit_reml(X, y)
    ratio = per_unit(held)
    assert least * (1 - 1e-9) <= ratio.min() <= least * (1 + 1e-4)
    assert most * (1 - 1e-4) <= ratio.max() <= most * (1 + 1e-9)
    assert held.predict_parameters(_GRID)["mean"].nunique() == 1
    oracle_value, _ = _oracle(held, y)
    assert abs(_objective(held) - oracle_value) <= 1e-5 * (1.0 + abs(oracle_value))
    assert "The rule 'max_step(0.1, 0.02, per=0.5)' on scale:x binds at" in (
        held.diagnose().render(detail="full")
    )
    X2, y2 = _data("gamma_scale", seed=11)
    again = per_unit(pickle.loads(pickle.dumps(held)).fit_reml(X2, y2))
    assert again.min() >= least * (1 - 1e-9) and again.max() <= most * (1 + 1e-9)


def test_a_step_limit_with_no_distance_on_a_spline_is_disclosed_and_names_per():
    X, y = _data("gamma")
    told = (
        r"mean:x asked for max_step\(0\.3\) \(fit\), which cannot be applied as written \(.*"
        r"give per=, the distance the limit is for, as in max_step\(0\.3, per=1\).*\), so the "
        r"smooth is fitted unconstrained$"
    )
    with pytest.warns(ShapeConstraintIgnoredWarning, match=told):
        model = _model("gamma", Constraint.fit.max_step(0.3)).fit_reml(X, y)
    assert _state(model).shape_fit is None


def test_a_slope_limit_on_a_link_that_adds_is_an_amount_a_unit():
    """A slope limit on an identity-link parameter bounds the additive slope per input unit.

    Without non-log step-limit support, ``SuperLSS`` drops the limit with a warning instead.
    """
    X, y = _data("gamma")
    family = GaussianLS()
    rule = INCREASING & Constraint.fit.max_step(0.01, per=1).below(5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShapeConstraintIgnoredWarning)
        model = SuperLSS(
            family, family.location(s("x", kind="cr", k=8, constraint=rule)), family.scale()
        ).fit_reml(X, y)
    location = model.predict_parameters(_GRID)["location"].to_numpy()
    at = _GRID["x"].to_numpy()
    slope = np.diff(location) / np.diff(at)
    assert slope.min() >= -1e-9 and np.ptp(location) > 0.3
    assert slope[at[1:] <= 5].max() == pytest.approx(0.01, rel=1e-6) and slope.max() > 0.02


def test_the_rows_reported_as_binding_are_the_rows_the_face_holds():
    """Far from zero a row's own slack reads nothing as binding; the face's reading of the whole
    fit holds the flattened spline, and the record and Diagnose must say so."""
    from superglm import GaussianLS, LambdaPolicy

    x = np.linspace(0.0, 1.0, 100)
    y = 1e6 * (1000.0 + 2.0 - 4.0 * x + 0.1 * np.sin(np.arange(100)))
    family = GaussianLS()
    model = SuperLSS(
        family,
        family.location(
            s("x", kind="cr", k=6, constraint=INCREASING, lambda_policy=LambdaPolicy.fixed(0.1))
        ),
        family.scale(),
    ).fit(pd.DataFrame({"x": x}), y)
    record = _state(model).shape_fit
    assert record.applied and record.converged
    assert record.n_binding > 0 and record.binds
    assert "did not bind" not in model.diagnose().render(detail="full")


def _two_ruled_predictors():
    """A gamma fit with ``x`` and ``z`` in both predictors and a rule on each predictor's ``x``."""
    rng = np.random.default_rng(7)
    X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, 400), "z": rng.uniform(0.0, 1.0, 400)})
    y = rng.gamma(6.0, np.exp(0.4 + 0.1 * X["x"].to_numpy()) / 6.0)
    family = GammaLS()
    model = SuperLSS(
        family,
        family.mean(s("x", kind="ps", k=7, constraint=INCREASING), s("z", kind="ps", k=5)),
        family.scale(
            s("x", kind="ps", k=6, constraint=Constraint.fit.decreasing), s("z", kind="ps", k=5)
        ),
    ).fit_reml(X, y)
    return _state(model)


@pytest.mark.pins_behaviour
def test_each_ruled_term_keeps_its_own_block_of_stacked_rows():
    """Pins the stacked rows of terms whose rules stay inside them, two predictors deep.

    Each ruled group has one block of rows, in predictor then group order, at
    its own slope columns of the stacked coefficient vector and zero elsewhere.
    """
    state = _two_ruled_predictors()
    layout = state.layout
    blocks, bounds = [], []
    for predictor in layout.predictors:
        slopes = predictor.coefficient_slice.start + int(predictor.intercept_index is not None)
        for group in predictor.groups:
            if group.constraints is not None:
                block = np.zeros((group.constraints.n_constraints, layout.n_coefficients))
                block[:, slopes + group.start : slopes + group.end] = group.constraints.A
                blocks.append(block)
                bounds.append(group.constraints.b)
    rows = shape_rows(layout, state.compiled_predictors)
    assert len(blocks) == 2
    np.testing.assert_array_equal(rows.A, np.vstack(blocks))
    np.testing.assert_array_equal(rows.b, np.concatenate(bounds))
    assert [(term[0], term[2].stop - term[2].start) for term in rows.terms] == [
        ("mean:x", blocks[0].shape[0]),
        ("scale:x", blocks[1].shape[0]),
    ]


def test_a_row_across_two_terms_stays_inside_its_own_predictor():
    """A row of the mean's ``x`` that also sits on the mean's ``z`` is stacked on those two.

    The scale has terms of the same names; a row names a group of its own
    predictor, and never reaches an intercept.
    """
    from superglm.types import LinearConstraintSet

    state = _two_ruled_predictors()
    layout = state.layout
    mean, scale = layout.predictors
    owner, other = mean.groups
    own = owner.constraints
    part = np.arange(1.0, 1.0 + own.n_constraints * other.size).reshape(own.n_constraints, -1)
    owner.constraints = LinearConstraintSet(own.A, own.b, linked=((other.name, part),))
    rows = shape_rows(layout, state.compiled_predictors)
    held = rows.A[: own.n_constraints]
    slopes = mean.coefficient_slice.start + 1
    np.testing.assert_array_equal(held[:, slopes + owner.start : slopes + owner.end], own.A)
    np.testing.assert_array_equal(held[:, slopes + other.start : slopes + other.end], part)
    assert not np.any(held[:, scale.coefficient_slice])
    assert not np.any(rows.A[:, [mean.intercept_index, scale.intercept_index]])
    assert np.count_nonzero(rows.A[own.n_constraints :]) == np.count_nonzero(
        scale.groups[0].constraints.A
    )


def test_a_rule_fit_settles_beside_a_level_with_no_claims():
    """The level's coefficient runs to minus infinity, and the rest are those of a fit without it."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"x": rng.uniform(size=4000), "g": rng.choice(list("ABCD"), 4000)})
    mean = np.where(X["g"] == "D", 0.0, np.exp(-1.0 + np.sin(4.0 * X["x"])))
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
    seen = X["g"].to_numpy() != "D"

    def fitted(X, y):
        family = NegativeBinomialLS()
        x = s("x", k=10, constraint=Constraint.fit.increasing)
        model = SuperLSS(family, family.mean(x, cat("g", base="first")), family.theta())
        return model.fit(X, y, lambdas={"mean:x#wiggle": 3.0})

    whole, rest = fitted(X, y), fitted(X[seen], y[seen])
    assert whole.result_.converged and whole._model.fit_state.shape_fit.binds
    np.testing.assert_allclose(
        whole.predict_parameters(X[seen]), rest.predict_parameters(X[seen]), rtol=1e-5
    )


@pytest.mark.pins_behaviour
def test_a_rule_fit_on_large_counts_is_not_stopped_early():
    """The log-likelihood of counts near 100,000 is so large that a ratio to it stops too soon."""
    x = np.repeat(np.linspace(0.0, 1.0, 20), 2)
    y = np.round(1000.0 * (100.0 - 99.0 * x) * np.tile([1.0, 3.0], 20))
    X = pd.DataFrame({"x": x})
    family = NegativeBinomialLS()
    rule = s("x", k=8, constraint=Constraint.fit.increasing)

    def fitted(**kwargs):
        model = SuperLSS(family, family.mean(rule), family.theta())
        return model.fit(X, y, lambdas={"mean:x#wiggle": 3.0}, **kwargs).predict_parameters(X)

    np.testing.assert_allclose(fitted(), fitted(inner_tol=1e-10), rtol=1e-3)


@pytest.mark.parametrize("bend", [Constraint.fit.convex, Constraint.fit.concave])
@pytest.mark.parametrize("rule", [None, INCREASING, Constraint.fit.cap(0.8, 1.25)])
def test_a_line_the_smoothing_leaves_meets_a_curvature_rule(bend, rule):
    """A line is convex and concave: only the cap moves this one, to the steepest line it allows."""
    x = np.linspace(0, 10, 400)
    X, y = pd.DataFrame({"x": x}), np.exp(0.1 * x) * np.tile([0.7, 1.3, 1.3, 0.7], 100)
    ruled, family = s("x", k=8, constraint=bend if rule is None else bend & rule), GammaLS()
    fitted = SuperLSS(family, family.mean(ruled), family.scale()).fit_reml(X, y)
    state = _state(fitted)
    face, capped = state.solver_result.coefficient_face, rule is not None and rule.kind == "cap"
    assert (face.base if capped else face).component_names == ("mean:x#wiggle",)
    slope = np.log(1.25) / 5 if capped else 0.1
    line = np.log(np.mean(y * np.exp(-slope * x))) + slope * x
    np.testing.assert_allclose(fitted.predict_link(X)["mean"], line, atol=1e-6)
    # the rows that bind are the cap's two ends, and none of the curvature's
    assert (state.shape_fit.applied, state.shape_fit.n_binding) == (
        (True, 2) if capped else (False, 0)
    )


def _gamma_line(x, y):
    """The log mean of the best straight line under a constant Gamma scale, from its score alone."""
    z = (x - x.mean()) / np.ptp(x)
    A = np.column_stack([np.ones_like(z), z])
    found = optimize.root(lambda c: A.T @ (y * np.exp(-A @ c) - 1.0), [np.log(y.mean()), 0.0])
    assert found.success
    return A @ found.x


def _rising_line():
    x = np.linspace(0, 10, 400)
    return pd.DataFrame({"x": x}), np.exp(0.1 * x) * np.tile([0.7, 1.3, 1.3, 0.7], 100)


@pytest.mark.parametrize("bend", [Constraint.fit.convex, Constraint.fit.concave])
@pytest.mark.parametrize("basis", ["cr", "bs"])
@pytest.mark.parametrize("spread", [3.0, 4.0])
def test_a_line_on_knots_far_apart_meets_a_curvature_rule(bend, basis, spread):
    """On quantile knots of a long-tailed column a row's rounding on the line passes the 1e-10 of
    its length that a zero row is told by, up to 1e-3 of it."""
    x = np.exp(spread * np.random.default_rng(3).normal(size=1500))
    X, noise = (
        pd.DataFrame({"x": x}),
        np.random.default_rng(13).permutation(np.tile([0.7, 1.3], 750)),
    )
    y = np.exp(0.8 * x / np.ptp(x)) * noise
    family = GammaLS()
    ruled = s("x", kind=basis, k=10, knot_strategy="quantile", constraint=bend)
    fitted = SuperLSS(family, family.mean(ruled), family.scale()).fit_reml(X, y)
    state = _state(fitted)
    assert state.solver_result.coefficient_face.component_names == ("mean:x#wiggle",)
    np.testing.assert_allclose(fitted.predict_link(X)["mean"], _gamma_line(x, y), atol=1e-6)
    assert (state.shape_fit.applied, state.shape_fit.n_binding) == (False, 0)


@pytest.mark.parametrize("spread", [2.0, 4.0])
@pytest.mark.parametrize("basis", ["cr", "bs", "ps"])
def test_only_curvature_rows_are_told_as_reading_bends(basis, spread):
    """However close the knots, a direction row reads their distance, and a cap's a level."""
    C = Constraint.fit
    x = np.exp(spread * np.random.default_rng(3).normal(size=1500))
    middle, end = np.median(x), x.max()
    pieces = [("convex", x.min(), middle), ("concave", middle, end)]
    pieces += [("increasing", x.min(), middle), ("increasing", middle, end)]
    spline = Spline(kind=basis, k=20, knot_strategy="quantile", constraint=C.cap(0.5, 2.0))
    spline.build(x)
    knots, degree, domain = spline._knots, spline.degree, (x.min(), end)
    for at, piece in enumerate(pieces):
        rows = _shape_rule_rows.shape_rows(
            knots, degree, [piece], domain=domain, natural_ends=False
        )[0]
        told = _shape_rule_rows.with_bends(rows, spline).bends
        assert len(told) and np.all(told == (at < 2)), piece
    assert not np.any(
        _shape_rule_rows.with_bends(spline._build_monotone_constraints_raw(), spline).bends
    )


@pytest.mark.parametrize("bend", [Constraint.fit.convex, Constraint.fit.concave])
@pytest.mark.parametrize("rule", [None, INCREASING, Constraint.fit.cap(0.8, 1.25)])
@pytest.mark.parametrize("k", [8, 20])
def test_a_p_spline_at_its_limit_is_a_line_under_a_curvature_rule(bend, rule, k):
    """The curve its difference penalty leaves bends at the padded ends, so of its multiples only
    the flat one meets the rule; the line it stands for meets it at any slope."""
    X, y = _rising_line()
    x, family = X["x"].to_numpy(), GammaLS()
    ruled = s("x", kind="ps", k=k, constraint=bend if rule is None else bend & rule)
    fitted = SuperLSS(family, family.mean(ruled), family.scale()).fit_reml(X, y)
    state, capped = _state(fitted), rule is not None and rule.kind == "cap"
    assert state.solver_result.coefficient_face.component_names == ("mean:x#wiggle",)
    slope = np.log(1.25) / 5
    steepest = np.log(np.mean(y * np.exp(-slope * x))) + slope * x
    line = steepest if capped else _gamma_line(x, y)
    curve = fitted.predict_link(X)["mean"].to_numpy()
    np.testing.assert_allclose(curve, line, atol=1e-6)
    assert np.max(np.abs(np.diff(curve, 2))) < 1e-13
    shape = state.shape_fit
    assert shape.converged and shape.n_binding == (2 if capped else 0)
    said = fitted.diagnose().render(detail="full")
    assert "other terms" not in said and "need a bend" not in said


@pytest.mark.parametrize("reaches", [False, True])
def test_a_p_spline_and_its_levels_at_their_limit_are_lines(reaches):
    """A rule on the term, or on it with its interaction, whose levels' curves bend alike."""
    X, y = _rising_line()
    X["g"] = np.repeat(["a", "b"], 2)[np.arange(400) % 4]
    rule = Constraint.fit.convex
    family = GammaLS()
    x, g = s("x", kind="ps", k=8, constraint=rule.with_interactions if reaches else rule), cat("g")
    fitted = SuperLSS(family, family.mean(x, g, interaction(x, g)), family.scale()).fit_reml(X, y)
    face = _state(fitted).solver_result.coefficient_face
    assert face.component_names == ("mean:x#wiggle", "mean:x:g[b]#wiggle")
    for _, rows in X.groupby("g"):
        curve = fitted.predict_link(rows)["mean"].to_numpy()
        line = _gamma_line(rows["x"].to_numpy(), y[rows.index])
        # An interaction the rule does not reach keeps its own limit, which bends slightly.
        np.testing.assert_allclose(curve, line, atol=1e-6 if reaches else 1e-3)


def test_an_ordered_p_spline_at_its_limit_is_a_line_under_a_curvature_rule():
    levels = [str(level) for level in range(10)]
    X, y = pd.DataFrame({"band": np.repeat(levels, 40)}), np.tile([0.7, 1.3, 1.3, 0.7], 100)
    at = X["band"].astype(int).to_numpy(dtype=float)
    basis, family = Spline(kind="ps", k=7, constraint=Constraint.fit.concave), GammaLS()
    ordered = term("band", OrderedCategorical(order=levels, basis=basis))
    y = y * np.exp(0.1 * at)
    fitted = SuperLSS(family, family.mean(ordered), family.scale()).fit_reml(X, y)
    np.testing.assert_allclose(fitted.predict_link(X)["mean"], _gamma_line(at, y), atol=1e-6)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("basis", ["cr", "ps"])
def test_a_line_against_a_direction_rule_is_still_flat(basis):
    """Pins that a rule a line breaks still binds beside a curvature rule it meets, and that a
    P-spline with no curvature rule keeps the penalty's own limit, as its cap's face does."""
    X, y = _rising_line()
    family = GammaLS()

    def fitted(rule):
        ruled = s("x", kind=basis, k=8, constraint=rule)
        return SuperLSS(family, family.mean(ruled), family.scale()).fit_reml(X, y)

    against = fitted(Constraint.fit.decreasing & Constraint.fit.convex)
    np.testing.assert_allclose(against.predict_link(X)["mean"], np.log(np.mean(y)), atol=1e-6)
    assert _state(against).shape_fit.n_binding > 0
    np.testing.assert_array_equal(fitted(INCREASING).predict_link(X), fitted(None).predict_link(X))
    capped = _state(fitted(Constraint.fit.cap(0.8, 1.25))).solver_result.coefficient_face
    assert type(capped.base) is PenaltyFace
