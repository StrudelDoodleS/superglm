"""Binomial/log fits stay inside the binomial mean space.

The log link's inverse ``exp(eta)`` covers ``(0, inf)``, wider than the
binomial probabilities: a row with ``eta >= 0`` has no binomial likelihood, so
the parameter space is ``{beta : X beta + offset < 0}`` and the maximum can lie
on its boundary (Wacholder 1986; Marschner & Gillett 2012).  PIRLS rejects a
trial that leaves the space, as R's glm and glm2 step-halving do (Donoghoe &
Marschner 2018, J. Stat. Softw. 86(9), section 3.2), rather than letting
``clip_mu`` rewrite its means; a state holding rows at the boundary is never a
converged mode; and REML, whose Laplace approximation needs an interior
stationary maximum (Wood, Pya & Saefken 2016, section 3.1), restores an interior
start or says why none exists, and publishes a final refit that reaches the
boundary as not converged.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import (
    BSplineSmooth,
    Categorical,
    Constraint,
    ConvergenceWarning,
    FactorSmooth,
    LambdaPolicy,
    Numeric,
    PSpline,
    RandomEffect,
    Spline,
    SuperGLM,
)
from superglm._family_link import pair_of
from superglm.diagnostics.separation import SeparationWarning
from superglm.distributions import Binomial, Gamma, Poisson
from superglm.links import (
    _BINOMIAL_CLIP_MU_EPS,
    CauchitLink,
    CloglogLink,
    LogitLink,
    LogLink,
    ProbitLink,
)
from superglm.model.input_validation import FractionalFrequencyWeightWarning
from superglm.reml.identified import WeakIdentificationWarning
from superglm.reml.observed_geometry import ObservedModeNotConvergedError
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.irls_state import (
    _mean_space_halving_budget,
    mean_space_boundary_rows,
    mean_space_clipped_rows,
    mean_space_log_likelihood_rows,
    mean_space_newton_rows,
    mean_space_score_rows,
)
from superglm.solvers.mode_score import (
    MODE_CERTIFICATION_BAR,
    mode_certification_bar,
    weighted_column_centring,
)

_U = 2.0**-53  # unit roundoff, and the spacing of float64 just below one
_EPS = 2.0**-52  # machine epsilon, the spacing of float64 above one


def _thin_event_levels() -> tuple[pd.DataFrame, np.ndarray]:
    """A random effect beside a slope, plus four one-row levels whose row is an event.

    An event row's log-likelihood ``eta`` is linear, so its level's coefficient
    at a penalty ``lambda`` is ``1 / lambda`` and the row's mode is interior only
    while ``1 / lambda`` is below its distance ``|eta_0| ~ 2.3`` to the boundary:
    a near-unpenalized bootstrap (``lambda = 1e-4``) puts it there.
    """
    rng = np.random.default_rng(7)
    n, levels = 1500, 60
    g = rng.integers(0, levels, n)
    x = rng.uniform(size=n)
    eta = -2.3 + 0.4 * x + rng.normal(0.0, 0.3, levels)[g]
    y = (rng.uniform(size=n) < np.exp(eta)).astype(float)
    extra = pd.DataFrame({"x": rng.uniform(size=4), "g": [f"s{j}" for j in range(4)]})
    frame = pd.concat(
        [pd.DataFrame({"x": x, "g": [f"g{c:03d}" for c in g]}), extra], ignore_index=True
    )
    return frame, np.concatenate([y, np.ones(4)])


def _fit(direct_solve: str) -> SuperGLM:
    X, y = _thin_event_levels()
    model = SuperGLM(
        family="binomial",
        link="log",
        direct_solve=direct_solve,
        features={"x": Numeric(), "g": RandomEffect()},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        model.fit_reml(X, y)
    return model


def _eta(model: SuperGLM) -> np.ndarray:
    return model._dm.matvec(model.result.beta) + model.result.intercept


def test_only_a_link_that_leaves_the_mean_space_declares_a_boundary() -> None:
    """Declared by family and link: the binomial links that stay in ``(0, 1)`` declare none."""
    contained = [
        (Binomial(), LogitLink()),
        (Binomial(), ProbitLink()),
        (Binomial(), CloglogLink()),
        (Binomial(), CauchitLink()),
        (Poisson(), LogLink()),
        (Gamma(), LogLink()),
    ]
    for family, link in contained:
        assert pair_of(family, link).mean_space_violation is None
        assert mean_space_boundary_rows(family, link, np.array([5.0]), np.ones(1)) == 0
    violates = pair_of(Binomial(), LogLink()).mean_space_violation
    assert violates is not None
    # eta = 0 is mu = 1: outside, unless the row carries no likelihood
    assert violates(np.array([0.0]), np.ones(1))
    assert not violates(np.array([-1e-300, 0.0]), np.array([1.0, 0.0]))
    # the boundary rows are the rows clip_mu caps, exp(eta) >= 1 - 1e-7
    cap = np.log1p(-1e-7)
    eta = np.array([cap, np.nextafter(cap, -np.inf), 0.0])
    assert mean_space_boundary_rows(Binomial(), LogLink(), eta, np.array([1.0, 1.0, 0.0])) == 1


def test_a_near_unpenalized_fit_stops_at_the_boundary_and_says_so() -> None:
    """At the bootstrap's ``lambda = 1e-4`` the event rows' maximum is on the boundary.

    Every accepted state keeps ``eta < 0`` on the rows with weight, and the
    state the fit returns is reported as the constrained point it is, not as a
    converged mode.
    """
    model = _fit("gram")
    X, y = _thin_event_levels()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, _ = fit_irls_direct(
            X=model._dm,
            y=y,
            weights=np.ones(len(y)),
            family=Binomial(),
            link=LogLink(),
            groups=model._groups,
            lambda2={name: 1e-4 for name in model._reml_result.lambdas},
            reml_penalties=model._reml_penalties,
            direct_solve="gram",
            weight_semantics="prior",
        )
    eta = model._dm.matvec(result.beta) + result.intercept
    assert float(eta.max()) < 0.0
    assert not result.converged
    assert result.termination_reason == "mean_space_boundary"
    assert result.mean_space_boundary_rows == int(np.count_nonzero(eta >= np.log1p(-1e-7)))
    assert result.mean_space_boundary_rows >= 1


def test_a_boundary_state_the_qp_contract_also_refuses_is_published_at_the_boundary(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mean space's verdict on the returned state comes after the QP contract's, and stands.

    Five event rows at ``x = 1`` put the maximum on the boundary.  The fit
    starts there, under ``beta >= 0``, with ``mu`` within 1e-7 of one on those
    rows, and every trial is refused, so the returned state is the start.  A
    rejected step carries no inner-QP KKT certificate, so the final refusal
    marks the state ``constraint_kkt_incomplete``.  The state holds rows at
    the boundary, so the mean space's verdict, which runs after the refusal,
    marks it ``mean_space_boundary``, and that is the reason published.
    Mutation check: the mean space's verdict run before the refusal, alone or
    first of the final checks, published the QP contract's reason.
    """
    import logging

    import superglm.solvers.irls_direct._search as irls_direct_search
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.solvers.irls_state import _IRLSStepDecision
    from superglm.types import GroupSlice, LinearConstraintSet

    def reject_every_trial(**_kwargs):
        return _IRLSStepDecision(
            alpha=0.0, step_halvings=20, step_rejected=True, trials_attempted=20
        )

    monkeypatch.setattr(irls_direct_search, "_select_irls_trial", reject_every_trial)
    x = np.r_[np.zeros(10), np.ones(5)]
    y = np.r_[np.tile([1.0, 0.0], 5), np.ones(5)]
    intercept = math.log(0.5)
    slope = math.log1p(-5e-8) - intercept
    start = intercept + slope * x
    assert float(start.max()) < 0.0
    assert np.count_nonzero(start >= math.log1p(-1e-7)) == 5
    groups = [
        GroupSlice(
            "x",
            0,
            1,
            constraints=LinearConstraintSet(A=np.eye(1), b=np.zeros(1)),
            monotone_engine="qp",
        )
    ]
    with caplog.at_level(logging.WARNING, logger="superglm.solvers.irls_direct"):
        result, _ = fit_irls_direct(
            DesignMatrix([DenseGroupMatrix(x[:, None])], n=15, p=1),
            y,
            np.ones(15),
            Binomial(),
            LogLink(),
            groups,
            lambda2=0.0,
            beta_init=np.array([slope]),
            intercept_init=intercept,
            weight_semantics="frequency",
        )
    assert any(
        "no complete constrained-QP KKT certificate" in record.getMessage()
        for record in caplog.records
    )
    assert not result.converged
    assert result.mean_space_boundary_rows == 5
    assert result.termination_reason == "mean_space_boundary"


def test_reml_reaches_the_interior_maximum_on_both_backends(monkeypatch) -> None:
    """The REML optimum's mode is interior: REML reaches it, certified, on structured and gram.

    The two backends stop within the REML stopping rule ``reml_tol (1 + |V|)``
    of the same optimum, so their objectives agree within twice it.
    ``"auto"`` is asserted to take the structured solver, so a change of the
    crossover or of the fixture cannot quietly compare gram with gram, and
    the bootstrap's boundary start is asserted to run the restoration loop
    (#425, r4154948497 and r4154950836).  A random effect bootstraps at its
    levels' mean information, where these levels are interior, so the
    bootstrap is held at the near-unpenalized seed that puts them on the
    boundary.
    """
    import superglm.reml.direct as direct

    monkeypatch.setattr(
        direct,
        "bootstrap_seed_lambdas",
        lambda penalties, *_args, **_kwargs: {pc.name: 1e-4 for pc in penalties},
    )
    fits = {direct_solve: _fit(direct_solve) for direct_solve in ("auto", "gram")}
    for model in fits.values():
        assert model._reml_result.converged
        assert model.result.converged
        assert float(_eta(model).max()) < 0.0
    assert fits["auto"].result.direct_backend == "structured"
    assert fits["gram"].result.direct_backend == "gram"
    assert fits["auto"]._reml_profile["reml_mean_space_restorations"] >= 1
    objectives = [float(model._reml_result.objective) for model in fits.values()]
    tolerance = float(fits["auto"]._reml_profile["reml_tol_resolved"])
    assert abs(objectives[0] - objectives[1]) <= 2.0 * tolerance * (1.0 + abs(objectives[0]))


def _assert_no_published_criterion(model: SuperGLM) -> None:
    """A boundary mode's REML score is undefined, and no reader is handed one."""
    from superglm.model.telemetry_ops import metrics_for_logging

    assert model._reml_result.objective is None
    assert model.reml_diagnostics()["objective"] is None
    assert "train.reml.objective" not in metrics_for_logging(model)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_reml_returns_a_maximum_on_the_boundary_and_says_why(discrete: bool) -> None:
    """An unpenalized level whose rows are all events is at probability one at every lambda.

    #461: the exact search published nothing here (``ObservedModeNotConvergedError``),
    and the binned search ran to ``max_reml_iter`` scoring boundary states. Both
    engines now raise the penalty to its upper bound, stop on the boundary, and
    return the fit not converged, with no REML score, the stop and its row count
    in the convergence report, and the same disclosure.
    """
    rng = np.random.default_rng(3)
    n = 3000
    region = rng.choice(["A", "B", "C"], n)
    p = np.where(region == "A", 0.30, np.where(region == "B", 0.10, 1.0))
    y = (rng.random(n) < p).astype(np.float64)
    X = pd.DataFrame(
        {
            "region": region,
            "x": rng.uniform(size=n),
            "g": [f"g{c}" for c in rng.integers(0, 40, n)],
        }
    )
    model = SuperGLM(
        family="binomial",
        link="log",
        features={"region": Categorical(base="first"), "x": Numeric(), "g": RandomEffect()},
        discrete=discrete,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y)
    messages = [str(w.message) for w in caught if w.category is ConvergenceWarning]
    assert len(messages) == 1
    assert (
        "because the coefficient fit ended with fitted means at or near the boundary"
        in (messages[0])
    )
    assert "score is not defined there" in messages[0]
    assert any(
        "region[C]" in str(w.message) for w in caught if w.category is WeakIdentificationWarning
    )
    assert model._reml_result.converged is False
    report = model.diagnostics()["_model"]["convergence"]
    smoothing = report["smoothing"]
    assert smoothing["reason"] == "mean_space_boundary"
    assert smoothing["converged"] is False
    assert smoothing["evidence"]["test"] == "mean_space_boundary"
    assert smoothing["evidence"]["boundary_row_count"] >= 1
    coefficients = report["coefficients"]
    assert coefficients["reason"] == "mean_space_boundary"
    assert coefficients["evidence"] == {
        "test": "mean_space_boundary",
        "boundary_row_count": model.result.mean_space_boundary_rows,
        "unresolved_direction": False,
    }
    assert coefficients["evidence"]["boundary_row_count"] >= 1
    _assert_no_published_criterion(model)
    # no score for the boundary visit, which ends the published history
    assert model._reml_result.objective_history == []
    assert model._reml_result.lambda_history[-1] == model._reml_result.lambdas
    assert np.isfinite(model.predict(X)).all()


def test_binned_reml_scores_no_smoothing_trial_outside_the_mean_space(monkeypatch) -> None:
    """The binned search refuses a cached trial whose predictor crosses ``eta >= 0``.

    Two smooths and a factor, with fitted probabilities up to about 0.99 where
    ``x`` is large: the cached working-model solutions at a smoothing trial
    cross the mean-space wall. A predictor outside it has no binomial
    likelihood, so its REML score would be read on ``clip_mu``'s capped means;
    the search refuses it, as it refuses one outside the link's domain.

    Mutation: refusing only the link's domain scores 14 objectives outside the
    space here and drives both penalties to the 1e10 ceiling.
    """
    import superglm.reml.discrete as discrete_reml
    from superglm.solvers.mode_score import linear_predictor

    rng = np.random.default_rng(3)
    n = 2000
    grid = np.linspace(0.0, 1.0, 50)
    x, z = grid[rng.integers(0, 50, n)], grid[rng.integers(0, 50, n)]
    region = rng.choice(["A", "B", "C", "D"], n)
    shift = pd.Series(region).map({"A": 0.0, "B": -0.4, "C": -0.8, "D": -0.1}).to_numpy()
    eta = np.minimum(-0.31 - 2.5 * (1.0 - x) ** 2 + 0.3 * np.sin(6.0 * z) + shift, -0.005)
    y = (rng.random(n) < np.exp(eta)).astype(float)
    frame = pd.DataFrame({"x": x, "z": z, "region": region})

    objective = discrete_reml.reml_laml_objective
    largest_scored_eta: list[float] = []

    def spy(dm, distribution, link, groups, y, result, lambdas, weights, offset, **kwargs):
        scored = linear_predictor(dm, result, offset)
        largest_scored_eta.append(float(np.max(scored[weights > 0.0])))
        return objective(
            dm, distribution, link, groups, y, result, lambdas, weights, offset, **kwargs
        )

    monkeypatch.setattr(discrete_reml, "reml_laml_objective", spy)
    model = SuperGLM(
        family="binomial",
        link="log",
        features={
            "x": Spline(kind="cr", n_knots=8),
            "z": Spline(kind="cr", n_knots=8),
            "region": Categorical(base="first"),
        },
        discrete=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(frame, y)

    assert model._reml_profile["reml_n_domain_refused_trials"] > 0
    assert largest_scored_eta
    assert max(largest_scored_eta) < 0.0


def test_binned_reml_scores_no_state_that_stopped_on_the_boundary(monkeypatch) -> None:
    """The binned search scores no coefficient state that PIRLS stopped on the mean-space boundary.

    Here the search runs to ``max_reml_iter`` near the wall and its terminal
    refit stops on the boundary, where the maximum is constrained and the
    Laplace criterion does not exist. Like the exact route's boundary stop,
    the refit gets no score, and the fit publishes none.

    Mutation: scoring that refit evaluates the criterion once on the boundary
    state's capped means.
    """
    import superglm.reml.discrete as discrete_reml

    rng = np.random.default_rng(5)
    n = 1000
    grid = np.linspace(0.0, 1.0, 50)
    x, z = grid[rng.integers(0, 50, n)], grid[rng.integers(0, 50, n)]
    region = rng.choice(["A", "B", "C", "D"], n)
    shift = pd.Series(region).map({"A": 0.0, "B": -0.4, "C": -0.8, "D": -0.1}).to_numpy()
    eta = np.minimum(-0.01 - 2.5 * (1.0 - x) ** 2 + 0.3 * np.sin(6 * z) - 0.3 + shift, -0.005)
    y = (rng.random(n) < np.exp(eta)).astype(float)
    frame = pd.DataFrame({"x": x, "z": z, "region": region})

    objective = discrete_reml.reml_laml_objective
    scored_stops: list[str | None] = []

    def spy(*args, **kwargs):
        scored_stops.append(getattr(args[5], "termination_reason", None))
        return objective(*args, **kwargs)

    monkeypatch.setattr(discrete_reml, "reml_laml_objective", spy)
    model = SuperGLM(
        family="binomial",
        link="log",
        features={
            "x": Spline(kind="cr", n_knots=8),
            "z": Spline(kind="cr", n_knots=8),
            "region": Categorical(base="first"),
        },
        discrete=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(frame, y)

    assert model.result.termination_reason == "mean_space_boundary"
    assert scored_stops
    assert "mean_space_boundary" not in scored_stops
    assert model._reml_result.objective is None


def _near_wall_book(seed: int, n: int, levels: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Two smooths and a factor on ``levels``-value grids, fitted probabilities up to about 0.99."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, 1.0, levels)
    x, z = grid[rng.integers(0, levels, n)], grid[rng.integers(0, levels, n)]
    region = rng.choice(["A", "B", "C", "D"], n)
    shift = pd.Series(region).map({"A": 0.0, "B": -0.4, "C": -0.8, "D": -0.1}).to_numpy()
    eta = np.minimum(-0.01 - 2.5 * (1.0 - x) ** 2 + 0.3 * np.sin(6 * z) - 0.3 + shift, -0.005)
    y = (rng.random(n) < np.exp(eta)).astype(float)
    return pd.DataFrame({"x": x, "z": z, "region": region}), y


def _near_wall_model(knots: int, **kwargs) -> SuperGLM:
    return SuperGLM(
        family="binomial",
        link="log",
        features={
            "x": Spline(kind="cr", n_knots=knots),
            "z": Spline(kind="cr", n_knots=knots),
            "region": Categorical(base="first"),
        },
        **kwargs,
    )


def test_binned_reml_scores_a_refused_step_on_its_full_fit() -> None:
    """A binned line search that takes no cached trial scores its largest refused step on a full fit.

    Next to the wall a cached trial re-solves the working model whose weights
    are frozen at the candidate, and here its solution leaves the mean space
    at every step of one line search. The penalized maximum at the full step's
    smoothing parameters is interior, though, and lowers the criterion: scored
    on a cold full fit, as every exact trial is, the step is taken, its mode
    starts the next update, and the search converges.

    Mutation: halving past the refused steps instead ends at ``max_reml_iter``.
    """
    frame, y = _near_wall_book(40, 1000, 50)
    model = _near_wall_model(6, discrete=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit_reml(frame, y)

    assert model._reml_profile["reml_n_refused_trial_full_fits"] == 1
    assert model._reml_result.converged
    assert model.result.converged
    assert np.isfinite(model._reml_result.objective)
    assert np.max(np.log(model.predict(frame))) < 0.0


@pytest.mark.parametrize("discrete", [False, True], ids=["exact-design", "binned-design"])
def test_a_stop_beside_a_maximum_on_the_wall_ends_on_the_boundary(discrete: bool) -> None:
    """A fit whose penalized maximum is on the wall says so at the default tolerance.

    At these smoothing parameters the maximum holds a row on the wall. Fisher
    scoring creeps towards it with full steps and the deviance's relative
    change falls below the default tolerance 2.4e-6 inside the wall, where the
    stop read as converged; at a tolerance of 1e-12 the same fit ends on the
    boundary. The stop beside the wall gets that verdict, and a fit the model
    publishes moves to the constrained maximum, so the state it publishes
    holds the row it names, even on the seven iterations in which scoring
    stopped short of the wall and the relaxed maximum's three rows past the
    cap were published instead.
    """
    frame, y = _near_wall_book(14, 4000, 100)

    def fitted(max_iter: int, **tolerance) -> SuperGLM:
        model = _near_wall_model(
            10,
            discrete=discrete,
            spline_penalty={"x": 870.27306317891, "z": 1679.5880945670453},
            selection_penalty=0,
            max_iter=max_iter,
            **tolerance,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(frame, y)
        return model

    default, tight = fitted(7), fitted(1000, tol=1e-12)
    held = np.log(default.predict(frame)) >= math.log1p(-1e-7)

    assert tight.result.termination_reason == "mean_space_boundary"
    assert default.result.termination_reason == "mean_space_boundary"
    assert not default.result.converged
    assert default.result.mean_space_boundary_rows == np.count_nonzero(held) >= 1
    assert not default.result.mean_space_boundary_unresolved


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_every_stop_a_reml_search_reads_has_the_verdict_of_a_tight_fit(
    monkeypatch, discrete: bool
) -> None:
    """Each PIRLS fit a REML search reads ends on the boundary exactly where a tight fit of it does.

    Beside the wall a default-tolerance stop, or an end where the score
    stalled, can sit inside the wall while the maximum is on it: here the
    exact route scored such a warm ``score_stagnated`` candidate, and the
    binned restoration took such cold fits as interior. Each fit the search
    reads, its one-step updates aside, is refitted from a cold start at a
    tolerance of 1e-10, and the two agree on whether the maximum is on the
    boundary. A warm refit is no reference: the candidate's own score stalls
    there again, short of the wall. A boundary stop publishes the rows its
    state holds at the cap, or, holding none, says its verdict is unresolved:
    the relaxed maximum's rows past the cap are no rows of the fit.
    """
    import superglm.reml.direct as exact_reml
    import superglm.reml.discrete as discrete_reml
    from superglm.solvers.mode_score import linear_predictor

    module = discrete_reml if discrete else exact_reml
    fit = module.fit_irls_direct
    verdicts: list[tuple[bool, bool]] = []
    published_rows: list[tuple[int, int, bool]] = []

    def judged(**kwargs):
        out = fit(**kwargs)
        if out[0].termination_reason == "mean_space_boundary":
            eta = linear_predictor(kwargs["X"], out[0], kwargs.get("offset"))
            held = int(np.count_nonzero(eta[kwargs["weights"] > 0.0] >= math.log1p(-1e-7)))
            rows = (out[0].mean_space_boundary_rows, held, out[0].mean_space_boundary_unresolved)
            published_rows.append(rows)
        if not kwargs.get("_return_working_system"):
            tight = fit(
                **kwargs
                | {
                    "tol": 1e-10,
                    "max_iter": 400,
                    "beta_init": None,
                    "intercept_init": None,
                    "_centred_init": None,
                    "_deviance_init": None,
                    "profile": None,
                    "debug_recorder": None,
                    "debug_context": None,
                    "cache_out": None,
                    "_clip_rows": None,
                    "_initial_data_reuse": None,
                    "_raw_moment_policy": None,
                    "_fisher_data_reuse": None,
                    "_newton_latch": None,
                }
            )
            verdicts.append(
                (
                    out[0].termination_reason == "mean_space_boundary",
                    tight[0].termination_reason == "mean_space_boundary",
                )
            )
        return out

    monkeypatch.setattr(module, "fit_irls_direct", judged)
    frame, y = _near_wall_book(0, 1000, 50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _near_wall_model(8, discrete=discrete).fit_reml(frame, y)

    assert verdicts
    assert all(default == tight for default, tight in verdicts)
    assert published_rows
    assert all(
        (rows == held and not unresolved) or (held == 0 and unresolved)
        for rows, held, unresolved in published_rows
    )


def _risk_book(seed: int, scale: float, smooth: bool) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """A relative-risk book whose largest fitted risk sits about ``scale`` below one."""
    rng = np.random.default_rng(seed)
    n = 1200
    age, treatment, risk = rng.uniform(0, 1, n), rng.integers(0, 2, n), rng.uniform(0, 1, n)
    curvature = 0.25 * age**2 + 0.08 * (1 - np.cos(6 * risk)) if smooth else 0.0
    eta = -scale - 0.11 * treatment - 0.16 * age - curvature
    y = (rng.uniform(size=n) < np.exp(eta)).astype(float)
    frame = pd.DataFrame({"age": age, "treatment": treatment, "risk": risk})
    features = (
        {"age": Spline(kind="cr", n_knots=5), "risk": Spline(kind="cr", n_knots=5)}
        if smooth
        else {"age": Numeric(), "risk": Numeric()}
    )
    return frame, y, features | {"treatment": Categorical(base="first")}


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10, 1e-12])
@pytest.mark.parametrize("failure_weight", [1.065, 1.075], ids=["qr", "qr-farther"])
def test_a_fit_whose_maximum_is_just_inside_the_wall_keeps_its_stop(failure_weight, tol):
    """Pins the stop on the QR route where the penalized maximum is interior just inside the wall.

    The maxima are 2.2e-5 and 2.2e-4 below the wall: an independent
    constrained solve finds no active row there, with a KKT residual below
    2e-13. Each fit's stop rule ends it inside, short of the maximum:
    converged down to ``tol=1e-8``, and hitting ``max_iter`` at tighter
    tolerances where the fitted means still have more than ``sqrt(tol)`` left to move.
    A rule that certified every stop near the wall on the true score ended
    the first in the clip band with a boundary verdict and stalled the others
    (``score_stagnated``); the wall's verdict finds each maximum interior and
    keeps every stop. The QR route's least squares cannot carry a Newton
    row's score, so the verdict's Newton point is not taken there.
    """
    frame, y, features = _risk_book(11, 0.01, smooth=True)
    model = SuperGLM(
        family="binomial", link="log", discrete=True, direct_solve="qr", features=features
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(frame, y, sample_weight=np.where(y == 0, failure_weight, 1.0), tol=tol)

    assert model.result.termination_reason == ("max_iter" if tol < 1e-8 else "converged")
    assert np.max(np.log(model.predict(frame))) < math.log1p(-1e-7)


@pytest.mark.parametrize("tol", [1e-6, 1e-12])
def test_a_fit_beside_an_interior_maximum_takes_the_verdicts_newton_point(tol: float) -> None:
    """An interior maximum 1.1e-6 below the wall is reached from the wall verdict's Newton point.

    Fisher scoring creeps towards it: master stopped converged 3.7e-3 below
    the wall at a tolerance of 1e-6, 4e-3 off the maximum in a fitted
    probability, and ran out of its 100 iterations at 1e-12. Three
    iterations in a row the wall's screen names the stop, and the verdict
    certifies the maximum interior, within a proven distance of its relaxed
    Newton point. The fit takes that point and finishes on Newton steps on
    the observed information: converged in four iterations at every
    tolerance, at the maximum an independent Newton solve of the exact
    penalized score on the fit's own design reaches.

    Mutation: without the point the fit runs past five iterations; without
    the Newton steps after it, Fisher's deviance change stops it, 3.6e-10
    off the maximum and not certified on the model's own score.
    """
    from scipy.optimize import root

    from superglm.model.fit_ops import configured_lambda2
    from superglm.reml.penalty_algebra import build_penalty_matrix

    frame, y, features = _risk_book(11, 0.01, smooth=True)
    weights = np.where(y == 0, 1.0639, 1.0)
    model = SuperGLM(family="binomial", link="log", discrete=True, features=features)
    model.fit(frame, y, sample_weight=weights, tol=tol)
    dm = model._dm
    design = np.column_stack([np.ones(dm.n), *(dm.matvec(unit) for unit in np.eye(dm.p))])
    penalty = np.asarray(
        build_penalty_matrix(dm.group_matrices, model._groups, configured_lambda2(model), dm.p)
    )
    failure = y == 0

    def score(theta: np.ndarray) -> np.ndarray:
        eta = design @ theta
        rows = weights.copy()
        rows[failure] = -weights[failure] / np.expm1(-eta[failure])
        gradient = design.T @ rows
        gradient[1:] -= penalty @ theta[1:]
        return gradient

    def information(theta: np.ndarray) -> np.ndarray:
        t = -(design @ theta)[failure]
        curvature = weights[failure] * np.exp(-t) / np.expm1(-t) ** 2
        negative = (design[failure].T * curvature) @ design[failure]
        negative[1:, 1:] += penalty
        return -negative

    published = np.concatenate(([model.result.intercept], model.result.beta))
    reference = root(score, published, jac=information, tol=1e-12)

    assert reference.success
    assert float(np.max(design @ reference.x)) < math.log1p(-1e-7)
    assert model.result.termination_reason == "converged"
    assert model.result.n_iter <= 5
    # the stop is certified on the model's own score, which standard errors
    # and the REML criterion then read, not Fisher's deviance change
    assert model.result.mean_space_true_mode
    np.testing.assert_allclose(
        np.exp(design @ published), np.exp(design @ reference.x), rtol=0.0, atol=1e-9
    )


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("order", range(6))
@pytest.mark.parametrize(
    ("seed", "scale", "failure_weight", "max_iter"),
    [(13, 0.01, 1.0, 100), (2, 0.035, 1.045236591472505, 100), (2, 0.035, 1.045236591472505, 4)],
    ids=["near", "cutoff", "cutoff-four-iterations"],
)
def test_a_maximum_inside_the_wall_keeps_its_stop_in_every_row_order(
    seed, scale, failure_weight, max_iter, order
):
    """Pins master's converged stop on the same rows in six orders.

    The maxima are interior, 2.8e-4 and 0.026 below the wall. In the second
    book the stop's distance to the wall equals the square root of its last
    step's move within rounding, so the estimate that decides whether the
    wall's verdict is computed names the wall in some row orders and not in
    others. The verdict finds the maximum interior either way, so no order
    changes the stop, even on a budget of four iterations.
    """
    frame, y, features = _risk_book(seed, scale, smooth=False)
    rows = np.random.default_rng(order).permutation(len(y)) if order else np.arange(len(y))
    frame, y = frame.iloc[rows].reset_index(drop=True), y[rows]
    model = SuperGLM(family="binomial", link="log", features=features)
    model.fit(frame, y, sample_weight=np.where(y == 0, failure_weight, 1.0), max_iter=max_iter)

    assert model.result.termination_reason == "converged"


@pytest.mark.pins_behaviour
def test_binned_reml_near_an_interior_mode_converges_scoring_inside_the_space(monkeypatch) -> None:
    """Pins master's converged binned search towards an interior mode 0.0016 below the wall.

    No state outside the mean space is scored on the way. On the way the
    restoration meets a smoothing parameter whose maximum is on the wall,
    which the wall's verdict refuses where master took it as interior. Its
    doubling log-steps then reach (197.6, 458.4), from where the one-step
    updates creep back to the mode at their linear rate in 23 outer
    iterations, past the default budget of 20, so the budget here is 30. The
    search converges on master's smoothing parameters (184.607, 120.327) to
    1e-3 in log.
    """
    import superglm.reml.discrete as discrete_reml
    from superglm.solvers.mode_score import linear_predictor

    frame, y = _near_wall_book(13, 4000, 100)
    objective = discrete_reml.reml_laml_objective
    largest_scored_eta: list[float] = []

    def spy(dm, distribution, link, groups, y, result, lambdas, weights, offset, **kwargs):
        scored = linear_predictor(dm, result, offset)
        largest_scored_eta.append(float(np.max(scored[weights > 0.0])))
        return objective(
            dm, distribution, link, groups, y, result, lambdas, weights, offset, **kwargs
        )

    monkeypatch.setattr(discrete_reml, "reml_laml_objective", spy)
    model = _near_wall_model(10, discrete=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit_reml(frame, y, max_reml_iter=30)
    selected = model._reml_result.lambdas

    assert model._reml_result.converged
    assert max(largest_scored_eta) < 0.0
    assert [math.log(selected["x"]), math.log(selected["z"])] == pytest.approx(
        [math.log(184.60728), math.log(120.32714)], abs=1e-3
    )


@pytest.mark.pins_behaviour
def test_a_maximum_strictly_inside_the_wall_is_never_called_on_it() -> None:
    """Pins master's converged stop where the penalized maximum is strictly inside the wall.

    Site B has five successes at full exposure and one failure at a lower
    one: its likelihood ``5 b + log(1 - e^(b + o))`` peaks where ``e^(b + o)
    = 5/6``, putting its events at ``eta = -0.004``, and site A's balanced
    background peaks at ``p = 1/2``. The relaxed Newton steps from the stop
    overshoot past the wall and retreat; read off one full step's size, the
    retreat placed the maximum on the wall, and the fit ran 100 iterations to
    a boundary verdict. Only a certified bound decides, and the stop stays the
    converged one a tolerance of 1e-15 reaches too.

    Mutation: accepting the verdict once a full step moves less than the cap's
    distance reports ``mean_space_boundary`` here.
    """
    frame = pd.DataFrame({"site": ["a", "a", "b", "b"]})
    y = np.array([0.0, 1.0, 1.0, 0.0])
    weights = np.array([2_500_000.0, 2_500_000.0, 5.0, 1.0])
    offset = np.array([0.0, 0.0, 0.0, -math.log1p(1 / 5) + 0.004])
    model = SuperGLM(
        family="binomial",
        link="log",
        weight_semantics="frequency",
        features={"site": Categorical(base="first")},
    )
    model.fit(frame, y, offset=offset, sample_weight=weights)

    assert model.result.termination_reason == "converged"
    assert model.result.mean_space_boundary_rows == 0


@pytest.mark.parametrize("discrete", [False, True], ids=["exact-design", "binned-design"])
def test_a_level_whose_rows_are_all_events_ends_on_the_boundary(discrete: bool) -> None:
    """An unpenalized level of events alone has its maximum on the wall, at the default tolerance.

    The level's likelihood ``3 eta`` rises without bound and no failure row
    bars it: the relaxed problem has no maximum, so none lies strictly inside
    the wall. The default stop read as converged 1.9e-5 inside the wall, as a
    tolerance of 1e-12 does not. The relaxed Hessian truncates the level's
    direction, which is certified as one of unbounded increase, and the fit
    goes on until the level's rows hold the cap. On a budget that ends short
    of it the fit says so: the boundary verdict is unresolved, the three rows
    rising towards it are named, and the warning says the coefficients
    stopped short.
    """
    frame = pd.DataFrame({"site": ["a"] * 100 + ["b"] * 3})
    y = np.r_[np.arange(100) % 2, np.ones(3)]
    cap = math.log1p(-1e-7)

    def fitted(max_iter: int) -> tuple[SuperGLM, list]:
        model = SuperGLM(
            family="binomial",
            link="log",
            discrete=discrete,
            features={"site": Categorical(base="first")},
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(frame, y, max_iter=max_iter)
        return model, caught

    full, _ = fitted(100)
    short, caught = fitted(12)

    assert full.result.termination_reason == "mean_space_boundary"
    assert full.result.mean_space_boundary_rows == 3
    assert not full.result.mean_space_boundary_unresolved
    assert np.min(np.log(full.predict(frame))[-3:]) >= cap
    assert short.result.termination_reason == "mean_space_boundary"
    assert short.result.mean_space_boundary_unresolved
    assert short.result.mean_space_boundary_rows == 3
    assert np.max(np.log(short.predict(frame))) < cap
    assert any("stopped short" in str(warning.message) for warning in caught)


def test_a_published_fit_on_the_wall_reaches_its_constrained_maximum() -> None:
    """A fit whose maximum holds one row on the wall reaches that maximum in a few iterations.

    With failure weight 1.0638 this relative-risk book's penalized maximum is
    on the wall with one active row, multiplier 1.2467e-4 (an independent
    SLSQP solve refined on the KKT equations). Scoring creeps towards it; the
    fit got the boundary verdict and went on scoring, 100 iterations without
    reaching the cap. An active-set solve on the relaxed problem reaches the
    constrained maximum instead: the fit ends on the boundary within a
    handful of iterations, holding that one row, where the model's own
    penalized score is that row's predictor gradient times a positive
    multiplier (KKT). The row is held in the middle of the cap band, 5e-8
    inside the wall, which moves this weak multiplier by 6% from the
    oracle's (its predictions by 5e-8).

    Mutation: scoring on to the cap instead runs out of budget short of it.
    """
    from superglm.model.fit_ops import configured_lambda2
    from superglm.reml.penalty_algebra import build_penalty_matrix

    frame, y, features = _risk_book(11, 0.01, smooth=True)
    weights = np.where(y == 0, 1.0638, 1.0)
    model = SuperGLM(family="binomial", link="log", discrete=True, features=features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(frame, y, sample_weight=weights, tol=1e-6)
    result, dm = model.result, model._dm

    design = np.column_stack([np.ones(dm.n), *(dm.matvec(unit) for unit in np.eye(dm.p))])
    eta = design @ np.r_[result.intercept, result.beta]
    held = eta >= math.log1p(-1e-7)

    assert result.termination_reason == "mean_space_boundary"
    assert result.n_iter <= 15
    assert result.mean_space_boundary_rows == np.count_nonzero(held) == 1

    penalty = build_penalty_matrix(
        dm.group_matrices, model._groups, configured_lambda2(model), dm.p
    )
    score = weights * np.where(y == 1.0, 1.0, -np.exp(eta) / -np.expm1(np.minimum(eta, -1e-300)))
    gradient = design.T @ score - np.r_[0.0, np.asarray(penalty) @ result.beta]
    row = design[held][0]
    multiplier = float(row @ gradient) / float(row @ row)
    residual = gradient - multiplier * row
    scale = float(np.abs(design).T @ np.abs(score) @ np.ones(dm.p + 1))

    assert multiplier == pytest.approx(1.2467e-4, rel=0.1)
    assert float(np.max(np.abs(residual))) <= 1e-9 * scale


def test_a_failure_row_far_below_the_wall_leaves_the_certificate_finite() -> None:
    """A failure row 15,000 below the wall does not overflow the wall's certificate.

    The last row's exposure offset and its leverage give it a reach of about
    2,900 on the certificate's local ball, so its curvature ratio there,
    ``e^2900``, is past float64's range, while the bound reads only its
    reciprocal: the fit raised ``OverflowError``. Read as logarithms, the
    ratios certify the maximum, which an independent constrained solve puts
    on the wall at the x = 0 event row, and the fit ends there on the
    boundary.

    Mutation: forming the ratios with ``exp`` raises ``OverflowError``.
    """
    frame = pd.DataFrame({"x": [-1.0, -1.0, 1.0, 1.0, 0.0, 30_000.0]})
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    weights = np.array([1.0, 1.0, 1.0, 1.001, 0.1, 1.0])
    offset = np.array([0.0, 0.0, 0.0, 0.0, math.log(2.0) - 0.005, -15_000.0])
    model = SuperGLM(family="binomial", link="log", features={"x": Numeric()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame, y, offset=offset, sample_weight=weights)

    assert model.result.termination_reason == "mean_space_boundary"
    assert model.result.mean_space_boundary_rows == 1
    assert model.predict(frame, offset=offset)[4] == pytest.approx(1.0, abs=1e-6)


def test_a_duplicated_column_keeps_the_walls_verdict() -> None:
    """An exact alias leaves the wall's verdict to the subspace the data identify.

    Two heavy rows at x = 0 (frequency weight 1e6, one event, one failure)
    and, at x = 1, an event of weight 5 beside a failure of weight 1 offset
    by -0.19: the relaxed maximum puts that event at ``eta = 0.19 + log(5/6)
    > 0``, so the maximum holds it on the wall, at probability 1. A second
    column equal to x moves no row, yet the relaxed Hessian truncates it:
    the verdict gave up there and the deviance stop published
    ``converged=True`` at probability 0.920 for that row. Read on the
    identified subspace, the verdict and the fit are those of the single
    column.

    Mutation: giving up on every truncated Hessian publishes 0.920, converged.
    """
    frame = pd.DataFrame({"x": [0.0, 0.0, 1.0, 1.0], "copy": [0.0, 0.0, 1.0, 1.0]})
    y = np.array([1.0, 0.0, 1.0, 0.0])
    weights = np.array([1e6, 1e6, 5.0, 1.0])
    offset = np.array([0.0, 0.0, 0.0, -0.19])
    fitted = []
    for features in ({"x": Numeric()}, {"x": Numeric(), "copy": Numeric()}):
        model = SuperGLM(
            family="binomial", link="log", weight_semantics="frequency", features=features
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(frame, y, offset=offset, sample_weight=weights)
        assert model.result.termination_reason == "mean_space_boundary"
        assert not model.result.converged
        fitted.append(model.predict(frame, offset=offset))

    assert fitted[1][2] == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(fitted[1], fitted[0], rtol=1e-9)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("heavy", [1e14, 1e15])
@pytest.mark.parametrize("discrete", [False, True], ids=["exact-design", "binned-design"])
def test_a_light_site_beside_a_heavy_site_on_the_wall_reaches_its_own_maximum(
    discrete: bool, heavy: float
) -> None:
    """Pins master's maximum for a light free site beside a heavy site held on the wall.

    Site A's two rows carry frequency weight ``heavy`` and its maximum holds
    its event row on the wall. Site B's unpenalized level moves only its own
    1 event and 999 failures, so its fitted probability is 0.001 whatever A
    does. The constrained maximum's last step ended where its model increase,
    4.0 at 1e15, sat inside the rounding of the whole objective, 6.5, which
    A's rows set, while B's own score was still -3.1: B's probability stood at
    0.0041 (0.0012 at 1e14). The stop also needs the state's own KKT test,
    read per coefficient and per set of rows a level moves, and B reaches its
    maximum.

    Mutation: stopping on the model increase alone publishes 0.0041.
    """
    frame = pd.DataFrame({"site": ["A", "A", "B", "B"]})
    y = np.array([1.0, 0.0, 1.0, 0.0])
    offset = np.array([0.0, -1.0, 0.0, 0.0])
    model = SuperGLM(
        family="binomial",
        link="log",
        discrete=discrete,
        weight_semantics="frequency",
        features={"site": Categorical(base="first")},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            frame,
            y,
            offset=offset,
            sample_weight=np.array([heavy, heavy, 1.0, 999.0]),
            tol=1e-14,
            convergence="coefficients",
        )

    assert model.result.termination_reason == "mean_space_boundary"
    assert model.result.mean_space_boundary_rows == 1
    assert model.predict(frame, offset=offset)[3] == pytest.approx(0.001, rel=1e-6)


@pytest.mark.pins_behaviour
def test_a_binned_full_fit_trial_has_the_verdict_of_a_tight_fit(monkeypatch) -> None:
    """Pins the boundary verdict on the full fit that scores a binned line search's refused step.

    The cached trials of a line search here leave the mean space, and the
    full fit at the step's smoothing parameters has its maximum on the wall.
    Its default stop sits inside the wall; the wall's verdict ends it on the
    boundary, as a cold fit at a tolerance of 1e-10 does, and the step is
    refused. Master ends the same trial on the boundary by scoring on to the
    cap.

    Mutation: skipping the verdict on the full-fit trial publishes it as
    converged (the review's in-memory mutation).
    """
    import superglm.reml.discrete as discrete_reml

    fit = discrete_reml.fit_irls_direct
    verdicts: list[tuple[str, str]] = []

    def judged(**kwargs):
        out = fit(**kwargs)
        if (kwargs.get("debug_context") or {}).get("phase") == "line_search_full_fit":
            tight = fit(
                **kwargs
                | {
                    "tol": 1e-10,
                    "max_iter": 400,
                    "profile": None,
                    "debug_recorder": None,
                    "debug_context": None,
                    "cache_out": None,
                    "_clip_rows": None,
                }
            )
            verdicts.append((out[0].termination_reason, tight[0].termination_reason))
        return out

    monkeypatch.setattr(discrete_reml, "fit_irls_direct", judged)
    frame, y = _near_wall_book(27, 600, 50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _near_wall_model(6, discrete=True).fit_reml(frame, y)

    assert verdicts
    assert all(default == tight == "mean_space_boundary" for default, tight in verdicts)


def test_a_binned_search_back_on_the_wall_after_its_restoration_ends_there() -> None:
    """A binned search that comes back to the same wall after its restoration ends there.

    At iteration 10 the one-step update reaches the wall; the restoration
    raises the penalties to an interior fit, and the next update steps to
    smoothing parameters whose maximum is on the wall again, while the
    updates' own state, a step behind, stays inside it for a few iterations.
    Restoring on every return cycled: at iterations 17, 25 and 33 of 40, and
    20 of 20 iterations without a criterion. The return holds the row the
    first restoration's boundary fit held, so the search ends there on the
    boundary before doubling, with no criterion, as master's ends (its final
    refit on the boundary), and the warning names the repeated rows.

    Mutation: restoring on every return runs out the default budget; without
    the repeated rows' stop the search doubles off the wall before it ends.
    """
    frame, y = _near_wall_book(5, 600, 50)
    model = _near_wall_model(6, discrete=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(frame, y)
    reml = model._reml_result

    assert reml.termination_reason == "mean_space_boundary"
    assert reml.stop_evidence["returned_after_restoration"]
    assert reml.stop_evidence["restoration_repeated_rows"]
    assert not reml.stop_evidence["restoration_no_lower_criterion"]
    assert reml.n_reml_iter < 20
    assert reml.objective is None
    assert model.result.termination_reason == "mean_space_boundary"
    assert any("on rows it held there before" in str(warning.message) for warning in caught)


def test_a_binned_search_on_a_new_wall_at_a_lower_criterion_restores_again() -> None:
    """A binned search that meets a new wall, and restores below its last criterion, goes on.

    2000 rows, 8 knots, seed 3. The restoration at iteration 1 lifts the search
    off the bootstrap's wall. At iteration 10 the one-step updates meet a wall
    on a row that restoration's boundary fit did not hold, and the restoration
    from it reaches a lower criterion, so the search restores and goes on, until
    it is back on that second wall's row (rule B, restored rows repeated).

    Mutation: one restoration per search ends the search at iteration 10.
    """
    frame, y = _near_wall_book(3, 2000, 50)
    model = _near_wall_model(8, discrete=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(frame, y, max_reml_iter=40)
    reml = model._reml_result

    assert reml.termination_reason == "mean_space_boundary"
    assert reml.stop_evidence["restoration_repeated_rows"]
    assert not reml.stop_evidence["restoration_no_lower_criterion"]
    assert reml.n_reml_iter > 10


def test_a_binned_restoration_no_lower_than_the_last_ends_the_search() -> None:
    """A binned search whose restoration reaches no lower criterion than the last ends on its wall.

    2000 rows, 8 knots, seed 5. Back on the wall on a row the first
    restoration's boundary fit did not hold, the search raises the penalties
    off it, but the restored criterion is not below the first restoration's by
    more than their rounding (rule A). The search ends at that wall's smoothing
    parameters on the boundary, with no criterion, as it ended with one
    restoration per search, inside the default budget.

    Mutation: accepting every restoration on a new wall runs the search on.
    """
    frame, y = _near_wall_book(5, 2000, 50)
    model = _near_wall_model(8, discrete=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(frame, y)
    reml = model._reml_result

    assert reml.termination_reason == "mean_space_boundary"
    assert reml.stop_evidence["restoration_no_lower_criterion"]
    assert not reml.stop_evidence["restoration_repeated_rows"]
    assert reml.n_reml_iter < 20
    assert reml.objective is None
    assert any("no lower REML score than before" in str(warning.message) for warning in caught)


def test_a_search_carries_no_wall_state_it_discards_to_the_constrained_maximum(
    monkeypatch,
) -> None:
    """A REML search's candidates and trials on the wall end at their verdict.

    Exact search on 1000 rows, 6 knots, seed 5: its first candidates and line
    searches meet the wall. A candidate there is restored from and a trial is
    rejected, so their states are discarded, and the active-set solve that
    would carry them to the constrained maximum is skipped. The search reaches
    the smoothing parameters it reaches with that solve, the REML optimum on
    the wall.

    Mutation: the active-set solve on every wall verdict runs on these solves.
    """
    import superglm.reml.direct as direct_reml

    fit = direct_reml.fit_irls_direct
    discarded_steps: list[int] = []

    def counted(**kwargs):
        profile = kwargs.get("profile")
        before = 0 if profile is None else profile.get("irls_wall_active_set_steps", 0)
        out = fit(**kwargs)
        phase = (kwargs.get("debug_context") or {}).get("phase")
        if profile is not None and phase in ("candidate", "line_search"):
            if out[0].termination_reason == "mean_space_boundary":
                discarded_steps.append(profile.get("irls_wall_active_set_steps", 0) - before)
        return out

    monkeypatch.setattr(direct_reml, "fit_irls_direct", counted)
    frame, y = _near_wall_book(5, 1000, 50)
    model = _near_wall_model(6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(frame, y)
    selected = model._reml_result.lambdas

    assert discarded_steps
    assert discarded_steps == [0] * len(discarded_steps)
    assert model._reml_result.termination_reason == "mean_space_wall_optimum"
    assert [math.log(selected["x"]), math.log(selected["z"])] == pytest.approx(
        [math.log(26.406153), math.log(23.774135)], abs=1e-3
    )


@pytest.mark.parametrize("seed", [2, 5])
def test_an_exact_search_whose_optimum_is_on_the_wall_stops_there_certified(seed: int) -> None:
    """An exact REML search whose criterion falls to the wall ends at its KKT point there.

    1000 rows, 8 knots, seeds 2 and 5. The criterion falls towards smoothing
    parameters where an event row's predictor reaches the wall, and the
    Newton step points past it: master's line search halved into it until
    every trial held the row, and the search ended ``line_search_failed``
    with the gradient 150 times its bar. The wall is the search's
    constraint: its steps stay inside the wall linearised by implicit
    differentiation, and its stop is the KKT test, the Lagrangian's gradient
    under the gradient bar and the decrease left by moving onto the wall
    under the objective's bar; on seed 5 the line search past the candidate
    then meets only the wall, and the test on the dead search's own bars
    ends it there. A step the wall projected reads no contraction rate, so
    the search keeps the order-1 Hessian. The published fit is interior and
    converged, and an independent check agrees: every fixed-smoothing fit
    0.05 and 0.2 away in log lambda, in eight directions, either holds a row
    on the wall (no criterion) or has a criterion no lower, within those
    bars.

    Mutation: without the linearised wall's step the search runs into the
    wall and ends ``line_search_failed``; without the KKT stop it never
    stops on the wall; the dead search's test on the candidate's bar ends
    seed 5 ``line_search_failed``; a rate read off projected steps takes
    seed 5 to the second-order Hessian.
    """
    frame, y = _near_wall_book(seed, 1000, 50)
    model = _near_wall_model(8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(frame, y)
    reml = model._reml_result
    evidence = reml.stop_evidence

    assert reml.termination_reason == "mean_space_wall_optimum"
    assert reml.converged
    assert evidence["test"] == "wall_kkt"
    assert evidence["wall_kkt_error"] < 1.0
    assert model._reml_profile["reml_w_correction_order"] == 1
    assert model.result.converged
    assert np.max(np.log(model.predict(frame))) < math.log1p(-1e-7)

    def criterion(rho: np.ndarray) -> float | None:
        fixed = SuperGLM(
            family="binomial",
            link="log",
            features={
                name: Spline(kind="cr", n_knots=8, lambda_policy=LambdaPolicy.fixed(math.exp(r)))
                for name, r in zip(("x", "z"), rho, strict=True)
            }
            | {"region": Categorical(base="first")},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed.fit_reml(frame, y)
        return fixed._reml_result.objective

    selected = np.log([reml.lambdas["x"], reml.lambdas["z"]])
    at_optimum = criterion(selected)
    assert at_optimum is not None
    assert at_optimum == pytest.approx(reml.objective, abs=evidence["objective_change_bar"])
    neighbours = [
        (step, criterion(selected + step * np.array([math.cos(angle), math.sin(angle)])))
        for step in (0.05, 0.2)
        for angle in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    ]
    interior = [(step, value) for step, value in neighbours if value is not None]
    assert len(interior) >= 4
    assert all(
        value >= at_optimum - step * evidence["gradient_bar"] - evidence["objective_change_bar"]
        for step, value in interior
    )


@pytest.mark.parametrize("alone", [False, True])
@pytest.mark.parametrize("direct_solve", ["auto", "structured"])
def test_a_structured_search_whose_optimum_is_on_the_wall_stops_there(
    direct_solve: str, alone: bool
) -> None:
    """A structured log-link binomial REML search whose optimum lies on the wall would fail its line search instead of matching the dense solver.

    Checks 40 random-effect levels (alone and beside a numeric slope) with mean near 0.9
    under both ``"auto"`` and ``"structured"``. Mutation: disabling ``wall_constrained`` or
    structured inner wall verdicts ends in ``line_search_failed``.
    """
    rng = np.random.default_rng(2)
    n, levels = 2_000, 40
    group = rng.integers(0, levels, n)
    probability = np.minimum(0.9 * np.exp(0.05 * rng.normal(size=levels))[group], 0.999)
    frame = pd.DataFrame({"g": group.astype(str), "x": rng.uniform(size=n)})
    y = (rng.uniform(size=n) < probability).astype(float)

    def fit(solver: str) -> SuperGLM:
        return SuperGLM(
            family="binomial",
            link="log",
            features={"g": RandomEffect()} | ({} if alone else {"x": Numeric()}),
            selection_penalty=0.0,
            direct_solve=solver,
        ).fit_reml(frame, y)

    dense, structured = fit("gram"), fit(direct_solve)
    assert structured.result.direct_backend == "structured"
    assert structured.result.converged
    assert structured._reml_result.termination_reason == "mean_space_wall_optimum"
    bar = structured._reml_result.stop_evidence["objective_change_bar"]
    assert structured._reml_result.objective == pytest.approx(
        dense._reml_result.objective, abs=2.0 * bar
    )
    np.testing.assert_allclose(structured.predict(frame), dense.predict(frame), rtol=1e-5)


def _along_the_wall_book(seed: int, rate: float = 0.9) -> tuple[pd.DataFrame, np.ndarray]:
    """Return 2,000 simulated binary rows across 40 groups near probability ``rate``, with two covariates and an idle factor."""
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 40, 2_000)
    probability = np.minimum(rate * np.exp(0.05 * rng.normal(size=40))[group], 0.999)
    frame = pd.DataFrame({"g": group.astype(str), "x0": rng.uniform(size=2_000)})
    y = (rng.uniform(size=2_000) < probability).astype(float)
    frame["x1"] = rng.uniform(size=2_000)
    frame["f"] = rng.choice(list("abcd"), 2_000)
    return frame, y


def _along_the_wall_fit(
    seed: int, features: dict, direct_solve: str = "auto", rate: float = 0.9, **search
) -> SuperGLM:
    frame, y = _along_the_wall_book(seed, rate)
    return SuperGLM(
        family="binomial",
        link="log",
        features=features | {"g": RandomEffect()},
        selection_penalty=0.0,
        direct_solve=direct_solve,
    ).fit_reml(frame, y, **search)


@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
@pytest.mark.parametrize(
    "seed, rate, criterion",
    [(2, 0.9, 695.361942), (4, 0.9, 652.552626), (6, 0.9, 574.622355), (22, 0.97, 314.056441)],
)
def test_a_search_whose_optimum_lies_along_the_wall_reaches_it(
    seed: int, rate: float, criterion: float, direct_solve: str
) -> None:
    """A log-link binomial REML fit with a random effect beside a curve near probability 1 would fail to converge or stop above its optimum on either solver route.

    ``criterion`` is the minimum found by SciPy's SLSQP on an independent NumPy
    Laplace objective with ``eta <= log(1 - 1e-7)`` on every event row.  Seeds 2,
    4, 6 and 22 exercise the two-gradient flatness check, the Lagrangian BFGS
    update, the second-order correction, and suppressing shoulder steps on the wall.
    """
    model = _along_the_wall_fit(seed, {"x0": Spline(k=8)}, direct_solve=direct_solve, rate=rate)

    assert model.result.direct_backend == direct_solve
    assert model.result.converged
    assert model._reml_result.termination_reason == "mean_space_wall_optimum"
    assert model._reml_result.objective == pytest.approx(criterion, abs=1.5e-4)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "seed, curves, options",
    [
        (10, 1, {"reml_tol": 1e-12}),
        (20, 2, {"rate": 0.97, "direct_solve": "gram"}),
        (18, 2, {"rate": 0.97}),
    ],
    ids=["tight", "corner", "held"],
)
def test_a_search_along_the_wall_still_ends_there(seed: int, curves: int, options: dict) -> None:
    """Pins convergence on the wall at tight ``reml_tol`` and on two-curve datasets near probability 1.

    Without scaling the slack reserve with ``reml_tol`` the tight-tolerance fit
    hits ``max_reml_iter``; without keeping ``pressing`` in corrections the
    two-curve corner fails its line search; without scaling the KKT linear
    programme by its bars the held-curve fit fails to stop.
    """
    model = _along_the_wall_fit(seed, {f"x{i}": Spline(k=8) for i in range(curves)}, **options)

    assert model.result.converged
    assert model._reml_result.termination_reason == "mean_space_wall_optimum"


def _beside_a_factor_fit(seed: int, weighted: bool, direct_solve: str) -> SuperGLM:
    """Fit a log-link binomial model with a curve, a factor and a 32-level random effect on 1,250 rows near probability 1."""
    rng = np.random.default_rng(108_000 + seed)
    group = rng.integers(32, size=1_250)
    x, _ = rng.random((2, 1_250))
    factor = rng.choice(list("abcd"), 1_250)
    weights = rng.uniform(0.4, 2.0, 1_250) if weighted else None
    eta = 0.061 * rng.normal(size=32)[group] + 0.041 * np.sin(5.5 * x)
    eta += 0.055 * (factor == "b") - 0.02 * (factor == "c")
    y = rng.binomial(1, np.minimum(0.965 * np.exp(eta), 0.999)).astype(float)
    features = {"x": Spline(k=8), "f": Categorical(base="a"), "g": RandomEffect()}
    frame = pd.DataFrame({"x": x, "f": factor, "g": group.astype(str)})
    return SuperGLM(
        family="binomial",
        link="log",
        features=features,
        selection_penalty=0.0,
        direct_solve=direct_solve,
        weight_semantics="case" if weighted else "prior",
    ).fit_reml(frame, y, sample_weight=weights)


@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
@pytest.mark.parametrize(
    "seed, weighted, criterion",
    [
        pytest.param(2, True, 243.690692, marks=pytest.mark.pins_behaviour),
        (5, False, 230.055522),
    ],
    ids=["long-correction", "curve-that-must-bend"],
)
def test_a_search_beside_a_factor_reaches_its_optimum_on_the_wall(
    seed: int, weighted: bool, criterion: float, direct_solve: str
) -> None:
    """A fit with a curve, a factor and a random effect near probability 1 would either jump to a suboptimal wall point or fail to find an interior start.

    ``criterion`` is the independent SLSQP minimum.  ``long-correction`` pins
    convergence to 243.690692 rather than jumping ~18 log units along a flat
    curve to 244.15; ``curve-that-must-bend`` requires raising curve penalties
    separately when raising every penalty together leaves no interior start.
    """
    model = _beside_a_factor_fit(seed, weighted, direct_solve)

    assert model.result.converged
    assert model._reml_result.termination_reason == "mean_space_wall_optimum"
    assert model._reml_result.objective == pytest.approx(criterion, abs=1.5e-4)


@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
def test_a_random_effect_held_on_the_wall_is_flat_along_it(direct_solve: str) -> None:
    """A random effect frozen as flat in the raw score would stop early while still improving the REML criterion along the wall.

    With twelve rows tied at the upper end of ``x``, the random effect's raw
    score is ~5e-5 while its Lagrangian gradient along the wall is ~1.7e-4.
    Judging held directions against ``hold_score_bar`` with the final
    multipliers brings both solver routes within 1e-4 of SLSQP's 523.477107.
    """
    rng = np.random.default_rng(4130)
    rng.beta(1.7, 2.1, 1_650)
    x = rng.uniform(0.0, 0.77, 1_650)
    x[-12:] = 1.0
    group = rng.integers(35, size=1_650)
    rng.normal(size=35)
    p = (0.67 + 0.29 * (1.0 - np.exp(-6.0 * x))) * np.exp(0.022 * rng.normal(size=35)[group])
    y = rng.binomial(1, np.minimum(p, 0.995)).astype(float)
    model = SuperGLM(
        family="binomial",
        link="log",
        features={"x": Spline(k=8), "g": RandomEffect()},
        selection_penalty=0.0,
        direct_solve=direct_solve,
    ).fit_reml(pd.DataFrame({"x": x, "g": group.astype(str)}), y)

    assert model._reml_result.termination_reason == "mean_space_wall_optimum"
    assert -1e-6 < model._reml_result.objective - 523.477107 < 1e-4


@pytest.mark.filterwarnings("ignore")
def test_a_refused_trial_no_held_row_explains_takes_the_shorter_step(monkeypatch) -> None:
    """A refused line-search trial where every linearised wall row stays inside would loop indefinitely if corrected instead of halved."""
    import superglm.reml.direct as direct

    asked = []

    def all_inside(wall, eta):
        asked.append(eta)
        assert len(asked) < 200, "the same trial is corrected for ever"
        return replace(wall, slack=np.full_like(wall.slack, 1e-9))

    monkeypatch.setattr(direct, "wall_at_trial", all_inside)
    _along_the_wall_fit(6, {"x0": Spline(k=8)})

    assert asked


def test_a_cap_that_moves_the_maximum_off_the_wall_is_fitted_there() -> None:
    """A factor with a relativity cap that pulls fitted probabilities off 1 would stay stuck unconverged on the wall after REML finishes.

    When the warm-started constrained refit ends at ``mean_space_boundary``, a
    cold refit reaches the interior maximum whose peak probability matches an
    independent NumPy Newton fit (``exp(-1.691e-3)``).
    """
    capped = Categorical(base="a", constraint=Constraint.fit.cap(None, 1.02))
    model = _along_the_wall_fit(9, {"x0": Spline(k=8), "f": capped})

    assert model._reml_result.termination_reason == "mean_space_wall_optimum"
    assert model.result.converged
    highest = float(np.max(model.predict(_along_the_wall_book(9)[0])))
    assert highest == pytest.approx(math.exp(-1.691e-3), abs=1e-5)


def test_a_refused_trial_is_brought_back_inside_the_wall() -> None:
    """Repeated second-order corrections on two curved active wall rows would pull one row far off its 1% slack target without the step's ``pressing`` gradient, preventing KKT convergence."""
    from superglm.reml.mean_space_wall import MeanSpaceWall, wall_at_trial, wall_step

    hessian, gradient, free = (
        np.array([[2.0, 0.3], [0.3, 1.0]]),
        np.array([-3.0, -2.0]),
        np.arange(2),
    )
    normals, cap = np.array([[0.02, -0.01], [-0.01, 0.02]]), math.log1p(-1e-7)
    wall = MeanSpaceWall(rows=np.array([3, 7]), normals=normals, slack=np.array([1e-4, 2e-4]))

    def eta_after(move):
        eta = np.full(9, -3.0)
        eta[wall.rows] = cap - wall.slack + normals @ move + np.array([0.02, 0.06]) * (move @ move)
        return eta

    move = wall_step(hessian, gradient, wall, free, np.zeros(2))
    assert np.all(eta_after(move)[wall.rows] > cap)
    pressing = gradient + hessian @ move
    for _ in range(4):
        at_trial = wall_at_trial(wall, eta_after(move))
        move = move + wall_step(hessian, pressing, at_trial, free, np.zeros(2))
    np.testing.assert_allclose(cap - eta_after(move)[wall.rows], 0.01 * wall.slack, rtol=0.1)


def test_the_wall_step_keeps_a_fraction_of_each_rows_slack() -> None:
    """The projected step is the Newton model's minimum inside the linearised wall, short of it.

    Two smoothing parameters, a model whose Newton step crosses the wall, and
    one row near it with slack 1e-4: the step is the QP minimiser, ``g + H d
    = -mu n`` with ``mu >= 0``, and spends 0.99 of that slack, to the QP's
    primal feasibility, so its full trial lands strictly inside, where the
    criterion exists; aiming at the cap itself lands each full trial in the
    cap band.

    Mutation: a fraction of 1 aims at the cap.
    """
    from superglm.reml.mean_space_wall import MeanSpaceWall, wall_crossed, wall_step

    hessian = np.array([[2.0, 0.3], [0.3, 1.0]])
    gradient = np.array([-1.0, 0.5])
    wall = MeanSpaceWall(
        rows=np.array([3, 7]),
        normals=np.array([[0.02, -0.01], [0.001, 0.001]]),
        slack=np.array([1e-4, 0.5]),
    )
    newton = -np.linalg.solve(hessian, gradient)
    free = np.array([0, 1])
    step = wall_step(hessian, gradient, wall, free, np.zeros(2))

    assert wall_crossed(wall, newton)
    assert step is not None
    # The first row is active, so its rise meets 0.99 of the slack only to the
    # QP's primal feasibility: its tolerance (1e-12) and a dot-product rounding
    # allowance, relative to the row's action max(|bound|, |n| @ |d|).
    rise, cap = wall.normals @ step, 0.99 * wall.slack
    action = np.maximum(cap, np.abs(wall.normals) @ np.abs(step))
    assert np.all(rise <= cap + (1e-12 + 8 * np.finfo(np.float64).eps) * action)
    assert np.all(rise < wall.slack)
    assert rise[0] == pytest.approx(0.99 * 1e-4, rel=1e-9)
    multiplier = -(gradient + hessian @ step) / wall.normals[0]
    assert multiplier[0] > 0.0
    assert multiplier[0] == pytest.approx(multiplier[1], rel=1e-9)


def test_a_step_the_wall_qp_declines_goes_the_fraction_of_the_way() -> None:
    """A step whose QP declines is cut to the fraction of the boundary on the linearised wall.

    The step's held part alone (a shoulder or bound move the QP cannot
    change) carries the first row 1.5 times past its slack, so the QP has no
    feasible point. The step as it is then goes the largest fraction of the
    way at which every rising row keeps 1 - 0.99 of its slack; a row the step
    lowers does not limit it. On the freMTPL2 exact book a step 4282 times
    past the slack went unprojected, and eight halvings all met the wall.

    Mutation: the full step.
    """
    from superglm.reml.mean_space_wall import (
        MeanSpaceWall,
        wall_crossed,
        wall_step,
        wall_step_length,
    )

    wall = MeanSpaceWall(
        rows=np.array([3, 7, 9]),
        normals=np.array([[0.02, 0.0], [0.001, 0.0004], [-0.01, 0.0]]),
        slack=np.array([1e-4, 5e-4, 1e-6]),
    )
    step = np.array([7.5e-3, 0.5])

    assert wall_crossed(wall, step)
    assert wall_step(np.eye(1), np.array([0.0, -1.0]), wall, np.array([1]), step * [1, 0]) is None
    length = wall_step_length(wall, step)
    assert length == pytest.approx(0.99 * 1e-4 / 1.5e-4, rel=1e-12)
    assert np.all(wall.normals @ (length * step) <= 0.99 * wall.slack * (1 + 1e-12))


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_the_wall_kkt_judges_a_bound_held_direction_with_the_walls_multiplier(side: str) -> None:
    """A direction its bound holds is judged one-sided with the wall's multiplier, not dropped.

    Two smoothing parameters, the second on its bound with an outward score
    of 0.25, one wall row of slack 1e-10 whose normal couples the two, and
    bars of 1e-6. Along the direction ``e1 + e2`` (lower) or ``e1 - e2``
    (upper) the step keeps the wall and the box, and ``V`` falls at 0.75 per
    unit: no KKT point. With the bound-held direction left out, the
    multiplier 1 cancelled the first score and the test passed at error
    1e-4. Judged jointly, the bound's multiplier absorbs only the outward
    sign, the best wall multiplier, 0.625, leaves 0.375 against both, and
    the test fails; an outward score of 1.5, which does absorb the
    multiplier 1, still passes.

    Mutation: dropping the bound-held direction passes the first case.
    """
    from superglm.reml.mean_space_wall import MeanSpaceWall, wall_kkt

    sign = 1.0 if side == "lower" else -1.0
    wall = MeanSpaceWall(
        rows=np.array([0]), normals=np.array([[1.0, -sign]]), slack=np.array([1e-10])
    )
    on_bound, none = np.array([False, True]), np.zeros(2, dtype=bool)
    lower, upper = (on_bound, none) if side == "lower" else (none, on_bound)
    judged = np.array([True, True])

    def judge(outward: float):
        point = wall_kkt(np.array([-1.0, sign * outward]), wall, judged, lower, upper, 1e-6, 1e-6)
        assert point is not None
        return point

    lagrangian, _, error, _ = judge(0.25)
    assert error > 1.0
    np.testing.assert_allclose(lagrangian, [-0.375, -sign * 0.375], rtol=1e-6)
    descent = np.array([1.0, sign])
    assert float(wall.normals[0] @ descent) <= 0.0
    assert float(np.array([-1.0, sign * 0.25]) @ descent) == pytest.approx(-0.75)
    assert judge(1.5)[2] < 1.0


def test_the_wall_step_keeps_the_smoothing_parameter_box() -> None:
    """The wall's QP keeps its step in the box, so clipping a trial to the box cannot cross the wall.

    ``rho = (-1e-4, -1)`` in the box ``[-5, 0]``, gradient ``(1, -2)``,
    Hessian ``[[2, -1], [-1, 1]]`` and one row with normal ``(-1, 1)`` and
    slack 1e-4. Without the box the QP's minimiser is ``(1, 1.000099)``:
    the box clips its first coordinate to 1e-4, and every one of the eight
    halvings the search tries then carries the row past the wall, which
    ends it ``line_search_failed`` beside an available descent step. With
    the box in the QP each trial is inside both, to the QP's primal
    feasibility, and the Newton model still falls.

    Mutation: the QP without the box rows crosses the wall on every trial.
    """
    from superglm.reml.mean_space_wall import MeanSpaceWall, wall_step

    rho, low, high = np.array([-1e-4, -1.0]), -5.0, 0.0
    gradient = np.array([1.0, -2.0])
    hessian = np.array([[2.0, -1.0], [-1.0, 1.0]])
    wall = MeanSpaceWall(
        rows=np.array([0]), normals=np.array([[-1.0, 1.0]]), slack=np.array([1e-4])
    )
    step = wall_step(
        hessian, gradient, wall, np.array([0, 1]), np.zeros(2), lower=low - rho, upper=high - rho
    )

    assert step is not None
    assert -(gradient @ step + 0.5 * step @ hessian @ step) > 0.0
    allowance = (1e-12 + 8 * np.finfo(np.float64).eps) * max(1.0, float(np.max(np.abs(rho))))
    cap = 0.99 * float(wall.slack[0])
    for halving in range(8):
        trial = np.clip(rho + 0.5**halving * step, low, high)
        np.testing.assert_allclose(trial, rho + 0.5**halving * step, rtol=0.0, atol=allowance)
        assert float(wall.normals[0] @ (trial - rho)) <= cap * (1.0 + 1e-9) + allowance


def test_a_search_whose_wall_qp_declines_takes_full_trials_inside_the_wall(monkeypatch) -> None:
    """With the wall's QP declining every step, the search's cut steps land their full trials inside.

    Seed 5, 1000 rows, 8 knots, the QP made to decline: each step that
    crosses the linearised wall is cut to the fraction of the boundary, and
    the first two iterations' full trials converge inside the wall, where
    the criterion exists.

    Mutation: without the cut, both full trials hold a row on the wall.
    """
    import superglm.reml.direct as direct_reml

    monkeypatch.setattr(direct_reml, "wall_step", lambda *args, **kwargs: None)
    fit = direct_reml.fit_irls_direct
    full_trials = []

    def spy(**kwargs):
        out = fit(**kwargs)
        context = kwargs.get("debug_context") or {}
        if context.get("phase") == "line_search" and context.get("line_search_iteration") == 1:
            full_trials.append(str(out[0].termination_reason))
        return out

    monkeypatch.setattr(direct_reml, "fit_irls_direct", spy)
    frame, y = _near_wall_book(5, 1000, 50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _near_wall_model(8).fit_reml(frame, y)

    assert full_trials[:2] == ["converged", "converged"]


@pytest.mark.pins_behaviour
def test_a_binned_restoration_goes_on_from_its_first_interior_fit(monkeypatch) -> None:
    """Pins master's binned restoration: each phase ends at the doubling's first interior fit.

    The search steps on from there, its Newton step reading the criterion's
    gradient and curvature. A trial placed inside the bracket by its ends
    (a golden-section point, tried on this branch and not on master) moved
    the freMTPL2 binned book onto a path that ended at a test deviance 6.10
    worse than master's; without it the book follows master's path.

    Mutation: the golden-section trial after the first interior fit.
    """
    import superglm.reml.discrete as discrete_reml

    fit = discrete_reml.fit_irls_direct
    phases: dict[int, list[str]] = {}

    def recorded(**kwargs):
        out = fit(**kwargs)
        context = kwargs.get("debug_context") or {}
        if context.get("phase") == "mean_space_restoration":
            phases.setdefault(context["reml_iteration"], []).append(out[0].termination_reason)
        return out

    monkeypatch.setattr(discrete_reml, "fit_irls_direct", recorded)
    frame, y = _near_wall_book(13, 4000, 100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _near_wall_model(10, discrete=True).fit_reml(frame, y, max_reml_iter=4)

    interior = [stops for stops in phases.values() if stops[-1] != "mean_space_boundary"]
    assert interior
    assert all(stops[:-1] == ["mean_space_boundary"] * (len(stops) - 1) for stops in interior)


@pytest.mark.pins_behaviour
def test_an_exact_search_seeds_from_its_bootstrap_maximum_on_the_wall() -> None:
    """Pins master's exact search on 2000 rows, 8 knots, seed 5, whose bootstrap ends on the wall.

    The bootstrap's coefficients seed the first smoothing parameters, so its
    wall state is carried to the constrained maximum, as every state a caller
    reads is; only states a search discards on the wall end at their verdict.
    The search ends at an interior criterion, as on master.

    Mutation: the bootstrap's state discarded seeds the search from where its
    verdict stopped, and the search ends on the boundary at the largest
    smoothing parameters the box allows, 1e10.
    """
    frame, y = _near_wall_book(5, 2000, 50)
    model = _near_wall_model(8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(frame, y)
    reml = model._reml_result

    assert reml.objective is not None
    assert max(reml.lambdas.values()) < 1e3


def test_the_relaxed_leverages_are_read_from_the_design_tables(monkeypatch) -> None:
    """The wall certificate's leverages come from the term-pair tables, within the tables' bound.

    ``a_i' H^-1 a_i`` on a design of two splines of integer-valued covariates,
    as a book's ages are, and a factor, against the dense rows' ``1 / sum W +
    (x_i - c)' V (x_i - c)``. The gather is within
    ``gamma_K m_i' |V| m_i`` (``_lookup_tables``: ``K = 3p + S + 2``, ``S = 1 +
    T + P`` the terms and term pairs a row sums, ``m_i = |x_i| + |c|``); the
    dense rows' centring and two products add ``gamma_(2p + 4)`` of the same.
    No design product is formed.

    Mutation: the slope inverse's square root applied by ``dm.matvec``, one
    product per coefficient.
    """
    from superglm._group_matrix._lookup_tables import lookup_plan
    from superglm._roundoff import gamma
    from superglm.solvers.centered_system import build_centered_system
    from superglm.solvers.irls_direct import _mean_space
    from superglm.solvers.rank import decompose_gram

    frame, y = _near_wall_book(14, 4000, 100)
    frame = frame.assign(x=(frame["x"] * 99.0).round(), z=(frame["z"] * 99.0).round())
    model = _near_wall_model(8, spline_penalty={"x": 1.0, "z": 1.0}, selection_penalty=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(frame, y)
    dm = model._dm
    plan = lookup_plan(dm)
    assert plan is not None and not plan.dense_columns.size
    rng = np.random.default_rng(0)
    W = rng.uniform(0.05, 1.0, dm.n)
    system = build_centered_system(
        dm=dm, W=W, z_off=rng.standard_normal(dm.n), penalty=np.eye(dm.p)
    )
    rank = decompose_gram(system.hessian)
    rows = np.ones(dm.n, dtype=bool)
    products: list[int] = []
    matvec = type(dm).matvec

    def counted(self, vector):
        products.append(1)
        return matvec(self, vector)

    monkeypatch.setattr(type(dm), "matvec", counted)
    leverage = _mean_space._relaxed_leverages(dm, system, rank, rows)
    monkeypatch.undo()

    dense = dm.row_subset(np.arange(dm.n)).toarray()
    inverse = rank.pseudo_inverse()
    centred = dense - system.mean_x
    reference = 1.0 / system.sum_w + np.einsum("ij,jk,ik->i", centred, inverse, centred)
    size = np.abs(dense) + np.abs(system.mean_x)
    summed = 1 + len(plan.terms) + plan.n_pairs
    bound = gamma(3 * dm.p + summed + 2 + 2 * dm.p + 4) * np.einsum(
        "ij,jk,ik->i", size, np.abs(inverse), size
    )

    assert not products
    assert np.all(np.abs(leverage - reference) <= bound)


def test_binomial_log_observed_weights_vanish_on_event_rows_and_take_the_table_path(
    monkeypatch,
) -> None:
    """Binomial/log observed weights are ``w (1 - y) mu / (1 - mu)^2`` and its eta-derivatives.

    Fisher's term plus the residual's cancels to rounding on an event row,
    whose curvature is zero; beside the wall the sum's rounding reaches about
    ``-1e-12`` in the weight and ``-6e-6`` in its second derivative. A signed
    weight sends the observed REML geometry to its chunked passes over the
    rows (14.4 s against 0.27 s for one freMTPL2 book geometry, the same
    ``log|H|``). With no row clipped the mean is ``e^eta`` and the closed form
    holds: every row within ``32 u`` of a 50-digit reference (``1 - mu`` is
    exact beside the wall), the event rows exactly zero, and a REML search's
    geometry forms no chunked Gram.

    Mutation: the general form, as before.
    """
    mpmath = pytest.importorskip("mpmath")
    from superglm.distributions import Binomial
    from superglm.links import LogLink
    from superglm.reml import observed_geometry

    rng = np.random.default_rng(3)
    n = 400
    eta = -np.concatenate([rng.exponential(2.0, n // 2), 10.0 ** rng.uniform(-8.0, -1.0, n // 2)])
    mu = np.exp(eta)
    y = (rng.random(n) < 0.3).astype(float)
    w = rng.uniform(0.1, 2.0, n)
    rows = observed_geometry._compute_observed_row_bundle(
        Binomial(), LogLink(), y, mu, eta, w, derivative_order=2
    )
    with mpmath.workdps(50):
        reference = np.empty((3, n))
        for i in range(n):
            mean = mpmath.mpf(mu[i])
            failure = 1 - mean
            weight = mpmath.mpf(w[i]) * (1 - mpmath.mpf(y[i])) * mean / failure**2
            reference[:, i] = [
                float(weight),
                float(weight * (1 + mean) / failure),
                float(weight * (1 + 4 * mean + mean**2) / failure**2),
            ]
    unit = np.finfo(np.float64).eps / 2.0
    for computed, exact in zip(rows, reference, strict=True):
        assert np.all(np.abs(computed - exact) <= 32.0 * unit * np.abs(exact))
    assert np.all(rows[0][y == 1.0] == 0.0)

    frame, response = _near_wall_book(3, 3000, 50)
    gram = observed_geometry.centered_gram_rhs
    formed: list[int] = []

    def counted(**kwargs):
        formed.append(1)
        return gram(**kwargs)

    monkeypatch.setattr(observed_geometry, "centered_gram_rhs", counted)
    model = _near_wall_model(8, spline_penalty={"x": 10.0, "z": 10.0}, selection_penalty=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(frame, response)

    assert model._reml_profile["reml_observed_geometry_s"] > 0.0
    assert not formed


@pytest.mark.parametrize("event_offset", [-0.003, -1e-5])
def test_a_zero_weight_rows_clip_does_not_change_the_observed_curvature(
    event_offset: float,
) -> None:
    """A zero-weight row's predictor does not decide the form of the observed weights.

    Six weighted rows, a slope and a random effect at lambda 1, the events
    just below the wall, and a seventh row of weight 0 whose offset is -1 or
    +1. At +1 its mean is clipped, so ``mu == e^eta`` failed on that row
    alone and the whole array took the general form, whose event-row
    curvature cancels only to rounding: the REML criterion moved from 4.949
    to -9.954 with the same coefficients, and at an event offset of -1e-5
    the observed mode was refused. A zero-weight row has zero curvature on
    either form, so the criterion is the same at both offsets.

    Mutation: deciding the form on every row, as before.
    """
    frame = pd.DataFrame({"x": [-1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0], "g": list("aaabbbb")})
    y = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    weights = np.array([1.0, 1.0, 6.0, 1.0, 1.0, 6.0, 0.0])
    objectives = []
    for zero_row_offset in (-1.0, 1.0):
        offset = np.array([event_offset, event_offset, -math.log(4.0)] * 2 + [zero_row_offset])
        model = SuperGLM(
            family="binomial",
            link="log",
            weight_semantics="frequency",
            features={"x": Numeric(), "g": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0))},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit_reml(frame, y, offset=offset, sample_weight=weights)
        objectives.append(model._reml_result.objective)

    assert objectives[1] == pytest.approx(objectives[0], rel=1e-10)


def test_a_certificate_its_newton_step_already_fails_forms_no_leverages(monkeypatch) -> None:
    """A certificate the Newton step alone shows will fail makes no pass over the rows.

    A row's leverage root is at least its step over the decrement
    (Cauchy-Schwarz in the relaxed Hessian's norm), and the error bound fails
    on a larger reach wherever it fails on a smaller one, so a bound that
    fails on those lower reaches fails on the leverages
    (``_certificate_may_hold``). Every attempt the screen skips fails on the
    exact leverages too, and the search is the same to the last bit with
    fewer leverage passes (0.4 s each on the freMTPL2 binomial/log book).

    Mutation: the leverages formed at every attempt.
    """
    from superglm.solvers.irls_direct import _mean_space

    screen, error, leverages = (
        _mean_space._certificate_may_hold,
        _mean_space._newton_point_error,
        _mean_space._relaxed_leverages,
    )
    frame, y = _near_wall_book(14, 4000, 100)

    def search(screened: bool) -> tuple[SuperGLM, int, list]:
        passes: list[int] = []
        pairs: list[list] = []
        inside = [False]

        def unscreened(eta, step, decrement):
            inside[0] = True
            try:
                pairs.append([screen(eta, step, decrement), "unread"])
            finally:
                inside[0] = False
            return True

        def bounded(eta, leverage, decrement):
            out = error(eta, leverage, decrement)
            if not inside[0] and pairs and pairs[-1][1] == "unread":
                pairs[-1][1] = out
            return out

        def counted(*args):
            passes.append(1)
            return leverages(*args)

        with monkeypatch.context() as patch:
            patch.setattr(_mean_space, "_relaxed_leverages", counted)
            if not screened:
                patch.setattr(_mean_space, "_certificate_may_hold", unscreened)
                patch.setattr(_mean_space, "_newton_point_error", bounded)
            model = _near_wall_model(8, spline_penalty={"x": 1.0, "z": 1.0}, selection_penalty=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit_reml(frame, y)
        return model, len(passes), pairs

    model, passes, _ = search(screened=True)
    unscreened_model, unscreened_passes, pairs = search(screened=False)
    skipped = [exact for may_hold, exact in pairs if not may_hold]

    assert skipped
    assert all(exact is None for exact in skipped)
    assert unscreened_passes - passes == len(skipped)
    result, unscreened = model._reml_result, unscreened_model._reml_result
    assert result.objective_history == unscreened.objective_history
    assert result.lambdas == unscreened.lambdas
    assert np.array_equal(model.result.beta, unscreened_model.result.beta)


def test_a_solve_creeping_to_the_wall_ends_on_its_verdict(monkeypatch) -> None:
    """A solve whose maximum is on the wall ends once that is certified, not when it reaches the cap.

    At a tolerance of 1e-12 the seed-14 fit never stops beside the wall:
    scoring creeps 20 iterations until the cap holds a row. Inside a REML
    search such a solve has no objective either way, so each line-search
    trial on the wall spent those iterations for nothing. Once the wall's
    screen has named the wall on three iterations in a row, the certified
    verdict ends the solve on the boundary.

    Mutation: reading the verdict only at a stop scores on to the cap.
    """
    import superglm.model.fit_ops as fit_ops

    fit = fit_ops.fit_irls_direct
    solved = []

    def in_search(*args, **kwargs):
        profile: dict = {}
        tight = kwargs | {"tol": 1e-12, "max_iter": 1000, "_published": False, "profile": profile}
        solved.append((fit(*args, **tight)[0], profile))
        return fit(*args, **kwargs)

    monkeypatch.setattr(fit_ops, "fit_irls_direct", in_search)
    frame, y = _near_wall_book(14, 4000, 100)
    model = _near_wall_model(
        10,
        spline_penalty={"x": 870.27306317891, "z": 1679.5880945670453},
        selection_penalty=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(frame, y)
    (result, profile), *_ = solved
    work = result.n_iter + sum(
        profile.get(key, 0) for key in ("irls_wall_verdict_steps", "irls_wall_certificates")
    )

    assert result.termination_reason == "mean_space_boundary"
    assert work <= 12


def test_binned_reml_scores_no_state_where_the_cap_holds_a_row(monkeypatch) -> None:
    """No binned objective is read where ``clip_mu`` caps a row's mean.

    Above ``eta = log(1 - 1e-7)`` the mean is capped and the clipped deviance
    is flat, so a state with a row there is read on a likelihood the model
    does not have. A cached trial carries no certificate, so the search
    refuses one as it refuses a trial past the wall; here a cached trial of
    the first line search lands at ``eta = -3.8e-8``.
    """
    import superglm.reml.discrete as discrete_reml
    from superglm.solvers.mode_score import linear_predictor

    frame, y = _near_wall_book(33, 4000, 100)
    objective = discrete_reml.reml_laml_objective
    largest_scored_eta: list[float] = []

    def spy(dm, distribution, link, groups, y, result, lambdas, weights, offset, **kwargs):
        scored = linear_predictor(dm, result, offset)
        largest_scored_eta.append(float(np.max(scored[weights > 0.0])))
        return objective(
            dm, distribution, link, groups, y, result, lambdas, weights, offset, **kwargs
        )

    monkeypatch.setattr(discrete_reml, "reml_laml_objective", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _near_wall_model(10, discrete=True).fit_reml(frame, y)

    assert largest_scored_eta
    assert max(largest_scored_eta) < math.log1p(-1e-7)


def test_binned_reml_pays_one_full_fit_where_full_fits_gain_nothing() -> None:
    """A binned search stops scoring refused steps on full fits after one is not taken.

    Here every dead line search's largest refused step has its maximum on the
    wall, so no full fit is ever taken; without the stop the search paid one
    cold fit per outer iteration, 16 in all, for the same end.
    """
    frame, y = _near_wall_book(5, 1000, 50)
    model = _near_wall_model(8, discrete=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(frame, y)

    assert model._reml_profile["reml_n_refused_trial_full_fits"] == 1


def test_a_full_fit_trial_the_structured_factor_refuses_is_a_refused_trial(monkeypatch) -> None:
    """A full-fit trial the structured factor refuses has no objective, as an exact trial has none.

    The search goes on without it rather than abort; the refusal is injected
    into the binned search's full-fit trials only.
    """
    import superglm.reml.discrete as discrete_reml
    from superglm import StructuredSolverError

    fit = discrete_reml.fit_irls_direct

    def refuse_full_fit_trials(**kwargs):
        if (kwargs.get("debug_context") or {}).get("phase") == "line_search_full_fit":
            raise StructuredSolverError("the structured factor refuses this trial")
        return fit(**kwargs)

    monkeypatch.setattr(discrete_reml, "fit_irls_direct", refuse_full_fit_trials)
    frame, y = _near_wall_book(5, 1000, 50)
    model = _near_wall_model(8, discrete=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(frame, y)

    assert model._reml_profile["reml_n_refused_trial_full_fits"] == 1
    assert model._reml_profile["reml_n_refused_structured_trials"] == 1


def _ceiling_rows() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Sol on #461: five grouped binomial rows with an interior mode at a moderate penalty.

    Each row of ``trials`` and ``events`` is an event row and a non-event row
    weighted by their counts; the last has no non-events.
    """
    x = [0.0, 1.0, 10.0, 11.0, 12.0]
    g = ["A", "A", "B", "B", "B"]
    trials = [100.0, 100.0, 100.0, 100.0, 1.0]
    events = [10.0, 10.0, 90.0, 90.0, 1.0]
    rows = [
        (xi, gi, response, weight)
        for xi, gi, n, e in zip(x, g, trials, events, strict=True)
        for response, weight in ((1.0, e), (0.0, n - e))
        if weight > 0.0
    ]
    frame = pd.DataFrame(rows, columns=["x", "g", "y", "w"])
    return frame[["x", "g"]], frame["y"].to_numpy(), frame["w"].to_numpy()


def _ceiling_fit(start: float) -> tuple[SuperGLM, list]:
    X, y, trials = _ceiling_rows()
    model = SuperGLM(
        family="binomial",
        link="log",
        direct_solve="gram",
        features={"x": Numeric(), "g": RandomEffect()},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y, sample_weight=trials, max_reml_iter=1, lambda2_init={"g": start})
    return model, caught


def test_a_boundary_at_the_ceiling_claims_only_the_parameters_tried() -> None:
    """Sol's P2 on #461: the restoration only raises penalties, so it cannot rule out an
    interior mode below them. Started at the ceiling the fit stops on the boundary and
    says so of the smoothing parameters it tried; started low the same model has an
    interior mode with a finite REML score.
    """
    ceiling, caught = _ceiling_fit(1e30)
    assert ceiling._reml_result.termination_reason == "mean_space_boundary"
    messages = [str(w.message) for w in caught if w.category is ConvergenceWarning]
    assert any("at the smoothing parameters the search tried" in m for m in messages)
    assert not any("every smoothing parameter" in m for m in messages)

    interior, _ = _ceiling_fit(0.1)
    assert interior._reml_result.termination_reason != "mean_space_boundary"
    assert float(np.max(interior.predict(_ceiling_rows()[0]))) < 0.95
    assert math.isfinite(interior._reml_result.objective)


def test_a_boundary_trace_row_is_strict_json(tmp_path, monkeypatch) -> None:
    """Sol's P3 on #461: the debug trace wrote a bare NaN for the undefined criterion."""
    import json

    from superglm._debug import get_debug_level, set_debug_level

    def refuse(token: str) -> float:
        raise ValueError(f"non-standard JSON token {token}")

    previous = get_debug_level()
    monkeypatch.setenv("SUPERGLM_DEBUG_DIR", str(tmp_path))
    set_debug_level(2)
    try:
        model, _ = _ceiling_fit(1e30)
    finally:
        set_debug_level(previous)
    assert model._reml_result.termination_reason == "mean_space_boundary"
    (trace,) = tmp_path.glob("*reml.jsonl")
    rows = [
        json.loads(line, parse_constant=refuse)
        for line in trace.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows and rows[-1]["objective_before"] is None
    assert rows[-1]["objective_after"] is None


_FACE_LAMBDA = 0.2
# Rows within this of the face are the active set; at _FACE_LAMBDA the face
# rows stop within about 1e-6 of zero and the next row sits near -0.77.
_FACE_BAND = 1e-2
# A boundary stop carries no mode certificate (MODE_CERTIFICATION_BAR, 1e-8,
# is the interior one), so its relative projected KKT residual is held to a
# hundred times that bar.
_KKT_BAR = 100 * MODE_CERTIFICATION_BAR


def _face_book(seed: int, n: int, ones: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Twelve levels of a random effect beside a slope, plus ``ones`` one-row levels whose row is an event.

    A one-row event level's coefficient would be ``1 / lambda = 5``
    (``_thin_event_levels``), past its row's distance ``|eta_0| < 2.4`` to the
    boundary, so at ``_FACE_LAMBDA`` the penalized maximum holds those rows at
    probability 1: a face of ``{beta : X beta < 0}``, not a stationary point.
    """
    rng = np.random.default_rng(seed)
    effect = np.random.default_rng(99).normal(0.0, 0.4, 12)
    g = rng.integers(0, 12, n)
    x = rng.uniform(size=n)
    y = (rng.uniform(size=n) < np.exp(-2.3 + x + effect[g])).astype(float)
    levels = [f"g{c:02d}" for c in g] + [f"s{j}" for j in range(ones)]
    frame = pd.DataFrame({"x": np.append(x, rng.uniform(size=ones)), "g": levels})
    return frame, np.append(y, np.ones(ones))


def _face_fit(monkeypatch: pytest.MonkeyPatch, **fit_kwargs) -> SuperGLM:
    """``fit_reml`` at ``_FACE_LAMBDA``, its search's solves stopped after two iterations.

    A search candidate can stop short of the face (``score_stagnated``)
    while the final refit at its smoothing parameters reaches it; the cap
    forces that order here, ending every candidate on its budget well inside.
    """
    import superglm.reml.direct as direct

    def short(*args, **kwargs):
        return fit_irls_direct(*args, **{**kwargs, "max_iter": 2})

    monkeypatch.setattr(direct, "fit_irls_direct", short)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={
            "x": Numeric(),
            "g": RandomEffect(lambda_policy=LambdaPolicy.fixed(_FACE_LAMBDA)),
        },
    )
    frame, y = _face_book(7, 1500, ones=4)
    model.fit_reml(frame, y, **fit_kwargs)
    return model


def test_reml_publishes_a_final_refit_on_the_boundary_as_not_converged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A final refit that stops on the face is the fit, published with its stop, on the log link too.

    A final observed-mode refit can reach a face its search candidates
    stopped short of.  It ends ``mean_space_boundary`` on a feasible, finite
    state, which the terminal gate admitted only under the identity link, so
    ``finalize_reml_fit`` raised ``ObservedModeNotConvergedError`` and
    installed no model; on a 45,000-row freMTPL2 sample that state beat the
    offset-only null by 3.4% on held-out rows.  The stop is forced here: the
    final refit's own feasible state is returned labelled
    ``mean_space_boundary``, whichever stop this BLAS's trajectory reached,
    and that state is what the model publishes.  Mutation check: restoring
    the identity-link-only gate in ``finalize_reml_fit`` (5f28e8e80) raises
    ``ObservedModeNotConvergedError``.
    """
    from dataclasses import replace

    import superglm.model.reml_finalize as reml_finalize
    from superglm import ConvergenceWarning

    forced = {}

    def on_the_face(*args, **kwargs):
        result, *rest = fit_irls_direct(*args, **kwargs)
        forced["result"] = replace(
            result, converged=False, termination_reason="mean_space_boundary"
        )
        return (forced["result"], *rest)

    monkeypatch.setattr(reml_finalize, "fit_irls_direct", on_the_face)
    with pytest.warns(ConvergenceWarning, match="boundary of the family's mean space"):
        model = _face_fit(monkeypatch)
    info = model.reml_diagnostics()
    assert info["converged"] is False
    assert info["terminal_refit_termination"] == "mean_space_boundary"
    np.testing.assert_array_equal(model.result.beta, forced["result"].beta)
    assert float(_eta(model).max()) < 0.0


def test_reml_final_refit_at_a_face_is_the_constrained_penalized_maximum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The published fit at the face is the constrained penalized maximum, whatever stop it reached.

    No interior mode exists at ``_FACE_LAMBDA`` (``_face_book``), so the fit
    is disclosed as not converged on every trajectory; which stop the final
    refit records (``mean_space_boundary``, ``score_stagnated``) is the
    trajectory's, and the forced test above owns the boundary stop's
    publication.  Optimality is checked on the indicator design ``D`` under
    ``D theta <= 0``, independently of any optimizer's success flag:

    - feasibility, ``max(eta) < 0``;
    - the projected KKT residual ``g + D_A' mu`` with ``mu >= 0`` (NNLS) on
      the rows within ``_FACE_BAND`` of the face, relative to each column's
      absolute score mass, is at most ``_KKT_BAR`` for both the published
      fit and the SLSQP reference;
    - the penalized objective ``f`` is convex, so the likelihood gap
      ``f(theta) - f(ref)`` is at most ``-mu' eta_A(theta) + r'(theta -
      ref)``, what the fit's stand-off inside the face costs, and at least
      ``mu_ref' eta_A(ref) + r_ref'(theta - ref)``, widened by the rounding
      of the two sums (``gamma_n`` times their absolute terms).  Convexity
      makes these hold at any point, so they check the oracle's evaluation
      and the face's multipliers; the residual bound is what tells a
      finished fit from an unfinished one.

    The published fit measured a relative residual of 7e-9 and the reference
    8e-8; an unfinished ``max_pirls_iter=2`` iterate measured 8e-4, and its
    training ``eta`` is 1.4e-3 from the reference against 1.2e-6 for the
    fit, which the 1e-4 ``eta`` bound tells apart.  The held-out rows hold
    no face level, so their deviance, within 6e-7 of the reference on the
    kernels measured, beats the null ``mean(y)``.  Mutation check: a final
    refit capped at two iterations (``max_iter=2`` in ``finalize_reml_fit``)
    fails the KKT and ``eta`` bounds.
    """
    from scipy.optimize import LinearConstraint, minimize, nnls

    from superglm import ConvergenceWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _face_fit(monkeypatch)
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)
    assert model.reml_diagnostics()["converged"] is False

    frame, y = _face_book(7, 1500, ones=4)
    names = sorted(set(frame["g"]))

    def design(rows: pd.DataFrame) -> np.ndarray:
        indicators = [(rows["g"].to_numpy() == name).astype(float) for name in names]
        return np.column_stack([np.ones(len(rows)), rows["x"].to_numpy(), *indicators])

    D = design(frame)

    def terms(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-row log-likelihood, its score in ``eta``, and the penalty's per-coefficient gradient."""
        eta = np.minimum(D @ theta, -1e-300)
        rows = np.where(y > 0.0, eta, np.log(-np.expm1(eta)))
        score = np.where(y > 0.0, 1.0, np.exp(eta) / np.expm1(eta))
        prior = np.zeros_like(theta)
        prior[2:] = _FACE_LAMBDA * theta[2:]
        return rows, score, prior

    def penalized(theta: np.ndarray) -> tuple[float, np.ndarray]:
        rows, score, prior = terms(theta)
        return -float(rows.sum()) + 0.5 * float(prior @ theta), prior - D.T @ score

    def kkt(theta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Largest relative projected residual, the face multipliers, and the residual vector."""
        rows, score, prior = terms(theta)
        gradient = prior - D.T @ score
        face = D @ theta > -_FACE_BAND
        mu, _ = nnls(D[face].T, -gradient)
        residual = gradient + D[face].T @ mu
        mass = np.abs(D).T @ np.abs(score) + np.abs(prior)
        return float(np.max(np.abs(residual) / mass)), mu, residual

    start = np.zeros(D.shape[1])
    start[0] = math.log(y.mean()) - 1.0
    reference = minimize(
        penalized,
        start,
        jac=True,
        method="SLSQP",
        constraints=[LinearConstraint(D, -np.inf, 0.0)],
        options={"ftol": 1e-14, "maxiter": 1000},
    ).x
    theta = np.concatenate([[model.result.intercept], model.result.beta])
    np.testing.assert_allclose(D @ theta, _eta(model), rtol=0.0, atol=64 * _U)

    assert float(np.max(D @ theta)) < 0.0
    fit_residual, mu, r = kkt(theta)
    reference_residual, mu_ref, r_ref = kkt(reference)
    assert fit_residual <= _KKT_BAR
    assert reference_residual <= _KKT_BAR

    def objective_rounding(point: np.ndarray) -> float:
        rows, _, prior = terms(point)
        n = rows.size + point.size
        return n * _U / (1 - n * _U) * (float(np.abs(rows).sum()) + float(np.abs(prior @ point)))

    eta_fit, eta_ref = D @ theta, D @ reference
    on_face, on_face_ref = eta_fit > -_FACE_BAND, eta_ref > -_FACE_BAND
    gap = penalized(theta)[0] - penalized(reference)[0]
    slack = objective_rounding(theta) + objective_rounding(reference)
    assert gap <= -float(mu @ eta_fit[on_face]) + float(r @ (theta - reference)) + slack
    assert gap >= float(mu_ref @ eta_ref[on_face_ref]) + float(r_ref @ (theta - reference)) - slack

    assert float(np.max(np.abs(eta_fit - eta_ref))) <= 1e-4
    held_out, y_held_out = _face_book(8, 2000, ones=0)

    def deviance(mu: np.ndarray) -> float:
        return -2.0 * float(np.sum(np.where(y_held_out > 0.0, np.log(mu), np.log1p(-mu))))

    published = deviance(model.predict(held_out))
    assert abs(published - deviance(np.exp(design(held_out) @ reference))) <= 1e-6 * published
    assert published < deviance(np.full(len(y_held_out), y.mean()))


@pytest.mark.parametrize("stop", ["max_iter", "nonfinite_deviance"])
def test_reml_still_tells_an_unfinished_final_refit_from_a_failed_one(
    monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """The boundary's admission takes nothing else with it, at the same face.

    A final refit out of iterations short of the face (``max_pirls_iter=2``)
    is published, disclosed as that stop; one whose deviance went non-finite
    (forced) is still refused, as every structural failure is.
    """
    from dataclasses import replace

    import superglm.model.reml_finalize as reml_finalize
    from superglm import ConvergenceWarning

    if stop == "nonfinite_deviance":

        def failed(*args, **kwargs):
            result, *rest = fit_irls_direct(*args, **kwargs)
            return (replace(result, converged=False, termination_reason=stop), *rest)

        monkeypatch.setattr(reml_finalize, "fit_irls_direct", failed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ObservedModeNotConvergedError, match="did not converge"):
                _face_fit(monkeypatch)
        return
    with pytest.warns(ConvergenceWarning, match="'max_iter'.*larger max_pirls_iter"):
        model = _face_fit(monkeypatch, max_pirls_iter=2)
    info = model.reml_diagnostics()
    assert info["converged"] is False
    assert info["terminal_refit_termination"] == "max_iter"


def test_reml_says_a_final_refit_stopped_short_of_the_wall_its_maximum_is_on() -> None:
    """A final refit whose maximum is on the wall but whose coefficients stopped short says so.

    Its verdict is ``mean_space_boundary`` with
    ``mean_space_boundary_unresolved``: the relaxed problem's maximum is on
    the wall, while the returned rows sit below the cap (a binned fit with
    ``max_pirls_iter=6`` returned a largest log prediction of -4.8e-6, the
    cap at about -1e-7). The warning said the fit stopped on the boundary;
    it now says it stopped short of it and that a larger ``max_pirls_iter``
    carries it there. A refit that holds rows in the band ``clip_mu`` caps
    probabilities in names that band, and says whether the likelihood read
    without the cap placed the maximum in it or on the boundary. The verdicts
    are forced on the result the warning reads.

    Mutation: reading every boundary verdict as one the coefficients hold.
    """
    from superglm.diagnostics.convergence import reml_nonconvergence_message

    def message(unresolved: bool, verdict: bool = False) -> str:
        refit = SimpleNamespace(
            mean_space_boundary_unresolved=unresolved,
            mean_space_wall_verdict=verdict,
            truncated_directions=(),
            mean_space_boundary_rows=0 if unresolved else 1,
        )
        reml = SimpleNamespace(
            converged=False,
            termination_reason="fixed_lambdas",
            n_reml_iter=1,
            terminal_refit_termination="mean_space_boundary",
            pirls_result=refit,
        )
        text = reml_nonconvergence_message(reml)
        assert text is not None
        return text

    short = message(True)
    assert "stopped short of the boundary" in short
    assert "larger max_pirls_iter" in short
    assert "within 1e-7 of 0 or 1" not in short
    held = message(False)
    assert "within 1e-7 of 0 or 1" in held
    assert "without establishing whether the maximum" in held
    assert "stopped short" not in held
    found = message(False, verdict=True)
    assert "established that the maximum lies inside that band or on the boundary" in found
    assert "stopped short" not in found


def _offset_fit(offset: float, *, plain: bool, direct_solve: str) -> SuperGLM:
    """Sol's #431 (c) fixture: an interior optimum, probabilities 0.16 to 0.69."""
    rng = np.random.default_rng(2)
    n = 300
    x = rng.uniform(-1.0, 1.0, n)
    g = np.tile(np.arange(30), 10)
    y = (rng.random(n) < 0.4).astype(np.float64)
    X = pd.DataFrame({"x": x, "g": [f"g{c:02d}" for c in g]})
    level = (
        Categorical(base="first") if plain else RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0))
    )
    model = SuperGLM(
        family="binomial",
        link="log",
        direct_solve=direct_solve,
        selection_penalty=0.0,
        features={"x": Numeric(), "g": level},
    )
    if plain:
        model.fit(X, y, offset=np.full(n, offset))
    else:
        model.fit_reml(X, y, offset=np.full(n, offset))
    return model


@pytest.mark.parametrize("direct_solve", ["auto", "gram"])
def test_a_positive_offset_starts_inside_the_mean_space(direct_solve: str) -> None:
    """A constant offset of +2 moves the intercept by -2, not the fit to the boundary (#431 c).

    The default intercept is chosen before the offset, so every row started
    at ``eta >= 0``, outside the space, and the fit ended "no interior
    maximum" (fit_reml) or unconverged at the boundary (fit).  The start is
    now lowered into the space, and the offset fit is a certified mode of the
    same problem: its REML criterion agrees with the no-offset fit's within
    the error the certificate allows each, ``reml_tol (1 + |V|)``, and a plain
    fit's deviance within the deviance stop's own ``tol |D|`` each.
    """
    for plain in (False, True):
        base = _offset_fit(0.0, plain=plain, direct_solve=direct_solve)
        shifted = _offset_fit(2.0, plain=plain, direct_solve=direct_solve)
        assert shifted.result.converged
        assert shifted.result.termination_reason == "converged"
        eta = shifted._dm.matvec(shifted.result.beta) + shifted.result.intercept + 2.0
        assert float(eta.max()) < 0.0
        if plain:
            deviances = [float(base.result.deviance), float(shifted.result.deviance)]
            bound = 2.0 * base._tol * max(abs(d) for d in deviances)
            assert abs(deviances[1] - deviances[0]) <= bound
        else:
            objectives = [float(base._reml_result.objective), float(shifted._reml_result.objective)]
            tolerance = float(base._reml_profile["reml_tol_resolved"])
            assert abs(objectives[1] - objectives[0]) <= 2.0 * tolerance * (
                1.0 + abs(objectives[0])
            )


def _two_level_fit(offset_a: float, offset_b: float, direct_solve: str) -> SuperGLM:
    """Two Categorical levels, one event and one non-event each: both MLE probabilities 1/2."""
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features={"g": Categorical(base="first")},
    )
    model.fit(
        pd.DataFrame({"g": ["a", "a", "b", "b"]}),
        np.array([0.0, 1.0, 0.0, 1.0]),
        offset=np.array([offset_a, offset_a, offset_b, offset_b]),
        record_diagnostics=True,
    )
    return model


def _assert_at_the_two_level_mle(model: SuperGLM, offset_a: float, offset_b: float) -> None:
    """Converged, with both levels at ``log(1/2)`` within what the deviance stop resolves.

    The deviance stop is ``|D - D_prev| < tol (|D_prev| + 1)``
    (``_irls_objective_relative_change``).  Each level's deviance ``-2 eta - 2
    log(1 - e^eta)`` has curvature 4 at its maximum, where Fisher scoring's
    curvature equals the observed one (``2p/(1-p) = p/(1-p)^2`` at ``p =
    1/2``), so the iteration contracts at least by half near it and the excess
    left after the stop is at most the last change.  A level ``delta`` from its
    maximum carries an excess ``2 delta^2``, so ``delta <= sqrt(tol (|D_prev|
    + 1) / 2)``, within ``sqrt(tol |D|)`` at ``|D| = 8 log 2 >= 1``.
    """
    assert model.result.converged
    assert model.result.termination_reason == "converged"
    offset = np.array([offset_a, offset_a, offset_b, offset_b])
    eta = model._dm.matvec(model.result.beta) + model.result.intercept + offset
    bound = np.sqrt(model._tol * abs(float(model.result.deviance)))
    assert float(np.max(np.abs(eta - np.log(0.5)))) <= bound


@pytest.mark.parametrize("direct_solve", ["auto", "gram"])
def test_a_lowered_start_reaches_a_trial_inside_the_space(direct_solve: str) -> None:
    """Sol's #437 fixture: the first step lies past the ordinary 20 halvings.

    With offsets -16 and +1.3 the lowered start puts level a at eta ~ -18 and
    the Fisher proposal moves it by ~3e7, so only a fraction below ~6e-7 of
    the step stays inside ``eta < 0``: past 2^-20.  Backtracking reaches the
    fraction to the boundary instead of rejecting the step, and the fit
    reaches the maximum.  The halvings above the boundary are refused
    without being evaluated (``irls_state.mean_space_first_halving``): the
    proposal and one trial, at the depth #437 reached through 21 trials
    outside the space.
    """
    model = _two_level_fit(-16.0, 1.3, direct_solve)
    first = model.result.iteration_log[0]
    assert first.step_halvings > 20
    assert first.trials_attempted == 2
    _assert_at_the_two_level_mle(model, -16.0, 1.3)


def test_a_fit_creeping_to_the_boundary_evaluates_no_refused_halving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A small analogue of #431's blhi: exposure offsets, eta <= -2.4, a random effect, REML.

    The offset lowers the start, and in inner solves at some smoothing
    parameters the clipped Fisher proposal keeps landing just above the
    boundary: each step then has to stop short of it, and the iterate creeps
    towards ``eta = 0``.  Halving from the full step evaluated every fraction
    above the boundary first, up to ``floor(log2(1 / t)) + 21`` states per
    step (188 at most here on #437's merge, 17,578 in all).  With those
    refused unevaluated, a line search evaluates the proposal and at most
    ``max_halving + 2`` trials: the depths from the first inside the space to
    the extended budget's limit, ``max_halving`` past the first depth below
    the computed fraction ``t``, which the first inside precedes by at most
    one (the trial at ``2^-j >= t`` is outside but for rounding).  The fit
    converges.  The creep is met from the near-unpenalized bootstrap (1238
    refused halvings skipped); the random effect's own seed, its levels' mean
    information, takes inner solves that meet none, so the bootstrap is held
    at 1e-4.
    """
    import superglm.reml.direct as direct
    import superglm.solvers.irls_direct._search as irls_direct_search
    from superglm.solvers.irls_state import _select_irls_trial

    decisions = []

    def counted(**kwargs):
        decision = _select_irls_trial(**kwargs)
        decisions.append(decision)
        return decision

    monkeypatch.setattr(irls_direct_search, "_select_irls_trial", counted)
    monkeypatch.setattr(
        direct,
        "bootstrap_seed_lambdas",
        lambda penalties, *_args, **_kwargs: {pc.name: 1e-4 for pc in penalties},
    )
    rng = np.random.default_rng(3)
    n, levels = 800, 10
    X = pd.DataFrame({"s0": rng.uniform(size=n), "s1": rng.uniform(size=n)})
    X["f"] = rng.integers(0, 4, n).astype(str)
    X["g"] = rng.integers(0, levels, n).astype(str)
    exposure = rng.uniform(0.5, 8.0, n)
    eta = -2.5 - X["s0"] ** 2 - 0.8 * X["s1"] + rng.normal(0.0, 0.1, levels)[X["g"].astype(int)]
    y = (rng.uniform(size=n) < exposure * np.exp(np.minimum(eta, -2.4))).astype(float)
    model = SuperGLM(
        family="binomial",
        link="log",
        features={
            "s0": Spline(k=6),
            "s1": Spline(k=6),
            "f": Categorical(),
            "g": RandomEffect(),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(X, y, offset=np.log(exposure))
    assert model._reml_result.converged
    max_halving = 20  # irls_direct's ordinary budget
    assert max(decision.trials_attempted for decision in decisions) <= 1 + max_halving + 2
    assert sum(decision.skipped for decision in decisions) > 0


@pytest.mark.parametrize("direct_solve", ["auto", "gram"])
@pytest.mark.parametrize("depth", range(20, 41))
def test_a_level_below_the_clip_floor_is_not_a_converged_fit(direct_solve: str, depth: int) -> None:
    """Sol's #437 fixture over offsets -20 to -40: no stop on the flat clipped deviance.

    The lowered start puts level a below ``clip_mu``'s floor ``1e-7``, where
    the clipped deviance is flat in ``eta``.  A step that leaves the level
    there changed nothing the deviance stop can see, which reported a wrong
    fit as converged at -35 and -40 (probabilities ``1e-7`` and 1/2,
    deviance 35.0088).  A stop is accepted only where the binomial/log score
    certifies it, so the fit goes on to the maximum.  Master returns these
    fits unconverged from an infeasible start, with a "probability" of 1.83.
    """
    model = _two_level_fit(-float(depth), 1.3, direct_solve)
    _assert_at_the_two_level_mle(model, -float(depth), 1.3)


def _three_row_fit(y, offset, weights, direct_solve: str) -> SuperGLM:
    """Sol's #437 fixture: two levels of three rows, the first with its own offset and weight."""
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        weight_semantics="frequency",
        features={"g": Categorical(base="first")},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FractionalFrequencyWeightWarning)
        model.fit(
            pd.DataFrame({"g": ["a", "a", "a", "b", "b", "b"]}),
            np.tile(np.asarray(y, dtype=float), 2),
            offset=np.tile(np.asarray(offset, dtype=float), 2),
            sample_weight=np.tile(np.asarray(weights, dtype=float), 2),
        )
    return model


def _common_rows(model: SuperGLM, offset) -> np.ndarray:
    """Each level's probability on its two rows at the common offset."""
    eta = model._dm.matvec(model.result.beta) + model.result.intercept
    return np.exp(eta + np.tile(np.asarray(offset, dtype=float), 2))[[1, 4]]


# Both three-row fixtures have a common-row probability near 1/2 at their
# maximum, where the six rows' scores sum in size to under 4.001 and each
# level's score falls by more than 1.99 per unit of its shift (the common
# non-event's observed curvature p / (1 - p)^2 = 2).  The certificate holds the
# intercept's score within bar sum|s| and level b's centred score within
# bar sum|s| / 2, so each level's score is within 2.5 bar sum|s| and its log
# probability within 2.5 bar 4.001 / 1.99 < 5.1 bar of the maximum.
_THREE_ROW_LOG_P_BOUND = 5.1 * MODE_CERTIFICATION_BAR


@pytest.mark.parametrize("direct_solve", ["auto", "gram"])
def test_a_clipped_non_event_row_does_not_certify_a_stop(direct_solve: str) -> None:
    """Sol's #437 fixture: a non-event of weight 1e14 per level at offset -30, the rest at +10.

    The heavy rows sit far below ``clip_mu``'s floor, where each adds a flat
    ``-2 w log(1 - 1e-7) ~ 2e7`` to the clipped deviance: that constant made
    the relative deviance stop pass after one step, at a common-row
    probability of 0.049.  The maximum solves the level's score equation ``1 -
    p / (1 - p) - w q / (1 - q) = 0``, ``q = p e^-40``: ``p = 0.4999468955724079``
    (Sol's 70-digit oracle).  The stop is accepted only on the binomial/log
    score, so the fit goes on to it.
    """
    offset = [-30.0, 10.0, 10.0]
    model = _three_row_fit([0, 0, 1], offset, [1e14, 1, 1], direct_solve)
    assert model.result.converged
    assert model.result.termination_reason == "converged"
    p_star = 0.4999468955724079
    assert np.max(np.abs(np.log(_common_rows(model, offset) / p_star))) <= _THREE_ROW_LOG_P_BOUND


@pytest.mark.parametrize("direct_solve", ["auto", "gram"])
def test_an_optimum_beside_a_negligible_event_row_is_certified(direct_solve: str) -> None:
    """Sol's #437 fixture: an event of weight 1e-12 per level at offset -20, the rest at +1.3.

    The light row sits below ``clip_mu``'s floor, and the stop refused while
    any event row did ran to max_iter at the maximum.  The certificate weighs
    the row's score ``1e-12`` against the whole score instead, and accepts
    the maximum ``p / (1 - p) = 1 + 1e-12``; the same model with every offset
    shifted by -2 starts inside and reaches the same probabilities.
    """
    p_star = (1.0 + 1e-12) / (2.0 + 1e-12)
    for offset in ([-20.0, 1.3, 1.3], [-22.0, -0.7, -0.7]):
        model = _three_row_fit([1, 0, 1], offset, [1e-12, 1, 1], direct_solve)
        assert model.result.converged
        assert model.result.termination_reason == "converged"
        p = _common_rows(model, offset)
        assert np.max(np.abs(np.log(p / p_star))) <= _THREE_ROW_LOG_P_BOUND


def _event_row_below_the_floor(shift: float, direct_solve: str):
    """claude's #437 fixture: 200 rows at offset +2 and one event row at offset -25."""
    rng = np.random.default_rng(0)
    x = np.append(rng.uniform(-1.0, 1.0, 200), 0.3)
    y = np.append((rng.uniform(size=200) < 0.2).astype(np.float64), 1.0)
    offset = np.append(np.full(200, 2.0), -25.0) + shift
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features={"x": Numeric()},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        model.fit(pd.DataFrame({"x": x}), y, offset=offset)
    eta = model._dm.matvec(model.result.beta) + model.result.intercept + offset
    return model, x, y, eta


def _log_binomial_maximum(design: np.ndarray, y: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """The unpenalized log-binomial maximum by Newton's method on the exact score and information.

    The test's own reference: score ``y - (1 - y) e^eta / (1 - e^eta)``,
    observed information ``(1 - y) e^eta / (1 - e^eta)^2``, steps halved
    until every ``eta < 0``, from an intercept inside the space.
    """
    theta = np.zeros(design.shape[1])
    theta[0] = -1.0 - float(np.max(offset))
    for _ in range(200):
        eta = design @ theta + offset
        odds = np.exp(eta) / -np.expm1(eta)
        score = design.T @ (y - (1.0 - y) * odds)
        information = design.T @ (((1.0 - y) * odds / -np.expm1(eta))[:, None] * design)
        step = np.linalg.solve(information, score)
        fraction = 1.0
        while np.any(design @ (theta + fraction * step) + offset >= 0.0):
            fraction /= 2.0
        theta = theta + fraction * step
        if np.max(np.abs(fraction * step)) <= 4.0 * _EPS * (1.0 + np.max(np.abs(theta))):
            break
    return theta


def _certified_eta_bound(design: np.ndarray, y: np.ndarray, offset: np.ndarray, theta) -> float:
    """How far a certified fit's eta can sit from the maximum ``theta``.

    The certificate holds the intercept's score within ``bar sum|s|`` and a
    centred slope's within ``bar`` times its scale, at most ``2 sum|s|`` for a
    column in ``[-1, 1]``; back in raw coordinates each score is within ``4
    bar sum|s|``.  The coefficients then move by at most ``|g| /
    lambda_min`` of the observed information, and each row's eta by ``|(1,
    x)|`` times that: ``sqrt(k) sqrt(k) 4 bar sum|s| / lambda_min`` for ``k``
    coefficients, doubled for the curvature's change along the way.
    """
    eta = design @ theta + offset
    odds = np.exp(eta) / -np.expm1(eta)
    score_size = float(np.sum(np.abs(y - (1.0 - y) * odds)))
    information = design.T @ (((1.0 - y) * odds / -np.expm1(eta))[:, None] * design)
    smallest = float(np.linalg.eigvalsh(information)[0])
    k = design.shape[1]
    return 2.0 * k * 4.0 * MODE_CERTIFICATION_BAR * score_size / smallest


@pytest.mark.parametrize("direct_solve", ["auto", "gram"])
def test_an_event_row_below_the_floor_reaches_the_models_maximum(direct_solve: str) -> None:
    """claude's #437 fixture: the event row's score is ``w y = 1`` wherever its mean is.

    Below ``clip_mu``'s floor Fisher scoring weights the row by ``mu'^2 /
    V(1e-7)`` and credits it with ``exp(eta) / 1e-7`` (about 4e-6) of its
    score, so scoring settles on the maximum without the row, 0.13 standard
    errors from the model's.  Master certified that state on both offsets;
    dbeaf5a3 refused both and ended ``score_stagnated``.  The refused,
    stalled stop now hands the iteration to Newton's method on the observed
    information and the true score, its steps judged on the true deviance,
    and both fits reach the model's maximum: certified, and within the
    certificate's bound of a direct Newton solve of the exact score.
    """
    rng = np.random.default_rng(0)
    x = np.append(rng.uniform(-1.0, 1.0, 200), 0.3)
    design = np.column_stack([np.ones_like(x), x])
    etas = []
    bound = 0.0
    for shift in (0.0, -1.0):
        model, _, y, eta = _event_row_below_the_floor(shift, direct_solve)
        assert model.result.converged
        assert model.result.termination_reason == "converged"
        offset = np.append(np.full(200, 2.0), -25.0) + shift
        theta = _log_binomial_maximum(design, y, offset)
        bound = _certified_eta_bound(design, y, offset, theta)
        assert np.max(np.abs(eta - (design @ theta + offset))) <= bound
        etas.append(eta)
    assert np.max(np.abs(etas[0] - etas[1])) <= 2.0 * bound


@pytest.mark.parametrize("constrained", [False, True])
def test_newton_steps_run_on_the_dense_and_constrained_routes(constrained: bool) -> None:
    """claude's event-row fixture through ``fit_irls_direct``, with and without ``beta >= 0``.

    The unconstrained fit takes the dense route's increment step; with a
    hard constraint it takes the QP route, whose Newton system carries the
    score in its right-hand side.  Both must run Newton iterations (the
    profile counts them) and reach the model's maximum, the constraint
    inactive there (the slope is positive).
    """
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.types import GroupSlice, LinearConstraintSet

    rng = np.random.default_rng(0)
    x = np.append(rng.uniform(-1.0, 1.0, 200), 0.3)
    y = np.append((rng.uniform(size=200) < 0.2).astype(np.float64), 1.0)
    offset = np.append(np.full(200, 2.0), -25.0)
    groups = [
        GroupSlice(
            "x",
            0,
            1,
            constraints=LinearConstraintSet(A=np.eye(1), b=np.zeros(1)) if constrained else None,
            monotone_engine="qp" if constrained else None,
        )
    ]
    profile: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, _ = fit_irls_direct(
            DesignMatrix([DenseGroupMatrix(x[:, None])], n=201, p=1),
            y,
            np.ones(201),
            Binomial(),
            LogLink(),
            groups,
            lambda2=0.0,
            offset=offset,
            weight_semantics="frequency",
            profile=profile,
            record_diagnostics=True,
        )
    assert result.converged
    assert result.mean_space_true_mode
    assert profile["irls_mean_space_newton_iters"] > 0
    # the stop rule that decided is the one published: the true-score
    # certificate's score against its bar, on the iteration log and profile
    last = result.iteration_log[-1]
    assert last.convergence_criterion == "mean_space_mode_score"
    assert last.convergence_tolerance == MODE_CERTIFICATION_BAR
    assert last.convergence_value <= last.convergence_tolerance
    assert profile["irls_mode_rule"] == "mean_space_mode_score"
    assert profile["irls_mode_score"] <= profile["irls_mode_bar"] == MODE_CERTIFICATION_BAR
    design = np.column_stack([np.ones_like(x), x])
    theta = _log_binomial_maximum(design, y, offset)
    eta = x * result.beta[0] + result.intercept + offset
    assert np.max(np.abs(eta - (design @ theta + offset))) <= _certified_eta_bound(
        design, y, offset, theta
    )


def test_the_iteration_diagnostics_read_fishers_weights_on_a_newton_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The extrema, their rows and the debug row come from the weights ``w_ratio`` is formed on.

    A Newton iteration's working weights are the observed information's; the
    ratio, the separation backstop and the logged extrema all read Fisher's.
    """
    import superglm.solvers.irls_direct._recorder as recorder_module
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.solvers.pirls import _extreme_weight_indices, _positive_working_weight_stats
    from superglm.types import GroupSlice

    rows: list[dict] = []

    class Level2:
        enabled_level = 2

        def append_jsonl(self, name: str, payload: dict) -> None:
            rows.append(payload)

    seen: list[tuple] = []
    original = recorder_module._IRLSDirectRecorder.iteration

    def spy(self, fit, it):
        seen.append((fit.working_rows.weights.copy(), fit.W.copy(), fit.newton_score is not None))
        return original(self, fit, it)

    monkeypatch.setattr(recorder_module._IRLSDirectRecorder, "iteration", spy)
    rng = np.random.default_rng(0)
    x = np.append(rng.uniform(-1.0, 1.0, 200), 0.3)
    y = np.append((rng.uniform(size=200) < 0.2).astype(np.float64), 1.0)
    offset = np.append(np.full(200, 2.0), -25.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, _ = fit_irls_direct(
            DesignMatrix([DenseGroupMatrix(x[:, None])], n=201, p=1),
            y,
            np.ones(201),
            Binomial(),
            LogLink(),
            [GroupSlice("x", 0, 1)],
            lambda2=0.0,
            offset=offset,
            weight_semantics="frequency",
            record_diagnostics=True,
            debug_recorder=Level2(),
        )
    log = result.iteration_log
    assert len(log) == len(seen) == len(rows)
    # the event: a Newton iteration whose weights are not Fisher's
    assert any(newton and not np.array_equal(W, fisher) for fisher, W, newton in seen)
    for diag, row, (fisher, _, _) in zip(log, rows, seen, strict=True):
        top, bottom = _extreme_weight_indices(fisher)
        assert diag.w_min == diag.raw_w_min == row["w_min"] == fisher.min()
        assert diag.w_max == diag.raw_w_max == row["w_max"] == fisher.max()
        assert np.array_equal(diag.top_w_indices, top)
        assert np.array_equal(diag.bottom_w_indices, bottom)
        assert diag.w_ratio == _positive_working_weight_stats(fisher)[2]


def _random_offset_fixture(seed: int):
    """Opus's #437 random sweep (``rand_sweep.py``): probabilities near one, offsets in [-0.5, 1)."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([60, 150, 400, 1500]))
    k = int(rng.choice([1, 2, 3]))
    x = rng.uniform(-1.0, 1.0, (n, k))
    slopes = rng.normal(0.0, 0.6, k)
    top = rng.choice([-0.3, -0.05, -0.01, -1e-3])
    linear = x @ slopes
    eta = linear - linear.max() + top
    y = (rng.uniform(size=n) < np.exp(eta)).astype(np.float64)
    assert rng.uniform() < 0.3  # the seeds used here carry an offset
    return x, y, rng.uniform(-0.5, 1.0, n)


@pytest.mark.parametrize("convergence", ["deviance", "coefficients"])
def test_a_lowered_fit_near_the_boundary_is_certified_by_newton_steps(convergence: str) -> None:
    """Seed 1285 of the random sweep: an interior maximum with fitted probabilities near one.

    The offset lowers the start.  Near ``eta = 0`` Fisher's information for
    a non-event, ``mu / (1 - mu)``, falls short of the observed ``mu / (1 -
    mu)^2``, and scoring contracts too slowly to reach the certificate's
    bar: dbeaf5a3 ended this fit ``score_stagnated`` after 24 iterations,
    though 3e-7 from the maximum in eta.  Once a refused stop is near the
    mode (every relative score within ``MODE_RESOLVE_CAP``) the iteration
    takes Newton steps on the observed information, and the fit is
    certified at the maximum.
    """
    x, y, offset = _random_offset_fixture(1285)
    columns = {f"x{j}": x[:, j] for j in range(x.shape[1])}
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        convergence=convergence,
        features={name: Numeric() for name in columns},
    )
    model.fit(pd.DataFrame(columns), y, offset=offset)
    assert model.result.converged
    assert model.result.termination_reason == "converged"
    design = np.column_stack([np.ones(len(y)), x])
    theta = _log_binomial_maximum(design, y, offset)
    eta = model._dm.matvec(model.result.beta) + model.result.intercept + offset
    assert np.max(np.abs(eta - (design @ theta + offset))) <= _certified_eta_bound(
        design, y, offset, theta
    )


@pytest.mark.parametrize("direct_solve", ["auto", "gram"])
def test_subnormal_weights_never_certify_a_wrong_maximum(direct_solve: str) -> None:
    """Sol's #437 fixture: two levels at offsets [-30, -30, 2, 2], equal weights 1e-317 to 1e300.

    The certificate's relative scores are ratios, free of the weights'
    units, but its floors were not: at ``1e-317`` the score fell below the
    smallest normal float, the floor read a relative score of about 1/3 as
    4.5e-10, and dbeaf5a3 certified ``p_a = 6.3e-15`` against a maximum of
    1/2.  Every quantity is now brought to unit scale by one exact power of
    two first.  Across the normal range the verdict and the maximum are the
    same.  Subnormal weights carry fewer than 53 bits and their working
    weights underflow, so those fits cannot reach the maximum; they are
    published as not converged, never as a wrong maximum.
    """
    offset = np.array([-30.0, -30.0, 2.0, 2.0])
    for w in (1e-317, 1e-310, 1e-300, 1.0, 1e300):
        model = SuperGLM(
            family="binomial",
            link="log",
            selection_penalty=0.0,
            direct_solve=direct_solve,
            features={"g": Categorical(base="first")},
        )
        model.fit(
            pd.DataFrame({"g": ["a", "a", "b", "b"]}),
            np.array([0.0, 1.0, 0.0, 1.0]),
            offset=offset,
            sample_weight=np.full(4, w),
        )
        eta = model._dm.matvec(model.result.beta) + model.result.intercept + offset
        if w >= np.finfo(np.float64).tiny:
            # certified: each level's score within 2.5 bar sum|s| (sum|s| =
            # 4w) against its curvature 2w, so its eta within 5 bar of log 1/2
            assert model.result.converged
            assert float(np.max(np.abs(eta - np.log(0.5)))) <= 5.1 * MODE_CERTIFICATION_BAR
        else:
            # fewer than 53 bits and underflowing working weights: never a
            # certified wrong maximum
            assert (
                not model.result.converged
                or float(np.max(np.abs(eta - np.log(0.5)))) <= 5.1 * MODE_CERTIFICATION_BAR
            )


@pytest.mark.parametrize("direct_solve", ["auto", "gram"])
@pytest.mark.parametrize("weight", [1e-317, 1e-310])
def test_a_subnormal_weight_level_publishes_finite_degrees_of_freedom(
    weight: float, direct_solve: str
) -> None:
    """The extreme sweep's crash: level a at a subnormal weight under offset +10, level b at 1.

    The effective degrees of freedom are ``diag((D + S)^+ D)``, and at a data
    scale of 1e-317 the pseudo-inverse overflowed: d1496789 raised "fit
    candidate scalar results must be finite" on 74 such sweep fits.  The
    trace is invariant under scaling ``D`` and ``S`` jointly, so an
    overflowed trace is formed again in scaled units.  The fit publishes.
    Without a penalty the slope's centred system is 1 x 1 with ``D = H``
    exactly, so its trace is ``h / h`` to the few roundings of a 1 x 1
    pseudo-inverse and product (a square root, a square, a division and a
    product); with the intercept's 1 the total is 2 within ``8u``.  Level b,
    which the certificate pins through its own column's relative score, is
    within the certified ``5 bar`` of log 1/2 whenever the fit says
    converged.
    """
    offset = np.array([10.0, 10.0, -0.5, -0.5])
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        weight_semantics="frequency",
        features={"g": Categorical(base="first")},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            pd.DataFrame({"g": ["a", "a", "b", "b"]}),
            np.array([0.0, 1.0, 0.0, 1.0]),
            offset=offset,
            sample_weight=np.array([weight, weight, 1.0, 1.0]),
        )
    edf = float(model.result.effective_df)
    assert np.isfinite(edf)
    assert abs(edf - 2.0) <= 8.0 * _U
    eta = model._dm.matvec(model.result.beta) + model.result.intercept + offset
    assert (
        not model.result.converged
        or abs(float(eta[2]) - np.log(0.5)) <= 5.1 * MODE_CERTIFICATION_BAR
    )


# How far a certified level (or cell) of the two-level fixtures can sit from
# log(1/2), where every row's score is +-w and a level's own score
# w (1 - p / (1 - p)) moves by -2w per unit of eta at p = 1/2:
# - certified on its own rows (``mode_score.row_set_residual``), the level's
#   score is within the bar of its own sum |s| = 2w, so its eta is within bar;
# - excluded as weak, half its decrement 2w deta^2 / 2 is within the noise
#   of its own rows, gamma_6 2w log 2, so deta <= sqrt(2 gamma_6 log 2);
# each doubled for the curvature's change along the way.  The floors, of
# order u times the offsets, stay far below either.
_GAMMA_6 = 6.0 * 2.0**-53 / (1.0 - 6.0 * 2.0**-53)
_TWO_LEVEL_BOUND = 2.0 * max(MODE_CERTIFICATION_BAR, math.sqrt(2.0 * _GAMMA_6 * math.log(2.0)))


def _two_level_levels(
    weights: np.ndarray, offset: np.ndarray, direct_solve: str, base: str = "first"
):
    """``(converged, largest |eta_level - log(1/2)|)`` of a two-level fit whose maxima are ``p = 1/2``."""
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        weight_semantics="frequency",
        features={"g": Categorical(base=base)},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            pd.DataFrame({"g": ["a", "a", "b", "b"]}),
            np.array([0.0, 1.0, 0.0, 1.0]),
            offset=offset,
            sample_weight=weights,
        )
    eta = model._dm.matvec(model.result.beta) + model.result.intercept + offset
    return bool(model.result.converged), float(np.max(np.abs(eta[[0, 2]] - math.log(0.5))))


@pytest.mark.parametrize("direct_solve", ["auto", "gram", "qr"])
@pytest.mark.parametrize(
    ("weights", "offsets", "base", "must_converge"),
    [
        # Sol, on 6b2f2bed: p_b = 7.07e-7
        ((1e4, 1e4, 1e-8, 1e-8), (1.3, 1.3, -30.0, -30.0), "first", True),
        # Sol, on 2357a43a: p_b = 0.0676
        ((1e8, 1e8, 1e-8, 1e-8), (1.3, 1.3, -20.0, -20.0), "first", True),
        # Sol, on 3520abec: the light level is the reference, p_a = 0.334
        ((1e-8, 1e-8, 1e8, 1e8), (-20.0, -20.0, 1.3, 1.3), "a", False),
        # the same fit with the heavy level as the reference reaches both maxima
        ((1e-8, 1e-8, 1e8, 1e8), (-20.0, -20.0, 1.3, 1.3), "b", True),
    ],
)
def test_a_light_level_is_never_certified_away_from_its_own_maximum(
    weights: tuple, offsets: tuple, base: str, must_converge: bool, direct_solve: str
) -> None:
    """Sol's #437 fixtures: a heavy level near offset +1.3 and a light one far below the clip floor.

    Both levels' maxima are ``p = 1/2``.
    - 6b2f2bed excluded the light level as weak on its curvature at an
      unfinished iterate.
    - 2357a43a measured its block decrement against the noise of every row,
      which the heavy level dominates, and certified ``p_b = 0.0676``.
    - 3520abec scaled each non-reference level by its own rows, but a light
      *reference* level has no column: it was read only through the intercept,
      whose scale the heavy level sets, and ``p_a = 0.334`` was certified.
    Every level, the reference included, is now certified on its own rows
    (``mode_score.row_set_residual``).  The assertion is per level.  With the
    light level as the reference at ratio 1e16 the gram route cannot resolve
    the direction that moves it alone, and that fit ends not converged; the
    QR route reaches it.
    """
    converged, error = _two_level_levels(
        np.array(weights), np.array(offsets), direct_solve, base=base
    )
    assert not converged or error <= _TWO_LEVEL_BOUND, error
    if must_converge or direct_solve == "qr":
        assert converged


@pytest.mark.parametrize("light_base", [False, True])
@pytest.mark.parametrize("direct_solve", ["auto", "gram", "qr"])
def test_a_weight_ratio_never_certifies_a_level_away_from_its_maximum(
    direct_solve: str, light_base: bool
) -> None:
    """Level weights ``sqrt(ratio)`` and ``1 / sqrt(ratio)``, ratio 1 to 1e16, the light level at -5 to -40.

    The light level is the second level, or the reference.  Every fit is per
    level within ``_TWO_LEVEL_BOUND`` of its own maximum, or is not converged;
    2357a43a certified levels up to 0.98 away in eta, and 3520abec a light
    reference level 0.40 away.  Every fit converges except a light reference
    at ratio 1e12 and above on the gram route (auto takes gram here), which
    cannot resolve the direction that moves that level alone.
    """
    for ratio in (1.0, 1e4, 1e8, 1e12, 1e16):
        heavy, light = math.sqrt(ratio), 1.0 / math.sqrt(ratio)
        for light_offset in (-5.0, -10.0, -20.0, -30.0, -40.0):
            if light_base:
                weights = np.array([light, light, heavy, heavy])
                offsets = np.array([light_offset, light_offset, 1.3, 1.3])
            else:
                weights = np.array([heavy, heavy, light, light])
                offsets = np.array([1.3, 1.3, light_offset, light_offset])
            converged, error = _two_level_levels(
                weights, offsets, direct_solve, base="a" if light_base else "first"
            )
            case = (ratio, light_offset, converged, error)
            assert not converged or error <= _TWO_LEVEL_BOUND, case
            if not light_base or ratio <= 1e8 or direct_solve == "qr":
                assert converged, case


def _light_level_fit(weights: np.ndarray, offset: np.ndarray, base: str) -> SuperGLM:
    """One Categorical, each level one event and one non-event: every level's maximum is ``p = 1/2``."""
    levels = [name for name in "abc"[: len(weights) // 2] for _ in range(2)]
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={"g": Categorical(base=base)},
    )
    model.fit(
        pd.DataFrame({"g": levels}),
        np.tile([0.0, 1.0], len(levels) // 2),
        offset=offset,
        sample_weight=weights,
        record_diagnostics=True,
    )
    return model


def _level_errors(model: SuperGLM, offset: np.ndarray) -> np.ndarray:
    """Each level's ``|eta - log(1/2)|``."""
    eta = model._dm.matvec(model.result.beta) + model.result.intercept + offset
    return np.abs(eta[::2] - math.log(0.5))


def _level_stop_bound(tol: float) -> float:
    """How far a level of these fixtures can sit from ``log(1/2)`` when the deviance stop passes on its rows.

    The stop is held on each level's own rows (``_mean_space._change_stop_misses_a_set``):
    the decrease a Fisher step along the level predicts, ``g^2 / F``, within ``tol``
    of its deviance and response mass.  A level ``delta`` from ``log(1/2)`` has
    score ``g = w (1 - p / (1 - p)) ~ -2 w delta``, Fisher information ``F = 2 w p /
    (1 - p) ~ 2 w``, deviance ``4 w log 2`` and response mass ``w``, so ``2 w
    delta^2 <= tol w (4 log 2 + 1)``; doubled for the curvature's change on the way.
    The weight cancels: the bound is the same for a light level as for a heavy one.
    """
    return 2.0 * math.sqrt(tol * (4.0 * math.log(2.0) + 1.0) / 2.0)


@pytest.mark.parametrize("base", ["b", "a"])
@pytest.mark.parametrize("weight", [1e-310, 1e-300, 1e-100, 1e-8, 1e-6, 3e-6, 1e-2, 1.0])
def test_a_light_level_is_never_published_converged_away_from_its_maximum(
    weight: float, base: str
) -> None:
    """#431: level a at weight ``w`` and offset -15 beside level b at weight 1 and offset 0.

    The start is inside the mean space and above the clip, so nothing sent the
    stop to the certificate, and the deviance stop ``|dD| < tol (|D| + m)``
    reads a level only through its share of the deviance.  Master published
    level a converged at ``p = 0.0398`` for ``w`` up to 1e-7, ``0.715`` at 1e-6
    and ``0.529`` at 3e-6.  The stop now holds on each level's own rows, and a
    level it leaves short goes to the true-score certificate.  Level a with its
    own column reaches its maximum at every normal weight.  As the reference
    level it is reached down to 1e-8; below that the direction moving it alone
    is past the gram route's resolution beside level b, and the fit says it did
    not converge.  At ``w`` of 1e-2 and 1 the deviance stop reads both levels,
    and it still decides the fit, as on master.
    """
    weights = np.array([weight, weight, 1.0, 1.0])
    offset = np.array([-15.0, -15.0, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _light_level_fit(weights, offset, base)
    errors = _level_errors(model, offset)
    case = (weight, base, model.result.termination_reason, errors)
    if model.result.converged:
        assert np.max(errors) <= _level_stop_bound(model._tol), case
    if base == "b" or weight >= 1e-8:
        assert model.result.converged, case
    if weight >= 1e-2:
        assert model.result.iteration_log[-1].convergence_criterion == "deviance", case


@pytest.mark.parametrize("base", ["b", "a"])
@pytest.mark.parametrize(("weight", "light_offset"), [(1e-317, -15.0), (2.0**-1074, -0.2)])
def test_a_subnormal_level_is_published_not_converged_and_says_so(
    weight: float, light_offset: float, base: str
) -> None:
    """#431: level a at a subnormal weight beside level b at weight 1.

    At 1e-317 and offset -15 level a starts at ``p = 0.5 e^-15 = 1.5e-7``, where
    its Fisher information ``w p / (1 - p)`` underflows to zero, so no step
    moves it; master published that start as converged.  At ``2^-1074`` and
    offset -0.2 (Sol's #822 review) its event and non-event scores round to
    equal and opposite subnormals, so its score summed to zero and the per-level
    stop passed at ``p = 0.409``, the maximum being 1/2.  A level of subnormal
    response mass is now unresolved: the certificate refuses every stop, the
    refusals stall, and the fit is returned not converged with a warning naming
    the stop.  Mutation (``2^-1074``): reading such a level's score as resolved.
    """
    weights = np.array([weight, weight, 1.0, 1.0])
    offset = np.array([light_offset, light_offset, 0.0, 0.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _light_level_fit(weights, offset, base)
    assert not model.result.converged
    assert model.result.termination_reason == "score_stagnated"
    assert any(
        issubclass(record.category, ConvergenceWarning)
        and "termination_reason='score_stagnated'" in str(record.message)
        for record in caught
    )


def test_an_event_near_one_never_hides_its_level_from_the_per_level_stop() -> None:
    """Sol's #822 review: level a holds an event at ``2 q`` and a non-event at ``1.2 q``.

    The offsets ``log 2`` and ``log 1.2`` (less 2e-7) put level a's maximum at
    ``q = 5/12``: probabilities 5/6 and 1/2.  The fit starts at 0.9999997 and
    0.6, where the event row's Fisher weight ``w mu / (1 - mu)``, about 3.3e6,
    filled the denominator of the level's predicted decrease though that row's
    log-likelihood ``w eta`` is linear: the per-level stop passed with the
    level's score at -0.5, and the fit was published converged after one
    iteration at the start.  The stop now also holds the level's deviance
    gradient within ``tol^(1/3)`` of its deviance and response mass (Gill,
    Murray & Wright's gradient test), which no curvature can shrink, so the
    level goes to the certificate and reaches its maximum, within that test's
    own bound: ``2 |g| <= tol^(1/3) (D + m)`` with ``|g| ~ H delta``, ``H = 2``
    (the non-event at 1/2), ``D = 2 log 1.2 + 2 log 2`` and ``m = 1``, doubled
    for the curvature's change on the way.

    Mutation: the per-level stop without its gradient test.
    """
    offset = np.array([math.log(2.0) - 2e-7, math.log(1.2) - 2e-7, 0.0, 0.0])
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={"g": Categorical(base="b")},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(pd.DataFrame({"g": list("aabb")}), np.array([1.0, 0.0, 0.0, 1.0]), offset=offset)
    eta = model._dm.matvec(model.result.beta) + model.result.intercept + offset
    errors = np.abs(eta[:2] - np.log([5.0 / 6.0, 0.5]))
    scale = 2.0 * math.log(1.2) + 2.0 * math.log(2.0) + 1.0
    bound = 2.0 * model._tol ** (1.0 / 3.0) * scale / (2.0 * 2.0)
    assert model.result.converged
    assert float(np.max(errors)) <= bound, (errors, np.exp(eta))


@pytest.mark.parametrize("offset", [-30.0, -40.0])
def test_a_rejected_first_step_is_published_not_converged_and_says_so(offset: float) -> None:
    """#431: level a at offset -30 or -40 beside level b at offset 0, every weight 1.

    Every halving of the first Fisher step leaves the mean space, so the fit
    ends ``step_rejected``, not converged.  A plain ``fit()`` then logged a
    line and raised no warning; it now warns with the stop named, as it does
    for ``score_stagnated``.
    """
    weights = np.ones(4)
    offsets = np.array([offset, offset, 0.0, 0.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _light_level_fit(weights, offsets, "b")
    assert not model.result.converged
    assert model.result.termination_reason == "step_rejected"
    assert any(
        issubclass(record.category, ConvergenceWarning)
        and "termination_reason='step_rejected'" in str(record.message)
        for record in caught
    )


@pytest.mark.parametrize("weight", [1e-317, 1e-310, 1e-300])
def test_three_levels_beside_a_subnormal_level_publish_and_never_a_wrong_maximum(
    weight: float,
) -> None:
    """#431: level a at offset -2 and a subnormal or tiny weight beside levels b and c at weight 1.

    Master raised "fit candidate scalar results must be finite" at 1e-317 and
    1e-310: the effective degrees of freedom ``diag((D + S)^+ D)`` overflowed,
    and its refactorisation scaled every coordinate by one power of two, which
    cannot bring level a's subnormal curvature to unit scale beside level b's.
    At 1e-300 it published ``p_a = 0.334`` as converged after one step.  Each
    coordinate now takes its own power of two.  Unpenalized, ``D = H``, so the
    total is the rank, 3 (the intercept and two slopes), within a few
    roundings per coordinate of the equilibrated pseudo-inverse.  Level a is at
    its maximum whenever the fit says converged; at 1e-317 its score cannot be
    resolved and the fit is not converged.
    """
    weights = np.array([weight, weight, 1.0, 1.0, 1.0, 1.0])
    offset = np.array([-2.0, -2.0, 0.0, 0.0, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = _light_level_fit(weights, offset, "b")
        except RuntimeError as error:
            pytest.fail(f"the fit raised instead of publishing: {error}")
    edf = float(model.result.effective_df)
    assert abs(edf - 3.0) <= 3.0 * 32.0 * _U, edf
    errors = _level_errors(model, offset)
    if model.result.converged:
        assert np.max(errors) <= _level_stop_bound(model._tol), errors
    if weight >= np.finfo(np.float64).tiny:
        assert model.result.converged, errors


@pytest.mark.parametrize("direct_solve", ["auto", "gram", "qr"])
@pytest.mark.parametrize(("ratio", "light_offset"), [(1e8, -5.0), (1e8, -20.0), (1e16, -30.0)])
def test_a_light_base_cell_of_an_interaction_is_never_certified_away_from_its_maximum(
    ratio: float, light_offset: float, direct_solve: str
) -> None:
    """``A + B + A:B`` on 2 x 2 cells, the base cell ``(a0, b0)`` light and far below the clip floor.

    Each cell holds one event and one non-event, so the saturated model's
    maxima are ``p = 1/2`` in every cell.  The base cell has no column of
    its own in any block, and the reference rows of ``A`` and of ``B`` pool
    it with a heavy cell, so only the joint cells of the one-hot blocks read
    it on its own rows.  3520abec certified it at ``p = 0.064`` (offset -5)
    and below ``1e-8`` (offsets -20, -30).  The assertion is per cell; the
    mildest case must converge.
    """
    heavy, light = math.sqrt(ratio), 1.0 / math.sqrt(ratio)
    a, b, y, w, o = [], [], [], [], []
    for cell_a, cell_b in (("a0", "b0"), ("a0", "b1"), ("a1", "b0"), ("a1", "b1")):
        base_cell = (cell_a, cell_b) == ("a0", "b0")
        for event in (0.0, 1.0):
            a.append(cell_a)
            b.append(cell_b)
            y.append(event)
            w.append(light if base_cell else heavy)
            o.append(light_offset if base_cell else 1.3)
    offsets = np.array(o)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        weight_semantics="frequency",
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
        interactions=[("A", "B")],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            pd.DataFrame({"A": a, "B": b}), np.array(y), offset=offsets, sample_weight=np.array(w)
        )
    eta = model._dm.matvec(model.result.beta) + model.result.intercept + offsets
    error = float(np.max(np.abs(eta[::2] - math.log(0.5))))
    assert not model.result.converged or error <= _TWO_LEVEL_BOUND, error
    if (ratio, light_offset) == (1e8, -5.0):
        assert model.result.converged


@pytest.mark.parametrize(
    ("low_scores", "second", "excluded", "row_noise"),
    [
        ((1e-16, 0.0), 1e-3, True, None),  # at the mode along the pair: excluded
        ((1e-12, 0.0), 1e-3, False, None),  # far from it: refused
        ((1e-16, -2e-13), 1e-3, False, None),  # each slope passes alone, the pair does not
        ((1e-16, 0.0), 0.0, True, None),  # identical columns: H_BB singular, g in its range
        # noise by row: the heavy rows would admit anything, the block's own rows
        # admit the aligned pair and not far from the mode
        ((1e-16, 0.0), 1e-3, True, (1.0, 5e-11)),
        ((1e-12, 0.0), 1e-3, False, (1.0, 5e-11)),
    ],
)
def test_the_weak_exclusion_reads_the_block_newton_decrement(
    low_scores: tuple[float, float], second: float, excluded: bool, row_noise
) -> None:
    """``penalized_mode_residual``'s weak exclusion, by table: allowed, refused, refused as a block.

    Two dense columns vary only on two rows of Fisher weight 1e-20 beside
    eight of weight 1: ``x1 = e_8`` and ``x2 = e_8 + 1e-3 e_9``.  Both are
    weak (curvature about 1e-20 against ``gamma_10`` times the mass), and
    nearly collinear: ``H_BB = 1e-20 [[1, 1], [1, 1 + 1e-6]]``, eigenvalues
    about 2e-20 and 5e-27.  The rows' scores ``(s_8, s_9)`` set ``g``; the
    noise is 1e-10 and the bar ``MODE_CERTIFICATION_BAR``, which each slope
    misses (relative score about ``|g| / 2.8e-10``).
    - ``g = (a, a)``, ``a = 1e-16``, along the large eigenvector: half the
      block decrement is about ``a^2 / 2e-20 = 5e-13``, within the noise, so
      both slopes are excluded and the intercept certifies alone.
    - ``a = 1e-12``: about 5e-5, refused.
    - ``g = (a, -a)``, along the small eigenvector: each slope's own term is
      ``a^2 / 2e-20``, summing to 1e-12 (within the noise, so 430a423a
      excluded both), but the block's half decrement is about ``a^2 / 5e-27 = 2e-6``,
      refused.
    - Identical columns (``x2 = e_8``): ``H_BB`` is singular and ``g = (a,
      a)`` lies in its range.  Its null eigenvalue comes back from LAPACK at
      the rounding, of either sign; decided in ``u``, it is null, ``g``'s
      projection on it is within rounding, and the exclusion is allowed.
    """
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.solvers.mode_score import penalized_mode_residual

    columns = np.zeros((10, 2))
    columns[8] = 1.0
    columns[9, 1] = second
    dm = DesignMatrix([DenseGroupMatrix(columns)], n=10, p=2)
    fisher = np.append(np.ones(8), [1e-20, 1e-20])
    score = np.append(np.tile([1.0, -1.0], 4), low_scores)
    sum_w = float(np.sum(fisher))
    mean_x = fisher @ columns / sum_w
    centred = columns - mean_x
    diagonal = fisher @ centred**2
    residual = penalized_mode_residual(
        dm=dm,
        row_score=score,
        fisher_weights=fisher,
        positive_prior=np.ones(10, dtype=bool),
        mean_x=mean_x,
        centered_scale=np.sqrt(diagonal / sum_w),
        alpha=0.0,
        eta_tilde=np.zeros(10),
        penalty_score=np.zeros(2),
        penalty_magnitude=np.zeros(2),
        penalty_curvature=np.zeros(2),
        sum_w=sum_w,
        bar=MODE_CERTIFICATION_BAR,
        decrement_noise=(
            (lambda support: 1e-10)
            if row_noise is None
            else (
                lambda support: float(
                    np.sum(np.where(np.arange(10) < 8, row_noise[0], row_noise[1])[support])
                )
            )
        ),
    )
    assert np.all(residual.relative[1:] > MODE_CERTIFICATION_BAR)
    assert bool(np.all(residual.excluded)) is excluded
    assert (residual.ratio() <= 1.0) is excluded


def test_the_underflow_allowance_is_representable() -> None:
    """Half the subnormal spacing, ``2.0**-1075``, rounds to 0; the allowance counts the whole spacing."""
    from superglm.solvers.irls_direct import _SUBNORMAL_SPACING, _underflow_allowance

    assert 2.0**-1075 == 0.0
    assert _SUBNORMAL_SPACING == np.nextafter(0.0, 1.0) > 0.0
    for rows in (0, 1, 4, 10**6):
        assert _underflow_allowance(rows) == (rows + 2) * _SUBNORMAL_SPACING > 0.0


@pytest.mark.parametrize(
    ("light_scores", "light_y", "separated"),
    [
        ((0.0, 1e-300), (0.0, 1.0), False),  # a non-event's score underflowed: still mixed
        ((-1e-300, 0.0), (0.0, 0.0), True),  # no events: no interior maximum
    ],
)
def test_a_reference_level_is_separated_only_by_its_responses(
    light_scores: tuple, light_y: tuple, separated: bool
) -> None:
    """``row_set_residual`` on a light reference level beside a balanced heavy level.

    The reference rows (no column of the block) are summed directly.  A level
    holding an event and a non-event has an interior maximum, even where the
    non-event's score ``-w odds`` has underflowed to zero at weight 1e-300:
    its own score, 1e-300 of 1e-300, is then refused.  A level without
    events has no interior maximum and is left to the weak test.  Reading
    separation off the scores' signs instead certified such a light level
    on the 10,800-fit sweep at weights near 1e-300.
    """
    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
    from superglm.solvers.mode_score import row_set_residual, row_sets

    dm = DesignMatrix([CategoricalGroupMatrix(np.array([-1, -1, 0, 0]), 1)], n=4, p=1)
    ratio = row_set_residual(
        sets=row_sets(dm),
        row_score=np.array([*light_scores, -1.0, 1.0]),
        response=np.array([*light_y, 0.0, 1.0]),
        fisher_weights=np.array([1e-300, 1e-300, 1.0, 1.0]),
        positive_prior=np.ones(4, dtype=bool),
        eta=np.full(4, math.log(0.5)),
        column_penalty=np.zeros(1),
        column_penalty_size=np.zeros(1),
        column_curvature=np.zeros(1),
        set_curvature=np.zeros(1),
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
    )
    assert (ratio <= 1.0) is separated


def test_a_bridge_between_two_crossed_cycles_is_the_only_joint_cell_set() -> None:
    """``mode_score.row_sets`` on two crossed blocks whose cells are two 4-cycles joined by one cell.

    A cell is a set exactly when it is a bridge of the levels' graph
    (leverage 1, Spielman & Srivastava 2011); a cycle's cell has ``1 - h = 1
    / (1 + 3)``.  The bridge's direction, a potential on one side of it,
    moves its rows by one and every other row by the same amount, which the
    intercept returns to zero, exactly: it is integer.
    """
    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
    from superglm.solvers.mode_score import row_sets

    pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3), (1, 2)]
    rows = [pair for pair in pairs for _ in range(2)]
    first = np.array([a - 1 for a, _ in rows])  # level 0 is each block's reference (-1)
    second = np.array([b - 1 for _, b in rows])
    blocks = [CategoricalGroupMatrix(first, 3), CategoricalGroupMatrix(second, 3)]
    dm = DesignMatrix(blocks, n=len(rows), p=6)
    sets = row_sets(dm)
    assert sets.row_cell is not None
    assert sets.cell_directions.shape[0] == 1
    kept = sets.cell_sets.toarray()[sets.row_cell, 0] > 0
    assert np.array_equal(kept, np.array([pair == (1, 2) for pair in rows]))
    moved = dm.matvec(sets.cell_directions[[0]].toarray().ravel())
    np.testing.assert_array_equal(moved - moved[~kept][0], kept.astype(float))


def _light_bridge(
    base: tuple[str, str], direct_solve: str
) -> tuple[SuperGLM, pd.DataFrame, np.ndarray, dict]:
    """Sol's r4163828657 design: two crossed 2 x 2 blocks joined by a light bridge, beside a 64 x 64 block.

    Every cell holds a 0 and a 1 of weight 1e8 at offset 1.3, so each cell's
    maximum is ``p = 0.5``.  The bridge (a1, b2) weighs 1e-8 at offset -20.
    The 64 x 64 block shares no level with the rest; with it the design has
    4,105 joint cells, past 4a563fc7's 4,096-cell limit.
    """
    cells = [(a, b, 1e8, 1.3) for a in ("a0", "a1") for b in ("b0", "b1")]
    cells += [(a, b, 1e8, 1.3) for a in ("a2", "a3") for b in ("b2", "b3")]
    cells += [("a1", "b2", 1e-8, -20.0)]
    cells += [(f"a{i:03d}", f"b{j:03d}", 1e8, 1.3) for i in range(4, 68) for j in range(4, 68)]
    rows = [(a, b, response, w, off) for a, b, w, off in cells for response in (0.0, 1.0)]
    frame = pd.DataFrame(rows, columns=["A", "B", "y", "w", "off"])
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features={"A": Categorical(base=base[0]), "B": Categorical(base=base[1])},
    )
    fit = {"sample_weight": frame["w"].to_numpy(), "offset": frame["off"].to_numpy()}
    return model, frame, frame["y"].to_numpy(), fit


@pytest.mark.parametrize("direct_solve", ["gram", "qr"])
@pytest.mark.parametrize("base", [("a0", "b0"), ("a1", "b2")], ids=["bridge", "bridge_is_base"])
def test_a_light_bridge_past_the_old_cell_limit_is_not_certified(
    direct_solve: str, base: tuple[str, str]
) -> None:
    """Sol's r4163828657: past 4,096 joint cells 4a563fc7 formed no cell set and certified a light bridge.

    Moving a2, a3 down and b2, b3 up moves the bridge's rows alone, so it
    needs a certificate on its own rows: the heavy levels' score sums round
    away its score (7e-17 against 3e-16).  4a563fc7 certified after one
    iteration with the bridge at ``p = 2.8e-10``, its maximum 0.5, on gram
    and qr, and with the bridge as both blocks' reference cell.  Every
    bridge of two blocks' level graph is now a set at any size, so the fit
    is not certified.  A float64 Newton step cannot stand in for that set:
    both factorizations drop the bridge's direction (curvature 4e-26 against
    6e3), and the step moves its rows by 2e-14 where the exact step is 1.8e9.
    """
    from superglm.solvers.mode_score import row_sets

    model, frame, y, fit = _light_bridge(base, direct_solve)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame[["A", "B"]], y, **fit)
    assert not model.result.converged
    sets = row_sets(model._dm)
    assert sets.row_cell is not None
    bridge = ((frame["A"] == "a1") & (frame["B"] == "b2")).to_numpy()
    (index,) = np.flatnonzero(sets.cell_sets.toarray()[sets.row_cell[bridge][0]])
    assert np.array_equal(sets.cell_sets.toarray()[sets.row_cell, index] > 0, bridge)


def test_a_large_clean_crossing_still_certifies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two crossed 70-level Categoricals, every one of the 4,900 cells with events and non-events.

    Past the old 4,096-cell limit; refusing every such design would refuse
    this one.  A complete crossing has no bridge: every cell lies on a
    4-cycle, so no joint set is formed and the fit certifies.  An offset of
    +2 lowers the start, so the true-score certificate is what certifies it
    (without one the fit stops on master's rule and the certificate never
    runs).
    """
    from superglm.solvers.mode_score import row_sets

    rng = np.random.default_rng(7)
    effect_a, effect_b = rng.normal(0.0, 0.3, 70), rng.normal(0.0, 0.3, 70)
    level_a, level_b = np.meshgrid(np.arange(70), np.arange(70), indexing="ij")
    probability = np.exp(-2.0 + effect_a[level_a.ravel()] + effect_b[level_b.ravel()])
    events = np.clip(rng.binomial(8, np.minimum(probability, 0.9)), 1, 7)
    y = (np.arange(8)[None, :] < events[:, None]).astype(np.float64).ravel()
    frame = pd.DataFrame(
        {
            "A": np.repeat([f"a{i:02d}" for i in level_a.ravel()], 8),
            "B": np.repeat([f"b{j:02d}" for j in level_b.ravel()], 8),
        }
    )
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={"A": Categorical(base="first"), "B": Categorical(base="first")},
    )
    import superglm.solvers.irls_direct._mean_space as irls_direct_mean_space

    evaluations: list[int] = []
    judge = irls_direct_mean_space.row_set_residual
    monkeypatch.setattr(
        irls_direct_mean_space,
        "row_set_residual",
        lambda **k: evaluations.append(1) or judge(**k),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame, y, offset=np.full(len(y), 2.0))
    assert evaluations  # the offset lowers the start: the true-score certificate decides
    assert model.result.converged
    assert row_sets(model._dm).row_cell is None
    assert model.diagnostics()["_model"]["unresolved_rows"] == []


def _light_cut(
    links: list[tuple[str, str]], light_offset: float, link_responses: tuple = (0.0, 1.0)
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Two crossed 2 x 2 blocks, every cell a 0 and a 1 of weight 1e8 at offset 1.3, joined by light cells.

    Each light cell (``links``) holds ``link_responses`` (a 0 and a 1 unless
    given) of weight 1e-8 at ``light_offset``.  No light cell is a bridge
    once there are two: moving a2, a3 down and b2, b3 up moves them all, and
    only them.
    """
    heavy = [(a, b) for a in ("a0", "a1") for b in ("b0", "b1")]
    heavy += [(a, b) for a in ("a2", "a3") for b in ("b2", "b3")]
    rows = [(a, b, response, 1e8, 1.3) for a, b in heavy for response in (0.0, 1.0)]
    rows += [(a, b, response, 1e-8, light_offset) for a, b in links for response in link_responses]
    frame = pd.DataFrame(rows, columns=["A", "B", "y", "w", "off"])
    fit = {"sample_weight": frame["w"].to_numpy(), "offset": frame["off"].to_numpy()}
    return frame, frame["y"].to_numpy(), fit


_TWO_LINKS = [("a1", "b2"), ("a1", "b3")]
_THREE_EDGES = [("a1", "b2"), ("a1", "b3"), ("a0", "b3")]


@pytest.mark.parametrize("direct_solve", ["gram", "qr"])
@pytest.mark.parametrize("design", ["two_links", "three_edges", "bridge_64"])
def test_a_light_cut_the_factorization_truncates_is_refused_with_its_rows(
    direct_solve: str, design: str
) -> None:
    """claude's e3419705 Medium: light cells joining two crossed blocks, none of them a bridge.

    They weigh 1e16 below the rows sharing their coefficients, so ``X'WX``
    holds their direction below its rounding and the factorization truncates
    it.  The rows it moves are judged on their own (``mode_score.
    truncated_direction_ratio``): their Newton step is ~1.8e9 in ``eta``, so
    the fit cannot be certified in float64.  It is not converged, a
    plain-words warning names the rows, how much less information they carry
    and what to check, and ``diagnostics()`` lists them.  e3419705 certified
    the two- and three-cell cuts after one iteration (no cell is a bridge),
    and refused Sol's 64 x 64 bridge without saying why.
    """
    if design == "bridge_64":
        model, frame, y, fit = _light_bridge(("a0", "b0"), direct_solve)
        light = ((frame["A"] == "a1") & (frame["B"] == "b2")).to_numpy()
    else:
        links = _TWO_LINKS if design == "two_links" else _THREE_EDGES
        frame, y, fit = _light_cut(links, -20.0)
        light = np.array([(a, b) in links for a, b in zip(frame["A"], frame["B"], strict=True)])
        model = SuperGLM(
            family="binomial",
            link="log",
            selection_penalty=0.0,
            direct_solve=direct_solve,
            features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(frame[["A", "B"]], y, **fit)
    assert not model.result.converged
    (unresolved,) = model.diagnostics()["_model"]["unresolved_rows"]
    assert unresolved["rows"] == np.flatnonzero(light).tolist()
    assert unresolved["information_ratio"] > 1e16
    assert len(unresolved["coefficients"]) == 4  # a2, a3, b2, b3
    messages = [str(w.message) for w in caught if w.category is WeakIdentificationWarning]
    assert any(
        f"Rows {int(np.flatnonzero(light)[0])}" in message
        and "less information" in message
        and "Check the weights and offsets" in message
        for message in messages
    )


def test_a_light_cut_at_its_own_maximum_is_certified_and_disclosed() -> None:
    """The two light cells at offset 1.3: every row, light or heavy, starts at its own maximum.

    The factorization still truncates the light direction, but its rows'
    own Newton step is at rounding (~1e-16): weakly identified, listed in
    ``diagnostics()``, with no warning, and the fit certifies.
    """
    frame, y, fit = _light_cut(_TWO_LINKS, 1.3)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve="gram",
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(frame[["A", "B"]], y, **fit)
    assert model.result.converged
    diagnostics = model.diagnostics()["_model"]
    assert diagnostics["unresolved_rows"] == []
    (weak,) = diagnostics["weakly_identified_rows"]
    assert weak["rows"] == [16, 17, 18, 19]
    assert not [w for w in caught if "less information" in str(w.message)]


def test_a_light_cut_without_events_is_left_to_separation() -> None:
    """The two light cells with no events: their maximum is at eta -> -infinity, not interior.

    Their responses are all 0, a separated set (read off the responses,
    ``test_a_truncated_separated_set_is_read_off_its_responses``), and their
    own Newton step moves every one of their rows down, the way a separation
    drifts: no interior maximum to certify, so the flag leaves them to the
    separated sets, and the fit stops as e3419705 did.
    """
    frame, y, fit = _light_cut(_TWO_LINKS, -20.0, link_responses=(0.0, 0.0))
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve="gram",
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame[["A", "B"]], y, **fit)
    assert model.result.converged
    assert model.diagnostics()["_model"]["unresolved_rows"] == []


@pytest.mark.parametrize("direct_solve", ["gram", "qr"])
def test_a_visible_truncated_direction_does_not_hide_a_light_cut(direct_solve: str) -> None:
    """claude's #437 Medium (r4164942997): the light cut beside two nearly collinear columns.

    The factorization truncates both the cut and ``x1 - x2``, which moves
    every row by ~1e-9.  #437 judged the union of the truncated directions'
    rows on unweighted score sums, so ``x1 - x2`` made every row visible and
    the cut was never judged: the fit was certified after one iteration with
    the light cells at their start.  Each direction is now judged on its own
    rows, weighted by how far it moves them, so the cut is refused with its
    rows, which the record holds as one run of rows.
    """
    frame, y, fit = _light_cut(_TWO_LINKS, -20.0)
    rng = np.random.default_rng(0)
    cell = pd.factorize(frame["A"] + frame["B"])[0]
    frame["x1"] = rng.uniform(size=cell.max() + 1)[cell]
    frame["x2"] = frame["x1"] + 1e-9 * rng.normal(size=len(frame))
    light = np.array([(a, b) in _TWO_LINKS for a, b in zip(frame["A"], frame["B"], strict=True)])
    features = {
        "A": Categorical(base="a0"),
        "B": Categorical(base="b0"),
        "x1": Numeric(),
        "x2": Numeric(),
    }
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features=features,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame[list(features)], y, **fit)
    assert not model.result.converged
    (unresolved,) = model.diagnostics()["_model"]["unresolved_rows"]
    assert unresolved["rows"] == np.flatnonzero(light).tolist()
    assert unresolved["row_count"] == int(np.count_nonzero(light))
    (record,) = model.result.truncated_directions
    assert record.row_ranges == ((16, 20),)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("direct_solve", ["gram", "qr"])
def test_an_all_events_light_cut_is_a_boundary_supremum(direct_solve: str) -> None:
    """claude's #437 Medium (r4164944703): a light cut whose rows are all events.

    An event row's log-likelihood ``w eta`` rises until ``eta = 0``, so under
    the log link the cut's supremum is on the boundary of the parameter space
    at finite coefficients, not a separation.  #437 read every event row
    rising as a separation and certified the fit after one iteration with the
    light rows at ``p ~ e^-22``.  It is now the boundary verdict: not
    converged, ``mean_space_boundary`` with the cut's rows counted, listed in
    ``diagnostics()["_model"]["boundary_rows"]`` and named in a plain-words
    warning.

    Pins the ``fit()`` verdict #461 leaves as it was; its REML counterpart is
    ``test_reml_returns_an_all_events_light_cut_naming_its_rows``.
    """
    frame, y, fit = _light_cut(_TWO_LINKS, -20.0, link_responses=(1.0, 1.0))
    light = np.array([(a, b) in _TWO_LINKS for a, b in zip(frame["A"], frame["B"], strict=True)])
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(frame[["A", "B"]], y, **fit)
    assert not model.result.converged
    assert model.result.termination_reason == "mean_space_boundary"
    assert model.result.mean_space_boundary_rows == int(np.count_nonzero(light))
    assert model.result.mean_space_boundary_unresolved
    diagnostics = model.diagnostics()["_model"]
    assert diagnostics["unresolved_rows"] == []
    (boundary,) = diagnostics["boundary_rows"]
    assert boundary["rows"] == np.flatnonzero(light).tolist()
    messages = [str(w.message) for w in caught if w.category is WeakIdentificationWarning]
    assert any("towards probability 1" in message for message in messages)


def test_a_refused_direction_keeps_its_record_through_a_rejected_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """claude's #437 Low (r4164946634): a refusal's record survives an exit without a certificate.

    The light cut is refused at the first iteration's stop.  Every later step
    is then made to fail its line search, so the fit ends ``step_rejected``,
    an exit on which the certificate does not run.  #437 cleared the record
    at the top of each iteration, so the fit was published not converged
    with no record and no warning.  A rejected step returns the committed
    state, the one the refusal judged, so that judgement is the fit's own.
    """
    import superglm.solvers.irls_direct._search as irls_direct_search
    from superglm.solvers.irls_state import _IRLSStepDecision, _select_irls_trial

    calls: list[int] = []

    def first_then_rejected(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            return _select_irls_trial(**kwargs)
        return _IRLSStepDecision(0.0, 0, True)

    monkeypatch.setattr(irls_direct_search, "_select_irls_trial", first_then_rejected)
    frame, y, fit = _light_cut(_TWO_LINKS, -20.0)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve="gram",
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(frame[["A", "B"]], y, **fit)
    assert len(calls) >= 2
    assert not model.result.converged
    assert model.result.termination_reason == "step_rejected"
    (unresolved,) = model.diagnostics()["_model"]["unresolved_rows"]
    assert unresolved["rows"] == [16, 17, 18, 19]
    assert any("less information" in str(w.message) for w in caught)


def _two_level_design(z: np.ndarray):
    """Base level a and level c heavy (weight 1e8), level b light (1e-8), each a 0 and a 1 at p = 1/2.

    Columns: b, c (one-hot) and a dense ``z``.  Every row sits at its own
    maximum: score ``w (y - (1 - y))`` and Fisher weight ``w``.
    """
    from superglm.group_matrix import CategoricalGroupMatrix, DenseGroupMatrix, DesignMatrix

    codes = np.array([-1, -1, -1, -1, 0, 0, 1, 1, 1, 1])
    response = np.array([0.0, 1.0] * 5)
    weight = np.where(codes == 0, 1e-8, 1e8)
    dm = DesignMatrix(
        [CategoricalGroupMatrix(codes, 2), DenseGroupMatrix(z[:, None])], n=len(codes), p=3
    )
    return dm, response, weight * (2.0 * response - 1.0), weight


def test_an_earlier_boundary_record_never_decides_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex P2 and claude's Medium on #454: only the returned state's judgement decides.

    The first certificate is made to find a boundary set; every later one,
    at the iterates the fit moves on to, refuses for a direction it cannot
    judge, with a record that names no rows (``inf``, as an unresolved basis
    or a non-finite system does).  The fit then runs out of iterations.
    a9d5870a kept the first record because no later judgement found rows,
    and relabelled the exit ``mean_space_boundary`` with that record's rows,
    the string REML's restoration loop keys on.  The returned state's own
    judgement now decides: the loop's own exit, no boundary rows, and that
    state's own record, not the earlier one.
    """
    import superglm.solvers.irls_direct._mean_space as irls_direct_mean_space
    from superglm.solvers.mode_score import TruncatedDirection, _unresolved

    calls: list[int] = []

    def boundary_then_none(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            stale = TruncatedDirection(((16, 20),), 4, (2, 3), 1e16, False, True)
            return 10.0, (stale,)
        return math.inf, (_unresolved(),)

    monkeypatch.setattr(irls_direct_mean_space, "truncated_direction_ratio", boundary_then_none)
    frame, y, fit = _light_cut(_TWO_LINKS, 1.3)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve="gram",
        max_iter=5,
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(frame[["A", "B"]], y, **fit)
    assert len(calls) >= 2
    assert not model.result.converged
    assert model.result.termination_reason in ("max_iter", "score_stagnated")
    assert model.result.mean_space_boundary_rows == 0
    assert not model.result.mean_space_boundary_unresolved
    (record,) = model.result.truncated_directions
    assert record.unresolved_basis and not record.earlier and record.row_count == 0
    assert model.diagnostics()["_model"]["boundary_rows"] == []
    assert not [w for w in caught if "probability 1" in str(w.message)]


def test_an_unjudged_returned_state_publishes_earlier_records_as_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A boundary record from an earlier iterate is disclosed as history and decides nothing.

    The first certificate finds a boundary set and refuses; the certificate
    is then kept from running (no later stop is claimed), so the returned
    state is never judged.  The record is published with ``earlier`` set,
    named in the warning as found at an earlier iterate, and the fit keeps
    the loop's own exit with no boundary rows.
    """
    import superglm.solvers.irls_direct._convergence as irls_direct_convergence
    import superglm.solvers.irls_direct._mean_space as irls_direct_mean_space
    from superglm.solvers.mode_score import TruncatedDirection

    calls: list[int] = []
    real = irls_direct_convergence._irls_objective_relative_change

    def boundary_once(**kwargs):
        calls.append(1)
        stale = TruncatedDirection(((16, 20),), 4, (2, 3), 1e16, False, True)
        return 10.0, (stale,)

    def no_stop_after_the_first(**kwargs):
        # the deviance stop passes once (the certificate then runs and
        # refuses) and never again, so the certificate is not consulted on
        # the later iterates
        return 0.0 if not calls else real(**kwargs) + 1.0

    monkeypatch.setattr(irls_direct_mean_space, "truncated_direction_ratio", boundary_once)
    monkeypatch.setattr(
        irls_direct_convergence, "_irls_objective_relative_change", no_stop_after_the_first
    )
    frame, y, fit = _light_cut(_TWO_LINKS, 1.3)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve="qr",
        max_iter=4,
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(frame[["A", "B"]], y, **fit)
    assert calls == [1]
    assert not model.result.converged
    assert model.result.termination_reason == "max_iter"
    assert model.result.mean_space_boundary_rows == 0
    (record,) = model.result.truncated_directions
    assert record.boundary and record.earlier
    (entry,) = model.diagnostics()["_model"]["boundary_rows"]
    assert entry["earlier"] and entry["rows"] == [16, 17, 18, 19]
    assert any("At an earlier iterate, rows 16" in str(w.message) for w in caught)


def test_mean_space_certificates_receive_the_penalty_product_rounding(monkeypatch):
    """The row-set and truncated checks use the applied product's rounding count."""
    from functools import wraps
    from inspect import signature

    import superglm.solvers.irls_direct._mean_space as mean_space
    from superglm.solvers.irls_direct._fit import _IRLSDirectFit

    rounding = 37  # distinguish the passed count from the dense default p + 2
    monkeypatch.setattr(_IRLSDirectFit, "penalty_rounding", lambda self: rounding)
    received = {}

    def record(check):
        parameters = signature(check)
        counts = received[check.__name__] = []

        @wraps(check)
        def recorded(*args, **kwargs):
            counts.append(parameters.bind(*args, **kwargs).arguments.get("penalty_rounding"))
            return check(*args, **kwargs)

        return recorded

    for name in ("row_set_quadratics", "row_set_residual", "truncated_direction_ratio"):
        monkeypatch.setattr(mean_space, name, record(getattr(mean_space, name)))

    frame, y, fit = _light_cut(_TWO_LINKS, 1.3)
    model = SuperGLM(
        family="binomial",
        link="log",
        weight_semantics="frequency",
        selection_penalty=0.0,
        direct_solve="gram",
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
    ).fit(frame[["A", "B"]], y, **fit)
    assert model.result.beta.size + 2 != rounding
    for name, counts in received.items():
        assert set(counts) == {rounding}, name


def test_an_unresolved_basis_is_refused_and_named_in_the_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The returned state's refusal for an unresolved basis is the fit's own record, in plain words.

    The light cut at its own maximum, judged as if its basis were computed
    only to ``angle = 0.3``: no row's movement can be shown flat, so the
    certificate refuses at every iterate.  04cc5e7b returned that refusal
    with no record, so the fit was published not converged with nothing
    named.  The returned state's record now names the four light rows the
    direction visibly moves, with a warning that says the basis is too
    inaccurate to show whether they move, and no earlier record is shown as
    history.
    """
    import superglm.solvers.irls_direct._mean_space as irls_direct_mean_space

    judge = irls_direct_mean_space.truncated_direction_ratio
    monkeypatch.setattr(
        irls_direct_mean_space,
        "truncated_direction_ratio",
        lambda **kwargs: judge(**{**kwargs, "angle": 0.3}),
    )
    frame, y, fit = _light_cut(_TWO_LINKS, 1.3)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve="gram",
        max_iter=6,
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(frame[["A", "B"]], y, **fit)
    assert not model.result.converged
    (record,) = model.result.truncated_directions
    assert record.unresolved_basis and not record.earlier
    (entry,) = model.diagnostics()["_model"]["unresolved_rows"]
    assert entry["rows"] == [16, 17, 18, 19] and entry["unresolved_basis"]
    messages = [str(w.message) for w in caught if w.category is WeakIdentificationWarning]
    assert any("too inaccurately to show whether rows 16, 17, 18, 19" in m for m in messages)
    assert not any("At an earlier iterate" in m for m in messages)


def test_a_refusal_with_no_rows_to_name_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    """A truncated-direction refusal that cannot name rows is still disclosed, plainly.

    The judgement is made to refuse without being able to form the rows'
    movement (a non-finite movement, a vanishing or overflowing system).
    The fit is not converged; ``diagnostics()`` records the refusal with no
    rows, and the warning says no record of the rows exists.
    """
    import superglm.solvers.irls_direct._mean_space as irls_direct_mean_space
    from superglm.solvers.mode_score import _unresolved

    monkeypatch.setattr(
        irls_direct_mean_space,
        "truncated_direction_ratio",
        lambda **kwargs: (math.inf, (_unresolved(),)),
    )
    frame, y, fit = _light_cut(_TWO_LINKS, 1.3)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve="gram",
        max_iter=6,
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0")},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(frame[["A", "B"]], y, **fit)
    assert not model.result.converged
    (entry,) = model.diagnostics()["_model"]["unresolved_rows"]
    assert entry["rows"] == [] and entry["row_count"] == 0 and entry["unresolved_basis"]
    assert any("no record of which rows it moves exists" in str(w.message) for w in caught)


@pytest.mark.parametrize("design", ["duplicated column", "nested factors"])
@pytest.mark.parametrize("direct_solve", ["qr", "gram"])
def test_an_exact_alias_on_a_large_design_is_not_refused(
    monkeypatch: pytest.MonkeyPatch, design: str, direct_solve: str
) -> None:
    """claude's High on 7e6ef1ee: an exact alias with an ordinary condition ratio certifies.

    100,000 rows, an offset of +2 so the start is lowered and the true-score
    certificate decides, and an exact alias: ``x2 = x1``, or a factor ``A``
    nested in ``B``.  A third column ``x3 = x1 + 0.005 noise`` gives the
    retained spectrum an ordinary ratio, ``sigma_max / gap ~ 240``, so the
    basis angle ``n eps sigma_max / gap`` is about 5e-9, above ``bar / 4``.
    7e6ef1ee refused every empty support that was not flat to ``bar``, so it
    refused these aliases (``score_stagnated``, a record naming no rows); 0.36.0
    and master certify them.  An empty support is aliasing again unless the
    test is vacuous, at an angle near 1/4.
    """
    import superglm.solvers.irls_direct._mean_space as irls_direct_mean_space

    angles: list[float] = []
    measure = irls_direct_mean_space.null_basis_angle
    monkeypatch.setattr(
        irls_direct_mean_space,
        "null_basis_angle",
        lambda decomposition, rows: angles.append(measure(decomposition, rows)) or angles[-1],
    )
    rng = np.random.default_rng(431)
    n = 100_000
    x1 = rng.uniform(-1.0, 1.0, n)
    level = rng.integers(0, 12, n)
    frame = pd.DataFrame(
        {
            "x1": x1,
            "x2": x1.copy(),
            "x3": x1 + 0.005 * rng.normal(size=n),
            "A": (level // 3).astype(str),
            "B": level.astype(str),
        }
    )
    y = (rng.uniform(size=n) < np.exp(-1.2 + 0.3 * x1 + 0.1 * (level % 3))).astype(float)
    features = (
        {"x1": Numeric(), "x2": Numeric(), "x3": Numeric()}
        if design == "duplicated column"
        else {"x1": Numeric(), "x3": Numeric(), "A": Categorical(), "B": Categorical()}
    )
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features=features,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame[list(features)], y, offset=np.full(n, 2.0))
    assert max(angles) > MODE_CERTIFICATION_BAR / 4.0  # the range 7e6ef1ee refused
    assert model.result.converged
    assert model.result.termination_reason == "converged"
    assert not any(record.unresolved_basis for record in model.result.truncated_directions)


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["positive", "negative"])
def test_a_direction_in_a_penalty_null_space_is_not_bent(sign: float) -> None:
    """claude's Low on 7e6ef1ee and Medium on 4558acb8: a bend within its error is no bend, of either sign.

    Three light levels whose rows are all events, along the direction ``(1,
    2, 3) / 4``: linear, so a second-difference penalty ``S = lambda D'D``
    does not bend it, and ``S d`` is exactly 0 in any summation order (every
    product and partial sum is a multiple of 1/4).  A penalty summed over
    components ``M`` and ``M - S`` with ``|M| ~ 1e6`` forms ``S d`` with
    rounding up to ``gamma_{p+2} (|M| + |M - S|) |d|``.  That rounding is
    injected here, ``sign eta d`` with ``eta`` a power of two inside that
    bound, so the bend ``d' fl(S d)`` is exactly ``sign eta |d|^2`` on every
    platform: inside its error (``gamma_{3p+5} |d|' |S| |d|``), and some
    1e8 times the rows' own curvature.  Both signs read as unbent: a
    recession direction whose events rise, a boundary supremum.  4558acb8
    added the negative bend to ``C``, which went negative; the eigensolver
    dropped it, the step was 0, and the rows were certified at their own
    maximum (ratio 0).  Read as bent, the positive one would be refused as
    unresolved (no ``eta`` is given, so no crossing could be confirmed).
    """
    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
    from superglm.solvers.mode_score import truncated_direction_ratio

    def gamma(k: int) -> float:
        return k * _U / (1.0 - k * _U)

    codes = np.array([-1, -1, -1, -1, 0, 0, 1, 1, 2, 2])
    response = np.array([0.0, 1.0, 0.0, 1.0] + [1.0] * 6)
    weight = np.where(codes < 0, 1e8, 1e-8)
    odds = math.exp(-20.0) / -math.expm1(-20.0)
    score = np.where(codes < 0, weight * (2.0 * response - 1.0), weight)
    fisher = np.where(codes < 0, weight, weight * odds)
    dm = DesignMatrix([CategoricalGroupMatrix(codes, 3)], n=10, p=3)
    second = np.array([[1.0, -2.0, 1.0]])
    penalty = 1e6 * (second.T @ second)
    spread = np.random.default_rng(4).normal(size=(3, 3))
    component = 1e6 * (spread + spread.T)
    magnitude = np.abs(component) + np.abs(component - penalty)
    direction = np.array([[1.0], [2.0], [3.0]]) / 4.0
    d = direction[:, 0]
    assert np.all(penalty @ d == 0.0) and np.all(penalty @ -d == 0.0)
    # the largest power of two whose ``eta |d|`` lies inside forming S d's rounding
    eta = 2.0 ** math.floor(math.log2(np.min(gamma(5) * (magnitude @ d) / d)))
    assert eta * float(d @ d) < gamma(14) * float(d @ (magnitude @ d))  # within the bend's error
    ratio, found = truncated_direction_ratio(
        dm=dm,
        null_basis=direction,
        angle=1e-12,
        mean_x=np.zeros(3),
        row_score=score,
        fisher_weights=fisher,
        response=response,
        positive_prior=np.ones(10, dtype=bool),
        penalty_gradient=np.zeros(3),
        penalty_size=np.zeros(3),
        penalty_apply=lambda v: penalty @ np.asarray(v) + sign * eta * np.asarray(v),
        penalty_size_apply=lambda v: magnitude @ np.abs(np.asarray(v)),
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
    )
    assert ratio > 1.0
    (record,) = found
    assert record.boundary and not record.unresolved_basis and not record.at_maximum
    assert record.rows == (4, 5, 6, 7, 8, 9)


@pytest.mark.parametrize("binned", [False, True])
def test_a_spline_block_bounds_each_row_s_own_l1_sum(binned: bool) -> None:
    """claude's Low on 7e6ef1ee: ``row_abs_sums`` on a spline block stored as ``B R``.

    A sparse (``SparseSSPGroupMatrix``) or binned (``DiscretizedSSPGroupMatrix``)
    block contributes ``|B| (|R| 1)``, which bounds each row's ``sum_j |(B R)_ij|``
    for any signs, and equals it when ``B`` and ``R`` are non-negative.  Both
    are sums of non-negative terms, so they agree to ``gamma`` of their term
    count when they should be equal.
    """
    import scipy.sparse as sp

    from superglm.group_matrix import (
        DesignMatrix,
        DiscretizedSSPGroupMatrix,
        SparseSSPGroupMatrix,
    )
    from superglm.solvers.mode_score import row_abs_sums

    rng = np.random.default_rng(454)
    rows, knots, width = 40, 6, 4
    bins = rng.integers(0, 10, rows)
    unique = np.abs(rng.normal(size=(10, knots))) * (rng.uniform(size=(10, knots)) < 0.6)
    basis = unique[bins]
    for signed in (True, False):
        reparam = rng.normal(size=(knots, width))
        if not signed:
            reparam = np.abs(reparam)
        block = (
            DiscretizedSSPGroupMatrix(unique, reparam, bins)
            if binned
            else SparseSSPGroupMatrix(sp.csr_matrix(basis), reparam)
        )
        sums = row_abs_sums(DesignMatrix([block], n=rows, p=width))
        exact = np.abs(basis @ reparam).sum(axis=1)
        tolerance = 2.0 * (knots * width + 2) * _U / (1.0 - (knots * width + 2) * _U)
        assert np.all(sums >= exact * (1.0 - tolerance))
        if not signed:
            np.testing.assert_allclose(sums, exact, rtol=tolerance, atol=0.0)


def _penalized_event_level(penalty: float, z: np.ndarray | None = None):
    """``_two_level_design`` with level b's rows both events at ``eta = -20`` and its column penalized."""
    dm, response, score, weight = _two_level_design(np.zeros(10) if z is None else z)
    response[4:6] = 1.0
    eta = np.full(10, math.log(0.5))
    eta[4:6] = -20.0
    odds = math.exp(-20.0) / -math.expm1(-20.0)
    score[4:6] = weight[4:6]
    fisher = weight.copy()
    fisher[4:6] = weight[4:6] * odds
    return dm, response, score, fisher, eta


@pytest.mark.parametrize(("penalty", "boundary"), [(2e-8, False), (2e-10, True), (0.0, True)])
def test_a_penalized_events_direction_is_on_the_boundary_only_past_it(
    penalty: float, boundary: bool
) -> None:
    """Codex P1 and claude's Low on #454: a penalty bends the direction, so its maximum can be interior.

    Level b's two light rows are events at ``eta = -20`` along a truncated
    direction whose column carries a penalty ``s``.  Their own Newton step,
    ``sum s_i / (sum f_i + s)``, is about ``2 w / s`` in ``eta``: +1 at ``s =
    2w``, where the penalized maximum along the step is interior (``eta ~
    -19``), and +100 at ``s = 2w / 100``, which carries the rows past ``eta =
    0``: the boundary.  Without a penalty the step is a recession direction:
    the boundary.  a9d5870a read the boundary from the step's sign alone, so
    it labelled the interior maximum a boundary supremum.  The interior one
    is not at its maximum either, so it is refused, but as unresolved.
    """
    from superglm.solvers.mode_score import truncated_direction_ratio

    dm, response, score, fisher, eta = _penalized_event_level(penalty)
    ratio, found = truncated_direction_ratio(
        dm=dm,
        null_basis=np.array([[1.0], [0.0], [0.0]]),
        angle=1e-12,
        mean_x=np.zeros(3),
        row_score=score,
        fisher_weights=fisher,
        response=response,
        positive_prior=np.ones(10, dtype=bool),
        penalty_gradient=np.zeros(3),
        penalty_size=np.zeros(3),
        penalty_apply=lambda v: np.array([penalty * float(v[0]), 0.0, 0.0]),
        penalty_size_apply=lambda v: np.array([penalty * abs(float(v[0])), 0.0, 0.0]),
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
        eta=eta,
    )
    assert ratio > 1.0
    (record,) = found
    assert record.rows == (4, 5)
    assert not record.at_maximum
    assert record.boundary is boundary


@pytest.mark.parametrize(
    "angle",
    [
        1e-3,
        pytest.param(
            1e-2,
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="#431: an empty support within the basis's error passes as aliasing",
            ),
        ),
    ],
)
def test_a_wide_column_does_not_hide_a_light_set_as_aliasing(angle: float) -> None:
    """claude's Medium on #454: the basis's error is each row's own, not the design's widest.

    Beside a dense column spanning -1000 to 1000, #437's bound took every
    row's movement error as ``4 angle`` times the design's l1 bound (1001):
    at ``angle = 1e-3`` that is 4.0, above the light rows' movement of 1, so
    the support was empty and the direction passed as aliasing.  Each row's
    error is now ``4 l1_i (angle ||d||_2 + gamma (max |V|) |t|)`` with its own
    ``l1_i`` (112 on the light rows): at ``1e-3`` the light rows are judged,
    events rising along an unpenalized direction, a boundary supremum.

    At ``1e-2`` their error, 4.5, exceeds their movement again while the
    test is not vacuous: a basis error the angle allows could explain a
    movement of 1 on a row whose l1 sum is 112, so an alias cannot be told
    from a real movement.  That case still passes as aliasing, as on 0.36.0:
    the documented limit, a strict xfail on the boundary record it should
    give, recorded in #431 with its fix (a minimum-norm check of whether the
    movement can be explained by a basis error the angle allows).  Refusing
    that range refused exact aliases on large or ordinarily conditioned
    designs (7e6ef1ee).
    """
    from superglm.solvers.mode_score import truncated_direction_ratio

    dm, response, score, fisher, eta = _penalized_event_level(
        0.0, z=np.linspace(-1000.0, 1000.0, 10)
    )
    ratio, found = truncated_direction_ratio(
        dm=dm,
        null_basis=np.array([[1.0], [0.0], [0.0]]),
        angle=angle,
        mean_x=np.zeros(3),
        row_score=score,
        fisher_weights=fisher,
        response=response,
        positive_prior=np.ones(10, dtype=bool),
        penalty_gradient=np.zeros(3),
        penalty_size=np.zeros(3),
        penalty_apply=lambda v: np.zeros(3),
        penalty_size_apply=lambda v: np.zeros(3),
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
        eta=eta,
    )
    assert ratio > 1.0
    (record,) = found
    assert record.rows == (4, 5)
    assert record.boundary and not record.unresolved_basis


def test_reml_returns_an_all_events_light_cut_naming_its_rows() -> None:
    """claude's Low on #454, then #461: an all-events light cut REML cannot move.

    The cut sits beside a RandomEffect whose smoothing parameter REML
    estimates. Each inner fit ends ``mean_space_boundary`` from the truncated
    set (``mean_space_boundary_unresolved``), and restoring the penalty cannot
    move an unpenalized cut. Master f8e5ac01 certified the inner fits; #454
    then raised ``ObservedModeNotConvergedError``. The fit is now returned not
    converged, the warning names the rows, and the report lists them.
    """
    frame, y, fit = _light_cut(_TWO_LINKS, -20.0, link_responses=(1.0, 1.0))
    shares = {("a1", "b2"): "a1b0", ("a1", "b3"): "a1b0"}
    frame["g"] = [shares.get((a, b), a + b) for a, b in zip(frame["A"], frame["B"], strict=True)]
    model = SuperGLM(
        family="binomial",
        link="log",
        direct_solve="gram",
        features={"A": Categorical(base="a0"), "B": Categorical(base="b0"), "g": RandomEffect()},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(frame[["A", "B", "g"]], y, **fit)
    light = [16, 17, 18, 19]
    rows = [str(w.message) for w in caught if w.category is WeakIdentificationWarning]
    assert any("Rows 16, 17, 18, 19" in m and "towards probability 1" in m for m in rows)
    assert any("mean_space_boundary" in str(w.message) for w in caught)
    assert not model._reml_result.converged
    report = model.diagnostics()["_model"]
    (boundary,) = report["boundary_rows"]
    assert boundary["rows"] == light
    evidence = report["convergence"]["smoothing"]["evidence"]
    assert evidence["test"] == "mean_space_boundary"
    assert evidence["boundary_row_count"] == len(light)
    assert evidence["unresolved_direction"] is True
    _assert_no_published_criterion(model)
    # the terminal boundary visit is in the history the fit publishes
    assert model._reml_result.lambda_history[-1] == model._reml_result.lambdas


def test_the_pull_carries_the_null_basis_error() -> None:
    """claude's #437 Low (PRRT_kwDORfJEl86oT-0e): a light set at its maximum beside a penalized column.

    The truncated direction is level b's, computed with an error of
    ``angle`` along a penalized column ``z`` whose penalty gradient is 1.
    That error reaches the pull ``d' S beta``: brought to the light rows'
    units (2^26) it is ~7e-5, and with the rows' own score zero it sets a
    Newton step of ~5e-5, above the bar.  #437's floor counted the basis
    error in the rows' movement but not in the pull, so it refused the set.
    With the pull's share of the error counted, the rows are at their
    maximum: weakly identified.
    """
    from superglm.solvers.mode_score import truncated_direction_ratio

    z = np.linspace(-1.0, 1.0, 10)
    dm, response, score, weight = _two_level_design(z)
    angle = 1e-12
    basis = np.array([[1.0], [0.0], [angle]])
    ratio, found = truncated_direction_ratio(
        dm=dm,
        null_basis=basis,
        angle=angle,
        mean_x=np.zeros(3),
        row_score=score,
        fisher_weights=weight,
        response=response,
        positive_prior=np.ones(10, dtype=bool),
        penalty_gradient=np.array([0.0, 0.0, 1.0]),
        penalty_size=np.array([0.0, 0.0, 1.0]),
        penalty_apply=lambda v: np.array([0.0, 0.0, float(v[2])]),
        penalty_size_apply=lambda v: np.array([0.0, 0.0, abs(float(v[2]))]),
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
    )
    assert ratio == 0.0
    (record,) = found
    assert record.at_maximum
    assert record.rows == (4, 5)


@pytest.mark.parametrize("along", ["level", "column"])
def test_an_unresolved_null_basis_refuses(along: str) -> None:
    """claude's #437 Low (r4164945870): a basis whose error reaches every row's movement refuses.

    A row moves by at most its l1 bound times the direction's largest
    coefficient, and the basis's error is ``4 (angle + gamma)`` times that.
    At ``angle = 0.3`` every movement lies within the error, so no row can be
    told moved: #437 read the empty support as aliasing and passed the stop.
    It is not resolved, so the claim is refused (``inf``), with a record
    naming the rows the direction visibly moves: beyond the rounding of
    forming ``(X V) t``, ``4 gamma_{p+2} l1_i (max |V|) |t|``.  Along the
    dense column, row 4's entry ``2 gamma_{p+2}`` moves it within that
    rounding, so it is not named (claude's Nit on 4558acb8: the record read
    ``gamma_{p+2} l1_i ||d||_inf`` and named it).
    """
    from superglm.solvers.mode_score import truncated_direction_ratio

    z = np.linspace(-1.0, 1.0, 10)
    gamma = 5 * _U / (1.0 - 5 * _U)  # gamma_{p+2}, p = 3
    z[4] = 2.0 * gamma
    dm, response, score, weight = _two_level_design(z)
    ratio, found = truncated_direction_ratio(
        dm=dm,
        null_basis=np.array([[1.0], [0.0], [0.0]] if along == "level" else [[0.0], [0.0], [1.0]]),
        angle=0.3,
        mean_x=np.zeros(3),
        row_score=score,
        fisher_weights=weight,
        response=response,
        positive_prior=np.ones(10, dtype=bool),
        penalty_gradient=np.zeros(3),
        penalty_size=np.zeros(3),
        penalty_apply=lambda v: np.zeros(3),
        penalty_size_apply=lambda v: np.zeros(3),
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
    )
    assert ratio == math.inf
    (record,) = found
    named = (4, 5) if along == "level" else (0, 1, 2, 3, 5, 6, 7, 8, 9)
    assert record.unresolved_basis and record.rows == named


def test_structural_null_columns_are_not_read_on_the_design() -> None:
    """claude's #437 Low (r4164947185): a column without centred data is not multiplied through.

    ``rank._null_basis`` ends with an exact unit vector per column whose
    centred data are zero (``column_scale`` 0), which moves no row by
    construction.  #437 formed one design product for it on every
    certificate evaluation; only the discarded spectral direction is read.
    """
    from superglm.solvers.mode_score import truncated_direction_ratio

    dm, response, _, _ = _two_level_design(np.zeros(10))
    products: list[int] = []
    matvec = dm.matvec
    dm.matvec = lambda v: products.append(1) or matvec(v)
    ratio, found = truncated_direction_ratio(
        dm=dm,
        null_basis=np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]),
        angle=1e-12,
        mean_x=np.zeros(3),
        row_score=2.0 * response - 1.0,
        fisher_weights=np.ones(10),
        response=response,
        positive_prior=np.ones(10, dtype=bool),
        penalty_gradient=np.zeros(3),
        penalty_size=np.zeros(3),
        penalty_apply=lambda v: np.zeros(3),
        penalty_size_apply=lambda v: np.zeros(3),
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
        column_scale=np.array([1.0, 1.0, 0.0]),
    )
    assert (ratio, found) == (0.0, ())
    assert len(products) == 1


@pytest.mark.parametrize("direct_solve", ["gram", "qr"])
def test_two_nearly_collinear_columns_are_truncated_but_certified(direct_solve: str) -> None:
    """Two numeric columns 1e-9 apart: the factorization truncates their difference, and the fit certifies.

    The truncated direction moves every row (by ~1e-9), so its rows are not
    hidden from the relative score, which governs as before: the flag
    refuses only rows whose score the relative score cannot see.  An offset
    of 3 lowers the start, so the true-score certificate decides.
    """
    import superglm.solvers.irls_direct._mean_space as irls_direct_mean_space

    rng = np.random.default_rng(11)
    n = 3000
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = x1 + 1e-9 * rng.normal(size=n)
    y = (rng.uniform(size=n) < np.exp(-3.0 + 0.8 * x1)).astype(np.float64)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features={"x1": Numeric(), "x2": Numeric()},
    )
    evaluations: list[int] = []
    judge = irls_direct_mean_space.row_set_residual
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            irls_direct_mean_space,
            "row_set_residual",
            lambda **k: evaluations.append(1) or judge(**k),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(pd.DataFrame({"x1": x1, "x2": x2}), y, offset=np.full(n, 3.0))
    assert evaluations
    assert model.result.rank_info.coefficient.rank_truncated
    assert model.result.converged
    assert model.diagnostics()["_model"]["unresolved_rows"] == []


def test_a_truncated_separated_set_is_read_off_its_responses() -> None:
    """``truncated_direction_ratio`` on a reference level whose rows' responses are all 0.

    Its means have drifted to ~0, so its rows' scores and curvature are
    ~1e-30, and a penalty's gradient on the other levels sets the sign of
    their own Newton step: up.  b91ccc04 classed a separation by that step
    moving every row down, so it refused this set, and the REML fit with a
    base level without events ended not converged on four CI platforms.
    The set is read off its responses, as ``row_set_residual`` does: no
    interior maximum, not judged here.
    """
    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
    from superglm.solvers.mode_score import truncated_direction_ratio

    codes = np.repeat([-1, 0, 1], 4)  # the base level a, then b and c
    dm = DesignMatrix([CategoricalGroupMatrix(codes, 2)], n=12, p=2)
    response = np.array([0.0] * 4 + [0.0, 1.0] * 4)
    score = np.concatenate([np.full(4, -1e-30), np.tile([-0.5, 0.5], 4)])
    fisher = np.concatenate([np.full(4, 1e-30), np.full(8, 0.25)])
    mean_x = np.array([0.5, 0.5])
    reference = -np.ones((2, 1)) / math.sqrt(2.0)
    ratio, found = truncated_direction_ratio(
        dm=dm,
        null_basis=reference,
        angle=1e-12,
        mean_x=mean_x,
        row_score=score,
        fisher_weights=fisher,
        response=response,
        positive_prior=np.ones(12, dtype=bool),
        penalty_gradient=np.full(2, 1e-20),
        penalty_size=np.full(2, 1e-20),
        penalty_apply=lambda v: 1e-40 * np.asarray(v),
        penalty_size_apply=lambda v: 1e-40 * np.abs(np.asarray(v)),
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
    )
    assert ratio == 0.0
    assert found == ()


def test_the_truncated_subspace_is_the_heavy_rows_null_space_to_its_derived_angle() -> None:
    """The factorization's truncated subspace in the 1e16 regime, against an exact reference.

    At the two light links' weights the exact Hessian's small eigenvalues
    sit ~1e-26 below its largest, inside the discarded cluster, so its
    truncated subspace is, to ~1e-21, the null space of the heavy rows,
    ``{v : X_h v in span(1)}``, formed here in rational arithmetic.  The
    computed subspace lies within ``null_basis_angle`` of it (LAPACK Users'
    Guide, section 4.7: ``p(n) eps ||A|| / gap``), measured in the
    equilibrated coordinates the decomposition works in.
    """
    from fractions import Fraction

    from superglm.solvers.mode_score import null_basis_angle
    from superglm.solvers.rank import decompose_gram

    frame, _, _ = _light_cut(_TWO_LINKS, -20.0)
    light = np.array([(a, b) in _TWO_LINKS for a, b in zip(frame["A"], frame["B"], strict=True)])
    levels_a, levels_b = ("a1", "a2", "a3"), ("b1", "b2", "b3")
    X = np.column_stack(
        [(frame["A"] == level).to_numpy(float) for level in levels_a]
        + [(frame["B"] == level).to_numpy(float) for level in levels_b]
    )
    weights = np.where(light, 1e-8, 1e8)
    eta = np.where(light, -20.0 - 1.993, math.log(0.5))
    fisher = np.ldexp(weights, -27) * np.exp(eta) / (1.0 - np.exp(eta))
    centred = X - (fisher @ X) / np.sum(fisher)
    decomposition = decompose_gram((centred * fisher[:, None]).T @ centred)
    basis = np.asarray(decomposition.parameter_null_basis)
    # exact: rows [X_h, 1] reduced over the rationals; the null space's slope parts
    table = [
        [Fraction(int(v)) for v in row] + [Fraction(1)] for row in np.unique(X[~light], axis=0)
    ]
    pivots, rank = [], 0
    for column in range(7):
        pivot = next((i for i in range(rank, len(table)) if table[i][column] != 0), None)
        if pivot is None:
            continue
        table[rank], table[pivot] = table[pivot], table[rank]
        table[rank] = [v / table[rank][column] for v in table[rank]]
        for i in range(len(table)):
            if i != rank and table[i][column] != 0:
                factor = table[i][column]
                table[i] = [a - factor * b for a, b in zip(table[i], table[rank], strict=True)]
        pivots.append(column)
        rank += 1
    free = [column for column in range(7) if column not in pivots]
    reference = np.array(
        [
            [float(-table[pivots.index(c)][f]) if c in pivots else float(c == f) for c in range(6)]
            for f in free
        ]
    ).T
    assert basis.shape[1] == reference.shape[1] == 1
    scale = np.asarray(decomposition.column_scale)[:, None]
    computed, _ = np.linalg.qr(basis * scale)
    exact, _ = np.linalg.qr(reference * scale)
    sine = float(np.linalg.norm(exact - computed @ (computed.T @ exact), 2))
    assert sine <= null_basis_angle(decomposition, len(frame))


def _random_blocks(rng: np.random.Generator, count: int) -> tuple[list, int]:
    """A few one-hot blocks over random joint cells, chains and trees among them (``_form_row_sets``)."""
    from superglm.group_matrix import CategoricalGroupMatrix

    levels = rng.integers(1, 9, size=count)
    cells = int(rng.integers(2, 30))
    raw = np.column_stack([rng.integers(0, level + 1, size=cells) for level in levels])
    if rng.uniform() < 0.4:  # mostly chain-like: many bridges
        raw[:, 1] = (raw[:, 0] + rng.integers(0, 2, size=cells)) % (levels[1] + 1)
    codes = np.repeat(raw, rng.integers(1, 4, size=cells), axis=0)
    blocks = [
        CategoricalGroupMatrix(np.where(codes[:, k] == levels[k], -1, codes[:, k]), int(levels[k]))
        for k in range(count)
    ]
    return blocks, int(levels.sum())


def test_joint_cells_are_the_row_sort_of_the_codes() -> None:
    """``_joint_cells`` equals ``np.unique(codes, axis=0, return_inverse=True)``, cells and
    inverse, on its counting, integer-sort and row-sort routes (radix products up to 2**77).
    """
    from superglm.group_matrix import CategoricalGroupMatrix
    from superglm.solvers import mode_score

    rng = np.random.default_rng(1)
    for count, top in [(1, 9), (2, 9), (3, 60), (4, 400), (7, 2000)] * 20:
        rows = int(rng.integers(1, 400))
        levels = rng.integers(1, top, size=count)
        blocks = tuple(
            (0, CategoricalGroupMatrix(rng.integers(0, level + 1, size=rows), int(level)))
            for level in levels
        )
        cells, inverse = mode_score._joint_cells(blocks)
        expected = np.unique(
            np.column_stack([m.codes for _, m in blocks]), axis=0, return_inverse=True
        )
        np.testing.assert_array_equal(cells, expected[0])
        np.testing.assert_array_equal(inverse, np.asarray(expected[1]).reshape(-1))


def test_two_blocks_joint_sets_are_the_bridges_the_svd_keeps() -> None:
    """On 200 random two-block designs the bridge sets are the cells the incidence's SVD keeps.

    The SVD decides a cell by its leverage, within the LAPACK-derived
    resolution (``_joint_cell_sets``); Tarjan's lowpoints decide it as a
    bridge, in integers.  Leverage 1 is a bridge (Spielman & Srivastava 2011,
    Lemma 3), so the two must agree on every design.  Each bridge's direction
    moves its rows by one and every other row by one common amount, exactly.
    """
    from superglm.group_matrix import DesignMatrix
    from superglm.solvers import mode_score

    rng = np.random.default_rng(0)
    bridges = 0
    for _ in range(200):
        blocks, p = _random_blocks(rng, 2)
        held = ((0, blocks[0]), (blocks[0].n_levels, blocks[1]))
        cells = np.unique(np.column_stack([m.codes for m in blocks]), axis=0)
        expected = sorted(cell for cell, _ in mode_score._joint_cell_sets(cells, held))
        sets = mode_score._form_row_sets(held, p)
        found = [] if sets.row_cell is None else sets.cell_sets.toarray() > 0
        assert sorted(int(np.flatnonzero(column)[0]) for column in np.transpose(found)) == expected
        dm = DesignMatrix(blocks, n=len(blocks[0].codes), p=p)
        for index in range(len(expected)):
            bridges += 1
            rows = found[sets.row_cell, index]
            moved = dm.matvec(sets.cell_directions[[index]].toarray().ravel())
            shift = moved[~rows][0] if np.any(~rows) else 0.0
            np.testing.assert_array_equal(moved - shift, rows.astype(np.float64))
    assert bridges > 100


def test_a_bridge_of_two_of_three_blocks_is_a_set_the_joint_cells_miss() -> None:
    """Two crossed 2 x 2 blocks joined by one cell of A and B, a third block C splitting every cell.

    No cell of all three blocks is a set: two cells differing only in C differ
    by ``e_c0 - e_c1``, which the other cells span.  Their union, the (a1,
    b2) cell of A and B, is: it is a bridge of A and B's level graph, and
    adding C's columns only enlarges the range.  4a563fc7 decided the cells
    of all three blocks only, so it held no set there.
    """
    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
    from superglm.solvers import mode_score

    pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3), (1, 2)]
    rows = [(a, b, c) for a, b in pairs for c in (0, 1)]
    blocks = [
        CategoricalGroupMatrix(np.array([row[k] for row in rows]) - 1, n_levels)
        for k, n_levels in enumerate((3, 3, 1))
    ]
    held = ((0, blocks[0]), (3, blocks[1]), (6, blocks[2]))
    cells = np.unique(np.column_stack([m.codes for m in blocks]), axis=0)
    assert mode_score._joint_cell_sets(cells, held) == []
    sets = mode_score._form_row_sets(held, 7)
    assert sets.cell_directions.shape[0] == 1
    assert sets.cell_codes.tolist() == [[0, 1, -1]]  # codes are levels less one
    kept = sets.cell_sets.toarray()[sets.row_cell, 0] > 0
    assert np.array_equal(kept, np.array([(a, b) == (1, 2) for a, b, _ in rows]))
    moved = DesignMatrix(blocks, n=len(rows), p=7).matvec(
        sets.cell_directions[[0]].toarray().ravel()
    )
    np.testing.assert_array_equal(moved - moved[~kept][0], kept.astype(np.float64))


@pytest.mark.parametrize(
    ("score", "penalty", "certified"),
    [
        ((-1e-12, 1e-12), 0.0, True),  # at its maximum, no penalty gradient: exact
        ((-1e-12, 1.5e-12), 0.0, False),  # off its maximum
        ((-1e-12, 1e-12), 1e-16, False),  # a gradient (constraint multipliers) it cannot place
    ],
)
def test_a_bridge_past_the_direction_budget_is_judged_without_its_direction(
    monkeypatch: pytest.MonkeyPatch, score: tuple, penalty: float, certified: bool
) -> None:
    """``row_set_residual`` on the two-cycle bridge with ``_ROW_SET_BRIDGE_NONZEROS = 0``.

    Past the budget a bridge holds no direction.  Its ``|d' S beta|`` is
    bounded by the sum of ``|S beta|`` over its two blocks' columns, since
    the direction's entries are 0 or +-1 there, and its scale leaves the
    penalty's size out: exact where that gradient is zero, refusing where
    it is not.  The bridge's rows weigh 1e-12 beside rows of weight 1, so
    every level and reference set passes whatever the bridge's score: only
    its own set decides.
    """
    from superglm.group_matrix import CategoricalGroupMatrix
    from superglm.solvers import mode_score

    monkeypatch.setattr(mode_score, "_ROW_SET_BRIDGE_NONZEROS", 0)
    pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3), (1, 2)]
    rows = [pair for pair in pairs for _ in range(2)]
    blocks = [CategoricalGroupMatrix(np.array([row[k] for row in rows]) - 1, 3) for k in range(2)]
    sets = mode_score._form_row_sets(((0, blocks[0]), (3, blocks[1])), 6)
    assert sets.bounded.tolist() == [True]
    assert sets.cell_directions.nnz == 0
    quadratics = mode_score.row_set_quadratics(sets, 6, lambda v, magnitude=False: np.zeros_like(v))
    assert quadratics[-1] == 0.0
    row_score = np.tile([-1.0, 1.0], len(pairs))
    row_score[-2:] = score
    ratio = mode_score.row_set_residual(
        sets=sets,
        row_score=row_score,
        response=np.tile([0.0, 1.0], len(pairs)),
        fisher_weights=np.concatenate((np.ones(len(rows) - 2), [1e-12, 1e-12])),
        positive_prior=np.ones(len(rows), dtype=bool),
        eta=np.full(len(rows), math.log(0.5)),
        column_penalty=np.full(6, penalty),
        column_penalty_size=np.full(6, abs(penalty)),
        column_curvature=np.zeros(6),
        set_curvature=quadratics,
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
    )
    assert (ratio <= 1.0) is certified


@pytest.mark.pins_behaviour
def test_the_row_sets_are_formed_once_per_design(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cells, their elimination and any core SVD read the one-hot codes alone (``mode_score.row_sets``).

    They are held in each design's layout cache.  50ff4b7d formed the cells'
    ``np.unique`` and an SVD of their incidence at every certificate
    evaluation: 90 SVDs in this nested REML fit.  The fit evaluates the
    certificate on two designs, its REML search's and the final model's,
    and forms each one's sets once.  Each nested cell is one district's
    rows, already judged as its level, so no cell is kept and no SVD runs.
    Pin the certificate cache with the structural level hold switched off:
    the unrestricted inner fits reach the lower probability clip.
    """
    import superglm.solvers.irls_direct._mean_space as irls_direct_mean_space
    import superglm.solvers.mode_score as mode_score

    formed: list[int] = []
    decided: list[int] = []
    designs: list[int] = []
    form, decide, sets_of = (
        mode_score._form_row_sets,
        mode_score._decide_core,
        irls_direct_mean_space.row_sets,
    )
    monkeypatch.setattr(
        mode_score, "_form_row_sets", lambda *a, **k: formed.append(1) or form(*a, **k)
    )
    monkeypatch.setattr(
        mode_score, "_decide_core", lambda *a, **k: decided.append(1) or decide(*a, **k)
    )
    monkeypatch.setattr(
        irls_direct_mean_space, "row_sets", lambda dm: designs.append(id(dm)) or sets_of(dm)
    )
    frame, y = _districts_in_regions(2)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        separation="ignore",
        features={"c": Categorical(base="first"), "g": RandomEffect()},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y)
    assert len(designs) > len(set(designs))
    assert len(formed) == len(set(designs))
    assert decided == []
    assert mode_score.row_sets(model._dm).row_cell is None


@pytest.mark.parametrize(("slopes", "excluded"), [(32, True), (33, False)])
def test_a_weak_set_at_the_block_limit_is_formed_and_one_past_it_is_refused(
    slopes: int, excluded: bool
) -> None:
    """``_WEAK_BLOCK_LIMIT`` (32): a weak set of 32 slopes is formed and excluded, of 33 refused.

    Each slope's column is one row of Fisher weight 1e-20 beside eight of
    weight 1, its score 1e-16 there, so it misses the bar (relative score
    about 3.5e-7) and is weak; half the block decrement, ``k a^2 / 2e-20``,
    is at most 1.6e-11 against a noise of 1e-10.  Above the limit the
    exclusion is refused, the safe direction, and the slopes stay in the
    ratio.
    """
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.solvers.mode_score import _WEAK_BLOCK_LIMIT, penalized_mode_residual

    assert _WEAK_BLOCK_LIMIT == 32
    n = 8 + slopes
    columns = np.zeros((n, slopes))
    columns[8 + np.arange(slopes), np.arange(slopes)] = 1.0
    dm = DesignMatrix([DenseGroupMatrix(columns)], n=n, p=slopes)
    fisher = np.append(np.ones(8), np.full(slopes, 1e-20))
    score = np.append(np.tile([1.0, -1.0], 4), np.full(slopes, 1e-16))
    sum_w = float(np.sum(fisher))
    mean_x = fisher @ columns / sum_w
    diagonal = fisher @ (columns - mean_x) ** 2
    residual = penalized_mode_residual(
        dm=dm,
        row_score=score,
        fisher_weights=fisher,
        positive_prior=np.ones(n, dtype=bool),
        mean_x=mean_x,
        centered_scale=np.sqrt(diagonal / sum_w),
        alpha=0.0,
        eta_tilde=np.zeros(n),
        penalty_score=np.zeros(slopes),
        penalty_magnitude=np.zeros(slopes),
        penalty_curvature=np.zeros(slopes),
        sum_w=sum_w,
        bar=MODE_CERTIFICATION_BAR,
        decrement_noise=lambda support: 1e-10,
    )
    assert np.all(residual.relative[1:] > MODE_CERTIFICATION_BAR)
    assert bool(np.all(residual.excluded)) is excluded
    assert (residual.ratio() <= 1.0) is excluded


@pytest.mark.parametrize("rows", [8191, 8192, 8193, 16385])
def test_the_weak_block_gram_is_whole_across_its_row_chunks(rows: int) -> None:
    """``_centred_block_gram`` at and across the 8192-row chunk boundary: every row counted once.

    Against the same corrected two-pass cross products formed in one pass
    with ``math.fsum``, to ``gamma_{rows + 4}`` of ``sum w |x~| |x~|'``; the
    support is the rows where either column is nonzero, the last row
    included.
    """
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.solvers.mode_score import _centred_block_gram

    rng = np.random.default_rng(rows)
    columns = rng.normal(size=(rows, 2))
    columns[rows // 3 : rows // 2] = 0.0
    columns[-1] = (2.0, -3.0)
    weights = rng.uniform(0.5, 2.0, rows)
    dm = DesignMatrix([DenseGroupMatrix(columns)], n=rows, p=2)
    mean_x = weights @ columns / float(np.sum(weights))
    gram, support = _centred_block_gram(dm, np.arange(2), mean_x, weights)
    centred = columns - mean_x
    total = math.fsum(weights)
    gamma = (rows + 4) * _U / (1.0 - (rows + 4) * _U)
    for j in range(2):
        for k in range(2):
            first_j = math.fsum(weights * centred[:, j])
            first_k = math.fsum(weights * centred[:, k])
            expected = (
                math.fsum(weights * centred[:, j] * centred[:, k]) - first_j * first_k / total
            )
            size = math.fsum(weights * np.abs(centred[:, j] * centred[:, k]))
            assert abs(gram[j, k] - expected) <= gamma * size, (j, k)
    assert np.array_equal(support, np.any(columns != 0.0, axis=1))


def test_a_lowered_constrained_pspline_fit_is_certified() -> None:
    """Sol's #437 fixture: an increasing PSpline with a constant offset of +2.

    The QP engine certifies the fit in its own coefficients, every fitted
    mean inside the space and above the clip floor.
    """
    rng = np.random.default_rng(8)
    x = rng.uniform(0.0, 1.0, 60)
    y = (rng.uniform(size=60) < 0.1 + 0.3 * x).astype(np.float64)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={"x": PSpline(n_knots=5, constraint=Constraint.fit.increasing)},
    )
    model.fit(pd.DataFrame({"x": x}), y, offset=np.full(60, 2.0))
    assert model.result.converged
    assert model.result.termination_reason == "converged"
    eta = model._dm.matvec(model.result.beta) + model.result.intercept + 2.0
    assert float(eta.max()) < 0.0
    assert float(eta.min()) > np.log(1e-7)


@pytest.mark.parametrize("scale", [100.0, 1.0, 1e-100])
def test_a_constraints_units_do_not_change_the_certificate(scale: float) -> None:
    """Sol's #437 fixture: ``scale * beta >= 0`` at weights 1e-307 and offset +2.

    The constrained maximum is ``beta = 0`` with intercept ``log(1/2) - 2``,
    whatever positive multiple of the row states the constraint.  dbeaf5a3
    divided the active row by Jacobi entries near 2e-307, so ``[[100]]``
    overflowed and raised.  Each row is now normalised to unit length and
    every unit brought to scale first, so the three give one answer: the
    intercept within the few roundings of ``log(1/2) - 2``.
    """
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.types import GroupSlice, LinearConstraintSet

    design = DesignMatrix([DenseGroupMatrix(np.array([[0.0], [1.0], [0.0], [1.0]]))], n=4, p=1)
    groups = [
        GroupSlice(
            "x",
            0,
            1,
            constraints=LinearConstraintSet(A=np.array([[scale]]), b=np.zeros(1)),
            monotone_engine="qp",
        )
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FractionalFrequencyWeightWarning)
        result, _ = fit_irls_direct(
            design,
            np.array([1.0, 0.0, 1.0, 0.0]),
            np.full(4, 1e-307),
            Binomial(),
            LogLink(),
            groups,
            lambda2=0.0,
            offset=np.full(4, 2.0),
            weight_semantics="frequency",
        )
    assert result.converged
    assert result.beta[0] == 0.0
    # certified: with beta = 0 every row shares eta, the intercept's score is
    # c (1 - p / (1 - p)) for c events and c non-events, sum|s| = 2c and its
    # slope in eta 2c / (1 - p) = 4c at p = 1/2, so eta is within bar / 2 of
    # log(1/2), doubled for the curvature's change along the way, plus the
    # intercept's own rounding, u |intercept|
    bound = MODE_CERTIFICATION_BAR + _U * abs(np.log(0.5) - 2.0)
    assert abs(result.intercept - (np.log(0.5) - 2.0)) <= bound


@pytest.mark.parametrize("direct_solve", ["auto", "gram"])
def test_a_constrained_lowered_fit_is_certified_with_its_multipliers(direct_solve: str) -> None:
    """Non-negative step increments on a probability that rises then falls, offset by +1.5.

    Four step columns ``x > 0.2, 0.4, 0.6, 0.8`` with ``beta >= 0``
    (``A = I``) and no penalty: the falling half pushes the last two
    increments against their bound, so two constraints are active at the
    maximum.  The lowered start brings the fit under the binomial/log
    certificate, which tests ``G + A' m`` with ``m >= 0`` there; without the
    multipliers it refused this fit.  Checked against the KKT conditions
    directly, from the true score ``s`` and Fisher weights ``W`` of the
    returned eta, each to the bar the certificate holds it to: the
    intercept's score within ``bar sum|s|``; an inactive increment's centred
    score within ``bar zeta sqrt(D_jj)`` (``zeta = sum|s| / sqrt(sum W)``,
    ``D_jj = sum W (x_j - mean_j)^2``); an active one's no more than that
    above zero, its multiplier ``-G_j`` non-negative.  The no-offset fit
    starts inside, stops on master's rule, and holds the same active set.
    """
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.types import GroupSlice, LinearConstraintSet

    rng = np.random.default_rng(5)
    n = 400
    x = rng.uniform(0.0, 1.0, n)
    y = (rng.uniform(size=n) < 0.1 + 0.3 * np.sin(np.pi * x)).astype(np.float64)
    steps = (x[:, None] > np.array([0.2, 0.4, 0.6, 0.8])[None, :]).astype(np.float64)
    k = steps.shape[1]
    actives = []
    for shift in (0.0, 1.5):
        groups = [
            GroupSlice(
                "steps",
                0,
                k,
                constraints=LinearConstraintSet(A=np.eye(k), b=np.zeros(k)),
                monotone_engine="qp",
            )
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result, _ = fit_irls_direct(
                DesignMatrix([DenseGroupMatrix(steps)], n=n, p=k),
                y,
                np.ones(n),
                Binomial(),
                LogLink(),
                groups,
                lambda2=0.0,
                offset=np.full(n, shift),
                direct_solve=direct_solve,
                weight_semantics="frequency",
            )
        assert result.converged
        assert result.termination_reason == "converged"
        beta = np.asarray(result.beta)
        assert np.all(beta >= 0.0)
        # at its bound to the rounding of the iterate the QP solved for
        active = np.flatnonzero(beta <= 4.0 * _EPS * float(np.sum(np.abs(beta))))
        actives.append(active.tolist())
        if shift == 0.0:
            continue
        assert active.size >= 1
        eta = steps @ beta + result.intercept + shift
        score, fisher = mean_space_score_rows(y, np.ones(n), eta)
        size = float(np.sum(np.abs(score)))
        mean = steps.T @ fisher / float(np.sum(fisher))
        centred = steps - mean
        gradient = centred.T @ score
        scale = size / np.sqrt(float(np.sum(fisher))) * np.sqrt(fisher @ centred**2)
        bar = MODE_CERTIFICATION_BAR
        assert abs(float(np.sum(score))) <= bar * size
        inactive = np.setdiff1d(np.arange(k), active)
        assert np.all(np.abs(gradient[inactive]) <= bar * scale[inactive])
        assert np.all(gradient[active] <= bar * scale[active])
    assert actives[0] == actives[1]


def test_the_weighted_centring_matches_its_definition_on_each_block_type() -> None:
    """``weighted_column_centring`` against ``sum w (x - mean)^2`` formed column by column.

    The function forms the diagonal one pass per block (a one-hot block in
    closed form, every other block over its rows in chunks by the corrected
    two-pass algorithm about the rounded mean); the reference forms every
    column through a design product and sums with ``math.fsum``.  A dense
    column carries an offset of ``1e6``.  A second set of weights puts all
    but 1e-15 of the mass on one row, so a spline column is nearly constant
    over it: its ``Var_w / E_w x^2`` is far below ``n u``, where the raw
    moments of eec69403 (``sum w x^2 - sum_w mean^2``) carry an error of
    ``u sum w x^2``.  Tolerances: ``n`` roundings of each summed term, ``8 n
    eps sum w x~^2``, plus the mean's own rounding, ``eps max|x|`` on each of
    the ``sum w |x~|`` terms; the one-hot closed form's terms are ``sum w
    x^2``.
    """
    rng = np.random.default_rng(11)
    n = 300
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": 1e6 + rng.uniform(size=n),
            "g": rng.choice(["p", "q", "r"], n),
            "s": rng.uniform(size=n),
        }
    )
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={
            "a": Numeric(),
            "b": Numeric(),
            "g": Categorical(),
            "s": BSplineSmooth(n_knots=6),
        },
    )
    model.fit(frame, rng.poisson(1.0, n).astype(np.float64))
    dm = model._dm
    one_hot = np.concatenate(
        [
            np.full(m.shape[1], type(m).__name__ == "CategoricalGroupMatrix")
            for m in dm.group_matrices
        ]
    )
    concentrated = np.full(n, 1e-15)
    concentrated[int(np.argmax(frame["s"].to_numpy() > 0.5))] = 1.0
    for weights in (rng.uniform(0.1, 2.0, n), concentrated):
        mean_x, sum_w, diagonal = weighted_column_centring(dm, weights, weights > 0.0)
        for j in range(dm.p):
            unit = np.zeros(dm.p)
            unit[j] = 1.0
            column = np.asarray(dm.matvec(unit), dtype=np.float64)
            mean = math.fsum(weights * column) / math.fsum(weights)
            centred = column - mean
            expected = math.fsum(weights * centred**2)
            terms = 8.0 * n * _EPS * math.fsum(weights * (column**2 if one_hot[j] else centred**2))
            terms += (
                4.0 * _EPS * float(np.max(np.abs(column))) * math.fsum(weights * np.abs(centred))
            )
            assert abs(diagonal[j] - expected) <= terms, (j, diagonal[j], expected, terms)
            assert abs(mean_x[j] - mean) <= 4.0 * n * _EPS * float(np.max(np.abs(column)))
        assert sum_w == pytest.approx(float(np.sum(weights)), rel=4.0 * n * _EPS)


def test_weight_and_penalty_scales_never_certify_a_wrong_maximum() -> None:
    """Sol's #437 fixture under every weight scale times penalty scale, subnormal weights too.

    Intercept and slope ``x = (-1, -1, 1, 1)``, ``y = (0, 1, 0, 1)``, offsets
    ``(2, 2, 3, 3)`` (a lowered start), weights ``w`` and penalty ``s`` on
    the slope.  The maximum depends only on ``r = s / w``; the reference
    solves it by Newton's method on the exact score, with ``r`` taken as 0
    below 1e-30 and as 1e30 above 1e30, where the slope's maximum no longer
    moves at float64 resolution.  d1496789 certified a wrong point at ``w =
    1e-100, s = 1e300`` (one global power of two had sent the data to zero
    beside the penalty).  Every certified fit must sit within the
    certificate's bound of the reference, doubled because the penalty's own
    term in a slope's scale is bounded at the maximum by the data score it
    balances.  At normal weights every fit is certified; at the smallest
    subnormal weight, whose rows carry one bit, the fit may only refuse.
    """
    x = np.array([-1.0, -1.0, 1.0, 1.0])
    y = np.array([0.0, 1.0, 0.0, 1.0])
    offset = np.array([2.0, 2.0, 3.0, 3.0])
    design = np.column_stack([np.ones(4), x])

    def reference(ratio: float) -> np.ndarray:
        theta = np.array([-4.0, 0.0])
        for _ in range(200):
            eta = design @ theta + offset
            odds = np.exp(eta) / -np.expm1(eta)
            score = design.T @ (y - (1.0 - y) * odds) - np.array([0.0, ratio * theta[1]])
            information = design.T @ (((1.0 - y) * odds / -np.expm1(eta))[:, None] * design)
            step = np.linalg.solve(information + np.diag([0.0, ratio]), score)
            fraction = 1.0
            while np.any(design @ (theta + fraction * step) + offset >= 0.0):
                fraction /= 2.0
            theta = theta + fraction * step
            if np.max(np.abs(fraction * step)) <= 4.0 * _EPS * (1.0 + np.max(np.abs(theta))):
                break
        return theta

    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.types import GroupSlice

    scales = (1e-300, 1e-100, 1.0, 1e100, 1e300)
    for w in (float(np.nextafter(0.0, 1.0)), *scales):
        for s in scales:
            log_ratio = math.log10(s) - math.log10(w)
            ratio = 0.0 if log_ratio < -30.0 else (1e30 if log_ratio > 30.0 else 10.0**log_ratio)
            theta = reference(ratio)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FractionalFrequencyWeightWarning)
                result, _ = fit_irls_direct(
                    DesignMatrix([DenseGroupMatrix(x[:, None])], n=4, p=1),
                    y,
                    np.full(4, w),
                    Binomial(),
                    LogLink(),
                    [GroupSlice("x", 0, 1)],
                    lambda2=0.0,
                    offset=offset,
                    S_override=np.array([[s]]),
                    weight_semantics="frequency",
                )
            if w >= np.finfo(np.float64).tiny:
                assert result.converged, (w, s)
            if result.converged:
                eta = x * result.beta[0] + result.intercept + offset
                bound = 2.0 * _certified_eta_bound(design, y, offset, theta)
                assert np.max(np.abs(eta - (design @ theta + offset))) <= bound, (w, s)


def test_an_intercept_only_fit_at_the_smallest_weight_is_never_certified_wrong() -> None:
    """Sol's #437 fixture: an intercept-only fit with every weight ``nextafter(0, 1)``.

    The row products ``w odds`` underflowed before d1496789's power of two
    could lift them, the rounded scores cancelled exactly, and it certified
    an intercept of -3.5 (probabilities 0.223 and 0.607; the maximum, 0.232
    and 0.629, has a relative score of 0.045 there).  The weights are now
    normalised before any product.  This fit cannot reach the maximum on one
    bit of weight, so it ends not converged, never certified elsewhere.
    Master returns it not converged at an infeasible state.
    """
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        weight_semantics="frequency",
        features={},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FractionalFrequencyWeightWarning)
        model.fit(
            pd.DataFrame(index=range(4)),
            np.array([0.0, 1.0, 0.0, 1.0]),
            offset=np.array([2.0, 2.0, 3.0, 3.0]),
            sample_weight=np.full(4, np.nextafter(0.0, 1.0)),
        )
    eta = model.result.intercept + np.array([2.0, 2.0, 3.0, 3.0])
    reference = _log_binomial_maximum(
        np.ones((4, 1)), np.array([0.0, 1.0, 0.0, 1.0]), np.array([2.0, 2.0, 3.0, 3.0])
    )
    # the certificate is relative, so its bound does not depend on the
    # weights' scale: unit weights give the same value as nextafter(0, 1)
    bound = _certified_eta_bound(
        np.ones((4, 1)), np.array([0.0, 1.0, 0.0, 1.0]), np.array([2.0, 2.0, 3.0, 3.0]), reference
    )
    at_maximum = abs(float(eta[0] - (reference[0] + 2.0))) <= bound
    assert not model.result.converged or at_maximum


def _true_laml(
    design: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    rho: float,
    theta: np.ndarray | None = None,
    weights: np.ndarray | None = None,
):
    """``(V, size, condition)``: the model's own LAML at ``rho``, its terms' sizes and ``H``'s condition.

    ``V = -l(theta) + (lambda |b|^2 + log|H| - q rho) / 2`` with ``l`` the
    exact weighted log-likelihood by ``log1mexp`` and ``H`` the weighted
    observed information plus ``lambda`` on the ``q`` random effects.
    ``theta = (alpha, b)`` is evaluated as given, or found as the penalized
    mode by Newton's method on the exact score, with halved steps that stay
    inside the mean space.
    """
    lam = math.exp(rho)
    q = design.shape[1] - 1
    penalty = np.diag([0.0] + [lam] * q)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    carried = w > 0.0

    def log_likelihood(eta: np.ndarray) -> np.ndarray:
        rows = np.zeros_like(eta)
        e = eta[carried]
        complement = np.where(e > -math.log(2.0), np.log(-np.expm1(e)), np.log1p(-np.exp(e)))
        rows[carried] = w[carried] * (y[carried] * e + (1.0 - y[carried]) * complement)
        return rows

    def information_at(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        odds = np.zeros_like(eta)
        curvature = np.zeros_like(eta)
        e = eta[carried]
        odds[carried] = np.exp(e) / -np.expm1(e)
        curvature[carried] = w[carried] * (1.0 - y[carried]) * odds[carried] / -np.expm1(e)
        score = design.T @ (w * (y - (1.0 - y) * odds))
        return score, design.T @ (curvature[:, None] * design) + penalty

    if theta is None:
        theta = np.zeros(design.shape[1])
        theta[0] = -1.0 - float(np.max(offset[carried]))
        for _ in range(200):
            score, information = information_at(design @ theta + offset)
            step = np.linalg.solve(information, score - penalty @ theta)
            fraction = 1.0
            while np.any((design @ (theta + fraction * step) + offset)[carried] >= 0.0):
                fraction /= 2.0
            theta = theta + fraction * step
            if np.max(np.abs(fraction * step)) <= 4.0 * _EPS * (1.0 + np.max(np.abs(theta))):
                break
    eta = design @ theta + offset
    information = information_at(eta)[1]
    rows = log_likelihood(eta)
    quadratic = lam * float(theta[1:] @ theta[1:])
    log_det = float(np.linalg.slogdet(information)[1])
    value = -float(np.sum(rows)) + 0.5 * (quadratic + log_det - q * rho)
    size = float(np.sum(np.abs(rows))) + quadratic + abs(log_det) + q * abs(rho)
    return value, size, float(np.linalg.cond(information))


def _deep_event_levels(deep_y: float = 1.0, deep_offset: float = -25.0, deep_levels: int = 8):
    """Eight levels of 20 rows (1 to 12 events), plus one row ``deep_y`` at ``deep_offset`` in the first ``deep_levels``."""
    events = [1, 3, 6, 10, 2, 8, 4, 12]
    levels, y, offset = [], [], []
    for k, count in enumerate(events):
        for r in range(20):
            levels.append(f"l{k}")
            y.append(1.0 if r < count else 0.0)
            offset.append(0.0)
        if k < deep_levels:
            levels.append(f"l{k}")
            y.append(deep_y)
            offset.append(deep_offset)
    levels_arr = np.array(levels)
    design = np.column_stack(
        [np.ones(len(levels))]
        + [(levels_arr == name).astype(np.float64) for name in sorted(set(levels))]
    )
    return levels_arr, np.array(y), np.array(offset), design


def _laml_noise(design: np.ndarray, size: float, condition: float) -> float:
    """The rounding of ``_true_laml``'s sum: ``gamma_{n+p+4}`` of its sizes, ``p gamma_p cond(H)`` for ``log|H|``."""
    n, p = design.shape

    def gamma(k: int) -> float:
        return k * _U / (1.0 - k * _U)

    return gamma(n + p + 4) * size + p * gamma(p) * condition


def _fixed_lambda_criterion(levels, y, offset, design, rho: float, weights=None):
    """A fixed-lambda ``fit_reml``, its published criterion, and the model's LAML at the fit's own state.

    Evaluated at the fit's own coefficients, not at a reference mode, so the
    inner mode's own error (certified to the bar, entering ``log|H|`` to first
    order) does not enter the comparison: both sides are one expression at
    one state, and agree to the rounding of each, ``_laml_noise``.
    """
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={"g": RandomEffect(lambda_policy=LambdaPolicy.fixed(math.exp(rho)))},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(pd.DataFrame({"g": levels}), y, offset=offset, sample_weight=weights)
    result = model._reml_result.pirls_result
    theta = np.concatenate(([result.intercept], result.beta))
    value, size, condition = _true_laml(design, y, offset, rho, theta=theta, weights=weights)
    return model, value, _laml_noise(design, size, condition)


def test_reml_reads_the_models_own_laml_at_a_true_score_mode() -> None:
    """At a fixed lambda, the REML criterion at a Newton-ended true-score mode is the model's own LAML.

    The inner solve ends on the binomial/log certificate under Newton steps
    (``PIRLSResult.mean_space_true_mode``), so the criterion reads the
    model's likelihood, and its observed curvature at the unclipped mean.
    eec69403 read both off the clip: its criterion sat -1.3e-5 from the
    model's here, most of it from the event rows' curvature (about -5e-5 a
    row at the clip, zero in the model).  The two sides share no additive
    constant to remove (the binomial likelihood has none).
    """
    levels, y, offset, design = _deep_event_levels()
    model, value, noise = _fixed_lambda_criterion(levels, y, offset, design, 1.36)
    assert model._reml_profile["irls_mean_space_newton_iters"] > 0
    assert model._reml_result.pirls_result.mean_space_true_mode
    assert abs(model._reml_result.objective - value) <= 2.0 * noise


@pytest.mark.parametrize("convergence", ["coefficients", "mode_score"])
def test_a_fisher_certified_stop_beside_a_clipped_row_is_the_models_mode(convergence: str) -> None:
    """A Fisher stop the true-score certificate confirms is flagged as the model's mode, as a Newton one is.

    One non-event row at offset -20, below the floor, beside 200 rows near
    p = 0.2: Fisher steps credit it with the clip's score, ``-1e-7``
    against ``-e^eta``, within the bar, so the clipped stop passes and the
    true-score certificate confirms it without Newton steps.  The state is
    the model's mode all the same, so ``mean_space_true_mode`` is set and a
    REML criterion read there reads the model's likelihood and curvature
    (``test_reml_reads_the_models_own_laml_at_a_true_score_mode``).
    430a423a set it only under Newton, so its criterion read the clip here,
    about 1e-7 a row off, and stepped between candidates certified one way
    and the other.
    """
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.types import GroupSlice

    rng = np.random.default_rng(3)
    x = np.append(rng.uniform(-1.0, 1.0, 200), 0.0)
    y = np.append((rng.uniform(size=200) < 0.2 + 0.1 * x[:200]).astype(np.float64), 0.0)
    offset = np.append(np.zeros(200), -20.0)
    profile: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, _ = fit_irls_direct(
            DesignMatrix([DenseGroupMatrix(x[:, None])], n=201, p=1),
            y,
            np.ones(201),
            Binomial(),
            LogLink(),
            [GroupSlice("x", 0, 1)],
            lambda2=0.0,
            offset=offset,
            weight_semantics="frequency",
            profile=profile,
            convergence=convergence,
        )
    assert result.converged
    assert profile.get("irls_mean_space_newton_iters", 0) == 0
    assert result.mean_space_true_mode


@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
def test_a_rare_event_random_effect_level_is_certified_at_its_own_mode(direct_solve: str) -> None:
    """claude's #437 fixture: a random-effect level of one event row at offset -40 beside two heavy levels.

    ``RandomEffect`` at a fixed lambda of 1.  The event row's score is its
    weight, 1, wherever its mean is, so the level's own stationarity ``1 -
    lambda beta_c = 0`` puts its mode at ``beta_c = 1`` exactly.  Clipped
    Fisher scoring credits the row with about ``e^eta / 1e-7`` of that score
    and stops near ``beta_c = 0``.  Master and 3520abec certified it there;
    3520abec's level ``zeta`` loosened the level's test by ``mu^(-1/2)``.
    Certified on its own rows, ``|1 - lambda beta_c| <= bar (1 + lambda
    |beta_c|)``, so ``beta_c`` is within ``2 bar`` of 1, doubled.
    """
    rng = np.random.default_rng(5)
    levels = np.array(["a"] * 200 + ["b"] * 200 + ["c"])
    y = np.append((rng.uniform(size=400) < 0.2).astype(np.float64), 1.0)
    weights = np.append(np.full(400, 5e6), 1.0)
    offset = np.append(np.zeros(400), -40.0)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        weight_semantics="frequency",
        features={"g": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0))},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(pd.DataFrame({"g": levels}), y, offset=offset, sample_weight=weights)
    assert model.result.converged
    assert abs(float(model.result.beta[2]) - 1.0) <= 4.0 * MODE_CERTIFICATION_BAR


def _districts_in_regions(districts_in_r: int) -> tuple[pd.DataFrame, np.ndarray]:
    """``RandomEffect`` districts nested in ``Categorical`` regions; region ``r`` has no events.

    Regions ``p`` and ``q`` hold four districts of 60 rows each, at event
    probabilities 0.15 and 0.3; region ``r`` holds ``districts_in_r``
    districts of 40 rows, every response zero.
    """
    rng = np.random.default_rng(11)
    region: list[str] = []
    district: list[str] = []
    y: list[float] = []
    for name, probability in (("p", 0.15), ("q", 0.3)):
        for k in range(4):
            region += [name] * 60
            district += [f"{name}{k}"] * 60
            y += (rng.uniform(size=60) < probability).astype(np.float64).tolist()
    for k in range(districts_in_r):
        region += ["r"] * 40
        district += [f"r{k}"] * 40
        y += [0.0] * 40
    return pd.DataFrame({"c": region, "g": district}), np.array(y)


def _random_effect_distances(
    model: SuperGLM, y: np.ndarray, lam: float
) -> list[tuple[float, float]]:
    """Each ``RandomEffect`` level's distance to its own penalized maximum along its column.

    ``(|t*|, bound)`` per level: ``t*`` maximizes ``sum_R l_i(eta_i + t) - lam
    (beta_l + t)^2 / 2`` over the level's rows (Newton's method; the
    function is ``lam``-strongly concave).  The bound is the row-set test's:
    a set it passes by distance is within ``bar``; one it passes by its
    relative score has ``|g| <= bar (sum_R |s| + lam |beta_l|)``, so ``|t*| <=
    |g| / lam`` is within that over ``lam``.  Doubled for this oracle's own
    rounding. Rows excluded by a REML level hold are outside the solve and contribute nothing.
    """
    dm = model._dm
    beta = np.asarray(model.result.beta, dtype=np.float64)
    eta = dm.matvec(beta) + float(model.result.intercept)
    start = sum(matrix.shape[1] for matrix in dm.group_matrices[:-1])
    levels = dm.group_matrices[-1]
    out = []
    solved = np.ones(dm.n, dtype=bool)
    solved[model.result.separated_rows] = False
    for level in range(levels.n_levels):
        rows = solved & (levels.codes == level)
        events, base = y[rows] > 0.0, eta[rows]
        coefficient = float(beta[start + level])
        with np.errstate(under="ignore"):
            odds = np.exp(base) / -np.expm1(base)
        scale = float(np.sum(np.where(events, 1.0, odds))) + lam * abs(coefficient)
        t = 0.0
        for _ in range(100):
            with np.errstate(under="ignore"):
                shifted = base + t
                odds = np.exp(shifted) / -np.expm1(shifted)
                gradient = float(np.sum(np.where(events, 1.0, -odds))) - lam * (coefficient + t)
                curvature = float(np.sum(np.where(events, 0.0, odds / -np.expm1(shifted)))) + lam
            t += gradient / curvature
        out.append((abs(t), 2.0 * MODE_CERTIFICATION_BAR * max(1.0, scale / lam)))
    return out


@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
@pytest.mark.parametrize("districts_in_r", [1, 2])
def test_a_random_effect_level_inside_a_level_without_events_is_certified_at_its_own_mode(
    districts_in_r: int, direct_solve: str
) -> None:
    """claude's #437 fixture: districts nested in regions, region ``r`` without events, lambda fixed at 1.

    Region ``r``'s free column carries the separation, and each step
    returns the coefficients of the districts inside it to about zero (with
    one district exactly: the step's two stationarity rows leave ``lambda
    (beta_l + delta_l) = 0``).  Such a district's rows score ``-sum w odds``,
    one-signed, against a penalty gradient near zero, so its relative score
    reads about 1 at every iterate however far its mean falls; once ``odds``
    underflows its bar does too.  50ff4b7d ended the fit ``score_stagnated``
    where master converges.  The district's direction carries the penalty,
    so its penalized maximum along it is finite and the set passes by its
    distance to it, ``|g| / lambda`` within the bar.  Every district is then
    within the certificate's bound of its own penalized maximum.
    """
    frame, y = _districts_in_regions(districts_in_r)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features={
            "c": Categorical(base="first"),
            "g": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0)),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y)
    assert model.result.converged
    for distance, bound in _random_effect_distances(model, y, 1.0):
        assert distance <= bound, (distance, bound)


@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
@pytest.mark.parametrize("design", ["crossed", "nested"])
def test_reml_with_a_separated_level_converges_as_on_master(design: str, direct_solve: str) -> None:
    """claude's #437 questions: an unpenalized level without events under ``fit_reml``.

    Crossed with a ``RandomEffect``, or holding two of its levels.  The
    level's maximum is at ``eta -> -infinity``: its rows' responses are all
    zero and its direction carries no penalty, so the row-set test leaves it
    out.  Its global relative score falls like ``sqrt(mu)`` as its mean
    falls, and the stop passes once that is within the bar; the weak test at
    the final mode (``reml.identified.final_mode_weak_slopes``) then
    discloses it.  In the nested design the two ``RandomEffect`` levels
    inside it are penalized sets, each certified by its distance to its own
    penalized maximum; 50ff4b7d ended that fit ``score_stagnated``.  Both
    converge, as on master, and disclose the level, also as left out of
    smoothing-parameter selection: the Laplace term leaves its separated
    direction out (``reml.identified.separated_directions``).
    """
    if design == "crossed":
        rng = np.random.default_rng(7)
        n = 600
        category = rng.choice(["p", "q", "r"], n)
        group = rng.choice([f"g{k}" for k in range(8)], n)
        probability = np.where(category == "r", 0.0, np.where(category == "p", 0.15, 0.3))
        y = (rng.uniform(size=n) < probability).astype(np.float64)
        frame = pd.DataFrame({"c": category, "g": group})
    else:
        frame, y = _districts_in_regions(2)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features={"c": Categorical(base="first"), "g": RandomEffect()},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(frame, y)
    assert model.result.converged
    assert model.diagnostics()["c"]["weakly_identified"] == [1]  # level r
    assert model.diagnostics()["_model"]["excluded_from_smoothing_selection"] == ["c[r]"]
    # the level is disclosed once, by the fit's separation warning
    messages = [str(w.message) for w in caught if w.category is WeakIdentificationWarning]
    assert not any("c[r]" in m for m in messages)
    assert any("'c' level 'r'" in str(w.message) for w in caught if w.category is SeparationWarning)


def _separated_region_districts() -> tuple[pd.DataFrame, np.ndarray]:
    """25 regions of 12 districts of 8 rows; the base region and two more without events."""
    rng = np.random.default_rng(5)
    regions, districts, per = 25, 12, 8
    probability = rng.uniform(0.05, 0.3, regions)
    probability[:3] = 0.0
    region = np.repeat(np.arange(regions), districts * per)
    district = np.repeat(np.arange(regions * districts), per)
    shift = rng.normal(0.0, 0.3, regions * districts)
    p = np.minimum(probability[region] * np.exp(shift[district]), 0.9)
    y = (rng.uniform(size=len(p)) < p).astype(np.float64)
    frame = pd.DataFrame({"c": [f"r{k:02d}" for k in region], "g": [f"d{k:04d}" for k in district]})
    return frame, y


def test_reml_at_a_separated_level_does_not_move_with_a_constant_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A constant offset with an intercept does not move lambda-hat, with a level without events.

    The base region and two others have no events, so their directions'
    supremum is at ``eta -> -infinity``.  1ffcacec's true-likelihood REML read
    those directions' vanishing curvature into ``log|H|`` at wherever PIRLS
    stopped its drift.  V(lambda) then moved with the offset by far more than
    its stop rule, the search never converged, and lambda-hat landed between
    2.2 and 5.1 for offsets 0, +1.5, -3 and a lowered start.  The Laplace term
    now leaves those directions out (``reml.identified.separated_directions``).
    And a Newton step on a truncated structured factor now keeps the
    iterate's component along a truncated direction: solving for the iterate
    reset a separated region's coefficient each step, the full step was
    refused and the inner fits stagnated (without it three of the four
    searches end unconverged).

    Each final fit converges, the four objectives agree within twice the REML
    stop rule ``reml_tol (1 + |V|)`` (as the two backends' do), and the four
    lambda-hats within what that resolution allows on V's curvature
    ``V''`` in ``log lambda``, measured beside the optimum:
    ``|rho_a - rho_b| <= 2 sqrt(2 epsilon / V'')`` with ``epsilon`` twice the
    stop rule.  The criterion at a fixed lambda agrees across offsets within
    the same resolution.  The fourth offset lowers the start into the mean
    space, checked.  The searches' own stop flag is not asserted: on this
    family of fixtures with no level without events, six seeds of eight end
    ``line_search_failed`` at the optimum on every offset, lambda-hat agreeing
    to 1e-6, and the flag varies across platforms.  (The structured
    increment's own test is the warm-started solve below.)
    """
    import superglm.solvers.irls_direct._fit as irls_direct

    lowered: list[bool] = []
    interior_start = irls_direct.interior_start_intercept

    def recording(family, link, eta, weights, intercept, **kwargs):
        start = interior_start(family, link, eta, weights, intercept, **kwargs)
        lowered.append(start != intercept)
        return start

    monkeypatch.setattr(irls_direct, "interior_start_intercept", recording)
    frame, y = _separated_region_districts()

    def fit(offset_value: float, policy=None) -> SuperGLM:
        model = SuperGLM(
            family="binomial",
            link="log",
            selection_penalty=0.0,
            features={
                "c": Categorical(base="first"),
                "g": RandomEffect() if policy is None else RandomEffect(lambda_policy=policy),
            },
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit_reml(frame, y, offset=np.full(len(y), offset_value))
        return model

    lowering = -float(np.log(np.mean(y))) + 0.5
    fits = {}
    for offset_value in (0.0, 1.5, -3.0, lowering):
        lowered.clear()
        fits[offset_value] = fit(offset_value)
        assert any(lowered) is (offset_value == lowering), offset_value
    for model in fits.values():
        assert model.result.converged
    # the levels r01 and r02, and the base region r00, each named as itself
    profile = fits[0.0]._reml_profile
    assert profile["reml_laplace_separated_labels"] == ("c[r01]", "c[r02]", "c[r00]")
    objectives = np.array([float(model._reml_result.objective) for model in fits.values()])
    tolerance = float(fits[0.0]._reml_profile["reml_tol_resolved"])
    epsilon = 2.0 * tolerance * (1.0 + float(np.max(np.abs(objectives))))
    assert float(np.ptp(objectives)) <= epsilon
    rho = np.log([float(next(iter(model._reml_lambdas.values()))) for model in fits.values()])
    beside = float(np.exp(rho[0] + 0.5))
    away = {
        offset_value: fit(offset_value, LambdaPolicy.fixed(beside)) for offset_value in (0.0, -3.0)
    }
    values = [float(model._reml_result.objective) for model in away.values()]
    assert abs(values[0] - values[1]) <= epsilon
    curvature = 2.0 * (values[0] - float(objectives[0])) / 0.5**2
    assert curvature > 0.0
    assert float(np.ptp(rho)) <= 2.0 * math.sqrt(2.0 * epsilon / curvature)


@pytest.mark.parametrize("lam", [2.0, 8.0])
def test_a_warm_structured_newton_solve_keeps_a_truncated_direction_where_it_is(lam: float) -> None:
    """A structured solve warm-started with two regions without events drifted to -1e8.

    Their rows' curvature has underflowed, so the structured factor truncates
    their directions.  1ffcacec's Newton step solved for the iterate, whose
    minimum-norm solution reset those coefficients each step: the full step
    was refused, every accepted step was halved, and the solve ended
    ``score_stagnated``.  REML's warm-started inner solves stalled the same
    way, and the search stopped far from the optimum (16.95 against 29.98 on
    2,000 districts in 50 regions).  A Newton step on a truncated structured
    factor now takes the increment, which leaves the iterate where it is along
    a truncated direction, and the solve converges.  Asserted on the solve's
    own record: Newton steps ran, at least one as the increment on a truncated
    structured factor, and the two regions' rows end far below the clip floor,
    not reset toward the intercept.
    """
    frame, y = _separated_region_districts()
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={
            "c": Categorical(base="first"),
            "g": RandomEffect(lambda_policy=LambdaPolicy.fixed(5.0)),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y)
    beta = np.array(model.result.beta, dtype=np.float64)
    beta[:2] = -1e8  # the two non-base regions without events
    profile: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, _ = fit_irls_direct(
            X=model._dm,
            y=y,
            weights=np.ones(len(y)),
            family=Binomial(),
            link=LogLink(),
            groups=model._groups,
            lambda2={name: lam for name in model._reml_result.lambdas},
            reml_penalties=model._reml_penalties,
            direct_solve="structured",
            weight_semantics="prior",
            beta_init=beta,
            intercept_init=float(model.result.intercept) - 3.0,
            convergence="mode_score",
            profile=profile,
        )
    assert result.converged, result.termination_reason
    assert profile.get("irls_mean_space_newton_iters", 0) > 0
    assert profile.get("irls_truncated_newton_increments", 0) > 0
    regions = model._dm.group_matrices[0].codes
    eta = model._dm.matvec(result.beta) + result.intercept
    assert float(np.max(eta[(regions == 0) | (regions == 1)])) < math.log(1e-7)


@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
def test_a_stalled_interior_solve_takes_newton_steps(direct_solve: str) -> None:
    """A log-link binomial REML fit whose interior Fisher scoring stalls near probability 1 would fail its line search instead of switching to Newton steps.

    Tests 100 widely spread levels (average 0.2) on both Gram and structured solvers.
    Mutation: keeping stalled interior fits on Fisher steps ends in ``line_search_failed``.
    """
    rng = np.random.default_rng([1, 100])
    level = rng.integers(0, 100, 1_000)
    mean = np.minimum(0.2 * np.exp(0.6 * rng.normal(size=100)), 0.95)
    y = (rng.uniform(size=1_000) < mean[level]).astype(float)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features={"x": Numeric(), "g": RandomEffect()},
    ).fit_reml(pd.DataFrame({"g": level.astype(str), "x": rng.uniform(size=1_000)}), y)
    assert model.result.converged, model._reml_result.termination_reason
    # Check that the penalised score of the model's likelihood vanishes at the published fit.
    dm, beta = model._dm, model.result.beta
    mu = np.exp(dm.matvec(beta) + model.result.intercept)
    score = dm.rmatvec((y - mu) / (1.0 - mu))
    penalty = np.r_[0.0, np.full(dm.p - 1, model._reml_result.lambdas["g"])] * beta
    np.testing.assert_allclose(score, penalty, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_a_structured_newton_step_of_curves_per_level_reads_the_event_rows(
    basis: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A structured mean-space Newton step for an ``fs`` or ``sz`` factor smooth would drop event-row scores and diverge from the dense route.

    Event rows carry nonzero score with zero curvature, which ``Wz / W`` loses unless solved
    as an increment; checks step counts, predictions and that Newton rounds skip the full solve.
    """
    from superglm.solvers.irls_direct import _structured

    full_solve, full = _structured.solve_augmented_normal_equations, []
    monkeypatch.setattr(
        _structured,
        "solve_augmented_normal_equations",
        lambda *args, **kwargs: full.append(1) or full_solve(*args, **kwargs),
    )
    rng = np.random.default_rng(5)
    n = 800
    frame = pd.DataFrame({"x": rng.uniform(size=n), "c": rng.integers(0, 6, n).astype(str)})
    y = (rng.uniform(size=n) < 0.5 + 0.2 * np.sin(5.0 * frame["x"])).astype(float)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={"x": Spline(k=5)},
        interactions=[FactorSmooth("x", group="c", k=5, basis=basis)],
    ).fit_reml(frame, y, max_reml_iter=1)
    full.clear()
    eta, steps = {}, {}
    for solver in ("gram", "structured"):
        profile: dict = {}
        result, _ = fit_irls_direct(
            X=model._dm,
            y=y,
            weights=np.ones(n),
            family=Binomial(),
            link=LogLink(),
            groups=model._groups,
            lambda2={name: 10.0 for name in model._reml_result.lambdas},
            reml_penalties=model._reml_penalties,
            direct_solve=solver,
            weight_semantics="prior",
            beta_init=np.zeros(model._dm.p),
            intercept_init=-3.0,
            convergence="mode_score",
            profile=profile,
        )
        assert result.direct_backend == solver
        assert result.converged, result.termination_reason
        steps[solver] = (result.n_iter, profile.get("irls_mean_space_newton_iters", 0))
        eta[solver] = model._dm.matvec(result.beta) + result.intercept
    assert steps["gram"][1] > 0
    assert steps["structured"] == steps["gram"]
    assert len(full) == steps["structured"][0] - steps["structured"][1]
    np.testing.assert_allclose(eta["structured"], eta["gram"], rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("direct_solve", ["gram", "qr"])
def test_a_penalized_set_whose_distance_bar_underflows_is_judged_by_its_score(
    direct_solve: str,
) -> None:
    """``S_override = 1e-16 I`` on a Categorical with a reference level, prior weights 1e300, a lowered start.

    In the weights' units the reference direction's curvature ``1' S_B 1``
    is ``2e-16`` times ``2^-998``, about 7e-317, and ``bar`` times it rounds to
    0.  1ffcacec divided by that product and raised ZeroDivisionError.  The
    set is now judged by its relative score alone, never passed on the
    distance.  The fit converges with each level within ``4 bar`` of its own
    maximum ``log(ybar_level)``: a level set's relative score within the bar
    puts its eta within ``2 bar (1 - mu)``, doubled for the curvature's change.
    """
    rng = np.random.default_rng(4)
    n = 300
    level = np.repeat(["a", "b", "c"], n // 3)
    y = (rng.uniform(size=n) < np.repeat([0.15, 0.25, 0.35], n // 3)).astype(np.float64)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={"c": Categorical(base="first")},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(pd.DataFrame({"c": level}), y)
        result, _ = fit_irls_direct(
            X=model._dm,
            y=y,
            weights=np.full(n, 1e300),
            family=Binomial(),
            link=LogLink(),
            groups=model._groups,
            lambda2=0.0,
            S_override=1e-16 * np.eye(model._dm.p),
            offset=np.full(n, 2.0),
            direct_solve=direct_solve,
            weight_semantics="frequency",
        )
    assert result.converged
    eta = model._dm.matvec(result.beta) + result.intercept + 2.0
    for name in ("a", "b", "c"):
        rows = level == name
        error = np.abs(eta[rows] - math.log(float(np.mean(y[rows]))))
        assert float(np.max(error)) <= 4.0 * MODE_CERTIFICATION_BAR, name


@pytest.mark.parametrize("curvature", [1e-320, 1e-310])
def test_a_distance_bar_below_the_normal_range_never_passes_a_set(curvature: float) -> None:
    """``row_set_residual`` on a penalized reference set whose ``bar d'Sd`` is not a normal number.

    The reference rows' score is 1e-320 against a size of 2e-314 (their
    Fisher weights in the same units), so the relative test refuses them
    (50 bars).  Their distance bound would pass
    them, at 0.01 bars, if ``bar d'Sd`` counted.  At a curvature of 1e-320
    that product is 0, and 1ffcacec raised ZeroDivisionError.  At 1e-310 it
    is 1e-318, subnormal, carrying up to ``2^-1075`` of absolute error, and
    1ffcacec passed the set on it.  Only a normal product bounds the
    distance, so the set is refused in both.
    """
    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
    from superglm.solvers.mode_score import row_set_residual, row_sets

    dm = DesignMatrix([CategoricalGroupMatrix(np.array([-1, -1, 0, 0]), 1)], n=4, p=1)
    ratio = row_set_residual(
        sets=row_sets(dm),
        row_score=np.array([1e-314, -1e-314 + 1e-320, -1.0, 1.0]),
        response=np.tile([1.0, 0.0], 2),
        fisher_weights=np.array([1e-314, 1e-314, 1.0, 1.0]),
        positive_prior=np.ones(4, dtype=bool),
        eta=np.full(4, math.log(0.5)),
        column_penalty=np.zeros(1),
        column_penalty_size=np.zeros(1),
        column_curvature=np.zeros(1),
        set_curvature=np.array([curvature]),
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
    )
    assert ratio > 1.0


def test_a_wide_design_keeps_its_joint_cell_sets() -> None:
    """A light base cell of a 2 x 2 interaction beside a 1.5-million-column block is still judged.

    1ffcacec held the kept cells' directions dense, ``(cells, p)``, and dropped
    every cell set past 2^22 entries: three cells beside 1.5 million columns
    left the base cell uncertified, while every level and reference set was
    judged.  The directions are held sparse now.  The scores put every level
    and reference set within the bar, and the light base cell (a0, b0) at a
    third of its own rows' size from stationary: only its own set refuses.
    """
    from scipy import sparse

    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix, SparseGroupMatrix
    from superglm.solvers.mode_score import row_set_residual, row_sets

    width = 1_500_000
    first = np.array(
        [-1, -1, -1, -1, 0, 0, 0, 0]
    )  # a1's column; cells (a0,b0) (a0,b1) (a1,b0) (a1,b1)
    second = np.array([-1, -1, 0, 0, -1, -1, 0, 0])  # b1's column
    both = np.array([-1, -1, -1, -1, -1, -1, 0, 0])  # a1:b1's column
    blocks = [
        CategoricalGroupMatrix(first, 1),
        CategoricalGroupMatrix(second, 1),
        CategoricalGroupMatrix(both, 1),
        SparseGroupMatrix(sparse.csr_matrix((8, width))),
    ]
    dm = DesignMatrix(blocks, n=8, p=3 + width)
    sets = row_sets(dm)
    assert sets.row_cell is not None
    (base,) = np.flatnonzero(sets.cell_sets.toarray()[sets.row_cell[0]])
    moved = dm.matvec(sets.cell_directions[[base]].toarray().ravel())
    np.testing.assert_array_equal(moved - moved[2], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    score = np.array([-1e-8, 2e-8, -5.0, 5.0 - 1e-8, -5.0, 5.0 - 1e-8, -5.0, 5.0 + 1e-8])
    ratio = row_set_residual(
        sets=sets,
        row_score=score,
        response=np.tile([0.0, 1.0], 4),
        fisher_weights=np.ones(8),
        positive_prior=np.ones(8, dtype=bool),
        eta=np.full(8, math.log(0.5)),
        column_penalty=np.zeros(dm.p),
        column_penalty_size=np.zeros(dm.p),
        column_curvature=np.zeros(dm.p),
        set_curvature=np.zeros(len(sets.blocks) + sets.cell_directions.shape[0]),
        bar=MODE_CERTIFICATION_BAR,
        underflow=0.0,
    )
    assert ratio > 1.0


def _left_out(
    frame: pd.DataFrame, y: np.ndarray, weights=None
) -> tuple[SuperGLM, list[str], list[str]]:
    """``fit_reml`` with a Categorical ``c`` and a RandomEffect ``g``.

    Returns the model, its WeakIdentificationWarning messages and its SeparationWarning ones.
    """
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={"c": Categorical(base="first"), "g": RandomEffect()},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(frame, y, sample_weight=weights)
    assert model.result.converged
    weak = [str(w.message) for w in caught if w.category is WeakIdentificationWarning]
    return model, weak, [str(w.message) for w in caught if w.category is SeparationWarning]


def test_the_left_out_coefficients_pair_with_their_labels() -> None:
    """Each published left-out index names its own label's coefficient.

    Regions r00 (the base), r10 and r11 have no events.  The two levels take
    their own columns, 9 and 10, and the reference rows take the first other
    column of the block, 0.  9c4f8660 published the indices sorted, (0, 9,
    10), beside the labels in the order the sets were found, so a consumer
    pairing them named c[0], a region with events, as c[9].  Each label names
    its level, and the reference its base level.
    """
    rng = np.random.default_rng(13)
    regions, districts, per = 15, 6, 8
    probability = rng.uniform(0.08, 0.3, regions)
    probability[[0, 10, 11]] = 0.0
    region = np.repeat(np.arange(regions), districts * per)
    district = np.repeat(np.arange(regions * districts), per)
    y = (rng.uniform(size=len(region)) < probability[region]).astype(np.float64)
    frame = pd.DataFrame({"c": [f"r{k:02d}" for k in region], "g": [f"d{k:03d}" for k in district]})
    model, _, _ = _left_out(frame, y)
    profile = model._reml_profile
    assert profile["reml_laplace_separated_labels"] == ("c[r10]", "c[r11]", "c[r00]")
    column = {f"c[{level}]": j for j, level in enumerate(model._specs["c"]._non_base)}
    for indices, labels in (
        (profile["reml_laplace_separated"], profile["reml_laplace_separated_labels"]),
        (profile["reml_laplace_excluded"], profile["reml_laplace_excluded_labels"]),
    ):
        assert len(indices) == len(labels)
        levels = {column[label] for label in labels if label != "c[r00]"}
        for index, label in zip(indices, labels, strict=True):
            if label == "c[r00]":
                assert 0 <= index < regions - 1 and index not in levels
            else:
                assert index == column[label], (index, label)


def test_a_separated_level_beside_a_weak_one_is_explained() -> None:
    """A level without events, z, beside a weakly identified level, w, whose rows weigh 1e-17.

    Where a coefficient is flagged weak the warning lists everything left
    out of smoothing-parameter selection.  3227c731 listed z there without
    saying why, and said only in the warning for a separated set alone that
    its rows' responses are all 0 or all 1.  The weak level is explained by the
    weak-identification warning and the separated one, once, by the fit's
    separation warning.
    """
    rng = np.random.default_rng(15)
    level = np.array(["a"] * 200 + ["b"] * 200 + ["w"] * 20 + ["z"] * 100)
    group = rng.choice([f"g{k}" for k in range(6)], len(level))
    y = np.concatenate(
        [rng.uniform(size=200) < 0.2, rng.uniform(size=200) < 0.3, np.arange(20) % 2 == 0]
        + [np.zeros(100, dtype=bool)]
    ).astype(np.float64)
    weights = np.where(level == "w", 1e-17, 1.0)
    model, messages, separated = _left_out(pd.DataFrame({"c": level, "g": group}), y, weights)
    assert "c[w]" in model._reml_profile["reml_weakly_identified_labels"]
    assert model._reml_profile["reml_laplace_separated_labels"] == ("c[z]",)
    assert any("c[w]" in message for message in messages)
    assert not any("c[z]" in message for message in messages)
    assert len(separated) == 1 and "'c' level 'z'" in separated[0]


def test_a_separated_level_that_is_also_weak_is_disclosed_once() -> None:
    """A level without events whose rows weigh 1e-17 beside rows of weight 1 is weak and separated.

    Its direction is its own weakly identified column, which the elimination
    takes first, so it takes no second pivot and is labelled once, as weak.
    9c4f8660 listed c[1] twice, one entry longer than the left-out indices.
    """
    rng = np.random.default_rng(14)
    level = np.array(["a"] * 200 + ["b"] * 200 + ["w"] * 20)
    group = rng.choice([f"g{k}" for k in range(6)], len(level))
    y = np.concatenate(
        [rng.uniform(size=200) < 0.2, rng.uniform(size=200) < 0.3, np.zeros(20, dtype=bool)]
    ).astype(np.float64)
    weights = np.concatenate([np.ones(400), np.full(20, 1e-17)])
    model, _, _ = _left_out(pd.DataFrame({"c": level, "g": group}), y, weights)
    profile = model._reml_profile
    assert profile["reml_laplace_excluded"] == (1,)
    assert profile["reml_laplace_excluded_labels"] == ("c[w]",)
    assert profile["reml_laplace_separated_labels"] == ()


def test_a_reference_level_without_events_alone_is_disclosed() -> None:
    """The base level has no events and nothing is weakly identified: the warning still names it.

    The Laplace term leaves the reference rows' direction out, and the
    owner's rule is that a left-out coefficient is disclosed in plain words.
    9c4f8660 warned only when some slope was flagged weak, so this fit said
    nothing.  The fit's separation warning names the base level, once.
    """
    rng = np.random.default_rng(15)
    level = np.array(["a"] * 150 + ["b"] * 200 + ["c"] * 200)
    group = rng.choice([f"g{k}" for k in range(6)], len(level))
    y = np.concatenate(
        [np.zeros(150, dtype=bool), rng.uniform(size=200) < 0.2, rng.uniform(size=200) < 0.3]
    ).astype(np.float64)
    model, messages, separated = _left_out(pd.DataFrame({"c": level, "g": group}), y)
    assert model._reml_profile["reml_weakly_identified_labels"] == ()
    assert model.diagnostics()["_model"]["excluded_from_smoothing_selection"] == ["c[a]"]
    assert messages == []
    assert len(separated) == 1 and "'c' level 'a'" in separated[0]
    assert "it is the base level 'a'" in separated[0]


def test_a_qp_passthrough_fit_discloses_what_its_search_left_out() -> None:
    """A QP-monotone spline with an estimated lambda beside a Categorical level without events.

    The passthrough's first stage, unconstrained REML, leaves the level's
    separated direction out of its Laplace term, so lambda-hat comes from a
    criterion without it.  4a563fc7 disclosed the finished fit through an
    empty record: it overwrote the search's ``reml_laplace_excluded`` with
    ``()``, published no label and warned nothing.  The record is now formed
    for the disclosure on every direct route, and the terminal objective of
    the passthrough keeps its full Laplace term.
    """
    rng = np.random.default_rng(21)
    n = 900
    x = rng.uniform(0.0, 1.0, n)
    level = rng.choice(["a", "b", "c"], n)
    probability = np.where(level == "c", 0.0, (0.08 + 0.12 * x) * np.where(level == "b", 1.4, 1.0))
    y = (rng.uniform(size=n) < probability).astype(np.float64)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={
            "x": BSplineSmooth(n_knots=6, constraint=Constraint.fit.increasing),
            "c": Categorical(base="first"),
        },
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(pd.DataFrame({"x": x, "c": level}), y)
    assert model._last_fit_meta["lambda_strategy"] == "qp_passthrough"
    profile = model._reml_profile
    start = next(group.start for group in model._groups if group.name == "c")
    assert profile["reml_laplace_excluded"] == (start + 1,)
    assert profile["reml_laplace_excluded_labels"] == ("c[c]",)
    assert model.diagnostics()["_model"]["excluded_from_smoothing_selection"] == ["c[c]"]
    separated = [str(w.message) for w in caught if w.category is SeparationWarning]
    assert len(separated) == 1 and "'c' level 'c'" in separated[0]


def test_a_qp_passthrough_fit_discloses_a_weak_slope_in_any_family() -> None:
    """The passthrough's disclosure of a weakly identified slope, on a Poisson fit.

    A QP-monotone spline with an estimated lambda beside a Categorical level
    whose rows weigh 1e-17.  The stage-1 search leaves the level's slope out
    of its Laplace term in every family, and the finished fit now says so:
    4a563fc7 published ``()``, no label and no warning for it.
    """
    rng = np.random.default_rng(22)
    n = 900
    x = rng.uniform(0.0, 1.0, n)
    level = rng.choice(["a", "b", "w"], n)
    y = rng.poisson(0.5 + x).astype(np.float64)
    weights = np.where(level == "w", 1e-17, 1.0)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={
            "x": BSplineSmooth(n_knots=6, constraint=Constraint.fit.increasing),
            "c": Categorical(base="first"),
        },
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(pd.DataFrame({"x": x, "c": level}), y, sample_weight=weights)
    assert model._last_fit_meta["lambda_strategy"] == "qp_passthrough"
    profile = model._reml_profile
    start = next(group.start for group in model._groups if group.name == "c")
    assert start + 1 in profile["reml_weakly_identified"]
    assert profile["reml_laplace_excluded"] == (start + 1,)
    assert profile["reml_laplace_excluded_labels"] == ("c[w]",)
    messages = [str(w.message) for w in caught if w.category is WeakIdentificationWarning]
    assert any("c[w]" in message for message in messages)


def test_the_weak_slopes_seed_the_separated_directions_elimination() -> None:
    """``separated_directions`` on a block whose base level a has no events, beside a weak level m and an ordinary z.

    m's rows weigh 1e-17 beside rows of weight 1, so its slope is weakly
    identified and the Laplace term leaves it out already.  The reference
    direction ``-(e_m + e_z)`` ties at m and z.  The weak slopes come first in
    the elimination, so the reference takes z: the left-out set ``{m, z}``
    then spans both near-null directions, and ``log|H_II|`` no longer reads the
    base rows' vanishing curvature.  Without the seeding the tie went to m,
    the left-out set was ``{m}`` alone, and that curvature stayed in the
    criterion.
    """
    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
    from superglm.reml.identified import laplace_excluded_coefficients, separated_directions

    codes = np.repeat([-1, 0, 1], 4)  # a (the base), m, z
    y = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0], dtype=np.float64)
    weights = np.repeat([1.0, 1e-17, 1.0], 4)
    dm = DesignMatrix([CategoricalGroupMatrix(codes, 2)], n=12, p=2)
    weak = laplace_excluded_coefficients(dm, weights, None)
    assert weak.tolist() == [0]
    pivots, sets = separated_directions(
        dm, y, weights, np.zeros(2, dtype=bool), np.zeros(0, dtype=np.intp), weak
    )
    assert pivots.tolist() == [1]
    assert sets == (((0, None),),)
    # the left-out coordinates are both columns, so they span -(e_m + e_z)
    assert sorted(weak.tolist() + pivots.tolist()) == [0, 1]


def test_reml_keeps_a_zero_weight_row_at_the_clip() -> None:
    """A zero-weight row at eta 3.8 beside a true-score mode: the criterion forms, and is the model's.

    PIRLS never holds a zero-weight row's eta inside the mean space, so at a
    true-score mode 430a423a's unclipped mean passed one there, the variance
    floor overflowed its weight derivatives, and ``fit_reml`` raised
    ``ObservedModeNotConvergedError``.  Such a row is no part of the mode and
    keeps the clip; it adds nothing to either side.
    """
    levels, y, offset, design = _deep_event_levels()
    levels = np.append(levels, "l0")
    y = np.append(y, 0.0)
    offset = np.append(offset, 5.0)
    design = np.vstack([design, design[0]])
    weights = np.append(np.ones(len(levels) - 1), 0.0)
    model, value, noise = _fixed_lambda_criterion(levels, y, offset, design, 1.36, weights)
    assert model._reml_result.pirls_result.mean_space_true_mode
    assert abs(model._reml_result.objective - value) <= 2.0 * noise


def test_reml_with_an_estimated_lambda_minimises_the_models_own_laml() -> None:
    """claude's #437 finding: a REML criterion read off the clip at the model's own mode.

    Eight levels of 20 rows (1 to 12 events each) and one event row per level
    at offset -25, below the clip floor; the random effect's lambda is
    estimated.  Under Newton steps the inner solves stop at the model's own
    mode, where the clipped likelihood is not stationary, but eec69403 still
    read the clipped likelihood and the clip's curvature there (an event row
    below the floor, whose observed curvature is zero, read about -5e-5): its
    lambda-hat sat 0.0085 from the model's LAML minimum in log lambda.
    Master certifies the clipped mode and its own criterion, 0.42 away.

    The reference is a brute-force grid in ``rho = log lambda``, refined by a
    golden section, of the model's own LAML (``_true_laml``).  It locates the
    minimum to within ``sqrt(2 eps_V / V'')``, ``eps_V`` the rounding of its
    sum of terms (``gamma_{n+p+4}`` of their sizes, plus ``p gamma_p`` times
    the information's condition for its log-determinant).  The fit's
    stop resolves ``rho`` to ``reml_tol (1 + |V|) / V''``.  Each is doubled
    for ``V''``'s change across the interval.
    """
    levels_arr, y_arr, offset_arr, design = _deep_event_levels()
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        features={"g": RandomEffect()},
    )
    reml_tol = 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(pd.DataFrame({"g": levels_arr}), y_arr, offset=offset_arr, reml_tol=reml_tol)
    assert model.result.converged
    assert model._reml_profile["irls_mean_space_newton_iters"] > 0
    rho_hat = math.log(next(iter(model._reml_lambdas.values())))

    grid = np.arange(-2.0, 4.0 + 1e-12, 0.05)
    values = [_true_laml(design, y_arr, offset_arr, r)[0] for r in grid]
    best = int(np.argmin(values))
    low, high = grid[best - 1], grid[best + 1]
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(60):
        left, right = high - golden * (high - low), low + golden * (high - low)
        if (
            _true_laml(design, y_arr, offset_arr, left)[0]
            < _true_laml(design, y_arr, offset_arr, right)[0]
        ):
            high = right
        else:
            low = left
    rho_star = 0.5 * (low + high)
    value, size, condition = _true_laml(design, y_arr, offset_arr, rho_star)
    step = 1e-2
    curvature = (
        _true_laml(design, y_arr, offset_arr, rho_star + step)[0]
        - 2.0 * value
        + _true_laml(design, y_arr, offset_arr, rho_star - step)[0]
    ) / step**2
    noise = _laml_noise(design, size, condition)
    resolution = 2.0 * reml_tol * (1.0 + abs(value)) / curvature + 2.0 * math.sqrt(
        2.0 * noise / curvature
    )
    # A fit stopped on the Newton step is within its bar of the optimum.
    resolution += model._reml_profile.get("reml_newton_step_stop", {}).get("bar", 0.0)
    assert abs(rho_hat - rho_star) <= resolution, (rho_hat, rho_star, resolution)


@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
def test_reml_newton_steps_are_certified_by_the_models_score(direct_solve: str) -> None:
    """Sol's #437 fixture: ``fit_reml``, a fixed-lambda random effect, an event row at -25 per level.

    REML's inner solves stop on ``mode_score``'s clipped residual, which
    cannot pass at the model's mode: the clip all but removes each
    low-probability event's unit score.  d1496789 reached the mode with
    Newton steps but, its stop gated on that residual, ran to max_iter.
    Under Newton steps the model's own certificate is now the stop.  The
    mode has zero random effects and intercept ``log(2/3) - 2``; master
    certifies ``log(1/2) - 2`` instead, the maximum without the event rows.
    """
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve=direct_solve,
        features={"g": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0))},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(
            pd.DataFrame({"g": ["a", "a", "a", "b", "b", "b"]}),
            np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0]),
            offset=np.array([-25.0, 2.0, 2.0, -25.0, 2.0, 2.0]),
        )
    assert model.result.converged
    assert model.result.termination_reason == "converged"
    assert model._reml_profile["direct_backend"] == direct_solve
    assert model._reml_profile["irls_mean_space_newton_iters"] > 0
    # the profile publishes the rule that stopped the inner solve, not the
    # clipped residual, which cannot pass at this mode
    assert model._reml_profile["irls_mode_rule"] == "mean_space_mode_score"
    assert model._reml_profile["irls_mode_score"] <= model._reml_profile["irls_mode_bar"]
    # certified: the intercept's score within bar sum|s| (sum|s| = 8 at the
    # mode: per level two events of score 1 and a non-event of 2) against the
    # non-events' observed curvature p / (1 - p)^2 = 6 per level, 12 in all,
    # so within 2/3 bar of the mode, doubled for the curvature's change on
    # the way; the random effects' penalty only adds curvature
    bound = 4.0 / 3.0 * MODE_CERTIFICATION_BAR
    assert abs(model.result.intercept - (np.log(2.0 / 3.0) - 2.0)) <= bound
    assert np.all(np.abs(model.result.beta) <= bound)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_a_constraint_row_s_norm_does_not_depend_on_its_units(scale: float) -> None:
    """Sol's #437 fixture: ``scale * beta >= 0`` at unit weights and offset +2.

    Eight rows, ``x`` 0 then 1, ``y = (1, 1, 1, 0, 0, 0, 0, 1)``: every
    positive scale has the maximum ``beta = 0``, intercept ``log(1/2) - 2``.
    d1496789 squared the row before its norm, so ``[[1e200]]`` had norm
    ``inf`` and ``[[1e-200]]`` norm 0, and both ended ``score_stagnated``.
    The row is now brought to a largest entry in ``[1/2, 1)`` by a power of
    two first.  Master returns all three not converged at an infeasible
    state.
    """
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.types import GroupSlice, LinearConstraintSet

    x = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    groups = [
        GroupSlice(
            "x",
            0,
            1,
            constraints=LinearConstraintSet(A=np.array([[scale]]), b=np.zeros(1)),
            monotone_engine="qp",
        )
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, _ = fit_irls_direct(
            DesignMatrix([DenseGroupMatrix(x[:, None])], n=8, p=1),
            np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            np.ones(8),
            Binomial(),
            LogLink(),
            groups,
            lambda2=0.0,
            offset=np.full(8, 2.0),
            weight_semantics="frequency",
        )
    assert result.converged
    assert result.beta[0] == 0.0
    # certified: with beta = 0 every row shares eta, the intercept's score is
    # c (1 - p / (1 - p)) for c events and c non-events, sum|s| = 2c and its
    # slope in eta 2c / (1 - p) = 4c at p = 1/2, so eta is within bar / 2 of
    # log(1/2), doubled for the curvature's change along the way, plus the
    # intercept's own rounding, u |intercept|
    bound = MODE_CERTIFICATION_BAR + _U * abs(np.log(0.5) - 2.0)
    assert abs(result.intercept - (np.log(0.5) - 2.0)) <= bound


def test_the_clip_and_the_true_score_are_read_off_the_unclipped_eta() -> None:
    """``mean_space_clipped_rows`` and ``mean_space_score_rows`` on each of their branches."""
    family, link = Binomial(), LogLink()
    # clip_mu holds 1e-7 <= mu <= 1 - 1e-7: rows below and above it count,
    # events or not, when they carry weight, and so does exp's underflow
    eta = np.array([-17.0, -17.0, -16.0, -1e-8, -1e-6, -800.0, -17.0])
    y = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    assert mean_space_clipped_rows(family, link, eta, weights) == 4
    assert mean_space_clipped_rows(family, LogitLink(), eta, weights) == 0
    # the score w [y - (1 - y) mu / (1 - mu)] and Fisher weight w mu / (1 - mu)
    # against 400-digit references (eta = -1e-300 needs 1 - mu to 300 digits):
    # exp, expm1, the division and the product by w round once each, within 4
    # eps of the reference; exp's underflow below eta ~ -745 gives the exact
    # limits w y and 0
    from decimal import Decimal, localcontext

    eta = np.array([-800.0, -40.0, -1.0, -1e-12, -1e-300, -40.0, -1e-12])
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    weights = np.array([3.0, 1e14, 0.5, 2.0, 1.0, 1e-12, 7.0])
    score, fisher = mean_space_score_rows(y, weights, eta)
    with localcontext() as context:
        context.prec = 400
        for k in range(len(eta)):
            mu = Decimal(float(eta[k])).exp()
            odds = mu / (1 - mu)
            w = Decimal(float(weights[k]))
            response = Decimal(float(y[k]))
            expected_score = float(w * (response - (1 - response) * odds))
            expected_fisher = float(w * odds)
            assert abs(score[k] - expected_score) <= 4.0 * _EPS * abs(expected_score)
            assert abs(fisher[k] - expected_fisher) <= 4.0 * _EPS * abs(expected_fisher)
    # outside the space: no likelihood with weight, nothing without
    score, fisher = mean_space_score_rows(np.zeros(2), np.array([1.0, 0.0]), np.zeros(2))
    assert not np.isfinite(score[0])
    assert score[1] == 0.0 and fisher[1] == 0.0
    # Newton rows: observed curvature w (1 - y) mu / (1 - mu)^2 (zero on an
    # event row) with the same score; none where no row has curvature
    eta = np.array([-40.0, -1.0, -1e-12, -1.0])
    y = np.array([0.0, 0.0, 0.0, 1.0])
    weights = np.array([1e14, 0.5, 2.0, 7.0])
    rows = mean_space_newton_rows(y, weights, eta)
    assert rows is not None
    curvature, score = rows
    assert np.array_equal(score, mean_space_score_rows(y, weights, eta)[0])
    with localcontext() as context:
        context.prec = 60
        for k in range(len(eta)):
            mu = Decimal(float(eta[k])).exp()
            expected = float(Decimal(float(weights[k])) * (1 - Decimal(float(y[k]))) * mu)
            expected = float(Decimal(expected) / (1 - mu) ** 2) if expected else 0.0
            assert abs(curvature[k] - expected) <= 5.0 * _EPS * abs(expected)
    assert mean_space_newton_rows(np.ones(2), np.ones(2), np.array([-1.0, -2.0])) is None
    # the true deviance difference, -2 sum w [y d_eta + (1 - y) d log(1 - e^eta)],
    # below the clip floor too, where the clipped deviance is flat: the rows'
    # differences summed pairwise, as the Newton line search forms it from the
    # committed state's cached rows (``irls_direct``'s ``_newton_deviance_delta``)
    before, after = np.array([-40.0, -1.0, -1e-9]), np.array([-39.0, -0.5, -2e-9])
    y = np.array([0.0, 1.0, 0.0])
    weights = np.array([1e14, 1.0, 3.0])
    with localcontext() as context:
        context.prec = 60
        expected = Decimal(0)
        for k in range(3):
            w, yk = Decimal(float(weights[k])), Decimal(float(y[k]))
            a, b = Decimal(float(after[k])), Decimal(float(before[k]))
            expected += (
                -2 * w * (yk * (a - b) + (1 - yk) * ((1 - a.exp()).ln() - (1 - b.exp()).ln()))
            )
    rows_after = mean_space_log_likelihood_rows(y, weights, after)
    rows_before = mean_space_log_likelihood_rows(y, weights, before)
    delta = -2.0 * float(np.sum(rows_after - rows_before))
    # Each row is within 8u of its own size: log1mexp's library calls are
    # within one ulp (2u) each, log(-expm1) carries expm1's 2u as absolute
    # error beside |log z| >= log 2, log1p(-t) carries exp's 2u times
    # t / (1 - t) <= 2t beside |log1p(-t)| >= t, and the weight's product
    # adds u: at most 7u.  The rows' differences then round once and their
    # three-term sum adds gamma_2, all doubled by the exact factor -2.
    difference = float(np.sum(np.abs(rows_after - rows_before)))
    tolerance = 2.0 * (
        8.0 * _U * float(np.sum(np.abs(rows_after) + np.abs(rows_before)))
        + (_U + 2.0 * _U / (1.0 - 2.0 * _U)) * difference
    )
    assert abs(delta - float(expected)) <= tolerance


def test_the_halving_budget_reaches_the_fraction_to_the_boundary() -> None:
    """``_mean_space_halving_budget`` on each of its branches."""
    family, link = Binomial(), LogLink()
    weights = np.ones(2)

    def budget(eta, proposal, default=20, link=link):
        return _mean_space_halving_budget(
            committed=SimpleNamespace(eta_unclipped=np.asarray(eta, dtype=float)),
            proposal=SimpleNamespace(eta_unclipped=np.asarray(proposal, dtype=float)),
            weights=weights,
            family=family,
            link=link,
            default=default,
        )

    # a link that stays in (0, 1), a start outside the space, no row moving up,
    # and a fraction the ordinary budget reaches all keep the default
    assert budget([-1.0, -1.0], [5.0, -1.0], link=LogitLink()) == 20
    assert budget([0.0, -1.0], [5.0, -1.0]) == 20
    assert budget([-1.0, -1.0], [-2.0, -1.5]) == 20
    assert budget([-1.0, -1.0], [1.0, -1.0]) == 20
    # t = 1 / 3e7: the first halving below t, then the ordinary budget
    eta, step = -1.0, 3e7
    depth = budget([eta, -1.0], [eta + step, -1.0]) - 20
    fraction = -eta / step
    assert 2.0**-depth < fraction <= 2.0 ** -(depth - 1)
    # float64's halving depth caps it
    assert budget([-1e-320, -1.0], [1.0, -1.0]) == 1074


def _random_steps(rng: np.random.Generator, rows: int = 64):
    """A state inside the space and a proposal that leaves it, across float64's range.

    ``eta`` from -745 to -1e-150 and steps of 1e-150 to 1e150 either way, with
    zero-weight rows outside the space, which the space test ignores.
    """
    eta = -np.exp(rng.uniform(np.log(1e-150), np.log(745.0), rows))
    move = np.exp(rng.uniform(np.log(1e-150), np.log(1e150), rows)) * rng.choice([-1.0, 1.0], rows)
    proposal = eta + move
    proposal[0] = abs(proposal[0]) + 1.0  # leaves the space
    weights = np.where(rng.uniform(size=rows) < 0.1, 0.0, 1.0)
    weights[0] = 1.0
    eta[weights == 0.0] = 3.0
    proposal[weights == 0.0] = 5.0
    return eta, proposal, weights


def test_the_first_halving_is_the_first_the_space_test_can_accept() -> None:
    """``mean_space_first_halving`` skips only halvings the space test refuses.

    Every depth above the one returned leaves a positive-weight row at
    ``eta >= 0`` when the trial is formed as the line search forms it, ``eta +
    2^-j (proposal - eta)``, so the halving would refuse it; at the depth
    returned the row attaining the fraction to the boundary is inside.
    """
    from superglm.solvers.irls_state import mean_space_first_halving

    family, link = Binomial(), LogLink()
    rng = np.random.default_rng(431)

    def first(eta, proposal, weights, link=link):
        return mean_space_first_halving(
            committed=SimpleNamespace(eta_unclipped=np.asarray(eta, dtype=float)),
            proposal=SimpleNamespace(eta_unclipped=np.asarray(proposal, dtype=float)),
            weights=np.asarray(weights, dtype=float),
            family=family,
            link=link,
        )

    deep = 0
    for _ in range(400):
        eta, proposal, weights = _random_steps(rng)
        depth = first(eta, proposal, weights)
        d = proposal - eta
        for shallower in range(1, depth):
            trial = eta + 2.0**-shallower * d
            assert np.any((trial >= 0.0) & (weights > 0.0))
        rising = (weights > 0.0) & (d > 0.0)
        row = np.flatnonzero(rising)[np.argmin(-eta[rising] / d[rising])]
        assert eta[row] + 2.0**-depth * d[row] < 0.0
        deep += depth > 20
    assert deep > 100  # many lie past the ordinary 20 halvings
    # nothing to skip: a link that stays in (0, 1), a committed state outside
    # the space, a proposal inside it, a non-finite proposal row
    assert first([-1.0, -1.0], [5.0, -1.0], [1.0, 1.0], link=LogitLink()) == 1
    assert first([0.0, -1.0], [5.0, -1.0], [1.0, 1.0]) == 1
    assert first([-1.0, -1.0], [-0.5, -2.0], [1.0, 1.0]) == 1
    assert first([-1.0, -1.0], [1.0, np.inf], [1.0, 1.0]) == 1


def test_skipping_refused_halvings_keeps_every_decision() -> None:
    """``_select_irls_trial`` decides the same step with and without the skip, with fewer evaluations.

    On random states the merit is a convex quadratic in the step, minimised
    at a random fraction, so the merit test refuses some feasible trials too;
    a lowered fit's extended budget is on for half of them.  The accepted
    fraction, its depth and a rejection agree exactly, and the skip never
    evaluates more states.
    """
    from superglm.solvers.irls_state import (
        _mean_space_halving_budget,
        _select_irls_trial,
        mean_space_first_halving,
    )

    family, link = Binomial(), LogLink()
    rng = np.random.default_rng(437)

    def state(eta_values, merit):
        return SimpleNamespace(
            beta=np.zeros(1),
            intercept=0.0,
            eta_unclipped=eta_values,
            eta=eta_values,
            mu=np.zeros_like(eta_values),
            deviance=merit,
            penalized_deviance=None,
        )

    saved = 0
    for case in range(400):
        eta, proposal, weights = _random_steps(rng)
        target = 2.0 ** rng.uniform(-60.0, 0.0)
        direction = proposal - eta
        committed = state(eta, target**2)
        full = state(proposal, (1.0 - target) ** 2)

        def decide(skip, case=case, weights=weights, target=target, direction=direction):
            calls: list[float] = []

            def evaluate(alpha):
                calls.append(alpha)
                return state(committed.eta_unclipped + alpha * direction, (alpha - target) ** 2)

            budget = lambda: _mean_space_halving_budget(  # noqa: E731
                committed=committed,
                proposal=full,
                weights=weights,
                family=family,
                link=link,
                default=20,
            )
            first = lambda: mean_space_first_halving(  # noqa: E731
                committed=committed,
                proposal=full,
                weights=weights,
                family=family,
                link=link,
            )
            decision = _select_irls_trial(
                committed=committed,
                proposal=full,
                evaluate_state=evaluate,
                invalid_state=lambda candidate: bool(
                    np.any((candidate.eta_unclipped >= 0.0) & (weights > 0.0))
                ),
                extended_max_halving=budget if case % 2 else None,
                merit_delta=lambda candidate, base: candidate.deviance - base.deviance,
                merit_roundoff=lambda candidate, base: 0.0,
                first_halving=first if skip else None,
            )
            return decision, calls

        halved, halved_calls = decide(False)
        skipped, skipped_calls = decide(True)
        assert (skipped.alpha, skipped.step_halvings, skipped.step_rejected) == (
            halved.alpha,
            halved.step_halvings,
            halved.step_rejected,
        )
        assert set(skipped_calls) <= set(halved_calls)
        assert skipped.trials_attempted == 1 + len(skipped_calls)
        assert skipped.skipped == len(halved_calls) - len(skipped_calls)
        saved += skipped.skipped
    assert saved > 0


def _frequency_weighted_events(*, plain: bool, direct_solve: str) -> SuperGLM:
    """Sol's #431 (d) fixture: per level, nine events of weight 1e7 and a non-event of weight 1."""
    n = 20
    g = np.tile(np.arange(2), 10)
    y = np.ones(n)
    y[:2] = 0.0
    weights = np.where(y > 0.0, 1e7, 1.0)
    level = (
        Categorical(base="first") if plain else RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0))
    )
    model = SuperGLM(
        family="binomial",
        link="log",
        direct_solve=direct_solve,
        selection_penalty=0.0,
        weight_semantics="frequency",
        features={"g": level},
    )
    X = pd.DataFrame({"g": [f"g{c}" for c in g]})
    if plain:
        model.fit(X, y, sample_weight=weights)
    else:
        model.fit_reml(X, y, sample_weight=weights)
    return model


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#431 (d): the 1 - 1e-7 clip is still the boundary, so the fit is returned "
    "not converged there; redone in #431",
)
@pytest.mark.parametrize("direct_solve", ["auto", "gram"])
def test_an_interior_maximum_above_the_old_clip_is_reached(direct_solve: str) -> None:
    """``p = 9e7 / (9e7 + 1)`` is interior (#431 d), and the fit should reach it.

    Not yet: the boundary rule still treats every probability at or above
    ``1 - 1e-7`` as the boundary.  Kept as the target of the #431 redo.

    Both levels hold the same data, so the penalized maximum has a zero
    random effect and an intercept solving the score equation
    ``S(eta) = 18e7 - 2 p / (1 - p) = 0``: ``eta* = -log1p(1 / 9e7)``, above
    the clip's ``log1p(-1e-7)``, which calls it the boundary.  The
    certified mode has ``|S| <= bar sum |s|`` with ``sum |s| = 18e7 + 2 p /
    (1 - p)`` and ``|S'| = 2 p / (1 - p)^2``, so it lies within ``bar sum |s|
    / |S'|`` of ``eta*``.  The score is evaluated at ``p = fl(exp(eta))``,
    whose ``1 - p`` is exact but carries ``p``'s rounding, so the computed
    root can sit two units of ``2^-53`` (``exp`` and the rounding of ``p``)
    from the exact one; four allow for ``exp``'s own error.
    """
    model = _frequency_weighted_events(plain=False, direct_solve=direct_solve)
    assert model.result.converged
    assert model.result.termination_reason == "converged"
    eta = model._dm.matvec(model.result.beta) + model.result.intercept
    eta_star = -np.log1p(1.0 / 9e7)
    odds = 9e7
    total = 18e7 + 2.0 * odds
    slope = 2.0 * odds * (odds + 1.0)
    bar = mode_certification_bar(float(model._reml_profile["reml_tol_resolved"]))
    assert float(np.max(np.abs(eta - eta_star))) <= bar * total / slope + 4.0 * _U
    # a plain fit stops on its deviance test, not the certificate, and is
    # checked for the verdict alone: an interior mode, not the boundary
    plain = _frequency_weighted_events(plain=True, direct_solve=direct_solve)
    assert plain.result.converged
    assert plain.result.termination_reason == "converged"
    eta = plain._dm.matvec(plain.result.beta) + plain.result.intercept
    assert float(np.max(np.abs(eta - eta_star))) < 0.5 * abs(eta_star)


@pytest.mark.parametrize("plain", [True, False], ids=["fit", "fit_reml"])
def test_a_maximum_inside_the_clip_band_is_named_as_the_band(plain: bool) -> None:
    """#431 (d): the fit stops in the band it caps probabilities in, and says what it found.

    The maximum ``p* = 9e7 / (9e7 + 1)`` lies inside the band above ``1 -
    1e-7`` that ``clip_mu`` caps probabilities in, so the fit stops there not
    converged.  The warning said the maximum lies on the boundary, which is
    false here.  Read without the cap, the likelihood's maximum is certified to
    hold rows at or past the cap (``_relaxed_wall_rows``), which places it in
    the band or on the boundary: the warning now says that, and that the fit
    did not tell which.  Every held probability and ``p*`` both lie in the
    band, so the fitted probabilities are within its width of ``p*``.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _frequency_weighted_events(plain=plain, direct_solve="auto")
    assert not model.result.converged
    assert model.result.termination_reason == "mean_space_boundary"
    messages = [str(w.message) for w in caught if w.category is ConvergenceWarning]
    assert len(messages) == 1
    assert "within 1e-7 of 1, the band" in messages[0]
    assert "established that the maximum lies inside that band or on the boundary" in messages[0]
    assert "rather than inside it" not in messages[0]
    assert "penalized maximum held" not in messages[0]
    eta = model._dm.matvec(model.result.beta) + model.result.intercept
    p_star = 9e7 / (9e7 + 1.0)
    assert float(np.max(np.abs(np.exp(eta) - p_star))) <= _BINOMIAL_CLIP_MU_EPS


def test_a_maximum_the_fit_holds_on_the_wall_is_named_as_found() -> None:
    """Sol's #822 review: the band warning on a maximum the active set holds on the wall.

    At ``x = 0`` an event and a non-event of weight 1e6 hold the intercept at
    ``log(1/2)``; at ``x = 1`` an event of weight 5 and a non-event of weight 1
    at offset -0.19 give the event, without the wall, a probability of ``e^0.19
    5/6 > 1``, so the maximum holds it on the boundary.  The fit reads the
    likelihood without the cap there (the relaxed verdict, then the active set
    holding the row at the band's middle), yet the warning said it does not
    evaluate the likelihood inside the band.  It now says what that reading
    established: the maximum lies inside the band or on the boundary.

    Mutation: publishing every fit as one without the relaxed verdict.
    """
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        weight_semantics="frequency",
        features={"x": Numeric()},
    )
    offset = np.array([0.0, 0.0, 0.0, -0.19])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(
            pd.DataFrame({"x": [0.0, 0.0, 1.0, 1.0]}),
            np.array([1.0, 0.0, 1.0, 0.0]),
            offset=offset,
            sample_weight=np.array([1e6, 1e6, 5.0, 1.0]),
        )
    assert not model.result.converged
    assert model.result.termination_reason == "mean_space_boundary"
    messages = [str(w.message) for w in caught if w.category is ConvergenceWarning]
    assert len(messages) == 1
    assert "established that the maximum lies inside that band or on the boundary" in messages[0]
    assert "does not evaluate the likelihood" not in messages[0]
    eta = model._dm.matvec(model.result.beta) + model.result.intercept + offset
    # the event at x = 1 is held in the band, below the wall its maximum is on
    assert -math.expm1(float(eta[2])) <= _BINOMIAL_CLIP_MU_EPS


def _all_events_region_frame():
    rng = np.random.default_rng(3)
    n = 3000
    region = rng.choice(["A", "B", "C"], n)
    p = np.where(region == "A", 0.30, np.where(region == "B", 0.10, 1.0))
    y = (rng.random(n) < p).astype(np.float64)
    frame = pd.DataFrame(
        {
            "region": region,
            "x": rng.uniform(size=n),
            "g": [f"g{c}" for c in rng.integers(0, 40, n)],
        }
    )
    return frame, y


@pytest.mark.parametrize("selection_penalty", [1e-4, 1e-2])
def test_the_block_coordinate_route_never_calls_a_boundary_state_converged(
    selection_penalty: float,
) -> None:
    """``fit()`` with a selection penalty (``fit_pirls``) demotes a boundary state, as the direct solver does (#431).

    Region ``C`` has an event on every row, so the binomial/log maximum is the
    boundary supremum: its rows' ``eta`` rises to the mean-space cap, where
    the capped mean makes the deviance flat.  The block-coordinate route
    reported such a state converged, with fitted probabilities above one on
    974 rows.  It is now ``converged=False`` with ``termination_reason ==
    "mean_space_boundary"``, the direct solver's verdict on the same data;
    the coefficients are not moved.  Mutation: without the demotion the fit
    reads converged.
    """
    frame, y = _all_events_region_frame()
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=selection_penalty,
        features={
            "region": Categorical(base="first"),
            "x": Numeric(),
            "g": Categorical(base="first"),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame, y)
    assert not model.result.converged
    assert model.result.termination_reason == "mean_space_boundary"
    assert model.result.mean_space_boundary_rows > 0


def test_the_block_coordinate_route_keeps_an_interior_maximum_converged() -> None:
    """An interior binomial/log maximum on the block-coordinate route stays converged (#431).

    The demotion reads the returned state's rows at the mean-space cap; an
    interior maximum has none.  Mutation: demoting every binomial/log stop
    fails it.
    """
    rng = np.random.default_rng(12)
    n = 4000
    frame = pd.DataFrame({"x": rng.uniform(-1, 1, n), "f": rng.integers(0, 6, n).astype(str)})
    eta = -0.25 + 0.15 * frame["x"] - 0.05 * frame["f"].astype(int)
    y = (rng.uniform(size=n) < np.exp(eta)).astype(float)
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=1e-2,
        features={"x": Numeric(), "f": Categorical()},
    )
    model.fit(frame, y)
    assert model.result.converged
    assert model.result.mean_space_boundary_rows == 0


def test_the_block_coordinate_trace_records_the_boundary_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The trace's last step decision and state commit carry ``mean_space_boundary`` (#477 review).

    The verdict is decided where PIRLS decides convergence, so the
    authoritative events name it rather than a convergence the result then
    contradicts.  Mutation: demoting only the returned result, after the
    loop, leaves both events claiming ``fit_converged=True``.
    """
    from superglm._fit_trace import MemoryTraceSink, TraceRun
    from superglm.model import fit_ops

    sink = MemoryTraceSink()
    original = fit_ops.fit_pirls

    def traced(*args, **kwargs):
        kwargs["trace_run"] = TraceRun("bcd-boundary", sink=sink)
        return original(*args, **kwargs)

    monkeypatch.setattr(fit_ops, "fit_pirls", traced)
    frame, y = _all_events_region_frame()
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=1e-2,
        features={
            "region": Categorical(base="first"),
            "x": Numeric(),
            "g": Categorical(base="first"),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame, y)
    assert model.result.termination_reason == "mean_space_boundary"
    for kind in ("step_decision", "state_commit"):
        last = [event for event in sink.events if event.event_kind == kind][-1]
        assert last.payload["fit_converged"] is False, kind
        assert last.payload["termination_reason"] == "mean_space_boundary", kind


def test_the_block_coordinate_boundary_verdict_moves_no_coefficient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Demoting the verdict leaves the fit where it stopped (#431, #477 review).

    The same fit with the boundary check switched off (it reports converged,
    as 0.37.1 did) stops at the same iteration with the same coefficients
    and intercept, bit for bit: only the verdict changes.  Mutation: a
    demotion that refits or perturbs the state fails the equality.
    """
    from superglm.solvers import pirls

    frame, y = _all_events_region_frame()

    def fitted():
        model = SuperGLM(
            family="binomial",
            link="log",
            selection_penalty=1e-2,
            features={
                "region": Categorical(base="first"),
                "x": Numeric(),
                "g": Categorical(base="first"),
            },
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(frame, y)
        return model

    demoted = fitted()
    monkeypatch.setattr(pirls, "mean_space_boundary_rows", lambda *args, **kwargs: 0)
    undemoted = fitted()
    assert demoted.result.termination_reason == "mean_space_boundary"
    assert not undemoted.result.converged
    assert undemoted.result.termination_reason == "step_rejected"
    assert np.all(demoted._predict_eta_raw_exact(frame) < 0.0)
    np.testing.assert_array_equal(demoted.result.beta, undemoted.result.beta)
    assert demoted.result.intercept == undemoted.result.intercept
    assert demoted.result.n_iter == undemoted.result.n_iter


def test_fit_path_reports_the_block_coordinate_boundary_verdict() -> None:
    """``fit_path`` reaches the same ``fit_pirls`` exit, so no boundary step reads converged (#431).

    On the all-events frame the path's second step already holds the
    region's rows at the mean-space cap; 0.37.1 reported it converged
    (``[True, True, False, False]``).  The invariant: a step whose returned
    state has positive-weight rows at the cap is not converged, and some
    step does have them, so the check is not vacuous.  Mutation: without the
    in-loop demotion the second step reads converged.
    """
    from superglm.solvers.irls_state import mean_space_boundary_rows

    frame, y = _all_events_region_frame()
    model = SuperGLM(
        family="binomial",
        link="log",
        features={
            "region": Categorical(base="first"),
            "x": Numeric(),
            "g": Categorical(base="first"),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = model.fit_path(frame, y, n_lambda=4)
    weights = np.ones(len(y))
    boundary = [
        mean_space_boundary_rows(
            model._distribution,
            model._link,
            model._dm.matvec(beta) + intercept,
            weights,
        )
        for beta, intercept in zip(path.coef_path, path.intercept_path, strict=True)
    ]
    assert any(boundary)
    assert not any(c and b for c, b in zip(path.converged_path, boundary, strict=True))


def test_the_block_coordinate_backstop_does_not_read_a_boundary_stop_as_a_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A boundary stop on the last iteration is not a drifting coefficient (#477 review).

    No natural fixture reaches this, so the conditions are set by hand on an
    ordinary fit that converges at iteration ``k >= 10``. The boundary check
    reports rows at the cap, and it is called only on a converging iteration,
    so the stop lands on the last of ``max_iter=k``. The backstop's weight-ratio
    and stagnation thresholds are opened. Under ``separation="error"`` the
    exhausted-and-stagnant test would then raise ``SeparationError`` on what is
    a finite constrained maximum. Mutation: without ``not boundary_rows`` in
    ``exhausted_stagnant`` it raises.
    """
    from superglm.diagnostics import separation
    from superglm.solvers import pirls

    rng = np.random.default_rng(12)
    n = 2000
    frame = pd.DataFrame(
        {
            "x": rng.uniform(-1, 1, n),
            "s": rng.uniform(0, 1, n),
            "f": rng.integers(0, 6, n).astype(str),
        }
    )
    eta = 0.3 * frame["x"] + np.sin(3 * frame["s"]) - 0.1 * frame["f"].astype(int)
    y = rng.poisson(np.exp(eta)).astype(float)

    def fitted(**kwargs):
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.1,
            tol=1e-10,
            features={"x": Numeric(), "s": Spline(kind="cr", k=8), "f": Categorical()},
            **kwargs,
        )
        return model.fit(frame, y)

    k = fitted().result.n_iter
    if k < 10:
        pytest.skip(
            f"the ordinary fit converged at iteration {k}, below the backstop's floor of 10"
        )
    monkeypatch.setattr(pirls, "mean_space_boundary_rows", lambda *args, **kwargs: 1)
    monkeypatch.setattr(separation, "EXTREME_WEIGHT_RATIO", 0.0)
    monkeypatch.setattr(separation, "STAGNANT_DEVIANCE_DELTA", math.inf)
    model = fitted(max_iter=k, separation="error")
    assert model.result.termination_reason == "mean_space_boundary"
    assert model.result.n_iter == k
