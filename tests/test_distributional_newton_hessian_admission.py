"""The Newton finish admits its derivative-free Hessian only where the fit can carry it.

``B``, the LAML Hessian less its third and fourth likelihood-derivative terms, models the exact
Hessian where the fit keeps more than half its penalty's curvature in every direction the Laplace
objective retains: ``H + D`` positive definite there, ``H = D + P`` the penalised curvature and
``D`` the data's part. At any other fit ``B`` neither steps nor judges the stop, and a trial of a
step on ``B`` that is such a fit is not accepted; the exact path does what it always does.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import GaussianLS, SuperLSS, re
from superglm.distributional.smoothing import loop, newton
from superglm.solvers.rank import decompose_gram

from .test_distributional_newton_curvature_refresh import _controlled_endgame, _counted


def _fit(curvature, data, face=None):
    """A fit carrying the curvatures and the terminal rank the predicate reads."""
    curvature, data = np.asarray(curvature, dtype=float), np.asarray(data, dtype=float)
    if face is None:
        return SimpleNamespace(
            terminal_penalized_curvature=curvature,
            terminal_data_curvature=data,
            terminal_rank=decompose_gram(curvature),
            coefficient_face=None,
        )
    basis = np.asarray(face, dtype=float)
    face = SimpleNamespace(reduce_matrix=lambda matrix: basis.T @ matrix @ basis)
    return SimpleNamespace(
        terminal_penalized_curvature=curvature,
        terminal_data_curvature=data,
        terminal_reduced_rank=decompose_gram(face.reduce_matrix(curvature)),
        coefficient_face=face,
    )


def test_b_is_admitted_where_every_retained_direction_keeps_half_its_penalty():
    """``v'Hv > v'Pv / 2`` is ``v'(H + D)v > 0``. In a rotated basis with penalty
    ``diag(4, 4, 2, 3, 5, 6)`` the first direction keeps a share of 0.45 (data -2.2) or 0.55 (data
    -1.8) of its penalty: the first is barred, the second admitted. A face that eliminates that
    direction admits the first fit on what it retains."""
    rotation = np.linalg.qr(np.random.default_rng(11).standard_normal((6, 6)))[0]
    penalty = np.diag([4.0, 4.0, 2.0, 3.0, 5.0, 6.0])
    for share, admitted in ((0.45, False), (0.55, True)):
        data = rotation @ np.diag([(share - 1.0) * 4.0, 1.0, 1.0, 0.5, 2.0, 1.0]) @ rotation.T
        fit = _fit(rotation @ penalty @ rotation.T + data, data)
        assert newton._admits_penalty_hessian(fit) is admitted
        if not admitted:
            on_face = _fit(fit.terminal_penalized_curvature, data, face=rotation[:, 1:])
            assert newton._admits_penalty_hessian(on_face)


def test_a_direction_the_fit_discarded_neither_bars_nor_admits():
    """``H = [[1, 1, 0], [1, 1, 0], [0, 0, 1]]`` discards ``(1, -1, 0)``, along which the data
    cancel a penalty of one exactly, so ``H + D`` is negative there. The retained directions
    keep shares of 2 and 1: admitted. The same retained block with a share of 0.4 is barred.
    Mutation check: a factor over every kept column bars the first fit."""
    rotation = np.array([[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, np.sqrt(2.0)]]).T / np.sqrt(
        2
    )
    curvature = rotation @ np.diag([0.0, 2.0, 1.0]) @ rotation.T
    for penalty, admitted in (([1.0, 1.0, 1.0], True), ([1.0, 1.0, 2.5], False)):
        data = curvature - rotation @ np.diag(penalty) @ rotation.T
        fit = _fit(curvature, data)
        assert fit.terminal_rank.rank == 2
        assert newton._admits_penalty_hessian(fit) is admitted


def _gaussian_fit(lam, *, zeros=0, duplicate=False, scale=1.0):
    """A log-linked Gaussian mean with one random intercept and a column ``w`` at fixed ``lam``.

    ``zeros`` all-zero predictors, a duplicate of ``w`` or ``w`` multiplied by ``scale`` are
    added beside it; none changes what the fit can say about the intercept's curvature.
    """
    rows = 400
    rng = np.random.default_rng(591)
    noise = rng.normal(size=rows)
    y = 3.0 + noise - noise.mean()
    w = rng.normal(size=rows)
    columns = {f"zero{i}": np.zeros(rows) for i in range(zeros)}
    frame = pd.DataFrame(
        {"group": ["A"] * rows, "offset": -1.2, "unused": 0.0, "w": w * scale, "w2": w, **columns}
    )
    family = GaussianLS(scale_floor=0.0)
    terms = [re("group"), "w", *(["w2"] if duplicate else []), *columns]
    model = SuperLSS(
        family,
        family.location(*terms, intercept=False, link="log", offset="offset"),
        family.scale("unused", intercept=False),
    )
    model.fit(frame, y, lambdas={"location:group#wiggle": lam}, inner_tol=1e-10)
    return model._require_fitted().fit_state.solver_result


@pytest.mark.parametrize(("lam", "admitted"), [(300.0, True), (550.0, False)])
def test_aliased_columns_and_a_rescaled_column_change_no_decision(lam, admitted):
    """At ``lambda = 550`` the data cancel more than half the intercept's penalty (the smallest
    eigenvalue of the equilibrated ``H + D`` is -0.28); at 300 they cancel far less (+1.64).
    Five all-zero predictors, a duplicated column (a rank-deficient fit) and the column
    multiplied by ``1e7`` each give the same decision. Mutation check: a factor over every
    column, the all-zero ones included, bars the fit with them at 300."""
    plain = _gaussian_fit(lam)
    variants = {
        "zeros": _gaussian_fit(lam, zeros=5),
        "duplicate": _gaussian_fit(lam, duplicate=True),
        "rescaled": _gaussian_fit(lam, scale=1.0e7),
    }
    aliased, full = variants["duplicate"].terminal_rank, plain.terminal_rank
    assert (aliased.width, aliased.rank) == (full.width + 1, full.rank)
    assert newton._admits_penalty_hessian(plain) is admitted
    assert {
        name: newton._admits_penalty_hessian(fit) for name, fit in variants.items()
    } == dict.fromkeys(variants, admitted)


@pytest.mark.parametrize("scale", [1.0, 1.0e7, 1.0e-7])
def test_rescaling_an_independent_column_changes_no_decision(scale):
    """A curvature of 0.002 against a penalty of 0.01 along one coefficient, a share of 0.2,
    beside an independent coefficient whose column is multiplied by ``scale``: barred at every
    scale. Mutation check: allowing ``n u ||H + D||`` of rounding on the matrix before it is
    equilibrated admits the fit at ``1e7``."""
    curvature = np.diag([0.002, scale**2])
    data = np.diag([0.002 - 0.01, scale**2])
    assert not newton._admits_penalty_hessian(_fit(curvature, data))


def _tracked(value, admit):
    """``value`` that records the log lambdas of each trial, and a predicate read there.

    ``_controlled_endgame`` returns the entry fit for every trial and evaluates ``value`` once
    per trial fit, so the predicate answers for the trial fitted last: the trial being judged,
    or the accepted one the next iteration starts from.
    """
    seen = {}

    def tracked(r):
        seen["rho"] = np.array(r, dtype=float)
        return value(r)

    return tracked, lambda fit: bool(admit(seen["rho"]))


def _bowl(linear):
    return (
        lambda r: linear * (r[0] + r[1]) + 0.5 * (r[0] ** 2 + r[1] ** 2),
        lambda r: np.array([linear + r[0], linear + r[1]]),
    )


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.parametrize("admitted", [True, False], ids=["admitted", "barred"])
def test_a_fit_that_bars_b_takes_the_exact_pass_where_an_admitted_one_steps_on_b(
    monkeypatch, admitted
):
    """On ``0.02 (x + y) + (x^2 + y^2) / 2`` from ``(0, 0)`` with ``B`` the exact identity, a fit
    that admits ``B`` steps on it with no exact Hessian pass; one that bars it forms the exact
    Hessian and steps on that. Mutation check: a barred ``B`` that steps forms no pass."""
    value, gradient = _bowl(0.02)
    value, admits = _tracked(value, lambda r: admitted)
    monkeypatch.setattr(newton, "_admits_penalty_hessian", admits)
    exact_passes = []
    _outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        value,
        gradient,
        _counted(lambda r: np.eye(2), exact_passes),
        certificate=0.0,
        budget=1,
        penalty_hessian=lambda r: np.eye(2),
        newton_hessian="penalty",
    )
    (step,) = steps
    assert step.step_source == "newton" and step.accepted and step.backtracks == 0
    assert (step.hessian_certificate is None) is admitted
    assert len(exact_passes) == (0 if admitted else 1)
    np.testing.assert_allclose(list(step.proposed_log_steps.values()), [-0.02, -0.02], rtol=1e-12)


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.parametrize("admitted", ["start only", "within 0.75e-4"])
def test_a_trial_of_a_step_on_b_that_bars_it_is_not_accepted(monkeypatch, admitted):
    """On ``1e-4 (x + y) + (x^2 + y^2) / 2`` from ``(0, 0)`` the step on ``B = I`` reaches the
    minimum ``(-1e-4, -1e-4)``, and every trial along it lowers the objective. Where only the
    start admits ``B`` no trial is accepted, and the same point forms the exact Hessian, whose
    step to that minimum is accepted there untested. Where the trials within 0.75e-4 admit it,
    the half step is. Mutation check: without the test the full step on ``B`` is accepted."""
    value, gradient = _bowl(1.0e-4)
    if admitted == "start only":
        value, admits = _tracked(value, lambda r: not r.any())
    else:
        value, admits = _tracked(value, lambda r: r[0] > -0.75e-4)
    monkeypatch.setattr(newton, "_admits_penalty_hessian", admits)
    exact_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        value,
        gradient,
        _counted(lambda r: np.eye(2), exact_passes),
        certificate=0.0,
        budget=3 if admitted == "start only" else 1,
        penalty_hessian=lambda r: np.eye(2),
        newton_hessian="penalty",
    )
    on_b, *rest = steps
    assert on_b.step_source == "newton" and on_b.hessian_certificate is None
    if admitted == "start only":
        assert not on_b.accepted and on_b.backtracks == 8
        (exact,) = rest
        assert exact.hessian_certificate is not None and exact.accepted
        assert exact.lambdas_before == on_b.lambdas_before
        np.testing.assert_allclose(
            np.log(list(exact.lambdas_after.values())), [-1.0e-4, -1.0e-4], rtol=1e-9
        )
        assert len(exact_passes) == 1 and outcome.kind == "stationary"
    else:
        assert on_b.accepted and on_b.backtracks == 1 and not rest
        np.testing.assert_allclose(
            np.log(list(on_b.lambdas_after.values())), [-0.5e-4, -0.5e-4], rtol=1e-9
        )
        assert not exact_passes


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.parametrize("admitted", [True, False], ids=["admitted", "barred"])
def test_the_stop_is_not_judged_on_b_at_a_fit_that_bars_it(monkeypatch, admitted):
    """A hand-off record makes the start a point Wood's criterion can stop at: on
    ``1e-9 (x + y) + (x^2 + y^2) / 2`` the gradient there is under the bar. Where the start
    admits ``B`` the finish ends ``stationary`` with no step; where it bars ``B`` the stop's
    positive definite arm is not judged on it, and the exact Hessian is formed first.
    Mutation check: a barred ``B`` that judges the stop ends at once with no exact pass."""
    real_endgame = newton.run_newton_endgame
    handed = {}

    def capture(*args, **kwargs):
        handed.update(row=kwargs["history"][-1])
        raise _CapturedError

    from .test_distributional_newton_practical_handoff import _two_smooth_gaussian

    model, frame, y = _two_smooth_gaussian()
    with monkeypatch.context() as patch, pytest.raises(_CapturedError):
        patch.setattr(loop, "run_newton_endgame", capture)
        model.fit_reml(frame, y, outer="efs+newton", practical_reml=False)

    def handed_off(*args, **kwargs):
        start = kwargs["state"]
        kwargs["history"].append(
            replace(
                handed["row"],
                accepted=True,
                lambdas_after=dict(start.lambdas),
                objective_before=float(start.objective),
                objective_after=float(start.objective),
            )
        )
        return real_endgame(*args, **kwargs)

    monkeypatch.setattr(newton, "run_newton_endgame", handed_off)
    value, gradient = _bowl(1.0e-9)
    value, admits = _tracked(value, lambda r: admitted)
    monkeypatch.setattr(newton, "_admits_penalty_hessian", admits)
    exact_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        value,
        gradient,
        _counted(lambda r: np.eye(2), exact_passes),
        certificate=0.0,
        budget=3,
        penalty_hessian=lambda r: np.eye(2),
        newton_hessian="penalty",
    )
    assert outcome.kind == "stationary"
    assert len(exact_passes) == (0 if admitted else 1)
    assert len(steps) == (0 if admitted else 1)


class _CapturedError(Exception):
    """Raised in place of the endgame once the search's hand-off record is read."""


@pytest.mark.pins_behaviour
def test_a_healthy_fit_whose_data_cancel_half_its_penalty_reaches_the_exact_paths_optimum(
    monkeypatch,
):
    """Pins that the finish under ``efs+newton`` converges where the exact Hessian's path does.

    A 400-row log-linked Gaussian mean with one random intercept, searched from a large lambda
    in small steps: on the way the data cancel more than half the intercept's penalty (a share
    of 0.42 near lambda 773) though the Laplace objective is accurate there to 1e-3 nats. Both
    schedules end ``stationary`` at a fitted mean of 3.0 with objectives within the stop's bar.
    Mutation check: refusing every finish trial that bars ``B``, an exact step's included,
    stops the search short of that optimum.
    """
    rows = 400
    rng = np.random.default_rng(591)
    noise = rng.normal(size=rows)
    y = 3.0 + noise - noise.mean()
    frame = pd.DataFrame({"group": ["A"] * rows, "offset": -1.2, "unused": 0.0})
    results = {}
    for hessian in ("penalty", "exact"):
        family = GaussianLS(scale_floor=0.0)
        model = SuperLSS(
            family,
            family.location(re("group"), intercept=False, link="log", offset="offset"),
            family.scale("unused", intercept=False),
        )
        with monkeypatch.context() as patch:
            patch.setattr(
                loop, "run_newton_endgame", _with_newton_hessian(loop.run_newton_endgame, hessian)
            )
            model.fit_reml(
                frame,
                y,
                outer="efs+newton",
                initial_lambda=5.0 * rows,
                max_log_step=0.1,
                max_reml_iter=180,
                reml_tol=1e-8,
                inner_tol=1e-10,
            )
        smoothing = model._require_fitted().smoothing
        mean = float(np.exp(smoothing.terminal_fit.coefficients[0] - 1.2))
        results[hessian] = (smoothing.convergence_reason, smoothing.objective, mean)
    for reason, _objective, mean in results.values():
        assert reason == "stationary"
        assert mean == pytest.approx(3.0, abs=1e-3)
    penalty, exact = results["penalty"][1], results["exact"][1]
    assert abs(penalty - exact) <= 1e-8 * (1.0 + abs(exact))


def _with_newton_hessian(endgame, hessian):
    def run(*args, **kwargs):
        kwargs["efs_config"] = replace(kwargs["efs_config"], newton_hessian=hessian)
        return endgame(*args, **kwargs)

    return run
