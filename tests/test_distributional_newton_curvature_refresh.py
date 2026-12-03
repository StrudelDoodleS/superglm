"""Refresh an old negative-curvature verdict once BFGS approaches a stop."""

from dataclasses import replace

import numpy as np
import pytest
from benchmarks._c3_c1_fixtures import lss_model, marked_book
from benchmarks.c3_c1_complete_fit import gaussian_fragmented_fixture

from superglm.distributional import GeneralizedParetoLSS
from superglm.distributional.smoothing import newton
from superglm.distributional.smoothing.derivatives import LamlDerivativeError


def _case(kind):
    if kind == "gaussian":
        model, frame, y, *_ = gaussian_fragmented_fixture(4096, 4)
        return model, frame, y
    book = marked_book(10000, tail=True)
    keep = (book["policy"] < 10000) & (book["losses"] > 1000)
    frame = book["frame"].iloc[book["policy"][keep]].reset_index(drop=True)
    return lss_model(GeneralizedParetoLSS(), 3), frame, book["losses"][keep] - 1000


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("no_endpoint_trial")
@pytest.mark.parametrize("kind", ["gaussian", "gpd"])
def test_newton_refreshes_indefinite_curvature_after_accepted_bfgs_steps(monkeypatch, kind):
    """Pin the fresh Hessian an endgame forms after its first one was indefinite.

    The old Hessian must not veto completion at every later accepted point.
    On the unfixed solver, these real fits exhaust the Newton budget despite
    satisfying the gradient, objective-change and remaining-gain checks.
    They request one Hessian and retain its negative-curvature flag throughout.
    The GPD fit's hand-off point is indefinite only where a flat shape penalty's
    walk leaves it, short of its cap, so the search makes no endpoint trial; the
    Gaussian fit makes none either way.
    """
    real_derivatives = newton.laml_derivatives
    real_freeze = newton.freeze_flat_directions
    hessians = []
    gradient_fits = []
    gradient_workspaces = []
    gradients = []
    active_masks = []

    def record_freeze(*args, **kwargs):
        result = real_freeze(*args, **kwargs)
        gradient = gradients[-1]
        active_masks.append(
            ~np.asarray(result.frozen) & (gradient.gradient_certificate < np.abs(gradient.gradient))
        )
        return result

    def record_derivatives(*args, **kwargs):
        if kwargs["want_hessian"]:
            assert kwargs["fit"] is gradient_fits[-1]
            assert kwargs["reuse"] is gradient_workspaces[-1]
        result = real_derivatives(*args, **kwargs)
        if kwargs["want_hessian"]:
            hessians.append((kwargs["fit"], dict(kwargs["lambdas"]), result, active_masks[-1]))
        else:
            gradient_fits.append(kwargs["fit"])
            gradient_workspaces.append(kwargs["reuse"])
            gradients.append(result)
        return result

    monkeypatch.setattr(newton, "laml_derivatives", record_derivatives)
    monkeypatch.setattr(newton, "freeze_flat_directions", record_freeze)
    model, frame, y = _case(kind)
    model.fit_reml(frame, y, outer="efs+newton", practical_reml=False)
    smoothing = model._require_fitted().smoothing

    first_fit, first_lambdas, first, active = hessians[0]
    # The initial negative eigenvalue is separated from both the derivative
    # certificate and a conservative relative perturbation of the matrix.
    block = first.hessian[np.ix_(active, active)]
    error = np.linalg.norm(first.hessian_certificate[np.ix_(active, active)], 2)
    error += np.sqrt(np.finfo(float).eps) * np.linalg.norm(block, 2)
    assert np.linalg.eigvalsh(block)[0] < -error
    assert len(hessians) > 1, "an old indefinite Hessian needs a fresh evaluation near a stop"
    assert hessians[-1][0] is not first_fit
    assert hessians[-1][1] != first_lambdas
    assert any(item.accepted and item.step_source == "bfgs" for item in smoothing.history)
    assert smoothing.converged and smoothing.matched_certified
    assert smoothing.convergence_reason == "stationary"
    assert smoothing.iterations < smoothing.config.max_iterations
    assert gradient_fits[-1] is smoothing.terminal_fit
    assert smoothing.terminal_evidence_fresh
    assert smoothing.terminal_projected_gradient_norm <= smoothing.stationarity_bar
    assert all(
        value <= smoothing.stationarity_bar
        for value in smoothing.terminal_gradient_certificate.values()
    )


@pytest.mark.parametrize("failure", ["unavailable", "untrusted", "indefinite"])
def test_failed_curvature_refresh_keeps_bounded_bfgs_fallback(monkeypatch, failure):
    """A refresh failure keeps the accepted state and the existing inverse memory.

    ``max_reml_iter=30`` bounds warm-up and endgame together; with its refreshes
    failing, the fallback needs more than that, so the budget ends it.
    """
    real_derivatives = newton.laml_derivatives
    hessian_calls = []
    gradient_fits = []
    gradients = []

    def fail_refresh(*args, **kwargs):
        if kwargs["want_hessian"]:
            hessian_calls.append(dict(kwargs["lambdas"]))
            if len(hessian_calls) > 1 and failure == "unavailable":
                raise LamlDerivativeError("injected unavailable Hessian at curvature refresh")
        else:
            gradient_fits.append(kwargs["fit"])
        result = real_derivatives(*args, **kwargs)
        if not kwargs["want_hessian"]:
            gradients.append(result)
        if kwargs["want_hessian"] and len(hessian_calls) > 1 and failure == "untrusted":
            result = replace(
                result,
                hessian_certificate=np.full_like(
                    result.hessian, 1.0 + np.linalg.norm(result.hessian, 2)
                ),
            )
        if kwargs["want_hessian"] and len(hessian_calls) > 1 and failure == "indefinite":
            result = replace(
                result,
                hessian=-np.eye(len(result.names))
                * (1.0 + np.linalg.norm(result.hessian_certificate, 2)),
            )
        return result

    monkeypatch.setattr(newton, "laml_derivatives", fail_refresh)
    model, frame, y = _case("gaussian")
    model.fit_reml(frame, y, outer="efs+newton", practical_reml=False, max_reml_iter=30)
    smoothing = model._require_fitted().smoothing

    assert len(hessian_calls) > 1
    assert any(
        item.accepted
        and item.step_source == "bfgs"
        and dict(item.lambdas_before) == hessian_calls[1]
        for item in smoothing.history
    )
    assert smoothing.iterations <= smoothing.config.max_iterations
    assert gradient_fits[-1] is smoothing.terminal_fit
    assert smoothing.terminal_fit.converged
    assert dict(smoothing.terminal_gradient) == dict(
        zip(gradients[-1].names, gradients[-1].gradient, strict=True)
    )
    assert dict(smoothing.terminal_gradient_certificate) == dict(
        zip(gradients[-1].names, gradients[-1].gradient_certificate, strict=True)
    )
    assert smoothing.smoothing_hessian is None
    assert smoothing.smoothing_hessian_certificate is None
    if failure in {"unavailable", "indefinite"}:
        assert len(hessian_calls) > 2
        assert not smoothing.converged
        assert smoothing.convergence_reason == "max_iterations"
    if smoothing.converged:
        # The existing fallback contract certifies first-order stationarity;
        # it does not claim a positive-definite terminal Hessian.
        assert smoothing.convergence_reason == "stationary"
        assert smoothing.terminal_evidence_fresh
        assert smoothing.terminal_projected_gradient_norm <= smoothing.stationarity_bar
        assert all(
            value <= smoothing.stationarity_bar
            for value in smoothing.terminal_gradient_certificate.values()
        )


@pytest.mark.usefixtures("no_endpoint_trial")
def test_a_hessian_with_an_uncertified_diagonal_steps_the_rest_by_newton(monkeypatch):
    """WPS16 §3.1 4(b), (e): an exact Hessian whose certificate signs every active diagonal but
    some steps the signed terms by Newton on their block and the others by the quasi-Newton step
    on theirs, so the step descends. This fixture's first exact Hessian is concave on one scale
    term, as ``lss_gamma``'s was on ``VehPower`` (#758); the unfixed search discarded it and
    stepped every term by BFGS from the identity."""
    real_derivatives = newton.laml_derivatives
    real_newton, real_bfgs = newton.newton_direction, newton.bfgs_direction
    events = []

    def record_derivatives(*args, **kwargs):
        result = real_derivatives(*args, **kwargs)
        if kwargs["want_hessian"]:
            events.append(("hessian", result))
        return result

    def newton_step(gradient, hessian, active, **kwargs):
        events.append(("newton", np.array(active, dtype=bool)))
        return real_newton(gradient, hessian, active, **kwargs)

    def bfgs_step(gradient, inverse, active, **kwargs):
        events.append(("bfgs", np.array(active, dtype=bool)))
        return real_bfgs(gradient, inverse, active, **kwargs)

    monkeypatch.setattr(newton, "laml_derivatives", record_derivatives)
    monkeypatch.setattr(newton, "newton_direction", newton_step)
    monkeypatch.setattr(newton, "bfgs_direction", bfgs_step)
    model, frame, y = _case("gaussian")
    model.fit_reml(frame, y, outer="efs+newton", practical_reml=False)
    smoothing = model._require_fitted().smoothing

    kinds = [kind for kind, _ in events]
    first = kinds.index("hessian")
    hessian = events[first][1]
    fraction = smoothing.config.hessian_certificate_fraction
    signed = fraction * np.diag(hessian.hessian) > np.max(hessian.hessian_certificate)
    assert not signed.all()
    (_, newton_mask), (_, bfgs_mask) = events[first + 1], events[first + 2]
    assert kinds[first + 1 : first + 3] == ["newton", "bfgs"]
    assert newton_mask.any() and bfgs_mask.any() and not np.any(newton_mask & bfgs_mask)
    assert np.all(signed[newton_mask]) and not np.any(signed[bfgs_mask])
    step = next(item for item in smoothing.history if item.stage == "newton")
    assert step.step_source == "newton"
    descent = sum(step.gradient[name] * value for name, value in step.proposed_log_steps.items())
    assert descent < 0.0
    assert smoothing.converged and smoothing.convergence_reason == "stationary"
