"""Contract tests for ``SuperLSS.diagnose()`` and its fit work profile."""

from __future__ import annotations

import itertools
import pickle
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import superglm
import superglm.distributional.solver.solver as solver_module
from superglm import SuperLSS
from superglm.diagnostics.fit_report import (
    FitDiagnosticReport,
    FitPhaseProfile,
    FitWorkProfile,
    SmoothingComponentProfile,
)
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.fit_diagnostics import diagnose_distributional_fit
from superglm.distributional.model import fit_dense_distributional
from superglm.distributional.predictor import Predictor
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.smoothing.derivatives import LamlDerivativeError
from superglm.distributional.timing import FitPhaseRecorder, FitPhaseSnapshot
from superglm.distributional.weights import WeightContract
from superglm.features import Numeric, RandomEffect, Spline
from superglm.types import LambdaPolicy
from tests.bound_predictor_fixtures import model_from_templates

# The face this was calibrated on, with the curvature over the covariate: the
# penalty in knot intervals is h**3 that (h = 100, one interior knot on
# [-100, 100]), so the cap is scaled by h**-3 (a start scaled with it would sit
# under the fixed lower bound).
_PER_KNOT = 100.0**-3


@pytest.fixture(scope="module")
def profiled_face_fit() -> tuple[SuperLSS, FitPhaseSnapshot]:
    levels = np.array([-100.0, 0.0, 100.0])
    x = np.repeat(levels, 6)
    z = np.tile(np.repeat(levels, 2), 3)
    sign = np.tile(np.array([-1.0, 1.0]), 9)
    response = 0.4 + 0.006 * x + np.exp(-1.2 + 0.003 * z) * sign
    ticks = itertools.count()
    # A dyadic tick keeps every timing sum exact, so the profile's total can
    # be compared with the recorded fit total without a rounding allowance.
    recorder = FitPhaseRecorder(clock=lambda: next(ticks) * 2.0**-10)
    model = model_from_templates(
        family=GaussianLS(scale_floor=0.0),
        predictors=(
            Predictor("location", {"x": Spline(kind="cr", k=3)}),
            Predictor("scale", {"z": Spline(kind="cr", k=3)}),
        ),
    ).fit_reml(
        pd.DataFrame({"x": x, "z": z}),
        response,
        lambdas={"location:x#wiggle": 0.3, "scale:z#wiggle": 0.3},
        max_lambda=1.0e10 * _PER_KNOT,
        max_reml_iter=60,
        reml_tol=1.0e-8,
        inner_tol=1.0e-10,
        retain_rows=False,
        phase_recorder=recorder,
    )
    return model, recorder.snapshot()


def _fixed_model() -> SuperLSS:
    return model_from_templates(
        family=GaussianLS(scale_floor=0.01),
        predictors=(
            Predictor("location", {"x": Numeric()}),
            Predictor("scale", {}),
        ),
    )


def _phase(name: str, seconds: float, fit_seconds: float, calls: int) -> FitPhaseProfile:
    return FitPhaseProfile(
        name=name,
        seconds=seconds,
        fit_share=seconds / fit_seconds,
        calls=calls,
    )


def _component(**overrides) -> SmoothingComponentProfile:
    values = dict(
        name="location:x#wiggle",
        predictor="location",
        term="x",
        initial_lambda=0.3,
        final_lambda=1.0e10,
        accepted_moves=5,
        dominant_update_share=0.5,
        terminal_term_edf=1.0,
        null_space_dimension=1,
        outcome="exact_face",
        exact_face_iteration=6,
        exact_face_effect="linear_only",
        upper_bound_iterations=1,
    )
    values.update(overrides)
    return SmoothingComponentProfile(**values)


def _profile(**overrides) -> FitWorkProfile:
    fit_seconds = 0.25
    values = dict(
        n_observations=18,
        n_coefficients=6,
        fit_seconds=fit_seconds,
        outer_iterations=7,
        coefficient_fits=8,
        inner_iterations=8,
        rejected_proposals=0,
        backtracked_proposals=0,
        phases=(
            _phase("likelihood_evaluation", 0.1, fit_seconds, 24),
            _phase("coefficient_decomposition_solve", 0.05, fit_seconds, 16),
            _phase("orchestration_and_unmeasured", 0.1, fit_seconds, 0),
        ),
        smoothing_components=(_component(),),
    )
    values.update(overrides)
    return FitWorkProfile(**values)


def _report(**overrides) -> FitDiagnosticReport:
    values = dict(
        schema_version=2,
        rule_set_version=1,
        model_type="SuperLSS",
        family="GaussianLS",
        fit_revision=1,
        scope="fit",
        fit_status="converged_uncertified",
        findings=(),
        coverage=("Retained fit telemetry was examined.",),
        limitations=("No row evidence was examined.",),
        profile=_profile(),
    )
    values.update(overrides)
    return FitDiagnosticReport(**values)


def test_profile_rejects_inconsistent_phase_shares() -> None:
    profile = _profile()
    likelihood = next(item for item in profile.phases if item.name == "likelihood_evaluation")

    with pytest.raises(ValueError, match="fit_share must not exceed one"):
        replace(likelihood, fit_share=1.01)

    inconsistent = replace(likelihood, fit_share=likelihood.fit_share / 2.0)
    phases = tuple(
        inconsistent if item.name == likelihood.name else item for item in profile.phases
    )
    with pytest.raises(ValueError, match="phase fit_share"):
        replace(profile, phases=phases)


def test_profile_accepts_signed_term_edf_and_renders_shared_scope_once() -> None:
    report = _report()
    assert report.profile is not None
    component = report.profile.smoothing_components[0]
    first = replace(
        component,
        terminal_term_edf=-0.125,
        outcome="finite",
        exact_face_iteration=None,
        exact_face_effect=None,
    )
    second = replace(first, name=f"{first.name}-second")
    profiled = replace(
        report,
        profile=replace(report.profile, smoothing_components=(first, second)),
    )

    rendered = profiled.render()
    assert rendered.count("-0.125") == 1
    assert "flexibility is shared by all of its penalties" in rendered
    with pytest.raises(ValueError, match="schema_version=1"):
        replace(profiled, schema_version=1)


def test_profile_does_not_call_a_fixed_lambda_a_search_boundary() -> None:
    levels = np.array([-100.0, 0.0, 100.0])
    x = np.repeat(levels, 6)
    z = np.tile(np.repeat(levels, 2), 3)
    sign = np.tile(np.array([-1.0, 1.0]), 9)
    response = 0.4 + 0.006 * x + np.exp(-1.2 + 0.003 * z) * sign
    model = model_from_templates(
        family=GaussianLS(scale_floor=0.0),
        predictors=(
            Predictor(
                "location",
                {
                    "x": Spline(
                        kind="cr",
                        k=3,
                        lambda_policy=LambdaPolicy.fixed(1.0e10),
                    )
                },
            ),
            Predictor("scale", {"z": Spline(kind="cr", k=3)}),
        ),
    ).fit_reml(
        pd.DataFrame({"x": x, "z": z}),
        response,
        lambdas={"scale:z#wiggle": 0.3},
        max_reml_iter=4,
        retain_rows=False,
    )

    report = model.diagnose()
    assert report.profile is not None
    fixed = next(
        component
        for component in report.profile.smoothing_components
        if component.name == "location:x#wiggle"
    )

    assert fixed.final_lambda == 1.0e10
    assert fixed.outcome == "fixed"
    assert fixed.accepted_moves == 0
    assert fixed.upper_bound_iterations == 0
    rendered = report.render()
    assert "set by you" in rendered
    assert "at upper bound" not in rendered


def test_diagnose_leads_with_work_timing_and_smoothing_metrics(
    profiled_face_fit,
) -> None:
    model, measured = profiled_face_fit
    fitted = model._require_fitted()

    report = model.diagnose()
    profile = report.profile

    assert isinstance(report, FitDiagnosticReport)
    assert report == diagnose_distributional_fit(fitted, phase_snapshot=measured)
    assert report.schema_version == 2
    assert profile is not None
    assert profile.n_observations == 18
    assert profile.n_coefficients == len(model.coef_)
    assert profile.fit_seconds == measured.seconds["fit_total"]
    assert profile.outer_iterations == model.result_.n_smoothing_iter
    assert profile.inner_iterations == model.result_.n_inner_iter
    assert fitted.smoothing is not None
    assert profile.coefficient_fits == len(fitted.smoothing.coefficient_fits)
    assert profile.backtracked_proposals >= profile.rejected_proposals
    likelihood = next(item for item in profile.phases if item.name == "likelihood_evaluation")
    assert likelihood.calls == measured.counts["likelihood_evaluation"]
    assert likelihood.seconds == measured.exclusive_seconds["likelihood_evaluation"]
    assert likelihood.fit_share == pytest.approx(likelihood.seconds / profile.fit_seconds)
    assert sum(item.fit_share for item in profile.phases) == pytest.approx(1.0)
    assert {item.name for item in profile.phases}.isdisjoint(
        {"initialization", "terminal_observed_retry_fallback"}
    )
    assert any(item.name == "orchestration_and_unmeasured" for item in profile.phases)
    terminal = next(
        item for item in profile.phases if item.name == "terminal_inference_and_null_fit"
    )
    assert terminal.seconds == measured.exclusive_seconds["inference_edf"]
    assert all(item.name != "inference_edf" for item in profile.phases)
    dense = next(item for item in profile.phases if item.name == "dense_predictor_matrices")
    assert dense.calls == measured.counts["dense_predictor_matrices"]
    assert dense.seconds == measured.exclusive_seconds["dense_predictor_matrices"]
    assert report.findings == diagnose_distributional_fit(fitted).findings

    rendered = report.render()
    assert rendered.startswith("SuperLSS fit diagnosis")
    assert "Fit time:" in rendered
    assert "Work" in rendered
    assert "Smoothing rounds" in rendered
    assert "Coefficient fits" in rendered
    assert "Time distribution" in rendered
    assert "Smoothing parameters" in rendered
    assert f"(status code: {report.fit_status})" in rendered
    assert "Setting up the terms" in rendered and "predictor_compilation" not in rendered


def _smooth_lss_fit_inputs() -> tuple[SuperLSS, pd.DataFrame, np.ndarray]:
    """An unfitted EFS model with automatic starting lambdas and its data."""
    x = np.linspace(0.0, 1.0, 80)
    response = 0.3 + np.sin(2.0 * np.pi * x) + np.random.default_rng(446).normal(0.0, 0.25, 80)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=(
            Predictor(
                "location",
                {
                    "x": Spline(
                        kind="cr", n_knots=6, lambda_policy={"wiggle": LambdaPolicy.estimate()}
                    )
                },
            ),
            Predictor("scale", {}),
        ),
    )
    return model, pd.DataFrame({"x": x}), response


def test_diagnose_counts_a_phase_nested_in_another_once(monkeypatch) -> None:
    """Issue #446: a phase timed inside another is not charged to both.

    With automatic lambdas, EFS initialisation builds the dense predictor
    matrices inside ``layout_penalty_assembly``.  The fake clock jumps by
    ``jump`` whenever the matrices are built, so counting the nested build in
    both phases puts the reported phases past the fit total, which the
    unfixed profile refused with a ValueError.  Integer readings keep every
    sum exact.
    """
    jump = 2.0**20
    readings = itertools.count()
    offset = [0.0]
    original = solver_module.dense_predictor_matrices

    def slow_build(layout):
        offset[0] += jump
        return original(layout)

    monkeypatch.setattr(solver_module, "dense_predictor_matrices", slow_build)
    recorder = FitPhaseRecorder(clock=lambda: float(next(readings)) + offset[0])
    model, frame, response = _smooth_lss_fit_inputs()
    model.fit_reml(frame, response, phase_recorder=recorder)
    measured = recorder.snapshot()
    assert measured.seconds["layout_penalty_assembly"] > jump  # the build ran inside it

    profile = model.diagnose().profile

    assert profile is not None
    phases = {item.name: item for item in profile.phases}
    assert phases["dense_predictor_matrices"].seconds >= jump
    assert phases["layout_penalty_assembly"].seconds < jump
    assert profile.fit_seconds == measured.seconds["fit_total"]
    assert sum(item.seconds for item in profile.phases) == profile.fit_seconds


def _fixed_fit_inputs() -> tuple[pd.DataFrame, np.ndarray]:
    """Data for ``_fixed_model``: a fit short enough to time tick by tick."""
    x = np.linspace(-1.0, 1.0, 48)
    return pd.DataFrame({"x": x}), 0.4 + 0.7 * x + 0.15 * np.sin(7.0 * x)


def test_diagnose_leaves_out_time_a_caller_spent_before_the_fit() -> None:
    """A caller's phase open on the recorder before the fit is not the fit's time.

    The fit runs inside the caller's ``serialization`` phase, after a
    10,000-tick delay in it.  The fit's profile is its own ``fit_total``, as on
    master, and holds none of the delay; the unfixed profile added it.  The
    caller's recorder still sees every tick once.
    """
    readings = itertools.count()
    offset = [0.0]
    recorder = FitPhaseRecorder(clock=lambda: float(next(readings)) + offset[0])
    frame, response = _fixed_fit_inputs()
    model = _fixed_model()

    with recorder.measure("serialization"):
        offset[0] += 10_000.0
        model.fit_reml(frame, response, phase_recorder=recorder)
    measured = recorder.snapshot()

    profile = model.diagnose().profile

    assert profile is not None
    own = model._fit_phase_snapshot.seconds["fit_total"]
    assert profile.fit_seconds == own == measured.seconds["fit_total"] < 10_000.0
    assert sum(measured.exclusive_seconds.values()) == measured.seconds["serialization"]


def test_a_manual_sample_during_the_fit_stays_out_of_its_time(monkeypatch) -> None:
    """A sample ``add``-ed while the fit runs is not counted on top of the clock.

    A hook in the fit's first dense-matrix build advances the clock 1,000
    ticks and also records them with ``add``.  The fit's time is its own
    ``fit_total``, which spans those ticks once, as master reports; counting
    the manual sample in the exclusive partition added them again.  (The
    null model's later build is left alone.)
    """
    readings = itertools.count()
    offset = [0.0]
    recorder = FitPhaseRecorder(clock=lambda: float(next(readings)) + offset[0])
    original = solver_module.dense_predictor_matrices
    builds = itertools.count()

    def sampled_build(layout):
        if next(builds) == 0:
            offset[0] += 1_000.0
            recorder.add("serialization", 1_000.0)
        return original(layout)

    monkeypatch.setattr(solver_module, "dense_predictor_matrices", sampled_build)
    frame, response = _fixed_fit_inputs()
    model = _fixed_model().fit_reml(frame, response, phase_recorder=recorder)
    measured = recorder.snapshot()

    profile = model.diagnose().profile

    assert profile is not None
    own = model._fit_phase_snapshot.seconds["fit_total"]
    assert profile.fit_seconds == own == measured.seconds["fit_total"]
    assert 1_000.0 < profile.fit_seconds < 2_000.0  # the jump once, the sample never
    assert measured.manual_seconds["serialization"] == 1_000.0
    assert sum(measured.exclusive_seconds.values()) == measured.seconds["fit_total"]


def test_a_caller_fit_total_wrapping_a_fit_counts_its_inclusive_time_once() -> None:
    """A phase nested in itself across recorders is counted at its outermost observation.

    The caller wraps the fit in its own ``fit_total``.  Folding the fit in
    must not add the fit's ``fit_total`` on top of the caller's, which already
    spans it.
    """
    readings = itertools.count()
    recorder = FitPhaseRecorder(clock=lambda: float(next(readings)))
    frame, response = _fixed_fit_inputs()
    model = _fixed_model()

    with recorder.measure("fit_total"):
        model.fit_reml(frame, response, phase_recorder=recorder)
    measured = recorder.snapshot()

    profile = model.diagnose().profile

    assert profile is not None
    assert measured.counts["fit_total"] == 2
    assert sum(measured.exclusive_seconds.values()) == measured.seconds["fit_total"]
    own = model._fit_phase_snapshot.seconds["fit_total"]
    assert profile.fit_seconds == own < measured.seconds["fit_total"]


@pytest.mark.parametrize("clock", ["default", "counting"])
def test_a_caller_measurement_during_the_fit_keeps_the_fit_published(clock) -> None:
    """A caller's phase measured while the fit runs is counted once, in order.

    The family's ``bind_likelihood`` measures the caller's ``serialization`` on
    the caller's recorder during the fit, inside the caller's own open
    ``serialization``.  The fit is published and diagnosed, as on master, and
    on a counting clock the caller's recorder counts every tick once.
    """
    readings = itertools.count()
    recorder = (
        FitPhaseRecorder(clock=lambda: float(next(readings)))
        if clock == "counting"
        else FitPhaseRecorder()
    )

    class MeasuredGaussianLS(GaussianLS):
        def bind_likelihood(self, y, weights, observation):
            with recorder.measure("serialization"):
                return super().bind_likelihood(y, weights, observation)

    family = MeasuredGaussianLS()
    frame, response = _fixed_fit_inputs()
    model = SuperLSS(family, family.location("x"), family.scale())

    with recorder.measure("serialization"):
        model.fit_reml(frame, response, phase_recorder=recorder)
    measured = recorder.snapshot()

    profile = model.diagnose().profile

    assert profile is not None
    assert profile.fit_seconds is not None and profile.fit_seconds > 0.0
    assert measured.counts["serialization"] == 2
    if clock == "counting":
        own = model._fit_phase_snapshot.seconds["fit_total"]
        assert profile.fit_seconds == own == measured.seconds["fit_total"]
        assert sum(measured.exclusive_seconds.values()) == measured.seconds["serialization"]


def test_a_reused_recorder_profiles_each_fit_on_its_own() -> None:
    """The second fit on a recorder reports its own phases, not the running totals."""
    readings = itertools.count()
    recorder = FitPhaseRecorder(clock=lambda: float(next(readings)))
    model, frame, response = _smooth_lss_fit_inputs()
    model.fit_reml(frame, response, phase_recorder=recorder)

    before = recorder.snapshot()
    model.fit_reml(frame, response, phase_recorder=recorder)
    after = recorder.snapshot()
    profile = model.diagnose().profile

    assert profile is not None
    assert profile.fit_seconds == after.seconds["fit_total"] - before.seconds["fit_total"]
    likelihood = next(item for item in profile.phases if item.name == "likelihood_evaluation")
    assert likelihood.seconds == (
        after.exclusive_seconds["likelihood_evaluation"]
        - before.exclusive_seconds["likelihood_evaluation"]
    )
    assert likelihood.calls == (
        after.counts["likelihood_evaluation"] - before.counts["likelihood_evaluation"]
    )


def test_exact_face_profile_names_the_driving_terms_without_contradicting_itself(
    profiled_face_fit,
) -> None:
    model, _measured = profiled_face_fit

    report = model.diagnose()
    assert report.profile is not None
    components = {item.name: item for item in report.profile.smoothing_components}

    assert set(components) == {"location:x#wiggle", "scale:z#wiggle"}
    for name, component in components.items():
        assert component.initial_lambda == 0.3
        assert component.final_lambda == model.result_.smoothing_parameters[name]
        assert component.outcome == "exact_face"
        assert component.exact_face_iteration is not None
        assert component.null_space_dimension == 1
        assert component.terminal_term_edf == model.result_.term_edf[name.removesuffix("#wiggle")]
        assert component.exact_face_effect == "linear_only"
        assert 0.0 <= component.dominant_update_share <= 1.0

    codes = {finding.code for finding in report.findings}
    assert "smoothing.penalized_subspace_suppressed" in codes
    rendered = report.render()
    assert "reduced to a straight line" in rendered
    assert "Moved most" in rendered
    assert "At largest" in rendered
    assert "Subject:" not in rendered
    assert "Code:" not in rendered


def test_exact_face_profile_distinguishes_fully_penalized_random_effects() -> None:
    groups = np.tile(np.array(["a", "b", "c"]), 8)
    response = np.repeat(np.array([0.7, 0.9, 1.1, 1.3, 0.8, 1.2, 1.0, 1.0]), 3)
    model = fit_dense_distributional(
        pd.DataFrame({"group": groups}),
        response,
        family=GaussianLS(),
        predictors=(
            Predictor("location", {"group": RandomEffect()}),
            Predictor("scale", {}),
        ),
        weight_contract=WeightContract("prior"),
        lambdas={"location:group#wiggle": 10.0},
        config=DenseSolverConfig(tolerance=1.0e-10, max_iterations=150),
        efs_config=DistributionalEFSConfig(
            max_iterations=8,
            tolerance=1.0e-8,
            maximum_lambda=10.0,
        ),
        retain_rows=False,
    )

    report = diagnose_distributional_fit(model)
    assert report.profile is not None
    component = report.profile.smoothing_components[0]

    assert component.null_space_dimension == 0
    assert component.exact_face_effect == "fully_suppressed"
    assert "smoothed away completely" in report.render()
    assert "straight line" not in report.render()
    assert all("loaded artifact" not in limitation for limitation in report.limitations)


def test_report_is_honest_when_machine_timing_is_unavailable(
    profiled_face_fit,
) -> None:
    model, _measured = profiled_face_fit

    restored = pickle.loads(pickle.dumps(model))
    restored._fit_phase_snapshot = None
    report = restored.diagnose()

    assert report.profile is not None
    assert report.profile.fit_seconds is None
    assert report.profile.phases == ()
    assert "Timing unavailable" in report.render()


def test_diagnose_tracks_successive_public_fits() -> None:
    frame = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 8)})
    first_response = 0.5 + frame["x"].to_numpy()
    second_response = 2.0 - 2.0 * frame["x"].to_numpy()
    model = _fixed_model().fit(frame, first_response)
    first = model.diagnose()

    model.fit(frame, second_response)
    second = model.diagnose()

    assert first.fit_revision == 1
    assert second.fit_revision == 2
    assert first != second
    assert pickle.loads(pickle.dumps(model)).diagnose().fit_revision == 2
    model._fit_revision = 999
    assert model.diagnose().fit_revision == 2


def test_dense_fit_constructs_the_requested_authoritative_revision() -> None:
    frame = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 8)})
    model = fit_dense_distributional(
        frame,
        0.5 + frame["x"].to_numpy(),
        family=GaussianLS(scale_floor=0.01),
        predictors=(
            Predictor("location", {"x": Numeric()}),
            Predictor("scale", {}),
        ),
        weight_contract=WeightContract("prior"),
        lambdas={},
        retain_rows=False,
        revision=7,
    )

    assert model.fit_state.revision == 7


@pytest.mark.parametrize("revision", [0, -1, True, 1.5])
def test_dense_fit_rejects_invalid_revision_before_normalizing_input(revision) -> None:
    with pytest.raises(ValueError, match="revision must be a positive integer"):
        fit_dense_distributional(
            object(),
            np.array([1.0]),
            family=GaussianLS(),
            predictors=(),
            weight_contract=WeightContract("prior"),
            revision=revision,
        )


def test_diagnose_requires_a_fit_and_exports_only_the_report_container() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        _fixed_model().diagnose()

    assert superglm.FitDiagnosticReport is FitDiagnosticReport
    assert "FitDiagnosticReport" in superglm.__all__
    assert {
        "DiagnosticAction",
        "DiagnosticEvidence",
        "DiagnosticFinding",
        "DiagnosticSubject",
    }.isdisjoint(superglm.__all__)


@pytest.mark.parametrize(
    ("slope_over_bar", "certificate_over_bar", "warned"),
    [(5.0, 0.0, True), (-5.0, 0.0, True), (0.5, 0.0, False), (1.5, 1.0, False)],
    ids=["above-the-bar", "downhill-beyond-the-bar", "within-the-bar", "within-its-certificate"],
)
def test_a_plain_efs_stop_on_a_slope_is_disclosed_by_name(
    monkeypatch, slope_over_bar, certificate_over_bar, warned
) -> None:
    """The exact slope at a plain Fellner--Schall stop is measured and disclosed, never used.

    One term's slope is set in units of the stationarity bar, ``reml_tol * (1 + |V|)``; a
    warning names it only where the slope clears the bar by more than its certificate, and
    its evidence compares that certified size with the bar, the sign kept apart.
    """
    from superglm.distributional.smoothing import loop
    from tests.test_distributional_newton_practical_handoff import _two_smooth_gaussian

    real_slope = loop.fellner_schall_stop_slope
    measured = {}

    def set_one_slope(*args, **kwargs):
        stop_slope = real_slope(*args, **kwargs)
        gradient, certificate = stop_slope.gradient, stop_slope.certificate
        measured.update(gradient)
        bar = kwargs["config"].score_bar(kwargs["state"].objective)
        name = next(iter(gradient))
        return replace(
            stop_slope,
            gradient={**dict.fromkeys(gradient, 0.0), name: slope_over_bar * bar},
            certificate={**certificate, name: certificate_over_bar * bar},
        )

    unmeasured, frame, response = _two_smooth_gaussian()
    with monkeypatch.context() as patch:
        patch.setattr(loop, "fellner_schall_stop_slope", lambda *args, **kwargs: loop.StopSlope())
        unmeasured.fit_reml(frame, response, outer="efs")
    monkeypatch.setattr(loop, "fellner_schall_stop_slope", set_one_slope)
    model, _, _ = _two_smooth_gaussian()
    model.fit_reml(frame, response, outer="efs")

    smoothing = model._require_fitted().smoothing
    reference = unmeasured._require_fitted().smoothing
    assert tuple(measured) == tuple(name for name in smoothing.lambdas)
    assert (smoothing.converged, smoothing.convergence_reason, smoothing.objective) == (
        reference.converged,
        reference.convergence_reason,
        reference.objective,
    )
    assert dict(smoothing.lambdas) == dict(reference.lambdas)
    assert smoothing.terminal_gradient is None
    name, slope = next(iter(smoothing.efs_stop_gradient.items()))
    findings = [f for f in model.diagnose().findings if f.code == "fit.stop_not_stationary"]
    assert bool(findings) is warned
    if warned:
        (finding,) = findings
        assert finding.severity == "warning"
        assert finding.subject.component == name
        assert f"{slope:.3g}" in finding.observed
        assert f"{smoothing.stationarity_bar:.3g}" in finding.observed
        assert "outer='efs'" in finding.actions[0].question
        (compared,) = (item for item in finding.evidence if item.comparator is not None)
        size = abs(slope) - smoothing.efs_stop_gradient_certificate[name]
        assert (compared.value, compared.comparator) == (size, "<=")
        assert compared.threshold == smoothing.stationarity_bar < size
        assert ("efs_stop_gradient", slope) in {
            (item.metric, item.value) for item in finding.evidence
        }


def test_the_default_search_measures_no_plain_efs_slope() -> None:
    from tests.test_distributional_newton_practical_handoff import _two_smooth_gaussian

    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response)
    assert model._require_fitted().smoothing.efs_stop_gradient is None


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "error", [ValueError, FloatingPointError, OverflowError, LamlDerivativeError]
)
def test_a_stop_slope_the_pass_cannot_evaluate_leaves_the_fit_and_publishes_nothing(
    monkeypatch, error
) -> None:
    """The pass is disclosure only: whatever failure its derivatives raise (for example a
    lambda of 1e158 whose penalty Hessian overflows), the plain search's stop is returned as
    it was, with no slope, no reason and no warning.

    Pins that a failed derivative pass neither aborts the fit nor emits a warning; the scale
    remains at the penalised-likelihood mode because stepping it needs the same pass."""
    from superglm.distributional.smoothing import loop as loop_module
    from superglm.distributional.smoothing import newton as newton_module
    from tests.test_distributional_newton_practical_handoff import _two_smooth_gaussian

    reference, frame, response = _two_smooth_gaussian()
    with monkeypatch.context() as patch:
        patch.setattr(loop_module, "entry_gradient", lambda *args, **kwargs: None)
        reference.fit_reml(frame, response, outer="efs")
    raised = []

    def fail(*args, **kwargs):
        raised.append(error)
        raise error("forced")

    monkeypatch.setattr(newton_module, "laml_derivatives", fail)
    model, _, _ = _two_smooth_gaussian()
    model.fit_reml(frame, response, outer="efs")

    smoothing, unpatched = model._require_fitted().smoothing, reference._require_fitted().smoothing
    assert set(raised) == {error}
    assert (smoothing.converged, smoothing.convergence_reason, smoothing.objective) == (
        unpatched.converged,
        unpatched.convergence_reason,
        unpatched.objective,
    )
    assert smoothing.efs_stop_gradient is None
    assert smoothing.efs_stop_gradient_withheld is None
    assert "fit.stop_not_stationary" not in {f.code for f in model.diagnose().findings}


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.parametrize("source", ["fisher", "nearest_semidefinite"])
def test_a_stop_slope_over_a_substituted_curvature_is_withheld_with_its_reason(
    monkeypatch, source
) -> None:
    """Over a substitute curvature the certificate does not bound the slope's error.

    Sol, with Fisher published on this fit: a certified scale slope of -0.0169 where refits
    give -0.0218, and 5e-7 on the location where refits give -0.0058. No slope is measured,
    and the plain stop's termination finding says why.
    """
    from copy import copy

    from superglm.distributional.smoothing import loop
    from tests.test_distributional_newton_practical_handoff import _two_smooth_gaussian

    real_slope = loop.fellner_schall_stop_slope

    def substituted(*args, state, **kwargs):
        fit = copy(state.fit)
        telemetry = replace(state.fit.terminal_curvature, actual_source=source)
        object.__setattr__(fit, "terminal_curvature", telemetry)
        return real_slope(*args, state=replace(state, fit=fit), **kwargs)

    monkeypatch.setattr(loop, "fellner_schall_stop_slope", substituted)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response, outer="efs")

    smoothing = model._require_fitted().smoothing
    assert smoothing.converged
    assert smoothing.efs_stop_gradient is smoothing.efs_stop_gradient_certificate is None
    findings = model.diagnose().findings
    assert "fit.stop_not_stationary" not in {f.code for f in findings}
    (termination,) = (f for f in findings if f.code == "fit.termination_uncertified")
    assert ("efs_stop_gradient", "slope not certified: terminal curvature substituted") in {
        (item.metric, item.value) for item in termination.evidence
    }


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("law", [superglm.GaussianLS, superglm.TwoPieceNormalLSS])
def test_a_fit_whose_noise_is_under_the_scale_floor_says_so(law, discrete):
    """A fit whose constant noise sits below scale_floor emits one warning, prints it in summary(), and reports numerics.scale_floor in diagnose(), staying quiet once the floor is removed."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"x": rng.uniform(0, 1, 400)})
    rate = 0.05 + 0.004 * np.sin(6 * X.x.to_numpy()) + 0.003 * rng.normal(size=400)

    def fitted(floor):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            model = SuperLSS(
                law(scale_floor=floor), location=[superglm.s("x", k=8)], discrete=discrete
            )
            model.fit_reml(X, rate)
        notes = [str(item.message) for item in said if "scale_floor" in str(item.message)]
        codes = {finding.code for finding in model.diagnose().findings}
        return model, notes, "scale_floor" in str(model.summary()), "numerics.scale_floor" in codes

    model, notes, *shown = fitted(0.01)
    assert len(notes) == 1 and "400 of 400" in notes[0] and notes[0] in model.result_.warnings
    assert shown == [True, True]
    model, notes, *shown = fitted(0.0)
    assert notes == [] and shown == [False, False]


def test_a_scale_curve_under_the_floor_on_part_of_the_rows_says_how_many():
    """A varying scale curve that drops near scale_floor on part of the data reports the exact count of affected rows in the warning."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"z": rng.uniform(0, 1, 1000)})
    y = 0.004 * np.exp(2.7 * X.z.to_numpy()) * rng.normal(size=1000)
    with pytest.warns(match="scale_floor"):
        model = SuperLSS(GaussianLS(), location=[], scale=[superglm.s("z", k=8)]).fit_reml(X, y)
    near = int((model.predict_parameters(X)["scale"] < 0.025).sum())
    assert 0 < near < 1000 and f" {near} of 1000 " in model.result_.floor_note


@pytest.mark.parametrize("known", [False, True])
def test_a_scale_that_varies_is_warned_about_above_the_floor_and_one_number_is_not(known):
    """A varying scale bent above scale_floor warns with a suggestive diagnostic finding, whereas a constant scale freely estimated just above the floor stays quiet."""
    noise = np.random.default_rng(1).normal(size=(3, 200))
    noise = (noise - noise.mean(axis=1, keepdims=True)) / noise.std(axis=1, keepdims=True)
    X = pd.DataFrame({"z": np.repeat([0.0, 1.0, 2.0], 200)})
    X["log_sd"] = np.log(0.004) + X.z * np.log(4.0)
    y = 0.25 + np.exp(X.log_sd.to_numpy()) * noise.ravel()
    scale = {"offset": "log_sd"} if known else {}
    law = GaussianLS()
    with pytest.warns(match="scale_floor"):
        model = SuperLSS(law, law.scale(*(() if known else ("z",)), **scale)).fit(X, y)
    assert model.predict_parameters(X)["scale"].min() > 0.0103
    found = {finding.code: finding.confidence for finding in model.diagnose().findings}
    assert found["numerics.scale_floor"] == "suggestive"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SuperLSS(law, location=[]).fit(X, 0.25 + 0.01006 * noise.ravel())
