from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import superglm.distributional as distributional
import superglm.distributional.families as distributional_families
import superglm.distributional.fit_state as fit_state_module
import superglm.distributional.smoothing.evidence as evidence_module
from superglm import Spline
from superglm.distributional import GammaLS, Predictor
from superglm.distributional.families.negative_binomial import NegativeBinomialLS
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.features import RandomEffect
from tests._matched_certified import assert_matched_certified
from tests.bound_predictor_fixtures import model_from_templates


@pytest.mark.parametrize(
    "name",
    [
        "GaussianLS",
        "DirichletLSS",
        "GammaLS",
        "GeneralizedGammaLSS",
        "GeneralizedParetoLSS",
        "LogNormalLS",
        "MultinomialLSS",
        "NegativeBinomialLS",
        "TweedieLSS",
        "TwoPieceLogNormalLSS",
        "TwoPieceNormalLSS",
        "PoissonLS",
        "ZINB",
        "ZIP",
        "ZIT",
        "Hurdle",
        "Predictor",
    ],
)
def test_review_supported_constructors_import_from_root(name):
    import superglm

    assert getattr(superglm, name) is getattr(distributional, name)
    assert name in superglm.__all__


def test_negative_binomial_lss_is_exported_from_both_public_family_namespaces() -> None:
    """Kills omitting either supported public import path for the NB2 family."""
    assert distributional.NegativeBinomialLS is NegativeBinomialLS
    assert distributional_families.NegativeBinomialLS is NegativeBinomialLS


def test_public_dirichlet_constructor_preserves_the_joint_composition_contract():
    """Public exports resolve the real vector law, without inventing scalar APIs."""
    import superglm
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights

    family_type = superglm.DirichletLSS
    assert distributional.DirichletLSS is distributional_families.DirichletLSS is family_type
    family = family_type(components=("first", "second", "third"))
    response = np.array([[0.2, 0.3, 0.5]])
    weights = resolve_likelihood_weights(
        None, n_observations=1, contract=WeightContract(semantics="frequency")
    )
    plan = family.bind_likelihood(response, weights, COMPLETE_OBSERVATION)
    evaluation = family.evaluate_natural(response, np.ones((1, 3)), plan)
    assert np.all(evaluation.valid)
    np.testing.assert_allclose(evaluation.reported_log_likelihood, np.log(2.0), atol=1e-14)
    assert family.response_spec.shape == (3,)
    assert family.default_prediction_columns == family.components
    assert family.default_prediction_name == "mean_composition"
    np.testing.assert_allclose(family.default_prediction(np.array([[2.0, 3.0, 5.0]])), response)
    for name in ("cdf", "quantile", "variance"):
        assert not hasattr(family, name)


def test_a_non_converged_fit_warns_and_its_summary_says_so(monkeypatch) -> None:
    """Returned, not refused, and never silent (the GPD repro of register A3).

    A strict fit stopped at its iteration cap is a non-converged fit: it warns,
    and every summary row says the numbers are an iterate's. A negative term
    EDF -- what the non-converged GPD shape smooth reported, -2.196 with an
    empty note -- is called out on its row. Mutation check: master warned
    nothing and left every note empty.
    """
    from superglm import ConvergenceWarning, GaussianLS, SuperLSS, s
    from superglm.distributional import terms as terms_module

    rng = np.random.default_rng(2)
    n = 600
    frame = pd.DataFrame({"x": rng.uniform(-1.0, 1.0, n)})
    response = np.sin(2.0 * frame["x"].to_numpy()) + rng.normal(0.0, 0.3, n)
    family = GaussianLS()
    model = SuperLSS(family, family.location(s("x", kind="cr", k=6)), family.scale())
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model.fit_reml(frame, response, max_reml_iter=1, practical_reml=False)
    assert model.result_.converged is False
    notes = model.summary()["note"]
    assert all("fit not converged" in note for note in notes)

    real_outcome = terms_module._term_test_from_covariance

    def negative_edf(prepared, matrix):
        return replace(real_outcome(prepared, matrix), edf=-2.196)

    monkeypatch.setattr(terms_module, "_term_test_from_covariance", negative_edf)
    table = model.summary()
    term_notes = table.loc[table["term"] != "(intercept)", "note"]
    assert all("negative EDF (-2.2) is not interpretable" in note for note in term_notes)


def test_a_fixed_lambda_fit_warns_once_of_non_convergence_and_records_it() -> None:
    """A fixed-lambda ``fit()`` stopped at ``max_inner_iter`` must emit one ``ConvergenceWarning``, record it in ``result_.warnings``, and flag the summary.

    If this fails, an unconverged ``fit()`` stops silently without warning the user.
    """
    from superglm import ConvergenceWarning, GaussianLS, SuperLSS, s

    rng = np.random.default_rng(2)
    n = 600
    frame = pd.DataFrame({"x": rng.uniform(-1.0, 1.0, n)})
    response = np.sin(2.0 * frame["x"].to_numpy()) + rng.normal(0.0, 0.3, n)
    family = GaussianLS()
    model = SuperLSS(family, family.location(s("x", kind="cr", k=6)), family.scale())
    # 1.0 over x: the penalty is measured in its five knot intervals.
    per_knot = float((np.ptp(frame["x"]) / 5) ** -3)
    with pytest.warns(ConvergenceWarning, match="larger max_inner_iter") as caught:
        model.fit(frame, response, lambdas={"location:x#wiggle": per_knot}, max_inner_iter=1)
    assert len(caught) == 1
    assert model.result_.warnings == (str(caught[0].message),)
    assert model.result_.converged is False
    assert all("fit not converged" in note for note in model.summary()["note"])


def test_a_fit_inside_another_call_warns_once_at_the_callers_line() -> None:
    """Non-convergence warnings from ``compare_free_levels=True`` and ``cross_validate()`` must point to the caller's line and not duplicate shared warnings.

    If this fails, warnings blame internal library lines or repeat the same stop message twice.
    """
    from superglm import (
        ConvergenceWarning,
        GaussianLS,
        OrderedCategorical,
        SuperLSS,
        cross_validate,
        s,
        term,
    )

    rng = np.random.default_rng(7)
    frame = pd.DataFrame({"x": rng.uniform(size=200), "tier": np.tile(["a", "b", "c", "d"], 50)})
    y = np.sin(6.0 * frame["x"]) + np.exp(2.0 * frame["x"]) * rng.normal(size=200)
    ordered = term(
        "tier",
        OrderedCategorical(
            order=["a", "b", "c", "d"],
        ),
    )
    model = SuperLSS(GaussianLS(), location=[ordered, "x"], scale=["x"])
    with pytest.warns(ConvergenceWarning) as said:
        model.fit(frame, y, lambdas=1.0, compare_free_levels=True, max_inner_iter=1)
    assert model.free_levels_model_ is not None and not model.free_levels_model_.result_.converged
    assert [each.filename for each in said] == [__file__]
    curve = SuperLSS(GaussianLS(), location=[s("x", k=5)], scale=["x"])
    with pytest.warns(ConvergenceWarning) as said:
        cross_validate(
            curve,
            frame,
            y,
            cv=_Halves(),
            fit_mode="fit",
            fit_kwargs={"max_inner_iter": 1, "lambdas": 1.0},
        )
    assert [each.filename for each in said] == [__file__] * 2


class _Halves:
    """Two folds, odd and even rows."""

    def split(self, X, y=None, groups=None):
        at = np.arange(len(X))
        yield at[at % 2 == 0], at[at % 2 == 1]
        yield at[at % 2 == 1], at[at % 2 == 0]

    def get_n_splits(self, X=None, y=None, groups=None):
        return 2


@pytest.mark.usefixtures("scale_at_the_fitted_means")
def test_public_gamma_reml_exposes_an_exact_face_at_the_default_lambda_cap(
    monkeypatch,
) -> None:
    """Kills accepting an exact face only inside private EFS state."""
    x_unique = np.linspace(-1.0, 1.0, 24)
    groups = np.array(["a", "b", "c"])
    residual_factors = np.array([0.62, 0.84, 1.16, 1.38])
    x = np.repeat(x_unique, len(groups) * len(residual_factors))
    group = np.tile(np.repeat(groups, len(residual_factors)), len(x_unique))
    factors = np.tile(np.tile(residual_factors, len(groups)), len(x_unique))
    mean = np.exp(0.45 + 0.48 * np.sin(np.pi * x) + 0.18 * x)
    response = mean * factors
    weights = 0.65 + 0.7 * (x + 1.0) / 2.0
    frame = pd.DataFrame({"x": x, "group": group})
    default_cap = DistributionalEFSConfig().maximum_lambda
    assert default_cap == 1.0e10
    null_configs = []
    real_null_fit = fit_state_module.fit_joint_null_model

    def capture_null_config(*args, **kwargs):
        null_configs.append(kwargs.get("config"))
        return real_null_fit(*args, **kwargs)

    monkeypatch.setattr(fit_state_module, "fit_joint_null_model", capture_null_config)

    model = model_from_templates(
        family=GammaLS(),
        predictors=(
            Predictor("mean", {"x": Spline(kind="cr", n_knots=5)}),
            Predictor("scale", {"group": RandomEffect()}),
        ),
    ).fit_reml(
        frame,
        response,
        sample_weight=weights,
        lambdas={"mean:x#wiggle": 0.5, "scale:group#wiggle": default_cap},
        max_reml_iter=120,
        reml_tol=1.0e-3,
        max_inner_iter=150,
        inner_tol=1.0e-9,
        # the start sits on this absolute cap, whatever the data's information unit
        max_lambda=default_cap,
    )

    fitted = model._require_fitted()
    assert fitted.smoothing is not None
    assert fitted.fit_state.requested_solver_config.coefficient_curvature == "observed"
    assert fitted.fit_state.requested_solver_config.max_iterations == 150
    assert fitted.fit_state.requested_solver_config.tolerance == 1.0e-9
    assert fitted.result.config.coefficient_curvature == "observed"
    assert len(null_configs) == 1
    assert null_configs[0].coefficient_curvature == "observed"
    assert model.training_telemetry().curvature_policy == "observed"
    assert fitted.smoothing.config.maximum_lambda == default_cap
    assert fitted.smoothing.converged is True
    assert fitted.smoothing.matched_certified is False
    with pytest.raises(
        RuntimeError,
        match="exact coefficient face is numerically supported but not certified",
    ):
        assert_matched_certified(fitted.smoothing)
    evidence = fitted.smoothing.terminal_endpoint_directions["scale:group#wiggle"]
    assert evidence.authority_identifier == "analytic-observed-curvature-direction/v1"
    assert evidence.decision == "endpoint"
    assert evidence.lower_bound > 0.0
    face_events = tuple(
        item
        for item in fitted.smoothing.history
        if item.activated_face_components or item.revalidated_face_components
    )
    assert len(face_events) == 2
    assert face_events[0].activated_face_components == ("scale:group#wiggle",)
    assert face_events[1].revalidated_face_components == ("scale:group#wiggle",)
    assert fitted.smoothing.history[-1] is face_events[1]
    assert all(len(item.coefficient_fit_indices) == 2 for item in face_events)
    assert len(fitted.smoothing.coefficient_fits) == 1 + sum(
        len(item.coefficient_fit_indices) for item in fitted.smoothing.history
    )
    activation_position = fitted.smoothing.history.index(face_events[0])
    for item in fitted.smoothing.history[activation_position + 1 :]:
        for fit_index in item.coefficient_fit_indices:
            config = fitted.smoothing.coefficient_fits[fit_index].config
            assert config.coefficient_curvature == "observed"
            assert config.tolerance == 1.0e-12
    terminal_recheck = face_events[1]
    assert terminal_recheck.accepted_fit_index is not None
    source = fitted.smoothing.coefficient_fits[terminal_recheck.source_fit_index]
    endpoint = fitted.smoothing.coefficient_fits[terminal_recheck.accepted_fit_index]
    assert endpoint.score_relative <= endpoint.config.tolerance
    np.testing.assert_array_equal(endpoint.coefficients, source.coefficients)
    endpoint_face = endpoint.coefficient_face
    assert endpoint_face is not None
    assert model.exact_face_components_ == ("scale:group#wiggle",)
    assert model.result_.exact_face_components == model.exact_face_components_
    assert fitted.fit_state.exact_face_components == model.exact_face_components_
    assert model.smoothing_parameters_["scale:group#wiggle"] == default_cap

    constrained = fitted.layout.term_slices["scale:group"]
    covariance = model.covariance_
    assert np.all(np.isfinite(covariance))
    np.testing.assert_array_equal(
        covariance[constrained, :],
        np.zeros((constrained.stop - constrained.start, covariance.shape[1])),
    )
    np.testing.assert_array_equal(
        covariance[:, constrained],
        np.zeros((covariance.shape[0], constrained.stop - constrained.start)),
    )
    assert model.result_.term_edf["scale:group"] == 0.0
    parameters = model.predict_parameters(frame).to_numpy()
    assert np.all(np.isfinite(parameters))
    assert np.all(parameters > 0.0)


@pytest.mark.usefixtures("scale_at_the_fitted_means")
def test_a_face_fit_reuses_the_objectives_penalty_evaluation_for_its_evidence(monkeypatch) -> None:
    """Kills forming the projected penalty evaluation twice for the state its objective scored."""
    x = np.repeat(np.linspace(-1.0, 1.0, 24), 12)
    group = np.tile(np.repeat(["a", "b", "c"], 4), 24)
    factors = np.tile(np.tile([0.62, 0.84, 1.16, 1.38], 3), 24)
    response = np.exp(0.45 + 0.48 * np.sin(np.pi * x) + 0.18 * x) * factors
    frame = pd.DataFrame({"x": x, "group": group})
    given = []
    real = evidence_module.projected_component_states

    def recording(**kwargs):
        given.append(kwargs["evaluation"] is not None)
        return real(**kwargs)

    monkeypatch.setattr(evidence_module, "projected_component_states", recording)
    model = model_from_templates(
        family=GammaLS(),
        predictors=(
            Predictor("mean", {"x": Spline(kind="cr", n_knots=5)}),
            Predictor("scale", {"group": RandomEffect()}),
        ),
    ).fit_reml(
        frame,
        response,
        lambdas={"mean:x#wiggle": 0.5, "scale:group#wiggle": 1.0e10},
        max_reml_iter=120,
        reml_tol=1.0e-3,
        max_inner_iter=150,
        inner_tol=1.0e-9,
    )
    assert model.exact_face_components_ == ("scale:group#wiggle",)
    assert any(given)
