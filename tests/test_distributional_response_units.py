"""A fit's step cap and stops do not depend on the response's units (#923)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import (
    ZIP,
    Constraint,
    GaussianLS,
    LogNormalLS,
    NegativeBinomialLS,
    Numeric,
    SuperLSS,
    TwoPieceNormalLSS,
    s,
    term,
)
from superglm.distributional.solver import solver
from superglm.links import LogLink


@pytest.mark.parametrize("fit", ["fixed", "shaped", "reml"])
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "chunked"])
@pytest.mark.parametrize("family_type", [GaussianLS, TwoPieceNormalLSS])
def test_a_response_in_other_units_gets_the_same_curve(family_type, discrete, fit):
    x = np.linspace(0.0, 1.0, 500)
    X = pd.DataFrame({"x": x})
    y = 3.0 + np.sin(3.0 * x) + np.random.default_rng(923).normal(0.0, 0.3, x.size)

    def fitted(unit):
        family = family_type(scale_floor=0.01 * unit)
        rule = Constraint.fit.concave if fit == "shaped" else None
        others = [family.skew()] if family_type is TwoPieceNormalLSS else []
        location = family.location(s("x", k=8, constraint=rule))
        model = SuperLSS(family, location, family.scale(), *others, discrete=discrete)
        if fit == "reml":
            model.fit_reml(X, unit * y)
        else:
            model.fit(X, unit * y, lambdas={"location:x#wiggle": 0.1 / unit**2})
        assert model.result_.converged
        curves = model.predict_parameters(X)[["location", "scale"]].to_numpy() / unit
        return curves, model.result_.total_effective_df, model.result_.n_inner_iter

    curves, edf, steps = fitted(1e6)
    expected_curves, expected_edf, expected_steps = fitted(1.0)
    # The search for the smoothing stops within its own tolerance of one answer.
    rtol = 1e-3 if fit == "reml" else 1e-6
    np.testing.assert_allclose(curves, expected_curves, rtol=rtol)
    np.testing.assert_allclose(edf, expected_edf, rtol=rtol)
    assert steps <= 2 * expected_steps


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("family_type, unit", [(NegativeBinomialLS, 1e-3), (ZIP, 1e6)])
def test_an_input_in_other_units_gets_the_same_size_or_share_of_zeros(family_type, unit):
    """Pins that rescaling an unpenalised covariate on a held size or extra-zero predictor leaves the fit unchanged.

    Covers both the search steps and the terminal rank decision across unit factors
    of 1e-3 and 1e6.
    """
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.uniform(size=2_000), "sum": rng.uniform(0.1, 2.0, 2_000)})
    mean = np.exp(np.sin(4.0 * X["x"]))
    size = np.exp(1.2 - 0.8 * X["sum"])
    y = rng.poisson(mean * rng.gamma(size, 1.0 / size)).astype(float)
    family = family_type()
    last = family.theta if family_type is NegativeBinomialLS else family.extra_zero

    def fitted(unit):
        frame = X.assign(sum=unit * X["sum"])
        model = SuperLSS(family, family.mean(s("x", k=8)), last(term("sum", Numeric())))
        model.fit_reml(frame, y)
        assert model.result_.converged
        eta, error = model.predict_link(frame, se_fit=True)
        return np.concatenate([eta, error], axis=1), model.result_.n_smoothing_iter

    found, rounds = fitted(unit)
    expected, expected_rounds = fitted(1.0)
    np.testing.assert_allclose(found, expected, rtol=1e-6, atol=1e-6)
    assert rounds == expected_rounds


def test_only_a_location_of_the_response_has_its_units():
    """A location of the logarithm has the identity link, and no units."""
    response = np.array([100.0, 500.0])

    def sizes(family, link=None, offset=0.0):
        links = [parameter.default_link for parameter in family.parameters]
        links[0] = links[0] if link is None else link
        states = [SimpleNamespace(link=each, offset=offset) for each in links]
        layout = SimpleNamespace(predictors=states)
        return solver._predictor_sizes(family, layout, response).tolist()

    assert sizes(GaussianLS()) == [200.0, 1.0]
    assert sizes(TwoPieceNormalLSS()) == [200.0, 1.0, 1.0]
    assert sizes(GaussianLS(), offset=np.array([0.0, 300.0])) == [50.0, 1.0]
    assert sizes(GaussianLS(), LogLink()) == [1.0, 1.0]
    assert sizes(LogNormalLS(parametrisation="location")) == [1.0, 1.0]
