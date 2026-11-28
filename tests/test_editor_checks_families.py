"""Every built-in SuperLSS family through the editor's four checks on a held-out split.

A check the family cannot serve is unavailable with the page's sentence, and is not offered;
none raises. A family added to ``superglm.distributional.families`` joins the sweep by itself.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import superglm.distributional.families as families
from superglm import SuperLSS, bind_predictor
from superglm.distributional.family import DistributionalFamily
from superglm.distributional.kernels._common import UnrepresentableLawError
from superglm.distributional.kernels.generalized_gamma import (
    GeneralizedGammaDomainError,
    GeneralizedGammaMeanDomainError,
    GeneralizedGammaRangeError,
)
from superglm.distributional.kernels.generalized_pareto import GeneralizedParetoDomainError
from superglm.distributional.kernels.two_piece import TwoPieceDomainError
from superglm.distributional.posterior import PosteriorDraws
from superglm.editor import checks
from superglm.editor.checks import CHECK_REPORTS, check_body, null_replicates, offered_checks
from superglm.editor.evaluation import EvaluationDataset

SEED = 20261128
N_FIT, N_HELD = 200, 100
#: Arguments of the families that need some to be built.
_ARGUMENTS = {"DirichletLSS": (("a", "b", "c"),)}


def _family_names() -> list[str]:
    names = []
    for name in families.__all__:
        kind = getattr(families, name)
        # A family binds a likelihood; links and errors are exported beside the families.
        if not (isinstance(kind, type) and hasattr(kind, "bind_likelihood")):
            continue
        if isinstance(kind(*_ARGUMENTS.get(name, ())), DistributionalFamily):
            names.append(name)
    return names


def _responses(name: str, rng: np.random.Generator) -> np.ndarray:
    """Responses each family takes: counts, compositions, else positive amounts."""
    n = N_FIT + N_HELD
    if name == "NegativeBinomialLS":
        return stats.nbinom.rvs(2, 0.3, size=n, random_state=rng).astype(np.float64)
    if name == "DirichletLSS":
        return stats.dirichlet.rvs([2.0, 3.0, 4.0], size=n, random_state=rng)
    return stats.gamma.rvs(4.0, scale=0.5, size=n, random_state=rng)


@pytest.mark.parametrize("name", _family_names())
def test_every_check_answers_or_says_why_for_each_family(name):
    """Each family intercept-only, its four checks on a held-out split: each body answers, or
    is unavailable with a sentence, and a check not offered is never answered. Mutation check:
    without the variance capability in ``_unsupported`` NegativeBinomialLS offers actual over
    expected and its body raises ``NotImplementedError``."""
    family = getattr(families, name)(*_ARGUMENTS.get(name, ()))
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, N_FIT + N_HELD)})
    y = _responses(name, rng)
    predictors = [bind_predictor(family, parameter.name) for parameter in family.parameters]
    with warnings.catch_warnings():
        # A start or a stop on these few rows may warn; the checks are what is read here.
        warnings.simplefilter("ignore")
        lss = SuperLSS(family, *predictors).fit(X.iloc[:N_FIT], y[:N_FIT])
    held = EvaluationDataset(
        name="validation",
        label="Validation",
        X=X.iloc[N_FIT:].reset_index(drop=True),
        y=y[N_FIT:],
    )
    offered = offered_checks(lss)
    for report in CHECK_REPORTS:
        body = check_body(report, lss, held, inputs=["x"])
        json.dumps(body, allow_nan=False)
        if not body["available"]:
            assert isinstance(body["reason"], str) and body["reason"], (name, report)
        else:
            assert report in offered, (name, report)


_UNSIMULATED_ROWS = (
    "The band treats the fitted parameters as exact, because these rows could not be simulated."
)


def test_a_draw_outside_the_generalized_gammas_joint_domain_keeps_the_known_level(monkeypatch):
    """The mean form needs ``1 + sigma Q > 0``. A draw whose scale and shape each lie in their
    supports but break it on the held-out rows, here ``Q = -2 / sigma``, has no law to draw a
    replicate from, as a draw outside one support has none. So the four bodies answer at the
    known level and say why. Any other refusal of the family's quantile at a draw is a fault and
    still raises. Mutation checks: without the catch every body raises
    ``GeneralizedGammaDomainError``; catching that whole class turns the other refusal into the
    fallback.
    """
    family = families.GeneralizedGammaLSS()
    X = pd.DataFrame({"x": np.arange(40.0)})
    y = np.exp(np.random.default_rng(123).normal(size=40))
    predictors = [bind_predictor(family, parameter.name) for parameter in family.parameters]
    lss = SuperLSS(family, *predictors).fit(X.iloc[:20], y[:20])
    held = EvaluationDataset(
        name="validation", label="Validation", X=X.iloc[20:].reset_index(drop=True), y=y[20:]
    )
    fitted = lss._require_fitted()
    scale, shape = (state.coefficient_slice for state in fitted.layout.predictors[1:])

    def drawing(first_shape):
        """The fit's coefficients, the first draw's shape ``first_shape(sigma)``."""

        def draws(model, n_draws, *, covariance, seed):
            beta = np.tile(fitted.prediction_coefficients, (n_draws, 1))
            beta[0, shape] = first_shape(family.scale_floor + np.exp(beta[0, scale]))
            names = tuple(fitted.layout.coefficient_names)
            return PosteriorDraws(beta, covariance_kind="fixed", seed=seed, coefficient_names=names)

        return draws

    monkeypatch.setattr(checks, "posterior_draws", drawing(lambda sigma: -2.0 / sigma))
    for report in CHECK_REPORTS:
        body = check_body(report, lss, held, inputs=["x"])
        json.dumps(body, allow_nan=False)
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            "known",
            0,
            _UNSIMULATED_ROWS,
        ), report

    quantile = type(family).quantile

    def refusing(self, p, theta):
        # A refusal of the Weibull rows only the first draw has, inside the joint domain.
        if np.any(np.asarray(theta)[:, 2] == 1.0):
            raise GeneralizedGammaDomainError("generalized gamma row is outside the domain")
        return quantile(self, p, theta)

    monkeypatch.setattr(checks, "posterior_draws", drawing(lambda sigma: 1.0))
    monkeypatch.setattr(type(family), "quantile", refusing)
    with pytest.raises(GeneralizedGammaDomainError, match="outside the domain"):
        null_replicates(lss, held, inputs=["x"])


def test_a_replicate_past_float64s_range_keeps_the_known_level():
    """A location-form fit whose scale grows with ``x``, checked far past its rows at ``x = 5``:
    some posterior draws put a replicate's quantile past the largest float, which the family
    refuses as not representable. Such a replicate is a response that is not finite, so the three
    bodies that read the law answer at the known level and say why, as they do for a draw outside
    the joint domain; actual over expected says the law has no finite Mean there. Mutation check:
    without the catch ``check_pit`` raises the family's refusal."""
    family = families.GeneralizedGammaLSS(parametrisation="location")
    x = np.linspace(-1.0, 1.0, 300)
    y = np.exp(np.exp(x) * np.random.default_rng(123).normal(size=300))
    lss = SuperLSS(family, family.location(), family.scale("x"), family.shape()).fit(
        pd.DataFrame({"x": x}), y
    )
    held = EvaluationDataset(
        name="validation",
        label="Validation",
        X=pd.DataFrame({"x": np.full(20, 5.0)}),
        y=np.ones(20),
    )
    with pytest.raises(GeneralizedGammaRangeError):
        family.quantile(np.array([1.0 - 1e-12]), np.array([[0.0, 1e3, 1.0]]))
    bodies = {report: check_body(report, lss, held, inputs=["x"]) for report in CHECK_REPORTS}
    json.dumps(bodies, allow_nan=False)
    assert bodies.pop("check_ae")["reason"] == checks._NO_FINITE_MEAN
    for report, body in bodies.items():
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            "known",
            0,
            _UNSIMULATED_ROWS,
        ), report


@pytest.mark.parametrize(
    ("make", "read", "theta", "own", "message"),
    [
        pytest.param(
            families.GeneralizedGammaLSS,
            "quantile",
            [1.0, 0.5, -4.0],
            GeneralizedGammaMeanDomainError,
            "mean does not exist",
            id="generalized-gamma-joint-domain",
        ),
        pytest.param(
            lambda: families.GeneralizedGammaLSS(parametrisation="location"),
            "quantile",
            [0.0, 1e3, 1.0],
            GeneralizedGammaRangeError,
            "quantile is not representable",
            id="generalized-gamma-quantile",
        ),
        pytest.param(
            lambda: families.GeneralizedGammaLSS(parametrisation="location"),
            "variance",
            [0.0, 3e3, 0.0],
            GeneralizedGammaDomainError,
            "variance is unresolved in the numerical range",
            id="generalized-gamma-variance",
        ),
        pytest.param(
            families.LogLogisticLSS,
            "quantile",
            [1.0, 1e-3],
            ValueError,
            "finite quantile is unresolved in the numerical range",
            id="log-logistic-quantile",
        ),
        pytest.param(
            families.LogLogisticLSS,
            "mean",
            [1e308, 1.5],
            ValueError,
            "finite mean is unresolved in the numerical range",
            id="log-logistic-mean",
        ),
        pytest.param(
            families.LomaxLSS,
            "quantile",
            [1.0, 1e-3],
            ValueError,
            "finite quantile is unresolved in the numerical range",
            id="lomax-quantile",
        ),
        pytest.param(
            families.LomaxLSS,
            "mean",
            [1e308, 1.5],
            ValueError,
            "finite mean is unresolved in the numerical range",
            id="lomax-mean",
        ),
        pytest.param(
            families.TwoPieceLogNormalLSS,
            "quantile",
            [1.0, 7.2e10, 0.0],
            TwoPieceDomainError,
            "mean loading is not representable",
            id="two-piece-mean-loading",
        ),
        pytest.param(
            families.GeneralizedParetoLSS,
            "variance",
            [1e-160, 0.1],
            GeneralizedParetoDomainError,
            "finite variance is unresolved in the numerical range",
            id="generalized-pareto-variance",
        ),
    ],
)
def test_each_familys_law_refusal_is_one_class_and_keeps_its_own_type(
    make, read, theta, own, message
):
    """A built-in family's refusal of its law at parameters each in its own support, outside
    the joint domain or past float64's range, is an ``UnrepresentableLawError``, the one class
    the simulation catches, and keeps the type and message it had, which callers may catch."""
    family = make()
    rows = np.array([theta], dtype=np.float64)
    reads = {
        "quantile": lambda: family.quantile(np.array([0.99]), rows),
        "mean": lambda: family.default_prediction(rows),
        "variance": lambda: family.variance(rows),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(own, match=message) as refused:
            reads[read]()
    assert isinstance(refused.value, UnrepresentableLawError)
