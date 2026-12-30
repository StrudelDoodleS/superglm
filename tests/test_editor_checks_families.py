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
from scipy import special, stats

import superglm.distributional.families as families
from superglm import SuperLSS, bind_predictor
from superglm.distributional.families import tweedie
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
#: The families whose response is a table.
_TABLES = ("DirichletLSS", "MultinomialLSS")
#: Arguments of the families that need some to be built.
_ARGUMENTS = {
    **dict.fromkeys(_TABLES, (("a", "b", "c"),)),
    "Hurdle": (families.GammaLS(),),
}
#: Functions build these, so the walk over the exported classes misses them.
_INFLATED = {"ZIP": families.ZIP(), "ZIP(tied=True)": families.ZIP(tied=True)}
_COUNTS = ("NegativeBinomialLS", "PoissonLS", "ZIP", "ZIP(tied=True)")


def _family(name: str, **options):
    if name in _INFLATED:
        return _INFLATED[name]
    return getattr(families, name)(*_ARGUMENTS.get(name, ()), **options)


def _family_names() -> list[str]:
    names = []
    for name in families.__all__:
        kind = getattr(families, name)
        # A family binds a likelihood; links and errors are exported beside the families.
        if not (isinstance(kind, type) and hasattr(kind, "bind_likelihood")):
            continue
        if isinstance(kind(*_ARGUMENTS.get(name, ())), DistributionalFamily):
            names.append(name)
    return [*names, *_INFLATED]


def _responses(name: str, rng: np.random.Generator) -> np.ndarray:
    """Responses each family takes: counts, compositions, shares, else positive amounts."""
    n = N_FIT + N_HELD
    if name in _COUNTS:
        return stats.nbinom.rvs(2, 0.3, size=n, random_state=rng).astype(np.float64)
    if name == "DirichletLSS":
        return stats.dirichlet.rvs([2.0, 3.0, 4.0], size=n, random_state=rng)
    if name == "MultinomialLSS":
        return rng.choice(["a", "b", "c"], size=n)
    if name == "BetaLSS":
        return stats.beta.rvs(2.0, 3.0, size=n, random_state=rng)
    y = stats.gamma.rvs(4.0, scale=0.5, size=n, random_state=rng)
    return np.where(rng.uniform(size=n) < 0.2, 0.0, y) if name == "Hurdle" else y


@pytest.mark.parametrize("name", _family_names())
def test_every_check_answers_or_says_why_for_each_family(name):
    """Each family intercept-only, its four checks on a held-out split: each body answers, or
    is unavailable with a sentence, and a check not offered is never answered. Mutation check:
    without the variance capability in ``_unsupported`` NegativeBinomialLS offers actual over
    expected and its body raises ``NotImplementedError``."""
    family = _family(name)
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
    assert bodies.pop("check_mean")["reason"] == (
        "The predicted distribution has no finite Mean on 20 rows of Validation, so it has no "
        "mean reliability."
    )
    for report, body in bodies.items():
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            "known",
            0,
            _UNSIMULATED_ROWS,
        ), report


#: Where the far-row sweep checks each fit: ten times past the edge of its rows in [-1, 1].
_FAR = 10.0


def _spread_responses(name: str, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Responses whose spread grows with ``x``, in each family's support."""
    if name == "BetaLSS":
        precision = np.exp(2.0 + x)
        return rng.beta(0.4 * precision, 0.6 * precision)
    if name == "DirichletLSS":
        alpha = np.exp(np.stack([0.5 + 0.3 * k + x for k in range(3)], axis=1))
        return np.stack([rng.dirichlet(a) for a in alpha])
    if name == "MultinomialLSS":
        drawn = 0.5 * x[:, None] * np.arange(3) + rng.gumbel(size=(x.size, 3))
        return np.array(["a", "b", "c"])[drawn.argmax(axis=1)]
    if name in _COUNTS:
        size, mean = np.exp(-2.0 * x), np.exp(x)
        return stats.nbinom.rvs(size, size / (size + mean), random_state=rng).astype(np.float64)
    if name in ("GaussianLS", "StudentTLSS", "TwoPieceNormalLSS"):
        return x + np.exp(x) * rng.normal(size=x.size)
    if name == "LogLogisticLSS":
        return np.exp(np.exp(x) * special.logit(rng.uniform(size=x.size)))
    y = np.exp(np.exp(x) * rng.normal(size=x.size))
    zeros = name in ("TweedieLSS", "Hurdle")
    return np.where(rng.uniform(size=x.size) < 0.2, 0.0, y) if zeros else y


def _far_bodies(name: str, options: dict, far: float = _FAR) -> tuple[SuperLSS, dict]:
    """``name``'s fit, its spread on ``x`` in [-1, 1], and its four bodies at 20 rows at ``far``.

    Every parameter but the first is on ``x``; Dirichlet's first concentration is.
    """
    family = _family(name, **options)
    names = [parameter.name for parameter in family.parameters]
    on_x = names[:1] if name == "DirichletLSS" else names[1:]
    predictors = [bind_predictor(family, p, *(["x"] if p in on_x else [])) for p in names]
    x = np.linspace(-1.0, 1.0, N_FIT)
    y = _spread_responses(name, x, np.random.default_rng(123))
    if name in _TABLES:
        held_y = np.full((20, 3), 1.0 / 3.0)
    else:
        inside = {"GaussianLS": 0.0, "StudentTLSS": 0.0, "TwoPieceNormalLSS": 0.0, "BetaLSS": 0.5}
        held_y = np.full(20, inside.get(name, 1.0))
    held = EvaluationDataset(
        name="validation", label="Validation", X=pd.DataFrame({"x": np.full(20, far)}), y=held_y
    )
    with warnings.catch_warnings():
        # A start or a stop on these few rows may warn; the checks are what is read here.
        warnings.simplefilter("ignore")
        lss = SuperLSS(family, *predictors).fit(pd.DataFrame({"x": x}), y)
        return lss, {
            report: check_body(report, lss, held, inputs=["x"]) for report in CHECK_REPORTS
        }


@pytest.mark.parametrize(
    ("name", "options", "far"),
    [pytest.param(name, {}, _FAR, id=name) for name in _family_names()]
    + [
        pytest.param(
            "GeneralizedGammaLSS", {"parametrisation": "location"}, _FAR, id="location-form"
        ),
        pytest.param("TweedieLSS", {}, -_FAR, id="TweedieLSS-left"),
    ],
)
def test_every_check_answers_or_says_why_far_past_the_fitted_rows(name, options, far):
    """Each family's spread on ``x``, fitted on x in [-1, 1] and checked at x = 10: each body
    answers, or is unavailable with a sentence. There some families refuse a law as past
    float64's range: a draw's quantile (Lomax), the fit's quantiles (log-logistic, the
    location-form generalized gamma) and the fit's variance (the mean-form generalized gamma).
    At x = -10 Tweedie's fitted law needs more series terms than the family's budget.
    Mutation checks: catching only the generalized gamma's two refusals in the simulation,
    Lomax and log-logistic raise; without the fitted law's catches in quantile calibration and
    in actual over expected's tables, log-logistic and the generalized gamma raise; with
    Tweedie's budget refusal outside the class, Tweedie raises."""
    lss, bodies = _far_bodies(name, options, far)
    offered = offered_checks(lss)
    for report, body in bodies.items():
        json.dumps(body, allow_nan=False)
        if not body["available"]:
            assert isinstance(body["reason"], str) and body["reason"], (name, report)
        else:
            assert report in offered, (name, report)


def test_the_far_row_sweep_needs_the_whole_class(monkeypatch):
    """The simulation catching only the generalized gamma's two refusals, as it did, lets
    Lomax's quantile past float64's range escape a draw at the sweep's far rows."""
    monkeypatch.setattr(
        checks, "_UNDRAWN_REFUSALS", (GeneralizedGammaMeanDomainError, GeneralizedGammaRangeError)
    )
    with pytest.raises(UnrepresentableLawError, match="finite quantile is unresolved"):
        _far_bodies("LomaxLSS", {})


def test_the_tweedie_budget_refusal_must_be_in_the_class(monkeypatch):
    """Tweedie's series budget refusal as a plain ``ValueError``, outside the class, escapes
    every check at x = -10, where the fitted law needs more terms than the budget."""
    monkeypatch.setattr(
        tweedie, "TweedieSeriesBudgetError", type("OutsideTheClass", (ValueError,), {})
    )
    with pytest.raises(ValueError, match="truncating the series") as refused:
        _far_bodies("TweedieLSS", {}, -_FAR)
    assert not isinstance(refused.value, UnrepresentableLawError)


def test_a_log_logistic_draw_past_float64s_range_keeps_the_known_level():
    """A log-logistic fit whose shape falls with ``x``, checked at x = 4: some posterior draws
    put a replicate's quantile past the largest float, which the family refuses with the
    ``ValueError`` it always raised, now an ``UnrepresentableLawError``. Q-Q, PIT and quantile
    calibration answer at the known level and say why. Mutation check: catching only the
    generalized gamma's two refusals, each of the three raises the family's refusal."""
    family = families.LogLogisticLSS()
    x = np.linspace(-1.0, 1.0, 200)
    y = np.exp(np.exp(x) * special.logit(np.random.default_rng(123).uniform(size=200)))
    lss = SuperLSS(family, family.scale(), family.shape("x")).fit(pd.DataFrame({"x": x}), y)
    held = EvaluationDataset(
        name="validation",
        label="Validation",
        X=pd.DataFrame({"x": np.full(20, 4.0)}),
        y=np.ones(20),
    )
    for report in ("check_qq", "check_pit", "check_calibration"):
        body = check_body(report, lss, held, inputs=["x"])
        json.dumps(body, allow_nan=False)
        assert (body["level_source"], body["n_draws"], body["level_note"]) == (
            "known",
            0,
            _UNSIMULATED_ROWS,
        ), report


def test_a_fitted_law_the_family_refuses_on_the_rows_is_a_reason(monkeypatch):
    """The family refusing the fitted law on a held-out split's rows, forced here: when it
    refuses the distribution function, Q-Q, PIT and quantile calibration, which read it, are
    unavailable and say why, and actual over expected, which reads it only to simulate, answers
    at the known level; when it refuses the Mean, actual over expected says it has none.
    Mutation checks: without the residuals' catch the first three raise; without the
    simulation's catch, and without the Mean's, actual over expected raises."""
    family = families.GammaLS()
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, N_FIT + N_HELD)})
    y = _responses("GammaLS", rng)
    lss = SuperLSS(family, family.mean("x"), family.scale()).fit(X.iloc[:N_FIT], y[:N_FIT])
    held = EvaluationDataset(
        name="validation", label="Validation", X=X.iloc[N_FIT:].reset_index(drop=True), y=y[N_FIT:]
    )

    def refusing(self, *args, **kwargs):
        raise UnrepresentableLawError("forced refusal")

    with monkeypatch.context() as patch:
        patch.setattr(type(family), "cdf", refusing)
        for report in ("check_qq", "check_pit", "check_calibration"):
            body = check_body(report, lss, held, inputs=["x"])
            assert body["reason"] == checks._UNREPRESENTED_LAW, report
        body = check_body("check_ae", lss, held, inputs=["x"])
        assert (body["level_source"], body["level_note"]) == ("known", _UNSIMULATED_ROWS)
    monkeypatch.setattr(type(family), "default_prediction", refusing)
    assert check_body("check_ae", lss, held, inputs=["x"])["reason"] == checks._NO_FINITE_MEAN


def test_a_mean_the_family_refuses_leaves_residuals_by_input_its_input_panels(monkeypatch):
    """A Mean past float64's range, which Lomax refuses at scale ``exp(709.5)`` and shape 1.1
    where its parameters and residuals are finite, forced here: residuals by input drops the
    predicted Mean's panel and keeps the input's bins and moments, as it reads them without the
    refusal (its band may move, as it is read over fewer cells). Mutation check: without the
    catch the refusal escapes the body."""
    family = families.GammaLS()
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, N_FIT + N_HELD)})
    y = _responses("GammaLS", rng)
    lss = SuperLSS(family, family.mean("x"), family.scale()).fit(X.iloc[:N_FIT], y[:N_FIT])
    held = EvaluationDataset(
        name="validation", label="Validation", X=X.iloc[N_FIT:].reset_index(drop=True), y=y[N_FIT:]
    )
    reads = check_body("check_residuals", lss, held, inputs=["x"])
    assert [panel["name"] for panel in reads["panels"]] == ["predicted Mean", "x"]

    def refusing(self, *args, **kwargs):
        raise UnrepresentableLawError("finite mean is unresolved in the numerical range")

    monkeypatch.setattr(type(family), "default_prediction", refusing)
    body = check_body("check_residuals", lss, held, inputs=["x"])
    assert body["available"]
    fields = ("name", "edges", "levels", "n", "mean", "sd", "skew")
    assert [{key: panel[key] for key in fields} for panel in body["panels"]] == [
        {key: reads["panels"][1][key] for key in fields}
    ]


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
        pytest.param(
            families.TweedieLSS,
            "cdf",
            [1.0, 1e-6, 1.5],
            ValueError,
            "truncating the series at 20000 terms",
            id="tweedie-series-budget",
        ),
    ],
)
def test_each_familys_law_refusal_is_one_class_and_keeps_its_own_type(
    make, read, theta, own, message
):
    """A built-in family's refusal of its law at parameters each in its own support, outside
    the joint domain, past float64's range or past its work budget, is an ``UnrepresentableLawError``, the one class
    the simulation catches, and keeps the type and message it had, which callers may catch."""
    family = make()
    rows = np.array([theta], dtype=np.float64)
    reads = {
        "quantile": lambda: family.quantile(np.array([0.99]), rows),
        "mean": lambda: family.default_prediction(rows),
        "variance": lambda: family.variance(rows),
        "cdf": lambda: family.cdf(np.array([1.0]), rows),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(own, match=message) as refused:
            reads[read]()
    assert isinstance(refused.value, UnrepresentableLawError)
