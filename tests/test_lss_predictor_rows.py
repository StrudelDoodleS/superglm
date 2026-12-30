"""Compiled predictor rows of the families whose law has a natural row kernel.

``kernels._predictor_rows`` puts a block of rows through their links, the law's natural kernel
and the chain rule, for a fit's passes and its gradient pass. Each entry is held against the
family's own natural route: ``evaluate_natural`` through ``transform_natural_derivatives``, and
the curvature direction along each predictor. A row they decline is that route's to answer.
"""

from __future__ import annotations

import numpy as np
import pytest

from superglm._parallel import parallel_config
from superglm.distributional.families.box_cox_t import BoxCoxTLSS
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gamma_mixture import GammaMixtureLSS
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.families.gb2 import GB2LSS
from superglm.distributional.families.generalized_gamma import GeneralizedGammaLSS
from superglm.distributional.families.generalized_pareto import GeneralizedParetoLSS
from superglm.distributional.families.log_logistic import LogLogisticLSS
from superglm.distributional.families.log_normal import LogNormalLS
from superglm.distributional.families.lomax import LomaxLSS
from superglm.distributional.families.poisson import PoissonLS
from superglm.distributional.families.shash import SHASHLSS
from superglm.distributional.families.student_t import StudentTLSS
from superglm.distributional.families.two_piece import TwoPieceLogNormalLSS, TwoPieceNormalLSS
from superglm.distributional.families.zeros import ZINB, Hurdle
from superglm.distributional.family import COMPLETE_OBSERVATION, bounded_observation
from superglm.distributional.kernels import _predictor_rows
from superglm.distributional.observation import ResponseBounds
from superglm.distributional.smoothing import derivatives as derivatives_module
from superglm.distributional.solver.derivatives import transform_natural_derivatives
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
from superglm.links import IdentityLink, LogLink

FAMILIES = {
    "gaussian": GaussianLS(scale_floor=0.02),
    "gamma": GammaLS(),
    "log_normal": LogNormalLS(),
    "log_normal_location": LogNormalLS(parametrisation="location"),
    "generalized_pareto": GeneralizedParetoLSS(),
    "log_logistic": LogLogisticLSS(),
    "lomax": LomaxLSS(),
    "two_piece_normal": TwoPieceNormalLSS(),
    "two_piece_log_normal": TwoPieceLogNormalLSS(),
    "two_piece_log_normal_wide": TwoPieceLogNormalLSS(skew_bound=0.999),
    "two_piece_log_normal_location": TwoPieceLogNormalLSS(parametrisation="location"),
    "generalized_gamma": GeneralizedGammaLSS(),
    "generalized_gamma_location": GeneralizedGammaLSS(parametrisation="location"),
    "gb2": GB2LSS(),
    "gb2_location": GB2LSS(parametrisation="location"),
    "shash": SHASHLSS(),
    "gamma_mixture": GammaMixtureLSS(),
    "gamma_mixture_scales": GammaMixtureLSS(shared_scale=False),
    "student_t": StudentTLSS(),
    "box_cox_t": BoxCoxTLSS(),
    "box_cox_normal": BoxCoxTLSS(heavy_tails=False),
}
# A count law, and laws with a zero part, whose rows compose on their base law's.
ZEROS = {
    "poisson": PoissonLS(),
    "zero_inflated": ZINB(),
    "tied_zero_inflated": ZINB(tied=True),
    "hurdle": Hurdle(GammaLS()),
    "hurdle_count": Hurdle(PoissonLS(), "base"),
}
# The laws whose kernels carry third derivatives.
THIRD = (*list(FAMILIES)[:7], *list(FAMILIES)[-10:])
# More than one block, so a block's rows are read from its own place.
N = _predictor_rows.BLOCK_ROWS + 500


def _links(family):
    return tuple(spec.default_link for spec in family.parameters)


def _plan(family, y, weights=None, semantics="frequency", observation=COMPLETE_OBSERVATION):
    resolved = resolve_likelihood_weights(
        weights, n_observations=len(y), contract=WeightContract(semantics)
    )
    return family.bind_likelihood(y, resolved, observation)


def _book(name, seed=5):
    """Rows near a severity book's: ``(family, response, predictors, rng)``."""
    family, rng = (FAMILIES | ZEROS)[name], np.random.default_rng(seed)
    y = rng.gamma(3.0, 1.5, N)
    if name in ZEROS:
        y = y if name == "hurdle" else rng.poisson(1.5, N).astype(float)
        y[::3] = 0.0
    if name in ("gaussian", "two_piece_normal", "shash"):
        y = rng.normal(0.5, 1.5, N)
    elif name in ("generalized_pareto", "lomax"):
        y[::50] = 0.0  # inside these laws' support
    eta = rng.normal(0.3, 0.5, (N, len(family.parameters)))
    eta[:, 2:] = np.abs(eta[:, 2:])  # a generalized gamma mean exists at every such shape
    if name.startswith("gb2"):
        eta[:, (1, 3)] -= 2.0  # and a GB2 mean at such scales and tails
    return family, y, eta, rng


def _natural_rows(family, y, eta, plan):
    """Value, then the packed curvature and the scores down the rows of a pass's stack."""
    theta = np.column_stack([link.inverse(eta[:, k]) for k, link in enumerate(_links(family))])
    evaluated = family.evaluate_natural(y, theta, plan, derivative_order=2)
    assert evaluated.valid is None or np.all(evaluated.valid)
    chained = transform_natural_derivatives(evaluated, eta, _links(family))
    stack = np.vstack((chained.curvature_packed.T, chained.score_eta.T))
    return np.asarray(evaluated.optimizing_log_likelihood), stack


def _weights(semantics, rng):
    return rng.integers(1, 5, N).astype(float) if semantics == "frequency" else rng.random(N) + 0.1


@pytest.mark.parametrize(
    ("name", "semantics"),
    [(name, "frequency") for name in FAMILIES | ZEROS]
    + [("gaussian", "prior"), ("gamma", "prior")],
)
def test_the_rows_are_the_natural_rows_through_the_chain_rule(name, semantics):
    """Columns 5 to the end of a stack that starts at row 30, so rows 35 on. Mutation checks: a
    chain-rule term left out, a channel or a score with its sign kept, a weight, response or
    constant read from another row."""
    family, y, eta, rng = _book(name)
    weights = _weights(semantics, rng)
    plan = _plan(family, y, weights, semantics)
    rows = family.predictor_rows(y, plan, _links(family), False)
    parameters, channels = eta.shape[1], eta.shape[1] * (eta.shape[1] + 1) // 2
    stack = np.full((parameters + channels + 1, N - 30), np.nan)
    stack[:parameters] = eta[30:].T
    entry = stack.copy()
    value, reference = _natural_rows(family, y, eta, plan)
    expected = float(np.sum(value[35:]))
    completed, at_order_zero = rows.evaluate(30, 5, N - 30, stack, 0)
    assert completed and at_order_zero == pytest.approx(expected, rel=1e-13)
    np.testing.assert_array_equal(stack, entry)  # a likelihood pass writes nothing
    completed, total = rows.evaluate(30, 5, N - 30, stack, 2)
    assert completed and total == pytest.approx(at_order_zero, rel=1e-14)
    np.testing.assert_array_equal(stack[:, :5], entry[:, :5])
    np.testing.assert_array_equal(stack[-1], entry[-1])
    scale = np.abs(reference[:, 35:]) + np.max(np.abs(reference[:, 35:]), axis=0)
    assert np.max(np.abs(stack[:-1, 5:] - reference[:, 35:]) / scale) < 1e-11
    assert rows.carrier == pytest.approx(
        float(np.sum(plan.parameter_independent_carrier)), rel=1e-13
    )


@pytest.mark.parametrize(
    ("name", "semantics"),
    [(name, "frequency") for name in (*THIRD, *ZEROS)]
    + [("gaussian", "prior"), ("gamma", "prior")],
)
def test_a_gradient_pass_takes_the_compiled_third_rows(monkeypatch, name, semantics):
    """Blocks of 97 rows, at one worker and four: the natural route's derivative along every
    predictor, and the same bits at both. Mutation checks: a term of the third chain rule left
    out, an entry written to one of its places only, or the rows of another block."""
    monkeypatch.setattr(derivatives_module, "_THIRD_ROW_BLOCK", 97)
    family, y, eta, rng = _book(name)
    plan = _plan(family, y, _weights(semantics, rng), semantics)

    def first():
        return derivatives_module._analytic_first_derivative(
            family, y, eta, _links(family), plan, N, eta.shape[1]
        )

    assert family.predictor_third_rows(y, plan, _links(family)) is not None
    with parallel_config(n_jobs=1):
        one = first()
    with parallel_config(n_jobs=4):
        four = first()
    np.testing.assert_array_equal(one.stacked, four.stacked)
    monkeypatch.setattr(type(family), "predictor_third_rows", lambda *args: None)
    natural = np.stack([values for values, _ in first().axes])
    # One more, as a zero response's third derivatives can all be zero.
    scale = 1.0 + np.max(np.abs(natural), axis=(0, 2))[:, None]
    assert np.max(np.abs(one.stacked - natural) / scale) < 1e-10


@pytest.mark.parametrize(
    ("name", "parameter", "predictor"),
    [
        ("gaussian", 1, -60.0),  # a scale on its floor
        ("gaussian", 0, 1.0e80),
        ("gamma", 0, -800.0),
        ("gamma", 1, 150.0),
        ("log_normal", 0, np.nan),
        ("generalized_pareto", 1, -800.0),  # a shape on its wall
        ("lomax", 1, 800.0),
        ("log_logistic", 0, np.inf),
        ("two_piece_normal", 2, -np.inf),
        ("two_piece_log_normal", 1, -60.0),
        ("two_piece_log_normal_wide", 2, 8.0),  # a skew past the kernel's limit
        ("generalized_gamma", 2, -9.0),  # a mean that does not exist
    ],
)
def test_a_row_past_the_compiled_range_is_the_natural_routes(name, parameter, predictor):
    """One such row, in the second block, declines every pass that holds it and no other."""
    family, y, eta, _rng = _book(name)
    plan, links = _plan(family, y), _links(family)
    rows = family.predictor_rows(y, plan, links, False)
    eta[-5, parameter] = predictor
    stack = np.empty((9, N))
    for order in (0, 2):
        for stop, completed in ((N - 5, True), (N, False)):
            stack[: eta.shape[1]] = eta.T
            assert rows.evaluate(0, 0, stop, stack, order)[0] is completed
    if name in THIRD:
        third = family.predictor_third_rows(y, plan, links)
        channels = eta.shape[1] * (eta.shape[1] + 1) // 2
        blocks = third.blocks(eta, np.empty((eta.shape[1], N, channels)))
        assert blocks(0, N - 5) and not blocks(0, N)


@pytest.mark.parametrize("name", FAMILIES)
def test_other_links_weights_and_observations_keep_the_natural_route(name):
    """A link that is not the package's own, or leaves its parameter's support; a response past
    the compiled range; a truncated response. Mutation checks: each test of them left out."""

    class OwnLog(LogLink):
        pass

    family, y, _eta, _rng = _book(name)
    plan, links = _plan(family, y), _links(family)
    assert family.predictor_rows(y, plan, links, False) is not None
    assert hasattr(family, "predictor_third_rows") == (name in THIRD)
    real = name.startswith("generalized_gamma") or name == "box_cox_normal"
    others = [OwnLog()] if real else [OwnLog(), IdentityLink()]
    for last in others:  # those laws' last parameter is any number, which identity keeps
        assert family.predictor_rows(y, plan, (*links[:-1], last), False) is None
    for far in () if name.endswith("_location") else (1e-70, 1e70):  # those read its log
        edge = np.where(np.arange(N) == 7, far, np.abs(y) + 1.0)
        assert family.predictor_rows(edge, _plan(family, edge), links, False) is None
    if not family.capabilities.censored_response:
        return
    bounds = ResponseBounds.from_arrays(np.full(N, -np.inf), np.full(N, 1e4), np.zeros(N))
    plan = _plan(family, y, observation=bounded_observation(bounds))
    assert family.predictor_rows(y, plan, links, False) is None
    if name in THIRD:
        assert family.predictor_third_rows(y, plan, links) is None
