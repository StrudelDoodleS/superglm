"""An endpoint derivative reads a face fit's rows once, through the gradient pass's row pass.

The reference is the assembled form of the same derivative. Along the coefficient direction
``d`` row ``i``'s packed curvature moves by ``D_i``, so the log-determinant's drift term is
``tr(R^-1 B' (sum_i X_i' D_i X_i) B)``: the sum is one curvature assembly on the group routes,
and the family's certificate ``C_i`` on ``D_i`` is contracted with ``|X_i B R^-1 B' X_i'|``
from the dense rows.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm._frame import as_eager_frame
from superglm.distributional import GammaLS, GaussianLS, NegativeBinomialLS, Predictor
from superglm.distributional._row_design import bounded_predictor_matrices
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.layout import build_stacked_layout
from superglm.distributional.predictor import compile_predictors
from superglm.distributional.results.endpoint_evidence import ANALYTIC_DIRECTION_AUTHORITY
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.smoothing import derivatives, faces
from superglm.distributional.smoothing.authority import _optional_penalty_face
from superglm.distributional.smoothing.endpoint_direction import (
    FINITE_DIFFERENCE_AUTHORITY,
    analytic_curvature_direction,
    finite_difference_curvature_direction,
)
from superglm.distributional.smoothing.endpoint_laml import (
    EndpointLaplaceError,
    _selected_whitened_basis,
)
from superglm.distributional.smoothing.penalty_face import build_penalty_face
from superglm.distributional.solver import fit_dense_fixed_lambda
from superglm.distributional.solver.assembly import (
    assemble_grouped_geometry,
    dense_predictor_matrices,
)
from superglm.distributional.solver.binned_rows import binned_layout
from superglm.distributional.solver.packing import packed_pairs
from superglm.distributional.weights import UnsupportedLikelihoodContractError
from superglm.features import Numeric, Spline
from tests.test_distributional_endpoint_trial import _PLATEAU, _fit

from ._distributional_weights import resolved_prior

ROWS = 400


class _Differenced(GammaLS):
    """A gamma whose curvature directions are differenced."""

    predictor_curvature_directional_derivative = None  # type: ignore[assignment]


class _Certified(NegativeBinomialLS):
    """A negative binomial known to ``bound (|d_0| + 3 |d_1|)`` on every curvature channel."""

    bound = 1.0e-3

    def certified_predictor_curvature_directional_derivative(
        self, y, eta, eta_direction, links, plan
    ):
        values = self.predictor_curvature_directional_derivative(y, eta, eta_direction, links, plan)
        size = (np.abs(eta_direction) @ np.array([1.0, 3.0]))[..., None]
        return values, np.broadcast_to(self.bound * size, values.shape)

    def predictor_curvature_directional_derivative(self, y, eta, eta_direction, links, plan):
        values, _ = NegativeBinomialLS.certified_predictor_curvature_directional_derivative(
            self, y, eta, eta_direction, links, plan
        )
        return values


class _Unresolved(_Certified):
    bound = 1.0  # wider than the derivative


class _Together(_Certified):
    """One that refuses to move a row's predictors one at a time."""

    def certified_predictor_curvature_directional_derivative(
        self, y, eta, eta_direction, links, plan
    ):
        if not np.all(eta_direction):
            raise UnsupportedLikelihoodContractError("the predictors move together")
        return super().certified_predictor_curvature_directional_derivative(
            y, eta, eta_direction, links, plan
        )


FAMILIES = {
    "closed form": GaussianLS,
    "series": NegativeBinomialLS,
    "certified": _Certified,
    "together": _Together,
    "unresolved": _Unresolved,
    "differenced": _Differenced,
}


def _case(kind: str, layout: str, *, curved: bool = False):
    """A two-parameter book, its first predictor offset: smooths of ``x`` and ``z`` beside one
    of ``w``. ``x`` and ``w`` act linearly, or ``x`` as a sine where ``curved``."""
    family = FAMILIES[kind]()
    rng = np.random.default_rng(37)
    draw = (
        rng.uniform
        if layout == "rows"
        else lambda low, high, n: rng.choice(np.linspace(low, high, 21), n)
    )
    frame = pd.DataFrame({name: draw(-1.0, 1.0, ROWS) for name in ("x", "z", "w")})
    frame["d"] = rng.normal(size=ROWS)
    offset = rng.uniform(-0.5, 0.5, ROWS)
    effect = np.sin(np.pi * frame["x"]) if curved else 0.3 * frame["x"]
    signal = 0.4 + offset + effect + 0.6 * np.sin(np.pi * frame["z"])
    spread = np.exp(-0.5 + 0.2 * frame["w"])
    if isinstance(family, GaussianLS):
        y = signal + spread * rng.normal(size=ROWS)
    elif isinstance(family, GammaLS):
        y = rng.gamma(1.0 / spread**2, np.exp(signal) * spread**2)
    else:
        y = rng.poisson(np.exp(1.0 + signal) * rng.gamma(2.0, 0.5, ROWS))
    first, second = (parameter.name for parameter in family.parameters)
    features = {"x": Spline(kind="cr", n_knots=5), "z": Spline(kind="cr", n_knots=5)}
    if layout == "dense term":
        features["d"] = Numeric()
    weights = resolved_prior(np.ones(ROWS))
    stacked = build_stacked_layout(
        compile_predictors(
            as_eager_frame(frame),
            weights,
            family.parameters,
            (
                Predictor(first, features),
                Predictor(second, {"w": Spline(kind="cr", n_knots=4)}),
            ),
            offsets={first: offset},
            model_discrete=layout != "rows",
        )
    )
    assert binned_layout(stacked) is (layout != "rows")
    response = np.asarray(y, dtype=np.float64)
    plan = family.bind_likelihood(response, weights, COMPLETE_OBSERVATION)
    return SimpleNamespace(
        family=family,
        layout=stacked,
        y=response,
        plan=plan,
        x=stacked.penalty_names[0],
        w=stacked.penalty_names[-1],
    )


def _face_fit(case, names):
    lambdas = {name: 0.0 if name in names else 1.0 for name in case.layout.penalty_names}
    face = build_penalty_face(case.layout, names)
    fit = fit_dense_fixed_lambda(
        case.family,
        case.layout,
        case.y,
        case.plan,
        case.layout.penalty_matrix(lambdas),
        config=DenseSolverConfig(coefficient_curvature="observed"),
        coefficient_face=face,
    )
    assert fit.converged
    return lambdas, fit


def _derivative(case, lambdas, fit, component, memo=None):
    face = fit.coefficient_face
    others = tuple(name for name in face.component_names if name != component)
    return (memo or faces._EndpointDerivativeMemo()).derivative(
        case.family,
        case.layout,
        case.y,
        case.plan,
        lambdas=lambdas,
        component_name=component,
        finite_face=_optional_penalty_face(case.layout, others),
        endpoint_face=face,
        endpoint_fit=fit,
    )


def _assembled(case, fit, component):
    """The derivative with its drift term assembled and its certificate read from dense rows."""
    layout, face = case.layout, fit.coefficient_face
    others = tuple(name for name in face.component_names if name != component)
    selected = _selected_whitened_basis(
        layout,
        component_name=component,
        finite_face=_optional_penalty_face(layout, others),
        endpoint_face=face,
    )
    basis = face.null_basis
    inverse = fit.terminal_reduced_rank.pseudo_inverse()
    curvature = fit.terminal_penalized_curvature
    cross = basis.T @ curvature @ selected
    score = selected.T @ fit.terminal_score
    direction = selected @ score - basis @ (inverse @ (cross @ score))
    matrices = dense_predictor_matrices(layout)
    slices = [state.coefficient_slice for state in layout.predictors]
    eta_direction = np.column_stack(
        [matrix @ direction[block] for matrix, block in zip(matrices, slices, strict=True)]
    )
    links = tuple(state.link for state in layout.predictors)
    arguments = (case.family, case.y, fit.eta, eta_direction, links, case.plan)
    analytic = analytic_curvature_direction(*arguments)
    if analytic is None:
        numeric = finite_difference_curvature_direction(*arguments)
        analytic = numeric.values, numeric.certificate
    moved, certificate = analytic
    width = layout.n_coefficients
    assembled = assemble_grouped_geometry(
        layout,
        np.zeros_like(fit.eta),
        moved,
        penalty=np.zeros((width, width)),
        coefficients=np.zeros(width),
    ).data_curvature
    drifted = inverse @ basis.T @ assembled @ basis
    schur = selected.T @ curvature @ selected - cross.T @ inverse @ cross
    error = 0.0
    if certificate is not None:
        projector = basis @ inverse @ basis.T
        for channel, (left, right) in enumerate(packed_pairs(len(matrices))):
            leverage = np.einsum(
                "ij,jk,ik->i",
                matrices[left],
                projector[slices[left], slices[right]],
                matrices[right],
            )
            weight = 1.0 if left == right else 2.0
            error += 0.5 * weight * float(certificate[:, channel] @ np.abs(leverage))
    terms = -float(score @ score), float(np.trace(schur)), float(np.trace(drifted))
    magnitude = max(sum(map(abs, terms)), np.sum(np.abs(schur)), np.sum(np.abs(drifted)))
    operations = max(len(fit.eta), width)
    return SimpleNamespace(
        derivative=0.5 * sum(terms),
        drift=terms[2],
        error=error,
        rounding=65536.0 * operations * np.finfo(np.float64).eps * magnitude,
    )


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("names", ["x", "xw"], ids=["one component", "joint face"])
@pytest.mark.parametrize("layout", ["binned", "dense term", "rows"])
@pytest.mark.parametrize("kind", ["closed form", "series", "certified", "together", "differenced"])
def test_the_row_pass_gives_the_assembled_derivative(kind, layout, names) -> None:
    """Pins the endpoint derivative, its certified error, its authority and its decision at the
    assembled form's: for closed-form, series, certified and differenced families (and a
    certified one differentiated along the direction alone), with an
    offset, on binned rows (with and without a dense term) and on design rows, for one
    component and for each of two on a joint face, the other the face already on. The
    certificate is contracted with each row's ``|G_i|``, so rows of mixed sign cancel none of
    it, and the rounding allowance above it is no wider. Mutation checks: the off-diagonal
    channel weighted once, the unconstrained inverse's leverages, the certificate dropped,
    contracted with ``G_i``, or read for the other predictor, the allowance read from the sum
    of the absolute rows."""
    case = _case(kind, layout)
    lambdas, fit = _face_fit(case, tuple(getattr(case, name) for name in names))
    for component in fit.coefficient_face.component_names:
        got = _derivative(case, lambdas, fit, component)
        want = _assembled(case, fit, component)
        assert got.authority_identifier == (
            FINITE_DIFFERENCE_AUTHORITY if kind == "differenced" else ANALYTIC_DIRECTION_AUTHORITY
        )
        assert got.curvature_drift_term == pytest.approx(want.drift, rel=1e-9)
        assert got.derivative == pytest.approx(want.derivative, rel=1e-9)
        # The error along the predictors is no smaller than along their sum, and a stencil's is
        # the size of the rounding of what it differences.
        assert want.error <= got.numerical_error <= 1.01 * (want.error + want.rounding)
        assert got.decision == ("endpoint" if want.derivative > 0.0 else "finite")


@pytest.mark.pins_behaviour
def test_a_differenced_family_is_moved_along_the_direction_alone(monkeypatch) -> None:
    """Pins that a family without derivatives of its own is differenced along the component's
    direction: a predictor the direction leaves alone stays where the family may refuse to
    have it moved (a two-piece row on its join, a scale at its bound). Mutation check:
    differenced along each predictor, the rows' moves are not parallel."""
    case = _case("differenced", "binned")
    lambdas, fit = _face_fit(case, (case.x,))
    moves, evaluate = [], type(case.family).evaluate_natural

    def evaluating(self, y, theta, plan, derivative_order):
        moves.append(np.log(theta) - fit.eta)
        return evaluate(self, y, theta, plan, derivative_order=derivative_order)

    monkeypatch.setattr(type(case.family), "evaluate_natural", evaluating)
    _derivative(case, lambdas, fit, case.x)
    assert len(moves) == 4  # one five-point stencil, its centre not needed
    for move in moves[1:]:
        assert np.max(np.abs(moves[0][:, 0] * move[:, 1] - moves[0][:, 1] * move[:, 0])) < 1e-12


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("kind", "curved", "decision"),
    [
        ("closed form", False, "endpoint"),
        ("differenced", True, "finite"),
        ("unresolved", False, "unresolved"),
    ],
)
def test_the_decision_at_each_verdict(kind, curved, decision) -> None:
    """Pins the decision at a component infinity fits, one a finite parameter fits better, and
    one whose certified error spans zero, where a closed-form sibling's decision is
    ``"endpoint"``. Mutation check: with the certificate dropped the third is certified."""
    case = _case(kind, "binned", curved=curved)
    lambdas, fit = _face_fit(case, (case.x,))
    assert _derivative(case, lambdas, fit, case.x).decision == decision


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("fault", ["raises", "not finite", "negative certificate", "differences"])
def test_a_family_whose_directions_fail_refuses_the_endpoint(fault, monkeypatch) -> None:
    """Pins that a family's own directions failing, or a differenced family's rows failing,
    refuse the endpoint, where the gradient pass differences the first three; links they
    refuse are differenced. Mutation check: caught as the gradient pass catches them, the
    first three publish a differenced derivative."""
    case = _case("differenced" if fault == "differences" else "certified", "binned")
    lambdas, fit = _face_fit(case, (case.x,))
    family, named = type(case.family), "certified_predictor_curvature_directional_derivative"

    def failing(self, y, eta, eta_direction, links, plan):
        if fault == "raises":
            raise ValueError("scripted")
        values = np.zeros((*np.shape(eta_direction)[:-1], 3))
        bad = np.full_like(values, np.nan if fault == "not finite" else 0.0)
        return bad, np.full_like(values, -1.0 if fault == "negative certificate" else 0.0)

    def refusing(self, *args, **kwargs):
        raise UnsupportedLikelihoodContractError("scripted")

    def failing_rows(self, *args, **kwargs):
        raise ValueError("scripted")

    if fault == "differences":
        monkeypatch.setattr(family, "evaluate_natural", failing_rows)
    else:
        monkeypatch.setattr(family, named, refusing)
        derivative = _derivative(case, lambdas, fit, case.x)
        assert derivative.authority_identifier == FINITE_DIFFERENCE_AUTHORITY
        monkeypatch.setattr(family, named, failing)
    with pytest.raises(EndpointLaplaceError):
        _derivative(case, lambdas, fit, case.x)


def _row_passes(monkeypatch) -> list:
    """The fits whose rows an endpoint derivative reads through a pass of its own."""
    passes, read = [], faces._endpoint_rows

    def reading(*args, **kwargs):
        passes.append(kwargs["fit"])
        return read(*args, **kwargs)

    monkeypatch.setattr(faces, "_endpoint_rows", reading)
    return passes


def test_the_components_of_a_joint_face_share_one_pass_over_its_rows(monkeypatch) -> None:
    """A joint face's fit is read once, whatever the number of its components. Mutation check:
    with a pass to each component there are two."""
    passes = _row_passes(monkeypatch)
    case = _case("closed form", "binned")
    lambdas, fit = _face_fit(case, (case.x, case.w))
    attempt = faces._assess_joint_face_directions(
        case.family,
        case.layout,
        case.y,
        case.plan,
        lambdas=lambdas,
        component_names=(case.x, case.w),
        joint_face=fit.coefficient_face,
        finite_faces=tuple(
            (name, build_penalty_face(case.layout, (other,)))
            for name, other in ((case.x, case.w), (case.w, case.x))
        ),
        source_fit=fit,
        source_objective=1e6,  # whatever the face's objective, it is no higher
        solver_config=DenseSolverConfig(),
        efs_config=DistributionalEFSConfig(),
        chunk_size=None,
        phase_recorder=None,
    )
    assert [name for name, _ in attempt.direction.component_directions] == [case.x, case.w]
    assert passes == [attempt.assessment_fits[0]]


def test_the_recheck_after_a_finish_reads_the_rows_its_gradient_pass_left(monkeypatch) -> None:
    """A face promoted at a plateau is rechecked where the Newton finish from it stops, on the
    rows of the finish's terminal gradient pass. Mutation check: with those rows not handed
    over, the recheck makes a pass of its own."""
    passes, taken = _row_passes(monkeypatch), []
    evaluate = faces.evaluate_endpoint_laplace_derivative

    def evaluating(*args, **kwargs):
        taken.append(kwargs["endpoint_fit"])
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(faces, "evaluate_endpoint_laplace_derivative", evaluating)
    _model, smoothing = _fit("efs+finish", **_PLATEAU)

    (promotion,) = (row for row in smoothing.history if row.activated_face_components)
    revalidation = smoothing.history[-1]
    assert revalidation.revalidated_face_components == promotion.activated_face_components
    assert smoothing.history[-2].stage == "newton"
    assert passes == taken[:1] and len(taken) == 2 and taken[0] is not taken[1]


@pytest.mark.parametrize("kind", ["closed form", "certified", "differenced"])
def test_a_gradient_pass_leaves_the_rows_an_endpoint_derivative_reads(kind) -> None:
    """A gradient pass's held rows are, to the bit, an endpoint's own pass at that fit. A pass
    at another fit, or one that differenced the rows, leaves none: an endpoint refuses a
    family whose directions fail, and the gradient pass differences it."""
    case = _case(kind, "binned")
    lambdas, fit = _face_fit(case, (case.x,))
    workspace = derivatives.LamlDerivativeWorkspace()
    derivatives.laml_derivatives(
        case.family,
        case.layout,
        case.y,
        case.plan,
        lambdas=lambdas,
        fit=fit,
        dense_matrices=bounded_predictor_matrices(case.layout),
        want_hessian=False,
        reuse=workspace,
    )
    held = workspace.endpoint_rows(fit)
    assert workspace.endpoint_rows(replace(fit)) is None
    if kind == "differenced":
        assert held is None
        return
    own = derivatives._endpoint_rows(case.family, case.layout, case.y, case.plan, fit=fit)
    np.testing.assert_array_equal(held.leverage, own.leverage)
    assert (held.certificate is None) is (own.certificate is None) is (kind == "closed form")
    if own.certificate is not None:
        np.testing.assert_array_equal(held.certificate, own.certificate)
