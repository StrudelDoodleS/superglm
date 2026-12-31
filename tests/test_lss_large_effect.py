"""A random effect of many levels is eliminated first in a SuperLSS fit's smoothing search.

Its block of the curvature is diagonal, so the search, its rounds and its Newton finish, keeps
the matrix as an arrow (``superglm.solvers._structured.arrow``) instead of a full array. The fit
must not change: the same rounds, steps, stop and answers, the same rank decisions on hard
matrices. It forms no full array: one that is read afterwards is formed then. The same factor's
effect in another parameter is eliminated with it, a small block for each level.
"""

import itertools
import math
import pickle
import threading
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm.distributional.fit_state as fit_state
import superglm.distributional.layout as stacked_layout
import superglm.distributional.results.solver as solver_results
import superglm.distributional.solver._joint_tables as joint_tables
import superglm.distributional.solver.certificate as certificate
import superglm.distributional.solver.chunks as chunks
import superglm.distributional.solver.curvature as curvature
import superglm.distributional.solver.solver as solver
import superglm.solvers.rank as rank
from superglm import (
    Constraint,
    GammaLS,
    NegativeBinomialLS,
    SuperLSS,
    TweedieLSS,
    cat,
    re,
    s,
    ti,
)
from superglm._frame import as_eager_frame
from superglm._group_matrix._group_matrix_algebra import PassFactors
from superglm._group_matrix._group_matrix_core import RandomEffectGroupMatrix
from superglm._row_arrays import is_frozen
from superglm.distributional._score import ScoreUnits
from superglm.distributional.layout import build_stacked_layout
from superglm.distributional.model import fit_dense_distributional
from superglm.distributional.posterior import (
    link_standard_errors,
    posterior_bounds,
    posterior_draws,
)
from superglm.distributional.prediction_design import DesignRows
from superglm.distributional.predictor import Predictor, compile_predictors
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.smoothing import (
    authority,
    counter_curvature,
    endpoint_laml,
    faces,
    initialization,
    loop,
    newton,
    objective,
    penalty_face,
    proposals,
)
from superglm.distributional.smoothing.derivatives import laml_derivatives, laml_pass_inputs
from superglm.distributional.smoothing.face_efs import projected_component_states
from superglm.distributional.smoothing.penalty_face import PenaltyFace, build_penalty_face
from superglm.distributional.smoothing.penalty_geometry import EndpointLaplaceError
from superglm.distributional.solver.assembly import GroupedGeometryAccumulator
from superglm.distributional.solver.binned_rows import BinnedRows
from superglm.distributional.terms import summary_table
from superglm.distributional.weights import WeightContract
from superglm.features import RandomEffect, Spline
from superglm.reml.efs_update import EFSComponentState, wood_fasiolo_update
from superglm.solvers._structured.arrow import (
    Arrow,
    ArrowBasis,
    ArrowInverse,
    ArrowProduct,
    ArrowRank,
    ArrowSum,
    _Factor,
    decompose_arrow,
    frobenius_norm,
    largest_column_norm,
    principal_block,
    proved_indefinite,
    raised,
    retained_form,
    row_counts,
    row_forms,
    row_maxima,
    square_trace,
    tied_entries,
)
from superglm.types import LambdaPolicy

from ._distributional_weights import resolved_prior
from .test_distributional_endpoint_laml import _UnitGaussian

LEVELS = 60
ROWS = 5000


@pytest.fixture(scope="module", autouse=True)
def _a_large_effect_has_sixty_levels():
    """Set the large-effect threshold of the size-limit criterion to ``LEVELS`` so a large size random effect uses the same criterion on dense and arrow matrices."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(counter_curvature, "_MOST_LEVELS", LEVELS)
        # Keep the shrunk large-effect fixture above the lower-basin coefficient limit.
        patched.setattr(initialization, "_SECOND_SEARCH_MAX_COEFFICIENTS", LEVELS)
        yield


def _book():
    rng = np.random.default_rng(11)
    x, g = rng.uniform(size=ROWS), rng.integers(LEVELS, size=ROWS)
    mean = np.exp(0.4 * np.sin(5 * x) + 0.35 * rng.normal(size=LEVELS)[g])
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
    names = [f"g{level:02d}" for level in g]
    region = [f"r{level % 3}" for level in g]
    noise = np.random.default_rng(5).uniform(size=ROWS)
    columns = {"x": x, "twin": x, "g": names, "h": names[::-1], "region": region, "noise": noise}
    columns["shuffled"] = np.random.default_rng(5).permutation(names)
    columns["again"] = names
    # Every level has the same claims, so neither parameter has anything of it.
    columns["even"] = np.array(names, dtype=object)
    columns["even"][np.argsort(y, kind="stable")] = [f"e{row % LEVELS:02d}" for row in range(ROWS)]
    return pd.DataFrame(columns), y


def _model(mean=None, theta=None, offset=None, **options):
    family = NegativeBinomialLS()
    mean = [s("x", k=8), re("g")] if mean is None else mean
    theta = [s("x", k=5)] if theta is None else theta
    return SuperLSS(
        family,
        family.mean(*mean, offset=offset),
        family.theta(*theta),
        **{"discrete": True, **options},
    )


def _fit(model=None, **options):
    frame, y = _book()
    model = _model() if model is None else model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y, **options)
    return model


def _same_predictions(left, right):
    frame, _y = _book()
    one, other = (model.predict_parameters(frame).to_numpy() for model in (left, right))
    np.testing.assert_allclose(one, other, rtol=1e-9)


def _both_ways(model=_model, **options):
    """One model fitted on full matrices and on an arrow, and the full arrays each fit formed."""
    fitted, formed = [], []
    for threshold in (LEVELS + 1, LEVELS):
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(chunks, "LARGE_EFFECT_LEVELS", threshold)
            patched.setattr(curvature, "_LANCZOS_WIDTH", LEVELS)
            handed = []
            hand_over = loop._SmoothingSearch._hand_over

            def counted(self, handed=handed):
                levels = self.reuse_session.levels
                handed.append((levels, Arrow.conversions, len(self.history)))
                hand_over(self)

            patched.setattr(loop._SmoothingSearch, "_hand_over", counted)
            before = Arrow.conversions
            fitted.append(_fit(model(), **options))
            formed.append((before, handed, Arrow.conversions))
    return fitted, formed


@pytest.fixture(scope="module", params=["the mean", "both parameters"])
def both(request):
    theta = [s("x", k=5), re("g")] if request.param == "both parameters" else None
    return _both_ways(lambda: _model(theta=theta))


def _effects(layout):
    """Each parameter's effect of the large factor."""
    terms = (layout.term_slices.get(name) for name in ("mean:g", "theta:g"))
    return tuple(filter(None, terms))


def _assert_the_same_search(full, arrow):
    """The same rows, whichever matrices the search kept."""
    a, b = full._model.smoothing, arrow._model.smoothing
    assert (a.converged, a.convergence_reason) == (b.converged, b.convergence_reason)
    for attribute in ("stage", "step_source", "accepted", "backtracks", "coefficient_fit_indices"):
        assert [getattr(row, attribute) for row in a.history] == [
            getattr(row, attribute) for row in b.history
        ]
    for one, other in zip(a.history, b.history, strict=True):
        assert dict(other.lambdas_after) == pytest.approx(dict(one.lambdas_after), rel=1e-8)
        if one.gradient is not None:
            assert dict(other.gradient) == pytest.approx(dict(one.gradient), rel=1e-6, abs=1e-9)
            assert dict(other.gradient_certificate) == pytest.approx(
                dict(one.gradient_certificate), rel=1e-6
            )
    assert b.objective == pytest.approx(a.objective, rel=1e-12)
    return a, b


# The fit.


def test_the_fit_is_the_one_full_matrices_give(both):
    full, arrow = both[0]
    left, right = (model._model.fit_state for model in (full, arrow))
    a, b = _assert_the_same_search(full, arrow)
    # The finish estimates the size's own coefficients too, so it takes more than two.
    assert a.converged and a.newton_iterations == b.newton_iterations > 2
    for attribute in ("iterations", "convergence_reason", "backtracking_steps"):
        assert [getattr(fit, attribute) for fit in a.coefficient_fits] == [
            getattr(fit, attribute) for fit in b.coefficient_fits
        ]
    _same_predictions(arrow, full)
    one, other = left.inference, right.inference
    np.testing.assert_allclose(
        np.sqrt(np.diag(other.covariance)), np.sqrt(np.diag(one.covariance)), rtol=1e-9
    )
    np.testing.assert_allclose(other.coefficient_edf, one.coefficient_edf, atol=1e-9)


def test_what_leaves_the_search_is_what_full_matrices_leave(both):
    """Kills publishing an arrow, its rank or its estimate of a condition number."""
    (full, arrow), _ = both
    left, right = (model._model.fit_state.solver_result for model in (full, arrow))
    for name in ("penalty", "terminal_data_curvature", "terminal_penalized_curvature"):
        value = getattr(right, name)
        assert type(value) is np.ndarray and is_frozen(value)
        np.testing.assert_allclose(value, getattr(left, name), rtol=1e-9, atol=1e-9)
    for fit in arrow._model.smoothing.coefficient_fits:
        assert type(fit.terminal_rank) is rank.RankDecomposition
    assert right.terminal_rank.method == left.terminal_rank.method
    telemetry = (left.terminal_curvature, right.terminal_curvature)
    assert [t.certified for t in telemetry] == [True, True]
    for name in ("condition_estimate", "minimum_eigenvalue", "rank"):
        one, other = (getattr(t, name) for t in telemetry)
        assert other == pytest.approx(one, rel=1e-9)


def test_a_fit_forms_no_full_array(both):
    """None in the rounds, the finish or the result, whatever their number.

    Kills a reader of the search or of its result that asks an arrow for an array, a finish on
    full matrices and a fit handed over twice.
    """
    (_full, arrow), ((_, kept, _), (before, handed, after)) = both
    smoothing = arrow._model.smoothing
    assert smoothing.newton_iterations > 0 and len(smoothing.history) > 4
    assert all(levels == () for levels, _formed, _rows in kept)
    ((levels, at_the_end, rows),) = handed
    assert levels == _effects(arrow._model.fit_state.layout) and rows == len(smoothing.history)
    assert before == at_the_end == after


class _OneParameter(_UnitGaussian):
    """A model of one parameter, which no public family has."""

    def to_config(self):
        return {"family": "UnitGaussian"}

    def fit_reml(self, frame, y, *, max_reml_iter):
        self._model = fit_dense_distributional(
            frame,
            y,
            family=_OneParameter(),
            predictors=[Predictor("mean", {"x": Spline(kind="cr", k=8), "g": RandomEffect()})],
            weight_contract=WeightContract("prior"),
            efs_config=DistributionalEFSConfig(max_iterations=max_reml_iter),
            discrete=True,
            chunk_size="auto",
        )


class _Amounts(SuperLSS):
    """A model of the claims' amounts."""

    def fit_reml(self, frame, y, **options):
        return super().fit_reml(frame, y * (0.5 + frame["noise"]), **options)


class _OneSpread(SuperLSS):
    """Count model whose size varies across twelve groups, with overdispersion in the first group only."""

    def fit_reml(self, frame, y, **options):
        rng = np.random.default_rng(2)
        group = rng.integers(12, size=ROWS)
        plain = rng.poisson(np.exp(0.4 * np.sin(5 * frame["x"].to_numpy())))
        frame = frame.assign(region=[f"r{level}" for level in group])
        return super().fit_reml(frame, np.where(group == 0, y, plain), **options)


class _NoClaims(SuperLSS):
    """Count model with a 40-row region of zero counts whose column drops out of the mean curvature."""

    def fit_reml(self, frame, y, **options):
        region = np.where(frame["region"] == "r0", "r0", "r1").astype(object)
        region[np.flatnonzero(y == 0.0)[:40]] = "r2"
        return super().fit_reml(frame.assign(region=region), y, **options)


def _placed(case):
    curve, effect = s("x", k=8), re("g")
    if case == "no claims":
        family = NegativeBinomialLS()
        mean = family.mean(curve, effect, cat("region", base="r0"))
        return _NoClaims(family, mean, family.theta(s("x", k=5)), discrete=True)
    if case == "one parameter":
        return _OneParameter()
    if case == "three parameters":
        family = TweedieLSS()
        return SuperLSS(family, family.mu(curve, effect), family.phi(), family.p(), discrete=True)
    if case == "two of three":
        family = TweedieLSS()
        return _Amounts(
            family, family.mu(curve, effect), family.phi(effect), family.p(), discrete=True
        )
    if case == "one spread":
        family = NegativeBinomialLS()
        return _OneSpread(
            family, family.mean(curve, effect), family.theta(re("region")), discrete=True
        )
    if case == "surface":
        return _model(mean=[curve, s("noise", k=5), effect, ti("x", "noise", n_knots=(2, 2))])
    means = {"first": [effect, curve], "second parameter": [curve], "two": [curve, effect, re("h")]}
    return _model(
        mean=means.get(case, [curve, effect]),
        theta=[s("x", k=5), effect] if case == "second parameter" else None,
    )


@pytest.mark.parametrize(
    "case",
    ["one parameter", "first", "last", "second parameter", "three parameters",
     "two of three", "surface", "two", "one spread", "no claims"],
)  # fmt: skip
def test_a_fit_is_read_as_full_matrices_are(case):
    """A user fitting a model with a large random effect would get wrong or negative EDF, mismatched standard errors or term tests, or a fallback to dense matrices if the arrow route diverged from full arrays.

    Covers one- to three-parameter layouts, tensor interactions, two large random effects, a
    grouped size with Poisson groups alongside a large mean effect, and an all-zero factor level on
    the border.
    """
    models, (_, (before, _handed, after)) = _both_ways(lambda: _placed(case), max_reml_iter=4)
    _assert_the_same_search(*models)
    full, arrow = (model._model for model in models)
    left, right = full.inference, arrow.inference
    assert isinstance(vars(right)["covariance"], ArrowInverse)
    np.testing.assert_allclose(right.coefficient_edf, left.coefficient_edf, atol=1e-9)
    assert dict(right.term_edf) == pytest.approx(dict(left.term_edf), abs=1e-9)
    assert min(right.term_edf.values()) > -1e-9
    frame, _y = _book()
    one, other = (link_standard_errors(fitted, frame[:300]) for fitted in (full, arrow))
    np.testing.assert_allclose(other, one, rtol=1e-9)
    one, other = (summary_table(fitted, frame) for fitted in (full, arrow))
    numbers = one.select_dtypes("number").columns
    np.testing.assert_allclose(other[numbers], one[numbers], rtol=1e-6, atol=1e-9)
    assert Arrow.conversions == after == before
    for name in ("covariance", "influence"):
        value = getattr(right, name)
        assert type(value) is np.ndarray and is_frozen(value)
        np.testing.assert_allclose(value, getattr(left, name), rtol=1e-7, atol=1e-9)
        assert getattr(right, name) is value
    assert arrow.covariance is arrow.fitted_result.covariance is right.covariance
    drawn = posterior_draws(arrow, 3).coefficients
    assert Arrow.conversions == before + 2
    assert np.all(
        np.abs(drawn - arrow.prediction_coefficients) <= 6.0 * np.sqrt(np.diag(left.covariance))
    )


def test_a_fit_corrected_for_its_smoothing_is_read_as_full_matrices_are(both):
    """Kills a correction that forms the full covariance, and one the arrow leaves out."""
    full, arrow = (model._model for model in both[0])
    frame, _y = _book()
    before = Arrow.conversions
    one, other = (
        link_standard_errors(fitted, frame[:300], covariance="corrected")
        for fitted in (full, arrow)
    )
    np.testing.assert_allclose(other, one, rtol=1e-7)
    assert np.all(np.max(other / link_standard_errors(arrow, frame[:300]), axis=0) > 1.001)
    drawn = posterior_draws(arrow, 3, covariance="corrected")
    assert drawn.covariance_kind == "corrected"
    bounds = [
        posterior_bounds(fitted, frame[:50], "mean", draws=replace(
            posterior_draws(fitted, 3), coefficients=drawn.coefficients
        ))
        for fitted in (full, arrow)
    ]  # fmt: skip
    pd.testing.assert_frame_equal(*bounds, rtol=1e-9)
    assert Arrow.conversions == before


def test_two_threads_form_an_array_once(both, monkeypatch):
    """Kills a first read that does not wait for another thread's."""
    _, arrow = both[0]
    fitted = pickle.loads(pickle.dumps(arrow))
    entered, proceed, read = threading.Event(), threading.Event(), []
    original = ArrowInverse.toarray

    def slowly(self):
        entered.set()
        proceed.wait(5)
        return original(self)

    monkeypatch.setattr(ArrowInverse, "toarray", slowly)
    threads = [threading.Thread(target=lambda: read.append(fitted.covariance_)) for _ in range(2)]
    before = Arrow.conversions
    threads[0].start()
    entered.wait(5)
    threads[1].start()
    threads[1].join(0.2)
    proceed.set()
    for thread in threads:
        thread.join()
    assert read[0] is read[1] and Arrow.conversions == before + 1


def test_a_saved_fit_holds_its_arrow(both):
    """Saved before an array is read and after. Kills an array in a pickle, or formed for one."""
    _, arrow = both[0]
    fresh = pickle.loads(pickle.dumps(arrow))
    before = Arrow.conversions
    unread = pickle.dumps(fresh)
    result = fresh._model.result
    arrays = [fresh.covariance_, result.penalty, result.terminal_penalized_curvature]
    read = pickle.dumps(fresh)
    assert Arrow.conversions == before + len(arrays)
    assert abs(len(read) - len(unread)) < arrays[0].nbytes // 10
    frame, _y = _book()
    for blob in (unread, read):
        restored = pickle.loads(blob)
        one, other = (model.predict_link(frame[:50], se_fit=True)[1] for model in (arrow, restored))
        np.testing.assert_array_equal(one, other)
        np.testing.assert_array_equal(restored.covariance_, arrow.covariance_)
        assert restored.summary(X_train=frame).equals(arrow.summary(X_train=frame))


def test_a_start_is_the_one_full_matrices_give(monkeypatch):
    """From two blocks of rows. Kills solving a predictor for another's target or without its
    penalty, and a block of rows left out."""
    monkeypatch.setattr(joint_tables, "TABLE_BLOCK_ROWS", joint_tables.MORSEL_ROWS)
    assert joint_tables.MORSEL_ROWS < ROWS
    starts = []
    original = initialization._initial_coefficients

    def kept(context):
        before = Arrow.conversions
        found = original(context)
        if len(found) > LEVELS:
            starts.append((type(context.penalty), found))
            assert Arrow.conversions == before
        return found

    monkeypatch.setattr(initialization, "_initial_coefficients", kept)
    for threshold in (LEVELS + 1, LEVELS):
        monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", threshold)
        _fit(_model(offset="twin"), max_reml_iter=1)
    (full, one), (arrow, other) = starts
    assert full is np.ndarray and arrow is Arrow
    assert np.abs(one[:9]).max() > 0.1 and np.abs(one[9 : 9 + LEVELS]).max() > 1e-3
    np.testing.assert_allclose(other, one, rtol=1e-9, atol=1e-12)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_calibrated_start_is_the_one_full_matrices_give(monkeypatch):
    """A Gamma mean's effect starts at its best informed level. Kills another of its levels'
    numbers, and forming the levels' Gram for it."""
    frame, y = _book()
    starts, formed = [], []
    original = RandomEffectGroupMatrix.gram
    monkeypatch.setattr(
        RandomEffectGroupMatrix, "gram", lambda *args: formed.append(1) or original(*args)
    )
    for threshold in (LEVELS + 1, LEVELS):
        monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", threshold)
        formed.clear()
        family = GammaLS()
        model = SuperLSS(family, family.mean(s("x", k=8), re("g")), family.scale(), discrete=True)
        model.fit_reml(frame, y + 0.5, max_reml_iter=1)
        starts.append(dict(model._model.smoothing.history[0].lambdas_before))
    assert not formed
    assert 1.0 < starts[0]["mean:g#wiggle"] < 1e4
    assert starts[1] == pytest.approx(starts[0], rel=1e-9)


def test_an_aliased_column_is_decided_as_on_full_matrices(monkeypatch):
    """A column twice beside the effect: the arrow has no rank, and the dense rule drops one.

    Kills a fit that keeps an arrow beside the full matrix's rank.
    """
    fits, handed = [], []
    hand_over = loop._SmoothingSearch._hand_over

    def seen(self):
        if self.reuse_session.levels:
            handed.append(self.state.fit)
        hand_over(self)

    monkeypatch.setattr(loop._SmoothingSearch, "_hand_over", seen)
    for threshold in (LEVELS + 1, LEVELS):
        monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", threshold)
        fits.append(_fit(_model(mean=["x", "twin", re("g")], theta=[])))
    full, arrow = (model._model.fit_state for model in fits)
    assert full.solver_result.terminal_rank.rank == len(full.solver_result.coefficients) - 1
    for name in ("rank", "method"):
        assert getattr(arrow.solver_result.terminal_rank, name) == getattr(
            full.solver_result.terminal_rank, name
        )
    (last,) = handed
    for name in ("penalty", "terminal_data_curvature", "terminal_penalized_curvature"):
        assert type(getattr(last, name)) is np.ndarray
    np.testing.assert_allclose(
        arrow.solver_result.coefficients, full.solver_result.coefficients, rtol=1e-9, atol=1e-9
    )
    _same_predictions(*fits)


# The finish.


def _handed_to_the_finish(monkeypatch, model):
    """A search on an arrow, at the arguments of its finish."""
    caught = {}

    def stopped(*args, **kwargs):
        caught.update(kwargs, args=args)
        raise InterruptedError

    monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", LEVELS)
    monkeypatch.setattr(loop, "run_newton_endgame", stopped)
    with pytest.raises(InterruptedError):
        _fit(model)
    return caught


@pytest.mark.parametrize("theta", [["noise"], ["noise", re("g")]])
@pytest.mark.parametrize(("case", "formed"), [("gradient", 0), ("rows", 1), ("hessian", 0)])
def test_a_finish_differentiates_as_on_full_matrices(case, formed, theta, monkeypatch):
    """The gradient, its certificate and the step's Hessian, beside a straight line's columns.

    The rows read the inverse where the tables decline them, which forms it once. Kills a trace, a
    leverage or the mode's response that leaves out the strip, the levels' variances or the block
    between two levels or two effects, and an exact Hessian that multiplies the inverse out.
    """
    caught = _handed_to_the_finish(
        monkeypatch, _model(mean=[s("x", k=8), "noise", re("g")], theta=[s("x", k=5), *theta])
    )
    if case == "rows":
        monkeypatch.setattr(BinnedRows, "leverage_jobs", lambda *_args: None)
    (family, layout, y, plan), state = caught["args"], caught["state"]
    assert isinstance(state.fit.terminal_rank, ArrowRank)
    matrices = ("penalty", "terminal_data_curvature", "terminal_penalized_curvature")
    full = replace(
        state.fit,
        terminal_rank=state.fit.terminal_rank.full,
        **{name: np.asarray(getattr(state.fit, name)) for name in matrices},
    )
    before, passes = Arrow.conversions, []
    inputs = [laml_pass_inputs(layout, state.lambdas, fit) for fit in (state.fit, full)]
    for fit, read in zip((state.fit, full), inputs, strict=True):
        matrices = newton._derivative_matrices(layout, fit, caught["reuse_session"], None)
        passes.append(
            laml_derivatives(
                family, layout, y, plan, lambdas=state.lambdas, fit=fit, dense_matrices=matrices,
                want_hessian=case == "hessian", inputs=read,
            )
        )  # fmt: skip
    assert Arrow.conversions - before == formed
    (effect,) = [part for part in inputs[0].components if part.name == "mean:g#wiggle"]
    assert "penalty" not in vars(effect)  # an identity of levels by levels
    found, expected = passes
    for name in ("gradient", "gradient_certificate", "penalty_hessian"):
        np.testing.assert_allclose(getattr(found, name), getattr(expected, name), rtol=1e-9)
    if case == "hessian":
        np.testing.assert_allclose(found.hessian, expected.hessian, rtol=1e-9)
        # A norm in it is a bound within a part in a thousand.
        np.testing.assert_allclose(
            found.hessian_certificate, expected.hessian_certificate, rtol=2e-3
        )
        assert np.all(found.hessian_certificate >= expected.hessian_certificate * (1.0 - 1e-9))


@pytest.mark.parametrize("share", [0.98, 1.02])
def test_a_step_is_admitted_as_on_full_matrices(share):
    """On either side of the penalty whose half the data cancel in a direction of the levels.

    Kills a test that reads the levels' diagonal alone, which each side passes.
    """
    matrix = _arrow()
    full = matrix.toarray()
    (levels,) = matrix.levels
    inverse = np.linalg.inv(full)[levels, levels]
    penalty = np.zeros(len(full))
    penalty[levels] = share * 2.0 / np.linalg.eigvalsh(inverse)[-1]
    answers = []
    for kept, found in ((matrix, decompose_arrow(matrix)), (full, rank.decompose_gram(full))):
        fit = SimpleNamespace(
            coefficient_face=None,
            terminal_rank=found,
            terminal_penalized_curvature=kept,
            terminal_data_curvature=raised(kept, -penalty),
        )
        answers.append(newton._admits_penalty_hessian(fit))
    assert (2.0 * matrix.d[0, :, 0] - penalty[levels]).min() > 0.0
    assert answers == [share < 1.0] * 2


@pytest.mark.pins_behaviour
def test_a_stalled_finish_leaves_the_search_on_its_arrow(monkeypatch):
    """An early finish that stalls on both Hessians, the rounds after it and a second finish.

    Kills full matrices kept, or formed, once a finish is rewound, or for the exact Hessian.
    Pins that the search stays on its structured arrow through the stalls while finishing the
    held size.
    """
    real, finishes = loop.run_newton_endgame, []

    def stalling():
        runs = []

        def finish(*args, **kwargs):
            outcome = real(*args, **kwargs)
            runs.append(outcome.newton_iterations)
            return replace(outcome, kind="gradient_unresolved") if len(runs) <= 2 else outcome

        monkeypatch.setattr(loop, "run_newton_endgame", finish)
        finishes.append(runs)
        return _model()

    (full, arrow), (_, (before, handed, after)) = _both_ways(stalling)
    _a, b = _assert_the_same_search(full, arrow)
    # Two stalled finishes plus those that also step the held size to its estimate.
    assert len(finishes[1]) > 2 and min(finishes[1]) > 0 and finishes[0] == finishes[1]
    ((levels, at_the_end, rows),) = handed
    assert levels and rows == len(b.history)
    assert at_the_end == after == before


def test_a_plain_search_s_slope_reads_the_arrow(monkeypatch):
    """Where no finish is asked for. Kills full matrices formed before the slope is measured."""
    slopes = []
    original = loop.fellner_schall_stop_slope

    def seen(*args, **kwargs):
        slopes.append((Arrow.conversions, original(*args, **kwargs)))
        return slopes[-1][1]

    monkeypatch.setattr(loop, "fellner_schall_stop_slope", seen)
    (full, arrow), (_, (before, _handed, after)) = _both_ways(outer="efs")
    _assert_the_same_search(full, arrow)
    (_, one), (formed, other) = slopes
    assert formed == after == before
    assert other.gradient == pytest.approx(dict(one.gradient), rel=1e-6)
    assert other.certificate == pytest.approx(dict(one.certificate), rel=1e-6)


# Terms that vanish.


def _vanishing(case):
    theta = [s("x", k=5), s("noise", k=6)] if "theta" in case else None
    region = [re("region")] if "region" in case else []
    effect = re("even" if "both" in case else "shuffled" if "effect" in case else "g")
    if "of two effects" in case:
        theta = [s("x", k=5), effect]
    return _model(mean=[s("x", k=8), effect, *region], theta=theta)


@pytest.mark.parametrize(
    ("case", "vanished"),
    [
        ("region", ["mean:region"]),
        ("theta", ["theta:noise"]),
        ("region and theta", ["mean:region", "theta:noise"]),
        ("effect", ["mean:shuffled"]),
        ("effect and theta", ["mean:shuffled", "theta:noise"]),
        ("one of two effects", ["mean:shuffled"]),
        ("both of two effects", ["mean:even", "theta:even"]),
    ],
)
def test_a_vanished_term_leaves_the_fit_on_its_arrow(case, vanished, monkeypatch):
    """A factor of few levels or of many that explains nothing, in a parameter or in two, a curve
    of noise, or two of them.

    Kills a face that keeps full matrices or a level it should not, a fit on one handed over,
    and a reader of its result that forms an array.
    """
    widths, bases = [], penalty_face._null_space_and_range

    def seen(constraint, expected_rank):
        widths.append(len(constraint))
        return bases(constraint, expected_rank)

    monkeypatch.setattr(penalty_face, "_null_space_and_range", seen)
    models, (_, (before, handed, after)) = _both_ways(lambda: _vanishing(case))
    full, arrow = models
    a, b = _assert_the_same_search(full, arrow)
    half = len(widths) // 2  # each fit asks for the same faces
    assert min(widths[:half]) > LEVELS > max(widths[half:])
    face = b.terminal_fit.coefficient_face
    assert face.component_names == tuple(f"{name}#wiggle" for name in vanished)
    for event in ("endpoint_components", "activated_face_components", "refused_face_components"):
        assert [getattr(row, event) for row in a.history] == [
            getattr(row, event) for row in b.history
        ]
    assert tuple(b.terminal_endpoint_directions) == face.component_names
    for name, direction in a.terminal_endpoint_directions.items():
        other = b.terminal_endpoint_directions[name]
        assert other.decision == direction.decision
        assert other.analytic_derivative == pytest.approx(direction.analytic_derivative, rel=1e-6)
        assert other.numerical_error == pytest.approx(direction.numerical_error, rel=1e-6)
    ((levels, at_the_end, rows),) = handed
    assert levels and rows == len(b.history)
    assert before == at_the_end == after
    frame, _y = _book()
    left, right = full._model.inference, arrow._model.inference
    np.testing.assert_allclose(right.coefficient_edf, left.coefficient_edf, atol=1e-8)
    one, other = (link_standard_errors(model._model, frame[:300]) for model in models)
    np.testing.assert_allclose(other, one, rtol=1e-8)
    one, other = (model.summary(X_train=frame) for model in models)
    numbers = one.select_dtypes("number").columns
    np.testing.assert_allclose(other[numbers], one[numbers], rtol=1e-6, atol=1e-8)
    moves = posterior_draws(arrow._model, 3).coefficients - b.terminal_fit.coefficients
    for move in moves:
        np.testing.assert_allclose(face.project(move), move, atol=1e-12)
    assert Arrow.conversions == after
    _same_predictions(arrow, full)
    held = [[type(fit.penalty) for fit in smoothing.coefficient_fits] for smoothing in (a, b)]
    assert held[0] == held[1]
    np.testing.assert_allclose(right.covariance, left.covariance, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(right.influence, left.influence, atol=1e-7)
    one, other = (model._model.fit_state.solver_result for model in models)
    conditions = [result.terminal_curvature.condition_estimate for result in (one, other)]
    assert conditions[1] == pytest.approx(conditions[0], rel=1e-9)
    np.testing.assert_allclose(
        other.coefficient_face.projector, one.coefficient_face.projector, atol=1e-11
    )
    for name in ("terminal_rank", "terminal_reduced_rank"):
        ranks = [getattr(result, name) for result in (one, other)]
        assert all(type(found) is rank.RankDecomposition for found in ranks)
        assert ranks[0].rank == ranks[1].rank
        assert ranks[1].log_pdet == pytest.approx(ranks[0].log_pdet, rel=1e-10)


@pytest.mark.parametrize("case", ["theta", "effect"])
def test_a_refused_face_leaves_the_fit_on_its_arrow(case, monkeypatch):
    """An assessor that cannot support the face. Kills full matrices kept after a refusal."""

    def unavailable(*_args, **_kwargs):
        raise EndpointLaplaceError("scripted: no endpoint derivative")

    monkeypatch.setattr(faces, "evaluate_endpoint_laplace_derivative", unavailable)
    (full, arrow), (_, (before, _handed, after)) = _both_ways(lambda: _vanishing(case))
    _a, b = _assert_the_same_search(full, arrow)
    assert any(row.refused_face_components for row in b.history)
    assert before == after


def test_a_fit_on_a_face_answers_by_its_blocks(monkeypatch):
    """What admits an endpoint's polished fit, what its objective may err by and what a family's
    limits ask. Kills a reading in full."""
    handed = []
    hand_over = loop._SmoothingSearch._hand_over

    def seen(self):
        handed.append(self.state.fit)
        hand_over(self)

    monkeypatch.setattr(loop._SmoothingSearch, "_hand_over", seen)
    _both_ways(lambda: _vanishing("theta"))
    full, arrow = handed
    before = Arrow.conversions
    assert authority._endpoint_polish_provenance_matches(
        arrow, arrow, config=arrow.config, face=arrow.coefficient_face
    )
    one, other = (
        authority._endpoint_objective_accumulation_bound(fit, fit) for fit in (full, arrow)
    )
    assert other == pytest.approx(one, rel=1e-9, abs=0.0)
    one, other = (objective.laplace_objective_rounding(fit) for fit in (full, arrow))
    assert other == pytest.approx(one, rel=1e-9, abs=0.0)
    assert fit_state._block_coefficients_estimable(arrow, slice(0, 3))
    assert Arrow.conversions == before


# The choice.

SHAPED = [s("x", k=8, constraint=Constraint.fit.increasing), re("g")]


@pytest.mark.parametrize(
    "case",
    ["chosen", "fewer", "two", "both parameters", "another factor", "a copy", "unbinned",
     "shape rule", "tables", "fisher", "history", "other penalty", "many levels"],
)  # fmt: skip
def test_the_layout_decides_which_matrices_a_search_keeps(case, monkeypatch):
    """The largest factor's effect in each parameter. Kills another's, a second in one parameter,
    and an arrow for any layout or fit that the choice leaves to full matrices."""
    threshold = {"fewer": LEVELS + 1, "two": 3}.get(case, LEVELS)
    monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", threshold)
    chosen = []
    original = loop.large_effect

    def choosing(layout, *args, **options):
        if case == "fisher":
            options["solver_config"] = DenseSolverConfig(coefficient_curvature="fisher")
        if case == "unbinned":
            options["chunk_size"] = None
        if case == "other penalty":
            penalties = tuple(replace(part, penalty_kind="dense") for part in layout.penalties)
            layout = replace(layout, penalties=penalties)
        chosen.append((original(layout, *args, **options), _effects(layout)))
        raise InterruptedError

    monkeypatch.setattr(loop, "large_effect", choosing)
    model = {
        "two": lambda: _model(mean=[s("x", k=8), re("region"), re("g")]),
        "both parameters": lambda: _model(theta=[re("g")]),
        "another factor": lambda: _model(theta=[re("h")]),
        "a copy": lambda: _model(mean=[s("x", k=8), re("g"), re("again")]),
        "shape rule": lambda: _model(mean=SHAPED),
    }.get(case, _model)()
    if case == "tables":
        monkeypatch.setattr(chunks, "AUTO_CONTRACTION_MEMORY_BYTES", 2**10)
    if case == "many levels":  # by the bins of a spline more cells than a table may have
        monkeypatch.setattr(joint_tables, "_WIDE_LEVELS", LEVELS, raising=False)
        monkeypatch.setattr(joint_tables, "_MAX_DISC_DISC_HIST_CELLS", 100 * LEVELS)
    with pytest.raises(InterruptedError):
        _fit(model, **({"retain_history_rows": True} if case == "history" else {}))
    (levels, effects) = chosen[0]
    arrows = ("chosen", "two", "both parameters", "another factor", "a copy", "many levels")
    assert levels == (effects if case in arrows else ())


def test_a_random_effect_alone_keeps_full_matrices(monkeypatch):
    """No other coefficient leaves the levels without a border. Kills an arrow for it."""
    monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", LEVELS)
    frame, y = _book()
    parameters = _UnitGaussian().parameters
    for intercept, chosen in ((False, ()), (True, (slice(1, LEVELS + 1),))):
        predictor = Predictor("mean", {"g": RandomEffect()}, intercept=intercept)
        layout = build_stacked_layout(
            compile_predictors(
                as_eager_frame(frame),
                resolved_prior(np.ones(len(y))),
                parameters,
                [predictor],
                model_discrete=True,
            )
        )
        levels = chunks.large_effect(
            layout,
            PassFactors(),
            chunk_size="auto",
            solver_config=DenseSolverConfig(),
            keeps_history=False,
        )
        assert levels == chosen


@pytest.mark.parametrize("intercept", [True, False])
def test_a_face_keeps_an_arrow_s_blocks_while_it_leaves_a_border(intercept, monkeypatch):
    """With another factor's effect at zero the levels are free, and without an intercept alone.

    Kills an arrow without a border, which has no Cholesky, and the levels' identity formed.
    """
    formed, dense_matrix = [], penalty_face.penalty_component_dense_matrix

    def seen(component):
        formed.append(component.name)
        return dense_matrix(component)

    monkeypatch.setattr(penalty_face, "penalty_component_dense_matrix", seen)
    frame, y = _book()
    terms = {"g": RandomEffect(), "region": RandomEffect()}
    layout = build_stacked_layout(
        compile_predictors(
            as_eager_frame(frame),
            resolved_prior(np.ones(len(y))),
            _UnitGaussian().parameters,
            [Predictor("mean", terms, intercept=intercept)],
            model_discrete=True,
        )
    )
    levels = layout.term_slices["mean:g"]
    face = build_penalty_face(layout, ("mean:region#wiggle",), (levels,))
    assert isinstance(vars(face)["null_basis"], ArrowBasis) == intercept
    assert face.reduced_width == LEVELS + intercept
    (state,) = projected_component_states(
        layout=layout, lambdas=dict.fromkeys(layout.penalty_names, 1.0), face=face
    )
    assert state.name == "mean:g#wiggle" and "penalty" not in vars(state)
    face = build_penalty_face(layout, ("mean:g#wiggle",), (levels,))
    assert isinstance(vars(face)["null_basis"], ArrowBasis)
    assert face.reduced_width == 3 + intercept
    assert set(formed) == {"mean:region#wiggle"}


# The matrix and its rank.

BORDER = 7
COUNT = 30
FIRST = 3


def _parts(seed=3, level_penalty=0.4):
    rng = np.random.default_rng(seed)
    design = rng.normal(size=(200, BORDER))
    codes = rng.integers(COUNT, size=200)
    weights = rng.uniform(0.5, 2.0, size=200)
    strip = np.zeros((COUNT, BORDER))
    np.add.at(strip, codes, weights[:, None] * design)
    border = design.T @ (weights[:, None] * design)
    diagonal = np.bincount(codes, weights=weights, minlength=COUNT) + level_penalty
    return 0.5 * (border + border.T), strip, diagonal


def _rows(others, levels):
    """Rows of a design beside an arrow: the other columns, and each row's level or ``-1``."""
    columns = np.delete(np.arange(BORDER + COUNT), np.arange(FIRST, FIRST + COUNT))
    return DesignRows(others, columns, (np.where(levels < 0, -1, FIRST + levels),), BORDER + COUNT)


def _at(border, strip, diagonal, first=FIRST):
    """The arrow of one effect."""
    return Arrow.at(border, strip[None], diagonal[None, :, None], [first])


def _arrow(seed=3, level_penalty=0.4):
    return _at(*_parts(seed, level_penalty))


def _pair(effects=2, apart=2, level_penalty=0.4):
    """The arrow of a factor's effects in two parameters, ``apart`` coefficients between them."""
    rng = np.random.default_rng(3)
    levels = np.add.outer(FIRST + (COUNT + apart) * np.arange(effects), np.arange(COUNT))
    codes, width = rng.integers(COUNT, size=600), BORDER + levels.size
    tied = np.linalg.cholesky(0.6 + 0.4 * np.eye(effects)) @ rng.normal(size=(effects, 600))
    design = np.zeros((600, width))
    design[:, np.delete(np.arange(width), levels.ravel())] = rng.normal(size=(600, BORDER))
    design[np.arange(600), levels[:, codes]] = tied
    total = ArrowSum(width, tuple(slice(at[0], at[-1] + 1) for at in levels))
    total.add(slice(0, width), slice(0, width), design.T @ design + level_penalty * np.eye(width))
    return total.arrow()


def _three_together(**options):
    return _pair(effects=3, apart=0, **options)


every_arrow = pytest.mark.parametrize("build", [_arrow, _pair, _three_together])


def _intercept():
    """A random effect of small penalty beside an intercept alone: nearly singular, mostly in its levels."""
    counts = _parts(level_penalty=0.0)[2]
    return _at(np.array([[counts.sum()]]), counts[:, None], counts + 1e-3, 0)


def _hard(case):
    border, strip, diagonal = _parts()
    if case.startswith("aliased"):
        # A border column that is another but for ``size`` of itself, off the levels.
        size = float(case.split()[-1])
        strip[:, 5:] = 0.0
        border[:, 6] = border[:, 5]
        border[6] = border[5]
        border[6, 6] = border[5, 5] * (1.0 + size)
    elif case == "tiny penalty":
        return _arrow(level_penalty=1e-13)
    elif case.startswith("two effects"):
        # One level's effects, which are alike but for ``size``.
        size, matrix = float(case.split()[-1]), _pair()
        strip, d = matrix.C.copy(), matrix.d.copy()
        strip[:, 4], d[:, 4] = 0.0, [[1.0, 1.0 - size], [1.0 - size, 1.0]]
        return matrix._with(matrix.A, strip, d)
    elif case == "negative level":
        strip[4], diagonal[4] = 0.0, -1e-18 * diagonal.max()
    elif case == "materially negative level":
        diagonal[4] = -1e-3 * diagonal.max()
    elif case == "negative border":
        border[2, 2] = 0.5 * (strip[:, 2] ** 2 / diagonal).sum()
    elif case == "zero border":
        border[2, 2] = 0.0
    elif case == "empty level":
        strip[9], diagonal[9] = 0.0, 0.4
    elif case == "empty level, no penalty":
        strip[9], diagonal[9] = 0.0, 0.0
    return _at(border, strip, diagonal)


def _decision(decompose):
    try:
        found = decompose()
    except ValueError:
        return "indefinite"
    return "the dense code's" if found is None else "full rank"


def _arrow_decision(matrix):
    found = decompose_arrow(matrix)
    if proved_indefinite(matrix):
        assert found is None
        return "indefinite"
    return "the dense code's" if found is None else "full rank"


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("plain", "full rank"),
        ("tiny penalty", "full rank"),
        ("empty level", "full rank"),
        ("empty level, no penalty", "the dense code's"),
        ("negative level", "the dense code's"),
        ("materially negative level", "indefinite"),
        ("negative border", "indefinite"),
        ("zero border", "indefinite"),
        ("aliased 1e-6", "full rank"),
        ("aliased 1e-9", "full rank"),
        ("aliased 4e-15", "the dense code's"),
        ("aliased 0", "the dense code's"),
        ("two effects 1e-6", "full rank"),
        ("two effects 0", "the dense code's"),
        ("two effects -1e-3", "indefinite"),
    ],
)
def test_a_rank_is_decided_as_the_full_matrix_decides_it(case, expected):
    """The arrow's answer is the Cholesky shortcut's, or no answer where that has none.

    Kills accepting a pivot that is not positive, in a level, a level's second effect or the
    border, and refusing a matrix that no Cholesky proves indefinite.
    """
    matrix = _hard(case)
    full = matrix.toarray()
    assert _arrow_decision(matrix) == expected
    if "negative level" in case:
        assert _Factor.of(matrix) is None
    dense = _decision(lambda: rank._decompose_gram(full, shortcut_only=True))
    if expected == "indefinite":
        # Without its shortcut the dense code refuses here too, when it decides.
        dense = _decision(lambda: rank.decompose_gram(full))
    if expected != "the dense code's":
        assert dense == expected


@pytest.mark.parametrize(("size", "full_rank"), [(1e-11, True), (2e-14, False)])
def test_a_full_rank_clears_the_shared_floor(size, full_rank):
    """Without the probe's residual, which refuses most such matrices first.

    Kills a factor taken for a full rank whatever its smallest eigenvalue.
    """
    matrix = _hard(f"aliased {size}")
    kept = {"residual_tol": math.inf}
    dense = rank._decompose_gram(matrix.toarray(), shortcut_only=True, **kept)
    assert (decompose_arrow(matrix, **kept) is not None) == (dense is not None) == full_rank


@every_arrow
def test_a_factor_gives_the_full_matrix_s_numbers(build):
    """Kills leaving the border, or the strip's share of a level, out of the inverse's trace, and
    what ties a level's effects out of a pivot, a solve or the inverse."""
    matrix = build()
    full = matrix.toarray()
    found, reference = decompose_arrow(matrix), rank.decompose_gram(full)
    assert (found.rank, found.method) == (reference.rank, reference.method)
    assert found.log_pdet == pytest.approx(reference.log_pdet, rel=1e-13)
    assert found.cutoff == pytest.approx(reference.cutoff, rel=1e-13)
    scale = np.sqrt(np.diag(full))
    equilibrated = full / np.outer(scale, scale)
    norm, trace = np.linalg.norm(equilibrated, 1), np.trace(np.linalg.inv(equilibrated))
    excess = found.pre_truncation_condition / math.sqrt(norm * trace)
    assert excess == pytest.approx(1.0, rel=1e-12) if build is _arrow else 1.0 < excess < 3.0
    rhs = np.random.default_rng(0).normal(size=(len(full), 2))
    np.testing.assert_allclose(found.solve(rhs), np.linalg.solve(full, rhs), rtol=1e-11)
    np.testing.assert_allclose(found.solve(rhs[:, 0]), np.linalg.solve(full, rhs[:, 0]), rtol=1e-11)
    inverse = np.linalg.inv(full)
    np.testing.assert_allclose(np.asarray(found.pseudo_inverse()), inverse, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(found.pseudo_inverse().diagonal(), np.diag(inverse), rtol=1e-11)
    for values in (rhs, rhs[:, 0]):
        np.testing.assert_allclose(found.pseudo_inverse() @ values, inverse @ values, rtol=1e-9)
    for (a, levels), (b, beside) in itertools.product(enumerate(matrix.levels), repeat=2):
        block, before = inverse[levels, beside], Arrow.conversions
        squares = found.pseudo_inverse().level_squares(a, b)
        assert squares == pytest.approx(np.sum(block**2), rel=1e-11)
        for kept in (found.pseudo_inverse(), inverse):
            tied = tied_entries(kept, levels, beside)
            np.testing.assert_allclose(tied, np.diag(block), rtol=1e-9)
        assert Arrow.conversions == before
    others = matrix.small_indices[[0, -2, -1]]
    np.testing.assert_allclose(
        found.pseudo_inverse()[levels, others], inverse[levels][:, others], rtol=1e-9
    )
    overlap = np.sum(np.abs(inverse) * np.abs(full))
    assert found.pseudo_inverse().overlap(abs(matrix)) == pytest.approx(overlap, rel=1e-11)
    assert found.condition_estimate() == pytest.approx(reference.pre_truncation_condition, rel=1e-9)
    full_rank = found.full
    assert type(full_rank) is rank.RankDecomposition and found.full is full_rank
    assert full_rank.log_pdet == pytest.approx(reference.log_pdet, rel=1e-13)


def test_an_inverse_answers_as_its_array():
    """Kills a level's own part, its strip or two levels' block left out of a row's form or of a
    draw's covariance, and a Wald form that keeps an eigenvalue the full block drops."""
    matrix, data = _arrow(), _arrow(level_penalty=0.0)
    found = decompose_arrow(matrix)
    inverse = found.pseudo_inverse()
    full, influence = inverse.full, np.linalg.solve(matrix.toarray(), data.toarray())
    rng = np.random.default_rng(4)
    rows = _rows(rng.normal(size=(40, BORDER)), rng.integers(-1, COUNT, size=40))
    for columns in (
        slice(0, len(full)), slice(0, FIRST + COUNT), slice(FIRST, len(full)), slice(0, FIRST)
    ):  # fmt: skip
        block, expected = principal_block(inverse, columns), full[columns, columns]
        np.testing.assert_array_equal(np.asarray(block), expected)
        np.testing.assert_allclose(
            row_forms(block)(rows.part(columns)),
            row_forms(expected)(rows.part(columns)),
            rtol=1e-12,
        )
    root = inverse.draws(np.eye(len(full)))
    np.testing.assert_allclose(root.T @ root, full, rtol=1e-9, atol=1e-13)
    product = found.solve(data)
    np.testing.assert_allclose(product.full, influence, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(product.diagonal(), np.diag(influence), rtol=1e-11)
    assert product.trace() == pytest.approx(np.trace(influence), rel=1e-12)
    others = slice(FIRST + COUNT, None)
    assert square_trace(product, others) == pytest.approx(square_trace(influence, others), rel=1e-9)
    levels = principal_block(inverse, *matrix.levels)
    eigenvalues = np.linalg.eigvalsh(np.asarray(levels))
    values = rng.normal(size=COUNT)
    cut = 1.01 * eigenvalues[1] / eigenvalues[-1]
    for tolerance, left in ((1e-9, COUNT), (cut, COUNT - 2)):
        form, held = retained_form(levels, values, tolerance)
        expected, reference = retained_form(np.asarray(levels), values, tolerance)
        assert held == reference == left
        assert form == pytest.approx(expected, rel=1e-10)


def test_an_inverse_takes_in_a_low_rank_term():
    """Kills a term whose share of the border, the strip, a level or a draw is left out."""
    inverse = decompose_arrow(_arrow()).pseudo_inverse()
    rng = np.random.default_rng(6)
    root = rng.normal(size=(len(inverse), 3))
    wider, full = inverse.plus(root), inverse.full + root @ root.T
    np.testing.assert_allclose(wider.toarray(), full, rtol=1e-12)
    rows = _rows(rng.normal(size=(40, BORDER)), rng.integers(-1, COUNT, size=40))
    for columns in (slice(0, len(full)), slice(0, FIRST + COUNT), slice(0, FIRST)):
        part, block = rows.part(columns), principal_block(wider, columns)
        np.testing.assert_allclose(
            row_forms(block)(part), row_forms(full[columns, columns])(part), rtol=1e-11
        )
    drawn = wider.draws(np.eye(wider.draw_width))
    np.testing.assert_allclose(drawn.T @ drawn, full, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("build", [_arrow, _pair])
@pytest.mark.parametrize("times_the_smallest", [0.5, 0.99, 1.01, 2.0, 1e6])
def test_a_rank_is_certified_where_the_full_matrix_s_is(times_the_smallest, build):
    """A bound on the matrix's forming error past its smallest eigenvalue certifies nothing.

    Kills: factoring the unshifted matrix, and a shifted level pivot that is not positive.
    """
    matrix = build()
    full = matrix.toarray()
    scale = np.sqrt(np.diag(full))
    smallest = np.linalg.eigvalsh(full / np.outer(scale, scale))[0]
    bound = times_the_smallest * smallest
    found = decompose_arrow(matrix).certified(bound)
    reference = rank._decompose_gram(full, formation_bound=bound, shortcut_only=True)
    assert (found is None) == (reference is None) == (times_the_smallest > 1.0)
    if found is not None:
        assert isinstance(found, ArrowRank)
        assert found.grey_subspace.keys() == reference.grey_subspace.keys()
        for name, value in found.grey_subspace.items():
            assert value == pytest.approx(reference.grey_subspace[name], rel=1e-12)


def test_the_inverse_norm_bound_is_a_bound():
    """Kills leaving the levels, the border or two levels' block out of the proof's bound."""
    for hard in (
        *(_arrow(seed, level_penalty=10.0 ** (1 - seed)) for seed in range(4)),
        _intercept(),
        _pair(),
    ):
        found = decompose_arrow(hard)
        matrix = found.cholesky_factor.matrix.toarray()
        norm, frobenius = (np.linalg.norm(np.linalg.inv(matrix), ord=kind) for kind in (2, "fro"))
        assert norm <= found.inverse_norm_bound() <= 1.02 * frobenius


@pytest.mark.parametrize("size", [0.2, 0.95, 1.1, 5.0])
def test_a_stationary_fit_is_proved_as_on_the_full_matrix(size):
    """The Newton decrement's certificate on either side of its limit, and a step's rounding."""
    matrix = _arrow()
    full = matrix.toarray()
    direction = np.random.default_rng(2).normal(size=len(full))
    score = direction * math.sqrt(size * 1e-8 / (direction @ np.linalg.solve(full, direction)))
    before = Arrow.conversions
    answers = [
        solver_results._newton_decrement_is_certified(
            config=DenseSolverConfig(),
            score=score,
            penalized_curvature=kept,
            penalized_objective=0.0,
            face=None,
            tolerance=1e-8,
        )
        for kept in (matrix, full)
    ]
    assert answers == [size < 1.0] * 2
    assert type(solver_results._retained_rank(matrix, DenseSolverConfig())) is ArrowRank
    rows = np.ones((4, 1))
    layout = SimpleNamespace(predictors=[SimpleNamespace(coefficient_slice=slice(0, len(full)))])
    state = SimpleNamespace(
        coefficients=direction,
        eta=rows,
        derivatives=SimpleNamespace(optimizing_log_likelihood=rows[:, 0], score_eta=rows),
    )
    one, other = (
        solver._evaluation_error(
            SimpleNamespace(chunk_size=None, layout=layout, penalty=kept), state
        )
        for kept in (matrix, full)
    )
    assert one == pytest.approx(other, rel=1e-13, abs=0.0)
    assert Arrow.conversions == before


@every_arrow
def test_an_arrow_reads_as_its_array(build):
    """Kills a row, a column's sum or a norm that misses the strip or the levels."""
    matrix = build()
    matrix = matrix._with(matrix.A, 3.0 * matrix.C, matrix.d)
    full = matrix.toarray()
    values = np.random.default_rng(1).normal(size=len(full))
    np.testing.assert_array_equal(full, full.T)
    for question in (row_maxima, row_counts, frobenius_norm, largest_column_norm):
        np.testing.assert_allclose(question(matrix), question(full), rtol=1e-13)
    np.testing.assert_array_equal(np.asarray(raised(matrix, values)), raised(full, values))
    np.testing.assert_allclose(abs(matrix).column_totals(), np.abs(full).sum(axis=0), rtol=1e-13)
    assert certificate._scaled_penalty_bound(matrix, values**2) == pytest.approx(
        certificate._scaled_penalty_bound(full, values**2), rel=1e-12
    )
    np.testing.assert_allclose(matrix @ values, full @ values, rtol=1e-12)
    np.testing.assert_array_equal(matrix.diagonal(), np.diag(full))
    for block in (slice(0, 5), slice(FIRST, FIRST + COUNT), slice(FIRST + COUNT - 2, None)):
        np.testing.assert_array_equal(matrix[block, :], full[block, :])
        np.testing.assert_array_equal(matrix[:, block], full[:, block])
        np.testing.assert_array_equal(
            matrix.scaled(1.0 + np.abs(values))[block, block],
            (full / np.outer(1.0 + np.abs(values), 1.0 + np.abs(values)))[block, block],
        )
    for row, column in itertools.product((1, FIRST, FIRST + COUNT + 1), repeat=2):
        assert isinstance(matrix[row, column], float) and matrix[row, column] == full[row, column]
    rows, columns, entries = matrix.entries()
    for found, expected in zip((rows, columns), np.nonzero(full), strict=True):
        np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(entries, full[rows, columns])


@every_arrow
def test_blocks_add_up_to_the_sum_of_arrays(build):
    """A block within the levels, across them and beside them, between two effects' levels, and
    one that spans them all.

    Kills adding a block's mirror twice, or not at all.
    """
    rng = np.random.default_rng(6)
    matrix = build()
    width, (levels, *others) = len(matrix), matrix.levels
    total, full = ArrowSum(width, matrix.levels), np.zeros((width, width))
    own = np.asarray(matrix)
    across = rng.normal(size=(COUNT, 2))
    beside = rng.normal(size=(2, 3))
    diagonal = rng.normal(size=COUNT)
    after = slice(width - 2, width)
    left, right = slice(0, levels.stop), slice(levels.stop, width)
    for rows, columns, value in (
        *((levels, other, diagonal) for other in others),
        (left, right, own[left, right]),
        (slice(0, width), slice(0, width), own),
        (levels, after, across),
        (after, levels, across.T),
        (after, slice(0, 3), beside),
        (slice(0, 2), after, np.array([1.5, -0.5])),
        (levels, levels, diagonal),
    ):
        total.add(rows, columns, value)
        value = np.diag(value) if value.ndim == 1 else value
        full[rows, columns] += value
        if rows != columns:
            full[columns, rows] += value.T
    np.testing.assert_allclose(np.asarray(total.arrow()), full, rtol=1e-12, atol=1e-13)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("by_the_tables", [True, False])
def test_an_assembly_publishes_the_arrow_of_the_full_curvature(by_the_tables, both, monkeypatch):
    """The joint tables' blocks, and the whole blocks of rows at the edge of float64's range.

    Kills an identity of levels by levels, formed for the arrow's penalty.
    """
    state = both[0][0]._model.fit_state
    layout, levels = state.layout, _effects(state.layout)
    formed, dense_matrix = [], stacked_layout.penalty_component_dense_matrix
    monkeypatch.setattr(
        stacked_layout,
        "penalty_component_dense_matrix",
        lambda part: formed.append(part.group_sl) or dense_matrix(part),
    )
    curvatures = []
    for kept in ((), levels):
        formed.clear()
        joint = chunks._joint_plan(layout, None)
        accumulator = GroupedGeometryAccumulator(
            layout,
            penalty=layout.penalty_matrix(state.smoothing.lambdas, kept),
            coefficients=state.solver_result.coefficients,
            joint=joint,
            validated_penalty=True,
        )
        stack = np.empty((joint.stack_rows, ROWS))
        stack[: joint.n_inputs] = np.random.default_rng(8).normal(size=(joint.n_inputs, ROWS))
        if by_the_tables:
            accumulator.add_joint_rows(0, ROWS, stack)
        else:
            plans = chunks._grouped_predictor_plans(layout)
            channels = stack[: joint.n_channels]
            accumulator.add_block(plans, stack[joint.n_channels : joint.n_inputs].T, channels)
        accumulator.joint_tables.merge()
        curvatures.append(accumulator.finish())
    full, arrow = curvatures
    assert isinstance(arrow.penalized_curvature, Arrow) and not set(formed) & set(levels)
    for name in ("score_data", "data_curvature", "penalty"):
        np.testing.assert_array_equal(np.asarray(getattr(arrow, name)), getattr(full, name))
    pull = np.abs(full.penalty) @ np.abs(state.solver_result.coefficients)
    error = np.abs(arrow.score_penalized - full.score_penalized)
    assert np.all(error <= 1e-14 * (np.abs(full.score_data) + pull))


@pytest.mark.pins_behaviour
def test_tiny_weights_are_nothing_in_a_curvature(both):
    """Pins that ``joint_curvature`` returns an ``Arrow`` and that 1e-60 weights beside ordinary rows equal 0."""
    layout = both[0][0]._model.fit_state.layout
    levels = _effects(layout)
    weights = np.random.default_rng(8).normal(size=(3, ROWS))
    found = chunks.joint_curvature(layout, weights, levels, None)
    assert isinstance(found, Arrow)
    plain = np.asarray(found)
    weights[1, : ROWS // 2] = 0.0
    zeroed = np.asarray(chunks.joint_curvature(layout, weights, levels, None))
    weights[1, : ROWS // 2] = 1e-60
    np.testing.assert_array_equal(
        np.asarray(chunks.joint_curvature(layout, weights, levels, None)), zeroed
    )
    assert not np.array_equal(zeroed, plain)


def test_a_round_reads_an_arrow_s_inverse_by_blocks():
    """Kills a trace over the levels that leaves the strip's share out of their variances."""
    matrix = _arrow()
    inverse = np.linalg.inv(matrix.toarray())
    beta = np.random.default_rng(5).normal(size=len(matrix))
    components = (
        EFSComponentState.identity(
            "g", *matrix.levels, rank=float(COUNT), lambda_value=2.0, policy=LambdaPolicy.estimate()
        ),
        EFSComponentState(
            "x", slice(0, 3), np.diag([1.0, 2.0, 0.5]) + 0.1, 3.0, 1.0, LambdaPolicy.estimate()
        ),
    )
    before = Arrow.conversions
    found = wood_fasiolo_update(components, beta, decompose_arrow(matrix).pseudo_inverse())
    assert Arrow.conversions == before
    expected = wood_fasiolo_update(components, beta, 0.5 * (inverse + inverse.T))
    for name in ("trace_terms", "quadratic_forms", "raw_log_steps"):
        for key, value in getattr(expected, name).items():
            assert getattr(found, name)[key] == pytest.approx(value, rel=1e-10)
    np.testing.assert_array_equal(components[0].penalty, np.eye(COUNT))


# A face of the matrix.


some_effects = pytest.mark.parametrize(
    ("build", "effects"),
    [(_arrow, (0,)), (_arrow, ()), (_pair, (0, 1)), (_pair, (0,)), (_pair, (1,)), (_pair, ())],
)


def _subspace(build, effects):
    """Directions of the border beside all the levels of some effects, and their complement.

    The first coefficient is an intercept, which no penalty reaches.
    """
    matrix = build()
    turn = np.eye(BORDER)
    turn[1:, 1:] = np.linalg.qr(np.random.default_rng(7).normal(size=(BORDER - 1, BORDER - 1)))[0]
    at = (matrix.small_indices, matrix.structured_indices)
    others = tuple(a for a in range(len(matrix.levels)) if a not in effects)
    held, gone = ArrowBasis(turn[:, :5], *at, effects), ArrowBasis(turn[:, 5:], *at, others)
    return matrix, held, gone


def _level_diagonal(matrix, *effects):
    """The blocks of an identity at some effects' levels."""
    own = np.isin(np.arange(len(matrix.d)), effects)
    return np.repeat(np.diag(1.0 * own)[:, None], COUNT, axis=1)


def _face(build, effects):
    """The face of a subspace, kept by its blocks and as arrays."""
    matrix, held, gone = _subspace(build, effects)
    d = _level_diagonal(matrix, *gone.effects)
    constraint = matrix._with(gone.border @ gone.border.T, 0.0 * matrix.C, d)
    names = tuple(f"b{i}" for i in range(len(matrix)))
    return tuple(
        PenaltyFace(("term",), names, *(read(part) for part in (constraint, held, gone)),
                    constraint_rank=gone.shape[1])
        for read in (lambda part: part, lambda part: np.asarray(getattr(part, "full", part)))
    )  # fmt: skip


@some_effects
def test_a_subspace_of_an_arrow_answers_as_its_array(build, effects):
    """Kills a level left in or out of it, a strip not turned with the border, a draw on the face
    that does not turn with it, and a trace or a norm of products that leaves out the levels' own
    variances or their share of the border's."""
    matrix, held, gone = _subspace(build, effects)
    full, rest, array = held.full, gone.full, np.asarray(matrix)
    np.testing.assert_allclose(
        np.hstack((full, rest)).T @ full, np.eye(len(matrix))[:, : full.shape[1]], atol=1e-14
    )
    rng = np.random.default_rng(1)
    for columns in ((), (2,)):
        inner, outer = (
            rng.normal(size=(full.shape[1], *columns)),
            rng.normal(size=(len(full), *columns)),
        )
        np.testing.assert_allclose(held @ inner, full @ inner, atol=1e-13)
        np.testing.assert_allclose(held.T @ outer, full.T @ outer, atol=1e-13)
    np.testing.assert_array_equal(abs(held).full, np.abs(full))
    reduced = held.congruence(matrix)
    expected = full.T @ array @ full
    assert isinstance(reduced, Arrow) == bool(effects)
    np.testing.assert_allclose(np.asarray(reduced), expected, atol=1e-11)
    inverse = full @ np.linalg.inv(expected) @ full.T
    lifted = held.lifted(
        decompose_arrow(reduced).pseudo_inverse() if effects else np.linalg.inv(expected)
    )
    np.testing.assert_allclose(lifted.full, inverse, atol=1e-11)
    np.testing.assert_allclose(lifted @ outer, inverse @ outer, atol=1e-11)
    own = slice(0, (BORDER if build is _arrow else FIRST) + COUNT)  # one effect's parameter
    rows = _rows(rng.normal(size=(COUNT, BORDER)), np.arange(COUNT)).part(own)
    np.testing.assert_allclose(
        row_forms(principal_block(lifted, own))(rows), row_forms(inverse[own, own])(rows), rtol=1e-9
    )
    root = lifted.draws(np.eye(len(full)))
    np.testing.assert_allclose(root.T @ root, inverse, atol=1e-11)
    data = build(level_penalty=0.0)
    product = ArrowProduct(lifted, data)
    np.testing.assert_allclose(product.diagonal(), np.diag(inverse @ np.asarray(data)), atol=1e-11)
    # Matrices of any sign, as a curvature's derivatives are.
    others = [data, data._with(-0.3 * data.A, 2.0 * data.C, -data.d), matrix]
    times = [inverse @ np.asarray(other) for other in others]
    traces = [[np.trace(left @ right) for left in times] for right in times]
    np.testing.assert_allclose(lifted.product_traces(others), traces, rtol=1e-9)
    for other, product in zip(others, times, strict=True):
        largest = np.max(np.abs(np.linalg.eigvals(product)))
        assert largest <= lifted.relative_norm(other) * (1.0 + 1e-12) <= 1.002 * largest
    levels = principal_block(lifted, matrix.levels[0])
    assert 0 in effects or retained_form(levels, np.ones(COUNT), 1e-9) == (0.0, 0)


@pytest.mark.parametrize("on_a_face", [False, True])
def test_a_column_of_zeros_leaves_the_border(on_a_face):
    """A fit with a large random effect and an all-zero factor level would fall back to dense matrices or produce wrong rank, solves, log-determinants or covariances if a zero column on the arrow border broke arrow decomposition.

    Checks rank, null basis, solves, pseudo-inverse and full-array expansion against dense
    decomposition without converting the arrow, both freely and lifted from an exact penalty face.
    """
    units = np.where(np.arange(BORDER + COUNT) == 0, np.inf, 1.0)
    matrix = _arrow().scaled(units)
    blocks, arrays = _face(_arrow, (0,))
    if on_a_face:
        matrix = blocks.reduce_matrix(matrix)
    full = matrix.toarray()
    before = Arrow.conversions
    found, reference = decompose_arrow(matrix), rank.decompose_gram(full)
    assert (found.rank, found.rank_truncated) == (len(full) - 1, True)
    assert found.log_pdet == pytest.approx(reference.log_pdet, rel=1e-13)
    rhs = np.random.default_rng(0).normal(size=len(full))
    np.testing.assert_allclose(found.solve(rhs), reference.solve(rhs), rtol=1e-11)
    assert found.certified(1e-12).rank_truncated
    pairs = [(found, reference)]
    if on_a_face:
        both = ((blocks, found), (arrays, reference))
        pairs.append([face.lift_rank_decomposition(own) for face, own in both])
    for one, other in pairs:
        for name in ("rank", "method", "rank_truncated"):
            assert getattr(one, name) == getattr(other, name)
        np.testing.assert_array_equal(one.structural_aliases, other.structural_aliases)
        np.testing.assert_allclose(one.null_basis(), other.null_basis(), atol=1e-14)
    assert Arrow.conversions == before
    for one, other in pairs:
        np.testing.assert_allclose(one.full.pseudo_inverse(), other.pseudo_inverse(), atol=1e-13)
    np.testing.assert_allclose(found.pseudo_inverse().full, reference.pseudo_inverse(), atol=1e-13)


def test_a_draw_on_a_face_keeps_a_small_variance():
    """Kills the root of an unscaled covariance, whose rounding a term in large units would draw."""
    _, held, _ = _subspace(_arrow, ())
    others = held.small_indices
    sizes = np.geomspace(1e-12, 1.0, len(others))
    small = (np.eye(len(others)) + 0.5) * np.outer(sizes, sizes)
    root = replace(held, border=np.eye(len(others))).lifted(small).draws(np.eye(held.shape[0]))
    np.testing.assert_allclose((root.T @ root)[np.ix_(others, others)], small, rtol=1e-12)


@some_effects
def test_a_face_of_an_arrow_is_read_as_full_matrices_are(build, effects, monkeypatch):
    """The certificate's bound on it, its part of a score and what its endpoint derivative reads.

    Kills a bound, a norm or a Schur complement without the levels, the strip, the other
    effect's tie to a level or a block of their columns, and a tie formed as an array.
    """
    blocks, arrays = _face(build, effects)
    matrix = build()
    array = np.asarray(matrix)
    d = 0.4 * _level_diagonal(matrix, *range(len(matrix.d)))
    penalty = matrix._with(np.eye(BORDER), 0.0 * matrix.C, d)
    formation = SimpleNamespace(
        rows=200, chunks=1, inner=4, route="chunked", majorant=np.abs(np.diag(array))
    )
    slices = [slice(0, FIRST + COUNT), slice(FIRST + COUNT, len(matrix))]
    bounds = [
        certificate.formation_bound(
            formation, kept, penalised, slices, face=face, reduced=face.reduce_matrix(kept)
        )
        for face, kept, penalised in (
            (blocks, matrix, penalty), (arrays, array, np.asarray(penalty))
        )
    ]  # fmt: skip
    assert bounds[0] == pytest.approx(bounds[1], rel=1e-10, abs=0.0)
    rng = np.random.default_rng(3)
    units = ScoreUnits(
        np.where(np.arange(len(matrix)) == 0, 0.0, rng.uniform(size=len(matrix))),
        rng.uniform(0.5, 2.0, size=len(matrix)),
        np.zeros(len(matrix), dtype=np.intp),
    )
    score = rng.normal(size=len(matrix))
    one, other = (units.relative(score, 1.0, face=face) for face in (blocks, arrays))
    assert one == pytest.approx(other, rel=1e-10) and one > 0.0
    held, gone = (vars(blocks)[name] for name in ("null_basis", "constraint_basis"))
    magnitudes = np.abs(held.full).T @ score
    np.testing.assert_allclose(blocks.reduce_magnitudes(score), magnitudes, atol=1e-13)
    reduced = held.congruence(matrix)
    inverse = decompose_arrow(reduced).pseudo_inverse() if effects else np.linalg.inv(reduced)
    monkeypatch.setattr(endpoint_laml, "_SCHUR_COLUMNS", 11)
    of_levels = [replace(gone, border=gone.border[:, :0], effects=(a,)) for a in gone.effects]
    for selected in of_levels or [gone.full]:
        before = Arrow.conversions
        found = endpoint_laml._profiled_curvature(matrix, held, selected, inverse)
        assert Arrow.conversions == before
        full = getattr(selected, "full", selected)
        expected = endpoint_laml._profiled_curvature(array, held.full, full, np.asarray(inverse))
        np.testing.assert_allclose(found, expected, rtol=1e-9)


@every_arrow
@pytest.mark.parametrize("share", [0.999, 1.001])
def test_the_levels_largest_variance_is_judged_as_on_full_matrices(share, build):
    """Kills a bound that leaves out the levels' own variances or what the border adds to them,
    and one effect's read for another's."""
    matrix, data = build(), build(level_penalty=0.0)
    inverse = decompose_arrow(matrix).pseudo_inverse()
    for effect, levels in enumerate(matrix.levels):
        block = np.asarray(inverse)[levels, levels]
        largest = np.linalg.eigvalsh(block)[-1]
        assert inverse.levels_within(effect, share * largest) == (share > 1.0)
        assert not inverse.levels_within(effect, 0.5 * inverse.pivots[effect, :, effect].max())
        terms = (np.linalg.inv(np.asarray(matrix)) * np.asarray(data))[levels]
        trace, size = inverse.level_trace(data, effect)
        assert trace == pytest.approx(terms.sum(), rel=1e-10)
        assert size == pytest.approx(np.abs(terms).sum(), rel=1e-10)


@pytest.mark.parametrize("beside", [False, True], ids=["one effect", "the second of two"])
@pytest.mark.parametrize(
    ("curvature", "updated", "falls"),
    [("up", {"g"}, ("g",)), ("down", set(), ()), ("one level down", {"g"}, ())],
)
def test_a_saturated_effect_is_updated_as_on_full_matrices(curvature, updated, falls, beside):
    """Its smoothing parameter near its largest value, where the data curve its levels up or down.

    Kills an identity of levels by levels, an effect sent to its bound though the data curve a
    level of it down, and one read for the factor's effect in another parameter.
    """
    border, strip, diagonal = _parts(level_penalty=0.0)
    sign = np.full(COUNT, -1e-3 if curvature == "down" else 1.0)
    if curvature == "one level down":
        sign[4] = -10.0
    strips, own, starts = 1e-3 * strip[None], (sign * diagonal)[None, :, None], [FIRST]
    if beside:
        more, other, plain = _parts(seed=4)
        strips = np.concatenate((other[None], strips))
        own = np.stack((plain, sign * diagonal))[..., None] * np.eye(2)[:, None]
        border, starts = border + more, [FIRST, FIRST + COUNT]
    data = Arrow.at(border, strips, own, starts)
    levels = data.levels[-1]
    weight = 1e9
    shift = np.zeros(len(data))
    shift[levels] = weight
    matrix = raised(data, shift)
    beta = 1e-9 * np.random.default_rng(5).normal(size=len(matrix))
    found = []
    for kept in (matrix, np.asarray(matrix)):
        effect = EFSComponentState.identity(
            "g", levels, rank=float(COUNT), lambda_value=weight, policy=LambdaPolicy.estimate()
        )
        blocks = isinstance(kept, Arrow)
        decided = decompose_arrow(kept) if blocks else rank.decompose_gram(kept)
        fit = SimpleNamespace(
            coefficients=beta, terminal_rank=decided, coefficient_face=None,
            terminal_penalized_curvature=kept,
            terminal_data_curvature=data if blocks else np.asarray(data),
        )  # fmt: skip
        inverse = decided.pseudo_inverse()
        update, stable = objective._stable_isolated_gfs_update(
            (effect,), fit, inverse, wood_fasiolo_update((effect,), beta, inverse),
            DistributionalEFSConfig(),
        )  # fmt: skip
        names = proposals.flat_tail_names(
            (effect,), (("g", levels),), update, inverse, DistributionalEFSConfig()
        )
        assert blocks == ("penalty" not in vars(effect))
        found.append((stable, names, update.raw_log_steps["g"]))
    assert found[0][:2] == found[1][:2] == (updated, falls)
    assert found[0][2] == pytest.approx(found[1][2], rel=1e-6)


def test_serial_arrow_times_matmul_and_solve_edge_cases():
    """Compiled serial Arrow arithmetic handles k=1,2,3,5, rectangular m!=k (profiled),
    interleaved effects, transpose/strided views, non-contiguous C, zero border (q=0),
    zero-column RHS, tiny pivots, and non-float64 operands without narrowing."""
    import superglm.solvers._structured.arrow as arrow_mod

    for name in (
        "_times_2d",
        "_times_3d",
        "_strip_row_counts",
        "_strip_row_maxima",
        "_strip_column_totals",
        "_scale_strip_and_abs_totals",
    ):
        kernel = getattr(arrow_mod, name, None)
        assert kernel is not None, f"missing compiled Arrow kernel {name}"
        assert kernel.targetoptions.get("nogil") is True
        assert not kernel.targetoptions.get("parallel")

    warmup_fn = getattr(arrow_mod, "_warmup_arrow", None)
    assert warmup_fn is not None
    warmup_fn()
    assert len(arrow_mod._times_2d.signatures) >= 1
    assert len(arrow_mod._times_3d.signatures) >= 1

    rng = np.random.default_rng(20261219)
    # 1. _times across k=1,2,3,5, rectangular m!=k, strided/transposed d & rows, and non-float64.
    for m, k, n_levels in ((1, 1, 7), (2, 2, 11), (3, 3, 9), (5, 5, 6), (1, 3, 8), (2, 4, 5)):
        d = rng.normal(size=(m, n_levels, k))
        rows2 = rng.normal(size=(k, n_levels))
        rows3 = rng.normal(size=(k, n_levels, 4))
        for d_in in (d, np.asfortranarray(d)):
            for r_in in (rows2, rows2[:, ::-1].copy()[:, ::-1], rows3, rows3[:, :, ::2]):
                got = arrow_mod._times(d_in, r_in)
                ref = np.einsum("alb,bl...->al...", d_in, r_in)
                np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)
                assert got.dtype == np.float64
        # Zero width q=0 in 3D rows.
        empty3 = np.empty((k, n_levels, 0), dtype=np.float64)
        assert arrow_mod._times(d, empty3).shape == (m, n_levels, 0)

    # Non-float64 rows, empty n_levels=0, and NaN/Inf propagation in _times.
    d2 = rng.normal(size=(2, 6, 2))
    int_rows = rng.integers(-5, 6, size=(2, 6), dtype=np.int64)
    got_int = arrow_mod._times(d2, int_rows)
    ref_int = np.einsum("alb,bl...->al...", d2, int_rows)
    assert got_int.dtype == np.float64
    np.testing.assert_allclose(got_int, ref_int, rtol=1e-14, atol=1e-14)
    assert arrow_mod._times(np.empty((2, 0, 2)), np.empty((2, 0))).shape == (2, 0)
    assert arrow_mod._times(np.empty((2, 0, 2)), np.empty((2, 0, 3))).shape == (2, 0, 3)
    rows_nf = rng.normal(size=(2, 6))
    rows_nf[0, 1] = np.nan
    rows_nf[1, 3] = np.inf
    got_nf = arrow_mod._times(d2, rows_nf)
    ref_nf = np.einsum("alb,bl...->al...", d2, rows_nf)
    assert np.all(np.isnan(got_nf[:, 1]))
    np.testing.assert_array_equal(np.isinf(got_nf), np.isinf(ref_nf))

    # 2. Non-diagonal SPD k=1,2,3,5, interleaved effects, transpose RHS, zero-column RHS, tiny pivot.
    for k in (1, 2, 3, 5):
        n_levels, q = 8, 5
        starts = [1 + (n_levels + 1) * a for a in range(k)]
        # Non-diagonal SPD level blocks, with one tiny pivot on level 0.
        raw_d = rng.normal(size=(n_levels, k, k))
        blocks = np.einsum("lij,lkj->lik", raw_d, raw_d) + np.eye(k)[None]
        blocks[0] *= 1e-8
        d_arr = np.ascontiguousarray(np.transpose(blocks, (1, 0, 2)))
        strip = rng.normal(size=(k, n_levels, q)) * 0.05
        strip[:, 0, :] = 0.0
        a_raw = rng.normal(size=(q, q))
        border = a_raw.T @ a_raw + 25.0 * np.eye(q)
        mat = Arrow.at(border, strip, d_arr, starts)
        full = mat.toarray()
        width = len(mat)

        # 1D, 2D C-contig, 2D transpose view, zero-column RHS, non-float64 RHS.
        vec = rng.normal(size=width)
        rhs2 = rng.normal(size=(width, 3))
        rhs_t = rng.normal(size=(4, width)).T
        rhs0 = np.empty((width, 0), dtype=np.float64)
        rhs_i = rng.integers(-3, 4, size=width, dtype=np.int64)
        for rhs in (vec, rhs2, rhs_t, rhs0, rhs_i):
            np.testing.assert_allclose(mat @ rhs, full @ rhs, rtol=1e-12, atol=1e-12)

        # Non-contiguous strip view falls back cleanly without error.
        strided_mat = mat._with(mat.A, mat.C[:, :, ::-1], mat.d)
        np.testing.assert_allclose(
            strided_mat @ rhs2, strided_mat.toarray() @ rhs2, rtol=1e-12, atol=1e-12
        )

        # Factor solve & inverse parity including zero-column RHS and transpose RHS.
        fac = _Factor.of(mat)
        assert fac is not None
        for rhs in (vec, rhs2, rhs_t, rhs0):
            got_s = fac.solve(rhs)
            assert got_s.shape == rhs.shape
            if rhs.size:
                np.testing.assert_allclose(got_s, np.linalg.solve(full, rhs), rtol=1e-9, atol=1e-10)
                res_norm = np.linalg.norm(full @ got_s - rhs)
                assert res_norm <= 1e-11 * (
                    np.linalg.norm(full) * np.linalg.norm(got_s) + np.linalg.norm(rhs)
                )
        np.testing.assert_allclose(
            fac.inverse.toarray(), np.linalg.inv(full), rtol=1e-9, atol=1e-10
        )

    # 3. Zero-border arrow (q == 0): matmul, solve, inverse, and decompose_arrow pseudo_inverse.
    zero_border = Arrow.at(
        np.zeros((0, 0), dtype=np.float64),
        np.zeros((2, 6, 0), dtype=np.float64),
        np.ascontiguousarray(np.repeat(np.array([[2.0, 0.3], [0.3, 3.0]])[:, None, :], 6, axis=1)),
        [0, 6],
    )
    full_zb = zero_border.toarray()
    for rhs in (rng.normal(size=12), rng.normal(size=(12, 3)), np.empty((12, 0), dtype=np.float64)):
        np.testing.assert_allclose(zero_border @ rhs, full_zb @ rhs, rtol=1e-13, atol=1e-13)
    fac_zb = _Factor.of(zero_border)
    assert fac_zb is not None
    for rhs in (rng.normal(size=12), rng.normal(size=(12, 2)), np.empty((12, 0), dtype=np.float64)):
        got_zb = fac_zb.solve(rhs)
        assert got_zb.shape == rhs.shape
        if rhs.size:
            np.testing.assert_allclose(got_zb, np.linalg.solve(full_zb, rhs), rtol=1e-12)
    inv_zb = np.linalg.inv(full_zb)
    np.testing.assert_allclose(fac_zb.inverse.toarray(), inv_zb, rtol=1e-12, atol=1e-12)
    rank_zb = decompose_arrow(zero_border)
    assert rank_zb is not None
    np.testing.assert_allclose(rank_zb.pseudo_inverse().toarray(), inv_zb, rtol=1e-12, atol=1e-12)


def test_arrow_sum_whole_run_shortcut_preserves_partial_symmetry_and_spans(monkeypatch):
    """ArrowSum's whole-run shortcut bypasses ``_parts`` on single-run blocks, retains
    vector-to-diagonal conversion for partial effect pairs, falls back on spanning slices,
    mirrors asymmetric border and tied off-diagonal blocks once, and keeps the exact border
    symmetry check."""
    rng = np.random.default_rng(77)
    levels = (slice(2, 8), slice(10, 16))
    width = 19
    total = ArrowSum(width, levels)
    assert hasattr(total, "_single_run") and hasattr(total, "_level_index")
    full = np.zeros((width, width), dtype=np.float64)

    parts_calls = [0]
    orig_parts = ArrowSum._parts

    def counted_parts(self, columns):
        parts_calls[0] += 1
        return orig_parts(self, columns)

    monkeypatch.setattr(ArrowSum, "_parts", counted_parts)

    # Single-run operations must NOT invoke _parts.
    sym_border = rng.normal(size=(2, 2))
    sym_border = 0.5 * (sym_border + sym_border.T)
    single_run_ops = [
        (levels[0], levels[0], rng.normal(size=6)),  # complete self levels (1D)
        (levels[0], levels[1], rng.normal(size=6)),  # complete tied off-diagonal (1D)
        (levels[1], levels[0], np.diag(rng.normal(size=6))),  # reverse tied off-diagonal (2D)
        (slice(3, 6), slice(11, 14), rng.normal(size=3)),  # partial effect pair (1D -> diag!)
        (levels[0], slice(0, 2), rng.normal(size=(6, 2))),  # level-by-border
        (slice(16, 19), levels[1], rng.normal(size=(3, 6))),  # border-by-level (transposed)
        (slice(0, 2), slice(0, 2), sym_border),  # diagonal border self-block (no double mirror)
        (slice(0, 2), slice(0, 2), rng.normal(size=2)),  # 1D diagonal border self-block
        (slice(0, 2), slice(16, 19), rng.normal(size=(2, 3))),  # asymmetric border
        (slice(16, 19), slice(0, 2), rng.normal(size=(3, 2))),  # reverse asymmetric border
    ]
    for rows, cols, val in single_run_ops:
        total.add(rows, cols, val)
        dense_val = np.diag(val) if val.ndim == 1 else val
        full[rows, cols] += dense_val
        if rows != cols:
            full[cols, rows] += dense_val.T
    assert parts_calls[0] == 0

    # Misaligned partial effect slices (at != to) fall back cleanly to _parts.
    misaligned = ArrowSum(width, levels)
    mis_calls = parts_calls[0]
    misaligned.add(slice(3, 6), slice(12, 15), np.diag([1.0, 2.0, 3.0]))
    assert parts_calls[0] > mis_calls
    np.testing.assert_array_equal(misaligned.arrow().d[0, 1:4, 1], np.array([1.0, 2.0, 3.0]))

    # Spanning slice and whole self-block fall back cleanly to _parts.
    whole_sym = rng.normal(size=(width, width))
    whole_sym = 0.5 * (whole_sym + whole_sym.T)
    # Zero off-level-diagonal entries in the level blocks so it is a valid Arrow.
    for a, sl_a in enumerate(levels):
        for b, sl_b in enumerate(levels):
            blk = np.diag(np.diag(whole_sym[sl_a, sl_b]))
            whole_sym[sl_a, sl_b] = blk
    span_calls = parts_calls[0]
    total.add(slice(0, width), slice(0, width), whole_sym)
    full += whole_sym
    assert parts_calls[0] > span_calls

    np.testing.assert_allclose(total.arrow().toarray(), full, rtol=1e-13, atol=1e-13)

    # Exact border symmetry guard still fires on a non-symmetric diagonal border self-block.
    bad = ArrowSum(width, levels)
    bad.add(slice(0, 2), slice(0, 2), np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(RuntimeError, match="exact symmetry"):
        bad.arrow()


def test_serial_arrow_row_counts_preserves_dtype_and_consumers():
    """Compiled ``row_counts`` matches dense counts across k=1..3, NaN, -0.0, and q=0,
    preserves Arrow's float64 count dtype, and reaches all formation consumers without
    alias patching."""
    import superglm.solvers._structured.arrow as arrow_mod

    assert getattr(arrow_mod, "_strip_row_counts", None) is not None
    assert objective.row_counts is arrow_mod.row_counts
    assert certificate.row_counts is arrow_mod.row_counts
    assert solver_results.row_counts is arrow_mod.row_counts

    for build in (_arrow, _pair, _three_together):
        mat = build()
        c_mod = mat.C.copy()
        c_mod[0, 0, 0] = 0.0
        c_mod[0, 1, 0] = -0.0
        c_mod[0, 2, 0] = np.nan
        c_mod[0, 3, 0] = np.inf
        mat2 = mat._with(mat.A, c_mod, mat.d)
        got = row_counts(mat2)
        expected = np.count_nonzero(mat2.toarray(), axis=1)
        assert got.dtype == np.float64
        np.testing.assert_array_equal(got, expected.astype(np.float64))

    # Zero-border arrow (q == 0): row_counts, row_maxima, and column_totals match dense.
    zero_border = Arrow.at(
        np.zeros((0, 0), dtype=np.float64),
        np.zeros((2, 4, 0), dtype=np.float64),
        np.ascontiguousarray(np.repeat(np.array([[2.0, 0.0], [0.0, -3.0]])[:, None, :], 4, axis=1)),
        [0, 4],
    )
    zb_dense = zero_border.toarray()
    got_zb_counts = row_counts(zero_border)
    assert got_zb_counts.dtype == np.float64
    np.testing.assert_array_equal(got_zb_counts, np.count_nonzero(zb_dense, axis=1).astype(float))
    np.testing.assert_array_equal(zero_border.row_maxima(), np.max(np.abs(zb_dense), axis=1))
    np.testing.assert_array_equal(zero_border.column_totals(), np.sum(zb_dense, axis=0))

    # Signed column_totals retries pairwise NumPy on sequential overflow and propagates NaN/Inf.
    cancel_vals = np.array([1e308, 0.0, 1e308, -1e308, -1e308, 0.0, 0.0, 0.0], dtype=np.float64)
    cancel_c = np.zeros((1, 8, 8), dtype=np.float64)
    cancel_c[0, 0, :] = cancel_vals
    cancel_c[0, :, 0] = cancel_vals
    cancel_arrow = Arrow.at(
        np.zeros((8, 8), dtype=np.float64),
        cancel_c,
        np.zeros((1, 8, 1), dtype=np.float64),
        [8],
    )
    with np.errstate(over="ignore"):
        got_cancel = cancel_arrow.column_totals()
        ref_cancel = np.empty(len(cancel_arrow), dtype=np.float64)
        ref_cancel[cancel_arrow.small_indices] = np.sum(cancel_arrow.A, axis=0) + np.sum(
            cancel_arrow.C, axis=(0, 1)
        )
        ref_cancel[cancel_arrow.structured_indices] = np.sum(cancel_arrow.d, axis=2) + np.sum(
            cancel_arrow.C, axis=2
        )
    np.testing.assert_array_equal(got_cancel, ref_cancel)
    assert got_cancel[8] == 0.0
    nan_c = cancel_c.copy()
    nan_c[0, 1, 2] = np.nan
    nan_c[0, 3, 4] = -np.inf
    nan_arrow = cancel_arrow._with(cancel_arrow.A, nan_c, cancel_arrow.d)
    with np.errstate(over="ignore", invalid="ignore"):
        got_nan = nan_arrow.column_totals()
        ref_nan = np.empty(len(nan_arrow), dtype=np.float64)
        ref_nan[nan_arrow.small_indices] = np.sum(nan_arrow.A, axis=0) + np.sum(
            nan_arrow.C, axis=(0, 1)
        )
        ref_nan[nan_arrow.structured_indices] = np.sum(nan_arrow.d, axis=2) + np.sum(
            nan_arrow.C, axis=2
        )
    np.testing.assert_array_equal(got_nan, ref_nan)


def test_serial_arrow_row_maxima_nan_and_equilibrated_division_association():
    """Compiled ``row_maxima`` propagates NaN in C/A/d identically to NumPy (never dropping
    NaN), and compiled ``_equilibrated`` preserves exact ``C / (large * small)`` division
    association without reciprocal underflow reassociation."""
    import superglm.solvers._structured.arrow as arrow_mod

    assert getattr(arrow_mod, "_strip_row_maxima", None) is not None
    assert getattr(arrow_mod, "_scale_strip_and_abs_totals", None) is not None

    # 1. NaN in C must propagate to BOTH its level row and its border column, even beside +inf.
    mat = _pair()
    c_nan = mat.C.copy()
    c_nan[0, 2, 1] = np.nan
    c_nan[0, 2, 0] = np.inf
    c_nan[1, 4, 1] = np.inf
    mat_nan = mat._with(mat.A, c_nan, mat.d)
    got_max = mat_nan.row_maxima()
    ref_max = np.max(np.abs(mat_nan.toarray()), axis=1)
    assert np.isnan(got_max[mat_nan.small_indices[1]])
    assert np.isnan(got_max[mat_nan.structured_indices[0, 2]])
    np.testing.assert_array_equal(got_max, ref_max)

    # 2. Extreme-scale exact division association: large=1e-300, small=1e300, C=1e-200 -> 1e-200,
    # plus underflowing unit*small == 0.0 (error_model="numpy" produces inf/nan, never ZeroDivisionError).
    c_ext = np.array([[[1e-200, 0.0, 1.0, np.nan, 1.0]]], dtype=np.float64)
    large_ext = np.array([[1e-300]], dtype=np.float64)
    small_ext = np.array([1e300, 0.0, 0.0, 1.0, 1e-300], dtype=np.float64)
    scaled_c, _, _ = arrow_mod._scale_strip_and_abs_totals(c_ext, large_ext, small_ext)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ref_c = c_ext / (large_ext[..., None] * small_ext)
    assert scaled_c[0, 0, 0] == 1e-200
    assert np.isinf(scaled_c[0, 0, 4])
    np.testing.assert_array_equal(scaled_c, ref_c)

    # Malformed strip shape must raise ValueError instead of out-of-bounds native indexing.
    bad_strip = Arrow(
        A=np.array([[1.0]]),
        C=np.ones((1, 1, 2), dtype=np.float64),
        d=np.array([[[1.0]]]),
        small_indices=np.array([0], dtype=np.intp),
        structured_indices=np.array([[1]], dtype=np.intp),
    )
    with pytest.raises(ValueError, match="arrow strip shape"):
        arrow_mod._equilibrated(bad_strip)

    # Full _equilibrated parity on extreme diagonal ratio (1e-300 vs 1e300 -> scales 1e-150, 1e150)
    # and NaN propagation into the returned 1-norm.
    a_ext = np.array([[1e300, 0.0], [0.0, 1.0]], dtype=np.float64)
    # Single effect k=1, L=2, q=2
    c_arr = np.array([[[1e-200, 2.0], [3.0, 4.0]]], dtype=np.float64)
    d_arr = np.array([[[1e-300], [1.0]]], dtype=np.float64)
    ext_arrow = Arrow.at(a_ext, c_arr, d_arr, [2])
    scale, eq, norm = arrow_mod._equilibrated(ext_arrow)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ref_eq = ext_arrow.scaled(scale)
        ref_norm = float(np.max(abs(ref_eq).column_totals()))
    assert eq.C[0, 0, 0] == 1e-200
    np.testing.assert_array_equal(eq.C, ref_eq.C)
    assert norm == pytest.approx(ref_norm, rel=1e-14)

    # NaN in C must propagate into equilibrated norm (never hidden by Python max(1.0, nan)).
    c_arr_nan = c_arr.copy()
    c_arr_nan[0, 1, 1] = np.nan
    _, _, nan_norm = arrow_mod._equilibrated(Arrow.at(a_ext, c_arr_nan, d_arr, [2]))
    assert math.isnan(nan_norm)
