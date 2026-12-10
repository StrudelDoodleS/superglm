"""A random effect of many levels is eliminated first in a SuperLSS fit's smoothing search.

Its block of the curvature is diagonal, so the search, its rounds and its Newton finish, keeps
the matrix as an arrow (``superglm.solvers._structured.arrow``) instead of a full array. The fit
must not change: the same rounds, steps, stop and answers, the same rank decisions on hard
matrices. It forms no full array: one that is read afterwards is formed then.
"""

import math
import pickle
import threading
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm.distributional.results.solver as solver_results
import superglm.distributional.solver._joint_tables as joint_tables
import superglm.distributional.solver.certificate as certificate
import superglm.distributional.solver.chunks as chunks
import superglm.distributional.solver.curvature as curvature
import superglm.solvers.rank as rank
from superglm import Constraint, GammaLS, NegativeBinomialLS, SuperLSS, TweedieLSS, re, s, ti
from superglm._frame import as_eager_frame
from superglm._group_matrix._group_matrix_algebra import PassFactors
from superglm._group_matrix._group_matrix_core import RandomEffectGroupMatrix
from superglm._row_arrays import is_frozen
from superglm.distributional.layout import build_stacked_layout
from superglm.distributional.model import fit_dense_distributional
from superglm.distributional.posterior import link_standard_errors, posterior_draws
from superglm.distributional.predictor import Predictor, compile_predictors
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.smoothing import initialization, loop, newton
from superglm.distributional.smoothing.derivatives import laml_derivatives, laml_pass_inputs
from superglm.distributional.solver.assembly import GroupedGeometryAccumulator
from superglm.distributional.solver.binned_rows import BinnedRows
from superglm.distributional.terms import summary_table
from superglm.distributional.weights import WeightContract
from superglm.features import RandomEffect, Spline
from superglm.reml.efs_update import EFSComponentState, wood_fasiolo_update
from superglm.solvers._structured.arrow import (
    Arrow,
    ArrowInverse,
    ArrowRank,
    ArrowSum,
    _Factor,
    decompose_arrow,
    frobenius_norm,
    largest_column_norm,
    principal_block,
    proved_indefinite,
    quadratic_forms,
    raised,
    retained_form,
    row_counts,
    row_maxima,
    square_trace,
)
from superglm.types import LambdaPolicy

from ._distributional_weights import resolved_prior
from .test_distributional_endpoint_laml import _UnitGaussian

LEVELS = 60
ROWS = 5000


def _book():
    rng = np.random.default_rng(11)
    x, g = rng.uniform(size=ROWS), rng.integers(LEVELS, size=ROWS)
    mean = np.exp(0.4 * np.sin(5 * x) + 0.35 * rng.normal(size=LEVELS)[g])
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
    names = [f"g{level:02d}" for level in g]
    region = [f"r{level % 3}" for level in g]
    noise = np.random.default_rng(5).uniform(size=ROWS)
    columns = {"x": x, "twin": x, "g": names, "h": names[::-1], "region": region, "noise": noise}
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
                handed.append((self.levels, Arrow.conversions, len(self.history)))
                hand_over(self)

            patched.setattr(loop._SmoothingSearch, "_hand_over", counted)
            before = Arrow.conversions
            fitted.append(_fit(model(), **options))
            formed.append((before, handed, Arrow.conversions))
    return fitted, formed


@pytest.fixture(scope="module")
def both():
    return _both_ways()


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
    assert a.converged and a.newton_iterations == b.newton_iterations == 2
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
    assert all(levels is None for levels, _formed, _rows in kept)
    ((levels, at_the_end, rows),) = handed
    assert levels is not None and rows == len(smoothing.history)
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


def _placed(case):
    curve, effect = s("x", k=8), re("g")
    if case == "one parameter":
        return _OneParameter()
    if case == "three parameters":
        family = TweedieLSS()
        return SuperLSS(family, family.mu(curve, effect), family.phi(), family.p(), discrete=True)
    if case == "surface":
        return _model(mean=[curve, s("noise", k=5), effect, ti("x", "noise", n_knots=(2, 2))])
    return _model(
        mean={"first": [effect, curve], "second parameter": [curve]}.get(case, [curve, effect]),
        theta=[s("x", k=5), effect] if case == "second parameter" else None,
    )


@pytest.mark.parametrize(
    "case", ["one parameter", "first", "last", "second parameter", "three parameters", "surface"]
)
def test_a_fit_is_read_as_full_matrices_are(case):
    """Its EDF, standard errors and tests from the arrow, and the array that is read in full.

    Kills a block of the inverse left out of a row's standard error, the strip's share out of an
    EDF, a predictor's block taken at another's coefficients, and a reader that forms an array.
    """
    models, (_, (before, _handed, after)) = _both_ways(lambda: _placed(case), max_reml_iter=4)
    full, arrow = (model._model for model in models)
    left, right = full.inference, arrow.inference
    assert isinstance(vars(right)["covariance"], ArrowInverse)
    np.testing.assert_allclose(right.coefficient_edf, left.coefficient_edf, atol=1e-9)
    assert dict(right.term_edf) == pytest.approx(dict(left.term_edf), abs=1e-9)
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
        np.abs(drawn - arrow.prediction_coefficients) < 6.0 * np.sqrt(np.diag(left.covariance))
    )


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
        if self.levels is not None:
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


@pytest.mark.parametrize(("case", "formed"), [("gradient", 0), ("rows", 1), ("hessian", 1)])
def test_a_finish_differentiates_as_on_full_matrices(case, formed, monkeypatch):
    """The gradient, its certificate and the step's Hessian, beside a straight line's columns.

    The rows read the inverse where the tables decline them, and the exact Hessian multiplies
    by it: each forms it once. Kills a trace, a leverage or the mode's response that leaves out
    the strip, the levels' variances or the block between two levels.
    """
    caught = _handed_to_the_finish(
        monkeypatch, _model(mean=[s("x", k=8), "noise", re("g")], theta=[s("x", k=5), "noise"])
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
    assert ("penalty" in vars(effect)) == (case == "hessian")  # an identity of levels by levels
    found, expected = passes
    for name in ("gradient", "gradient_certificate", "score_term", "penalty_hessian"):
        np.testing.assert_allclose(getattr(found, name), getattr(expected, name), rtol=1e-9)
    if case == "hessian":
        np.testing.assert_allclose(found.hessian, expected.hessian, rtol=1e-9)
        np.testing.assert_allclose(
            found.hessian_certificate, expected.hessian_certificate, rtol=1e-6
        )


@pytest.mark.parametrize("share", [0.98, 1.02])
def test_a_step_is_admitted_as_on_full_matrices(share):
    """On either side of the penalty whose half the data cancel in a direction of the levels.

    Kills a test that reads the levels' diagonal alone, which each side passes.
    """
    matrix = _arrow()
    full = matrix.toarray()
    inverse = np.linalg.inv(full)[matrix.levels, matrix.levels]
    penalty = np.zeros(len(full))
    penalty[matrix.levels] = share * 2.0 / np.linalg.eigvalsh(inverse)[-1]
    answers = []
    for kept, found in ((matrix, decompose_arrow(matrix)), (full, rank.decompose_gram(full))):
        fit = SimpleNamespace(
            coefficient_face=None,
            terminal_rank=found,
            terminal_penalized_curvature=kept,
            terminal_data_curvature=raised(kept, -penalty),
        )
        answers.append(newton._admits_penalty_hessian(fit))
    assert (2.0 * matrix.d - penalty[matrix.levels]).min() > 0.0
    assert answers == [share < 1.0] * 2


def test_a_stalled_finish_leaves_the_search_on_its_arrow(monkeypatch):
    """An early finish that stalls on both Hessians, the rounds after it and a second finish.

    The one array is the exact Hessian's inverse. Kills full matrices kept, or formed, once a
    finish is rewound.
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
    assert len(finishes[1]) == 3 and min(finishes[1]) > 0 and finishes[0] == finishes[1]
    ((levels, at_the_end, rows),) = handed
    assert levels is not None and rows == len(b.history)
    assert at_the_end == after == before + 1


def test_a_pressed_cap_is_assessed_on_full_matrices(monkeypatch):
    """A curve of noise goes to its cap: its face, and the fits after it, are the full matrices'.

    Kills a face built on an arrow.
    """
    assessed = []
    original = loop._try_joint_exact_face

    def seen(*args, **kwargs):
        assessed.append(type(kwargs["current_fit"].penalty))
        return original(*args, **kwargs)

    monkeypatch.setattr(loop, "_try_joint_exact_face", seen)
    (full, arrow), (_, (before, handed, after)) = _both_ways(
        lambda: _model(theta=[s("x", k=5), s("noise", k=6)])
    )
    _a, b = _assert_the_same_search(full, arrow)
    assert b.terminal_fit.coefficient_face.component_names == ("theta:noise#wiggle",)
    assert assessed == [np.ndarray] * 2
    (levels, at_the_cap, rows), *later = handed
    assert levels is not None and at_the_cap == before and rows < len(b.history)
    assert later and all(again is None for again, _formed, _rows in later)
    assert before < after <= before + 4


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


# The choice.

SHAPED = [s("x", k=8, constraint=Constraint.fit.increasing), re("g")]


@pytest.mark.parametrize(
    "case",
    ["chosen", "fewer", "two", "both parameters", "unbinned", "shape rule", "tables", "fisher",
     "history", "other penalty"],
)  # fmt: skip
def test_the_layout_decides_which_matrices_a_search_keeps(case, monkeypatch):
    """Kills an arrow for any layout or fit that the choice leaves to full matrices."""
    threshold = LEVELS + 1 if case == "fewer" else LEVELS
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
        chosen.append((original(layout, *args, **options), layout.term_slices.get("mean:g")))
        raise InterruptedError

    monkeypatch.setattr(loop, "large_effect", choosing)
    model = {
        "two": lambda: _model(mean=[s("x", k=8), re("g"), re("h")]),
        "both parameters": lambda: _model(theta=[re("g")]),
        "shape rule": lambda: _model(mean=SHAPED),
    }.get(case, _model)()
    if case == "tables":
        monkeypatch.setattr(chunks, "AUTO_CONTRACTION_MEMORY_BYTES", 2**10)
    with pytest.raises(InterruptedError):
        _fit(model, **({"retain_history_rows": True} if case == "history" else {}))
    (levels, effect) = chosen[0]
    assert levels == (effect if case == "chosen" else None)


def test_a_random_effect_alone_keeps_full_matrices(monkeypatch):
    """No other coefficient leaves the levels without a border. Kills an arrow for it."""
    monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", LEVELS)
    frame, y = _book()
    parameters = _UnitGaussian().parameters
    for intercept, chosen in ((False, None), (True, slice(1, LEVELS + 1))):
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


def _arrow(seed=3, level_penalty=0.4):
    return Arrow.at(*_parts(seed, level_penalty), FIRST)


def _intercept():
    """A random effect of small penalty beside an intercept alone: nearly singular, mostly in its levels."""
    counts = _parts(level_penalty=0.0)[2]
    return Arrow.at(np.array([[counts.sum()]]), counts[:, None], counts + 1e-3, 0)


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
    return Arrow.at(border, strip, diagonal, FIRST)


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
    ],
)
def test_a_rank_is_decided_as_the_full_matrix_decides_it(case, expected):
    """The arrow's answer is the Cholesky shortcut's, or no answer where that has none.

    Kills accepting a pivot that is not positive, in a level or the border, and refusing a
    matrix that no Cholesky proves indefinite.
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


def test_a_factor_gives_the_full_matrix_s_numbers():
    """Kills leaving the border, or the strip's share of a level, out of the inverse's trace."""
    matrix = _arrow()
    full = matrix.toarray()
    found, reference = decompose_arrow(matrix), rank.decompose_gram(full)
    assert (found.rank, found.method) == (reference.rank, reference.method)
    assert found.log_pdet == pytest.approx(reference.log_pdet, rel=1e-13)
    assert found.cutoff == pytest.approx(reference.cutoff, rel=1e-13)
    scale = np.sqrt(np.diag(full))
    equilibrated = full / np.outer(scale, scale)
    norm, trace = np.linalg.norm(equilibrated, 1), np.trace(np.linalg.inv(equilibrated))
    assert found.pre_truncation_condition == pytest.approx(math.sqrt(norm * trace), rel=1e-12)
    rhs = np.random.default_rng(0).normal(size=(len(full), 2))
    np.testing.assert_allclose(found.solve(rhs), np.linalg.solve(full, rhs), rtol=1e-11)
    np.testing.assert_allclose(found.solve(rhs[:, 0]), np.linalg.solve(full, rhs[:, 0]), rtol=1e-11)
    inverse = np.linalg.inv(full)
    np.testing.assert_allclose(np.asarray(found.pseudo_inverse()), inverse, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(found.pseudo_inverse().diagonal(), np.diag(inverse), rtol=1e-11)
    for values in (rhs, rhs[:, 0]):
        np.testing.assert_allclose(found.pseudo_inverse() @ values, inverse @ values, rtol=1e-9)
    squares = np.sum(inverse[matrix.levels, matrix.levels] ** 2)
    assert found.pseudo_inverse().level_squares() == pytest.approx(squares, rel=1e-11)
    others = np.array([0, FIRST + COUNT, FIRST + COUNT + 1])
    np.testing.assert_allclose(
        found.pseudo_inverse()[matrix.levels, others], inverse[matrix.levels][:, others], rtol=1e-9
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
    rows = rng.normal(size=(40, len(full)))
    rows[:, matrix.levels] = np.eye(COUNT)[rng.integers(COUNT, size=40)]
    rows[0, matrix.levels] = rng.normal(size=COUNT)  # a row of several levels
    for columns in (
        slice(0, len(full)), slice(0, FIRST + COUNT), slice(FIRST, len(full)), slice(0, FIRST)
    ):  # fmt: skip
        block, expected = principal_block(inverse, columns), full[columns, columns]
        np.testing.assert_array_equal(np.asarray(block), expected)
        np.testing.assert_allclose(
            quadratic_forms(block, rows[:, columns]),
            quadratic_forms(expected, rows[:, columns]),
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
    levels = principal_block(inverse, matrix.levels)
    eigenvalues = np.linalg.eigvalsh(np.asarray(levels))
    values = rng.normal(size=COUNT)
    cut = 1.01 * eigenvalues[1] / eigenvalues[-1]
    for tolerance, left in ((1e-9, COUNT), (cut, COUNT - 2)):
        form, held = retained_form(levels, values, tolerance)
        expected, reference = retained_form(np.asarray(levels), values, tolerance)
        assert held == reference == left
        assert form == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("times_the_smallest", [0.5, 0.99, 1.01, 2.0, 1e6])
def test_a_rank_is_certified_where_the_full_matrix_s_is(times_the_smallest):
    """A bound on the matrix's forming error past its smallest eigenvalue certifies nothing.

    Kills: factoring the unshifted matrix, and a shifted level pivot that is not positive.
    """
    matrix = _arrow()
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
    ):
        found = decompose_arrow(hard)
        matrix = found.cholesky_factor.matrix.toarray()
        norm, frobenius = (np.linalg.norm(np.linalg.inv(matrix), ord=kind) for kind in (2, "fro"))
        assert norm <= found.inverse_norm_bound() <= 1.02 * frobenius


@pytest.mark.parametrize("size", [0.2, 0.95, 1.1, 5.0])
def test_a_stationary_fit_is_proved_as_on_the_full_matrix(size):
    """The Newton decrement's certificate on either side of its limit."""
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
    assert Arrow.conversions == before


def test_an_arrow_reads_as_its_array():
    """Kills a row, a column's sum or a norm that misses the strip or the levels."""
    border, strip, diagonal = _parts()
    matrix = Arrow.at(border, 3.0 * strip, diagonal, FIRST)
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
    rows, columns, entries = matrix.entries()
    for found, expected in zip((rows, columns), np.nonzero(full), strict=True):
        np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(entries, full[rows, columns])


def test_blocks_add_up_to_the_sum_of_arrays():
    """A block within the levels, across them and beside them, and one that spans all three.

    Kills adding a block's mirror twice, or not at all.
    """
    rng = np.random.default_rng(6)
    matrix = _arrow()
    width, levels = len(matrix), matrix.levels
    total, full = ArrowSum(width, levels), np.zeros((width, width))
    own = np.asarray(matrix)
    across = rng.normal(size=(COUNT, 2))
    beside = rng.normal(size=(2, 3))
    diagonal = rng.normal(size=COUNT)
    after = slice(levels.stop, levels.stop + 2)
    for rows, columns, value in (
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


@pytest.mark.parametrize("by_the_tables", [True, False])
def test_an_assembly_publishes_the_arrow_of_the_full_curvature(by_the_tables, both, monkeypatch):
    """The joint tables' blocks, and the whole blocks of rows at the edge of float64's range."""
    state = both[0][0]._model.fit_state
    layout, levels = state.layout, state.layout.term_slices["mean:g"]
    curvatures = []
    for kept in (None, levels):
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
    assert isinstance(arrow.penalized_curvature, Arrow)
    for name in ("score_data", "score_penalized", "data_curvature", "penalty"):
        np.testing.assert_array_equal(np.asarray(getattr(arrow, name)), getattr(full, name))


def test_a_round_reads_an_arrow_s_inverse_by_blocks():
    """Kills a trace over the levels that leaves the strip's share out of their variances."""
    matrix = _arrow()
    inverse = np.linalg.inv(matrix.toarray())
    beta = np.random.default_rng(5).normal(size=len(matrix))
    components = (
        EFSComponentState.identity(
            "g", matrix.levels, rank=float(COUNT), lambda_value=2.0, policy=LambdaPolicy.estimate()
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
