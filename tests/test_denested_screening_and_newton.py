"""Unit tests for the de-nested screening and Newton endgame helpers."""

from __future__ import annotations

import ast
import gc
import inspect
import weakref
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from superglm import SuperGLM
from superglm.distributional.smoothing import newton
from superglm.features import Categorical, Numeric, Spline
from superglm.model import screening_ops


def _nested_defs_and_nonlocals(obj) -> tuple[list[str], int]:
    """Return nested function names inside any function/method of ``obj`` and nonlocal count."""
    tree = ast.parse(inspect.getsource(obj))
    root = tree.body[0]
    nested: list[str] = []
    nonlocals = 0
    if isinstance(root, ast.ClassDef):
        functions = [
            node for node in root.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        ]
    else:
        assert isinstance(root, ast.FunctionDef | ast.AsyncFunctionDef)
        functions = [root]
    for fn_node in functions:
        for node in ast.walk(fn_node):
            if node is fn_node:
                continue
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                nested.append(f"{fn_node.name}.{node.name}")
            elif isinstance(node, ast.Nonlocal):
                nonlocals += 1
    return nested, nonlocals


def test_screen_interactions_and_run_newton_endgame_have_no_nested_closures():
    """Orchestrators and extracted runner classes stay flat with zero nested defs or nonlocals."""
    for target in (
        screening_ops.screen_interactions,
        screening_ops._MarginStore,
        screening_ops._InteractionScreener,
        newton.run_newton_endgame,
        newton._EndgameLoopState,
        newton._NewtonEndgame,
    ):
        nested, nonlocals = _nested_defs_and_nonlocals(target)
        assert nested == [], f"{target.__name__} gained nested closures: {nested}"
        assert nonlocals == 0, f"{target.__name__} gained nonlocal state"


def test_endgame_loop_state_provenance_and_curvature_memory_lifecycle():
    """``_EndgameLoopState`` resets curvature memory on provenance switches and stops on two."""
    state: Any = SimpleNamespace(lambdas={"a": 1.0}, objective=10.0, face=None)
    matched_step: Any = SimpleNamespace(
        accepted=True,
        lambdas_after={"a": 1.0},
        objective_after=10.0,
        objective_before=12.5,
    )
    loop = newton._EndgameLoopState.from_initial(state, [matched_step], remaining=5)
    assert loop.previous_objective == 12.5
    assert loop.accepted_count == 1
    assert loop.remaining == 5

    unmatched_loop = newton._EndgameLoopState.from_initial(state, [], remaining=3)
    assert unmatched_loop.previous_objective == 10.0
    assert unmatched_loop.accepted_count == 0

    loop.previous = cast(Any, SimpleNamespace(provenance=("a",)))
    loop.previous_rho = np.array([0.0])
    loop.previous_gradient = np.array([1.0])
    loop.inverse_memory = np.eye(1)
    loop.last_good_hessian = np.eye(1)
    loop.memory_reusable = True
    loop.last_exact_positive_definite = True

    assert loop.record_provenance(cast(Any, SimpleNamespace(provenance=("b",)))) is False
    assert loop.consecutive_provenance_changes == 1
    assert loop.previous_rho is None
    assert loop.previous_gradient is None
    assert loop.inverse_memory is None
    assert loop.last_good_hessian is None
    assert loop.memory_reusable is False
    assert loop.last_exact_positive_definite is None

    # A second consecutive switch triggers the unresolved exit signal.
    assert loop.record_provenance(cast(Any, SimpleNamespace(provenance=("c",)))) is True
    assert loop.consecutive_provenance_changes == 2

    # Matching provenance resets the counter.
    assert loop.record_provenance(cast(Any, SimpleNamespace(provenance=("a",)))) is False
    assert loop.consecutive_provenance_changes == 0


def test_endgame_loop_state_secant_update_and_penalty_contraction_latch():
    """``_EndgameLoopState.update_secant`` updates BFGS memory and latches B-step refutation."""
    state: Any = SimpleNamespace(lambdas={"a": 1.0}, objective=5.0, face=None)
    loop = newton._EndgameLoopState.from_initial(state, [], remaining=4)
    loop.inverse_memory = np.eye(1)
    loop.previous_rho = np.array([0.0])
    loop.previous_gradient = np.array([-2.0])
    loop.stepped_on_penalty = True

    # Halving the directional gradient keeps B unrefuted and updates BFGS memory.
    contracted = loop.update_secant(np.array([1.0]), np.array([-1.0]))
    assert contracted is True
    assert loop.penalty_refuted is False
    assert np.allclose(loop.inverse_memory, np.array([[1.0]]))

    # Failing to halve the directional gradient refutes B and latches until an exact pass.
    loop.previous_rho = np.array([1.0])
    loop.previous_gradient = np.array([-1.0])
    contracted = loop.update_secant(np.array([2.0]), np.array([-0.8]))
    assert contracted is False
    assert loop.penalty_refuted is True

    # A subsequent contracting step does not clear the refutation latch on its own.
    loop.previous_rho = np.array([2.0])
    loop.previous_gradient = np.array([-0.8])
    assert loop.update_secant(np.array([3.0]), np.array([-0.1])) is True
    assert loop.penalty_refuted is True


def test_run_newton_endgame_releases_entry_gradient_during_run(monkeypatch):
    """Wrapper releases its ``entry`` reference once handed to ``_NewtonEndgame``."""

    class _TrackedWorkspace:
        pass

    class _StopRunError(Exception):
        pass

    live_during_run: list[bool] = []
    entry_ws = _TrackedWorkspace()
    ws_ref = weakref.ref(entry_ws)
    other_fit = object()
    state_fit = SimpleNamespace(resolved_chunk_size=None)
    state: Any = SimpleNamespace(
        lambdas={"a": 1.0},
        fit=state_fit,
        objective=1.0,
        face=None,
        evidence=SimpleNamespace(components=(), update=None),
        terminal_fit_index=0,
    )
    entry_holder: list[Any] = [
        newton.EntryGradient(
            fit=cast(Any, other_fit),
            derivatives=cast(Any, SimpleNamespace()),
            dense=(),
            workspace=cast(Any, entry_ws),
        )
    ]
    entry_ref = weakref.ref(entry_holder[0])
    del entry_ws

    def _check_released(self) -> Any:
        gc.collect()
        live_during_run.append(entry_ref() is not None or ws_ref() is not None)
        raise _StopRunError

    monkeypatch.setattr(newton, "_derivative_matrices", lambda *args, **kwargs: ())
    monkeypatch.setattr(newton._NewtonEndgame, "run", _check_released)

    config: Any = SimpleNamespace(
        outer="efs+newton",
        newton_hessian="exact",
        stationarity_tolerance=1e-6,
        tolerance=1e-4,
        max_newton_iterations=3,
        max_iterations=3,
        objective_tolerance=1e-8,
    )
    solver_config: Any = SimpleNamespace(tol=1e-8)

    with pytest.raises(_StopRunError):
        newton.run_newton_endgame(
            cast(Any, None),
            cast(Any, None),
            np.zeros(1),
            cast(Any, None),
            state=state,
            solver_config=solver_config,
            efs_config=config,
            chunk_size=None,
            phase_recorder=None,
            reuse_session=cast(Any, None),
            history=[],
            coefficient_fits=[],
            entry=entry_holder.pop(),
        )

    assert live_during_run == [False]


def test_screening_budget_helpers_and_binnable_tie_break():
    """Promoted screening budget gates and label tie-breakers match their exact thresholds."""
    assert screening_ops._within_budget(100, 10, 10, 4, 4) is True
    assert screening_ops._within_budget(100, 11, 10, 4, 4) is False
    assert screening_ops._numeric_margin_within_budget(100, 8) is True
    assert screening_ops._numeric_margin_within_budget(100, 9) is False
    assert screening_ops._within_cubic_budget(5_000_000, 1709, False) is True
    assert screening_ops._within_cubic_budget(5_000_000, 1710, False) is False
    assert screening_ops._within_cubic_budget(5_000_000, 1357, True) is True
    assert screening_ops._within_cubic_budget(5_000_000, 1358, True) is False
    assert screening_ops._within_structured_budget(100, 4, 4) is True
    assert screening_ops._within_structured_budget(100, 4, 5) is False
    assert screening_ops._within_structured_cells(100, 10, 10, 6) is True
    assert screening_ops._within_structured_cells(100, 10, 10, 7) is False

    assert screening_ops._sort_binnable([(10, "a"), (10, "b"), (20, "c")]) == [
        (20, "c"),
        (10, "b"),
        (10, "a"),
    ]
    assert screening_ops._sort_binnable([(10, 0), (10, "z")]) == [(10, "z"), (10, 0)]


def test_margin_store_caches_features_and_rejects_nonfinite_prefetch():
    """``_MarginStore`` caches shared features across pairs and validates eagerly on prefetch."""
    rng = np.random.default_rng(17)
    n = 120
    df = pd.DataFrame(
        {
            "x1": rng.uniform(0.0, 1.0, n),
            "x2": rng.uniform(0.0, 1.0, n),
            "g": rng.choice(["a", "b", "c"], n),
            "z": rng.normal(size=n),
        }
    )
    y = rng.normal(loc=np.sin(2.0 * df["x1"]) + 0.5 * df["z"], scale=0.4, size=n)
    model = SuperGLM(
        family="gaussian",
        features={
            "x1": Spline(n_knots=4),
            "x2": Spline(n_knots=4),
            "g": Categorical(),
            "z": Numeric(),
        },
    )
    model.fit_reml(df, y)

    from superglm._frame import as_eager_frame

    margin_kinds = {"x1": "spline", "x2": "spline", "g": "categorical", "z": "numeric"}
    store = screening_ops._MarginStore(model, as_eager_frame(df), margin_kinds, screen_bins=32)
    store.attach_geometry(np.ones(n, dtype=np.float64))
    store.prefetch_pairs([("x1", "x2"), ("x1", "g"), ("z", "g")])

    menu_first, pen_first = store.spline_marginal("x1", False, False)
    menu_second, pen_second = store.spline_marginal("x1", False, False)
    assert menu_first is menu_second
    assert pen_first is pen_second

    # Re-attaching geometry invalidates cached supports and marginals.
    store.attach_geometry(np.full(n, 2.0, dtype=np.float64))
    menu_after, _ = store.spline_marginal("x1", False, False)
    assert menu_after is not menu_first

    bad_df = df.copy()
    bad_df.loc[0, "x1"] = np.nan
    bad_store = screening_ops._MarginStore(
        model, as_eager_frame(bad_df), margin_kinds, screen_bins=32
    )
    with pytest.raises(ValueError, match="finite covariates"):
        bad_store.prefetch_pairs([("x1", "g")])
