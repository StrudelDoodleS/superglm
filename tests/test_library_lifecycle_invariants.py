"""Regression tests for library lifecycle invariants (REML stop reasons, SuperLSS, sklearn)."""

from __future__ import annotations

import ast
import warnings
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

import superglm as sg
from superglm import ConvergenceWarning, GaussianLS, SuperGLMClassifier, SuperGLMRegressor, SuperLSS
from superglm.diagnostics.convergence import (
    _REML_CONVERGED_REASONS,
    _REML_REASON_TEXT,
    reml_nonconvergence_message,
)
from superglm.editor.diagnose import _stop_text
from superglm.features.numeric import Numeric
from superglm.ncv.result import STOP_REASONS, StopReason
from superglm.reml.result import REMLResult

_SRC = Path(__file__).resolve().parents[1] / "src" / "superglm"


def _string_literals_written_to(path: Path, target_name: str) -> set[str]:
    """Collect string literals assigned or passed as keyword ``target_name`` in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        value = None
        if isinstance(node, ast.Assign):
            names = [
                t.id if isinstance(t, ast.Name) else t.attr
                for t in node.targets
                if isinstance(t, (ast.Name, ast.Attribute))
            ]
            if target_name in names:
                value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target = node.target
            name = (
                target.id
                if isinstance(target, ast.Name)
                else target.attr
                if isinstance(target, ast.Attribute)
                else None
            )
            if name == target_name:
                value = node.value
        elif isinstance(node, ast.keyword) and node.arg == target_name:
            value = node.value
        if value is not None:
            for sub in ast.walk(value):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    found.add(sub.value)
    return found


def _classify_dead_feasible_returns(path: Path) -> set[str]:
    """Collect string literals returned by ``classify_dead_feasible_exit``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "classify_dead_feasible_exit":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Return)
                    and isinstance(sub.value, ast.Constant)
                    and isinstance(sub.value.value, str)
                ):
                    found.add(sub.value.value)
    return found


def test_reml_termination_reasons_covered_by_writers_and_reader_tables():
    """Every REML termination reason written in production is in the Literal vocabulary
    and is worded accurately by both diagnostics/convergence.py and editor/diagnose.py."""
    written = (
        _string_literals_written_to(_SRC / "reml" / "direct.py", "termination_reason")
        | _string_literals_written_to(_SRC / "reml" / "discrete.py", "termination_reason")
        | _string_literals_written_to(_SRC / "model" / "fit_state.py", "termination_reason")
        | _classify_dead_feasible_returns(_SRC / "reml" / "convergence.py")
    )
    assert written
    # Check reader wording first so missing prose (such as mean_space_boundary) or
    # None-round formatting fails on unfixed code with AssertionError.
    assert "at or near the boundary" in _stop_text("mean_space_boundary")
    assert "None" not in _stop_text("max_iter", ncv=True)

    from superglm.reml.result import (
        REML_TERMINATION_REASONS,
        REMLTerminationReason,
        _NCVStopReason,
    )

    assert REML_TERMINATION_REASONS == frozenset(get_args(REMLTerminationReason.__value__))
    assert frozenset(get_args(_NCVStopReason.__value__)) == frozenset(get_args(StopReason))
    assert written <= REML_TERMINATION_REASONS

    # diagnostics/convergence.py accounts for every non-presolve reason explicitly.
    explicit_convergence = (
        _REML_CONVERGED_REASONS
        | set(_REML_REASON_TEXT)
        | {
            "bootstrap_uncertified",
            "coefficients_revised",
            "start_objective_tolerance",
        }
    )
    assert REML_TERMINATION_REASONS <= explicit_convergence

    for reason in (
        REML_TERMINATION_REASONS
        - _REML_CONVERGED_REASONS
        - {
            "coefficients_revised",
            "start_objective_tolerance",
        }
    ):
        res = REMLResult(
            lambdas={},
            pirls_result=None,
            n_reml_iter=2,
            converged=False,
            termination_reason=reason,
        )
        msg = reml_nonconvergence_message(res)
        assert msg is not None
        assert f"because termination_reason={reason!r}" not in msg

    # editor/diagnose.py words every REML and NCV stop instead of falling back to respelling.
    for reason in REML_TERMINATION_REASONS:
        assert _stop_text(reason) != reason.replace("_", " "), reason
    for reason in (*get_args(StopReason), "coefficients_revised"):
        if reason != "coefficients_revised":
            assert reason in STOP_REASONS
        assert _stop_text(reason, ncv=True) != reason.replace("_", " "), reason


def test_superlss_convergence_warning_as_error_installs_matching_fit_settings():
    """A ConvergenceWarning raised as an error during SuperLSS.fit_reml replaces the
    model, fit_settings, phase snapshot and training frame together."""
    rng = np.random.default_rng(7)
    x1 = rng.uniform(0.0, 1.0, size=120)
    X1 = pd.DataFrame({"x": x1})
    y1 = 2.0 + np.sin(2.0 * np.pi * x1) + rng.normal(0.0, 0.3, size=120)
    x2 = rng.uniform(0.0, 1.0, size=100)
    X2 = pd.DataFrame({"x": x2})
    y2 = 2.0 + np.sin(2.0 * np.pi * x2) + rng.normal(0.0, 0.3, size=100)

    family = GaussianLS()
    model = SuperLSS(
        family,
        family.location(sg.s("x", k=8)),
        family.scale(sg.s("x", k=6)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X1, y1, lambdas={"location:x#wiggle": 1.0, "scale:x#wiggle": 1.0})
    assert model._fit_settings is not None
    assert model._fit_settings["method"] == "fit"
    prev_snapshot = model._fit_phase_snapshot
    prev_frame = model._training_frame
    assert prev_frame is not None and len(prev_frame) == 120

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.filterwarnings("error", category=ConvergenceWarning)
        with pytest.raises(ConvergenceWarning):
            model.fit_reml(X2, y2, max_reml_iter=1)

    assert model._require_fitted().fit_state.smoothing is not None
    assert model._fit_settings is not None
    assert model._fit_settings["method"] == "fit_reml"
    assert model._fit_phase_snapshot is not None
    assert model._fit_phase_snapshot is not prev_snapshot
    assert model._training_frame is not None
    assert model._training_frame is not prev_frame
    assert len(model._training_frame) == 100
    assert not hasattr(model, "_smoothing_identification_note")


def test_sklearn_failed_refit_preserves_prior_state_including_offset_and_feature_types():
    """A failed refit (including after set_params(offset=None) or a failing post-fit
    metadata step) preserves prior fitted state and exact predictions."""
    rng = np.random.default_rng(11)
    n = 80
    X1 = pd.DataFrame(
        {
            "a": rng.uniform(0.0, 1.0, size=n),
            "b": rng.uniform(0.0, 1.0, size=n),
            "off": rng.uniform(-0.5, 0.5, size=n),
        }
    )
    y1 = rng.poisson(np.exp(0.2 + 0.5 * X1["a"] + X1["off"])).astype(float)

    reg = SuperGLMRegressor(
        family="poisson", numeric_features=["a", "b"], offset="off", spline_penalty=0.0
    )
    reg.fit(X1, y1)
    pred_before = reg.predict(X1)
    model_before = reg._model
    cols_before = list(reg._resolved_columns_)
    offset_cols_before = list(reg._offset_cols_)
    names_before = reg.feature_names_in_.copy()
    coef_before = reg.coef_.copy()
    intercept_before = float(reg.intercept_)
    feature_types_before = dict(reg._feature_types)

    # Clear offset and fail refit: stored offset columns must still govern predict().
    X2 = pd.DataFrame({"c": rng.uniform(0.0, 1.0, size=n), "d": rng.uniform(0.0, 1.0, size=n)})
    reg.set_params(numeric_features=["c", "d"], offset=None)
    with pytest.raises(ValueError):
        reg.fit(X2, -np.ones(n, dtype=float))

    assert reg._model is model_before
    assert reg._resolved_columns_ == cols_before
    assert reg._offset_cols_ == offset_cols_before
    np.testing.assert_array_equal(reg.feature_names_in_, names_before)
    np.testing.assert_array_equal(reg.coef_, coef_before)
    assert reg.intercept_ == intercept_before
    assert reg._feature_types == feature_types_before
    np.testing.assert_allclose(reg.predict(X1), pred_before)

    # Failing inside _build_feature_types (e.g. a Numeric subclass named Categorical
    # lacking .base) must neither publish on a fresh wrapper nor replace a fitted one.
    class Categorical(Numeric):
        pass

    fresh = SuperGLMRegressor(family="poisson", features={"a": Categorical()}, spline_penalty=0.0)
    with pytest.raises(AttributeError):
        fresh.fit(X1[["a"]], y1)
    with pytest.raises(NotFittedError):
        check_is_fitted(fresh)
    assert not hasattr(fresh, "_model")

    reg.set_params(numeric_features=None, features={"a": Categorical()}, offset=None)
    with pytest.raises(AttributeError):
        reg.fit(X1[["a"]], y1)
    assert reg._model is model_before
    assert reg._feature_types == feature_types_before
    np.testing.assert_allclose(reg.predict(X1), pred_before)


def test_sklearn_unfitted_and_classifier_wrappers_are_atomic_on_failed_fit():
    """Failed fits never leave partial trailing-underscore attributes on unfitted wrappers
    or corrupt an already-fitted SuperGLMClassifier (including stored offsets)."""
    rng = np.random.default_rng(19)
    n = 60
    X = pd.DataFrame({"x": rng.uniform(-1.0, 1.0, size=n), "off": rng.uniform(-0.4, 0.4, size=n)})

    reg = SuperGLMRegressor(family="poisson", numeric_features=["x"])
    with pytest.raises(ValueError):
        reg.fit(X[["x"]], -np.ones(n, dtype=float))
    with pytest.raises(NotFittedError):
        check_is_fitted(reg)
    assert not hasattr(reg, "_model")
    assert not hasattr(reg, "_resolved_columns_")
    assert not hasattr(reg, "_offset_cols_")

    # Single-class validation failure leaves classes_ unset.
    clf_one_class = SuperGLMClassifier(numeric_features=["x"])
    with pytest.raises(ValueError, match="requires both classes"):
        clf_one_class.fit(X[["x"]], np.zeros(n, dtype=float))
    assert not hasattr(clf_one_class, "classes_")
    with pytest.raises(NotFittedError):
        check_is_fitted(clf_one_class)

    # Valid 2-class y that fails inside _fit_common must also leave classes_ unset.
    y_bin = (X["x"].to_numpy() + X["off"].to_numpy() + rng.normal(0.0, 0.5, size=n) > 0.0).astype(
        float
    )
    clf_failed_inner = SuperGLMClassifier(numeric_features=["x"])
    with pytest.raises(ValueError):
        clf_failed_inner.fit(X[["x"]], y_bin, sample_weight=-np.ones(n, dtype=float))
    assert not hasattr(clf_failed_inner, "classes_")
    with pytest.raises(NotFittedError):
        check_is_fitted(clf_failed_inner)

    # Fitted classifier with offset preserves predictions after set_params(offset=None) + failed refit.
    clf = SuperGLMClassifier(numeric_features=["x"], offset="off", spline_penalty=0.0)
    clf.fit(X, y_bin)
    proba_before = clf.predict_proba(X)
    model_before = clf._model
    classes_before = clf.classes_.copy()

    X_other = pd.DataFrame({"z": rng.uniform(-1.0, 1.0, size=n)})
    clf.set_params(numeric_features=["z"], offset=None)
    with pytest.raises(ValueError):
        clf.fit(X_other, y_bin, sample_weight=-np.ones(n, dtype=float))

    assert clf._model is model_before
    assert clf._resolved_columns_ == ["x", "off"]
    assert clf._offset_cols_ == ["off"]
    np.testing.assert_array_equal(clf.classes_, classes_before)
    np.testing.assert_allclose(clf.predict_proba(X), proba_before)
