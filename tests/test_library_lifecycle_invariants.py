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
from superglm.ncv.result import STOP_REASONS, StopReason
from superglm.reml.result import REMLResult

_SRC = Path(__file__).resolve().parents[1] / "src" / "superglm"


def _string_literals_assigned_to(path: Path, target_name: str) -> set[str]:
    """Collect string literals assigned to ``target_name`` in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            names = [
                t.id if isinstance(t, ast.Name) else t.attr
                for t in node.targets
                if isinstance(t, (ast.Name, ast.Attribute))
            ]
            if target_name in names:
                for sub in ast.walk(node.value):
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
    and is worded by both diagnostics/convergence.py and editor/diagnose.py."""
    written = (
        _string_literals_assigned_to(_SRC / "reml" / "direct.py", "termination_reason")
        | _string_literals_assigned_to(_SRC / "reml" / "discrete.py", "termination_reason")
        | _string_literals_assigned_to(_SRC / "model" / "fit_state.py", "termination_reason")
        | _classify_dead_feasible_returns(_SRC / "reml" / "convergence.py")
    )
    assert written
    # Check reader wording first so a missing prose entry (such as mean_space_boundary)
    # surfaces as an AssertionError on unfixed code.
    for reason in written:
        assert _stop_text(reason) != reason.replace("_", " "), reason

    from superglm.reml.result import REML_TERMINATION_REASONS, REMLTerminationReason

    assert REML_TERMINATION_REASONS == frozenset(get_args(REMLTerminationReason.__value__))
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
    for reason in get_args(StopReason):
        assert reason in STOP_REASONS
        assert _stop_text(reason, ncv=True) != reason.replace("_", " "), reason


def test_superlss_convergence_warning_as_error_installs_matching_fit_settings():
    """A ConvergenceWarning raised as an error during SuperLSS.fit_reml leaves the newly
    installed fit paired with matching fit_settings, phase snapshot and training frame."""
    rng = np.random.default_rng(7)
    n = 120
    x = rng.uniform(0.0, 1.0, size=n)
    X = pd.DataFrame({"x": x})
    y = 2.0 + np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.3, size=n)

    family = GaussianLS()
    model = SuperLSS(
        family,
        family.location(sg.s("x", k=8)),
        family.scale(sg.s("x", k=6)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, lambdas={"location:x#wiggle": 1.0, "scale:x#wiggle": 1.0})
    assert model._fit_settings is not None
    assert model._fit_settings["method"] == "fit"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.filterwarnings("error", category=ConvergenceWarning)
        with pytest.raises(ConvergenceWarning):
            model.fit_reml(X, y, max_reml_iter=1)

    assert model._require_fitted().fit_state.smoothing is not None
    assert model._fit_settings is not None
    assert model._fit_settings["method"] == "fit_reml"
    assert model._fit_phase_snapshot is not None
    assert model._training_frame is not None
    assert not hasattr(model, "_smoothing_identification_note")


def test_sklearn_regressor_failed_refit_preserves_prior_fitted_state():
    """A failed refit on an already-fitted SuperGLMRegressor leaves prior columns,
    fitted model and predictions untouched."""
    rng = np.random.default_rng(11)
    n = 80
    X1 = pd.DataFrame({"a": rng.uniform(0.0, 1.0, size=n), "b": rng.uniform(0.0, 1.0, size=n)})
    y1 = rng.poisson(np.exp(0.2 + 0.5 * X1["a"])).astype(float)

    reg = SuperGLMRegressor(family="poisson", numeric_features=["a", "b"], spline_penalty=0.0)
    reg.fit(X1, y1)
    pred_before = reg.predict(X1)
    model_before = reg._model
    cols_before = list(reg._resolved_columns_)
    names_before = reg.feature_names_in_.copy()
    coef_before = reg.coef_.copy()
    intercept_before = float(reg.intercept_)

    X2 = pd.DataFrame({"c": rng.uniform(0.0, 1.0, size=n), "d": rng.uniform(0.0, 1.0, size=n)})
    y_bad = -np.ones(n, dtype=float)
    reg.set_params(numeric_features=["c", "d"])
    with pytest.raises(ValueError):
        reg.fit(X2, y_bad)

    assert reg._model is model_before
    assert reg._resolved_columns_ == cols_before
    np.testing.assert_array_equal(reg.feature_names_in_, names_before)
    np.testing.assert_array_equal(reg.coef_, coef_before)
    assert reg.intercept_ == intercept_before
    np.testing.assert_allclose(reg.predict(X1), pred_before)


def test_sklearn_unfitted_and_classifier_wrappers_are_atomic_on_failed_fit():
    """Failed fits never leave partial trailing-underscore attributes on unfitted wrappers
    or corrupt an already-fitted SuperGLMClassifier."""
    rng = np.random.default_rng(19)
    n = 60
    X = pd.DataFrame({"x": rng.uniform(-1.0, 1.0, size=n)})

    reg = SuperGLMRegressor(family="poisson", numeric_features=["x"])
    with pytest.raises(ValueError):
        reg.fit(X, -np.ones(n, dtype=float))
    with pytest.raises(NotFittedError):
        check_is_fitted(reg)
    assert not hasattr(reg, "_model")
    assert not hasattr(reg, "_resolved_columns_")
    assert not hasattr(reg, "_offset_cols_")

    clf_unfitted = SuperGLMClassifier(numeric_features=["x"])
    with pytest.raises(ValueError, match="requires both classes"):
        clf_unfitted.fit(X, np.zeros(n, dtype=float))
    assert not hasattr(clf_unfitted, "classes_")
    with pytest.raises(NotFittedError):
        check_is_fitted(clf_unfitted)

    y_bin = (X["x"].to_numpy() + rng.normal(0.0, 0.5, size=n) > 0.0).astype(float)
    clf = SuperGLMClassifier(numeric_features=["x"], spline_penalty=0.0)
    clf.fit(X, y_bin)
    proba_before = clf.predict_proba(X)
    model_before = clf._model
    classes_before = clf.classes_.copy()

    X_other = pd.DataFrame({"z": rng.uniform(-1.0, 1.0, size=n)})
    clf.set_params(numeric_features=["z"])
    with pytest.raises(ValueError):
        clf.fit(X_other, y_bin, sample_weight=-np.ones(n, dtype=float))

    assert clf._model is model_before
    assert clf._resolved_columns_ == ["x"]
    np.testing.assert_array_equal(clf.classes_, classes_before)
    np.testing.assert_allclose(clf.predict_proba(X), proba_before)
