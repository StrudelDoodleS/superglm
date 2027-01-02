"""Executable contracts for published Python examples and documentation links."""

from __future__ import annotations

import ast
import inspect
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold

import superglm
import superglm.model_selection
import superglm.structure
import superglm.validation
from superglm.editor import EditorSession
from superglm.export.rating_tables import InteractionTableBlock, RatingTableBlock
from superglm.features.spline import CardinalCRSpline
from superglm.inference._term_types import SplineMetadata, TermInference
from superglm.inference.factor_smooths import FactorSmoothResult
from superglm.inference.metrics import ModelMetrics
from superglm.inference.random_effects import RandomEffectResult
from superglm.model.fit_ops import PathResult
from superglm.model_selection import CrossValidationResult
from superglm.profiling.nb import NBProfileResult
from superglm.profiling.tweedie import TweedieProfileResult
from superglm.validation import DoubleLiftChartResult, LorenzCurveResult

_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_FENCE = re.compile(r"^```python\s*$\n(.*?)^```\s*$", re.MULTILINE | re.DOTALL)
_NATIVE_FIT_OR_PROFILE_METHODS = {
    "estimate_p",
    "estimate_theta",
    "fit",
    "fit_path",
    "fit_reml",
}


@dataclass(frozen=True)
class _PythonBlock:
    path: Path
    index: int
    line: int
    source: str

    @property
    def filename(self) -> str:
        return f"{self.path.relative_to(_ROOT)}#python-{self.index}-line-{self.line}"


# Every plain-Markdown how-to and explanation page is covered by default, plus
# the editor tutorial. A MyST notebook page in those directories keeps its code
# in ``{code-cell}`` fences, which this harness does not see; those pages are
# executed by ``tests/docs/test_notebooks.py`` instead. A page whose Python
# blocks need another execution context is listed in ``_EXEMPT_PAGES`` with the reason,
# so each gap is one visible line here rather than a silent omission when a new
# page lands.
_EXEMPT_PAGES: dict[str, str] = {
    "docs/how-to/specify-distributional-offsets.md": (
        "requires fitted LSS predictors and supplied exposure data; executed with real APIs "
        "in test_distributional_offset_guide_executes_with_supplied_rows"
    ),
    "docs/how-to/fit-a-dirichlet-distributional-model.md": (
        "ordered vector-response workflow executed with real fitting/scoring/posterior APIs "
        "in test_dirichlet_guide_executes_as_an_actual_ordered_workflow; generic doubles "
        "only support independent scalar blocks"
    ),
    "docs/how-to/fit-related-rows.md": (
        "fits simulated data built in its first block and verifies the printed behaviour; "
        "executed with real APIs in test_the_related_rows_guide_runs"
    ),
    "docs/how-to/test-a-forecast-over-time.md": (
        "walks a model over simulated dates built in its first block; executed with real APIs in "
        "test_the_forecast_over_time_guide_runs"
    ),
    "docs/how-to/update-with-new-rows.md": (
        "fits and updates simulated data built in its first block across nights and pickle; "
        "executed with real APIs in test_the_nightly_update_guide_runs"
    ),
    "docs/how-to/score-a-model-in-c.md": (
        "writes a fitted model as a C header; executed with real APIs and the machine's C compiler "
        "in test_the_c_guide_runs"
    ),
    "docs/how-to/model-more-than-two-classes.md": (
        "documents SuperLSS with a multiclass response; executed with real APIs in "
        "test_the_classes_guide_runs"
    ),
    "docs/how-to/fit-a-distributional-model.md": (
        "documents SuperLSS; this harness doubles SuperGLM fitting only, so blocks "
        "that call SuperLSS methods cannot execute here"
    ),
    "docs/how-to/check-a-distributional-fit.md": (
        "documents SuperLSS; its second block calls residuals(), which the SuperGLM "
        "doubles do not provide"
    ),
    "docs/how-to/export-distributional-rating-tables.md": (
        "documents SuperLSS; its block calls rating_table_payload() and export_rating_tables() "
        "on a SuperLSS, which the SuperGLM doubles do not provide; "
        "tests/test_lss_rating_tables.py runs both"
    ),
    "docs/how-to/read-exceedance-reliability.md": (
        "documents SuperLSS.calibration and plot_calibration; exercised with real APIs in "
        "tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/read-threshold-stability.md": (
        "documents threshold_stability and plot_threshold_stability; exercised with real APIs in "
        "tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/read-tail-checks.md": (
        "fits a real Splice on rows above its threshold, which the doubles do not hold; "
        "executed with simulated rows in tests/test_tail_checks.py::test_the_tail_checks_guide_runs"
    ),
    "docs/how-to/read-return-levels.md": (
        "documents Splice.predict_quantile and splice.tail_.posterior_bounds; exercised with "
        "real APIs in tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/read-centile-fan.md": (
        "documents SuperLSS.risk_curves and plot_risk_curves; exercised with real APIs in "
        "tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/read-posterior-curves.md": (
        "documents SuperLSS.posterior_bounds(return_draws=True); exercised with real APIs in "
        "tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/read-the-offset-check.md": (
        "documents SuperGLM/SuperLSS offset_check, offset_smooth and locked plot panels; "
        "exercised with real APIs in tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/read-reliability-diagram.md": (
        "documents superglm.mean_reliability on fitted SuperGLM rate and count models; "
        "exercised with real APIs in tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/read-murphy-diagram.md": (
        "documents superglm.compare(..., murphy='mean') on fitted models; exercised with real "
        "APIs in tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/read-claim-body-choice.md": (
        "documents superglm.score_ladder, bounded compare and superglm.gg_map on fitted SuperLSS "
        "bodies; exercised with real APIs in tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/read-crps-by-threshold.md": (
        "documents superglm.crps_by_threshold and Splice scoring/evaluation methods on fitted "
        "models; exercised with real APIs in tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/how-sure-is-a-quote.md": (
        "written for freMTPL2; exercised with real fits on simulated frames "
        "in test_the_quote_guide_runs_as_written"
    ),
    "docs/how-to/explain-one-prediction.md": (
        "fits real models and draws them, which the doubles do not hold; executed in "
        "test_the_explain_guide_runs_as_written"
    ),
    "docs/how-to/report-on-a-model.md": (
        "fits real models and reports on them, which the doubles do not hold; executed in "
        "test_the_report_guide_runs_as_written"
    ),
    "docs/how-to/rate-blank-values.md": (
        "fits real models on rows with blank values, which the test doubles do not hold; "
        "exercised on a synthetic book in test_the_blank_values_guide_runs_as_written"
    ),
    "docs/how-to/check-the-size-of-a-curve.md": (
        "documents SuperGLM.curve_check on a fitted model, which the doubles do not hold; executed "
        "on a made book in test_curve_size_guide_executes_on_a_made_book"
    ),
    "docs/how-to/compare-an-old-model-with-new-data.md": (
        "documents two-step drift and feature comparisons across SuperGLM and SuperLSS; "
        "exercised with real APIs in tests/docs/test_model_check_guides.py"
    ),
    "docs/how-to/fit-a-model-with-extra-zeros.md": (
        "chains real SuperLSS fits on one made book, which the doubles do not hold; executed in "
        "test_the_extra_zeros_guide_runs_as_written"
    ),
    "docs/how-to/check-claim-free-policies.md": (
        "chains SuperLSS fits across two public datasets; exercised sequentially with real APIs "
        "on small synthetic books in tests/docs/test_claim_free_policies_guide.py"
    ),
}


def _published_pages() -> list[Path]:
    sections = (_ROOT / "docs" / "how-to", _ROOT / "docs" / "explanation")
    candidates = [
        p for section in sections for p in sorted(section.glob("*.md")) if p.name != "index.md"
    ]
    candidates.append(_ROOT / "docs" / "tutorials" / "edit-a-model-in-the-browser.md")
    return [p for p in candidates if p.relative_to(_ROOT).as_posix() not in _EXEMPT_PAGES]


def _python_blocks(path: Path) -> list[str]:
    return _PYTHON_FENCE.findall(path.read_text(encoding="utf-8"))


def _published_python_blocks() -> list[_PythonBlock]:
    paths = [_ROOT / "README.md", *_published_pages()]
    published: list[_PythonBlock] = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for index, match in enumerate(_PYTHON_FENCE.finditer(text), start=1):
            published.append(
                _PythonBlock(
                    path=path,
                    index=index,
                    line=text.count("\n", 0, match.start()) + 1,
                    source=match.group(1),
                )
            )
    return published


def _python_block_after_heading(path: Path, heading: str) -> str:
    source = path.read_text(encoding="utf-8")
    section = source.split(heading, maxsplit=1)[1]
    blocks = _PYTHON_FENCE.findall(section)
    assert blocks, f"{path} has no Python block after {heading!r}"
    return blocks[0]


def _method_double(monkeypatch, owner, name: str, *, side_effect=None, return_value=None):
    """Replace one callable while retaining its current public signature."""
    original = getattr(owner, name)
    replacement = create_autospec(original, side_effect=side_effect)
    if side_effect is None:
        replacement.return_value = return_value
    monkeypatch.setattr(owner, name, replacement)
    return replacement


def _execution_results() -> dict[str, object]:
    x = np.linspace(0.0, 1.0, 4)
    table = pd.DataFrame(
        {
            "level": ["A"],
            "exposure": [1.0],
            "fit_weight": [1.0],
            "unpooled_effect": [0.0],
            "effect": [0.0],
            "posterior_se": [0.1],
            "effective_df": [1.0],
            "credibility": [0.5],
            "shrinkage": [0.5],
            "sufficient_support": [True],
        }
    )
    curves = pd.DataFrame(
        {
            "level": ["A"] * len(x),
            "DrivAge": x,
            "effect": x,
            "posterior_se": np.full(len(x), 0.1),
            "lower": x - 0.2,
            "upper": x + 0.2,
        }
    )
    spline = SplineMetadata(
        kind="PSpline",
        knot_strategy="quantile",
        interior_knots=x[1:-1],
        boundary=(0.0, 1.0),
        n_basis=4,
        degree=3,
        extrapolation="clip",
    )
    term = TermInference(
        name="DrivAge",
        kind="spline",
        active=True,
        x=x,
        log_relativity=x,
        relativity=np.exp(x),
        ci_lower=np.exp(x - 0.1),
        ci_upper=np.exp(x + 0.1),
        edf=2.0,
        spline=spline,
    )
    random_effect = RandomEffectResult(
        name="VehBrand",
        lambda_value=1.0,
        phi=1.0,
        tau_squared=1.0,
        standard_deviation=1.0,
        effective_df=1.0,
        collapsed=False,
        at_lower_boundary=False,
        at_upper_boundary=False,
        table=table,
        diagnostics={},
    )
    factor_smooth = FactorSmoothResult(
        name="DrivAge:Region:fs",
        variable="DrivAge",
        grouping_variable="Region",
        basis="fs",
        lambdas={"wiggle": 1.0},
        phi=1.0,
        variance_components={"wiggle": 1.0},
        effective_df=1.0,
        collapsed=False,
        at_lower_boundary={"wiggle": False},
        at_upper_boundary={"wiggle": False},
        table=table,
        curves=curves,
        diagnostics={},
    )
    path = PathResult(
        lambda_seq=np.array([1.0]),
        coef_path=np.zeros((1, 1)),
        intercept_path=np.zeros(1),
        deviance_path=np.zeros(1),
        n_iter_path=np.ones(1, dtype=np.int64),
        converged_path=np.ones(1, dtype=np.bool_),
    )
    nb_profile = NBProfileResult(theta_hat=1.0, nll=1.0, converged=True)
    tweedie_profile = TweedieProfileResult(
        p_hat=1.5,
        phi_hat=1.0,
        nll=1.0,
        converged=True,
        fit_mode="fit",
        evaluations=pd.DataFrame(),
        warnings=[],
        search_nll=1.0,
        _objective=None,
        _ll_scale=1.0,
        _ci_bounds=(1.05, 1.95),
    )
    cross_validation = CrossValidationResult(
        fold_scores=pd.DataFrame(),
        mean_scores={},
        pooled_scores={},
        std_scores={},
    )
    rating_block = RatingTableBlock(name="Term", kind="offset", table=pd.DataFrame())
    bands = pd.DataFrame({"value": ["[1, 60)"], "Relativity": [1.0]})
    value_block = RatingTableBlock(name="value", kind="spline", table=bands)
    slope_block = InteractionTableBlock(name="value:year", table=bands, centre=2021.0, per=1.0)
    rating_payload = type(
        "_RatingPayload",
        (),
        {"main_effects": [rating_block, value_block], "interactions": [slope_block]},
    )()
    plot_payload = {
        "terms": [{"effect": pd.DataFrame(), "density": pd.DataFrame(), "knots": pd.DataFrame()}],
        "effect": pd.DataFrame(),
        "density": pd.DataFrame(),
    }
    lorenz = LorenzCurveResult(
        curve=pd.DataFrame(),
        gini_model=0.25,
        gini_perfect=0.5,
        gini_ratio=0.5,
        figure=None,
    )
    double_lift = DoubleLiftChartResult(bins=pd.DataFrame(), figure=None)
    return {
        "cross_validation": cross_validation,
        "double_lift": double_lift,
        "factor_smooth": factor_smooth,
        "lorenz": lorenz,
        "nb_profile": nb_profile,
        "path": path,
        "plot_payload": plot_payload,
        "random_effect": random_effect,
        "rating_payload": rating_payload,
        "term": term,
        "tweedie_profile": tweedie_profile,
        "change_point": superglm.FoundChangePoint(
            point=superglm.change_point(),
            terms=("age",),
            rules="decreasing.below(45) & increasing.above(45)",
            candidates=(40.0, 45.0),
            state=("converged",) * 2,
            criterion=(8.0, 0.0),
            deviance=(108.0, 100.0),
            dispersion=1.0,
            scaled=True,
            left_out=(),
            combinations=2,
            position=45.0,
            chosen_by="best_fit",
            about_as_well=(45.0,),
            located=True,
            figures=4,
            places=(40.0, 45.0),
        ),
    }


def _install_execution_doubles(monkeypatch) -> dict[str, object]:
    """Keep documentation execution fast and confined while checking call signatures."""
    results = _execution_results()

    def return_model(model, *_args, **_kwargs):
        return model

    def predict(_model, X, *_args, **_kwargs):
        return np.ones(len(X), dtype=np.float64)

    def return_fitted_estimator(estimator, *_args, **_kwargs):
        estimator.documentation_fitted_ = True
        return estimator

    metrics = create_autospec(ModelMetrics, instance=True, spec_set=True)
    metrics.summary.return_value = "model metrics"
    editor_session = create_autospec(EditorSession, instance=True, spec_set=True)
    editor_session.widget.return_value = object()

    for name in ("fit", "fit_reml", "fit_ncv", "apply_shape_postfit"):
        _method_double(monkeypatch, superglm.SuperGLM, name, side_effect=return_model)
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "ncv_diagnostics",
        return_value={
            "method": "fit_ncv",
            "criterion": 1.0,
            "criterion_mean": 0.1,
            "left_out_rows": [],
            "largest_row": {"share": 0.2, "row": 3},
            "neighbourhoods": {
                "form": "groups",
                "splitter": None,
                "count": 5,
                "size_min": 4,
                "size_median": 4.0,
                "size_max": 4,
                "pairs_scored": 20,
                "rows_scored": 20,
                "rows_scored_more_than_once": 0,
            },
            "n_iter": 1,
            "n_evaluations": 2,
            "infeasible_trials": 0,
            "infeasible_reasons": {},
            "termination_reason": "gradient",
            "converged": True,
            "search_converged": True,
            "coefficients_converged": True,
            "coefficient_termination": None,
            "heldout_available": True,
            "heldout_failure": None,
            "lambdas": {"x": 1.0},
            "start_lambdas": {"x": 1.0},
            "gradient": [0.0],
            "at_bound": [],
            "bound_pressure": [],
            "lambda_floor": 1e-6,
            "lambda_ceiling": 1e6,
            "lambda_history": [{"x": 1.0}],
            "criterion_history": [1.0],
            "work": {},
        },
    )
    _method_double(monkeypatch, superglm.SuperGLM, "ncv_heldout", return_value=pd.DataFrame())
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "ncv_heldout_groups",
        return_value=pd.DataFrame(
            {
                "rows": [20],
                "weight": [20.0],
                "actual": [10.0],
                "heldout_expected": [10.0],
                "actual_over_expected": [1.0],
                "heldout_deviance": [1.0],
            },
            index=pd.Index(["G0"], name="group"),
        ),
    )
    # A doubled fit has no curve for ``cap(against=model)`` to read.
    monkeypatch.setattr("superglm.features.given_curve.given", lambda against: None)
    _method_double(monkeypatch, superglm.SuperLSS, "fit_reml", side_effect=return_model)
    _method_double(monkeypatch, superglm.SuperLSS, "apply_shape_postfit", side_effect=return_model)
    _method_double(
        monkeypatch,
        superglm.SuperLSS,
        "predict_parameters",
        return_value=pd.DataFrame(),
    )
    _method_double(monkeypatch, superglm.SuperGLM, "predict", side_effect=predict)
    _method_double(monkeypatch, superglm.SuperGLM, "summary", return_value="model summary")
    for engine in (superglm.SuperGLM, superglm.SuperLSS):
        _method_double(monkeypatch, engine, "change_point", return_value=results["change_point"])
    _method_double(monkeypatch, superglm.SuperGLM, "metrics", return_value=metrics)
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "term_inference",
        return_value=results["term"],
    )
    surface = {"relativity": np.ones((4, 4))}
    _method_double(monkeypatch, superglm.SuperGLM, "reconstruct_feature", return_value=surface)
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "random_effects",
        return_value=results["random_effect"],
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "factor_smooth",
        return_value=results["factor_smooth"],
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "fit_path",
        return_value=results["path"],
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "estimate_theta",
        return_value=results["nb_profile"],
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "estimate_p",
        return_value=results["tweedie_profile"],
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "rating_table_payload",
        return_value=results["rating_payload"],
    )
    for name in (
        "export_rating_tables",
        "plot",
        "relativities",
        "plot_diagnostics",
        "predict_link",
        "sandwich_covariance",
    ):
        _method_double(monkeypatch, superglm.SuperGLM, name, return_value={})
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "plot_data",
        return_value=results["plot_payload"],
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLM,
        "screen_interactions",
        return_value=pd.DataFrame(),
    )

    _method_double(
        monkeypatch,
        superglm.SuperGLMRegressor,
        "fit",
        side_effect=return_fitted_estimator,
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLMRegressor,
        "predict",
        side_effect=predict,
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLMRegressor,
        "mean_interval",
        side_effect=lambda _model, X, **_kwargs: pd.DataFrame({"mean": np.ones(len(X))}),
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLMClassifier,
        "fit",
        side_effect=return_fitted_estimator,
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLMClassifier,
        "predict",
        side_effect=predict,
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLMClassifier,
        "predict_proba",
        side_effect=lambda _model, X: np.full((len(X), 2), 0.5),
    )
    _method_double(
        monkeypatch,
        superglm.SuperGLMClassifier,
        "decision_function",
        side_effect=predict,
    )
    _method_double(monkeypatch, NBProfileResult, "ci", return_value=(0.5, 2.0))
    _method_double(monkeypatch, NBProfileResult, "profile_plot", return_value=object())
    _method_double(monkeypatch, TweedieProfileResult, "ci", return_value=(1.2, 1.8))
    _method_double(monkeypatch, TweedieProfileResult, "profile_plot", return_value=object())
    _method_double(
        monkeypatch,
        EditorSession,
        "from_model",
        return_value=editor_session,
    )

    cross_validate = create_autospec(
        superglm.model_selection.cross_validate,
        return_value=results["cross_validation"],
    )
    # The package root before the module that defines the name: the root reads a name from its
    # module on first access, so reading it with the module already patched keeps the double.
    monkeypatch.setattr(superglm, "cross_validate", cross_validate)
    monkeypatch.setattr(superglm.model_selection, "cross_validate", cross_validate)
    lorenz_curve = create_autospec(
        superglm.validation.lorenz_curve,
        return_value=results["lorenz"],
    )
    double_lift_chart = create_autospec(
        superglm.validation.double_lift_chart,
        return_value=results["double_lift"],
    )
    monkeypatch.setattr(superglm, "lorenz_curve", lorenz_curve)
    monkeypatch.setattr(superglm, "double_lift_chart", double_lift_chart)
    monkeypatch.setattr(superglm.validation, "lorenz_curve", lorenz_curve)
    monkeypatch.setattr(superglm.validation, "double_lift_chart", double_lift_chart)

    # A structure file the snippet reads: apply returns the model it is given,
    # so the snippet's fit runs through the fit double above.
    structure = create_autospec(superglm.Structure, instance=True, spec_set=True)
    structure.apply.side_effect = lambda model, X=None: model
    read_structure = create_autospec(superglm.read_structure, return_value=structure)
    monkeypatch.setattr(superglm, "read_structure", read_structure)
    monkeypatch.setattr(superglm.structure, "read_structure", read_structure)
    return results


@cache
def _constrain_page_bands() -> list[str]:
    """``bands`` as the first block of constrain-a-smooth.md defines it, for its later blocks."""
    page = (_ROOT / "docs" / "how-to" / "constrain-a-smooth.md").read_text(encoding="utf-8")
    match = re.search(r"^bands = (\[.*\])$", page, flags=re.MULTILINE)
    assert match is not None, "constrain-a-smooth.md no longer defines bands on one line"
    return ast.literal_eval(match.group(1))


@cache
def _documentation_base() -> dict[str, object]:
    n_rows = 20
    index = np.arange(n_rows)
    exposure = np.linspace(0.5, 2.0, n_rows)
    frame = pd.DataFrame(
        {
            "age": np.linspace(18.0, 80.0, n_rows),
            "density": np.linspace(1.0, 10.0, n_rows),
            "region": np.where(index % 2, "B", "A"),
            "log_exposure": np.log(exposure),
            "DrivAge": np.linspace(18.0, 80.0, n_rows),
            "VehAge": index % 12,
            "BonusMalus": 50 + index,
            "Area": np.take(["A", "E", "F", "B"], index % 4),
            "BonusClass": np.take(["A", "B", "C", "D"], index % 4),
            "LogDensity": np.log1p(index),
            "Density": index + 1.0,
            "VehBrand": np.take(["V1", "V2"], index % 2),
            "Region": np.take(["R11", "R24"], index % 2),
            "Exposure": exposure,
            "ClaimNb": index % 3,
            "ID_policy": index % 5,
            "period": 2017 + (index % 3),
            "year": 2019 + (index % 5),
            "policy_id": index % 5,
            "x": np.linspace(0.0, 1.0, n_rows),
            "x1": np.linspace(0.0, 1.0, n_rows),
            "x2": np.linspace(1.0, 2.0, n_rows),
        }
    )
    y = 0.2 + index / n_rows
    features = {"age": superglm.Numeric()}
    model = superglm.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features=features,
    )
    namespace = {
        name: getattr(superglm, name) for name in dir(superglm) if not name.startswith("_")
    }
    namespace.update(
        {
            "sg": superglm,
            "C": superglm.Constraint.fit,
            "bands": _constrain_page_bands(),
            "age": superglm.s("DrivAge", k=8),
            "power": superglm.s("VehPower", k=6),
            "area": superglm.cat("Area", base="A"),
            "region": superglm.cat("Region", base="R24"),
            "value": superglm.s("value", k=10),
            "year": superglm.term("year", superglm.Numeric()),
            "X": frame,
            "X_train": frame,
            "X_validation": frame,
            "claim_count": y,
            "claim_counts": y,
            "claim_rate": y / exposure,
            "claims": y,
            "claims_train": y,
            "col": index % 5,
            "counts_train": exposure,
            "counts_val": exposure,
            "column_transformer": ColumnTransformer(
                [("age", "passthrough", ["age"])],
            ),
            "exposure": exposure,
            "exposure_holdout": exposure,
            "exposure_train": exposure,
            "features": features,
            "feats": features,
            "fleets": index % 5,
            "groups": index % 5,
            "holdout_df": frame,
            "log_exposure": np.log(exposure),
            "model": model,
            "mu_baseline": np.ones(n_rows),
            "mu_holdout": np.ones(n_rows),
            "mu_new": np.ones(n_rows),
            "model_template": model,
            "splice": superglm.Splice(superglm.GammaLS(), threshold=1.0),
            "near": [np.array([i]) for i in range(n_rows)],
            "np": np,
            "o": np.log(exposure),
            "offset": np.log(exposure),
            "pd": pd,
            "row": index // 5,
            "score_df": frame,
            "score_exposure": exposure,
            "test": frame,
            "train": frame,
            "train_df": frame,
            "validation_weight": exposure,
            "w": exposure,
            "w_next": exposure,
            "w_train": exposure,
            "w_val": exposure,
            "X_next": frame,
            "X_val": frame,
            "y": y,
            "y_holdout": y,
            "y_obs": y,
            "y_pred": np.ones(n_rows),
            "y_next": y,
            "y_train": y,
            "y_val": y,
            "y_validation": y,
        }
    )
    return namespace


def _documentation_namespace(results: dict[str, object]) -> dict[str, object]:
    """Supply the data and prior-result context assumed by narrative snippets."""
    base = _documentation_base()
    namespace = dict(base)
    namespace["df"] = base["X"].copy()
    namespace["bands"] = list(base["bands"])
    namespace["features"] = dict(base["features"])
    namespace["feats"] = dict(base["feats"])
    namespace["result"] = results["tweedie_profile"]
    return namespace


def test_all_published_guide_python_blocks_execute(
    monkeypatch,
    tmp_path: Path,
) -> None:
    published = _published_python_blocks()
    assert len(published) >= 80
    results = _install_execution_doubles(monkeypatch)
    exercised: list[str] = []

    for block in published:
        block_directory = tmp_path / f"block-{len(exercised) + 1}"
        block_directory.mkdir()
        monkeypatch.chdir(block_directory)
        namespace = _documentation_namespace(results)
        exec(compile(block.source, block.filename, "exec"), namespace)
        exercised.append(block.filename)

    assert exercised == [block.filename for block in published]


def test_curve_size_guide_executes_on_a_made_book():
    """A reader copying the curve-size guide's code blocks would hit an error or fail to clear values 58 and 62."""
    path = _ROOT / "docs/how-to/check-the-size-of-a-curve.md"
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"BonusMalus": rng.integers(50, 101, 10_000).astype(float)})
    rate = 0.01 * (X["BonusMalus"] - 50) + 0.7 * X["BonusMalus"].isin([58, 62])
    y = rng.poisson(0.5 * np.exp(rate)).astype(float)
    features = {"BonusMalus": superglm.Spline(k=10)}

    def fit():
        model = superglm.SuperGLM(family="poisson", features=features, discrete=True)
        return model.fit_reml(X, y)

    namespace = dict(Categorical=superglm.Categorical, X=X, features=features, model=fit())
    for index, block in enumerate(_python_blocks(path), 1):
        exec(compile(block, f"{path}#python-{index}", "exec"), namespace)
    assert '"58"' in namespace["table"]["try"][0] and '"62"' in namespace["table"]["try"][0]
    assert (fit().curve_check()["try"] == "").all()


@pytest.mark.slow
def test_dirichlet_guide_executes_as_an_actual_ordered_workflow():
    from scipy.stats import dirichlet

    path = _ROOT / "docs/how-to/fit-a-dirichlet-distributional-model.md"
    blocks = _python_blocks(path)
    assert len(blocks) >= 7
    namespace = {"__name__": "__main__"}
    for index, block in enumerate(blocks, 1):
        exec(compile(block, f"{path}#python-{index}", "exec"), namespace)
    mean = namespace["mean_shares"].to_numpy()
    alpha = namespace["parameters"].to_numpy()
    np.testing.assert_allclose(mean, alpha / alpha.sum(axis=1, keepdims=True), rtol=2e-14)
    model, X, shares = (namespace[key] for key in ("model", "X", "shares"))
    current_alpha = model.predict_parameters(X).to_numpy()
    expected_log = -np.array(
        [dirichlet.logpdf(y, a) for y, a in zip(shares.to_numpy(), current_alpha, strict=True)]
    )
    np.testing.assert_allclose(namespace["scores"].log, expected_log, rtol=2e-11, atol=2e-11)
    pd.testing.assert_frame_equal(
        namespace["predicted"],
        namespace["offset_model"].predict(
            namespace["new_X"],
            offsets={
                "alpha_1": namespace["new_a"] + namespace["new_b"],
                "alpha_2": namespace["new_c"],
            },
        ),
    )


@pytest.mark.slow
def test_the_classes_guide_runs():
    """Every Python block in the multiclass how-to guide must execute cleanly and beat the constant-share baseline."""
    path = _ROOT / "docs/how-to/model-more-than-two-classes.md"
    made = {"__name__": "__main__"}
    for index, block in enumerate(_python_blocks(path), 1):
        exec(compile(block, f"{path}#python-{index}", "exec"), made)
    probabilities = made["probabilities"]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(
        probabilities, made["shares"], atol=0.12
    )  # Match true data-generating shares.
    assert made["scores"]["log"] < made["baseline"]


def test_the_censored_cross_validation_example_runs(capsys):
    """The guide's censored rows print the scores it shows, and reading every limit as a complete
    outcome prefers the other family, as it says."""
    path = _ROOT / "docs/how-to/check-a-distributional-fit.md"
    (block,) = (block for block in _python_blocks(path) if "censored=running" in block)
    made: dict = {}
    exec(compile(block, str(path), "exec"), made)
    shown = path.read_text(encoding="utf-8").split(block)[1].split("```text\n")[1].split("```")[0]
    printed = capsys.readouterr().out.split()
    assert printed[::2] == shown.split()[::2] == ["LogNormalLS", "GammaLS"]
    scores = [float(score) for score in printed[1::2]]
    np.testing.assert_allclose(scores, [float(s) for s in shown.split()[1::2]], atol=2e-4)
    assert scores[0] < scores[1]
    lognormal, gamma = (
        superglm.cross_validate(
            superglm.SuperLSS(family, mean=[superglm.s("load")]),
            made["parts"],
            made["days"],
            cv=made["folds"],
            scoring="nll",
        ).pooled_scores["nll"]
        for family in (superglm.LogNormalLS(), superglm.GammaLS())
    )
    np.testing.assert_allclose([gamma, lognormal], [3.7031, 3.7116], atol=2e-4)


def test_the_related_rows_guide_runs():
    """Execute every Python block in the related-rows guide in order and verify its behaviour.

    Checks that ``cluster=`` yields a smoother curve with a wider confidence band, and that
    ``horizon=`` does not flag a null signal, in a mean or, over a rough spell, in a spread.
    """
    path = _ROOT / "docs/how-to/fit-related-rows.md"
    made = {"__name__": "__main__"}
    for index, block in enumerate(_python_blocks(path), 1):
        exec(compile(block, f"{path}#python-{index}", "exec"), made)
    apart = superglm.SuperGLM(family="gaussian", terms=made["terms"])
    apart.fit_reml(made["df"], made["df"]["demand"])
    together, apart = (m.term_inference("temperature") for m in (made["model"], apart))
    assert together.edf < 0.7 * apart.edf
    assert np.median(together.se_log_relativity) > 1.5 * np.median(apart.se_log_relativity)
    signal = next(row for row in made["signals"].summary()._coef_rows if row.is_spline)
    assert signal.wald_p > 0.05
    risk, daily = made["risk"], made["daily_returns"]
    alone = superglm.SuperLSS(
        superglm.GaussianLS(),
        location=[superglm.s("mood")],
        scale=[superglm.s("mood")],
        cluster="date",
    ).fit_reml(daily, daily["today"])
    called = [m.term_test("scale", "mood").p_value for m in (risk, alone)]
    assert called[0] > 0.05 > 0.01 > called[1]
    assert risk.summary()["clusters"]["horizon"] == 60


def test_the_forecast_over_time_guide_runs():
    """Execute every Python block in the forecast guide and confirm the gap removes the leak."""
    path = _ROOT / "docs/how-to/test-a-forecast-over-time.md"
    made = {"__name__": "__main__"}
    for index, block in enumerate(_python_blocks(path), 1):
        exec(compile(block, f"{path}#python-{index}", "exec"), made)
    folds = made["result"].fold_scores
    assert [*folds["updated"]] == [False] + [True] * 19
    apart = np.busday_count(
        folds["trained to"].to_numpy("datetime64[D]"),
        folds["tested from"].to_numpy("datetime64[D]"),
    )
    assert set(apart) == {21}
    assert folds["tested to"].iloc[-1] == made["df"]["date"].max()
    without, held_apart = made["score"](made["without"]), made["score"](made["result"])
    assert (round(without, 2), round(held_apart, 2)) == (0.07, -0.03)  # As the guide says.


def test_the_nightly_update_guide_runs(tmp_path, monkeypatch):
    """Execute every Python block of the guide in order; the model ends as one fit on the rows kept."""
    monkeypatch.chdir(tmp_path)  # The guide saves a model.
    path = _ROOT / "docs/how-to/update-with-new-rows.md"
    made = {"__name__": "__main__"}
    for index, block in enumerate(_python_blocks(path), 1):
        exec(compile(block, f"{path}#python-{index}", "exec"), made)
    df, model = made["df"], made["model"]
    kept = df[(df["date"] > "2024-01-02") & (df["date"] < "2024-12-03")]
    kept = pd.concat([kept, made["corrected"]])
    assert kept["date"].nunique() == 240  # The window the guide names.
    terms = [
        superglm.s(name, knots=[*spec.fitted_knots], boundary=(spec._lo, spec._hi))
        for name, spec in model._specs.items()
    ]
    whole = superglm.SuperGLM(family="gaussian", terms=terms, cluster="date", horizon=5)
    whole.fit_reml(kept, kept["ahead"])
    (its, own), (mean, error) = (m.predict_link(kept[::50], se_fit=True) for m in (model, whole))
    np.testing.assert_allclose(own, error, rtol=1e-6)
    assert np.max(np.abs(its - mean) / error) < 1e-6


def test_the_c_guide_runs(tmp_path, monkeypatch):
    """Write the guide's header, build its program with its command and get the score it prints."""
    monkeypatch.chdir(tmp_path)  # The guide writes score.h.
    path, made = _ROOT / "docs/how-to/score-a-model-in-c.md", {"__name__": "__main__"}
    for index, block in enumerate(_python_blocks(path), 1):
        exec(compile(block, f"{path}#python-{index}", "exec"), made)
    fenced = re.compile(r"^```(c|bash|text)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
    blocks = dict(fenced.findall(path.read_text(encoding="utf-8"))[:3])
    row = pd.DataFrame({"temperature": [21.5], "hour": [18.25], "day": ["weekend"]})
    score = made["model"].predict(row)[0]
    assert score == pytest.approx(float(blocks["text"]), rel=1e-7)
    if os.name == "nt" or shutil.which("cc") is None:  # The guide's command is for a Unix shell.
        return  # The header itself is tested in tests/test_c_header.py.
    (tmp_path / "main.c").write_text(blocks["c"], encoding="ascii")
    ran = subprocess.run(blocks["bash"], shell=True, capture_output=True, text=True, check=True)
    assert float(ran.stdout) == pytest.approx(score, abs=1e-9)


@pytest.mark.slow
@pytest.mark.pins_behaviour
def test_distributional_offset_guide_executes_with_supplied_rows():
    """Keep actual guide coverage when excluding it from the scalar fit doubles."""
    rng = np.random.default_rng(129)
    age = np.linspace(18, 80, 100)
    exposure = rng.uniform(0.25, 1.0, len(age))
    adjustment = 0.1 * np.sin(age / 10)
    mean = exposure * np.exp(1.2 + 0.01 * age + adjustment)
    claim_count = rng.negative_binomial(3.0, 3.0 / (3.0 + mean))
    train = pd.DataFrame({"age": age, "log_exposure": np.log(exposure), "adjustment": adjustment})
    new_rows = train.iloc[::7].copy()
    new_exposure = np.linspace(0.3, 0.9, len(new_rows))
    new_adjustment = 0.05 * np.cos(new_rows.age.to_numpy())
    new_rows["log_exposure"] = np.log(new_exposure)
    new_rows["adjustment"] = new_adjustment
    namespace = dict(
        train=train,
        claim_count=claim_count,
        exposure=exposure,
        adjustment=adjustment,
        new_rows=new_rows,
        new_exposure=new_exposure,
        new_adjustment=new_adjustment,
    )
    path = _ROOT / "docs/how-to/specify-distributional-offsets.md"
    for index, block in enumerate(_python_blocks(path), 1):
        exec(compile(block, f"{path}#python-{index}", "exec"), namespace)
    coef = namespace["model"].coef_
    expected = np.exp(
        coef["mean:(intercept)"]
        + coef["mean:age"] * new_rows.age.to_numpy()
        + np.log(new_exposure)
        + new_adjustment
    )
    np.testing.assert_allclose(namespace["prediction"], expected, rtol=2e-13)


def _quote_book() -> dict[str, object]:
    """Generate synthetic motor policy and claim frames matching the columns of the quote-uncertainty guide."""
    rng = np.random.default_rng(20261224)
    n = 3_000
    book = pd.DataFrame(
        {
            "DrivAge": rng.integers(18, 91, n).astype(float),
            "VehAge": rng.integers(0, 21, n).astype(float),
            "BonusMalus": rng.choice([50.0, 57.0, 68.0, 95.0], n, p=[0.55, 0.15, 0.15, 0.15]),
            "VehPower": rng.integers(4, 16, n).astype(float),
            "VehBrand": rng.choice(["B1", "B2", "B12"], n),
            "Region": rng.choice([f"R{one}" for one in range(70, 80)], n),
        },
        index=[f"policy {one}" for one in rng.permutation(n)],
    )
    log_exposure = np.log(rng.uniform(0.2, 1.0, n))
    by_region = 0.3 * np.sin(book["Region"].str[1:].astype(int).to_numpy())
    rate = np.exp(-0.7 + 0.02 * (book["BonusMalus"].to_numpy() - 50.0) + by_region)
    claims = book.sample(900, replace=True, random_state=2)[["DrivAge", "VehBrand"]]
    amount = rng.gamma(2.0, 500.0 * np.exp(0.004 * claims["DrivAge"].to_numpy()))
    claims["ClaimAmount"] = amount
    return {
        "book": book,
        "log_exposure": log_exposure,
        "n_claims": rng.poisson(rate * np.exp(log_exposure)).astype(float),
        "claims": claims,
        "amount": amount,
    }


@pytest.mark.filterwarnings("ignore")
def test_the_blank_values_guide_runs_as_written(capsys) -> None:
    """Execute ``rate-blank-values.md`` in order on a synthetic book to verify refusals, segment checks, the two-line fix, and claim-filled fields."""
    page = _ROOT / "docs/how-to/rate-blank-values.md"
    rng, n = np.random.default_rng(3), 10_000
    driver = np.round(rng.uniform(18.0, 85.0, n))
    bonus = np.clip(np.round(50.0 + 3.0 * (45.0 - driver) + rng.normal(0.0, 20.0, n)), 50.0, 150.0)
    policies = pd.DataFrame({"VehAge": rng.integers(0, 21, n)})
    X = pd.DataFrame(
        {
            "VehAge": policies["VehAge"].astype(float).mask(rng.random(n) < 0.10),
            "DrivAge": driver,
            "BonusMalus": bonus,
            "VehBrand": rng.choice(["B1", "B2", "B12"], n),
        }
    )
    claims = rng.poisson(0.6 * np.exp((bonus - 50.0) / 40.0)).astype(float)
    shown = {
        "np": np,
        "pd": pd,
        "sg": superglm,
        "rng": rng,
        "n": n,
        "policies": policies,
        "X": X,
        "claims": claims,
        "offset": np.zeros(n),
        "train": rng.random(n) < 0.5,
    }
    refused, *blocks = _python_blocks(page)
    with pytest.raises(ValueError, match="'VehAge'.*rows are blank"):
        exec(compile(refused, f"{page}#python-1", "exec"), shown)
    for index, block in enumerate(blocks, 2):
        exec(compile(block, f"{page}#python-{index}", "exec"), shown)

    table, held, rows = (shown[name] for name in ("table", "held", "B"))
    young = list(table.label).index("18-24")
    assert table.lower[young] > 1.2
    expected = shown["two"].predict(rows[held])
    band = (rows["AgeBand"][held] == "18-24").to_numpy()
    assert claims[held][band].sum() / expected[band].sum() == pytest.approx(1.0, abs=0.2)
    assert shown["bad"].term_inference("VehAge").missing.relativity < 0.5
    printed = capsys.readouterr().out
    assert "VehAge[(missing)]" in printed and "scale | a blank over the average" in printed


def test_the_extra_zeros_guide_runs_as_written() -> None:
    """The extra-zeros guide's code blocks run in order, converge and match the simulated averages."""
    page = _ROOT / "docs/how-to/fit-a-model-with-extra-zeros.md"
    shown: dict[str, object] = {}
    for index, block in enumerate(_python_blocks(page), 1):
        exec(compile(block, f"{page}#python-{index}", "exec"), shown)
        fitted = shown[{2: "same_form_as_elsewhere", 3: "tied"}.get(index, "model")]
        rows, y = (
            shown[name] for name in (("policies", "cost") if index == 4 else ("people", "visits"))
        )
        assert fitted.result_.converged
        assert fitted.predict(rows).mean() == pytest.approx(y.mean(), rel=0.02)
        assert fitted.predict_zero(rows)["zero"].mean() == pytest.approx((y == 0).mean(), rel=0.02)


def test_the_explain_guide_runs_as_written() -> None:
    """The guide's blocks run in order, and its steps lead from the reference row to ``predict``."""
    page = _ROOT / "docs/how-to/explain-one-prediction.md"
    shown: dict[str, object] = {}
    for index, block in enumerate(_python_blocks(page), 1):
        exec(compile(block, f"{page}#python-{index}", "exec"), shown)
    model, saturday, reference = (shown[name] for name in ("model", "saturday", "reference"))
    steps = shown["found"].table()
    assert steps.before.iloc[0] == pytest.approx(model.predict(reference)[0])
    assert steps.after.iloc[-1] == pytest.approx(model.predict(saturday)[0])
    assert f"{steps.before.iloc[0]:.0f} rides" in page.read_text(encoding="utf-8")


def test_the_report_guide_runs_as_written() -> None:
    """The guide's blocks run in order; both forms of the rate give the same averages."""
    page = _ROOT / "docs/how-to/report-on-a-model.md"
    shown: dict[str, object] = {}
    for index, block in enumerate(_python_blocks(page), 1):
        exec(compile(block, f"{page}#python-{index}", "exec"), shown)
    answers = shown["report"].findings.set_index("check")["answer"]
    assert list(answers[answers == "over your limit"].index) == ["Surprises", "Spread"]
    counts, rates = (shown[name].findings.set_index("check") for name in ("by_count", "by_rate"))
    ends = ["low", "high"]
    for check in ("Averages", "By prediction"):
        assert list(counts.loc[check, ends]) == pytest.approx(
            list(rates.loc[check, ends]), rel=1e-5
        )


@pytest.mark.filterwarnings("ignore")
def test_the_quote_guide_runs_as_written() -> None:
    """Every Python block in ``how-sure-is-a-quote.md`` must execute cleanly and reproduce the combined frequency-severity predictions."""
    page = _ROOT / "docs/how-to/how-sure-is-a-quote.md"
    shown = _quote_book()
    for index, block in enumerate(_python_blocks(page), 1):
        exec(compile(block, f"{page}#python-{index}", "exec"), shown)
    frequency, quotes, typical = (shown[name] for name in ("frequency", "quotes", "typical"))

    parts = shown["parts"].sum(axis=1)
    ratio = frequency.predict(quotes) / frequency.predict(typical)
    np.testing.assert_allclose(np.exp(parts), ratio, rtol=1e-9)
    assert shown["change"].shape == (1000,) and not shown["refer"].any()
    loss_cost = [block for block in _python_blocks(page) if "np.hypot" in block]
    for asked in (quotes, pd.concat([quotes, typical.set_axis(["Q19"])])):
        shown["quotes"] = asked
        for block, severity in zip(loss_cost, ("severity", "severity_law"), strict=True):
            exec(compile(block, f"{page}#loss-cost", "exec"), shown)
            cost = shown["loss_cost" if severity == "severity" else "loss_cost_law"]
            expected = frequency.predict(asked) * np.asarray(shown[severity].predict(asked))
            np.testing.assert_allclose(cost["mean"], expected, rtol=1e-12)
            assert (cost["low"] < cost["mean"]).all() and (cost["mean"] < cost["high"]).all()
            assert cost.index.equals(asked.index)


@pytest.mark.filterwarnings("ignore")
def test_the_deployed_service_answers_a_quote_without_an_error(tmp_path, monkeypatch) -> None:
    """The deployment handler must serialise undetermined interval endpoints as JSON ``null`` rather than failing on ``NaN``."""
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"brand": rng.choice(["B1", "B2", "B14"], 900)})
    y = np.where(X["brand"] == "B14", 0.0, rng.poisson(0.8, 900))
    family = superglm.NegativeBinomialLS()
    model = superglm.SuperLSS(family, family.mean(superglm.cat("brand")), family.theta())
    joblib.dump(model.fit(X, y), tmp_path / "severity.joblib")
    monkeypatch.chdir(tmp_path)
    page = (_ROOT / "docs/how-to/deploy-a-fitted-model.md").read_text(encoding="utf-8")
    (block,) = [one for one in re.findall(r"```py\n(.*?)```", page, re.S) if "def handler" in one]
    service: dict = {}
    exec(compile(block, "the deployed service", "exec"), service)
    request = SimpleNamespace(get_json=lambda: {"rows": {"brand": ["B1", "B14"]}})
    body = json.loads(json.dumps(service["handler"](request), allow_nan=False))
    assert None not in body["mean"]
    for end in ("mean_lower", "mean_upper"):
        assert [found is None for found in body[end]] == [False, True]


@cache
def _large_loss_claims(low_limits: bool) -> pd.DataFrame:
    """Burr XII claims with a 25,000 threshold near their 90% point and limits on a fifth."""
    rng = np.random.default_rng(20261201)
    n = 1_500
    claims = pd.DataFrame(
        {
            "DrivAge": rng.integers(18, 91, n).astype(float),
            "Region": rng.choice(["R11", "R24", "R82", "R93"], n),
            "BonusMalus": rng.integers(50, 151, n).astype(float),
            "VehPower": rng.integers(4, 16, n).astype(float),
            "log_index": 0.05 * rng.standard_normal(n),
            "count": rng.integers(1, 3, n),
        }
    )
    burr = (rng.uniform(size=n) ** (-1.0 / 1.3) - 1.0) ** 0.5
    scale = np.exp(0.004 * (claims["BonusMalus"] - 100.0) + claims["log_index"])
    loss = 9_000.0 * scale.to_numpy() * burr
    limits = [10_000.0, 100_000.0] if low_limits else [100_000.0]
    limit = np.where(rng.uniform(size=n) < 0.2, rng.choice(limits, n), np.inf)
    claims["paid"] = np.minimum(loss, limit)
    claims["at_limit"] = loss > limit
    return claims


def _section_blocks(path: Path, heading: str) -> list[str]:
    """The Python blocks under ``heading``, up to the next heading of its level or above."""
    text = path.read_text(encoding="utf-8")
    start = text.index(heading)
    level = len(heading) - len(heading.lstrip("#"))
    after = re.compile(rf"^#{{1,{level}}} ", re.M).search(text, start + len(heading))
    return _PYTHON_FENCE.findall(text[start : after.start() if after else len(text)])


@pytest.mark.filterwarnings("ignore")
def test_the_large_loss_stories_run_as_written(tmp_path, monkeypatch):
    """The guide's Splice stories and the API page's example run on simulated claims.

    Story 1 (the layer method) gets limits below the threshold, which it accepts;
    the others get limits above it only, as the split method requires.
    """
    monkeypatch.chdir(tmp_path)
    guide = _section_blocks(
        _ROOT / "docs/how-to/fit-a-distributional-model.md", "### Large-loss model: body plus tail"
    )
    api = _section_blocks(_ROOT / "docs/api/distributional/fit.md", "## Splice")
    assert len(guide) == 5 and len(api) == 1
    fitted = []
    for index, block in enumerate([*guide, *api]):
        claims = _large_loss_claims(low_limits=index == 0)
        namespace = {"claims": claims.copy(), "new": claims.iloc[:5].copy()}
        exec(compile(block, f"large-loss-block-{index + 1}", "exec"), namespace)
        fitted.append(namespace["splice"])
    layer, split, generalized, declared, from_models, from_models_api = fitted

    assert layer.method == "layer" and layer.exceedance_ is None
    restored = joblib.load(tmp_path / "large-loss.joblib")
    new = _large_loss_claims(low_limits=True).iloc[:5]
    np.testing.assert_array_equal(restored.predict(new), layer.predict(new))
    assert split.method == "split" and split.exceedance_ is not None
    assert isinstance(generalized.body_.family, superglm.GeneralizedGammaLSS)
    assert generalized.body_.family.parametrisation == "mean"
    assert np.all(np.isfinite(generalized.predict(new)))
    # Story 4's names cover every smoothing strength of every piece: none is left at a
    # default, so lambdas_ returns exactly the names passed.
    assert declared.lambdas_ == {
        "body.mean:DrivAge#wiggle": 3.0,
        "tail.scale:VehPower#wiggle": 10.0,
        "exceedance.DrivAge": 2.0,
    }
    assert from_models.lambdas_["exceedance.DrivAge"] == 0.5
    assert from_models_api.lambdas_ == from_models.lambdas_


def test_the_stretch_end_the_fit_finds_reads_as_the_page_says() -> None:
    """Each block fits a model whose paragraph is the one quoted under it."""
    page = _ROOT / "docs" / "how-to" / "constrain-a-smooth.md"
    heading = "## A stretch end the fit finds"
    section = page.read_text(encoding="utf-8").split(f"\n{heading}\n")[1]
    quoted = [
        " ".join(quote.replace("\n> ", " ").split())
        for quote in re.findall(r"^> ((?:.+\n> )*.+)$", section, re.MULTILINE)
    ]
    namespace: dict = {}
    found = []
    for block in _section_blocks(page, heading):
        exec(compile(block, f"{page.name}#{heading}", "exec"), namespace)
        if "model" in namespace:
            found.extend(namespace.pop("model").change_points)
    turn, _, knee, shared = found
    assert (turn.position, turn.about_as_well) == (45.0, (45.0, 50.0))
    assert knee.position == 18.0 and knee.cost == pytest.approx(3.5, abs=0.01)
    assert (shared.position, shared.about_as_well) == (45.0, (45.0, 50.0))

    point, C = superglm.change_point(), superglm.Constraint.fit
    rules = C.increasing.below(point) & C.flat.above(point)
    density = superglm.s("density", kind="ps", knots=list(range(1, 10)), constraint=rules)
    rising = superglm.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        terms=[*map(superglm.s, ("age", "value", "mileage")), density],
    ).fit_reml(namespace["df"], namespace["y"])
    found.insert(3, rising.change_point(point))
    assert [" ".join(each.sentences) for each in found] == quoted


def test_native_fit_and_profile_examples_configure_features_explicitly() -> None:
    checked: list[str] = []
    family_methods: set[str] = set()
    offenders: list[str] = []

    for block in _published_python_blocks():
        tree = ast.parse(block.source, filename=block.filename)
        method_names = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _NATIVE_FIT_OR_PROFILE_METHODS
        }
        constructors = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "SuperGLM"
        ]
        is_family_example = block.path.name == "families-and-weights.md"
        if not constructors or (not method_names and not is_family_example):
            continue

        checked.append(block.filename)
        if block.path.name == "families-and-weights.md":
            family_methods.update(method_names)
        for constructor in constructors:
            feature_keywords = [
                keyword
                for keyword in constructor.keywords
                if keyword.arg in ("features", "terms")
                and not (isinstance(keyword.value, ast.Constant) and keyword.value.value is None)
            ]
            if not feature_keywords:
                offenders.append(block.filename)

    assert len(checked) >= 20
    assert {"estimate_p", "estimate_theta", "fit"} <= family_methods
    assert not offenders, f"native fit/profile examples omit features= or terms=: {offenders}"


def test_families_binomial_example_executes_real_fit_with_features() -> None:
    block = _python_block_after_heading(
        _ROOT / "docs/explanation/families-and-weights.md",
        "## Binomial (binary classification)",
    )
    frame = pd.DataFrame({"age": [-1.0, -1.0, -0.5, -0.5, 0.5, 0.5, 1.0, 1.0]})
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    namespace = {
        "df": frame,
        "features": {"age": superglm.Numeric()},
        "y": y,
    }

    exec(compile(block, "docs/explanation/families-and-weights.md#binomial", "exec"), namespace)

    model = namespace["model"]
    probabilities = namespace["probabilities"]
    assert isinstance(model, superglm.SuperGLM)
    assert model.result is not None
    assert model._feature_order == ["age"]
    np.testing.assert_allclose(probabilities, np.full(len(frame), 0.5), atol=1e-8)


def test_corrected_shape_api_docstrings_remain_current() -> None:
    cardinal_doc = inspect.getdoc(CardinalCRSpline)
    monotonize_doc = inspect.getdoc(superglm.SuperGLM.monotonize)

    assert cardinal_doc is not None
    assert "Constraint.postfit.increasing" in cardinal_doc
    assert "Constraint.postfit.convex" in cardinal_doc
    assert "Fit-time shape constraints are not implemented" in cardinal_doc
    assert "monotone_mode" not in cardinal_doc

    assert monotonize_doc is not None
    assert "Constraint.postfit.*" in monotonize_doc
    assert "weighted shape projection" in monotonize_doc
    assert "isotonic regression" not in monotonize_doc


def test_workflow_cross_validation_example_supplies_splitter(
    monkeypatch,
) -> None:
    calls: list[dict[str, object]] = []

    def recording_cross_validate(
        model,
        X,
        y,
        *,
        cv,
        sample_weight=None,
        offset=None,
        fit_mode="fit",
        scoring=("deviance",),
        return_oof=False,
    ):
        calls.append(
            {
                "model": model,
                "X": X,
                "y": y,
                "cv": cv,
                "sample_weight": sample_weight,
                "offset": offset,
                "fit_mode": fit_mode,
                "scoring": scoring,
                "return_oof": return_oof,
            }
        )
        return object()

    monkeypatch.setattr(superglm, "cross_validate", recording_cross_validate)
    block = _python_block_after_heading(
        _ROOT / "docs/how-to/recommended-workflows.md",
        "## 6. Validation And Challenger Comparison",
    )
    namespace = {
        "model": object(),
        "train_df": object(),
        "claims_train": np.arange(10, dtype=np.float64),
        "exposure_train": np.ones(10, dtype=np.float64),
    }

    exec(compile(block, "docs/how-to/recommended-workflows.md#validation", "exec"), namespace)

    assert len(calls) == 1
    assert isinstance(calls[0]["cv"], KFold)
    assert calls[0]["fit_mode"] == "fit_reml"
    assert calls[0]["return_oof"] is True


def test_published_docs_do_not_reference_removed_examples_or_modules() -> None:
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    deployment = (_ROOT / "docs/how-to/deploy-a-fitted-model.md").read_text(encoding="utf-8")
    optimization = (_ROOT / "docs/explanation/solvers-and-internals.md").read_text(encoding="utf-8")

    assert "monotone_mode=" not in readme
    assert "monotone=" not in readme
    assert "scratch/examples/" not in deployment
    for stale_path in (
        "src/superglm/reml_optimizer.py",
        "src/superglm/reml.py",
        "src/superglm/metrics.py",
        "src/superglm/wood_pvalue.py",
    ):
        assert stale_path not in optimization
