"""Every public entry point that reads a model's input columns reads its own offset.

A model with ``offset_smooth()`` reads its offset as the column ``sg.OFFSET``, which a
caller's frame never carries. The rule, for every entry point that takes rows: one that
reads term columns itself builds them with ``offset_frame`` from the offset those rows
carry; one that hands its rows to ``fit`` or ``predict`` never selects ``OFFSET`` from the
caller's frame; one with no offset to read refuses and says what to pass. The reference
is the same model fitted on a user copy of the offset (column ``"o"``): each entry point
returns the same numbers for both. A new entry point that takes rows joins ``CASES`` or
``EXEMPT``, or the coverage test fails.
"""

from __future__ import annotations

import inspect
import pickle
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

import superglm as sg
from superglm.editor import EditorSession, edit
from superglm.sklearn import SuperGLMClassifier, SuperGLMRegressor
from superglm.stats import model_tests

matplotlib.use("Agg")

U = np.finfo(np.float64).eps / 2


def _features(name: str) -> dict:
    return {
        "area": sg.Categorical(),
        "age": sg.PSpline(n_knots=8, constraint=sg.Constraint.postfit.increasing),
        name: sg.Spline(k=6, select=True),
    }


def _rows(seed: int, n: int):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"area": rng.choice(["a", "b", "c"], n), "age": rng.uniform(18, 80, n)})
    o = np.log(rng.uniform(0.02, 1.0, n))
    y = rng.poisson(0.3 * np.exp(0.7 * o) * np.where(X["area"] == "b", 1.3, 1.0)).astype(float)
    return X, y, o


@dataclass(frozen=True)
class Side:
    """One model of the pair, with the rows as its caller holds them."""

    model: Any
    name: str  # the offset term: sg.OFFSET, or the user copy "o"
    X: pd.DataFrame
    y: np.ndarray
    o: np.ndarray
    V: pd.DataFrame  # held-out rows
    yv: np.ndarray
    ov: np.ndarray
    tmp: Path

    def fresh(self, family: Any = "poisson") -> sg.SuperGLM:
        return sg.SuperGLM(family=family, features=_features(self.name))

    def session(self, **data) -> EditorSession:
        return edit(
            self.model,
            terms=["area", "age", self.name],
            train_data=(self.X, self.y, None, self.o),
            validation_data=(self.V, self.yv, None, self.ov),
            **data,
        )

    def wrapped(self, frame: pd.DataFrame, offset: np.ndarray) -> pd.DataFrame:
        return frame.assign(log_e=offset)


@pytest.fixture(scope="module")
def pair(tmp_path_factory) -> tuple[Side, Side]:
    X, y, o = _rows(1, 1_200)
    V, yv, ov = _rows(2, 400)
    sides = []
    for name, frame, held in ((sg.OFFSET, X, V), ("o", X.assign(o=o), V.assign(o=ov))):
        model = sg.SuperGLM(family="poisson", features=_features(name)).fit_reml(frame, y, offset=o)
        tmp = tmp_path_factory.mktemp("main" if name == sg.OFFSET else "reference")
        sides.append(Side(model, name, frame, y, o, held, yv, ov, tmp))
    return sides[0], sides[1]


def _numbers(frame: pd.DataFrame) -> np.ndarray:
    return frame.select_dtypes("number").to_numpy(dtype=np.float64)


def _repaired(side: Side, method: str) -> np.ndarray:
    """Repair a copy's shape, then read what the repair retained: the rows, guard and fit."""
    model = pickle.loads(pickle.dumps(side.model))
    getattr(model, method)(side.X, offset=side.o)
    # Screening inherits the fit's offset only for the rows the repair's guard recorded.
    screened = model.screen_interactions(side.X, side.y, candidates=[("area", "age")])
    leverage = model.metrics(side.X, side.y, offset=side.o).leverage
    return np.concatenate(
        [_numbers(screened).ravel(), leverage, model.predict(side.V, offset=side.ov)]
    )


def _term_drop(side: Side) -> np.ndarray:
    refit = side.model.term_drop_diagnostics(side.X, side.y, offset=side.o)
    holdout = side.model.term_drop_diagnostics(
        side.X,
        side.y,
        offset=side.o,
        mode="holdout",
        X_val=side.V,
        y_val=side.yv,
        offset_val=side.ov,
    )
    return np.concatenate([_numbers(refit).ravel(), _numbers(holdout).ravel()])


def _spline_redundancy(side: Side) -> np.ndarray:
    report = side.model.spline_redundancy(side.V, offset=side.ov)[side.name]
    return np.concatenate(
        [[report.effective_rank], report.support_mass, report.adjacent_basis_corr]
    )


def _replicates(side: Side) -> np.ndarray:
    rows = sg.glm_residual_rows(side.model, side.V, side.yv, offset=side.ov)
    replicates = sg.glm_null_replicates(side.model, side.V, rows, n_draws=5)
    return np.concatenate([replicates.quantile.ravel(), replicates.totals.ravel()])


def _cross_validate(side: Side) -> np.ndarray:
    result = sg.cross_validate(side.fresh(), side.X, side.y, offset=side.o, cv=KFold(2))
    # The fingerprint lets the editor's Run CV check these are the rows the folds index.
    assert result.data_fingerprint is not None
    return np.asarray(result.fold_scores["deviance"], dtype=np.float64)


def _figure(build: Callable[[], Any]) -> np.ndarray:
    import matplotlib.pyplot as plt

    build()
    plt.close("all")
    return np.ones(1)


def _vuong(side: Side) -> np.ndarray:
    smaller = sg.SuperGLM(family="poisson", features={"area": sg.Categorical()})
    smaller.fit(side.X[["area"]], side.y, offset=side.o)
    result = sg.vuong_test(side.model, smaller, side.X, side.y, offset=side.o)
    return np.array([result.statistic])


def _model_tests(side: Side) -> np.ndarray:
    """Return dispersion and zero-inflation test statistics, skipping Monte Carlo p-value redraws."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_tests, "_MOST_EVENTS", 0)
        found = [
            test(side.model, side.V, side.yv, offset=side.ov)
            for test in (sg.dispersion_test, sg.score_test_zi)
        ]
    return np.array([one.statistic for one in found])


def _mean_tools(side: Side) -> np.ndarray:
    """compare (both routes), mean reliability and the refit's share on the held-out rows."""
    smaller = sg.SuperGLM(family="poisson", features={"area": sg.Categorical()})
    smaller.fit(side.X[["area"]], side.y, offset=side.o)
    paired = sg.compare(side.model, smaller, side.V, side.yv, offset=side.ov).overall
    method = side.model.compare(smaller, side.V, side.yv, offset=side.ov).overall
    chart = sg.mean_reliability(side.model, side.V, side.yv, offset=side.ov, n_redraws=19)
    edited = side.model.predict(side.V, offset=side.ov)
    refit = smaller.predict(side.V, offset=side.ov) ** 0.25 * edited**0.75
    share = sg.refit_undo(smaller, side.model, refit, side.V, offset=side.ov)
    return np.array(
        [paired["mean_diff"], paired["se"], method["mean_diff"], method["se"]]
        + [chart.mean_score, chart.mcb, chart.dsc, chart.unc, share.share, share.se]
    )


def _threshold_scores(side: Side) -> np.ndarray:
    """CRPS by threshold on the held-out rows: each threshold's Brier score and the totals."""
    chart = sg.crps_by_threshold(side.model, side.V, side.yv, offset=side.ov)
    return np.append(chart.brier_a, [chart.totals["a"]["crps"], chart.totals["a"]["area"]])


def _errors(model: Any, V: pd.DataFrame, beside: pd.DataFrame, **offsets) -> np.ndarray:
    """Return concatenated link predictions, differences, term contributions, SEs, and mean intervals."""
    own = {name: value for name, value in offsets.items() if name == "offset"}
    found = [
        *model.predict_link(V, se_fit=True, **own),
        *model.predict_link(V, reference=beside, se_fit=True, **offsets),
        *model.term_contributions(V, reference=beside, se_fit=True, **offsets),
        model.mean_interval(V, **own),
    ]
    return np.concatenate([np.asarray(one, dtype=np.float64).ravel() for one in found])


def _mean_and_errors(side: Side) -> np.ndarray:
    n = len(side.V)
    return _errors(side.model, side.V, side.X[:n], offset=side.ov, reference_offset=side.o[:n])


def _steps(side: Side) -> np.ndarray:
    """Explain's start and steps; the smooth shares the offset's step, its user copy has its own."""
    beside = {"reference": side.X[: len(side.V)], "reference_offset": side.o[: len(side.V)]}
    part = side.model.explain(side.V, offset=side.ov, **beside).parameters[0]
    of_offset = [part.moves[key] for key in part.moves if key[0] in (sg.OFFSET, "o")]
    others = [part.moves[key] for key in part.moves if key[0] not in (sg.OFFSET, "o")]
    return np.concatenate([part.start, np.sum(of_offset, axis=0), *others])


def _reported(side: Side) -> np.ndarray:
    """Every miss and its range, over all rows and by prediction."""
    groups = side.model.report(side.V, side.yv, offset=side.ov, clusters=False).groups
    own = groups[groups["kind"] != "input"]
    return own[["found", "due", "size", "low", "high"]].to_numpy(float)


def _wrapped_errors(estimator: Any, side: Side) -> np.ndarray:
    n = len(side.V)
    beside = side.wrapped(side.X[:n], side.o[:n])
    return _errors(estimator, side.wrapped(side.V, side.ov), beside)


def _regressor(side: Side) -> np.ndarray:
    # Declared as terms=, the smooth of the offset as offset_smooth() declares it.
    smooth = sg.offset_smooth(k=6) if side.name == sg.OFFSET else sg.s("o", k=6, select=True)
    terms = [sg.cat("area"), sg.term("age", _features(side.name)["age"]), smooth]
    estimator = SuperGLMRegressor(family="poisson", terms=terms, offset="log_e")
    estimator.fit(side.wrapped(side.X, side.o), side.y)
    held = side.wrapped(side.V, side.ov)
    errors = _wrapped_errors(estimator, side)
    return np.concatenate([estimator.predict(held), [estimator.score(held, side.yv)], errors])


def _regressor_offset_only(side: Side) -> np.ndarray:
    # Declared as features= holding the smooth of the offset alone: no caller column.
    features = {side.name: _features(side.name)[side.name]}
    estimator = SuperGLMRegressor(family="poisson", features=features, offset="log_e")
    estimator.fit(side.wrapped(side.X, side.o), side.y)
    held = side.wrapped(side.V, side.ov)
    return np.append(estimator.predict(held), estimator.score(held, side.yv))


def _classifier(side: Side) -> np.ndarray:
    estimator = SuperGLMClassifier(features=_features(side.name), offset="log_e")
    estimator.fit(side.wrapped(side.X, side.o), (side.y > 0).astype(float))
    held = side.wrapped(side.V, side.ov)
    return np.concatenate(
        [
            estimator.predict_proba(held)[:, 1],
            estimator.decision_function(held),
            estimator.predict(held),
            [estimator.score(held, (side.yv > 0).astype(float))],
            _wrapped_errors(estimator, side),
        ]
    )


def _edited(side: Side) -> EditorSession:
    session = side.session()
    session.select_levels("area", ["b"]).shift("area", 0.1)
    return session


def _held_refit(side: Side) -> np.ndarray:
    session = _edited(side)
    held = ["area", side.name]
    clone = session.refit_with_edited_offset(terms=held, method="fit")
    offset = side.ov + session.edited_offset(held, X=side.V, offset=side.ov)
    return clone.predict(side.V, offset=offset)


def _staged_knots(side: Side) -> np.ndarray:
    session = side.session()
    session.stage_structural("knots", side.name, {"count": 4, "strategy": "quantile"})
    session.refit_pending(method="fit")
    return session.model.predict(side.V, offset=side.ov)


def _replaced_knots(side: Side) -> np.ndarray:
    """A structural replacement refitted at once, given the caller's own rows and offset."""
    session = side.session()
    params = {"count": 4, "strategy": "quantile"}
    session.replace_with_knots(side.name, params, X=side.X, y=side.y, offset=side.o)
    return session.model.predict(side.V, offset=side.ov)


def _editor(side: Side) -> np.ndarray:
    from superglm.editor.diagnose import all_rows_worst_rows
    from superglm.editor.payloads import session_payload

    session = side.session(
        cv=sg.cross_validate(side.fresh(), side.X, side.y, offset=side.o, cv=KFold(2))
    )
    session_payload(session)
    # Run CV recognises the rows its folds index, and the costly rows are listed.
    assert session.cv_check.reason is None
    worst = all_rows_worst_rows(side.model, session._evaluation_data["train"])
    return np.array([row["cost"] for row in worst["rows"]])


def _updated(side: Side) -> np.ndarray:
    """A Gaussian fit on the first rows, then an update from the others."""
    first, features = len(side.y) // 2, _features(side.name)
    del features["age"]  # Its shape rule is one that update() does not support.
    model = sg.SuperGLM(family="gaussian", features=features)
    model.fit_reml(side.X[:first], side.y[:first], offset=side.o[:first])
    model.update(side.X[first:], side.y[first:], offset=side.o[first:])
    return model.predict(side.V, offset=side.ov)


#: Each case: the entry points it walks, and a reading of what it returns.
CASES: dict[str, tuple[tuple[str, ...], Callable[[Side], Any]]] = {
    "fit": (
        ("SuperGLM.fit",),
        lambda s: s.fresh().fit(s.X, s.y, offset=s.o).predict(s.V, offset=s.ov),
    ),
    "fit_reml": (("SuperGLM.fit_reml",), lambda s: s.model.predict(s.V, offset=s.ov)),
    "update": (("SuperGLM.update",), _updated),
    "fit_path": (
        ("SuperGLM.fit_path",),
        lambda s: s.fresh().fit_path(s.X, s.y, offset=s.o, n_lambda=3).deviance_path,
    ),
    "fit_ncv": (
        ("SuperGLM.fit_ncv",),
        lambda s: s.fresh().fit_ncv(s.X, s.y, offset=s.o, cv=KFold(3)).predict(s.V, offset=s.ov),
    ),
    "estimate_theta": (
        ("SuperGLM.estimate_theta",),
        lambda s: [
            s.fresh(sg.NegativeBinomial(theta=1.0))
            .estimate_theta(s.X, s.y, offset=s.o, theta_bounds=(0.5, 5.0), xatol=0.1)
            .theta_hat
        ],
    ),
    "estimate_p": (
        ("SuperGLM.estimate_p",),
        lambda s: [
            s.fresh(sg.Tweedie(p=1.5))
            .estimate_p(s.X, s.y, offset=s.o, p_bounds=(1.2, 1.8), xatol=0.1)
            .p_hat
        ],
    ),
    "bind_levels": (
        ("SuperGLM.bind_levels",),
        lambda s: [len(s.fresh().bind_levels(s.X, offset=s.o)._level_bindings or ())],
    ),
    "predict": (("SuperGLM.predict",), lambda s: s.model.predict(s.V, offset=s.ov)),
    "mean_and_errors": (
        ("SuperGLM.predict_link", "SuperGLM.term_contributions", "SuperGLM.mean_interval"),
        _mean_and_errors,
    ),
    "explain": (("SuperGLM.explain",), _steps),
    "report": (("SuperGLM.report",), _reported),
    "pickle": ((), lambda s: pickle.loads(pickle.dumps(s.model)).predict(s.V, offset=s.ov)),
    "metrics": (
        ("SuperGLM.metrics",),
        lambda s: np.append(
            s.model.metrics(s.V, s.yv, offset=s.ov).leverage,
            s.model.metrics(s.X, s.y, offset=s.o).std_deviance_residuals,
        ),
    ),
    "ModelMetrics": (
        ("ModelMetrics",),
        lambda s: sg.ModelMetrics(s.model, s.V, s.yv, offset=s.ov).cooks_distance,
    ),
    "drop1": (("SuperGLM.drop1",), lambda s: _numbers(s.model.drop1(s.X, s.y, offset=s.o))),
    "term_drop_diagnostics": (("SuperGLM.term_drop_diagnostics",), _term_drop),
    "term_importance": (
        ("SuperGLM.term_importance",),
        lambda s: _numbers(s.model.term_importance(s.V, offset=s.ov)),
    ),
    "spline_redundancy": (("SuperGLM.spline_redundancy",), _spline_redundancy),
    "screen_interactions": (
        ("SuperGLM.screen_interactions",),
        lambda s: _numbers(
            s.model.screen_interactions(s.X, s.y, offset=s.o, candidates=[("area", "age")])
        ),
    ),
    "monotonize": (("SuperGLM.monotonize",), lambda s: _repaired(s, "monotonize")),
    "apply_shape_postfit": (
        ("SuperGLM.apply_shape_postfit",),
        lambda s: _repaired(s, "apply_shape_postfit"),
    ),
    "apply_monotone_postfit": (
        ("SuperGLM.apply_monotone_postfit",),
        lambda s: _repaired(s, "apply_monotone_postfit"),
    ),
    "refit_unpenalised": (
        ("SuperGLM.refit_unpenalised",),
        lambda s: s.model.refit_unpenalised(s.X, s.y, offset=s.o).predict(s.V, offset=s.ov),
    ),
    "offset_check": (
        ("SuperGLM.offset_check", "sg.offset_check"),
        lambda s: [
            s.model.offset_check(s.V, s.yv, offset=s.ov).slope,
            sg.offset_check(s.model, s.V, s.yv, offset=s.ov).slope_se,
        ],
    ),
    "discretization_impact": (
        ("SuperGLM.discretization_impact", "sg.discretization_impact"),
        lambda s: np.append(
            s.model.discretization_impact(s.X, s.y, offset=s.o).predictions,
            sg.discretization_impact(s.model, s.X, s.y, offset=s.o).original_predictions,
        ),
    ),
    "rating_tables": (
        (
            "SuperGLM.rating_table_payload",
            "SuperGLM.export_rating_tables",
            "sg.export_rating_tables",
        ),
        lambda s: [
            s.model.rating_table_payload(s.X, s.y, offset=s.o) is not None,
            s.model.export_rating_tables(s.tmp / "a.xlsx", s.X, s.y, offset=s.o).exists(),
            sg.export_rating_tables(s.model, s.tmp / "b.xlsx", s.X, s.y, offset=s.o).exists(),
        ],
    ),
    "plots": (
        ("SuperGLM.plot", "SuperGLM.plot_data", "SuperGLM.plot_diagnostics"),
        lambda s: _figure(
            lambda: (
                s.model.plot(X=s.V, sample_weight=np.ones(len(s.V))),
                s.model.plot_data(X=s.V, sample_weight=np.ones(len(s.V))),
                s.model.plot_diagnostics(s.V, s.yv, offset=s.ov, n_sim=5),
            )
        ),
    ),
    "plot_term_comparison": (
        ("sg.plot_term_comparison",),
        lambda s: _figure(lambda: sg.plot_term_comparison(models={"a": s.model}, X=s.V)),
    ),
    "diagnostics_data": (
        ("SuperGLM.diagnostics_data",),
        lambda s: s.model.diagnostics_data("qq", s.V, s.yv, offset=s.ov)["observed"],
    ),
    "actual_expected_table": (
        ("sg.actual_expected_table",),
        lambda s: sg.actual_expected_table(s.model, s.V, s.yv, s.V["age"], offset=s.ov).expected,
    ),
    "residual_rows": (
        ("sg.glm_residual_rows",),
        lambda s: sg.glm_residual_rows(s.model, s.V, s.yv, offset=s.ov).quantile,
    ),
    "null_replicates": (("sg.glm_null_replicates",), _replicates),
    "model_tests": (
        ("sg.dispersion_test", "sg.score_test_zi"),
        _model_tests,
    ),
    "vuong_test": (("sg.vuong_test",), _vuong),
    "cross_validate": (("sg.cross_validate",), _cross_validate),
    "mean_tools": (
        ("sg.compare", "SuperGLM.compare", "sg.mean_reliability", "sg.refit_undo"),
        _mean_tools,
    ),
    "crps_by_threshold": (("sg.crps_by_threshold",), _threshold_scores),
    "regressor": (
        (
            "SuperGLMRegressor.fit",
            "SuperGLMRegressor.predict",
            "SuperGLMRegressor.score",
            "SuperGLMRegressor.predict_link",
            "SuperGLMRegressor.term_contributions",
            "SuperGLMRegressor.mean_interval",
        ),
        _regressor,
    ),
    "regressor_offset_only": (
        ("SuperGLMRegressor.fit", "SuperGLMRegressor.predict", "SuperGLMRegressor.score"),
        _regressor_offset_only,
    ),
    "classifier": (
        (
            "SuperGLMClassifier.fit",
            "SuperGLMClassifier.predict",
            "SuperGLMClassifier.predict_proba",
            "SuperGLMClassifier.decision_function",
            "SuperGLMClassifier.score",
            "SuperGLMClassifier.predict_link",
            "SuperGLMClassifier.term_contributions",
            "SuperGLMClassifier.mean_interval",
        ),
        _classifier,
    ),
    "editor": ((), _editor),
    "edited_offset": (
        ("EditorSession.edited_offset", "EditorSession.edited_offset_factor"),
        lambda s: np.append(
            _edited(s).edited_offset(["area", s.name]),
            _edited(s).edited_offset_factor(["area", s.name], X=s.V, offset=s.ov),
        ),
    ),
    "refit_with_edited_offset": (("EditorSession.refit_with_edited_offset",), _held_refit),
    "stage_structural": (("EditorSession.stage_structural",), _staged_knots),
    "replace_with_knots": ((), _replaced_knots),
    "to_model": (
        ("EditorSession.to_model",),
        lambda s: _edited(s).to_model(X=s.X, y=s.y, offset=s.o).predict(s.V, offset=s.ov),
    ),
}

#: Entry points that take rows and are not walked here, each with the reason.
EXEMPT = {
    "SuperGLM.reference_row": "reads the columns of X only and takes no offset",
    "SuperGLM.random_effects": "reads only the random effect's own column; means come from predict",
    "EditorSession.reprofile_distribution": (
        "refits a clone through fit: test_offset_input's clone-refit test walks it"
    ),
    "sg.threshold_stability": "a tail model's offset is a column of X (SuperLSS)",
    "sg.splice_mean_excess": "reads a Splice, whose pieces take offsets by name (offsets=)",
    "sg.tail_qq": "reads a Splice, whose pieces take offsets by name (offsets=)",
    "sg.chance_above": "reads a Splice, whose pieces take offsets by name (offsets=)",
    "sg.score_ladder": "reads SuperLSS bodies only, whose offset is a column of X",
    "sg.gg_map": "reads a SuperLSS generalized gamma only, whose offset is a column of X",
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_every_entry_point_reads_the_smooth_of_the_offset_as_a_user_copy(case, pair):
    """The smooth of ``OFFSET`` and a user copy of the offset give the same numbers."""
    model, reference = pair
    _, read = CASES[case]
    found = np.asarray(read(model), dtype=np.float64)
    expected = np.asarray(read(reference), dtype=np.float64)
    scale = np.max(np.abs(expected), initial=1.0)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e3 * U * scale)


def _replaced_offset(side: Side) -> np.ndarray:
    """Refit offsets and the held curves with ``offset=`` replaced on the training rows.

    The smooth of ``OFFSET`` reads the rows the model retained; the user copy has no
    column to replace, so it is given the same rows carrying the new offset.
    """
    new_o, new_ov = side.o[::-1].copy(), side.ov[::-1].copy()
    own = side.name == sg.OFFSET
    X = None if own else side.X.assign(o=new_o)
    V = side.V if own else side.V.assign(o=new_ov)
    held = ["area", side.name]
    session = edit(side.model, terms=["area", "age", side.name])
    session.select_levels("area", ["b"]).shift("area", 0.1)
    clone = session.refit_with_edited_offset(
        terms=held, X=X, y=None if own else side.y, offset=new_o, method="fit"
    )
    curves = _edited(side).edited_offset(held, X=X, offset=new_o)
    return np.concatenate(
        [clone.predict(V, offset=new_ov + session.edited_offset(held, X=V, offset=new_ov)), curves]
    )


def test_a_replaced_offset_on_the_training_rows_is_the_offset_the_smooth_reads(pair):
    """An offset passed with the training rows replaces the one they were fitted with.

    Refit offsets on the rows the model retained, and the held curves on a training split,
    both read the smooth at the new offset: the user copy fitted on rows carrying it gives
    the same numbers.
    """
    model, reference = pair
    found, expected = _replaced_offset(model), _replaced_offset(reference)
    scale = np.max(np.abs(expected), initial=1.0)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e3 * U * scale)


def _knots_at_a_new_offset(side: Side) -> np.ndarray:
    """A knot replacement on the training rows given only a new ``offset=``."""
    new_o = 1.5 * side.o + 0.25
    own = side.name == sg.OFFSET
    X = None if own else side.X.assign(o=new_o)
    session = side.session()
    params = {"count": 4, "strategy": "quantile"}
    session.replace_with_knots(side.name, params, X=X, y=None if own else side.y, offset=new_o)
    return session.model.predict(side.V, offset=side.ov)


@pytest.mark.pins_behaviour
def test_a_knot_replacement_given_a_new_offset_places_its_knots_at_that_offset(pair):
    """Pins that, given only ``offset=``, the knots of the smooth follow that offset.

    The refit places the knots from the rows it reads, and staging reads the same rows,
    so the user copy given those rows carrying the new offset in its column agrees.
    """
    model, reference = pair
    found, expected = _knots_at_a_new_offset(model), _knots_at_a_new_offset(reference)
    scale = np.max(np.abs(expected), initial=1.0)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e3 * U * scale)


def _takes_rows(function) -> bool:
    try:
        return bool({"X", "X_val"} & set(inspect.signature(function).parameters))
    except (TypeError, ValueError):
        return False


@pytest.mark.pins_behaviour
def test_every_public_entry_point_that_takes_rows_is_walked():
    """Pins the walk's reach: each public method or function taking ``X`` is a case or exempt.

    A new one fails here until it joins ``CASES`` (and so follows the rule) or ``EXEMPT``.
    """
    found = {
        f"{owner.__name__}.{name}"
        for owner in (sg.SuperGLM, SuperGLMRegressor, SuperGLMClassifier, EditorSession)
        for name, member in inspect.getmembers(owner, callable)
        if not name.startswith("_") and _takes_rows(member)
    }
    for name in sg.__all__:
        exported = getattr(sg, name)
        if inspect.isclass(exported):
            found |= {name} if _takes_rows(exported.__init__) else set()
        elif callable(exported) and _takes_rows(exported):
            found.add(f"sg.{name}")
    walked = {entry for entries, _ in CASES.values() for entry in entries}
    assert sorted(found - walked - set(EXEMPT)) == []
    assert sorted((walked | set(EXEMPT)) - found) == []


def test_a_wrapper_whose_features_are_the_smooth_of_the_offset_alone_fits_that_smooth():
    """The reviewer's book: ``features={OFFSET: ...}`` predicts what ``offset_smooth()`` does.

    No caller column is read, and the mapping is still the model's, not an intercept-only one.
    """
    o = np.linspace(-2, 0, 200)
    X = pd.DataFrame({"o": o})
    y = 2 * np.exp(0.4 * o)
    by_features = SuperGLMRegressor(
        family="poisson", features={sg.OFFSET: sg.Spline(k=5, select=True)}, offset="o"
    ).fit(X, y)
    by_terms = SuperGLMRegressor(family="poisson", terms=[sg.offset_smooth(k=5)], offset="o").fit(
        X, y
    )
    expected = by_terms.predict(X)
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(by_features.predict(X), expected, rtol=0, atol=1e3 * U * scale)


@pytest.mark.parametrize("method", ["term_importance", "spline_redundancy"])
def test_an_entry_point_given_no_offset_says_to_pass_it(pair, method):
    model, _ = pair
    with pytest.raises(ValueError) as refusal:
        getattr(model.model, method)(model.V)
    assert str(refusal.value) == (
        "This model has a smooth of its offset (a term on '(offset)'), so it reads the offset "
        "as an input; pass offset= with the same values the rows carry"
    )


def test_a_wrapper_with_a_smooth_of_the_offset_and_no_offset_column_says_to_name_it(pair):
    model, _ = pair
    estimator = SuperGLMRegressor(family="poisson", terms=[sg.cat("area"), sg.offset_smooth()])
    with pytest.raises(ValueError) as refusal:
        estimator.fit(model.X, model.y)
    assert str(refusal.value) == (
        "terms= has a term on the model's own offset ('(offset)'), which reads the offset; "
        'name the offset column with offset=, as in offset="log_exposure"'
    )


# --------------------------------------------------------------------------- #
# Other declarations on OFFSET: a spline without select, a categorical
# --------------------------------------------------------------------------- #


def test_a_spline_of_the_offset_without_select_screens_its_pairs_as_a_user_copy():
    """Screening reads an ``OFFSET`` margin from the rows' offset."""
    X, y, o = _rows(3, 1_200)
    tables = []
    for name, frame in ((sg.OFFSET, X), ("o", X.assign(o=o))):
        features = {"area": sg.Categorical(), name: sg.Spline(k=8)}
        model = sg.SuperGLM(family="poisson", features=features).fit(frame, y, offset=o)
        tables.append(_numbers(model.screen_interactions(frame, y, offset=o)))
    np.testing.assert_allclose(tables[0], tables[1], rtol=1e-9, atol=0)


class _ByOffsetLevel:
    """Folds that each hold out one level of the offset entirely."""

    n_splits = 4

    def split(self, X, y=None, groups=None):
        for level in np.unique(groups):
            yield np.flatnonzero(groups != level), np.flatnonzero(groups == level)


@pytest.mark.filterwarnings("ignore::superglm.SeparationWarning", "ignore:Feature:UserWarning")
def test_a_categorical_of_the_offset_fits_binds_and_folds_as_a_user_copy():
    """A level with no events is disclosed, levels bind, and every fold scores, as for a copy."""
    rng = np.random.default_rng(5)
    n = 2_000
    X = pd.DataFrame({"area": rng.choice(["a", "b"], n)})
    term = rng.choice([1, 3, 6, 12], n)
    o = np.log(term / 12.0)
    y = rng.poisson(0.4 * term / 12.0).astype(float)
    y[term == 1] = 0.0  # one level with no events: its coefficient is held, and disclosed
    readings = []
    for name, frame in ((sg.OFFSET, X), ("o", X.assign(o=o))):
        features = {"area": sg.Categorical(), name: sg.Categorical()}
        model = sg.SuperGLM(family="poisson", features=features).bind_levels(frame, offset=o)
        bound = dict(model._level_bindings)[name]
        with pytest.warns(sg.SeparationWarning, match=re.escape(f"{name!r} level")):
            model.fit(frame, y, offset=o)
        result = sg.cross_validate(
            sg.SuperGLM(family="poisson", features=features),
            frame,
            y,
            offset=o,
            cv=_ByOffsetLevel(),
            groups=term,
        )
        readings.append((bound, model.predict(frame, offset=o), result.fold_scores["deviance"]))
    (bound, predicted, scores), (bound_copy, predicted_copy, scores_copy) = readings
    assert bound == bound_copy
    np.testing.assert_allclose(predicted, predicted_copy, rtol=1e-10, atol=0)
    assert np.all(np.isfinite(scores))
    np.testing.assert_allclose(scores, scores_copy, rtol=1e-10, atol=0)
