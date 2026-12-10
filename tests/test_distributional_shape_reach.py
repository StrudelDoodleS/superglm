"""A rule that reaches a term's interactions, on SuperLSS terms (``.with_interactions``).

A reaching rule on a term of one parameter holds for that parameter's predictor: the term on
its own and together with every interaction that contains it there. Each fit is read where a
user reads it, on the predicted parameter along the term with the other inputs held fixed.
"""

from __future__ import annotations

import pickle
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

import superglm as sg
from superglm.distributional.predictor import ShapeConstraintIgnoredWarning
from superglm.distributional.results.shape import (
    ShapeFit,
    ShapeTermRecord,
    shape_term_sentence,
)
from superglm.distributional.solver.assembly import dense_predictor_matrices
from superglm.distributional.solver.shape import shape_rows
from superglm.features.interaction import SplineCategorical, TensorInteraction

C = sg.Constraint.fit
GRID = np.linspace(0.0, 10.0, 401)
LEVELS = ("N", "S", "E")
BY_LEVEL = [{"r": level} for level in LEVELS]


def _frame(n, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "a": rng.uniform(0, 10, n),
            "b": rng.uniform(0, 5, n),
            "r": rng.choice(LEVELS, n),
        }
    )
    return df, rng


def _state(model):
    return model._model.fit_state


def _along(model, parameter, fixed, column="a"):
    """The log of a predicted parameter along ``column``: one row for each setting of the others."""
    frames = [
        pd.DataFrame({column: GRID, **{k: np.full(GRID.size, v) for k, v in other.items()}})
        for other in fixed
    ]
    return np.log(
        np.vstack([model.predict_parameters(frame)[parameter].to_numpy() for frame in frames])
    )


def _said(caught):
    return " ".join(str(warning.message) for warning in caught)


# ── A rule on the scale, with terms of the same names on the mean ─


def _scale_data(slopes=(0.08, -0.12), n=3000):
    """A coefficient of variation whose log slope in ``a`` is ``slopes[1]`` for level S, else
    ``slopes[0]``, around a mean that rises with ``a``."""
    df, rng = _frame(n)
    a = df["a"].to_numpy()
    cv = np.exp(-1.0 + np.where(df["r"] == "S", slopes[1], slopes[0]) * (a - 5.0))
    return df, rng.gamma(1.0 / cv**2, np.exp(0.5 + 0.05 * a) * cv**2)


def _scale_model(rule, kind="ps", **kw):
    """``rule`` on the scale's ``a``; the mean has terms of the same names and no rule."""
    family = sg.GammaLS()

    def terms(k, rule=None):
        by_level = sg.interaction(SplineCategorical("a", "r"))
        return sg.s("a", kind=kind, k=k, constraint=rule), sg.cat("r", base="N"), by_level

    return sg.SuperLSS(family, family.mean(*terms(5)), family.scale(*terms(7, rule)), **kw)


@pytest.fixture(scope="module")
def ruled_scale():
    """The scale falls with ``a`` for level S; a reaching ``increasing`` on the scale's ``a``."""
    df, y = _scale_data()
    return df, _scale_model(C.increasing.with_interactions).fit_reml(df, y)


@pytest.mark.parametrize(("kind", "discrete"), [("ps", False), ("cr", False), ("ps", True)])
def test_a_rule_on_the_scale_holds_at_every_level_of_its_interaction(kind, discrete):
    df, y = _scale_data()
    plain = _scale_model(C.increasing, kind, discrete=discrete).fit_reml(df, y)
    falls = _along(plain, "scale", BY_LEVEL)[LEVELS.index("S")]
    assert falls[-1] - falls[0] < -0.5, "level S's scale must fall for this to test anything"

    held = _scale_model(C.increasing.with_interactions, kind, discrete=discrete).fit_reml(df, y)
    assert held.result_.converged
    assert np.diff(_along(held, "scale", BY_LEVEL), axis=1).min() >= -1e-9
    shape = _state(held).shape_fit
    assert shape.applied and shape.converged and shape.max_violation <= 1e-9


def test_a_scale_terms_rows_sit_on_the_scale_and_never_on_the_means_terms_of_that_name(
    ruled_scale,
):
    _, held = ruled_scale
    state = _state(held)
    layout = state.layout
    rows = shape_rows(layout, state.compiled_predictors)
    names = np.asarray(layout.coefficient_names)
    touched = {str(name).rsplit("[", 1)[0] for name in names[np.any(rows.A != 0.0, axis=0)]}
    assert touched == {"scale:a", "scale:a:r[E]", "scale:a:r[S]"}

    ((term, rules, at, columns, reached),) = rows.terms
    assert (term, rules) == ("scale:a", "increasing.with_interactions")
    assert at == slice(0, rows.A.shape[0])
    assert all(str(name).startswith("scale:a[") for name in names[columns])
    assert [name for name, _ in reached] == ["a:r", "a:r"]
    first = [str(names[placed.start]) for _, placed in reached]
    assert first == ["scale:a:r[E][0]", "scale:a:r[S][0]"]
    # the term's own rows, then the same rows at the corner of each level with a curve
    own = ~np.any(rows.A[:, np.r_[tuple(placed for _, placed in reached)]] != 0.0, axis=1)
    assert rows.A.shape[0] == 3 * np.count_nonzero(own)
    assert np.all(own[: np.count_nonzero(own)])


def test_the_largest_change_is_that_of_the_term_together_with_its_interactions(ruled_scale):
    df, held = ruled_scale
    state = _state(held)
    shape = state.shape_fit
    (record,) = shape.terms
    assert record.reached == ("a:r",)
    assert record.n_rows == shape.n_rows and 0 < record.n_binding < record.n_rows

    # by the coefficients' names, on the scale's own design
    layout = state.layout
    names = np.asarray(layout.coefficient_names)
    moved = np.asarray(state.solver_result.coefficients) - shape.unconstrained_coefficients
    joint = np.char.startswith(names, "scale:a[") | np.char.startswith(names, "scale:a:r[")
    scale = layout.predictor("scale")
    effect = (
        dense_predictor_matrices(layout)[1] @ np.where(joint, moved, 0.0)[scale.coefficient_slice]
    )
    centred = float(np.max(np.abs(effect - effect.mean())))
    assert record.largest_change == pytest.approx(centred, rel=1e-8)

    # by predictions: within a level every other term changes by one constant, so the term
    # with its interaction moved at least half the spread of the predictor's change there
    before = held._model.predict_eta_at(shape.unconstrained_coefficients, df)[:, 1]
    change = held.predict_link(df)["scale"].to_numpy() - before
    spread = float(np.ptp(change[(df["r"] == "S").to_numpy()]))
    assert spread > 0.3, "the rule must move level S's scale for this to test anything"
    assert record.largest_change >= 0.5 * spread * (1.0 - 1e-9)

    # said of the rows it was measured on: elsewhere the interaction can have moved further
    (finding,) = (f for f in held.diagnose().findings if f.code == "shape.rule")
    size = f"{100 * np.expm1(centred):.1f}% ({centred:.3g} on the log scale)"
    assert finding.headline.startswith(
        f"The rule 'increasing.with_interactions' on scale:a binds at {record.n_binding} of "
        f"{record.n_rows} checkpoints along the curve together with a:r; it moved the curve "
        f"together with a:r by at most {size} on the training rows from the fit without the rule."
    )
    assert finding.observed.endswith(
        f"moved by at most {centred:.3g} on the linear-predictor scale on the training rows."
    )


def test_the_refit_under_reaching_rows_is_the_best_fit_that_meets_them(ruled_scale):
    """The KKT conditions on the stacked rows: feasible, and the penalized score a non-negative
    combination of the rows that bind, read inside the face of any component smoothed out."""
    _, held = ruled_scale
    state = _state(held)
    rows = shape_rows(state.layout, state.compiled_predictors)
    solved = state.solver_result
    beta = np.asarray(solved.coefficients)
    slack = (rows.A @ beta - rows.b) / (np.abs(rows.A) @ np.abs(beta))
    assert slack.min() >= -1e-12
    binding = rows.A[slack <= 1e-9]
    names = np.asarray(state.layout.coefficient_names)
    assert np.any(binding[:, np.char.startswith(names, "scale:a:r[")] != 0.0)
    base = solved.coefficient_face.base
    inside = np.eye(beta.size) if base is None else np.asarray(base.null_basis)
    score, binding = inside.T @ np.asarray(solved.terminal_score), binding @ inside
    pull = binding.T @ optimize.nnls(binding.T, -score)[0]
    assert np.linalg.norm(score + pull) <= 1e-6 * (
        1.0 + np.linalg.norm(score) + np.linalg.norm(pull)
    )


def test_rules_on_two_parameters_terms_of_one_name_each_stay_in_their_own_predictor():
    df, y = _scale_data()
    family = sg.GammaLS()

    def terms(k, rule):
        by_level = sg.interaction(SplineCategorical("a", "r"))
        return sg.s("a", kind="ps", k=k, constraint=rule), sg.cat("r", base="N"), by_level

    model = sg.SuperLSS(
        family,
        family.mean(*terms(5, C.decreasing.with_interactions)),
        family.scale(*terms(7, C.increasing.with_interactions)),
    ).fit_reml(df, y)
    state = _state(model)
    layout = state.layout
    rows = shape_rows(layout, state.compiled_predictors)
    names = np.asarray(layout.coefficient_names)
    assert [(term, rules) for term, rules, *_ in rows.terms] == [
        ("mean:a", "decreasing.with_interactions"),
        ("scale:a", "increasing.with_interactions"),
    ]
    for (term, _, held, columns, reached), predictor in zip(
        rows.terms, layout.predictors, strict=True
    ):
        parameter = term.partition(":")[0]
        placed = [at for _, at in reached]
        touched = names[np.any(rows.A[held] != 0.0, axis=0)]
        assert {str(name).rsplit("[", 1)[0] for name in touched} == {
            f"{parameter}:a",
            f"{parameter}:a:r[E]",
            f"{parameter}:a:r[S]",
        }
        inside = predictor.coefficient_slice
        assert all(inside.start < at.start < at.stop <= inside.stop for at in (columns, *placed))
    # each parameter keeps its own rule in every slice
    assert np.diff(_along(model, "mean", BY_LEVEL), axis=1).max() <= 1e-9
    assert np.diff(_along(model, "scale", BY_LEVEL), axis=1).min() >= -1e-9


# ── The other owners and interaction classes ──────────────────────


@pytest.mark.parametrize("kind", ["cr", "ps"])
def test_a_rule_on_the_mean_holds_at_every_value_of_a_tensors_other_input(kind):
    df, rng = _frame(3000)
    y = rng.gamma(5.0, np.exp(0.5 + (0.12 - 0.045 * df["b"]) * df["a"]) / 5.0)

    def fitted(rule):
        family = sg.GammaLS()
        mean = family.mean(
            sg.s("a", kind=kind, k=7, constraint=rule), sg.s("b", kind=kind, k=6), sg.ti("a", "b")
        )
        return sg.SuperLSS(family, mean, family.scale()).fit_reml(df, y)

    at = [{"b": b} for b in np.linspace(0.0, 5.0, 21)]
    assert np.diff(_along(fitted(C.increasing), "mean", at), axis=1).min() < -1e-4
    assert (
        np.diff(_along(fitted(C.increasing.with_interactions), "mean", at), axis=1).min() >= -1e-9
    )


def test_a_reaching_flat_stretch_is_flat_at_every_value_of_a_tensors_other_input():
    """A flat stretch has no rows and no record: it is held in the term's and the tensor's bases."""
    df, rng = _frame(3000)
    y = rng.gamma(5.0, np.exp(0.5 + (0.12 - 0.045 * df["b"]) * df["a"]) / 5.0)

    def spread(rule):
        family = sg.GammaLS()
        a = sg.s("a", kind="ps", knots=[2.0, 4.0, 6.0, 8.0], boundary=(0.0, 10.0), constraint=rule)
        mean = family.mean(a, sg.s("b", kind="ps", k=6), sg.ti("a", "b"))
        model = sg.SuperLSS(family, mean, family.scale()).fit_reml(df, y)
        assert _state(model).shape_fit is None
        along = _along(model, "mean", [{"b": b} for b in np.linspace(0.0, 5.0, 11)])
        return float(np.ptp(along[:, (GRID >= 4.0) & (GRID <= 6.0)], axis=1).max())

    assert spread(C.flat.within(4, 6)) > 0.05
    assert spread(C.flat.within(4, 6).with_interactions) <= 1e-9


BANDS = [f"B{i}" for i in range(6)]
# Unequal spacing, and the base level (B2) inside the range.
POSITION = dict(zip(BANDS, [0.0, 1.0, 2.5, 3.0, 5.0, 6.0], strict=True))


def test_an_ordered_terms_levels_stay_in_order_at_every_level_of_its_interaction():
    """Read on the training rows' fitted mean, which is one number for each band and level."""
    rng = np.random.default_rng(2)
    n = 3000
    df = pd.DataFrame({"band": rng.choice(BANDS, n), "r": rng.choice(LEVELS, n)})
    slope = np.where(df["r"] == "S", -0.15, 0.10)
    y = rng.gamma(5.0, np.exp(0.5 + slope * df["band"].map(POSITION)) / 5.0)

    def steps(rule):
        family = sg.GammaLS()
        basis = sg.Spline(kind="ps", k=5, constraint=rule)
        ordered = sg.term("band", sg.OrderedCategorical(values=POSITION, base="B2", basis=basis))
        by_level = sg.interaction(SplineCategorical("band", "r"))
        mean = family.mean(ordered, sg.cat("r", base="N"), by_level)
        model = sg.SuperLSS(family, mean, family.scale()).fit_reml(df, y)
        fitted = df.assign(eta=_state(model).retained_rows.fitted_eta[:, 0])
        cells = fitted.groupby(["r", "band"])["eta"].agg(["min", "max"])
        np.testing.assert_allclose(cells["min"], cells["max"], rtol=0, atol=1e-10)
        return np.diff(cells["min"].unstack("band")[BANDS].to_numpy(), axis=1)

    assert steps(C.increasing).min() < -0.05, "level S's bands must fall for this to test anything"
    assert steps(C.increasing.with_interactions).min() >= -1e-9


@pytest.mark.parametrize(("kind", "discrete"), [("ps", False), ("cr", False), ("ps", True)])
def test_an_ordered_terms_levels_stay_in_order_at_every_value_of_a_tensors_other_input(
    kind, discrete
):
    """Each band predicts at or above the one below it, whatever the other input's value."""
    rng = np.random.default_rng(3)
    n = 4000
    df = pd.DataFrame({"band": rng.choice(BANDS, n), "b": rng.uniform(0, 5, n)})
    slope = 0.2 - 0.08 * df["b"]
    y = rng.gamma(5.0, np.exp(0.5 + slope * df["band"].map(POSITION)) / 5.0)
    values = np.linspace(0.0, 5.0, 41)
    at = pd.DataFrame({"band": np.tile(BANDS, 41), "b": np.repeat(values, len(BANDS))})

    def steps(rule):
        family = sg.GammaLS()
        basis = sg.Spline(kind=kind, k=5, constraint=rule)
        ordered = sg.term("band", sg.OrderedCategorical(values=POSITION, base="B2", basis=basis))
        tensor = sg.interaction(TensorInteraction("band", "b"))
        mean = family.mean(ordered, sg.s("b", kind=kind, k=6), tensor)
        model = sg.SuperLSS(family, mean, family.scale(), discrete=discrete).fit_reml(df, y)
        predicted = pickle.loads(pickle.dumps(model)).predict(at)
        np.testing.assert_array_equal(predicted, model.predict(at))
        return np.diff(np.log(predicted).reshape(len(values), len(BANDS)), axis=1)

    assert steps(C.increasing).min() < -0.05, "some bands must fall for this to test anything"
    assert steps(C.increasing.with_interactions).min() >= -1e-9


def test_a_capped_factor_on_the_mean_stays_inside_its_cap_along_its_levels_curves():
    df, rng = _frame(4000)
    a = df["a"].to_numpy()
    eta = 0.5 + 0.05 * a + (df["r"] == "S") * (0.25 + 0.06 * (a - 5.0))
    y = rng.gamma(5.0, np.exp(eta) / 5.0)

    def against_base(rule):
        family = sg.GammaLS()
        by_level = sg.interaction(SplineCategorical("a", "r"))
        mean = family.mean(
            sg.s("a", kind="ps", k=7), sg.cat("r", base="N", constraint=rule), by_level
        )
        model = sg.SuperLSS(family, mean, family.scale()).fit_reml(df, y)
        base, *others = _along(model, "mean", BY_LEVEL)
        return np.asarray(others) - base

    lo, hi = np.log(0.8), np.log(1.25)
    assert against_base(C.cap(0.8, 1.25)).max() > hi + 0.1
    reaching = against_base(C.cap(0.8, 1.25).with_interactions)
    assert reaching.min() >= lo - 1e-9 and reaching.max() <= hi + 1e-9


@pytest.mark.parametrize(("other", "parameter"), [("by", "mean"), ("ti", "scale")])
def test_a_reaching_cap_holds_on_every_slice_under_counts(other, parameter):
    """Each slice stays inside the cap of its own average over the rows, a count being that many."""
    df, rng = _frame(1500)
    counts = np.where(df["a"] > 5.0, 9.0, 1.0)
    slope = np.where(df["r"] == "S", 0.3, 0.1) if other == "by" else 0.05 * df["b"]
    spread = np.exp(-1.5 + slope * (df["a"] - 5.0))
    mean = np.exp(1.0 + slope * df["a"])
    y = rng.gamma(1.0 / spread, mean * spread)

    family = sg.GammaLS()
    a = sg.s("a", kind="cr", k=7, constraint=C.cap(0.8, 1.25).with_interactions)
    if other == "by":
        terms = [a, sg.cat("r", base="N"), sg.interaction(SplineCategorical("a", "r"))]
        at = BY_LEVEL
    else:
        terms = [a, sg.s("b", kind="cr", k=5), sg.ti("a", "b")]
        at = [{"b": b} for b in (0.0, 1.5, 3.0, 5.0)]
    predictors = {"mean": [], "scale": [], parameter: terms}
    model = sg.SuperLSS(
        family,
        family.mean(*predictors["mean"]),
        family.scale(*predictors["scale"]),
        weight_semantics="frequency",
    ).fit_reml(df, y, sample_weight=counts)

    averages = [
        np.average(np.log(model.predict_parameters(df.assign(**held))[parameter]), weights=counts)
        for held in at
    ]
    slices = np.exp(_along(model, parameter, at) - np.array(averages)[:, None])
    assert slices.min() >= 0.8 - 1e-9 and 1.2 < slices.max() <= 1.25 + 1e-9


def test_a_reaching_cap_under_counts_reads_a_held_level_as_the_rows_written_out_do():
    """Level B has no claims above 6, where its curve is held: its average counts each row too."""
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({"a": np.round(rng.uniform(0, 10, n), 2), "r": rng.choice(["A", "B"], n)})
    a, is_b = df["a"].to_numpy(), (df["r"] == "B").to_numpy()
    mean = np.exp(0.5 + is_b * (0.6 - 0.14 * a))
    y = rng.negative_binomial(4.0, 4.0 / (4.0 + mean)).astype(float)
    y[is_b & (a > 6.0)] = 0.0
    counts = np.where(a > 5.0, 4, 1)

    def fitted(df, y, weight=None):
        family = sg.NegativeBinomialLS()
        a = sg.s("a", kind="ps", k=8, constraint=C.cap(0.5, 1.2).with_interactions)
        by_level = sg.interaction(SplineCategorical("a", "r"))
        mean = family.mean(a, sg.cat("r", base="A"), by_level)
        model = sg.SuperLSS(family, mean, family.theta(), weight_semantics="frequency")
        with pytest.warns(UserWarning, match="level 'B': a .* held at its value"):
            return model.fit_reml(df, y, sample_weight=weight)

    model = fitted(df, y, counts.astype(float))
    rows = df.index.repeat(counts)
    written_out = fitted(df.loc[rows].reset_index(drop=True), y[rows])
    np.testing.assert_allclose(model.predict(df), written_out.predict(df), rtol=1e-6)
    held = df.assign(r="B")
    average = np.average(np.log(model.predict(held)), weights=counts)
    curve = np.exp(_along(model, "mean", [{"r": "B"}]) - average)
    assert curve.min() >= 0.5 - 1e-9 and 1.2 - 1e-6 < curve.max() <= 1.2 + 1e-9


# ── What the refit says of a rule it could not apply, and of one already met ──


def test_a_reaching_rule_the_refit_cannot_apply_is_told_apart_from_one_already_met(monkeypatch):
    from superglm.distributional.solver import shape

    # already met: the scale rises at every level, so the fit without the rows is the fit
    df, y = _scale_data(slopes=(0.25, 0.25))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        met = _scale_model(C.increasing.with_interactions).fit_reml(df, y)
    record = _state(met).shape_fit
    assert not record.applied and record.converged and not record.unruled
    assert met.result_.converged
    assert np.diff(_along(met, "scale", BY_LEVEL), axis=1).min() >= -1e-9
    met_said = met.diagnose().render(detail="full")
    assert (
        "The rule 'increasing.with_interactions' on scale:a did not bind: the fitted curve "
        "together with a:r already obeyed it, so the fit is unchanged."
    ) in met_said

    # could not apply: the scale falls for level S and the refit is left no feasible start
    monkeypatch.setattr(shape, "_MAX_PROJECTIONS", 0)
    df, y = _scale_data()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        unruled = _scale_model(C.increasing.with_interactions).fit_reml(df, y)
    record = _state(unruled).shape_fit
    assert record.applied and not record.converged and record.unruled
    assert record.reason == "no_feasible_start" and record.max_violation > 1e-3
    assert not unruled.result_.converged
    falls = _along(unruled, "scale", BY_LEVEL)[LEVELS.index("S")]
    assert falls[-1] - falls[0] < -0.5
    assert "SuperLSS could not apply the shape rules on scale:a" in _said(caught)
    unruled_said = unruled.diagnose().render(detail="full")
    assert (
        "The rule 'increasing.with_interactions' on scale:a could not be applied: the refit "
        "found no start that meets it, so the curve together with a:r is the fit without it"
    ) in unruled_said
    # both records count no binding row and no change: the sentences are what tells them apart
    assert [(t.n_binding, t.largest_change) for t in _state(met).shape_fit.terms] == [(0, 0.0)]
    assert [(t.n_binding, t.largest_change) for t in record.terms] == [(0, 0.0)]
    assert "did not bind" not in unruled_said and "could not be applied" not in met_said


def test_a_rule_that_reaches_nothing_reads_as_it_did():
    """A term with no interaction, or a record saved before rules reached, names none."""
    term = ShapeTermRecord("mean:x", "increasing", 7, 2, 0.1, True)
    assert term.reached == ()
    fit = ShapeFit(
        terms=(term,),
        applied=True,
        converged=True,
        reason="kkt",
        iterations=1,
        backtracks=0,
        n_rows=7,
        n_binding=2,
        max_violation=0.0,
        unconstrained_coefficients=np.zeros(1),
        unconstrained_penalized_log_likelihood=0.0,
        penalized_log_likelihood=0.0,
        covariance="rule_free",
    )
    assert shape_term_sentence(term, fit).startswith(
        "The rule 'increasing' on mean:x binds at 2 of 7 checkpoints along the curve; it moved "
        "the curve by at most 10.5% (0.1 on the log scale) from the fit without the rule."
    )
    reaching = ShapeTermRecord("mean:x", "increasing", 7, 2, 0.1, True, ("x:z", "x:r", "x:q"))
    assert "along the curve together with x:z, x:r and x:q; it moved" in shape_term_sentence(
        reaching, fit
    )


# ── A cap on a link that adds ─────────────────────────────────────


def _location(owner, rule, df, y):
    """A Gaussian location (identity link) with ``rule`` on ``owner``, which has an interaction."""
    family = sg.GaussianLS()
    if owner == "spline":
        terms = [sg.s("a", kind="cr", k=7, constraint=rule), sg.s("b", kind="cr", k=6)]
        terms.append(sg.ti("a", "b"))
    elif owner == "ordered":
        basis = sg.Spline(kind="cr", k=5, constraint=rule)
        ordered = sg.OrderedCategorical(values=POSITION, base="B2", basis=basis)
        terms = [sg.term("band", ordered), sg.s("b", kind="cr", k=6)]
        terms.append(sg.interaction(TensorInteraction("band", "b")))
    else:
        by_level = sg.interaction(SplineCategorical("a", "r"))
        terms = [sg.s("a", kind="cr", k=7), sg.cat("r", base="N", constraint=rule), by_level]
    return sg.SuperLSS(family, family.location(*terms), family.scale()).fit_reml(df, y)


def _location_data(n=1500):
    df, rng = _frame(n)
    df["band"] = rng.choice(BANDS, n)
    eta = 1.0 + (0.12 - 0.045 * df["b"]) * df["a"] + 0.3 * (df["r"] == "S") * (df["a"] - 5.0)
    eta += 0.2 * df["band"].map(POSITION)
    return df, (eta + 0.3 * rng.standard_normal(n)).to_numpy()


@pytest.mark.parametrize(
    ("owner", "column", "limit"),
    [
        ("spline", "a", "cap"),
        ("ordered", "band", "cap"),
        ("ordered", "band", "step"),
        ("factor", "r", "cap"),
    ],
)
def test_a_reaching_cap_on_a_link_that_adds_is_dropped_from_the_term_and_its_interactions(
    owner, column, limit
):
    """Nothing of it stays: no rows, and the interaction on the margins it has without the word."""
    df, y = _location_data()
    limit = C.cap(0.8, 1.25) if limit == "cap" else C.max_step(0.15)
    dropped = re.escape(
        f"SuperLSS ignores {limit.with_interactions.describe()} on location:{column}: a cap or a "
        "step limit bounds a relativity, which a term on this link adds to rather than "
        "multiplies; it is held neither on the term nor on its interactions, which are fitted "
        "as if it were not written"
    )
    with pytest.warns(ShapeConstraintIgnoredWarning, match=f"^{dropped}$"):
        capped = _location(owner, limit.with_interactions, df, y)
    free = _location(owner, None, df, y)
    assert _state(capped).shape_fit is None
    (location, _) = _state(capped).compiled_predictors
    assert all(group.constraints is None for group in location.compiled.groups)
    # a cr margin left on the basis it has without the word gives the fit without the rule
    np.testing.assert_allclose(
        _state(capped).retained_rows.fitted_eta,
        _state(free).retained_rows.fitted_eta,
        rtol=1e-10,
        atol=0,
    )


def test_a_cap_dropped_on_a_link_that_adds_leaves_the_terms_other_rules_reaching():
    df, y = _location_data()
    rules = (C.increasing & C.cap(0.8, 1.25)).with_interactions
    kept = (
        r"SuperLSS ignores cap\(0\.8, 1\.25\)\.with_interactions on location:a: .* it is held "
        r"neither on the term nor on its interactions, and the term's other rules still reach them$"
    )
    with pytest.warns(ShapeConstraintIgnoredWarning, match=kept):
        model = _location("spline", rules, df, y)
    (location, _) = _state(model).compiled_predictors
    (ruled,) = [group for group in location.compiled.groups if group.constraints is not None]
    assert ruled.name == "a" and [name for name, _ in ruled.constraints.linked] == ["a:b"]
    frames = [pd.DataFrame({"a": GRID, "b": b, "r": "N", "band": "B2"}) for b in (0.0, 2.5, 5.0)]
    surface = np.vstack([model.predict_parameters(f)["location"].to_numpy() for f in frames])
    assert np.diff(surface, axis=1).min() >= -1e-9 * np.abs(surface).max()
    # the cap would hold each slice within log(1.25) - log(0.8) of its mean
    assert np.ptp(surface[0]) > 1.0


def test_a_reaching_rule_the_term_cannot_take_is_dropped_from_its_interactions_too():
    """A step limit on a spline is dropped with a warning, as without the word; nothing stays."""
    df, rng = _frame(1500)
    y = rng.gamma(5.0, np.exp(0.5 + (0.12 - 0.045 * df["b"]) * df["a"]) / 5.0)

    def fitted(rule):
        family = sg.GammaLS()
        a, b = sg.s("a", kind="cr", k=7, constraint=rule), sg.s("b", kind="cr", k=6)
        mean = family.mean(a, b, sg.ti("a", "b"))
        return sg.SuperLSS(family, mean, family.scale()).fit_reml(df, y)

    dropped = (
        r"mean:a asked for max_step\(0\.15\)\.with_interactions \(fit\), which cannot be applied "
        r"as written \(.*\), so the smooth is fitted unconstrained, and its interactions as if "
        r"the rule were not written$"
    )
    with pytest.warns(ShapeConstraintIgnoredWarning, match=dropped):
        limited = fitted(C.max_step(0.15).with_interactions)
    assert _state(limited).shape_fit is None
    np.testing.assert_allclose(
        _state(limited).retained_rows.fitted_eta,
        _state(fitted(None)).retained_rows.fitted_eta,
        rtol=1e-10,
        atol=0,
    )


# ── What a reaching rule is refused ───────────────────────────────


def test_superlss_refuses_an_interaction_a_reaching_rule_cannot_hold():
    """A rule its own term cannot take is dropped with a warning; one that cannot reach an
    interaction is refused, with what to change, as SuperGLM refuses it."""
    df, rng = _frame(300)
    y = rng.gamma(5.0, np.exp(0.5 + 0.05 * df["a"]) / 5.0)
    family = sg.GammaLS()
    mean = family.mean(
        sg.s("a", kind="ps", k=7, constraint=C.increasing.with_interactions),
        sg.s("b", kind="cr_cardinal", k=6),
        sg.ti("a", "b"),
    )
    refusal = (
        r"^feature 'a': increasing\.with_interactions cannot reach the interaction 'a:b': 'b' "
        r"is on kind='cr_cardinal'"
    )
    with pytest.raises(ValueError, match=refusal):
        sg.SuperLSS(family, mean, family.scale()).fit_reml(df, y)


def test_a_refused_reach_is_told_from_a_rule_to_drop_by_its_exception_not_its_words(monkeypatch):
    """The refusal stands when its message starts as a term's own build error does: ``Feature 'a': ``."""
    from superglm.features import _reach

    def refused(name, spec, iname, why):
        return ValueError(f"Feature {name!r}: the interaction {iname!r} cannot take the rule")

    monkeypatch.setattr(_reach, "_refuse", refused)
    df, rng = _frame(300)
    y = rng.gamma(5.0, np.exp(0.5 + 0.05 * df["a"]) / 5.0)
    family = sg.GammaLS()
    mean = family.mean(
        sg.s("a", kind="ps", k=7, constraint=C.increasing.with_interactions),
        sg.s("b", kind="cr_cardinal", k=6),
        sg.ti("a", "b"),
    )
    with pytest.raises(ValueError, match=r"^Feature 'a': the interaction 'a:b' cannot take"):
        sg.SuperLSS(family, mean, family.scale()).fit_reml(df, y)
