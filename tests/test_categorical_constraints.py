"""Relativity caps on plain categoricals: rows ``log lo <= beta_j <= log hi`` per level."""

from __future__ import annotations

import html
import pickle
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    Constraint,
    OrderedCategorical,
    Spline,
    SuperGLM,
    cat,
    collapse_levels,
)
from superglm.distributional.predictor import ShapeConstraintIgnoredWarning
from superglm.features.constraint import ConstraintRules, rules_of
from superglm.solvers.irls_direct._qp import _QP_FEASIBILITY_TOL

C = Constraint.fit
_U = 2.0**-53
_LEVELS = ["A", "B", "C", "D", "E"]
# The most exposed level, A, is the base; B sits above the cap and C below it.
_EFFECT = {"A": 0.0, "B": np.log(2.5), "C": np.log(0.5), "D": 0.1, "E": -0.1}


def _region_rows(n=20_000, seed=7, levels=_LEVELS, effect=_EFFECT, x=False):
    rng = np.random.default_rng(seed)
    p = np.array([0.4, 0.15, 0.15, 0.15, 0.15])[: len(levels)]
    region = np.asarray(levels, dtype=object)[rng.choice(len(levels), n, p=p / p.sum())]
    X = pd.DataFrame({"region": region})
    eta = -1.0 + np.array([effect[r] for r in region])
    if x:
        X["x"] = rng.uniform(0.0, 1.0, n)
        eta = eta + np.sin(2.0 * np.pi * X["x"].to_numpy())
    return X, rng.poisson(np.exp(eta)).astype(float)


def _printed(model, name="region") -> dict:
    """The level relativities ``term_inference`` prints, against the base."""
    ti = model.term_inference(name, with_se=False)
    return {str(level): float(rel) for level, rel in zip(ti.levels, ti.relativity, strict=True)}


def _fit(X, y, spec, *, method="fit", family="poisson", **features):
    model = SuperGLM(family=family, selection_penalty=0.0, features={"region": spec, **features})
    return getattr(model, method)(X, y)


def _assert_in_cap(printed, lo, hi):
    # The QP certifies a point once its scaled slack is within its feasibility
    # tolerance, so a capped relativity may print that far past its bound.
    slack = _QP_FEASIBILITY_TOL + 1e3 * _U
    values = np.array(list(printed.values()))
    assert np.min(values) >= lo * (1.0 - slack)
    assert np.max(values) <= hi * (1.0 + slack)


def test_categorical_cap_binds():
    """Printed relativities lie in the cap, the extremes at its ends, and predict() agrees.

    The intercept is free, so the Poisson score equation for it still balances
    the fitted and observed totals. Mutation: without the cap rows B prints at
    about 2.5 and C at about 0.5.
    """
    X, y = _region_rows()
    model = _fit(X, y, Categorical(constraint=C.cap(0.7, 1.5)))
    printed = _printed(model)
    assert printed["A"] == 1.0
    _assert_in_cap(printed, 0.7, 1.5)
    assert printed["B"] == pytest.approx(1.5, rel=1e-6)
    assert printed["C"] == pytest.approx(0.7, rel=1e-6)
    mu = model.predict(X)
    assert np.sum(mu) == pytest.approx(np.sum(y), rel=1e-6)
    # The printed relativity is the predicted ratio against a base row.
    rows = pd.DataFrame({"region": np.asarray(_LEVELS, dtype=object)})
    ratio = model.predict(rows) / model.predict(rows.iloc[[0]]).item()
    np.testing.assert_allclose(ratio, [printed[level] for level in _LEVELS], rtol=1e3 * _U)
    free = _printed(_fit(X, y, Categorical()))
    assert free["B"] > 2.0 and free["C"] < 0.6


@pytest.mark.parametrize(
    "rule",
    [
        C.increasing,
        C.decreasing,
        C.convex,
        C.concave,
        C.flat,
        C.max_step(0.1),
        C.increasing & C.cap(0.7, 1.5),
        Constraint.postfit.increasing,
    ],
    ids=["increasing", "decreasing", "convex", "concave", "flat", "max_step", "and", "postfit"],
)
def test_categorical_shape_refused(rule):
    """A shape rule on an unordered categorical is refused, naming it and OrderedCategorical."""
    rules = rule if isinstance(rule, ConstraintRules) else ConstraintRules((rule,))
    named = next(r for r in rules if r.kind != "cap")
    with pytest.raises(ValueError, match=rf"{re.escape(named.describe())}.*OrderedCategorical"):
        Categorical(constraint=rule)


def test_categorical_cap_with_selection_penalty_refused():
    """A capped categorical refuses a selection penalty, naming the feature."""
    X, y = _region_rows(n=2_000)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.1,
        features={"region": Categorical(constraint=C.cap(0.7, 1.5))},
    )
    with pytest.raises(NotImplementedError, match=r"'region'.*selection_penalty"):
        model.fit(X, y)


def test_categorical_cap_of_factors_refused_under_identity_link():
    """A cap excluding 0 is refused under an identity link, naming the feature.

    Without link validation, factor bounds on an additive link fit with the wrong scale.
    """
    X, y = _region_rows(n=2_000)
    with pytest.raises(ValueError, match=r"Feature 'region'.*cap\(0\.7, 1\.5\).*contain 0"):
        _fit(X, y, Categorical(constraint=C.cap(0.7, 1.5)), family="gaussian")


@pytest.mark.parametrize(
    ("feature", "spec", "rules"),
    [
        ("region", Categorical(base="A", constraint=C.cap(0.7, 1.5)), "cap(0.7, 1.5)"),
        ("x", Spline(kind="ps", k=6, constraint=C.increasing), "increasing"),
        ("x", Spline(kind="ps", k=10, constraint=C.cap(0.7, 1.5)), "cap(0.7, 1.5)"),
        (
            "region",
            OrderedCategorical(
                order=_LEVELS,
                basis=Spline(kind="ps", k=5, constraint=C.increasing & C.max_step(0.2)),
            ),
            "increasing & max_step(0.2)",
        ),
    ],
    ids=["categorical-cap", "spline-increasing", "spline-cap", "ordered-step"],
)
def test_fit_path_says_it_ignores_fit_time_rules(feature, spec, rules):
    """fit_path takes no constraint rows, so it fits the term unconstrained and says so, once.

    Mutation: without the warning the path published the unconstrained fit silently.
    """
    X, y = _region_rows(n=2_000, x=True)
    X["x"] = X["x"] * 10.0
    model = SuperGLM(family="poisson", features={feature: spec})
    with pytest.warns(ShapeConstraintIgnoredWarning) as record:
        model.fit_path(X, y, lambda_seq=[0.1, 0.001])
    [warned] = [w for w in record if issubclass(w.category, ShapeConstraintIgnoredWarning)]
    message = str(warned.message)
    assert f"fit_path() ignores the fit-time shape rules on {feature!r} ({rules})" in message
    assert "unconstrained" in message and "fit() or fit_reml()" in message
    assert warned.filename == __file__, "the warning points at the caller of fit_path"
    assert model.result is not None


def test_fit_path_fits_a_capped_categorical_unconstrained():
    """The warning is true: the capped level prints outside its cap, as without the cap."""
    X, y = _region_rows(n=20_000, x=True)
    model = SuperGLM(family="poisson", features={"region": Categorical(constraint=C.cap(0.7, 1.5))})
    with pytest.warns(ShapeConstraintIgnoredWarning, match="'region' .cap"):
        model.fit_path(X, y, lambda_seq=[0.1, 0.001])
    assert _printed(model)["B"] > 2.0


def test_fit_path_fits_an_increasing_spline_unconstrained():
    """A plain single-rule spline is fitted as before, now with the disclosure."""
    X, y = _region_rows(n=20_000, x=True)
    model = SuperGLM(
        family="poisson", features={"x": Spline(kind="ps", k=8, constraint=C.increasing)}
    )
    with pytest.warns(ShapeConstraintIgnoredWarning, match="'x' .increasing"):
        model.fit_path(X, y, lambda_seq=[0.1, 0.001])
    grid = pd.DataFrame({"x": np.linspace(0.02, 0.98, 50)})
    assert np.min(np.diff(np.log(model.predict(grid)))) < -0.01  # the sine falls; no increasing


def test_fit_path_names_every_ruled_feature_in_one_warning():
    X, y = _region_rows(n=2_000, x=True)
    model = SuperGLM(
        family="poisson",
        features={
            "region": Categorical(constraint=C.cap(0.7, 1.5)),
            "x": Spline(kind="ps", k=6, constraint=C.increasing),
        },
    )
    with pytest.warns(ShapeConstraintIgnoredWarning) as record:
        model.fit_path(X, y, lambda_seq=[0.1, 0.001])
    [warned] = [w for w in record if issubclass(w.category, ShapeConstraintIgnoredWarning)]
    assert "'region' (cap(0.7, 1.5)), 'x' (increasing)" in str(warned.message)


_NOT_ENFORCED = "not enforced: fit_path"


@pytest.mark.parametrize(
    ("feature", "make", "line"),
    [
        ("region", lambda: Categorical(constraint=C.cap(0.7, 1.5)), "cap(0.7, 1.5)"),
        ("x", lambda: Spline(kind="ps", k=8, constraint=C.increasing), "increasing"),
        (
            "region",
            lambda: OrderedCategorical(
                order=_LEVELS,
                basis=Spline(kind="ps", k=5, constraint=C.increasing & C.max_step(0.2)),
            ),
            "increasing & max_step(0.2)",
        ),
    ],
    ids=["categorical-cap", "spline-increasing", "ordered-step"],
)
def test_rule_lines_say_a_path_did_not_enforce_its_rules(feature, make, line):
    """After fit_path the summary, the term inference and the metrics rows say so; after fit() not.

    Mutation: the rule line kept the build's ``(qp)`` after a path that ignored the rule.
    """
    X, y = _region_rows(n=4_000, x=True)
    path = SuperGLM(family="poisson", features={feature: make()})
    with pytest.warns(ShapeConstraintIgnoredWarning):
        path.fit_path(X, y, lambda_seq=[0.1, 0.001])
    summary = path.summary()
    assert f"mono={line} ({_NOT_ENFORCED})" in str(summary)
    assert "(qp)" not in str(summary)
    assert f"mono={html.escape(line)} ({_NOT_ENFORCED})" in summary._repr_html_()
    assert path.term_inference(feature, with_se=False).monotone == f"{line} ({_NOT_ENFORCED})"
    rows = path.metrics(X, y)._build_coef_rows()
    assert {row.monotone_engine for row in rows if row.monotone} == {_NOT_ENFORCED}
    fitted = SuperGLM(family="poisson", selection_penalty=0.0, features={feature: make()}).fit(X, y)
    assert f"mono={line} (qp, " in str(fitted.summary())
    assert fitted.term_inference(feature, with_se=False).monotone == line


def test_the_summary_says_that_a_level_stands_on_its_cap():
    """A level held on its relativity cap prints a finite error, so the summary rule line reports how many checkpoints bind and omits the count when none bind."""
    rng = np.random.default_rng(5)
    region = rng.choice(list("NSEW"), 8000)
    X = pd.DataFrame({"region": region})
    y = rng.poisson(0.3 * np.where(region == "W", 2.1, 1.0)).astype(float)
    for cap, said in ((1.5, "(qp, 1 of 6 checkpoints bind)"), (4.0, "(qp)")):
        rule = Categorical(base="N", constraint=C.cap(0.25, cap))
        model = SuperGLM(family="poisson", selection_penalty=0.0, features={"region": rule})
        model.fit(X, y)
        for table in (model.summary(), model.metrics(X, y).summary()):
            line = f"mono=cap(0.25, {cap:g}) {said}"
            assert line in str(table) and line in table._repr_html_()


def test_rule_lines_keep_a_flat_stretch_out_of_the_not_enforced_mark():
    """A flat stretch holds on the path: alone its line is plain, beside another rule it is said to hold."""
    X, y = _region_rows(n=4_000, x=True)
    flat = C.flat.within(0.3, 0.7)
    alone = SuperGLM(family="poisson", features={"x": Spline(kind="ps", k=12, constraint=flat)})
    beside_rules = C.decreasing.below(0.3) & flat
    beside = SuperGLM(
        family="poisson", features={"x": Spline(kind="ps", k=12, constraint=beside_rules)}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone.fit_path(X, y, lambda_seq=[0.1, 0.001])
        beside.fit_path(X, y, lambda_seq=[0.1, 0.001])
    assert f"mono={flat.describe()}" in str(alone.summary())
    assert "not enforced" not in str(alone.summary())
    assert alone.term_inference("x", with_se=False).monotone == flat.describe()
    note = f"{_NOT_ENFORCED}; a flat stretch still holds"
    assert f"mono={beside_rules.describe()} ({note})" in str(beside.summary())
    assert (
        beside.term_inference("x", with_se=False).monotone == f"{beside_rules.describe()} ({note})"
    )


def test_fit_path_holds_a_flat_stretch_and_says_so_only_beside_an_ignored_rule():
    """A flat stretch is part of the basis, so fit_path still holds it; it is not an ignored rule."""
    X, y = _region_rows(n=2_000, x=True)
    grid = pd.DataFrame({"x": np.linspace(0.45, 0.55, 20)})
    flat = C.flat.within(0.3, 0.7)
    alone = SuperGLM(family="poisson", features={"x": Spline(kind="ps", k=12, constraint=flat)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the stretch widens to whole knot spans
        warnings.simplefilter("error", ShapeConstraintIgnoredWarning)
        alone.fit_path(X, y, lambda_seq=[0.1, 0.001])
    assert np.ptp(np.log(alone.predict(grid))) < 1e-9
    beside = SuperGLM(
        family="poisson",
        features={"x": Spline(kind="ps", k=12, constraint=C.decreasing.below(0.3) & flat)},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.warns(ShapeConstraintIgnoredWarning) as record:
            beside.fit_path(X, y, lambda_seq=[0.1, 0.001])
    [warned] = [w for w in record if issubclass(w.category, ShapeConstraintIgnoredWarning)]
    assert "'x' (decreasing.below(0.3))" in str(warned.message)
    assert "flat.within" not in str(warned.message)
    assert "a flat stretch is part of the basis and still holds" in str(warned.message)


def test_fit_path_is_silent_with_no_fit_time_rule():
    """Terms without a fit-time rule, a post-fit shape included, take the path as before."""
    X, y = _region_rows(n=2_000, x=True)
    model = SuperGLM(
        family="poisson",
        features={
            "region": Categorical(base="A"),
            "x": Spline(kind="ps", k=6, constraint=Constraint.postfit.increasing),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShapeConstraintIgnoredWarning)
        model.fit_path(X, y, lambda_seq=[0.1, 0.001])
    assert model.result.converged


def test_categorical_cap_under_reml():
    """REML restores the categorical's rows after its passthrough; the fit meets the cap.

    The categorical's design has no SSP map (``R_inv``), so its raw rows are
    installed as they are. Mutation: leaving the stripped rows off prints B
    near 2.5.
    """
    X, y = _region_rows(x=True)
    model = _fit(
        X, y, Categorical(constraint=C.cap(0.7, 1.5)), method="fit_reml", x=Spline(kind="ps", k=8)
    )
    assert len(model._reml_result.lambdas) > 0
    printed = _printed(model)
    _assert_in_cap(printed, 0.7, 1.5)
    assert printed["B"] == pytest.approx(1.5, rel=1e-6)
    group = next(g for g in model._groups if g.feature_name == "region")
    assert group.monotone_engine == "qp" and group.constraints is not None


def test_categorical_grouping_and_unseen():
    """Under a grouping the cap binds on the group columns; unseen rows price at the base.

    B and C are grouped and both sit above the cap. Mutation: without the cap
    rows the group prints near 2.5.
    """
    effect = {"A": 0.0, "B": np.log(2.5), "C": np.log(2.5), "D": np.log(0.5), "E": -0.1}
    X, y = _region_rows(effect=effect)
    grouping = collapse_levels(X["region"], groups={"BC": ["B", "C"]})
    spec = Categorical(grouping=grouping, unseen="base", constraint=C.cap(0.7, 1.5))
    model = _fit(X, y, spec)
    printed = _printed(model)
    _assert_in_cap(printed, 0.7, 1.5)
    assert printed["B"] == printed["C"] == pytest.approx(1.5, rel=1e-6)
    assert printed["D"] == pytest.approx(0.7, rel=1e-6)
    rows = pd.DataFrame({"region": np.asarray(["A", "Z"], dtype=object)})
    with pytest.warns(UserWarning, match="Z"):
        mu = model.predict(rows)
    assert mu[1] == mu[0]


def test_cat_term_takes_a_cap():
    """``cat(..., constraint=)`` in ``terms=`` prints the relativities of the ``features=`` form.

    Mutation: without the pass-through ``cat`` raises TypeError, or the cap is ignored.
    """
    X, y = _region_rows()
    cap = C.cap(0.7, 1.5)
    model = SuperGLM(family="poisson", selection_penalty=0.0, terms=[cat("region", constraint=cap)])
    printed = _printed(model.fit(X, y))
    assert printed["B"] == pytest.approx(1.5, rel=1e-6)
    expected = _printed(_fit(X, y, Categorical(constraint=cap)))
    assert printed.keys() == expected.keys()
    np.testing.assert_allclose(list(printed.values()), list(expected.values()), rtol=1e3 * _U)


def test_categorical_cap_survives_rebuild():
    """An editor or structure rebuild of a capped categorical keeps the cap."""
    from superglm.features.rebuild import rebuilt_categorical

    spec = Categorical(constraint=C.cap(0.7, 1.5))
    rebuilt = rebuilt_categorical(spec, spec, base="A", grouping=None, data=np.array(_LEVELS))
    assert rebuilt.constraint_rules == spec.constraint_rules


def test_categorical_without_constraint_attribute_loads():
    """A categorical pickled before caps existed loads with no rules and predicts as saved.

    An uncapped build carries no rows and no engine, so it fits as before.
    """
    X, y = _region_rows(n=2_000)
    model = _fit(X, y, Categorical())
    expected = model.predict(X)
    spec = model._specs["region"]
    assert spec.build(X["region"].to_numpy()).constraints is None
    spec.__dict__.pop("_constraint_rules")
    restored = pickle.loads(pickle.dumps(model))
    old = restored._specs["region"]
    assert "_constraint_rules" not in old.__dict__
    assert not rules_of(old) and old.constraint_kind is None
    np.testing.assert_array_equal(restored.predict(X), expected)
    info = old.build(X["region"].to_numpy())
    assert info.constraints is None and info.monotone_engine is None
