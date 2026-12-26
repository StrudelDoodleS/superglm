"""A rule that reaches the term's interactions (``.with_interactions``).

The rule then holds for the term on its own and for the term together with
every interaction that contains it, at every value of the other inputs. The
tests read what a user reads, ``model.predict`` on a fine grid, and each
reaching fit has the same model with the plain rule beside it as its control.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import LinearConstraint, minimize

import superglm as sg
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    PolynomialCategorical,
    SplineCategorical,
    TensorInteraction,
)

C = sg.Constraint.fit
KINDS = ("cr", "ps", "bs")


def _frame(n, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "a": rng.uniform(0, 10, n),
            "b": rng.uniform(0, 5, n),
            "r": rng.choice(["N", "S", "E"], n),
        }
    )
    return df, rng


def _built_margins(kind, rule, *, decompose=False, knots=None):
    """A spline ``a`` carrying ``rule`` and a plain ``b``, built, with their tensor."""
    df, _ = _frame(600)
    shape = {"knots": knots, "boundary": (0.0, 10.0)} if knots is not None else {"k": 8}
    a = sg.Spline(kind=kind, constraint=rule, **shape)
    b = sg.Spline(kind=kind, k=7)
    a.build(df["a"].to_numpy())
    b.build(df["b"].to_numpy())
    tensor = TensorInteraction("a", "b", decompose=decompose)
    groups = tensor.build(df["a"].to_numpy(), df["b"].to_numpy(), {"a": a, "b": b})
    return df, a, b, tensor, groups


# ── Interaction margins on the term's own basis ───────────────────


def test_cr_margins_use_the_terms_own_knots():
    """A ``cr`` term that reaches gives its interactions its own basis, and so does its partner."""
    df, a, b, tensor, _ = _built_margins("cr", C.increasing.with_interactions)
    assert np.array_equal(tensor._marginal1.knots, a._knots)
    assert np.array_equal(tensor._marginal2.knots, b._knots)

    by_level = SplineCategorical("a", "r")
    r = sg.Categorical()
    r.build(df["r"].to_numpy())
    by_level.build(df["a"].to_numpy(), df["r"].to_numpy(), {"a": a, "r": r})
    assert by_level._spline_spec is a


@pytest.mark.parametrize("owner", ["a", "b"])
def test_partner_margin_is_non_negative(owner):
    """Both margins of a reached tensor weigh their coefficients by non-negative numbers summing to one.

    The rule is stated at each of the partner's coefficients and holds
    between them only as a weighted average with such weights.
    """
    df, _ = _frame(600)
    rule = C.increasing.with_interactions
    specs = {
        "a": sg.Spline(kind="cr", k=8, constraint=rule if owner == "a" else None),
        "b": sg.Spline(kind="cr", k=7, constraint=rule if owner == "b" else None),
    }
    for name, spec in specs.items():
        spec.build(df[name].to_numpy())
    tensor = TensorInteraction("a", "b")
    tensor.build(df["a"].to_numpy(), df["b"].to_numpy(), specs)
    for margin, hi in ((tensor._marginal1, 10.0), (tensor._marginal2, 5.0)):
        weights = np.asarray(margin.raw_basis_eval(np.linspace(0.0, hi, 2001)))
        assert weights.min() >= 0.0
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-12)


@pytest.mark.pins_behaviour
def test_margins_without_the_word_are_unchanged():
    """Pins the margins of a ``cr`` term whose rule does not reach: the cardinal basis, as before.

    Its weights go negative between the knots, which is why a reaching rule
    moves both margins off it.
    """
    df, a, _, tensor, _ = _built_margins("cr", C.increasing)
    assert not np.array_equal(tensor._marginal1.knots, a._knots)
    weights = np.asarray(tensor._marginal2.raw_basis_eval(np.linspace(0.0, 5.0, 2001)))
    assert weights.min() < -0.01

    by_level = SplineCategorical("a", "r")
    r = sg.Categorical()
    r.build(df["r"].to_numpy())
    by_level.build(df["a"].to_numpy(), df["r"].to_numpy(), {"a": a, "r": r})
    assert type(by_level._spline_spec).__name__ == "CardinalCRSpline"


# ── A reaching flat stretch goes into the interaction's basis ─────


@pytest.mark.parametrize("kind", KINDS)
def test_reaching_flat_is_in_the_interactions_basis(kind):
    """The term's flat rows are held by every column of its interaction margins."""
    knots = [2.0, 4.0, 6.0, 8.0]
    reach = C.flat.within(4, 6).with_interactions
    df, a, _, tensor, _ = _built_margins(kind, reach, knots=knots)
    flat = a._flat_rows
    assert flat.shape[0] > 0
    assert np.abs(flat @ tensor._marginal1.projection).max() <= 1e-10 * np.abs(flat).max()

    by_level = SplineCategorical("a", "r")
    r = sg.Categorical()
    r.build(df["r"].to_numpy())
    by_level.build(df["a"].to_numpy(), df["r"].to_numpy(), {"a": a, "r": r})
    assert np.abs(flat @ by_level._projection).max() <= 1e-10 * np.abs(flat).max()


def test_a_flat_stretch_that_does_not_reach_stays_out_of_the_interaction():
    """The control: without the word, the interaction's margin is free on the stretch."""
    knots = [2.0, 4.0, 6.0, 8.0]
    _, a, _, tensor, _ = _built_margins("ps", C.flat.within(4, 6), knots=knots)
    assert np.abs(a._flat_rows @ tensor._marginal1.projection).max() > 1e-3
    reach = C.flat.within(4, 6).with_interactions
    _, a, _, tensor, _ = _built_margins("ps", reach, knots=knots)
    assert np.abs(a._flat_rows @ tensor._marginal1.projection).max() <= 1e-10


@pytest.mark.parametrize("kind", KINDS)
def test_reaching_flat_with_decompose_is_one_wiggly_group(kind):
    """A margin held flat on a stretch has no line, so the tensor has no bilinear part to split off.

    The whole tensor is then the wiggly group, under both margins' penalties.
    """
    reach = C.flat.within(4, 6).with_interactions
    _, _, _, tensor, groups = _built_margins(
        kind, reach, decompose=True, knots=[2.0, 4.0, 6.0, 8.0]
    )
    assert [info.subgroup_name for info in groups] == ["wiggly"]
    assert groups[0].n_cols == tensor._p1 * tensor._p2
    assert [name for name, _ in groups[0].penalty_components] == ["margin_a", "margin_b"]


# ── The fitted surface keeps the rule in every slice ──────────────


def _curve_per_level_data(n=4000):
    """A curve that rises for two levels and falls for the third."""
    df, rng = _frame(n)
    slope = np.where(df["r"] == "S", -0.15, 0.10)
    return df, rng.poisson(np.exp(-1 + slope * df["a"])).astype(float), rng


def _tensor_data(n=6000, *, curved=False):
    """A slope in ``a`` (or with ``curved`` a bend) that changes sign as ``b`` grows."""
    df, rng = _frame(n)
    if curved:
        eta = -1 + (0.02 - 0.012 * df["b"]) * (df["a"] - 5) ** 2
    else:
        eta = -1 + (0.12 - 0.045 * df["b"]) * df["a"]
    return df, rng.poisson(np.exp(eta)).astype(float), rng


def _fit(model, method, df, y, **kw):
    getattr(model, method)(df, y, **kw)
    return model


def _model(terms, method="fit", **kw):
    if method == "fit":
        kw.setdefault("spline_penalty", 1.0)
    return sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms, **kw)


def _spline(column, kind, rule=None, **kw):
    return sg.s(column, kind=kind, constraint=rule, **kw)


def _by_level(kind, rule, method="fit", **kw):
    terms = [
        _spline("a", kind, rule, k=8),
        sg.cat("r"),
        sg.interaction(SplineCategorical("a", "r")),
    ]
    return _model(terms, method, **kw)


def _tensor(kind, rule, method="fit", *, decompose=False, order=("a", "b"), on="a", **kw):
    rules = {on: rule}
    terms = [
        _spline("a", kind, rules.get("a"), k=8),
        _spline("b", kind, rules.get("b"), k=7),
        sg.ti(*order, decompose=decompose),
    ]
    return _model(terms, method, **kw)


def _slices(model, fixed, *, along="a", lo=0.0, hi=10.0, n=401):
    """The log prediction along ``along`` at each setting of the other columns: one row a setting."""
    grid = np.linspace(lo, hi, n)
    frames = [
        pd.DataFrame({along: grid, **{k: np.full(n, v) for k, v in other.items()}})
        for other in fixed
    ]
    return np.log(np.vstack([model.predict(frame) for frame in frames]))


def _worst_step(model, fixed, **kw):
    """The smallest step of the log prediction along a term, over the listed settings of the others."""
    return float(np.diff(_slices(model, fixed, **kw), axis=1).min())


LEVELS = [{"r": level} for level in ("N", "S", "E")]
B_VALUES = [{"b": b} for b in np.linspace(0.0, 5.0, 41)]
A_VALUES = [{"a": a} for a in np.linspace(0.0, 10.0, 41)]
INCREASING = "increasing"


def _rule(name=INCREASING, reach=True):
    """A rule built inside the test: the word is new, and a module-level use would not collect."""
    rule = getattr(C, name)
    return rule.with_interactions if reach else rule


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("kind", KINDS)
def test_curve_per_level_keeps_the_rule(kind, method, discrete):
    """Each level's curve rises with the rule that reaches; the plain rule lets one fall."""
    df, y, _ = _curve_per_level_data()
    plain = _fit(_by_level(kind, _rule(reach=False), method, discrete=discrete), method, df, y)
    assert _worst_step(plain, LEVELS) < -1e-4
    reach = _fit(_by_level(kind, _rule(), method, discrete=discrete), method, df, y)
    assert reach.result.converged
    assert _worst_step(reach, LEVELS) >= -1e-9


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("decompose", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("kind", KINDS)
def test_tensor_keeps_the_rule(kind, method, decompose, discrete):
    """The surface rises along the term at every value of the partner; the plain rule's does not."""
    df, y, _ = _tensor_data()
    kw = {"decompose": decompose, "discrete": discrete}
    plain = _fit(_tensor(kind, _rule(reach=False), method, **kw), method, df, y)
    assert _worst_step(plain, B_VALUES) < -1e-4
    reach = _fit(_tensor(kind, _rule(), method, **kw), method, df, y)
    assert reach.result.converged
    assert _worst_step(reach, B_VALUES) >= -1e-9


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", ["decreasing", "concave"])
def test_the_tensors_second_margin_keeps_the_rule(kind, name):
    """A rule on the term the tensor names second, falling or bending down, holds in every slice."""
    df, rng = _frame(6000)
    if name == "decreasing":
        eta = -1 - (0.12 - 0.045 * df["b"]) * (df["a"] - 10)
    else:
        eta = -1 - (0.02 - 0.012 * df["b"]) * (df["a"] - 5) ** 2
    y = rng.poisson(np.exp(eta)).astype(float)
    order = 1 if name == "decreasing" else 2
    # Read inside the fitted range: the curve is held constant past it, which bends it there.
    inside = {"lo": df["a"].min(), "hi": df["a"].max()}
    worst = {}
    for reach in (False, True):
        model = _tensor(kind, _rule(name, reach=reach), order=("b", "a")).fit(df, y)
        steps = np.diff(_slices(model, B_VALUES, **inside), n=order, axis=1)
        worst[reach] = float(-steps.max())
    assert worst[False] < -1e-5
    assert worst[True] >= -1e-9


def test_both_parents_of_a_tensor_may_reach():
    """Each parent's rule holds along its own term, at every value of the other."""
    df, rng = _frame(6000)
    eta = -1 + 0.04 * (df["a"] - 5) * (df["b"] - 2.5)
    y = rng.poisson(np.exp(eta)).astype(float)

    def model(reach):
        terms = [
            sg.s("a", kind="ps", k=8, constraint=_rule(reach=reach)),
            sg.s("b", kind="ps", k=7, constraint=_rule(reach=reach)),
            sg.ti("a", "b"),
        ]
        return _model(terms).fit(df, y)

    plain, reach = model(False), model(True)
    assert _worst_step(plain, B_VALUES) < -1e-4
    assert _worst_step(plain, A_VALUES, along="b", hi=5.0) < -1e-4
    assert _worst_step(reach, B_VALUES) >= -1e-9
    assert _worst_step(reach, A_VALUES, along="b", hi=5.0) >= -1e-9


def test_an_ordered_partner_weighs_the_rule_by_its_levels():
    """The rule holds at every level of an ordered partner, whose curve through the levels is a spline."""
    df, rng = _frame(6000)
    bands = [f"B{i}" for i in range(8)]
    df["band"] = np.asarray(bands)[np.minimum((df["b"] * 8 / 5).astype(int), 7)]
    y = rng.poisson(np.exp(-1 + (0.12 - 0.045 * df["b"]) * df["a"])).astype(float)

    def fitted(reach):
        ordered = sg.OrderedCategorical(order=bands, basis=sg.Spline(kind="cr", k=5))
        terms = [
            sg.s("a", kind="cr", k=8, constraint=_rule(reach=reach)),
            sg.term("band", ordered),
            sg.interaction(TensorInteraction("a", "band")),
        ]
        return _model(terms).fit(df, y)

    levels = [{"band": band} for band in bands]
    assert _worst_step(fitted(False), levels) < -1e-4
    assert _worst_step(fitted(True), levels) >= -1e-9


@pytest.mark.parametrize("partner", ["spline", "factor"])
def test_a_reaching_rule_met_at_an_ordered_partners_levels_changes_nothing(partner):
    """Nothing is predicted between its levels, where the curve through them breaks the rule."""
    df, rng = _frame(6000)
    bands = [f"B{i}" for i in range(6)]
    df["band"] = rng.choice(bands, len(df))
    tilt = df["a"] / 10 if partner == "spline" else (df["r"] == "S") * 1.0
    y = np.exp(tilt * (0.2 + 0.8 * df["band"].isin(bands[1::2])))

    def fitted(rule):
        basis = sg.Spline(kind="cr", k=6)
        order = sg.term("band", sg.OrderedCategorical(order=bands, basis=basis))
        owner = (
            sg.s("a", kind="ps", k=6, constraint=rule)
            if partner == "spline"
            else sg.cat("r", base="N", constraint=rule)
        )
        terms = [owner, order, sg.interaction(order, owner)]
        return _model(terms, spline_penalty=1e-2).fit(df, y, tol=1e-10).predict(df)

    met = C.increasing if partner == "spline" else C.cap(0.99, 2.73)
    loose = fitted(C.cap(1e-3, 1e3).with_interactions)
    np.testing.assert_allclose(fitted(met.with_interactions), loose, rtol=1e-6)


def test_a_direction_rule_carries_past_the_fitted_range_and_a_curvature_rule_stops_at_it():
    """Past the fitted range a term is held at its end value, so the surface is level there.

    A direction rule holds across the range's ends. A curvature rule is
    promised inside the range only: a level tail bends the curve at the end.
    """
    df, y, _ = _tensor_data()
    wide = {"lo": -2.0, "hi": 12.0, "n": 561}
    assert _worst_step(_tensor("ps", _rule()).fit(df, y), B_VALUES, **wide) >= -1e-9

    df, y, _ = _tensor_data(curved=True)
    convex = _tensor("ps", _rule("convex")).fit(df, y)
    inside = {"lo": df["a"].min(), "hi": df["a"].max()}
    assert np.diff(_slices(convex, B_VALUES, **inside), n=2, axis=1).min() >= -1e-9
    beyond = _slices(convex, B_VALUES, lo=df["a"].max(), hi=12.0, n=41)
    # Level to rounding: equal rows of a design need not sum to the same last bit.
    np.testing.assert_allclose(beyond, beyond[:, :1].repeat(41, axis=1), rtol=1e-12, atol=0)


def _two_interactions(rule, n=20000):
    df, rng = _frame(n)
    slope = 0.06 - 0.04 * (df["b"] - 2.5) / 2.5 - 0.05 * (df["r"] == "S")
    y = rng.poisson(np.exp(-1 + slope * (df["a"] - 5))).astype(float)
    terms = [
        sg.s("a", kind="ps", k=8, constraint=rule),
        sg.s("b", kind="ps", k=7),
        sg.cat("r"),
        sg.ti("a", "b"),
        sg.interaction(SplineCategorical("a", "r")),
    ]
    return _model(terms).fit(df, y)


def test_two_interactions_hold_together():
    """The rule holds for the term with both its interactions at once, at every pair of partners.

    Rows stated one interaction at a time leave the prediction falling where
    both interactions pull down together.
    """
    corners = [{"b": b, "r": level} for b in np.linspace(0.0, 5.0, 41) for level in ("N", "S", "E")]
    assert _worst_step(_two_interactions(_rule(reach=False)), corners) < -1e-4
    reach = _two_interactions(_rule())
    assert _worst_step(reach, corners) >= -1e-9
    owner = next(group for group in reach._groups if group.name == "a")
    own = reach._specs["a"]._build_monotone_constraints_raw().n_constraints
    # Seven partner coefficients by three levels, with no combination left out: none is the term alone.
    assert owner.constraints.n_constraints == own * (1 + 7 * 3)


@pytest.mark.parametrize("seed", [13, 22, 23, 32])
def test_a_rule_the_data_run_against_fits_as_well_as_no_curve(seed):
    """Nearly every row of the rule binds, and no curve at all keeps it."""
    df, rng = _frame(3000, seed)
    y = rng.poisson(np.exp(-0.05 * df["a"])).astype(float)
    a, r = sg.s("a", constraint=C.increasing.with_interactions), sg.cat("r")
    held, flat = (
        sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms).fit(df, y)
        for terms in ([a, r, sg.interaction(a, r)], [r])
    )
    assert held.result.converged
    assert held.result.deviance <= flat.result.deviance + 1e-6


@pytest.mark.parametrize("kind", KINDS)
def test_convex_reaches(kind):
    """The log prediction bends up along the term at every value of the partner."""
    df, y, _ = _tensor_data(curved=True)
    plain = _tensor(kind, _rule("convex", reach=False)).fit(df, y)
    reach = _tensor(kind, _rule("convex")).fit(df, y)
    # Read inside the fitted range: the curve is held constant past it, which bends it there.
    inside = {"lo": df["a"].min(), "hi": df["a"].max()}
    assert np.diff(_slices(plain, B_VALUES, **inside), n=2, axis=1).min() < -1e-6
    assert np.diff(_slices(reach, B_VALUES, **inside), n=2, axis=1).min() >= -1e-9


def test_stretch_reaches():
    """A rule on a stretch holds there in every slice, and leaves the rest of the range free."""
    df, y, _ = _tensor_data()
    plain = _tensor("ps", C.increasing.above(5)).fit(df, y)
    reach = _tensor("ps", C.increasing.above(5).with_interactions).fit(df, y)
    assert _worst_step(plain, B_VALUES, lo=5.0) < -1e-4
    assert _worst_step(reach, B_VALUES, lo=5.0) >= -1e-9
    assert _worst_step(reach, B_VALUES, hi=5.0) < -1e-4


def _per_unit(model, fixed, **kw):
    """The factor the prediction changes by over one unit of ``a``, in every slice."""
    lo, hi, n = kw.get("lo", 0.0), kw.get("hi", 10.0), kw.get("n", 401)
    return np.exp(np.diff(_slices(model, fixed, **kw), axis=1) * (n - 1) / (hi - lo))


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("kind", ["cr", "ps"])
def test_a_reaching_slope_limit_holds_for_a_curve_per_level(kind, discrete):
    """Every level's curve changes by at most 5% a unit; the plain limit leaves one steeper."""
    df, y, _ = _curve_per_level_data()
    limit = C.max_step(0.05, per=1)
    plain = _per_unit(_by_level(kind, limit, discrete=discrete).fit(df, y), LEVELS)
    assert plain.min() < 0.93 and plain.max() > 1.07
    reach = _by_level(kind, limit.with_interactions, discrete=discrete).fit(df, y)
    assert reach.result.converged
    ratio = _per_unit(reach, LEVELS)
    assert 0.95 * (1 - 1e-9) <= ratio.min() <= 0.95 * (1 + 1e-6)
    assert 1.05 * (1 - 1e-6) <= ratio.max() <= 1.05 * (1 + 1e-9)


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("kind", ["cr", "ps"])
def test_a_reaching_slope_limit_holds_across_a_tensor(kind, discrete):
    """The same at every value of a spline partner, under estimated smoothing too."""
    df, y, _ = _tensor_data()
    limit = C.max_step(0.05, per=1)
    for method in ("fit", "fit_reml"):
        plain = _fit(_tensor(kind, limit, method, discrete=discrete), method, df, y)
        ratio = _per_unit(plain, B_VALUES)
        assert ratio.min() < 0.93 and ratio.max() > 1.07
        reach = _tensor(kind, limit.with_interactions, method, discrete=discrete)
        ratio = _per_unit(_fit(reach, method, df, y), B_VALUES)
        assert ratio.min() >= 0.95 * (1 - 1e-9) and ratio.max() <= 1.05 * (1 + 1e-9)


def test_a_reaching_slope_limit_holds_where_two_interactions_meet():
    """Each interaction alone keeps the limit; the two together would break it."""
    corners = [{"b": b, "r": level} for b in np.linspace(0.0, 5.0, 41) for level in ("N", "S", "E")]
    limit = C.max_step(0.08, 0.02, per=1)
    assert _per_unit(_two_interactions(limit), corners).min() < 0.975
    ratio = _per_unit(_two_interactions(limit.with_interactions), corners)
    assert ratio.min() >= 0.98 * (1 - 1e-9) and ratio.max() <= 1.08 * (1 + 1e-9)


def test_a_reaching_slope_limit_on_a_stretch():
    df, y, _ = _tensor_data()
    limit = C.max_step(0.05, per=1).above(5.2)
    for rule, worst in ((limit, None), (limit.with_interactions, 0.95)):
        model = _tensor("ps", rule).fit(df, y)
        inside, below = (_per_unit(model, B_VALUES, **end) for end in ({"lo": 5.2}, {"hi": 5.2}))
        assert below.max() > 1.07
        if worst is None:
            assert inside.min() < 0.93
        else:
            assert inside.min() >= 0.95 * (1 - 1e-9) and inside.max() <= 1.05 * (1 + 1e-9)


def _centred_on_training_rows(model, df, fixed, weight=None):
    """Each slice's log prediction less its mean over the training rows' ``a`` (positive weight)."""
    rows = df["a"].to_numpy() if weight is None else df["a"].to_numpy()[weight > 0.0]
    out = []
    for other in fixed:
        columns = {k: np.full(len(rows), v) for k, v in other.items()}
        mean = np.log(model.predict(pd.DataFrame({"a": rows, **columns}))).mean()
        out.append(_slices(model, [other], lo=rows.min(), hi=rows.max())[0] - mean)
    return np.asarray(out)


@pytest.mark.parametrize("with_direction", [False, True])
def test_spline_cap_reaches(with_direction):
    """At each partner value the curve stays within the cap of its own average over the training rows."""
    df, y, _ = _tensor_data()
    rule = C.cap(0.7, 1.4) & C.increasing if with_direction else C.cap(0.7, 1.4)
    plain = _tensor("ps", rule).fit(df, y)
    reach = _tensor("ps", rule.with_interactions).fit(df, y)
    lo, hi = np.log(0.7), np.log(1.4)
    outside = _centred_on_training_rows(plain, df, B_VALUES)
    assert outside.min() < lo - 1e-3 or outside.max() > hi + 1e-3
    held = _centred_on_training_rows(reach, df, B_VALUES)
    assert held.min() >= lo - 1e-9 and held.max() <= hi + 1e-9


def test_a_reaching_cap_with_one_side_open():
    df, y, _ = _tensor_data()
    for lo, hi in ((0.8, None), (None, 1.2)):
        model = _tensor("ps", C.cap(lo, hi).with_interactions).fit(df, y)
        held = np.exp(_centred_on_training_rows(model, df, B_VALUES))
        assert held.max() > 1.5 if hi is None else held.max() <= hi * (1 + 1e-9)
        assert held.min() < 0.8 if lo is None else held.min() >= lo * (1 - 1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_a_reaching_cap_every_slice_meets_changes_nothing(kind):
    """A cap the slices already stay inside leaves the predictions as they were, across a spline partner.

    The control's cap is too wide for any row to bind; it draws the interaction on the same
    basis, which the word moves on ``cr``.
    """
    df, y, _ = _tensor_data()
    free = _tensor(kind, C.cap(1e-3, 1e3).with_interactions).fit(df, y, tol=1e-10)
    slices = np.exp(_centred_on_training_rows(free, df, B_VALUES))
    cap = C.cap(0.98 * slices.min(), 1.02 * slices.max()).with_interactions
    met = _tensor(kind, cap).fit(df, y, tol=1e-10)
    np.testing.assert_allclose(met.predict(df), free.predict(df), rtol=1e-6)


def _recorded_solves(monkeypatch):
    """The results of every quadratic program a fit solves from here on."""
    from superglm.solvers.irls_direct import _qp

    solve, results = _qp.solve_constrained_qp, []

    def recorded(*args, **kwargs):
        results.append(solve(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(_qp, "solve_constrained_qp", recorded)
    return results


@pytest.mark.parametrize("kind", KINDS)
def test_every_solve_under_a_tight_reaching_cap_is_certified(kind, monkeypatch):
    """The cap's rows far outnumber the coefficients, and no step may stop short of its optimum."""
    solves = _recorded_solves(monkeypatch)
    df, y, _ = _tensor_data(3000)
    model = _tensor(kind, C.cap(0.95, 1.05).with_interactions).fit(df, y)
    assert model.result.converged
    assert solves and all(result.converged for result in solves)
    held = _centred_on_training_rows(model, df, B_VALUES)
    assert held.min() >= np.log(0.95) - 1e-9 and held.max() <= np.log(1.05) + 1e-9


def test_a_level_without_responses_leaves_every_solve_certified(monkeypatch):
    """Its effect has no finite value, so one coefficient, which no row reads, is dropped."""
    solves = _recorded_solves(monkeypatch)
    df, y, _ = _tensor_data(3000)
    df["r"] = np.where(np.arange(len(df)) < 30, "N", "S")
    y[:30] = 0.0
    a = _spline("a", "ps", C.cap(0.95, 1.05).with_interactions, k=8)
    b = _spline("b", "ps", k=7)
    terms = [a, b, sg.ti("a", "b"), sg.cat("r", base="S")]
    _model(terms, "fit_reml").fit_reml(df, y, max_reml_iter=3)
    assert any(result.rank < result.width for result in solves)
    assert all(result.converged for result in solves)


@pytest.mark.parametrize("kind", KINDS)
def test_a_reaching_direction_rule_every_slice_keeps_changes_nothing(kind):
    """The slices rise least at the end of a spline partner's range, and no slope past it is read."""
    df, _ = _frame(6000)
    y = np.exp(1 + (0.01 + 0.03 * df["b"]) * (df["a"] - 5)).to_numpy()
    free = _tensor(kind, C.cap(1e-3, 1e3).with_interactions).fit(df, y, tol=1e-10)
    assert _worst_step(free, B_VALUES) > 2e-4
    met = _tensor(kind, C.increasing.with_interactions).fit(df, y, tol=1e-10)
    np.testing.assert_allclose(met.predict(df), free.predict(df), rtol=1e-6)


def _weighted_rise(n=2400):
    """A gamma response rising in ``a`` more steeply as ``b`` grows, the rows above a = 5 weighted 50.

    The weights press the fit onto the direction rows at the partner's corners, where a looser
    set of rows would show in the predictions.
    """
    rng = np.random.default_rng(349)
    df = pd.DataFrame({"a": rng.uniform(0, 10, n), "b": rng.uniform(0, 10, n)})
    mean = np.exp(0.12 * df["a"] + 0.04 * df["a"] * df["b"])
    y = np.random.default_rng(11).gamma(8, mean / 8)
    return df, y, np.where(df["a"] > 5, 50.0, 1.0)


RISE_TOL = 1e-12


def _rising_tensor(bound=None, rule=C.increasing, cross=True, point=None):
    if rule is not None:
        rule = (rule if bound is None else rule & bound).with_interactions
    terms = [_spline("a", "ps", rule, k=7), _spline("b", "ps", k=6)]
    if point:
        terms[0] = getattr(terms[0], point)(at=5.0)
    terms += [sg.ti("a", "b")] if cross else []
    return sg.SuperGLM(family="gamma", spline_penalty=0.1, tol=RISE_TOL, terms=terms)


@pytest.mark.parametrize(
    "bound", ["cap", "max_step", "cap_against_main_effects", "cap_against_the_fit_without_it"]
)
def test_a_cap_or_step_limit_that_holds_nothing_moves_no_reaching_prediction(bound):
    """A cap or a step limit no slice comes near adds rows and leaves every prediction as it was.

    The direction rows stay on the partner's own coefficients whatever else the term carries;
    only the cap's and the step limit's rows read the partner on finer corners, where direction
    rows would hold more loosely. A cap against a model is measured from a fit of the main
    effects alone, or from the fit without the cap. The fit stops when its objective changes by
    less than ``tol``, relative, and the objective is quadratic near its optimum, so predictions
    settle to about ``sqrt(tol)``.
    """
    df, y, weight = _weighted_rise()
    plain = _rising_tensor().fit(df, y, sample_weight=weight)
    if bound == "cap":
        extra = C.cap(0.01, 100.0)
    elif bound == "max_step":
        extra = C.max_step(100.0, 0.999, per=1)
    elif bound == "cap_against_main_effects":
        main = _rising_tensor(rule=None, cross=False).fit(df, y, sample_weight=weight)
        extra = C.cap(0.01, 100.0, against=main)
    else:
        extra = C.cap(0.01, 100.0, against=plain)
    bounded = _rising_tensor(extra).fit(df, y, sample_weight=weight)
    assert plain.result.converged and bounded.result.converged
    np.testing.assert_allclose(bounded.predict(df), plain.predict(df), rtol=10 * np.sqrt(RISE_TOL))


@pytest.mark.pins_behaviour
def test_a_slack_step_limit_keeps_the_chosen_turn_at_the_boundary():
    """Pin the turn selected when one candidate puts a direction stretch over the whole range.

    The stretch still needs the same rows it took as a stretch, even at that candidate.
    """
    rng = np.random.default_rng(349)
    df = pd.DataFrame({"a": rng.uniform(0, 10, 1800), "r": rng.choice(["A", "B"], 1800)})
    u = np.minimum(df.a, 7.5)
    y = np.exp(np.where(df.r == "B", 0.02 * u**2, 0.15 * u) - 0.08818 * (df.a - u))
    turn = sg.change_point()
    shape = C.increasing.below(turn) & C.decreasing.above(turn)

    def fit(rule):
        a = _spline("a", "ps", rule.with_interactions, k=7)
        r = sg.cat("r", base="A")
        return sg.SuperGLM(
            family="gamma", spline_penalty=0.1, tol=RISE_TOL, terms=[a, r, sg.interaction(a, r)]
        ).fit(df, y)

    plain, limited = fit(shape), fit(shape & C.max_step(100, 0.999, per=1))
    assert limited.change_point(turn).position == plain.change_point(turn).position
    np.testing.assert_allclose(limited.predict(df), plain.predict(df), rtol=10 * np.sqrt(RISE_TOL))


@pytest.mark.parametrize("case", ["max_step", "jump", "kink"])
def test_a_cap_against_a_model_preserves_other_reaching_rules(case):
    """A slack cap must keep a binding step limit and the signs of jumps and kinks."""
    df, _, weight = _weighted_rise()
    rule, point = C.increasing, None
    if case == "max_step":
        rule = rule & C.max_step(0.46, 0.999, per=1)
        eta = df.a * (0.12 + 0.35 * np.sin(1.3 * df.b) ** 2)
    else:
        point = case
        rule = C.increasing if case == "jump" else C.convex
        down = 0.6 * (df.a >= 5) if case == "jump" else 0.3 * np.maximum(0, df.a - 5)
        eta = 0.12 * df.a + 0.01 * df.a * df.b - down
    y = np.random.default_rng(11).gamma(8, np.exp(eta) / 8)
    plain = _rising_tensor(rule=rule, point=point).fit(df, y, sample_weight=weight)
    given = plain if point is None else _rising_tensor(rule=None).fit(df, y, sample_weight=weight)
    bounded = _rising_tensor(C.cap(0.01, 100, against=given), rule, point=point).fit(
        df, y, sample_weight=weight
    )
    assert plain.result.converged and bounded.result.converged
    np.testing.assert_allclose(bounded.predict(df), plain.predict(df), rtol=10 * np.sqrt(RISE_TOL))


@pytest.mark.pins_behaviour
def test_a_reaching_direction_rule_without_a_bound_keeps_its_rows_and_predictions():
    """Pins a reaching direction rule without a cap or a step limit: its rows and predictions.

    The rows are the term's own six and the same six at each of the partner's six coefficients.
    The predictions are those the fit gave before a cap's rows were given corners of their own,
    to the fit's settled accuracy, about ``sqrt(tol)``.
    """
    df, y, weight = _weighted_rise()
    model = _rising_tensor().fit(df, y, sample_weight=weight)
    owner = next(group for group in model._groups if group.name == "a")
    assert owner.constraints.n_constraints == 6 + 6 * 6
    grid = pd.DataFrame({"a": [0.5, 3.0, 5.5, 8.0, 9.5], "b": [9.0, 1.0, 5.0, 7.5, 2.5]})
    before = [1.427548092708, 1.634449288613, 5.331583524833, 28.034539587745, 7.463625303654]
    np.testing.assert_allclose(model.predict(grid), before, rtol=10 * np.sqrt(RISE_TOL))


def test_a_reaching_caps_rows_read_fewer_knot_intervals_than_the_terms_own():
    """The rows multiply over the corners, so each input is cut to 12 knot intervals, the term's own to 32."""
    df, y, _ = _tensor_data()
    model = _tensor("ps", C.cap(0.8, 1.3).with_interactions).fit(df, y)
    owner = next(group for group in model._groups if group.name == "a")
    # ``a`` has five knot intervals and ``b`` four; a cubic has three coefficients more than intervals.
    own, slices, corners = 2 * (5 * 7 + 3), 2 * (5 * 3 + 3), 4 * 3 + 3
    assert model._specs["a"]._build_monotone_constraints_raw().n_constraints == own
    assert owner.constraints.n_constraints == own + slices * corners


def test_reach_holds_with_weights():
    """Exposure weights, some of them zero, change no part of the promise.

    A cap is measured against the average over the rows of positive weight,
    counted equally, as the term's own cap is: the rows of weight zero sit at
    one end here, so an average that counted them would be a different one.
    """
    df, y, rng = _curve_per_level_data()
    weight = rng.uniform(0.1, 2.0, len(df))
    weight[df["a"] > 8.5] = 0.0
    reach = _by_level("ps", _rule()).fit(df, y, sample_weight=weight)
    assert _worst_step(reach, LEVELS) >= -1e-9

    capped = _by_level("ps", C.cap(0.8, 1.25).with_interactions).fit(df, y, sample_weight=weight)
    held = _centred_on_training_rows(capped, df, LEVELS, weight)
    assert held.min() >= np.log(0.8) - 1e-9 and held.max() <= np.log(1.25) + 1e-9
    assert np.abs(held).max() > np.log(1.25) - 1e-6  # the cap binds, so the reference is tested
    every_row = _centred_on_training_rows(capped, df, LEVELS)
    assert every_row.max() > np.log(1.25) + 1e-4


def test_reach_survives_pickle_and_refit():
    """A saved model predicts as it did and still holds the rule; a copy of the declaration refits to it."""
    import copy
    import pickle

    df, y, _ = _tensor_data()
    declared = _tensor("cr", _rule())
    twin = copy.deepcopy(declared)
    model = declared.fit(df, y)
    loaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(loaded.predict(df), model.predict(df))
    assert _worst_step(loaded, B_VALUES) >= -1e-9
    assert twin.fit(df, y).result.deviance == model.result.deviance
    refit = loaded.fit(df.iloc[::2], y[::2])
    fresh = _tensor("cr", _rule()).fit(df.iloc[::2], y[::2])
    np.testing.assert_allclose(refit.predict(df), fresh.predict(df), rtol=1e-8)
    assert _worst_step(refit, B_VALUES) >= -1e-9


class _OneFold:
    """Fit on the first rows and score the rest."""

    def __init__(self, n_train):
        self.n_train = n_train

    def split(self, X, y=None, groups=None):
        yield np.arange(self.n_train), np.arange(self.n_train, len(X))


@pytest.mark.parametrize("fit_mode", ["fit", "fit_reml", "superlss"])
@pytest.mark.parametrize("other", ["level", "tensor"])
def test_a_reach_fits_a_fold_whose_column_holds_one_value(other, fit_mode):
    """A fold can leave the term's column one value: the curve is flat there and the rule holds."""
    df, rng = _frame(800)
    df.loc[:599, "a"] = 5.0
    y = 1.0 + rng.poisson(np.where(df["r"] == "S", 4.0, 2.0))
    terms = [sg.s("a", kind="bs", k=6, constraint=_rule()), sg.cat("r", base="N")]
    if other == "level":
        terms.append(sg.interaction(SplineCategorical("a", "r")))
    else:
        terms += [sg.s("b", kind="ps", k=6), sg.ti("a", "b")]
    if fit_mode == "superlss":
        family = sg.GammaLS()
        model, fit_mode = sg.SuperLSS(family, family.mean(*terms), family.scale()), "fit_reml"
    else:
        model = _model(terms, fit_mode)
    (fold,) = sg.cross_validate(
        model,
        df,
        y,
        cv=_OneFold(600),
        fit_mode=fit_mode,
        return_estimators=True,
        error_score="raise",
    ).estimators
    rows = df[:600]
    means = pd.Series(y[:600]).groupby(rows["r"]).mean()
    if other == "level":
        at = pd.DataFrame({"a": [2.0, 5.0, 8.0], "r": ["N", "S", "E"]})
        np.testing.assert_allclose(fold.predict(at), means[["N", "S", "E"]], rtol=1e-4)
    else:
        np.testing.assert_allclose(fold.predict(rows).mean(), y[:600].mean(), rtol=1e-2)


@pytest.mark.parametrize("kind", KINDS)
def test_reach_without_an_interaction_is_the_plain_rule(kind):
    """With no interaction to reach, the word changes nothing: the same rows and the same fit."""
    df, y, _ = _curve_per_level_data()

    def fitted(reach):
        return _model([sg.s("a", kind=kind, k=8, constraint=_rule(reach=reach)), sg.cat("r")]).fit(
            df, y
        )

    plain, reach = fitted(False), fitted(True)
    np.testing.assert_array_equal(reach.result.beta, plain.result.beta)
    rows = next(group for group in reach._groups if group.name == "a").constraints
    assert rows.linked == ()


def test_reach_without_an_interaction_fits_in_superlss():
    """The word is accepted on a SuperLSS term with nothing to reach, and fits as the plain rule."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, 300)})
    y = rng.gamma(4.0, np.exp(0.5 - 0.05 * X["x"]) / 4.0)

    def fitted(reach):
        family = sg.GammaLS()
        mean = family.mean(sg.s("x", kind="ps", k=8, constraint=_rule(reach=reach)))
        return sg.SuperLSS(family, mean, family.scale()).fit_reml(X, y)

    np.testing.assert_array_equal(fitted(True).predict(X), fitted(False).predict(X))


def test_levels_that_reach_without_an_interaction_fit_as_the_plain_rule():
    """An ordered term and a capped factor with nothing to reach fit as their plain rules do."""
    df, position, rng = _band_frame(3000)
    y = rng.poisson(np.exp(0.2 - 0.05 * position + 0.4 * (df["r"] == "S"))).astype(float)

    def fitted(reach):
        return _model([_ordered(_rule(reach=reach)), sg.cat("r", constraint=_cap(reach))]).fit(
            df, y
        )

    plain, reach = fitted(False), fitted(True)
    np.testing.assert_array_equal(reach.result.beta, plain.result.beta)
    assert all(group.constraints.linked == () for group in reach._groups)


# ── The rows: the term's own first, then one set for each combination ──


def test_reaching_rows_follow_the_terms_own_and_survive_smoothing_selection():
    """The term's own rows stay, and the reaching rows sit after them on the interaction's groups.

    Smoothing is chosen without the rows; they are then rebuilt on the maps
    that left, one set for each non-base level. The base level's set is the
    term on its own, which the own rows already are.
    """
    from superglm.model.reml_setup import restore_qp_constraints, strip_qp_constraints
    from superglm.types import LinearConstraintSet

    df, y, _ = _curve_per_level_data()
    model = _by_level("cr", _rule(), "fit_reml").fit_reml(df, y)
    index = next(i for i, group in enumerate(model._groups) if group.name == "a")
    rows = model._groups[index].constraints
    own = model._specs["a"]._build_monotone_constraints_raw()
    current = own.compose(model._dm.group_matrices[index].R_inv)
    levels = [group for group in model._groups if group.feature_name == "a:r"]
    n = own.n_constraints

    assert type(rows) is LinearConstraintSet
    np.testing.assert_array_equal(rows.A[:n], current.A)
    assert rows.n_constraints == n * (1 + len(levels))
    assert [name for name, _ in rows.linked] == [group.name for group in levels]
    for at, (_, part) in enumerate(rows.linked):
        mine = slice(n * (1 + at), n * (2 + at))
        assert np.any(part[mine]) and not np.any(np.delete(part, mine, axis=0))
    beta = model.result.beta
    linked = {group.name: beta[group.sl] for group in levels}
    assert rows.is_feasible(beta[model._groups[index].sl], tol=-1e-9, linked=linked)

    restore_qp_constraints(model, strip_qp_constraints(model._groups))
    again = model._groups[index].constraints
    np.testing.assert_array_equal(again.A, rows.A)
    for (_, part), (_, before) in zip(again.linked, rows.linked, strict=True):
        np.testing.assert_array_equal(part, before)


def test_a_rising_total_with_a_falling_part_is_left_alone():
    """The rule is on each slice's total, never on a part of it.

    Level S's own curve falls against the base's while its total still
    rises, so no reaching row binds and the fit is the plain rule's. The
    curves are smoothed enough that their coefficients rise as they do: a
    direction rule is stated on coefficients, for the term and for a slice
    alike, and binds a little before a cubic curve turns.
    """
    df, rng = _frame(6000)
    slope = np.where(df["r"] == "S", 0.20, 0.40)
    y = rng.poisson(np.exp(-2.0 + slope * df["a"])).astype(float)

    def fitted(reach):
        terms = [
            sg.s("a", kind="ps", k=8, constraint=_rule(reach=reach)),
            sg.cat("r", base="N"),
            sg.interaction(SplineCategorical("a", "r")),
        ]
        return _model(terms, spline_penalty=30.0).fit(df, y)

    plain, reach = fitted(False), fitted(True)
    total = _slices(reach, LEVELS)
    assert np.diff(total, axis=1).min() > 0.0
    part = total[1] - total[0]
    assert part[-1] - part[0] < -1.5
    np.testing.assert_allclose(reach.predict(df), plain.predict(df), rtol=1e-7)

    owner = next(group for group in reach._groups if group.name == "a")
    rows, beta = owner.constraints, reach.result.beta
    slack = rows.A @ beta[owner.sl] - rows.b
    for name, part in rows.linked:
        slack += part @ beta[next(group for group in reach._groups if group.name == name).sl]
    assert slack.min() > 1e-6


# ── A reaching flat stretch ───────────────────────────────────────


def _flat_spread(model, fixed, **kw):
    """The widest range of the log prediction over the stretch [4, 6], across the listed slices."""
    return float(np.ptp(_slices(model, fixed, lo=4.0, hi=6.0, n=81, **kw), axis=1).max())


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("decompose", [False, True])
@pytest.mark.parametrize("on", ["a", "b"])
def test_reaching_flat_is_flat_in_every_slice(on, decompose, discrete):
    """The stretch is flat at every value of the partner, on either margin, whole or decomposed."""
    df, y, _ = _tensor_data()
    data = df.assign(b=2.0 * df["b"]) if on == "b" else df
    other, fixed = ("a", A_VALUES) if on == "b" else ("b", [{"b": 2 * b["b"]} for b in B_VALUES])

    def fitted(rule):
        knotted = sg.s(
            on, kind="ps", knots=[2.0, 4.0, 6.0, 8.0], boundary=(0.0, 10.0), constraint=rule
        )
        terms = [knotted, sg.s(other, kind="ps", k=7), sg.ti("a", "b", decompose=decompose)]
        return _model(terms, discrete=discrete).fit(data, y)

    assert _flat_spread(fitted(C.flat.within(4, 6)), fixed, along=on) > 1e-3
    if decompose:
        with pytest.warns(UserWarning, match="has no 'a:b:bilinear' group: the flat stretch"):
            reach = fitted(C.flat.within(4, 6).with_interactions)
        assert [g.name for g in reach._groups if g.feature_name == "a:b"] == ["a:b:wiggly"]
    else:
        reach = fitted(C.flat.within(4, 6).with_interactions)
    assert _flat_spread(reach, fixed, along=on) <= 1e-9


def test_reaching_flat_holds_for_a_curve_per_level_and_on_a_path():
    """Each level's curve is flat on the stretch, and a path fit keeps it: the rule is in the basis."""
    df, y, _ = _curve_per_level_data()

    def declared(rule):
        knotted = sg.s(
            "a", kind="cr", knots=[2.0, 4.0, 6.0, 8.0], boundary=(0.0, 10.0), constraint=rule
        )
        return _model([knotted, sg.cat("r"), sg.interaction(SplineCategorical("a", "r"))])

    assert _flat_spread(declared(C.flat.within(4, 6)).fit(df, y), LEVELS) > 1e-3
    reach = C.flat.within(4, 6).with_interactions
    assert _flat_spread(declared(reach).fit(df, y), LEVELS) <= 1e-9
    on_path = declared(reach)
    on_path.fit_path(df, y, n_lambda=4)
    assert _flat_spread(on_path, LEVELS) <= 1e-9


# ── A level whose curve is held past the range its responses vary on ──


def _held_level(rule, truth, *, kind="ps", owner="a", **spline):
    """Two levels; level B's responses are all zero above 6, so its curve is held from there."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.uniform(0, 10, 6000), "r": rng.choice(["A", "B"], 6000)})
    a, is_b = df["a"].to_numpy(), (df["r"] == "B").to_numpy()
    y = rng.poisson(np.exp(truth(a, is_b))).astype(float)
    y[is_b & (a > 6.0)] = 0.0
    terms = [
        sg.s("a", kind=kind, k=10, constraint=rule if owner == "a" else None, **spline),
        sg.cat("r", base="A", constraint=rule if owner == "r" else None),
        sg.interaction(SplineCategorical("a", "r")),
    ]
    with pytest.warns(UserWarning, match="level 'B': a .* held at its value at a 5.9"):
        model = _model(terms).fit(df, y)
    low, high = model._interaction_specs["a:r"]._level_clip["B"]
    assert low == -np.inf and 5.9 < high < 6.0
    return model, df


def test_a_cap_reaches_a_held_level_on_what_is_scored():
    """A held level's curve is capped as it is scored: held past its range, against its own average.

    Holding the curve moves its average over the training rows, so rows on
    the curve as if it ran on would let the scored one leave the cap.
    """

    def truth(a, is_b):
        return 0.5 + is_b * (0.6 - 0.14 * a)

    lo, hi = np.log(0.5), np.log(1.2)
    plain, df = _held_level(C.cap(0.5, 1.2), truth)
    assert _centred_on_training_rows(plain, df, [{"r": "B"}]).max() > hi + 0.1
    reach, df = _held_level(C.cap(0.5, 1.2).with_interactions, truth)
    held = _centred_on_training_rows(reach, df, [{"r": "A"}, {"r": "B"}])
    assert held.min() >= lo - 1e-9 and held.max() <= hi + 1e-9
    assert held[1].max() > hi - 1e-6


def test_a_cap_holds_on_a_held_level_that_nothing_smooths():
    """Level B's responses sit at one value, so its curve is zero, whatever its coefficients.

    Fitted to the rounding the curve reads them at, they grow until it leaves the cap.
    """
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.integers(0, 41, 4000) / 4.0, "r": rng.choice(["A", "B"], 4000)})
    a, is_b = df["a"].to_numpy(), (df["r"] == "B").to_numpy()
    y = rng.poisson(np.exp(0.5 + is_b * 0.5 * np.sin(a))).astype(float)
    y[is_b & (a != 5.0)] = 0.0
    other = sg.cat("r", base="A", constraint=C.cap(0.8, 1.25).with_interactions)
    owner = sg.s("a", kind="ps", k=8)
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=0.0,
        terms=[owner, other, sg.interaction(owner, other)],
    ).fit(df, y, max_iter=12)
    ratio = np.diff(_slices(model, [{"r": "A"}, {"r": "B"}]), axis=0)
    assert model.result.converged
    assert np.abs(ratio).max() <= np.log(1.25) + 1e-9


@pytest.mark.parametrize("kind", KINDS)
def test_a_cap_a_held_levels_slice_meets_changes_nothing(kind):
    """A held level's curve stops inside the range, and the cap reads no coefficient past where it stops."""

    def truth(a, is_b):
        return 0.5 + is_b * (0.6 - 0.14 * a)

    free, df = _held_level(C.cap(1e-3, 1e3).with_interactions, truth, kind=kind)
    slices = np.exp(_centred_on_training_rows(free, df, [{"r": "A"}, {"r": "B"}]))
    cap = C.cap(0.98 * slices.min(), 1.02 * slices.max()).with_interactions
    met, _ = _held_level(cap, truth, kind=kind)
    np.testing.assert_allclose(met.predict(df), free.predict(df), rtol=1e-6)


@pytest.mark.pins_behaviour
def test_a_curvature_rule_holds_across_the_bend_where_a_level_is_held():
    """Pins that a rule on the slope holds where a level's curve stops moving.

    The level falls relative to the base up to its hold and keeps its ratio from
    there, so the slice's slope steps up: a bend a concave rule refuses. Rows
    on the curve as if it ran on never see that bend.
    """

    def truth(a, is_b):
        return 0.8 - 0.02 * (a - 5) ** 2 - 0.15 * is_b * a

    def worst_bend(model, df):
        inside = {"lo": df["a"].min(), "hi": df["a"].max(), "n": 801}
        return -np.diff(_slices(model, [{"r": "A"}, {"r": "B"}], **inside), n=2, axis=1).max()

    assert worst_bend(*_held_level(C.concave, truth)) < -1e-4
    assert worst_bend(*_held_level(C.concave.with_interactions, truth)) >= -1e-9


@pytest.mark.parametrize("kind", KINDS)
def test_a_direction_rule_reaches_a_held_level(kind):
    """The held level's curve rises where it moves and stays level past it, with the main effect."""

    def truth(a, is_b):
        return 0.5 + 0.05 * a - is_b * 0.15 * a

    levels = [{"r": "A"}, {"r": "B"}]
    plain, _ = _held_level(C.increasing, truth, kind=kind)
    assert _worst_step(plain, levels) < -1e-4
    reach, _ = _held_level(C.increasing.with_interactions, truth, kind=kind)
    assert _worst_step(reach, levels) >= -1e-9
    # A piecewise-linear curve takes a rule on its whole range only, so the held level does too.
    if kind == "ps":
        linear, _ = _held_level(C.increasing.with_interactions, truth, degree=1)
        assert _worst_step(linear, levels) >= -1e-9


@pytest.mark.parametrize("kind", KINDS)
def test_a_reaching_slope_limit_holds_where_a_level_is_held(kind):
    """The held level's slice stays inside the limit where its curve moves and where it stands."""

    def truth(a, is_b):
        return 0.5 + 0.04 * a - is_b * 0.2 * a

    levels = [{"r": "A"}, {"r": "B"}]
    limit = C.max_step(0.05, per=1)
    plain, _ = _held_level(limit, truth, kind=kind)
    assert _per_unit(plain, levels).min() < 0.93
    degrees = (3, 1) if kind == "ps" else (3,)
    for degree in degrees:
        spline = {} if degree == 3 else {"degree": 1}
        reach, _ = _held_level(limit.with_interactions, truth, kind=kind, **spline)
        ratio = _per_unit(reach, levels)
        assert 0.95 * (1 - 1e-9) <= ratio.min() <= 0.95 * (1 + 1e-6)
        assert ratio.max() <= 1.05 * (1 + 1e-9)


def test_a_held_levels_slope_rows_stop_where_its_curve_does():
    """Past the hold the level's curve is constant, so no row there is on its coefficients.

    Where the rest of the slice still moves by other interactions at that level
    (``alone`` false), the rows past the hold are on the rest alone.
    """
    from superglm.features._reach import Hold, _SplineRows

    rule = C.max_step(0.05, per=1).with_interactions
    spec = sg.Spline(kind="ps", knots=[2.0, 4.0, 6.0, 8.0], boundary=(0.0, 10.0), constraint=rule)
    spec.build(np.linspace(0.0, 10.0, 400))
    past = spec._knots[: spec._n_basis] >= 6.0
    for alone in (True, False):
        own, (held,), bound = _SplineRows(spec).slice_rows([Hold(-np.inf, 6.0, None)], [alone])
        assert np.all(held[:, past] == 0.0) and np.any(held[:, ~past] != 0.0)
        assert np.any(own[:, past] != 0.0) == (not alone)
        assert np.all(bound < 0.0)


# ── Ordered levels ────────────────────────────────────────────────

BANDS = [f"B{i}" for i in range(8)]
# Unequal spacing, and the base level (B3) inside the range.
POSITION = dict(zip(BANDS, [0.0, 1.0, 2.5, 3.0, 5.0, 6.0, 8.5, 10.0], strict=True))
BASE = BANDS.index("B3")


def _band_frame(n, seed=0):
    """Rows with an ordered column ``band`` and each row's position on its axis."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "band": rng.choice(BANDS, n),
            "b": rng.uniform(0, 5, n),
            "r": rng.choice(["N", "S", "E"], n),
        }
    )
    return df, df["band"].map(POSITION).to_numpy(), rng


def _ordered(rule, kind="ps", k=6):
    basis = sg.Spline(kind=kind, k=k, constraint=rule)
    return sg.term("band", sg.OrderedCategorical(values=POSITION, base="B3", basis=basis))


def _band_by_level(rule, kind="ps", k=6, **kw):
    # Level S, whose curve the tests bend, is not the factor's base: the base's slice is the term's own.
    by_level = sg.interaction(SplineCategorical("band", "r"))
    terms = [_ordered(rule, kind, k), sg.cat("r", base="N"), by_level]
    return _model(terms, **kw)


def _levels(model, fixed):
    """The log prediction at each band in order: one row for each setting of the other columns."""
    frames = [
        pd.DataFrame({"band": BANDS, **{k: [v] * len(BANDS) for k, v in other.items()}})
        for other in fixed
    ]
    return np.log(np.vstack([model.predict(frame) for frame in frames]))


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("kind", KINDS)
def test_ordered_levels_stay_in_order_at_every_partner_value(kind, method, discrete):
    """Each level predicts at or above the level below it, whatever the other input's value."""
    df, position, rng = _band_frame(6000)
    y = rng.poisson(np.exp(-1 + (0.12 - 0.045 * df["b"]) * position)).astype(float)

    def fitted(reach):
        terms = [
            _ordered(_rule(reach=reach), kind),
            sg.s("b", kind=kind, k=7),
            sg.interaction(TensorInteraction("band", "b")),
        ]
        return _fit(_model(terms, method, discrete=discrete), method, df, y)

    assert np.diff(_levels(fitted(False), B_VALUES), axis=1).min() < -1e-4
    reach = fitted(True)
    assert reach.result.converged
    assert np.diff(_levels(reach, B_VALUES), axis=1).min() >= -1e-9


@pytest.mark.parametrize("kind", KINDS)
def test_ordered_levels_stay_in_order_at_every_partner_level(kind):
    """The same against a factor: each of its levels has its own curve through the bands."""
    df, position, rng = _band_frame(4000)
    slope = np.where(df["r"] == "S", -0.15, 0.10)
    y = rng.poisson(np.exp(-1 + slope * position)).astype(float)
    plain = _band_by_level(_rule(reach=False), kind).fit(df, y)
    assert np.diff(_levels(plain, LEVELS), axis=1).min() < -1e-4
    reach = _band_by_level(_rule(), kind).fit(df, y)
    assert np.diff(_levels(reach, LEVELS), axis=1).min() >= -1e-9


def test_an_ordered_terms_stretch_and_flat_rules_reach():
    """A rule on a stretch named by its levels, and a flat stretch, hold in each partner level's slice."""
    df, position, rng = _band_frame(4000)
    slope = np.where(df["r"] == "S", -0.15, 0.10)
    y = rng.poisson(np.exp(-1 + slope * position)).astype(float)

    def slices(rule, reach):
        rule = rule.with_interactions if reach else rule
        return _levels(_band_by_level(rule).fit(df, y), LEVELS)

    rising = C.increasing.above("B3") & C.cap(0.7, 1.5) & C.max_step(0.2)
    assert np.diff(slices(rising, False)[:, BASE:], axis=1).min() < -1e-4
    held = slices(rising, True)
    steps, against_base = np.diff(held, axis=1), held - held[:, [BASE]]
    assert steps[:, BASE:].min() >= -1e-9 and steps[:, :BASE].min() < -1e-4
    assert steps.min() >= np.log(0.8) - 1e-9 and steps.max() <= np.log(1.2) + 1e-9
    assert against_base.min() >= np.log(0.7) - 1e-9 and against_base.max() <= np.log(1.5) + 1e-9

    flat = C.flat.within("B3", "B5")
    assert np.ptp(slices(flat, False)[:, 3:6], axis=1).max() > 1e-3
    assert np.ptp(slices(flat, True)[:, 3:6], axis=1).max() <= 1e-9


def test_ordered_step_limit_reaches():
    """No step between adjacent levels leaves the limit, at any level of the partner.

    Level S zigzags about the base: every band is within the limit of the base
    band and each step to the next band is twice that, so a limit read against
    the base would pass a fit whose adjacent steps break it.
    """
    df, _, rng = _band_frame(20000)
    zigzag = dict(zip(BANDS, [-0.12, 0.12, -0.12, 0.0, 0.12, -0.12, 0.12, -0.12], strict=True))
    y = rng.poisson(np.exp(0.5 + (df["r"] == "S") * df["band"].map(zigzag))).astype(float)
    lo, hi = np.log(0.85), np.log(1.15)

    def steps(rule):
        model = _band_by_level(rule, k=8, spline_penalty=0.01).fit(df, y)
        return _levels(model, LEVELS)

    plain = steps(C.max_step(0.15))
    assert np.abs(np.diff(plain, axis=1)).max() > hi + 0.05
    against_base = plain - plain[:, [BASE]]
    assert lo < against_base.min() and against_base.max() < hi
    reach = np.diff(steps(C.max_step(0.15).with_interactions), axis=1)
    assert reach.min() >= lo - 1e-9 and reach.max() <= hi + 1e-9


@pytest.mark.parametrize("kind", KINDS)
def test_a_reaching_step_limit_every_step_keeps_changes_nothing(kind):
    """The steps are largest at the end of a spline partner's range, and no step past it is read."""
    df, position, _ = _band_frame(6000)
    y = np.exp(1 + 0.02 * df["b"] * (position - 3.0)).to_numpy()

    def fitted(rule):
        by_tensor = sg.interaction(TensorInteraction("band", "b"))
        terms = [_ordered(rule, kind), sg.s("b", kind=kind, k=7), by_tensor]
        return _model(terms).fit(df, y, tol=1e-10)

    free = fitted(C.cap(1e-3, 1e3).with_interactions)
    largest = np.abs(np.diff(_levels(free, B_VALUES), axis=1)).max()
    met = fitted(C.max_step(1.02 * np.expm1(largest)).with_interactions)
    np.testing.assert_allclose(met.predict(df), free.predict(df), rtol=1e-6)


def test_an_ordered_slope_limit_reaches_at_the_levels_own_distances():
    """Every step stays inside the limit times its own distance, at each level of the partner."""
    df, _, rng = _band_frame(20000)
    zigzag = dict(zip(BANDS, [-0.12, 0.12, -0.12, 0.0, 0.12, -0.12, 0.12, -0.12], strict=True))
    y = rng.poisson(np.exp(0.5 + (df["r"] == "S") * df["band"].map(zigzag))).astype(float)
    apart = np.diff([POSITION[band] for band in BANDS])

    def per_unit(rule):
        model = _band_by_level(rule, k=8, spline_penalty=0.01).fit(df, y)
        return np.diff(_levels(model, LEVELS), axis=1) / apart

    limit = C.max_step(0.06, 0.05, per=2)
    least, most = np.log(0.95) / 2, np.log(1.06) / 2
    plain = per_unit(limit)
    assert plain.min() < 2 * least and plain.max() > 2 * most
    reach = per_unit(limit.with_interactions)
    assert reach.min() >= least - 1e-9 and reach.max() <= most + 1e-9


@pytest.mark.parametrize("kind", ["ps", "cr"])
def test_ordered_cap_reaches(kind):
    """No level leaves the cap against the base level, at any level of the partner.

    Level S climbs in steps that each sit inside the cap and add up to twice
    it at the top band, so a cap read between adjacent levels would pass a fit
    that breaks it against the base.
    """
    df, position, rng = _band_frame(20000)
    y = rng.poisson(np.exp(0.5 + (df["r"] == "S") * 0.07 * (position - 3.0))).astype(float)
    lo, hi = np.log(0.8), np.log(1.25)

    def against_base(rule):
        levels = _levels(_band_by_level(rule, kind, k=8).fit(df, y), LEVELS)
        return levels - levels[:, [BASE]], np.diff(levels, axis=1)

    plain, steps = against_base(C.cap(0.8, 1.25))
    assert plain.max() > hi + 0.1
    assert lo < steps.min() and steps.max() < hi
    reach, _ = against_base(C.cap(0.8, 1.25).with_interactions)
    assert reach.min() >= lo - 1e-9 and reach.max() <= hi + 1e-9


def test_an_ordered_cap_reports_the_same_miss_on_a_whole_or_partial_interaction():
    """The flat forces B/A to 1. The reference gives 2, so the floor of 1.90 misses by 90%."""
    levels = dict(A=0, B=1, C=2.5, D=4, E=7, F=10)
    df = pd.DataFrame(
        {"band": np.repeat(list(levels), 61), "b": np.tile(np.linspace(0, 10, 61), 6)}
    )
    y = np.where(df.band == "B", 2.0, 1.0)
    old = sg.SuperGLM(family="gamma", spline_penalty=0, terms=[sg.cat("band", base="A")]).fit(df, y)
    rule = C.flat.below("B") & C.increasing.above("C") & C.cap(0.95, 1.05, against=old)
    basis = sg.Spline(
        kind="ps", knots=[2.5, 7.0], boundary=(0, 10), constraint=rule.with_interactions
    )
    band = sg.term("band", sg.OrderedCategorical(values=levels, base="A", basis=basis))
    b = sg.s("b", kind="ps", k=5)
    for margin in (band, band.above("B")):
        terms = [band, b, sg.interaction(margin, b)]
        with pytest.raises(ValueError, match="The closest misses by 90%"):
            sg.SuperGLM(family="gamma", spline_penalty=0.01, terms=terms).fit(df, y)


@pytest.mark.pins_behaviour
def test_an_ordered_cap_reaches_a_held_level_as_it_is_scored():
    """Pins that a level held past its range is capped on the bands it is scored at.

    Level T's responses are all zero above band B5, so its curve stays at its
    B5 value for the bands above while the term's own curve keeps falling:
    the top band is scored at the term's value there plus the held value, a
    sum that rows on the curve as if it ran on never bound.
    """
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"band": rng.choice(BANDS, 12000), "r": rng.choice(["A", "T"], 12000)})
    position, is_t = df["band"].map(POSITION).to_numpy(), (df["r"] == "T").to_numpy()
    y = rng.poisson(np.exp(0.5 - (0.1 * is_t + 0.03) * (position - 3.0))).astype(float)
    y[is_t & (position > 6.0)] = 0.0
    lo, hi = np.log(0.8), np.log(1.25)

    def against_base(rule):
        terms = [
            _ordered(rule, k=8),
            sg.cat("r", base="A"),
            sg.interaction(SplineCategorical("band", "r")),
        ]
        with pytest.warns(UserWarning, match="level 'T': band .* held at its value at band 6"):
            model = _model(terms).fit(df, y)
        assert model._interaction_specs["band:r"]._level_clip["T"] == (-np.inf, 6.0)
        levels = _levels(model, [{"r": "A"}, {"r": "T"}])
        return levels - levels[:, [BASE]]

    assert against_base(C.cap(0.8, 1.25))[1].min() < lo - 0.05
    reach = against_base((C.cap(0.8, 1.25) & C.max_step(0.2)).with_interactions)
    assert reach.min() >= lo - 1e-9 and reach.max() <= hi + 1e-9
    assert reach[1, -1] < lo + 1e-6  # the cap binds at the top band, on the held value
    steps = np.diff(reach, axis=1)
    assert steps.min() >= np.log(0.8) - 1e-9 and steps.max() <= np.log(1.2) + 1e-9


# ── A capped categorical ──────────────────────────────────────────

CAP = (np.log(0.8), np.log(1.25))


def _cap(reach=True):
    cap = C.cap(0.8, 1.25)
    return cap.with_interactions if reach else cap


def _capped_data(n=20000):
    """Level S's relativity against the base runs with ``a``, and one cell of ``q`` raises S and E.

    S is above the base through its curve and through its cell at once, so
    the two must be capped together.
    """
    df, rng = _frame(n)
    df["q"] = rng.choice(["u", "v", "w"], n)
    eta = -1 + 0.05 * df["a"] + (df["r"] == "S") * (0.25 + 0.06 * (df["a"] - 5))
    eta += (df["q"] == "w") * df["r"].map({"N": 0.0, "S": 0.2, "E": 0.5})
    return df, rng.poisson(np.exp(eta)).astype(float), rng


def _capped(rule, kind="ps", *, r=None, cells=("r", "q"), method="fit", **kw):
    terms = [
        sg.s("a", kind=kind, k=8),
        sg.cat("r", base="N", constraint=rule, **(r or {})),
        sg.cat("q", base="u"),
        sg.interaction(SplineCategorical("a", "r")),
        sg.interaction(CategoricalInteraction(*cells)),
    ]
    return _model(terms, method, **kw)


def _against_base(model, others, levels=("S", "E"), base="N"):
    """Each level's log prediction less the base level's on the rows of ``others``: one row a level."""
    reference = np.log(model.predict(others.assign(r=base)))
    return np.asarray(
        [np.log(model.predict(others.assign(r=level))) - reference for level in levels]
    )


def _everywhere(n=201):
    """Every level of ``q`` at ``n`` values of ``a`` across its range."""
    grid = np.linspace(0.0, 10.0, n)
    return pd.DataFrame({"a": np.tile(grid, 3), "q": np.repeat(["u", "v", "w"], n)})


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("kind", ["ps", "cr"])
def test_capped_levels_hold_against_the_base_everywhere(kind, method, discrete):
    """Each level stays within the cap of the base level at every value of the other inputs.

    The plain cap holds each level's own relativity and lets its curve and
    its cells carry the level out of the cap.
    """
    df, y, _ = _capped_data()

    def fitted(reach):
        return _fit(_capped(_cap(reach), kind, method=method, discrete=discrete), method, df, y)

    assert _against_base(fitted(False), _everywhere()).max() > CAP[1] + 0.1
    model = fitted(True)
    assert model.result.converged
    reach = _against_base(model, _everywhere())
    assert reach.min() >= CAP[0] - 1e-9 and reach.max() <= CAP[1] + 1e-9
    assert reach.max() > CAP[1] - 1e-6
    # The term's own rows stay: each level's printed relativity meets the cap by itself.
    own = np.log(list(model.relativities()["r"]["relativity"]))
    assert own.min() >= CAP[0] - 1e-9 and own.max() <= CAP[1] + 1e-9


def test_cap_reach_with_empty_and_pruned_cells():
    """Levels and cells the fit holds no rows of predict as the base does, inside any cap.

    One cell has no rows, level S has none at ``q``'s base (so one of its
    cells is the level's own effect and is left out), ``q = w`` is never seen
    above ``a = 8``, level Z has rows of weight zero only, and level Q is not
    in the training rows at all.
    """
    df, y, rng = _capped_data()
    keep = ~((df["r"] == "E") & (df["q"] == "v")) & ~((df["r"] == "S") & (df["q"] == "u"))
    keep &= ~((df["q"] == "w") & (df["a"] > 8.0))
    df, y = df[keep].reset_index(drop=True), y[keep.to_numpy()]
    weight = np.ones(len(df))
    ghost = rng.choice(len(df), 200, replace=False)
    df.loc[ghost, "r"], weight[ghost] = "Z", 0.0

    def fitted(reach):
        model = _capped(_cap(reach=reach), r={"unseen": "base"}, cells=("q", "r"))
        with pytest.warns(UserWarning, match=r"pinned to base \(zero contribution\): \['Z'\]"):
            return model.fit(df, y, sample_weight=weight)

    assert _against_base(fitted(False), _everywhere()).max() > CAP[1] + 0.1
    model = fitted(True)
    cells = model._interaction_specs["q:r"]
    assert set(cells._pruned_pairs) >= {("v", "E")} and len(cells._pruned_pairs) == 2
    reach = _against_base(model, _everywhere())
    assert reach.min() >= CAP[0] - 1e-9 and reach.max() <= CAP[1] + 1e-9
    base = model.predict(_everywhere().assign(r="N"))
    np.testing.assert_array_equal(model.predict(_everywhere().assign(r="Z")), base)
    with pytest.warns(UserWarning, match="unseen at fit"):
        np.testing.assert_array_equal(model.predict(_everywhere().assign(r="Q")), base)


@pytest.mark.parametrize("span", [(1.0, 2.0), (-2.0, -1.0), (-1.0, 1.5), (1.5, 1.5)])
def test_cap_reaches_a_slope_per_level(span):
    """With a line per level, each level stays within the cap across the numeric input's training range.

    A line's extremes are at the range's two ends, whatever their signs, so
    the cap is stated there; each level's line continues past them, which the
    fit says.
    """
    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame({"x": rng.uniform(*span, n), "r": rng.choice(["N", "S", "E"], n)})
    # Level S climbs from the base's level to well above the cap along ``x``; level E falls to it.
    climb = (df["x"] - span[0]) / (span[1] - span[0]) if span[0] < span[1] else 0.5
    eta = 0.3 + (df["r"] == "S") * climb + (df["r"] == "E") * (1.0 - climb)
    y = rng.poisson(np.exp(eta)).astype(float)
    lo, hi = df["x"].min(), df["x"].max()
    ends = pd.DataFrame({"x": np.linspace(lo, hi, 101)})

    def fitted(reach):
        terms = [
            sg.term("x", sg.Numeric()),
            sg.cat("r", base="N", constraint=_cap(reach=reach)),
            sg.interaction(NumericCategorical("x", "r")),
        ]
        return _model(terms).fit(df, y)

    plain = _against_base(fitted(False), ends)
    assert plain.min() < CAP[0] - 0.05 or plain.max() > CAP[1] + 0.05
    said = (
        rf"^cap\(0\.8, 1\.25\)\.with_interactions on 'r' holds for 'x' inside its training range "
        rf"\[{lo:g}, {hi:g}\]; each level's line continues past it, where the rule is not held\. "
        r"Keep 'x' inside that range when you predict, or state a wider range with "
        r"sg\.Numeric\(boundary=\(lo, hi\)\)$"
    )
    with pytest.warns(UserWarning, match=said):
        model = fitted(True)
    reach = _against_base(model, ends)
    assert reach.min() >= CAP[0] - 1e-9 and reach.max() <= CAP[1] + 1e-9
    # The term's own rows stay: a range away from zero would let a level's own relativity leave.
    own = np.log(list(model.relativities()["r"]["relativity"]))
    assert own.min() >= CAP[0] - 1e-9 and own.max() <= CAP[1] + 1e-9
    if span[0] < 0.0 < span[1]:
        # Each end of the range holds a level: S at the top end, E at the bottom end.
        assert reach[0, -1] > CAP[1] - 1e-6 and reach[1, 0] > CAP[1] - 1e-6


@pytest.mark.parametrize("kind", KINDS)
def test_a_factors_reaching_cap_every_level_meets_changes_nothing(kind):
    """A capped factor's levels are read along a spline partner inside its range alone."""
    df, y, _ = _capped_data()
    free = _capped(C.cap(1e-3, 1e3).with_interactions, kind).fit(df, y)
    levels = np.exp(_against_base(free, _everywhere()))
    cap = C.cap(min(1.0, 0.98 * levels.min()), 1.02 * levels.max()).with_interactions
    met = _capped(cap, kind).fit(df, y)
    np.testing.assert_allclose(met.predict(df), free.predict(df), rtol=1e-6)


@pytest.mark.pins_behaviour
def test_a_cap_reaches_a_level_whose_curve_is_held():
    """Pins that a level's curve held past a separated range, read at a value inside it, is capped."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.uniform(0, 10, 6000), "r": rng.choice(["A", "B"], 6000)})
    a, is_b = df["a"].to_numpy(), (df["r"] == "B").to_numpy()
    y = rng.poisson(np.exp(0.5 + is_b * (0.6 - 0.2 * a))).astype(float)
    y[is_b & (a > 6.0)] = 0.0
    grid = pd.DataFrame({"a": np.linspace(0.0, 10.0, 401)})

    def fitted(reach):
        terms = [
            sg.s("a", kind="ps", k=10),
            sg.cat("r", base="A", constraint=_cap(reach=reach)),
            sg.interaction(SplineCategorical("a", "r")),
        ]
        with pytest.warns(UserWarning, match="level 'B': a .* held at its value at a 5.9"):
            return _model(terms).fit(df, y)

    assert _against_base(fitted(False), grid, ("B",), "A").min() < CAP[0] - 0.1
    reach = _against_base(fitted(True), grid, ("B",), "A")
    assert reach.min() >= CAP[0] - 1e-9 and reach.max() <= CAP[1] + 1e-9


@pytest.mark.parametrize("kind", KINDS)
def test_a_factors_cap_a_held_level_meets_changes_nothing(kind):
    """A held level's curve is read up to the value it is held at, and no coefficient past it."""

    def truth(a, is_b):
        return 0.5 + is_b * (0.6 - 0.14 * a)

    free, df = _held_level(C.cap(1e-9, 1e9).with_interactions, truth, kind=kind, owner="r")
    grid = pd.DataFrame({"a": np.linspace(0.0, 10.0, 401)})
    level = np.exp(_against_base(free, grid, ("B",), "A"))
    cap = C.cap(0.98 * level.min(), 1.02 * level.max()).with_interactions
    met, _ = _held_level(cap, truth, kind=kind, owner="r")
    np.testing.assert_allclose(met.predict(df), free.predict(df), rtol=1e-6)


def _held_outside(owner, rule, only, *, engine="fit", kind="ps"):
    """``a`` runs past its declared range [0, 10], and level B has claims only on the rows ``only``.

    B's curve is held where its claims stop. With ``extrapolation="extend"`` it
    is read there, so the whole of [0, 10] can read it at one point outside. The
    claim-free rows leave the fit, and B's value is held far from its average all the
    same: it has many claims next to [0, 10] and few further out.
    """
    rng = np.random.default_rng(0)
    grid = np.linspace(-6, 16, 89)
    df = pd.DataFrame({"a": rng.choice(grid, 4000), "r": rng.choice(["A", "B"], 4000)})
    a, is_b = df["a"].to_numpy(), (df["r"] == "B").to_numpy()
    mean = np.exp(0.5 - 0.05 * (a - 5) - is_b * 0.2 * (a - 5))
    far = is_b & (np.abs(a - 5) > 8)
    y = rng.poisson(np.where(far, 0.02, 1.0) * mean * rng.gamma(2.0, 0.5, 4000)).astype(float)
    y[is_b & ~only(a)] = 0.0
    y[is_b & only(a) & ~far] += 4.0
    terms = [
        sg.s(
            "a",
            kind=kind,
            k=8,
            boundary=(0.0, 10.0),
            extrapolation="extend",
            constraint=rule if owner == "a" else None,
        ),
        sg.cat("r", base="A", constraint=rule if owner == "r" else None),
        sg.interaction(SplineCategorical("a", "r")),
    ]
    if engine == "superlss":
        family = sg.NegativeBinomialLS()
        model = sg.SuperLSS(family, family.mean(*terms), family.theta())
        return model.fit(df, y, lambdas={"mean:a#wiggle": 1.0, "mean:a:r[B]#wiggle": 1.0}), df
    method = "fit_reml" if engine == "reml" else "fit"
    return _fit(_model(terms, method, discrete=engine == "binned"), method, df, y), df


_OUTSIDE = {
    "above": lambda a: a > 12.0,
    "below": lambda a: a < -2.0,
    "either side": lambda a: np.isin(a, [-3.0, 13.0]),
}


@pytest.mark.parametrize("engine", ["fit", "reml", "binned", "superlss"])
@pytest.mark.parametrize("claims", ["above", "below"])
def test_a_factors_cap_reaches_a_curve_read_outside_the_splines_range(claims, engine):
    """The rows bound the value the held curve has, which is no average of its coefficients there."""
    grid = pd.DataFrame({"a": np.linspace(0.0, 10.0, 201)})

    def against_base(reach, **kw):
        model, _ = _held_outside("r", _cap(reach=reach), _OUTSIDE[claims], engine=engine, **kw)
        return _against_base(model, grid, ("B",), "A")

    plain = against_base(False)
    assert plain.min() < CAP[0] - 0.1 or plain.max() > CAP[1] + 0.1
    for kind in KINDS if engine == "fit" else ["ps"]:
        reach = against_base(True, kind=kind)
        assert reach.min() >= CAP[0] - 1e-9 and reach.max() <= CAP[1] + 1e-9
        assert np.ptp(reach) < 1e-9


@pytest.mark.parametrize("with_direction", [False, True])
@pytest.mark.parametrize(
    ("claims", "engine"),
    [
        ("above", "fit"),
        ("below", "fit"),
        ("either side", "fit"),
        ("above", "binned"),
        ("above", "superlss"),
    ],
)
def test_a_splines_cap_reads_a_held_curve_where_it_is_scored(claims, engine, with_direction):
    """Outside the range the curve's value and its average over the training rows are the ones scored.

    With claims on either side the curve moves along the whole range and is
    held beyond both of its ends, which moves its average alone.
    """

    def about_its_average(reach):
        rule = C.cap(0.8, 1.25) & C.decreasing if with_direction else C.cap(0.8, 1.25)
        rule = rule.with_interactions if reach else rule
        model, df = _held_outside("a", rule, _OUTSIDE[claims], engine=engine)
        average = np.log(model.predict(df.assign(r="B"))).mean()
        return _slices(model, [{"r": "B"}])[0] - average

    plain = about_its_average(False)
    assert plain.min() < CAP[0] - 0.1 or plain.max() > CAP[1] + 0.1
    reach = about_its_average(True)
    assert reach.min() >= CAP[0] - 1e-9 and reach.max() <= CAP[1] + 1e-9


def _table(y_bv=0.0, y_av=1.0):
    """A balanced 2 x 2 table, 40 rows a cell: every response of B x v is ``y_bv``, of A x v 1.75 ``y_av``."""
    df = pd.DataFrame({"r": np.repeat(["A", "B"], 80), "q": np.tile(np.repeat(["u", "v"], 40), 2)})
    y = np.tile([1.0, 2.0, 3.0, 1.0], 40)
    at_v = (df["q"] == "v").to_numpy()
    y[at_v & (df["r"] == "A")] *= y_av
    y[at_v & (df["r"] == "B")] = y_bv
    return df, y


def _crossed(rule, *, on="r", cells=("r", "q"), **kw):
    terms = [
        sg.cat("r", base="A", constraint=rule if on == "r" else None),
        sg.cat("q", base="u", constraint=rule if on == "q" else None),
        sg.interaction(CategoricalInteraction(*cells)),
    ]
    return _model(terms, **kw)


@pytest.mark.parametrize("cells", [("r", "q"), ("q", "r")])
@pytest.mark.parametrize("on", ["r", "q"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_cell_a_reaching_cap_bounds_is_not_separated(method, on, cells):
    """A cell with no claims has a finite estimate where a cap holds it against the base level's.

    It is fitted, reported and predicted as any other cell, and
    ``separation="error"`` takes the model. A cap that does not reach the
    cell leaves it separated.
    """
    import pickle
    import warnings

    from superglm.diagnostics.separation import SeparationError

    df, y = _table()
    with pytest.raises(SeparationError, match="'r:q'|'q:r'"):
        _fit(_crossed(_cap(reach=False), on=on, cells=cells, separation="error"), method, df, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _fit(_crossed(_cap(), on=on, cells=cells, separation="error"), method, df, y)
        assert model.result.converged
        at = pd.DataFrame({"r": ["A", "A", "B", "B"], "q": ["u", "v", "u", "v"]})
        means = model.predict(at)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(at), means)
    if on == "r":
        # the base's u cells pool with B's; v's 70 claims split 1 to 0.8 over 40 rows each
        np.testing.assert_allclose(means, [1.75, 70 / 72, 1.75, 56 / 72], rtol=1e-6)
    for summary in (model.summary(), model.metrics(df, y).summary()):
        assert "SEP" not in str(summary)


def test_a_reaching_cap_leaves_a_partner_level_with_no_claims_separated():
    """The cap holds B to A at ``v``, and with no claims at ``v`` at all both run off together."""
    from superglm.diagnostics.separation import SeparationError

    df, y = _table(y_av=0.0)
    for cells in (("r", "q"), ("q", "r")):
        with pytest.raises(SeparationError, match="1 categorical level and 2 crossed cells"):
            _crossed(_cap(), cells=cells, separation="error").fit(df, y)
        with pytest.warns(UserWarning, match="1 categorical level and 2 crossed cells"):
            model = _crossed(_cap(), cells=cells).fit(df, y)
        assert "SEP" in str(model.summary())


@pytest.mark.parametrize("cells", [("r", "q"), ("q", "r")])
@pytest.mark.parametrize("empty", ["cell", "level"])
def test_a_reaching_cap_holds_where_smoothing_selection_pins_what_separates(empty, cells):
    """REML pins a separated cell where its first fit left it, and that fit has no rules.

    A cell the cap bounds is left to the fit under the rules, whether it is
    empty alone or its partner's whole level is, which is pinned still.
    """
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame(
        {
            "a": rng.uniform(0, 1, n),
            "r": rng.choice(["A", "B"], n),
            "q": rng.choice(["u", "v"], n),
        }
    )
    at_b, at_v = (df["r"] == "B").to_numpy(), (df["q"] == "v").to_numpy()
    y = rng.poisson(np.exp(0.2 + np.sin(4 * df["a"]) + 0.9 * at_b)).astype(float)
    y[at_v & at_b if empty == "cell" else at_v] = 0.0
    terms = [
        sg.s("a", k=8),
        sg.cat("r", base="A", constraint=_cap()),
        sg.cat("q", base="u"),
        sg.interaction(CategoricalInteraction(*cells)),
    ]
    model = _model(terms, "fit_reml").fit_reml(df, y)
    ((at_u, at_v),) = _against_base(
        model, pd.DataFrame({"a": [0.5, 0.5], "q": ["u", "v"]}), ("B",), "A"
    )
    assert at_u == pytest.approx(CAP[1], abs=1e-6)
    assert CAP[0] - 1e-9 <= at_v <= CAP[1] + 1e-9
    assert ("SEP" in str(model.summary())) is (empty == "level")


def test_the_design_scan_under_ignore_reads_a_reaching_cap_too():
    from superglm.model.separated_levels import separated_columns

    df, y = _table()
    for reach in (False, True):
        model = _crossed(_cap(reach=reach), separation="ignore").fit(df, y)
        assert bool(separated_columns(model, y, np.ones(len(y)))) is not reach


def test_a_slope_a_reaching_cap_bounds_is_not_separated():
    """A level with no claims has a finite slope too, so its line is not said to be held."""
    import warnings

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 2000), "r": rng.choice(["N", "S"], 2000)})
    df.loc[df["r"] == "S", "x"] *= 0.25
    y = rng.poisson(np.exp(0.3 + 0.5 * df["x"])).astype(float)
    y[(df["r"] == "S").to_numpy()] = 0.0
    terms = [
        sg.term("x", sg.Numeric()),
        sg.cat("r", base="N", constraint=_cap()),
        sg.interaction(NumericCategorical("x", "r")),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _model(terms).fit(df, y)
    assert not [w for w in caught if "eparat" in str(w.message)]
    grid = pd.DataFrame({"x": np.linspace(df["x"].min(), df["x"].max(), 101)})
    (held,) = _against_base(model, grid, ("S",))
    assert held.min() >= CAP[0] - 1e-9 and held.max() <= CAP[1] + 1e-9


# ── What is refused, and what is said ─────────────────────────────


def _refused(terms, n=600):
    df, y, _ = _tensor_data(n)
    return _model(terms).fit(df, y)


def test_an_interaction_on_its_own_knots_is_refused():
    reach = _rule()
    terms = [sg.s("a", kind="ps", k=8, constraint=reach), sg.s("b", kind="ps", k=7)]
    message = (
        r"^feature 'a': increasing\.with_interactions cannot reach the interaction 'a:b': the "
        r"interaction gives 'a' its own knots, and the rule needs the interaction on the term's "
        r"knots; drop n_knots for 'a' in the interaction, or give the term that knot count$"
    )
    with pytest.raises(ValueError, match=message):
        _refused([*terms, sg.ti("a", "b", n_knots=(12, 12))])


def test_a_partner_on_the_cardinal_basis_is_refused():
    reach = _rule()
    terms = [
        sg.s("a", kind="ps", k=8, constraint=reach),
        sg.s("b", kind="cr_cardinal", k=7),
        sg.ti("a", "b"),
    ]
    message = (
        r"cannot reach the interaction 'a:b': 'b' is on kind='cr_cardinal', a basis whose "
        r"functions go negative, so rows at its coefficients do not hold the rule between its "
        r"knots; give 'b' kind='cr', 'ps' or 'bs', or drop \.with_interactions$"
    )
    with pytest.raises(ValueError, match=message):
        _refused(terms)
    # A term whose rules are all in its basis has no rows of its own, and is checked all the same.
    flat = sg.s("a", kind="ps", k=8, constraint=C.flat.within(4, 6).with_interactions)
    with pytest.raises(
        ValueError, match=r"^feature 'a': flat\.within\(4, 6\)\.with_interactions cannot reach"
    ):
        _refused([flat, *terms[1:]])


def test_an_interaction_of_a_column_with_itself_is_refused():
    reach = _rule()
    terms = [sg.s("a", kind="bs", k=6, constraint=reach), sg.ti("a", "a")]
    message = (
        r"^feature 'a': increasing\.with_interactions cannot reach the interaction 'a:a': it "
        r"crosses 'a' with itself, so moving 'a' moves both of its margins at once, and the "
        r"rule's rows hold one margin's direction with the other fixed; drop the interaction, "
        r"or drop \.with_interactions$"
    )
    with pytest.raises(ValueError, match=message):
        _refused(terms)


def test_a_spline_class_that_is_not_the_packages_own_is_refused():
    """On the ruled term or on its partner: only the package's own classes are known to fit the proof."""

    class Mine(sg.PSpline):
        pass

    reach = _rule()
    own = (
        r"^feature 'a': increasing\.with_interactions cannot reach its interactions: Mine is not "
        r"one of the package's own spline classes, and only those are known to draw a term and "
        r"its interaction margins on one basis; use Spline\(kind='cr'\), 'ps' or 'bs', or drop "
        r"\.with_interactions$"
    )
    with pytest.raises(ValueError, match=own):
        _refused(
            [
                sg.term("a", Mine(n_knots=5, constraint=reach)),
                sg.s("b", kind="ps", k=7),
                sg.ti("a", "b"),
            ]
        )
    partner = (
        r"cannot reach the interaction 'a:b': 'b' is built on Mine, which is not one of the "
        r"package's own spline classes, and only those are known to weigh an interaction by "
        r"non-negative numbers that sum to one; give 'b' Spline\(kind='cr'\), 'ps' or 'bs', or "
        r"drop \.with_interactions$"
    )
    with pytest.raises(ValueError, match=partner):
        _refused(
            [
                sg.s("a", kind="ps", k=8, constraint=reach),
                sg.term("b", Mine(n_knots=4)),
                sg.ti("a", "b"),
            ]
        )


def test_a_term_or_partner_that_extends_is_told_the_range_the_rule_holds_on():
    """Past the fitted range a term that extends continues, and nothing is held there."""
    import warnings

    df, y, _ = _tensor_data(1500)

    def fitted(method="fit", **extend):
        terms = [
            sg.s("a", kind="ps", k=8, constraint=_rule(), **extend.get("a", {})),
            sg.s("b", kind="ps", k=7, **extend.get("b", {})),
            sg.ti("a", "b"),
        ]
        return _fit(_model(terms, method), method, df, y)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted()
    assert not [w for w in caught if "fitted range" in str(w.message)]

    extend = {"extrapolation": "extend"}
    partner = (
        r"on 'a' holds for 'b' inside its fitted range \[.*\]; with extrapolation='extend' on 'b'"
    )
    with pytest.warns(UserWarning, match=partner):
        fitted(b=extend)
    own = r"on 'a' holds inside its fitted range \[.*\]; with extrapolation='extend' the term and"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted("fit_reml", a=extend)
    import re

    assert len([w for w in caught if re.search(own, str(w.message))]) == 1


@pytest.mark.parametrize("rule", ["convex", "concave", "increasing"])
def test_a_curvature_rule_on_a_term_that_extends_is_not_told_to_clip(rule):
    """Clipping keeps a direction rule past the range; it bends a convex or concave curve there."""
    df, y, _ = _tensor_data(800)
    terms = [
        sg.s("a", kind="ps", k=8, constraint=_rule(rule), extrapolation="extend"),
        sg.s("b", kind="ps", k=7),
        sg.ti("a", "b"),
    ]
    remedy = (
        "Use extrapolation='clip' to keep it"
        if rule == "increasing"
        else "The guarantee ends at that range: extrapolation='clip' does not carry a convex or "
        "concave rule past it either"
    )
    said = (
        rf"^{rule}\.with_interactions on 'a' holds inside its fitted range \[.*\]; with "
        r"extrapolation='extend' the term and its interactions continue past it and the rule is "
        rf"not held there\. {remedy}$"
    )
    with pytest.warns(UserWarning, match=said):
        _model(terms).fit(df, y)


def test_a_factor_smooth_on_the_terms_column_is_refused():
    """A factor smooth draws its own curves and takes no rule rows, from either of its columns.

    A categorical on a factor smooth's group column is refused before any
    rule is read, so the group's side is reached by an ordered term.
    """
    df, _, rng = _band_frame(600)
    y = rng.poisson(1.0, 600).astype(float)
    message = (
        r"^feature 'b': increasing\.with_interactions cannot reach the interaction 'b:r:fs': it is a "
        r"factor smooth, which draws its curves on its own basis and is fitted without rule "
        r"rows; declare a curve per level \(SplineCategorical\('b', 'r'\)\) for the rule to "
        r"reach, or drop \.with_interactions$"
    )
    by_level = sg.interaction(sg.FactorSmooth("b", group="r", k=6))
    with pytest.raises(ValueError, match=message):
        _model([sg.s("b", kind="ps", k=7, constraint=_rule()), by_level], "fit_reml").fit_reml(
            df, y
        )
    by_band = sg.interaction(sg.FactorSmooth("b", group="band", k=6))
    with pytest.raises(ValueError, match=r"^feature 'band': increasing\.with_inter.*'b:band:fs'"):
        _model([_ordered(_rule()), by_band], "fit_reml").fit_reml(df, y)


def test_a_capped_categorical_with_a_polynomial_per_level_is_refused():
    df, rng = _frame(600)
    y = rng.poisson(1.0, 600).astype(float)
    terms = [
        sg.term("a", sg.Polynomial(degree=2)),
        sg.cat("r", constraint=_cap()),
        sg.interaction(PolynomialCategorical("a", "r")),
    ]
    message = (
        r"^feature 'r': cap\(0\.8, 1\.25\)\.with_interactions cannot reach the interaction 'a:r': "
        r"it is a polynomial per level, and no bounds are supplied for this representation; "
        r"give 'a' a spline \(Spline\(kind='cr'\), 'ps' or 'bs'\) so the interaction is a curve "
        r"per level, or drop \.with_interactions$"
    )
    with pytest.raises(ValueError, match=message):
        _model(terms).fit(df, y)


def test_a_capped_categorical_is_told_when_its_spline_partner_extends():
    df, y, _ = _capped_data(1500)
    terms = [
        sg.s("a", kind="ps", k=8, extrapolation="extend"),
        sg.cat("r", base="N", constraint=_cap()),
        sg.interaction(SplineCategorical("a", "r")),
    ]
    said = (
        r"on 'r' holds for 'a' inside its fitted range \[.*\]; with extrapolation='extend' on 'a'"
    )
    with pytest.warns(UserWarning, match=said):
        _model(terms).fit(df, y)


# ── The interaction screen probes the margins the refit builds ────


def test_the_screen_gives_a_shared_partner_the_margin_each_pair_refits_on():
    """A partner shared by a reaching pair and a plain pair is screened on each pair's own margin.

    The reaching pair refits on its parents' own bases and the plain pair on
    the cardinal basis, so one screening run holds both margins of the shared
    partner, and each pair scores as it does when screened alone. The columns
    take few values, so no margin is binned and both pairs ask for the same
    one; the interaction bends along the partner, since a product of two lines
    scores the same on either margin.
    """
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "a": rng.integers(0, 41, 3000) / 4.0,
            "b": rng.integers(0, 41, 3000) / 8.0,
            "c": rng.integers(0, 41, 3000) / 4.0,
        }
    )
    bend = np.cos(2 * np.pi * df["b"] / 5)
    eta = -1 + 0.1 * df["a"] + (0.08 * (df["c"] - 5) + 0.04 * (df["a"] - 5)) * bend
    y = rng.poisson(np.exp(eta)).astype(float)
    terms = [
        sg.s("a", kind="cr", k=8, constraint=_rule()),
        sg.s("b", kind="cr", k=7),
        sg.s("c", kind="cr", k=8),
    ]
    model = _model(terms).fit(df, y)
    reaching, plain = ("a", "b"), ("c", "b")

    def scores(candidates):
        table = model.screen_interactions(df, y, candidates=candidates)
        return {
            (row.feature_a, row.feature_b): (row.statistic, row.z) for row in table.itertuples()
        }

    alone = {**scores([reaching]), **scores([plain])}
    assert scores([reaching, plain]) == alone
    assert scores([plain, reaching]) == alone


@pytest.mark.parametrize("discrete", [False, True])
def test_a_level_without_claims_is_the_best_one_inside_a_factors_cap_that_reaches_it(discrete):
    """NEON: level Z has no claims at any age. The cap ties its curve to A's, which has claims at every
    age, so the fit is finite: ``separation="error"`` fits, and the prices are those of a direct
    maximisation under the cap. Where A has no claims past 8 either, only the last
    knot's coefficients are free, which ages 12 to 16 read: there Z is still named."""
    ages, knots = np.arange(1.0, 17.0), np.array([1.0, 6.0, 11.0, 16.0])
    X = pd.DataFrame({"age": np.tile(ages, 2), "area": np.repeat(["A", "Z"], 16)})
    y = np.concatenate([20 + 2 * ages, np.zeros(16)])

    D = np.kron(np.eye(2), np.column_stack([np.interp(ages, knots, row) for row in np.eye(4)]))
    cap = LinearConstraint(np.hstack([-np.eye(4), np.eye(4)]), np.log(0.75), np.log(1.25))
    best = minimize(
        lambda b: np.exp(D @ b).sum() - y @ (D @ b),
        np.full(8, 3.0),
        jac=lambda b: D.T @ (np.exp(D @ b) - y),
        constraints=cap,
        method="SLSQP",
        tol=1e-13,
        options={"maxiter": 500},
    )

    age = sg.s("age", kind="ps", degree=1, knots=[6.0, 11.0], boundary=(1.0, 16.0))
    area = sg.cat("area", base="A", constraint=C.cap(0.75, 1.25).with_interactions)

    def fitted(y, **options):
        terms = [age, area, sg.interaction(age, area)]
        options |= {"selection_penalty": 0.0, "spline_penalty": 1e-6, "discrete": discrete}
        return sg.SuperGLM(family="poisson", terms=terms, **options).fit(X, y)

    prices = fitted(y, separation="error").predict(X)
    np.testing.assert_allclose(prices, np.exp(D @ best.x), rtol=1e-6)
    with pytest.warns(sg.SeparationWarning, match="level 'Z': age 12 to 16"):
        fitted(np.where(X.age <= 8, y, 0.0))
