"""Rules on an interaction: ``constraint=`` on ``interaction(a, b)`` and on the interaction classes."""

import functools
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import BSpline
from scipy.optimize import LinearConstraint, minimize, nnls
from sklearn.model_selection import KFold

import superglm as sg
from superglm.features.interaction import SplineCategorical, TensorInteraction
from superglm.features.ordered_categorical import resolve_interaction_parent

C = sg.Constraint.fit
UP, DOWN = C.increasing_differences, C.decreasing_differences
CAP = C.cap(0.9, 1.1)
XS, ZS = np.linspace(0, 10, 61), np.linspace(1, 5, 61)
SEXES = np.array(["F", "M"], dtype=object)
BANDS, SCORES = ["b1", "b2", "b3", "b4", "b5"], [0, 1, 4, 5, 9]
ZIGZAG = dict(zip(BANDS, [0.0, 1.0, -0.5, 1.0, 0.0], strict=True))
TOL = 1e-9


@pytest.fixture(scope="module")
def counts():
    """Poisson counts on a log link, whose interactions bend both ways."""
    rng = np.random.default_rng(8)
    n = 6_000
    df = pd.DataFrame(
        {
            "x": rng.uniform(0, 10, n),
            "z": rng.uniform(1, 5, n),
            "g": rng.choice(list("ABC"), n, p=[0.5, 0.3, 0.2]),
            "s": rng.choice(["F", "M"], n, p=[0.4, 0.6]),
            "o": rng.choice(BANDS, n),
        }
    )
    male = (df.s == "M").to_numpy() * 1
    eta = (
        -1.5
        + 0.4 * np.sin(df.x) * np.cos(1.5 * df.z)
        + 0.2 * df.g.map({"A": 0, "B": 1, "C": 2}) * np.sin(df.x / 2)
        + 0.5 * male * np.sin(1.3 * df.z)
        + 0.4 * (df.g == "C") * male
        + 0.1 * male * (df.x - 5)
    )
    return df, rng.poisson(np.exp(eta)).astype(float)


def _tensor(rule=None, kind="cr", *, x_rule=None):
    """Two splines and their interaction under ``rule``."""
    x, z = sg.s("x", kind=kind, k=8, constraint=x_rule), sg.s("z", kind=kind, k=7)
    return [x, z, sg.interaction(x, z, constraint=rule)]


def _by_level(rule=None, kind="cr", column="x", factor="g", within=lambda x: x, **declared):
    """A spline, a factor and a curve for each of its levels under ``rule``."""
    curve, levels = sg.s(column, kind=kind, k=8), sg.cat(factor, **declared)
    return [curve, levels, sg.interaction(within(curve), levels, constraint=rule)]


def _by_band(rule=None, partner="s", within=lambda o: o):
    """An ordered term with a curve free to reach every level, a partner, and the two under ``rule``."""
    values = dict(zip(BANDS, SCORES, strict=True))
    o = sg.term("o", sg.OrderedCategorical(values=values, basis=sg.Spline(kind="cr", k=5)))
    other = sg.s("x", k=6) if partner == "x" else sg.cat(partner, base="F")
    return [o, other, sg.interaction(within(o), other, constraint=rule)]


def _cells(rule=None):
    """Two factors and their cells under ``rule``."""
    g, s = sg.cat("g", base="A"), sg.cat("s", base="F")
    return [g, s, sg.interaction(g, s, constraint=rule)]


def _fitted(terms, data, method="fit_reml", *, to=None, **options):
    """A fitted model; ``to`` is the tolerance of its coefficients, where not the default."""
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms, **options)
    return getattr(model, method)(*data, **({} if to is None else {"tol": to}))


def _grid(**columns):
    """Every combination of the values of ``columns``, the last moving fastest."""
    return pd.DataFrame(
        {k: v.ravel() for k, v in zip(columns, np.meshgrid(*columns.values(), indexing="ij"))}
    )


def _mixed(predict):
    """How the step from one x to the next in log(predict) changes from one z to the next."""
    eta = np.log(np.asarray(predict(_grid(x=XS, z=ZS)))).reshape(XS.size, ZS.size)
    return np.diff(np.diff(eta, axis=0), axis=1)


def _gap(model, column, at, levels=("F", "M"), factor="s"):
    """log(predict) at the second of two levels less at the first, along ``column``."""
    low, high = (
        np.log(model.predict(pd.DataFrame({column: at, factor: level}))) for level in levels
    )
    return high - low


def _relativities(model, name, at):
    """The interaction's own relativities, as it is scored on the rows ``at``."""
    spec = model._interaction_specs[name]
    beta = [model.result.beta[g.sl] for g in model._groups if g.feature_name == name]
    columns = (
        resolve_interaction_parent(model._specs[p], at[p].to_numpy())[1] for p in spec.parent_names
    )
    return np.exp(spec.score(*columns, np.concatenate(beta)))


def _rule_lines(model):
    """Each rule line of the text summary, from ``mono=`` on and unwrapped."""
    lines, wrapped = [], False
    for line in str(model.summary()).splitlines():
        text = line.strip("║")
        if "mono=" in text:
            lines.append(text[text.index("mono=") + 5 :].strip())
        elif wrapped and text.startswith(" " * 5) and text.strip():
            lines[-1] += f" {text.strip()}"
        wrapped = "mono=" in text or (wrapped and text.startswith(" " * 5))
    return lines


@pytest.fixture(scope="module")
def shared_fits(counts):
    return functools.cache(
        lambda terms, rule, kind, method, discrete: _fitted(
            terms(rule, kind), counts, method, discrete=discrete
        )
    )


# ── Declaring a rule ──────────────────────────────────────────────────────────


def test_a_rule_is_declared_with_the_two_terms_or_the_class():
    age, area = sg.s("DrivAge"), sg.cat("Area")
    for declared in (
        sg.interaction(area, age, constraint=CAP & UP).spec,
        sg.interaction(age.below(30), area, constraint=CAP & UP).spec,
        SplineCategorical("DrivAge", "Area", constraint=CAP & UP),
    ):
        assert type(declared) is SplineCategorical
        text = "cap(0.9, 1.1) & increasing_differences"
        assert pickle.loads(pickle.dumps(declared)).constraint_rules.describe() == text


x, z, g, s = sg.s("x", k=6), sg.s("z", k=6), sg.cat("g"), sg.cat("s")
RAMP, STEP = sg.term("x", sg.Numeric()), C.max_step(0.1)
# What is refused, where it is written or at the fit, and what the message says to write instead.
REFUSED = {
    "one input's rule": (lambda: [x, g, sg.interaction(x, g, constraint=C.convex)], "on that term"),
    "reach": (lambda: [x, g, sg.interaction(x, g, constraint=CAP.with_interactions)], "takes inc"),
    "a distance between factors": (
        lambda: [g, s, sg.interaction(g, s, constraint=C.max_step(0.1, per=5))],
        "per=1",
    ),
    "after the fit": (
        lambda: [sg.interaction(x, g, constraint=sg.Constraint.postfit.increasing)],
        "takes increasing_differences, decreasing_differences, cap",
    ),
    "a floor of 1.0 along a whole spline": (
        lambda: [x, z, sg.interaction(x, z.above(2), constraint=C.cap(1, None))],
        "put 'x' on a stretch",
    ),
    "a gap between two ends": (
        lambda: [sg.interaction(x.within(2, 8), s, constraint=UP)],
        "Leave one end open",
    ),
    "a gap's stretch": (lambda: [UP.below(3)], r"put the interaction on one"),
    "a gap on a spline": (lambda: [sg.s("x", constraint=UP)], r"interaction\(a, b, constraint="),
    "a gap on a factor": (lambda: [sg.cat("s", constraint=UP)], r"interaction\(a, b, constraint="),
    "a cap without 1": (lambda: [C.cap(1.2, None)], "must contain no effect"),
    "steps without levels": (lambda: [x, g, sg.interaction(x, g, constraint=STEP)], "Declare one"),
    "levels without an order": (lambda: [x, g, sg.interaction(x, g, constraint=UP)], "two levels"),
    "a line": (lambda: [sg.interaction(RAMP, g, constraint=CAP)], r"with s\(\.\.\.\)"),
    "a specification": (
        lambda: [sg.interaction(SplineCategorical("x", "g"), constraint=CAP)],
        "give it to the specification",
    ),
    "a split tensor": (
        lambda: [TensorInteraction("x", "z", decompose=True, constraint=CAP)],
        "pass decompose=False",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_rule_that_cannot_be_held_is_refused(counts, case):
    make, instead = REFUSED[case]
    with pytest.raises((TypeError, ValueError), match=instead):
        _fitted(make(), counts, "fit")


@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_where_the_terms_add_a_cap_bounds_what_the_interaction_adds(counts, engine):
    """An additive interaction cap holds on an identity link while factor bounds are refused.

    Pins both ``SuperGLM`` and ``SuperLSS``; without this, valid additive caps fail or bounds
    excluding 0 run on the wrong scale.
    """

    def added(rule):
        terms, family = [x, s, sg.interaction(x, s, constraint=rule)], sg.GaussianLS()
        if engine == "glm":
            model = sg.SuperGLM(family="gaussian", selection_penalty=0.0, terms=terms).fit(*counts)
        else:
            model = sg.SuperLSS(family, family.location(*terms), family.scale())
            model.fit(*counts, lambdas=1.0)
        at = (pd.DataFrame({"x": counts[0].x, "s": level}) for level in ("M", "F"))
        apart = np.subtract(*(np.asarray(model.predict(rows)) for rows in at))
        return apart - apart.mean()

    (free, held), cap = (added(None), added(C.cap(-0.05, 0.05))), 0.05 + 1e-8
    assert free.min() < -0.1 and free.max() > 0.1
    assert -cap <= held.min() < -0.04 and 0.04 < held.max() <= cap
    with pytest.raises(ValueError, match="x:s.*bounds that contain 0"):
        added(CAP)


# ── Two splines ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kind, discrete, method",
    [("cr", False, "fit_reml"), ("ps", True, "fit_reml"), ("bs", True, "fit")],
)
def test_the_gap_between_two_values_moves_one_way(counts, shared_fits, kind, discrete, method):
    free, rising = (
        _mixed(shared_fits(_tensor, rule, kind, method, discrete).predict) for rule in (None, UP)
    )
    falling = _mixed(_fitted(_tensor(DOWN, kind), counts, method, discrete=discrete).predict)
    assert free.min() < -1e-3 and free.max() > 1e-3
    assert rising.min() >= -TOL and rising.max() > 5e-4
    assert falling.max() <= TOL and falling.min() < -5e-4


@pytest.mark.parametrize("kind, discrete", [("cr", False), ("ps", True)])
def test_a_cap_holds_between_the_knots(counts, shared_fits, kind, discrete):
    fine = _grid(x=np.linspace(0, 10, 201), z=np.linspace(1, 5, 201))
    free, capped, floored = (
        _relativities(model, "x:z", fine)
        for model in (
            shared_fits(_tensor, None, kind, "fit_reml", discrete),
            _fitted(_tensor(CAP, kind), counts, discrete=discrete),
            _fitted(_tensor(C.cap(0.9, None), kind), counts, discrete=discrete),
        )
    )
    assert free.min() < 0.85 and free.max() > 1.15
    assert 0.9 - TOL <= capped.min() <= 0.91 and 1.089 <= capped.max() <= 1.1 + TOL
    assert floored.min() >= 0.9 - TOL and floored.max() > 1.15


def test_a_cap_the_table_meets_changes_nothing(counts):
    frame = _grid(x=XS, z=ZS)
    free = _fitted(_tensor(None), counts, "fit", to=1e-10, spline_penalty=100.0)
    table = _relativities(free, "x:z", frame)
    cap = C.cap(table.min() / 1.1, table.max() * 1.1)
    met = _fitted(_tensor(cap), counts, "fit", to=1e-10, spline_penalty=100.0)
    np.testing.assert_allclose(met.predict(frame), free.predict(frame), rtol=1e-7)


def test_a_differences_rule_gives_the_best_fit_that_keeps_it(counts):
    """Against least squares on B-splines whose coefficients are so ordered.

    Through the dual, a non-negative least-squares problem (Lawson and Hanson 1974, chapter 23).
    """
    data = counts[0][:600]
    x, z = sg.s("x", kind="ps", k=7), sg.s("z", kind="ps", k=6)
    y = 0.05 * data.x * data.z + np.sin(data.x) * np.cos(1.5 * data.z)
    y += np.random.default_rng(2).normal(0, 0.3, len(data))
    terms = [x, z, sg.interaction(x, z, constraint=DOWN)]
    model = sg.SuperGLM(family="gaussian", spline_penalty=0.0, terms=terms).fit(data, y, tol=1e-12)

    def b_splines(column):
        ends, inner = [data[column].min(), data[column].max()], model._specs[column].fitted_knots
        knots = np.r_[[ends[0]] * 4, inner, [ends[1]] * 4]
        return BSpline.design_matrix(data[column].to_numpy(), knots, 3).toarray()

    along, across = b_splines("x"), b_splines("z")
    design = np.einsum("ni,nj->nij", along, across).reshape(len(data), -1)
    rows = -np.kron(*(np.diff(np.eye(each.shape[1]), axis=0) for each in (along, across)))
    q, r = np.linalg.qr(design)
    dual, free = np.linalg.solve(r.T, rows.T), q.T @ y.to_numpy()
    best = q @ (free + dual @ nnls(dual, -free, maxiter=10_000)[0])
    assert np.abs(best - q @ free).max() > 0.3
    np.testing.assert_allclose(model.predict(data), best, rtol=0, atol=1e-6)


@pytest.mark.parametrize("rule", [DOWN, C.cap(1, None)])
def test_a_rule_is_fitted_at_the_default_number_of_knots(counts, rule):
    """No effect at all meets every row at once, where the fit does not stop."""
    df, _ = counts
    inside = np.clip(6 - df.x, 0, None) / 6 * np.clip(df.z - 2, 0, None)
    y = np.random.default_rng(4).poisson(np.exp(inside * np.sin(df.x))).astype(float)
    x, z = sg.s("x"), sg.s("z")
    crossed = sg.interaction(x.below(6), z.above(2), constraint=rule)
    result = _fitted([x, z, crossed], (df, y), "fit", discrete=True).result
    assert result.converged and np.abs(result.beta[-20:]).max() > 1e-3


# ── A curve per level ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind, discrete", [("cr", True), ("bs", False)])
def test_a_cap_on_a_curve_per_level(counts, shared_fits, kind, discrete):
    fine = _grid(x=np.linspace(0, 10, 2001), g=np.array(["B", "C"], dtype=object))
    free, capped = (
        _relativities(model, "x:g", fine)
        for model in (
            shared_fits(_by_level, None, kind, "fit_reml", discrete),
            _fitted(_by_level(CAP, kind), counts, discrete=discrete),
        )
    )
    assert free.min() < 0.85 and free.max() > 1.15
    assert 0.9 - TOL <= capped.min() <= 0.91 and 1.089 <= capped.max() <= 1.1 + TOL


@pytest.mark.parametrize("base", ["F", "M"])
@pytest.mark.parametrize("levels, sign", [(None, 1), (["M", "F"], -1)])
def test_the_gap_between_two_levels_moves_one_way(counts, base, levels, sign):
    """The second listed level's over the first's, whichever is the base, as the summary says."""
    model = _fitted(_by_level(UP, "cr", "z", "s", base=base, levels=levels), counts)
    steps = sign * np.diff(_gap(model, "z", ZS))
    assert steps.min() >= -TOL
    over = "M over F" if levels is None else "F over M"
    assert _rule_lines(model)[0].startswith(f"increasing_differences, {over} (qp, held: ")


def test_a_rule_holds_on_a_held_levels_curve_as_it_is_scored(counts):
    """Level M has no response above z = 4, so its curve is held from there."""
    df, y = counts
    y = np.where((df.s == "M") & (df.z > 4), 0.0, y)
    at = pd.DataFrame({"z": np.linspace(1, 5, 801), "s": "M"})

    def fitted(rule):
        with pytest.warns(sg.SeparationWarning, match="level 'M'"):
            return _fitted(_by_level(rule, "ps", "z", "s", base="F"), (df, y), "fit", to=1e-10)

    free, capped = fitted(None), _relativities(fitted(CAP), "z:s", at)
    assert 0.9 - TOL <= capped.min() <= 0.91 and 1.089 <= capped.max() <= 1.1 + TOL
    # No coefficient past the value the curve is held at is read.
    table = _relativities(free, "z:s", at)
    met = fitted(C.cap(table.min() / 1.1, table.max() * 1.1))
    np.testing.assert_allclose(met.predict(at), free.predict(at), rtol=1e-7)


# ── A limit per distance ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "terms, columns",
    [(_tensor, "xz"), (_by_level, "xg"), (lambda rule: _by_band(rule, "x"), "ox")],
)
def test_a_limit_per_distance_holds_along_each_spline(counts, shared_fits, terms, columns):
    """Up 5% and down 3% each half unit; an ordered term steps by as much from level to level."""
    data = _zigzag(counts, lambda df: np.sin(df.x)) if "o" in columns else counts
    levels = {"g": np.array(["B", "C"], dtype=object), "o": np.array(BANDS, dtype=object)}
    at = {column: ({"x": XS, "z": ZS} | levels)[column] for column in columns}
    half_units = {"x": 2 * XS[1], "z": 2 * (ZS[1] - ZS[0]), "o": 1}

    def steps(rule):
        if rule is None and columns == "xg":
            model = shared_fits(_by_level, None, "cr", "fit_reml", True)
        else:
            model = _fitted(terms(rule), data, discrete=True)
        table = np.log(_relativities(model, ":".join(columns), _grid(**at)))
        table = table.reshape([*map(len, at.values())])
        return [
            np.diff(table, axis=axis) / half_units[column]
            for axis, column in enumerate(columns)
            if column in half_units
        ]

    low, high = np.log([0.97, 1.05])
    free, held = steps(None), steps(C.max_step(0.05, 0.03, per=0.5))
    assert all(each.min() < 2 * low and each.max() > 1.2 * high for each in free)
    assert all(low - TOL <= each.min() and each.max() <= high + TOL for each in held)
    assert max(max(each.min() / low, each.max() / high) for each in held) > 0.95


def test_a_loose_limit_leaves_a_curve_that_fades_to_the_end_of_its_stretch(counts):
    """Level C's, held flat past x = 4, where it has no response."""
    df, y = counts
    y = np.where((df.g == "C") & (df.x > 4), 0.0, y)
    loose, below = C.max_step(50, 0.99, per=1), lambda x: x.below(6)
    free, held = (_fitted(_by_level(r, within=below), (df, y)) for r in (None, loose))
    assert free._interaction_specs["x:g"]._level_clip["C"][1] < 4.1
    np.testing.assert_allclose(held.predict(df), free.predict(df), rtol=1e-6)


# ── A stretch ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind, discrete", [("cr", False), ("ps", True)])
def test_a_floor_of_one_on_a_stretch(counts, kind, discrete):
    """Below x = 5 level B runs below its ratio to the base further up, and C above its own."""
    df, _ = counts
    young = np.clip(5 - df.x, 0, None) / 5 * df.g.map({"A": 0.0, "B": -1.0, "C": 1.0})
    data = df, np.random.default_rng(4).poisson(np.exp(young)).astype(float)
    at = np.linspace(0, 10, 2001)

    def extra(rule):
        terms = _by_level(rule, kind, within=lambda x: x.below(5), base="A")
        model = _fitted(terms, data, discrete=discrete)
        return [(gap := _gap(model, "x", at, ("A", level), "g")) - gap[-1] for level in "BC"]

    below, above = extra(None)
    assert below.min() < -0.5 and above.max() > 0.5
    below, above = extra(C.cap(1, None))
    assert below.min() >= -TOL and above.min() >= -TOL
    assert below.max() < 0.05 and above.max() > 0.5
    np.testing.assert_allclose(above[at >= 5], 0.0, atol=1e-13)


@pytest.mark.parametrize("sign, rule", [(1, UP), (-1, DOWN)])
def test_the_gap_moves_one_way_through_the_end_of_a_stretch(counts, sign, rule):
    df, _ = counts
    at, fade = np.linspace(0, 10, 2001), np.clip(6 - df.x, 0, None) / 6
    bends = sign * (df.s == "M") * fade * (np.sin(1.5 * df.x) - 0.5)
    data = df, np.random.default_rng(1).poisson(np.exp(bends)).astype(float)

    def steps(rule):
        terms = _by_level(rule, factor="s", within=lambda x: x.below(6))
        return sign * np.diff(_gap(_fitted(terms, data), "x", at))

    free, held = steps(None), steps(rule)
    assert free.min() < -1e-4
    assert held.min() >= -TOL and held.sum() > 0.02
    np.testing.assert_allclose(held[at[1:] > 6], 0.0, atol=1e-13)


# ── An ordered term ───────────────────────────────────────────────────────────


def _zigzag(counts, across):
    """Counts whose ratios from level to level of ``o`` go up and down, by how much set by ``across``."""
    df, _ = counts
    eta = 0.3 * df.o.map(ZIGZAG) * across(df)
    return df, np.random.default_rng(5).poisson(np.exp(eta)).astype(float)


@pytest.mark.parametrize("rule", [UP, C.max_step(0.1, 0.05), CAP])
def test_a_rule_on_ordered_levels_gives_the_best_fit_that_keeps_it(counts, rule):
    """Against the same cells fitted under the rule at the levels, and nothing asked between them."""
    data = df, y = _zigzag(counts, lambda df: df.s == "M")
    cell = 2 * df.o.map(dict(zip(BANDS, range(5), strict=True))) + (df.s == "M")
    n, total = np.bincount(cell) / len(df), np.bincount(cell, weights=y) / len(df)
    gap = np.kron(np.eye(5), [-1.0, 1.0])
    step = np.diff(gap, axis=0)
    mean = np.array([np.mean(df.o == band) for band in BANDS])
    rows, low, high = {
        "increasing_differences": (step, 0.0, np.inf),
        "max_step": (step, np.log(0.95), np.log(1.1)),
        "cap": (gap - mean @ gap, np.log(0.9), np.log(1.1)),
    }[rule.kind]
    best = minimize(
        lambda eta: n @ np.exp(eta) - total @ eta,
        np.log(total / n),
        jac=lambda eta: n * np.exp(eta) - total,
        method="SLSQP",
        constraints=LinearConstraint(rows, low, high),
        options={"ftol": 1e-16, "maxiter": 1000},
    )
    best = np.exp(best.x)
    assert np.abs(best / (total / n) - 1).max() > 0.05
    model = _fitted(_by_band(rule), data, "fit", to=1e-12, spline_penalty=0.0)
    cells = model.predict(_grid(o=np.array(BANDS, dtype=object), s=SEXES))
    np.testing.assert_allclose(cells, best, rtol=1e-6)


def test_a_step_limit_holds_at_every_value_of_a_spline(counts):
    data = _zigzag(counts, lambda df: np.sin(df.x))
    frame = _grid(o=np.array(BANDS, dtype=object), x=XS)

    def steps(rule):
        model = _fitted(_by_band(rule, "x"), data, "fit", discrete=True, spline_penalty=1e-3)
        table = _relativities(model, "o:x", frame).reshape(5, -1)
        return table[1:] / table[:-1]

    free, held = steps(None), steps(C.max_step(0.06, 0.03))
    assert free.min() < 0.9 and free.max() > 1.2
    assert 0.97 - TOL <= held.min() < 0.971 and 1.05 < held.max() <= 1.06 + TOL


@pytest.mark.parametrize(
    "rule, low, high", [(DOWN, -np.inf, 0.0), (C.max_step(0.1, 0.05), 0.95, 1.1)]
)
def test_a_rule_holds_at_the_step_out_of_a_set_of_levels(counts, rule, low, high):
    """From b3, the last level of the stretch, to b4, the first outside it."""
    terms = _by_band(rule, within=lambda o: o.below("b3"))
    data = _zigzag(counts, lambda df: df.s == "M")
    model = _fitted(terms, data, "fit", spline_penalty=1e-3)
    steps = np.diff(_gap(model, "o", np.array(BANDS, dtype=object)))
    low, high = (low, high) if rule is DOWN else np.log([low, high])
    assert low - TOL <= steps.min() and steps.max() <= high + TOL and np.ptp(steps) > 0.05


# ── Cells ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bounds", [(0.9, 1.1), (1, None)])
def test_a_cap_on_the_cells_of_two_factors(counts, bounds):
    """Every cell, the base's and one the fit left out among them."""
    df, _ = counts
    df = df.assign(s=np.random.default_rng(6).choice(list("FMN"), len(df)))
    df.loc[(df.g == "C") & (df.s == "N"), "s"] = "F"
    up = 0.3 * ((df.g == "B") & (df.s == "M")) - 0.5 * ((df.g == "C") & (df.s == "M"))
    data = df, np.random.default_rng(7).poisson(np.exp(up)).astype(float)
    frame = _grid(g=np.array(list("ABC"), dtype=object), s=np.array(list("FMN"), dtype=object))
    free, table = (
        _relativities(_fitted(_cells(rule), data, "fit"), "g:s", frame)
        for rule in (None, C.cap(*bounds))
    )
    floor, ceiling = bounds
    assert free.min() < 0.7 and free.max() > 1.3
    assert floor - TOL <= table.min() < floor + 0.02
    assert table.max() > 1.3 if ceiling is None else ceiling - 0.02 < table.max() <= ceiling + TOL


def test_the_gap_between_two_factors_of_two_levels(counts):
    df, y = counts
    data = df[df.g != "C"], y[df.g != "C"]

    def contrast(rule):
        model = _fitted(_cells(rule), data, "fit")
        return np.subtract(*(_gap(model, "g", [level]) for level in "BA"))[0]

    free = contrast(None)
    kept, lost = (UP, DOWN) if free > 0 else (DOWN, UP)
    assert contrast(kept) == pytest.approx(free, abs=1e-6)
    assert abs(contrast(lost)) < TOL < 1e-2 < abs(free)


def test_a_capped_cell_with_no_response(counts):
    """A zero-response cell held by its own relativity cap must not emit a separation warning.

    The cell stays at its floor while the rule note reports that the unconstrained drift exceeds
    1,000%.
    """
    df, y = counts
    data = df, np.where((df.g == "C") & (df.s == "M"), 0.0, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", sg.SeparationWarning)
        model = _fitted([sg.s("x", k=6), *_cells(C.cap(0.8, 1.25))], data)
    frame = _grid(g=np.array(["C"], dtype=object), s=np.array(["M"], dtype=object))
    assert _relativities(model, "g:s", frame)[0] == pytest.approx(0.8, abs=1e-6)
    assert _rule_lines(model)[0].endswith("moved it by more than 1,000%)")


# ── A cap against another interaction ─────────────────────────────────────────


@pytest.fixture(scope="module")
def years(counts):
    """Last year's counts, at low x more often, and this year's, whose interactions have moved."""
    df, y = counts
    df = df.assign(x=df.x.round(1), z=df.z.round(1))
    rows = np.random.default_rng(3).uniform(0, 14, len(df)) > df.x
    male = df.s == "M"
    moved = 0.5 * np.sin(df.x + 1) * np.cos(df.z) + 0.4 * (df.g == "B") * np.cos(df.x)
    moved += male * ((df.g == "C") - 0.5 * (df.g == "B"))
    moved += (0.4 * male + 0.6 * np.sin(df.x)) * df.o.map(ZIGZAG)
    now = np.random.default_rng(9).poisson(np.exp(-1 + moved)).astype(float)
    return (df[rows], y[rows]), (df, now)


def _over_last(model, last, X):
    """The interaction over last year's, read wherever there are rows and both from one place.

    That is a factor's base level, or a curve's average over the rows ``X``; on a stretch, 1.0.
    """
    ((name, spec),), (other,) = model._interaction_specs.items(), last._interaction_specs
    at, shares = {}, []
    for column, ends in zip(spec.parent_names, getattr(spec, "_stretch", (None, None))):
        at[column], share = np.unique(X[column], return_counts=True)
        if model._specs[column]._term_kind == "categorical":
            share = at[column] == model._specs[column]._base_level
        shares.append(share / share.sum() * (ends is None))
    new, old = (
        np.log(_relativities(each, crossed, _grid(**at))).reshape([*map(len, at.values())])
        for each, crossed in ((model, name), (last, other))
    )
    old = old - shares[0] @ old
    return np.exp(new - (old - (old @ shares[1])[:, None]))


def _swapped(a, b):
    return [a, b, sg.interaction(b, a)]


FOLLOWED = {
    "cells": (_cells, _swapped(sg.cat("g", base="C"), sg.cat("s", base="M"))),
    "a curve per level": (_by_level, _by_level(base="C")),
    "on a stretch": (*[lambda rule=None: _by_level(rule, within=lambda x: x.below(6))] * 2,),
    "bands by sex": (_by_band, _by_band()),
    "bands by curve": (lambda rule: _by_band(rule, "x"), _by_band(partner="x")),
    "two curves": (_tensor, _swapped(sg.s("x", kind="ps", k=10), sg.s("z", kind="bs", k=6))),
}


@pytest.fixture(scope="module")
def old_years(years):
    before = {case: terms() if callable(terms) else terms for case, (_, terms) in FOLLOWED.items()}
    return functools.cache(lambda case: _fitted(before[case], years[0]))


@pytest.mark.parametrize("method, discrete", [("fit_reml", False), ("fit_reml", True), ("fit", 0)])
@pytest.mark.parametrize("case", FOLLOWED)
def test_it_stays_within_ten_percent_of_last_years(years, old_years, case, method, discrete):
    terms, _ = FOLLOWED[case]
    (X, y), old = years[1], old_years(case)
    cap = C.cap(0.9, 1.1, against=old)
    free, held = (
        _over_last(_fitted(terms(rule), (X, y), method, discrete=bool(discrete)), old, X)
        for rule in (None, cap)
    )
    assert free.min() < 0.8 and free.max() > 1.2
    assert 0.9 - TOL <= held.min() < 0.91 and 1.09 < held.max() <= 1.1 + TOL


def test_it_stays_near_last_years_where_a_level_has_no_response(years):
    """Level C's curve would be held flat past x = 7, where last year's falls by a fifth."""
    (X, y), old = years[1], _fitted(_by_level(), years[0])
    y = np.where((X.g == "C") & (X.x > 7), 0.0, y)
    ratio = _over_last(_fitted(_by_level(C.cap(0.95, 1.05, against=old)), (X, y)), old, X)
    assert 0.95 - TOL <= ratio.min() < 0.96 and 1.04 < ratio.max() <= 1.05 + TOL


def test_it_stays_near_a_table_by_pairs_of_levels(years):
    """A pair with a base level is 1.0, whether or not the table says so."""
    table = {("B", "M"): 1.2, ("C", "M"): 0.8}
    model = _fitted(_cells(C.cap(0.9, 1.1, against=table)), years[1], "fit")
    pairs = model.term_inference("g:s").pair_relativity
    assert pairs == {("B", "M"): pytest.approx(1.2 * 0.9), ("C", "M"): pytest.approx(0.8 * 1.1)}


def test_a_pair_that_either_year_lacks_is_left_free(years):
    """No one was in C by M last year, or has a claim there this year. Then no one is in B by M."""
    (last, before), (X, y) = years
    was, now = ((df.g == "C") & (df.s == "M") for df in (last, X))
    old = _fitted(_cells(), (last[~was], before[~was]), "fit")
    told = r"no relativity for \[\('C', 'M'\)\], which it leaves"
    with pytest.warns(sg.SeparationWarning, match="1 crossed cell"):
        with pytest.warns(UserWarning, match=told):
            rule = C.cap(0.9, 1.1, against=old)
            model = _fitted(_cells(rule), (X, np.where(now, 0.0, y)), "fit")
    pairs = model.term_inference("g:s").pair_relativity
    then = old.term_inference("g:s").pair_relativity[("B", "M")]
    assert 0.9 - TOL <= pairs[("B", "M")] / then <= 1.1 + TOL
    assert pairs[("C", "M")] < 1e-4  # No claim and no reference cap: the cell runs off freely.
    with pytest.warns(sg.SeparationWarning, match="crossed cells whose training rows"):
        model.predict(X[now])
    some = ~((X.g == "B") & (X.s == "M"))
    rule = C.cap(0.9, 1.1, against={("B", "M"): 1.5, ("C", "M"): 1.0})
    model = _fitted(_cells(rule), (X[some], y[some]), "fit")
    assert model.term_inference("g:s").pair_relativity[("C", "M")] == pytest.approx(1.1)


def test_what_it_cannot_follow_is_refused(years):
    (X, y), this = years
    some = X["g"] != "C"
    by_sex, whole, short = (
        _fitted(_by_level(factor=factor), (X[rows], y[rows]), "fit")
        for factor, rows in [("s", some), ("g", some | True), ("g", some)]
    )
    for terms, against, message in [
        (_by_level, by_sex, "x:g'.*nothing to follow on the mean. Give against="),
        (FOLLOWED["on a stretch"][0], whole, "on the same stretch"),
        (_by_level, short, r"missing for \['C'\]. Group"),
        (_cells, {("b", "m"): 1.1, ("c", "m"): 1.0}, "for any of its pairs"),
        (lambda rule: _cells(rule & CAP), {("B", "M"): 2, ("C", "M"): 1}, "nothing meets"),
    ]:
        with pytest.raises(ValueError, match=message):
            _fitted(terms(C.cap(0.9, 1.1, against=against)), this)


def test_a_reload_and_a_fold_stay_near_last_years(years, old_years):
    this, old = years[1], old_years("cells")
    model = _fitted(_cells(C.cap(0.9, 1.1, against=old)), this, "fit")
    (line,) = _rule_lines(model)
    assert line.startswith("cap(0.9, 1.1, against=SuperGLM) (qp, held: ")
    loaded = pickle.loads(pickle.dumps(model)).clone_unfitted()
    folds = sg.cross_validate(loaded, *this, cv=KFold(2), return_estimators=True)
    for each in folds.estimators:
        ratio = _over_last(each, old, this[0])
        assert 0.9 - TOL <= ratio.min() < 0.91 and 1.09 < ratio.max() <= 1.1 + TOL


# ── Reloads, folds and other rules ────────────────────────────────────────────


def test_a_rule_survives_a_reload_and_a_fold(counts, shared_fits):
    model = shared_fits(_tensor, UP, "cr", "fit_reml", False)
    loaded = pickle.loads(pickle.dumps(model))
    frame = _grid(x=XS, z=ZS)
    np.testing.assert_array_equal(loaded.predict(frame), model.predict(frame))
    assert _rule_lines(loaded) == _rule_lines(model)
    folds = sg.cross_validate(
        model.clone_unfitted(), *counts, cv=KFold(2), fit_mode="fit_reml", return_estimators=True
    )
    for fold in folds.estimators:
        mixed = _mixed(fold.predict)
        assert mixed.min() >= -TOL and mixed.max() > 5e-4


def test_a_rule_beside_one_that_reaches_the_interaction_keeps_both(counts):
    frame = _grid(x=XS, z=ZS)

    def read(rule, x_rule):
        model = _fitted(_tensor(rule, x_rule=x_rule), counts)
        eta = np.log(model.predict(frame)).reshape(XS.size, ZS.size)
        return np.diff(eta, axis=0).min(), _relativities(model, "x:z", frame), model

    assert read(C.cap(0.95, 1.05), None)[0] < -1e-3
    steps, table, model = read(C.cap(0.95, 1.05), C.increasing.with_interactions)
    assert steps >= -TOL
    assert 0.95 - TOL <= table.min() and 1.04 < table.max() <= 1.05 + TOL
    (line,) = (line for line in _rule_lines(model) if line.startswith("cap(0.95, 1.05) (qp, held"))
    assert line.endswith("%); held with x: increasing")


def test_a_rule_beside_a_change_point_on_its_spline(counts):
    """The fit published is one of many the search makes, and every one is under the rule."""
    df, _ = counts
    bends = (df.s == "M") * (0.1 * (df.x - 5) + 0.4 * np.sin(df.x))
    y = np.random.default_rng(4).poisson(np.exp(0.03 * (df.x - 4) ** 2 + bends)).astype(float)
    turn = sg.change_point()
    x = sg.s("x", k=10, constraint=C.decreasing.below(turn) & C.increasing.above(turn))
    s = sg.cat("s", base="F")
    model = _fitted([x, s, sg.interaction(x, s, constraint=UP)], (df, y), spline_penalty=1.0)
    position = model.change_point(turn).position
    assert model.result.converged and 2 < position < 6
    grid = np.union1d(XS, position)
    curve, gap = np.log(model.predict(pd.DataFrame({"x": grid, "s": "F"}))), _gap(model, "x", grid)
    below, above = np.diff(curve[grid <= position]), np.diff(curve[grid >= position])
    assert below.max() <= TOL and above.min() >= -TOL
    assert np.diff(gap).min() >= -TOL and np.ptp(gap) > 0.5


# ── What the summary says ─────────────────────────────────────────────────────


def _four(rules=True):
    """Two splines, two factors and four interactions, each under a rule of its own or none."""
    x, z, g, s = sg.s("x", k=8), sg.s("z", k=7), sg.cat("g", base="A"), sg.cat("s", base="F")
    declared = [(x, z, UP & CAP), (x, s, DOWN), (g, s, C.cap(None, 1.1)), (z, g, C.cap(0.01, 100))]
    crossed = [sg.interaction(a, b, constraint=r if rules else None) for a, b, r in declared]
    return [x, z, g, s, *crossed]


def test_the_summary_says_what_each_rule_did_to_its_interaction(counts):
    df, _ = counts
    model, free = (_fitted(_four(rules), counts) for rules in (True, False))
    rules = {
        "x:z": "increasing_differences & cap(0.9, 1.1)",
        "x:s": "decreasing_differences, M over F",
        "g:s": "cap(None, 1.1)",
        "z:g": "cap(0.01, 100)",
    }
    lines = dict(zip(rules, _rule_lines(model), strict=True))
    for name, text in rules.items():
        # The fit without the rules has the same smoothing, so it is what each change is from.
        moved = np.log(_relativities(model, name, df) / _relativities(free, name, df))
        most = 100 * np.expm1(np.abs(moved - moved.mean()).max())
        assert lines[name].startswith(f"{text} (qp, ")
        if name != "z:g":
            assert f"checkpoints bind, moved it by at most {most:.1f}%)" in lines[name]
    # one cell against its ceiling, of two
    assert "held: 1 of 2 checkpoints bind" in lines["g:s"]
    assert "not needed: none of " in lines["z:g"]
    assert str(model.metrics(*counts).summary()).count("mono=") == 4


def test_a_fit_at_a_stated_smoothing_and_a_path(counts):
    """``fit`` makes no fit without the rules to measure a change from, and a path holds none."""
    model = _fitted(_four(), counts, "fit", spline_penalty=1.0)
    assert all(line.endswith(("bind)", "binds)")) for line in _rule_lines(model))
    model = sg.SuperGLM(family="poisson", terms=_four(), spline_penalty=1.0)
    with pytest.warns(UserWarning, match=r"'x:z' \(increasing_differences & cap\(0.9, 1.1\)\)"):
        model.fit_path(*counts, n_lambda=3)
    assert all(line.endswith("(not enforced: fit_path)") for line in _rule_lines(model))
