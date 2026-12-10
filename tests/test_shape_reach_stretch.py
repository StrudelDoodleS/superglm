"""A rule that reaches a term's interactions (``.with_interactions``), one of them on a stretch.

Outside the other term's stretch the interaction adds nothing, so the rule holds there for the
term with its remaining interactions, and inside for all of them together. The tests read what
a user reads, the prediction along the ruled term at fixed values of every other input: inside
the stretch, outside it and on both sides of its end.
"""

from __future__ import annotations

import functools
import pickle

import numpy as np
import pandas as pd
import pytest

import superglm as sg

C = sg.Constraint.fit
SCORES = {f"B{i}": 2.0 * i - 2.0 for i in range(1, 7)}
BANDS = list(SCORES)
ENGINES = ("fit", "reml", "binned", "binned reml", "superlss")
CAP = (0.7, 1.4)

# Built inside the tests: the word is new, and a module-level use would not collect.
RULES = {
    "rising": lambda: C.increasing,
    "convex": lambda: C.convex,
    "flat": lambda: C.flat.within(3, 7),
    "cap": lambda: C.cap(*CAP),
    "step": lambda: C.max_step(0.1),
    "slope": lambda: C.max_step(0.1, per=1),
}
# The ruled column, the column its interaction is on a stretch of (``z`` below 4, or ``band``
# up to B3), and the rule.
CASES = [
    ("a", "z", "rising"),
    ("a", "z", "convex"),
    ("a", "z", "flat"),
    ("a", "z", "cap"),
    ("a", "z", "slope"),
    ("band", "z", "rising"),
    ("band", "z", "step"),
    ("band", "z", "cap"),
    ("a", "band", "rising"),
    ("a", "band", "cap"),
    ("a", "band", "slope"),
    ("r", "z", "cap"),
    ("r", "band", "cap"),
]
# Values of each column the stretch can lie on: the first three inside it, the last three
# outside, and those between on both sides of its end.
ALONG = {"z": [0.0, 1.0, 2.0, 3.0, 3.5, 3.999, 4.0, 4.001, 6.0, 10.0], "band": BANDS}
GRID = np.arange(101) / 10.0


def _frame(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "a": rng.integers(0, 101, n) / 10.0,
            "z": rng.integers(0, 101, n) / 10.0,
            "band": rng.choice(BANDS, n),
            "r": rng.choice(["N", "S", "E"], n),
            "q": rng.choice(["u", "v", "w"], n),
        }
    )
    return df, rng


@functools.lru_cache(maxsize=1)
def _book(ruled, partner, rule):
    """Rows whose effect of ``ruled`` breaks ``rule`` at two levels of a factor.

    At the second level it breaks it outside the stretch only and at the third everywhere: the
    interaction on the stretch moves every level's effect toward the rule.
    """
    df, rng = _frame()
    inside = np.where(df["band"] <= "B3", 1.0, 0.0) if partner == "band" else _fade(df["z"])
    beside = df["q"].map(dict(zip("uvw", range(3)))) if ruled == "r" else _code(df["r"])
    if rule in ("rising", "convex"):
        size = np.take([0.3, -0.4, -1.2], beside) + 0.8 * inside
    else:
        size = np.take([0.1, 0.6, 1.3], beside) - 0.6 * inside
    if ruled == "r":
        shape = (df["r"] == "S").to_numpy()
    else:
        x = (df["a"] if ruled == "a" else df["band"].map(SCORES)).to_numpy()
        shape = ((x - 5.0) / 5.0) ** 2 if rule == "convex" else (x - 5.0) / 5.0
    mean = np.exp(-0.3 + size * shape)
    return df, rng.poisson(mean).astype(float), rng.gamma(4.0, mean / 4.0)


def _code(r):
    return r.map({"N": 0, "S": 1, "E": 2}).to_numpy()


def _fade(z, start=3.0, end=4.0):
    """1 up to ``start``, falling to 0 at ``end`` with no slope at either."""
    s = np.clip((np.asarray(z, dtype=float) - start) / (end - start), 0.0, 1.0)
    return (1.0 - s) ** 2 * (1.0 + 2.0 * s)


def _declared(ruled, partner, rule, *, stretch=None, beside="factor", kind="ps"):
    """The ruled term, its interaction on a stretch of ``partner``, and one more ``beside`` it.

    That is one with a whole factor, or with the whole of ``partner``.
    """
    on = {ruled: rule}
    basis = sg.Spline(kind=kind, k=5, constraint=on.get("band"))
    terms = {
        "a": sg.s("a", kind=kind, k=7, constraint=on.get("a")),
        "z": sg.s("z", kind=kind, k=7),
        "band": sg.term("band", sg.OrderedCategorical(values=SCORES, base="B3", basis=basis)),
        "r": sg.cat("r", base="N", constraint=on.get("r")),
        "q": sg.cat("q", base="u"),
    }
    owner, other = terms[ruled], terms[partner]
    if stretch is None:
        part = other.below(4 if partner == "z" else "B3")
    else:
        part = getattr(other, stretch[0])(*stretch[1:])
    on_stretch = sg.interaction(part, owner, name="stretch")
    if beside == "whole":
        return [owner, other, on_stretch, sg.interaction(owner, other)]
    factor = terms["q" if ruled == "r" else "r"]
    return [owner, other, factor, on_stretch, sg.interaction(owner, factor)]


def _model(terms, engine):
    if engine == "superlss":
        family = sg.GammaLS()
        return sg.SuperLSS(family, family.mean(*terms), family.scale())
    penalty = {} if engine.endswith("reml") else {"spline_penalty": 1.0}
    return sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        discrete=engine.startswith("binned"),
        terms=terms,
        **penalty,
    )


def _fit(terms, engine, book):
    df, counts, amounts = book
    model = _model(terms, engine)
    if engine == "superlss":
        return model.fit_reml(df, amounts)
    return getattr(model, "fit_reml" if engine.endswith("reml") else "fit")(df, counts)


def _lines(model, column, values, settings):
    """The log prediction at each of ``values`` of ``column``: one row for each setting of the others."""
    frame = pd.concat([pd.DataFrame({column: values, **other}) for other in settings])
    if isinstance(model, sg.SuperLSS):
        predicted = model.predict_parameters(frame)["mean"].to_numpy()
    else:
        predicted = model.predict(frame)
    return np.log(predicted).reshape(len(settings), len(values))


def _settings(ruled, partner, along=None):
    column, levels = ("q", "uvw") if ruled == "r" else ("r", "NSE")
    along = ALONG[partner] if along is None else along
    return [{partner: value, column: level} for value in along for level in levels]


def _slices(model, ruled, partner, along=None):
    """The log prediction along the ruled column: one row for each setting of the others."""
    values = {"a": GRID, "band": BANDS, "r": list("NSE")}[ruled]
    return _lines(model, ruled, values, _settings(ruled, partner, along))


def _centred(lines, ruled, df):
    """Slices less what a cap measures them against."""
    if ruled == "a":  # the curve's average over the training rows
        centre = np.bincount(np.round(df["a"] * 10).astype(int), minlength=101) / len(df)
    else:  # the base level
        centre = np.eye(len(BANDS))[2] if ruled == "band" else np.eye(3)[0]
    return lines - (lines @ centre)[:, None]


def _breach(model, ruled, partner, rule, df, *, along=None):
    """How far the prediction breaks ``rule`` at its worst: zero or less where it keeps it."""
    lines = _slices(model, ruled, partner, along)
    if rule == "rising":
        return -np.diff(lines, axis=1).min()
    if rule == "convex":
        return -np.diff(lines, 2, axis=1).min()
    if rule == "flat":
        return np.ptp(lines[:, (GRID >= 3.0) & (GRID <= 7.0)], axis=1).max()
    if rule in ("step", "slope"):
        step = np.diff(lines, axis=1) / (1.0 if rule == "step" else np.diff(GRID))
        return max(step.max() - np.log(1.1), np.log(0.9) - step.min())
    held = _centred(lines, ruled, df)
    return max(held.max() - np.log(CAP[1]), np.log(CAP[0]) - held.min())


@pytest.mark.parametrize("case", CASES, ids=":".join)
@pytest.mark.parametrize("engine", ENGINES)
def test_a_rule_holds_inside_and_outside_the_other_terms_stretch(case, engine):
    """The plain rule lets the fit break it on both sides of the stretch's end; the reaching one
    holds at every value of the stretched column and every level of the factor beside it."""
    ruled, partner, rule = case
    book = _book(*case)
    if engine in ("fit", "superlss"):
        plain = _fit(_declared(ruled, partner, RULES[rule]()), engine, book)
        for side in (ALONG[partner][:3], ALONG[partner][-3:]):
            assert _breach(plain, *case, book[0], along=side) > 1e-4

    reach = _fit(_declared(ruled, partner, RULES[rule]().with_interactions), engine, book)
    assert (reach.result_ if engine == "superlss" else reach.result).converged
    assert _breach(reach, *case, book[0]) <= 1e-9


@pytest.mark.parametrize("kind", ["cr", "ps", "bs"])
@pytest.mark.parametrize(
    "ruled, rule", [("a", "rising"), ("a", "cap"), ("band", "cap"), ("r", "cap")]
)
def test_a_rule_every_slice_keeps_changes_nothing_beside_a_stretch(ruled, rule, kind):
    """The interaction is largest at the lowest ``z``, where the slices come closest to the rule,
    and fades to nothing at 4: the rule reads it at no lower ``z`` and at nothing past 4."""
    df, _ = _frame()
    fade = (np.maximum(4.0 - df["z"], 0.0) / 4.0) ** 3
    x = {
        "a": (df["a"] - 5.0) / 5.0,
        "band": (df["band"].map(SCORES) - 5.0) / 5.0,
        "r": df["r"] == "S",
    }
    size = 0.3 - 0.25 * fade if rule == "rising" else 0.1 + 0.25 * fade
    y = np.exp(4.0 + size * x[ruled]).to_numpy()

    def fitted(rule):
        terms = _declared(ruled, "z", rule.with_interactions, kind=kind)
        return _fit(terms, "fit", (df, y, None))

    free = fitted(C.cap(1e-3, 1e3))
    slices = _slices(free, ruled, "z")
    if rule == "rising":
        assert np.diff(slices, axis=1).min() > 5e-4
        kept = C.increasing
    else:
        relativity = np.exp(_centred(slices, ruled, df))
        kept = C.cap(0.98 * relativity.min(), 1.02 * relativity.max())
    np.testing.assert_allclose(fitted(kept).predict(df), free.predict(df), rtol=1e-6)


@pytest.mark.parametrize("kind", ["cr", "ps", "bs"])
def test_a_step_limit_every_step_keeps_changes_nothing_beside_a_stretch(kind):
    """The steps are largest in the middle of the stretch, where the rule is read by a curve that
    lies above them: closer, the more knot intervals it is read on."""
    df, _ = _frame()
    middle = np.where(df["z"] < 3.9, np.sin(np.pi * df["z"] / 3.9) ** 2, 0.0)
    x = (df["band"].map(SCORES) - 5.0) / 5.0
    y = np.exp(4.0 + (0.1 + 0.25 * middle) * x).to_numpy()

    def fitted(rule):
        terms = _declared("band", "z", rule.with_interactions, kind=kind)
        return _fit(terms, "fit", (df, y, None))

    free = fitted(C.cap(1e-3, 1e3))
    steepest = np.exp(np.diff(_slices(free, "band", "z"), axis=1).max())
    kept = fitted(C.max_step(1.02 * steepest - 1.0, 0.5))
    np.testing.assert_allclose(kept.predict(df), free.predict(df), rtol=1e-6)


@pytest.mark.parametrize("engine", ["fit", "binned reml", "superlss"])
@pytest.mark.parametrize(
    "case", [("a", "z", "rising"), ("a", "band", "rising"), ("r", "z", "cap")], ids=":".join
)
def test_a_rule_holds_on_a_whole_term_interaction_and_a_stretched_one_together(case, engine):
    """Both interactions of one pair of terms move the same slices, so the rule is on their sum."""
    ruled, partner, rule = case
    book = _book(*case)
    plain = _fit(_declared(ruled, partner, RULES[rule](), beside="whole"), engine, book)
    assert _breach(plain, *case, book[0]) > 1e-3
    declared = _declared(ruled, partner, RULES[rule]().with_interactions, beside="whole")
    assert _breach(_fit(declared, engine, book), *case, book[0]) <= 1e-9


def test_a_cap_on_three_interactions_holds_under_superlss(monkeypatch):
    """The cap has thousands of rows here, and each step reaches its optimum at the first solve."""
    from superglm.distributional.solver import shape

    solve, certified = shape._solve_constrained_qp_with_cold_retry, []

    def recorded(*args, **kwargs):
        result = solve(*args, **kwargs)
        certified.append(result.converged)
        return result

    monkeypatch.setattr(shape, "_solve_constrained_qp_with_cold_retry", recorded)
    book = _book("a", "z", "cap")
    owner, other, *rest = _declared("a", "z", C.cap(*CAP).with_interactions)
    model = _fit([owner, other, *rest, sg.interaction(other, owner)], "superlss", book)
    assert model.result_.converged
    assert certified and all(certified)
    assert _breach(model, "a", "z", "cap", book[0]) <= 1e-9


@pytest.mark.parametrize("ruled", ["a", "r"])
def test_two_stretches_no_value_lies_on_at_once_do_not_tighten_the_rule(ruled):
    """Below 3 and above 7 each take most of the room the rule leaves, and no prediction reads
    both: the rule keeps the plain fit, which already meets it. Held together they would not."""
    df, rng = _frame(20000)
    z, x = df["z"].to_numpy(), (df["a"].to_numpy() - 5.0) / 5.0
    part = _fade(z, 2.0, 3.0) + 1.0 - _fade(z, 7.0, 8.0)
    if ruled == "a":
        rule, eta = C.increasing, (0.5 - 0.35 * part) * x
    else:
        rule, eta = C.cap(*CAP), (df["r"] == "S").to_numpy() * 0.2 * part
    y = rng.poisson(np.exp(0.5 + eta)).astype(float)

    def fitted(rule):
        owner = _declared(ruled, "z", rule)[0]
        other = sg.s("z", kind="ps", k=7)
        low = sg.interaction(other.below(3), owner, name="low")
        high = sg.interaction(other.above(7), owner, name="high")
        model = sg.SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            spline_penalty=1000.0,
            terms=[owner, other, low, high],
        )
        return model.fit(df, y)

    plain, reach = fitted(rule), fitted(rule.with_interactions)
    np.testing.assert_allclose(reach.predict(df), plain.predict(df), rtol=1e-6)


def test_a_whole_and_a_stretched_interaction_are_ruled_where_they_meet():
    """The seven cubic functions of ``z`` change at 2.5, 5 and 7.5, and the seven on the stretch at
    1, 2 and 3, where the fade holds the last three at nothing: the stretched interaction left out.
    Of the 7 by 5 pairs, 25 carry weight at one value of ``z``: 5, 5, 5, 5, 3, 1 and 1 from its
    first function to its last."""
    declared = _declared("a", "z", C.increasing.with_interactions, beside="whole")
    model = _fit(declared, "fit", _book("a", "z", "rising"))
    owner = next(group for group in model._groups if group.name == "a")
    own = model._specs["a"]._build_monotone_constraints_raw().n_constraints
    assert owner.constraints.n_constraints == own * (1 + 25)


# ── Levels and rows the rule must hold without ────────────────────


@pytest.mark.parametrize("beside", ["factor", "whole"])
@pytest.mark.parametrize("engine", ["fit", "reml", "binned"])
def test_a_factors_cap_holds_where_a_level_has_no_claim_up_to_the_stretchs_end(engine, beside):
    """Level S has no claim from 2.5 up to the stretch's end at 4: its curve there is the value at
    2.5 brought down to nothing at 4, and the cap holds on the way."""
    df, _, _ = _book("r", "z", "cap")
    z, is_s = df["z"].to_numpy(), (df["r"] == "S").to_numpy()
    rng = np.random.default_rng(5)
    size = 0.5 - 0.8 * _fade(z) + 0.4 * (df["q"] == "v").to_numpy()
    y = rng.poisson(np.exp(-0.3 + is_s * size)).astype(float)
    y[is_s & (z > 2.5) & (z < 4.0)] = 0.0
    along = np.linspace(0.0, 10.0, 101).tolist() + [3.999, 4.001]

    def breach(rule):
        with pytest.warns(UserWarning, match=r"level 'S': z .* tapered to 1\.0 at z 4"):
            model = _fit(_declared("r", "z", rule, beside=beside), engine, (df, y, None))
        return _breach(model, "r", "z", "cap", df, along=along)

    assert breach(C.cap(*CAP)) > 0.1
    assert breach(C.cap(*CAP).with_interactions) <= 1e-9


def test_a_factors_cap_holds_where_a_held_value_meets_the_whole_terms_curve():
    """Level S's last claim before the stretch's end is at 0.5. The value held from there is read
    beside the whole-term curve's at every z up to 4, far past the knots either has near 0.5."""
    df, rng = _frame(4000)
    z, is_s = df["z"].to_numpy(), (df["r"] == "S").to_numpy()
    y = rng.poisson(np.exp(0.3 + is_s * np.where(z < 0.5, 0.3, 1.5))).astype(float)
    y[is_s & (z > 0.5) & (z < 4.0)] = 0.0
    owner = sg.cat("r", base="N", constraint=C.cap(*CAP).with_interactions)
    other = sg.s("z", kind="ps", k=24)
    on_stretch = sg.interaction(other.below(4), owner, name="stretch")
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=0.1,
        terms=[owner, other, on_stretch, sg.interaction(other, owner)],
    )
    with pytest.warns(UserWarning, match=r"held at its value at z 0\.5 and tapered to 1\.0 at z 4"):
        model.fit(df, y)
    along = np.linspace(0.0, 10.0, 201)
    assert _breach(model, "r", "z", "cap", df, along=along) <= 1e-9


@pytest.mark.parametrize("bands", [BANDS, BANDS[::-1]], ids=["last", "first"])
def test_a_rule_holds_past_the_levels_with_rows(bands):
    """The whole term's curve is read at the nearest level with rows for the two levels that have
    none. The set of levels ends at the nearer of them, so its interaction is read there for that
    level and not for the other."""
    df, rng = _frame()
    df = df[~df["band"].isin(bands[4:])].reset_index(drop=True)
    slope = df["band"].map(dict(zip(bands, [-0.5, -0.5, 0.8, 0.0]))).to_numpy()
    y = rng.poisson(np.exp(0.3 + slope * (df["a"].to_numpy() - 5.0) / 5.0)).astype(float)
    owner = sg.s("a", kind="ps", k=6, constraint=C.increasing.with_interactions)
    basis = sg.Spline(kind="cr", k=5)
    order = sg.OrderedCategorical(values=SCORES, base=bands[2], basis=basis)
    other = sg.term("band", order)
    on_stretch = sg.interaction(other.within("B2", "B5"), owner, name="stretch")
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=0.1,
        terms=[owner, other, on_stretch, sg.interaction(other, owner)],
    ).fit(df, y)
    assert _breach(model, "a", "band", "rising", df) <= 1e-9


def test_a_rule_holds_at_a_level_the_fit_never_saw():
    """A declared level with no row reads the interaction on its own side of the stretch, and a
    factor's new level reads the base's curve: the rule holds at both."""
    df, y, _ = _book("a", "band", "rising")
    for gone in ("B1", "B5", "B6"):
        seen = (df["band"] != gone).to_numpy()
        book = df[seen].reset_index(drop=True), y[seen], None
        reach = _fit(_declared("a", "band", C.increasing.with_interactions), "fit", book)
        assert _breach(reach, "a", "band", "rising", df) <= 1e-9

    df, y, _ = _book("r", "z", "cap")
    terms = _declared("r", "z", C.cap(*CAP).with_interactions)
    owner = sg.cat("r", base="N", unseen="base", constraint=C.cap(*CAP).with_interactions)
    terms = [owner, *terms[1:3], sg.interaction(terms[1].below(4), owner)]
    model = _model(terms, "fit").fit(df, y)
    settings = _settings("r", "z")
    with pytest.warns(UserWarning, match="unseen at fit"):
        new = _lines(model, "r", ["X"], settings)
    np.testing.assert_allclose(new, _lines(model, "r", ["N"], settings), rtol=1e-12)


def test_a_rule_holds_on_a_fold_that_drops_the_stretchs_end():
    """Every row before 1 is held out, so one fold's ``within(0.5, 4)`` is ``below(4)``."""
    from sklearn.model_selection import PredefinedSplit

    df, y, _ = _book("a", "z", "rising")
    terms = _declared("a", "z", C.increasing.with_interactions, stretch=("within", 0.5, 4))
    cv = PredefinedSplit(np.where(df["z"] < 1.0, 0, np.arange(len(df)) % 3 - 1))
    with pytest.warns(UserWarning, match=r"within\(0.5, 4\) starts below the values of 'z'"):
        folds = sg.cross_validate(
            _model(terms, "fit"), df, y, cv=cv, return_estimators=True, error_score="raise"
        ).estimators
    ends = [fold._interaction_specs["stretch"]._marginal1.inside[0] for fold in folds]
    assert ends == [-np.inf, 0.5]
    for fold in folds:
        assert _breach(fold, "a", "z", "rising", df) <= 1e-9


@pytest.mark.parametrize("case", [("a", "band", "rising"), ("r", "z", "cap")], ids=":".join)
def test_a_saved_model_keeps_the_rule_beside_a_stretch(case):
    """It predicts as it did, and a refit on other rows holds the rule again."""
    ruled, partner, rule = case
    df, y, _ = book = _book(*case)
    model = _fit(_declared(ruled, partner, RULES[rule]().with_interactions), "reml", book)
    loaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(loaded.predict(df), model.predict(df), rtol=1e-12)
    loaded.fit_reml(df.iloc[::2], y[::2])
    assert _breach(loaded, *case, df) <= 1e-9


# ── A stretch of the ruled term itself ────────────────────────────


@pytest.mark.parametrize("rule", ["rising", "flat"])
@pytest.mark.parametrize("engine", ["fit", "reml", "superlss"])
def test_a_stretch_of_the_ruled_term_is_refused(engine, rule):
    """Its curve there is on knots of its own, so the rule's rows cannot be stated on the two
    together. SuperLSS refuses it too, and does not drop the rule with a warning."""
    a = sg.s("a", kind="ps", k=7, constraint=RULES[rule]().with_interactions)
    z = sg.s("z", kind="ps", k=7)
    said = (
        r"^feature 'a': .*\.with_interactions cannot reach the interaction 'a:z': it is on a "
        r"stretch of 'a' itself, below\(8\), .*declare the interaction on the whole of 'a', "
        r"or drop \.with_interactions$"
    )
    for other in (z, z.above(6)):
        with pytest.raises(ValueError, match=said):
            _fit([a, z, sg.interaction(a.below(8), other)], engine, _book("a", "z", "rising"))


def test_a_stretch_of_a_ruled_ordered_term_is_refused_by_level_and_tensor():
    book = _book("band", "z", "rising")
    owner, other, factor, _, _ = _declared("band", "z", C.increasing.with_interactions)
    for partner in (other, factor):
        terms = [owner, other, factor, sg.interaction(owner.above("B4"), partner)]
        with pytest.raises(ValueError, match=r"on a stretch of 'band' itself, above\('B4'\)"):
            _fit(terms, "fit", book)
