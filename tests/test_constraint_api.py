"""Tests for public constraint tokens."""

import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import (
    BSplineSmooth,
    Constraint,
    ConstraintRules,
    ConstraintSpec,
    PSpline,
    Spline,
    SuperGLM,
    features,
)
from superglm.features.constraint import RULE_KINDS, rules_of

C = Constraint.fit

# A ConstraintSpec(mode="fit", kind="increasing") pickled (protocol 4) when the class had two fields.
_TWO_FIELD_PICKLE = (
    b"\x80\x04\x95\\\x00\x00\x00\x00\x00\x00\x00\x8c\x1csuperglm.features.constraint\x94"
    b"\x8c\x0eConstraintSpec\x94\x93\x94)\x81\x94}\x94(\x8c\x04mode\x94\x8c\x03fit\x94"
    b"\x8c\x04kind\x94\x8c\nincreasing\x94ub."
)


def test_constraint_fit_increasing_token():
    token = Constraint.fit.increasing

    assert isinstance(token, ConstraintSpec)
    assert token.mode == "fit"
    assert token.kind == "increasing"


def test_constraint_postfit_decreasing_token():
    token = Constraint.postfit.decreasing

    assert isinstance(token, ConstraintSpec)
    assert token.mode == "postfit"
    assert token.kind == "decreasing"


def test_reserved_constraint_tokens_exist():
    assert Constraint.fit.convex == ConstraintSpec(mode="fit", kind="convex")
    assert Constraint.fit.concave == ConstraintSpec(mode="fit", kind="concave")
    assert Constraint.postfit.convex == ConstraintSpec(mode="postfit", kind="convex")
    assert Constraint.postfit.concave == ConstraintSpec(mode="postfit", kind="concave")
    assert features.Constraint is Constraint


def test_pspline_constraint_token_normalizes_to_internal_monotone_fields():
    spec = PSpline(n_knots=8, constraint=Constraint.fit.increasing)

    assert spec.monotone == "increasing"
    assert spec.monotone_mode == "fit"


def test_constraint_fit_convex_token_normalizes_to_shape_fields():
    spec = BSplineSmooth(n_knots=8, constraint=Constraint.fit.convex)

    assert spec.constraint_kind == "convex"
    assert spec.constraint_mode == "fit"
    assert spec.monotone == "convex"
    assert spec.monotone_mode == "fit"


def test_constraint_postfit_concave_token_normalizes_to_shape_fields():
    spec = PSpline(n_knots=8, constraint=Constraint.postfit.concave)

    assert spec.constraint_kind == "concave"
    assert spec.constraint_mode == "postfit"
    assert spec.monotone == "concave"
    assert spec.monotone_mode == "postfit"


def test_pspline_rejects_old_public_monotone_arguments():
    with pytest.raises(TypeError):
        PSpline(n_knots=8, monotone="increasing", monotone_mode="fit")


def test_spline_factory_rejects_old_public_monotone_arguments():
    with pytest.raises(TypeError):
        Spline(kind="ps", n_knots=8, monotone="increasing", monotone_mode="fit")


def test_and_builds_rules_in_order():
    rules = C.increasing & C.concave & C.cap(0.6, 1.8)
    assert isinstance(rules, ConstraintRules)
    assert [r.kind for r in rules] == ["increasing", "concave", "cap"]
    assert len(rules) == 3
    assert rules.describe() == "increasing & concave & cap(0.6, 1.8)"
    assert (
        repr(rules)
        == "Constraint.fit.increasing & Constraint.fit.concave & Constraint.fit.cap(0.6, 1.8)"
    )


def test_and_joins_rules_with_rules_in_either_order():
    left = C.increasing & C.concave
    right = C.max_step(0.15) & C.flat.within(25, 40)
    assert [r.kind for r in left & right] == ["increasing", "concave", "max_step", "flat"]
    assert [r.kind for r in C.cap(0.5, 2) & left] == ["cap", "increasing", "concave"]
    assert [r.kind for r in left & C.cap(0.5, 2)] == ["increasing", "concave", "cap"]


def test_single_rule_tokens_keep_their_old_identity():
    assert C.increasing == ConstraintSpec(mode="fit", kind="increasing")
    assert hash(C.increasing) == hash(ConstraintSpec(mode="fit", kind="increasing"))
    assert C.increasing.stretch == (None, None)
    assert repr(C.increasing) == "Constraint.fit.increasing"
    assert repr(Constraint.postfit.concave) == "Constraint.postfit.concave"
    assert set(RULE_KINDS) >= {"flat", "cap", "max_step"}


def test_stretches():
    r = C.decreasing.below(25)
    assert r.stretch == (None, 25) and r.describe() == "decreasing.below(25)"
    assert C.flat.within(25, 40).stretch == (25, 40)
    assert C.increasing.above(40).stretch == (40, None)
    assert C.flat.within(25, 40).describe() == "flat.within(25, 40)"
    assert C.increasing.above(40).describe() == "increasing.above(40)"


def test_label_stretches_are_kept_and_compared_only_after_resolve():
    position = {"young": 20.0, "mid": 40.0, "old": 60.0}.__getitem__
    overlapping = C.increasing.within("young", "old") & C.decreasing.above("mid")
    assert overlapping.rules[0].stretch == ("young", "old")
    overlapping.validate()  # labels are not compared before resolve
    with pytest.raises(ValueError, match=r"\[40, 60\]"):
        overlapping._resolve(position)
    disjoint = C.increasing.below("mid") & C.decreasing.above("mid")
    assert [r.stretch for r in disjoint._resolve(position)] == [(None, 40.0), (40.0, None)]


def test_resolve_refuses_labels_that_land_out_of_order():
    rules = ConstraintRules((C.increasing.within("old", "young"),))
    rules.validate()
    with pytest.raises(ValueError, match="lo < hi"):
        rules._resolve({"young": 20.0, "old": 60.0}.__getitem__)


def test_split_partitions_by_kind_preserving_order():
    rules = C.increasing & C.cap(0.5, 2) & C.concave & C.max_step(0.2)
    shape, rest = rules._split(frozenset({"increasing", "concave"}))
    assert [r.kind for r in shape] == ["increasing", "concave"]
    assert [r.kind for r in rest] == ["cap", "max_step"]
    assert isinstance(shape, ConstraintRules) and isinstance(rest, ConstraintRules)


def test_describe_cap_and_max_step():
    assert C.cap(0.6, 1.8).describe() == "cap(0.6, 1.8)"
    assert C.max_step(0.15).describe() == "max_step(0.15)"
    assert C.max_step(0.2, 0.1).describe() == "max_step(0.2, 0.1)"
    assert C.max_step(0.15).bounds == (0.15, 0.15)


def test_a_slope_limit_is_written_with_per():
    """``per=`` is said wherever the rule is, beside both bounds, its stretch and its reach."""
    assert C.max_step(0.02, per=1).describe() == "max_step(0.02, per=1)"
    assert C.max_step(0.03, 0.01, per=5).describe() == "max_step(0.03, 0.01, per=5)"
    assert C.max_step(0.02, per=1).below(30).describe() == "max_step(0.02, per=1).below(30)"
    assert C.max_step(0.02, per=2.5).above(3.5).describe() == "max_step(0.02, per=2.5).above(3.5)"
    full = C.max_step(0.03, 0.01, per=5).within(10, 30).with_interactions
    assert full.describe() == "max_step(0.03, 0.01, per=5).within(10, 30).with_interactions"
    assert full == C.max_step(0.03, 0.01, per=5).with_interactions.within(10, 30)
    assert repr(full) == f"Constraint.fit.{full.describe()}"
    assert C.max_step(0.15).below("B3").describe() == "max_step(0.15).below('B3')"
    assert C.max_step(0.02, per=1) != C.max_step(0.02) != C.max_step(0.02, per=2)
    rules = C.increasing.with_interactions & full
    for copied in (copy.deepcopy(rules), pickle.loads(pickle.dumps(rules))):
        assert copied == rules and copied.describe() == rules.describe()
        assert copied.rules[1].per == 5 and copied.rules[1].bounds == (0.03, 0.01)


def test_a_rule_pickled_before_per_reads_none():
    old = C.max_step(0.15)
    del old.__dict__["per"]
    assert old.describe() == "max_step(0.15)" and old == C.max_step(0.15)


def test_slope_limits_on_stretches_that_do_not_overlap_combine():
    for rules in (
        C.max_step(0.02, per=1).below(30) & C.max_step(0.05, per=1).above(30),
        C.max_step(0.02, per=1).within(0, 10) & C.max_step(0.15).above(20),
    ):
        rules.validate()
        rules.validate_stretches()
    whole = C.max_step(0.02, per=1) & C.max_step(0.05, per=1).above(30)
    with pytest.raises(ValueError, match="one max_step rule per term.*a stretch of its own"):
        whole.validate()
    crossed = C.max_step(0.02, per=1).below(40) & C.max_step(0.05, per=1).above(30)
    crossed.validate()
    with pytest.raises(ValueError, match=r"both apply on \[30, 40\]"):
        crossed.validate_stretches()


@pytest.mark.parametrize("per", [0, -1, float("nan"), float("inf"), True, "1"])
def test_per_must_be_a_distance(per):
    with pytest.raises(
        ValueError,
        match=r"^max_step needs per > 0, a distance in the input's own units, got per=",
    ):
        C.max_step(0.02, per=per)


def test_a_slope_limit_keeps_a_small_change_over_a_small_distance():
    """Mutation: ``log(1 + up)`` reads 1e-17 as no rise at all."""
    (least, most) = C.max_step(1e-17, per=1e-17)._slope
    assert most == pytest.approx(1.0, rel=1e-12) and least == pytest.approx(-1.0, rel=1e-12)
    with pytest.raises(ValueError, match="per=1e-320 is too short"):
        C.max_step(0.02, per=1e-320)


@pytest.mark.parametrize("rules", ["slope", "increasing & slope"])
def test_a_slope_limit_on_a_spline_of_degree_0_is_refused(rules):
    rule = C.max_step(0.02, per=1)
    rule = rule if rules == "slope" else C.increasing & rule
    with pytest.raises(
        ValueError,
        match=r"^max_step\(0\.02, per=1\) limits a slope, and a spline of degree 0 is made of "
        r"steps; raise the degree \(degree=3 is a cubic\)$",
    ):
        Spline(kind="ps", n_knots=6, degree=0, constraint=rule)


@pytest.mark.parametrize(
    "bad, match",
    [
        (lambda: C.cap(1.1, 2.0), "contain 1"),
        (lambda: C.cap(0.0, 2.0), "contain 1"),
        (lambda: C.cap(0.5, 0.5), "lo < hi"),
        (lambda: C.cap(None, None), "bounds nothing"),
        (lambda: C.max_step(0.1, 1.0), "down"),
        (lambda: C.max_step(0.0), "up"),
        (lambda: C.max_step(1.5), "down"),
        (
            lambda: (
                C.increasing.within(20, 40) & C.decreasing.within(30, 50)
            ).validate_stretches(),
            r"\[30, 40\]",
        ),
        (lambda: (C.concave & C.convex.above(10)).validate_stretches(), "overlap"),
        (lambda: (C.cap(0.5, 2) & C.cap(0.6, 1.8)).validate(), "one cap"),
        (lambda: (C.max_step(0.1) & C.max_step(0.2)).validate(), "one max_step"),
        (
            lambda: (C.flat.within(10, 30) & C.flat.within(20, 40)).validate_stretches(),
            r"\[20, 30\]",
        ),
        (lambda: rules_of_flat().validate(), "needs a stretch"),
        (lambda: (C.flat.within(40, 25) & C.increasing).validate_stretches(), "lo < hi"),
        (
            lambda: C.flat.within(25, 25),
            r"^within\(25, 25\) starts and ends at the same point, which leaves no stretch; "
            "give two different ends$",
        ),
        (lambda: C.increasing.below(5).above(1), "already has a stretch"),
        (lambda: C.cap(0.5, 2).below(1), "whole curve"),
        (lambda: C.increasing.below(float("nan")), "finite"),
        (lambda: Constraint.postfit.increasing & C.concave, "fit-time"),
        (lambda: C.concave & Constraint.postfit.increasing, "fit-time"),
        (lambda: Constraint.postfit.increasing.below(3), "fit-time"),
        (lambda: ConstraintRules((ConstraintSpec("postfit", "flat"),)).validate(), "fit-time"),
    ],
)
def test_refusals(bad, match):
    with pytest.raises(ValueError, match=match):
        bad()


@pytest.mark.parametrize("end", [np.int64(5), np.float32(2.5), np.float64(4.0)])
def test_numpy_scalar_stretch_ends_are_accepted(end):
    """Mutation: the end check accepted only built-in int and float."""
    assert C.increasing.below(end).hi == end
    assert C.increasing.within(end, 10).lo == end


@pytest.mark.parametrize("end", [np.float64("nan"), np.float32("inf"), np.True_, True])
def test_non_finite_and_boolean_stretch_ends_are_refused(end):
    with pytest.raises(ValueError, match="a stretch end must be a finite number or a band label"):
        C.increasing.below(end)


def test_a_stretch_end_names_any_level_and_no_spline_can_place_it():
    """A date is a level of an ordered term, where a list is nothing a level can be."""
    day = pd.Timestamp("2024-03-01")
    rules = C.decreasing.below(day) & C.increasing.above(day)
    rules.validate()
    rules.validate_stretches()
    with pytest.raises(ValueError, match="a stretch end must be a finite number or a band label"):
        C.decreasing.below([day])
    model = SuperGLM(
        family="gaussian", features={"x": Spline(kind="ps", n_knots=5, constraint=rules)}
    )
    with pytest.raises(ValueError, match="ends at a band label, which only an ordered"):
        model.fit(pd.DataFrame({"x": np.linspace(0, 1, 50)}), np.zeros(50))


def rules_of_flat():
    return C.flat & C.increasing


def test_disjoint_and_touching_stretches_are_accepted():
    for rules in (
        C.increasing.below(30) & C.decreasing.above(30),
        C.increasing & C.convex & C.cap(0.5, 2) & C.max_step(0.1),
        C.decreasing.within(0, 10) & C.decreasing.within(20, 30),
    ):
        rules.validate()
        rules.validate_stretches()


def test_rules_of_reads_legacy_single_rule():
    class Old:
        constraint_kind, constraint_mode = "increasing", "fit"

    assert [r.kind for r in rules_of(Old())] == ["increasing"]

    class Older:
        monotone, monotone_mode = "decreasing", "postfit"

    assert rules_of(Older()).rules[0] == Constraint.postfit.decreasing


def test_rules_of_prefers_constraint_rules_and_defaults_to_empty():
    class New:
        constraint_rules = C.increasing & C.concave
        constraint_kind, constraint_mode = "decreasing", "fit"

    assert [r.kind for r in rules_of(New())] == ["increasing", "concave"]
    assert len(rules_of(object())) == 0

    class Unconstrained:
        constraint_kind = None
        constraint_rules = None

    assert len(rules_of(Unconstrained())) == 0


def test_rules_of_reads_a_real_spline_spec():
    spec = PSpline(n_knots=8, constraint=Constraint.fit.convex)
    assert rules_of(spec).rules == (Constraint.fit.convex,)
    assert len(rules_of(PSpline(n_knots=8))) == 0


def test_two_field_pickle_loads_and_equals_the_new_token():
    old = pickle.loads(_TWO_FIELD_PICKLE)
    assert old == C.increasing
    assert old.stretch == (None, None) and old.bounds is None
    assert old.describe() == "increasing"
    assert pickle.loads(pickle.dumps(C.cap(0.6, 1.8))) == C.cap(0.6, 1.8)
    rules = C.increasing.below(3) & C.max_step(0.2)
    assert pickle.loads(pickle.dumps(rules)) == rules


def test_spline_stores_rules():
    spec = Spline(kind="ps", k=12, constraint=C.increasing & C.concave)
    assert spec.constraint_rules.describe() == "increasing & concave"
    assert spec.constraint_kind == "increasing & concave"
    assert spec.constraint_mode == "fit"
    assert (spec.monotone, spec.monotone_mode) == ("increasing & concave", "fit")
    assert rules_of(spec) == C.increasing & C.concave


def test_single_rule_spec_unchanged():
    spec = Spline(kind="ps", k=12, constraint=C.increasing)
    assert (spec.constraint_kind, spec.constraint_mode) == ("increasing", "fit")
    assert (spec.monotone, spec.monotone_mode) == ("increasing", "fit")
    assert rules_of(spec).rules == (C.increasing,)
    post = Spline(kind="ps", k=12, constraint=Constraint.postfit.decreasing)
    assert (post.constraint_kind, post.constraint_mode) == ("decreasing", "postfit")
    none = Spline(kind="ps", k=12)
    assert (none.constraint_kind, none.constraint_mode, len(none.constraint_rules)) == (
        None,
        "postfit",
        0,
    )


@pytest.mark.parametrize(
    "rule",
    [C.increasing.below(25), C.flat.within(20, 30), C.cap(0.6, 1.8), C.max_step(0.2)],
)
def test_a_single_stretched_or_new_rule_is_a_collection_not_dropped(rule):
    spec = Spline(kind="ps", k=12, constraint=rule)
    assert spec.constraint_rules.rules == (rule,)
    assert spec.constraint_kind == rule.describe()
    assert spec.constraint_mode == "fit"
    assert (spec.monotone, spec.monotone_mode) == (rule.describe(), "fit")


def test_a_rule_collection_never_fits_with_rules_dropped():
    # Shape collections and caps build rows; a spline has no levels to limit steps between.
    x = np.linspace(0.0, 50.0, 200)
    for rule in (C.increasing.below(25), C.increasing & C.concave, C.increasing & C.cap(0.6, 1.8)):
        assert Spline(kind="ps", k=12, constraint=rule).build(x).constraints.A.shape[0] > 0
    spec = Spline(kind="ps", k=12, constraint=C.increasing & C.max_step(0.2))
    with pytest.raises(ValueError, match="or band the feature with OrderedCategorical"):
        spec.build(x)


def test_max_step_on_a_spline_is_refused_for_its_missing_levels_before_its_link():
    """A spline's step limit with no distance asks for ``per=``, and does not blame the link.

    Mutation: with the link checked first, the identity-link fit names the link.
    """
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 500)})
    spline = Spline(kind="ps", k=8, constraint=C.increasing & C.max_step(0.2))
    model = SuperGLM(family="gaussian", selection_penalty=0.0, features={"x": spline})
    with pytest.raises(
        ValueError,
        match=r"^Feature 'x': max_step\(0\.2\) limits the step between adjacent levels, and a "
        r"spline term has no levels; give per=, the distance the limit is for, as in "
        r"max_step\(0\.2, per=1\) for 20% per unit of the input, or band the feature with "
        r"OrderedCategorical$",
    ):
        model.fit(X, rng.normal(size=500))


def test_the_refusal_of_a_step_limit_on_a_spline_writes_the_rule_it_asks_for():
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 200)})
    spline = Spline(kind="ps", k=8, constraint=C.max_step(0.2, 0.1).below(0.5))
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={"x": spline})
    with pytest.raises(
        ValueError,
        match=r"max_step\(0\.2, 0\.1\)\.below\(0\.5\) limits the step.* as in "
        r"max_step\(0\.2, 0\.1, per=1\)\.below\(0\.5\) for 20% up and 10% down per unit of the "
        r"input, or band",
    ):
        model.fit(X, np.ones(200))


def test_per_rule_degree_checks():
    with pytest.raises(ValueError) as single:
        Spline(kind="bs", degree=0, constraint=C.convex)
    with pytest.raises(ValueError) as combined:
        Spline(kind="bs", degree=0, constraint=C.increasing & C.convex)
    assert str(combined.value) == str(single.value)
    with pytest.raises(NotImplementedError, match="degree <= 3") as high:
        Spline(kind="bs", degree=4, constraint=C.increasing & C.concave)
    assert "Constraint.postfit" in str(high.value)
    # A shape that is not curvature has no degree limit.
    Spline(kind="bs", degree=4, constraint=C.increasing & C.max_step(0.2))


def test_flat_on_a_degree_zero_spline_is_refused():
    """A flat stretch holds the slope at zero, and a degree-0 spline has no slope.

    Mutation: the build formed 0/0 derivative rows and failed in the equality
    projection with "SVD did not converge".
    """
    for rules in (C.flat.within(3, 7), C.increasing & C.flat.within(3, 7)):
        with pytest.raises(
            ValueError,
            match=r"flat\.within\(3, 7\) needs a spline of degree 1 or more.*degree=0.*"
            r"explicit knots.*OrderedCategorical",
        ):
            Spline(kind="ps", n_knots=6, degree=0, constraint=rules)
    Spline(kind="ps", n_knots=6, degree=1, constraint=C.flat.within(3, 7))


@pytest.mark.parametrize("rules", [C.cap(0.8, 1.2), C.increasing & C.cap(0.8, 1.2)])
def test_degree_zero_spline_with_a_cap_builds(rules):
    """A degree-0 spline has no slope coefficients, so with no flat rule nothing is held flat.

    Mutation: every span read as held, the whole-range flat refusal fired with no
    flat rule to name, and the build failed unpacking an empty list; the flat rows
    divided 0/0 with no region to hold.
    """
    spec = Spline(kind="ps", n_knots=6, degree=0, constraint=rules)
    with warnings.catch_warnings(), np.errstate(invalid="raise", divide="raise"):
        warnings.simplefilter("error")
        info = spec.build(np.linspace(0.0, 10.0, 200))
    assert info.constraints is not None and info.constraints.A.shape[0] > 0


def test_ranges_with_rules_still_refused():
    from superglm import PolynomialRange

    with pytest.raises(ValueError, match="would move the pinned coefficients"):
        Spline(
            kind="cr",
            polynomial_ranges=[PolynomialRange(1, 2, 0)],
            constraint=C.increasing & C.concave,
        )


def test_constraint_input_is_checked():
    with pytest.raises(TypeError, match="Constraint"):
        Spline(kind="ps", k=12, constraint="increasing")
    with pytest.raises(ValueError, match="at most one cap"):
        Spline(kind="ps", k=12, constraint=C.cap(0.6, 1.8) & C.cap(0.5, 2.0))


def test_rules_of_derives_the_rule_of_a_spec_saved_before_collections():
    spec = Spline(kind="ps", k=12, constraint=C.increasing)
    del spec.__dict__["constraint_rules"]  # what an old pickle holds
    assert rules_of(spec).rules == (C.increasing,)
    assert len(rules_of(Spline(kind="ps", k=12))) == 0


def test_numeric_stretch_ends_are_ordered_and_overlap_checked_where_they_are_placed():
    """A numeric end may be an ordered-band label, so only a placed stretch is compared.

    A spline term places its ends on its own axis at the build, an ordered term
    on its level positions (``test_ordered_numeric_labels_follow_declared_order``).
    Mutation: both were compared as numbers when the rules were built, so the
    spline below was refused at construction, and a numeric label order was too.
    """
    rng = np.random.default_rng(8)
    X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, 300)})
    y = rng.poisson(2.0, 300).astype(float)
    for rules, match in [
        (C.decreasing.below(6) & C.increasing.above(4), r"both apply on \[4, 6\]"),
        (C.flat.within(7, 3) & C.increasing.below(2), "lo < hi"),
    ]:
        spec = Spline(kind="ps", k=8, constraint=rules)
        with pytest.raises(ValueError, match=rf"^Feature 'x': .*{match}"):
            SuperGLM(family="poisson", selection_penalty=0.0, features={"x": spec}).fit(X, y)


def test_with_interactions_reads_as_written():
    """``.with_interactions`` is on every rule word and on a set joined with ``&``."""
    reach = C.increasing.with_interactions
    assert reach.interactions and not C.increasing.interactions
    assert reach != C.increasing
    assert reach.describe() == "increasing.with_interactions"
    assert repr(reach) == "Constraint.fit.increasing.with_interactions"
    assert C.cap(0.8, 1.25).with_interactions.describe() == "cap(0.8, 1.25).with_interactions"
    assert C.max_step(0.15).with_interactions.describe() == "max_step(0.15).with_interactions"
    both = (C.increasing & C.concave).with_interactions
    assert both == C.increasing.with_interactions & C.concave.with_interactions
    assert both.describe() == "increasing.with_interactions & concave.with_interactions"
    assert both.reaches_interactions
    assert not (C.increasing & C.concave).reaches_interactions
    assert not ConstraintRules(()).reaches_interactions


def test_with_interactions_commutes_with_a_stretch():
    before = C.increasing.below(30).with_interactions
    assert before == C.increasing.with_interactions.below(30)
    assert before.describe() == "increasing.below(30).with_interactions"
    flat = C.flat.with_interactions.within(4, 6)
    assert flat.describe() == "flat.within(4, 6).with_interactions"
    placed = ConstraintRules((C.increasing.above("B3").with_interactions,))._resolve(lambda _: 3.0)
    assert placed.rules == (C.increasing.above(3).with_interactions,)


def test_reach_is_one_choice_per_term():
    """A term's rules reach together or not at all, and the refusal gives the fix."""
    with pytest.raises(
        ValueError,
        match=r"^increasing\.with_interactions & concave gives \.with_interactions to some of "
        r"this term's rules and not to others; a term's rules reach its interactions together "
        r"or not at all\. Write \(increasing & concave\)\.with_interactions, or drop "
        r"\.with_interactions$",
    ):
        Spline(kind="ps", k=8, constraint=C.increasing.with_interactions & C.concave)
    fixed = Spline(kind="ps", k=8, constraint=(C.increasing & C.concave).with_interactions)
    assert rules_of(fixed).reaches_interactions


def test_with_interactions_is_fit_time_only():
    with pytest.raises(ValueError, match=r"^\.with_interactions is fit-time only"):
        _ = Constraint.postfit.increasing.with_interactions


def test_reach_survives_level_names():
    """An ordered term's reach is read on its inner spline, where an interaction reads it.

    The shape rules move onto the inner spline with their stretch ends placed;
    a cap or a step limit stays on the term, so the inner spline answers for it.
    """
    from superglm import OrderedCategorical
    from superglm.features.constraint import reaches_interactions

    bands = [f"B{i}" for i in range(8)]
    column = np.array(bands, dtype=object).repeat(20)

    def built(rule):
        spec = OrderedCategorical(order=bands, basis=Spline(kind="ps", k=5, constraint=rule))
        spec.build(column)
        return spec

    stretched = built(C.increasing.below("B3").with_interactions)
    assert rules_of(stretched._basis_spline).reaches_interactions
    capped = built(C.cap(0.5, 2).with_interactions)
    assert not rules_of(capped._basis_spline)
    assert reaches_interactions(capped._basis_spline)
    assert reaches_interactions(capped)
    whole = built(C.increasing.with_interactions)
    assert reaches_interactions(whole._basis_spline)
    assert not reaches_interactions(built(C.cap(0.5, 2))._basis_spline)
    assert not reaches_interactions(built(C.increasing.below("B3"))._basis_spline)


def test_reach_survives_copy_pickle_and_rebuild():
    """Cloning, saving and rebuilding a term keep the word; a rule saved before it does not reach."""
    import copy

    from superglm import Categorical
    from superglm.features.rebuild import rebased_spline

    rule = C.increasing.above(3).with_interactions
    spec = Spline(kind="ps", k=8, constraint=rule)
    copies = [
        copy.deepcopy(spec),
        pickle.loads(pickle.dumps(spec)),
        rebased_spline(spec, kind="bs", select=False),
    ]
    assert [rules_of(c).rules for c in copies] == [(rule,)] * 3
    cap = C.cap(0.8, 1.25).with_interactions
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"x": spec, "r": Categorical(constraint=cap)},
    )
    clone = model.clone_unfitted()
    assert rules_of(clone._specs["x"]).rules == (rule,)
    assert rules_of(clone._specs["r"]).rules == (cap,)
    assert pickle.loads(pickle.dumps(cap)) == cap
    saved = pickle.loads(_TWO_FIELD_PICKLE)
    assert saved.interactions is False and saved == C.increasing


def test_no_post_fit_repair_is_offered_for_a_reaching_rule():
    """A post-fit repair moves one main effect, so no message offers it for a reaching rule."""
    from superglm.features._spline_config import fit_time_select_message
    from superglm.features.constraint import postfit_token

    reach = ConstraintRules((C.increasing.with_interactions,))
    assert postfit_token(reach) is None
    assert "Constraint.postfit.increasing" not in fit_time_select_message(reach)
    assert "increasing.with_interactions" in fit_time_select_message(reach)


@pytest.mark.pins_behaviour
def test_plain_rule_text_is_unchanged():
    """Pins that a rule without ``.with_interactions`` prints and suggests as it did.

    Summaries, warnings and refusals name a rule by ``describe()``, so a
    changed plain text would change existing reports.
    """
    from superglm.features._spline_config import fit_time_select_message
    from superglm.features.constraint import postfit_token

    assert C.increasing.describe() == "increasing"
    assert repr(C.increasing.below(30)) == "Constraint.fit.increasing.below(30)"
    assert (C.increasing & C.cap(0.6, 1.8)).describe() == "increasing & cap(0.6, 1.8)"
    plain = ConstraintRules((C.increasing,))
    assert postfit_token(plain) == "Constraint.postfit.increasing"
    assert fit_time_select_message(plain).endswith("or Constraint.postfit.increasing.")
