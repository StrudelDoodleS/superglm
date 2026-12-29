"""``interaction(a, b)`` from two term objects, and a term's ``below``, ``above`` and ``within``."""

import copy
import pickle
from functools import cache

import numpy as np
import pandas as pd
import pytest
import sklearn.base

from superglm import (
    GammaLS,
    Numeric,
    OrderedCategorical,
    Polynomial,
    Spline,
    SuperGLM,
    cat,
    interaction,
    re,
    s,
    term,
    ti,
)
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    NumericInteraction,
    PolynomialCategorical,
    PolynomialInteraction,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
)
from superglm.sklearn import SuperGLMClassifier, SuperGLMRegressor
from superglm.terms import normalize_terms

BANDS = [f"B{i}" for i in range(1, 7)]


@cache
def _data():
    rng = np.random.default_rng(20261209)
    n = 600
    X = pd.DataFrame(
        {
            "x": rng.uniform(size=n),
            "z": rng.uniform(size=n),
            "g": rng.choice(["a", "b", "c"], n),
            "h": rng.choice(["u", "v"], n),
            "band": rng.choice(BANDS, n),
            ("veh", "age"): rng.uniform(18.0, 90.0, n),
            ("geo", 1): rng.choice(["A", "B"], n),
        }
    )
    eta = 0.3 * np.sin(3.0 * X["x"]) + 0.2 * X["z"] + 0.2 * (X["g"] == "a")
    eta += 0.3 * X["x"] * (X["h"] == "v")
    return X, rng.poisson(np.exp(eta)).astype(float)


@pytest.fixture(scope="module")
def data():
    return _data()


def _numeric(column):
    return term(column, Numeric())


def _polynomial(column):
    return term(column, Polynomial(degree=2))


def _ordered(column):
    return term(column, OrderedCategorical(order=BANDS, basis=Spline(k=5)))


# Each pair of term kinds as a user writes it, with the class and the parent order the
# pair builds, written by hand: the oracle no dispatch table has touched.
PAIRS = {
    "spline_cat": (lambda: (s("x", k=6), cat("g")), SplineCategorical, ("x", "g")),
    "cat_spline": (lambda: (cat("g"), s("x", k=6)), SplineCategorical, ("x", "g")),
    "ordered_cat": (lambda: (_ordered("band"), cat("g")), SplineCategorical, ("band", "g")),
    "spline_spline": (lambda: (s("x", k=6), s("z", k=6)), TensorInteraction, ("x", "z")),
    "spline_numeric": (lambda: (s("x", k=6), _numeric("z")), SplineNumeric, ("x", "z")),
    "numeric_spline": (lambda: (_numeric("z"), s("x", k=6)), SplineNumeric, ("x", "z")),
    "ordered_numeric": (lambda: (_ordered("band"), _numeric("z")), SplineNumeric, ("band", "z")),
    "cat_cat": (lambda: (cat("g"), cat("h")), CategoricalInteraction, ("g", "h")),
    "numeric_cat": (lambda: (_numeric("z"), cat("g")), NumericCategorical, ("z", "g")),
    "cat_numeric": (lambda: (cat("g"), _numeric("z")), NumericCategorical, ("z", "g")),
    "numeric_numeric": (lambda: (_numeric("x"), _numeric("z")), NumericInteraction, ("x", "z")),
    "polynomial_cat": (lambda: (_polynomial("z"), cat("g")), PolynomialCategorical, ("z", "g")),
    "cat_polynomial": (lambda: (cat("g"), _polynomial("z")), PolynomialCategorical, ("z", "g")),
    "polynomial_polynomial": (
        lambda: (_polynomial("x"), _polynomial("z")),
        PolynomialInteraction,
        ("x", "z"),
    ),
}


@cache
def _by_hand(pair: str, discrete: bool) -> SuperGLM:
    """The pair's model with its interaction class and parent order written out.

    A specification that carries ``parent_names`` and a ``name`` is registered by
    ``interactions=`` as it stands: no dispatch table and no term declaration.
    """
    make, cls, parents = PAIRS[pair]
    a, b = make()
    spec = cls(*parents)
    spec.name = ":".join(parents)
    features = {a.column: a.spec, b.column: b.spec}
    return SuperGLM(features=features, interactions=[spec], discrete=discrete).fit(*_data())


def _assert_same_fit(left: SuperGLM, right: SuperGLM, X: pd.DataFrame) -> None:
    assert [g.name for g in left._groups] == [g.name for g in right._groups]
    assert np.array_equal(left.result.beta, right.result.beta)
    assert left.result.intercept == right.result.intercept
    assert left.result.deviance == right.result.deviance
    assert np.array_equal(left.predict(X), right.predict(X))


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("pair", sorted(PAIRS))
def test_two_terms_build_the_class_their_kinds_pair_as(data, pair, discrete):
    X, y = data
    a, b = PAIRS[pair][0]()
    as_terms = SuperGLM(terms=[a, b, interaction(a, b)], discrete=discrete).fit(X, y)
    _assert_same_fit(as_terms, _by_hand(pair, discrete), X)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("pair", sorted(PAIRS))
def test_the_tuple_form_builds_what_it_always_has(data, pair, discrete):
    """Pins ``interactions=[(left, right)]`` for every pair of kinds, in the order written.

    The tuple form reads the dispatch table; the hand-written specification beside it
    does not, so a table that picked another class or swapped the parents would show.
    """
    X, y = data
    a, b = PAIRS[pair][0]()
    features = {a.column: a.spec, b.column: b.spec}
    as_tuple = SuperGLM(features=features, interactions=[(a.column, b.column)], discrete=discrete)
    _assert_same_fit(as_tuple.fit(X, y), _by_hand(pair, discrete), X)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("pair", sorted(PAIRS))
def test_a_declared_specification_builds_what_it_always_has(data, pair, discrete):
    """Pins ``terms=[..., interaction(spec)]``, by position and by ``spec=``, for every class.

    ``interaction`` and ``normalize_terms`` are on one side only: the other is the same
    specification registered by ``interactions=``.
    """
    X, y = data
    make, cls, parents = PAIRS[pair]
    a, b = make()
    by_hand = _by_hand(pair, discrete)
    for declared in (interaction(cls(*parents)), interaction(spec=cls(*parents))):
        _assert_same_fit(SuperGLM(terms=[a, b, declared], discrete=discrete).fit(X, y), by_hand, X)


@pytest.mark.pins_behaviour
def test_ti_builds_what_it_always_has(data):
    """Pins ``ti``, its options included, against the tensor written by hand."""
    X, y = data
    spec = TensorInteraction("z", "x", n_knots=(3, 4), decompose=True)
    spec.name = "z:x"
    by_hand = SuperGLM(features={"x": Spline(k=6), "z": Spline(k=6)}, interactions=[spec])
    declared = ti("z", "x", n_knots=(3, 4), decompose=True)
    as_terms = SuperGLM(terms=[s("x", k=6), s("z", k=6), declared])
    _assert_same_fit(as_terms.fit(X, y), by_hand.fit(X, y), X)


@cache
def _tuple_label_model() -> SuperGLM:
    spec = SplineCategorical(("veh", "age"), ("geo", 1))
    spec.name = "('veh', 'age'):('geo', 1)"
    features = {("veh", "age"): Spline(k=6), ("geo", 1): cat(("geo", 1), base="A").spec}
    return SuperGLM(features=features, interactions=[spec]).fit(*_data())


def test_a_tuple_label_is_a_column_not_a_pair(data):
    X, y = data
    a, b = s(("veh", "age"), k=6), cat(("geo", 1), base="A")
    declared = interaction(b, a)
    assert declared.spec.parent_names == (("veh", "age"), ("geo", 1))
    as_terms = SuperGLM(terms=[a, b, declared]).fit(X, y)
    _assert_same_fit(as_terms, _tuple_label_model(), X)


@pytest.mark.pins_behaviour
def test_tuple_labels_build_what_they_always_have(data):
    """Pins the tuple form and ``interaction(spec)`` on columns whose labels are tuples."""
    X, y = data
    age, area = ("veh", "age"), ("geo", 1)
    by_hand = _tuple_label_model()
    features = {age: Spline(k=6), area: cat(area, base="A").spec}
    _assert_same_fit(SuperGLM(features=features, interactions=[(area, age)]).fit(X, y), by_hand, X)
    declared = interaction(SplineCategorical(age, area))
    terms = [s(age, k=6), cat(area, base="A"), declared]
    _assert_same_fit(SuperGLM(terms=terms).fit(X, y), by_hand, X)


def test_the_class_does_not_depend_on_argument_order():
    age, area = s("DrivAge"), cat("Area")
    assert interaction(area, age).name == interaction(age, area).name == "DrivAge:Area"
    assert type(interaction(area, age).spec) is SplineCategorical
    assert interaction(area, age).spec.parent_names == ("DrivAge", "Area")
    assert interaction(age, area, name="curves").name == "curves"


def test_one_table_serves_the_tuple_and_the_two_terms():
    from superglm import dm_builder
    from superglm.features.interaction import interaction_class

    assert interaction_class(cat("g").spec, s("x").spec) == (SplineCategorical, True)
    assert interaction_class(s("x").spec, s("z").spec) == (TensorInteraction, False)
    assert not hasattr(dm_builder, "_INTERACTION_CLASSES")


def test_two_terms_declare_a_superlss_predictor():
    family = GammaLS()
    age, area = s("x"), cat("g")
    template = family.mean(age, area, interaction(area, age))._template
    assert type(template.interaction_specs["x:g"]) is SplineCategorical


def test_one_term_is_refused():
    with pytest.raises(TypeError, match=r"got one term, s\('DrivAge'\); an interaction needs two"):
        interaction(s("DrivAge"))


@pytest.mark.parametrize("second", ["Area", None, Spline()], ids=["label", "none", "spec"])
def test_column_labels_are_refused(second):
    with pytest.raises(TypeError, match="argument 2 is .* pass the term objects"):
        interaction(s("DrivAge"), second)
    with pytest.raises(TypeError, match="argument 1 is 'DrivAge'"):
        interaction("DrivAge", "Area")


def test_a_specification_takes_no_second_argument():
    with pytest.raises(TypeError, match="pass one specification or two terms"):
        interaction(SplineCategorical("DrivAge", "Area"), cat("Area"))
    with pytest.raises(TypeError, match="pass one specification or two terms"):
        interaction(SplineCategorical("DrivAge", "Area"), None)


def test_two_terms_on_one_column_are_refused():
    with pytest.raises(ValueError, match="two different columns; both are on 'DrivAge'"):
        interaction(s("DrivAge"), s("DrivAge", k=6))


def test_a_pair_with_no_class_is_refused_as_the_tuple_refuses_it():
    with pytest.raises(TypeError, match="Cannot create interaction between RandomEffect and"):
        interaction(re("broker"), s("DrivAge"))


def test_an_empty_name_is_refused():
    with pytest.raises(ValueError, match="Interaction names must be non-empty strings"):
        interaction(s("DrivAge"), cat("Area"), name="")


def test_two_interactions_with_one_name_say_to_name_one():
    age, area, zone = s("DrivAge"), cat("Area"), cat("Zone")
    clash = interaction(area, zone, name="DrivAge:Area")
    with pytest.raises(ValueError, match=r"give one a name, as in interaction\(a, b, name="):
        normalize_terms([age, area, zone, interaction(age, area), clash])


def test_a_term_declared_twice_is_not_the_one_in_the_list():
    age, area = s("DrivAge"), cat("Area")
    with pytest.raises(ValueError, match="'DrivAge' that is not the one in this list. Pass the"):
        normalize_terms([s("DrivAge"), area, interaction(age, area)])
    with pytest.raises(ValueError, match="Duplicate main term declaration for column 'DrivAge'"):
        normalize_terms([age, s("DrivAge"), area, interaction(age, area)])


def test_a_missing_parent_keeps_its_message():
    age, area = s("DrivAge"), cat("Area")
    with pytest.raises(ValueError, match="requires declared parent 'DrivAge'; declare it in the"):
        normalize_terms([area, interaction(age, area)])


def _copies(terms: list) -> dict[str, list]:
    return {
        "deepcopy": copy.deepcopy(terms),
        "pickle": pickle.loads(pickle.dumps(terms)),
        "one entry at a time": [copy.deepcopy(entry) for entry in terms],
    }


@cache
def _prediction(copied=None):
    a, b = s("x", k=6), cat("g")
    terms = [a, b, interaction(a, b)]
    X, y = _data()
    return SuperGLM(terms=_copies(terms)[copied] if copied else terms).fit(X, y).predict(X)


@pytest.mark.parametrize("copied", ["deepcopy", "pickle", "one entry at a time"])
def test_the_terms_stay_the_ones_in_the_list_through_a_copy(copied):
    assert np.array_equal(_prediction(copied), _prediction())


@pytest.mark.parametrize("wrapper", [SuperGLMRegressor, SuperGLMClassifier])
def test_a_cloned_wrapper_fits_and_predicts(data, wrapper):
    X, y = data
    y = (y > 0).astype(float) if wrapper is SuperGLMClassifier else y
    a, b = s("x", k=6), cat("g")
    estimator = wrapper(terms=[a, b, interaction(a, b)])
    cloned = sklearn.base.clone(estimator)
    restored = pickle.loads(pickle.dumps(sklearn.base.clone(cloned)))
    expected = estimator.fit(X, y).predict(X)
    assert np.array_equal(cloned.fit(X, y).predict(X), expected)
    assert np.array_equal(restored.fit(X, y).predict(X), expected)


# ── A term's below, above and within ──────────────────────────────────────────


def test_a_term_has_the_three_words_a_rule_has():
    age = s("DrivAge")
    assert (age.below(30).lo, age.below(30).hi) == (None, 30)
    assert (age.above(70).lo, age.above(70).hi) == (70, None)
    assert (age.within(25, 40).lo, age.within(25, 40).hi) == (25, 40)
    assert age.below(30).term is age


def test_a_stretch_is_carried_on_the_interaction():
    age, area, power = s("DrivAge"), cat("Area"), s("VehPower")
    spec = interaction(age.below(30), area).spec
    assert type(spec) is SplineCategorical
    assert spec.stretch_text() == "on DrivAge below 30: 1.0 from 30 upward"
    assert interaction(age.above(70), area).spec.stretch_text() == (
        "on DrivAge above 70: 1.0 up to 70"
    )
    assert interaction(area, age.within(25, 40)).spec.stretch_text() == (
        "on DrivAge within 25 to 40: 1.0 outside it"
    )
    both = interaction(power.above(11.5), age.below(30)).spec
    assert both.parent_names == ("VehPower", "DrivAge")
    assert both.stretch_text() == (
        "on VehPower above 11.5: 1.0 up to 11.5; on DrivAge below 30: 1.0 from 30 upward"
    )
    assert interaction(age, area).spec.stretch_text() is None
    assert interaction(age, power).spec.stretch_text() is None


def test_a_stretch_of_an_ordered_term_names_its_levels():
    band, area = _ordered("band"), cat("Area")
    assert interaction(area, band.below("B3")).spec.stretch_text() == (
        "on band below 'B3': 1.0 for every other level"
    )


def test_the_specification_form_carries_the_same_stretch():
    age, area, power = s("DrivAge"), cat("Area"), s("VehPower")
    by_level = SplineCategorical("DrivAge", "Area", stretch=[(None, 30), None])
    assert by_level._stretch == interaction(age.below(30), area).spec._stretch == ((None, 30), None)
    tensor = TensorInteraction("DrivAge", "VehPower", stretch=(None, (11.5, None)))
    assert tensor._stretch == interaction(age, power.above(11.5)).spec._stretch
    declared = normalize_terms([age, area, interaction(by_level)]).interaction_specs
    assert declared["DrivAge:Area"].stretch_text() == "on DrivAge below 30: 1.0 from 30 upward"


def test_the_stretch_survives_every_copy_a_model_makes(data):
    a, b = s("x", k=6), cat("g")
    terms = [a, b, interaction(a.below(0.5), b)]
    expected = "on x below 0.5: 1.0 from 0.5 upward"
    for copied in _copies(terms).values():
        assert copied[2].spec.stretch_text() == expected
    model = SuperGLM(terms=terms)
    assert pickle.loads(pickle.dumps(model))._interaction_specs["x:g"].stretch_text() == expected
    cloned = sklearn.base.clone(SuperGLMRegressor(terms=terms))
    assert normalize_terms(cloned.terms).interaction_specs["x:g"].stretch_text() == expected


@pytest.mark.parametrize(
    "spec", [SplineCategorical("x", "g"), TensorInteraction("x", "z")], ids=["by_level", "tensor"]
)
def test_a_specification_saved_before_stretches_has_none(spec):
    spec.__dict__.pop("_stretch", None)  # what a pickle from an earlier version holds
    assert pickle.loads(pickle.dumps(spec)).stretch_text() is None


def test_two_stretches_of_one_pair_are_not_redundant_but_need_names():
    age, area = s("DrivAge"), cat("Area")
    young = interaction(age.below(30), area)
    old = interaction(age.above(70), area, name="old:Area")
    order = normalize_terms([age, area, young, old]).interaction_order
    assert order == ("DrivAge:Area", "old:Area")
    with pytest.raises(ValueError, match="give one a name"):
        normalize_terms([age, area, young, interaction(age.above(70), area)])
    again = interaction(area, age.below(30.0), name="young:Area")
    with pytest.raises(ValueError, match="same two columns and the same stretch.*declare one"):
        normalize_terms([age, area, young, again])


@pytest.mark.parametrize(
    "declare, kind",
    [
        (
            lambda: cat("Area").below("C"),
            r"cat\('Area'\).below\('C'\) is a stretch of a categorical",
        ),
        (
            lambda: _numeric("x").below(5),
            r"Numeric\(...\)\).below\(5\) is a stretch of a straight-",
        ),
        (lambda: _polynomial("x").above(5), r"\.above\(5\) is a stretch of a polynomial term"),
        (lambda: re("broker").within(1, 2), r"a RandomEffect term, which has no stretch"),
    ],
    ids=["categorical", "numeric", "polynomial", "random_effect"],
)
def test_a_term_with_no_order_or_no_curve_has_no_stretch(declare, kind):
    with pytest.raises(ValueError, match=kind + r".*s\('"):
        declare()


def test_stretch_ends_are_checked_where_they_are_written():
    age = s("DrivAge")
    with pytest.raises(ValueError, match=r"within\(30, 30\) starts and ends at the same point"):
        age.within(30, 30)
    with pytest.raises(ValueError, match=r"s\('DrivAge'\).within\(40, 30\) needs lo < hi; swap"):
        age.within(40, 30)
    with pytest.raises(ValueError, match="must be a finite number or a band label, got inf"):
        age.below(float("inf"))
    with pytest.raises(ValueError, match="a stretch with no end is the whole term"):
        age.below(None)
    with pytest.raises(ValueError, match=r"ends at 'B3', a band label.*give a number"):
        age.below("B3")


def test_a_bare_stretch_in_the_list_says_where_it_goes():
    age, area = s("DrivAge"), cat("Area")
    message = r"s\('DrivAge'\).below\(30\) is a stretch of a term and goes inside interaction"
    with pytest.raises(TypeError, match=message):
        normalize_terms([age.below(30), area])
    with pytest.raises(TypeError, match=r"got one term, s\('DrivAge'\).below\(30\)"):
        interaction(age.below(30))


def test_the_specification_form_checks_its_stretch():
    with pytest.raises(ValueError, match=r"decompose=True\) on a stretch.*pass decompose=False"):
        TensorInteraction("a", "b", decompose=True, stretch=((None, 30), None))
    with pytest.raises(ValueError, match=r"cat\('g'\).within\('A', 'C'\) is a stretch of a categ"):
        SplineCategorical("x", "g", stretch=(None, ("A", "C")))
    for malformed in ((None, 30), ((None, 30),), "below 30", (30, None, None)):
        with pytest.raises(TypeError, match=r"as in stretch=\(\(None, 30\), None\)"):
            SplineCategorical("x", "g", stretch=malformed)
    with pytest.raises(ValueError, match="a stretch with no end is the whole term"):
        TensorInteraction("x", "z", stretch=((None, None), None))
    with pytest.raises(ValueError, match="starts and ends at the same point"):
        TensorInteraction("x", "z", stretch=(None, (30, 30)))


def test_a_declared_specification_is_checked_against_its_parents():
    x, z, g = s("x"), s("z"), cat("g")
    label = interaction(SplineCategorical("x", "g", stretch=((None, "B3"), None)))
    with pytest.raises(ValueError, match=r"Interaction 'x:g': s\('x'\).below\('B3'\) ends at 'B3'"):
        normalize_terms([x, g, label])
    reversed_ends = interaction(TensorInteraction("x", "z", stretch=(None, (0.6, 0.2))))
    with pytest.raises(ValueError, match=r"Interaction 'x:z': s\('z'\).within\(0.6, 0.2\) needs"):
        normalize_terms([x, z, reversed_ends])
    straight = interaction(TensorInteraction("x", "z", stretch=((None, 0.5), None)))
    with pytest.raises(ValueError, match=r"Interaction 'x:z': .*a straight-line term"):
        normalize_terms(["x", z, straight])


_NUMERIC_BANDS = [10, 20, 0, 30, 40]  # the declared order is not the numeric one


def test_an_ordered_terms_ends_are_levels_placed_as_a_rules_are():
    """A band label, a numeric one included, is a position in the declared order.

    ``OrderedCategorical._stretch_end_value`` places a rule's stretch end; a term's
    stretch end goes through it before any comparison, so ``within(20, 0)`` runs from
    the second level to the third and ``within(0, 20)`` is the reversed one.
    """
    from superglm.features._stretch import place_stretch

    spec = OrderedCategorical(order=_NUMERIC_BANDS, basis=Spline(k=5))
    band = term("band", spec)
    assert (band.within(20, 0).lo, band.within(20, 0).hi) == (20, 0)
    rule_ends = (spec._stretch_end_value(20), spec._stretch_end_value(0))
    assert place_stretch("band", spec, 20, 0, what="") == (*rule_ends, True)
    assert place_stretch("band", spec, "20", "0", what="") == (*rule_ends, True)
    assert place_stretch("band", spec, None, 0, what="") == (None, rule_ends[1], True)
    assert place_stretch("x", s("x").spec, 20, 30, what="") == (20.0, 30.0, False)
    with pytest.raises(ValueError, match=r"within\(0, 20\) needs its first level before its"):
        band.within(0, 20)
    with pytest.raises(ValueError, match=r"within\(20, '20'\) starts and ends at one level"):
        band.within(20, "20")
    with pytest.raises(ValueError, match=r"\.below\('B9'\): stretch end 'B9' is not one of the"):
        band.below("B9")


def test_an_ordered_terms_end_is_refused_where_a_rules_end_is():
    from superglm.features.grouping import collapse_levels

    grouping = collapse_levels(BANDS, groups={"B2-B3": ["B2", "B3"]})
    merged = term("band", OrderedCategorical(order=BANDS, basis=Spline(k=5), grouping=grouping))
    assert merged.below("B2-B3").hi == "B2-B3"
    with pytest.raises(ValueError, match="merges into group 'B2-B3'.*at the group label 'B2-B3'"):
        merged.below("B3")
    special = term("band", OrderedCategorical(order=BANDS, basis=Spline(k=5), specials=["B6"]))
    with pytest.raises(ValueError, match="stretch end 'B6' is a special level"):
        special.above("B6")
