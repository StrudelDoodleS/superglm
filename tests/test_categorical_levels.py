"""Bound level universes on Categorical (spec 2026-08-11)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import SuperGLM, cat
from superglm.features.categorical import Categorical
from superglm.features.grouping import collapse_levels


def _build(spec, x, w=None):
    return spec.build(np.asarray(x, dtype=object), sample_weight=w)


@pytest.mark.parametrize("operation", ["score", "transform"])
@pytest.mark.parametrize("n_levels", [64, 256])
def test_categorical_prediction_level_comparisons_grow_linearly(operation, n_levels):
    """Repeated linear searches of the universe make a one-row quote quadratic."""

    class Level:
        comparisons = 0

        def __init__(self, value):
            self.value = value

        def __hash__(self):
            return hash(self.value)

        def __eq__(self, other):
            Level.comparisons += 1
            return isinstance(other, Level) and self.value == other.value

        def __lt__(self, other):
            return self.value < other.value

    levels = [Level(i) for i in range(n_levels)]
    spec = Categorical(base="first", levels=levels)
    spec.build(np.asarray(levels, dtype=object))
    quote = np.asarray([levels[-1]], dtype=object)

    Level.comparisons = 0
    if operation == "score":
        actual = spec.score(quote, np.full(n_levels - 1, 0.75))
        np.testing.assert_array_equal(actual, [0.75])
    else:
        actual = spec.transform(quote)
        expected = np.zeros((1, n_levels - 1))
        expected[0, -1] = 1.0
        np.testing.assert_array_equal(actual, expected)

    # Hashing and one Index lookup may compare a level a few times, but no
    # prediction should rescan the entire universe for every coefficient.
    assert Level.comparisons <= 8 * n_levels


@pytest.mark.parametrize("boolean_levels", [False, True])
@pytest.mark.parametrize("operation", ["score", "transform"])
def test_bool_numeric_lookalikes_are_refused_by_the_error_policy(boolean_levels, operation):
    levels = np.array([False, True]) if boolean_levels else np.array([0, 1])
    lookalikes = np.array([0, 1]) if boolean_levels else np.array([False, True])
    spec = Categorical(base="first", unseen="error")
    spec.build(np.tile(levels, 4))

    with pytest.raises(ValueError, match="unseen categorical levels"):
        if operation == "score":
            spec.score(lookalikes, np.array([0.7]))
        else:
            spec.transform(lookalikes)

    np.testing.assert_array_equal(spec.transform(levels), [[0.0], [1.0]])
    np.testing.assert_array_equal(spec.score(levels, np.array([0.7])), [0.0, 0.7])


@pytest.mark.parametrize("boolean_levels", [False, True])
def test_bool_numeric_lookalikes_take_the_base_on_both_prediction_routes(boolean_levels):
    levels = np.array([False, True]) if boolean_levels else np.array([0, 1])
    lookalikes = np.array([0, 1]) if boolean_levels else np.array([False, True])
    spec = Categorical(base="first", unseen="base")
    spec.build(np.tile(levels, 4))

    with pytest.warns(UserWarning, match="unseen at fit"):
        scored = spec.score(lookalikes, np.array([0.7]))
    with pytest.warns(UserWarning, match="unseen at fit"):
        transformed = spec.transform(lookalikes) @ np.array([0.7])
    np.testing.assert_array_equal(scored, [0.0, 0.0])
    np.testing.assert_array_equal(transformed, [0.0, 0.0])


@pytest.mark.parametrize("boolean_levels", [False, True])
@pytest.mark.parametrize("kind", ["glm", "lss"])
def test_public_prediction_refuses_bool_numeric_lookalikes(boolean_levels, kind):
    from superglm import GaussianLS, SuperLSS, cat

    levels = np.array([False, True]) if boolean_levels else np.array([0, 1])
    lookalikes = np.array([0, 1]) if boolean_levels else np.array([False, True])
    frame = pd.DataFrame({"g": np.tile(levels, 20)})
    y = np.tile([0.8, 1.8, 1.2, 2.2], 10)
    if kind == "glm":
        model = SuperGLM(family="gaussian", selection_penalty=0, features={"g": Categorical()})
    else:
        family = GaussianLS()
        model = SuperLSS(family, family.location(cat("g")), family.scale())
    model.fit(frame, y)

    with pytest.raises(ValueError, match="unseen categorical levels"):
        model.predict(pd.DataFrame({"g": lookalikes}))


def test_a_rejected_bool_lookalike_does_not_warn_about_a_separated_level():
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(60, dtype=bool), np.ones(60, dtype=bool)]
    y = np.r_[rng.binomial(1, 0.4, 60), np.ones(60)]
    model = SuperGLM(
        family="binomial",
        selection_penalty=0,
        features={"g": Categorical(base="first", unseen="base")},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model.fit(pd.DataFrame({"g": labels}), y)
    with pytest.warns(UserWarning, match="no finite estimate"):
        model.predict(pd.DataFrame({"g": [True]}))
    expected = model.predict(pd.DataFrame({"g": [False]}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        actual = model.predict(pd.DataFrame({"g": [1]}))
    np.testing.assert_array_equal(actual, expected)
    messages = [str(item.message) for item in caught]
    assert any("unseen at fit" in message for message in messages)
    assert not any("no finite estimate" in message for message in messages)


class TestDeclaredUniverse:
    def test_declared_unobserved_level_is_known_and_pinned(self):
        spec = Categorical(base="first", levels=["a", "b", "c"])
        with pytest.warns(UserWarning, match=r"pinned to base.*'c'"):
            info = _build(spec, ["a", "b", "a"])
        assert spec._levels == ["a", "b", "c"]
        assert spec._pinned_levels == ["c"]
        assert spec._non_base == ["b"]  # no column for 'c'
        assert info.n_cols == 1

    def test_pinned_level_scores_as_base(self):
        spec = Categorical(base="first", levels=["a", "b", "c"])
        with pytest.warns(UserWarning):
            _build(spec, ["a", "b", "a"])
        eta = spec.score(np.asarray(["a", "c", "b"], dtype=object), np.array([0.7]))
        assert eta == pytest.approx([0.0, 0.0, 0.7])

    def test_fit_data_outside_universe_errors(self):
        spec = Categorical(base="first", levels=["a", "b"])
        with pytest.raises(ValueError, match="outside the declared level universe"):
            _build(spec, ["a", "b", "ROGUE"])

    def test_missing_values_still_error_before_universe_check(self):
        spec = Categorical(base="first", levels=["a", "b"])
        with pytest.raises(ValueError, match="missing values"):
            _build(spec, ["a", None, "b"])

    def test_declared_order_defines_base_first(self):
        spec = Categorical(base="first", levels=["z", "a"])
        _build(spec, ["a", "z"])
        assert spec._base_level == "z"

    def test_no_universe_is_status_quo(self):
        spec = Categorical(base="first")
        info = _build(spec, ["b", "a", "b"])
        assert spec._levels == ["a", "b"]
        assert spec._level_source == "inferred"
        assert info.n_cols == 1

    def test_levels_source_series(self):
        spec = Categorical(base="first", levels=pd.Series(["b", "a", "b"]))
        assert spec._declared_levels == ["a", "b"]
        assert spec._level_source == "declared"

    def test_numeric_levels_source_sorts_numerically(self):
        spec = Categorical(base="first", levels=pd.Series([10, 2, 2]))
        assert spec._declared_levels == [2, 10]

    def test_declared_and_full_frame_sources_agree_on_a_numeric_column(self):
        # The two sources read the SAME column and must land the same universe.
        # `levels=` sorted by `key=str` ("10" < "2") while the binding path
        # factorizes with sort=True (2 < 10), so the universe order -- and with
        # it the level base="first" names -- depended on which one the caller
        # happened to use.
        from superglm import SuperGLM

        column = pd.Series([10, 2, 2, 10, 2])
        declared = Categorical(base="first", levels=column)
        X = pd.DataFrame({"g": column})
        model = SuperGLM(family="poisson", features={"g": Categorical(base="first")})
        model.bind_levels(X)

        bound = dict(model._config.level_bindings)["g"]
        assert list(bound.levels) == declared._declared_levels
        _build(declared, column.to_numpy())
        assert declared._base_level == bound.levels[0]


def test_levels_without_an_order_are_refused_plainly_and_fit_once_declared():
    """Calendar offsets ``MonthEnd``, ``Week`` and ``Day`` compare equal or not, but not
    ``<``, so the inferred universe has no order to read a reference level from.

    The fit says so, naming the column and ``levels=``. Given ``levels=``, through
    ``Categorical`` or ``cat()``, the fit runs: ``y`` is each level's mean ``1, 2, 3``
    plus ``-1, +1``, so every row predicts its level's mean and ``base="first"`` is the
    first declared level.
    """
    levels = [pd.offsets.MonthEnd(1), pd.offsets.Week(1), pd.offsets.Day(2)]
    X = pd.DataFrame({"x": pd.Series(np.repeat(levels, 4), dtype=object)})
    means = np.repeat([1.0, 2.0, 3.0], 4)
    y = means + np.tile([-1.0, 1.0], 6)
    with pytest.raises(
        ValueError,
        match=r"^Feature 'x': The column's levels cannot be put in order .*"
        r"Pass levels=\[\.\.\.\] to cat\(\)",
    ):
        SuperGLM(family="gaussian", features={"x": Categorical()}).fit(X, y)
    for model in (
        SuperGLM(family="gaussian", features={"x": Categorical(base="first", levels=levels)}),
        SuperGLM(family="gaussian", terms=[cat("x", base="first", levels=levels)]),
    ):
        model.fit(X, y)
        np.testing.assert_allclose(model.predict(X), means, rtol=1e-10)
        assert model._specs["x"]._base_level == levels[0]


@pytest.mark.pins_behaviour
def test_a_column_that_cannot_be_factorized_keeps_its_own_error():
    """Pins that the unorderable-levels refusal stays narrow: lists sort, ``[1] < [2]``, but
    cannot be hashed, so no level order would help, and the build raises pandas' own error
    (as before the refusal existed), not the advice to pass ``levels=``.
    """
    x = np.empty(4, dtype=object)
    x[:] = [[2], [1], [2], [1]]
    with pytest.raises(TypeError, match="unhashable type: 'list'"):
        Categorical().build(x)


class TestZeroWeightAndBaseFallback:
    def test_zero_weight_level_is_pinned(self):
        spec = Categorical(base="first", levels=["a", "b", "c"])
        with pytest.warns(UserWarning, match=r"pinned to base.*'c'"):
            _build(spec, ["a", "b", "c"], w=np.array([1.0, 1.0, 0.0]))
        assert spec._pinned_levels == ["c"]

    def test_empty_declared_base_falls_back_deterministically(self):
        spec = Categorical(base="c", levels=["a", "b", "c"])
        with pytest.warns(UserWarning, match=r"falling back|pinned to base") as caught:
            _build(spec, ["a", "b", "b"], w=np.array([1.0, 2.0, 2.0]))
        assert any("falling back" in str(w.message) for w in caught)
        assert spec._base_level == "b"  # most exposed observed
        assert spec._base_fallback == ("c", "b")

    def test_empty_base_fallback_unweighted_first_observed(self):
        spec = Categorical(base="c", levels=["a", "b", "c"])
        with pytest.warns(UserWarning, match=r"falling back|pinned to base") as caught:
            _build(spec, ["b", "a", "b"])
        assert any("falling back" in str(w.message) for w in caught)
        assert spec._base_level == "a"  # first observed in universe order

    def test_most_exposed_ignores_pinned_levels(self):
        spec = Categorical(levels=["a", "b", "c"])
        with pytest.warns(UserWarning):
            _build(spec, ["a", "b"], w=np.array([1.0, 5.0]))
        assert spec._base_level == "b"


class TestReferenceNamedLikeAPolicy:
    """A level named "first" or "most_exposed" that a fit or a binding resolved stays that level."""

    def test_a_build_again_keeps_the_level_it_resolved(self):
        # "first" weighs most, so most_exposed resolves it; it sorts after A.
        spec = Categorical()
        x, w = ["A", "first", "C"], np.array([1.0, 4.0, 1.0])
        _build(spec, x, w=w)
        _build(spec, x, w=w)
        assert spec._base_level == "first"

    @pytest.mark.parametrize("name", ["first", "most_exposed"])
    def test_a_binding_pins_the_level_it_resolved(self, name):
        from superglm.types import LevelBinding

        # A weighs most here and sorts first, so either policy would pick A.
        spec = Categorical()
        spec.apply_level_binding(LevelBinding(levels=None, base=name))
        _build(spec, ["A", name, "C"], w=np.array([4.0, 1.0, 1.0]))
        assert spec._base_level == name


class TestUnseenPolicy:
    def _fitted(self):
        spec = Categorical(base="first", unseen="base")
        _build(spec, ["a", "b", "a"])
        return spec

    def test_unseen_base_routes_to_zero_with_warning(self):
        spec = self._fitted()
        with pytest.warns(UserWarning, match=r"NOVEL.*2 row"):
            eta = spec.score(np.asarray(["a", "NOVEL", "NOVEL"], dtype=object), np.array([0.5]))
        assert eta == pytest.approx([0.0, 0.0, 0.0])

    def test_unseen_base_transform_zero_rows(self):
        spec = self._fitted()
        with pytest.warns(UserWarning):
            T = spec.transform(np.asarray(["b", "NOVEL"], dtype=object))
        assert T.tolist() == [[1.0], [0.0]]

    def test_unseen_error_is_default_and_unchanged(self):
        spec = Categorical(base="first")
        _build(spec, ["a", "b"])
        with pytest.raises(ValueError, match="unseen categorical levels"):
            spec.score(np.asarray(["NOVEL"], dtype=object), np.array([0.5]))

    def test_unseen_base_missing_values_still_error(self):
        spec = self._fitted()
        with pytest.raises(ValueError, match="missing values"):
            spec.score(np.asarray(["a", None], dtype=object), np.array([0.5]))

    def test_invalid_unseen_rejected(self):
        # Any text may name a group, which only the fit can check (spec
        # 2026-10-03 S5); anything else is refused at once.
        with pytest.raises(ValueError, match="unseen"):
            Categorical(unseen=None)
        spec = Categorical(unseen="ignore")
        with pytest.raises(ValueError, match="unseen='ignore'.*no grouping="):
            _build(spec, ["a", "b"])

    def test_unseen_routing_uses_a_supported_pandas_lookup(self):
        # pandas deprecates -- and will eventually reject -- constructing a
        # Categorical with values outside the declared categories, which is the
        # one call the unseen route cannot do without. Pin the lookup, or the
        # feature stops working on a pandas upgrade rather than in a test.
        spec = self._fitted()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spec.score(np.asarray(["a", "NOVEL"], dtype=object), np.array([0.5]))
        assert [
            w for w in caught if issubclass(w.category, DeprecationWarning | FutureWarning)
        ] == []

    def test_wraparound_guard_no_negative_indexing(self):
        # base='b' is the LAST level: a wrapped -1 would grab beta of the
        # last non-base level instead of 0. Assert exact zeros.
        spec = Categorical(base="b", unseen="base")
        _build(spec, ["a", "b", "a"])
        with pytest.warns(UserWarning):
            eta = spec.score(np.asarray(["NOVEL"], dtype=object), np.array([3.14]))
        assert eta == pytest.approx([0.0])


class TestUnseenGroup:
    """``unseen=<group label>``: levels unseen at fit take that group's effect."""

    @staticmethod
    def _grouping():
        return collapse_levels(["a", "b", "c", "d"], groups={"Other": ["c", "d"]})

    def _fitted(self, **kwargs):
        spec = Categorical(base="a", grouping=self._grouping(), unseen="Other", **kwargs)
        _build(spec, ["a", "b", "c", "d", "a"])
        return spec

    def test_a_novel_raw_level_takes_the_group_effect_with_one_warning(self):
        spec = self._fitted()
        assert spec._non_base == ["Other", "b"]
        beta = np.array([0.3, -0.2])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            eta = spec.score(np.asarray(["NEW", "b", "NEW", "c", "a"], dtype=object), beta)
        routed = [w for w in caught if "unseen at fit" in str(w.message)]
        assert len(routed) == 1
        assert "the group 'Other'" in str(routed[0].message)
        assert "['NEW'] over 2 row(s)" in str(routed[0].message)
        other = spec.score(np.asarray(["c"], dtype=object), beta)[0]
        assert eta.tolist() == [0.3, -0.2, 0.3, 0.3, 0.0]
        assert other == 0.3

    def test_transform_puts_a_novel_level_in_the_group_column(self):
        spec = Categorical(base="a", grouping=self._grouping(), unseen="Other")
        _build(spec, ["a", "b", "c", "d"])
        assert spec._non_base == ["Other", "b"]
        with pytest.warns(UserWarning, match=r"group 'Other'.*'NEW'"):
            T = spec.transform(np.asarray(["NEW", "b", "d"], dtype=object))
        assert T.tolist() == [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]

    def test_a_level_whose_group_had_no_rows_is_routed_too(self):
        grouping = collapse_levels(["a", "b", "c", "d", "e"], groups={"Other": ["c", "d"]})
        spec = Categorical(base="a", grouping=grouping, unseen="Other")
        _build(spec, ["a", "b", "c", "d"])
        assert "e" not in spec._levels
        with pytest.warns(UserWarning, match=r"group 'Other'.*'e'"):
            T = spec.transform(np.asarray(["e"], dtype=object))
        assert T.tolist() == [[1.0, 0.0]]

    def test_missing_values_still_error(self):
        spec = self._fitted()
        with pytest.raises(ValueError, match="missing values"):
            spec.score(np.asarray(["a", None], dtype=object), np.array([0.5, 0.1]))

    def test_the_fit_refuses_a_group_label_without_a_grouping(self):
        spec = Categorical(unseen="Other")
        with pytest.raises(ValueError, match=r"unseen='Other' names a group.*no grouping="):
            _build(spec, ["a", "b"])

    def test_the_fit_refuses_a_label_that_is_not_a_group(self):
        spec = Categorical(grouping=self._grouping(), unseen="Rest")
        with pytest.raises(ValueError, match=r"unseen='Rest' is not a group.*'Other'"):
            _build(spec, ["a", "b", "c"])

    def test_the_fit_refuses_a_group_with_no_place_in_the_universe(self):
        spec = Categorical(grouping=self._grouping(), unseen="Other")
        with pytest.raises(ValueError, match=r"unseen='Other'.*no level in this fit"):
            _build(spec, ["a", "b", "a"])

    def test_error_stays_the_default(self):
        spec = Categorical(grouping=self._grouping())
        assert spec.unseen == "error"
        _build(spec, ["a", "b", "c"])
        with pytest.raises(ValueError, match="unseen categorical levels"):
            spec.score(np.asarray(["NEW"], dtype=object), np.zeros(2))

    def test_a_model_routes_next_years_new_level_through_its_interaction_too(self):
        from superglm import SuperGLM
        from superglm.features.spline import Spline

        rng = np.random.default_rng(11)
        n = 300
        X = pd.DataFrame(
            {
                "x": rng.uniform(0.0, 10.0, n),
                "g": np.asarray(rng.choice(["a", "b", "c", "d"], size=n), dtype=object),
            }
        )
        y = rng.poisson(1.0, size=n).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "x": Spline(n_knots=5),
                "g": Categorical(base="a", grouping=self._grouping(), unseen="Other"),
            },
            interactions=[("x", "g")],
        )
        model.fit(X, y)
        Xp = pd.DataFrame({"x": [2.5, 2.5], "g": np.asarray(["NEW", "c"], dtype=object)})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mu = model.predict(Xp)
        assert any("group 'Other'" in str(w.message) for w in caught)
        assert mu[0] == mu[1]
        base = model.predict(pd.DataFrame({"x": [2.5], "g": np.asarray(["a"], dtype=object)}))
        assert mu[0] != base[0]


class TestGroupedDeclared:
    def test_grouping_must_cover_declared_universe(self):
        grouping = collapse_levels(["a", "b"], groups={"grp": ["a", "b"]})
        with pytest.raises(ValueError, match="not covered by the grouping"):
            Categorical(levels=["a", "b", "c"], grouping=grouping)

    def test_grouping_may_not_cover_labels_the_declared_universe_leaves_out(self):
        # A label the grouping maps but levels= leaves out was fitted and scored
        # through its group, though the declaration says it is not a level.
        grouping = collapse_levels(["A", "B", "C", "D"], groups={"Other": ["C", "D"]})
        with pytest.raises(ValueError) as refused:
            Categorical(levels=["A", "B", "C"], grouping=grouping)
        assert str(refused.value) == (
            "grouping= covers labels that levels= leaves out: ['D']. Add them to levels=, "
            "or build the grouping from the declared levels only."
        )

    def test_integer_levels_are_matched_to_the_grouping_by_their_text(self):
        # The grouping keys raw labels as text, so 10 is the grouping's "10".
        declared = [1, 2, 10]
        exact = collapse_levels([1, 2, 10], groups={"Two+": ["2", "10"]})
        assert Categorical(levels=declared, grouping=exact)._declared_levels == declared
        wider = collapse_levels([1, 2, 10, 11], groups={"Two+": ["2", "10", "11"]})
        with pytest.raises(ValueError, match=r"leaves out: \['11'\]\."):
            Categorical(levels=declared, grouping=wider)

    def test_declared_raws_become_the_grouping_image(self):
        # 'd' is declared and absent, so it pins; 'c' is present, so the term
        # keeps an estimable non-base level and the build is identified.
        grouping = collapse_levels(["a", "b", "c", "d"], groups={"grp": ["a", "b"]})
        spec = Categorical(base="first", levels=["a", "b", "c", "d"], grouping=grouping)
        with pytest.warns(UserWarning, match=r"pinned to base.*'d'"):
            _build(spec, ["a", "b", "c"])
        assert spec._levels == ["grp", "c", "d"]  # first-occurrence order of the image
        assert spec._pinned_levels == ["d"]
        assert spec._non_base == ["c"]

    def test_binding_carries_the_raw_universe_not_the_collapsed_one(self):
        # `apply_level_binding` stores `binding.levels` as `_declared_levels`,
        # and `_working_universe` maps every one of those through
        # `original_to_group`. A binding of COLLAPSED labels therefore looks up
        # "South" in a mapping keyed by raw labels -- KeyError for every group
        # label that is not also a raw label, i.e. for every real collapse.
        grouping = collapse_levels(["TX", "FL", "NY"], groups={"South": ["TX", "FL"]})
        spec = Categorical(grouping=grouping)

        binding = spec.resolve_binding(
            np.asarray(["TX", "FL", "NY", "NY"], dtype=object), np.array([1.0, 1.0, 3.0, 3.0])
        )

        assert set(binding.levels) == {"TX", "FL", "NY"}, "the RAW universe"
        assert binding.base == "NY", "the base names a GROUP, the domain `_levels` speaks"
        bound = Categorical(grouping=grouping)
        bound.apply_level_binding(binding)
        _build(bound, ["NY", "TX"])
        assert bound._levels == ["NY", "South"]

    def test_a_bound_grouping_matches_the_unbound_universe_and_base(self):
        # Binding a frame in which every level is present must be a no-op on the
        # design. Ordering the raw universe by raw label alone would order the
        # GROUPS by their alphabetically-first member ("South" ahead of "NY",
        # via "FL"), permuting the columns and moving which level base="first"
        # names -- a silent re-basing caused only by having called bind_levels.
        grouping = collapse_levels(["TX", "FL", "NY"], groups={"South": ["TX", "FL"]})
        values = np.asarray(["TX", "FL", "NY", "NY", "TX"], dtype=object)

        unbound = Categorical(base="first", grouping=grouping)
        _build(unbound, values)

        bound = Categorical(base="first", grouping=grouping)
        bound.apply_level_binding(Categorical(grouping=grouping).resolve_binding(values))
        _build(bound, values)

        assert bound._levels == unbound._levels
        assert bound._base_level == unbound._base_level
        assert bound._non_base == unbound._non_base

    def test_a_novel_raw_label_takes_the_base_under_unseen_base(self):
        # A raw label the grouping does not know is unseen too: unseen='base'
        # rates it at the base level with the one warning, naming the raw label,
        # as scikit-learn's OneHotEncoder(handle_unknown="ignore") encodes an
        # unknown category as all zeros whatever its infrequent grouping.
        grouping = collapse_levels(["a", "b", "c"], groups={"grp": ["a", "b"]})
        spec = Categorical(base="first", unseen="base", grouping=grouping)
        _build(spec, ["a", "b", "c"])
        assert spec._levels == ["c", "grp"] and spec._non_base == ["grp"]
        rows = np.asarray(["ROGUE", "c", "a", "ROGUE"], dtype=object)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            eta = spec.score(rows, np.array([0.5]))
            design = spec.transform(rows)
        routed = [str(w.message) for w in caught if "unseen at fit" in str(w.message)]
        assert routed == 2 * [
            "Routing rows with categorical levels unseen at fit to the base level "
            "(unseen='base'): ['ROGUE'] over 2 row(s). They contribute nothing to the "
            "linear predictor."
        ]
        assert eta.tolist() == [0.0, 0.0, 0.5, 0.0]
        assert design.tolist() == [[0.0], [0.0], [1.0], [0.0]]

    def test_missing_values_still_error_under_a_grouped_unseen_base(self):
        grouping = collapse_levels(["a", "b", "c"], groups={"grp": ["a", "b"]})
        spec = Categorical(base="first", unseen="base", grouping=grouping)
        _build(spec, ["a", "b", "c"])
        with pytest.raises(ValueError, match="missing values"):
            spec.score(np.asarray(["a", None], dtype=object), np.array([0.5]))

    def test_a_grouped_unseen_base_routes_a_novel_raw_label_through_its_interaction(self):
        from superglm import SuperGLM
        from superglm.features.spline import Spline

        rng = np.random.default_rng(5)
        n = 300
        X = pd.DataFrame(
            {
                "x": rng.uniform(0.0, 10.0, n),
                "g": np.asarray(rng.choice(["a", "b", "c"], size=n), dtype=object),
            }
        )
        y = rng.poisson(1.0, size=n).astype(float)
        grouping = collapse_levels(["a", "b", "c"], groups={"grp": ["b", "c"]})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "x": Spline(n_knots=5),
                "g": Categorical(base="a", grouping=grouping, unseen="base"),
            },
            interactions=[("x", "g")],
        )
        model.fit(X, y)
        rows = pd.DataFrame({"x": [2.5, 2.5], "g": np.asarray(["NEW", "a"], dtype=object)})
        with pytest.warns(UserWarning, match=r"base level.*'NEW'"):
            mu = model.predict(rows)
        assert mu[0] == mu[1]


class TestAdoptionHooks:
    def test_adopt_dtype_categories_when_unset(self):
        spec = Categorical(base="first")
        spec.adopt_dtype_categories(["a", "b", "c"])
        assert spec._declared_levels == ["a", "b", "c"]
        assert spec._level_source == "dtype"

    def test_a_category_the_grouping_leaves_out_is_read_as_in_a_text_column(self):
        """A categorical column with an unused category outside its grouping fits and predicts like a string column instead of failing with a KeyError."""
        X = pd.DataFrame({"g": np.tile(["a", "b", "c", "d"], 30)})
        y, named = np.tile([1.0, 2.0, 3.0, 5.0], 30), X.astype("category")
        rows = X["g"] != "a"
        grouping = collapse_levels(["b", "c", "d"], groups={"one": ["c", "d"]})

        def model():
            return SuperGLM(family="poisson", terms=[cat("g", grouping=grouping)])

        text = model().fit(X[rows], y[rows]).predict(X[rows])
        fitted = model().fit(named[rows], y[rows])
        np.testing.assert_array_equal(fitted.predict(named[rows]), text)
        with pytest.raises(ValueError, match=r"unseen categorical levels.*\['a'\]"):
            fitted.predict(named)
        with pytest.raises(ValueError, match=r"'g'.*grouping does not cover: \['a'\]"):
            model().fit(named, y)

    @pytest.mark.parametrize("kind", ["codes", "dates"])
    def test_the_categories_of_a_grouped_column_are_read_as_its_labels(self, kind):
        """Categorical columns of nullable numeric codes or dates match a grouping's labels just like plain columns instead of losing their categories or failing with a KeyError."""
        code = pd.Series(np.tile([0.0, 1.0, 2.0, 3.0, np.nan], 24))
        names, groups = ["1", "2", "3"], {"Other": ["2", "3"]}
        if kind == "dates":
            code = pd.to_datetime(code.map({k: f"2020-0{k + 1}-01" for k in range(4)}))
            names = ["2020-02-01", "2020-03-01", "2020-04-01"]
            groups = {"Other": names[1:]}
        X, y = pd.DataFrame({"g": code}), np.tile([9.0, 1.0, 2.0, 4.0, 3.0], 24)
        named, rows = X.astype("category"), np.arange(120) % 5 != 0
        term = cat("g", grouping=collapse_levels(names, groups=groups), missing="level")

        def fitted(frame):
            model = SuperGLM(family="poisson", terms=[term]).fit(frame[rows], y[rows])
            return model.predict(frame[rows])

        np.testing.assert_array_equal(fitted(named), fitted(X))

    def test_adopt_does_not_override_declared(self):
        spec = Categorical(base="first", levels=["x", "y"])
        spec.adopt_dtype_categories(["a", "b"])
        assert spec._declared_levels == ["x", "y"]
        assert spec._level_source == "declared"

    def test_a_bad_dtype_universe_blames_the_dtype_not_levels(self):
        # The caller never wrote `levels=` here: the universe came off the
        # column's own CategoricalDtype. A message pointing at `levels=` sends
        # them to edit an argument that does not exist in their code.
        spec = Categorical(base="first")
        with pytest.raises(ValueError, match="dtype") as excinfo:
            spec.adopt_dtype_categories(["only"])
        assert "levels=" not in str(excinfo.value)

    def test_apply_level_binding_levels_and_base(self):
        from superglm.types import LevelBinding

        spec = Categorical()  # most_exposed, no universe
        spec.apply_level_binding(LevelBinding(levels=("a", "b"), base="b"))
        assert spec._declared_levels == ["a", "b"]
        assert spec._level_source == "full-frame"
        _build(spec, ["a", "b"], w=np.array([9.0, 1.0]))
        assert spec._base_level == "b"  # pinned wins over fold exposure

    def test_binding_base_ignored_for_explicit_base(self):
        from superglm.types import LevelBinding

        spec = Categorical(base="a", levels=["a", "b"])
        spec.apply_level_binding(LevelBinding(levels=("a", "b"), base="b"))
        _build(spec, ["a", "b"])
        assert spec._base_level == "a"

    def test_resolve_binding_pure(self):
        spec = Categorical()
        binding = spec.resolve_binding(
            np.asarray(["a", "b", "b"], dtype=object), np.array([1.0, 3.0, 3.0])
        )
        assert list(binding.levels) == ["a", "b"] and binding.base == "b"
        assert spec._levels == [] and spec._declared_levels is None  # untouched


class TestEndToEndDtypeUniverse:
    def test_categorical_dtype_column_declares_universe_through_fit(self):
        from superglm import SuperGLM

        rng = np.random.default_rng(0)
        g = pd.Categorical(rng.choice(["a", "b"], size=200), categories=["a", "b", "c"])
        X = pd.DataFrame({"g": g, "x": rng.normal(size=200)})
        y = rng.poisson(1.0, size=200).astype(float)
        model = SuperGLM(family="poisson", features={"g": Categorical(base="first")})
        with pytest.warns(UserWarning, match="pinned to base"):
            model.fit(X, y)
        spec = model._specs["g"]
        assert spec._levels == ["a", "b", "c"]
        assert spec._pinned_levels == ["c"]
        assert spec._level_source == "dtype"
        # predict on a frame containing the declared-but-unfitted level: no error
        Xp = pd.DataFrame(
            {
                "g": pd.Categorical(["c", "a"], categories=["a", "b", "c"]),
                "x": [0.0, 0.0],
            }
        )
        mu = model.predict(Xp)
        assert np.isfinite(mu).all()

    def test_level_bindings_flow_through_config(self):
        from superglm import SuperGLM
        from superglm.types import LevelBinding

        rng = np.random.default_rng(1)
        X = pd.DataFrame({"g": rng.choice(["a", "b"], size=100).astype(object)})
        y = rng.poisson(1.0, size=100).astype(float)
        model = SuperGLM(family="poisson", features={"g": Categorical(base="first")})
        model._config = model._config.with_value(
            level_bindings=(("g", LevelBinding(levels=("a", "b", "z"), base=None)),)
        )
        with pytest.warns(UserWarning, match="pinned to base"):
            model.fit(X, y)
        assert model._specs["g"]._levels == ["a", "b", "z"]
        assert model._specs["g"]._level_source == "full-frame"

    def test_config_pickle_roundtrip_without_bindings(self):
        import pickle

        from superglm import SuperGLM

        model = SuperGLM(family="poisson")
        state = pickle.loads(pickle.dumps(model._config))
        assert state.level_bindings is None


class TestDerivedTerms:
    """Interactions inherit the parent's universe, pins and unseen policy."""

    def _parent(self, x, unseen="error"):
        spec = Categorical(base="first", levels=["a", "b", "c"], unseen=unseen)
        with pytest.warns(UserWarning, match="pinned to base"):
            _build(spec, x)
        return spec

    def _spline_by_cat_model(self, unseen="error"):
        from superglm import SuperGLM
        from superglm.features.spline import Spline

        rng = np.random.default_rng(3)
        n = 240
        X = pd.DataFrame(
            {
                "x": rng.uniform(0.0, 10.0, n),
                "g": np.asarray(rng.choice(["a", "b"], size=n), dtype=object),
            }
        )
        y = rng.poisson(1.0, size=n).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "x": Spline(n_knots=5),
                "g": Categorical(base="first", levels=["a", "b", "c"], unseen=unseen),
            },
            interactions=[("x", "g")],
        )
        with pytest.warns(UserWarning, match="pinned to base"):
            model.fit(X, y)
        return model

    def test_spline_categorical_inherits_universe_and_pins(self):
        model = self._spline_by_cat_model()
        ispec = model._interaction_specs["x:g"]
        assert ispec._non_base == ["b"]  # no block for the pinned 'c'
        assert ispec._cat_levels == ["a", "b", "c"]
        assert ispec._cat_unseen == "error"

    def test_pinned_level_predicts_as_base_through_the_interaction(self):
        model = self._spline_by_cat_model()
        Xp = pd.DataFrame({"x": [2.5, 2.5], "g": np.asarray(["c", "a"], dtype=object)})
        mu = model.predict(Xp)
        assert np.isfinite(mu).all()
        assert mu[0] == pytest.approx(mu[1])

    def test_pinned_level_contributes_zero_to_the_interaction(self):
        ispec = self._spline_by_cat_model()._interaction_specs["x:g"]
        x_num = np.array([1.0, 5.0])
        x_cat = np.asarray(["c", "c"], dtype=object)
        blocks = ispec.transform(x_num, x_cat)
        assert np.count_nonzero(blocks) == 0
        eta = ispec.score(x_num, x_cat, np.ones(blocks.shape[1]))
        assert eta == pytest.approx([0.0, 0.0])

    def test_unseen_base_routes_novel_levels_through_the_interaction(self):
        model = self._spline_by_cat_model(unseen="base")
        Xp = pd.DataFrame({"x": [2.5, 2.5], "g": np.asarray(["NOVEL", "a"], dtype=object)})
        with pytest.warns(UserWarning, match="NOVEL"):
            mu = model.predict(Xp)
        assert mu[0] == pytest.approx(mu[1])

    def test_unseen_error_still_raises_through_the_interaction(self):
        ispec = self._spline_by_cat_model()._interaction_specs["x:g"]
        with pytest.raises(ValueError, match="unseen categorical levels"):
            ispec.score(np.array([2.5]), np.asarray(["NOVEL"], dtype=object), np.zeros(1))

    def test_numeric_categorical_accepts_pins_and_routes_novel(self):
        from superglm.features.interaction import NumericCategorical
        from superglm.features.numeric import Numeric

        x_cat = np.asarray(["a", "b"] * 6, dtype=object)
        x_num = np.arange(12, dtype=float)
        num = Numeric()
        num.build(x_num)
        nc = NumericCategorical("v", "g")
        nc.build(x_num, x_cat, {"v": num, "g": self._parent(x_cat, unseen="base")})

        assert nc.transform(np.array([1.0]), np.asarray(["c"], dtype=object)).tolist() == [[0.0]]
        with pytest.warns(UserWarning, match="NOVEL"):
            eta = nc.score(np.array([1.0]), np.asarray(["NOVEL"], dtype=object), np.array([2.0]))
        assert eta == pytest.approx([0.0])

    def test_polynomial_categorical_accepts_pinned_levels(self):
        from superglm.features.interaction import PolynomialCategorical
        from superglm.features.polynomial import Polynomial

        x_cat = np.asarray(["a", "b"] * 6, dtype=object)
        x_poly = np.linspace(0.0, 1.0, 12)
        poly = Polynomial(degree=2)
        poly.build(x_poly)
        pc = PolynomialCategorical("p", "g")
        pc.build(x_poly, x_cat, {"p": poly, "g": self._parent(x_cat)})

        blocks = pc.transform(np.array([0.4]), np.asarray(["c"], dtype=object))
        assert np.count_nonzero(blocks) == 0

    def test_categorical_interaction_accepts_pins_and_routes_novel(self):
        from superglm.features.interaction import CategoricalInteraction

        left_x = np.asarray(["a", "b"] * 6, dtype=object)
        right_x = np.asarray(["X", "Y"] * 6, dtype=object)
        right = Categorical(base="first")
        _build(right, right_x)
        ci = CategoricalInteraction("g", "h")
        ci.build(left_x, right_x, {"g": self._parent(left_x, unseen="base"), "h": right})

        eta = ci.score(
            np.asarray(["c"], dtype=object), np.asarray(["Y"], dtype=object), np.array([1.5])
        )
        assert eta == pytest.approx([0.0])
        with pytest.warns(UserWarning, match="NOVEL"):
            eta = ci.score(
                np.asarray(["NOVEL"], dtype=object),
                np.asarray(["Y"], dtype=object),
                np.array([1.5]),
            )
        assert eta == pytest.approx([0.0])

    def test_screening_codes_accept_declared_but_pinned_levels(self):
        from superglm.model.screening_ops import _categorical_codes

        spec = self._parent(["a", "b", "a"])
        codes, n_levels = _categorical_codes(spec, np.asarray(["c", "a"], dtype=object))
        assert n_levels == 3
        assert codes.tolist() == [2, 0]

    def test_screening_guard_names_the_declared_universe(self, monkeypatch):
        # The guard is defensive: label resolution rejects out-of-universe data
        # first. Disable that to reach the branch and pin what it says.
        from superglm.model import screening_ops

        monkeypatch.setattr(
            screening_ops,
            "_resolve_categorical_labels",
            lambda x, grouping, **kwargs: np.asarray(x),
        )
        spec = self._parent(["a", "b", "a"])
        with pytest.raises(ValueError, match="declared level universe"):
            screening_ops._categorical_codes(spec, np.asarray(["a", "ROGUE"], dtype=object))


class TestEquivalenceControl:
    """Declared, dtype-carried and inferred universes agree (spec §6.11).

    Every level of the frame is observed, so the universe machinery has
    nothing to add: the three sources must resolve one universe, build one
    design, and land one fit. This is the control on the already-correct
    path, not a test of the new behaviour.
    """

    LEVELS = ["a", "b", "c"]
    PROBE = np.asarray(["a", "b", "c", "c", "b", "a"], dtype=object)

    def _data(self, n=300, seed=17):
        rng = np.random.default_rng(seed)
        g = np.asarray(rng.choice(self.LEVELS, size=n), dtype=object)
        assert sorted(set(g), key=str) == self.LEVELS  # a pin would void the control
        X = pd.DataFrame({"g": g, "x": rng.normal(size=n)})
        return X, rng.poisson(1.0, size=n).astype(float)

    def _fit(self, X, y, spec):
        from superglm import SuperGLM
        from superglm.features.numeric import Numeric

        model = SuperGLM(family="poisson", features={"g": spec, "x": Numeric()})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            model.fit(X, y)
        assert not [
            w
            for w in caught
            if "pinned to base" in str(w.message) or "falling back to" in str(w.message)
        ]
        return model

    def _fits(self):
        """One frame per source; the dtype frame only re-types the column."""
        X, y = self._data()
        Xd = X.assign(g=pd.Categorical(X["g"], categories=self.LEVELS))
        return {
            "declared": (self._fit(X, y, Categorical(base="first", levels=self.LEVELS)), X),
            "dtype": (self._fit(Xd, y, Categorical(base="first")), Xd),
            "inferred": (self._fit(X, y, Categorical(base="first")), X),
        }

    def test_all_sources_resolve_one_universe(self):
        for source, (model, _) in self._fits().items():
            spec = model._specs["g"]
            assert spec._levels == self.LEVELS
            assert spec._non_base == ["b", "c"]
            assert spec._base_level == "a"
            assert spec._pinned_levels == []
            assert spec._base_fallback is None
            assert spec._level_source == source

    def test_designs_are_byte_equal(self):
        designs = {
            source: model._specs["g"].transform(self.PROBE).tobytes()
            for source, (model, _) in self._fits().items()
        }
        for source in ("dtype", "inferred"):
            assert designs[source] == designs["declared"], source

    def test_fitted_coefficients_are_identical(self):
        results = {s: m.result for s, (m, _) in self._fits().items()}
        declared = results["declared"]
        for source in ("dtype", "inferred"):
            assert results[source].beta.tobytes() == declared.beta.tobytes(), source
            assert results[source].intercept == declared.intercept, source

    def test_predictions_are_identical(self):
        preds = {s: m.predict(X).tobytes() for s, (m, X) in self._fits().items()}
        for source in ("dtype", "inferred"):
            assert preds[source] == preds["declared"], source

    def test_reported_relativities_are_identical(self):
        rels = {s: m.relativities()["g"] for s, (m, _) in self._fits().items()}
        for source in ("dtype", "inferred"):
            pd.testing.assert_frame_equal(rels[source], rels["declared"])


class TestReconstruct:
    def test_reconstruct_reports_pins_and_source(self):
        spec = Categorical(base="first", levels=["a", "b", "c"])
        with pytest.warns(UserWarning):
            _build(spec, ["a", "b", "a"])
        rec = spec.reconstruct(np.array([0.7]))
        assert rec["pinned_levels"] == ["c"]
        assert rec["level_source"] == "declared"
        assert rec["base_fallback"] is None
        assert rec["relativities"]["c"] == pytest.approx(1.0)
        assert rec["log_relativities"]["c"] == pytest.approx(0.0)


class TestIdentifiability:
    """A universe whose every non-base level is empty cannot be fitted."""

    def test_no_estimable_non_base_level_is_named(self):
        # `_non_base` comes out empty, so the term emits a zero-column block.
        # Before the guard that reached the design matrix, where the failure
        # surfaces (if at all) as a shape or rank complaint naming neither the
        # term nor the reason.
        spec = Categorical(base="first", levels=["a", "b"])
        with pytest.warns(UserWarning, match="pinned to base"):
            with pytest.raises(ValueError, match="no estimable non-base level"):
                _build(spec, ["a", "a", "a"])

    def test_the_message_names_the_base_and_the_universe(self):
        spec = Categorical(base="first", levels=["a", "b", "c"])
        with pytest.warns(UserWarning), pytest.raises(ValueError) as excinfo:
            _build(spec, ["a", "a"])
        message = str(excinfo.value)
        assert "'a'" in message  # the base that survived
        assert "['a', 'b', 'c']" in message  # the universe that did not

    def test_one_observed_non_base_level_is_enough(self):
        spec = Categorical(base="first", levels=["a", "b", "c"])
        with pytest.warns(UserWarning, match="pinned to base"):
            info = _build(spec, ["a", "b"])
        assert info.n_cols == 1


class TestPinnedLevelInference:
    """A pinned level reports at base with a blank standard error, not a crash."""

    def _model(self):
        from superglm import SuperGLM

        rng = np.random.default_rng(20260811)
        g = np.asarray(rng.choice(["a", "b"], size=240), dtype=object)
        X = pd.DataFrame({"g": g})
        y = rng.poisson(1.0, size=len(X)).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"g": Categorical(base="first", levels=["a", "b", "ghost"])},
        )
        with pytest.warns(UserWarning, match="pinned to base"):
            model.fit(X, y)
        return model

    def test_term_inference_covers_the_pinned_level(self):
        # `feature_se_from_cov` used to locate each level's SE with
        # `_non_base.index(lev)`, and `_non_base` is exactly the list a pinned
        # level is missing from -- so asking a fitted model for its own standard
        # errors raised ValueError('ghost' is not in list).
        ti = self._model().term_inference("g")

        assert ti.levels == ["a", "b", "ghost"]
        se = np.asarray(ti.se_log_relativity, dtype=np.float64)
        assert se.shape == (3,)
        # No training rows determine the pinned level, so its standard error is NaN
        # rather than 0.0 (the base level's) or a neighbour's.
        assert se[0] == 0.0 and np.isnan(se[2])
        assert se[1] > 0.0
        assert ti.log_relativity[2] == pytest.approx(0.0)

    def test_relativities_with_se_covers_the_pinned_level(self):
        table = self._model().relativities(with_se=True)["g"]

        assert list(table["level"]) == ["a", "b", "ghost"]
        assert np.isnan(table.loc[table["level"] == "ghost", "se_log_relativity"].iloc[0])
        assert float(table.loc[table["level"] == "ghost", "relativity"].iloc[0]) == pytest.approx(
            1.0
        )


class TestLegacyPickleState:
    """Specs restored from a pre-universe pickle read class-level defaults."""

    NEW_ATTRS = (
        "unseen",
        "_declared_levels",
        "_level_source",
        "_pinned_levels",
        "_base_fallback",
        "_pinned_base",
    )

    def _legacy(self):
        """A fitted model whose spec has lost every attribute `__init__` added.

        Unpickling restores an instance `__dict__` and never calls `__init__`,
        so a spec pickled before the level-universe state existed carries none
        of these names. Deleting them from a live fitted spec reproduces that
        object exactly, without committing a binary fixture that would have to
        be regenerated whenever anything else on the class moves.
        """
        from superglm import SuperGLM

        rng = np.random.default_rng(20260811)
        g = np.asarray(rng.choice(["a", "b", "c"], size=210), dtype=object)
        X = pd.DataFrame({"g": g, "x": rng.normal(size=len(g))})
        y = rng.poisson(1.0, size=len(g)).astype(float)
        model = SuperGLM(family="poisson", features={"g": Categorical(base="first")})
        model.fit(X, y)
        spec = model._specs["g"]
        for attr in self.NEW_ATTRS:
            spec.__dict__.pop(attr, None)
        assert not [a for a in self.NEW_ATTRS if a in spec.__dict__]
        return model, X

    def test_every_new_attribute_reads_the_pre_feature_behaviour(self):
        spec = self._legacy()[0]._specs["g"]

        assert spec.unseen == "error"
        assert spec._declared_levels is None
        assert spec._level_source == "inferred"
        assert list(spec._pinned_levels) == []
        assert spec._base_fallback is None
        assert spec._pinned_base is None

    def test_the_defaults_are_immutable_and_class_level(self):
        # A mutable class default is shared by every instance that never assigns
        # its own, so one legacy spec's in-place mutation would silently become
        # every other spec's state. Immutability is what makes that impossible.
        for attr in self.NEW_ATTRS:
            assert attr in vars(Categorical), attr
            assert not isinstance(getattr(Categorical, attr), list | dict | set), attr

    def test_predict_reconstruct_and_summary_all_work(self):
        model, X = self._legacy()

        assert np.isfinite(model.predict(X)).all()
        rec = model.reconstruct_feature("g")
        assert list(rec["pinned_levels"]) == []
        assert rec["level_source"] == "inferred"
        assert rec["base_fallback"] is None
        record = model.summary()["level_universes"]["g"]
        assert record["levels"] == ["a", "b", "c"]
        assert record["pinned_levels"] == []
        assert record["base_level"] == "a"

    def test_unseen_defaults_to_error_at_predict(self):
        model, X = self._legacy()
        novel = X.assign(g=np.asarray(["ROGUE"] * len(X), dtype=object))

        with pytest.raises(ValueError, match="unseen categorical levels"):
            model.predict(novel)

    def test_a_legacy_spec_can_be_rebuilt(self):
        # The class defaults have to work as build INPUT too, not only as
        # reporting output: refitting a restored model is the ordinary reason to
        # unpickle one.
        model, X = self._legacy()
        spec = model._specs["g"]

        spec.build(X["g"].to_numpy())

        assert spec._levels == ["a", "b", "c"]
        assert spec._pinned_levels == []
        assert Categorical._pinned_levels == (), "the class default was mutated"


class TestBindLevels:
    """`bind_levels` binds the universe from the outermost frame (spec §9)."""

    def _outer_frame(self, n=150, seed=7):
        rng = np.random.default_rng(seed)
        g = rng.choice(["a", "b"], size=n).astype(object)
        g[-1] = "holdout_only"
        X = pd.DataFrame({"g": g, "x": rng.normal(size=n)})
        y = rng.poisson(1.1, size=n).astype(float)
        return X, y

    def test_bind_then_manual_holdout(self):
        from superglm import SuperGLM

        X, y = self._outer_frame()
        model = SuperGLM(family="poisson", features={"g": Categorical(base="first")}).bind_levels(X)
        Xtr, ytr, Xho = X.iloc[:-1], y[:-1], X.iloc[[-1]]
        with pytest.warns(UserWarning, match="pinned to base"):
            model.fit(Xtr, ytr)
        assert model._specs["g"]._levels == ["a", "b", "holdout_only"]
        assert model._specs["g"]._level_source == "full-frame"
        assert np.isfinite(model.predict(Xho)).all()

    def test_returns_self_for_chaining(self):
        from superglm import SuperGLM

        X, _ = self._outer_frame()
        model = SuperGLM(family="poisson", features={"g": Categorical()})
        assert model.bind_levels(X) is model

    def test_declared_universe_violation_fails_at_bind_time(self):
        from superglm import SuperGLM

        X, _ = self._outer_frame()  # contains 'holdout_only'
        model = SuperGLM(family="poisson", features={"g": Categorical(levels=["a", "b"])})
        with pytest.raises(ValueError, match="outside the declared level universe"):
            model.bind_levels(X)

    def test_most_exposed_base_pinned_from_outer_frame(self):
        from superglm import SuperGLM

        rng = np.random.default_rng(11)
        g = np.array(["a"] * 40 + ["b"] * 60, dtype=object)
        X = pd.DataFrame({"g": g})
        y = rng.poisson(1.0, size=100).astype(float)
        w = np.ones(100)
        model = SuperGLM(family="poisson", features={"g": Categorical()})
        model.bind_levels(X, sample_weight=w)  # outer winner: 'b'
        # training slice where 'a' dominates: outer pin must still win
        sl = np.r_[0:40, 40:50]
        model.fit(X.iloc[sl], y[sl], sample_weight=w[sl])
        assert model._specs["g"]._base_level == "b"

    def test_rebind_replaces(self):
        from superglm import SuperGLM

        X1 = pd.DataFrame({"g": np.array(["a", "b"], dtype=object)})
        X2 = pd.DataFrame({"g": np.array(["a", "b", "c"], dtype=object)})
        model = SuperGLM(family="poisson", features={"g": Categorical()})
        model.bind_levels(X1).bind_levels(X2)
        bound = dict(model._config.level_bindings)
        assert set(bound["g"].levels) == {"a", "b", "c"}

    def test_features_none_auto_detect_path(self):
        from superglm import SuperGLM

        X, y = self._outer_frame()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            model = SuperGLM(family="poisson", splines=[])  # features=None auto-detect
        model.bind_levels(X)
        with pytest.warns(UserWarning, match="pinned to base"):
            model.fit(X.iloc[:-1], y[:-1])
        assert np.isfinite(model.predict(X.iloc[[-1]])).all()

    def test_cross_validate_respects_existing_bindings(self):
        from sklearn.model_selection import KFold

        from superglm import SuperGLM, cross_validate

        X, y = self._outer_frame()
        model = SuperGLM(family="poisson", features={"g": Categorical(base="first")}).bind_levels(X)
        # CV only sees the slice WITHOUT the holdout level; universe must
        # still be the full-frame one on every fold estimator
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = cross_validate(
                model,
                X.iloc[:-1],
                y[:-1],
                cv=KFold(n_splits=3, shuffle=True, random_state=0),
                return_estimators=True,
                error_score="raise",
            )
        for est in res.estimators:
            assert "holdout_only" in est._specs["g"]._levels

    def test_missing_feature_column_errors(self):
        from superglm import SuperGLM

        model = SuperGLM(family="poisson", features={"g": Categorical()})
        with pytest.raises(ValueError, match="missing required columns"):
            model.bind_levels(pd.DataFrame({"other": [1.0, 2.0]}))

    def _weighted_model(self):
        from superglm import SuperGLM

        X = pd.DataFrame({"g": np.array(["a"] * 6 + ["b"] * 6, dtype=object)})
        return SuperGLM(family="poisson", features={"g": Categorical()}), X

    @pytest.mark.parametrize(
        "weight, match",
        [
            (np.ones(11), "length 11"),
            (np.ones((12, 1)), "one-dimensional"),
            (np.r_[np.ones(11), -1.0], "nonnegative"),
            (np.r_[np.ones(11), np.nan], "finite"),
            (np.r_[np.ones(11), np.inf], "finite"),
        ],
    )
    def test_bad_binding_weight_is_refused(self, weight, match):
        # The weight decides the pinned base and which levels count as empty,
        # and both outlive the call. Unvalidated, a ragged weight dies inside a
        # bincount with no mention of sample_weight, and a negative one does not
        # raise at all -- it silently moves the reference level for every later
        # fit.
        model, X = self._weighted_model()
        with pytest.raises(ValueError, match=match):
            model.bind_levels(X, sample_weight=weight)
        assert model._config.level_bindings is None, "a refused bind must store nothing"

    def test_a_valid_weight_still_binds(self):
        model, X = self._weighted_model()
        weight = np.r_[np.ones(6), np.full(6, 3.0)]

        model.bind_levels(X, sample_weight=weight)

        assert dict(model._config.level_bindings)["g"].base == "b"


class TestGroupedBindingEndToEnd:
    """A grouped spec survives full-frame binding and every CV fold (§3.6)."""

    def _frame(self, n=240, seed=3):
        rng = np.random.default_rng(seed)
        g = np.asarray(rng.choice(["TX", "FL", "NY"], size=n), dtype=object)
        g[0] = "RARE"  # one raw level most folds never train on
        X = pd.DataFrame({"g": g, "x": rng.normal(size=n)})
        y = rng.poisson(1.0, size=n).astype(float)
        y[0] = 1.0  # keep the singleton cell finite; this fixture tests binding
        return X, y

    def _model(self, X):
        from superglm import SuperGLM

        grouping = collapse_levels(X["g"], groups={"South": ["TX", "FL"]})
        return SuperGLM(
            family="poisson",
            features={"g": Categorical(base="first", grouping=grouping)},
        )

    def test_bind_levels_then_fit(self):
        X, y = self._frame()
        model = self._model(X).bind_levels(X)

        model.fit(X, y)

        spec = model._specs["g"]
        assert spec._levels == ["NY", "RARE", "South"]
        assert spec._level_source == "full-frame"
        assert spec._pinned_levels == []

    def test_bind_levels_names_a_column_of_lists_as_the_fit_does(self):
        """Passing a column of lists to ``bind_levels`` would raise a raw unhashable-type error without naming the column."""
        X = pd.DataFrame({"g": ["a", "b", ["x"]] * 20})
        model = SuperGLM(family="poisson", features={"g": Categorical()})
        for refused in (lambda: model.bind_levels(X), lambda: model.fit(X, np.ones(60))):
            with pytest.raises(ValueError, match="X column 'g' must contain only scalar values"):
                refused()

    def test_every_fold_completes_and_shares_the_universe(self):
        from sklearn.model_selection import KFold

        from superglm import cross_validate

        X, y = self._frame()
        model = self._model(X).bind_levels(X)

        with warnings.catch_warnings():
            # Folds without the rare raw level pin it, and say so.
            warnings.simplefilter("ignore", UserWarning)
            res = cross_validate(
                model,
                X,
                y,
                cv=KFold(n_splits=4, shuffle=True, random_state=0),
                return_estimators=True,
                error_score="raise",  # the KeyError must not be swallowed
            )

        assert len(res.estimators) == 4
        for est in res.estimators:
            assert est._specs["g"]._levels == ["NY", "RARE", "South"]

    def test_cross_validate_binds_the_universe_without_bind_levels(self):
        # The CV pre-pass runs the same resolution on its own input, so the
        # grouped KeyError reaches folds that never called `bind_levels`.
        from sklearn.model_selection import KFold

        from superglm import cross_validate

        X, y = self._frame()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = cross_validate(
                self._model(X),
                X,
                y,
                cv=KFold(n_splits=4, shuffle=True, random_state=0),
                return_estimators=True,
                error_score="raise",
            )

        for est in res.estimators:
            assert est._specs["g"]._levels == ["NY", "RARE", "South"]
