"""``SuperGLM(terms=[...])``: the list form of ``features=`` and ``interactions=``."""

import functools
import inspect
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

import superglm.model.base as model_base
from superglm import (
    Categorical,
    CategoricalInteraction,
    FactorSmooth,
    Numeric,
    NumericCategorical,
    NumericInteraction,
    Polynomial,
    PolynomialCategorical,
    PolynomialInteraction,
    RandomEffect,
    Spline,
    SplineNumeric,
    Structure,
    SuperGLM,
    TensorInteraction,
    cat,
    cross_validate,
    interaction,
    re,
    s,
    ti,
)
from superglm.editor import EditorSession
from superglm.features.interaction import SplineCategorical
from superglm.terms import NormalizedTerms
from superglm.types import GroupInfo


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20261019)
    n = 240
    X = pd.DataFrame(
        {
            "x": rng.uniform(size=n),
            "z": rng.uniform(size=n),
            "g": rng.choice(["a", "b", "c"], n),
            "b": rng.choice([f"b{i}" for i in range(8)], n),
        }
    )
    eta = 0.3 * np.sin(3.0 * X["x"]) + 0.2 * X["z"] + 0.2 * (X["g"] == "a")
    return X, rng.poisson(np.exp(eta)).astype(float)


def _pair(method: str, discrete: bool) -> tuple[SuperGLM, SuperGLM]:
    """The same model declared as a features dict and as a terms list."""
    features = {"x": Spline(k=6), "z": Spline(k=6), "g": Categorical()}
    terms = [s("x", k=6), s("z", k=6), cat("g")]
    if method == "fit_reml":  # a random effect is fitted only by fit_reml
        features["b"] = RandomEffect()
        terms.append(re("b"))
    options = {"discrete": discrete, "selection_penalty": 0.0}
    as_dict = SuperGLM(features=features, interactions=[("x", "z")], **options)
    as_list = SuperGLM(terms=[*terms, ti("x", "z")], **options)
    return as_dict, as_list


def _assert_same_fit(left: SuperGLM, right: SuperGLM, X: pd.DataFrame, *, reml: bool) -> None:
    assert repr(left) == repr(right)
    assert [g.name for g in left._groups] == [g.name for g in right._groups]
    assert np.array_equal(left.result.beta, right.result.beta)
    assert left.result.intercept == right.result.intercept
    assert left.result.deviance == right.result.deviance
    assert np.array_equal(left.predict(X), right.predict(X))
    if reml:
        assert left.reml_diagnostics()["lambdas"] == right.reml_diagnostics()["lambdas"]


def _fitted_pairs(build, data):
    @functools.cache
    def pair(method="fit", discrete=False):
        models = build(method, discrete)
        assert repr(models[0]) == repr(models[1])
        for model in models:
            getattr(model, method)(*data)
        return models

    return pair


@pytest.fixture(scope="module")
def fitted_pair(data):
    return _fitted_pairs(_pair, data)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_terms_list_fits_bit_identically_to_the_features_dict(data, fitted_pair, method, discrete):
    X, _ = data
    as_dict, as_list = fitted_pair(method, discrete)
    _assert_same_fit(as_dict, as_list, X, reml=method == "fit_reml")


@pytest.mark.parametrize(
    ("spec", "main"),
    [
        (TensorInteraction("x", "z", n_knots=(3, 3)), {"x": Spline(k=6), "z": Spline(k=6)}),
        (SplineCategorical("x", "g"), {"x": Spline(k=6), "g": Categorical()}),
        (
            SplineCategorical("x", "g", stretch=((None, 0.4), None)),
            {"x": Spline(k=6), "g": Categorical()},
        ),
        (SplineNumeric("x", "z"), {"x": Spline(k=6), "z": Numeric()}),
        (PolynomialCategorical("x", "g"), {"x": Polynomial(2), "g": Categorical()}),
        (PolynomialInteraction("x", "z"), {"x": Polynomial(2), "z": Polynomial(2)}),
        (NumericCategorical("x", "g"), {"x": Numeric(), "g": Categorical()}),
        (NumericInteraction("x", "z"), {"x": Numeric(), "z": Numeric()}),
        (CategoricalInteraction("g", "b"), {"g": Categorical(), "b": Categorical()}),
    ],
    ids=lambda value: type(value).__name__ if hasattr(value, "parent_names") else "",
)
def test_a_specification_fits_through_interactions_as_through_terms(data, spec, main):
    """Exported interaction specs in ``interactions=`` match ``terms=[..., interaction(spec)]``.

    If this fails, passing an explicit interaction class in ``interactions=`` raises ``TypeError``
    or differs from ``terms=`` in fitted values or ``to_python()`` output.
    """
    X, y = data
    as_dict = SuperGLM(features=main, interactions=[spec], selection_penalty=0.0).fit(X, y)
    as_list = SuperGLM(terms=[main, interaction(spec)], selection_penalty=0.0).fit(X, y)
    _assert_same_fit(as_dict, as_list, X, reml=False)
    assert as_dict.to_python() == as_list.to_python()
    assert as_dict._interaction_order == [":".join(spec.parent_names)]


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_a_specification_beside_splines_meets_its_parents_at_the_fit(data):
    """Explicit specs beside ``splines=`` validate against auto-detected parents at fit time.

    If this fails, an interaction spec paired with ``splines=`` either fails before fit or skips
    duplicate-interaction checks once parents are resolved.
    """
    X, y = data[0][["x", "z"]], data[1]
    tensor = TensorInteraction("x", "z", n_knots=(3, 3))
    detected = SuperGLM(splines=["x", "z"], n_knots=4, interactions=[tensor]).fit(X, y)
    knots = {name: Spline(kind="ps", n_knots=4) for name in ("x", "z")}
    declared = SuperGLM(features=knots, interactions=[tensor]).fit(X, y)
    assert np.array_equal(detected.result.beta, declared.result.beta)
    twice = SuperGLM(splines=["x", "z"], interactions=[tensor, TensorInteraction("z", "x")])
    with pytest.raises(ValueError, match="over the same two columns"):
        twice.fit(X, y)


@pytest.mark.parametrize(
    ("interactions", "error", "words"),
    [
        (
            [TensorInteraction("x", "w")],
            ValueError,
            "requires declared parent 'w'; declare it in the same set of terms.*in features= when using interactions=",
        ),
        (
            [TensorInteraction("x", "z"), TensorInteraction("z", "x")],
            ValueError,
            "both TensorInteraction over the same two columns",
        ),
        ([("z", "x"), TensorInteraction("x", "z")], ValueError, "added: z:x.*declare one$"),
        (
            [TensorInteraction("x", "z", n_knots=n) for n in ((3, 3), (6, 6))],
            ValueError,
            "added: x:z.*declare one$",
        ),
        (
            [("x", "g"), SplineCategorical("x", "g", stretch=((0.7, None), None))],
            ValueError,
            "added: x:g.*in terms=",
        ),
        (
            [
                SplineCategorical("x", "g", stretch=((None, 0.3), None)),
                SplineCategorical("x", "g", stretch=((0.7, None), None)),
            ],
            ValueError,
            r"already added: x:g.*in terms=.*interaction\(spec, name=",
        ),
        ([ti("x", "z")], TypeError, r"go in terms=.*TensorInteraction\('x', \.\.\.\)"),
        (["x:z"], TypeError, r"TensorInteraction\('x', 'z'\).*parent_names.*got 'x:z'"),
    ],
    ids=[
        "no_parent",
        "reversed",
        "pair_beside_it",
        "two_knot_settings",
        "pair_beside_a_stretch",
        "two_stretches",
        "bound",
        "text",
    ],
)
def test_an_interactions_entry_that_cannot_stand_says_what_to_type(interactions, error, words):
    """Invalid or colliding ``interactions=`` entries raise an error naming what to write instead.

    If this fails, a misdeclared interaction either goes through or gives wrong advice
    (such as pointing to ``terms=`` when only one entry is valid).
    """
    features = {"x": Spline(), "z": Spline(), "g": Categorical()}
    with pytest.raises(error, match=words):
        SuperGLM(features=features, interactions=interactions)


class _Ratio:
    """Minimal user-defined interaction class computing the single column ``x / (1 + z)``."""

    parent_names, name = ("x", "z"), "x over z"

    def build(self, x1, x2, parent_specs, sample_weight=None):
        return GroupInfo(columns=self.transform(x1, x2), n_cols=1)

    def transform(self, x1, x2):
        return (x1 / (1.0 + x2))[:, None]

    def score(self, x1, x2, beta):
        return self.transform(x1, x2) @ beta


@pytest.mark.pins_behaviour
def test_an_interaction_that_names_itself_is_taken_as_it_stands(data):
    """Pins support for any ``interactions=`` object defining ``parent_names`` and ``name``.

    If this fails, custom interaction classes or explicitly named exported specs stop fitting
    through ``interactions=`` (including alongside a column-name tuple on the same parents).
    """
    X, y = data
    X = X.assign(ratio=X["x"] / (1.0 + X["z"]))
    main = {"x": Numeric(), "z": Numeric()}
    own = SuperGLM(features=main, interactions=[_Ratio()], selection_penalty=0.0).fit(X, y)
    column = SuperGLM(features={**main, "ratio": Numeric()}, selection_penalty=0.0).fit(X, y)
    np.testing.assert_allclose(own.predict(X), column.predict(X), rtol=1e-9)

    surface = TensorInteraction("x", "z", n_knots=(3, 3))
    surface.name = "surface"
    curves = {"x": Spline(k=6), "z": Spline(k=6)}
    both = SuperGLM(features=curves, interactions=[("x", "z"), surface, _Ratio()]).fit(X, y)
    assert both._interaction_order == ["surface", "x over z", "x:z"]


@pytest.mark.parametrize("mutation", ["reorder", "drop"])
def test_bit_identity_check_catches_a_normalizer_that_reorders_or_drops(
    data, monkeypatch, mutation
):
    """Mutation check: the comparison above fails when ``normalize_terms`` is wrong."""
    original = model_base.normalize_terms

    def mutated(terms):
        normalized = original(terms)
        items = list(normalized.features.items())
        items = items[::-1] if mutation == "reorder" else [i for i in items if i[0] != "g"]
        return NormalizedTerms(
            dict(items), normalized.interaction_specs, normalized.interaction_order
        )

    monkeypatch.setattr(model_base, "normalize_terms", mutated)
    X, y = data
    as_dict, as_list = _pair("fit", discrete=False)
    as_dict.fit(X, y)
    as_list.fit(X, y)
    with pytest.raises(AssertionError):
        _assert_same_fit(as_dict, as_list, X, reml=False)


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize(
    "conflict",
    [{"features": {"x": Spline()}}, {"splines": ["x"]}, {"interactions": [("x", "z")]}],
    ids=["features", "splines", "interactions"],
)
def test_terms_refuses_the_arguments_it_replaces(conflict):
    (name,) = conflict
    with pytest.raises(ValueError, match=f"'terms' and '{name}'"):
        SuperGLM(terms=[s("x"), s("z")], **conflict)


@pytest.mark.parametrize(
    "shorthand", [{"n_knots": 8}, {"degree": 2}, {"categorical_base": "first"}]
)
def test_terms_refuses_shorthand_defaults_it_would_not_read(shorthand):
    ((name, value),) = shorthand.items()
    with pytest.raises(ValueError, match=f"'terms' and {name}={value!r}"):
        SuperGLM(terms=["x"], **shorthand)
    SuperGLM(terms=["x"], n_knots=10, degree=3, categorical_base="most_exposed")


@pytest.mark.parametrize("declarations", [["x"], (s("x"), cat("g"))], ids=["list", "tuple"])
def test_features_refuses_term_declarations_and_names_terms(declarations):
    with pytest.raises(TypeError, match=r"terms=\[\.\.\.\]"):
        SuperGLM(features=declarations)


def test_terms_is_keyword_only_and_takes_a_list_holding_any_mapping():
    parameter = inspect.signature(SuperGLM).parameters["terms"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError, match="inside"):
        SuperGLM(terms={"x": Spline()})
    model = SuperGLM(terms=[{"x": Spline(k=6), "g": Categorical()}, "z"])
    assert list(model.features) == ["x", "g", "z"]


def _factor_smooth_pair(
    basis: str, global_spline: bool, discrete: bool
) -> tuple[SuperGLM, SuperGLM]:
    """One factor-smooth model declared with interactions= and with terms=.

    Neither form declares the group ``g``; without the global spline neither
    declares ``x`` either. A random effect on another column sits beside it.
    """
    smooth = FactorSmooth("x", group="g", basis=basis, k=6)
    features = {"x": Spline(kind="ps", k=7)} if global_spline else {}
    terms = [s("x", kind="ps", k=7)] if global_spline else []
    features["b"] = RandomEffect()
    terms.append(re("b"))
    options = {"discrete": discrete, "selection_penalty": 0.0}
    return (
        SuperGLM(features=features, interactions=[smooth], **options),
        SuperGLM(terms=[*terms, interaction(smooth)], **options),
    )


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize(
    ("basis", "global_spline"),
    [("fs", True), ("fs", False), ("sz", True)],
    ids=["fs-global", "fs-alone", "sz-global"],
)
def test_a_factor_smooth_fits_through_terms_as_through_interactions(
    data, basis, global_spline, discrete
):
    """Every factor smooth interactions= fits, terms= fits to the bit (master refused all)."""
    X, y = data
    as_dict, as_list = _factor_smooth_pair(basis, global_spline, discrete)
    assert repr(as_dict) == repr(as_list)
    as_dict.fit_reml(X, y)
    as_list.fit_reml(X, y)
    _assert_same_fit(as_dict, as_list, X, reml=True)
    assert "x:g:" + basis in [g.name for g in as_list._groups]


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_fit_refuses_a_factor_smooth_in_either_form_alike(data, discrete):
    X, y = data
    messages = []
    for model in _factor_smooth_pair("fs", True, discrete):
        with pytest.raises(NotImplementedError, match="fit_reml") as caught:
            model.fit(X, y)
        messages.append(str(caught.value))
    assert messages[0] == messages[1]


def test_an_sz_smooth_without_its_global_spline_is_refused_in_the_form_declared():
    with pytest.raises(ValueError, match=r"global Spline for 'x'; use features=") as as_dict:
        SuperGLM(interactions=[FactorSmooth("x", group="g", basis="sz")])
    with pytest.raises(
        ValueError, match=r"global Spline for 'x'; add s\('x'\) to terms="
    ) as as_list:
        SuperGLM(terms=[interaction(FactorSmooth("x", group="g", basis="sz"))])
    messages = [str(as_dict.value), str(as_list.value)]
    assert messages[0].split(";")[0] == messages[1].split(";")[0]


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_a_factor_smooth_spans_every_level_intercept_of_its_group(data, basis):
    """The premise of the refusal below, checked on the built design.

    With the model intercept, each level's indicator column lies in the factor
    smooth's column space, so a reference-coded or random-effect term on the
    group adds no column of its own (mgcv documents the same for sz).
    """
    X, y = data
    features = {"x": Spline(kind="ps", k=7)} if basis == "sz" else {}
    smooth = FactorSmooth("x", group="g", basis=basis, k=6)
    model = SuperGLM(features=features, interactions=[smooth], selection_penalty=0.0)
    model.fit_reml(X, y)
    design = model._dm.toarray()
    columns = [np.arange(g.start, g.end) for g in model._groups if g.feature_name == smooth.name]
    spanned = np.hstack([np.ones((len(X), 1)), design[:, np.concatenate(columns)]])
    indicators = pd.get_dummies(X["g"]).to_numpy(dtype=float)
    rank = np.linalg.matrix_rank(spanned)
    assert np.linalg.matrix_rank(np.hstack([spanned, indicators])) == rank
    assert np.linalg.matrix_rank(np.hstack([spanned, indicators[:, 1:]])) == rank


@pytest.mark.parametrize(("helper", "spec"), [(cat, "Categorical"), (re, "RandomEffect")])
def test_a_main_effect_on_a_factor_smooth_group_is_refused_naming_the_term(helper, spec):
    """SuperGLM refuses it in both forms; through terms= the message names the term to drop."""
    smooth = FactorSmooth("x", group="g")
    with pytest.raises(
        ValueError,
        match=rf"{spec} term on 'g' duplicates.*remove {helper.__name__}\('g'\) from terms=",
    ):
        SuperGLM(terms=[s("x"), helper("g"), interaction(smooth)])
    with pytest.raises(
        ValueError, match=rf"{spec} term on 'g' duplicates.*remove 'g' from features="
    ):
        SuperGLM(features={"x": Spline(), "g": helper("g").spec}, interactions=[smooth])


def test_clones_keep_declared_interaction_options_and_names(data):
    """drop1, refit_unpenalised, Structure.apply and the editor refit clone the model.

    Rebuilt from a ``(left, right)`` pair, the tensor lost its margins and
    ``decompose`` and the named interaction its name, so drop1 tested a
    different reduced model and Structure.apply refitted a different model.
    """
    X, y = data
    # Margins smaller than the parents' four knots, so the options move the fit.
    tensor = ti("x", "z", n_knots=(2, 2), decompose=True)
    model = SuperGLM(
        terms=[
            s("x", k=6),
            s("z", k=6),
            cat("g"),
            tensor,
            interaction(SplineCategorical("x", "g"), name="x_by_g"),
        ]
    ).fit(X, y)
    reduced = SuperGLM(terms=[s("x", k=6), s("z", k=6), tensor]).fit(X, y)
    table = model.drop1(X, y).set_index("feature")
    assert table.loc["g", "deviance_reduced"] == reduced.result.deviance
    applied = Structure(features={}).apply(model).fit(X, y)
    assert [g.name for g in applied._groups] == [g.name for g in model._groups]
    assert np.array_equal(applied.result.beta, model.result.beta)
    assert applied.result.deviance == model.result.deviance


def test_terms_model_round_trips_and_reports_like_the_dict_model(data, fitted_pair):
    X, y = data
    as_dict, as_list = fitted_pair("fit", False)

    restored = pickle.loads(pickle.dumps(as_list))
    assert np.array_equal(restored.predict(X), as_list.predict(X))
    _assert_same_fit(as_list.clone_unfitted().fit(X, y), as_dict, X, reml=False)
    assert Structure.from_model(as_list).to_json() == Structure.from_model(as_dict).to_json()
    assert str(as_list.summary()) == str(as_dict.summary())
    pd.testing.assert_frame_equal(as_list.drop1(X, y), as_dict.drop1(X, y))
    for name, table in as_dict.relativities().items():
        pd.testing.assert_frame_equal(as_list.relativities()[name], table)
    for name in ("x", "g", "x:z"):
        plots = [m.plot_data(name, ci=None) for m in (as_list, as_dict)]
        effects = [p["effect"] if "effect" in p else p["terms"][0]["effect"] for p in plots]
        pd.testing.assert_frame_equal(*effects)
    sessions = [EditorSession.from_model(m) for m in (as_list, as_dict)]
    assert list(sessions[0].terms) == list(sessions[1].terms)
    tables = [as_list.rating_table_payload(X, y), as_dict.rating_table_payload(X, y)]
    blocks = [[*payload.main_effects, *payload.interactions] for payload in tables]
    assert [b.name for b in blocks[0]] == [b.name for b in blocks[1]]
    for left, right in zip(*blocks, strict=True):
        pd.testing.assert_frame_equal(left.table, right.table)
    folds = KFold(n_splits=2, shuffle=True, random_state=0)
    scores = [
        cross_validate(m, X, y, cv=folds).fold_scores.filter(regex="^(?!.*time)")
        for m in (as_list, as_dict)
    ]
    pd.testing.assert_frame_equal(*scores)


# Column labels that are not strings: features= has always taken any hashable
# key (pandas names columns by integers too); the term language now does, and
# both forms refuse the same labels at declaration.


@pytest.fixture(scope="module")
def labelled(data):
    """The fixture's frame with two columns labelled by integers."""
    X, y = data
    return X.rename(columns={"x": 0, "g": 1}), y


def _labelled_pair(method: str, discrete: bool) -> tuple[SuperGLM, SuperGLM]:
    features = {0: Spline(k=6), "z": Spline(k=6), 1: Categorical()}
    terms = [s(0, k=6), s("z", k=6), cat(1)]
    if method == "fit_reml":
        features["b"] = RandomEffect()
        terms.append(re("b"))
    n_bins = {0: 32} if discrete else 256
    options = {"discrete": discrete, "n_bins": n_bins, "selection_penalty": 0.0}
    return SuperGLM(features=features, **options), SuperGLM(terms=terms, **options)


@pytest.fixture(scope="module")
def fitted_labelled_pair(labelled):
    return _fitted_pairs(_labelled_pair, labelled)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_integer_column_labels_fit_alike_in_both_forms(
    labelled, fitted_labelled_pair, method, discrete
):
    """Master refused s(0) and cat(1) at declaration."""
    X, _ = labelled
    as_dict, as_list = fitted_labelled_pair(method, discrete)
    _assert_same_fit(as_dict, as_list, X, reml=method == "fit_reml")
    assert [g.name for g in as_list._groups][:2] == ["0", "z"]
    if method == "fit_reml":
        assert "0" in as_list.reml_diagnostics()["lambdas"]


def test_integer_column_labels_report_alike_in_both_forms(labelled, fitted_labelled_pair, tmp_path):
    """Summary, relativities, plots, rating tables, structure files, pickles, wrappers."""
    from superglm.sklearn import SuperGLMRegressor

    X, y = labelled
    as_dict, as_list = fitted_labelled_pair("fit", False)
    assert str(as_list.summary()) == str(as_dict.summary())
    relativities = as_list.relativities()
    assert list(relativities) == [0, "z", 1]
    for name, table in as_dict.relativities().items():
        pd.testing.assert_frame_equal(relativities[name], table)
    for name in (0, 1):
        plots = [m.plot_data(name, ci=None)["terms"][0]["effect"] for m in (as_list, as_dict)]
        pd.testing.assert_frame_equal(*plots)
    tables = [m.rating_table_payload(X, y).main_effects for m in (as_list, as_dict)]
    assert [b.name for b in tables[0]] == [b.name for b in tables[1]] == [0, "z", 1]
    for left, right in zip(*tables, strict=True):
        pd.testing.assert_frame_equal(left.table, right.table)
    as_list.export_rating_tables(tmp_path / "tables.xlsx", X, y)

    # A structure file names a term by its label's text and finds it again.
    text = Structure.from_model(as_list).to_json()
    assert text == Structure.from_model(as_dict).to_json()
    assert set(Structure.from_json(text).features) == {"0", "z", "1"}
    applied = Structure.from_json(text).apply(as_list).fit(X, y)
    assert np.array_equal(applied.result.beta, as_list.result.beta)

    restored = pickle.loads(pickle.dumps(as_list))
    assert np.array_equal(restored.predict(X), as_list.predict(X))
    wrappers = [
        SuperGLMRegressor(selection_penalty=0.0, **declared).fit(X, y)
        for declared in (
            {"terms": [s(0, k=6), cat(1)]},
            {"features": {0: Spline(k=6), 1: Categorical()}},
        )
    ]
    assert np.array_equal(wrappers[0].predict(X), wrappers[1].predict(X))
    assert list(wrappers[0].feature_names_in_) == [0, 1]


@pytest.mark.parametrize(
    "declared",
    [
        {"features": {0: Spline(), "0": Spline()}},
        {"terms": [s(0), "0"]},
        {"terms": [{0: Spline()}, s("0")]},
    ],
    ids=["features", "terms", "mapping"],
)
def test_two_labels_with_one_text_are_refused_where_declared(declared):
    """Results name a term by its text; master refused this features= model only at fit."""
    with pytest.raises(ValueError, match=r"Columns 0 and '0' both read as '0'"):
        SuperGLM(**declared)


def test_none_and_unhashable_labels_are_treated_alike_in_both_forms(data):
    """None labels a column under features= (master pinned it), so terms= takes it too."""
    X, y = data
    frame = pd.DataFrame({None: X["x"]})
    as_dict = SuperGLM(features={None: Spline(k=6)}, selection_penalty=0.0).fit(frame, y)
    as_list = SuperGLM(terms=[s(None, k=6)], selection_penalty=0.0).fit(frame, y)
    assert np.array_equal(as_list.result.beta, as_dict.result.beta)
    with pytest.raises(TypeError, match="hashable"):
        s(["x"])


def test_a_bare_entry_that_is_not_a_string_names_the_declaration_to_write():
    with pytest.raises(TypeError, match=r"term\(0, Numeric\(\)\) or in a mapping, \{0: Numeric"):
        SuperGLM(terms=[0])
    with pytest.raises(TypeError, match=r"needs its column: write term\(column, spec\)"):
        SuperGLM(terms=[Spline()])


def test_an_ordinal_term_on_a_factor_smooth_group_fits_with_a_warning_in_both_forms(data):
    """0.40 fitted it, so it keeps fitting; the warning names the redundant term.

    It repeats the level intercepts the factor smooth carries. Round 2 refused
    it; both forms warn alike and fit to the bit.
    """
    from superglm import OrderedCategorical, term
    from superglm.features.factor_smooth import FactorSmoothGroupTermWarning

    X, y = data
    ordinal = OrderedCategorical(order=["a", "b", "c"], basis=Spline(kind="cr", n_knots=2))
    smooth = FactorSmooth("x", group="g", k=6)
    reason = r"term on 'g' is redundant: FactorSmooth 'x:g:fs' already carries each level's"
    with pytest.warns(FactorSmoothGroupTermWarning, match=rf"{reason}.*Drop 'g' from features="):
        as_dict = SuperGLM(features={"g": ordinal}, interactions=[smooth], selection_penalty=0.0)
    with pytest.warns(
        FactorSmoothGroupTermWarning,
        match=rf"{reason}.*Drop term\('g', OrderedCategorical\(...\)\) from terms=",
    ):
        as_list = SuperGLM(terms=[term("g", ordinal), interaction(smooth)], selection_penalty=0.0)
    as_dict.fit_reml(X, y)
    as_list.fit_reml(X, y)
    _assert_same_fit(as_dict, as_list, X, reml=True)
    # Clones (drop1, the editor, Structure.apply) do not repeat it.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", FactorSmoothGroupTermWarning)
        as_list._clone_without_features(set())


def _labelled_interaction_pair() -> tuple[SuperGLM, SuperGLM]:
    """Interactions on integer-labelled columns, as (left, right) pairs and as terms."""
    from superglm.features.interaction import CategoricalInteraction

    features = {0: Spline(k=6), 1: Categorical(), "z": Spline(k=6), "b": Categorical()}
    terms = [
        s(0, k=6),
        cat(1),
        s("z", k=6),
        cat("b"),
        ti(0, "z"),
        interaction(SplineCategorical(0, 1)),
        interaction(CategoricalInteraction(1, "b")),
    ]
    options = {"selection_penalty": 0.0}
    as_dict = SuperGLM(features=features, interactions=[(0, "z"), (0, 1), (1, "b")], **options)
    return as_dict, SuperGLM(terms=terms, **options)


@pytest.fixture(scope="module")
def fitted_interactions(labelled):
    return tuple(model.fit(*labelled) for model in _labelled_interaction_pair())


def test_interactions_take_integer_column_labels_in_both_forms(labelled, fitted_interactions):
    """Master refused a non-string interaction column in either form."""
    X, y = labelled
    as_dict, as_list = fitted_interactions
    _assert_same_fit(as_dict, as_list, X, reml=False)
    assert as_list._interaction_order == ["0:z", "0:1", "1:b"]
    assert str(as_list.summary()) == str(as_dict.summary())
    for name, table in as_dict.relativities().items():
        pd.testing.assert_frame_equal(as_list.relativities()[name], table)
    for name in ("0:z", "1:b"):
        plots = [m.plot_data(name, ci=None) for m in (as_list, as_dict)]
        assert plots[0].keys() == plots[1].keys()
    # SplineCategorical has no rating table, whatever its labels; a tensor has.
    exportable = SuperGLM(terms=[s(0, k=6), s("z", k=6), ti(0, "z")], selection_penalty=0.0)
    blocks = exportable.fit(X, y).rating_table_payload(X, y).interactions
    assert [block.name for block in blocks] == ["0:z"]
    text = Structure.from_model(as_list).to_json()
    applied = Structure.from_json(text).apply(as_list).fit(X, y)
    assert np.array_equal(applied.result.beta, as_list.result.beta)
    restored = pickle.loads(pickle.dumps(as_list))
    assert np.array_equal(restored.predict(X), as_list.predict(X))
    table = as_list.drop1(X, y).set_index("feature")
    assert table.loc[1, "deviance_reduced"] > as_list.result.deviance


@pytest.fixture(scope="module")
def _fitted_int_fs_pair(labelled):
    X, y = labelled
    smooth = FactorSmooth(0, group=1, k=6)
    as_dict = SuperGLM(
        features={0: Spline(kind="ps", k=7)}, interactions=[smooth], selection_penalty=0.0
    )
    as_list = SuperGLM(terms=[s(0, kind="ps", k=7), interaction(smooth)], selection_penalty=0.0)
    as_dict.fit_reml(X, y)
    as_list.fit_reml(X, y)
    return as_dict, as_list, smooth


def test_a_factor_smooth_takes_integer_column_labels(labelled, _fitted_int_fs_pair):
    as_dict, as_list, _ = _fitted_int_fs_pair
    _assert_same_fit(as_dict, as_list, labelled[0], reml=True)
    assert as_list.factor_smooth("0:1:fs").curves is not None


def test_accessors_find_a_term_by_its_label_or_its_text(fitted_interactions):
    """One resolver serves SuperGLM and SuperLSS; master's SuperGLM took only the label."""
    _, model = fitted_interactions
    relativities = model.relativities()
    pd.testing.assert_frame_equal(relativities["0"], relativities[0])
    assert "1" in relativities and relativities.get("1") is relativities[1]
    for accessor in (
        lambda name: model.plot_data(name, ci=None)["terms"][0]["effect"],
        lambda name: model.term_inference(name, with_se=False).log_relativity,
        lambda name: model.reconstruct_feature(name)["x"],
    ):
        assert np.array_equal(np.asarray(accessor("0")), np.asarray(accessor(0)))
    assert model.plot_data(["0", "z"], ci=None).keys() == model.plot_data([0, "z"], ci=None).keys()
    assert model.summary()["level_universes"]["1"] == model.summary()["level_universes"][1]
    with pytest.raises(KeyError):
        relativities["9"]


@pytest.mark.parametrize("labels", ["text", "integer"])
@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_plot_data_and_plot_draw_a_factor_smooth_as_level_curves(
    data, _fitted_int_fs_pair, basis, labels
):
    """Master raised 'Cannot determine plot-data structure' for every factor smooth.

    The payload is SplineCategorical's varying-coefficient shape, carrying the
    curves and standard errors ``factor_smooth`` reports.
    """
    X, y = data
    variable, group = ("x", "g") if labels == "text" else (0, 1)
    if basis == "fs" and labels == "integer":
        _, model, smooth = _fitted_int_fs_pair
    else:
        X = X.rename(columns={"x": variable, "g": group})
        smooth = FactorSmooth(variable, group=group, basis=basis, k=6)
        model = SuperGLM(
            terms=[s(variable, kind="ps", k=7), interaction(smooth)], selection_penalty=0.0
        ).fit_reml(X, y)
    payload = model.plot_data(smooth.name, n_points=25)
    assert payload["plot_kind"] == "varying_coefficient"
    effect = payload["effect"]
    curves = model.factor_smooth(smooth.name, grid=25).curves
    assert list(effect.columns) == [
        variable,
        group,
        "log_relativity",
        "relativity",
        "is_base_level",
        "se_log_relativity",
    ]
    assert not effect["is_base_level"].any()
    np.testing.assert_array_equal(effect[variable].to_numpy(), curves[variable].to_numpy())
    np.testing.assert_array_equal(effect["log_relativity"].to_numpy(), curves["effect"].to_numpy())
    np.testing.assert_array_equal(
        effect["se_log_relativity"].to_numpy(), curves["posterior_se"].to_numpy()
    )
    assert list(effect[group].unique()) == list(curves["level"].unique())
    figure = model.plot(smooth.name, n_points=25)
    assert len(figure.axes[0].lines) >= len(curves["level"].unique())


def test_screening_reads_a_model_with_mixed_int_and_str_labels(labelled):
    """sorted() over {0, "z", 1} raised TypeError before anything was screened (19362389)."""
    X, y = labelled
    model = SuperGLM(terms=[s(0, k=6), s("z", k=6), cat(1)], selection_penalty=0.0).fit(X, y)
    table = model.screen_interactions(X, y)
    pairs = {frozenset((a, b)) for a, b in zip(table["feature_a"], table["feature_b"])}
    assert pairs == {frozenset((0, "z")), frozenset((0, 1)), frozenset(("z", 1))}
    # A small cell budget forces the binning branch, whose size tie-break
    # compared 0 with "z" on 7f5f1e62.
    binned = model.screen_interactions(X, y, max_cells=100_000)
    assert len(binned) == 3
