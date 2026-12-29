"""An interaction that ends at a place the fit finds. The reference is the model with it typed."""

import ast
import functools
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

import superglm as sg
from superglm.editor import EditorSession
from superglm.editor.payloads import session_payload
from tests.test_change_point_fit import criterion

C = sg.Constraint.fit
FAMILY = sg.NegativeBinomialLS()
BANDS = [f"B{i}" for i in range(6)]
age, area = sg.s("age", n_knots=6), sg.cat("area", base="a")
other = sg.s("other", n_knots=3)
band = sg.term("band", sg.OrderedCategorical(order=BANDS, basis=sg.Spline(k=4)))


def _make_book(n):
    """Counts that rise with ``other``, and in area c are 2.5 times as many below 30."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"age": rng.integers(18, 60, n) * 1.0, "other": rng.uniform(0, 1, n)})
    X["area"], X["band"] = rng.choice(list("abc"), n), np.take(BANDS, (X.age - 18) // 7)
    X["bent"] = np.where(X.age < 30, 1 - X.other, X.other)
    mean = np.exp(0.2 + 0.2 * X.other + 0.9 * (X.area == "c") * (X.age < 30))
    return X, rng.negative_binomial(3.0, 3.0 / (3.0 + mean)).astype(float)


@pytest.fixture(scope="module")
def book():
    return _make_book(4000)


@pytest.fixture(scope="module")
def book_2k():
    return _make_book(2000)


@pytest.fixture(scope="module")
def below_factor_fit(book):
    X, y = book
    point = sg.change_point()
    return glm(factor(point)).fit_reml(X, y), point


@pytest.fixture(scope="module")
def small_book():
    return _make_book(450)


def factor(p):
    return [age, area, sg.interaction(age.below(p), area)]


def splines(p):
    """Beside another tensor, and from a typed end."""
    bent = sg.s("bent", n_knots=3)
    pairs = sg.interaction(age, bent), sg.interaction(age.within(25, p), other)
    return [age, other, bent, *pairs]


def levels(p):
    return [band, area, sg.interaction(band.below(p), area)]


def capped(p):
    return [age, area, sg.interaction(age.above(p), area, constraint=C.cap(0.8, None))]


def reached(p):
    """By a rule of its other term, which the counts below 30 do not follow."""
    rising = sg.s("bent", n_knots=3, constraint=C.increasing.with_interactions)
    return [age, rising, sg.interaction(age.below(p), rising)]


def shared(p):
    """With the term's own rule and a second interaction."""
    ruled = sg.s("age", n_knots=6, constraint=C.decreasing.below(p) & C.flat.above(p))
    pairs = sg.interaction(ruled.below(p), area), sg.interaction(ruled.below(p), other)
    return [ruled, area, other, *pairs]


def glm(terms, **options):
    return sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms, **options)


def lss(terms, p, **options):
    """``p`` on both parameters."""
    return sg.SuperLSS(FAMILY, FAMILY.mean(*terms(p)), FAMILY.theta("other", *terms(p)), **options)


EXACT, BINNED = {}, {"discrete": True}
PATHS = pytest.mark.parametrize("options", [EXACT, BINNED], ids=["exact", "binned"])


@pytest.mark.parametrize(
    "terms, options",
    [(splines, EXACT), (levels, BINNED), (capped, EXACT), (reached, BINNED), (shared, EXACT)],
    ids=["splines-exact", "levels-binned", "capped-exact", "reached-binned", "shared-exact"],
)
def test_each_place_is_compared_on_its_own_fit(book, book_2k, small_book, terms, options):
    """At the smoothing of the widest stretch; and the fit is the one with the place typed."""
    # The reached case uses the full book so its constraint binds away from the widest stretch.
    X, y = {splines: book_2k, reached: book}.get(terms, small_book)
    point = sg.change_point()
    found = glm(terms(point), **options).fit_reml(X, y)
    report = found.change_point(point)
    places = report.candidates
    assert 4 <= len(places) <= 6 and set(report.state) == {"converged"}
    widest = places[0 if terms is capped else -1]
    typed = functools.cache(lambda at: glm(terms(at), **options).fit_reml(X, y))
    smoothing = typed(widest)._reml_lambdas
    each = [glm(terms(x), spline_penalty=smoothing, **options).fit(X, y) for x in places]
    values = np.array([criterion(model) for model in each])
    np.testing.assert_allclose(report.criterion, values - values.min(), atol=1e-3)
    same = typed(report.position)
    np.testing.assert_allclose(found.predict(X), same.predict(X), rtol=1e-8)
    np.testing.assert_allclose(found.result.effective_df, same.result.effective_df, rtol=1e-6)


@pytest.mark.parametrize(
    "terms, options",
    [(factor, BINNED), (levels, EXACT)],
    ids=["factor-binned", "levels-exact"],
)
def test_super_lss_finds_one_place_on_two_parameters(small_book, terms, options):
    X, y = small_book
    point = sg.change_point()
    found = lss(terms, point, **options).fit_reml(X, y)
    report = found.change_point(point)
    assert len(report.terms) == 2 and set(report.state) == {"converged"}
    typed_at = functools.cache(lambda at: lss(terms, at, **options).fit_reml(X, y))
    strengths = typed_at(report.candidates[-1]).smoothing_parameters_

    def score(x):
        typed = lss(terms, x, **options)
        try:
            typed.fit(X, y, lambdas=strengths)
        except ValueError as err:
            # A two-level candidate has no wiggle penalty; drop only names fit() rejects.
            unknown = ast.literal_eval(str(err).split("unknown penalty lambda names: ")[1])
            typed.fit(X, y, lambdas={k: v for k, v in strengths.items() if k not in unknown})
        return -2.0 * typed._require_fitted().result.penalized_log_likelihood

    values = np.array([score(x) for x in report.candidates])
    np.testing.assert_allclose(report.criterion, values - values.min(), atol=1e-3)
    typed = typed_at(report.position)
    np.testing.assert_allclose(found.predict_parameters(X), typed.predict_parameters(X), rtol=1e-8)


@pytest.mark.parametrize(
    "terms", [factor, lambda p: [age.kink(at=p), area]], ids=["stretch", "kink"]
)
def test_a_place_is_found_beside_a_parameter_without_terms(small_book, terms):
    X, y = small_book
    point = sg.change_point()
    model = sg.SuperLSS(FAMILY, FAMILY.mean(*terms(point)), FAMILY.theta()).fit_reml(X, y)
    assert set(model.change_point(point).state) == {"converged"}


def test_estimating_theta_finds_the_place(small_book):
    X, y = small_book
    point = sg.change_point()
    terms = {"selection_penalty": 0.0, "terms": factor(point)}
    model = sg.SuperGLM(family=sg.NegativeBinomial(theta=1.0), **terms)
    model.estimate_theta(X, y)
    assert model.change_point(point).position is not None


def test_only_knots_with_rows_beyond_them_are_tried(small_book):
    """A filed layout of knots, on a book without the oldest."""
    X, y = small_book
    point = sg.change_point()
    filed = sg.s("age", knots=[25, 30, 40, 50, 60, 70], boundary=(17, 100))
    model = glm([filed, area, sg.interaction(filed.below(point), area)]).fit_reml(X, y)
    assert model.change_point(point).candidates == (25.0, 30.0, 40.0, 50.0)


def test_a_turn_that_an_interaction_shares_takes_the_best_fit(small_book):
    X, y = small_book
    point = sg.change_point()
    turned = sg.s(
        "age", n_knots=6, constraint=C.decreasing.below(point) & C.increasing.above(point)
    )
    terms = [turned, area, sg.interaction(turned.below(point), area)]
    report = glm(terms).fit_reml(X, y).change_point(point)
    assert report.chosen_by == "best_fit" and min(report.criterion) == 0.0
    assert report.position == report.candidates[int(np.argmin(report.criterion))]


@pytest.mark.parametrize("side", ["below", "above"])
def test_an_interaction_stops_as_soon_as_the_data_allow(book, below_factor_fit, side):
    """A wider stretch fits a little better still, and is no evidence that it is needed."""
    if side == "below":
        model, point = below_factor_fit
        report = model.change_point(point)
    else:
        X, y = book
        X, point = X.assign(age=77 - X.age), sg.change_point()
        terms = [age, area, sg.interaction(age.above(point), area)]
        report = glm(terms).fit_reml(X, y).change_point(point)
    nearest = min if side == "below" else max
    assert report.position == nearest(report.about_as_well)
    assert len(report.about_as_well) > 1 and abs(report.position - 38.5) < 5
    assert "gives the longest interaction-free stretch within 3.84" in report.sentences[1]


def test_it_reads_as_a_typed_stretch_and_as_a_found_place(book, below_factor_fit):
    X, y = book
    model, point = below_factor_fit
    report = model.change_point(point)
    assert (report.terms, report.rules) == (("age",), "a stretch in age:area")
    said = " ".join(str(model.summary()).split())
    assert "on age below 35.57: 1.0 from 35.57 upward" in said
    assert "Change point on age: 35.57, of the 6 positions searched" in said
    assert "35.57" in str(session_payload(EditorSession.from_model(model))["age"]["marks"])
    typed = glm(factor(report.position)).fit_reml(X, y)
    for drawn, expected in zip(
        *(m.rating_table_payload(X, y).interactions for m in (model, typed)), strict=True
    ):
        pd.testing.assert_frame_equal(drawn.table, expected.table)
    loaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    # Every refit looks again.
    again = loaded.clone_unfitted().fit_reml(X.assign(age=X.age + 7), y)
    assert again.change_point(point).position == pytest.approx(report.position + 7)


def test_where_no_place_is_looked_for(small_book):
    X, y = small_book
    model = glm(factor(sg.change_point()))
    with pytest.raises(ValueError, match="'age:area' ends at one the fit finds; type the place"):
        model.fit_path(X, y, n_lambda=3)
    with pytest.raises(ValueError, match="fit_ncv does not find the place"):
        model.fit_ncv(X, y, cv=KFold(10))
    with pytest.raises(NotImplementedError, match="a stretch is not found with selection_penalty"):
        sg.SuperGLM("poisson", selection_penalty=0.1, terms=factor(sg.change_point())).fit(X, y)
    with pytest.raises(ValueError, match="0 positions to search; widen within="):
        glm(factor(sg.change_point(within=(19, 20)))).fit(X, y)
