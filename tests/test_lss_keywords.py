"""``SuperLSS`` written with one keyword per parameter, and ``offset`` inside its list.

The reference is the helper form, which declares the same model by position.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

import superglm as sg


@pytest.fixture(scope="module")
def book():
    rng = np.random.default_rng(41)
    n = 1_500
    X = pd.DataFrame(
        {
            "age": rng.uniform(18, 80, n),
            "area": rng.choice(list("ABC"), n),
            "log_cover": np.log(rng.uniform(0.2, 1.0, n)),
            "extra": rng.normal(scale=0.1, size=n),
        }
    )
    mean = np.exp(0.6 + 0.3 * np.sin(X.age / 12) + 0.2 * (X.area == "B") + X.log_cover)
    counts = rng.poisson(mean * rng.gamma(2.0, 0.5, n)).astype(float)
    return X, counts, mean.to_numpy() * rng.gamma(3.0, 1 / 3.0, n) + 0.01


def _terms():
    age, area = sg.s("age", k=6), sg.cat("area")
    return age, area, sg.interaction(age, area)


def _fitted_alike(keyword, helper, X, y):
    keyword.fit_reml(X, y, max_reml_iter=3)
    helper.fit_reml(X, y, max_reml_iter=3)
    assert keyword.coef_ == helper.coef_
    np.testing.assert_array_equal(keyword.covariance_, helper.covariance_)
    np.testing.assert_array_equal(keyword.predict_parameters(X), helper.predict_parameters(X))


@pytest.mark.filterwarnings("ignore::superglm.ConvergenceWarning")
@pytest.mark.parametrize("discrete", [False, True])
def test_keywords_fit_the_model_the_helpers_declare(book, discrete):
    """Keyword declarations would produce different coefficients, covariances or predictions from helper declarations."""
    X, counts, amounts = book
    age, area, both = _terms()
    options = {"discrete": discrete, "n_bins": 32}

    one = sg.PoissonLS()
    keyword = sg.SuperLSS(one, mean=(age, area, sg.offset("log_cover")), **options)
    helper = sg.SuperLSS(one, one.mean(age, area, offset="log_cover"), **options)
    _fitted_alike(keyword, helper, X, counts)

    two = sg.NegativeBinomialLS()
    # Out of the family's order, with one bare column, a straight line, for theta.
    keyword = sg.SuperLSS(
        two, theta="extra", mean=[age, area, both, sg.offset("log_cover")], **options
    )
    helper = sg.SuperLSS(
        two, two.mean(age, area, both, offset="log_cover"), two.theta("extra"), **options
    )
    _fitted_alike(keyword, helper, X, counts)

    three = sg.GeneralizedGammaLSS()
    keyword = sg.SuperLSS(
        three, mean=[age, sg.offset("log_cover")], scale=["extra", area], **options
    )
    helper = sg.SuperLSS(
        three,
        three.mean(age, offset="log_cover"),
        three.scale("extra", area),
        three.shape(),
        **options,
    )
    _fitted_alike(keyword, helper, X, amounts)


def test_a_parameter_left_out_is_the_empty_helper():
    """Leaving a parameter out or passing ``[]`` would differ from an intercept-only helper declaration."""
    family = sg.GammaLS()
    mean = family.mean(sg.s("age"))
    declared = sg.SuperLSS(family, mean, family.scale())
    for left_out in (
        sg.SuperLSS(family, mean),
        sg.SuperLSS(family, mean, scale=[]),
        sg.SuperLSS(family, mean=sg.s("age")),
    ):
        assert left_out.to_python() == declared.to_python()
        assert left_out.predictors[1] == declared.predictors[1]


def test_offsets_in_a_list_add_up_and_take_what_the_helper_takes(book):
    """Multiple ``offset(...)`` entries in a parameter list would fail to sum, mutate caller arrays, or accept invalid offset inputs."""
    X, *_ = book
    rows = X.extra.to_numpy(copy=True)
    declared = [sg.offset("log_cover"), sg.offset(["extra", rows])]
    rows[:] = np.nan  # copied where it is declared
    sources = sg.SuperLSS(sg.PoissonLS(), mean=declared).predictors[0].offset
    assert sources[:2] == ("log_cover", "extra")
    np.testing.assert_array_equal(sources[2], X.extra)
    with pytest.raises(ValueError, match="same length"):
        sg.SuperLSS(sg.PoissonLS(), mean=[sg.offset(rows), sg.offset(rows[:5])])
    with pytest.raises(ValueError, match="non-empty"):
        sg.offset("")


FAMILY, GAUSSIAN = sg.GammaLS(), sg.GaussianLS()
CLASSES = sg.MultinomialLSS(("no", "discrete", "class", "Fire and theft"))
OPTION, HURDLE = sg.MultinomialLSS(("no", "discrete")), sg.Hurdle(sg.GammaLS())
REFUSED = {
    "a yes or no given as text": (lambda: sg.ZIP(tied="False"), TypeError, "tied must be bool"),
    "a parameter of another family": (
        lambda: sg.SuperLSS(FAMILY, shape=[]),
        TypeError,
        r"'shape'.*GammaLS are mean, scale.*n_bins",
    ),
    "a mistyped option": (
        lambda: sg.SuperLSS(FAMILY, mean=[], discret=True),
        TypeError,
        r"'discret'.*mean, scale.*discrete",
    ),
    "a helper not called": (lambda: sg.SuperLSS(FAMILY, mean=FAMILY.mean), TypeError, "^mean="),
    "a helper's result in the list": (
        lambda: sg.SuperLSS(FAMILY, mean=[FAMILY.mean()]),
        TypeError,
        "^mean=.*in the list",
    ),
    "None": (lambda: sg.SuperLSS(FAMILY, mean=None), TypeError, "^mean="),
    "the helper of another parameter": (
        lambda: sg.SuperLSS(FAMILY, mean=FAMILY.scale()),
        ValueError,
        "'scale'",
    ),
    "a parameter given twice": (
        lambda: sg.SuperLSS(FAMILY, FAMILY.mean(), mean=[]),
        ValueError,
        "Duplicate.*mean",
    ),
    "no parameter at all": (lambda: sg.SuperLSS(FAMILY), ValueError, r"mean=\[...\]"),
    "a class named as an option": (
        lambda: sg.SuperLSS(CLASSES, discrete=[sg.cat("area")]),
        TypeError,
        r"sg\.bind_predictor\(family, 'discrete'",
    ),
    "a class that is a Python word": (
        lambda: sg.SuperLSS(CLASSES, **{"class": []}),
        TypeError,
        r"class_class \(class\), Fire_and_theft",
    ),
    "an offset in a SuperGLM": (
        lambda: sg.SuperGLM(family="poisson", terms=[sg.offset("log_cover")]),
        TypeError,
        "pass offset= to the fit",
    ),
}


@pytest.mark.parametrize("case", list(REFUSED))
def test_what_the_keyword_form_refuses(case):
    """Invalid keywords, misplaced offsets or shadowed option names would fail silently or without clear guidance."""
    write, error, message = REFUSED[case]
    with pytest.raises(error, match=message):
        write()


ROUND_TRIPS = {
    "keywords only": (
        lambda: sg.SuperLSS(
            sg.NegativeBinomialLS(), mean=[*_terms(), sg.offset("log_cover")], theta=sg.cat("area")
        ),
        "    sg.NegativeBinomialLS(),\n    mean=[age, area, sg.interaction(age, area), "
        "sg.offset('log_cover')],\n    theta=[area],\n)",
    ),
    "a link and no intercept": (
        lambda: sg.SuperLSS(
            GAUSSIAN,
            GAUSSIAN.scale(sg.cat("area"), intercept=False),
            location=GAUSSIAN.location(sg.s("age"), link="log", offset="log_cover"),
        ),
        "    family,\n    location=family.location(age, link='log', offset='log_cover'),\n"
        "    scale=family.scale(area, intercept=False),\n)",
    ),
    "nothing but constants": (
        lambda: sg.SuperLSS(FAMILY, mean=[]),
        "    sg.GammaLS(),\n    mean=[],\n)",
    ),
    "nothing but constants, the first a class named as an option": (
        lambda: sg.SuperLSS(OPTION, sg.bind_predictor(OPTION, "discrete"), discrete=True),
        "    family,\n    sg.bind_predictor(family, 'discrete'),\n    discrete=True,\n)",
    ),
    "a class spelt with a separate accent": (
        lambda: sg.SuperLSS(sg.MultinomialLSS(("non", "vole\u0301")), **{"vol\u00e9": "age"}),
        "    vol\u00e9=[age],\n)",
    ),
    "a hurdle's cloglog link, by name": (
        lambda: sg.SuperLSS(HURDLE, sg.bind_predictor(HURDLE, "zero", "age", link="cloglog")),
        "    zero=family.zero(age, link=",
    ),
    "a class named as an option": (
        lambda: sg.SuperLSS(
            CLASSES,
            sg.bind_predictor(CLASSES, "discrete", sg.cat("area")),
            class_class=[sg.s("age")],
            discrete=True,
        ),
        "    family,\n    sg.bind_predictor(family, 'discrete', area),\n    class_class=[age],\n"
        "    discrete=True,\n)",
    ),
}


@pytest.mark.parametrize("case", list(ROUND_TRIPS))
def test_the_text_of_a_model_is_the_keyword_form_and_rebuilds_it(case):
    """``to_python()`` would emit invalid keyword code or fail to reconstruct the same predictors."""
    declare, written = ROUND_TRIPS[case]
    model = declare()
    text = model.to_python()
    assert written in text
    declaration = text[: text.rindex("model.fit_reml")]
    exec(declaration, run := {})
    again = run["model"]
    assert again.to_python() == text
    for one, other in zip(model.predictors, again.predictors, strict=True):
        assert (one.name, one.intercept, one.offset) == (other.name, other.intercept, other.offset)
        # A link given as an object has no equality of its own.
        assert one.link == other.link or type(one.link) is type(other.link) is sg.ZeroCloglogLink
        assert list(one.features) == list(other.features)


def test_a_keyword_model_is_saved_and_its_declarations_pickle(book):
    """Pickling ``BoundOffset`` declarations or a keyword-constructed ``SuperLSS`` would fail or change predictions."""
    X, counts, _ = book
    terms = pickle.loads(pickle.dumps([sg.cat("area"), sg.offset("log_cover")]))
    model = sg.SuperLSS(sg.NegativeBinomialLS(), mean=terms).fit(X, counts)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.to_python() == model.to_python()
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
