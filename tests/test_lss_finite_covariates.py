"""Non-finite values, unhandled blanks, and non-numeric text in numeric columns raise ``ValueError`` naming the column in ``SuperLSS`` and ``SuperGLM``."""

from functools import partial

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import (
    Categorical,
    FactorSmooth,
    GammaLS,
    Numeric,
    Piecewise,
    Polynomial,
    Spline,
    SuperLSS,
    term,
)
from superglm.distributional.posterior import posterior_predictive
from superglm.features.spline import CubicRegressionSpline
from superglm.model import input_validation

N = 300
X = pd.DataFrame(
    {
        "x": np.linspace(0.0, 20.0, N),
        "z": np.tile([-1.0, 0.0, 1.0], N // 3),
        "g": np.tile(["a", "a", "b", "b"], N // 4),
    }
)
Y = np.exp(5.0 + 0.3 * np.sin(X["x"] / 4.0)) * np.tile([0.5, 0.8, 1.2, 1.5, 1.0], N // 5)
REFUSED = "X column 'x' must contain only finite values"


def _stated():
    return Spline(knots=[5.0, 10.0, 15.0], boundary=(0.0, 20.0))


def _with(bad, row=2):
    return X.assign(x=np.where(np.arange(N) == row, bad, X["x"]))


def _model(*terms, **options):
    family = GammaLS()
    return SuperLSS(family, family.mean(*terms), family.scale(), **options)


def _surface():
    a, b = sg.s("x", knots=[5.0, 10.0, 15.0], boundary=(0.0, 20.0)), sg.s("z", k=5)
    return [a, b, sg.interaction(a, b)]


TERMS = {
    "a curve": lambda: [term("x", _stated())],
    "a line": lambda: [term("x", Numeric())],
    "a polynomial": lambda: [term("x", Polynomial(degree=2))],
    "a line with corners": lambda: [term("x", Piecewise([7.0, 14.0]))],
    "a surface": _surface,
    "a curve for each level": lambda: [sg.interaction(FactorSmooth("x", group="g", basis="fs"))],
}


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan, None])  # None: a column of objects
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("terms", TERMS.values(), ids=TERMS)
def test_a_fit_refuses_it_by_name(terms, discrete, bad):
    """Fitting on NaN, None or infinite numeric inputs raises ValueError naming the column."""
    with pytest.raises(ValueError, match=REFUSED):
        _model(*terms(), discrete=discrete).fit_reml(_with(bad), Y)


@pytest.fixture(scope="module")
def fitted():
    family = GammaLS()
    model = SuperLSS(
        family,
        family.mean(term("x", Spline(k=6)), term("z", Numeric())),
        family.scale(term("x", Numeric())),
    )
    return model.fit_reml(X, Y)


READERS = {
    "predict": lambda m, X: m.predict(X),
    "predict one row": lambda m, X: m.predict(X.iloc[[2]]),
    "predict_link": lambda m, X: m.predict_link(X, se_fit=True),
    "predict_parameters": lambda m, X: m.predict_parameters(X),
    "predict_cdf": lambda m, X: m.predict_cdf(X, 100.0),
    "predict_pdf": lambda m, X: m.predict_pdf(X, 100.0),
    "predict_mean_excess": lambda m, X: m.predict_mean_excess(X, 100.0),
    "predict_quantile": lambda m, X: m.predict_quantile(X, 0.5),
    "residuals": lambda m, X: m.residuals(X, Y),
    "residual_set": lambda m, X: m.residual_set(X, Y),
    "check": lambda m, X: m.check(X, Y, "z"),
    "check_2d": lambda m, X: m.check_2d(X, Y, "z", "g"),
    "actual_expected": lambda m, X: m.actual_expected(X, Y, "z"),
    "calibration": lambda m, X: m.calibration(X, Y),
    "scores": lambda m, X: m.scores(X, Y),
    "compare": lambda m, X: m.compare(m, X, Y),
    "posterior_bounds": lambda m, X: m.posterior_bounds(X, "mean", n_draws=20),
    "posterior_predictive": lambda m, X: m.posterior_predictive(X, 5),
    "risk_curves": lambda m, X: m.risk_curves(X.iloc[2], "z"),
    "distribution_curve": lambda m, X: m.distribution_curve(X.iloc[[2]]),
    "parameter_spread": lambda m, X: m.parameter_spread(X, threshold=100.0),
    "portfolio": lambda m, X: m.portfolio(X),
    "rating_table_payload": lambda m, X: m.rating_table_payload(X),
}


@pytest.mark.parametrize("bad", [np.inf, np.nan])
@pytest.mark.parametrize("reader", READERS.values(), ids=READERS)
def test_every_reader_of_rows_refuses_it_by_name(fitted, reader, bad):
    """Every scoring, diagnostic and rating-table method refuses non-finite numeric rows by column name."""
    with pytest.raises(ValueError, match=REFUSED):
        reader(fitted, _with(bad))


def test_a_term_drawn_over_an_infinite_range_is_refused_by_name(fitted):
    """term_inference rejects an X_train frame containing infinite numeric values by column name."""
    with pytest.raises(ValueError, match=REFUSED):
        fitted.term_inference("mean", "x", X_train=_with(np.inf))


@pytest.mark.parametrize("engine", ["glm", "lss"])
@pytest.mark.parametrize("terms", TERMS.values(), ids=TERMS)
def test_a_text_is_read_as_the_number_it_spells(terms, engine):
    """Numeric strings predict as the finite numbers they spell; ``"inf"``, ``"nan"``, and non-numeric text raise ``ValueError`` naming the column at fit and prediction."""

    def declared():
        if engine == "lss":
            return _model(*terms())
        return sg.SuperGLM(family="gamma", selection_penalty=0.0, terms=terms())

    fit = declared().fit_reml(X, Y)
    for word in ("inf", "nan", "unknown", ""):
        texts = _with(word)  # np.where casts the column to strings.
        for read in (partial(declared().fit_reml, y=Y), fit.predict, fit.predict_link):
            with pytest.raises(ValueError, match="X column 'x' must contain only"):
                read(texts)
    np.testing.assert_array_equal(fit.predict(texts[3:]), fit.predict(X[3:]))


def test_a_reader_in_chunks_checks_a_column_once(fitted, monkeypatch):
    """Chunked scoring validates each numeric column once per frame rather than once per chunk.

    If this fails, large chunked scoring calls repeatedly scan the full column.
    """
    read, check = [], input_validation.validate_x_columns

    def counted(frame, columns, **options):
        read.extend(columns)
        return check(frame, columns, **options)

    monkeypatch.setattr(input_validation, "validate_x_columns", counted)
    rows = X.astype({"x": object})  # Object-dtype numbers go through validate_x_columns.
    posterior_predictive(fitted._require_fitted(), rows, 5, chunk_rows=25)
    assert read == ["x"]


class _Own(CubicRegressionSpline):
    """Custom spline subclass that maps infinite values to the start of its range."""

    def transform(self, x):
        return super().transform(np.where(np.isinf(x), 0.0, x))

    def score(self, x, beta):
        return super().score(np.where(np.isinf(x), 0.0, x), beta)


@pytest.mark.pins_behaviour
def test_what_reads_no_number_there_is_left_alone():
    """Pin inputs that remain accepted: zero-weight rows, Categorical levels and custom term classes."""
    weight = np.where(np.arange(N) == 2, 0.0, 1.0)
    held = _model(term("x", _stated())).fit_reml(_with(np.inf), Y, sample_weight=weight)
    clean = _model(term("x", _stated())).fit_reml(X, Y, sample_weight=weight)
    np.testing.assert_array_equal(held.predict(X), clean.predict(X))
    tables = [held.rating_table_payload(rows, weight).blocks() for rows in (_with(np.nan), X)]
    pd.testing.assert_frame_equal(*(blocks["mean:x"].table for blocks in tables))

    numbered = X.assign(q=np.tile([1.0, 2.0, np.inf], N // 3))
    by_level = _model(term("q", Categorical())).fit(numbered, Y)
    means = pd.Series(Y).groupby(numbered["q"]).mean()
    np.testing.assert_allclose(by_level.predict(numbered[:3]), means.to_numpy(), rtol=1e-6)

    own = _model(term("x", _Own(n_knots=3))).fit_reml(X, Y)
    np.testing.assert_array_equal(own.predict(_with(np.inf))[2], own.predict(X)[0])
