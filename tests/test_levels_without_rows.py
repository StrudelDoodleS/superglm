"""Levels with no positive-weight training rows show blank standard errors in every table.

Because the fit holds such a level fixed (a ``Categorical`` level at the base,
an ``OrderedCategorical`` special at zero contribution), no data determine it;
if these tests fail, a user sees a misleading zero or small standard error for
a level with no observations.
"""

import functools
import pickle
import warnings

import numpy as np
import openpyxl
import pandas as pd
import pytest

from superglm import (
    Categorical,
    GammaLS,
    NegativeBinomialLS,
    Numeric,
    OrderedCategorical,
    Polynomial,
    Spline,
    SuperGLM,
    SuperLSS,
    s,
    term,
)
from superglm.editor import edit
from superglm.editor.payloads import session_payload

LEVELS = list("abcdef")
CURVES = {"ordered": lambda: Spline(k=5), "ordered_polynomial": lambda: Polynomial(degree=2)}
KINDS = ["categorical", *CURVES]


def _town(kind, *, declared=True):
    """Return a factor with ``z`` declared as an unobserved level, or omitted."""
    if kind == "categorical":
        return Categorical(base="a", levels=[*LEVELS, "z"] if declared else LEVELS)
    special = {"specials": ["z"]} if declared else {}
    return OrderedCategorical(order=LEVELS, basis=CURVES[kind](), **special)


@functools.cache
def _book():
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"x": rng.uniform(0, 1, 1500), "town": rng.choice(LEVELS, 1500)})
    mean = np.exp(
        1 + np.sin(4 * X["x"]) + X["town"].map(dict(zip(LEVELS, np.linspace(-0.4, 0.4, 6))))
    )
    return X, rng.poisson(mean).astype(float), rng.gamma(3, mean / 3)


@functools.cache
def _glm(kind, declared=True, discrete=False):
    X, counts, _ = _book()
    model = SuperGLM(
        family="poisson",
        features={"x": Spline(k=8), "town": _town(kind, declared=declared)},
        discrete=discrete,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return model.fit_reml(X, counts)


@functools.cache
def _lss(kind, declared=True, discrete=False):
    X, _, sizes = _book()
    town = term("town", _town(kind, declared=declared))
    gamma = GammaLS()
    model = SuperLSS(gamma, gamma.mean(s("x", k=8), town), gamma.scale(), discrete=discrete)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return model.fit_reml(X, sizes)


def _charged(model):
    """Return each level's predicted log mean in table order, with ``z`` last."""
    rows = pd.DataFrame({"x": 0.5, "town": [*LEVELS, "z"]})
    return np.log(np.asarray(model.predict(rows), dtype=float))


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_superglm_blanks_the_error_of_a_level_without_rows(kind, discrete):
    """Unobserved levels show NaN standard errors and intervals while keeping their predicted relativity.

    If this fails, a user sees a spurious precision for an empty level or shifted
    estimates for the observed levels.
    """
    model, without = _glm(kind, discrete=discrete), _glm(kind, declared=False, discrete=discrete)
    for centering in ("native", "mean"):
        table = model.relativities(with_se=True, centering=centering)["town"]
        shown = model.term_inference("town", centering=centering)
        assert list(table["level"]) == list(shown.levels) == [*LEVELS, "z"]
        for error in (table["se_log_relativity"], shown.se_log_relativity):
            assert np.isnan(np.asarray(error)[-1])
            assert np.all(np.isfinite(np.asarray(error)[:-1]))
        assert np.isnan(shown.ci_lower[-1]) and np.isnan(shown.ci_upper[-1])
        charged = _charged(model)
        effect = table["log_relativity"].to_numpy()
        np.testing.assert_allclose(effect - effect[0], charged - charged[0], atol=1e-10)
    native = model.relativities(with_se=True)["town"].iloc[:-1]
    never = without.relativities(with_se=True)["town"]
    for column in ("log_relativity", "se_log_relativity"):
        np.testing.assert_allclose(native[column], never[column], rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_superlss_blanks_the_error_of_a_level_without_rows(kind, discrete):
    """SuperLSS leaves standard errors and bands blank for unobserved levels without changing other levels' bands."""
    model, without = _lss(kind, discrete=discrete), _lss(kind, declared=False, discrete=discrete)
    shown = model.term_inference("mean", "town")
    never = without.term_inference("mean", "town")
    assert shown.levels == (*LEVELS, "z")
    for blank in ("se", "lower", "upper", "lower_simultaneous", "upper_simultaneous"):
        values = getattr(shown, blank)
        assert np.isnan(values[-1]), blank
        np.testing.assert_allclose(values[:-1], getattr(never, blank), rtol=1e-6, atol=1e-9)
    charged = _charged(model)
    np.testing.assert_allclose(shown.effect - shown.effect[0], charged - charged[0], atol=1e-10)


def test_a_factor_left_out_by_the_selection_penalty_blanks_it_too():
    """Even when a selection penalty drops the whole factor, an unobserved level keeps a blank standard error."""
    X, counts, _ = _book()
    terms = [term("town", _town("categorical")), term("x", Numeric())]
    model = SuperGLM(family="poisson", selection_penalty=1e5, terms=terms).fit(X, counts)
    table = model.relativities(with_se=True)["town"]
    assert np.all(table["log_relativity"] == 0.0)
    assert list(np.isnan(table["se_log_relativity"])) == [False] * 6 + [True]


def test_superlss_blanks_it_beside_a_level_without_a_claim():
    """In SuperLSS, both an unobserved level and a separated level show blank standard errors."""
    X, counts, _ = _book()
    family = NegativeBinomialLS()
    mean = family.mean(term("town", _town("categorical")), term("x", Numeric()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = SuperLSS(family, mean, family.theta()).fit(X, counts * (X["town"] != "f"))
    assert list(np.isnan(model.term_inference("mean", "town").se)) == [False] * 5 + [True] * 2


@pytest.mark.parametrize("kind", KINDS)
def test_the_summary_prints_no_error_for_a_level_without_rows(kind):
    """Pinned unobserved levels display dashes rather than a standard error or ``ref`` in summary tables.

    If this fails, ``summary()`` or ``metrics().summary()`` labels an unobserved
    level like the base reference level.
    """
    model = _glm(kind)
    X, counts, _ = _book()
    for summary in (model.summary(), model.metrics(X, counts).summary()):
        line = next(line for line in str(summary).splitlines() if "town[z]" in line)
        name, fit, _, *rest = line.strip("║ ").split()
        assert (name, fit) == ("town[z]", "pinned")
        assert set(rest) == {"---"}
        row = next(row for row in summary._repr_html_().split("<tr") if "town[z]" in row)
        assert ">ref<" not in row and row.count(">---<") >= 5


@pytest.mark.parametrize("kind", KINDS)
def test_a_summary_saved_beside_a_level_without_rows_is_formed_again(kind):
    """Unpickling a model with a stale cached summary rebuilds it when a pinned level is present.

    If this fails, loading a model saved by an older release keeps displaying the
    old standard error for an unobserved level.
    """
    model = pickle.loads(pickle.dumps(_glm(kind)))
    fresh = str(model.summary())
    model._summary_cache = dict.fromkeys(model._summary_cache, "what 0.45.0 printed")
    assert str(pickle.loads(pickle.dumps(model)).summary()) == fresh


def test_the_workbook_leaves_the_error_of_a_special_without_rows_empty(tmp_path):
    """Exported workbooks leave error and interval cells empty for an unobserved ordered special.

    If this fails, the ``Model Summary`` sheet shows a fabricated error for a
    special level with no rows.
    """
    X, counts, _ = _book()
    _glm("ordered").export_rating_tables(tmp_path / "book.xlsx", X, counts)
    sheet = openpyxl.load_workbook(tmp_path / "book.xlsx", read_only=True)["Model Summary"]
    rows = list(sheet.iter_rows(values_only=True))
    head = next(row for row in rows if "Std Error" in row)
    special = dict(zip(head, next(row for row in rows if row[0] == "town[z]"), strict=True))
    assert special["Estimate"] is not None
    assert [special[name] for name in ("Std Error", "CI Lower", "CI Upper")] == [None] * 3


@pytest.mark.parametrize("kind", ["categorical", "ordered"])
@pytest.mark.parametrize("which", ["SuperGLM", "SuperLSS"])
def test_the_editor_draws_no_interval_at_a_level_without_rows(which, kind):
    """The editor omits confidence interval bounds for an unobserved level in both SuperGLM and SuperLSS."""
    X, counts, sizes = _book()
    model, y, name = (
        (_glm(kind), counts, "town") if which == "SuperGLM" else (_lss(kind), sizes, "mean:town")
    )
    shown = session_payload(edit(model, train_data=(X, y)))[name]
    assert shown["ci_lower_y"][-1] is None and shown["ci_upper_y"][-1] is None
    assert None not in shown["ci_lower_y"][:-1] and None not in shown["ci_upper_y"][:-1]
