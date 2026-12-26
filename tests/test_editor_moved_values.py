"""Check that editing a value or level in the editor moves predictions at that value alone."""

from __future__ import annotations

import functools
import io

import joblib
import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    GammaLS,
    Numeric,
    OrderedCategorical,
    Piecewise,
    Polynomial,
    RandomEffect,
    Spline,
    SuperGLM,
    SuperLSS,
    term,
)
from superglm.editor import edit
from superglm.editor.errors import EditorValueError
from superglm.editor.terms import _TERM_TYPES

_BANDS = ["1", "2", "3", "4"]
_CURVE = Spline(kind="cr", k=4)
# The editor's term kinds, each as a model declares it, and the column it reads.
_DECLARED = {
    "spline": ("x", Spline(k=6)),
    "ordered": ("band", OrderedCategorical(order=_BANDS, basis=_CURVE)),
    "categorical": ("area", Categorical(base="first", unseen="base")),
    "piecewise": ("x", Piecewise(breaks=[3.0, 6.0])),
    "polynomial": ("x", Polynomial(degree=2)),
    "numeric": ("x", Numeric()),
    "random effect": ("area", RandomEffect()),
    "ordered with a special": (
        "marked",
        OrderedCategorical(order=_BANDS, specials=["none"], basis=_CURVE),
    ),
}


@functools.cache
def _book():
    rng = np.random.default_rng(20261226)
    n = 600
    X = pd.DataFrame(
        {
            "x": rng.uniform(0.0, 10.0, n),
            "area": rng.choice(list("ABCDE"), n),
            "band": rng.choice(_BANDS, n),
            "marked": rng.choice([*_BANDS, "none"], n),
        }
    )
    area = X["area"].map(dict(zip("ABCDE", [0.0, 0.5, -0.4, 0.3, -0.2], strict=True)))
    mean = np.exp(1.0 + 0.3 * np.sin(X["x"]) + area + 0.4 * (X["marked"] == "none"))
    return X, rng.gamma(4.0, mean / 4.0)


@functools.cache
def _fitted(library, kind):
    """Return a fitted one-term model and its editor term key."""
    column, spec = _DECLARED[kind]
    X, y = _book()
    if library is SuperGLM:
        model = SuperGLM(family="gamma", features={column: spec}, selection_penalty=0.0)
        return model.fit_reml(X, y), column
    family = GammaLS()
    model = SuperLSS(family, family.mean(term(column, spec)), family.scale())
    return model.fit_reml(X, y), f"mean:{column}"


def _quotes(model, column, values):
    X, _ = _book()
    rows = pd.concat([X.iloc[[0]]] * len(values), ignore_index=True)
    rows[column] = list(values)
    return np.asarray(model.predict(rows))


@pytest.mark.parametrize("kind", dict.fromkeys([*_TERM_TYPES, *_DECLARED]))
@pytest.mark.parametrize("library", [SuperGLM, SuperLSS])
def test_a_moved_value_moves_its_own_quotes_as_drawn(library, kind):
    """Moving a value or level of a term would fail, shift untouched values, or move
    predictions for levels the fit never saw instead of applying the drawn ratio at that value alone.
    """
    model, key = _fitted(library, kind)
    column = _DECLARED[kind][0]
    session = edit(model, train_data=_book())
    shown = session.terms[key]
    last = shown.size - 1  # The special level, where there is one.
    at = {last, min(1, last)} if shown.levels else {shown.size // 3}
    session.set_values(key, list(at), [shown.edited_log_effect[i] + 0.1 for i in at])
    shown = session.terms[key]
    values, drawn = shown.x, shown.edited_log_effect - shown.original_log_effect
    if shown.levels:
        values = shown.levels
        assert np.count_nonzero(np.abs(drawn) > 1e-12) == len(at)
        if column == "area":
            values, drawn = [*values, "never seen"], np.append(drawn, 0.0)
    elif shown.size == 1:  # A slope.
        values = np.array([1.0, 5.0])
        drawn = drawn * values

    ratio = _quotes(session.to_model(), column, values) / _quotes(model, column, values)

    np.testing.assert_allclose(ratio, np.exp(drawn), rtol=1e-9)


@pytest.mark.parametrize("library", [SuperGLM, SuperLSS])
def test_a_moved_random_effect_level_is_the_same_in_every_export(library):
    """Exporting a model with an edited random effect would fail, or produce a saved model,
    rating table or reopened session whose predictions for unseen levels disagree with the editor.
    """
    model, key = _fitted(library, "random effect")
    session = edit(model, train_data=_book())
    session.select_levels(key, ["B", "C"])
    session.shift(key, np.log(1.05))
    widget = session.widget()
    try:
        saved = joblib.load(io.BytesIO(widget._export_bytes("joblib").data))
        assert widget._export_bytes("xlsx").data
        rows = widget._rating_table(key)["rows"]
    finally:
        widget.close()
    levels = [*"ABCDE", "never seen"]
    expected = _quotes(model, "area", levels) * [1.0, 1.05, 1.05, 1.0, 1.0, 1.0]

    np.testing.assert_allclose(_quotes(saved, "area", levels), expected, rtol=1e-12)
    # The workbook's last row is any other level.
    factors = np.array([row[1] for row in rows])
    np.testing.assert_allclose(factors / factors[-1], expected / expected[-1], rtol=1e-12)
    reopened = edit(saved, train_data=_book())
    np.testing.assert_allclose(
        reopened.terms[key].edited_log_effect, session.terms[key].edited_log_effect, atol=1e-12
    )
    np.testing.assert_allclose(_quotes(reopened.to_model(), "area", levels), expected, rtol=1e-12)


@pytest.mark.filterwarnings("ignore:.*effective training rows")
@pytest.mark.parametrize("specials", [["none", "lost"], ["lost"]])
def test_a_special_level_without_rows_has_no_coefficient_to_edit(specials):
    """Moving a special level that had no training rows would appear to succeed on the chart
    while leaving its prediction unchanged instead of refusing the edit.
    """
    X, y = _book()
    column = "marked" if "none" in specials else "band"
    family = GammaLS()
    spec = OrderedCategorical(order=_BANDS, specials=specials, basis=_CURVE)
    model = SuperLSS(family, family.mean(term(column, spec)), family.scale()).fit_reml(X, y)
    session = edit(model, train_data=(X, y))
    session.select_levels(f"mean:{column}", ["lost"])
    session.shift(f"mean:{column}", 0.1)
    with pytest.raises(EditorValueError, match=r"\['lost'\]"):
        session.to_model()
