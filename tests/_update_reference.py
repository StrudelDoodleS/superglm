"""Terms for the tests of ``SuperGLM.update``, and what they hold it to: one ``fit_reml``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import interaction, s, term

CLOSE = 1e-6
KNOTS = {"knots": [0.2, 0.4, 0.6, 0.8], "boundary": (0, 1)}


def curve(column, **options):
    return s(column, **{**KNOTS, **options})


def pair(first, second, *rest):
    return [first, second, interaction(first, second), *rest]


def slopes(first, number, *others):
    """Everything given, and the number's slope along or beside each of the others."""
    every = [first, *others]
    return [first, number, *others, *(interaction(each, number) for each in every)]


def poly(column, degree, **options):
    return term(column, sg.Polynomial(degree, **options))


def number(column, **options):
    return term(column, sg.Numeric(**options))


def ordered(*specials, column="o", **options):
    order = ["lo", "mid", "hi", "top"]
    return term(
        column, sg.OrderedCategorical(order=order, base="mid", specials=[*specials], **options)
    )


def table(found):
    """Every row of the coefficient table: value, error, p-values and degrees of freedom."""
    names = ("coef", "se", "p", "wald_p", "wald_chi2", "edf", "ref_df")
    rows = [[getattr(row, name, None) for name in names] for row in found.summary()._coef_rows]
    return np.array(rows, dtype=np.float64)


def assert_same(found, expected, at, offset=None):
    """Assert that everything a user reads of two fits agrees, in standard errors or relative."""
    read = {} if offset is None else {"offset": offset}
    mean, error = expected.predict_link(at, se_fit=True, **read)
    its_mean, its_error = found.predict_link(at, se_fit=True, **read)
    np.testing.assert_allclose(its_error, error, rtol=CLOSE)  # Withheld on the same rows, too.
    assert np.nanmax(np.abs(its_mean - mean) / error) < CLOSE
    intervals = [each.mean_interval(at, **read).to_numpy(float) for each in (found, expected)]
    assert np.nanmax(np.abs(intervals[0] - intervals[1])[:, :3] / error[:, None]) < CLOSE
    np.testing.assert_allclose(table(found), table(expected), rtol=CLOSE, atol=1e-9)
    for name in dict.fromkeys(group.feature_name for group in expected._groups):
        assert_same_curve(found.term_inference(name), expected.term_inference(name))
    relativities = found.relativities()
    for name, frame in expected.relativities().items():
        pd.testing.assert_frame_equal(relativities[name], frame, rtol=CLOSE, atol=CLOSE)
    for name in ("phi", "effective_df", "deviance"):
        assert getattr(found.result, name) == pytest.approx(getattr(expected.result, name), CLOSE)
    ours, theirs = found._fit_stats, expected._fit_stats
    for name in ("log_likelihood", "null_log_likelihood", "explained_deviance", "n_obs"):
        assert getattr(ours, name) == pytest.approx(getattr(theirs, name), CLOSE)
    shared, its = expected._shared_noise, found._shared_noise
    assert (shared is None) == (its is None)
    if shared is not None:
        assert its.factors == pytest.approx(shared.factors, CLOSE)
        assert its.carried == pytest.approx(shared.carried, CLOSE)


def assert_same_curve(found, expected):
    """Assert that two terms' curves and bands agree in units of the curve's largest error."""
    for name in ("log_relativity", "se_log_relativity", "ci_lower", "ci_upper"):
        ours, theirs = getattr(found, name, None), getattr(expected, name, None)
        if isinstance(theirs, np.ndarray):
            size = np.nanmax(np.append(getattr(expected, "se_log_relativity", 1.0), 1e-9))
            np.testing.assert_allclose(ours, theirs, rtol=CLOSE, atol=CLOSE * size)
