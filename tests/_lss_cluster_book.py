"""Shared synthetic clustered dataset and fit helpers for ``SuperLSS`` ``cluster=`` tests."""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import pandas as pd
import pytest

import superglm as sg

LABELS = 30


def _book(seed=1, *, labels=LABELS, rows=12):
    """Simulate clustered Gaussian rows sharing mean and spread noise across ``labels`` clusters.

    ``day`` is constant per cluster, ``row`` varies per row and ``kind`` is a 3-level factor.
    """
    rng = np.random.default_rng(seed)
    label = np.repeat(np.arange(labels), rows)
    count = len(label)
    frame = pd.DataFrame(
        {
            "label": label,
            "day": rng.random(labels)[label],
            "row": rng.random(count),
            "kind": rng.choice(list("abc"), count),
        }
    )
    shift, rough = rng.standard_normal(labels)[label], np.exp(0.4 * rng.standard_normal(labels))
    noise = 0.6 * shift + 0.8 * rng.standard_normal(count) * rough[label]
    y = np.sin(6 * frame["day"]) + 0.5 * np.cos(5 * frame["row"]) + noise
    return frame, y.to_numpy()


def _curves(k=6):
    return [sg.s("day", k=k), sg.s("row", k=k)]


def _model(*, cluster="label", location=None, scale=None, **options):
    location = _curves() if location is None else location
    scale = _curves() if scale is None else scale
    law = sg.GaussianLS()
    return sg.SuperLSS(law, location=location, scale=scale, cluster=cluster, **options)


def _fit(frame, y, *, method="fit_reml", weight=None, given=None, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _model(**options)
        return getattr(model, method)(frame, y, sample_weight=weight, lambdas=given)


def _noise(model):
    return model._model.fit_state.shared_noise


def _same(one, other, rtol=1e-6):
    """Assert that two fitted models match in smoothing parameters, coefficients and covariance."""
    assert one.smoothing_parameters_ == pytest.approx(dict(other.smoothing_parameters_), rel=rtol)
    size = np.sqrt(np.diag(other.covariance_))
    its, own = one.result_.coefficients, other.result_.coefficients
    np.testing.assert_allclose(its, own, atol=rtol * np.max(np.abs(own)))
    np.testing.assert_allclose(one.covariance_, other.covariance_, atol=rtol * np.max(size) ** 2)


@cache
def _fitted():
    frame, y = _book()
    return frame, y, _fit(frame, y), _fit(frame, y, cluster=None)
