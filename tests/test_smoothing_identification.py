"""A REML fit with about as many coefficients as observations says its smoothing may not be
identified (``SmoothingIdentificationWarning``).

The fixtures are ``test_reml_plateau_start``'s: nine selected P-splines, 81 slopes and an
intercept, so 82 coefficients.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.model_selection import KFold

from superglm import SmoothingIdentificationWarning, Tweedie, cross_validate, families
from superglm.reml.identified import WeakIdentificationWarning
from tests.test_reml_plateau_start import _held_model, _model, _rows, _tweedie_rows

_NOTE = (
    "The model has 82 coefficients for {n} observations, so the data may not determine its "
    "smoothing: different starts of the smoothing search can give different fits, and their "
    "predictions away from the training rows can differ widely. Use fewer or simpler terms, "
    "fix the smoothing parameters, or fit more rows."
)


def _notes(call) -> list[str]:
    """The ``SmoothingIdentificationWarning`` messages ``call()`` raises, in order."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught if w.category is SmoothingIdentificationWarning]


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_a_fit_warns_from_as_many_coefficients_as_observations(discrete):
    """82 coefficients on 82 Gaussian rows warn once, on both routes, and record the counts
    in ``diagnostics()`` and the REML profile; on 83 rows the fit is silent and records
    nothing. The warning is a ``WeakIdentificationWarning``, so filters on that class
    reach it. Mutations: the comparison moved by one either way.
    """
    assert issubclass(SmoothingIdentificationWarning, WeakIdentificationWarning)
    X, y = _rows(1008, 82)
    model = _model(discrete=discrete)
    assert _notes(lambda: model.fit_reml(X, y)) == [_NOTE.format(n=82)]
    recorded = {"coefficients": 82, "observations": 82.0, "note": _NOTE.format(n=82)}
    assert model.diagnostics()["_model"]["smoothing_identification"] == recorded
    assert model._reml_profile["reml_smoothing_identification"] == recorded

    X, y = _rows(1008, 83)
    model = _model(discrete=discrete)
    assert _notes(lambda: model.fit_reml(X, y)) == []
    assert "smoothing_identification" not in model.diagnostics()["_model"]
    assert "reml_smoothing_identification" not in model._reml_profile


def test_a_known_scale_fit_warns_and_a_fit_with_fixed_smoothing_does_not():
    """The warning is about the data and the smoothing search, whatever the family: a
    Poisson fit (scale known) on 50 rows warns. With every smoothing parameter fixed
    nothing is searched, and the same fit is silent. Mutations: the plateau's scale
    condition required; the estimated-component condition dropped.
    """
    X, y = _rows(1008, 50)
    counts = np.random.default_rng(1).poisson(np.exp(0.3 * y)).astype(float)
    assert _notes(lambda: _model("poisson").fit_reml(X, counts)) == [_NOTE.format(n=50)]
    assert _notes(lambda: _held_model("poisson", 9, 1.0).fit_reml(X, counts)) == []


def test_the_count_is_of_likelihood_units_not_rows():
    """100 rows of which 40 carry prior weight are 40 observations, and warn; 50 rows with
    frequency weights of 3 are 150 observations, and are silent. Mutation: counting rows.
    """
    X, y = _rows(1008, 100)
    weight = np.ones(100)
    weight[:60] = 0.0
    model = _model(discrete=True)
    assert _notes(lambda: model.fit_reml(X, y, sample_weight=weight)) == [_NOTE.format(n=40)]

    X, y = _rows(1008, 50)
    model = _model(weight_semantics="frequency")
    assert _notes(lambda: model.fit_reml(X, y, sample_weight=np.full(50, 3.0))) == []


def test_a_power_search_warns_once_for_the_fit_it_returns():
    """``estimate_p``'s candidate fits are ranked and discarded (``_discarded_fit``); only
    the fit it returns warns. Mutation: warning on every finalized fit (eight warnings).
    """
    X, y = _tweedie_rows(1001)
    model = _model(Tweedie(1.5))
    call = lambda: model.estimate_p(X, y, fit_mode="reml", p_bounds=(1.35, 1.65), xatol=0.05)  # noqa: E731
    assert _notes(call) == [_NOTE.format(n=50)]


def test_cross_validation_warns_for_the_folds_it_returns_alone():
    """Each of three 33- or 34-row folds warns when ``cross_validate`` returns its
    estimator; folds it scores and drops (``_scored_only``) are silent. Mutation:
    warning on scored-only folds.
    """
    X, y = _rows(1008, 50)
    kept = _notes(
        lambda: cross_validate(
            _model(), X, y, cv=KFold(3), fit_mode="fit_reml", return_estimators=True
        )
    )
    assert kept == [_NOTE.format(n=33), _NOTE.format(n=33), _NOTE.format(n=34)]
    assert _notes(lambda: cross_validate(_model(), X, y, cv=KFold(3), fit_mode="fit_reml")) == []


def test_an_nb2_theta_alternation_warns_once(monkeypatch):
    """Automatic NB2 theta finalizes a REML fit at each theta and keeps the last; the
    warning is held with the weak-identification disclosure and made once, for the fit
    it publishes. Mutation: warning at each finalize.
    """
    from superglm.model import fit_ops

    finalized: list[int] = []
    finalize = fit_ops.finalize_reml_fit
    monkeypatch.setattr(
        fit_ops,
        "finalize_reml_fit",
        lambda *args, **kwargs: finalized.append(1) or finalize(*args, **kwargs),
    )
    X, y = _rows(1008, 50)
    counts = np.random.default_rng(2).poisson(np.exp(1.0 + 0.3 * y)).astype(float)
    model = _model(families.nb2(theta="auto"), discrete=True)
    assert _notes(lambda: model.fit_reml(X, counts)) == [_NOTE.format(n=50)]
    assert len(finalized) >= 2  # the alternation replaced a fit
