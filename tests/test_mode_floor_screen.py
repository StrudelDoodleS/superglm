"""The certificate's floor screen (``mode_score._column_sum_screen``).

Before ``penalized_mode_residual`` forms a failing column's floor sums, a
Cauchy-Schwarz bound on them, from the column's spread formed once per design,
decides whether the floor can reach the bar and whether the weak test can
hold.  Where it decides, the sums are not formed; elsewhere they are, as
before.  Each test below fails under the named mutation (run by hand):

- a fit whose bounds decide forms no floor sums and is bit-identical to one
  that forms them all (mutation: no screen);
- the bounds are never below the sums, on states where Cauchy-Schwarz is
  tight and the weighted centre lies far from the column mean, and the screen
  never clears a weak column (mutations: the bound without its anchor term
  ``|c - m| sqrt(n)``; the bound halved; the weak screen without its
  weight-ratio test);
- control: where the floor binds or a column is weak, the sums are formed and
  decide as before.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import superglm.solvers.mode_score as mode_score
from superglm import Categorical, Numeric, Spline, SuperGLM
from superglm._roundoff import gamma
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, FactorSmoothGroupMatrix


def _floor_sum_columns(monkeypatch) -> list[int]:
    """Columns ``penalized_mode_residual`` forms floor sums for, recorded per call."""
    formed: list[int] = []
    real = mode_score.column_sums

    def recording(dm, columns, *args, **kwargs):
        if sys._getframe(1).f_code.co_name == "penalized_mode_residual":
            formed.append(len(columns))
        return real(dm, columns, *args, **kwargs)

    monkeypatch.setattr(mode_score, "column_sums", recording)
    return formed


def _fit() -> SuperGLM:
    rng = np.random.default_rng(7)
    n = 3_000
    frame = pd.DataFrame(
        {
            "a": rng.uniform(size=n),
            "b": rng.uniform(size=n),
            "c": rng.choice(list("pqrs"), n),
            "d": 40.0 + 5.0 * rng.normal(size=n),
        }
    )
    eta = -1.0 + np.sin(2 * np.pi * frame["a"]) + 0.5 * frame["b"] ** 2 + 0.02 * (frame["d"] - 40)
    y = rng.poisson(np.exp(eta + 0.3 * (frame["c"] == "p"))).astype(float)
    features = {"a": Spline(kind="ps", k=8), "b": Spline(kind="ps", k=8)}
    features.update(c=Categorical(), d=Numeric())
    model = SuperGLM(family="poisson", features=features, selection_penalty=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y)
    return model


def _outputs(model: SuperGLM) -> tuple:
    diagnostics = model.reml_diagnostics()
    lambdas = diagnostics["lambdas"]
    return (
        np.asarray(model.result.beta).tobytes(),
        float(model.result.intercept),
        tuple((key, float(lambdas[key])) for key in sorted(lambdas)),
        diagnostics["n_reml_iter"],
        diagnostics["termination_reason"],
        model._reml_profile["irls_iters"],
    )


def test_a_decided_floor_forms_no_column_sums(monkeypatch):
    """Mutation: no screen. The fit then forms every failing column's sums, to the same outputs."""
    formed = _floor_sum_columns(monkeypatch)
    screened = _outputs(_fit())
    assert formed == []
    monkeypatch.setattr(mode_score, "_column_sum_screen", lambda *args, **kwargs: None)
    exact = _outputs(_fit())
    assert sum(formed) > 0
    assert screened == exact


def _state(seed: int, weights: str):
    """A design whose second column's floor sum is tight under Cauchy-Schwarz.

    Dense columns ``N(0, 1)``, ``40 + 5 N(0, 1)`` and one on 5% of the rows,
    then an ``fs`` block: ``(1, u)`` on each of three levels.  The row score
    is ``+-(x_1 - m_1)``, so ``sum |x_1 - m_1| |s| = ||x_1 - m_1|| ||s||``.  ``weights``: ``"flat"`` (the weighted centre is the column
    mean), ``"skew"`` (weight 1e-3 below 45 on the second column, so its
    centre lies far from its mean) or ``"weak"`` (weight 1e-30 on the third
    column's rows, which leaves it weakly identified).
    """
    rng = np.random.default_rng(seed)
    n = 2_000
    x = np.column_stack(
        [
            rng.normal(size=n),
            40.0 + 5.0 * rng.normal(size=n),
            np.where(rng.uniform(size=n) < 0.05, rng.uniform(1.0, 2.0, size=n), 0.0),
        ]
    )
    w = {
        "flat": np.ones(n),
        "skew": np.where(x[:, 1] > 45.0, 1.0, 1e-3),
        "weak": np.where(x[:, 2] != 0.0, 1e-30, 1.0),
    }[weights]
    factor_smooth = FactorSmoothGroupMatrix(
        sp.csr_matrix(np.column_stack([np.ones(n), rng.uniform(size=n)])),
        rng.integers(0, 3, size=n).astype(np.intp),
        3,
        natural_map=np.eye(2),
        levels=("a", "b", "c"),
        repeated_penalty_components=(("wiggle", np.eye(2)),),
        factor_basis="fs",
    )
    dm = DesignMatrix([DenseGroupMatrix(x), factor_smooth], n=n, p=9)
    positive = np.ones(n, dtype=bool)
    mean_x, sum_w, diagonal = mode_score.weighted_column_centring(dm, w, positive)
    row_score = rng.choice([-1.0, 1.0], size=n) * np.abs(x[:, 1] - mean_x[1])
    eta_tilde = mode_score.centred_matvec(dm, np.linspace(0.05, 0.4, 9), mean_x)
    return dm, w, positive, mean_x, sum_w, diagonal, row_score, eta_tilde


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("weights", ["flat", "skew", "weak"])
def test_the_screen_bounds_the_column_sums(seed, weights):
    """Mutations: the bound without ``|c - m| sqrt(n)`` (red on ``skew``); halved (red on ``flat``); the weak screen without its weight-ratio test (red on ``weak``)."""
    dm, w, positive, mean_x, _, _, row_score, eta_tilde = _state(seed, weights)
    columns = np.arange(dm.p)
    absolute, predictor = np.abs(row_score), w * np.abs(eta_tilde)
    penalty = np.array([0.0, 2.0, 0.0, *[1.0] * 6])
    evaluation, represented, identified = mode_score._column_sum_screen(
        dm, columns, mean_x, absolute, predictor, w, positive, penalty, columns >= 0
    )
    sums = mode_score.column_sums(dm, columns, mean_x, (absolute, predictor, w), positive)
    assert np.all(evaluation >= sums[0]) and np.all(represented >= sums[1])
    weak = sums[2] + penalty <= gamma(dm.n) * float(np.max(w)) * sums[3]
    assert not np.any(identified & weak)
    # neither side is vacuous: the screen clears columns, and a weak one exists
    assert weak[2] if weights == "weak" else np.all(identified)


@pytest.mark.pins_behaviour
def test_an_open_floor_or_weak_test_forms_the_sums(monkeypatch):
    """Pins: where the bound leaves a decision open, the sums are formed and decide as before.

    A bar of 100 eps sits below the floor of 2,000 rows (``gamma_n`` alone is
    2.2e-13), so the floor binds; weight 1e-30 on a column's rows leaves it
    weakly identified.  Master forms the sums for every failing column too.
    """
    formed = _floor_sum_columns(monkeypatch)
    for weights, bar in (("flat", mode_score.mode_certification_bar(1e-30)), ("weak", 1e-8)):
        dm, w, positive, mean_x, sum_w, diagonal, row_score, eta_tilde = _state(3, weights)
        zeros = np.zeros(dm.p)
        formed.clear()
        residual = mode_score.penalized_mode_residual(
            dm=dm,
            row_score=row_score,
            fisher_weights=w,
            positive_prior=positive,
            mean_x=mean_x,
            centered_scale=np.sqrt(diagonal / sum_w),
            alpha=0.0,
            eta_tilde=eta_tilde,
            penalty_score=zeros,
            penalty_magnitude=zeros,
            penalty_curvature=zeros,
            sum_w=sum_w,
            bar=bar,
        )
        assert sum(formed) == int(np.count_nonzero(residual.relative[1:] > bar))
        if weights == "flat":
            assert residual.floor_binding
        else:
            assert residual.weak[2]
