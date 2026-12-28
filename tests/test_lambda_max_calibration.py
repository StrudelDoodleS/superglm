"""compute_lambda_max must agree with the solver's own zeroing threshold.

The block-coordinate solver zeroes a group when ``||grad_g|| <= lambda1 * w_g``
(``pirls.py`` radial threshold and ``GroupLasso.prox_group``), where ``grad_g``
is the unnormalised score ``-X_g' W r``.  ``compute_lambda_max`` must therefore
return the smallest ``lambda1`` that zeroes every penalised group on the same
scale -- no row-count normalisation, and including the family's score factor for
non-canonical links.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    GroupElasticNet,
    GroupLasso,
    NegativeBinomial,
    Numeric,
    SuperGLM,
)
from superglm.features.spline import Spline
from superglm.model.base import compute_lambda_max


def _frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
        }
    )


def _model(family):
    return SuperGLM(
        family=family,
        selection_penalty=0.0,
        penalty="group_lasso",
        features={name: Spline(kind="ps", k=6) for name in ("a", "b", "c")},
    )


def _active_group_count(family, frame, response, weights, lambda1):
    fitted = SuperGLM(
        family=family,
        selection_penalty=lambda1,
        penalty="group_lasso",
        features={name: Spline(kind="ps", k=6) for name in ("a", "b", "c")},
    ).fit(frame, response, sample_weight=weights)
    beta = fitted.result.beta
    return sum(1 for g in fitted._groups if float(np.linalg.norm(beta[g.sl])) > 1e-8)


@pytest.mark.parametrize("family", ["poisson", "gamma"])
def test_lambda_max_is_the_solver_zeroing_boundary(family):
    """Just above lambda_max everything zeroes; just below, something survives."""
    frame = _frame()
    rng = np.random.default_rng(1)
    weights = rng.uniform(0.5, 1.0, len(frame))
    signal = 0.6 * frame["a"].to_numpy() + 0.4 * frame["b"].to_numpy()
    if family == "poisson":
        response = rng.poisson(np.exp(-1.0 + signal)) / weights
    else:
        response = rng.gamma(shape=2.0, scale=np.exp(-1.0 + signal) / 2.0)

    model = _model(family)
    model._build_design_matrix(frame, response, weights, None)
    lambda_max = compute_lambda_max(model, np.asarray(response, dtype=float), weights)
    assert lambda_max > 0.0

    above = _active_group_count(family, frame, response, weights, lambda_max * 1.05)
    below = _active_group_count(family, frame, response, weights, lambda_max * 0.90)

    assert above == 0, (
        f"{family}: lambda_max={lambda_max:.6g} did not zero every group; "
        f"{above} still active at 1.05x"
    )
    assert below > 0, (
        f"{family}: lambda_max={lambda_max:.6g} is too large; nothing survives at 0.90x"
    )


def test_lambda_max_does_not_scale_with_row_count():
    """A row-count factor would make lambda_max drift with n on identical data."""
    small = _frame(n=2000, seed=3)
    large = pd.concat([small] * 4, ignore_index=True)

    values = []
    for frame in (small, large):
        rng = np.random.default_rng(4)
        weights = np.full(len(frame), 0.75)
        response = rng.poisson(np.exp(-1.0 + 0.5 * frame["a"].to_numpy())) / weights
        model = _model("poisson")
        model._build_design_matrix(frame, response, weights, None)
        values.append(compute_lambda_max(model, np.asarray(response, float), weights))

    # Replicating every row 4x scales the score by 4x, so lambda_max scales by 4x.
    # A stray 1/n would instead leave it unchanged.
    assert values[1] / values[0] == pytest.approx(4.0, rel=0.25), (
        f"lambda_max did not scale with total score mass: {values}"
    )


def test_sparse_group_lasso_alpha_zero_keeps_group_threshold():
    """Review finding: alpha=0 sparse-group lasso is pure group lasso, but
    compute_lambda_max returned 0.0 — silently disabling selection_penalty
    "auto" and collapsing fit_path to an all-zero lambda sequence."""
    frame = _frame(n=2000, seed=7)
    rng = np.random.default_rng(8)
    weights = rng.uniform(0.5, 1.0, len(frame))
    response = rng.poisson(np.exp(-1.0 + 0.6 * frame["a"].to_numpy())) / weights

    from superglm.penalties.sparse_group_lasso import SparseGroupLasso

    def build(penalty, **kwargs):
        model = SuperGLM(
            family="poisson",
            penalty=penalty,
            features={name: Spline(kind="ps", k=6) for name in ("a", "b", "c")},
            **kwargs,
        )
        model._build_design_matrix(frame, response, weights, None)
        return model

    sgl = build(SparseGroupLasso(lambda1=0.0, alpha=0.0))
    gl = build("group_lasso", selection_penalty=0.0)

    sgl_lmax = compute_lambda_max(sgl, np.asarray(response, dtype=float), weights)
    gl_lmax = compute_lambda_max(gl, np.asarray(response, dtype=float), weights)

    assert sgl_lmax > 0.0
    np.testing.assert_allclose(sgl_lmax, gl_lmax, rtol=1e-12)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("alpha", [0.35, 1.0])
def test_sparse_group_lambda_max_is_the_composite_kkt_boundary(alpha):
    """Pin the path's composite KKT boundary against ordinary sparse-group fits."""
    from superglm.penalties.sparse_group_lasso import SparseGroupLasso

    frame = _frame(n=2000, seed=11)
    rng = np.random.default_rng(12)
    weights = rng.uniform(0.5, 1.0, len(frame))
    response = rng.poisson(np.exp(-1.0 + 0.6 * frame["a"].to_numpy())) / weights

    probe = SuperGLM(
        family="poisson",
        penalty=SparseGroupLasso(lambda1=0.0, alpha=alpha),
        features={name: Spline(kind="ps", k=6) for name in ("a", "b", "c")},
    )
    # A positive path lambda uses the same spline coordinates as a positive
    # ordinary-fit lambda, even when the path's starting configuration is zero.
    path = probe.fit_path(frame, response, sample_weight=weights, n_lambda=1)
    lambda_max = path.lambda_seq[0]
    assert lambda_max > 0.0

    def active(lambda1):
        fitted = SuperGLM(
            family="poisson",
            penalty=SparseGroupLasso(lambda1=lambda1, alpha=alpha),
            features={name: Spline(kind="ps", k=6) for name in ("a", "b", "c")},
        ).fit(frame, response, sample_weight=weights)
        beta = fitted.result.beta
        return sum(1 for g in fitted._groups if float(np.linalg.norm(beta[g.sl])) > 1e-8)

    assert active(lambda_max * 1.05) == 0, f"alpha={alpha}: not all-zero above lambda_max"
    assert active(lambda_max * 0.90) > 0, f"alpha={alpha}: lambda_max too large"


@pytest.mark.parametrize(
    "family, left_alone", [("poisson", False), ("gamma", False), ("poisson", True)]
)
def test_auto_penalty_starts_from_the_null_with_its_offset_and_free_terms(family, left_alone):
    """A user fitting with ``selection_penalty="auto"`` alongside an offset or untargeted terms would get a miscalibrated starting penalty if ``lambda_max`` were read at the plain weighted mean instead of the null fit (Yang and Hastie 2024, section 3.5)."""
    rng = np.random.default_rng(5)
    n = 4000
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "f": rng.integers(0, 5, n).astype(str),
        }
    )
    exposure = rng.uniform(0.05, 1.0, n)
    mean = exposure * np.exp(-2.0 + 0.3 * X["a"] + 0.8 * (X["f"] == "1"))
    y = rng.poisson(mean) if family == "poisson" else rng.gamma(2.0, mean / 2.0)
    targeted = ["a", "b"] if left_alone else ["a", "b", "f"]

    def fit(strength):
        return SuperGLM(
            family=family,
            features={"a": Spline(kind="ps", k=6), "b": Numeric(), "f": Categorical()},
            penalty=GroupLasso(lambda1=strength, features=targeted if left_alone else None),
        ).fit(X, y, offset=np.log(exposure))

    def kept(model):
        groups = [group for group in model._groups if group.feature_name in targeted]
        return sum(np.linalg.norm(model.result.beta[group.sl]) > 1e-7 for group in groups)

    largest = 10.0 * fit("auto")._selection_penalty_fitted
    assert kept(fit(1.02 * largest)) == 0
    assert kept(fit(0.95 * largest)) > 0


def test_a_ridge_only_penalty_says_auto_has_no_strength_to_start_from():
    """A user passing ``GroupElasticNet(alpha=0)`` to ``fit()`` with ``"auto"`` or to ``fit_path()`` without ``lambda_seq`` would silently receive an unpenalised fit without being told that pure ridge zeroes no term."""
    frame = _frame(n=200)
    y = np.random.default_rng(1).poisson(1.0, 200)
    for call in ("fit", "fit_path"):
        strength = {"lambda1": "auto"} if call == "fit" else {}
        model = SuperGLM(
            family="poisson",
            penalty=GroupElasticNet(alpha=0.0, **strength),
            features={"a": Spline(kind="ps", k=6)},
        )
        with pytest.warns(UserWarning, match="pure ridge"):
            getattr(model, call)(frame, y)
        with warnings.catch_warnings():  # Explicit lambda_seq needs no lambda_max.
            warnings.simplefilter("error")
            model.fit_path(frame, y, lambda_seq=[2.0, 1.0])


@pytest.mark.parametrize("free", [False, True])
def test_auto_penalty_is_read_at_the_size_the_fit_ends_with(free):
    """A user combining ``NegativeBinomial("auto")`` with ``selection_penalty="auto"`` or ``fit_path()`` would get a penalty calibrated at size 1 (116 instead of 56) or an error instead of matching the fitted size."""
    rng = np.random.default_rng(509)
    X = pd.DataFrame({"x": rng.normal(size=2500), "z": rng.integers(0, 2, 2500)})
    exposure = rng.uniform(0.01, 2.0, 2500)
    mean = exposure * np.exp(1.0 + 0.65 * X["x"] + 0.5 * X["z"])
    y = rng.negative_binomial(0.4, 0.4 / (0.4 + mean)).astype(float)

    def model(theta, strength):
        features = {"x": Numeric(), "z": Numeric()} if free else {"x": Numeric()}
        penalty = GroupLasso(lambda1=strength, features=["x"])
        return SuperGLM(family=NegativeBinomial(theta), penalty=penalty, features=features)

    found = model("auto", "auto").fit(X, y, offset=np.log(exposure))
    typed = model(found.theta_, "auto").fit(X, y, offset=np.log(exposure))
    assert found.selection_penalty_ == pytest.approx(typed.selection_penalty_, rel=1e-6)
    path = model("auto", None)
    strengths = path.fit_path(X, y, offset=np.log(exposure), n_lambda=3).lambda_seq
    typed = model(path.theta_, "auto").fit(X, y, offset=np.log(exposure))
    assert strengths[0] == pytest.approx(10.0 * typed.selection_penalty_, rel=1e-6)
