"""Complete nested random-effect fits (fix D) against the dense ``gram`` backend.

The factor algebra is tested in ``test_nested_schur_factor.py`` and the
plumbing in ``test_nested_structured_plumbing.py``; this file runs whole
``SuperGLM`` fits on a make / model / variant chain beside a spline, a
categorical and a crossed random effect.  Section numbers refer to
``notes/research/2026-09-26-nested-random-effect-elimination.md``.

Where the tolerances come from.

- REML optimum.  The Newton engines stop when the projected gradient and the
  objective change are below ``tau (1 + |V|)`` with ``tau = REML_TOL``, so each
  fit's objective is within that of the optimum: two fits of one surface
  differ by at most ``tau (1 + |V|)``.  The nested fit's smoothing parameters
  are certified the same way on the dense surface: the dense fit held at
  them must be within ``tau (1 + |V|)`` of the dense optimum (exact path; on
  the discrete path a cold refit at fixed lambdas is not the engine's
  warm-started final state, which is a property of that engine alone).
  Coordinates of flat REML directions are not certified by anything and are
  compared through the fits they produce.
- One fixed set of smoothing parameters.  Both backends run the same PIRLS
  iteration.  Each step is a backward-stable solve (a Cholesky of the
  Jacobi-scaled ``H`` on the dense side; the tree recursion and a Cholesky of
  ``Q_s`` on the nested side), so the iterates agree to ``(p + k) eps
  kappa_s(H)`` relative per step, ``kappa_s`` of the intercept-augmented ``H``.
- The contraction.  PIRLS is Fisher scoring, ``beta <- beta + H_F^-1 g`` with
  ``H_F = X' W_F X + S``, ``W_F = w h'^2 / V`` and ``h`` the inverse link.  At the
  fixed point its Jacobian is ``J = H_F^-1 (H_F - H_O)``, where the observed
  ``H_O`` has rows ``W_F - w (y - mu) (h'' / V - h'^2 V' / V^2)``.  ``J`` is
  self-adjoint in the ``H_F`` inner product, so its norm there is its spectral
  radius ``rho``, and a difference made at one step reaches the end at most
  ``1 / (1 - rho)`` times over.  ``_budget`` asserts ``rho <= 1/2``: the 2
  below.  Poisson/log and Binomial/logit are canonical, ``h'' V = h'^2 V'``,
  so ``J = 0`` and scoring is Newton's method (Lange, Numerical Analysis for
  Statisticians, ch. 14).  Gamma/log and Tweedie/log have
  ``W_F - W_O = (1 - p) w (y - mu) mu^(1 - p)``, whose ratio to ``W_F`` exceeds
  one on these fixtures (3.2 and 10.7), so ``rho`` depends on the data
  (Osborne 1992, Int. Stat. Rev. 60) and is measured: 0.18 and 0.12 to 0.13.
- Stopping.  The retained fit is one PIRLS step past the engine's last state.
  It stops on the coefficient change for exact Gamma and Tweedie fits, on the
  penalized score or the step for discrete fits (a discrete Gamma fit ends
  within 1e-9 of its fixed point, against 1e-6 on the objective change), and
  on the objective change for exact canonical fits, which are Newton's method.
  Each fit is within its bounded fixed-point gap, so two fits held at the same
  smoothing parameters are within twice the larger and ``gamma`` gains that
  (``_held_gap``) whatever iteration stopped them.  The nested REML fit and
  the dense fit held at its smoothing parameters come by different paths, so
  each is asserted to be within ``PIRLS_TOL`` of the fixed point and
  ``gamma`` gains ``2 PIRLS_TOL``.  ``gamma`` bounds the coefficients
  relative to ``max(1, ||beta||_inf)``, and
  ``|d eta| <= gamma max(1, ||beta||_inf) (1 + ||X||_inf)``.  Deviance,
  dispersion, the REML objective, edf, edf1, standard errors and the REML
  derivatives are smooth functions of ``eta`` and ``H^-1`` evaluated by the
  same code on both sides, apart from the ``H^-1`` quantities each factor
  forms, which carry the same ``gamma``; they are compared at small integer
  multiples of that budget, relative to their own size or, for signed
  matrices, to the Cauchy-Schwarz scale ``sqrt(|A_ii A_jj|)``.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
import warnings
from fractions import Fraction
from functools import cache

import numpy as np
import pandas as pd
import pytest
import scipy.linalg

import superglm.reml.direct as direct_reml
from superglm import (
    Categorical,
    FactorSmooth,
    LambdaPolicy,
    NonEstimablePredictionWarning,
    Numeric,
    RandomEffect,
    Spline,
    SuperGLM,
    Tweedie,
    WeakIdentificationWarning,
    cross_validate,
    families,
)
from superglm.inference.covariance import (
    StructuredCovarianceAccessor,
    covariance_selected_diagonal,
)
from superglm.model.reml_setup import collect_reml_groups
from superglm.reml._leverage_rows import reads_row_supports
from superglm.reml.gradient import reml_direct_gradient, reml_direct_hessian
from superglm.reml.penalty_algebra import build_penalty_context, build_penalty_matrix
from superglm.reml.w_derivatives import reml_w_correction
from superglm.solvers._structured import moments
from superglm.solvers._structured.border import BorderFactor
from superglm.solvers._structured.nested import (
    NestedSchurFactor,
    ProfiledNestedSchurFactor,
)
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.mode_score import mode_certification_bar

from .test_penalized_standard_errors import dense_raw_standard_errors

EPS = np.finfo(np.float64).eps
PIRLS_TOL = 1e-10
REML_TOL = 1e-9
CHAIN = ("make", "model", "variant")
TERMS = ("x", "cat", "crossed", *CHAIN)
PENALIZED = ("x", "crossed", *CHAIN)
# response seeds with an interior REML optimum at every level (see ``_data``)
SEEDS = {"poisson": 8, "gamma": 1, "tweedie": 2, "binomial": 3, "gausslog": 4}
FAMILIES = tuple(SEEDS)


# ── Data ──────────────────────────────────────────────────────────────────


@cache
def _data(sizes: tuple[int, ...] = (5, 20, 80), n: int = 3000, seed: int = 3):
    """A strict chain with explicit interaction labels, a spline, a categorical,
    a crossed random effect and an exposure; two variants carry zero weight.

    Every level has a clear variance, so REML has an interior optimum: a flat
    boundary direction is frozen wherever its gradient drops below
    ``max(0.1 tau, 1e-7) (1 + |V|)``, which the ``tau (1 + |V|)`` bound does not cover.
    """
    rng = np.random.default_rng(seed)
    parents = [
        np.concatenate([np.arange(coarse), rng.integers(0, coarse, fine - coarse)])
        for coarse, fine in zip(sizes[:-1], sizes[1:], strict=True)
    ]
    popularity = rng.gamma(1.5, size=sizes[-1])
    leaf = rng.choice(sizes[-1], size=n, p=popularity / popularity.sum())
    codes = [leaf]
    for parent in reversed(parents):
        codes.insert(0, parent[codes[0]])
    make, model, variant = codes[0], codes[-2], leaf
    x = rng.uniform(size=n)
    cat = rng.integers(0, 4, n)
    crossed = rng.integers(0, 5, n)
    exposure = rng.uniform(0.5, 2.0, n)
    eta = (
        -0.6
        + 0.3 * np.sin(2 * np.pi * x)
        + np.array([0.0, 0.2, -0.1, 0.3])[cat]
        + rng.normal(0.0, 0.2, 5)[crossed]
        + sum(
            rng.normal(0.0, scale, size)[code]
            for scale, size, code in zip((0.3, 0.25, 0.25), sizes, codes, strict=False)
        )
    )
    frame = pd.DataFrame(
        {
            "x": x,
            "cat": np.array([f"c{c}" for c in cat], dtype=object),
            "crossed": np.array([f"r{c}" for c in crossed], dtype=object),
            "make": np.array([f"mk{c}" for c in make], dtype=object),
            "model": np.array(
                [f"mk{a}:md{b}" for a, b in zip(make, model, strict=True)], dtype=object
            ),
            "variant": np.array(
                [f"md{b}:v{c}" for b, c in zip(model, variant, strict=True)], dtype=object
            ),
        }
    )
    weight = np.where(np.isin(variant, np.unique(variant)[[3, 7]]), 0.0, 1.0)
    return frame, eta, exposure, weight


@cache
def _response(family: str):
    """Frame, response, offset and prior weights; Tweedie refuses zero prior weights."""
    frame, eta, exposure, weight = _data()
    rng = np.random.default_rng(SEEDS[family])
    mean = np.exp(eta)
    if family == "poisson":
        return frame, rng.poisson(exposure * mean).astype(float), np.log(exposure), weight
    if family == "gamma":
        return frame, rng.gamma(3.0, mean / 3.0), None, weight
    if family == "tweedie":
        counts = rng.poisson(0.8 * exposure * mean)
        y = np.array([rng.gamma(2.0, 0.6, count).sum() for count in counts])
        return frame, y, np.log(exposure), np.ones(len(y))
    if family == "gausslog":
        # Gaussian with a log link: observed rows w mu (2 mu - y) are negative
        # wherever y > 2 mu, so the chain factors signed rows (design §3.3)
        # (about 3% of the rows here)
        return frame, mean + rng.normal(0.0, 0.2, len(eta)), None, weight
    probability = 1.0 / (1.0 + np.exp(-(eta + 0.3)))
    return frame, (rng.uniform(size=len(eta)) < probability).astype(float), None, weight


def _holdout(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows with an unseen make, an unseen model of a seen make and an unseen variant."""
    rows = frame.iloc[:6].copy()
    make, model = rows["make"].iloc[1], rows["model"].iloc[2]
    rows.loc[rows.index[0], list(CHAIN)] = ["mkNEW", "mkNEW:mdNEW", "mdNEW:vNEW"]
    rows.loc[rows.index[1], ["model", "variant"]] = [f"{make}:mdNEW", "mdNEW:vNEW"]
    rows.loc[rows.index[2], "variant"] = f"{model.split(':')[1]}:vNEW"
    return rows


def _family(name: str):
    return {"tweedie": Tweedie(p=1.5), "gausslog": "gaussian"}.get(name, name)


def _link(name: str) -> str | None:
    return "log" if name == "gausslog" else None


def _fit(
    family: str,
    direct_solve: str,
    *,
    discrete: bool = False,
    lambdas: dict[str, float] | None = None,
    data=None,
    extra: tuple[str, ...] = (),
) -> SuperGLM:
    """A fit of the chain fixture; ``extra`` names more random effects in ``data``."""
    frame, y, offset, weight = _response(family) if data is None else data
    policy = {
        name: None if lambdas is None else LambdaPolicy.fixed(lambdas[name]) for name in PENALIZED
    }
    features = {
        "x": Spline(n_knots=8, lambda_policy=policy["x"]),
        "cat": Categorical(),
        **{name: RandomEffect(lambda_policy=policy[name]) for name in ("crossed", *CHAIN)},
        **{name: RandomEffect() for name in extra},
    }
    model = SuperGLM(
        family=_family(family),
        link=_link(family),
        features=features,
        selection_penalty=0,
        direct_solve=direct_solve,
        discrete=discrete,
    )
    with warnings.catch_warnings():
        # the binary response leaves a few boundary cells; separation is not under test
        warnings.simplefilter("ignore")
        model.fit_reml(
            frame, y, sample_weight=weight, offset=offset, pirls_tol=PIRLS_TOL, reml_tol=REML_TOL
        )
    return model


# ── Bounds ────────────────────────────────────────────────────────────────


def _scaled_condition(H: np.ndarray) -> float:
    scale = 1.0 / np.sqrt(np.diag(H))
    return float(np.linalg.cond(scale[:, None] * H * scale[None, :]))


def _pirls_rows(model: SuperGLM, y, offset, weight):
    """Design, penalty and working rows at the retained fit, in solver coordinates.

    The solver's intercept is the published one less the canonical column-mean
    shift, and its column is last.  Returns ``(X, S, beta, mu, slope, fisher,
    residual)`` with ``slope = h' / V``, ``fisher = W_F`` and
    ``residual = W_F - W_O``, which a canonical link makes zero.
    """
    dm = model._dm
    X = np.hstack([dm.toarray(), np.ones((dm.shape[0], 1))])
    p = dm.shape[1]
    S = np.zeros((p + 1, p + 1))
    S[:p, :p] = build_penalty_matrix(
        dm.group_matrices, model._groups, model._reml_lambdas, p, model._reml_penalties
    )
    shift = model._runtime_canonical_state["intercept_shift"]
    beta = np.append(model.result.beta, model.result.intercept - shift)
    eta = X @ beta + (0.0 if offset is None else offset)
    link, family = model._link, model._distribution
    mu, d1, d2 = link.inverse(eta), link.deriv_inverse(eta), link.deriv2_inverse(eta)
    variance = family.variance(mu)
    slope = d1 / variance
    curvature = d2 / variance - slope * d1 * family.variance_derivative(mu) / variance
    return X, S, beta, mu, slope, weight * d1 * slope, weight * (y - mu) * curvature


def _contraction(model: SuperGLM, y, offset, weight) -> float:
    """``rho = ||J||_H_F``: the largest ``|lambda|`` of the pencil ``(H_F - H_O, H_F)``."""
    X, S, _, _, _, fisher, residual = _pirls_rows(model, y, offset, weight)
    H_F = X.T @ (fisher[:, None] * X) + S
    pencil = scipy.linalg.eigh(X.T @ (residual[:, None] * X), H_F, eigvals_only=True)
    return float(np.max(np.abs(pencil)))


def _fixed_point_gap(model: SuperGLM, y, offset, weight) -> float:
    """A bound on ``max |beta - beta*| / max(1, ||beta||_inf)`` at the retained fit.

    To first order ``beta - beta* = H_O^-1 g``, ``g`` the penalized score.  ``g``
    is summed exactly over products rounded once, an error of at most ``2 eps G``
    with ``G = |X|' |s| + |S| |beta|``.  Each score row ``s = w (y - mu) h' / V``
    takes under eight operations within 2 ulp, ``16 eps w |h' / V| (|y| + |mu|)``,
    and moves by ``W_O |d eta|``, ``eta`` summing the row's ``m`` nonzero products
    and the offset (an exact zero adds no rounding), so
    ``|d eta| <= (m + 1) eps (|X| |beta| + |offset|)``.  The bound adds these,
    through ``|H_O^-1|``, to ``|H_O^-1 g|``.
    """
    X, S, beta, mu, slope, fisher, residual = _pirls_rows(model, y, offset, weight)
    observed = fisher - residual
    inverse = np.linalg.inv(X.T @ (observed[:, None] * X) + S)
    score = weight * (y - mu) * slope
    terms = np.vstack([X * score[:, None], -(S * beta).T])
    g = np.array([math.fsum(column) for column in terms.T])
    offset_size = 0.0 if offset is None else np.abs(offset)
    d_eta = (np.count_nonzero(X, axis=1) + 1) * EPS * (np.abs(X) @ np.abs(beta) + offset_size)
    rows = np.abs(observed) * d_eta + 16 * EPS * weight * np.abs(slope) * (np.abs(y) + np.abs(mu))
    error = np.abs(X).T @ (rows + 2 * EPS * np.abs(score)) + 2 * EPS * np.abs(S) @ np.abs(beta)
    gap = np.abs(inverse @ g) + np.abs(inverse) @ error
    return float(np.max(gap)) / max(1.0, float(np.max(np.abs(beta))))


def _certified_gap(model: SuperGLM, y, offset, weight) -> float:
    """What the mode certificate lets ``_fixed_point_gap`` be at a published mode.

    PIRLS stops once ``|g_0| <= bar sum |s|`` and ``|g_j| <= bar (zeta
    sqrt(D_jj + S_jj) + |S beta|_j)``, ``zeta = sum |s| / sqrt(sum W_F)``,
    ``D_jj = sum W_F x~_j^2`` (``solvers.mode_score``), with ``bar`` the
    certificate's bar for the fit's REML tolerance: the same first-order map
    through ``|H_O^-1|``, with the score's evaluation error added as in
    ``_fixed_point_gap``.
    """
    X, S, beta, mu, slope, fisher, residual = _pirls_rows(model, y, offset, weight)
    observed = fisher - residual
    inverse = np.linalg.inv(X.T @ (observed[:, None] * X) + S)
    score = weight * (y - mu) * slope
    bar = mode_certification_bar(model._reml_profile["reml_tol_resolved"])
    total = float(np.sum(np.abs(score)))
    slopes = X[:, :-1]
    centred = slopes - (fisher @ slopes) / np.sum(fisher)
    zeta = total / np.sqrt(np.sum(fisher))
    certified = bar * np.append(
        zeta * np.sqrt(fisher @ centred**2 + np.diag(S)[:-1]) + np.abs(S[:-1, :-1] @ beta[:-1]),
        total,
    )
    offset_size = 0.0 if offset is None else np.abs(offset)
    d_eta = (np.count_nonzero(X, axis=1) + 1) * EPS * (np.abs(X) @ np.abs(beta) + offset_size)
    rows = np.abs(observed) * d_eta + 16 * EPS * weight * np.abs(slope) * (np.abs(y) + np.abs(mu))
    error = np.abs(X).T @ (rows + 2 * EPS * np.abs(score)) + 2 * EPS * np.abs(S) @ np.abs(beta)
    gap = np.abs(inverse) @ (certified + error)
    return float(np.max(gap)) / max(1.0, float(np.max(np.abs(beta))))


def _held_gap(nested: SuperGLM, dense: SuperGLM, y, offset, weight) -> float:
    """The larger bounded distance to the fixed point of two fits held at the same lambdas."""
    return max(_fixed_point_gap(model, y, offset, weight) for model in (nested, dense))


def _budget(nested: SuperGLM, y, offset, weight, stopping_gap: float = 0.0) -> float:
    """``gamma max(1, ||beta||_inf) (1 + ||X||_inf)``: the same-lambda budget on ``eta``.

    ``gamma = 2 (p + k) eps kappa_s(H) + 2 stopping_gap``, the 2 on the rounding
    term being ``1 / (1 - rho)`` at the asserted contraction.  ``kappa_s`` is
    taken on the intercept-augmented ``H`` both backends solve: a level whose
    penalty is nearly zero is nearly aliased with the intercept, which the slope
    block alone does not show.
    """
    rho = _contraction(nested, y, offset, weight)
    assert rho <= 0.5, f"PIRLS contraction {rho:.3g} exceeds the budget's 1/2"
    state = nested._linear_system_state
    p = state.system.operator.shape[0] + 1
    k = state.system.operator.tree.n_nodes
    H = state.augmented_factor.operator.matvec(np.eye(p))
    gamma = 2.0 * (p + k) * EPS * _scaled_condition(0.5 * (H + H.T)) + 2.0 * stopping_gap
    beta = np.append(nested.result.beta, nested.result.intercept)
    row_norm = float(np.max(np.abs(nested._dm.toarray()).sum(axis=1)))
    return gamma * max(1.0, float(np.max(np.abs(beta)))) * (1.0 + row_norm)


def _relative(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), np.finfo(float).tiny)))


def _assert_nested(model: SuperGLM) -> None:
    profile = model._reml_profile
    assert profile["direct_backend"] == "structured"
    assert profile["structured_chain"] == CHAIN
    assert profile["structured_nested_fallback_reason"] is None
    state = model._linear_system_state
    assert isinstance(state.profiled_factor, ProfiledNestedSchurFactor)
    assert isinstance(state.augmented_factor, NestedSchurFactor)
    assert state.profiled_factor.chain_group_names == CHAIN
    # the retained state's edf and edf1 take the O(k) identity route: the
    # centred data operator wraps the factor's own data operator by identity
    factor = state.profiled_factor
    assert factor._is_centered_data(*factor._pieces(state.centered_data_operator))


def _assert_same_fit(nested: SuperGLM, dense: SuperGLM, frame, y, offset, weight, budget) -> None:
    """Every published quantity of two fits at the same smoothing parameters."""
    scale = budget / (1.0 + float(np.max(np.abs(nested._dm.toarray()).sum(axis=1))))
    np.testing.assert_array_less(np.abs(nested.result.beta - dense.result.beta), scale)
    assert abs(nested.result.intercept - dense.result.intercept) <= scale
    for rows, rows_offset in (
        (frame, offset),
        (_holdout(frame), None if offset is None else offset[:6]),
    ):
        eta_nested = np.log(nested.predict(rows, offset=rows_offset))
        eta_dense = np.log(dense.predict(rows, offset=rows_offset))
        assert np.max(np.abs(eta_nested - eta_dense)) <= budget
    assert _relative(nested.result.deviance, dense.result.deviance) <= 4 * budget
    assert _relative(nested.result.phi, dense.result.phi) <= 4 * budget
    assert abs(nested._reml_result.objective - dense._reml_result.objective) <= 4 * budget * (
        1.0 + abs(dense._reml_result.objective)
    )
    nested_metrics = nested.metrics(frame, y, sample_weight=weight, offset=offset)
    dense_metrics = dense.metrics(frame, y, sample_weight=weight, offset=offset)
    # the nested fit's inference reads its retained factors, not a dense rebuild
    assert isinstance(nested_metrics._active_info[3], StructuredCovarianceAccessor)
    np.testing.assert_array_equal(
        nested_metrics._current_coefficient_estimable,
        dense_metrics._current_coefficient_estimable,
    )
    for nested_edf, dense_edf in zip(
        nested_metrics._influence_edf, dense_metrics._influence_edf, strict=True
    ):
        assert np.max(np.abs(nested_edf - dense_edf)) <= 8 * budget
    # REML-estimated smoothing pairs group spreads with phi_likelihood, whereas a fixed
    # constant pairs them with Pearson's phi; between the two, only raw (phi=1) SEs match.
    alike = nested._specs["make"]._lambda_policy == dense._specs["make"]._lambda_policy
    for term in TERMS if alike else ():
        nested_se, dense_se = nested_metrics.feature_se(term), dense_metrics.feature_se(term)
        key = "se" if "se" in dense_se else "se_log_relativity"
        assert _relative(nested_se[key], dense_se[key]) <= 8 * budget
    for group, dense_se in dense_metrics.coefficient_se_raw.items():
        assert _relative(nested_metrics.coefficient_se_raw[group], dense_se) <= 8 * budget


# ── Complete fits ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("family", FAMILIES)
def test_nested_fit_reproduces_the_dense_fit(family: str, discrete: bool) -> None:
    frame, y, offset, weight = _response(family)
    dense = _fit(family, "gram", discrete=discrete)
    nested = _fit(family, "structured", discrete=discrete)
    assert dense._reml_profile["direct_backend"] == "gram"
    _assert_nested(nested)
    assert dense._reml_result.converged and nested._reml_result.converged
    objective = dense._reml_result.objective
    bound = REML_TOL * (1.0 + abs(objective))
    assert abs(nested._reml_result.objective - objective) <= bound

    lambdas = dict(nested._reml_lambdas)
    dense_held = _fit(family, "gram", discrete=discrete, lambdas=lambdas)
    nested_held = _fit(family, "structured", discrete=discrete, lambdas=lambdas)
    _assert_nested(nested_held)
    gap = _held_gap(nested_held, dense_held, y, offset, weight)
    budget = _budget(nested_held, y, offset, weight, stopping_gap=gap)
    _assert_same_fit(nested_held, dense_held, frame, y, offset, weight, budget)
    if not discrete:
        # the nested optimum is an optimum of the dense surface, and the nested
        # REML fit is the dense fit at its own smoothing parameters; the two
        # come by different paths, so each must have reached the fixed point
        assert abs(dense_held._reml_result.objective - objective) <= bound
        certified = max(_certified_gap(model, y, offset, weight) for model in (nested, dense_held))
        for model in (nested, dense_held):
            assert _fixed_point_gap(model, y, offset, weight) <= certified
        budget = _budget(nested_held, y, offset, weight, stopping_gap=certified)
        _assert_same_fit(nested, dense_held, frame, y, offset, weight, budget)
    assert isinstance(str(nested_held.summary()), str)


def test_a_discrete_fit_converges_whichever_way_its_trial_objectives_round(monkeypatch) -> None:
    """The discrete line search does not ask the objective for digits it lacks.

    Near the optimum a Newton step predicts a decrease ``-g'd`` far below the
    stopping rule's resolution ``tau (1 + |V|)`` (1.7e-14 here, below one ulp
    of ``V = 40.76``), so whether its trial objective lands above or below the
    candidate's is rounding.  On OpenBLAS's Haswell kernels the Gamma/log
    discrete gram fit's trials landed above: a strict ``trial < obj`` halved to
    steps of 2^-24 chosen by rounding until the budget ran out with ``|g|``
    at 1.9e-7 against a bar of 4.2e-8 (CI py3.14 D; Linux ARM64 in #427).
    Every cached trial objective is raised here by ``64 eps (1 + |V|)``, a
    rounding-level error the objective's sums carry, and the fit must still
    converge, to the unperturbed fit's optimum within ``tau (1 + |V|)``.
    Mutation: the strict ``trial_obj < obj`` acceptance (the fit stops at the
    iteration budget, not converged).
    """
    import superglm.reml.discrete as discrete_module

    reference = _fit("gamma", "gram", discrete=True)
    assert reference._reml_result.converged
    original = discrete_module.reml_laml_objective

    def rounded_up(*args, **kwargs):
        value = original(*args, **kwargs)
        if args[5].n_iter == 0 and isinstance(value, float):  # a cached line-search trial
            return value + 64.0 * EPS * (1.0 + abs(value))
        return value

    monkeypatch.setattr(discrete_module, "reml_laml_objective", rounded_up)
    perturbed = _fit("gamma", "gram", discrete=True)
    assert perturbed._reml_result.converged
    objective = reference._reml_result.objective
    assert abs(perturbed._reml_result.objective - objective) <= REML_TOL * (1.0 + abs(objective))


@pytest.mark.parametrize("lam", [1e-6, 1e10], ids=["nearly_free", "nearly_zero"])
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_extreme_fixed_penalty_on_a_middle_level(lam: float, discrete: bool) -> None:
    frame, y, offset, weight = _response("poisson")
    lambdas = {"x": 3.0, "crossed": 20.0, "make": 5.0, "model": lam, "variant": 20.0}
    dense = _fit("poisson", "gram", discrete=discrete, lambdas=lambdas)
    nested = _fit("poisson", "structured", discrete=discrete, lambdas=lambdas)
    _assert_nested(nested)
    gap = _held_gap(nested, dense, y, offset, weight)
    budget = _budget(nested, y, offset, weight, stopping_gap=gap)
    _assert_same_fit(nested, dense, frame, y, offset, weight, budget)


def _retained_budget(nested: SuperGLM) -> float:
    """``_budget`` with ``kappa_s`` of the retained spectrum of the scaled augmented ``H``.

    Both fits are held, so no stopping gap enters, and Poisson/log is canonical,
    ``rho = 0``; there is nothing to measure (``H`` is singular, the pencil not definite).
    """
    state = nested._linear_system_state
    p = state.system.operator.shape[0] + 1
    k = state.system.operator.tree.n_nodes
    H = state.augmented_factor.operator.matvec(np.eye(p))
    scale = 1.0 / np.sqrt(np.diag(H))
    eigenvalues = np.linalg.eigvalsh(scale[:, None] * (0.5 * (H + H.T)) * scale[None, :])
    retained = eigenvalues[eigenvalues > 1e-10 * eigenvalues[-1]]
    gamma = 2.0 * (p + k) * EPS * float(retained[-1] / retained[0])
    beta = np.append(nested.result.beta, nested.result.intercept)
    row_norm = float(np.max(np.abs(nested._dm.toarray()).sum(axis=1)))
    return gamma * max(1.0, float(np.max(np.abs(beta)))) * (1.0 + row_norm)


def test_aliased_border_categoricals_publish_the_dense_effective_df() -> None:
    """A categorical nested in another aliases border columns: the retained factor
    is Schur-truncated, and its identity routes read ``diag(H^+ H)``, so the
    effective degrees of freedom agree with the dense fit instead of counting
    the nullity (§3.7)."""
    frame, y, offset, weight = _response("poisson")
    area = np.random.default_rng(4).integers(0, 12, len(frame))
    frame = frame.assign(
        area=np.array([f"a{code}" for code in area], dtype=object),
        region=np.array([f"g{code // 4}" for code in area], dtype=object),
    )
    lambdas = {"x": 3.0, "crossed": 20.0, "make": 5.0, "model": 8.0, "variant": 20.0}
    fits = {}
    for direct_solve in ("gram", "structured"):
        model = SuperGLM(
            family="poisson",
            features={
                "x": Spline(n_knots=8, lambda_policy=LambdaPolicy.fixed(lambdas["x"])),
                "cat": Categorical(),
                "region": Categorical(),
                "area": Categorical(),
                **{
                    name: RandomEffect(lambda_policy=LambdaPolicy.fixed(lambdas[name]))
                    for name in ("crossed", *CHAIN)
                },
            },
            selection_penalty=0,
            direct_solve=direct_solve,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit_reml(frame, y, sample_weight=weight, offset=offset, pirls_tol=PIRLS_TOL)
        fits[direct_solve] = model
    nested, dense = fits["structured"], fits["gram"]
    _assert_nested(nested)
    factor = nested._linear_system_state.profiled_factor
    # the border is factored by the verified pivoted Cholesky, never a dense fallback
    assert factor.rank_truncated
    nullity = factor.shape[0] - factor.rank
    assert nullity > 0
    budget = _retained_budget(nested)
    assert abs(nested.result.effective_df - dense.result.effective_df) <= 8 * budget * (
        1.0 + dense.result.effective_df
    )
    assert abs(nested.result.effective_df - dense.result.effective_df) < 0.5 * nullity
    nested_metrics = nested.metrics(frame, y, sample_weight=weight, offset=offset)
    dense_metrics = dense.metrics(frame, y, sample_weight=weight, offset=offset)
    for nested_edf, dense_edf in zip(
        nested_metrics._influence_edf, dense_metrics._influence_edf, strict=True
    ):
        assert abs(np.sum(nested_edf) - np.sum(dense_edf)) <= 8 * budget * (
            1.0 + abs(np.sum(dense_edf))
        )
    assert abs(nested_metrics.aic - dense_metrics.aic) <= 8 * budget * (
        1.0 + abs(dense_metrics.aic)
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_reml_derivatives_with_weight_derivatives_match_the_dense_ones(family: str) -> None:
    """The REML gradient and the W-corrected Newton Hessian at fixed lambdas (§3.6).

    The Hessian's pairs go through ``derivative_cross_traces`` of the profiled
    nested factor with the signed operators of ``reml_w_correction``; the REML
    optimum does not depend on them, so the complete fits above cannot see
    them.
    """
    frame, y, offset, weight = _response(family)
    held = {"x": 3.0, "crossed": 20.0, "make": 5.0, "model": 8.0, "variant": 20.0}
    nested_model = _fit(family, "structured", lambdas=held)
    budget = _budget(nested_model, y, offset, weight)
    lambdas = dict(nested_model._reml_lambdas)  # keyed by penalty component
    dm, groups = nested_model._dm, nested_model._groups
    matrices = list(dm.group_matrices)
    penalties, _, _ = build_penalty_context(matrices, collect_reml_groups(groups, matrices))
    family_object, link = nested_model._distribution, nested_model._link
    offset_array = np.zeros(len(y)) if offset is None else offset
    derivatives = {}
    for direct_solve in ("gram", "structured"):
        result, factor = fit_irls_direct(
            X=dm,
            y=y,
            weights=weight,
            family=family_object,
            link=link,
            groups=groups,
            lambda2=lambdas,
            offset=offset_array,
            direct_solve=direct_solve,
            reml_penalties=penalties,
            tol=PIRLS_TOL,
            weight_semantics="prior",
        )
        gradient = reml_direct_gradient(matrices, result, factor, lambdas, reml_penalties=penalties)
        correction = reml_w_correction(
            dm,
            link,
            groups,
            result,
            factor,
            lambdas,
            sample_weight=weight,
            offset_arr=offset_array,
            distribution=family_object,
            w_correction_order=2,
            reml_penalties=penalties,
        )
        operators, second = (None, None) if correction is None else correction[1:]
        hessian = reml_direct_hessian(
            matrices,
            family_object,
            factor,
            lambdas,
            gradient=gradient,
            dH_extra=operators,
            dH2_cross=second,
            reml_penalties=penalties,
        )
        derivatives[direct_solve] = (factor, gradient, correction, hessian)
    factor, gradient, correction, hessian = derivatives["structured"]
    _, dense_gradient, dense_correction, dense_hessian = derivatives["gram"]
    assert isinstance(factor, ProfiledNestedSchurFactor)
    # Gamma/log has constant Fisher weights: no W derivative on either side
    assert (correction is None) == (dense_correction is None) == (family == "gamma")
    assert np.max(np.abs(gradient - dense_gradient)) <= 8 * budget * (
        1.0 + np.max(np.abs(dense_gradient))
    )
    if correction is not None:
        first, second = correction[0], correction[2]
        dense_first, dense_second = dense_correction[0], dense_correction[2]
        assert np.max(np.abs(first - dense_first)) <= 8 * budget * np.max(np.abs(dense_first))
        cs = np.sqrt(np.outer(np.abs(np.diag(dense_second)), np.abs(np.diag(dense_second))))
        assert np.all(np.abs(second - dense_second) <= 8 * budget * cs)
    cs = np.sqrt(np.outer(np.abs(np.diag(dense_hessian)), np.abs(np.diag(dense_hessian))))
    assert np.all(np.abs(hessian - dense_hessian) <= 8 * budget * cs)


# ── The leverage route above its work bar ─────────────────────────────────


def _support_response(family: str):
    """``_response(family)`` with ``x`` on a 0.01 grid: its spline's rows repeat, so the
    design reads row supports and the leverage route may take it (``reml/direct.py``)."""
    frame, y, offset, weight = _response(family)
    return frame.assign(x=np.round(frame["x"], 2)), y, offset, weight


@pytest.mark.parametrize("family", ["poisson", "tweedie", "gausslog"])
def test_above_the_work_bar_both_backends_take_one_leverage_path(monkeypatch, family: str) -> None:
    """Above the leverage work bar both backends take the gradient-only Newton model.

    The dense solver from its lookup tables, the nested factor from its
    augmented factor's row quadratic forms; both form the W(rho) cross terms
    at a candidate stop only.  One Newton model on one surface: the same route
    and iteration count, with either certified exit on that iterate (the
    backends round differently, which can tip a stop between the two exits),
    the objectives within ``tau (1 + |V|)``, and the two REML fits, their
    smoothing parameters included, within small multiples of the same-lambda
    budget, as every quantity both backends derive from one path.  The unfixed
    gate kept the derivative Grams on both.
    """
    monkeypatch.setattr(direct_reml, "_LEVERAGE_HESSIAN_MIN_GRAM_WORK", 0.0)
    data = _support_response(family)
    frame, y, offset, weight = data
    dense = _fit(family, "gram", data=data)
    nested = _fit(family, "structured", data=data)
    _assert_nested(nested)
    assert reads_row_supports(dense._dm)
    for model in (dense, nested):
        assert model._reml_profile["reml_w_correction_mode"] == "leverage_tables"
        assert model._reml_result.converged
    assert nested._reml_result.n_reml_iter == dense._reml_result.n_reml_iter
    objective = dense._reml_result.objective
    assert abs(nested._reml_result.objective - objective) <= REML_TOL * (1.0 + abs(objective))

    certified = max(_certified_gap(model, y, offset, weight) for model in (nested, dense))
    for model in (nested, dense):
        assert _fixed_point_gap(model, y, offset, weight) <= certified
    budget = _budget(nested, y, offset, weight, stopping_gap=certified)
    lambdas = nested._reml_lambdas, dense._reml_lambdas
    log_ratio = np.log([lambdas[0][name] / lambdas[1][name] for name in lambdas[1]])
    assert np.max(np.abs(log_ratio)) <= 8 * budget
    _assert_same_fit(nested, dense, frame, y, offset, weight, budget)


def _noise_data(family: str):
    """``_support_response(family)`` with a ``noise`` random effect that REML takes to zero variance.

    Its six levels deal the rows out by the response's rank, so every level's
    rows span the response evenly and its level means agree more closely than
    chance: the variance's optimum is the boundary, whatever the path.
    """
    frame, y, offset, weight = _support_response(family)
    rank = np.argsort(np.argsort(y, kind="stable"), kind="stable")
    noise = np.array([f"n{code}" for code in rank % 6], dtype=object)
    return frame.assign(noise=noise), y, offset, weight


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
@pytest.mark.parametrize("family", ["poisson", "tweedie"])
def test_a_variance_at_its_boundary_converges_on_the_leverage_route(
    monkeypatch, family: str, direct_solve: str
) -> None:
    """Pins that a zero-variance random effect converges on both the Grams and leverage routes.

    Sets both REML gradient routes explicitly (holding the reference fit on the Grams, as
    the compact solver defaults to row leverages here) and checks that their objectives agree.
    Near the boundary the noise direction is flat, so each route holds it wherever its
    gradient falls below the hold bar (``hold_score_bar`` in ``reml.convergence``), or reaches
    the ``1e10`` clip, and the two routes stop it at different lambdas.  Along it the
    objective may still fall by up to that bar per unit of log lambda, and along the others by
    the stopping rule's ``tau (1 + |V|)``: the routes' objectives agree within the sum.  The
    stop's cross terms read from the nested factor's penalty block in place of its cross block
    fail here on the structured backend.
    """
    from superglm.reml.convergence import _score_scale, hold_score_bar

    data = _noise_data(family)
    with monkeypatch.context() as patch:
        patch.setattr(direct_reml, "_LEVERAGE_MIN_PENALTIES", 99)
        gram = _fit(family, direct_solve, data=data, extra=("noise",))
    monkeypatch.setattr(direct_reml, "_LEVERAGE_HESSIAN_MIN_GRAM_WORK", 0.0)
    leverage = _fit(family, direct_solve, data=data, extra=("noise",))
    names = [pc.name for pc in gram._reml_penalties]
    flat = np.zeros(len(names), dtype=bool)
    rho = {}
    for model, mode in ((gram, "derivative_grams"), (leverage, "leverage_tables")):
        profile = model._reml_profile
        assert profile["direct_backend"] == direct_solve
        assert profile["reml_w_correction_mode"] == mode
        assert model._reml_result.converged
        rho[mode] = np.log([model._reml_lambdas[name] for name in names])
        flat |= np.asarray(profile["reml_freeze_decision"]["frozen"], dtype=bool)
        flat |= rho[mode] >= np.log(1e10) - 1e-12
    # the event: the noise variance at its boundary on both routes, the others interior
    assert flat.tolist() == [name == "noise" for name in names]

    objective = gram._reml_result.objective
    flat_change = np.sum(np.abs(rho["leverage_tables"] - rho["derivative_grams"])[flat])
    hold_bar = hold_score_bar(objective, REML_TOL)
    bound = REML_TOL * _score_scale(objective) + hold_bar * flat_change
    assert abs(leverage._reml_result.objective - objective) <= bound


# ── Routing ───────────────────────────────────────────────────────────────


def test_implicit_nesting_is_not_chained() -> None:
    """Variant labels reused under several models are crossed by their counts (§3.7).

    Each label now names two variants of different models, so the variant term
    is still the largest random effect but no function of the model code: it is
    a chain of one.
    """
    frame, y, offset, weight = _response("poisson")
    codes = pd.factorize(frame["variant"], sort=True)[0]
    implicit = frame.assign(variant=np.array([f"v{code % 40}" for code in codes], dtype=object))
    assert implicit.groupby("variant")["model"].nunique().max() > 1
    model = _fit("poisson", "structured", data=(implicit, y, offset, weight))
    assert model._reml_profile["structured_chain"] == ("variant",)
    assert isinstance(model._linear_system_state.profiled_factor, ProfiledNestedSchurFactor)


def test_a_parent_with_more_levels_than_the_block_cap_reports_standard_errors() -> None:
    """A parent random effect over the 256-coefficient block cap (§6) through ``feature_se``."""
    frame, eta, exposure, _ = _data(sizes=(300, 900), n=4000, seed=5)
    frame = frame.drop(columns="model")
    y = np.random.default_rng(6).poisson(exposure * np.exp(eta)).astype(float)
    offset = np.log(exposure)  # one array: metrics recognise the fit rows by it
    lambdas = {"make": 4.0, "variant": 10.0}
    fits = {}
    for direct_solve in ("gram", "structured"):
        model = SuperGLM(
            family="poisson",
            features={
                "x": Spline(n_knots=6, lambda_policy=LambdaPolicy.fixed(2.0)),
                **{
                    name: RandomEffect(lambda_policy=LambdaPolicy.fixed(lambdas[name]))
                    for name in lambdas
                },
            },
            selection_penalty=0,
            direct_solve=direct_solve,
        )
        model.fit_reml(frame, y, offset=offset, pirls_tol=PIRLS_TOL)
        fits[direct_solve] = model
    nested, dense = fits["structured"], fits["gram"]
    assert nested._reml_profile["structured_chain"] == ("make", "variant")
    assert (
        frame["make"].nunique()
        > nested._linear_system_state.profiled_factor.max_structured_inverse_block
    )
    nested_metrics = nested.metrics(frame, y, offset=offset)
    assert isinstance(nested_metrics._active_info[3], StructuredCovarianceAccessor)
    nested_se = nested_metrics.feature_se("make")["se"]
    dense_se = dense.metrics(frame, y, offset=offset).feature_se("make")["se"]
    assert np.all(np.isfinite(nested_se)) and np.all(nested_se > 0.0)
    ones = np.ones(len(y))
    gap = _held_gap(nested, dense, y, offset, ones)
    assert _relative(nested_se, dense_se) <= 8 * _budget(nested, y, offset, ones, stopping_gap=gap)


# ── Estimability ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("leaf_constant", [False, True])
def test_border_estimability_is_invariant_to_a_column_offset(leaf_constant: bool) -> None:
    """Adding a constant to a numeric column cannot change what the data identify.

    The border's decision is taken on the Schur complement of the leaf block,
    the within-leaf scatter (Lovell 1963).  The raw moments of
    ``x = 1e7 + N(0, 1)`` are ``1e14`` times that scatter, beyond what a
    float64 difference resolves, so the reduction runs on the rows ``x - c``
    the leaf statistics hold (Chan, Golub & LeVeque 1983, §3); ``1e12`` is an
    epoch-millisecond column.  A column constant within every leaf lies in the
    span of the leaf indicators at any offset and stays non-estimable from the
    data.  The compact reduction is called directly: the public dispatcher's
    dense fallback for narrow systems would hide a reduction that raises.

    Either way the column has a standard error at every offset: the leaves'
    ridge determines a column the data alone cannot, and the penalised fit is
    positive definite.  Without the offset it is the dense inverse's of
    ``[1 X]'[1 X] + S`` (rtol 1e-8); the leaf-constant column's was NaN while
    readers applied the data rule to a penalised fit.  At an offset it is the
    same number to the resolution of the stored column: ``fl(offset + x)``
    holds each row to half a float64 spacing at the offset, and a standard
    error moves with its centred column at a condition number of order one
    (at most 0.2 of that perturbation here), so the bar is a whole spacing
    over the column's spread, about 1.9e-9 at ``1e7`` and 1.2e-4 at ``1e12``.
    """
    from superglm import Numeric
    from superglm.solvers._structured.geometry import _nested_centered_estimability

    rng = np.random.default_rng(0)
    n, roots, leaves = 900, 10, 30
    parent = np.concatenate([np.arange(roots), rng.integers(0, roots, leaves - roots)])
    leaf = rng.integers(0, leaves, n)
    spread = rng.normal(size=leaves)[leaf] if leaf_constant else rng.normal(size=n)
    y = (
        0.5 * spread
        + rng.normal(0.0, 0.5, roots)[parent[leaf]]
        + rng.normal(0.0, 0.3, leaves)[leaf]
        + rng.normal(size=n)
    )
    frame = pd.DataFrame(
        {
            "root": np.array([f"r{code}" for code in parent[leaf]], dtype=object),
            "leaf": np.array([f"l{code}" for code in leaf], dtype=object),
        }
    )
    decisions = []
    for offset in (0.0, 1e7, 1e12):
        data = frame.assign(x=offset + spread)
        model = SuperGLM(
            family="gaussian",
            features={"x": Numeric(), "root": RandomEffect(), "leaf": RandomEffect()},
            selection_penalty=0,
            direct_solve="structured",
        )
        model.fit_reml(data, y)
        state = model._linear_system_state
        assert model._reml_profile["structured_chain"] == ("root", "leaf")
        assert isinstance(state.augmented_factor, NestedSchurFactor)
        operator = state.centered_data_operator
        estimable = _nested_centered_estimability(operator, operator.raw)
        x = next(group.sl for group in model._groups if group.name == "x")
        assert bool(estimable[x][0]) is not leaf_constant
        se = model.metrics(data, y).coefficient_se_raw["x"]
        if offset == 0.0:
            assert se[0] == pytest.approx(dense_raw_standard_errors(model, data)[x][0], rel=1e-8)
            without_offset = se[0]
        else:
            assert se[0] == pytest.approx(without_offset, rel=np.spacing(offset) / np.std(spread))
        decisions.append(estimable)
    for decision in decisions[1:]:
        np.testing.assert_array_equal(decision, decisions[0])


# ── A chain of one ────────────────────────────────────────────────────────
#
# A lone random effect is a chain of one on NestedSchurFactor.  These fixtures
# are the classes on which the retired ScalarSchurFactor refused or erred (selection.py):
# aliased or constant border columns, extreme lambda times weight, and a
# column offset.  Gaussian/identity fits at fixed lambda make PIRLS one exact
# solve (rho = 0, no stopping gap), so the backends differ only by rounding.

LONE_LEVELS = 30


@cache
def _lone_level_data(extra: str | None = None, seed: int = 3):
    """One random effect of 30 declared levels (one never observed, two with zero
    weight) beside a normal column, a column of mean 10, a level attribute and a
    12-level categorical; ``extra`` adds one border column."""
    rng = np.random.default_rng(seed)
    n = 1500
    popularity = rng.gamma(1.5, size=LONE_LEVELS - 1)
    g = rng.choice(LONE_LEVELS - 1, size=n, p=popularity / popularity.sum())
    cat = rng.integers(0, 12, n)
    x1, x10 = rng.normal(size=n), 10.0 + rng.normal(size=n)
    attribute = rng.normal(size=LONE_LEVELS)[g]
    frame = pd.DataFrame(
        {
            "x1": x1,
            "x10": x10,
            "attr": attribute,
            "cat": np.array([f"c{c:02d}" for c in cat], dtype=object),
            "g": np.array([f"g{c:02d}" for c in g], dtype=object),
        }
    )
    eta = (
        0.2
        + 0.3 * x1
        + 0.05 * (x10 - 10.0)
        + 0.2 * attribute
        + rng.normal(0.0, 0.2, 12)[cat]
        + rng.normal(0.0, 0.3, LONE_LEVELS)[g]
    )
    columns = {
        None: {},
        "duplicate": {"x1dup": x1.copy()},
        "alias": {"catval": 0.5 * cat - 1.0},
        "constant": {"const": np.full(n, 3.0)},
        "offset": {"x1": 1e6 + x1},
    }[extra]
    frame = frame.assign(**columns)
    weight = np.where(np.isin(g, np.unique(g)[[3, 7]]), 0.0, 1.0)
    y = eta + rng.normal(0.0, 0.5, n)
    return frame, y, weight


def _lone_level_fit(
    extra, direct_solve, lam, weight_scale=1.0, *, data=None, link=None, effects=()
):
    """A fit of ``_lone_level_data(extra)``, or of ``data``, a binary response
    under ``link``.  ``effects`` names more columns of ``data`` to fit as random
    effects at the same fixed lambda."""
    frame, y, weight = _lone_level_data(extra) if data is None else data
    numerics = [name for name in frame.columns if name not in ("cat", "g", *effects)]
    grouping = dict.fromkeys(effects, RandomEffect(lambda_policy=LambdaPolicy.fixed(lam)))
    model = SuperGLM(
        family="gaussian" if link is None else "binomial",
        link=link,
        features={
            **{name: Numeric() for name in numerics},
            "cat": Categorical(),
            **grouping,
            "g": RandomEffect(
                levels=[f"g{c:02d}" for c in range(LONE_LEVELS)],
                lambda_policy=LambdaPolicy.fixed(lam),
            ),
        },
        selection_penalty=0,
        direct_solve=direct_solve,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y, sample_weight=weight * weight_scale, pirls_tol=PIRLS_TOL)
    return model


def _centred_rows(model: SuperGLM, weight) -> tuple[np.ndarray, np.ndarray]:
    """The design less its weighted column means, by the shifted two-pass form (a
    constant column is exactly zero), and ``H_c = X_c' W X_c + S``."""
    dm = model._dm
    X = dm.toarray()
    shifted = X - X[np.flatnonzero(weight)[0]]
    Xc = shifted - (weight @ shifted) / np.sum(weight)
    S = build_penalty_matrix(
        dm.group_matrices, model._groups, model._reml_lambdas, dm.shape[1], model._reml_penalties
    )
    return Xc, Xc.T @ (weight[:, None] * Xc) + S


def _centred_budget(chain: SuperGLM, weight) -> tuple[float, float]:
    """``(gamma, budget)``: the same-lambda bound on ``eta`` in centred coordinates.

    ``gamma = 2 (p + 1 + k) eps kappa_s(H_c)`` and ``|d eta| <= gamma max(1,
    ||beta||_inf) (1 + ||X_c||_inf)``, as ``_budget``, but ``kappa_s`` is that of
    the intercept-profiled ``H_c`` both backends solve, not of the augmented
    ``H``, whose Jacobi scaling a column offset of 1e6 conditions by its mean.
    It is taken over the retained spectrum, the rank the fit reports; exactly
    zero centred columns (a constant) carry no curvature and are left out.
    """
    Xc, H = _centred_rows(chain, weight)
    live = np.diag(H) > 0.0
    scale = 1.0 / np.sqrt(np.diag(H)[live])
    eigenvalues = np.linalg.eigvalsh(scale[:, None] * H[np.ix_(live, live)] * scale[None, :])
    retained = eigenvalues[-(chain.result.reml_hessian_rank - 1) :]
    p = H.shape[0] + 1
    gamma = 2.0 * (p + LONE_LEVELS) * EPS * float(retained[-1] / retained[0])
    beta = max(1.0, float(np.max(np.abs(chain.result.beta))))
    return gamma, gamma * beta * (1.0 + float(np.max(np.abs(Xc).sum(axis=1))))


def _assert_chain_of_one_is_gram(chain: SuperGLM, gram: SuperGLM, extra, weight) -> None:
    """The chain of one and gram at one lambda: rank, estimability and every fitted
    value.  The objective and the pseudo-determinant take ``4 budget``, as
    ``_assert_same_fit``; ``log|H|`` does not depend on the fit here, so its
    retained eigenvalues move by ``gamma / 2`` relatively at most, each."""
    assert isinstance(chain._linear_system_state.profiled_factor, ProfiledNestedSchurFactor)
    assert chain._reml_profile["structured_chain"] == ("g",)
    assert chain.result.direct_fallback_reason is None
    assert chain.result.reml_hessian_rank == gram.result.reml_hessian_rank
    frame, y, _ = _lone_level_data(extra)
    gamma, budget = _centred_budget(chain, weight)
    # each prediction also rounds its own sum X beta + alpha, whose terms a column
    # offset makes large: (m + 1) eps (|X| |beta| + |alpha|) per row, m its nonzeros
    X = chain._dm.toarray()
    evaluation = sum(
        (np.count_nonzero(X, axis=1) + 1)
        * EPS
        * (np.abs(X) @ np.abs(model.result.beta) + abs(model.result.intercept))
        for model in (chain, gram)
    )
    assert np.all(np.abs(chain.predict(frame) - gram.predict(frame)) <= budget + evaluation)
    objective = gram._reml_result.objective
    assert abs(chain._reml_result.objective - objective) <= 4 * budget * (1.0 + abs(objective))
    rank = gram.result.reml_hessian_rank
    assert abs(chain.result.log_det_H - gram.result.log_det_H) <= rank * gamma
    chain_metrics = chain.metrics(frame, y, sample_weight=weight)
    gram_metrics = gram.metrics(frame, y, sample_weight=weight)
    np.testing.assert_array_equal(
        chain_metrics._current_coefficient_estimable, gram_metrics._current_coefficient_estimable
    )


def _lone_level_pair(extra, lam, weight_scale=1.0):
    fits = [_lone_level_fit(extra, solve, lam, weight_scale) for solve in ("auto", "gram")]
    return (*fits, _lone_level_data(extra)[2] * weight_scale)


@pytest.mark.parametrize(
    ("extra", "weight_scale"),
    [pytest.param("duplicate", 1e2, id="duplicate-x1e2"), pytest.param("alias", 1.0, id="alias")],
)
def test_a_chain_of_one_decides_an_aliased_border_as_gram_does(extra, weight_scale) -> None:
    """A duplicated column under weights x1e2, and a numeric that is a function of
    the categorical: the border has one exact null direction.  The chain forms Q
    as a sum of PSD pieces and decides rank on the Jacobi-scaled Q, so it keeps
    nullity 1 and gram's estimability where the retired scalar factor, forming Q by
    subtraction, refused 12 of 22 and 20 of 44 such fits."""
    chain, gram, weight = _lone_level_pair(extra, 0.7, weight_scale)
    width = chain._dm.shape[1] + 1
    assert width - chain.result.reml_hessian_rank == 1
    _assert_chain_of_one_is_gram(chain, gram, extra, weight)


@pytest.mark.parametrize("lam", [0.7, 1e8], ids=["moderate", "nearly-zero"])
def test_a_chain_of_one_drops_a_constant_column_as_gram_does(lam) -> None:
    """A column equal to 3 is the intercept's alias.  The chain reduces the border on
    the rows less the global centre, where the column is exactly zero: it is
    non-estimable and nothing else is, as in gram, and the objective carries no
    pseudo-determinant offset (the retired scalar factor's was 0.5 ln(1 + 3^2) = 1.1513)."""
    chain, gram, weight = _lone_level_pair("constant", lam)
    const = next(group.sl for group in chain._groups if group.name == "const")
    frame, y, _ = _lone_level_data("constant")
    estimable = chain.metrics(frame, y, sample_weight=weight)._current_coefficient_estimable
    assert not estimable[const][0]
    _assert_chain_of_one_is_gram(chain, gram, "constant", weight)


@pytest.mark.pins_behaviour
def test_a_chain_of_one_certifies_an_observed_mode_beside_a_constant_column() -> None:
    """Binomial/probit, whose observed rows reach the mode score, beside the
    constant column.  The chain's centred operator gives the column an exactly
    zero diagonal, so its score is ``(3 - mean_x) sum(r)``, the weighted mean's
    rounding times the intercept score; normalised by ``tiny`` it scored 5.4e28
    and auto raised ObservedModeNotCertifiedError where gram fits.  Normalised
    at the centring's resolution it certifies, and the fit is gram's on the
    model without the column, whose objective it must meet to
    ``reml_tol (1 + |V|)``.

    A control: the certification, the objective and the chain's data rule held
    before readers showed a certified fit's standard errors, and must after.
    Only where the reduced fit's data rule is read from changed, to its rank
    record, since its readers now show every standard error."""
    frame, latent, weight = _lone_level_data("constant", seed=4)
    y = (latent > 0.2).astype(float)  # the latent-variable form of a probit response
    reduced = frame.drop(columns="const")
    chain = _lone_level_fit(None, "auto", 0.7, data=(frame, y, weight), link="probit")
    gram = _lone_level_fit(None, "gram", 0.7, data=(reduced, y, weight), link="probit")
    assert isinstance(chain._linear_system_state.profiled_factor, ProfiledNestedSchurFactor)
    assert chain.result.direct_fallback_reason is None
    assert chain.result.reml_hessian_rank == gram.result.reml_hessian_rank
    objective = gram._reml_result.objective
    assert abs(chain._reml_result.objective - objective) <= REML_TOL * (1.0 + abs(objective))
    estimable = chain.metrics(frame, y, sample_weight=weight)._current_coefficient_estimable
    const = next(group.sl for group in chain._groups if group.name == "const")
    assert not estimable[const][0]
    # The constant column leaves the chain's penalised Hessian singular, so its readers keep
    # the data rule; the reduced fit's is positive definite and shows every standard error, so
    # the data rule there is read from its rank record.
    np.testing.assert_array_equal(
        np.delete(estimable, const), gram.result.rank_info.coefficient_estimable()
    )


def test_a_chain_of_one_fits_a_column_offset_by_a_million() -> None:
    """``1e6 + x``: the raw moments carry the offset, which the chain's global centre
    removes before any leaf statistic is formed (Chan, Golub & LeVeque 1983).  The
    retired scalar factor refused 16 of 16 such fits."""
    chain, gram, weight = _lone_level_pair("offset", 0.7)
    _assert_chain_of_one_is_gram(chain, gram, "offset", weight)


def _dyadic(values: np.ndarray) -> tuple[np.ndarray, int]:
    """``(N, e)`` with ``values = N / 2^e`` exactly, ``N`` Python integers."""
    exponent = max(
        float(value).as_integer_ratio()[1].bit_length() - 1 for value in np.unique(values)
    )
    return np.array(
        [int(Fraction(float(value)) * 2**exponent) for value in values.ravel()], dtype=object
    ).reshape(values.shape), exponent


def _exact_logdet_and_edf(model: SuperGLM, weight) -> tuple[float, float, float]:
    """``log|H_aug|``, the edf and ``kappa_s`` of the centred border Schur complement,
    from the float64 rows in exact integer arithmetic.

    Every float64 is dyadic, so ``H_aug = [X 1]' W [X 1] + blockdiag(S, 0)`` is an
    integer matrix over one power of two.  Fraction-free Gauss-Jordan (Bareiss
    1968) gives its determinant and adjugate; the edf is ``p + 1 - tr(H_aug^-1
    S_aug)``, the slope block of ``H_aug^-1`` being ``H_c^-1``.  ``Q`` eliminates
    the random effect's diagonal block, centred at the weighted column means.
    """
    dm = model._dm
    X = np.hstack([dm.toarray(), np.ones((dm.shape[0], 1))])
    size = X.shape[1]
    S = np.zeros((size, size))
    S[:-1, :-1] = build_penalty_matrix(
        dm.group_matrices, model._groups, model._reml_lambdas, size - 1, model._reml_penalties
    )
    (Xi, ex), (wi, ew), (Si, es) = _dyadic(X), _dyadic(weight), _dyadic(S)
    total = max(2 * ex + ew, es)
    H = (Xi.T @ (wi[:, None] * Xi)) * 2 ** (total - 2 * ex - ew) + Si * 2 ** (total - es)
    M = [list(row) + [int(i == j) for j in range(size)] for i, row in enumerate(H.tolist())]
    previous = 1
    for k in range(size):
        pivot = M[k][k]
        for i in range(size):
            if i != k:
                factor = M[i][k]
                M[i] = [(a * pivot - factor * b) // previous for a, b in zip(M[i], M[k])]
        previous = pivot
    adjugate = np.array([row[size:] for row in M], dtype=object)
    logdet = math.log(previous) - size * total * math.log(2.0)
    trace = Fraction(int((adjugate * Si.T).sum()) * 2 ** (total - es), previous)
    level = next(group.sl for group in model._groups if group.name == "g")
    tree = np.arange(level.start, level.stop)
    border = np.setdiff1d(np.arange(size), tree)
    Q = [
        [
            Fraction(H[i, j]) - sum(Fraction(H[i, t] * H[j, t], H[t, t]) for t in tree)
            for j in border
        ]
        for i in border
    ]
    # the intercept, last, is sheared onto the weighted column means (its own is 0)
    mean = [Fraction(H[-1, j], H[-1, -1]) for j in border[:-1]] + [Fraction(0)]
    R = np.array(
        [[Fraction(int(i == j)) for j in range(len(border))] for i in range(len(border))],
        dtype=object,
    )
    R[-1] -= np.array(mean, dtype=object)
    Qc = R.T @ np.array(Q, dtype=object) @ R
    Qc = np.array([[float(value) for value in row] for row in Qc])
    scale = 1.0 / np.sqrt(np.diag(Qc))
    kappa = float(np.linalg.cond(scale[:, None] * Qc * scale[None, :]))
    return logdet, float(size - trace), kappa


def test_a_chain_of_one_is_exact_at_a_tiny_lambda_under_large_weights() -> None:
    """lambda = 1e-8 on the random effect under weights x1e4.  The intercept's Schur
    pivot is ``sum_l w_l lambda / (w_l + lambda)``, about ``K lambda``: formed by
    subtraction it cancels to a relative 1e-2, which the retired scalar factor refused
    and gram's Cholesky of the augmented H carries into log|H|.  The chain sums
    it from positive terms.  Bounds as in ``test_nested_schur_factor.py``:
    ``gamma_tree = n_tree eps`` for the per-level sums (the largest level's rows
    and four operations), ``gamma_Q = (n + k + q + 10) eps`` for the PSD-sum Q
    and ``gamma_border = q kappa_s(Q) gamma_Q``; ``log|H|`` takes ``k gamma_tree +
    q gamma_border`` and the edf, a sum of ``p + 1`` terms at most 1, ``(p + 1)
    (gamma_tree + gamma_border)``.
    """
    chain = _lone_level_fit(None, "auto", 1e-8, weight_scale=1e4)
    assert isinstance(chain._linear_system_state.profiled_factor, ProfiledNestedSchurFactor)
    frame, _, weight = _lone_level_data(None)
    logdet, edf, kappa = _exact_logdet_and_edf(chain, weight * 1e4)
    n, size = len(frame), chain._dm.shape[1] + 1
    q = size - LONE_LEVELS
    rows = int(np.max(np.bincount(pd.factorize(frame["g"])[0])))
    gamma_tree = (rows + 4) * EPS
    gamma_border = q * kappa * (n + LONE_LEVELS + q + 10) * EPS
    assert abs(chain.result.log_det_H - logdet) <= LONE_LEVELS * gamma_tree + q * gamma_border
    assert abs(chain.result.effective_df - edf) <= size * (gamma_tree + gamma_border)


@pytest.mark.pins_behaviour
def test_a_border_effect_one_row_from_nested_is_exact_at_a_tiny_lambda() -> None:
    """The fit above with two more random effects at lambda = 1e-8, one of them in the border.

    ``ga`` is a parent of the 30 levels and joins the chain.  ``gb`` is a
    parent too but for one row, which carries 1e-13 of a row's weight and
    takes another of its levels: so it is crossed, a border block that every
    leaf but one meets on a single level.  Its within-leaf scatter is exactly
    zero in those leaves and 1e-13 of the leaf's weight in that one, the
    scale of its other Schur entries (sums of ``w_l lambda / (w_l +
    lambda)``, like the intercept's).  A pair form that subtracts raw masses
    (``diag(c) - c m' - m c' + A m m'``) leaves ``eps`` times the leaf's
    weight there, a relative 1e-3.  Bounds as above, with ``kappa_s`` of the
    centred Schur complement after the 30 levels alone.
    """
    frame, y, weight = _lone_level_data(None)
    code = frame["g"].str[1:].astype(int).to_numpy()
    row = int(np.flatnonzero(weight)[5])
    assert np.count_nonzero(weight[code == code[row]]) > 10
    parent = code // 6
    parent[row] = (parent[row] + 1) % 5
    weight = weight.copy()
    weight[row] = 1e-13
    frame = frame.assign(ga=(code % 5).astype(str), gb=parent.astype(str))
    chain = _lone_level_fit(
        None, "auto", 1e-8, weight_scale=1e4, data=(frame, y, weight), effects=("ga", "gb")
    )
    factor = chain._linear_system_state.profiled_factor
    assert isinstance(factor, ProfiledNestedSchurFactor)
    assert factor.chain_group_names == ("ga", "g")
    logdet, edf, kappa = _exact_logdet_and_edf(chain, weight * 1e4)
    n, size = len(frame), chain._dm.shape[1] + 1
    q = size - LONE_LEVELS
    rows = int(np.max(np.bincount(pd.factorize(frame["g"])[0])))
    gamma_tree = (rows + 4) * EPS
    gamma_border = q * kappa * (n + LONE_LEVELS + q + 10) * EPS
    assert abs(chain.result.log_det_H - logdet) <= LONE_LEVELS * gamma_tree + q * gamma_border
    assert abs(chain.result.effective_df - edf) <= size * (gamma_tree + gamma_border)


# ── A border column that nearly copies another (#749) ─────────────────────

# the direction ``x - [a == 0]`` also moves ``a``'s other levels, by a third of ``a[0]``,
# carrying 13% of their variance dropped and 25% kept: below half, so they are not named
NEAR_COPY_NAMES = ["x[0]", "a[0]"]
# the penalty of ``a`` at which issue #749 found the book's rank cut, within 1e-4 of the
# cut measured on Haswell and SkylakeX kernels
NEAR_COPY_EDGE = 1.1047752232666223e-9


@cache
def near_copy_book():
    """The #749 book: ``x`` is the indicator of level 0 of ``a`` plus noise of scale 1e-8.

    1,000 rows; ``leaf`` (65 levels) is eliminated and ``a`` (4 levels) sits in the border
    beside ``x``.  The border direction ``x - [a == 0]`` is real but carries 1e-16 of the
    column's squared size, so the penalty on ``a`` sets its side of the rank cut: 0.45
    times the cut at 5e-10 (dropped) and 1.8 times at 2e-9 (kept).
    """
    rng = np.random.default_rng(1911)
    n = 1000
    a = rng.integers(0, 4, n)
    a[:4] = np.arange(4)
    leaf = rng.integers(0, 65, n)
    noise = rng.normal(size=n)
    weight = rng.uniform(0.5, 2.0, n)
    weight[:4] = 1.0
    x = (a == 0).astype(float) + 1e-8 * noise
    frame = pd.DataFrame({"a": a.astype(str), "leaf": leaf.astype(str), "x": x})
    y = rng.normal(size=n) + np.sin(a) + 0.2 * x
    return frame, y, weight


def _warned_names(caught) -> list[str] | None:
    """The coefficients a ``WeakIdentificationWarning`` names, ``None`` without one."""
    for record in caught:
        found = re.search(
            r"(?:\)|separate them): (.*?)\. (?:They stay|The fit)", str(record.message)
        )
        if issubclass(record.category, WeakIdentificationWarning) and found:
            return found.group(1).split(", ")
    return None


def _fit_warned(model: SuperGLM, frame, y, **kwargs) -> tuple[SuperGLM, list[str] | None]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(frame, y, **kwargs)
    return model, _warned_names(caught)


def near_copy_fit(lam: float, order=None) -> tuple[SuperGLM, list[str] | None]:
    """The book with ``a`` held at ``lam``, rows in ``order``, and the names its warning gives."""
    frame, y, weight = near_copy_book()
    if order is not None:
        frame, y, weight = frame.iloc[order].reset_index(drop=True), y[order], weight[order]
    features = {
        "x": Numeric(),
        "a": RandomEffect(lambda_policy=LambdaPolicy.fixed(lam)),
        "leaf": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0)),
    }
    model = SuperGLM(
        family="gaussian", features=features, direct_solve="structured", selection_penalty=0
    )
    return _fit_warned(model, frame, y, sample_weight=weight)


def _copies_fit(noise_scale: float) -> tuple[SuperGLM, list[str] | None]:
    """``z = x + noise_scale * noise`` beside ``x`` and a 100-level random effect, 24,000 rows."""
    rng = np.random.default_rng(89231)
    n = 24_000
    x, noise = rng.normal(size=(2, n))
    region = rng.integers(100, size=n)
    effects = rng.normal(0, 0.35, size=100)
    y = 0.8 * x + effects[region] + rng.normal(0, 0.4, n)
    weight = rng.uniform(0.7, 1.3, n)
    offset = rng.uniform(-0.25, 0.25, n)
    frame = pd.DataFrame({"x": x, "z": x + noise_scale * noise, "region": region.astype(str)})
    features = {
        "x": Numeric(),
        "z": Numeric(),
        "region": RandomEffect(lambda_policy=LambdaPolicy.fixed(2.0)),
    }
    model = SuperGLM(
        family="gaussian", features=features, direct_solve="structured", selection_penalty=0
    )
    return _fit_warned(model, frame, y + offset, sample_weight=weight, offset=offset)


def _published(model: SuperGLM) -> tuple:
    """Every number a user reads off the fit, for a bitwise comparison."""
    p = len(model.result.beta)
    variance = covariance_selected_diagonal(model._coef_covariance[0], np.arange(p))
    return (
        model.result.beta.tobytes(),
        float(model.result.deviance),
        variance.tobytes(),
        str(model.summary()),
    )


def test_a_kept_near_copy_is_named_and_moves_no_number(monkeypatch) -> None:
    """#749: a border direction kept within 32 times its rank cut is named, read-only.

    There its estimate carries little information, as a dropped direction's does, so the
    fit gives the same ``WeakIdentificationWarning`` naming the coefficients whose variance
    the direction carries: ``x`` and ``a[0]`` at penalty 2e-9 (1.8 times the cut), ``x``
    and ``z`` on the copies book at noise 4e-6 and 1e-5 (2.1 and 13 times).  Far above
    the band nothing is named (penalty 1e-6, 907 times; noise 1e-4, 1,319 times).  The
    names reach nothing else: the factor's weakly identified slopes (which REML's
    disclosure reads) and the indices the standard-error rule reads
    stay empty, and with the reader removed every published number is bitwise the same.
    """
    kept, names = near_copy_fit(2e-9)
    assert names == NEAR_COPY_NAMES
    assert kept.diagnostics()["_model"]["weakly_identified"] == NEAR_COPY_NAMES
    assert kept._linear_system_state.profiled_factor.weakly_identified_slopes == ()
    assert kept._reml_profile["reml_weakly_identified"] == ()
    # the read border keeps its fields and its two inverses, never the reader's eigenbasis
    border = kept._linear_system_state.profiled_factor.augmented_factor._border
    held = set(vars(border)) - {field.name for field in dataclasses.fields(border)}
    assert held <= {"inverse", "inverse_data"}, held
    for noise_scale in (4e-6, 1e-5):
        assert _copies_fit(noise_scale)[1] == ["x[0]", "z[0]"]
    assert near_copy_fit(1e-6)[1] is None
    assert _copies_fit(1e-4)[1] is None

    published = _published(kept)
    monkeypatch.setattr(BorderFactor, "near_cut_reading", lambda *_args, **_kwargs: None)
    silent, names = near_copy_fit(2e-9)
    assert names is None
    assert _published(silent) == published


def _copies_spline_fit(
    noise_scale: float, z_units: float = 1.0, x_units: float = 1.0
) -> tuple[SuperGLM, list[str]]:
    """``z = x + noise_scale * noise`` (times ``z_units``, ``x`` times ``x_units``) beside a P-spline of ``t``, 4,000 rows."""
    rng = np.random.default_rng(89231)
    n = 4000
    x, noise = rng.normal(size=(2, n))
    region = rng.integers(100, size=n)
    effects = rng.normal(0, 0.35, size=100)
    t = rng.uniform(0, 1, n)
    y = 0.8 * x + effects[region] + np.sin(2 * np.pi * t) + rng.normal(0, 0.4, n)
    weight = rng.uniform(0.7, 1.3, n)
    z = z_units * (x + noise_scale * noise)
    frame = pd.DataFrame({"x": x_units * x, "z": z, "t": t, "region": region.astype(str)})
    features = {
        "x": Numeric(),
        "z": Numeric(),
        "t": Spline(kind="ps", lambda_policy=LambdaPolicy.fixed(1.0)),
        "region": RandomEffect(lambda_policy=LambdaPolicy.fixed(2.0)),
    }
    model = SuperGLM(
        family="gaussian", features=features, direct_solve="structured", selection_penalty=0
    )
    return _fit_warned(model, frame, y, sample_weight=weight)


def test_a_nested_near_copy_names_the_coefficients_whose_variance_it_carries() -> None:
    """#807: the border direction ``x - z`` names ``x`` and ``z``, never the spline beside them.

    The direction also moves the columns of ``t``'s spline, by up to 8e-7 of its size
    (scaled, above its resolution), yet carries at most 2e-4 of those coefficients'
    variance, so it names ``x`` and ``z`` alone (Belsley, Kuh & Welsch's proportion, as on
    the sz factor): dropped at
    noise 2e-6, where every spline column was named and left out of the mode certificate
    and REML's reading, and kept at 1e-5 (where the kept side named them too). With ``z``
    in nanoseconds the share has no units and the names stay; the floor in coefficient
    units named ``x`` without ``z`` there, and the certificate gated ``z``'s score, which
    the direction leaves unresolved, and refused convergence. Mutation: master's rule,
    every column above ``sqrt(eps)`` of the direction's largest entry, fails each case.
    """
    dropped, names = _copies_spline_fit(2e-6)
    factor = dropped._linear_system_state.profiled_factor
    assert factor.border_certificate.rank < factor.border_certificate.width
    assert names == ["x[0]", "z[0]"]
    assert factor.weakly_identified_slopes == (0, 1)
    assert dropped._reml_profile["reml_weakly_identified"] == (0, 1)

    kept, names = _copies_spline_fit(1e-5)
    factor = kept._linear_system_state.profiled_factor
    assert factor.border_certificate.rank == factor.border_certificate.width
    assert names == ["x[0]", "z[0]"]
    assert factor.near_cut_slopes == (0, 1)
    assert factor.weakly_identified_slopes == ()

    rescaled, names = _copies_spline_fit(2e-6, z_units=1e9)
    assert names == ["x[0]", "z[0]"]
    assert rescaled._linear_system_state.profiled_factor.weakly_identified_slopes == (0, 1)
    assert bool(rescaled._reml_result.converged)


def test_a_near_copy_flips_with_row_order_only_inside_a_named_window(monkeypatch) -> None:
    """#749's accepted limit: near the cut row order can pick the side, and both are named.

    1% either side of the edge the issue found, every chunk size and row order gives one
    rank, dropped below and kept above, with the same names.  At the edge row order may
    pick either (seed 14's order drops it on the machine where it was measured, the other
    eight keep it), so the test asserts what holds on both sides and never that a flip
    happens: every fit names the same coefficients, and the fits differ along
    ``x - [a == 0]``, whose row values are at most ``c = max_r |x_r - [a_r = 0]|``
    (3e-8).  Fitted values therefore differ by at
    most ``|d beta_x| c``, ``d beta_x`` the spread of ``x``'s coefficient, doubled for the
    compensating level, plus ``n p u`` of their size for the other directions' rounding;
    the Gaussian deviance ``sum w (y - mu)^2`` by at most that times ``sum w |2 (y - mu)|``.
    """
    orders = [None] + [np.random.default_rng(seed).permutation(1000) for seed in range(3)]
    for lam, rank in ((0.99 * NEAR_COPY_EDGE, (3, 70)), (1.01 * NEAR_COPY_EDGE, (4, 71))):
        for chunk in (8192, 64):
            for order in orders:
                with monkeypatch.context() as patch:
                    patch.setitem(moments._nested_pass.__kwdefaults__, "chunk_size", chunk)
                    model, names = near_copy_fit(lam, order)
                profile = model._reml_profile
                assert (profile["structured_border_rank"], model.result.reml_hessian_rank) == rank
                assert names == NEAR_COPY_NAMES

    frame, y, weight = near_copy_book()
    contrast = float(np.max(np.abs(frame["x"] - (frame["a"] == "0"))))
    coefficients, fitted, deviances = [], [], []
    for seed in (*range(8), 14):
        model, names = near_copy_fit(NEAR_COPY_EDGE, np.random.default_rng(seed).permutation(1000))
        assert names == NEAR_COPY_NAMES
        coefficients.append(
            model.result.beta[next(g.start for g in model._groups if g.name == "x")]
        )
        fitted.append(np.asarray(model.predict(frame)))
        deviances.append(model.result.deviance)
    fitted = np.array(fitted)
    size = float(np.max(np.abs(fitted)))
    bound = 2.0 * np.ptp(coefficients) * contrast + len(y) * 71 * EPS / 2 * size
    assert np.max(np.ptp(fitted, axis=0)) <= bound
    residual = float(np.sum(weight * np.abs(2.0 * (y - fitted.mean(axis=0)))))
    assert np.ptp(deviances) <= bound * residual + len(y) * EPS * max(deviances)


def test_a_factor_smooth_border_names_a_kept_near_copy() -> None:
    """#749 on the fs factor: its border keeps ``x - z``, ``z = x + 3e-5 noise``.

    It sits 7.1 times the rank cut, and the factor names its columns as it names a
    dropped direction's; read-only there as on a nested chain.
    """
    rng = np.random.default_rng(749)
    n = 4000
    x, noise, t = rng.normal(size=n), rng.normal(size=n), rng.uniform(0, 1, n)
    g = rng.integers(0, 12, n)
    y = 0.8 * x + np.sin(2 * np.pi * t) * (1 + 0.1 * g) + rng.normal(0, 0.4, n)
    weight = rng.uniform(0.7, 1.3, n)
    frame = pd.DataFrame({"x": x, "z": x + 3e-5 * noise, "t": t, "g": g.astype(str)})
    term = FactorSmooth("t", group="g", k=6, lambda_policy=LambdaPolicy.fixed(1.0))
    model = SuperGLM(
        family="gaussian",
        features={"x": Numeric(), "z": Numeric()},
        interactions=[term],
        direct_solve="structured",
        selection_penalty=0,
    )
    model, names = _fit_warned(model, frame, y, sample_weight=weight)
    assert names == ["x[0]", "z[0]"]
    assert model._linear_system_state.profiled_factor.weakly_identified_slopes == ()
    assert model._reml_profile["reml_weakly_identified"] == ()


def _routed_copies_fit(noise_scale: float, direct_solve: str):
    """``z = x + noise_scale * noise`` beside ``x`` and a 30-level random effect, 3,000 rows."""
    rng = np.random.default_rng(802)
    n = 3000
    x, noise = rng.normal(size=(2, n))
    region = rng.integers(30, size=n)
    y = 0.8 * x + rng.normal(0, 0.35, size=30)[region] + rng.normal(0, 0.4, n)
    weight = rng.uniform(0.7, 1.3, n)
    frame = pd.DataFrame({"x": x, "z": x + noise_scale * noise, "region": region.astype(str)})
    features = {
        "x": Numeric(),
        "z": Numeric(),
        "region": RandomEffect(lambda_policy=LambdaPolicy.fixed(2.0)),
    }
    model = SuperGLM(
        family="gaussian", features=features, direct_solve=direct_solve, selection_penalty=0
    )
    return (frame, *_fit_warned(model, frame, y, sample_weight=weight))


def test_dense_and_structured_fits_of_a_near_copy_agree_or_the_dense_one_names_it() -> None:
    """#802: the two routes keep or drop ``x - z`` alike, or both fits name ``x``, ``z``.

    A structured fit drops the direction below its border's scatter cut (``tau``, about
    1.4e-12 of its scaled curvature here), a dense fit only below its row factor's (about
    4e-16). Between the two the decisions differ: at noise 3e-7 (curvature 4.5e-14) the
    structured fit splits the effect and the dense one keeps a cancelling pair. Both name
    it because the structured fit checks the dropped direction on the rows, where it is
    not an exact copy.
    At 4e-6 both keep the pair inside the band of the cut and both name it; an exact copy
    (noise 0) and a direction far above the band (noise 1e-4) are named by neither. Where
    the decisions agree, fitted values agree to the pair's coefficient spread along
    ``x - z`` plus ``n p u`` of their size.
    """
    for noise_scale in (0.0, 3e-7, 4e-6, 1e-4):
        frame, structured, structured_names = _routed_copies_fit(noise_scale, "structured")
        _, dense, dense_names = _routed_copies_fit(noise_scale, "gram")
        if structured.result.reml_hessian_rank != dense.result.reml_hessian_rank:
            assert structured_names == dense_names == ["x[0]", "z[0]"], noise_scale
            continue
        assert structured_names == dense_names, noise_scale
        index = next(group.start for group in structured._groups if group.name == "x")
        spread = abs(structured.result.beta[index] - dense.result.beta[index])
        fitted = np.asarray(structured.predict(frame)), np.asarray(dense.predict(frame))
        contrast = float(np.max(np.abs(frame["x"] - frame["z"])))
        size = float(np.max(np.abs(fitted[1])))
        width = len(dense.result.beta) + 1
        bound = 2.0 * spread * contrast + len(frame) * width * EPS / 2 * size
        assert float(np.max(np.abs(fitted[0] - fitted[1]))) <= bound, noise_scale


def _pair_beside_an_effect(width, names=("x", "z")):
    """Fit a structured Gaussian model with ``z`` within ``width`` of ``x`` beside a 200-level effect."""
    rng = np.random.default_rng(5)
    n = 3000
    x, gap, site = rng.uniform(0, 2e6, n), rng.uniform(-1, 1, n), rng.integers(0, 200, n)
    y = 1e-6 * x + rng.normal(0, 0.5, 200)[site] + rng.normal(size=n)
    frame = pd.DataFrame({"x": x, "z": x + width * gap, "site": [f"s{i}" for i in site]})
    features = {**{name: Numeric() for name in names}, "site": RandomEffect()}
    model = SuperGLM(family="gaussian", features=features, direct_solve="structured")
    return frame, *_fit_warned(model, frame, y)


def test_a_dropped_near_copy_is_named_and_leaves_every_other_error() -> None:
    """Name a dropped near copy, blank the pair and intercept, and keep all other errors.

    The structured fit drops ``z - x`` (size 1e-7 relative to the columns), names
    only ``x`` and ``z`` in the warning and diagnostics, blanks ``Intercept``, ``x``
    and ``z`` in every summary and robust table, and matches the one-column model's
    remaining robust and prediction standard errors.
    """
    frame, model, names = _pair_beside_an_effect(0.1)
    _, single, _ = _pair_beside_an_effect(0.1, names=("x",))
    assert names == model.diagnostics()["_model"]["weakly_identified"] == ["x[0]", "z[0]"]
    new = frame.iloc[:200].assign(site=frame["site"].to_numpy()[-200:])
    for robust in (None, {}, {"cluster": frame["site"].to_numpy()}):
        pair, one = (
            None if robust is None else m.sandwich_covariance(**robust) for m in (model, single)
        )
        rows = {row.name: row.se for row in model.summary(covariance=pair)._coef_rows}
        shown = np.array([rows["Intercept"], rows["x"], rows["z"]], dtype=float)
        assert np.isnan(shown).all()
        if robust is not None:
            assert np.flatnonzero(np.isnan(pair.se)).tolist() == [0, 1, 2]
            np.testing.assert_allclose(pair.se[3:], one.se[2:], rtol=1e-5)
        for rows, effects in itertools.product((frame, new), ("conditional", "population")):
            errors, expected = (
                m.predict_link(rows, se_fit=True, covariance=c, random_effects=effects)[1]
                for m, c in ((model, pair), (single, one))
            )
            np.testing.assert_allclose(errors, expected, rtol=1e-5)


def _named_pair(x, z, site, penalty):
    rng = np.random.default_rng(9)
    y = (x - x.min()) / np.ptp(x) + rng.normal(0, 0.4, site.max() + 1)[site]
    frame = pd.DataFrame({"x": x, "z": z, "site": site.astype(str)})
    effect = RandomEffect(lambda_policy=LambdaPolicy.fixed(penalty))
    features = {"x": Numeric(), "z": Numeric(), "site": effect}
    model = SuperGLM(family="gaussian", features=features, direct_solve="structured")
    model, names = _fit_warned(model, frame, y + rng.normal(size=len(x)))
    assert model._linear_system_state.profiled_factor.rank_truncated
    return names


def test_two_clocks_in_unix_seconds_are_named_and_a_copy_in_milliseconds_is_not() -> None:
    """Name near-copy timestamps at a large origin while staying silent on a scaled copy.

    Shifting columns by a weighted row before centring prevents a 1.7e9-second origin
    from hiding a microsecond near copy or falsely flagging an exact millisecond copy.
    """
    rng = np.random.default_rng(3)
    x, site = 1.7e9 + rng.uniform(0, 20, 2000), np.arange(2000) % 100
    assert _named_pair(x, x + rng.uniform(-1e-5, 1e-5, 2000), site, 3.0) == ["x[0]", "z[0]"]
    assert _named_pair(x, 1000.0 * x, site, 3.0) is None


def test_an_adjustment_constant_by_level_is_named_at_a_small_penalty() -> None:
    """Name a dropped near copy whose difference is constant within each random-effect level.

    Including the random-effect penalty in the dropped direction's curvature ensures a
    small level-constant adjustment is still named even at a small fixed penalty.
    """
    rng = np.random.default_rng(3)
    x, site = rng.uniform(0, 2e6, 1800), np.arange(1800) % 90
    assert _named_pair(x, x + rng.uniform(-1, 1, 90)[site], site, 0.2) == ["x[0]", "z[0]"]


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("width, dropped", [(0.0, True), (1e3, False)])
def test_an_exact_copy_and_an_ordinary_pair_are_not_named(width, dropped) -> None:
    """Pin silence on an exact copy and on a well-separated pair beside a random effect."""
    _, model, names = _pair_beside_an_effect(width)
    assert model._linear_system_state.profiled_factor.rank_truncated == dropped
    assert names is None


def test_a_dense_fit_reads_its_near_copies_at_the_rank_of_its_identified_part() -> None:
    """Excluded slopes that alias each other leave the dense reader's kept directions alone.

    ``a`` and ``b`` repeat one another on a single row of weight 1e-20: both are excluded
    weak slopes, and ``a - b`` is a null direction of the full Hessian that ``H_c[I, I]``
    does not have. The kept directions of ``H_c[I, I]`` are counted by its own rank, so
    ``x - z`` (noise 3e-7, kept by the dense fit inside the band of a structured cut) is
    still read and ``x``, ``z`` are named beside the excluded pair.
    """
    rng = np.random.default_rng(802)
    n = 3000
    x, noise = rng.normal(size=(2, n))
    region = rng.integers(30, size=n)
    y = 0.8 * x + rng.normal(0, 0.35, size=30)[region] + rng.normal(0, 0.4, n)
    weight = rng.uniform(0.7, 1.3, n)
    weight[0] = 1e-20
    spike = np.zeros(n)
    spike[0] = 1.0
    frame = pd.DataFrame(
        {"x": x, "z": x + 3e-7 * noise, "a": spike, "b": spike, "region": region.astype(str)}
    )
    features = {
        **{name: Numeric() for name in ("x", "z", "a", "b")},
        "region": RandomEffect(lambda_policy=LambdaPolicy.fixed(2.0)),
    }
    model = SuperGLM(family="gaussian", features=features, direct_solve="gram", selection_penalty=0)
    model, names = _fit_warned(model, frame, y, sample_weight=weight)
    assert names == ["x[0]", "z[0]", "a[0]", "b[0]"]


def _off_copy_rows(model: SuperGLM, frame) -> list[int] | None:
    """The rows ``NonEstimablePredictionWarning`` names among four on and four off ``z = x``.

    Rows 0-3 are training rows with ``z = x``; rows 4-7 the same rows with ``z = x + 0.5``.
    ``None`` when nothing warns.
    """
    on = frame.iloc[:4].assign(z=frame["x"].iloc[:4])
    off = on.assign(z=on["x"] + 0.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(pd.concat([on, off], ignore_index=True))
    found = [r for r in caught if issubclass(r.category, NonEstimablePredictionWarning)]
    assert len(found) <= 1
    return [int(row) for row in found[0].message.rows] if found else None


def test_both_routes_warn_on_rows_that_split_a_copy_they_both_dropped() -> None:
    """#802: a prediction off ``z = x`` warns on both routes when both dropped ``x - z``.

    Along a dropped direction the published split is the route's convention (structured:
    the minimum-norm ``x = z``; dense: a representative column), so a row with ``z != x``
    reads the convention, not the data. Both routes test the row against the directions
    their fit left null (Lenth 2015, ``predict.lm``'s ``"warnif"``): an exact copy and a
    near copy below both cuts (noise 3e-9).
    """
    for noise_scale in (0.0, 3e-9):
        for direct_solve in ("structured", "gram"):
            frame, model, _ = _routed_copies_fit(noise_scale, direct_solve)
            assert model.result.reml_hessian_rank == 32, (noise_scale, direct_solve)
            assert _off_copy_rows(model, frame) == [4, 5, 6, 7], (noise_scale, direct_solve)


def test_a_structured_fit_warns_on_rows_that_split_a_near_copy_only_it_dropped() -> None:
    """#802: at noise 3e-7 the structured border drops ``x - z`` and a dense fit keeps it.

    The structured fit's ``x = z`` split is its convention, so rows off ``z = x`` warn;
    the dense fit identified the direction (and names it as weakly identified), so its
    predictions are the data's and none warns.
    """
    frame, structured, _ = _routed_copies_fit(3e-7, "structured")
    _, dense, _ = _routed_copies_fit(3e-7, "gram")
    assert structured.result.reml_hessian_rank == 32
    assert dense.result.reml_hessian_rank == 33
    assert _off_copy_rows(structured, frame) == [4, 5, 6, 7]
    assert _off_copy_rows(dense, frame) is None


def _copies_features() -> dict:
    return {
        "x": Numeric(),
        "z": Numeric(),
        "region": RandomEffect(lambda_policy=LambdaPolicy.fixed(2.0)),
    }


def test_a_dense_fit_names_a_near_copy_a_large_leaf_lets_a_structured_fit_drop() -> None:
    """A structured cut charges its leaf sums' rounding, ``(n_leaf + 16) eps`` of the largest.

    300,000 rows, 297,000 of them in one random-effect level: the leaf sums' rounding
    (6.6e-11) is 36 times the scatter's (1.8e-12), so the border drops ``x - z`` at noise
    1.6e-5 (scaled curvature 1.27e-10, cut 1.36e-10), above 32 times the scatter's
    rounding alone. A dense fit keeps the pair and names it: its window charges the same
    rounding for the same leaf (``moments.leaf_rounding``).
    """
    rng = np.random.default_rng(82)
    n = 300_000
    x, e, error = rng.normal(size=(3, n))
    region = np.where(np.arange(n) < 297_000, "a", "b")
    frame = pd.DataFrame({"x": x, "z": x + 1.6e-5 * e, "region": region})
    y = 0.8 * x + 0.3 * e + 0.4 * error
    fits = {
        route: _fit_warned(
            SuperGLM(
                family="gaussian",
                features=_copies_features(),
                direct_solve=route,
                selection_penalty=0,
            ),
            frame,
            y,
        )
        for route in ("structured", "gram")
    }
    assert fits["structured"][0].result.reml_hessian_rank == 4
    assert fits["gram"][0].result.reml_hessian_rank == 5
    assert fits["gram"][1] == ["x[0]", "z[0]"]


@pytest.mark.pins_behaviour
def test_an_exact_alias_moved_by_its_border_rounding_is_never_named() -> None:
    """An exact alias's computed curvature moves by up to the formed border's rounding ``u_s``.

    ``z = 7 x`` on a two-column border whose bound ``U`` is the row pass's rounding of 8,192
    rows on each diagonal (``moments.leaf_rounding``): the formed matrix may move by
    ``sqrt(U_i U_j)`` entrywise, as another BLAS kernel's sums move it a few units in the
    last place. Moved by up to that along the alias, its scaled eigenvalue rises from
    rounding to thousands of times the eigensolver's resolution, and the border still
    truncates it and names nothing: ``near_cut_spectrum`` charges ``u_s`` beside the
    eigensolver's error. Pins master's silence on a truncated exact alias (master names
    kept directions only), which the window about the cut must keep.
    """
    from superglm.solvers._structured.border import factor_border
    from superglm.solvers.rank import _eigensolver_relative_bar

    Q = 4096.0 * np.array([[1.0, 7.0], [7.0, 49.0]])
    # the scatter's and the leaf sums' rounding: (8192 + 21) eps and (1639 + 16) eps
    U = (8192 + 21 + 1639 + 16) * EPS * np.diag(Q)
    root = np.sqrt(U) * np.array([1.0, -1.0])
    values = np.zeros(2)
    for move in (0.0, 0.5, 0.9):
        perturbed = Q + move * np.outer(root, root)
        border = factor_border(perturbed, np.zeros((2, 2)), U, None, term_name="t")
        values, _, near = border.near_cut_spectrum()
        assert border.certificate.rank == 1, move
        assert not np.any(near), move
    assert values[0] > 1e3 * _eigensolver_relative_bar(2) * values[-1]


def test_a_dense_fit_names_every_coefficient_its_near_copies_carry_together() -> None:
    """Three near pairs ``z = x + 8e-7 E D O'`` spread ``x0``'s variance over three directions.

    Each sign triple ``x = (a, b, c)`` repeats 12 times in each of 30 levels, with
    ``E = (ab, ac, bc)``, ``D = diag(sqrt(1, 1.35, 1.9))`` and ``O`` the unit rows
    ``(1, 1, 1)``, ``(1, -1, 0)``, ``(1, 1, -2)``: ``x0`` and ``z0`` take 46%, 33% and 21% of
    their variance from the three near-cut directions, under half from each and nearly all
    from their span. A dense fit
    keeps all three and names all six coefficients, the directions' proportions combined
    (Belsley, Kuh & Welsch 1980, ch. 3).
    """
    signs = np.array([[a, b, c] for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)])
    X = np.tile(np.repeat(signs, 12, axis=0), (30, 1))
    region = np.repeat(np.arange(30), 96)
    a, b, c = X.T
    rotation = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0], [1.0, 1.0, -2.0]])
    rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
    spread = np.column_stack([a * b, a * c, b * c]) * np.sqrt([1.0, 1.35, 1.9])
    Z = X + 8e-7 * spread @ rotation.T
    rng = np.random.default_rng(3)
    y = X @ [0.5, -0.3, 0.2] + rng.normal(0, 0.3, 30)[region] + rng.normal(0, 0.4, len(X))
    columns = {**{f"x{i}": X[:, i] for i in range(3)}, **{f"z{i}": Z[:, i] for i in range(3)}}
    features = {
        **{name: Numeric() for name in columns},
        "region": RandomEffect(lambda_policy=LambdaPolicy.fixed(2.0)),
    }
    model = SuperGLM(family="gaussian", features=features, direct_solve="gram", selection_penalty=0)
    model, names = _fit_warned(model, pd.DataFrame({**columns, "region": region.astype(str)}), y)
    assert model.result.reml_hessian_rank == 37
    assert names == ["x0[0]", "x1[0]", "x2[0]", "z0[0]", "z1[0]", "z2[0]"]


def test_the_prediction_check_reads_a_random_effect_by_its_level_codes(monkeypatch) -> None:
    """A random effect's rows are read from their codes, never one-hot rows of its levels' width.

    Each checked row is ``(e_k - c) / D`` on the effect's columns, so its projection and norm
    come from its level's row of the null basis and the shared centre
    (``estimability_ops._one_hot_reductions``): ``transform`` never runs, and every share
    equals the explicit rows' to the rounding of their sums, conditional and population.
    """
    from superglm._frame import as_eager_frame
    from superglm.model.base import _prediction_plan, _term_columns
    from superglm.model.estimability_ops import data_null_directions, prediction_shares

    frame, model, _ = _routed_copies_fit(0.0, "structured")
    calls: list[int] = []
    transform = RandomEffect.transform
    monkeypatch.setattr(
        RandomEffect, "transform", lambda spec, x: calls.append(len(x)) or transform(spec, x)
    )
    assert _off_copy_rows(model, frame) == [4, 5, 6, 7]
    assert calls == []
    monkeypatch.undo()

    on = frame.iloc[:4].assign(z=frame["x"].iloc[:4])
    rows = as_eager_frame(pd.concat([on, on.assign(z=on["x"] + 0.5)], ignore_index=True))
    null, plan = data_null_directions(model), _prediction_plan(model)
    for mode in ("conditional", "population"):
        parts = [np.full((8, 1), 1.0 / null.alpha_scale)]
        duals = [np.zeros((1, null.dual.shape[1]))]
        for term in (*plan["features"], *plan["interactions"]):
            index = np.asarray(term["beta_idx"], dtype=np.intp)
            covered = index[null.scale[index] > 0.0]
            skipped = mode == "population" and isinstance(term["spec"], RandomEffect)
            design = term["spec"].transform(*_term_columns(term, rows)) * (not skipped)
            design = design[:, null.scale[index] > 0.0]
            parts.append((design - null.centre[covered]) / null.scale[covered])
            duals.append(null.dual[covered])
        explicit, dual = np.hstack(parts), np.vstack(duals)
        expected = np.linalg.norm(explicit @ dual, axis=1) / np.linalg.norm(explicit, axis=1)
        shares = prediction_shares(model, rows, plan, mode)
        np.testing.assert_allclose(shares, expected, rtol=0, atol=explicit.shape[1] * EPS)


@cache
def small_copies_book():
    """``z = x + 4e-6 noise`` beside ``x`` and a 16-level random effect, 1,800 rows.

    Returns the frame, a Gaussian response and an NB2 count response.  Every fit below
    keeps the direction ``x - z`` inside the band: about 13 times the rank cut on a
    three-fold training split, 8.8 times on the NB2 fit.
    """
    rng = np.random.default_rng(42)
    n = 1800
    region = rng.integers(16, size=n)
    x, noise = rng.normal(size=(2, n))
    mu = np.exp(0.5 + 0.2 * x + rng.normal(0, 0.45, size=16)[region])
    frame = pd.DataFrame({"x": x, "z": x + 4e-6 * noise, "region": region.astype(str)})
    counts = rng.negative_binomial(2.5, 2.5 / (2.5 + mu)).astype(float)
    return frame, np.log(mu) + rng.normal(0, 0.4, n), counts


def _small_copies_model(family, policy) -> SuperGLM:
    features = {"x": Numeric(), "z": Numeric(), "region": RandomEffect(lambda_policy=policy)}
    return SuperGLM(
        family=family, features=features, direct_solve="structured", selection_penalty=0
    )


def _weak_names(caught) -> list[list[str] | None]:
    """The names each ``WeakIdentificationWarning`` among ``caught`` gives, in order."""
    return [
        _warned_names([record])
        for record in caught
        if issubclass(record.category, WeakIdentificationWarning)
    ]


def _counted_reads(monkeypatch) -> list[int]:
    """One entry per eigendecomposition the kept-side reader makes; a renamed reader reads none."""
    reads: list[int] = []
    spectrum = getattr(BorderFactor, "near_cut_spectrum", None)
    monkeypatch.setattr(
        BorderFactor,
        "near_cut_spectrum",
        lambda self: reads.append(1) or spectrum(self),
        raising=False,
    )
    return reads


def test_a_score_only_cross_validation_reads_no_kept_near_copy(monkeypatch) -> None:
    """#749: a fold ``cross_validate`` scores and drops names nothing, and scores the same.

    No estimator reaches the caller and every scorer is built in, so the kept side is
    read on no fold: with ``WeakIdentificationWarning`` raised as an error the three
    deviances are those of a run returning its estimators, which carry the names.  Read
    there, each fold warned, and the error scored every fold NaN.  Mutation: the fold
    clone without ``_scored_only``.
    """
    from sklearn.model_selection import KFold

    frame, y, _ = small_copies_book()
    model = _small_copies_model("gaussian", LambdaPolicy.fixed(1.0))
    reads = _counted_reads(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kept = cross_validate(
            model, frame, y, cv=KFold(3), fit_mode="fit_reml", return_estimators=True
        )
    assert _weak_names(caught) == [["x[0]", "z[0]"]] * 3
    assert [est.diagnostics()["_model"]["weakly_identified"] for est in kept.estimators] == [
        ["x[0]", "z[0]"]
    ] * 3
    assert len(reads) == 3

    reads.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", WeakIdentificationWarning)
        scored = cross_validate(model, frame, y, cv=KFold(3), fit_mode="fit_reml")
    assert reads == []
    assert scored.fold_scores["deviance"].to_list() == kept.fold_scores["deviance"].to_list()


@pytest.mark.pins_behaviour
def test_an_nb2_theta_alternation_names_a_kept_near_copy_once(monkeypatch) -> None:
    """#749: automatic NB2 theta discloses the fit it publishes, not the fits it replaces.

    The alternation finalizes a REML fit at each theta and keeps the last; each fit holds
    its weak-identification warning and kept-side read in place of the one before, so
    one read and one warning name ``x`` and ``z`` on the published fit.  Read on each,
    the fits gave one warning apiece.  Mutation: the disclosure made at each finalize.
    """
    from superglm.model import fit_ops

    frame, _, counts = small_copies_book()
    finalized: list[int] = []
    finalize = fit_ops.finalize_reml_fit
    monkeypatch.setattr(
        fit_ops,
        "finalize_reml_fit",
        lambda *args, **kwargs: finalized.append(1) or finalize(*args, **kwargs),
    )
    moves = fit_ops._theta_moves
    monkeypatch.setattr(fit_ops, "_theta_moves", lambda *args: len(finalized) < 2 or moves(*args))
    reads = _counted_reads(monkeypatch)
    model = _small_copies_model(families.nb2(theta="auto"), None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(frame, counts)
    assert len(finalized) >= 2  # the alternation replaced a fit
    assert _weak_names(caught) == [["x[0]", "z[0]"]]
    assert model.diagnostics()["_model"]["weakly_identified"] == ["x[0]", "z[0]"]
    assert len(reads) == 1
    assert "_held_weak_identification" not in vars(model)


def test_a_weak_direction_at_a_zero_cut_still_names_its_column():
    """At a zero rank cut a weak direction's variance is infinite, and it carries all of it.

    With no data curvature and only a vanishing penalty, the border certifies its one
    direction weak; that direction must still name the column it moves.
    """
    import warnings

    from superglm.solvers._structured.border import factor_border

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        factor = factor_border(
            np.array([[0.0]]), np.array([[1e-20]]), np.array([1e-15]), None, term_name="probe"
        )
    assert factor.weak_named_columns() == (0,)


def test_a_nested_mode_is_certified_on_the_directions_the_border_keeps() -> None:
    """The mode certificate tests the score a solve can act on, whatever the warning names.

    On the #749 book with ``x = [a == 0] + 2e-7 noise`` and ``y = noise`` the border drops
    ``x - [a == 0]``, which also moves ``a[1..3]`` by less than half their variance, so
    they are not named. A solve leaves the score along a dropped direction where it is;
    read raw, ``a[1..3]``'s scores carried 1.4e-7 of it against the 1e-8 bar and the fit
    stagnated. The certificate tests every slope's score less that part
    (``unresolved_slopes``): the fit converges, to the numbers it reached before, and the
    names stay a disclosure.
    """
    frame, _, weight = near_copy_book()
    noise = np.random.default_rng(1911).normal(size=len(frame))
    frame = frame.assign(x=(frame["a"] == "0") + 2e-7 * noise)
    features = {
        "x": Numeric(),
        "a": RandomEffect(lambda_policy=LambdaPolicy.fixed(5e-10)),
        "leaf": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0)),
    }
    model = SuperGLM(
        family="gaussian", features=features, direct_solve="structured", selection_penalty=0
    )
    model, names = _fit_warned(model, frame, noise, sample_weight=weight)
    factor = model._linear_system_state.profiled_factor
    assert factor.border_certificate.rank < factor.border_certificate.width
    assert names == NEAR_COPY_NAMES
    assert factor.weakly_identified_slopes == (0, 1)
    profile = model._reml_profile
    assert profile["irls_mode_score"] <= profile["irls_mode_bar"]
    assert bool(model._reml_result.converged)


@pytest.mark.pins_behaviour
def test_a_share_is_read_in_its_coefficients_own_units() -> None:
    """Pins master's behaviour, which formed no shares: a column's units never move a share, nor overflow one.

    With ``x`` and ``z`` in units of 1e-151 the border's inverse holds their variances near
    6.5e297, and the dropped direction ``x - z`` adds ``entry^2 / tau`` beyond the largest
    double: in coefficient units that variance overflowed and the shares were ``inf / inf``.
    Read in units of each coefficient's largest entry nothing overflows, and the names,
    weak slopes and convergence are the unit book's.
    """
    overflows: list[str] = []
    with np.errstate(over="call", call=lambda kind, _flag: overflows.append(kind)):
        model, names = _copies_spline_fit(2e-6, z_units=1e-151, x_units=1e-151)
    assert overflows == []
    assert names == ["x[0]", "z[0]"]
    assert model._linear_system_state.profiled_factor.weakly_identified_slopes == (0, 1)
    assert bool(model._reml_result.converged)


def test_a_near_cut_cluster_names_by_its_span_not_its_basis(monkeypatch) -> None:
    """Kept directions the bound cannot resolve apart name by their span, whatever their basis.

    Each of 64 levels of ``g`` takes the 16 rows of a Hadamard matrix, and ``x_j = h_1 +
    sqrt(1e-11) h_j`` (j = 2..5) for distinct non-constant columns ``h``: the three
    contrasts of the ``x`` are kept at one eigenvalue, about 10 times the cut. Davis-Kahan
    resolves their span and no basis of it, so the eigensolver picks the basis (OpenBLAS's
    Haswell and SkylakeX kernels named different columns). The cluster's shares are its
    directions' summed, so every rotation of the basis within it names the same columns.
    """
    h = scipy.linalg.hadamard(16).astype(float)
    rows = np.tile(h, (64, 1))
    frame = pd.DataFrame(
        {f"x{j}": rows[:, 1] + math.sqrt(1e-11) * rows[:, j + 1] for j in range(1, 5)}
    )
    frame["g"] = np.repeat(np.arange(64), 16).astype(str)
    y = np.random.default_rng(5).normal(size=len(frame)) + 0.3 * rows[:, 1]
    features = {f"x{j}": Numeric() for j in range(1, 5)}
    features["g"] = RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0))
    model = SuperGLM(
        family="gaussian", features=features, direct_solve="structured", selection_penalty=0
    )
    model, names = _fit_warned(model, frame, y)
    assert names == ["x1[0]", "x2[0]", "x3[0]", "x4[0]"]

    border = model._linear_system_state.profiled_factor.augmented_factor._border
    values, vectors, near = border.near_cut_spectrum()
    place = np.flatnonzero(near)
    assert len(place) == 3
    for seed in range(4):
        rotation = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
        turned = vectors.copy()
        turned[:, place] = vectors[:, place] @ rotation
        with monkeypatch.context() as patch:
            patch.setattr(
                BorderFactor,
                "near_cut_spectrum",
                lambda _self, turned=turned: (values, turned, near),
            )
            assert border.near_cut_named_columns() == (0, 1, 2, 3)
