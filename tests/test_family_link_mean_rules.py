"""Mean-space and predictor-domain rules across every shipped family and link (issue #834).

Verifies:
1. Binomial under inverse, inverse-squared, square-root, power and negative-binomial
   links rejects out-of-range predictors (``mu <= 0`` or ``mu >= 1``) in line search,
   REML and offset recalibration, and discloses boundary fits as ``mean_space_boundary``.
2. ``PowerLink(1.0)`` enforces the exact same domain and boundary rules as
   ``IdentityLink`` on positive and binomial families.
3. ``PowerLink(p != 1)`` (including positive powers other than 1) and
   ``NegativeBinomialLink`` declare their open ``eta_domain`` and evaluate their
   inverses without internal clamps, rejecting out-of-domain trials instead of
   reading them at a clamp.
4. Binomial trials inside ``(0, 1)`` within ``1e-7`` of a finite boundary are
   refused by ``boundary_violation`` (REML cached trials and offset recalibration)
   and scored on the exact unclipped Bernoulli deviance during IRLS line search so
   ``clip_mu`` never masks an overshoot against an outcome.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import Numeric, Spline, SuperGLM, distributions
from superglm._family_link import pair_of
from superglm.distributions import (
    SHIPPED_FAMILIES,
    Binomial,
    Gamma,
    Gaussian,
    NegativeBinomial,
    Poisson,
    Tweedie,
)
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
from superglm.links import (
    _BINOMIAL_CLIP_MU_EPS,
    SHIPPED_LINKS,
    CauchitLink,
    CloglogLink,
    IdentityLink,
    InverseLink,
    InverseSquaredLink,
    LogitLink,
    LogLink,
    NegativeBinomialLink,
    PowerLink,
    ProbitLink,
    SqrtLink,
    declared_eta_domain,
    outside_eta_domain,
)
from superglm.solvers.irls_direct._search import trial_refusal
from superglm.solvers.irls_state import (
    _evaluate_irls_state,
    _select_irls_trial,
    _stable_penalized_deviance_delta,
    interior_start,
)

_U = 2.0**-53


def _all_shipped_families() -> list[tuple[str, object]]:
    families: list[tuple[str, object]] = [
        ("gaussian", Gaussian()),
        ("poisson", Poisson()),
        ("binomial", Binomial()),
        ("gamma", Gamma()),
        ("nb(2.0)", NegativeBinomial(theta=2.0)),
        ("tweedie(1.5)", Tweedie(p=1.5)),
    ]
    assert {type(f) for _, f in families} == set(SHIPPED_FAMILIES)
    return families


def _all_shipped_links() -> list[tuple[str, object]]:
    links: list[tuple[str, object]] = [
        ("identity", IdentityLink()),
        ("log", LogLink()),
        ("logit", LogitLink()),
        ("probit", ProbitLink()),
        ("cloglog", CloglogLink()),
        ("cauchit", CauchitLink()),
        ("inverse", InverseLink()),
        ("inverse_squared", InverseSquaredLink()),
        ("sqrt", SqrtLink()),
        ("power(-2.0)", PowerLink(-2.0)),
        ("power(-1.0)", PowerLink(-1.0)),
        ("power(-0.5)", PowerLink(-0.5)),
        ("power(0.5)", PowerLink(0.5)),
        ("power(1.0)", PowerLink(1.0)),
        ("power(2.0)", PowerLink(2.0)),
        ("nb_link(1.0)", NegativeBinomialLink(1.0)),
        ("nb_link(2.0)", NegativeBinomialLink(2.0)),
    ]
    assert {type(k) for _, k in links} == set(SHIPPED_LINKS)
    return links


def test_all_shipped_family_link_pairs_enforce_exact_domain_and_boundary_rules() -> None:
    """Walk every shipped (family, link) pair and verify open-domain and boundary rules."""
    w1 = np.ones(1)
    w0 = np.zeros(1)
    eps = _BINOMIAL_CLIP_MU_EPS

    for f_name, family in _all_shipped_families():
        dom = distributions.mean_domain(family)
        for l_name, link in _all_shipped_links():
            label = f"{f_name}/{l_name}"
            pair = pair_of(family, link)
            pv = pair.predictor_violation
            bv = getattr(pair, "boundary_violation", None)
            bdry = pair.mean_space_boundary
            eta_dom = declared_eta_domain(link)

            # 1. Strictly interior means must be accepted by every predicate.
            for mu in (0.25, 0.5, 0.75):
                eta = np.asarray(link.link(np.array([mu])), dtype=np.float64)
                if pv is not None:
                    assert not pv(eta, w1), f"{label} rejected interior mu={mu}"
                if bv is not None:
                    assert not bv(eta, w1), f"{label} boundary_violation rejected interior mu={mu}"
                if bdry is not None:
                    assert not bool(bdry(eta)[0]), f"{label} boundary flagged interior mu={mu}"

            # 2. Link eta_domain checks (outside_eta_domain & predictor_violation).
            if isinstance(link, InverseLink | InverseSquaredLink) or (
                isinstance(link, PowerLink) and link.power != 1.0
            ):
                assert eta_dom == (0.0, np.inf), label
                for bad_eta in (-1.0, 0.0, np.inf, -np.inf, np.nan):
                    arr = np.array([bad_eta])
                    assert pv is not None and pv(arr, w1), f"{label} accepted eta={bad_eta}"
                    assert bv is not None and bv(arr, w1), f"{label} bv accepted eta={bad_eta}"
                    assert not pv(arr, w0), f"{label} rejected zero-weight eta={bad_eta}"
            elif isinstance(link, NegativeBinomialLink):
                assert eta_dom == (-np.inf, 0.0), label
                for bad_eta in (0.0, 1.0, np.inf, -np.inf, np.nan):
                    arr = np.array([bad_eta])
                    assert pv is not None and pv(arr, w1), f"{label} accepted eta={bad_eta}"
                    assert bv is not None and bv(arr, w1), f"{label} bv accepted eta={bad_eta}"
                    assert not pv(arr, w0), f"{label} rejected zero-weight eta={bad_eta}"
            else:
                assert eta_dom is None, label

            # 3. Positive-family lower mean bound (mu <= 0).
            if isinstance(link, IdentityLink) or (
                isinstance(link, PowerLink) and link.power == 1.0
            ):
                if dom.positive:
                    for bad_eta in (-0.5, 0.0):
                        assert pv is not None and pv(np.array([bad_eta]), w1), label
                        assert not pv(np.array([bad_eta]), w0), label
                else:
                    assert pv is None and bv is None, label
            elif isinstance(link, SqrtLink):
                if pair.reaches_zero_mean or not dom.positive:
                    assert pv is None and bv is None, label
                else:
                    assert pv is not None and pv(np.array([0.0]), w1), label
                    assert not pv(np.array([0.0]), w0), label
                    assert not pv(np.array([-0.5]), w1), label

            # 4. Binomial upper mean bound (mu >= 1) and finite-predictor near-boundary cap.
            if isinstance(family, Binomial):
                bounded_binary = isinstance(
                    link, LogitLink | ProbitLink | CloglogLink | CauchitLink
                )
                if bounded_binary:
                    assert pv is None and bv is None and bdry is None, label
                    assert pair.clip_can_hold_against, label
                else:
                    assert pv is not None and bv is not None and bdry is not None, label
                    finite_lower = isinstance(link, IdentityLink | SqrtLink) or (
                        isinstance(link, PowerLink) and link.power > 0.0
                    )
                    expected_clip_hold = not (finite_lower or isinstance(link, LogLink))
                    assert pair.clip_can_hold_against is expected_clip_hold, label
                    # mu >= 1 (exact upper boundary and mu = 2.0) must violate both predicates.
                    # For NegativeBinomialLink, log(1 / (1 + theta)) can round 1 ULP below
                    # -log1p(theta) (giving inv < 1.0); probe the true mathematical edge
                    # -log1p(theta) as well as mu = 2.0.
                    eta_at_one = (
                        np.array([-math.log1p(float(link.theta))])
                        if isinstance(link, NegativeBinomialLink)
                        else np.asarray(link.link(np.array([1.0])), dtype=np.float64)
                    )
                    eta_at_two = np.asarray(link.link(np.array([2.0])), dtype=np.float64)
                    for mu_out, eta_out in ((1.0, eta_at_one), (2.0, eta_at_two)):
                        assert pv(eta_out, w1), f"{label} accepted mu={mu_out}"
                        assert bv(eta_out, w1), f"{label} bv accepted mu={mu_out}"
                        assert not pv(eta_out, w0), f"{label} rejected zero-weight mu={mu_out}"
                    # mu = 1 - eps / 10 sits strictly inside (0, 1) within 1e-7 of 1:
                    # predictor_violation accepts it, while mean_space_boundary & boundary_violation flag it.
                    eta_near_hi = np.asarray(
                        link.link(np.array([1.0 - 0.1 * eps])), dtype=np.float64
                    )
                    assert not pv(eta_near_hi, w1), f"{label} pv rejected interior near-1"
                    assert bool(bdry(eta_near_hi)[0]), f"{label} bdry missed near-1"
                    assert bv(eta_near_hi, w1), f"{label} bv missed near-1"
                    assert not bv(eta_near_hi, w0), f"{label} bv rejected zero-weight near-1"
                    # Finite lower-end links also flag mu = eps / 10 near 0.
                    eta_near_lo = np.asarray(link.link(np.array([0.1 * eps])), dtype=np.float64)
                    assert not pv(eta_near_lo, w1), f"{label} pv rejected interior near-0"
                    assert bool(bdry(eta_near_lo)[0]) is finite_lower, label
                    assert bv(eta_near_lo, w1) is finite_lower, label
            else:
                if isinstance(link, InverseLink | InverseSquaredLink) or (
                    isinstance(link, PowerLink) and link.power != 1.0
                ):
                    assert bdry is not None, label
                    assert bool(bdry(np.array([1e-13]))[0]), label
                    assert not bool(bdry(np.array([1.0]))[0]), label
                elif isinstance(link, NegativeBinomialLink):
                    assert bdry is not None, label
                    assert bool(bdry(np.array([-1e-11]))[0]), label
                    assert not bool(bdry(np.array([-1.0]))[0]), label
                else:
                    assert bdry is None, label
                assert not pair.clip_can_hold_against, label


# ── Gap 1: Binomial under inverse, inverse-squared, sqrt, power, NB links ────


@pytest.mark.parametrize(
    "link",
    [
        InverseLink(),
        InverseSquaredLink(),
        SqrtLink(),
        PowerLink(0.5),
        PowerLink(2.0),
        PowerLink(-1.0),
        PowerLink(1.0),
        NegativeBinomialLink(1.0),
    ],
    ids=[
        "inverse",
        "inverse_squared",
        "sqrt",
        "power(0.5)",
        "power(2.0)",
        "power(-1.0)",
        "power(1.0)",
        "nb_link(1.0)",
    ],
)
def test_binomial_unbounded_links_stay_inside_unit_interval_on_boundary_data(link) -> None:
    """Binomial fits on boundary data keep raw means strictly in (0, 1) and disclose the boundary.

    On unfixed master these pairs had no upper mean-space rule and converged with
    raw probabilities above 1 (1.25 to 2.87) or below 0 (-0.1) scored on ``clip_mu``.
    """
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 4)})
    y = np.array([0.0, 0.0, 1.0, 1.0])
    model = SuperGLM(
        family="binomial",
        link=link,
        selection_penalty=0.0,
        tol=1e-8 if isinstance(link, PowerLink) and link.power == 2.0 else 1e-10,
        features={"x": Numeric()},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)

    raw_eta = model._predict_eta_raw_exact(X)
    raw_mu = np.asarray(link.inverse(raw_eta), dtype=np.float64)
    assert np.all(np.isfinite(raw_mu))
    assert np.all((raw_mu > 0.0) & (raw_mu < 1.0)), f"raw_mu={raw_mu}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = model.predict(X)
    assert np.all(np.isfinite(pred)), f"pred={pred}"
    assert not model.result.converged
    assert model.result.termination_reason == "mean_space_boundary"
    assert model.result.mean_space_boundary_rows >= 1


@pytest.mark.parametrize(
    ("link", "base_intercept", "bad_slope"),
    [
        (InverseLink(), 2.0, -1.5),
        (InverseSquaredLink(), 4.0, -3.5),
        (SqrtLink(), 0.5, 0.8),
        (PowerLink(0.5), 0.5, 0.8),
        (PowerLink(2.0), 0.25, 1.0),
        (PowerLink(-1.0), 2.0, -1.5),
        (PowerLink(1.0), 0.5, 0.8),
        (NegativeBinomialLink(1.0), -1.5, 1.2),
    ],
    ids=[
        "inverse",
        "inverse_squared",
        "sqrt",
        "power(0.5)",
        "power(2.0)",
        "power(-1.0)",
        "power(1.0)",
        "nb_link(1.0)",
    ],
)
def test_binomial_unbounded_links_line_search_halves_out_of_range_proposals(
    link, base_intercept: float, bad_slope: float
) -> None:
    """Line search rejects proposals leaving (0, 1) and accepts the first feasible halving."""
    n = 21
    x = np.linspace(0.0, 1.0, n)
    dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=n, p=1)
    y = np.where(x > 0.5, 1.0, 0.0)
    weights = np.ones(n)
    offset = np.zeros(n)

    def state(slope: float):
        return _evaluate_irls_state(
            dm, y, weights, Binomial(), link, offset, np.array([slope]), base_intercept
        )

    committed, proposal = state(0.0), state(bad_slope)
    raw_prop_mu = np.asarray(link.inverse(proposal.eta_unclipped), dtype=np.float64)
    assert np.any(raw_prop_mu >= 1.0)
    refusal = trial_refusal(Binomial(), link, committed, weights, None)
    assert refusal is not None
    decision = _select_irls_trial(
        committed=committed,
        proposal=proposal,
        evaluate_state=lambda alpha: state(bad_slope * alpha),
        invalid_state=refusal,
        merit_delta=lambda candidate, base: -1.0,
    )
    assert not decision.step_rejected
    assert decision.alpha < 1.0 and decision.step_halvings >= 1
    accepted = state(bad_slope * decision.alpha)
    raw_acc_mu = np.asarray(link.inverse(accepted.eta_unclipped), dtype=np.float64)
    assert np.all((raw_acc_mu > 0.0) & (raw_acc_mu < 1.0))


@pytest.mark.parametrize(
    ("link", "discrete"),
    [
        (PowerLink(1.0), False),
        (PowerLink(1.0), True),
        (InverseLink(), True),
    ],
    ids=["power(1.0)-exact", "power(1.0)-discrete", "inverse-discrete"],
)
def test_binomial_reml_discloses_boundary_for_power_one_and_inverse(link, discrete: bool) -> None:
    """REML on boundary data discloses ``mean_space_boundary`` with fitted design means in (0, 1)."""
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 1.0, 800)
    g = rng.choice(["a", "b", "c"], 800)
    y = rng.binomial(1, 0.3 + 0.3 * x).astype(float)
    y[g == "c"] = 1.0 if isinstance(link, InverseLink) else 0.0
    frame = pd.DataFrame({"x": x, "g": g})
    model = SuperGLM(
        family="binomial",
        link=link,
        discrete=discrete,
        tol=1e-8,
        features={"x": Spline(n_knots=6), "g": sg.Categorical()},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y)
    eta_dm = model._dm.matvec(model.result.beta) + model.result.intercept
    raw_mu = np.asarray(link.inverse(eta_dm), dtype=np.float64)
    assert np.all((raw_mu > 0.0) & (raw_mu < 1.0))
    assert not model.result.converged
    assert model.result.termination_reason == "mean_space_boundary"


# ── Gap 2: PowerLink(1.0) parity with IdentityLink ───────────────────────────


def test_power_one_matches_identity_on_positive_family_fit_and_offset_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``PowerLink(1.0)`` enforces positive means like ``IdentityLink`` in fit and offset_check.

    On unfixed master, ``Gamma + PowerLink(1.0)`` converged with negative raw
    means (-1.35) on a negative-offset fit, and scored negative-mean trials on
    ``clip_mu`` during ``offset_check``.
    """
    x = np.linspace(0.0, 1.0, 40)
    y_g = 0.2 + 0.5 * x
    o_neg = np.where(x < 0.3, -2.0, 0.0)
    frame = pd.DataFrame({"x": x})
    m_id = SuperGLM(
        family="gamma", link=IdentityLink(), selection_penalty=0.0, features={"x": Numeric()}
    ).fit(frame, y_g, offset=o_neg)
    m_pw = SuperGLM(
        family="gamma", link=PowerLink(1.0), selection_penalty=0.0, features={"x": Numeric()}
    ).fit(frame, y_g, offset=o_neg)
    eta_id = m_id._predict_eta_raw_exact(frame, offset=o_neg)
    eta_pw = m_pw._predict_eta_raw_exact(frame, offset=o_neg)
    assert m_pw.result.converged
    assert float(eta_pw.min()) > 0.0
    np.testing.assert_allclose(eta_pw, eta_id, rtol=1e-12, atol=1e-12)
    assert m_pw.result.deviance == pytest.approx(m_id.result.deviance, rel=1e-12)

    # offset_check on scaled response: no negative mean scored on clip_mu
    o2 = np.linspace(0.1, 0.2, 100)
    X2 = pd.DataFrame({"x": np.zeros(100)})
    y2 = (2.0 + o2) * (1.0 + 0.05 * np.sin(np.arange(100)))
    scaled = (2.0**-7) * y2
    m_check_id = SuperGLM(family="gamma", link=IdentityLink(), features={}).fit(X2, y2, offset=o2)
    m_check_pw = SuperGLM(family="gamma", link=PowerLink(1.0), features={}).fit(X2, y2, offset=o2)
    chk_id = m_check_id.offset_check(X2, scaled, offset=o2)

    scored_outside: list[bool] = []
    real_clip = distributions.clip_mu

    def recording_clip(mu, family):
        scored_outside.append(bool(np.any(np.asarray(mu) <= 0.0)))
        return real_clip(mu, family)

    monkeypatch.setattr(distributions, "clip_mu", recording_clip)
    chk_pw = m_check_pw.offset_check(X2, scaled, offset=o2)
    assert not any(scored_outside)
    assert chk_pw.slope == pytest.approx(chk_id.slope, rel=1e4 * _U, abs=0.0)
    assert chk_pw.slope_se == pytest.approx(chk_id.slope_se, rel=1e4 * _U, abs=0.0)
    assert chk_pw.level_shift == pytest.approx(chk_id.level_shift, rel=1e4 * _U, abs=0.0)


def test_power_one_binomial_phase_one_start_cancels_wide_offset() -> None:
    """``Binomial + PowerLink(1.0)`` uses the phase-one interior start just like ``IdentityLink``."""
    rng = np.random.default_rng(0)
    t = rng.uniform(0.0, 1.0, 500)
    y = rng.binomial(1, 0.3 + 0.4 * t).astype(float)
    offset = 1.5 * t
    X = pd.DataFrame({"x": t})
    dm = DesignMatrix([DenseGroupMatrix(t[:, None])], n=t.size, p=1)
    start = interior_start(
        dm, offset, np.ones(t.size), Binomial(), PowerLink(1.0), np.zeros(1), 0.5
    )
    assert start is not None
    beta, intercept = start
    eta = t * beta[0] + intercept + offset
    assert np.all((eta > 0.0) & (eta < 1.0))

    m_id = SuperGLM(
        family="binomial", link=IdentityLink(), selection_penalty=0.0, features={"x": Numeric()}
    ).fit(X, y, offset=offset)
    m_pw = SuperGLM(
        family="binomial", link=PowerLink(1.0), selection_penalty=0.0, features={"x": Numeric()}
    ).fit(X, y, offset=offset)
    assert m_pw.result.converged
    np.testing.assert_allclose(
        m_pw.predict(X, offset=offset), m_id.predict(X, offset=offset), rtol=1e-10, atol=1e-10
    )


# ── Gap 3: PowerLink(p > 0, p != 1) and NegativeBinomialLink clamps ──────────


def test_power_positive_and_nb_link_declare_domains_and_do_not_clamp_inverse() -> None:
    """``PowerLink(p != 1)`` and ``NegativeBinomialLink`` reject out-of-domain eta without clamping."""
    for p in (0.5, 2.0, -0.5):
        link = PowerLink(p)
        assert declared_eta_domain(link) == (0.0, np.inf)
        outside = outside_eta_domain(link)
        assert outside is not None
        assert list(outside(np.array([-1.0, 0.0, 1e-16, 1.0]))) == [True, True, False, False]

    # Inside (0, inf), PowerLink.inverse evaluates eta^(1/p) without clamping at 1e-15.
    assert float(PowerLink(0.5).inverse(np.array([1e-16]))[0]) == pytest.approx(1e-32, rel=1e-12)

    nb_link = NegativeBinomialLink(theta=1.5)
    assert declared_eta_domain(nb_link) == (-np.inf, 0.0)
    nb_outside = outside_eta_domain(nb_link)
    assert nb_outside is not None
    assert list(nb_outside(np.array([-35.0, -1e-11, 0.0, 1.0]))) == [False, False, True, True]

    # Inside (-inf, 0), NegativeBinomialLink.inverse evaluates without clamping at (-30, -1e-10).
    for eta_val in (-35.0, -1e-11):
        expected = 1.5 * math.exp(eta_val) / (-math.expm1(eta_val))
        assert float(nb_link.inverse(np.array([eta_val]))[0]) == pytest.approx(
            expected, rel=16 * _U
        )


def test_nb_link_and_positive_power_predict_nan_outside_eta_domain() -> None:
    """Extrapolating past ``eta_domain`` returns NaN with a warning, never a clamped mean."""
    x = np.linspace(0.0, 1.0, 40)
    frame = pd.DataFrame({"x": x})

    # Gamma + PowerLink(0.5): eta <= 0 has no mean
    y_g = (1.5 + 0.5 * x) ** 2 * np.tile([0.95, 1.05], 20)
    m_pow = SuperGLM(
        family="gamma", link=PowerLink(0.5), selection_penalty=0.0, features={"x": Numeric()}
    ).fit(frame, y_g)
    probe = pd.DataFrame({"x": [0.5, 0.5]})
    eta0 = m_pow._predict_eta_raw_exact(probe)
    off_pow = np.array([0.0, -eta0[1] - 0.5])
    with pytest.warns(UserWarning, match="no predicted mean under the PowerLink"):
        pred_pow = m_pow.predict(probe, offset=off_pow)
    assert np.isfinite(pred_pow[0]) and np.isnan(pred_pow[1])

    # NB + NegativeBinomialLink(2.0): eta >= 0 has no mean
    rng = np.random.default_rng(4)
    y_nb = rng.negative_binomial(2.0, 2.0 / (2.0 + 1.5), 40).astype(float)
    m_nb = SuperGLM(
        family=NegativeBinomial(theta=2.0),
        link=NegativeBinomialLink(theta=2.0),
        selection_penalty=0.0,
        features={"x": Numeric()},
    ).fit(frame, y_nb)
    eta_nb0 = m_nb._predict_eta_raw_exact(probe)
    off_nb = np.array([0.0, -eta_nb0[1] + 0.5])
    with pytest.warns(UserWarning, match="no predicted mean under the NegativeBinomialLink"):
        pred_nb = m_nb.predict(probe, offset=off_nb)
    assert np.isfinite(pred_nb[0]) and np.isnan(pred_nb[1])


def test_nb_link_positive_offset_fit_and_offset_check_stay_strictly_negative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``NegativeBinomialLink`` lowers a positive-offset start into ``(-inf, 0)`` and rejects ``eta >= 0``.

    On unfixed master, the positive-offset fit ended ``step_rejected`` with
    ``eta = 3.98``, and ``offset_check`` evaluated 32 trials clamped at ``-1e-10``
    before failing with ``slope=nan``.
    """
    rng = np.random.default_rng(0)
    n = 100
    x = rng.uniform(0.0, 1.0, n)
    y_nb = rng.negative_binomial(2.0, 2.0 / (2.0 + 1.0), n).astype(float)
    o_pos = np.where(np.arange(n) < 30, 5.0, 0.0)
    frame = pd.DataFrame({"x": x})
    model = SuperGLM(
        family=NegativeBinomial(theta=2.0),
        link=NegativeBinomialLink(theta=2.0),
        selection_penalty=0.0,
        features={"x": Numeric()},
    ).fit(frame, y_nb, offset=o_pos)
    eta = model._predict_eta_raw_exact(frame, offset=o_pos)
    assert model.result.converged
    assert float(eta.max()) < 0.0

    # offset_check with extreme response never passes eta >= 0 to inverse()
    o_nb = np.linspace(-0.5, 0.0, n)
    X0 = pd.DataFrame({"x": np.zeros(n)})
    m_nb = SuperGLM(
        family=NegativeBinomial(theta=2.0),
        link=NegativeBinomialLink(theta=2.0),
        features={},
    ).fit(X0, y_nb, offset=o_nb)
    y_big = np.where(o_nb > -0.1, 1000.0, 0.0)
    nonneg_seen: list[float] = []
    real_inv = NegativeBinomialLink.inverse

    def spy_inv(self, eta_arg):
        arr = np.asarray(eta_arg, dtype=np.float64)
        if np.any(arr >= 0.0):
            nonneg_seen.append(float(np.max(arr)))
        return real_inv(self, eta_arg)

    monkeypatch.setattr(NegativeBinomialLink, "inverse", spy_inv)
    check = m_nb.offset_check(X0, y_big, offset=o_nb)
    assert not nonneg_seen
    assert np.isfinite(check.slope) and np.isfinite(check.slope_se)


def test_positive_power_link_negative_offset_fit_and_offset_check_stay_strictly_positive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``PowerLink(0.5)`` raises a negative-offset start into ``(0, inf)`` and rejects ``eta <= 0``.

    On unfixed master, ``PowerLink(0.5)`` had no ``eta_domain``, so the start at
    ``eta < 0`` was never raised and ``stabilize_eta`` clamped negative ``eta``
    to ``1e-12`` instead of rejecting it.
    """
    from superglm.solvers.irls_state import interior_start_intercept

    rng = np.random.default_rng(11)
    n = 100
    x = rng.uniform(0.0, 1.0, n)
    o = np.linspace(-7.0, -5.0, n)
    y_g = rng.gamma(2.0, (2.5 + 0.5 * x) ** 2 / 2.0)
    frame = pd.DataFrame({"x": x})
    link = PowerLink(0.5)
    start_level = float(np.sqrt(np.mean(y_g)))
    assert np.any(start_level + o <= 0.0)
    raised = interior_start_intercept(
        Gamma(), link, start_level + o, np.ones(n), start_level, level=start_level
    )
    assert float(np.min(raised + o)) > 0.0

    nonpos_seen: list[float] = []
    real_clip_eta = PowerLink.clip_eta

    def spy_clip_eta(self, eta_arg):
        arr = np.asarray(eta_arg, dtype=np.float64)
        if self.power != 1.0 and np.any(arr <= 0.0):
            nonpos_seen.append(float(np.min(arr)))
        return real_clip_eta(self, eta_arg)

    monkeypatch.setattr(PowerLink, "clip_eta", spy_clip_eta)
    model = SuperGLM(
        family="gamma",
        link=link,
        selection_penalty=0.0,
        features={"x": Numeric()},
    ).fit(frame, y_g, offset=o)
    eta = model._predict_eta_raw_exact(frame, offset=o)
    assert model.result.converged
    assert float(eta.min()) > 0.0
    assert not nonpos_seen


# ── Gap 4: Binomial near-boundary (within 1e-7) handling across callers ──────


@pytest.mark.parametrize(
    ("link", "o_range", "cut"),
    [
        (IdentityLink(), (0.0, 0.4), 0.2),
        (PowerLink(1.0), (0.0, 0.4), 0.2),
        (LogLink(), (-0.5, 0.0), -0.25),
        (InverseLink(), (0.0, 0.5), 0.25),
        (SqrtLink(), (0.0, 0.4), 0.2),
    ],
    ids=["identity", "power(1.0)", "log", "inverse", "sqrt"],
)
def test_binomial_offset_check_never_scores_trials_in_mean_space_boundary(
    link, o_range: tuple[float, float], cut: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``offset_check`` refuses binomial trials inside the ``1e-7`` boundary cap.

    On unfixed master, ``Binomial + IdentityLink`` and ``Binomial + LogLink``
    accepted trials inside ``(0, 1e-7]`` or ``[1 - 1e-7, 1)`` and scored them
    on ``clip_mu``'s flat cap.
    """
    o = np.linspace(o_range[0], o_range[1], 20)
    X = pd.DataFrame({"x": np.zeros(20)})
    y_fit = np.tile([0.0, 1.0], 10)
    y_chk = (o >= cut).astype(float)
    model = SuperGLM(family="binomial", link=link, features={}).fit(X, y_fit, offset=o)

    clipped_scored: list[bool] = []
    real_clip = distributions.clip_mu

    def recording_clip(mu, family):
        arr = np.asarray(mu, dtype=np.float64)
        clipped_scored.append(
            bool(np.any((arr <= _BINOMIAL_CLIP_MU_EPS) | (arr >= 1.0 - _BINOMIAL_CLIP_MU_EPS)))
        )
        return real_clip(mu, family)

    monkeypatch.setattr(distributions, "clip_mu", recording_clip)
    model.offset_check(X, y_chk, offset=o)
    assert not any(clipped_scored)


@pytest.mark.parametrize(
    "link",
    [
        IdentityLink(),
        PowerLink(1.0),
        InverseLink(),
        InverseSquaredLink(),
        SqrtLink(),
        PowerLink(0.5),
        PowerLink(-0.5),
        NegativeBinomialLink(1.0),
    ],
    ids=[
        "identity",
        "power(1.0)",
        "inverse",
        "inverse_squared",
        "sqrt",
        "power(0.5)",
        "power(-0.5)",
        "nb_link(1.0)",
    ],
)
def test_binomial_line_search_unclipped_deviance_rejects_against_outcome_overshoot(link) -> None:
    """Line search scores near-boundary trials on true unclipped Bernoulli deviance.

    Row 0 has ``y = 0`` at ``mu = 1 - 5e-7`` and a trial overshoots to
    ``mu = 1 - 1e-9`` (true deviance jump ``+12.43``), while rows 1..10 carry
    ``y = 1`` and drop deviance by ``+5.0``. Clipped at ``1 - 1e-7`` row 0's
    jump is masked to ``+3.22``, so the clipped objective decreases by ``-1.78``
    and wrongly accepts the overshoot; the unclipped delta is ``+7.43 > 0`` and
    rejects it.
    """
    eps_committed = 5e-7
    eps_trial = 1e-9
    mu_committed = np.concatenate([[1.0 - eps_committed], np.full(10, 0.5)])
    # Choose trial mu on rows 1..10 so true deviance drops by ~5.0 (> 3.22 clipped, < 12.43 true)
    # Each row with y=1 drops -2*log(mu_trial / 0.5); 10 rows * 0.5 = 5.0 -> mu_trial = 0.5 * exp(0.25)
    mu_trial = np.concatenate([[1.0 - eps_trial], np.full(10, 0.5 * math.exp(0.25))])
    y = np.concatenate([[0.0], np.ones(10)])
    weights = np.ones(11)

    eta_committed = np.asarray(link.link(mu_committed), dtype=np.float64)
    eta_trial = np.asarray(link.link(mu_trial), dtype=np.float64)
    dm = DesignMatrix([DenseGroupMatrix(np.zeros((11, 1)))], n=11, p=1)

    committed = _evaluate_irls_state(
        dm,
        y,
        weights,
        Binomial(),
        link,
        np.zeros(11),
        np.zeros(1),
        0.0,
        eta_unclipped=eta_committed,
    )
    proposal = _evaluate_irls_state(
        dm, y, weights, Binomial(), link, np.zeros(11), np.zeros(1), 0.0, eta_unclipped=eta_trial
    )

    from superglm.solvers import irls_state

    # Clipped deviance alone falsely reports a decrease:
    assert proposal.deviance < committed.deviance
    # Unclipped binomial deviance delta catches the true increase (+7.43):
    delta_fn = getattr(irls_state, "unclipped_binomial_deviance_delta", None)
    assert delta_fn is not None
    delta = delta_fn(Binomial(), link, y, weights, proposal.eta_unclipped, committed.eta_unclipped)
    assert delta is not None and delta > 0.0

    # And _select_irls_trial with _stable_penalized_deviance_delta rejects the full overshoot:
    def eval_alpha(alpha: float):
        eta_a = committed.eta_unclipped + alpha * (proposal.eta_unclipped - committed.eta_unclipped)
        return _evaluate_irls_state(
            dm, y, weights, Binomial(), link, np.zeros(11), np.zeros(1), 0.0, eta_unclipped=eta_a
        )

    decision = _select_irls_trial(
        committed=committed,
        proposal=proposal,
        evaluate_state=eval_alpha,
        invalid_state=trial_refusal(Binomial(), link, committed, weights, None),
        merit_delta=lambda cand, base: _stable_penalized_deviance_delta(
            cand,
            base,
            deviance_delta=delta_fn(
                Binomial(), link, y, weights, cand.eta_unclipped, base.eta_unclipped
            ),
        ),
    )
    assert decision.alpha < 1.0 or decision.step_rejected


def test_boundary_violation_rejects_near_boundary_trials_for_reml_and_checks() -> None:
    """``FamilyLinkPair.boundary_violation`` matches REML's boundary refusal across binomial links."""
    w = np.ones(1)
    for link in (
        IdentityLink(),
        PowerLink(1.0),
        LogLink(),
        InverseLink(),
        InverseSquaredLink(),
        SqrtLink(),
        PowerLink(0.5),
        NegativeBinomialLink(1.0),
    ):
        pair = pair_of(Binomial(), link)
        bv = getattr(pair, "boundary_violation", None)
        pv = pair.predictor_violation
        assert bv is not None and pv is not None
        eta_near_one = np.asarray(
            link.link(np.array([1.0 - 0.5 * _BINOMIAL_CLIP_MU_EPS])), dtype=np.float64
        )
        # Strictly inside (0, 1) -> predictor_violation allows it, boundary_violation refuses it
        assert not pv(eta_near_one, w)
        assert bv(eta_near_one, w)
        assert not bv(eta_near_one, np.zeros(1))


@pytest.mark.parametrize(
    ("link", "clip_offset"),
    [
        (InverseLink(), 2e7),
        (InverseSquaredLink(), 2e14),
        (PowerLink(-0.5), 5e3),
        (NegativeBinomialLink(1.0), -20.0),
    ],
    ids=["inverse", "inverse_squared", "power(-0.5)", "nb_link(1.0)"],
)
def test_binomial_one_sided_links_guard_lower_clip_overshoot_and_disclose_clip_held(
    link, clip_offset: float
) -> None:
    """One-sided binomial links guard the infinite-eta ``mu <= 1e-7`` lower clip.

    ``mean_space_boundary`` covers only the finite ``mu -> 1`` end for these
    links, so the lower ``mu <= 1e-7`` cap must still trigger unclipped line
    search deviance scoring AND ``_IRLSDirectClipOverlay``'s ``clip_held``
    disclosure when a ``y = 1`` row is held below ``1e-7``.
    """
    from superglm.solvers import irls_state

    # 1. Line-search unclipped deviance catches an overshoot of a y=1 row from
    #    mu = 5e-7 into the lower clip mu = 1e-9 while other rows drop deviance by 5.0.
    eps_committed = 5e-7
    eps_trial = 1e-9
    mu_committed = np.concatenate([[eps_committed], np.full(10, 0.5)])
    mu_trial = np.concatenate([[eps_trial], np.full(10, 0.5 * math.exp(0.25))])
    y_ls = np.concatenate([[1.0], np.ones(10)])
    w_ls = np.ones(11)
    eta_committed = np.asarray(link.link(mu_committed), dtype=np.float64)
    eta_trial = np.asarray(link.link(mu_trial), dtype=np.float64)
    dm = DesignMatrix([DenseGroupMatrix(np.zeros((11, 1)))], n=11, p=1)
    committed = _evaluate_irls_state(
        dm,
        y_ls,
        w_ls,
        Binomial(),
        link,
        np.zeros(11),
        np.zeros(1),
        0.0,
        eta_unclipped=eta_committed,
    )
    proposal = _evaluate_irls_state(
        dm, y_ls, w_ls, Binomial(), link, np.zeros(11), np.zeros(1), 0.0, eta_unclipped=eta_trial
    )
    assert proposal.deviance < committed.deviance
    delta_fn = getattr(irls_state, "unclipped_binomial_deviance_delta", None)
    assert delta_fn is not None
    delta = delta_fn(Binomial(), link, y_ls, w_ls, proposal.eta_unclipped, committed.eta_unclipped)
    assert delta is not None and delta > 0.0

    # 2. A live fit with a y = 1 row forced deep into the lower clip by an offset
    #    must keep clip_can_hold_against=True and disclose termination_reason="clip_held".
    assert pair_of(Binomial(), link).clip_can_hold_against
    n = 40
    y = np.concatenate([[1.0], np.tile([0.0, 1.0], (n - 1) // 2), [0.0]])[:n]
    offset = np.zeros(n)
    offset[0] = clip_offset
    X = pd.DataFrame({"x": np.zeros(n)})
    model = SuperGLM(family="binomial", link=link, selection_penalty=0.0, features={})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, offset=offset)
    assert not model.result.converged
    assert model.result.termination_reason == "clip_held"


# ── PR #992 review regressions: SuperLSS eta_domain & shipped link subclasses ──


@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
def test_superlss_enforces_declared_eta_domain_on_start_and_trials(discrete: bool) -> None:
    """``SuperLSS`` refuses states outside ``declared_eta_domain`` during fit and trials.

    ``PowerLink(0.5)`` declares ``eta_domain = (0, inf)`` while its unclamped
    inverse squares negative ``eta`` to a positive mean. A ``GammaLS`` fit with
    ``intercept=False`` and constant offset ``-2`` must refuse the out-of-domain
    start instead of converging where ``predict_parameters`` returns ``NaN``,
    and a valid start must keep every training predictor strictly positive.
    """
    from superglm import GammaLS, SuperLSS

    rng = np.random.default_rng(0)
    n = 100
    x = rng.normal(size=n)
    y = rng.gamma(shape=4.0, scale=1.0, size=n)
    df = pd.DataFrame({"x": x, "o": np.full(n, -2.0)})

    family = GammaLS()
    invalid_model = SuperLSS(
        family,
        family.mean("x", link=PowerLink(0.5), intercept=False, offset="o"),
        family.scale(),
        discrete=discrete,
    )
    with pytest.raises(ValueError, match="initial coefficients"):
        invalid_model.fit(df, y)

    # With an intercept, the fit starts inside (0, inf) and stays finite everywhere.
    valid_model = SuperLSS(
        family,
        family.mean("x", link=PowerLink(0.5), intercept=True, offset="o"),
        family.scale(),
        discrete=discrete,
    ).fit(df, y)
    assert valid_model.result_.converged
    params = valid_model.predict_parameters(df)
    assert np.all(np.isfinite(params["mean"]))

    # Asymmetric parabolic response where an unconstrained eta would cross <= 0:
    # line search rejects negative-eta trials and keeps every predicted mean finite.
    x_u = np.linspace(-1.0, 1.0, 60)
    y_u = (0.3 + 2.0 * x_u) ** 2 + 0.05
    df_u = pd.DataFrame({"x": x_u})
    parabola_model = SuperLSS(
        family,
        family.mean("x", link=PowerLink(0.5)),
        family.scale(),
        discrete=discrete,
    ).fit(df_u, y_u)
    b0, b1 = parabola_model.result_.coefficients[:2]
    assert float(np.min(b0 + b1 * x_u)) > 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u_params = parabola_model.predict_parameters(df_u)
    assert np.all(np.isfinite(u_params["mean"]))


def test_shipped_link_subclasses_declaring_eta_domain_keep_domain_in_fit_and_prediction() -> None:
    """Subclasses inheriting a shipped ``inverse`` keep their declared ``eta_domain``.

    ``FamilyLinkPair.link_domain_rows`` and ``bounded_eta_range`` intersect a
    link's declared ``eta_domain`` with the shipped inverse's family domain,
    and ``linear_model`` declines one-shot OLS when an ``IdentityLink`` carries
    an ``eta_domain``.
    """

    class BoundedIdentity(IdentityLink):
        eta_domain = (0.0, 1.0)

    class PositiveSqrt(SqrtLink):
        eta_domain = (0.0, 2.0)

    class SymmetricBoundedSqrt(SqrtLink):
        eta_domain = (-0.5, 0.5)

    w1 = np.ones(1)

    for family in (Gaussian(), Gamma(), Binomial()):
        pair = pair_of(family, BoundedIdentity())
        assert not pair.linear_model
        pv = pair.predictor_violation
        assert pv is not None
        for bad in (-0.1, 0.0, 1.0, 1.5):
            assert pv(np.array([bad]), w1)
        assert not pv(np.array([0.5]), w1)
        assert getattr(pair, "bounded_eta_range", None) == (0.0, 1.0)

    # PositiveSqrt intersects (0, 2) with each family's domain: (0, 2) on Gaussian/Gamma,
    # (0, 1) on Binomial.
    for family, expected_hi in ((Gaussian(), 2.0), (Gamma(), 2.0), (Binomial(), 1.0)):
        pair = pair_of(family, PositiveSqrt())
        pv = pair.predictor_violation
        assert pv is not None
        assert pv(np.array([-0.5]), w1)
        assert pv(np.array([0.0]), w1)
        assert pv(np.array([expected_hi]), w1)
        assert not pv(np.array([0.5]), w1)
        assert pv(np.array([1.5]), w1) is (expected_hi == 1.0)
        assert getattr(pair, "bounded_eta_range", None) == (0.0, expected_hi)

    # SymmetricBoundedSqrt on Gamma combines eta != 0 with (-0.5, 0.5).
    sym_pair = pair_of(Gamma(), SymmetricBoundedSqrt())
    assert sym_pair.predictor_violation is not None
    for bad in (-0.6, -0.5, 0.0, 0.5, 0.6):
        assert sym_pair.predictor_violation(np.array([bad]), w1)
    for ok in (-0.25, 0.25):
        assert not sym_pair.predictor_violation(np.array([ok]), w1)

    # Live Gaussian and Gamma fits with BoundedIdentity (and instance-level eta_domain)
    # stay strictly inside (0, 1) so predict() never returns NaN on training rows.
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 40)})
    y = np.linspace(0.1, 1.5, 40)
    instance_bounded = IdentityLink()
    instance_bounded.eta_domain = (0.0, 1.0)  # type: ignore[attr-defined]
    assert not pair_of(Gaussian(), instance_bounded).linear_model
    for fam_name, link in (
        ("gaussian", BoundedIdentity()),
        ("gamma", BoundedIdentity()),
        ("gaussian", instance_bounded),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(
                family=fam_name,
                link=link,
                selection_penalty=0.0,
                features={"x": Numeric()},
            ).fit(X, y)
        eta = model._predict_eta_raw_exact(X)
        assert np.all((eta > 0.0) & (eta < 1.0)), (fam_name, eta.min(), eta.max())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pred = model.predict(X)
        assert np.all(np.isfinite(pred))


# ── PR #992 deep-review regressions (Items 1–13) ─────────────────────────────


@pytest.mark.parametrize(("power", "events"), [(6, 1), (8, 2), (12, 10)])
def test_binomial_high_positive_power_does_not_silently_converge_at_clip_floor(
    power: int, events: int
) -> None:
    """P1 #1: Positive power links disclose nonconvergence when ``clip_eta`` floors the MLE."""
    y = np.zeros(200)
    y[:events] = 1.0
    X = pd.DataFrame({"x": np.zeros(200)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="binomial",
            link=PowerLink(power),
            selection_penalty=0.0,
            features={},
        ).fit(X, y)
    assert not model.result.converged
    assert model.result.termination_reason == "mean_space_boundary"
    assert model.result.mean_space_boundary_rows == 200


def test_superlss_offset_check_refuses_forbidden_branch_of_power_link() -> None:
    """P1 #2: ``_lss_recalibration`` rejects negative predictors under ``PowerLink(0.5)``."""
    from superglm import GammaLS, SuperLSS

    link = PowerLink(0.5)
    assert declared_eta_domain(link) == (0.0, np.inf)
    o = np.repeat([0.0, 0.5], 40)
    z = np.tile([0.9, 1.1], 40)
    X = pd.DataFrame({"o": o})
    fam = GammaLS()
    model = SuperLSS(fam, fam.mean(offset="o", link=link), fam.scale()).fit(X, (2.0 + o) ** 2 * z)
    slope = model.offset_check(X, z).slope
    assert abs(slope) < 1e-6


def test_binomial_log_offset_check_reads_raw_predictors_past_clip_eta() -> None:
    """P1 #3: Binomial/log ``offset_check`` preserves raw predictors below ``-80``."""
    X = pd.DataFrame({"x": np.zeros(80)})
    y_fit = np.tile([0.0, 1.0], 40)
    model = SuperGLM(family="binomial", link="log", selection_penalty=0.0, features={}).fit(
        X, y_fit, offset=np.zeros(80)
    )
    o = np.repeat([-110.0, -90.0], 40)
    y_chk = np.r_[np.r_[np.ones(10), np.zeros(30)], np.r_[np.ones(20), np.zeros(20)]]
    slope = model.offset_check(X, y_chk, offset=o).slope
    assert slope == pytest.approx(math.log(2.0) / 20.0, rel=1e-6, abs=1e-6)


def test_penalized_pirls_enforces_link_domain_and_phase_one_start() -> None:
    """P1 #4: Penalized PIRLS stays inside declared link domains on cold/warm starts and trials."""

    class BoundedIdentity(IdentityLink):
        eta_domain = (0.0, 1.0)

    x = np.linspace(-1.0, 1.0, 60)
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_gauss = SuperGLM(
            family="gaussian",
            link=BoundedIdentity(),
            features={"x": Numeric()},
            selection_penalty=0.1,
        ).fit(X, 2.0 + 0.25 * x)
    eta_g = m_gauss._predict_eta_raw_exact(X)
    assert np.all((eta_g > 0.0) & (eta_g < 1.0))
    assert np.all(np.isfinite(m_gauss.predict(X)))

    x_b = np.repeat([-1.0, 1.0], 40)
    y_b = np.tile([0.0, 1.0], 40)
    X_b = pd.DataFrame({"x": x_b})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_bin = SuperGLM(
            family="binomial",
            link=PowerLink(0.5),
            features={"x": Numeric()},
            selection_penalty=0.1,
        ).fit(X_b, y_b, offset=0.6 * x_b)
    eta_b = m_bin._predict_eta_raw_exact(X_b, offset=0.6 * x_b)
    assert np.all((eta_b > 0.0) & (eta_b < 1.0))
    assert np.all(np.isfinite(m_bin.predict(X_b, offset=0.6 * x_b)))


def test_binomial_power2_shifted_covariate_keeps_strictly_positive_published_predictor() -> None:
    """P2 #5: Uncentring / FMA near ``eta = 0`` never turns a retained iterate into ``<= 0`` / ``NaN``."""
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 4) + 2.0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="binomial",
            link=PowerLink(2.0),
            selection_penalty=0.0,
            tol=1e-8,
            features={"x": Numeric()},
        ).fit(X, np.array([0.0, 0.0, 1.0, 1.0]))
    raw_eta = model._predict_eta_raw_exact(X)
    assert np.all((raw_eta > 0.0) & (raw_eta < 1.0)), f"raw_eta={raw_eta}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = model.predict(X)
    assert np.all(np.isfinite(pred)), f"pred={pred}"


def test_binomial_sqrt_initialization_finds_disconnected_feasible_domain() -> None:
    """P2 #6: Intercept-only binomial/sqrt with symmetric offsets finds the interior start at 0."""
    pv = pair_of(Binomial(), SqrtLink()).predictor_violation
    assert pv is not None and pv(np.array([1.5]), np.ones(1))

    X = pd.DataFrame({"x": np.zeros(80)})
    y = np.tile([0.0, 1.0], 40)
    o = np.repeat([-0.9, 0.9], 40)
    model = SuperGLM(family="binomial", link="sqrt", selection_penalty=0.0, features={}).fit(
        X, y, offset=o
    )
    assert model.result.converged
    assert model.result.deviance < 160.0
    raw_eta = model._predict_eta_raw_exact(X, offset=o)
    assert np.all((raw_eta != 0.0) & (np.abs(raw_eta) < 1.0))


def test_compiled_nb_and_tweedie_rows_decline_restricted_log_link_instances() -> None:
    """P2 #7: Specialized NB2 and Tweedie compiled rows decline links with instance ``eta_domain``."""
    from superglm import NegativeBinomialLS, TweedieLSS
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights

    restricted = LogLink()
    restricted.eta_domain = (1.0, 2.0)  # type: ignore[attr-defined]
    y_nb = np.array([0.0, 1.0, 2.0, 3.0])
    w = resolve_likelihood_weights(np.ones(4), n_observations=4, contract=WeightContract("prior"))

    nb = NegativeBinomialLS()
    nb_plan = nb.bind_likelihood(y_nb, w, COMPLETE_OBSERVATION)
    assert nb.predictor_rows(y_nb, nb_plan, [restricted, LogLink()], shared_last=False) is None
    assert nb.predictor_third_rows(y_nb, nb_plan, [restricted, LogLink()]) is None

    tw = TweedieLSS()
    tw_plan = tw.bind_likelihood(y_nb, w, COMPLETE_OBSERVATION)
    tw_links = [restricted, LogLink(), tw.parameters[2].default_link]
    assert tw.predictor_rows(y_nb, tw_plan, tw_links, shared_last=False) is None
    assert tw.predictor_third_rows(y_nb, tw_plan, tw_links) is None


@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize(
    "link",
    [PowerLink(0.5), NegativeBinomialLink(1.0)],
    ids=["power(0.5)", "nb_link(1.0)"],
)
def test_superlss_repairs_feasible_automatic_start_for_bounded_domain_links(
    discrete: bool, link
) -> None:
    """P2 #8: Automatic ``SuperLSS`` starts shift intercepts inside declared ``eta_domain``."""
    from superglm import GammaLS, SuperLSS

    assert declared_eta_domain(link) is not None
    o = np.repeat([0.0, 4.0], 40)
    y = np.tile([0.9, 1.1], 40)
    X = pd.DataFrame({"o": o})
    fam = GammaLS()
    model = SuperLSS(fam, fam.mean(offset="o", link=link), fam.scale(), discrete=discrete).fit(X, y)
    assert model.result_.converged
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        params = model.predict_parameters(X)
    assert np.all(np.isfinite(params["mean"]))


def test_binomial_log_fisher_step_uses_unclipped_deviance() -> None:
    """P2 #9: Binomial/log Fisher line search uses exact unclipped deviance (and lower clip)."""
    y = np.r_[np.ones(99), 0.0]
    X = pd.DataFrame({"x": np.zeros(100)})
    o = np.full(100, -0.13850440439303288)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="binomial", link="log", selection_penalty=0.0, max_iter=1, features={}
        ).fit(X, y, offset=o)
    eta = model._predict_eta_raw_exact(X, offset=o)
    true_dev = float(-2.0 * np.sum(y * eta + (1.0 - y) * np.log(-np.expm1(eta))))
    assert true_dev <= 33.4

    # Lower log-binomial clip band (eta <= log(1e-7)) also triggers unclipped delta.
    from superglm.solvers.irls_state import unclipped_binomial_deviance_delta

    delta = unclipped_binomial_deviance_delta(
        Binomial(),
        LogLink(),
        np.array([1.0, 1.0]),
        np.ones(2),
        np.array([math.log(1e-9), math.log(0.7)]),
        np.array([math.log(5e-7), math.log(0.5)]),
    )
    assert delta is not None and delta > 0.0


def test_overridden_shipped_link_inverses_use_own_inverse_for_rules_and_offset_check() -> None:
    """P2 #10: Overridden inverses do not inherit incompatible ``LogLink``/``Probit``/``Sqrt`` rules."""

    class ScaledLogLink(LogLink):
        def link(self, mu):
            return 0.5 * np.log(mu)

        def inverse(self, eta):
            return np.exp(2.0 * eta)

        def deriv(self, mu):
            return 0.5 / mu

        def deriv_inverse(self, eta):
            return 2.0 * np.exp(2.0 * eta)

        def deriv2_inverse(self, eta):
            return 4.0 * np.exp(2.0 * eta)

    class ProbitAsIdentity(ProbitLink):
        def inverse(self, eta):
            return np.asarray(eta, dtype=np.float64)

    class SqrtAsIdentity(SqrtLink):
        def inverse(self, eta):
            return np.asarray(eta, dtype=np.float64)

    assert pair_of(Binomial(), ScaledLogLink()).mean_space_violation is None
    X = pd.DataFrame({"x": np.zeros(80)})
    model = SuperGLM(
        family="binomial", link=ScaledLogLink(), selection_penalty=0.0, features={}
    ).fit(X, np.tile([0.0, 1.0], 40), offset=np.zeros(80))
    o = np.repeat([0.0, 0.25], 40)
    y_chk = np.r_[np.r_[np.ones(10), np.zeros(30)], np.r_[np.ones(20), np.zeros(20)]]
    slope = model.offset_check(X, y_chk, offset=o).slope
    assert slope == pytest.approx(1.38629436, rel=1e-5, abs=1e-5)

    w1 = np.ones(1)
    pv_probit = pair_of(Binomial(), ProbitAsIdentity()).predictor_violation
    assert pv_probit is not None and pv_probit(np.array([1.5]), w1)
    pv_sqrt = pair_of(Gamma(), SqrtAsIdentity()).predictor_violation
    assert pv_sqrt is not None and pv_sqrt(np.array([-0.5]), w1)


def test_binomial_tail_links_and_splice_respect_instance_eta_domain() -> None:
    """P2 #11: Tail links mask ``eta_domain`` in prediction/scoring and Splice declines modified instances."""
    from superglm.editor.splice.risk import exceedance_link_spec
    from superglm.model.base import NoPredictedMeanError, predict_with_complement

    X_fit = pd.DataFrame({"x": np.zeros(20)})
    y_fit = np.tile([0.0, 1.0], 10)
    X_pred = pd.DataFrame({"x": [0.0]})
    off = np.array([1.6])

    for cls in (LogitLink, ProbitLink, CloglogLink):
        link = cls()
        link.eta_domain = (-1.0, 1.0)  # type: ignore[attr-defined]
        model = SuperGLM(family="binomial", link=link, selection_penalty=0.0, features={}).fit(
            X_fit, y_fit
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = model.predict(X_pred, offset=off)
            q, comp = predict_with_complement(model, X_pred, offset=off)
        assert np.isnan(pred[0]) and np.isnan(q[0]) and np.isnan(comp[0])
        with pytest.raises(NoPredictedMeanError):
            model.metrics(X_pred, np.array([1.0]), offset=off)
        assert exceedance_link_spec(link) is None

    restricted_id = IdentityLink()
    restricted_id.eta_domain = (-1.0, 1.0)  # type: ignore[attr-defined]
    assert exceedance_link_spec(restricted_id) is None


def test_zero_weight_out_of_domain_row_does_not_alter_superglm_fit() -> None:
    """P3 #12: Ignored zero-weight out-of-domain rows never overflow or alter a fit."""
    x = np.linspace(-1.0, 1.0, 60)
    y = 1.0 + 0.1 * x
    w = np.ones(60)
    w[0] = 0.0
    o = np.zeros(60)
    o[0] = -5.0
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m_with = SuperGLM(
            family="gaussian",
            link=PowerLink(-0.025),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, sample_weight=w, offset=o)
        m_drop = SuperGLM(
            family="gaussian",
            link=PowerLink(-0.025),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X.iloc[1:], y[1:], offset=o[1:])
    assert m_with.result.converged
    assert m_with.result.deviance == pytest.approx(m_drop.result.deviance, rel=1e-10, abs=1e-12)


def test_is_shifted_log_link_emits_no_warnings_for_declared_domain_links() -> None:
    """P3 #13: ``_is_shifted_log_link`` never probes outside a link's declared domain."""
    from superglm.links import _is_shifted_log_link

    for link, expected_dom in (
        (PowerLink(2.0), (0.0, np.inf)),
        (NegativeBinomialLink(1.0), (-np.inf, 0.0)),
    ):
        assert declared_eta_domain(link) == expected_dom
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert not _is_shifted_log_link(link)


# ── PR #992 Round 2 review regressions (Items 1–13) ──────────────────────────


@pytest.mark.pins_behaviour
def test_posterior_replicates_and_split_splice_stay_finite_for_power_link() -> None:
    """Pins master behaviour: out-of-domain Gaussian posterior draws never feed NaNs into simulation.

    Covers binomial ``PowerLink(2)`` and Gaussian ``PowerLink(2)`` in
    ``glm_null_replicates`` as well as Split ``Splice`` ``chance_above`` with
    ``parameter_uncertainty=True``.
    """
    from superglm import GammaLS, GeneralizedParetoLSS, Splice, SuperLSS
    from superglm.distributional.tail_checks import chance_above
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X = pd.DataFrame({"x": np.zeros(8)})
    y_bin = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    m_bin = SuperGLM(
        family="binomial", link=PowerLink(2.0), selection_penalty=0.0, features={}
    ).fit(X, y_bin)
    rep_bin = glm_null_replicates(m_bin, X, glm_residual_rows(m_bin, X, y_bin), n_draws=19, seed=42)
    assert np.all(np.isfinite(rep_bin.quantile))
    assert np.all(np.isfinite(rep_bin.totals))

    y_g = np.array([1.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    m_g = SuperGLM(family="gaussian", link=PowerLink(2.0), selection_penalty=0.0, features={}).fit(
        X, y_g
    )
    rep_g = glm_null_replicates(m_g, X, glm_residual_rows(m_g, X, y_g), n_draws=19, seed=42)
    assert np.all(np.isfinite(rep_g.quantile))
    assert np.all(np.isfinite(rep_g.totals))

    rng = np.random.default_rng(7)
    n = 200
    Xs = pd.DataFrame({"x": rng.normal(size=n)})
    ys = np.where(
        rng.uniform(size=n) < 0.05, 10.0 + rng.pareto(3.0, n) * 5.0, rng.gamma(2.0, 1.0, n)
    )
    gb, gt = GammaLS(), GeneralizedParetoLSS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp = Splice.from_models(
            body=SuperLSS(gb, gb.mean(), gb.scale()),
            tail=SuperLSS(gt, gt.scale(), gt.shape()),
            exceedance=SuperGLM(
                family="binomial", link=PowerLink(2.0), selection_penalty=0.0, features={}
            ),
            threshold=10.0,
        ).fit(Xs, ys)
        ca = chance_above(sp, Xs, ys, parameter_uncertainty=True, redraws=19, seed=42)
    assert np.all(np.isfinite(ca.steps["band_lower"]))
    assert np.all(np.isfinite(ca.steps["band_upper"]))


def test_split_splice_posterior_chances_falls_back_on_nonfinite_exceedance_draws() -> None:
    """Round 2 P1 #1: ``_posterior_chances`` checks finiteness on split exceedance draws before returning."""
    from superglm import GammaLS, GeneralizedParetoLSS, Splice, SuperLSS
    from superglm.distributional.tail_checks import chance_above

    class NanOnTailLogit(LogitLink):
        def inverse(self, eta):
            arr = np.asarray(eta, dtype=np.float64)
            p = super().inverse(arr)
            return np.where(np.abs(arr) > 2.6, np.nan, p)

    rng = np.random.default_rng(11)
    n = 120
    Xs = pd.DataFrame({"x": rng.normal(size=n)})
    ys = np.where(np.arange(n) < 10, 10.0 + rng.pareto(3.0, n) * 4.0, rng.gamma(2.0, 1.0, n))
    gb, gt = GammaLS(), GeneralizedParetoLSS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp = Splice.from_models(
            body=SuperLSS(gb, gb.mean(), gb.scale()),
            tail=SuperLSS(gt, gt.scale(), gt.shape()),
            exceedance=SuperGLM(
                family="binomial", link=NanOnTailLogit(), selection_penalty=0.0, features={}
            ),
            threshold=10.0,
        ).fit(Xs, ys)
        ca = chance_above(sp, Xs, ys, parameter_uncertainty=True, redraws=29, seed=42)
    assert ca.band_source == "model_law"
    assert np.all(np.isfinite(ca.steps["band_lower"]))
    assert np.all(np.isfinite(ca.steps["band_upper"]))


@pytest.mark.parametrize("shift", [1000.0, 1e5])
def test_representability_guard_vetoes_false_convergence_at_large_predictor_offset(
    shift: float,
) -> None:
    """Round 2 P1 #2: Shifted covariates stay shift-invariant and representability-limited offsets never report ``converged=True``."""
    x = np.linspace(0.0, 1.0, 4) + shift
    y = np.array([0.0, 0.0, 1.0, 1.0])
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="binomial",
            link=PowerLink(2.0),
            selection_penalty=0.0,
            features={"x": Numeric()},
            tol=1e-8,
        ).fit(X, y)
    assert not model.result.converged
    assert model.result.termination_reason == "mean_space_boundary"
    assert model.result.mean_space_boundary_rows >= 1
    assert model.result.deviance < 2.129

    # Large uncentred constant offset hits the published-predictor representability pad:
    # the guard must veto false convergence and disclose the representability boundary.
    X_off = pd.DataFrame({"x": np.linspace(0.0, 1.0, 4)})
    offset = np.full(4, shift)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m_off = SuperGLM(
            family="binomial",
            link=PowerLink(2.0),
            selection_penalty=0.0,
            features={"x": Numeric()},
            tol=1e-8,
        ).fit(X_off, y, offset=offset)
    assert not m_off.result.converged
    assert m_off.result.termination_reason == "mean_space_boundary"
    assert m_off.result.mean_space_boundary_rows >= 1
    assert any("representability" in str(w.message) for w in caught)


def test_non_binomial_fits_disclose_clipping_floors_with_accurate_messages() -> None:
    """Round 2 P1 #3 & P3 #13: Non-binomial clip floors disclose nonconvergence with accurate link bounds."""
    X = pd.DataFrame({"x": np.zeros(200)})

    y_sparse = np.zeros(200)
    y_sparse[0] = 1.0
    with warnings.catch_warnings(record=True) as w_pow:
        warnings.simplefilter("always")
        m_pow = SuperGLM(
            family="poisson", link=PowerLink(6.0), selection_penalty=0.0, features={}
        ).fit(X, y_sparse)
    assert not m_pow.result.converged
    assert m_pow.result.termination_reason == "mean_space_boundary"
    assert m_pow.result.mean_space_boundary_rows == 200
    msg_pow = " ".join(str(w.message) for w in w_pow)
    assert "within 1e-7" not in msg_pow
    assert "PowerLink" in msg_pow

    y_alt = np.tile([0.0, 1.0], 100)
    with warnings.catch_warnings(record=True) as w_nb:
        warnings.simplefilter("always")
        m_nb = SuperGLM(
            family="poisson",
            link=NegativeBinomialLink(1e-11),
            selection_penalty=0.0,
            features={},
        ).fit(X, y_alt)
    assert not m_nb.result.converged
    assert m_nb.result.termination_reason == "mean_space_boundary"
    assert m_nb.result.mean_space_boundary_rows == 200
    msg_nb = " ".join(str(w.message) for w in w_nb)
    assert "within 1e-7" not in msg_nb
    assert "NegativeBinomialLink" in msg_nb

    # Penalized binomial PowerLink(6) also discloses mean_space_boundary (not step_rejected with 0 rows)
    X_pen = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 200)})
    with warnings.catch_warnings(record=True) as w_pen:
        warnings.simplefilter("always")
        m_pen = SuperGLM(
            family="binomial",
            link=PowerLink(6.0),
            selection_penalty=0.01,
            features={"x": Numeric()},
        ).fit(X_pen, y_sparse)
    assert not m_pen.result.converged
    assert m_pen.result.termination_reason == "mean_space_boundary"
    assert m_pen.result.mean_space_boundary_rows > 0
    msg_pen = " ".join(str(w.message) for w in w_pen)
    assert "within 1e-7" not in msg_pen
    assert "PowerLink" in msg_pen


def test_negative_binomial_link_offset_check_uses_unclipped_predictors() -> None:
    """Round 2 P1 #4: ``NegativeBinomialLink(1e9)`` recalibration preserves offsets past ``-30``."""
    X = pd.DataFrame({"x": np.zeros(80)})
    y_fit = np.tile([0.0, 1.0], 40)
    model = SuperGLM(
        family="binomial",
        link=NegativeBinomialLink(1e9),
        selection_penalty=0.0,
        features={},
    ).fit(X, y_fit, offset=np.zeros(80))
    o = np.repeat([-110.0, -90.0], 40)
    y_chk = np.r_[np.r_[np.ones(10), np.zeros(30)], np.r_[np.ones(20), np.zeros(20)]]
    slope = model.offset_check(X, y_chk, offset=o).slope
    assert slope == pytest.approx(math.log(2.0) / 20.0, rel=1e-6, abs=1e-6)


def test_overridden_tail_link_instance_preserves_splice_cdf_plus_survival_law() -> None:
    """Round 2 P1 #5: Instance-overridden ``LogitLink.inverse`` declines ``tail_rows`` so ``cdf + survival == 1``."""
    from scipy.special import expit

    from superglm import GammaLS, GeneralizedParetoLSS, Splice, SuperLSS

    link = LogitLink()
    link.inverse = lambda eta: expit(2.0 * np.asarray(eta, dtype=np.float64))  # type: ignore[method-assign]
    link.deriv_inverse = (  # type: ignore[method-assign]
        lambda eta: (
            2.0
            * expit(2.0 * np.asarray(eta, dtype=np.float64))
            * expit(-2.0 * np.asarray(eta, dtype=np.float64))
        )
    )
    assert not pair_of(Binomial(), link).tail_rows

    ys = np.where(
        np.arange(100) < 20, 12.0 + np.linspace(0.5, 5.0, 100), np.linspace(1.0, 8.0, 100)
    )
    X = pd.DataFrame({"x": np.zeros(100)})
    gb, gt = GammaLS(), GeneralizedParetoLSS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp = Splice.from_models(
            body=SuperLSS(gb, gb.mean(), gb.scale()),
            tail=SuperLSS(gt, gt.scale(), gt.shape()),
            exceedance=SuperGLM(family="binomial", link=link, selection_penalty=0.0, features={}),
            threshold=10.0,
        ).fit(X, ys)
    cdf = float(sp.predict_cdf(X.iloc[:1], 10.0)[0])
    surv = float(sp.predict_survival(X.iloc[:1], 10.0)[0])
    assert cdf + surv == pytest.approx(1.0, rel=1e-12, abs=1e-12)


def test_penalized_log_binomial_pirls_rejects_invalid_proposals() -> None:
    """Round 2 P2 #6: Penalized ``fit_pirls`` backtracks invalid ``eta >= 0`` proposals on log-binomial."""
    x = np.repeat([-1.0, 1.0], 40)
    y = np.r_[np.r_[np.ones(2), np.zeros(38)], np.r_[np.ones(38), np.zeros(2)]]
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="binomial",
            link="log",
            selection_penalty=0.1,
            max_iter=1,
            features={"x": Numeric()},
        ).fit(X, y)
    raw_eta = model._predict_eta_raw_exact(X)
    assert np.all(raw_eta < 0.0), f"max eta={raw_eta.max()}"


def test_scaled_log_link_lower_tail_converges_accurately_and_discloses_deep_clip() -> None:
    """Round 3 P2 #3: Overridden log-link subclasses keep unclipped lower-tail means and converge to ~1e-9."""

    class ScaledLogLink(LogLink):
        def link(self, mu):
            return 0.5 * np.log(mu)

        def inverse(self, eta):
            return np.exp(2.0 * eta)

        def deriv(self, mu):
            return 0.5 / mu

        def deriv_inverse(self, eta):
            return 2.0 * np.exp(2.0 * eta)

        def deriv2_inverse(self, eta):
            return 4.0 * np.exp(2.0 * eta)

    link = ScaledLogLink()
    X = pd.DataFrame({"x": [0.0, 0.0]})
    y = np.array([1.0, 0.0])
    w = np.array([1.0, 1e9])
    for penalty in (0.0, 0.01):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(
                family="binomial", link=link, selection_penalty=penalty, features={}
            ).fit(X, y, sample_weight=w)
        raw_prob = float(link.inverse(model._predict_eta_raw_exact(X))[0])
        assert model.result.converged
        assert model.result.termination_reason == "converged"
        assert raw_prob == pytest.approx(1e-9, rel=1e-4)
        assert model.result.deviance == pytest.approx(43.446532, rel=1e-4)
        # Round 4 P1 #2: predict(), metrics(), residual rows and published log_likelihood agree.
        assert float(model.predict(X)[0]) == pytest.approx(1e-9, rel=1e-4)
        assert model.metrics(X, y, sample_weight=w).deviance == pytest.approx(
            model.result.deviance, rel=1e-6
        )
        assert float(model._fit_stats.log_likelihood) == pytest.approx(-21.723266, rel=1e-4)
        # Round 5 P1 #2: no-offset null deviance matches fitted deviance on intercept-only model.
        assert float(model._fit_stats.null_deviance) == pytest.approx(
            model.result.deviance, rel=1e-4
        )
        assert abs(float(model._fit_stats.explained_deviance)) < 1e-4
        from superglm.inference.checks import glm_residual_rows

        assert float(glm_residual_rows(model, X, y, sample_weight=w).mu[0]) == pytest.approx(
            1e-9, rel=1e-4
        )

    # Below 1e-15 where Bernoulli deviance_unit floors mu, the clip is still disclosed.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        deep = SuperGLM(family="binomial", link=link, selection_penalty=0.0, features={}).fit(
            X, y, sample_weight=np.array([1.0, 1e18])
        )
    assert not deep.result.converged
    assert deep.result.termination_reason == "clip_held"

    from superglm.solvers.irls_state import unclipped_binomial_deviance_delta

    assert (
        unclipped_binomial_deviance_delta(
            Binomial(),
            link,
            y,
            w,
            np.array([0.5 * math.log(1e-9), 0.5 * math.log(1e-9)]),
            np.array([0.5 * math.log(5e-9), 0.5 * math.log(5e-9)]),
        )
        is None
    )
    delta = unclipped_binomial_deviance_delta(
        Binomial(),
        link,
        y,
        np.array([1.0, 1e18]),
        np.array([0.5 * math.log(1e-18), 0.5 * math.log(1e-18)]),
        np.array([0.5 * math.log(5e-18), 0.5 * math.log(5e-18)]),
    )
    assert delta is not None and delta < 0.0


def test_invalid_proposals_never_invoke_custom_inverse_outside_declared_domain() -> None:
    """Round 2 P2 #8: ``_evaluate_irls_state`` checks ``declared_eta_domain`` before calling ``link.inverse``."""

    class StrictBoundedIdentity(IdentityLink):
        eta_domain = (0.0, 1.0)

        def inverse(self, eta):
            arr = np.asarray(eta, dtype=np.float64)
            if np.any((arr <= 0.0) | (arr >= 1.0)):
                raise ValueError("inverse called outside (0, 1)")
            return arr

    x = np.repeat([-1.0, 1.0], 20)
    y = 0.5 + x
    X = pd.DataFrame({"x": x})
    for penalty in (0.0, 0.1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(
                family="gaussian",
                link=StrictBoundedIdentity(),
                selection_penalty=penalty,
                features={"x": Numeric()},
            ).fit(X, y)
        eta = model._predict_eta_raw_exact(X)
        assert np.all((eta > 0.0) & (eta < 1.0))


def test_disconnected_sqrt_binomial_phase_one_start_converges() -> None:
    """Round 2 P2 #9: ``interior_start`` finds a feasible start on ``SqrtLink``'s disconnected branch."""
    x = np.repeat([-1.0, 1.0], 40)
    y = np.tile([0.0, 1.0], 40)
    offset = 1.2 * x
    X = pd.DataFrame({"x": x})
    model = SuperGLM(
        family="binomial",
        link=SqrtLink(),
        selection_penalty=0.0,
        features={"x": Numeric()},
    ).fit(X, y, offset=offset)
    assert model.result.converged
    assert model.result.deviance == pytest.approx(80.0 * 2.0 * math.log(2.0), rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("discrete", [False, True])
def test_superlss_repairs_feasible_automatic_start_into_restricted_eta_domain(
    discrete: bool,
) -> None:
    """Round 2 P2 #10: ``_repair_initial_domains`` uses slope repair / phase-1 LP in dense & discrete modes."""
    from superglm import GammaLS, SuperLSS

    class RestrictedLogLink(LogLink):
        eta_domain = (-0.5, 0.5)

    o = np.repeat([-0.45, 0.45], 40)
    x = np.sign(o).copy()
    x[0] = -x[0]
    x[40] = -x[40]
    y = np.exp(o) * np.tile([0.9, 1.1], 40)
    X = pd.DataFrame({"o": o, "x": x})
    fam = GammaLS()
    model = SuperLSS(
        fam,
        fam.mean("x", offset="o", link=RestrictedLogLink()),
        fam.scale(),
        discrete=discrete,
    ).fit(X, y)
    assert model.result_.converged

    # Genuinely infeasible no-intercept problem is still refused.
    X_bad = pd.DataFrame({"o": np.full(20, -2.0), "x": np.zeros(20)})
    with pytest.raises(ValueError):
        SuperLSS(
            fam,
            fam.mean("x", intercept=False, offset="o", link=RestrictedLogLink()),
            fam.scale(),
            discrete=discrete,
        ).fit(X_bad, np.ones(20))


def test_zero_weight_out_of_domain_row_works_in_fit_reml_and_summary() -> None:
    """Round 2 P2 #11: Zero-weight out-of-domain rows never fail ``fit_reml`` or overflow ``summary()``."""
    from superglm import Spline

    x = np.linspace(-1.0, 1.0, 100)
    y = 1.0 + 0.1 * x + 0.02 * np.sin(10.0 * x)
    w = np.ones(100)
    w[0] = 0.0
    o = np.zeros(100)
    o[0] = -5.0
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m_reml = SuperGLM(
            family="gaussian",
            link=PowerLink(-0.025),
            features={"x": Spline(n_knots=4)},
        ).fit_reml(X, y, sample_weight=w, offset=o)
        s_reml = m_reml.summary()
        m_fit = SuperGLM(
            family="gaussian",
            link=PowerLink(-0.025),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, sample_weight=w, offset=o)
        s_fit = m_fit.summary()
    assert m_reml.result.converged and s_reml is not None
    assert m_fit.result.converged and s_fit is not None


def test_is_shifted_log_link_rejects_overridden_instances_and_high_domains() -> None:
    """Round 2 P3 #12: ``_is_shifted_log_link`` checks ``inverse`` and avoids ``exp`` overflow."""
    from superglm.links import _is_shifted_log_link

    scaled_exp = LogLink()
    scaled_exp.inverse = lambda eta: np.exp(2.0 * np.asarray(eta, dtype=np.float64))  # type: ignore[method-assign]
    scaled_mul = LogLink()
    scaled_mul.inverse = lambda eta: 2.0 * np.exp(np.asarray(eta, dtype=np.float64))  # type: ignore[method-assign]

    class HighDomainLog(LogLink):
        eta_domain = (750.0, 800.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not _is_shifted_log_link(scaled_exp)
        assert not _is_shifted_log_link(scaled_mul)
        assert not _is_shifted_log_link(HighDomainLog())
        assert _is_shifted_log_link(LogLink())


def test_glm_null_replicates_negative_power_links_stay_finite() -> None:
    """Round 3 P1 #1: Posterior draws on negative-power links never blow up or overflow simulation."""
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X_pois = pd.DataFrame({"x": np.zeros(8)})
    y_pois = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_pois = SuperGLM(
            family="poisson", link=PowerLink(-0.6), selection_penalty=0.0, features={}
        ).fit(X_pois, y_pois)
    rows_pois = glm_residual_rows(m_pois, X_pois, y_pois)
    rep_pois = glm_null_replicates(m_pois, X_pois, rows_pois, n_draws=39, seed=42)
    assert np.all(np.isfinite(rep_pois.totals))
    assert np.all(np.isfinite(rep_pois.quantile))

    X_gaus = pd.DataFrame({"x": [0.0, 0.0]})
    y_gaus = np.array([0.001, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_gaus = SuperGLM(
            family="gaussian", link=PowerLink(-0.025), selection_penalty=0.0, features={}
        ).fit(X_gaus, y_gaus)
    rows_gaus = glm_residual_rows(m_gaus, X_gaus, y_gaus)
    rep_gaus = glm_null_replicates(m_gaus, X_gaus, rows_gaus, n_draws=19, seed=42)
    assert np.all(np.isfinite(rep_gaus.totals))
    assert np.all(np.isfinite(rep_gaus.quantile))


@pytest.mark.parametrize("family_name", ["binomial", "poisson"])
def test_overridden_clip_eta_is_detected_dynamically(family_name: str) -> None:
    """Round 3 P1 #2: Custom ``clip_eta`` bounds are disclosed and disabled ``clip_eta`` converges."""
    X = pd.DataFrame({"x": np.zeros(200)})
    y = np.zeros(200)
    y[0] = 1.0

    raised_floor = PowerLink(2.0)
    raised_floor.clip_eta = lambda e: np.clip(e, 0.01, 1e12)  # type: ignore[method-assign]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_clipped = SuperGLM(
            family=family_name, link=raised_floor, selection_penalty=0.0, features={}
        ).fit(X, y)
    assert not m_clipped.result.converged
    assert m_clipped.result.termination_reason == "mean_space_boundary"

    unclipped = PowerLink(6.0)
    unclipped.clip_eta = lambda e: e  # type: ignore[method-assign]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_free = SuperGLM(
            family=family_name, link=unclipped, selection_penalty=0.0, features={}
        ).fit(X, y)
    assert m_free.result.converged
    assert m_free.predict(X)[0] == pytest.approx(0.005, rel=1e-5)


@pytest.mark.parametrize("offset_scale", [0.21, 1.2])
@pytest.mark.parametrize("penalty", [0.0, 0.05])
def test_raising_inverse_null_model_and_gaussian_declared_bounds(
    offset_scale: float, penalty: float
) -> None:
    """Round 3 P2 #4: Null-model trials guard declared domains and Gaussian preserves ``bounded_eta_range``."""

    class StrictBoundedIdentity(IdentityLink):
        eta_domain = (0.0, 1.0)

        def inverse(self, eta):
            arr = np.asarray(eta, dtype=np.float64)
            if np.any((arr <= 0.0) | (arr >= 1.0)):
                raise ValueError("inverse called outside (0, 1)")
            return arr

    x = np.repeat([-1.0, 1.0], 20)
    y = 0.4 + 0.2 * x
    offset = offset_scale * x
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="gaussian",
            link=StrictBoundedIdentity(),
            selection_penalty=penalty,
            features={"x": Numeric()},
        ).fit(X, y, offset=offset)
    eta = model._predict_eta_raw_exact(X, offset=offset)
    assert model.result.converged
    assert np.all((eta > 0.0) & (eta < 1.0))


@pytest.mark.parametrize("penalty", [0.0, 0.01])
def test_mixed_sign_sqrt_link_feasible_start_converges(penalty: float) -> None:
    """Round 3 P2 #5: ``interior_start`` finds mixed-sign feasible starts on ``(-1, 0) U (0, 1)``."""
    x = np.repeat([-1.0, -1.0, 1.0, 1.0], 20)
    y = np.tile([0.0, 1.0], 40)
    offset = 1.2 * x + np.repeat([-1.0, 1.0, -1.0, 1.0], 20) / math.sqrt(2.0)
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="binomial",
            link=SqrtLink(),
            selection_penalty=penalty,
            features={"x": Numeric()},
        ).fit(X, y, offset=offset)
    eta = model._predict_eta_raw_exact(X, offset=offset)
    assert model.result.converged
    assert model.result.termination_reason == "converged"
    assert model.result.deviance == pytest.approx(110.90354888959125, abs=0.5)
    assert np.all((eta != 0.0) & (np.abs(eta) < 1.0))
    assert np.any(eta < 0.0) and np.any(eta > 0.0)


@pytest.mark.parametrize("penalty", [0.0, 0.01])
@pytest.mark.parametrize("max_iter", [1, 100])
def test_restricted_log_link_intersects_declared_and_mean_space_domains(
    penalty: float, max_iter: int
) -> None:
    """Round 3 P2 #6: ``LogLink`` subclasses with ``eta_domain`` stay inside ``declared ∩ (-inf, 0)``."""

    class RestrictedLogLink(LogLink):
        eta_domain = (-0.5, 0.5)

    x = np.repeat([-1.0, 1.0], 40)
    y = np.concatenate([np.r_[np.ones(30), np.zeros(10)], np.r_[np.ones(30), np.zeros(10)]])
    offset = 0.25 * x
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="binomial",
            link=RestrictedLogLink(),
            selection_penalty=penalty,
            features={"x": Numeric()},
        ).fit(X, y, offset=offset, max_iter=max_iter)
    eta = model._predict_eta_raw_exact(X, offset=offset)
    assert np.all((eta > -0.5) & (eta < 0.0))
    if max_iter == 100:
        assert model.result.converged
        assert np.allclose(eta, math.log(0.75), atol=1e-2)


def test_offset_check_ignores_zero_weight_out_of_domain_row() -> None:
    """Round 3 P2 #7: Zero-weight out-of-domain rows never overflow or poison ``offset_check``."""
    from superglm import offset_check

    rng = np.random.default_rng(0)
    x = np.linspace(-1.0, 1.0, 40)
    offset = 1e-4 * np.sign(x)
    offset[0] = -5.0
    y = 1.0 + 0.1 * x + 0.05 * rng.standard_normal(40)
    weights = np.ones(40)
    weights[0] = 0.0
    X = pd.DataFrame({"x": x})
    X_drop = X.iloc[1:].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="gaussian",
            link=PowerLink(-0.025),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, sample_weight=weights, offset=offset)
        model_drop = SuperGLM(
            family="gaussian",
            link=PowerLink(-0.025),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X_drop, y[1:], sample_weight=weights[1:], offset=offset[1:])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        oc = offset_check(model, X, y, offset=offset, sample_weight=weights)
        oc_drop = offset_check(
            model_drop, X_drop, y[1:], offset=offset[1:], sample_weight=weights[1:]
        )
    assert math.isfinite(oc.slope)
    assert oc.slope == pytest.approx(oc_drop.slope, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(
    ("link", "expected_mean"),
    [(PowerLink(6.0), "0.01"), (NegativeBinomialLink(1e-11), "0.1")],
)
def test_reml_boundary_warning_reports_link_boundary_detail(link, expected_mean: str) -> None:
    """Round 3 P3 #8 & Round 4 P3 #9: ``fit_reml`` warnings report actual clipped means before representability."""
    from superglm import Spline

    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 200)})
    y = np.zeros(200)
    y[0] = 1.0
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model = SuperGLM(
            family="poisson", link=link, features={"x": Spline(n_knots=4)}, discrete=True
        ).fit_reml(X, y)
    assert not model.result.converged
    msgs = [str(w.message) for w in rec if "fit_reml did not converge" in str(w.message)]
    assert msgs
    assert type(link).__name__ in msgs[0]
    assert expected_mean in msgs[0]
    assert "1e-7" not in msgs[0]
    assert "logit" not in msgs[0]


def test_is_shifted_log_link_handles_overflow_and_tiny_domain_scaling() -> None:
    """Round 3 P3 #9: ``_is_shifted_log_link`` suppresses probe overflow warnings and checks relative increments."""
    from superglm.links import _is_shifted_log_link

    class OverflowExpLink(LogLink):
        eta_domain = (400.0, 500.0)

        def inverse(self, eta):
            return np.exp(2.0 * np.asarray(eta, dtype=np.float64))

        def deriv_inverse(self, eta):
            return 2.0 * np.exp(2.0 * np.asarray(eta, dtype=np.float64))

    class TwoExpOnTinyDomain(LogLink):
        eta_domain = (-35.0, -30.0)

        def inverse(self, eta):
            return 2.0 * np.exp(np.asarray(eta, dtype=np.float64))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert not _is_shifted_log_link(OverflowExpLink())
        assert not _is_shifted_log_link(TwoExpOnTinyDomain())


def test_clip_held_warning_reports_actual_link_clip_threshold() -> None:
    """Round 3 P3 #10: ``clip_held`` discloses the link's actual clipped mean instead of hardcoding 1e-7."""
    X = pd.DataFrame({"x": np.zeros(200)})
    y = np.zeros(200)
    y[0] = 1.0
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model = SuperGLM(
            family="binomial", link=PowerLink(-6.0), selection_penalty=0.0, features={}
        ).fit(X, y)
    assert not model.result.converged
    assert model.result.termination_reason == "clip_held"
    msgs = [str(w.message) for w in rec if "clip_held" in str(w.message)]
    assert msgs
    assert "0.01" in msgs[0]
    assert "1e-7" not in msgs[0]
    assert model.result.mean_space_boundary_detail is not None
    assert "0.01" in model.result.mean_space_boundary_detail


@pytest.mark.pins_behaviour
def test_glm_null_replicates_uses_per_row_weights_not_global_max() -> None:
    """Round 4 P1 #1: Pins that a huge weight on a low-rate row does not bias high-rate row replicates."""
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X_fit = pd.DataFrame({"x": np.zeros(10)})
    y_fit = np.array([1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 1.0])
    model = SuperGLM(family="poisson", link="log", selection_penalty=0.0, features={}).fit(
        X_fit, y_fit
    )
    X_ho = pd.DataFrame({"x": [0.0, 0.0]})
    y_ho = np.array([1.5e6, 0.0])
    off_ho = np.log(np.array([1.5e6, 1e-9]))
    w_ho = np.array([1.0, 1e9])
    rows = glm_residual_rows(model, X_ho, y_ho, sample_weight=w_ho, offset=off_ho)
    rep = glm_null_replicates(model, X_ho, rows, n_draws=99, seed=42)
    assert np.all(np.isfinite(rep.totals))
    assert float(np.median(rep.totals[:, 0])) > 1.2e6


@pytest.mark.parametrize("parameter_uncertainty", [False, True])
def test_glm_null_replicates_clamps_extreme_holdout_rate_fallback(
    parameter_uncertainty: bool,
) -> None:
    """Round 4 P2 #3: Extreme holdout rates near 1e-12 on Poisson PowerLink(-0.6) never raise."""
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X_tr = pd.DataFrame({"x": np.array([-1.0, -1.0, 1.0, 1.0, -1.0, 1.0])})
    y_tr = np.array([1.0, 0.0, 5.0, 4.0, 1.0, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="poisson", link=PowerLink(-0.6), selection_penalty=0.0, features={"x": Numeric()}
        ).fit(X_tr, y_tr)
    X_ext = pd.DataFrame({"x": np.array([-1.0, 1.0])})
    eta_base = model._predict_eta_raw_exact(X_ext)
    off_ext = np.array([0.0, 1e-12 - float(eta_base[1])])
    y_ext = np.array([1.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = glm_residual_rows(model, X_ext, y_ext, offset=off_ext)
        rep = glm_null_replicates(
            model, X_ext, rows, n_draws=19, seed=42, parameter_uncertainty=parameter_uncertainty
        )
    assert np.all(np.isfinite(rep.totals))
    assert np.all(np.isfinite(rep.quantile))


@pytest.mark.parametrize("n_rows", [300, 10000])
def test_representability_guard_has_no_unit_floor_on_disabled_power_clip(n_rows: int) -> None:
    """Round 4 P2 #4: Disabled PowerLink(6).clip_eta converges to 1/n without artificial 1.0 floor."""
    X = pd.DataFrame({"x": np.zeros(n_rows)})
    y = np.zeros(n_rows)
    y[0] = 1.0

    unclipped = PowerLink(6.0)
    unclipped.clip_eta = lambda e: e  # type: ignore[method-assign]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_free = SuperGLM(family="poisson", link=unclipped, selection_penalty=0.0, features={}).fit(
            X, y
        )
        m_default = SuperGLM(
            family="poisson", link=PowerLink(6.0), selection_penalty=0.0, features={}
        ).fit(X, y)
    assert m_free.result.converged
    assert float(m_free.predict(X)[0]) == pytest.approx(1.0 / n_rows, rel=1e-5)
    assert not m_default.result.converged
    assert m_default.result.termination_reason == "mean_space_boundary"


def test_penalized_pirls_discloses_clip_held_on_non_converged_stops(monkeypatch) -> None:
    """Round 4 P2 #5: ``fit_pirls`` reports ``clip_held`` and boundary detail on penalized fits."""
    import superglm.model.fit_ops as fit_ops_mod

    pirls_calls = 0
    orig_fit_pirls = fit_ops_mod.fit_pirls

    def spy_fit_pirls(*args, **kwargs):
        nonlocal pirls_calls
        pirls_calls += 1
        return orig_fit_pirls(*args, **kwargs)

    monkeypatch.setattr(fit_ops_mod, "fit_pirls", spy_fit_pirls)

    x = np.repeat([-1.0, 1.0], 200)
    y = np.zeros(400)
    y[0] = 1.0
    y[200] = 1.0
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model = SuperGLM(
            family="binomial",
            link=PowerLink(-6.0),
            selection_penalty=0.01,
            features={"x": Numeric()},
        ).fit(X, y)
    assert pirls_calls >= 1
    assert not model.result.converged
    assert model.result.termination_reason == "clip_held"
    assert model.result.clip_held_rows > 0
    msgs = [str(w.message) for w in rec if "clip_held" in str(w.message)]
    assert msgs and "0.01" in msgs[0] and "1e-7" not in msgs[0]
    assert model.result.mean_space_boundary_detail is not None
    assert "0.01" in model.result.mean_space_boundary_detail

    # Also verify deep ScaledLogLink with a genuine penalized feature discloses clip_held in PIRLS.
    class ScaledLogLink(LogLink):
        def link(self, mu):
            return 0.5 * np.log(mu)

        def inverse(self, eta):
            return np.exp(2.0 * eta)

        def deriv(self, mu):
            return 0.5 / mu

        def deriv_inverse(self, eta):
            return 2.0 * np.exp(2.0 * eta)

        def deriv2_inverse(self, eta):
            return 4.0 * np.exp(2.0 * eta)

    X_deep = pd.DataFrame({"x": np.array([-1.0, -1.0, 1.0, 1.0])})
    y_deep = np.array([1.0, 0.0, 1.0, 0.0])
    w_deep = np.array([1.0, 1e18, 1.0, 1e18])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        deep = SuperGLM(
            family="binomial",
            link=ScaledLogLink(),
            selection_penalty=0.01,
            features={"x": Numeric()},
        ).fit(X_deep, y_deep, sample_weight=w_deep)
    assert not deep.result.converged
    assert deep.result.termination_reason == "clip_held"
    assert deep.result.clip_held_rows > 0


@pytest.mark.parametrize("offset_scale", [0.25, 0.3])
def test_null_model_respects_intersected_declared_and_mean_space_domain(
    offset_scale: float,
) -> None:
    """Round 4 P2 #6: Infeasible intersected null domains warn and publish NaN null statistics."""

    class RestrictedLogLink(LogLink):
        eta_domain = (-0.5, 0.5)

    x = np.repeat([-1.0, 1.0], 40)
    y = np.concatenate([np.r_[np.ones(30), np.zeros(10)], np.r_[np.ones(30), np.zeros(10)]])
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model = SuperGLM(
            family="binomial",
            link=RestrictedLogLink(),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, offset=offset_scale * x)
    assert math.isnan(model._fit_stats.null_deviance)
    assert math.isnan(model._fit_stats.explained_deviance)
    assert any("intercept-only null model" in str(w.message) for w in rec)


def test_browser_fast_path_declines_overridden_clip_eta() -> None:
    """Round 4 P2 #7: ``exceedance_link_spec`` and ``link_spec`` decline custom or disabled ``clip_eta``."""
    from superglm.editor.lss.panel import link_spec
    from superglm.editor.splice.risk import exceedance_link_spec

    custom_power = PowerLink(2.0)
    custom_power.clip_eta = lambda e: np.clip(e, 0.01, 1e12)  # type: ignore[method-assign]
    assert exceedance_link_spec(custom_power) is None

    disabled_log = LogLink()
    disabled_log.clip_eta = lambda e: e  # type: ignore[method-assign]
    assert exceedance_link_spec(disabled_log) is None
    assert link_spec(disabled_log) == {"kind": "other"}


@pytest.mark.pins_behaviour
def test_is_shifted_log_link_recognizes_large_floor_lower_bounded_log_link() -> None:
    """Round 4 P2 #8: Pins that ``LowerBoundedLogLink(1e6)`` is recognized as shifted-log for rating tables."""
    from superglm import SuperLSS
    from superglm.distributional import GaussianLS
    from superglm.distributional.families.gaussian import LowerBoundedLogLink
    from superglm.links import _is_shifted_log_link

    assert _is_shifted_log_link(LowerBoundedLogLink(1e6))
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=100)})
    y = 1e7 + 1e6 * rng.normal(size=100)
    fam = GaussianLS(scale_floor=1e6)
    lss = SuperLSS(fam, fam.location("x"), fam.scale("x")).fit(X, y)
    payload = lss.rating_table_payload(X)
    assert payload is not None


@pytest.mark.pins_behaviour
def test_glm_null_replicates_zero_dispersion_tweedie_keeps_point_mass() -> None:
    """Round 5 P1 #1: Pins that zero-dispersion Tweedie replicates remain deterministic point mass ``mu``."""
    from superglm.distributions import Tweedie
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X = pd.DataFrame({"x": np.zeros(6)})
    y = np.ones(6)
    model = SuperGLM(family=Tweedie(p=1.1), link="log", selection_penalty=0.0, features={}).fit(
        X, y
    )
    rows = glm_residual_rows(model, X, y)
    rep = glm_null_replicates(model, X, rows, n_draws=19, seed=42)
    np.testing.assert_allclose(rep.totals, 1.0, atol=1e-12)


def test_scaled_log_link_reml_leverage_and_offset_check_stay_consistent() -> None:
    """Round 5 P1 #3, P1 #4, P2 #6: ``fit_reml`` summary, leverage, and ``offset_check`` read ``working_mean``."""
    from superglm import Spline, offset_check

    class ScaledLogLink(LogLink):
        def link(self, mu):
            return 0.5 * np.log(mu)

        def inverse(self, eta):
            return np.exp(2.0 * eta)

        def deriv(self, mu):
            return 0.5 / mu

        def deriv_inverse(self, eta):
            return 2.0 * np.exp(2.0 * eta)

        def deriv2_inverse(self, eta):
            return 4.0 * np.exp(2.0 * eta)

    # P1 #3: discrete fit_reml summary / _fit_stats agrees with metrics().
    x_reml = np.repeat(np.linspace(-1.0, 1.0, 10), 2)
    y_reml = np.tile([1.0, 0.0], 10)
    w_reml = np.tile([1.0, 1e9], 10)
    X_reml = pd.DataFrame({"x": x_reml})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_reml = SuperGLM(
            family="binomial",
            link=ScaledLogLink(),
            features={"x": Spline(n_knots=4)},
            discrete=True,
        ).fit_reml(X_reml, y_reml, sample_weight=w_reml)
    met_reml = m_reml.metrics(X_reml, y_reml, sample_weight=w_reml)
    assert float(m_reml._fit_stats.log_likelihood) == pytest.approx(
        float(met_reml.log_likelihood), rel=1e-5
    )

    # P1 #4: leverage sum matches EDF = 2.0 (unclipped working weights).
    X_lev = pd.DataFrame({"x": [-1.0, -1.0, 1.0, 1.0]})
    y_lev = np.array([1.0, 0.0, 1.0, 0.0])
    w_lev = np.array([1.0, 1e9, 1.0, 1e9])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_lev = SuperGLM(
            family="binomial",
            link=ScaledLogLink(),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X_lev, y_lev, sample_weight=w_lev)
    assert float(m_lev.metrics(X_lev, y_lev, sample_weight=w_lev).leverage.sum()) == pytest.approx(
        2.0, abs=1e-4
    )
    assert float(m_lev.predict(X_lev)[0]) == pytest.approx(1e-9, rel=1e-3)

    # P2 #6: offset_check recovers slope ~1.0 and SE ~2.88539.
    y_oc = np.array([1.0, 0.0, 1.0, 0.0])
    w_oc = np.array([1.0, 1e9, 1.0, 2e9])
    off_oc = np.repeat(-0.5 * np.log(1.0 + w_oc[1::2]), 2)
    X_oc = pd.DataFrame({"x": np.zeros(4)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_oc = SuperGLM(
            family="binomial", link=ScaledLogLink(), selection_penalty=0.0, features={}
        ).fit(X_oc, y_oc, sample_weight=w_oc, offset=off_oc)
    oc = offset_check(m_oc, X_oc, y_oc, offset=off_oc, sample_weight=w_oc)
    assert oc.slope == pytest.approx(1.0, abs=1e-2)
    assert oc.slope_se == pytest.approx(2.88539, rel=1e-2)


@pytest.mark.pins_behaviour
def test_glm_null_replicates_does_not_truncate_poisson_rate_1e16() -> None:
    """Round 5 P2 #5: Pins that valid Poisson rates up to 1e16 are not truncated at 1e15."""
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X = pd.DataFrame({"x": np.zeros(10)})
    y = np.ones(10)
    model = SuperGLM(family="poisson", link="log", selection_penalty=0.0, features={}).fit(X, y)
    X_ho = pd.DataFrame({"x": [0.0]})
    y_ho = np.array([1e6])
    off_ho = np.array([math.log(1e6)])
    w_ho = np.array([1e10])
    rows = glm_residual_rows(model, X_ho, y_ho, sample_weight=w_ho, offset=off_ho)
    rep = glm_null_replicates(model, X_ho, rows, n_draws=39, seed=42, parameter_uncertainty=False)
    assert float(np.median(rep.totals[:, 0])) == pytest.approx(1e16, rel=1e-3)


def test_closed_form_null_intercept_respects_instance_declared_eta_domain() -> None:
    """Round 5 P2 #7: Instance-declared ``eta_domain`` blocks infeasible closed-form null intercepts."""
    link = LogLink()
    link.eta_domain = (-0.5, 0.5)  # type: ignore[attr-defined]
    x = np.repeat([-1.0, 1.0], 4)
    y = np.tile([0.0, 1.0, 1.0, 2.0], 2)
    X = pd.DataFrame({"x": x})
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model = SuperGLM(
            family="poisson", link=link, selection_penalty=0.0, features={"x": Numeric()}
        ).fit(X, y, offset=0.6 * x)
    assert math.isnan(model._fit_stats.null_deviance)
    assert any("intercept-only null model" in str(w.message) for w in rec)


@pytest.mark.parametrize("parameter_uncertainty", [False, True])
def test_glm_null_replicates_handles_extreme_nb_and_tweedie_frequency_rates(
    parameter_uncertainty: bool,
) -> None:
    """Round 5 P2 #8: Extreme NB ``n/p`` and Tweedie ``1e18`` frequency-weight rates stay finite without raising."""
    from superglm.distributions import NegativeBinomial, Tweedie
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X_nb = pd.DataFrame({"x": np.zeros(10)})
    y_nb = np.ones(10)
    m_nb = SuperGLM(
        family=NegativeBinomial(theta=1e-6), link="log", selection_penalty=0.0, features={}
    ).fit(X_nb, y_nb)
    X_nb_ho = pd.DataFrame({"x": [0.0, 0.0]})
    rows_nb = glm_residual_rows(
        m_nb, X_nb_ho, np.array([1.0, 1.0]), offset=np.log(np.array([9.5e14, 1.0]))
    )
    rep_nb = glm_null_replicates(
        m_nb, X_nb_ho, rows_nb, n_draws=19, seed=42, parameter_uncertainty=parameter_uncertainty
    )
    assert np.all(np.isfinite(rep_nb.totals))
    assert np.all(np.isfinite(rep_nb.quantile))

    X_tw = pd.DataFrame({"x": np.zeros(20)})
    y_tw = np.tile([0.75, 1.25], 10)
    m_tw = SuperGLM(
        family=Tweedie(p=1.5),
        link="log",
        selection_penalty=0.0,
        weight_semantics="frequency",
        features={},
    ).fit(X_tw, y_tw)
    X_tw_ho = pd.DataFrame({"x": [0.0, 0.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows_tw = glm_residual_rows(
            m_tw, X_tw_ho, np.array([1.0, 1.0]), sample_weight=np.array([0.5, 1e18])
        )
        rep_tw = glm_null_replicates(
            m_tw, X_tw_ho, rows_tw, n_draws=19, seed=42, parameter_uncertainty=parameter_uncertainty
        )
    assert np.all(np.isfinite(rep_tw.totals))
    assert np.all(np.isfinite(rep_tw.quantile))
    assert float(np.median(rep_tw.totals[:, 1])) == pytest.approx(1e18, rel=0.2)


def test_scaled_log_link_continuous_lower_floor_and_bernoulli_log1p_accuracy() -> None:
    """Round 6 P1 #1 & P2 #5: Overridden ``LogLink`` floors continuously at ``1e-15`` and Bernoulli uses ``log1p``."""

    class ScaledLogLink(LogLink):
        def link(self, mu):
            return 0.5 * np.log(mu)

        def inverse(self, eta):
            return np.exp(2.0 * eta)

        def deriv(self, mu):
            return 0.5 / mu

        def deriv_inverse(self, eta):
            return 2.0 * np.exp(2.0 * eta)

        def deriv2_inverse(self, eta):
            return 4.0 * np.exp(2.0 * eta)

    X = pd.DataFrame({"x": [0.0, 0.0]})
    y = np.array([1.0, 0.0])
    model = SuperGLM(
        family="binomial",
        link=ScaledLogLink(),
        selection_penalty=0.0,
        weight_semantics="frequency",
        features={},
    ).fit(X, y)
    # P1 #1: monotone predictions across the 1e-15 lower floor (no jump back up to 1e-7).
    pred = model.predict(X, offset=np.array([-16.0, -17.0]))
    assert pred[0] > pred[1]
    assert pred[1] == pytest.approx(1e-15, rel=1e-12)

    # P1 #1: fit and null deviance remain consistent with a heavily weighted row below 1e-15.
    X3 = pd.DataFrame({"x": [0.0, 0.0, 0.0]})
    y3 = np.array([1.0, 0.0, 0.0])
    w3 = np.array([1.0, 1.0, 1e9])
    off3 = np.array([0.0, 0.0, -17.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m3 = SuperGLM(
            family="binomial", link=ScaledLogLink(), selection_penalty=0.0, features={}
        ).fit(X3, y3, sample_weight=w3, offset=off3)
    assert float(m3._fit_stats.null_deviance) == pytest.approx(m3.result.deviance, rel=1e-5)
    assert abs(float(m3._fit_stats.explained_deviance)) < 1e-5

    # P2 #5: Bernoulli deviance and log-likelihood use log1p(-mu) without cancellation.
    met = model.metrics(
        pd.DataFrame({"x": [0.0]}),
        np.array([0.0]),
        sample_weight=np.array([1e15]),
        offset=np.array([0.5 * math.log(2.1e-15)]),
    )
    assert met.deviance == pytest.approx(2.1, rel=1e-8)
    assert -2.0 * met.log_likelihood == pytest.approx(2.1, rel=1e-8)


def test_domain_restricted_null_model_is_invariant_to_constant_offset() -> None:
    """Round 6 P2 #2: Constant offset shifts and no-offset produce the same domain-restricted null deviance."""
    link = LogLink()
    link.eta_domain = (-0.5, 0.5)  # type: ignore[attr-defined]
    X = pd.DataFrame({"x": np.zeros(6)})
    y = np.tile([3.0, 1.0], 3)
    null_devs: list[float] = []
    for off in (None, np.full(6, 0.01), np.full(6, 0.125)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(family="poisson", link=link, selection_penalty=0.0, features={}).fit(
                X, y, offset=off
            )
        null_devs.append(float(model._fit_stats.null_deviance))
        assert abs(float(model._fit_stats.explained_deviance)) < 1e-4
    assert null_devs[0] == pytest.approx(3.559676, rel=1e-4)
    assert null_devs[0] == pytest.approx(null_devs[1], rel=1e-5)
    assert null_devs[1] == pytest.approx(null_devs[2], rel=1e-5)


def test_glm_null_replicates_poisson_9e18_and_1e25_unbiased() -> None:
    """Round 6 P2 #3: Poisson rates at 9e18 and 1e25 are simulated without truncation or crash."""
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X = pd.DataFrame({"x": np.zeros(10)})
    y = np.ones(10)
    model = SuperGLM(family="poisson", link="log", selection_penalty=0.0, features={}).fit(X, y)
    X_ho = pd.DataFrame({"x": [0.0]})
    for weight, expected in ((9e12, 9e18), (1e19, 1e25)):
        rows = glm_residual_rows(
            model,
            X_ho,
            np.array([1e6]),
            sample_weight=np.array([weight]),
            offset=np.array([math.log(1e6)]),
        )
        rep = glm_null_replicates(
            model, X_ho, rows, n_draws=39, seed=42, parameter_uncertainty=False
        )
        assert float(np.median(rep.totals[:, 0])) == pytest.approx(expected, rel=1e-4)


def test_glm_null_replicates_single_row_negative_binomial_holdout() -> None:
    """Round 6: Single-row NegativeBinomial holdout does not raise on scalar ``nbinom.rvs``."""
    from superglm.distributions import NegativeBinomial
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X = pd.DataFrame({"x": np.zeros(10)})
    y = np.ones(10)
    model = SuperGLM(
        family=NegativeBinomial(theta=1e-6), link="log", selection_penalty=0.0, features={}
    ).fit(X, y)
    X_ho = pd.DataFrame({"x": [0.0]})
    rows = glm_residual_rows(model, X_ho, np.array([1.0]))
    rep = glm_null_replicates(model, X_ho, rows, n_draws=19, seed=42)
    assert np.all(np.isfinite(rep.totals))
    assert np.all(np.isfinite(rep.quantile))


@pytest.mark.pins_behaviour
def test_glm_null_replicates_negative_binomial_per_row_unbiased_at_9e18_and_1e17() -> None:
    """Round 6 P2 #4: Pins that valid high-rate NegativeBinomial rows keep unbiased per-row medians."""
    from superglm.distributions import NegativeBinomial
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X = pd.DataFrame({"x": np.zeros(10)})
    y = np.ones(10)
    model = SuperGLM(
        family=NegativeBinomial(theta=1e-6), link="log", selection_penalty=0.0, features={}
    ).fit(X, y)
    X_ho = pd.DataFrame({"x": [0.0, 0.0]})
    rows = glm_residual_rows(
        model,
        X_ho,
        np.array([1e7, 1e7]),
        sample_weight=np.array([9e11, 1e10]),
        offset=np.log(np.array([1e7, 1e7])),
    )
    rep = glm_null_replicates(model, X_ho, rows, n_draws=99, seed=42, parameter_uncertainty=False)
    assert float(np.median(rep.totals[:, 0])) == pytest.approx(9e18, rel=0.05)
    assert float(np.median(rep.totals[:, 1])) == pytest.approx(1e17, rel=0.05)


def test_domain_rejection_step_halving_vetoes_false_convergence() -> None:
    """Round 7 P1 #1: Domain-rejection step halving cannot trip a silent change-based convergence stop."""
    from superglm.diagnostics.convergence import ConvergenceWarning

    X = pd.DataFrame({"x": np.repeat([-1.0, 1.0], 3)})
    y = np.repeat([1.0, -0.5], 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = SuperGLM(
            family="gaussian",
            link=PowerLink(0.5),
            features={"x": Numeric()},
            selection_penalty=0.0,
        ).fit(X, y, record_diagnostics=True)
    raw_eta = model._predict_eta_raw_exact(X)
    assert np.all(raw_eta > 0.0)
    assert not model.result.converged
    assert model.result.termination_reason == "step_rejected"
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)


def test_bounded_null_optimization_preserves_constant_offset_invariance() -> None:
    """Round 7 P2 #2: Bounded null optimization compares the weighted-mean start and stays offset-invariant."""
    X = pd.DataFrame(index=range(2))
    y = np.array([1.0, 0.0])

    w_a = np.array([1.0, 59.0])
    off_a = np.array([1.0, 1.0])
    m_a = SuperGLM(
        family="binomial",
        link=PowerLink(6),
        features={},
        selection_penalty=0.0,
        weight_semantics="frequency",
    ).fit(X, y, sample_weight=w_a, offset=off_a)
    met_a = m_a.metrics(X, y, sample_weight=w_a, offset=off_a)
    assert float(met_a.null_deviance) == pytest.approx(float(met_a.deviance), rel=1e-6)
    assert abs(float(met_a.explained_deviance)) < 1e-6

    link_b = LogitLink()
    link_b.eta_domain = (-1.0, 50.0)  # type: ignore[attr-defined]
    w_b = np.array([1.0, 1.0])
    off_b = np.array([0.125, 0.125])
    m_b = SuperGLM(
        family="binomial",
        link=link_b,
        features={},
        selection_penalty=0.0,
        weight_semantics="frequency",
    ).fit(X, y, sample_weight=w_b, offset=off_b)
    met_b = m_b.metrics(X, y, sample_weight=w_b, offset=off_b)
    assert float(met_b.null_deviance) == pytest.approx(float(met_b.deviance), rel=1e-6)
    assert abs(float(met_b.explained_deviance)) < 1e-6

    # When the unconstrained weighted mean violates eta_domain, null_deviance enforces the domain.
    link_c = LogitLink()
    link_c.eta_domain = (-1.0, 5.0)  # type: ignore[attr-defined]
    w_c = np.array([1.0, 99.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_c = SuperGLM(
            family="binomial",
            link=link_c,
            features={},
            selection_penalty=0.0,
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=w_c, offset=off_b)
        met_c = m_c.metrics(X, y, sample_weight=w_c, offset=off_b)
    assert float(met_c.null_deviance) > 50.0
    assert abs(float(met_c.explained_deviance)) < 1e-4


def test_declaring_eta_domain_preserves_binomial_tail_rows() -> None:
    """Round 7 P2 #3: Setting ``eta_domain`` on shipped binomial tail links keeps exact tail evaluation."""
    X_fit = pd.DataFrame(index=range(2))
    y_fit = np.array([1.0, 0.0])
    X_one = pd.DataFrame(index=range(1))

    for cls in (LogitLink, ProbitLink, CloglogLink):
        for dom in ((-50.0, 50.0), None):
            link = cls()
            link.eta_domain = dom  # type: ignore[attr-defined]
            assert pair_of(Binomial(), link).tail_rows
            model = SuperGLM(family="binomial", link=link, features={}, selection_penalty=0.0).fit(
                X_fit, y_fit
            )
            pred = model.predict(X_one, offset=np.array([-20.0]))
            met = model.metrics(X_one, np.array([1.0]), offset=np.array([-20.0]))
            assert 0.0 < float(pred[0]) < 1e-8
            assert float(met.deviance) > 39.0
            if dom is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pred_out = model.predict(X_one, offset=np.array([-60.0]))
                assert np.isnan(pred_out[0])


def test_glm_null_replicates_nb_skewed_tail_stays_nonnegative_and_finite() -> None:
    """Round 7 P2 #4: Extreme skewed NegativeBinomial Gamma-Poisson draws never wrap int64 negative."""
    from superglm.distributions import NegativeBinomial
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X_fit = pd.DataFrame(index=range(10))
    y_fit = np.ones(10)
    model = SuperGLM(family=NegativeBinomial(theta=1e-6), features={}, selection_penalty=0.0).fit(
        X_fit, y_fit
    )
    X_ho = pd.DataFrame(index=range(1))
    rows = glm_residual_rows(
        model,
        X_ho,
        np.array([1.0]),
        sample_weight=np.array([1e4]),
        offset=np.log(np.array([9e12])),
    )
    rep = glm_null_replicates(model, X_ho, rows, n_draws=1, seed=436, parameter_uncertainty=False)
    assert np.all(np.isfinite(rep.totals))
    assert np.all(rep.totals >= 0.0)


def test_glm_null_replicates_nb_large_theta_small_mu_does_not_collapse_to_zero() -> None:
    """Round 7 P2 #5: Large-theta / small-mu NegativeBinomial draws keep exact positive Poisson-limit mass."""
    from superglm.distributions import NegativeBinomial
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X_fit = pd.DataFrame(index=range(10))
    y_fit = np.ones(10)
    model = SuperGLM(family=NegativeBinomial(theta=1e6), features={}, selection_penalty=0.0).fit(
        X_fit, y_fit
    )
    X_ho = pd.DataFrame(index=range(1))
    rows = glm_residual_rows(
        model,
        X_ho,
        np.array([1e-11]),
        sample_weight=np.array([1e13]),
        offset=np.log(np.array([1e-11])),
    )
    rep = glm_null_replicates(model, X_ho, rows, n_draws=39, seed=42, parameter_uncertainty=False)
    assert np.all(rep.totals > 0.0)
    assert float(np.median(rep.totals[:, 0])) == pytest.approx(100.0, rel=0.15)


def test_overridden_log_link_clip_warnings_report_1e15_lower_floor() -> None:
    """Round 7 P3 #6: Prediction and fit clipping warnings report ``1e-15`` for overridden ``LogLink`` subclasses."""
    from superglm.diagnostics.convergence import ConvergenceWarning
    from superglm.model.base import CappedPredictionWarning

    class Expm1LogLink(LogLink):
        def link(self, mu):
            return np.log1p(mu)

        def inverse(self, eta):
            return np.expm1(eta)

        def deriv(self, mu):
            return 1.0 / (1.0 + mu)

        def deriv_inverse(self, eta):
            return np.exp(eta)

    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([1.0, 0.0])
    m_pred = SuperGLM(
        family="binomial", link=Expm1LogLink(), features={}, selection_penalty=0.0
    ).fit(X2, y2)
    with warnings.catch_warnings(record=True) as w_pred:
        warnings.simplefilter("always")
        pred = m_pred.predict(pd.DataFrame(index=range(1)), offset=np.array([-1.0]))
    assert pred[0] == pytest.approx(1e-15, rel=1e-12)
    cap_msgs = [str(w.message) for w in w_pred if issubclass(w.category, CappedPredictionWarning)]
    assert cap_msgs and "[1e-15," in cap_msgs[0] and "[1e-07," not in cap_msgs[0]

    class ScaledLogLink(LogLink):
        def link(self, mu):
            return 0.5 * np.log(mu)

        def inverse(self, eta):
            return np.exp(2.0 * eta)

        def deriv(self, mu):
            return 0.5 / mu

        def deriv_inverse(self, eta):
            return 2.0 * np.exp(2.0 * eta)

    with warnings.catch_warnings(record=True) as w_fit:
        warnings.simplefilter("always")
        m_fit = SuperGLM(
            family="binomial", link=ScaledLogLink(), features={}, selection_penalty=0.0
        ).fit(
            pd.DataFrame(index=range(3)),
            np.array([1.0, 0.0, 1.0]),
            offset=np.array([0.0, 0.0, -25.0]),
        )
    assert not m_fit.result.converged
    assert m_fit.result.termination_reason == "clip_held"
    conv_msgs = [str(w.message) for w in w_fit if issubclass(w.category, ConvergenceWarning)]
    assert conv_msgs and "1e-15" in conv_msgs[0] and "below 1e-7" not in conv_msgs[0]


def test_nonfinite_domain_rejection_vetoes_false_convergence_for_raw_power_and_eta_domain() -> None:
    """Round 8 P1 #1: Nonfinite/domain-rejected trial halving vetoes premature convergence stops."""
    from superglm.diagnostics.convergence import ConvergenceWarning

    class RawPower(PowerLink):
        def clip_eta(self, eta):
            return eta

    X = pd.DataFrame({"x": np.repeat([-1.0, 1.0], 3)})
    y_power = np.repeat([1.0, -0.5], 3)
    with warnings.catch_warnings(record=True) as w_a:
        warnings.simplefilter("always")
        m_a = SuperGLM(
            family="gaussian",
            link=RawPower(0.5),
            features={"x": Numeric()},
            selection_penalty=0.0,
        ).fit(X, y_power, record_diagnostics=True)
    assert np.all(m_a._predict_eta_raw_exact(X) > 0.0)
    assert not m_a.result.converged
    assert any(issubclass(w.category, ConvergenceWarning) for w in w_a)

    link_p = LogLink()
    link_p.eta_domain = (-0.5, 0.5)  # type: ignore[attr-defined]
    y_pois = np.repeat([1.0, 2.0], 3)
    with warnings.catch_warnings(record=True) as w_b:
        warnings.simplefilter("always")
        m_b = SuperGLM(
            family="poisson",
            link=link_p,
            features={"x": Numeric()},
            selection_penalty=0.0,
        ).fit(X, y_pois, record_diagnostics=True)
    raw_eta_b = m_b._predict_eta_raw_exact(X)
    assert np.all((raw_eta_b > -0.5) & (raw_eta_b < 0.5))
    assert not m_b.result.converged
    assert any(issubclass(w.category, ConvergenceWarning) for w in w_b)


def test_eta_domain_checked_against_unclipped_eta_for_deep_tail_links() -> None:
    """Round 8 P2 #2: ``declared_eta_domain`` is checked against ``eta_unclipped``, not ``clip_eta(eta)``."""
    X = pd.DataFrame(index=range(2))
    y = np.array([1.0, 0.0])
    w = np.array([1.0, 1e10])

    for cls in (LogitLink, CloglogLink):
        link = cls()
        link.eta_domain = (-30.0, -20.0)  # type: ignore[attr-defined]
        model = SuperGLM(
            family="binomial",
            link=link,
            features={},
            selection_penalty=0.0,
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=w)
        assert model.result.converged
        assert float(model._predict_eta_raw_exact(X)[0]) == pytest.approx(-23.02585, abs=1e-4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred_out = model.predict(pd.DataFrame(index=range(1)), offset=np.array([-50.0]))
        assert np.isnan(pred_out[0])


def test_restricted_tail_rows_null_model_uses_exact_tail_deviance() -> None:
    """Round 8 P2 #3: Domain-restricted ``tail_rows`` null models evaluate exact tail deviance."""
    link = LogitLink()
    link.eta_domain = (-50.0, 1.0)  # type: ignore[attr-defined]
    X = pd.DataFrame(index=range(2))
    y = np.array([1.0, 0.0])
    model = SuperGLM(family="binomial", link=link, features={}, selection_penalty=0.0).fit(X, y)
    met = model.metrics(X, y, offset=np.array([-20.0, 0.0]))
    assert float(met.null_deviance) == pytest.approx(40.62652339, rel=1e-6)


def test_no_offset_null_shortcut_respects_stabilization_and_mean_space() -> None:
    """Round 8 P2 #4: No-offset null shortcut checks ``clip_eta`` stabilization and link round-trip."""
    X = pd.DataFrame(index=range(2))
    y_bin = np.array([1.0, 0.0])
    w_bin = np.array([1.0, 199.0])
    m_bin = SuperGLM(
        family="binomial",
        link=PowerLink(6),
        features={},
        selection_penalty=0.0,
        weight_semantics="frequency",
    ).fit(X, y_bin)
    null_none = float(m_bin.metrics(X, y_bin, sample_weight=w_bin).null_deviance)
    null_eps = float(
        m_bin.metrics(X, y_bin, sample_weight=w_bin, offset=np.array([1e-18, 1e-18])).null_deviance
    )
    assert null_none == pytest.approx(13.21037404, rel=1e-6)
    assert null_none == pytest.approx(null_eps, rel=1e-8)

    m_gaus = SuperGLM(family="gaussian", link=PowerLink(2), features={}, selection_penalty=0.0).fit(
        X, np.array([1.0, 2.0])
    )
    met_gaus = m_gaus.metrics(X, np.array([-1.0, -2.0]))
    assert np.all(met_gaus._null_mu > 0.0)
    assert float(met_gaus.null_deviance) == pytest.approx(5.0, abs=1e-2)


def test_nb_pit_cdf_uses_poisson_limit_when_p_approaches_one() -> None:
    """Round 8 P2 #5: NegativeBinomial PIT/CDF avoids ``p -> 1`` cancellation via the Poisson limit."""
    from scipy.stats import poisson

    from superglm.distributions import NegativeBinomial
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    X_fit = pd.DataFrame(index=range(10))
    y_fit = np.ones(10)
    model = SuperGLM(family=NegativeBinomial(theta=1e6), features={}, selection_penalty=0.0).fit(
        X_fit, y_fit
    )
    X_ho = pd.DataFrame(index=range(1))
    rows = glm_residual_rows(
        model,
        X_ho,
        np.array([1e-10]),
        sample_weight=np.array([1e12]),
        offset=np.log(np.array([1e-10])),
    )
    rep = glm_null_replicates(model, X_ho, rows, n_draws=39, seed=42, parameter_uncertainty=False)
    lo = poisson.cdf(rep.totals[:, 0] - 1.0, 100.0)
    hi = poisson.cdf(rep.totals[:, 0], 100.0)
    assert np.all((rep.pit[:, 0] >= lo - 1e-12) & (rep.pit[:, 0] <= hi + 1e-12))


def test_outside_mean_range_does_not_call_inverse_outside_eta_domain() -> None:
    """Round 8 P2 #6: ``outside_mean_range`` masks ``eta_domain`` before calling custom ``link.inverse``."""

    class GuardedExpm1(LogLink):
        eta_domain = (-2.0, 2.0)

        def link(self, mu):
            return np.log1p(mu)

        def inverse(self, eta):
            arr = np.asarray(eta, dtype=np.float64)
            if np.any(np.abs(arr) >= 2.0):
                raise AssertionError(f"inverse called outside (-2, 2): {arr}")
            return np.expm1(arr)

        def deriv(self, mu):
            return 1.0 / (1.0 + mu)

        def deriv_inverse(self, eta):
            return np.exp(eta)

    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([1.0, 0.0])
    model = SuperGLM(
        family="binomial", link=GuardedExpm1(), features={}, selection_penalty=0.0
    ).fit(X2, y2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = model.predict(X2, offset=np.array([-1.0, 3.0]))
        met = model.metrics(
            X2, y2, sample_weight=np.array([1.0, 0.0]), offset=np.array([-1.0, 3.0])
        )
    assert pred[0] == pytest.approx(1e-15, rel=1e-12)
    assert np.isnan(pred[1])
    assert np.isfinite(met.deviance)


def test_null_bracket_relative_step_handles_large_power_link_predictor() -> None:
    """Round 9 P1 #1: Relative step in ``_null_bracket`` prevents ``ZeroDivisionError`` on ``PowerLink(8)``."""
    X = pd.DataFrame(index=range(2))
    y = np.array([100.0, 200.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="gaussian", link=PowerLink(8), features={}, selection_penalty=0.0
        ).fit(X, y)
        met = model.metrics(X, y)
    assert float(met.null_deviance) == pytest.approx(float(met.deviance), rel=1e-8)
    assert abs(float(met.explained_deviance)) < 1e-8


def test_power_link_null_model_includes_lower_clip_endpoint_on_negative_gaussian_y() -> None:
    """Round 9 P2 #2: Null candidate grid includes ``clip_eta`` endpoints so negative Gaussian ``PowerLink(6)`` avoids upper plateau."""
    X = pd.DataFrame(index=range(2))
    y = np.array([-100.0, -200.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="gaussian", link=PowerLink(6), features={}, selection_penalty=0.0
        ).fit(X, y)
        met = model.metrics(X, y)
    assert float(met.null_deviance) == pytest.approx(50006.0002, rel=1e-6)
    assert abs(float(met.explained_deviance)) < 1e-6


def test_no_offset_null_shortcut_checks_domain_before_calling_inverse() -> None:
    """Round 9 P2 #3: No-offset null shortcut checks ``predictor_violation`` before calling custom ``link.inverse``."""

    class GuardedId(IdentityLink):
        eta_domain = (0.0, 1.0)

        def inverse(self, eta):
            arr = np.asarray(eta, dtype=np.float64)
            if np.any((arr <= 0.0) | (arr >= 1.0)):
                raise AssertionError(f"inverse called outside (0, 1): {arr}")
            return arr

    X = pd.DataFrame(index=range(2))
    y = np.array([1.0, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="gaussian", link=GuardedId(), features={}, selection_penalty=0.0
        ).fit(X, y)
        met = model.metrics(X, y)
    assert float(met.null_deviance) == pytest.approx(1.0, rel=1e-5)


def test_custom_logit_subclass_with_deep_eta_domain_never_invokes_inverse_out_of_domain() -> None:
    """Round 9 P2 #4: Stabilization never pushes an in-domain custom link outside ``declared_eta_domain``."""

    class GuardedLogit(LogitLink):
        eta_domain = (-30.0, -20.0)

        def inverse(self, eta):
            arr = np.asarray(eta, dtype=np.float64)
            if np.any((arr <= -30.0) | (arr >= -20.0)):
                raise AssertionError(f"inverse called outside (-30, -20): {arr}")
            return super().inverse(arr)

    class ShiftedGuardedLogit(LogitLink):
        eta_domain = (-30.0, -20.0)

        def link(self, mu):
            return super().link(mu) - 25.0

        def inverse(self, eta):
            arr = np.asarray(eta, dtype=np.float64)
            if np.any((arr <= -30.0) | (arr >= -20.0)):
                raise AssertionError(f"inverse called outside (-30, -20): {arr}")
            return super().inverse(arr + 25.0)

        def deriv(self, mu):
            return super().deriv(mu)

        def deriv_inverse(self, eta):
            arr = np.asarray(eta, dtype=np.float64)
            if np.any((arr <= -30.0) | (arr >= -20.0)):
                raise AssertionError(f"deriv_inverse called outside (-30, -20): {arr}")
            return super().deriv_inverse(arr + 25.0)

    X = pd.DataFrame(index=range(2))
    y = np.array([1.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_deep = SuperGLM(
            family="binomial",
            link=GuardedLogit(),
            features={},
            selection_penalty=0.0,
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=np.array([1.0, 1e10]))
        p_deep = m_deep.predict(X)
    eta_deep = m_deep._predict_eta_raw_exact(X)
    assert np.all((eta_deep > -30.0) & (eta_deep < -20.0))
    assert np.all(np.isfinite(p_deep))

    m_shift = SuperGLM(
        family="binomial",
        link=ShiftedGuardedLogit(),
        features={},
        selection_penalty=0.0,
    ).fit(X, y)
    assert m_shift.result.converged
    assert float(m_shift._predict_eta_raw_exact(X)[0]) == pytest.approx(-25.0, abs=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_out = m_shift.predict(pd.DataFrame(index=range(1)), offset=np.array([-10.0]))
    assert np.isnan(p_out[0])


def test_tail_rows_null_state_ignores_zero_weight_extreme_offset_and_constant_shift() -> None:
    """Round 9 P2 #5 & #6: ``_null_state`` uses active-only shifted coordinates ``u = b + min(offset[w > 0])``."""
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([1.0, 0.0])

    lk5 = LogitLink()
    lk5.eta_domain = (-50.0, 1.0)  # type: ignore[attr-defined]
    m5 = SuperGLM(family="binomial", link=lk5, features={}, selection_penalty=0.0).fit(X2, y2)
    met5 = m5.metrics(
        pd.DataFrame(index=range(3)),
        np.array([0.0, 1.0, 0.0]),
        sample_weight=np.array([0.0, 1.0, 1.0]),
        offset=np.array([1e18, -20.0, 0.0]),
    )
    assert float(met5.null_deviance) == pytest.approx(40.62652339, rel=1e-6)

    lk6 = LogitLink()
    lk6.eta_domain = (-1.0, 5.0)  # type: ignore[attr-defined]
    w6 = np.array([1.0, 99.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m6_0 = SuperGLM(
            family="binomial",
            link=lk6,
            features={},
            selection_penalty=0.0,
            weight_semantics="frequency",
        ).fit(X2, y2, sample_weight=w6, offset=np.array([0.0, 0.0]))
        m6_12 = SuperGLM(
            family="binomial",
            link=lk6,
            features={},
            selection_penalty=0.0,
            weight_semantics="frequency",
        ).fit(X2, y2, sample_weight=w6, offset=np.array([1e12, 1e12]))
        d0 = float(
            m6_0.metrics(X2, y2, sample_weight=w6, offset=np.array([0.0, 0.0])).null_deviance
        )
        d12 = float(
            m6_12.metrics(X2, y2, sample_weight=w6, offset=np.array([1e12, 1e12])).null_deviance
        )
    assert d0 == pytest.approx(64.65233750, rel=1e-6)
    assert d12 == pytest.approx(64.65233750, rel=1e-6)


def test_nb_pit_cdf_uses_exact_beta_symmetry_across_moderate_and_small_mu_over_theta() -> None:
    """Round 9 P2 #7: Exact Beta-symmetry ``betaincc(k+1, n, q)`` preserves NB2 variance and avoids ``p -> 1`` loss."""
    from superglm.distributions import NegativeBinomial
    from superglm.inference.checks import glm_residual_rows

    X10 = pd.DataFrame(index=range(10))
    model = SuperGLM(family=NegativeBinomial(theta=1e6), features={}, selection_penalty=0.0).fit(
        X10, np.ones(10)
    )
    rows = glm_residual_rows(
        model,
        pd.DataFrame(index=range(2)),
        np.array([50035355.0, 110000000.0]) / 1e12,
        sample_weight=np.array([1e12, 1e12]),
        offset=np.log(np.array([5e-5, 1.1e-4])),
        seed=42,
    )
    assert 0.999999712330 <= float(rows.pit[0]) <= 0.999999712540
    assert 0.499987320783 <= float(rows.pit[1]) <= 0.500025358437


def test_power_link_null_endpoint_candidates_use_min_and_max_offset() -> None:
    """Round 10 P2 #1: Power-link null endpoint candidates subtract min/max offset so all active rows stay feasible."""
    X2 = pd.DataFrame(index=range(2))
    model = SuperGLM(family="gaussian", link=PowerLink(6), features={}, selection_penalty=0.0).fit(
        X2, np.array([1.0, 2.0])
    )
    y_eval = np.array([0.0001, 0.0002])
    d_a = float(model.metrics(X2, y_eval, offset=np.array([0.0, 0.001])).null_deviance)
    d_b = float(model.metrics(X2, y_eval, offset=np.array([0.001, 0.002])).null_deviance)
    assert d_a == pytest.approx(0.0999715589, rel=1e-6)
    assert d_b == pytest.approx(0.0999715589, rel=1e-6)


def test_stabilize_eta_preserves_in_domain_custom_link_across_metrics_offset_check_and_replicates() -> (
    None
):
    """Round 10 P2 #2 & #3: Domain-preserving ``stabilize_eta`` protects metrics, ``offset_check``, and replicates."""
    from superglm.inference.checks import glm_null_replicates, glm_residual_rows

    class ShiftedGuardedLogit(LogitLink):
        eta_domain = (-30.0, -20.0)

        def link(self, mu):
            return super().link(mu) - 25.0

        def inverse(self, eta):
            arr = np.asarray(eta, dtype=np.float64)
            if np.any((arr <= -30.0) | (arr >= -20.0)):
                raise AssertionError(f"inverse called outside (-30, -20): {arr}")
            return super().inverse(arr + 25.0)

        def deriv(self, mu):
            return super().deriv(mu)

        def deriv_inverse(self, eta):
            arr = np.asarray(eta, dtype=np.float64)
            if np.any((arr <= -30.0) | (arr >= -20.0)):
                raise AssertionError(f"deriv_inverse called outside (-30, -20): {arr}")
            return super().deriv_inverse(arr + 25.0)

    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([1.0, 0.0])
    off = np.array([-2.0, 2.0])
    m_off = SuperGLM(
        family="binomial", link=ShiftedGuardedLogit(), features={}, selection_penalty=0.0
    ).fit(X2, y2, offset=off)
    met = m_off.metrics(X2, y2, offset=off)
    assert np.allclose(met.eta, np.array([-27.0, -23.0]), atol=1e-4)
    assert np.all(np.isfinite(met.residuals("working")))
    oc = m_off.offset_check(X2, y2, offset=off)
    assert oc is not None

    m_plain = SuperGLM(
        family="binomial", link=ShiftedGuardedLogit(), features={}, selection_penalty=0.0
    ).fit(X2, y2)
    rows = glm_residual_rows(m_plain, X2, y2, offset=off)
    rep = glm_null_replicates(m_plain, X2, rows, n_draws=200, seed=42, parameter_uncertainty=False)
    means = rep.totals.mean(axis=0)
    assert float(means[0]) < 0.25
    assert float(means[1]) > 0.75


def test_tail_rows_null_state_solves_initial_root_in_shifted_coordinates() -> None:
    """Round 10 P2 #4: Initial ``_null_state`` likelihood root runs in shifted ``u`` coordinates for huge offsets."""
    lk = LogitLink()
    lk.eta_domain = (-1.0, 5.0)  # type: ignore[attr-defined]
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([1.0, 0.0])
    off = np.array([-1e16, -1e16])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
            X2, y2, offset=off
        )
        met = model.metrics(X2, y2, offset=off)
        pred_out = model.predict(pd.DataFrame(index=range(1)), offset=np.array([-1e16 + 10.0]))
    assert float(met.null_deviance) == pytest.approx(2.77258872224, rel=1e-6)
    assert abs(float(met.explained_deviance)) < 1e-6
    assert np.isnan(pred_out[0])


def test_nb_pit_falls_back_to_clt_normal_when_betaincc_returns_nan() -> None:
    """Round 10 P2 #5: Nonfinite ``betaincc`` at extreme ``n = w * theta`` falls back to continuous CLT normal."""
    from superglm.distributions import NegativeBinomial
    from superglm.inference.checks import glm_residual_rows

    X10 = pd.DataFrame(index=range(10))
    model = SuperGLM(family=NegativeBinomial(theta=1e12), features={}, selection_penalty=0.0).fit(
        X10, np.ones(10)
    )
    rows = glm_residual_rows(
        model,
        pd.DataFrame(index=range(1)),
        np.array([1.0]),
        sample_weight=np.array([8e15]),
        seed=42,
    )
    assert np.all(np.isfinite(rows.pit))
    assert np.all(np.isfinite(rows.quantile))
    assert float(rows.pit[0]) == pytest.approx(0.5, abs=1e-6)


@pytest.mark.pins_behaviour
def test_power_link_null_search_is_invariant_to_large_constant_offset() -> None:
    """Round 11 P2 #1: Pins that unbounded/power-link null search stays invariant to large constant offsets.

    Fails on Round 10 (``2b766a14d``) where domain-restricted null search worked in raw ``b``
    coordinates and cancelled ``(1e-12 - 20_000) + 20_000 == 0``; passes on ``origin/master``
    only because master had no ``PowerLink`` domain check and silently clamped ``0`` to ``1e-12``.
    """
    X2 = pd.DataFrame(index=range(2))
    model = SuperGLM(family="gaussian", link=PowerLink(6), features={}, selection_penalty=0.0).fit(
        X2, np.array([1.0, 2.0])
    )
    y_eval = np.array([0.0001, 0.0002])
    d_one = float(model.metrics(X2, y_eval, offset=np.array([1.0, 1.0])).null_deviance)
    d_big = float(model.metrics(X2, y_eval, offset=np.array([20_000.0, 20_000.0])).null_deviance)
    assert d_one == pytest.approx(0.00019405, rel=1e-6)
    assert d_big == pytest.approx(0.00019405, rel=1e-6)


def test_stabilize_eta_preserves_in_domain_instance_overridden_logit_link() -> None:
    """Round 11 P2 #2: ``stabilize_eta`` preserves in-domain predictors on instance-overridden shipped links."""
    base = LogitLink()
    link = LogitLink()
    link.eta_domain = (-30.0, -20.0)  # type: ignore[attr-defined]
    link.link = lambda mu: base.link(mu) - 25.0  # type: ignore[method-assign]

    def guarded_inv(eta):
        arr = np.asarray(eta, dtype=np.float64)
        if np.any((arr <= -30.0) | (arr >= -20.0)):
            raise AssertionError(f"inverse called outside (-30, -20): {arr}")
        return base.inverse(arr + 25.0)

    def guarded_dinv(eta):
        arr = np.asarray(eta, dtype=np.float64)
        if np.any((arr <= -30.0) | (arr >= -20.0)):
            raise AssertionError(f"deriv_inverse called outside (-30, -20): {arr}")
        return base.deriv_inverse(arr + 25.0)

    link.inverse = guarded_inv  # type: ignore[method-assign]
    link.deriv_inverse = guarded_dinv  # type: ignore[method-assign]

    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([1.0, 0.0])
    off = np.array([-2.0, 2.0])
    model = SuperGLM(family="binomial", link=link, features={}, selection_penalty=0.0).fit(
        X2, y2, offset=off
    )
    assert model.result.converged
    pred = model.predict(X2, offset=off)
    assert np.allclose(pred, np.array([0.11920292, 0.88079708]), rtol=1e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred_out = model.predict(pd.DataFrame(index=range(1)), offset=np.array([-10.0]))
    assert np.isnan(pred_out[0])


def test_tail_rows_null_state_centers_on_active_median_offset() -> None:
    """Round 11 P2 #3: ``_null_state`` centers offsets on the active median, avoiding outlier shift corruption."""
    lk = LogitLink()
    lk.eta_domain = (-np.inf, 5.0)  # type: ignore[attr-defined]
    X3 = pd.DataFrame(index=range(3))
    y3 = np.array([0.0, 1.0, 0.0])
    off3 = np.array([-1e16, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
            X3, y3, offset=off3
        )
        met = model.metrics(X3, y3, offset=off3)
        pred_out = model.predict(pd.DataFrame(index=range(1)), offset=np.array([10.0]))
    assert float(met.null_deviance) == pytest.approx(2.77258872224, rel=1e-8)
    assert np.isnan(pred_out[0])


def test_power_link_null_search_emits_no_invalid_warnings_under_errstate_raise() -> None:
    """Round 11 P3 #4: Shrinking non-finite bracket ends eliminates ``inf - inf`` warnings inside SciPy."""
    X2 = pd.DataFrame(index=range(2))
    model = SuperGLM(family="gaussian", link=PowerLink(6), features={}, selection_penalty=0.0).fit(
        X2, np.array([1.0, 2.0])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(invalid="raise"):
            null_dev = float(model.metrics(X2, np.array([0.0001, 0.0002])).null_deviance)
    assert null_dev == pytest.approx(0.00019405, rel=1e-6)


@pytest.mark.pins_behaviour
def test_power_link_null_search_retains_bisected_endpoints_and_lower_resolution() -> None:
    """Round 12 P2 #1: Pins that ``_null_brent`` keeps improved bisected points and lower ``PowerLink`` resolution.

    Fails on Round 11 (``ae8974fde``) where bisecting the non-finite ``PowerLink`` end
    discarded the better endpoint and lost resolution near ``u = 0.011**6``; passes on
    ``origin/master`` because master had no ``PowerLink`` domain rejection.
    """
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([0.011, 0.999])
    off2 = np.array([0.0, 1.0])
    model = SuperGLM(family="gaussian", link=PowerLink(6), features={}, selection_penalty=0.0).fit(
        X2, y2, offset=off2
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(invalid="raise"):
            met = model.metrics(X2, y2, offset=off2)
            null_dev = float(met.null_deviance)
    assert null_dev == pytest.approx(1.00000000059e-6, rel=1e-6)
    assert abs(float(met.explained_deviance)) < 0.05


def test_tail_rows_null_state_handles_extreme_bimodal_offsets_under_upper_cap() -> None:
    """Round 12 P2 #2: ``_null_state`` anchors one-sided upper-bounded links on max offset, not bimodal median."""
    X4 = pd.DataFrame(index=range(4))
    y4 = np.array([0.0, 0.0, 1.0, 0.0])
    off4 = np.array([-1e16, -1e16, 0.0, 0.0])
    for cap in (5.0, 0.5):
        lk = LogitLink()
        lk.eta_domain = (-np.inf, cap)  # type: ignore[attr-defined]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
                X4, y4, offset=off4
            )
            null_dev = float(model.metrics(X4, y4, offset=off4).null_deviance)
        assert null_dev == pytest.approx(4.0 * np.log(2.0), rel=1e-8)


def test_tail_rows_null_state_u_star_recovery_is_row_order_invariant() -> None:
    """Round 12 P2 #3: ``_null_state`` recovers ``u_star`` from the smallest ``|rel_offset|`` row."""
    lk = LogitLink()
    lk.eta_domain = (-np.inf, 0.5)  # type: ignore[attr-defined]
    X4 = pd.DataFrame(index=range(4))
    y_a = np.array([0.0, 1.0, 1.0, 0.0])
    o_a = np.array([-1e16, 0.0, 0.0, 0.0])
    y_b = np.array([1.0, 1.0, 0.0, 0.0])
    o_b = np.array([0.0, 0.0, 0.0, -1e16])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_a = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
            X4, y_a, offset=o_a
        )
        m_b = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
            X4, y_b, offset=o_b
        )
        d_a = float(m_a.metrics(X4, y_a, offset=o_a).null_deviance)
        d_b = float(m_b.metrics(X4, y_b, offset=o_b).null_deviance)
    assert d_a == pytest.approx(3.84446190508, rel=1e-8)
    assert d_b == pytest.approx(3.84446190508, rel=1e-8)
    assert d_a == pytest.approx(d_b, rel=1e-12)


def test_log_power_null_intercept_skips_instance_overridden_log_link() -> None:
    """Round 12 P2 #4: ``_log_power_null_intercept`` requires shipped link arithmetic, not ``type(link) is LogLink``."""
    lk = LogLink()
    lk.eta_domain = (-3.0, 3.0)  # type: ignore[attr-defined]
    lk.link = lambda mu: 0.5 * np.log(mu)  # type: ignore[method-assign]
    lk.inverse = lambda eta: np.exp(2.0 * eta)  # type: ignore[method-assign]
    lk.deriv = lambda mu: 0.5 / mu  # type: ignore[method-assign]
    lk.deriv_inverse = lambda eta: 2.0 * np.exp(2.0 * eta)  # type: ignore[method-assign]
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([1.0, 4.0])
    off2 = np.array([0.0, float(np.log(2.0))])
    model = SuperGLM(family="poisson", link=lk, features={}, selection_penalty=0.0).fit(
        X2, y2, offset=off2
    )
    null_dev = float(model.metrics(X2, y2, offset=off2).null_deviance)
    assert null_dev == pytest.approx(0.0, abs=1e-10)


def test_tail_rows_null_state_anchors_asymmetric_finite_domain_on_tight_bound() -> None:
    """Round 13 P2 #1: ``_null_state`` anchors asymmetric finite domains on the smaller-magnitude bound."""
    lk = LogitLink()
    lk.eta_domain = (-2e16, 0.5)  # type: ignore[attr-defined]
    X5 = pd.DataFrame(index=range(5))
    y5 = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
    off5 = np.array([-1e16, -1e16, -1e16, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
            X5, y5, offset=off5
        )
        null_dev = float(model.metrics(X5, y5, offset=off5).null_deviance)
    assert null_dev == pytest.approx(4.0 * np.log(2.0), rel=1e-8)


def test_tail_rows_null_state_brackets_monotone_score_at_extreme_offset() -> None:
    """Round 13 P2 #2: ``_null_state`` uses monotone active-offset score bracketing when expansion exhausts."""
    lk = LogitLink()
    lk.eta_domain = (-np.inf, 0.5)  # type: ignore[attr-defined]
    X4 = pd.DataFrame(index=range(4))
    y4 = np.array([0.0, 0.0, 1.0, 0.0])
    off4 = np.array([-1e20, -1e20, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
            X4, y4, offset=off4
        )
        null_dev = float(model.metrics(X4, y4, offset=off4).null_deviance)
    assert null_dev == pytest.approx(4.0 * np.log(2.0), rel=1e-8)


def test_bounded_power_link_null_search_does_not_collapse_tied_lower_candidates() -> None:
    """Round 13 P2 #3: Bounded ``PowerLink`` null search deduplicates candidates and refines off tied lower plateaus."""
    X4 = pd.DataFrame(index=range(4))
    y4 = np.array([1.0, 0.0, 1.0, 0.0])
    w4 = np.array([1.0, 59.0, 1.0, 3.0])
    off4 = np.array([0.0, 0.0, 0.25**6, 0.25**6])
    model = SuperGLM(
        family="binomial",
        link=PowerLink(6),
        features={},
        selection_penalty=0.0,
        weight_semantics="frequency",
    ).fit(X4, y4, sample_weight=w4, offset=off4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(invalid="raise"):
            met = model.metrics(X4, y4, sample_weight=w4, offset=off4)
            null_dev = float(met.null_deviance)
    assert null_dev == pytest.approx(14.67061024273, rel=1e-8)
    assert abs(float(met.explained_deviance)) < 1e-8


@pytest.mark.pins_behaviour
def test_nonconvex_power_link_null_search_refines_interior_basin_too() -> None:
    """Round 13 P2 #4: Pins that non-convex ``PowerLink`` null search refines interior minima too.

    Fails on Round 12 (``568234be6``) where the lower geometric ladder selected the clipping
    plateau (``16.5649``) and skipped the better interior minimum (``16.48828``); passes on
    ``origin/master`` because master had no lower ``PowerLink`` ladder.
    """
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([0.0, 6.07])
    off2 = np.array([0.0, 8.0])
    model = SuperGLM(family="gaussian", link=PowerLink(3), features={}, selection_penalty=0.0).fit(
        X2, y2, offset=off2
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(invalid="raise"):
            met = model.metrics(X2, y2, offset=off2)
            null_dev = float(met.null_deviance)
    assert null_dev == pytest.approx(16.48828196, rel=1e-6)
    assert abs(float(met.explained_deviance)) < 1e-4


@pytest.mark.pins_behaviour
def test_bounded_null_search_margin_scales_by_endpoint_not_domain_width() -> None:
    """Round 14 P2 #1: Pins that bounded null-search open margins scale by ``abs(endpoint)``, not width.

    Fails on Round 13 (``931bb134b``) where ``margin = 1e-12 * width = 1.0`` on ``(0, 1e12)``
    discarded the interior optimum ``0.15``; passes on ``origin/master`` because master had no
    bounded-domain null search.
    """
    lk = IdentityLink()
    lk.eta_domain = (0.0, 1e12)  # type: ignore[attr-defined]
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([0.1, 0.2])
    off2 = np.array([1.0, 1.0])
    model = SuperGLM(family="gaussian", link=lk, features={}, selection_penalty=0.0).fit(
        X2, y2, offset=off2
    )
    met = model.metrics(X2, y2, offset=off2)
    assert float(met.null_deviance) == pytest.approx(0.005, rel=1e-10)
    assert float(met.explained_deviance) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.pins_behaviour
def test_power_link_null_search_full_log_ladder_reaches_large_interior_minimum() -> None:
    """Round 14 P2 #2: Pins that ``PowerLink`` null search spans ``10**-12 .. 10**+12`` for large interior minima.

    Fails on Round 13 (``931bb134b``) where the lower ladder stopped at ``1.0`` and skipped the
    interior minimum at ``221,280.60``; passes on ``origin/master`` because master had no lower
    ``PowerLink`` ladder.
    """
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([0.0, 151.75])
    off2 = np.array([0.0, 125_000.0])
    model = SuperGLM(family="gaussian", link=PowerLink(3), features={}, selection_penalty=0.0).fit(
        X2, y2, offset=off2
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(invalid="raise"):
            met = model.metrics(X2, y2, offset=off2)
            null_dev = float(met.null_deviance)
    assert null_dev == pytest.approx(10305.17622689, rel=1e-6)
    assert abs(float(met.explained_deviance)) < 1e-4


def test_tail_rows_null_state_anchors_on_order_statistic_when_neither_bound_is_tight() -> None:
    """Round 14 P2 #3: Wide finite domains anchor on the order statistic instead of an untight bound."""
    lk = LogitLink()
    lk.eta_domain = (-2e16, 1.5e16)  # type: ignore[attr-defined]
    X4 = pd.DataFrame(index=range(4))
    y4 = np.array([1.0, 0.0, 0.0, 1.0])
    off4 = np.array([0.0, 0.0, 0.0, 1e16])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
            X4, y4, offset=off4
        )
        null_dev = float(model.metrics(X4, y4, offset=off4).null_deviance)
    expected = float(-2.0 * (np.log(1.0 / 3.0) + 2.0 * np.log(2.0 / 3.0)))
    assert null_dev == pytest.approx(expected, rel=1e-8)


def test_tail_rows_null_state_handles_huge_negative_domain_without_brentq_exhaustion() -> None:
    """Round 14 P2 #4: Geometric anchors and bracket shrinking prevent ``brentq`` exhaustion on huge domains."""
    lk = LogitLink()
    lk.eta_domain = (-1e100, 0.5)  # type: ignore[attr-defined]
    X6 = pd.DataFrame(index=range(6))
    y6 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    off6 = np.array([-1e20, -1e20, -1e20, 0.0, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
            X6, y6, offset=off6
        )
        null_dev = float(model.metrics(X6, y6, offset=off6).null_deviance)
    expected = float(-2.0 * (np.log(1.0 / 3.0) + 2.0 * np.log(2.0 / 3.0)))
    assert null_dev == pytest.approx(expected, rel=1e-8)


@pytest.mark.pins_behaviour
def test_gaussian_power_link_tiny_zero_mean_response_does_not_stop_prematurely() -> None:
    """Round 15 P1: Pins that tiny zero-mean Gaussian ``PowerLink`` fits do not stop prematurely.

    Fails on Round 14 (``b1c4f1425``) where ``interior_start_intercept`` jumped to ``eta = 1.0``
    and ``_irls_objective_scale`` returned ``1.0`` so IRLS stopped at ``expl = -3725``; passes on
    ``origin/master`` because master had no ``PowerLink`` domain enforcement.
    """
    X2 = pd.DataFrame(index=range(2))
    for scale in (1e-6, 1e-12, 1.0):
        y2 = np.array([-scale, scale], dtype=np.float64)
        model = SuperGLM(
            family="gaussian", link=PowerLink(0.5), features={}, selection_penalty=0.0
        ).fit(X2, y2)
        met = model.metrics(X2, y2)
        assert model.result.converged
        assert float(model.result.deviance) == pytest.approx(float(met.null_deviance), rel=1e-6)
        assert abs(float(met.explained_deviance)) < 1e-5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_zero = SuperGLM(
            family="gaussian", link=PowerLink(0.5), features={}, selection_penalty=0.0
        ).fit(X2, np.array([0.0, 0.0]))
        met_zero = m_zero.metrics(X2, np.array([0.0, 0.0]))
    assert float(m_zero.result.deviance) == pytest.approx(float(met_zero.null_deviance), rel=1e-6)


def test_tail_rows_null_state_reanchors_balanced_bimodal_offsets_both_ways() -> None:
    """Round 15 P2 #1: ``_null_state`` re-anchors onto the active non-saturated offset cluster."""
    lk = LogitLink()
    lk.eta_domain = (-1.5e16, 2e16)  # type: ignore[attr-defined]
    X6 = pd.DataFrame(index=range(6))
    off6 = np.array([0.0, 0.0, 0.0, 1e16, 1e16, 1e16])
    expected = float(-2.0 * (np.log(1.0 / 3.0) + 2.0 * np.log(2.0 / 3.0)))
    for y6 in (
        np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
                X6, y6, offset=off6
            )
            null_dev = float(model.metrics(X6, y6, offset=off6).null_deviance)
        assert null_dev == pytest.approx(expected, rel=1e-8)


@pytest.mark.pins_behaviour
def test_power_link_null_search_denser_ladder_finds_interior_valley_at_b_four() -> None:
    """Round 15 P2 #2: Pins that denser ``PowerLink`` ladder + multi-basin search find ``b = 4``.

    Fails on Round 14 (``b1c4f1425``) where the coarse ``10**k`` ladder jumped ``1 -> 10`` and
    returned ``160997`` instead of ``160325``; passes on ``origin/master`` because master had no
    ``PowerLink`` lower ladder.
    """
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([401.0, 86.0])
    off2 = np.array([0.0, 10.0])
    model = SuperGLM(
        family="gaussian", link=PowerLink(0.5), features={}, selection_penalty=0.0
    ).fit(X2, y2, offset=off2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(invalid="raise"):
            null_dev = float(model.metrics(X2, y2, offset=off2).null_deviance)
    assert null_dev == pytest.approx(160325.0, rel=1e-8)


def test_bounded_null_search_includes_nextafter_endpoints_on_large_domains() -> None:
    """Round 15 P2 #3: Bounded null search probes ``nextafter`` endpoints so large domains do not lose 1.0."""
    lk = IdentityLink()
    lk.eta_domain = (1e12, 2e12)  # type: ignore[attr-defined]
    X2 = pd.DataFrame(index=range(2))
    model = SuperGLM(family="gaussian", link=lk, features={}, selection_penalty=0.0).fit(
        X2, np.array([1.5e12, 1.5e12])
    )
    null_dev = float(model.metrics(X2, np.array([1e12 - 1.0, 1e12 - 1.0])).null_deviance)
    assert null_dev == pytest.approx(2.00048831105, rel=1e-8)


def test_gaussian_power_link_rms_init_converges_scale_equivariantly_with_features() -> None:
    """Round 16 P1: ``interior_start_intercept`` seeds ``mu_init = rms_y`` without the ``1e-10`` cap."""
    X3 = pd.DataFrame({"x": [-1.0, 0.0, 1.0]})
    for scale in (1.0, 1e-6, 1e6):
        y3 = np.array([1.0, 1.0, -2.0]) * scale
        model = SuperGLM(
            family="gaussian",
            link=PowerLink(0.5),
            features={"x": Numeric()},
            selection_penalty=0.0,
        ).fit(X3, y3)
        assert model.result.converged
        assert float(model.result.deviance) / (scale**2) == pytest.approx(4.49259, rel=1e-4)


def test_tail_rows_null_state_unconditionally_adopts_feasible_reanchored_solution() -> None:
    """Round 16 P2 #1: ``_null_state`` adopts a feasible re-anchored shift over a precision-corrupted initial shift."""
    lk = LogitLink()
    lk.eta_domain = (-1.5e16, 2e16)  # type: ignore[attr-defined]
    X6 = pd.DataFrame(index=range(6))
    y6 = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    off6 = np.array([0.0, 1.0, 1.0, 1e16, 1e16, 1e16])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
            X6, y6, offset=off6
        )
        null_dev = float(model.metrics(X6, y6, offset=off6).null_deviance)
    assert null_dev == pytest.approx(5.29289552545, rel=1e-8)


def test_power_link_null_search_collapses_flat_plateaus_before_picking_local_minima() -> None:
    """Round 16 P2 #2: Flat lower-plateau ties collapse into one run so interior minima are still refined."""
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([45.75e8, 5.75e8])
    off2 = np.array([0.0, 30_000.0])
    model = SuperGLM(
        family="gaussian", link=PowerLink(0.5), features={}, selection_penalty=0.0
    ).fit(X2, y2, offset=off2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(invalid="raise"):
            null_dev = float(model.metrics(X2, y2, offset=off2).null_deviance)
    assert null_dev == pytest.approx(2.1025e19, rel=1e-8)


def test_convex_null_intercept_steps_to_one_sided_wall_neighbor_instead_of_stopping_early() -> None:
    """Round 16 P2 #3: ``_convex_null_intercept`` tests ``nextafter`` at a one-sided wall when a small step crosses it."""
    X2 = pd.DataFrame(index=range(2))
    for dom, y_fit, y_eval in (
        ((1e12, np.inf), np.array([1.5e12, 1.5e12]), np.array([1e12 - 1.0, 1e12 - 1.0])),
        ((-np.inf, 1e12), np.array([0.5e12, 0.5e12]), np.array([1e12 + 1.0, 1e12 + 1.0])),
    ):
        lk = IdentityLink()
        lk.eta_domain = dom  # type: ignore[attr-defined]
        model = SuperGLM(family="gaussian", link=lk, features={}, selection_penalty=0.0).fit(
            X2, y_fit
        )
        null_dev = float(model.metrics(X2, y_eval).null_deviance)
        assert null_dev == pytest.approx(2.0004883110523224, rel=1e-10)


def test_gaussian_power_link_slightly_positive_mean_and_explicit_tiny_start_converge() -> None:
    """Round 17 P1: Slightly positive ``y_bar << rms_y`` re-seeds at ``rms_y``, and link-domain halving extends."""
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.solvers.irls_direct import fit_irls_direct
    from superglm.types import GroupSlice

    X3 = pd.DataFrame({"x": [-1.0, 0.0, 1.0]})
    for scale in (1.0, 1e-6):
        y3 = np.array([1.0, 1.0, -1.99999999]) * scale
        model = SuperGLM(
            family="gaussian",
            link=PowerLink(0.5),
            features={"x": Numeric()},
            selection_penalty=0.0,
        ).fit(X3, y3)
        assert model.result.converged
        assert float(model.result.deviance) / (scale**2) == pytest.approx(4.49259, rel=1e-4)

    dm = DesignMatrix([DenseGroupMatrix(np.array([[-1.0], [0.0], [1.0]]))], n=3, p=1)
    groups = [GroupSlice(name="x", start=0, end=1, weight=0.0, penalized=False)]
    res, _ = fit_irls_direct(
        dm,
        np.array([1.0, 1.0, -1.99999999]),
        np.ones(3),
        Gaussian(),
        PowerLink(0.5),
        groups,
        0.0,
        intercept_init=5.77e-5,
        weight_semantics="prior",
    )
    assert res.converged
    assert float(res.deviance) == pytest.approx(4.49259, rel=1e-4)


def test_tail_rows_null_state_handles_float64_wall_rounding_at_extreme_offset() -> None:
    """Round 17 P2 #1: ``_solve_for_shift`` bisects wall-rounded upper bounds to the exact feasible float64 limit."""
    lk = LogitLink()
    lk.eta_domain = (-np.inf, 1e16 + 2.0)  # type: ignore[attr-defined]
    X5 = pd.DataFrame(index=range(5))
    y5 = np.array([1.0, 1.0, 1.0, 0.0, 1.0])
    off5 = np.array([0.0, 0.0, 0.0, 0.0, 1e16])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
            X5, y5, offset=off5
        )
        null_dev = float(model.metrics(X5, y5, offset=off5).null_deviance)
    assert null_dev == pytest.approx(4.506093500146, rel=1e-8)


@pytest.mark.pins_behaviour
def test_power_link_null_search_score_sign_change_finds_narrow_valley() -> None:
    """Pin narrow-valley PowerLink null deviance (Round 17 P2 #2).

    Pins the exact null deviance on a narrow Gaussian + PowerLink(0.25) valley
    that failed on commit c3441ce40 (before the 10-point/decade ladder and
    exact 1D ``score_u`` sign-change bracketing) while already passing on
    unconstrained ``origin/master``.
    """
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([120.0, -20.0])
    off2 = np.array([0.0, 0.6])
    model = SuperGLM(
        family="gaussian", link=PowerLink(0.25), features={}, selection_penalty=0.0
    ).fit(X2, y2, offset=off2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(invalid="raise"):
            null_dev = float(model.metrics(X2, y2, offset=off2).null_deviance)
    assert null_dev == pytest.approx(14755.79527732, rel=1e-8)


@pytest.mark.pins_behaviour
def test_binomial_sqrt_null_search_partitions_disconnected_zero_crossing_intervals() -> None:
    """Pin disconnected-branch Binomial + SqrtLink null deviance (Round 17 P2 #3).

    Pins the exact null deviance across disconnected zero-crossing intervals
    (``u = -rel_carried``) that failed on commit c3441ce40 (before partitioning
    ``(u_lo, u_hi)`` across zero crossings) while passing on unconstrained
    ``origin/master``.
    """
    X4 = pd.DataFrame(index=range(4))
    y4 = np.array([0.0, 1.0, 0.0, 1.0])
    for d, expected in ((1.5, 5.6081708724), (0.7, 8.9212902906)):
        off4 = np.array([0.0, 0.0, d, d])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(
                family="binomial", link=SqrtLink(), features={}, selection_penalty=0.0
            ).fit(X4, y4, offset=off4)
            null_dev = float(model.metrics(X4, y4, offset=off4).null_deviance)
        assert null_dev == pytest.approx(expected, rel=1e-8)


@pytest.mark.pins_behaviour
def test_link_domain_halving_budget_ignores_zero_weight_clipped_rows() -> None:
    """Pin zero-weight invariance of link-domain extended backtracking (Round 18 P1).

    Pins that a zero-weight row with ``eta < 0`` does not disable extended
    backtracking in ``_link_domain_halving_budget``; failed on commit
    ``85411aabd`` while passing on unconstrained ``origin/master``.
    """
    X = pd.DataFrame({"x": [-1.0, 0.0, 1.0, 0.0]})
    y = np.array([2.0, 2.0, -1.0, 0.0])
    w = np.array([1.0, 1.0, 1.0, 0.0])
    for pen in (0.0, 1e-6):
        for last in (0.0, -2.0):
            off = np.array([-0.9999, -0.9999, -0.9999, last])
            model = SuperGLM(
                family="gaussian",
                link=PowerLink(0.5),
                features={"x": Numeric()},
                selection_penalty=pen,
            ).fit(X, y, sample_weight=w, offset=off)
            assert model.result.converged
            assert float(model.result.deviance) == pytest.approx(2.60091218, rel=1e-5)


def test_tail_rows_null_state_tightens_wall_from_local_geometric_bracket() -> None:
    """Round 18 P2 #1: ``_tighten_hi``/``_tighten_lo`` step inward geometrically before bisecting."""
    X5 = pd.DataFrame(index=range(5))
    cases = (
        (
            (-np.inf, 1e16 + 2.0),
            np.array([1.0, 1.0, 1.0, 0.0, 1.0]),
            np.array([0.0, 0.0, 0.0, 0.0, 1e16]),
        ),
        (
            (-1e20, 1e16 + 2.0),
            np.array([1.0, 1.0, 1.0, 0.0, 1.0]),
            np.array([0.0, 0.0, 0.0, 0.0, 1e16]),
        ),
        (
            (-1e16 - 2.0, 1e20),
            np.array([0.0, 0.0, 0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 0.0, 0.0, -1e16]),
        ),
    )
    for dom, y5, off5 in cases:
        lk = LogitLink()
        lk.eta_domain = dom  # type: ignore[attr-defined]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
                X5, y5, offset=off5
            )
            null_dev = float(model.metrics(X5, y5, offset=off5).null_deviance)
        assert null_dev == pytest.approx(4.506093500146, rel=1e-8)


@pytest.mark.pins_behaviour
def test_power_link_null_search_steep_fractional_power_finds_tight_basin() -> None:
    """Pin steep fractional PowerLink null deviance (Round 18 P2 #2).

    Pins the exact null deviance for ``Gaussian + PowerLink(1/11)`` where two
    stationary points sit between adjacent ladder points; failed on commit
    ``85411aabd`` while passing on ``origin/master`` via its start-centered
    bracket.
    """
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([288.0, -98.0])
    off2 = np.array([0.0, 0.11])
    model = SuperGLM(
        family="gaussian", link=PowerLink(1.0 / 11.0), features={}, selection_penalty=0.0
    ).fit(X2, y2, offset=off2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(invalid="raise"):
            null_dev = float(model.metrics(X2, y2, offset=off2).null_deviance)
    assert null_dev == pytest.approx(92524.280983367, rel=1e-8)


@pytest.mark.pins_behaviour
def test_binomial_sqrt_null_search_probes_all_branches_including_zero_anchor() -> None:
    """Pin >32-branch Binomial + SqrtLink null deviance (Round 18 P2 #3).

    Pins that the ``SqrtLink`` null search probes >32 branches and retains the
    central ``0.0`` branch on a 32-row symmetric offset fixture; failed on
    commit ``85411aabd`` while passing on unconstrained ``origin/master``.
    """
    z = 0.01 + 0.03 * np.arange(16)
    y32 = np.zeros(32)
    y32[[0, -1]] = 1.0
    off32 = np.r_[-z[::-1], z]
    X32 = pd.DataFrame(index=range(32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="binomial", link=SqrtLink(), features={}, selection_penalty=0.0
        ).fit(X32, y32, offset=off32)
        null_dev = float(model.metrics(X32, y32, offset=off32).null_deviance)
    assert null_dev == pytest.approx(10.3806590084, rel=1e-8)


@pytest.mark.pins_behaviour
def test_sqrt_link_wide_declared_domain_null_search_is_offset_shift_invariant() -> None:
    """Pin constant-offset shift invariance on wide declared SqrtLink domains (Round 18 P2 #4).

    Pins that ``SqrtLink(eta_domain=(0, 1e12))`` produces identical null
    deviance ``0.005`` and zero explained deviance for constant offsets
    ``0.0``, ``1.0``, and ``1e6``; failed on commit ``85411aabd`` while
    passing on ``origin/master`` which ignored declared ``eta_domain``.
    """
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([0.1, 0.2])
    for c in (0.0, 1.0, 1e6):
        lk = SqrtLink()
        lk.eta_domain = (0.0, 1e12)  # type: ignore[attr-defined]
        off = np.array([c, c])
        model = SuperGLM(family="gaussian", link=lk, features={}, selection_penalty=0.0).fit(
            X2, y2, offset=off
        )
        met = model.metrics(X2, y2, offset=off)
        assert float(met.null_deviance) == pytest.approx(0.005, rel=1e-10)
        assert abs(float(met.explained_deviance)) < 1e-10


@pytest.mark.pins_behaviour
def test_gaussian_power_link_crushed_rows_beside_unit_row_converge() -> None:
    """Pin crushed-row re-seeding in ``interior_start_intercept`` (Round 19 P1).

    Pins that ``Gaussian + PowerLink(0.5)`` converges to ``3.343264`` when
    three rows start crushed at ``eta = 1e-4`` beside a unit row; failed on
    commit ``753b99de1`` (where ``max(|mu_0|)`` masked the crushed rows) while
    passing on unconstrained ``origin/master``.
    """
    X = pd.DataFrame({"x": [-1.0, 0.0, 1.0, 0.0]})
    y = np.array([2.0, 2.0, -1.0, 1.0])
    w = np.array([1.0, 1.0, 1.0, 0.1])
    for pen in (0.0, 1e-6):
        for shift in (0.0, 0.9999):
            off = np.array([-0.9999, -0.9999, -0.9999, 0.0]) + shift
            model = SuperGLM(
                family="gaussian",
                link=PowerLink(0.5),
                features={"x": Numeric()},
                selection_penalty=pen,
            ).fit(X, y, sample_weight=w, offset=off)
            assert model.result.converged
            assert float(model.result.deviance) == pytest.approx(3.343264, rel=1e-4)


@pytest.mark.pins_behaviour
def test_binomial_sqrt_null_search_coordinate_grid_beats_clustered_zero_branches() -> None:
    """Pin coordinate-uniform ``SqrtLink`` null search against clustered branches (Round 19 P2 #1).

    Pins exact null deviances on 27-row and 512-row ``Binomial + SqrtLink``
    fixtures with tightly clustered ``y == 0`` zero crossings; failed on
    commit ``753b99de1`` (branch-index sampling) while passing on
    unconstrained ``origin/master``.
    """
    z = np.array([0.49, 0.25, 0.12, 0.05])
    o27 = np.concatenate([-z, z, np.linspace(0.016, 0.017, 18), [-0.27]])
    y27 = (np.abs(o27) == 0.49).astype(float)
    X27 = pd.DataFrame(index=range(len(o27)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m27 = SuperGLM(family="binomial", link=SqrtLink(), features={}, selection_penalty=0.0).fit(
            X27, y27, offset=o27
        )
        nd27 = float(m27.metrics(X27, y27, offset=o27).null_deviance)
    assert nd27 == pytest.approx(6.1941758256, rel=1e-7)

    z512_half = np.r_[np.linspace(0.01, 0.08, 238), np.linspace(0.1, 0.48, 17)]
    o512 = np.r_[-z512_half, z512_half, -0.011, -0.012]
    y512 = (np.abs(o512) == 0.48).astype(float)
    X512 = pd.DataFrame(index=range(len(o512)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m512 = SuperGLM(family="binomial", link=SqrtLink(), features={}, selection_penalty=0.0).fit(
            X512, y512, offset=o512
        )
        nd512 = float(m512.metrics(X512, y512, offset=o512).null_deviance)
    assert nd512 == pytest.approx(14.3372550198, rel=1e-7)


@pytest.mark.pins_behaviour
def test_sqrt_link_upper_only_declared_domain_anchors_at_max_offset() -> None:
    """Pin upper-only and wide two-sided ``SqrtLink`` offset anchoring (Round 19/20 P2).

    Pins that ``Gaussian + SqrtLink`` with ``eta_domain=(-inf, 1)`` or inactive
    wide lower bound ``eta_domain=(-1e17, 1)`` and extreme negative low-weight
    offset ``-1e16`` anchors ``offset_ref`` at ``max(carried) = 0.0`` and returns
    exact ``0.005``; failed on ``753b99de1`` and ``c82088c1e`` while passing on
    ``origin/master`` which ignored ``eta_domain``.
    """
    X3 = pd.DataFrame(index=range(3))
    y3 = np.array([0.1, 0.2, 1e32])
    off3 = np.array([0.0, 0.0, -1e16])
    w3 = np.array([1.0, 1.0, 1e-40])
    for lo in (-np.inf, -1e17):
        lk = SqrtLink()
        lk.eta_domain = (lo, 1.0)  # type: ignore[attr-defined]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(family="gaussian", link=lk, features={}, selection_penalty=0.0).fit(
                X3, y3, sample_weight=w3, offset=off3
            )
            null_dev = float(model.metrics(X3, y3, sample_weight=w3, offset=off3).null_deviance)
        assert null_dev == pytest.approx(0.005, rel=1e-10)


def test_tail_rows_null_state_wall_tightening_ignores_opposite_tail_offset() -> None:
    """Round 19/20 P2: ``_tighten_hi``/``_tighten_lo`` scale by the relevant wall and handle ULP midpoints."""
    X6 = pd.DataFrame(index=range(6))
    cases = (
        (
            (-1e21, 1e16 + 2.0),
            np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0]),
            np.array([-1e20, 0.0, 0.0, 0.0, 0.0, 1e16]),
        ),
        (
            (-1e41, 1e16 + 2.0),
            np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0]),
            np.array([-1e40, 0.0, 0.0, 0.0, 0.0, 1e16]),
        ),
        (
            (-1e16 - 2.0, 1e41),
            np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            np.array([1e40, 0.0, 0.0, 0.0, 0.0, -1e16]),
        ),
    )
    for dom, y6, off6 in cases:
        lk = LogitLink()
        lk.eta_domain = dom  # type: ignore[attr-defined]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
                X6, y6, offset=off6
            )
            null_dev = float(model.metrics(X6, y6, offset=off6).null_deviance)
        assert null_dev == pytest.approx(4.506093500146, rel=1e-8)

    # Round 20 P2 #4: feasible sliver (0.5, 1.0] where 0.5*(u_lo + wall) = 1.25 rounds onto 1e16+2.
    X5 = pd.DataFrame(index=range(5))
    tw5 = np.array([1.0, 1.0, 1.0, 1.5, 1.0])
    sliver_cases = (
        (
            (0.5, 1e16 + 2.0),
            np.array([1.0, 1.0, 1.0, 0.0, 1.0]),
            np.array([0.0, 0.0, 0.0, 0.0, 1e16]),
            tw5,
        ),
        (
            (-1e16 - 2.0, -0.5),
            np.array([0.0, 0.0, 0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 0.0, 0.0, -1e16]),
            tw5,
        ),
        # Round 21 P2 #6: 5e-13 feasible sliver skipped by a 1e-12 initial wall margin.
        (
            (1.0 - 5e-13, 1e16 + 2.0),
            np.array([1.0, 1.0, 1.0, 0.0, 1.0]),
            np.array([0.0, 0.0, 0.0, 0.0, 1e16]),
            np.array([1.0, 1.0, 1.0, 4.0 / math.e, 1.0]),
        ),
        (
            (-1e16 - 2.0, -1.0 + 5e-13),
            np.array([0.0, 0.0, 0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 0.0, 0.0, -1e16]),
            np.array([1.0, 1.0, 1.0, 4.0 / math.e, 1.0]),
        ),
    )
    for dom, y5, off5, w5 in sliver_cases:
        lk = LogitLink()
        lk.eta_domain = dom  # type: ignore[attr-defined]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
                X5, y5, sample_weight=w5
            )
            null_dev = float(model.metrics(X5, y5, offset=off5).null_deviance)
        assert null_dev == pytest.approx(4.506093500146, rel=1e-8)


@pytest.mark.pins_behaviour
def test_bounded_power_link_steep_fractional_power_finds_tight_basin() -> None:
    """Pin bounded steep fractional ``PowerLink`` null deviance, predictions, and convergence (Round 19/20/21).

    Pins that bounded ``PowerLink(0.025)`` with ``eta_domain=(0, hi)`` across
    ``hi in (1.005, 1.05, 1.1, 10.0)`` converges to the interior optimum (deviance
    ``~8148.853``, predictions matching the unconstrained fit) rather than stopping
    near the local maximum or rejecting steps; failed on ``753b99de1``, ``c82088c1e``,
    and ``845199ea3`` while passing on ``origin/master`` which ignored ``eta_domain``.
    """

    class CappedPower10(PowerLink):
        eta_domain = (0.0, 10.0)

    class CappedPower110(PowerLink):
        eta_domain = (0.0, 1.1)

    class CappedPower105(PowerLink):
        eta_domain = (0.0, 1.05)

    class CappedPower1005(PowerLink):
        eta_domain = (0.0, 1.005)

    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([90.0, -7.0])
    off2 = np.array([0.0, 0.06])
    for lk in (
        PowerLink(0.025),
        CappedPower10(0.025),
        CappedPower110(0.025),
        CappedPower105(0.025),
        CappedPower1005(0.025),
    ):
        for fit_kwargs in ({}, {"tol": 1e-12}):
            model = SuperGLM(
                family="gaussian",
                link=lk,
                features={},
                selection_penalty=0.0,
                weight_semantics="frequency",
            ).fit(X2, y2, offset=off2, **fit_kwargs)
            preds = model.predict(X2, offset=off2)
            null_dev = float(model.metrics(X2, y2, offset=off2).null_deviance)
            assert model.result.converged
            assert model.result.deviance == pytest.approx(8148.8531038246, abs=2e-3)
            assert preds[0] == pytest.approx(0.09273, rel=0.06)
            assert preds[1] == pytest.approx(1.0955, rel=0.06)
            assert null_dev == pytest.approx(8148.8531038246, rel=1e-8)


def test_gaussian_sqrt_link_exact_zero_eta_cut_is_feasible() -> None:
    """Round 19 P2 #5: ``Gaussian + SqrtLink`` evaluates exact ``eta == 0`` cuts when zero is allowed."""
    lk = SqrtLink()
    lk.eta_domain = (float(np.nextafter(-0.75, -np.inf)), float(np.nextafter(0.5, np.inf)))  # type: ignore[attr-defined]
    X3 = pd.DataFrame(index=range(3))
    y3 = np.array([0.5625, 0.0, 0.25])
    off3 = np.array([-1.0, -0.25, 0.25])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(family="gaussian", link=lk, features={}, selection_penalty=0.0).fit(
            X3, y3, offset=off3
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        null_dev = float(model.metrics(X3, y3, offset=off3).null_deviance)
    assert null_dev == 0.0
    assert not caught


def test_gaussian_power_link_constant_offset_shift_converges_consistently() -> None:
    """Round 20/21 regression: constant-offset shift invariance on Gaussian ``PowerLink`` fits."""
    X = pd.DataFrame({"x": [-1.0, 0.0, 1.0, 0.0]})
    y = np.array([2.0, 2.0, -1.0, 1.0])
    w = np.array([1.0, 1.0, 1.0, 0.1])
    base_off = np.array([-0.9, -0.9, -0.9, 0.0])
    for penalty in (0.0, 1e-6):
        for shift in (0.0, 0.9):
            model = SuperGLM(
                family="gaussian",
                link=PowerLink(0.5),
                features={"x": Numeric()},
                selection_penalty=penalty,
            ).fit(X, y, offset=base_off + shift, sample_weight=w)
            assert model.result.converged
            assert model.result.deviance == pytest.approx(3.167675, rel=1e-5)

    # Round 21 P1 #1: fractional PowerLink(0.005 / 0.001) never overflows working weights on start.
    X2 = pd.DataFrame(index=range(2))
    y_frac = np.array([0.01, 1.0])
    off_frac = np.array([-0.9, 0.0])
    for pwr in (0.005, 0.001):
        for shift in (-5.0, 0.0, 5.0):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m_frac = SuperGLM(
                    family="gaussian",
                    link=PowerLink(pwr),
                    features={},
                    selection_penalty=0.0,
                    weight_semantics="frequency",
                ).fit(X2, y_frac, offset=off_frac + shift)
            assert m_frac.result.converged
            assert m_frac.result.deviance == pytest.approx(0.0001, rel=1e-5)

    # Round 21 P1 #2: shift-invariant Gaussian PowerLink(0.5) start across constant offset shifts.
    y_r21 = np.array([2.0, 3.0, -2.0, 1.0])
    w_r21 = np.array([1.0, 1.0, 1.0, 0.3])
    off_r21 = np.array([0.0, 0.0, 0.0, 1.1])
    for penalty in (0.0, 1e-6):
        for shift in (-5.0, -0.65, 0.0, 5.0):
            m_r21 = SuperGLM(
                family="gaussian",
                link=PowerLink(0.5),
                features={"x": Numeric()},
                selection_penalty=penalty,
            ).fit(X, y_r21, offset=off_r21 + shift, sample_weight=w_r21)
            assert m_r21.result.converged
            assert m_r21.result.deviance == pytest.approx(11.70367, rel=1e-4)


def test_sqrt_link_null_search_stays_o1_in_row_count_and_handles_huge_finite_domain(
    monkeypatch,
) -> None:
    """Round 20 P2 #5/#6 regression: O(1) ``weighted_row_sum`` calls and overflow-safe finite domains on ``SqrtLink``."""
    import superglm.model.fit_ops as fo

    original = fo.weighted_row_sum
    counts: dict[int, int] = {}
    current_n = [0]

    def counted(*args, **kwargs):
        counts[current_n[0]] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fo, "weighted_row_sum", counted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in (256, 1024, 4096):
            current_n[0] = n
            counts[n] = 0
            o = np.linspace(-0.4, 0.4, n)
            SuperGLM(family="binomial", link=SqrtLink(), features={}, selection_penalty=0.0).fit(
                pd.DataFrame(index=range(n)), (np.abs(o) > 0.35).astype(float), offset=o
            )
    assert max(counts.values()) < 900
    assert counts[4096] <= 2 * counts[256]

    monkeypatch.undo()
    lk = SqrtLink()
    lk.eta_domain = (-1e308, 1e308)  # type: ignore[attr-defined]
    X2 = pd.DataFrame(index=range(2))
    y2 = np.array([0.1, 0.2])
    off2 = np.array([0.1, 0.2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SuperGLM(family="gaussian", link=lk, features={}, selection_penalty=0.0).fit(
            X2, y2, offset=off2
        )
        nd = float(m.metrics(X2, y2, offset=off2).null_deviance)
    assert m.result.converged
    assert np.isfinite(nd)
    assert nd == pytest.approx(m.result.deviance, rel=1e-9)


def test_null_search_permutation_invariance_one_sided_domain_and_no_double_grid_eval(
    monkeypatch,
) -> None:
    """Round 21 P2 #4/#5 and P3 #7 regression: tied-weight permutation invariance, one-sided finite domains, and single grid eval."""
    import superglm.model.fit_ops as fo

    # Round 21 P2 #4: 94-row binomial SqrtLink with 10 tied heavy-weight rows.
    d = 0.0015
    o4 = np.r_[
        -d,
        d,
        np.tile([-0.95 * d, 0.95 * d], 5),
        np.linspace(-0.05, 0.75, 81) + 0.003,
        0.00001,
    ]
    w4 = np.r_[1.0, 1.0, np.full(10, 44444.0), np.ones(82)]
    y4 = np.r_[1.0, 1.0, np.zeros(92)]
    X4 = pd.DataFrame(index=range(len(y4)))
    for step in (1, -1):
        a, b, c = o4[::step], y4[::step], w4[::step]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m4 = SuperGLM(
                family="binomial",
                link=SqrtLink(),
                features={},
                selection_penalty=0.0,
                weight_semantics="frequency",
            ).fit(X4, b, offset=a, sample_weight=c)
            nd4 = float(m4.metrics(X4, b, offset=a, sample_weight=c).null_deviance)
        assert nd4 == pytest.approx(89.99157807, rel=1e-8)

    # Round 21 P2 #5: inactive one-sided finite domain on Gaussian + SqrtLink.
    y5 = np.array([0.1, 0.2, 1e32])
    o5 = np.array([0.0, 0.0, -1e16])
    w5 = np.array([1.0, 1.0, 1e-40])
    X5 = pd.DataFrame(index=range(3))
    for dom, off_use in (((-1e17, np.inf), o5), ((-np.inf, 1e17), -o5)):
        lk5 = SqrtLink()
        lk5.eta_domain = dom  # type: ignore[attr-defined]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m5 = SuperGLM(
                family="gaussian",
                link=lk5,
                features={},
                selection_penalty=0.0,
                weight_semantics="frequency",
            ).fit(X5, y5, offset=off_use, sample_weight=w5)
            nd5 = float(m5.metrics(X5, y5, offset=off_use, sample_weight=w5).null_deviance)
        assert m5.result.converged
        assert nd5 == pytest.approx(0.005, rel=1e-8)

    # Round 21 P3 #7: _null_bracket reuses point_devs instead of evaluating all 255 points twice.
    original = fo.weighted_row_sum
    call_count = [0]

    def counted(*args, **kwargs):
        call_count[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fo, "weighted_row_sum", counted)
    n7 = 4096
    o7 = np.linspace(0.0, 0.2, n7)
    y7 = (1.0 + o7) ** 2 + 0.1 * np.cos(np.arange(n7))
    SuperGLM(
        family="gaussian",
        link=PowerLink(0.5),
        features={},
        selection_penalty=0.0,
        weight_semantics="frequency",
    ).fit(pd.DataFrame(index=range(n7)), y7, offset=o7)
    assert call_count[0] < 450


def test_bounded_power_cancellation_wide_one_sided_polish_and_double_rounded_sliver() -> None:
    """Round 22 P2 #4/#6/#7: bounded PowerLink cancellation guard, wide one-sided polish, and doubly rounded Logit sliver."""
    from superglm import Numeric

    # Round 22 P2 #4: two-sided bounded PowerLink retains the mean(|y|) cancellation guard.
    class CapPower(PowerLink):
        eta_domain = (0.0, 10.0)

    X3 = pd.DataFrame({"x": [-1.0, 0.0, 1.0]})
    y3 = np.array([1.0, 1.0, -2.0])
    m_unbounded = SuperGLM(
        family="gaussian",
        link=PowerLink(0.025),
        features={"x": Numeric()},
        selection_penalty=0.0,
    ).fit(X3, y3)
    m_cap = SuperGLM(
        family="gaussian",
        link=CapPower(0.025),
        features={"x": Numeric()},
        selection_penalty=0.0,
    ).fit(X3, y3)
    assert m_cap.result.converged
    assert m_cap.result.deviance == pytest.approx(m_unbounded.result.deviance, rel=1e-9)

    # Round 22 P2 #6: wide one-sided SqrtLink null search polishes to exact optimum.
    X2 = pd.DataFrame(index=range(2))
    y5 = np.array([1.0, 1e14])
    off5 = np.array([0.0, 1e7])
    w5 = np.array([1.0, 2.0])
    lk5 = SqrtLink()
    lk5.eta_domain = (-1e6, np.inf)  # type: ignore[attr-defined]
    m5 = SuperGLM(family="gaussian", link=lk5, features={}, selection_penalty=0.0).fit(
        X2, np.array([1.0, 2.0])
    )
    assert float(m5.metrics(X2, y5, offset=off5, sample_weight=w5).null_deviance) == pytest.approx(
        1.0, rel=1e-9
    )

    # Round 22 P2 #7: simultaneously rounded two-sided Logit domain walls find the feasible sliver.
    lk6 = LogitLink()
    lk6.eta_domain = (-1e14 + 0.96875, 1e16 + 2.0)  # type: ignore[attr-defined]
    X6 = pd.DataFrame(index=range(6))
    y6 = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    m6 = SuperGLM(family="binomial", link=lk6, features={}, selection_penalty=0.0).fit(
        X6, y6, offset=np.full(6, -0.3)
    )
    off6 = np.array([-1e14, 0.0, 0.0, 0.0, 0.0, 1e16])
    eta6 = 1.0 + off6
    expected6 = float(2.0 * np.logaddexp(0.0, (1.0 - 2.0 * y6) * eta6).sum())
    assert float(m6.metrics(X6, y6, offset=off6).null_deviance) == pytest.approx(
        expected6, rel=1e-9
    )


def test_steep_power_wall_escape_numeric_start_and_fsum_cut_order() -> None:
    """Round 22 P1 #2/#3 and P2 #5 regression: steep fractional wall escape, numeric start, and permutation-invariant SqrtLink null."""
    from superglm import Numeric

    # Round 22 P1 #2: steep fractional power with wide offset escapes working-weight overflow.
    X2 = pd.DataFrame(index=range(2))
    y1 = np.array([0.1, 1.5])
    for pwr in (0.001, 0.002):
        for shift in (0.0, 0.001):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m1 = SuperGLM(
                    family="gaussian", link=PowerLink(pwr), features={}, selection_penalty=0.0
                ).fit(X2, y1, offset=np.array([-1.0, 0.0]) + shift)
            assert m1.result.converged
            assert m1.result.deviance == pytest.approx(0.01, rel=1e-9)

    # Round 22 P1 #3: Gaussian PowerLink(0.5) Numeric fit converges across penalties and shifts.
    X4 = pd.DataFrame({"x": [-1.0, 0.0, 1.0, 0.0]})
    y2 = np.array([1.0, 3.0, -1.0, 1.0])
    for penalty in (0.0, 1e-6):
        for shift in (-5.0, 0.0, 5.0):
            m2 = SuperGLM(
                family="gaussian",
                link=PowerLink(0.5),
                features={"x": Numeric()},
                selection_penalty=penalty,
            ).fit(X4, y2, offset=np.array([0.0, 0.0, 0.0, 0.8]) + shift)
            assert m2.result.converged
            assert m2.result.deviance == pytest.approx(8.9454809, rel=1e-5)

    # Round 22 P2 #5: equal-offset row permutations yield bit-identical SqrtLink null deviance.
    d = 0.0016
    offset4 = np.r_[
        -d,
        d,
        d * np.linspace(0.975, 0.995, 16),
        -d * np.linspace(0.975, 0.995, 14),
        np.linspace(-0.047, 0.753, 81),
        0.5,
        0.5,
        [1e-5] * 3,
    ]
    y4 = np.zeros_like(offset4)
    y4[[0, 1, -5]] = 1.0
    w4 = np.r_[
        1.0,
        1.0,
        np.full(30, 8192.0),
        np.ones(81),
        500.0,
        1500.0,
        8192.0 * np.array([0.1, 0.34, 0.56]),
    ]
    X_ord = pd.DataFrame(index=range(len(y4)))
    m4 = SuperGLM(family="binomial", link=SqrtLink(), features={}, selection_penalty=0.0).fit(
        X_ord, y4
    )
    w_rev = w4.copy()
    w_rev[-3:] = w4[-3:][::-1]
    nd_fwd = float(m4.metrics(X_ord, y4, offset=offset4, sample_weight=w4).null_deviance)
    nd_rev = float(m4.metrics(X_ord, y4, offset=offset4, sample_weight=w_rev).null_deviance)
    assert nd_fwd == pytest.approx(nd_rev, rel=1e-13)


def test_restricted_logit_extreme_cluster_and_tied_cut_sqrt_null_optimum() -> None:
    """Round 23 P2 #8 & cut-sampling optimum: restricted Logit falls back across shifts and SqrtLink samples interior cuts."""
    # Round 23 P2 #8: extreme clustered offsets do not falsely declare a feasible Logit null infeasible.
    lk = LogitLink()
    lk.eta_domain = (-1e16 - 2.0, 1e14 - 0.5)  # type: ignore[attr-defined]
    m = SuperGLM(family="binomial", link=lk, features={}, selection_penalty=0.0).fit(
        pd.DataFrame(index=range(3)), np.array([1.0, 0.0, 0.0])
    )
    for n_ext in (4, 5):
        y = np.r_[np.zeros(n_ext), 1.0, 0.0, 0.0, 1.0]
        off = np.r_[np.full(n_ext, -1e16), 0.0, 0.0, 0.0, 1e14]
        X = pd.DataFrame(index=range(len(y)))
        eta = off - np.log(2.0)
        expected = float(2.0 * np.logaddexp(0.0, (1.0 - 2.0 * y) * eta).sum())
        nd = float(m.metrics(X, y, offset=off).null_deviance)
        assert nd == pytest.approx(expected, rel=1e-9)

    # Interior quantile/median cut sampling finds the 2338.227038 optimum on tied heavy cuts.
    d = 0.0016
    offset4 = np.r_[
        -d,
        d,
        d * np.linspace(0.975, 0.995, 16),
        -d * np.linspace(0.975, 0.995, 14),
        np.linspace(-0.047, 0.753, 81),
        0.5,
        0.5,
        [1e-5] * 3,
    ]
    y4 = np.zeros_like(offset4)
    y4[[0, 1, -5]] = 1.0
    w4 = np.r_[
        1.0,
        1.0,
        np.full(30, 8192.0),
        np.ones(81),
        500.0,
        1500.0,
        8192.0 * np.array([0.1, 0.34, 0.56]),
    ]
    X_ord = pd.DataFrame(index=range(len(y4)))
    m4 = SuperGLM(family="binomial", link=SqrtLink(), features={}, selection_penalty=0.0).fit(
        X_ord, y4
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nd4 = float(m4.metrics(X_ord, y4, offset=offset4, sample_weight=w4).null_deviance)
    assert nd4 == pytest.approx(2338.22703799, rel=1e-8)


@pytest.mark.pins_behaviour
def test_round24_non_gaussian_steep_escape_sqrt_start_invariance_and_dedup_brackets(
    monkeypatch,
) -> None:
    """Pin Round 23 P1 #1/#2/#3, P2 #4/#5/#6/#7 and P3 #9 against 5333620b0 regressions.

    Pins that (1) Poisson PowerLink(0.001/0.002) escapes working-weight overflow and
    mean saturation, (2) Gaussian SqrtLink with inactive eta_domain converges to the
    exact two-branch solution, (3) steep Gaussian PowerLink(0.004) rejects an exploding
    sole-usable primary shift, (4) custom positive-domain forward link() is never called
    at 0.0, (5) Gaussian SqrtLink null deviance is invariant to constant offset shifts,
    (6) inactive one-sided domain keeps weighted-median centering on wide spans,
    (7) SqrtLink weighted median keeps null deviance invariant across equal-offset weight orders, and
    (8) identical/overlapping Brent brackets are not minimized twice. All eight pass on
    origin/master and failed on 5333620b0.
    """
    import superglm.model.fit_ops as fo

    # 1. P1 #1: Poisson PowerLink(0.001/0.002) converges cleanly across shifts.
    X2 = pd.DataFrame(index=range(2))
    y_p = np.array([0.0, 2.0])
    for pwr in (0.001, 0.002):
        for shift in (0.0, 0.001):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mp = SuperGLM(
                    family="poisson", link=PowerLink(pwr), features={}, selection_penalty=0.0
                ).fit(X2, y_p, offset=np.array([-1.0, 0.0]) + shift)
            assert mp.result.converged
            assert mp.result.deviance < 1e-10

    # 2. P1 #2: Gaussian SqrtLink with inactive eta_domain reaches exact two-branch fit.
    y_sq = np.array([9.0, 4.0])
    w_sq = np.array([1.0, 0.01])
    o_sq = np.array([-5.0, 0.0])
    for dom in ((-10.0, 10.0), (-10.0, np.inf)):
        lk_sq = SqrtLink()
        lk_sq.eta_domain = dom  # type: ignore[attr-defined]
        msq = SuperGLM(family="gaussian", link=lk_sq, features={}, selection_penalty=0.0).fit(
            X2, y_sq, offset=o_sq, sample_weight=w_sq
        )
        assert msq.result.converged
        assert msq.result.deviance < 1e-12

    # 3. P1 #3: steep Gaussian PowerLink(0.004) rejects exploding sole-usable primary shift.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms = SuperGLM(
            family="gaussian", link=PowerLink(0.004), features={}, selection_penalty=0.0
        ).fit(
            X2,
            np.array([-0.9, 0.005]),
            offset=np.array([-0.978, 0.0]),
            sample_weight=np.array([0.005, 1.0]),
        )
    assert ms.result.converged
    assert ms.result.deviance == pytest.approx(0.00405, rel=1e-5)

    # 4. P2 #4: custom positive-only forward link() is never probed at 0.0.
    class PositivePower(PowerLink):
        def link(self, mu):
            if np.any(np.asarray(mu) <= 0.0):
                raise ValueError("forward link needs positive means")
            return super().link(mu)

    X3 = pd.DataFrame(index=range(3))
    m_pos = SuperGLM(
        family="gaussian", link=PositivePower(0.5), features={}, selection_penalty=0.0
    ).fit(X3, np.array([1.0, 2.0, 3.0]))
    assert m_pos.result.converged
    assert m_pos.result.deviance == pytest.approx(2.0, rel=1e-12)

    # 5. P2 #5: Gaussian SqrtLink null deviance is invariant to constant offset shifts.
    m_inv = SuperGLM(family="gaussian", link=SqrtLink(), features={}, selection_penalty=0.0).fit(
        X2, np.array([16.0, 9.0])
    )
    for shift in (0.0, 4.0, -4.0, 1.5):
        nd_inv = float(
            m_inv.metrics(
                X2,
                np.array([16.0, 9.0]),
                offset=np.array([0.0, 4.0]) + shift,
                sample_weight=np.array([1.0, 3.0]),
            ).null_deviance
        )
        assert nd_inv == pytest.approx(211.75, rel=1e-12)

    # 6. P2 #6: inactive one-sided domain keeps weighted-median centering on wide spans.
    lk_anc = SqrtLink()
    lk_anc.eta_domain = (-1e10, np.inf)  # type: ignore[attr-defined]
    m_anc = SuperGLM(family="gaussian", link=lk_anc, features={}, selection_penalty=0.0).fit(
        X3, np.array([1.0, 2.0, 3.0])
    )
    nd_anc = float(
        m_anc.metrics(
            X3,
            np.array([1e18, 2.0, 2.00000001]),
            offset=np.array([-1e9, 0.0, 0.0]),
            sample_weight=np.array([1e-30, 1e16, 1e16]),
        ).null_deviance
    )
    assert nd_anc == pytest.approx(0.5, rel=1e-6)

    # 7. P2 #7: canonical weighted median keeps SqrtLink null deviance invariant across orders.
    d3 = 0.0014
    o3 = np.r_[
        -d3,
        d3,
        d3 * np.linspace(0.975, 0.995, 17),
        -d3 * np.linspace(0.975, 0.995, 16),
        np.linspace(-0.047, 0.753, 81),
        0.5,
        0.5,
        [1e-5] * 3,
    ]
    y3 = np.zeros_like(o3)
    y3[[0, 1, -5]] = 1.0
    w3 = np.r_[
        1.0,
        1.0,
        np.full(33, 8192.0),
        np.ones(81),
        500.0,
        1500.0,
        335.982,
        229.8161,
        1505.2019,
    ]
    w3[39] += 8192.0
    X_med = pd.DataFrame(index=range(len(y3)))
    m_med = SuperGLM(family="binomial", link=SqrtLink(), features={}, selection_penalty=0.0).fit(
        X_med, y3
    )
    w3_rev = w3.copy()
    w3_rev[-3:] = w3[-3:][::-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nd_m1 = float(m_med.metrics(X_med, y3, offset=o3, sample_weight=w3).null_deviance)
        nd_m2 = float(m_med.metrics(X_med, y3, offset=o3, sample_weight=w3_rev).null_deviance)
    assert nd_m1 == pytest.approx(nd_m2, rel=1e-13)

    # 8. P3 #9: identical/overlapping Brent brackets are not minimized twice.
    seen_br: list[tuple[float, float, float]] = []
    orig_brent = fo._null_brent

    def tracked_brent(dev, bracket):
        seen_br.append(bracket)
        return orig_brent(dev, bracket)

    monkeypatch.setattr(fo, "_null_brent", tracked_brent)
    n_w = 4096
    o_w = np.linspace(0.0, 0.2, n_w)
    for b_val in (1.0, 1.15):
        seen_br.clear()
        y_w = (b_val + o_w) ** 2 + 0.1 * np.cos(np.arange(n_w))
        SuperGLM(
            family="gaussian",
            link=PowerLink(0.5),
            features={},
            selection_penalty=0.0,
            weight_semantics="frequency",
        ).fit(pd.DataFrame(index=range(n_w)), y_w, offset=o_w)
        assert len(seen_br) == len(set(seen_br))
        assert len(seen_br) == 1


def test_round25_sqrt_exact_null_gamma_saturated_start_and_bounded_sliver() -> None:
    """Round 25: weighted SqrtLink exact null, Gamma steep PowerLink start, and narrow bounded sliver."""
    # 1. Weighted Gaussian SqrtLink null matches exact expanded frequency rows across shifts.
    X4 = pd.DataFrame(index=range(4))
    o4 = np.array([-3.0, -2.0, -1.0, -1.0])
    y4 = o4**2
    w4 = np.array([1.0, 1000.0, 1.0, 1.0])
    m_sq = SuperGLM(
        family="gaussian",
        link=SqrtLink(),
        features={},
        selection_penalty=0.0,
        weight_semantics="frequency",
    ).fit(X4, y4)
    for shift in (0.0, 1.0):
        nd = float(m_sq.metrics(X4, y4, sample_weight=w4, offset=o4 + shift).null_deviance)
        assert nd == pytest.approx(0.0, abs=1e-12)

    # 2. Steep Gamma / Poisson PowerLink avoids clipped/saturated starts under constant offsets.
    X2 = pd.DataFrame(index=range(2))
    y_gam = np.array([0.5, 1.5])
    expected_gam = float(-2.0 * np.log(y_gam).sum())
    for pwr, shift in ((0.002, 0.0), (0.002, 0.5), (0.002, -0.04), (-0.005, 0.04)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mg = SuperGLM(
                family="gamma", link=PowerLink(pwr), features={}, selection_penalty=0.0
            ).fit(X2, y_gam, offset=np.full(2, shift))
        assert mg.result.converged
        assert mg.result.deviance == pytest.approx(expected_gam, rel=1e-8)
        assert np.allclose(mg.predict(X2, offset=np.full(2, shift)), 1.0, rtol=1e-6)

    y_pois = np.array([0.0, 2.0])
    for pwr, shift in ((0.001, -0.04), (0.002, -0.2), (-0.002, 0.04)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mp = SuperGLM(
                family="poisson", link=PowerLink(pwr), features={}, selection_penalty=0.0
            ).fit(X2, y_pois, offset=np.full(2, shift))
        assert mp.result.converged
        assert np.allclose(mp.predict(X2, offset=np.full(2, shift)), 1.0, rtol=1e-5)

    # 3. Representable 1-ulp bounded-domain sliver stays feasible without rounding loss.
    d_sliv = 1.0 - 2.0**-52
    y_sliv = np.array([0.0, 1.0])
    sqrt_sliv = SqrtLink()
    sqrt_sliv.eta_domain = (0.0, 1.0)  # type: ignore[attr-defined]
    for family_name, lk_sliv, max_dev in (
        ("gaussian", sqrt_sliv, 1e-28),
        ("binomial", PowerLink(0.5), 1e-5),
    ):
        for shift in (0.0, -d_sliv):
            off_s = np.array([0.0, d_sliv]) + shift
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ms = SuperGLM(
                    family=family_name, link=lk_sliv, features={}, selection_penalty=0.0
                ).fit(X2, y_sliv, offset=off_s)
            assert ms.result.deviance < max_dev
            assert np.isfinite(float(ms.metrics(X2, y_sliv, offset=off_s).null_deviance))

    # 4. Row order and constant offset shifts produce identical Gaussian SqrtLink predictions
    #    (fails on origin/master which lands on deviance 2.62776 instead of 1.76313).
    X3 = pd.DataFrame(index=range(3))
    y_ord = np.array([1.63, 0.8425, 0.8425])
    lk_ord = SqrtLink()
    lk_ord.eta_domain = (-10.0, 10.0)  # type: ignore[attr-defined]
    preds_ord = []
    for shift, w_ord in ((0.0, [1.0, 0.5, 3.5]), (0.0, [1.0, 3.5, 0.5]), (1.0, [1.0, 0.5, 3.5])):
        o_ord = np.array([-1.0, 0.0, 0.0]) + shift
        mo = SuperGLM(family="gaussian", link=lk_ord, features={}, selection_penalty=0.0).fit(
            X3, y_ord, sample_weight=np.array(w_ord), offset=o_ord
        )
        assert mo.result.converged
        assert mo.result.deviance == pytest.approx(1.76312608, rel=1e-6)
        preds_ord.append(mo.predict(X3, offset=o_ord))
    assert np.allclose(preds_ord[0], preds_ord[1], rtol=1e-10)
    assert np.allclose(preds_ord[0], preds_ord[2], rtol=1e-10)


def test_round25_power_feature_sqrt_invariance_identity_subclass_centering_and_const_offset(
    monkeypatch,
) -> None:
    """Round 24/25 regression: interior PowerLink(0.5), inactive SqrtLink domains, restricted IdentityLink, median centering, and zero-reduction constant offsets."""
    import superglm.model.fit_ops as fo

    # 1. Exact interior Gaussian PowerLink(0.5) feature fit.
    X_feat = pd.DataFrame({"x": [-1.0, 0.0, 1.0, 0.0]})
    y_feat = np.array([0.25, 2.25, 1.0, 4.0])
    o_feat = np.array([0.0, 2.5, 3.5, 3.0])
    for pen, tol_dev in ((0.0, 1e-20), (1e-6, 1e-10)):
        mf = SuperGLM(
            family="gaussian",
            link=PowerLink(0.5),
            features={"x": Numeric()},
            selection_penalty=pen,
        ).fit(X_feat, y_feat, offset=o_feat)
        assert mf.result.converged
        assert mf.result.deviance < tol_dev

    # 2. Inactive declared domain preserves Gaussian SqrtLink global optimum.
    X2 = pd.DataFrame(index=range(2))
    y_br = np.array([9.0, 16.0])
    w_br = np.array([1.0, 0.25])
    o_br = np.array([0.0, 3.0])
    for dom in (None, (-20.0, 20.0), (-20.0, np.inf)):
        lk_br = SqrtLink()
        if dom is not None:
            lk_br.eta_domain = dom  # type: ignore[attr-defined]
        mb = SuperGLM(family="gaussian", link=lk_br, features={}, selection_penalty=0.0).fit(
            X2, y_br, sample_weight=w_br, offset=o_br
        )
        assert mb.result.converged
        assert mb.result.deviance == pytest.approx(45.06915377, rel=1e-6)

    # 3. Restricted IdentityLink subclass with interior 0 never gets invalid link(1.0) probe.
    class RestrictedId(IdentityLink):
        eta_domain = (-0.5, 0.5)

        def link(self, mu):
            if np.any(np.abs(mu) >= 0.5):
                raise ValueError(f"mean {mu} outside (-0.5, 0.5)")
            return super().link(mu)

    m_rid = SuperGLM(
        family="gaussian", link=RestrictedId(), features={}, selection_penalty=0.0
    ).fit(X2, np.array([-1.0, 1.0]))
    assert m_rid.result.converged
    assert m_rid.result.deviance == pytest.approx(2.0, rel=1e-12)
    assert np.allclose(m_rid.predict(X2), 0.0, atol=1e-12)

    # 4. Heavily weighted rows at ptp=1e6 keep full resolution under inactive lower bound.
    X3 = pd.DataFrame(index=range(3))
    o_c = np.array([-999999.0, 1.0, 1.0])
    w_c = np.array([1e-32, 1e24, 1e24])
    y_c = np.array([1e12, 2.0, 2.0 + 1e-12])
    for dom in (None, (-1e10, np.inf)):
        lk_c = SqrtLink()
        if dom is not None:
            lk_c.eta_domain = dom  # type: ignore[attr-defined]
        mc = SuperGLM(family="gaussian", link=lk_c, features={}, selection_penalty=0.0).fit(
            X3, np.array([1.0, 2.0, 3.0])
        )
        nd_c = float(mc.metrics(X3, y_c, offset=o_c, sample_weight=w_c).null_deviance)
        assert nd_c == pytest.approx(0.500088905, rel=1e-6)

    # 5. Constant nonzero offsets take zero weighted_row_sum null-deviance reductions.
    orig_wrs = fo.weighted_row_sum
    calls = [0]

    def counted_wrs(*args, **kwargs):
        calls[0] += 1
        return orig_wrs(*args, **kwargs)

    monkeypatch.setattr(fo, "weighted_row_sum", counted_wrs)
    n_const = 4096
    X_const = pd.DataFrame(index=range(n_const))
    y_const = np.tile(np.array([1.0, 3.0]), n_const // 2)
    for c_val in (0.0, 1.0, -1.0, 10.0):
        calls[0] = 0
        m_c = SuperGLM(
            family="gaussian",
            link=PowerLink(0.5),
            features={},
            selection_penalty=0.0,
            weight_semantics="frequency",
        ).fit(X_const, y_const, offset=np.full(n_const, c_val))
        assert calls[0] == 0
        assert m_c.result.converged
        assert float(m_c._fit_stats.null_deviance) == pytest.approx(4096.0, rel=1e-12)


def test_round26_sqrt_wall_localmax_weight_tie_and_scale_underflow() -> None:
    """Round 26 regressions (all fail on origin/master and ad6b268d0): bounded wall, local maximum exclusion, weight-scale invariance, and unequal-scale cubic null."""
    X2 = pd.DataFrame(index=[0, 1])

    def _sqrt_dom(dom):
        lk = SqrtLink()
        lk.eta_domain = dom  # type: ignore[attr-defined]
        return lk

    # 1. Bounded wall optimum, small-scale local maximum exclusion, and weight-scale invariance.
    for s, lo, hi, q, max_dev in (
        (1.0, -1.9, 1.9, 1.0, 0.3),
        (2.0**-24, -1.9, 1.4, 2.0**96, 0.3),
        (1.0, -10.0, 10.0, 1e-14, 1e-24),
        (1.0, -10.0, 10.0, 1.0, 1e-24),
    ):
        y_e = s * s * np.array([4.0, 1.0])
        o_e = np.array([0.0, s])
        w_e = np.full(2, q)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            me = SuperGLM(
                family="gaussian",
                link=_sqrt_dom((lo * s, hi * s)),
                features={},
                selection_penalty=0.0,
            ).fit(X2, y_e, sample_weight=w_e, offset=o_e)
        assert me.result.deviance < max_dev

    # 2. Extreme inactive row scale preserves active response scale in cubic null solver.
    X3 = pd.DataFrame(index=range(3))
    m_u = SuperGLM(family="gaussian", link=SqrtLink(), features={}, selection_penalty=0.0).fit(
        X3, np.array([0.5, 1.5, 0.5])
    )
    s_u, r_u = 2.0**-42, 2.0**500
    y_u = np.array([s_u * s_u, s_u * s_u, r_u * r_u])
    w_u = np.array([s_u**-4, s_u**-4, 2.0**-1022])
    o_u = np.array([0.0, 0.0, r_u])
    assert float(m_u.metrics(X3, y_u, sample_weight=w_u, offset=o_u).null_deviance) < 1e-12


@pytest.mark.pins_behaviour
def test_round26_sqrt_feature_clip_overflow_centered_sliver_and_zero_weight_controls() -> None:
    """Pin Round 26 controls against ad6b268d0 (all five pass on origin/master and failed on ad6b268d0).

    Pins that (1) Gaussian SqrtLink feature fit escapes zero-derivative intercept saddle points,
    (2) custom clip_eta SqrtLink subclass does not exit early on unclipped cubic roots,
    (3) finite 1e154 responses never raise OverflowError inside fsum bookkeeping,
    (4) centered warm starts match plain warm starts on a 1-ulp bounded domain sliver, and
    (5) zero-weight row offset changes leave Poisson PowerLink(0.5) null deviance unchanged.
    """
    from superglm.distributions import Gaussian
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.solvers.irls_direct import fit_irls_direct
    from superglm.types import GroupSlice

    X2 = pd.DataFrame(index=[0, 1])

    def _sqrt_dom(dom):
        lk = SqrtLink()
        lk.eta_domain = dom  # type: ignore[attr-defined]
        return lk

    # 1. Feature fit avoids zero-derivative saddle point.
    X_f = pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0]})
    o_f = 2.0 * X_f["x"].to_numpy()
    y_f = np.array([1.0, 4.0, 1.0, 4.0])
    for pen, tol in ((0.0, 1e-12), (1e-6, 1e-4)):
        mf = SuperGLM(
            family="gaussian",
            link=_sqrt_dom((-10.0, 10.0)),
            features={"x": Numeric()},
            selection_penalty=pen,
        ).fit(X_f, y_f, offset=o_f)
        assert mf.result.converged and mf.result.deviance < tol

    # 2. Custom clip_eta SqrtLink subclass finds clipped null minimum 0.
    class CapSqrt(SqrtLink):
        def clip_eta(self, eta):
            return np.clip(eta, -2.0, 2.0)

    y_cap = np.array([1.0, 4.0])
    o_cap = np.array([0.0, 2.0])
    m_cap = SuperGLM(family="gaussian", link=CapSqrt(), features={}, selection_penalty=0.0).fit(
        X2, y_cap
    )
    assert float(m_cap.metrics(X2, y_cap, offset=o_cap).null_deviance) < 1e-12

    # 3. Finite 1e154 responses never raise OverflowError in fsum saturation bookkeeping.
    y_ov = np.full(2, 1e154)
    m_ov = SuperGLM(
        family="gaussian",
        link=_sqrt_dom((-1e100, 1e100)),
        features={},
        selection_penalty=0.0,
    ).fit(X2, y_ov)
    assert m_ov.result.converged and m_ov.result.deviance == pytest.approx(0.0, abs=1e-12)

    # 4. Centered warm start matches uncentred warm start on a 1-ulp bounded domain sliver.
    n = 4
    X_arr = np.array([-1.0, -1.0, 1.0, 1.0])[:, None]
    offset = np.tile([0.0, 1.0 - 2.0**-52], 2)
    lk = _sqrt_dom((0.0, 1.0))
    res_plain, _ = fit_irls_direct(
        X=DesignMatrix([DenseGroupMatrix(X_arr)], n=n, p=1),
        y=np.tile([0.0, 1.0], 2),
        weights=np.ones(n),
        family=Gaussian(),
        link=lk,
        groups=[GroupSlice(name="x", start=0, end=1)],
        offset=offset,
        beta_init=np.zeros(1),
        intercept_init=2.0,
        _centred_init=None,
        lambda2=0.0,
        weight_semantics="frequency",
    )
    res_cent, _ = fit_irls_direct(
        X=DesignMatrix([DenseGroupMatrix(X_arr)], n=n, p=1),
        y=np.tile([0.0, 1.0], 2),
        weights=np.ones(n),
        family=Gaussian(),
        link=lk,
        groups=[GroupSlice(name="x", start=0, end=1)],
        offset=offset,
        beta_init=np.zeros(1),
        intercept_init=2.0,
        _centred_init=(2.0, np.zeros(1)),
        lambda2=0.0,
        weight_semantics="frequency",
    )
    assert res_cent.termination_reason == res_plain.termination_reason
    assert res_cent.intercept == pytest.approx(res_plain.intercept, abs=1e-20)
    assert res_cent.deviance < 1e-28

    # 5. Zero-weight row offset changes leave Poisson PowerLink(0.5) null deviance unchanged.
    X3 = pd.DataFrame(index=range(3))
    m_z = SuperGLM(family="poisson", link=PowerLink(0.5), features={}, selection_penalty=0.0).fit(
        X3, np.array([1.0, 2.0, 3.0])
    )
    w_z = np.array([1e10, 1e10, 0.0])
    nd_same = float(
        m_z.metrics(
            X3, np.zeros(3), sample_weight=w_z, offset=np.array([0.5, 0.5, 0.5])
        ).null_deviance
    )
    nd_diff = float(
        m_z.metrics(
            X3, np.zeros(3), sample_weight=w_z, offset=np.array([0.5, 0.5, 1.5])
        ).null_deviance
    )
    assert nd_same == pytest.approx(nd_diff, rel=1e-12)


def test_round27_sqrt_intercept_optimum_const_offset_roots_warm_and_fsum_regression() -> None:
    """Round 27 regressions: intercept-only dead-deriv minimum, constant-offset compensated mean,
    exact root deduplication, absorbed-offset cubic fallback, centered warm-start addition order,
    subscale np.roots overflow guard, and exact multi-window _fsum_scaled_terms.
    """
    from superglm.distributions import Gaussian
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.solvers import irls_state as st
    from superglm.solvers.irls_direct import fit_irls_direct
    from superglm.types import GroupSlice

    # 1. Intercept-only Gaussian SqrtLink keeps the unique global minimum b=0 (D=0.7203) even when one row has dmu=0.
    X2 = pd.DataFrame(index=[0, 1])
    y_d = np.array([0.49, 1.0])
    w_d = np.array([3.0, 1.0])
    o_d = np.array([0.0, 1.0])
    for dom in ((-10.0, 10.0), (-10.0, np.inf)):
        lk = SqrtLink()
        lk.eta_domain = dom  # type: ignore[attr-defined]
        md = SuperGLM(family="gaussian", link=lk, features={}, selection_penalty=0.0).fit(
            X2, y_d, sample_weight=w_d, offset=o_d
        )
        assert md.result.converged
        assert md.result.intercept == pytest.approx(0.0, abs=1e-12)
        assert md.result.deviance == pytest.approx(0.7203, rel=1e-12)

    # 2. Nonzero constant offset uses compensated weighted mean (zero explained deviance & no weight overflow).
    y_c = np.tile([1.3, np.nextafter(1.3, np.inf)], 50)
    Xc = pd.DataFrame(index=range(len(y_c)))
    for c_val in (0.0, 0.1625):
        off_c = np.full(y_c.size, c_val)
        mc = SuperGLM(family="gaussian", link="identity", features={}, selection_penalty=0.0).fit(
            Xc, y_c, offset=off_c
        )
        met_c = mc.metrics(Xc, y_c, offset=off_c)
        assert met_c.explained_deviance == 0.0
        assert met_c.null_deviance == pytest.approx(met_c.deviance, rel=1e-12)
    m_ext = SuperGLM(family="gaussian", link="identity", features={}, selection_penalty=0.0).fit(
        X2, np.array([1.0, 2.0])
    )
    nd_ext = float(
        m_ext.metrics(
            X2, np.array([1000.0, 1001.0]), offset=np.full(2, 0.5), sample_weight=np.full(2, 1e305)
        ).null_deviance
    )
    assert nd_ext == pytest.approx(0.5e305, rel=1e-12)

    # 3 & 6. Exact root deduplication, no np.roots overflow under over="raise", and no spurious 0 root.
    m_sq = SuperGLM(family="gaussian", link=SqrtLink(), features={}, selection_penalty=0.0).fit(
        X2, np.ones(2)
    )
    for exp_w in (350, 351, 520, 600):
        met_r = m_sq.metrics(
            X2,
            np.array([1.0, 0.5]),
            offset=np.array([0.0, 1.0]),
            sample_weight=np.array([2.0**exp_w, 1.0]),
        )
        assert float(met_r.null_deviance) == pytest.approx(0.25, rel=1e-12)
    with np.errstate(over="raise"):
        nd_ov = float(
            m_sq.metrics(
                X2,
                np.array([1.0, 0.5]),
                offset=np.array([0.0, 1.0]),
                sample_weight=np.array([1.0, 2.0**-520]),
            ).null_deviance
        )
    assert np.isfinite(nd_ov)
    assert st._gaussian_sqrt_stationary_u(
        np.array([0.0, 1.0]), np.array([1.0, 0.5]), np.array([1.0, 2.0**-600])
    ) == (-1.0, 1.0)

    # 4. Large offset absorbing intercept does not trap SqrtLink cubic shortcut at D=2.5 instead of 0.5.
    X3 = pd.DataFrame(index=range(3))
    r_big = 2.0**54
    m_cub = SuperGLM(family="gaussian", link=SqrtLink(), features={}, selection_penalty=0.0).fit(
        X3, np.array([0.5, 1.5, 1.0])
    )
    met_cub = m_cub.metrics(
        X3,
        np.array([0.5, 1.5, r_big * r_big]),
        offset=np.array([0.0, 0.0, r_big]),
        sample_weight=np.array([1.0, 1.0, r_big**-2]),
    )
    assert float(met_cub.null_deviance) == pytest.approx(0.5, rel=1e-12)
    assert float(met_cub.explained_deviance) == pytest.approx(0.0, abs=1e-12)

    # 5. Centered warm-start validation and commit use identical addition order and center on 1-ulp slivers.
    a_sliv = 2.0**-53
    for ctr in (0.0, 2.0**50):
        X_w = np.tile([-1.0, 1.0], 2)[:, None] + ctr
        o_w = np.tile([1.0, -(2.0**-52)], 2)
        for alpha_in in (2.0, a_sliv, float(np.nextafter(a_sliv, np.inf))):
            lk_w = SqrtLink()
            lk_w.eta_domain = (0.0, 1.0)  # type: ignore[attr-defined]
            res_w, _ = fit_irls_direct(
                X=DesignMatrix([DenseGroupMatrix(X_w)], n=4, p=1),
                y=np.tile([0.0, 1.0], 2),
                weights=np.ones(4),
                family=Gaussian(),
                link=lk_w,
                groups=[GroupSlice(name="x", start=0, end=1)],
                offset=o_w,
                beta_init=np.ones(1),
                intercept_init=alpha_in - ctr,
                _centred_init=(alpha_in, np.array([ctr])),
                lambda2=0.0,
                weight_semantics="frequency",
            )
            assert res_w.termination_reason != "link_domain_infeasible"
            assert np.isfinite(res_w.deviance) and res_w.deviance < 1e-28

    # 7. Exact multi-window summation preserves 2**-52 residual after high-window cancellation.
    vals_mw = np.array([1.0, -1.0, 2.0, np.nextafter(1.0, np.inf), -0.75, -0.75, -0.75, -0.75])
    exps_mw = np.array([850, 850, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    assert st._fsum_scaled_terms(vals_mw, exps_mw) == (0.5, -51)
