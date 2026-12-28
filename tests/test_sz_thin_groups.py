"""Tests for sparse groups in unpenalised-line ``FactorSmooth(basis="sz")`` models.

Sparse groups keep the population curve plus a shrunk level offset under a fixed prior weight
equivalent to ten counts. Failures here indicate wrong book totals, mispriced sparse levels, or
incorrect curve-eligibility rules, checked against mgcv 1.9-5, a direct scipy optimiser, and
each group's first-order score equation.
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import xlogy

from superglm import (
    Binomial,
    Categorical,
    FactorSmooth,
    FactorSmoothGroupTermWarning,
    GammaLS,
    GaussianLS,
    GeneralizedParetoLSS,
    LambdaPolicy,
    NegativeBinomial,
    NegativeBinomialLS,
    Numeric,
    RandomEffect,
    Splice,
    Spline,
    SuperGLM,
    SuperLSS,
    Tweedie,
    TweedieLSS,
    cat,
    interaction,
    re,
    s,
)
from superglm.diagnostics.separation import SeparationWarning
from superglm.distributional.rebuild import unfitted_clone
from superglm.editor import edit
from superglm.editor.diagnose import fit_trace
from superglm.editor.interaction_view import interaction_views
from superglm.features.constraint import Constraint
from superglm.inference.information import counted_parameters
from superglm.model.ncv_ops import _start_map
from superglm.solvers._structured import balance_tree, block_leaves
from superglm.solvers._structured.layout import get_structured_layout

from ._prediction_reference import said_by

NAME = "x:g:sz"
MGCV = Path(__file__).parent / "fixtures" / "sz_thin_groups_mgcv_reference.json"
FAMILIES = {
    "poisson": lambda: "poisson",
    "binomial": lambda: "binomial",
    "cost": lambda: Tweedie(p=1.5),
    "overdispersed": lambda: NegativeBinomial(theta=1.5),
}
#: Row counts per thin group in ``_book``: zero claims, one empty row, one claim, eight at max x, four at two x.
THIN = {"none": 300, "row": 1, "one": 40, "oldest": 60, "two ages": 50}


def _book(law="poisson", seed=0, n=400):
    """Build ``(X, y, weight, claims)`` with six full-range groups of ``n`` rows plus ``THIN``."""
    rng = np.random.default_rng(seed)
    size = dict.fromkeys("ABCDEF", n) | THIN
    g = np.repeat(list(size), list(size.values()))
    x = rng.integers(18, 80, len(g)).astype(float)
    slope = np.array([dict(zip("ABCDEF", (0.3, -0.2, 0.1, -0.3, 0.2, 0.0))).get(k, 0.0) for k in g])
    mean = np.exp(-1.9 + 0.5 * np.cos((x - 18.0) / 12.0) + slope * (x - 45.0) / 30.0)
    w = np.ones(len(g)) if law == "binomial" else rng.uniform(0.2, 1.0, len(g))
    if law == "binomial":
        claims = (rng.random(len(g)) < mean / (1.0 + mean)).astype(float)
    else:
        mixed = rng.gamma(1.5, 1.0 / 1.5, len(g)) if law == "overdispersed" else 1.0
        claims = rng.poisson(mean * w * mixed).astype(float)
    at = {level: np.flatnonzero(g == level) for level in THIN}
    for rows in at.values():
        claims[rows] = 0.0
    claims[at["one"][5]] = 1.0
    x[at["oldest"][8:]] = np.minimum(x[at["oldest"][8:]], 78.0)
    x[at["oldest"][:8]], claims[at["oldest"][:8]] = 80.0, 1.0
    x[at["two ages"][:4]], claims[at["two ages"][:4]] = [30.0, 30.0, 55.0, 55.0], 1.0
    y = claims / w
    if law == "cost":
        y = np.where(claims > 0, rng.gamma(2.0 * np.maximum(claims, 1.0), 500.0), 0.0) / w
    return pd.DataFrame({"x": x, "g": g.astype(object)}), y, w, claims


def _fit(book, law="poisson", *, main=None, curves=(), also=(), told=None, **options):
    """Fit a ``SuperGLM`` REML model with a main spline and ``sz`` curves, capturing warnings in ``told``."""
    X, y, w = book[:3]
    features = {"x": Spline(kind="ps", k=8, **(main or {}))}
    features |= {name: Numeric() for name in X.columns.difference(["x", "g"])}
    features |= {term.variable: Spline(kind="ps", k=8) for term in also}
    terms = [FactorSmooth("x", group="g", **{"basis": "sz", "k": 6, **dict(curves)}), *also]
    model = SuperGLM(family=FAMILIES[law](), features=features, interactions=terms, **options)
    fitted, seen = said_by(lambda: model.fit_reml(X, y, sample_weight=w))
    if told is not None:
        told.extend(seen)
    return fitted


def _lss(
    book, law="overdispersed", *, both=False, given=(None, None), lambdas=None, told=None, **options
):
    """Fit a ``SuperLSS`` negative binomial or Tweedie model with ``sz`` curves on the mean (and second parameter when ``both`` is True)."""
    X, y, w, claims = book
    family = TweedieLSS() if law == "cost" else NegativeBinomialLS()
    y, w = (y, w) if law == "cost" else (claims, np.ones(len(X)))
    policies = [None if value is None else LambdaPolicy.fixed(value) for value in given]

    def terms():
        curves = FactorSmooth("x", group="g", basis="sz", k=6, lambda_policy=policies[1])
        return s("x", kind="ps", k=8, lambda_policy=policies[0]), interaction(curves)

    first, second = (family.mu, family.phi) if law == "cost" else (family.mean, family.theta)
    parts = [first(*terms()), second(*(terms() if both else ()))]
    model = SuperLSS(family, *parts, *([family.p()] if law == "cost" else []), **options)
    fit = model.fit_reml if lambdas is None else partial(model.fit, lambdas=lambdas)
    fitted, seen = said_by(lambda: fit(X, y, sample_weight=w))
    if told is not None:
        told.extend(seen)
    return fitted


def _over_average(model, X, parameter="mean"):
    """Return each row's link prediction minus an unseen group's prediction at the same ``x``."""

    def link(rows):
        found = model.predict_link(rows)
        return found[parameter].to_numpy() if isinstance(model, SuperLSS) else found

    return said_by(lambda: link(X) - link(X.assign(g="never seen")))[0]


def _own_equation(law, y, mu, w):
    """Return per-row link-scale ``(score, Fisher information)`` at unit dispersion for ``law``."""
    if law == "poisson":
        return w * (y - mu), w * mu
    if law == "binomial":
        return w * (y - mu), w * mu * (1.0 - mu)
    if law == "cost":
        return w * (y - mu) * mu**-0.5, w * mu**0.5
    share = 1.5 / (1.5 + mu)
    return w * (y - mu) * share, w * mu * share


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("law", FAMILIES)
def test_each_thin_group_meets_its_own_equation_under_the_weight_of_ten_claims(law, discrete):
    """Sparse groups would lose their flat ratio to the average curve, violate the ten-claim credibility balance, or break book totals."""
    book = X, y, w, claims = _book(law)
    model = _fit(book, law, discrete=discrete)
    mu, level = np.asarray(model.predict(X)), _over_average(model, X)
    assert model._reml_result.converged
    if law in ("poisson", "binomial"):
        assert mu @ w == pytest.approx(y @ w, rel=1e-8)
    average = np.full(len(y), np.average(y, weights=w))
    held = claims.sum() if law != "cost" else np.count_nonzero(claims)
    held = min(held, len(y) - held) if law == "binomial" else held
    ten = 10.0 * np.sum(_own_equation(law, y, average, w)[1]) / held
    score = _own_equation(law, y, mu, w)[0]
    for thin in THIN:
        own = (X.g == thin).to_numpy()
        assert np.ptp(level[own]) < 1e-9
        assert score[own].sum() == pytest.approx(ten * level[own][0], abs=1e-6 * ten)
    table = model.factor_smooth(NAME).table.set_index("level")
    assert set(table.index[~table.own_curve]) == set(THIN)


@pytest.mark.parametrize("solver", ["gram", "structured", "qr"])
def test_every_solver_gives_the_same_book(solver):
    """Switching ``direct_solve`` between gram, structured, and QR would change fitted predictions or break book totals."""
    book = X, y, w, _ = _book()
    mu = np.asarray(_fit(book, direct_solve=solver).predict(X))
    assert mu @ w == pytest.approx(y @ w, rel=1e-8)
    np.testing.assert_allclose(mu, _fit(book).predict(X), rtol=1e-6)


@pytest.mark.parametrize("signed", [False, True], ids=["expected", "observed"])
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_rows_of_thin_groups_passed_apart_are_the_whole_pass(discrete, signed):
    """Splitting curveless ``sz`` rows in the structured solver would alter moments, solutions, variances, log determinants, or error-bound norms."""
    model = _fit(_book(), discrete=discrete, direct_solve="structured")
    index = model._linear_system_state.system.dominant_group_index
    split = get_structured_layout(model._dm, model._groups, dominant_group_index=index)
    assert len(split.split.own) == len(THIN)
    rng, n, q, k = np.random.default_rng(2), model._dm.n, split.width, split.block_size
    W, z = rng.uniform(0.5, 1.5, n), rng.normal(size=n)
    if signed:
        W[rng.random(n) < 0.15] *= -0.3
    omega = sum(penalty for _, penalty in split.dominant.repeated_penalty_components)
    local = np.broadcast_to(omega, (split.leaf_count, k, k)).copy()
    # Fresh cache avoids reusing the split pass; keep one_hot_columns identical so norms measure the same columns.
    joined = replace(split, split=None, lineage_cache={})
    vars(joined)["one_hot_columns"] = split.one_hot_columns
    found = []
    for layout in (split, joined):
        system = block_leaves.build_factor_smooth_leaf_system(layout, W, W * z, signed=signed)
        moments, trailing = system.operator, system.leaf.trailing_root()
        penalised = balance_tree.SumToZeroPenalizedOperator.with_penalties(
            moments, np.eye(q), local
        )
        factor = balance_tree.SumToZeroTreeFactor(system, penalised)
        size = factor.shape[0]
        found.append(
            [moments.A, moments.C, moments.D, system.xtw_small, system.xtwz_small]
            + [trailing.T @ trailing, factor.solve(np.eye(size)[:, ::7]), factor.logdet()]
            + [factor.selected_inverse_diagonal(np.arange(size)), factor.coefficient_estimable()]
            + [system.leaf.tail_norms2, system.leaf.counts]
        )
    for apart, whole in zip(*found, strict=True):
        np.testing.assert_allclose(apart, whole, rtol=0, atol=1e-10 * np.max(np.abs(whole)))


@pytest.mark.parametrize("law", ["poisson", "cost"])
def test_the_structured_solver_is_no_wider_beside_many_thin_groups(law, monkeypatch):
    """Adding many curveless groups would widen structured leaf passes or signed sweeps instead of keeping their width constant."""
    widths, leaf_pass, sweep = set(), block_leaves._leaf_pass, balance_tree._signed_sweep

    def passed(layout, *args, **options):
        widths.add(("pass", layout.width))
        return leaf_pass(layout, *args, **options)

    def swept(rows, *args):
        widths.add(("stack", rows.shape[1]))
        return sweep(rows, *args)

    monkeypatch.setattr(block_leaves, "_leaf_pass", passed)
    monkeypatch.setattr(balance_tree, "_signed_sweep", swept)
    found = []
    for book, thin in ((_book(law), 5), (_with_brokers(_book(law)), 40)):
        widths.clear()
        model = _fit(book, law, direct_solve="structured")
        assert np.count_nonzero(~model.factor_smooth(NAME).table.own_curve) == thin
        found.append(set(widths))
    assert found[0] == found[1]
    assert {kind for kind, _ in found[0]} == {"pass"} | ({"stack"} if law == "cost" else set())


def test_the_structured_solver_gives_way_where_no_group_has_a_curve():
    """Forcing ``direct_solve="structured"`` when no group qualifies for a curve would raise instead of falling back cleanly to the dense solver."""
    X, y, w, _ = _book()
    kept = X.g.isin(["A", *THIN]).to_numpy()
    book = X[kept].reset_index(drop=True), y[kept], w[kept]
    model = _fit(book, direct_solve="structured")
    assert model.result.direct_backend == "gram"
    assert "qualifies for a curve" in model.result.direct_fallback_reason
    np.testing.assert_allclose(model.predict(book[0]), _fit(book).predict(book[0]), rtol=1e-9)


@pytest.mark.parametrize("curves, solver", [(6, "gram"), (12, "structured")])
def test_the_default_solver_is_the_same_beside_many_thin_groups(curves, solver):
    """``direct_solve="auto"`` would pick the wrong backend beside many curveless groups if it priced curveless level columns in the border."""
    for (X, *rest), thin in ((_book(), 5), (_with_brokers(_book()), 40)):
        if curves == 12:
            X.loc[X.g.isin([*"ABCDEF"]) & (X.index % 2 == 0), "g"] += " even"
        model = _fit((X, *rest))
        own = model.factor_smooth(NAME).table.own_curve
        assert (np.count_nonzero(own), np.count_nonzero(~own)) == (curves, thin)
        assert model.result.direct_backend == solver


def _written_out(rows, law, smoothing, ten, size=None):
    """Solve the penalised log-likelihood directly with SciPy B-splines and ``trust-exact`` as an independent oracle."""
    x, g, w = np.asarray(rows["x"], float), np.asarray(rows["g"]), np.asarray(rows["w"])
    y = np.asarray(rows["cost" if law == "cost" else "n"], float) / w
    lo, hi, own, thin = x.min(), x.max(), [*"abcd"], ["none", "one", "row", "two"]
    pad = 0.001 * (hi - lo)

    def basis(core):
        first, last = core[1] - core[0], core[-1] - core[-2]
        ends = first * np.arange(3, 0, -1), last * np.arange(1, 4)
        knots = np.r_[core[0] - ends[0], core, core[-1] + ends[1]]
        return BSpline.design_matrix(x, knots, 3).toarray()

    main = basis(np.r_[lo - pad, np.linspace(lo, hi, 6)[1:-1], hi + pad])
    curve = basis(np.linspace(lo - pad, hi + pad, 4))
    centred = np.vstack([np.eye(3), -np.ones(3)])
    which = (g[:, None] == np.array(own)) @ centred
    level = (g[:, None] == np.array(thin)).astype(float)
    design = np.hstack([main, (which[:, :, None] * curve[:, None]).reshape(len(x), -1), level])
    bend8, bend6 = (np.diff(np.eye(k), 2, axis=0) for k in (8, 6))
    penalty = np.zeros((design.shape[1],) * 2)
    penalty[:8, :8] = smoothing[0] * bend8.T @ bend8
    penalty[8:26, 8:26] = np.kron(centred.T @ centred, smoothing[1] * bend6.T @ bend6)
    penalty[26:, 26:] = ten * np.eye(4)
    #: Per-family negative log-likelihood, link-scale gradient, and link-scale Hessian at ``mu``.
    loss, slope, curvature = {
        "claims": (lambda mu: mu - y * np.log(mu), lambda mu: mu - y, lambda mu: mu),
        "cost": (
            lambda mu: 2.0 * (mu**0.5 + y * mu**-0.5),
            lambda mu: (mu - y) * mu**-0.5,
            lambda mu: 0.5 * (mu**0.5 + y * mu**-0.5),
        ),
        "overdispersed": (
            lambda mu: (y + size) * np.log(size + mu) - y * np.log(mu),
            lambda mu: (mu - y) * size / (size + mu),
            lambda mu: mu * size * (size + y) / (size + mu) ** 2,
        ),
    }[law]

    def total(b):
        return w @ loss(np.exp(design @ b)) + 0.5 * b @ penalty @ b

    def gradient(b):
        return design.T @ (w * slope(np.exp(design @ b))) + penalty @ b

    def hessian(b):
        return design.T @ ((w * curvature(np.exp(design @ b)))[:, None] * design) + penalty

    start = np.r_[np.full(8, np.log(np.average(y, weights=w))), np.zeros(design.shape[1] - 8)]
    options = {"gtol": 1e-7, "maxiter": 500}
    found = minimize(
        total, start, jac=gradient, hess=hessian, method="trust-exact", options=options
    )
    return design @ found.x


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("law", ["claims", "cost"])
def test_the_fit_is_mgcvs_and_a_general_optimisers(law, discrete):
    """Fitted link predictions, population curve, standard errors, and EDF would diverge from mgcv 1.9-5 and direct penalised likelihood optimisation."""
    stored = json.loads(MGCV.read_text())
    rows, reference = stored["rows"], stored[law]
    ten = 10.0 if law == "claims" else stored["ten_claims"]
    X = pd.DataFrame({"x": rows["x"], "g": np.array(rows["g"], dtype=object)})
    w = np.array(rows["w"])
    y = np.array(rows["n" if law == "claims" else "cost"]) / w
    given = [{"lambda_policy": LambdaPolicy.fixed(value)} for value in stored["smoothing"]]
    kind = "poisson" if law == "claims" else "cost"
    model = _fit((X, y, w), kind, main=given[0], curves=given[1], discrete=discrete)
    price, error = model.predict_link(X, se_fit=True)
    np.testing.assert_allclose(price, reference["eta"], atol=1e-8)
    np.testing.assert_allclose(error, reference["error"], rtol=1e-7)
    average = pd.DataFrame({"x": [18.0, 33.0, 48.0, 63.0, 79.0], "g": "never seen"})
    its = said_by(lambda: model.predict_link(average))[0]
    np.testing.assert_allclose(its, reference["average"], atol=1e-8)
    assert model.result.effective_df == pytest.approx(reference["edf"], rel=1e-8)
    np.testing.assert_allclose(price, _written_out(rows, law, stored["smoothing"], ten), atol=1e-6)


#: Claim counts by age for group ``"t"`` and whether it qualifies for a curve of its own.
CLAIMS = {
    "no claim": ({}, False),
    "one claim": ({40: 1}, False),
    "twelve at one age": ({40: 12}, False),
    "ten at two ages": ({30: 5, 50: 5}, False),
    "eleven at two ages": ({30: 6, 50: 5}, True),
    "three at three ages": ({30: 1, 40: 1, 50: 1}, True),
}


@pytest.mark.parametrize("cells", [False, True], ids=["a row a policy", "a row a cell"])
@pytest.mark.parametrize("case", CLAIMS)
def test_a_group_has_a_curve_from_three_ages_with_claims(case, cells):
    """Curve eligibility would misclassify sparse groups or depend on whether identical rows are aggregated into cells."""
    X, y, w, _ = _book()
    ordinary = X.g.isin([*"ABCD"]).to_numpy()
    claims, curved = CLAIMS[case]
    ages = np.tile(np.arange(20.0, 70.0), 2)
    ages = np.r_[ages, np.repeat([float(age) for age in claims], list(claims.values()))]
    own = pd.DataFrame({"x": ages, "g": "t", "w": 0.5, "n": np.arange(len(ages)) >= 100})
    rows = X[ordinary].assign(w=w[ordinary], n=(y * w)[ordinary])
    rows = pd.concat([rows, own.astype({"n": float})], ignore_index=True)
    if cells:
        rows = rows.groupby(["x", "g"], as_index=False).sum()
    fixed = {"lambda_policy": LambdaPolicy.fixed(1.0)}
    book = rows[["x", "g"]], (rows.n / rows.w).to_numpy(), rows.w.to_numpy()
    table = _fit(book, main=fixed, curves=fixed).factor_smooth(NAME).table.set_index("level")
    assert table.own_curve.to_dict() == dict.fromkeys("ABCD", True) | {"t": curved}
    assert table.claims["t"] == pytest.approx(sum(claims.values()))


@pytest.mark.parametrize(
    ("yeses", "noes", "curved"),
    [
        ([*range(20, 60)], [30, 30, 30], False),
        ([31, 47, 52], [*range(20, 60)], True),
        ([20, 25, 30, 35], [40, 45, 50, 55], False),
    ],
    ids=["noes at one age", "both at many ages", "all yeses younger than all noes"],
)
def test_a_yes_or_no_group_needs_both_answers_at_three_ages_and_overlapping(yeses, noes, curved):
    """Binary fits would grant curves to groups with sparse 0s or linearly separated outcomes, breaking book totals."""
    X, y, _, _ = _book("binomial")
    ordinary = X.g.isin([*"ABCD"]).to_numpy()
    own = pd.DataFrame({"x": np.array([*yeses, *noes], dtype=float), "g": "t"})
    X = pd.concat([X[ordinary], own], ignore_index=True)
    y = np.r_[y[ordinary], np.ones(len(yeses)), np.zeros(len(noes))]
    model = _fit((X, y, np.ones(len(y))), "binomial")
    table = model.factor_smooth(NAME).table.set_index("level")
    assert table.own_curve.to_dict() == dict.fromkeys("ABCD", True) | {"t": curved}
    assert np.sum(model.predict(X)) == pytest.approx(y.sum(), rel=1e-8)


def test_a_log_link_counts_the_rarer_answer_too():
    """A log-link binary fit would fail to drop sparse 0s or 1s symmetrically across label codings, or scale the ridge by the commoner outcome."""
    rng = np.random.default_rng(349)
    g = np.repeat(["A", "B", "C", "few", "coded"], [900, 600, 500, 40, 60])
    x, yes = rng.integers(18, 70, len(g)).astype(float), rng.random(len(g)) < 0.86
    few, coded = np.flatnonzero(g == "few"), np.flatnonzero(g == "coded")
    yes[few], yes[coded] = False, True
    x[few[:15]], yes[few[:15]], x[coded[:15]], yes[coded[:15]] = 40.0, True, 40.0, False
    X = pd.DataFrame({"x": x, "g": g.astype(object)})
    held = {"lambda_policy": LambdaPolicy.fixed(1.0)}
    for answer in (yes, ~yes):
        model = SuperGLM(
            family=Binomial(),
            link="log",
            features={"x": Spline(kind="ps", k=7, **held)},
            interactions=[FactorSmooth("x", group="g", basis="sz", k=6, **held)],
        )
        said_by(lambda: model.fit_reml(X, answer.astype(float)))
        table = model.factor_smooth(NAME).table.set_index("level")
        assert list(table.index[~table.own_curve]) == ["coded", "few"]
        rate = answer.mean()
        ten = 10.0 * rate / (1.0 - rate) / min(rate, 1.0 - rate)
        assert model._reml_lambdas[f"{NAME}:level:ten_claims"] == pytest.approx(ten)


def test_with_fewer_than_two_curves_the_term_has_levels_only():
    """When fewer than two groups qualify for curves, the model would fail to fall back to shrunk level offsets for every group with exact totals and a single reported term."""
    X, y, w, _ = _book()
    kept = X.g.isin(["A", *THIN]).to_numpy()
    X, y, w = X[kept].reset_index(drop=True), y[kept], w[kept]
    told = []
    model = _fit((X, y, w), told=told)
    assert "6 of 6 levels" in str(told[0]) and "require at least two qualifying levels" in str(
        told[0]
    )
    mu, level = np.asarray(model.predict(X)), _over_average(model, X)
    assert mu @ w == pytest.approx(y @ w, rel=1e-8)
    for group in ("A", *THIN):
        own = (X.g == group).to_numpy()
        assert np.ptp(level[own]) < 1e-9
        assert (w * (y - mu))[own].sum() == pytest.approx(10.0 * level[own][0], abs=1e-5)
    found = model.factor_smooth(NAME)
    assert not found.table.own_curve.any() and found.lambdas == {}
    assert found.effective_df == pytest.approx(model._group_edf[NAME])
    assert [term for term in model.term_importance(X).term] == ["x", NAME]


def test_two_curves_on_one_group_share_its_level():
    """Two ``sz`` terms on one group column would double-penalise a group curveless in both or drop a group's qualifying curve on the second variable."""
    X, y, w, _ = _book()
    X["z"] = np.random.default_rng(5).integers(0, 40, len(X)) / 40.0
    oldest = np.flatnonzero(X.g == "oldest")
    X.loc[oldest[8:16], "z"], X.loc[oldest[:8], "z"] = 0.9, np.arange(8) / 8.0
    second = FactorSmooth("z", group="g", basis="sz", k=6)
    model = _fit((X, y, w), also=[second])
    mu, level = np.asarray(model.predict(X)), _over_average(model, X)
    assert mu @ w == pytest.approx(y @ w, rel=1e-8)
    curves = {name: model.factor_smooth(name).table.set_index("level") for name in (NAME, "z:g:sz")}
    assert not curves[NAME].own_curve["oldest"] and curves["z:g:sz"].own_curve["oldest"]
    for thin in ("none", "row", "one"):
        own = (X.g == thin).to_numpy()
        assert np.ptp(level[own]) < 1e-9
        assert (w * (y - mu))[own].sum() == pytest.approx(10.0 * level[own][0], abs=1e-5)


def test_a_rule_on_the_main_curve_holds_for_every_thin_group():
    """A monotonicity constraint on the main curve would fail to hold for the population curve or for curveless sparse groups."""
    X, y, w, _ = _book()
    model = _fit((X, y, w), main={"constraint": Constraint.fit.increasing})
    ages = np.arange(18.0, 81.0)
    for group in ("never seen", *THIN):
        price = said_by(lambda g=group: model.predict_link(pd.DataFrame({"x": ages, "g": g})))[0]
        assert np.all(np.diff(price) >= -1e-6)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_a_book_without_a_thin_group_is_fitted_as_before(discrete, monkeypatch):
    """Pin that models where every group qualifies for a curve match the unconstrained fit bit for bit."""
    from superglm import dm_builder

    X, y, w, _ = _book()
    kept = X.g.isin([*"ABCDEF"]).to_numpy()
    book = X[kept].reset_index(drop=True), y[kept], w[kept]
    prices = _fit(book, discrete=discrete).predict(book[0])
    monkeypatch.setattr(dm_builder, "_level_claims", lambda *args: None, raising=False)
    np.testing.assert_array_equal(prices, _fit(book, discrete=discrete).predict(book[0]))


def test_reports_count_and_list_the_term_once():
    """Summaries, factor-smooth tables, importance, EDF totals, or AIC parameter counts would split curveless levels into a duplicate term or leave standard errors blank."""
    X, y, w, claims = _book()
    model = _fit((X, y, w))
    found = model.factor_smooth(NAME)
    table = found.table.set_index("level")
    for column, of in (("count", np.ones(len(X))), ("fit_weight", w), ("claims", claims)):
        expected = pd.Series(of).groupby(X.g.to_numpy()).sum()
        np.testing.assert_allclose(table[column], expected[table.index], rtol=1e-12)
    level = pd.Series(_over_average(model, X)).groupby(X.g.to_numpy()).first()
    np.testing.assert_allclose(table.effect[[*THIN]], level[[*THIN]], atol=1e-9)
    assert table.loc[[*"ABCDEF"], ["effect", "posterior_se"]].isna().all(axis=None)
    curves = found.curves.groupby("level")
    np.testing.assert_allclose(curves.posterior_se.first()[[*THIN]], table.posterior_se[[*THIN]])
    assert np.all(table.posterior_se[[*THIN]] < 1.0 / np.sqrt(10.0))
    assert found.diagnostics["thin_levels"] == sorted(THIN)
    assert found.effective_df == pytest.approx(table.effective_df.sum())
    assert set(model._group_edf) == {"x", NAME}
    assert sum(model._group_edf.values()) + 1.0 == pytest.approx(model.result.effective_df)
    assert list(model.term_importance(X).term) == ["x", NAME]
    checks = said_by(lambda: model.metrics(X, y, sample_weight=w))[0]
    assert all(np.isfinite(errors).all() for errors in checks.coefficient_se.values())
    assert checks.leverage.sum() == pytest.approx(model.result.effective_df)
    text = str(model.summary())
    assert text.count(NAME) == 2 and text.count(f"{len(table)} levels") == 1  # Heading and row.
    assert set(counted_parameters(model).smoothing) == {"x", f"{NAME}:wiggle"}


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("law", ["overdispersed", "cost"])
def test_superlss_thin_groups_meet_their_own_equation_for_the_mean(law, discrete):
    """In ``SuperLSS``, sparse groups would miss their flat ratio to the average curve or use the wrong family-scaled ten-claim ridge."""
    X, y, w, claims = book = _book(law)
    model = _lss(book, law, discrete=discrete)
    mu, second = said_by(lambda: model.predict_parameters(X))[0].to_numpy()[:, :2].T
    if law == "cost":
        power = model.predict_parameters(X.iloc[:1])["power"].iloc[0]
        total, score, ten = y @ w, w * (y - mu) * mu ** (1.0 - power) / second, 5.0
    else:
        mean = claims.mean()
        total, w = claims.sum(), np.ones(len(y))
        size = mean**2 / (np.mean((claims - mean) ** 2) - mean)
        score, ten = (claims - mu) * second / (second + mu), 10.0 * size / (size + mean)
    assert mu @ w == pytest.approx(total, rel=0.08 if law == "cost" else 0.01)
    level = _over_average(model, X)
    for thin in THIN:
        own = (X.g == thin).to_numpy()
        assert np.ptp(level[own]) < 1e-9
        assert score[own].sum() == pytest.approx(ten * level[own][0], abs=1e-3 * ten, rel=0.02)
    assert model._require_fitted().result.converged


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_superlss_is_a_general_optimisers_fit(discrete):
    """``SuperLSS`` log-mean predictions beside sparse groups would disagree with direct optimisation of the negative binomial penalised likelihood."""
    stored = json.loads(MGCV.read_text())
    X = pd.DataFrame({"x": stored["rows"]["x"], "g": np.array(stored["rows"]["g"], dtype=object)})
    rng, claims = np.random.default_rng(2), np.array(stored["rows"]["n"], dtype=float)
    ordinary = X.g.isin([*"abcd"]).to_numpy()
    claims[ordinary] = rng.poisson(0.6 * rng.gamma(1.0, 1.0, ordinary.sum()))
    model = _lss((X, None, None, claims), given=stored["smoothing"], discrete=discrete)
    size = model.predict_parameters(X)["theta"].iloc[0]
    ten = model._require_fitted().lambdas[f"mean:{NAME}:level#ten_claims"]
    rows = {**stored["rows"], "n": claims, "w": np.ones(len(X))}
    expected = _written_out(rows, "overdispersed", stored["smoothing"], ten, size)
    np.testing.assert_allclose(model.predict_link(X)["mean"], expected, atol=1e-5)


def test_superlss_a_curve_off_the_mean_takes_more_than_ten_claims():
    """A group with three claims at three ages would keep an unstable overdispersion curve instead of dropping to a level offset with fixed weight 10."""
    X, y, w, claims = _book("overdispersed", n=1200)
    few = np.flatnonzero(X.g == "none")
    X.loc[few[:3], "x"], claims[few[:3]] = [30.0, 45.0, 60.0], 1.0
    model = _lss((X, y, w, claims), both=True)
    apart = {name: _over_average(model, X, name) for name in ("mean", "theta")}
    assert np.ptp(apart["mean"][few]) > 1e-3 and np.ptp(apart["theta"][few]) < 1e-9
    for own in ((X.g == thin).to_numpy() for thin in ("row", "one", "oldest", "two ages")):
        assert np.ptp(apart["mean"][own]) < 1e-9 and np.ptp(apart["theta"][own]) < 1e-9
    assert model._require_fitted().lambdas[f"theta:{NAME}:level#ten_claims"] == 10.0


@pytest.mark.parametrize("curves", [6, 1])
def test_superlss_a_group_without_a_curve_on_the_mean_has_none_on_the_overdispersion(curves):
    """A group curveless on the mean would retain an overdispersion curve on another variable and drift jointly with the mean level."""
    rng, (X, *_) = np.random.default_rng(16), _book()
    X["z"] = rng.integers(0, 20, len(X)).astype(float)
    X = X[X.g.isin([*"ABCDEF"[:curves], "none"])].reset_index(drop=True)
    claims = rng.poisson(0.6 * rng.gamma(1.0, 1.0, len(X))).astype(float)
    few = np.flatnonzero(X.g == "none")
    claims[few], claims[few[:13]] = 0.0, 1.0
    X.loc[few[:13], "x"], X.loc[few[:13], "z"] = 30.0, np.arange(13.0)
    family, held = NegativeBinomialLS(), {"lambda_policy": LambdaPolicy.fixed(2.0)}

    def terms(name):
        curves = FactorSmooth(name, group="g", basis="sz", k=6, **held)
        return s(name, kind="ps", k=8, **held), interaction(curves)

    model = SuperLSS(family, family.mean(*terms("x")), family.theta(*terms("z")))
    said_by(lambda: model.fit(X, claims))
    assert model._require_fitted().result.converged
    apart = _over_average(model, X, "theta")
    for group in ("none", "A") if curves == 1 else ("none",):
        assert np.ptp(apart[(X.g == group).to_numpy()]) < 1e-9
    size = model.predict_parameters(X)["theta"]
    assert 1e-2 < size.min() and size.max() < 1e3


@pytest.mark.parametrize("side", ["right", "left"])
def test_superlss_claims_cut_at_a_limit_carry_no_curve(side):
    """A group whose rows are all left- or right-censored would keep an unbounded curve instead of a shrunk level offset."""
    X, y, w, claims = _book("overdispersed")
    kept = np.delete(np.arange(len(X)), np.flatnonzero(X.g == "none")[60:])
    X, claims = X.iloc[kept].reset_index(drop=True), claims[kept]
    cut, seen = (np.flatnonzero(X.g == group) for group in ("none", "oldest"))
    claims[cut], claims[seen] = 1.0, 0.0
    X.loc[seen[:3], "x"], claims[seen[:3]] = [30.0, 45.0, 60.0], 1.0
    limits = np.full(len(X), "none", dtype=object)
    limits[cut] = side
    family, held = NegativeBinomialLS(), {"lambda_policy": LambdaPolicy.fixed(2.0)}
    curves = interaction(FactorSmooth("x", group="g", basis="sz", k=6, **held))
    model = SuperLSS(family, family.mean(s("x", kind="ps", k=8, **held), curves), family.theta())
    said_by(lambda: model.fit(X, claims, censored=limits))
    assert model._require_fitted().result.converged
    level = _over_average(model, X)
    assert np.ptp(level[cut]) < 1e-9 and np.ptp(level[seen]) > 1e-3


@pytest.mark.pins_behaviour
def test_superlss_reports_the_term_once_and_takes_lambdas_of_another_book():
    """Pins summary rows and warm-start lambdas across datasets with different sparse groups.

    ``SuperLSS.summary()`` would miscount curved vs curveless levels, expose the fixed ridge as a
    smoothing parameter, or reject warm-start lambdas from a dataset with different sparse groups;
    refits are compared under ``fit`` because ``fit_reml`` estimates the unpenalised size on LAML.
    """
    X, y, w, claims = book = _book("overdispersed")
    ordinary = X.g.isin([*"ABCDEF"]).to_numpy()
    without = X[ordinary].reset_index(drop=True), y[ordinary], w[ordinary], claims[ordinary]
    model = _lss(book)
    few = X.g.isin(["A", *THIN]).to_numpy()
    none = _lss((X[few].reset_index(drop=True), y[few], w[few], claims[few]))
    for one, *told in (
        (none, "0 curves", "6 levels without"),
        (model, "6 curves", "5 levels without"),
    ):
        table = said_by(one.summary)[0]
        assert list(table.term) == ["(intercept)", "x", NAME, "(intercept)"]
        assert np.isfinite(table.p_value.iloc[2])
        assert all(words in " ".join(str(table).split()) for words in told)
    fitted = model._require_fitted()
    assert f"mean:{NAME}:level#ten_claims" in fitted.lambdas
    assert table.edf.sum() == pytest.approx(np.trace(np.asarray(fitted.inference.influence)))
    assert table["lambda"].iloc[2] == fitted.lambdas[f"mean:{NAME}#wiggle"]
    fewer = _lss(without, lambdas=fitted.lambdas)
    assert set(fewer._require_fitted().lambdas) == {"mean:x#wiggle", f"mean:{NAME}#wiggle"}
    again = _lss(book, lambdas=fewer._require_fitted().lambdas)
    same = _lss(book, lambdas=fitted.lambdas)
    np.testing.assert_allclose(again.predict(X), same.predict(X), rtol=1e-5)
    np.testing.assert_allclose(again.predict(X), model.predict(X), rtol=1e-2)


@pytest.mark.parametrize("kind", ["SuperGLM", "SuperLSS"])
def test_a_search_starts_from_the_smoothing_of_a_book_with_thin_groups(kind):
    """Warm-starting REML from a prior fit's smoothing map containing ``ten_claims`` keys would warn or fail when the new book has no curveless groups."""
    X, y, w, claims = book = _book("overdispersed")
    ordinary = X.g.isin([*"ABCDEF"]).to_numpy()
    month = X[ordinary].reset_index(drop=True), y[ordinary], w[ordinary], claims[ordinary]
    if kind == "SuperGLM":
        last, cold, told = _fit(book, "overdispersed"), _fit(month, "overdispersed"), []
        start = last.reml_diagnostics()["lambdas"]
        assert f"{NAME}:level:ten_claims" in start
        warm, told = said_by(
            lambda: cold.clone_unfitted().fit_reml(
                *month[:2], sample_weight=month[2], lambda2_init=start
            )
        )
        given = {"x": 2.0, f"{NAME}:level:ten_claims": 10.0}
        assert said_by(lambda: _start_map(given, (), ["x"])) == ({}, [])
    else:
        last, cold = _lss(book), _lss(month)
        start = last.smoothing_parameters_
        assert f"mean:{NAME}:level#ten_claims" in start
        warm, told = said_by(
            lambda: unfitted_clone(cold).fit_reml(month[0], month[3], lambdas=start)
        )
    assert told == []
    np.testing.assert_allclose(warm.predict(month[0]), cold.predict(month[0]), rtol=1e-3)


def test_a_splice_starts_from_the_smoothing_of_a_book_with_thin_groups():
    """``Splice.lambdas_`` would leak ``ten_claims`` entries or refuse a saved smoothing map carrying them when refitted on a book without sparse groups."""
    rng = np.random.default_rng(5)
    g = np.repeat(np.array([*"ABCD", "none", "one"], dtype=object), [500] * 4 + [30, 30])
    X = pd.DataFrame({"x": rng.integers(18, 80, len(g)).astype(float), "g": g})
    above = rng.random(len(g)) < 0.1 + 0.002 * (X.x - 18.0)
    above[g == "none"] = False
    above[np.flatnonzero(g == "one")[1:]] = False
    y = np.where(above, 1000.0 + rng.exponential(500.0, len(g)), rng.uniform(100.0, 990.0, len(g)))
    body, tail = GammaLS(), GeneralizedParetoLSS()
    curves = s("x", kind="ps", k=8), interaction(FactorSmooth("x", group="g", basis="sz", k=5))

    def splice(rows, method="fit_reml", **given):
        model = Splice.from_models(
            body=SuperLSS(body, body.mean(), body.scale()),
            tail=SuperLSS(tail, tail.scale(), tail.shape()),
            exceedance=SuperGLM(family="binomial", terms=[*curves]),
            threshold=1000.0,
        )
        frame = X[rows].reset_index(drop=True)
        return said_by(lambda: getattr(model, method)(frame, y[rows], **given))[0]

    last = splice(np.ones(len(g), dtype=bool))
    assert last.exceedance_._interaction_specs[NAME]._curveless == (4, 5)
    assert set(last.lambdas_) == {"exceedance.x", f"exceedance.{NAME}:wiggle"}
    given = last.lambdas_ | {f"exceedance.{NAME}:level:ten_claims": 10.0}
    ordinary = ~np.isin(g, ["none", "one"])
    assert set(splice(ordinary, lambdas=given).lambdas_) == set(last.lambdas_)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("law", ["overdispersed", "gamma"])
def test_superlss_a_book_without_a_thin_group_is_fitted_as_before(law, monkeypatch):
    """Pin that ``SuperLSS`` fits with no sparse groups match the unconstrained fit bit for bit."""
    if law == "gamma":
        family, X, y, kept = _amounts(law)
        X = X[kept].reset_index(drop=True)
        fit = partial(_severity, family, X, y[kept])
    else:
        X, *columns = _book(law)
        kept = X.g.isin([*"ABCDEF"]).to_numpy()
        X = X[kept].reset_index(drop=True)
        fit = partial(_lss, (X, *(column[kept] for column in columns)))
    prices = fit().predict(X)
    monkeypatch.setattr("superglm.distributional.model.level_claims", lambda *a: {}, raising=False)
    np.testing.assert_array_equal(prices, fit().predict(X))


def _amounts(law):
    """Build a 1,500-row gamma or normal dataset with eight full groups, a one-row group, and a single-x group."""
    rng = np.random.default_rng(0)
    g, x = rng.integers(0, 8, 1500), rng.integers(0, 21, 1500).astype(float)
    mean = np.exp(0.5 - 0.03 * x + 0.2 * np.cos(g) + 0.01 * (g % 3 - 1) * x)
    y = (
        mean * rng.gamma(3.0, 1.0 / 3.0, 1500)
        if law == "gamma"
        else mean + rng.normal(0, 0.4, 1500)
    )
    names = g.astype(str).astype(object)
    names[0], names[1:5], x[1:5] = "row", "age", 6.0
    X = pd.DataFrame({"x": x, "g": names})
    return GammaLS() if law == "gamma" else GaussianLS(), X, y, ~X.g.isin(["row", "age"]).to_numpy()


def _severity(family, X, y, *, both=False, told=None, **rows):
    """Fit a ``SuperLSS`` severity model with ``sz`` curves on the location (and scale when ``both`` is True)."""
    terms = s("x", kind="ps", k=8), interaction(FactorSmooth("x", group="g", basis="sz", k=5))
    first = getattr(family, family.parameters[0].name)
    model = SuperLSS(family, first(*terms), family.scale(*(terms if both else ())))
    fitted, seen = said_by(lambda: model.fit_reml(X, y, **rows))
    if told is not None:
        told.extend(seen)
    return fitted


@pytest.mark.parametrize("law", ["gamma", "normal"])
def test_superlss_a_severity_group_at_one_age_keeps_a_free_level(law):
    """In ``SuperLSS`` severity fits, single-x groups would fail to converge, distort ordinary groups, or warn again at ``predict()`` instead of keeping an unpenalised level offset."""
    family, X, y, ordinary = _amounts(law)
    told = []
    model, without = _severity(family, X, y, told=told), _severity(family, X[ordinary], y[ordinary])
    name = family.parameters[0].name
    assert model._require_fitted().smoothing.converged
    apart = (model.predict_link(X) - without.predict_link(X))[name].to_numpy()[ordinary]
    assert np.ptp(apart) < 0.01
    mu, ages = model.predict(X), pd.DataFrame({"x": np.arange(21.0)})
    left = y / mu - 1.0 if law == "gamma" else y - mu
    for group in ("row", "age"):
        assert left[(X.g == group).to_numpy()].sum() == pytest.approx(0.0, abs=1e-6)
        assert np.ptp(_over_average(model, ages.assign(g=group), name)) < 1e-9
    [said] = told
    assert type(said) is UserWarning and "'age', 'row'" in str(said)
    assert said_by(lambda: model.predict(X))[1] == []


@pytest.mark.parametrize("law", ["gamma", "normal"])
def test_superglm_a_severity_group_at_one_age_keeps_a_free_level(law):
    """A one-row group in an unbounded ``SuperGLM`` continuous fit (Gaussian or Gamma) would otherwise keep an unsupported curve instead of sharing the average curve plus a level offset as in ``SuperLSS``."""
    _, X, y, _ = _amounts(law)
    terms = [
        s("x", kind="ps", k=8, extrapolation="extend"),
        interaction(FactorSmooth("x", group="g", basis="sz", k=5)),
    ]
    model = SuperGLM(family="gamma" if law == "gamma" else "gaussian", terms=terms)
    _, said = said_by(lambda: model.fit_reml(X, y))
    ages = pd.DataFrame({"x": [5.0, 20.0, 21.0, 24.0]})
    family = GammaLS() if law == "gamma" else GaussianLS()
    first = getattr(family, family.parameters[0].name)
    lss = SuperLSS(family, first(*terms), family.scale()).fit_reml(X, y)
    for group in ("3", "row", "age"):
        prices = (m.predict(ages.assign(g=group)) for m in (model, lss))
        np.testing.assert_allclose(*prices, rtol=0.02)
    assert ["'age', 'row'" in str(notice) for notice in said] == [True]


def test_a_rule_holds_beside_groups_of_one_claim():
    """Under a monotone rule on the main spline, one-row ``sz`` groups would otherwise carry unpenalised lines that satisfy the rule for the whole term while well-populated groups still fall."""
    rng = np.random.default_rng(5)
    x, g = rng.uniform(0.0, 20.0, 3000), rng.integers(2, 10, 3000)
    y = rng.gamma(2.0, np.exp(0.9 * np.sin(x / 5.0) - 0.03 * x) / 2.0)
    x[:2], g[:2], y[:2] = [3.0, 17.0], [0, 1], 0.4
    terms = [
        s("x", kind="ps", k=8, constraint=Constraint.fit.increasing),
        interaction(FactorSmooth("x", group="g", basis="sz", k=6)),
    ]
    model = SuperGLM(family="gamma", terms=terms)
    said_by(lambda: model.fit_reml(pd.DataFrame({"x": x, "g": g.astype(str)}), y))
    ages = pd.DataFrame({"x": np.linspace(0.0, 20.0, 81)})
    average = np.mean([np.log(model.predict(ages.assign(g=str(k)))) for k in range(2, 10)], axis=0)
    assert np.max(np.maximum.accumulate(average) - average) < 0.01


def test_superlss_a_severity_group_at_one_age_has_a_weight_of_ten_on_the_scale():
    """On a severity scale predictor, a one-row group without a ridge would collapse the scale instead of shrinking under fixed weight 10."""
    family, X, y, _ = _amounts("normal")
    model = _severity(family, X, y, both=True)
    level = _over_average(model, X, "scale")
    mu, scale = model.predict_parameters(X).to_numpy().T
    told = np.exp(model.predict_link(X)["scale"].to_numpy()) / scale
    for group in ("row", "age"):
        own = (X.g == group).to_numpy()
        score = np.sum((((y - mu) / scale) ** 2 - 1.0)[own] * told[own])
        assert score == pytest.approx(10.0 * level[own][0], abs=1e-4)
    assert level[0] == pytest.approx(-0.1 * told[0], abs=1e-5) and told[0] > 0.9


def test_superlss_a_severity_group_whose_only_amount_is_cut_at_a_limit_is_pulled():
    """A severity group whose only observation is right-censored would diverge under an unpenalised level instead of shrinking under weight 10."""
    family, X, y, _ = _amounts("gamma")
    y[0] *= 0.5
    cut = np.where(np.arange(len(y)) == 0, "right", "none")
    model = _severity(family, X, y, censored=cut)
    assert model._require_fitted().smoothing.converged
    assert 0.0 < _over_average(model, X.iloc[:1])[0] < 0.2
    four = (X.g == "age").to_numpy()
    assert np.sum(y[four] / model.predict(X[four])) == pytest.approx(4.0, abs=1e-6)


def test_superlss_a_severity_group_whose_amounts_are_all_cut_has_no_curve():
    """A severity group with right-censored rows at multiple ages would keep an unbounded curve instead of a shrunk level offset."""
    family, X, y, _ = _amounts("gamma")
    four = (X.g == "age").to_numpy()
    X.loc[four, "x"] = [2.0, 6.0, 11.0, 17.0]
    model = _severity(family, X, y, censored=np.where(four, "right", "none"))
    assert model._require_fitted().smoothing.converged
    level = _over_average(model, X)[four]
    assert np.ptp(level) < 1e-9 and 0.0 < level[0] < 1.0


@pytest.mark.parametrize("law", ["poisson", "binomial", "cost", "overdispersed"])
def test_one_warning_at_the_fit_names_the_groups_without_a_curve(law):
    """The fit warning would omit sparse group counts, weight shares, expected counts for all-zero groups, or remedies, or repeat warnings on ``predict()`` and ``summary()``."""
    X, y, w, claims = book = _book(law)
    told = []
    model = _lss(book, told=told) if law == "overdispersed" else _fit(book, law, told=told)
    [said] = told
    assert isinstance(said, SeparationWarning)
    exposure = np.ones(len(y)) if law == "overdispersed" else w
    number = (claims > 0).astype(float) if law == "cost" else claims
    none, thin = (X.g == "none").to_numpy(), X.g.isin([*THIN]).to_numpy()
    due = exposure[none].sum() * number.sum() / exposure[~none].sum()
    share = exposure[thin].sum() / exposure.sum()
    term = f"'mean:{NAME}'" if law == "overdispersed" else f"'{NAME}'"
    listed = f"('none' (every response 0, {due:.0f} expected), 'oldest', 'two ages', 'one', 'row')"
    for fact in (
        f"{term}: 5 of 11 levels of 'g', {share:.1%} of total weight {listed}",
        "drop its rows",
        "select=True",
        "RandomEffect()",
        "cross-validation, not AIC",
    ):
        assert fact in str(said)
    assert "offset" not in str(said)
    reads = [lambda: model.predict(X), lambda: model.predict(X.assign(g="never seen"))]
    reads.append(
        lambda: str(model.summary(X_train=X) if law == "overdispersed" else model.summary())
    )
    assert [said_by(read)[1] for read in reads] == [[], [], []]


def _with_brokers(book):
    """Split the ``"none"`` group in ``book`` into 36 small claimless brokers."""
    X = book[0].copy()
    none = np.flatnonzero(X.g == "none")
    X.loc[none, "g"] = [f"broker {i % 36}" for i in range(len(none))]
    return X, *book[1:]


def test_the_warning_names_ten_groups_and_counts_the_rest():
    """With 40 sparse groups, the warning would print every name instead of capping at ten, refuse under ``separation="error"``, or vary when weight enters as an offset."""
    X, y, w, claims = book = _with_brokers(_book())
    told = {"warn": [], "error": [], "ignore": []}
    for mode, seen in told.items():
        _fit(book, separation=mode, told=seen)
    [said], [refused] = map(str, told["warn"]), map(str, told["error"])
    assert said.count("'broker ") == 7 and "'row'" not in said and " and 30 more)" in said
    assert "40 of 46 levels of 'g'" in said
    assert refused == said and told["ignore"] == []
    model = SuperGLM(
        family="poisson",
        features={"x": Spline(kind="ps", k=8)},
        interactions=[FactorSmooth("x", group="g", basis="sz", k=6)],
    )
    offset = said_by(lambda: model.fit_reml(X, claims, offset=np.log(w)))[1]
    assert [str(message) for message in offset] == [said]


@pytest.mark.parametrize("law", ["poisson", "binomial"])
def test_the_warning_counts_the_curves_on_ten_claims_or_fewer(law):
    """The warning would fail to flag curved groups fitted on ten or fewer events (or rarer binary outcomes) or omit the pointer to ``factor_smooth(name).table``."""
    X, y, w, claims = _book(law)
    rows = np.flatnonzero(X.g == "F")
    claims[rows] = 0.0
    X.loc[rows[:4], "x"], claims[rows[:4]] = [25.0, 40.0, 55.0, 70.0], 1.0
    told, y = [], claims / w if law == "poisson" else 1.0 - claims
    model = _fit((X, y, w), law, told=told)
    share = w[rows].sum() / w.sum()
    [said] = map(str, told)
    assert f"; 1 of the other 6 kept a curve on a count of 10 or fewer ({share:.1%} of" in said
    assert "factor_smooth(name).table" in said
    table = model.factor_smooth(NAME).table.set_index("level")
    assert table.claims["F"] == pytest.approx(w[rows] @ y[rows]) and table.own_curve["F"]


@pytest.mark.parametrize("kind", ["SuperGLM", "SuperLSS"])
def test_one_warning_names_a_factor_that_the_groups_lie_in(kind):
    """A ``Categorical`` main term constant within every ``sz`` group would go unwarned, or falsely warn when crossing groups, penalised by ``select=True``, or fitted as ``RandomEffect``."""
    X, y, w, claims = _book()
    X["area"] = np.where(X.g.isin([*"ABC", "none", "row"]), "north", "south").astype(object)
    X["crossing"] = np.where(np.arange(len(X)) % 2, "a", "b").astype(object)

    def said(factor, term, select=False):
        curves = FactorSmooth("x", group="g", basis="sz", k=6, select=select)
        if kind == "SuperGLM":
            model = SuperGLM(
                family="poisson",
                features={"x": Spline(kind="ps", k=8), factor: term()},
                interactions=[curves],
            )
        else:
            family, made = NegativeBinomialLS(), {Categorical: cat, RandomEffect: re}
            parts = s("x", kind="ps", k=8), made[term](factor), interaction(curves)
            model = SuperLSS(family, family.mean(*parts), family.theta())
        fitted, told = said_by(lambda: model.fit_reml(X, claims))
        assert said_by(lambda: fitted.predict(X))[1] == []
        return [str(m) for m in told if isinstance(m, FactorSmoothGroupTermWarning)]

    [once] = said("area", Categorical)
    name = f"'{NAME}'" if kind == "SuperGLM" else f"'mean:{NAME}'"
    assert f"'area' beside {name} by 'g'" in once and "select=True" in once
    assert said("crossing", Categorical) == []
    assert said("area", Categorical, select=True) == said("area", RandomEffect) == []


def test_one_warning_covers_two_terms_and_a_power_search():
    """Multiple ``sz`` terms would emit separate warnings or exceed ten listed names, and discarded ``estimate_p`` fits would spam duplicate warnings."""
    X, y, w, claims = _with_brokers(_book("cost"))
    X["z"] = np.random.default_rng(3).uniform(size=len(X))
    told = []
    _fit((X, y, w, claims), "cost", also=[FactorSmooth("z", group="g", basis="sz", k=6)], told=told)
    [said] = map(str, told)
    assert "'x:g:sz': 40 of 46" in said and "'z:g:sz': 38 of 46" in said
    assert " and 35 more)" in said and " and 33 more)" in said
    model = SuperGLM(
        family=Tweedie(p=1.5),
        features={"x": Spline(kind="ps", k=8)},
        interactions=[FactorSmooth("x", group="g", basis="sz", k=6)],
    )
    search = partial(model.estimate_p, fit_mode="reml", p_bounds=(1.2, 1.5), xatol=0.05)
    [once] = said_by(lambda: search(X, y, sample_weight=w))[1]
    assert "'x:g:sz': 40 of 46" in str(once)


def test_a_rule_put_on_after_the_fit_keeps_the_total_and_one_deviance():
    """Post-fit monotonicity repair on the main curve beside sparse groups would break the training claim total or leave ``result.deviance`` inconsistent with ``metrics()``."""
    X, y, w, claims = book = _book()
    model = _fit(book, main={"constraint": Constraint.postfit.increasing})
    ages = pd.DataFrame({"x": np.linspace(18.0, 80.0, 63), "g": "never seen"})
    assert np.min(np.diff(model.predict(ages))) < 0.0
    model.apply_shape_postfit(X, sample_weight=w)
    assert np.min(np.diff(model.predict(ages))) > -1e-12
    mu = model.predict(X)
    assert mu @ w == pytest.approx(claims.sum(), rel=1e-8)
    deviance = 2.0 * w @ (xlogy(y, y / mu) - y + mu)
    checks = model.metrics(X, y, sample_weight=w)
    assert [model.result.deviance, checks.deviance] == pytest.approx([deviance] * 2, rel=1e-10)


@pytest.mark.parametrize("kind", ["SuperGLM", "SuperLSS"])
def test_the_editor_draws_a_level_and_lists_the_term_once(kind):
    """The editor would misdraw curveless groups, report the fixed ten-claim ridge as the term's smoothing, or fail to mark straight lines as ``simplest``."""
    lss = kind == "SuperLSS"
    X, y, w, claims = book = _book("overdispersed" if lss else "poisson")
    model = _lss(book) if lss else _fit(book)
    rows = (X, claims, np.ones(len(X)), None) if lss else (X, y, w)
    session = said_by(lambda: edit(model, train_data=rows))[0]
    name = f"mean:{NAME}" if lss else NAME
    assert [*session.terms] == ["mean:x" if lss else "x"]
    view, main = interaction_views(session)[name], next(iter(session.terms.values()))
    curve = np.interp(view["x"], main.x, main.original_log_effect)
    drawn = dict(zip(view["bands"], np.log(view["series"]), strict=True))
    apart = {}
    for group, line in drawn.items():
        price = model.predict(pd.DataFrame({"x": view["x"], "g": group}))
        apart[group] = np.log(price) - curve - line
    assert np.ptp([*apart.values()]) < 1e-9
    assert max(np.ptp(drawn[group]) for group in THIN) < 1e-12
    lambdas = model._require_fitted().lambdas if lss else model._reml_lambdas
    cell = fit_trace(model, fit_id="1", label="")["terms"][name]
    assert cell["lambda"] == lambdas[f"{name}#wiggle" if lss else f"{name}:wiggle"]
    assert cell["shape"] == "simplest" and 10.0 < cell["edf"] < 10.0 + len(THIN)
