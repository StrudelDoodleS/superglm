"""Row quadratic forms of a nested factor on grouped designs and adjoint order-2 REML traces."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    FactorSmooth,
    LambdaPolicy,
    Numeric,
    RandomEffect,
    Spline,
    SuperGLM,
)
from superglm.group_matrix import FactorSmoothGroupMatrix, SparseSSPGroupMatrix
from superglm.reml import direct, w_derivatives
from superglm.reml.identified import nested_leaf_rows
from superglm.reml.penalty_algebra import penalty_component_dense_matrix
from superglm.reml.w_derivatives import compute_d2W_deta2, compute_dW_deta
from superglm.solvers._structured import row_forms, selection
from superglm.solvers._structured.nested import NestedSchurFactor, ProfiledNestedSchurFactor
from superglm.solvers.centered_system import (
    augmented_rows,
    grouped_augmented_row_quadratic_forms,
)


def _frame(n: int = 700, seed: int = 11) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    group, cover = rng.integers(0, 24, n), rng.integers(0, 4, n)
    frame = pd.DataFrame(
        {
            "x": rng.uniform(0.0, 1.0, n),
            "z": rng.normal(size=n),
            "far": 1e6 + rng.normal(size=n),
            "year": rng.integers(1990, 2010, n).astype(float),
            "few": rng.choice(["a", "b", "c"], n),
            "region": [f"r{code % 5}" for code in group],
            "group": [f"g{code}" for code in group],
            "cover": [f"c{code}" for code in cover],
            "both": [f"g{a}|c{b}" for a, b in zip(group, cover)],
            "crossed": rng.choice([f"h{i}" for i in range(6)], n),
        }
    )
    eta = 0.2 + np.sin(4 * frame["x"]) + rng.normal(0, 0.4, 24)[group]
    weight = np.where(rng.random(n) < 0.1, 0.0, rng.uniform(0.3, 2.0, n))
    return frame, rng.poisson(np.exp(eta)).astype(float), weight


@pytest.fixture(autouse=True)
def _small_models_keep_the_nested_factor(monkeypatch):
    """Relax stacked thresholds so ``auto`` eliminates a random effect on small curve fixtures."""
    monkeypatch.setattr(selection, "_AUTO_MIN_STACKED_WIDTH", 0)
    monkeypatch.setattr(selection, "_AUTO_MIN_BINNED_STACKED_WIDTH", 0)
    monkeypatch.setattr(selection, "_AUTO_MAX_STACKED_COST_RATIO", np.inf)


def _curve(name: str, basis: str = "fs") -> FactorSmooth:
    return FactorSmooth(name, group="cover", basis=basis, k=5)


_NESTED = {"group": RandomEffect(), "both": RandomEffect()}
# Each entry is (features, interactions); each border holds the column type its name describes.
_BORDERS = {
    "spline": ({"x": Spline(k=6), "both": RandomEffect()}, []),
    "categorical": ({"few": Categorical(), "crossed": RandomEffect(), **_NESTED}, []),
    "repeated values": ({"year": Spline(k=6), "region": RandomEffect(), **_NESTED}, []),
    "far column": ({"far": Numeric(), "z": Numeric(), **_NESTED}, []),
    "factor smooths": ({"x": Spline(k=6), **_NESTED}, [_curve("x"), _curve("z")]),
    "sum to zero": (
        {"x": Spline(k=6), "z": Spline(k=6), **_NESTED},
        [_curve("x", "sz"), _curve("z", "sz")],
    ),
    "one curve per level": ({"x": Spline(k=6), "both": RandomEffect()}, [_curve("x", "sz")]),
    "surface": ({"x": Spline(k=5), "z": Spline(k=5), **_NESTED}, [("x", "z")]),
}


def _last_correction(monkeypatch, border: str, *, discrete=False, order=1, **options):
    """Fit a REML model and return recorded ``reml_w_correction`` calls alongside the model."""
    features, interactions = _BORDERS[border]
    frame, y, weight = _frame()
    seen: list = []
    original = direct.reml_w_correction

    def recorded(*args, **kwargs):
        seen.append((args, dict(kwargs)))
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(direct, "reml_w_correction", recorded)
        model = SuperGLM(
            family=options.pop("family", "poisson"),
            features=features,
            interactions=interactions,
            selection_penalty=0.0,
            discrete=discrete,
            **options,
        ).fit_reml(frame, y, sample_weight=weight, max_reml_iter=3, w_correction_order=order)
    return seen, model


@pytest.mark.parametrize("border", sorted(_BORDERS))
def test_a_designs_row_forms_are_the_factors_on_its_rows(monkeypatch, border):
    """Check row forms ``[1, x]' H^-1 [1, x]`` against factor rows and explicit solves.

    Exercises every border column type in one pass, across row-chunk and
    leaf-block boundaries, and with an active-row mask whose inactive rows
    stay zero.  The far-offset column is compared against the factor's
    centred rows only, because an explicit uncentred inverse cancels there.
    """
    seen, _ = _last_correction(monkeypatch, border)
    dm, factor = seen[-1][0][0], seen[-1][0][4].augmented_factor
    assert isinstance(factor, NestedSchurFactor)
    rows = augmented_rows(dm, np.arange(dm.n))
    expected = factor.row_quadratic_forms(rows)
    weight = np.asarray(seen[-1][1]["sample_weight"])
    forms = grouped_augmented_row_quadratic_forms(dm, factor, weight)
    np.testing.assert_allclose(forms, expected, rtol=1e-10)
    if border != "far column":
        dense = rows.toarray()
        solved = factor.solve(np.eye(dm.p + 1))
        np.testing.assert_allclose(forms, np.sum((dense @ solved) * dense, axis=1), rtol=1e-8)

    monkeypatch.setattr(row_forms, "_CHUNK_ROWS", 61)
    monkeypatch.setattr(row_forms, "_LEAF_BYTES", 3 * 8 * len(factor.border_inverse))
    active = np.arange(dm.n) % 3 > 0
    some = grouped_augmented_row_quadratic_forms(dm, factor, weight, active)
    np.testing.assert_allclose(some[active], expected[active], rtol=1e-10)
    assert not np.any(some[~active])


@pytest.mark.parametrize("border", ["factor smooths", "sum to zero"])
def test_a_binned_designs_row_forms_are_the_factors_on_its_rows(border):
    """Check nested design row forms on a binned design whose curves come from bin tables."""
    from superglm.model.reml_setup import collect_reml_groups
    from superglm.reml.penalty_algebra import build_penalty_context
    from superglm.solvers.irls_direct import fit_irls_direct

    frame, y, weight = _frame()
    features, interactions = _BORDERS[border]
    model = SuperGLM(
        family="poisson",
        features=features,
        interactions=interactions,
        selection_penalty=0.0,
        discrete=True,
        n_bins=32,
    ).fit_reml(frame, y, sample_weight=weight, max_reml_iter=3)
    dm, matrices = model._dm, list(model._dm.group_matrices)
    reml_groups = collect_reml_groups(model._groups, matrices)
    penalties, _, _ = build_penalty_context(matrices, reml_groups)
    _, factor = fit_irls_direct(
        X=dm,
        y=y,
        weights=weight,
        family=model._distribution,
        link=model._link,
        groups=model._groups,
        lambda2=dict(model._reml_lambdas),
        direct_solve="structured",
        reml_penalties=penalties,
        weight_semantics="prior",
    )
    assert isinstance(factor, ProfiledNestedSchurFactor)
    augmented = factor.augmented_factor
    np.testing.assert_allclose(
        grouped_augmented_row_quadratic_forms(dm, augmented, weight),
        augmented.row_quadratic_forms(augmented_rows(dm, np.arange(dm.n))),
        rtol=1e-10,
    )


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_a_curve_per_level_costs_each_row_one_block(monkeypatch, basis):
    """Check that a row stores only its own level's block of a curve, for both ``fs`` and ``sz``.

    Verifies that ``_row_forms`` receives only the global spline's columns plus
    one single-level block of the ``FactorSmooth`` per row, whatever the number
    of levels.  A sum-to-zero curve stores no coefficients for its last level,
    so writing it plainly would fill every block and make the row pass scale
    with the square of the curve's full width.  Mutation: treating
    ``basis="sz"`` as a plain ``"rows"`` group in ``_Run``.
    """
    monkeypatch.setitem(
        _BORDERS, "one curve", ({"x": Spline(k=6), **_NESTED}, [_curve("x", basis)])
    )
    stored: list[int] = []
    original = row_forms._row_forms

    def recorded(*args):
        stored.append(args[5].shape[1])
        return original(*args)

    monkeypatch.setattr(row_forms, "_row_forms", recorded)
    seen, _ = _last_correction(monkeypatch, "one curve")
    dm = seen[-1][0][0]
    (curve,) = [gm for gm in dm.group_matrices if isinstance(gm, FactorSmoothGroupMatrix)]
    (spline,) = [gm for gm in dm.group_matrices if isinstance(gm, SparseSSPGroupMatrix)]
    assert curve.factor_basis == basis and curve.shape[1] >= 3 * curve.block_size
    assert set(stored) == {spline.shape[1] + curve.block_size}


@pytest.mark.parametrize(("rows", "weight", "smoothing"), [(10, 1e7, 1e-10), (1, 1e3, 1e-6)])
def test_a_nearly_unpenalised_level_keeps_its_rows_leverage(rows, weight, smoothing):
    """Check row leverages in closed form when a random effect is nearly unpenalised.

    A binary covariate constant within the random-effect levels makes the border
    inverse scale as ``1 / smoothing``.  By symmetry each row's leverage equals
    EDF divided by row count, and with one row per level ``1 - h`` is the
    denominator of Cook's distance.  Mutation: expanding each row about the
    leaf's shift rather than its heaviest row.
    """
    levels = 40
    group = np.repeat(np.arange(levels), rows)
    frame = pd.DataFrame({"kind": (group % 2).astype(float), "group": group.astype(str)})
    y = np.random.default_rng(42).standard_normal(len(group)) + group % 2
    weights = np.full(len(group), weight)
    model = SuperGLM(
        family="gaussian",
        features={
            "kind": Numeric(),
            "group": RandomEffect(lambda_policy=LambdaPolicy.fixed(smoothing)),
        },
        selection_penalty=0.0,
    ).fit_reml(frame, y, sample_weight=weights)
    assert model.result.direct_backend == "structured"
    leverage = model.metrics(frame, y, sample_weight=weights).leverage
    shrunk = smoothing / (rows * weight + smoothing)
    expected = (levels - (levels - 2) * shrunk) / len(group)
    np.testing.assert_allclose(
        1.0 - leverage, 1.0 - expected, rtol=0, atol=16 * np.finfo(float).eps
    )


def test_a_row_the_fit_passes_through_is_read_from_the_factor(monkeypatch):
    """Check that near-one leverages are recomputed directly from the factor.

    Cook's distance divides by ``(1 - h)^2``: a singleton level with almost no
    smoothing has ``1 - h`` near ``1e-9``, where the bulk pass's larger rounding
    could round ``h`` to 1 and make Cook's distance read zero.  Here the bulk
    pass is perturbed by one part in a million; singleton-level rows must still
    match ``factor.row_quadratic_forms`` with positive Cook's distance, while
    the large level's rows must reflect the perturbation.  Lowering
    ``_MAX_DESIGN_CHUNK_ROWS`` to 7 recomputes the 40 singleton-level rows
    across several chunks.  Mutations: returning the bulk pass's forms without
    recomputing rows above ``_NEAR_ONE``, or recomputing only the first chunk.
    """
    from superglm.inference import _metrics_design

    group = np.concatenate((np.arange(40), np.full(60, 40)))
    frame = pd.DataFrame({"z": np.linspace(-1.0, 1.0, 100), "group": group.astype(str)})
    y = np.random.default_rng(42).standard_normal(100)
    model = SuperGLM(
        family="gaussian",
        features={
            "z": Numeric(),
            "group": RandomEffect(lambda_policy=LambdaPolicy.fixed(1e-6)),
        },
        selection_penalty=0.0,
    ).fit_reml(frame, y, sample_weight=np.full(100, 1e3))
    assert model.result.direct_backend == "structured"
    original = _metrics_design.grouped_augmented_row_quadratic_forms
    monkeypatch.setattr(
        _metrics_design,
        "grouped_augmented_row_quadratic_forms",
        lambda *args: original(*args) * (1.0 + 1e-6),
    )
    monkeypatch.setattr(_metrics_design, "_MAX_DESIGN_CHUNK_ROWS", 7)
    metrics = model.metrics(frame, y, sample_weight=np.full(100, 1e3))
    dm, factor = model._dm, model._linear_system_state.augmented_factor
    own = 1e3 * factor.row_quadratic_forms(augmented_rows(dm, np.arange(100)))
    alone = group < 40
    np.testing.assert_allclose(metrics.leverage[alone], own[alone], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(metrics.leverage[~alone], own[~alone] * (1.0 + 1e-6), rtol=1e-9)
    assert np.all(metrics.cooks_distance[alone] > 0.0)


@pytest.mark.pins_behaviour
def test_an_eliminated_curves_rows_near_one_are_read_once(monkeypatch):
    """Pin that near-one rows are not read twice when a FactorSmooth is eliminated.

    Forty of the 100 rows sit alone in their level of a ``FactorSmooth`` with
    almost no smoothing, giving leverages above 0.999; ``direct_solve="structured"``
    eliminates the curve itself, so the factor is not a ``NestedSchurFactor``.
    Diagnostics must pass each row to ``factor.row_quadratic_forms`` once (100
    rows in total, not 140).  Mutation: recomputing rows above ``_NEAR_ONE`` for
    every factor.
    """
    group = np.concatenate((np.arange(40), np.full(60, 40)))
    frame = pd.DataFrame({"z": np.linspace(-1.0, 1.0, 100), "group": group.astype(str)})
    y, weight = np.random.default_rng(42).standard_normal(100), np.full(100, 1e3)
    curve = FactorSmooth("z", group="group", k=5, lambda_policy=LambdaPolicy.fixed(1e-6))
    model = SuperGLM(
        family="gaussian", interactions=[curve], selection_penalty=0.0, direct_solve="structured"
    ).fit_reml(frame, y, sample_weight=weight)
    factor = type(model._linear_system_state.augmented_factor)
    rows, original = [], factor.row_quadratic_forms
    monkeypatch.setattr(
        factor,
        "row_quadratic_forms",
        lambda self, block: rows.append(block.shape[0]) or original(self, block),
    )
    leverage = model.metrics(frame, y, sample_weight=weight).leverage
    assert not issubclass(factor, NestedSchurFactor)
    assert np.count_nonzero(leverage > 0.999) >= 40
    assert sum(rows) == 100


def test_each_level_is_read_from_its_heaviest_row(monkeypatch):
    """Check row forms when each leaf's first row has tiny weight and a huge form.

    Each leaf's first row sits alone on a ``FactorSmooth`` level with almost no
    smoothing penalty, so measuring the leaf's heavier rows from it would cancel
    against that huge form.  Mutation: choosing the first row of each leaf as
    the reference instead of the heaviest.
    """
    frame, y, weight = _frame()
    first = ~frame["both"].duplicated().to_numpy()
    frame.loc[first, "cover"], weight[first] = "c9", 1e-12
    seen: list = []
    original = direct.reml_w_correction
    monkeypatch.setattr(
        direct, "reml_w_correction", lambda *a, **k: seen.append(a) or original(*a, **k)
    )
    curve = FactorSmooth("x", group="cover", k=5, lambda_policy=LambdaPolicy.fixed(1e-8))
    SuperGLM(
        family="poisson", features=_NESTED, interactions=[curve], selection_penalty=0.0
    ).fit_reml(frame, y, sample_weight=weight, max_reml_iter=2)
    dm, factor = seen[-1][0], seen[-1][4].augmented_factor
    expected = factor.row_quadratic_forms(augmented_rows(dm, np.arange(dm.n)))
    forms = grouped_augmented_row_quadratic_forms(dm, factor, weight)
    assert np.min(expected[first]) > 1e6 * np.max(expected[~first & (weight > 0.0)])
    heavy = ~first & (weight > 0.0)
    bound = np.finfo(np.float64).eps * np.max(np.abs(factor.border_inverse))
    np.testing.assert_allclose(forms[heavy], expected[heavy], rtol=0.0, atol=bound)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_an_eliminated_factor_smooths_row_forms_read_every_chunk(monkeypatch, basis):
    """Pin the generic row-form pass across chunk boundaries when a factor smooth is eliminated."""
    from superglm.solvers import centered_system

    frame, y, weight = _frame()
    seen: list = []
    original = direct.reml_w_correction

    def recorded(*args, **kwargs):
        seen.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(direct, "reml_w_correction", recorded)
    SuperGLM(
        family="poisson",
        features={"x": Spline(k=6)},
        interactions=[FactorSmooth("x", group="group", basis=basis, k=5)],
        selection_penalty=0.0,
        direct_solve="structured",
    ).fit_reml(frame, y, sample_weight=weight, max_reml_iter=2)
    dm, factor = seen[-1][0], seen[-1][4].augmented_factor
    whole = grouped_augmented_row_quadratic_forms(dm, factor, weight)
    monkeypatch.setattr(centered_system, "_FACTOR_CHUNK_ROWS", 61)
    chunked = grouped_augmented_row_quadratic_forms(dm, factor, weight)
    np.testing.assert_allclose(chunked, whole, rtol=1e-12)


@pytest.mark.parametrize(
    ("border", "penalties"), [("factor smooths", 9), ("one curve per level", 3)]
)
def test_a_stacked_fit_reads_its_gradient_without_a_pass_per_smoothing_parameter(
    monkeypatch, border, penalties
):
    """Check that a stacked random-effect and factor-smooth fit uses the nested leverage route.

    Eliminating the random-effect chain leaves the factor smooths in the border
    and reads the REML gradient from row leverages at any model size, without
    multiplying rows by the full border inverse.  Covers both nested random
    effects with two ``fs`` curves (nine smoothing parameters) and one random
    effect with one ``sz`` curve (three smoothing parameters, below the
    four-penalty threshold used without curves).  Both the leverage fit and the
    derivative-Gram fit converge to the dense Gram solver's predictions, and
    ``nested_leaf_rows`` on the dense design selects the same leaf.
    """
    features, interactions = _BORDERS[border]
    frame, y, weight = _frame()

    def fit(**options):
        return SuperGLM(
            family="poisson",
            features=features,
            interactions=interactions,
            selection_penalty=0.0,
            **options,
        ).fit_reml(frame, y, sample_weight=weight, max_reml_iter=80)

    dense = fit(direct_solve="gram")
    # Raise the penalty threshold so the structured solver forms one derivative
    # Gram per smoothing parameter, giving a direct comparison with leverages.
    with monkeypatch.context() as patch:
        patch.setattr(direct, "_STACKED_LEVERAGE_MIN_PENALTIES", 99)
        grams = fit()
    monkeypatch.setattr(
        NestedSchurFactor,
        "row_quadratic_forms",
        lambda self, rows: pytest.fail("a row was multiplied by the whole border inverse"),
    )
    leverages = fit()
    modes = [m._reml_profile["reml_w_correction_mode"] for m in (grams, leverages)]
    assert modes == ["derivative_grams", "leverage_tables"]
    assert len(leverages._reml_penalties) == penalties
    assert [m.result.direct_backend for m in (dense, grams, leverages)] == [
        "gram",
        "structured",
        "structured",
    ]
    assert nested_leaf_rows(dense._dm) == frame["both"].value_counts().iloc[0]
    for model in (grams, leverages):
        assert model.reml_diagnostics()["converged"]
        np.testing.assert_allclose(model.predict(frame), dense.predict(frame), rtol=1e-4)


def _pairwise_second_order(args, kwargs) -> np.ndarray:
    """Return the dense pair-by-pair order-2 trace matrix (Wood 2011, sec. 3.5.1)."""
    dm, link, _, result, factor, lambdas = args
    penalties, distribution = kwargs["reml_penalties"], kwargs["distribution"]
    X = dm.toarray()
    eta = X @ result.beta + result.intercept
    mu, weight = link.inverse(eta), np.asarray(kwargs["sample_weight"], dtype=float)
    first = compute_dW_deta(link, distribution, mu, eta, weight)
    second = compute_d2W_deta2(link, distribution, mu, eta, weight)
    working = weight * link.deriv_inverse(eta) ** 2 / distribution.variance(mu)
    total = working.sum()
    centred = X - (working @ X) / total
    smoothing = np.zeros((len(penalties), dm.p, dm.p))
    for S, pc in zip(smoothing, penalties, strict=True):
        omega = penalty_component_dense_matrix(pc, dm.group_matrices[pc.group_index])
        S[pc.group_sl, pc.group_sl] = lambdas[pc.name] * omega
    inverse = np.linalg.inv(centred.T @ (working[:, None] * centred) + smoothing.sum(0))
    dbeta = [-inverse @ S @ result.beta for S in smoothing]
    deta = [centred @ b for b in dbeta]
    mean = [centred.T @ (first * e) / total for e in deta]
    value = np.empty((len(penalties),) * 2)
    for i in range(len(penalties)):
        for j in range(i, len(penalties)):
            rhs = centred.T @ (first * deta[i] * deta[j])
            rhs += smoothing[i] @ dbeta[j] + smoothing[j] @ dbeta[i]
            d2beta = (i == j) * dbeta[i] - inverse @ rhs
            d2eta = centred @ d2beta - mean[j] @ dbeta[i]
            d2w = second * deta[i] * deta[j] + first * d2eta
            gram = centred.T @ (d2w[:, None] * centred)
            gram -= total * (np.outer(mean[i], mean[j]) + np.outer(mean[j], mean[i]))
            mass = (first @ deta[i]) * (first @ deta[j]) / total**2
            value[i, j] = value[j, i] = 0.5 * (np.sum(inverse * gram) + d2w.sum() / total - mass)
    return value


@pytest.mark.parametrize(
    ("border", "solver", "passes"),
    [
        ("factor smooths", "structured", "build_nested_structured_system"),
        ("factor smooths", "gram", None),
        ("surface", "structured", "build_nested_structured_system"),
    ],
)
def test_one_adjoint_solve_gives_every_pairs_second_weight_trace(
    monkeypatch, border, solver, passes
):
    """Check the adjoint order-2 trace matrix against the pair-by-pair dense reference.

    Verifies that structured fits make only one derivative pass per smoothing
    parameter rather than ``m (m + 1) / 2`` pairwise passes, while matching the
    exact pairwise formula across row-product chunks.  Mutations: omitting the
    adjoint's ``X_c q`` term or the weighted-mean movement term.
    """
    options = {"direct_solve": "gram"} if solver == "gram" else {}
    seen, _ = _last_correction(monkeypatch, border, order=2, **options)
    args, kwargs = seen[-1]
    assert kwargs["w_correction_order"] == 2
    assert isinstance(args[4], ProfiledNestedSchurFactor) == (solver == "structured")
    calls = []
    if passes is not None:
        original = getattr(w_derivatives, passes)
        monkeypatch.setattr(
            w_derivatives, passes, lambda *a, **k: calls.append(1) or original(*a, **k)
        )
    monkeypatch.setattr(w_derivatives, "_ROW_PRODUCT_ROWS", 61)  # twelve blocks of rows
    _, _, second = w_derivatives.reml_w_correction(*args, **kwargs)
    assert passes is None or len(calls) == len(kwargs["reml_penalties"])
    expected = _pairwise_second_order(args, kwargs)
    np.testing.assert_allclose(second, expected, rtol=0, atol=1e-8 * np.max(np.abs(expected)))
