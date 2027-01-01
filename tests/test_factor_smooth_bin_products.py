"""Mixed factor smooth moments against explicit level and contrast columns."""

import numpy as np
import pytest
import scipy.sparse as sp

from superglm._group_matrix import _factor_smooth_products as factor_products
from superglm._group_matrix import _group_matrix_algebra as algebra
from superglm._group_matrix._column_local_centering import recentred_about, recentred_gram_rows
from superglm._group_matrix._factor_smooth_products import FactorRows
from superglm._group_matrix._group_matrix_centered import _raw_centering_admitted
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    DesignMatrix,
    FactorSmoothGroupMatrix,
    RandomEffectGroupMatrix,
    SparseSSPGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from superglm.reml.w_derivatives import _centered_signed_moments
from superglm.solvers.centered_system import CenteringState, build_centered_system


def _factor(rng, n, discrete, basis, heavy=False):
    support = rng.normal(size=(19, 4))
    support[:, 0] = 1.0
    transform = np.array([[1, 0, 0], [0, 1, 0.5], [0, 0, -1], [0, -0.5, 1.0]])
    bins = rng.integers(len(support), size=n)
    codes = rng.choice([0, 1, 3, 4], size=n)  # an empty level
    if heavy:
        codes[: 4 * n // 5] = 4
    group = FactorSmoothGroupMatrix(
        support if discrete else sp.csr_matrix(support[bins]),
        codes,
        5,
        bin_idx=bins if discrete else None,
        levels=tuple(range(5)),
        natural_map=transform,
        repeated_penalty_components=(),
        factor_basis=basis,
    )
    incidence = np.eye(5)[codes]
    if basis == "sz":
        incidence = incidence[:, :-1] - incidence[:, -1:]
    design = incidence[:, :, None] * (support[bins] @ transform)[:, None, :]
    return group, design.reshape(n, -1)


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_joint_bins_do_not_generate_factor_columns(monkeypatch, discrete, basis):
    rng = np.random.default_rng(312)
    n = 1200
    group, design = _factor(rng, n, discrete, basis)
    weights = rng.normal(size=2 * n)[::2]
    weights[::5] = 0
    partners = [
        RandomEffectGroupMatrix(rng.integers(13, size=n), 13),
        CategoricalGroupMatrix(rng.integers(-1, 7, size=n), 7),
        SparseSSPGroupMatrix(sp.csr_matrix(rng.normal(size=(n, 4))), rng.normal(size=(4, 3))),
        SupportCompressedSSPGroupMatrix(
            rng.normal(size=(16, 3)), np.eye(3), rng.integers(16, size=n)
        ),
    ]
    other, other_design = _factor(rng, n, not discrete, "sz")

    def forbidden(*args, **kwargs):
        pytest.fail("one pass over the marginal should serve every level")

    monkeypatch.setattr(FactorSmoothGroupMatrix, "matvec", forbidden)
    monkeypatch.setattr(FactorSmoothGroupMatrix, "rmatvec", forbidden)
    monkeypatch.setattr(FactorSmoothGroupMatrix, "toarray", forbidden)
    for partner in [*partners, other]:
        values = other_design if partner is other else partner.toarray()
        expected = design.T @ (weights[:, None] * values)
        forward = algebra._cross_gram(group, partner, weights)
        reverse = algebra._cross_gram(partner, group, weights)
        np.testing.assert_allclose(forward, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(reverse, expected.T, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_unequal_factor_axes_and_multiple_transpose_products(basis):
    """Different level counts and spline widths expose swaps of the four product axes."""
    rng = np.random.default_rng(815)
    n = 661
    left, x_left = _factor(rng, n, False, basis)
    codes = rng.integers(3, size=2 * n)[::2]
    bins = rng.integers(13, size=n)
    support = rng.normal(size=(13, 2))
    right = FactorSmoothGroupMatrix(
        support,
        codes,
        3,
        bin_idx=bins,
        natural_map=np.eye(2),
        levels=("a", "b", "c"),
        repeated_penalty_components=(),
        factor_basis="sz",
    )
    contrast = np.array([[1, 0], [0, 1], [-1, -1]])
    x_right = (contrast[codes, :, None] * support[bins, None, :]).reshape(n, 4)
    X = np.column_stack((x_left, x_right))
    plan = DesignMatrix([left, right], n, X.shape[1]).execution_plan
    weights, *rhs = rng.normal(size=(n, 4)).T
    moments = plan.moments(weights, rhs=tuple(rhs), include_xtw=True, signed=True)
    expected = X.T @ (weights[:, None] * X)
    np.testing.assert_allclose(moments.gram, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(plan.moments(weights, signed=True).gram, moments.gram)
    for product, vector in zip((moments.xtw, *moments.xt_rhs), (weights, *rhs), strict=True):
        np.testing.assert_allclose(product, X.T @ vector, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("basis", ["fs", "sz"])
@pytest.mark.parametrize("heavy", [False, True])
def test_column_repair_with_a_factor_smooth_and_signed_derivatives(basis, heavy):
    rng = np.random.default_rng(710)
    n = 5000
    factor, design = _factor(rng, n, False, basis, heavy)
    category = CategoricalGroupMatrix(np.where(np.arange(n) % 4, 0, -1), 1)
    random = RandomEffectGroupMatrix(rng.integers(13, size=n), 13)
    spline = SparseSSPGroupMatrix(sp.csr_matrix(rng.normal(size=(n, 4))), np.eye(4))
    X = np.column_stack((random.toarray(), category.toarray(), design, spline.toarray()))
    dm = DesignMatrix([random, category, factor, spline], n, X.shape[1])
    state = CenteringState()
    for _ in range(2):
        W, z = rng.uniform(0.5, 1.5, n), rng.normal(size=n)
        W[::11] = 0.0
        profile = {}
        system = build_centered_system(
            dm=dm, W=W, z_off=z, penalty=np.eye(dm.p), centering_state=state, profile=profile
        )
        assert profile.get("centered_column_local_hits") == 1
        mean = W @ X / W.sum()
        centred = X - mean
        gram = centred.T @ (W[:, None] * centred)
        np.testing.assert_allclose(system.mean_x, mean, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(system.data_gram, gram, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(system.rhs, centred.T @ (W * z), rtol=1e-12, atol=1e-10)
        admitted = _raw_centering_admitted(mean, np.sqrt(np.diag(gram) / W.sum()))
        assert (np.count_nonzero(~admitted) > 1) == heavy
        repair = recentred_about(dm, admitted, W, W.sum(), mean)
        assert repair is not None
        channels = rng.normal(size=(3, n))
        plan = dm.execution_plan
        owner = plan._fixed_support_cache()
        assert owner is not None
        moments = plan._signed_moments_channels(channels, owner)
        for signed, raw in zip(channels, moments, strict=True):
            got = _centered_signed_moments(raw, signed, mean)
            recentred_gram_rows(repair, signed, got, mean, supports=owner.supports)
            expected = centred.T @ (signed[:, None] * centred)
            np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-10)


def test_factor_projection_precedes_both_gram_and_transpose_products():
    """A common part of size 2**30 cancels to a unit column before any row sum."""
    rng = np.random.default_rng(42)
    n = 5000
    sign = rng.choice([-1.0, 1.0], size=n)
    common = np.full(n, 2.0**30)
    codes = rng.integers(6, size=n)
    factor = FactorSmoothGroupMatrix(
        sp.csr_matrix(np.column_stack((common + sign, common))),
        codes,
        6,
        natural_map=np.array([[1.0], [-1.0]]),
        levels=tuple(range(6)),
        repeated_penalty_components=(),
    )
    random = RandomEffectGroupMatrix(rng.integers(23, size=n), 23)
    heavy = CategoricalGroupMatrix(np.where(np.arange(n) % 4, 0, -1), 1)
    spline = SparseSSPGroupMatrix(sp.csr_matrix(rng.normal(size=(n, 3))), np.eye(3))
    X = np.column_stack(
        (random.toarray(), heavy.toarray(), sign[:, None] * np.eye(6)[codes], spline.toarray())
    )
    dm = DesignMatrix([random, heavy, factor, spline], n, X.shape[1])
    W, z = rng.uniform(0.5, 1.5, n), rng.normal(size=n)
    mean = W @ X / W.sum()
    centred = X - mean
    system = build_centered_system(dm=dm, W=W, z_off=z, penalty=np.eye(dm.p))
    np.testing.assert_allclose(system.mean_x, mean, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(system.rhs, centred.T @ (W * z), rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(
        system.data_gram, centred.T @ (W[:, None] * centred), rtol=1e-12, atol=1e-10
    )
    for signed in (True, False):
        weights = z if signed else W
        expected = X.T @ (weights[:, None] * X)
        gram = dm.execution_plan.moments(weights, signed=signed).gram
        np.testing.assert_allclose(gram, expected, rtol=1e-12, atol=1e-10)
    # The dense split forms its own cross-products with the bounded groups.
    numeric = rng.normal(size=(n, 2))
    mixed = DesignMatrix([*dm.group_matrices, DenseGroupMatrix(numeric)], n, dm.p + 2)
    split = build_centered_system(dm=mixed, W=W, z_off=z, penalty=np.eye(mixed.p))
    expected = centred.T @ (W[:, None] * (numeric - W @ numeric / W.sum()))
    np.testing.assert_allclose(split.data_gram[:-2, -2:], expected, rtol=1e-12, atol=1e-10)


def test_factor_marginal_is_shared_only_within_a_derivative_call(monkeypatch):
    rng = np.random.default_rng(731)
    n = 700
    factor, design = _factor(rng, n, False, "fs")
    other = RandomEffectGroupMatrix(rng.integers(13, size=n), 13)
    plan = DesignMatrix([factor, other], n, design.shape[1] + 13).execution_plan
    projections = []
    project = FactorRows.project

    def counted(group):
        projections.append(group)
        return project(group)

    monkeypatch.setattr(FactorRows, "project", staticmethod(counted))
    for scale in [1.0, 2.0]:
        factor.natural_map *= scale
        X = np.column_stack((design * scale, other.toarray()))
        weights = rng.normal(size=(3, n))
        moments = plan._signed_moments_channels(weights, plan._fixed_support_cache())
        for w, result in zip(weights, moments, strict=True):
            np.testing.assert_allclose(result.gram, X.T @ (w[:, None] * X), rtol=1e-12, atol=1e-11)
    assert projections == [factor, factor]


@pytest.mark.parametrize("limit", ["marginal", "joint", "partner", "pair"])
def test_factor_bin_budget_is_checked_before_projecting(monkeypatch, limit):
    rng = np.random.default_rng(108)
    n = 400
    factor, design = _factor(rng, n, False, "sz")
    weights = rng.normal(size=n)
    if limit in ("marginal", "joint"):
        partner = RandomEffectGroupMatrix(rng.integers(11, size=n), 11)
        other = partner.toarray()
        if limit == "marginal":
            monkeypatch.setattr(
                factor_products, "_MAX_PROJECTION_BYTES", n * factor.block_size * 8 - 1
            )
        else:
            # The free columns fit, but the omitted reference level is needed too.
            monkeypatch.setattr(algebra, "_MAX_AGGREGATE_CELLS", 11 * factor.shape[1])
    else:
        partner, other = _factor(rng, n, True, "sz")
        if limit == "partner":
            # Both gathers fit individually. The discrete support coexists with its gather.
            monkeypatch.setattr(factor_products, "_MAX_PROJECTION_BYTES", n * factor.block_size * 8)
        else:
            # A second table is needed to restore level-major order.
            raw = factor.n_levels * factor.block_size * partner.n_levels * partner.block_size
            monkeypatch.setattr(algebra, "_MAX_AGGREGATE_CELLS", 2 * raw - 1)

    def forbidden(*args):
        pytest.fail("the projection must be declined before allocation")

    monkeypatch.setattr(FactorRows, "project", staticmethod(forbidden))
    expected = design.T @ (weights[:, None] * other)
    actual = algebra._cross_gram(factor, partner, weights)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_mixed_fit_falls_back_together_when_the_marginal_does_not_fit(monkeypatch):
    """All stages respect the projection budget, including repair and the dense split."""
    rng = np.random.default_rng(971)
    n = 5000
    factor, design = _factor(rng, n, False, "sz", heavy=True)
    random = RandomEffectGroupMatrix(rng.integers(17, size=n), 17)
    dense = DenseGroupMatrix(rng.normal(size=(n, 1)))
    X = np.column_stack((design, random.toarray(), dense.M))
    dm = DesignMatrix([factor, random, dense], n, X.shape[1])
    weights = rng.uniform(0.5, 1.5, n)
    response = rng.normal(size=n)

    def forbidden(*args):
        pytest.fail("the marginal exceeds the projection budget")

    monkeypatch.setattr(factor_products, "_MAX_PROJECTION_BYTES", 1)
    monkeypatch.setattr(FactorRows, "project", staticmethod(forbidden))
    system = build_centered_system(dm=dm, W=weights, z_off=response, penalty=np.eye(dm.p))
    centred = X - weights @ X / weights.sum()
    np.testing.assert_allclose(
        system.data_gram, centred.T @ (weights[:, None] * centred), rtol=1e-12, atol=1e-10
    )
    np.testing.assert_allclose(system.rhs, centred.T @ (weights * response), rtol=1e-12, atol=1e-10)
