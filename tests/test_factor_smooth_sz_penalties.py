"""Shared-penalty algebra for sum-to-zero factor smooths."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp

from superglm.factor_smooth_geometry import sum_to_zero_contrast
from superglm.group_matrix import FactorSmoothGroupMatrix
from superglm.model.reml_setup import collect_reml_groups
from superglm.reml.penalty_algebra import (
    _compute_penalty_logdet_evaluation,
    build_penalty_components,
    build_penalty_matrix,
    compute_logdet_s_derivatives,
    compute_logdet_s_plus,
    penalty_component_dense_matrix,
    penalty_component_magnitude_matvec,
    penalty_component_matvec,
    penalty_component_quadratic,
    penalty_component_trace,
)
from superglm.solvers.hessian_factor import DenseHessianFactor
from superglm.types import GroupSlice


def _sz_penalty_fixture():
    n_levels = 4
    block_size = 6
    basis = sp.csr_matrix(np.eye(block_size)[np.arange(24) % block_size])
    codes = np.arange(24, dtype=np.intp) % n_levels
    wiggle = np.diag([2.0, 0.8, 0.3, 0.1, 0.0, 0.0])
    gm = FactorSmoothGroupMatrix(
        basis,
        codes,
        n_levels,
        natural_map=np.eye(block_size),
        levels=("a", "b", "c", "d"),
        repeated_penalty_components=(("wiggle", wiggle),),
        factor_basis="sz",
    )
    group = GroupSlice(
        name="x:group:sz",
        start=0,
        end=(n_levels - 1) * block_size,
    )
    components = build_penalty_components(
        [gm],
        collect_reml_groups([group], [gm]),
    )
    return gm, group, wiggle, components


def _dense_oracle(gm: FactorSmoothGroupMatrix, wiggle: np.ndarray) -> np.ndarray:
    contrast = sum_to_zero_contrast(gm.n_levels)
    return np.kron(contrast.T @ contrast, wiggle)


def test_sz_builds_one_shared_compact_penalty_with_exact_spectrum() -> None:
    gm, group, wiggle, components = _sz_penalty_fixture()

    assert len(components) == 1
    component = components[0]
    assert component.name == "x:group:sz:wiggle"
    assert component.group_sl == group.sl
    assert component.penalty_kind == "sum_to_zero"
    assert component.repeat_count == gm.n_levels
    assert component.block_width == gm.block_size
    assert component.omega_raw.shape == (gm.block_size, gm.block_size)
    assert component.omega_ssp.shape == (gm.block_size, gm.block_size)
    assert component.omega_ssp.shape != (group.size, group.size)

    local_positive = np.linalg.eigvalsh(wiggle)
    local_positive = local_positive[local_positive > 0]
    expected_eigenvalues = np.sort(
        np.concatenate(
            (
                np.tile(local_positive, gm.n_levels - 2),
                gm.n_levels * local_positive,
            )
        )
    )[::-1]
    assert component.rank == float((gm.n_levels - 1) * len(local_positive))
    assert component.log_det_omega_plus == pytest.approx(
        (gm.n_levels - 1) * np.log(local_positive).sum() + len(local_positive) * np.log(gm.n_levels)
    )
    np.testing.assert_allclose(component.eigvals_omega, expected_eigenvalues)

    dense = penalty_component_dense_matrix(component, gm)
    dense_positive = np.linalg.eigvalsh(dense)
    dense_positive = dense_positive[dense_positive > 1e-12]
    np.testing.assert_allclose(dense_positive[::-1], expected_eigenvalues)
    assert np.log(dense_positive).sum() == pytest.approx(component.log_det_omega_plus)


def test_sz_compact_vector_and_trace_algebra_matches_dense_oracle() -> None:
    gm, _group, wiggle, components = _sz_penalty_fixture()
    component = components[0]
    omega = _dense_oracle(gm, wiggle)
    rng = np.random.default_rng(423)
    beta = rng.normal(size=gm.shape[1])
    inverse_block = rng.normal(size=(gm.shape[1], gm.shape[1]))

    assert penalty_component_quadratic(component, beta, gm) == pytest.approx(beta @ omega @ beta)
    np.testing.assert_allclose(
        penalty_component_matvec(component, beta, gm),
        omega @ beta,
    )
    contrast = np.abs(sum_to_zero_contrast(gm.n_levels))
    np.testing.assert_allclose(
        penalty_component_magnitude_matvec(component, np.abs(beta), gm),
        np.kron(contrast.T @ contrast, np.abs(wiggle)) @ np.abs(beta),
    )
    assert penalty_component_trace(component, inverse_block, gm) == pytest.approx(
        np.trace(inverse_block @ omega)
    )


def test_sz_dense_penalty_and_single_lambda_reml_algebra_match_oracle() -> None:
    gm, group, wiggle, components = _sz_penalty_fixture()
    component = components[0]
    lam = 1.7
    lambdas = {component.name: lam}
    omega = _dense_oracle(gm, wiggle)

    actual = build_penalty_matrix(
        [gm],
        [group],
        lambdas,
        gm.shape[1],
        reml_penalties=components,
    )
    np.testing.assert_allclose(actual, lam * omega)
    assert compute_logdet_s_plus(lambdas, components) == pytest.approx(
        component.rank * np.log(lam) + component.log_det_omega_plus
    )
    gradient, hessian = compute_logdet_s_derivatives(lambdas, components)
    assert gradient == {component.name: component.rank}
    assert hessian == {(component.name, component.name): 0.0}


def test_dense_hessian_factor_sz_traces_match_dense_oracle() -> None:
    gm, _group, wiggle, components = _sz_penalty_fixture()
    component = components[0]
    omega = _dense_oracle(gm, wiggle)
    rng = np.random.default_rng(823)
    root = rng.normal(size=(gm.shape[1], gm.shape[1]))
    hessian = root.T @ root + np.eye(gm.shape[1])
    inverse = np.linalg.inv(hessian)
    factor = DenseHessianFactor(inverse=inverse, log_det=np.linalg.slogdet(hessian)[1])

    assert factor.trace_inverse_penalty(component) == pytest.approx(np.trace(inverse @ omega))
    assert factor.penalty_cross_trace(component, component, 1.3, 0.7) == pytest.approx(
        1.3 * 0.7 * np.trace(inverse @ omega @ inverse @ omega)
    )


@pytest.mark.parametrize(
    "components",
    [
        (("null", np.eye(4)),),
        (("wiggle", np.eye(4)), ("extra", np.eye(4))),
        (("null", np.eye(4)), ("wiggle", np.eye(4))),
    ],
)
def test_sz_rejects_noncanonical_penalty_component_geometry(components) -> None:
    gm = FactorSmoothGroupMatrix(
        sp.eye(8, 4, format="csr"),
        np.arange(8, dtype=np.intp) % 2,
        2,
        natural_map=np.eye(4),
        levels=("a", "b"),
        repeated_penalty_components=components,
        factor_basis="sz",
    )
    group = GroupSlice(name="x:g:sz", start=0, end=4)

    with pytest.raises(ValueError, match="require a 'wiggle' component, optionally"):
        build_penalty_components([gm], collect_reml_groups([group], [gm]))


@pytest.mark.parametrize(
    "lambdas", [(1.7, 0.3), (1e-3, 4e5), (2.5, 0.0)], ids=["mixed", "far", "null_off"]
)
def test_sz_wiggle_and_null_penalty_log_pseudo_determinant(lambdas) -> None:
    """``log|S|+`` of an ``sz`` term with its lines' ``null`` component (#444).

    ``S = (C'C) kron P``, ``P = lambda_w W + lambda_n N`` with ``C'C = I + 1
    1'`` (eigenvalues ``1``, ``K - 2`` times, and ``K``), so ``log|S|+ = (K - 1)
    sum log p_i + r log K`` over ``P``'s ``r`` positive diagonal entries: a
    closed form outside the library.  The library returns its own bound on
    the evaluation's error; the reference sums ``2 k`` logarithms, each
    within one ulp, by ``math.fsum``.  The ranks and the gradient (disjoint
    components: ``(K - 1)`` times each component's positive count) are exact.
    Mutations: the two-component branch without ``r log K``, or with ``K``
    repeats.
    """
    n_levels, block_size = 4, 6
    wiggle = np.diag([2.0, 0.8, 0.3, 0.1, 0.0, 0.0])
    null = np.diag([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    gm = FactorSmoothGroupMatrix(
        sp.csr_matrix(np.eye(block_size)[np.arange(24) % block_size]),
        np.arange(24, dtype=np.intp) % n_levels,
        n_levels,
        natural_map=np.eye(block_size),
        levels=("a", "b", "c", "d"),
        repeated_penalty_components=(("wiggle", wiggle), ("null", null)),
        factor_basis="sz",
    )
    group = GroupSlice(name="x:group:sz", start=0, end=(n_levels - 1) * block_size)
    components = build_penalty_components([gm], collect_reml_groups([group], [gm]))
    assert [c.name for c in components] == ["x:group:sz:wiggle", "x:group:sz:null"]
    assert [c.penalty_kind for c in components] == ["sum_to_zero", "sum_to_zero"]
    lam_w, lam_n = lambdas
    evaluation = _compute_penalty_logdet_evaluation(
        {"x:group:sz:wiggle": lam_w, "x:group:sz:null": lam_n}, components
    )
    local = lam_w * np.diag(wiggle) + lam_n * np.diag(null)
    positive = local[local > 0.0]
    terms = [(n_levels - 1) * math.log(value) for value in positive]
    reference = math.fsum([*terms, len(positive) * math.log(n_levels)])
    rounding = 2 * len(terms) * np.finfo(float).eps * math.fsum(abs(t) for t in terms)
    assert evaluation.rank == (n_levels - 1) * len(positive)
    assert abs(evaluation.logdet - reference) <= evaluation.logdet_error + rounding
    assert evaluation.gradient["x:group:sz:wiggle"] == (n_levels - 1) * 4
    assert evaluation.gradient["x:group:sz:null"] == (n_levels - 1) * 2 * (lam_n > 0.0)


def test_dense_hessian_factor_sz_traces_stay_compact_and_match_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compact sum-to-zero traces avoid materialising ``(C'C) kron W`` and preserve range."""
    from dataclasses import replace

    from superglm.solvers import hessian_factor
    from superglm.types import PenaltyComponent

    gm, _group, wiggle, components = _sz_penalty_fixture()
    offset = 2
    width = gm.shape[1]
    total = offset + width + 3
    rng = np.random.default_rng(2083)
    # Asymmetric local penalty and asymmetric inverse verify transpose orientation in both traces.
    asym_local = wiggle + rng.normal(scale=0.1, size=wiggle.shape)
    component = replace(components[0], group_sl=slice(offset, offset + width), omega_ssp=asym_local)
    full_omega = np.zeros((total, total), dtype=np.float64)
    full_omega[offset : offset + width, offset : offset + width] = _dense_oracle(gm, asym_local)
    dense_omega = rng.normal(size=(offset, offset))
    dense = PenaltyComponent(
        name="dense",
        group_name="dense",
        group_index=1,
        group_sl=slice(0, offset),
        omega_raw=dense_omega,
        omega_ssp=dense_omega,
        penalty_kind="dense",
    )
    full_dense = np.zeros((total, total), dtype=np.float64)
    full_dense[0:offset, 0:offset] = dense_omega
    inverse = rng.normal(size=(total, total))

    def forbid(*_args, **_kwargs):
        raise AssertionError("compact sum-to-zero trace must not materialise dense penalty blocks")

    monkeypatch.setattr(hessian_factor, "_component_omega", forbid)
    monkeypatch.setattr(hessian_factor, "_expanded_component_omega", forbid)
    monkeypatch.setattr(hessian_factor, "sum_to_zero_penalty", forbid)

    expected_trace = float(np.trace(inverse @ full_omega))
    expected_cross = float(1.3 * 0.7 * np.trace(inverse @ full_omega @ inverse @ full_omega))
    expected_rect = float(1.3 * 0.7 * np.trace(inverse @ full_omega @ inverse @ full_dense))
    for order_inv in (inverse, np.asfortranarray(inverse)):
        factor = DenseHessianFactor(inverse=order_inv, log_det=0.0)
        assert factor.trace_inverse_penalty(component) == pytest.approx(expected_trace, rel=1e-12)
        assert factor.penalty_cross_trace(component, component, 1.3, 0.7) == pytest.approx(
            expected_cross, rel=1e-12
        )
        assert factor.penalty_cross_trace(component, dense, 1.3, 0.7) == pytest.approx(
            expected_rect, rel=1e-12
        )
    assert penalty_component_trace(
        replace(components[0], omega_ssp=asym_local),
        inverse[offset : offset + width, offset : offset + width],
        gm,
    ) == pytest.approx(expected_trace, rel=1e-12)

    # Unpenalised huge directions do not overflow across levels before multiplying by zero.
    huge_inv = np.diag([1.0, 2.0**1022] * 4)
    huge_omega = np.diag([1.0, 0.0])
    huge_sz = PenaltyComponent(
        name="huge_sz",
        group_name="huge_sz",
        group_index=0,
        group_sl=slice(0, 8),
        omega_raw=huge_omega,
        omega_ssp=huge_omega,
        penalty_kind="sum_to_zero",
        repeat_count=5,
        block_width=2,
    )
    assert DenseHessianFactor(inverse=huge_inv, log_det=0.0).trace_inverse_penalty(
        huge_sz
    ) == pytest.approx(8.0, rel=1e-12)

    # Sum-to-zero right product applies contrast sum before W to avoid premature underflow.
    sub_inv = np.array([[1.0, 2.0**-475], [2.0**-475, 2.0**-949]], dtype=np.float64)
    sub_sz = PenaltyComponent(
        name="sub_sz",
        group_name="sub_sz",
        group_index=0,
        group_sl=slice(0, 1),
        omega_raw=np.array([[2.0**-600]]),
        omega_ssp=np.array([[2.0**-600]]),
        penalty_kind="sum_to_zero",
        repeat_count=2,
        block_width=1,
    )
    sub_dense = PenaltyComponent(
        name="sub_dense",
        group_name="sub_dense",
        group_index=1,
        group_sl=slice(1, 2),
        omega_raw=np.array([[2.0**949]]),
        omega_ssp=np.array([[2.0**949]]),
        penalty_kind="dense",
    )
    assert DenseHessianFactor(inverse=sub_inv, log_det=0.0).penalty_cross_trace(
        sub_sz, sub_dense, 2.0**598, 0.5
    ) == pytest.approx(0.125, rel=1e-12)
