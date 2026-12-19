"""Every kind of term reads the same numbers through the joint tables as through the group routes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import superglm.distributional.solver.chunks as chunking
from superglm import SuperLSS, cat, interaction, re, s, term, ti
from superglm._frame import as_eager_frame
from superglm._group_matrix._group_matrix_algebra import PassFactors
from superglm._group_matrix._group_matrix_core import DenseGroupMatrix
from superglm._group_matrix._group_matrix_discretized import (
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedTensorGroupMatrix,
)
from superglm._parallel import parallel_config
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.families.negative_binomial import NegativeBinomialLS
from superglm.distributional.families.tweedie import TweedieLSS
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.layout import build_stacked_layout
from superglm.distributional.predictor import Predictor, compile_predictors
from superglm.distributional.solver import _joint_tables
from superglm.distributional.solver._joint_tables import joint_table_plan
from superglm.features import (
    Categorical,
    Constraint,
    FactorSmooth,
    Numeric,
    OrderedCategorical,
    RandomEffect,
    Spline,
    SplineCategorical,
)
from superglm.features.interaction import TensorInteraction
from superglm.features.piecewise import Piecewise
from superglm.features.polynomial import Polynomial

from ._distributional_weights import resolved_prior

N = 6000
BUDGET = chunking.AUTO_CONTRACTION_MEMORY_BYTES
# The families whose compiled rows these tests take, and two whose natural route they take.
COMPILED = (NegativeBinomialLS, TweedieLSS)
FAMILIES = (*COMPILED, GammaLS, lambda: GaussianLS(scale_floor=0.02))
NAMES = ("negative_binomial", "tweedie", "gamma", "gaussian")


def _frame(n=N):
    rng = np.random.default_rng(20261210)
    # ``y`` is a step of ``t``, whose values are few enough for a bin each.
    extra = np.random.default_rng(7)
    t = extra.choice(np.linspace(-1, 1, 17), n)
    return as_eager_frame(
        pd.DataFrame(
            {
                "x": rng.choice(np.linspace(-1, 1, 25), n),
                "z": rng.choice(np.linspace(0, 3, 31), n),
                "g": rng.choice(["a", "b", "c", "d"], n),
                "h": rng.choice(["p", "q"], n),
                "r": rng.choice([f"r{level}" for level in range(9)], n),
                "u": rng.normal(size=n),
                "v": rng.uniform(-2, 2, n),
                "t": t,
                "y": np.floor(4 * t) / 4,
                "w": extra.choice([f"w{level}" for level in range(300)], n),
            }
        )
    ), rng


def _spline(knots):
    return Spline(kind="cr", n_knots=knots, discrete=True)


def _curves(features, *pairs):
    """``features`` and a curve of each pair's first feature per level of its second."""
    return features, {f"{x}:{g}": SplineCategorical(x, g) for x, g in pairs}


# Each case's leading predictors: their features, and their interactions after them.
DENSE = {
    "beside_every_group": (
        {
            "x": _spline(8),
            "u": Numeric(),
            "g": Categorical(),
            "z": _spline(6),
            "r": RandomEffect(),
        },
        {"x": _spline(5), "g": Categorical()},
    ),
    "in_two_predictors": (
        {"u": Numeric(), "x": _spline(8), "v": Numeric(), "g": Categorical()},
        {"x": _spline(5), "u": Numeric(), "v": Numeric()},
    ),
    "polynomial": ({"v": Polynomial(degree=3), "x": _spline(8)}, {"u": Polynomial(degree=2)}),
    "beside_an_intercept": ({"x": _spline(8), "u": Numeric()}, {}),
    "in_the_second_alone": ({"x": _spline(8), "g": Categorical()}, {"u": Numeric()}),
    "dense_alone": ({"u": Numeric(), "v": Numeric()}, {"u": Numeric()}),
}


CURVES = {
    "two_levels": (
        _curves({"x": _spline(8), "z": _spline(6), "h": Categorical()}, ("x", "h")),
        {"x": _spline(5), "h": Categorical()},
    ),
    "many_levels": (
        _curves(
            {"x": _spline(5), "z": _spline(6), "r": Categorical(), "h": RandomEffect()}, ("x", "r")
        ),
        {},
    ),
    # The second predictor's curves are on the first's column, and its others are on their own.
    "in_two_predictors": (
        _curves({"x": _spline(8), "g": Categorical()}, ("x", "g")),
        _curves(
            {"x": _spline(5), "z": _spline(4), "g": Categorical(), "h": Categorical()},
            ("x", "g"),
            ("z", "h"),
        ),
    ),
    "two_by_one_categorical": (
        _curves({"x": _spline(5), "z": _spline(4), "g": Categorical()}, ("x", "g"), ("z", "g")),
        {"z": _spline(5)},
    ),
    "beside_dense_columns": (
        _curves({"u": Numeric(), "x": _spline(8), "g": Categorical()}, ("x", "g")),
        {"x": _spline(5), "u": Numeric(), "v": Polynomial(degree=2)},
    ),
}


def _surfaces(features, *pairs, **options):
    """``features`` and a tensor of each pair, its knots by margin from ``options``."""
    knots = {"t": 4, "x": 4, "y": 3, "z": 5, "u": 4, "v": 3, **options}
    return features, {
        f"{a}:{b}": TensorInteraction(a, b, n_knots=(knots[a], knots[b])) for a, b in pairs
    }


_SPLINES = {"x": _spline(8), "z": _spline(6), "u": _spline(5), "v": _spline(5)}
TENSORS = {
    "beside_every_group": (
        _surfaces(
            {"x": _spline(8), "u": _spline(5), "g": Categorical(), "r": RandomEffect()}
            | {"v": Numeric(), "z": _spline(6)},
            ("x", "z"),
        ),
        {"x": _spline(5), "g": Categorical(), "v": Numeric()},
    ),
    "beside_intercepts": (_surfaces({"x": _spline(8), "z": _spline(6)}, ("x", "z")), {}),
    "in_the_second_alone": (
        {"x": _spline(8), "g": Categorical()},
        _surfaces({"x": _spline(5), "u": _spline(5)}, ("x", "u")),
    ),
    "sharing_a_margin": (_surfaces(_SPLINES, ("x", "z"), ("u", "z")), {"x": _spline(5)}),
    # One partner's rows are added over its first margin's bins, the other's over its second's.
    "sharing_none": (
        _surfaces(_SPLINES, ("x", "z"), ("u", "v"), u=8),
        _surfaces(_SPLINES, ("x", "v"), v=9),
    ),
    # The second predictor's is over the first's cells with margins of its own, and the mean's
    # second over cells that the first's determine.
    "over_the_same_cells": (
        _surfaces({"t": _spline(8), "y": _spline(4), "z": _spline(6)}, ("t", "z"), ("y", "z")),
        _surfaces(
            {"t": _spline(5), "z": _spline(4), "u": _spline(4), "g": Categorical()}, ("t", "z"), t=6
        ),
    ),
    "the_finer_second": (
        _surfaces({"t": _spline(8), "y": _spline(4), "z": _spline(6)}, ("y", "z")),
        _surfaces({"t": _spline(5), "z": _spline(4)}, ("t", "z")),
    ),
    "decomposed": (
        (
            {"x": _spline(8), "z": _spline(6), "g": Categorical()},
            {"x:z": TensorInteraction("x", "z", n_knots=(4, 5), decompose=True)},
        ),
        {"u": _spline(5)},
    ),
    "beside_curves": (
        (
            {"x": _spline(8), "z": _spline(6), "g": Categorical()},
            {
                "x:g": SplineCategorical("x", "g"),
                "x:z": TensorInteraction("x", "z", n_knots=(4, 5)),
            },
        ),
        _curves({"z": _spline(5), "g": Categorical()}, ("z", "g")),
    ),
    "few_rows_by_many_levels": (
        _surfaces({"x": _spline(8), "u": _spline(6), "w": RandomEffect()}, ("x", "u")),
        {"w": RandomEffect()},
    ),
}


# Each has an effect of more levels than the tests' ``_WIDE_LEVELS``.
WIDE = {
    "after_every_group": (
        {"x": _spline(8), "u": Numeric(), "g": Categorical(), "z": _spline(6), "w": RandomEffect()},
        {"x": _spline(5), "g": Categorical(), "u": Numeric()},
    ),
    "before_them": (
        {"w": RandomEffect(), "x": _spline(8), "g": Categorical()},
        {"z": _spline(5), "h": Categorical()},
    ),
    "in_the_second_alone": (
        {"x": _spline(8), "g": Categorical()},
        {"w": Categorical(), "z": _spline(5)},
    ),
    "in_both": ({"x": _spline(8), "w": RandomEffect()}, {"w": RandomEffect(), "z": _spline(5)}),
    "two": ({"r": RandomEffect(), "x": _spline(8), "w": RandomEffect()}, {"x": _spline(5)}),
    "beside_curves": (
        _curves(
            {"x": _spline(8), "z": _spline(5), "g": Categorical(), "w": RandomEffect()},
            ("x", "g"),
            ("z", "g"),
        ),
        _curves({"x": _spline(4), "h": Categorical()}, ("x", "h")),
    ),
    "beside_a_tensor": (
        _surfaces({"x": _spline(8), "z": _spline(6), "w": RandomEffect()}, ("x", "z")),
        {"x": _spline(5)},
    ),
}


def _problem(make, case, *, offsets=False, discrete=True):
    """``(family, layout, response, plan, coefficients)``, weights and all."""
    family = make()
    frame, rng = _frame()
    weights = resolved_prior(rng.choice(np.linspace(0.1, 1.0, 10), N))
    names = [spec.name for spec in family.parameters]
    predictors = []
    for at, name in enumerate(names):
        terms = case[at] if at < len(case) else {}
        features, interactions = terms if isinstance(terms, tuple) else (terms, {})
        predictors.append(Predictor(name, features, interaction_specs=interactions))
    layout = build_stacked_layout(
        compile_predictors(
            frame,
            weights,
            family.parameters,
            tuple(predictors),
            offsets={names[0]: 0.05 * rng.normal(size=N)} if offsets else None,
            model_discrete=discrete,
            n_bins_config=20,
        )
    )
    if isinstance(family, TweedieLSS):
        response = np.where(rng.random(N) < 0.15, rng.gamma(2.0, 1.5, N), 0.0)
    elif isinstance(family, NegativeBinomialLS):
        response = rng.poisson(0.2, N) / weights.values
    else:
        response = rng.gamma(2.0, 1.5, N) + 0.1
    plan = family.bind_likelihood(response, weights, COMPLETE_OBSERVATION)
    return family, layout, response, plan, 0.02 * rng.normal(size=layout.n_coefficients)


def _geometry(problem, monkeypatch, *, joint=True, sums=None, chunk="auto"):
    family, layout, response, plan, coefficients = problem
    with monkeypatch.context() as patch:
        if not joint:
            patch.setattr(chunking, "_joint_plan", lambda *_args: None)
        return chunking.assemble_chunked_geometry(
            family,
            layout,
            response,
            plan,
            coefficients,
            penalty=np.eye(layout.n_coefficients) * 0.1,
            chunk_size=chunk,
            curvature_source="observed",
            pass_factors=PassFactors(),
            _likelihood_sums=sums,
        )


def _assert_same_geometry(got, expected):
    """Score, curvature and the certificate's statistic, each on its own entry's scale."""
    scale = np.sqrt(np.abs(np.diag(expected.data_curvature)))
    entry = np.outer(scale, scale)
    assert np.max(np.abs(got.data_curvature - expected.data_curvature) / entry) <= 1e-11
    assert np.max(np.abs(got.score_data - expected.score_data) / (scale * np.sqrt(N))) <= 1e-11
    np.testing.assert_allclose(got.formed().majorant, expected.formed().majorant, rtol=1e-11)
    assert got.formed().rows == expected.formed().rows
    np.testing.assert_array_equal(got.data_curvature, got.data_curvature.T)


def _row_passes(monkeypatch):
    """How many passes of a model with terms fill the tables from compiled rows, and how many blocks
    of any model from natural ones."""
    seen = {"compiled": 0, "natural": 0}
    geometry = chunking._compiled_geometry
    add_rows = _joint_tables.JointTables.add_rows

    def compiled(rows, joint, *args):
        total = geometry(rows, joint, *args)
        # A fit's null model has intercepts alone, whose passes are compiled for any model.
        seen["compiled"] += total is not None and len(joint.group_columns) > 0
        return total

    def natural(self, *args):
        seen["natural"] += 1
        return add_rows(self, *args)

    monkeypatch.setattr(chunking, "_compiled_geometry", compiled)
    monkeypatch.setattr(_joint_tables.JointTables, "add_rows", natural)
    return seen


def _check_geometry(problem, monkeypatch, *, compiled):
    expected_sums, sums = [0.0, 0.0], [0.0, 0.0]
    if not compiled:
        monkeypatch.setattr(type(problem[0]), "predictor_rows", lambda *args: None)
    expected = _geometry(problem, monkeypatch, joint=False, sums=expected_sums)
    seen = _row_passes(monkeypatch)
    _assert_same_geometry(_geometry(problem, monkeypatch, sums=sums), expected)
    assert (seen["compiled"] > 0, seen["natural"] > 0) == (compiled, not compiled)
    assert sums[0] == pytest.approx(expected_sums[0], rel=1e-11)


@pytest.mark.parametrize("make", FAMILIES, ids=NAMES)
@pytest.mark.parametrize("case", DENSE)
def test_a_dense_column_reads_what_the_group_routes_form(monkeypatch, make, case):
    """Straight lines and polynomials beside every kind of group, through a family's compiled
    rows and through the natural route's. Mutation checks: a derived row that takes the wrong
    channel or dense column, a product read at the wrong dense column, a block left out for the
    channel between two predictors, a majorant without its squares, and groups' positions that
    skip the dense ones all fail here."""
    problem = _problem(make, DENSE[case], offsets=case == "beside_every_group")
    _check_geometry(problem, monkeypatch, compiled=make in COMPILED)


@pytest.mark.parametrize("make", FAMILIES, ids=NAMES)
@pytest.mark.parametrize("case", CURVES)
def test_a_curve_per_level_reads_what_the_group_routes_form(monkeypatch, make, case):
    """Curves of two levels and of many, in one predictor and in two, with rows at the base level
    that no curve has. Mutation checks: a curve that reads its whole column, or another's slice of
    it, base-level rows that share a level with a curve, curves that overlap on one column, and a
    block of two curves on disjoint rows all fail here."""
    problem = _problem(make, CURVES[case], offsets=case == "two_levels")
    _check_geometry(problem, monkeypatch, compiled=make in COMPILED)


@pytest.mark.parametrize("make", FAMILIES, ids=NAMES)
@pytest.mark.parametrize("case", TENSORS)
def test_a_tensor_reads_what_the_group_routes_form(monkeypatch, make, case):
    """Tensors beside every kind of group, in one predictor and in two, whose margins or cells other
    terms share. Mutation checks: a fibre closed on the second margin's basis, or not cleared after
    it; a partner tensor added over its other margin, or read with its margins transposed; a pair
    of tensors, or a group that a tensor's cells determine, read the wrong way round; another
    margins' pass for a tensor over the same cells; and a tensor's majorant over its cells."""
    problem = _problem(make, TENSORS[case], offsets=case == "beside_every_group")
    _check_geometry(problem, monkeypatch, compiled=make in COMPILED)


def test_a_curve_over_a_tensors_cells_reads_what_the_group_routes_form(monkeypatch):
    """A curve on all of a tensor's cells but the first, whose rows no curve has: the tensor's
    cells determine the main effects' levels, and the curve's 19 levels are not its 20 cells.
    Mutation check: what a tensor's cells determine read for any group on its column."""
    frame, _ = _frame()
    held = frame.native.copy()
    cell = np.arange(N) % 20
    held["x"], held["z"] = cell // 5 + 0.0, cell % 5 + 0.0
    held["u"], held["h"] = np.maximum(cell, 1) + 0.0, np.where(cell == 0, "p", "q")
    monkeypatch.setitem(
        globals(), "_frame", lambda: (as_eager_frame(held), np.random.default_rng(3))
    )
    surface = _surfaces({"x": _spline(2), "z": _spline(2)}, ("x", "z"))
    curve = _curves({"u": _spline(5), "h": Categorical(base="p")}, ("u", "h"))
    problem = _problem(GammaLS, (surface, curve))
    sides = joint_table_plan(problem[1], BUDGET).sides
    assert sides[0][-1].column == sides[1][-1].column
    assert (sides[0][-1].n_levels, sides[1][-1].n_levels) == (20, 19)
    _check_geometry(problem, monkeypatch, compiled=False)


def test_packed_multi_curve_tensor_cells_contract_stays_in_bounds(monkeypatch):
    """Two disjoint curves packed onto one index column under a 48-cell Gamma tensor produce
    slices ``[1, 17)`` and ``[17, 33)`` so cell codes up to 32 reach the first curve's
    ``_cells_contract``. The compiled kernel must filter to ``[low, limit)`` without calling
    ``np.bincount`` or writing out of bounds under ``boundscheck=True``, and match group
    routes and workers ``1, 2, 4`` bit-for-bit."""
    from numba import njit

    scatter = getattr(_joint_tables, "_cells_scatter", None)
    assert scatter is not None, "_cells_scatter compiled kernel missing"
    guarded = njit(boundscheck=True, nogil=True)(scatter.py_func)

    frame, _ = _frame()
    held = frame.native.copy()
    cell = np.arange(N) % 48
    held["x"], held["z"] = cell // 6 + 0.0, cell % 6 + 0.0
    held["u"], held["h"] = cell % 16 + 0.0, np.array(["p", "q", "r"])[cell // 16]
    monkeypatch.setitem(
        globals(), "_frame", lambda: (as_eager_frame(held), np.random.default_rng(3))
    )
    surface = _surfaces({"x": _spline(3), "z": _spline(3)}, ("x", "z"))
    curve = _curves({"u": _spline(4), "h": Categorical(base="p")}, ("u", "h"))
    problem = _problem(GammaLS, (surface, curve))
    plan = joint_table_plan(problem[1], BUDGET)
    curve_sides = [s for s in plan.sides[1] if s.levels.start > 0]
    assert len(curve_sides) == 2
    assert curve_sides[0].column == curve_sides[1].column
    assert (curve_sides[0].levels, curve_sides[1].levels) == (slice(1, 17), slice(17, 33))

    orig_cells = _joint_tables._cells_contract
    seen_overrun = [0]

    def checked_cells(tensor, side, sums, in_cells):
        if in_cells.size and int(in_cells.max()) >= side.levels.stop:
            seen_overrun[0] += 1
        return orig_cells(tensor, side, sums, in_cells)

    _joint_tables._warmup_joint_tables()
    warm_sigs = len(scatter.signatures)

    monkeypatch.setattr(_joint_tables, "_cells_scatter", guarded)
    monkeypatch.setattr(_joint_tables, "_cells_contract", checked_cells)
    with parallel_config(n_jobs=1):
        _check_geometry(problem, monkeypatch, compiled=False)
    assert seen_overrun[0] > 0

    # Restore production _cells_scatter and verify multi-worker determinism and no extra compiles.
    monkeypatch.setattr(_joint_tables, "_cells_scatter", scatter)
    monkeypatch.setattr(_joint_tables, "_cells_contract", orig_cells)
    results = []
    for workers in (1, 2, 4):
        with parallel_config(n_jobs=workers):
            results.append(_geometry(problem, monkeypatch))
    for got in results[1:]:
        np.testing.assert_array_equal(got.data_curvature, results[0].data_curvature)
        np.testing.assert_array_equal(got.score_data, results[0].score_data)
    assert len(scatter.signatures) == warm_sigs


def test_cells_scatter_range_order_stride_and_warmup(monkeypatch):
    """Direct adversarial checks on ``_cells_scatter`` and ``_cells_contract``: GIL-free
    registration, contiguous and strided warmup, bounds-checked filtering of out-of-range
    and ``NaN`` cells, categorical sink exclusion, binary64 round-then-add order without FMA
    reassociation, empty/zero-width edges, and C-contiguous outputs."""
    from numba import njit

    scatter = getattr(_joint_tables, "_cells_scatter", None)
    assert scatter is not None, "_cells_scatter compiled kernel missing"
    assert scatter in _joint_tables._POOLED_ROW_KERNELS
    assert scatter.targetoptions.get("nogil") is True
    assert not scatter.targetoptions.get("parallel")

    _joint_tables._warmup_joint_tables()
    sig_layouts = {sig[1].layout for sig in scatter.signatures}
    assert {"C", "A"}.issubset(sig_layouts)

    guarded = njit(boundscheck=True, nogil=True)(scatter.py_func)
    rng = np.random.default_rng(20261219)

    # Packed multi-curve and categorical sink slices, contiguous and strided sums, plus NaN
    # in out-of-range cells (must not poison in-range accumulations).
    sup = rng.standard_normal((48, 9))
    buf = rng.standard_normal(48 * 4)
    ic = (np.arange(48) % 33).astype(np.intp)
    for step in (1, 4):
        for low, high, sw, has_sup in (
            (1, 17, 5, True),
            (17, 33, 5, True),
            (0, 10, 9, False),
            (50, 60, 4, False),
            (5, 5, 4, True),
        ):
            work = buf.copy()
            sums = work[:48] if step == 1 else work[::4]
            assert sums.strides == (step * sums.itemsize,)
            limit = min(high, low + sw) if not has_sup else high
            ref_sums = sums.copy()
            out_of_range = (ic < low) | (ic >= limit)
            sums[out_of_range] = np.nan
            ref_sums[out_of_range] = 0.0

            got = guarded(sup, sums, ic, low, limit)
            ref = np.array(
                [
                    np.bincount(ic, weights=col, minlength=high)
                    for col in (sup * ref_sums[:, None]).T
                ]
            )[:, low:high]
            if not has_sup:
                ref = ref[:, :sw]
            assert got.flags.c_contiguous
            assert got.shape == ref.shape
            np.testing.assert_array_equal(got, ref)

    # Exact binary64 round-then-add (no FMA contraction):
    # (1 + 2^-27) * (1 - 2^-27) = 1 - 2^-54 rounds to 1.0 before adding to -1.0 -> exact 0.0.
    fma_sup = np.array([[-1.0, 2.0], [1.0 + 2.0**-27, -2.0]], dtype=np.float64)
    fma_sums = np.array([1.0, 1.0 - 2.0**-27], dtype=np.float64)
    fma_ic = np.array([0, 0], dtype=np.intp)
    fma_ref = np.array(
        [np.bincount(fma_ic, weights=col, minlength=1) for col in (fma_sup * fma_sums[:, None]).T]
    )
    fma_got = guarded(fma_sup, fma_sums, fma_ic, 0, 1)
    np.testing.assert_array_equal(fma_got, fma_ref)

    # Empty cells, reversed range, and zero-width support.
    assert guarded(np.zeros((0, 5)), np.zeros(0), np.zeros(0, dtype=np.intp), 1, 10).shape == (5, 9)
    assert guarded(np.zeros((0, 5)), np.zeros(0), np.zeros(0, dtype=np.intp), 10, 5).shape == (5, 0)
    assert guarded(np.zeros((4, 0)), np.ones(4), np.arange(4, dtype=np.intp), 0, 4).shape == (0, 4)

    # Negative codes are filtered safely, and in-range NaN/-inf propagate as bincount does.
    ic_neg = ic.copy()
    ic_neg[0], ic_neg[7] = -1, -5
    sums_nf = buf[:48].copy()
    sums_nf[1] = np.nan
    sums_nf[2] = -np.inf
    got_neg = guarded(sup, sums_nf, ic_neg, 1, 17)
    keep = (ic_neg >= 1) & (ic_neg < 17)
    ref_neg = np.array(
        [
            np.bincount(ic_neg[keep], weights=col[keep], minlength=17)
            for col in (sup * sums_nf[:, None]).T
        ]
    )[:, 1:17]
    np.testing.assert_array_equal(got_neg, ref_neg)
    assert np.all(np.isnan(got_neg[:, 0]))
    assert np.all(np.isinf(got_neg[:, 1]))

    # End-to-end _cells_contract for both support and one-hot sides without np.bincount.
    tensor_side = _joint_tables._Side(0, slice(0, 48), sup, 9, slice(0, 9), None, 0)
    side_sup_mat = rng.standard_normal((16, 6))
    spline_side = _joint_tables._Side(1, slice(1, 17), side_sup_mat, 6, slice(9, 15), None, 1)
    cat_side = _joint_tables._Side(1, slice(0, 10), None, 9, slice(9, 18), None, 1)
    strided_sums = buf[::4]
    with pytest.raises(ValueError, match="cell lengths"):
        _joint_tables._cells_contract(tensor_side, spline_side, strided_sums[:-1], ic)
    with pytest.raises(ValueError, match="cell lengths"):
        _joint_tables._cells_contract(tensor_side, spline_side, strided_sums, ic[:-1])
    with monkeypatch.context() as inner:
        inner.setattr(
            _joint_tables.np,
            "bincount",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("np.bincount called")),
        )
        got_sp = _joint_tables._cells_contract(tensor_side, spline_side, strided_sums, ic)
        got_cat = _joint_tables._cells_contract(tensor_side, cat_side, strided_sums, ic)
    assert got_sp.flags.c_contiguous and got_cat.flags.c_contiguous
    w = sup * strided_sums[:, None]
    ref_sp = (
        np.array([np.bincount(ic, weights=c, minlength=17) for c in w.T])[:, 1:17] @ side_sup_mat
    )
    ref_cat = np.array([np.bincount(ic, weights=c, minlength=10) for c in w.T])[:, :9]
    np.testing.assert_allclose(got_sp, ref_sp, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(got_cat, ref_cat)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "make, spec, expect_n_sharded_zero",
    [
        (TweedieLSS, TENSORS["beside_every_group"], False),
        (GammaLS, DENSE["dense_alone"], True),
    ],
    ids=("one_set_tensor", "n_sharded_zero_dense"),
)
def test_one_set_tensor_and_empty_sharded_bits_do_not_depend_on_workers(
    monkeypatch, make, spec, expect_n_sharded_zero
):
    """Pins worker-count bitwise determinism on one-set joint-table plans covering both a
    multi-channel tensor plan (exercising ``_cells_contract`` and ``add_by_table``) and a
    legal ``n_sharded == 0`` dense-only plan."""
    problem = _problem(make, spec, offsets=not expect_n_sharded_zero)
    plan = joint_table_plan(problem[1], BUDGET)
    assert plan is not None and plan.one_table_set
    assert (plan.n_sharded == 0) is expect_n_sharded_zero
    if not expect_n_sharded_zero:
        assert any(getattr(b, "in_cells", None) is not None for b in plan.blocks)

    outputs = []
    for workers in (1, 2, 4):
        sums = [0.0, 0.0]
        with parallel_config(n_jobs=workers):
            geom = _geometry(problem, monkeypatch, sums=sums)
        outputs.append((geom, sums))
    ref_geom, ref_sums = outputs[0]
    for geom, sums in outputs[1:]:
        np.testing.assert_array_equal(geom.data_curvature, ref_geom.data_curvature)
        np.testing.assert_array_equal(geom.score_data, ref_geom.score_data)
        np.testing.assert_array_equal(geom.formed().majorant, ref_geom.formed().majorant)
        assert sums == ref_sums


def test_a_tensors_sums_merge_into_its_first_pieces():
    """Mutation check: a merge that holds the pieces and their sum at once."""
    plan = joint_table_plan(_problem(GammaLS, TENSORS["sharing_none"])[1], BUDGET)
    tables = _joint_tables.JointTables(plan)
    pieces = tables._fibres
    tables.merge()
    assert len(pieces) == len(tables._fibre_sums) == 3
    assert all(map(np.shares_memory, tables._fibre_sums, pieces))


def test_a_tensors_pass_reads_the_partners_its_cells_do_not_settle():
    """Work, not wall time. Mutation checks: a main effect on a tensor's own margin in its pass, a
    pair of tensors in both passes, and tensors that share their cells in either's."""
    layout = _problem(TweedieLSS, TENSORS["over_the_same_cells"])[1]
    plan = joint_table_plan(layout, BUDGET)
    _t, _y, _z, t_by_z, y_by_z, u, g = range(7)
    passes = [(fibre.margins.column, fibre.channels, fibre.columns) for fibre in plan.fibres]
    # A pass per set of margins, over both predictors' blocks.
    assert passes == [(t_by_z, [1], [u, g]), (y_by_z, [0, 1], [0, u, g]), (t_by_z, [3], [u, g])]
    assert not any(fibre.partners for fibre in plan.fibres)

    layout = _problem(TweedieLSS, TENSORS["sharing_none"])[1]
    plan = joint_table_plan(layout, BUDGET)
    first, second, third = (fibre.margins for fibre in plan.fibres)
    partners = [set(fibre.partners) for fibre in plan.fibres]
    assert partners == [{second, third}, {third}, set()]
    assert (second.at, third.at) == (0, 1)


@pytest.mark.parametrize("sums_per_add", (1e-6, 1e9), ids=("each_row", "each_cell"))
@pytest.mark.parametrize("case", ("sharing_none", "few_rows_by_many_levels"))
def test_small_cells_and_large_read_the_same(monkeypatch, case, sums_per_add):
    """Every cell's rows added to its fibre, and every cell's sums. Mutation check: a small cell's
    rows added without its second margin's basis."""
    monkeypatch.setattr(_joint_tables, "_SUMS_PER_ADD", sums_per_add)
    problem = _problem(TweedieLSS, TENSORS[case])
    few_rows = [fibre.layout[0] for fibre in joint_table_plan(problem[1], BUDGET).fibres]
    assert all(rows == 0 for rows in few_rows) if sums_per_add > 1 else min(few_rows) > N / 2
    _check_geometry(problem, monkeypatch, compiled=True)


def _hold_in_blocks(monkeypatch, layout, rows):
    """A plan of the layout that holds ``rows`` rows of its fibre passes' channels at a time."""
    held = len(joint_table_plan(layout, BUDGET).held)
    monkeypatch.setattr(_joint_tables, "MORSEL_ROWS", 31)
    monkeypatch.setattr(_joint_tables, "_FIBRE_SHARE", BUDGET // (8 * held * rows))
    assert joint_table_plan(layout, BUDGET).held_rows == rows


@pytest.mark.parametrize("rows", ("held_at_once", "held_in_blocks"))
@pytest.mark.parametrize("make", (TweedieLSS, GammaLS), ids=("compiled", "natural"))
def test_a_tensors_pass_sums_every_block_and_piece(monkeypatch, make, rows):
    """Rows held in one block or in several, and cells cut into pieces, the same bits at any worker
    count. Mutation checks: a block's rows left out when the next begins, or added to it, a block's
    order read as the first's, and a piece left out of the sum."""
    problem = _problem(make, TENSORS["sharing_none"])
    expected = _geometry(problem, monkeypatch, joint=False)
    monkeypatch.setattr(chunking, "STACK_BLOCK_ROWS", 31)
    monkeypatch.setattr(_joint_tables, "MORSEL_ROWS", 31)
    monkeypatch.setattr(_joint_tables, "_SHARD_ROWS", 257)
    monkeypatch.setattr(_joint_tables, "_PIECE_ROWS", 700)
    if rows == "held_in_blocks":
        _hold_in_blocks(monkeypatch, problem[1], 1001)
    plan = joint_table_plan(problem[1], BUDGET)
    assert plan.one_table_set == (rows == "held_in_blocks")
    if rows == "held_at_once":
        assert plan.held_rows == N and min(len(fibre.pieces) for fibre in plan.fibres) > 4
    found = []
    for n_jobs in (1, 4):
        with parallel_config(n_jobs=n_jobs):
            found.append(_geometry(problem, monkeypatch, chunk=900))
    _assert_same_geometry(found[0], expected)
    np.testing.assert_array_equal(found[0].data_curvature, found[1].data_curvature)
    np.testing.assert_array_equal(found[0].score_data, found[1].score_data)
    np.testing.assert_array_equal(found[0].formed().majorant, found[1].formed().majorant)


@pytest.mark.parametrize("rows", ("held_at_once", "held_in_blocks"))
def test_a_block_the_tables_decline_adds_nothing_to_a_tensors_pass(monkeypatch, rows):
    """Rows of one chunk whose channels leave the plain range keep the group routes, and the others
    the tables. Mutation check: rows that are not added and hold what the last block's did."""
    family, layout, response, plan, coefficients = _problem(GammaLS, TENSORS["sharing_a_margin"])
    values = plan.weights.values.copy()
    values[2345] = 2.0**-200
    plan = family.bind_likelihood(response, resolved_prior(values), COMPLETE_OBSERVATION)
    problem = family, layout, response, plan, coefficients
    expected = _geometry(problem, monkeypatch, joint=False)
    monkeypatch.setattr(chunking, "contraction_block_rows", lambda _n, _bytes, chunk: chunk)
    if rows == "held_in_blocks":
        _hold_in_blocks(monkeypatch, layout, 1001)
    seen = _row_passes(monkeypatch)
    _assert_same_geometry(_geometry(problem, monkeypatch, chunk=1000), expected)
    assert seen["natural"] == 5


@pytest.mark.parametrize("make", FAMILIES, ids=NAMES)
@pytest.mark.parametrize("case", WIDE)
def test_a_wide_column_reads_what_the_group_routes_form(monkeypatch, make, case):
    """Mutation checks: the rows of another curve added to a curve's columns, a support's columns
    read at another's, a block that is its own transpose's, and two wide columns' table left out."""
    problem = _problem(make, WIDE[case])
    monkeypatch.setattr(_joint_tables, "_WIDE_LEVELS", 8)
    plan = joint_table_plan(problem[1], BUDGET)
    wide = {position for position, levels in enumerate(plan.levels) if levels in (10, 300, 301)}
    onto = [table for table in plan.tables if table.support is not None]
    assert onto and all(table.left in wide and len(table.picks) == 1 for table in onto)
    _check_geometry(problem, monkeypatch, compiled=make in COMPILED)


def test_a_wide_column_forms_no_table_of_its_levels_by_bins(monkeypatch):
    """Work, not wall time: its tables are the size of the blocks they give, whatever the bins and
    the budget, and they are one set beside the shards'. Mutation check: their cells by bins."""
    layout = _problem(GaussianLS, WIDE["before_them"])[1]
    narrow = joint_table_plan(layout, BUDGET)
    monkeypatch.setattr(_joint_tables, "_WIDE_LEVELS", 8)
    monkeypatch.setattr(_joint_tables, "_SHARD_ROWS", 257)
    # A table of the levels by a spline's bins would be past the most cells one may have.
    monkeypatch.setattr(_joint_tables, "_MAX_DISC_DISC_HIST_CELLS", 301 * 20 - 1)
    plan = joint_table_plan(layout, 2**20)
    widths = [side.width for row in plan.sides for side in row if side.support is not None]
    one_hot = [
        plan.levels[side.column] for row in plan.sides for side in row if side.width in (1, 3)
    ]
    assert plan.held_bytes == 8 * 301 * (sum(widths) + sum(one_hot))
    assert plan.table_bytes < narrow.table_bytes / 2 and plan.n_shards == 16


@pytest.mark.parametrize("rows", ("held_at_once", "held_in_blocks"))
@pytest.mark.parametrize("make", (TweedieLSS, GammaLS), ids=("compiled", "natural"))
def test_a_wide_columns_rows_are_held(monkeypatch, make, rows):
    """Rows held in one block or in several, the same bits at any worker count. Mutation checks: a
    held block's rows read at the first's, the last block left out, and one added twice."""
    problem = _problem(make, WIDE["beside_curves"])
    expected = _geometry(problem, monkeypatch, joint=False)
    monkeypatch.setattr(_joint_tables, "_WIDE_LEVELS", 8)
    monkeypatch.setattr(chunking, "STACK_BLOCK_ROWS", 31)
    monkeypatch.setattr(_joint_tables, "_SHARD_ROWS", 257)
    if rows == "held_in_blocks":
        _hold_in_blocks(monkeypatch, problem[1], 1001)
    assert joint_table_plan(problem[1], BUDGET).one_table_set == (rows == "held_in_blocks")
    found = []
    for n_jobs in (1, 4):
        with parallel_config(n_jobs=n_jobs):
            found.append(_geometry(problem, monkeypatch, chunk=900))
    _assert_same_geometry(found[0], expected)
    np.testing.assert_array_equal(found[0].data_curvature, found[1].data_curvature)


@pytest.mark.parametrize("held", ("cell", "bin", "factor", "transform"))
def test_a_tensor_out_of_range_keeps_the_group_routes(held):
    """Mutation checks: a tensor's cells, bins, margins or transform used as they come."""
    layout = _problem(GammaLS, TENSORS["beside_intercepts"])[1]
    tensor = layout.predictors[0].design.group_matrices[-1]
    assert type(tensor) is DiscretizedTensorGroupMatrix
    assert joint_table_plan(layout, BUDGET) is not None
    if held == "cell":
        # Two pairs of bins in one cell.
        tensor.bin_idx = np.where(tensor.bin_idx == 1, 0, tensor.bin_idx)
    elif held == "bin":
        tensor.B1_unique_t = tensor.B1_unique_t[:-1]
    elif held == "factor":
        tensor.B1_unique_t = tensor.B1_unique_t * 2.0**200
    else:
        tensor.R_inv = tensor.R_inv[:-1]
        tensor.B_unique = tensor.B_unique[:, :-1]
    assert joint_table_plan(layout, BUDGET) is None


def test_tensors_past_their_allowances_keep_the_group_routes():
    """The rows in cell order are charged to ``max_memory``, and the passes' sums and held rows to
    the tables' allowance. Mutation checks: either left out of the charge."""
    layout = _problem(GammaLS, TENSORS["sharing_none"])[1]
    plan = joint_table_plan(layout, BUDGET)
    copies = [array for fibre in plan.fibres for array in fibre.rows]
    assert plan.copy_bytes == sum(array.nbytes for array in copies)
    for spare in (0, -1):
        with parallel_config(max_memory=4 * (plan.copy_bytes + spare)):
            assert (joint_table_plan(layout, BUDGET) is None) == (spare < 0)
    sums = sum(8 * fibre.products * fibre.width for fibre in plan.fibres)
    assert joint_table_plan(layout, plan.table_bytes + sums) is None
    assert joint_table_plan(layout, 4 * (plan.table_bytes + sums)) is not None


def test_an_unbinned_curve_per_level_reads_what_the_group_routes_form(monkeypatch):
    """An exact spline's distinct rows, held as a support: the column counts them and not bins."""
    features = {"x": Spline(kind="cr", n_knots=8), "g": Categorical()}
    problem = _problem(TweedieLSS, (_curves(features, ("x", "g")),), discrete=False)
    kinds = {type(group).__name__ for group in problem[1].predictors[0].design.group_matrices}
    assert "SupportCompressedSplineCategoricalGroupMatrix" in kinds
    _check_geometry(problem, monkeypatch, compiled=True)


def test_a_rows_curves_take_one_pass(monkeypatch):
    """A row adds once to a table and reads one, however many levels an interaction has, and two of
    its curves have no block. Mutation checks: an index column or a predictor's table per curve,
    and a block for every pair of sides."""
    layout = _problem(GammaLS, CURVES["many_levels"])[1]
    plan = joint_table_plan(layout, BUDGET)
    # The spline's bins, the other spline's, the nine-level and the two-level factor, the curves.
    assert len(plan.index) == 5
    # One table for each term of the mean, whose interaction is eight curves.
    assert len(plan.group_columns) == 5 and len(plan.sides[0]) == 12
    curves = plan.sides[0][4:]
    assert [(b.left, b.right) for b in plan.blocks if b.left in curves and b.right in curves] == [
        (curve, curve) for curve in curves
    ]


@pytest.mark.parametrize("split", (False, True), ids=("in_one_predictor", "in_two"))
def test_a_curve_on_another_terms_bins_reads_what_the_group_routes_form(monkeypatch, split):
    """A spline whose bins are a curve's column, its first bin the rows that the curve is not on:
    the two share rows, though they cover different levels. Mutation checks: two sides of one
    column that cover different levels taken for disjoint, and their block read from the levels
    of one of them."""
    frame, _ = _frame()
    held = frame.native.copy()
    held["x"] = np.tile(np.arange(6.0), N // 6)
    held["z"] = np.where(held["h"] == "q", held["x"] + 1.0, 0.0)
    monkeypatch.setitem(
        globals(), "_frame", lambda: (as_eager_frame(held), np.random.default_rng(3))
    )
    curve = _curves({"x": _spline(3), "h": Categorical(base="p")}, ("x", "h"))
    case = ({"z": _spline(4)}, curve) if split else (({"z": _spline(4), **curve[0]}, curve[1]), {})
    problem = _problem(GammaLS, case)
    sides = [side for row in joint_table_plan(problem[1], BUDGET).sides for side in row]
    assert any(
        a.column == b.column and a.levels != b.levels for a in sides for b in sides if a is not b
    )
    _check_geometry(problem, monkeypatch, compiled=False)


@pytest.mark.parametrize("held", ("row", "bin", "factor"))
def test_a_curve_out_of_range_keeps_the_group_routes(held):
    """A bin past the first curve's is the next curve's level. Mutation checks: a curve's rows,
    bins or factors used as they come."""
    layout = _problem(GammaLS, CURVES["in_two_predictors"])[1]
    curve = next(
        group
        for group in layout.predictors[0].design.group_matrices
        if type(group) is DiscretizedSplineCategoricalGroupMatrix
    )
    assert joint_table_plan(layout, BUDGET) is not None
    if held == "factor":
        curve.R_inv = curve.R_inv * 2.0**200
    else:
        name, past = {"row": ("row_idx", N), "bin": ("bin_idx_level", curve.n_bins)}[held]
        moved = getattr(curve, name).copy()
        moved[-1] = past
        setattr(curve, name, moved)
    assert joint_table_plan(layout, BUDGET) is None


BLOCKS = {
    "dense": DENSE["in_two_predictors"],
    "dense_alone": DENSE["dense_alone"],
    "curves": CURVES["in_two_predictors"],
    "both": CURVES["beside_dense_columns"],
    "tensors": TENSORS["beside_every_group"],
}


@pytest.mark.parametrize("case", BLOCKS)
@pytest.mark.parametrize("shard_rows", (257, None), ids=("shards", "one_set"))
@pytest.mark.parametrize("make", (TweedieLSS, GammaLS), ids=("compiled", "natural"))
def test_a_blocks_rows_read_their_own_values(monkeypatch, make, shard_rows, case):
    """Stack blocks, shards, morsels and buffers that start past the first row, at one worker and
    at four with the same bits. Mutation checks: dense values read from row 0 of a block, of a
    shard or of a buffer, a shard's products left out of the merge, and a buffer's products left
    out of its tasks."""
    problem = _problem(make, BLOCKS[case])
    expected = _geometry(problem, monkeypatch, joint=False)
    monkeypatch.setattr(chunking, "STACK_BLOCK_ROWS", 31)
    monkeypatch.setattr(chunking, "MORSEL_ROWS", 31)
    monkeypatch.setattr(_joint_tables, "MORSEL_ROWS", 31)
    monkeypatch.setattr(_joint_tables, "TABLE_BLOCK_ROWS", 257)
    if shard_rows is not None:
        monkeypatch.setattr(_joint_tables, "_SHARD_ROWS", shard_rows)
    assert joint_table_plan(problem[1], BUDGET).one_table_set == (shard_rows is None)
    found = []
    for n_jobs in (1, 4):
        with parallel_config(n_jobs=n_jobs):
            found.append(_geometry(problem, monkeypatch, chunk=1000))
    _assert_same_geometry(found[0], expected)
    np.testing.assert_array_equal(found[0].data_curvature, found[1].data_curvature)
    np.testing.assert_array_equal(found[0].score_data, found[1].score_data)
    np.testing.assert_array_equal(found[0].formed().majorant, found[1].formed().majorant)


@pytest.mark.parametrize("make", COMPILED, ids=NAMES[:2])
@pytest.mark.parametrize(
    "case",
    (DENSE["beside_every_group"], CURVES["two_by_one_categorical"], TENSORS["sharing_none"]),
    ids=("dense", "curves", "tensors"),
)
def test_a_predictor_pass_reads_what_the_row_route_reads(monkeypatch, make, case):
    """The likelihood, the predictor change and the published predictors, the groups summed in the
    design's order. Mutation checks: the dense columns summed after the tables, and a table that
    holds only the last of its curves."""
    problem = _problem(make, case, offsets=True)
    family, layout, response, plan, coefficients = problem
    held, rows = {"pass_factors": PassFactors()}, {}

    def read(kwargs):
        return (
            chunking.evaluate_chunked_log_likelihood(
                family, layout, response, plan, coefficients, chunk_size="auto", **kwargs
            ).log_likelihood,
            chunking.maximum_chunked_predictor_change(
                layout, coefficients, chunk_size="auto", **kwargs
            ),
            *chunking.materialize_terminal_predictions(
                layout, coefficients, chunk_size="auto", **kwargs
            ),
        )

    seen = []
    compiled = chunking._compiled_likelihood
    monkeypatch.setattr(
        chunking, "_compiled_likelihood", lambda *a: seen.append(compiled(*a)) or seen[-1]
    )
    through_tables, through_rows = read(held), read(rows)
    assert len(seen) == 1 and seen[0] is not None
    assert through_tables[0] == pytest.approx(through_rows[0], rel=1e-11)
    assert through_tables[1] == through_rows[1]
    plan = chunking._joint_plan(layout, held["pass_factors"])
    assert through_tables[1] <= (1.0 + 1e-12) * plan.predictor_reach(coefficients)
    np.testing.assert_array_equal(through_tables[2], through_rows[2])
    np.testing.assert_array_equal(through_tables[3], through_rows[3])


def test_a_straight_line_on_the_power_gives_each_row_its_own(monkeypatch):
    """A Tweedie power that moves with a numeric column is not one value for every row. Mutation
    check: a plan that asks only its tables whether the last predictor is an intercept alone."""
    features = ({"x": _spline(8)}, {}, {"u": Numeric()})
    problem = _problem(TweedieLSS, features)
    assert not joint_table_plan(problem[1], BUDGET).shares_last_predictor
    _check_geometry(problem, monkeypatch, compiled=True)


@pytest.mark.parametrize("bad", (2.0**129, np.inf, np.nan))
def test_dense_values_past_the_plain_range_keep_the_group_routes(monkeypatch, bad):
    """A finite column of any smaller size, however small its values, is served.
    Mutation check: a plan that does not look at a dense column's values."""
    _, layout, *_ = problem = _problem(TweedieLSS, DENSE["beside_an_intercept"])
    group = next(
        group
        for group in layout.predictors[0].design.group_matrices
        if type(group) is DenseGroupMatrix
    )
    held = group.M
    group.M = held.copy()
    group.M[::7] = 2.0**-200
    _check_geometry(problem, monkeypatch, compiled=True)
    group.M[5] = bad
    assert joint_table_plan(layout, BUDGET) is None
    group.M = held.astype(np.float32)
    assert joint_table_plan(layout, BUDGET) is None


def test_derived_rows_over_the_allowance_keep_the_group_routes(monkeypatch):
    """A declined plan has copied no dense column. Mutation check: a plan that charges its tables
    alone, or only once it is made."""
    layout = _problem(GammaLS, DENSE["in_two_predictors"])[1]
    plan = joint_table_plan(layout, BUDGET)
    # A dense column times each of its predictor's two channels and its row weight.
    assert len(plan.derived) == 3 * len(plan.dense) == 12
    block = 8 * len(plan.derived) * _joint_tables.STACK_BLOCK_ROWS
    assert plan.table_bytes < block
    assert joint_table_plan(layout, block) is not None
    with monkeypatch.context() as patch:
        patch.setattr(_joint_tables, "JointTablePlan", None)
        assert joint_table_plan(layout, block - 1) is None
    with parallel_config(max_memory=4 * 8 * N * len(plan.dense)):
        assert joint_table_plan(layout, BUDGET) is not None
    with parallel_config(max_memory=4 * 8 * N * len(plan.dense) - 4):
        assert joint_table_plan(layout, BUDGET) is None


def _assert_same_fit(monkeypatch, build, frame, y):
    """What a user reads at one set of smoothing parameters, with the tables and without."""
    searched = build().fit_reml(frame, y)
    smoothing = searched._model.fit_state.smoothing
    lambdas = {
        name: min(value, 1e-4 * smoothing.config.upper(name))
        for name, value in smoothing.lambdas.items()
    }
    seen = _row_passes(monkeypatch)
    fitted = build().fit(frame, y, lambdas=lambdas)
    assert seen["compiled"] > 0
    with monkeypatch.context() as patch:
        patch.setattr(chunking, "_joint_plan", lambda *_args: None)
        reference_search = build().fit_reml(frame, y)
        reference = build().fit(frame, y, lambdas=lambdas)
    assert searched.result_.total_effective_df == pytest.approx(
        reference_search.result_.total_effective_df, abs=0.01
    )
    assert fitted.result_.total_effective_df == pytest.approx(
        reference.result_.total_effective_df, rel=1e-9
    )
    rows = frame.iloc[::37]
    np.testing.assert_allclose(
        np.asarray(fitted.predict_link(rows)), np.asarray(reference.predict_link(rows)), rtol=1e-9
    )
    variance = np.diag(reference.covariance_)
    scale = np.sqrt(np.outer(variance, variance))
    assert np.max(np.abs(fitted.covariance_ - reference.covariance_) / scale) <= 1e-9


def test_a_fit_with_a_straight_line_reads_the_same_numbers_through_the_tables(monkeypatch):
    """A search, and then a fit at fixed smoothing parameters, whose numbers agree to rounding.
    Mutation check: the straight line's score or curvature left out of the tables."""
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {
            "x": rng.uniform(-1, 1, N),
            "u": rng.normal(size=N),
            "g": rng.choice(["a", "b", "c", "d"], N),
        }
    )
    mean = 0.4 * np.exp(0.5 * np.sin(3 * frame["x"]) + 0.3 * frame["u"])
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean.to_numpy())).astype(float)

    def build():
        family = NegativeBinomialLS()
        return SuperLSS(
            family,
            family.mean(s("x", kind="cr", k=8), "u", cat("g")),
            family.theta("u"),
            discrete=True,
        )

    _assert_same_fit(monkeypatch, build, frame, y)


def test_a_fit_with_a_curve_per_level_reads_the_same_numbers_through_the_tables(monkeypatch):
    """As above. Mutation check: a curve's score or curvature left out of the tables."""
    rng = np.random.default_rng(8)
    frame = pd.DataFrame(
        {"x": rng.uniform(-1, 1, N), "g": rng.choice(["a", "b", "c"], N), "u": rng.normal(size=N)}
    )
    bend = np.where(frame["g"] == "b", -1.0, np.where(frame["g"] == "c", 0.5, 1.0))
    mean = 0.4 * np.exp(0.6 * bend * np.sin(3 * frame["x"]) + 0.2 * frame["u"])
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean.to_numpy())).astype(float)

    def build():
        family = NegativeBinomialLS()
        x, g = s("x", kind="cr", k=7), cat("g")
        return SuperLSS(
            family, family.mean(x, g, "u", interaction(x, g)), family.theta(), discrete=True
        )

    _assert_same_fit(monkeypatch, build, frame, y)


def test_a_fit_with_a_tensor_reads_the_same_numbers_through_the_tables(monkeypatch):
    """As above. Mutation check: a tensor's score or curvature left out of the tables."""
    rng = np.random.default_rng(9)
    frame = pd.DataFrame(
        {
            "x": rng.integers(0, 30, N).astype(float),
            "z": rng.integers(0, 25, N).astype(float),
            "g": rng.choice(["a", "b", "c"], N),
        }
    )
    bend = np.sin(frame["x"] / 5) * np.cos(frame["z"] / 7) + frame["x"] / 30
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + 0.4 * np.exp(bend.to_numpy()))).astype(float)

    def build():
        family = NegativeBinomialLS()
        mean = [
            s("x", kind="cr", k=7),
            s("z", kind="cr", k=7),
            cat("g"),
            ti("x", "z", n_knots=(4, 4)),
        ]
        return SuperLSS(
            family, family.mean(*mean), family.theta(s("x", kind="cr", k=5)), discrete=True
        )

    _assert_same_fit(monkeypatch, build, frame, y)


BANDS = [f"b{band}" for band in range(8)]
_A, _B = s("a", k=8), s("b", k=6)
_C, _D = cat("c"), cat("d")
_U, _V = term("u", Numeric()), term("v", Numeric())
_P = term("v", Polynomial(degree=2))
_O = term("o", OrderedCategorical(order=BANDS, basis=Spline(kind="cr", n_knots=3)))
# Every kind of term a predictor takes, and whether a binned fit with it keeps the compiled rows.
TERMS = {
    "spline": (True, [s("a", kind="cr", k=8)]),
    "p_spline": (True, [s("a", kind="ps", k=8)]),
    "b_spline": (True, [s("a", kind="bs", k=8)]),
    "natural_spline": (True, [s("a", kind="ns", k=8)]),
    "cardinal_spline": (True, [s("a", kind="cr_cardinal", k=8)]),
    "unpenalised_spline": (True, [s("a", k=8, penalty="none")]),
    "selected_spline": (True, [s("a", k=8, select=True)]),
    "two_penalty_spline": (True, [s("a", kind="ps", k=10, m=(1, 2))]),
    "monotone_spline": (True, [s("a", kind="ps", k=8, constraint=Constraint.fit.increasing)]),
    "categorical": (True, [_C]),
    "random_effect": (True, [re("c")]),
    "ordered_categorical": (True, [_O]),
    "ordered_values": (True, [term("o", OrderedCategorical(values=dict(zip(BANDS, range(8)))))]),
    "numeric": (True, ["u"]),
    "polynomial": (True, [_P]),
    "piecewise": (True, [term("a", Piecewise(breaks=[30.0, 50.0]))]),
    "curve_per_level": (True, [_A, _C, interaction(_A, _C)]),
    "ordered_curve_per_level": (True, [_O, _C, interaction(_O, _C)]),
    "curve_per_level_on_a_stretch": (True, [_A, _C, interaction(_A.below(30.0), _C)]),
    "levels_by_levels": (True, [_C, _D, interaction(_C, _D)]),
    "line_per_level": (True, [_U, _C, interaction(_U, _C)]),
    "polynomial_per_level": (True, [_P, _C, interaction(_P, _C)]),
    "line_by_line": (True, [_U, _V, interaction(_U, _V)]),
    "tensor": (True, [_A, _B, ti("a", "b")]),
    "decomposed_tensor": (True, [_A, _B, ti("a", "b", decompose=True)]),
    "spline_by_spline": (True, [_A, _B, interaction(_A, _B)]),
    "spline_by_spline_on_a_stretch": (True, [_A, _B, interaction(_A.below(30.0), _B)]),
    # An unbinned spline of many values has no index to a support, and a factor smooth has two.
    "unbinned_spline": (False, [s("u", k=8, discrete=False)]),
    "factor_smooth": (False, [interaction(FactorSmooth("a", group="c"))]),
}


class _AskedError(Exception):
    """Ends a fit once it has asked for its compiled rows."""


@pytest.mark.parametrize("kind", TERMS)
def test_which_terms_keep_a_fit_on_the_compiled_rows(monkeypatch, kind):
    """A term that leaves them takes its whole fit to the group routes, several times slower.
    Mutation check: a group type dropped from those the joint tables take."""
    served, terms = TERMS[kind]
    rng = np.random.default_rng(1)
    n = 2000
    frame = pd.DataFrame(
        {
            "a": rng.integers(18, 90, n).astype(float),
            "b": rng.integers(0, 40, n).astype(float),
            "u": rng.normal(size=n),
            "v": rng.normal(size=n),
            "c": rng.choice(list("pqrs"), n),
            "d": rng.choice(list("xyz"), n),
            "o": rng.choice(BANDS, n),
        }
    )
    compiled_rows = chunking._compiled_rows

    def asked(*args):
        raise _AskedError(compiled_rows(*args) is not None)

    monkeypatch.setattr(chunking, "_compiled_rows", asked)
    family = NegativeBinomialLS()
    model = SuperLSS(family, family.mean(*terms), family.theta(), discrete=True)
    with pytest.raises(_AskedError) as asking:
        model.fit_reml(frame, rng.poisson(0.5, n).astype(float))
    assert asking.value.args == (served,)
