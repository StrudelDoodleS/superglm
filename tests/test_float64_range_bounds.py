"""Exact exponent decisions and float64 scanner dispatch, without timing gates."""

import numpy as np
import pytest

from superglm._group_matrix import _group_matrix_algebra as algebra
from superglm._group_matrix import _group_matrix_kernels as kernels

# What fits call: the float64 scan for float64 operands, the generic kernel otherwise.
bounds = algebra._operand_exponent_bounds


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int16, np.int64, np.uint64])
def test_bounds_dispatch_specializes_only_native_float64(monkeypatch, dtype):
    values = np.array([[0, 1, 2], [4, 7, 8]], dtype=dtype)
    calls = []
    implementation = algebra._float64_operand_exponent_bounds

    def recorded(operand):
        calls.append(operand)
        return implementation(operand)

    monkeypatch.setattr(algebra, "_float64_operand_exponent_bounds", recorded)
    assert bounds(values) == (0, 4)
    assert len(calls) == int(dtype == np.float64)
    if calls:
        assert calls[0] is values


@pytest.mark.parametrize(
    "values,expected",
    [
        ([0.0, -0.0], (0, 0)),
        ([0.0, 0.25, 8.0], (-2, 4)),
        ([-1.0, -2.0], (0, 2)),
        ([1.0, np.nextafter(2.0, 0.0)], (0, 1)),
        ([np.nextafter(1.0, 0.0), 2.0], (-1, 2)),
        ([np.finfo(float).smallest_subnormal], (-1074, -1073)),
        ([np.nextafter(np.finfo(float).tiny, 0.0)], (-1023, -1022)),
        ([np.finfo(float).tiny], (-1022, -1021)),
        ([np.finfo(float).max], (1023, 1024)),
        ([0.0, 1.0, np.inf], (-1024, 1024)),
        ([-np.inf, 1.0, 0.0], (-1024, 1024)),
        ([1.0, np.nan, 0.0], (-1024, 1024)),
        ([], (0, 0)),
    ],
)
def test_compiled_bounds_keep_exact_boundary_decisions(values, expected):
    with np.errstate(all="raise"):
        assert bounds(np.array([values], dtype=np.float64)) == expected


@pytest.mark.parametrize("layout", ["C", "F", "transpose", "strided", "reversed"])
@pytest.mark.parametrize("readonly", [False, True])
def test_compiled_bounds_preserve_layout_and_readonly_inputs(layout, readonly):
    values = np.array([[0.0, -8.0, 0.25, 2.0], [4.0, -0.5, -0.0, 1.0]])
    if layout == "F":
        values = np.asfortranarray(values)
    elif layout == "transpose":
        values = values.T
    elif layout == "strided":
        backing = np.full((4, 8), np.nan)
        backing[::2, ::2] = values
        values = backing[::2, ::2]
    elif layout == "reversed":
        values = values[::-1, ::-1]
    if readonly:
        values.setflags(write=False)
    before = values.copy()
    assert bounds(values) == (-2, 4)
    np.testing.assert_array_equal(values, before)


def test_compiled_bounds_keep_power_neighbors_across_binary64_exponent_range():
    for exponent in (-1074, -1073, -1023, -1022, -128, -1, 0, 1, 128, 1023):
        power = np.ldexp(1.0, exponent)
        with np.errstate(under="ignore"):
            below, above = np.nextafter(power, 0.0), np.nextafter(power, np.inf)
        for value, expected in (
            (power, (exponent, exponent + 1)),
            (-power, (exponent, exponent + 1)),
            (below, (0, 0) if exponent == -1074 else (exponent - 1, exponent)),
            (above, (exponent, exponent + 1) if exponent != -1074 else (-1073, -1072)),
        ):
            assert bounds(np.array([[value]])) == expected


@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.int32, np.int64, np.uint64])
def test_compiled_bounds_preserve_generic_arithmetic(dtype):
    # Close the float64 scan first, as a fit's first scan does: a generic
    # kernel that called it would then fail to type for this dtype.
    kernels._scan_form(np.zeros((1, 1)))
    values = np.array([[0, 1, 2], [4, 7, 8]], dtype=dtype)
    assert kernels._operand_exponent_bounds(values) == (0, 4)


@pytest.mark.parametrize(
    "exponent,admitted", [(-1023, False), (-1022, True), (1021, True), (1022, False)]
)
def test_cross_range_gate_preserves_inclusive_exponent_limits(exponent, admitted):
    from superglm._group_matrix import _group_matrix_algebra as algebra

    factor = np.array([[np.ldexp(1.0, exponent)]])
    assert algebra._cross_factors_in_range(factor) is admitted


def test_cached_cross_bounds_reuse_dimension_work(monkeypatch):
    import builtins

    from superglm._group_matrix import _group_matrix_algebra as algebra

    # Removing contribution reuse repeats these dimension reductions on hits.
    counts = []
    original_sum = builtins.sum

    def recorded(values, *args):
        counts.append(True)
        return original_sum(values, *args)

    monkeypatch.setattr(algebra, "sum", recorded, raising=False)
    factors = (np.ones((3, 2)), np.ones((2, 4)))
    weights = np.ones(3)
    owner = algebra._BlockWeightCache()
    for _ in range(2):
        assert algebra._cross_factors_in_range(
            *factors, weights, cache=owner, support_factors=factors
        )
    assert len(counts) == 3  # Two fixed factors plus one weight vector, once.
    assert algebra._cross_factors_in_range(
        *factors, -weights, cache=owner.for_new_weights(), support_factors=factors
    )
    assert len(counts) == 4  # Fresh weights; fixed factor contributions persist.


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    "value,shape,admitted",
    [
        (0.0, (0, 3), True),
        (0.0, (3, 2), True),
        (2.0**-1022, (1, 1), True),
        (2.0**-1023, (1, 1), False),
        (2.0**1021, (1, 1), True),
        (2.0**1021, (1, 2), False),
        (2.0**1019, (2, 2), True),
        (2.0**1019, (2, 3), False),
        (np.finfo(float).smallest_subnormal, (1, 1), False),
        (np.inf, (1, 1), False),
        (np.nan, (1, 1), False),
    ],
)
def test_cached_cross_bounds_preserve_dimension_and_exponent_limits(value, shape, admitted, cached):
    from superglm._group_matrix import _group_matrix_algebra as algebra

    factor = np.full(shape, value)
    cache = algebra._BlockWeightCache() if cached else None
    for _ in range(2):
        assert (
            algebra._cross_factors_in_range(factor, cache=cache, support_factors=(factor,))
            is admitted
        )


@pytest.mark.parametrize("weight_exponent,admitted", [(-700, True), (-701, False)])
def test_cached_cross_bounds_keep_combined_partial_product_refusal(weight_exponent, admitted):
    from superglm._group_matrix import _group_matrix_algebra as algebra

    # Negative bounds add independently of positive factors: -322 + exponent.
    first = np.array([[2.0**-322]])
    second = np.array([[2.0**700]])
    weight = np.array([np.ldexp(1.0, weight_exponent)])
    for cache in (None, algebra._BlockWeightCache()):
        assert (
            algebra._cross_factors_in_range(
                first, second, weight, cache=cache, support_factors=(first, second)
            )
            is admitted
        )


_ONE_SCAN_SIGNATURE = r"""
import numpy as np
from superglm._group_matrix import _group_matrix_kernels as kernels

scans = (kernels._tensor_operand_in_reassociation_range, kernels._float64_operand_exponent_bounds)
assert not any(scan.signatures for scan in scans)
for values in (np.ones((3, 4)), np.asfortranarray(np.ones((3, 4))), np.ones((6, 4))[::2, ::2]):
    frozen = values.view()
    frozen.flags.writeable = False
    for operand in (values, frozen):
        assert kernels._tensor_operand_in_reassociation_range(kernels._scan_form(operand))
        assert kernels._float64_operand_exponent_bounds(kernels._scan_form(operand)) == (0, 1)
        assert np.shares_memory(kernels._scan_form(operand), values)
# Any other real dtype is promoted at the boundary, so it reaches the same signature.
for dtype in (np.float32, np.float16, np.int64, np.uint8, np.bool_):
    operand = np.ones((3, 4), dtype=dtype)
    assert kernels._tensor_operand_in_reassociation_range(kernels._scan_form(operand))
    assert kernels._float64_operand_exponent_bounds(kernels._scan_form(operand)) == (0, 1)
assert [len(scan.signatures) for scan in scans] == [1, 1], [scan.signatures for scan in scans]
"""


def test_range_scans_serve_every_operand_form_with_one_signature(tmp_path):
    """C, Fortran and strided float64 operands, writable or not, reach one closed signature
    uncopied, and other real dtypes reach it promoted.

    In a fresh process, so no warmup() has closed the scans first: the call
    sites' ``_scan_form`` closes them.  Fails when it does not (six signatures).
    """
    import os
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-c", _ONE_SCAN_SIGNATURE],
        capture_output=True,
        text=True,
        env=dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path)),
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("rows", [2, 2**15])
def test_a_kept_support_histogram_projects_unless_projection_could_overflow(rows):
    """A pass table's joint histogram projects its supports whenever each ``S = B R``
    forms in range and ``S_i' H S_j`` cannot overflow, whatever ``H``'s low entries.

    Bin 0's one row per block weighs 1, then -(1 - 2**-52), so ``H[0, 0] = 2**-52``
    exactly; every other row weighs 1 in bin 2, where the supports are zero. The
    supports are 2**-508 with ``R = 2**500``. Projected first, every partial
    product is normal and the block exact; raw, ``B_i' H B_j`` is about 2**-1068
    and keeps seven bits before ``R`` rescales it, about 0.3% off. Blocks of
    2**15 rows sit on the bound's upper edge, which the pass's 2**16 rows pass.
    Mutation check: deciding on ``H``'s exponents with the raw chain's bound
    fails both cases, and on the weights with the pass's row count the second.
    """
    from fractions import Fraction

    from superglm._group_matrix._group_matrix_discretized import DiscretizedSSPGroupMatrix

    bins = np.full(rows, 2)
    bins[0] = 0
    R = np.array([[2.0**500]])
    gm_i = DiscretizedSSPGroupMatrix(np.array([[1.2], [0.0], [0.0]]) * 2.0**-508, R, bins)
    gm_j = DiscretizedSSPGroupMatrix(np.array([[1.0], [2.0], [0.0]]) * 2.0**-508, R, bins)
    blocks = [np.ones(rows), np.ones(rows)]
    blocks[1][0] = -(1.0 - 2.0**-52)
    tables = algebra.PassTables(1 << 20)
    tables.reserve((0, 0, 1), gm_i, gm_j)
    for W in blocks:
        assert tables.add((0, 0, 1), gm_i, gm_j, W, algebra._BlockWeightCache(None))
    ((key, block),) = tables.contracted(None)
    x_i = Fraction(gm_i.B_unique[0, 0]) * Fraction(R[0, 0])
    x_j = Fraction(gm_j.B_unique[0, 0]) * Fraction(R[0, 0])
    exact = sum(Fraction(W[0]) for W in blocks) * x_i * x_j
    u = np.finfo(np.float64).eps / 2
    assert key == (0, 0, 1) and abs(Fraction(block[0, 0]) - exact) <= 4 * u * abs(exact)


def test_a_kept_by_bin_table_projects_unless_projection_could_overflow():
    """A pass's by-bin table ``T`` projects its support whenever ``S = B R`` forms in
    range and ``S' T`` cannot overflow, though the summed ``T`` cancels far below.

    One row per block against a dense column of ones weighs (1 + 2**-52) * 2**-500,
    then -2**-500, so ``T = 2**-552``. The support is 1.2 * 2**-522 with
    ``R = 2**522 / 1.2``, so ``S`` is about 1 and ``S' T`` exact to one rounding.
    Raw, ``B' T`` rounds to the smallest subnormal before ``R`` rescales it, 1/6
    off. Mutation check: deciding on the summed ``T`` with the raw chain's bound
    takes the raw route.
    """
    from fractions import Fraction

    from superglm._group_matrix._group_matrix_core import DenseGroupMatrix
    from superglm._group_matrix._group_matrix_discretized import DiscretizedSSPGroupMatrix

    disc = DiscretizedSSPGroupMatrix(
        np.array([[1.2 * 2.0**-522]]), np.array([[2.0**522 / 1.2]]), np.array([0])
    )
    dense = DenseGroupMatrix(np.array([[1.0]]))
    blocks = (np.array([(1.0 + 2.0**-52) * 2.0**-500]), np.array([-(2.0**-500)]))
    tables = algebra.PassTables(1 << 20)
    tables.reserve((0, 0, 1), disc, dense)
    for W in blocks:
        assert tables.add((0, 0, 1), disc, dense, W, algebra._BlockWeightCache(None))
    ((key, block),) = tables.contracted(None)
    support = Fraction(disc.B_unique[0, 0]) * Fraction(disc.R_inv[0, 0])
    exact = sum(Fraction(W[0]) for W in blocks) * support
    u = np.finfo(np.float64).eps / 2
    assert key == (0, 0, 1) and abs(Fraction(block[0, 0]) - exact) <= 4 * u * abs(exact)


@pytest.mark.parametrize(
    "b,r,blocks,expected",
    [
        # S = 2**530 per bin, so S' T overflows to inf - inf; B' T cancels to 2**448 first.
        (1.0, 2.0**530, ((2.0**500, 0.0), (0.0, -(2.0**500 - 2.0**448))), 2.0**978),
        # S = 2**-1200 cannot form; B' T = 2**100 and R takes it to 2**-500.
        (2.0**-600, 2.0**-600, ((2.0**699, 0.0), (2.0**699, 0.0)), 2.0**-500),
    ],
    ids=["S-T-overflows", "S-underflows"],
)
def test_a_kept_by_bin_table_keeps_the_raw_chain_where_projection_could_leave_the_range(
    b, r, blocks, expected
):
    """A kept by-bin table declines projection when ``S' T`` could overflow or ``S``
    cannot form, and the raw chain ``R' (B' T)`` is then exact.

    Two rows in bins 0 and 1 against a dense column of ones, weighted per block.
    Mutation check: dropping the overflow bound (the first case, nan) or
    the bound on ``S = B R`` (the second, 0) projects a block the raw chain keeps.
    """
    from superglm._group_matrix._group_matrix_core import DenseGroupMatrix
    from superglm._group_matrix._group_matrix_discretized import DiscretizedSSPGroupMatrix

    disc = DiscretizedSSPGroupMatrix(np.array([[b], [b]]), np.array([[r]]), np.array([0, 1]))
    dense = DenseGroupMatrix(np.ones((2, 1)))
    tables = algebra.PassTables(1 << 20)
    tables.reserve((0, 0, 1), disc, dense)
    for W in blocks:
        assert tables.add((0, 0, 1), disc, dense, np.array(W), algebra._BlockWeightCache(None))
    ((key, block),) = tables.contracted(None)
    u = np.finfo(np.float64).eps / 2
    assert key == (0, 0, 1) and abs(block[0, 0] - expected) <= 4 * u * expected


def _cancelling_level_pair(exponents=(0, 0, 0, 0)):
    """A binned spline and one level's, whose maps cancel most of their basis: ``(disc, level, W)``.

    The bases' first two columns are nearly equal and the maps' first two rows nearly opposite, so
    a support entry is a small difference. ``exponents`` size the spline's basis and map, then the
    level's, by powers of two.
    """
    from superglm.group_matrix import (
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
    )

    rng = np.random.default_rng(20261221)
    n = 90
    factors = []
    for bins in (7, 6):
        B = rng.uniform(0.5, 1.0, size=(bins, 4))
        B[:, 1] = B[:, 0] * (1.0 + 2.0**-30 * rng.normal(size=bins))
        R = rng.normal(size=(4, 3))
        R[1] = -R[0] * (1.0 + 2.0**-28 * rng.normal(size=3))
        R[2:] *= 2.0**-30
        factors += [B, R]
    factors = [np.ldexp(values, by) for values, by in zip(factors, exponents, strict=True)]
    level_rows = np.flatnonzero(rng.random(n) < 0.6)
    disc = DiscretizedSSPGroupMatrix(*factors[:2], rng.integers(0, 7, n))
    level = DiscretizedSplineCategoricalGroupMatrix(*factors[2:], rng.integers(0, 6, n), level_rows)
    return disc, level, rng.normal(size=n)


def _exact_level_cross(disc, level, W):
    """The pair's cross-Gram, exactly."""
    from fractions import Fraction

    def support(gm):
        B, R = (np.vectorize(Fraction)(values) for values in (gm.B_unique, gm.R_inv))
        return B @ R

    rows = level.row_idx
    S_i, S_j = support(disc)[disc.bin_idx[rows]], support(level)[level.bin_idx_level]
    return S_i.T @ (np.vectorize(Fraction)(W[rows])[:, None] * S_j)


@pytest.mark.parametrize("sign", ["positive", "signed"])
def test_an_ordinary_level_cross_keeps_its_cancelled_entries_without_a_term_by_term_sum(
    monkeypatch, sign
):
    """A spline against one level whose maps cancel their bases keeps the block's leading digits.

    Each cancelled support entry is its exact sum rounded once, formed once in an assembly for
    both orders of the pair and every partner. Mutation check: summing an entry's products without
    their errors, or leaving it as BLAS rounds it, puts entries thousands of units out.
    """
    from fractions import Fraction

    disc, level, W = _cancelling_level_pair()
    W = np.abs(W) if sign == "positive" else W

    def refused(*_args, **_kwargs):
        raise AssertionError("an ordinary block took the term-by-term route")

    monkeypatch.setattr(algebra, "_exact_dot_mantissa_exp", refused)
    formed = []
    recovered = algebra._recovered_support
    monkeypatch.setattr(
        algebra, "_recovered_support", lambda *args: formed.append(len(args[0])) or recovered(*args)
    )
    cache = algebra._BlockWeightCache()
    block = algebra._cross_gram(disc, level, W, cache)
    np.testing.assert_array_equal(algebra._cross_gram(level, disc, W, cache), block.T)
    assert sorted(size for size in formed if size > 1) == [6, 7]
    for got, value in zip(block.ravel(), _exact_level_cross(disc, level, W).ravel(), strict=True):
        assert abs(Fraction(got) - value) <= Fraction(1, 2**40) * abs(value)


def test_recovered_support_includes_the_last_partial_batch():
    """Two columns give 4,096 entries per batch. The last six still need their product errors.

    Before the row scaling, (1 + d)(1 - d) - (1 + 2d)(1 - 2d) is exactly 3d².
    Both products round to one on their own. The result and every scaling are exact in float64.
    """
    d = 2.0**-30
    scale = np.exp2(np.arange(4099) % 4)[:, None]
    basis = scale * np.array([1 + d, 1 + 2 * d])
    column = np.array([1 - d, -(1 - 2 * d)])
    support, _ = algebra._recovered_support(basis, np.column_stack((column, -column)))
    np.testing.assert_array_equal(support, scale * np.array([3 * d**2, -3 * d**2]))


@pytest.mark.parametrize("bins", [(7, 6), (21, 9), (130, 90)])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("low", [0, -230], ids=["ordinary weights", "weights near 2**-230"])
def test_a_recovered_level_block_is_the_general_routes(monkeypatch, bins, empty, low):
    """Joint tables past one tile, bins without rows and tiny weights give the same block.

    Compared at a few hundred units of the block's absolute terms, which is what the two routes'
    products may differ by where BLAS rounds a row by its neighbours.
    """
    from superglm.group_matrix import (
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
    )

    rng = np.random.default_rng(sum(bins))
    factors = []
    for count in bins:
        transform = rng.normal(size=(5, 4))
        factors += [
            1.0 + rng.uniform(size=(count, 5)) * 2.0**-20,
            transform - transform.mean(axis=0),
        ]
    rows = np.arange(max(bins))
    disc = DiscretizedSSPGroupMatrix(*factors[:2], rows % bins[0])
    level = DiscretizedSplineCategoricalGroupMatrix(*factors[2:], rows % bins[1], rows)
    H = np.ldexp(rng.gamma(1.0, 1.0, size=bins), rng.integers(low, 1, size=bins))
    if empty:
        H[::3] = 0.0
        H[:, ::4] = 0.0
    cache = algebra._BlockWeightCache()
    bounds = [cache.support_bounds(factor)[0] for factor in factors]
    block = algebra._recovered_level_joint(disc, level, H, bounds, cache)
    assert block is not None
    monkeypatch.setattr(algebra, "_RECOVERED_SPAN", -1)  # leaves every block to the general route
    general = algebra._contract_level_joint(disc, level, H, cache)
    supports = [np.abs(cache.recovered_support(gm)[0]) for gm in (disc, level)]
    assert np.all(np.abs(block - general) <= 2.0**-44 * (supports[0].T @ H @ supports[1]))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "exponents",
    [
        (300, -300, 300, -300),
        (-300, 300, -300, 300),
        (600, 600, -600, -600),
        (-600, -600, 600, 600),
    ],
    ids=["large bases", "large maps", "spline past the range", "level past the range"],
)
def test_a_level_cross_outside_the_ordinary_range_keeps_its_cancelled_entries(exponents):
    """Pins the exact route where a factor leaves ``[2**-128, 2**128]``.

    There a cancelled support entry is evaluated from its exact terms, so the block keeps a few
    units of relative accuracy as it does in the ordinary range, and a support that float64 cannot
    hold does not stop a block it can. The sizes cancel over the pair, so every case has the block
    of the unscaled one.
    """
    from fractions import Fraction

    disc, level, W = _cancelling_level_pair(exponents)
    block = algebra._cross_gram(disc, level, W, algebra._BlockWeightCache())
    exact = _exact_level_cross(*_cancelling_level_pair())
    for got, value in zip(block.ravel(), exact.ravel(), strict=True):
        assert abs(Fraction(got) - value) <= Fraction(1, 2**40) * abs(value)
