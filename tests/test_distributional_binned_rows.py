"""A binned layout's rows and row products, read from its bin tables, equal the dense design's."""

from __future__ import annotations

import dataclasses
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from superglm._frame import as_eager_frame
from superglm._group_matrix import _lookup_tables as lookup_tables
from superglm._group_matrix._group_matrix_discretized import DiscretizedSSPGroupMatrix
from superglm._group_matrix._group_matrix_kernels import _ssp_gram_needs_exact
from superglm._parallel import parallel_config
from superglm.distributional import GaussianLS, TweedieLSS
from superglm.distributional._row_design import BoundedPredictorMatrix
from superglm.distributional.layout import build_stacked_layout
from superglm.distributional.predictor import Predictor, compile_predictors
from superglm.distributional.solver import binned_rows as br
from superglm.distributional.solver.assembly import dense_predictor_matrices
from superglm.features import Categorical, Numeric, RandomEffect, Spline, SplineCategorical
from superglm.features.interaction import NumericCategorical, TensorInteraction
from superglm.features.polynomial import Polynomial
from superglm.group_matrix import DesignMatrix

from ._distributional_weights import resolved_prior

U = 2.0**-53
N = 640


def _layout(k_parameters: int, discrete: bool = True, dense: bool = True):
    rng = np.random.default_rng(8810 + k_parameters)
    frame = as_eager_frame(
        pd.DataFrame(
            {
                "x": rng.uniform(-1, 1, N),
                "z": rng.uniform(-1, 1, N),
                "d": rng.normal(size=N),
                "g": rng.choice(list("abc"), N),
                "h": rng.choice(list("pqrs"), N),
                "r": rng.choice([f"l{i}" for i in range(23)], N),
            }
        )
    )
    family = GaussianLS() if k_parameters == 2 else TweedieLSS()
    names = [parameter.name for parameter in family.parameters]
    predictors = [
        Predictor(
            names[0],
            {
                "x": Spline(kind="cr", n_knots=6),
                "z": Spline(kind="cr", n_knots=5),
                "g": Categorical(base="a"),
                **({"d": Numeric()} if dense else {}),
                "r": RandomEffect(),
            },
            interaction_specs={"x:z": TensorInteraction("x", "z", n_knots=(4, 4))},
        ),
        Predictor(
            names[1],
            {
                "x": Spline(kind="cr", n_knots=5),
                "h": Categorical(base="p"),
                **({"d": Numeric()} if dense else {}),
            },
            interaction_specs={"x:h": SplineCategorical("x", "h")},
        ),
    ]
    if k_parameters == 3:
        predictors.append(Predictor(names[2], {"z": Spline(kind="cr", n_knots=4)}))
    compiled = compile_predictors(
        frame,
        resolved_prior(np.ones(N)),
        family.parameters,
        predictors,
        model_discrete=discrete,
        n_bins_config=24,
    )
    layout = build_stacked_layout(compiled)
    matrices = dense_predictor_matrices(layout)
    return layout, matrices, tuple(state.coefficient_slice for state in layout.predictors), rng


def _kind(term) -> str:
    """The name of the group type a term's rows come from; empty for the intercept."""
    return type(term.groups[0]).__name__ if term.groups else ""


def _within(got, reference, width):
    """got within 8 p u of the dense rows, normwise: the tables' B R against the rows'."""
    return bool(
        np.max(np.abs(got - reference), initial=0.0)
        <= 8 * width * U * np.max(np.abs(reference), initial=0.0)
    )


@pytest.fixture(params=[2, 3], ids=["K2", "K3"])
def problem(request):
    return _layout(request.param)


def test_fixture_covers_every_group_kind(problem):
    layout = problem[0]
    kinds = {type(g).__name__ for state in layout.predictors for g in state.design.group_matrices}
    assert kinds == {
        "DiscretizedSSPGroupMatrix",
        "DiscretizedTensorGroupMatrix",
        "DiscretizedSplineCategoricalGroupMatrix",
        "CategoricalGroupMatrix",
        "RandomEffectGroupMatrix",
        "DenseGroupMatrix",
    }
    assert br.binned_layout(layout)


@pytest.mark.parametrize("rows", [(0, N), (13, 13), (31, 500)])
def test_rows_equal_the_dense_design_rows(problem, rows):
    layout, matrices, _slices, _rng = problem
    reader = br.binned_rows(layout)
    start, stop = rows
    for q, matrix in enumerate(matrices):
        got = reader.rows(q, start, stop)
        assert got.shape == (stop - start, matrix.shape[1]) and got.flags.c_contiguous
        assert _within(got, matrix[start:stop], matrix.shape[1])


def _compressed_layout(dense: bool = True):
    """An exact-mode layout on integer covariates, which compresses each spline to its supports."""
    rng = np.random.default_rng(3)
    n = 1500
    frame = as_eager_frame(
        pd.DataFrame(
            {
                "a": rng.integers(18, 60, n).astype(float),
                "b": rng.integers(0, 12, n).astype(float),
                "d": rng.normal(size=n),
                "g": rng.choice(list("abc"), n),
                "h": rng.choice(list("pqrs"), n),
            }
        )
    )
    family = GaussianLS()
    names = [parameter.name for parameter in family.parameters]
    predictors = [
        Predictor(
            names[0],
            {
                "a": Spline(kind="cr", n_knots=6),
                "g": Categorical(base="a"),
                "h": Categorical(base="p"),
                **({"d": Numeric()} if dense else {}),
            },
            interaction_specs={"a:h": SplineCategorical("a", "h")},
        ),
        Predictor(names[1], {"b": Spline(kind="cr", n_knots=5), "h": Categorical(base="p")}),
    ]
    compiled = compile_predictors(
        frame, resolved_prior(np.ones(n)), family.parameters, predictors, model_discrete=False
    )
    layout = build_stacked_layout(compiled)
    matrices = dense_predictor_matrices(layout)
    return layout, matrices, tuple(state.coefficient_slice for state in layout.predictors), rng


def test_support_compressed_layouts_equal_the_dense_rows():
    """Exact fits on few-valued covariates keep support-compressed splines and levels,
    which binned_layout admits: their gathered rows match the dense rows."""
    layout, matrices, _slices, _rng = _compressed_layout()
    kinds = {type(g).__name__ for state in layout.predictors for g in state.design.group_matrices}
    assert {
        "SupportCompressedSSPGroupMatrix",
        "SupportCompressedSplineCategoricalGroupMatrix",
    } <= kinds
    reader = br.binned_rows(layout)
    for q, matrix in enumerate(matrices):
        assert _within(reader.rows(q, 31, 900), matrix[31:900], matrix.shape[1])


@pytest.mark.parametrize("support", ["scaled", "float32"])
def test_binned_rows_admit_supports_outside_the_fast_gram_route(support):
    layout, matrices, _slices, _rng = _layout(2)
    group = next(
        group
        for group in layout.predictors[0].design.group_matrices
        if type(group) is DiscretizedSSPGroupMatrix
    )
    if support == "scaled":
        group.B_unique = np.ldexp(group.B_unique, 200)
        group.R_inv = np.ldexp(group.R_inv, -200)
        assert _ssp_gram_needs_exact(group.B_unique, group.R_inv)
    else:
        # Compare products on the same quantized support in both readers.
        group.B_unique = group.B_unique.astype(np.float32).astype(np.float64)
        matrices = dense_predictor_matrices(layout)
        group.B_unique = group.B_unique.astype(np.float32)
    reader = br.binned_rows(layout)
    assert reader is not None
    for q, matrix in enumerate(matrices):
        assert _within(reader.rows(q, 31, 500), matrix[31:500], matrix.shape[1])


def test_exact_route_layouts_have_no_reader():
    layout = _layout(2, discrete=False)[0]
    assert not br.binned_layout(layout)
    assert br.binned_rows(layout) is None
    with pytest.raises(ValueError, match="binned layout"):
        br.BinnedRows(layout)


@pytest.mark.parametrize("kind", ["table", "dense"])
def test_a_non_finite_design_is_refused_as_the_dense_rows_refuse_it(problem, kind, monkeypatch):
    """A non-finite support table or dense column raises the dense rows' ``ValueError``."""
    original = br._terms

    def poisoned(state):
        terms = list(original(state))
        for i, term in enumerate(terms):
            if term.dense if kind == "dense" else _kind(term) == "DiscretizedSSPGroupMatrix":
                table = np.array(term.table, dtype=np.float64)
                table[0, 0] = np.nan if kind == "dense" else np.inf
                terms[i] = dataclasses.replace(term, table=table)
                break
        return tuple(terms)

    monkeypatch.setattr(br, "_terms", poisoned)
    with pytest.raises(ValueError, match="must be finite"):
        br.BinnedRows(problem[0])


def test_rows_outside_the_design_are_refused(problem):
    reader = br.binned_rows(problem[0])
    for start, stop in ((-1, 3), (5, 4), (0, N + 1)):
        with pytest.raises(ValueError, match="inside the design"):
            reader.rows(0, start, stop)


def test_tables_are_formed_once_and_no_dense_rows_are_read(problem, monkeypatch):
    """The reader forms each predictor's tables at construction; its row reads form no
    dense design rows and re-form no table."""
    layout, matrices, _slices, _rng = problem
    built = []
    original = br._terms
    monkeypatch.setattr(br, "_terms", lambda state: built.append(state) or original(state))

    def forbidden(*args, **kwargs):
        pytest.fail("the reader formed dense design rows")

    for state in layout.predictors:
        for group in state.design.group_matrices:
            if type(group).__name__ != "DenseGroupMatrix":
                monkeypatch.setattr(type(group), "toarray", forbidden)
    monkeypatch.setattr(DesignMatrix, "toarray", forbidden)
    monkeypatch.setattr(BoundedPredictorMatrix, "__getitem__", forbidden)
    reader = br.binned_rows(layout)
    # Re-forming a table needs ``R``: take it away once the reader holds its tables.
    for state in layout.predictors:
        for group in state.design.group_matrices:
            if hasattr(group, "R_inv"):
                monkeypatch.setattr(group, "R_inv", None)
    for q in range(len(matrices)):
        for start in range(0, N, 97):
            reader.rows(q, start, min(start + 97, N))
    assert len(built) == len(layout.predictors)


def test_rows_repeat_their_bits(problem):
    layout = problem[0]
    first, second = br.binned_rows(layout), br.binned_rows(layout)
    for q in range(len(layout.predictors)):
        np.testing.assert_array_equal(first.rows(q, 0, N), first.rows(q, 0, N))
        np.testing.assert_array_equal(first.rows(q, 7, 300), second.rows(q, 7, 300))


def test_the_score_task_costs_its_row_passes_not_its_columns(monkeypatch):
    """``X' v`` reads each row once per group, then its bins through its basis. Mutation check:
    a cost of rows times columns makes this the queue's largest task and caps the pool."""
    from superglm.distributional.solver import assembly

    layout, _matrices, _slices, _rng = _layout(2, dense=False)
    queued = []
    run = assembly.run_block_tasks

    def spy(tasks, cache, profile, *, dispatch_bound=False, row_visits=False):
        assert dispatch_bound and row_visits
        queued.extend(tasks)
        run(tasks, cache, profile, dispatch_bound=dispatch_bound, row_visits=row_visits)

    monkeypatch.setattr(assembly, "run_block_tasks", spy)
    width = layout.n_coefficients
    accumulator = assembly.GroupedGeometryAccumulator(
        layout, penalty=np.zeros((width, width)), coefficients=np.zeros(width)
    )
    plans = assembly._grouped_predictor_plans(layout)
    accumulator.add_block(plans, np.zeros((N, 2)), np.zeros((3, N)))
    score = queued[-1]
    assert score.cost < N * width


def test_row_products_equal_the_dense_rows_times_the_coefficients(problem):
    layout, matrices, _slices, rng = problem
    reader = br.binned_rows(layout)
    for q, matrix in enumerate(matrices):
        coefficients = rng.normal(size=(matrix.shape[1], 3))
        products = reader.row_products(q, coefficients)
        for rows in (slice(0, N), slice(13, 13), slice(31, 500)):
            reference = matrix[rows] @ coefficients
            got = products(rows)
            assert got.shape == reference.shape
            assert _within(got, reference, matrix.shape[1])


def _inverse(layout, rng):
    """A symmetric positive definite stand-in for ``H^-1`` on the whole layout."""
    root = rng.normal(size=(layout.n_coefficients, layout.n_coefficients))
    return root @ root.T / layout.n_coefficients + np.eye(layout.n_coefficients)


def _dense_leverages(matrices, slices, inverse):
    """``G_i`` from the dense rows, in packed order: the reference the tables must reproduce."""
    pairs = br.packed_pairs(len(matrices))
    blocks = np.empty((len(matrices[0]), len(pairs)))
    for channel, (left, right) in enumerate(pairs):
        product = matrices[left] @ inverse[slices[left], slices[right]]
        blocks[:, channel] = np.einsum("ij,ij->i", product, matrices[right])
    return blocks


@pytest.mark.parametrize("case", ["K2", "K3", "compressed"])
def test_leverages_equal_the_dense_row_products(case, monkeypatch):
    monkeypatch.setattr(lookup_tables, "_GATHER_ROWS", 64)
    if case == "compressed":
        layout, matrices, slices, rng = _compressed_layout(dense=False)
    else:
        layout, matrices, slices, rng = _layout(int(case[1]), dense=False)
    inverse = _inverse(layout, rng)
    with parallel_config(n_jobs=4):  # several gather blocks
        got = br.binned_rows(layout).leverages(inverse, slices)
    reference = _dense_leverages(matrices, slices, inverse)
    assert got.shape == reference.shape
    assert _within(got, reference, layout.n_coefficients)


def test_too_many_table_bytes_keep_the_row_products(monkeypatch):
    layout, _matrices, slices, rng = _layout(2)
    inverse = _inverse(layout, rng)
    reader = br.binned_rows(layout)
    assert reader.leverages(inverse, slices) is not None
    with parallel_config(max_memory=1 << 16):
        assert reader.leverages(inverse, slices) is None
    monkeypatch.setattr(br, "_LEVERAGE_MAX_CELLS", 1)
    assert reader.leverages(inverse, slices) is None


def _wide_random_effect(levels: int):
    """One row per level of a random effect beside a spline: its own table would be square."""
    frame = as_eager_frame(
        pd.DataFrame({"r": [f"l{i}" for i in range(levels)], "x": np.linspace(-1, 1, levels)})
    )
    family = GaussianLS()
    names = [parameter.name for parameter in family.parameters]
    compiled = compile_predictors(
        frame,
        resolved_prior(np.ones(levels)),
        family.parameters,
        [
            Predictor(names[0], {"x": Spline(kind="cr", n_knots=5), "r": RandomEffect()}),
            Predictor(names[1], {"x": Spline(kind="cr", n_knots=4)}),
        ],
        model_discrete=True,
        n_bins_config=24,
    )
    layout = build_stacked_layout(compiled)
    slices = tuple(state.coefficient_slice for state in layout.predictors)
    return layout, dense_predictor_matrices(layout), slices


@pytest.mark.pins_behaviour
def test_a_wide_random_effect_reads_its_own_diagonal_not_a_square_table(monkeypatch):
    """600 levels: the random effect's own pair reads 601 cells of its table's diagonal, inside a
    1 MiB budget its whole table (361,201 cells, 2.9 MB) would exceed. Mutation check: reading a
    term's own pair through its whole table declines under the same budget. Pins behaviour master
    already has: the threaded gathers keep the diagonal read inside the budget."""
    layout, matrices, slices = _wide_random_effect(600)
    rng = np.random.default_rng(600)
    size = layout.n_coefficients
    noise = rng.normal(size=(size, size))
    inverse = np.eye(size) + (noise + noise.T) / (2.0 * size)
    reader = br.binned_rows(layout)
    with parallel_config(max_memory=1 << 22):
        # A first pass loads the pool's threading layer; measure a fresh reader after it.
        br.binned_rows(layout).leverages(inverse, slices)
        tracemalloc.start()
        try:
            got = reader.leverages(inverse, slices)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert got is not None and peak < 1 << 20
        assert _within(got, _dense_leverages(matrices, slices, inverse), size)
        same = br.BinnedRows._same_codes
        monkeypatch.setattr(
            br.BinnedRows,
            "_same_codes",
            lambda self, terms, sizes, t, u: t != u and same(self, terms, sizes, t, u),
        )
        assert br.binned_rows(layout).leverages(inverse, slices) is None


def test_leverages_read_shared_rows_on_the_diagonal_and_dot_wide_support_pairs(monkeypatch):
    """A term with itself, and the two predictors' splines of one covariate, read a diagonal of
    one cell per bin; a spline or an effect's levels against the tensor's occupied cells (more
    cells than rows) dots rows instead of forming its table. The leverages still equal the dense
    rows'."""
    layout, matrices, slices, rng = _layout(2, dense=False)
    inverse = _inverse(layout, rng)
    seen = {}
    gather = br.gather_jobs

    def spy(codes, pairs, flat, dot_pairs, left, right, out, beside):
        seen["pairs"], seen["dots"] = pairs.copy(), dot_pairs.copy()
        return gather(codes, pairs, flat, dot_pairs, left, right, out, beside)

    monkeypatch.setattr(br, "gather_jobs", spy)
    reader = br.binned_rows(layout)
    got = reader.leverages(inverse, slices)
    assert _within(got, _dense_leverages(matrices, slices, inverse), layout.n_coefficients)
    terms = reader._flat_terms()
    sizes = [br._table_rows(term) for _, term in terms]
    diagonal = {(int(t), int(u)) for _, t, u, _, second in seen["pairs"] if second == 0}
    assert {(t, t) for t in range(len(terms))} <= diagonal
    splines = [t for t, (_, term) in enumerate(terms) if _kind(term) == "DiscretizedSSPGroupMatrix"]
    assert any(t != u and {t, u} <= set(splines) for t, u in diagonal)
    for _, x, y, *_ in seen["dots"]:
        assert sizes[x] * sizes[y] > reader.n
        assert terms[y][1].table is not None
    assert {terms[x][1].one_hot for _, x, *_ in seen["dots"]} == {False, True}


def _set_weights(layout, rng, sets: int = 3):
    """Row weights of either sign for every packed channel and ``sets`` sets, C-order."""
    channels = len(br.packed_pairs(len(layout.predictors)))
    return rng.normal(size=(channels, layout.predictors[0].design.n, sets))


def _row_factors(weights):
    """``(first, eta)`` whose ``sum_q first[q, :, c] eta[q]`` are the row weights ``weights[c]``."""
    channels, n, _sets = weights.shape
    return np.repeat(np.eye(channels)[:, None, :], n, axis=1), weights


def _crosses(reader, weights, slices, width):
    return reader.crosses(*_row_factors(weights), slices, width)


def _absolute_grams(matrices, slices, weights):
    """``|X|' |W_j| |X|`` for every set: the scale of each Gram entry's rounding."""
    width = sum(matrix.shape[1] for matrix in matrices)
    out = np.zeros((weights.shape[2], width, width))
    for channel, (left, right) in enumerate(br.packed_pairs(len(matrices))):
        rows, columns = np.abs(matrices[left]), np.abs(matrices[right])
        for j in range(weights.shape[2]):
            block = rows.T @ (np.abs(weights[channel, :, j])[:, None] * columns)
            out[j, slices[left], slices[right]] += block
            if left != right:
                out[j, slices[right], slices[left]] += block.T
    return out


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("case", ["K2", "K3", "compressed"])
def test_crosses_equal_the_group_route_for_every_set(case):
    """One sweep of each term pair for every set equals one group-route Gram per set: both sum
    the same rows in other orders, from tables within ``8 p u`` of the rows, so each entry is
    within ``2 (n + 16 p) u`` of ``|X|' |W| |X|``. The fixtures reach every pair form. Pins
    the bound master already meets, now that pairs share their row sums."""
    from superglm.distributional.solver.assembly import grouped_curvature

    if case == "compressed":
        layout, matrices, slices, rng = _compressed_layout(dense=False)
    else:
        layout, matrices, slices, rng = _layout(int(case[1]), dense=False)
    weights = _set_weights(layout, rng)
    width = layout.n_coefficients
    reader = br.binned_rows(layout)
    got = _crosses(reader, weights, slices, width)
    forms = {form for _t, _u, form, _x, _y in reader._cross_pairs()[0]}
    if case != "compressed":
        assert forms == {br.CROSS_DIAGONAL, br.CROSS_TABLE, br.CROSS_ACCUMULATE}
    n = weights.shape[1]
    bound = 2 * (n + 16 * width) * U * _absolute_grams(matrices, slices, weights)
    for j in range(weights.shape[2]):
        reference = grouped_curvature(layout, weights[:, :, j])
        assert np.all(np.abs(got[j] - reference) <= bound[j])
    np.testing.assert_array_equal(got, np.transpose(got, (0, 2, 1)))


def test_crosses_decline_exact_arithmetic_and_a_small_budget():
    """The group route keeps weights it must sum exactly (``_ssp_gram_needs_exact``) and
    scratch past a quarter of ``max_memory``."""
    layout, _matrices, slices, rng = _layout(2)
    reader = br.binned_rows(layout)
    weights = _set_weights(layout, rng)
    assert _crosses(reader, weights, slices, layout.n_coefficients) is not None
    with parallel_config(max_memory=1 << 16):
        assert _crosses(reader, weights, slices, layout.n_coefficients) is None
    weights[0, 5, 1] = 1e-200
    assert _ssp_gram_needs_exact(weights.reshape(-1, weights.shape[2]))
    assert _crosses(reader, weights, slices, layout.n_coefficients) is None


def test_leverages_keep_their_bits_at_every_worker_count(monkeypatch):
    """The gathers run in row blocks on the fit's crew, one block per worker, each row written
    by one block in a fixed order: one block and four give the same bits."""
    monkeypatch.setattr(lookup_tables, "_GATHER_ROWS", 64)
    layout, _matrices, slices, rng = _layout(3, dense=False)
    inverse = _inverse(layout, rng)
    reader = br.binned_rows(layout)
    with parallel_config(n_jobs=1):
        serial = reader.leverages(inverse, slices)
    with parallel_config(n_jobs=4):
        pooled = reader.leverages(inverse, slices)
    np.testing.assert_array_equal(serial, pooled)


@pytest.mark.pins_behaviour
def test_crosses_keep_their_bits_at_every_worker_count():
    """Each term pair is one task writing its own block, its rows summed in row order. Pins
    behaviour master already has (its crosses were serial): threading them keeps the bits."""
    layout, _matrices, slices, rng = _layout(3, dense=False)
    weights = _set_weights(layout, rng)
    reader = br.binned_rows(layout)
    with parallel_config(n_jobs=1):
        serial = _crosses(reader, weights, slices, layout.n_coefficients)
    with parallel_config(n_jobs=4):
        pooled = _crosses(reader, weights, slices, layout.n_coefficients)
    np.testing.assert_array_equal(serial, pooled)


@pytest.mark.parametrize("case", ["K2", "K3", "compressed"])
def test_direction_rows_are_the_row_products_of_every_row(case, monkeypatch):
    """One gather per predictor adds the terms' ``T C`` in the order the row products add them,
    so it gives their bits, in row blocks at any worker count."""
    monkeypatch.setattr(br, "_PRODUCT_ROWS", 64)
    if case == "compressed":
        layout, _matrices, slices, rng = _compressed_layout(dense=False)
    else:
        layout, _matrices, slices, rng = _layout(int(case[1]), dense=False)
    coefficients = rng.normal(size=(layout.n_coefficients, 4))
    reader = br.binned_rows(layout)
    with parallel_config(n_jobs=1):
        serial = reader.direction_rows(coefficients, slices)
    with parallel_config(n_jobs=4):
        pooled = reader.direction_rows(coefficients, slices)
    np.testing.assert_array_equal(serial, pooled)
    for q, block in enumerate(slices):
        reference = reader.row_products(q, coefficients[block])(slice(0, reader.n))
        np.testing.assert_array_equal(serial[q], reference)


def test_crosses_read_the_range_of_the_factors_their_tables_round():
    """Basis rows ``[1, 1, 1]`` on the coefficient column ``[2**150, 1, -2**150]``: the table
    rounds the column to zero, while the group route, which reads the factors' range, sums it
    exactly to the unit-weight Gram entry ``n``. The batched route declines such factors rather
    than drop that entry. Mutation check: reading the range on the tables admits the zero
    table and returns 0."""
    from superglm.distributional.solver.assembly import grouped_curvature

    layout, _matrices, slices, _rng = _layout(2, dense=False)
    group = next(
        group
        for group in layout.predictors[0].design.group_matrices
        if type(group) is DiscretizedSSPGroupMatrix
    )
    group.B_unique = np.zeros_like(group.B_unique)
    group.B_unique[:, :3] = 1.0
    group.R_inv = np.zeros_like(group.R_inv)
    group.R_inv[:3, 0] = [2.0**150, 1.0, -(2.0**150)]
    weights = np.zeros((len(br.packed_pairs(2)), N, 1))
    weights[0] = 1.0
    reader = br.binned_rows(layout)
    column = next(
        slices[0].start + term.columns.start
        for _, term in reader._flat_terms()
        if term.groups == (group,)
    )
    assert grouped_curvature(layout, weights[:, :, 0])[column, column] == N
    assert _crosses(reader, weights, slices, layout.n_coefficients) is None


@pytest.mark.parametrize("reader_pass", ["leverages", "crosses"])
def test_an_index_past_the_budget_is_declined_before_it_is_formed(reader_pass):
    """The ``(terms, n)`` index of the 10-term, 640-row fixture takes 25,600 bytes; under a
    16 KiB budget (a 4,096-byte quarter) both passes decline before forming it, so memory
    pressure reaches the row-wise fallback without that allocation. Mutation check: comparing
    two equal-sized supports' codes before the budget check forms and keeps the index."""
    layout, _matrices, slices, rng = _layout(2, dense=False)
    reader = br.binned_rows(layout)
    index_bytes = 4 * len(reader._flat_terms()) * reader.n
    assert index_bytes == 25_600
    inputs = {
        "leverages": (_inverse(layout, rng), slices),
        "crosses": (*_row_factors(_set_weights(layout, rng)), slices, layout.n_coefficients),
    }[reader_pass]
    with parallel_config(max_memory=16 << 10):
        tracemalloc.start()
        try:
            got = getattr(reader, reader_pass)(*inputs)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert got is None and reader._codes is None
    assert peak < index_bytes


def _relabelled_layout():
    """Exact mode on integer covariates, both predictors on the same columns: each support's
    codes in one predictor relabel the other's, and its wide pairs accumulate."""
    rng = np.random.default_rng(29)
    n = 1500
    frame = as_eager_frame(
        pd.DataFrame(
            {
                "a": rng.integers(18, 90, n).astype(float),
                "b": rng.integers(0, 40, n).astype(float),
                "h": rng.choice(list("pqrs"), n),
            }
        )
    )
    family = GaussianLS()
    names = [parameter.name for parameter in family.parameters]
    predictors = [
        Predictor(
            names[0],
            {
                "a": Spline(kind="cr", n_knots=6),
                "b": Spline(kind="cr", n_knots=5),
                "h": Categorical(base="p"),
            },
        ),
        Predictor(
            names[1],
            {
                "a": Spline(kind="cr", n_knots=4),
                "b": Spline(kind="cr", n_knots=3),
                "h": Categorical(base="p"),
            },
        ),
    ]
    compiled = compile_predictors(
        frame, resolved_prior(np.ones(n)), family.parameters, predictors, model_discrete=False
    )
    layout = build_stacked_layout(compiled)
    matrices = dense_predictor_matrices(layout)
    return layout, matrices, tuple(state.coefficient_slice for state in layout.predictors), rng


def _cross_blocks(reader, weights, slices, width, wanted):
    """The blocks, before symmetrising, of the cross-product groups whose form is ``wanted``."""
    batches, *packed = reader._cross_packing(slices)
    out = np.zeros((weights.shape[2], width, width))
    for heads, bounds, members in batches:
        for g in np.flatnonzero([wanted(head) for head in heads]):
            pairs = members[bounds[g] : bounds[g + 1]]
            assert lookup_tables._cross_job(
                heads[g : g + 1], np.array([0, len(pairs)]), pairs, reader._index(), *packed,
                *_row_factors(weights), out,
            )  # fmt: skip
    return out


def _own_tables(reader, weights, slices, width):
    """Each diagonal and table pair on the table of row sums it forms itself."""
    from superglm.distributional.solver.packing import packed_pairs

    terms = reader._flat_terms()
    codes = reader._index()
    channels = {pair: index for index, pair in enumerate(packed_pairs(len(reader._terms)))}
    out = np.zeros((weights.shape[2], width, width))
    for t, u, form, x, y in reader._cross_pairs()[0]:
        if form == br.CROSS_ACCUMULATE:
            continue
        (q, term_t), (r, term_u) = terms[t], terms[u]
        (table_x, m_x, w_x, hot_x), (table_y, m_y, w_y, hot_y) = (
            br._cross_operand(terms[x][1]),
            br._cross_operand(terms[y][1]),
        )
        beside = 0 if form == br.CROSS_DIAGONAL else m_y
        counts = np.zeros((m_x * max(1, beside), weights.shape[2]))
        lookup_tables._hist_columns(codes[x], codes[y], beside, weights[channels[(q, r)]], counts)
        lookup_tables._pair_cross(
            form, codes[x], codes[y], counts, table_x, table_y, m_x, m_y,
            w_x, w_y, hot_x, hot_y, x == t, out, slices[q].start + term_t.columns.start,
            slices[r].start + term_u.columns.start, t != u,
        )  # fmt: skip
    return out


def test_pairs_on_one_row_partition_share_their_row_sums(monkeypatch):
    """Owner of the groups: the reader. Pairs whose columns partition the rows alike read one
    table of row sums: a diagonal or table pair reads it relabelled, bit for bit the table it
    forms itself; an accumulating pair reads the row sums of its partition's cells, whose
    crosses stay within the group route's ``2 (n + 16 p) u`` of ``|X|' |W| |X|``. Mutations:
    reading the lead's cells unrelabelled, and the partition cells' codes misplaced."""
    from superglm.distributional.solver.assembly import grouped_curvature

    layout, matrices, slices, rng = _relabelled_layout()
    width = layout.n_coefficients
    weights = _set_weights(layout, rng)
    reader = br.binned_rows(layout)
    groups, _ = reader._cross_groups()
    reads = [read for _lead, members in groups for _pair, read in members]
    assert any(isinstance(read, np.ndarray) for read in reads)
    assert any(isinstance(read, tuple) for read in reads)
    # A lead pair's head reads its terms' codes, a partition's its cells'.
    tables = _cross_blocks(reader, weights, slices, width, lambda head: head[1] >= 0)
    crosses = _crosses(reader, weights, slices, width)
    np.testing.assert_array_equal(tables, _own_tables(reader, weights, slices, width))
    bound = 2 * (weights.shape[1] + 16 * width) * U * _absolute_grams(matrices, slices, weights)
    for j in range(weights.shape[2]):
        assert np.all(np.abs(crosses[j] - grouped_curvature(layout, weights[:, :, j])) <= bound[j])

    monkeypatch.setattr(br.BinnedRows, "_cell_map", lambda self, lead, member, sizes: None)
    unrelabelled = _cross_blocks(
        br.binned_rows(layout), weights, slices, width, lambda head: head[1] >= 0
    )
    assert not np.array_equal(unrelabelled, tables)
    monkeypatch.undo()
    cells = br.BinnedRows._partition_cells

    def misplaced(self, classes):
        cell_of_row, labels = cells(self, classes)
        return cell_of_row, labels[::-1]

    monkeypatch.setattr(br.BinnedRows, "_partition_cells", misplaced)
    misread = _crosses(br.binned_rows(layout), weights, slices, width)
    assert not all(
        np.all(np.abs(misread[j] - grouped_curvature(layout, weights[:, :, j])) <= bound[j])
        for j in range(weights.shape[2])
    )


def _discrete_layout(columns, location, scale, location_intercept=True):
    """A discrete GaussianLS layout on ``columns``, one bin per distinct value."""
    n = len(next(iter(columns.values())))
    frame = as_eager_frame(pd.DataFrame(columns))
    family = GaussianLS()
    names = [parameter.name for parameter in family.parameters]
    predictors = [
        Predictor(names[0], location, intercept=location_intercept),
        Predictor(names[1], scale),
    ]
    compiled = compile_predictors(
        frame,
        resolved_prior(np.ones(n)),
        family.parameters,
        predictors,
        model_discrete=True,
        n_bins_config=n,
    )
    layout = build_stacked_layout(compiled)
    matrices = dense_predictor_matrices(layout)
    return layout, matrices, tuple(state.coefficient_slice for state in layout.predictors)


def _crosses_match_the_group_route(layout, matrices, slices, got, weights):
    from superglm.distributional.solver.assembly import grouped_curvature

    bound = 2 * (weights.shape[1] + 16 * layout.n_coefficients) * U
    bound = bound * _absolute_grams(matrices, slices, weights)
    return all(
        np.all(np.abs(got[j] - grouped_curvature(layout, weights[:, :, j])) <= bound[j])
        for j in range(weights.shape[2])
    )


@pytest.mark.pins_behaviour
def test_two_partitions_join_in_scratch_proportional_to_their_rows():
    """Pins the memory of a join: two 2,048-bin supports on 4,096 rows, ``z`` being ``x`` with
    its last two rows swapped. Their pair accumulates, and its two partitions make 2,050 joint cells. Numbering them
    takes scratch proportional to the rows and codes read, never the supports' product, so
    the crosses keep within an 8 MiB ``max_memory`` (its quarter bounds the jobs' scratch)
    and equal the group route. Cells are numbered by first appearance, as a dictionary does.
    Mutation check: the unfixed planning forms the 2,048 x 2,048 grid, 32 MiB, before the
    scratch-budget check."""
    bins = 2048
    x = np.tile(np.arange(bins, dtype=float), 2)
    z = x.copy()
    z[-2:] = z[-2:][::-1]
    layout, matrices, slices = _discrete_layout(
        {"x": x, "z": z},
        {"x": Spline(kind="cr", n_knots=5)},
        {"z": Spline(kind="cr", n_knots=5)},
    )
    reader = br.binned_rows(layout)
    weights = _set_weights(layout, np.random.default_rng(5))
    budget = 8 << 20
    with parallel_config(max_memory=budget):
        # The first crosses compile their kernels, and the trace would count the compiler.
        _crosses(br.binned_rows(layout), weights, slices, layout.n_coefficients)
        tracemalloc.start()
        try:
            got = _crosses(reader, weights, slices, layout.n_coefficients)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak <= budget
    groups, _ = reader._cross_groups()
    joined = [lead for lead, _members in groups if not isinstance(lead, int)]
    assert [cells for _channel, _cell_of_row, cells in joined] == [bins + 2]
    assert got is not None
    assert _crosses_match_the_group_route(layout, matrices, slices, got, weights)

    codes, partitions = reader._index(), reader._row_partitions()
    classes = tuple(sorted({partition.klass for partition in partitions} - {-1}))
    assert len(classes) == 2
    first_seen: dict[tuple[int, int], int] = {}
    pairs = zip(
        partitions[classes[0]].rank[codes[classes[0]]],
        partitions[classes[1]].rank[codes[classes[1]]],
        strict=True,
    )
    expected = [first_seen.setdefault((int(a), int(b)), len(first_seen)) for a, b in pairs]
    cell_of_row, labels = reader._partition_cells(classes)
    np.testing.assert_array_equal(cell_of_row, expected)
    np.testing.assert_array_equal(labels, np.array(list(first_seen), dtype=np.int64))


def test_a_column_every_row_reads_alike_joins_an_accumulating_pair():
    """A one-level random effect's table keeps a row no data read, so beside a 64-bin spline
    on 64 rows its pair accumulates while every row reads one code. That column has no class
    of its own: the pair reads its one code at each of the spline's cells, and the crosses
    equal the group route. Mutation check: the unfixed grouping looks the column's class up
    among the spline's and raises ``ValueError``."""
    x = np.arange(64.0)
    layout, matrices, slices = _discrete_layout(
        {"x": x, "r": np.array(["one"] * 64)},
        {"x": Spline(kind="cr", n_knots=5), "r": RandomEffect()},
        {"x": Spline(kind="cr", n_knots=5)},
        location_intercept=False,
    )
    reader = br.binned_rows(layout)
    partitions = reader._row_partitions()
    accumulating = [
        (x_term, y_term)
        for _t, _u, form, x_term, y_term in reader._cross_pairs()[0]
        if form == br.CROSS_ACCUMULATE
    ]
    assert any(-1 in (partitions[a].klass, partitions[b].klass) for a, b in accumulating)
    weights = _set_weights(layout, np.random.default_rng(64))
    got = _crosses(reader, weights, slices, layout.n_coefficients)
    assert got is not None
    assert _crosses_match_the_group_route(layout, matrices, slices, got, weights)


def _kept_bytes(value, seen=None) -> int:
    """Bytes of the arrays ``value`` holds, each array once, a view as the array it views."""
    seen = set() if seen is None else seen
    while isinstance(value, np.ndarray) and isinstance(value.base, np.ndarray):
        value = value.base
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(_kept_bytes(item, seen) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_kept_bytes(item, seen) for item in value)
    return 0


@pytest.mark.parametrize("case", ["K2", "relabelled", "lines"])
def test_the_cross_plan_is_charged_against_max_memory_before_it_is_formed(case):
    """Owner: the fit's session, through its reader, for the fit. The cross plan (partition
    cells, codes at each cell, cell maps, their packing) grows with the rows and the
    accumulating pairs, so ``_cross_plan_bound`` bounds it before it is formed and the bound
    is charged beside the index and a job's scratch (its table's cells bounded alike). A quarter budget a byte short of the
    three declines with no plan formed; at the three the crosses form, and the plan they keep
    is within the bound. Mutation check: without the plan's charge the short budget forms
    and keeps the plan."""
    if case == "K2":
        layout, _matrices, slices, rng = _layout(2, dense=False)
    elif case == "relabelled":
        layout, _matrices, slices, rng = _relabelled_layout()
    else:
        layout, _matrices, slices, rng = _term_layout(*TERMS["curves_and_lines"][:2])
    weights = _set_weights(layout, rng)
    fresh = br.binned_rows(layout)
    index = 4 * len(fresh._flat_terms()) * fresh.n
    bound, bound_cells = fresh._cross_plan_bound()
    assert fresh._cross_groups()[1] <= bound_cells
    scratch = 16 * fresh._cross_job_cells() * weights.shape[2]
    needed = index + bound + scratch

    short = br.binned_rows(layout)
    with parallel_config(max_memory=4 * needed - 4):
        assert _crosses(short, weights, slices, layout.n_coefficients) is None
    assert short._cross_groups_plan is None and short._cross_packed is None

    reader = br.binned_rows(layout)
    with parallel_config(max_memory=4 * needed):
        assert _crosses(reader, weights, slices, layout.n_coefficients) is not None
    kept = _kept_bytes([reader._cross_groups_plan, reader._cross_packed, reader._partitions])
    assert 0 < kept <= bound


def test_a_fit_session_keeps_one_reader_per_layout():
    """Owner: the fit's session; one reader for a layout object, and another layout object,
    even an equal one, its own. A layout that is not binned has none."""
    from superglm.distributional.solver.solver import _DenseObservedReuseSession

    session = _DenseObservedReuseSession()
    layout, other = _layout(2, dense=False)[0], _layout(2, dense=False)[0]
    reader = session.binned_reader(layout)
    assert reader is not None and reader.layout is layout
    assert session.binned_reader(layout) is reader
    assert session.binned_reader(other) is not reader
    assert session.binned_reader(other).layout is other
    assert session.binned_reader(_layout(2, discrete=False)[0]) is None


# Curves per level and straight lines, each read as a lookup.


def _term_layout(*predictors, n=1200, levels=12):
    """A binned GaussianLS layout whose predictors are ``(features, interactions)``.

    ``j`` has a level of its own on some of the rows where ``h`` is at its base, so a curve per
    level of ``h`` and one per level of ``j`` are on disjoint rows.
    """
    rng = np.random.default_rng(71)
    h = rng.choice(list("pq"), n)
    frame = as_eager_frame(
        pd.DataFrame(
            {
                "x": rng.choice(np.linspace(-1, 1, 25), n),
                "z": rng.choice(np.linspace(0, 3, 31), n),
                "g": rng.choice(list("abcd"), n),
                "h": h,
                "j": np.where((h == "p") & (rng.random(n) < 0.6), "s", "r"),
                "l": rng.choice([f"l{i:02}" for i in range(levels)], n),
                "few": rng.choice(np.arange(6.0), n),
                "u": rng.normal(size=n),
                "v": rng.uniform(-2, 2, n),
            }
        )
    )
    family = GaussianLS()
    layout = build_stacked_layout(
        compile_predictors(
            frame,
            resolved_prior(np.ones(n)),
            family.parameters,
            [
                Predictor(spec.name, features, interaction_specs=interactions)
                for spec, (features, interactions) in zip(
                    family.parameters, predictors, strict=True
                )
            ],
            model_discrete=True,
            n_bins_config=24,
        )
    )
    matrices = dense_predictor_matrices(layout)
    return layout, matrices, tuple(state.coefficient_slice for state in layout.predictors), rng


def _x(knots=6):
    return Spline(kind="cr", n_knots=knots)


def _by(*pairs):
    """A curve of each pair's spline for each level of its categorical past the first."""
    return {f"{x}:{g}": SplineCategorical(x, g) for x, g in pairs}


def _cats(*names):
    return {name: Categorical(base="first") for name in names}


# Each case's two predictors, and how many terms the reader holds for each: the intercept, each
# feature, and the curves of each interaction.
TERMS = {
    "curves_of_two_levels": (
        ({"x": _x(), **_cats("h")}, _by(("x", "h"))),
        ({"x": _x(4)}, {}),
        (4, 2),
    ),
    "curves_of_many_levels": (
        ({"x": _x(), "z": _x(5), **_cats("l")}, _by(("x", "l"))),
        (_cats("h"), {}),
        (5, 2),
    ),
    "two_curve_interactions": (
        ({"x": _x(), "z": _x(5), **_cats("g", "l")}, _by(("x", "l"), ("z", "g"))),
        ({"z": _x(4)}, {}),
        (7, 2),
    ),
    "two_on_one_categorical": (
        ({"x": _x(), "z": _x(5), **_cats("g")}, _by(("x", "g"), ("z", "g"))),
        ({}, {}),
        (6, 1),
    ),
    "curves_in_two_predictors": (
        ({"x": _x(), **_cats("g")}, _by(("x", "g"))),
        ({"x": _x(4), "z": _x(4), **_cats("g", "l")}, _by(("x", "g"), ("z", "l"))),
        (4, 7),
    ),
    # One curve each, on disjoint rows: one term side by side, and two terms that read one index
    # column with another term between them.
    "interactions_on_disjoint_rows": (
        ({"x": _x(), "z": _x(5), **_cats("h", "j")}, _by(("x", "h"), ("z", "j"))),
        (
            {"x": _x(4), "z": _x(4), **_cats("h", "j")},
            {
                **_by(("x", "h")),
                "x:z": TensorInteraction("x", "z", n_knots=(4, 4)),
                **_by(("z", "j")),
            },
        ),
        (6, 8),
    ),
    "a_line_of_few_values": (
        ({"x": _x(), "few": Numeric(), **_cats("g")}, {}),
        ({"z": _x(4)}, {}),
        (4, 2),
    ),
    "a_line_of_distinct_values": (
        ({"x": _x(), "u": Numeric(), **_cats("g")}, {}),
        ({"z": _x(4)}, {}),
        (4, 2),
    ),
    "several_lines": (
        ({"u": Numeric(), "v": Polynomial(degree=3), "x": _x(), "few": Numeric()}, {}),
        ({"few": Numeric(), "x": _x(4), "v": Numeric()}, {}),
        (5, 4),
    ),
    "a_line_alone": (({"x": _x()}, {}), ({"u": Numeric()}, {}), (2, 2)),
    "a_line_for_each_level": (
        ({"x": _x(), "u": Numeric(), **_cats("g")}, {"u:g": NumericCategorical("u", "g")}),
        ({"x": _x(4)}, {}),
        (5, 2),
    ),
    "curves_and_lines": (
        (
            {"u": Numeric(), "x": _x(), "few": Numeric(), "z": _x(5), **_cats("g", "l")},
            _by(("x", "g"), ("z", "l")),
        ),
        ({"x": _x(4), "u": Numeric(), **_cats("g")}, _by(("x", "g"))),
        (9, 5),
    ),
}


def _crosses_match_the_dense_rows(matrices, slices, got, weights):
    """Each entry of ``X' W_j X`` within ``2 (n + 16 p) u`` of ``|X|' |W_j| |X|`` of the dense rows'."""
    width = sum(matrix.shape[1] for matrix in matrices)
    reference = np.zeros_like(got)
    for channel, (left, right) in enumerate(br.packed_pairs(len(matrices))):
        for j in range(weights.shape[2]):
            block = (matrices[left] * weights[channel, :, j, None]).T @ matrices[right]
            reference[j, slices[left], slices[right]] = block
            reference[j, slices[right], slices[left]] = block.T
    bound = 2 * (weights.shape[1] + 16 * width) * U * _absolute_grams(matrices, slices, weights)
    return bool(np.all(np.abs(got - reference) <= bound))


@pytest.mark.parametrize("case", TERMS)
def test_curves_and_lines_read_what_the_dense_rows_give(case, monkeypatch):
    """An interaction's curves are one term; the leverages, the direction rows and the
    cross-products of curves and lines equal the dense rows'. Mutation checks:
    rows no curve owns reading a curve's bin, a curve's table on another's rows or columns, a
    line's pair at the wrong scale or twice, and a line left out of the row products or read
    from another block's rows all fail here."""
    monkeypatch.setattr(lookup_tables, "_GATHER_ROWS", 64)
    monkeypatch.setattr(br, "_PRODUCT_ROWS", 97)
    location, scale, terms = TERMS[case]
    layout, matrices, slices, rng = _term_layout(location, scale)
    reader = br.binned_rows(layout)
    assert tuple(len(predictor) for predictor in reader._terms) == terms
    width = layout.n_coefficients
    for q, matrix in enumerate(matrices):
        assert _within(reader.rows(q, 31, 500), matrix[31:500], width)

    inverse = _inverse(layout, rng)
    leverages = reader.leverages(inverse, slices)
    assert _within(leverages, _dense_leverages(matrices, slices, inverse), width)

    weights = _set_weights(layout, rng)
    crosses = _crosses(reader, weights, slices, width)
    assert _crosses_match_the_dense_rows(matrices, slices, crosses, weights)
    np.testing.assert_array_equal(crosses, np.transpose(crosses, (0, 2, 1)))

    coefficients = rng.normal(size=(width, 4))
    rows = reader.direction_rows(coefficients, slices)
    for q, matrix in enumerate(matrices):
        assert _within(rows[q], matrix @ coefficients[slices[q]], width)
        products = reader.row_products(q, coefficients[slices[q]])
        assert _within(products(slice(31, 500)), rows[q, 31:500], width)


def test_a_diagonal_pair_reads_every_block_of_its_rows():
    """Two lines' cross-products on rows past one block, the last block ragged: the kernel's
    product of their rows in blocks is the whole product. Mutation check: the first block alone."""
    n = 2 * lookup_tables.CROSS_BLOCK_ROWS + 37
    rng = np.random.default_rng(3)
    left, right, weights = (rng.normal(size=(n, k)) for k in (2, 3, 4))
    out = np.zeros((4, 5, 5))
    lookup_tables._pair_cross(
        br.CROSS_DIAGONAL, np.zeros(0, np.int32), np.zeros(0, np.int32), weights, left, right,
        n, n, 2, 3, False, False, True, out, 0, 2, False,
    )  # fmt: skip
    expected = np.einsum("rj,ra,rb->jab", weights, left, right)
    scale = np.einsum("rj,ra,rb->jab", abs(weights), abs(left), abs(right))
    assert np.all(np.abs(out[:, :2, 2:] - expected) <= 2 * (n + 16) * U * scale)


def test_a_cross_job_reads_every_block_of_its_rows():
    """Row weights are formed a block of ``CROSS_BLOCK_ROWS`` rows at a time: past two blocks, the
    last ragged, every form's products (tables, accumulated rows, two lines) read every row.
    Mutation check: a block left out."""
    n = 2 * lookup_tables.CROSS_BLOCK_ROWS + 37
    layout, matrices, slices, rng = _term_layout(*TERMS["curves_and_lines"][:2], n=n)
    weights = _set_weights(layout, rng)
    got = _crosses(br.binned_rows(layout), weights, slices, layout.n_coefficients)
    assert _crosses_match_the_dense_rows(matrices, slices, got, weights)


@pytest.mark.parametrize("groups", [2, 100])
@pytest.mark.parametrize("case", ["K2", "K3", "lines"])
def test_cross_jobs_are_the_layouts_whatever_the_workers(case, groups, monkeypatch):
    """Which groups a job sweeps reads the layout alone: each pair's group is in one job, a job's
    groups are of one channel, and together they hold no more cells than the memory bound
    charges a job. Mutation checks: a partition that follows the workers, one that mixes
    channels, one that drops its last job and one that holds any number of cells."""
    monkeypatch.setattr(br, "_CROSS_JOB_GROUPS", groups)
    if case == "lines":
        layout, _matrices, slices, _rng = _term_layout(*TERMS["curves_and_lines"][:2])
    else:
        layout, _matrices, slices, _rng = _layout(int(case[1]), dense=False)
    partitions = []
    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            reader = br.binned_rows(layout)
            partitions.append(reader._cross_packing(slices)[0])
    for one, four in zip(*partitions, strict=True):
        for held, other in zip(one, four, strict=True):
            np.testing.assert_array_equal(held, other)
    pairs = []
    for heads, bounds, members in partitions[0]:
        assert len(heads) <= br._CROSS_JOB_GROUPS and len(set(heads[:, 7])) == 1
        assert heads[:, 8].sum() <= reader._cross_job_cells()
        assert bounds[-1] == len(members)
        pairs += [tuple(row) for row in members[:, 10:12]]
    assert len(partitions[0]) > 1
    assert len(set(pairs)) == len(pairs) == len(reader._cross_pairs()[0])


def test_one_row_weight_out_of_range_declines_the_crosses():
    """A product past the range the group route reads without exact arithmetic, on the last row,
    in the last channel and of the last set, declines the cross-products, as the weights it
    comes from would; inside the range they form. Mutation checks: the range read on the
    first block, on the first channel's jobs, or not at all."""
    n = lookup_tables.CROSS_BLOCK_ROWS + 37
    layout, _matrices, slices, rng = _term_layout(*TERMS["curves_and_lines"][:2], n=n)
    first, eta = _row_factors(_set_weights(layout, rng))
    reader = br.binned_rows(layout)
    for factor, formed in ((2.0**-64, True), (2.0**-65, False), (np.nan, False), (np.inf, False)):
        eta[-1, -1, -1], first[-1, -1, -1] = 2.0**-64, factor
        got = reader.crosses(first, eta, slices, layout.n_coefficients)
        assert (got is not None) is formed


def test_the_hessians_cross_products_hold_no_array_of_every_rows_weights():
    """The weights of every row, channel and direction together would outweigh all else the
    cross-products hold; each job forms its rows' in blocks, so the peak is the predictor
    directions and the products. Mutation check: the weights formed whole before the sweeps."""
    from superglm.distributional.smoothing.derivatives import _binned_crosses

    sets, n = 8, 20_000
    layout, _matrices, slices, rng = _term_layout(*TERMS["curves_of_two_levels"][:2], n=n)
    reader = br.binned_rows(layout)
    first = rng.normal(size=(2, n, 3))
    directions = rng.normal(size=(layout.n_coefficients, sets))

    def crosses():
        return _binned_crosses(layout, reader, list(first), directions, slices, None, first)[0]

    reference = crosses()
    tracemalloc.start()
    try:
        repeated = crosses()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(repeated, reference)
    directions_bytes, weights_bytes = 8 * 2 * n * sets, 8 * 3 * n * sets
    assert peak < directions_bytes + weights_bytes // 2


def test_an_absolute_contraction_reads_no_row_of_a_predictor_with_zero_weights():
    """Work count: a predictor whose row weights are all zero, as a family's closed-form
    derivatives leave its certificate, adds exact zeros, so its row products are not formed."""
    from superglm.distributional.smoothing.derivatives import _absolute_contraction

    layout, _matrices, slices, rng = _term_layout(*TERMS["curves_and_lines"][:2])
    reader = br.binned_rows(layout)
    directions = rng.normal(size=(layout.n_coefficients, 4))
    weights = rng.uniform(size=(reader.n, 2))
    weights[:, 0] = 0.0
    read = []

    class Counted:
        n = reader.n

        @staticmethod
        def row_products(q, coefficients):
            read.append(q)
            return reader.row_products(q, coefficients)

    total = _absolute_contraction(Counted, directions, weights, slices, 97)
    assert read == [1]
    rows = np.abs(reader.row_products(1, directions[slices[1]])(slice(0, reader.n)))
    np.testing.assert_allclose(total, rows.T @ weights[:, 1], rtol=2 * reader.n * U)
    assert not np.any(_absolute_contraction(Counted, directions, 0.0 * weights, slices, 97))
    assert read == [1]


@pytest.mark.pins_behaviour
def test_an_interactions_term_pairs_do_not_grow_with_its_levels():
    """Pins a work count: the leverages gather one entry a row for each term pair, and the
    cross-products sweep the rows once for each, so an interaction of 12 levels costs the rows no
    more than one of 2. A term for each curve gives 11 times the pairs of its own."""
    counts = []
    for levels in (2, 12):
        layout, *_ = _term_layout(
            ({"x": _x(), "z": _x(5), **_cats("l")}, _by(("x", "l"))),
            ({"x": _x(4)}, {}),
            levels=levels,
        )
        reader = br.binned_rows(layout)
        groups, _ = reader._cross_groups()
        counts.append(
            (len(reader._leverage_pairs()[0]), len(reader._cross_pairs()[0]), len(groups))
        )
    assert counts[0] == counts[1]
    assert counts[0][0] == 7 * 8 // 2


def test_lines_past_the_memory_bound_keep_the_row_products():
    """A line's leverages hold no table, however many rows there are; its cross-products hold a
    copy of its values and, for a pair of lines, a block of their rows. Past a quarter of
    ``max_memory`` every pass declines. Mutation checks: a term pair's table as long as the
    rows, and a pair of lines whose block is not charged."""
    cells = []
    for n in (5_000, 20_000):
        layout, _matrices, slices, rng = _term_layout(*TERMS["several_lines"][:2], n=n)
        reader = br.binned_rows(layout)
        cells.append(reader._leverage_pairs()[1])
    assert cells[0] == cells[1] < reader.n
    widest = max(term.width for _, term in reader._flat_terms() if term.dense)
    assert reader._cross_pairs()[1] == widest * br.CROSS_BLOCK_ROWS

    inverse, weights = _inverse(layout, rng), _set_weights(layout, rng)
    passes = {
        "leverages": (inverse, slices),
        "crosses": (*_row_factors(weights), slices, layout.n_coefficients),
        "direction_rows": (inverse, slices),
    }
    assert all(getattr(reader, name)(*inputs) is not None for name, inputs in passes.items())
    with parallel_config(max_memory=1 << 20):
        assert all(getattr(reader, name)(*inputs) is None for name, inputs in passes.items())


def test_level_curves_whose_table_could_pass_the_memory_bound_have_no_reader():
    """The curves' one table holds all their bins by all their columns, so it is bounded before
    it is formed. Mutation check: a reader formed whatever its tables hold."""
    layout, *_ = _term_layout(*TERMS["curves_of_many_levels"][:2])
    reader = br.binned_rows(layout)
    table = max((term.table for _, term in reader._flat_terms() if not term.one_hot), key=np.size)
    assert table.shape == (11 * 24 + 1, 11 * 7)
    charge = 4 * 8 * (11 * 24) * (11 * 7)
    with parallel_config(max_memory=charge):
        assert br.binned_rows(layout) is not None
    with parallel_config(max_memory=charge - 4):
        assert br.binned_rows(layout) is None


def test_a_pair_whose_columns_every_row_reads_alike_accumulates_one_cell():
    """Rows that all read one bin of each of two supports, whose table would pass the rows.
    Mutation check: the first of a pair's row partitions, which it has none of, read all the same."""
    layout, _matrices, slices, rng = _term_layout(
        ({"x": _x(), "z": _x(5)}, {}), ({"x": _x(4)}, {}), n=300
    )
    reader = br.binned_rows(layout)
    # The intercept, ``x`` and ``z``, and the second predictor's intercept and ``x``.
    reader._index()[:] = np.array([0, 0, 1, 0, 2])[:, None]
    weights = _set_weights(layout, rng)
    got = _crosses(reader, weights, slices, layout.n_coefficients)
    read = [(q, term.table[code]) for (q, term), code in zip(reader._flat_terms(), (0, 0, 1, 0, 2))]
    rows = [np.concatenate([row for p, row in read if p == q]) for q in range(2)]
    matrices = [np.tile(row, (reader.n, 1)) for row in rows]
    assert _crosses_match_the_dense_rows(matrices, slices, got, weights)


@pytest.mark.parametrize("case", ("curves_and_lines", "several_lines"))
def test_curves_and_lines_keep_their_bits_at_every_worker_count(case, monkeypatch):
    """Rows gather in blocks, and term pairs sum, whatever the workers: one and four give the
    same bits."""
    monkeypatch.setattr(lookup_tables, "_GATHER_ROWS", 64)
    monkeypatch.setattr(br, "_PRODUCT_ROWS", 64)
    layout, _matrices, slices, rng = _term_layout(*TERMS[case][:2])
    inverse, weights = _inverse(layout, rng), _set_weights(layout, rng)
    coefficients = rng.normal(size=(layout.n_coefficients, 4))
    reader = br.binned_rows(layout)
    found = []
    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            found.append(
                (
                    reader.leverages(inverse, slices),
                    _crosses(reader, weights, slices, layout.n_coefficients),
                    reader.direction_rows(coefficients, slices),
                )
            )
    for serial, pooled in zip(*found, strict=True):
        np.testing.assert_array_equal(serial, pooled)


@pytest.mark.parametrize("workers", (1, 4))
def test_a_lines_leverages_read_the_same_runs_of_rows_whatever_the_workers(workers, monkeypatch):
    """A matrix product's bits can depend on the rows it is formed with, so a line's runs of rows
    are the same at any worker count. Mutation check: a job's rows that split a run."""
    monkeypatch.setattr(lookup_tables, "_GATHER_ROWS", 64)
    runs = []
    with parallel_config(n_jobs=workers):
        jobs = lookup_tables.gather_jobs(
            np.zeros((1, 300), np.int32), np.zeros((0, 5), np.int64), np.zeros(1),
            np.zeros((0, 6), np.int64), np.zeros(1), np.zeros(1), np.zeros((300, 1)),
            lambda start, stop: runs.append((start, stop)),
        )  # fmt: skip
    for job in jobs:
        job()
    assert len(jobs) == min(workers, 3)
    assert sorted(runs) == [(0, 64), (64, 128), (128, 192), (192, 256), (256, 300)]


@pytest.mark.parametrize("held", ("row", "bin"))
def test_a_curve_out_of_range_is_refused(held):
    """A bin past one curve's is the next curve's row of the term's table. Mutation check: a
    curve's rows and bins used as they come."""
    layout, _matrices, _slices, _rng = _term_layout(*TERMS["curves_in_two_predictors"][:2])
    curve = next(g for g in layout.predictors[0].design.group_matrices if type(g) in br._LEVELS)
    name, past = {"row": ("row_idx", 1200), "bin": ("bin_idx_level", curve.n_bins)}[held]
    moved = getattr(curve, name).copy()
    moved[-1] = past
    setattr(curve, name, moved)
    with pytest.raises(ValueError, match="reads a row or bin it does not have"):
        br.binned_rows(layout)


# Mutation checks: the comparison fails against a deliberately broken reader.


def test_mutation_leverage_reading_each_pair_at_its_table_once_fails(monkeypatch):
    """A diagonal channel holds both orders of a pair: its table at twice its value."""
    layout, matrices, slices, rng = _layout(2, dense=False)
    inverse = _inverse(layout, rng)
    original = br.gather_jobs

    def halved(codes, pairs, flat, dot_pairs, left, right, out, beside):
        one_read = pairs[pairs[:, 1] != pairs[:, 2]]
        extra = np.zeros_like(out)
        jobs = original(codes, pairs, flat, dot_pairs, left, right, out)
        jobs += original(codes, one_read, flat, dot_pairs[:0], left, right, extra)
        return [*jobs, lambda: out.__isub__(0.5 * extra)]

    monkeypatch.setattr(br, "gather_jobs", halved)
    with parallel_config(n_jobs=1):
        got = br.binned_rows(layout).leverages(inverse, slices)
    assert not _within(got, _dense_leverages(matrices, slices, inverse), layout.n_coefficients)


def test_mutation_off_level_rows_reading_a_bin_fail(problem, monkeypatch):
    layout, matrices, _slices, _rng = problem
    original = br._codes

    def level_rows_read_bin_zero(term, start, stop):
        result = original(term, start, stop)
        if _kind(term) == "DiscretizedSplineCategoricalGroupMatrix":
            result = np.where(result == 0, 1, result)
        return result

    monkeypatch.setattr(br, "_codes", level_rows_read_bin_zero)
    reader = br.binned_rows(layout)
    assert not all(_within(reader.rows(q, 0, N), m, m.shape[1]) for q, m in enumerate(matrices))


def test_mutation_base_level_reading_the_first_column_fails(problem, monkeypatch):
    layout, matrices, _slices, _rng = problem
    original = br._codes

    def base_reads_level_zero(term, start, stop):
        result = original(term, start, stop)
        if _kind(term) == "CategoricalGroupMatrix":
            result = np.where(result >= term.width, 0, result)
        return result

    monkeypatch.setattr(br, "_codes", base_reads_level_zero)
    reader = br.binned_rows(layout)
    assert not _within(reader.rows(0, 0, N), matrices[0], matrices[0].shape[1])


@pytest.mark.pins_behaviour
def test_gathers_add_each_pair_in_order_on_their_block_alone():
    """Pins the leverage gathers' sums: a block's rows add each pair's entry, then each dot,
    in the order given, onto what the rows held; rows outside the block keep their bits."""
    from superglm._group_matrix._lookup_tables import _gather_channels, _gather_dots

    rng = np.random.default_rng(7)
    n, sizes = 300, (1, 4, 7)
    codes = np.stack([rng.integers(0, size, n) for size in sizes]).astype(np.int32)
    tables, pairs, offset = [], [], 0
    for channel, t, u in ((0, 0, 1), (1, 1, 2), (0, 2, 2), (2, 1, 1), (0, 1, 2)):
        tables.append(rng.standard_normal(sizes[t] * sizes[u]))
        pairs.append((channel, t, u, offset, sizes[u]))
        offset += tables[-1].size
    table, pairs = np.concatenate(tables), np.array(pairs, dtype=np.int64)
    Q, A = rng.standard_normal(sizes[2] * 6), rng.standard_normal(sizes[1] * 6)
    dots = np.array([(1, 2, 1, 0, 0, 3), (0, 2, 1, 3 * sizes[2], 3 * sizes[1], 3)], dtype=np.int64)
    held = rng.standard_normal((n, 3))
    start, stop = 37, 211
    expected = held.copy()
    block = slice(start, stop)
    for channel, t, u, base, m_u in pairs:
        expected[block, channel] += table[base + codes[t, block] * m_u + codes[u, block]]
    for channel, x, y, q_offset, a_offset, width in dots:
        total = np.zeros(stop - start)
        for c in range(width):
            total += (
                Q[q_offset + codes[x, block] * width + c]
                * A[a_offset + codes[y, block] * width + c]
            )
        expected[block, channel] += total
    got = held.copy()
    _gather_channels(start, stop, codes, pairs, table, got)
    _gather_dots(start, stop, codes, dots, Q, A, got)
    np.testing.assert_array_equal(got, expected)
