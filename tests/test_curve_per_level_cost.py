"""NEON: the work of a fit with a curve per level beside a random effect, counted, not timed."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import superglm as sg
from superglm._group_matrix import _group_matrix_algebra as algebra
from superglm.group_matrix import FactorSmoothGroupMatrix


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_a_curve_per_level_is_not_expanded_beside_a_random_effect(monkeypatch, basis):
    """NEON: each fit step reads the spline once and sums it by level; on master it read one column at a time."""
    rng = np.random.default_rng(20270101)
    n = 3000
    frame = pd.DataFrame(
        {
            "site": rng.integers(60, size=n).astype(str),
            "region": rng.choice(list("abcdef"), p=[0.55, 0.2, 0.1, 0.08, 0.05, 0.02], size=n),
            "age": rng.uniform(18, 90, n),
            "north": 5_400_000.0 + rng.uniform(0, 20, n),
        }
    )
    site = rng.normal(0, 0.3, 60)[frame.site.astype(int)]
    y = rng.poisson(np.exp(-1 + 0.3 * np.sin(frame.age / 12) + site))
    expanded = []
    aggregate, matvec = algebra._aggregate_group_matrix_columns, FactorSmoothGroupMatrix.matvec

    def counted_aggregate(gm, *args):
        if isinstance(gm, FactorSmoothGroupMatrix):
            expanded.extend(range(gm.shape[1]))
        return aggregate(gm, *args)

    def counted_matvec(self, v):
        if np.count_nonzero(v) == 1:
            expanded.append(int(np.flatnonzero(v)[0]))
        return matvec(self, v)

    monkeypatch.setattr(algebra, "_aggregate_group_matrix_columns", counted_aggregate)
    monkeypatch.setattr(FactorSmoothGroupMatrix, "matvec", counted_matvec)
    model = sg.SuperGLM(
        family="poisson",
        features={"site": sg.RandomEffect(), "age": sg.Spline(k=8), "north": sg.Numeric()},
        interactions=[sg.FactorSmooth("age", group="region", k=8, basis=basis)],
        selection_penalty=0,
        direct_solve="gram",
    )
    model.fit_reml(frame, y)
    factor = next(gm for gm in model._dm.group_matrices if isinstance(gm, FactorSmoothGroupMatrix))
    # NEON: once over the whole fit it takes 40 to 46 columns; master took 720 ("fs") and 1,320 ("sz").
    assert len(expanded) <= 2 * factor.shape[1]


def test_two_curves_per_level_beside_a_number_keep_the_dense_split():
    """NEON: the work estimate charges a row one level's columns, so the number leaves the row pass."""
    from superglm.reml.w_derivatives import _split_pays
    from superglm.solvers.centered_system import _dense_split

    rng = np.random.default_rng(20270102)
    n = 2000
    frame = pd.DataFrame(
        {
            "region": rng.integers(12, size=n).astype(str),
            "brand": rng.integers(9, size=n).astype(str),
            "age": rng.uniform(18, 90, n),
            "income": rng.normal(50, 10, n),
        }
    )
    model = sg.SuperGLM(
        family="poisson",
        features={"age": sg.Spline(k=8), "income": sg.Numeric()},
        interactions=[
            sg.FactorSmooth("age", group="region", k=10),
            sg.FactorSmooth("age", group="brand", k=10),
        ],
        selection_penalty=0,
    )
    model.fit_reml(frame, rng.poisson(0.4, n), max_reml_iter=1)
    assert _split_pays(_dense_split(model._dm))


def test_a_projection_keeps_to_max_memory():
    """NEON: a projection larger than a quarter of ``max_memory`` is declined."""
    from superglm._group_matrix._factor_smooth_products import factor_rows_fit
    from superglm._parallel import parallel_config

    n = 4000
    factor = FactorSmoothGroupMatrix(
        sp.csr_matrix(np.ones((n, 5))),
        np.zeros(n, dtype=int),
        2,
        levels=(0, 1),
        natural_map=np.eye(5),
        repeated_penalty_components=(),
    )
    size = 8 * n * 5
    with parallel_config(max_memory=4 * size):
        assert factor_rows_fit(factor)
    with parallel_config(max_memory=4 * size - 4):
        assert not factor_rows_fit(factor)
