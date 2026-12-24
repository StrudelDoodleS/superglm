"""Tests for all interaction features."""

import itertools
import lzma
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from superglm import ConvergenceWarning, FactorSmooth, interaction, term
from superglm.features.categorical import Categorical
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    NumericInteraction,
    PolynomialCategorical,
    PolynomialInteraction,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
)
from superglm.features.numeric import Numeric
from superglm.features.polynomial import Polynomial
from superglm.features.spline import CubicRegressionSpline, NaturalSpline, PSpline, Spline
from superglm.model import SuperGLM
from superglm.types import GroupInfo

from . import _custom_margin_splines as custom_margins
from .test_saved_fs_models import assert_predicts_as_saved

# ``scripts/make_saved_interaction_margin_fixtures.py`` run from master 5f28e8e80, the last
# whose interaction margins were held at the training range under every policy
SAVED_HELD_MARGINS = Path(__file__).parent / "fixtures" / "saved_master_5f28e8e80"


# ── Fixture data ───────────────────────────────────────────────
@pytest.fixture
def interaction_data():
    """Synthetic dataset with multiple feature types."""
    rng = np.random.default_rng(42)
    n = 1000
    x_cont = rng.uniform(18, 80, n)
    x_num1 = rng.normal(100, 15, n)
    x_num2 = rng.normal(50, 10, n)
    x_cat = rng.choice(["A", "B", "C"], n)
    x_cat2 = rng.choice(["X", "Y", "Z"], n)

    mu = np.exp(
        -1.0
        + 0.01 * x_cont / 10
        + 0.3 * (x_cat == "B")
        + 0.5 * (x_cat == "C")
        + 0.2 * (x_cat == "B") * np.sin(x_cont / 20)
        + 0.1 * (x_cat2 == "Y") * (x_cat == "B")
        + 0.001 * x_num1
    )
    y = rng.poisson(mu)
    sample_weight = np.ones(n)

    X = pd.DataFrame(
        {
            "age": x_cont,
            "bm": x_num1,
            "density": x_num2,
            "region": x_cat,
            "type": x_cat2,
        }
    )
    return X, y, sample_weight


@pytest.fixture
def simple_model_data():
    """Minimal dataset for API tests."""
    rng = np.random.default_rng(123)
    n = 500
    x_cont = rng.uniform(0, 100, n)
    x_cat = rng.choice(["A", "B"], n)
    mu = np.exp(-0.5 + 0.005 * x_cont + 0.2 * (x_cat == "B"))
    y = rng.poisson(mu)

    X = pd.DataFrame({"x": x_cont, "cat": x_cat})
    return X, y


def _banded_severity(right: bool):
    """Weighted log severity whose ``risk`` curve differs by pandas.cut age band.

    Returns the frame with interval levels, the same frame with plain labels
    in the same order, the response and the weights.
    """
    rng = np.random.default_rng(4053)
    risk = np.tile(np.linspace(0.0, 1.0, 25), 12)
    age = rng.integers(18, 65, risk.size)
    bands = pd.cut(age, bins=[17, 24, 39, 64] if right else [18, 25, 40, 65], right=right)
    shift = np.array([0.0, 0.18, -0.22])[bands.codes]
    wiggle = np.array([0.34, 0.77, -0.06])[bands.codes]
    weight = rng.uniform(0.55, 1.7, risk.size)
    noise = rng.normal(size=risk.size) * 0.16 / np.sqrt(weight)
    y = 7.4 + 0.55 * risk + wiggle * np.sin(2.0 * np.pi * risk) + shift + noise
    intervals = pd.DataFrame({"risk": risk, "band": bands})
    plain = intervals.assign(
        band=pd.Categorical.from_codes(bands.codes, ["a 18-24", "b 25-39", "c 40-64"])
    )
    return intervals, plain, y, weight


# ── SplineCategorical build tests ─────────────────────────────


class TestSplineCategoricalBuild:
    def test_correct_group_count(self):
        """One group per non-base level."""
        spline_spec = Spline(n_knots=10)
        cat_spec = Categorical(base="first")
        x_spline = np.linspace(0, 100, 500)
        x_cat = np.array(["A", "B", "C"] * 166 + ["A", "B"])

        spline_spec.build(x_spline)
        cat_spec.build(x_cat)

        sc = SplineCategorical("spline", "cat")
        groups = sc.build(x_spline, x_cat, {"spline": spline_spec, "cat": cat_spec})
        assert len(groups) == 2

    def test_group_names_and_n_cols(self):
        spline_spec = Spline(kind="ps", n_knots=5)
        cat_spec = Categorical(base="first")
        x_spline = np.linspace(0, 100, 300)
        x_cat = np.array(["A", "B", "C"] * 100)

        spline_spec.build(x_spline)
        cat_spec.build(x_cat)

        sc = SplineCategorical("spline", "cat")
        groups = sc.build(x_spline, x_cat, {"spline": spline_spec, "cat": cat_spec})
        for g in groups:
            assert g.n_cols == spline_spec._n_basis - 1  # identifiability
            assert g.reparametrize is True
            assert g.penalty_matrix is not None

    def test_compact_sparse_basis_and_mask(self):
        import scipy.sparse as sp

        spline_spec = Spline(n_knots=5)
        cat_spec = Categorical(base="first")
        x_spline = np.linspace(0, 100, 300)
        x_cat = np.array(["A", "B", "C"] * 100)

        spline_spec.build(x_spline)
        cat_spec.build(x_cat)

        sc = SplineCategorical("spline", "cat")
        groups = sc.build(x_spline, x_cat, {"spline": spline_spec, "cat": cat_spec})

        assert groups[0].columns is None
        # The shared spline basis stays sparse and the level mask carries sparsity.
        assert sp.issparse(groups[0].spline_cat_basis)
        assert groups[0].spline_cat_mask is not None
        # Projection is set for dm_builder to fold into R_inv
        assert groups[0].projection is not None
        np.testing.assert_array_equal(groups[0].spline_cat_mask, x_cat == "B")

    def test_penalty_matches_parent(self):
        spline_spec = Spline(kind="ps", n_knots=8)
        cat_spec = Categorical(base="first")
        x = np.linspace(0, 100, 200)
        x_cat = np.array(["A", "B"] * 100)

        parent_info = spline_spec.build(x)
        cat_spec.build(x_cat)

        sc = SplineCategorical("spline", "cat")
        groups = sc.build(x, x_cat, {"spline": spline_spec, "cat": cat_spec})
        np.testing.assert_allclose(groups[0].penalty_matrix, parent_info.penalty_matrix, atol=1e-12)

    def test_parent_names(self):
        sc = SplineCategorical("age", "region")
        assert sc.parent_names == ("age", "region")

    def test_prediction_uses_direct_score_without_transform(self, interaction_data, monkeypatch):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "age": Spline(n_knots=6, penalty="ssp"),
                "region": Categorical(base="first"),
            },
            interactions=[("age", "region")],
        )
        model.fit(X[["age", "region"]], y, sample_weight=sample_weight)
        baseline = model.predict(X[["age", "region"]])

        spec = model._interaction_specs["age:region"]

        def _raise_transform(*args, **kwargs):
            raise AssertionError("SplineCategorical.transform should not be used for prediction")

        monkeypatch.setattr(spec, "transform", _raise_transform)

        np.testing.assert_allclose(
            model.predict(X[["age", "region"]]),
            baseline,
            rtol=1e-12,
            atol=1e-12,
        )

    @pytest.mark.parametrize(
        "pair", [("age", "region"), FactorSmooth("age", group="region")], ids=["by level", "fs"]
    )
    def test_an_empty_frame_predicts_no_rows(self, interaction_data, pair):
        X, y, _ = interaction_data
        features = {"age": Spline(kind="ps", n_knots=6), "region": Categorical(base="first")}
        if isinstance(pair, FactorSmooth):
            del features["region"]
        model = SuperGLM(family="poisson", features=features, interactions=[pair])
        model.fit_reml(X, y)
        assert model.predict(X.iloc[:0]).shape == (0,)


class TestSplineCategoricalNaturalBuild:
    def test_natural_group_n_cols(self):
        """Per-level groups have K-3 columns when parent is NaturalSpline."""
        spline_spec = NaturalSpline(n_knots=10)
        cat_spec = Categorical(base="first")
        x_spline = np.linspace(0, 100, 500)
        x_cat = np.array(["A", "B", "C"] * 166 + ["A", "B"])

        spline_spec.build(x_spline)
        cat_spec.build(x_cat)

        sc = SplineCategorical("spline", "cat")
        groups = sc.build(x_spline, x_cat, {"spline": spline_spec, "cat": cat_spec})
        assert len(groups) == 2
        for g in groups:
            assert g.n_cols == spline_spec._n_basis - 3

    def test_natural_penalty_projected(self):
        """Per-level penalty is the projected (K-2, K-2) penalty."""
        spline_spec = NaturalSpline(n_knots=8)
        cat_spec = Categorical(base="first")
        x = np.linspace(0, 100, 200)
        x_cat = np.array(["A", "B"] * 100)

        parent_info = spline_spec.build(x)
        cat_spec.build(x_cat)

        sc = SplineCategorical("spline", "cat")
        groups = sc.build(x, x_cat, {"spline": spline_spec, "cat": cat_spec})
        np.testing.assert_allclose(groups[0].penalty_matrix, parent_info.penalty_matrix, atol=1e-12)


class TestPolynomialCategoricalBuild:
    def test_correct_group_count(self):
        poly_spec = Polynomial(degree=3)
        cat_spec = Categorical(base="first")
        x = np.linspace(0, 100, 300)
        x_cat = np.array(["A", "B", "C"] * 100)

        poly_spec.build(x)
        cat_spec.build(x_cat)

        pc = PolynomialCategorical("poly", "cat")
        groups = pc.build(x, x_cat, {"poly": poly_spec, "cat": cat_spec})
        assert len(groups) == 2  # B and C (A is base)

    def test_n_cols_equals_degree(self):
        poly_spec = Polynomial(degree=2)
        cat_spec = Categorical(base="first")
        x = np.linspace(0, 100, 200)
        x_cat = np.array(["A", "B"] * 100)

        poly_spec.build(x)
        cat_spec.build(x_cat)

        pc = PolynomialCategorical("poly", "cat")
        groups = pc.build(x, x_cat, {"poly": poly_spec, "cat": cat_spec})
        assert groups[0].n_cols == 2
        assert groups[0].penalty_matrix is None  # no penalty for polynomial

    def test_masking(self):
        poly_spec = Polynomial(degree=2)
        cat_spec = Categorical(base="first")
        x = np.linspace(0, 100, 200)
        x_cat = np.array(["A", "B"] * 100)

        poly_spec.build(x)
        cat_spec.build(x_cat)

        pc = PolynomialCategorical("poly", "cat")
        groups = pc.build(x, x_cat, {"poly": poly_spec, "cat": cat_spec})
        arr = groups[0].columns
        # Rows where cat != "B" should be zero
        mask_not_b = x_cat != "B"
        np.testing.assert_array_equal(arr[mask_not_b], 0.0)

    def test_parent_names(self):
        pc = PolynomialCategorical("age", "region")
        assert pc.parent_names == ("age", "region")


class TestNumericCategoricalBuild:
    def test_single_group(self):
        num_spec = Numeric()
        cat_spec = Categorical(base="first")
        x_num = np.random.default_rng(42).normal(0, 1, 300)
        x_cat = np.array(["A", "B", "C"] * 100)

        num_spec.build(x_num)
        cat_spec.build(x_cat)

        nc = NumericCategorical("num", "cat")
        info = nc.build(x_num, x_cat, {"num": num_spec, "cat": cat_spec})
        assert isinstance(info, GroupInfo)
        assert info.n_cols == 2  # B and C (A is base)

    def test_masking(self):
        num_spec = Numeric()
        cat_spec = Categorical(base="first")
        x_num = np.ones(200)
        x_cat = np.array(["A", "B"] * 100)

        num_spec.build(x_num)
        cat_spec.build(x_cat)

        nc = NumericCategorical("num", "cat")
        info = nc.build(x_num, x_cat, {"num": num_spec, "cat": cat_spec})
        arr = info.columns
        # For level B: column should be 1 where cat=="B", 0 elsewhere
        expected = (x_cat == "B").astype(float)
        np.testing.assert_array_equal(arr[:, 0], expected)

    def test_parent_names(self):
        nc = NumericCategorical("bm", "region")
        assert nc.parent_names == ("bm", "region")


class TestCategoricalInteractionBuild:
    def test_single_group(self):
        cat1 = Categorical(base="first")
        cat2 = Categorical(base="first")
        x1 = np.array(["A", "B", "C"] * 100)
        x2 = np.array(["X", "Y"] * 150)

        cat1.build(x1)
        cat2.build(x2)

        ci = CategoricalInteraction("c1", "c2")
        info = ci.build(x1, x2, {"c1": cat1, "c2": cat2})
        assert isinstance(info, GroupInfo)

    def test_correct_n_cols(self):
        cat1 = Categorical(base="first")
        cat2 = Categorical(base="first")
        # Coprime periods (3 and 4) so the parents genuinely cross: every cell
        # of the grid is occupied and neither level nests in the other, which
        # is what makes the full (L1-1)*(L2-1) width the right expectation.
        x1 = np.array(["A", "B", "C"] * 100)
        x2 = np.array(["X", "Y", "Z", "X"] * 75)

        cat1.build(x1)
        cat2.build(x2)

        ci = CategoricalInteraction("c1", "c2")
        info = ci.build(x1, x2, {"c1": cat1, "c2": cat2})
        assert info.n_cols == 4  # 2 * 2

    def test_one_hot_indicators_carried_as_codes(self):
        """The block is one-hot, so it travels as codes rather than a CSR matrix.

        Every row falls in exactly one ``(level1, level2)`` cell, so a single
        integer describes it; rows at either parent's base level sit off the
        emitted grid and code as ``-1``.  The columns are unchanged -- this
        asserts the indicator semantics the CSR form guaranteed, on the
        representation that replaced it.
        """
        cat1 = Categorical(base="first")
        cat2 = Categorical(base="first")
        x1 = np.array(["A", "B"] * 50)
        x2 = np.array(["X", "Y"] * 50)

        cat1.build(x1)
        cat2.build(x2)

        ci = CategoricalInteraction("c1", "c2")
        info = ci.build(x1, x2, {"c1": cat1, "c2": cat2})
        assert info.columns is None
        assert info.cat_codes is not None
        assert len(info.cat_codes) == len(x1)
        assert info.cat_codes.max() < info.n_cols

        arr = np.zeros((len(x1), info.n_cols), dtype=np.float64)
        on_grid = info.cat_codes >= 0
        arr[np.flatnonzero(on_grid), info.cat_codes[on_grid]] = 1.0
        assert set(np.unique(arr)).issubset({0.0, 1.0})
        assert np.all(arr.sum(axis=1) <= 1)

    def test_pairs_correct(self):
        cat1 = Categorical(base="first")
        cat2 = Categorical(base="first")
        x1 = np.array(["A", "B", "C"] * 100)
        x2 = np.array(["X", "Y"] * 150)

        cat1.build(x1)
        cat2.build(x2)

        ci = CategoricalInteraction("c1", "c2")
        ci.build(x1, x2, {"c1": cat1, "c2": cat2})
        assert ci._pairs == [("B", "Y"), ("C", "Y")]

    def test_parent_names(self):
        ci = CategoricalInteraction("region", "type")
        assert ci.parent_names == ("region", "type")


class TestCategoricalInteractionCellPruning:
    """Build-time pruning of empty and exactly-nested interaction cells.

    An empty cell's column is identically zero, so its coefficient is exactly
    zero and pruning it cannot move the fit.  An exactly nested level's last
    occupied cell duplicates what the rank machinery's earliest-representative
    convention zeroes at every certified solve, so pruning it keeps the same
    fit while making the block full-rank by construction.
    """

    @staticmethod
    def _built(x1, x2, sample_weight=None):
        cat1 = Categorical(base="first")
        cat2 = Categorical(base="first")
        cat1.build(x1, sample_weight=sample_weight)
        cat2.build(x2, sample_weight=sample_weight)
        ci = CategoricalInteraction("c1", "c2")
        info = ci.build(x1, x2, {"c1": cat1, "c2": cat2}, sample_weight=sample_weight)
        return ci, info

    def test_empty_cell_pruned_from_emitted_block(self):
        # Lockstep parents: (B,Z) and (C,Y) never co-occur.
        x1 = np.array(["A", "B", "C"] * 100)
        x2 = np.array(["X", "Y", "Z"] * 100)
        ci, info = self._built(x1, x2)
        assert len(ci._all_pairs) == 4
        assert info.n_cols == len(ci._pairs) < 4
        assert ("B", "Z") in ci._pruned_pairs
        assert ("C", "Y") in ci._pruned_pairs
        # transform matches the emitted width and the codes remap.
        T = ci.transform(x1, x2)
        assert T.shape == (len(x1), info.n_cols)
        beta = np.arange(1.0, info.n_cols + 1)
        np.testing.assert_array_equal(ci.score(x1, x2, beta), T @ beta)

    def test_nested_level_drops_its_last_occupied_cell(self):
        # Level B of the first parent only ever appears with non-base levels
        # of the second parent, so its main-effect indicator is exactly the
        # sum of its occupied cells: one genuine aliasing direction.  The last
        # occupied cell of the circuit is the one the solver's representative
        # rule zeroes, and the one build-time pruning must drop.
        x1 = np.array(["A", "A", "A", "A", "B", "B", "B", "C", "C", "C"])
        x2 = np.array(["X", "Y", "Z", "X", "Y", "Z", "Y", "X", "Y", "Z"])
        ci, info = self._built(x1, x2)
        assert ("B", "Z") in ci._pruned_pairs
        assert ("B", "Y") in ci._pairs
        assert info.n_cols == len(ci._pairs)
        # Rows in the dropped cell still transform/score to zero contribution.
        T = ci.transform(x1, x2)
        dropped_rows = (x1 == "B") & (x2 == "Z")
        assert np.all(T[dropped_rows] == 0.0)

    def test_fully_nested_single_cell_grid_keeps_its_cell(self):
        # A 2x2-level grid has one cell; when the alias rule would drop it the
        # block must fall back to the occupied grid rather than emit nothing.
        x1 = np.array(["A", "A", "B"])
        x2 = np.array(["X", "Y", "Y"])
        ci, info = self._built(x1, x2)
        assert info.n_cols == 1
        assert ci._pairs == [("B", "Y")]

    def test_zero_weight_rows_do_not_occupy_a_cell(self):
        x1 = np.array(["A", "A", "A", "B", "B", "B"])
        x2 = np.array(["X", "Y", "Z", "X", "Y", "Z"])
        w = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
        ci, info = self._built(x1, x2, sample_weight=w)
        # The cell seen only through a zero-weight row is empty for this fit.
        assert any(pair in ci._pruned_pairs for pair in [("B", "Y")])

    def test_reconstruct_reinstates_pruned_cells_at_exact_zero(self):
        x1 = np.array(["A", "B", "C"] * 100)
        x2 = np.array(["X", "Y", "Z"] * 100)
        ci, info = self._built(x1, x2)
        beta = np.arange(1.0, info.n_cols + 1)
        raw = ci.reconstruct(beta)
        # Full-grid shape survives pruning: downstream tables keep their rows.
        assert raw["pairs"] == ci._all_pairs
        assert len(raw["log_relativities"]) == len(ci._all_pairs)
        for lev1, lev2 in ci._pruned_pairs:
            assert raw["log_relativities"][f"{lev1}:{lev2}"] == 0.0
            assert raw["relativities"][f"{lev1}:{lev2}"] == 1.0
        # Kept cells report their own coefficients.
        for j, (lev1, lev2) in enumerate(ci._pairs):
            assert raw["log_relativities"][f"{lev1}:{lev2}"] == beta[j]
        assert raw["pruned_pairs"] == ci._pruned_pairs

    def test_model_fit_predicts_through_pruned_cells(self):
        # End-to-end: a fit whose interaction carries an empty cell and an
        # exactly nested level must build, fit, predict on rows that land in
        # pruned cells, and reconstruct the full grid.
        rng = np.random.default_rng(7)
        n = 400
        lev1 = np.array(["A", "B", "C", "D"])[rng.integers(0, 4, n)]
        lev2 = np.array(["X", "Y", "Z"])[rng.integers(0, 3, n)]
        # Nest level D: it never appears at the second factor's base level.
        lev2[lev1 == "D"] = np.where(rng.random((lev1 == "D").sum()) < 0.5, "Y", "Z")
        # Empty a cell: C never co-occurs with Z.
        lev2[(lev1 == "C") & (lev2 == "Z")] = "X"
        X = pd.DataFrame({"c1": lev1, "c2": lev2})
        y = rng.poisson(2.0, n).astype(float)
        model = SuperGLM(
            family="poisson",
            features={"c1": Categorical(base="first"), "c2": Categorical(base="first")},
            interactions=[("c1", "c2")],
            selection_penalty=0.0,
        )
        model.fit(X, y)
        ispec = model._interaction_specs["c1:c2"]
        assert ispec._pruned_pairs, "fixture no longer exercises pruning"
        igroup = next(g for g in model._groups if g.feature_name == "c1:c2")
        assert igroup.end - igroup.start == len(ispec._pairs)
        pred = model.predict(X)
        assert np.all(np.isfinite(pred)) and np.all(pred > 0)
        raw = model.reconstruct_feature("c1:c2")
        assert len(raw["pairs"]) == len(ispec._all_pairs)
        for lev_a, lev_b in ispec._pruned_pairs:
            assert raw["log_relativities"][f"{lev_a}:{lev_b}"] == 0.0

    def test_fully_crossed_grid_is_untouched(self):
        x1 = np.array(["A", "B", "C"] * 100)
        x2 = np.array(["X", "Y", "Z", "X"] * 75)
        ci, info = self._built(x1, x2)
        assert info.n_cols == 4
        assert ci._pruned_pairs == []
        assert ci._grid_to_col is None


class TestNumericInteractionBuild:
    def test_single_column(self):
        s1 = Numeric()
        s2 = Numeric()
        x1 = np.array([1.0, 2.0, 3.0])
        x2 = np.array([4.0, 5.0, 6.0])

        s1.build(x1)
        s2.build(x2)

        ni = NumericInteraction("a", "b")
        info = ni.build(x1, x2, {"a": s1, "b": s2})
        assert info.n_cols == 1
        np.testing.assert_allclose(info.columns.ravel(), [4.0, 10.0, 18.0])

    def test_standardized_product(self):
        s1 = Numeric()
        s2 = Numeric()
        rng = np.random.default_rng(42)
        x1 = rng.normal(10, 2, 200)
        x2 = rng.normal(5, 1, 200)

        s1.build(x1)
        s2.build(x2)

        ni = NumericInteraction("a", "b")
        info = ni.build(x1, x2, {"a": s1, "b": s2})
        # Product of raw values (no standardization)
        np.testing.assert_allclose(info.columns.ravel(), x1 * x2)

    def test_parent_names(self):
        ni = NumericInteraction("bm", "density")
        assert ni.parent_names == ("bm", "density")


class TestPolynomialInteractionBuild:
    def test_n_cols(self):
        p1 = Polynomial(degree=2)
        p2 = Polynomial(degree=3)
        x1 = np.linspace(0, 100, 200)
        x2 = np.linspace(0, 50, 200)

        p1.build(x1)
        p2.build(x2)

        pi = PolynomialInteraction("a", "b")
        info = pi.build(x1, x2, {"a": p1, "b": p2})
        assert info.n_cols == 6  # 2 * 3

    def test_reconstruct_2d(self):
        p1 = Polynomial(degree=2)
        p2 = Polynomial(degree=2)
        x1 = np.linspace(0, 100, 200)
        x2 = np.linspace(0, 50, 200)

        p1.build(x1)
        p2.build(x2)

        pi = PolynomialInteraction("a", "b")
        pi.build(x1, x2, {"a": p1, "b": p2})

        beta = np.array([0.1, -0.05, 0.02, -0.01])
        raw = pi.reconstruct(beta, n_points=20)
        assert "x1" in raw
        assert "x2" in raw
        assert raw["log_relativity"].shape == (20, 20)
        assert raw["interaction"] is True

    def test_parent_names(self):
        pi = PolynomialInteraction("age", "vehage")
        assert pi.parent_names == ("age", "vehage")


# ══════════════════════════════════════════════════════════════
# Parameterized model integration tests
# ══════════════════════════════════════════════════════════════
# Replace 8 per-type model test classes that had identical
# fit/predict/groups/reconstruct patterns.

# Factory approach — specs are mutable and interactions list is mutated
# by build_design_matrix, so each test needs fresh objects.


def _make_case(case_id: str):
    """Return (features_dict, interactions_list, iname) with fresh objects."""
    cases = {
        "spline_cat": (
            {"age": Spline(n_knots=10), "region": Categorical()},
            [("age", "region")],
            "age:region",
        ),
        "natural_spline_cat": (
            {"age": NaturalSpline(n_knots=10), "region": Categorical()},
            [("age", "region")],
            "age:region",
        ),
        "crs_cat": (
            {"age": CubicRegressionSpline(n_knots=10), "region": Categorical()},
            [("age", "region")],
            "age:region",
        ),
        "poly_cat": (
            {"age": Polynomial(degree=3), "region": Categorical()},
            [("age", "region")],
            "age:region",
        ),
        "num_cat": (
            {"bm": Numeric(), "region": Categorical()},
            [("bm", "region")],
            "bm:region",
        ),
        "cat_cat": (
            {"region": Categorical(), "type": Categorical()},
            [("region", "type")],
            "region:type",
        ),
        "num_num": (
            {"bm": Numeric(), "density": Numeric()},
            [("bm", "density")],
            "bm:density",
        ),
        "poly_poly": (
            {"age": Polynomial(degree=2), "bm": Polynomial(degree=2)},
            [("age", "bm")],
            "age:bm",
        ),
        "tensor": (
            {"age": Spline(n_knots=10), "bm": Spline(n_knots=5)},
            [("age", "bm")],
            "age:bm",
        ),
    }
    return cases[case_id]


_ALL_CASE_IDS = [
    "spline_cat",
    "natural_spline_cat",
    "crs_cat",
    "poly_cat",
    "num_cat",
    "cat_cat",
    "num_num",
    "poly_poly",
    "tensor",
]

_MODEL_CASES = [pytest.param(k, id=k) for k in _ALL_CASE_IDS]


class TestInteractionModelFitPredict:
    @pytest.mark.parametrize("case_id", _MODEL_CASES)
    def test_fit_predict_roundtrip(self, interaction_data, case_id):
        features, interactions, iname = _make_case(case_id)
        X, y, sample_weight = interaction_data
        model = SuperGLM(features=features, interactions=interactions, selection_penalty=0.01)
        model.fit(X, y, sample_weight=sample_weight)
        pred = model.predict(X)
        assert pred.shape == (len(y),)
        assert np.all(pred > 0)

    @pytest.mark.parametrize("case_id", _MODEL_CASES)
    def test_groups_created(self, interaction_data, case_id):
        features, interactions, iname = _make_case(case_id)
        X, y, sample_weight = interaction_data
        model = SuperGLM(features=features, interactions=interactions, selection_penalty=0.01)
        model.fit(X, y, sample_weight=sample_weight)
        igroups = [g for g in model._groups if g.feature_name == iname]
        assert len(igroups) >= 1

    @pytest.mark.parametrize("case_id", _MODEL_CASES)
    def test_reconstruct_interaction(self, interaction_data, case_id):
        features, interactions, iname = _make_case(case_id)
        X, y, sample_weight = interaction_data
        model = SuperGLM(features=features, interactions=interactions, selection_penalty=0.01)
        model.fit(X, y, sample_weight=sample_weight)
        raw = model.reconstruct_feature(iname)
        assert raw["interaction"] is True


# High lambda should zero out interaction groups
_HIGH_LAMBDA_CASES = [pytest.param(k, id=k) for k in ("spline_cat", "cat_cat", "tensor")]


class TestInteractionHighLambda:
    @pytest.mark.parametrize("case_id", _HIGH_LAMBDA_CASES)
    def test_high_lambda_zeros_interaction(self, interaction_data, case_id):
        features, interactions, iname = _make_case(case_id)
        X, y, sample_weight = interaction_data
        model = SuperGLM(features=features, interactions=interactions, selection_penalty=1e4)
        model.fit(X, y, sample_weight=sample_weight)
        igroups = [g for g in model._groups if g.feature_name == iname]
        for g in igroups:
            assert np.linalg.norm(model.result.beta[g.sl]) < 1e-10


# Interactions that appear in relativities (1D per-level or scalar)
_RELATIVITIES_INCLUDE = [
    pytest.param(k, id=k) for k in ("spline_cat", "num_cat", "cat_cat", "num_num")
]
_RELATIVITIES_SKIP = [pytest.param(k, id=k) for k in ("poly_poly", "tensor")]


class TestInteractionRelativities:
    @pytest.mark.parametrize("case_id", _RELATIVITIES_INCLUDE)
    def test_relativities_include_interaction(self, interaction_data, case_id):
        features, interactions, iname = _make_case(case_id)
        X, y, sample_weight = interaction_data
        model = SuperGLM(features=features, interactions=interactions, selection_penalty=0.01)
        model.fit(X, y, sample_weight=sample_weight)
        rels = model.relativities()
        interaction_keys = [k for k in rels if k.startswith(iname)]
        assert len(interaction_keys) >= 1

    @pytest.mark.parametrize("case_id", _RELATIVITIES_SKIP)
    def test_relativities_skip_2d(self, interaction_data, case_id):
        features, interactions, iname = _make_case(case_id)
        X, y, sample_weight = interaction_data
        model = SuperGLM(features=features, interactions=interactions, selection_penalty=0.01)
        model.fit(X, y, sample_weight=sample_weight)
        rels = model.relativities()
        assert iname not in rels


# ── Type-specific reconstruct assertions ──────────────────────
# These test assertions unique to each interaction type that
# can't be parameterized (different reconstruct dict keys).


class TestSplineCategoricalPerLevel:
    def test_reconstruct_per_level(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": Spline(n_knots=10), "region": Categorical()},
            interactions=[("age", "region")],
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        raw = model.reconstruct_feature("age:region")
        assert "per_level" in raw
        assert "x" in raw

    def test_fit_uses_compact_group_matrices(self, interaction_data):
        """Spline-categorical fit algebra should not store masked spline blocks."""
        from superglm.group_matrix import SplineCategoricalGroupMatrix

        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": Spline(n_knots=6), "region": Categorical(base="first")},
            interactions=[("age", "region")],
            selection_penalty=0.0,
        )
        model.fit(X, y, sample_weight=sample_weight)

        interaction_gms = [
            gm
            for gm, group in zip(model._dm.group_matrices, model._groups)
            if group.feature_name == "age:region"
        ]

        assert interaction_gms
        assert all(isinstance(gm, SplineCategoricalGroupMatrix) for gm in interaction_gms)

    def test_discrete_fit_uses_discretized_compact_group_matrices(self, interaction_data):
        """Discrete spline-categorical fits should use spline support compression."""
        from superglm.group_matrix import DiscretizedSplineCategoricalGroupMatrix

        X, y, sample_weight = interaction_data
        model = SuperGLM(
            discrete=True,
            n_bins=16,
            features={"age": Spline(n_knots=6), "region": Categorical(base="first")},
            interactions=[("age", "region")],
            selection_penalty=0.0,
        )
        model.fit(X, y, sample_weight=sample_weight)

        interaction_gms = [
            gm
            for gm, group in zip(model._dm.group_matrices, model._groups)
            if group.feature_name == "age:region"
        ]

        assert interaction_gms
        assert all(
            isinstance(gm, DiscretizedSplineCategoricalGroupMatrix) for gm in interaction_gms
        )
        assert all(gm.B_unique.shape[0] <= 16 for gm in interaction_gms)
        assert all(not hasattr(gm, "B_level") for gm in interaction_gms)

    def test_fit_storage_scales_with_level_rows_not_rows_times_levels(self):
        """Spline-categorical groups should store only rows present in each non-base level."""
        from superglm.group_matrix import SplineCategoricalGroupMatrix

        rng = np.random.default_rng(231)
        n = 240
        levels = [f"L{i}" for i in range(12)]
        X = pd.DataFrame(
            {
                "age": rng.uniform(18.0, 80.0, n),
                "region": rng.choice(levels, size=n),
            }
        )
        y = rng.poisson(1.2, size=n).astype(float)
        model = SuperGLM(
            family="poisson",
            features={
                "age": Spline(n_knots=6),
                "region": Categorical(base="first"),
            },
            interactions=[("age", "region")],
            selection_penalty=0.0,
        )
        model.fit(X, y)

        interaction_gms = [
            gm
            for gm, group in zip(model._dm.group_matrices, model._groups)
            if group.feature_name == "age:region"
        ]
        assert interaction_gms
        assert all(isinstance(gm, SplineCategoricalGroupMatrix) for gm in interaction_gms)

        non_base_levels = set(model._interaction_specs["age:region"]._non_base)
        expected_stored_rows = int(X["region"].isin(non_base_levels).sum())
        stored_rows = sum(gm.row_idx.size for gm in interaction_gms)

        assert stored_rows == expected_stored_rows
        assert stored_rows <= n
        assert stored_rows < n * len(non_base_levels)
        assert all(not hasattr(gm, "mask") for gm in interaction_gms)

    def test_initial_reparam_uses_level_rows(self, monkeypatch):
        """Initial spline-categorical R_inv setup should use B_level, not zeroed full rows."""
        import superglm.dm_builder as dm_builder

        rng = np.random.default_rng(233)
        n = 90
        region = np.array(["A"] * 45 + ["B"] * 12 + ["C"] * 33, dtype=object)
        rng.shuffle(region)
        X = pd.DataFrame(
            {
                "age": rng.uniform(18.0, 80.0, n),
                "region": region,
            }
        )
        y = rng.poisson(1.1, size=n).astype(float)
        sample_weight = rng.uniform(0.5, 2.0, size=n)
        expected_level_rows = sorted(int(np.sum(region == level)) for level in ("B", "C"))
        seen_rows: list[int] = []
        real_compute_R_inv = dm_builder.compute_R_inv
        real_compute_projected_R_inv = dm_builder.compute_projected_R_inv

        def record_compute_R_inv(B, omega, weights, lambda2):
            if B.shape[0] in expected_level_rows:
                seen_rows.append(B.shape[0])
            return real_compute_R_inv(B, omega, weights, lambda2)

        def record_compute_projected_R_inv(B, projection, penalty_sub, weights, lambda2):
            if B.shape[0] in expected_level_rows:
                seen_rows.append(B.shape[0])
            return real_compute_projected_R_inv(B, projection, penalty_sub, weights, lambda2)

        monkeypatch.setattr(dm_builder, "compute_R_inv", record_compute_R_inv)
        monkeypatch.setattr(
            dm_builder,
            "compute_projected_R_inv",
            record_compute_projected_R_inv,
        )

        model = SuperGLM(
            family="poisson",
            features={
                "age": Spline(n_knots=6),
                "region": Categorical(base="first"),
            },
            interactions=[("age", "region")],
            selection_penalty=0.0,
        )
        model.fit(X, y, sample_weight=sample_weight)

        assert sorted(seen_rows) == expected_level_rows

    def test_fit_reml_estimates_compact_group_penalties(self, interaction_data):
        """Compact spline-categorical levels remain REML-eligible SSP groups."""
        from superglm.group_matrix import SplineCategoricalGroupMatrix

        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": Spline(n_knots=6), "region": Categorical(base="first")},
            interactions=[("age", "region")],
            selection_penalty=0.0,
        )
        model.fit_reml(X, y, sample_weight=sample_weight, max_reml_iter=3)

        interaction_groups = [
            (gm, group)
            for gm, group in zip(model._dm.group_matrices, model._groups)
            if group.feature_name == "age:region"
        ]
        interaction_penalties = [
            penalty
            for penalty in model._reml_penalties
            if penalty.group_name.startswith("age:region[")
        ]

        assert interaction_groups
        assert all(isinstance(gm, SplineCategoricalGroupMatrix) for gm, _ in interaction_groups)
        assert len(interaction_penalties) == len(interaction_groups)

    @pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
    @pytest.mark.parametrize("right", [False, True], ids=["left_closed", "right_closed"])
    def test_fit_reml_predicts_interval_levels_as_plain_labels(self, right, discrete):
        """A REML fit's predictions do not depend on how its factor's levels are spelled.

        pandas.cut levels such as ``[25, 40)`` carry brackets and commas into
        the group names; each level's fitted reparametrisation is still keyed
        by the level itself.  The reference is the same fit with plain labels,
        and predict() reproduces the fitted deviance, before and after a save.
        """
        intervals, plain, y, weight = _banded_severity(right)

        def fit(X):
            return SuperGLM(
                family="gaussian",
                features={"risk": Spline(n_knots=4), "band": Categorical(base="first")},
                interactions=[("risk", "band")],
                selection_penalty=0.0,
                discrete=discrete,
                n_bins=32,
            ).fit_reml(X, y, sample_weight=weight)

        banded, reference = fit(intervals), fit(plain)
        predicted = banded.predict(intervals)

        np.testing.assert_allclose(predicted, reference.predict(plain), rtol=1e-10)
        assert np.dot(weight, (y - predicted) ** 2) == pytest.approx(
            banded.result.deviance, rel=1e-10
        )
        restored = pickle.loads(pickle.dumps(banded))
        spec, kept = (
            banded._interaction_specs["risk:band"],
            restored._interaction_specs["risk:band"],
        )
        assert list(kept._R_inv_dict) == list(spec._R_inv_dict) == list(spec._non_base)
        assert_predicts_as_saved(restored, intervals, predicted)

    def test_saved_model_with_text_keyed_maps_warns_on_load(self):
        """A saved model whose fitted maps are keyed by text, not level, says so on load.

        Before the maps were keyed by level, a REML fit parsed each key from
        its group name: ``risk:band[[25, 40)]`` gave ``""`` for both bands.
        """
        intervals, _, y, weight = _banded_severity(right=False)
        model = SuperGLM(
            family="gaussian",
            features={"risk": Spline(n_knots=4), "band": Categorical(base="first")},
            interactions=[("risk", "band")],
            selection_penalty=0.0,
        ).fit_reml(intervals, y, sample_weight=weight)
        spec = model._interaction_specs["risk:band"]
        state = dict(spec.__dict__, _R_inv_dict={"": spec._R_inv_dict[spec._non_base[-1]]})

        stale = SplineCategorical.__new__(SplineCategorical)
        with pytest.warns(UserWarning, match=r"no fitted map for levels \[Interval\(25, 40"):
            stale.__setstate__(state)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pickle.loads(pickle.dumps(spec))

    @pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
    @pytest.mark.parametrize("lambda2_init", [None, 1e-8], ids=["seed", "step_cap"])
    def test_names_do_not_move_a_capped_reml_fit(self, lambda2_init, discrete):
        """REML starts an interaction's smoothing parameters by what built them, not by name.

        One outer step, forced, so the start shows in the fit: a custom
        interaction name without a colon, and a main effect whose column name
        has one, fit exactly as the default-named terms on plain columns.  The
        small ``lambda2_init`` sends the first step past the interaction step
        cap, so the cap clips.
        """
        _, plain, y, weight = _banded_severity(right=False)
        renamed_columns = plain.rename(columns={"risk": "risk:score"})

        def fit(X, risk, name):
            model = SuperGLM(
                family="gaussian",
                terms=[
                    term(risk, Spline(n_knots=4)),
                    term("band", Categorical(base="first")),
                    interaction(SplineCategorical(risk, "band"), name=name),
                ],
                selection_penalty=0.0,
                discrete=discrete,
                n_bins=32,
            )
            with pytest.warns(ConvergenceWarning, match="max_reml_iter"):
                return model.fit_reml(
                    X, y, sample_weight=weight, max_reml_iter=1, lambda2_init=lambda2_init
                )

        reference = fit(plain, "risk", None)
        renamed = fit(renamed_columns, "risk:score", "by_band")

        np.testing.assert_allclose(
            renamed.predict(renamed_columns), reference.predict(plain), rtol=1e-10
        )


class TestNaturalSplineModelSpecifics:
    def test_natural_spline_reconstruct(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": NaturalSpline(n_knots=10), "region": Categorical()},
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        raw = model.reconstruct_feature("age")
        assert "x" in raw and "relativity" in raw
        assert np.all(np.isfinite(raw["relativity"]))
        assert np.all(raw["relativity"] > 0)

    def test_spline_cat_natural_fit_predict(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": NaturalSpline(n_knots=10), "region": Categorical()},
            interactions=[("age", "region")],
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        pred = model.predict(X)
        assert pred.shape == (len(y),) and np.all(pred > 0)

    def test_spline_cat_natural_reconstruct(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": NaturalSpline(n_knots=10), "region": Categorical()},
            interactions=[("age", "region")],
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        raw = model.reconstruct_feature("age:region")
        assert raw["interaction"] is True
        assert "per_level" in raw

    def test_spline_cat_natural_spline_class(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": NaturalSpline(n_knots=10), "region": Categorical()},
            interactions=[("age", "region")],
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        assert isinstance(model._interaction_specs["age:region"], SplineCategorical)
        assert isinstance(model._specs["age"], NaturalSpline)


class TestCubicRegressionSplineModelSpecifics:
    def test_cr_spline_reconstruct(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": CubicRegressionSpline(n_knots=10), "region": Categorical()},
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        raw = model.reconstruct_feature("age")
        assert "x" in raw and "relativity" in raw
        assert np.all(np.isfinite(raw["relativity"]))
        assert np.all(raw["relativity"] > 0)


class TestNumericCategoricalModelSpecifics:
    def test_reconstruct_per_level_slopes(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"bm": Numeric(), "region": Categorical()},
            interactions=[("bm", "region")],
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        raw = model.reconstruct_feature("bm:region")
        assert "relativities_per_unit" in raw

    def test_auto_detect_swaps_order(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"bm": Numeric(), "region": Categorical()},
            interactions=[("region", "bm")],
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        assert "bm:region" in model._interaction_specs
        assert isinstance(model._interaction_specs["bm:region"], NumericCategorical)


class TestCategoricalInteractionModelSpecifics:
    def test_reconstruct_pairs(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"region": Categorical(), "type": Categorical()},
            interactions=[("region", "type")],
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        raw = model.reconstruct_feature("region:type")
        assert "pairs" in raw


class TestNumericInteractionModelSpecifics:
    def test_reconstruct(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"bm": Numeric(), "density": Numeric()},
            interactions=[("bm", "density")],
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        raw = model.reconstruct_feature("bm:density")
        assert "coef" in raw


class TestPolynomialInteractionModelSpecifics:
    def test_reconstruct_2d(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": Polynomial(degree=2), "bm": Polynomial(degree=2)},
            interactions=[("age", "bm")],
            selection_penalty=0.01,
        )
        model.fit(X, y, sample_weight=sample_weight)
        raw = model.reconstruct_feature("age:bm")
        assert raw["log_relativity"].ndim == 2


# ── Interaction API tests ─────────────────────────────────────


class TestInteractionAPI:
    def test_add_interaction_via_constructor(self, simple_model_data):
        X, y = simple_model_data
        model = SuperGLM(
            features={"x": Spline(n_knots=5), "cat": Categorical()},
            interactions=[("x", "cat")],
        )
        model.fit(X, y)
        assert "x:cat" in model._interaction_specs

    def test_auto_detect_spline_categorical(self, simple_model_data):
        X, y = simple_model_data
        model = SuperGLM(
            features={"x": Spline(n_knots=5), "cat": Categorical()},
            interactions=[("x", "cat")],
        )
        model.fit(X, y)
        assert isinstance(model._interaction_specs["x:cat"], SplineCategorical)

    def test_spline_shorthand_auto_detects_interaction_parent(self, simple_model_data):
        X, y = simple_model_data
        X = X.rename(columns={"cat": "z"})
        model = SuperGLM(
            splines=["x"],
            n_knots=5,
            interactions=[("x", "z")],
        )

        model.fit(X, y)

        assert isinstance(model._interaction_specs["x:z"], SplineCategorical)

    def test_auto_detect_swaps_spline_cat(self, simple_model_data):
        X, y = simple_model_data
        model = SuperGLM(
            features={"x": Spline(n_knots=5), "cat": Categorical()},
            interactions=[("cat", "x")],
        )
        model.fit(X, y)
        assert "x:cat" in model._interaction_specs

    def test_auto_detect_poly_cat(self, simple_model_data):
        X, y = simple_model_data
        X = X.rename(columns={"x": "p", "cat": "c"})
        model = SuperGLM(
            features={"p": Polynomial(degree=2), "c": Categorical()},
            interactions=[("p", "c")],
        )
        model.fit(X, y)
        assert isinstance(model._interaction_specs["p:c"], PolynomialCategorical)

    def test_auto_detect_swaps_poly_cat(self, simple_model_data):
        X, y = simple_model_data
        X = X.rename(columns={"x": "p", "cat": "c"})
        model = SuperGLM(
            features={"p": Polynomial(degree=2), "c": Categorical()},
            interactions=[("c", "p")],
        )
        model.fit(X, y)
        assert "p:c" in model._interaction_specs

    def test_auto_detect_num_cat(self, simple_model_data):
        X, y = simple_model_data
        X = X.rename(columns={"x": "n", "cat": "c"})
        model = SuperGLM(
            features={"n": Numeric(), "c": Categorical()},
            interactions=[("n", "c")],
        )
        model.fit(X, y)
        assert isinstance(model._interaction_specs["n:c"], NumericCategorical)

    def test_auto_detect_swaps_num_cat(self, simple_model_data):
        X, y = simple_model_data
        X = X.rename(columns={"x": "n", "cat": "c"})
        model = SuperGLM(
            features={"n": Numeric(), "c": Categorical()},
            interactions=[("c", "n")],
        )
        model.fit(X, y)
        assert "n:c" in model._interaction_specs

    def test_auto_detect_cat_cat(self, simple_model_data):
        X, y = simple_model_data
        X["a"] = X["cat"]
        X["b"] = np.where(X["cat"] == "A", "X", "Y")
        model = SuperGLM(
            features={"a": Categorical(), "b": Categorical()},
            interactions=[("a", "b")],
        )
        model.fit(X, y)
        assert isinstance(model._interaction_specs["a:b"], CategoricalInteraction)

    def test_auto_detect_num_num(self, simple_model_data):
        X, y = simple_model_data
        X["a"] = X["x"]
        X["b"] = X["x"] * 2.0
        model = SuperGLM(
            features={"a": Numeric(), "b": Numeric()},
            interactions=[("a", "b")],
        )
        model.fit(X, y)
        assert isinstance(model._interaction_specs["a:b"], NumericInteraction)

    def test_auto_detect_poly_poly(self, simple_model_data):
        X, y = simple_model_data
        X["a"] = X["x"]
        X["b"] = X["x"] * 2.0
        model = SuperGLM(
            features={"a": Polynomial(degree=2), "b": Polynomial(degree=3)},
            interactions=[("a", "b")],
        )
        model.fit(X, y)
        assert isinstance(model._interaction_specs["a:b"], PolynomialInteraction)

    def test_error_unknown_parent(self, simple_model_data):
        X, y = simple_model_data
        X = X.rename(columns={"cat": "a"})
        model = SuperGLM(
            features={"a": Categorical()},
            interactions=[("a", "nonexistent")],
        )
        with pytest.raises(ValueError, match="Parent feature not found"):
            model.fit(X, y)

    def test_auto_detect_spline_spline(self, simple_model_data):
        X, y = simple_model_data
        X["a"] = X["x"]
        X["b"] = X["x"] * 2.0
        model = SuperGLM(
            features={"a": Spline(n_knots=5), "b": Spline(n_knots=5)},
            interactions=[("a", "b")],
        )
        model.fit(X, y)
        assert isinstance(model._interaction_specs["a:b"], TensorInteraction)

    def test_auto_detect_spline_numeric(self, simple_model_data):
        X, y = simple_model_data
        X["a"] = X["x"]
        X["b"] = X["x"] * 2.0
        model = SuperGLM(
            features={"a": Spline(n_knots=5), "b": Numeric()},
            interactions=[("a", "b")],
        )
        model.fit(X, y)
        assert isinstance(model._interaction_specs["a:b"], SplineNumeric)

    def test_duplicate_interaction_in_constructor(self, simple_model_data):
        X, y = simple_model_data
        model = SuperGLM(
            features={"x": Spline(n_knots=5), "cat": Categorical()},
            interactions=[("x", "cat"), ("x", "cat")],
        )
        model.fit(X, y)
        assert "x:cat" in model._interaction_specs


# ── Summary tests (parameterized) ────────────────────────────

_SUMMARY_CASES = [
    pytest.param(k, id=k) for k in ("spline_cat", "cat_cat", "num_cat", "num_num", "poly_poly")
]


class TestInteractionSummary:
    @pytest.mark.parametrize("case_id", _SUMMARY_CASES)
    def test_interaction_in_summary(self, interaction_data, case_id):
        features, interactions, iname = _make_case(case_id)
        X, y, sample_weight = interaction_data
        model = SuperGLM(features=features, interactions=interactions, selection_penalty=0.01)
        model.fit(X, y, sample_weight=sample_weight)
        m = model.metrics(X, y, sample_weight=sample_weight)
        assert iname in str(m.summary())


# ── No-overhead test ──────────────────────────────────────────


class TestNoOverhead:
    def test_model_without_interactions_unchanged(self, simple_model_data):
        X, y = simple_model_data
        model = SuperGLM(
            features={"x": Spline(n_knots=5), "cat": Categorical()},
            selection_penalty=0.01,
        )
        model.fit(X, y)
        pred = model.predict(X)
        assert pred.shape == (len(y),)
        assert model._interaction_order == []
        assert model._interaction_specs == {}


# ── TensorInteraction build tests ─────────────────────────────


class TestTensorInteractionBuild:
    def test_build_shape(self):
        s1 = Spline(kind="ps", n_knots=5)
        s2 = Spline(kind="ps", n_knots=5)
        rng = np.random.default_rng(42)
        x1 = rng.uniform(0, 100, 500)
        x2 = rng.uniform(0, 50, 500)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(5, 5))
        info = ti.build(x1, x2, {"a": s1, "b": s2})
        assert info.columns.shape == (500, 8 * 8)
        assert info.n_cols == 64

    def test_penalty_leaves_only_bilinear_null_space(self):
        s1 = Spline(n_knots=5)
        s2 = Spline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(5, 5))
        info = ti.build(x1, x2, {"a": s1, "b": s2})
        eigvals = np.linalg.eigvalsh(info.penalty_matrix)
        assert np.sum(eigvals < 1e-10) == 1

    def test_kronecker_values(self):
        s1 = Spline(kind="ps", n_knots=3)
        s2 = Spline(kind="ps", n_knots=3)
        rng = np.random.default_rng(42)
        x1 = rng.uniform(0, 100, 200)
        x2 = rng.uniform(0, 50, 200)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(3, 3))
        info = ti.build(x1, x2, {"a": s1, "b": s2})
        T = info.columns.toarray()

        from scipy.interpolate import BSpline as BSpl

        m1, m2 = ti._marginal1, ti._marginal2
        x1_clip = np.clip(x1, m1.lo, m1.hi)
        x2_clip = np.clip(x2, m2.lo, m2.hi)
        B1 = BSpl.design_matrix(x1_clip, m1.knots, m1.degree).toarray() @ m1.projection
        B2 = BSpl.design_matrix(x2_clip, m2.knots, m2.degree).toarray() @ m2.projection

        for i in [0, 50, 150]:
            expected = np.kron(B1[i], B2[i])
            np.testing.assert_allclose(T[i], expected, atol=1e-12)

    def test_sparse_output(self):
        import scipy.sparse as sp

        s1 = Spline(n_knots=5)
        s2 = Spline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")
        info = ti.build(x1, x2, {"a": s1, "b": s2})
        assert sp.issparse(info.columns)

    def test_parent_names(self):
        ti = TensorInteraction("age", "vehage")
        assert ti.parent_names == ("age", "vehage")

    def test_custom_knots(self):
        s1 = Spline(kind="ps", n_knots=5)
        s2 = Spline(kind="ps", n_knots=5)
        x1 = np.linspace(0, 100, 200)
        x2 = np.linspace(0, 50, 200)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(3, 4))
        info = ti.build(x1, x2, {"a": s1, "b": s2})
        assert info.n_cols == 6 * 7

    def test_decompose_returns_bilinear_and_wiggly_groups(self):
        s1 = Spline(kind="ps", n_knots=5)
        s2 = Spline(kind="ps", n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(5, 5), decompose=True)
        infos = ti.build(x1, x2, {"a": s1, "b": s2})

        assert isinstance(infos, list)
        assert [info.subgroup_name for info in infos] == ["bilinear", "wiggly"]
        assert infos[0].n_cols == 1
        assert infos[1].n_cols == (8 * 8 - 1)
        assert infos[0].projection is not None
        assert infos[1].projection is not None

    def test_tensor_interaction_does_not_use_ssp_reparametrization(self):
        s1 = Spline(n_knots=5)
        s2 = Spline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(5, 5))
        info = ti.build(x1, x2, {"a": s1, "b": s2})

        assert info.reparametrize is False

    def test_decomposed_tensor_bilinear_group_is_unpenalized(self):
        s1 = Spline(n_knots=5)
        s2 = Spline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(5, 5), decompose=True)
        bilinear, wiggly = ti.build(x1, x2, {"a": s1, "b": s2})

        assert bilinear.subgroup_name == "bilinear"
        assert bilinear.penalized is False
        assert bilinear.penalty_matrix is None
        assert wiggly.subgroup_name == "wiggly"
        assert wiggly.reparametrize is False
        assert wiggly.penalty_components is not None
        assert [suffix for suffix, _ in wiggly.penalty_components] == [
            "margin_a",
            "margin_b",
        ]

    def test_reconstruct_2d(self):
        s1 = Spline(n_knots=5)
        s2 = Spline(n_knots=5)
        x1 = np.linspace(0, 100, 200)
        x2 = np.linspace(0, 50, 200)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(5, 5))
        info = ti.build(x1, x2, {"a": s1, "b": s2})

        beta = np.zeros(info.n_cols)
        beta[0] = 0.1
        raw = ti.reconstruct(beta, n_points=20)

        assert "x1" in raw and "x2" in raw
        assert raw["log_relativity"].shape == (20, 20)
        assert raw["relativity"].shape == (20, 20)
        assert raw["interaction"] is True


# ── TensorInteraction model-level specifics ───────────────────


class TestTensorInteractionModelSpecifics:
    def test_reconstruct_2d_surface(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": Spline(n_knots=10), "bm": Spline(n_knots=5)},
            interactions=[("age", "bm")],
            selection_penalty=0.1,
        )
        model.fit(X, y, sample_weight=sample_weight)
        raw = model.reconstruct_feature("age:bm")
        assert "x1" in raw and "x2" in raw
        assert raw["log_relativity"].ndim == 2

    def test_auto_dispatch_with_kwargs(self):
        model = SuperGLM(features={"a": Spline(n_knots=5), "b": Spline(n_knots=5)})
        model._add_interaction("a", "b", n_knots=(3, 4), decompose=True)
        ispec = model._interaction_specs["a:b"]
        assert isinstance(ispec, TensorInteraction)
        assert ispec._n_knots == (3, 4)
        assert ispec._decompose is True

    def test_natural_spline_parents(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": NaturalSpline(n_knots=10), "bm": NaturalSpline(n_knots=5)},
            interactions=[("age", "bm")],
            selection_penalty=0.1,
        )
        model.fit(X, y, sample_weight=sample_weight)
        pred = model.predict(X)
        assert pred.shape == (len(y),) and np.all(pred > 0)

    def test_decomposed_fit_predict_roundtrip(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": Spline(n_knots=10), "bm": Spline(n_knots=5)},
            selection_penalty=0.1,
        )
        model._add_interaction("age", "bm", decompose=True)
        model.fit(X, y, sample_weight=sample_weight)
        pred = model.predict(X)
        assert pred.shape == (len(y),) and np.all(pred > 0)
        names = [g.name for g in model._groups if g.feature_name == "age:bm"]
        assert names == ["age:bm:bilinear", "age:bm:wiggly"]
        raw = model.reconstruct_feature("age:bm")
        assert raw["log_relativity"].ndim == 2

    def test_generated_fitted_group_names_cannot_alias(self):
        X = pd.DataFrame(
            {
                "a": np.linspace(-1.0, 1.0, 80),
                "b": np.linspace(0.0, 2.0, 80),
                "a:b:bilinear": np.linspace(-2.0, 2.0, 80),
            }
        )
        y = 0.4 + np.sin(X["a"].to_numpy()) + 0.2 * X["b"].to_numpy()
        model = SuperGLM(
            family="gaussian",
            features={
                "a": Spline(n_knots=5),
                "b": Spline(n_knots=5),
                "a:b:bilinear": Numeric(),
            },
            selection_penalty=0.0,
        )
        model._add_interaction("a", "b", decompose=True)

        with pytest.raises(ValueError, match="group names must be unique.*a:b:bilinear"):
            model.fit(X, y)

    def test_decomposed_fit_reml_updates_both_subgroups(self, interaction_data):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            features={"age": Spline(n_knots=10), "bm": Spline(n_knots=5)},
            selection_penalty=0.0,
        )
        model._add_interaction("age", "bm", decompose=True)
        model.fit_reml(X, y, sample_weight=sample_weight, max_reml_iter=3)
        names = [g.name for g in model._groups if g.feature_name == "age:bm"]
        assert names == ["age:bm:bilinear", "age:bm:wiggly"]
        assert "age:bm:bilinear" not in model._reml_lambdas
        assert "age:bm:wiggly:margin_age" in model._reml_lambdas
        assert "age:bm:wiggly:margin_bm" in model._reml_lambdas

    def test_prediction_uses_direct_score_without_transform(self, interaction_data, monkeypatch):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"age": Spline(n_knots=6), "bm": Spline(n_knots=5)},
            interactions=[("age", "bm")],
        )
        model.fit(X[["age", "bm"]], y, sample_weight=sample_weight)
        baseline = model.predict(X[["age", "bm"]])

        spec = model._interaction_specs["age:bm"]

        def _raise_transform(*args, **kwargs):
            raise AssertionError("TensorInteraction.transform should not be used for prediction")

        monkeypatch.setattr(spec, "transform", _raise_transform)

        np.testing.assert_allclose(
            model.predict(X[["age", "bm"]]),
            baseline,
            rtol=1e-12,
            atol=1e-12,
        )


class TestTensorInteractionFrequencyReplication:
    """Integer frequency mass is literal row replication for scalar tensors."""

    @staticmethod
    def _fixture():
        rng = np.random.default_rng(12)
        n = 120
        x1 = rng.uniform(0.0, 1.0, n)
        x2 = rng.uniform(0.0, 1.0, n)
        counts = rng.integers(1, 4, n)
        eta = (
            0.2
            + 0.8 * np.sin(2.0 * np.pi * x1)
            + 0.7 * np.cos(2.0 * np.pi * x2)
            + 0.65 * np.sin(2.0 * np.pi * x1) * np.cos(2.0 * np.pi * x2)
        )
        y = rng.poisson(np.exp(eta)).astype(np.float64)
        frame = pd.DataFrame({"x1": x1, "x2": x2})
        expanded = frame.loc[frame.index.repeat(counts)].reset_index(drop=True)
        return frame, y, counts, expanded, np.repeat(y, counts)

    @staticmethod
    def _model():
        return SuperGLM(
            family="poisson",
            features={"x1": Spline(n_knots=3), "x2": Spline(n_knots=3)},
            interactions=[("x1", "x2")],
            selection_penalty=0.0,
            spline_penalty=0.35,
            weight_semantics="frequency",
            direct_solve="gram",
            tol=1e-11,
            max_iter=200,
        )

    @staticmethod
    def _kkt_certificate(model, frame, y, sample_weight, *, reml):
        from superglm.model.reml_setup import collect_reml_groups
        from superglm.reml.penalty_algebra import (
            build_penalty_context,
            build_penalty_matrix,
        )

        weights = np.asarray(sample_weight, dtype=np.float64)
        design = model._dm.toarray()
        mu = np.asarray(model.predict(frame), dtype=np.float64)
        beta = np.asarray(model.result.beta, dtype=np.float64)
        if reml:
            reml_groups = collect_reml_groups(model._groups, model._dm.group_matrices)
            components, _, _ = build_penalty_context(
                model._dm.group_matrices,
                reml_groups,
            )
            penalty = build_penalty_matrix(
                model._dm.group_matrices,
                model._groups,
                model._reml_lambdas,
                model._dm.p,
                reml_penalties=components,
            )
        else:
            penalty = build_penalty_matrix(
                model._dm.group_matrices,
                model._groups,
                model.lambda2,
                model._dm.p,
            )

        score = design.T @ (weights * (y - mu))
        penalty_score = penalty @ beta
        intercept_score = float(np.sum(weights * (y - mu)))
        kkt_scale = max(
            1.0,
            float(np.linalg.norm(score, ord=np.inf)),
            float(np.linalg.norm(penalty_score, ord=np.inf)),
        )
        kkt_residual = float(
            np.linalg.norm(
                np.concatenate(([intercept_score], score - penalty_score)),
                ord=np.inf,
            )
            / kkt_scale
        )

        augmented = np.column_stack([np.ones(len(frame)), design])
        hessian = augmented.T @ ((weights * mu)[:, None] * augmented)
        hessian[1:, 1:] += penalty
        condition = float(np.linalg.cond(hessian))
        dimension = hessian.shape[0]
        gamma = dimension * np.finfo(np.float64).eps
        certification_bound = 128.0 * gamma * max(1.0, condition)
        return kkt_residual, certification_bound

    def test_fixed_and_reml_fits_match_literal_row_replication(self):
        frame, y, counts, expanded, expanded_y = self._fixture()
        weights = counts.astype(np.float64)

        for reml in (False, True):
            compressed = self._model()
            literal = self._model()
            if reml:
                compressed.fit_reml(
                    frame,
                    y,
                    sample_weight=weights,
                    max_reml_iter=60,
                    reml_tol=1e-9,
                )
                literal.fit_reml(
                    expanded,
                    expanded_y,
                    max_reml_iter=60,
                    reml_tol=1e-9,
                )
                assert compressed._reml_result.converged
                assert literal._reml_result.converged
            else:
                compressed.fit(frame, y, sample_weight=weights)
                literal.fit(expanded, expanded_y)

            compressed_kkt, compressed_bound = self._kkt_certificate(
                compressed,
                frame,
                y,
                weights,
                reml=reml,
            )
            literal_kkt, literal_bound = self._kkt_certificate(
                literal,
                expanded,
                expanded_y,
                np.ones(len(expanded_y)),
                reml=reml,
            )
            bound = max(compressed_bound, literal_bound)
            assert compressed_kkt <= bound
            assert literal_kkt <= bound

            compressed_prediction = np.asarray(compressed.predict(frame), dtype=np.float64)
            literal_prediction = np.asarray(literal.predict(frame), dtype=np.float64)
            scale = max(
                1.0,
                float(np.linalg.norm(compressed_prediction, ord=np.inf)),
                float(np.linalg.norm(literal_prediction, ord=np.inf)),
            )
            np.testing.assert_allclose(
                compressed_prediction,
                literal_prediction,
                rtol=bound,
                atol=bound * scale,
            )
            assert compressed.result.deviance == pytest.approx(
                literal.result.deviance,
                rel=bound,
                abs=bound * max(1.0, abs(literal.result.deviance)),
            )
            assert compressed.result.effective_df == pytest.approx(
                literal.result.effective_df,
                rel=bound,
                abs=bound * max(1.0, abs(literal.result.effective_df)),
            )

            if reml:
                assert compressed._reml_lambdas.keys() == literal._reml_lambdas.keys()
                for name in compressed._reml_lambdas:
                    assert np.log(compressed._reml_lambdas[name]) == pytest.approx(
                        np.log(literal._reml_lambdas[name]),
                        rel=bound,
                        abs=bound,
                    )

    def test_omitting_only_tensor_geometry_mass_breaks_replication(self, monkeypatch):
        frame, y, counts, expanded, expanded_y = self._fixture()
        literal = self._model()
        literal.fit(expanded, expanded_y)

        original_build = TensorInteraction.build

        def _build_without_tensor_geometry(
            interaction,
            x1,
            x2,
            parent_specs,
            sample_weight=None,
            **kwargs,
        ):
            if sample_weight is not None:
                sample_weight = np.ones(len(sample_weight), dtype=np.float64)
            return original_build(
                interaction,
                x1,
                x2,
                parent_specs,
                sample_weight=sample_weight,
                **kwargs,
            )

        monkeypatch.setattr(TensorInteraction, "build", _build_without_tensor_geometry)
        mutated = self._model()
        mutated.fit(frame, y, sample_weight=counts.astype(np.float64))

        literal_prediction = np.asarray(literal.predict(frame), dtype=np.float64)
        mutated_prediction = np.asarray(mutated.predict(frame), dtype=np.float64)
        mutation_gap = float(np.linalg.norm(mutated_prediction - literal_prediction, ord=np.inf))
        nonzero_bound = np.sqrt(np.finfo(np.float64).eps) * max(
            1.0,
            float(np.linalg.norm(literal_prediction, ord=np.inf)),
        )
        assert mutation_gap > nonzero_bound


class TestDirectInteractionPrediction:
    @pytest.mark.parametrize(
        ("features", "interaction", "columns"),
        [
            (
                {"bm": Numeric(), "density": Numeric()},
                ("bm", "density"),
                ["bm", "density"],
            ),
            (
                {"bm": Numeric(), "region": Categorical(base="first")},
                ("bm", "region"),
                ["bm", "region"],
            ),
            (
                {"region": Categorical(base="first"), "type": Categorical(base="first")},
                ("region", "type"),
                ["region", "type"],
            ),
            (
                {"bm": Polynomial(degree=3), "density": Polynomial(degree=2)},
                ("bm", "density"),
                ["bm", "density"],
            ),
            (
                {"bm": Polynomial(degree=3), "region": Categorical(base="first")},
                ("bm", "region"),
                ["bm", "region"],
            ),
        ],
    )
    def test_prediction_uses_direct_score_without_transform(
        self,
        interaction_data,
        monkeypatch,
        features,
        interaction,
        columns,
    ):
        X, y, sample_weight = interaction_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features=features,
            interactions=[interaction],
        )
        model.fit(X[columns], y, sample_weight=sample_weight)
        baseline = model.predict(X[columns])
        name = f"{interaction[0]}:{interaction[1]}"
        spec = model._interaction_specs[name]

        def _raise_transform(*args, **kwargs):
            raise AssertionError(f"{type(spec).__name__}.transform should not be used")

        monkeypatch.setattr(spec, "transform", _raise_transform)

        np.testing.assert_allclose(model.predict(X[columns]), baseline, rtol=1e-12, atol=1e-12)


# ── Interaction margins outside the training range ─────────────


_rating_cells = custom_margins.rating_cells


def _rating_model(kind, n_knots, extrapolation, *, boundary=None, discrete=False, m=2):
    from superglm import cat, interaction, s, ti

    return SuperGLM(
        family="poisson",
        terms=[
            s("age", kind=kind, n_knots=3, extrapolation=extrapolation, boundary=boundary, m=m),
            s("bonus", kind=kind, n_knots=3, extrapolation=extrapolation, m=m),
            cat("region", base="A"),
            ti("age", "bonus", n_knots=n_knots),
            interaction(SplineCategorical("age", "region")),
        ],
        selection_penalty=0.0,
        spline_penalty=0.03,
        discrete=discrete,
        n_jobs=1,
    )


def _interaction_contrasts(model, age):
    """The log-rate contrasts the tensor and the region-B curve alone move, at ``age``.

    Bonus 95 against 55 at region B leaves the bonus main effect's constant and the
    tensor; region B against A at bonus 95 leaves the region constant and the B curve.
    """

    def log_rate(bonus, region):
        frame = pd.DataFrame({"age": age, "bonus": bonus, "region": region})
        return np.log(np.asarray(model.predict(frame), dtype=np.float64))

    return log_rate(95.0, "B") - log_rate(55.0, "B"), log_rate(95.0, "B") - log_rate(95.0, "A")


def _continuation(model, span, beyond, tail_from=None):
    """Both contrasts at ``beyond``, and their continuation from four ages on one knot span.

    On one knot span each contrast is a cubic in age plus a constant, so four
    predictions there give it, continued as the cubic itself (a P-spline's end
    polynomial) or, with ``tail_from`` the boundary, as its tangent there (the
    natural linear tail of ``cr`` and ``ns``).
    """
    cubics = [
        np.polynomial.Polynomial.fit(span, curve, 3)
        for curve in _interaction_contrasts(model, span)
    ]
    expected = [
        cubic(beyond)
        if tail_from is None
        else cubic(tail_from) + (beyond - tail_from) * cubic.deriv()(tail_from)
        for cubic in cubics
    ]
    return np.array(_interaction_contrasts(model, beyond)), np.array(expected)


class TestInteractionMarginExtrapolation:
    """An interaction margin continues or refuses past the training range as its spline does."""

    # ``cr`` with m=2 takes the cardinal margin, with m=1 its own linear-tail basis.
    CASES = [("ps", None, 2), ("ps", (4, 5), 2), ("cr", None, 2), ("ns", None, 2), ("cr", None, 1)]
    IDS = ["ps", "ps_knot_override", "cr_cardinal", "ns", "cr_m1"]

    @pytest.mark.parametrize(("kind", "n_knots", "m"), CASES, ids=IDS)
    def test_extend_continues_both_interactions(self, kind, n_knots, m):
        """Under ``extrapolation="extend"`` both interaction curves continue past the range.

        Every margin here has its end knots at or inside 35 and 65, so the spans
        read lie on one knot span. A margin held at the boundary moves neither
        contrast past it, missing the continuation by 0.07 or more. 1e-10 bounds
        the predictions' rounding, of order 1e-15 on these contrasts of order 1,
        as the four-point extrapolation amplifies it.
        """
        X, y = _rating_cells()
        model = _rating_model(kind, n_knots, "extend", m=m).fit(X, y)
        ends = ((75.0, [66.0, 69.0, 72.0, 75.0], 80.0), (25.0, [25.0, 28.0, 31.0, 34.0], 20.0))
        for edge, span, beyond in ends:
            tail_from = edge if kind in {"cr", "ns"} else None
            actual, expected = _continuation(model, np.array(span), np.array([beyond]), tail_from)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)

    @pytest.mark.parametrize(("kind", "n_knots", "m"), CASES, ids=IDS)
    def test_error_refuses_in_both_interactions(self, kind, n_knots, m):
        """Under ``extrapolation="error"`` both interactions refuse a row past the range.

        Their own ``transform`` and ``score`` refuse as the spline does, and read
        a row on the boundary.
        """
        X, y = _rating_cells()
        model = _rating_model(kind, n_knots, "error", m=m).fit(X, y)
        terms = (("age:bonus", np.array([95.0])), ("age:region", np.array(["B"])))
        for (name, other), age in itertools.product(terms, (80.0, 20.0)):
            spec = model._interaction_specs[name]
            width = spec.transform(np.array([75.0]), other).shape[1]
            with pytest.raises(ValueError, match="outside training range"):
                spec.transform(np.array([age]), other)
            with pytest.raises(ValueError, match="outside training range"):
                spec.score(np.array([age]), other, np.zeros(width))

    def test_a_boundary_inside_the_data_continues_the_fitted_rows_past_it(self):
        """Rows past a stated ``boundary`` are fitted on the continued margins, binned or not.

        With ``boundary=(30, 65)`` and ``extend`` the rows at ages 70 and 75 are
        rated on the end cubic of the span from the last knot, 56.25, to 65. The
        binned fit, whose bins hold each distinct value, is the exact one to the
        solve's tolerance, so its tensor block reads the same continued rows. Each
        fit's deviance is that of its predictions on its own rows, so the rows it was
        fitted on are the ones it quotes: a region curve fitted on held rows and
        quoted on continued ones misses it by 0.02 against 0.56. The deviance is of
        order 1e-8 on these noise-free rates, and the two evaluations agree to about
        1e-20, so 1e-6 relative leaves only the solve's rounding.
        """
        X, y = _rating_cells()
        fits = [
            _rating_model("ps", None, "extend", boundary=(30.0, 65.0), discrete=discrete).fit(X, y)
            for discrete in (False, True)
        ]
        for model in fits:
            actual, expected = _continuation(
                model, np.array([57.0, 60.0, 62.5, 65.0]), np.array([70.0, 75.0])
            )
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
            np.testing.assert_allclose(
                model.metrics(X, y).deviance, model.result.deviance, rtol=1e-6, atol=0
            )
        np.testing.assert_allclose(fits[1].predict(X), fits[0].predict(X), rtol=1e-6, atol=0)

    @pytest.mark.pins_behaviour
    @pytest.mark.parametrize("kind", ["ps", "cr"])
    def test_a_model_saved_with_held_margins_quotes_as_saved_until_refitted(self, kind):
        """A model saved before its interaction margins followed the policy quotes as saved.

        Master 5f28e8e80 fitted the rows past ``boundary=(30, 65)`` on interaction
        margins held at the boundary, so a term loaded without the mark of a fit here
        reads them so: the model predicts its rows as it did when saved, and their
        deviance is the fit's. Read continued, its training quotes moved by up to 104%
        and the deviance from 0.074 to 1.35 (``ps``). A refit builds the margins
        anew, and it is a fit made here.
        """
        path = SAVED_HELD_MARGINS / f"interactions_past_boundary_{kind}.pkl.xz"
        with lzma.open(path, "rb") as handle:
            record = pickle.load(handle)
        model, X, y = record["model"], record["frame"], record["y"]
        assert_predicts_as_saved(model, X, record["prediction"])
        np.testing.assert_allclose(
            model.metrics(X, y).deviance, model.result.deviance, rtol=1e-9, atol=0
        )
        model.fit(X, y)
        fresh = _rating_model(kind, None, "extend", boundary=(30.0, 65.0)).fit(X, y)
        np.testing.assert_allclose(model.predict(X), fresh.predict(X), rtol=1e-10, atol=0)

    @pytest.mark.pins_behaviour
    def test_a_custom_constructor_without_the_policy_builds_a_knot_override(self):
        """A knot-count override rebuilds a subclass's margin through its constructor as before.

        Only a clone of superglm's own spline is given the parent's policy, so a
        subclass whose constructor takes only the options it took before builds the
        override, and under the default ``clip`` the model is the stock spline's.
        """
        from superglm import interaction, term

        class FixedOptionsPSpline(PSpline):
            def __init__(
                self,
                n_knots=3,
                degree=3,
                knot_strategy="uniform",
                penalty="ssp",
                boundary=None,
                knot_alpha=0.2,
                m=2,
            ):
                super().__init__(
                    n_knots=n_knots,
                    degree=degree,
                    knot_strategy=knot_strategy,
                    penalty=penalty,
                    boundary=boundary,
                    knot_alpha=knot_alpha,
                    m=m,
                )

        X, y = _rating_cells()

        def fit(age):
            return SuperGLM(
                family="poisson",
                terms=[
                    term("age", age),
                    term("bonus", PSpline(n_knots=3)),
                    interaction(TensorInteraction("age", "bonus", n_knots=(4, 5))),
                ],
                selection_penalty=0.0,
                spline_penalty=0.03,
                n_jobs=1,
            ).fit(X, y)

        custom, stock = fit(FixedOptionsPSpline()), fit(PSpline(n_knots=3))
        np.testing.assert_allclose(custom.predict(X), stock.predict(X), rtol=1e-10, atol=0)

    @pytest.mark.pins_behaviour
    @pytest.mark.parametrize("policy", ["clip", "extend", "error"])
    @pytest.mark.parametrize(
        "spline",
        [
            custom_margins.InRangeRaw,
            custom_margins.InRangeIngredients,
            custom_margins.WrappedPSpline,
            custom_margins.CallableMarginPSpline,
        ],
        ids=["raw_basis", "ingredients", "partial", "callable"],
    )
    def test_a_custom_tensor_margin_is_handed_the_training_range_under_every_policy(
        self, spline, policy
    ):
        """A custom tensor margin reads its points clamped to the training range, whatever its policy.

        Only the margins of superglm's own splines follow the policy. A subclass's, and
        the evaluator it hands the tensor (its raw basis, a bound method of its own, the
        stock one in ``functools.partial``, a callable object declaring the policy),
        read points as master 5f28e8e80 read them. The first two read only the base
        interval and refuse a point past it, as SciPy's does without extrapolation. The
        tensor's rows at ages 75, 80 and 90 are its row at 75 to the rounding of their
        projection.
        """
        from superglm import interaction, s, term

        X, y = _rating_cells()
        model = SuperGLM(
            family="poisson",
            terms=[
                term("age", spline(n_knots=3, extrapolation=policy)),
                s("bonus", kind="ps", n_knots=3),
                interaction(TensorInteraction("age", "bonus")),
            ],
            selection_penalty=0.0,
            spline_penalty=0.03,
            n_jobs=1,
        ).fit(X, y)
        rows = model._interaction_specs["age:bonus"].transform(
            np.array([75.0, 80.0, 90.0]), np.full(3, 95.0)
        )
        np.testing.assert_allclose(
            rows, rows[[0, 0, 0]], rtol=0, atol=16 * 2.0**-53 * np.abs(rows).max()
        )

    @pytest.mark.pins_behaviour
    @pytest.mark.parametrize("case", list(custom_margins.CASES)[1:])
    def test_a_custom_margin_fits_and_quotes_as_on_master(self, case):
        """A model with a custom interaction margin under ``extend`` fits and quotes as master's did.

        The cases are the reviews' (``tests/_custom_margin_splines.py``): a tensor margin
        whose raw basis continues past the range, the same handed to the tensor as a callable
        object, the stock evaluator in ``functools.partial``, the one-argument signature,
        evaluators that read only the base interval, and a constructor that configures its
        evaluator, under a knot-count override; and a region curve on a subclass that keeps
        the stock raw basis (the first case, saved, is
        ``test_a_model_saved_with_a_custom_region_curve_quotes_as_saved``). Master
        5f28e8e80's predictions on the rows and on quotes inside ``boundary=(30, 65)``,
        past it and past the data are stored with
        ``scripts/make_saved_interaction_margin_fixtures.py``. A fit stops at the solver's
        tolerance, so other arithmetic moves these predictions far less than 1e-9. At
        91add5b6f, which read some of these margins at their policy, they moved by 5% to
        50%, or were refused.
        """
        X, y = _rating_cells()
        model = custom_margins.custom_margin_model(case).fit(X, y)
        with np.load(SAVED_HELD_MARGINS / "custom_margins.npz") as master:
            for key, frame in (("rows", X), ("quotes", custom_margins.quotes())):
                expected = master[f"{case}/{key}"]
                np.testing.assert_allclose(model.predict(frame), expected, rtol=1e-9, atol=0)

    @pytest.mark.pins_behaviour
    def test_a_wrapped_stock_evaluator_is_fitted_on_the_rows_it_quotes(self):
        """The stock tensor evaluator in ``functools.partial`` is held at the range at fit and quote.

        The fit's deviance is that of its predictions on its own rows, past
        ``boundary=(30, 65)`` too (see
        ``test_a_boundary_inside_the_data_continues_the_fitted_rows_past_it``). At
        91add5b6f, fitted on the continued margin and quoted on the held one, it was 1.036
        against 1.194.
        """
        X, y = _rating_cells()
        model = custom_margins.custom_margin_model("tensor_wrapped").fit(X, y)
        np.testing.assert_allclose(
            model.metrics(X, y).deviance, model.result.deviance, rtol=1e-6, atol=0
        )

    @pytest.mark.pins_behaviour
    def test_a_model_saved_with_a_custom_region_curve_quotes_as_saved(self):
        """A saved model whose region curve is on a custom spline quotes as saved, refitted or not.

        The spline's raw basis continues past ``boundary=(30, 65)`` under every policy,
        and master 5f28e8e80 handed it the covariate as it is, as this code does: the
        model saved there predicts its rows and its quotes past the boundary and the data
        as saved, their deviance is the fit's, and a refit is master's fit. At 91add5b6f,
        which read it at the boundary, its age-80 region-B quote fell from 0.318 to 0.255.
        """
        path = SAVED_HELD_MARGINS / "custom_region_curve_past_boundary.pkl.xz"
        with lzma.open(path, "rb") as handle:
            record = pickle.load(handle)
        model, X, y = record["model"], record["frame"], record["y"]
        assert_predicts_as_saved(model, X, record["prediction"])
        assert_predicts_as_saved(model, record["quotes"], record["quote_prediction"])
        np.testing.assert_allclose(
            model.metrics(X, y).deviance, model.result.deviance, rtol=1e-9, atol=0
        )
        model.fit(X, y)
        np.testing.assert_allclose(
            model.predict(record["quotes"]), record["quote_prediction"], rtol=1e-9, atol=0
        )


# ── Tensor marginal parent geometry tests ──────────────────────


class TestTensorMarginalParentGeometry:
    """Verify that TensorInteraction consumes parent spline geometry."""

    def test_bs_edge_padding_flows_through(self):
        """PSpline parent's open knot vector is used in tensor marginals."""
        s1 = Spline(kind="ps", n_knots=5)
        s2 = Spline(kind="ps", n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(5, 5))
        ti.build(x1, x2, {"a": s1, "b": s2})

        # PSpline uses open knot vector with 0.001*range padding
        # The tensor marginal should inherit the same knot vector
        np.testing.assert_array_equal(ti._marginal1.knots, s1._knots)
        np.testing.assert_array_equal(ti._marginal2.knots, s2._knots)

        # Open knots extend beyond the data range
        assert ti._marginal1.knots[0] < 0.0
        assert ti._marginal1.knots[-1] > 100.0

    def test_natural_spline_marginals_build(self):
        """ns+ns tensor: column count reflects natural constraint reduction."""
        s1 = NaturalSpline(n_knots=5)
        s2 = NaturalSpline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")
        info = ti.build(x1, x2, {"a": s1, "b": s2})

        # NaturalSpline: K_raw = n_knots + degree + 1 = 9
        # Natural constraints remove 2: K_constrained = 7
        # Centering removes 1: K_eff = 6
        assert ti._marginal1.K_eff == 6
        assert ti._marginal2.K_eff == 6
        assert info.n_cols == 6 * 6

    def test_crs_marginals_build(self):
        """cr+cr tensor: uses integrated-f'' penalty, correct column count."""
        s1 = CubicRegressionSpline(n_knots=5)
        s2 = CubicRegressionSpline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")
        info = ti.build(x1, x2, {"a": s1, "b": s2})

        # CRS: K_raw = 9, natural constraints remove 2, centering removes 1 → K_eff = 6
        assert ti._marginal1.K_eff == 6
        assert info.n_cols == 6 * 6

        # Penalty should differ from D2.T@D2 (it's integrated f'')
        # Verify it's not all zeros
        assert np.linalg.norm(ti._marginal1.penalty) > 0

    def test_mixed_bs_ns_build(self):
        """bs+ns tensor builds correctly with different marginal types."""
        s1 = Spline(kind="ps", n_knots=5)
        s2 = NaturalSpline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")
        info = ti.build(x1, x2, {"a": s1, "b": s2})

        # PSpline: K_raw=9, centering removes 1 → K_eff=8
        # NaturalSpline: K_raw=9, natural removes 2, centering removes 1 → K_eff=6
        assert ti._marginal1.K_eff == 8
        assert ti._marginal2.K_eff == 6
        assert info.n_cols == 8 * 6

    def test_mixed_bs_cr_build(self):
        """bs+cr tensor builds correctly with different marginal types."""
        s1 = Spline(kind="ps", n_knots=5)
        s2 = CubicRegressionSpline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")
        info = ti.build(x1, x2, {"a": s1, "b": s2})

        assert ti._marginal1.K_eff == 8
        assert ti._marginal2.K_eff == 6
        assert info.n_cols == 8 * 6

    def test_null_eigenvalue_invariant_bs(self):
        """bs tensor penalty has exactly 1 null eigenvalue (bilinear)."""
        s1 = Spline(n_knots=5)
        s2 = Spline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")
        info = ti.build(x1, x2, {"a": s1, "b": s2})
        eigvals = np.linalg.eigvalsh(info.penalty_matrix)
        assert np.sum(eigvals < 1e-10) == 1

    def test_ns_penalty_is_positive_definite(self):
        """ns tensor penalty has no null eigenvalue.

        The D2 penalty's 'linear in index' null direction is NOT in the
        natural constraint subspace (Z), so after Z-projection + centering
        the penalty is full rank.
        """
        s1 = NaturalSpline(n_knots=5)
        s2 = NaturalSpline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")
        info = ti.build(x1, x2, {"a": s1, "b": s2})
        eigvals = np.linalg.eigvalsh(info.penalty_matrix)
        assert np.all(eigvals > 1e-12), "NS tensor penalty should be positive definite"

    def test_null_eigenvalue_invariant_cr(self):
        """cr tensor penalty has exactly 1 null eigenvalue (bilinear).

        The integrated f'' penalty has null space {constant, linear in x},
        both of which satisfy f''=0 at boundaries. After Z-projection (2
        null eigvals) and centering (removes constant) → 1 null eigenvalue.
        """
        s1 = CubicRegressionSpline(n_knots=5)
        s2 = CubicRegressionSpline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")
        info = ti.build(x1, x2, {"a": s1, "b": s2})
        eigvals = np.linalg.eigvalsh(info.penalty_matrix)
        assert np.sum(eigvals < 1e-10) == 1

    def test_n_knots_none_uses_parent_geometry(self):
        """Default n_knots=None matches parent knot count."""
        s1 = Spline(kind="ps", n_knots=7)
        s2 = Spline(kind="ps", n_knots=4)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")  # n_knots=None
        info = ti.build(x1, x2, {"a": s1, "b": s2})

        # PSpline(n_knots=7): K=11, centered=10
        # PSpline(n_knots=4): K=8, centered=7
        assert ti._marginal1.K_eff == 10
        assert ti._marginal2.K_eff == 7
        assert info.n_cols == 10 * 7

    def test_cardinal_cr_builds(self):
        """CardinalCRSpline is supported for tensor marginals."""
        from superglm.features.spline import CardinalCRSpline

        s1 = CardinalCRSpline(n_knots=5)
        s2 = Spline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")
        info = ti.build(x1, x2, {"a": s1, "b": s2})
        assert info.n_cols > 0

    def test_select_parent_raises(self):
        """Tensor interactions reject select=True parent smooths."""
        s1 = Spline(kind="cr", n_knots=5, select=True)
        s2 = Spline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b")
        with pytest.raises(NotImplementedError, match="single-penalty parent smooths"):
            ti.build(x1, x2, {"a": s1, "b": s2})

    def test_select_parent_discrete_raises(self):
        """Discrete tensor path also rejects select=True parent smooths."""
        s1 = Spline(kind="cr", n_knots=5, select=True, discrete=True)
        s2 = Spline(n_knots=5, discrete=True)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        ones = np.ones_like(x1)
        s1.build_knots_and_penalty(x1, ones)
        s2.build_knots_and_penalty(x2, ones)

        ti = TensorInteraction("a", "b")
        with pytest.raises(NotImplementedError, match="single-penalty parent smooths"):
            ti.build_discrete(x1, x2, {"a": s1, "b": s2}, n_bins=(16, 16))

    def test_cr_n_knots_override(self):
        """CRS parents with n_knots override should not raise TypeError."""
        s1 = CubicRegressionSpline(n_knots=5)
        s2 = CubicRegressionSpline(n_knots=5)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(7, 7))
        info = ti.build(x1, x2, {"a": s1, "b": s2})
        # CRS(n_knots=7): K=11, natural removes 2, centering removes 1 → K_eff=8
        assert ti._marginal1.K_eff == 8
        assert info.n_cols == 8 * 8

    def test_select_parent_n_knots_override_raises(self):
        """select=True parent with n_knots override is still rejected."""
        s1 = Spline(kind="cr", n_knots=8, select=True)
        s2 = Spline(n_knots=8)
        x1 = np.linspace(0, 100, 300)
        x2 = np.linspace(0, 50, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(5, 5))
        with pytest.raises(NotImplementedError, match="single-penalty parent smooths"):
            ti.build(x1, x2, {"a": s1, "b": s2})

    def test_n_knots_override_preserves_knot_alpha(self):
        """Overridden marginals should use the parent's knot_alpha."""
        s1 = Spline(kind="ps", n_knots=10, knot_strategy="quantile_tempered", knot_alpha=0.14)
        s2 = Spline(kind="ps", n_knots=10, knot_strategy="quantile_tempered", knot_alpha=0.14)
        rng = np.random.default_rng(42)
        x1 = rng.exponential(50, 300)
        x2 = rng.exponential(25, 300)
        s1.build(x1)
        s2.build(x2)

        ti = TensorInteraction("a", "b", n_knots=(5, 5))
        ti.build(x1, x2, {"a": s1, "b": s2})

        # Build reference with the correct knot_alpha
        from superglm.features.spline import PSpline

        ref = PSpline(
            n_knots=5,
            knot_strategy="quantile_tempered",
            knot_alpha=0.14,
            boundary=(s1._lo, s1._hi),
        )
        ref._place_knots(x1)
        ref_info = ref.tensor_marginal_ingredients(x1)
        np.testing.assert_array_equal(ti._marginal1.knots, ref_info.knots)


class TestDiscreteTensorRawBand:
    """build_discrete carries the raw B-spline band beside the centred margins."""

    @staticmethod
    def _expand(offsets, values, k_raw):
        expanded = np.zeros((len(offsets), k_raw))
        np.put_along_axis(expanded, offsets[:, None] + np.arange(values.shape[1]), values, axis=1)
        return expanded

    @staticmethod
    def _build(spec1, x1, spec2, x2):
        spec1.build(x1)
        spec2.build(x2)
        ti = TensorInteraction("a", "b")
        return ti, ti.build_discrete(x1, x2, {"a": spec1, "b": spec2}, (64, 64))

    def test_discrete_tensor_build_carries_the_raw_band(self):
        rng = np.random.default_rng(31)
        x1 = rng.uniform(0, 100, 3000)
        x2 = rng.uniform(0, 50, 3000)
        ti, result = self._build(Spline(kind="ps", k=10), x1, Spline(kind="ps", k=10), x2)
        band = result.raw_channels
        assert band.values1.shape == (64, 4) and band.values2.shape == (64, 4)
        assert band.offsets1.min() >= 0 and band.offsets1.max() <= 6
        assert band.k2_raw == 10
        assert band.projection.shape == (100, 81)
        np.testing.assert_array_equal(
            band.projection, np.kron(ti._marginal1.projection, ti._marginal2.projection)
        )
        # Expanding the band and projecting reproduces the stored centred
        # margin bitwise: same raw evaluation, same projection, same product.
        for offsets, values, marginal, basis in (
            (band.offsets1, band.values1, ti._marginal1, result.B1_unique),
            (band.offsets2, band.values2, ti._marginal2, result.B2_unique),
        ):
            reproduced = self._expand(offsets, values, 10) @ marginal.projection
            assert np.abs(reproduced - basis).max() <= 1e-15

    def test_cardinal_cr_margins_carry_no_band(self):
        # Every cardinal function is non-zero across the range, so the raw
        # row is dense: two such margins give a 100-wide joint window, no
        # narrower than the 81 centred columns, and no band is attached.
        # Beside a ps margin the joint window is 10 x 4 = 40 and still pays.
        rng = np.random.default_rng(32)
        x1 = rng.uniform(0, 100, 3000)
        x2 = rng.uniform(0, 50, 3000)
        _ti, result = self._build(Spline(kind="cr", k=10), x1, Spline(kind="cr", k=10), x2)
        assert result.raw_channels is None
        ti, result = self._build(Spline(kind="cr", k=10), x1, Spline(kind="ps", k=10), x2)
        band = result.raw_channels
        assert band.values1.shape == (64, 10) and band.values2.shape == (64, 4)
        assert not band.offsets1.any()
        # The raw stage runs on such pairs in production, so the identity it
        # relies on is pinned here too: each band, expanded and projected,
        # reproduces its stored centred margin.
        for offsets, values, marginal, basis in (
            (band.offsets1, band.values1, ti._marginal1, result.B1_unique),
            (band.offsets2, band.values2, ti._marginal2, result.B2_unique),
        ):
            k_raw = marginal.projection.shape[0]
            reproduced = self._expand(offsets, values, k_raw) @ marginal.projection
            assert np.abs(reproduced - basis).max() <= 1e-15

    def test_legacy_cr_band_is_clamped_at_the_upper_boundary(self):
        # A cr parent with m=1 stays on the projected B-spline basis, whose
        # knot vector is clamped with exact boundary knots.  On an
        # integer-valued column the exact support includes max(x), where the
        # raw row is a lone one in the LAST column: the window must be
        # clamped inside the raw columns or the kernel would index past them.
        rng = np.random.default_rng(33)
        x1 = rng.integers(0, 40, 3000).astype(np.float64)
        x2 = rng.uniform(0, 50, 3000)
        ti, result = self._build(Spline(kind="cr", k=10, m=1), x1, Spline(kind="ps", k=10), x2)
        band = result.raw_channels
        k_raw = ti._marginal1.projection.shape[0]
        width = band.values1.shape[1]
        # The exact support is sorted, so its last row is max(x).
        assert band.offsets1[-1] == k_raw - width
        np.testing.assert_array_equal(band.values1[-1], np.r_[np.zeros(width - 1), 1.0])
        # Z-projected, so the identity holds at round-off rather than bitwise.
        reproduced = self._expand(band.offsets1, band.values1, k_raw) @ ti._marginal1.projection
        assert np.abs(reproduced - result.B1_unique).max() <= 1e-14

    def test_band_continues_the_bins_past_a_boundary_inside_the_data(self):
        # Under extrapolation="extend" the bins past a stated boundary are fitted
        # on the continued basis: the last four, past 90, hold four rows, not one
        # held row, and the band the raw stage reads reproduces them.
        rng = np.random.default_rng(34)
        x1 = rng.uniform(0, 100, 3000)
        x2 = rng.uniform(0, 50, 3000)
        parent = Spline(kind="ps", k=10, boundary=(10.0, 90.0), extrapolation="extend")
        ti, result = self._build(parent, x1, Spline(kind="ps", k=10), x2)
        assert len(np.unique(result.B1_unique[-4:], axis=0)) == 4
        band = result.raw_channels
        raw = self._expand(band.offsets1, band.values1, 10)
        projection = ti._marginal1.projection
        # Each side is a cubic B-spline row (de Boor's recursion, a few roundings per level)
        # times the projection, a dot product over the band's width: two evaluations differ
        # by twice gamma_{width + 16} of the absolute terms, |raw| @ |projection|.
        u = np.finfo(np.float64).eps / 2
        k = band.values1.shape[1] + 16
        bound = 2.0 * k * u / (1.0 - k * u) * (np.abs(raw) @ np.abs(projection))
        assert np.all(np.abs(raw @ projection - result.B1_unique) <= bound)


class TestPolynomialInteractionStoredFactor:
    """Margins flow through the parents' stored orthonormalization factors."""

    @staticmethod
    def _heaped(n, seed):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0.0, 100.0, n)
        w = np.exp(-x / 15.0) + 0.02 * rng.uniform(0.5, 1.0, n)
        return x, w

    def test_polynomial_categorical_uses_parent_factor(self):
        x, w = self._heaped(600, 3)
        rng = np.random.default_rng(4)
        x_cat = rng.choice(["A", "B", "C"], 600)

        poly_spec = Polynomial(powers=[1, 3])
        cat_spec = Categorical(base="first")
        poly_spec.build(x, sample_weight=w)
        cat_spec.build(x_cat)

        pc = PolynomialCategorical("poly", "cat")
        groups = pc.build(x, x_cat, {"poly": poly_spec, "cat": cat_spec}, sample_weight=w)

        # One group per non-base level, sized by the stated powers.
        assert len(groups) == 2
        assert all(g.n_cols == 2 for g in groups)

        # Level block == (masked) parent margin, and that margin is the
        # exposure-orthonormalized one, not the raw Legendre seed.
        P_parent = poly_spec.transform(x)
        total = float(w.sum())
        G = (P_parent * w[:, None]).T @ P_parent / total
        np.testing.assert_allclose(G, np.eye(2), atol=1e-10)

        for g, level in zip(groups, ["B", "C"], strict=True):
            indicator = (x_cat == level).astype(np.float64)
            np.testing.assert_allclose(g.columns, P_parent * indicator[:, None], atol=1e-12)

        # transform/score go through the same stored factor.
        np.testing.assert_allclose(
            pc.transform(x, x_cat),
            np.hstack(
                [P_parent * (x_cat == lev).astype(np.float64)[:, None] for lev in ["B", "C"]]
            ),
            atol=1e-12,
        )

    def test_polynomial_categorical_requires_built_parent(self):
        poly_spec = Polynomial(degree=2)
        cat_spec = Categorical(base="first")
        cat_spec.build(np.array(["A", "B"] * 20))
        pc = PolynomialCategorical("poly", "cat")
        with pytest.raises(ValueError, match="must be built"):
            pc.build(
                np.linspace(0, 10, 40),
                np.array(["A", "B"] * 20),
                {"poly": poly_spec, "cat": cat_spec},
            )

    def test_polynomial_interaction_uses_parent_factors(self):
        x1, w = self._heaped(500, 7)
        rng = np.random.default_rng(8)
        x2 = rng.uniform(0.0, 50.0, 500)

        p1 = Polynomial(powers=[1, 2])
        p2 = Polynomial(powers=[1, 3])
        p1.build(x1, sample_weight=w)
        p2.build(x2, sample_weight=w)

        pi = PolynomialInteraction("a", "b")
        info = pi.build(x1, x2, {"a": p1, "b": p2}, sample_weight=w)
        assert info.n_cols == 4

        P1 = p1.transform(x1)
        P2 = p2.transform(x2)
        expected = np.column_stack([P1[:, j] * P2[:, k] for j in range(2) for k in range(2)])
        np.testing.assert_allclose(info.columns, expected, atol=1e-12)

        # The margins are the exposure-orthonormalized components.
        total = float(w.sum())
        np.testing.assert_allclose((P1 * w[:, None]).T @ P1 / total, np.eye(2), atol=1e-10)

        # score matches the cross design contraction.
        beta = np.array([0.2, -0.1, 0.05, 0.01])
        np.testing.assert_allclose(pi.score(x1, x2, beta), expected @ beta, atol=1e-12)

    def test_polynomial_interaction_requires_built_parents(self):
        p1 = Polynomial(degree=2)
        p2 = Polynomial(degree=2)
        p1.build(np.linspace(0, 10, 30))
        pi = PolynomialInteraction("a", "b")
        with pytest.raises(ValueError, match="must be built"):
            pi.build(np.linspace(0, 10, 30), np.linspace(0, 5, 30), {"a": p1, "b": p2})

    def test_polynomial_categorical_isolated_from_parent_mutation(self):
        # The margins-match claim rests on the deep copy: mutating the
        # original parent spec after build must not move the interaction.
        x, w = self._heaped(300, 12)
        rng = np.random.default_rng(13)
        x_cat = rng.choice(["A", "B"], 300)

        poly_spec = Polynomial(degree=2)
        cat_spec = Categorical(base="first")
        poly_spec.build(x, sample_weight=w)
        cat_spec.build(x_cat)

        pc = PolynomialCategorical("poly", "cat")
        pc.build(x, x_cat, {"poly": poly_spec, "cat": cat_spec}, sample_weight=w)
        snapshot = pc.transform(x, x_cat)

        poly_spec._R = poly_spec._R * 2.0
        np.testing.assert_allclose(pc.transform(x, x_cat), snapshot, atol=1e-14)

    def test_polynomial_interaction_isolated_from_parent_mutation(self):
        x1, w = self._heaped(300, 14)
        rng = np.random.default_rng(15)
        x2 = rng.uniform(0.0, 50.0, 300)

        p1 = Polynomial(degree=2)
        p2 = Polynomial(degree=2)
        p1.build(x1, sample_weight=w)
        p2.build(x2, sample_weight=w)

        pi = PolynomialInteraction("a", "b")
        pi.build(x1, x2, {"a": p1, "b": p2}, sample_weight=w)
        snapshot = pi.transform(x1, x2)

        p1._R = p1._R * 2.0
        p2._R = p2._R * -1.0
        np.testing.assert_allclose(pi.transform(x1, x2), snapshot, atol=1e-14)


# ── Row-wise Kronecker kernel and pooled interaction builds ─────────
def test_row_kron_kernel_stores_the_column_products_bit_for_bit():
    """The compiled row Kronecker stores SciPy's column-product entries, bit for bit.

    The fixtures carry stored zeros and products that underflow to zero, which
    SciPy drops, and a non-finite factor, which takes the column loop.
    """
    import scipy.sparse as sp

    from superglm.features.interaction import _row_kron, _row_kron_columns

    rng = np.random.default_rng(7)

    def values(m):
        return rng.normal(size=m) * 10.0 ** rng.integers(-200, 200, m)

    for trial in range(12):
        k1, k2 = 1 + trial % 6, 2 + trial % 5
        A = sp.random(300, k1, density=0.5, format="csr", random_state=trial, data_rvs=values)
        B = sp.random(300, k2, density=0.7, format="csr", random_state=99 + trial, data_rvs=values)
        if trial % 3 == 0:
            A.data[::4] = 0.0
        if trial == 11:
            B.data[0] = np.nan
        new, old = _row_kron(A, B), _row_kron_columns(A, B)
        old.sort_indices()
        assert new.shape == old.shape
        assert np.array_equal(new.indptr, old.indptr)
        assert np.array_equal(new.indices, old.indices)
        assert new.data.tobytes() == old.data.tobytes()


def test_interactions_build_on_the_pool_and_match_the_serial_design(interaction_data):
    """Interaction terms build on worker threads; the design is the serial one, bit for bit."""
    import threading

    import superglm.dm_builder as builder
    from superglm._parallel import parallel_config

    X, y, w = interaction_data
    threads: set[str] = set()
    original = builder._process_info

    def recorded(*args, **kwargs):
        threads.add(threading.current_thread().name)
        return original(*args, **kwargs)

    designs = {}
    for workers in (1, 3):
        threads.clear()
        model = SuperGLM(
            family="poisson",
            features={
                "age": Spline(n_knots=6),
                "bm": Spline(n_knots=5),
                "region": Categorical(),
                "type": Categorical(),
            },
            interactions=[("age", "bm"), ("age", "region"), ("region", "type")],
        )
        with parallel_config(n_jobs=workers), pytest.MonkeyPatch.context() as patch:
            patch.setattr(builder, "_process_info", recorded)
            model.fit(X, y, sample_weight=w)
        assert any(name.startswith("superglm-map") for name in threads) == (workers > 1)
        probe = np.random.default_rng(0).normal(size=model._dm.p)
        designs[workers] = (
            [g.name for g in model._groups],
            model._dm.matvec(probe).tobytes(),
            np.asarray(model.result.beta).tobytes(),
        )
    assert designs[3] == designs[1]


def test_a_tensor_build_is_priced_by_its_margins(interaction_data, monkeypatch):
    """The pool is sized by each interaction's width: a tensor of a and b columns can hold a b
    entries a row, so its builds are charged at least 32 a b bytes a row."""
    import superglm._predictor_compiler as compiler

    X, y, w = interaction_data
    charged = []
    pooled = compiler.pooled_map

    def recorded(fn, items, item_bytes):
        charged.append(item_bytes)
        return pooled(fn, items, item_bytes)

    monkeypatch.setattr(compiler, "pooled_map", recorded)
    model = SuperGLM(
        family="poisson",
        features={"age": Spline(n_knots=9), "bm": Spline(n_knots=9)},
        interactions=[("age", "bm")],
    )
    model.fit(X, y, sample_weight=w)
    widths = {
        name: sum(g.end - g.start for g in model._groups if g.feature_name == name)
        for name in ("age", "bm")
    }
    assert charged and charged[0] >= 32 * widths["age"] * widths["bm"] * len(y)


def test_a_tensor_knot_override_is_priced_by_its_own_margins(interaction_data, monkeypatch):
    """A TensorInteraction(n_knots=...) builds its margins at the override, which can be wider
    than the main effects: the charge covers the built margins, not the parents' widths."""
    import superglm._predictor_compiler as compiler
    from superglm.features.interaction import TensorInteraction

    X, y, w = interaction_data
    charged = []
    pooled = compiler.pooled_map

    def recorded(fn, items, item_bytes):
        charged.append(item_bytes)
        return pooled(fn, items, item_bytes)

    monkeypatch.setattr(compiler, "pooled_map", recorded)
    model = SuperGLM(family="poisson", features={"age": Spline(n_knots=5), "bm": Spline(n_knots=5)})
    model._add_interaction("age", "bm", n_knots=(15, 15))
    model.fit(X, y, sample_weight=w)
    built = model._interaction_specs["age:bm"]
    assert isinstance(built, TensorInteraction)
    assert charged and charged[0] >= 32 * built._p1 * built._p2 * len(y)


def test_a_failed_design_assembly_releases_the_pool(interaction_data, monkeypatch):
    """A raise while the design is assembled from pooled builds closes the pool's generator: with
    the traceback still alive, no pooled BLAS section is left open and no pool thread survives.
    Two interactions put the builds on the thread pool, not the serial branch."""
    import threading

    import superglm._blas_threads as blas
    import superglm._predictor_compiler as builder
    from superglm._parallel import parallel_config

    X, y, w = interaction_data
    real = builder._priced_group_dimension

    def fail_inside_the_pool(*args, **kwargs):
        if blas._pooled_sections > 0:
            raise RuntimeError("assembly failed")
        return real(*args, **kwargs)

    monkeypatch.setattr(builder, "_priced_group_dimension", fail_inside_the_pool)
    model = SuperGLM(
        family="poisson",
        features={"age": Spline(n_knots=5), "bm": Spline(n_knots=5), "density": Spline(n_knots=5)},
        interactions=[("age", "bm"), ("age", "density")],
    )
    with parallel_config(n_jobs=2), pytest.raises(RuntimeError, match="assembly failed") as excinfo:
        model.fit(X, y, sample_weight=w)
    assert excinfo.traceback  # the failed frames are still referenced
    assert blas._pooled_sections == 0
    assert not [t for t in threading.enumerate() if t.name.startswith("superglm-map")]
