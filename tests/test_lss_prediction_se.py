"""Exact link-scale prediction standard errors, and the prediction design streamed in row blocks.

The reference is dense and goes through the prediction route itself: coefficient ``j``'s design
column is ``predict_eta_at(e_j) - predict_eta_at(0)`` and a row's variance is ``x' V x`` on the
dense matrix, so nothing here shares code with the design builder under test.
"""

from __future__ import annotations

import datetime
import threading
import warnings
from functools import cache

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import BSpline
from scipy.special import ndtri

import superglm as sg
from superglm import NonEstimablePredictionWarning, SuperLSS
from superglm._frame import as_eager_frame
from superglm.diagnostics.convergence import ConvergenceWarning
from superglm.distributional import GaussianLS, Predictor
from superglm.distributional import posterior as posterior_module
from superglm.distributional import prediction_design as design_module
from superglm.distributional import terms as terms_module
from superglm.distributional.posterior import (
    link_standard_errors,
    posterior_covariance,
    posterior_draws,
    posterior_parameters,
    simultaneous_critical_value,
)
from superglm.distributional.prediction_design import (
    DesignRows,
    build_joint_prediction_design,
    map_design_blocks,
)
from superglm.distributional.solver import chunks
from superglm.distributional.terms import summary_table
from superglm.features import (
    Categorical,
    FactorSmooth,
    Numeric,
    OrderedCategorical,
    PSpline,
    Spline,
    SplineCategorical,
    _basis_kernels,
    factor_smooth,
)
from superglm.features._spline_cardinal import eval_cardinal_dense
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    NumericInteraction,
    PolynomialCategorical,
    PolynomialInteraction,
    TensorInteraction,
)
from superglm.features.piecewise import Piecewise
from superglm.features.polynomial import Polynomial
from superglm.features.random_effect import RandomEffect
from superglm.features.spline import CubicRegressionSpline
from superglm.solvers._structured.arrow import Arrow, ArrowInverse, kept
from superglm.stats.wood_pvalue import term_test_basis, wood_test_smooth
from tests._prediction_reference import errors_of
from tests.bound_predictor_fixtures import model_from_templates

U = np.finfo(np.float64).eps / 2
LEVELS = ["L1", "L2", "L3", "L4", "L5"]


def _frame(n: int, seed: int, *, wide: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Covariates on [-1, 1]; ``wide`` reaches twice as far, past every fitted knot."""
    rng = np.random.default_rng(seed)
    reach = 2.0 if wide else 1.0
    frame = pd.DataFrame(
        {
            "x": rng.uniform(-reach, reach, n),
            "z": rng.normal(size=n) * reach,
            "p": rng.uniform(-reach, reach, n),
            "q": rng.normal(size=n),
            "g": rng.choice(["a", "b", "c"], n),
            "h": rng.choice(["u", "v"], n),
            "band": rng.choice(LEVELS, n),
            "r": rng.choice([f"r{i}" for i in range(9)], n),
        }
    )
    mean = 0.5 * np.sin(2 * frame.x) + 0.3 * frame.z + 0.2 * (frame.g == "a") + 0.1 * frame.p**2
    return frame, (mean + np.exp(-1 + 0.3 * frame.x) * rng.standard_normal(n)).to_numpy()


def _grouped(**groups: str) -> sg.LevelGrouping:
    """Return a ``LevelGrouping`` for ``r0`` to ``r8`` with each group given by its digits."""
    members = {name: [f"r{digit}" for digit in digits] for name, digits in groups.items()}
    return sg.collapse_levels([f"r{digit}" for digit in range(9)], groups=members)


def _terms() -> dict[str, tuple[dict, dict]]:
    """One location predictor per term type that streams from ``transform``, then the ones that do not."""
    return {
        "spline cat re tensor": (
            {
                "x": Spline("cr", k=6),
                "g": Categorical(base="a"),
                "r": RandomEffect(),
                "z": Spline("cr", k=5),
            },
            {"x:z": TensorInteraction("x", "z", n_knots=(4, 4))},
        ),
        "polynomial": (
            {"p": Polynomial(powers=[1, 2, 3]), "g": Categorical(base="a")},
            {"p:g": PolynomialCategorical("p", "g")},
        ),
        "polynomial product": (
            {"p": Polynomial(powers=[1, 2, 3]), "q": Polynomial(powers=[1, 2])},
            {"p:q": PolynomialInteraction("p", "q")},
        ),
        "spline by level": (
            {"x": Spline("cr", k=6), "g": Categorical(base="a")},
            {"x:g": SplineCategorical("x", "g")},
        ),
        "numeric products": (
            {"z": Numeric(), "q": Numeric(), "g": Categorical(base="a")},
            {"z:g": NumericCategorical("z", "g"), "z:q": NumericInteraction("z", "q")},
        ),
        "level pairs": (
            {"g": Categorical(base="a"), "h": Categorical(base="u")},
            {"g:h": CategoricalInteraction("g", "h")},
        ),
        "ordered polynomial": (
            {"band": OrderedCategorical(order=LEVELS, basis=Polynomial(powers=[1, 2]))},
            {},
        ),
        "ordered spline": (
            {"band": OrderedCategorical(order=LEVELS, basis=Spline("cr", k=4))},
            {},
        ),
        "piecewise": (
            {
                "x": Piecewise([-0.5, 0.0, 0.5], base=0.0, lower=-1.0, upper=1.0),
                "g": Categorical(base="a"),
            },
            {},
        ),
        "sz": (
            {"x": Spline("cr", k=6)},
            {"x:g:sz": FactorSmooth("x", group="g", basis="sz", k=5)},
        ),
        "fs": (
            {"x": Spline("cr", k=6)},
            {"x:g:fs": FactorSmooth("x", group="g", basis="fs", k=5)},
        ),
        "grouped levels": (
            {
                "x": Spline("cr", k=6),
                "g": Categorical(base="a"),
                "r": Categorical(grouping=_grouped(low="012", mid="34"), base="low", unseen="mid"),
            },
            {},
        ),
    }


@cache
def _fit(case: str, *, discrete: bool, spread: float = 0.0) -> SuperLSS:
    """The fit of ``case``, made once per process and shared; ``spread`` sets the levels of ``r`` apart.

    Every caller only predicts from it (standard errors, draws, blocks, work
    counts of the prediction path); none edits, refits or repairs it, so a
    shared fit is the fresh one each test would have made.
    """
    features, interactions = _terms()[case]
    frame, y = _frame(500, 1)
    y = y + spread * frame["r"].str[1:].astype(int).to_numpy()
    model = model_from_templates(
        family=GaussianLS(),
        predictors=(
            Predictor("location", features, interaction_specs=interactions),
            Predictor("scale", {"x": Spline("cr", k=5)}),
        ),
        discrete=discrete,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit_reml(frame, y)


def _dense(model: SuperLSS, frame: pd.DataFrame, matrix=None):
    """Dense designs, ``x' V x`` and ``|x|' |V| |x|`` per predictor, from unit coefficient vectors."""
    inner = model._require_fitted()
    coefficients = np.asarray(inner.prediction_coefficients)
    covariance = np.asarray(model.covariance_ if matrix is None else matrix)
    base = inner.predict_eta_at(np.zeros_like(coefficients), frame)
    designs, variance, scale = [], [], []
    for index, state in enumerate(inner.layout.predictors):
        block = state.coefficient_slice
        columns = [
            inner.predict_eta_at(np.eye(len(coefficients))[j], frame)[:, index] - base[:, index]
            for j in range(block.start, block.stop)
        ]
        x, v = np.stack(columns, axis=1), covariance[block, block]
        designs.append(x)
        variance.append(np.einsum("ij,jk,ik->i", x, v, x))
        scale.append(np.einsum("ij,jk,ik->i", np.abs(x), np.abs(v), np.abs(x)))
    return designs, np.stack(variance, axis=1), np.stack(scale, axis=1)


def _assert_se_equals_dense(se: pd.DataFrame, variance, scale, width: int) -> None:
    """Two orders of one quadratic form, each within gamma_(p+2) of ``|x|'|V||x|`` (Higham 2002, 3.1)."""
    assert np.all(np.abs(se.to_numpy() ** 2 - variance) <= 4 * (width + 4) * U * scale)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("case", list(_terms()))
def test_every_term_type_streams_the_dense_design_and_exact_se(case, discrete):
    model = _fit(case, discrete=discrete)
    frame, _ = _frame(120, 2, wide=True)
    designs, variance, scale = _dense(model, frame)
    fitted = model._require_fitted()
    built = build_joint_prediction_design(frame, fitted.compiled_predictors, fitted.layout)
    for state, dense in zip(fitted.layout.predictors, designs, strict=True):
        tolerance = 64 * U * max(1.0, float(np.abs(dense).max()))
        np.testing.assert_allclose(built.local[state.name], dense, rtol=0.0, atol=tolerance)
    link, se = model.predict_link(frame, se_fit=True)
    pd.testing.assert_frame_equal(link, model.predict_link(frame))
    assert list(se.columns) == list(link.columns) and se.index.equals(frame.index)
    _assert_se_equals_dense(se, variance, scale, max(d.shape[1] for d in designs))


def _response(name: str, rng, x):
    n = len(x)
    if name == "GaussianLS":
        return 1.0 + 0.3 * x + rng.normal(0.0, 0.5, n)
    if name == "TwoPieceNormalLSS":
        sign = np.where(rng.uniform(size=n) < 0.6, -1.0, 2.0)
        return 1.0 + 0.3 * x + sign * np.abs(rng.normal(0.0, 0.5, n))
    if name == "NegativeBinomialLS":
        return rng.negative_binomial(1.5, 1.5 / (1.5 + np.exp(0.3 * x))).astype(float)
    if name == "TweedieLSS":
        counts = rng.poisson(np.exp(0.3 * x + 0.5) * 0.5)
        return np.array([rng.gamma(2.0, 1.0, count).sum() for count in counts])
    if name == "GeneralizedParetoLSS":
        return rng.pareto(4.0, n) * np.exp(0.09 * x) + 1e-3
    return rng.gamma(3.0, np.exp(0.15 * x + 1.0) / 3.0)


@pytest.mark.parametrize(
    "name",
    [
        "GaussianLS", "GammaLS", "LogNormalLS", "NegativeBinomialLS", "TweedieLSS",
        "GeneralizedGammaLSS", "GeneralizedParetoLSS", "TwoPieceNormalLSS", "TwoPieceLogNormalLSS",
    ],
)  # fmt: skip
def test_link_se_matches_the_dense_form_for_every_family_with_offsets(name):
    rng = np.random.default_rng(11)
    frame, _ = _frame(400, 3)
    y = _response(name, rng, frame["x"].to_numpy())
    family = getattr(sg, name)()
    helpers = ["mu", "phi", "p"] if name == "TweedieLSS" else [p.name for p in family.parameters]
    terms = (sg.s("x", kind="cr", k=6), sg.s("z", kind="cr", k=5), sg.cat("g"), sg.ti("x", "z"))
    declarations = [getattr(family, helpers[0])(*terms)]
    declarations += [getattr(family, helper)(sg.s("x", kind="cr", k=4)) for helper in helpers[1:2]]
    declarations += [getattr(family, helper)() for helper in helpers[2:]]
    model = SuperLSS(family, *declarations, discrete=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y)
    test, _ = _frame(60, 4, wide=True)
    offsets = {model.parameter_names_[0]: np.linspace(-0.1, 0.1, len(test))}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        link, se = model.predict_link(test, offsets=offsets, se_fit=True)
        plain, plain_se = model.predict_link(test, se_fit=True)
    designs, variance, scale = _dense(model, test)
    _assert_se_equals_dense(se, variance, scale, max(d.shape[1] for d in designs))
    first = model.parameter_names_[0]
    np.testing.assert_array_equal(se.to_numpy(), plain_se.to_numpy())
    np.testing.assert_allclose(link[first] - plain[first], offsets[first], atol=1e-12)


def test_blocks_stitch_to_the_whole_frame_design():
    model = _fit("spline cat re tensor", discrete=True)
    frame, _ = _frame(50, 5, wide=True)
    fitted = model._require_fitted()
    whole = build_joint_prediction_design(frame, fitted.compiled_predictors, fitted.layout)
    blocks = map_design_blocks(
        frame,
        fitted.compiled_predictors,
        fitted.layout,
        lambda rows, local: (rows, local),
        block_rows=7,
    )
    for rows, local in blocks:
        for name, matrix in local.items():
            tolerance = 64 * U * max(1.0, float(np.abs(whole.local[name]).max()))
            np.testing.assert_allclose(matrix, whole.local[name][rows], rtol=0.0, atol=tolerance)
    assert [(r.start, r.stop) for r, _ in blocks] == [
        (lo, min(lo + 7, 50)) for lo in range(0, 50, 7)
    ]
    ((rows, _),) = map_design_blocks(
        frame,
        fitted.compiled_predictors,
        fitted.layout,
        lambda rows, local: (rows, local),
        start=20,
        stop=31,
        block_rows=64,
    )
    assert (rows.start, rows.stop) == (20, 31)


def test_a_frame_is_priced_in_blocks_and_each_term_is_read_once_per_block(monkeypatch):
    """Work counts: no matrix with a row per observation, no column rebuilt per coefficient.

    Mutation check: with ``_TRANSFORM_TERMS`` emptied every main effect is read one column at a time
    through ``score``, so ``column`` is no longer 0 and the assertion fails.
    """
    model = _fit("spline cat re tensor", discrete=True)
    fitted = model._require_fitted()
    frame, _ = _frame(1000, 6)
    calls = {"transform": 0, "column": 0, "rows": []}
    monkeypatch.setattr(design_module, "DESIGN_BLOCK_ROWS", 256)
    for attribute, key in (("_term_rows", "transform"), ("_feature_design", "column")):
        original = getattr(design_module, attribute)

        def counted(*args, _original=original, _key=key, **kwargs):
            calls[_key] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(design_module, attribute, counted)
    original_rows = design_module._predictor_rows

    def sized(predictor, state, columns, labels, folded, rows):
        calls["rows"].append(rows.stop - rows.start)
        return original_rows(predictor, state, columns, labels, folded, rows)

    monkeypatch.setattr(design_module, "_predictor_rows", sized)
    link_standard_errors(fitted, frame)
    n_terms = sum(
        len(p.compiled.feature_order) + len(p.compiled.interaction_order)
        for p in fitted.compiled_predictors
    )
    assert max(calls["rows"]) == 256 and sum(calls["rows"]) == 2 * len(frame)
    coded = len(design_module.label_columns(as_eager_frame(frame), fitted.compiled_predictors))
    assert coded == 2  # the categorical `g` and the random effect `r` are read from codes
    assert (calls["transform"], calls["column"]) == (4 * (n_terms - coded), 0)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize(
    "case", ["spline cat re tensor", "spline by level", "level pairs", "sz", "grouped levels"]
)
def test_levels_read_by_code_give_the_dense_answers(case, discrete, monkeypatch):
    """A term read by each row's level, not by its columns, beside every kind that shares a factor with it.

    Rows at a base level and, of a random effect, at levels it never saw; offsets. Kills, of a
    row's variance, a level's own, its product with the dense columns or with another term's
    level; a level read at another term's column; and an unseen level read as the last one.
    Unseen random-effect levels add between-level variance ``1 / lambda`` to standard errors
    and sample prior draws; categorical interactions are coded by cell (``-1`` at base levels).
    """
    model = _fit(case, discrete=discrete, spread=0.2)
    fitted = model._require_fitted()
    frame, _ = _frame(120, 2, wide=True)
    frame.loc[:9, "r"] = "unseen"
    offsets = {"location": np.linspace(-1.0, 1.0, len(frame))}
    draws = posterior_draws(fitted, 50, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        designs, variance, scale = _dense(model, frame)
        between = 1.0 / model.smoothing_parameters_.get("location:r#wiggle", np.inf)
        variance[:10, 0], scale[:10, 0] = variance[:10, 0] + between, scale[:10, 0] + between
        monkeypatch.setattr(design_module, "CODED_LEVELS", 1)
        monkeypatch.setattr(design_module, "DESIGN_BLOCK_ROWS", 50)
        local = map_design_blocks(
            frame, fitted.compiled_predictors, fitted.layout, lambda rows, local: local
        )
        _, se = model.predict_link(frame, se_fit=True)
        # blocks with a row that has no level and without one
        parts = posterior_parameters(fitted, frame, draws, offsets=offsets, chunk_rows=50)
        drawn = np.concatenate([block for _, block in parts], axis=1)
    compiled = fitted.compiled_predictors[0].compiled
    coded = sum(
        type(spec) in (Categorical, RandomEffect, CategoricalInteraction)
        for spec in (*compiled.specs.values(), *compiled.interaction_specs.values())
    )
    for block in local:
        assert len(block["location"].levels) == coded
    for state, dense in zip(fitted.layout.predictors, designs, strict=True):
        built = np.concatenate([np.asarray(block[state.name]) for block in local])
        tolerance = 64 * U * max(1.0, float(np.abs(dense).max()))
        np.testing.assert_allclose(built, dense, rtol=0.0, atol=tolerance)
    _assert_se_equals_dense(se, variance, scale, max(d.shape[1] for d in designs))
    location = draws.coefficients[:, fitted.layout.predictors[0].coefficient_slice] @ designs[0].T
    known = slice(10 if between else 0, None)
    expected = (location + offsets["location"])[:, known]
    np.testing.assert_allclose(drawn[:, known, 0], expected, atol=1e-11)


@pytest.mark.parametrize("case", [case for case, (_, pairs) in _terms().items() if pairs])
def test_a_summary_reads_the_training_rows_once_and_a_block_at_a_time(case, monkeypatch):
    """Interaction summary tests match Wood's test on the full design while streaming rows once.

    Categorical cells and numeric-by-level slopes use the block Wald test without reading rows;
    smooth interactions build only their own columns and reuse cached QR factors across calls.
    If this fails, SuperLSS summaries either report wrong interaction tests, build unnecessary
    columns, materialise the full training matrix, or re-read rows on repeated calls.
    """
    model = _fit(case, discrete=True)
    fitted, (frame, _) = model._require_fitted(), _frame(500, 1)
    whole = _dense(model, frame)[0][0]
    frame = as_eager_frame(frame)
    laid, original = [], design_module._interaction_rows
    monkeypatch.setattr(terms_module, "DESIGN_BLOCK_ROWS", 128)
    monkeypatch.setattr(terms_module, "_reference_value", None)

    def lay(predictor, name, left, right):
        laid.append((name, len(left)))
        return original(predictor, name, left, right)

    # Guard against full-design builds: calling _predictor_rows would raise TypeError.
    monkeypatch.setattr(design_module, "_predictor_rows", None)
    monkeypatch.setattr(design_module, "_interaction_rows", lay)
    first, second = summary_table(fitted, frame), summary_table(fitted, frame)
    pd.testing.assert_frame_equal(first, second)
    table = first.set_index(["parameter", "term"])
    compiled, inference = fitted.compiled_predictors[0].compiled, fitted.inference
    by_level = (CategoricalInteraction, NumericCategorical)
    read = [n for n, spec in compiled.interaction_specs.items() if not isinstance(spec, by_level)]
    assert sorted(laid) == sorted((name, rows) for rows in (128, 128, 128, 116) for name in read)
    monkeypatch.setattr(terms_module, "_KEPT_FACTOR_SIZE", 0)
    other = as_eager_frame(_frame(500, 1)[0])
    pd.testing.assert_frame_equal(first, summary_table(fitted, other))
    assert not other._row_factors

    influence, covariance = np.asarray(inference.influence), np.asarray(inference.covariance)
    for group, matrix in zip(compiled.groups, compiled.design.group_matrices, strict=True):
        if group.feature_name not in compiled.interaction_specs:
            continue
        at = fitted.layout.term_slices[f"location:{group.name}"]
        edf = 2.0 * np.trace(influence[at, at]) - np.trace(influence[at, :] @ influence[:, at])
        whole_rank = isinstance(compiled.interaction_specs[group.feature_name], by_level)
        statistic, p_value, _ = wood_test_smooth(
            np.asarray(fitted.coefficients)[at],
            whole[:, at],
            covariance[at, at],
            round(edf) if whole_rank else edf,
            term_basis=term_test_basis(group, matrix),
        )
        row = table.loc["location", group.name]
        np.testing.assert_allclose(row["statistic"], statistic, rtol=1e-9)
        np.testing.assert_allclose(row["p_value"], p_value, rtol=1e-8)


def test_a_summary_read_on_no_rows_answers():
    """Summarising a model on a zero-row ``X_train`` would error on a smooth interaction or drop a categorical interaction's block test.

    A smooth interaction reports statistic 0 and p-value 1 on empty rows, while a categorical cell
    interaction needs no rows and keeps the same statistic as with the training frame.
    """
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"g": rng.choice(list("ABC"), 600), "h": rng.choice(["u", "v"], 600)})
    X = X.assign(r=rng.choice(["s", "t"], 600), x=rng.uniform(0.0, 1.0, 600))
    family = sg.GammaLS()
    g, h = sg.cat("g"), sg.cat("h")
    curves = sg.interaction(FactorSmooth("x", group="r", basis="fs", k=5))
    model = SuperLSS(family, family.mean(g, h, sg.interaction(g, h), curves), family.scale())
    model.fit_reml(X, rng.gamma(3.0, 1.0, 600))
    read, empty = (model.summary(X_train=rows).set_index("term") for rows in (X, X.iloc[:0]))
    assert empty.loc["x:r:fs", "statistic"] == 0 and empty.loc["x:r:fs", "p_value"] == 1
    assert empty.loc["g:h", "statistic"] == read.loc["g:h", "statistic"] > 0


@pytest.mark.pins_behaviour
def test_a_main_effects_statistic_is_read_on_its_whole_grid():
    """Main-effect summary tests match Wood's test over the full 200-point grid and declared points.

    If this fails, a continuous main effect's summary statistic or p-value is evaluated on
    the wrong grid or misses declared jump points.
    """
    rng = np.random.default_rng(3)
    age, bonus = rng.integers(18, 80, 3000).astype(float), rng.normal(size=3000)
    X = pd.DataFrame({"age": age, "bonus": bonus})
    y = rng.gamma(4.0, np.exp(0.3 * (age < 25) + 0.2 * np.sin(age / 9)) / 4.0)
    family = sg.GammaLS()
    mean = family.mean(sg.s("age", k=8).jump(at=25), sg.s("bonus", k=6))
    model = SuperLSS(family, mean, family.scale(sg.s("bonus", k=6))).fit_reml(X, y)
    fitted, inference = model._require_fitted(), model._require_fitted().inference
    influence, covariance = np.asarray(inference.influence), np.asarray(inference.covariance)
    table = summary_table(fitted, X).set_index(["parameter", "term"])
    points = {"age": [np.nextafter(25.0, -np.inf), 25.0], "bonus": []}
    read = [
        (index, state, group, matrix)
        for index, (built, state) in enumerate(
            zip(fitted.compiled_predictors, fitted.layout.predictors, strict=True)
        )
        for group, matrix in zip(
            built.compiled.groups, built.compiled.design.group_matrices, strict=True
        )
        if group.name in points  # Exclude the jump's separate parametric group.
    ]
    assert len(read) == 3
    for index, state, group, matrix in read:
        column = X[group.name]
        grid = np.union1d(np.linspace(column.min(), column.max(), 200), points[group.name])
        rows = X.iloc[np.zeros(len(grid), dtype=int)].assign(**{group.name: grid})
        at = fitted.layout.term_slices[f"{state.name}:{group.name}"]
        start = state.coefficient_slice.start
        statistic, p_value, _ = wood_test_smooth(
            np.asarray(fitted.coefficients)[at],
            _dense(model, rows)[0][index][:, at.start - start : at.stop - start],
            covariance[at, at],
            2.0 * np.trace(influence[at, at]) - np.trace(influence[at, :] @ influence[:, at]),
            term_basis=term_test_basis(group, matrix),
        )
        row = table.loc[state.name, group.name]
        np.testing.assert_allclose(row["statistic"], statistic, rtol=1e-9)
        np.testing.assert_allclose(row["p_value"], p_value, rtol=1e-8)


def test_a_large_effects_rows_are_never_written_out(monkeypatch):
    """Work counts: no design as wide as the levels, and no array of levels by levels.

    The answers at each level are its coefficient's own. Kills a block that holds a column a
    level, a reader that asks the rows for their matrix and a band that forms the levels' block.
    """
    count = 90
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"x": rng.uniform(size=3000), "g": rng.integers(count, size=3000)})
    frame["g"] = [f"g{level:02d}" for level in frame["g"]]
    effects = rng.normal(size=count)
    y = effects[frame["g"].str[1:].astype(int)] + np.sin(3 * frame["x"]) + rng.normal(size=3000)
    family = sg.GaussianLS()
    model = SuperLSS(
        family, family.location(sg.s("x", k=6), sg.re("g")), family.scale(), discrete=True
    )
    monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", count)
    model.fit_reml(frame, y.to_numpy())
    fitted = model._require_fitted()
    covariance = kept(fitted.inference, "covariance")
    assert isinstance(covariance, ArrowInverse)
    expected = np.sqrt(covariance.diagonal()[covariance.levels])
    formed, widths, original = Arrow.conversions, [], design_module._predictor_rows

    def sized(*args):
        rows = original(*args)
        widths.append(rows.dense.shape[1])
        return rows

    def refused(rows, dtype=None, copy=None):
        raise AssertionError("rows of a large effect were written out")

    monkeypatch.setattr(design_module, "_predictor_rows", sized)
    monkeypatch.setattr(DesignRows, "__array__", refused)
    model.predict_link(frame, se_fit=True)
    for quantity in ("mean", ("quantile", 0.9)):
        model.posterior_bounds(frame, quantity, n_draws=20)
    model.posterior_predictive(frame, 20, reduce="sum")
    model.portfolio(frame, n_draws=20)
    term = model.term_inference("location", "g", n_sim=200)
    assert widths and max(widths) < 10
    assert Arrow.conversions == formed
    np.testing.assert_allclose(term.se, expected, rtol=1e-12)
    np.testing.assert_array_equal(
        term.effect, np.asarray(fitted.prediction_coefficients)[covariance.levels]
    )


def test_a_band_over_levels_is_the_one_their_columns_give(monkeypatch):
    """Kills a band that reads the first points of the grid alone."""
    monkeypatch.setattr(posterior_module, "_GRID_POINTS", 2)
    rng = np.random.default_rng(2)
    draws, beta = rng.normal(size=(40, 6)), rng.normal(size=6)
    levels = np.array([3, 5, 2, -1, 4])
    rows = DesignRows(rng.normal(size=(5, 2)), np.arange(2), (levels,), 6)
    errors = np.array([9.0, 9.0, 9.0, 9.0, 1.0])
    (coded, dense) = (
        simultaneous_critical_value(grid, slice(0, 6), draws, beta, errors)
        for grid in (rows, np.asarray(rows))
    )
    deviation = np.abs((draws - beta) @ np.asarray(rows).T) / errors
    expected = np.quantile(deviation.max(axis=1), 0.95)
    assert coded == pytest.approx(expected, rel=1e-12)
    assert dense == pytest.approx(expected, rel=1e-12)


def test_terms_read_only_by_score_still_give_the_dense_se():
    """A level declared with no weight sits at the population curve, which is not ``transform @ beta``.

    Rows belonging to the weightless level ``d`` receive blank (``NaN``) standard errors.
    """
    from tests.test_factor_smooth_sz_thin_and_influence import (
        _superlss_with_a_declared_empty_sz_level,
    )

    model, frame, y, weight, lambdas = _superlss_with_a_declared_empty_sz_level()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame, y, sample_weight=weight, lambdas=lambdas)
    fitted = model._require_fitted()
    assert fitted.compiled_predictors[0].compiled.interaction_specs["x:g:sz"]._has_population_offset
    probe = pd.DataFrame({"x": np.linspace(-1.5, 1.5, 40), "g": np.tile(["a", "b", "c", "d"], 10)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        link, se = model.predict_link(probe, se_fit=True)
        change = model.predict_link(probe, reference=probe.iloc[[0]])
        _, variance, scale = _dense(model, probe)
    np.testing.assert_allclose(change, link - link.iloc[0], atol=1e-12)
    weightless = (probe["g"] == "d").to_numpy()
    assert se["location"].isna().to_numpy().tolist() == weightless.tolist()
    se, variance, scale = se[~weightless], variance[~weightless], scale[~weightless]
    _assert_se_equals_dense(se, variance, scale, len(model.coef_))
    assert np.all(se.to_numpy() > 0.0)


def _unseen_model() -> tuple[SuperLSS, pd.DataFrame]:
    frame, y = _frame(400, 7)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=(
            Predictor(
                "location", {"x": Spline("cr", k=5), "g": Categorical(base="a", unseen="base")}
            ),
            Predictor("scale", {}),
        ),
    )
    model.fit_reml(frame, y)
    test, _ = _frame(300, 8)
    test.loc[test.index[:40], "g"] = "zz"
    return model, test


@pytest.mark.parametrize(
    ("price", "said"),
    [
        (lambda m, f: m.predict_link(f, se_fit=True), "location: 'g' 'zz' (40 rows)"),
        (
            lambda m, f: m.posterior_bounds(f, ("parameter", "location"), n_draws=4),
            "location: 'g' 'zz' (40 rows)",
        ),
        (lambda m, f: m.posterior_predictive(f, n_draws=3), "location: 'g' 'zz' (40 rows)"),
    ],
    ids=["se", "bounds", "predictive"],
)
def test_unseen_levels_are_reported_once_with_the_frames_count(price, said, monkeypatch):
    """Each block would count only its own rows; the whole-frame prediction says it once."""
    model, test = _unseen_model()
    monkeypatch.setattr(design_module, "DESIGN_BLOCK_ROWS", 64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        price(model, test)
    assert len(caught) == 1 and said in str(caught[0].message)


def test_a_level_read_as_the_base_has_no_error_and_leaves_the_other_rows_alone():
    """With ``unseen="base"``, unseen levels predict at the base level with ``NaN`` SEs while known rows stay unchanged."""
    model, test = _unseen_model()
    base = test.copy()
    base.loc[base["g"] == "zz", "g"] = "a"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        link, se = model.predict_link(test, se_fit=True)
        base_link, base_se = model.predict_link(base, se_fit=True)
    np.testing.assert_array_equal(link.to_numpy(), base_link.to_numpy())
    base_se.loc[test["g"] == "zz", "location"] = np.nan
    np.testing.assert_array_equal(se.to_numpy(), base_se.to_numpy())


def test_the_streamed_draw_pushforward_equals_the_dense_one_and_its_sd_the_exact_se():
    model = _fit("spline cat re tensor", discrete=True)
    fitted = model._require_fitted()
    frame, _ = _frame(90, 9, wide=True)
    draws = posterior_draws(fitted, 4000, seed=3)
    designs, _, _ = _dense(model, frame)
    parts = [
        (rows, block) for rows, block in posterior_parameters(fitted, frame, draws, chunk_rows=35)
    ]
    streamed = np.concatenate([block for _, block in parts], axis=1)
    for index, (state, dense) in enumerate(zip(fitted.layout.predictors, designs, strict=True)):
        eta = draws.coefficients[:, state.coefficient_slice] @ dense.T
        theta = np.asarray(state.link.inverse(eta))
        np.testing.assert_allclose(streamed[:, :, index], theta, rtol=1e-11, atol=1e-12)
    se = link_standard_errors(fitted, frame)
    sd = np.std(
        draws.coefficients[:, fitted.layout.predictors[0].coefficient_slice] @ designs[0].T, axis=0
    )
    # 4,000 draws estimate a standard deviation to about 1.1%; five times that is the bound.
    np.testing.assert_allclose(sd, se[:, 0], rtol=0.06)


def test_the_corrected_covariance_gives_the_dense_form_and_never_less_variance():
    """Corrected covariance must match dense SEs across rows, differences, per-term contributions, and single-parameter mean intervals."""
    model = _fit("spline cat re tensor", discrete=True)
    fitted = model._require_fitted()
    frame, _ = _frame(60, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        corrected = posterior_covariance(fitted, kind="corrected")
        _, se_corrected = model.predict_link(frame, se_fit=True, covariance="corrected")
    designs, variance, scale = _dense(model, frame, matrix=corrected)
    _assert_se_equals_dense(se_corrected, variance, scale, corrected.shape[0])
    _, se = model.predict_link(frame, se_fit=True)
    assert np.all(se_corrected.to_numpy() >= se.to_numpy() * (1 - 64 * U))

    asked = {"reference": frame.iloc[[3]], "se_fit": True, "covariance": "corrected"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _, change = model.predict_link(frame, **asked)
        _, errors = model.term_contributions(frame, **asked)
        band = model.mean_interval(frame, covariance="corrected")
    location = fitted.layout.predictors[0].coefficient_slice
    T, V = designs[0] - designs[0][3], corrected[location, location]
    np.testing.assert_allclose(change["location"], errors_of(T, V), rtol=1e-6, atol=1e-9)
    own = np.zeros(T.shape[1], dtype=bool)
    own[fitted.layout.term_slices["location:g"]] = True
    np.testing.assert_allclose(errors["location", "g"], errors_of(T * own, V), rtol=1e-6, atol=1e-9)
    half = (band["mean_upper"] - band["mean_lower"]) / 2.0
    np.testing.assert_allclose(half, ndtri(0.975) * se_corrected["location"], rtol=1e-9)


def test_an_interval_is_at_the_level_and_the_offsets_asked_for():
    model, (frame, _) = _fit("spline cat re tensor", discrete=True), _frame(20, 10)
    own = {"location": np.linspace(-1.0, 1.0, 20)}
    error = model.predict_link(frame, se_fit=True)[1]["location"]
    for level in (0.5, 0.95):
        band = model.mean_interval(frame, offsets=own, level=level)
        np.testing.assert_array_equal(band["mean"], model.predict(frame, offsets=own))
        half = (band["mean_upper"] - band["mean_lower"]) / 2.0
        np.testing.assert_allclose(half, ndtri(0.5 + level / 2) * error, rtol=1e-9)


def test_an_empty_frame_and_a_missing_column_behave_as_predict_link_does():
    model = _fit("spline cat re tensor", discrete=True)
    frame, _ = _frame(10, 12)
    link, se = model.predict_link(frame.iloc[:0], se_fit=True)
    assert link.shape == se.shape == (0, 2)
    with pytest.raises(ValueError, match="missing required columns"):
        model.predict_link(frame.drop(columns="z"), se_fit=True)
    polars = pytest.importorskip("polars")
    _, from_polars = model.predict_link(polars.from_pandas(frame), se_fit=True)
    np.testing.assert_array_equal(from_polars.to_numpy(), model.predict_link(frame, se_fit=True)[1])


class _FloatSubclass(float):
    pass


@pytest.mark.parametrize(
    ("labels", "missing"),
    [
        (["a", "b", "a"], False),
        (["a", None, "a"], True),
        (["a", float("nan"), "b"], True),
        (["a", np.float64("nan")], True),
        (["a", _FloatSubclass("nan")], True),
        (["a", np.float32("nan"), pd.NA], False),  # not the scan's definition of missing
        ([1.0, 2.0, 1.0], False),
        ([1.0, float("nan")], True),
    ],
)
def test_the_missing_label_scan_over_distinct_values_is_the_per_element_scan(labels, missing):
    from superglm.features.categorical import _validate_missing_only

    column = np.array(labels * 50, dtype=object)
    assert missing == any(v is None or (isinstance(v, float) and np.isnan(v)) for v in column)
    if missing:
        with pytest.raises(ValueError, match="missing values"):
            _validate_missing_only(column)
    else:
        _validate_missing_only(column)


def _on_the_pool(monkeypatch, rows_per_block: int = 40):
    """Make a 300-row frame a book: pooled scoring from one row, blocks of ``rows_per_block``."""
    from superglm.distributional import model as model_module

    monkeypatch.setattr(model_module, "POOLED_PREDICTION_ROWS", 1)
    monkeypatch.setattr(model_module, "DESIGN_BLOCK_ROWS", rows_per_block)
    monkeypatch.setattr(design_module, "DESIGN_BLOCK_ROWS", rows_per_block)


def test_pooled_scoring_gives_the_serial_numbers_at_any_worker_count(monkeypatch):
    from superglm._parallel import parallel_config

    model = _fit("spline cat re tensor", discrete=True)
    frame, _ = _frame(300, 13, wide=True)
    serial_link, serial_se = model.predict_link(frame, se_fit=True)
    _on_the_pool(monkeypatch)
    results = {}
    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            results[workers] = model.predict_link(frame, se_fit=True)
    one, four = results[1], results[4]
    np.testing.assert_array_equal(one[0].to_numpy(), four[0].to_numpy())
    np.testing.assert_array_equal(one[1].to_numpy(), four[1].to_numpy())
    np.testing.assert_allclose(one[0].to_numpy(), serial_link.to_numpy(), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(one[1].to_numpy(), serial_se.to_numpy(), rtol=1e-12)


def test_a_single_block_call_takes_its_products_on_one_blas_thread_from_a_few_dozen_rows(
    monkeypatch,
):
    """Work counts: from ``BLAS_ONE_THREAD_ROWS`` rows a one-block call enters the one-thread scope.

    A block's ``x V`` product is large enough from there for BLAS to start its threads and too
    small to gain from them: at 1,000 rows and 16 BLAS threads the median call took 12.9 ms against
    13.1 at one thread, and the 99th percentile 69 ms against 20. A quote's products are too small
    to thread, so a quote does not pay for the scope. Mutation checks: with the scope taken out of
    ``map_design_blocks``'s single-block branch the 1,000-row call never enters it and the first
    assertion fails; with the size test taken out the quote enters it and the second fails.
    """
    import contextlib

    import superglm._blas_threads as blas

    entered = []
    original = blas.pooled_blas_threads

    @contextlib.contextmanager
    def counted():
        entered.append(1)
        with original():
            yield

    monkeypatch.setattr(blas, "pooled_blas_threads", counted)
    model = _fit("spline cat re tensor", discrete=True)
    rows = design_module.BLAS_ONE_THREAD_ROWS
    for n in (rows, 1000):
        entered.clear()
        link, se = model.predict_link(_frame(n, 30)[0], se_fit=True)
        assert len(entered) == 1 and np.all(np.isfinite(se.to_numpy()))
    entered.clear()
    model.predict_link(_frame(rows - 1, 31)[0], se_fit=True)
    model.predict_link(_frame(1, 32)[0], se_fit=True)
    assert entered == []
    # The bounds' draws are pushed a few rows at a time, on one thread too; the parameters
    # themselves are a different product, and a single block of it keeps BLAS's own threads
    # (mutation check: ``blas_one_thread=True`` made the default enters it there).
    model.posterior_bounds(_frame(1000, 33)[0], ("parameter", "location"), n_draws=8)
    assert len(entered) == 1
    fitted = model._require_fitted()
    list(posterior_parameters(fitted, _frame(1000, 34)[0], posterior_draws(fitted, 8)))
    assert len(entered) == 1


def test_a_pooled_prediction_adds_each_predictors_offset_and_intercept(monkeypatch):
    """Offsets move a pooled prediction by exactly themselves, and the intercept is added once.

    Mutation check: the offset left out of the block's eta fails the first assertion; the intercept
    left out fails the second.
    """
    model = _fit("spline cat re tensor", discrete=True)
    frame, _ = _frame(300, 13, wide=True)
    inline = model.predict_link(frame)
    _on_the_pool(monkeypatch)
    pooled = model.predict_link(frame)
    shifts = {name: np.linspace(-0.3, 0.7, len(frame)) for name in model.parameter_names_}
    shifted = model.predict_link(frame, offsets=shifts)
    for name in model.parameter_names_:
        np.testing.assert_allclose(shifted[name] - pooled[name], shifts[name], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(pooled[name], inline[name], rtol=0.0, atol=1e-13)


def test_a_book_is_scored_without_keeping_every_terms_contribution():
    """The peak allocation of a pooled prediction does not grow with the number of terms.

    The pooled route collected every term's contribution for every row before adding any:
    ``8 * rows * terms`` bytes (49 MiB for 100,000 rows and 64 terms, 68 MiB for the 14 terms of a
    638,007-row book, which is the 56 MiB its point-only peak was over master's). Each worker now
    forms one block of eta and holds one term's block at a time. The values are the inline
    route's. Mutation check: contributions kept until the end of the call give a peak of 54 MiB.
    """
    import tracemalloc

    rng = np.random.default_rng(0)
    names = [f"x{i}" for i in range(64)]
    fit = pd.DataFrame(rng.normal(size=(500, 64)), columns=names)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=(Predictor("location", {n: Numeric() for n in names}), Predictor("scale", {})),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(fit, fit["x0"].to_numpy() * 0.3 + rng.standard_normal(500))
    rows = 100_000
    book = pd.DataFrame(rng.normal(size=(rows, 64)), columns=names)
    model.predict_link(book.iloc[:20_000])  # pools and imports, which are not the call's
    tracemalloc.start()
    try:
        link = model.predict_link(book)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 16 * 2**20 < 8 * rows * len(names)
    inline = model.predict_link(book.iloc[:5_000])
    np.testing.assert_allclose(
        link.to_numpy()[:5_000],
        inline.to_numpy(),
        rtol=0.0,
        atol=64 * U * np.abs(inline.to_numpy()).max(),
    )


def test_a_term_scored_over_the_whole_frame_is_charged_for_the_whole_frame(monkeypatch):
    """Each such task holds the frame's rows, so ``max_memory`` must see them; a job of the block
    map holds one block, whatever the frame. Mutation checks: one block's charge for the whole
    frame's tasks lets every such term run at once, and the frame's charge for the block map
    narrows the pool as the frame grows."""
    import superglm._parallel as parallel
    from superglm.distributional.prediction_design import DESIGN_BLOCK_ROWS

    model = _fit("spline by level", discrete=True)
    rows = 2 * DESIGN_BLOCK_ROWS
    frame, _ = _frame(rows, 16)
    charges = []
    original = parallel.pooled_for
    monkeypatch.setattr(
        parallel, "pooled_for", lambda *a, **k: (charges.append(a[2]), original(*a, **k))[1]
    )
    model.predict_link(frame)
    assert charges == [8 * rows * 16, DESIGN_BLOCK_ROWS * 8 * 16]


def test_a_quote_starts_no_pool_and_a_book_does(monkeypatch):
    import superglm._parallel as parallel

    model = _fit("spline cat re tensor", discrete=True)
    started = []
    original = parallel.pooled_for
    monkeypatch.setattr(
        parallel, "pooled_for", lambda *a, **k: (started.append(len(a[1])), original(*a, **k))[1]
    )
    quote, _ = _frame(1, 14)
    thousand, _ = _frame(1000, 15)
    model.predict_link(quote, se_fit=True)
    model.predict_link(thousand, se_fit=True)
    model.posterior_bounds(thousand, ("parameter", "location"), n_draws=4)
    assert started == []
    _on_the_pool(monkeypatch)
    model.predict_link(thousand, se_fit=True)
    assert len(started) == 2  # the scoring tasks, then the design blocks


def test_a_pooled_draw_pushforward_and_unseen_warning_match_the_inline_ones(monkeypatch):
    model, test = _unseen_model()
    inline = model.posterior_bounds(test, ("parameter", "location"), n_draws=6, seed=1)
    _on_the_pool(monkeypatch, 64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pooled = model.posterior_bounds(test, ("parameter", "location"), n_draws=6, seed=1)
    np.testing.assert_allclose(pooled.to_numpy(), inline.to_numpy(), rtol=1e-12, atol=1e-13)
    assert len([w for w in caught if "'g' 'zz' (40 rows)" in str(w.message)]) == 1


def _warning_action(message: str) -> str:
    """What the process's own warning filters do with a ``UserWarning`` of this text."""
    for action, pattern, category, _module, _lineno in warnings.filters:
        if (pattern is None or pattern.match(message)) and issubclass(UserWarning, category):
            return action
    return warnings.defaultaction


def test_concurrent_calls_leave_the_warning_filters_alone_and_the_warning_working():
    """Two threads inside a block scan at once, the first leaving before the second.

    ``warnings.catch_warnings`` saves and restores the process's filter list, so the thread that
    enters second saves the first one's ignore filter and puts it back for good when it leaves
    after it: the unseen-level warning, the only notice that rows were priced at the base level,
    was lost for the life of the process (with four threads looping ``se_fit=True``, within
    seconds). The order is forced here with events. The quiet flag is a context variable, so
    the filters are the same afterwards and a later call warns. Mutation checks: the flag set
    through ``warnings.catch_warnings`` and ``filterwarnings`` changes the filter list; a flag
    that is never reset silences the later call.
    """
    model, test = _unseen_model()
    fitted = model._require_fitted()
    before = list(warnings.filters)
    first_inside, second_inside, first_left = (threading.Event() for _ in range(3))

    def scan(inside, wait_for):
        def hold(rows, local):
            inside.set()
            assert wait_for.wait(60)

        map_design_blocks(test, fitted.compiled_predictors, fitted.layout, hold)

    def first():
        scan(first_inside, second_inside)
        first_left.set()

    def second():
        scan(second_inside, first_left)

    threads = [threading.Thread(target=first)]
    threads[0].start()
    assert first_inside.wait(60)
    threads.append(threading.Thread(target=second))
    threads[1].start()
    for thread in threads:
        thread.join(120)
    assert not any(thread.is_alive() for thread in threads)
    assert warnings.filters == before
    assert (
        _warning_action("Routing rows with categorical levels unseen at fit to the base")
        != "ignore"
    )
    with pytest.warns(UserWarning, match="unseen at fit") as caught:
        model.predict_link(test)
    assert len(caught) == 1


def test_a_folded_sz_term_reads_its_group_term_once_on_the_callers_thread(monkeypatch):
    """A term that folds its group's main term, priced in blocks on the pool.

    Reading the group term at each level runs ``warnings.catch_warnings``, which on two helpers at
    once left a filter that ignores everything for the life of the process. It is read once per
    group coefficient, on the caller's thread, whatever the number of blocks; the standard errors
    equal the dense form, except at the thin level, which has blank SEs. Row differences still
    match ``predict_link(X) - predict_link(ref)`` at thin and unseen levels. Mutation check:
    reading it per block inside ``_predictor_rows`` fails the count, and the thread where the pool has helpers.
    """
    from superglm._parallel import parallel_config

    frame, y = _frame(600, 21)
    frame.loc[frame.index[:3], ["g", "x"]] = ["thin", 0.25]  # one x: its line is unidentified
    model = model_from_templates(
        family=GaussianLS(),
        predictors=(
            Predictor(
                "location",
                {"x": Spline("cr", k=6), "g": Categorical(base="a", unseen="base")},
                interaction_specs={"x:g:sz": FactorSmooth("x", group="g", basis="sz", k=5)},
            ),
            Predictor("scale", {"x": Spline("cr", k=5)}),
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = model.fit_reml(frame, y)
    fitted = model._require_fitted()
    predictor = fitted.compiled_predictors[0]
    assert design_module._folds_group_term(
        predictor, predictor.compiled.interaction_specs["x:g:sz"]
    )
    group_width = len(design_module._term_indices(predictor.compiled.groups, "g"))
    beta = np.asarray(fitted.prediction_coefficients)
    _, variance, scale = _dense(model, frame)
    reads = []
    original = factor_smooth.at_each_level

    def recorded(call, levels):
        reads.append(threading.current_thread())
        return original(call, levels)

    monkeypatch.setattr(factor_smooth, "at_each_level", recorded)
    monkeypatch.setattr(design_module, "DESIGN_BLOCK_ROWS", 40)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        filters = list(warnings.filters)
        with parallel_config(n_jobs=4):
            se = link_standard_errors(fitted, frame)
        assert warnings.filters == filters
    assert reads.count(threading.current_thread()) == len(reads) == group_width
    quotes = pd.concat([frame.head(10), frame.head(3).assign(g="never seen")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        change = model.predict_link(quotes, reference=quotes.iloc[[9]])
        link = model.predict_link(quotes)
    np.testing.assert_allclose(change, link - link.iloc[9], atol=1e-11)
    assert np.isnan(se[:3, 0]).all() and np.isfinite(se[:, 1]).all()
    se, variance, scale = se[3:], variance[3:], scale[3:]
    assert np.all(np.abs(se**2 - variance) <= 4 * (len(beta) + 4) * U * scale)


def test_tuple_valued_column_names_are_covariates_and_never_level_codes():
    """A covariate named ``("location", "g")`` beside a categorical ``g`` of the same predictor.

    The prediction design kept covariate columns and each categorical's level codes, keyed
    ``(predictor, term)``, in one mapping: the tuple-named column was replaced by the codes
    ``[-1, 0]`` and the standard errors came out ``[0.031, 0.026]`` for ``[0.066, 0.097]``, the
    posterior draws as far from the point predictions. Mutation check: one mapping again
    (``_predictor_rows`` reading ``columns`` for both) fails all three assertions.
    """
    name = ("location", "g")
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"g": rng.choice(["a", "b"], 400), name: rng.uniform(1.0, 6.0, 400)})
    y = 0.5 * frame[name].to_numpy() + 1.5 * (frame["g"] == "b") + 0.3 * rng.standard_normal(400)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=(
            Predictor("location", {"g": Categorical(base="a"), name: Numeric()}),
            Predictor("scale", {}),
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y)
    test = pd.DataFrame({"g": ["a", "b", "b"], name: [3.0, 5.0, 2.0]})
    fitted = model._require_fitted()
    designs, variance, scale = _dense(model, test)
    built = build_joint_prediction_design(test, fitted.compiled_predictors, fitted.layout)
    for state, dense in zip(fitted.layout.predictors, designs, strict=True):
        np.testing.assert_allclose(built.local[state.name], dense, rtol=0.0, atol=64 * U * 6.0)
    link, se = model.predict_link(test, se_fit=True)
    _assert_se_equals_dense(se, variance, scale, max(d.shape[1] for d in designs))
    draws = posterior_draws(fitted, 50, seed=1)
    ((_, block),) = posterior_parameters(fitted, test, draws)
    eta = draws.coefficients[:, fitted.layout.predictors[0].coefficient_slice] @ designs[0].T
    np.testing.assert_allclose(block[:, :, 0], eta, rtol=1e-11, atol=1e-12)


def test_standard_errors_of_covariates_of_any_magnitude_equal_the_independent_formula():
    """``|x| sqrt(V)`` for one coefficient, at covariates whose squares leave the float64 range.

    At ``x = 1e200`` and ``1e-200`` the quadratic form ``x V x`` is infinite and zero, and the
    standard errors came out ``[inf, 0.0]`` with no warning where they are about ``8.4e198`` and
    ``8.4e-202``. A row is scaled by a power of two when its variance leaves the normal range, and
    the reference is the one-coefficient formula that shares no code with the route. Mutation
    check: the scaled branch taken out gives ``inf`` and ``0.0``.
    """
    rng = np.random.default_rng(5)
    frame = pd.DataFrame({"x": rng.normal(size=300)})
    y = 0.5 * frame["x"].to_numpy() + 0.3 * rng.standard_normal(300)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=(
            Predictor("location", {"x": Numeric()}, intercept=False),
            Predictor("scale", {}),
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y)
    points = np.array([1e200, 1e-200, 3.0, 0.0, -1e154, 1e-170])
    test = pd.DataFrame({"x": points})
    designs, _, _ = _dense(model, test.iloc[[2, 3]].reset_index(drop=True))
    slope = float(designs[0][0, 0]) / 3.0  # the design column is slope * x
    block = model._require_fitted().layout.predictors[0].coefficient_slice
    root = float(np.sqrt(np.asarray(model.covariance_)[block, block][0, 0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        link, se = model.predict_link(test, se_fit=True)
    expected = np.abs(slope * points) * root
    assert np.all(np.isfinite(se.to_numpy())) and expected[0] > 1e150 and expected[1] < 1e-150
    np.testing.assert_allclose(se.to_numpy()[:, 0], expected, rtol=16 * U, atol=0.0)
    assert se.to_numpy()[3, 0] == 0.0


_NS_1 = pd.Timestamp("2024-01-01 00:00:00.000000001")
_NS_2 = pd.Timestamp("2024-01-01 00:00:00.000000002")
_LABEL_UNIVERSES = {
    "str": ["a", "b", "c", "d"],
    "digit strings": ["1", "2"],
    "np.str_": [np.str_("a"), np.str_("b")],
    "int": [3, 1, 2],
    "int and zero": [0, 1],
    "float": [1.5, 2.5],
    "integral float": [1.0, 2.0],
    "bool": [True, False],
    "mixed": ["x", 1, 2.5],
    "Timestamp": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")],
    "nanosecond Timestamp": [_NS_1, _NS_2],
    "date": [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)],
    "Timedelta": [pd.Timedelta("1D"), pd.Timedelta("2D")],
    "NaN level": [1.0, float("nan")],
    "None level": ["a", None],
    "repeated level": ["a", "a"],
}
_LABEL_POOL = [
    "a", "b", "c", "x", "zz", "1", "2", 0, 1, 2, 3, 1.0, 2.0, 1.5, 2.5, True, False, None,
    float("nan"), pd.NA, pd.NaT, _NS_1, _NS_2, pd.Timestamp("2024-01-01"),
    pd.Timestamp("2024-01-02"), np.datetime64("2024-01-01"), np.datetime64("2024-01-01", "D"),
    np.datetime64("2024-01-01T00:00:00.000000001"), datetime.date(2024, 1, 1),
    pd.Timedelta("1D"), np.timedelta64(1, "D"), np.str_("a"),
]  # fmt: skip
_TYPED_TARGETS = {
    "bool": np.array([True, False, True, False]),
    "int": np.array([0, 1, 2, 3, 1]),
    "float": np.array([1.0, 2.0, 1.5, np.nan]),
    "str": np.array(["a", "b", "zz", "1"]),
    "datetime64[ns]": np.array(["2024-01-01", "2024-01-02", "NaT"], dtype="datetime64[ns]"),
    "datetime64[D]": np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]"),
    "timedelta64[ns]": np.array([86_400 * 10**9, 2 * 86_400 * 10**9], dtype="timedelta64[ns]"),
}


@pytest.mark.parametrize("covariance", ["fixed", "corrected"])
def test_a_column_with_no_covariance_sets_no_scale_for_the_standard_error(covariance):
    """A location term dropped from the fit, its covariate identically zero there, then huge at a quote.

    The row's scale was taken from its largest entry, so an irrelevant ``x`` of ``1e100`` scaled the
    real ``z`` of ``1e-200`` to underflow and the standard error read zero. The one coefficient with
    a variance gives the independent formula ``abs(z) sqrt(Vzz)``. Mutation check: the exponent over
    every column fails the rows with a large ``x``. Because ``x`` is 0 on every training row,
    rows whose ``x`` is non-negligible beside ``z`` receive blank (``NaN``) standard errors.
    """
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"x": np.zeros(400), "z": rng.standard_normal(400)})
    y = 1.0 + 0.5 * frame.z.to_numpy() + rng.standard_normal(400)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=(
            Predictor("location", {"x": Numeric(), "z": Numeric()}, intercept=False),
            Predictor("scale", {"z": Numeric()}),
        ),
        discrete=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = model.fit_reml(frame, y)
    fitted = model._require_fitted()
    state = fitted.layout.predictors[0].coefficient_slice
    block = posterior_covariance(fitted, kind=covariance)[state][:, state]
    assert not block[0].any() and block[1, 1] > 0.0
    x = np.array([0.0, 1e100, -1e100, 1e-300, 1e-100, 1e100, 1e100, 1e100])
    z = np.array([1e-200, 1e-200, 1e-200, 1e-200, 1e-200, 1e200, 0.0, 1.0])
    expected = np.abs(z) * np.sqrt(block[1, 1])
    roots = design_module.scaled_roots(np.column_stack([x, z]), block)
    np.testing.assert_allclose(roots, expected, rtol=8 * U, atol=0.0)
    with pytest.warns(NonEstimablePredictionWarning, match="'x'"):
        _, se = model.predict_link(
            pd.DataFrame({"x": x, "z": z}), se_fit=True, covariance=covariance
        )
    expected[[1, 2, 4, 6, 7]] = np.nan
    np.testing.assert_allclose(se["location"].to_numpy(), expected, rtol=8 * U, atol=0.0)


def test_a_row_of_a_predictor_with_no_covariance_at_all_has_a_zero_standard_error():
    """Nothing in the form leaves nothing to scale by: a zero, not a failed reduction.

    Mutation check: taking the row's largest entry with no ``initial`` raises on no columns.
    """
    design = np.array([[1e100, 1e-200], [0.0, 3.0]])
    assert design_module.scaled_roots(design, np.zeros((2, 2))).tolist() == [0.0, 0.0]


def _answer(read):
    """The array a read gives, or the type of the exception it raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return np.asarray(read(), dtype=np.intp)
        except Exception as error:
            return type(error)


@pytest.mark.parametrize("n", [1, 3, 64, 65, 400])
@pytest.mark.parametrize("name", list(_LABEL_UNIVERSES))
def test_level_codes_are_what_pandas_decides_for_every_label_type(name, n):
    """A level is found, or not, exactly as ``pd.Index.get_indexer`` decides, whatever its type.

    A dict read ``True == 1`` and compared a ``Timestamp`` with a nanosecond to a hash that its
    NumPy twin does not share, where the Index does neither: scored with 0 and 1 on a bool column,
    ``Categorical(unseen='error')`` priced the 1 at its level where master priced it at the
    base, and nanosecond levels of a ``RandomEffect`` were all unseen. Only levels that are all
    ``str`` are read from a dict. The targets are the level types' own and every look-alike of
    them (1, 1.0, True, a Timestamp and a ``datetime64`` of one instant, a ``date``, NaN, None,
    ``pd.NA``), object and typed. Mutation check: the dict for every universe fails the bool,
    int, float, date and Timestamp universes.
    """
    from superglm.features.categorical import _codes_against

    levels = _LABEL_UNIVERSES[name]
    rng = np.random.default_rng(n)
    pool = [*levels, *_LABEL_POOL]
    targets = {"object": np.array([pool[i] for i in rng.integers(0, len(pool), n)], dtype=object)}
    targets.update(_TYPED_TARGETS)
    for kind, values in targets.items():
        expected = _answer(lambda v=values: pd.Index(levels).get_indexer(np.asarray(v)))
        actual = _answer(lambda v=values: _codes_against(v, levels))
        assert type(actual) is type(expected), (name, kind, actual, expected)
        if isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(
                actual, expected, err_msg=f"{name} levels, {kind} targets"
            )
        else:
            assert actual is expected


def test_a_bool_and_an_integer_universe_on_one_column_code_it_apart():
    """Location levels ``[False, True]`` and scale levels ``[0, 1]`` read one boolean column.

    The two universes compare equal as tuples, yet pandas matches a bool only against bool levels:
    the location finds its level and the scale prices the base, as a one-row call and master both
    do. The shared level columns took the location's codes for the scale, a wrong scale link from
    one block up and a wrong scale standard error at every size. Mutation check: a key without the
    levels' types fails both.
    """
    rng = np.random.default_rng(0)
    n = 400
    labels = rng.integers(0, 2, n)
    frame = pd.DataFrame({"g": pd.Series(np.array([0, 1], dtype=object)[labels], dtype=object)})
    y = 0.3 * labels + rng.standard_normal(n) * np.exp(-1.0 + 0.7 * labels)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=(
            Predictor(
                "location", {"g": Categorical(levels=[False, True], base="first", unseen="base")}
            ),
            Predictor("scale", {"g": Categorical(levels=[0, 1], base="first", unseen="base")}),
        ),
        discrete=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = model.fit_reml(frame, y)
    fitted = model._require_fitted()
    beta = np.asarray(fitted.prediction_coefficients)
    location, scale = (state.coefficient_slice for state in fitted.layout.predictors)
    variance = posterior_covariance(fitted)
    location_block = variance[location, location]
    # False: both intercepts. True: location's level; scale has no bool level, so it routes to base
    # with blank (NaN) standard error.
    expected_link = np.array(
        [[beta[location][0], beta[scale][0]], [beta[location].sum(), beta[scale][0]]]
    )
    expected_se = np.sqrt([[location_block[0, 0], np.nan], [location_block.sum(), np.nan]])
    for repeats in (1, 8192):
        test = pd.DataFrame({"g": np.tile([False, True], repeats)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            link = model.predict_link(test).to_numpy()
            _, se = model.predict_link(test, se_fit=True)
        np.testing.assert_allclose(link[-2:], expected_link, rtol=64 * U, atol=0.0)
        np.testing.assert_allclose(se.to_numpy()[-2:], expected_se, rtol=64 * U, atol=0.0)


def test_two_groupings_of_one_column_are_coded_apart():
    """Two predictors grouping the same column differently keep separate codes, links and SEs.

    If this fails, a cached label coding from one predictor silently leaks into another
    predictor that shares the same group names for different underlying levels.
    """
    frame, y = _frame(400, 5)
    parts = {
        "location": _grouped(low="0123", high="45678"),
        "scale": _grouped(low="02468", high="1357"),
    }
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor(name, {"r": Categorical(grouping=grouping, base="low")})
            for name, grouping in parts.items()
        ],
        discrete=False,
    ).fit_reml(frame, y)
    fitted = model._require_fitted()
    coded = design_module.label_columns(as_eager_frame(frame), fitted.compiled_predictors)
    link, se = model.predict_link(frame, se_fit=True)
    for state, (name, grouping) in zip(fitted.layout.predictors, parts.items(), strict=True):
        high = frame["r"].map(grouping.original_to_group).eq("high").to_numpy()
        np.testing.assert_array_equal(coded[name, "r"], np.where(high, 0, -1))
        at = state.coefficient_slice
        base, step = np.asarray(fitted.prediction_coefficients)[at]
        rows, block = np.column_stack([np.ones(len(high)), high]), model.covariance_[at, at]
        np.testing.assert_allclose(link[name], base + step * high, rtol=1e-12)
        np.testing.assert_allclose(se[name], np.sqrt(((rows @ block) * rows).sum(1)), rtol=1e-12)


def test_bool_levels_are_not_found_by_the_numbers_they_equal():
    """The decision this PR keeps from master: ``True`` is not ``1`` to ``Categorical``.

    Whether it should be is a question for its own issue (``Categorical.transform`` compares with
    ``==`` and would find it); a speed change does not decide it.
    """
    from superglm.features.categorical import _codes_against

    np.testing.assert_array_equal(_codes_against(np.array([1, 0, 1]), [True, False]), [-1, -1, -1])
    np.testing.assert_array_equal(_codes_against(np.array([True, False]), [True, False]), [0, 1])
    np.testing.assert_array_equal(_codes_against(np.array([True, False]), [1, 0]), [-1, -1])
    np.testing.assert_array_equal(
        _codes_against(np.array([_NS_2, _NS_1], dtype=object), [_NS_1, _NS_2]), [1, 0]
    )


def test_level_columns_are_coded_once_per_frame_and_a_quiet_entry_never_silences_a_warning(
    monkeypatch,
):
    model, test = _unseen_model()
    frame = as_eager_frame(test)
    predictors = model._require_fitted().compiled_predictors
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = design_module.label_columns(frame, predictors, quiet=True)
        again = design_module.label_columns(frame, predictors, quiet=True)
        assert not caught and all(first[key] is again[key] for key in first)
        design_module.label_columns(
            frame, predictors
        )  # a caller that is to warn is not served quiet
        design_module.label_columns(frame, predictors)  # and what it coded is read back
    assert len([w for w in caught if "unseen at fit" in str(w.message)]) == 1

    # Under pooled prediction, compute values first so the SE pass reuses the cached level codes.
    monkeypatch.setattr("superglm.distributional.model.POOLED_PREDICTION_ROWS", 1)
    coded, code = [], design_module._label_column
    monkeypatch.setattr(
        design_module, "_label_column", lambda *read: (coded.append(read), code(*read))[1]
    )
    for call in (lambda: model.predict_link(test, se_fit=True), lambda: model.mean_interval(test)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            call()
        assert len(coded) == 1
        coded.clear()


def _assert_rows_agree_to_rounding(rows, reference, degree):
    """Each entry within a few ``u`` of its row's largest entry, which grows past the knots.

    SciPy's own build may fuse a multiply and an add where the platform's compiler does, so
    against SciPy the rows agree to rounding and their bits differ by platform.
    """
    scale = np.max(np.abs(reference), axis=1, keepdims=True)
    assert np.all(np.abs(rows - reference) <= 8 * (degree + 1) * U * scale)


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
@pytest.mark.parametrize("repeated_interior", [False, True])
def test_the_bspline_kernel_matches_scipys_design_inside_and_outside_the_knots(
    degree, repeated_interior
):
    """A row agrees with ``BSpline.design_matrix``'s to rounding, so a saved model predicts as it did.

    Mutation check: clamping ``x`` to the knots' range, which stops a row extrapolating, fails this.
    """
    rng = np.random.default_rng(degree)
    interior = np.sort(rng.uniform(0.0, 1.0, 7))
    if repeated_interior:
        interior[3] = interior[2]
    knots = np.r_[[0.0] * (degree + 1), interior, [1.0] * (degree + 1)]
    x = np.r_[rng.uniform(-0.5, 1.5, 300), knots, 0.0, 1.0]
    reference = BSpline.design_matrix(x, knots, degree, extrapolate=True).toarray()
    _assert_rows_agree_to_rounding(
        _basis_kernels.bspline_dense(x, knots, degree), reference, degree
    )


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
@pytest.mark.parametrize("repeated_interior", [False, True])
def test_the_python_bspline_rows_are_the_kernels_rows_and_scipys_to_rounding(
    degree, repeated_interior
):
    """A quote's rows are the kernel's bits (both run the same unfused operations in one order).

    Mutation check: dividing through a reciprocal, ``step = p * (1 / (xb - xa))``, changes a
    share of the rows by an ulp from the kernel's and fails the first assertion.
    """
    rng = np.random.default_rng(degree + 10)
    interior = np.sort(rng.uniform(0.0, 1.0, 7))
    if repeated_interior:
        interior[3] = interior[2]
    knots = np.r_[[0.0] * (degree + 1), interior, [1.0] * (degree + 1)]
    x = np.r_[rng.uniform(-0.5, 1.5, 100), knots, 0.0, 1.0]
    rows = _basis_kernels.bspline_dense_python(x, knots, degree)
    np.testing.assert_array_equal(rows, _basis_kernels.bspline_dense(x, knots, degree))
    reference = BSpline.design_matrix(x, knots, degree, extrapolate=True).toarray()
    _assert_rows_agree_to_rounding(rows, reference, degree)


def test_the_python_cardinal_rows_are_the_kernels_rows_and_the_numpy_evaluation_to_rounding():
    """Mutation check: writing ``t`` for ``a`` in the first ``+=`` fails both assertions."""
    rng = np.random.default_rng(15)
    knots = np.sort(rng.uniform(0.0, 1.0, 9))
    second_derivative_map = rng.standard_normal((9, 9))
    x = np.r_[rng.uniform(-0.2, 1.2, 100), knots]
    rows = _basis_kernels.cardinal_dense_python(x, knots, second_derivative_map)
    np.testing.assert_array_equal(
        rows, _basis_kernels.cardinal_dense(x, knots, second_derivative_map)
    )
    reference = eval_cardinal_dense(x, knots, second_derivative_map)
    np.testing.assert_allclose(rows, reference, rtol=0.0, atol=16 * U * np.abs(reference).max())


def test_a_quote_compiles_no_basis_kernel_and_a_full_block_reads_them(monkeypatch):
    """Work counts: a block reaches a kernel only from ``KERNEL_MIN_ROWS`` rows, so no compile or cache load.

    Up to ``SCALAR_MAX_ROWS`` rows the Python rows are read, between the two the library's
    evaluation. The rows are the same from any of them, to rounding (``basis @ R`` differs in its
    last bit with the block's row count). Mutation checks: with ``KERNEL_MIN_ROWS`` zero, or the
    size test taken out of ``_evaluations``, a quote reaches the kernels and the first assertion
    fails; with ``KERNEL_MIN_ROWS`` past every frame the full block never does and the last
    fails; with ``SCALAR_MAX_ROWS`` zero a quote never reads the Python rows.
    """
    import sys

    kernels = _basis_kernels
    assert kernels.SCALAR_MAX_ROWS < kernels.KERNEL_MIN_ROWS <= design_module.DESIGN_BLOCK_ROWS
    model = _fit("spline cat re tensor", discrete=True)
    reached: dict[str, list[str]] = {"kernel": [], "python": []}
    for name, route in (
        ("bspline_dense", "kernel"),
        ("cardinal_dense", "kernel"),
        ("bspline_dense_python", "python"),
        ("cardinal_dense_python", "python"),
    ):
        original = getattr(kernels, name)

        def spy(*args, _original=original, _route=route, **kwargs):
            reached[_route].append(sys._getframe(2).f_code.co_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(kernels, name, spy)
    block, _ = _frame(kernels.KERNEL_MIN_ROWS, 21, wide=True)

    def routes(rows: int) -> tuple[bool, bool]:
        for read in reached.values():
            read.clear()
        model.predict_link(block.iloc[:rows], se_fit=True)
        return bool(reached["python"]), bool(reached["kernel"])

    assert routes(1) == (True, False) and routes(kernels.SCALAR_MAX_ROWS) == (True, False)
    for rows in (kernels.SCALAR_MAX_ROWS + 1, 1000, kernels.KERNEL_MIN_ROWS - 1):
        assert routes(rows) == (False, False)
    assert routes(kernels.KERNEL_MIN_ROWS) == (False, True)
    # The main effect's rows and the tensor margins' raw basis both reach them.
    assert set(reached["kernel"]) == {"rows_at", "_margin_rows"}
    whole = model.predict_link(block).to_numpy()
    tolerance = 64 * U * float(np.abs(whole).max())
    for rows in (1, kernels.SCALAR_MAX_ROWS, 1000):
        part = model.predict_link(block.iloc[:rows]).to_numpy()
        np.testing.assert_allclose(part, whole[:rows], rtol=0.0, atol=tolerance)


def test_the_cardinal_kernel_is_the_numpy_evaluation_to_rounding():
    rng = np.random.default_rng(5)
    knots = np.sort(rng.uniform(0.0, 1.0, 9))
    second_derivative_map = rng.standard_normal((9, 9))
    x = np.r_[rng.uniform(-0.2, 1.2, 300), knots]
    reference = eval_cardinal_dense(x, knots, second_derivative_map)
    scale = np.abs(reference).max()
    np.testing.assert_allclose(
        _basis_kernels.cardinal_dense(x, knots, second_derivative_map),
        reference,
        rtol=0.0,
        atol=16 * U * scale,
    )


def _one_spline_model(spec) -> SuperLSS:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 400)})
    y = np.sin(3 * frame["x"].to_numpy()) + 0.2 * rng.standard_normal(400)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=(Predictor("location", {"x": spec}), Predictor("scale", {})),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit_reml(frame, y)


_ROUTE_ROWS = [1, _basis_kernels.SCALAR_MAX_ROWS + 1, _basis_kernels.KERNEL_MIN_ROWS]


@pytest.mark.parametrize("rows", _ROUTE_ROWS, ids=["python rows", "scipy rows", "kernel rows"])
@pytest.mark.parametrize(
    ("bad", "extrapolation"), [(np.nan, "clip"), (np.inf, "extend"), (-np.inf, "extend")]
)
def test_a_non_finite_covariate_is_refused_by_every_route_as_scipy_refuses_it(
    rows, bad, extrapolation
):
    """A degree-0 B-spline does no arithmetic with its point, so its rows were finite for a NaN.

    The one-hot row of a NaN covariate came out as a finite price on the Python and kernel routes
    while the SciPy route (17 rows up to a design block) raised ``Array must not contain infs or
    nans``, so the same row was an error or a price by the size of the call. A non-finite point is
    now a row of NaN on both, which hands the call to SciPy. Mutation check: the check taken out
    of ``_bspline_rows`` fails the kernel route, out of ``bspline_dense_python`` the Python one.
    ``predict_link`` rejects non-finite numeric columns up front by column name at
    every call size; the two spline-evaluation routes are checked directly below.
    """
    model = _one_spline_model(PSpline(n_knots=4, degree=0, m=1, extrapolation=extrapolation))
    frame = pd.DataFrame({"x": np.linspace(0.05, 0.95, rows)})
    frame.loc[frame.index[-1], "x"] = bad
    with pytest.raises(ValueError, match="X column 'x' must contain only finite values"):
        model.predict_link(frame)
    with pytest.raises(ValueError, match="X column 'x' must contain only finite values"):
        model.predict_link(frame, se_fit=True)
    knots = np.array([0.0, 0.0, 0.5, 1.0, 1.0])
    for degree in (0, 1, 3):
        for rows_of in (_basis_kernels.bspline_dense, _basis_kernels.bspline_dense_python):
            result = rows_of(
                np.array([0.3, bad]), np.r_[[0.0] * degree, 0.0, 0.5, 1.0, [1.0] * degree], degree
            )
            assert np.isfinite(result[0]).all() and np.isnan(result[1]).all()
    with pytest.raises(ValueError, match="infs or nans"):
        BSpline.design_matrix(np.array([bad]), knots, 1, extrapolate=True)


@pytest.mark.parametrize("rows", _ROUTE_ROWS, ids=["python rows", "scipy rows", "kernel rows"])
@pytest.mark.parametrize("extrapolation", ["clip", "extend"])
def test_a_spline_value_that_is_only_rounding_is_zero_on_every_route(rows, extrapolation):
    """``3 * 0.1`` is one rounding past a knot at 0.3, where a cubic B-spline that starts at the
    knot is about 1e-49.

    Mutation checks: without the drop in ``_bspline_rows``, ``bspline_dense_python``,
    ``_bspline_design`` or ``linear_tail_basis_matrix``, one of the cases fails.
    """
    spec = CubicRegressionSpline(knots=[0.3, 0.6], boundary=(0.0, 1.0), extrapolation=extrapolation)
    spec.build(np.linspace(0.0, 1.0, 50))
    x = np.full(rows, 3 * 0.1)
    reference = BSpline.design_matrix(x, spec._knots, 3, extrapolate=True).toarray()
    assert 0.0 < np.min(np.abs(reference[reference != 0.0])) < 1e-45
    for values in (
        _basis_kernels.dense_basis(spec, x),
        _basis_kernels.dense_basis(spec, x, in_range=True),
        spec._basis_matrix(x).toarray(),
        spec._raw_basis_matrix(x),
    ):
        assert np.min(np.abs(values[values != 0.0])) > 1e-10
        _assert_rows_agree_to_rounding(values, reference, 3)


@pytest.mark.parametrize("rows", [1, 5, 17, 100, 8192, 9000])
def test_error_extrapolation_gives_one_answer_at_every_call_size(rows):
    """A point admitted by the error policy prices at its endpoint on every prediction route."""
    regression = _one_spline_model(CubicRegressionSpline(n_knots=6, extrapolation="error"))
    spec = regression._require_fitted().compiled_predictors[0].compiled.specs["x"]
    inside = np.linspace(spec._lo, spec._hi, rows)
    for index, value in ((0, spec._hi + 5e-13), (-1, spec._lo - 5e-13)):
        points = inside.copy()
        points[index] = value
        priced = regression.predict_link(pd.DataFrame({"x": points})).to_numpy()
        reference = regression.predict_link(
            pd.DataFrame({"x": np.clip(points, spec._lo, spec._hi)})
        ).to_numpy()
        np.testing.assert_array_equal(priced, reference)
    for spec_kind in (
        PSpline(n_knots=6, extrapolation="error"),
        Spline("cr_cardinal", k=6, extrapolation="error"),
    ):
        model = _one_spline_model(spec_kind)
        built = model._require_fitted().compiled_predictors[0].compiled.specs["x"]
        points = np.linspace(built._lo, built._hi, rows)
        points[-1] = built._hi + 5e-13
        priced = model.predict_link(pd.DataFrame({"x": points})).to_numpy()
        reference = model.predict_link(pd.DataFrame({"x": points[-1:]})).to_numpy()
        np.testing.assert_allclose(priced[-1], reference[-1], rtol=0.0, atol=64 * U * 10.0)


def test_a_tensor_margin_reads_the_kernels_only_for_the_stock_raw_basis(monkeypatch):
    """A spline subclass may hand a tensor its own evaluation and inherit the stock basis, so the
    question is which method came, at every call size: the kernels read only a built-in spline's
    stock raw basis, and a subclass's, inherited or not, is its own to evaluate. Mutation check:
    asking only whether the spec's class overrides the stock method reads the stock rows for the
    custom one."""

    class Doubled(PSpline):
        def doubled(self, x):
            return 2.0 * self._raw_basis_matrix(x)

    spec = Doubled(n_knots=6)
    spec.build(np.linspace(0.0, 1.0, 101))
    points = np.linspace(0.1, 0.9, _basis_kernels.KERNEL_MIN_ROWS)
    for rows in (1, _basis_kernels.SCALAR_MAX_ROWS, 1000, _basis_kernels.KERNEL_MIN_ROWS):
        x = points[:rows]
        np.testing.assert_array_equal(
            _basis_kernels.dense_raw_basis(spec.doubled, x), spec.doubled(x)
        )
    stock = PSpline(n_knots=6)
    stock.build(np.linspace(0.0, 1.0, 101))
    marker = np.zeros((1, 9))
    monkeypatch.setattr(_basis_kernels, "_evaluations", lambda _rows: (lambda *_: marker, None))
    assert _basis_kernels.dense_raw_basis(stock._raw_basis_matrix, points[:1]) is marker
    assert _basis_kernels.dense_raw_basis(spec._raw_basis_matrix, points[:1]) is not marker


@pytest.mark.parametrize(
    "spec",
    [
        Spline("cr_cardinal", k=6, extrapolation="extend"),
        Spline("ns", k=6, extrapolation="extend"),
        CubicRegressionSpline(n_knots=4, extrapolation="extend"),
    ],
    ids=["cr_cardinal", "ns", "cr"],
)
def test_an_extend_margin_reads_the_kernels_for_a_block_inside_the_range(monkeypatch, spec):
    """Under ``extend`` a linear-tail margin's raw block inside the training range reads the kernels.

    There ``extend`` gives the rows ``clip`` does, so a full block of quotes inside the range
    keeps the compiled route it had when every margin was held at the range; a block with one
    point past it takes the linear tail. Mutation check: without ``in_range`` the block inside
    the range takes the library's linear tail and reaches no kernel.
    """
    from superglm.features.interaction import _margin_rows

    spec.build(np.linspace(0.0, 1.0, 101))
    margin = spec.tensor_marginal_ingredients(np.linspace(0.0, 1.0, 101))
    assert margin.follows_policy
    reached: list[str] = []
    for name in ("bspline_dense", "cardinal_dense"):
        original = getattr(_basis_kernels, name)

        def spy(*args, _original=original, _name=name):
            reached.append(_name)
            return _original(*args)

        monkeypatch.setattr(_basis_kernels, name, spy)
    inside = np.linspace(0.0, 1.0, _basis_kernels.KERNEL_MIN_ROWS)
    rows = _margin_rows(margin, inside)
    assert reached
    reference = spec._basis_matrix(inside).toarray()
    np.testing.assert_allclose(rows, reference, rtol=0.0, atol=16 * U * np.abs(reference).max())
    reached.clear()
    past = np.r_[inside[:-1], 1.5]
    np.testing.assert_array_equal(_margin_rows(margin, past), spec._basis_matrix(past).toarray())
    assert not reached


def test_a_read_only_column_and_a_writable_one_share_each_kernels_one_signature():
    """Numba compiles one version of a kernel per argument type, read-only arrays included.

    Under pandas 3 Copy-on-Write and Polars a covariate column is a read-only view, so the first
    block of 8,192 rows or more after ``superglm.warmup()`` (which compiled the writable one)
    compiled again, 0.1 to 0.65 s inside a request. Every operand is passed read-only. Mutation
    check: ``_operand`` returning a writable array leaves two signatures.
    """
    rng = np.random.default_rng(0)
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0])
    points = rng.uniform(0.0, 1.0, 40)
    frozen = points.copy()
    frozen.flags.writeable = False
    strided = rng.uniform(0.0, 1.0, 80)[::2]
    for column in (points, frozen, strided, points.astype(np.float32).astype(np.float64)):
        _basis_kernels.bspline_dense(column, knots, 3)
        _basis_kernels.cardinal_dense(column, np.array([0.0, 0.5, 1.0]), np.zeros((3, 3)))
    read_only_knots = knots.copy()
    read_only_knots.flags.writeable = False
    _basis_kernels.bspline_dense(frozen, read_only_knots, 3)
    assert len(_basis_kernels._bspline_rows.signatures) == 1
    assert len(_basis_kernels._cardinal_rows.signatures) == 1
