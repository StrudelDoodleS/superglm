"""Tests for EDF and ``edf1`` diagonals across solvers, faces, repairs and ``metrics()``.

The effective degrees of freedom (EDF) of coefficient j is entry j of ``diag(H^+ D)``, where ``D``
is the centred data Gram, ``S`` is the quadratic penalty and ``H = D + S``. Wood's alternative EDF
``edf1`` is ``diag(2F - F^2)`` for ``F = H^+ D``.

These tests check that direct IRLS (including its rescaled fallback) and proximal BCD avoid
forming p-by-p products. Unpenalised fits yield whole-number EDF, matching ``edf1`` and infinite
AICc when no row is spare, while large finite AICc stays finite. Penalised fits read each entry
from the smaller of ``D`` and ``S`` and switch to the data rows only when ``H`` is ill conditioned
or the penalised total turns negative. They also cover copies solved together, post-fit shape
repairs, ``metrics()`` on new rows, and ``SparseGroupLasso`` smooth-term tests.
"""

from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import Categorical, Constraint, Numeric, Piecewise, Spline, SuperGLM
from superglm.distributions import Gaussian
from superglm.links import IdentityLink
from superglm.model.state_ops import face_record_at
from superglm.penalties.ridge import Ridge
from superglm.solvers.centered_system import penalty_factor
from superglm.solvers.irls_direct import _build_penalty_matrix
from superglm.solvers.rank import (
    decompose_factor,
    decompose_gram,
    decompose_gram_if_authoritative,
    face_pseudo_inverse,
)
from superglm.types import GroupSlice

U = np.finfo(np.float64).eps / 2


class _RefusesProducts(np.ndarray):
    """``ndarray`` subclass that raises on 2D matrix multiplication.

    Arrays derived from it via ufuncs (such as ``np.ldexp`` or addition) inherit the same guard.
    """

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if ufunc is np.matmul and all(np.ndim(value) == 2 for value in inputs):
            raise AssertionError("the full product with the data Gram was formed")
        plain = [np.asarray(value) for value in inputs]
        result = getattr(ufunc, method)(*plain, **kwargs)
        return result.view(_RefusesProducts) if isinstance(result, np.ndarray) else result


@pytest.mark.parametrize("on_face", [False, True], ids=["free", "on a face"])
@pytest.mark.parametrize("exponent", [0, -1030], ids=["ordinary", "inverse overflows"])
def test_the_direct_solver_reads_the_edf_without_the_full_product(exponent, on_face):
    """Check that direct IRLS (``_feature_edf``) reads EDF without forming ``H^+ D`` or ``H^+ S``.

    The entries are short binary fractions, so scaling by ``2**-1030`` adds no rounding error. At
    ``2**-1030`` the unscaled inverse overflows float64, exercising the rescaled fallback both off
    and on an active constraint face. The reference is the scale-1 closed-form influence diagonal
    within ``64 * U * cond(on_basis)``, with ``edf[0] == 1.0`` off a face and ``edf1 is None``.

    Mutation: undoing any contraction in ``_feature_edf`` or ``influence_diagonals`` (forming a
    p-by-p product with ``D`` or ``S``) raises on its case.
    """
    from superglm.solvers.irls_direct._finalise import _feature_edf

    face = np.eye(3)[:, 1:] if on_face else None
    rows = np.array([[1.0, 0.5, 0.25], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    data, penalty = rows.T @ rows, np.diag([0.0, 0.5, 2.0])
    gram, scaled_penalty = np.ldexp(data, exponent), np.ldexp(penalty, exponent)
    hessian = gram + scaled_penalty
    decomposition = decompose_gram_if_authoritative(
        hessian if face is None else face.T @ hessian @ face, psd_by_construction=True
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        inverse = face_pseudo_inverse(decomposition, face)
    assert np.all(np.isfinite(inverse)) == (exponent == 0)

    centered = SimpleNamespace(
        data_gram=gram.view(_RefusesProducts),
        hessian=hessian,
        penalty=scaled_penalty.view(_RefusesProducts),
    )
    edf, edf1 = _feature_edf(
        centered, decomposition, lambda scale: pytest.fail("the Gram decides"), face, inverse
    )

    basis = np.eye(3) if face is None else face
    on_basis = basis.T @ (data + penalty) @ basis
    exact = np.diag(basis @ np.linalg.solve(on_basis, basis.T @ data))
    # an inverse's forward error, kappa u, on entries of order one
    np.testing.assert_allclose(edf, exact, rtol=0, atol=64 * U * np.linalg.cond(on_basis))
    assert on_face or edf[0] == 1.0  # unpenalised column reads 1 from S with no rounding
    assert edf1 is None


def test_coordinate_descent_reads_the_edf_without_the_full_product(monkeypatch):
    """Check that proximal BCD reads EDF without forming ``H^+ D`` and gives 1 on free columns.

    A 200-row Gaussian fit via ``fit_pirls`` puts a ``Ridge`` selection penalty on two correlated
    columns beside eight unpenalised columns, with ``data_gram`` guarded against 2D matrix
    products. The reference is the closed-form ridge influence diagonal within ``rtol=1e-10``,
    with each unpenalised column equal to 1.

    Mutation: undoing the contraction in ``influence_diagonals`` or restoring ``H^+ @ D`` in
    ``solvers/pirls.py`` raises.
    """
    import superglm.solvers.pirls as pirls

    real = pirls.build_centered_system

    def guarded(**kwargs):
        system = real(**kwargs)
        return replace(system, data_gram=system.data_gram.view(_RefusesProducts))

    monkeypatch.setattr(pirls, "build_centered_system", guarded)
    rng = np.random.default_rng(123)
    first = rng.standard_normal(200)
    X = np.column_stack((first, 0.8 * first + 0.2 * rng.standard_normal(200)))
    X = np.column_stack((X, first[:, None] + rng.standard_normal((200, 8))))
    X -= X.mean(axis=0)
    result = pirls.fit_pirls(
        X,
        X @ np.arange(-4.0, 6.0),
        np.ones(200),
        Gaussian(),
        IdentityLink(),
        [
            GroupSlice("pair", 0, 2, weight=np.sqrt(2.0)),
            GroupSlice("free", 2, 10, weight=1.0, penalized=False),
        ],
        Ridge(lambda1=10.0),
        weight_semantics="frequency",
    )
    exact = np.diag(np.linalg.solve(X.T @ X + np.diag([10.0] * 2 + [0.0] * 8), X.T @ X))
    np.testing.assert_allclose(result.rank_info.feature_edf, exact, rtol=1e-10)
    assert np.all(result.rank_info.feature_edf[2:] == 1.0)


@pytest.mark.parametrize(
    "gap",
    [None, 0.0, 1e-4, 1e-5],
    ids=["no copy", "exact copy", "near copy, Cholesky", "near copy, eigenvectors"],
)
def test_unpenalised_coefficients_count_as_whole_numbers(gap):
    """Check that unpenalised fits give whole-number EDF, whole-number ``edf1`` and infinite AICc.

    Across twelve seeds each, four Gaussian fits with ``rows = coefficients + 2`` (no spare row)
    cover no copy, a copied column, and two near-copies exercising Cholesky and spectral
    decompositions. The reference is the whole rank for ``effective_df``, the slope rank for
    ``face_record_at`` EDF and ``edf1``, and ``inf`` for ``aicc``.

    Mutation: always reading ``D`` in ``influence_diagonals``, or counting left-out copies in
    ``solved_shares``, fails this test.
    """
    for seed in range(12):
        rng = np.random.default_rng(seed)
        coefficients = 5 if gap else 4
        rows = coefficients + 2  # one row for the dispersion, one so n - parameters - 1 is 0
        X = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["a", "b", "c"])
        if gap is not None:
            X["copy"] = 2.0 * X["a"] + gap * rng.normal(size=rows)
        y = rng.normal(size=rows)
        model = SuperGLM(family="gaussian", features={name: Numeric() for name in X}).fit(X, y)

        assert model.result.effective_df == coefficients
        assert model.metrics(X, y).aicc == np.inf
        repaired = face_record_at(model, np.ones(rows))
        assert np.sum(repaired.feature_edf) == coefficients - 1
        assert np.sum(model._fit_inference_info["edf1"]) == coefficients - 1


def _copy_under_a_ridge(rng):
    unit = 10.0 ** rng.integers(0, 6)
    X = pd.DataFrame({"month": unit * (rng.permutation(20)[:5] + 1.0)})
    X["quarter"], X["other"] = 3.0 * X["month"], rng.normal(size=5)
    ridge = Ridge(lambda1=1.0, features=["quarter"])
    return X, rng.normal(size=5), {"features": {k: Numeric() for k in X}, "penalty": ridge}


def _binding_shape_rule(rng):
    x = np.arange(6.0)
    X = pd.DataFrame({"u": rng.normal(size=6), "x": x})
    X["v"] = X["u"] + 1e-6 * rng.normal(size=6)
    y = -x + 3.0 * np.maximum(x - 2.0, 0.0) + 0.03 * rng.normal(size=6)
    rising = Constraint.fit.increasing
    line = Piecewise([2.0], lower=0.0, upper=5.0, base=2.0, constraint=rising)
    return X, y, {"features": {"u": Numeric(), "v": Numeric(), "x": line}}


def _binding_cap(rng):
    X = pd.DataFrame({"g": list("abcdabcd"), "z": rng.normal(size=8)})
    y = np.exp(1.5 * (X["g"] == "b") + 0.3 * rng.normal(size=8)).to_numpy()
    cap = Categorical(constraint=Constraint.fit.cap(0.8, 1.2))
    return X, y, {"family": "gamma", "features": {"g": cap, "z": Numeric()}}


@pytest.mark.parametrize("book", [_copy_under_a_ridge, _binding_shape_rule, _binding_cap])
def test_a_fit_with_no_row_to_spare_has_an_infinite_aicc(book):
    """Check that fits with zero AICc spare room report ``inf`` across three constrained books.

    Trims rows to ``slopes + 3`` (intercept, ``slopes``, dispersion and 1) across 40 seeds for a
    copied column under a ``Ridge`` selection penalty, a binding increasing shape rule beside a
    ``1e-6`` near-copy, and a binding relativity cap. The reference is ``1 + slopes`` for
    ``effective_df``, ``slopes`` for summed ``feature_edf`` (within ``1e-5``), and ``inf`` for
    ``aicc``.

    Mutation: summing ``feature_edf`` instead of taking ``hessian_rank.rank`` in
    ``_finalise_centred``, or reading the rows only when ``rounding()`` exceeds
    ``_EDF_ROUNDING`` (dropping the negative-sum trigger), fails this test.
    """
    fits = 0
    for seed in range(40):
        X, y, spec = book(np.random.default_rng(seed))
        spec = {"family": "gaussian", "spline_penalty": 0.0, **spec}
        model = SuperGLM(**spec).fit(X, y)
        record = model.result.rank_info
        solved = record.augmented if record.face is None else record.face_augmented
        slopes = 2 if book is _copy_under_a_ridge else solved.rank
        X, y = X.iloc[: slopes + 3], y[: slopes + 3]
        model = SuperGLM(**spec).fit(X, y)
        record = model.result.rank_info
        solved = record.augmented if record.face is None else record.face_augmented
        if book is not _copy_under_a_ridge and (record.face is None or solved.rank != slopes):
            continue
        fits += 1
        assert model.result.effective_df == pytest.approx(1 + slopes, abs=1e-5)
        assert model.metrics(X, y).aicc == np.inf
        assert np.sum(record.feature_edf) == pytest.approx(slopes, abs=1e-5)
    assert fits > 10


@pytest.mark.pins_behaviour
def test_an_aicc_that_is_large_but_finite_stays_finite():
    """Check that a truly finite but very large AICc is preserved without clamping spare room.

    A four-row Gaussian fit with ``Ridge(lambda1=2**-24)`` has positive spare room near
    ``2**-25``, giving an AICc around ``8e8``. The reference is the closed-form AICc from the
    closed-form slope EDF ``2 / (2 + 2**-24)`` within ``rel=1e-6``.

    Mutation: treating tiny positive spare room as zero in ``information_criteria``, or rounding
    EDF to fewer than eight decimals, fails this test.

    Pins the plain AICc definition, with no cut on small positive spare room.
    """
    X, y = pd.DataFrame({"x": [-1.0, 0.0, 0.0, 1.0]}), np.array([0.3, -0.1, 0.4, 0.2])
    ridge = Ridge(lambda1=2.0**-24)
    model = SuperGLM(family="gaussian", features={"x": Numeric()}, penalty=ridge).fit(X, y)
    metrics = model.metrics(X, y)
    counted = 2.0 + 2.0 / (2.0 + 2.0**-24)
    spare = 1.0 - 2.0 / (2.0 + 2.0**-24)
    by_hand = metrics.aic + 2.0 * counted * (counted + 1.0) / spare
    assert metrics.aicc == pytest.approx(by_hand, rel=1e-6)


def test_a_penalised_near_copy_keeps_its_edf():
    """Check that a near-copy under a ``Ridge`` selection penalty keeps its true EDF and ``edf1``.

    Across twelve seeds, a 64-row Gaussian fit pairs an unpenalised predictor with a ``1e-7``
    near-copy under ``Ridge(lambda1=1.0)``. The reference is ``2 + share`` for ``effective_df``
    and ``1 + 2 * share - share**2`` for summed ``edf1`` (within ``1e-7``), with
    ``share = own / (own + 1)`` computed in exact rational arithmetic.

    Mutation: never reading the rows in ``influence_diagonals`` fails this test.
    """
    for seed in range(12):
        rng = np.random.default_rng(seed)
        first = 1e7 * rng.normal(size=64)
        X = pd.DataFrame({"first": first, "copy": first + rng.normal(size=64)})
        model = SuperGLM(
            family="gaussian",
            features={"first": Numeric(), "copy": Numeric()},
            penalty=Ridge(lambda1=1.0, features=["copy"]),
        ).fit(X, rng.normal(size=64))

        a, b = ([Fraction(value) for value in X[name]] for name in X)
        a, b = ([value - sum(column) / 64 for value in column] for column in (a, b))
        aa, ab, bb = (sum(p * q for p, q in zip(*pair)) for pair in ((a, a), (a, b), (b, b)))
        own = bb - ab**2 / aa  # copy's sum of squares left after projecting out first
        share = float(own / (own + 1))
        assert model.result.effective_df == pytest.approx(2.0 + share, abs=1e-7)
        edf1 = np.sum(model._fit_inference_info["edf1"])
        assert edf1 == pytest.approx(1.0 + 2.0 * share - share**2, abs=1e-7)


def test_two_copies_under_a_ridge_share_one_coefficient():
    """Check that two linear copies both under a ``Ridge`` selection penalty keep accurate EDF.

    Across twelve seeds, a 64-row Gaussian fit penalises ``month`` (scale ``1e5``) and
    ``quarter = 3 * month`` with ``Ridge(lambda1=1.0)``. The reference is the closed-form total
    ``1 + spread / (spread + 1)`` for ``effective_df`` and ``1.0`` for summed ``edf1``, both
    within ``1e-9``, where ``spread`` is ten times the centred sum of squares of ``month``.

    Mutation: never reading the rows in ``influence_diagonals`` fails this test.
    """
    for seed in range(12):
        rng = np.random.default_rng(seed)
        month = 1e5 * rng.integers(1, 21, size=64)
        X = pd.DataFrame({"month": month, "quarter": 3.0 * month})
        model = SuperGLM(
            family="gaussian",
            features={"month": Numeric(), "quarter": Numeric()},
            penalty=Ridge(lambda1=1.0),
        ).fit(X, rng.normal(size=64))
        spread = 10.0 * np.sum((month - month.mean()) ** 2)
        assert model.result.effective_df == pytest.approx(1.0 + spread / (spread + 1.0), abs=1e-9)
        inference = model._fit_inference_info
        assert np.sum(inference["edf1"]) == pytest.approx(1.0, abs=1e-9)


def test_smoothed_splines_on_near_copies_match_a_least_squares_solve_on_the_rows():
    """Check that smoothed splines on near-copies match a row-level least-squares influence solve.

    Across six seeds, a 150-row Gaussian fit places ``Spline(n_knots=4)`` terms with
    ``spline_penalty=1e-3`` on ``x`` and a ``1e-7`` near-copy. The reference is the column-scaled
    least-squares influence matrix of the centred rows stacked on ``penalty_factor(S)``, matching
    ``effective_df`` and summed ``edf1`` within ``1e-7``.

    Mutation: leaving ``data_rows`` out of the ``_feature_edf`` call in ``_finalise_centred``
    fails this test.
    """
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame({"x": rng.uniform(size=150)})
        X["copy"] = X["x"] + 1e-7 * rng.normal(size=150)
        y = np.sin(6.0 * X["x"]) + 0.3 * rng.normal(size=150)
        curves = {"x": Spline(n_knots=4), "copy": Spline(n_knots=4)}
        model = SuperGLM(family="gaussian", features=curves, spline_penalty=1e-3).fit(X, y)

        rows = np.column_stack([block.toarray() for block in model._dm.group_matrices])
        rows -= rows.mean(axis=0)
        penalty = _build_penalty_matrix(
            model._dm.group_matrices, model._groups, 1e-3, rows.shape[1]
        )
        root = penalty_factor(penalty)
        stacked = np.vstack((rows, root))
        size = np.linalg.norm(stacked, axis=0)
        target = np.vstack((rows, np.zeros_like(root))) / size
        influence = np.linalg.lstsq(stacked / size, target, rcond=None)[0]
        assert model.result.effective_df == pytest.approx(1.0 + np.trace(influence), abs=1e-7)
        edf1 = np.trace(2.0 * influence - influence @ influence)
        assert np.sum(model._fit_inference_info["edf1"]) == pytest.approx(edf1, abs=1e-7)


@pytest.mark.parametrize("copied", [False, True], ids=["plain", "with a copied column"])
def test_an_ordinary_penalised_fit_never_goes_back_to_its_rows(monkeypatch, copied):
    """Check that ordinary REML fits stay on the Gram route even beside a copied column.

    A 300-row Gaussian ``fit_reml`` combines a spline with a numeric column and, in the second
    case, an identical scalar multiple of it. The reference is zero calls to
    ``_influence_from_rows`` (patched to fail) and rank deficiency matching ``copied``.

    Mutation: computing ``RankDecomposition.rounding()`` from the condition number before the
    rank cut fails the copied-column case.
    """
    monkeypatch.setattr(
        "superglm.solvers.rank._influence_from_rows",
        lambda *_: pytest.fail("the rows were read"),
    )
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.uniform(size=300), "z": rng.normal(size=300)})
    if copied:
        X["copy"] = 0.3 * X["z"]
    y = np.sin(6.0 * X["x"]) + 0.3 * X["z"] + 0.3 * rng.normal(size=300)
    terms = {name: Spline(n_knots=8) if name == "x" else Numeric() for name in X}
    model = SuperGLM(family="gaussian", features=terms).fit_reml(X, y)
    solved = model.result.rank_info.augmented
    assert (solved.rank < solved.width) == copied


def test_each_edf_is_read_off_the_smaller_of_data_and_penalty():
    """Check that ``influence_diagonals`` reads each entry from the smaller of ``D`` and ``S``.

    A two-column diagonal system has ``D = I`` and ``S = diag(2**40, 2**-40)``, so the first
    entry must read from ``D`` (avoiding cancellation near 1) and the second from ``S``. The
    reference is the closed-form diagonal ``1 / (1 + diag(S))`` within ``8 * U`` relative error.

    Mutation: always reading ``S`` in ``influence_diagonals`` fails this test.
    """
    from superglm.solvers.rank import influence_diagonals

    data, penalty = np.eye(2), np.diag([2.0**40, 2.0**-40])
    split = decompose_gram(data + penalty)
    edf, _ = influence_diagonals(split, split.pseudo_inverse(), data, penalty)
    np.testing.assert_allclose(edf, 1.0 / (1.0 + np.diag(penalty)), rtol=8 * U)


@pytest.mark.parametrize(
    ("decompose", "exponent"),
    [
        (lambda rows: decompose_gram(rows.T @ rows), 0),
        (decompose_factor, 0),
        (decompose_factor, -1030),
    ],
    ids=["from the Gram", "from the rows", "from subnormal rows"],
)
def test_copies_solved_together_share_their_edf(monkeypatch, decompose, exponent):
    """Check that ``RankDecomposition.solved_shares`` splits EDF when copies are solved together.

    Representative selection is disabled on a rank-2 design with two proportional columns and one
    independent column across Gram, ordinary-row and subnormal-row (``2**-1030``, deferred
    inverse scaling) routes. The reference is ``[0.5, 0.5, 1.0]`` (``diag(M^+ M)`` in equilibrated
    coordinates) within ``16 * U`` relative error and ``rounding() < 1e-12``.

    Mutation: dropping the kept-column count check in ``solved_shares``, or squaring one basis
    instead of pairing ``solution_basis`` with ``estimable_functional_basis``, fails this test.
    """
    monkeypatch.setattr("superglm.solvers.rank._conditioned_representatives", lambda *_, **__: None)
    shared = decompose(np.ldexp(np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 1.0]]), exponent))
    assert (shared.rank, np.count_nonzero(shared.structural_aliases)) == (2, 0)
    np.testing.assert_allclose(shared.solved_shares(), [0.5, 0.5, 1.0], rtol=16 * U)
    assert shared.rounding() < 1e-12


def test_a_repair_after_the_fit_keeps_the_edf_of_a_near_copy():
    """Check that a post-fit shape repair keeps whole-number EDF and ``edf1`` beside a near-copy.

    A 200-row Poisson fit pairs an unsmoothed spline carrying ``Constraint.postfit.increasing``
    with a column and its ``1e-5`` near-copy. The reference is ``1 + rank`` for ``effective_df``
    before and after ``apply_shape_postfit`` (while predictions move), and ``rank`` for summed
    ``edf1`` within ``U / gap**2``.

    Mutation: reading ``diag(H^+ D)`` in ``_legacy_active_state`` fails this test.
    """
    rng, gap = np.random.default_rng(0), 1e-5
    X = pd.DataFrame({"x": rng.uniform(size=200), "z": rng.normal(size=200)})
    X["copy"] = X["z"] + gap * rng.normal(size=200)
    y = rng.poisson(np.exp(np.sin(6.0 * X["x"]) + 0.2 * X["z"])).astype(float)
    line = Spline(n_knots=5, constraint=Constraint.postfit.increasing)
    terms = {"x": line, "z": Numeric(), "copy": Numeric()}
    model = SuperGLM(family="poisson", features=terms, spline_penalty=0.0).fit(X, y)
    whole = 1 + model.result.rank_info.augmented.rank
    assert model.result.effective_df == whole
    before = model.predict(X)
    model.apply_shape_postfit(X)
    assert not np.allclose(model.predict(X), before)
    assert model.result.effective_df == whole
    edf1 = np.sum(model._fit_inference_info["edf1"])
    # One F leaves E^2 rounding, well under the U / gap**2 scale of pairing EDF with F^2.
    assert edf1 == pytest.approx(whole - 1, abs=U / gap**2)


def test_metrics_on_new_rows_count_a_near_copy_as_the_fit_does():
    """Check that ``metrics()`` on new rows counts an unpenalised near-copy as 1 each.

    A Poisson model with ``z`` and its ``1e-6`` near-copy is fitted on 200 rows and evaluated on
    100 held-out rows, forcing ``ModelMetrics`` to re-form the influence diagonals. The reference
    is ``[1.0, 1.0]`` for both ``edf`` and ``edf1`` in ``metrics._influence_edf``.

    Mutation: reading ``diag(H^+ D)`` in ``ModelMetrics._influence_edf`` fails this test.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"z": rng.normal(size=300)})
    X["copy"] = X["z"] + 1e-6 * rng.normal(size=300)
    y = rng.poisson(np.exp(0.2 * X["z"])).astype(float)
    train, new = X.iloc[:200], X.iloc[200:]
    model = SuperGLM(family="poisson", features={"z": Numeric(), "copy": Numeric()})
    metrics = model.fit(train, y[:200]).metrics(new, y[200:])
    for shares in metrics._influence_edf:
        np.testing.assert_array_equal(shares, [1.0, 1.0])


def test_an_unsmoothed_spline_under_a_sparse_group_lasso_is_tested_on_all_its_columns():
    """Check that smooth-term tests under ``SparseGroupLasso`` use the recorded ``edf1``.

    A 400-row Gaussian fit puts a ``sparse_group_lasso`` selection penalty with
    ``spline_penalty=0.0`` on a six-column spline driven by a sine signal. Because the quadratic
    smoothing penalty is zero, ``F = I`` on those columns, so the reference is ``ref_df == 6.0``
    and a small smooth-term Wald p-value (``wald_p < 1e-6``).

    Mutation: ignoring ``rank_info.feature_edf1`` in ``_rank_edf1`` (or omitting it in
    ``solvers/pirls.py``) fails this test.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.uniform(size=400)})
    y = np.sin(3.0 * X["x"]) + 0.7 * rng.normal(size=400)
    model = SuperGLM(
        family="gaussian",
        features={"x": Spline(n_knots=5)},
        penalty="sparse_group_lasso",
        selection_penalty=0.2,
        spline_penalty=0.0,
    ).fit(X, y)
    row = next(row for row in model.metrics(X, y)._build_coef_rows() if row.name == "x")
    assert row.ref_df == pytest.approx(6.0, abs=1e-6)
    assert row.wald_p < 1e-6
