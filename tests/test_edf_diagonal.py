"""Tests for EDF and ``edf1`` diagonals across solvers, faces, repairs and ``metrics()``.

The effective degrees of freedom (EDF) of coefficient j is entry j of ``diag(H^+ D)``, where
``D`` is the centred data Gram, ``S`` is the quadratic penalty and ``H = D + S``. Wood's
alternative EDF ``edf1`` is ``diag(2F - F^2)`` for ``F = H^+ D`` (Wood 2013, sec. 2.4). On an
active constraint face ``Z``, the face influence matrix is ``Z (Z'(D + S)Z)^+ (Z' D Z) Z'``.

These tests check that direct IRLS (including its rescaled fallback) and proximal BCD avoid
forming dense p-by-p products with ``D`` or ``S``. Unpenalised fits yield whole-number EDF,
matching ``edf1``, zero rounding and infinite AICc when no row is spare. Penalised fits try
three readings in order: formed matrices (reading each entry from the smaller of ``D`` and
``S``), through the penalty via ``M = H^+ P'`` (recording ``edf1``, keeping unpenalised
columns at 1 beside high-VIF free columns such as a claimless reference level, inflating error
by ``1 / (1 - formed)``, and skipping when ``formed >= 1`` or for copies solved together), and
the data rows and penalty root when ``edf_needs_rows`` flags ``found.rounding > 1e-5`` on a
finite total. Row routes estimate their error from their own factors (using
``RankDecomposition.inflation()`` and full-coordinate column scale on bases) and read the slope
total from generalised singular values; ``counted_parameters`` re-reads the training rows when
a fit's own rounding exceeds ``1e-6`` of AICc's spare room, and ``information_criteria`` treats
spare room at or below the carried rounding as zero. The suite also covers block-solved
(structured) fits, active constraint faces, face ``edf1`` coordinates, copies solved together,
post-fit shape repairs, editor offset refits, REML level holds, picklable ``metrics()`` and
summary rows on new data, and ``SparseGroupLasso`` smooth-term tests.
"""

import copy
import pickle
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    Constraint,
    LambdaPolicy,
    Numeric,
    Piecewise,
    PSpline,
    RandomEffect,
    Spline,
    SuperGLM,
)
from superglm.distributions import Gaussian
from superglm.editor.metrics import _compute_metrics
from superglm.editor.session import EditorSession
from superglm.inference.information import carry_estimates, counted_parameters
from superglm.links import IdentityLink
from superglm.model.state_ops import edf_from_rows, face_record_at
from superglm.penalties.group_lasso import GroupLasso
from superglm.penalties.ridge import Ridge
from superglm.solvers.centered_system import penalty_factor
from superglm.solvers.irls_direct import _build_penalty_matrix
from superglm.solvers.rank import (
    decompose_factor,
    decompose_gram,
    decompose_gram_if_authoritative,
)
from superglm.types import GroupSlice
from tests._exact_reference import rational_gram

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
    """Check that ``_feature_edf`` reads EDF and rounding without dense products on ``D`` or ``S``.

    The entries are short binary fractions, so scaling by ``2**-1030`` adds no rounding error. At
    ``2**-1030`` the unscaled inverse overflows float64, exercising the rescaled fallback off
    and on an active constraint face. The reference is the scale-1 closed-form influence diagonal
    within ``64 * U * cond(on_basis)``, scale-1 Gram ``rounding`` within ``rel=1e-6``,
    ``edf[0] == 1.0`` off a face and ``edf1 is None``.

    Mutation: replacing ``np.einsum("ij,ij->i", half, kept)`` with ``np.diag(half @ kept.T)``
    in ``influence_diagonals`` raises off a face, and replacing sparse ``lift.T @ part @ lift``
    with dense ``face.T @ part @ face`` in ``influence_diagonals`` raises on a face.
    """
    from superglm.solvers.irls_direct._finalise import _feature_edf

    face = np.eye(3)[:, 1:] if on_face else None
    rows = np.array([[1.0, 0.5, 0.25], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    data, penalty = rows.T @ rows, np.diag([0.0, 0.5, 3.0])
    gram, scaled_penalty = np.ldexp(data, exponent), np.ldexp(penalty, exponent)
    hessian = gram + scaled_penalty
    decomposition = decompose_gram_if_authoritative(
        hessian if face is None else face.T @ hessian @ face, psd_by_construction=True
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        inverse = decomposition.pseudo_inverse()
    assert np.all(np.isfinite(inverse)) == (exponent == 0)

    centered = SimpleNamespace(
        data_gram=gram.view(_RefusesProducts),
        hessian=hessian,
        penalty=scaled_penalty.view(_RefusesProducts),
    )
    edf, edf1, _, rounding = _feature_edf(
        centered, decomposition, lambda: pytest.fail("the Gram decides"), face, inverse, n=3
    )

    basis = np.eye(3) if face is None else face
    on_basis = basis.T @ (data + penalty) @ basis
    exact = np.diag(basis @ np.linalg.solve(on_basis, basis.T @ data))
    # an inverse's forward error, kappa u, on entries of order one
    np.testing.assert_allclose(edf, exact, rtol=0, atol=64 * U * np.linalg.cond(on_basis))
    solved = decompose_gram(on_basis)
    ordinary = solved.rounding(np.diag(solved.pseudo_inverse()), 3)
    assert rounding == pytest.approx(ordinary, rel=1e-6, abs=0)
    assert on_face or edf[0] == 1.0  # unpenalised column reads 1 from S with no rounding
    assert edf1 is None


@pytest.mark.parametrize(
    ("gap", "share", "exponent"),
    [(1e-4, 0.1, -503), (1e-7, 1.0, -490)],
    ids=["through the penalty", "from the rows"],
)
def test_an_overflowing_inverse_beside_a_near_copy_keeps_its_edf(gap, share, exponent):
    """Check that ``_feature_edf`` keeps accurate EDF when rescaling an overflowing inverse.

    Builds a three-column triangular factor from a 50-by-3 orthonormal matrix with a near-copy
    (gap ``1e-4`` or ``1e-7``) and diagonal penalty root, scaled by ``2**-503`` or ``2**-490``
    so ``pseudo_inverse()`` overflows and triggers the off-face rescaled fallback at ``n = 2000``
    through the penalty and from the rows. The reference is ``_exact_total`` at scale 1, with
    ``edf1`` populated and ``abs(total - exact) <= rounding < 1e-5``.

    Mutation: passing ``rows`` instead of ``scaled_rows``, or ``root`` instead of
    ``scaled_root``, to the rescaled call in ``_feature_edf`` fails its case.
    """
    from superglm.solvers.irls_direct._finalise import _feature_edf

    rows = np.linalg.qr(np.random.default_rng(0).normal(size=(50, 3)))[0]
    rows[:, 1] = rows[:, 0] + gap * rows[:, 1]
    rows = np.linalg.qr(rows, mode="r")
    root = np.diag([0.0, share * gap, 2.0])
    exact = _exact_total(rows, root)
    rows, root = np.ldexp(rows, exponent), np.ldexp(root, exponent)
    data, penalty = rows.T @ rows, root.T @ root
    centered = SimpleNamespace(
        data_gram=data, penalty=penalty, hessian=data + penalty, penalty_rows=lambda: root
    )
    solved = decompose_factor(np.vstack((rows, root)))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        inverse = solved.pseudo_inverse()
    assert not np.all(np.isfinite(inverse))

    read = _feature_edf(centered, solved, lambda: rows, None, inverse, n=2000)
    assert read.edf1 is not None
    assert abs(read.total - exact) <= read.rounding < 1e-5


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
    """Check that fits with zero AICc spare room report ``inf`` across three books.

    Trims rows to ``slopes + 3`` (intercept, ``slopes``, dispersion and 1) across 40 seeds for
    a Gaussian fit with a copied column under a ``Ridge`` selection penalty, a Gaussian fit
    with a binding increasing shape rule beside a ``1e-6`` near-copy, and a Gamma fit with a
    binding relativity cap. The reference is ``1 + slopes`` for ``effective_df``, ``slopes``
    for summed ``feature_edf`` (within ``1e-5``), ``inf`` for ``aicc``, and ``edf_rounding == 0``
    only on the two unpenalised binding-face books, across more than ten matching seeds.

    Mutation: passing ``None`` for ``data_rows`` in ``solvers/pirls.py`` fails the ridge copy
    case, and reading face entries from ``Z (Z' D Z)^+ Z' D`` instead of
    ``influence_diagonals``' face reading fails the two binding cases.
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
        assert book is _copy_under_a_ridge or model.result.edf_rounding == 0.0
    assert fits > 10


def _random_effect_beside_its_own_column(rng):
    x = np.arange(5.0)
    X = pd.DataFrame({"z": rng.permutation([0.0, 1.0, 0.0, 1.0, 0.0]), "x": x})
    X["g"] = np.where(X["z"] == 1.0, "A", "B")
    rising = Constraint.fit.increasing
    line = Piecewise([1.0], lower=0.0, upper=4.0, base=1.0, constraint=rising)
    level = RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0))
    y = -x + 3.0 * np.maximum(x - 1.0, 0.0) + 0.03 * rng.normal(size=5)
    return X, y, {"features": {"z": Numeric(), "x": line, "g": level}, "spline_penalty": 0.0}


def _curve_held_flat(rng):
    x = np.arange(5.0)
    X = pd.DataFrame({"z": rng.normal(size=5), "u": rng.normal(size=5), "x": x})
    curve = Spline(n_knots=3, constraint=Constraint.fit.increasing)
    terms = {"z": Numeric(), "u": Numeric(), "x": curve}
    return X, -x + 0.02 * rng.normal(size=5), {"features": terms, "spline_penalty": 1.0}


def _copy_beside_a_two_value_curve(rng):
    first = 5000.0 * rng.normal(size=5)
    X = pd.DataFrame(
        {"a": first, "b": 2.0 * first, "x": rng.permutation([0.0, 1.0, 0.0, 1.0, 0.0])}
    )
    terms = {"a": Numeric(), "b": Numeric(), "x": Spline(n_knots=2)}
    ridge = Ridge(lambda1=1.0, features=["b"])
    return X, rng.normal(size=5), {"features": terms, "penalty": ridge, "spline_penalty": 1.0}


@pytest.mark.parametrize(
    "book",
    [_random_effect_beside_its_own_column, _curve_held_flat, _copy_beside_a_two_value_curve],
)
def test_a_penalty_that_changes_nothing_leaves_a_whole_number_of_parameters(book):
    """Check that a penalty acting on no retained free direction leaves a whole-number EDF.

    Across 20 seeds each, three five-row Gaussian books pair two free slopes with a penalty
    that shrinks no retained direction: a fixed random effect copied by an unpenalised
    indicator beside a binding increasing piecewise line, a smoothed spline held flat by an
    increasing rule, and a ridge-penalised copy beside a two-value spline. The reference is
    ``3.0`` for ``effective_df`` within ``1e-5``, ``4.0`` for ``aic_df`` within ``1e-12``
    (intercept, two slopes and dispersion) and ``inf`` for ``aicc``.

    Mutation: setting ``Influence.total`` to ``sum(edf)`` in ``_influence_from_rows`` or
    ``influence_on_basis``, or skipping ``edf_from_rows`` in ``counted_parameters``,
    fails this test.
    """
    fits = 0
    for seed in range(20):
        X, y, spec = book(np.random.default_rng(seed))
        model = SuperGLM(family="gaussian", **spec)
        fitted = model.fit_reml(X, y) if "g" in X else model.fit(X, y)
        record = fitted.result.rank_info
        free = {_curve_held_flat: 2, _random_effect_beside_its_own_column: 4}.get(book)
        if free and (record.face is None or record.face_augmented.rank != free):
            continue
        fits += 1
        assert fitted.result.effective_df == pytest.approx(3.0, abs=1e-5)
        assert fitted.metrics(X, y).aic_df == pytest.approx(4.0, abs=1e-12)
        assert fitted.metrics(X, y).aicc == np.inf
    assert fits > 5


@pytest.mark.parametrize("from_rows", [False, True], ids=["from the Gram", "from the rows"])
def test_a_total_carries_the_rounding_of_its_own_sum(from_rows):
    """Check that a total EDF carries at least the rounding of summing its own shares.

    Across 20 seeds on both Gram and row routes, 40 diagonal columns have data roots in
    ``[0.5, 2.0]`` and penalty roots in ``[1e-4, 1e-2]``, so each share ``d / (d + s)`` sits
    within ``4e-4`` of 1 and rounding comes from summing the shares rather than inverting ``H``.
    The Gram case reads ``total`` from ``influence_diagonals`` and ``rounding`` from
    ``solved.rounding(np.diag(inverse @ penalty @ inverse), 40)``; the row case reads both from
    ``_influence_from_rows``. The reference is the exact rational sum ``sum(d / (d + s))`` in
    ``Fraction``, within ``Fraction(rounding)``.

    Mutation: leaving out ``2 * np.spacing(total)`` in ``_shared_total``, or the ``1.0`` term
    in ``solve_rounding``, fails its case.
    """
    from superglm.solvers.rank import _influence_from_rows, influence_diagonals

    for seed in range(20):
        rng = np.random.default_rng(seed)
        roots = np.array([rng.uniform(0.5, 2.0, 40), 10.0 ** rng.uniform(-4.0, -2.0, 40)])
        rows, root = np.diag(roots[0]), np.diag(roots[1])
        data, penalty = rows @ rows, root @ root
        solved = decompose_gram(data + penalty)
        inverse = solved.pseudo_inverse()
        if from_rows:
            free = np.zeros(40, dtype=bool)
            read = _influence_from_rows(rows, root, free, ~free, 40)
            total, rounding = read.total, read.rounding
        else:
            total = influence_diagonals(solved, data, penalty, 40, None, None).total
            rounding = solved.rounding(np.diag(inverse @ penalty @ inverse), 40)
        squares = [[Fraction(value) ** 2 for value in part] for part in roots]
        exact = sum(d / (d + s) for d, s in zip(*squares, strict=True))
        assert abs(Fraction(total) - exact) <= Fraction(rounding)


@pytest.mark.pins_behaviour
def test_shares_that_add_up_to_a_whole_number_leave_no_spare_row():
    """Check that summed shares equalling a whole number leave no spare row and infinite AICc.

    Across six seeds each for 4, 6, 8, 12 and 24 orthonormal centred columns on ``columns + 1``
    rows, a ``Ridge`` selection penalty gives ``q`` penalised columns shares of ``(q - 2) / q``
    each beside ``columns - q`` free columns, so ``effective_df`` is ``columns - 1`` and
    ``n - aic_df - 1`` is zero up to rounding. The reference is ``columns - 1`` for
    ``effective_df`` within ``1e-13`` and ``inf`` for ``aicc``.

    Mutation: comparing spare room with 0 instead of ``counted.rounding`` in
    ``information_criteria`` fails this test.

    Pins that when ridge shares add up to a whole number and leave no spare row, the total EDF
    matches that whole number and AICc is infinite although the summed shares miss that number
    by rounding within ``counted.rounding``.
    """
    for columns in (4, 6, 8, 12, 24):
        for seed in range(6):
            rng = np.random.default_rng(seed)
            rows, penalised = columns + 1, columns - seed % 2
            centred = np.eye(rows) - 1.0 / rows
            turn = np.linalg.qr(rng.normal(size=(columns, columns)))[0]
            names = [f"c{j}" for j in range(columns)]
            X = pd.DataFrame(np.linalg.svd(centred)[0][:, :columns] @ turn, columns=names)
            ridge = Ridge(lambda1=penalised / (penalised - 2.0) - 1.0, features=names[-penalised:])
            y = rng.normal(size=rows)
            model = SuperGLM(
                family="gaussian", features={name: Numeric() for name in names}, penalty=ridge
            ).fit(X, y)
            assert model.result.effective_df == pytest.approx(columns - 1.0, abs=1e-13)
            assert model.metrics(X, y).aicc == np.inf


@pytest.mark.parametrize("held", ["w", "g"], ids=["error in the refit", "error in the source"])
def test_a_refit_around_a_half_counted_term_keeps_an_infinite_aicc(held):
    """Check that an editor refit around a half-counted term keeps infinite AICc and rounding.

    Across twelve seeds, an eight-row Gaussian ``fit_reml`` pairs four numeric slopes with two
    fixed-penalty random effects counting 0.5 each, where ``g`` copies the heavy part of ``v``
    (scale 1,000 to 9,000) so its share carries Gram rounding near ``1e-12``. Holding either
    ``w`` (error in the refit) or ``g`` (error in the source) in the editor offset leaves
    ``8 - 7 - 1 = 0`` spare rows. The reference is ``7.0`` for ``aic_df`` within ``1e-5``,
    ``+inf`` for ``aicc``, and unchanged ``counted_parameters(...).rounding`` after a shallow
    revision via ``carry_estimates``.

    Mutation: comparing spare room with 0 in ``information_criteria`` fails the first case;
    omitting source rounding in ``carry_estimates`` fails the second.
    """
    signs = np.array([[(-1.0) ** bin(i & j).count("1") for j in range(8)] for i in range(8)])
    fixed = LambdaPolicy.fixed
    for seed in range(12):
        rng = np.random.default_rng(seed)
        heavy = float(rng.integers(1000, 9000))
        one, two, three, *rest = signs[rng.permutation(8), 1:].T
        X = pd.DataFrame(
            {"v": heavy * one + two, "g": np.where(one > 0, "A", "B")}
            | {"w": np.where(three > 0, "A", "B")}
            | {f"c{j}": column for j, column in enumerate(rest[:3])}
        )
        y = rng.normal(size=8)
        terms = {name: Numeric() for name in X if name not in ("g", "w")}
        terms["g"] = RandomEffect(lambda_policy=fixed(4.0 / (1.0 + heavy**2)))
        terms["w"] = RandomEffect(lambda_policy=fixed(4.0))
        source = SuperGLM(family="gaussian", features=terms).fit_reml(X, y)
        session = EditorSession.from_model(source, terms=[held])
        refit = session.refit_with_edited_offset(terms=[held], X=X, y=y)
        metrics = refit.metrics(X, y)
        assert metrics.aic_df == pytest.approx(7.0, abs=1e-5)
        assert np.isposinf(metrics.aicc)
        # a revision of the refit still holds the term
        revision = copy.copy(refit)
        carry_estimates(refit, revision)
        assert counted_parameters(revision).rounding == counted_parameters(refit).rounding


@pytest.mark.parametrize("held", ["w", "g"], ids=["error in the refit", "error in the source"])
def test_a_refit_around_a_held_term_keeps_a_sliver_of_spare_room(held):
    """Check that an editor refit around a held term keeps a tiny positive AICc spare room.

    Across twelve seeds, an eight-row Gaussian ``fit_reml`` pairs four numeric slopes with two
    random effects using fixed smoothing penalties: ``g`` copies the heavy part of ``v`` (scale
    1,000 to 9,000) with EDF 0.5, and ``w`` has EDF ``0.5 - spare`` (``spare = 1e-9``). Holding
    either ``w`` (error in the refit) or ``g`` (error in the source) in the editor offset
    leaves ``aic_df = 7 - spare`` and ``1e-9`` spare room on 8 rows. The reference is the
    closed-form AICc ``aic + 2 * (7 - spare) * (8 - spare) / spare`` within ``rel=1e-3``.

    Mutation: not re-reading the held term in ``carry_estimates`` fails this test.
    """
    signs = np.array([[(-1.0) ** bin(i & j).count("1") for j in range(8)] for i in range(8)])
    fixed, spare = LambdaPolicy.fixed, 1e-9
    for seed in range(12):
        rng = np.random.default_rng(seed)
        heavy = float(rng.integers(1000, 9000))
        one, two, three, *rest = signs[rng.permutation(8), 1:].T
        X = pd.DataFrame(
            {"v": heavy * one + two, "g": np.where(one > 0, "A", "B")}
            | {"w": np.where(three > 0, "A", "B")}
            | {f"c{j}": column for j, column in enumerate(rest[:3])}
        )
        y = rng.normal(size=8)
        terms = {name: Numeric() for name in X if name not in ("g", "w")}
        terms["g"] = RandomEffect(lambda_policy=fixed(4.0 / (1.0 + heavy**2)))  # counts 0.5
        terms["w"] = RandomEffect(lambda_policy=fixed(4.0 * (0.5 + spare) / (0.5 - spare)))
        source = SuperGLM(family="gaussian", features=terms).fit_reml(X, y)
        session = EditorSession.from_model(source, terms=[held])
        metrics = session.refit_with_edited_offset(terms=[held], X=X, y=y).metrics(X, y)
        by_hand = metrics.aic + 2.0 * (7.0 - spare) * (8.0 - spare) / spare
        assert metrics.aicc == pytest.approx(by_hand, rel=1e-3)


def test_a_held_factor_counts_its_empty_levels_however_it_is_read(monkeypatch):
    """Check that holding a factor in an editor offset keeps its REML held levels on row re-reads.

    A 40-row Poisson ``fit_reml`` pairs a numeric slope ``x`` and a ``Spline(n_knots=4)`` on
    ``s`` with a four-level factor ``h`` (``base="A"``) whose level ``D`` has zero response,
    putting one column under a REML level hold. Two editor refits hold ``h`` in the offset with
    ``_AICC_PRECISION`` set to ``1e-6`` (fit count) and ``0.0`` (forcing a row re-read via
    ``edf_from_rows``). The reference is one ``held_level_columns`` entry on the source fit and
    ``[3.0, 3.0]`` for ``counted_parameters(refit).held`` within ``abs=1e-9``.

    Mutation: dropping the whole-number ``np.rint`` difference in ``carry_estimates`` fails.
    """
    from superglm.inference import information

    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {"x": rng.normal(size=40), "h": list("AABBCCDD") * 5, "s": rng.uniform(size=40)}
    )
    y = rng.poisson(2.0, 40) * (X["h"] != "D").to_numpy().astype(float)
    terms = {"x": Numeric(), "h": Categorical(base="A"), "s": Spline(n_knots=4)}
    source = SuperGLM(family="poisson", features=terms).fit_reml(X, y)
    assert len(source.result.held_level_columns) == 1
    counts = []
    for precision in (1e-6, 0.0):  # as the fit read it, then from the rows
        monkeypatch.setattr(information, "_AICC_PRECISION", precision)
        session = EditorSession.from_model(source, terms=["h"])
        refit = session.refit_with_edited_offset(terms=["h"], X=X, y=y)
        counts.append(counted_parameters(refit).held)
    assert counts == pytest.approx([3.0, 3.0], abs=1e-9)


@pytest.mark.parametrize(
    ("rows", "weight", "scale", "both"),
    [(64, 16.0, 100.0, False), (64, 16.0, 100.0, True)]
    + [(1500, 1.0, 1.0, False), (1500, 1.0, 10.0, True)],
    ids=["no spare row", "a sliver", "no spare row, a large fit", "a sliver, a large fit"],
)
def test_an_aicc_on_four_new_rows_reads_what_the_fit_can_resolve(rows, weight, scale, both):
    """Check that AICc on four new rows resolves slivers and keeps zero spare room infinite.

    Across 20 seeds each, fits a Gaussian model with frequency weights on ``month`` and
    ``quarter = 3 * month`` with ``Ridge(lambda1=1.0)`` on ``quarter`` alone (slope EDF 1,
    leaving no spare row on four unit-weight new rows) or on both columns (leaving spare room
    ``1 / (1 + 10 * ss)``), at 64 rows (weight 16, month scale 100) and 1,500 rows (unit weight,
    month scale 1 when only ``quarter`` is penalised and 10 when both are). The reference is
    ``+inf`` for ``aicc`` when only ``quarter`` is penalised, and the closed-form AICc from
    ``spare = 1 / (1 + 10 * ss)`` within ``rel=1e-2`` when both are.

    Mutation: comparing spare room with 0 in ``information_criteria`` fails the zero-spare cases.
    """
    for seed in range(20):
        rng = np.random.default_rng(seed)
        month = scale * rng.integers(1, 21, rows + 4)
        X = pd.DataFrame({"month": month, "quarter": 3.0 * month})
        y, train, new = rng.normal(size=rows + 4), slice(0, rows), slice(rows, None)
        model = SuperGLM(
            family="gaussian",
            weight_semantics="frequency",
            features={"month": Numeric(), "quarter": Numeric()},
            penalty=Ridge(lambda1=1.0, features=list(X) if both else ["quarter"]),
        ).fit(X[train], y[train], sample_weight=np.full(rows, weight))
        metrics = model.metrics(X[new], y[new], sample_weight=np.ones(4))
        if not both:
            assert np.isposinf(metrics.aicc)
            continue
        squares = weight * np.sum((month[train] - month[train].mean()) ** 2)
        spare = 1.0 / (1.0 + 10.0 * squares)
        reference = metrics.aic + 2.0 * (3.0 - spare) * (4.0 - spare) / spare
        assert metrics.aicc == pytest.approx(reference, rel=1e-2)


def _amount_in_four_rows(levels, scale, rng):
    """Return a 1,200-row frame with ``levels`` zones and a scaled copy nonzero in four rows.

    Places one heavy zone (``1201 - levels`` rows) beside ``levels - 1`` single-row zones,
    with ``amount`` nonzero in four rows of the heavy zone and ``triple = 3 * amount``.
    """
    amount = np.zeros(1200)
    amount[:4] = scale * (np.array([-2.0, -1.0, 1.0, 2.0]) + 0.1 * rng.normal(size=4))
    zone = ["z000"] * (1201 - levels) + [f"z{i:03d}" for i in range(1, levels)]
    return pd.DataFrame({"zone": zone, "amount": amount, "triple": 3.0 * amount})


def test_a_wide_fit_keeps_the_edf_of_a_scaled_copy():
    """Check that a wide fit with a scaled penalised copy switches to its rows and keeps its EDF.

    Across three seeds, a 1,200-row Gaussian fit pairs 200 ``zone`` levels with ``amount``
    (scale 4,000 in four rows) and ``triple = 3 * amount`` under ``Ridge(lambda1=1.0)`` on
    ``triple`` alone. Bare ``eps`` times the variance-inflation sum sits below ``1e-5``, so
    ``_growth`` is what sends the fit to its rows. The reference is ``201.0`` for
    ``effective_df`` within ``1e-9``.

    Mutation: omitting ``_growth`` from ``solve_rounding`` keeps the fit on the Gram route and
    fails this test.
    """
    for seed in range(3):
        rng = np.random.default_rng(seed)
        X = _amount_in_four_rows(200, 4000.0, rng)
        terms = {"zone": Categorical(), "amount": Numeric(), "triple": Numeric()}
        ridge = Ridge(lambda1=1.0, features=["triple"])
        model = SuperGLM(family="gaussian", features=terms, penalty=ridge)
        model.fit(X, rng.normal(size=1200))
        assert model.result.effective_df == pytest.approx(201.0, abs=1e-9)


def test_the_total_edf_carries_at_least_its_own_error(monkeypatch):
    """Check that Gram-route fits carry a rounding estimate covering their total EDF error.

    With ``_influence_from_rows`` patched to fail, across twelve seeds fits two Gaussian books
    with whole-number EDF: ``amount`` beside ``triple = 3 * amount`` with ``Ridge(lambda1=1.0)``
    on ``triple``, alone on 1,500 rows (EDF 2) and beside 400 ``zone`` levels on 1,200 rows
    where ``amount`` is non-zero in four rows (EDF 401). The reference is zero row reads and
    ``abs(effective_df - whole) <= edf_rounding < 1e-5`` on both books.

    Mutation: leaving ``n`` out of ``_growth`` fails this test (leaving out only ``2 * rank``
    does not).
    """
    monkeypatch.setattr(
        "superglm.solvers.rank._influence_from_rows",
        lambda *_: pytest.fail("the rows were read"),
    )
    for seed in range(12):
        rng = np.random.default_rng(seed)
        amount = 10.0 ** rng.uniform(0.7, 1.2) * (3.0 + rng.normal(size=1500))
        alone = pd.DataFrame({"amount": amount, "triple": 3.0 * amount})
        for X in (alone, _amount_in_four_rows(400, 250.0, rng)):
            terms = {name: Categorical() if name == "zone" else Numeric() for name in X}
            ridge = Ridge(lambda1=1.0, features=["triple"])
            model = SuperGLM(family="gaussian", features=terms, penalty=ridge)
            result = model.fit(X, rng.normal(size=len(X))).result
            whole = 401.0 if "zone" in X else 2.0
            assert abs(result.effective_df - whole) <= result.edf_rounding < 1e-5


@pytest.mark.parametrize("near_copy", [False, True], ids=["from the Gram", "from the rows"])
@pytest.mark.parametrize("rule_in_the_fit", [False, True], ids=["repair only", "rule in the fit"])
def test_a_smoothed_total_carries_its_error_through_a_repair(rule_in_the_fit, near_copy):
    """Check that a smoothed fit carries its EDF rounding error through a post-fit shape repair.

    A 200-row Poisson fit puts ``spline_penalty=1.0`` on a ``Constraint.postfit.increasing``
    spline, with and without a binding fit-time ``Piecewise`` rule and a ``1e-6`` near-copy
    (exercising both the Gram and row routes). The reference is ``0 < result.edf_rounding < 1e-6``
    before and after ``apply_shape_postfit`` (while predictions move), a kept rank record only
    when the fit-time rule is present, ``record.edf_rounding == result.edf_rounding`` and
    ``1 + record.slope_edf == result.effective_df``.

    Mutation: dropping ``edf_rounding`` in ``influence_on_basis``,
    ``_refresh_repaired_geometry`` or the kept-record branch of ``_free_inference_info`` fails
    its case.
    """
    rng = np.random.default_rng(0)
    X, y, terms = _rule_beside_near_copies(200, rng)
    X["v"] = X["u"] + 1e-6 * rng.normal(size=200) if near_copy else rng.normal(size=200)
    if not rule_in_the_fit:
        del terms["x"]
    model = SuperGLM(family="poisson", features=terms, spline_penalty=1.0).fit(X, y)
    fitted = model.predict(X)
    assert 0.0 < model.result.edf_rounding < 1e-6
    model.apply_shape_postfit(X)
    assert not np.allclose(model.predict(X), fitted)
    assert 0.0 < model.result.edf_rounding < 1e-6
    record = model.result.rank_info
    assert (record is not None) == rule_in_the_fit
    assert record is None or record.edf_rounding == model.result.edf_rounding
    assert record is None or 1.0 + record.slope_edf == model.result.effective_df


@pytest.mark.parametrize("on_face", [False, True], ids=["free", "on a face"])
def test_an_edf_read_through_the_penalty_is_exact_beside_free_copies(on_face):
    """Check that reading EDF through the penalty stays accurate beside near-copied free columns.

    Starting from a 50-by-4 orthonormal matrix, columns 0 and 1 are unpenalised and ``1e-6``
    apart, while columns 2 and 3 are correlated and orthogonal to them with penalty
    ``diag(0, 0, 1, 4)``; the face case embeds them in five coordinates with coordinate 0 held
    at 0 and the penalised pair rotated by a 2-by-2 orthogonal matrix. Evaluated at ``n = 2000``
    without row factors, first-pass VIF rounding exceeds ``1e-5``, sending both cases of
    ``influence_diagonals`` through ``_influence_through_penalty``. The reference is ``1.0`` on
    each free copy (and ``0.0`` on the held coordinate on a face) alongside ``diag(F)`` and
    ``diag(2F - F^2)`` from the isolated 2-by-2 solve on the penalised pair (rotated on a face),
    matching ``edf``, ``edf1`` and ``total`` within ``atol=1e-10`` with ``rounding < 1e-9``.

    Mutation: skipping ``_influence_through_penalty`` in ``influence_diagonals``, or leaving
    ``edf1`` as ``None``, fails this test.
    """
    from superglm.solvers.rank import influence_diagonals

    rng = np.random.default_rng(0)
    rows = np.linalg.qr(rng.normal(size=(50, 4)))[0]
    rows[:, 1] = rows[:, 0] + 1e-6 * rows[:, 1]
    rows[:, 2:] = rows[:, 2:] @ np.array([[1.0, 0.6], [0.0, 0.8]])
    root = np.diag([0.0, 0.0, 1.0, 2.0])
    data, penalty = rows.T @ rows, root**2
    solved = decompose_gram(data + penalty)
    pair = np.linalg.solve(data[2:, 2:] + penalty[2:, 2:], data[2:, 2:])
    exact = np.r_[1.0, 1.0, np.diag(pair)], np.r_[1.0, 1.0, np.diag(2.0 * pair - pair @ pair)]
    if on_face:
        turn = np.linalg.qr(rng.normal(size=(2, 2)))[0]
        face = np.zeros((5, 4))
        face[1:3, :2], face[3:, 2:] = np.eye(2), turn
        # the same fit in coordinates turned back by the face
        influence = turn @ pair @ turn.T
        exact = (
            np.r_[0.0, 1.0, 1.0, np.diag(influence)],
            np.r_[0.0, 1.0, 1.0, np.diag(2.0 * influence - influence @ influence)],
        )
        on_face = root @ np.linalg.pinv(face)
        data, penalty = (face @ part @ face.T for part in (data, penalty))
        read = influence_diagonals(solved, data, penalty, 2000, None, lambda: on_face, face=face)
    else:
        read = influence_diagonals(solved, data, penalty, 2000, None, lambda: root)
    assert solved.rounding(np.diag(solved.pseudo_inverse()), 2000) > 1e-5
    np.testing.assert_allclose(read.edf, exact[0], atol=1e-10)
    np.testing.assert_allclose(read.edf1, exact[1], atol=1e-10)
    assert abs(read.total - np.sum(exact[0])) <= 1e-10
    assert read.rounding < 1e-9


def _exact_total(rows, root):
    """Return ``tr((R'R + P'P)^-1 R'R)`` in exact rational arithmetic via Gauss-Jordan."""
    exact = [[[Fraction(float(value)) for value in row] for row in part] for part in (rows, root)]
    data, penalty = (rational_gram(part, [Fraction(1)] * len(part)) for part in exact)
    size = len(data)
    table = [[a + b for a, b in zip(*pair, strict=True)] for pair in zip(data, penalty)]
    table = [[*left, *right] for left, right in zip(table, data, strict=True)]
    for i in range(size):
        table[i] = [value / table[i][i] for value in table[i]]
        for k in range(size):
            if k != i:
                lead = table[k][i]
                table[k] = [a - lead * b for a, b in zip(table[k], table[i], strict=True)]
    return float(sum(table[i][size + i] for i in range(size)))


def test_an_edf_read_through_a_coupled_penalty_carries_its_error():
    """Check that reading EDF through a coupled penalty carries an error covering its total.

    Across 20 seeds, builds a six-column design from a 50-by-6 orthonormal basis where a
    difference penalty couples five columns while sparing their sum, and that sum nearly copies
    a free column (gap ``1e-3``). Evaluated at ``n = 2000`` without row factors so
    ``influence_diagonals`` reads through ``_influence_through_penalty``, the reference is
    ``_exact_total(rows, root)`` with ``edf1`` populated and
    ``abs(total - exact) <= rounding < 1e-5``.

    Mutation: forming ``H^+ P'`` as ``pseudo_inverse() @ root.T`` instead of ``solve(root.T)``
    in ``_influence_through_penalty`` fails this test.
    """
    from superglm.solvers.rank import influence_diagonals

    for seed in range(20):
        # five overlapping columns beside a free near-copy of their sum, which the penalty spares
        basis = np.linalg.qr(np.random.default_rng(seed).normal(size=(50, 6)))[0]
        spared = basis[:, :1] + 1e-3 * basis[:, 5:]
        steps = basis[:, 1:5] @ np.diff(np.eye(5), axis=0)
        rows = np.linalg.qr(np.hstack((basis[:, :1], 0.2 * spared - steps)), mode="r")
        root = 30.0 * np.hstack((np.zeros((4, 1)), np.diff(np.eye(5), axis=0)))
        data, penalty = rows.T @ rows, root.T @ root
        solved = decompose_gram(data + penalty)
        read = influence_diagonals(solved, data, penalty, 2000, None, lambda: root)
        assert read.edf1 is not None  # read through the penalty
        assert abs(read.total - _exact_total(rows, root)) <= read.rounding < 1e-5


def test_an_error_estimate_grows_as_the_matrix_loses_its_last_digits():
    """Check that through-the-penalty rounding inflates by ``1 / (1 - formed)``.

    Evaluates ``_influence_through_penalty`` on a six-row, three-column penalised Gram at
    ``formed`` in ``(0.0, 0.5, 0.9)``. The reference is rounding ratios ``[2.0, 10.0]`` against
    the ``formed = 0.0`` baseline.

    Mutation: dropping the ``1 / (1 - formed)`` factor in ``_influence_through_penalty`` fails
    this test.
    """
    from superglm.solvers.rank import _influence_through_penalty

    rows, root = np.random.default_rng(0).normal(size=(6, 3)), np.diag([1.0, 2.0, 3.0])
    solved, whole = decompose_gram(rows.T @ rows + root.T @ root), np.ones(3)
    sure, half, tenth = (
        _influence_through_penalty(solved, root, whole, 6, formed).rounding
        for formed in (0.0, 0.5, 0.9)
    )
    assert [half / sure, tenth / sure] == pytest.approx([2.0, 10.0])


@pytest.mark.parametrize("on_basis", [False, True], ids=["in one block", "on a basis"])
def test_an_error_read_from_the_rows_grows_with_their_number(on_basis):
    """Check that row-route rounding estimates scale linearly with the row count ``n``.

    Evaluates ``_influence_from_rows`` and ``influence_on_basis`` on a six-row, three-column
    penalised factor at ``n = 10**6`` and ``n = 10**9`` (where the growth term dominates the
    spacing of the total). The reference is ``rounding(10**9) / rounding(10**6) == 1000`` within
    ``rel=1e-2``.

    Mutation: omitting ``_growth`` in ``_shared_total``, or passing ``1`` instead of ``n`` to
    ``_shared_total`` in ``_influence_from_rows`` or ``influence_on_basis``, fails its case.
    """
    from superglm.solvers.rank import _influence_from_rows, influence_on_basis

    rows, root = np.random.default_rng(0).normal(size=(6, 3)), np.diag([1.0, 2.0, 3.0])
    scale = np.linalg.norm(np.vstack((rows, root)), axis=0)

    def rounding(n):
        if on_basis:
            return influence_on_basis(rows, root, np.eye(3), scale, n).rounding
        free = np.zeros(3, dtype=bool)
        return _influence_from_rows(rows, root, free, ~free, n).rounding

    # past the spacing of the total, a thousand times the rows carry a thousand times the error
    assert rounding(10**9) / rounding(10**6) == pytest.approx(1e3, rel=1e-2)


def test_a_reference_level_without_claims_does_not_send_a_fit_to_its_rows(monkeypatch):
    """Check that a claimless reference level does not send a penalised fit to its rows.

    A 1,600-row Poisson fit pairs 400 ``zone`` levels (reference level ``z000`` without claims,
    so its near-zero working weight makes the other zones look like copies of the intercept)
    with a smoothed ``Spline(n_knots=6)`` (``spline_penalty=1.0``), with
    ``_influence_from_rows`` patched to fail. Because the zones carry no penalty, reading
    through ``_influence_through_penalty`` (``M = H^+ P'``) keeps their EDF at 1 and leaves the
    spline to set the rounding. The reference is zero row reads, first-pass VIF rounding
    ``solved.rounding(np.diag(solved.pseudo_inverse()), 1600) > 1e-5``, and carried
    ``edf_rounding < 1e-9``.

    Mutation: skipping the through-the-penalty reading in ``influence_diagonals`` sends the fit
    to ``_influence_from_rows`` and fails this test.
    """
    monkeypatch.setattr(
        "superglm.solvers.rank._influence_from_rows",
        lambda *_: pytest.fail("the rows were read"),
    )
    rng = np.random.default_rng(0)
    zone = np.r_[np.arange(400), rng.integers(0, 400, 1200)]
    y = np.where(zone == 0, 0, rng.poisson(1.0, 1600)).astype(float)
    X = pd.DataFrame({"zone": [f"z{i:03d}" for i in zone], "x": rng.uniform(size=1600)})
    terms = {"zone": Categorical(base="z000"), "x": Spline(n_knots=6)}
    model = SuperGLM(family="poisson", features=terms, spline_penalty=1.0).fit(X, y)
    solved = model.result.rank_info.augmented
    assert solved.rounding(np.diag(solved.pseudo_inverse()), 1600) > 1e-5
    assert model.result.edf_rounding < 1e-9


def test_half_shares_beside_a_near_copy_leave_no_spare_row():
    """Check that half-counted columns beside a near-copy leave no spare row and infinite AICc.

    Across 60 seeds, a five-row Gaussian fit pairs an unpenalised column ``u`` with
    ``a = k * u + small`` (``k`` up to ``3e5``) and ``b``, both under ``Ridge(lambda1=2.0)`` so
    each counts 0.5 once ``u`` is projected out and ``n - aic_df - 1`` is zero up to rounding
    covered by ``edf_rounding``. The reference is ``3.0`` for ``effective_df`` within ``1e-5``
    and ``+inf`` for ``aicc``.

    Mutation: using a fixed ``4 * eps * size`` cut instead of ``counted.rounding`` in
    ``information_criteria`` fails this test.
    """
    for seed in range(60):
        rng = np.random.default_rng(seed)
        order = rng.permutation(5)
        u = np.array([-1.0, -1.0, 1.0, 1.0, 0.0])[order]
        a = np.array([1.0, -1.0, 0.0, 0.0, 0.0])[order]
        b = np.array([0.0, 0.0, 1.0, -1.0, 0.0])[order]
        X = pd.DataFrame({"u": u, "a": 1000.0 * rng.integers(30, 300) * u + a, "b": b})
        ridge = Ridge(lambda1=2.0, features=["a", "b"])
        terms = {name: Numeric() for name in X}
        model = SuperGLM(family="gaussian", features=terms, penalty=ridge)
        model.fit(X, rng.normal(size=5))
        assert model.result.effective_df == pytest.approx(3.0, abs=1e-5)
        assert np.isposinf(model.metrics(X, rng.normal(size=5)).aicc)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("ridge", [None, 2.0**-48], ids=["whole count", "a tiny ridge"])
def test_a_sliver_above_the_rounding_the_count_carries_keeps_its_aicc(ridge):
    """Check that spare room above the carried EDF rounding keeps its finite AICc.

    A four-row Gaussian fit has spare room ``2**-49`` exactly, either unpenalised with
    frequency weights ``(1, 1, 1, 1 + 2**-49)`` (``edf_rounding == 0.0``) or under
    ``Ridge(lambda1=2**-48)``. The reference is the closed-form ``aic + 24 * 2**49`` within
    ``rel=1e-9``.

    Mutation: using a fixed ``4 * eps * size`` cut in ``information_criteria`` fails both
    cases.

    Pins that positive spare room ``2**-49`` above the carried EDF rounding error keeps its
    finite AICc, both unpenalised and under a tiny ridge.
    """
    X, y = pd.DataFrame({"a": [-1.0, 0.0, 0.0, 1.0]}), np.array([0.3, -1.1, 0.4, 0.9])
    if ridge is None:
        options, weights = {"weight_semantics": "frequency"}, np.array([1.0, 1.0, 1.0, 1 + 2**-49])
    else:
        options, weights = {"penalty": Ridge(lambda1=ridge)}, None
    model = SuperGLM(family="gaussian", features={"a": Numeric()}, **options)
    metrics = model.fit(X, y, sample_weight=weights).metrics(X, y, sample_weight=weights)
    assert metrics.aicc == pytest.approx(metrics.aic + 24.0 * 2.0**49, rel=1e-9)


def test_a_timestamp_beside_a_random_effect_keeps_its_aicc():
    """Check that a Unix timestamp beside a block-solved random effect keeps its AICc.

    Across three seeds, a balanced Gaussian ``fit_reml`` pairs a 60-level ``RandomEffect``
    (three readings per device, fixed smoothing penalty ``3.0``, on the ``structured`` backend)
    with an integer ``time`` column in seconds, fitted unshifted and shifted by a Unix epoch
    (1,767,225,600). The reference is the balanced closed form
    ``2 + (levels - 2) / 2 + share / (1 + share)`` for ``effective_df`` within ``rel=1e-10``
    (``share`` being the within-device share of ``time``'s variance), together with the
    unshifted fit's finite ``aicc`` within ``rel=1e-9`` and ``edf_rounding`` within ``rel=1e-3``.

    Mutation: measuring ``edf_rounding`` on raw column sizes in ``_structured.py`` inflates
    rounding to about 750 on 148 spare rows, making ``aicc`` infinite and failing this test.
    """
    levels, each = 60, 3
    device = np.repeat(np.arange(levels), each)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        time = rng.integers(0, 60, device.size).astype(float)
        y = rng.normal(size=levels)[device] + 0.05 * time + rng.normal(size=device.size)
        within = time - np.repeat(time.reshape(-1, each).mean(axis=1), each)
        share = (within @ within) / np.sum((time - time.mean()) ** 2)
        counted = 2.0 + 0.5 * (levels - 2) + share / (1.0 + share)
        aicc, rounding = [], []
        for epoch in (0.0, 1_767_225_600.0):
            X = pd.DataFrame({"device": device.astype(str), "time": time + epoch})
            effect = RandomEffect(lambda_policy=LambdaPolicy.fixed(float(each)))
            terms = {"time": Numeric(), "device": effect}
            model = SuperGLM(family="gaussian", features=terms).fit_reml(X, y)
            assert model.result.direct_backend == "structured"
            assert model.result.effective_df == pytest.approx(counted, rel=1e-10)
            aicc.append(model.metrics(X, y).aicc)
            rounding.append(model.result.edf_rounding)
        assert np.isfinite(aicc[0])
        assert aicc[1] == pytest.approx(aicc[0], rel=1e-9)
        assert rounding[1] == pytest.approx(rounding[0], rel=1e-3)


@pytest.mark.parametrize("tiny", [False, True], ids=["whole count", "a sliver"])
def test_a_fit_solved_in_blocks_carries_its_rounding(monkeypatch, tiny):
    """Check that block-solved (structured) fits carry EDF rounding and expand small slivers.

    Across odd level counts from 33 to 73, a balanced Gaussian ``fit_reml`` with two rows per
    level fits a ``RandomEffect`` at fixed penalty ``2.0`` (whole ``aic_df``, leaving zero spare
    room) or ``2**-38`` (tiny positive sliver), verifying ``direct_backend == "structured"``.
    The reference is ``abs(effective_df + 1 - counted) <= edf_rounding``, ``+inf`` for ``aicc``
    in the whole-count case, closed-form AICc within ``rel=1e-2`` in the sliver case, and
    ``edf_from_rows`` returning ``None`` once ``_WIDEST_EXPANDED`` sits below ``p``.

    Mutation: recording ``edf_rounding = 0.0`` on structured fits fails the whole-count case;
    never expanding a small structured fit in ``edf_from_rows`` fails the sliver case.
    """
    from superglm.model import state_ops

    for levels in range(33, 75, 2):
        rng = np.random.default_rng(levels)
        X = pd.DataFrame({"g": rng.permutation(np.repeat(np.arange(levels), 2)).astype(str)})
        y = rng.normal(size=len(X))
        # balanced, so each of the levels - 1 slopes counts 2 / (2 + penalty)
        penalty = 2.0**-38 if tiny else 2.0
        effect = RandomEffect(lambda_policy=LambdaPolicy.fixed(penalty))
        model = SuperGLM(family="gaussian", features={"g": effect}).fit_reml(X, y)
        assert model.result.direct_backend == "structured"
        counted = 2.0 + (levels - 1) * 2.0 / (2.0 + penalty)
        assert abs(model.result.effective_df + 1.0 - counted) <= model.result.edf_rounding
        size = round(counted) + 1
        metrics = model.metrics(X[:size], y[:size])
        if not tiny:
            assert np.isposinf(metrics.aicc)
            continue
        spare = (levels - 1) * penalty / (2.0 + penalty)
        by_hand = metrics.aic + 2.0 * counted * (counted + 1.0) / spare
        assert metrics.aicc == pytest.approx(by_hand, rel=1e-2)
        monkeypatch.setattr(state_ops, "_WIDEST_EXPANDED", levels - 1)
        assert state_ops.edf_from_rows(model) is None
        monkeypatch.undo()


def test_a_fit_solved_in_blocks_measures_its_error_as_a_dense_one_does():
    """Check that a structured nested-block fit computes ``edf_rounding`` as a dense solve does.

    A 400-row Gaussian ``fit_reml`` pairs two fixed-penalty ``RandomEffect`` terms (60 levels
    at lambda 50 and 6 levels at lambda 200) on the ``structured`` backend, placing level
    penalties on the large block and a border penalty on the small one. The reference is
    ``solve_rounding`` on ``diag((X_c' X_c + S)^-1)`` paired with ``diag(X_c' X_c + S)`` from the
    dense design, matching ``edf_rounding`` within ``rel=1e-6``.

    Mutation: taking raw column sizes or omitting the smoothing penalty in ``_structured.py``
    fails this test.
    """
    from superglm.solvers.rank import solve_rounding

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"many": rng.integers(0, 60, 400), "few": rng.integers(0, 6, 400)}).astype(str)
    effects = {"many": 50.0, "few": 200.0}
    terms = {
        name: RandomEffect(lambda_policy=LambdaPolicy.fixed(penalty))
        for name, penalty in effects.items()
    }
    model = SuperGLM(family="gaussian", features=terms).fit_reml(X, rng.normal(size=400))
    assert model.result.direct_backend == "structured"
    rows = model._dm.toarray()
    penalty = np.concatenate([np.full(g.size, effects[g.feature_name]) for g in model._groups])
    centred = rows - rows.mean(axis=0)
    spread = np.diag(np.linalg.inv(centred.T @ centred + np.diag(penalty)))
    inflation = float(spread @ (np.sum(centred**2, axis=0) + penalty))
    expected = solve_rounding(inflation, rows.shape[1], 400)
    assert model.result.edf_rounding == pytest.approx(expected, rel=1e-6, abs=0)


def test_an_error_read_on_vanishing_weights_stays_finite():
    """Check that a constraint face's EDF error estimate stays finite and unchanged at ``2**-518``.

    Calls ``influence_on_basis`` at ``n = 40`` on a 20-by-3 normal data factor, diagonal
    quadratic penalty root ``diag(0, 1, 2, 3)``, active constraint face ``eye(4)[:, 1:]`` and
    full-coordinate ``scale``, scaling every row, the penalty root and ``scale`` by ``2**-518``
    (where the face's inverse overflows float64). The reference is the same read at scale 1,
    matching ``total`` within ``rel=1e-12`` and positive finite ``rounding`` within ``rel=1e-6``.

    Mutation: taking the rounding from ``pseudo_inverse()`` instead of
    ``RankDecomposition.inflation()`` fails this test.
    """
    from superglm.solvers.rank import influence_on_basis

    rng = np.random.default_rng(0)
    rows, root, face = rng.normal(size=(20, 3)), np.diag([0.0, 1.0, 2.0, 3.0]), np.eye(4)[:, 1:]
    scale = np.r_[0.0, np.linalg.norm(np.vstack((rows, root[:, 1:])), axis=0)]

    def read(exponent):
        parts = (np.ldexp(part, exponent) for part in (rows, root))
        return influence_on_basis(*parts, face, np.ldexp(scale, exponent), 40)

    # rows scaled by sqrt(2**-1036): the face's inverse overflows, its EDF does not
    ordinary, vanishing = read(0), read(-518)
    assert vanishing.total == pytest.approx(ordinary.total, rel=1e-12)
    assert 0.0 < vanishing.rounding == pytest.approx(ordinary.rounding, rel=1e-6, abs=0)


def test_an_edf_is_read_again_only_above_what_a_summary_shows():
    """Check that ``edf_needs_rows`` triggers only above ``_EDF_ROUNDING`` on a finite total.

    Evaluates ``edf_needs_rows`` at ``total = 5.0`` across roundings ``1e-13``, ``9e-6`` and
    ``2e-5``, and at ``(rounding=inf, total=nan)``. The reference is ``[False, False, True]``
    on the finite totals and ``False`` on the non-finite total.

    Mutation: moving ``_EDF_ROUNDING`` ten times either way, or dropping the ``isfinite`` check
    in ``edf_needs_rows``, fails this test.
    """
    from superglm.solvers.rank import Influence, edf_needs_rows

    def reads(rounding, total):
        return edf_needs_rows(Influence(np.zeros(1), None, total, rounding))

    assert [reads(rounding, 5.0) for rounding in (1e-13, 9e-6, 2e-5)] == [False, False, True]
    assert not reads(np.inf, np.nan)


def test_only_an_aicc_its_count_cannot_settle_reads_the_rows(monkeypatch):
    """Check that ``counted_parameters`` re-reads training rows only when AICc precision needs it.

    Spying on ``edf_from_rows``, fits a 1,200-row Gaussian model on ``month`` and
    ``quarter = 3 * month`` with ``Ridge(lambda1=1.0)``. Checks full-data ``metrics()`` (zero
    row reads), four-row ``metrics()`` (one row read and closed-form AICc within ``rel=1e-6``),
    direct ``counted_parameters`` calls at spare rooms ``1e7 * own``, ``1e5 * own`` and
    ``-1e5 * own`` (``False``, ``True``, ``True``), working weights a millionth of the fit's
    making the second reading refuse so ``fit`` stays ``effective_df``, a released design
    (``_dm = None``) falling back to ``effective_df``, and a ``GroupLasso(lambda1=1e9)`` fit with
    all slopes zero returning ``None`` from ``edf_from_rows``.

    Mutation: always reading the rows, never reading them, raising ``_AICC_PRECISION`` to
    ``1e-4``, or omitting the whole-number check, released-design guard or no-active-slopes guard
    in ``edf_from_rows`` fails this test.
    """
    from superglm.inference import information
    from superglm.model import state_ops

    asked = []

    def spied(model):
        asked.append(model)
        return edf_from_rows(model)

    monkeypatch.setattr(information, "edf_from_rows", spied)
    rng = np.random.default_rng(0)
    month = np.tile(np.arange(1.0, 11.0), 120)
    X = pd.DataFrame({"month": month, "quarter": 3.0 * month})
    y = rng.normal(size=1200)
    terms = {name: Numeric() for name in X}
    model = SuperGLM(family="gaussian", features=terms, penalty=Ridge(lambda1=1.0)).fit(X, y)
    new = X.iloc[:4]
    assert np.isfinite(model.metrics(X, y).aicc) and not asked
    kept = model.metrics(new, y[:4])
    spare = 1.0 / (1.0 + 10.0 * np.sum((month - month.mean()) ** 2))
    by_hand = kept.aic + 2.0 * (3.0 - spare) * (4.0 - spare) / spare
    assert kept.aicc == pytest.approx(by_hand, rel=1e-6)
    assert len(asked) == 1
    own, taken = model.result.edf_rounding, counted_parameters(model).aic_df + 1.0
    for spare, again in ((1e7 * own, False), (1e5 * own, True), (-1e5 * own, True)):
        asked.clear()
        counted_parameters(model, taken + spare)
        assert bool(asked) == again
    # working weights a millionth of the fit's make edf_from_rows refuse, keeping effective_df
    with monkeypatch.context() as patched:
        rescaled = state_ops._solver_space_working_weights(model) * 1e-6
        patched.setattr(state_ops, "_solver_space_working_weights", lambda model: rescaled)
        assert counted_parameters(model, 4).fit == model.result.effective_df
    asked.clear()
    # without its design the model keeps the total the fit read
    model._dm = None
    assert counted_parameters(model, 4).fit == model.result.effective_df
    assert len(asked) == 1
    empty = SuperGLM(family="gaussian", features=terms, penalty=GroupLasso(lambda1=1e9)).fit(X, y)
    assert not np.any(empty.result.beta)
    assert edf_from_rows(empty) is None


@pytest.mark.parametrize("on_face", [False, True], ids=["free", "on a face"])
def test_an_aicc_with_a_sliver_of_spare_room_is_accurate(on_face):
    """Check that AICc stays accurate for a tiny positive sliver off and on an active face.

    Across 20 seeds each, a four-row Gaussian fit leaves a tiny positive AICc denominator: off
    a face via ``Ridge(lambda1=1.0)`` on ``month`` (scale ``1e3``) and ``quarter = 3 * month``
    (``spare = 1 / (1 + 10 * ss)``), and on a binding face via a balanced two-level
    ``RandomEffect`` at tiny fixed penalty beside a ``Piecewise`` line held flat by
    ``Constraint.fit.increasing`` (``spare = tiny / (2 + tiny)``). The reference is the
    closed-form AICc within ``rel=1e-4`` across ``metrics()``, ``summary()`` and the editor's
    ``_compute_metrics``.

    Mutation: ignoring ``sharp`` off or on a face, or calling ``counted_parameters`` without
    ``size`` in ``metrics()``, ``summary()`` or the editor, fails this test.
    """
    ridge, rise = Ridge(lambda1=1.0), Constraint.fit.increasing
    for seed in range(20):
        order = np.random.default_rng(seed).permutation(20)[:4]
        y = np.array([0.3, -0.1, 0.4, 0.2])
        if on_face:  # the rule holds the line flat, so the random effect alone counts
            X = pd.DataFrame({"g": np.where(np.argsort(order) % 2, "A", "B"), "x": np.arange(4.0)})
            tiny = 1e-8 * (1.0 + order[0])
            line = Piecewise([1.0], lower=0.0, upper=3.0, base=0.0, constraint=rise)
            terms = {"g": RandomEffect(lambda_policy=LambdaPolicy.fixed(tiny)), "x": line}
            y = y - 5.0 * X["x"].to_numpy()
            model = SuperGLM(family="gaussian", features=terms).fit_reml(X, y)
            spare = tiny / (2.0 + tiny)
        else:
            month = 1000.0 * order
            X = pd.DataFrame({"month": month, "quarter": 3.0 * month})
            terms = {name: Numeric() for name in X}
            model = SuperGLM(family="gaussian", features=terms, penalty=ridge).fit(X, y)
            spare = 1.0 / (1.0 + 10.0 * np.sum((month - month.mean()) ** 2))
        assert (model.result.rank_info.face is not None) == on_face
        metrics = model.metrics(X, y)
        counted = 3.0 - spare
        by_hand = metrics.aic + 2.0 * counted * (counted + 1.0) / spare
        assert metrics.aicc == pytest.approx(by_hand, rel=1e-4)
        assert model.summary()._info["aicc"] == pytest.approx(by_hand, rel=1e-4)
        in_editor = _compute_metrics(model, X, y, np.ones(4), None)
        assert in_editor["aicc"] == pytest.approx(by_hand, rel=1e-4)


def test_near_copies_are_seen_where_a_condition_estimate_misses_them():
    """Check that ridge-penalised copies are caught even when a condition estimate misses them.

    Across twelve seeds, a 240-row Gaussian fit pairs 24 ``zone`` levels and an orthogonal
    unpenalised ``bonus`` column with ``month`` (scale ``2e4`` to ``5.5e4``) and
    ``quarter = 3 * month`` under ``Ridge(lambda1=1.0)``, where LAPACK's lower-bound Cholesky
    condition estimate falls far below the pair's true conditioning. The reference is the
    closed-form ``25 + spread / (spread + 1)`` for ``effective_df`` within ``1e-9``, where
    ``spread`` is ten times the centred sum of squares of ``month``.

    Mutation: computing ``RankDecomposition.rounding`` from ``pre_truncation_condition`` fails
    this test.
    """
    zones = 24
    for seed in range(12):
        unit = float(np.random.default_rng(seed).integers(20000, 55000))
        month = np.tile(np.arange(1.0, 11.0) * unit, zones)
        X = pd.DataFrame(
            {"month": month, "bonus": np.tile([1.0, -1.0, *[0.0] * 6, -1.0, 1.0], zones)}
        )
        X["quarter"], X["zone"] = 3.0 * month, np.repeat(np.arange(zones), 10).astype(str)
        model = SuperGLM(
            family="gaussian",
            features={**{name: Numeric() for name in X}, "zone": Categorical()},
            penalty=Ridge(lambda1=1.0, features=["month", "quarter"]),
        ).fit(X, np.random.default_rng(seed).normal(size=len(X)))
        spread = 10.0 * np.sum((month - month.mean()) ** 2)
        whole = zones + 1.0  # intercept, 23 zones and the bonus
        assert model.result.effective_df == pytest.approx(whole + spread / (spread + 1.0), abs=1e-9)


@pytest.mark.pins_behaviour
def test_an_aicc_that_is_large_but_finite_stays_finite():
    """Check that positive spare room well above rounding noise keeps a finite AICc.

    A four-row Gaussian fit with ``Ridge(lambda1=2**-24)`` has positive spare room near
    ``2**-25`` (well above ``counted.rounding``), giving an AICc around ``8e8``. The reference
    is the closed-form AICc from the slope EDF ``2 / (2 + 2**-24)`` within ``rel=1e-6``.

    Mutation: raising the spare-room cut in ``information_criteria`` above ``2**-25``, or
    rounding EDF to fewer than eight decimals, fails this test.

    Pins that positive spare room well above the carried EDF rounding error keeps its finite
    AICc.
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


def test_a_large_amount_beside_its_own_multiple_counts_once():
    """Check that a heavy repeated column beside its penalised multiple skips straight to rows.

    Across six seeds, builds a 50,000-row book where ``insured`` is ``2.5e7`` on nine in ten
    rows and a scaled multiple on the rest, paired with ``yearly = 12 * insured`` under
    ``Ridge(lambda1=1000.0)`` on ``yearly`` alone so first-pass rounding exceeds 1. The
    reference is ``effective_df == 2.0`` within ``1e-5``, covered by ``edf_rounding``.

    Mutation: reading through ``_influence_through_penalty`` where ``formed >= 1`` fails this
    test.
    """
    for seed in range(6):
        rng = np.random.default_rng([86, seed])
        usual = rng.random(50_000) < 0.9
        insured = 2.5e7 * np.where(usual, 1.0, rng.choice([0.4, 2.0, 4.0], 50_000))
        X = pd.DataFrame({"insured": insured, "yearly": 12.0 * insured})
        ridge, terms = Ridge(lambda1=1000.0, features=["yearly"]), {name: Numeric() for name in X}
        model = SuperGLM(family="gaussian", features=terms, penalty=ridge)
        result = model.fit(X, rng.normal(size=50_000)).result
        assert result.effective_df == pytest.approx(2.0, abs=1e-5)
        assert abs(result.effective_df - 2.0) <= result.edf_rounding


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


def test_copies_solved_together_under_a_penalty_count_once():
    """Check that penalised copies solved together take the row route and count as one slope.

    Across 20 seeds, a 64-row Gaussian fit pairs three proportional columns (``a``, ``2 * a``
    and ``3 * a``) with ``Ridge(lambda1=1.0)`` on the third only, hitting spectral solves that
    share the effect across columns on more than five seeds. The reference is ``2.0`` for
    ``effective_df`` within ``1e-9`` (intercept plus one slope) and ``1.0`` for summed ``edf1``
    within ``1e-7``.

    Mutation: keeping copies solved together on the Gram route in ``influence_diagonals``
    (skipping ``influence_on_basis``) fails this test.
    """
    shared = 0
    for seed in range(20):
        first = (1.03e7 / 8.0) * np.random.default_rng(seed).normal(size=64)
        X = pd.DataFrame({"a": first, "b": 2.0 * first, "c": 3.0 * first})
        model = SuperGLM(
            family="gaussian",
            features={name: Numeric() for name in X},
            penalty=Ridge(lambda1=1.0, features=["c"]),
        ).fit(X, np.random.default_rng(seed + 100).normal(size=64))
        solved = model.result.rank_info.augmented
        shared += solved.rank != np.count_nonzero(~solved.structural_aliases)
        assert model.result.effective_df == pytest.approx(2.0, abs=1e-9)
        assert np.sum(model._fit_inference_info["edf1"]) == pytest.approx(1.0, abs=1e-7)
    assert shared > 5


def test_metrics_on_other_rows_share_a_near_copy_with_its_random_effect():
    """Check that ``ModelMetrics`` re-reads rows when evaluating a near-copy random effect.

    Across twelve seeds, an eight-row Gaussian ``fit_reml`` from orthogonal sign columns pairs
    numeric ``v = heavy * one + two`` (``heavy`` in ``1e6`` to ``9e6``) and ``c`` with a
    two-level ``RandomEffect`` copying ``one`` at fixed lambda ``4 / (1 + heavy**2)`` so it
    counts 0.5. Evaluated on reversed rows via ``metrics()``, the reference is ``2.5`` for
    summed ``edf`` in ``_influence_edf`` within ``1e-5``.

    Mutation: passing ``4.0 * W`` instead of ``W`` to ``_centred_rows`` in
    ``ModelMetrics._reformed_covariance`` fails this test.
    """
    signs = np.array([[(-1.0) ** bin(i & j).count("1") for j in range(8)] for i in range(8)])
    for seed in range(12):
        rng = np.random.default_rng(seed)
        heavy = float(rng.integers(1_000_000, 9_000_000))
        one, two, three, *_ = signs[rng.permutation(8), 1:].T
        X = pd.DataFrame({"v": heavy * one + two, "g": np.where(one > 0, "A", "B"), "c": three})
        half = RandomEffect(lambda_policy=LambdaPolicy.fixed(4.0 / (1.0 + heavy**2)))
        terms = {"v": Numeric(), "c": Numeric(), "g": half}
        model = SuperGLM(family="gaussian", features=terms).fit_reml(X, rng.normal(size=8))
        edf, _ = model.metrics(X.iloc[::-1], rng.normal(size=8))._influence_edf
        assert np.sum(edf) == pytest.approx(2.5, abs=1e-5)


def test_free_near_copies_beside_half_shares_carry_their_rounding():
    """Check that free near-copies coupled to penalised half-shares carry their row rounding.

    Across 20 seeds, an eight-row Gaussian fit from orthogonal sign columns pairs unpenalised
    ``u`` (scale ``1e5`` to ``9e5``) and near-copy ``v = u + two`` with two other free columns
    and two columns under ``Ridge(lambda1=8.0)`` counting 0.5 each (``effective_df = 6``,
    leaving ``8 - 7 - 1 = 0`` spare rows). The reference is
    ``abs(effective_df - 6.0) <= edf_rounding < 1e-5`` and ``+inf`` for ``aicc``.

    Mutation: leaving the free columns out of ``lost`` in ``_influence_from_rows`` fails this
    test.
    """
    signs = np.array([[(-1.0) ** bin(i & j).count("1") for j in range(8)] for i in range(8)])
    for seed in range(20):
        rng = np.random.default_rng(seed)
        one, two, three, four, *rest = signs[rng.permutation(8), 1:].T
        heavy = float(rng.integers(100_000, 900_000)) * one
        X = pd.DataFrame({"u": heavy, "v": heavy + two, "a": two + three, "b": four})
        X[["c", "d"]] = np.column_stack(rest[:2])
        ridge, y = Ridge(lambda1=8.0, features=["a", "b"]), rng.normal(size=8)
        terms = {name: Numeric() for name in X}
        model = SuperGLM(family="gaussian", features=terms, penalty=ridge).fit(X, y)
        assert abs(model.result.effective_df - 6.0) <= model.result.edf_rounding < 1e-5
        assert np.isposinf(model.metrics(X, y).aicc)


@pytest.mark.parametrize("copied", [False, True], ids=["full rank", "a copied column"])
@pytest.mark.parametrize("decompose", [decompose_gram, decompose_factor])
def test_variance_inflation_matches_the_inverse_the_solve_uses(decompose, copied):
    """Check that ``RankDecomposition.inflation()`` matches the solve's equilibrated inverse.

    Decomposes a 12-by-4 design with column scales ``(1, 1e-3, 50, 2)`` via both
    ``decompose_gram`` and ``decompose_factor``, full rank and with column 3 copied as
    ``3 * col 0`` (where representative selection stores a Cholesky triangle alongside
    ``solution_basis`` and ``retained_values``). The reference is rank deficiency matching
    ``copied`` and ``diag(pseudo_inverse()) * column_scale**2`` within ``rtol=1e-10``.

    Mutation: reading the spectral basis in ``RankDecomposition.inflation()`` where the solve
    uses its Cholesky triangle fails this test.
    """
    rows = np.random.default_rng(0).normal(size=(12, 4)) * np.array([1.0, 1e-3, 50.0, 2.0])
    if copied:
        rows[:, 3] = 3.0 * rows[:, 0]
    solved = decompose(rows.T @ rows if decompose is decompose_gram else rows)
    assert (solved.rank < 4) == copied
    plain = np.diag(solved.pseudo_inverse()) * solved.column_scale**2
    np.testing.assert_allclose(solved.inflation(), plain, rtol=1e-10)


def test_an_unpenalised_face_needs_no_inverse(monkeypatch):
    """Check that ``influence_diagonals`` on a face skips ``pseudo_inverse()`` when unpenalised.

    Passes a full-rank three-column Gram embedded in four coordinates with zero penalty to
    ``influence_diagonals`` with ``face`` while ``RankDecomposition.pseudo_inverse`` is patched
    to fail. The reference is ``edf == [0.0, 1.0, 1.0, 1.0]``, ``total == 3.0`` and
    ``rounding == 0.0``.

    Mutation: dropping the early return for an unpenalised face in ``influence_diagonals`` raises.
    """
    from superglm.solvers.rank import RankDecomposition, influence_diagonals

    face, data = np.eye(4)[:, 1:], np.eye(3) + 0.5
    solved = decompose_gram(data)
    monkeypatch.setattr(RankDecomposition, "pseudo_inverse", lambda _: pytest.fail("inverted"))
    data = face @ data @ face.T
    read = influence_diagonals(solved, data, np.zeros((4, 4)), 10, None, None, face=face)
    assert (list(read.edf), read.total, read.rounding) == ([0.0, 1.0, 1.0, 1.0], 3.0, 0.0)


def test_copies_solved_together_carry_the_rounding_of_their_scale():
    """Check that copies solved together carry rounding measured on their full-column scale.

    Across 40 seeds, a five-row Gaussian fit pairs proportional unpenalised copies ``a`` (scale
    around ``3e7``) and ``b = 2 * a`` with ``c = a + half`` and ``d`` under ``Ridge(lambda1=2)``
    (each counting 0.5, leaving ``effective_df = 3`` and ``5 - 4 - 1 = 0`` spare rows), hitting
    shared solves on more than five seeds. The reference is
    ``abs(effective_df - 3.0) <= edf_rounding`` and ``+inf`` for ``aicc``.

    Mutation: measuring basis rounding on each basis column's own length instead of full-column
    ``scale`` in ``influence_on_basis`` fails this test.
    """
    shared = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        order = rng.permutation(5)
        u = np.array([-1.0, -1.0, 1.0, 1.0, 0.0])[order]
        half = np.array([1.0, -1.0, 0.0, 0.0, 0.0])[order]
        other = np.array([0.0, 0.0, 1.0, -1.0, 0.0])[order]
        heavy = float(rng.integers(28_000_000, 31_000_000)) * u
        X = pd.DataFrame({"a": heavy, "b": 2.0 * heavy, "c": heavy + half, "d": other})
        ridge, y = Ridge(lambda1=2.0, features=["c", "d"]), rng.normal(size=5)
        terms = {name: Numeric() for name in X}
        model = SuperGLM(family="gaussian", features=terms, penalty=ridge).fit(X, y)
        solved = model.result.rank_info.augmented
        if solved.rank == np.count_nonzero(~solved.structural_aliases):
            continue
        shared += 1
        assert abs(model.result.effective_df - 3.0) <= model.result.edf_rounding
        assert np.isposinf(model.metrics(X, y).aicc)
    assert shared > 5


def _least_squares_shares(model, rows, weights, face=None):
    """Return reference slope EDF and ``edf1`` totals via column-scaled ``lstsq`` on the rows.

    Weights and centres ``rows`` by ``weights``, builds ``penalty_factor(S)`` for ``model``'s
    smoothing penalty, projects both onto ``face`` when given, and returns
    ``(tr(F), tr(2F - F^2))``.
    """
    rows = np.sqrt(weights)[:, None] * (rows - np.average(rows, axis=0, weights=weights))
    penalty = _build_penalty_matrix(
        model._dm.group_matrices, model._groups, model.lambda2, rows.shape[1]
    )
    root = penalty_factor(penalty)
    if face is not None:
        rows, root = rows @ face, root @ face
    stacked = np.vstack((rows, root))
    size = np.linalg.norm(stacked, axis=0)
    target = np.vstack((rows, np.zeros_like(root))) / size
    influence = np.linalg.lstsq(stacked / size, target, rcond=None)[0]
    return np.trace(influence), np.trace(2.0 * influence - influence @ influence)


def test_smoothed_splines_on_near_copies_match_a_least_squares_solve_on_the_rows():
    """Check that smoothed splines on near-copies match a row-level least-squares influence solve.

    Across six seeds, a 150-row Gaussian fit places ``Spline(n_knots=4)`` terms with
    ``spline_penalty=1e-3`` on ``x`` and a ``1e-7`` near-copy. The reference is the column-scaled
    least-squares influence matrix of the centred rows stacked on ``penalty_factor(S)``, matching
    ``effective_df`` and summed ``edf1`` within ``1e-5``.

    Mutation: passing rows at four times the working weights to ``_feature_edf`` in
    ``_finalise_centred`` fails this test.
    """
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame({"x": rng.uniform(size=150)})
        X["copy"] = X["x"] + 1e-7 * rng.normal(size=150)
        y = np.sin(6.0 * X["x"]) + 0.3 * rng.normal(size=150)
        curves = {"x": Spline(n_knots=4), "copy": Spline(n_knots=4)}
        model = SuperGLM(family="gaussian", features=curves, spline_penalty=1e-3).fit(X, y)

        rows = np.column_stack([block.toarray() for block in model._dm.group_matrices])
        edf, edf1 = _least_squares_shares(model, rows, np.ones(150))
        assert model.result.effective_df == pytest.approx(1.0 + edf, abs=1e-5)
        assert np.sum(model._fit_inference_info["edf1"]) == pytest.approx(edf1, abs=1e-5)


def test_a_binding_rule_beside_heavy_rows_keeps_its_edf():
    """Check that a binding shape rule beside heavy rows keeps accurate face EDF.

    Across twelve seeds, an 80-row Gaussian fit with frequency weights ``1e13`` on ``x < 0.3``
    and ``1.0`` elsewhere fits an increasing ``PSpline(n_knots=5)`` that binds on the heavy
    region. The reference is ``1 + edf`` from ``_least_squares_shares`` on the face within
    ``1e-5``.

    Mutation: measuring ``reach`` on a face by ``decomposition.column_scale`` instead of
    ``|Z|' scale`` in ``influence_diagonals`` fails this test.
    """
    for seed in range(12):
        rng = np.random.default_rng(seed)
        x = np.sort(rng.uniform(size=80))
        weights = np.where(x < 0.3, 1e13, 1.0)
        y = np.where(x < 0.3, -x, 6.0 * (x - 0.3)) + 0.05 * rng.normal(size=80)
        curve = PSpline(n_knots=5, constraint=Constraint.fit.increasing)
        model = SuperGLM(
            family="gaussian", weight_semantics="frequency", features={"x": curve}
        ).fit(pd.DataFrame({"x": x}), y, sample_weight=weights)
        face = model.result.rank_info.face
        rows = np.column_stack([block.toarray() for block in model._dm.group_matrices])
        edf, _ = _least_squares_shares(model, rows, weights, face)
        assert model.result.effective_df == pytest.approx(1.0 + edf, abs=1e-5)


@pytest.mark.parametrize("copied", [False, True], ids=["plain", "with a copied column"])
def test_an_ordinary_penalised_fit_never_goes_back_to_its_rows(monkeypatch, copied):
    """Check that ordinary REML fits stay on the Gram route even beside a copied column.

    A 300-row Gaussian ``fit_reml`` combines a spline with a numeric column and, in the second
    case, an identical scalar multiple of it. The reference is zero calls to
    ``_influence_from_rows`` (patched to fail) and rank deficiency matching ``copied``.

    Mutation: computing ``RankDecomposition.rounding`` from ``pre_truncation_condition`` instead
    of the solved block's inverse diagonal fails the copied-column case.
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


@pytest.mark.parametrize("on_face", [False, True], ids=["free", "on a face"])
def test_each_edf_is_read_off_the_smaller_of_data_and_penalty(on_face):
    """Check that each EDF entry uses the smaller of ``D`` and ``S``, free or on a face.

    A three-column Gram pairs two unpenalised near-copies (gap ``1e-6 / 3``) with one heavily
    penalised column (``S = 2**40 D``); the face case embeds those three columns in four
    coordinates with column 0 held at 0. The reference is ``0.0`` on the held coordinate,
    ``1.0`` on both unpenalised columns, and ``1 / (1 + 2**40)`` within ``8 * U`` relative
    error on the heavily penalised column.

    Mutation: always reading ``D``, or always reading ``S``, in ``influence_diagonals`` fails
    its case.
    """
    from superglm.solvers.rank import influence_diagonals

    data = np.array([[1.0, 1.0, 0.0], [1.0, 1.0 + 1e-6 / 3.0, 0.0], [0.0, 0.0, 1.0]])
    penalty = np.diag([0.0, 0.0, 2.0**40])
    split = decompose_gram(data + penalty)
    if on_face:
        face = np.eye(4)[:, 1:]
        data, penalty = (face @ part @ face.T for part in (data, penalty))
        held, *edf = influence_diagonals(split, data, penalty, 2000, None, None, face=face).edf
        assert held == 0.0
    else:
        edf, *_ = influence_diagonals(split, data, penalty, 2000, None, None)
    np.testing.assert_array_equal(edf[:2], 1.0)
    assert edf[2] == pytest.approx(1.0 / (1.0 + 2.0**40), rel=8 * U, abs=0)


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
    """Check that ``solved_shares`` splits EDF when copies are solved together.

    Representative selection is disabled on a rank-2 design with two proportional columns and
    one independent column across Gram, ordinary-row and subnormal-row (``2**-1030``, deferred
    inverse scaling) routes. The reference is ``[0.5, 0.5, 1.0]`` (``diag(M^+ M)`` in
    equilibrated coordinates) within ``16 * U`` relative error and, when unscaled,
    ``rounding(np.diag(pseudo_inverse()), 2) < 1e-12``.

    Mutation: dropping the kept-column count check in ``solved_shares``, or omitting
    ``column_scale`` or ``equilibrated_solution_basis`` in ``equilibrated_basis``, fails this
    test.
    """
    monkeypatch.setattr("superglm.solvers.rank._conditioned_representatives", lambda *_, **__: None)
    shared = decompose(np.ldexp(np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 1.0]]), exponent))
    assert (shared.rank, np.count_nonzero(shared.structural_aliases)) == (2, 0)
    np.testing.assert_allclose(shared.solved_shares(), [0.5, 0.5, 1.0], rtol=16 * U)
    if not exponent:
        assert shared.rounding(np.diag(shared.pseudo_inverse()), 2) < 1e-12


def test_a_repair_after_the_fit_keeps_the_edf_of_a_near_copy():
    """Check that a post-fit repair keeps whole-number EDF and ``edf1`` beside a near-copy.

    A 200-row Poisson fit pairs an unsmoothed spline carrying ``Constraint.postfit.increasing``
    with a column and its ``1e-5`` near-copy. The reference is ``1 + rank`` for
    ``effective_df`` before and after ``apply_shape_postfit`` (while predictions move), and
    ``rank`` for summed ``edf1``.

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
    assert np.sum(model._fit_inference_info["edf1"]) == whole - 1


def _rule_beside_near_copies(rows, rng):
    x = rng.uniform(0.0, 5.0, size=rows)
    X = pd.DataFrame({"u": rng.normal(size=rows), "x": x, "w": rng.uniform(size=rows)})
    X["v"] = X["u"] + 1e-5 * rng.normal(size=rows)
    y = rng.poisson(np.exp(0.8 - 0.3 * x + 0.5 * np.maximum(x - 2.0, 0.0) + np.sin(6.0 * X["w"])))
    line = Piecewise([2.0], lower=0.0, upper=5.0, base=2.0, constraint=Constraint.fit.increasing)
    curve = Spline(n_knots=5, constraint=Constraint.postfit.increasing)
    return X, y.astype(float), {"u": Numeric(), "v": Numeric(), "x": line, "w": curve}


def test_a_binding_rule_leaves_every_count_a_whole_number():
    """Check that an unpenalised binding-face fit keeps every EDF count at a whole number.

    A 300-row Poisson dataset (200 training, 100 held-out) pairs ``u`` and a ``1e-5`` near-copy
    ``v`` with a binding increasing ``Piecewise`` line and an unsmoothed ``Spline`` carrying
    ``Constraint.postfit.increasing``. The reference is ``1 + face_augmented.rank`` for
    ``effective_df`` (strictly equal) and for ``rank_info.total_edf``, ``1 + sum(group_edf)``,
    ``1 + sum(edf1)`` and held-out ``1 + sum(edf)`` and ``1 + sum(edf1)`` (within
    ``rtol=1e-14``), both before and after ``apply_shape_postfit``.

    Mutation: reading face entries from ``Z (Z' D Z)^+ Z' D`` instead of ``influence_diagonals``'
    face reading, or summing ``inference["edf"]`` for ``effective_df`` in
    ``_refresh_repaired_geometry``, fails this test.
    """
    X, y, terms = _rule_beside_near_copies(300, np.random.default_rng(0))
    model = SuperGLM(family="poisson", features=terms, spline_penalty=0.0).fit(X[:200], y[:200])
    whole = 1 + model.result.rank_info.face_augmented.rank

    def counts():
        record, held_out = model.result.rank_info, model.metrics(X[200:], y[200:])
        yield record.total_edf
        yield 1.0 + sum(record.group_edf.values())
        yield 1.0 + np.sum(model._fit_inference_info["edf1"])
        for shares in held_out._influence_edf:
            yield 1.0 + np.sum(shares)

    assert model.result.effective_df == whole
    np.testing.assert_allclose(list(counts()), whole, rtol=1e-14)
    model.apply_shape_postfit(X[:200])
    assert model.result.effective_df == whole
    np.testing.assert_allclose(list(counts()), whole, rtol=1e-14)


def test_metrics_on_new_rows_count_a_near_copy_as_the_fit_does():
    """Check that ``metrics()`` and summary rows on new data count a near-copy as 1 and pickle.

    A Poisson model with ``z`` and its ``1e-6`` near-copy is fitted on 200 rows and evaluated
    on 100 held-out rows, forcing ``ModelMetrics`` to re-form its influence diagonals. The
    reference is ``[1.0, 1.0]`` for both ``edf`` and ``edf1`` in ``metrics._influence_edf`` and
    for the non-intercept rows of ``metrics._build_coef_rows()``, identical ``leverage`` after
    a pickle round trip, and ``_influence_edf`` within ``atol=1e-3`` when a saved metrics
    object omits ``_reformed_influence``.

    Mutation: reading ``diag(H^+ D)`` in ``ModelMetrics._influence_edf``, skipping
    ``_influence_edf`` in ``ModelMetrics._build_coef_rows``, storing a closure on
    ``_reformed_influence``, or breaking the fallback when ``_reformed_influence`` is absent
    fails this test.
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
    assert [row.edf for row in metrics._build_coef_rows() if row.name != "Intercept"] == [1.0, 1.0]
    saved = pickle.loads(pickle.dumps(metrics))
    np.testing.assert_array_equal(saved.leverage, metrics.leverage)
    # Simulate a saved metrics object that omits ``_reformed_influence``.
    del saved.__dict__["_reformed_influence"], saved.__dict__["_influence_edf"]
    np.testing.assert_allclose(saved._influence_edf, metrics._influence_edf, atol=1e-3)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("copied", [False, True], ids=["no data", "a copy"])
def test_a_column_that_adds_nothing_counts_nothing_beside_a_binding_rule(copied):
    """Check that a zero-data or copied column beside a binding shape rule counts as 0 EDF.

    A 200-row Poisson fit with zero ``sample_weight`` on every fifth row pairs a binding
    increasing ``Piecewise`` line, a ``Spline(n_knots=5)`` and a numeric column ``u`` with a
    second numeric column ``z``. In "no data", ``z`` is non-zero only on those zero-weight rows;
    in "a copy", ``z`` is a copy of ``u``. Both cases run unpenalised (``spline_penalty=0.0``)
    and smoothed (``spline_penalty=1.0``), and evaluate ``metrics()`` on the first 120 rows. The
    reference is a present face, ``group_edf["z"] == 0.0``, ``effective_df == 1 + sum(group_edf)``
    within ``1e-9``, and ``[0.0, 0.0]`` for ``z``'s ``edf`` and ``edf1`` in ``_influence_edf``.

    Mutation: in ``influence_diagonals``, omitting ``active`` from ``whole`` fails "no data"
    (``z`` counts 1), and dropping ``copied`` fails "a copy" (``z`` counts 1, so the per-term
    EDFs add up to one more than the total).

    Pins zero EDF beside a binding shape rule for a column non-zero only on zero-weight rows or
    copied from another column, unpenalised or smoothed, in the fit and in ``metrics()``, with
    the per-term EDFs still adding up to the total.
    """
    X, y, terms = _rule_beside_near_copies(200, np.random.default_rng(0))
    blank = np.where(np.arange(200) % 5 == 0, 1.0, 0.0)
    weights = 1.0 - blank
    X["z"] = X["u"] if copied else blank
    terms = {"x": terms["x"], "w": Spline(n_knots=5), "u": Numeric(), "z": Numeric()}
    for smoothing in (0.0, 1.0):
        model = SuperGLM(family="poisson", features=terms, spline_penalty=smoothing)
        record = model.fit(X, y, sample_weight=weights).result.rank_info
        assert record.face is not None
        assert record.group_edf["z"] == 0.0
        counted = 1.0 + sum(record.group_edf.values())
        assert model.result.effective_df == pytest.approx(counted, abs=1e-9)
        new = slice(0, 120)
        held_out = model.metrics(X[new], y[new], sample_weight=weights[new])
        assert [part[-1] for part in held_out._influence_edf] == [0.0, 0.0]


@pytest.mark.parametrize("rule_in_the_fit", [False, True], ids=["repair only", "rule in the fit"])
def test_a_repair_with_no_row_to_spare_keeps_an_infinite_aicc(rule_in_the_fit):
    """Check that a post-fit repair with no spare row keeps whole-number EDF and infinite AICc.

    Across 30 seeds, a Poisson ``fit_reml`` with ``slopes + 2`` rows (so ``n - EDF - 1 = 0``)
    pairs an indicator ``x`` (1 slope), a two-level ``RandomEffect`` at fixed lambda 1 copying
    ``x`` (0 EDF), an unsmoothed ``Spline(n_knots=2)`` with ``Constraint.postfit.increasing``
    (3 slopes), and in the second case an increasing ``Piecewise`` line on ``v`` (2 slopes)
    that does not bind. After ``apply_shape_postfit``, the reference is a kept rank record only
    in the second case, ``effective_df`` within ``1e-5`` of a whole number (and of
    ``1 + slopes`` when unbound) and ``aicc == inf`` on more than five repaired seeds.

    Mutation: recording ``edf_rounding = 0.0`` in ``state_ops._free_inference_info`` or
    ``state_ops.face_record_at``, or passing ``None`` for ``rows`` in
    ``state_ops._legacy_active_state``, fails its case.
    """
    slopes, repaired = 6 if rule_in_the_fit else 4, 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.uniform(size=(slopes + 2, 2)), columns=["v", "w"])
        X["x"] = rng.permutation(np.arange(slopes + 2) % 2.0)
        X["g"] = np.where(X["x"] == 1.0, "A", "B")
        y = rng.poisson(np.exp(2.0 + X["v"] - np.sin(6.0 * X["w"]))).astype(float)
        repair, fixed = Constraint.postfit.increasing, LambdaPolicy.fixed
        curve = Spline(n_knots=2, constraint=repair, lambda_policy=fixed(0.0))
        terms = {"x": Numeric(), "g": RandomEffect(lambda_policy=fixed(1.0)), "w": curve}
        if rule_in_the_fit:
            rise = Constraint.fit.increasing
            terms["v"] = Piecewise([0.5], lower=0.0, upper=1.0, base=0.5, constraint=rise)
        model = SuperGLM(family="poisson", features=terms).fit_reml(X, y)
        fitted = model.predict(X)
        model.apply_shape_postfit(X)
        record = model.result.rank_info
        if np.allclose(model.predict(X), fitted):
            continue
        assert (record is not None) == rule_in_the_fit
        counted = model.result.effective_df  # whole where the rule binds, too
        assert counted == pytest.approx(np.rint(counted), abs=1e-5)
        if record and record.face is not None:
            continue
        repaired += 1
        assert counted == pytest.approx(1 + slopes, abs=1e-5)
        assert model.metrics(X, y).aicc == np.inf
    assert repaired > 5


def test_a_refit_around_a_held_term_keeps_an_infinite_aicc():
    """Check that an editor refit around a held factor with no spare row keeps infinite AICc.

    Across twelve seeds (skipping rank-deficient designs), a ten-row Gaussian ``fit_reml``
    pairs three numeric slopes and a five-level factor ``h`` with a two-level ``RandomEffect``
    at fixed lambda ``1e-6`` copying ``i`` (0 EDF). An editor refit holds ``h`` in its offset
    (4 EDF unseen by the refit's solver), so ``aic_df`` is 9 (4 refit, 4 held and 1 dispersion)
    and ``10 - 9 - 1 = 0``. The reference is ``9.0`` for ``aic_df`` within ``1e-12`` and
    ``inf`` for ``aicc``.

    Mutation: skipping ``edf_from_rows`` in ``counted_parameters`` (or omitting
    ``size`` in ``ModelMetrics._counted``) keeps the refit on the Gram route and fails this
    test.
    """
    fixed = LambdaPolicy.fixed(1e-6)
    for seed in range(12):
        rng = np.random.default_rng(seed)
        i = rng.permutation(np.arange(10) % 2.0)
        X = pd.DataFrame({"i": i, "a": rng.normal(size=10), "b": rng.normal(size=10)})
        X["h"] = np.array(list("PQRST"))[rng.permutation(np.arange(10) % 5)]
        X["g"] = np.where(i == 1.0, "A", "B")
        design = np.column_stack((np.ones(10), X[["i", "a", "b"]], pd.get_dummies(X["h"])))
        if np.linalg.matrix_rank(design.astype(float)) < 8:
            continue
        terms = {name: Numeric() for name in ("i", "a", "b")}
        terms |= {"g": RandomEffect(lambda_policy=fixed), "h": Categorical()}
        y = rng.normal(size=10)
        model = SuperGLM(family="gaussian", features=terms).fit_reml(X, y)
        session = EditorSession.from_model(model, terms=["h"])
        refit = session.refit_with_edited_offset(terms=["h"], X=X, y=y)
        metrics = refit.metrics(X, y)
        assert metrics.aic_df == pytest.approx(9.0, abs=1e-12)
        assert metrics.aicc == np.inf


def test_a_repair_beside_held_levels_keeps_an_infinite_aicc():
    """Check that a repair beside REML held levels keeps infinite AICc when no row is spare.

    Across 30 seeds, a nine-row Poisson ``fit_reml`` has three claimless factor levels held by
    a REML level hold (3 EDF) beside five free parameters: intercept, indicator ``x``, a
    two-level ``RandomEffect`` at fixed lambda 1 copying ``x`` (0 EDF), and an unsmoothed
    ``Spline(n_knots=2)`` carrying ``Constraint.postfit.increasing`` (3 slopes). After
    ``apply_shape_postfit``, ``n - 8 - 1 = 0``, while the free solve counts only 4 slopes. The
    reference is ``8.0`` for ``effective_df`` within ``1e-5`` and ``inf`` for ``aicc`` on more
    than five repaired seeds.

    Mutation: recording ``edf_rounding = 0.0`` in ``state_ops._free_inference_info``, or passing
    ``None`` for ``rows`` in ``state_ops._legacy_active_state``, fails this test.
    """
    repaired, fixed = 0, LambdaPolicy.fixed
    for seed in range(30):
        rng = np.random.default_rng(seed)
        x = np.r_[rng.permutation(np.arange(6) % 2.0), 1.0, 1.0, 0.0]
        X = pd.DataFrame({"w": rng.uniform(size=9), "x": x, "h": list("AAAAAABCD")})
        X["g"] = np.where(x == 1.0, "A", "B")
        claims = rng.poisson(np.exp(2.0 - np.sin(6.0 * X["w"][:6]))) + 1.0
        curve = Spline(
            n_knots=2, constraint=Constraint.postfit.increasing, lambda_policy=fixed(0.0)
        )
        terms = {"x": Numeric(), "g": RandomEffect(lambda_policy=fixed(1.0)), "w": curve}
        terms["h"] = Categorical(base="A")
        y = np.r_[claims, np.zeros(3)]
        model = SuperGLM(family="poisson", features=terms).fit_reml(X, y)
        fitted = model.predict(X)
        try:
            model.apply_shape_postfit(X)
        except ValueError:  # the repair found no intercept on this seed
            continue
        if np.allclose(model.predict(X), fitted):
            continue
        repaired += 1
        assert model.result.effective_df == pytest.approx(8.0, abs=1e-5)
        assert model.metrics(X, y).aicc == np.inf
    assert repaired > 5


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("rule_in_the_fit", [False, True], ids=["repair only", "rule in the fit"])
def test_a_repair_still_counts_a_level_the_fit_holds(rule_in_the_fit):
    """Check that a post-fit repair keeps a level's EDF under a REML level hold.

    A 400-row Poisson ``fit_reml`` has a three-level factor with no claims in Z (held out of
    the solve, its 1 added back) and a smoothed ``Constraint.postfit.increasing`` curve; in
    the second case a piecewise line has a non-binding fit-time rule so the repair keeps the
    rank record. After ``apply_shape_postfit``, ``effective_df`` must be 1 above that fit
    and repair without Z's rows, within ``1e-3`` (each search stops at its own smoothing).

    Mutation: not adding the held levels' share to ``slope_edf`` in ``count_held_levels``,
    or reading ``effective_df`` in ``_refresh_repaired_geometry`` from the rank record's
    own total, leaves it one parameter short and fails.

    Pins held-level EDF after post-fit repair, whether the rank record is kept or dropped.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(size=(400, 2)), columns=["v", "w"])
    X["g"] = rng.choice(list("ABZ"), 400)
    eta = 0.5 + X["v"] + np.sin(6.0 * X["w"])
    y = np.where(X["g"] == "Z", 0.0, rng.poisson(np.exp(eta)))
    counted = []
    for rows in (np.ones(400, dtype=bool), (X["g"] != "Z").to_numpy()):
        curve = Spline(n_knots=5, constraint=Constraint.postfit.increasing)
        terms = {"g": Categorical(base="A"), "w": curve}
        if rule_in_the_fit:
            rise = Constraint.fit.increasing
            terms["v"] = Piecewise([0.5], lower=0.0, upper=1.0, base=0.5, constraint=rise)
        model = SuperGLM(family="poisson", features=terms).fit_reml(X[rows], y[rows])
        model.apply_shape_postfit(X[rows])
        assert (model.result.rank_info is not None) == rule_in_the_fit
        counted.append(model.result.effective_df)
    assert counted[0] == pytest.approx(counted[1] + 1.0, abs=1e-3)


@pytest.mark.parametrize("rule_in_the_fit", [False, True], ids=["repair only", "rule in the fit"])
def test_smoothed_near_copies_keep_their_edf_on_new_rows_and_after_a_repair(rule_in_the_fit):
    """Check that smoothed near-copies keep their EDF on new rows and after a post-fit repair.

    Across six seeds, a 250-row Poisson dataset (150 training, 100 held-out) puts smoothed
    ``Spline(n_knots=4)`` terms (``spline_penalty=1e-3``) on ``x`` and a ``1e-7`` near-copy, a
    third curve on ``w`` carrying ``Constraint.postfit.increasing``, and a fourth column ``v``
    fitted in the second case as an increasing ``Piecewise`` line that does not bind so the
    repair keeps the rank record and routes through ``state_ops.face_record_at``. The reference
    is ``_least_squares_shares`` on the corresponding rows and working weights, matching
    held-out summed ``edf`` and ``edf1``, and post-repair ``effective_df`` and summed ``edf1``,
    within ``1e-5`` with ``edf_rounding < 1e-5``.

    Mutation: passing ``4.0 * W`` instead of ``W`` to ``_centred_rows`` in
    ``ModelMetrics._reformed_covariance``, or to ``_data_rows`` in
    ``state_ops._legacy_active_state`` or ``state_ops.face_record_at``, fails its case.
    """
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame({"x": rng.uniform(size=250), "w": rng.uniform(size=250)})
        X["copy"] = X["x"] + 1e-7 * rng.normal(size=250)
        X["v"] = rng.uniform(size=250)
        eta = 1.0 + np.sin(6.0 * X["x"]) + np.sin(6.0 * X["w"]) + 2.0 * X["v"]
        y = rng.poisson(np.exp(eta)).astype(float)
        rising = Spline(n_knots=4, constraint=Constraint.postfit.increasing)
        curves = {"x": Spline(n_knots=4), "copy": Spline(n_knots=4), "w": rising}
        if rule_in_the_fit:  # holds without binding, so the repair keeps the rank record
            slope = Constraint.fit.increasing
            curves["v"] = Piecewise([0.5], lower=0.0, upper=1.0, base=0.5, constraint=slope)
        model = SuperGLM(family="poisson", features=curves, spline_penalty=1e-3)
        train, new = X.iloc[:150], X.iloc[150:]
        held_out = model.fit(train, y[:150]).metrics(new, y[150:])
        rows, weights, *_ = held_out._active_info
        shares = _least_squares_shares(model, rows.toarray(), weights)
        assert [np.sum(part) for part in held_out._influence_edf] == pytest.approx(shares, abs=1e-5)

        fitted = model.predict(train)
        model.apply_shape_postfit(train)
        assert not np.allclose(model.predict(train), fitted)
        assert (model.result.rank_info is not None) == rule_in_the_fit
        assert model.result.edf_rounding < 1e-5
        rows = np.column_stack([block.toarray() for block in model._dm.group_matrices])
        inference = model._fit_inference_info
        edf, edf1 = _least_squares_shares(model, rows, inference["W"])
        assert model.result.effective_df == pytest.approx(1.0 + edf, abs=1e-5)
        assert np.sum(inference["edf1"]) == pytest.approx(edf1, abs=1e-5)


@pytest.mark.pins_behaviour
def test_a_smoothed_fit_on_a_rule_reads_its_total_and_its_entries_alike():
    """Check that a smoothed binding-face fit agrees between its slope total and EDF entries.

    A 200-row Poisson fit pairs ``u`` and a ``1e-6`` near-copy ``v`` beside a binding
    increasing ``Piecewise`` line and a smoothed ``Spline(n_knots=5)`` (penalty ``1.0``),
    routing the face EDF to ``influence_on_basis``. The reference is a present face, a
    fractional ``effective_df`` (between 0.1 and 0.9 past its whole part), and ``effective_df``
    (from generalised singular values) matching ``1 + sum(record.feature_edf)`` (from the row
    solve) within ``1e-9``.

    Mutation: omitting column normalisation of ``factor_rhs_left_basis`` in
    ``influence_on_basis`` fails this test.

    Pins agreement between the total EDF, read on its own from generalised singular values,
    and the sum of per-coefficient EDFs on a face with a smoothing penalty and near-copies.
    """
    X, y, terms = _rule_beside_near_copies(200, np.random.default_rng(1))
    X["v"] = X["u"] + 1e-6 * np.random.default_rng(2).normal(size=200)
    terms["w"] = Spline(n_knots=5)
    model = SuperGLM(family="poisson", features=terms, spline_penalty=1.0).fit(X, y)
    record = model.result.rank_info
    assert record.face is not None
    assert 0.1 < model.result.effective_df % 1.0 < 0.9
    assert model.result.effective_df == pytest.approx(1.0 + np.sum(record.feature_edf), abs=1e-9)


def test_copies_solved_together_keep_their_coupling_to_the_penalty(monkeypatch):
    """Check that copies solved together keep their off-basis coupling to the penalty.

    With representative selection disabled, a six-row rank-2 design pairs one column with a
    ``7e-16`` near-copy under a ``6e-15`` ridge penalty and a ``3e-7`` near-copy under a
    ``1e-13`` one, so all three columns are solved together with no structural aliases. The
    left-out direction still couples to the penalty, so ``F = Z (Z' H Z)^+ Z' D`` needs the full
    rows ``R`` rather than ``R Z``. The reference is ``diag(F)`` and ``diag(2F - F^2)`` from
    ``Z @ lstsq([R; P] / scale @ Z, [R; 0] / scale)`` within ``1e-8``, with ``rounding < 1e-7``.

    Mutation: omitting ``whole`` when ``influence_diagonals`` calls ``influence_on_basis``
    drops the off-basis coupling, and routing through ``_influence_through_penalty`` breaks
    ``edf1`` and ``rounding``; each fails.
    """
    from superglm.solvers.rank import influence_diagonals

    monkeypatch.setattr("superglm.solvers.rank._conditioned_representatives", lambda *_, **__: None)
    rng = np.random.default_rng(18)
    first = rng.normal(size=6)
    rows = np.column_stack(
        (first, first + 7e-16 * rng.normal(size=6), first + 3e-7 * rng.normal(size=6))
    )
    root = np.diag(np.sqrt([6e-15, 1e-13])) @ np.eye(3)[1:]
    solved = decompose_factor(np.vstack((rows, root)))
    assert (solved.rank, np.count_nonzero(solved.structural_aliases)) == (2, 0)
    data, penalty = rows.T @ rows, root.T @ root
    read = influence_diagonals(solved, data, penalty, 6, lambda: rows, lambda: root)

    basis, scale = solved.equilibrated_basis(), solved.column_scale
    stacked = np.vstack((rows, root)) / scale @ basis
    target = np.vstack((rows, np.zeros((2, 3)))) / scale
    influence = basis @ np.linalg.lstsq(stacked, target, rcond=None)[0]
    np.testing.assert_allclose(read.edf, np.diag(influence), rtol=0, atol=1e-8)
    alternative = np.diag(2.0 * influence - influence @ influence)
    np.testing.assert_allclose(read.edf1, alternative, rtol=0, atol=1e-8)
    assert read.rounding < 1e-7


def test_copies_solved_together_are_not_read_through_the_penalty(monkeypatch):
    """Check that copies solved together skip the through-the-penalty reading.

    With representative selection disabled, across twelve seeds a 15-row rank-2 design pairs a
    column with near-copies ``1e-8`` and ``1e-6`` apart and a ``1e-14`` ridge on the second,
    hitting shared solves with ``1e-5 < formed < 1`` on more than five seeds (evaluated at
    ``n = 30``). The reference is ``diag(2F - F^2)`` from
    ``Z @ lstsq([R; P] / scale @ Z, [R; 0] / scale)`` within ``atol=1e-6``.

    Mutation: dropping the ``together`` guard before ``_influence_through_penalty`` in
    ``influence_diagonals`` leaves ``edf1`` off by up to ``1.7e-4`` and fails this test.
    """
    from superglm.solvers.rank import influence_diagonals

    monkeypatch.setattr("superglm.solvers.rank._conditioned_representatives", lambda *_, **__: None)
    root, together = np.array([[0.0, 1e-7, 0.0]]), 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        first, nudge, shift = (rng.normal(size=15) for _ in range(3))
        rows = np.column_stack((first, first + 1e-8 * nudge, first + 1e-6 * shift))
        solved = decompose_factor(np.vstack((rows, root)))
        if solved.rank == np.count_nonzero(~solved.structural_aliases):
            continue
        together += 1
        data, penalty, inverse = rows.T @ rows, root.T @ root, solved.pseudo_inverse()
        assert 1e-5 < solved.rounding(np.diag(inverse), 30) < 1.0
        read = influence_diagonals(solved, data, penalty, 30, lambda: rows, lambda: root)

        basis, scale = solved.equilibrated_basis(), solved.column_scale
        stacked = np.vstack((rows, root)) / scale @ basis
        target = np.vstack((rows, np.zeros((1, 3)))) / scale
        influence = basis @ np.linalg.lstsq(stacked, target, rcond=None)[0]
        alternative = np.diag(2.0 * influence - influence @ influence)
        np.testing.assert_allclose(read.edf1, alternative, rtol=0, atol=1e-6)
    assert together > 5


def test_a_binding_rule_reads_each_edf1_in_its_own_coordinates():
    """Check that a smoothed binding-face fit reads ``edf`` and ``edf1`` in face coordinates.

    A 200-row Gaussian fit pairs a numeric column ``v`` with a smoothed increasing
    ``Spline(n_knots=5)`` (``spline_penalty=1.0``) whose fit-time rule binds while staying on
    the Gram route (``record.face is not None`` and ``record.feature_edf1 is None``). The
    reference is ``F = Z M Z'`` from ``lstsq`` on the centred rows projected onto the face
    stacked with the projected penalty root, matching per-coefficient ``edf`` and ``edf1``
    within ``atol=1e-12``.

    Mutation: squaring ``rank_info.augmented_inverse() @ data_gram`` instead of ``Z M Z'`` on
    a face in ``state_ops._rank_edf1`` fails this test.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.uniform(size=200), "v": rng.normal(size=200)})
    y = -np.sin(5.0 * X["x"]) + 0.1 * X["v"] + 0.5 * rng.normal(size=200)
    curve = Spline(n_knots=5, constraint=Constraint.fit.increasing)
    terms = {"x": curve, "v": Numeric()}
    model = SuperGLM(family="gaussian", features=terms, spline_penalty=1.0).fit(X, y)
    record, groups = model.result.rank_info, model._dm.group_matrices
    assert record.face is not None and record.feature_edf1 is None
    rows = np.column_stack([block.toarray() for block in groups])
    rows = (rows - rows.mean(axis=0)) @ record.face
    root = penalty_factor(_build_penalty_matrix(groups, model._groups, 1.0, len(record.face)))
    target = np.vstack((rows, np.zeros_like(root @ record.face)))
    solved = np.linalg.lstsq(np.vstack((rows, root @ record.face)), target, rcond=None)[0]
    influence = record.face @ solved @ record.face.T
    inference = model._fit_inference_info
    np.testing.assert_allclose(inference["edf"], np.diag(influence), atol=1e-12)
    edf1 = np.diag(2.0 * influence - influence @ influence)
    np.testing.assert_allclose(inference["edf1"], edf1, atol=1e-12)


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


@pytest.mark.parametrize("seed", range(4))
def test_an_exact_multiple_of_a_column_that_repeats_one_value_adds_no_parameter(seed):
    """A column and twelve times itself count once in EDF over 50,000 rows.

    Nine rows in ten repeat one value, so row-sum rounding accumulates with one sign.
    Reference: exact-arithmetic rank 6 (1 intercept, 1 for the pair, 4 for the five levels).
    """
    rng = np.random.default_rng([86, seed])
    amount = 2.5e7 * np.where(rng.random(50_000) < 0.9, 1.0, rng.choice([0.4, 2.0, 4.0], 50_000))
    region = np.array(list("pqrst"))[rng.permutation(50_000) % 5]
    X = pd.DataFrame({"insured": amount, "yearly": 12.0 * amount, "region": region})
    terms = {"insured": Numeric(), "yearly": Numeric(), "region": Categorical()}
    model = SuperGLM(family="gaussian", features=terms).fit(X, rng.normal(size=50_000))
    assert model.result.effective_df == pytest.approx(6.0, abs=1e-9)


@pytest.mark.parametrize(("rows", "settled"), [(100, True), (100_000, False)])
def test_a_gram_summed_over_many_rows_leaves_a_small_eigenvalue_to_the_row_factor(rows, settled):
    """A Gram with smallest eigenvalue 1e-12 settles its rank at 100 rows, not at 100,000."""
    gram = np.array([[1.0, 1.0 - 1e-12], [1.0 - 1e-12, 1.0]])
    assert (decompose_gram_if_authoritative(gram, rows=rows) is not None) == settled
    assert decompose_gram_if_authoritative(np.zeros((2, 2)), rows=rows) is not None
