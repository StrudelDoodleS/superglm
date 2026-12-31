"""Tests for EDF and ``edf1`` diagonals across solvers, faces, repairs and ``metrics()``.

The effective degrees of freedom (EDF) of coefficient j is entry j of ``diag(H^+ D)``, where
``D`` is the centred data Gram, ``S`` is the quadratic penalty and ``H = D + S``. Wood's
alternative EDF ``edf1`` is ``diag(2F - F^2)`` for ``F = H^+ D`` (Wood 2013, sec. 2.4). On an
active constraint face ``Z``, the face influence matrix is ``Z (Z'(D + S)Z)^+ (Z' D Z) Z'``.

These tests check that direct IRLS (including its rescaled fallback) and proximal BCD avoid
forming dense p-by-p products with ``D`` or ``S``. Unpenalised fits yield whole-number EDF,
matching ``edf1`` and infinite AICc when no row is spare, while large finite AICc above the
``4 * eps * size`` rounding cut stays finite. Penalised fits read each entry from the smaller
of ``D`` and ``S`` and switch to the data rows and penalty root when ``edf_needs_rows`` flags
``RankDecomposition.rounding(inverse)`` against ``1e-5``, tightened by the distance of
``observations - total`` from the nearest whole number up to 1,000 observations. Row routes
read the slope total from generalised singular values so inactive penalties keep whole-number
totals and tight AICc denominators stay accurate; ``information_criteria`` treats spare room
at or below ``4 * eps * size`` as zero. The suite also covers active constraint faces, face
``edf1`` coordinates, copies solved together, post-fit shape repairs, editor offset refits,
REML level holds, picklable ``metrics()`` and summary rows on new data, and
``SparseGroupLasso`` smooth-term tests.
"""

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
    RandomEffect,
    Spline,
    SuperGLM,
)
from superglm.distributions import Gaussian
from superglm.editor.session import EditorSession
from superglm.links import IdentityLink
from superglm.model.state_ops import face_record_at
from superglm.penalties.ridge import Ridge
from superglm.solvers.centered_system import penalty_factor
from superglm.solvers.irls_direct import _build_penalty_matrix
from superglm.solvers.rank import (
    decompose_factor,
    decompose_gram,
    decompose_gram_if_authoritative,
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
    """Check that ``_feature_edf`` reads EDF without dense products on ``D`` or ``S``.

    The entries are short binary fractions, so scaling by ``2**-1030`` adds no rounding error. At
    ``2**-1030`` the unscaled inverse overflows float64, exercising the rescaled fallback off
    and on an active constraint face. The reference is the scale-1 closed-form influence diagonal
    within ``64 * U * cond(on_basis)``, with ``edf[0] == 1.0`` off a face and ``edf1 is None``.

    Mutation: replacing ``diagonal_of_product`` with ``@`` in ``influence_diagonals`` raises
    off a face, and replacing sparse ``basis.T @ part @ basis`` in ``_feature_edf`` with a
    dense ``face.T @ part @ face`` raises on a face.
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
        inverse = decomposition.pseudo_inverse()
    assert np.all(np.isfinite(inverse)) == (exponent == 0)

    centered = SimpleNamespace(
        data_gram=gram.view(_RefusesProducts),
        hessian=hessian,
        penalty=scaled_penalty.view(_RefusesProducts),
    )
    edf, edf1, _ = _feature_edf(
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
    """Check that fits with zero AICc spare room report ``inf`` across three books.

    Trims rows to ``slopes + 3`` (intercept, ``slopes``, dispersion and 1) across 40 seeds for
    a Gaussian fit with a copied column under a ``Ridge`` selection penalty, a Gaussian fit
    with a binding increasing shape rule beside a ``1e-6`` near-copy, and a Gamma fit with a
    binding relativity cap. The reference is ``1 + slopes`` for ``effective_df``, ``slopes``
    for summed ``feature_edf`` (within ``1e-5``), and ``inf`` for ``aicc`` on more than ten
    matching seeds.

    Mutation: dropping the nearest-whole-number factor in ``edf_needs_rows`` (or omitting
    ``observations`` in ``solvers/pirls.py``) fails the ridge copy case, and reading face EDF
    from ``Z (Z' D Z)^+ Z' D`` instead of ``influence_on_face`` fails the two binding cases.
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
    ``effective_df == 3.0`` (intercept plus two slopes, leaving ``n - df - 1 = 0``) and
    ``aicc == inf``.

    Mutation: setting ``Influence.total`` to ``sum(edf)`` in ``_influence_from_rows`` or
    ``influence_on_basis`` fails this test.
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
        assert fitted.result.effective_df == 3.0
        assert fitted.metrics(X, y).aicc == np.inf
    assert fits > 5


@pytest.mark.pins_behaviour
def test_shares_that_add_up_to_a_whole_number_leave_no_spare_row():
    """Check that summed shares equalling a whole number leave no spare row and infinite AICc.

    Across six seeds each for 4, 6, 8, 12 and 24 orthonormal centred columns on ``columns + 1``
    rows, a ``Ridge`` selection penalty gives ``q`` penalised columns shares of ``(q - 2) / q``
    each beside ``columns - q`` free columns, so ``effective_df`` is ``columns - 1`` and
    ``n - aic_df - 1`` is zero up to rounding. The reference is ``columns - 1`` for
    ``effective_df`` within ``1e-13`` and ``inf`` for ``aicc``.

    Mutation: comparing spare room with 0 instead of ``_SPARE_ROUNDING * size`` in
    ``information_criteria`` fails this test.

    Pins that when ridge shares add up to a whole number and leave no spare row, the total EDF
    matches that whole number and AICc is infinite although the summed shares miss that number
    by rounding, with spare room at or below ``4 * eps * size``.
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


def test_a_whole_total_sends_only_a_small_fit_back_to_its_rows():
    """Check ``edf_needs_rows`` at the ``_FEW_ROWS`` limit, fractional totals and ``NaN``.

    With ``rounding = 1e-12`` and whole ``total = 5.0``, returns ``True`` at 10 and 1,000
    observations and ``False`` at 1,001 observations or infinity. A fractional total (``5.5``)
    at 10 observations returns ``False``, ``rounding = 1e-4`` (above ``1e-5``) returns ``True``
    even at infinity, and non-finite ``total = nan`` returns ``False`` so the caller rescales.

    Mutation: dropping the ``_FEW_ROWS`` limit or the ``np.isfinite(total)`` check in
    ``edf_needs_rows`` fails this test.
    """
    from superglm.solvers.rank import edf_needs_rows

    assert [edf_needs_rows(1e-12, 5.0, rows) for rows in (10.0, 1000.0)] == [True, True]
    assert [edf_needs_rows(1e-12, 5.0, rows) for rows in (1001.0, np.inf)] == [False, False]
    assert not edf_needs_rows(1e-12, 5.5, 10.0)
    assert edf_needs_rows(1e-4, 5.5, np.inf)
    assert not edf_needs_rows(np.inf, np.nan, 10.0)


def test_an_aicc_with_a_sliver_of_spare_room_is_accurate():
    """Check that AICc stays accurate when its denominator is a tiny positive sliver.

    Across 20 seeds, a four-row Gaussian fit penalises ``month`` (scale ``1e3``) and
    ``quarter = 3 * month`` with ``Ridge(lambda1=1.0)``, leaving AICc denominator
    ``spare = 1 / (1 + 10 * ss)`` near ``1e-9``. The reference is the closed-form AICc
    computed from ``spare`` within ``rel=1e-4``.

    Mutation: dropping the nearest-whole-number factor ``abs(spare - np.rint(spare))`` in
    ``edf_needs_rows`` fails this test.
    """
    for seed in range(20):
        month = 1000.0 * np.random.default_rng(seed).permutation(20)[:4]
        X = pd.DataFrame({"month": month, "quarter": 3.0 * month})
        terms = {name: Numeric() for name in X}
        model = SuperGLM(family="gaussian", features=terms, penalty=Ridge(lambda1=1.0))
        metrics = model.fit(X, np.array([0.3, -0.1, 0.4, 0.2])).metrics(X, [0.3, -0.1, 0.4, 0.2])
        spare = 1.0 / (1.0 + 10.0 * np.sum((month - month.mean()) ** 2))
        counted = 3.0 - spare
        by_hand = metrics.aic + 2.0 * counted * (counted + 1.0) / spare
        assert metrics.aicc == pytest.approx(by_hand, rel=1e-4)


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
    ``2**-25`` (well above ``4 * eps * size``), giving an AICc around ``8e8``. The reference is
    the closed-form AICc from the slope EDF ``2 / (2 + 2**-24)`` within ``rel=1e-6``.

    Mutation: raising the spare-room cut in ``information_criteria`` above ``2**-25``, or
    rounding EDF to fewer than eight decimals, fails this test.

    Pins that positive spare room well above the ``4 * eps * size`` rounding cut keeps its
    finite AICc.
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


def test_copies_solved_together_under_a_penalty_count_once():
    """Check that penalised copies solved together take the row route and count as one slope.

    Across 20 seeds, a 64-row Gaussian fit pairs three proportional columns (``a``, ``2 * a``
    and ``3 * a``) with ``Ridge(lambda1=1.0)`` on the third only, hitting spectral solves that
    share the effect across columns on more than five seeds. The reference is ``2.0`` for
    ``effective_df`` (intercept plus one slope) and ``1.0`` for summed ``edf1``, both within
    ``1e-9``.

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


def _least_squares_shares(model, rows, weights):
    """Return reference slope EDF and ``edf1`` totals via column-scaled ``lstsq`` on the rows.

    Weights and centres ``rows`` by ``weights``, stacks them on ``penalty_factor(S)`` for
    ``model``'s smoothing penalty, and returns ``(tr(F), tr(2F - F^2))``.
    """
    rows = np.sqrt(weights)[:, None] * (rows - np.average(rows, axis=0, weights=weights))
    penalty = _build_penalty_matrix(
        model._dm.group_matrices, model._groups, model.lambda2, rows.shape[1]
    )
    root = penalty_factor(penalty)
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
        edf, edf1 = _least_squares_shares(model, rows, np.ones(150))
        assert model.result.effective_df == pytest.approx(1.0 + edf, abs=1e-7)
        assert np.sum(model._fit_inference_info["edf1"]) == pytest.approx(edf1, abs=1e-7)


@pytest.mark.parametrize("copied", [False, True], ids=["plain", "with a copied column"])
def test_an_ordinary_penalised_fit_never_goes_back_to_its_rows(monkeypatch, copied):
    """Check that ordinary REML fits stay on the Gram route even beside a copied column.

    A 300-row Gaussian ``fit_reml`` combines a spline with a numeric column and, in the second
    case, an identical scalar multiple of it. The reference is zero calls to
    ``_influence_from_rows`` (patched to fail) and rank deficiency matching ``copied``.

    Mutation: reading ``RankDecomposition.rounding(inverse)`` from ``pre_truncation_condition``
    instead of the solved block's inverse diagonal fails the copied-column case.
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

    Mutation: always reading ``D`` or always reading ``S`` in ``influence_diagonals`` or
    ``influence_on_face`` fails its case.
    """
    from superglm.solvers.rank import influence_diagonals, influence_on_face

    data = np.array([[1.0, 1.0, 0.0], [1.0, 1.0 + 1e-6 / 3.0, 0.0], [0.0, 0.0, 1.0]])
    penalty = np.diag([0.0, 0.0, 2.0**40])
    split = decompose_gram(data + penalty)
    if on_face:
        face = np.eye(4)[:, 1:]
        held, *edf = influence_on_face(split, data, penalty, face, None, None).edf
        assert held == 0.0
    else:
        edf, *_ = influence_diagonals(split, split.pseudo_inverse(), data, penalty)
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
    equilibrated coordinates) within ``16 * U`` relative error and
    ``rounding(pseudo_inverse()) < 1e-12``.

    Mutation: dropping the kept-column count check in ``solved_shares``, or omitting
    ``column_scale`` or ``equilibrated_solution_basis`` in ``equilibrated_basis``, fails this
    test.
    """
    monkeypatch.setattr("superglm.solvers.rank._conditioned_representatives", lambda *_, **__: None)
    shared = decompose(np.ldexp(np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 1.0]]), exponent))
    assert (shared.rank, np.count_nonzero(shared.structural_aliases)) == (2, 0)
    np.testing.assert_allclose(shared.solved_shares(), [0.5, 0.5, 1.0], rtol=16 * U)
    if not exponent:
        assert shared.rounding(shared.pseudo_inverse()) < 1e-12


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

    Mutation: reading face entries from ``Z (Z' D Z)^+ Z' D`` in ``influence_on_face``, or
    summing ``inference["edf"]`` for ``effective_df`` in ``_refresh_repaired_geometry``, fails
    this test.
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

    Mutation: in ``influence_on_face``, omitting the positive-scale mask ``solved`` from
    ``whole`` fails "no data" (``z`` counts 1), and skipping the rank check fails "a copy"
    (``z`` counts 1, so the per-term EDFs add up to one more than the total).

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
    in the second case, ``effective_df == 1 + slopes`` and ``aicc == inf`` on more than five
    repaired seeds.

    Mutation: omitting ``observations`` in ``state_ops._legacy_active_state`` or
    ``state_ops.face_record_at`` fails its case.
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
        assert model.result.effective_df % 1.0 == 0.0  # whole where the rule binds, too
        if record and record.face is not None:
            continue
        repaired += 1
        assert model.result.effective_df == 1 + slopes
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

    Mutation: checking only ``observations - total`` near 2, 3 or 4 in ``edf_needs_rows``
    fails this test.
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
    ``apply_shape_postfit``, ``n - 8 - 1 = 0``, while the free solve's ``observations - total``
    sits near 5. The reference is ``8.0`` for ``effective_df`` and ``inf`` for ``aicc`` on more
    than five repaired seeds.

    Mutation: checking only ``observations - total`` near 2, 3 or 4 in ``edf_needs_rows``, or
    omitting ``_observations(model)`` in ``state_ops._legacy_active_state``, fails this test.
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
        assert model.result.effective_df == 8.0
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
    within ``1e-7``.

    Mutation: omitting the row factor in ``ModelMetrics._reformed_covariance``,
    ``state_ops._legacy_active_state`` or ``state_ops.face_record_at`` fails its case.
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
        assert [np.sum(part) for part in held_out._influence_edf] == pytest.approx(shares, abs=1e-7)

        fitted = model.predict(train)
        model.apply_shape_postfit(train)
        assert not np.allclose(model.predict(train), fitted)
        assert (model.result.rank_info is not None) == rule_in_the_fit
        rows = np.column_stack([block.toarray() for block in model._dm.group_matrices])
        inference = model._fit_inference_info
        edf, edf1 = _least_squares_shares(model, rows, inference["W"])
        assert model.result.effective_df == pytest.approx(1.0 + edf, abs=1e-7)
        assert np.sum(inference["edf1"]) == pytest.approx(edf1, abs=1e-7)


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
    ``7e-16`` near-copy under a ``6e-15`` ridge penalty and a ``3e-6`` near-copy, so all three
    columns are solved together with no structural aliases. The left-out direction still couples
    to the penalty, so ``F = Z (Z' H Z)^+ Z' D`` needs the full rows ``R`` rather than ``R Z``.
    The reference is ``diag(Z @ lstsq([R; P] / scale @ Z, [R; 0] / scale))`` within ``1e-8``.

    Mutation: omitting ``whole`` when ``influence_diagonals`` calls ``influence_on_basis``
    drops the off-basis coupling and fails.
    """
    from superglm.solvers.rank import influence_diagonals

    monkeypatch.setattr("superglm.solvers.rank._conditioned_representatives", lambda *_, **__: None)
    rng = np.random.default_rng(18)
    first = rng.normal(size=6)
    rows = np.column_stack(
        (first, first + 7e-16 * rng.normal(size=6), first + 3e-6 * rng.normal(size=6))
    )
    root = np.sqrt(6e-15) * np.eye(3)[1:2]
    solved = decompose_factor(np.vstack((rows, root)))
    assert (solved.rank, np.count_nonzero(solved.structural_aliases)) == (2, 0)
    data, penalty = rows.T @ rows, root.T @ root
    inverse = solved.pseudo_inverse()
    read = influence_diagonals(solved, inverse, data, penalty, lambda: rows, lambda: root)

    basis, scale = solved.equilibrated_basis(), solved.column_scale
    stacked = np.vstack((rows, root)) / scale @ basis
    target = np.vstack((rows, np.zeros((1, 3)))) / scale
    influence = basis @ np.linalg.lstsq(stacked, target, rcond=None)[0]
    np.testing.assert_allclose(read.edf, np.diag(influence), rtol=0, atol=1e-8)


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
