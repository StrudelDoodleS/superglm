import functools
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import xlogy

from superglm import (
    BSplineSmooth,
    Categorical,
    Constraint,
    CubicRegressionSpline,
    PSpline,
    Spline,
    SplineCategorical,
    SuperGLM,
    TensorInteraction,
    s,
)
from superglm.constraints import shape_constraint_certificate, shape_derivative_matrix
from superglm.features._spline_subclass_ops import build_shape_constraints_raw
from superglm.solvers.irls_direct._qp import _QP_FEASIBILITY_TOL

C = Constraint.fit
U = 2.0**-53
U_RULES = C.decreasing.below(25) & C.flat.within(25, 40) & C.increasing.above(40)


def _curve_second_derivative(model, feature: str, n_points: int = 200) -> np.ndarray:
    del n_points
    curve = model.reconstruct_feature(feature)
    x = curve["x"]
    y = curve["log_relativity"]
    return np.gradient(np.gradient(y, x), x)


@pytest.mark.parametrize(
    ("basis_type", "kind", "center", "sign", "discrete"),
    [
        pytest.param(PSpline, "convex", -0.2, 1.0, False, id="dense-ps-convex-increasing"),
        pytest.param(PSpline, "convex", 1.2, 1.0, True, id="discrete-ps-convex-decreasing"),
        pytest.param(PSpline, "concave", 1.2, -1.0, True, id="discrete-ps-concave-increasing"),
        pytest.param(PSpline, "concave", -0.2, -1.0, False, id="dense-ps-concave-decreasing"),
        pytest.param(BSplineSmooth, "convex", -0.2, 1.0, True, id="discrete-bs-convex-increasing"),
        pytest.param(BSplineSmooth, "convex", 1.2, 1.0, False, id="dense-bs-convex-decreasing"),
        pytest.param(BSplineSmooth, "concave", 1.2, -1.0, False, id="dense-bs-concave-increasing"),
        pytest.param(
            BSplineSmooth, "concave", -0.2, -1.0, True, id="discrete-bs-concave-decreasing"
        ),
        pytest.param(
            CubicRegressionSpline, "convex", -0.2, 1.0, False, id="dense-cr-convex-increasing"
        ),
        pytest.param(
            CubicRegressionSpline, "convex", 1.2, 1.0, True, id="discrete-cr-convex-decreasing"
        ),
        pytest.param(
            CubicRegressionSpline, "concave", 1.2, -1.0, True, id="discrete-cr-concave-increasing"
        ),
        pytest.param(
            CubicRegressionSpline, "concave", -0.2, -1.0, False, id="dense-cr-concave-decreasing"
        ),
    ],
)
def test_fit_time_curvature_recovers_both_slope_orientations(
    basis_type,
    kind,
    center,
    sign,
    discrete,
):
    x = np.linspace(0.0, 1.0, 400)
    y = sign * (x - center) ** 2
    frame = pd.DataFrame({"x": x})

    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        discrete=discrete,
        features={
            "x": basis_type(
                n_knots=10,
                constraint=getattr(Constraint.fit, kind),
            )
        },
    ).fit(frame, y)

    fitted = model.predict(frame)
    r_squared = 1.0 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
    curve = model.reconstruct_feature("x")["log_relativity"]
    group = next(group for group in model._groups if group.name == "x")
    certificate = shape_constraint_certificate(
        model._specs["x"],
        model.result.beta[group.sl],
        kind,
    )
    d2 = _curve_second_derivative(model, "x")
    signed_d2 = d2 if kind == "convex" else -d2

    assert model.result.converged
    assert r_squared > 0.995
    assert np.ptp(curve) > 1.0
    assert signed_d2.min() > -5e-3
    assert certificate.minimum_scaled_slack >= -1e-10


@pytest.mark.parametrize(
    ("kind", "center", "sign"),
    [
        pytest.param("convex", -0.2, 1.0, id="convex-increasing"),
        pytest.param("convex", 1.2, 1.0, id="convex-decreasing"),
        pytest.param("concave", 1.2, -1.0, id="concave-increasing"),
        pytest.param("concave", -0.2, -1.0, id="concave-decreasing"),
    ],
)
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
def test_pspline_quantile_curvature_recovers_both_slope_orientations(
    kind,
    center,
    sign,
    discrete,
):
    x = np.linspace(0.0, 1.0, 400) ** 3
    y = sign * (x - center) ** 2
    frame = pd.DataFrame({"x": x})
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        discrete=discrete,
        features={
            "x": PSpline(
                n_knots=10,
                knot_strategy="quantile",
                constraint=getattr(Constraint.fit, kind),
            )
        },
    ).fit(frame, y)

    fitted = model.predict(frame)
    r_squared = 1.0 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
    group = next(group for group in model._groups if group.name == "x")
    certificate = shape_constraint_certificate(
        model._specs["x"],
        model.result.beta[group.sl],
        kind,
    )

    assert model.result.converged
    assert r_squared > 0.995
    assert certificate.minimum_scaled_slack >= -1e-10


def _native_curve(model, name: str, grid: np.ndarray, order: int) -> np.ndarray:
    """The fitted term's ``order``-th derivative on ``grid``, from its exact basis."""
    group = next(group for group in model._groups if group.name == name)
    spec = model._specs[name]
    return shape_derivative_matrix(spec, grid, order) @ model.result.beta[group.sl]


def _poisson_deviance(y, mu) -> float:
    y = np.asarray(y, dtype=np.float64)
    return float(2.0 * np.sum(xlogy(y, y / mu) - (y - mu)))


def _assert_keeps_most_of_the_free_fit(model, free, X, y) -> None:
    """The shaped fit gains at least half the deviance the free fit gains over a
    constant, so a curve the rules have held flat (gain 0) cannot pass. The rules cost
    only where the truth breaks them, a minority of the rows here."""
    null = _poisson_deviance(y, np.full(len(y), np.mean(y)))
    shaped = _poisson_deviance(y, model.predict(X))
    unshaped = _poisson_deviance(y, free.predict(X))
    assert null - shaped >= 0.5 * (null - unshaped)


def _rising_then_dipping(n: int = 4_000, seed: int = 41) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, n)
    eta = 0.8 * (1.0 - np.exp(-x / 2.0)) - 0.04 * np.maximum(x - 7.0, 0.0) ** 2
    return pd.DataFrame({"x": x}), rng.poisson(np.exp(eta))


def _driver_ages(n: int = 4_000, seed: int = 43) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    age = rng.integers(17, 81, n).astype(np.float64)
    eta = np.where(age < 25, 0.08 * (25 - age), np.where(age > 40, 0.02 * (age - 40), 0.0))
    return pd.DataFrame({"age": age}), rng.poisson(np.exp(eta))


@pytest.mark.parametrize("kind", ["ps", "bs", "cr"])
def test_increasing_concave_fit(kind):
    X, y = _rising_then_dipping()

    def fit(constraint):
        features = {"x": Spline(kind=kind, k=10, constraint=constraint)}
        return SuperGLM(family="poisson", selection_penalty=0.0, features=features).fit(X, y)

    model = fit(C.increasing & C.concave)
    spec = model._specs["x"]
    grid = np.linspace(spec._lo, spec._hi, 2000)
    f = _native_curve(model, "x", grid, 0)
    tol = 1e3 * U * np.max(np.abs(f))
    assert model.result.converged
    assert np.min(_native_curve(model, "x", grid, 1)) >= -tol
    assert np.max(_native_curve(model, "x", grid, 2)) <= tol
    # Mutation: the same data without the rules dips at the top.
    free = fit(None)
    assert np.min(_native_curve(free, "x", grid, 1)) < 0.0
    # The truth rises by 0.8 (1 - e^-3.5) = 0.78 up to x = 7; with 20 000 rows the
    # fitted rise is within a few hundredths of it, and a constant curve has none.
    assert np.ptp(f) > 0.5 * 0.8 * (1.0 - np.exp(-3.5))
    _assert_keeps_most_of_the_free_fit(model, free, X, y)


def _assert_u_shape(model, name: str = "age") -> None:
    grid = np.linspace(17.0, 80.0, 2000)
    f = _native_curve(model, name, grid, 0)
    slope = _native_curve(model, name, grid, 1)
    tol = 1e3 * U * np.max(np.abs(f))
    below, flat, above = grid <= 25.0, (grid >= 25.0) & (grid <= 40.0), grid >= 40.0
    assert np.max(slope[below]) <= tol
    assert np.ptp(f[flat]) <= tol
    assert np.min(slope[above]) >= -tol


@pytest.mark.parametrize("kind", ["ps", "bs", "cr"])
def test_u_with_flat_bottom_fit(kind):
    X, y = _driver_ages()
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"age": Spline(kind=kind, k=12, constraint=U_RULES)},
    )
    # 25 and 40 are not knots, so the flat holds on the whole spans it touches.
    with pytest.warns(
        UserWarning, match=r"Feature 'age': flat\.within\(25, 40\) holds on \["
    ) as seen:
        model.fit(X, y)
    assert sum("holds on" in str(w.message) for w in seen) == 1
    assert model.result.converged
    _assert_u_shape(model)
    # Mutation: without the rules the curve is not constant on [25, 40].
    free = SuperGLM(
        family="poisson", selection_penalty=0.0, features={"age": Spline(kind=kind, k=12)}
    ).fit(X, y)
    grid = np.linspace(25.0, 40.0, 500)
    f = _native_curve(free, "age", grid, 0)
    assert np.ptp(f) > 1e3 * U * np.max(np.abs(f))
    # Outside the span the warning reports flat, the truth falls at 0.08 a year below 25
    # and rises at 0.02 a year above 40; with 20 000 rows the fit recovers each change
    # to within a few hundredths, where a term held flat recovers none.
    (message,) = [str(w.message) for w in seen if "holds on" in str(w.message)]
    lo, hi = (float(v) for v in re.search(r"holds on \[([^,]+), ([^\]]+)\]", message).groups())
    f_ends = _native_curve(model, "age", np.array([17.0, lo, hi, 80.0]), 0)
    fall, rise = 0.08 * (min(lo, 25.0) - 17.0), 0.02 * (80.0 - max(hi, 40.0))
    assert fall + rise > 0.4, "the flat span must leave most of the truth's movement"
    assert f_ends[0] - f_ends[1] > 0.5 * fall - 0.05
    assert f_ends[3] - f_ends[2] > 0.5 * rise - 0.05
    _assert_keeps_most_of_the_free_fit(model, free, X, y)


def test_natural_cr_flat_warning_names_the_flat_boundary_span():
    """A flat zero region from the first interior knot also flattens the boundary span.

    The knot at 2 starts the zero region of ``flat.within(3, 5)``, which is
    [2, 6]; the natural end holds ``f''(0) = 0``, so the fit is constant on
    [0, 6], and the warning says so. Mutation: the warning named [2, 6].
    """
    rng = np.random.default_rng(3)
    x = np.linspace(0.0, 10.0, 4_000)
    X, y = pd.DataFrame({"x": x}), rng.poisson(np.exp(0.15 * x))
    spec = CubicRegressionSpline(knots=[2.0, 4.0, 6.0, 8.0], constraint=C.flat.within(3, 5))
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={"x": spec})
    with pytest.warns(UserWarning, match=r"flat\.within\(3, 5\) holds on \[0, 6\]"):
        model.fit(X, y)
    grid = np.linspace(0.0, 10.0, 1_000)
    f = _native_curve(model, "x", grid, 0)
    assert np.ptp(f[grid <= 6.0]) <= 1e3 * U * np.max(np.abs(f))
    assert np.ptp(f) > 0.5  # the curve rises beyond the flat


def test_flats_under_degree_spans_apart_warn_that_the_gap_is_flat():
    """Two flat stretches fewer than ``degree`` knot spans apart hold the gap flat, and say so.

    Every slope coefficient active on [40, 50] meets the zero region [30, 40] or
    [50, 60], so the cubic is constant on [30, 60]. Mutation: every stretch end
    is a knot, so no warning fired.
    """
    X, y = _driver_ages()
    spec = CubicRegressionSpline(
        knots=[20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
        constraint=C.flat.within(30, 40) & C.flat.within(50, 60),
    )
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={"age": spec})
    with pytest.warns(
        UserWarning,
        match=r"flat\.within\(30, 40\) & flat\.within\(50, 60\) holds on \[30, 60\], .*gap",
    ):
        model.fit(X, y)
    f = _native_curve(model, "age", np.linspace(30.0, 60.0, 500), 0)
    assert np.ptp(f) <= 1e3 * U * np.max(np.abs(f))


def test_natural_cr_with_flat_keeps_end_curvature_rows():
    x = np.linspace(17.0, 80.0, 500)
    knots = [25.0, 30.0, 35.0, 40.0, 50.0, 60.0, 70.0]

    def raw_rows(rule):
        spec = CubicRegressionSpline(knots=knots, constraint=rule)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # knots at 30 and 40: no warning
            spec.build(x)
        return build_shape_constraints_raw(spec)

    convex = raw_rows(C.convex)
    combined = raw_rows(C.convex & C.flat.within(30, 40))
    # f'' is zero at the knots 30, 35 and 40; the natural ends drop f''(17) and f''(80).
    assert combined.A.shape[0] == convex.A.shape[0] - 3


def _built(spec, x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return spec.build(x)


def test_flat_does_not_reach_tensor():
    rng = np.random.default_rng(8)
    age, z = rng.uniform(17.0, 80.0, 2000), rng.uniform(0.0, 1.0, 2000)
    widths = {}
    for label, rule in (("free", None), ("flat", C.flat.within(25, 40))):
        parents = {"age": PSpline(n_knots=10, constraint=rule), "z": PSpline(n_knots=6)}
        main = _built(parents["age"], age)
        parents["z"].build(z)
        tensor = TensorInteraction("age", "z")
        tensor.build(age, z, parents)
        widths[label] = (main.n_cols, tensor._marginal1.K_eff)
    assert widths["flat"][0] < widths["free"][0]  # the rule binds the main effect
    assert widths["flat"][1] == widths["free"][1]


def test_flat_does_not_reach_spline_categorical():
    rng = np.random.default_rng(9)
    age = rng.uniform(17.0, 80.0, 2000)
    region = rng.choice(["N", "S", "W"], 2000)
    widths = {}
    for label, rule in (("free", None), ("flat", C.flat.within(25, 40))):
        parents = {"age": PSpline(n_knots=10, constraint=rule), "region": Categorical()}
        main = _built(parents["age"], age)
        parents["region"].build(region)
        varying = SplineCategorical("age", "region")
        varying.build(age, region, parents)
        widths[label] = (main.n_cols, varying._projection.shape[1])
    assert widths["flat"][0] < widths["free"][0]
    assert widths["flat"][1] == widths["free"][1]


def _rising_to_three(n: int = 4_000, seed: int = 47) -> tuple[pd.DataFrame, np.ndarray]:
    """Poisson rows whose printed relativity rises from about 0.69 to about 3.1."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, n)
    return pd.DataFrame({"x": x}), rng.poisson(np.exp(1.5 * (x / 10.0) ** 3))


def _cap_fit(
    X,
    y,
    constraint,
    *,
    kind="ps",
    sample_weight=None,
    method="fit",
    family="poisson",
    discrete=False,
    extrapolation="clip",
    weight_semantics="prior",
):
    spline = Spline(kind=kind, k=10, constraint=constraint, extrapolation=extrapolation)
    model = SuperGLM(
        family=family,
        selection_penalty=0.0,
        discrete=discrete,
        weight_semantics=weight_semantics,
        features={"x": spline},
    )
    return getattr(model, method)(X, y, sample_weight=sample_weight)


def _printed(model, name: str = "x") -> np.ndarray:
    """The relativities ``term_inference`` prints, on 2000 grid points."""
    return model.term_inference(name, with_se=False, n_points=2000, centering="native").relativity


def _assert_inside(relativity: np.ndarray, lo: float, hi: float) -> None:
    # The QP certifies a point once its scaled slack is within its feasibility
    # tolerance, so a capped relativity may print that far past its bound.
    slack = _QP_FEASIBILITY_TOL + 1e3 * U
    assert np.min(relativity) >= lo * (1.0 - slack)
    assert np.max(relativity) <= hi * (1.0 + slack)


@pytest.mark.parametrize("kind", ["ps", "bs", "cr"])
def test_cap_binds_printed_curve(kind):
    X, y = _rising_to_three()
    model = _cap_fit(X, y, C.cap(0.6, 1.8), kind=kind)
    printed = _printed(model)
    assert model.result.converged
    _assert_inside(printed, 0.6, 1.8)
    assert np.max(printed) == pytest.approx(1.8, abs=1e-3)  # the cap binds
    # Mutation: without the cap the curve prints above 2.5.
    assert np.max(_printed(_cap_fit(X, y, None, kind=kind))) > 2.5


@pytest.mark.parametrize(
    ("kind", "method", "discrete"),
    [
        ("ps", "fit", False),
        ("ps", "fit_reml", True),
        ("bs", "fit", True),
        ("bs", "fit_reml", False),
        ("cr", "fit", False),
        ("cr", "fit_reml", True),
    ],
)
def test_a_cap_the_curve_meets_changes_nothing(kind, method, discrete):
    """A cap the curve already stays inside leaves its predictions as they were, on every kind.

    The curve runs from one end of the range to the other, where a ``ps`` or ``bs`` basis has
    coefficients that stand for no value of the curve.
    """
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 10.0, 4_000)
    X, y = pd.DataFrame({"x": x}), rng.poisson(np.exp(-1.5 + 0.55 * np.cos(np.pi * x / 10.0)))
    fit = functools.partial(_cap_fit, X, y, kind=kind, method=method, discrete=discrete)
    free = fit(None)
    printed = _printed(free)
    met = fit(C.cap(0.99 * np.min(printed), 1.01 * np.max(printed)))
    np.testing.assert_allclose(met.predict(X), free.predict(X), rtol=1e-6)


@pytest.mark.parametrize("kind", ["ps", "bs", "cr"])
def test_a_binding_cap_comes_close_to_its_bounds(kind):
    """A cap that cuts a curve's two low ends and its peak between them is nearly reached at all three."""
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 10.0, 6_000)
    X, y = pd.DataFrame({"x": x}), rng.poisson(np.exp(0.6 * np.sin(np.pi * x / 10.0)))
    free, held = (_printed(_cap_fit(X, y, rule, kind=kind)) for rule in (None, C.cap(0.8, 1.15)))
    assert max(free[0], free[-1]) < 0.75 and np.max(free) > 1.2
    _assert_inside(held, 0.8, 1.15)
    np.testing.assert_allclose([held[0], held[-1], np.max(held)], [0.8, 0.8, 1.15], rtol=0.01)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("kind", ["ps", "bs"])
def test_a_capped_column_of_one_value_fits(kind):
    """A column can hold one value in a cross-validation fold: its curve adds nothing there."""
    X, y = pd.DataFrame({"x": np.ones(100)}), np.tile([1.0, 2.0], 50)
    np.testing.assert_allclose(_cap_fit(X, y, C.cap(0.8, 1.2), kind=kind).predict(X), 1.5)


def test_cap_keeps_book_balanced():
    X, y = _rising_to_three()
    model = _cap_fit(X, y, C.cap(0.6, 1.8))
    mu = model.predict(X)
    assert np.max(_printed(model)) == pytest.approx(1.8, abs=1e-3)
    assert np.sum(mu) == pytest.approx(np.sum(y), rel=1e-8)


def test_cap_with_monotone_uses_endpoint_rows():
    X, y = _rising_to_three()
    x = X["x"].to_numpy()

    def rows(rule):
        spec = Spline(kind="ps", k=10, constraint=rule)
        spec.build(x)
        return spec, build_shape_constraints_raw(spec)

    spec, monotone = rows(C.increasing & C.cap(0.6, 1.8))
    assert np.count_nonzero(monotone.b) == 4  # f(lo) and f(hi), each bounded twice
    spec, alone = rows(C.cap(0.6, 1.8))
    # Seven knot intervals cut in five, the fewest parts that make 32: each coefficient bounded twice.
    assert alone.A.shape[0] == np.count_nonzero(alone.b) == 2 * (5 * 7 + spec.degree)
    # Endpoint rows are exact for a monotone curve: the printed curve meets the cap.
    model = _cap_fit(X, y, C.increasing & C.cap(0.6, 1.8))
    printed = _printed(model)
    _assert_inside(printed, 0.6, 1.8)
    assert np.min(np.diff(printed)) >= -1e3 * U * np.max(printed)


@pytest.mark.pins_behaviour
def test_cap_rows_include_centring_shift(monkeypatch):
    """Pins that a relativity cap centres uncentred solver columns (such as a jump) on the printed centre.

    Under frequency weights, both the spline basis and the jump column's cap rows centre over the
    counted positive-weight rows (ignoring zero-weight rows). Mutation: dropping the stored mean
    lets the printed curve leave the cap bounds.
    """
    from superglm.features import _spline_build

    X, _ = _rising_to_three()
    x = X["x"].to_numpy()
    rng = np.random.default_rng(5)
    y = rng.poisson(np.exp(1.2 * (x >= 5.0)))
    unobserved = (x < 5.0) & (rng.uniform(size=x.size) < 0.5)
    weight = np.where(unobserved, 0.0, np.round(1.0 + 4.0 * (x / 10.0) ** 4))

    def fit():
        return SuperGLM(
            family="poisson",
            terms=[s("x", kind="ps", k=10, constraint=C.cap(0.6, 1.8)).jump(at=5.0)],
            selection_penalty=0.0,
            spline_penalty=1.0,
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=weight)

    _assert_inside(_printed(fit()), 0.6, 1.8)

    average_row = _spline_build.average_row
    monkeypatch.setattr(_spline_build, "average_row", lambda *a: np.zeros_like(average_row(*a)))
    printed = _printed(fit())
    assert np.max(printed) > 1.8 * (1.0 + 1e-3) or np.min(printed) < 0.6 * (1.0 - 1e-3)


def test_hard_cap_converges():
    X, y = _rising_to_three()
    model = _cap_fit(X, y, C.cap(0.95, 1.05))
    assert model.result.converged
    _assert_inside(_printed(model), 0.95, 1.05)


def _falling_and_bending_down(n: int = 4_000, seed: int = 53) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, n)
    return pd.DataFrame({"x": x}), rng.poisson(np.exp(0.5 - 0.02 * x**2))


@pytest.mark.parametrize(
    ("degree", "combined", "single", "data", "orders"),
    [
        (1, C.increasing & C.cap(0.5, 2.5), C.increasing, _rising_to_three, {1: 1.0}),
        (2, C.decreasing & C.concave, C.concave, _falling_and_bending_down, {1: -1.0, 2: -1.0}),
    ],
    ids=["degree1-increasing-cap", "degree2-decreasing-concave"],
)
def test_whole_range_combination_on_a_low_degree_spline(degree, combined, single, data, orders):
    """A combination on the whole range builds its single rules' rows, at any degree.

    The direction rows of ``increasing & cap`` are the single ``increasing``
    rows; ``decreasing & concave`` is one end-slope row followed by the single
    ``concave`` rows, each scaled by its largest entry.
    """
    X, y = data()
    x = X["x"].to_numpy()
    built = {}
    for label, rule in (("combined", combined), ("single", single)):
        spec = Spline(kind="ps", k=8, degree=degree, constraint=rule)
        spec.build(x)
        built[label] = build_shape_constraints_raw(spec).A
    alone = built["single"]
    alone = alone / np.max(np.abs(alone), axis=1, keepdims=True)
    offset = 0 if degree == 1 else 1
    assert np.array_equal(built["combined"][offset : offset + len(alone)], alone)

    features = {"x": Spline(kind="ps", k=8, degree=degree, constraint=combined)}
    model = SuperGLM(family="poisson", selection_penalty=0.0, features=features).fit(X, y)
    spec = model._specs["x"]
    grid = np.linspace(spec._lo, spec._hi, 2000)
    tol = 1e3 * U * np.max(np.abs(_native_curve(model, "x", grid, 0)))
    assert model.result.converged
    for order, sign in orders.items():
        assert np.min(sign * _native_curve(model, "x", grid, order)) >= -tol
    if degree == 1:
        _assert_inside(_printed(model), 0.5, 2.5)


@pytest.mark.parametrize(
    ("rule", "kind"),
    [
        pytest.param(C.increasing.above(7), "ps", id="increasing.above(7)-ps"),
        pytest.param(C.flat.above(7), "ps", id="flat.above(7)-ps"),
        pytest.param(
            C.max_step(0.02, per=1).above(7), "ps", id="max_step(0.02, per=1).above(7)-ps"
        ),
        pytest.param(C.decreasing.within(4, 7), "cr", id="decreasing.within(4, 7)-cr"),
        pytest.param(C.flat.below(7), "cr", id="flat.below(7)-cr"),
        pytest.param(C.increasing.above(7), "bs", id="increasing.above(7)-bs"),
        pytest.param(C.flat.above(7), "bs", id="flat.above(7)-bs"),
    ],
)
def test_a_rule_that_ends_a_rounding_error_from_a_knot_ends_at_it(rule, kind):
    """Evenly placed knots miss a round number by one: the curve is as with the knot there."""
    X, y = _rising_to_three()

    def curve(knot):
        spline = Spline(kind=kind, knots=[2, 4, knot, 8.5], constraint=rule)
        features = {"x": spline}
        model = SuperGLM(family="poisson", selection_penalty=0.0, features=features)
        return model.fit(X, y).predict(X)

    reference = curve(7.0)
    for knot in (np.nextafter(7.0, 0.0), np.nextafter(7.0, 10.0)):
        np.testing.assert_allclose(curve(knot), reference, rtol=1e-6)


def test_stretch_on_a_degree_one_spline_is_refused():
    X, y = _rising_to_three()
    rule = C.increasing.below(5) & C.cap(0.5, 2.5)
    features = {"x": Spline(kind="ps", k=8, degree=1, constraint=rule)}
    with pytest.raises(
        ValueError,
        match=r"^Feature 'x': increasing on the stretch \[\S+, 5\] needs a spline of degree 2 "
        r"or more, and this term has degree 1; raise the degree \(degree=3 is a cubic\) or "
        r"give the rule on the whole range$",
    ):
        SuperGLM(family="poisson", selection_penalty=0.0, features=features).fit(X, y)


def test_cap_refused_under_identity_link():
    X, y = _rising_to_three()
    with pytest.raises(ValueError, match=r"Feature 'x' on the mean.*cap\(0\.6, 1\.8\).*contain 0"):
        _cap_fit(X, y.astype(float), C.cap(0.6, 1.8), family="gaussian")


def test_cap_extend_warns():
    X, y = _rising_to_three()
    with pytest.warns(UserWarning, match="tails beyond the training range are not capped") as seen:
        _cap_fit(X, y, C.cap(0.6, 1.8), extrapolation="extend")
    assert sum("not capped" in str(w.message) for w in seen) == 1


@pytest.mark.parametrize(
    ("method", "discrete"),
    [("fit_reml", False), ("fit", True), ("fit_reml", True)],
    ids=["reml", "discrete", "reml-discrete"],
)
def test_cap_reml_and_discrete(method, discrete):
    X, y = _rising_to_three()
    model = _cap_fit(X, y, C.cap(0.6, 1.8), method=method, discrete=discrete)
    printed = _printed(model)
    _assert_inside(printed, 0.6, 1.8)
    assert np.max(printed) == pytest.approx(1.8, abs=1e-3)


@pytest.mark.parametrize(
    ("kind", "rule", "held"),
    [
        ("ps", C.flat.within(0.1, 9.9), r"\[0, 10\]"),
        ("ps", C.flat.within(0.0, 10.0), r"\[0, 10\]"),
        ("ps", C.flat.within(0.1, 4.0) & C.flat.within(4.0, 9.9), r"\[0, 10\]"),
    ],
    ids=["widened", "whole-range", "two-stretches"],
)
def test_flat_over_the_whole_range_is_refused(kind, rule, held):
    """A flat stretch that widens to every knot span leaves a constant, the term's no-effect curve.

    The constant column is confounded with the intercept, so the fit would print
    a varying effect from its rounding. Mutation: the term fitted with an EDF of 2 and
    predictions spanning about 0.4 on the linear predictor.
    """
    x = np.linspace(0.0, 10.0, 300)
    y = np.random.default_rng(0).poisson(2, 300).astype(float)
    spec = Spline(kind=kind, k=8, constraint=rule)
    model = SuperGLM(family="poisson", features={"x": spec})
    with pytest.raises(ValueError) as refusal:
        model.fit_reml(pd.DataFrame({"x": x}), y)
    message = str(refusal.value)
    assert message.startswith("Feature 'x': ")
    assert re.search(rf"holds the curve flat on {held}", message)
    assert "no effect" in message and "remove the term" in message


def test_flats_covering_the_range_through_a_gap_are_refused():
    """Two flats one knot span apart that reach both ends hold the whole curve constant.

    The gap between them is under ``degree`` spans, so it is flat too, and the
    refusal names it. Mutation: without the gap merge the term fitted.
    """
    x = np.linspace(0.0, 10.0, 300)
    y = np.random.default_rng(0).poisson(2, 300).astype(float)
    rule = C.flat.within(0.1, 3.9) & C.flat.within(6.1, 9.9)
    model = SuperGLM(family="poisson", features={"x": Spline(kind="ps", k=8, constraint=rule)})
    with pytest.raises(ValueError) as refusal:
        model.fit_reml(pd.DataFrame({"x": x}), y)
    message = str(refusal.value)
    assert re.search(r"holds the curve flat on \[0, 10\]", message)
    assert "the gaps between them, under 3 knot spans wide" in message
    assert "leave at least 3 knot spans between flat stretches" in message


def test_flat_leaving_a_span_free_still_fits():
    """A flat stretch that leaves part of the range free is not the whole-range refusal."""
    x = np.linspace(0.0, 10.0, 300)
    y = np.random.default_rng(0).poisson(2, 300).astype(float)
    spec = Spline(kind="ps", k=8, constraint=C.flat.within(3.0, 7.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the stretch widens to whole knot spans
        model = SuperGLM(family="poisson", features={"x": spec}).fit_reml(pd.DataFrame({"x": x}), y)
    assert model.result.converged


def _poisson_rows(n: int, seed: int = 11) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, n)
    return pd.DataFrame({"x": x}), rng.poisson(np.exp(0.3 * np.sin(x))).astype(float)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_flat_only_term_takes_the_ordinary_route_under_a_selection_penalty(discrete):
    """A term whose rules all went into its basis has no inequality row for the QP.

    It builds as an unconstrained group (no rows, no engine), so fit() with a
    selection penalty fits it and the flat still holds through the basis. Beside
    another rule it keeps its rows and is still refused there. Mutation: the term
    built as a QP group with an empty row set, which fit() refused under the penalty.
    """
    X, y = _poisson_rows(5_000)
    flat = C.flat.within(3.0, 7.0)

    def model_of(rules):
        spec = Spline(kind="ps", k=12, constraint=rules)
        return SuperGLM(
            family="poisson", selection_penalty=0.01, discrete=discrete, features={"x": spec}
        )

    model = model_of(flat)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the stretch widens to whole knot spans
        model.fit(X, y)
    [group] = model._groups
    assert group.constraints is None and group.monotone_engine is None
    assert discrete == type(model._dm.group_matrices[0]).__name__.startswith("Discretized")
    eta = np.log(model.predict(pd.DataFrame({"x": np.linspace(3.5, 6.5, 30)})))
    assert np.ptp(eta) <= 1e6 * U * np.max(np.abs(eta))
    with (
        warnings.catch_warnings(),
        pytest.raises(NotImplementedError, match=r"Fit-time constraints on \['x'\]"),
    ):
        warnings.simplefilter("ignore", UserWarning)
        model_of(C.decreasing.below(3.0) & flat).fit(X, y)


def test_whole_range_flat_refusal_names_the_boundary_spans_a_natural_end_holds():
    """On a natural spline the stretch itself touches [2, 8]; the natural ends hold the rest.

    The refusal says both, and that a knot inside a boundary span, or a narrower
    stretch, keeps the term. Mutation: it said only "the whole knot spans it touches".
    """
    X = pd.DataFrame({"x": np.linspace(0.0, 10.0, 600)})
    y = np.random.default_rng(3).poisson(2.0, 600).astype(float)

    def fit(knots, stretch):
        spec = CubicRegressionSpline(knots=knots, constraint=C.flat.within(*stretch))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return SuperGLM(family="poisson", selection_penalty=0.0, features={"x": spec}).fit(X, y)

    with pytest.raises(ValueError) as refusal:
        fit([2, 4, 6, 8], (3, 7))
    message = str(refusal.value)
    assert message.startswith("Feature 'x': flat.within(3, 7) holds the curve flat on [0, 10], ")
    assert (
        "the whole knot spans it touches and the boundary spans its natural ends hold flat "
        "beside them, which is the feature's whole range" in message
    )
    assert "or put a knot inside a boundary span" in message
    # A knot in a boundary span, or a stretch that stops short of the last interior knot, keeps the term.
    fit([1, 2, 4, 6, 8], (3, 7))
    fit([2, 4, 6, 8], (3, 5))
    # An open spline has no natural end: its refusal does not mention one.
    with pytest.raises(ValueError) as open_refusal:
        spec = Spline(kind="ps", k=8, constraint=C.flat.within(0.1, 9.9))
        SuperGLM(family="poisson", selection_penalty=0.0, features={"x": spec}).fit(X, y)
    assert "natural" not in str(open_refusal.value)
