import numpy as np
import pandas as pd
import pytest

from superglm import SuperGLM
from superglm.features.spline import CubicRegressionSpline, NaturalSpline, PSpline, Spline


@pytest.mark.parametrize("size", [1, 65, 8192], ids=["scalar", "scipy", "compiled"])
@pytest.mark.parametrize("upper", [False, True], ids=["lower", "upper"])
def test_cr_error_policy_prices_tolerated_points_at_the_endpoint(size, upper):
    spec = CubicRegressionSpline(n_knots=6, extrapolation="error")
    spec.build(np.linspace(0.0, 1.0, 100))
    endpoint, direction = (1.0, 1.0) if upper else (0.0, -1.0)
    admitted = np.linspace(0.0, 1.0, size)
    admitted[-1 if upper else 0] = endpoint + direction * 5e-13
    boundary = np.clip(admitted, 0.0, 1.0)

    expected = spec.transform(boundary)
    np.testing.assert_array_equal(spec.transform(admitted), expected)
    beta = np.linspace(-0.5, 0.5, expected.shape[1])
    np.testing.assert_array_equal(spec.score(admitted, beta), spec.score(boundary, beta))

    with pytest.raises(ValueError, match="outside training range"):
        spec.transform(np.full(size, endpoint + direction * 2e-12))


@pytest.mark.parametrize(
    "spec_cls",
    [NaturalSpline, CubicRegressionSpline],
    ids=["natural", "crs"],
)
def test_constrained_splines_extend_with_linear_tails(spec_cls):
    x_train = np.linspace(0.0, 1.0, 200)
    spec = spec_cls(n_knots=8, extrapolation="extend")
    spec.build(x_train)

    z = spec._Z
    assert z is not None

    rng = np.random.default_rng(42)
    for _ in range(5):
        alpha = rng.standard_normal(z.shape[1])
        beta_orig = z @ alpha

        left_grid = np.linspace(-0.5, 0.0, 5)
        right_grid = np.linspace(1.0, 1.5, 5)

        left_vals = spec.transform(left_grid) @ beta_orig
        right_vals = spec.transform(right_grid) @ beta_orig

        np.testing.assert_allclose(np.diff(left_vals, n=2), 0.0, atol=1e-10)
        np.testing.assert_allclose(np.diff(right_vals, n=2), 0.0, atol=1e-10)


@pytest.mark.parametrize(
    "spec_cls",
    [PSpline, NaturalSpline, CubicRegressionSpline],
    ids=["pspline", "natural", "crs"],
)
def test_spline_families_recover_known_smooth_poisson_rate(spec_cls):
    rng = np.random.default_rng(123)
    n = 600

    x = rng.uniform(0.0, 1.0, n)
    eta = 0.2 + 0.6 * np.sin(2.0 * np.pi * x) - 0.2 * np.cos(4.0 * np.pi * x)
    sample_weight = np.full(n, 100.0)
    offset = np.log(sample_weight)
    y = rng.poisson(sample_weight * np.exp(eta)).astype(float)
    X = pd.DataFrame({"x": x})

    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=0.03,
        features={"x": spec_cls(n_knots=12, penalty="ssp")},
    )
    model.fit(X, y, sample_weight=sample_weight, offset=offset)

    x_grid = np.linspace(0.0, 1.0, 300)
    X_grid = pd.DataFrame({"x": x_grid})
    offset_grid = np.log(np.full(len(x_grid), 100.0))
    eta_true = 0.2 + 0.6 * np.sin(2.0 * np.pi * x_grid) - 0.2 * np.cos(4.0 * np.pi * x_grid)
    eta_hat = np.log(model.predict(X_grid, offset=offset_grid)) - offset_grid

    rmse = np.sqrt(np.mean((eta_hat - eta_true) ** 2))
    corr = np.corrcoef(eta_hat, eta_true)[0, 1]

    assert rmse < 0.03
    assert corr > 0.998


@pytest.mark.parametrize("kind", ["cr", "ns"])
def test_a_natural_spline_on_a_column_with_one_value_says_so(kind):
    """The default ``cr`` cannot place knots on one value; it says why rather than SciPy's words.

    The same refusal covers values within four float64 spacings of each other, as sums computed in
    different orders can carry.
    """
    for column in (np.full(300, 3.0), 3.0 + np.spacing(3.0) * (np.arange(300) % 5)):
        with pytest.raises(ValueError, match="every value of this column is 3, so a natural"):
            Spline(kind=kind).build(column)
    # A P-spline fits such a column, as it did when it was the default.
    Spline(kind="ps").build(np.full(300, 3.0))


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_a_selected_b_spline_on_a_column_with_one_value_says_so(discrete):
    """``bs`` has a zero penalty on one value, so ``select=True`` has nothing to split.

    The refusal names the column's value, as a natural spline's does, not the
    eigenvalue count the split found; a P-spline selects on the same column.
    """
    frame = pd.DataFrame({"x": np.full(300, 3.0)})
    y = np.random.default_rng(0).poisson(2.0, 300).astype(float)

    def fit(kind):
        features = {"x": Spline(kind=kind, n_knots=6, select=True)}
        return SuperGLM(family="poisson", discrete=discrete, features=features).fit(frame, y)

    with pytest.raises(ValueError, match="every value of this column is 3, so this spline's"):
        fit("bs")
    fit("ps")


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_a_selected_linear_b_spline_on_one_value_still_fits_the_mean(discrete):
    """A two-column ``bs`` splits its zero penalty into one null and one range direction.

    The split succeeds, so the refusal above does not reach it: it fits the response
    mean, 2, to the solve's rounding, which 1e-10 bounds.
    """
    frame = pd.DataFrame({"x": np.full(40, 3.0)})
    y = np.tile([1.0, 3.0], 20)
    spline = Spline(kind="bs", degree=1, n_knots=0, m=1, select=True)
    model = SuperGLM(family="gaussian", discrete=discrete, features={"x": spline}).fit(frame, y)
    np.testing.assert_allclose(model.predict(frame), 2.0, rtol=0, atol=1e-10)


def test_an_ordered_term_at_one_level_names_its_basis_not_a_score():
    """The level score (0.5 here) and ``kind=`` mean nothing on an ordered term."""
    from superglm import OrderedCategorical

    labels = np.full(300, "b")
    with pytest.raises(ValueError, match=r"one level, .*basis=Spline\(kind='ps'\)") as caught:
        OrderedCategorical(order=["a", "b", "c"]).build(labels)
    assert "0.5" not in str(caught.value)
    OrderedCategorical(order=["a", "b", "c"], basis=Spline(kind="ps", n_knots=2)).build(labels)
