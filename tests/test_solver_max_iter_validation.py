"""max_iter must be validated, not crash with UnboundLocalError (audit S13)."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from superglm import ConvergenceWarning, LambdaPolicy, Numeric, Spline, SuperGLM


def _tiny_frame(n: int = 200, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x0": rng.normal(size=n), "x1": rng.normal(size=n)})
    y = rng.poisson(np.exp(0.3 * df["x0"].to_numpy())).astype(float)
    return df, y


@pytest.mark.parametrize("bad_max_iter", [0, -1])
def test_fit_rejects_non_positive_max_iter(bad_max_iter: int) -> None:
    df, y = _tiny_frame()
    model = SuperGLM(family="poisson", max_iter=bad_max_iter)
    with pytest.raises(ValueError, match="max_iter must be at least 1"):
        model.fit(df, y)


def test_fit_reml_rejects_zero_max_iter() -> None:
    df, y = _tiny_frame()
    model = SuperGLM(family="poisson", max_iter=0)
    with pytest.raises(ValueError, match="max_iter must be at least 1"):
        model.fit_reml(df, y)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize(
    "bad_reml_tol",
    [0.0, -1e-9, float("nan"), float("inf"), np.longdouble("1e-400")],
    ids=["zero", "negative", "nan", "inf", "longdouble-1e-400"],
)
def test_fit_reml_rejects_a_reml_tol_that_is_not_a_positive_number(bad_reml_tol, discrete) -> None:
    """A stop at ``reml_tol (1 + |V|)`` needs a positive float64 tolerance; both searches refuse others.

    The searches read ``float(reml_tol)``, so ``np.longdouble("1e-400")``, positive
    in extended precision, is 0.0 to them and is refused too.
    """
    df, y = _tiny_frame()
    model = SuperGLM(
        family="poisson", features={"x0": Spline(kind="cr", n_knots=6)}, discrete=discrete
    )
    with pytest.raises(ValueError, match="reml_tol must be a positive number.*reml_tol=None"):
        model.fit_reml(df, y, reml_tol=bad_reml_tol)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize(
    "reml_tol", [Decimal("0.000001"), np.array(1e-6)], ids=["decimal", "zero-d-array"]
)
def test_fit_reml_reads_a_reml_tol_of_any_number_type_as_its_float(reml_tol, discrete) -> None:
    """Pins that any number type converting to a positive float64 is accepted as that float.

    ``Decimal("0.000001")`` and ``np.array(1e-6)`` fit exactly as ``1e-6`` does.
    """
    df, y = _tiny_frame()
    fits = []
    for tolerance in (1e-6, reml_tol):
        model = SuperGLM(
            family="poisson", features={"x0": Spline(kind="cr", n_knots=6)}, discrete=discrete
        )
        model.fit_reml(df, y, reml_tol=tolerance)
        fits.append(model)
    assert fits[1]._reml_profile["reml_tol_resolved"] == 1e-6
    assert fits[1]._reml_result.lambdas == fits[0]._reml_result.lambdas


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("budget", [float("nan"), float("inf"), -float("inf")])
def test_fit_reml_names_a_nonfinite_iteration_limit(budget, discrete) -> None:
    """A failed conversion must identify the offending fit argument."""
    df, y = _tiny_frame()
    model = SuperGLM(
        family="poisson", features={"x0": Spline(kind="cr", n_knots=6)}, discrete=discrete
    )
    with pytest.raises(ValueError, match="max_reml_iter"):
        model.fit_reml(df, y, max_reml_iter=budget)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("budget", [0, -1])
def test_fit_reml_rejects_a_budget_with_no_smoothing_iteration(budget, discrete) -> None:
    """Both searches require at least one iteration to choose a smoothing parameter."""
    df, y = _tiny_frame()
    model = SuperGLM(
        family="poisson", features={"x0": Spline(kind="cr", n_knots=6)}, discrete=discrete
    )
    with pytest.raises(
        ValueError, match=f"max_reml_iter must be at least 1.*got {budget}.*max_reml_iter=None"
    ):
        model.fit_reml(df, y, max_reml_iter=budget)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_max_reml_iter_one_remains_legal(discrete) -> None:
    """Pins that a budget of one runs one smoothing iteration and returns the fit with a warning."""
    df, y = _tiny_frame()
    model = SuperGLM(
        family="poisson", features={"x0": Spline(kind="cr", n_knots=6)}, discrete=discrete
    )
    with pytest.warns(ConvergenceWarning, match="max_reml_iter"):
        model.fit_reml(df, y, max_reml_iter=1)
    diagnostics = model.reml_diagnostics()
    assert diagnostics["n_reml_iter"] == 1
    assert not diagnostics["converged"]
    assert model.result.beta.size > 1
    assert np.all(np.isfinite(model.predict(df)))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize(
    "feature",
    [Numeric(), Spline(kind="cr", n_knots=6, lambda_policy=LambdaPolicy.fixed(1.0))],
    ids=["no-smoothing", "fixed-smoothing"],
)
def test_a_zero_reml_budget_is_legal_with_no_smoothing_to_choose(feature, discrete) -> None:
    """Pins that a zero budget fits as the default does when no smoothing parameter is estimated."""
    df, y = _tiny_frame()
    fits = [
        SuperGLM(family="poisson", features={"x0": feature}, discrete=discrete).fit_reml(
            df, y, max_reml_iter=budget
        )
        for budget in (None, 0)
    ]
    np.testing.assert_array_equal(fits[1].result.beta, fits[0].result.beta)
    assert fits[1].result.converged


def test_selection_path_rejects_zero_max_iter() -> None:
    df, y = _tiny_frame()
    model = SuperGLM(family="poisson", selection_penalty=0.1)
    with pytest.raises(ValueError, match="max_iter must be at least 1"):
        model.fit(df, y, max_iter=0)


def test_fit_pirls_rejects_non_positive_inner_and_outer() -> None:
    from superglm.solvers import fit_pirls

    # Arguments are never reached: validation runs before any array handling.
    with pytest.raises(ValueError, match="max_iter_outer must be at least 1"):
        fit_pirls(
            X=np.zeros((2, 1)),
            y=np.zeros(2),
            weights=np.ones(2),
            family=None,
            link=None,
            groups=[],
            penalty=None,
            max_iter_outer=0,
            weight_semantics="frequency",
        )
    with pytest.raises(ValueError, match="max_iter_inner must be at least 1"):
        fit_pirls(
            X=np.zeros((2, 1)),
            y=np.zeros(2),
            weights=np.ones(2),
            family=None,
            link=None,
            groups=[],
            penalty=None,
            max_iter_inner=0,
            weight_semantics="frequency",
        )


def test_fit_irls_direct_rejects_zero_max_iter() -> None:
    from superglm.solvers import fit_irls_direct

    with pytest.raises(ValueError, match="max_iter must be at least 1"):
        fit_irls_direct(
            X=np.zeros((2, 1)),
            y=np.zeros(2),
            weights=np.ones(2),
            family=None,
            link=None,
            groups=[],
            lambda2=0.0,
            max_iter=0,
            weight_semantics="frequency",
        )


def test_max_iter_one_remains_legal() -> None:
    """The discrete POI loop depends on max_iter=1 (reml/discrete.py:551-578)."""
    df, y = _tiny_frame()
    # Explicit features are load-bearing: with auto-detection the design is
    # intercept-only, beta has shape (0,), and asserting finiteness over it is
    # vacuously true.
    model = SuperGLM(
        family="poisson",
        max_iter=1,
        features={"x0": Numeric(), "x1": Numeric()},
    )
    model.fit(df, y)
    assert model.result.beta.size == 2
    assert np.all(np.isfinite(model.result.beta))
    # The cap genuinely binds here: one step, stopped short of convergence,
    # which is how the discrete POI loop runs PIRLS.
    assert model.result.n_iter == 1
    assert not model.result.converged
