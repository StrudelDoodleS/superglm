"""Curvature-geometry contracts for knots that land on the fitted boundary.

When many rows share a column's lowest value (such as a bonus-malus minimum
or an age floor), quantile placement puts an interior knot on that boundary
for a ``PSpline``. A ``CubicRegressionSpline`` drops a quantile knot on an
end, so one lies there only when stated, which is accepted. The exact fit-time
curvature geometry must work on that layout on the QP engine for both.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import BSpline as SciPyBSpline

from superglm import Constraint, CubicRegressionSpline, PSpline, SuperGLM
from superglm.features._spline_constraints import (
    build_curvature_difference_constraints,
    curvature_difference_operator,
)
from tests._exact_reference import exact_matmul

DEGREE = 3
# 12% of the rows sit exactly at the minimum.  With ``n_knots=10`` the
# ``quantile_rows`` probabilities start at 1 / 11, so the point mass swallows
# the first probability and ``resolve_interior_knots`` returns
# ``interior[0] == x.min()`` exactly.
POINT_MASS_FRACTION = 0.12
N_KNOTS = 10


def _point_mass_at_minimum() -> tuple[np.ndarray, np.random.Generator]:
    rng = np.random.default_rng(0)
    n = 3000
    n_mass = int(POINT_MASS_FRACTION * n)
    x = np.concatenate((np.zeros(n_mass), rng.uniform(1e-9, 1.0, n - n_mass)))
    rng.shuffle(x)
    return x, rng


def _assert_first_interior_knot_is_on_the_boundary(spec_type, **placement) -> None:
    """Fail loudly if the fixture ever stops producing the hard layout."""
    x, _ = _point_mass_at_minimum()
    probe = spec_type(**(placement or dict(n_knots=N_KNOTS, knot_strategy="quantile_rows")))
    probe.build(x)
    assert probe._knots[probe.degree + 1] == probe._lo


def _padded_knots_with_boundary_knot(
    interior: np.ndarray,
    lo: float = 0.0,
    hi: float = 1.0,
    degree: int = DEGREE,
) -> np.ndarray:
    """Reproduce ``assemble_open_knot_vector`` for a chosen interior set."""
    span = hi - lo
    lo_effective = lo - 0.001 * span
    hi_effective = hi + 0.001 * span
    inner = np.concatenate(([lo_effective], interior, [hi_effective]))
    dx_lo = inner[1] - inner[0]
    dx_hi = inner[-1] - inner[-2]
    lower = lo_effective - dx_lo * np.arange(degree, 0, -1)
    upper = hi_effective + dx_hi * np.arange(1, degree + 1)
    return np.concatenate((lower, inner, upper))


def _row_normalized(rows: np.ndarray) -> np.ndarray:
    max_scaled = rows / np.max(np.abs(rows), axis=1)[:, None]
    return max_scaled / np.linalg.norm(max_scaled, axis=1)[:, None]


def _minimum_second_difference(values: np.ndarray) -> float:
    second = np.diff(values, n=2)
    return float(np.min(second) / max(1.0, float(np.max(np.abs(second)))))


@pytest.mark.parametrize("discrete", [False, True])
def test_fit_time_convex_pspline_fits_a_point_mass_at_the_predictor_minimum(discrete):
    _assert_first_interior_knot_is_on_the_boundary(PSpline)
    x, rng = _point_mass_at_minimum()
    y = 2.0 * x**2 + 0.5 * x + rng.normal(0.0, 0.05, x.size)
    frame = pd.DataFrame({"x": x})

    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        discrete=discrete,
        features={
            "x": PSpline(
                n_knots=N_KNOTS,
                knot_strategy="quantile_rows",
                constraint=Constraint.fit.convex,
            )
        },
    ).fit(frame, y)

    fitted = model.predict(frame)
    r_squared = 1.0 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
    grid = pd.DataFrame({"x": np.linspace(x.min(), x.max(), 501)})

    assert model.result.converged
    assert r_squared > 0.99
    assert _minimum_second_difference(model.predict(grid)) >= -1e-8


# --------------------------------------------------------------------------
# CubicRegressionSpline: the clamped vector repeats the knot
# --------------------------------------------------------------------------


def test_curvature_operator_accepts_a_clamped_knot_repeated_onto_the_boundary():
    interior = np.concatenate(([0.0], np.linspace(0.0, 1.0, 11)[1:-1]))
    knots = np.concatenate((np.zeros(DEGREE + 1), interior, np.ones(DEGREE + 1)))
    n_basis = len(knots) - DEGREE - 1
    # The knot on the boundary is not an interior breakpoint of the piecewise
    # linear second derivative, so the exact probe set drops it.
    breakpoints = np.unique(np.clip(knots[DEGREE : n_basis + 1], 0.0, 1.0))

    operator = curvature_difference_operator(knots, DEGREE, domain=(0.0, 1.0))

    assert operator.shape == (n_basis - 3, n_basis)
    reference = np.asarray(
        SciPyBSpline(knots, np.eye(n_basis), DEGREE, extrapolate=False)(breakpoints, nu=2)
    )
    np.testing.assert_allclose(operator, _row_normalized(reference), atol=1e-12)


def _clamped_knots_with_a_repeated_interior_knot(degree: int) -> np.ndarray:
    """Clamped vector whose interior knot 0.5 is repeated ``degree + 1`` times."""
    interior = np.concatenate(([0.2], np.full(degree + 1, 0.5), [0.8]))
    return np.concatenate(
        (np.full(degree + 1, 0.0), interior, np.full(degree + 1, 1.0)),
    )


@pytest.mark.parametrize("degree", [2, 3])
def test_qp_curvature_constraints_reject_a_repeated_interior_knot(degree):
    """A ``degree + 1`` repeat away from the boundary must stay rejected.

    Relaxing the zero-span guard for a knot that lands *on* a fitted boundary
    must not relax it for a coincidence strictly inside the domain: that
    layout splits the spline into independent pieces, the exact probe set
    de-duplicates the repeated breakpoint, and
    ``build_curvature_difference_constraints`` has no rank check to notice the
    rows it lost.
    """
    knots = _clamped_knots_with_a_repeated_interior_knot(degree)
    n_basis = len(knots) - degree - 1
    # Left unguarded this layout silently under-constrains: the probe set has
    # one row per distinct interior breakpoint plus the two domain ends.
    probe_rows = len(np.unique(knots[(knots > 0.0) & (knots < 1.0)])) + 2
    assert probe_rows < n_basis - 2

    with pytest.raises(ValueError, match="positive derivative knot spans"):
        curvature_difference_operator(knots, degree, domain=(0.0, 1.0))
    with pytest.raises(ValueError, match="positive derivative knot spans"):
        build_curvature_difference_constraints(knots, degree, "convex", domain=(0.0, 1.0))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("penalty", ["ssp", "none"])
def test_fit_time_convex_cr_spline_fits_a_point_mass_at_the_predictor_minimum(penalty, monkeypatch):
    """Pins that a convex natural cubic with a stated knot at the minimum fits and stays convex.

    Both penalties stay feasible and match their KKT certificate; ``penalty="none"`` converges.
    """
    import superglm.solvers.irls_direct._qp as irls_direct_qp
    from superglm.solvers.rank import decompose_gram

    real_solve = irls_direct_qp.solve_constrained_qp
    terminal_qp = {}

    def record_working_qp(H, g, A, b, **kwargs):
        result = real_solve(H, g, A, b, **kwargs)
        terminal_qp.update(
            H=H.copy(),
            g=g.copy(),
            A=A.copy(),
            b=b.copy(),
            active=result.active_set,
            tol=kwargs.get("tol", 1e-12),
        )
        return result

    monkeypatch.setattr(irls_direct_qp, "solve_constrained_qp", record_working_qp)
    x, rng = _point_mass_at_minimum()
    knots = np.quantile(x, np.linspace(0.0, 1.0, N_KNOTS + 2)[1:-1])
    _assert_first_interior_knot_is_on_the_boundary(CubicRegressionSpline, knots=knots)
    y = 2.0 * x**2 + 0.5 * x + rng.normal(0.0, 0.05, x.size)
    frame = pd.DataFrame({"x": x})

    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={
            "x": CubicRegressionSpline(
                knots=knots, penalty=penalty, constraint=Constraint.fit.convex
            )
        },
    ).fit(frame, y)

    fitted = model.predict(frame)
    r_squared = 1.0 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
    grid = pd.DataFrame({"x": np.linspace(x.min(), x.max(), 501)})

    # A boundary knot makes the SSP coordinates nearly dependent. A retained
    # solution may fit the curve accurately while failing the original score;
    # only its actual certificate can authorize a convergence claim.
    assert terminal_qp["active"] == []
    beta = np.asarray(model.result.beta, dtype=np.float64)
    H, g, A, b = (np.asarray(terminal_qp[key], dtype=np.float64) for key in "HgAb")
    tol = terminal_qp["tol"]
    unit = np.finfo(float).eps / 2
    gamma = (len(beta) + 2) * unit / (1 - (len(beta) + 2) * unit)
    h_action = np.abs(H) @ np.abs(beta)
    g_action = np.abs(g)
    score_allowance = tol * np.maximum(h_action, g_action) + gamma * (h_action + g_action)
    # Correctly rounded residuals [H, -g] @ [beta; 1] and [A, -b] @ [beta; 1].
    augmented = np.append(beta, 1.0)
    score_residual = exact_matmul((np.column_stack([H, -g]), augmented))
    score_certified = bool(np.all(np.abs(score_residual) <= score_allowance))
    row_action = np.abs(A) @ np.abs(beta)
    primal_allowance = (tol + gamma) * np.maximum(row_action, np.abs(b))
    assert np.all(exact_matmul((np.column_stack([A, -b]), augmented)) >= -primal_allowance)
    assert model.result.converged == score_certified
    assert model.result.termination_reason == (
        "converged" if score_certified else "constraint_kkt_incomplete"
    )
    if penalty == "none":
        # The raw-coordinate control retains a well-conditioned representative
        # on the same boundary-knot layout and must finish with a certificate.
        retained = decompose_gram(terminal_qp["H"]).active_columns
        retained_H = terminal_qp["H"][np.ix_(retained, retained)]
        scale = np.sqrt(np.diag(retained_H))
        condition = np.linalg.cond(retained_H / scale[:, None] / scale[None, :])
        assert condition * gamma < tol
        assert model.result.converged
    assert r_squared > 0.99
    assert _minimum_second_difference(model.predict(grid)) >= -1e-8
