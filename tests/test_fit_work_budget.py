"""Four small canonical fits make a counted number of passes over the rows and repeat only the passes this file names.

The work ledger flags a call whose input an earlier call of the same operation had bit for bit.
This file fails on what does not depend on the floating-point trajectory of a fit, so that no BLAS
build's rounding changes the verdict:

* a pass over the rows (the ledger's ``PASS`` targets: Gram builds, likelihood evaluations, design
  products) that repeats outside ``ROW_PASS_REPEATS`` (and ``QP_ROW_PASS_REPEATS`` for the
  shape-constrained fit), or whose Gram repeats exceed a fraction of the centred systems built plus
  the constrained refit's one first system (a ceiling, so a count below it passes), or that the
  ledger cannot identify.
  A call that declines (the packed and anchor rungs on the exact routes) has no flops and makes no
  pass over the rows, so it is neither listed nor counted;
* the number of passes: once-per-fit stages, one row pass per centred system built, and two moment
  passes per predictor however many smoothing iterations the fit takes.

A call is a repeat when its arrays are bit for bit those of an earlier call and its objects the same
objects; the ledger leaves out the arguments that only carry state or output (``carriers`` of each
target in ``TARGETS``), so a call handed a new carrier at every solve still counts.  Each entry of
``ROW_PASS_REPEATS`` must be repeated by some fit (``QP_ROW_PASS_REPEATS`` by the shape-constrained
one), so the entry of a repeat that is removed fails the file until it is deleted.

Every other repeat, such as a penalty decomposed again or a rank decision on a Gram matrix, takes an
input that is itself the outcome of an iteration, so whether it appears can change with the kernel.
Those are reported in the warnings summary of the run and fail nothing.

One working-model step of a binned fit is counted by itself: the triangle of its penalised Hessian
is inverted once, on a fit whose rank decision forms ``L^-1`` whatever the rounding.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import Categorical, GaussianLS, PSpline, SuperGLM, SuperLSS, cat, s
from superglm.diagnostics.work_ledger import PASS, TARGETS, work_ledger
from superglm.features.constraint import Constraint
from superglm.solvers.irls_direct import _fit, fit_irls_direct

PENALTY = (
    "the penalty matrices are fixed for the fit, yet each smoothing-parameter evaluation "
    "decomposes them again; the cost is the block size cubed, not the row count"
)
ITERATE = (
    "a score or a linear predictor is recomputed at coefficients an earlier evaluation already "
    "visited (an accepted iterate re-entered by the next evaluation, or the final one by the "
    "diagnostics): one pass over the rows each"
)
QP = (
    "the refit under linear constraints after the search builds its first system again at the "
    "weights the last search fit ended at: it runs outside the optimizer, whose initial-data "
    "owner (``_InitialDataReuse``) is gone"
)
FLAT = (
    "once a curve beside a stepped scale has been smoothed flat, the predictor response direction "
    "for a scale step is the same column at every later fit, so its design product repeats: one "
    "pass over the rows per held scale column and round"
)
RANK = "a rank decision on a Gram matrix or factor an earlier decision already saw"
BLAS = "equal to an earlier input only under some BLAS kernels' rounding"

ROW_PASSES = frozenset(target.kind for target in TARGETS if target.role == PASS)

#: ``(operation, caller prefix)`` -> reason, for the passes over the rows that repeat today.  Each
#: entry must still match a repeated row in one of the four fits, so a repeat that is fixed takes its
#: entry with it.
ROW_PASS_REPEATS = {
    ("DesignMatrix.rmatvec", "solvers.centered_system:build_centered_system"): ITERATE,
    ("centred_matvec", "solvers.irls_direct._fit:evaluate_state"): ITERATE,
    ("centred_matvec", "solvers.mode_score:linear_predictor"): ITERATE,
    ("DesignMatrix.rmatvec", "solvers.mode_score:"): ITERATE,
    ("DesignMatrix.rmatvec", "reml.identified:"): ITERATE,
    ("DesignMatrix.rmatvec", "distributional.predictor:score"): ITERATE,
    ("DesignMatrix.matvec", "distributional.layout:predictor_values"): FLAT,
}

#: What only the shape-constrained fit repeats: its first system, once per run.  No other fit may
#: repeat these.
QP_ROW_PASS_REPEATS = {
    ("centered_gram_rhs", "solvers.centered_system:build_centered_system"): QP,
}

#: The other repeats the fits show, to label the report; ``"*"`` matches every operation.
OTHER_REPEATS = {
    ("*", "reml.penalty_algebra:"): PENALTY,
    ("*", "dm_builder:_whitening_map"): PENALTY,
    ("numpy.linalg.eigh", "solvers.centered_system:_equilibrated_block_root"): PENALTY,
    ("numpy.linalg.eigvalsh", "reml.efs_update:"): PENALTY,
    ("numpy.linalg.eigvalsh", "features._spline_penalties:_interval_nodes"): PENALTY,
    ("build_centered_system", "solvers.irls_direct._fit:get_centered_system"): QP,
    ("*", "solvers.rank:_decompose_gram"): RANK,
    ("decompose_gram", "distributional.solver.solver:_initial_coefficients"): RANK,
    ("numpy.linalg.svd", "solvers.rank:_selection_amplification"): BLAS,
    ("numpy.linalg.lstsq", "reml.result:_map_beta_between_bases"): BLAS,
    ("numpy.linalg.matrix_rank", "solvers.constrained_qp:_stationarity_certificate"): BLAS,
    ("numpy.linalg.eigh", "distributional.smoothing.objective:_stable_isolated"): BLAS,
    ("numpy.linalg.cholesky", "distributional.smoothing.newton:newton_direction"): BLAS,
}

#: Each centred system tries the packed rung, then the anchor rung, then the pass over the rows
#: (``centered_gram_rhs``).  The exact routes are served by the last: the first two decline on them,
#: sharing its weights and design, so only ``centered_gram_rhs`` is a pass there.  The discrete
#: route is served by the packed rung and never reaches the others.
DECLINING_RUNGS = ("packed_centered_gram_rhs", "anchor_support_centered_gram_rhs")
ROUTE_GRAM_PASSES = {
    "glm_exact": ("centered_gram_rhs",),
    "glm_shape_constrained": ("centered_gram_rhs",),
    "glm_discrete": ("packed_centered_gram_rhs",),
}
#: Every fit of an exact REML run starts where another ended, so its first system is the final
#: system of that fit, which the optimizer's owner holds (``_InitialDataReuse``): the exact route
#: repeats no Gram pass, on any BLAS kernel (the count of systems moves by one between kernels, the
#: repeats do not).  The one fit the owner does not serve is the shape-constrained refit after the
#: search, which builds its first system again: one pass per run, as ``GRAM_REPEAT_ALLOWANCE``.
#: A ceiling is a fraction of the centred systems built plus that allowance, and a count below it
#: passes.  The discrete route repeats none on this data; a route that builds every system twice
#: repeats half its passes, so the discrete ceiling sits under a half.
GRAM_REPEAT_CEILING = {"glm_exact": 0.0, "glm_shape_constrained": 0.0, "glm_discrete": 0.25}
GRAM_REPEAT_ALLOWANCE = {"glm_shape_constrained": 1}

PREDICTORS = 2  # location and scale of the binned SuperLSS fit
#: Fellner-Schall updates alone from a far start to strict tolerances: many more smoothing iterations.
FORCED = {
    "outer": "efs",
    "initial_lambda": 1e-4,
    "practical_reml": False,
    "reml_tol": 1e-12,
    "reml_plateau_tol": 1e-14,
    "inner_tol": 1e-12,
}


def _frame():
    rng = np.random.default_rng(7)
    n = 400
    frame = pd.DataFrame(
        {"x": rng.uniform(size=n), "z": rng.uniform(size=n), "g": rng.choice(list("abcd"), n)}
    )
    counts = rng.poisson(np.exp(0.3 + np.sin(3 * frame["x"]) + 0.5 * frame["z"])).astype(float)
    gaussian = np.sin(3 * frame["x"]) + np.exp(-1.0 + 0.5 * frame["z"]) * rng.normal(size=n)
    return frame, counts, gaussian


def _glm(discrete=False, increasing=False):
    frame, counts, _ = _frame()
    z = PSpline(n_knots=6, constraint=Constraint.fit.increasing if increasing else None)
    model = SuperGLM(
        family="poisson",
        discrete=discrete,
        features={"x": PSpline(n_knots=6), "z": z, "g": Categorical()},
    )
    return model.fit_reml(frame, counts)


def _lss_binned(**options):
    frame, _, gaussian = _frame()
    family = GaussianLS()
    model = SuperLSS(
        family,
        family.location(s("x", kind="cr", k=6), cat("g")),
        family.scale(s("z", kind="cr", k=5)),
        discrete=True,
    )
    return model.fit_reml(frame, gaussian, **options)


FITS = {
    "glm_exact": _glm,
    "glm_discrete": lambda: _glm(discrete=True),
    "lss_binned": _lss_binned,
    "glm_shape_constrained": lambda: _glm(increasing=True),
}


def _recorded(fit):
    with work_ledger() as ledger:
        fit()
    assert ledger.errors == []
    return ledger


@pytest.fixture(scope="module")
def ledgers():
    return {name: _recorded(fit) for name, fit in FITS.items()}


@pytest.fixture(scope="module")
def forced_lss_ledger():
    return _recorded(lambda: _lss_binned(**FORCED))


def _reason(row, table):
    for (operation, prefix), reason in table.items():
        if operation in ("*", row.operation) and row.caller.startswith(prefix):
            return reason
    return None


def _repeat(row) -> str:
    return f"{row.operation} @ {row.caller}: {row.repeated} of {row.count} calls repeat"


def _served(row) -> bool:
    """A call that declines has no flops; a row with some is a pass over the rows."""
    return row.flops > 0


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("name", list(FITS))
def test_a_fit_repeats_no_pass_over_the_rows_that_is_not_listed(ledgers, name):
    repeated = [row for row in ledgers[name].rows() if row.repeated]
    listed = ROW_PASS_REPEATS | (QP_ROW_PASS_REPEATS if name == "glm_shape_constrained" else {})
    unlisted = [
        _repeat(row)
        for row in repeated
        if row.operation in ROW_PASSES and _served(row) and _reason(row, listed) is None
    ]
    others = [
        f"{_repeat(row)} ({'known' if _reason(row, OTHER_REPEATS) else 'not listed'})"
        for row in repeated
        if row.operation not in ROW_PASSES
    ]
    if others:
        warnings.warn(f"{name}: repeats outside the row passes, not failed:\n" + "\n".join(others))
    unidentified = [
        f"{row.operation} @ {row.caller}: {row.uncounted} of {row.count} calls"
        for row in ledgers[name].rows()
        if row.operation in ROW_PASSES and row.uncounted
    ]

    assert unlisted == []
    # such a call is never a repeat, so a pass handed one could repeat without this file seeing it:
    # declare the argument a carrier of its target (TARGETS) if it carries no input
    assert unidentified == []


@pytest.mark.pins_behaviour
def test_every_listed_repeat_of_a_pass_over_the_rows_still_happens(ledgers):
    def repeated(names):
        return [
            row for name in names for row in ledgers[name].rows() if row.repeated and _served(row)
        ]

    stale = [
        f"{operation} @ {prefix}"
        for table, rows in (
            (ROW_PASS_REPEATS, repeated(ledgers)),
            (QP_ROW_PASS_REPEATS, repeated(["glm_shape_constrained"])),
        )
        for operation, prefix in table
        if not any(row.operation == operation and row.caller.startswith(prefix) for row in rows)
    ]

    assert stale == [], (
        f"no fit repeats these any more; delete the entries from the tables: {stale}"
    )


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("name", ["glm_exact", "glm_shape_constrained"])
def test_the_exact_route_builds_one_system_and_one_gram_pass_per_iteration(ledgers, name):
    ledger = ledgers[name]
    systems = ledger.count("build_centered_system")

    assert systems > 0
    assert ledger.count("centered_gram_rhs") == systems
    for rung in DECLINING_RUNGS:
        assert sum(row.flops for row in ledger.find(rung)) == 0, rung  # none served
    assert ledger.count("build_design_matrix") == ledger.count("finalize_reml_fit") == 1


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("name", list(GRAM_REPEAT_CEILING))
def test_a_route_repeats_at_most_a_fraction_of_its_gram_passes(ledgers, name):
    ledger = ledgers[name]
    systems = ledger.count("build_centered_system")

    assert systems > 0
    for passes in ROUTE_GRAM_PASSES[name]:
        repeated = sum(row.repeated for row in ledger.find(passes))
        allowed = GRAM_REPEAT_CEILING[name] * systems + GRAM_REPEAT_ALLOWANCE.get(name, 0)
        assert repeated <= allowed, f"{passes}: {repeated} of {systems} centred systems"


@pytest.mark.pins_behaviour
def test_the_discrete_route_passes_over_the_bins_once_per_system(ledgers):
    ledger = ledgers["glm_discrete"]
    systems = ledger.count("build_centered_system")

    assert systems > 0
    assert ledger.count("packed_centered_gram_rhs") == systems
    assert sum(row.flops for row in ledger.find("packed_centered_gram_rhs")) > 0  # it served
    assert ledger.count("centered_gram_rhs") == 0  # no pass over the rows themselves
    assert ledger.count("build_design_matrix") == ledger.count("finalize_reml_fit") == 1


@pytest.mark.pins_behaviour
def test_a_binned_superlss_fit_builds_each_stage_once_and_makes_two_moment_passes_per_predictor(
    ledgers, forced_lss_ledger
):
    ledger = ledgers["lss_binned"]
    once = ("compile_predictors", "fit_joint_null_model", "prepare_distributional_fit_state")
    solves = "_fit_dense_fixed_lambda_core"

    assert forced_lss_ledger.count(solves) > ledger.count(
        solves
    )  # the forced fit does iterate more
    for each in (ledger, forced_lss_ledger):
        assert [each.count(stage) for stage in once] == [1, 1, 1]
        assert each.count("MatrixExecutionPlan.moments") == 2 * PREDICTORS


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("no_endpoint_trial")
def test_a_binned_superlss_fit_evaluates_the_whole_likelihood_at_most_every_other_solve():
    """Pins that an ordinary solve adds no evaluation of the whole likelihood of its own.

    A solve's start and its first trial are fused and not counted, so nothing remains of a
    search of ordinary solves, however many it makes (6 to 52 over 27 data sets). Backtracked trials add more when the fit is forced, a count that follows the
    line search and so has no ceiling; an evaluation added to every solve fails this one.

    The search here makes no endpoint trial. With one it assesses an exact face, and each fit
    of an assessment starts afresh and ends where its line search is deciding inside rounding:
    this data then takes 5 to 31 evaluations in 16 or 17 solves by BLAS kernel, which no ceiling
    separates from an evaluation added to every solve.
    """
    ledger = _recorded(_lss_binned)
    evaluations = ledger.count("_evaluate_state_unmeasured")

    solves = ledger.count("_fit_dense_fixed_lambda_core")
    assert solves > 0
    assert evaluations <= 0.5 * solves


def _two_wide_curves():
    """A binned Gaussian fit whose rank decision always forms the factor's inverse.

    Its comparison-matrix bound sits well below the full-rank eigenvalue floor on every kernel.
    """
    frame, _, gaussian = _frame()
    features = {"x": PSpline(n_knots=30), "z": PSpline(n_knots=30)}
    model = SuperGLM("gaussian", features=features, discrete=True, direct_solve="gram")
    return model.fit(frame, gaussian)


def test_one_smoothing_step_inverts_its_hessians_triangle_once():
    """One ``L^-1`` serves the rank decision and the inverse of the Hessian.

    Matches the working-model direct-IRLS step ``reml.discrete`` takes at each outer iteration.
    """
    model = _two_wide_curves()
    design, response = model._dm, _frame()[2]
    with work_ledger() as ledger:
        fit_irls_direct(
            X=design,
            y=response,
            weights=np.ones(design.n),
            family=model._distribution,
            link=model._link,
            groups=model._groups,
            lambda2=0.1,
            max_iter=1,
            direct_solve="gram",
            compute_rank_info=False,
            _return_working_system=True,
            _compute_fit_statistics=False,
            weight_semantics="prior",
        )
    assert ledger.errors == []
    calls = {
        name: sum(row.count for row in ledger.rows() if row.operation.endswith(name))
        for name in ("dpotri", "dtrtri")
    }

    assert calls["dtrtri"] == 1, calls  # the rank decision formed the inverse
    assert calls["dpotri"] == 0, calls  # and nothing formed it again


def test_a_step_frees_the_inverse_the_step_before_it_kept(monkeypatch):
    """A multi-step fit holds at most one ``L^-1`` at a time.

    An IRLS step solves with ``L`` rather than ``pseudo_inverse()``, so each new system must
    clear the earlier step's ``factor_inverse`` before forming its own.
    """
    real = _fit.decompose_gram_if_authoritative
    decisions, formed = [], []

    def recorded(*args, **kwargs):
        assert not any(earlier.factor_inverse for earlier in decisions)
        decisions.append(real(*args, **kwargs))
        formed.append(bool(decisions[-1].factor_inverse))
        return decisions[-1]

    frame, poisson, _ = _frame()
    features = {"x": PSpline(n_knots=30), "z": PSpline(n_knots=30)}
    monkeypatch.setattr(_fit, "decompose_gram_if_authoritative", recorded)
    SuperGLM("poisson", features=features, discrete=True, direct_solve="gram").fit(frame, poisson)

    assert sum(formed) > 1


@pytest.mark.pins_behaviour
def test_a_published_rank_record_holds_no_inverse_of_its_factor():
    """Pins that the published augmented rank record holds no ``L^-1``: one ``p x p`` factor stays.

    Mutation check: if ``pseudo_inverse`` reads ``factor_inverse`` in place, a second array stays.
    """
    model = _two_wide_curves()
    record, p = vars(model.result.rank_info.augmented), model._dm.p
    held = [
        name
        for name, value in record.items()
        for part in (value if isinstance(value, list | tuple) else [value])
        if np.shape(part) == (p, p)
    ]

    assert held == ["cholesky_factor"]
