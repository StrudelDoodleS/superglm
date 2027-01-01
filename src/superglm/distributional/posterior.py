"""Posterior simulation for a fitted distributional (location-scale-shape) model.

One primitive sits under every band, bound, envelope and predictive draw:
draws of the coefficients from ``N(beta_hat, V)`` at the fitted smoothing
parameters (Marra and Wood 2012, *Scand. J. Statist.* 39(1); Wood 2017,
*Generalized Additive Models*, 2nd ed., §6.10), pushed through the predictors
to natural parameters and family quantities. ``kind="corrected"`` adds the
smoothing-parameter term of Wood, Pya and Saefken (2016), *JASA* 111(516).
The max-deviation critical value is Ruppert, Wand and Carroll (2003),
*Semiparametric Regression*, §6.5; expected shortfall is the quantile
integral above the level (Acerbi and Tasche 2002, *J. Banking Finance* 26(7)).
"""

from __future__ import annotations

import hashlib
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Generator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
import scipy.spatial
from numpy.typing import NDArray
from scipy import linalg, special

from superglm._blas_threads import pooled_blas_threads
from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._parallel import parallel_config, pooled_row_blocks
from superglm._utils import declared
from superglm._warn import warn_caller
from superglm.diagnostics.convergence import (
    ConvergenceWarning,
    lss_corrected_covariance_nonstationary_message,
    lss_corrected_covariance_substitute_message,
    lss_corrected_covariance_unavailable_message,
)
from superglm.distributional._common import borrow_law, donors, no_law_rows, row_index
from superglm.distributional._row_design import bounded_predictor_matrices
from superglm.distributional.family import (
    ClassFamily,
    DefaultPredictionFamily,
    DistributionFunctionFamily,
    ExpectedShortfallFamily,
    PriorWeightedDistributionFunctionFamily,
    PriorWeightedExpectedShortfallFamily,
    family_label,
    no_mean,
)
from superglm.distributional.likelihood_identity import rebound_plan_mismatch

# ``prediction_offsets`` is the one resolver of predictor-declared offsets the
# fit and every prediction path already share; restating its rules here is how
# an offset contract drifts between two entry points that must agree.
from superglm.distributional.offsets import prediction_offsets
from superglm.distributional.prediction_design import (
    DESIGN_BLOCK_ROWS,
    DesignRows,
    map_design_blocks,
)
from superglm.distributional.response import require_scalar_response
from superglm.distributional.revision import CORRECTED_COVARIANCE_NEEDS_THE_FIT
from superglm.distributional.shared_noise import shared_of
from superglm.distributional.smoothing.derivatives import LamlDerivatives, laml_derivatives
from superglm.distributional.solver.assembly import dense_predictor_matrices
from superglm.distributional.solver.binned_rows import binned_layout
from superglm.evaluation._tail import row_chance_above
from superglm.features.categorical import unseen_routing_quiet
from superglm.features.hand_drawn import drawn_on, drawn_part
from superglm.features.random_effect import is_free_factor
from superglm.links import SqrtLink, _declared_with, _is_shifted_log_link
from superglm.reml.multi_penalty import (
    _UNIT_ROUNDOFF,
    _gamma,
    _matmul_enclosed,
    _norm_upper,
    _positive_product,
    _upper,
)
from superglm.reml.penalty_algebra import penalty_component_matvec
from superglm.reml.penalty_support import PenaltyNumericalError
from superglm.solvers._structured.arrow import (
    ArrowInverse,
    Matrix,
    is_finite,
    kept,
    row_forms,
)

if TYPE_CHECKING:
    from superglm.inference._sandwich_core import FitBinding, SandwichCovariance

CovarianceKind = Literal["fixed", "corrected", "robust"]
#: Accepted ``covariance=`` values; a ``SandwichCovariance`` resolves to ``"robust"``.
type CovarianceChoice = Literal["fixed", "corrected"] | SandwichCovariance
#: Resolved covariance matrix paired with its kind, returned by ``_resolved_posterior_covariance``.
type Resolved = tuple[Matrix, CovarianceKind]
#: A quantity is a name, a name with one argument, or a callable on ``theta``.
Quantity = str | tuple[Any, ...] | Callable[[NDArray], NDArray]

#: Natural-parameter scratch per row chunk stays under this many bytes.
_CHUNK_BYTES = 256_000_000
#: A quantile function is asked at most this many predictive cells at a time; its scratch is
#: elementwise, so this bounds it whatever the chunk.
_QUANTILE_CELLS = 1 << 16
#: A row summary reads at most this many cells at a time, a row's draws together: one
#: mebibyte, which a core's cache holds, and work enough for threads not to queue for Python.
_PIECE_CELLS = 1 << 17
#: A simultaneous band reads its draws at this many points of the grid at a time.
_GRID_POINTS = 1024
#: A worker pushes about this many predictor draws forward at a time.
_PUSHED_CELLS = 1 << 19
#: Errors a replay of the fit's own derivatives may legitimately raise; a
#: TypeError, AttributeError or LookupError is a defect and propagates.
_REPLAY_FAILURES = (RuntimeError, ValueError, ArithmeticError)
#: Predictive uniforms are drawn strictly inside ``(0, 1)`` by this margin.
_PROBABILITY_MARGIN = 1.0e-12
#: Large finite ``size`` substituted on rows where ``open_sizes`` marks it as running to 0,
#: reducing the negative binomial count component to its Poisson limit.
_POISSON_SIZE = 2.0**40
#: Floor on a pointwise standard error before it divides a deviation.
_MINIMUM_STANDARD_ERROR = 1.0e-20
#: Refusal when a row law is asked of a family that cannot state one.
_PRIOR_WEIGHT_REFUSAL = (
    "{family} has no prior-weighted distribution function, so the row law under non-unit "
    "prior weights is unavailable; pass unit weights, declare frequency semantics, or "
    "implement PriorWeightedDistributionFunctionFamily"
)
_PRIOR_WEIGHT_SHORTFALL_REFUSAL = (
    "{family} has no prior-weighted expected shortfall, so the row law under non-unit "
    "prior weights is unavailable; pass unit weights, declare frequency semantics, or "
    "implement PriorWeightedExpectedShortfallFamily"
)


def _prior_weight_law(
    weights: NDArray | None, n_rows: int | None = None
) -> NDArray[np.float64] | None:
    """Return the weights that change the row law, or ``None`` for the unit law.

    A prior weight of one leaves the law alone, so an all-unit vector collapses
    to ``None`` and every caller then follows the unweighted path bit for bit.
    """
    if weights is None:
        return None
    values = np.asarray(weights, dtype=np.float64)
    shaped = values.ndim == 1 and (n_rows is None or values.shape == (n_rows,))
    if not shaped or not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("weights must give one positive prior weight per row of X")
    return None if bool(np.all(values == 1.0)) else values


@dataclass(frozen=True)
class PosteriorDraws:
    """Coefficient draws in the qualified global coordinates of the fit.

    Generated draws carry portable fit/revision provenance to catch accidental
    reuse. This is not authentication. Manually constructed draws with no
    provenance are name-checked; their coordinates are the caller's responsibility.
    ``dataclasses.replace`` retains provenance when subsetting generated draws.
    """

    coefficients: NDArray[np.float64]
    covariance_kind: CovarianceKind
    seed: int
    coefficient_names: tuple[str, ...]
    provenance: tuple[str, int] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.provenance is not None:
            if (
                not isinstance(self.provenance, tuple)
                or len(self.provenance) != 2
                or not isinstance(self.provenance[0], str)
                or not self.provenance[0]
                or type(self.provenance[1]) is not int
                or self.provenance[1] < 1
            ):
                raise ValueError("provenance must be a (fit identifier, positive revision) tuple")
        values = np.array(self.coefficients, dtype=np.float64, copy=True)
        if values.ndim != 2 or values.shape[0] < 1:
            raise ValueError("posterior draws must be a (draws, coefficients) matrix")
        if not np.all(np.isfinite(values)):
            raise ValueError("posterior draws must be finite")
        names = tuple(self.coefficient_names)
        if len(names) != values.shape[1]:
            raise ValueError("coefficient_names must name every drawn coefficient")
        if self.covariance_kind not in ("fixed", "corrected", "robust"):
            raise ValueError("covariance_kind must be 'fixed', 'corrected', or 'robust'")
        values.setflags(write=False)
        object.__setattr__(self, "coefficients", values)
        object.__setattr__(self, "coefficient_names", names)
        object.__setattr__(self, "seed", int(self.seed))

    @property
    def n_draws(self) -> int:
        return int(self.coefficients.shape[0])


def _smoothing_gradient_names(smoothing: Any) -> tuple[str, ...]:
    """Return the authenticated smoothing row order from terminal evidence.

    The endgame's names (estimated components in penalty order, also the keys
    of ``terminal_gradient``) must be an order-preserving subsequence of
    ``lambdas``: fixed or working-infinity components carry no derivative row.
    """
    gradient = smoothing.terminal_gradient
    if gradient is None:
        raise RuntimeError(
            "the published smoothing Hessian carries no row order; its terminal gradient is absent"
        )
    names = tuple(gradient)
    selected = set(names)
    if tuple(name for name in smoothing.lambdas if name in selected) != names:
        raise RuntimeError("the smoothing Hessian rows do not follow the smoothing lambda order")
    return names


def _smoothing_hessian_names(smoothing: Any) -> tuple[str, ...]:
    """Return the row order of an already-published smoothing Hessian."""
    names = _smoothing_gradient_names(smoothing)
    hessian = np.asarray(smoothing.smoothing_hessian, dtype=np.float64)
    if hessian.shape != (len(names), len(names)):
        raise RuntimeError("the smoothing Hessian is not square over its published names")
    return names


def _authenticated_terminal_fit(fitted: Any, smoothing: Any) -> tuple[Any, Any]:
    """Return the immutable fit state and terminal result eligible for correction."""
    try:
        state = fitted.fit_state
        terminal = fitted.result
    except AttributeError as exc:
        raise RuntimeError(
            "corrected covariance cannot authenticate the fitted terminal state"
        ) from exc
    if (
        state.smoothing is not smoothing
        or state.solver_result is not terminal
        or smoothing.terminal_fit is not terminal
    ):
        raise RuntimeError(
            "corrected covariance cannot authenticate the accepted terminal-result provenance"
        )
    state_identifier = state.family_likelihood_plan_identifier
    terminal_identifier = terminal.family_likelihood_plan_identifier
    if state_identifier != terminal_identifier:
        raise RuntimeError(
            "corrected covariance found a likelihood plan identifier mismatch between "
            "fit state and terminal result"
        )
    if dict(state.lambdas) != dict(smoothing.lambdas):
        raise RuntimeError("corrected covariance found unstable terminal smoothing provenance")
    face = terminal.coefficient_face
    face_names = () if face is None else tuple(face.component_names)
    if tuple(state.exact_face_components) != face_names:
        raise RuntimeError("corrected covariance found unstable terminal active-face provenance")
    return state, terminal


def _substitute_curvature(terminal: Any) -> str | None:
    """The substitute a terminal fit accepted for its observed curvature, if any.

    The terminal policy always requests observed curvature, whatever step
    policy (``coefficient_curvature``) the solver ran, so a Fisher-stepped fit
    whose observed curvature was accepted needs no substitute.
    """
    source = terminal.terminal_curvature.actual_source
    return None if source == "observed" else str(source)


def _posterior_bound_sum(*terms: NDArray) -> NDArray:
    """Add nonnegative bounds without losing their outward direction."""
    total = np.sum(np.asarray(terms, dtype=np.float64), axis=0, dtype=np.float64)
    return _upper(total / (1 - _gamma(len(terms) + 2, _UNIT_ROUNDOFF)))


def _binary_congruence(matrix: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Equilibrate positive variances by exact powers of two.

    Normal exponent scaling is exact. A subnormal result can lose at most
    half a float64 subnormal; one whole subnormal encloses that loss, including
    a nonzero entry which scales to zero. No largest-eigenvalue scale is used.
    """
    diagonal = np.diag(matrix)
    if np.any(diagonal <= 0.0):
        raise ValueError("positive diagonal entries are required for posterior scaling")
    powers = np.frexp(diagonal)[1] // 2
    shifts = -powers[:, None] - powers[None, :]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = np.ldexp(matrix, shifts)
    if not np.all(np.isfinite(scaled)):
        raise ValueError("posterior matrix scaling is numerically unresolved")
    error = np.where(
        (matrix != 0.0) & (np.abs(scaled) < np.finfo(float).tiny),
        np.nextafter(0.0, 1.0),
        0.0,
    )
    return scaled, error, powers


def _smoothing_cholesky(matrix: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    scaled, scaling_error, powers = _binary_congruence(matrix)
    factor = linalg.cholesky(scaled, lower=True, check_finite=False)
    if not np.all(np.isfinite(factor)):
        raise ValueError("the smoothing Hessian factor is nonfinite")
    return scaled, scaling_error, powers, factor


def _certify_smoothing_invertibility(matrix: NDArray, bound: NDArray) -> None:
    """Prove positivity of every symmetric matrix in the input enclosure.

    For any computed square X, ||X (G + delta) X.T - I||_2 < 1 implies
    positive definiteness of G + delta and nonsingularity of X. Bounded
    products check this congruence without assuming an exact Cholesky factor
    or triangular inverse. The Frobenius norm bounds the spectral norm.
    """
    scaled, scaling_error, powers, factor = _smoothing_cholesky(matrix)
    inverse_factor = linalg.solve_triangular(
        factor, np.eye(len(matrix)), lower=True, check_finite=False
    )
    if not np.all(np.isfinite(inverse_factor)):
        raise ValueError("the smoothing Hessian inverse factor is nonfinite")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled_bound = np.ldexp(bound, -powers[:, None] - powers[None, :])
        scaled_bound = np.where(bound == 0.0, 0.0, np.nextafter(scaled_bound, np.inf))
    if not np.all(np.isfinite(scaled_bound)):
        raise ValueError("the smoothing Hessian certificate scaling is unresolved")
    input_error = _posterior_bound_sum(scaling_error, scaled_bound)
    first, first_error = _matmul_enclosed(inverse_factor, scaled)
    metric, metric_error = _matmul_enclosed(first, inverse_factor.T)
    propagated = _positive_product(
        _positive_product(np.abs(inverse_factor), input_error), np.abs(inverse_factor.T)
    )
    defect = _posterior_bound_sum(
        np.abs(metric - np.eye(len(matrix))),
        metric_error,
        _positive_product(first_error, np.abs(inverse_factor.T)),
        propagated,
    )
    if not _norm_upper(defect) < 1.0:
        raise ValueError("the smoothing Hessian certificate does not prove positive invertibility")


def _trusted_smoothing_hessian(
    hessian: NDArray | None,
    certificate: NDArray | None,
    *,
    count: int,
    certificate_fraction: float,
    replayed: bool,
) -> NDArray[np.float64]:
    """Apply the trust fraction and certify positive invertibility of its enclosure."""
    if hessian is None or certificate is None:
        if replayed:
            raise RuntimeError(
                "smoothing derivative replay returned no smoothing Hessian certificate"
            )
        raise RuntimeError("the published smoothing Hessian has no numerical certificate")
    try:
        matrix = np.asarray(hessian, dtype=np.float64)
        bound = np.asarray(certificate, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("the smoothing Hessian and its certificate must be numeric") from exc
    shape = (count, count)
    if matrix.shape != shape or bound.shape != shape:
        raise RuntimeError("the smoothing Hessian and certificate do not cover its active names")
    if (
        not np.all(np.isfinite(matrix))
        or not np.array_equal(matrix, matrix.T)
        or not np.all(np.isfinite(bound))
        or np.any(bound < 0.0)
    ):
        raise RuntimeError("the smoothing Hessian and its certificate are not finite and valid")
    if count == 0:
        return matrix
    if np.any(np.diag(matrix) <= 0.0):
        raise RuntimeError("the smoothing Hessian is not positive definite")
    trust_bar = float(certificate_fraction) * float(np.min(np.diag(matrix)))
    maximum_certificate = float(np.max(bound))
    if not trust_bar > maximum_certificate:
        raise RuntimeError(
            "the smoothing Hessian certificate is too large for corrected covariance"
        )
    try:
        _certify_smoothing_invertibility(matrix, bound)
    except (ValueError, np.linalg.LinAlgError, PenaltyNumericalError) as exc:
        raise RuntimeError(
            "the smoothing Hessian certificate does not establish positive invertibility"
        ) from exc
    return matrix


def _replayed_smoothing_hessian(
    fitted: Any,
    smoothing: Any,
    names: tuple[str, ...] | None,
    state: Any,
    terminal: Any,
) -> tuple[tuple[str, ...], NDArray[np.float64], NDArray[np.float64] | None]:
    """Replay terminal smoothing curvature once, without publishing or caching it.

    Returns ``(names, hessian, smoothing_response)``, where ``names`` matches the
    stationary stop's row order (or the replay's own order when ``names`` is
    ``None``) and ``smoothing_response`` is ``None`` when no coefficients are held.
    """
    rows = state.retained_rows
    if rows is None:
        raise RuntimeError(
            "it kept no retained training rows to replay the smoothing Hessian at its fitted "
            "smoothing parameters and published no Hessian for that point; refit with "
            "retain_rows=True (the default) to get the correction"
        )
    weights = rows.likelihood_weights
    provenance = weights.provenance
    if (
        provenance != state.weight_provenance
        or provenance.contract != state.weight_contract
        or weights.digest != provenance.root_digest
        or not np.array_equal(
            weights.root_take_map,
            np.arange(len(rows.response), dtype=np.intp),
        )
    ):
        raise RuntimeError(
            "retained training rows do not preserve the fitted root weight provenance"
        )
    try:
        likelihood_plan = fitted.family.bind_likelihood(
            rows.response,
            weights,
            rows.observation,
        )
        mismatch = rebound_plan_mismatch(
            likelihood_plan,
            terminal.family_likelihood_plan_identifier,
            terminal.parameter_independent_carrier,
        )
    except _REPLAY_FAILURES as exc:
        raise RuntimeError(
            "corrected covariance could not rebind the fitted likelihood plan "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if (
        state.family_likelihood_plan_identifier != terminal.family_likelihood_plan_identifier
        or mismatch is not None
    ):
        raise RuntimeError(
            "corrected covariance replay produced a different likelihood plan identifier"
        )
    try:
        # A binned layout's derivative passes read their rows from its bin tables,
        # so they need no dense design.
        chunk_size = terminal.resolved_chunk_size
        matrices = (
            bounded_predictor_matrices(fitted.layout, chunk_size=min(chunk_size or 4096, 4096))
            if chunk_size is not None or binned_layout(fitted.layout)
            else dense_predictor_matrices(fitted.layout)
        )
        derivatives = laml_derivatives(
            fitted.family,
            # Replay full LAML second derivatives for held scales; the search uses averaged curvature.
            replace(fitted.layout, held_scales=()),
            rows.response,
            likelihood_plan,
            lambdas=state.lambdas,
            fit=terminal,
            dense_matrices=matrices,
            step=smoothing.config.derivative_step,
            want_hessian=True,
            curvature="terminal",
        )
    except _REPLAY_FAILURES as exc:
        raise RuntimeError(
            "smoothing derivative replay failed for corrected covariance "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if not isinstance(derivatives, LamlDerivatives):
        raise RuntimeError("smoothing derivative replay returned an invalid result")
    if names is not None and derivatives.names != names:
        raise RuntimeError(
            "smoothing derivative replay did not preserve the ordered smoothing names"
        )
    face = terminal.coefficient_face
    rank = kept(terminal, "terminal_rank")
    expected_provenance = (
        rank.method,
        int(rank.rank),
        terminal.terminal_curvature.actual_source,
        () if face is None else tuple(face.component_names),
    )
    if derivatives.provenance != expected_provenance:
        raise RuntimeError("smoothing derivative replay changed the terminal derivative provenance")
    replayed_names = tuple(derivatives.names)
    hessian = _trusted_smoothing_hessian(
        derivatives.hessian,
        derivatives.hessian_certificate,
        count=len(replayed_names),
        certificate_fraction=smoothing.config.hessian_certificate_fraction,
        replayed=True,
    )
    if names is None:
        return replayed_names, hessian, derivatives.response
    stored_gradient = smoothing.terminal_gradient
    stored_certificate = smoothing.terminal_gradient_certificate
    if stored_gradient is None or stored_certificate is None:
        raise RuntimeError("stationary smoothing evidence has no terminal gradient certificate")
    if tuple(stored_gradient) != names or tuple(stored_certificate) != names:
        raise RuntimeError("stationary terminal gradient evidence has inconsistent smoothing names")
    gradient = np.array([stored_gradient[name] for name in names], dtype=np.float64)
    gradient_certificate = np.array([stored_certificate[name] for name in names], dtype=np.float64)
    if (
        not np.all(np.isfinite(gradient))
        or not np.all(np.isfinite(gradient_certificate))
        or np.any(gradient_certificate < 0.0)
    ):
        raise RuntimeError("stationary terminal gradient evidence is not numerically certified")
    disagreement = np.abs(derivatives.gradient - gradient)
    agreement_bound = derivatives.gradient_certificate + gradient_certificate
    # Another processor, or another release, rounds a saved fit's rows otherwise: that moves a
    # slope by far less than the square root of a rounding of the criterion's size.
    rounding = np.finfo(np.float64).eps ** 0.5 * smoothing.config.scale(smoothing.objective)
    if np.any(disagreement > agreement_bound + rounding):
        raise RuntimeError(
            "replayed smoothing derivatives disagree with the stored terminal gradient"
        )
    return names, hessian, derivatives.response


def _correction_inputs(
    fitted: Any, smoothing: Any
) -> tuple[tuple[str, ...], NDArray[np.float64], NDArray[np.float64] | None, str | None]:
    """Return smoothing names, trusted LAML Hessian, ``smoothing_response`` and any open stop reason.

    A stationary stop uses its endgame's Hessian or replays it against the stored
    terminal gradient; any other stop replays at its own terminal point and returns
    its convergence reason for disclosure. Both use the accepted terminal curvature.
    """
    state, terminal = _authenticated_terminal_fit(fitted, smoothing)
    if not smoothing.converged or smoothing.convergence_reason != "stationary":
        replay = _replayed_smoothing_hessian(fitted, smoothing, None, state, terminal)
        return *replay, str(smoothing.convergence_reason)
    if smoothing.smoothing_hessian is None:
        names = _smoothing_gradient_names(smoothing)
        return *_replayed_smoothing_hessian(fitted, smoothing, names, state, terminal), None
    names = _smoothing_hessian_names(smoothing)
    hessian = _trusted_smoothing_hessian(
        smoothing.smoothing_hessian,
        smoothing.smoothing_hessian_certificate,
        count=len(names),
        certificate_fraction=smoothing.config.hessian_certificate_fraction,
        replayed=False,
    )
    return names, hessian, smoothing.smoothing_response, None


def _add_covariance_correction(covariance: NDArray, root: NDArray) -> NDArray:
    """Add a root Gram without losing a sum of tiny positive products.

    Only uniformly tiny rows are scaled up (by exact powers of two), and the
    affected entries are added to the fixed covariance at a common exponent
    before final materialization.
    """
    maximum = np.max(np.abs(root), axis=1, initial=0.0)
    tiny = (maximum > 0.0) & (maximum < np.sqrt(np.finfo(float).tiny))
    powers = np.where(tiny, np.frexp(maximum)[1], 0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if not np.any(tiny):
            return covariance + root @ root.T
        scaled_root = np.ldexp(root, -powers[:, None])
        gram = scaled_root @ scaled_root.T
        if not np.all(np.isfinite(gram)):
            raise ValueError("the corrected covariance Gram is nonfinite")
        shifts = powers[:, None] + powers[None, :]
        changed = shifts != 0
        fixed = covariance[changed]
        correction = gram[changed]
        shift = shifts[changed]
        fixed_exponent = np.frexp(fixed)[1]
        correction_exponent = np.frexp(correction)[1] + shift
        common = np.maximum(fixed_exponent, correction_exponent)
        common = np.where(fixed == 0.0, correction_exponent, common)
        common = np.where(correction == 0.0, fixed_exponent, common)
        total = np.ldexp(fixed, -common) + np.ldexp(correction, shift - common)
        result = covariance + gram
        result[changed] = np.ldexp(total, common)
    return result


def posterior_covariance(fitted: Any, *, kind: CovarianceChoice = "fixed") -> NDArray[np.float64]:
    """Return the posterior coefficient covariance in global coordinates.

    ``kind="fixed"`` is the Bayesian covariance at the fitted smoothing
    parameters. ``kind="corrected"`` adds the first-order smoothing-parameter
    term of Wood, Pya and Saefken (2016, section 4), ``V + J V_rho J'``, with
    ``J = d beta_hat / d rho`` and ``V_rho`` the inverse negative-LAML Hessian
    in ``rho = log lambda``, taken from the Newton endgame or replayed once
    from retained training rows (checked against the stored terminal gradient,
    never cached).

    A fit not stopped at a certified stationary point (every ``outer="efs"``
    fit, and a default fit whose plateau stood) gets the correction about its fitted point, with a
    ``ConvergenceWarning``. Where no correction can be formed, the fixed
    covariance is returned with a ``ConvergenceWarning`` naming the cause (as
    mgcv's ``vcov(unconditional=TRUE)`` falls back to ``Vp``). A fit with no
    estimated smoothing parameter returns the fixed covariance. A fit that
    accepted a substitute curvature (Fisher or nearest semidefinite) uses it
    throughout (Wood, Pya and Saefken 2016 §3.3.1; Wood and Fasiolo 2017 §3),
    disclosed with a ``ConvergenceWarning``.

    Under ``cluster=``, both ``"fixed"`` and ``"corrected"`` return the joint
    leave-one-cluster-out covariance including the smoothing-estimation
    allowance.
    """
    return np.array(_resolved_posterior_covariance(fitted, kind)[0], dtype=np.float64)


def fit_binding(fitted: Any) -> FitBinding:
    """Return the :class:`FitBinding` identifying ``fitted`` by fit id, likelihood plan, revision and coefficients."""
    from superglm.inference._sandwich_core import FitBinding, coef_digest

    state = fitted.fit_state
    return FitBinding(
        model_kind="SuperLSS",
        data_digest=state.result.fit_id.encode(),
        specification_digest=state.family_likelihood_plan_identifier.encode(),
        fit_revision=state.revision,
        repair_revision=0,
        coef_digest=coef_digest(0.0, fitted.coefficients),
    )


def _bound_covariance(fitted: Any, covariance: Any) -> NDArray[np.float64]:
    """Validate that ``covariance`` is an available :class:`SandwichCovariance` for ``fitted`` and return its matrix."""
    from superglm.inference._sandwich_core import SandwichCovariance

    if not isinstance(covariance, SandwichCovariance):
        raise ValueError(
            "covariance must be 'fixed' or 'corrected', or an available sandwich_covariance() result"
        )
    matrix = covariance.require_available(fit_binding(fitted)).covariance
    assert matrix is not None
    return matrix


def _resolved_posterior_covariance(fitted: Any, kind: CovarianceChoice) -> Resolved:
    """Return the covariance as the fit keeps it and its kind, which a fallback makes ``"fixed"``."""
    if (shared := shared_of(fitted, kind)) is not None and kind in ("fixed", "corrected"):
        return shared.errors, cast(CovarianceKind, kind)  # It allows for the smoothing either way.
    covariance = kept(fitted.inference, "covariance")
    if kind == "fixed":
        return covariance, "fixed"
    if kind != "corrected":
        return _bound_covariance(fitted, kind), "robust"
    if fitted.fit_state.hand_edit is not None:
        raise ValueError(CORRECTED_COVARIANCE_NEEDS_THE_FIT)

    smoothing = fitted.smoothing
    if smoothing is None or smoothing.convergence_reason == "fixed_only":
        return covariance, "corrected"
    shape = getattr(fitted.fit_state, "shape_fit", None)
    if shape is not None and shape.binds:
        return _conditional_covariance(
            covariance,
            "a shape rule binds in this fit, which holds it on the rule's face, and the "
            "smoothing correction is formed only about a fit that is free of its rules",
        )
    terminal = fitted.result
    if not terminal.converged:
        cause = (
            f"its final coefficient fit did not converge (reason "
            f"{terminal.convergence_reason!r}), and J = d beta / d rho exists by the implicit "
            "function theorem only at a maximum of the penalized likelihood; model.diagnose() "
            "explains the stop"
        )
        return _conditional_covariance(covariance, cause)
    try:
        corrected, open_stop, substitute = _smoothing_corrected_covariance(
            fitted, smoothing, covariance
        )
    except RuntimeError as exc:
        return _conditional_covariance(covariance, str(exc))
    if corrected is None:
        return covariance, "corrected"
    if open_stop is not None:
        warnings.warn(
            lss_corrected_covariance_nonstationary_message(
                open_stop,
                newton_can_help=smoothing.config.outer != "efs+newton"
                and getattr(
                    getattr(fitted.family, "capabilities", None), "continuous_curvature", False
                ),
            ),
            ConvergenceWarning,
            stacklevel=3,
        )
    if substitute is not None:
        warnings.warn(
            lss_corrected_covariance_substitute_message(substitute),
            ConvergenceWarning,
            stacklevel=3,
        )
    if not isinstance(corrected, ArrowInverse):
        corrected = _posterior_symmetric_matrix(corrected)
    return corrected, "corrected"


def _conditional_covariance(covariance: Matrix, cause: str) -> tuple[Matrix, CovarianceKind]:
    """Disclose why no correction was formed and return the conditional covariance."""
    warnings.warn(
        lss_corrected_covariance_unavailable_message(cause),
        ConvergenceWarning,
        stacklevel=4,
    )
    return covariance, "fixed"


def _smoothing_corrected_covariance(
    fitted: Any, smoothing: Any, covariance: Matrix
) -> tuple[Matrix | None, str | None, str | None]:
    """Form ``V + J V_rho J'``; ``None`` when no smoothing parameter was estimated."""
    names, rho_hessian, jacobian, open_stop = _correction_inputs(fitted, smoothing)
    substitute = _substitute_curvature(fitted.result)
    components = {component.name: component for component in fitted.layout.penalties}
    missing = [name for name in names if name not in components]
    if missing:
        raise RuntimeError(f"the smoothing Hessian names no layout penalty: {missing}")

    if not names:
        return None, None, None
    if jacobian is None:
        beta = np.asarray(fitted.result.coefficients, dtype=np.float64)
        pull = np.zeros((len(beta), len(names)))
        for column, name in enumerate(names):
            block = components[name].group_sl
            pull[block, column] = -float(smoothing.lambdas[name]) * penalty_component_matvec(
                components[name], beta[block]
            )
        jacobian = np.asarray(fitted.result.solve_terminal(pull), dtype=np.float64)
    # Hold unestimated directions fixed here too, matching the fixed covariance.
    if fitted.layout.informed is not None:
        columns, holds, _ = fitted.layout.informed
        jacobian = np.array(jacobian)
        jacobian[columns] = holds @ jacobian[columns]

    # Apply every admitted smoothing direction. Forming H^-1 separately both
    # introduces an unrelated pinv cutoff and can overflow an unused inverse
    # even when the covariance correction itself is representable.
    try:
        _, _, powers, factor = _smoothing_cholesky(rho_hessian)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scaled_jacobian = np.ldexp(jacobian.T, -powers[:, None])
            restored = np.ldexp(scaled_jacobian, powers[:, None])
        if not np.all(np.isfinite(scaled_jacobian)) or not np.array_equal(restored, jacobian.T):
            raise ValueError("the smoothing Jacobian scaling is unresolved")
        correction_root = linalg.solve_triangular(
            factor, scaled_jacobian, lower=True, check_finite=False
        ).T
        corrected = (
            covariance.plus(correction_root)
            if isinstance(covariance, ArrowInverse)
            else _add_covariance_correction(covariance, correction_root)
        )
        if not is_finite(corrected):
            raise ValueError("the corrected posterior covariance is nonfinite")
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise RuntimeError("the corrected posterior covariance could not be represented") from exc
    return corrected, open_stop, substitute


def _posterior_draw_count(n_draws: int) -> int:
    count = int(n_draws)
    if count < 2:
        raise ValueError("n_draws must be at least 2 to summarise a posterior")
    return count


def _posterior_symmetric_matrix(matrix: NDArray) -> NDArray:
    """Preserve equal entries and average only unequal off-diagonal pairs."""
    symmetric = np.array(matrix, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(symmetric)):
        raise ValueError("the posterior covariance must be finite")
    rows, columns = np.triu_indices(len(symmetric), k=1)
    left, right = symmetric[rows, columns], symmetric[columns, rows]
    changed = left != right
    safe = np.maximum(np.abs(left), np.abs(right)) <= np.finfo(float).max / 2
    values = left.copy()
    values[changed & safe] = (left[changed & safe] + right[changed & safe]) * 0.5
    values[changed & ~safe] = left[changed & ~safe] * 0.5 + right[changed & ~safe] * 0.5
    symmetric[rows, columns] = symmetric[columns, rows] = values
    return symmetric


def _posterior_covariance_factor(matrix: NDArray) -> NDArray:
    """The draw factor ``D S``, ``S`` the principal square root of ``G = D^-1 V D^-1``.

    ``D`` is the exact power-of-two scaling of the variances. The PSD root is unique
    (Higham, *Functions of Matrices*, 2008, Thm 1.29), so one seed draws alike whatever
    eigenvector signs or bases a LAPACK build returns, to rounding where ``G`` is
    definite; a null eigenvalue's rounding sign can still move a draw by about
    ``sqrt(u ||G||)``. Every positive eigenvalue is kept, however small. A negative
    mode is clipped only if the eigensolver's ``F = Q L^(1/2)`` reconstructs ``G``
    within ``gamma_(4n+8) max(||G||_F, || |F| |F'| ||_F)``; then ``S = F Q'``.
    """
    resolved = _posterior_symmetric_matrix(matrix)
    diagonal = np.diag(resolved)
    if np.any(diagonal < 0.0):
        raise ValueError("the posterior covariance has a negative marginal variance")
    active = np.flatnonzero(diagonal > 0.0)
    if np.any(resolved[diagonal == 0.0] != 0.0):
        raise ValueError("the posterior covariance is not positive semidefinite at zero variance")
    result = np.zeros_like(resolved)
    if not len(active):
        return result
    try:
        scaled, scaling_error, powers = _binary_congruence(resolved[np.ix_(active, active)])
        values, vectors = np.linalg.eigh(scaled)
        # The eigensolver's own factor is checked, so the decision is the same whatever the
        # symmetric root's one further product rounds to; the root is formed from it after.
        factor = vectors * np.sqrt(np.maximum(values, 0.0))
        reconstruction, reconstruction_error = _matmul_enclosed(factor, factor.T)
        error = _norm_upper(
            _posterior_bound_sum(
                np.abs(reconstruction - scaled),
                reconstruction_error,
                scaling_error,
            )
        )
        operation_scale = max(
            _norm_upper(scaled),
            _norm_upper(_positive_product(np.abs(factor), np.abs(factor.T))),
        )
        target = _gamma(4 * len(active) + 8) * operation_scale
        if not error <= target:
            raise ValueError(
                "the posterior covariance is not positive semidefinite at arithmetic resolution; "
                "its square root reconstruction is unresolved"
            )
        root = factor @ vectors.T
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            original_root = np.ldexp(root, powers[:, None])
            restored = np.ldexp(original_root, -powers[:, None])
        if not np.all(np.isfinite(original_root)) or not np.array_equal(restored, root):
            raise ValueError("the posterior covariance root scaling is unresolved")
    except (np.linalg.LinAlgError, PenaltyNumericalError) as exc:
        raise ValueError("the posterior covariance square root is numerically unresolved") from exc
    result[np.ix_(active, active)] = original_root
    return result


def _posterior_draws_from_covariance(
    fitted: Any,
    matrix: Matrix,
    count: int,
    *,
    covariance: CovarianceKind = "fixed",
    seed: int = 42,
) -> PosteriorDraws:
    """Draw coefficients from one already-resolved posterior covariance.

    The draws are centred on the coefficients the model predicts with, so a
    hand-edited model's draws, bounds and predictions describe the same curve.
    """
    beta = np.asarray(fitted.prediction_coefficients, dtype=np.float64)
    if matrix.shape != (len(beta), len(beta)):
        raise ValueError("the posterior covariance does not match the fitted coefficients")

    width = matrix.draw_width if isinstance(matrix, ArrowInverse) else len(beta)
    normals = np.random.default_rng(seed).standard_normal((count, width))
    if isinstance(matrix, ArrowInverse):
        moves = matrix.draws(normals)
    else:
        # BLAS's own threads slow the eigensolver: 16 took 11 times as long as one at 1,400.
        with pooled_blas_threads():
            moves = normals @ _posterior_covariance_factor(np.asarray(matrix, dtype=np.float64)).T
    return PosteriorDraws(
        coefficients=beta + moves,
        covariance_kind=covariance,
        seed=int(seed),
        coefficient_names=tuple(fitted.layout.coefficient_names),
        provenance=_draw_provenance(fitted),
    )


#: A splice's reading, ``SplicedFit``, lives in this module, which imports this one; it is
#: loaded only once a splice is read, so a fit read before then is not one.
_SPLICE_LAW = "superglm.distributional.splice_law"


def _spliced(fitted: Any) -> bool:
    """Whether ``fitted`` is a splice's reading, whose posterior is its pieces'.

    Python lists a module in ``sys.modules`` before running its body, so another thread may
    still be importing it: until its body defines ``SplicedFit``, no reading exists.
    """
    reading = getattr(sys.modules.get(_SPLICE_LAW), "SplicedFit", None)
    return reading is not None and isinstance(fitted, reading)


def _draw_provenance(fitted: Any) -> tuple[str, int]:
    """The (fit identifier, revision) stamped on draws and checked when they are reused.

    Draws are centred on the coefficients the model predicts with, so a hand
    edit names its coefficients in the identifier: draws from the fit, or from
    another edit, are refused by an edited model and the other way round.
    """
    state = fitted.fit_state
    identifier = state.result.fit_id
    if state.hand_edit is not None:
        coefficients = np.ascontiguousarray(state.hand_edit.coefficients, dtype=np.float64)
        identifier = f"{identifier}+edit:{hashlib.sha256(coefficients.tobytes()).hexdigest()[:16]}"
    return identifier, state.revision


def posterior_draws(
    fitted: Any,
    n_draws: int = 1000,
    *,
    covariance: CovarianceChoice = "fixed",
    seed: int = 42,
) -> PosteriorDraws:
    """Draw coefficients from ``N(beta_hat, V)`` with a checked principal square root.

    ``beta_hat`` is what the model predicts with; after a hand edit that is the
    edit, with the fit's ``V``.

    ``V`` may be rank deficient: zero-variance rows stay zero, and a negative
    mode is clipped only when a bounded reconstruction shows the covariance
    agrees at arithmetic resolution, otherwise it is an error. One
    ``default_rng(seed)`` stream serves every draw, so results never depend
    on a later pushforward's row chunking. The square root is unique, so
    whatever basis its eigensolver returns, one seed draws the same coefficients
    on every platform: to rounding where ``V`` is definite, and to about
    ``sqrt(u ||G||)`` of each coefficient's standard deviation along a null
    direction, whose eigenvalue LAPACK builds may round to either side of zero.
    ``G`` is ``V`` scaled to unit-order variances by powers of two. A fit with a
    many-level random effect draws its other coefficients first, then each level
    given them.

    A splice's reading (``splice_law.SplicedFit``) draws one independent draw per piece.
    """
    if _spliced(fitted):
        return fitted.posterior_draws(n_draws, covariance=covariance, seed=seed)
    count = _posterior_draw_count(n_draws)
    matrix, resolved = _resolved_posterior_covariance(fitted, covariance)
    return _posterior_draws_from_covariance(
        fitted,
        matrix,
        count,
        covariance=resolved,
        seed=seed,
    )


def _resolved_chunk_rows(chunk_rows: int | None, *, n_draws: int, n_parameters: int) -> int:
    if chunk_rows is None:
        return max(1, int(_CHUNK_BYTES // (8 * max(n_draws, 1) * max(n_parameters, 1))))
    rows = int(chunk_rows)
    if rows < 1:
        raise ValueError("chunk_rows must be a positive number of rows")
    return rows


def posterior_parameters(
    fitted: Any,
    X: FrameLike | EagerFrame,
    draws: PosteriorDraws,
    *,
    offsets: Mapping[str, NDArray] | None = None,
    chunk_rows: int | None = None,
    name_levels: bool = True,
    shift: NDArray[np.float64] | None = None,
    designs: list[tuple[slice, dict[str, Any]]] | None = None,
) -> Generator[tuple[slice, NDArray[np.float64]], None, None]:
    """Yield ``(row_slice, theta)`` blocks of shape ``(draws, rows, parameters)``.

    ``name_levels`` emits the consolidated prediction warning (unseen or
    population-curve levels, undetermined rows, and predictors held at the
    fitted value); a caller that already warned on the frame passes ``False``.
    ``shift``, one value per row and parameter, is added to every draw's
    predictors on the link scale before the inverse link: a hand edit's change
    in predictor, which moves each draw as it moved the fit.

    Each predictor's local prediction design multiplies the draw matrix on the
    link scale, the predictor offset is added there, and the fitted inverse link
    maps to the natural parameter. The design is formed in blocks of
    at most ``DESIGN_BLOCK_ROWS`` rows, never for the whole frame; changing chunk or
    block sizes may change matrix-product roundoff. ``designs``, the frame's
    blocks as ``_frame_designs`` forms them, is read in their place by a caller
    that pushes several sets of draws to the same rows: the parameters then
    come as one block of every row, the same to rounding.

    A parameter its link keeps between two walls (a generalized Pareto shape, a
    Tweedie power, a two-piece skew) is drawn on its own scale instead, by the
    delta method: ``g(eta_hat) + g'(eta_hat) (eta - eta_hat)``, ``g`` the inverse
    link and ``eta_hat`` the row's fitted predictor, clipped at the lower wall
    and reflected at the upper.
    The link only keeps the search inside the walls, and near one it is so flat
    that draws through it land on one wall or the other. On the parameter's own
    scale the likelihood is regular (Smith 1985, *Biometrika* 72, for the
    generalized Pareto shape). This is a first-order approximation made row by
    row. At the wall itself the fit has no curvature on the link scale, so the
    draws hold the parameter there and do not carry its uncertainty; at
    covariate values unlike any the fit saw, they can still be too wide.

    A ``mean`` or ``location`` predictor stays at its fitted value in every draw
    on rows scored at a separated categorical level or pair (every training
    response is 0), where the effect has no finite estimate; a scalar ``size``
    predictor (intercept-only, unfloored ``LogLink``) also stays at its fitted
    value across all rows when its log-scale standard error is missing or exceeds
    1 (``link_predictors.held_in_draws``). A ``size`` predictor with terms stays at its
    fitted value on rows where training data leave it without an estimate
    (``link_predictors.open_sizes``); :func:`posterior_predictive` draws counts from the
    Poisson limit on such rows when the size runs to 0. Elsewhere, when a size predictor with
    terms has log-scale SE above 1 or sits at the Poisson limit, ``1 / size`` is drawn along its
    tangent and floored at 0 (``link_predictors.RowDraws``).

    A draw whose predictor for a parameter leaves its link's declared domain
    (``eta <= 0`` under a negative-power ``PowerLink``) has no value of that
    parameter: that cell is NaN, as is any draw outside parameter support on a
    row that has no value of some parameter at the fit (for example, through
    overflow). A splice's reading pushes each piece's draw through that piece
    (``splice_law.SplicedFit.posterior_parameters``).
    """
    if _spliced(fitted):
        yield from fitted.posterior_parameters(
            X,
            draws,
            offsets=offsets,
            chunk_rows=chunk_rows,
            name_levels=name_levels,
            shift=shift,
            designs=designs,
        )
        return
    for rows, block, outside in _posterior_blocks(
        fitted,
        X,
        draws,
        offsets=offsets,
        chunk_rows=chunk_rows,
        name_levels=name_levels,
        shift=shift,
        designs=designs,
    ):
        if outside.any():
            block[outside] = np.nan
        yield rows, block


def _frame_designs(fitted: Any, X: FrameLike | EagerFrame) -> list[tuple[slice, dict[str, Any]]]:
    """Every predictor's prediction design on ``X``'s rows, in blocks of
    ``DESIGN_BLOCK_ROWS``, for ``posterior_parameters``' ``designs``. The caller holds a
    matrix with a row per observation, so it bounds the frame's size."""
    if _spliced(fitted):
        return fitted.frame_designs(X)
    return map_design_blocks(
        as_eager_frame(X), fitted.compiled_predictors, fitted.layout, lambda r, local: (r, local)
    )


def _posterior_blocks(
    fitted: Any,
    X: FrameLike | EagerFrame,
    draws: PosteriorDraws,
    *,
    offsets: Mapping[str, NDArray] | None,
    chunk_rows: int | None,
    name_levels: bool,
    shift: NDArray[np.float64] | None = None,
    designs: list[tuple[slice, dict[str, Any]]] | None = None,
    held: NDArray[np.bool_] | None = None,
    centre: Callable[[DesignRows, slice], NDArray] | None = None,
    stretch: NDArray[np.float64] | None = None,
) -> Generator[tuple[slice, NDArray[np.float64], NDArray[np.bool_]], None, None]:
    """Yield ``posterior_parameters`` blocks and their out-of-domain mask.

    Declared-domain exits hold ``inverse_on_domain``'s interior stand-in, whereas
    out-of-support draws on rows missing at the fit hold NaN so distribution readers
    can replace them via ``borrow_law`` before blanking. ``held`` forwards to
    ``RowDraws`` (defaulting to ``held_in_draws(fitted, frame, said=name_levels)``);
    ``centre``, when given, returns the link-scale shift subtracted from log-linked
    mean draws; ``stretch`` forwards to ``RowDraws``.
    """
    from superglm.distributional.link_predictors import (
        RowDraws,
        draw_the_tail_index,
        held_in_draws,
    )

    _check_draws(fitted, draws)
    layout = fitted.layout
    frame = as_eager_frame(X)
    n_observations = len(frame)
    n_parameters = len(layout.predictors)
    rows_per_chunk = _resolved_chunk_rows(
        chunk_rows, n_draws=draws.n_draws, n_parameters=n_parameters
    )
    if designs is not None:
        rows_per_chunk = max(n_observations, 1)
    beside = _beside_coefficients(fitted, frame, offsets)
    if held is None:
        # Emit one consolidated notice for the whole frame rather than per design block.
        held = held_in_draws(fitted, frame, said=name_levels, offsets=offsets)
    if shift is not None:
        shift = np.asarray(shift, dtype=np.float64)
        if shift.shape != (n_observations, n_parameters) or not np.all(np.isfinite(shift)):
            raise ValueError("shift must be finite, one value per row and parameter")
    row_draws = RowDraws(fitted, frame, draws.seed, held, stretch)

    def predictors(coefficients: NDArray, rows: slice, design: DesignRows, index: int) -> NDArray:
        state = layout.predictors[index]
        eta = design.predictors(coefficients[:, state.coefficient_slice])
        eta += beside[state.name][rows][None, :]
        if shift is not None:
            eta += shift[rows, index][None, :]
        return eta

    def pushforward(
        rows: slice, local: dict[str, DesignRows], first: int, block: NDArray, outside: NDArray
    ) -> None:
        cells = slice(rows.start - first, rows.stop - first)

        def pushed(coefficients: NDArray, index: int) -> NDArray:
            return predictors(coefficients, rows, local[layout.predictors[index].name], index)

        at_fit = partial(pushed, fitted.prediction_coefficients[None, :])

        def missing() -> NDArray[np.bool_]:
            """Return rows missing any parameter at the fit.

            Evaluated lazily only when a posterior draw leaves parameter support.
            """
            return np.any([fitted.values_or_gaps(at_fit(i)[0], i)[1] for i in etas], axis=0)

        etas = {index: pushed(draws.coefficients, index) for index in range(n_parameters)}
        draw_the_tail_index(fitted, etas, at_fit)
        for index, eta in etas.items():
            if centre is not None and index == _log_mean(fitted):
                # Excludes unseen-level draws, which are added below.
                eta -= centre(local[layout.predictors[index].name], rows)
            about = row_draws.settle(eta.T, rows, index, lambda: at_fit(index).T)
            values, lost = _drawn_parameter(
                fitted, eta, index, lambda: about().T, frame, rows, missing, 0
            )
            block[:, cells, index] = values
            outside[:, cells, index] = lost

    # Many draws make a chunk few rows, and its blocks fewer still, so every worker has one.
    block_rows = min(DESIGN_BLOCK_ROWS, max(1, _PUSHED_CELLS // draws.n_draws))
    for start in range(0, n_observations, rows_per_chunk):
        stop = min(start + rows_per_chunk, n_observations)
        block = np.empty((draws.n_draws, stop - start, n_parameters), dtype=np.float64)
        outside = np.zeros(block.shape, dtype=bool)
        push = partial(pushforward, first=start, block=block, outside=outside)
        if designs is None:
            map_design_blocks(
                frame,
                fitted.compiled_predictors,
                layout,
                push,
                start=start,
                stop=stop,
                block_rows=block_rows,
            )
        else:
            _pushed(designs, push)
        yield slice(start, stop), block, outside


def _beside_coefficients(
    fitted: Any, frame: EagerFrame, offsets: Mapping[str, NDArray] | None
) -> dict[str, NDArray[np.float64]]:
    """Return each parameter's fixed additive term beside its design-times-coefficients predictor.

    Sums the parameter's offset with any hand edits carried beside its compiled terms,
    both shared across all posterior draws.
    """
    beside = prediction_offsets(fitted.fit_state.predictor_templates, frame, offsets)
    for built in fitted.compiled_predictors:
        for name, spec in built.compiled.specs.items():
            if drawn_on(spec) is not None:
                beside[built.name] = beside[built.name] + drawn_part(spec, frame.column_array(name))
    return beside


def _check_draws(fitted: Any, draws: PosteriorDraws) -> None:
    """Refuse draws of another fit's coefficients."""
    if not isinstance(draws, PosteriorDraws):
        raise TypeError("draws must be a PosteriorDraws")
    if draws.coefficient_names != tuple(fitted.layout.coefficient_names):
        raise ValueError("draw coefficient names do not match the fitted layout")
    if draws.provenance is not None and draws.provenance != _draw_provenance(fitted):
        raise ValueError("posterior draws belong to a different fit or revision")


def _drawn_parameter(
    fitted: Any,
    eta: NDArray[np.float64],
    index: int,
    at_fit: Callable[[], NDArray[np.float64]],
    frame: EagerFrame,
    rows: slice,
    missing: Callable[[], NDArray[np.bool_]],
    draws_axis: int,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Map drawn predictors ``eta`` to natural parameters and their gap mask.

    Declared-domain exits keep ``inverse_on_domain``'s interior stand-in. Only when
    a draw leaves parameter support is ``missing()`` called: rows it marks (missing
    a parameter at the fit) become NaN and masked, while any other raises
    ``ValueError`` naming the first affected row's categorical levels for non-mean,
    non-location parameters. Bounded two-wall links draw around ``at_fit()``.
    """
    values, outside = fitted.inverse_on_domain(eta.reshape(-1), index)
    values = values.reshape(eta.shape)
    link = fitted.layout.predictors[index].link
    delta_inverse = cast("Callable | None", declared(link, "delta_inverse"))
    if delta_inverse is not None:
        values = delta_inverse(eta, at_fit())
    parameter, outside = fitted.family.parameters[index], outside.reshape(eta.shape)
    values = parameter.support.inside(values)
    inside = parameter.support.contains(values)
    if not np.all(inside):
        gone = np.expand_dims(missing(), draws_axis) & ~inside
        values, outside, inside = np.where(gone, np.nan, values), outside | gone, inside | gone
    if not np.all(inside):
        refusal = f"Posterior draws put {parameter.name} outside its supported range"
        row = rows.start + int(np.argmin(inside.all(axis=draws_axis)))
        specs = fitted.compiled_predictors[index].compiled.specs
        factors = [term for term, spec in specs.items() if is_free_factor(spec)]
        at = ", ".join(f"{term!r} {str(frame.column_array(term)[row])!r}" for term in factors)
        # Mean and location predictors hold separated levels at the fit, so another cause applies.
        if at and parameter.role not in ("mean", "location"):
            refusal += (
                f" on a row at {at}. If a level has too little data to determine "
                f"{parameter.name}, remove the term from {parameter.name} or merge that "
                "level with one that has enough observations (and responses above 0 for "
                "count models), and refit."
            )
        raise ValueError(refusal)
    return values, outside


def _pushed(designs: list[tuple[slice, dict[str, Any]]], pushforward: Callable) -> None:
    """``pushforward`` over held design blocks, with the single-threaded BLAS a pooled run of
    more than one block gives each block."""
    with pooled_blas_threads() if len(designs) > 1 else nullcontext():
        for rows, local in designs:
            pushforward(rows, local)


def _no_value_error(fitted: Any, rows: NDArray[np.bool_], parameters: NDArray[np.bool_], what: str):
    """The named refusal of ``rows``, which have no value of the ``parameters`` marked, for ``what``.

    For an aggregate that cannot leave a row out, as a total over the rows.
    """
    from superglm.links import declared_eta_domain
    from superglm.model.base import _no_mean_error

    states = [state for state, lost in zip(fitted.layout.predictors, parameters) if lost]
    limited = any(declared_eta_domain(state.link) is not None for state in states)
    return _no_mean_error(
        np.flatnonzero(rows),
        int(rows.size),
        " and ".join(dict.fromkeys(type(state.link).__name__ for state in states)),
        what,
        ", or refit with a log link" if limited else "",
        value="value of " + ", ".join(repr(state.name) for state in states),
    )


def _warn_no_posterior_value(
    fitted: Any, rows: NDArray[np.bool_], parameters: NDArray[np.bool_], what: str, *, draws: bool
) -> None:
    """One warning for ``rows``, which read NaN (``what``): they have no value of ``parameters``."""
    from superglm.model.base import warn_no_value

    warn_no_value(
        rows,
        fitted.no_value_parameters(parameters[None, :]),
        what=what,
        predictor=(
            "Their linear predictor, at the fitted coefficients or at some posterior draws,"
            if draws
            else "Their linear predictor"
        ),
    )


def _scalar_argument(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"the {name!r} quantity takes one finite scalar argument") from exc
    if not np.isfinite(number):
        raise ValueError(f"the {name!r} quantity takes one finite scalar argument")
    return number


def _validated_probability(name: str, value: float) -> float:
    if not 0.0 < value < 1.0:
        raise ValueError(f"the {name!r} quantity needs a probability strictly inside (0, 1)")
    return value


def _distribution_quantity(
    family: Any, name: str, value: float, weights: NDArray[np.float64] | None
) -> Callable[[NDArray], NDArray[np.float64]]:
    def _levels(theta: NDArray, level: float) -> NDArray[np.float64]:
        return np.full(len(theta), level, dtype=np.float64)

    if name == "expected_shortfall":
        _validated_probability(name, value)
        if weights is None:
            if not isinstance(family, ExpectedShortfallFamily):
                raise NotImplementedError(
                    f"{family_label(family)} has no certified expected shortfall; "
                    "implement ExpectedShortfallFamily"
                )
            return lambda theta: np.asarray(
                family.expected_shortfall(_levels(theta, value), theta), dtype=np.float64
            )
        if not isinstance(family, PriorWeightedExpectedShortfallFamily):
            raise NotImplementedError(
                _PRIOR_WEIGHT_SHORTFALL_REFUSAL.format(family=family_label(family))
            )
        return lambda theta: np.asarray(
            family.expected_shortfall_prior_weighted(_levels(theta, value), theta, weights),
            dtype=np.float64,
        )

    if weights is None:
        if not isinstance(family, DistributionFunctionFamily):
            raise NotImplementedError(
                f"the {name!r} quantity needs a family with a cdf and a quantile; "
                "this one has neither"
            )
        cdf = family.cdf
        quantile = family.quantile
    else:
        # The row's own law, never the unit one: a family that cannot state it
        # refuses rather than silently reporting the unweighted quantity.
        if not isinstance(family, PriorWeightedDistributionFunctionFamily):
            raise NotImplementedError(_PRIOR_WEIGHT_REFUSAL.format(family=family_label(family)))

        def cdf(y: NDArray, theta: NDArray) -> NDArray:
            return family.cdf_prior_weighted(y, theta, weights)

        def quantile(p: NDArray, theta: NDArray) -> NDArray:
            return family.quantile_prior_weighted(p, theta, weights)

    if name == "cdf":
        return lambda theta: np.asarray(cdf(_levels(theta, value), theta), dtype=np.float64)
    if name == "exceedance":
        return lambda theta: row_chance_above(family, cdf, value, theta, weights)[0]

    _validated_probability(name, value)
    if name == "quantile":
        return lambda theta: np.asarray(quantile(_levels(theta, value), theta), dtype=np.float64)
    raise ValueError(f"unsupported distribution quantity {name!r}")


def resolve_quantity(
    family: Any, quantity: Quantity, *, weights: NDArray | None = None
) -> Callable[[NDArray], NDArray[np.float64]]:
    """Resolve a quantity name into a map from ``theta (m, k)`` to ``(m,)`` values.

    ``"mean"`` is the family's default prediction; ``("parameter", name)`` one
    natural parameter; ``("quantile", p)``, ``("cdf", y)``, ``("exceedance", t)``
    and ``("expected_shortfall", p)`` come from the family's distribution
    functions, with a scalar threshold (a row-varying one belongs in a
    callable). A callable passes through unchanged.

    ``weights`` are the rows' prior weights, one per row of ``theta``. The
    distribution functions then read the family's prior-weighted law, and a
    family without one refuses; ``"mean"`` and ``("parameter", name)`` ignore
    them.
    """
    if callable(quantity):
        return cast("Callable[[NDArray], NDArray[np.float64]]", quantity)
    if isinstance(quantity, str):
        name, arguments = quantity, ()
    elif isinstance(quantity, tuple) and quantity and isinstance(quantity[0], str):
        name, arguments = quantity[0], tuple(quantity[1:])
    else:
        raise ValueError(f"unsupported posterior quantity {quantity!r}")

    if name == "mean" and not arguments:
        require_scalar_response(family, "posterior mean")
        if not isinstance(family, DefaultPredictionFamily):
            raise NotImplementedError(
                f"{family_label(family)} {no_mean(family)}; ask for a quantile, such as "
                "('quantile', 0.5), a parameter, such as "
                f"('parameter', {family.parameters[0].name!r}), or pass a callable"
            )
        return lambda theta: np.asarray(family.default_prediction(theta), dtype=np.float64)

    if name == "parameter" and len(arguments) == 1:
        names = tuple(parameter.name for parameter in family.parameters)
        if arguments[0] not in names:
            raise ValueError(f"unknown parameter {arguments[0]!r}; the family has {names}")
        index = names.index(arguments[0])
        return lambda theta: np.asarray(theta, dtype=np.float64)[:, index]

    if name in ("quantile", "cdf", "exceedance", "expected_shortfall") and len(arguments) == 1:
        require_scalar_response(family, name)
        return _distribution_quantity(
            family, name, _scalar_argument(name, arguments[0]), _prior_weight_law(weights)
        )

    raise ValueError(f"unsupported posterior quantity {quantity!r}")


def _single_parameter(family: Any, quantity: Quantity) -> int | None:
    """The parameter a named quantity is, or ``None`` where it may read several."""
    name, *arguments = (quantity,) if isinstance(quantity, str) else cast("tuple", quantity)
    if name == "parameter":
        wanted = arguments[0]
    elif name == "mean" and _declared_with(family, "mean_parameter", ("default_prediction",)):
        wanted = getattr(family, "mean_parameter", None)
    else:
        return None
    names = [parameter.name for parameter in family.parameters]
    return names.index(wanted) if wanted in names else None


def _map_named_quantity(
    fitted: Any,
    frame: EagerFrame,
    draws: PosteriorDraws,
    quantity: Quantity,
    evaluate: Callable[[NDArray], NDArray],
    keep: Callable[[slice, NDArray[np.float64], NDArray[np.bool_]], None],
    *,
    read: int | None,
    missing: NDArray[np.bool_],
    lawless: NDArray[np.bool_],
    offsets: Mapping[str, NDArray] | None,
    weights: NDArray[np.float64] | None,
    chunk_rows: int | None,
    held: NDArray[np.bool_],
    stretch: NDArray[np.float64] | None = None,
) -> NDArray[np.bool_]:
    """Pass a named quantity's draws to ``keep(rows, values, lost)``; return the lost parameters.

    ``values`` has shape ``(rows, draws)`` processed in ``_PIECE_CELLS`` slices on
    the worker pool. ``missing`` marks fit-missing rows of either kind, while
    ``lawless`` marks float64 overflow/underflow rows, which borrow another row's
    law and prior weight via ``borrow_law``. ``lost`` marks all rows blanked by
    ``keep``; a single-parameter ``read`` pushes that parameter alone and ``held``
    forwards to ``RowDraws``.
    """
    from superglm.distributional.link_predictors import RowDraws, draw_the_tail_index

    _check_draws(fitted, draws)
    row_draws = RowDraws(fitted, frame, draws.seed, held, stretch)
    layout = fitted.layout
    beside = _beside_coefficients(fitted, frame, offsets)
    pushed = range(len(layout.predictors)) if read is None else (read,)
    coefficients = {
        index: np.array(
            draws.coefficients[:, layout.predictors[index].coefficient_slice].T, order="C"
        )
        for index in pushed
    }
    n_draws = draws.n_draws
    step = max(1, _PIECE_CELLS // n_draws)
    block_rows = DESIGN_BLOCK_ROWS
    if chunk_rows is not None:
        block_rows = min(
            block_rows, _resolved_chunk_rows(chunk_rows, n_draws=n_draws, n_parameters=1)
        )

    def predictors(coefficients: NDArray, rows: slice, design: DesignRows, name: str) -> NDArray:
        eta = design @ coefficients
        eta += beside[name][rows, None]
        return eta

    def predictors_at_fit(rows: slice, designs: Mapping[int, DesignRows], index: int) -> NDArray:
        state = layout.predictors[index]
        beta = fitted.prediction_coefficients[state.coefficient_slice, None]
        return predictors(beta, rows, designs[index], state.name)

    def push(rows: slice, local: dict[str, DesignRows]) -> NDArray[np.bool_]:
        lost_parameters = np.zeros(len(layout.predictors), dtype=bool)
        for start in range(rows.start, rows.stop, step):
            piece = slice(start, min(start + step, rows.stop))
            theta = []
            lost = missing[piece].copy()
            cut = slice(piece.start - rows.start, piece.stop - rows.start)
            names = {index: layout.predictors[index].name for index in pushed}
            designs = {index: local[name][cut] for index, name in names.items()}
            etas = {
                index: predictors(coefficients[index], piece, designs[index], name)
                for index, name in names.items()
            }
            at_fit = partial(predictors_at_fit, piece, designs)
            if read is None:
                draw_the_tail_index(fitted, etas, at_fit)
            for index, eta in etas.items():
                about = row_draws.settle(eta, piece, index, partial(at_fit, index))
                drawn, outside = _drawn_parameter(
                    fitted, eta, index, about, frame, piece, lambda: missing[piece], 1
                )
                theta.append(drawn)
                if outside.any():
                    lost_parameters[index] = True
                    lost |= outside.any(axis=1)
            if read is not None:
                values = theta[0]
            else:
                laws = np.stack(theta, axis=-1)
                its = None if weights is None else np.array(weights[piece])
                gone = lost
                if np.any(lost):
                    beside = () if its is None else (its,)
                    gone = borrow_law(laws, *beside, gone=lawless[piece])
                law = evaluate
                if its is not None:
                    # ``laws`` flattens row by row, and each row's draws keep its weight.
                    law = resolve_quantity(fitted.family, quantity, weights=np.repeat(its, n_draws))
                if np.all(gone):
                    values = np.full((len(gone), n_draws), np.nan)
                else:
                    values = law(laws.reshape(-1, len(theta))).reshape(-1, n_draws)
            keep(piece, values, lost)
        return lost_parameters

    def push_alone(rows: slice, local: dict[str, DesignRows]) -> NDArray[np.bool_]:
        # Every worker has a block of rows already, so the family's kernels start no threads.
        with parallel_config(n_jobs=1):
            return push(rows, local)

    lost = map_design_blocks(
        frame,
        fitted.compiled_predictors,
        layout,
        push_alone if len(frame) > block_rows else push,
        block_rows=block_rows,
        # A piece's product is too small to gain from BLAS's threads.
        blas_one_thread=True,
    )
    return np.any(lost, axis=0)


def posterior_bounds(
    fitted: Any,
    X: FrameLike | EagerFrame,
    quantity: Quantity,
    *,
    level: float = 0.9,
    n_draws: int = 1000,
    covariance: CovarianceChoice = "fixed",
    seed: int = 42,
    draws: PosteriorDraws | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    return_draws: bool = False,
    chunk_rows: int | None = None,
    weights: NDArray | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, NDArray[np.float64]]:
    """Summarise a quantity of the posterior per row.

    The frame carries ``estimate`` (the plug-in value at ``beta_hat``), ``mean``,
    ``sd`` and the equal-tailed ``lower``/``upper`` at ``level``.  With
    ``return_draws=True`` the ``(draws, rows)`` matrix of the quantity is
    returned beside it.

    ``weights`` are one prior weight per row of ``X``; where they are not all
    one, the distribution-function quantities read each row's own
    prior-weighted law (:func:`resolve_quantity`) and are chunked in step with
    the rows they belong to.

    Where any parameter read by ``quantity`` is undetermined
    (``link_predictors.undetermined_rows``), ``estimate`` stays and summary columns are
    ``NaN`` with one consolidated warning. For ``"mean"``, draws where the law has no
    finite mean count as ``inf``, preserving ``lower`` while allowing ``upper`` to be ``inf``.
    Rows whose fitted parameters form no valid law (``no_law_rows``) return ``NaN`` in
    ``estimate``, all summary columns and returned draws (with one warning) unless
    ``quantity`` requests a single parameter other than the first; individual posterior
    draws are not checked, matching ``mean_interval``.

    Under ``cluster=``, ``lower`` and ``upper`` re-evaluate the same draws with
    each row's predictors stretched from normal to Student's t on that row's
    cluster degrees of freedom, while ``mean``, ``sd`` and any returned draws
    keep the unstretched normal draws.
    """
    from superglm.distributional.link_predictors import (
        draw_stretch,
        kept_at_the_end,
        open_at_an_end,
        undetermined_rows,
    )

    coverage = float(level)
    if not 0.0 < coverage < 1.0:
        raise ValueError("level must lie strictly inside (0, 1)")
    frame = as_eager_frame(X)
    n_observations = len(frame)
    row_weights = _prior_weight_law(weights, n_observations)
    # Named scalar quantities refuse before constructing coefficient draws.
    evaluate = resolve_quantity(fitted.family, quantity, weights=row_weights)
    if draws is None:
        draws = posterior_draws(fitted, n_draws, covariance=covariance, seed=seed)
    elif not isinstance(covariance, str):
        raise ValueError(
            "covariance= is ignored when draws= is supplied; pass "
            "draws=model.posterior_draws(covariance=...) or omit draws="
        )
    _check_draws(fitted, draws)
    if draws.n_draws < 2:
        raise ValueError("posterior bounds need at least 2 draws to estimate variance")

    # A row with no value of a parameter the quantity may read — at the fit or in a draw —
    # evaluates at its interior stand-in (declared domain) or a borrowed law (float64
    # overflow/underflow), then reads NaN with one warning.
    with unseen_routing_quiet():  # undetermined_rows emits the consolidated level notice.
        theta_hat, outside_hat = fitted._predicted_parameters(frame, offsets, warn=False)
    if not n_observations:  # Families need not accept zero-row parameter arrays.
        _resolved_chunk_rows(chunk_rows, n_draws=draws.n_draws, n_parameters=1)
        names = ("estimate", "mean", "sd", "lower", "upper")
        empty = pd.DataFrame(np.empty((0, 5)), columns=names, index=row_index(X, 0))
        return (empty, np.empty((draws.n_draws, 0))) if return_draws else empty
    read = None if callable(quantity) else _single_parameter(fitted.family, quantity)
    no_law = np.zeros(n_observations, dtype=bool)
    # Single non-first parameters keep their values, matching predict_parameters().
    if read in (None, 0):
        no_law = no_law_rows(fitted.family, theta_hat, outside_hat)
    if read is not None:
        its = np.arange(outside_hat.shape[1]) == read
        if read == 0 and getattr(fitted.family, "mean_needs_law", False):
            its = its | np.isnan(theta_hat)  # A law-dependent mean needs every parameter finite.
        outside_hat = outside_hat & its
    no_value, no_ends = outside_hat.any(axis=1), np.zeros(n_observations, dtype=bool)
    lost_parameters = outside_hat.any(axis=0)
    undetermined = undetermined_rows(fitted, frame, read, robust=draws.covariance_kind == "robust")
    loose = open_at_an_end(fitted, frame, offsets)
    if read is not None and hasattr(fitted.family, "tied_chance"):
        # Draws target one parameter itself, not the per-row tied extra-zero chance.
        loose = np.zeros_like(loose)
    # Emit draw-hold warnings for loose parameters not already covered by a fit-time wall notice.
    wall, tied = fitted.fit_state.result.wall, hasattr(fitted.family, "tied_chance")
    for at in np.flatnonzero(loose[:, : -1 if tied else None].any(axis=0)):
        if at == 0 or wall is None or wall.side is None:
            n, name = int(np.count_nonzero(loose[:, at])), fitted.family.parameters[at].name
            terms = bool(fitted.compiled_predictors[at].compiled.groups)
            warn_caller(kept_at_the_end(n, name, tied and bool(at > 0), terms))
    held = undetermined[:, None] | loose
    mean_asked = not callable(quantity) and quantity in ("mean", ("mean",))

    def answered(values: NDArray[np.float64]) -> NDArray[np.bool_]:
        return np.isfinite(values) | (mean_asked & np.isposinf(values))

    if read is not None:  # A single parameter needs no joint law; each row reads its own.
        lawless, estimate = np.zeros(n_observations, dtype=bool), np.array(theta_hat[:, read])
    else:
        lawless = np.zeros(n_observations, dtype=bool)
        if np.any(no_value):
            row_weights = None if row_weights is None else np.array(row_weights)
            lawless = borrow_law(theta_hat, *(() if row_weights is None else (row_weights,)))
            evaluate = resolve_quantity(fitted.family, quantity, weights=row_weights)
        estimate = np.full(n_observations, np.nan)
        if not np.all(lawless):
            estimate = np.array(evaluate(theta_hat), dtype=np.float64)
    if estimate.shape != (n_observations,):
        raise ValueError("a posterior quantity must return one value per row")
    if not callable(quantity) and not np.all(answered(estimate[~no_value])):
        raise ValueError(
            f"non-finite plug-in values from named posterior quantity {quantity!r}; "
            "posterior bounds are undefined"
        )
    estimate[no_value | no_law] = np.nan

    tail = 0.5 * (1.0 - coverage)
    summaries = {
        name: np.empty(n_observations, dtype=np.float64)
        for name in ("mean", "sd", "lower", "upper")
    }
    quantity_draws = (
        np.empty((draws.n_draws, n_observations), dtype=np.float64) if return_draws else None
    )

    def keep(
        rows: slice, values: NDArray[np.float64], lost: NDArray[np.bool_], ends_only: bool = False
    ) -> None:
        """Summarise ``rows`` from draw matrix ``values``.

        When ``ends_only=True`` (stretched draws), updates only ``lower`` and ``upper`` so a row
        that loses a valid law only under stretching keeps its unstretched mean, spread and draws.
        """
        (no_ends if ends_only else no_value)[rows] |= lost
        values = np.where(lost[:, None], np.nan, values) if lost.any() else values
        if not callable(quantity):
            if not np.all(answered(values) | lost[:, None]):
                raise ValueError(
                    f"non-finite draws from named posterior quantity {quantity!r}; "
                    "posterior bounds are undefined"
                )
        if quantity_draws is not None and not ends_only:
            quantity_draws[:, rows] = values.T
        mean = values.mean(axis=1, keepdims=True)
        endless = mean_asked & np.isposinf(mean[:, 0])
        with np.errstate(invalid="ignore"):
            spread = values.std(axis=1, ddof=1, mean=mean)
            ends = np.quantile(values, [tail, 1.0 - tail], axis=1)
        if endless.any():
            # Linear interpolation adjacent to +inf gives NaN; the higher order statistic is its limit.
            spread[endless] = np.inf
            above = np.quantile(values[endless], [tail, 1.0 - tail], axis=1, method="higher")
            ends[:, endless] = np.where(np.isnan(ends[:, endless]), above, ends[:, endless])
        if not ends_only:
            summaries["mean"][rows] = mean[:, 0]
            summaries["sd"][rows] = spread
        summaries["lower"][rows], summaries["upper"][rows] = ends

    # Unseen levels were already reported by undetermined_rows above.
    stretched = None
    if draws.covariance_kind != "robust":
        stretched = draw_stretch(fitted, frame, coverage)
    for stretch in (None,) if stretched is None else (None, stretched):
        if callable(quantity):
            step = max(1, _PIECE_CELLS // draws.n_draws)
            for rows, block, outside in _posterior_blocks(
                fitted,
                frame,
                draws,
                offsets=offsets,
                chunk_rows=chunk_rows,
                name_levels=False,
                held=held,
                stretch=stretch,
            ):
                width = block.shape[1]
                gone = lost = outside.any(axis=(0, 2)) | no_value[rows]
                if np.any(lost):
                    gone = borrow_law(block, gone=lawless[rows], axis=1)
                if np.all(gone):
                    values = np.full(draws.n_draws * width, np.nan)
                else:
                    values = np.asarray(
                        evaluate(block.reshape(-1, block.shape[2])), dtype=np.float64
                    )
                if values.shape != (draws.n_draws * width,):
                    raise ValueError("a posterior quantity must return one value per row")
                values = values.reshape(draws.n_draws, width)
                lost_parameters |= outside.any(axis=(0, 1))

                def piece(start: int, stop: int) -> None:
                    keep(
                        slice(rows.start + start, rows.start + stop),
                        values[:, start:stop].T.copy(),
                        lost[start:stop],
                        stretch is not None,
                    )

                pooled_row_blocks(piece, width, step)
        else:
            lost_parameters |= _map_named_quantity(
                fitted,
                frame,
                draws,
                quantity,
                evaluate,
                partial(keep, ends_only=stretch is not None),
                read=read,
                missing=no_value.copy(),
                lawless=lawless,
                offsets=offsets,
                weights=row_weights,
                chunk_rows=chunk_rows,
                held=held,
                stretch=stretch,
            )

    # Rows with no valid law, no parameter value or undetermined contrasts have no
    # posterior summary; their plug-in estimate stands where the fit defines one.
    blank = no_value | undetermined | no_law
    for summary in summaries.values():
        summary[blank] = np.nan
    for end in ("lower", "upper"):
        summaries[end][no_ends] = np.nan
    if quantity_draws is not None:
        quantity_draws[:, blank] = np.nan
    no_ends &= ~no_value
    for rows, what in (
        (no_value, "their posterior summaries are NaN"),
        (no_ends, "their lower and upper ends are NaN"),
    ):
        if np.any(rows):
            _warn_no_posterior_value(fitted, rows, lost_parameters, what, draws=True)

    bounds = pd.DataFrame({"estimate": estimate, **summaries}, index=row_index(X, n_observations))
    if return_draws:
        assert quantity_draws is not None
        return bounds, quantity_draws
    return bounds


def link_standard_errors(
    fitted: Any,
    X: FrameLike | EagerFrame,
    *,
    covariance: CovarianceChoice = "fixed",
) -> NDArray[np.float64]:
    """Return ``sqrt(x_i' V x_i)`` for every row and predictor, ``V`` the predictor's own block.

    ``x_i`` is the row of the predictor's local design, so this is the exact standard error of
    the link-scale prediction, with no draws. ``covariance`` is as in ``posterior_covariance``.
    The quadratic form is taken a block of rows at a time (one ``x V`` product and a row-wise
    dot), in ``n p^2`` operations and the memory of one block per worker. A variance a roundoff
    below zero reads as zero. A row whose variance leaves the normal range (a covariate of
    ``1e200`` squares to infinity, one of ``1e-200`` to zero, though the standard error is an
    ordinary number) is taken again from its row scaled by a power of two, which is exact:
    ``sqrt(x' V x) = 2^e sqrt(y' V y)`` with ``y = 2^-e x``.

    Unseen levels of a random effect or ``fs`` factor smooth include the between-level
    prior spread; undetermined rows return ``NaN`` with one consolidated warning.
    """
    from superglm.distributional.link_predictors import link_errors

    resolved = _resolved_posterior_covariance(fitted, covariance)
    return link_errors(fitted, resolved, as_eager_frame(X))


#: Posterior draws used by ``mean_interval`` when a family's mean combines several parameters
#: (at 1,000 draws an end misses by >6% of half-width on a quarter of seeds; at 4,000 on 0 of 40).
_MEAN_DRAWS = 4000


def mean_interval(
    fitted: Any,
    X: FrameLike | EagerFrame,
    *,
    level: float = 0.95,
    covariance: CovarianceChoice = "fixed",
    offsets: Mapping[str, NDArray] | None = None,
) -> pd.DataFrame:
    """Return ``mean``, ``mean_lower``, and ``mean_upper`` for each row of ``X``.

    When the mean is a single parameter, transforms its link-scale interval through the
    inverse link without draws; when it combines several parameters, delegates to
    ``posterior_bounds(X, "mean")`` with ``_MEAN_DRAWS`` draws. Endpoints bracket ``mean``
    or are ``NaN`` on undetermined rows. Under ``cluster=``, intervals use Student's t on each
    row's cluster degrees of freedom rather than the standard normal.
    """
    from superglm.distributional.link_predictors import link_errors
    from superglm.inference.prediction_errors import mean_ends, mean_frame, normal_quantile

    frame = as_eager_frame(X)
    normal_quantile(level)  # Validate the level before any work.
    if isinstance(fitted.family, ClassFamily):
        resolved = _resolved_posterior_covariance(fitted, covariance)
        found = _class_intervals(fitted, frame, resolved, level, offsets)
        return found.set_axis(row_index(X, len(found)), axis=0)
    resolve_quantity(fitted.family, "mean")  # Validate family support before any work.
    if not len(frame):  # Return empty frame directly because predict() rejects empty frames.
        return mean_frame(row_index(X, 0), *np.empty((3, 0)))
    read = _single_parameter(fitted.family, "mean")
    if read is None:
        bounds = cast(
            "pd.DataFrame",
            posterior_bounds(
                fitted,
                frame,
                "mean",
                level=level,
                n_draws=_MEAN_DRAWS,
                covariance=covariance,
                offsets=offsets,
            ),
        )
        mean, lower, upper = (bounds[name].to_numpy() for name in ("estimate", "lower", "upper"))
        ends = np.minimum(lower, mean), np.maximum(upper, mean)
        return mean_frame(row_index(X, len(mean)), mean, *ends)

    resolved = _resolved_posterior_covariance(fitted, covariance)
    with unseen_routing_quiet():  # link_errors emits the consolidated level notice.
        every = fitted.predict_eta(frame, offsets=offsets)
    theta, outside = fitted._predicted_parameters(frame, offsets, eta=every)
    eta, mean = every[:, read], np.where(outside.any(axis=1), np.nan, theta[:, read])
    half = link_errors(fitted, resolved, frame, read, level=level)[:, 0]

    def mean_at(at: NDArray[np.float64]) -> NDArray[np.float64]:
        values, outside = fitted.inverse_on_domain(at, read)
        return np.where(outside, np.nan, values)

    squared = isinstance(fitted.layout.predictors[read].link, SqrtLink)
    ends = mean_ends(eta, half, mean, mean_at, squared=squared)
    return mean_frame(row_index(X, len(mean)), mean, *ends)


def _class_intervals(
    fitted: Any,
    frame: EagerFrame,
    resolved: Resolved,
    level: float,
    offsets: Mapping[str, NDArray] | None,
) -> pd.DataFrame:
    """Return per-class probability, SE and interval columns ``(class, figure)``.

    Applies the delta method on each class's logit so endpoints stay in ``(0, 1)``,
    matching the binomial interval for two classes. Diagonal predictor variances come
    from ``link_errors`` (handling unseen levels and undetermined rows) and cross-predictor
    blocks from ``resolved``; rows where a class never occurred withhold its interval (and all
    intervals where only one class occurred).
    """
    from superglm.distributional.link_predictors import interval_reach, link_errors
    from superglm.inference.undetermined import claimless_rows

    if not len(frame):
        names = ("mean", "mean_se", "mean_lower", "mean_upper")
        columns = pd.MultiIndex.from_product([fitted.family.classes, names])
        return pd.DataFrame(columns=columns, dtype=np.float64)
    with unseen_routing_quiet():  # link_errors emits the consolidated level notice.
        theta, outside = fitted._predicted_parameters(frame, offsets)
    theta = np.where(np.isnan(theta), 1.0, theta)  # Any positive odds form a law; blanked below.
    matrix, errors = resolved[0], link_errors(fitted, resolved, frame)
    held, absent = (
        np.column_stack(
            [claimless_rows(p.compiled, frame, absent=only) for p in fitted.compiled_predictors]
        )
        for only in (False, True)
    )
    # A row held on a predictor whose own class did appear there lacks the reference class.
    never = np.column_stack((absent, (held & ~absent).any(axis=1)))
    states = fitted.layout.predictors
    own = [state.coefficient_slice for state in states]
    pairs = {(j, k): matrix[own[j], own[k]] for j in range(len(own)) for k in range(j + 1)}
    reaches = interval_reach(fitted, level, resolved[1])

    def block(rows: slice, local: dict[str, DesignRows]) -> tuple[NDArray, NDArray, NDArray]:
        spread = np.empty((len(theta[rows]), len(own), len(own)))
        for (j, k), shared in pairs.items():
            product = (local[states[j].name] @ shared) * np.asarray(local[states[k].name])
            spread[:, j, k] = spread[:, k, j] = product.sum(axis=1)
            if j == k:
                np.copyto(spread[:, j, j], errors[rows, j] ** 2, where=~held[rows, j])
        logit, slopes = fitted.family.logit_gradients(theta[rows], never[rows])
        variance = np.einsum("ncj,njk,nck->nc", slopes, spread, slopes)
        # A class's odds rest on every predictor: the one with the fewest degrees of freedom rules.
        each = [reach(local[state.name]) for state, reach in zip(states, reaches, strict=True)]
        return logit, np.sqrt(np.maximum(variance, 0.0)), np.max(each, axis=0)

    blocks = map_design_blocks(frame, fitted.compiled_predictors, fitted.layout, block)
    logit, error, quantile = (np.concatenate(part) for part in zip(*blocks, strict=True))
    quantile = quantile[:, None]
    gone = outside.any(axis=1)
    mean = fitted.family.default_prediction(theta)
    mean, error = np.where(gone[:, None], np.nan, mean), np.where(gone[:, None], np.nan, error)
    figures = {
        "mean": mean,
        "mean_se": mean * (1.0 - mean) * error,
        "mean_lower": np.minimum(mean, special.expit(logit - quantile * error)),
        "mean_upper": np.maximum(mean, special.expit(logit + quantile * error)),
    }
    return pd.concat(
        {
            label: pd.DataFrame({name: values[:, c] for name, values in figures.items()})
            for c, label in enumerate(fitted.family.classes)
        },
        axis=1,
    )


def _resolved_reduce(reduce: Any) -> Callable[[NDArray], NDArray] | None:
    if reduce is None or callable(reduce):
        return reduce
    if reduce == "sum":
        return lambda block: block.sum(axis=1)
    raise ValueError("reduce must be None, 'sum', or a callable over a (draws, rows) block")


#: Share of conditional random-effect variance ``w`` kept in simulated totals
#: (``_simulation_centre``): ``(1 - rho) / 2``, where ``rho`` is the ratio of third
#: to second negative log-likelihood derivatives in the log mean (variance power
#: minus 1 for exponential families, 1/2 for log-normal). Unlisted families keep
#: uncentred normal draws.
_SPREAD_KEPT: dict[str, Callable[[NDArray], Any]] = {
    "PoissonLS": lambda theta: 0.0,
    "GammaLS": lambda theta: 1.0,
    "TweedieLSS": lambda theta: theta[:, 2] - 1.0,
    "NegativeBinomialLS": lambda theta: theta[:, 0] / (theta[:, 0] + theta[:, 1]),
    "LogNormalLS": lambda theta: 0.5,
    "GaussianLS": lambda theta: -1.0,
    "StudentTLSS": lambda theta: -1.0,
}


def _spread_kept(family: Any, theta: NDArray[np.float64]) -> Any:
    """Return ``family``'s share of conditional random-effect variance ``w`` at ``theta``, or ``None``.

    With the zero component held fixed, an overall mean scales the base mean. A continuous hurdle
    learns it from positive responses alone and inherits its base share; a zero-inflated law also
    learns from zeros, weighted by the probability ``own`` that a zero came from the base law and
    its log-mean information ``info``. Count hurdles, tied zero-inflated laws and
    ``Hurdle(LogNormalLS())`` return ``None`` (the log-normal hurdle's scale sits low beside
    random effects, which uncentred draws partly offset).
    """
    if (law := getattr(family, "_law", None)) is None:
        share = _SPREAD_KEPT.get(type(family).__name__)
        return None if share is None else share(theta)
    if law.cut or law.tied or type(family.base).__name__ == "LogNormalLS":
        return None
    zero, base, kept = family._parts(theta)
    share = _spread_kept(family.base, base)
    if share is None or not law.inflated:
        return share
    below = kept * (1.0 - family._base_above(0.0, base))
    own, info = below / (zero + below), base[:, 0] ** 2 / family.base.variance(base)
    lost = below * (1.0 - own) * info
    return (kept * share + lost * (1.0 - 1.5 * share - (0.5 - own) * info)) / (kept - lost)


def _log_mean(fitted: Any) -> int | None:
    """Return the index of a single log-linked (or shifted-log) mean parameter, else ``None``."""
    mean = _single_parameter(fitted.family, "mean")
    logged = mean is not None and _is_shifted_log_link(fitted.layout.predictors[mean].link)
    return mean if logged else None


def _simulation_centre(
    fitted: Any, covariance: Matrix, theta: NDArray[np.float64]
) -> Callable[[DesignRows, slice], NDArray] | None:
    """Return per-row link-scale shift ``v / 2 - share * w`` for centred mean draws, or ``None``.

    Normal draws on a log link average ``exp(v / 2)`` times the fitted mean, where ``v`` is the
    row's link-scale variance; the profiled first-order posterior mean keeps ``share * w`` of the
    conditional random-effect variance ``w`` given other coefficients (Thorson and Kristensen,
    *Fisheries Research* 175, 2016; shares in ``_SPREAD_KEPT``).
    """
    from superglm.distributional.link_predictors import link_predictors

    mean = _log_mean(fitted)
    share = None if mean is None else _spread_kept(fitted.family, theta)
    if share is None:
        return None
    share = np.broadcast_to(share, len(theta))
    found = link_predictors(fitted, covariance)[mean]
    forms = row_forms(found.covariance)
    if not found.priors:
        return lambda design, rows: 0.5 * forms(design)
    given = ~np.any([found.columns[term] for term in found.priors], axis=0)
    unit = (np.arange(len(given))[:, None] == np.flatnonzero(given)).astype(float)
    across = found.covariance @ unit
    scale = np.sqrt(np.diagonal(across[given]))
    scale = np.where(scale > 0.0, scale, 1.0)
    across = across / scale
    inverse = np.linalg.pinv(
        across[given] / scale[:, None], rcond=len(scale) * _UNIT_ROUNDOFF, hermitian=True
    )

    def given_up(design: DesignRows, rows: slice) -> NDArray:
        variance, shared = forms(design), design @ across
        left = variance - np.einsum("ij,ij->i", shared @ inverse, shared)
        return 0.5 * variance - share[rows] * np.maximum(left, 0.0)

    return given_up


def _theta_blocks(
    fitted: Any,
    frame: EagerFrame,
    *,
    n_draws: int,
    parameter_uncertainty: bool,
    covariance: CovarianceChoice,
    seed: int,
    offsets: Mapping[str, NDArray] | None,
    chunk_rows: int,
    centred: bool = True,
) -> Generator[tuple[slice, NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_]], None, None]:
    """Yield ``(row_slice, theta, outside, gone)`` parameter draw blocks for predictive simulation.

    ``theta`` has shape ``(draws, rows, k)`` (broadcast read-only without parameter
    uncertainty). ``outside`` marks all missing rows (declared-domain stand-ins and
    float64 gaps); ``gone`` marks rows whose NaN parameters borrowed another row's
    law (``borrow_law``) so callers also borrow prior weights and skip all-gone
    chunks. When ``centred`` is true, log-linked mean draws apply
    ``_simulation_centre`` and ``open_sizes`` rows use ``_POISSON_SIZE``.
    """
    from superglm.distributional.link_predictors import held_in_draws, open_sizes, poisson_notes
    from superglm.inference.undetermined import warn_of

    free = open_sizes(fitted, frame)[1] & centred
    if parameter_uncertainty:
        # A row with no value at the fitted coefficients has none in its draws either;
        # ``_posterior_blocks`` emits the consolidated notice once for the frame.
        with unseen_routing_quiet():
            fit, at_fit = fitted._predicted_parameters(frame, offsets, warn=False)
        lawless = np.zeros(len(fit), dtype=bool)
        if np.any(at_fit):
            lawless = borrow_law(fit)
        fit = np.where(free, _POISSON_SIZE, fit)
        count = _posterior_draw_count(n_draws)
        matrix, kind = _resolved_posterior_covariance(fitted, covariance)
        for rows, block, outside in _posterior_blocks(
            fitted,
            frame,
            _posterior_draws_from_covariance(fitted, matrix, count, covariance=kind, seed=seed),
            offsets=offsets,
            chunk_rows=chunk_rows,
            name_levels=True,
            held=held_in_draws(fitted, frame, offsets=offsets, poisson=centred),
            centre=_simulation_centre(fitted, matrix, fit)
            if centred and not np.all(lawless)
            else None,
        ):
            np.copyto(block, _POISSON_SIZE, where=free[rows])
            lost = outside.any(axis=0) | at_fit[rows]
            gone = lawless[rows]
            if np.any(lost):
                gone = borrow_law(block, gone=gone, axis=1)
            yield rows, block, lost, gone
        return
    theta, outside = fitted._predicted_parameters(frame, offsets, warn=False)
    warn_of(Counter(), np.flatnonzero(free.any(axis=1)), drawn=poisson_notes(fitted, free))
    theta = np.where(free, _POISSON_SIZE, theta)
    for start in range(0, len(theta), chunk_rows):
        rows = slice(start, min(start + chunk_rows, len(theta)))
        gone = np.zeros(rows.stop - start, dtype=bool)
        if np.any(outside[rows]):
            gone = borrow_law(theta[rows])
        shape = (n_draws, rows.stop - start, theta.shape[1])
        yield rows, np.broadcast_to(theta[rows], shape), outside[rows], gone


def _predictive_inputs(
    fitted: Any, X: FrameLike | EagerFrame, n_draws: int, weights: NDArray | None
) -> tuple[EagerFrame, NDArray[np.float64] | None, int]:
    """Validate ``posterior_predictive``'s inputs: ``(frame, row weights, draws)``."""
    family = fitted.family
    if not isinstance(family, ClassFamily):
        require_scalar_response(family, "posterior_predictive")
    frame = as_eager_frame(X)
    row_weights = _prior_weight_law(weights, len(frame))
    if row_weights is None:
        if not isinstance(family, DistributionFunctionFamily | ClassFamily):
            raise NotImplementedError(
                "predictive draws need a family with a quantile function; this one has none"
            )
    elif not isinstance(family, PriorWeightedDistributionFunctionFamily):
        raise NotImplementedError(_PRIOR_WEIGHT_REFUSAL.format(family=family_label(family)))
    count = int(n_draws)
    if count < 1:
        raise ValueError("n_draws must be at least 1")
    return frame, row_weights, count


@dataclass
class _NoValueRows:
    """Track rows with invalid parameters, affected parameter indices, and draws with infinite mean."""

    rows: NDArray[np.bool_]
    parameters: NDArray[np.bool_]
    endless: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(1, dtype=bool))


def _predictive_blocks(
    fitted: Any,
    frame: EagerFrame,
    count: int,
    *,
    row_weights: NDArray[np.float64] | None,
    no_value: _NoValueRows,
    stop_at_no_value: bool,
    parameter_uncertainty: bool,
    covariance: CovarianceChoice,
    seed: int,
    offsets: Mapping[str, NDArray] | None,
    chunk_rows: int,
    centred: bool = True,
) -> Generator[tuple[slice, NDArray[np.float64]], None, None]:
    """Yield ``(chunk, responses)``, the ``(draws, rows)`` responses of each chunk of
    ``_theta_blocks``. A chunk draws its uniforms whole, draw-major, so no response depends on
    the blocks its quantiles are read in. Rows with no value are recorded in ``no_value`` and
    read NaN; ``stop_at_no_value`` skips every chunk from the first one with such a row.
    """
    # The coefficient draws consume ``seed`` directly; the uniforms take an
    # independent child of the same seed, so both are reproducible and neither
    # reuses the other's stream.
    uniform_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    for chunk, theta, outside, gone in _theta_blocks(
        fitted,
        frame,
        n_draws=count,
        parameter_uncertainty=parameter_uncertainty,
        covariance=covariance,
        seed=seed,
        offsets=offsets,
        chunk_rows=chunk_rows,
        centred=centred,
    ):
        lost = outside.any(axis=1)
        if np.any(lost):
            no_value.rows[chunk] = lost
            no_value.parameters |= outside.any(axis=0)
        lawful = not np.all(gone)
        if lawful and parameter_uncertainty and hasattr(fitted.family, "tail_pair"):
            shape = theta[:, :, fitted.family.tail_pair[1]]
            no_value.endless = no_value.endless | np.any(shape <= 1.0, axis=1)
        if lawful and hasattr(fitted.family, "tail_index"):
            index = fitted.family.tail_index(theta.reshape(-1, theta.shape[2]))
            no_value.endless = no_value.endless | np.any(index.reshape(count, -1) <= 1.0, axis=1)
        if stop_at_no_value and np.any(no_value.rows):
            continue
        probabilities = uniform_rng.uniform(
            _PROBABILITY_MARGIN, 1.0 - _PROBABILITY_MARGIN, size=(count, len(lost))
        )
        weights = None if row_weights is None else row_weights[chunk]
        if weights is not None and lawful and np.any(gone):
            weights = np.array(weights)
            weights[gone] = weights[donors(gone)]
        if lawful:
            _draw_responses(fitted.family, probabilities, theta, weights, lost)
        else:
            probabilities[:] = np.nan
        if isinstance(fitted.family, ClassFamily):
            probabilities = fitted.family.labels(probabilities)
        yield chunk, probabilities


def _draw_responses(
    family: Any,
    probabilities: NDArray[np.float64],
    theta: NDArray[np.float64],
    weights: NDArray[np.float64] | None,
    lost: NDArray[np.bool_],
) -> None:
    """Replace one chunk's uniforms with simulated responses, setting ``lost`` rows to NaN.

    Uses ``family.draw`` when available to avoid slower quantile inversion, falling back to
    ``family.quantile``. Blocks of at most ``_QUANTILE_CELLS`` cells run on the worker pool;
    levels, parameters and weights flatten draw-major so every row uses its own law.
    """
    count, width = probabilities.shape

    step = max(1, _QUANTILE_CELLS // count)

    def block(start: int, stop: int) -> None:
        columns = slice(start, stop)
        levels = probabilities[:, columns].reshape(-1)
        flat = theta[:, columns].reshape(-1, theta.shape[2])
        # Where every worker has a block, the family's kernels start no threads of their own.
        with parallel_config(n_jobs=1) if width > step else nullcontext():
            drawn = (
                getattr(family, "draw", family.quantile)(levels, flat)
                if weights is None
                else family.quantile_prior_weighted(levels, flat, np.tile(weights[columns], count))
            )
        simulated = np.array(drawn, dtype=np.float64).reshape(count, -1)
        if not np.all(np.isfinite(simulated[:, ~lost[columns]])):
            raise ValueError("non-finite predictive draws cannot be represented or reduced")
        simulated[:, lost[columns]] = np.nan
        probabilities[:, columns] = simulated

    pooled_row_blocks(block, width, step)


def posterior_predictive(
    fitted: Any,
    X: FrameLike | EagerFrame,
    n_draws: int = 200,
    *,
    parameter_uncertainty: bool = True,
    reduce: Any = None,
    offsets: Mapping[str, NDArray] | None = None,
    seed: int = 42,
    covariance: CovarianceChoice = "fixed",
    chunk_rows: int | None = None,
    weights: NDArray | None = None,
    centred: bool = True,
) -> NDArray[np.float64]:
    """Simulate responses through the family's quantile function.

    ``parameter_uncertainty=True`` draws ``theta`` from the posterior per draw;
    ``False`` repeats the plug-in ``theta_hat`` (the plug-in Q-Q envelope).
    With ``parameter_uncertainty=True``, a ``mean`` or ``location`` predictor
    stays at its fitted value in every draw on rows scored at a separated
    categorical level or pair whose training responses are all 0, and an
    undetermined scalar ``size`` predictor stays at its fitted value on every
    row, each with one warning. When ``centred=True``, rows where a ``size``
    predictor has no estimate because every matching training response is 0 (and
    no fit-time rule, link floor or other term keeps it finite, outside count
    hurdles) are drawn as Poisson counts at the predicted mean regardless of
    ``parameter_uncertainty``, with one warning. ``reduce`` maps each ``(draws, rows)`` block
    so an aggregate never materialises all rows; it must be additive across
    row chunks (sums and counts, not means) and return finite values. A
    ``(draws,)`` result is summed across chunks, a ``(draws, columns)`` one
    concatenated; ``reduce="sum"`` is the named convenience.

    ``weights`` are one prior weight per row of ``X``. Where they are not all
    one, responses are drawn through ``quantile_prior_weighted``, and a family
    without that law refuses.

    A row with no value of a parameter, at the fitted coefficients or at a
    posterior draw (its predictor leaves the link's declared domain), has no
    predictive draws: its column reads NaN, with one warning, and a ``reduce``,
    which cannot leave it out, refuses it with ``NoPredictedMeanError``. Pass ``centred=False``
    to keep uncentred normal draws (used by simulation-based checks).
    """
    frame, row_weights, count = _predictive_inputs(fitted, X, n_draws, weights)
    combine = _resolved_reduce(reduce)
    no_value = _NoValueRows(
        np.zeros(len(frame), dtype=bool), np.zeros(len(fitted.layout.predictors), dtype=bool)
    )
    pieces: list[NDArray[np.float64]] = []
    for _, simulated in _predictive_blocks(
        fitted,
        frame,
        count,
        row_weights=row_weights,
        no_value=no_value,
        # A reduction cannot leave a row out, so it is refused below and the rest of the frame
        # is only read for the rows it names.
        stop_at_no_value=combine is not None,
        parameter_uncertainty=parameter_uncertainty,
        covariance=covariance,
        seed=seed,
        offsets=offsets,
        chunk_rows=_resolved_chunk_rows(
            chunk_rows, n_draws=count, n_parameters=len(fitted.layout.predictors)
        ),
        centred=centred,
    ):
        if combine is None:
            pieces.append(simulated)
            continue
        # A reduction sees each chunk whole, so its rounding does not depend on the blocks.
        with np.errstate(over="ignore", invalid="ignore"):
            piece = np.asarray(combine(simulated))
        if piece.ndim not in (1, 2) or piece.shape[0] != count:
            raise ValueError("reduce must return one row per posterior draw")
        if not np.all(np.isfinite(piece)):
            raise ValueError("Predictive reduction produced non-finite values")
        pieces.append(piece)

    if np.any(no_value.rows):
        if combine is not None:
            raise _no_value_error(fitted, no_value.rows, no_value.parameters, "the reduced draws")
        _warn_no_posterior_value(
            fitted,
            no_value.rows,
            no_value.parameters,
            "their predictive draws are NaN",
            draws=bool(parameter_uncertainty),
        )
    if combine is not None and centred and no_value.endless.any():
        # Infinite-mean tail draws keep the sample mean and SD of totals from converging.
        warn_caller(
            f"In {np.mean(no_value.endless):.1%} of the draws, some rows have a tail too heavy "
            "for a finite mean, so the mean and standard deviation of the simulated total do "
            "not converge across draws; read the median and quantiles instead."
        )
    if not pieces:
        if combine is not None:
            raise ValueError("reduce needs at least one row to reduce")
        return np.empty((count, 0), dtype=np.float64)
    if combine is not None and all(piece.shape == (count,) for piece in pieces):
        with np.errstate(over="ignore", invalid="ignore"):
            total = np.sum(pieces, axis=0, dtype=np.float64)
        if not np.all(np.isfinite(total)):
            raise ValueError("Predictive reduction produced non-finite values")
        return total
    if any(piece.ndim < 2 for piece in pieces):
        raise ValueError(
            "reduce must return a (draws,) summary that is additive across row chunks "
            "or a (draws, columns) block; it returned neither on every chunk"
        )
    return np.concatenate(pieces, axis=1)


def _draw_order_variance(simulated: NDArray[np.float64]) -> NDArray[np.float64]:
    """Each column's ``ddof=1`` variance, its draws less its first summed in draw order.

    ``np.var`` sums a block one or two columns wide in another order, so a column's
    value would depend on its block; this order is ``np.var``'s on a wider one. The
    first draw is taken from each before summing, so a location far larger than the
    spread does not round the spread away.
    """
    shift = simulated[0]
    total = np.zeros(simulated.shape[1], dtype=np.float64)
    for draw in simulated:
        total += draw - shift
    mean = total / len(simulated)
    spread = np.zeros_like(total)
    for draw in simulated:
        deviation = (draw - shift) - mean
        spread += deviation * deviation
    return spread / (len(simulated) - 1)


def _predictive_variance(
    fitted: Any,
    X: FrameLike | EagerFrame,
    n_draws: int,
    *,
    offsets: Mapping[str, NDArray] | None = None,
    seed: int = 42,
    weights: NDArray | None = None,
) -> NDArray[np.float64]:
    """Each row's variance over ``posterior_predictive(..., parameter_uncertainty=False)``'s
    draws, read chunk by chunk, so only one chunk of draws is held. A row with no value reads
    NaN, with the same warning.
    """
    frame, row_weights, count = _predictive_inputs(fitted, X, n_draws, weights)
    no_value = _NoValueRows(
        np.zeros(len(frame), dtype=bool), np.zeros(len(fitted.layout.predictors), dtype=bool)
    )
    variance = np.empty(len(frame), dtype=np.float64)
    for chunk, simulated in _predictive_blocks(
        fitted,
        frame,
        count,
        row_weights=row_weights,
        no_value=no_value,
        stop_at_no_value=False,
        parameter_uncertainty=False,
        covariance="fixed",
        seed=seed,
        offsets=offsets,
        chunk_rows=_resolved_chunk_rows(
            None, n_draws=count, n_parameters=len(fitted.layout.predictors)
        ),
        centred=False,
    ):
        variance[chunk] = _draw_order_variance(simulated)
    if np.any(no_value.rows):
        _warn_no_posterior_value(
            fitted,
            no_value.rows,
            no_value.parameters,
            "their predictive draws are NaN",
            draws=False,
        )
    return variance


def simultaneous_critical_value(
    grid_design: NDArray | DesignRows,
    coefficient_slice: slice | NDArray[np.intp],
    draws: PosteriorDraws | NDArray,
    beta_hat: NDArray,
    se: NDArray,
    *,
    alpha: float = 0.05,
    freedom: float = np.inf,
) -> float:
    """Return the max-deviation critical value over the grid.

    The ``(1 - alpha)`` quantile of ``max_j |G (beta_d - beta_hat)|_j / s_j``
    over the posterior draws (Ruppert, Wand and Carroll 2003, section 6.5).  It
    is always at least the pointwise normal value, and one routine serves term
    effects and risk curves alike. A finite ``freedom`` scales the draws by
    chi-square denominators and uses the Student's t pointwise floor.
    """
    from scipy import stats

    coefficients = (
        draws.coefficients
        if isinstance(draws, PosteriorDraws)
        else np.asarray(draws, dtype=np.float64)
    )
    if coefficients.ndim != 2:
        raise ValueError("draws must be a (draws, coefficients) matrix")
    grid = grid_design
    if not isinstance(grid, DesignRows):
        grid = np.asarray(grid, dtype=np.float64)
        if grid.ndim != 2:
            raise ValueError("grid_design must be a (grid points, coefficients) matrix")
    errors = np.asarray(se, dtype=np.float64)
    if errors.shape != (grid.shape[0],):
        raise ValueError("se must give one standard error per grid point")
    if not np.all(np.isfinite(errors)) or np.any(errors < 0.0):
        raise ValueError("standard errors must be finite and nonnegative")
    probability = float(alpha)
    if not 0.0 < probability < 1.0:
        raise ValueError("alpha must lie strictly inside (0, 1)")

    centred = (
        coefficients[:, coefficient_slice]
        - np.asarray(beta_hat, dtype=np.float64)[coefficient_slice]
    )
    if centred.shape[1] != grid.shape[1]:
        raise ValueError("grid_design columns must match the sliced coefficients")
    errors = np.maximum(errors, _MINIMUM_STANDARD_ERROR)
    centred = np.array(centred.T, order="C")
    largest = np.zeros(centred.shape[1])
    for start in range(0, len(errors), _GRID_POINTS):
        points = slice(start, start + _GRID_POINTS)
        deviation = np.abs(grid[points] @ centred) / errors[points, None]
        np.maximum(largest, deviation.max(axis=0), out=largest)
    law = stats.norm
    if np.isfinite(freedom):
        shrunk = np.random.default_rng(0).chisquare(freedom, len(largest)) / freedom
        largest, law = largest / np.sqrt(shrunk), stats.t(freedom)
    simulated = float(np.quantile(largest, 1.0 - probability))
    pointwise = float(law.isf(0.5 * probability))
    return float(np.maximum(simulated, pointwise))


__all__ = [
    "PosteriorDraws",
    "link_standard_errors",
    "mean_interval",
    "posterior_bounds",
    "posterior_covariance",
    "posterior_draws",
    "posterior_parameters",
    "posterior_predictive",
    "resolve_quantity",
    "simultaneous_critical_value",
]
