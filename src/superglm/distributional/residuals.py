"""PIT and randomised quantile residuals for a fitted distributional model.

``u_i = F(y_i | theta_hat_i)`` and ``r_i = Phi^{-1}(u_i)``, the randomised
quantile residual of Dunn and Smyth (1996), *JCGS* 5(3); under a correct model
``u`` is uniform and ``r`` standard normal (calibration reading: Gneiting,
Balabdaoui and Raftery 2007, *JRSS B* 69(2)). A point mass takes
``u ~ U(F(y-), F(y))``, counted in ``randomised_rows``. ``pit`` is ``u``
clipped into ``[1e-12, 1 - 1e-12]``. Inside that interval ``r = Phi^-1(u)``;
past it ``r`` is read from the row's log tails (``drawn_log_tails``), each
end of its jump read again from the family's window where float64 cannot
hold it as a probability, so a far residual is drawn where it is. Only a
tail of zero, the law's own end, keeps the clip, and those rows are counted
in ``clipped_rows``. A truncated row with window ``(a, b]`` and ``D = F(b) - F(a)`` has
``u = (F(y) - F(a)) / D``; a right-censored row at ``c`` is uniform on
``((F(c) - F(a)) / D, 1)`` and a left-censored one on
``(0, (F(c) - F(a)) / D)``, both randomised.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy import special

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._quantile_tails import drawn_log_tails, normal_scores
from superglm._roundoff import TINY, UNIT_ROUNDOFF
from superglm._utils import occurrence_rows
from superglm.distributional._common import json_floats, readonly_float
from superglm.distributional.family import (
    AtomFamily,
    DistributionFunctionFamily,
    PriorWeightedDistributionFunctionFamily,
    ResponseWindowFamily,
    bounded_observation,
    family_label,
    plan_observation,
    point_masses,
)

# The response and offset shapes are checked before zero-weight rows are
# selected away, exactly as the fit checks them; restating those rules here is
# how a contract drifts between two entry points that have to agree.
from superglm.distributional.model import (
    _unvalidated_response_shape,
)
from superglm.distributional.observation import (
    LEFT_CENSORED,
    RIGHT_CENSORED,
    BoundPair,
    CensoredRows,
    ResponseBounds,
    resolve_response_bounds,
    unvalidated_bound_arrays,
)
from superglm.distributional.offsets import prediction_offsets
from superglm.distributional.response import require_scalar_response
from superglm.distributional.weights import resolve_likelihood_weights

#: A residual is the transform itself or its normal inverse.
ResidualKind = Literal["pit", "quantile"]

#: ``u`` is clipped into this closed interval before the normal inverse.
_PROBABILITY_FLOOR = 1.0e-12
_PROBABILITY_CEILING = 1.0 - _PROBABILITY_FLOOR
#: Most occurrences a row-level check reads; above it a subset without replacement.
_MAX_REPLICATION_ROWS = 100_000
#: An end ``p`` of a row's jump is read as ``log p`` from the least normal float up, and
#: ``log(1 - p)`` as ``log1p(-p)`` while ``1 - p`` is at least ``2**-26``, where rounding ``p``
#: costs at most ``2**-27`` of it; nearer 0 or 1 the family's window reads the end again.
_NEAR_ONE = 2.0**-26


class Windows(NamedTuple):
    """Window-probability readers supplied to ``_log_tails``.

    ``read(rows)`` returns ``(log P(Y <= y), log P(Y > y))`` per row, with ``NaN`` where the
    family refuses a row. ``empty_below(rows)`` flags rows with no mass below ``y`` so a
    lower endpoint of 0 is treated as the law's own (``None`` for continuous and count families).
    ``read_left(rows)`` returns ``(log P(Y < y), log P(Y >= y))`` for count families whose
    every value carries mass (``None`` otherwise).
    """

    read: Callable[[NDArray[np.intp]], tuple[NDArray, NDArray]]
    empty_below: Callable[[NDArray[np.intp]], NDArray[np.bool_]] | None
    read_left: Callable[[NDArray[np.intp]], tuple[NDArray, NDArray]] | None = None


def _validated_kind(kind: str) -> ResidualKind:
    if kind not in ("pit", "quantile"):
        raise ValueError(f"kind must be 'pit' or 'quantile'; got {kind!r}")
    return kind


@dataclass(frozen=True)
class ResidualSet:
    """The transform, its normal inverse, and everything a check needs beside them.

    ``weights`` are the replication weights the checks group by (frequency
    counts, or ones under the prior contract); ``prior_weights`` are the row
    law's own weights (ones under the frequency contract). Zero-weight rows
    are absent. ``pit_lower`` and ``pit_upper``, when present, are the
    unclipped bounds ``F(y-)`` and ``F(y)``; ``bounds`` are the resolved
    truncation and censoring of the retained rows, or ``None``. ``log_tails``,
    when present, is a ``(rows, 4)`` block of each row's ``log F(y-)``,
    ``log F(y)``, ``log P(Y >= y)`` and ``log P(Y > y)``, which a residual past
    the clip is read from. Everything describes physical rows.
    """

    pit: NDArray[np.float64]
    quantile: NDArray[np.float64]
    theta: NDArray[np.float64]
    eta: NDArray[np.float64]
    y: NDArray[np.float64]
    weights: NDArray[np.float64]
    prior_weights: NDArray[np.float64]
    clipped_rows: int
    randomised_rows: int
    weight_semantics: str
    pit_lower: NDArray[np.float64] | None = None
    pit_upper: NDArray[np.float64] | None = None
    bounds: ResponseBounds | None = None
    log_tails: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        pit = readonly_float(self.pit)
        if pit.ndim != 1 or len(pit) < 1:
            raise ValueError("pit, quantile, y and both weight vectors give one value per row")
        n_rows = len(pit)
        rowwise = {
            "quantile": self.quantile,
            "y": self.y,
            "weights": self.weights,
            "prior_weights": self.prior_weights,
        }
        for name, values in rowwise.items():
            array = readonly_float(values)
            if array.shape != (n_rows,):
                raise ValueError("pit, quantile, y and both weight vectors give one value per row")
            object.__setattr__(self, name, array)
        for name in ("theta", "eta"):
            array = readonly_float(getattr(self, name))
            if array.ndim != 2 or array.shape[0] != n_rows or array.shape[1] < 1:
                raise ValueError(f"{name} must be a (rows, parameters) parameter matrix")
            object.__setattr__(self, name, array)
        for name in ("weights", "prior_weights"):
            array = getattr(self, name)
            if not np.all(np.isfinite(array)) or np.any(array <= 0.0):
                raise ValueError(f"{name} must be finite and positive")
        for name in ("clipped_rows", "randomised_rows"):
            count = int(getattr(self, name))
            if count < 0 or count > n_rows:
                raise ValueError(f"clipped_rows and randomised_rows must be row counts of {n_rows}")
            object.__setattr__(self, name, count)
        if self.weight_semantics not in ("prior", "frequency", "case"):
            raise ValueError("weight_semantics must be 'prior', 'frequency', or 'case'")
        if (self.pit_lower is None) != (self.pit_upper is None):
            raise ValueError("pit_lower and pit_upper must be supplied together")
        if self.pit_lower is not None:
            lower, upper = readonly_float(self.pit_lower), readonly_float(self.pit_upper)
            if (
                lower.shape != (n_rows,)
                or upper.shape != (n_rows,)
                or not np.all(np.isfinite(lower))
                or not np.all(np.isfinite(upper))
                or np.any(lower < 0.0)
                or np.any(upper > 1.0)
                or np.any(lower > upper)
            ):
                raise ValueError("CDF intervals must give finite ordered bounds in [0, 1] per row")
            object.__setattr__(self, "pit_lower", lower)
            object.__setattr__(self, "pit_upper", upper)
        if self.log_tails is not None:
            tails = readonly_float(self.log_tails)
            if tails.shape != (n_rows, 4):
                raise ValueError("log_tails must give four log tails per row")
            object.__setattr__(self, "log_tails", tails)
        object.__setattr__(self, "pit", pit)

    @property
    def n_rows(self) -> int:
        """Rows carried by these residuals, after any zero-weight row left."""
        return len(self.pit)

    def values(self, kind: ResidualKind = "quantile") -> NDArray[np.float64]:
        """Return the transform (``"pit"``) or its normal inverse (``"quantile"``)."""
        return self.pit if _validated_kind(kind) == "pit" else self.quantile

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-safe payload; every non-finite value becomes ``None``."""
        return {
            "n_rows": int(self.n_rows),
            "n_parameters": int(self.theta.shape[1]),
            "pit": json_floats(self.pit),
            "quantile": json_floats(self.quantile),
            "theta": json_floats(self.theta),
            "eta": json_floats(self.eta),
            "y": json_floats(self.y),
            "weights": json_floats(self.weights),
            "prior_weights": json_floats(self.prior_weights),
            "clipped_rows": int(self.clipped_rows),
            "randomised_rows": int(self.randomised_rows),
            "weight_semantics": str(self.weight_semantics),
            "pit_lower": None if self.pit_lower is None else json_floats(self.pit_lower),
            "pit_upper": None if self.pit_upper is None else json_floats(self.pit_upper),
        }


def compute_residuals(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    seed: int = 42,
    kind: ResidualKind = "quantile",
    truncation: BoundPair = None,
    censored: CensoredRows = None,
) -> ResidualSet:
    """Return the residual payload of ``y`` under the fit's plug-in parameters.

    ``kind`` is validated here; the payload always carries both ``pit`` and
    ``quantile``. Frequency weights leave the transform alone and travel on
    the payload for :func:`replication_sample`. Prior weights are validated as
    the fit validates them and read through the family's prior-weighted
    distribution function; a family without one refuses. ``truncation`` and
    ``censored`` are read as ``SuperLSS.fit`` reads them, and a censored row
    is randomised.
    """
    require_scalar_response(fitted.family, "residuals/PIT")
    _validated_kind(kind)
    evaluation = _evaluate_residuals(
        fitted,
        X,
        y,
        sample_weight=sample_weight,
        offsets=offsets,
        truncation=truncation,
        censored=censored,
    )
    u, quantile, clipped, atoms = _drawn(
        evaluation.pit_lower,
        evaluation.pit_upper,
        evaluation.log_tails,
        lambda atoms: _residual_rng(seed, 0).uniform(size=len(atoms)),
    )
    return ResidualSet(
        pit=np.clip(u, _PROBABILITY_FLOOR, _PROBABILITY_CEILING),
        quantile=quantile,
        clipped_rows=int(np.count_nonzero(clipped)),
        randomised_rows=int(np.count_nonzero(atoms)),
        **evaluation._asdict(),
    )


def _jumps(lower: NDArray, upper: NDArray, log_tails: NDArray | None) -> NDArray[np.bool_]:
    """The rows whose PIT is drawn across a jump of their law: ``F(y-) < F(y)``, or, where the
    two ends round to one probability, a jump their log tails still hold."""
    jumps = np.asarray(lower) < np.asarray(upper)
    if log_tails is not None:
        jumps |= (log_tails[:, 0] < log_tails[:, 1]) | (log_tails[:, 2] > log_tails[:, 3])
    return jumps


def _drawn(
    lower: NDArray,
    upper: NDArray,
    log_tails: NDArray,
    uniforms: Callable[[NDArray[np.bool_]], NDArray],
) -> tuple[NDArray, NDArray, NDArray[np.bool_], NDArray[np.bool_]]:
    """Draw each row's PIT and quantile residual, returning clip and jump masks.

    Rows with a jump are drawn at ``uniforms(atoms)`` across ``[lower, upper]``; continuous
    rows take ``upper``. Used for both observed residuals and simulated replicates.
    """
    atoms = _jumps(lower, upper, log_tails)
    r = np.where(atoms, uniforms(atoms), 1.0)
    u = np.where(atoms, lower + (upper - lower) * r, upper)
    return u, *_quantiles(u, r, log_tails), atoms


def _log_tails(
    lower: NDArray,
    upper: NDArray,
    windows: Windows | None,
    own: tuple[NDArray, NDArray] | None = None,
) -> NDArray[np.float64]:
    """Return ``(rows, 4)`` log-probabilities ``[log F(y-), log F(y), log P(Y>=y), log P(Y>y)]``.

    ``own`` marks endpoints that are the law's own 0 or 1 (such as an open censoring side);
    a lower jump endpoint of 0 always counts as the law's own, and an upper jump endpoint of 1
    does too except for count families (which have no upper support limit, so an upper 1 is
    rounded and both ends are read separately via ``windows.read_left``). Any other endpoint
    below ``TINY`` or within ``_NEAR_ONE`` of 1 is recomputed from ``windows`` when available,
    falling back to the raw probability where a row is refused.
    """
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    with np.errstate(divide="ignore"):
        tails = np.column_stack([np.log(lower), np.log(upper), np.log1p(-lower), np.log1p(-upper)])
    interval = lower < upper
    read_left = None if windows is None else windows.read_left
    top = interval & (upper == 1.0) & (read_left is None)
    own = (
        (interval & (lower == 0.0)) | (False if own is None else own[0]),
        top | (False if own is None else own[1]),
    )
    tails[own[0], 0], tails[own[0], 2] = -np.inf, 0.0
    tails[own[1], 1], tails[own[1], 3] = 0.0, -np.inf
    unheld = np.zeros(len(lower), dtype=bool)
    for end, law in zip((lower, upper), own, strict=True):
        unheld |= ~law & ((end < TINY) | (1.0 - end < _NEAR_ONE))
    rows = np.flatnonzero(unheld)
    if windows is None or not rows.size:
        return tails
    if windows.empty_below is not None:
        asked = rows[(lower[rows] == 0.0) & ~own[0][rows]]
        bottom = asked[windows.empty_below(asked)] if asked.size else asked
        own[0][bottom] = True
        tails[bottom, 0], tails[bottom, 2] = -np.inf, 0.0
    ends = [windows.read(rows)] * 2
    if read_left is not None:
        ends[0] = read_left(rows)
    answered = ~np.isnan(ends).any(axis=(0, 1))
    for column, (law, (below, above)) in enumerate(zip(own, ends, strict=True)):
        at = answered & ~law[rows]
        tails[rows[at], column] = below[at]
        tails[rows[at], column + 2] = above[at]
    return tails


def _quantiles(
    u: NDArray, r: NDArray, log_tails: NDArray | None
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """The quantile residuals of the draws ``u``, each at ``r`` in its row's jump, and which met
    the clip.

    Inside ``[_PROBABILITY_FLOOR, _PROBABILITY_CEILING]`` each is ``ndtri(u)``. Past it each is
    read from its row's ``log_tails``, and only a tail of zero, the law's own end, keeps the
    clip; without log tails (a payload made before them) every one past it does.
    """
    quantile = special.ndtri(np.clip(u, _PROBABILITY_FLOOR, _PROBABILITY_CEILING))
    far = np.flatnonzero((u < _PROBABILITY_FLOOR) | (u > _PROBABILITY_CEILING))
    clipped = np.zeros(len(u), dtype=bool)
    if not far.size:
        return quantile, clipped
    if log_tails is None:
        clipped[far] = True
        return quantile, clipped
    log_a, log_b, log_sa, log_sb = log_tails[far].T
    read = normal_scores(*drawn_log_tails(log_a, log_b, log_sa, log_sb, r[far]))
    held = np.isfinite(read)
    quantile[far[held]] = read[held]
    clipped[far[~held]] = True
    return quantile, clipped


def _law_windows(
    family: Any,
    values: NDArray,
    theta: NDArray,
    prior_law: NDArray | None,
    bounds: tuple[NDArray, NDArray, NDArray] | None = None,
) -> Windows | None:
    """``Windows`` for ``_log_tails`` from the family's window probability, or ``None`` where it
    has none. ``bounds``, each row's ``(lower, upper, log mass)``, are a bounded row's window
    and the log of its mass: its tails are the parent's over that mass, and a row with no mass
    lies at the top. A row whose window the family refuses is NaN, and keeps its
    probabilities."""
    if not isinstance(family, ResponseWindowFamily):
        return None

    def law(rows: NDArray[np.intp]) -> tuple[NDArray, NDArray | None]:
        return theta[rows], None if prior_law is None else prior_law[rows]

    def read(rows: NDArray[np.intp], y: NDArray | None = None) -> tuple[NDArray, NDArray]:
        y = values[rows] if y is None else y
        if bounds is None:
            low, high, log_mass = np.full(len(rows), -np.inf), np.full(len(rows), np.inf), 0.0
        else:
            low, high, log_mass = (part[rows] for part in bounds)
        with np.errstate(invalid="ignore"):
            below = _log_windows(family, low, y, *law(rows)) - log_mass
            above = _log_windows(family, y, high, *law(rows)) - log_mass
        empty = ~np.isfinite(np.broadcast_to(log_mass, below.shape))
        refused = np.isnan(below) | np.isnan(above)
        below, above = np.where(empty, 0.0, below), np.where(empty, -np.inf, above)
        return np.where(refused, np.nan, below), np.where(refused, np.nan, above)

    def empty_below(rows: NDArray[np.intp]) -> NDArray[np.bool_]:
        # ``P(Y < y)`` is ``P(Y <= y')`` at the float below ``y``: an atom at ``y`` is left out.
        below = np.nextafter(values[rows], -np.inf)
        return np.isneginf(_log_windows(family, np.full(len(rows), -np.inf), below, *law(rows)))

    if getattr(family, "count_response", False):
        return Windows(read, None, lambda rows: read(rows, np.nextafter(values[rows], -np.inf)))
    masses = point_masses(family)

    def read_left(rows: NDArray[np.intp]) -> tuple[NDArray, NDArray]:
        # Rows on a point mass take their lower probability from cdf_left_limit, avoiding
        # continuous mass between the point mass and the float just below it.
        below, above = read(rows)
        if len(at := np.flatnonzero(np.isin(values[rows], masses))):
            own, prior = law(rows[at])
            left = family.cdf_left_limit(values[rows[at]], own, weights=prior)
            with np.errstate(divide="ignore"):
                below[at], above[at] = np.log(left), np.log1p(-left)
        return below, above

    above_zero = any(mass > 0.0 for mass in masses)
    return Windows(read, empty_below if masses else None, read_left if above_zero else None)


def _log_windows(
    family: Any, lower: NDArray, upper: NDArray, theta: NDArray, weights: NDArray | None
) -> NDArray[np.float64]:
    """``family.log_window_probability`` of each row, NaN where the family refuses that row.

    A family refuses a whole call, so a refused call is made again in halves until each part
    answers or is one row, as the Tweedie's tail survival does: a row other rows' refusal sent
    back keeps its own window, whatever rows share its call."""
    found = np.full(len(theta), np.nan)
    pending = [np.arange(len(theta))]
    while pending:
        part = pending.pop()
        try:
            window = family.log_window_probability(
                lower[part], upper[part], theta[part], None if weights is None else weights[part]
            )
        except ValueError:
            if len(part) > 1:
                pending += np.array_split(part, 2)
            continue
        found[part] = window
    return found


class _ResidualEvaluation(NamedTuple):
    y: NDArray
    eta: NDArray
    theta: NDArray
    weights: NDArray
    prior_weights: NDArray
    weight_semantics: str
    pit_lower: NDArray
    pit_upper: NDArray
    bounds: ResponseBounds | None
    log_tails: NDArray


def _bounded_intervals(
    values: NDArray,
    lower: NDArray,
    upper: NDArray,
    bounds: ResponseBounds,
    log_window: Callable[[NDArray, NDArray, NDArray], NDArray],
) -> tuple[NDArray, NDArray, tuple[NDArray, NDArray, NDArray]]:
    """Map the parent CDF interval of each bounded row to its truncated or censored one.

    Probabilities are ratios of tail-safe log window probabilities; a window
    with no fitted mass puts the row at the top, where the clipped count shows it.
    Also returns each row's window and the log of its mass, ``(-inf, inf, 0)`` on
    a row with no bounds, which ``_law_windows`` reads its tails over.
    """
    new_lower = np.array(lower, dtype=np.float64, copy=True)
    new_upper = np.array(upper, dtype=np.float64, copy=True)
    rows = np.union1d(bounds.truncated_rows(), bounds.censored_rows())
    a, b, y = bounds.lower[rows], bounds.upper[rows], np.asarray(values)[rows]
    log_mass = log_window(a, b, rows)
    has_mass = np.isfinite(log_mass)
    with np.errstate(invalid="ignore"):
        edge = np.where(has_mass, np.exp(log_window(a, y, rows) - log_mass), 1.0)
    side = bounds.side[rows]
    # An observed row's interval collapses to its edge; a censored row's
    # interval runs from its edge to the end beyond its bound.
    new_lower[rows] = np.where(has_mass & (side == LEFT_CENSORED), 0.0, edge)
    new_upper[rows] = np.where(has_mass & (side == RIGHT_CENSORED), 1.0, edge)
    window = (np.full(len(values), -np.inf), np.full(len(values), np.inf), np.zeros(len(values)))
    window[0][rows], window[1][rows], window[2][rows] = a, b, log_mass
    return np.clip(new_lower, 0.0, 1.0), np.clip(new_upper, 0.0, 1.0), window


def _evaluate_residuals(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
    bounds: ResponseBounds | None = None,
) -> _ResidualEvaluation:
    """Evaluate the retained row law without randomization or retained designs.

    Held-out responses must be finite after zero-weight selection.
    ``truncation`` and ``censored`` resolve as the fit resolves them;
    ``bounds``, the retained rows' already resolved bounds, replaces both.
    """
    family = fitted.family
    if not isinstance(family, DistributionFunctionFamily):
        raise NotImplementedError(
            "residuals need a family with a distribution function; this one has none"
        )

    frame = as_eager_frame(X)
    n_observations = len(frame)
    response = _unvalidated_response_shape(y, n_observations)
    original_bounds = unvalidated_bound_arrays(truncation, censored, n_observations)
    contract = fitted.fit_state.weight_contract
    resolved = resolve_likelihood_weights(
        sample_weight,
        n_observations=n_observations,
        contract=contract,
    )
    positions = resolved.input_positions
    resolved_offsets = prediction_offsets(
        fitted.fit_state.predictor_templates, frame, offsets, positions=positions
    )
    if len(positions) != n_observations:
        frame = as_eager_frame(frame.take_rows(positions))
        response = response[positions]
    values = np.asarray(response, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("retained residual responses must be finite")
    if bounds is None:
        bounds = resolve_response_bounds(
            values,
            None if original_bounds is None else tuple(a[positions] for a in original_bounds),
            positions,
        )

    prior = contract.semantics == "prior"
    resolved_weights = np.asarray(resolved.values, dtype=np.float64)
    unit = np.ones(len(values), dtype=np.float64)
    if prior or bounds is not None or getattr(family, "count_response", False):
        # The family owns the refusal: this matches the fit call, so families that
        # reject prior weights, bounded rows, or non-integer counts raise here.
        # The plan returns the bounds clipped to the family's support.
        plan = family.bind_likelihood(values, resolved, bounded_observation(bounds))
        bounds = plan_observation(plan).bounds
    if prior:
        weights, prior_weights = unit, resolved_weights
    else:
        weights, prior_weights = resolved_weights, unit

    eta = np.asarray(
        fitted._predict_eta_resolved(fitted.prediction_coefficients, frame, resolved_offsets),
        dtype=np.float64,
    )
    theta = np.asarray(
        fitted.parameters_from_eta(eta),
        dtype=np.float64,
    )

    prior_law = None if not prior or resolved.provenance.all_unit else resolved.values
    if prior_law is not None and not isinstance(family, PriorWeightedDistributionFunctionFamily):
        raise NotImplementedError(
            f"{family_label(family)} has no prior-weighted distribution function, so the "
            "row law under non-unit prior weights is unavailable; fit with unit weights, "
            "declare frequency semantics, or implement "
            "PriorWeightedDistributionFunctionFamily"
        )

    upper = np.asarray(
        family.cdf(values, theta)
        if prior_law is None
        else family.cdf_prior_weighted(values, theta, prior_law),
        dtype=np.float64,
    )

    lower = upper
    if isinstance(family, AtomFamily):
        # A point mass makes F discontinuous at y, and only a uniform draw
        # across the jump keeps the transform uniform (Dunn and Smyth 1996).
        lower = np.asarray(
            family.cdf_left_limit(values, theta, weights=prior_law),
            dtype=np.float64,
        )
    window = own = None
    if bounds is not None:
        if getattr(family, "count_response", False):
            raise NotImplementedError(
                f"Residuals of a count model ({family_label(family)}) are not available "
                "for censored or truncated rows. Score bounded rows with "
                "scores(..., which=('log',)) or check conditional probabilities directly "
                "with predict_cdf()."
            )
        if not isinstance(family, ResponseWindowFamily) or isinstance(family, AtomFamily):
            raise NotImplementedError(
                f"{family_label(family)} has no tail-safe window probability for continuous "
                "rows, so residuals of its truncated or censored rows are unavailable"
            )

        def log_window(low: NDArray, high: NDArray, rows: NDArray) -> NDArray:
            return np.asarray(
                family.log_window_probability(
                    low, high, theta[rows], None if prior_law is None else prior_law[rows]
                ),
                dtype=np.float64,
            )

        lower, upper, window = _bounded_intervals(values, lower, upper, bounds, log_window)
        # A censored row's open side is its law's own end, wherever its other end rounds.
        held = np.isfinite(window[2])
        own = (held & (bounds.side == LEFT_CENSORED), held & (bounds.side == RIGHT_CENSORED))
    windows = _law_windows(family, values, theta, prior_law, window)
    return _ResidualEvaluation(
        theta=theta,
        eta=eta,
        y=values,
        weights=weights,
        prior_weights=prior_weights,
        weight_semantics=contract.semantics,
        pit_lower=lower,
        pit_upper=upper,
        bounds=bounds,
        log_tails=_log_tails(lower, upper, windows, own),
    )


def _validate_residual_evaluation(
    residuals: ResidualSet,
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
    bounds: ResponseBounds | None = None,
) -> None:
    """Allow reuse of an equivalent deterministic evaluation, independent of seed.

    This checks the residual transform, not covariance or design identity.
    ``bounds`` are the retained rows' resolved bounds when ``X`` and ``y`` are
    already the retained rows, as in the Q-Q envelope.
    """
    current = _evaluate_residuals(
        fitted,
        X,
        y,
        sample_weight=sample_weight,
        offsets=offsets,
        truncation=truncation,
        censored=censored,
        bounds=bounds,
    )
    for name, expected in current._asdict().items():
        stored = getattr(residuals, name)
        if name == "bounds":
            if stored != expected:
                raise ValueError(
                    "residuals must come from the same rows and deterministic evaluation"
                )
            continue
        # Legacy continuous payloads do not carry intervals or log tails. Their
        # transform is still checked below against the current deterministic CDF.
        if stored is None and name in ("pit_lower", "pit_upper", "log_tails"):
            continue
        if not np.array_equal(stored, expected):
            raise ValueError("residuals must come from the same rows and deterministic evaluation")
    lower = np.clip(current.pit_lower, _PROBABILITY_FLOOR, _PROBABILITY_CEILING)
    upper = np.clip(current.pit_upper, _PROBABILITY_FLOOR, _PROBABILITY_CEILING)
    if residuals.log_tails is None:
        # A payload made before log tails: each residual is ``ndtri`` of its ``pit``, and its
        # atoms are the jumps its probabilities show.
        drawn = np.array_equal(residuals.quantile, special.ndtri(residuals.pit))
        atoms = current.pit_lower < current.pit_upper
    else:
        drawn = bool(np.all(_read_in_jump(residuals.pit, residuals.quantile, current.log_tails)))
        atoms = _jumps(current.pit_lower, current.pit_upper, current.log_tails)
    if (
        not np.all((residuals.pit >= lower) & (residuals.pit <= upper))
        or not drawn
        or residuals.randomised_rows != np.count_nonzero(atoms)
    ):
        raise ValueError("residuals must come from the same rows and deterministic evaluation")


def _read_in_jump(pit: NDArray, quantile: NDArray, log_tails: NDArray) -> NDArray[np.bool_]:
    """Whether each residual is one ``_quantiles`` gives its row: ``ndtri(pit)`` inside the
    clip; at the clip, a finite score between those of its jump's two ends, each read from the
    row's ``log_tails`` (the draw itself is not stored), or the clip's own where both ends'
    tails are zero. Each end is allowed ``2**12 u`` of its size for the rounding of a draw
    beside it."""
    ndtri_pit = special.ndtri(pit)
    read = quantile == ndtri_pit
    rows = np.flatnonzero((pit == _PROBABILITY_FLOOR) | (pit == _PROBABILITY_CEILING))
    if not rows.size:
        return read
    log_a, log_b, log_sa, log_sb = log_tails[rows].T
    low, high = normal_scores(log_a, log_sa), normal_scores(log_b, log_sb)
    q = quantile[rows]
    unread = (low == high) & np.isinf(low) & (q == ndtri_pit[rows])
    with np.errstate(invalid="ignore"):
        least = low - 2.0**12 * UNIT_ROUNDOFF * (1.0 + np.abs(low))
        most = high + 2.0**12 * UNIT_ROUNDOFF * (1.0 + np.abs(high))
        read[rows] = (np.isfinite(q) & (least <= q) & (q <= most)) | unread
    return read


def _residual_rng(seed: int, domain: int) -> np.random.Generator:
    """Independent streams: physical atoms, sample atoms, QQ selection/envelope,
    binned bootstrap and reliability bootstrap use domains 0 through 5.
    The legacy replication selection retains the unmodified seed stream.
    """
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(domain,)))


class _ResidualSample(NamedTuple):
    rows: NDArray[np.intp]
    pit: NDArray[np.float64]
    quantile: NDArray[np.float64]


def _sample_residuals(
    residuals: ResidualSet,
    *,
    max_rows: int = _MAX_REPLICATION_ROWS,
    seed: int = 42,
) -> _ResidualSample:
    """Return aligned physical rows and occurrence PIT/quantile values.

    Rows are :func:`replication_sample`'s. Each frequency occurrence of an atom
    or censored row takes a fresh draw; prior and continuous observations keep
    their stored transforms. Selection and sampled atoms use independent
    streams of ``seed``.
    """
    rows = replication_sample(residuals, max_rows=max_rows, seed=seed)
    pit, quantile = residuals.pit[rows], residuals.quantile[rows]
    if residuals.weight_semantics == "frequency" and np.any(residuals.weights != 1.0):
        if residuals.pit_lower is None:
            if residuals.randomised_rows:
                raise ValueError("frequency atom replication needs retained CDF intervals")
        else:
            lower, upper = residuals.pit_lower[rows], residuals.pit_upper[rows]
            tails = None if residuals.log_tails is None else residuals.log_tails[rows]
            atoms = _jumps(lower, upper, tails)
            r = _residual_rng(seed, 1).uniform(size=np.count_nonzero(atoms))
            u = lower[atoms] + (upper[atoms] - lower[atoms]) * r
            pit[atoms] = np.clip(u, _PROBABILITY_FLOOR, _PROBABILITY_CEILING)
            quantile[atoms] = _quantiles(u, r, None if tails is None else tails[atoms])[0]
    return _ResidualSample(rows, pit, quantile)


def residual_values(
    fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    kind: ResidualKind = "quantile",
    **kwargs: Any,
) -> NDArray[np.float64]:
    """Return just the residual array of ``kind``, discarding the rest of the payload."""
    return compute_residuals(fitted, X, y, kind=kind, **kwargs).values(kind)


def replication_sample(
    residuals: ResidualSet,
    *,
    max_rows: int = _MAX_REPLICATION_ROWS,
    seed: int = 42,
) -> NDArray[np.intp]:
    """Return the row indices a row-level check should read.

    Integer frequency weights become literal repeated rows, and under the
    prior contract each row is read once. Above ``max_rows`` occurrences a
    seeded subset of ``max_rows`` of them, drawn without replacement, stands
    in, so a check's reference law of independent rows still holds. Fractional
    weights, which have no literal occurrences, take a seeded
    weight-proportional sample.
    """
    if not isinstance(residuals, ResidualSet):
        raise TypeError("residuals must be a ResidualSet")
    cap = int(max_rows)
    if cap < 1:
        raise ValueError("max_rows must be at least one row")

    weights = residuals.weights
    n_rows = len(weights)
    if residuals.weight_semantics == "case":
        return occurrence_rows(np.ones(n_rows, dtype=np.float64), cap, np.random.default_rng(seed))
    counts = np.rint(weights)
    generator = np.random.default_rng(seed)
    if np.array_equal(weights, counts):
        return occurrence_rows(counts, cap, generator)
    total = float(np.sum(weights, dtype=np.float64))
    size = cap if total > cap else n_rows
    chosen = generator.choice(n_rows, size=size, replace=True, p=weights / total)
    return np.asarray(chosen, dtype=np.intp)


__all__ = [
    "ResidualKind",
    "ResidualSet",
    "compute_residuals",
    "replication_sample",
    "residual_values",
]
