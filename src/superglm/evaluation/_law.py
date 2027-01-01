"""One adapter from a fitted model to each row's whole predictive law, for proper scores.

:class:`RowLaw` is the distributional counterpart of :class:`~superglm.Forecast`: where a
Forecast reads each row's predicted mean per unit of exposure, a RowLaw reads each row's law on
the model's own response scale, as the log score and the CRPS need it. It has the Forecast's
kinds ``"law"`` (a SuperLSS family at each row's parameters, or a SuperGLM's family at its
fitted dispersion) and ``"spliced"`` (a Splice), and is built in one place, :func:`row_law`.

**Weights** follow SCOPE's reading for these scores: a prior weight is inside each row's law
(the law of a rate with precision ``w``) and the row counts once; a frequency weight stands for
that many identical rows. ``mass`` holds the count each row stands for.

**A SuperGLM's law** is its family at the fitted dispersion ``phi``, with the prior weight
folded into the parameters as the exponential dispersion family scales them:

* Gaussian: ``GaussianLS`` at standard deviation ``sqrt(phi / w)``;
* Gamma: ``GammaLS`` at coefficient of variation ``sqrt(phi / w)``;
* Tweedie: ``TweedieLSS`` at dispersion ``phi / w`` and the family's power, and past the
  compound Poisson rate the generator draws, the gamma of the same mean and variance;
* Poisson, negative binomial (NB2) and binomial: the law of ``C / w`` with ``C`` Poisson of
  mean ``w mu``, NB2 of mean ``w mu`` and size ``w theta``, or binomial of ``w`` trials. Their
  CRPS scales with the variable, ``crps(C / w, y) = crps(C, w y) / w``; the Poisson's is Wei
  and Held's (2014, *TEST* 23) closed form as Jordan, Krueger and Lerch (2019, *J. Stat.
  Softw.* 90(12), Appendix A.5) give it.

**A grid of thresholds** is read by :meth:`RowLaw.cdf_grid` in one pass per block of rows.
A family read elementwise takes the block as one call, so its checks and the rows' parameters
are gathered once rather than once per threshold, with each cell the same expression. A count
law walks its masses over a window of counts that depends on the law alone
(:func:`_count_cdf`), so each row reads one log mass instead of one incomplete beta or gamma
per threshold, and rows that share a law read the same ``F`` at each count on any grid.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.linalg  # entered before scipy.special, as tests/test_import_compat.py holds
from numpy.typing import ArrayLike, NDArray
from scipy import special

from superglm._count_lattice import (
    between_counts,
    negative_binomial_tail,
    recorded_count,
    recorded_share,
    refuse_broken_counts,
)
from superglm._roundoff import UNIT_ROUNDOFF
from superglm._warn import warn_caller

LawKind = Literal["law", "spliced"]
#: ``log 2^-969``: a splice body's mass below its threshold under this is divided in logs.
_DEEP_NORM = -969.0 * float(np.log(2.0))
#: Scalar threshold or one threshold per indexed row.
Threshold = float | NDArray[np.float64]
#: ``cdf(z, rows)``: each listed retained row's ``P(Y <= z)``.
RowCdf = Callable[[float, NDArray[np.intp]], NDArray[np.float64]]
#: ``read(levels, at)``: ``P(Y <= levels[k])`` at row ``at[k]``'s parameters, elementwise.
ElementCdf = Callable[[NDArray[np.float64], NDArray[np.intp]], NDArray]
#: ``grid(z, rows)``: ``P(Y <= z_j)`` for ``rows`` by the sorted ``z``.
GridReader = Callable[[NDArray[np.float64], NDArray[np.intp]], NDArray[np.float64]]
#: A grid is read by an elementwise family in calls of at most this many cells, so the
#: thresholds and gathered parameters each call holds stay a few megabytes.
_GRID_CELLS = 1 << 18


@dataclass(frozen=True, eq=False)
class GridCdf:
    """Evaluate ``P(Y <= z)`` at one threshold (callable, like :data:`RowCdf`) or over a grid.

    For ``SuperGLM`` laws, ``point(z, rows, above=True)`` also evaluates ``P(Y > z)``
    directly, where ``z`` is a scalar or one threshold per listed row.
    """

    point: Callable[..., NDArray[np.float64]]
    grid: GridReader

    def __call__(self, z: float, at: NDArray[np.intp]) -> NDArray[np.float64]:
        return self.point(z, at)


def _read_grid(cdf: RowCdf, z: NDArray[np.float64], rows: NDArray[np.intp]) -> NDArray:
    """``F_i(z_j)`` for ``rows`` by thresholds ``z``: the law's grid reader where it has one,
    else one threshold at a time."""
    if isinstance(cdf, GridCdf):
        return cdf.grid(z, rows)
    return np.column_stack([cdf(level, rows) for level in z])


@dataclass(frozen=True, eq=False)
class RowLaw:
    """Each retained row's predictive law, outcome and count, read for proper scores.

    ``positions`` are the retained rows' places among the ``n_input`` rows (a row of weight
    zero is left out), ``response`` their outcomes on the model's scale and ``mass`` the
    identical rows each stands for. ``lattice`` is true when every law lives on the whole
    numbers, so its distribution function holds from one to the next; an outcome need not.
    ``cdf`` reads ``P(Y <= z)``; ``log_score`` and ``crps`` return one score per retained row,
    for one of the rows it stands for. ``quasi_log`` marks the rows whose log score reads a
    count law's density at a count that is not whole: the quasi-likelihood a fit reads there,
    not ``-log P(Y = y)``.
    """

    kind: LawKind
    source: str
    response: NDArray[np.float64]
    mass: NDArray[np.float64]
    positions: NDArray[np.intp]
    n_input: int
    weight_reading: str
    censored: NDArray[np.bool_]
    lattice: bool
    support_lower: float
    quasi_log: NDArray[np.bool_]
    cdf: RowCdf
    _log_score: Callable[[], NDArray[np.float64]]
    _crps: Callable[[], NDArray[np.float64]]

    @property
    def observation_mass(self) -> NDArray[np.float64]:
        """Independent-observation multiplicity per row: ``mass`` under frequency, else ones."""
        if self.weight_reading == "frequency":
            return self.mass
        return np.ones(len(self.mass), dtype=np.float64)

    @property
    def n_rows(self) -> int:
        """The rows the law stands for: its observation multiplicities summed."""
        return int(round(float(np.sum(self.observation_mass))))

    def log_score(self) -> NDArray[np.float64]:
        """``-log f(y)`` per retained row; ``-log P(Y > y)`` for a censored one."""
        return self._log_score()

    def crps(self) -> NDArray[np.float64]:
        """The CRPS of each retained row, refused with a sentence where a row is censored."""
        if np.any(self.censored):
            first = int(self.positions[np.flatnonzero(self.censored)[0]])
            raise ValueError(
                f"{int(np.count_nonzero(self.censored))} rows are censored (first: row {first}); "
                "the CRPS needs each row's complete outcome. Compare the log score instead, "
                "or leave the censored rows out."
            )
        return self._crps()

    def cdf_grid(self, z: NDArray[np.float64], rows: NDArray[np.intp]) -> NDArray[np.float64]:
        """``P(Y <= z_j)`` for ``rows`` by the sorted thresholds ``z``, a ``(rows, thresholds)``
        block, read in one pass where the law takes the grid at once."""
        return _read_grid(self.cdf, z, rows)

    def scores(self, which: str) -> NDArray[np.float64]:
        """``log_score()`` or ``crps()`` by name."""
        if which == "log":
            return self.log_score()
        if which == "crps":
            return self.crps()
        raise ValueError(f"unknown score {which!r}; the law scores are 'log' and 'crps'")


def row_law(
    model: Any,
    X: Any,
    y: Any,
    *,
    sample_weight: Any = None,
    offset: Any = None,
    offsets: Mapping[str, Any] | None = None,
    censored: Any = None,
    n_nodes: int = 64,
) -> RowLaw:
    """Read a fitted SuperGLM, SuperLSS or Splice as each row's law: the one place it is built.

    ``offset`` is a SuperGLM's prediction offset and ``offsets`` a SuperLSS's or Splice's.
    ``censored`` (SuperLSS and Splice) marks rows known only to exceed ``y``. ``n_nodes`` is
    the numeric CRPS's quadrature order where a family has no closed form. A splice's reading
    (``splice_law.SplicedFit``, the fitted model a check reads) is read as its splice.
    """
    from superglm.distributional.api import SuperLSS
    from superglm.distributional.model import DenseDistributionalModel
    from superglm.distributional.splice import Splice
    from superglm.distributional.splice_law import SplicedFit
    from superglm.model.api import SuperGLM

    if isinstance(model, SplicedFit):
        model = model.splice

    if isinstance(model, SuperGLM):
        if offsets is not None or censored is not None:
            raise ValueError(
                "a SuperGLM takes one prediction offset as offset=; offsets= and censored= "
                "are for SuperLSS and Splice models"
            )
        return _glm_law(model, X, y, sample_weight, offset)
    if offset is not None:
        raise ValueError(
            f"a {type(model).__name__} takes its prediction offsets as offsets={{...}}"
        )
    if isinstance(model, SuperLSS | DenseDistributionalModel):
        fitted = model._require_fitted() if isinstance(model, SuperLSS) else model
        return _lss_law(fitted, X, y, sample_weight, offsets, censored, n_nodes)
    if isinstance(model, Splice):
        return _splice_law(model, X, y, sample_weight, offsets, censored)
    raise TypeError(
        f"cannot read a predictive law from {type(model).__name__}; pass a fitted SuperGLM, "
        "SuperLSS or Splice. Stored predicted means carry no law: score them with a score "
        "for the mean instead"
    )


def row_amounts(
    above: ArrayLike, n_rows: int, positions: NDArray[np.intp], counts: NDArray | None
) -> tuple[NDArray[np.float64], float | str]:
    """Validate ``above`` and return per-row thresholds plus the table label (scalar or ``"per_row"``).

    ``above`` is a scalar or one amount per input row aligned by position (like
    ``sample_weight``); missing or infinite values on retained rows are refused. When
    ``counts`` gives a count law's weights (``None`` for continuous laws), thresholds are
    shifted halfway between counts via :func:`between_counts`.
    """
    if isinstance(above, str):
        raise ValueError(
            f"above must be a numeric amount or one amount per row of X "
            f"(for a column, pass its values such as X[{above!r}]); got string {above!r}"
        )
    amounts = np.asarray(above, dtype=np.float64)
    if amounts.shape not in ((), (n_rows,)):
        raise ValueError(
            f"above must be a single amount or one per row of X ({n_rows}); "
            f"got shape {amounts.shape}"
        )
    kept = np.broadcast_to(amounts, (n_rows,))[positions]
    if not np.all(np.isfinite(kept)):
        rows = positions[~np.isfinite(kept)]
        raise ValueError(
            f"above must be finite on every row with positive weight; {len(rows)} "
            f"missing or infinite (first: {rows[:5].tolist()}). Supply finite values "
            "or set their weight to zero."
        )
    label = float(amounts) if amounts.ndim == 0 else "per_row"
    return kept if counts is None else between_counts(kept, counts), label


def same_rows(a: RowLaw, b: RowLaw) -> None:
    """Refuse two laws that read different rows, outcomes or counts, saying why."""
    if not (
        np.array_equal(a.positions, b.positions)
        and np.array_equal(a.mass, b.mass)
        and np.array_equal(a.observation_mass, b.observation_mass)
        and np.array_equal(a.response, b.response)
    ):
        raise ValueError(
            "the two models read the rows differently: their retained rows or weight readings "
            f"differ ({a.source} reads weights as {a.weight_reading}, {b.source} as "
            f"{b.weight_reading}); compare them without sample_weight, or fit both under one "
            "weight reading"
        )


def mixed_measures(families: list[Any], y: NDArray) -> bool:
    """Return whether one family assigns a point mass and the other a density to some value in ``y``.

    ``families`` holds two families (``None`` for a splice) and ``y`` the scored uncensored
    outcomes; continuous-plus-atom laws declare their point masses through ``point_masses``. When true, the log
    score difference shifts with the units of ``y``.
    """
    from superglm.distributional.family import point_masses
    from superglm.distributions import Binomial, NegativeBinomial, Poisson, Tweedie

    def at_a_mass(family: Any) -> NDArray[np.bool_]:
        glm_counts = isinstance(family, Poisson | NegativeBinomial | Binomial)
        if glm_counts or getattr(family, "count_response", False):
            return np.ones(len(y), dtype=bool)
        return np.isin(y, (0.0,) if isinstance(family, Tweedie) else point_masses(family))

    return bool(np.any(at_a_mass(families[0]) != at_a_mass(families[1])))


def mixed_measures_note(families: list[Any], rows: Any) -> tuple[str, ...]:
    """Warn and return a note when a log-score comparison spans :func:`mixed_measures`."""
    bounds = getattr(rows, "bounds", None)
    if not mixed_measures(families, rows.response[... if bounds is None else bounds.side == 0]):
        return ()
    note = (
        "On some rows one model assigns the outcome a probability and the other a density; "
        "log scores on different measures change (even in sign) when the response is rescaled "
        "and do not rank the models. Use which='crps' or a mean score instead."
    )
    warn_caller(note)
    return (note,)


def law_offsets(
    models: list[Any],
    offset: Any,
    a_offset: Any,
    b_offset: Any,
    offsets: Mapping[str, Any] | None,
    a_offsets: Mapping[str, Any] | None,
    b_offsets: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Each model's offset keywords for :func:`row_law`; an offset no model reads is refused.

    ``offset`` (shared or per model) offsets a SuperGLM, ``offsets`` a SuperLSS or Splice.
    """
    from superglm.model.api import SuperGLM

    if offset is not None and (a_offset is not None or b_offset is not None):
        raise ValueError("cannot mix a shared offset with a_offset or b_offset")
    if offsets is not None and (a_offsets is not None or b_offsets is not None):
        raise ValueError("cannot mix shared offsets with a_offsets or b_offsets")
    glm = [isinstance(model, SuperGLM) for model in models] + [None]
    read = (
        ("offset", offset, True in glm),
        ("a_offset", a_offset, glm[0] is True),
        ("b_offset", b_offset, glm[1] is True),
        ("offsets", offsets, False in glm),
        ("a_offsets", a_offsets, glm[0] is False),
        ("b_offsets", b_offsets, glm[1] is False),
    )
    unread = [name for name, value, reads in read if value is not None and not reads]
    if unread:
        raise ValueError(
            f"{', '.join(unread)} would offset no model here: offset=, a_offset= and "
            "b_offset= are a SuperGLM's prediction offset, and offsets=, a_offsets= and "
            "b_offsets= a SuperLSS's or Splice's; pass each model's offsets under its kind"
        )
    pairs = ((a_offset, a_offsets), (b_offset, b_offsets))
    return [
        {"offset": own if offset is None else offset}
        if is_glm
        else {"offsets": own_many if offsets is None else offsets}
        for is_glm, (own, own_many) in zip(glm[: len(models)], pairs[: len(models)], strict=True)
    ]


# --------------------------------------------------------------------------- #
# SuperLSS
# --------------------------------------------------------------------------- #


def _lss_law(
    fitted: Any,
    X: Any,
    y: Any,
    sample_weight: Any,
    offsets: Mapping[str, Any] | None,
    censored: Any,
    n_nodes: int,
) -> RowLaw:
    from superglm.distributional.checks.scores import (
        _retained_crps,
        _retained_log_score,
        _scoring_rows,
    )
    from superglm.distributional.response import require_scalar_response

    family = fitted.family
    require_scalar_response(family, "a proper score of the whole law")
    rows = _scoring_rows(
        fitted, X, y, sample_weight=sample_weight, offsets=offsets, censored=censored
    )
    theta = np.asarray(
        fitted._predict_parameters_resolved(rows.frame, rows.offsets), dtype=np.float64
    )
    prior = rows.prior_law
    flags = np.zeros(len(rows.positions), dtype=bool)
    if rows.bounds is not None:
        flags[np.asarray(rows.bounds.censored_rows(), dtype=np.intp)] = True
    cdf = _lss_cdf(family, theta, prior)
    floor = _refuse_lss_outside_support(family, rows)
    return RowLaw(
        kind="law",
        source="SuperLSS",
        response=rows.response,
        mass=rows.aggregation_mass,
        positions=np.asarray(rows.positions, dtype=np.intp),
        n_input=rows.n_observations,
        weight_reading=rows.resolved.provenance.contract.semantics,
        censored=flags,
        lattice=getattr(family, "count_response", False) and prior is None,
        support_lower=floor,
        quasi_log=np.zeros(len(rows.positions), dtype=bool),
        cdf=cdf,
        _log_score=lambda: _retained_log_score(fitted, rows) / rows.aggregation_mass,
        _crps=lambda: _retained_crps(fitted, rows, method="auto", n_nodes=n_nodes, theta=theta),
    )


def distribution_function_reason(family: Any, prior: NDArray | None) -> str | None:
    """Return why a SuperLSS family cannot supply ``P(Y <= z)`` under ``prior``, or ``None``.

    A family implementing ``DistributionFunctionFamily`` supplies unit-weight CDFs
    (``prior is None``); a family implementing ``PriorWeightedDistributionFunctionFamily``
    supplies CDFs under non-unit prior weights. Used by :func:`crps_by_threshold` and the
    editor's threshold views.
    """
    from superglm.distributional.family import (
        DistributionFunctionFamily,
        PriorWeightedDistributionFunctionFamily,
        family_label,
    )

    if prior is None and isinstance(family, DistributionFunctionFamily):
        return None
    if prior is not None and isinstance(family, PriorWeightedDistributionFunctionFamily):
        return None
    weighted = "" if prior is None else " under prior weights other than 1"
    return (
        f"{family_label(family)}{weighted} gives no distribution function here, and the "
        "Brier score of each threshold reads one; compare the models' CRPS with "
        "superglm.compare(..., which='crps') instead"
    )


def _lss_cdf(family: Any, theta: NDArray, prior: NDArray | None) -> RowCdf:
    """Each row's ``P(Y <= z)``; a family that gives none (:func:`distribution_function_reason`)
    is refused only when it is read.

    The log score and the CRPS need no distribution function, so a family without one is
    still compared on them; only the Brier curves of :func:`crps_by_threshold` read it.
    """
    from superglm.distributional.families.negative_binomial import NegativeBinomialLS

    reason = distribution_function_reason(family, prior)
    if reason is not None:

        def refused(z: float, at: NDArray[np.intp]) -> NDArray[np.float64]:
            raise ValueError(reason)

        return refused
    if isinstance(family, NegativeBinomialLS):
        w = np.ones(len(theta)) if prior is None else prior
        return _negative_binomial_cdf(w * theta[:, 0], w * theta[:, 1], w)
    if prior is None:
        return _elementwise_cdf(lambda levels, at: family.cdf(levels, theta[at]))
    return _elementwise_cdf(
        lambda levels, at: family.cdf_prior_weighted(levels, theta[at], prior[at])
    )


# --------------------------------------------------------------------------- #
# Splice
# --------------------------------------------------------------------------- #


def _splice_law(
    splice: Any, X: Any, y: Any, sample_weight: Any, offsets: Any, censored: Any
) -> RowLaw:
    from superglm.distributional.splice_scores import (
        _gpd_log_survival,
        _log_window,
        splice_crps,
        splice_log_score,
    )

    rows = splice._scored_rows(X, y, sample_weight, censored, offsets, "a splice's scores")
    u = splice.threshold
    family, _, body, tail, q, mass, _ = rows.law
    # The body's mass below u once per row; every threshold then needs one plain body CDF.
    log_norm = _log_window(family, 0.0, u, body)
    body_norm = np.exp(log_norm)
    # Below a norm of 2^-969 a body CDF that is subnormal could be off by 2^-1075 / norm, more
    # than 2^-106 of the ratio, so those rows read the ratio from the log windows.
    deep = log_norm < _DEEP_NORM

    def cdf(z: float, at: NDArray[np.intp]) -> NDArray[np.float64]:
        level = float(z)
        if level <= 0.0:
            return np.zeros(len(at))
        if level <= u:
            inside = np.asarray(family.cdf(np.full(len(at), level), body[at]), dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = inside / body_norm[at]
            far = deep[at]
            if np.any(far):
                kept = at[far]
                ratio[far] = np.exp(_log_window(family, 0.0, level, body[kept]) - log_norm[kept])
            return mass[at] * np.minimum(ratio, 1.0)
        excess = np.full(len(at), level - u)
        survival = np.exp(_gpd_log_survival(excess, tail[at, 0], tail[at, 1]))
        return mass[at] + q[at] * (1.0 - survival)

    semantics = splice.weight_semantics
    score_mass = (
        np.ones(len(rows.positions), dtype=np.float64) if semantics == "prior" else rows.counts
    )
    return RowLaw(
        kind="spliced",
        source="Splice",
        response=rows.response,
        mass=score_mass,
        positions=rows.positions,
        n_input=rows.n_rows,
        weight_reading=semantics,
        censored=rows.censored,
        lattice=False,
        support_lower=0.0,
        quasi_log=np.zeros(len(rows.positions), dtype=bool),
        cdf=cdf,
        _log_score=lambda: splice_log_score(
            rows.law, u, splice.method, rows.response, rows.censored
        ),
        _crps=lambda: splice_crps(rows.law, u, rows.response),
    )


# --------------------------------------------------------------------------- #
# SuperGLM: the family at the fitted dispersion
# --------------------------------------------------------------------------- #


def _glm_law(model: Any, X: Any, y: Any, sample_weight: Any, offset: Any) -> RowLaw:
    from superglm._frame import as_eager_frame
    from superglm._utils import contract_weights
    from superglm.distributions import Binomial
    from superglm.evaluation.forecast import _retained_glm_rows
    from superglm.solvers.dispersion import model_weight_semantics

    if getattr(model, "result", None) is None:
        raise ValueError("the SuperGLM is not fitted; call fit() or fit_reml() first")
    family = model._distribution
    semantics = model_weight_semantics(model)
    n = len(as_eager_frame(X))
    response = np.asarray(y, dtype=np.float64)
    if response.shape != (n,):
        raise ValueError(f"y must give one outcome per row ({n})")
    weights = contract_weights(sample_weight, n, family=family, weight_semantics=semantics)
    positions = np.flatnonzero(weights > 0.0)
    rows, kept_offset = _retained_glm_rows(X, offset, n, positions)
    if isinstance(family, Binomial):
        # A chance that rounds to 1 keeps its complement at the row's own predictor.
        pair = model._predict_with_complement(rows, kept_offset)
        kept, complement = (np.asarray(value, dtype=np.float64) for value in pair)
    else:
        kept = np.asarray(model.predict(rows, kept_offset), dtype=np.float64)
        complement = None
    outcome = response[positions]
    if not (np.all(np.isfinite(kept)) and np.all(np.isfinite(outcome))):
        raise ValueError(
            "every retained row needs a finite predicted mean and outcome; give the other rows "
            "weight zero"
        )
    precision, dispersion = _glm_dispersion(model, weights[positions])
    mass = np.ones(len(positions)) if semantics == "prior" else weights[positions]
    cdf, log_score, crps, lattice, lower = _glm_family_law(
        family, kept, outcome, precision, dispersion, complement
    )
    upper = 1.0 if isinstance(family, Binomial) else np.inf
    _refuse_outside_support(type(family).__name__, outcome, positions, lower, upper)
    # A count law reads the outcome y as the count w y, on its lattice when y is a recorded
    # rate, a whole count k stored as k / w.
    # NEON: A typed share (0.333 of 3) is read at its whole count by the log score.
    typed = isinstance(family, Binomial)
    counted = recorded_share(outcome, precision, "prior") if typed else outcome
    quasi = (recorded_count(counted, precision) / precision != counted) & lattice
    return RowLaw(
        kind="law",
        source="SuperGLM",
        response=outcome,
        mass=mass,
        positions=positions,
        n_input=n,
        weight_reading=semantics,
        censored=np.zeros(len(positions), dtype=bool),
        lattice=lattice and bool(np.all(precision == 1.0)),
        support_lower=lower,
        quasi_log=quasi,
        cdf=cdf,
        _log_score=log_score,
        _crps=crps,
    )


def _glm_dispersion(model: Any, weights: NDArray) -> tuple[NDArray, NDArray]:
    """Return each row's prior precision weight (1 for non-prior semantics) and dispersion ``phi / w``."""
    from superglm._weight_units import likelihood_scale
    from superglm.distributions import _FLOAT64_MIN_NORMAL
    from superglm.solvers.dispersion import model_weight_semantics

    precision = weights if model_weight_semantics(model) == "prior" else np.ones(len(weights))
    # An exact fit's 0 is read at the least normal float, as its likelihood is, and the floor
    # holds after the weight, so a gamma's shape stays finite.
    phi = float(likelihood_scale(model.result).phi)
    return precision, np.maximum(phi / precision, _FLOAT64_MIN_NORMAL)


def glm_rows_above(
    model: Any,
    mu: NDArray,
    outcome: NDArray,
    weights: NDArray,
    above: ArrayLike,
    n_rows: int,
    positions: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float | str]:
    """Return exceedance indicators, model survival probabilities and label for ``actual_expected_table(above=...)``.

    Validates finite outcomes (and integer counts for discrete families), resolves
    ``above`` via :func:`row_amounts`, and evaluates ``P(Y > amount)`` at ``mu``.
    """
    from superglm.distributions import Binomial

    if not np.all(np.isfinite(outcome)):
        raise ValueError(
            "Every row with positive weight requires a finite outcome; give other rows weight zero."
        )
    precision, dispersion = _glm_dispersion(model, weights)
    if isinstance(model._distribution, Binomial):
        outcome = recorded_share(outcome, precision, "prior")
    law, _, _, lattice, _ = _glm_family_law(model._distribution, mu, outcome, precision, dispersion)
    if lattice:
        refuse_broken_counts(outcome, precision, positions)
    amounts, label = row_amounts(above, n_rows, positions, precision if lattice else None)
    chance = law.point(amounts, np.arange(len(mu)), above=True)
    return (outcome > amounts).astype(np.float64), chance, label


def _lss_support_lower(family: Any) -> float:
    """Lower endpoint of a scalar SuperLSS family's response support, or ``-inf``."""
    support = getattr(family, "response_support", None)
    lower = getattr(support, "lower", None)
    return -np.inf if lower is None else float(lower)


def _refuse_lss_outside_support(family: Any, rows: Any) -> float:
    """Refuse outcomes outside ``family``'s support (or non-integer count rows) and return its lower bound.

    ``rows`` is a ``_ScoringRows`` holding the retained observations.
    """
    from superglm.distributional.family import family_label

    floor = _lss_support_lower(family)
    positions = np.asarray(rows.positions, dtype=np.intp)
    upper = getattr(getattr(family, "response_support", None), "upper", None)
    ceiling = np.inf if upper is None else float(upper)
    _refuse_outside_support(family_label(family), rows.response, positions, floor, ceiling)
    if getattr(family, "count_response", False):
        weights = np.ones(len(rows.response)) if rows.prior_law is None else rows.prior_law
        refuse_broken_counts(rows.response, weights, positions)
    return floor


def _refuse_outside_support(
    name: str, response: NDArray, positions: NDArray[np.intp], lower: float, upper: float
) -> None:
    """Refuse, before any score is read, rows whose outcome lies outside the law's support.

    The law gives such an outcome no probability, so its log score is infinite and its CRPS
    formulas, written for outcomes the law can give, return a number that is not the CRPS.
    """
    outside = (response < lower) | (response > upper)
    if not np.any(outside):
        return
    rows = positions[outside]
    where = f"below {lower:g}" if upper == np.inf else f"outside [{lower:g}, {upper:g}]"
    raise ValueError(
        f"{len(rows)} of {len(response)} rows have an outcome {where}, where a {name} law "
        f"gives no probability (rows {rows[:5].tolist()}), so neither its log score nor its "
        "CRPS is defined there. Check those outcomes, or give those rows weight zero."
    )


def _glm_family_law(
    family: Any,
    mu: NDArray,
    y: NDArray,
    w: NDArray,
    dispersion: NDArray,
    complement: NDArray | None = None,
) -> tuple[RowCdf, Callable[[], NDArray], Callable[[], NDArray], bool, float]:
    """``cdf``, ``log_score``, ``crps``, lattice and support floor of a GLM family's law, at
    each row's prior weight ``w`` and dispersion ``phi / w``; a binomial's ``complement`` is
    ``1 - mu`` at the row's own predictor."""
    from superglm.distributions import Binomial, Gamma, Gaussian, NegativeBinomial, Poisson, Tweedie

    if isinstance(family, Tweedie):
        return (*_tweedie_law(family, mu, y, dispersion), False, 0.0)
    if isinstance(family, Gaussian | Gamma):
        lss, theta = _glm_lss_parameters(family, mu, dispersion)
        return (
            *_lss_family_law(lss, theta, y),
            False,
            -np.inf if isinstance(family, Gaussian) else 0.0,
        )
    if isinstance(family, Poisson):
        return (*_poisson_law(w * mu, w * y, w), True, 0.0)
    if isinstance(family, NegativeBinomial):
        return (*_negative_binomial_law(w * mu, w * float(family.theta), w * y, w), True, 0.0)
    if isinstance(family, Binomial):
        trials = np.rint(w)
        if not np.array_equal(trials, w):
            raise ValueError(
                "A binomial law requires whole trials, and these weights are not whole. "
                "Compare predicted means with compare(..., which='squared_error'), or call "
                "actual_expected_table() without above= instead."
            )
        failure = 1.0 - mu if complement is None else complement
        return (*_binomial_law(mu, failure, w * y, trials), True, 0.0)
    raise ValueError(
        f"a {type(family).__name__} SuperGLM has no law here for the log score or the CRPS; "
        "compare its predicted means with a score for the mean (which='squared_error', "
        "'poisson', 'gamma' or a Tweedie power)"
    )


def _glm_lss_parameters(family: Any, mu: NDArray, dispersion: NDArray) -> tuple[Any, NDArray]:
    """The matching LSS family and each row's parameters at its dispersion ``phi / w``."""
    from superglm.distributional.families.gamma import GammaLS
    from superglm.distributional.families.gaussian import GaussianLS
    from superglm.distributions import Gaussian

    if isinstance(family, Gaussian):
        # no floor under the standard deviation: the GLM's own dispersion sets it
        return GaussianLS(scale_floor=0.0), np.column_stack((mu, np.sqrt(dispersion)))
    return GammaLS(), np.column_stack((mu, np.sqrt(dispersion)))


def _tweedie_law(
    family: Any, mu: NDArray, y: NDArray, dispersion: NDArray
) -> tuple[RowCdf, Callable[[], NDArray], Callable[[], NDArray]]:
    """The Tweedie law at each row; past the generator's Poisson rate, the gamma of its mean
    and variance. A Tweedie's skewness is ``p / sqrt(k)``, ``k = mu^(2-p) / phi`` (Jorgensen
    1997, *The Theory of Dispersion Models*, ch. 4); that gamma, of shape ``k`` (the gamma
    approximation of a compound Poisson total, Seal 1977, *ASTIN Bull.* 9), has ``2 /
    sqrt(k)``, so it misses by ``(2 - p) / sqrt(k)``: past the rate the generator draws,
    ``k > (2 - p) 9.2e18``, below ``3.3e-10`` near the small-dispersion limit (a normal) and
    the ``p -> 2`` limit (a gamma) alike, where a normal would miss by ``p / sqrt(k)``.
    :class:`TweedieLSS` holds a power strictly inside walls in ``(1, 2)``, so the last float
    below 2 reads the gamma on every row, missing by ``u / sqrt(k)``; the first float above 1
    is refused.
    """
    from superglm._tweedie import _POISSON_LAM_MAX
    from superglm.distributional.families.gamma import GammaLS
    from superglm.distributional.families.tweedie import TweedieLSS
    from superglm.distributions import _FLOAT64_MIN_NORMAL

    p = float(family.p)
    lower, upper = min(1.05, 0.5 * (1.0 + p)), max(1.95, 0.5 * (p + 2.0))
    if lower <= 1.0:
        raise ValueError(
            f"a Tweedie power of {p!r} is the nearest float to 1, and its law cannot be read "
            f"here; refit with a power of at least {float(np.nextafter(p, 2.0))!r}, or with "
            "the Poisson family"
        )
    with np.errstate(divide="ignore", over="ignore"):
        rate = np.power(mu, 2.0 - p) / (dispersion * (2.0 - p))
        # The gamma's squared CV is the Tweedie's, floored as an exact fit's dispersion is.
        squared_cv = np.maximum(dispersion * np.power(mu, p - 2.0), _FLOAT64_MIN_NORMAL)
    limiting = (rate > _POISSON_LAM_MAX) | (upper >= 2.0)
    gamma = (GammaLS(), np.column_stack((mu, np.sqrt(squared_cv))))
    if np.all(limiting):
        return _lss_family_law(*gamma, y)
    tweedie = TweedieLSS(power_lower=lower, power_upper=upper)
    theta = np.column_stack((mu, dispersion, np.full(len(mu), p)))
    if not np.any(limiting):
        return _lss_family_law(tweedie, theta, y)
    return _joined(
        limiting,
        _lss_family_law(gamma[0], gamma[1][limiting], y[limiting]),
        _lss_family_law(tweedie, theta[~limiting], y[~limiting]),
    )


def _joined(
    mask: NDArray[np.bool_], inside: tuple, outside: tuple
) -> tuple[RowCdf, Callable[[], NDArray], Callable[[], NDArray]]:
    """One law of ``inside`` on the rows ``mask`` marks and ``outside`` on the rest."""
    parts = ((mask, inside), (~mask, outside))
    local = np.where(mask, np.cumsum(mask) - 1, np.cumsum(~mask) - 1)

    def point(z: Threshold, at: NDArray[np.intp], above: bool = False) -> NDArray[np.float64]:
        out = np.empty(len(at))
        level = np.broadcast_to(z, len(at))
        for side, law in parts:
            mine = side[at]
            if np.any(mine):
                out[mine] = law[0].point(level[mine], local[at[mine]], above)
        return out

    def grid(z: NDArray[np.float64], rows: NDArray[np.intp]) -> NDArray[np.float64]:
        out = np.empty((len(rows), len(z)))
        for side, law in parts:
            mine = side[rows]
            if np.any(mine):
                out[mine] = _read_grid(law[0], z, local[rows[mine]])
        return out

    def scores(index: int) -> Callable[[], NDArray]:
        def read() -> NDArray[np.float64]:
            out = np.empty(len(mask))
            for side, law in parts:
                if np.any(side):
                    out[side] = law[index]()
            return out

        return read

    return GridCdf(point, grid), scores(1), scores(2)


def _lss_family_law(
    family: Any, theta: NDArray, y: NDArray
) -> tuple[RowCdf, Callable[[], NDArray], Callable[[], NDArray]]:
    from superglm.distributional.checks.scores import crps_closed_form
    from superglm.distributional.family import bounded_observation
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.evaluation._tail import row_chance_above

    cdf = _elementwise_cdf(
        lambda levels, at: family.cdf(levels, theta[at]),
        lambda levels, at: row_chance_above(family, family.cdf, levels, theta[at], None)[0],
    )

    def log_score() -> NDArray[np.float64]:
        # The family's own likelihood at unit weight, the prior weight already in theta.
        unit = resolve_likelihood_weights(
            None, n_observations=len(y), contract=WeightContract("prior")
        )
        plan = family.bind_likelihood(y, unit, bounded_observation(None))
        evaluation = family.evaluate_natural(y, theta, plan, derivative_order=0)
        return -np.asarray(evaluation.reported_log_likelihood, dtype=np.float64)

    return cdf, log_score, lambda: crps_closed_form(family, y, theta)


def _elementwise_cdf(read: ElementCdf, survival: ElementCdf | None = None) -> GridCdf:
    """Wrap elementwise ``P(Y <= y)`` reader ``read`` (and optional ``P(Y > y)`` ``survival``) as a :class:`GridCdf`.

    Evaluates single thresholds directly and grids in row-by-threshold blocks of at most
    ``_GRID_CELLS`` cells, keeping identical operands in both paths.
    """

    def point(z: Threshold, at: NDArray[np.intp], above: bool = False) -> NDArray[np.float64]:
        side = survival if above else read
        return np.asarray(side(np.full(len(at), z, dtype=np.float64), at), dtype=np.float64)

    def grid(z: NDArray[np.float64], rows: NDArray[np.intp]) -> NDArray[np.float64]:
        out = np.empty((len(rows), len(z)))
        per = max(1, _GRID_CELLS // len(z))
        for start in range(0, len(rows), per):
            block = rows[start : start + per]
            values = read(np.tile(z, len(block)), np.repeat(block, len(z)))
            out[start : start + len(block)] = np.reshape(values, (len(block), len(z)))
        return out

    return GridCdf(point, grid)


#: A count law's ``log P(C = k)`` at counts ``k`` of ``rows``.
CountRead = Callable[[NDArray[np.float64], NDArray[np.intp]], NDArray[np.float64]]


def _count_cdf(
    point: Callable[..., NDArray[np.float64]],
    w: NDArray,
    law: int,
    parameters: tuple[NDArray, NDArray, NDArray],
    mode: NDArray,
    walkable: NDArray[np.bool_],
    log_mass: CountRead,
) -> GridCdf:
    """``P(C / w <= z)`` of a count law ``C``: ``point`` at one threshold, and over a grid each
    row's counts ``floor(z_j w)`` at once, read from one walk over the law's own window.

    :func:`lattice_cdf` walks a row from its mode's mass, read by ``log_mass`` in Loader's
    (2000) form, by the ratios ``law`` names at ``parameters``, over the counts 0 to the law's
    right truncation point, and states the rounding. The window depends on the law alone, so
    rows that share a law read the same ``F`` at each count, bit for bit, whatever their
    weights, the grid, or the block of rows or thresholds read; a row reads no special
    function. A row that is not ``walkable`` (a law with all its mass on one count, where a
    binomial's ratios would divide by zero) or whose window passes the walk's length is read
    one threshold at a time; that too is decided by the law alone, never by the grid.
    """
    from superglm.evaluation._threshold_kernels import _WALK_COUNTS, lattice_cdf, native

    walked = walkable & (mode < _WALK_COUNTS - 1)

    def grid(z: NDArray[np.float64], rows: NDArray[np.intp]) -> NDArray[np.float64]:
        counts = recorded_count(z[None, :], w[rows][:, None])
        out = np.empty((len(rows), len(z)))
        inside = np.flatnonzero(walked[rows])
        at = rows[inside]
        with np.errstate(under="ignore"):
            start = np.exp(log_mass(mode[at], at))
        first, second, third = (native(values[at]) for values in parameters)
        values, ends = lattice_cdf(
            native(counts[inside]), native(mode[at]), native(start), law, first, second, third
        )
        out[inside] = values
        alone = np.ones(len(rows), dtype=bool)
        alone[inside[ends >= 0]] = False
        if np.any(alone):
            out[alone] = np.column_stack([point(level, rows[alone]) for level in z])
        return out

    return GridCdf(point, grid)


def _poisson_law(
    rate: NDArray, count: NDArray, w: NDArray
) -> tuple[RowCdf, Callable[[], NDArray], Callable[[], NDArray]]:
    """``C / w`` with ``C`` Poisson of mean ``rate``, at counts ``count = w y``.

    Its log mass is the Poisson family's own, read in Loader's (2000) form above count 16, so a
    large count's central mass keeps its digits rather than cancel ``y log l - l - log y!``.
    """
    from superglm.distributions import _poisson_log_density, _poisson_log_mass
    from superglm.evaluation._threshold_kernels import POISSON

    def point(z: Threshold, at: NDArray[np.intp], above: bool = False) -> NDArray[np.float64]:
        k = recorded_count(z, w[at])
        tail = (special.pdtrc if above else special.pdtr)(np.maximum(k, 0.0), rate[at])
        return np.where(k >= 0.0, tail, 1.0 if above else 0.0)

    cdf = _count_cdf(
        point, w, POISSON, (rate, rate, rate), np.floor(rate), rate > 0.0,
        lambda k, rows: _poisson_log_mass(k, rate[rows]),
    )  # fmt: skip

    def log_score() -> NDArray[np.float64]:
        return -_poisson_log_density(count, rate)

    def crps() -> NDArray[np.float64]:
        # Wei and Held (2014): (y - l)(2F(y) - 1) + 2 l f(floor y) - l e^{-2l}(I0(2l) + I1(2l)).
        floor = np.floor(count)
        below = special.pdtr(floor, rate)
        mass = np.exp(_poisson_log_density(floor, rate))
        bessel = special.i0e(2.0 * rate) + special.i1e(2.0 * rate)
        value = (count - rate) * (2.0 * below - 1.0) + 2.0 * rate * mass - rate * bessel
        return value / w

    return cdf, log_score, crps


def _negative_binomial_law(
    mean: NDArray, size: NDArray, count: NDArray, w: NDArray
) -> tuple[RowCdf, Callable[[], NDArray], Callable[[], NDArray]]:
    """``C / w`` with ``C`` NB2 of mean ``mean`` and size ``size``, at counts ``count = w y``.

    Its log mass is Loader's (2000) saddle-point form, which keeps its digits at counts and
    sizes where the log-gamma differences of the family's own density cancel, and the law's
    Poisson limit at any size.
    """
    from superglm.distributional.checks.scores import crps_closed_form
    from superglm.distributional.families.negative_binomial import NegativeBinomialLS
    from superglm.distributions import _negative_binomial_log_mass

    def log_score() -> NDArray[np.float64]:
        return -_negative_binomial_log_mass(count, mean, size)

    def crps() -> NDArray[np.float64]:
        theta = np.column_stack((mean, size))
        return crps_closed_form(NegativeBinomialLS(), count, theta) / w

    return _negative_binomial_cdf(mean, size, w), log_score, crps


def _negative_binomial_cdf(mean: NDArray, size: NDArray, w: NDArray) -> RowCdf:
    """``P(C / w <= z)`` with ``C`` NB2 of mean ``mean`` and size ``size``."""
    from superglm.distributions import _negative_binomial_log_mass
    from superglm.evaluation._threshold_kernels import NEGATIVE_BINOMIAL

    success = size / (size + mean)
    failure = mean / (size + mean)

    def point(z: Threshold, at: NDArray[np.intp], above: bool = False) -> NDArray[np.float64]:
        k = recorded_count(z, w[at])
        return negative_binomial_tail(k, size[at], success[at], failure[at], above=above)

    with np.errstate(over="ignore"):
        mode = np.where(size > 1.0, np.floor((size - 1.0) * (mean / size)), 0.0)
    return _count_cdf(
        point, w, NEGATIVE_BINOMIAL, (failure, size, size), mode,
        (success > 0.0) & (failure > 0.0),
        lambda k, at: _negative_binomial_log_mass(k, mean[at], size[at]),
    )  # fmt: skip


def _binomial_law(
    p: NDArray, q: NDArray, successes: NDArray, trials: NDArray
) -> tuple[GridCdf, Callable[[], NDArray], Callable[[], NDArray]]:
    """The share ``C / n`` with ``C`` binomial of ``n`` trials, at ``successes = n y``.

    ``p`` and its complement ``q`` are the model's, each at the row's own predictor, so a
    chance that rounds to 1 keeps the ``q`` float64 holds. Its log mass is Loader's (2000)
    saddle-point form: ``log n! - log k! - log (n - k)!`` and the likelihood terms are each
    about ``n log n`` and cancel to a few units, so at ``1e14`` trials their sum would be off by
    about 0.2.
    """
    from superglm.distributions import _binomial_log_mass
    from superglm.evaluation._threshold_kernels import BINOMIAL

    def point(z: Threshold, at: NDArray[np.intp], above: bool = False) -> NDArray[np.float64]:
        n = trials[at]
        k = recorded_count(z, n)
        side = _binomial_above if above else _binomial_below
        inside = side(np.clip(k, 0.0, n - 1.0), n, p[at], q[at])
        none, all_ = (1.0, 0.0) if above else (0.0, 1.0)
        return np.where(k < 0.0, none, np.where(k >= n, all_, inside))

    cdf = _count_cdf(
        point, trials, BINOMIAL, (p, q, trials),
        np.minimum(np.floor((trials + 1.0) * p), trials), (p > 0.0) & (q > 0.0),
        lambda k, at: _binomial_log_mass(k, trials[at], p[at], q[at]),
    )  # fmt: skip

    def log_score() -> NDArray[np.float64]:
        count = trials * recorded_share(successes / trials, trials, "prior")
        return -_binomial_log_mass(count, trials, p, q)

    def crps() -> NDArray[np.float64]:
        return _binomial_crps(p, q, successes, trials) / trials

    return cdf, log_score, crps


def binomial_tails(
    p: NDArray, q: NDArray, yes: NDArray, trials: NDArray
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """NEON: ``P(C < k)``, ``P(C <= k)``, ``P(C >= k)`` and ``P(C > k)`` of each row's count ``k = yes``,
    each read on its own side, with ``P(C < k) <= P(C <= k)`` kept through rounding."""
    law, at = _binomial_law(p, q, yes, trials)[0], np.arange(len(p))
    below, own = (yes - 1.0) / trials, yes / trials
    less, from_own = law.point(below, at), law.point(below, at, above=True)
    return (
        less,
        np.maximum(less, law.point(own, at)),
        from_own,
        np.minimum(from_own, law.point(own, at, above=True)),
    )


#: A binomial row's first window reaches this many standard deviations, and
#: ``_BINOMIAL_CELLS`` cells more, each side of its mean.
_BINOMIAL_REACH = 10.0
_BINOMIAL_CELLS = 16.0


def _binomial_below(k: NDArray, n: NDArray, p: NDArray, q: NDArray) -> NDArray[np.float64]:
    """``P(C <= k) = 1 - I_p(k + 1, n - k) = I_q(n - k, k + 1)`` for ``C`` binomial of ``n``
    trials at chance ``p = 1 - q``, ``k < n``.

    The second form is the symmetry ``F(k; n, p) = S(n - k - 1; n, q)``. Each row reads the
    incomplete beta at the smaller of ``p`` and ``q``, since it forms the other as one minus it
    (DiDonato and Morris 1992, *ACM TOMS* 18(3)): a chance of ``1 - 1e-12`` keeps ``q``'s
    digits. It takes any count of trials; SciPy's ``bdtr`` reads ``n`` as a C ``int``, which
    wraps above ``2**31 - 1``.
    """
    k, n, p, q = np.broadcast_arrays(k, n, p, q)
    out = np.empty(k.shape)
    near = p <= q
    out[near] = special.betaincc(k[near] + 1.0, n[near] - k[near], p[near])
    far = ~near
    out[far] = special.betainc(n[far] - k[far], k[far] + 1.0, q[far])
    return out


def _binomial_above(k: NDArray, n: NDArray, p: NDArray, q: NDArray) -> NDArray[np.float64]:
    """``P(C > k) = I_p(k + 1, n - k) = 1 - I_q(n - k, k + 1)``, read directly at the smaller
    chance, as :func:`_binomial_below` reads its complement, so a far tail keeps its digits."""
    k, n, p, q = np.broadcast_arrays(k, n, p, q)
    out = np.empty(k.shape)
    near = p <= q
    out[near] = special.betainc(k[near] + 1.0, n[near] - k[near], p[near])
    far = ~near
    out[far] = special.betaincc(n[far] - k[far], k[far] + 1.0, q[far])
    return out


#: The windows' cells are read in blocks of rows holding about this many.
_BINOMIAL_BLOCK = 1 << 20


def _binomial_crps(p: NDArray, q: NDArray, s: NDArray, n: NDArray) -> NDArray[np.float64]:
    """``crps(C, s) = sum_k (F(k) - 1{s <= k})^2`` over cells ``k = 0, ..., n - 1``, ``C``
    binomial of ``n`` trials, plus ``(k + 1 - s)(1 - 2 F(k))`` for a count ``s`` inside cell ``k``.

    The sum runs over the whole support (Jordan, Krueger and Lerch 2019, *J. Stat. Softw.*
    90(12), Appendix A.5). Below a cell ``lo`` each term is within ``2 F(lo)`` of 0 or 1, and
    above ``hi`` within ``2 S(hi)``, so a row sums ``F(k)^2`` below ``s`` and ``S(k)^2`` from it
    (the side that keeps its digits) on ``[lo, hi]`` and counts the 1s outside. The window
    holds once ``2 (lo F(lo) + (n - 1 - hi) S(hi))`` is at most ``u`` times the score, and
    otherwise doubles; the first reaches ten standard deviations each side, so a row reads
    about ``20 sqrt(n p q)`` cells, whatever its trials. ``q`` is the model's complement of
    ``p``, which every probability, bound and spread here reads.
    """
    total = np.empty(len(p))
    half = np.ceil(_BINOMIAL_REACH * np.sqrt(n * p * q)) + _BINOMIAL_CELLS
    centre = np.floor(n * p)
    todo = np.arange(len(p))
    while len(todo):
        last = n[todo] - 1.0
        lo = np.clip(centre[todo] - half[todo], 0.0, last)
        hi = np.clip(centre[todo] + half[todo], 0.0, last)
        value, outside = _binomial_window(p[todo], q[todo], s[todo], n[todo], lo, hi)
        # A window over the whole support leaves no cell outside.
        held = (outside <= UNIT_ROUNDOFF * value) | ((lo == 0.0) & (hi == last))
        total[todo[held]] = value[held]
        todo = todo[~held]
        half[todo] *= 2.0
    return total


def _binomial_window(
    p: NDArray, q: NDArray, s: NDArray, n: NDArray, lo: NDArray, hi: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each row's score from its cells ``[lo, hi]`` and the count of 1s outside them, and the
    most the cells outside can differ from that count."""
    width = (hi - lo + 1.0).astype(np.int64)
    starts = np.cumsum(width) - width
    inside = np.empty(len(p))
    blocks = np.flatnonzero(np.diff(starts // _BINOMIAL_BLOCK, prepend=-1))
    for first, stop in zip(blocks, [*blocks[1:], len(p)], strict=True):
        cells = width[first:stop]
        local = np.cumsum(cells) - cells
        owner = np.repeat(np.arange(first, stop), cells)
        k = lo[owner] + (np.arange(int(np.sum(cells))) - np.repeat(local, cells))
        below = k < s[owner]
        term = np.empty(len(k))
        rows, other = owner[below], owner[~below]
        term[below] = _binomial_below(k[below], n[rows], p[rows], q[rows])
        term[~below] = _binomial_above(k[~below], n[other], p[other], q[other])
        inside[first:stop] = np.add.reduceat(term * term, local)
    up = np.ceil(s)
    ones = np.maximum(lo - up, 0.0) + np.maximum(up - 1.0 - hi, 0.0)
    cell = np.clip(np.floor(s), 0.0, n - 1.0)
    rest = np.where(s > cell, np.maximum(cell + 1.0 - s, 0.0), 0.0)
    split = np.flatnonzero(rest)
    step = np.zeros(len(p))
    below_cell = _binomial_below(cell[split], n[split], p[split], q[split])
    step[split] = rest[split] * (1.0 - 2.0 * below_cell)
    outside = np.zeros(len(p))
    left, right = np.flatnonzero(lo > 0.0), np.flatnonzero(hi < n - 1.0)
    outside[left] = lo[left] * _binomial_below(lo[left], n[left], p[left], q[left])
    beyond = _binomial_above(hi[right], n[right], p[right], q[right])
    outside[right] += (n[right] - 1.0 - hi[right]) * beyond
    return inside + ones + step, 2.0 * outside


__all__ = ["RowLaw", "distribution_function_reason", "law_offsets", "row_law", "same_rows"]
