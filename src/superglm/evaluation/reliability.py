"""CORP mean reliability: the staircase, its whole-graph band, and the score's three parts.

The staircase is the weighted isotonic regression of the outcome on the predicted mean
(Gneiting and Resin 2023, *Electronic Journal of Statistics* 17(2), Definition 3.2), weighted
by exposure as Wuthrich (2026, arXiv 2609.26445, Definition 3.2 and eq. 4.12) argues a premium
must be: under exposure-weighted calibration each cohort of predicted rates pays for its own
claims. An unweighted fit reads the policy-weighted mean instead, which differs from it by
``Cov(V, Y | Pi) / E[V | Pi]`` (his eq. 3.7) wherever exposure and risk move together.

The mean score of any Bregman score splits exactly into miscalibration, discrimination and
uncertainty, ``S = MCB - DSC + UNC`` with ``MCB, DSC >= 0`` (Gneiting and Resin 2023,
Theorem 3.3; Dimitriadis, Gneiting and Jordan 2021, *PNAS* 118(8), Theorem 1 for the Brier
score), and ``R* = (DSC - MCB) / UNC`` is their universal coefficient of determination.

**The band.** Each redraw draws every row's outcome from the model's own law (Gneiting and
Resin 2023, Appendix B, Algorithms 2 and 3, under the hypothesis of auto-calibration) and
refits the staircase. Their band is pointwise, so with many steps a calibrated forecast leaves
it somewhere far more often than 5% of the time. Here it is held for the whole staircase at
once by the directional quantile envelope of Myllymaki, Mrkvicka, Grabarnik, Seijo and Hahn
(2017, *JRSS B* 79(2), eqs. 18 and 22, Theorem 5.1): each step is scaled by the 2.5% and
97.5% quantiles about their median of its redraws and the observed staircase together (their
Remark 2), each curve's largest scaled deviation is its statistic, and the band's scale is
Barnard's Monte Carlo rank of the redraws' statistics
(:func:`superglm.stats.monte_carlo_level`), the rule the editor's other checks use: the
observed staircase leaves the band exactly when it ranks among the most extreme
``floor(alpha (s + 1))`` of the ``s + 1`` curves. A step outside the band is evidence against
calibration that allows for the number of steps read.

Redraws from the law test the law, not only the mean (Gneiting and Resin's B.1): a Poisson
model of overdispersed counts can flag a calibrated staircase. ``pearson_dispersion`` is
reported beside the band for that reading.

**The luck line.** The same redraws give the MCB a calibrated forecast shows by chance; its
Barnard rank is ``mcb_luck`` and ``mcb_p`` is the Monte Carlo p-value of the observed MCB
(Gneiting and Resin, Appendix B).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from superglm.evaluation._bregman import BregmanScore, bregman_score
from superglm.evaluation._isotonic import PooledFit, PooledIsotonic
from superglm.evaluation.forecast import Forecast, _read_forecast, _warn_unread_bounds

SCHEMA_VERSION = 1
#: Redraws behind a band by default: Barnard's rank at 5% is then the 10th largest of 199.
_DEFAULT_REDRAWS = 199
#: The quantiles each step's redraws are scaled by.
_ENVELOPE_QUANTILES = (0.025, 0.5, 0.975)

BandSource = Literal["model_law", "holdout_predictive", "supplied", "none"]


def _json_float(value: Any) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None


def _json_floats(values: NDArray | None) -> list[float | None] | None:
    if values is None:
        return None
    return [_json_float(value) for value in np.asarray(values, dtype=np.float64)]


@dataclass(frozen=True, eq=False)
class MeanReliability:
    """The CORP mean reliability diagram of one forecast, with its band and score parts.

    Steps (one entry per block of the staircase, in increasing order of prediction):

    ``x_lo``, ``x_hi``
        The lowest and highest prediction in the step.
    ``recalibrated``
        The step's height: the weighted mean outcome of its rows.
    ``weight``, ``rows``
        The step's total weight and the rows it holds (frequency weights counted).
    ``actual``, ``expected``
        ``sum w y`` and ``sum w x`` over the step: events and expected events for a claim
        frequency weighted by exposure.
    ``zero``
        True for a step with no events (height 0), which a log axis draws in a strip of its own.
    ``lower``, ``upper``
        The band at the step (``None`` without a band).
    ``flagged``
        True for a step outside the band.

    Overall: ``band_level`` (0.95), ``band_source`` (``"model_law"``,
    ``"holdout_predictive"``, ``"supplied"`` or ``"none"``), ``score`` (its name),
    ``mean_score``, ``mcb``, ``dsc``, ``unc`` (``mean_score = mcb - dsc + unc``), ``r_star``,
    ``mcb_luck`` and ``mcb_p`` (the luck line and Monte Carlo p-value of ``mcb``), ``unit``
    (what the averages are per), ``weight_reading``, ``pearson_dispersion`` (the Pearson
    statistic per row under the score's variance function ``x^p``; about 1 under a Poisson or
    any unit-dispersion law), ``outside`` (steps flagged), ``n_rows``, ``n_redraws``,
    ``seed`` and ``notes`` (sentences a reader needs).
    """

    x_lo: NDArray[np.float64]
    x_hi: NDArray[np.float64]
    recalibrated: NDArray[np.float64]
    weight: NDArray[np.float64]
    rows: NDArray[np.float64]
    actual: NDArray[np.float64]
    expected: NDArray[np.float64]
    zero: NDArray[np.bool_]
    lower: NDArray[np.float64] | None
    upper: NDArray[np.float64] | None
    flagged: NDArray[np.bool_] | None
    band_level: float
    band_source: BandSource
    score: str
    mean_score: float
    mcb: float
    dsc: float
    unc: float
    r_star: float | None
    mcb_luck: float | None
    mcb_p: float | None
    unit: str
    weight_reading: str
    pearson_dispersion: float | None
    outside: int | None
    n_rows: int
    n_redraws: int
    seed: int
    notes: tuple[str, ...] = field(default=())
    kind: str = "mean_reliability"
    schema_version: int = SCHEMA_VERSION

    @property
    def n_steps(self) -> int:
        """The number of steps in the staircase."""
        return len(self.recalibrated)

    def to_json(self) -> dict[str, Any]:
        """The payload as plain JSON values; a number with no finite value is ``None``."""
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "blocks": {
                "x_lo": _json_floats(self.x_lo),
                "x_hi": _json_floats(self.x_hi),
                "recalibrated": _json_floats(self.recalibrated),
                "weight": _json_floats(self.weight),
                "rows": _json_floats(self.rows),
                "actual": _json_floats(self.actual),
                "expected": _json_floats(self.expected),
                "zero": [bool(value) for value in self.zero],
                "lower": _json_floats(self.lower),
                "upper": _json_floats(self.upper),
                "flagged": None if self.flagged is None else [bool(v) for v in self.flagged],
            },
            "band_level": float(self.band_level),
            "band_source": str(self.band_source),
            "score": str(self.score),
            "mean_score": _json_float(self.mean_score),
            "mcb": _json_float(self.mcb),
            "dsc": _json_float(self.dsc),
            "unc": _json_float(self.unc),
            "r_star": None if self.r_star is None else _json_float(self.r_star),
            "mcb_luck": None if self.mcb_luck is None else _json_float(self.mcb_luck),
            "mcb_p": None if self.mcb_p is None else _json_float(self.mcb_p),
            "unit": str(self.unit),
            "weight_reading": str(self.weight_reading),
            "pearson_dispersion": None
            if self.pearson_dispersion is None
            else _json_float(self.pearson_dispersion),
            "outside": None if self.outside is None else int(self.outside),
            "n_rows": int(self.n_rows),
            "n_redraws": int(self.n_redraws),
            "seed": int(self.seed),
            "notes": [str(note) for note in self.notes],
        }


# --------------------------------------------------------------------------- #
# The decomposition
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Decomposition:
    """``mean_score = mcb - dsc + unc`` of one forecast under one score."""

    mean_score: float
    mcb: float
    dsc: float
    unc: float

    @property
    def r_star(self) -> float | None:
        """``(dsc - mcb) / unc``, or ``None`` when the outcomes do not vary."""
        return (self.dsc - self.mcb) / self.unc if self.unc > 0.0 else None


def _mcb(
    x: NDArray[np.float64],
    recalibrated: NDArray[np.float64],
    y: NDArray[np.float64],
    weight: NDArray[np.float64],
    total: float,
    score: BregmanScore,
) -> float:
    """MCB per unit of weight: the weighted mean of the rows' ``L(x, y) - L(rc, y)``."""
    return float(np.dot(weight, score.difference(x, recalibrated, y)) / total)


def corp_decomposition(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    weight: NDArray[np.float64],
    recalibrated: NDArray[np.float64],
    score: BregmanScore,
) -> Decomposition:
    """MCB, DSC and UNC of forecast ``x`` with its isotonic recalibration (Gneiting and Resin
    2023, eqs. 25 to 27), each mean score per unit of ``weight``. MCB and DSC are means of
    per-row score differences, so outcomes far larger than the gaps never cancel them."""
    total = float(np.sum(weight))
    climate = np.full(len(y), float(np.dot(weight, y) / total))

    def mean(values: NDArray[np.float64]) -> float:
        return float(np.dot(weight, values) / total)

    return Decomposition(
        mean_score=mean(score.loss(x, y)),
        mcb=_mcb(x, recalibrated, y, weight, total, score),
        dsc=mean(score.difference(climate, recalibrated, y)),
        unc=mean(score.loss(climate, y)),
    )


# --------------------------------------------------------------------------- #
# The band
# --------------------------------------------------------------------------- #


def _envelope_scale(
    curves: NDArray[np.float64], median: NDArray[np.float64], q: float, *, upper: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pointwise scale and anchor on one side of ``median`` at quantile ``q``.

    Myllymaki et al. (2017, *JRSS B* 79(2), arXiv:1307.0239, Remark 1 and Theorem 4.2) assume
    no pointwise ties, so the tie rule is chosen here. Where the order statistic between
    ``median`` and ``q`` (``method="lower"`` above, ``method="higher"`` below) still ties
    ``median``, the interpolated ``q`` quantile sets a scale no curve produced, so that point
    uses the curves' extreme on that side as its anchor instead.
    """
    if upper:
        edge, extreme = np.quantile(curves, (q, 1.0), axis=0)
        bound = np.quantile(curves, q, axis=0, method="lower")
        anchor = np.where(bound > median, edge, extreme)
        return anchor - median, anchor
    edge, extreme = np.quantile(curves, (q, 0.0), axis=0)
    bound = np.quantile(curves, q, axis=0, method="higher")
    anchor = np.where(bound < median, edge, extreme)
    return median - anchor, anchor


def _envelope_edge(
    curves: NDArray[np.float64],
    median: NDArray[np.float64],
    spread: NDArray[np.float64],
    anchor: NDArray[np.float64],
    ratios: NDArray[np.float64],
    scale: float,
    *,
    upper: bool,
) -> NDArray[np.float64]:
    """Reconstruct one band edge without float64 roundoff flipping ties at ``scale``.

    Uses ``anchor`` directly at ``scale == 1`` (and bounds beyond it for ``scale > 1``), then
    keeps every curve in ``curves`` with ratio ``<= scale`` inside and every curve with ratio
    ``> scale`` strictly outside, preserving the intrinsic graphical interpretation.
    """
    live = spread > 0.0
    if upper:
        if scale == 1.0:
            edge = np.where(live, anchor, median)
        else:
            edge = median + scale * spread
            if scale > 1.0:
                edge = np.maximum(edge, anchor)
        inside = np.max(np.where(ratios <= scale, curves, -np.inf), axis=0)
        outside = np.min(np.where(ratios > scale, curves, np.inf), axis=0)
        edge = np.where(live, np.maximum(edge, inside), median)
        return np.where(
            live & np.isfinite(outside), np.minimum(edge, np.nextafter(outside, -np.inf)), edge
        )
    if scale == 1.0:
        edge = np.where(live, anchor, median)
    else:
        edge = median - scale * spread
        if scale > 1.0:
            edge = np.minimum(edge, anchor)
    inside = np.min(np.where(ratios <= scale, curves, np.inf), axis=0)
    outside = np.max(np.where(ratios > scale, curves, -np.inf), axis=0)
    edge = np.where(live, np.minimum(edge, inside), median)
    return np.where(
        live & np.isfinite(outside), np.maximum(edge, np.nextafter(outside, np.inf)), edge
    )


def directional_envelope(
    sims: NDArray[np.float64], alpha: float, observed: NDArray[np.float64] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """The whole-graph band of replicate curves ``sims`` (replicates by points) for the curve
    ``observed``, ranked among them.

    Myllymaki et al. (2017, *JRSS B* 79(2), arXiv:1307.0239), eqs. 18 and 22: each point is
    scaled by the 2.5% and 97.5% quantiles of its ``s + 1`` curves about their median; a
    curve's statistic is its largest scaled deviation; the scale ``u`` is Barnard's rank of
    the replicates' statistics. The observed curve is one of the ``s + 1`` (their Remark 2),
    so the statistics are exchangeable and a curve of the null leaves the band with chance
    ``floor(alpha (s + 1)) / (s + 1)``: the rank test's level. Scaled by the replicates alone,
    each replicate shapes its own quantiles and the observed curve does not, and the band
    flags more often (9% at 99 replicates).

    Myllymaki et al. (2017, Remark 1 and Theorem 4.2) assume no pointwise ties, so a tie rule
    is chosen here (shared with :func:`superglm.evaluation.threshold._upper_envelope`): where
    the order statistic on the median side of a scaling quantile (``method="lower"`` for
    97.5%, ``method="higher"`` for 2.5%) still ties the median, the interpolated quantile sits
    between tied values and would set a scale no curve produced, so that direction uses the
    curves' largest deviation instead. Every statistic is then finite and a curve lies outside
    the band exactly when its statistic exceeds ``u`` (their intrinsic graphical
    interpretation). A point no curve moves from in a direction has the median as that edge.
    Without ``observed`` the band is the replicates' own.
    """
    from superglm.stats.bands import monte_carlo_level

    curves = sims if observed is None else np.vstack([sims, np.asarray(observed)[None, :]])
    lo_q, mid_q, hi_q = _ENVELOPE_QUANTILES
    median = np.quantile(curves, mid_q, axis=0)
    below, lo_anchor = _envelope_scale(curves, median, lo_q, upper=False)
    above, hi_anchor = _envelope_scale(curves, median, hi_q, upper=True)
    excess = curves - median
    with np.errstate(divide="ignore", invalid="ignore"):
        rise = np.where(above > 0.0, excess / above, 0.0)
        fall = np.where(below > 0.0, -excess / below, 0.0)
    n_sims = len(sims)
    statistic = np.max(np.maximum(rise[:n_sims], fall[:n_sims]), axis=1)
    scale = float(monte_carlo_level(statistic, alpha=alpha, larger_is_extreme=True))
    lower = _envelope_edge(curves, median, below, lo_anchor, fall, scale, upper=False)
    upper = _envelope_edge(curves, median, above, hi_anchor, rise, scale, upper=True)
    return lower, upper, scale


class _Steps:
    """The observed staircase on the tie groups, and the group each step is read at."""

    def __init__(self, pooled: PooledIsotonic, fit: PooledFit) -> None:
        starts = fit.block_starts
        ends = np.append(starts[1:], len(fit.groups))
        self.starts, self.ends = starts, ends
        cumulative = np.cumsum(pooled.group_weight)
        before = np.concatenate(([0.0], cumulative))[starts]
        half = before + 0.5 * np.add.reduceat(pooled.group_weight, starts)
        # each step is read at its weighted median group
        self.representative = np.minimum(np.searchsorted(cumulative, half), ends - 1)


#: Where the centred sums' error bound is within this share of their MCB, that MCB stands for the
#: luck line: a millionth, three orders below the three significant figures any view prints.
#: Ranks are decided by the bounds themselves (``_redraw_statistics``), never by this share.
_CENTRED_RTOL = 1e-6
#: Roundings allowed to each loss and slope gap the centred sums read. A slope gap's log of a
#: ratio below 1/2 errs by at most ``u (|log a| + |log b|) / log 2``, under 2,048 ``u`` across
#: float64's range; the other pieces err by a few ``u``.
_TERM_ROUNDINGS = 2048
_U = 2.0**-53


def _redraw_statistics(
    pooled: PooledIsotonic,
    steps: _Steps,
    x: NDArray[np.float64],
    weight: NDArray[np.float64],
    score: BregmanScore,
    observed: NDArray[np.float64],
    redraws: Callable[[], NDArray[np.float64]],
    count: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Each redraw's staircase at the steps and its MCB, the observed MCB they are ranked by, and
    the largest outcome of any row, observed or redrawn.

    A filtered evaluation (Shewchuk 1997): each MCB is read from the centred group totals with a
    forward error bound, and again from the per-row differences :func:`corp_decomposition` reads
    where that bound cannot decide a redraw's rank against the observed MCB or exceeds
    ``_CENTRED_RTOL`` of its value; the observed MCB too once any redraw comes that close. A
    redraw equal to the observations therefore ties with them exactly.
    """
    # Per row L(x, y) - L(rc, y) = phi(rc) - phi(x) - phi'(x)(y - x) + phi'(rc)(y - rc), so
    # MCB sum W = sum_steps [W phi(rc) + phi'(rc) R] - sum_groups [W phi(x) + phi'(x)(T - W x)],
    # T = sum w y per group and R a step's sum (T - W rc), with the generator centred at the
    # weighted mean prediction c: phi_c(t) = L(c, t), phi_c'(t) = phi'(t) - phi'(c). Its forward
    # error is at most gamma_m M / sum W (Higham 2002, section 3.1): M sums the terms' magnitudes
    # with sum w |y| in place of each T, and m is twice the rows plus _TERM_ROUNDINGS.
    from superglm._blas_threads import pooled_blas_threads
    from superglm._parallel import fit_pool

    total = float(np.sum(weight))
    group_weight, x_groups = pooled.group_weight, pooled.levels
    rounds = 2 * len(x) + _TERM_ROUNDINGS
    gamma = rounds * _U / (1.0 - rounds * _U)

    # The redraws are many short pooled sections (a law's quantile each), which share one crew
    # of threads. The sums run with BLAS at one thread, whose own threads would only contend
    # with that crew, so every outcome's sums are formed alike at any thread setting. A caller's
    # sampler keeps its own BLAS.
    with pooled_blas_threads():
        centre = float(np.dot(group_weight, x_groups)) / total
        generator = score.loss(centre, x_groups)
        generator_total = float(np.dot(group_weight, generator))
        slope = score.slope_gap(centre, x_groups)
        fixed_size = float(np.dot(group_weight, np.abs(generator)))
        slope_size, located = np.abs(slope), group_weight * np.abs(x_groups)

    def centred(outcome: NDArray[np.float64]) -> tuple[PooledFit, float, float]:
        """The MCB from the centred totals, and its error bound."""
        with pooled_blas_threads():
            totals = pooled.group_totals(outcome)
            fit = pooled.fit_totals(totals)
            heights = fit.block_values
            unexplained = np.add.reduceat(totals - group_weight * fit.groups, fit.block_starts)
            step_loss = score.loss(centre, heights)
            with np.errstate(invalid="ignore", over="ignore"):
                # a step of height 0 has phi_c' = -inf there and nothing unexplained
                step_slope = score.slope_gap(centre, heights)
                rounding = np.where(unexplained == 0.0, 0.0, step_slope * unexplained)
            recalibrated = float(np.dot(fit.block_weight, step_loss))
            recalibrated += float(np.sum(rounding))
            residual = totals - group_weight * x_groups
            mcb = (recalibrated - generator_total - float(np.dot(slope, residual))) / total
            # sum w |y|: the totals themselves where no outcome is negative
            spread = totals if outcome.min() >= 0.0 else pooled.group_totals(np.abs(outcome))
            step_spread = np.add.reduceat(spread, fit.block_starts) + fit.block_weight * np.abs(
                heights
            )
            with np.errstate(invalid="ignore", over="ignore"):
                moved = np.where(step_spread == 0.0, 0.0, np.abs(step_slope) * step_spread)
                size = (
                    float(np.dot(fit.block_weight, np.abs(step_loss)))
                    + float(np.sum(moved))
                    + fixed_size
                    + float(np.dot(slope_size, spread + located))
                )
        return fit, mcb, gamma * size / total

    def per_row(outcome: NDArray[np.float64], fit: PooledFit) -> float:
        with pooled_blas_threads():
            return _mcb(x, pooled.rows(fit), outcome, weight, total, score)

    def loose(mcb: float, bound: float) -> bool:
        return not bound <= _CENTRED_RTOL * abs(mcb)

    with fit_pool():
        observed_fit, observed_mcb, observed_bound = centred(observed)
        observed_per_row = loose(observed_mcb, observed_bound)
        sims = np.empty((count, len(steps.starts)), dtype=np.float64)
        null_mcb = np.empty(count, dtype=np.float64)
        largest = float(np.max(observed))
        for index in range(count):
            outcome = redraws()
            largest = max(largest, float(np.max(outcome)))
            fit, mcb, bound = centred(outcome)
            sims[index] = fit.groups[steps.representative]
            near = not abs(mcb - observed_mcb) > bound + observed_bound
            if near or loose(mcb, bound):
                mcb = per_row(outcome, fit)
            observed_per_row |= near
            null_mcb[index] = mcb
        if observed_per_row:
            observed_mcb = per_row(observed, observed_fit)
        return sims, null_mcb, observed_mcb, largest


# --------------------------------------------------------------------------- #
# The public function
# --------------------------------------------------------------------------- #


def mean_reliability(
    model: Any,
    X: Any = None,
    y: Any = None,
    *,
    sample_weight: Any = None,
    exposure: Any = None,
    offset: Any = None,
    offsets: Mapping[str, Any] | None = None,
    censored: Any = None,
    sampler: Callable[[np.random.Generator], Any] | None = None,
    score: str | float | None = None,
    replicates: Any = None,
    band_source: Literal["holdout_predictive", "supplied"] = "supplied",
    n_redraws: int = _DEFAULT_REDRAWS,
    alpha: float = 0.05,
    seed: int = 42,
) -> MeanReliability:
    """Return the CORP mean reliability diagram of a model's predicted mean.

    The staircase is the exposure-weighted isotonic regression of the outcome on the
    prediction, ties pooled: each step is a block of rows whose weighted mean outcome is its
    height. A calibrated forecast lies on the diagonal. The band is where a model whose
    distribution is right keeps the whole staircase, 19 times in 20. The mean score splits as
    ``mcb - dsc + unc``: a rescale removes miscalibration (MCB); only better inputs raise
    discrimination (DSC). A calibrated forecast is not necessarily a good one: compare models
    with :func:`superglm.compare`.

    Parameters
    ----------
    model : SuperGLM, SuperLSS, Splice, Forecast or array-like
        A fitted model, a :class:`~superglm.Forecast`, or an array of predicted
        means (pass ``X=None``).
    X : DataFrame, optional
        The rows to predict; not used with a Forecast or an array.
    y : array-like, optional
        The observed outcomes on the model's response scale; not used with a Forecast.
    sample_weight : array-like, optional
        Read under the model's weight semantics. The default exposure is this weight.
    exposure : array-like, optional
        Each row's exposure, for a count model fitted with ``offset=log(e)``: outcomes and
        predictions are read per unit of it and it joins the weight. An offset is never read
        as exposure.
    offset, offsets : optional
        A SuperGLM's prediction offset, or a SuperLSS's or Splice's prediction offsets.
    censored : array-like, optional
        A SuperLSS's censoring flags; any censored row is refused. Without them, a SuperLSS
        fitted with truncated or censored rows warns that every row is read as complete.
    sampler : callable, optional
        With an array of means: ``sampler(rng)`` draws one outcome per row from the law the
        predictions claim, for the band.
    score : str or float, optional
        ``"squared_error"``, ``"poisson"``, ``"gamma"`` or a Tweedie power from 1 to 2. The
        default follows the family: Poisson deviance for counts, Gamma deviance for positive
        amounts, Tweedie 1.5 for amounts that can be zero, the Tweedie deviance at the
        model's power, otherwise squared error. The
        staircase is the same under every score; the three numbers are not.
    replicates : array-like of shape (n_redraws, n_rows), optional
        Redrawn outcomes on ``y``'s scale to build the band from instead of the model's law,
        such as the editor's holdout predictive replicates.
    band_source : {"supplied", "holdout_predictive"}, default "supplied"
        What ``replicates`` are, for the payload.
    n_redraws : int, default 199
        Redraws from the model's law behind the band and the luck line.
    alpha : float, default 0.05
        One minus the band's level.
    seed : int, default 42
        Seeds the redraws.

    Returns
    -------
    MeanReliability
        The staircase, band, flags and score parts. Without a law or replicates the band,
        flags and luck line are ``None`` and ``notes`` says why.

    Raises
    ------
    ValueError
        When a row has no finite predicted mean, a row is censored, or the score is not
        defined on these rows. Each message says which rows and what to do.

    Examples
    --------
    >>> import numpy as np
    >>> import superglm as sg
    >>> rng = np.random.default_rng(1)
    >>> mean = rng.gamma(2.0, 0.05, 2000)
    >>> claims = rng.poisson(mean).astype(float)
    >>> chart = sg.mean_reliability(
    ...     mean, None, claims, score="poisson",
    ...     sampler=lambda r: r.poisson(mean).astype(float), n_redraws=99,
    ... )
    >>> abs(chart.mean_score - (chart.mcb - chart.dsc + chart.unc)) < 1e-12
    True
    """
    _warn_unread_bounds(model, "mean_reliability", censored, stacklevel=2)
    forecast = _read_forecast(
        model,
        X,
        y,
        sample_weight=sample_weight,
        exposure=exposure,
        offset=offset,
        offsets=offsets,
        censored=censored,
        sampler=sampler,
    )
    chosen = forecast.default_score if score is None else bregman_score(score)
    return _reliability(
        forecast,
        chosen,
        replicates=replicates,
        band_source=band_source,
        n_redraws=int(n_redraws),
        alpha=float(alpha),
        seed=int(seed),
    )


def _supplied_rows(forecast: Forecast, replicates: Any) -> NDArray[np.float64]:
    """Supplied redraws of the input rows, as the forecast reads its outcomes."""
    values = np.asarray(replicates, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != forecast.n_input:
        raise ValueError(
            f"replicates must hold one redrawn outcome per input row ({forecast.n_input}) in each "
            "of its rows"
        )
    kept = values[:, forecast.positions]
    if not np.all(np.isfinite(kept)):
        raise ValueError("every replicate outcome must be finite")
    return kept if forecast.exposure is None else kept / forecast.exposure


def _reliability(
    forecast: Forecast,
    score: BregmanScore,
    *,
    replicates: Any,
    band_source: str,
    n_redraws: int,
    alpha: float,
    seed: int,
) -> MeanReliability:
    x, outcome, weight = forecast.mean, forecast.response, forecast.weight
    undefined = score.undefined(x, outcome)
    if undefined is not None:
        raise ValueError(undefined)
    pooled = PooledIsotonic(x, weight)
    fit = pooled.fit(outcome)
    steps = _Steps(pooled, fit)
    parts = corp_decomposition(x, outcome, weight, pooled.rows(fit), score)

    group_mass = np.add.reduceat(forecast.mass[pooled.order], pooled.starts)
    group_actual = pooled.group_totals(outcome)
    group_expected = pooled.group_weight * pooled.levels
    heights = fit.block_values
    notes: list[str] = []

    sims = null_mcb = observed_mcb = None
    largest = np.inf
    source: str = "none"
    count = 0
    if replicates is not None:
        if band_source not in ("supplied", "holdout_predictive"):
            raise ValueError("band_source must be 'supplied' or 'holdout_predictive'")
        drawn = _supplied_rows(forecast, replicates)
        count = len(drawn)
        rows_iter = iter(drawn)
        sims, null_mcb, observed_mcb, largest = _redraw_statistics(
            pooled,
            steps,
            x,
            weight,
            score,
            outcome,
            lambda: next(rows_iter),
            count,
        )
        source = band_source
    elif forecast.sampler is not None:
        if n_redraws < 1:
            raise ValueError("n_redraws must be at least 1")
        rng = np.random.default_rng(seed)
        draw = forecast.sampler
        count = n_redraws
        sims, null_mcb, observed_mcb, largest = _redraw_statistics(
            pooled,
            steps,
            x,
            weight,
            score,
            outcome,
            lambda: draw(rng),
            count,
        )
        source = forecast.sampler_source
    elif forecast.sampler_note is not None:
        notes.append(f"the staircase has no band and MCB no luck line: {forecast.sampler_note}")
    else:
        notes.append(
            "no law to redraw outcomes from, so the staircase has no band and MCB no luck line; "
            "pass sampler= or replicates="
        )

    lower = upper = flagged = None
    outside = luck = p_value = None
    if sims is not None and null_mcb is not None and observed_mcb is not None:
        from superglm.stats.bands import monte_carlo_level

        lower, upper, _ = directional_envelope(sims, alpha, heights)
        flagged = (heights < lower) | (heights > upper)
        if np.all(outcome >= 0.0):
            lower = np.maximum(lower, 0.0)
        # No average passes the largest outcome, observed or redrawn: 1 for an event.
        upper = np.minimum(upper, largest)
        outside = int(np.count_nonzero(flagged))
        luck = monte_carlo_level(null_mcb, alpha=alpha, larger_is_extreme=True)
        # ranked against the observed MCB formed as each redraw's is, so a tie is exact
        p_value = float((1 + np.count_nonzero(null_mcb >= observed_mcb)) / (count + 1))

    pearson = None
    if score.power == 0.0 or np.all(x > 0.0):
        denom = (
            float(np.sum(weight if forecast.exposure is None else weight / forecast.exposure))
            if forecast.weight_reading == "case"
            else float(np.sum(forecast.mass))
        )
        pearson = float(np.dot(weight, (outcome - x) ** 2 / score.variance(x)) / denom)

    return MeanReliability(
        x_lo=pooled.levels[steps.starts],
        x_hi=pooled.levels[steps.ends - 1],
        recalibrated=heights,
        weight=fit.block_weight,
        rows=np.add.reduceat(group_mass, steps.starts),
        actual=np.add.reduceat(group_actual, steps.starts),
        expected=np.add.reduceat(group_expected, steps.starts),
        zero=heights == 0.0,
        lower=lower,
        upper=upper,
        flagged=flagged,
        band_level=1.0 - alpha,
        band_source=source,  # type: ignore[arg-type]
        score=score.name,
        mean_score=parts.mean_score,
        mcb=parts.mcb,
        dsc=parts.dsc,
        unc=parts.unc,
        r_star=parts.r_star,
        mcb_luck=luck,
        mcb_p=p_value,
        unit=forecast.unit,
        weight_reading=forecast.weight_reading,
        pearson_dispersion=pearson,
        outside=outside,
        n_rows=forecast.n_rows,
        n_redraws=count,
        seed=seed,
        notes=tuple(notes),
    )


__all__ = [
    "Decomposition",
    "MeanReliability",
    "corp_decomposition",
    "directional_envelope",
    "mean_reliability",
]
