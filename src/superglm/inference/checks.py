"""Checks of a fitted SuperGLM's predicted distribution, as data.

Each builder reads one model on one set of rows and returns a frozen payload
with ``to_json()``; nothing is held between calls. They do not import
matplotlib: :meth:`superglm.SuperGLM.plot_diagnostics` draws its
Q-Q and calibration panels from :func:`~superglm.qq_envelope` and the actual over
expected table, and an editor draws from ``to_json()`` alone.

``glm_residual_rows``
    The randomised quantile residuals of Dunn and Smyth (1996, *JCGS* 5(3),
    236-244): each response through its fitted distribution function, a
    discrete one at a uniform point of its jump ``[F(y - 1), F(y)]``, then
    through the standard normal quantile. Under the model with known
    parameters they are iid ``N(0, 1)`` and ``pit = Phi(quantile)`` is iid
    uniform; for counts Feng, Li and Sadeghpour (2020, *BMC Med. Res. Methodol.*
    20:175) find their type I error low and their power good against
    non-linearity, overdispersion and zero inflation. Integer frequency weights
    are read as that many literal rows.
``qq_check``
    The sorted residuals against the equal local levels band (Aldor-Noiman et
    al. 2013; Weine, McPeek and Abney 2023), which holds for every order
    statistic at once (:func:`superglm.equal_local_levels_band`).
``qq_envelope``
    The simulated pointwise envelope the figure draws: responses redrawn from
    the fitted law, each set's sorted residuals, and their 2.5%, 50% and 97.5%
    points at Blom's (1958) plotting positions. It is pointwise only.
``pit_check``
    The histogram of ``pit`` (Gneiting, Balabdaoui and Raftery 2007, *JRSS B*
    69(2); Czado, Gneiting and Held 2009, *Biometrics* 65(4), for counts), each
    bin's count against its binomial law, Bonferroni over bins
    (:func:`superglm.bonferroni_binomial_band`). Bonferroni is valid and
    conservative whatever the dependence between bins; the simultaneous ECDF
    band of Sailynoja, Burkner and Vehtari (2022, *Stat. Comput.* 32:32) is
    sharper and is not built here.
``residual_bins``
    The mean residual in groups of one column: the binned residual plot of
    Gelman and Hill (2007, *Data Analysis Using Regression and
    Multilevel/Hierarchical Models*, pp. 97-98), whose bounds are two standard
    errors from each bin's own SD. Here the residuals are iid ``N(0, 1)`` under
    the model, so a group's weighted mean ``sum w r / sum w`` has the exact
    standard error ``sqrt(sum w^2) / sum w`` and needs no estimated SD; the
    bound is Bonferroni over groups.
``actual_expected_table``
    Actual over expected, ``sum w y / sum w mu_hat``, in groups. A Poisson
    model's interval is Garwood's exact one on ``A = sum w y`` where ``A`` is a
    Poisson count (:func:`superglm.garwood_interval`; Garwood 1936,
    *Biometrika* 28), divided by the expected count as for a standardised ratio
    (Ulm 1990, *Am. J. Epidemiol.* 131(2)). Every other total's is ``ratio -/+ z
    sd / |E|`` with ``sd^2 = sum w phi V(mu)``, the model's variance of the
    total: exact for a Gaussian model, and a normal approximation otherwise,
    which the payload says (the negative binomial's ``V`` is ``mu + mu^2 /
    theta``, which is why it does not take the Poisson interval). Both are
    Bonferroni over groups and treat ``E`` as known, as the standardised-ratio
    literature does. For event counts among trials (a binomial model's totals,
    or rows exceeding an amount under ``above=``), groups whose event-count
    variance ``sum p (1 - p)`` is below 30 use Clopper and Pearson's (1934,
    *Biometrika* 26(4), 404-413) exact binomial limits at the group's trial
    count and mean probability, and the normal interval elsewhere. Independent
    trials with unequal probabilities have no heavier tails than a binomial
    with their mean probability (Hoeffding 1956, *Ann. Math. Statist.* 27(3),
    713-721: ``P(S >= k)`` is at most the binomial's for ``k >= sum p + 1``,
    and ``P(S <= k)`` for ``k <= sum p - 1``), so the familywise level is at
    most about as stated.

**Levels.** Each check flags when any point or group leaves its band, and
holds that chance to ``alpha`` for the whole check. By default the band has its
known-parameter level: the equal local levels band's, or Bonferroni's
``alpha / cells``. With parameters fitted to the same rows the fit absorbs part
of the noise and these levels are conservative (Durbin 1973). On rows held out
from the fit the fit's own noise is shared by every row, and they flag a correct
model too often, by an amount set by the ratio of held-out to fitted rows (West
1996). There a check takes ``replicates``, :func:`~superglm.glm_null_replicates`, and its
level is Barnard's Monte Carlo level of its replicates' statistic
(:func:`superglm.monte_carlo_level`): the holdout predictive check of
Moran, Blei and Ranganath (2024, *JRSS B*), the single split predictive check
of Li and Huggins (2024). Each check's statistic is the least level at which some
point or group leaves the band, so the check flags exactly when it is below
``local_level``, and a replicate is scored by the same rule; the PIT, residual
and actual over expected payloads send it as ``statistic`` (its natural log in
``log_statistic``). A check may also be
given its ``local_level``: one band held over several tables at once takes
Barnard's level of the least of their replicate statistics
(``replicate_log_statistics``), or ``alpha`` over all their cells without
replicates. Each payload's ``level_source`` says which: ``"known"``,
``"simulated"`` or ``"given"``, and its ``replicates`` what the replicates drew
(``GLMNullReplicates.disclosure()``), or ``None``. Observed and simulated
rows are scored by one transform and their statistics compared with the
level in one representation, so a statistic tied with Barnard's level never
flags.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.spatial
from numpy.typing import ArrayLike, NDArray
from scipy import special

from superglm._count_lattice import row_trials
from superglm._quantile_tails import residual_tails
from superglm._utils import occurrence_rows, score_bins
from superglm._weight_units import dispersion_standard_deviation, likelihood_scale, solved_size
from superglm.features.missing import blanks_last
from superglm.links import _is_shifted_log_link
from superglm.offset_input import offset_frame
from superglm.solvers.dispersion import (
    CASE_WEIGHTS,
    FREQUENCY_WEIGHTS,
    PRIOR_WEIGHTS,
    model_weight_semantics,
)
from superglm.stats._check_scores import QQ_DISPLAY_POINTS
from superglm.stats._check_scores import QQ_ENDS as _QQ_ENDS
from superglm.stats._check_scores import shown_order_statistics as _shown
from superglm.stats.bands import (
    _LOG_BELOW,
    _beta_tail_levels,
    _binomial_cell_levels,
    _frozen,
    _log_band_lower,
    _log_beta_tail_levels,
    _log_chi2_tails,
    _monte_carlo_order_statistic_level,
    _stored_median,
    band_at_level,
    bonferroni_binomial_band,
    equal_local_levels_band,
    monte_carlo_level,
)
from superglm.stats.intervals import garwood_interval

if TYPE_CHECKING:
    from superglm.model import SuperGLM

#: Rows above which the envelope reads a stratified sample of ``_ENVELOPE_CAP`` rows.
_VERY_LARGE_N = 100_000
#: Order statistics the envelope reads: all of them up to this many, else this many evenly.
_QQ_GRID = 1000
_ENVELOPE_CAP = 50_000
_ENVELOPE_SIM_CAP = 50
#: Literal occurrences a frequency-weighted set expands to, else a sample of this many.
_FREQUENCY_EXPANSION_CAP = 100_000
#: Groups of the residuals against the predicted mean.
FITTED_BINS = 30
#: The label of a group whose value is missing.
_MISSING = "(missing)"
_LOG_TWO = math.log(2.0)
_LOG_DEEP = math.log(_LOG_BELOW)
_EPS = float(np.finfo(np.float64).eps)
_U = _EPS / 2.0
_SQRT_U = math.sqrt(_U)
#: Lanczos steps one run of a structured covariance's draw takes at most, the change of the
#: draw, relative to its start in the inverse metric, at which a run stops, and the draws one
#: block carries.
_LANCZOS_STEPS = 500
_LANCZOS_TOLERANCE = 1e-10
_LANCZOS_BLOCK = 16
#: Restarts a structured draw takes at most, each below the scale of the directions it locked.
_LANCZOS_RESTARTS = 8


# ── JSON ──────────────────────────────────────────────────────────


def _json(value: Any) -> Any:
    """``value`` as lists, numbers, strings and ``None``; a non-finite number is ``None``."""
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _readonly(values: ArrayLike, dtype: Any = np.float64) -> NDArray:
    array = np.array(values, dtype=dtype)
    array.setflags(write=False)
    return array


# ── Weights, simulation and the rows a check reads ────────────────


def _validate_diagnostic_weights(
    family,
    sample_weight,
    n_rows: int,
    *,
    weight_semantics: str,
) -> NDArray:
    """Normalize diagnostic weights under the declared weight contract.

    Strict positivity is a Tweedie density requirement: only the prior
    contract puts ``log w`` inside the compound-Poisson normalizer. A
    replication weight of zero is a row that appears no times, as in fitting.
    """
    from superglm.distributions import prior_weights_in_normalizer

    if n_rows == 0:
        raise ValueError("y and sample_weight must be non-empty")
    if sample_weight is None:
        return np.ones(n_rows, dtype=np.float64)

    message = f"sample_weight must be a numeric one-dimensional array of length {n_rows}"
    try:
        raw = np.asarray(sample_weight)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if (
        raw.ndim != 1
        or len(raw) != n_rows
        or np.iscomplexobj(raw)
        or getattr(raw.dtype, "kind", None) in {"M", "m"}
    ):
        raise ValueError(message)
    try:
        weights = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.all(np.isfinite(weights)):
        raise ValueError("sample_weight must contain only finite values")
    if prior_weights_in_normalizer(family) and weight_semantics == PRIOR_WEIGHTS:
        if np.any(weights <= 0.0):
            raise ValueError("Tweedie sample_weight must be strictly positive")
    else:
        if np.any(weights < 0.0):
            raise ValueError("sample_weight must be nonnegative")
        if not np.any(weights > 0.0):
            raise ValueError("sample_weight must contain at least one positive value")
    return weights


def _simulate_response(
    family,
    mu,
    phi,
    sample_weight,
    rng,
    *,
    weight_semantics: str,
    row_scale: NDArray | None = None,
) -> NDArray | None:
    """Simulate one response vector from the fitted model, or None for an unsupported family.

    A replication weight does not alter a row's distribution, so the frequency contract
    simulates at ``w = 1``; a prior weight stays in the draw. Draws come from exactly the
    marginals ``_quantile_residuals`` inverts (Gaussian ``phi / w`` variance, Gamma ``w / phi``
    shape, the ``w``-scaled Poisson and negative binomial lattice, binomial ``w`` trials), or a
    correct fit falls outside its own envelope; a continuous row with no spread is the point
    mass at its mean. ``row_scale`` is each row's ``phi / w`` (``phi``
    under replication) where the caller formed it in the fit's weight unit, because ``phi``
    itself underflows there.
    """
    from superglm.distributions import (
        Binomial,
        Gamma,
        Gaussian,
        NegativeBinomial,
        Poisson,
        Tweedie,
    )

    prior = weight_semantics == PRIOR_WEIGHTS
    weights = np.asarray(sample_weight, dtype=np.float64)

    if isinstance(family, Poisson):
        from superglm._tweedie import _POISSON_LAM_MAX

        # w Y ~ Poisson(w mu): draw on the scaled lattice and return the rate.
        lam = weights * mu if prior else np.asarray(mu, dtype=np.float64)
        exact = lam <= _POISSON_LAM_MAX
        if bool(np.all(exact)):
            drawn = np.asarray(rng.poisson(lam=lam), dtype=np.float64)
        else:
            drawn = np.empty_like(lam, dtype=np.float64)
            if bool(np.any(exact)):
                drawn[exact] = np.asarray(rng.poisson(lam=lam[exact]), dtype=np.float64)
            lam_big = lam[~exact]
            drawn[~exact] = np.maximum(
                0.0, np.rint(rng.normal(loc=lam_big, scale=np.sqrt(lam_big)))
            )
        return drawn / weights if prior else drawn

    if isinstance(family, Gaussian):
        variance = row_scale if row_scale is not None else phi / weights if prior else phi
        # A row with no spread draws ``mu + 0 z``: the point mass at its mean.
        return rng.normal(loc=mu, scale=np.sqrt(variance))

    if isinstance(family, Gamma):
        mu = np.asarray(mu, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            spread = row_scale if row_scale is not None else phi / (weights if prior else 1.0)
        spread = np.broadcast_to(spread, mu.shape)
        live = spread > 0
        if not live.all():
            # A row with no spread (dispersion 0: the fit is exact) is the point mass at its mean.
            drawn = mu.copy()
            drawn[live] = rng.gamma(shape=1.0 / spread[live], scale=mu[live] * spread[live])
            return drawn
        if row_scale is not None:
            return rng.gamma(shape=1.0 / row_scale, scale=mu * row_scale)
        shape = (weights if prior else 1.0) / phi
        scale = mu * phi / (weights if prior else 1.0)
        return rng.gamma(shape=shape, scale=scale)

    if isinstance(family, NegativeBinomial):
        from superglm._tweedie import _POISSON_LAM_MAX

        theta = float(family.theta)
        mu_arr = np.asarray(mu, dtype=np.float64)
        w_eff = weights if prior else np.ones_like(mu_arr, dtype=np.float64)
        # Exact NB2(w mu, w theta) hierarchical Gamma-Poisson law:
        # Lambda ~ Gamma(shape=w theta, scale=mu / theta), Y | Lambda ~ Poisson(Lambda).
        # Avoids scipy nbinom.rvs int64 wraparound on skewed tails and p -> 1 collapse.
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            shape = w_eff * theta
            scale = mu_arr / theta
            gamma_mean = w_eff * mu_arr
            gamma_std = mu_arr * np.sqrt(w_eff / theta)
        use_normal_gamma = (shape > 1e12) | ~np.isfinite(shape) | (scale == 0.0)
        if bool(np.any(use_normal_gamma)):
            gamma_lam = np.empty_like(mu_arr, dtype=np.float64)
            if bool(np.any(~use_normal_gamma)):
                gamma_lam[~use_normal_gamma] = np.asarray(
                    rng.gamma(shape=shape[~use_normal_gamma], scale=scale[~use_normal_gamma]),
                    dtype=np.float64,
                )
            gamma_lam[use_normal_gamma] = np.maximum(
                0.0,
                rng.normal(loc=gamma_mean[use_normal_gamma], scale=gamma_std[use_normal_gamma]),
            )
        else:
            gamma_lam = np.asarray(rng.gamma(shape=shape, scale=scale), dtype=np.float64)
            gamma_lam = np.broadcast_to(gamma_lam, mu_arr.shape).copy()
        pois_ok = np.isfinite(gamma_lam) & (gamma_lam <= _POISSON_LAM_MAX)
        if bool(np.all(pois_ok)):
            draws = np.asarray(rng.poisson(lam=gamma_lam), dtype=np.float64)
        else:
            draws = np.empty_like(mu_arr, dtype=np.float64)
            if bool(np.any(pois_ok)):
                draws[pois_ok] = np.asarray(rng.poisson(lam=gamma_lam[pois_ok]), dtype=np.float64)
            lam_big = gamma_lam[~pois_ok]
            draws[~pois_ok] = np.maximum(
                0.0, np.rint(rng.normal(loc=lam_big, scale=np.sqrt(lam_big)))
            )
        return draws / weights if prior else draws

    if isinstance(family, Tweedie):
        from superglm._tweedie import _POISSON_LAM_MAX, generate_tweedie_cpg

        mu = np.asarray(mu, dtype=np.float64)
        if row_scale is not None:
            row_phi = np.asarray(row_scale, dtype=np.float64)
        else:
            row_phi = phi / weights if prior else np.full_like(weights, phi)
        live = row_phi > 0
        if not live.all():
            # A row with no spread is the point mass at its mean, as for the gamma.
            drawn = mu.copy()
        else:
            drawn = np.empty_like(mu, dtype=np.float64)
        if live.any():
            mu_live = mu[live]
            phi_live = row_phi[live]
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                rate = np.power(mu_live, 2.0 - family.p) / ((2.0 - family.p) * phi_live)
                scale = phi_live * (family.p - 1.0) * np.power(mu_live, family.p - 1.0)
            cpg = (
                np.isfinite(rate)
                & (rate > 0.0)
                & (rate <= 0.95 * _POISSON_LAM_MAX)
                & np.isfinite(scale)
                & (scale > 0.0)
            )
            live_drawn = np.empty_like(mu_live, dtype=np.float64)
            if cpg.any():
                live_drawn[cpg] = generate_tweedie_cpg(
                    int(np.count_nonzero(cpg)), mu_live[cpg], phi_live[cpg], family.p, rng=rng
                )
            if (~cpg).any():
                # Past int64 compound-Poisson count limits (> 1e18 events), the CLT
                # normal limit matches the Tweedie marginal to > 9 digits.
                mu_clt = mu_live[~cpg]
                std_clt = np.sqrt(np.maximum(phi_live[~cpg] * np.power(mu_clt, family.p), 0.0))
                live_drawn[~cpg] = np.maximum(rng.normal(loc=mu_clt, scale=std_clt), 0.0)
            drawn[live] = live_drawn
        return drawn

    if isinstance(family, Binomial):
        # Draw success proportions over the trial counts used by _quantile_residuals.
        trials = row_trials(weights, weight_semantics)
        return rng.binomial(n=trials.astype(np.int64), p=mu) / trials

    return None


def _row_scale(density_scale, weights: NDArray, *, prior: bool) -> NDArray | None:
    """Each row's ``phi / w`` (``phi`` unweighted) formed in a lifted weight unit, else ``None``."""
    if density_scale.solver_phi is None:
        return None
    root = dispersion_standard_deviation(weights if prior else np.ones_like(weights), density_scale)
    return root * root


def _stream_seed(stream: np.random.SeedSequence) -> int:
    """Return an integer seed for ``stream``, for APIs that take an integer ``seed``."""
    return int(stream.generate_state(1, np.uint64)[0])


class _DiagnosticRows(NamedTuple):
    """The rows a check reads, and ``index``, the input row each one is."""

    y: NDArray
    mu: NDArray
    eta: NDArray
    weights: NDArray
    quantile: NDArray
    index: NDArray[np.intp]


def _diagnostic_rows(
    model,
    y,
    mu,
    eta,
    weights,
    qresid,
    seed,
    rng,
    *,
    weight_semantics: str,
    raw_eta: NDArray | None = None,
) -> _DiagnosticRows:
    """Return row-level arrays honoring frequency-weight replication.

    The frequency contract, not the family, decides whether rows expand. Under
    the prior contract the weight lives in each row's marginal, which the
    quantile residual already carries, so there is nothing to expand. Expanded
    rows are scored by ``_quantile_transform`` at ``raw_eta``, the unclipped
    predictor, as the duplicated rows would be.
    """
    n = len(y)
    if np.all(weights == 1.0):
        return _DiagnosticRows(y, mu, eta, weights, qresid, np.arange(n, dtype=np.intp))

    positive = weights > 0.0
    if weight_semantics != FREQUENCY_WEIGHTS:
        # A zero weight is an unobserved row; it leaves the plot as it
        # leaves the likelihood.
        if np.all(positive):
            return _DiagnosticRows(y, mu, eta, weights, qresid, np.arange(n, dtype=np.intp))
        kept = np.flatnonzero(positive)
        return _DiagnosticRows(y[kept], mu[kept], eta[kept], weights[kept], qresid[kept], kept)

    rounded = np.rint(weights)
    if not np.array_equal(weights, rounded):
        # Fractional replication weights have no literal row array. Keep their
        # weighted calibration representation while dropping zero-mass rows.
        kept = np.flatnonzero(positive)
        return _DiagnosticRows(y[kept], mu[kept], eta[kept], weights[kept], qresid[kept], kept)

    row_idx = occurrence_rows(rounded, _FREQUENCY_EXPANSION_CAP, rng)
    row_y = y[row_idx]
    row_mu = mu[row_idx]
    row_weights = np.ones(len(row_idx), dtype=np.float64)
    row_qresid = _quantile_transform(
        model, row_y, row_mu, row_weights, seed, None if raw_eta is None else raw_eta[row_idx]
    )
    return _DiagnosticRows(row_y, row_mu, eta[row_idx], row_weights, row_qresid, row_idx)


def _quantile_transform(model, y, mu, weights, seed: int, raw_eta: NDArray | None) -> NDArray:
    """The quantile residuals of responses ``y`` at the fitted means ``mu``, drawn at ``seed``.

    ``mu`` are the means a score's sums read and ``raw_eta`` the unclipped predictor they came
    from: a binomial row past the working clip is read from the likelihood at ``raw_eta``
    (``base.held_score_rows``), as ``ModelMetrics`` reads the input rows, so a response scored
    here and the same response read by ``model.metrics`` get the same residual. Without
    ``raw_eta`` every row is read at its clipped mean.
    """
    from superglm.inference.metrics import ModelMetrics
    from superglm.model.base import held_score_rows

    metrics = ModelMetrics(model, y=y, sample_weight=weights, _mu=mu)
    metrics.__dict__["_held"] = (
        None if raw_eta is None else held_score_rows(model, y, weights, raw_eta, mu)
    )
    return metrics.residuals("quantile", seed=seed)


@dataclass(frozen=True, eq=False)
class GLMResidualRows:
    """The randomised quantile residuals of one model on one set of rows.

    ``y``, ``mu``, ``eta``, ``weights``, ``quantile`` and ``pit`` hold one value per row a
    check reads; ``index`` is the input row each one is. Under prior weights, or none, these
    are the input rows of positive weight. Integer frequency weights are expanded to that many
    literal rows of unit weight (``expanded``), or to 100,000 of them drawn without replacement
    when there are more (``complete`` is then false); fractional ones keep their positive rows.
    ``quantile`` is the randomised quantile residual (Dunn and Smyth 1996), ``N(0, 1)`` under the
    model, and ``pit = Phi(quantile)``, uniform under the model. ``seed`` is the seed the
    residuals were drawn at, the one ``plot_diagnostics`` takes.
    """

    y: NDArray[np.float64]
    mu: NDArray[np.float64]
    eta: NDArray[np.float64]
    weights: NDArray[np.float64]
    quantile: NDArray[np.float64]
    pit: NDArray[np.float64]
    index: NDArray[np.intp]
    n_rows: int
    weight_semantics: str
    family: str
    link: str
    seed: int
    expanded: bool
    complete: bool
    kind: str = "glm_residual_rows"
    schema_version: int = 1
    _transform: Callable[[NDArray], NDArray] | None = field(default=None, repr=False)
    _input_eta: NDArray[np.float64] | None = field(default=None, repr=False)
    _input_weights: NDArray[np.float64] | None = field(default=None, repr=False)
    #: The input rows' offset, which ``glm_null_replicates`` reads them with.
    _input_offset: NDArray[np.float64] | None = field(default=None, repr=False)
    #: Whether the input rows match the model's training rows.
    _fitted: bool = field(default=False, repr=False)

    def transform(self, y: ArrayLike) -> NDArray[np.float64]:
        """Each of these rows' ``pit`` had its response been ``y``, read exactly as ``pit`` is.

        ``y`` holds one response per row of this set. The fitted means, weights and seed are
        these rows' own, so ``transform(self.y)`` is ``self.pit``, and a replicate's responses
        are scored as these rows are.
        """
        return special.ndtr(self._quantiles(y))

    def _quantiles(self, y: ArrayLike) -> NDArray[np.float64]:
        """The quantile residuals ``transform`` maps through ``Phi``: ``self.quantile`` at
        ``self.y``."""
        if self._transform is None:
            raise ValueError("these rows were built without their transform")
        values = np.asarray(y, dtype=np.float64)
        if values.shape != (self.n_rows,):
            raise ValueError(f"transform needs one response per row: {self.n_rows}")
        return self._transform(values)

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-safe payload of lists, numbers, strings and ``None``."""
        return _json(
            {
                "kind": self.kind,
                "schema_version": self.schema_version,
                "n_rows": self.n_rows,
                "weight_semantics": self.weight_semantics,
                "family": self.family,
                "link": self.link,
                "seed": self.seed,
                "expanded": self.expanded,
                "complete": self.complete,
                **{
                    name: getattr(self, name)
                    for name in ("y", "mu", "eta", "weights", "quantile", "pit", "index")
                },
            }
        )


class _ResidualRowSet(NamedTuple):
    rows: GLMResidualRows
    metrics: Any
    weights: NDArray


def _residual_rows(model, X, y, sample_weight, offset, seed: int) -> _ResidualRowSet:
    """The rows, the model's metrics on the input rows, and the validated input weights."""
    selection_stream, observed_stream, _ = np.random.SeedSequence(seed).spawn(3)
    observed_seed = _stream_seed(observed_stream)

    family = getattr(model, "_distribution")
    y_input = np.asarray(y)
    if y_input.ndim != 1:
        raise ValueError("y must be one-dimensional")
    weight_semantics = model_weight_semantics(model)
    weights = _validate_diagnostic_weights(
        family, sample_weight, len(y_input), weight_semantics=weight_semantics
    )
    metrics = model.metrics(X, y, None if sample_weight is None else weights, offset)
    input_mu, input_eta, input_y = metrics._mu, metrics.eta, metrics._y
    raw_eta = np.asarray(metrics._raw_eta, dtype=np.float64)
    quantile = metrics.residuals("quantile", seed=observed_seed)
    # On the training rows, a row the fit left out has weight 0.
    given, weights = weights, metrics._weights
    found = _diagnostic_rows(
        model,
        input_y,
        input_mu,
        input_eta,
        weights,
        quantile,
        observed_seed,
        np.random.default_rng(selection_stream),
        weight_semantics=weight_semantics,
        raw_eta=raw_eta,
    )
    # The branch of ``_diagnostic_rows`` that reads integer frequency weights as literal rows.
    expanded = bool(
        weight_semantics == FREQUENCY_WEIGHTS
        and not np.all(weights == 1.0)
        and np.array_equal(weights, np.rint(weights))
    )
    if expanded:
        complete = len(found.index) == float(np.sum(weights))

        row_eta = raw_eta[found.index]

        def transform(values: NDArray) -> NDArray:
            return _quantile_transform(
                model, values, found.mu, found.weights, observed_seed, row_eta
            )

    else:
        complete = True
        index = found.index

        def transform(values: NDArray) -> NDArray:
            full = np.array(input_y, dtype=np.float64)
            full[index] = values
            return _quantile_transform(model, full, input_mu, given, observed_seed, raw_eta)[index]

    guard, own = getattr(model, "_fit_geometry_guard", None), metrics._X is model._fit_X_ref
    rows = GLMResidualRows(
        y=_readonly(found.y),
        mu=_readonly(found.mu),
        eta=_readonly(found.eta),
        weights=_readonly(found.weights),
        quantile=_readonly(found.quantile),
        pit=_readonly(special.ndtr(found.quantile)),
        index=_readonly(found.index, np.intp),
        n_rows=len(found.y),
        weight_semantics=weight_semantics,
        family=type(family).__name__,
        link=type(getattr(model, "_link")).__name__,
        seed=int(seed),
        expanded=bool(expanded),
        complete=bool(complete),
        _transform=transform,
        _input_eta=_readonly(raw_eta),
        _input_weights=_readonly(weights),
        _input_offset=None if offset is None else _readonly(offset),
        _fitted=guard is not None
        and guard.matches_training(metrics._X, input_y, weights, metrics._offset, own_frame=own),
    )
    return _ResidualRowSet(rows, metrics, weights)


def glm_residual_rows(
    model: SuperGLM,
    X,
    y: ArrayLike,
    *,
    sample_weight: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    seed: int = 42,
) -> GLMResidualRows:
    """Return the randomised quantile residuals of ``model`` on rows ``X``, ``y``.

    Each row's response is read through its fitted distribution function under the model's
    weight contract: a prior weight is part of the row's law (``phi / w``, the ``w``-scaled
    count lattice), a frequency weight is not. A discrete family's response is placed at a
    uniform point of its jump ``[F(y - 1), F(y)]`` drawn at ``seed`` (Dunn and Smyth 1996), so
    ``F(y - 1) <= pit <= F(y)`` on every row, and a continuous family's ``pit`` is ``F(y)``.
    A continuous row with no spread (dispersion 0: the fit is exact) has the point mass at its
    mean as its law, so its ``pit`` is that jump's draw: uniform where the response equals its
    mean, 0 below it and 1 above it. Integer frequency weights are read as literal rows, up to 100,000 of them; beyond that a
    reproducible subset of 100,000 drawn without replacement at ``seed``. These are the rows
    and the residuals :meth:`superglm.SuperGLM.plot_diagnostics` reads at the same
    ``seed``.

    Raises
    ------
    ValueError
        If ``y`` is not one-dimensional, or a weight is negative, not finite, or (Tweedie under
        prior weights) not positive.
    """
    return _residual_rows(model, X, y, sample_weight, offset, int(seed)).rows


# ── Null replicates ───────────────────────────────────────────────


@dataclass(frozen=True, eq=False)
class GLMNullReplicates:
    """Responses simulated from a fitted GLM and scored as the observed rows are.

    ``quantile`` is a read-only ``(n_draws, rows.n_rows)`` block: replicate ``b``'s quantile
    residuals on the rows :func:`glm_residual_rows` gave, each response drawn from the row's own
    law at the replicate's means and scored at the fitted means with the rows' own seed, as
    ``rows.quantile`` is; ``pit`` is ``Phi(quantile)``, as ``rows.pit`` is. :func:`qq_check`,
    :func:`pit_check` and :func:`residual_bins` read them. ``totals`` is a read-only
    ``(n_draws, input rows)`` block, each input row's ``w y`` in replicate ``b`` (0 at a row of
    weight 0), which :func:`actual_expected_table` reads. Replicate ``b``'s totals and quantile
    residuals read one set of responses. Each block holds ``8 n_draws`` bytes per row: about 95
    MB each at 120,000 rows and the default 99 draws.

    ``parameter_uncertainty`` says whether each replicate first drew its coefficients from the
    fit's posterior, as a check on rows held out from the fit needs, or kept the fitted ones;
    ``dispersion_drawn`` whether it also drew an estimated dispersion; ``inference_stale`` that
    the model's curves were changed after its fit, so its replicates kept the fitted parameters.
    """

    quantile: NDArray[np.float64]
    totals: NDArray[np.float64]
    n_draws: int
    seed: int
    parameter_uncertainty: bool
    dispersion_drawn: bool = False
    inference_stale: bool = False

    @property
    def pit(self) -> NDArray[np.float64]:
        """``Phi(quantile)``, each replicate's ``pit`` as ``rows.pit`` is formed."""
        return special.ndtr(self.quantile)

    def disclosure(self) -> dict[str, bool]:
        """What the replicates drew, as a check payload reports it."""
        return {
            "parameter_uncertainty": self.parameter_uncertainty,
            "dispersion_drawn": self.dispersion_drawn,
            "inference_stale": self.inference_stale,
        }


def _root_exponents(diagonal: NDArray, exponent: int) -> NDArray[np.intp]:
    """Each coefficient's ``e``, ``2^e`` within a factor two of its standard deviation
    ``sqrt(2^exponent d)``; a variance that is not positive counts as ``2^exponent``."""
    positive = np.isfinite(diagonal) & (diagonal > 0.0)
    powers = np.frexp(np.where(positive, diagonal, 1.0))[1] + int(exponent)
    return (powers // 2).astype(np.intp)


def _orthogonalised(vectors: NDArray, basis: NDArray) -> NDArray:
    """``vectors`` less their components along ``basis``, ``(k, width, columns)`` orthonormal
    per column; taken twice, which leaves them orthogonal to the unit roundoff (Giraud, Langou,
    Rozloznik and van den Eshof 2005, *Numer. Math.* 101)."""
    for _ in range(2):
        vectors = vectors - np.einsum("kij,kj->ij", basis, np.einsum("kij,ij->kj", basis, vectors))
    return vectors


def _ritz(alphas: NDArray, betas: NDArray, steps: int, column: int, scale: float):
    """One column's Ritz values and vectors (in its run's basis) after ``steps`` steps; which
    the run does not resolve, ``theta <= k sqrt(u) S`` with ``S`` the run's largest product,
    whose rounding ``k u S`` every Ritz value carries, so that a resolved one is accurate to
    ``sqrt(u)`` of itself; and which have a residual ``beta_k |s_k|`` within that rounding."""
    values, vectors = scipy.linalg.eigh_tridiagonal(
        alphas[:steps, column], betas[: steps - 1, column]
    )
    rounding = steps * _U * scale
    low = _SQRT_U * values <= rounding
    settled = betas[steps - 1, column] * np.abs(vectors[-1]) <= rounding
    return values, vectors, low, settled


def _column_state(alphas, betas, steps: int, column: int, scale: float, previous: NDArray):
    """Whether one column's run has finished or must restart, and its ``T^{1/2} e_1``.

    The run has converged when the draw's last change, measured over the resolved pairs in
    ``T``'s inverse metric, is below ``_LANCZOS_TOLERANCE`` of the start, or when every pair has
    settled to the rounding. A converged run finishes, unless a pair it does not resolve
    carries the start: then it restarts.
    """
    values, vectors, low, settled = _ritz(alphas, betas, steps, column, scale)
    root = vectors @ (np.sqrt(np.maximum(values, 0.0)) * vectors[0])
    change = vectors.T @ (root - np.r_[previous, 0.0])
    energy = math.sqrt(float(np.sum(change[~low] ** 2 / values[~low])))
    converged = energy <= _LANCZOS_TOLERANCE or bool(np.all(settled))
    carried = bool(np.any(low & (np.abs(vectors[0]) > _LANCZOS_TOLERANCE)))
    return converged and not carried, converged and carried, root


class _LanczosRun(NamedTuple):
    """One Lanczos run per column: its basis ``(k, width, columns)``, the tridiagonals'
    diagonals and residuals (``betas[j]`` after step ``j``), each column's steps and largest
    product, and whether a column stopped to restart below its run's resolution."""

    basis: NDArray
    alphas: NDArray
    betas: NDArray
    steps: NDArray
    scales: NDArray
    restart: NDArray


def _run_states(alphas, betas, steps, active, scales, roots) -> tuple[NDArray, NDArray]:
    """Which active columns stop, and which of those restart (``_column_state``); each active
    column's ``T^{1/2} e_1`` is replaced in ``roots``."""
    stopped = np.zeros(len(steps), dtype=bool)
    restart = np.zeros(len(steps), dtype=bool)
    for column in np.flatnonzero(active):
        finished, restart[column], roots[column] = _column_state(
            alphas, betas, int(steps[column]), int(column), float(scales[column]), roots[column]
        )
        stopped[column] = finished or restart[column]
    return stopped, restart


def _lanczos_run(apply: Callable[[NDArray], NDArray], start: NDArray, locked: NDArray):
    """Lanczos from each column of ``start`` in the complement of its ``locked`` vectors, each
    new vector orthogonalised twice against the locked vectors and the whole basis, until each
    column finishes or must restart (``_column_state``), or after ``_LANCZOS_STEPS``."""
    width, columns = start.shape
    norms = np.linalg.norm(start, axis=0)
    active = norms > 0.0
    q = start / np.where(active, norms, 1.0)
    steps = np.zeros(columns, dtype=np.intp)
    scales = np.zeros(columns)
    restart = np.zeros(columns, dtype=bool)
    roots = [np.zeros(0)] * columns
    previous, beta = np.zeros_like(q), np.zeros(columns)
    basis, alphas, betas = [q], [], []
    for _ in range(min(width, _LANCZOS_STEPS)):
        product = apply(q)
        scales = np.maximum(scales, np.linalg.norm(_orthogonalised(product, locked), axis=0))
        w = product - beta * previous
        alpha = np.einsum("ij,ij->j", w, q)
        w = _orthogonalised(w - alpha * q, np.concatenate([locked, np.array(basis)]))
        beta = np.linalg.norm(w, axis=0)
        alphas.append(alpha)
        betas.append(beta)
        steps += active
        stopped, below = _run_states(
            np.array(alphas), np.array(betas), steps, active, scales, roots
        )
        restart |= below
        active &= ~stopped
        if not np.any(active):
            break
        beta = np.where(active, beta, 0.0)
        previous, q = q, np.where(active, w / np.where(active, beta, 1.0), 0.0)
        basis.append(q)
    return _LanczosRun(
        np.array(basis[: len(alphas)]), np.array(alphas), np.array(betas), steps, scales, restart
    )


def _resolved_pairs(run: _LanczosRun, norms: NDArray, final: bool):
    """Per column of ``run``: the draw ``sum sqrt(theta) w v`` of the pairs it keeps, ``w`` each
    pair's share of the start; the rest of the start, along the other pairs; and the kept Ritz
    vectors, to lock. A restarting column keeps the resolved pairs settled to the rounding and
    hands the others on; one that finished, one that would keep no pair, or a ``final`` run
    keeps every pair."""
    width, columns = run.basis.shape[1:]
    draws, rest = np.zeros((width, columns)), np.zeros((width, columns))
    held = np.zeros(run.basis.shape)
    for column in np.flatnonzero(run.steps):
        steps = int(run.steps[column])
        values, vectors, low, settled = _ritz(
            run.alphas, run.betas, steps, int(column), float(run.scales[column])
        )
        kept = ~low & settled
        if final or not run.restart[column] or not np.any(kept):
            kept = np.ones(steps, dtype=bool)
        ritz = run.basis[:steps, :, column].T @ vectors
        weights = norms[column] * vectors[0]
        roots = np.sqrt(np.maximum(values[kept], 0.0))
        draws[:, column] = ritz[:, kept] @ (roots * weights[kept])
        rest[:, column] = ritz[:, ~kept] @ weights[~kept]
        held[: np.count_nonzero(kept), :, column] = ritz[:, kept].T
    return draws, rest, held


def _lanczos_root(apply: Callable[[NDArray], NDArray], normals: NDArray) -> NDArray:
    """``C^{1/2} z`` for each column ``z`` of ``normals``, ``C`` PSD and given by its products.

    Lanczos' approximation (Chow and Saad 2014, *SIAM J. Sci. Comput.* 36(2)), one Krylov
    space per column, in its Ritz pairs: ``sum sqrt(theta) (v' z) v``. A run stops when the
    draw's last change, in the projected matrix's inverse metric, is below
    ``_LANCZOS_TOLERANCE`` of ``z``, which bounds every prediction's error by its own SD.
    Every vector is orthogonalised twice; a Ritz value carries the run's rounding ``k u S``,
    so a pair is resolved only above ``k sqrt(u) S``. A run that converges with an unresolved
    pair carrying ``z`` locks the settled pairs and restarts from the rest of ``z`` in their
    complement (Parlett and Scott 1979; Eiermann, Ernst and Guttel 2011, *SIAM J. Matrix
    Anal. Appl.* 32(2)), at most ``_LANCZOS_RESTARTS`` times.
    """
    width, columns = normals.shape
    draws = np.zeros(normals.shape)
    locked = np.zeros((0, width, columns))
    start = normals
    for restarts in range(_LANCZOS_RESTARTS + 1):
        run = _lanczos_run(apply, start, locked)
        part, start, held = _resolved_pairs(
            run, np.linalg.norm(start, axis=0), restarts == _LANCZOS_RESTARTS
        )
        draws += part
        if not np.any(start):
            break
        locked = np.concatenate([locked, held])
    return draws


def _covariance_draws(covariance, normals: NDArray) -> NDArray[np.float64]:
    """Rows ``L z`` for each row ``z`` of ``normals``, ``L L' = V`` the covariance's leading block.

    ``V = D C D`` with ``D`` each standard deviation's nearest power of two (exact scaling,
    so units decide nothing), and ``L = D C^{1/2}``. No direction is cut: the fit's own rank
    decision already set which directions carry no variance, and a prediction can be well
    determined along a direction far below the largest (an intercept beside a slope whose
    column has a large mean). A dense ``C`` uses its principal root with every positive
    eigenvalue kept (a negative one is rounding and reads 0); a structured ``C`` is never
    materialised and is drawn by :func:`_lanczos_root` from its products.
    """
    from superglm.inference.covariance import (
        BinaryScaledCovariance,
        covariance_selected_block,
        covariance_selected_diagonal,
    )

    base, exponent = covariance, 0
    if isinstance(covariance, BinaryScaledCovariance):
        base, exponent = covariance.base, covariance.exponent
    width = normals.shape[1]
    indices = np.arange(width, dtype=np.intp)
    e = _root_exponents(covariance_selected_diagonal(base, indices), exponent)
    if getattr(base, "backend", None) != "structured":
        with np.errstate(over="ignore"):
            block = np.ldexp(
                covariance_selected_block(base, indices), exponent - e[:, None] - e[None, :]
            )
        values, vectors = np.linalg.eigh(block)
        root = (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T
        return np.ldexp(normals @ root, e)

    def apply(columns: NDArray) -> NDArray:
        padded = np.zeros((base.shape[0], columns.shape[1]))
        padded[:width] = np.ldexp(columns, -e[:, None])
        return np.ldexp(base.solve(padded)[:width], exponent - e[:, None])

    draws = np.empty(normals.shape)
    for start in range(0, len(normals), _LANCZOS_BLOCK):
        stop = start + _LANCZOS_BLOCK
        draws[start:stop] = _lanczos_root(apply, normals[start:stop].T).T
    return np.ldexp(draws, e)


def _coefficient_shifts(
    model, X, count: int, rng: np.random.Generator, scales: NDArray | None = None
) -> NDArray[np.float64]:
    """``count`` draws of each input row's linear predictor less its fitted value.

    The coefficients, intercept included, are drawn from ``N(beta_hat, V)``, ``V`` the fit's
    phi-scaled Bayesian covariance of its active coefficients (the one ``summary`` reads its
    standard errors from), by ``_covariance_draws``, and pushed through the exact design of the
    rows block by block. ``scales``, one per draw, multiply its shift: the square root of a
    drawn dispersion over the fitted one.
    """
    selected = _drawn_columns(model)
    return _delta_shifts(
        model, X, selected, _coefficient_deltas(model, selected, count, rng, scales)
    )


def _drawn_columns(model) -> Any:
    """The design columns the coefficient draws move besides the intercept: the fit's selected
    columns."""
    from superglm.inference.metrics import _selected_group_state
    from superglm.model.fit_state import fitted_penalty

    result = model.result
    rank_info = getattr(result, "rank_info", None)
    if rank_info is not None:
        return np.asarray(rank_info.selected_columns, dtype=np.intp)
    selected, _ = _selected_group_state(result, model._groups, penalty=fitted_penalty(model))
    return selected


def _coefficient_deltas(
    model, selected: Any, count: int, rng: np.random.Generator, scales: NDArray | None = None
) -> NDArray[np.float64]:
    """``count`` draws of the intercept and the ``selected`` coefficients less their fitted
    values, one row per draw, as :func:`_coefficient_shifts` draws them."""
    from superglm._weight_units import coefficient_covariance
    from superglm.model.state_ops import unscaled_covariance

    delta = _covariance_draws(
        coefficient_covariance(unscaled_covariance(model), model.result),
        rng.standard_normal((count, len(selected) + 1)),
    )
    if scales is not None:
        delta *= scales[:, None]
    return delta


def _delta_shifts(model, X, selected: Any, delta: NDArray) -> NDArray[np.float64]:
    """Each draw of ``delta`` (:func:`_coefficient_deltas`) pushed through the exact design of
    the rows of ``X`` block by block: each row's linear predictor less its fitted value."""
    from superglm._frame import as_eager_frame
    from superglm.inference._metrics_design import EvaluationDesign

    augmented = model._fit_inference_info["XtWX_inv_aug"]
    design = EvaluationDesign(
        model, as_eager_frame(X), selected, shift=getattr(augmented, "intercept_shift", None)
    )
    shifts = np.repeat(delta[:, :1], design.n, axis=1)
    for start, stop, block in design.iter_dense_chunks():
        shifts[:, start:stop] += delta[:, 1:] @ block.T
    return shifts


def _dispersion_ratios(model, count: int, rng: np.random.Generator) -> NDArray | None:
    """``count`` draws of the dispersion over its Pearson estimate, ``nu / chi2_nu``, or ``None``
    where the family's dispersion is known or the fit kept no size to count ``nu`` from.

    ``nu`` is the Pearson estimate's residual degrees of freedom, ``n - edf``. Under the
    reference prior a Gaussian model's ``phi`` given the data is ``phi_hat nu / chi2_nu``, and
    the coefficients given ``phi`` are ``N(beta_hat, V phi / phi_hat)`` (Gelman et al. 2013,
    *Bayesian Data Analysis*, 3rd ed., section 14.2; Gelman and Hill 2007, section 7.2); for a
    gamma, inverse Gaussian or Tweedie model the Pearson estimate is approximately a scaled
    chi-square on the same degrees of freedom (McCullagh and Nelder 1989, section 8.3.6).
    """
    from superglm.distributions import scale_is_known
    from superglm.solvers.dispersion import observation_count

    if scale_is_known(getattr(model, "_distribution")):
        return None
    size = getattr(getattr(model, "_fit_stats", None), "likelihood_size", None)
    if size is None:
        weights = getattr(model, "_fit_weights", None)
        if weights is None:
            return None
        size = observation_count(weights, weight_semantics=model_weight_semantics(model))
    nu = max(solved_size(size, model.result) - float(model.result.free_df), 1.0)
    return nu / rng.chisquare(nu, count)


def _simulate_total(family, mu, phi, weights, rng, row_scale) -> NDArray:
    """One draw of each row's ``w y`` from its weighted law: ``w`` rows of the unit law.

    The mean of ``w`` independent draws of an exponential dispersion model ``ED(mu, phi)`` is
    ``ED(mu, phi / w)`` (Jorgensen 1987, *JRSS B* 49(2), the reproductive property), the
    prior-weighted law; the binomial reads ``w y`` as ``Binomial(w, mu)``.
    """
    from superglm.distributions import Binomial

    if isinstance(family, Binomial):
        return rng.binomial(n=np.rint(weights).astype(np.int64), p=mu).astype(np.float64)
    drawn = _simulate_response(
        family, mu, phi, weights, rng, weight_semantics=PRIOR_WEIGHTS, row_scale=row_scale
    )
    if drawn is None:
        raise ValueError(f"{type(family).__name__} has no response simulation")
    return weights * drawn


def _replicate_mean(family, link, eta: NDArray) -> NDArray:
    """The mean each replicate draws its responses at: unclipped on tail-row pairs, else guarded."""
    from superglm._family_link import pair_of, working_mean
    from superglm.links import interior_eta, outside_eta_domain, stabilize_eta

    eta_arr = np.asarray(eta, dtype=np.float64)
    if pair_of(family, link).tail_rows:
        return np.asarray(link.inverse(eta_arr), dtype=np.float64)
    outside = outside_eta_domain(link)
    if outside is not None:
        bad = outside(eta_arr)
        if np.any(bad):
            eta_arr = np.where(bad, interior_eta(link), eta_arr)
    stable = np.asarray(stabilize_eta(eta_arr, link), dtype=np.float64)
    if outside is not None:
        bad_stable = outside(stable)
        if np.any(bad_stable):
            stable = np.where(bad_stable, interior_eta(link), stable)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        return working_mean(family, link, stable)


def _replicate_draw_valid(
    family,
    link,
    eta: NDArray,
    mu: NDArray,
    active_weights: NDArray,
    sim_weights: NDArray,
    phi: float,
    *,
    prior: bool,
) -> bool:
    """Whether a posterior replicate draw's predictor and means are valid and simulatable per row."""
    from superglm._family_link import pair_of
    from superglm.distributions import Binomial, NegativeBinomial, Poisson, Tweedie

    carried = active_weights > 0.0
    if not np.any(carried):
        return True
    violates = pair_of(family, link).predictor_violation
    if violates is not None and violates(eta, active_weights):
        return False
    mu_c = mu[carried]
    w_c = sim_weights[carried]
    if not bool(np.all(np.isfinite(mu_c))):
        return False
    if isinstance(family, Poisson):
        return bool(np.all(mu_c >= 0.0) and np.all(mu_c * np.maximum(1.0, w_c) <= 1e150))
    if isinstance(family, NegativeBinomial):
        theta = float(family.theta)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            scale = mu_c / theta
        return bool(
            np.all(mu_c >= 0.0)
            and np.all(np.isfinite(scale))
            and np.all(mu_c * np.maximum(1.0, w_c) <= 1e150)
        )
    if isinstance(family, Tweedie):
        if not bool(
            np.all(mu_c > 0.0) and np.all(mu_c * np.maximum(1.0, active_weights[carried]) <= 1e150)
        ):
            return False
        if phi <= 0.0:
            return True
        row_phi = phi / np.maximum(w_c, 1e-300)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            var = row_phi * np.power(mu_c, family.p)
        return bool(np.all(np.isfinite(var)))
    if isinstance(family, Binomial):
        return bool(np.all((mu_c >= 0.0) & (mu_c <= 1.0)))
    return bool(np.all(np.abs(mu_c) * np.maximum(1.0, active_weights[carried]) <= 1e150))


def _clamp_simulatable_mu(
    family,
    mu: NDArray,
    active_weights: NDArray,
    sim_weights: NDArray,
    phi: float,
    *,
    prior: bool,
) -> NDArray:
    """Clamp extreme fallback means per row so response simulation stays finite and in range."""
    from superglm.distributions import Binomial, NegativeBinomial, Poisson, Tweedie

    out = np.array(mu, dtype=np.float64, copy=True)
    if isinstance(family, Poisson):
        cap = 1e150 / np.maximum(sim_weights, 1.0)
        out = np.where(np.isfinite(out), out, cap)
        return np.clip(out, 0.0, cap)
    if isinstance(family, NegativeBinomial):
        theta = float(family.theta)
        cap = np.minimum(1e150 / np.maximum(sim_weights, 1.0), 1e150 * theta)
        out = np.where(np.isfinite(out), out, cap)
        return np.clip(out, 0.0, cap)
    if isinstance(family, Tweedie):
        cap = 1e150 / np.maximum(active_weights, 1.0)
        if phi > 0.0:
            row_phi = phi / np.maximum(sim_weights, 1e-300)
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                var_cap = np.power(1e300 / np.maximum(row_phi, 1e-300), 1.0 / family.p)
            cap = np.where(np.isfinite(var_cap) & (var_cap > 0.0), np.minimum(cap, var_cap), cap)
        out = np.where(np.isfinite(out) & (out > 0.0), out, cap)
        return np.minimum(out, cap)
    if isinstance(family, Binomial):
        return np.clip(np.nan_to_num(out, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
    cap = 1e150 / np.maximum(active_weights, 1.0)
    out = np.where(np.isfinite(out), out, np.copysign(cap, out))
    return np.clip(out, -cap, cap)


def glm_null_replicates(
    model: SuperGLM,
    X,
    rows: GLMResidualRows,
    *,
    n_draws: int = 99,
    seed: int = 42,
    parameter_uncertainty: bool = True,
) -> GLMNullReplicates:
    """Simulate ``n_draws`` replicates of ``rows`` from the fitted model and score each one.

    ``rows`` are :func:`glm_residual_rows` of ``model`` on ``X``. With
    ``parameter_uncertainty`` (the default), each replicate first draws the model's parameters
    from the fit's posterior at fixed smoothing: an estimated dispersion as ``phi_hat nu /
    chi2_nu`` (``nu = n - edf``), then the coefficients from ``N(beta_hat, V phi / phi_hat)``,
    ``V`` the covariance ``summary`` reads, and pushes them through the unclipped predictor to
    the rows' means. Without it every replicate keeps the fitted means and dispersion. Each
    replicate then draws one set of responses from their laws at those means, which gives both
    its quantile residuals, scored at the fitted means exactly as ``rows`` were, and each input
    row's weighted total for actual over expected. Under frequency weights the total is read
    row by row: a whole weight is that many copies, each literal row one draw and the copies
    the rows do not hold (a capped expansion's, or a weighted row's others) drawn by the
    reproductive law, and a fractional weight's total is ``w`` times its one draw, an
    approximation. Pass the result as ``replicates`` to :func:`qq_check`, :func:`pit_check`,
    :func:`residual_bins` and :func:`actual_expected_table`, and each reads its level from it by
    Barnard's rule.
    On training rows with a log link, rows whose log-mean standard error exceeds 2
    (such as all-zero levels) are centred to average at their fitted mean.

    On rows held out from the fit, this is the holdout predictive check (Moran, Blei and
    Ranganath 2024; Li and Huggins 2024): the fit's noise is shared by every held-out row, so
    the replicates must carry it. On the fitted rows the known-parameter levels are
    conservative and need no replicate. A model whose curves were changed after its fit
    (its summary reports ``inference_stale``) has no covariance for the changes: its replicates
    keep the fitted parameters and report ``inference_stale=True`` with
    ``parameter_uncertainty=False``.

    Raises
    ------
    ValueError
        If ``rows`` were not built by :func:`glm_residual_rows`, or ``n_draws`` is below 1, or
        the family has no response simulation.
    """
    if rows._input_eta is None or rows._input_weights is None:
        raise ValueError("rows must come from glm_residual_rows on the same model and X")
    count = int(n_draws)
    if count < 1:
        raise ValueError(f"n_draws must be at least 1; got {n_draws!r}")

    family, link = getattr(model, "_distribution"), getattr(model, "_link")
    stale = bool(getattr(model, "_editor_inference_stale", False))
    uncertain = bool(parameter_uncertainty) and not stale
    coefficient_stream, response_stream, total_stream, dispersion_stream = np.random.SeedSequence(
        seed
    ).spawn(4)
    ratios = (
        _dispersion_ratios(model, count, np.random.default_rng(dispersion_stream))
        if uncertain
        else None
    )
    coef_rng = np.random.default_rng(coefficient_stream)
    coef_frame = offset_frame(model, X, rows._input_offset) if uncertain else None
    shifts = (
        _coefficient_shifts(
            model,
            coef_frame,
            count,
            coef_rng,
            None if ratios is None else np.sqrt(ratios),
        )
        if uncertain
        else None
    )
    # Normal draws on a log link average exp(v / 2) times the fitted mean, which explodes on
    # all-zero levels (v > 4). Centre only those training rows; centring others increases false flags.
    centre = 0.0
    if shifts is not None and rows._fitted and _is_shifted_log_link(link):
        centre = np.where((v := shifts.var(axis=0)) > 4.0, 0.5 * v, 0.0)
    # A drawn dispersion scales the Pearson estimate the covariance pairs with; the fitted
    # density's own scale is the plug-in replicates'.
    scale = model.result if ratios is not None else likelihood_scale(model.result)

    weights = rows._input_weights
    prior = rows.weight_semantics == PRIOR_WEIGHTS
    frequency = rows.weight_semantics == FREQUENCY_WEIGHTS
    row_scale = _row_scale(scale, rows.weights, prior=prior)
    # Row by row, a whole frequency weight is that many copies of the unit law: each of the
    # row's literal rows in ``rows`` is one, and the copies ``rows`` does not hold (a capped
    # expansion's, or a weighted row's others) are drawn by the reproductive law. A fractional
    # frequency weight's total is ``w`` times its one response, an approximation; a prior
    # weight's is ``w y`` and a case weight's is ``w`` times one unit-law draw, both exact.
    whole = (weights == np.rint(weights)) & frequency
    left = np.where(whole, np.rint(weights) - np.bincount(rows.index, minlength=len(weights)), 0.0)
    extra = np.flatnonzero(left > 0.0)
    extra_scale = _row_scale(scale, left[extra], prior=True)
    multiplier = np.where(whole[rows.index], 1.0, rows.weights)
    responses = np.random.default_rng(response_stream)
    totals_rng = np.random.default_rng(total_stream)
    quantile = np.empty((count, rows.n_rows))
    totals = np.zeros((count, len(weights)))
    used = np.zeros(len(weights), dtype=bool)
    used[rows.index] = True
    used[extra] = True
    active_weights = np.where(used, weights, 0.0)
    if prior:
        sim_weights = active_weights
    elif frequency:
        sim_weights = np.where(used, np.maximum(1.0, left), 0.0)
    else:
        sim_weights = np.where(used, 1.0, 0.0)
    for b in range(count):
        ratio = 1.0 if ratios is None else float(ratios[b])
        draw_phi = float(scale.phi) * ratio
        if shifts is None:
            eta = rows._input_eta
            mu = _replicate_mean(family, link, eta)
            if not _replicate_draw_valid(
                family, link, eta, mu, active_weights, sim_weights, draw_phi, prior=prior
            ):
                mu = _clamp_simulatable_mu(
                    family, mu, active_weights, sim_weights, draw_phi, prior=prior
                )
        else:
            shift = shifts[b] - centre
            eta = rows._input_eta + shift
            mu = _replicate_mean(family, link, eta)
            if not _replicate_draw_valid(
                family, link, eta, mu, active_weights, sim_weights, draw_phi, prior=prior
            ):
                valid = False
                draw_scale = None if ratios is None else np.sqrt(ratios[b : b + 1])
                for _ in range(32):
                    shift_try = _coefficient_shifts(model, coef_frame, 1, coef_rng, draw_scale)[0]
                    eta_try = rows._input_eta + shift_try - centre
                    mu_try = _replicate_mean(family, link, eta_try)
                    if _replicate_draw_valid(
                        family,
                        link,
                        eta_try,
                        mu_try,
                        active_weights,
                        sim_weights,
                        draw_phi,
                        prior=prior,
                    ):
                        eta, mu, valid = eta_try, mu_try, True
                        break
                if not valid:
                    step = 0.5
                    for _ in range(64):
                        eta_try = rows._input_eta + step * shift
                        mu_try = _replicate_mean(family, link, eta_try)
                        if _replicate_draw_valid(
                            family,
                            link,
                            eta_try,
                            mu_try,
                            active_weights,
                            sim_weights,
                            draw_phi,
                            prior=prior,
                        ):
                            eta, mu, valid = eta_try, mu_try, True
                            break
                        step *= 0.5
                if not valid:
                    eta = rows._input_eta
                    mu = _replicate_mean(family, link, eta)
                    if not _replicate_draw_valid(
                        family, link, eta, mu, active_weights, sim_weights, draw_phi, prior=prior
                    ):
                        mu = _clamp_simulatable_mu(
                            family, mu, active_weights, sim_weights, draw_phi, prior=prior
                        )
        drawn = _simulate_response(
            family,
            mu[rows.index],
            scale.phi * ratio,
            rows.weights,
            responses,
            weight_semantics=rows.weight_semantics,
            row_scale=None if row_scale is None else row_scale * ratio,
        )
        if drawn is None:
            raise ValueError(f"{type(family).__name__} has no response simulation")
        quantile[b] = rows._quantiles(drawn)
        totals[b] = np.bincount(rows.index, weights=multiplier * drawn, minlength=len(weights))
        if extra.size:
            totals[b, extra] += _simulate_total(
                family,
                mu[extra],
                scale.phi * ratio,
                left[extra],
                totals_rng,
                None if extra_scale is None else extra_scale * ratio,
            )
    quantile.setflags(write=False)
    totals.setflags(write=False)
    return GLMNullReplicates(
        quantile=quantile,
        totals=totals,
        n_draws=count,
        seed=int(seed),
        parameter_uncertainty=uncertain,
        dispersion_drawn=ratios is not None,
        inference_stale=stale,
    )


# ── Levels ────────────────────────────────────────────────────────


class _Level(NamedTuple):
    """A band's level: the known-parameter one, a given one, or Barnard's over replicates.

    ``value`` is the level and ``log_value`` its natural log, which a statistic read in logs is
    compared with. It is exact where the level was read or given in logs, so a replicate
    statistic tied with the level is never below it. ``deep`` says the level lies below twice
    the least normal float, where its band is drawn from ``log_value``. ``replicates`` is what
    the replicates drew (``GLMNullReplicates.disclosure``), or ``None``.
    """

    value: float
    log_value: float
    deep: bool
    source: str
    n_draws: int
    replicates: dict[str, bool] | None

    def fields(self) -> dict[str, Any]:
        return {
            "local_level": None if self.deep else self.value,
            "log_local_level": self.log_value,
            "level_source": self.source,
            "n_draws": self.n_draws,
            "replicates": self.replicates,
        }

    def log(self) -> float:
        return self.log_value


def _level(
    value: float, log_value: float, source: str, replicates: GLMNullReplicates | None = None
) -> _Level:
    return _Level(
        value,
        log_value,
        -math.inf < log_value < _LOG_DEEP,
        source,
        0 if replicates is None else replicates.n_draws,
        None if replicates is None else replicates.disclosure(),
    )


def _known(level: float) -> _Level:
    return _level(level, math.log(level), "known")


def _given(local_level: float, log: bool) -> _Level:
    """A level the caller set, such as one read over several checks together; with ``log``,
    its natural log."""
    value = float(local_level)
    if log:
        if not -math.inf <= value <= 0.0:
            raise ValueError(f"a log local_level must lie in [-inf, 0]; got {local_level!r}")
        return _level(math.exp(value), value, "given")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"local_level must lie in [0, 1]; got {local_level!r}")
    return _level(value, math.log(value) if value > 0.0 else -math.inf, "given")


def _chosen(
    local_level: float | None,
    log: bool,
    replicate_logs: NDArray | None,
    known: float,
    alpha: float,
    replicates: GLMNullReplicates | None,
) -> _Level:
    """A given level, else Barnard's over the replicates' statistics (natural logs, which keep
    their order below float64's range), else the known-parameter level."""
    if local_level is not None:
        return _given(local_level, log)
    if replicate_logs is not None:
        log_value = monte_carlo_level(replicate_logs, alpha=alpha)
        return _level(math.exp(log_value), log_value, "simulated", replicates)
    return _known(known)


def _standardised(diff: NDArray, sd: NDArray, actual: NDArray, expected: NDArray) -> NDArray:
    """``diff / sd``, where a group with no spread left (``sd`` 0, a model that fits exactly)
    reads 0 for a discrepancy within ``64 u`` of its totals' size and infinity for any other."""
    with np.errstate(divide="ignore", invalid="ignore"):
        z = diff / sd
    zero = sd == 0
    if np.any(zero):
        tied = np.abs(diff) <= 64.0 * _U * (np.abs(actual) + np.abs(expected))
        z = np.where(zero, np.where(tied, 0.0, np.copysign(np.inf, diff)), z)
    return z


def _two_sided_normal_log_levels(z: NDArray) -> NDArray:
    """``log(2 Phi(-|z|))``, the log two-sided normal level, exact far into the tail."""
    return np.minimum(_LOG_TWO + special.log_ndtr(-np.abs(z)), 0.0)


def _normal_critical(level: _Level) -> float:
    """The ``z`` whose two-sided normal level is ``level``."""
    return float(-special.ndtri_exp(level.log() - _LOG_TWO))


def _check_alpha(alpha: float) -> float:
    level = float(alpha)
    if not 0.0 < level < 0.5:
        raise ValueError(f"alpha must lie in (0, 0.5); got {alpha!r}")
    return level


def _check_replicates(replicates: GLMNullReplicates | None, width: int, name: str) -> None:
    if replicates is not None and getattr(replicates, name).shape[1] != width:
        raise ValueError(
            "replicates were simulated on other rows; simulate them with glm_null_replicates "
            "on the rows this check reads"
        )


# ── Q-Q ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class QQCheck:
    """Sorted quantile residuals against the equal local levels band, held for all at once.

    ``theoretical`` holds the Beta medians of the order statistics on the normal scale,
    ``observed`` the sorted residuals, and ``band_lower``, ``band_upper`` the band, each at the
    order statistics ``index`` names: up to ``max_points`` evenly spaced, the 10 lowest and
    highest, and those outside the band. ``outside`` counts every order statistic outside the
    band, and ``flagged`` is ``outside > 0``. ``local_level`` is the two-sided level each order
    statistic is tested at (``log_local_level`` its log). An order statistic is outside when its
    two-sided Beta tail, read as a replicate's statistic reads it, is below ``local_level``; the
    band's edges, quantiles found by inversion, only choose which tails are read. So the check's
    statistic, the least such tail, falls below ``local_level`` exactly when it flags, and a
    statistic tied with the level does not flag. Reading it for every order statistic costs about
    a second at 120,000 rows and the flag does not need it, so it is not sent
    (:func:`superglm.order_statistic_level` reads it from the sorted ``pit``).
    """

    n: int
    alpha: float
    index: NDArray[np.intp]
    theoretical: NDArray[np.float64]
    observed: NDArray[np.float64]
    band_lower: NDArray[np.float64]
    band_upper: NDArray[np.float64]
    outside: int
    flagged: bool
    level: dict[str, Any]
    kind: str = "qq_check"
    schema_version: int = 1

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-safe payload of lists, numbers, strings and ``None``."""
        return _json(
            {
                "kind": self.kind,
                "schema_version": self.schema_version,
                "n": self.n,
                "alpha": self.alpha,
                **self.level,
                "index": self.index,
                "theoretical": self.theoretical,
                "observed": self.observed,
                "band_lower": self.band_lower,
                "band_upper": self.band_upper,
                "outside": self.outside,
                "flagged": self.flagged,
            }
        )


def _normal_band(
    n: int, level: _Level, alpha: float
) -> tuple[NDArray, NDArray, NDArray, Callable[[NDArray, NDArray, NDArray], NDArray]]:
    """The band's edges on the normal scale, the Beta medians, and which of ``n`` sorted ``pit``
    lie between its edges on the probability scale, each upper side read from ``log_q``, the
    values' ``log(1 - pit)``; edges below twice the least normal float are found in logs and
    mapped from their logs, and each lower side is then read from ``log_p``, ``log pit``."""
    if level.deep:
        log_lower = _log_band_lower(n, level.log_value)
        lower = special.ndtri_exp(log_lower)

        def held_in_logs(pit: NDArray, log_p: NDArray, log_q: NDArray) -> NDArray:
            return (log_p >= log_lower) & (log_q >= log_lower[::-1])

        return lower, -lower[::-1], _frozen(_stored_median(n)), held_in_logs
    band = (
        equal_local_levels_band(n, alpha=alpha)  # cached for the process
        if level.source == "known"
        else band_at_level(n, level.value, alpha=alpha)
    )
    # The upper edge of rank i is one less the lower edge of rank n + 1 - i.
    with np.errstate(divide="ignore"):
        log_mirror = np.log(band.lower[::-1])

    def held(pit: NDArray, log_p: NDArray, log_q: NDArray) -> NDArray:
        return (pit >= band.lower) & (log_q >= log_mirror)

    # The upper edge of rank i is the negated lower edge of rank n + 1 - i, so an upper edge
    # within u of 1, which reads 1 as a probability, keeps its place on the normal scale.
    lower = special.ndtri(band.lower)
    return lower, -lower[::-1], band.median, held


def qq_check(
    rows: GLMResidualRows,
    *,
    alpha: float = 0.05,
    max_points: int = QQ_DISPLAY_POINTS,
    replicates: GLMNullReplicates | None = None,
    local_level: float | None = None,
    log: bool = False,
) -> QQCheck:
    """Return the Q-Q check of ``rows``' quantile residuals against a band held for all at once.

    The band is the equal local levels band (Aldor-Noiman et al. 2013; Weine, McPeek and
    Abney 2023) at global level ``alpha``, which must be 0.01, 0.05 or 0.1. It assumes iid
    continuous values with known parameters; randomisation makes a discrete family's residuals
    continuous. On the rows the model was fitted on it is conservative. With ``replicates``
    (:func:`glm_null_replicates` of these rows) the local level is Barnard's over the
    replicates' statistics instead, the level a check on held-out rows needs. A given
    ``local_level`` (with ``log``, its natural log) overrides both. Each residual's tails, its
    own and each replicate's, are read from the residual, ``log Phi(z)`` and ``log Phi(-z)``, so
    a residual whose ``pit`` rounds to 1, or to 0, keeps them.
    """
    level_alpha = float(alpha)
    _check_replicates(replicates, rows.n_rows, "quantile")
    # Each residual's tails read from the residual itself: ``pit``, and ``log pit`` and
    # ``log(1 - pit)``, which keep a tail ``pit`` cannot hold.
    z = np.sort(rows.quantile)
    pit, log_p, log_q = residual_tails(z)
    n = len(pit)
    if local_level is not None:
        level = _given(local_level, log)
    elif replicates is None:
        level = _known(equal_local_levels_band(n, alpha=level_alpha).local_level)
    else:
        block, block_log_p, block_log_q = residual_tails(np.sort(replicates.quantile, axis=1))
        value = _monte_carlo_order_statistic_level(block, alpha=level_alpha, log_q=block_log_q)
        log_value = (
            _monte_carlo_order_statistic_level(
                block, alpha=level_alpha, log=True, log_q=block_log_q, log_p=block_log_p
            )
            if value < _LOG_BELOW
            else math.log(value)
        )
        level = _level(value, log_value, "simulated", replicates)
    lower, upper, median, held = _normal_band(n, level, level_alpha)
    # The edges only screen: a point flags when its own Beta tail, read as a replicate's
    # statistic reads it, is below the level, so a tie with the level never flags.
    read = np.flatnonzero(~held(pit, log_p, log_q))
    if level.deep:
        levels = _log_beta_tail_levels(pit[read], read + 1.0, n, log_q[read], log_p[read])
        below = levels < level.log_value
    else:
        below = _beta_tail_levels(pit[read], read + 1.0, n, np.exp(log_q[read])) < level.value
    outside = np.zeros(n, dtype=bool)
    outside[read[below]] = True
    index = _shown(z, lower, upper, outside, budget=int(max_points), ends=_QQ_ENDS)
    count = int(np.count_nonzero(outside))
    return QQCheck(
        n=n,
        alpha=level_alpha,
        index=_readonly(index, np.intp),
        theoretical=_readonly(special.ndtri(median[index])),
        observed=_readonly(z[index]),
        band_lower=_readonly(lower[index]),
        band_upper=_readonly(upper[index]),
        outside=count,
        flagged=count > 0,
        level=level.fields(),
    )


# ── Q-Q envelope ──────────────────────────────────────────────────


@dataclass(frozen=True)
class QQEnvelope:
    """The simulated pointwise Q-Q envelope ``plot_diagnostics`` draws.

    ``theoretical`` holds Blom's positions ``Phi^{-1}((k - 3/8) / (n + 1/4))`` on a grid of at
    most 1,000 of the ``n_points`` order statistics, ``observed`` the sorted residuals there,
    and ``lower``, ``median`` and ``upper`` the 2.5%, 50% and 97.5% points of ``n_sim``
    simulated sets, each drawn from the fitted law and scored as the rows are. Above 100,000
    rows a sample of 50,000 stratified by the predicted mean is read (``subsampled``) and at
    most 50 sets are drawn. The envelope is pointwise: about 5% of a correct model's points lie
    outside it. Where the family has no response simulation, ``available`` is false and the
    three are ``None``.
    """

    theoretical: NDArray[np.float64]
    observed: NDArray[np.float64]
    lower: NDArray[np.float64] | None
    upper: NDArray[np.float64] | None
    median: NDArray[np.float64] | None
    n_sim: int
    n_points: int
    subsampled: bool
    available: bool
    kind: str = "qq_envelope"
    schema_version: int = 1

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-safe payload of lists, numbers, strings and ``None``."""
        return _json(
            {
                "kind": self.kind,
                "schema_version": self.schema_version,
                "theoretical": self.theoretical,
                "observed": self.observed,
                "lower": self.lower,
                "upper": self.upper,
                "median": self.median,
                "n_sim": self.n_sim,
                "n_points": self.n_points,
                "subsampled": self.subsampled,
                "available": self.available,
            }
        )


def _stratified_sample(mu, n_sample, rng):
    """Sample indices stratified by mu quantiles to preserve tails."""
    n = len(mu)
    if n <= n_sample:
        return np.arange(n)
    n_strata = 20
    strata_edges = np.percentile(mu, np.linspace(0, 100, n_strata + 1))
    strata_edges[-1] += 1e-10  # include max
    idx_list = []
    per_stratum = n_sample // n_strata
    for i in range(n_strata):
        mask = (mu >= strata_edges[i]) & (mu < strata_edges[i + 1])
        stratum_idx = np.where(mask)[0]
        if len(stratum_idx) == 0:
            continue
        k = min(per_stratum, len(stratum_idx))
        idx_list.append(rng.choice(stratum_idx, k, replace=False))
    return np.concatenate(idx_list)


def qq_envelope(
    model: SuperGLM, rows: GLMResidualRows, *, n_sim: int = 100, seed: int = 42
) -> QQEnvelope:
    """Return the simulated pointwise Q-Q envelope of ``rows``, the one ``plot_diagnostics`` draws.

    Each of ``n_sim`` sets redraws every row's response from its fitted law and reads its
    quantile residuals at the fitted means; the envelope is their 2.5%, 50% and 97.5% points at
    each of Blom's (1958) plotting positions. ``seed`` is the figure's: the sets and the
    stratified sample come from its own streams, apart from the residuals' jitter.
    """
    from scipy import stats

    from superglm.inference.metrics import ModelMetrics

    family = getattr(model, "_distribution")
    rng = np.random.default_rng(seed)
    simulation_stream = np.random.SeedSequence(seed).spawn(3)[2]
    density_scale = likelihood_scale(model.result)  # the envelope simulates the fitted density
    phi = density_scale.phi
    mu, w, qresid = rows.mu, rows.weights, rows.quantile
    n = rows.n_rows

    effective_n = n
    sim_n = n_sim
    sim_idx = None
    if n > _VERY_LARGE_N:
        sim_idx = _stratified_sample(mu, _ENVELOPE_CAP, rng)
        effective_n = len(sim_idx)
        sim_n = min(n_sim, _ENVELOPE_SIM_CAP)

    obs_qr = np.sort(qresid[sim_idx] if sim_idx is not None else qresid)
    if effective_n > _QQ_GRID:
        grid_idx = np.linspace(0, effective_n - 1, _QQ_GRID).astype(int)
        obs_grid = obs_qr[grid_idx]
    else:
        grid_idx = np.arange(effective_n)
        obs_grid = obs_qr

    n_grid = len(grid_idx)
    # Blom's positions (k - 3/8) / (n + 1/4) count ranks k from 1; grid_idx counts from 0.
    theoretical = stats.norm.ppf((grid_idx + 0.625) / (effective_n + 0.25))

    envelope_ok = False
    sim_mu = mu[sim_idx] if sim_idx is not None else mu
    sim_w = w[sim_idx] if sim_idx is not None else w
    row_scale = _row_scale(density_scale, sim_w, prior=rows.weight_semantics == PRIOR_WEIGHTS)
    try:
        sim_sorted = np.empty((sim_n, n_grid))
        for i, replicate in enumerate(simulation_stream.spawn(sim_n)):
            response_stream, jitter_stream = replicate.spawn(2)
            y_sim = _simulate_response(
                family,
                sim_mu,
                phi,
                sim_w,
                np.random.default_rng(response_stream),
                weight_semantics=rows.weight_semantics,
                row_scale=row_scale,
            )
            if y_sim is None:
                break
            m_sim = ModelMetrics(model, y=y_sim, sample_weight=sim_w, _mu=sim_mu)
            qr_sim = m_sim.residuals("quantile", seed=_stream_seed(jitter_stream))
            sorted_sim = np.sort(qr_sim)
            if effective_n > _QQ_GRID:
                sim_sorted[i] = sorted_sim[grid_idx]
            else:
                sim_sorted[i] = sorted_sim
        else:
            envelope_ok = True
    except Exception:
        envelope_ok = False

    lower = median = upper = None
    if envelope_ok:
        median = _readonly(np.median(sim_sorted, axis=0))
        lower = _readonly(np.percentile(sim_sorted, 2.5, axis=0))
        upper = _readonly(np.percentile(sim_sorted, 97.5, axis=0))
    return QQEnvelope(
        theoretical=_readonly(theoretical),
        observed=_readonly(obs_grid),
        lower=lower,
        upper=upper,
        median=median,
        n_sim=int(sim_n),
        n_points=int(effective_n),
        subsampled=sim_idx is not None,
        available=envelope_ok,
    )


# ── PIT ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PITCheck:
    """The histogram of ``pit`` in equal bins, each count against its binomial band.

    ``counts`` holds each bin's rows (bin ``k`` is ``edges[k] <= pit < edges[k + 1]``, the
    last closed), ``expected`` is ``n_rows / n_bins``, and ``band_lower``, ``band_upper`` bound
    every count at once. ``local_level`` is the one-sided tail each count is tested at,
    ``alpha / (2 n_bins)`` by default; ``statistic`` the least one-sided binomial tail of any
    count, below ``local_level`` exactly when the check flags.
    """

    edges: NDArray[np.float64]
    counts: NDArray[np.int64]
    expected: float
    band_lower: float
    band_upper: float
    n_bins: int
    n_rows: int
    alpha: float
    outside: int
    flagged: bool
    statistic: float
    log_statistic: float
    level: dict[str, Any]
    replicate_log_statistics: NDArray[np.float64] | None = None
    kind: str = "pit_check"
    schema_version: int = 1

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-safe payload of lists, numbers, strings and ``None``."""
        return _json(
            {
                "kind": self.kind,
                "schema_version": self.schema_version,
                "n_bins": self.n_bins,
                "n_rows": self.n_rows,
                "alpha": self.alpha,
                **self.level,
                "edges": self.edges,
                "counts": self.counts,
                "expected": self.expected,
                "band_lower": self.band_lower,
                "band_upper": self.band_upper,
                "outside": self.outside,
                "flagged": self.flagged,
                "statistic": self.statistic,
                "log_statistic": self.log_statistic,
                "replicate_log_statistics": self.replicate_log_statistics,
            }
        )


def _pit_counts(pit: NDArray, edges: NDArray) -> NDArray[np.int64]:
    """Counts of each row of ``pit`` in the bins ``edges`` cut, the last bin closed."""
    bins = len(edges) - 1
    codes = np.minimum(np.searchsorted(edges, pit, side="right") - 1, bins - 1)
    offsets = bins * np.arange(pit.shape[0])[:, None]
    flat = np.bincount((codes + offsets).ravel(), minlength=pit.shape[0] * bins)
    return flat.reshape(pit.shape[0], bins)


def pit_check(
    rows: GLMResidualRows,
    *,
    n_bins: int = 20,
    alpha: float = 0.05,
    replicates: GLMNullReplicates | None = None,
    local_level: float | None = None,
    log: bool = False,
) -> PITCheck:
    """Return the PIT histogram of ``rows`` with a band that holds for every bin at once.

    Under the model ``pit`` is iid uniform, so each of ``n_bins`` counts is
    ``Binomial(n, 1 / n_bins)``; each is bounded at its ``alpha / (2 n_bins)`` and
    ``1 - alpha / (2 n_bins)`` quantiles, so any bin leaves with chance at most ``alpha``
    whatever the dependence between bins (Bonferroni). With ``replicates``
    (:func:`glm_null_replicates` of these rows) the per-bin tail is Barnard's over the
    replicates' statistics instead, and ``replicate_log_statistics`` holds them. A given
    ``local_level`` (with ``log``, its natural log) overrides both.
    """
    bins = int(n_bins)
    if bins < 1:
        raise ValueError(f"n_bins must be at least 1; got {n_bins!r}")
    level_alpha = _check_alpha(alpha)
    _check_replicates(replicates, rows.n_rows, "quantile")
    edges = np.linspace(0.0, 1.0, bins + 1)
    counts = _pit_counts(rows.pit[None, :], edges)[0]
    n = rows.n_rows
    p = 1.0 / bins
    replicate_logs = None
    if replicates is not None:
        simulated = _pit_counts(replicates.pit, edges)
        replicate_logs = _binomial_cell_levels(simulated, n, p, log=True)
    level = _chosen(
        local_level,
        log,
        replicate_logs,
        level_alpha / (2.0 * bins),
        level_alpha,
        replicates,
    )
    # The band and the decision read the same log tails against the same log level, so a count
    # lies outside the band exactly when it flags.
    lower, upper = bonferroni_binomial_band(n, p, cut=level.log_value, log=True)
    log_levels = _binomial_cell_levels(counts[:, None], n, p, log=True)
    count = int(np.count_nonzero(log_levels < level.log()))
    log_statistic = float(np.min(log_levels))
    return PITCheck(
        edges=_readonly(edges),
        counts=_readonly(counts, np.int64),
        expected=n / bins,
        band_lower=float(lower),
        band_upper=float(upper),
        n_bins=bins,
        n_rows=n,
        alpha=level_alpha,
        outside=count,
        flagged=count > 0,
        statistic=math.exp(log_statistic),
        log_statistic=log_statistic,
        replicate_log_statistics=None if replicate_logs is None else _readonly(replicate_logs),
        level=level.fields(),
    )


# ── Groups ────────────────────────────────────────────────────────


class _Groups(NamedTuple):
    """Each row's group, and each group's label or range, in order."""

    codes: NDArray[np.intp]
    labels: list[str] | None
    lo: NDArray[np.float64] | None
    hi: NDArray[np.float64] | None
    count: int


def _numeric(values: NDArray) -> bool:
    return np.issubdtype(values.dtype, np.number) and values.dtype.kind != "b"


def _groups(by: ArrayLike, mass: NDArray, n_bins: int, name: str) -> _Groups:
    """Equal-mass score bins of a numeric ``by``, ties kept together, or one group per level.

    Empty bins are dropped, so the groups are numbered in order of their values.
    On a numeric ``by`` with blanks, bins are named by range and blank rows form a final group.
    """
    values = np.asarray(by)
    if values.ndim != 1 or len(values) != len(mass):
        raise ValueError(f"{name} must hold one value per row: {len(mass)}")
    if _numeric(values):
        numbers = values.astype(np.float64)
        if (gap := np.isnan(numbers)).any():
            codes, bins = np.empty(0), []
            if not gap.all():
                some = _groups(numbers[~gap], mass[~gap], n_bins, name)
                codes, ends = some.codes, zip(cast(Any, some.lo), cast(Any, some.hi), strict=True)
                bins = [f"{low:.6g} to {high:.6g}" for low, high in ends]
            codes, labels = blanks_last(gap, codes, bins)
            return _Groups(codes, labels, None, None, len(labels))
        if not np.all(np.isfinite(numbers)):
            raise ValueError(
                f"{name} contains infinite values; replace or remove them, or pass the column "
                "as strings to treat each value as its own group."
            )
        raw = score_bins(numbers, mass, int(n_bins))
        filled, codes = np.unique(raw, return_inverse=True)
        lo = np.full(len(filled), np.inf)
        hi = np.full(len(filled), -np.inf)
        np.minimum.at(lo, codes, numbers)
        np.maximum.at(hi, codes, numbers)
        return _Groups(codes.astype(np.intp), None, lo, hi, len(filled))
    # ``pd.isna`` reads every missing scalar: None, NaN, NaT and pandas' nullable ``pd.NA``,
    # whose comparisons return NA rather than a truth value.
    missing = pd.isna(values)
    text = np.array(
        [_MISSING if gone else str(value) for value, gone in zip(values, missing, strict=True)],
        dtype=object,
    )
    names, codes = np.unique(text[text != _MISSING], return_inverse=True)
    codes, labels = blanks_last(text == _MISSING, codes, names)
    return _Groups(codes, labels, None, None, len(labels))


def _group_sums(codes: NDArray, values: NDArray, count: int) -> NDArray:
    """Per group, the sum of ``values``; a ``(draws, rows)`` block gives ``(draws, groups)``."""
    if values.ndim == 1:
        return np.bincount(codes, weights=values, minlength=count)
    draws = values.shape[0]
    offsets = count * np.arange(draws)[:, None]
    flat = np.bincount(
        (codes[None, :] + offsets).ravel(), weights=values.ravel(), minlength=draws * count
    )
    return flat.reshape(draws, count)


# ── Residual means by group ───────────────────────────────────────


@dataclass(frozen=True)
class ResidualBins:
    """The weighted mean quantile residual in groups of one column, with its exact band.

    Per group: ``label`` (a level) or ``lo``/``hi`` (the column's range in the bin),
    ``center`` (the column's weighted mean), ``n`` rows, ``weight`` (their total weight),
    ``mean``, ``se = sqrt(sum w^2) / sum w``, the band ``lower``/``upper`` = ``-/+ z se`` in
    which the mean lies under the model, and the residuals' 5% and 95% points ``q05``/``q95``.
    ``outside`` counts the means outside their band. ``local_level`` is the two-sided level each
    mean is tested at, ``alpha / groups`` by default; ``statistic`` the least two-sided normal
    level of any mean, ``2 Phi(-max |mean / se|)``.
    """

    name: str
    label: list[str] | None
    lo: NDArray[np.float64] | None
    hi: NDArray[np.float64] | None
    center: NDArray[np.float64] | None
    n: NDArray[np.int64]
    weight: NDArray[np.float64]
    mean: NDArray[np.float64]
    se: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    q05: NDArray[np.float64]
    q95: NDArray[np.float64]
    z: float
    alpha: float
    outside: int
    flagged: bool
    statistic: float
    log_statistic: float
    level: dict[str, Any]
    replicate_log_statistics: NDArray[np.float64] | None = None
    kind: str = "residual_bins"
    schema_version: int = 1

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-safe payload of lists, numbers, strings and ``None``."""
        return _json(
            {
                "kind": self.kind,
                "schema_version": self.schema_version,
                "name": self.name,
                "groups": {
                    "label": self.label,
                    "lo": self.lo,
                    "hi": self.hi,
                    "center": self.center,
                    "n": self.n,
                    "weight": self.weight,
                    "mean": self.mean,
                    "se": self.se,
                    "lower": self.lower,
                    "upper": self.upper,
                    "q05": self.q05,
                    "q95": self.q95,
                },
                "z": self.z,
                "alpha": self.alpha,
                **self.level,
                "outside": self.outside,
                "flagged": self.flagged,
                "statistic": self.statistic,
                "log_statistic": self.log_statistic,
                "replicate_log_statistics": self.replicate_log_statistics,
            }
        )


def residual_bins(
    rows: GLMResidualRows,
    by: ArrayLike,
    *,
    name: str,
    n_bins: int = 10,
    alpha: float = 0.05,
    replicates: GLMNullReplicates | None = None,
    local_level: float | None = None,
    log: bool = False,
) -> ResidualBins:
    """Return the mean quantile residual of ``rows`` in groups of ``by``, with exact bands.

    ``by`` holds one value per row of ``rows``: ``rows.mu`` for the residuals against the
    predicted mean, or an input column read at ``rows.index``. A numeric ``by`` is cut into
    ``n_bins`` bins of equal row count by ``score_bins``, ties kept together; any other is read
    one group per value, a missing value its own group. Under the model the residuals are iid
    ``N(0, 1)`` with known parameters, so a group's weighted mean is ``N(0, se^2)`` exactly; each
    is tested two-sided at ``alpha / groups`` (Bonferroni), or with ``replicates``
    (:func:`glm_null_replicates` of these rows) at Barnard's level over the replicates, whose
    statistics ``replicate_log_statistics`` holds. A given ``local_level`` (with ``log``, its
    natural log) overrides both, as when one level is read over several groupings at once.
    """
    level_alpha = _check_alpha(alpha)
    _check_replicates(replicates, rows.n_rows, "quantile")
    w = rows.weights
    groups = _groups(by, np.ones(rows.n_rows), n_bins, "by")
    codes, count = groups.codes, groups.count
    weight = _group_sums(codes, w, count)
    # A group's mean and standard error depend only on its weights' ratios: each is divided by
    # the power of two at its group's largest, an exact scaling that keeps every square normal.
    largest = np.zeros(count)
    np.maximum.at(largest, codes, w)
    scaled = np.ldexp(w, -np.frexp(largest)[1][codes])
    scaled_weight = _group_sums(codes, scaled, count)
    se = np.sqrt(_group_sums(codes, scaled * scaled, count)) / scaled_weight
    mean = _group_sums(codes, scaled * rows.quantile, count) / scaled_weight
    log_levels = _two_sided_normal_log_levels(mean / se)
    replicate_logs = None
    if replicates is not None:
        simulated = _group_sums(codes, scaled * replicates.quantile, count) / scaled_weight
        replicate_logs = _two_sided_normal_log_levels(np.max(np.abs(simulated / se), axis=1))
    level = _chosen(local_level, log, replicate_logs, level_alpha / count, level_alpha, replicates)
    z = _normal_critical(level)
    center = None
    if groups.labels is None:
        numbers = np.asarray(by, dtype=np.float64)
        center = _readonly(_group_sums(codes, scaled * numbers, count) / scaled_weight)
    order = np.argsort(codes, kind="stable")
    ends = np.cumsum(np.bincount(codes, minlength=count))
    q05, q95 = np.empty(count), np.empty(count)
    for k, (start, stop) in enumerate(zip(np.r_[0, ends[:-1]], ends, strict=True)):
        q05[k], q95[k] = np.quantile(rows.quantile[order[start:stop]], [0.05, 0.95])
    outside = int(np.count_nonzero(log_levels < level.log()))
    log_statistic = float(np.min(log_levels))
    return ResidualBins(
        name=str(name),
        label=groups.labels,
        lo=None if groups.lo is None else _readonly(groups.lo),
        hi=None if groups.hi is None else _readonly(groups.hi),
        center=center,
        n=_readonly(np.bincount(codes, minlength=count), np.int64),
        weight=_readonly(weight),
        mean=_readonly(mean),
        se=_readonly(se),
        lower=_readonly(-z * se),
        upper=_readonly(z * se),
        q05=_readonly(q05),
        q95=_readonly(q95),
        z=z,
        alpha=level_alpha,
        outside=outside,
        flagged=outside > 0,
        statistic=math.exp(log_statistic),
        log_statistic=log_statistic,
        replicate_log_statistics=None if replicate_logs is None else _readonly(replicate_logs),
        level=level.fields(),
    )


# ── Actual over expected ──────────────────────────────────────────


@dataclass(frozen=True)
class ActualExpectedTable:
    """Actual over expected in groups, each with an interval that holds for all at once.

    Per group: ``label`` or ``lo``/``hi``, ``center`` (the predicted mean ``expected /
    weight`` for bands of the prediction, else the column's weighted mean), ``n`` rows,
    ``weight``, ``actual = sum w y``, ``expected = sum w mu_hat``, ``ratio``, and the interval
    ``lower``/``upper`` on the ratio; a ratio over an expected total of 0 is undefined (NaN,
    ``None`` in JSON). ``interval`` names the law its level rests on:

    ``"exact_poisson"``
        Garwood's limits on ``actual``, divided by ``expected``: every total is a Poisson count.
    ``"normal"``
        ``ratio -/+ z sd / |expected|``, ``sd`` the model's standard deviation of the total: a
        Gaussian model's total is normal.
    ``"normal_approximation"``
        The same interval for any other total, whose normal law is an approximation that a group
        of few rows can miss by a wide margin.
    ``"binomial_or_normal"``
        Event counts among trials: rows exceeding a threshold (``above=``) and binomial
        model totals. Groups with event-count variance below 30 use Clopper and Pearson's
        (1934) exact binomial limits at the group's trials and mean probability; groups
        with variance 30 or more use ``"normal_approximation"``. Unequal row probabilities
        spread less than the matching binomial (Hoeffding 1956).

    The flag's level holds as stated for ``"exact_poisson"`` and ``"normal"``, is at most
    about as stated for ``"binomial_or_normal"``, and is only approximate for
    ``"normal_approximation"`` (a small group can miss it widely); with ``replicates`` it is
    Barnard's level over totals drawn from the model's law, which holds for every interval.
    ``outside`` counts groups whose interval excludes 1. ``local_level`` is the two-sided
    level each group is tested at, ``alpha / groups`` by default; ``statistic`` is the
    smallest two-sided level of any group. ``overall`` gives the totals across all rows.

    ``above`` is ``None`` for totals. With ``above=``, the table counts rows whose outcome
    strictly exceeds the threshold (``actual``) against the sum of their exceedance
    probabilities (``expected``), and ``above`` stores that scalar or ``"per_row"``.
    ``label``, ``lo``, ``hi``, ``center``, ``n`` and ``weight`` match the totals table.
    """

    name: str
    label: list[str] | None
    lo: NDArray[np.float64] | None
    hi: NDArray[np.float64] | None
    center: NDArray[np.float64]
    n: NDArray[np.int64]
    weight: NDArray[np.float64]
    actual: NDArray[np.float64]
    expected: NDArray[np.float64]
    ratio: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    interval: str
    z: float | None
    alpha: float
    overall: dict[str, float]
    outside: int
    flagged: bool
    statistic: float
    log_statistic: float
    level: dict[str, Any]
    weight_semantics: str
    replicate_log_statistics: NDArray[np.float64] | None = None
    kind: str = "actual_expected_table"
    schema_version: int = 1
    above: float | str | None = None

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-safe payload of lists, numbers, strings and ``None``."""
        return _json(
            {
                "kind": self.kind,
                "schema_version": self.schema_version,
                "name": self.name,
                "groups": {
                    "label": self.label,
                    "lo": self.lo,
                    "hi": self.hi,
                    "center": self.center,
                    "n": self.n,
                    "weight": self.weight,
                    "actual": self.actual,
                    "expected": self.expected,
                    "ratio": self.ratio,
                    "lower": self.lower,
                    "upper": self.upper,
                },
                "interval": self.interval,
                "z": self.z,
                "alpha": self.alpha,
                **self.level,
                "overall": self.overall,
                "outside": self.outside,
                "flagged": self.flagged,
                "statistic": self.statistic,
                "log_statistic": self.log_statistic,
                "replicate_log_statistics": self.replicate_log_statistics,
                "weight_semantics": self.weight_semantics,
                **({} if self.above is None else {"above": self.above}),
            }
        )


def _exact_log_levels(actual: NDArray, expected: NDArray) -> NDArray:
    """``log(2 min(P(X >= A), P(X <= A)))`` for ``X ~ Poisson(E)``, through the gamma tails.

    ``P(X >= A)`` is ``P(A, E)``, the chi-square lower tail on ``2 A`` degrees at ``2 E``, and
    ``P(X <= A)`` is ``Q(A + 1, E)``, its upper tail on ``2 A + 2``; both continue to a total
    that is not whole. A total of 0 has no lower tail.
    """
    positive = actual > 0.0
    upper = _log_chi2_tails(2.0 * expected, 2.0 * actual + 2.0)[1]
    lower = np.zeros(actual.shape)
    if np.any(positive):
        lower[positive] = _log_chi2_tails(2.0 * expected[positive], 2.0 * actual[positive])[0]
    return np.minimum(_LOG_TWO + np.minimum(lower, upper), 0.0)


#: Bisection steps of a deep Garwood limit in logs at most: each halves a bracket of ``log m``.
_GARWOOD_STEPS = 200
#: Event-count variance cutoff below which a group uses Clopper-Pearson limits (below it the normal interval flags a right model too often).
_LITTLE_VARIANCE = 30.0


def _poisson_counts(family, y: NDArray, w: NDArray, weight_semantics: str) -> bool:
    """Whether every row's ``w y`` is a Poisson count, so that every group's total is one.

    Under prior weights ``w y ~ Poisson(w mu)``, so ``w y`` must be whole, to the two roundings
    of a rate formed as a count over its weight and multiplied back. Under frequency weights a
    row is ``w`` copies of a unit-law row, so ``w`` and ``y`` must both be whole: a total such as
    ``10.5 y`` is no Poisson count.
    """
    from superglm.distributions import Poisson

    if not isinstance(family, Poisson):
        return False
    if weight_semantics == PRIOR_WEIGHTS:
        count = w * y
        return bool(np.all(np.abs(count - np.rint(count)) <= 4.0 * _U * np.abs(count)))
    if weight_semantics == FREQUENCY_WEIGHTS:
        return bool(np.all(w == np.rint(w)) and np.all(y == np.rint(y)))
    return bool(np.all(w == 1.0) and np.all(y == np.rint(y)))


def _bisect_logs(rises: Callable[[NDArray], NDArray], lo: NDArray, hi: NDArray) -> NDArray:
    """The root of ``rises``, increasing in ``x``, between ``lo`` (below 0) and ``hi`` (above)."""
    for _ in range(_GARWOOD_STEPS):
        middle = (lo + hi) / 2.0
        above = rises(middle) > 0.0
        hi, lo = np.where(above, middle, hi), np.where(above, lo, middle)
        if np.all(hi - lo <= 4.0 * _U * np.maximum(1.0, np.abs(middle))):
            break
    return (lo + hi) / 2.0


def _garwood_at(actual: NDArray, level: _Level) -> tuple[NDArray, NDArray]:
    """Garwood's limits on each total at two-sided ``level``, the same level the totals' log
    statistics are compared with.

    Level 0 excludes no mean, ``(0, inf)``. A level in float64's normal range is
    :func:`superglm.garwood_interval`'s, and level 1 meets the medians of the two gamma
    laws. Below that range the limits solve ``log P(A, m) = log(level / 2)`` and ``log Q(A + 1,
    m) = log(level / 2)`` in ``log m`` (``_log_chi2_tails``), by bisection between brackets
    that hold for every total: ``P(A, m) <= m^A / Gamma(A + 1)`` and ``P(A, A + 1) > 1/2`` for
    the lower limit, and ``Q(A + 1, A + 1/2) > 1/2`` and the gamma law's sub-gamma tail
    ``Q(a, a + sqrt(2 a L) + L) <= e^-L`` (Boucheron, Lugosi and Massart 2013, section 2.4) for
    the upper.
    """
    if level.log_value == -math.inf:
        return np.zeros(actual.shape), np.full(actual.shape, np.inf)
    if not level.deep and level.value < 1.0:
        return garwood_interval(actual, level.value)
    positive = actual > 0.0
    lower = np.zeros(actual.shape)
    if not level.deep:
        lower[positive] = special.gammaincinv(actual[positive], 0.5)
        return lower, special.gammainccinv(actual + 1.0, 0.5)
    log_half = level.log_value - _LOG_TWO
    a = actual[positive]
    lower[positive] = np.exp(
        _bisect_logs(
            lambda x: _log_chi2_tails(2.0 * np.exp(x), 2.0 * a, x + _LOG_TWO)[0] - log_half,
            (log_half + special.gammaln(a + 1.0)) / a,
            np.log(a + 1.0),
        )
    )
    shape = actual + 1.0
    upper = np.exp(
        _bisect_logs(
            lambda x: log_half - _log_chi2_tails(2.0 * np.exp(x), 2.0 * shape, x + _LOG_TWO)[1],
            np.log(actual + 0.5),
            np.log(shape + np.sqrt(-2.0 * shape * log_half) - log_half),
        )
    )
    return lower, upper


def _clopper_pearson(
    actual: NDArray, trials: NDArray, expected: NDArray, level: float
) -> tuple[NDArray, NDArray, NDArray]:
    """Return log two-sided binomial p-values and Clopper-Pearson expected-count limits.

    Evaluates ``2 min(P(N <= A), P(N >= A))`` for ``N ~ Binomial(trials, expected / trials)``
    and Clopper and Pearson's (1934) two-sided ``1 - level`` limits scaled by ``trials``.
    """
    chance = np.minimum(expected / trials, 1.0)
    some, others = np.maximum(actual, 1.0), np.maximum(trials - actual, 1.0)
    at_least = np.where(actual > 0.0, special.betainc(some, trials - actual + 1.0, chance), 1.0)
    at_most = np.where(actual < trials, special.betaincc(actual + 1.0, others, chance), 1.0)
    with np.errstate(divide="ignore"):
        levels = np.minimum(_LOG_TWO + np.log(np.minimum(at_least, at_most)), 0.0)
    tail = level / 2.0
    lower = np.where(actual > 0.0, special.betaincinv(some, trials - actual + 1.0, tail), 0.0)
    upper = np.where(actual < trials, special.betainccinv(actual + 1.0, others, tail), 1.0)
    return levels, lower * trials, upper * trials


def _table(
    family,
    density_scale,
    y: NDArray,
    mu: NDArray,
    w: NDArray,
    groups: _Groups,
    *,
    name: str,
    alpha: float,
    weight_semantics: str,
    center: NDArray | None,
    totals: NDArray | None = None,
    replicates: GLMNullReplicates | None = None,
    local_level: float | None = None,
    log: bool = False,
) -> ActualExpectedTable:
    """The table of rows ``y``, ``mu``, ``w`` (all of positive weight) in ``groups``.

    ``totals``, one ``(draws, rows)`` block of the ``replicates``' ``w y``, give the level by
    Barnard's rule; without them it is ``alpha / groups``.
    """
    from superglm.distributions import Binomial, Gaussian, Poisson

    if isinstance(family, Poisson):
        invalid = np.count_nonzero(~(np.isfinite(y) & (y >= 0.0)))
        if invalid:
            raise ValueError(
                f"a Poisson response must be a finite number at least 0; {invalid} row(s) of "
                "positive weight are missing, infinite or negative. Correct or drop them, or "
                "give them weight 0"
            )
    codes, count = groups.codes, groups.count
    mass = np.bincount(codes, weights=w, minlength=count)
    expected = np.bincount(codes, weights=w * mu, minlength=count)
    actual = np.bincount(codes, weights=w * y, minlength=count)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = actual / expected
    exact = _poisson_counts(family, y, w, weight_semantics)
    # Event counts among trials; simulated replicates still use the normal statistic.
    counted = isinstance(family, Binomial) and totals is None
    counted = counted and _poisson_counts(Poisson(), y, w, weight_semantics)
    if exact:
        log_levels = _exact_log_levels(actual, expected)
    else:
        # Under prior weights Var(w Y) = w^2 (phi / w) V(mu) = w phi V(mu); under frequency
        # weights w copies of the unit law also sum to variance w phi V(mu). Under case weights
        # one unit-law row scaled by w has variance w^2 phi V(mu).
        # A group's roots are divided by the power of two at its largest before squaring, an
        # exact scaling that keeps every square in range whatever the weights' unit, and the
        # group's standard deviation is scaled back after its square root.
        root = w * dispersion_standard_deviation(
            np.ones_like(w) if weight_semantics == CASE_WEIGHTS else w, density_scale
        )
        largest = np.zeros(count)
        np.maximum.at(largest, codes, root)
        power = np.frexp(largest)[1]
        scaled = np.ldexp(root, -power[codes])
        sd = np.ldexp(
            np.sqrt(
                np.bincount(codes, weights=scaled * scaled * family.variance(mu), minlength=count)
            ),
            power,
        )
        log_levels = _two_sided_normal_log_levels(
            _standardised(actual - expected, sd, actual, expected)
        )
    replicate_logs = None
    if totals is not None:
        simulated = _group_sums(codes, totals, count)
        if exact:
            replicate_logs = np.min(
                _exact_log_levels(simulated, np.broadcast_to(expected, simulated.shape)), axis=1
            )
        else:
            replicate_logs = _two_sided_normal_log_levels(
                np.max(np.abs(_standardised(simulated - expected, sd, simulated, expected)), axis=1)
            )
    level = _chosen(local_level, log, replicate_logs, alpha / count, alpha, replicates)
    z = None
    with np.errstate(divide="ignore", invalid="ignore"):
        if exact:
            low, high = _garwood_at(actual, level)
            lower, upper = low / expected, high / expected
        else:
            # A Gaussian expected total may be negative or 0: the half-width is over its size.
            z = _normal_critical(level)
            half_width = z * sd / np.abs(expected)
            lower, upper = ratio - half_width, ratio + half_width
            if counted:
                few = np.flatnonzero(sd * sd < _LITTLE_VARIANCE)
                log_levels[few], low, high = _clopper_pearson(
                    actual[few], mass[few], expected[few], level.value
                )
                lower[few], upper[few] = low / expected[few], high / expected[few]
    outside = int(np.count_nonzero(log_levels < level.log()))
    total_actual, total_expected = float(np.sum(w * y)), float(np.sum(w * mu))
    log_statistic = float(np.min(log_levels))
    if exact:
        interval = "exact_poisson"
    elif isinstance(family, Gaussian):
        interval = "normal"
    elif counted:
        interval = "binomial_or_normal"
    else:
        interval = "normal_approximation"
    return ActualExpectedTable(
        name=str(name),
        label=groups.labels,
        lo=None if groups.lo is None else _readonly(groups.lo),
        hi=None if groups.hi is None else _readonly(groups.hi),
        center=_readonly(expected / mass if center is None else center),
        n=_readonly(np.bincount(codes, minlength=count), np.int64),
        weight=_readonly(mass),
        actual=_readonly(actual),
        expected=_readonly(expected),
        ratio=_readonly(ratio),
        lower=_readonly(lower),
        upper=_readonly(upper),
        interval=interval,
        z=z,
        alpha=alpha,
        overall={
            "actual": total_actual,
            "expected": total_expected,
            "ratio": total_actual / total_expected if total_expected != 0.0 else math.nan,
        },
        outside=outside,
        flagged=outside > 0,
        statistic=math.exp(log_statistic),
        log_statistic=log_statistic,
        replicate_log_statistics=None if replicate_logs is None else _readonly(replicate_logs),
        level=level.fields(),
        weight_semantics=weight_semantics,
    )


def actual_expected_table(
    model: SuperGLM,
    X,
    y: ArrayLike,
    by: ArrayLike | None = None,
    *,
    name: str | None = None,
    sample_weight: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    n_bins: int = 10,
    alpha: float = 0.05,
    replicates: GLMNullReplicates | None = None,
    local_level: float | None = None,
    log: bool = False,
    above: ArrayLike | None = None,
) -> ActualExpectedTable:
    """Return actual over expected of ``model`` on rows ``X``, ``y`` in groups of ``by``.

    ``actual`` is ``sum w y`` and ``expected`` ``sum w mu_hat`` over the rows of positive
    weight, under either weight contract. With ``by`` omitted the groups are ``n_bins`` bins of
    the predicted mean holding equal weight, ties kept together (``score_bins``, as
    :func:`superglm.lift_chart` cuts them); a numeric ``by``, one value per row of ``X``, is cut
    the same way, and any other ``by`` is read one group per value. A Poisson model's interval
    is Garwood's exact one on ``actual`` where every row's total is a Poisson count; a binomial
    model's uses exact Clopper-Pearson limits where the event-count variance is below 30; every
    other total's is normal, with the model's variance of the total ``sum w phi V(mu)``: exact
    for a Gaussian model, an approximation otherwise (``ActualExpectedTable.interval`` says
    which).
    Each group is tested two-sided at ``alpha / groups`` (Bonferroni), or with ``replicates``
    (:func:`glm_null_replicates` on these rows) at Barnard's level over the replicates' totals,
    whose statistics ``replicate_log_statistics`` holds. A given ``local_level`` (with ``log``,
    its natural log) overrides both, as when one level is read over several tables at once.
    Both treat the expected totals as known.

    With ``above`` set to a scalar or one amount per row of ``X`` (aligned by position),
    the table instead counts rows whose outcome strictly exceeds the threshold (``actual``)
    against the sum of their model exceedance probabilities (``expected``) in the same
    groups; outcomes equal to the threshold are not counted. For counts, ``above=0`` counts
    positive outcomes and ``above=1`` counts outcomes of two or more. For rates (counts
    divided by prior weights), ``above=1`` tests rates above 1, whereas
    ``above=1.5 / sample_weight`` counts rows with two or more events regardless of rate
    rounding. With ``above`` set, a count model refuses outcomes that are not whole counts on
    their row (the totals table does not). Intervals follow the binomial rule above;
    ``replicates`` hold simulated totals and cannot be combined with ``above``.

    Raises
    ------
    ValueError
        If ``y`` is not one-dimensional, a weight is refused as in :func:`glm_residual_rows`,
        ``by`` does not hold one value per row, ``above`` is neither one finite amount nor one
        per row (or is a string), or ``above`` is combined with ``replicates``.
    """
    from superglm.model.input_validation import rows_of

    level_alpha = _check_alpha(alpha)
    family = getattr(model, "_distribution")
    y_input = np.asarray(y)
    if y_input.ndim != 1:
        raise ValueError("y must be one-dimensional")
    weight_semantics = model_weight_semantics(model)
    weights = _validate_diagnostic_weights(
        family, sample_weight, len(y_input), weight_semantics=weight_semantics
    )
    _check_replicates(replicates, len(weights), "totals")
    if above is not None and replicates is not None:
        raise ValueError(
            "replicates hold each row's simulated total, not whether it was above an amount; "
            "omit replicates when passing above= to test each group at alpha / groups."
        )
    metrics = model.metrics(
        X,
        np.asarray(y_input, dtype=np.float64),
        None if sample_weight is None else weights,
        offset,
    )
    weights = rows_of(model, metrics._y, weights)[1]
    kept = np.flatnonzero(weights > 0.0)
    w, mu, response = weights[kept], metrics._mu[kept], metrics._y[kept]
    center = None
    if by is None:
        groups = _groups(mu, w, n_bins, "the predicted mean")
        label = "predicted mean" if name is None else name
    else:
        values = np.asarray(by)
        if values.ndim != 1 or len(values) != len(weights):
            raise ValueError(f"by must hold one value per row: {len(weights)}")
        values = values[kept]
        groups = _groups(values, w, n_bins, "by")
        if groups.labels is None:
            center = _readonly(
                np.bincount(groups.codes, weights=w * values.astype(np.float64))
                / np.bincount(groups.codes, weights=w)
            )
        label = "by" if name is None else name
    scale, counts = likelihood_scale(model.result), w
    if above is not None:
        from superglm.distributions import Binomial
        from superglm.evaluation._law import glm_rows_above

        weight = np.bincount(groups.codes, weights=w)
        if center is None:
            center = np.bincount(groups.codes, weights=w * mu) / weight
        response, mu, shown = glm_rows_above(model, mu, response, w, above, len(weights), kept)
        family, scale = Binomial(), SimpleNamespace(phi=1.0)
        if weight_semantics == PRIOR_WEIGHTS:
            counts = np.ones(len(kept))
    table = _table(
        family,
        scale,
        response,
        mu,
        counts,
        groups,
        name=label,
        alpha=level_alpha,
        weight_semantics=weight_semantics,
        center=center,
        totals=None if replicates is None else replicates.totals[:, kept],
        replicates=replicates,
        local_level=local_level,
        log=log,
    )
    if above is None:
        return table
    return replace(table, weight=_readonly(weight), above=shown)


def _rows_table(model, rows: GLMResidualRows, *, n_bins: int, alpha: float):
    """Actual over expected in bands of the predicted mean on the rows ``rows`` read: the
    figure's calibration panel, whose rows are literal occurrences under frequency weights."""
    groups = _groups(rows.mu, rows.weights, n_bins, "the predicted mean")
    return _table(
        model._distribution,
        likelihood_scale(model.result),
        rows.y,
        rows.mu,
        rows.weights,
        groups,
        name="predicted mean",
        alpha=_check_alpha(alpha),
        weight_semantics=rows.weight_semantics,
        center=None,
    )


#: Each ``diagnostics_data`` kind and the builder behind it.
DIAGNOSTICS_KINDS = {
    "qq": "qq_check",
    "qq_envelope": "qq_envelope",
    "pit": "pit_check",
    "residuals_fitted": "residual_bins",
    "residuals_by": "residual_bins",
    "actual_expected": "actual_expected_table",
}


def _column(X, name: Any) -> NDArray:
    from superglm._frame import as_eager_frame

    frame = as_eager_frame(X)
    if name not in frame.columns:
        raise ValueError(f"covariate {name!r} is not a column of X; name one of its columns")
    return frame.column_array(name)


def diagnostics_data(
    model: SuperGLM,
    kind: str,
    X,
    y: ArrayLike,
    *,
    sample_weight: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    seed: int = 42,
    **kwargs: Any,
) -> dict[str, Any]:
    """The JSON payload of one check of ``model`` on rows ``X``, ``y``; see
    :meth:`superglm.SuperGLM.diagnostics_data`."""
    if kind not in DIAGNOSTICS_KINDS:
        raise ValueError(f"kind must be one of {sorted(DIAGNOSTICS_KINDS)}; got {kind!r}")
    covariate = kwargs.pop("covariate", None)
    if covariate is not None and kind not in {"residuals_by", "actual_expected"}:
        raise ValueError(
            f"{kind} reads no covariate; pass covariate= to residuals_by or actual_expected"
        )
    if kind == "actual_expected":
        by = None if covariate is None else _column(X, covariate)
        name = None if covariate is None else str(covariate)
        payload: Any = actual_expected_table(
            model, X, y, by, name=name, sample_weight=sample_weight, offset=offset, **kwargs
        )
    else:
        rows = glm_residual_rows(model, X, y, sample_weight=sample_weight, offset=offset, seed=seed)
        if kind == "qq":
            payload = qq_check(rows, **kwargs)
        elif kind == "qq_envelope":
            payload = qq_envelope(model, rows, seed=seed, **kwargs)
        elif kind == "pit":
            payload = pit_check(rows, **kwargs)
        elif kind == "residuals_fitted":
            kwargs.setdefault("n_bins", FITTED_BINS)
            payload = residual_bins(rows, rows.mu, name="predicted mean", **kwargs)
        else:
            if covariate is None:
                raise ValueError("residuals_by needs covariate=, the column of X to group by")
            by = _column(X, covariate)[rows.index]
            payload = residual_bins(rows, by, name=str(covariate), **kwargs)
    return {**payload.to_json(), "check": kind, "builder": DIAGNOSTICS_KINDS[kind]}


__all__ = [
    "DIAGNOSTICS_KINDS",
    "FITTED_BINS",
    "QQ_DISPLAY_POINTS",
    "ActualExpectedTable",
    "GLMNullReplicates",
    "GLMResidualRows",
    "PITCheck",
    "QQCheck",
    "QQEnvelope",
    "ResidualBins",
    "actual_expected_table",
    "diagnostics_data",
    "glm_null_replicates",
    "glm_residual_rows",
    "pit_check",
    "qq_check",
    "qq_envelope",
    "residual_bins",
]
