"""Checks of a fitted SuperGLM's predicted distribution, as data.

Each builder reads one model on one set of rows and returns a frozen payload
with ``to_json()``; nothing is held between calls. They do not import
matplotlib: :func:`superglm.plotting.diagnostics.plot_diagnostics` draws its
Q-Q and calibration panels from :func:`qq_envelope` and the actual over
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
    statistic at once (:func:`superglm.stats.equal_local_levels_band`).
``qq_envelope``
    The simulated pointwise envelope the figure draws: responses redrawn from
    the fitted law, each set's sorted residuals, and their 2.5%, 50% and 97.5%
    points at Blom's (1958) plotting positions. It is pointwise only.
``pit_check``
    The histogram of ``pit`` (Gneiting, Balabdaoui and Raftery 2007, *JRSS B*
    69(2); Czado, Gneiting and Held 2009, *Biometrics* 65(4), for counts), each
    bin's count against its binomial law, Bonferroni over bins
    (:func:`superglm.stats.bonferroni_binomial_band`). Bonferroni is valid and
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
    model's interval is Garwood's exact one on ``A = sum w y``
    (:func:`superglm.stats.garwood_interval`; Garwood 1936, *Biometrika* 28),
    divided by the expected count as for a standardised ratio (Ulm 1990, *Am.
    J. Epidemiol.* 131(2)). Every other family's is ``ratio -/+ z sd / E`` with
    ``sd^2 = sum w phi V(mu)``, the model's variance of the total: the negative
    binomial's ``V`` is ``mu + mu^2 / theta``, which is why it does not take the
    Poisson interval. Both are Bonferroni over groups and treat ``E`` as known,
    as the standardised-ratio literature does.

**Levels.** Each check flags when any point or group leaves its band, and
holds that chance to ``alpha`` for the whole check. By default the band has its
known-parameter level: the equal local levels band's, or Bonferroni's
``alpha / cells``. With parameters fitted to the same rows the fit absorbs part
of the noise and these levels are conservative (Durbin 1973). On rows held out
from the fit the fit's own noise is shared by every row, and they flag a correct
model too often, by an amount set by the ratio of held-out to fitted rows (West
1996). There a check takes ``replicates``, :func:`glm_null_replicates`, and its
level is Barnard's Monte Carlo level of its replicates' statistic
(:func:`superglm.stats.monte_carlo_level`): the holdout predictive check of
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
``"simulated"`` or ``"given"``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import scipy.linalg
import scipy.spatial
from numpy.typing import ArrayLike, NDArray
from scipy import special

from superglm._utils import occurrence_rows, score_bins
from superglm._weight_units import dispersion_standard_deviation, likelihood_scale
from superglm.solvers.dispersion import PRIOR_WEIGHTS, model_weight_semantics
from superglm.stats.bands import (
    _LOG_BELOW,
    _binomial_cell_levels,
    _frozen,
    _log_band_lower,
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
#: Order statistics a Q-Q payload sends evenly, besides the ends and those outside its band.
QQ_DISPLAY_POINTS = 800
_QQ_ENDS = 10
#: Groups of the residuals against the predicted mean.
FITTED_BINS = 30
#: The label of a group whose value is missing.
_MISSING = "(missing)"
_LOG_TWO = math.log(2.0)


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
    correct fit falls outside its own envelope. ``row_scale`` is each row's ``phi / w`` (``phi``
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
        # w Y ~ Poisson(w mu): draw on the scaled lattice and return the rate.
        if prior:
            return np.asarray(rng.poisson(lam=weights * mu), dtype=np.float64) / weights
        return np.asarray(rng.poisson(lam=mu), dtype=np.float64)

    if isinstance(family, Gaussian):
        variance = row_scale if row_scale is not None else phi / weights if prior else phi
        return rng.normal(loc=mu, scale=np.sqrt(variance))

    if isinstance(family, Gamma):
        if row_scale is not None:
            return rng.gamma(shape=1.0 / row_scale, scale=mu * row_scale)
        shape = (weights if prior else 1.0) / phi
        scale = mu * phi / (weights if prior else 1.0)
        return rng.gamma(shape=shape, scale=scale)

    if isinstance(family, NegativeBinomial):
        from scipy.stats import nbinom as nbinom_dist

        theta = family.theta
        # w Y ~ NB2(w mu, w theta) scales the size parameter and leaves the
        # success probability theta/(mu + theta) untouched.
        p_nb = theta / (mu + theta)
        n_param = weights * theta if prior else theta
        draws = nbinom_dist.rvs(n=n_param, p=p_nb, random_state=rng).astype(float)
        return draws / weights if prior else draws

    if isinstance(family, Tweedie):
        from superglm._tweedie import generate_tweedie_cpg

        if row_scale is not None:
            row_phi = row_scale
        else:
            row_phi = phi / weights if prior else np.full_like(weights, phi)
        return generate_tweedie_cpg(len(mu), mu, row_phi, family.p, rng=rng)

    if isinstance(family, Binomial):
        # As in `_quantile_residuals`: the prior likelihood's masses at y in {0, 1}
        # do not sum to one for w != 1, so no uniform PIT exists; Bernoulli(mu)
        # keeps the envelope a valid reference band.
        return rng.binomial(n=1, p=mu).astype(float)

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
) -> _DiagnosticRows:
    """Return row-level arrays honoring frequency-weight replication.

    The frequency contract, not the family, decides whether rows expand. Under
    the prior contract the weight lives in each row's marginal, which the
    quantile residual already carries, so there is nothing to expand.
    """
    n = len(y)
    if np.all(weights == 1.0):
        return _DiagnosticRows(y, mu, eta, weights, qresid, np.arange(n, dtype=np.intp))

    positive = weights > 0.0
    if weight_semantics == PRIOR_WEIGHTS:
        # A zero prior weight is an unobserved row; it leaves the plot as it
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
    from superglm.inference.metrics import ModelMetrics

    row_y = y[row_idx]
    row_mu = mu[row_idx]
    row_weights = np.ones(len(row_idx), dtype=np.float64)
    row_metrics = ModelMetrics(
        model,
        y=row_y,
        sample_weight=row_weights,
        _mu=row_mu,
    )
    row_qresid = row_metrics.residuals("quantile", seed=seed)
    return _DiagnosticRows(row_y, row_mu, eta[row_idx], row_weights, row_qresid, row_idx)


def _quantile_transform(model, y, mu, weights, seed: int) -> NDArray:
    """The quantile residuals of responses ``y`` at the fitted means ``mu``, drawn at ``seed``.

    These are the residuals ``ModelMetrics`` computes from given means, as the envelope's
    simulated sets are; a row the fit read from the likelihood past its working clip is read at
    its clipped mean here.
    """
    from superglm.inference.metrics import ModelMetrics

    metrics = ModelMetrics(model, y=y, sample_weight=weights, _mu=mu)
    metrics.__dict__["_held"] = None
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

    def transform(self, y: ArrayLike) -> NDArray[np.float64]:
        """Each of these rows' ``pit`` had its response been ``y``, read exactly as ``pit`` is.

        ``y`` holds one response per row of this set. The fitted means, weights and seed are
        these rows' own, so ``transform(self.y)`` is ``self.pit``, and a replicate's responses
        are scored as these rows are.
        """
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
    quantile = metrics.residuals("quantile", seed=observed_seed)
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
    )
    # The branch of ``_diagnostic_rows`` that reads integer frequency weights as literal rows.
    expanded = bool(
        weight_semantics != PRIOR_WEIGHTS
        and not np.all(weights == 1.0)
        and np.array_equal(weights, np.rint(weights))
    )
    if expanded:
        complete = len(found.index) == float(np.sum(weights))

        def transform(values: NDArray) -> NDArray:
            q = _quantile_transform(model, values, found.mu, found.weights, observed_seed)
            return special.ndtr(q)

    else:
        complete = True
        index = found.index

        def transform(values: NDArray) -> NDArray:
            full = np.array(input_y, dtype=np.float64)
            full[index] = values
            q = _quantile_transform(model, full, input_mu, weights, observed_seed)
            return special.ndtr(q[index])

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
        _input_eta=_readonly(input_eta),
        _input_weights=_readonly(weights),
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
    Integer frequency weights are read as literal rows, up to 100,000 of them; beyond that a
    reproducible subset of 100,000 drawn without replacement at ``seed``. These are the rows
    and the residuals :func:`superglm.plotting.diagnostics.plot_diagnostics` reads at the same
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

    ``pit`` is a read-only ``(n_draws, rows.n_rows)`` block: replicate ``b``'s ``pit`` on the
    rows :func:`glm_residual_rows` gave, each response drawn from the row's own law at the
    replicate's means and scored at the fitted means with the rows' own seed
    (:meth:`GLMResidualRows.transform`). :func:`qq_check`, :func:`pit_check` and
    :func:`residual_bins` read it. ``totals`` is a read-only ``(n_draws, input rows)`` block,
    each input row's ``w y`` in replicate ``b`` (0 at a row of weight 0), which
    :func:`actual_expected_table` reads. Each holds ``8 n_draws`` bytes per row: about 95 MB
    each at 120,000 rows and the default 99 draws.

    ``parameter_uncertainty`` says whether each replicate first drew its coefficients from the
    fit's posterior ``N(beta_hat, V)``, as a check on rows held out from the fit needs, or kept
    the fitted ones.
    """

    pit: NDArray[np.float64]
    totals: NDArray[np.float64]
    n_draws: int
    seed: int
    parameter_uncertainty: bool


def _coefficient_shifts(model, X, count: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """``count`` draws of each input row's linear predictor less its fitted value.

    The coefficients, intercept included, are drawn from ``N(beta_hat, V)``, ``V`` the fit's
    phi-scaled Bayesian covariance of its active coefficients (the one ``summary`` reads its
    standard errors from), through the principal square root, and pushed through the exact
    design of the rows block by block.
    """
    from superglm._frame import as_eager_frame
    from superglm._weight_units import coefficient_covariance
    from superglm.inference._metrics_design import EvaluationDesign
    from superglm.inference._term_covariance import _principal_root
    from superglm.inference.covariance import covariance_selected_block
    from superglm.inference.metrics import _selected_group_state
    from superglm.model.fit_state import fitted_penalty

    augmented = model._fit_inference_info["XtWX_inv_aug"]
    result = model.result
    rank_info = getattr(result, "rank_info", None)
    if rank_info is not None:
        selected = np.asarray(rank_info.selected_columns, dtype=np.intp)
    else:
        selected, _ = _selected_group_state(result, model._groups, penalty=fitted_penalty(model))
    covariance = covariance_selected_block(
        coefficient_covariance(augmented, result), np.arange(len(selected) + 1)
    )
    delta = rng.standard_normal((count, len(selected) + 1)) @ _principal_root(covariance)
    design = EvaluationDesign(
        model, as_eager_frame(X), selected, shift=getattr(augmented, "intercept_shift", None)
    )
    shifts = np.repeat(delta[:, :1], design.n, axis=1)
    for start, stop, block in design.iter_dense_chunks():
        shifts[:, start:stop] += delta[:, 1:] @ block.T
    return shifts


def _simulate_total(family, mu, phi, weights, rng, row_scale) -> NDArray:
    """One draw of each row's ``w y`` from its weighted law.

    A row of prior weight ``w`` has that law. A row of frequency weight ``w`` is ``w`` rows of
    the unit law, and the mean of ``w`` independent draws of an exponential dispersion model
    ``ED(mu, phi)`` is ``ED(mu, phi / w)`` (Jorgensen 1987, *JRSS B* 49(2), the reproductive
    property), the prior-weighted law again; so every row is drawn there. The binomial reads
    ``w y`` as ``Binomial(w, mu)`` where ``w`` is whole.
    """
    from superglm.distributions import Binomial

    if isinstance(family, Binomial) and np.array_equal(weights, np.rint(weights)):
        return rng.binomial(n=np.rint(weights).astype(np.int64), p=mu).astype(np.float64)
    drawn = _simulate_response(
        family, mu, phi, weights, rng, weight_semantics=PRIOR_WEIGHTS, row_scale=row_scale
    )
    if drawn is None:
        raise ValueError(f"{type(family).__name__} has no response simulation")
    return weights * drawn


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
    ``parameter_uncertainty`` (the default), each replicate first draws the coefficients from
    the fit's posterior ``N(beta_hat, V)`` at fixed smoothing and dispersion and pushes them to
    the rows' means; without it every replicate keeps the fitted means. Each replicate then
    draws one response per row from its law at those means and scores it at the fitted means,
    exactly as ``rows`` were scored, and draws each input row's weighted total for actual over
    expected. Pass the result as ``replicates`` to :func:`qq_check`, :func:`pit_check`,
    :func:`residual_bins` and :func:`actual_expected_table`, and each reads its level from it by
    Barnard's rule.

    On rows held out from the fit, this is the holdout predictive check (Moran, Blei and
    Ranganath 2024; Li and Huggins 2024): the fit's noise is shared by every held-out row, so
    the replicates must carry it. On the fitted rows the known-parameter levels are
    conservative and need no replicate.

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
    from superglm.distributions import clip_mu
    from superglm.links import stabilize_eta

    family, link = getattr(model, "_distribution"), getattr(model, "_link")
    density_scale = likelihood_scale(model.result)
    phi = density_scale.phi
    coefficient_stream, response_stream, total_stream = np.random.SeedSequence(seed).spawn(3)
    shifts = (
        _coefficient_shifts(model, X, count, np.random.default_rng(coefficient_stream))
        if parameter_uncertainty
        else None
    )

    weights = rows._input_weights
    kept = np.flatnonzero(weights > 0.0)
    prior = rows.weight_semantics == PRIOR_WEIGHTS
    row_scale = _row_scale(density_scale, rows.weights, prior=prior)
    total_scale = _row_scale(density_scale, weights[kept], prior=True)
    responses, totals_rng = (
        np.random.default_rng(response_stream),
        np.random.default_rng(total_stream),
    )
    pit = np.empty((count, rows.n_rows))
    totals = np.zeros((count, len(weights)))
    for b in range(count):
        eta = rows._input_eta if shifts is None else rows._input_eta + shifts[b]
        mu = clip_mu(link.inverse(stabilize_eta(eta, link)), family)
        drawn = _simulate_response(
            family,
            mu[rows.index],
            phi,
            rows.weights,
            responses,
            weight_semantics=rows.weight_semantics,
            row_scale=row_scale,
        )
        if drawn is None:
            raise ValueError(f"{type(family).__name__} has no response simulation")
        pit[b] = rows.transform(drawn)
        totals[b, kept] = _simulate_total(
            family, mu[kept], phi, weights[kept], totals_rng, total_scale
        )
    pit.setflags(write=False)
    totals.setflags(write=False)
    return GLMNullReplicates(
        pit=pit,
        totals=totals,
        n_draws=count,
        seed=int(seed),
        parameter_uncertainty=bool(parameter_uncertainty),
    )


# ── Levels ────────────────────────────────────────────────────────


class _Level(NamedTuple):
    """A band's level: the known-parameter one, or Barnard's over replicates.

    ``value`` is the level; ``log_value`` its natural log, the one the band is drawn at where
    the level lies below twice the least normal float, else ``None``.
    """

    value: float
    log_value: float | None
    source: str
    n_draws: int

    def fields(self) -> dict[str, Any]:
        deep = self.log_value is not None
        return {
            "local_level": None if deep else self.value,
            "log_local_level": self.log_value
            if deep
            else (math.log(self.value) if self.value > 0.0 else -math.inf),
            "level_source": self.source,
            "n_draws": self.n_draws,
        }

    def log(self) -> float:
        if self.log_value is not None:
            return self.log_value
        return math.log(self.value) if self.value > 0.0 else -math.inf


def _known(level: float) -> _Level:
    return _Level(level, None, "known", 0)


def _given(local_level: float, log: bool) -> _Level:
    """A level the caller set, such as one read over several checks together; with ``log``,
    its natural log."""
    value = float(local_level)
    if log:
        if not -math.inf <= value <= 0.0:
            raise ValueError(f"a log local_level must lie in [-inf, 0]; got {local_level!r}")
        return _Level(math.exp(value), value if value < math.log(_LOG_BELOW) else None, "given", 0)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"local_level must lie in [0, 1]; got {local_level!r}")
    return _Level(value, math.log(value) if 0.0 < value < _LOG_BELOW else None, "given", 0)


def _simulated(log_levels: NDArray, alpha: float, n_draws: int) -> _Level:
    """Barnard's level over replicate statistics given as natural logs, which keep their order
    below float64's range; the log is kept where the level lies below its normal range."""
    log_value = monte_carlo_level(log_levels, alpha=alpha)
    value = math.exp(log_value)
    return _Level(value, log_value if value < _LOG_BELOW else None, "simulated", n_draws)


def _chosen(
    local_level: float | None,
    log: bool,
    replicate_logs: NDArray | None,
    known: float,
    alpha: float,
    n_draws: int,
) -> _Level:
    """A given level, else Barnard's over the replicates, else the known-parameter level."""
    if local_level is not None:
        return _given(local_level, log)
    if replicate_logs is not None:
        return _simulated(replicate_logs, alpha, n_draws)
    return _known(known)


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
    statistic is tested at (``log_local_level`` its log). The check's statistic, the least
    two-sided Beta tail of any order statistic, falls below ``local_level`` exactly when it flags;
    it costs about a second at 120,000 rows and the flag does not need it, so it is not sent
    (:func:`superglm.stats.order_statistic_level` reads it from the sorted ``pit``).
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


def _evenly(positions: NDArray[np.intp], budget: int) -> NDArray[np.intp]:
    """``positions``, or ``budget`` of them evenly by rank, the first and last kept."""
    if len(positions) <= budget:
        return positions
    return positions[np.rint(np.linspace(0, len(positions) - 1, budget)).astype(np.intp)]


def _normal_band(n: int, level: _Level, alpha: float) -> tuple[NDArray, NDArray, NDArray]:
    """The band's edges on the normal scale and the Beta medians; edges below twice the least
    normal float are found in logs and mapped from their logs."""
    if level.log_value is not None:
        lower = special.ndtri_exp(_log_band_lower(n, level.log_value))
        return lower, -lower[::-1], _frozen(_stored_median(n))
    band = (
        equal_local_levels_band(n, alpha=alpha)  # cached for the process
        if level.source == "known"
        else band_at_level(n, level.value, alpha=alpha)
    )
    return special.ndtri(band.lower), special.ndtri(band.upper), band.median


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
    ``local_level`` (with ``log``, its natural log) overrides both.
    """
    level_alpha = float(alpha)
    _check_replicates(replicates, rows.n_rows, "pit")
    pit = np.sort(rows.pit)
    z = np.sort(rows.quantile)
    n = len(pit)
    if local_level is not None:
        level = _given(local_level, log)
    elif replicates is None:
        level = _known(equal_local_levels_band(n, alpha=level_alpha).local_level)
    else:
        block = np.sort(replicates.pit, axis=1)
        value = _monte_carlo_order_statistic_level(block, alpha=level_alpha)
        deep = (
            _monte_carlo_order_statistic_level(block, alpha=level_alpha, log=True)
            if value < _LOG_BELOW
            else None
        )
        level = _Level(value, deep, "simulated", replicates.n_draws)
    lower, upper, median = _normal_band(n, level, level_alpha)
    outside = (z < lower) | (z > upper)
    tails = np.r_[np.arange(min(_QQ_ENDS, n)), np.arange(max(n - _QQ_ENDS, 0), n)]
    farthest = [np.argmax(gap) for gap in (lower - z, z - upper) if np.any(gap > 0.0)]
    shown = np.r_[
        _evenly(np.flatnonzero(outside), int(max_points)), np.asarray(farthest, dtype=np.intp)
    ]
    index = np.union1d(np.union1d(_evenly(np.arange(n), int(max_points)), tails), shown)
    index = index.astype(np.intp)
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
    _check_replicates(replicates, rows.n_rows, "pit")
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
        0 if replicates is None else replicates.n_draws,
    )
    if level.log_value is not None:
        lower, upper = bonferroni_binomial_band(n, p, cut=level.log_value, log=True)
    else:
        lower, upper = bonferroni_binomial_band(n, p, cut=level.value)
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
    """
    values = np.asarray(by)
    if values.ndim != 1 or len(values) != len(mass):
        raise ValueError(f"{name} must hold one value per row: {len(mass)}")
    if _numeric(values):
        numbers = values.astype(np.float64)
        if not np.all(np.isfinite(numbers)):
            raise ValueError(
                f"{name} has missing or infinite values; fill them, or pass the column as "
                "labels to read each value as its own group"
            )
        raw = score_bins(numbers, mass, int(n_bins))
        filled, codes = np.unique(raw, return_inverse=True)
        lo = np.full(len(filled), np.inf)
        hi = np.full(len(filled), -np.inf)
        np.minimum.at(lo, codes, numbers)
        np.maximum.at(hi, codes, numbers)
        return _Groups(codes.astype(np.intp), None, lo, hi, len(filled))
    text = np.array(
        [_MISSING if value is None or value != value else str(value) for value in values],
        dtype=object,
    )
    labels, codes = np.unique(text, return_inverse=True)
    return _Groups(codes.astype(np.intp), [str(label) for label in labels], None, None, len(labels))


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
    _check_replicates(replicates, rows.n_rows, "pit")
    w = rows.weights
    groups = _groups(by, np.ones(rows.n_rows), n_bins, "by")
    codes, count = groups.codes, groups.count
    weight = _group_sums(codes, w, count)
    se = np.sqrt(_group_sums(codes, w * w, count)) / weight
    mean = _group_sums(codes, w * rows.quantile, count) / weight
    log_levels = _two_sided_normal_log_levels(mean / se)
    replicate_logs = None
    if replicates is not None:
        z_simulated = _group_sums(codes, w * special.ndtri(replicates.pit), count) / weight / se
        replicate_logs = _two_sided_normal_log_levels(np.max(np.abs(z_simulated), axis=1))
    level = _chosen(
        local_level,
        log,
        replicate_logs,
        level_alpha / count,
        level_alpha,
        0 if replicates is None else replicates.n_draws,
    )
    z = _normal_critical(level)
    center = None
    if groups.labels is None:
        numbers = np.asarray(by, dtype=np.float64)
        center = _readonly(_group_sums(codes, w * numbers, count) / weight)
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
    ``lower``/``upper`` on the ratio. ``interval`` is ``"exact_poisson"`` (Garwood's limits on
    ``actual``, divided by ``expected``) or ``"normal"`` (``ratio -/+ z sd / expected``, ``sd``
    the model's standard deviation of the total). ``outside`` counts groups whose interval
    excludes 1. ``local_level`` is the two-sided level each group is tested at, ``alpha /
    groups`` by default; ``statistic`` the least two-sided level of any group. ``overall`` is
    the totals over every row.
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
    n_draws: int = 0,
    local_level: float | None = None,
    log: bool = False,
) -> ActualExpectedTable:
    """The table of rows ``y``, ``mu``, ``w`` (all of positive weight) in ``groups``.

    ``totals``, one ``(draws, rows)`` block of replicate ``w y``, give the level by Barnard's
    rule; without them it is ``alpha / groups``.
    """
    from superglm.distributions import Poisson

    codes, count = groups.codes, groups.count
    mass = np.bincount(codes, weights=w, minlength=count)
    expected = np.bincount(codes, weights=w * mu, minlength=count)
    actual = np.bincount(codes, weights=w * y, minlength=count)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = actual / expected
    exact = isinstance(family, Poisson)
    if exact:
        log_levels = _exact_log_levels(actual, expected)
    else:
        root = w * dispersion_standard_deviation(w, density_scale)
        sd = np.sqrt(np.bincount(codes, weights=root * root * family.variance(mu), minlength=count))
        log_levels = _two_sided_normal_log_levels((actual - expected) / sd)
    replicate_logs = None
    if totals is not None:
        simulated = _group_sums(codes, totals, count)
        if exact:
            replicate_logs = np.min(
                _exact_log_levels(simulated, np.broadcast_to(expected, simulated.shape)), axis=1
            )
        else:
            replicate_logs = _two_sided_normal_log_levels(
                np.max(np.abs(simulated - expected) / sd, axis=1)
            )
    level = _chosen(local_level, log, replicate_logs, alpha / count, alpha, n_draws)
    z = None
    if exact:
        low, high = garwood_interval(actual, level.value)
        lower, upper = low / expected, high / expected
    else:
        z = _normal_critical(level)
        lower, upper = ratio - z * sd / expected, ratio + z * sd / expected
    outside = int(np.count_nonzero(log_levels < level.log()))
    total_actual, total_expected = float(np.sum(w * y)), float(np.sum(w * mu))
    log_statistic = float(np.min(log_levels))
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
        interval="exact_poisson" if exact else "normal",
        z=z,
        alpha=alpha,
        overall={
            "actual": total_actual,
            "expected": total_expected,
            "ratio": total_actual / total_expected,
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
) -> ActualExpectedTable:
    """Return actual over expected of ``model`` on rows ``X``, ``y`` in groups of ``by``.

    ``actual`` is ``sum w y`` and ``expected`` ``sum w mu_hat`` over the rows of positive
    weight, under either weight contract. With ``by`` omitted the groups are ``n_bins`` bins of
    the predicted mean holding equal weight, ties kept together (``score_bins``, as
    :func:`superglm.lift_chart` cuts them); a numeric ``by``, one value per row of ``X``, is cut
    the same way, and any other ``by`` is read one group per value. A Poisson model's interval
    is Garwood's exact one on ``actual`` (a fractional total needs no rounding); every other
    family's is normal, with the model's variance of the total ``sum w phi V(mu)``. Each group
    is tested two-sided at ``alpha / groups`` (Bonferroni), or with ``replicates``
    (:func:`glm_null_replicates` on these rows) at Barnard's level over the replicates' totals,
    whose statistics ``replicate_log_statistics`` holds. A given ``local_level`` (with ``log``,
    its natural log) overrides both, as when one level is read over several tables at once.
    Both treat the expected totals as known.

    Raises
    ------
    ValueError
        If ``y`` is not one-dimensional, a weight is refused as in :func:`glm_residual_rows`, or
        ``by`` does not hold one value per row.
    """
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
    metrics = model.metrics(
        X,
        np.asarray(y_input, dtype=np.float64),
        None if sample_weight is None else weights,
        None if offset is None else np.asarray(offset, dtype=np.float64),
    )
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
    return _table(
        family,
        likelihood_scale(model.result),
        response,
        mu,
        w,
        groups,
        name=label,
        alpha=level_alpha,
        weight_semantics=weight_semantics,
        center=center,
        totals=None if replicates is None else replicates.totals[:, kept],
        n_draws=0 if replicates is None else replicates.n_draws,
        local_level=local_level,
        log=log,
    )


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
