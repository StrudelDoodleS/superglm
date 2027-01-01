"""One adapter from any fitted model, or stored predictions, to the rows a mean check reads.

:class:`Forecast` is one tagged value with three kinds, built in one place
(:func:`as_forecast`), so every chart in :mod:`superglm.evaluation` is written once:

``"mean"``
    Predicted means passed as arrays, with an optional ``sampler`` that redraws the outcomes.
    This is the pricing pipeline's route for stored predictions.
``"law"``
    A :class:`~superglm.SuperGLM`'s family law at its fitted dispersion, or a
    :class:`~superglm.SuperLSS`'s family at each row's fitted parameters.
``"spliced"``
    A :class:`~superglm.Splice`'s mean and its quantile function.

**Weights.** Every mean check averages per unit of weight, ``sum w L / sum w``: Wuthrich's
(2026, section 2.2) exposure-weighted measure ``Q``, under which an insurer's book is
self-financing. The weight is the sample weight times ``exposure``. An offset is never read as
exposure: a count model fitted with ``offset=log(e)`` passes ``exposure=e``, and its outcomes
and predictions are then read per unit of ``e``. A prior weight enters each row's law (a rate
with precision ``w``); a frequency weight stands for that many identical rows, so a frequency
weight of 3 equals three copies of the row. The forecast records which reading it used.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from superglm.evaluation._bregman import BregmanScore, bregman_score

ForecastKind = Literal["mean", "law", "spliced"]
WeightReading = Literal["prior", "frequency", "case"]
#: Where a forecast's redraws come from: the model's own law, a holdout predictive check
#: (the fit's posterior pushed to the rows, then the law), or a caller's sampler.
SamplerSource = Literal["model_law", "holdout_predictive", "supplied"]
#: Draws one outcome per retained row, per unit of exposure, from a generator.
Sampler = Callable[[np.random.Generator], NDArray[np.float64]]
#: Uniforms that drive a quantile draw stay this far inside (0, 1).
_UNIFORM_MARGIN = 1.0e-12
#: Occurrences one quantile call draws at a time, when frequency weights count repeated rows.
_OCCURRENCE_BLOCK = 1 << 18


@dataclass(frozen=True, eq=False)
class Forecast:
    """Predicted means, outcomes and weights of the rows a mean check reads.

    Build one with :meth:`from_model` or :meth:`from_arrays`; :func:`~superglm.mean_reliability`
    and :func:`~superglm.compare` also build one themselves from a model or arrays.

    Attributes
    ----------
    kind : {"mean", "law", "spliced"}
        Where the predictions came from: arrays, a family law, or a splice.
    mean : ndarray
        The predicted mean of each retained row, per unit of exposure.
    response : ndarray
        The observed outcome of each retained row, per unit of exposure.
    weight : ndarray
        Each retained row's weight in every average: the sample weight times the exposure.
    mass : ndarray
        How many identical rows each retained row stands for: its frequency weight, or 1
        under prior weights.
    positions : ndarray
        The retained rows' positions among the input rows; a row of zero weight is left out.
    n_input : int
        The number of input rows.
    weight_reading : {"prior", "frequency"}
        How the sample weight was read.
    unit : str
        What one unit of weight is, for labels: ``"per unit of sample weight"``, ``"per unit
        of exposure"``, ``"per unit of sample weight times exposure"`` or ``"per row"``.
    default_score : BregmanScore
        The score the model's family suggests: Poisson deviance for counts, Gamma deviance
        for positive amounts, the Tweedie deviance at the model's power, and squared error
        for a family whose outcomes can be negative or for any other.
    source : str
        ``"SuperGLM"``, ``"SuperLSS"``, ``"Splice"`` or ``"arrays"``.
    sampler : callable or None
        ``sampler(rng)`` draws one outcome per retained row, per unit of exposure, from the
        law the forecast was built from (``None`` when there is no law to draw from). It
        reads that law as it was then, so refitting the model later does not change it.
    exposure : ndarray or None
        Each retained row's exposure, when one was given.
    sampler_note : str or None
        Why a model's law has no sampler here, such as a binomial law under weights that are
        not whole numbers of trials, or a family with no quantile function; the mean checks
        still run, without a band.
    sampler_source : {"model_law", "holdout_predictive", "supplied"}
        What ``sampler`` draws from, which a band built from it names: the model's own law
        (:meth:`from_model`), a caller's sampler (:meth:`from_arrays`), or what
        :meth:`with_sampler` says.
    """

    kind: ForecastKind
    mean: NDArray[np.float64]
    response: NDArray[np.float64]
    weight: NDArray[np.float64]
    mass: NDArray[np.float64]
    positions: NDArray[np.intp]
    n_input: int
    weight_reading: WeightReading
    unit: str
    default_score: BregmanScore
    source: str
    sampler: Sampler | None = None
    exposure: NDArray[np.float64] | None = None
    sampler_note: str | None = None
    sampler_source: SamplerSource = "model_law"

    @property
    def n_rows(self) -> int:
        """The rows the forecast stands for: its frequency masses summed."""
        return int(round(float(np.sum(self.mass))))

    def with_sampler(self, sampler: Sampler, *, source: SamplerSource) -> Forecast:
        """This forecast with ``sampler`` in place of its own, named ``source``.

        ``sampler(rng)`` draws one outcome per retained row, per unit of exposure, as the
        forecast's own ``sampler`` field does. A band built from it names ``source``, such as
        ``"holdout_predictive"`` for redraws at the fit's posterior draws rather than at its
        estimates. A sampler that changes with each call is read by one chart only.

        Examples
        --------
        >>> import numpy as np
        >>> from superglm.evaluation import Forecast
        >>> f = Forecast.from_arrays([1.0, 2.0], [1.0, 3.0])
        >>> f.with_sampler(lambda rng: rng.poisson(f.mean), source="model_law").sampler_source
        'model_law'
        """
        if source not in ("model_law", "holdout_predictive", "supplied"):
            raise ValueError(
                f"source must be 'model_law', 'holdout_predictive' or 'supplied'; got {source!r}"
            )
        return dataclasses.replace(self, sampler=sampler, sampler_note=None, sampler_source=source)

    @classmethod
    def from_arrays(
        cls,
        mean: Any,
        y: Any,
        *,
        sample_weight: Any = None,
        exposure: Any = None,
        weight_semantics: WeightReading = "prior",
        sampler: Callable[[np.random.Generator], Any] | None = None,
        score: str | float | None = None,
    ) -> Forecast:
        """A forecast of stored predictions.

        Parameters
        ----------
        mean : array-like of shape (n,)
            The predicted mean of each row, on the scale of ``y``.
        y : array-like of shape (n,)
            The observed outcomes.
        sample_weight : array-like of shape (n,), optional
            Each row's weight, read as ``weight_semantics`` says. Rows of weight zero are
            left out.
        exposure : array-like of shape (n,), optional
            Each row's exposure. ``mean`` and ``y`` are then read per unit of exposure and
            the exposure joins the weight.
        weight_semantics : {"prior", "frequency", "case"}, default "prior"
            ``"frequency"`` reads each weight as a count of identical rows.
        sampler : callable, optional
            ``sampler(rng)`` returns one redrawn outcome per input row, on the scale of
            ``y``, from the law the predictions claim. Without it a check that needs
            redraws (a mean reliability band) asks for ``replicates``.
        score : str or float, optional
            The default score, as :func:`superglm.mean_reliability` reads ``score``;
            squared error when omitted.

        Returns
        -------
        Forecast
            A forecast of kind ``"mean"``.

        Examples
        --------
        >>> import numpy as np
        >>> from superglm.evaluation import Forecast
        >>> f = Forecast.from_arrays([0.1, 0.2, 0.4], [0.0, 1.0, 0.0], exposure=[1.0, 0.5, 1.0])
        >>> f.response.tolist(), f.unit
        ([0.0, 2.0, 0.0], 'per unit of exposure')
        """
        predicted = _vector("mean", mean)
        n = len(predicted)
        response = _vector("y", y, n)
        weights = _weights(sample_weight, n, weight_semantics)
        positions = np.flatnonzero(weights > 0.0)
        exposure_values = _exposure(exposure, n, positions)
        draw = None
        if sampler is not None:
            draw = _input_sampler(sampler, n, positions, exposure_values)
        return _assemble(
            "mean",
            predicted,
            response,
            weights,
            exposure_values,
            weight_semantics,
            positions,
            sample_weight is not None,
            BregmanScore(0.0) if score is None else bregman_score(score),
            "arrays",
            draw,
            sampler_source="supplied",
        )

    @classmethod
    def from_model(
        cls,
        model: Any,
        X: Any,
        y: Any,
        *,
        sample_weight: Any = None,
        exposure: Any = None,
        offset: Any = None,
        offsets: Mapping[str, Any] | None = None,
        censored: Any = None,
    ) -> Forecast:
        """A forecast of a fitted model on rows ``X`` with outcomes ``y``.

        Parameters
        ----------
        model : SuperGLM, SuperLSS or Splice
            A fitted model. A SuperGLM gives its family law at the fitted dispersion; a
            SuperLSS its family at each row's fitted parameters, read through its quantile
            function; a Splice its mean and quantile function.
        X : DataFrame
            The rows to predict.
        y : array-like of shape (n,)
            The observed outcomes, on the model's response scale.
        sample_weight : array-like of shape (n,), optional
            Read under the model's declared weight semantics.
        exposure : array-like of shape (n,), optional
            Each row's exposure: outcomes and predictions are read per unit of it, and it
            joins the weight. Pass it for a count model fitted with ``offset=log(e)``; an
            offset is never read as exposure.
        offset : array-like, optional
            A SuperGLM's prediction offset.
        offsets : mapping, optional
            A SuperLSS's or Splice's prediction offsets, as their ``predict`` takes them.
        censored : array-like, optional
            A SuperLSS's censoring flags, as its ``fit`` takes them. A censored row's outcome
            is not a draw of the model's mean, so any censored row is refused. Without them, a
            SuperLSS fitted with truncated or censored rows warns that every row is read as
            complete.

        Returns
        -------
        Forecast
            A forecast of kind ``"law"`` or ``"spliced"``.

        Raises
        ------
        ValueError
            When a row has no finite predicted mean, a row is censored, or the model is not
            fitted. The message says which rows and what to do.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> from superglm import SuperGLM, Categorical
        >>> from superglm.evaluation import Forecast
        >>> rng = np.random.default_rng(0)
        >>> X = pd.DataFrame({"g": rng.choice(["a", "b"], 200)})
        >>> y = rng.poisson(np.where(X["g"] == "a", 0.1, 0.3)).astype(float)
        >>> glm = SuperGLM(family="poisson", features={"g": Categorical()}).fit(X, y)
        >>> f = Forecast.from_model(glm, X, y)
        >>> f.kind, f.default_score.name
        ('law', 'poisson')
        """
        _warn_unread_bounds(model, "Forecast.from_model", censored, stacklevel=2)
        return _model_forecast(model, X, y, sample_weight, exposure, offset, offsets, censored)


def _model_forecast(
    model: Any,
    X: Any,
    y: Any,
    sample_weight: Any,
    exposure: Any,
    offset: Any,
    offsets: Mapping[str, Any] | None,
    censored: Any,
) -> Forecast:
    """:meth:`Forecast.from_model` without its bounded-fit warning, for callers that warn."""
    from superglm.distributional.api import SuperLSS
    from superglm.distributional.model import DenseDistributionalModel
    from superglm.distributional.splice import Splice
    from superglm.model.api import SuperGLM

    if isinstance(model, SuperGLM):
        if offsets is not None or censored is not None:
            raise ValueError(
                "a SuperGLM takes one prediction offset as offset=; offsets= and censored= "
                "are for SuperLSS and Splice models"
            )
        return _glm_forecast(model, X, y, sample_weight, exposure, offset)
    if isinstance(model, SuperLSS | DenseDistributionalModel):
        if offset is not None:
            raise ValueError("a SuperLSS takes its prediction offsets as offsets={parameter: ...}")
        fitted = model._require_fitted() if isinstance(model, SuperLSS) else model
        return _lss_forecast(fitted, X, y, sample_weight, exposure, offsets, censored)
    if isinstance(model, Splice):
        if offset is not None or censored is not None:
            raise ValueError("a Splice takes its prediction offsets as offsets= and no censored=")
        return _splice_forecast(model, X, y, sample_weight, exposure, offsets)
    raise TypeError(
        f"cannot read a forecast from {type(model).__name__}; pass a fitted SuperGLM, "
        "SuperLSS or Splice, a Forecast, or an array of predicted means"
    )


def _warn_unread_bounds(model: Any, method: str, censored: Any, *, stacklevel: int) -> None:
    """Warn when ``model`` is a SuperLSS fitted with truncated or censored rows and no
    censoring flags are given: a mean check reads every row as a complete draw of the law.
    ``stacklevel`` counts from the caller's frame, as if the caller warned itself."""
    from superglm.distributional.api import SuperLSS, warn_bounds_unread
    from superglm.distributional.model import DenseDistributionalModel

    if censored is not None or not isinstance(model, SuperLSS | DenseDistributionalModel):
        return
    warn_bounds_unread(
        model._require_fitted() if isinstance(model, SuperLSS) else model,
        method,
        stacklevel=stacklevel + 1,
        takes_bounds=False,
        subject="this model",
        remedy="pass censored= with the rows' flags to have the censored ones named and give "
        "them weight zero, and read a truncated sample's result with that in mind",
    )


def as_forecast(
    source: Any,
    X: Any = None,
    y: Any = None,
    *,
    sample_weight: Any = None,
    exposure: Any = None,
    offset: Any = None,
    offsets: Mapping[str, Any] | None = None,
    censored: Any = None,
    sampler: Callable[[np.random.Generator], Any] | None = None,
    weight_semantics: WeightReading = "prior",
) -> Forecast:
    """Read ``source`` (a fitted model, a :class:`Forecast` or predicted means) as a forecast.

    The one place every mean check builds its rows: a Forecast passes through, an array goes
    to :meth:`Forecast.from_arrays` and a fitted model to :meth:`Forecast.from_model`.

    Parameters
    ----------
    source : SuperGLM, SuperLSS, Splice, Forecast or array-like
        What to read.
    X, y : optional
        The rows and their outcomes; neither is passed with a Forecast, and ``X`` is not
        passed with an array.
    sample_weight, exposure, offset, offsets, censored, sampler, weight_semantics : optional
        As :meth:`Forecast.from_model` and :meth:`Forecast.from_arrays` read them.

    Returns
    -------
    Forecast

    Raises
    ------
    ValueError
        When an argument does not fit ``source``, such as an offset with stored predictions.

    Examples
    --------
    >>> from superglm.evaluation import as_forecast
    >>> as_forecast([0.5, 1.5], None, [1.0, 1.0]).source
    'arrays'
    """
    _warn_unread_bounds(source, "as_forecast", censored, stacklevel=2)
    return _read_forecast(
        source,
        X,
        y,
        sample_weight=sample_weight,
        exposure=exposure,
        offset=offset,
        offsets=offsets,
        censored=censored,
        sampler=sampler,
        weight_semantics=weight_semantics,
    )


def _read_forecast(
    source: Any,
    X: Any = None,
    y: Any = None,
    *,
    sample_weight: Any = None,
    exposure: Any = None,
    offset: Any = None,
    offsets: Mapping[str, Any] | None = None,
    censored: Any = None,
    sampler: Callable[[np.random.Generator], Any] | None = None,
    weight_semantics: WeightReading = "prior",
) -> Forecast:
    """:func:`as_forecast` without its bounded-fit warning, for callers that warn."""
    if isinstance(source, Forecast):
        given = [
            name
            for name, value in (
                ("X", X),
                ("y", y),
                ("sample_weight", sample_weight),
                ("exposure", exposure),
                ("offset", offset),
                ("offsets", offsets),
                ("censored", censored),
                ("sampler", sampler),
            )
            if value is not None
        ]
        if given:
            raise ValueError(
                f"a Forecast already holds its rows, so {', '.join(given)} cannot be passed with it"
            )
        return source
    if y is None:
        raise ValueError("y, the observed outcomes, is required with a model or predicted means")
    if not hasattr(source, "predict"):
        if X is not None:
            raise ValueError("predicted means need no X; pass X=None with an array of means")
        if offset is not None or offsets is not None or censored is not None:
            raise ValueError("offsets and censoring belong to a model, not to stored predictions")
        return Forecast.from_arrays(
            source,
            y,
            sample_weight=sample_weight,
            exposure=exposure,
            weight_semantics=weight_semantics,
            sampler=sampler,
        )
    if sampler is not None:
        raise ValueError("a model draws from its own law; sampler= is for stored predictions")
    return _model_forecast(source, X, y, sample_weight, exposure, offset, offsets, censored)


# --------------------------------------------------------------------------- #
# Shared assembly
# --------------------------------------------------------------------------- #


def _vector(name: str, value: Any, n: int | None = None) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or (n is not None and len(array) != n):
        expected = "a one-dimensional array" if n is None else f"one value per row ({n})"
        raise ValueError(f"{name} must be {expected}")
    return array


def _weights(sample_weight: Any, n: int, semantics: str) -> NDArray[np.float64]:
    if semantics not in ("prior", "frequency", "case"):
        raise ValueError("weight_semantics must be 'prior', 'frequency', or 'case'")
    if sample_weight is None:
        return np.ones(n, dtype=np.float64)
    weights = _vector("sample_weight", sample_weight, n)
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0) or not np.any(weights > 0.0):
        raise ValueError("sample_weight must be finite and nonnegative, with a positive row")
    return weights


def _exposure(exposure: Any, n: int, positions: NDArray[np.intp]) -> NDArray[np.float64] | None:
    """Each input row's exposure; only the retained rows' values are read or checked."""
    if exposure is None:
        return None
    values = _vector("exposure", exposure, n)
    kept = values[positions]
    if not np.all(np.isfinite(kept) & (kept > 0.0)):
        bad = int(np.count_nonzero(~(np.isfinite(kept) & (kept > 0.0))))
        raise ValueError(
            f"exposure must be positive and finite on every row of positive weight; {bad} rows "
            "are not, and a row with no exposure has no rate: give those rows weight zero"
        )
    return values


def _unit(weighted: bool, exposed: bool) -> str:
    if weighted and exposed:
        return "per unit of sample weight times exposure"
    if exposed:
        return "per unit of exposure"
    return "per unit of sample weight" if weighted else "per row"


def _assemble(
    kind: ForecastKind,
    mean: NDArray[np.float64],
    response: NDArray[np.float64],
    weights: NDArray[np.float64],
    exposure: NDArray[np.float64] | None,
    semantics: str,
    positions: NDArray[np.intp],
    weighted: bool,
    score: BregmanScore,
    source: str,
    sampler: Sampler | None,
    sampler_note: str | None = None,
    *,
    sampler_source: SamplerSource = "model_law",
) -> Forecast:
    """The one place a forecast is built: retained rows, rates and weights."""
    n_input = len(mean)
    kept_mean = mean[positions]
    missing = ~np.isfinite(kept_mean)
    if np.any(missing):
        first = int(positions[np.flatnonzero(missing)[0]])
        raise ValueError(
            f"{int(np.count_nonzero(missing))} rows have no finite predicted mean (first: row "
            f"{first}); a law without a finite mean has no mean to check, so read its quantile "
            "or exceedance checks instead, or give those rows weight zero"
        )
    response = response[positions]
    if not np.all(np.isfinite(response)):
        raise ValueError("every retained outcome must be finite")
    weight = weights[positions]
    mass = weight if semantics == "frequency" else np.ones(len(positions))
    scale = None
    if exposure is not None:
        scale = exposure[positions]
        kept_mean = kept_mean / scale
        response = response / scale
        weight = weight * scale
    weight_reading: WeightReading = (
        "frequency" if semantics == "frequency" else ("case" if semantics == "case" else "prior")
    )
    return Forecast(
        kind=kind,
        mean=kept_mean,
        response=response,
        weight=weight,
        mass=mass,
        positions=positions,
        n_input=n_input,
        weight_reading=weight_reading,
        unit=_unit(weighted, exposure is not None),
        default_score=score,
        source=source,
        sampler=sampler,
        exposure=scale,
        sampler_note=sampler_note,
        sampler_source=sampler_source,
    )


def _input_sampler(
    sampler: Callable[[np.random.Generator], Any],
    n: int,
    positions: NDArray[np.intp],
    exposure: NDArray[np.float64] | None,
) -> Sampler:
    """Wrap a caller's sampler of input rows into one of retained rows per unit of exposure."""
    scale = None if exposure is None else exposure[positions]

    def draw(rng: np.random.Generator) -> NDArray[np.float64]:
        values = _vector("the sampler's draw", sampler(rng), n)[positions]
        return values if scale is None else values / scale

    return draw


def _scaled(draw: Sampler, scale: NDArray[np.float64] | None) -> Sampler:
    if scale is None:
        return draw
    return lambda rng: draw(rng) / scale


# --------------------------------------------------------------------------- #
# SuperGLM: the family law at the fitted dispersion
# --------------------------------------------------------------------------- #


def _generated(draw: Callable[..., Any], *parameters: Any) -> Any:
    """``draw(*parameters)``, one of NumPy's generator methods. Parameters it refuses, such as a
    Poisson rate past the largest it draws or a binomial chance that is NaN, are a law it cannot
    represent: ``UnrepresentableLawError``, which a band reads as rows it cannot redraw, as it
    reads a draw that is not finite."""
    from superglm.distributional.kernels._common import UnrepresentableLawError

    try:
        return draw(*parameters)
    except ValueError as refused:
        raise UnrepresentableLawError(
            f"NumPy draws no {draw.__name__} here: {refused}"
        ) from refused


def _glm_law_sampler(
    family: Any, mu: NDArray[np.float64], precision: NDArray[np.float64], phi: float
) -> Sampler:
    """Draws from each row's exponential-dispersion law ``ED(mu, phi / w)``.

    Under prior weights ``w`` is the row's precision; under frequency weights the row's
    outcome is the mean of ``w`` independent identical rows, which is the same law: the mean
    of ``w`` Poisson, gamma, Gaussian, Tweedie or binomial outcomes of one mean and dispersion
    ``phi`` has that mean and dispersion ``phi / w``. The negative binomial is not of this
    kind: the mean of ``w`` draws of ``NB(mu, theta)`` is ``NB(w mu, w theta) / w``, which is
    what it draws.
    """
    from superglm.distributions import (
        Binomial,
        Gamma,
        Gaussian,
        NegativeBinomial,
        Poisson,
        Tweedie,
    )

    if isinstance(family, Poisson):
        return lambda rng: _generated(rng.poisson, mu * precision) / precision
    if isinstance(family, Gaussian):
        # A row with no spread draws ``mu + 0 z``: the point mass at its mean.
        spread = np.sqrt(phi / precision)
        return lambda rng: mu + spread * rng.standard_normal(len(mu))
    if isinstance(family, Gamma):
        with np.errstate(divide="ignore", over="ignore"):
            return _gamma_sampler(mu, precision / phi)
    if isinstance(family, Tweedie):
        return _tweedie_sampler(mu, precision, phi, float(family.p))
    if isinstance(family, Binomial):
        trials = np.rint(precision)
        if not np.array_equal(trials, precision):
            raise ValueError(
                "a binomial law draws whole numbers of trials, and these weights are not whole; "
                "pass replicates= with outcomes drawn under the law you claim"
            )
        return lambda rng: _generated(rng.binomial, trials.astype(np.int64), mu) / trials
    if isinstance(family, NegativeBinomial):
        return _negative_binomial_sampler(mu, np.full(len(mu), float(family.theta)), precision)
    raise ValueError(
        f"no law to draw from for a {type(family).__name__} SuperGLM; pass replicates="
    )


def _gamma_sampler(mean: NDArray[np.float64], shape: NDArray[np.float64]) -> Sampler:
    """Draws ``Gamma(shape, mean / shape)`` per row. A row of infinite shape (dispersion 0, an
    exact fit) has no spread and draws its mean, the law's limit, as the null replicates do."""
    live = np.isfinite(shape)
    live_shape = shape[live]
    live_scale = mean[live] / live_shape

    def draw(rng: np.random.Generator) -> NDArray[np.float64]:
        drawn = mean.copy()
        drawn[live] = _generated(rng.gamma, live_shape, live_scale)
        return drawn

    return draw


def _tweedie_sampler(
    mu: NDArray[np.float64], precision: NDArray[np.float64], phi: float, p: float
) -> Sampler:
    """Draws ``Tw_p(mu, phi / w)`` as a Poisson count of gamma claims.

    A row whose Poisson rate passes the largest the generator draws (infinite at dispersion 0)
    draws the gamma of the same mean and variance, of shape ``k = w mu^(2 - p) / phi``. Its
    skewness ``2 / sqrt(k)`` misses the Tweedie's ``p / sqrt(k)`` by ``(2 - p) / sqrt(k)``,
    below ``3.3e-10`` past that rate, near the small-dispersion limit (a normal; Jorgensen
    1987b) and the ``p -> 2`` limit (a gamma) alike, where a normal would miss by ``p /
    sqrt(k)``. At dispersion 0 the limit is the point mass at ``mu``.
    """
    from superglm._tweedie import _POISSON_LAM_MAX

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        rate = precision * np.power(mu, 2.0 - p) / (phi * (2.0 - p))
        limit_shape = (2.0 - p) * rate
    counted = rate <= _POISSON_LAM_MAX
    limiting = ~counted
    counted_rate = rate[counted]
    claim_shape = (2.0 - p) / (p - 1.0)
    claim_scale = phi * (p - 1.0) * np.power(mu[counted], p - 1.0) / precision[counted]
    limit = _gamma_sampler(mu[limiting], limit_shape[limiting])

    def tweedie(rng: np.random.Generator) -> NDArray[np.float64]:
        drawn = mu.copy()
        claims = _generated(rng.poisson, counted_rate)
        drawn[counted] = _generated(rng.gamma, claims * claim_shape, claim_scale)
        if np.any(limiting):
            drawn[limiting] = limit(rng)
        return drawn

    return tweedie


def _glm_score(family: Any) -> BregmanScore:
    from superglm.distributions import Gamma, NegativeBinomial, Poisson, Tweedie

    if isinstance(family, Poisson | NegativeBinomial):
        return BregmanScore(1.0)
    if isinstance(family, Gamma):
        return BregmanScore(2.0)
    if isinstance(family, Tweedie):
        return BregmanScore(float(family.p))
    return BregmanScore(0.0)


def _glm_forecast(
    model: Any, X: Any, y: Any, sample_weight: Any, exposure: Any, offset: Any
) -> Forecast:
    from superglm._frame import as_eager_frame
    from superglm._utils import contract_weights
    from superglm._weight_units import likelihood_scale
    from superglm.distributions import Binomial, NegativeBinomial
    from superglm.model.input_validation import refuse_shares_without_trials
    from superglm.solvers.dispersion import model_weight_semantics

    if getattr(model, "result", None) is None:
        raise ValueError("the SuperGLM is not fitted; call fit() or fit_reml() first")
    family = model._distribution
    semantics = model_weight_semantics(model)
    n = len(as_eager_frame(X))
    response = _vector("y", y, n)
    weights = contract_weights(sample_weight, n, family=family, weight_semantics=semantics)
    positions = np.flatnonzero(weights > 0.0)
    exposure_values = _exposure(exposure, n, positions)
    rows, kept_offset = _retained_glm_rows(X, offset, n, positions)
    kept = np.asarray(model.predict(rows, kept_offset), dtype=np.float64)
    mean = np.full(n, np.nan)
    mean[positions] = kept
    rate = _log_link_rate(model, rows, kept_offset, _kept(exposure_values, positions))
    precision = (
        np.ones(len(positions), dtype=np.float64) if semantics == "case" else weights[positions]
    )
    sampler = note = None
    if (
        isinstance(family, NegativeBinomial)
        and semantics == "prior"
        and not np.all(precision == 1.0)
    ):
        note = (
            "a negative binomial law under prior weights other than 1 has no generator here; "
            "pass replicates= with outcomes drawn under the law you claim"
        )
    elif np.all(np.isfinite(kept)):
        phi = float(likelihood_scale(model.result).phi)
        try:
            if isinstance(family, Binomial):
                refuse_shares_without_trials(response, weights, semantics)
            draw = _glm_law_sampler(family, kept, precision, phi)
        except ValueError as error:
            note = str(error)
        else:
            sampler = _scaled(draw, _kept(exposure_values, positions))
    forecast = _assemble(
        "law",
        mean,
        response,
        weights,
        exposure_values,
        semantics,
        positions,
        sample_weight is not None,
        _glm_score(family),
        "SuperGLM",
        sampler,
        note,
    )
    if rate is None:
        return forecast
    return dataclasses.replace(forecast, mean=rate)


def _retained_glm_rows(X: Any, offset: Any, n: int, positions: NDArray[np.intp]) -> tuple[Any, Any]:
    """The rows of positive weight and their offset, so a row of weight zero is never
    predicted: its unseen level or missing value cannot stop the check."""
    from superglm._frame import as_eager_frame
    from superglm.model.input_validation import check_offset_index

    frame = as_eager_frame(X)
    check_offset_index(offset, frame)
    if len(positions) == n:
        return X, offset
    kept_offset = offset
    if offset is not None and np.ndim(offset) == 1 and len(offset) == n:
        kept_offset = np.asarray(offset)[positions]
    return frame.take_rows(positions), kept_offset


def _log_link_rate(
    model: Any, X: Any, offset: Any, exposure: NDArray[np.float64] | None
) -> NDArray[np.float64] | None:
    """Under a log link, the rate per unit of exposure predicted directly, as
    ``exp(eta + offset - log e)``. Rows of one cell then share their rate exactly, as the
    staircase's tie pooling needs; ``mu / e`` would round each row differently."""
    from superglm.links import LogLink

    if exposure is None or offset is None or not isinstance(getattr(model, "_link", None), LogLink):
        return None
    shifted = np.asarray(offset, dtype=np.float64) - np.log(exposure)
    return np.asarray(model.predict(X, shifted), dtype=np.float64)


def _kept(values: NDArray[np.float64] | None, positions: NDArray[np.intp]) -> Any:
    return None if values is None else values[positions]


# --------------------------------------------------------------------------- #
# SuperLSS: the family at each row's fitted parameters
# --------------------------------------------------------------------------- #


def _lss_score(family: Any, theta: NDArray[np.float64]) -> BregmanScore:
    """The family's score: Poisson for counts, the Tweedie power, Gamma for amounts above
    zero, Tweedie 1.5 for amounts whose support includes zero (the Gamma score is undefined
    there), and squared error where outcomes can be negative, are bounded above (a share, whose
    score then reads the same recoded as 1 - share) or the family declares no support."""
    from superglm.distributional.families.tweedie import TweedieLSS

    if getattr(family, "count_response", False):
        return BregmanScore(1.0)
    if isinstance(family, TweedieLSS):
        names = [spec.name for spec in family.parameters]
        power = float(np.median(theta[:, names.index("power")]))
        return BregmanScore(round(min(max(power, 1.01), 1.99), 2))
    support = getattr(family, "response_support", None)
    if support is None or support.upper is not None:
        return BregmanScore(0.0)
    lower = support.lower
    if lower is None or lower < 0.0:
        return BregmanScore(0.0)
    return BregmanScore(1.5 if lower == 0.0 and support.lower_inclusive else 2.0)


def _direct_sampler(
    family: Any, theta: NDArray[np.float64], precision: NDArray[np.float64]
) -> Sampler | None:
    """A family's own generator where it has one, ``None`` otherwise.

    Each draws the row's law at weight ``w``: its prior-weighted law, which for these families
    is also the mean of ``w`` identical unit rows under frequency weights. One generator call
    per redraw replaces a quantile per row.

    * ``GammaLS`` with mean ``m`` and CV ``c`` is ``Gamma(w / c^2, m c^2 / w)``; a row whose
      shape ``w / c^2`` overflows draws its mean.
    * ``NegativeBinomialLS`` with mean ``m`` and size ``theta`` is ``N / w`` with
      ``N ~ NB(w m, w theta)``, the count law its window probabilities read
      (:func:`_negative_binomial_sampler`).
    """
    from superglm.distributional.families.gamma import GammaLS
    from superglm.distributional.families.negative_binomial import NegativeBinomialLS

    if isinstance(family, GammaLS):
        cv = theta[:, 1]
        with np.errstate(divide="ignore", over="ignore"):
            return _gamma_sampler(theta[:, 0], precision / (cv * cv))
    if isinstance(family, NegativeBinomialLS):
        return _negative_binomial_sampler(theta[:, 0], theta[:, 1], precision)
    return None


def _negative_binomial_sampler(
    mean: NDArray[np.float64], size: NDArray[np.float64], precision: NDArray[np.float64]
) -> Sampler:
    """Draws ``N / w`` with ``N ~ NB(w m, w theta)`` as the gamma mixture of Poissons that
    defines the NB2 law: ``N ~ Poisson(G)``, ``G ~ Gamma(w theta, m / theta)``, the draw NumPy's
    own ``negative_binomial`` makes through its intermediate Poisson rate. The success probability
    ``theta / (theta + m)`` is never formed: it rounds to one once ``theta`` passes ``m / u``,
    where the gamma's scale ``m / theta`` keeps the law's Poisson limit."""
    shape = precision * size
    scale = mean / size
    return lambda rng: _generated(rng.poisson, _generated(rng.gamma, shape, scale)) / precision


def _lss_sampler(
    family: Any, theta: NDArray[np.float64], rows: Any
) -> tuple[Sampler | None, str | None]:
    """The family's draw at each row's parameters, or ``None`` and the reason there is none:
    a family with no quantile function for these rows, or masses that are not whole rows."""
    from superglm.distributional.checks.calibration import _row_law
    from superglm.distributional.family import DistributionFunctionFamily, family_label

    direct_precision = (
        np.ones(len(rows.positions), dtype=np.float64)
        if rows.semantics == "case"
        else np.asarray(rows.weights, dtype=np.float64)
    )
    draw = _direct_sampler(family, theta, direct_precision)
    if draw is not None:
        return draw, None
    try:
        _, quantile = _row_law(family, rows.prior_law)
    except NotImplementedError:
        has_one = isinstance(family, DistributionFunctionFamily)
        weighted = " under prior weights other than 1" if has_one else ""
        return None, (
            f"{family_label(family)} has no quantile function{weighted} to draw from; pass "
            "replicates= with outcomes drawn under the law you claim"
        )
    if rows.prior_law is None:  # Use the family's faster uniform sampler when available.
        quantile = getattr(family, "draw", quantile)
    frequency = rows.semantics == "frequency"
    mass = rows.weights if frequency else np.ones(len(rows.positions))
    mean_law = _mean_law_quantile(family) if frequency else None
    try:
        return _occurrence_sampler(quantile, theta, mass, mean_law), None
    except ValueError as error:
        return None, str(error)


def _mean_law_quantile(family: Any) -> Callable[[NDArray, NDArray, NDArray], NDArray] | None:
    """The quantile of the mean of ``m`` identical unit rows, where it has a closed form.

    For a Gaussian row law the mean of ``m`` independent ``N(mu, sigma^2)`` outcomes is
    ``N(mu, sigma^2 / m)``: the family's law at prior weight ``m``.
    """
    from superglm.distributional.families.gaussian import GaussianLS

    return family.quantile_prior_weighted if isinstance(family, GaussianLS) else None


def _occurrence_sampler(
    quantile: Callable[[NDArray, NDArray], NDArray],
    theta: NDArray[np.float64],
    mass: NDArray,
    mean_law: Callable[[NDArray, NDArray, NDArray], NDArray] | None = None,
) -> Sampler:
    """Draws each row's outcome through the quantile function at a uniform. A row of
    frequency weight ``m`` stands for ``m`` identical rows and gets the mean of their draws:
    from ``mean_law``, the quantile of that mean, in one draw per row where the family gives
    one, otherwise from ``m`` draws taken in blocks of occurrences. Nothing is expanded until
    a draw is asked for, and no block holds more than ``_OCCURRENCE_BLOCK`` occurrences."""
    counts = np.rint(mass).astype(np.int64)
    if not np.array_equal(counts, mass):
        raise ValueError(
            "frequency weights that are not whole numbers have no rows to redraw; "
            "pass replicates= with redrawn outcomes"
        )

    def uniforms(rng: np.random.Generator, size: int) -> NDArray[np.float64]:
        return rng.uniform(_UNIFORM_MARGIN, 1.0 - _UNIFORM_MARGIN, size)

    if np.all(counts == 1):
        return lambda rng: np.asarray(quantile(uniforms(rng, len(theta)), theta), np.float64)
    if mean_law is not None:
        repeats = counts.astype(np.float64)
        return lambda rng: np.asarray(
            mean_law(uniforms(rng, len(theta)), theta, repeats), np.float64
        )
    return _blocked_occurrences(quantile, theta, counts, uniforms)


def _blocked_occurrences(
    quantile: Callable[[NDArray, NDArray], NDArray],
    theta: NDArray[np.float64],
    counts: NDArray[np.int64],
    uniforms: Callable[[np.random.Generator, int], NDArray[np.float64]],
) -> Sampler:
    """The mean of ``counts[i]`` draws per row, read in blocks of occurrences. Row ``i``'s
    occurrences are ``starts[i]`` to ``ends[i] - 1``; a block adds each row's part of it to
    that row's sum, so memory is one block whatever the weights add up to."""
    ends = np.cumsum(counts)
    starts = ends - counts
    total = int(ends[-1])
    block = _OCCURRENCE_BLOCK

    def draw(rng: np.random.Generator) -> NDArray[np.float64]:
        sums = np.zeros(len(counts))
        for start in range(0, total, block):
            stop = min(start + block, total)
            first = int(np.searchsorted(ends, start, side="right"))
            last = int(np.searchsorted(ends, stop - 1, side="right"))
            local = np.maximum(starts[first : last + 1] - start, 0)
            sizes = np.diff(np.append(local, stop - start))
            rows = np.repeat(np.arange(first, last + 1), sizes)
            values = np.asarray(quantile(uniforms(rng, stop - start), theta[rows]), np.float64)
            sums[first : last + 1] += np.add.reduceat(values, local)
        return sums / counts

    return draw


def _lss_forecast(
    fitted: Any,
    X: Any,
    y: Any,
    sample_weight: Any,
    exposure: Any,
    offsets: Mapping[str, Any] | None,
    censored: Any,
) -> Forecast:
    from superglm._frame import as_eager_frame
    from superglm.distributional._common import require_laws
    from superglm.distributional.checks.calibration import _retained_rows
    from superglm.distributional.family import DefaultPredictionFamily, family_label, no_mean
    from superglm.distributional.observation import unvalidated_bound_arrays
    from superglm.distributional.response import require_scalar_response

    family = fitted.family
    require_scalar_response(family, "a mean check")
    if not isinstance(family, DefaultPredictionFamily):
        raise ValueError(f"{family_label(family)} {no_mean(family)}, so it has no mean check")
    n = len(as_eager_frame(X))
    rows = _retained_rows(fitted, X, y, sample_weight=sample_weight, offsets=offsets)
    if censored is not None:
        bounds = unvalidated_bound_arrays(None, censored, n)
        assert bounds is not None
        flags = bounds[2][rows.positions]
        if np.any(flags != 0):
            first = int(rows.positions[np.flatnonzero(flags != 0)[0]])
            raise ValueError(
                f"{int(np.count_nonzero(flags != 0))} rows are censored (first: row {first}); a "
                "censored outcome is a bound, not a draw of the model's mean, so a mean check "
                "cannot read it: leave those rows out or give them weight zero"
            )
    theta = np.asarray(
        fitted.parameters_from_eta(fitted.predict_eta(rows.frame, offsets=rows.offsets)),
        dtype=np.float64,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        kept_mean = np.asarray(family.default_prediction(theta), dtype=np.float64)
    require_laws(family, theta, rows.positions, n, "a mean check")
    weights = np.zeros(n, dtype=np.float64)
    weights[rows.positions] = rows.weights
    mean = np.full(n, np.nan)
    mean[rows.positions] = kept_mean
    response = np.zeros(n, dtype=np.float64)
    response[rows.positions] = rows.response
    exposure_values = _exposure(exposure, n, rows.positions)
    sampler = note = None
    if np.all(np.isfinite(kept_mean)):
        draw, note = _lss_sampler(family, theta, rows)
        sampler = None if draw is None else _scaled(draw, _kept(exposure_values, rows.positions))
    return _assemble(
        "law",
        mean,
        response,
        weights,
        exposure_values,
        rows.semantics,
        np.asarray(rows.positions, dtype=np.intp),
        sample_weight is not None,
        _lss_score(family, theta),
        "SuperLSS",
        sampler,
        note,
    )


# --------------------------------------------------------------------------- #
# Splice: its mean and quantile function
# --------------------------------------------------------------------------- #


def _splice_forecast(
    splice: Any,
    X: Any,
    y: Any,
    sample_weight: Any,
    exposure: Any,
    offsets: Mapping[str, Any] | None,
) -> Forecast:
    from superglm._frame import as_eager_frame
    from superglm.distributional.splice import (
        _kept_offset,
        _law_quantile,
        _log_window,
        _splice_weights,
    )

    frame = as_eager_frame(X)
    n = len(frame)
    response = _vector("y", y, n)
    semantics = splice.weight_semantics
    if semantics == "prior":
        weights = _splice_weights(sample_weight, n, splice._weight_contract)
    else:
        weights = _weights(sample_weight, n, semantics)
    positions = np.flatnonzero(weights > 0.0)
    kept_frame = as_eager_frame(frame.take_rows(positions))
    kept_offsets = (
        None
        if offsets is None
        else {key: _kept_offset(frame, key, value, positions) for key, value in offsets.items()}
    )

    law = splice._law(kept_frame, kept_offsets)
    family, tail_family, body, tail, q, cut, valid = law
    # The body's mass below the threshold, once: every redraw reads the same law.
    log_norm = np.full(len(q), np.nan)
    log_norm[valid] = _log_window(family, 0.0, float(splice.threshold), body[valid])
    infinite = valid & (tail[:, 1] >= 1.0)
    if np.any(infinite):
        first = int(positions[np.flatnonzero(infinite)[0]])
        raise ValueError(
            f"{int(np.count_nonzero(infinite))} rows have a tail shape of 1 or more (first: row "
            f"{first}), so their predicted claim size has no finite mean; read the splice's "
            "quantile or exceedance checks instead"
        )
    mean = np.full(n, np.nan)
    mean[positions] = splice.predict(kept_frame, offsets=kept_offsets)
    exposure_values = _exposure(exposure, n, positions)
    threshold = float(splice.threshold)

    def quantile(uniform: NDArray, rows: NDArray) -> NDArray:
        """The quantile of the law read above, never of the splice as later refitted."""
        picked = (family, tail_family, body[rows], tail[rows], q[rows], cut[rows], valid[rows])
        return _law_quantile(threshold, uniform, picked, log_norm[rows])

    rows_index = np.arange(len(positions), dtype=np.float64)[:, None]
    sample_mass = (
        weights[positions]
        if semantics == "frequency"
        else np.ones(len(positions), dtype=np.float64)
    )
    draw = note = None
    try:
        draw = _occurrence_sampler(
            lambda u, r: quantile(u, r[:, 0].astype(np.intp)), rows_index, sample_mass
        )
    except ValueError as error:
        note = str(error)
    return _assemble(
        "spliced",
        mean,
        response,
        weights,
        exposure_values,
        semantics,
        positions,
        sample_weight is not None,
        BregmanScore(2.0),
        "Splice",
        None if draw is None else _scaled(draw, _kept(exposure_values, positions)),
        note,
    )


__all__ = ["Forecast", "ForecastKind", "Sampler", "SamplerSource", "as_forecast"]
