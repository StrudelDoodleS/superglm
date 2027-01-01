"""Paired comparison of any two models' predicted means on the same rows.

Each row's score difference ``d = L(a, y) - L(b, y)`` under one consistent score for the mean
is averaged per unit of weight, ``D = sum w d / sum w`` (Wuthrich 2026, eq. 5.7: model ``a``
is preferred under the score when ``D < 0``). ``D`` is the intercept of the weighted
regression of ``d`` on a constant, so its standard error is that regression's HC1 sandwich,
or with ``clusters`` the cluster-robust CV1 read on ``G - 1`` degrees of freedom: a policy
seen in several years is one cluster, whose rows are not independent (Diebold and Mariano
1995, *JBES* 13(3), for the paired test; MacKinnon, Nielsen and Webb 2022, arXiv 2205.03285,
for CV1 and ``t(G - 1)``). A frequency weight counts as that many identical rows.

Rows recorded under truncation or censoring are compared by the log score of each row's bounded
law (:mod:`superglm.evaluation.bounded`), the one score here that reads the bounds.

``murphy="mean"`` adds the mean Murphy diagram (:mod:`superglm.evaluation.murphy`) and the
power sweep: the deviance difference at each Tweedie power from 1 to 2 and the squared error
(Fissler, Lorentzen and Mayer 2023, arXiv 2202.12780, fig. 9b), so a gain that holds under one
deviance can be checked under the others.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.evaluation._bregman import BregmanScore, bregman_score
from superglm.evaluation._moments import PairedUnits, paired_summary, tail_shape
from superglm.evaluation.forecast import Forecast, _read_forecast
from superglm.features.missing import grouped

if TYPE_CHECKING:
    from superglm.distributional.observation import BoundPair, CensoredRows
    from superglm.evaluation._law import RowLaw
    from superglm.evaluation.bounded import BoundedScores

#: The powers a sweep reads: the squared error, then Tweedie from Poisson to Gamma.
SWEEP_POWERS = (0.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0)
#: A tail shape at or above this leaves the score differences without a finite variance.
_HEAVY_TAIL = 0.5
#: What compare asks of rows from a bounded fit, given none of their bounds.
_PASS_BOUNDS = (
    "pass the rows' truncation= and censored= to compare two SuperLSS by the log score of "
    "each row's bounded law"
)


def _labels(name: str, value: Any, X: Any, forecast: Forecast | RowLaw | BoundedScores) -> NDArray:
    """Resolve ``value`` (column name or array) at retained rows.

    Clusters require a non-blank label on every row; segments group blanks last via ``grouped``.
    """
    if isinstance(value, str):
        if X is None:
            raise ValueError(f"{name}={value!r} names a column, but no X was given; pass labels")
        frame = as_eager_frame(X)
        if value not in frame.columns:
            raise ValueError(f"unknown {name} column {value!r}")
        labels = np.asarray(frame.column_array(value))
    else:
        labels = np.asarray(value)
    if labels.ndim != 1 or len(labels) != forecast.n_input:
        raise ValueError(f"{name} needs one label per row ({forecast.n_input})")
    kept = labels[forecast.positions]
    if name != "by" and np.any(pd.isna(kept)):
        raise ValueError(f"{name} labels must not be missing")
    return kept


def _same_rows(a: Forecast, b: Forecast) -> None:
    if not (
        np.array_equal(a.positions, b.positions)
        and np.array_equal(a.weight, b.weight)
        and np.array_equal(a.response, b.response)
    ):
        raise ValueError(
            "the two forecasts must read the same rows, outcomes and weights; give both the same "
            "y, sample_weight and exposure"
        )
    if not np.array_equal(a.mass, b.mass):
        raise ValueError(
            f"model a reads the sample weights as {a.weight_reading} weights and model b as "
            f"{b.weight_reading} weights, so the same rows stand for different numbers of "
            "observations; compare models declared with the same weight_semantics, or build "
            "both Forecasts with the same weight_semantics"
        )


def _heavy_note(centred: NDArray, units: PairedUnits, what: str) -> str | None:
    shape = tail_shape(
        units.weight / np.where(units.mass > 0.0, units.mass, 1.0) * centred, units.mass
    )
    if shape is None or shape < _HEAVY_TAIL:
        return None
    return (
        f"the {what} differences have a heavy tail (shape about {shape:.2f}, at or above 0.5), "
        "so their variance may not be finite: the standard error, t and bands may understate "
        "the uncertainty"
    )


def _sweep(
    a: NDArray, b: NDArray, response: NDArray, units: PairedUnits, powers: Sequence[float]
) -> tuple[dict[str, Any], ...]:
    entries = []
    for power in powers:
        score = BregmanScore(float(power))
        entry: dict[str, Any] = {"power": float(power), "score": score.name}
        undefined = score.undefined(a, response) or score.undefined(b, response)
        if undefined is not None:
            entry.update(
                mean_diff=None, se=None, t=None, defined=False, heavy_tail=False, note=undefined
            )
        else:
            d = score.difference(a, b, response)
            summary = paired_summary(d, units)
            note = _heavy_note(d - summary["mean_diff"], units, score.name)
            entry.update(
                mean_diff=summary["mean_diff"],
                se=summary["se"],
                t=summary["t"],
                defined=True,
                heavy_tail=note is not None,
                note=note,
            )
        entries.append(entry)
    return tuple(entries)


def _read_as(name: str, read: Callable[..., Any], *args: Any, **given: Any) -> Any:
    """Call ``read`` for model ``name`` (``"a"`` or ``"b"``), prefixing any ``ValueError``."""
    try:
        return read(*args, **given)
    except ValueError as error:
        raise ValueError(f"model {name}: {error}") from error


def compare(
    a: Any,
    b: Any,
    X: Any = None,
    y: Any = None,
    *,
    which: str | float | None = None,
    by: str | Sequence[Any] | NDArray | None = None,
    clusters: str | Sequence[Any] | NDArray | None = None,
    murphy: Literal["mean"] | None = None,
    murphy_quantile: float | None = None,
    thresholds: Any = None,
    sample_weight: Any = None,
    exposure: Any = None,
    offset: Any = None,
    a_offset: Any = None,
    b_offset: Any = None,
    offsets: Mapping[str, Any] | None = None,
    a_offsets: Mapping[str, Any] | None = None,
    b_offsets: Mapping[str, Any] | None = None,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
    alpha: float = 0.05,
    seed: int = 42,
    n_nodes: int = 64,
) -> Any:
    """Compare two models' predictions on the same rows, paired row by row.

    The mean difference is ``score(a) - score(b)`` per unit of weight: below zero, the data
    prefer ``a``. Its standard error is the paired one (HC1), or cluster-robust with
    ``clusters``. A gap is a cost on these rows, not a verdict: held-out rows from the same
    book carry its biases, so a model that ignores a bias on purpose can score worse.

    Parameters
    ----------
    a, b : SuperGLM, SuperLSS, Splice, Forecast or array-like
        Fitted models, forecasts, or arrays of predicted means (pass ``X=None``).
    X : DataFrame, optional
        The rows to predict.
    y : array-like, optional
        The observed outcomes, on the models' response scale.
    which : str or float, optional
        The scoring rule (passed as ``which=``, unlike ``mean_reliability`` which takes ``score=``).
        A score for the mean: ``"squared_error"``, ``"poisson"``, ``"gamma"`` or a Tweedie
        power from 1 to 2; by default the one ``a``'s family suggests (Poisson deviance for
        counts, Gamma for positive amounts, Tweedie 1.5 for amounts that can be zero, the
        Tweedie deviance at the model's power, otherwise squared error). Two SuperLSS models
        default to ``"log"`` when both have a valid likelihood on these rows and weights and
        score every outcome on the same measure (both densities or both probabilities), unless
        ``exposure`` is passed without a Murphy diagram. ``"log"`` or
        ``"crps"`` compare the two models' whole laws row by row: two SuperLSS as
        :meth:`superglm.SuperLSS.compare` does, and any other pair of SuperGLM, SuperLSS and
        Splice per row of the law (a frequency weight counts that many rows, a prior weight is
        inside the row's law). Rows given truncation or censoring are scored by the log score
        of each row's bounded law, the default there and the only score that reads them.
    by : str or array-like, optional
        A column of ``X`` or one label per row: the comparison per segment as well.
    clusters : str or array-like, optional
        A column of ``X`` or labels grouping rows that are not independent, such as a policy
        seen in several years. Standard errors become cluster-robust and ``t`` reads on
        ``G - 1`` degrees of freedom.
    murphy : {"mean"}, optional
        Adds the mean Murphy diagram (the difference at each cut-off with its pointwise and
        sup-t band) and the deviance difference at each Tweedie power from 1 to 2 and the
        squared error.
    murphy_quantile : float, optional
        For two SuperLSS models: the quantile Murphy diagram at this level.
    thresholds : array-like, optional
        The Murphy diagram's cut-offs; by default about 100 over the predictions' central
        99% (61 for counts).
    sample_weight : array-like, optional
        Read under the models' weight semantics; the default exposure.
    exposure : array-like, optional
        Each row's exposure for count models fitted with ``offset=log(e)``: outcomes and
        predictions are read per unit of it, and it joins the weight.
    offset, a_offset, b_offset : array-like, optional
        A SuperGLM's prediction offset, shared or per model.
    offsets, a_offsets, b_offsets : mapping, optional
        A SuperLSS's or Splice's prediction offsets, shared or per model.
    truncation : (lower, upper), optional
        The window each row was recorded in, ``None`` for an open side, read for two SuperLSS
        as :meth:`superglm.SuperLSS.fit` reads it: a truncated row scores its density over
        the probability of its window. Given no bounds, a SuperLSS fitted on truncated or
        censored rows is read as complete, with a warning; ``(None, None)`` says the rows
        come from a complete source, and every score reads them as complete.
    censored : array-like, optional
        Per-row censoring flags, as in :meth:`superglm.SuperLSS.fit`: a censored row scores
        the probability of its interval.
    alpha : float, default 0.05
        One minus the sup-t band's level, on every route that draws one.
    seed : int, default 42
        Seeds the sup-t band's Gaussian draws, on every route that draws one.
    n_nodes : int, default 64
        Quadrature nodes for a numerical CRPS (``which="crps"``).

    Returns
    -------
    Comparison
        ``overall`` (``mean_diff``, ``se``, ``t``, ``n``), ``by_segment``, ``murphy``,
        ``clusters``, ``power_sweep``, ``averaged``, ``unit`` and ``notes``.

    Raises
    ------
    ValueError
        When the models read different rows, a score is undefined on the rows, or a model has
        no finite mean. The message says what to do.
    NotImplementedError
        For the CRPS of truncated or censored rows.

    Examples
    --------
    >>> import numpy as np
    >>> import superglm as sg
    >>> rng = np.random.default_rng(2)
    >>> truth = rng.gamma(2.0, 0.05, 5000)
    >>> claims = rng.poisson(truth).astype(float)
    >>> flat = np.full(5000, claims.mean())
    >>> result = sg.compare(truth, flat, None, claims, which="poisson")
    >>> result.overall["mean_diff"] < 0
    True
    """
    from superglm.model.input_validation import shared_rows

    if X is not None and y is not None and np.ndim(y) == 0:
        y = np.full(len(as_eager_frame(X)), y)
    for name, model in (("a", a), ("b", b)):
        y, sample_weight = _read_as(name, shared_rows, model, y, sample_weight)
    bounded = _reads_bounds(truncation, censored, X, y, sample_weight, (a, b))
    if truncation is None and censored is None:
        _warn_bounded(a, b, "compare", remedy=_PASS_BOUNDS)
    elif bounded and which is None:
        which = "log"
    if which is None and (exposure is None or murphy is not None):
        which = _default_law_score(a, b, X, y, sample_weight)
    if thresholds is not None and murphy is None and murphy_quantile is None:
        raise ValueError(
            "thresholds= sets the Murphy diagram's cut-offs, and no diagram was asked for; pass "
            "murphy='mean' or murphy_quantile= with it, or leave it out"
        )
    if bounded or which in ("log", "crps") or murphy_quantile is not None:
        # The one place compare chooses a score of the whole law rather than of the mean.
        return _distributional(
            a,
            b,
            X,
            y,
            "log" if which is None else str(which),
            by,
            clusters,
            murphy,
            murphy_quantile,
            thresholds,
            sample_weight,
            exposure,
            offsets,
            a_offsets,
            b_offsets,
            n_nodes,
            alpha,
            seed,
            (offset, a_offset, b_offset),
            (truncation, censored) if bounded else (None, None),
        )
    if offset is not None and (a_offset is not None or b_offset is not None):
        raise ValueError("cannot mix a shared offset with a_offset or b_offset")
    if offsets is not None and (a_offsets is not None or b_offsets is not None):
        raise ValueError("cannot mix shared offsets with a_offsets or b_offsets")
    # A Forecast holds its own rows: the shared row arguments go to the other candidate, and
    # _same_rows then checks the two read the same rows.
    either_reads = not (isinstance(a, Forecast) and isinstance(b, Forecast))
    forecasts = [
        _read_forecast(model, offset=own_offset, offsets=own_offsets)
        if isinstance(model, Forecast) and either_reads
        else _read_as(
            name,
            _read_forecast,
            model,
            None if _is_array(model) else X,
            y,
            sample_weight=sample_weight,
            exposure=exposure,
            offset=offset if offset is not None else own_offset,
            offsets=offsets if offsets is not None else own_offsets,
        )
        for name, model, own_offset, own_offsets in (
            ("a", a, a_offset, a_offsets),
            ("b", b, b_offset, b_offsets),
        )
    ]
    fa, fb = forecasts
    _same_rows(fa, fb)
    score = fa.default_score if which is None else bregman_score(which)
    notes: list[str] = []
    if which is None and fb.default_score != fa.default_score:
        notes.append(
            f"the models' families suggest different scores; both are scored by {score.name}, "
            "model a's; pass which= to choose"
        )
    for forecast in forecasts:
        undefined = score.undefined(forecast.mean, forecast.response)
        if undefined is not None:
            raise ValueError(undefined)
    cluster_labels = None if clusters is None else _labels("clusters", clusters, X, fa)
    units = PairedUnits(fa.weight, fa.mass, cluster_labels)
    d = score.difference(fa.mean, fb.mean, fa.response)
    summary = paired_summary(d, units)
    heavy = _heavy_note(d - summary["mean_diff"], units, score.name)
    if heavy is not None:
        notes.append(heavy)

    segments = None
    if by is not None:
        labels = _labels("by", by, X, fa)
        codes, names = grouped(pd.Series(labels))
        table = []
        for code, name in enumerate(names):
            inside = codes == code
            part = PairedUnits(
                fa.weight[inside],
                fa.mass[inside],
                None if cluster_labels is None else cluster_labels[inside],
            )
            table.append({"segment": name, **paired_summary(d[inside], part)})
        segments = pd.DataFrame(table).set_index("segment")[["n", "mean_diff", "se", "t"]]

    diagram = sweep = None
    if murphy is not None:
        if murphy != "mean":
            raise ValueError(f"unknown Murphy diagram {murphy!r}; murphy= takes 'mean'")
        from superglm.evaluation.murphy import (
            _COUNT_MURPHY_POINTS,
            _DEFAULT_MURPHY_POINTS,
            default_mean_grid,
            mean_murphy_diagram,
        )

        grid = thresholds
        if grid is None:
            points = _COUNT_MURPHY_POINTS if score.power == 1.0 else _DEFAULT_MURPHY_POINTS
            grid = default_mean_grid(fa.mean, fb.mean, fa.weight, points)
        diagram = mean_murphy_diagram(
            fa.mean,
            fb.mean,
            fa.response,
            units,
            thresholds=np.asarray(grid, dtype=np.float64),
            unit=fa.unit,
            alpha=alpha,
            seed=seed,
        )
        sweep = _sweep(fa.mean, fb.mean, fa.response, units, SWEEP_POWERS)

    from superglm.distributional.checks.compare import Comparison

    clusters_record = None
    if cluster_labels is not None:
        clusters_record = {
            "by": clusters if isinstance(clusters, str) else None,
            "groups": int(units.groups or 0),
            "df": int(summary["df"]),
            "p": summary["p"],
        }
    return Comparison(
        score=score.name,
        overall={key: summary[key] for key in ("mean_diff", "se", "t", "n")},
        by_segment=segments,
        murphy=diagram,
        averaged="per_unit_weight",
        clusters=clusters_record,
        power_sweep=sweep,
        notes=tuple(notes),
        unit=fa.unit,
    )


def _is_array(value: Any) -> bool:
    """Stored predictions: anything that is neither a model nor a Forecast."""
    return not hasattr(value, "predict") and not isinstance(value, Forecast)


def _warn_bounded(a: Any, b: Any, method: str, remedy: str | None = None) -> None:
    """Warn once for each SuperLSS candidate fitted with truncated or censored rows, which
    ``method`` reads as complete on every route; ``remedy`` replaces "does not take them"."""
    from superglm.distributional.api import warn_bounds_unread

    for name, model in zip(("model a", "model b"), (a, b), strict=True):
        fitted = _lss(model)
        if fitted is not None:
            warn_bounds_unread(
                fitted, method, stacklevel=None, takes_bounds=False, subject=name, remedy=remedy
            )


def _lss(model: Any) -> Any:
    """Return the fitted ``DenseDistributionalModel`` for a ``SuperLSS``, or ``None``."""
    from superglm.distributional.api import SuperLSS
    from superglm.distributional.model import DenseDistributionalModel

    fitted = model._require_fitted() if isinstance(model, SuperLSS) else model
    return fitted if isinstance(fitted, DenseDistributionalModel) else None


def _default_law_score(a: Any, b: Any, X: Any, y: Any, sample_weight: Any) -> str | None:
    """Return ``"log"`` when both models are ``SuperLSS`` with compatible same-measure likelihoods.

    Returns ``None`` to fall back to a mean score; invalid rows are left for the scorer to refuse.
    """
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.response import response_spec
    from superglm.distributional.weights import LikelihoodWeightError, resolve_likelihood_weights
    from superglm.evaluation._law import mixed_measures

    fits = [_lss(model) for model in (a, b)]
    if any(fit is None for fit in fits):
        return None
    if any(response_spec(fit.family).shape for fit in fits):
        return "log"  # a joint response has no score for the mean
    n = len(as_eager_frame(X))
    contracts = [fit.fit_state.weight_contract for fit in fits]
    try:
        response = np.broadcast_to(np.asarray(y, dtype=np.float64), (n,))
        for fit, contract in zip(fits, contracts, strict=True):
            rows = resolve_likelihood_weights(sample_weight, n_observations=n, contract=contract)
            kept = response[rows.input_positions]
            fit.family.bind_likelihood(kept, rows, COMPLETE_OBSERVATION)
    except (TypeError, ValueError, LikelihoodWeightError):
        return None
    one_reading = rows.provenance.all_unit or contracts[0].semantics == contracts[1].semantics
    mixed = mixed_measures([fit.family for fit in fits], kept)
    return "log" if one_reading and not mixed else None


def _support_floor(models: Sequence[Any]) -> float:
    """Return the largest lower truncation bound below which none of ``models`` places mass."""
    from superglm.distributional.family import point_masses
    from superglm.evaluation._law import _lss_support_lower

    floor = np.inf
    for family in (getattr(_lss(model), "family", None) for model in models):
        lower = _lss_support_lower(family)
        atom = lower in point_masses(family)
        floor = min(floor, np.nextafter(lower, -np.inf) if atom else lower)
    return floor


def _reads_bounds(
    truncation: Any, censored: Any, X: Any, y: Any, sample_weight: Any, models: Sequence[Any]
) -> bool:
    """Whether the bounds given for the rows of ``X`` (else of ``y``) may leave a scored row
    truncated or censored, read by the parser ``SuperLSS.scores`` uses
    (:func:`~superglm.evaluation.bounded.rows_bounded`). ``truncation=(None, None)``,
    ``(-inf, inf)`` and ``censored=False`` say the rows come from a complete source. A row
    of weight zero is not scored, so its bounds do not choose the route; weights the scorer
    would refuse are left for it to refuse."""
    if truncation is None and censored is None:
        return False
    from superglm.evaluation.bounded import rows_bounded

    n_rows = len(as_eager_frame(X)) if X is not None else 0 if y is None else len(y)
    scored = None
    if sample_weight is not None:
        try:
            weights = np.broadcast_to(np.asarray(sample_weight, dtype=np.float64), (n_rows,))
        except (TypeError, ValueError):
            weights = None
        if weights is not None and np.all(np.isfinite(weights)) and np.all(weights >= 0.0):
            scored = weights > 0.0
    return rows_bounded(truncation, censored, n_rows, scored, _support_floor(models), y)


def _distributional(
    a: Any,
    b: Any,
    X: Any,
    y: Any,
    which: str,
    by: Any,
    clusters: Any,
    murphy: Any,
    murphy_quantile: Any,
    thresholds: Any,
    sample_weight: Any,
    exposure: Any,
    offsets: Any,
    a_offsets: Any,
    b_offsets: Any,
    n_nodes: int,
    alpha: float,
    seed: int,
    glm_offsets: tuple[Any, Any, Any],
    bounds: tuple[Any, Any],
) -> Any:
    """The log score, CRPS or quantile Murphy diagram of two laws, paired row by row.

    Rows with ``bounds`` (truncation and censoring) go to :func:`_bounded_comparison`; two
    SuperLSS on complete rows to
    :func:`~superglm.distributional.checks.compare.compare_models`, as before; any other pair
    of SuperGLM, SuperLSS and Splice is read through
    :func:`~superglm.evaluation._law.row_law` and compared on its per-row scores.
    """
    from superglm.distributional.checks.compare import compare_models
    from superglm.evaluation._law import law_offsets

    model_offsets = law_offsets([a, b], *glm_offsets, offsets, a_offsets, b_offsets)
    if any(bound is not None for bound in bounds):
        return _bounded_comparison(
            a,
            b,
            X,
            y,
            which,
            by,
            clusters,
            murphy,
            murphy_quantile,
            sample_weight,
            exposure,
            model_offsets,
            bounds,
        )
    fitted = [_lss(model) for model in (a, b)]
    if any(model is None for model in fitted):
        if murphy_quantile is not None or murphy is not None:
            raise ValueError(
                "a Murphy diagram of the whole law compares two SuperLSS models; for a SuperGLM "
                "or Splice compare the means with murphy='mean' and which= a score for the mean"
            )
        return _law_comparison(
            a,
            b,
            X,
            y,
            which,
            by,
            clusters,
            sample_weight,
            exposure,
            model_offsets,
            n_nodes,
        )
    return compare_models(
        fitted[0],
        fitted[1],
        X,
        y,
        which=cast(Any, which),
        by=by,
        clusters=clusters,
        murphy=murphy,
        murphy_quantile=murphy_quantile,
        thresholds=thresholds,
        sample_weight=sample_weight,
        exposure=exposure,
        offsets=offsets,
        a_offsets=a_offsets,
        b_offsets=b_offsets,
        n_nodes=n_nodes,
        alpha=alpha,
        seed=seed,
    )


def _warn_quasi_log(la: Any, lb: Any) -> None:
    """Disclose, once, rows whose log score reads a count law's density at a fractional count.

    That is the quasi-likelihood a fit reads on such outcomes and reports under
    :class:`~superglm.PriorWeightLatticeWarning`, not ``-log P(Y = y)``, which is infinite.
    """
    from superglm.model.input_validation import PriorWeightLatticeWarning

    quasi = la.quasi_log | lb.quasi_log
    count = int(np.count_nonzero(quasi))
    if count == 0:
        return
    named = [name for name, law in (("a", la), ("b", lb)) if np.any(law.quasi_log)]
    models = (
        "the count laws of models a and b" if len(named) == 2 else f"model {named[0]}'s count law"
    )
    warnings.warn(
        f"{count} of {len(quasi)} rows have an outcome that {models} cannot give: the outcome, "
        "times its prior weight if any, is not a whole count. Their log score reads the count "
        "density at that fractional count, the quasi-likelihood a fit reads there, not "
        "-log P(Y = y). The CRPS is defined at any outcome: compare which='crps' for a proper "
        "score on these rows.",
        PriorWeightLatticeWarning,
        stacklevel=5,
    )


def _law_comparison(
    a: Any,
    b: Any,
    X: Any,
    y: Any,
    which: str,
    by: Any,
    clusters: Any,
    sample_weight: Any,
    exposure: Any,
    model_offsets: list[dict[str, Any]],
    n_nodes: int,
) -> Any:
    """Paired log scores or CRPS of any two of SuperGLM, SuperLSS and Splice, per row."""
    from superglm.evaluation._law import mixed_measures_note, row_law, same_rows

    if which not in ("log", "crps"):
        raise ValueError(f"unknown score {which!r}; the law scores are 'log' and 'crps'")
    if exposure is not None:
        raise ValueError(
            "exposure= reads predicted means per unit of exposure, and the log score and CRPS "
            "read each row's whole law of the outcome; leave it out, and pass a SuperGLM's "
            "log-exposure offset as offset="
        )
    if any(_is_array(model) or isinstance(model, Forecast) for model in (a, b)):
        raise ValueError(
            f"which={which!r} scores each row's whole law, and stored predictions carry only "
            "a mean; pass the fitted models, or compare the means with a score for the mean"
        )
    la, lb = (
        _read_as(name, row_law, model, X, y, sample_weight=sample_weight, n_nodes=n_nodes, **own)
        for name, model, own in zip("ab", (a, b), model_offsets, strict=True)
    )
    same_rows(la, lb)
    if which == "log":
        _warn_quasi_log(la, lb)
    d = la.scores(which) - lb.scores(which)
    unusable = int(np.count_nonzero(~np.isfinite(d)))
    if unusable:
        raise ValueError(
            f"{unusable} of {len(d)} rows score non-finite under the {which!r} score; a paired "
            "mean over those rows would not be a comparison"
        )
    own = [getattr(_lss(m), "family", getattr(m, "_distribution", None)) for m in (a, b)]
    notes = mixed_measures_note(own, la) if which == "log" else ()
    return _row_comparison(d, la.mass, which, by, clusters, X, la, notes)


def _bounded_comparison(
    a: Any,
    b: Any,
    X: Any,
    y: Any,
    which: str,
    by: Any,
    clusters: Any,
    murphy: Any,
    murphy_quantile: Any,
    sample_weight: Any,
    exposure: Any,
    model_offsets: list[dict[str, Any]],
    bounds: tuple[Any, Any],
) -> Any:
    """Two SuperLSS compared on truncated or censored rows by each row's bounded log score.

    The rows are read as :meth:`superglm.SuperLSS.fit` reads ``truncation=`` and
    ``censored=``, through :func:`~superglm.evaluation.bounded.paired_bounded_scores`, the
    scoring :func:`~superglm.score_ladder` shares. The CRPS, a score for the mean and the
    Murphy diagrams read complete rows only.
    """
    from superglm.evaluation._law import mixed_measures_note
    from superglm.evaluation.bounded import fitted_model, paired_bounded_scores

    if which == "crps":
        raise NotImplementedError(
            "the CRPS is defined here for complete rows only; compare truncated or censored "
            "rows with which='log'"
        )
    if which != "log":
        raise ValueError(
            f"which={which!r} scores the predicted mean, which reads no truncation or "
            "censoring; compare truncated or censored rows with which='log', the log score "
            "of each row's bounded law"
        )
    if murphy is not None or murphy_quantile is not None:
        raise ValueError(
            "a Murphy diagram reads complete rows; leave out murphy= and murphy_quantile= "
            "when passing truncation= or censored="
        )
    if exposure is not None:
        raise ValueError(
            "exposure= reads predicted means per unit of exposure, and truncated or censored "
            "rows are compared by the log score of each row's whole law; leave it out"
        )
    names = ("model a", "model b")
    fits = [fitted_model(model, name) for name, model in zip(names, (a, b), strict=True)]
    scored, mass = paired_bounded_scores(
        [
            (name, fit, own.get("offsets"))
            for name, fit, own in zip(names, fits, model_offsets, strict=True)
        ],
        X,
        y,
        truncation=bounds[0],
        censored=bounds[1],
        sample_weight=sample_weight,
    )
    d = scored[0].values - scored[1].values
    notes = mixed_measures_note([fit.family for fit in fits], scored[0].rows)
    return _row_comparison(d, mass, "log", by, clusters, X, scored[0], notes)


def _row_comparison(
    d: NDArray[np.float64],
    mass: NDArray[np.float64],
    which: str,
    by: Any,
    clusters: Any,
    X: Any,
    rows: RowLaw | BoundedScores,
    said: tuple[str, ...] = (),
) -> Any:
    """Per-row score differences of two laws, summarised per row: overall, by segment and by
    cluster, with a note when their tail leaves the variance in doubt."""
    from superglm.distributional.checks.compare import Comparison

    cluster_labels = None if clusters is None else _labels("clusters", clusters, X, rows)
    obs_mass = rows.observation_mass if hasattr(rows, "observation_mass") else mass
    units = PairedUnits(mass, obs_mass, cluster_labels)
    summary = paired_summary(d, units)
    segments = None
    if by is not None:
        labels = _labels("by", by, X, rows)
        codes, names = grouped(pd.Series(labels))
        table = []
        for code, name in enumerate(names):
            inside = codes == code
            part = PairedUnits(
                mass[inside],
                obs_mass[inside],
                None if cluster_labels is None else cluster_labels[inside],
            )
            table.append({"segment": name, **paired_summary(d[inside], part)})
        segments = pd.DataFrame(table).set_index("segment")[["n", "mean_diff", "se", "t"]]
    notes = list(said)
    heavy = _heavy_note(d - summary["mean_diff"], units, which)
    if heavy is not None:
        notes.append(heavy)
    clusters_record = None
    if cluster_labels is not None:
        clusters_record = {
            "by": clusters if isinstance(clusters, str) else None,
            "groups": int(units.groups or 0),
            "df": int(summary["df"]),
            "p": summary["p"],
        }
    return Comparison(
        score=which,
        overall={key: summary[key] for key in ("mean_diff", "se", "t", "n")},
        by_segment=segments,
        murphy=None,
        averaged="per_row",
        clusters=clusters_record,
        notes=tuple(notes),
        unit="per row",
    )


__all__ = ["SWEEP_POWERS", "compare"]
