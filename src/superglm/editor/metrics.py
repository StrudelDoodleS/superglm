"""Model metric payloads for the editor."""

from __future__ import annotations

from typing import Any

import numpy as np

from superglm._utils import _explained_deviance
from superglm._weight_units import unit_log_likelihood
from superglm.editor.apply import model_for_split_scoring
from superglm.editor.errors import no_quote_message
from superglm.editor.evaluation import (
    NO_ROWS,
    EvaluationDataset,
    _validate_evaluation_weights,
    edited_statistics_dataset,
    named_metrics_dataset,
)
from superglm.editor.lss.availability import unavailable_evidence
from superglm.editor.lss.validation import RowScores, lss_dataset_scores
from superglm.editor.lss.view import is_lss
from superglm.editor.splice.view import is_splice
from superglm.inference.information import counted_parameters, information_criteria
from superglm.solvers.dispersion import model_weight_semantics, observation_count
from superglm.solvers.working_rows import pearson_chi2

METRIC_LABELS = {
    "deviance": "Deviance",
    "aic": "AIC",
    "aicc": "AICc",
    "bic": "BIC",
    "log_likelihood": "Log Likelihood",
    "explained_deviance": "Explained Deviance",
    "pearson_chi2": "Pearson Chi2",
    "effective_df": "Total EDF",
}


ORIGINAL_UNSCORED = (
    "The original model has no prediction for some of these rows, so the change against it is not "
    "shown."
)


def metric_comparison_payload(
    metric: str,
    dataset: EvaluationDataset,
    original_metrics: dict[str, Any],
    edited_metrics: dict[str, Any],
    *,
    model_revision: int,
    request_sequence: int | None = None,
) -> dict[str, Any]:
    """Assemble one comparison payload from already-computed scalar dictionaries.

    A dictionary holding an ``"error"`` (a split with rows that have no prediction) is
    not compared. Where it is the edited model's, the payload is unavailable and
    says why; where only the original's, the edited scores are shown, the
    original's read None and the ``note`` says why there is no change.
    """
    selected_metric = metric if metric in METRIC_LABELS else "deviance"
    reason = edited_metrics.get("error")
    if reason is not None:
        return {
            "available": False,
            "model_revision": int(model_revision),
            "request_sequence": request_sequence,
            "metric": selected_metric,
            "dataset": dataset.name,
            "dataset_label": dataset.label,
            "n_obs": dataset.n_obs,
            "error": reason,
        }
    # An edit can restore the quotes the original model lacks: its scores are shown, and
    # only the comparison with the original, which has none, is withheld.
    unscored = "error" in original_metrics
    if unscored:
        original_metrics = dict.fromkeys(edited_metrics)
    original = original_metrics[selected_metric]
    edited = edited_metrics[selected_metric]
    payload = {
        "available": True,
        "model_revision": int(model_revision),
        "request_sequence": request_sequence,
        "metric": selected_metric,
        "label": METRIC_LABELS[selected_metric],
        "dataset": dataset.name,
        "dataset_label": dataset.label,
        "n_obs": dataset.n_obs,
        "original": original,
        "edited": edited,
        "delta": None if unscored else edited - original,
        "metrics": {"original": original_metrics, "edited": edited_metrics},
    }
    if unscored:
        payload["note"] = ORIGINAL_UNSCORED
    return payload


def metrics_payload(
    session,
    metric: str,
    *,
    source: str = "in_force",
    dataset: str | None = None,
    model_revision: int | None = None,
    request_sequence: int | None = None,
) -> dict[str, Any]:
    # Compare both models on the same requested split.
    metric = metric if metric in METRIC_LABELS else "deviance"
    revision = session.model_revision if model_revision is None else int(model_revision)
    fields = {
        "model_revision": revision,
        "request_sequence": request_sequence,
        "metric": metric,
        "source": source,
    }
    if is_splice(session.model):
        from superglm.editor.splice.availability import splice_unavailable_evidence

        return splice_unavailable_evidence("metrics", **fields)
    calm = unavailable_evidence(session.model, "metrics", **fields)
    if calm is not None:
        return calm
    reference_model = getattr(session, "reference_model", session.model)
    if reference_model is None:
        return {
            "available": False,
            "model_revision": revision,
            "request_sequence": request_sequence,
            "metric": metric,
            "error": "No source model is attached.",
        }
    eval_dataset = named_metrics_dataset(session, dataset)
    if eval_dataset is None:
        return {
            "available": False,
            "model_revision": revision,
            "request_sequence": request_sequence,
            "metric": metric,
            "error": "No evaluation data is available.",
        }

    selected_model = (
        reference_model
        if source == "original"
        else model_for_split_scoring(
            session.model, session.terms, edited_statistics_dataset(session)
        )
    )
    original_metrics = compute_dataset_metrics(reference_model, eval_dataset)
    edited_metrics = compute_dataset_metrics(selected_model, eval_dataset)
    return metric_comparison_payload(
        metric,
        eval_dataset,
        original_metrics,
        edited_metrics,
        model_revision=revision,
        request_sequence=request_sequence,
    )


#: The split that holds the rows the model was fitted on, where a paired SE understates the noise.
_FIT_ROWS = "train"


def paired_metrics(
    edited,
    reference,
    dataset: EvaluationDataset,
    scores: tuple[RowScores | None, RowScores | None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Each Validation metric's change from ``reference`` to ``edited`` on a held-out split,
    with its paired standard error (:func:`superglm.compare`), in the table's own scale.

    A SuperLSS's log score and CRPS are means over the split's rows, as the table's are. A
    SuperGLM's Deviance is a total, ``sum w d``: its change is the per-weight mean difference
    times ``sum w``, and so is its SE; ``per_weight`` keeps the per-weight figures. Only a
    family whose deviance ``compare`` scores row by row has one (``_scores_its_deviance``: a
    Poisson, Gamma, Tweedie or Gaussian law). The rows the model was fitted on have none:
    there the SE understates the noise. A value with no finite number is ``None``.

    ``scores``, the two models' per-row scores on the split as Validation formed them
    (``compute_dataset_metrics(..., keep_scores=True)``), are paired as ``compare`` pairs its own when both are there
    and comparable (``_paired_scores``): the same numbers, without scoring the rows again.
    """
    from superglm.evaluation.forecast import Forecast
    from superglm.evaluation.paired import compare

    if dataset.name == _FIT_ROWS:
        return {}
    if is_splice(edited):
        from superglm.editor.splice.validation import splice_paired_metrics

        return splice_paired_metrics(edited, reference, dataset)
    if is_lss(edited):
        held = None if scores is None else _paired_scores(*scores)
        if held is not None:
            return held
        found = {}
        asked = {"sample_weight": dataset.sample_weight, "offsets": dataset.offset}
        for metric, which in (("log_score", "log"), ("crps", "crps")):
            try:
                overall = compare(
                    _lss_fitted(edited),
                    _lss_fitted(reference),
                    dataset.X,
                    dataset.y,
                    which=which,
                    **asked,
                ).overall
            except (NotImplementedError, ValueError):
                if metric == "log_score":
                    raise
                continue  # a family with no CRPS here has no CRPS in the table either
            found[metric] = _paired(overall, None)
        return found
    if not _scores_its_deviance(edited._distribution):
        return {}
    weights = _validate_evaluation_weights(
        dataset.sample_weight,
        dataset.n_obs,
        family=edited._distribution,
        weight_semantics=model_weight_semantics(edited),
    )
    forecasts = [
        Forecast.from_model(
            model, dataset.X, dataset.y, sample_weight=weights, offset=dataset.offset
        )
        for model in (edited, reference)
    ]
    overall = compare(*forecasts).overall
    return {"deviance": _paired(overall, float(np.sum(forecasts[0].weight)))}


def _paired_scores(
    edited: RowScores | None, reference: RowScores | None
) -> dict[str, dict[str, Any]] | None:
    """``paired_metrics`` of a SuperLSS from the two models' per-row scores, as ``compare``
    pairs them: ``score(edited) - score(reference)`` on the shared rows, summarised over their
    aggregation mass. ``None`` (score them again through ``compare``) unless both models
    scored the same rows under the same weights and family, every score finite."""
    from superglm.distributional.checks.compare import _paired_summary
    from superglm.evaluation._moments import PairedUnits, paired_summary

    if edited is None or reference is None:
        return None
    shared = (
        edited.semantics == reference.semantics
        and edited.family == reference.family
        and np.array_equal(edited.positions, reference.positions)
        and np.array_equal(edited.aggregation_mass, reference.aggregation_mass)
    )
    if not shared or (edited.crps is None) != (reference.crps is None):
        return None
    case_weighted = edited.semantics == "case"
    found = {}
    for metric in ("log_score", "crps"):
        a, b = getattr(edited, metric), getattr(reference, metric)
        if a is None:  # a family with no CRPS here has no CRPS in the table either
            continue
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return None
        diff = a - b
        if case_weighted:
            summary = paired_summary(
                diff,
                PairedUnits(edited.aggregation_mass, np.ones(diff.size, dtype=np.float64)),
            )
        else:
            summary = _paired_summary(diff, edited.aggregation_mass)
        found[metric] = _paired(summary, None)
    return found


def _scores_its_deviance(family) -> bool:
    """Whether ``compare`` scores ``family``'s own unit deviance row by row.

    An exponential dispersion family's unit deviance is fixed by its variance function
    (Jorgensen 1987, *JRSS B* 49(2)). ``compare`` scores a SuperGLM by the Tweedie deviance of
    power ``p``, the deviance of ``V(mu) = mu^p``, so the two agree exactly for the families
    whose variance is that power at every mean: the Poisson, Gamma, Tweedie and Gaussian laws.
    A law whose variance only nears a power, as an NB2 of large ``theta`` nears the Poisson's,
    has a deviance of its own.
    """
    from superglm.distributions import Gamma, Gaussian, Poisson, Tweedie

    return type(family) in (Poisson, Gamma, Tweedie, Gaussian)


def _lss_fitted(model):
    from superglm.editor.lss.view import LSSModelView

    return model.lss if isinstance(model, LSSModelView) else model


def _paired(overall, total: float | None) -> dict[str, Any]:
    """One metric's change ± SE: per row, or as the total ``sum w`` times the per-weight mean."""
    scale = 1.0 if total is None else total
    finite = lambda value: float(value) if np.isfinite(value) else None  # noqa: E731
    return {
        "difference": finite(overall["mean_diff"] * scale),
        "se": finite(overall["se"] * scale),
        "t": finite(overall["t"]),
        "n": int(overall["n"]),
        "per_weight": None
        if total is None
        else {"mean_diff": finite(overall["mean_diff"]), "se": finite(overall["se"])},
    }


def compute_dataset_metrics(model, dataset: EvaluationDataset, *, keep_scores: bool = False) -> Any:
    """Score ``dataset`` with the model's predictions, as ``model.metrics`` does.

    A dataset holding the fit's own objects is scored the same way: the fit's
    own statistics belong to its fitting design, which on a discrete fit is
    the binned one that ``predict`` does not reproduce.  When those objects
    are unchanged since the fit (its data guard), the reports the fit already
    gave are not repeated (weight-contract check, custom-family prior-weight
    report, ``predict``'s warnings), as in ``model.metrics``.  The predicted
    values are the same either way.

    Where a SuperGLM gives a weighted row no prediction (``predict`` returns NaN for
    it), or the dataset has no rows, it has no scores: the result is ``{"error": reason}``.

    ``keep_scores`` returns ``(metrics, scores)``: with a SuperLSS's per-row scores on a
    held-out split (``RowScores``), which ``paired_metrics`` reads, and ``None`` for a
    SuperGLM, the fitted rows or a split with no scores.
    """
    if is_splice(model):
        from superglm.editor.splice.validation import splice_dataset_scores

        metrics = splice_dataset_scores(model, dataset)
        return (metrics, None) if keep_scores else metrics
    if is_lss(model):
        metrics, scores = lss_dataset_scores(model, dataset)
        if not keep_scores:
            return metrics
        return metrics, None if dataset.name == _FIT_ROWS else scores
    metrics = _glm_dataset_metrics(model, dataset)
    return (metrics, None) if keep_scores else metrics


def _glm_dataset_metrics(model, dataset: EvaluationDataset) -> dict[str, Any]:
    """``compute_dataset_metrics`` for a SuperGLM, which keeps no per-row scores."""
    if not dataset.n_obs:
        return {"error": NO_ROWS}
    validated_weights = _validate_evaluation_weights(
        dataset.sample_weight,
        dataset.n_obs,
        family=model._distribution,
        weight_semantics=model_weight_semantics(model),
    )
    weights = validated_weights
    if weights is None:
        weights = np.ones(dataset.n_obs, dtype=np.float64)
    from superglm.model.base import NoPredictedMeanError

    try:
        return _compute_metrics(
            model,
            dataset.X,
            dataset.y,
            weights,
            dataset.offset,
            contract_checked=_same_fit_dataset(model, dataset),
        )
    except NoPredictedMeanError as exc:
        return {"error": no_quote_message(exc)}


def _same_fit_dataset(model, dataset: EvaluationDataset) -> bool:
    """Whether ``dataset`` holds the fit's own rows, unchanged since the fit checked them.

    Identity alone is not enough: an array mutated in place keeps its
    identity.  The fit's data guard confirms the values, as
    ``explain_ops.metrics`` does.
    """
    fit_weight_ref = getattr(model, "_fit_sample_weight_ref", None)
    fit_weights = getattr(model, "_fit_weights", None)
    fit_offset_ref = getattr(model, "_fit_offset_ref", None)
    fit_offset = getattr(model, "_fit_offset", None)
    weights_match = dataset.sample_weight is fit_weight_ref or dataset.sample_weight is fit_weights
    offset_matches = dataset.offset is fit_offset_ref or dataset.offset is fit_offset
    fit_data_guard = getattr(model, "_fit_data_guard", None)
    return bool(
        dataset.X is getattr(model, "_fit_X_ref", None)
        and dataset.y is getattr(model, "_fit_y_ref", None)
        and weights_match
        and offset_matches
        and fit_data_guard is not None
        and fit_data_guard.matches(
            dataset.X,
            dataset.y,
            dataset.sample_weight,
            dataset.offset,
            fit_weights=fit_weights,
            fit_offset=fit_offset,
            own_frame=True,
        )
    )


def _compute_metrics(
    model, X, y, weights, offset, *, contract_checked: bool = False
) -> dict[str, float]:
    from superglm.model import base
    from superglm.solvers.clip_rows import unheld_weights, weighted_deviance_sum

    y_arr = np.asarray(y, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if offset is not None:
        from superglm._frame import as_eager_frame
        from superglm.model.input_validation import check_offset_index

        check_offset_index(offset, as_eager_frame(X))
    offset_arg = None if offset is None else np.asarray(offset, dtype=np.float64).ravel()
    if w.size != y_arr.size:
        raise ValueError(f"sample_weight has length {w.size}, expected {y_arr.size}.")
    if offset_arg is not None and offset_arg.size != y_arr.size:
        raise ValueError(f"offset has length {offset_arg.size}, expected {y_arr.size}.")
    # ``predict``'s values, refused where a weighted row has none (the split's reason).
    if contract_checked:
        # Without its warnings, as ``model.metrics`` scores the fit's own objects.
        predicted = base.predict_exact(model, X, offset=offset_arg, warn=False)
        base.require_priced_rows(model, predicted, w, "the scores")
    else:
        predicted = base.predict_priced(model, X, offset_arg, w, "the scores")
    # A binomial row past the solver's clip is read from the likelihood (``held``).
    predicted, held = base.score_rows(model, X, offset_arg, y_arr, w, predicted)
    mu = np.asarray(predicted, dtype=np.float64).ravel()
    family = model._distribution
    edf = float(model.result.effective_df)
    likelihood_size = observation_count(
        w,
        weight_semantics=model_weight_semantics(model),
    )
    # A zero-weight row adds an exact 0, even where it has no quote (NaN).
    deviance = weighted_deviance_sum(family, y_arr, w, mu, held)
    # `compute_dataset_metrics` bypasses `ModelMetrics` entirely, so the
    # evaluation-boundary check is repeated here for editor validation and
    # test splits.  The fit's own objects were checked by the fit.
    if not contract_checked:
        from superglm.model.input_validation import check_weight_contract

        check_weight_contract(y_arr, w, family, model_weight_semantics(model))
    log_likelihood = float(
        unit_log_likelihood(
            family,
            y_arr,
            mu,
            unheld_weights(held, w),
            model.result,
            weight_semantics=model_weight_semantics(model),
            report_contract=not contract_checked,
        )
    )
    if held is not None:
        log_likelihood += held.log_likelihood_sum(w)
    criteria = information_criteria(
        log_likelihood, counted_parameters(model, likelihood_size), likelihood_size
    )
    null_deviance, null_mu = _null_deviance_and_mu(
        model, y_arr, w, offset_arg, likelihood_rows=held is not None
    )
    explained = _explained_deviance(deviance, null_deviance, y_arr, null_mu, w)
    pearson = float(
        pearson_chi2(
            distribution=family,
            y=y_arr,
            mu=mu,
            sample_weight=unheld_weights(held, w),
            variance_floor=0.0,
        )
    )
    if held is not None:
        pearson += held.pearson_sum(w)
    return {
        "deviance": deviance,
        **criteria,
        "log_likelihood": log_likelihood,
        "explained_deviance": explained,
        "pearson_chi2": pearson,
        "effective_df": edf,
    }


def _null_deviance_and_mu(
    model,
    y: np.ndarray,
    weights: np.ndarray,
    offset: np.ndarray | None,
    *,
    likelihood_rows: bool,
) -> tuple[float, np.ndarray]:
    """The intercept-only model's deviance and means on these rows (``fit_ops._null_state``).

    ``likelihood_rows`` says the model's own score read a held row from the
    likelihood; a fit that ended on the likelihood's rows always does.
    """
    from superglm.model.fit_ops import _null_state
    from superglm.solvers.clip_rows import on_likelihood_rows, weighted_deviance_sum

    mu, held = _null_state(
        y,
        weights,
        offset,
        model._distribution,
        model._link,
        weight_semantics=model_weight_semantics(model),
        likelihood_rows=likelihood_rows or on_likelihood_rows(model.result),
    )
    return weighted_deviance_sum(model._distribution, y, weights, mu, held), mu
