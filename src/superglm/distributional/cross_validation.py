"""What ``superglm.cross_validate`` reads of a SuperLSS.

Each fold is fitted on its training rows and scored on its held-out rows, with
any smoothing selection inside the fold. The built-in scores are the
negative log-likelihood and the CRPS, both proper (Gneiting and Raftery, 2007),
and the Gini and actual over expected of the conditional mean. A score is a
ratio of sums, so ``cross_validate`` pools it across folds the same way.

Rows with truncation or censoring bounds are scored by the negative
log-likelihood alone: minus the log probability or density of what was
observed inside each row's truncation window. This score is proper when a
row's censoring or truncation limit is conditionally independent of the
outcome given the covariates (Diks, Panchenko and van Dijk, *J. Econometrics*
163(2), 2011, lemma 1; Rindt et al., *AISTATS* 2022, lemma 1). The CRPS, Gini
and actual over expected treat a recorded limit as an observed outcome, so the
data-generating model need not score best; the standard survival-adapted CRPS
is not proper either (Rindt et al., 2022, section 3.1).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.distributional._common import require_laws
from superglm.distributional.checks.scores import (
    _retained_crps,
    _retained_log_score,
    _scoring_rows,
    has_closed_form_crps,
)
from superglm.distributional.family import (
    DefaultPredictionFamily,
    DistributionFunctionFamily,
    family_label,
    no_mean,
    observed_rows,
)
from superglm.distributional.observation import ResponseBounds, unvalidated_bound_arrays
from superglm.distributional.offsets import (
    offset_columns,
    shape_fit_offsets,
    sources_of,
    sum_offset_sources,
    take_offset,
)
from superglm.distributional.rebuild import unfitted_clone
from superglm.distributional.response import (
    require_scalar_response,
    response_spec,
    unvalidated_response,
)
from superglm.distributional.solver.solver import require_curvature
from superglm.distributional.weights import (
    UnsupportedLikelihoodContractError,
    resolve_likelihood_weights,
)
from superglm.model.binding_ops import bind_feature_templates
from superglm.validation import _fold_gini

logger = logging.getLogger(__name__)


def _nll_parts(model, X, y, *, sample_weight=None, offset=None, **bounds) -> tuple[float, float]:
    """Total negative log-likelihood and the rows' likelihood size.

    ``bounds`` forwards per-row ``truncation`` and ``censored`` arguments to
    ``_scoring_rows`` when any row is bounded.
    """
    fitted = model._require_fitted()
    rows = _scoring_rows(fitted, X, y, sample_weight=sample_weight, offsets=offset, **bounds)
    return float(np.sum(_retained_log_score(fitted, rows))), float(rows.aggregation_mass.sum())


def _crps_parts(model, X, y, *, sample_weight=None, offset=None) -> tuple[float, float]:
    """Total CRPS and the rows' likelihood size.

    NaN for a family with neither a closed form nor a distribution function, or
    where the numeric route cannot resolve the integral, so the fold keeps its
    other scores. The mean CRPS
    then leaves that fold out, so the reason is logged. A prediction that fails is
    not one of these: it fails the fold.
    """
    require_scalar_response(model.family, "crps")
    fitted = model._require_fitted()
    rows = _scoring_rows(fitted, X, y, sample_weight=sample_weight, offsets=offset)
    mass = rows.aggregation_mass
    theta = np.asarray(
        fitted._predict_parameters_resolved(rows.frame, rows.offsets), dtype=np.float64
    )
    try:
        scores = _retained_crps(fitted, rows, method="auto", n_nodes=64, theta=theta)
    except (NotImplementedError, UnsupportedLikelihoodContractError, ValueError) as refusal:
        logger.warning("A fold has no CRPS, and the mean CRPS leaves it out: %s", refusal)
        return float("nan"), float(mass.sum())
    return float(np.sum(mass * scores)), float(mass.sum())


def _scored_means(
    model, X, y, sample_weight, offset
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
    """The response, conditional mean and weight of the rows with positive weight."""
    rows = _scoring_rows(model._require_fitted(), X, y, sample_weight=sample_weight, offsets=offset)
    weights = (
        None if sample_weight is None else np.asarray(sample_weight, np.float64)[rows.positions]
    )
    fitted = model._require_fitted()
    theta = fitted._predict_parameters_resolved(rows.frame, rows.offsets)
    require_laws(fitted.family, theta, rows.positions, rows.n_observations, "a score of the mean")
    mean = np.asarray(fitted.family.default_prediction(theta), dtype=np.float64)
    return rows.response, mean, weights


def _actual_expected_parts(model, X, y, *, sample_weight=None, offset=None) -> tuple[float, float]:
    """Weighted actual and weighted expected totals."""
    require_scalar_response(model.family, "actual_expected")
    response, mean, weights = _scored_means(model, X, y, sample_weight, offset)
    if weights is None:
        return float(np.sum(response)), float(np.sum(mean))
    return float(np.sum(weights * response)), float(np.sum(weights * mean))


def _gini(model, X, y, *, sample_weight=None, offset=None) -> float:
    """Normalized Gini of the conditional mean; NaN where the rows' total is not positive."""
    require_scalar_response(model.family, "gini")
    return _fold_gini(*_scored_means(model, X, y, sample_weight, offset))


def parts_ratio(numerator: float, denominator: float) -> float:
    """A score from its parts; NaN where a zero denominator leaves it undefined."""
    return float(numerator / denominator) if denominator != 0.0 else float("nan")


def _parts_quotient(parts):
    def score(model, X, y, *, sample_weight=None, offset=None) -> float:
        return parts_ratio(*parts(model, X, y, sample_weight=sample_weight, offset=offset))

    return score


_MEAN_SCORES = ("gini", "actual_expected")
_POOLED_PARTS = {
    "nll": _nll_parts,
    "crps": _crps_parts,
    "actual_expected": _actual_expected_parts,
}
_SCORERS = {
    "nll": _parts_quotient(_nll_parts),
    "crps": _parts_quotient(_crps_parts),
    "gini": _gini,
    "actual_expected": _parts_quotient(_actual_expected_parts),
}


class RowBounds(NamedTuple):
    """Resolved truncation and censoring bounds for a ``cross_validate`` call.

    ``arrays`` holds the ``(lower, upper, censored)`` arrays of length ``n``
    passed to each fold's fit and scorer, with ineffective lower bounds cleared
    on positive-weight rows; zero-weight entries are left unvalidated. ``read``
    holds the effective :class:`ResponseBounds` over positive-weight rows only,
    and ``plan`` is the family's likelihood plan bound to those rows.
    """

    arrays: Any
    read: ResponseBounds
    plan: Any

    def at(self, rows: NDArray) -> dict[str, Any]:
        """Return ``truncation`` and ``censored`` keyword arguments sliced at ``rows``."""
        lower, upper, censored = (each[rows] for each in self.arrays)
        return {"truncation": (lower, upper), "censored": censored}

    def refuse_training_rows(self, model, splits) -> None:
        """Raise before fitting if any fold trains on bounded rows that ``model.fit`` refuses.

        Folds whose training rows are all complete are skipped. Curvature
        compatibility depends only on whether a fold's training set contains
        any bounded row, not on which rows, so the full-table ``plan`` suffices.
        """
        rows = np.union1d(self.read.truncated_rows(), self.read.censored_rows())
        rows = self.plan.weights.input_positions[rows]
        if any(np.isin(rows, train).any() for train, _ in splits):
            require_curvature(model.family, self.plan, model._coefficient_curvature, model._cluster)


class LSSFolds:
    """How ``cross_validate`` clones, fits, reads and scores a SuperLSS's folds."""

    offset_argument = "offsets"
    warm_argument = "lambdas"
    # A Fellner-Schall search can take longer from another fold's smoothing than from
    # its own data-scaled start, and can reach its iteration limit.
    default_warm_start = False

    @staticmethod
    def default_fit_mode(fit_kwargs: Mapping[str, Any]) -> str:
        """``fit`` holds given smoothing fixed; with none given, each fold estimates its own."""
        return "fit" if "lambdas" in fit_kwargs else "fit_reml"

    def refuse_fit(self, fit_mode: str, fit_kwargs: Mapping[str, Any]) -> None:
        """Refuse a fixed-smoothing fit that names no smoothing for a fitted model's penalties."""
        if fit_mode != "fit" or "lambdas" in fit_kwargs:
            return
        missing = self.unset_smoothing()
        if missing:
            raise ValueError(
                f"fit_mode='fit' holds smoothing fixed, but {missing} have none set. Use "
                "fit_mode='fit_reml' to estimate it in each fold, or pass "
                "fit_kwargs={'lambdas': {...}}."
            )

    def row_bounds(self, truncation, censored, y, row_weights) -> RowBounds | None:
        """Validate and return :class:`RowBounds` over positive-weight rows, or ``None``.

        Returns ``None`` when no positive-weight row carries an effective bound
        under the same distribution-support rule :func:`superglm.compare` uses
        (for example ``truncation=(None, None)``, or ``(0, None)`` on a
        positive continuous family). Binding the likelihood here refuses any
        row assigned zero probability by the family, naming its input position,
        before any fold is fitted.
        """
        from superglm.evaluation.bounded import require_bounds, rows_bounded, support_floor

        if getattr(self.model, "_model", None) is not None:
            require_bounds(self.model._model, "the model", truncation, censored)
        family, n, floor = self.family, len(y), support_floor([self.family])
        if not rows_bounded(truncation, censored, n, row_weights > 0.0, floor, y):
            return None
        weights = self._weights(row_weights, n)
        arrays, rows = unvalidated_bound_arrays(truncation, censored, n), weights.input_positions
        seen: Any = observed_rows(family, y[rows], arrays, rows)
        plan, read = family.bind_likelihood(y[rows], weights, seen), seen.bounds.on_support(floor)
        lower = np.array(arrays[0])
        lower[rows] = read.lower  # Drop ineffective lower bounds so no fold receives them.
        return RowBounds((lower, *arrays[1:]), read, plan)

    def _weights(self, w, n: int):
        """Resolve sample weights ``w`` for ``n`` rows under the model's weight contract."""
        return resolve_likelihood_weights(w, n_observations=n, contract=self.model._weight_contract)

    def unset_smoothing(self) -> list[str]:
        """Penalty names not fixed by a declaration on a fitted model; empty when unfitted."""
        if self.model._model is None:
            return []
        return [
            component.name
            for component in self.model._model.layout.penalties
            if component.lambda_policy is None or component.lambda_policy.mode != "fixed"
        ]

    scorers = _SCORERS
    pooled_parts = _POOLED_PARTS
    # Refusal message for model types that take no truncation= or censored= here, or None.
    bounds_refusal: str | None = None
    # A fold is read for its predictions and curves, not its training diagnostics.
    fold_fit_kwargs: Mapping[str, Any] = {"retain_rows": False}

    row_cost_label = "Log score"

    drops_zero_weight_rows = True
    # Whether pandas Series inputs for y, sample_weight or groups must match the frame's index
    # in row order; otherwise cross_validate reads them by position.
    rows_by_label = False

    offset_refusal = (
        "Declare SuperLSS offsets on predictor helpers with offset=, not cross_validate"
    )

    def __init__(self, model) -> None:
        self.model = model

    @property
    def family(self) -> Any:
        """The family whose response contract the input rows follow."""
        return self.model.family

    def offset_declarations(self) -> dict[str, Any]:
        """Predictors that may declare offsets, keyed by their ``predict`` offset prefix."""
        return {"": self.model._predictors}

    @property
    def default_scoring(self) -> tuple[str, ...]:
        """Every built-in score the family has: a CRPS needs a closed form or a CDF."""
        if self.prediction_shape:
            return ("nll",)
        family = self.family
        has_crps = has_closed_form_crps(family) or isinstance(family, DistributionFunctionFamily)
        missing = () if has_crps else ("crps",)
        if not isinstance(family, DefaultPredictionFamily):
            missing += _MEAN_SCORES
        return tuple(name for name in _SCORERS if name not in missing)

    @property
    def prediction_shape(self) -> tuple[int, ...]:
        return response_spec(self.family).shape

    def canonicalize_response(self, y, frame):
        """Validate labels on the original rows, keeping values raw until each fold selects."""
        return unvalidated_response(
            y,
            family=self.family,
            n_rows=len(frame),
            input_index=getattr(frame.native, "index", None),
        )

    def validate_scorers(self, scorers, bounds=None):
        for name, scorer in scorers.items():
            if name != "nll" and scorer is self.scorers.get(name):
                if bounds is not None:
                    raise ValueError(
                        f"{name!r} cannot score truncated or censored rows: it treats a "
                        "recorded limit as an observed outcome. Use scoring='nll' for the log "
                        "score of what was observed, or pass a custom scorer."
                    )
                require_scalar_response(self.family, name)
                if name in _MEAN_SCORES and not isinstance(self.family, DefaultPredictionFamily):
                    raise NotImplementedError(
                        f"{family_label(self.family)} {no_mean(self.family)}, so {name!r} has no "
                        "mean to score; use 'nll' or 'crps'"
                    )

    def read_columns(self, frame) -> tuple[str, ...]:
        """The columns the predictors read: their terms and their interactions' parents, with the
        one ``cluster=`` names."""
        names = [
            name
            for predictor in self.model._predictors
            for name in (
                *predictor.features,
                *offset_columns((predictor,)),
                *(
                    parent
                    for spec in predictor.interaction_specs.values()
                    for parent in spec.parent_names
                ),
            )
        ]
        if self.model._cluster is not None:
            names.append(self.model._cluster)
        return tuple(sorted(dict.fromkeys(names), key=repr))

    def weights_must_be_positive(self) -> bool:
        """The fit resolves zero weights itself, by dropping those rows."""
        return False

    def prepare_offset(self, offset, frame, sample_weight):
        """Held-out replacements for declared arrays; fit sources stay on templates."""
        if offset is not None:
            raise ValueError(self.offset_refusal)
        arrays = {}
        for prefix, predictors in self.offset_declarations().items():
            shaped = shape_fit_offsets(predictors, frame)
            for p in predictors:
                if any(not isinstance(s, str) for s in sources_of(p)):
                    arrays[f"{prefix}{p.name}"] = tuple(
                        v
                        for s, v in zip(sources_of(p), shaped[p.name], strict=True)
                        if not isinstance(s, str)
                    )
        kept = self._weights(sample_weight, len(frame)).input_positions
        dropped = np.setdiff1d(np.arange(len(frame)), kept)
        replacements = {}
        for name, values in sum_offset_sources(arrays, kept).items():
            # Zero-weight rows are predicted only; one with a non-finite offset stays NaN.
            own = [pd.to_numeric(pd.Series(v[dropped]), errors="coerce") for v in arrays[name]]
            total = np.sum([v.to_numpy(np.float64) for v in own], axis=0)
            replacements[name] = np.empty(len(frame))
            replacements[name][kept] = values
            replacements[name][dropped] = np.where(np.isfinite(total), total, np.nan)
        return replacements or None

    def fit_offset_kwargs(self, offset) -> dict:
        """The public fit receives no offsets; its declarations have been sliced."""
        return {}

    def level_bindings(self, frame, sample_weight, offset=None) -> dict[str, dict[Any, Any]]:
        """Each predictor's level universes and bases on the rows the fit keeps.

        A SuperLSS fit drops a row of weight zero before it reads anything, so the
        levels are read from the retained rows alone, under the weights the fit
        reads them under: physical rows under prior weights, the counts under
        frequency weights. ``offset`` is not read: every predictor's offset
        term is a term on its own column of ``frame``.
        """
        resolved = self._weights(sample_weight, len(frame))
        if resolved.provenance.dropped_count:
            frame = as_eager_frame(frame.take_rows(resolved.input_positions))
        return {
            predictor.name: bind_feature_templates(
                tuple(predictor.features.items()), frame, resolved.geometry_values
            )
            for predictor in self.model._predictors
        }

    def estimator(self, bindings: Mapping[str, Mapping[Any, Any]], *, rows=None):
        """A fresh unfitted copy with the shared level universes; the model is not changed."""
        clone = unfitted_clone(self.model)
        if rows is not None:
            clone._predictors = tuple(
                replace(p, offset=take_offset(getattr(p, "offset", None), rows))
                for p in clone._predictors
            )
        for predictor in clone._predictors:
            for name, binding in bindings[predictor.name].items():
                predictor.features[name].apply_level_binding(binding)
        return clone

    def fit_summary(self, estimator, fit_mode: str) -> dict[str, Any]:
        result = estimator.result_
        summary = {
            "converged": bool(result.converged),
            "n_iter": result.n_inner_iter,
            "effective_df": result.total_effective_df,
        }
        if fit_mode == "fit_reml":
            summary["n_reml_iter"] = int(result.n_smoothing_iter)
        return summary

    def live_lambdas(self, estimator) -> dict[str, float]:
        """The fit's smoothing parameters, less each term with a component on its last stop.

        A search started at the infinity face or the cap cannot reach another
        fold's optimum, and a term's penalties start cold together.
        """
        stuck = {
            *estimator.exact_face_components_,
            *(estimator.smoothing_unresolved_upper_bound_ or ()),
        }
        cold_terms = {name.rpartition("#")[0] for name in stuck}
        return {
            name: float(value)
            for name, value in estimator.smoothing_parameters_.items()
            if name.rpartition("#")[0] not in cold_terms
        }

    def row_costs(self, estimator, X, y, sample_weight, offset) -> NDArray[np.float64]:
        """Each row's log score; a row of zero weight scores nothing."""
        fitted = estimator._require_fitted()
        rows = _scoring_rows(fitted, X, y, sample_weight=sample_weight, offsets=offset)
        costs = np.zeros(rows.n_observations, dtype=np.float64)
        costs[rows.positions] = _retained_log_score(fitted, rows)
        return costs

    def predict(self, estimator, X, offset) -> NDArray[np.float64]:
        """``predict``, without its warning for rows with no value of a parameter:
        ``cross_validate`` names them once, by their position in the whole frame."""
        from superglm.model.base import no_mean_warning_quiet

        with no_mean_warning_quiet():
            return np.asarray(estimator.predict(X, offsets=offset), dtype=np.float64)

    def no_value_rows(self, estimator, predictions) -> NDArray[np.bool_]:
        """The rows of ``predict``'s values with no value of a parameter: their NaNs."""
        del estimator
        values = np.asarray(predictions)
        return np.isnan(values).reshape(len(values), -1).any(axis=1)

    def curve_similarity(self, estimators, X, sample_weight, offset) -> None:
        """None: the editor's Cross-validation tab draws a SuperLSS's fold curves."""
        del estimators, X, sample_weight, offset
