"""Fold-curve similarity helpers for cross-validation diagnostics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import FrameLike
from superglm.plotting.comparison import _build_term_comparison_data, _resolve_comparable_terms


def _both_valued(
    left: NDArray[np.float64], right: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """The points where both curves have a value.

    A fold model that never saw a level has NaN there (a gap), so two curves
    are compared on the points they share.
    """
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    shared = ~(np.isnan(left) | np.isnan(right))
    return left[shared], right[shared], shared


def _weighted_rmse(
    left: NDArray[np.float64], right: NDArray[np.float64], weights: NDArray[np.float64]
) -> float:
    left, right, shared = _both_valued(left, right)
    weights = np.asarray(weights, dtype=np.float64)[shared]
    if not float(np.sum(weights)) > 0.0:
        return float("nan")
    diff2 = (left - right) ** 2
    return float(np.sqrt(np.average(diff2, weights=weights)))


def _weighted_max_abs_diff(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> float:
    del weights
    left, right, _shared = _both_valued(left, right)
    if left.size == 0:
        return float("nan")
    return float(np.max(np.abs(left - right)))


def _curve_correlation(left: NDArray[np.float64], right: NDArray[np.float64]) -> float:
    """The curves' Pearson correlation on the finite points they share; NaN where it has none.

    It needs two such points, and both curves must vary across them: one
    shared point, or a flat curve, has no correlation, neither 1 nor 0.

    Each curve is shifted by one of its own points and scaled by its range
    before it is centred, so a curve whose range is a few units in the last
    place does not cancel (Chan, Golub and LeVeque, American Statistician
    37(3), 1983); a point within a factor of two of the shift point subtracts
    exactly (Sterbenz's lemma), and the scaled curve has range 1.
    """
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    shared = np.isfinite(left) & np.isfinite(right)
    left, right = left[shared], right[shared]
    if left.size < 2 or np.ptp(left) == 0.0 or np.ptp(right) == 0.0:
        return float("nan")
    left = (left - left[0]) / np.ptp(left)
    right = (right - right[0]) / np.ptp(right)
    return float(np.corrcoef(left, right)[0, 1])


def _pairwise_curve_similarity(
    curves: Mapping[str, NDArray[np.float64]],
    weights: NDArray[np.float64],
    *,
    labels: list[str],
) -> dict[str, pd.DataFrame]:
    """Compute pairwise fold similarity matrices for one set of evaluated curves."""
    weights = np.asarray(weights, dtype=np.float64)
    rmse = np.zeros((len(labels), len(labels)), dtype=np.float64)
    max_abs = np.zeros((len(labels), len(labels)), dtype=np.float64)
    corr = np.eye(len(labels), dtype=np.float64)

    for i, left_label in enumerate(labels):
        left = np.asarray(curves[left_label], dtype=np.float64)
        for j, right_label in enumerate(labels):
            right = np.asarray(curves[right_label], dtype=np.float64)
            rmse[i, j] = _weighted_rmse(left, right, weights)
            max_abs[i, j] = _weighted_max_abs_diff(left, right, weights)
            corr[i, j] = _curve_correlation(left, right)

    return {
        "rmse": pd.DataFrame(rmse, index=labels, columns=labels),
        "max_abs_diff": pd.DataFrame(max_abs, index=labels, columns=labels),
        "correlation": pd.DataFrame(corr, index=labels, columns=labels),
    }


def _summarize_against_fold_mean(
    curves: Mapping[str, NDArray[np.float64]],
    weights: NDArray[np.float64],
) -> pd.DataFrame:
    """Summarize each fold curve against the fold-mean curve.

    The mean at each point is over the folds that have a value there, and
    each fold is read on its own points: a fold that never saw a level
    leaves that level out of its distance rather than making it NaN. A point
    only one fold has is no mean at all (that fold's own value, at distance
    zero), so it is left out too; a fold sharing no point with another has
    no distance, NaN.
    """
    labels = list(curves)
    stacked = np.vstack([np.asarray(curves[label], dtype=np.float64) for label in labels])
    valued = ~np.isnan(stacked)
    counts = valued.sum(axis=0)
    mean_curve = np.divide(
        np.where(valued, stacked, 0.0).sum(axis=0),
        counts,
        out=np.full(stacked.shape[1], np.nan),
        where=counts > 1,
    )
    rows = []
    for label in labels:
        curve = np.asarray(curves[label], dtype=np.float64)
        rows.append(
            {
                "fold": label,
                "rmse_to_mean": _weighted_rmse(
                    curve, mean_curve, np.asarray(weights, dtype=np.float64)
                ),
                "max_abs_diff_to_mean": _weighted_max_abs_diff(
                    curve, mean_curve, np.asarray(weights, dtype=np.float64)
                ),
                "correlation_to_mean": _curve_correlation(curve, mean_curve),
            }
        )
    return pd.DataFrame(rows).set_index("fold")


def build_cv_curve_similarity(
    *,
    models: list[Any],
    X: FrameLike,
    sample_weight: NDArray | None = None,
    n_points: int = 200,
    offset: NDArray | None = None,
) -> dict[str, Any]:
    """Build fold-curve similarity diagnostics for all comparable main effects.

    ``offset`` is the rows' offset, which a smooth of the models' own offset reads.

    A correlation is NaN where two curves share fewer than two finite points
    or either is flat there, and a fold's distance to the fold mean is NaN
    where it shares no point with another fold. Models with no comparable
    main effect (for example, an intercept-only model or a random effect
    alone) return an empty dict.
    """
    labeled_models = {f"fold_{i}": model for i, model in enumerate(models) if model is not None}
    if not labeled_models or not _resolve_comparable_terms(labeled_models)[0]:
        return {}

    comparison_data = _build_term_comparison_data(
        models=labeled_models,
        terms=None,
        X=X,
        sample_weight=sample_weight,
        n_points=n_points,
        offset=offset,
    )
    result: dict[str, Any] = {}

    for term in comparison_data["terms"]:
        name = term["name"]
        family = term["family"]
        domain = term["domain"]
        series = term["series"]
        support = term["support"]

        if family == "continuous":
            weights = np.asarray(support["density"], dtype=np.float64)
        else:
            weights = np.asarray(support["density"], dtype=np.float64)

        response_curves = {
            label: np.asarray(entry["response"], dtype=np.float64)
            for label, entry in series.items()
        }
        link_curves = {
            label: np.asarray(entry["link"], dtype=np.float64) for label, entry in series.items()
        }
        labels = list(series.keys())

        result[name] = {
            "family": family,
            "domain": domain,
            "support": support,
            "curves": {
                "response": response_curves,
                "link": link_curves,
            },
            "pairwise": {
                "response": _pairwise_curve_similarity(response_curves, weights, labels=labels),
                "link": _pairwise_curve_similarity(link_curves, weights, labels=labels),
            },
            "vs_mean": {
                "response": _summarize_against_fold_mean(response_curves, weights),
                "link": _summarize_against_fold_mean(link_curves, weights),
            },
        }

    return result
