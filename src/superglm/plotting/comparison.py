"""Comparison data builders for labeled fitted-model term overlays."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._link_display import transform_for_link
from superglm._row_arrays import holds_dates
from superglm.features.categorical import Categorical
from superglm.features.factor_smooth import population_curve_shift
from superglm.features.grouping import native_by_text
from superglm.features.missing import numbers_of
from superglm.features.numeric import Numeric
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.piecewise import Piecewise
from superglm.features.polynomial import Polynomial
from superglm.features.spline import _SplineBase
from superglm.plotting.common import _exposure_kde, level_texts, level_weights, value_range


def _normalize_models(models: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize the labeled model mapping and validate that it is non-empty."""
    normalized = dict(models)
    if not normalized:
        raise ValueError("models must contain at least one fitted model.")
    return normalized


def _comparison_family(spec) -> str | None:
    """Map a feature spec to its comparison family."""
    if isinstance(spec, Categorical | OrderedCategorical):
        return "level"
    # Piecewise is continuous: `spec.score` on a shared grid answers it exactly,
    # past both boundary knots too.
    if isinstance(spec, Numeric | Piecewise | Polynomial | _SplineBase):
        return "continuous"
    return None


def _feature_beta(model, term: str) -> NDArray[np.float64]:
    """Extract the fitted coefficient block for one feature."""
    groups = model._feature_groups(term)
    return np.concatenate([np.asarray(model.result.beta[g.sl], dtype=np.float64) for g in groups])


def _resolve_comparable_terms(
    models: Mapping[str, Any],
    terms: str | list[str] | tuple[str, ...] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Resolve overlapping comparable terms across all supplied models."""
    normalized = _normalize_models(models)
    model_items = list(normalized.items())
    first_label, first_model = model_items[0]
    del first_label

    if terms is None:
        candidate_terms = list(first_model._feature_order)
    elif isinstance(terms, str):
        candidate_terms = [terms]
    else:
        candidate_terms = list(terms)

    resolved: list[str] = []
    skipped: dict[str, str] = {}

    for term in candidate_terms:
        if term not in first_model._specs:
            skipped[term] = "not a main effect in the reference model"
            continue

        families = []
        missing = False
        for _, model in model_items:
            if term not in model._specs:
                missing = True
                break
            family = _comparison_family(model._specs[term])
            if family is None:
                missing = True
                break
            families.append(family)

        if missing:
            skipped[term] = "missing or unsupported in one or more models"
            continue

        if len(set(families)) != 1:
            skipped[term] = "incompatible term families across models"
            continue

        resolved.append(term)

    return resolved, skipped


def _shared_continuous_domain(
    X: EagerFrame, term: str, n_points: int
) -> dict[str, NDArray[np.float64]]:
    """Build a shared continuous x-grid from the passed comparison data."""
    values = X.column_array(term, dtype=np.float64)
    return {"x": np.linspace(*value_range(values), n_points)}


def _points_on(spec: Any, X: EagerFrame, term: str, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``x``, or an equal-length grid over ``X[term]`` on ``spec``'s own date axis when ``term`` holds dates."""
    values = X.column_array(term)
    if not holds_dates(values):
        return x
    return np.linspace(*value_range(numbers_of(spec, values)), len(x))


def _model_level_order(spec) -> list[str]:
    """The level order a fitted level term reports in, as text.

    An ordered term's declared order; a grouped categorical's original levels,
    which is how its term inference expands the groups; otherwise the fitted
    universe, which keeps native order (1, 2, 10, not "1", "10", "2").
    """
    if isinstance(spec, OrderedCategorical):
        return [str(level) for level in spec._ordered_levels]
    grouping = getattr(spec, "_grouping", None)
    if grouping is not None:
        return [str(level) for level in grouping.all_original_levels]
    return [str(level) for level in spec._levels]


def _shared_level_domain(
    models: Mapping[str, Any],
    X: EagerFrame,
    term: str,
) -> dict[str, list[str]]:
    """Build a shared categorical/ordered level domain in model order.

    An ordered term's order wins; otherwise the first model's fitted order.
    Observed labels the model order lacks follow in row order.
    """
    specs = [model._specs[term] for model in models.values()]
    spec = next((s for s in specs if isinstance(s, OrderedCategorical)), specs[0])

    observed_levels = [str(level) for level in level_texts(term, X).drop_duplicates().tolist()]
    observed = set(observed_levels)
    merged = [level for level in _model_level_order(spec) if level in observed]
    placed = set(merged)
    merged.extend(level for level in observed_levels if level not in placed)
    return {"levels": merged}


def _native_level_values(X: EagerFrame, term: str, labels: list[str]) -> NDArray:
    """The column's own values for the domain's text labels, as predict receives them.

    A fitted universe keeps native types, so an integer-coded categorical
    refuses the text "1" as an unseen level.
    """
    native = native_by_text(pd.Series(X.column_array(term), name=term).drop_duplicates().tolist())
    return np.asarray([native.get(label, label) for label in labels], dtype=object)


def _score_levels(spec, levels: NDArray, beta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Score a level term on ``levels``, NaN at a level the model did not estimate.

    A fold model has no estimate at a level its training rows lack, whatever
    its unseen policy (``"base"`` or a group policy would score it without
    refusing; a level from ``cross_validate``'s shared universe is pinned and
    scores at the pin). Each is a gap in the curve, not a value or a failure
    of the comparison. Only the other levels are scored, one by one only when
    the model refuses them together.
    """
    values = np.full(len(levels), np.nan, dtype=np.float64)
    scored = np.flatnonzero(~_unestimated_points(spec, levels))
    if scored.size == 0:
        return values
    try:
        values[scored] = spec.score(levels[scored], beta)
    except ValueError:
        for index in scored:
            try:
                values[index] = spec.score(levels[index : index + 1], beta)[0]
            except ValueError:
                continue
    return values


def _unestimated_points(spec, points: NDArray) -> NDArray[np.bool_]:
    """Which level points ``spec`` has no estimate at.

    Levels, or specials, it holds pinned with no training rows, and on a
    Categorical any level outside its universe (an ordered term refuses one).
    Labels compare as text, as the comparison domain names them. A grouped term
    reads each member at its group: a member whose group is pinned or outside
    its universe is a gap whatever its unseen policy; one whose group it
    estimated reads that estimate, rows of its own or not.
    """
    pinned = {
        str(level)
        for level in (*getattr(spec, "_pinned_levels", ()), *getattr(spec, "_pinned_specials", ()))
    }
    grouping = getattr(spec, "_grouping", None)
    group_of = (
        {}
        if grouping is None
        else {str(level): str(group) for level, group in grouping.original_to_group.items()}
    )
    # None when the term refuses a level outside its universe itself.
    fitted = {str(level) for level in spec._levels} if isinstance(spec, Categorical) else None

    def unestimated(label: str) -> bool:
        # The fitted level the point is read at; None for a label the grouping lacks.
        level = label if grouping is None else group_of.get(label)
        return label in pinned or level in pinned or (fitted is not None and level not in fitted)

    return np.array([unestimated(label) for label in map(str, points)], dtype=bool)


def _support_payload(
    family: str,
    X: EagerFrame,
    term: str,
    sample_weight: NDArray[np.float64] | None,
    domain: dict[str, Any],
) -> dict[str, Any] | None:
    """Build one shared support payload from the passed comparison data."""
    if sample_weight is None:
        sample_weight = np.ones(len(X), dtype=np.float64)

    if family == "continuous":
        values = X.column_array(term, dtype=np.float64)
        weights = np.asarray(sample_weight, dtype=np.float64)
        grid = np.asarray(domain["x"], dtype=np.float64)
        density = _exposure_kde(values, weights, grid)
        return {"x": grid, "density": density}

    grouped = level_weights(term, X, sample_weight)
    levels = list(domain["levels"])
    weights = np.array([float(grouped.get(level, 0.0)) for level in levels], dtype=np.float64)
    return {"levels": levels, "density": weights}


def _build_term_comparison_data(
    *,
    models: Mapping[str, Any],
    terms: str | list[str] | tuple[str, ...] | None,
    X: FrameLike | EagerFrame,
    sample_weight: NDArray | None = None,
    support_by_label: Mapping[str, dict[str, Any]] | None = None,
    n_points: int = 200,
    offset: NDArray | None = None,
) -> dict[str, Any]:
    """Build normalized per-term comparison data for labeled fitted models.

    A smooth of a model's own offset reads it as the column ``OFFSET``, which
    the frame carries when ``offset`` is given; without it that term is skipped.
    """
    from superglm.offset_input import OFFSET, offset_frame

    normalized_models = _normalize_models(models)
    frame = as_eager_frame(X)
    if offset is not None:
        frame = as_eager_frame(offset_frame(next(iter(normalized_models.values())), frame, offset))
    resolved_terms, skipped = _resolve_comparable_terms(normalized_models, terms=terms)
    if OFFSET in resolved_terms and OFFSET not in frame.columns:
        resolved_terms.remove(OFFSET)
        skipped[OFFSET] = "a smooth of the models' own offset, which X does not carry"
    if not resolved_terms:
        raise ValueError("No comparable main-effect terms were found for the supplied models.")

    sample_weight_arr = (
        None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    )
    normalized_support = (
        None
        if support_by_label is None
        else {
            label: {**support_data, "X": as_eager_frame(support_data["X"])}
            for label, support_data in support_by_label.items()
        }
    )
    # The grid and levels span the rows of positive weight: a row of weight zero is
    # no support, so it sets no range and adds no level (all rows when none has weight).
    domain_frame = frame
    if sample_weight_arr is not None:
        positive = sample_weight_arr > 0.0
        if positive.any() and not positive.all():
            domain_frame = as_eager_frame(frame.take_rows(np.flatnonzero(positive)))
    payload_terms: list[dict[str, Any]] = []

    for term in resolved_terms:
        family = _comparison_family(next(iter(normalized_models.values()))._specs[term])
        if family == "continuous":
            domain = _shared_continuous_domain(domain_frame, term, n_points)
            x = np.asarray(domain["x"], dtype=np.float64)
            series = {}
            for label, model in normalized_models.items():
                spec = model._specs[term]
                at = _points_on(spec, domain_frame, term, x)
                link = np.asarray(spec.score(at, _feature_beta(model, term)), dtype=np.float64)
                beta = np.asarray(model.result.beta)
                shift = population_curve_shift(
                    term, spec, at, model._interaction_specs, model._groups, beta
                )
                series[label] = {"link": link + shift}
        else:
            domain = _shared_level_domain(normalized_models, domain_frame, term)
            levels = _native_level_values(domain_frame, term, domain["levels"])
            series = {
                label: {
                    "link": _score_levels(model._specs[term], levels, _feature_beta(model, term)),
                }
                for label, model in normalized_models.items()
            }

        # A term's response curve is what the editor shows for it: a relativity on
        # a log, shifted log or logit link, the added amount on any other.
        for label, entry in series.items():
            transform = transform_for_link(normalized_models[label]._link)
            entry["response"] = transform.to_display(entry["link"])

        if normalized_support is None:
            support = _support_payload(family, frame, term, sample_weight_arr, domain)
        else:
            support_series: dict[str, Any] = {}
            for label, support_data in normalized_support.items():
                support_series[label] = _support_payload(
                    family,
                    support_data["X"],
                    term,
                    cast(NDArray | None, support_data.get("sample_weight")),
                    domain,
                )
            support = {"mode": "by_label", "series": support_series}

        payload_terms.append(
            {
                "name": term,
                "family": family,
                "domain": domain,
                "series": series,
                "support": support,
            }
        )

    # The response axis reads as the models' curves do: relativities around 1, or
    # added amounts around 0; models that disagree share no title or baseline.
    kinds = {transform_for_link(model._link).kind for model in normalized_models.values()}
    response_axis = (
        {"title": "Relativity", "no_effect": 1.0}
        if kinds <= {"relativity"}
        else {"title": "Effect", "no_effect": 0.0}
        if kinds == {"additive"}
        else {"title": "Relativity or effect", "no_effect": None}
    )
    return {
        "kind": "term_comparison",
        "terms": payload_terms,
        "skipped_terms": skipped,
        "response_axis": response_axis,
    }


def plot_term_comparison(
    *,
    models: Mapping[str, Any],
    terms: str | list[str] | tuple[str, ...] | None = None,
    X: FrameLike,
    sample_weight: NDArray | None = None,
    support_by_label: Mapping[str, dict[str, Any]] | None = None,
    engine: str = "plotly",
    n_points: int = 200,
    title: str | None = None,
    subtitle: str | None = None,
    plotly_style: dict[str, Any] | None = None,
):
    """Overlay fitted main-effect curves or levels across multiple models.

    Parameters
    ----------
    models : Mapping[str, SuperGLM]
        Mapping from display label to fitted model. All models must have at
        least one comparable main-effect term in common.
    terms : str, sequence of str, or None, default None
        Term name(s) to compare. ``None`` compares all comparable main-effect
        terms shared by the models.
    X : pandas or eager Polars DataFrame
        Evaluation data defining the shared continuous grid or level domain
        and the default support overlay.
    sample_weight : NDArray or None, default None
        Optional observation weights for the shared support density or level
        weight bars when ``support_by_label`` is ``None``. Rows of weight zero
        are left out of the grid and level domain.
    support_by_label : Mapping[str, dict] or None, default None
        Optional per-model support overrides keyed by model label, each
        containing ``"X"`` and optional ``"sample_weight"``.
    engine : {"plotly"}, default "plotly"
        Plotting backend. Only ``"plotly"`` is currently supported.
    n_points : int, default 200
        Number of evaluation points for continuous term curves.
    title : str or None, default None
        Optional figure title.
    subtitle : str or None, default None
        Optional figure subtitle.
    plotly_style : dict or None, default None
        Optional Plotly layout and trace styling overrides.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive comparison figure overlaying the requested terms.

    Raises
    ------
    ValueError
        If no comparable main-effect terms are found or ``engine != "plotly"``.
    """
    payload = _build_term_comparison_data(
        models=models,
        terms=terms,
        X=X,
        sample_weight=sample_weight,
        support_by_label=support_by_label,
        n_points=n_points,
    )
    if engine != "plotly":
        raise ValueError("engine='plotly' is the only supported comparison backend.")
    from superglm.plotting.comparison_plotly import plot_term_comparison_plotly

    return plot_term_comparison_plotly(
        payload,
        title=title,
        subtitle=subtitle,
        style=plotly_style,
    )
