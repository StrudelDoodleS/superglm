"""SuperLSS terms in the shape ``EditableTerm`` is built from.

``term_from_inference`` reads a SuperGLM ``TermInference``. A SuperLSS term
arrives as a ``ParameterTermEffect``, so :class:`LSSTermInference` carries the
same fields, with the effect on the parameter's link scale in ``log_relativity``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.terms import ParameterTermEffect
from superglm.editor._types import EditableTerm
from superglm.editor.terms import (
    chart_points,
    term_from_inference,
    term_type_from_spec,
    term_weights_from_data,
)
from superglm.features.points import TermPoint
from superglm.features.spline import _SplineBase
from superglm.inference._term_helpers import _build_spline_metadata
from superglm.inference._term_types import SplineMetadata, _safe_exp


@dataclass(frozen=True)
class LSSTermInference:
    """The fields ``term_from_inference`` reads, for one term of one predictor.

    ``log_relativity`` is the link-scale effect. The interval is stored as
    ``exp`` of its link-scale ends, as a SuperGLM's is, and as the ends
    themselves, which ``term_from_inference`` keeps: ``exp`` clips an end beyond
    the float64 range, as a native effect far from zero can be.
    """

    name: str
    kind: str
    x: NDArray[np.float64] | None
    levels: list[str] | None
    log_relativity: NDArray[np.float64]
    ci_lower: NDArray[np.float64] | None
    ci_upper: NDArray[np.float64] | None
    active: bool
    centering_mode: str
    edf: float
    smoothing_lambda: float | dict[str, float] | None
    monotone: str | None
    spline: SplineMetadata | None
    ci_lower_log_effect: NDArray[np.float64] | None = None
    ci_upper_log_effect: NDArray[np.float64] | None = None
    smooth_curve: None = None
    points: tuple[TermPoint, ...] = ()


def _smoothing_lambda(lambdas: Mapping[str, float]) -> float | dict[str, float] | None:
    if not lambdas:
        return None
    if len(lambdas) == 1:
        return float(next(iter(lambdas.values())))
    return {name: float(value) for name, value in lambdas.items()}


def levels_without_rows_here(spec: Any) -> set[str]:
    """Return categorical levels pinned to a splice piece's reference level for lack of rows there.

    These levels are recorded from other pieces of the splice by
    ``distributional.splice_levels`` and have no coefficient of their own, so the
    editor omits them from the piece's term while keeping the remaining levels editable.
    """
    if not getattr(spec, "_levels_elsewhere", ()):
        return set()
    return {str(level) for level in getattr(spec, "_pinned_levels", ())}


def _original_levels(
    effect: ParameterTermEffect, spec: Any
) -> tuple[list[str] | None, list[int] | slice]:
    """Return the levels shown in the editor and each level's index in ``effect``.

    Levels pinned from other pieces of a splice have no rows in this piece and are
    omitted. A collapsed term lists every remaining original level at its group's
    effect so individual members can be selected, ungrouped or weighted on their own.
    """
    if effect.levels is None:
        return None, slice(None)
    grouping, hidden = getattr(spec, "_grouping", None), levels_without_rows_here(spec)
    position = {str(level): i for i, level in enumerate(effect.levels) if str(level) not in hidden}
    if grouping is None:
        return [effect.levels[i] for i in position.values()], list(position.values())
    group_of = grouping.original_to_group
    shown = [str(v) for v in grouping.all_original_levels if str(group_of[v]) in position]
    return shown, [position[str(group_of[level])] for level in shown]


def lss_term_inference(
    key: str, effect: ParameterTermEffect, spec: Any, *, with_se: bool
) -> LSSTermInference:
    """``effect`` of the term ``key`` names, fitted as ``spec``, as the editor reads a term."""
    levels, take = _original_levels(effect, spec)
    return LSSTermInference(
        name=key,
        kind=effect.kind,
        x=effect.x,
        levels=levels,
        log_relativity=effect.effect[take],
        ci_lower=_safe_exp(effect.lower[take]) if with_se else None,
        ci_upper=_safe_exp(effect.upper[take]) if with_se else None,
        ci_lower_log_effect=np.array(effect.lower[take], dtype=np.float64) if with_se else None,
        ci_upper_log_effect=np.array(effect.upper[take], dtype=np.float64) if with_se else None,
        active=True,
        centering_mode="native",
        edf=effect.edf,
        smoothing_lambda=_smoothing_lambda(effect.lambdas),
        monotone=None,
        spline=_build_spline_metadata(spec) if isinstance(spec, _SplineBase) else None,
        points=effect.points,
    )


def lss_editable_terms(view, keys, *, n_points, with_se: bool, train) -> dict[str, EditableTerm]:
    """The editable terms for ``keys`` of ``view``, weighted by the ``train`` rows' exposure.

    Each carries the values a shaped range is counted on (``shape_support``).
    """
    # Imported here: the shape tools read the view, which builds its terms from this module.
    from superglm.editor.shapes import shape_support

    editable: dict[str, EditableTerm] = {}
    for key in keys:
        points = chart_points(
            n_points, view._specs[key], train.X, train.sample_weight, key, view.column_of(key)
        )
        inference = view.term_inference(key, with_se=with_se, n_points=points)
        term = term_from_inference(inference)
        term.metadata["n_points"] = points
        term.metadata["term_type"] = term_type_from_spec(view._specs[key])
        if term.metadata["term_type"] == "piecewise":
            # A carried edit reads whether the term holds flat or continues its end slopes.
            term.metadata["extrapolation"] = view._specs[key].extrapolation
        if term.metadata["term_type"] == "numeric":
            # Shown against its column's training centre; a Refit's carry puts this back.
            term.metadata["anchor_log_effect"] = view.reference_log_effect(key)
        term.weights = term_weights_from_data(
            train.X, train.sample_weight, view.column_of(key), term, view._specs[key]
        )
        term.metadata["shape_support"] = shape_support(
            view, key, term.x, train.X, train.sample_weight
        )
        editable[key] = term
    return editable
