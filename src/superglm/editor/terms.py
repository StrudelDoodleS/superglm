"""Term extraction, weighting, and offset scoring for editor sessions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.editor._types import EditableTerm
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.features._spline_runtime import on_axis
from superglm.features.missing import numbers_of
from superglm.features.ordered_categorical import _declared_matcher
from superglm.inference._term_types import critical_value
from superglm.model import fit_method


def term_from_inference(ti) -> EditableTerm:
    # TermInference is plotting/inference oriented. EditableTerm is the editor's
    # mutable log-effect grid plus enough metadata to reconstruct display and
    # control handles.
    log_effect = np.asarray(ti.log_relativity, dtype=np.float64).ravel()
    x = None if ti.x is None else np.asarray(ti.x, dtype=np.float64).ravel()
    levels = None if ti.levels is None else [str(level) for level in ti.levels]
    metadata = {
        "active": bool(ti.active),
        "centering_mode": ti.centering_mode,
        "edf": ti.edf,
        "smoothing_lambda": ti.smoothing_lambda,
        "monotone": ti.monotone,
    }
    if ti.levels is not None:
        metadata["native_levels"] = list(ti.levels)
    if ti.spline is not None:
        metadata["spline"] = {
            "kind": ti.spline.kind,
            "boundary": tuple(float(v) for v in ti.spline.boundary),
            "n_basis": ti.spline.n_basis,
            "degree": ti.spline.degree,
        }
        if ti.spline.period is not None:
            metadata["spline"] |= {
                "period": ti.spline.period,
                "extrapolation": ti.spline.extrapolation,
            }
    if ti.points:
        metadata["points"] = [asdict(point) for point in ti.points]
    if ti.smooth_curve is not None:
        metadata["smooth_curve"] = {
            "x": np.asarray(ti.smooth_curve.x, dtype=np.float64).tolist(),
            "log_relativity": np.asarray(ti.smooth_curve.log_relativity, dtype=np.float64).tolist(),
        }
    lower, upper = _link_scale_band(ti, log_effect)
    return EditableTerm(
        name=ti.name,
        kind=ti.kind,
        x=x,
        levels=levels,
        original_log_effect=log_effect.copy(),
        edited_log_effect=log_effect.copy(),
        weights=np.ones_like(log_effect, dtype=np.float64),
        ci_lower_log_effect=lower,
        ci_upper_log_effect=upper,
        metadata=metadata,
    )


#: Default numeric curve grid size and maximum automatic size for evenly spaced columns.
_CHART_POINTS, _MOST_POINTS = 200, 401


def chart_points(
    n_points, spec=None, X=None, sample_weight=None, name: str = "", column: str | None = None
) -> int:
    """Return the grid point count for numeric term ``name``.

    Uses ``n_points`` when given (as an integer or per-term mapping). When ``None``, returns
    200, or the smallest count from 200 to 401 that lands on every observed positive-weight
    value (leaving non-lattice columns at 200). Zero-weight rows are ignored. Pass ``column``
    for a ``SuperLSS`` term so the grid spans the observed data range rather than the fitted
    spline bounds.
    """
    n_points = n_points.get(name) if isinstance(n_points, Mapping) else n_points
    if n_points is not None:
        return int(n_points)
    frame = None if X is None else as_eager_frame(X)
    if frame is None or (column or name) not in frame.columns or not hasattr(spec, "_lo"):
        return _CHART_POINTS
    values = frame.column_array(column or name)
    if sample_weight is not None:
        values = values[np.asarray(sample_weight, dtype=np.float64).ravel() > 0]
    values = numbers_of(spec, on_axis(spec, values))
    few = len(np.unique(values[:2000])) <= _MOST_POINTS
    own = pd.unique(values) if few else values
    if len(own) > _MOST_POINTS:
        return _CHART_POINTS
    lo, hi = spec._lo, spec._hi
    if column is not None and getattr(spec, "period", None) is None:
        lo, hi = np.nanmin(own), np.nanmax(own)
    share = (own[(own > lo) & (own < hi)] - lo) / (hi - lo)
    for steps in range(_CHART_POINTS - 1, _MOST_POINTS):
        if np.all(np.abs(steps * share - np.rint(steps * share)) <= 1e-3):
            return steps + 1
    return _CHART_POINTS


# The editor's label for each term kind.
_TERM_TYPES = {
    "spline": "spline",
    "ordered": "ordered categorical",
    "categorical": "categorical",
    "piecewise": "piecewise",
    "polynomial": "polynomial",
    "numeric": "numeric",
}


def term_type_from_spec(spec) -> str:
    return _TERM_TYPES.get(getattr(spec, "_term_kind", None), type(spec).__name__)


def term_weights_from_fit(model, name: str, term: EditableTerm) -> NDArray:
    # Exposure bars/densities use retained fit weights. If fit data was not
    # retained, fall back to equal weights so the editor remains usable.
    X_ref = getattr(model, "_fit_X_ref", None)
    fit_weights = getattr(model, "_fit_weights", None)
    return term_weights_from_data(X_ref, fit_weights, name, term, model._specs[name])


def _drawn_at(term: EditableTerm, values) -> NDArray:
    """Map raw values of a numeric term onto its drawn curve axis via ``on_axis``."""
    spline = term.metadata.get("spline") or {}
    if "period" in spline:
        values = on_axis(SimpleNamespace(**spline), values)
    return np.asarray(values, dtype=np.float64)


def term_weights_from_data(
    X_ref, sample_weight, name: str, term: EditableTerm, spec=None
) -> NDArray:
    """Compute editable-term exposure weights from row-level feature data.

    When ``spec`` is given, date columns are read on that fitted term's axis; when ``None``,
    dates are read as raw column counts.
    """
    fallback = np.ones(term.size, dtype=np.float64)
    if X_ref is None:
        return fallback
    frame = as_eager_frame(X_ref)
    if name not in frame.columns:
        return fallback
    values = frame.column_array(name)
    weights = (
        np.ones(len(values), dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).ravel()
    )
    if weights.size != len(values):
        return fallback

    if term.levels is not None:
        codes, uniques = _coded(values)
        shown, distinct = pd.factorize(np.asarray(term.levels, dtype=object))
        named = pd.Index(distinct).get_indexer(_level_texts(uniques, term.levels))
        # Send rows matching no level to an extra trailing bin that indexing by ``shown`` drops.
        named[named < 0] = len(distinct)
        return np.bincount(named[codes], weights=weights, minlength=len(distinct) + 1)[shown]

    if term.x is None or term.x.size <= 1:
        return np.array([float(np.sum(weights))], dtype=np.float64)

    try:
        raw_x = _drawn_at(term, numbers_of(spec, values))
    except (TypeError, ValueError):
        return fallback
    if raw_x.size != weights.size:
        return fallback

    edges = grid_edges(term.x)
    if _grid_is_knot_vector(term):
        # `np.histogram` drops anything outside the outermost edges, which for a term whose grid is
        # narrower than the data deletes the exposure behind the boundary segments (21.7% on the
        # narrower-pin fixture). Attribute those rows to the end bins: under "clip" they were grouped
        # onto the boundary knots at fit time, "extend" rates them off the end bins' slopes, and
        # "error" admits none.
        raw_x = np.clip(raw_x, edges[0], edges[-1])
    return np.histogram(raw_x, bins=edges, weights=weights)[0].astype(np.float64)


# ``infer_dtype`` kinds where equal values share one string form: mixed columns equate ``1``,
# ``1.0`` and ``True``, and floating columns equate ``-0.0`` and ``0.0``.
_ONE_TEXT = frozenset({"string", "integer", "boolean"})


def _coded(values) -> tuple[NDArray[np.intp], NDArray]:
    """Return each row's index into the column's distinct values, and that value array.

    Missing entries and all rows whose inferred dtype is outside ``_ONE_TEXT`` are kept
    individually so distinct string forms are not merged.
    """
    raw = np.asarray(values, dtype=object).ravel()
    alone = pd.isna(raw)
    if pd.api.types.infer_dtype(raw) not in _ONE_TEXT:
        alone[:] = True
    codes, uniques = pd.factorize(raw[~alone])
    at = np.empty(raw.size, dtype=np.intp)
    at[~alone], at[alone] = codes, len(uniques) + np.arange(np.count_nonzero(alone))
    return at, np.concatenate([np.asarray(uniques, dtype=object), raw[alone]])


def _level_texts(values, levels: list[str]) -> NDArray:
    """Each row's level as ``levels`` spell it: its own text, else the level its number names.

    The fit codes the row 1 as a level declared 1.0, but their texts are "1"
    and "1.0". A row whose text names no level is matched as the declaration
    matches data (``_declared_matcher``): a number by its value, a string by
    its text alone. A row that names no level keeps its text.
    """
    raw = np.asarray(values, dtype=object).ravel()
    texts = np.asarray([str(value) for value in raw], dtype=object)
    unmatched = ~pd.Series(texts).isin(levels).to_numpy()
    if not unmatched.any():
        return texts
    match = _declared_matcher(list(levels))

    def named(value) -> str:
        try:
            return str(match(value))
        except ValueError:  # a number two levels spell, neither exactly
            return str(value)

    rows = np.flatnonzero(unmatched)
    # A missing value is coded -1 and keeps its text.
    codes, uniques = pd.factorize(raw[rows])
    found = codes >= 0
    texts[rows[found]] = np.asarray([named(value) for value in uniques], dtype=object)[codes[found]]
    return texts


def _grid_is_knot_vector(term: EditableTerm) -> bool:
    """Whether the editor grid is the model's own knot vector.

    Only true of a piecewise term -- every other continuous term's grid is a
    dense resampling that already spans the data. Read from ``term_type`` so
    the helpers here stay in step with ``term_type_from_spec``.
    """
    return str(term.metadata.get("term_type", term.kind)) == "piecewise"


def _term_extrapolates_linearly(term: EditableTerm) -> bool:
    """Whether the fitted term continues its end slopes past the editor grid.

    Only a piecewise term under ``extrapolation="extend"`` does. The mode is
    stamped into metadata by the session builder; when it is absent the
    default is the spec's own default, ``"clip"``, which holds the end values
    flat -- exactly what ``np.interp``'s ``left``/``right`` clamping already
    produces.
    """
    if not _grid_is_knot_vector(term):
        return False
    return str(term.metadata.get("extrapolation", "clip")) == "extend"


def _term_refuses_extrapolation(term: EditableTerm) -> bool:
    """Whether the fitted term refuses out-of-range rows outright.

    Only a piecewise term under ``extrapolation="error"``.  The model's own
    ``score()`` raises on those rows, so manufacturing a clamped offset for
    them here would condition ``refit_with_edited_offset`` on values the
    model itself refuses to produce.
    """
    if not _grid_is_knot_vector(term):
        return False
    return str(term.metadata.get("extrapolation", "clip")) == "error"


def term_offset_values(term: EditableTerm, values) -> NDArray:
    # Score edited terms back onto raw rows for fixed-offset refits. Categoricals
    # map by label; continuous terms interpolate over the editor grid.
    effects = native_log_effect_values(term)
    if term.levels is not None:
        mapping = {level: float(effects[i]) for i, level in enumerate(term.levels)}
        raw = _level_texts(values, term.levels)
        missing = sorted({v for v in raw if v not in mapping})
        if missing:
            raise EditorKeyError(
                f"Offset data contains unseen level(s) for {term.name!r}: {missing}"
            )
        return np.asarray([mapping[v] for v in raw], dtype=np.float64)

    x_values = _drawn_at(term, values).ravel()
    if effects.size == 1:
        return x_values * float(effects[0])
    if term.x is None:
        raise TypeError(f"Term {term.name!r} does not expose an x grid for offset scoring.")

    x_grid = np.asarray(term.x, dtype=np.float64).ravel()
    order = np.argsort(x_grid)
    x_sorted = x_grid[order]
    y_sorted = effects[order]
    if _term_refuses_extrapolation(term) and x_sorted.size >= 2:
        # Mirror the model's own refusal (Piecewise._policy_x), tolerance
        # included, instead of silently clamping rows the model would raise
        # on: an offset manufactured for unrated rows would let a fixed-offset
        # refit rate exactly the rows the term's stated policy excludes.
        lo, hi = float(x_sorted[0]), float(x_sorted[-1])
        scale = max(1.0, abs(lo), abs(hi), abs(hi - lo))
        tol = 1e-12 * scale
        if np.any(x_values < lo - tol) or np.any(x_values > hi + tol):
            raise EditorValueError(
                f"Term {term.name!r} received values outside the rated range "
                f"[{lo:.6g}, {hi:.6g}] with extrapolation='error'."
            )
    scored = np.interp(x_values, x_sorted, y_sorted, left=y_sorted[0], right=y_sorted[-1])
    if _term_extrapolates_linearly(term) and x_sorted.size >= 2:
        # A piecewise term's grid is its knot vector and may be narrower than the data. Under
        # extrapolation="extend" the term continues past the boundary knots at the boundary slope, so
        # clamping would condition `refit_with_edited_offset` on a function flat in the tails; under
        # "clip" (default) the interp clamp above is already the model and this branch is cold.
        scored = np.where(
            x_values < x_sorted[0],
            y_sorted[0]
            + (x_values - x_sorted[0]) * (y_sorted[1] - y_sorted[0]) / (x_sorted[1] - x_sorted[0]),
            scored,
        )
        scored = np.where(
            x_values > x_sorted[-1],
            y_sorted[-1]
            + (x_values - x_sorted[-1])
            * (y_sorted[-1] - y_sorted[-2])
            / (x_sorted[-1] - x_sorted[-2]),
            scored,
        )
    return scored


def held_curve(term: EditableTerm) -> dict:
    """The curve ``term_offset_values`` scores ``term`` from, as a fixed-offset refit stores it.

    A categorical keeps its levels; a one-coefficient term its per-unit slope
    (and its grid, when it has one); any other term its grid in increasing
    order with the log values on it.
    """
    effects = native_log_effect_values(term)
    if term.levels is not None:
        return {
            "name": term.name,
            "kind": "levels",
            "levels": [str(level) for level in term.levels],
            "log_values": effects.copy(),
        }
    if effects.size == 1:
        grid = None if term.x is None else np.sort(np.asarray(term.x, dtype=np.float64).ravel())
        return {"name": term.name, "kind": "per_unit", "slope": float(effects[0]), "x": grid}
    x_grid = np.asarray(term.x, dtype=np.float64).ravel()
    order = np.argsort(x_grid)
    return {
        "name": term.name,
        "kind": "grid",
        "x": x_grid[order],
        "log_values": effects[order],
    }


def native_log_effect_values(term: EditableTerm) -> NDArray:
    """Return edited log effects in the model's native centering."""
    values = np.asarray(term.edited_log_effect, dtype=np.float64).ravel()
    native_original = term.metadata.get("native_original_log_effect")
    if native_original is None:
        return values

    native = np.asarray(native_original, dtype=np.float64).ravel()
    if native.shape != values.shape:
        return values
    display_original = np.asarray(term.original_log_effect, dtype=np.float64).ravel()
    return values + native - display_original


def resolve_refit_method(model, method: str) -> str:
    if method == "auto":
        return fit_method.traits_of(model).refit_as
    return method


def grid_edges(x: NDArray) -> NDArray:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return np.array([0.0, 1.0], dtype=np.float64)
    if x.size == 1:
        return np.array([x[0] - 0.5, x[0] + 0.5], dtype=np.float64)
    mids = (x[:-1] + x[1:]) / 2.0
    left = x[0] - (mids[0] - x[0])
    right = x[-1] + (x[-1] - mids[-1])
    return np.concatenate([[left], mids, [right]]).astype(np.float64)


def _link_scale_band(ti, log_effect: NDArray) -> tuple[NDArray | None, NDArray | None]:
    """The confidence band's ends on the link scale, where every edit is stored.

    A SuperGLM term inference carries the link-scale standard error, so the ends
    are ``effect -/+ z se`` at its own ``alpha``: its ``ci_lower`` and ``ci_upper``
    are exponentials clipped at +-500 on the link scale, which no link but a log
    reads back. A SuperLSS term carries its link-scale ends. A term with neither
    has no band.
    """
    se = getattr(ti, "se_log_relativity", None)
    if se is not None:
        se = np.asarray(se, dtype=np.float64).ravel()
        if se.shape != log_effect.shape:
            return None, None
        z = critical_value(ti.alpha, getattr(ti, "interval_df", None))
        return log_effect - z * se, log_effect + z * se
    ends = getattr(ti, "ci_lower_log_effect", None), getattr(ti, "ci_upper_log_effect", None)
    if ends[0] is None or ends[1] is None:
        return None, None
    return tuple(np.asarray(end, dtype=np.float64).ravel() for end in ends)
