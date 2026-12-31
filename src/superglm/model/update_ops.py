"""NEON: ``SuperGLM.update``: refit from newly known rows as ``fit_reml`` would on all rows kept.

``update`` checks everything first, squeezes the new rows into the sums the model already holds,
applies the window, fits by REML on the squeezed rows in a private workspace and publishes the
result at once, so a refused or failed call leaves the model as it was.

Not here: what is refused (``model.update_checks``), the first fit's layout
(``model.squeezed_layout``), the sums (``model.squeezed_rows``) and the design
(``model.squeezed_design``).
"""

from __future__ import annotations

import math
from dataclasses import replace as changed
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm._weight_units import likelihood_scale
from superglm.model import fit_method, fit_ops
from superglm.model.cluster_ops import read_labels, require_time_order, warn_shared_noise
from superglm.model.fit_data_guard import require_unchanged_fit_data
from superglm.model.fit_state import _install_fit_state, capture_fit_state, configured_lambda2
from superglm.model.fit_workspace import FitWorkspace
from superglm.model.squeezed_design import prepared
from superglm.model.squeezed_layout import Kept, first_rows, replicates
from superglm.model.squeezed_rows import SqueezedRows
from superglm.model.update_checks import (
    alike,
    check_case_weights,
    check_model,
    check_rows,
    check_window,
)
from superglm.offset_input import OFFSET, _with_column, model_reads_offset, offset_frame
from superglm.solvers.dispersion import (
    CASE_WEIGHTS,
    FREQUENCY_WEIGHTS,
    PRIOR_WEIGHTS,
    SummedRows,
    model_weight_semantics,
)


def update(
    model,
    X,
    y,
    sample_weight=None,
    offset=None,
    *,
    last=None,
    half_life=None,
    replace=False,
):
    """NEON: Refit ``model`` with the new rows added and return it; see ``SuperGLM.update``."""
    check_model(model)
    check_window(model, last, half_life, replace)
    frame, y, weights, shift = _validated(model, X, y, sample_weight, offset, bool(replace))
    kept = _rows_so_far(model)
    layout, rows, column = kept.layout, kept.rows, getattr(model, "_cluster", None)
    codes, labels = _labels(model, frame, weights)
    if column is not None:
        held, labels = alike(column, rows.labels, labels)
        rows = changed(rows, labels=held)
        rows = rows.without(labels) if replace else _refuse_held(column, rows, labels)
        for asked, on in (("last=", last), ("half_life=", half_life)):
            if on is not None:
                require_time_order(column, rows.labels.append(labels).sort_values(), asked)
    live = np.flatnonzero(weights > 0.0)
    if len(live):  # NEON: Otherwise the call only withdraws labels.
        check_rows(layout.terms, layout.interactions, as_eager_frame(frame.take_rows(live)))
        more = layout.squeezed(frame, y, weights, shift, codes, labels)
        rows = rows.joined(more) if len(rows.labels) else more
    elif not len(rows.labels):
        raise ValueError(
            "NEON: replace=True would withdraw every label kept, which leaves no rows to fit."
        )
    rows = rows if last is None else rows.latest(int(last))
    back = np.arange(len(rows.labels))[::-1]
    fade = np.ones(len(back)) if half_life is None else 0.5 ** (back / float(half_life))
    workspace = _fitted(model, Kept(layout, rows), fade)
    candidate = capture_fit_state(workspace, model, revision=model._fit_revision + 1)
    _install_fit_state(model, candidate)
    fit_ops.warn_published_reml_nonconvergence(model)
    warn_shared_noise(model)
    return model


# ── the rows ──────────────────────────────────────────────────────────────────


def _validated(model, X, y, sample_weight, offset, replace: bool) -> tuple:
    """NEON: Return the new rows as a fit reads them: frame, response, weights and offset."""
    # NEON: A few new rows can share an offset, which a fit of its smooth on them alone refuses.
    frame = as_eager_frame(offset_frame(model, X, offset))
    # NEON: Weights of zero alone withdraw the labels they come with.
    withdrawn = replace and sample_weight is not None and not np.any(sample_weight)
    given = np.ones(np.shape(sample_weight)) if withdrawn else sample_weight
    frame, y, weights, shift = fit_ops._validate_entrypoint_input(model, frame, y, given, offset)
    if model_weight_semantics(model) == CASE_WEIGHTS:
        check_case_weights(weights)
    return frame, y, np.zeros(len(y)) if withdrawn else weights, shift


def _rows_so_far(model) -> Kept:
    """NEON: Return the rows ``model`` holds squeezed, read from its fit's own rows the first time."""
    kept = getattr(model, "_squeezed_rows", None)
    if kept is not None:
        return kept
    y, weights = model._fit_data_guard.y_snapshot, model._fit_weights
    require_unchanged_fit_data(model, model._fit_X_ref, y)
    frame = as_eager_frame(model._fit_X_ref)
    codes, labels = _labels(model, frame, weights)
    return Kept(*first_rows(model, frame, y, weights, model._fit_offset, codes, labels))


def _labels(model, frame, weights) -> tuple[NDArray[np.intp], pd.Index]:
    """NEON: Return each row's place among the sorted labels of ``cluster=``, or one label for all.

    A row of weight zero may have none, as in a fit, and then has the place -1.
    """
    column = getattr(model, "_cluster", None)
    if column is None:
        return np.zeros(len(weights), dtype=np.intp), pd.Index([0])
    blank = np.asarray(pd.isna(frame.column_labels(column)))
    return read_labels(frame, column, (weights > 0.0) | ~blank)


def _refuse_held(column, rows: SqueezedRows, labels: pd.Index) -> SqueezedRows:
    """NEON: Return ``rows``, or raise if ``labels`` has one they hold already."""
    held = labels[labels.isin(rows.labels)]
    if len(held):
        raise ValueError(
            f"{len(held)} label(s) of {column!r} are already in the fit (such as "
            f"{held[0]!r}), so their rows would count twice; leave them out, or pass replace=True "
            "to put the new rows in place of all rows held for those labels."
        )
    return rows


# ── the fit ───────────────────────────────────────────────────────────────────


def _fitted(model, kept: Kept, fade: NDArray[np.float64]) -> FitWorkspace:
    """NEON: Return a workspace holding the REML fit on the rows ``kept``, ready to publish."""
    # NEON: The fade of an old label can fall below float64's range.
    rows, live = kept.rows, np.flatnonzero(fade > 0.0)
    ready = prepared(
        kept.layout, rows.taken(live), fade[live], replicates(model), configured_lambda2(model)
    )
    frame, z, weights = _stand_in(model, rows.taken(live)), ready.response, ready.weights
    workspace = FitWorkspace.start(
        model,
        mode="fit_reml",
        validated_inputs=(frame, z, weights, None),
        config_overrides={"retain_fit_state": False},
    )
    work = workspace.model
    work._prepared_rows = ready
    # Rows of one weight each fade as copies do; precisions stay precisions, of so many rows.
    work._weight_semantics = (
        SummedRows.of(PRIOR_WEIGHTS, float(fade @ rows.counts), float(fade @ rows.logs))
        if model_weight_semantics(model) == PRIOR_WEIGHTS
        else FREQUENCY_WEIGHTS
    )
    arguments = fit_method.refit_arguments(model)
    fit_ops._fit_reml_in_workspace(
        work,
        frame,
        z,
        weights,
        None,
        X_ref=frame,
        y_ref=z,
        sample_weight_ref=weights,
        offset_ref=None,
        **{"pirls_tol": model._tol, "max_pirls_iter": model._max_iter, **arguments},
    )
    fit_method.annotate(work, arguments=arguments)
    _restore(work, model, kept, fade)
    work._fit_inference_info["level_experience"] = ready.experience
    return workspace


def _stand_in(model, rows: SqueezedRows):
    """NEON: Return a frame with the model's columns, zero but for the labels, a row a squeezed row."""
    names = [*model._feature_order]
    for spec in model._interaction_specs.values():
        names.extend(spec.parent_names)
    columns: dict[Any, Any] = {
        name: np.zeros(len(rows.weights)) for name in names if name != OFFSET
    }
    if (column := getattr(model, "_cluster", None)) is not None:
        columns[column] = rows.labels.take(rows.label_of)
    frame = as_eager_frame(pd.DataFrame(columns, index=range(len(rows.weights))))
    if model_reads_offset(model):
        frame = _with_column(frame, np.zeros(len(frame)))
    return frame


def _restore(work, model, kept: Kept, fade: NDArray[np.float64]) -> None:
    """NEON: Put the real rows' counts and the model's own settings on the fitted ``work``."""
    del work._prepared_rows
    rows, stats = kept.rows, work._fit_stats
    weighted = bool(np.any(rows.changed) or np.any(fade != 1.0))
    # NEON: A fit without spread has no likelihood (``fit_ops._prime_fit_caches``).
    if model_weight_semantics(model) == PRIOR_WEIGHTS and math.isfinite(stats.log_likelihood):
        # A precision enters the likelihood by its logarithm, which sums cannot carry.
        logs = float(fade @ rows.logs)
        scale, size = likelihood_scale(work._result).phi, float(fade @ rows.counts)
        level = 0.5 * (logs - size * math.log(2.0 * math.pi * scale)) if scale > 0.0 else math.nan
        stats = changed(
            stats,
            log_likelihood=level - 0.5 * work._result.deviance / (scale or 1.0),
            null_log_likelihood=level - 0.5 * stats.null_deviance / (scale or 1.0),
        )
    work._fit_stats = changed(stats, n_obs=int(rows.given[:, 0].sum()), weighted=weighted)
    work._fit_used_weights, work._fit_used_offset = weighted, bool(np.any(rows.shifted))
    work._weight_semantics = model_weight_semantics(model)
    work._retain_fit_state = model._retain_fit_state
    work._fit_geometry_guard = None
    work._squeezed_rows = kept
