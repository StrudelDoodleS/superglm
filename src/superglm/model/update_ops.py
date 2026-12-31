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
from superglm.model.cluster_ops import warn_shared_noise
from superglm.model.fit_data_guard import require_unchanged_fit_data
from superglm.model.fit_state import _install_fit_state, capture_fit_state, configured_lambda2
from superglm.model.fit_workspace import FitWorkspace
from superglm.model.squeezed_design import prepared
from superglm.model.squeezed_layout import Kept, first_rows, replicates
from superglm.model.squeezed_rows import SqueezedRows
from superglm.model.update_checks import (
    check_case_weights,
    check_model,
    check_rows,
    check_window,
)
from superglm.offset_input import OFFSET, _with_column, model_reads_offset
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
    frame, y, weights, shift = fit_ops._validate_entrypoint_input(
        model, X, y, sample_weight, offset
    )
    kept = _rows_so_far(model)
    more = _new_rows(model, kept, frame, y, weights, shift)
    rows = kept.rows.without(more.labels) if replace else _refuse_held(model, kept.rows, more)
    rows = rows.joined(more) if len(rows.labels) else more
    rows = rows if last is None else rows.latest(int(last))
    kept = Kept(kept.layout, rows, kept.offset or offset is not None)
    back = np.arange(len(rows.labels))[::-1]
    fade = np.ones(len(back)) if half_life is None else 0.5 ** (back / float(half_life))
    workspace = _fitted(model, kept, fade)
    candidate = capture_fit_state(workspace, model, revision=model._fit_revision + 1)
    _install_fit_state(model, candidate)
    fit_ops.warn_published_reml_nonconvergence(model)
    warn_shared_noise(model)
    return model


# ── the rows ──────────────────────────────────────────────────────────────────


def _rows_so_far(model) -> Kept:
    """NEON: Return the rows ``model`` holds squeezed, read from its fit's own rows the first time."""
    kept = getattr(model, "_squeezed_rows", None)
    if kept is not None:
        return kept
    y = model._fit_data_guard.y_snapshot
    require_unchanged_fit_data(model, model._fit_X_ref, y)
    offset = np.zeros(len(y)) if model._fit_offset is None else model._fit_offset
    frame = as_eager_frame(model._fit_X_ref)
    layout, rows = first_rows(model, frame, y, model._fit_weights, offset, _labels(model))
    return Kept(layout, rows, model._fit_offset is not None)


def _labels(model):
    return getattr(model, "_cluster", None)


def _new_rows(model, kept: Kept, frame, y, weights, offset) -> SqueezedRows:
    """NEON: Return the new rows squeezed, or raise where the first fit has no place for one."""
    if model_weight_semantics(model) == CASE_WEIGHTS:
        check_case_weights(weights)
    column, layout = _labels(model), kept.layout
    if column is not None:
        blank = int(np.count_nonzero(pd.isna(pd.Series(frame.column_array(column)))))
        if blank:
            raise ValueError(
                f"{blank} new row(s) have a missing label in {column!r} (named by cluster=); "
                "give each row a label."
            )
    live = as_eager_frame(frame.take_rows(np.flatnonzero(weights > 0.0)))
    check_rows(layout.terms, layout.interactions, live)
    offset = np.zeros(len(y)) if offset is None else offset
    more = layout.squeezed(frame, y, weights, offset, column)
    if column is not None and more.labels.dtype != kept.rows.labels.dtype:
        raise ValueError(
            f"X column {column!r} holds {more.labels.dtype} labels and the rows kept hold "
            f"{kept.rows.labels.dtype}; convert it so that new labels compare with the old ones."
        )
    return more


def _refuse_held(model, rows: SqueezedRows, more: SqueezedRows) -> SqueezedRows:
    """NEON: Return ``rows``, or raise if ``more`` has a label they hold already."""
    held = [] if _labels(model) is None else more.labels[more.labels.isin(rows.labels)]
    if len(held):
        raise ValueError(
            f"{len(held)} label(s) of {_labels(model)!r} are already in the fit (such as "
            f"{held[0]!r}), so their rows would count twice; leave them out, or pass replace=True "
            "to put the new rows in place of all rows held for those labels."
        )
    return rows


# ── the fit ───────────────────────────────────────────────────────────────────


def _fitted(model, kept: Kept, fade: NDArray[np.float64]) -> FitWorkspace:
    """NEON: Return a workspace holding the REML fit on the rows ``kept``, ready to publish."""
    rows, copies = kept.rows, replicates(model)
    ready = prepared(kept.layout, rows, fade, copies, configured_lambda2(model))
    frame, z, weights = _stand_in(model, rows), ready.response, ready.weights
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
    return workspace


def _stand_in(model, rows: SqueezedRows):
    """NEON: Return a frame with the model's columns, zero but for the labels, a row a squeezed row."""
    names = [*model._feature_order]
    for spec in model._interaction_specs.values():
        names.extend(spec.parent_names)
    columns: dict[Any, Any] = {
        name: np.zeros(len(rows.weights)) for name in names if name != OFFSET
    }
    if _labels(model) is not None:
        columns[_labels(model)] = rows.labels.take(rows.label_of)
    frame = as_eager_frame(pd.DataFrame(columns, index=range(len(rows.weights))))
    if model_reads_offset(model):
        frame = _with_column(frame, np.zeros(len(frame)))
    return frame


def _restore(work, model, kept: Kept, fade: NDArray[np.float64]) -> None:
    """NEON: Put the real rows' counts and the model's own settings on the fitted ``work``."""
    del work._prepared_rows
    rows, stats = kept.rows, work._fit_stats
    weighted = bool(np.any(rows.changed) or np.any(fade != 1.0))
    if model_weight_semantics(model) == PRIOR_WEIGHTS:
        # A precision enters the likelihood by its logarithm, which sums cannot carry.
        logs = float(fade @ rows.logs)
        scale, size = likelihood_scale(work._result).phi, float(fade @ rows.counts)
        level = 0.5 * (logs - size * math.log(2.0 * math.pi * scale)) if scale > 0.0 else math.nan
        stats = changed(
            stats,
            log_likelihood=level - 0.5 * work._result.deviance / (scale or 1.0),
            null_log_likelihood=level - 0.5 * stats.null_deviance / (scale or 1.0),
        )
    work._fit_stats = changed(stats, n_obs=int(rows.given.sum()), weighted=weighted)
    work._fit_used_weights, work._fit_used_offset = weighted, kept.offset
    work._weight_semantics = model_weight_semantics(model)
    work._retain_fit_state = model._retain_fit_state
    work._fit_geometry_guard = None
    work._squeezed_rows = kept
