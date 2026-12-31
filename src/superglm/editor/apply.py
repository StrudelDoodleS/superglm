"""Apply editor session state to copied SuperGLM models."""

from __future__ import annotations

import copy
from dataclasses import replace
from types import ModuleType
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm._weight_units import likelihood_scale
from superglm.diagnostics.separation import is_free_curve
from superglm.editor.controls import _term_coefficients, point_sizes
from superglm.editor.display import display_for, is_edited, transform_for_link, unit_tolerance
from superglm.editor.errors import EditorValueError, no_quote_message
from superglm.editor.io import term_from_payload, term_to_payload
from superglm.editor.lss.rules import holds_rules
from superglm.editor.lss.view import is_lss
from superglm.editor.splice.view import SpliceModelView, global_key, is_splice
from superglm.editor.terms import native_log_effect_values
from superglm.features.categorical import Categorical
from superglm.features.hand_drawn import carrying, drawn_part, hand_drawn
from superglm.features.interaction import slopes_at_averages
from superglm.features.numeric import Numeric
from superglm.features.ordered_categorical import (
    _STEP_MODE_REMOVED_MESSAGE,
    OrderedCategorical,
)
from superglm.features.piecewise import Piecewise
from superglm.features.points import points_of
from superglm.features.polynomial import Polynomial
from superglm.features.random_effect import RandomEffect
from superglm.features.spline import _SplineBase
from superglm.inference.information import counted_parameters
from superglm.model.fit_state import (
    FittedStateRevision,
    move_public_intercept,
    publish_revised_coefficients,
    without_rows,
)
from superglm.model.separated_levels import predicted_ranges, separated_labels
from superglm.solvers.dispersion import model_weight_semantics
from superglm.solvers.mode_score import linear_predictor

if TYPE_CHECKING:
    from superglm._frame import EagerFrame, FrameLike
    from superglm.editor.session import EditableTerm
    from superglm.features.given_curve import GivenCurve
    from superglm.solvers.clip_rows import HeldRows
    from superglm.types import GroupSlice


_EDITOR_SHARED_ROW_INPUTS = (
    "_dm",
    "_fit_X_ref",
    "_fit_y_ref",
    "_fit_sample_weight_ref",
    "_fit_offset_ref",
    "_fit_weights",
    "_fit_offset",
    "_fit_data_guard",
)

_EDITOR_EDIT_ONLY_MEMO_STATE = (
    "_fit_mu",
    "_fit_null_mu",
    "_fit_metrics_cache",
    "_fit_stats",
    "_prediction_plan",
    "_runtime_canonical_state",
)


# The fit's own outputs. A copy whose fit is unchanged reads their memory
# through read-only views, the cached ones only once computed: publication
# freezes only what the fit computed, and the inference state and coefficient
# covariance computed later are writeable on the model itself.
_EDITOR_SHARED_FIT_OUTPUTS = (
    "_fit_mu",
    "_fit_null_mu",
    "_fit_stats",
    "_fit_inference_info",
    "_coef_covariance",
    "_shared_noise",
)


def _copy_model_for_editor_edits(
    model, *, share_transient_state: bool = False, share_fit_outputs: bool = False
):
    """Copy a fitted model without duplicating its row-scale fit inputs.

    ``share_fit_outputs`` is for a copy that keeps the fit as it is (a New
    levels choice): it reads the fit's outputs' memory too, through read-only
    views, and starts without the metrics cache, which is bound to its model
    and is rebuilt when asked.
    """
    counted_parameters(model)  # Compute once here so revision copies reuse the cached count.
    shared_names: tuple[str, ...] = _EDITOR_SHARED_ROW_INPUTS
    if share_transient_state:
        shared_names += _EDITOR_EDIT_ONLY_MEMO_STATE
    shared = {name: getattr(model, name) for name in shared_names if hasattr(model, name)}
    memo = {id(value): value for value in shared.values()}
    if share_fit_outputs:
        # Read from the instance: getattr would compute a cached one not yet computed.
        computed = vars(model)
        _share_arrays_read_only(
            [computed[name] for name in _EDITOR_SHARED_FIT_OUTPUTS if name in computed], memo
        )
        if getattr(model, "_fit_metrics_cache", None) is not None:
            memo[id(model._fit_metrics_cache)] = None
    edited_model = copy.deepcopy(model, memo)
    for name, value in shared.items():
        setattr(edited_model, name, value)
    return edited_model


def _share_arrays_read_only(value, memo: dict) -> None:
    """Enter each array reachable from ``value`` in a deepcopy ``memo`` as a read-only view.

    ``copy.deepcopy(..., memo)`` then gives the copy its own dicts, lists and
    objects (a structured fit's covariance accessors and their factor among
    them) over the same array memory, which the copy cannot write. An array
    already read-only is shared as it is, an object array is copied with its
    items, and an object the memo already shares is left as it is.
    """
    stack, seen = [value], set()
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, np.ndarray):
            if item.dtype != object and item.flags.writeable:
                memo[id(item)] = view = item.view()
                view.flags.writeable = False
            elif item.dtype != object:
                memo[id(item)] = item
            continue
        if id(item) in memo or isinstance(item, type | ModuleType):
            continue
        if isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list | tuple | set | frozenset):
            stack.extend(item)
        else:
            state = getattr(item, "__dict__", None)
            if isinstance(state, dict):
                stack.extend(state.values())
            for klass in type(item).__mro__:
                slots = klass.__dict__.get("__slots__", ())
                for name in (slots,) if isinstance(slots, str) else slots:
                    stack.append(getattr(item, name, None))


def apply_edits_to_model_copy_with_data(
    model,
    terms: dict[str, EditableTerm],
    *,
    X: FrameLike | None = None,
    y=None,
    sample_weight=None,
    offset=None,
    keep_pinned: bool = False,
    statistics_fallback: str | None = None,
    frame: EagerFrame | None = None,
):
    """Return a deep-copied model and refresh scalar fit stats if data is available.

    A level with no effective training rows is pinned and has no coefficient
    to write, so editing its term is refused. ``keep_pinned=True`` is for
    carrying edits onto another fit (``carry.model_with_edited_curves``),
    where such a level is one that fit never saw: it keeps its pin and the
    rest of the term is edited.

    Where a scoring row of positive weight has no prediction (``predict`` gives it
    NaN), the edit stands with unavailable fit statistics and a row-level reason.
    So it does where a binomial row read from the likelihood has a loss past float64
    (``_LOSS_PAST_FLOAT64``); any other edit without a finite deviance is refused.

    A SuperLSS is revised from the rows its view holds; ``X``, ``y``,
    ``sample_weight`` and ``offset`` are not read, and so is a splice, each piece from the rows
    it was fitted on (``splice_with_edits``).
    """
    if is_splice(model):
        from superglm.editor.splice.apply import splice_with_edits

        return splice_with_edits(model, terms, statistics=True, keep_pinned=keep_pinned)
    if is_lss(model):
        from superglm.editor.lss.apply import lss_model_with_edits

        return lss_model_with_edits(model, terms, keep_pinned=keep_pinned)
    changed_terms = _changed_terms(model, terms)
    has_explicit_rows = X is not None or y is not None
    has_retained_rows = (
        getattr(model, "_fit_X_ref", None) is not None
        and getattr(model, "_fit_y_ref", None) is not None
    )
    if changed_terms and not has_explicit_rows and not has_retained_rows:
        raise RuntimeError(
            "Applying a curve changed by hand needs scoring data: supply both X and y, "
            f"or {without_rows(model)[1]}."
        )
    copied_model = _copy_model_for_editor_edits(
        model,
        share_transient_state=bool(changed_terms),
    )
    has_scoring_data = (
        X is not None or y is not None or sample_weight is not None or offset is not None
    )
    if not changed_terms and not has_scoring_data:
        return copied_model
    revision = _stage_glm_revision(copied_model, changed_terms, keep_pinned=keep_pinned)
    edited_model = revision.model
    from superglm.model.base import NoPredictedMeanError

    reason = None
    try:
        scored = _refresh_fit_statistics(
            edited_model,
            frame=frame,
            X=X,
            y=y,
            sample_weight=sample_weight,
            offset=offset,
        )
        if scored is None:
            reason = "This model has no fit statistics. Supply both X and y to score the model."
        elif scored.likelihood_eta is not None and not np.isfinite(edited_model._result.deviance):
            reason = _LOSS_PAST_FLOAT64
    except NoPredictedMeanError as error:
        reason = (
            f"This model has no fit statistics. {no_quote_message(error)} "
            "Adjust the curve or undo the edit to restore the predictions."
        )
    revision = revision.with_edited_statistics(reason=reason, fallback=statistics_fallback)
    if not getattr(edited_model, "_retain_fit_state", True):
        from superglm.model.fit_ops import _maybe_release_fit_state

        _maybe_release_fit_state(edited_model)
    return revision.commit()


#: Why an edit has no fit statistics where a binomial scoring row's loss is infinite in float64.
_LOSS_PAST_FLOAT64 = (
    "This model has no fit statistics. It gives the outcome of at least one scoring row a "
    "probability too small for float64 to hold, so its deviance is infinite. "
    "Adjust the curve or undo the edit to restore the statistics."
)


def _changed_terms(model, terms: dict[str, EditableTerm]) -> list[EditableTerm]:
    return [
        term
        for name, term in terms.items()
        if is_edited(display_for(model, name), term.original_log_effect, term.edited_log_effect)
    ]


def _stage_glm_revision(model, changed_terms: list[EditableTerm], *, keep_pinned: bool):
    revision = FittedStateRevision.start(model)
    if changed_terms:
        edited = revision.model
        beta_before = np.array(edited._result.beta, dtype=np.float64)
        for term in changed_terms:
            _apply_term_edit(edited, term, keep_pinned=keep_pinned)
            _release_hand_set(edited._specs[term.name], term, term.name, edited._groups)
        publish_revised_coefficients(edited, beta_before)
        _stamp_stale_inference(edited, with_kept_edits(model, changed_terms))
        _invalidate_model_caches(edited)
    return revision


def hand_set(term: EditableTerm) -> set[str]:
    """Return level names altered by an edit (or inherited from the source curve if carried)."""
    moved = term.edited_log_effect != term.original_log_effect
    own = {str(level) for level, at in zip(term.levels or (), moved) if at}
    return term.metadata.get("hand_set", own)


def kept_edits(model) -> dict[str, EditableTerm]:
    """Return the hand-edited curves stored on ``model``, keyed by term.

    Each curve is stored against the fit it was made on. Returns an empty dict when
    ``model`` has no hand edits, has been refitted since, or was saved without stored
    curves (named by :func:`unkept_edits`). Accepts a ``SuperGLM`` or the editor's view of
    a ``SuperLSS`` or ``Splice``.
    """
    if isinstance(model, SpliceModelView):
        return {
            global_key(piece, name): term
            for piece in model.pieces
            for name, term in kept_edits(model.piece_model(piece)).items()
        }
    if is_lss(model):
        fit, curves = getattr(model.lss, "_editor_curves", (None, {}))
        # Ignore curves left on the wrapper after an in-place refit replaced ``_model``.
        curves = curves if fit is model.lss._model else {}
    else:
        curves = (getattr(model, "_editor_edits", None) or {}).get("curves", {})
    return {name: term_from_payload(curve) for name, curve in curves.items()}


def unkept_edits(model) -> list[str]:
    """Return term keys marked as hand-edited on ``model`` without stored curves."""
    if isinstance(model, SpliceModelView):
        return [
            global_key(piece, name)
            for piece in model.pieces
            for name in unkept_edits(model.piece_model(piece))
        ]
    if is_lss(model):
        named = model.lss._hand_edited_terms
    else:
        named = (getattr(model, "_editor_edits", None) or {}).get("terms", ())
    kept = kept_edits(model)
    return [name for name in named if name in model._specs and name not in kept]


def with_kept_edits(model, changed: list[EditableTerm]) -> dict[str, dict]:
    """Return serialised curve payloads combining ``model``'s stored edits with ``changed``."""
    curves = kept_edits(model)
    for term in changed:
        curves[term.name] = on_kept_edit(curves.get(term.name), term)
    return {name: term_to_payload(term) for name, term in curves.items()}


def on_kept_edit(kept: EditableTerm | None, term: EditableTerm) -> EditableTerm:
    """Compose ``term``'s edit on top of an earlier stored edit ``kept`` of the same term.

    Returns a copy keeping ``kept``'s original fitted curve, the combined change from both edits,
    and the union of their hand-set level names. Numeric curves keep the union of both edits'
    grid points so neither edit rounds off a corner on the other's grid.
    """
    if kept is None:
        return term
    change = term.edited_log_effect - term.original_log_effect
    both = kept.copy()
    if kept.levels is not None:
        by_level = dict(zip(term.levels or (), change.tolist(), strict=True))
        change = np.array([by_level.get(level, 0.0) for level in kept.levels])
    elif kept.size > 1:
        x, own = np.asarray(term.x), np.asarray(kept.x)
        beside = np.min(np.abs(np.subtract.outer(x, own)), axis=1) > 1e-9 * np.ptp(own)
        # ``term`` was opened on the curve ``kept`` ends on, up to one constant.
        start = kept.edited_log_effect[0] - np.interp(own[0], x, term.original_log_effect)
        both = with_points(both, x[beside], term.original_log_effect[beside] + start)
        change = np.interp(np.asarray(both.x), x, change)
    both.edited_log_effect = both.edited_log_effect + change
    both.metadata["hand_set"] = hand_set(kept) | hand_set(term)
    return both


def with_points(term: EditableTerm, x, height) -> EditableTerm:
    """Return ``term`` with extra points ``x`` at edited height ``height`` merged into its grid.

    The existing edit is linearly interpolated between ``term``'s own points and held constant
    at its end values outside them.
    """
    own = np.asarray(term.x)
    change = np.interp(x, own, term.edited_log_effect - term.original_log_effect)
    order = np.argsort(np.concatenate([own, x]))
    return replace(
        term,
        x=np.concatenate([own, x])[order],
        original_log_effect=np.concatenate([term.original_log_effect, height - change])[order],
        edited_log_effect=np.concatenate([term.edited_log_effect, height])[order],
        weights=None,
        ci_lower_log_effect=None,
        ci_upper_log_effect=None,
    )


def scored_curve(model, name: str, x) -> NDArray[np.float64]:
    """Return the link-scale curve ``model`` scores for spline or polynomial ``name`` at ``x``, including hand edits."""
    from superglm.features.factor_smooth import population_curve_shift

    spec = model._specs[name]
    shift = population_curve_shift(
        name, spec, x, model._interaction_specs, model._groups, np.asarray(model.result.beta)
    )
    return spec.score(x, _term_coefficients(model, name)) + shift


def _release_hand_set(spec, term: EditableTerm, name, groups) -> None:
    """Clear separation records on values edited by hand so they are scored as user-supplied.

    NEON: A curve's own directions go once every level they move, or a knot on its range, is set.
    """
    held = separated_labels(spec)
    if isinstance(spec, Numeric):
        vars(spec).pop("_separated_levels_at_fit", None)
    elif held:
        grouping, own = getattr(spec, "_grouping", None), hand_set(term)
        members = {} if grouping is None else grouping.group_to_originals
        spec._separated_levels_at_fit = tuple(
            label for label in held if own.isdisjoint(map(str, members.get(label, [label])))
        )
    moved = np.asarray(term.edited_log_effect != term.original_log_effect)
    at = None if term.x is None or term.levels else np.asarray(term.x)[moved]
    ranges = {} if at is None else predicted_ranges(groups, name, spec, at)
    if ranges or (held and is_free_curve(spec) and not separated_labels(spec)):
        spec._separated_sets_at_fit = tuple(
            its for its in spec._separated_sets_at_fit if its.terms != (name,)
        )


def model_for_split_scoring(model, terms: dict[str, EditableTerm], dataset=None):
    """Build a private predictor for split evidence, without publishing fit statistics.

    ``dataset`` holds the rows a saved edit is scored on (``edited_statistics_dataset``):
    the predictor reads the rows the working clip holds as that saved model will
    (``_record_clip_rows``), so a draft and its saved edit give one predictor one score.
    """
    if is_splice(model):
        from superglm.editor.splice.apply import splice_with_edits

        return splice_with_edits(model, terms, statistics=False)
    if is_lss(model):
        from superglm.editor.lss.apply import lss_model_with_edits

        return lss_model_with_edits(model, terms, refresh_training_rows=False)
    changed_terms = _changed_terms(model, terms)
    if not changed_terms:
        return model
    copied = _copy_model_for_editor_edits(model, share_transient_state=True)
    edited = _stage_glm_revision(copied, changed_terms, keep_pinned=False).model
    _record_clip_rows(edited, dataset)
    return edited


def _record_clip_rows(model, dataset) -> None:
    """Record on an edited model which rows it reads where the working clip holds one.

    ``_refresh_fit_statistics``'s test (``clip_rows.rescored_held_rows``) on the rows of
    ``dataset``, without its statistics.  One prediction of those rows for a logit, probit
    or cloglog binomial, nothing for any other model.  With no rows, or a weighted row
    without a mean, the model keeps the fit's record, as a saved edit does there.
    """
    from superglm.model.base import clipped_rows, predict_priced, unpriced_rows
    from superglm.solvers.clip_rows import record_rescored, rescored_held_rows

    family, link = model._distribution, model._link
    if dataset is None or not pair_of(family, link).tail_rows:
        return
    y = np.asarray(dataset.y, dtype=np.float64).ravel()
    weights = (
        np.ones(y.size)
        if dataset.sample_weight is None
        else np.asarray(dataset.sample_weight, dtype=np.float64).ravel()
    )
    if dataset.offset is not None:
        from superglm._frame import as_eager_frame
        from superglm.model.input_validation import check_offset_index

        check_offset_index(dataset.offset, as_eager_frame(dataset.X))
    offset = None if dataset.offset is None else np.asarray(dataset.offset, dtype=np.float64)
    predicted = predict_priced(model, dataset.X, offset)
    if np.any(unpriced_rows(model, predicted) & (weights != 0.0)):
        return
    _, eta = clipped_rows(model, dataset.X, offset, predicted)
    held = None if eta is None else rescored_held_rows(family, link, y, weights, eta)
    for result_name in ("_result", "_solver_result"):
        result = getattr(model, result_name, None)
        if result is not None:
            record_rescored(result, held is not None)


def statistics_scoring_data(request):
    """Fingerprint scoring inputs and share their operation-local frame with scoring.

    A fingerprint of None leaves the request uncached. Scoring itself gives the
    usual validation error if these inputs are invalid.
    """
    from superglm._frame import as_eager_frame
    from superglm.model.fit_data_guard import _numeric_vector_digest
    from superglm.model.fit_ops import _required_fit_columns
    from superglm.model.input_validation import _finite_vector, check_offset_index

    model, dataset = request.base_model, request.dataset
    if dataset is None or is_lss(model) or is_splice(model):
        return None, ()
    frame = None
    try:
        frame = as_eager_frame(dataset.X)
        if dataset.offset is not None:
            check_offset_index(dataset.offset, frame)
        columns = tuple(dict.fromkeys((*model._feature_order, *_required_fit_columns(model))))
        uses_retained = dataset.X is getattr(model, "_fit_X_ref", None) and dataset.y is getattr(
            model, "_fit_y_ref", None
        )
        if uses_retained and (guard := getattr(model, "_fit_data_guard", None)) is not None:
            guarded = guard.x_columns
            columns = None if guarded is None else tuple(dict.fromkeys((*guarded, *columns)))
        vectors = tuple(
            None
            if value is None
            else _numeric_vector_digest(_finite_vector(name, value, len(frame), check_finite=False))
            for name, value in (
                ("y", dataset.y),
                ("sample_weight", dataset.sample_weight),
                ("offset", dataset.offset),
            )
        )
        return frame, (
            dataset.name,
            dataset.source,
            uses_retained,
            frame.backend,
            frame.digest(columns),
            vectors,
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return frame, None


def materialize_edit_request(request, *, frame: EagerFrame | None = None):
    """Construct an edited model from the captured session state."""
    kwargs = {}
    if request.dataset is not None:
        kwargs = {
            "X": request.dataset.X,
            "y": request.dataset.y,
            "sample_weight": request.dataset.sample_weight,
            "offset": request.dataset.offset,
        }
    return apply_edits_to_model_copy_with_data(
        request.base_model,
        request.terms,
        statistics_fallback=request.statistics_fallback,
        frame=frame,
        **kwargs,
    )


def _apply_term_edit(model, term: EditableTerm, *, keep_pinned: bool = False) -> None:
    spec = model._specs[term.name]
    groups = _feature_groups(model, term.name)

    if isinstance(spec, OrderedCategorical):
        if spec.basis != "spline":
            # A pre-0.24 step-mode pickle is the only way to get here. It used
            # to be patched through the one-hot geometry, which succeeds
            # silently whenever the block widths happen to line up -- the model
            # then carries edited coefficients under a basis that no longer
            # exists. Refuse with the same migration sentence every other step
            # path raises.
            raise AttributeError(
                f"Editable term {term.name!r} is a step-mode OrderedCategorical. "
                f"{_STEP_MODE_REMOVED_MESSAGE}"
            )
        _apply_ordered_spline_term(model, spec, groups, term, keep_pinned=keep_pinned)
        return

    if isinstance(spec, Categorical):
        _apply_categorical_term(model, spec, groups, term, keep_pinned=keep_pinned)
        return

    if isinstance(spec, Piecewise):
        _apply_piecewise_term(model, spec, groups, term)
        return

    if isinstance(spec, Numeric):
        _patch_beta_block(model, groups, native_log_effect_values(term))
        return

    if isinstance(spec, RandomEffect):
        beta = _term_coefficients(model, term.name) + level_moves(spec, term)
        _patch_beta_block(model, groups, beta)
        return

    if isinstance(spec, Polynomial | _SplineBase):
        if term.x is None:
            raise NotImplementedError(f"Term {term.name!r} does not expose an editable x grid.")
        _apply_projected_term(model, spec, groups, term, term.x)
        return

    raise NotImplementedError(f"Editing is not implemented for term {term.name!r}.")


#: Link-scale tolerance within which a basis fit counts as matching the drawn curve.
_AS_DRAWN = 1e-7


def _as_drawn(design: NDArray, intercept: float, beta: NDArray, target: NDArray) -> bool:
    """Return whether ``intercept + design @ beta`` matches ``target`` within ``_AS_DRAWN``."""
    return bool(np.max(np.abs(intercept + design @ beta - target), initial=0.0) <= _AS_DRAWN)


def written_whole(model, name: str) -> bool:
    """Return whether edits to numeric term ``name`` always land in its coefficients.

    ``SuperGLM`` linear and piecewise terms absorb any drawn edit directly; ``SuperLSS``
    linear terms and terms under fit-time rules project edits onto the nearest feasible curve
    (:func:`superglm.editor.lss.apply.kept_inside_rules`).
    """
    if is_lss(model):
        return holds_rules(model, name)
    return isinstance(model._specs[name], Numeric | Piecewise)


def drawn_beside_fit(
    spec, term: EditableTerm, beta: NDArray[np.float64], x_values: NDArray
) -> GivenCurve:
    """Return the hand edit carried beside the fit for ``spec`` matching ``term`` as drawn.

    ``beta`` holds the fitted coefficients, which remain unchanged, and ``x_values`` the
    charted points. Grouped levels of an ordered categorical share one axis position and
    move by their weight-averaged change.
    """
    change = np.asarray(term.edited_log_effect - term.original_log_effect, dtype=np.float64)
    if not isinstance(spec, OrderedCategorical):
        return hand_drawn(spec, beta, np.asarray(x_values, dtype=np.float64), change)
    place = spec._map_to_numeric(spec._resolved_labels(x_values))
    on = np.isfinite(place)  # Special levels sit off the ordered spline axis.
    at, group = np.unique(place[on], return_inverse=True)
    weight = _term_weights(term)[on]
    change = np.bincount(group, weight * change[on]) / np.bincount(group, weight)
    return hand_drawn(spec._basis_spline, spec._split_beta(beta)[0], at, change)


def _hold_beside_fit(model, spec, term: EditableTerm, x_values: NDArray) -> None:
    """Attach the drawn curve beside ``model``'s fitted coefficients without altering ``beta``."""
    drawn = drawn_beside_fit(spec, term, _term_coefficients(model, term.name), x_values)
    model._specs = {**model._specs, term.name: carrying(spec, drawn)}


def _apply_projected_term(
    model,
    spec,
    groups: list[GroupSlice],
    term: EditableTerm,
    x_values: NDArray,
    base_shift: float = 0.0,
) -> None:
    """Write the drawn curve into coefficients when the basis holds it, else beside the fit.

    Moves the basis can hold (such as a whole-curve shift or a step from a jump onwards)
    update the coefficients while leaving any existing hand edit in place. ``base_shift``
    restores the constant removed from base-relative targets.
    """
    B = _as_dense(spec.transform(x_values))
    weights = _term_weights(term)
    target = native_log_effect_values(term)
    # The editable curve is the population curve when an sz term moves it
    # (#432: main(x) + b(x)' c, ``term_inference``); the main effect's own
    # coefficients carry the curve without the offset, which stays with the
    # sz term (the Claude review of 84bef26: an edit wrote b'c into main).
    from superglm.features.factor_smooth import population_curve_shift

    target = np.asarray(target, dtype=np.float64) - population_curve_shift(
        term.name,
        spec,
        x_values,
        model._interaction_specs,
        model._groups,
        np.asarray(model.result.beta),
    )
    target = target - drawn_part(spec, x_values)
    sizes = np.zeros(0)
    if points_of(spec):
        # A jump or a kink keeps its size in the drawn curve, and the smooth alone is projected.
        sizes = point_sizes(model, term)
        target = target - B[:, -sizes.size :] @ sizes
        B = B[:, : -sizes.size]
    intercept_delta, beta_new = _solve_with_intercept(
        B,
        target,
        weights,
    )
    if not _as_drawn(B, intercept_delta, beta_new, target):
        _hold_beside_fit(model, spec, term, x_values)
        return
    _adjust_intercept(model, intercept_delta, term)
    _adjust_intercept(model, base_shift, term)
    _patch_beta_block(model, groups, np.concatenate([beta_new, sizes]))


def _ordered_spline_base_shift(model, spec: OrderedCategorical, groups: list[GroupSlice]) -> float:
    """Return f(base) under the term's PRE-edit coefficients.

    Read before the block is patched: this is the constant the base-relative
    targets have already had removed, and it has to go back into the intercept so
    an edit moves only what the user selected.

    A model with neither result attribute raises rather than returning 0.0.
    Unreachable today -- the caller only runs on a fitted model -- but 0.0 is
    exactly the value this function exists to stop being used: it is what the
    bug looked like before the shift was added, and it moves every prediction by
    f(base) while leaving the relativities right, so nothing downstream notices.
    """
    for result_name in ("_result", "_solver_result"):
        result = getattr(model, result_name, None)
        if result is None:
            continue
        beta = np.concatenate([np.asarray(result.beta)[group.sl] for group in groups])
        return spec._base_log_effect(beta)
    raise RuntimeError(
        "Cannot read the pre-edit base shift: the model has neither `_result` nor "
        "`_solver_result`. Editing an ordered spline term requires fitted coefficients."
    )


def _apply_ordered_spline_term(
    model,
    spec: OrderedCategorical,
    groups: list[GroupSlice],
    term: EditableTerm,
    *,
    keep_pinned: bool = False,
) -> None:
    """Project ordered levels onto the spline and assign special levels exactly.

    A special contributes exactly one design row whose spline columns are zero,
    so its edited effect determines its coefficient outright.  Feeding that row
    to the least-squares solve instead leaves the intercept and the special
    coefficient jointly under-determined whenever the constant vector lies in
    the span of the ordered rows' spline columns -- which is exactly what an
    unpenalized null-space column (``Spline(select=True)``) puts there -- and the
    min-norm solution then splits the edit between them, moving the reported
    intercept and the fitted curve.
    """
    x_values = _ordered_spline_x(term)
    # The editable targets are BASE-RELATIVE (`f(level) - f(base)`), so the
    # least-squares intercept they imply is short by exactly f(base): a null edit
    # solves to a = -f(base) and `_adjust_intercept` then shifts every prediction
    # down by f(base), on top of whatever the user asked for. The relativities stay
    # correct, which is why only an absolute assertion catches it. Add the base
    # effect of the PRE-edit coefficients back, mirroring what the Categorical path
    # gets for free from `target[base] = 0`.
    base_shift = _ordered_spline_base_shift(model, spec, groups)
    if not spec.has_specials:
        _apply_projected_term(model, spec, groups, term, x_values, base_shift)
        return

    B = _as_dense(spec.transform(x_values))
    targets = native_log_effect_values(term) - drawn_part(spec, x_values)
    weights = _term_weights(term)
    labels = [str(level) for level in x_values]
    # Match on the DISPLAY namespace, which is what `x_values` carries. `_specials`
    # holds the str-coerced declaration, so on a float domain
    # (`order=[1.0, 2.0, 9.0]`, `specials=[9]`) it spells the level "9" while the
    # term's own rows spell it "9.0" -- the level is then reported missing and the
    # edit is refused on data that plainly contains it.
    specials = [str(level) for level in spec._special_display]
    # A special with no effective training rows is pinned: declared, but with no indicator
    # column, so an edit has no coefficient to write and the block would come out wider than
    # the groups. Refuse the whole term (it is patched as one block; a silent no-op on a
    # visible level is worse). `getattr`: a spec pickled before pinning has no attribute.
    # Compared in the same str-coerced display namespace as `specials`.
    pinned_display = {str(level) for level in getattr(spec, "_pinned_specials", ())}
    pinned = [level for level in specials if level in pinned_display]
    if pinned and not keep_pinned:
        raise EditorValueError(
            f"Editable term {term.name!r} cannot be edited: special level(s) {pinned} "
            "had no effective training rows in this fit and are pinned to zero "
            "contribution, so they have no fitted coefficient to edit. Refit on data "
            "carrying those level(s) with weight, or drop them from specials=."
        )
    # Kept pinned (a carry onto a fit that never saw them): a pinned special
    # is a row of neither block, since it has no column and no smooth position.
    specials = [level for level in specials if level not in pinned]
    missing = [level for level in specials if level not in labels]
    if missing:
        raise ValueError(f"Editable term {term.name!r} has no row for special level(s) {missing}.")
    row_of = {label: index for index, label in enumerate(labels)}
    special_rows = np.array([row_of[level] for level in specials], dtype=np.intp)
    pinned_rows = np.array([row_of[level] for level in pinned if level in row_of], dtype=np.intp)
    smooth_rows = np.setdiff1d(
        np.arange(len(labels), dtype=np.intp), np.concatenate([special_rows, pinned_rows])
    )
    n_spline = spec._split_beta(np.zeros(B.shape[1], dtype=np.float64))[0].size

    on_curve = B[smooth_rows, :n_spline]
    intercept_delta, spline_beta = _solve_with_intercept(
        on_curve,
        targets[smooth_rows],
        weights[smooth_rows],
    )
    if not _as_drawn(on_curve, intercept_delta, spline_beta, targets[smooth_rows]):
        beta = _term_coefficients(model, term.name)
        beta[n_spline:] += (term.edited_log_effect - term.original_log_effect)[special_rows]
        _hold_beside_fit(model, spec, term, x_values)
        _patch_beta_block(model, groups, beta)
        return
    special_beta = targets[special_rows] - intercept_delta
    _adjust_intercept(model, intercept_delta + base_shift, term)
    _patch_beta_block(model, groups, np.concatenate([spline_beta, special_beta]))


def _apply_categorical_term(
    model,
    spec: Categorical,
    groups: list[GroupSlice],
    term: EditableTerm,
    *,
    keep_pinned: bool = False,
) -> None:
    if term.levels is None:
        raise NotImplementedError(f"Term {term.name!r} has no editable levels.")
    # A pinned level is declared but has no effective training rows: it is drawn as editable at
    # relativity 1.0, yet `_non_base` excludes it, so an edit would be a silent no-op. Refuse the
    # whole term, as the pinned-specials guard does. `getattr`: older pickles pin nothing. A
    # carry onto another fit keeps the pin (``keep_pinned``): it predicts as base there.
    pinned = list(getattr(spec, "_pinned_levels", ()))
    if pinned and not keep_pinned:
        raise EditorValueError(
            f"Editable term {term.name!r} cannot be edited: level(s) "
            f"{sorted(pinned, key=str)} had no effective training rows in this fit and "
            f"are pinned to the base level, so they have no fitted coefficient in this "
            f"fit to edit -- the 1.0 relativity shown against them is the pin, not an "
            f"editable value. Refit on data carrying those level(s) with weight, or "
            f"remove them from the term's level universe (levels=)."
        )
    target = _level_target_map(term, spec)
    base_value = float(target[str(spec._base_level)])
    # Subtract per-level numeric slopes at their training averages so edits match drawn levels.
    added = slopes_at_averages(
        term.name, model._interaction_specs, model._groups, np.asarray(model.result.beta)
    )
    beta_new = np.array(
        [
            float(target[str(level)]) - base_value - added.get(level, 0.0)
            for level in spec._non_base
        ],
        dtype=np.float64,
    )
    _adjust_intercept(model, base_value, term)
    _patch_beta_block(model, groups, beta_new)


def _apply_piecewise_term(
    model,
    spec: Piecewise,
    groups: list[GroupSlice],
    term: EditableTerm,
) -> None:
    """Assign knot values straight into the coefficient block, with no least squares.

    ``term.x`` is the knot vector, so the targets are one value per coefficient and need no
    projection. They are base-relative with ``target[base] == 0``, so a null edit gives
    ``base_value == 0`` and ``_adjust_intercept`` does nothing. Dragging the base handle to
    ``d`` re-bases the term (every coefficient ``-d``, the intercept ``+d``); predictions stay
    local because the hats are a partition of unity and the shifts cancel to ``d * h_base(x)``.
    """
    target = native_log_effect_values(term)
    knots = spec._knots
    if target.size != knots.size:
        raise ValueError(
            f"Editable term {term.name!r} carries {target.size} value(s) but its spec has "
            f"{knots.size} knots; the editor grid must be the knot vector."
        )
    base_value = float(target[spec._base_index])
    # The knots of a flat stretch move together, to the mean of their targets.
    on_column = spec._columns_of(np.eye(knots.size))
    beta_new = (target - base_value) @ on_column / on_column.sum(axis=0)
    _adjust_intercept(model, base_value, term)
    _patch_beta_block(model, groups, beta_new)


def _ordered_spline_x(term: EditableTerm) -> NDArray:
    if term.levels is None:
        raise NotImplementedError(f"Term {term.name!r} has no editable levels.")
    native_levels = term.metadata.get("native_levels")
    if native_levels is not None and len(native_levels) == len(term.levels):
        return np.asarray(native_levels, dtype=object)
    return np.asarray(term.levels, dtype=object)


def level_moves(spec: RandomEffect, term: EditableTerm) -> NDArray[np.float64]:
    """Return each level's link-scale shift in the fitted level order.

    Every fitted level has its own coefficient and unseen levels contribute zero,
    so applying these shifts leaves the intercept and unseen levels' predictions
    unchanged.
    """
    moved = term.edited_log_effect - term.original_log_effect
    by_level = dict(zip(term.levels or (), moved, strict=True))
    return np.array([by_level[str(level)] for level in spec._levels], dtype=np.float64)


def _level_target_map(term: EditableTerm, spec) -> dict[str, float]:
    assert term.levels is not None
    effects = native_log_effect_values(term)
    target = {str(level): float(effects[i]) for i, level in enumerate(term.levels)}
    grouping = getattr(spec, "_grouping", None)
    if grouping is None:
        return target

    weights = (
        np.ones(len(term.levels), dtype=np.float64)
        if term.weights is None
        else np.asarray(term.weights, dtype=np.float64).ravel()
    )
    weight_by_level = {str(level): float(weights[i]) for i, level in enumerate(term.levels)}
    for group_label in grouping.grouped_levels:
        members = [str(level) for level in grouping.group_to_originals.get(group_label, [])]
        present = [level for level in members if level in target]
        if not present:
            continue
        member_values = np.asarray([target[level] for level in present], dtype=np.float64)
        member_weights = np.asarray(
            [max(weight_by_level.get(level, 0.0), 0.0) for level in present],
            dtype=np.float64,
        )
        if float(np.sum(member_weights)) <= 0.0:
            target[str(group_label)] = float(np.mean(member_values))
        else:
            target[str(group_label)] = float(np.average(member_values, weights=member_weights))
    return target


def _feature_groups(model, name: str) -> list[GroupSlice]:
    groups = [group for group in model._groups if group.feature_name == name]
    if not groups:
        raise KeyError(f"No fitted groups found for editable term {name!r}.")
    return groups


def _term_weights(term: EditableTerm) -> NDArray:
    if term.weights is None:
        return np.ones(term.edited_log_effect.size, dtype=np.float64)
    weights = np.asarray(term.weights, dtype=np.float64)
    return np.maximum(weights, 1e-12)


def _solve_with_intercept(B: NDArray, y: NDArray, weights: NDArray) -> tuple[float, NDArray]:
    design = np.column_stack([np.ones(B.shape[0], dtype=np.float64), B])
    sqrt_w = np.sqrt(weights)
    coef = np.linalg.lstsq(design * sqrt_w[:, None], y * sqrt_w, rcond=None)[0]
    return float(coef[0]), np.asarray(coef[1:], dtype=np.float64)


def _as_dense(matrix) -> NDArray:
    if hasattr(matrix, "toarray"):
        return np.asarray(matrix.toarray(), dtype=np.float64)
    return np.asarray(matrix, dtype=np.float64)


def _patch_beta_block(model, groups: list[GroupSlice], beta_new: NDArray) -> None:
    expected = sum(group.size for group in groups)
    if beta_new.size != expected:
        raise ValueError(
            f"Projected beta has size {beta_new.size}, expected {expected} for "
            f"{[group.name for group in groups]}"
        )
    for result_name in ("_result", "_solver_result"):
        result = getattr(model, result_name, None)
        if result is None:
            continue
        offset = 0
        for group in groups:
            result.beta[group.sl] = beta_new[offset : offset + group.size]
            offset += group.size


def _adjust_intercept(model, delta: float, term: EditableTerm) -> None:
    # The solver's intercepts are read from the published ones when the revision is published
    # (``publish_revised_coefficients``). The skip is absolute: a term counts as edited when it
    # moves by more than 1e-14 (``edited_terms``), and a least-squares intercept below 1e-15 is
    # the projection's rounding. A relative form would swallow a real 0.1 change at an offset of
    # 1e16 (#447) and need the projection's conditioning; skipping keeps no-op edits bit for bit
    # (#449). A curve that adds an amount in units below 1 scales both down with its values
    # (``unit_tolerance``), so an edit there still moves the intercept it needs.
    skip = unit_tolerance(
        transform_for_link(model._link), 1e-15, term.original_log_effect, term.edited_log_effect
    )
    if abs(delta) < skip:
        return
    move_public_intercept(model, delta)


def _invalidate_model_caches(model) -> None:
    model._prediction_plan = None
    model._runtime_canonical_state = copy.deepcopy(model._runtime_canonical_state)
    model._fit_metrics_cache = None
    model._fit_metrics_cache_signature = None
    model._summary_cache = None
    model.__dict__.pop("_unclaimed_directions", None)
    model._fit_mu = None
    model._fit_null_mu = None
    model._fit_stats = None


class ScoredRows(NamedTuple):
    """What ``_refresh_fit_statistics`` scored, for a caller that forms the statistics itself."""

    #: The scored rows' unclipped predictor where the model reads the rows the working
    #: clip holds from the likelihood (``clip_rows.rescored_held_rows``), else ``None``.
    likelihood_eta: NDArray | None = None
    #: The null model's held rows there (``fit_ops._null_state``), else ``None``.
    null_held: HeldRows | None = None


def _refresh_fit_statistics(
    model,
    *,
    X: FrameLike | None = None,
    y=None,
    sample_weight=None,
    offset=None,
    use_fitted_design: bool = False,
    frame: EagerFrame | None = None,
    statistics: bool = True,
) -> ScoredRows | None:
    """Refresh fitted means and statistics; ``frame`` is the caller's adapter of ``X``.

    ``use_fitted_design`` says the caller has verified ``X``, ``y``, weights and offset are
    the fitted rows, so they are scored on the fitting design. ``statistics=False`` leaves
    ``_fit_stats`` empty for a caller that forms them from the ``ScoredRows`` returned;
    ``None`` when no rows were scored. A positive-weight row with no mean (NaN, as
    ``predict`` gives it) is refused with ``NoPredictedMeanError`` before anything is
    refreshed; a zero-weight one adds nothing. Held rows follow ``clip_rows.rescored_held_rows``:
    a logit fit reads them from the likelihood once any held row has positive weight, probit and
    cloglog once one is held against its outcome, and otherwise they stay at the clipped mean.
    """
    from superglm._frame import as_eager_frame
    from superglm.model.base import (
        clipped_rows,
        predict_priced,
        require_priced_rows,
        response_mean,
        unpriced_rows,
    )
    from superglm.model.fit_ops import (
        _compute_fit_stats,
        _null_state,
        _required_fit_columns,
    )
    from superglm.model.input_validation import validate_fit_input
    from superglm.model.reml_finalize import has_group_spread
    from superglm.offset_input import OFFSET, model_reads_offset, offset_frame
    from superglm.solvers.clip_rows import (
        clip_may_hold,
        record_rescored,
        rescored_held_rows,
        weighted_deviance_sum,
    )

    if (X is None) != (y is None):
        raise EditorValueError("Explicit scoring data requires both X and y.")

    retained_X_ref = getattr(model, "_fit_X_ref", None)
    retained_y_ref = getattr(model, "_fit_y_ref", None)
    X_ref = retained_X_ref if X is None else X
    y_ref = retained_y_ref if y is None else y
    uses_retained_data = (X is None and y is None) or (X is retained_X_ref and y is retained_y_ref)
    if uses_retained_data and X_ref is not None and y_ref is not None:
        from superglm.model.fit_data_guard import require_unchanged_fit_data

        require_unchanged_fit_data(model, X_ref, y_ref, frame=None if X is None else frame)
    if y_ref is None:
        model._fit_stats = None
        return None

    explicit_scoring_data = X is not None or y is not None
    validation_weight = sample_weight
    validation_offset = offset
    if not explicit_scoring_data:
        if validation_weight is None:
            validation_weight = getattr(model, "_fit_weights", None)
        if validation_offset is None:
            validation_offset = getattr(model, "_fit_offset", None)
    validated_override = None
    if X_ref is not None and (
        explicit_scoring_data or sample_weight is not None or offset is not None
    ):
        # The rows as the model reads them: a smooth of its own offset reads that offset.
        validated_override = validate_fit_input(
            offset_frame(model, X_ref if X is None or frame is None else frame, validation_offset),
            y_ref,
            validation_weight,
            validation_offset,
            family=model._distribution,
            required_columns=_required_fit_columns(model),
            weight_semantics=model_weight_semantics(model),
            terms=model._specs,
        )
        X_ref = validated_override.X
        y_arr = validated_override.y
    else:
        y_arr = np.asarray(y_ref, dtype=np.float64).ravel()
    retained_weights = validation_weight is not None and validation_weight is getattr(
        model, "_fit_weights", None
    )
    if validated_override is not None:
        weights = (
            validation_weight
            if retained_weights
            else np.array(validated_override.sample_weight, dtype=np.float64, copy=True)
        )
    elif sample_weight is None:
        weights = None if explicit_scoring_data else getattr(model, "_fit_weights", None)
        if weights is None:
            weights = np.ones(y_arr.size, dtype=np.float64)
    elif retained_weights:
        weights = sample_weight
    else:
        weights = np.array(sample_weight, dtype=np.float64, copy=True).ravel()
    if weights.size != y_arr.size:
        raise ValueError(f"sample_weight has length {weights.size}, expected {y_arr.size}.")

    retained_offset = validation_offset is not None and validation_offset is getattr(
        model, "_fit_offset", None
    )
    if validated_override is not None:
        offset_arr = (
            validation_offset
            if retained_offset
            else (
                None
                if validated_override.offset is None
                else np.array(validated_override.offset, dtype=np.float64, copy=True)
            )
        )
        offset_ref = (
            getattr(model, "_fit_offset_ref", None)
            if offset is None and not explicit_scoring_data
            else offset
        )
    elif offset is None:
        offset_arr = None if explicit_scoring_data else getattr(model, "_fit_offset", None)
        offset_ref = None if explicit_scoring_data else getattr(model, "_fit_offset_ref", None)
    elif retained_offset:
        offset_arr = offset
        offset_ref = getattr(model, "_fit_offset_ref", None)
    else:
        if X_ref is not None:
            from superglm.model.input_validation import check_offset_index

            check_offset_index(offset, as_eager_frame(X_ref))
        offset_arr = np.array(offset, dtype=np.float64, copy=True).ravel()
        offset_ref = offset
    if offset_arr is not None and offset_arr.size != y_arr.size:
        raise ValueError(f"offset has length {offset_arr.size}, expected {y_arr.size}.")

    can_use_fitted_design = (
        use_fitted_design and getattr(model, "_dm", None) is not None and model._dm.n == y_arr.size
    )
    if X_ref is not None and not can_use_fitted_design:
        # The check below names any row without a mean, so predict's warning would repeat it.
        # Past the clip the statistics' sums read the clipped mean, not predict's.
        mu, eta_raw = clipped_rows(
            model, X_ref, offset_arr, predict_priced(model, X_ref, offset_arr)
        )
    elif getattr(model, "_dm", None) is not None and model._dm.n == y_arr.size:
        solver_result = (
            model._solver_pirls_result() if model._solver_result is not None else model.result
        )
        eta_raw = linear_predictor(model._dm, solver_result, offset_arr)
        mu = response_mean(model, eta_raw)
    else:
        model._fit_stats = None
        return None

    mu = np.asarray(mu, dtype=np.float64).ravel()
    if mu.size != y_arr.size:
        raise ValueError(f"Predictions have length {mu.size}, expected {y_arr.size}.")
    require_priced_rows(model, mu, weights, "the fit statistics")
    no_mean = unpriced_rows(model, mu)
    if np.any(no_mean):
        # Only zero-weight rows are left with no mean, and they add nothing: each is read at a
        # stand-in inside every family's mean space, as ``ModelMetrics`` draws it, so no
        # density refuses its NaN.
        mu = np.where(no_mean, 0.5, mu)

    from superglm._weight_units import evaluation_weight_exponent

    exponent = evaluation_weight_exponent(
        weights, model.result, response=y_arr, offset=offset_arr, mean=mu
    )
    unit_weights = np.ldexp(weights, exponent) if exponent else weights
    held = None
    if eta_raw is not None and clip_may_hold(model._distribution, model._link, mu):
        # A mean at the clip: the test needs the predictor the clip moved.
        held = rescored_held_rows(model._distribution, model._link, y_arr, weights, eta_raw)
    null_mu, null_held = _null_state(
        y_arr,
        unit_weights,
        offset_arr,
        model._distribution,
        model._link,
        weight_semantics=model_weight_semantics(model),
        likelihood_rows=held is not None,
    )
    deviance = weighted_deviance_sum(model._distribution, y_arr, unit_weights, mu, held)
    if exponent:
        deviance = float(np.ldexp(deviance, -exponent))
    scored = ScoredRows(None if held is None else eta_raw, null_held)
    model._fit_stats = (
        _compute_fit_stats(
            y_arr,
            mu,
            weights,
            offset_arr,
            model._distribution,
            model._link,
            likelihood_scale(model.result).phi,
            null_mu=null_mu,
            weight_semantics=model_weight_semantics(model),
            solver_result=model.result,
            likelihood_eta=scored.likelihood_eta,
            null_held=null_held,
            row_noise=has_group_spread(model),
        )
        if statistics
        else None
    )
    for result_name in ("_result", "_solver_result"):
        result = getattr(model, result_name, None)
        if result is not None:
            result.deviance = deviance
            record_rescored(result, held is not None)
    model._fit_mu = mu
    model._fit_null_mu = null_mu
    if X is not None:
        # A model reading its own offset keeps the frame it read, as its fit does.
        model._fit_X_ref = as_eager_frame(X_ref).native if model_reads_offset(model) else X
    if y is not None:
        model._fit_y_ref = y
    if sample_weight is not None or explicit_scoring_data:
        model._fit_weights = weights
        if not retained_weights:
            model._fit_sample_weight_ref = sample_weight
    if offset is not None or explicit_scoring_data:
        model._fit_offset = offset_arr
        if not retained_offset:
            model._fit_offset_ref = offset_ref
    model._fit_metrics_cache = None
    model._fit_metrics_cache_signature = None
    model._summary_cache = None
    if X_ref is not None and (
        not uses_retained_data or getattr(model, "_fit_data_guard", None) is None
    ):
        from superglm.model.fit_data_guard import FitDataGuard

        # The offset is guarded as the fit offset, not as a column of the caller's frame.
        model._fit_data_guard = FitDataGuard.capture(
            X_ref,
            y_arr,
            columns=tuple(name for name in model._feature_order if name != OFFSET),
        )
    return scored


def _stamp_stale_inference(model, curves: dict[str, dict]) -> None:
    earlier = (getattr(model, "_editor_edits", None) or {}).get("terms", ())
    model._editor_inference_stale = True
    model._editor_edits = {
        "format": "superglm.editor.v1",
        "terms": list(dict.fromkeys([*earlier, *curves])),
        "curves": curves,
        "inference": "stale",
        "message": (
            "Curves were changed by hand in the editor. Standard errors, confidence "
            "intervals and p-values belong to the original fit and are reference-only "
            "until the model is refit."
        ),
    }
