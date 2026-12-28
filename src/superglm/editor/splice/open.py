"""Open a fitted Splice in the editor as its pieces, each in a session of its own kind.

The body and the tail open as SuperLSS sessions over the rows each was fitted on, and the split
method's chance above the threshold as a SuperGLM session; the composite session joins them.
The refusals are checked in a fixed order, so a splice that breaks several rules is told about
the first: a splice never fitted, a piece refitted outside the splice, censored rows, a column
named by something other than a string, missing training rows, a centering other than native,
the offsets, training rows that are not the fit's, then the terms asked for.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from superglm._frame import as_eager_frame
from superglm.distributional.splice import Splice, censored_rows
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.editor.evaluation import (
    EvaluationDataset,
    coerce_dataset,
    coerce_evaluation_data,
)
from superglm.editor.lss.open import refuse_blank_terms
from superglm.editor.lss.view import rows_describe_fit
from superglm.editor.splice.rows import counts_order_reason
from superglm.editor.splice.view import (
    LSS_PIECES,
    SpliceModelView,
    _current,
    counted_amounts,
    counted_rows,
    exceedance_columns,
    exceedance_offset_scale,
    global_key,
    piece_splits,
)

#: The parameters whose terms open, by piece; ``None`` opens every parameter. The tail's shape
#: is read-only (stage 5b, decision 1): add ``"shape"`` here once a shape can be held while the
#: scale refits.
_OPENED_PARAMETERS: Mapping[str, tuple[str, ...] | None] = {
    "body": None,
    "exceedance": None,
    "tail": ("scale",),
}

UNFITTED = "Model must be fitted before creating an editor session."
CENSORED = (
    "The editor opens a splice fitted without censored rows, as it opens a SuperLSS; this "
    "splice was fitted with {n} censored rows. Read it in Python, or fit it without censored= "
    "to open it in the editor."
)
UNNAMED = (
    "The editor names each splice term '<predictor>:<column>', so it opens splices whose "
    "columns are named by strings; this splice reads column {column!r}. Rename the column to a "
    "string and refit to open it in the editor."
)
NEEDS_ROWS = (
    "Opening a splice needs its training rows: pass train_data=(X, y, counts, offsets), with "
    "offsets a dict keyed as the splice's offsets= takes them, such as 'body.mean', or None."
)
OFFSETS_BY_NAME = (
    "A splice takes its offsets as a dict that maps each of its offset names to one value per "
    "row, as in {{'body.mean': values}}; this splice's names are {names}. {split}_data gives "
    "{given}."
)
NATIVE_ONLY = "Splice terms open on their native scale; pass centering='native'."
OTHER_SPLICE_FOLDS = (
    "cv= holds the folds of another model ({folds}), while this splice is {splice}. "
    "Run cross_validate on the splice you are opening and pass that result as cv=."
)
OTHER_ROW_COUNT = (
    "The editor needs the rows the splice was fitted on: train_data has {given} rows, and the "
    "splice was fitted on {fitted}. Pass the frame the splice was fitted on."
)
OTHER_COUNTS = (
    "The editor needs the counts the splice was fitted with: train_data gives a positive count "
    "to other rows than the splice's fit kept. Pass the counts the splice was fitted with."
)
OTHER_AMOUNTS = (
    "The editor needs the amounts the splice was fitted with: train_data's amounts on the rows "
    "of positive count are not all real numbers. Pass the amounts the splice was fitted on."
)
OTHER_ABOVE = (
    "The editor needs the rows the splice was fitted on: train_data puts other rows above the "
    "threshold {threshold:g} than the splice's fit did. Pass the frame and amounts the splice "
    "was fitted on, in their order."
)
MISSING_COLUMN = (
    "The editor needs the rows the splice was fitted on: train_data has no column {column!r}, "
    "which the {piece} reads. Pass the frame the splice was fitted on."
)
UNCHECKED_EXCEEDANCE_ROWS = (
    "This splice's chance-above model kept no training rows, so the editor cannot check that "
    "these are the rows it was fitted on."
)
OTHER_PIECE_ROWS = (
    "The editor needs the rows the splice was fitted on: train_data's rows for the {piece} hold "
    "other amounts, counts, offsets or inputs than the {piece} was fitted on. Pass the frame, "
    "amounts, counts and offsets the splice was fitted on."
)
SHAPE_READ_ONLY = (
    "The tail's shape is read-only in the editor: {name!r} is a term of the tail's shape, "
    "which is shown with its band and not opened."
)
INTERACTION = "Interactions are not editable in v1: {name!r}"
NOT_FOUND = "Term not found: {name!r}"


def _refuse_unopenable(splice: Any, train_data: Any, centering: str) -> Any:
    """The splice's published fit, once nothing refuses it."""
    if splice._state.tag != "fitted":
        raise RuntimeError(UNFITTED)
    state = _current(splice)
    censored = censored_rows(state, splice.method)
    if censored:
        raise EditorValueError(CENSORED.format(n=censored))
    for piece in (state.body, state.exceedance, state.tail):
        if piece is not None:
            refuse_blank_terms(piece)
    for model in (state.body, state.tail):
        from superglm.distributional.prediction_design import _required_columns

        unnamed = [
            name
            for name in _required_columns(model._require_fitted().compiled_predictors)
            if not isinstance(name, str)
        ]
        if unnamed:
            raise EditorValueError(UNNAMED.format(column=unnamed[0]))
    if state.exceedance is not None:
        unnamed = [
            name for name in exceedance_columns(state.exceedance) if not isinstance(name, str)
        ]
        if unnamed:
            raise EditorValueError(UNNAMED.format(column=unnamed[0]))
    if train_data is None:
        raise EditorValueError(NEEDS_ROWS)
    if centering != "native":
        raise EditorValueError(NATIVE_ONLY)
    return state


def _refuse_offset_form(splits: Mapping[str, Any], accepted: Sequence[str]) -> None:
    """Refuse offsets that are not a dict keyed by the splice's own offset names."""
    names = f"{', '.join(accepted[:-1])} and {accepted[-1]}" if len(accepted) > 1 else accepted[0]
    for split, data in splits.items():
        offsets = data[3] if isinstance(data, tuple | list) and len(data) == 4 else None
        if offsets is None:
            continue
        if not isinstance(offsets, Mapping):
            given = f"a {type(offsets).__name__}" if np.isscalar(offsets) else "an array"
            raise EditorValueError(OFFSETS_BY_NAME.format(names=names, split=split, given=given))
        unknown = next((key for key in offsets if key not in accepted), None)
        if unknown is not None:
            given = f"the name {unknown!r}, which is not one of them"
            raise EditorValueError(OFFSETS_BY_NAME.format(names=names, split=split, given=given))


def _amounts_as_fitted(splice: Any, train_data: Any) -> Any:
    """``train_data`` with its amounts read over every row as the splice's fit first reads
    them: their labels aligned with ``X`` (``_aligned``) and their shape checked
    (``unvalidated_response``), no value converted. Like the fit, ``counted_amounts`` then
    converts them on the rows of positive count alone, so an amount the fit never reads may
    hold anything. What the fit refuses here is refused in its words. Data that is not
    ``(X, y, ...)`` with one amount per row passes unchanged, for the editor to refuse."""
    from superglm.distributional.response import unvalidated_response
    from superglm.distributional.splice import _aligned

    if not isinstance(train_data, tuple | list) or len(train_data) not in {2, 3, 4}:
        return train_data
    X, y, *rest = train_data
    frame = as_eager_frame(X)
    if not hasattr(y, "__len__") or len(y) != len(frame):
        return train_data
    counts = rest[0] if rest else None
    try:
        for name, values in (("y", y), ("sample_weight", counts)):
            _aligned(frame, values, name)
        y = unvalidated_response(y, family=splice._config.body.family, n_rows=len(frame))
    except ValueError as error:
        raise EditorValueError(str(error)) from error
    return (X, y, *rest)


def _refuse_other_rows(splice: Any, state: Any, train: EvaluationDataset) -> None:
    """Refuse training rows that are not the ones the splice was fitted on: their number, the
    rows of positive count, the rows above the threshold, then each piece's rows as that piece
    kept them (amounts, counts, offsets and the columns it reads). As the fit does, it selects
    the rows of positive count first and reads amounts and offsets on those rows alone."""
    record = state.record
    if train.n_obs != record.n_rows:
        raise EditorValueError(OTHER_ROW_COUNT.format(given=train.n_obs, fitted=record.n_rows))
    counts = (
        np.ones(train.n_obs)
        if train.sample_weight is None
        else np.asarray(train.sample_weight, dtype=np.float64)
    )
    _refuse_missing_columns(splice, state, train)
    kept = counted_rows(splice, state)
    if not np.array_equal(np.flatnonzero(counts > 0), kept):
        raise EditorValueError(OTHER_COUNTS)
    try:
        y = counted_amounts(splice, train, kept)
    except ValueError as error:
        raise EditorValueError(OTHER_AMOUNTS) from error
    if not np.array_equal(kept[y > splice.threshold], record.piece_rows("tail")):
        raise EditorValueError(OTHER_ABOVE.format(threshold=splice.threshold))
    try:
        splits = piece_splits(splice, state, train)
    except ValueError as error:
        raise EditorValueError(f"train_data offsets: {error}") from error
    for piece in LSS_PIECES:
        if not rows_describe_fit(getattr(state, piece), splits[piece]):
            raise EditorValueError(OTHER_PIECE_ROWS.format(piece=piece))
    if state.exceedance is None:
        return
    rows = record.piece_rows("exceedance")

    def scale() -> Any:
        # Read only when the offsets differ: a fitted declaration that cannot be shaped
        # against these rows allows no rounding, so the rows are refused in plain words.
        try:
            return exceedance_offset_scale(splice, train.X, train.offset or {}, rows)
        except ValueError:
            return None

    if not _exceedance_rows_match(state.exceedance, splits["exceedance"], scale):
        raise EditorValueError(OTHER_PIECE_ROWS.format(piece="chance above the threshold"))


def _refuse_missing_columns(splice: Any, state: Any, train: EvaluationDataset) -> None:
    """Refuse training rows without a column a fitted piece reads, naming it."""
    from superglm.distributional.offsets import offset_columns
    from superglm.distributional.prediction_design import _required_columns

    readers: dict[str, tuple[Any, ...]] = {
        piece: _required_columns(getattr(state, piece)._require_fitted().compiled_predictors)
        for piece in LSS_PIECES
    }
    if state.exceedance is not None:
        readers["chance above the threshold"] = (
            *exceedance_columns(state.exceedance),
            *offset_columns((splice._config.exceedance_offset,)),
        )
    present = set(as_eager_frame(train.X).columns)
    for piece, columns in readers.items():
        missing = next((name for name in columns if name not in present), None)
        if missing is not None:
            raise EditorValueError(MISSING_COLUMN.format(column=missing, piece=piece))


def exceedance_rows_unchecked(model: Any) -> bool:
    """Whether the exceedance model kept no training rows (``retain_fit_state=False``), so
    nothing can show that the rows opened are the ones it was fitted on."""
    return getattr(model, "_fit_y_ref", None) is None or getattr(model, "_fit_X_ref", None) is None


def _exceedance_rows_match(model: Any, split: EvaluationDataset, scale: Callable[[], Any]) -> bool:
    """Whether ``split`` holds the rows the exceedance model kept from its fit, where it kept
    them: the response, counts, offset and the columns the fitted model reads. An absent offset
    is zero, on either side. An offset that differs at all may differ by ``scale()`` per row,
    the rounding of its sum (``exceedance_offset_scale``), read only then; everything else is
    compared exactly. A model that kept
    no rows is not compared (``exceedance_rows_unchecked``); opening says so."""
    if exceedance_rows_unchecked(model):
        return True
    y_ref, X_ref = model._fit_y_ref, model._fit_X_ref
    pairs = [(split.y, y_ref)]
    if (weights := getattr(model, "_fit_weights", None)) is not None:
        pairs.append(
            (np.ones(split.n_obs) if split.sample_weight is None else split.sample_weight, weights)
        )
    offset = getattr(model, "_fit_offset", None)
    zeros = np.zeros(split.n_obs)
    given_offset = np.asarray(zeros if split.offset is None else split.offset, dtype=np.float64)
    fitted_offset = np.asarray(zeros if offset is None else offset, dtype=np.float64)
    same = (
        all(
            np.shape(given) == np.shape(fitted)
            and np.array_equal(np.asarray(given, dtype=np.float64), np.asarray(fitted, np.float64))
            for given, fitted in pairs
        )
        and given_offset.shape == fitted_offset.shape
        and _offsets_agree(given_offset, fitted_offset, scale)
    )
    given, fitted = as_eager_frame(split.X), as_eager_frame(X_ref)
    return same and all(
        np.array_equal(
            np.asarray(given.column_array(name), dtype=object),
            np.asarray(fitted.column_array(name), dtype=object),
        )
        for name in exceedance_columns(model)
    )


def _offsets_agree(given: np.ndarray, fitted: np.ndarray, scale: Callable[[], Any]) -> bool:
    """Whether two offsets of one shape are equal, or within ``scale()`` per row of each other."""
    if np.array_equal(given, fitted):
        return True
    allowed = scale()
    return allowed is not None and bool(np.all(np.abs(given - fitted) <= allowed))


def opened_keys(view: SpliceModelView, piece: str) -> list[str]:
    """The keys of ``piece``'s own model whose terms open, in that model's order."""
    model = view.piece_model(piece)
    opened = _OPENED_PARAMETERS[piece]
    if opened is None or piece not in LSS_PIECES:
        return list(model._feature_order)
    return [key for key in model._feature_order if model.parameter_of(key) in opened]


def _keys_named(view: SpliceModelView, name: Any, opened: list[str]) -> list[str]:
    """The splice keys ``name`` opens: a splice key, or a column's term in every opened
    predictor."""
    if name in opened:
        return [name]
    if name in view._specs:
        raise EditorValueError(SHAPE_READ_ONLY.format(name=name))
    if name in view._interaction_specs:
        raise EditorValueError(INTERACTION.format(name=name))
    keys = [key for key in opened if view.column_of(key) == name]
    if keys:
        return keys
    if any(view.column_of(key) == name for key in view._interaction_specs):
        raise EditorValueError(INTERACTION.format(name=name))
    raise EditorKeyError(NOT_FOUND.format(name=name))


def _term_keys(view: SpliceModelView, terms: Sequence[str] | None) -> dict[str, list[str]]:
    """Each piece's own keys to open, in the piece's order, from ``terms`` named globally."""
    opened = {piece: opened_keys(view, piece) for piece in view.pieces}
    every = [global_key(piece, local) for piece, keys in opened.items() for local in keys]
    if terms is None:
        return opened
    asked = {key for name in terms for key in _keys_named(view, name, every)}
    return {
        piece: [local for local in keys if global_key(piece, local) in asked]
        for piece, keys in opened.items()
    }


def open_splice_pieces(
    splice: Any,
    terms: Sequence[str] | None,
    *,
    train_data: Any,
    validation_data: Any = None,
    test_data: Any = None,
    n_points: Any = None,
    with_se: bool = True,
    amount_unit: str | None = None,
    centering: str = "native",
) -> tuple[SpliceModelView, dict[str, EvaluationDataset], dict[str, Any]]:
    """The view of a fitted splice, its splits, and one ``EditorSession`` per piece, in the
    editor's piece order. Each piece session holds the terms of ``terms`` in its piece, under
    the piece's own keys, over the rows that piece was fitted on; a piece with none of them
    holds no term. ``terms`` names splice keys or bare columns; ``None`` opens every term of
    the opened parameters (``_OPENED_PARAMETERS``)."""
    state = _refuse_unopenable(splice, train_data, centering)
    accepted, _ = splice._offset_keys(state)
    for name, data in (("train", train_data), ("validation", validation_data), ("test", test_data)):
        reason = counts_order_reason(name, data)
        if reason is not None:
            raise EditorValueError(reason)
    _refuse_offset_form(
        {"train": train_data, "validation": validation_data, "test": test_data}, accepted
    )
    train_data = _amounts_as_fitted(splice, train_data)
    splits = coerce_evaluation_data(
        train_data=train_data,
        validation_data=validation_data,
        test_data=test_data,
        family=state.body.family,
        weight_semantics=splice.weight_semantics,
        offset_parameters=accepted,
    )
    train = splits["train"]
    for split in splits.values():
        try:
            splice._piece_offsets(split.offset)
        except ValueError as error:
            raise EditorValueError(f"{split.name}_data offsets: {error}") from error
    _refuse_other_rows(splice, state, train)
    view = SpliceModelView(splice, amount_unit=amount_unit, splits=splits)
    pieces = piece_sessions(view, _term_keys(view, terms), n_points=n_points, with_se=with_se)
    if "exceedance" in pieces and exceedance_rows_unchecked(view.piece_model("exceedance")):
        warnings.warn(UNCHECKED_EXCEEDANCE_ROWS, UserWarning, stacklevel=2)
    return view, splits, pieces


def _named(model: Any) -> str:
    """Return a splice's families, method and threshold in words, or another model's class name."""
    if not isinstance(model, Splice):
        return f"a {type(model).__name__}"
    config = model._config
    families = f"{type(config.body.family).__name__} and {type(config.tail.family).__name__}"
    return f"a Splice of {families}, method={model.method!r}, threshold={model.threshold:,.12g}"


def refuse_other_folds(splice: Any, cv: Any) -> None:
    """Refuse a ``cv`` result whose kept fold models do not match ``splice``'s families, method
    or threshold, so another model's curves are not drawn under this splice's parts."""
    own = _named(splice)
    for fold in getattr(cv, "estimators", None) or ():
        if fold is not None and _named(fold) != own:
            raise EditorValueError(OTHER_SPLICE_FOLDS.format(folds=_named(fold), splice=own))


def cv_rows(splice: Any, cv_data: Any) -> EvaluationDataset | None:
    """Coerce ``cv_data`` into a splice split, with counts and splice-keyed offsets."""
    if (reason := counts_order_reason("cv", cv_data)) is not None:
        raise EditorValueError(reason)
    state = _current(splice)
    accepted, _ = splice._offset_keys(state)
    _refuse_offset_form({"cv": cv_data}, accepted)
    return coerce_dataset(
        "cv",
        cv_data,
        family=state.body.family,
        weight_semantics=splice.weight_semantics,
        offset_parameters=accepted,
    )


def piece_sessions(
    view: SpliceModelView, keys: Mapping[str, Sequence[str]], *, n_points: Any, with_se: bool
) -> dict[str, Any]:
    """One ``EditorSession`` per piece of the fit ``view`` reads now, in the editor's piece
    order, holding the terms of ``keys`` (each piece's own keys) over the rows that piece was
    fitted on."""
    # Imported here: the session module dispatches a splice to this one.
    from superglm.editor.session import EditorSession

    pieces: dict[str, Any] = {}
    for piece in view.pieces:
        model, piece_train = view.piece_model(piece), view.piece_train(piece)
        editable = EditorSession._editable_terms_from_model(
            model,
            list(keys.get(piece, ())),
            n_points=n_points,
            centering="native",
            with_se=with_se,
            train_data=piece_train,
        )
        pieces[piece] = EditorSession(
            model,
            editable,
            n_points=n_points,
            centering="native",
            reference_model=model,
            evaluation_data={"train": piece_train},
            with_se=with_se,
        )
    if "exceedance" in pieces and exceedance_rows_unchecked(view.piece_model("exceedance")):
        pieces["exceedance"]._notice = UNCHECKED_EXCEEDANCE_ROWS
    return pieces


__all__ = ["open_splice_pieces", "opened_keys", "piece_sessions"]
