"""A fitted Splice, read by the editor as its pieces: a body, a chance above, a tail.

A splice's terms are keyed ``"<predictor>:<term>"``, where the predictor is the splice's own
``offsets=`` key: ``body.<parameter>``, ``tail.<parameter>`` or ``exceedance`` (the chance above
the threshold, in the split method). :func:`piece_key` names the piece a key belongs to and the
key that piece's own model uses: ``"body.mean:age"`` is ``("body", "mean:age")`` and
``"exceedance:region"`` is ``("exceedance", "region")``.

:class:`SpliceModelView` holds the opened splice and the session's splits, and reads each piece
as the editor reads that kind of model: the body and the tail through an
:class:`~superglm.editor.lss.view.LSSModelView` over the rows that piece was fitted on, the
chance above as its own binomial SuperGLM. What it reads is kept per published fit of the
splice, and read again when the splice is refitted in place.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from superglm._frame import as_eager_frame
from superglm.distributional.offsets import offset_columns, prediction_offsets
from superglm.distributional.response import unvalidated_response, validated_response_array
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.lss.view import LSSModelView

if TYPE_CHECKING:
    from superglm.distributional.splice import Splice
    from superglm.distributional.splice_law import SplicedFit

#: The pieces in the order the editor lists them; the layer method has no ``exceedance``.
PIECES = ("body", "exceedance", "tail")
#: The pieces modelled by a SuperLSS, whose keys name a parameter.
LSS_PIECES = ("body", "tail")


def splice_key(predictor: str, term: str) -> str:
    """The editor's key for ``term`` in the splice predictor ``predictor`` (``body.mean``)."""
    return f"{predictor}:{term}"


def global_key(piece: str, local: str) -> str:
    """The splice key of ``local``, a key of ``piece``'s own model (:func:`piece_key` inverse)."""
    return f"{piece}.{local}" if piece in LSS_PIECES else splice_key(piece, local)


def piece_key(key: str) -> tuple[str, str]:
    """The piece a splice key belongs to and that piece's own key for the term."""
    predictor, separator, term = key.partition(":") if isinstance(key, str) else ("", "", "")
    piece, dot, parameter = predictor.partition(".")
    if separator and term:
        if piece in LSS_PIECES and dot and parameter:
            return piece, f"{parameter}:{term}"
        if piece == "exceedance" and not dot:
            return piece, term
    raise EditorKeyError(
        f"{key!r} is not a splice term key; expected '<predictor>:<term>' with the predictor "
        "'body.<parameter>', 'exceedance' or 'tail.<parameter>', such as 'body.mean:age'."
    )


def is_splice(model: object) -> bool:
    """Whether ``model`` is a Splice or the view the editor holds of one."""
    if isinstance(model, SpliceModelView):
        return True
    # A Splice exists only once its module is loaded, so a session of another model never
    # imports it here.
    module = sys.modules.get("superglm.distributional.splice")
    splice = getattr(module, "Splice", None)
    return splice is not None and isinstance(model, splice)


def _current(splice: Splice) -> Any:
    """The splice's published fit, refused in the library's own words when a piece was
    refitted outside it."""
    try:
        return splice._current()
    except ValueError as error:
        raise EditorValueError(str(error)) from error


def piece_responses(method: str, threshold: float, y: np.ndarray) -> dict[str, np.ndarray]:
    """Each piece's response on rows with amounts ``y``, as the splice fitted it: the split
    body the amount, the layer body the amount capped at the threshold, the tail the excess
    over it, the chance above 1 for an amount above it."""
    return {
        "body": y if method == "split" else np.minimum(y, threshold),
        "exceedance": (y > threshold).astype(np.float64),
        "tail": y - threshold,
    }


def counted_rows(splice: Splice, state: Any) -> np.ndarray:
    """The rows of positive count the splice's fit kept: every piece's rows are among them."""
    return state.record.piece_rows("exceedance" if splice.method == "split" else "body")


def counted_amounts(splice: Splice, train: EvaluationDataset, rows: np.ndarray) -> np.ndarray:
    """The amounts of ``train`` on ``rows``, the rows of positive count, read as the fit reads
    them: the amounts of the rows it drops are never read, so they may hold anything."""
    family = splice._config.body.family
    raw = unvalidated_response(train.y, family=family, n_rows=train.n_obs)
    return validated_response_array(raw[rows], family=family, n_rows=len(rows))


def exceedance_columns(model: Any) -> tuple[str, ...]:
    """The columns the fitted chance-above model reads: every term it fitted, the columns
    SuperGLM detected for itself included, and its interactions' parents. Its own offset
    column (``OFFSET``) is not among them: SuperGLM builds it from the offset."""
    from superglm.offset_input import OFFSET

    names = [*model._specs]
    for spec in model._interaction_specs.values():
        names.extend(spec.parent_names)
    return tuple(name for name in dict.fromkeys(names) if name != OFFSET)


def _exceedance_offset(
    splice: Splice, frame: Any, supplied: Mapping[str, Any], rows: np.ndarray
) -> np.ndarray | None:
    """The split method's exceedance offset on ``rows``, resolved over every row of ``frame``
    as the fit resolves it (shape and labels) and read on ``rows`` alone; ``None`` without one.
    A supplied ``"exceedance"`` replaces the declared offset, as in prediction."""
    declaration = splice._config.exceedance_offset
    if declaration.offset is None and "exceedance" not in supplied:
        return None
    replacement = {"exceedance": supplied["exceedance"]} if "exceedance" in supplied else None
    return prediction_offsets((declaration,), frame, replacement, positions=rows)["exceedance"]


def exceedance_offset_scale(
    splice: Splice, frame: Any, supplied: Mapping[str, Any], rows: np.ndarray
) -> np.ndarray | None:
    """Per row of ``rows``, the rounding allowed between the exceedance offset the fit summed
    and the one opening sums; ``None`` without an exceedance offset.

    The fit sums its declared sources in declared order; opening sums the declared columns and
    then a supplied replacement for the array sources. Each is a sum of at most ``k`` terms, so
    each is within ``(k - 1) u / (1 - (k - 1) u)`` of the exact sum times the sum of its terms'
    magnitudes (Higham, 2002, section 4.2), and the two differ by at most ``k u S``, where ``k``
    counts every source on either side and ``S`` sums their magnitudes on the row: the declared
    columns, the declared arrays and the replacement.
    """
    from superglm.distributional.offsets import shape_fit_offsets

    declaration = splice._config.exceedance_offset
    if declaration.offset is None and "exceedance" not in supplied:
        return None
    eager = as_eager_frame(frame)
    terms = [*shape_fit_offsets((declaration,), eager)["exceedance"]]
    if "exceedance" in supplied:
        terms.append(np.asarray(supplied["exceedance"]))
    with np.errstate(invalid="ignore", over="ignore"):
        magnitude = sum(np.abs(np.asarray(term[rows], dtype=np.float64)) for term in terms)
    return len(terms) * (np.finfo(np.float64).eps / 2) * magnitude


def piece_splits(splice: Splice, state: Any, train: EvaluationDataset) -> dict[str, Any]:
    """Each piece's training split: the rows the fit recorded for it, the response it was fitted
    on, their counts and its own offsets (a dict by parameter for the body and the tail). Like
    the fit, it selects the rows of positive count before it reads an amount or an offset. The
    chance above's rows carry its own offset column when a term reads it, built by SuperGLM's
    ``offset_frame`` from its offset."""
    from superglm.offset_input import model_reads_offset, offset_frame

    record = state.record
    frame = as_eager_frame(train.X)
    counted = counted_rows(splice, state)
    y = np.full(train.n_obs, np.nan)
    y[counted] = counted_amounts(splice, train, counted)
    weights = None if train.sample_weight is None else np.asarray(train.sample_weight)
    supplied: Mapping[str, Any] = train.offset or {}
    pieces = [piece for piece in PIECES if piece != "exceedance" or state.exceedance is not None]
    splits: dict[str, Any] = {}
    for piece in pieces:
        rows = record.piece_rows(piece)
        response = piece_responses(splice.method, splice.threshold, y[rows])[piece]
        X = frame.take_rows(rows)
        if piece == "exceedance":
            offset: Any = _exceedance_offset(splice, frame, supplied, rows)
            if model_reads_offset(state.exceedance):
                X = as_eager_frame(offset_frame(state.exceedance, X, offset)).native
        else:
            prefix = f"{piece}."
            owned = {
                key.removeprefix(prefix): np.asarray(values)[rows]
                for key, values in supplied.items()
                if key.startswith(prefix)
            }
            offset = owned or None
        splits[piece] = EvaluationDataset(
            name="train",
            label="Train",
            X=X,
            y=response,
            sample_weight=None if weights is None else weights[rows],
            offset=offset,
            source=train.source,
        )
    return splits


@dataclass
class _SpliceReading:
    """What a ``SpliceModelView`` read from one published fit of its splice: each piece's
    model as the editor reads it, its training split, and the fitted core the checks read.
    The view replaces it whole when the splice is refitted in place."""

    state: Any
    core: SplicedFit
    models: Mapping[str, Any]
    splits: Mapping[str, Any]
    specs: Mapping[str, Any]
    feature_order: list[str]
    interaction_specs: Mapping[str, Any]
    reference_row: pd.DataFrame | None = None
    #: Each split as the computations over its rows read it (``levels.readable_split``), by
    #: name, with the split it was read from.
    readable: dict[str, tuple[Any, Any]] = field(default_factory=dict)

    @classmethod
    def of(
        cls, splice: Splice, train: EvaluationDataset, amount_unit: str | None
    ) -> _SpliceReading:
        from superglm.distributional.splice_law import SplicedFit

        state = _current(splice)
        splits = piece_splits(splice, state, train)
        models: dict[str, Any] = {}
        specs: dict[str, Any] = {}
        interactions: dict[str, Any] = {}
        for piece, split in splits.items():
            fitted = getattr(state, piece)
            model = (
                LSSModelView(fitted, None, amount_unit=amount_unit, splits={"train": split})
                if piece in LSS_PIECES
                else fitted
            )
            models[piece] = model
            for local in model._feature_order:
                specs[global_key(piece, local)] = model._specs[local]
            for local, spec in model._interaction_specs.items():
                interactions[global_key(piece, local)] = spec
        return cls(
            state,
            SplicedFit.of(splice),
            MappingProxyType(models),
            MappingProxyType(splits),
            MappingProxyType(specs),
            list(specs),
            MappingProxyType(interactions),
        )


class SpliceModelView:
    """The editor's view of a fitted Splice and the rows it was fitted on.

    ``splits`` are the session's splits of the whole splice, shared, not copied
    (``share_splits``): their ``"train"`` split holds every row the splice was fitted on, its
    counts and its offsets keyed as the splice's ``offsets=`` takes them. ``amount_unit`` only
    labels what the editor shows.
    """

    def __init__(
        self,
        splice: Splice,
        *,
        amount_unit: str | None = None,
        splits: Mapping[str, Any] | None = None,
    ) -> None:
        self.splice = splice
        self.amount_unit = amount_unit
        self._splits: Mapping[str, Any] = {} if splits is None else splits
        self._read: _SpliceReading | None = None
        self._read = self._reading

    def share_splits(self, splits: Mapping[str, Any]) -> None:
        """Read the training split from ``splits``, the session's own, from now on."""
        self._splits = splits

    @property
    def _train(self) -> EvaluationDataset:
        train = self._splits.get("train")
        if train is None:
            raise EditorValueError(
                "Opening a splice needs its training rows: pass train_data=(X, y, counts, offsets)."
            )
        return train

    @property
    def _reading(self) -> _SpliceReading:
        """What the view read from the fit the splice publishes now; a refit in place publishes
        another, and everything read here is read again from it."""
        read = self._read
        if read is None or self.splice._state is not read.state:
            self._read = read = _SpliceReading.of(self.splice, self._train, self.amount_unit)
        return read

    @property
    def threshold(self) -> float:
        return self.splice.threshold

    @property
    def method(self) -> str:
        return self.splice.method

    @property
    def fit_in_force(self) -> SplicedFit:
        """The fitted core of the splice's published fit, the same object while it lives."""
        return self._reading.core

    @property
    def pieces(self) -> tuple[str, ...]:
        """The splice's pieces in the editor's order."""
        return tuple(self._reading.models)

    def piece_model(self, piece: str) -> Any:
        """The piece's model as the editor reads it: an ``LSSModelView`` or the SuperGLM."""
        models = self._reading.models
        if piece not in models:
            raise EditorKeyError(
                f"This {self.method} splice has no {piece!r} piece; its pieces are "
                f"{', '.join(models)}."
            )
        return models[piece]

    def piece_train(self, piece: str) -> EvaluationDataset:
        """The rows the piece was fitted on, with its own response, counts and offsets."""
        self.piece_model(piece)
        return self._reading.splits[piece]

    def owner(self, key: str) -> tuple[Any, str]:
        """The piece model that holds the term ``key``, and that model's own key for it."""
        piece, local = piece_key(key)
        return self.piece_model(piece), local

    def piece_of(self, key: str) -> str:
        """The piece of this splice that holds the term ``key``."""
        piece, _ = piece_key(key)
        self.piece_model(piece)
        return piece

    @property
    def _specs(self) -> Mapping[str, Any]:
        return self._reading.specs

    @property
    def _feature_order(self) -> list[str]:
        return self._reading.feature_order

    @property
    def _interaction_specs(self) -> Mapping[str, Any]:
        return self._reading.interaction_specs

    def column_of(self, key: str) -> str:
        """The data column a splice key's term reads."""
        piece, local = piece_key(key)
        return local.partition(":")[2] if piece in LSS_PIECES else local

    def data_columns(self) -> tuple[str, ...]:
        """Every column a fitted piece reads: its feature, interaction-parent and offset
        columns."""
        names: list[str] = []
        for piece, model in self._reading.models.items():
            if piece in LSS_PIECES:
                names.extend(model.data_columns())
            else:
                names.extend(exceedance_columns(model))
                names.extend(offset_columns((self.splice._config.exceedance_offset,)))
        return tuple(dict.fromkeys(names))

    def reference_row(self) -> pd.DataFrame:
        """One row with every column the splice reads at its training centre, read over the
        rows of positive count as an ``LSSModelView`` reads its own (``_reference_value``), by
        the terms of every fitted piece, the chance above's included: a column some term reads
        with levels is held at the most common level every such term fitted, any other at the
        median of its values. Computed once per fit; each call returns a copy."""
        from superglm.distributional.terms import _reference_value

        reading = self._reading
        if reading.reference_row is None:
            train = self._train
            counts = (
                np.ones(train.n_obs)
                if train.sample_weight is None
                else np.asarray(train.sample_weight, dtype=np.float64)
            )
            frame = as_eager_frame(as_eager_frame(train.X).take_rows(np.flatnonzero(counts > 0)))
            terms = _every_piece_terms(reading.models)
            reading.reference_row = pd.DataFrame(
                {name: [_reference_value(terms, frame, name)] for name in self.data_columns()},
                index=[0],
            )
        return reading.reference_row.copy()


def _every_piece_terms(models: Mapping[str, Any]) -> Any:
    """Every fitted piece's term definitions in the form ``_reference_value`` reads them, a fit
    with ``compiled_predictors``: the body's and the tail's predictors, then the chance
    above's terms as one more predictor."""
    from types import SimpleNamespace

    predictors: list[Any] = []
    for piece, model in models.items():
        if piece in LSS_PIECES:
            predictors.extend(model._fitted.compiled_predictors)
        else:
            compiled = SimpleNamespace(
                specs=dict(model._specs), interaction_specs=dict(model._interaction_specs)
            )
            predictors.append(SimpleNamespace(compiled=compiled))
    return SimpleNamespace(compiled_predictors=predictors)
