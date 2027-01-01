"""Cross-validation adapter and shared score totals for a :class:`~superglm.Splice`.

:class:`SpliceFolds` delegates cloning, level binding and fit summaries to each piece's own fold
adapter, refitting the whole splice at its declared threshold, tail family and method on every
fold and scoring the spliced distribution on held-out rows. :func:`declared_splice` rebuilds an
unfitted splice from a fitted one, and :func:`score_totals` supplies the ratio-of-sums totals
shared with the editor's Validation table.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from types import MappingProxyType
from typing import Any

import numpy as np

from superglm._frame import as_eager_frame
from superglm.distributional.cross_validation import LSSFolds, parts_ratio
from superglm.distributional.offsets import (
    offset_columns,
    shape_fit_offsets,
    sum_offset_sources,
    take_offset,
)
from superglm.distributional.rebuild import replayed_declarations, unfitted_clone
from superglm.distributional.splice import _PIECES, _restored, _splice_weights, censored_rows
from superglm.validation import _normalized_gini


def declared_splice(splice, X=None, offsets=None):
    """Return an unfitted splice matching ``splice``'s declaration, without hand edits.

    When ``offsets`` is given (keyed as in ``predict``), its arrays replace the declared array
    offsets for the rows of ``X`` while column offset sources stay unchanged.
    """
    config = splice._config
    if offsets:
        _, _, given = splice._piece_offsets(offsets)
        for role in ("body", "tail"):
            if given[role]:
                piece = unfitted_clone(getattr(config, role))
                piece._predictors = replayed_declarations(piece._predictors, X, given[role])
                config = replace(config, **{role: piece})
        if "exceedance" in offsets:
            own = {"exceedance": offsets["exceedance"]}
            (declared,) = replayed_declarations((config.exceedance_offset,), X, own)
            config = replace(config, exceedance_offset=declared)
    return _restored(config, None)


#: ``Splice.scores`` column name for each per-row cross-validation score.
_COLUMNS = {"nll": "log", "crps": "crps"}


def score_totals(
    splice,
    X,
    y,
    *,
    sample_weight=None,
    offset=None,
    which: tuple[str, ...] = ("nll", "crps", "actual_expected"),
) -> dict[str, tuple[float, float]]:
    """Return each score in ``which`` as ``(numerator, denominator)`` over positive-count rows.

    ``nll`` and ``crps`` sum the count-weighted columns of :meth:`Splice.scores` over the total
    count; ``actual_expected`` divides the count-weighted observed total by the count-weighted
    predicted mean total. Any positive-count row without a valid predicted law raises
    :class:`NoPredictedMeanError`.
    """
    rows = splice._scored_rows(X, y, sample_weight, None, offset, "the scores")
    totals = {}
    columns = tuple(_COLUMNS[name] for name in which if name in _COLUMNS)
    if columns:
        table = splice.scores(X, y, which=columns, sample_weight=sample_weight, offsets=offset)
        size = float(rows.counts.sum())
    for name in which:
        if name in _COLUMNS:
            totals[name] = (float(table[_COLUMNS[name]].to_numpy()[rows.positions].sum()), size)
        else:
            expected = float(np.sum(rows.counts * splice._mean(rows.law)))
            totals[name] = (float(np.sum(rows.counts * rows.response)), expected)
    return totals


def _parts(name: str, splice, X, y, *, sample_weight=None, offset=None) -> tuple[float, float]:
    return score_totals(splice, X, y, sample_weight=sample_weight, offset=offset, which=(name,))[
        name
    ]


def _score(name: str, splice, X, y, *, sample_weight=None, offset=None) -> float:
    return parts_ratio(*_parts(name, splice, X, y, sample_weight=sample_weight, offset=offset))


def _gini(splice, X, y, *, sample_weight=None, offset=None) -> float:
    """Normalised Gini of the predicted mean over positive-count rows."""
    rows = splice._scored_rows(X, y, sample_weight, None, offset, "the Gini")
    if len(rows.response) == 0:
        return float("nan")
    return _normalized_gini(rows.response, splice._mean(rows.law), rows.counts)


class SpliceFolds(LSSFolds):
    """Fold adapter letting ``cross_validate`` clone, fit, read and score a :class:`Splice`.

    A splice built with ``Splice.from_models`` or edited in the editor is refitted from its
    declared piece templates; hand-edited curves are not carried into folds.
    """

    pooled_parts: Mapping[str, Callable] = {
        name: partial(_parts, name) for name in ("nll", "crps", "actual_expected")
    }
    scorers: Mapping[str, Callable] = {
        "nll": partial(_score, "nll"),
        "crps": partial(_score, "crps"),
        "gini": _gini,
        "actual_expected": partial(_score, "actual_expected"),
    }
    default_scoring = tuple(scorers)
    fold_fit_kwargs: Mapping[str, Any] = MappingProxyType({})
    rows_by_label = True
    bounds_refusal = (
        "cross_validate takes no truncation= or censored= for a Splice: its folds fit and score "
        "complete rows only. Fit censored rows with splice.fit_reml(..., censored=...) and score "
        "a held-out split with splice.scores(X, y, which=('log',), censored=...)."
    )
    offset_refusal = (
        "cross_validate takes no offset= for a Splice. Declare offsets on the splice with "
        "offsets={'body.mean': ..., 'exceedance': ...}, with exceedance_offset=, or with "
        "offset= on a predictor helper."
    )

    def __init__(self, model, adapter: Callable[[Any], Any]) -> None:
        """Build each piece's fold adapter using ``adapter`` (``fold_adapter``)."""
        super().__init__(model)
        templates = {role: getattr(model._config, role) for role in _PIECES}
        self.pieces = {
            role: adapter(template) for role, template in templates.items() if template is not None
        }

    def refuse_fit(self, fit_mode: str, fit_kwargs: Mapping[str, Any]) -> None:
        """Refuse a splice fitted with censored rows, then run the inherited fit checks."""
        state = self.model._state
        if state.tag == "fitted" and (n := censored_rows(state, self.model.method)):
            raise ValueError(
                f"This splice was fitted with {n:,} censored rows. cross_validate fits and "
                "scores complete rows only, so each censoring bound would be read as uncensored. "
                "Score a held-out split with splice.scores(X, y, censored=...) instead."
            )
        super().refuse_fit(fit_mode, fit_kwargs)

    @property
    def family(self) -> Any:
        """The body's family, whose response contract the whole splice follows."""
        return self.pieces["body"].family

    def offset_declarations(self) -> dict[str, Any]:
        """Body, tail and exceedance offset declarations, keyed by ``predict`` offset prefix."""
        config = self.model._config
        return {
            "body.": config.body._predictors,
            "tail.": config.tail._predictors,
            "": (config.exceedance_offset,),
        }

    def unset_smoothing(self) -> list[str]:
        """Unfixed body and tail penalty names on a fitted splice; exceedance holds its own."""
        state = self.model._state
        if state.tag != "fitted":
            return []
        return [
            f"{role}.{name}"
            for role, piece in (("body", state.body), ("tail", state.tail))
            for name in LSSFolds(piece).unset_smoothing()
        ]

    def read_columns(self, frame) -> tuple[str, ...]:
        """Sorted union of columns read by all pieces, including exceedance offset columns."""
        names = {name for piece in self.pieces.values() for name in piece.read_columns(frame)}
        names.update(offset_columns((self.model._config.exceedance_offset,)))
        return tuple(sorted(names, key=repr))

    def level_bindings(self, frame, sample_weight, offset=None) -> dict[str, dict[Any, Any]]:
        """Resolve each piece's level universe once from all positive-count rows.

        The tail uses all positive-count rows too, even though it fits only above the threshold,
        so held-out rows whose level never appears above the threshold predict at base level.
        """
        counts = _splice_weights(sample_weight, len(frame), self.model._weight_contract)
        kept = np.flatnonzero(counts > 0)
        own = self.model._config.exceedance_offset
        offsets = {}
        if own.offset is not None:
            offsets = sum_offset_sources(shape_fit_offsets((own,), frame), kept)
        if len(kept) < len(frame):
            frame, sample_weight = as_eager_frame(frame.take_rows(kept)), counts[kept]
        return {
            role: piece.level_bindings(frame, sample_weight, offsets.get(role))
            for role, piece in self.pieces.items()
        }

    def estimator(self, bindings: Mapping[str, Mapping[Any, Any]], *, rows=None):
        """Return a fresh unfitted splice cloned from each piece; ``self.model`` is unchanged."""
        config = self.model._config
        pieces = {
            role: piece.estimator(bindings[role], rows=rows) for role, piece in self.pieces.items()
        }
        offset = config.exceedance_offset
        if rows is not None:
            offset = replace(offset, offset=take_offset(offset.offset, rows))
        return _restored(replace(config, exceedance_offset=offset, **pieces), None)

    def _of_pieces(self, estimator, method: str, *args) -> dict[str, Any]:
        """Call ``method`` on each piece's fold adapter with its fitted piece, keyed by piece."""
        state = estimator._current()
        return {
            role: getattr(piece, method)(getattr(state, role), *args)
            for role, piece in self.pieces.items()
        }

    def fit_summary(self, estimator, fit_mode: str) -> dict[str, Any]:
        """Aggregate piece summaries: converged if all pieces did; iterations and EDF summed."""
        read = list(self._of_pieces(estimator, "fit_summary", fit_mode).values())
        return {
            name: all(one[name] for one in read)
            if name == "converged"
            else sum(one[name] for one in read)
            for name in read[0]
        }

    def live_lambdas(self, estimator) -> dict[str, float]:
        """Warm-start smoothing strengths across pieces, keyed as ``Splice.fit_reml`` takes."""
        return {
            f"{role}.{name}": value
            for role, found in self._of_pieces(estimator, "live_lambdas").items()
            for name, value in (found or {}).items()
        }
