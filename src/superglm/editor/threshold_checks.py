"""The editor's threshold views of a SuperLSS or a splice on one split: Calibration by threshold
and Edit against fit's By threshold mode.

* ``check_threshold_calibration``: the model in force's Brier score of "value at most z" at every
  threshold, split into miscalibration, discrimination and uncertainty, with MCB(z) against its
  luck line (:func:`superglm.crps_by_threshold` with ``decompose=True``; Gneiting and Ranjan
  2011, *JBES* 29(3); Arnold, Walz, Ziegel and Gneiting 2024, *EJS* 18(2), eq. 16).
* ``check_compare_threshold``: the edited model against the fitted one on the split's rows: each
  one's Brier curve, whose integral over every threshold is its CRPS, their difference with its
  whole-graph band, and the CRPS per row from the row scores, overall and by a column of the rows (:func:`superglm.compare`,
  ``which="crps"``).

**The luck line.** On the rows the model was fitted on, each of ``THRESHOLD_REDRAWS`` redraws
draws every row from the model's own law (Gneiting and Resin 2023, *EJS* 17(2), Appendix B). On
any other split it is a holdout predictive check (Moran, Blei and Ranganath 2024, *JRSS B*,
doi:10.1093/jrsssb/qkad105, Algorithm 1), as every Assess band is: redraw ``b`` draws each row
from its law at the fit's posterior draw ``b`` shifted by the edit
(:func:`~superglm.editor.mean_checks.replicate_source`), which the library reads through
``samplers=``. A row that stands for several draws one outcome per occurrence, all at that
row's parameters of draw ``b``, as the other Assess replicates draw them. Rows the posterior
cannot draw keep the model law, and the body says so. The line holds for the whole curve at
once by Barnard's rank over 39 redraws, exact at the 2nd largest (Myllymaki et al. 2017,
*JRSS B* 79(2)).

**Cost.** A body reads every row at ``THRESHOLD_POINTS`` thresholds and is asked only when its
view is opened. No row is left out: the payload is the library's on the split's own rows.

A body is JSON-clean: a value with no finite number is ``None``. A view the model or split cannot
answer is the unavailable body, whose ``reason`` is the editor's own sentence; no library note is
shown verbatim.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.checks.scores import _scoring_rows
from superglm.distributional.kernels._common import UnrepresentableLawError
from superglm.distributional.posterior import _spliced
from superglm.distributional.response import response_spec
from superglm.distributional.weights import LikelihoodWeightError, resolve_likelihood_weights
from superglm.editor.checks import (
    _FIT_ROWS,
    _NO_DISTRIBUTION_FUNCTION,
    _NOT_LSS,
    _UNREPRESENTED_LAW,
    _UNSAMPLED_FIT,
    _UNSIMULATED_ROWS,
    CHECK_ALPHA,
    CHECK_SEED,
    CheckUnavailable,
    _answered,
    _law_model,
    _NotSampled,
    _rows_reason,
    _unavailable,
)
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.mean_checks import (
    _CARDS,
    _NO_EDIT,
    MEAN_OUTCOME_SEED,
    ReplicateSource,
    _counted,
    _groups,
    _law_sampler,
    _library_model,
    _read,
    _scored,
    _segments,
    _source,
    _Split,
    response_kind,
)
from superglm.evaluation._law import distribution_function_reason
from superglm.evaluation.forecast import Forecast
from superglm.evaluation.paired import compare
from superglm.evaluation.threshold import NonFiniteCrpsError, ThresholdScores, crps_by_threshold

#: Thresholds a body reads: the library's default grid, "fast for interactive checks".
THRESHOLD_POINTS = 200
#: Redraws behind the luck line: at ``CHECK_ALPHA`` Barnard's rule reads the 2nd largest.
THRESHOLD_REDRAWS = 39
#: The views this module answers, each computed only when its view is opened.
THRESHOLD_REPORTS = ("check_threshold_calibration", "check_compare_threshold")

_NO_WEIGHTED_DISTRIBUTION = (
    "This model's family has no distribution function under weights other than 1, so it has no "
    "{label}."
)
_BOUNDED_FIT = (
    "This model was fitted to rows known only within bounds (truncated or censored), and the "
    "{label} reads every row as a complete value, so this model has none."
)
_NON_FINITE_CRPS = (
    "The predicted distribution's CRPS is not finite on some rows of {split}, so it has no {label}."
)
_NO_MOVE = (
    "The current model predicts the rows of {split} as the original does, so the two read "
    "the same at every threshold."
)
#: The checks' sentences for a held-out split that keeps the known level, said of a luck line.
_LUCK_NOTES = {
    _UNSAMPLED_FIT: (
        "The luck line treats the fitted parameters as exact, because the fit's uncertainty "
        "could not be sampled."
    ),
    _UNSIMULATED_ROWS: (
        "The luck line treats the fitted parameters as exact, because these rows could not be "
        "simulated."
    ),
}
_UNRESOLVED = (
    "The thresholds are spaced too far apart to follow {who}'s distribution on some rows, which "
    "rises more steeply than they are spaced, so {who}'s CRPS on these thresholds is not its CRPS "
    "from the row scores{split}."
)
_MISSED = "{who}'s CRPS on these thresholds misses its CRPS from the row scores by {share}%{split}."
#: What either sentence adds where the body splits the CRPS: its parts can carry the grid's error.
_SPLIT_ERROR = ", and its MCB, DSC and UNC can carry the grid's error too"
#: Model name used in grid-error notes; capitalised when it opens a sentence.
_WHO = {
    "check_threshold_calibration": {"a": "the model"},
    "check_compare_threshold": {"a": "the current model", "b": "the original"},
}


def _prior(scored: Any, dataset: EvaluationDataset) -> NDArray[np.float64] | None:
    """The split's prior weights as the library's law reads them, ``None`` for unit or frequency
    weights; ``None`` too for weights the fit refuses, whose sentence ``lss_rows_reason`` gives.
    Reads no outcome."""
    contract = scored.fit_state.weight_contract
    try:
        resolved = resolve_likelihood_weights(
            dataset.sample_weight, n_observations=dataset.n_obs, contract=contract
        )
    except LikelihoodWeightError:
        return None
    if contract.semantics != "prior" or resolved.provenance.all_unit:
        return None
    return np.asarray(resolved.values, dtype=np.float64)


def _refusal(report: str, model: Any, scored: Any, dataset: EvaluationDataset) -> str | None:
    """Why ``report`` cannot be read on ``dataset``, in order: the model, its family's
    distribution function under the split's weights, a fit to bounded rows, then the split's
    rows (``lss_rows_reason``, or a splice's ``splice_rows_reason``). Reads no distribution
    function. A splice's bounded rows are its own, never its pieces': a split body is fitted to
    truncated rows, yet the splice reads every row whole."""
    law = _law_model(model)
    if law is None:
        return _NOT_LSS
    family, label = scored.family, _CARDS[report]
    if response_spec(family).shape or distribution_function_reason(family, None) is not None:
        return _NO_DISTRIBUTION_FUNCTION.format(label=label)
    prior = _prior(scored, dataset)
    if prior is not None and distribution_function_reason(family, prior) is not None:
        return _NO_WEIGHTED_DISTRIBUTION.format(label=label)
    state = scored.fit_state
    if state.truncated_row_count + state.censored_row_count:
        return _BOUNDED_FIT.format(label=label)
    return _rows_reason(law, dataset, scored)


def threshold_mode(model: Any, dataset: EvaluationDataset, *, scored: Any = None) -> dict:
    """Whether Edit against fit has its By threshold mode on ``dataset``, and the sentence when
    it has not: the refusals of :func:`compare_threshold_body` that read no distribution
    function. ``scored`` is ``model``'s fitted model as a caller captured it."""
    scored = _scored(model) if scored is None else scored
    reason = _refusal("check_compare_threshold", model, scored, dataset)
    return {"available": reason is None, "reason": reason}


def _guarded(report: str, dataset: EvaluationDataset, read: Callable[[], dict]) -> dict[str, Any]:
    """``read()``, or the unavailable body of the refusal it raised, told apart by type."""
    try:
        return read()
    except CheckUnavailable as unavailable:
        return _unavailable(unavailable.reason)
    except UnrepresentableLawError:
        return _unavailable(_UNREPRESENTED_LAW)
    except NonFiniteCrpsError:
        return _unavailable(_NON_FINITE_CRPS.format(split=dataset.label, label=_CARDS[report]))


def _scores_json(scores: ThresholdScores) -> dict[str, Any]:
    """The library's payload with its notes left to the editor."""
    payload = scores.to_json()
    payload["notes"] = []
    return payload


def _notes(report: str, scores: ThresholdScores) -> list[str]:
    """The editor's sentences for what the library notes of a curve whose area misses its CRPS,
    by its rule: a gap above the CRPS is a law the thresholds cannot follow, one above a
    thousandth of it a share missed; where the body splits the CRPS, either adds that its MCB,
    DSC and UNC can carry the grid's error too, as its MCB total can then fall below 0. The library's
    other notes cannot arise here: the split
    refuses frequency weights that are not whole counts, and a count family outcomes that are
    not whole numbers."""
    notes = []
    for name, entry in scores.totals.items():
        who, crps, gap = _WHO[report][name], entry["crps"], abs(entry["gap"])
        split = _SPLIT_ERROR if "mcb" in entry else ""
        if gap > max(crps, 0.0):
            notes.append(_UNRESOLVED.format(who=who, split=split))
        elif gap > 1e-3 * crps:
            share = f"{100.0 * gap / crps:.2g}"
            notes.append(_MISSED.format(who=who.capitalize(), share=share, split=split))
    return notes


# --------------------------------------------------------------------------- #
# Calibration by threshold
# --------------------------------------------------------------------------- #


def _decomposed(
    scored: Any,
    dataset: EvaluationDataset,
    y: NDArray[np.float64],
    seed: int,
    sampler: Callable[[np.random.Generator], Iterator[NDArray[np.float64]]] | None,
) -> ThresholdScores:
    return crps_by_threshold(
        scored,
        dataset.X,
        y,
        sample_weight=dataset.sample_weight,
        offsets=dataset.offset,
        decompose=True,
        n_points=THRESHOLD_POINTS,
        n_redraws=THRESHOLD_REDRAWS,
        alpha=CHECK_ALPHA,
        seed=seed,
        samplers=None if sampler is None else {"a": sampler},
    )


def _sampler(
    scored: Any, dataset: EvaluationDataset, split: _Split, source: ReplicateSource
) -> Callable[[np.random.Generator], Iterator[NDArray[np.float64]]]:
    """Redraw ``b`` of ``source`` at the ``b``-th call, one outcome per occurrence of the rows
    the library's law reads, in its order, in the pieces the law's sampler draws them in; a
    draw the family refuses, or one that is not finite, keeps the model law (``_NotSampled``)."""
    law = _scoring_rows(
        scored, dataset.X, split.y, sample_weight=dataset.sample_weight, offsets=dataset.offset
    )
    assert np.array_equal(law.positions, split.rows.positions), "redraws read other rows"
    draw = _counted(source, _law_sampler(scored.family, split.rows, each_occurrence=True))

    def sampler(rng: np.random.Generator) -> Iterator[NDArray[np.float64]]:
        try:
            outcome = draw(rng)
            for piece in outcome if isinstance(outcome, Iterator) else (outcome,):
                if not np.all(np.isfinite(piece)):
                    raise _NotSampled(_UNSIMULATED_ROWS)
                yield piece
        except UnrepresentableLawError:
            raise _NotSampled(_UNSIMULATED_ROWS) from None

    return sampler


def _luck_line(
    scored: Any, dataset: EvaluationDataset, split: _Split, source: ReplicateSource
) -> tuple[ThresholdScores, dict[str, Any]]:
    """The decomposed scores, their luck line from ``source``'s redraws on held-out rows and
    from the model's law otherwise, and the level fields that say which."""
    note = source.note
    if source.kind == "holdout_predictive":
        try:
            sampler = _sampler(scored, dataset, split, source)
            scores = _decomposed(scored, dataset, split.y, MEAN_OUTCOME_SEED, sampler)
            return scores, source.fields()
        except _NotSampled as unsampled:
            note = unsampled.note
    known = {"level_source": "known", "n_draws": 0, "level_note": _LUCK_NOTES.get(note, note)}
    return _decomposed(scored, dataset, split.y, CHECK_SEED, None), known


def _threshold_mark(scored: Any) -> float | None:
    """The value both threshold views mark on their axis: a splice's threshold, where its body
    and its tail join; ``None`` for any other model."""
    return float(scored.family.threshold) if _spliced(scored) else None


def calibration_body(
    model: Any, fit: Any, dataset: EvaluationDataset, *, scored: Any = None
) -> dict[str, Any]:
    """``check_threshold_calibration``: ``model``'s Brier score of "value at most z" on
    ``dataset`` at ``THRESHOLD_POINTS`` thresholds, split into MCB, DSC and UNC, with MCB(z)
    against its luck line. ``outside``, the flag, counts the thresholds above that line, and
    ``above_luck`` says where they lie (:func:`_above_luck`). For counts, ``largest_count`` is the
    most events a row of the split has, which the bars reach at least.

    ``model`` is a SuperLSS or the editor's view of one; ``scored``, its fitted model as a caller
    captured it (``model``'s own when omitted), is the model read; ``fit`` is the fit whose
    posterior a held-out luck line draws (``scored`` when ``None``).
    """
    report = "check_threshold_calibration"
    return _guarded(report, dataset, lambda: _calibration(report, model, fit, dataset, scored))


def _calibration(
    report: str, model: Any, fit: Any, dataset: EvaluationDataset, scored: Any
) -> dict[str, Any]:
    scored = _scored(model) if scored is None else scored
    reason = _refusal(report, model, scored, dataset)
    if reason is not None:
        raise CheckUnavailable(reason)
    split = _read(report, scored, dataset)
    posterior = scored if fit is None else fit
    source = _source(scored, posterior, dataset, split, count=THRESHOLD_REDRAWS)
    scores, fields = _luck_line(scored, dataset, split, source)
    kind = response_kind(scored.family, split.rows.prior_law)
    body = {
        **fields,
        "scores": _scores_json(scores),
        "above_luck": _above_luck(scores, split.rows, counts=scores.lattice or kind == "count"),
        "largest_count": int(np.max(split.rows.response)) if scores.lattice else None,
        "kind": kind,
        "threshold_mark": _threshold_mark(scored),
        "unit_label": "per row",
        "notes": _notes(report, scores),
    }
    return _answered(body, outside=int(scores.totals["a"]["outside"] or 0), cells=len(scores.z))


def _above_luck(scores: ThresholdScores, rows: Any, *, counts: bool) -> dict[str, Any] | None:
    """Where MCB is above its luck line, as the card reads it: the lowest and highest such
    threshold, the stretches of neighbouring thresholds they make, and the share of the rows,
    each counted as many times as its frequency weight, whose outcome lies from the lowest to the
    highest, gaps between stretches included. For ``counts`` a threshold ``z`` asks "at most
    floor(z) events", so the range starts at floor of the lowest, as the card writes it.
    ``None`` where no threshold is above the line. A threshold is above where both its MCB and
    its luck line are finite and MCB is the larger, as the chart draws it."""
    if scores.mcb_a is None or scores.luck_a is None:
        return None
    mcb = np.asarray(scores.mcb_a, dtype=np.float64)
    luck = np.asarray(scores.luck_a, dtype=np.float64)
    where = np.flatnonzero(np.isfinite(mcb) & np.isfinite(luck) & (mcb > luck))
    if where.size == 0:
        return None
    z = np.asarray(scores.z, dtype=np.float64)
    low, high = float(z[where[0]]), float(z[where[-1]])
    y = np.asarray(rows.response, dtype=np.float64)
    mass = rows.weights if rows.semantics != "prior" else np.ones(y.size)
    mass = np.asarray(mass, dtype=np.float64)
    inside = (y >= (np.floor(low) if counts else low)) & (y <= high)
    return {
        "low": low,
        "high": high,
        "stretches": int(1 + np.count_nonzero(np.diff(where) > 1)),
        "share": float(mass[inside].sum() / mass.sum()),
    }


# --------------------------------------------------------------------------- #
# Edit against fit, By threshold
# --------------------------------------------------------------------------- #


def compare_threshold_body(
    edited: Any,
    fitted_model: Any,
    dataset: EvaluationDataset,
    by: str | None,
    *,
    scored: Any = None,
) -> dict[str, Any]:
    """``check_compare_threshold``: ``edited`` (``a``) against ``fitted_model`` (``b``) on
    ``dataset``'s rows at ``THRESHOLD_POINTS`` thresholds, each one's Brier curve and their
    difference with its whole-graph band; ``overall`` is the CRPS per row, edit minus fit (below
    zero these rows prefer the edit), and with ``by`` the same per group of that column. For
    counts, ``largest_count`` is the most events a row of the split has, which the bars reach
    at least.

    ``scored`` is ``edited``'s fitted model as a caller captured it (``edited``'s own when
    omitted); one that is ``fitted_model`` itself has no edit, and the body says so, as it does
    for an edit that moves no prediction on these rows.
    """
    report = "check_compare_threshold"
    return _guarded(
        report, dataset, lambda: _compare(report, edited, fitted_model, dataset, by, scored)
    )


def _compare(
    report: str,
    edited: Any,
    fitted_model: Any,
    dataset: EvaluationDataset,
    by: str | None,
    scored: Any,
) -> dict[str, Any]:
    scored = _scored(edited) if scored is None else scored
    reference = _scored(fitted_model)
    if scored is reference:
        raise CheckUnavailable(_NO_EDIT)
    reason = _refusal(report, edited, scored, dataset)
    if reason is not None:
        raise CheckUnavailable(reason)
    split = _read(report, scored, dataset)
    if np.array_equal(split.estimate, _read(report, reference, dataset).estimate):
        raise CheckUnavailable(_NO_MOVE.format(split=dataset.label))
    asked = {"sample_weight": dataset.sample_weight, "offsets": dataset.offset}
    scores = crps_by_threshold(
        scored,
        dataset.X,
        split.y,
        b=reference,
        n_points=THRESHOLD_POINTS,
        alpha=CHECK_ALPHA,
        seed=CHECK_SEED,
        **asked,
    )
    # "Split the gap by"'s groups of the rows and the forecast whose weights they read.
    grouped = None
    if by is not None:
        forecast = Forecast.from_model(_library_model(scored), dataset.X, split.y, **asked)
        grouped = (_groups(dataset, by, forecast), forecast)
    comparison = compare(
        _library_model(scored),
        _library_model(reference),
        dataset.X,
        split.y,
        which="crps",
        by=None if grouped is None else grouped[0].codes,
        alpha=CHECK_ALPHA,
        seed=CHECK_SEED,
        **asked,
    )
    segments = None
    if grouped is not None:
        groups, forecast = grouped
        segments = {
            "column": by,
            "kind": groups.kind,
            "segments": _segments(groups, comparison.by_segment, forecast),
        }
    body = {
        "fitted_rows": dataset.name == _FIT_ROWS,
        "scores": _scores_json(scores),
        "overall": comparison.to_json()["overall"],
        "by": segments,
        "largest_count": int(np.max(split.rows.response)) if scores.lattice else None,
        "kind": response_kind(scored.family, split.rows.prior_law),
        "threshold_mark": _threshold_mark(scored),
        "unit_label": "per row",
        "notes": _notes(report, scores),
    }
    return _answered(body, outside=0, cells=len(scores.z))


def report_body(
    report: str,
    model: Any,
    dataset: EvaluationDataset,
    graph_inputs: Sequence[str],
    *,
    scored: Any = None,
    fit: Any = None,
    against: Any = None,
) -> dict[str, Any]:
    """The body of one of ``THRESHOLD_REPORTS``, as ``checks.check_body`` asks it: the By
    threshold mode reads Edit against fit's column (or none) and compares ``model`` with
    ``against``, the fitted model (no edit when ``None``)."""
    if report == "check_threshold_calibration":
        return calibration_body(model, fit, dataset, scored=scored)
    if against is None:
        return _unavailable(_NO_EDIT)
    by = graph_inputs[0] if graph_inputs else None
    return compare_threshold_body(model, against, dataset, by, scored=scored)


__all__ = [
    "THRESHOLD_POINTS",
    "THRESHOLD_REDRAWS",
    "THRESHOLD_REPORTS",
    "calibration_body",
    "compare_threshold_body",
    "report_body",
    "threshold_mode",
]
