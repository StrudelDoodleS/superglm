"""An ordered term's curve beside its levels fitted free.

The model is fitted again with the term's levels each free, a plain
categorical with the same groups and reference, and every other term as it
is declared: the comparison practice draws between a smoothed or simplified
factor and the factor fitted unconstrained, estimates with their standard
errors beside the curve (Anderson et al., *A Practitioner's Guide to
Generalized Linear Models*, CAS 2007, sections 2.16, 2.27-2.33 and 2.103).
A selection penalty, if the model has one, is lifted from this term only, so
its levels are not shrunk and the other terms are penalised as before.

A level is flagged where the curve lies outside its interval. The curve has
already moved toward each level's own data, so the gap between them is the
smoother's residual at that level, the statistic of the mean-shift outlier
test (She and Owen, "Outlier detection using nonconvex penalized regression",
JASA 2011). Both fits are linear in the response to first order, so the gap
is too, and its variance comes from both linearisations on the same rows,
taken under the free fit, which holds whether or not the level lies on the
curve: the cross-model covariance of seemingly unrelated estimation (Weesie,
Stata Technical Bulletin 52, sg121, 1999), with the family's variance in place
of the empirical one. The free estimate's variance less the curve's is the
special case of an efficient curve (Hausman, Econometrica 46(6), 1978), which
a penalised curve fitted with its own working weights is not. The interval is
drawn round the free estimate with the gap's variance, so a flag and an
interval that misses the curve are the same thing, and it is widened for the
number of levels compared (Sidak), so a flag is rarely chance. Each level is
judged on its own: making one level special changes the curve, and with it
every other level's flag.

Both fits are centred on the levels' mean weighted by their prior weight
(their exposure), the same weights on both sides, so a level with little
weight moves no other level's gap or flag. Measured from the reference
instead, every gap would carry the curve's misfit at the reference itself.

What is drawn is the free fit as a categorical's output reads: each level's
effect against the reference, shown as the term's curve is (a relativity, the
reference at 1, or on a link with no factor the amount added, the reference at
0, where the chart is drawn from it), with its pointwise interval against the
reference. The flag is judged on
the centred gap above, so a level is marked whether or not its drawn interval
reaches the curve. Where the reference has no free value, the levels are
drawn by their centred gap from the curve instead, and a note says so. A level whose every response
is at the family's bound has no finite free value, and one whose rows another
term covers exactly has no free value of its own: both are left out and named.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.linalg.lapack
import scipy.spatial

from superglm._family_link import pair_of
from superglm._frame import as_eager_frame
from superglm._roundoff import UNIT_ROUNDOFF
from superglm.diagnostics.separation import _separated_flags, response_boundaries
from superglm.distributions import clip_mu
from superglm.editor.collapse import _require_not_interaction_parent
from superglm.editor.display import DisplayTransform, display_for
from superglm.editor.errors import EditorClientError, EditorTypeError, EditorValueError
from superglm.editor.lss.view import is_lss
from superglm.editor.refit import fit_refit_model
from superglm.editor.staging import _term_rows
from superglm.editor.terms import resolve_refit_method
from superglm.features.categorical import Categorical, _grouping_labels
from superglm.features.grouping import LevelGrouping, read_at
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.rebuild import clone_with_replaced_features, special_labels
from superglm.inference.covariance import covariance_selected_block
from superglm.model.explain_ops import _shape_repaired
from superglm.model.fit_state import without_rows
from superglm.model.free_levels import intentional_free_levels, lift_selection
from superglm.model.state_ops import (
    _grouped_active_state,
    _legacy_active_state,
    _rank_centered_data_gram,
    coefficient_solve_inverse,
)
from superglm.solvers.irls_direct import _binding_rank, _binding_rows
from superglm.solvers.mode_score import linear_predictor
from superglm.solvers.working_rows import (
    coefficient_working_rows,
    fisher_working_weights,
)

# The chance, across all the levels of one term, that no level's interval
# misses the curve when every level lies on it.
CONFIDENCE = 0.95
# Past this leverage the curve all but passes through the level: what is
# left of the gap is the two fits' own tolerance, not data, so it is judged
# on the free estimate's variance instead.
_MAX_LEVERAGE = 0.99
_NOT_ORDERED = (
    "Compare with free levels is for ordered terms: every level of {term!r} is free already."
)
_NOT_FITTED = "The free levels of {term!r} could not be estimated, so there is nothing to compare."
_UNDETERMINED = (
    "No free value is drawn for {levels}: the model's other terms cover the same rows, "
    "so the data cannot separate {whose} value from theirs."
)
_ALONE = (
    "No free value is drawn for {levels}: comparing {whose} value with the other levels rests "
    "on a single cluster (or one stretch of overlapping labels), so nothing says how far off "
    "it may be."
)
_NO_PAIR = (
    "No free value is drawn: every comparison of two levels rests on a single cluster (or one "
    "stretch of overlapping labels), so nothing says how far off any difference may be."
)
_ONE_LEVEL = (
    "Comparing {term!r} with free levels needs rows of positive weight in at least two of its "
    "levels, and the data the refit reads has them in {count}."
)
_SEPARATED = (
    "No free value is drawn for {levels}: every response on {whose} rows is {value}, so "
    "{whose} free value has no finite estimate."
)
_INDEPENDENT = (
    "Each interval allows for any correlation between the curve and the free estimate, "
    "without the curve's pull toward the level: "
)
_NO_DESIGN = _INDEPENDENT + ("the model keeps no fitted design to measure it. {0} to include it.")
_OTHER_ROWS = _INDEPENDENT + "the curve was fitted on other rows than the comparison reads."
_UNCHECKED = _INDEPENDENT + (
    "the model's saved record of its training rows was written by another release and "
    "cannot be checked against these rows. Refit the model to measure it."
)
_SIGNED = (
    _INDEPENDENT
    + "under this family and link, rows far from their fitted mean leave it unmeasured."
)
_UNMEASURED = _INDEPENDENT + "this fit cannot measure it."
_SHARED = (
    _INDEPENDENT
    + "rows of this model share noise (cluster=), which the comparison does not follow."
)
_SCOP = _INDEPENDENT + (
    "a shape-constrained P-spline in the model is fitted through a transformation the "
    "comparison does not follow."
)
_UNANCHORED = (
    "The reference {reference} has no free value, so the free levels are drawn by their gap "
    "from the curve, not as relativities to the reference."
)
_REMOVED = (
    "The model's penalty removes {term!r} from the free fit, so its levels are drawn flat and "
    "no level is judged."
)
_UNCONVERGED = (
    "The {fit} stopped before it converged, so no level is judged: raise the model's max_iter "
    "to compare."
)
_NO_DATA = (
    "Comparing with free levels refits the model, which needs its training data: open the "
    "editor with train_data, or from a model fitted with its data kept."
)


def free_level_comparison(session, name: str) -> dict[str, Any]:
    """Refit the in-force model with ``name``'s levels free and compare them with its curve.

    Returns the payload the chart draws: for each level on the curve, its
    free estimate and interval as relativities on the chart's own scale,
    placed by the gap between the two fits centred on the levels' weighted
    mean, and the levels whose interval misses the curve. Hand edits are not
    part of either: both are fits.
    """
    term = session._require_term(name)
    spec = session.model._specs[name]
    if not isinstance(spec, OrderedCategorical):
        raise EditorTypeError(_NOT_ORDERED.format(term=name))
    _require_not_interaction_parent(session.model, name, operation="compare with free levels")
    if is_lss(session.model):
        from superglm.editor.lss.free_levels import lss_free_level_comparison

        return lss_free_level_comparison(session, term, spec)
    alternate = session.model.free_levels_model_
    if holds_free_levels(alternate, None if alternate is None else alternate._specs.get(name)):
        return _fitted_glm_comparison(session.model, alternate, term, spec, name)
    try:
        X, y, sample_weight, offset = session._resolve_refit_data(None, None, None, None)
    except RuntimeError as exc:
        # No training data was given and the model kept none.
        raise EditorValueError(_NO_DATA) from exc
    if y is None:
        raise EditorValueError(_NO_DATA)
    X_rows = _term_rows(session, name, X, offset)
    column = as_eager_frame(X_rows).column_array(name)
    response = np.asarray(y, dtype=np.float64).ravel()
    weights = (
        np.ones(len(response))
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).ravel()
    )
    # The column read once: each row's text, as the categorical reads it.
    values = np.asarray(column, dtype=object).ravel()
    codes, texts = pd.factorize(_grouping_labels(values))
    first = np.unique(codes, return_index=True)[1]
    free, to_group = _free_categorical(spec, values[first], texts)
    supported = np.bincount(codes, weights=weights > 0.0, minlength=len(texts)) > 0.0
    held = {to_group[str(text)] for text in texts[supported]}
    if len(held) < 2:
        raise EditorValueError(_ONE_LEVEL.format(term=name, count=len(held)))
    # A ``fit`` at the source's smoothing holds each lambda policy's resolved value.
    held = resolve_refit_method(session.model, "auto") == "fit"
    free_model = clone_with_replaced_features(session.model, {name: free}, smoothing_resolved=held)
    shrunk = _lift_selection(free_model, session.model, name)
    # A level whose every response is at the family's bound is named below,
    # whatever the model's own rule for separated levels says.
    free_model._config = free_model._config.with_value(separation="ignore")
    # A comparison read for its curve and discarded: the fit in force stays the
    # model, so the comparison's own disclosures have no reader.
    free_model._discarded_fit = True
    try:
        with intentional_free_levels():
            fit_refit_model(
                session.model,
                free_model,
                method="auto",
                X=X,
                y=y,
                sample_weight=sample_weight,
                offset=offset,
            )
    except EditorClientError:
        raise
    except ValueError as exc:
        raise EditorValueError(_NOT_FITTED.format(term=name)) from exc
    # Each row's free level, and from it each level's exposure and whether
    # its every positive-weight response is at the family's bound.
    levels = [str(level) for level in free_model._specs[name]._levels]
    index = {level: i for i, level in enumerate(levels)}
    rows = np.array([index[to_group[str(text)]] for text in texts], dtype=np.intp)[codes]
    separated = {}
    for boundary in response_boundaries(free_model._distribution, free_model._link):
        flags, _occupied = _separated_flags(rows, len(levels), response, weights, boundary)
        if flags.any():
            separated[boundary] = [levels[i] for i in np.flatnonzero(flags)]
    # Both on the centred scale: a gap measured from the reference would
    # carry the curve's misfit at the reference into every level.
    exposure = np.bincount(rows, weights=weights, minlength=len(levels))
    gaps = _gaps(
        free_model,
        session.model,
        name,
        dict(zip(levels, exposure.tolist(), strict=True)),
        {label for labels in separated.values() for label in labels},
        X_rows,
    )
    # A fit that stopped before converging holds no estimates to judge by:
    # its diamonds are drawn, and no level is flagged.
    unconverged = [
        fit
        for fit, model in (("free fit", free_model), ("model in force", session.model))
        if not bool(getattr(model._solver_pirls_result(), "converged", True))
    ]
    reference = str(spec._base_level)
    relative = _from_reference(free_model, name, gaps.labels, reference)
    payload = _comparison(
        term,
        spec,
        gaps,
        relative,
        reference,
        reach=_reach(free_model, name, gaps.labels, reference),
        shrunk=shrunk,
        judge=not unconverged,
        display=display_for(session.model, name),
    )
    notes = [
        _SEPARATED.format(
            levels=", ".join(labels),
            whose="its" if len(labels) == 1 else "their",
            value="0" if boundary == "zero" else "1",
        )
        for boundary, labels in separated.items()
    ]
    if gaps.undetermined:
        whose = "its" if len(gaps.undetermined) == 1 else "their"
        notes.append(_UNDETERMINED.format(levels=", ".join(gaps.undetermined), whose=whose))
    if gaps.alone:
        notes.append(_alone_note(gaps.alone, gaps.labels))
    notes.extend(_UNCONVERGED.format(fit=fit) for fit in unconverged)
    if _term_covariance(free_model, name) is None:
        notes.append(_REMOVED.format(term=name))
    if gaps.note is not None:
        notes.append(gaps.note)
    if relative is None:
        notes.append(_UNANCHORED.format(reference=reference))
    payload["notice"] = " ".join(notes) or None
    return payload


def free_level_overlay(term, spec, estimates, reference, display, *, prefitted, joint, notes):
    """The chart's payload for a freed term's ``estimates``: a level or group to its log
    relativity to ``reference`` and interval ends. No level is judged against the curve."""
    grouping = spec._grouping
    specials = special_labels(spec)
    levels = [str(level) for level in term.levels]
    groups = (
        levels
        if grouping is None
        else [grouping.original_to_group.get(level, level) for level in levels]
    )
    reference_at = next((i for i, group in enumerate(groups) if group == reference), None)
    shift = 0.0 if reference_at is None else float(term.original_log_effect[reference_at])
    plotted, gaps, effects, lower, upper = [], [], [], [], []
    for level, group in zip(levels, groups, strict=True):
        if level in specials:
            continue
        if group not in estimates:
            gaps.append(level)
            continue
        value, lo, hi = estimates[group]
        plotted.append(level)
        effects.append(float(display.to_bounded_display(value + shift)))
        ends = sorted(float(display.to_bounded_display(end + shift)) for end in (lo, hi))
        lower.append(ends[0])
        upper.append(ends[1])
    return {
        "term": term.name,
        "levels": plotted,
        "y": effects,
        "lower": lower,
        "upper": upper,
        "flagged": [],
        "gaps": gaps,
        "confidence": CONFIDENCE,
        "shrunk": False,
        "prefitted": prefitted,
        "joint": joint,
        "notice": " ".join(notes) or None,
    }


def _fitted_glm_comparison(model, free, term, spec, name):
    """The comparison drawn from ``free``, the alternate fitted beside ``model``."""
    categorical = free._specs[name]
    pinned = {str(level) for level in categorical._pinned_levels}
    separated = {str(level) for level in categorical._separated_levels_at_fit}
    unavailable = pinned | separated
    labels = [str(level) for level in categorical._levels if str(level) not in unavailable]
    labels, undetermined, alone = _determined(free, name, labels)
    reference = str(categorical._base_level)
    notes = []
    if reference not in labels and labels:
        reference = labels[0]
    if labels and reference != str(spec._base_level):
        notes.append(f"The free estimates are shown against {reference}.")
    if undetermined:
        notes.append(f"Unidentified levels have no free estimate: {', '.join(undetermined)}.")
    if alone:
        notes.append(_alone_note(alone, labels))
    if separated:
        notes.append(f"Separated levels have no free estimate: {', '.join(sorted(separated))}.")
    if not free._solver_pirls_result().converged:
        notes.append("The free-level fit stopped before it converged.")
    relative = _from_reference(free, name, labels, reference)
    estimates = {}
    if relative is not None:
        values, variances = relative
        half = _reach(free, name, labels, reference) * np.sqrt(variances)
        estimates = dict(
            zip(labels, zip(values, values - half, values + half, strict=True), strict=True)
        )
    joint = (
        sum(
            isinstance(source, OrderedCategorical) and isinstance(free._specs.get(key), Categorical)
            for key, source in model._specs.items()
        )
        > 1
    )
    return free_level_overlay(
        term,
        spec,
        estimates,
        reference,
        display_for(model, name),
        prefitted=True,
        joint=joint,
        notes=notes,
    )


def holds_free_levels(alternate, spec) -> bool:
    """Whether a fit's ``alternate`` (``compare_free_levels``) frees the term it holds as ``spec``.

    Not one that ignores separation: it records no separated level to leave out.
    """
    return isinstance(spec, Categorical) and alternate._separation != "ignore"


@dataclass(frozen=True)
class _Gaps:
    """The compared levels' centred values on both fits, and the variances that judge them."""

    labels: list[str]
    share: np.ndarray
    free: np.ndarray
    curve: np.ndarray
    free_var: np.ndarray
    gap_var: np.ndarray
    undetermined: list[str]
    alone: list[str]
    note: str | None


def _gaps(free_model, model, name: str, prior: dict[str, float], separated: set[str], X) -> _Gaps:
    """Both fits' level values centred on one weighted mean of one set of levels, and each gap's variance.

    The set is the levels the free fit estimated, less those ``separated``
    (every response at the family's bound) and those the data cannot tell
    apart from other terms, which are returned apart. Each level weighs its
    ``prior`` weight in the centre, on both sides alike.
    """
    free_spec, spec = free_model._specs[name], model._specs[name]
    pinned = {str(level) for level in getattr(free_spec, "_pinned_levels", ())}
    estimated = {str(level) for level in free_spec._levels} - pinned - separated
    declared = {str(level): level for level in spec._ordered_levels}
    labels, undetermined, alone = _determined(
        free_model, name, [label for label in declared if label in estimated]
    )
    share = np.array([prior.get(label, 0.0) for label in labels], dtype=np.float64)
    share = share / share.sum() if share.sum() > 0.0 else share
    free_rows = _categorical_contrasts(free_model, name, labels, share)
    curve_rows = _ordered_contrasts(model, name, [declared[x] for x in labels], share)
    free_var = _contrast_variances(free_model, name, free_rows)
    gap_var, note = _gap_variances(free_model, free_rows, model, curve_rows, name, X)
    if gap_var is None:
        # Unmeasured, the gap's variance is bounded whatever the two fits'
        # correlation: var(b - f) <= (sd(b) + sd(f))^2. Fits on shared rows
        # need not correlate positively, so the sum of the two is no bound.
        curve_var = (
            np.zeros(len(labels))
            if curve_rows is None
            else _contrast_variances(model, name, curve_rows)
        )
        gap_var = (np.sqrt(free_var) + np.sqrt(curve_var)) ** 2
    free_values, curve_values = (_values(fitted, name, labels) for fitted in (free_model, model))
    return _Gaps(
        labels=labels,
        share=share,
        free=free_values - share @ free_values,
        curve=curve_values - share @ curve_values,
        free_var=free_var,
        gap_var=gap_var,
        undetermined=undetermined,
        alone=alone,
        note=note,
    )


def _determined(model, name: str, labels: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Split ``labels`` into the largest judged class, unestimable ones, and single-cluster ones.

    A level aliased with another term's columns has no estimable free value, and a mean over it
    would shift every gap. Estimable differences split into equivalence classes, since
    ``a - c = (a - b) + (b - c)``, and gaps are measured within the largest class. Under
    ``cluster=``, a level settled by one cluster (or run under ``horizon=``) forms its own class,
    because nothing says how far off its value may be.
    """
    rank, shared = getattr(model.result, "rank_info", None), getattr(model, "_shared_noise", None)
    if (rank is None and shared is None) or _term_covariance(model, name) is None:
        return labels, [], []

    def estimable(contrast: np.ndarray) -> bool:
        return rank is None or rank.is_estimable(contrast)

    def together(a: str, b: str) -> bool:
        contrast = _coordinate(model, name, a) - _coordinate(model, name, b)
        return estimable(contrast) and (shared is None or shared.judges(contrast))

    classes: list[list[str]] = []
    for label in labels:
        home = next((c for c in classes if together(label, c[0])), None)
        if home is None:
            classes.append([label])
        else:
            home.append(label)
    kept = max(classes, key=len, default=[])
    rest = [label for label in labels if label not in kept]
    against = {x: _coordinate(model, name, x) - _coordinate(model, name, kept[0]) for x in rest}
    alone = [label for label in rest if estimable(against[label])]
    if alone and len(kept) == 1:
        kept, alone = [], labels  # no two levels compare
    return kept, [label for label in rest if label not in alone], alone


def _coordinate(model, name: str, label: str) -> np.ndarray:
    """Return the slope contrast for level ``label`` of ``name`` (all zeros at the base level)."""
    start = min(group.start for group in model._groups if group.feature_name == name)
    contrast = np.zeros(len(model.result.beta))
    levels = [str(level) for level in model._specs[name]._non_base]
    if label in levels:
        contrast[start + levels.index(label)] = 1.0
    return contrast


def _alone_note(alone: list[str], drawn: list[str]) -> str:
    """Return the notice for levels withheld because one cluster settles how they compare."""
    if not drawn:
        return _NO_PAIR
    return _ALONE.format(levels=", ".join(alone), whose="its" if len(alone) == 1 else "their")


def _values(model, name: str, labels: list[str]) -> np.ndarray:
    """The native log-relativities of fitted levels ``labels``; a grouped fit may report members."""
    native = model.term_inference(name, with_se=False)
    reported = {
        str(level): float(value)
        for level, value in zip(native.levels, native.log_relativity, strict=True)
    }
    grouping = getattr(model._specs[name], "_grouping", None)

    def value(label: str) -> float:
        members = [] if grouping is None else grouping.group_to_originals.get(label, [])
        # Members first: a group may bear the name of another group's member.
        found = [reported[str(m)] for m in [*members, label] if str(m) in reported]
        return found[0] if found else 0.0

    return np.array([value(label) for label in labels], dtype=np.float64)


def _term_covariance(model, name: str):
    """The fit's covariance and active groups, or None when selection removed the term."""
    covariance, active = model._coef_covariance
    if not any(group.feature_name == name for group in active):
        return None
    return covariance, active


def _term_columns(active, name: str) -> np.ndarray:
    """The term's columns in the fit's active coordinates."""
    return np.concatenate([np.arange(g.start, g.end) for g in active if g.feature_name == name])


def _categorical_contrasts(model, name: str, labels: list[str], share: np.ndarray) -> np.ndarray:
    """Rows over a categorical's columns giving its levels ``labels``, centred on ``share``."""
    column = {str(level): j for j, level in enumerate(model._specs[name]._non_base)}
    rows = np.zeros((len(labels), len(column)))
    for i, label in enumerate(labels):
        if label in column:
            rows[i, column[label]] = 1.0
    return rows - share @ rows


def _ordered_contrasts(model, name: str, levels: list, share: np.ndarray) -> np.ndarray | None:
    """Rows over an ordered term's active columns giving its ``levels``, centred on ``share``.

    None where the curve is taken as fixed: the selection penalty removed the
    term, or the fit's covariance no longer describes it, as ``term_inference``
    decides (hand edits an export baked in, or a shape repair after the fit).
    """
    found = _term_covariance(model, name)
    if (
        found is None
        or getattr(model, "_editor_inference_stale", False)
        or _shape_repaired(model, name)
    ):
        return None
    active = {group.name for group in found[1] if group.feature_name == name}
    groups = [group for group in model._groups if group.feature_name == name]
    columns = np.concatenate(
        [np.arange(g.start, g.end) - groups[0].start for g in groups if g.name in active]
    )
    spec = model._specs[name]
    rows = np.asarray(spec.transform(read_at(spec, levels)), dtype=np.float64)[:, columns]
    return rows - share @ rows


def _contrast_variances(model, name: str, rows: np.ndarray) -> np.ndarray:
    """Each contrast's variance from the fit's covariance; zero when selection removed the term."""
    found = _term_covariance(model, name)
    if found is None:
        return np.zeros(len(rows))
    block = covariance_selected_block(found[0], _term_columns(found[1], name))
    return np.maximum(np.sum((rows @ block) * rows, axis=1), 0.0)


def _gap_variances(
    free_model, free_rows, model, curve_rows, name: str, X
) -> tuple[np.ndarray | None, str | None]:
    """Each gap's variance from both fits linearised on the same rows, or None and why not.

    To first order a fit's contrast moves with the response as ``s'y``, with
    ``s = (w / (V g')) u`` and ``u`` from :func:`_influence`, so the gap moves
    with ``s_free - s_curve``. Its variance under the free fit,
    ``var(y) = phi V / w``, is ``phi sum W (u_free - r u_curve)^2``, with ``W``
    the free fit's Fisher weight and ``r`` the ratio of the two fits' ``V g'``:
    the prior weights cancel, so no product leaves the float range that the
    fits themselves stay in. A curve taken as fixed (``curve_rows`` None), or
    one that fits exactly, contributes nothing. The sum runs row by row, so
    the two fits must have read the same rows, response, weights and offset,
    which their fit fingerprints decide, the curve's checked against ``X``,
    the frame the free fit read.
    """
    from superglm._weight_units import covariance_exponent, solver_dispersion

    free_solver = free_model.result
    phi = float(solver_dispersion(free_solver))
    if not phi > 0.0 or _term_covariance(free_model, name) is None:
        # No dispersion, or a selection penalty that cannot be lifted removed
        # the free term: there is no free variance to judge by.
        return np.zeros(len(free_rows)), None
    if getattr(model, "_shared_noise", None) is not None:
        return None, _SHARED
    if not float(solver_dispersion(model.result)) > 0.0:
        curve_rows = None
    if curve_rows is not None:
        fingerprints = [getattr(fit, "_fit_geometry_guard", None) for fit in (free_model, model)]
        if None in fingerprints:
            return None, _UNMEASURED
        # The free fit read ``X``; the curve's fingerprint, perhaps saved under
        # an earlier digest scheme, is checked against it.
        own_frame = X is getattr(model, "_fit_X_ref", None)
        same = fingerprints[1].records_same_fit(fingerprints[0], X, own_frame=own_frame)
        if not same:
            return None, _UNCHECKED if same is None else _OTHER_ROWS
    free_side = _influence(free_model, name)
    if isinstance(free_side, str):
        return None, free_side
    if free_side.width != free_rows.shape[1]:
        return None, _UNMEASURED
    curve_side, ratio = None, None
    if curve_rows is not None:
        found = _influence(model, name)
        if isinstance(found, str):
            return None, found
        if found.width != curve_rows.shape[1]:
            return None, _UNMEASURED
        # The curve's influence goes onto the free fit's rows by this ratio.
        curve_side, ratio = found, free_side.spread / found.spread
        exponent = getattr(model.result, "weight_exponent", 0) - getattr(
            free_solver, "weight_exponent", 0
        )
        if exponent:
            ratio = np.ldexp(ratio, exponent)
    informative = free_side.fisher > 0.0
    root = np.sqrt(free_side.fisher[informative])
    variances = np.empty(len(free_rows))
    for i, row in enumerate(free_rows):
        moved = free_side.influence(row)
        if curve_side is not None and ratio is not None and curve_rows is not None:
            moved = moved - ratio * curve_side.influence(curve_rows[i])
        variances[i] = phi * float(np.sum((root * moved[informative]) ** 2))
        if covariance_exponent(free_solver):
            with np.errstate(over="ignore"):
                variances[i] = np.ldexp(variances[i], covariance_exponent(free_solver))
        if not np.isfinite(variances[i]):
            return None, _UNMEASURED
    return variances, None


def _observed_curvature(model, mu, eta, prior, fisher) -> np.ndarray | None:
    """Each row's curvature of the fit's own objective at its optimum; ``fisher`` itself if equal.

    Gamma and Tweedie with a log link take the library's own observed
    kernels; every other pair :func:`_observed_rows`. None when the family or
    link does not give the derivatives.
    """
    distribution, link = model._distribution, model._link
    y = np.asarray(model._fit_y_ref, dtype=np.float64).ravel()
    if pair_of(distribution, link).observed_newton:
        return coefficient_working_rows(
            distribution=distribution,
            link=link,
            y=y,
            mu=mu,
            eta=eta,
            sample_weight=prior,
            prefer_observed=True,
        ).weights
    return _observed_rows(distribution, link, y, eta, fisher)


def _observed_rows(distribution, link, y, eta, fisher) -> np.ndarray | None:
    """The observed rows ``alpha W``, or ``fisher`` itself under a canonical link.

    ``alpha = 1 + (y - mu)(V'/V + g''/g')`` (Wood, JRSSB 73(1), 2011, section
    3), whatever rows the fit iterated on: the optimum is the same. With ``h``
    the inverse link, ``g''/g' = -h''/h'^2``. A row keeps Fisher's curvature,
    ``alpha = 1``, where the family's clip moved its mean, as the fit's own
    covariance takes it, since ``W`` there is formed at the clipped mean; and
    where its bracket is not resolved, where the rounding of its two terms and
    of the mean through ``V'/V`` reaches a quarter of the bracket. The mean
    carries a relative ``u``, which moves ``V'/V`` by about ``u |mean| (V'/V)^2``
    to first order. A canonical link's bracket vanishes, so none of its rows is
    resolved and Fisher's rows are the observed ones. None when the family or
    link does not give the derivatives.
    """
    second = getattr(link, "deriv2_inverse", None)
    variance_slope = getattr(distribution, "variance_derivative", None)
    if second is None or variance_slope is None:
        return None
    u = UNIT_ROUNDOFF
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        mean = np.asarray(link.inverse(eta), dtype=np.float64)
        first = np.asarray(link.deriv_inverse(eta), dtype=np.float64)
        spreading = np.asarray(variance_slope(mean), dtype=np.float64) / np.asarray(
            distribution.variance(mean), dtype=np.float64
        )
        bending = np.asarray(second(eta), dtype=np.float64) / first**2
        bracket = spreading - bending
        noise = u * (np.abs(mean) * spreading**2 + 8 * (np.abs(spreading) + np.abs(bending)))
        unclipped = clip_mu(mean, distribution) == mean
        resolved = unclipped & np.isfinite(bracket) & (4 * noise < np.abs(bracket))
    if not np.any(resolved):
        return fisher
    return fisher * (1.0 + (y - mean) * np.where(resolved, bracket, 0.0))


def _on_binding_face(model, active, apply, X, curvature, data_gram=None) -> Any:
    """``apply`` restricted to the face of the fit's binding shape constraints.

    A constraint ``A theta >= b`` that binds at the fit holds the solution on
    its face under any small change of the response, so the fit moves with
    ``F - F A'(A F A')^+ A F``, the restricted estimator's form, rather than
    ``F``; a curve held flat by its monotone constraint does not move at all.
    The rows held are the ones the fit held (``RankInfo.face_rows``), in their
    own units, as many as its face (``RankInfo.face``) holds, none where it held
    none; a post-fit repair keeps them (``state_ops.face_record_at``). A record
    without them, pickled before fits kept them (0.41 and earlier), has its
    rows read as the fit reads them (``irls_direct._binding_rows``), all of them,
    the QP's active set being unknown, over the active columns ``X`` at the
    ``curvature`` weights, whose centred Gram is ``data_gram`` when the caller
    has it. There a slack below ``_QP_FEASIBILITY_TOL`` of the fit's largest
    column contribution reads as held. None when the restriction cannot be
    formed to a relative accuracy of 1e-6.
    """
    full = {group.name: group for group in model._groups}
    record = model._solver_pirls_result().rank_info
    recorded = getattr(record, "face_rows", None)
    face = getattr(record, "face", None)
    width = X.p
    # The record's columns of the active terms; an inactive term's
    # coefficients are zero, so its rows drop.
    columns = np.concatenate(
        [np.arange(full[group.name].start, full[group.name].end) for group in active]
    )
    if recorded is not None:
        R = recorded[:, columns]
        R = R[np.any(R != 0.0, axis=1)]
    else:
        beta = np.asarray(model.result.beta, dtype=np.float64)
        theta = np.zeros(width)
        rows, bounds = [], []
        for group in active:
            source = full[group.name]
            theta[group.start : group.end] = beta[source.start : source.end]
            constraints = getattr(source, "constraints", None)
            if constraints is None or not constraints.n_constraints:
                continue
            embedded = np.zeros((constraints.n_constraints, width))
            embedded[:, group.start : group.end] = np.asarray(constraints.A, dtype=np.float64)
            rows.append(embedded)
            bounds.append(np.asarray(constraints.b, dtype=np.float64))
        if not rows:
            return apply
        gram = _rank_centered_data_gram(X, curvature) if data_gram is None else data_gram
        column_scale = np.sqrt(np.maximum(np.diag(gram), 0.0))
        R = _binding_rows(np.vstack(rows), np.concatenate(bounds), theta, column_scale)
    if not R.shape[0]:
        return apply
    if face is None:
        # The fit's rank rule (``irls_direct._binding_rank``) on the rows as
        # read, so it decides as the fit's face would.
        rank = _binding_rank(R)[2]
    else:
        # The fit's own face decides the rank. Constraints and selection act on
        # whole terms, so over the active columns the face still spans an
        # orthogonal projector's range (singular values 0 or 1).
        face = face[columns]
        rank = width - int(np.count_nonzero(np.linalg.svd(face, compute_uv=False) > 0.5))
        if not rank:
            return apply
        if R.shape[0] > rank:
            # Redundant rows are projected off the free subspace, so none holds
            # a direction the fit's rank cut freed. Independent rows are not:
            # the face's rounding can lose their small entries.
            R = R - (R @ face) @ face.T
    moves = np.column_stack([apply(row) for row in R])
    # Scaled to a unit diagonal, R F R' has within a factor of its size the
    # least condition any diagonal scaling gives it (van der Sluis 1969;
    # Higham 2002, Theorem 7.5): the guard below judges the restriction, not
    # the rows' units, and the scaled factors stay in range.
    scale = np.sqrt(np.einsum("ij,ji->i", R, moves))
    if not np.all(np.isfinite(scale) & (scale > 0.0)):
        return None
    R, moves = R / scale[:, None], moves / scale
    gram = R @ moves
    gram = 0.5 * (gram + gram.T)
    # That many rows, the most independent in the curvature metric first:
    # pivoted Cholesky of R F R' (LAPACK ``dpstrf``; Higham 2002, sec. 10.3),
    # on an exact unit diagonal so the first pivot does not turn on the
    # last bit of each scaled product.
    pivoting = gram.copy()
    np.fill_diagonal(pivoting, 1.0)
    pivots = scipy.linalg.lapack.dpstrf(pivoting)[1][:rank] - 1
    inverse = _restriction_inverse(gram[np.ix_(pivots, pivots)])
    if inverse is None:
        if face is None or len(R) <= rank:
            return None
        # Q-DEIM (Drmac and Gugercin, 2016): pivot the rows of an orthonormal
        # basis of the Gram's sampled column space. In a cluster of nearly
        # parallel rows this can select both extremes where Cholesky started
        # in the middle. QR only proposes indices. These rows were projected
        # off the saved face: selecting its codimension of them spans the
        # restriction if their own Gram passes the positive-definite guard.
        if not np.all(np.isfinite(gram)):
            return None
        basis = np.linalg.qr(gram[:, pivots])[0]
        _, order = scipy.linalg.qr(basis.T, mode="r", pivoting=True)
        pivots = order[:rank]
        inverse = _restriction_inverse(gram[np.ix_(pivots, pivots)])
        if inverse is None:
            return None
    R, moves = R[pivots], moves[:, pivots]

    def restricted(contrast: np.ndarray) -> np.ndarray:
        moved = apply(contrast)
        return moved - moves @ (inverse @ (R @ moved))

    return restricted


def _restriction_inverse(gram: np.ndarray) -> np.ndarray | None:
    """Invert equilibrated R F R' if its condition times unit roundoff is at most 1e-6."""
    values, vectors = np.linalg.eigh(gram)
    if not (
        np.all(np.isfinite(values))
        and values[0] > 0.0
        and values[-1] * UNIT_ROUNDOFF <= 1e-6 * values[0]
    ):
        return None
    return (vectors / values) @ vectors.T


@dataclass(frozen=True)
class _Influence:
    """A fit's first-order response to its data, for contrasts over one term's columns."""

    influence: Any
    width: int
    fisher: np.ndarray
    spread: np.ndarray


def _influence(model, name: str) -> _Influence | str:
    """``c -> X_c F c`` over the term's active columns, or the sentence saying why not.

    At the fitted optimum a contrast moves with the response as
    ``(w / (V g')) X_c F c`` (the implicit function theorem), conditional on
    the fitted smoothing parameters, as a REML fit's ``Vp`` is, with ``F`` the
    inverse of the penalised curvature of the fit's own objective, its
    observed curvature (:func:`_observed_curvature`), and the intercept
    profiled out, so the design is centred on the curvature weights' mean.
    Under a canonical link that is the expected curvature, and the fit's
    own covariance serves. Comes with the Fisher weights, which carry each
    row's variance, and ``V g'``. The sentence instead when the fit kept no
    design, its curvature cannot be formed or factored or is negative on some
    row (a Gaussian/log fit far below a row, say), or its design and curvature
    do not share coordinates. The fit has a positive dispersion.
    """
    if getattr(model, "_dm", None) is None:
        return _NO_DESIGN.format(without_rows(model)[1].capitalize())
    distribution, link = model._distribution, model._link
    solver = model._solver_pirls_result()
    if getattr(solver, "scop_inference", None) is not None:
        # A SCOP term's coefficients are an exponential map of the fitted ones,
        # so even a canonical fit moves with the full-Newton latent curvature,
        # which neither its covariance nor the rebuild here reads.
        return _SCOP
    prior = (
        np.ones(model._dm.n)
        if model._fit_weights is None
        else np.asarray(model._fit_weights, dtype=np.float64)
    )
    from superglm._family_link import working_mean
    from superglm._weight_units import solver_weights
    from superglm.solvers.irls_state import working_eta

    prior = solver_weights(prior, solver)
    eta = working_eta(
        distribution, link, linear_predictor(model._dm, solver, model._fit_offset), prior
    )
    mu = working_mean(distribution, link, eta)
    fisher = fisher_working_weights(
        distribution=distribution, link=link, mu=mu, eta=eta, sample_weight=prior
    )
    spread = np.asarray(distribution.variance(mu) * link.deriv(mu), dtype=np.float64)
    observed = _observed_curvature(model, mu, eta, prior, fisher)
    if observed is None:
        return _UNMEASURED
    if observed is not fisher:
        if np.any(observed < 0.0):
            return _SIGNED
        curvature = observed
        try:
            X, active, _inverse, _augmented, data_gram, inverse, _rank = _legacy_active_state(
                model, solver, curvature
            )
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return _UNMEASURED
        if not np.all(np.isfinite(inverse)):
            return _UNMEASURED

        def apply(contrast: np.ndarray) -> np.ndarray:
            return inverse @ contrast

        width = inverse.shape[0]
    else:
        curvature, data_gram = fisher, None
        inverse, active = coefficient_solve_inverse(model)
        inverse = getattr(inverse, "slopes", inverse)
        X, _active, _columns = _grouped_active_state(model, {group.name for group in active})
        if getattr(solver.rank_info, "face", None) is not None:
            # The response moves the fit along its binding rows' face, so the
            # influence takes the face fit's inverse (``RankInfo.augmented_inverse``);
            # the covariance holds no row (``RankInfo.covariance_inverse``).
            inverse = solver.rank_info.augmented_inverse()

        def apply(contrast: np.ndarray) -> np.ndarray:
            solved = inverse.solve(contrast) if hasattr(inverse, "solve") else inverse @ contrast
            return np.asarray(solved, dtype=np.float64)

        width = inverse.shape[0]
    if X.p != width:
        return _UNMEASURED
    # the face fit's inverse is already restricted (``RankInfo.augmented_inverse``)
    on_face = observed is fisher and getattr(solver.rank_info, "face", None) is not None
    move = apply if on_face else _on_binding_face(model, active, apply, X, curvature, data_gram)
    if move is None:
        return _UNMEASURED
    columns = _term_columns(active, name)
    # The weighted mean's sums, on weights rescaled by a power of two (exact),
    # stay in range whatever the prior weights' size.
    largest = float(np.max(np.abs(curvature), initial=0.0))
    unit = np.ldexp(curvature, -int(np.frexp(largest)[1])) if largest > 0.0 else curvature
    total = float(np.sum(unit))

    def influence(row: np.ndarray) -> np.ndarray:
        contrast = np.zeros(width)
        contrast[columns] = row
        moved = X.matvec(move(contrast))
        return moved - float(unit @ moved) / total

    return _Influence(influence=influence, width=len(columns), fisher=fisher, spread=spread)


def _free_categorical(spec: OrderedCategorical, raw, texts) -> tuple[Categorical, dict[str, str]]:
    """``spec``'s levels as a plain categorical: the same groups, the same reference.

    The ordered term reads its column through its declaration (a column of
    1.0, 2.0 against ``order=[1, 2]`` is levels 1 and 2), so the categorical
    groups the column's own texts under the term's levels and groups, and is
    named as the term names them. ``texts`` are the column's distinct texts as
    the categorical reads them, ``raw`` a value of each: 1 and 1.0 are one
    value to a hash but two texts to the column, and each needs its level. A
    reference the rows do not hold gives way to the first level they do; the
    comparison is centred, so the reference moves nothing. Comes with the
    map from each text to its level or group.
    """
    levels = [str(level) for level in spec._canonical(raw)]
    grouping = getattr(spec, "_grouping", None)
    to_group = {
        str(text): level if grouping is None else str(grouping.original_to_group.get(level, level))
        for text, level in zip(texts, levels, strict=True)
    }
    members: dict[str, list[str]] = {}
    for text, group in to_group.items():
        members.setdefault(group, []).append(text)
    present = [
        label for label in (str(level) for level in spec._ordered_levels) if label in members
    ]
    base = str(spec._base_level)
    free = Categorical(
        base=base if base in members or not present else present[0],
        grouping=LevelGrouping(
            original_to_group=to_group,
            group_to_originals=members,
            all_original_levels=list(to_group),
            grouped_levels=list(members),
        ),
    )
    # The reference is a level, whatever it is called ("first" included).
    free._base_is_level = True
    return free, to_group


def _lift_selection(free_model, model, name: str) -> bool:
    """Keep the selection penalty off ``name`` only; True where it cannot be lifted.

    A penalty that names its features names them again without ``name``; one
    that covers every feature names each of the others. A penalty object with
    no feature list cannot be restricted, and the levels are shrunk with it.
    """
    return lift_selection(free_model, model, (name,))


def _from_reference(
    free_model, name: str, labels: list[str], reference: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """Each of ``labels``' free log-relativity to ``reference`` and its variance; None without one."""
    if reference not in labels:
        return None
    share = np.array([float(label == reference) for label in labels])
    values = _values(free_model, name, labels)
    rows = _categorical_contrasts(free_model, name, labels, share)
    return values - values[labels.index(reference)], _contrast_variances(free_model, name, rows)


def _reach(free_model, name: str, labels: list[str], reference: str) -> np.ndarray:
    """Return the pointwise interval multiplier for each label relative to ``reference``.

    Uses the normal quantile, or Student's t under ``cluster=``. A difference from the base level
    uses its coefficient's degrees of freedom; any other uses the smaller of the two levels' mean
    degrees of freedom.
    """
    from scipy.stats import norm

    from superglm.inference._term_types import critical_value
    from superglm.model.separated_levels import own_columns

    shared = getattr(free_model, "_shared_noise", None)
    if shared is None or not labels:
        return np.full(len(labels), norm.ppf(0.5 + 0.5 * CONFIDENCE))
    if reference == str(free_model._specs[name]._base_level):
        own = own_columns(free_model._groups, name, free_model._specs[name])
        at = {str(level): shared.freedom(1 + column) for level, column in own.items()}
        df = np.array([at.get(label, np.inf) for label in labels])
        return np.asarray(critical_value(1.0 - CONFIDENCE, df))
    rows = np.array([_coordinate(free_model, name, label) for label in [*labels, reference]])
    group = next(g for g in free_model._groups if g.feature_name == name)
    df = shared.level_freedom(slice(1 + group.start, 1 + group.end), rows[:, group.sl])
    return np.asarray(critical_value(1.0 - CONFIDENCE, np.minimum(df[:-1], df[-1])))


def _comparison(
    term,
    spec: OrderedCategorical,
    gaps: _Gaps,
    relative: tuple[np.ndarray, np.ndarray] | None,
    reference: str,
    *,
    reach: np.ndarray,
    shrunk: bool,
    judge: bool = True,
    display: DisplayTransform,
) -> dict[str, Any]:
    """Each level's free relativity to the reference, flagged on its centred gap from the curve.

    ``relative`` is each compared level's free log-relativity to the
    ``reference`` and its variance: a level is drawn there, on the chart's
    scale, with its pointwise interval, the reference where the chart puts
    it, each shown as ``display`` shows the curve. Without it, a level is drawn its centred gap from the curve, with the
    free estimate's own interval. ``gaps`` in the payload are the levels on
    the curve with no free value, where the line joining the diamonds breaks.
    """
    levels = [str(level) for level in term.levels]
    specials = special_labels(spec)
    grouping = getattr(spec, "_grouping", None)
    shown = np.asarray(term.original_log_effect, dtype=np.float64)
    native = np.asarray(term.metadata.get("native_original_log_effect", shown), dtype=np.float64)
    at = {level: i for i, level in enumerate(levels)}
    compared = {label: i for i, label in enumerate(gaps.labels)}
    found = []
    # A level on the curve with no free value to compare: the line through
    # the diamonds breaks there.
    missing = []
    for level in levels:
        group = level if grouping is None else str(grouping.original_to_group.get(level, level))
        if level in specials:
            continue
        if group not in compared:
            missing.append(level)
            continue
        i = compared[group]
        gap = float(gaps.free[i] - gaps.curve[i])
        free_var, gap_var = float(gaps.free_var[i]), float(gaps.gap_var[i])
        if gap_var <= (1.0 - _MAX_LEVERAGE) * free_var:
            gap_var = free_var
        if relative is None:
            drawn, drawn_var = float(shown[at[level]]) + gap, free_var
        else:
            drawn, drawn_var = float(relative[0][i]), float(relative[1][i])
        found.append((level, group, gap, gap_var, free_var > 0.0, drawn, reach[i] ** 2 * drawn_var))
    # One comparison per group judged: a group's members share one free
    # estimate. A level with no free variance has nothing to judge. The cut
    # stands when an unconverged fit holds the flags back, so an interval
    # that misses the curve still means what it says.
    judged_groups = {group for _, group, _, _, judged, _, _ in found if judged}
    from scipy.stats import norm

    z = float(norm.ppf(0.5 + 0.5 * CONFIDENCE ** (1.0 / max(len(judged_groups), 1))))
    # Relativities go where the chart puts the reference: what its centring
    # adds there, which is nothing when the chart is drawn from the reference.
    first = next(
        (
            i
            for i, level in enumerate(levels)
            if (level if grouping is None else str(grouping.original_to_group.get(level, level)))
            == reference
        ),
        None,
    )
    shift = 0.0 if relative is None or first is None else float(shown[first] - native[first])
    rows = []
    for level, _group, gap, gap_var, judged, drawn, square in found:
        half = float(np.sqrt(square))
        rows.append(
            {
                "level": level,
                # A level with almost no weight has an interval past what
                # float64 holds; its ends stay finite, as the chart's own do.
                "y": float(display.to_bounded_display(drawn + shift)),
                "lower": float(display.to_bounded_display(drawn + shift - half)),
                "upper": float(display.to_bounded_display(drawn + shift + half)),
                # Judged on the centred gap from the fit in force: hand
                # edits move the drawn line, not this.
                "flagged": bool(judge and judged and abs(gap) > z * float(np.sqrt(gap_var))),
            }
        )
    return {
        "term": term.name,
        "levels": [row["level"] for row in rows],
        "y": [row["y"] for row in rows],
        "lower": [row["lower"] for row in rows],
        "upper": [row["upper"] for row in rows],
        "flagged": [row["level"] for row in rows if row["flagged"]],
        "gaps": missing,
        "confidence": CONFIDENCE,
        "z": z,
        "shrunk": shrunk,
    }
