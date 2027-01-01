"""Constructor, prediction, and core helpers for SuperGLM."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import logging
import math
from collections.abc import Hashable, Mapping, Sequence
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._family_link import clip_working_mu, pair_of, working_mean_band
from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._row_arrays import label_values
from superglm._warn import quiet_warnings, warn_caller
from superglm.distributions import Binomial, Distribution, mean_domain
from superglm.dm_builder import (
    add_interaction,
    auto_detect_features,
    build_design_matrix,
    knot_geometry_weight,
    rebuild_design_matrix_with_lambdas,
    validate_term_name_namespace,
)
from superglm.features._change_point_rows import check_combinations
from superglm.features._spline_config import refuse_rules_off_circle, warn_open_factor_smooths
from superglm.features.interaction import declared_group_names
from superglm.features.missing import check_numbers, has_level, naming_blanks, warn_blanks
from superglm.features.ordered_categorical import resolve_interaction_parent_of
from superglm.features.points import support, to_find
from superglm.group_matrix import DesignMatrix
from superglm.links import (
    Link,
    eta_domain_text,
    interior_eta,
    outside_eta_domain,
    stabilize_eta,
)
from superglm.model.fit_state import (
    configured_family,
    configured_lambda2,
    configured_link,
    configured_penalty,
    fitted_lambda2,
    fitted_penalty,
)
from superglm.model.input_validation import validate_prediction_offset, validate_x_columns
from superglm.offset_input import offset_frame
from superglm.penalties.base import (
    Penalty,
    penalty_has_targets,
    penalty_targets_group,
    validate_penalty_features,
)
from superglm.penalties.group_elastic_net import GroupElasticNet
from superglm.penalties.group_lasso import GroupLasso
from superglm.penalties.ridge import Ridge
from superglm.penalties.sparse_group_lasso import SparseGroupLasso
from superglm.solvers.clip_rows import (
    HeldRows,
    clip_may_hold,
    scored_held_rows,
    tail_complement,
    weighted_deviance_sum,
)
from superglm.solvers.dispersion import model_weight_semantics, validate_weight_semantics
from superglm.solvers.pirls import PIRLSResult
from superglm.terms import (
    BoundInteraction,
    TermInput,
    check_column_label,
    check_column_texts,
    normalize_terms,
    typed_interaction,
)
from superglm.types import FeatureSpec, FitStats, GroupSlice

logger = logging.getLogger(__name__)

SelectionPenalty = float | Literal["auto"] | None

_SELECTION_PENALTY_ERROR = "selection_penalty must be None, 'auto', or a finite non-negative number"

_PENALTY_SHORTCUTS: dict[str, type[Any]] = {
    "group_lasso": GroupLasso,
    "group_elastic_net": GroupElasticNet,
    "sparse_group_lasso": SparseGroupLasso,
    "ridge": Ridge,
}


def _group_beta_indices(groups: list[GroupSlice], feature_name: object) -> NDArray[np.intp]:
    """Concatenate coefficient indices for one feature or interaction."""
    idx = [
        np.arange(g.start, g.end, dtype=np.intp) for g in groups if g.feature_name == feature_name
    ]
    if not idx:
        raise KeyError(f"No fitted groups found for feature {feature_name!r}")
    if len(idx) == 1:
        return idx[0]
    return np.concatenate(idx)


def _validate_group_feature_names(model, groups: list[GroupSlice]) -> None:
    """Reject incomplete design bookkeeping before any coefficient solve."""
    expected = (*model._feature_order, *model._interaction_order)
    missing = [name for name in expected if not any(group.feature_name == name for group in groups)]
    if missing:
        raise ValueError(f"No design-matrix groups were built for configured features: {missing}")


def _build_prediction_plan(model) -> dict[str, list[dict[str, Any]]]:
    """Compile reusable metadata for prediction scoring."""
    return {
        "features": [
            {
                "kind": "feature",
                "name": name,
                "spec": model._specs[name],
                "beta_idx": _group_beta_indices(model._groups, name),
            }
            for name in model._feature_order
        ],
        "interactions": [
            {
                "kind": "interaction",
                "name": name,
                "spec": model._interaction_specs[name],
                "parent_names": tuple(model._interaction_specs[name].parent_names),
                "parent_specs": tuple(
                    model._specs.get(p) for p in model._interaction_specs[name].parent_names
                ),
                "beta_idx": _group_beta_indices(model._groups, name),
            }
            for name in model._interaction_order
        ],
    }


def _score_feature(spec, values: NDArray, beta: NDArray) -> NDArray[np.floating]:
    """Score a main-effect contribution on new data."""
    if hasattr(spec, "score"):
        return np.asarray(spec.score(values, beta), dtype=np.float64).ravel()
    return np.asarray(spec.transform(values) @ beta, dtype=np.float64).ravel()


def _score_interaction(spec, left: NDArray, right: NDArray, beta: NDArray) -> NDArray[np.floating]:
    """Score an interaction contribution on new data."""
    if hasattr(spec, "score"):
        return np.asarray(spec.score(left, right, beta), dtype=np.float64).ravel()
    return np.asarray(spec.transform(left, right) @ beta, dtype=np.float64).ravel()


def _prediction_plan(model) -> dict[str, list[dict[str, Any]]]:
    """Return the cached prediction metadata, building it lazily."""
    plan = model._prediction_plan
    if plan is None:
        plan = _build_prediction_plan(model)
        model._prediction_plan = plan
    return plan


def freeze_prediction_plan(model) -> None:
    """Freeze the prediction metadata after fitting."""
    model._prediction_plan = _build_prediction_plan(model)


def _score_prediction_term_local_exact(
    term: dict[str, Any],
    X: EagerFrame,
    beta: NDArray,
) -> NDArray[np.floating]:
    """Score one canonical term from its term-local coefficient vector."""
    beta = np.asarray(beta, dtype=np.float64).ravel()
    expected_width = len(term["beta_idx"])
    if beta.shape != (expected_width,):
        raise ValueError(
            f"term {term['name']!r} requires {expected_width} coefficients, got {len(beta)}"
        )
    if term["kind"] == "feature":
        return _score_feature(term["spec"], X.column_array(term["name"]), beta)

    left_name, right_name = term["parent_names"]
    # A plan cached before parent specs were stashed has no "parent_specs" key;
    # ``None`` then resolves through the identity path.  Resolution is keyed on the
    # interaction too: a FactorSmooth reads its second parent as a grouping column
    # (see ``resolve_interaction_parent_of``).
    left_spec, right_spec = term.get("parent_specs", (None, None))
    ispec = term["spec"]
    _, left = resolve_interaction_parent_of(ispec, left_spec, X.column_array(left_name))
    _, right = resolve_interaction_parent_of(ispec, right_spec, X.column_array(right_name))
    return _score_interaction(ispec, left, right, beta)


def _score_prediction_term_exact(
    term: dict[str, Any],
    X: EagerFrame,
    beta_all: NDArray,
) -> NDArray[np.floating]:
    """Score one canonical term exactly on the requested rows."""
    return _score_prediction_term_local_exact(
        term,
        X,
        beta_all[term["beta_idx"]],
    )


def _held_level_shift(term: dict[str, Any], X: EagerFrame, score, interaction_specs) -> NDArray:
    """Per row, what a main term an ``sz`` term folds gains read as the reports split ``predict``.

    ``held_group_levels``: the term's held levels at its mean over the
    identified levels, the sz term unfolded (``report_features``); the two
    add to ``predict``.  ``score(labels)`` scores the term at those labels.
    Zero for a term no ``sz`` term folds.
    """
    from superglm.features.factor_smooth import group_term_level_values, held_group_levels

    column = X.column_array(term["name"])
    shift = np.zeros(len(column), dtype=np.float64)
    record = held_group_levels(term["name"], interaction_specs)
    if record is None:
        return shift
    held, identified = record
    labels = np.asarray(label_values(column, held), dtype=object)
    values = group_term_level_values(score, [*identified, *held])
    codes = pd.Index(list(held)).get_indexer(labels)
    rows = codes >= 0
    shift[rows] = float(np.mean(values[: len(identified)])) - values[len(identified) + codes[rows]]
    return shift


def report_features(
    features: dict[str, dict[str, Any]], interaction_specs
) -> dict[str, dict[str, Any]]:
    """The main terms an ``sz`` term still folds when the reports split ``predict`` (``_held_level_shift``)."""
    from superglm.features.factor_smooth import held_group_levels

    return {
        name: term
        for name, term in features.items()
        if held_group_levels(name, interaction_specs) is None
    }


def _score_unidentified_factor_smooth(
    term: dict[str, Any],
    X: EagerFrame,
    beta_all: NDArray,
    *,
    population: bool,
    features: dict[str, dict[str, Any]],
) -> tuple[NDArray[np.floating], tuple]:
    """An ``sz`` term with levels left out of its population, as predicted (``_score_identified``).

    ``features`` are the prediction plan's main-effect terms by name.  The term that
    folds its group's redundant main effect (an ``OrderedCategorical``) reads its
    value at each level as part of that level's line (``level_constants``).  Every
    path that predicts an ``sz`` term calls this, so none can score it without the
    fold.
    """
    left_name, right_name = term["parent_names"]
    left_spec, right_spec = term.get("parent_specs", (None, None))
    spec = term["spec"]
    _, left = resolve_interaction_parent_of(spec, left_spec, X.column_array(left_name))
    _, right = resolve_interaction_parent_of(spec, right_spec, X.column_array(right_name))
    beta = np.asarray(beta_all[term["beta_idx"]], dtype=np.float64)
    constants = None
    group_term = features.get(spec.group) if spec._folds_group_term else None
    if group_term is not None:
        from superglm.features.factor_smooth import group_term_level_values

        def score(labels):
            frame = as_eager_frame(pd.DataFrame({group_term["name"]: list(labels)}))
            return _score_prediction_term_exact(group_term, frame, beta_all)

        constants = group_term_level_values(score, spec._levels)
    return spec._score_identified(
        left, right, beta, population=population, level_constants=constants
    )


def prediction_centred_state(result) -> tuple[float, NDArray | None, float | None]:
    """The intercept, column centre and intercept remainder a public result's predictor starts from.

    ``(centred_intercept, state_center, centred_intercept_lo)`` when the
    result carries its fit's centred state (read into the public coordinates
    by ``runtime_canonicalize._public_centred_state``),
    the remainder ``None`` unless the fit published a compensated intercept
    (``mode_score.centred_intercept_remainder``), else the raw ``(intercept,
    None, None)``: a model saved before the state existed predicts as before.
    A revision of the coefficients carries the state with it
    (``fit_state.publish_revised_coefficients``).
    """
    alpha = getattr(result, "centred_intercept", None)
    centre = getattr(result, "state_center", None)
    if alpha is None or centre is None:
        return float(result.intercept), None, None
    alpha_lo = getattr(result, "centred_intercept_lo", None)
    return (
        float(alpha),
        np.asarray(centre, dtype=np.float64),
        None if alpha_lo is None else float(alpha_lo),
    )


def start_eta(n: int, intercept: float, intercept_lo: float | None) -> NDArray[np.float64]:
    """The accumulator a predictor's term contributions are added to.

    The intercept itself, or for a compensated pair its remainder: the terms
    and ``alpha_lo`` add at their own scale and ``finish_eta`` adds ``alpha``
    once, ``alpha + (sum_t score_t + alpha_lo)`` as ``linear_predictor``
    evaluates the fit.
    """
    return np.full(n, intercept if intercept_lo is None else intercept_lo, dtype=np.float64)


def finish_eta(eta: NDArray, intercept: float, intercept_lo: float | None) -> NDArray:
    """Close ``start_eta``'s accumulator: add a compensated pair's ``alpha`` last."""
    return eta if intercept_lo is None else intercept + eta


class EtaSum:
    """A public predictor's sum of its intercept and its term contributions.

    As fitted, ``start_eta`` and ``finish_eta``: ``alpha + (alpha_lo + sum_t
    score_t)``, bit for bit.  When a revision carried a centred column's change into
    the pair (``PIRLSResult.centred_sum_compensated``), ``alpha`` holds that column's
    ``c dbeta`` and can cancel against a row's ``(x - c) beta``; the sum is then
    compensated (``mode_score.CompensatedSum``) in row chunks, with ``alpha`` first,
    each centred column as its exact pieces (``_add_centred_term``) and ``alpha_lo``
    last.  A row the expansion cannot finish takes the plain predictor.

    ``add`` takes a term's rows or a callable giving them, and returns the handle
    ``finish(without=...)`` drops.
    """

    __slots__ = ("compensated", "intercept", "intercept_lo", "total")

    def __init__(
        self, n: int, intercept: float, intercept_lo: float | None, compensated: bool = False
    ) -> None:
        from superglm.solvers.mode_score import CompensatedSum

        self.intercept, self.intercept_lo = intercept, intercept_lo
        self.compensated = bool(compensated)
        self.total: NDArray | CompensatedSum = (
            CompensatedSum(float(intercept), float(intercept_lo or 0.0), n=n)
            if self.compensated
            else start_eta(n, intercept, intercept_lo)
        )

    def add(self, values):
        """Add a term's rows (or a callable giving them); the handle a drop removes."""
        if self.compensated:
            return self.total.add(values)
        values = values() if callable(values) else values
        self.total += values
        return values

    def __iadd__(self, values) -> EtaSum:
        self.add(values)
        return self

    def finish(self, without=(), consume: bool = False) -> NDArray:
        """The predictor, less the terms whose handles are ``without`` (a drop).

        ``consume`` lets a compensated sum write the predictor over its own
        running total, which ends the sum.
        """
        if not self.compensated:
            total = self.total
            for contribution in without:
                total = total - contribution
            return finish_eta(total, self.intercept, self.intercept_lo)
        if not without:
            return self.total.value(consume=consume)
        total = self.total.copy()
        for addend in without:
            total.subtract(addend)
        return total.value(consume=True)


def scores_centred(spec) -> bool:
    """Whether a term's spec scores its raw columns about a centre (``_score_centred``).

    Only a raw numeric column (and the product of two) can sit at an offset
    far above its spread; every other column type is bounded by its basis, so
    its centre is folded into the intercept instead and it is scored as it is.
    A linear numeric term with a fitted blank-row level has two columns and is
    scored directly too.
    """
    return callable(getattr(spec, "_score_centred", None)) and not has_level(spec)


def _centred_term_contribution(
    term: dict[str, Any],
    X: EagerFrame,
    beta_all: NDArray,
    centre: NDArray,
) -> NDArray[np.floating]:
    """``(B - 1 c') beta`` for a term whose fitted columns carry a centre.

    A raw numeric column is differenced before its product (``_score_centred``), as
    the fit's ``mode_score.centred_matvec`` formed it.  Any other term (which the
    published state never centres) is scored and its ``c' beta`` subtracted.
    """
    beta = np.asarray(beta_all[term["beta_idx"]], dtype=np.float64)
    spec = term["spec"]
    columns = _term_columns(term, X)
    if scores_centred(spec):
        return np.asarray(spec._score_centred(*columns, beta, centre), dtype=np.float64).ravel()
    scored = np.asarray(spec.score(*columns, beta), dtype=np.float64).ravel()
    return scored - math.fsum(centre * beta)


def _term_columns(term: dict[str, Any], X: EagerFrame) -> tuple[NDArray, ...]:
    """The raw columns a term is scored on: its own, or its two parents' as fitted."""
    if term["kind"] == "feature":
        return (X.column_array(term["name"]),)
    spec = term["spec"]
    left_name, right_name = term["parent_names"]
    left_spec, right_spec = term.get("parent_specs", (None, None))
    _, left = resolve_interaction_parent_of(spec, left_spec, X.column_array(left_name))
    _, right = resolve_interaction_parent_of(spec, right_spec, X.column_array(right_name))
    return (left, right)


def _add_centred_term(
    eta: EtaSum,
    term: dict[str, Any],
    X: EagerFrame,
    beta_all: NDArray,
    centre: NDArray,
):
    """Add ``(B - 1 c') beta`` to a compensated ``EtaSum``; the handle a drop removes.

    A column scored about its centre is added as
    ``mode_score.centred_column_expansion`` of its values: pieces exact to
    ``u^2`` and its fitted ``(x - c) beta`` bit for bit.  Any other term is its
    one contribution (``_centred_term_contribution``).  Either is recomputed
    from ``X`` if a row's fallback needs it.
    """
    spec = term["spec"]
    if not scores_centred(spec):
        return eta.add(lambda: _centred_term_contribution(term, X, beta_all, centre))
    beta = np.asarray(beta_all[term["beta_idx"]], dtype=np.float64).ravel()
    return eta.total.add_column(
        lambda: np.asarray(spec._centred_values(*_term_columns(term, X)), dtype=np.float64).ravel(),
        float(centre[0]),
        float(beta[0]),
    )


def check_random_effects(value: object) -> None:
    """Raise ``ValueError`` unless ``value`` is ``"conditional"`` or ``"population"``."""
    if value not in ("conditional", "population"):
        raise ValueError(f"random_effects must be 'conditional' or 'population', got {value!r}")


def _predict_eta(
    model,
    X,
    offset: NDArray | None,
    *,
    random_effects: str,
    stabilize: bool = True,
    fitted: bool = False,
    warn: bool = True,
) -> NDArray[np.floating]:
    """Predict the raw or stabilized linear predictor on canonical blocks.

    ``fitted`` scores every term at the fit's own coefficients (screening's working
    score, random-effect reporting, discretization deltas); ``predict`` instead
    treats ``sz`` levels the data identify only in part
    (``FactorSmooth._identified_blocks``) and warns of them unless ``warn`` is false.
    """
    check_random_effects(random_effects)

    frame = as_eager_frame(offset_frame(model, X, offset))
    plan = _prediction_plan(model)
    required_columns = tuple(
        dict.fromkeys(
            [term["name"] for term in plan["features"]]
            + [parent for term in plan["interactions"] for parent in term["parent_names"]]
        )
    )
    frame.require_columns(required_columns)
    terms = {term["name"]: term["spec"] for term in plan["features"]}
    designs = [(terms, [term["spec"] for term in plan["interactions"]])]
    with naming_blanks(frame, designs):
        validate_x_columns(frame, required_columns, terms)
        check_numbers(frame, designs)
        offset = validate_prediction_offset(offset, len(frame), frame=frame)
        eta = _scored_eta(model, frame, plan, offset, random_effects, fitted, warn)
    if warn:
        warn_blanks(frame, designs)
    return stabilize_eta(eta, model._link) if stabilize else eta


def _scored_eta(
    model,
    frame: EagerFrame,
    plan: dict[str, list[dict[str, Any]]],
    offset: NDArray | None,
    random_effects: str,
    fitted: bool,
    warn: bool,
) -> NDArray[np.floating]:
    """Evaluate the raw linear predictor on a validated frame by summing the plan's terms."""
    from superglm.features.factor_smooth import SZ_POPULATION_PREDICTION, FactorSmooth
    from superglm.features.random_effect import RandomEffect

    beta_all = model.result.beta
    # Use the fit's centred predictor when it carries one: a dense column's
    # offset would otherwise cancel between X beta and the raw intercept and
    # reintroduce the rounding the fit avoided.
    intercept, centre, intercept_lo = prediction_centred_state(model.result)
    eta = EtaSum(
        len(frame),
        intercept,
        intercept_lo,
        compensated=centre is not None
        and bool(getattr(model.result, "centred_sum_compensated", False)),
    )

    def score(term: dict[str, Any]) -> None:
        if centre is not None:
            block = centre[term["beta_idx"]]
            if np.any(block != 0.0):
                if eta.compensated:
                    _add_centred_term(eta, term, frame, beta_all, block)
                else:
                    eta.add(_centred_term_contribution(term, frame, beta_all, block))
                return
        # A callable, so a compensated sum need not hold the term's rows.
        eta.add(lambda: _score_prediction_term_exact(term, frame, beta_all))

    separated_levels: list[tuple[str, str]] = []
    beyond: list[str] = []
    for term in plan["features"]:
        if random_effects == "population" and isinstance(term["spec"], RandomEffect):
            term["spec"].validate_prediction_values(frame.column_array(term["name"]))
            continue
        score(term)
        held = getattr(term["spec"], "_separated_levels_at_fit", ())
        if held and not fitted and warn:
            from superglm.model.separated_levels import predicted_beyond, predicted_separated_levels

            told = term["name"], term["spec"], frame.column_array(term["name"])
            if named := predicted_separated_levels(*told):
                separated_levels.append(named)
            if past := predicted_beyond(*told):
                beyond.append(past)
        elif not fitted and warn and getattr(term["spec"], "_separated_sets_at_fit", ()):
            from superglm.model.separated_levels import predicted_ranges

            told = term["name"], term["spec"], frame.column_array(term["name"])
            met = predicted_ranges(model._groups, *told)
            separated_levels += [("ranges", f"{term['name']!r} {label}") for label in met]
    if not fitted:
        from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded

        _ensure_factor_smooth_levels_recorded(model)
    unidentified: list[str] = []
    features = {feature["name"]: feature for feature in plan["features"]}
    for term in plan["interactions"]:
        spec = term["spec"]
        if not fitted and isinstance(spec, FactorSmooth) and spec._has_population_offset:
            contribution, named = _score_unidentified_factor_smooth(
                term,
                frame,
                beta_all,
                population=random_effects == "population",
                features=features,
            )
            eta += contribution
            if named:
                unidentified.append(f"term {term['name']!r} levels {', '.join(map(str, named))}")
            continue
        if random_effects == "population" and isinstance(spec, FactorSmooth):
            left_name, right_name = term["parent_names"]
            spec.validate_population_prediction_values(
                frame.column_array(left_name),
                frame.column_array(right_name),
            )
            continue
        score(term)
        held_cells = getattr(spec, "_separated_cells_at_fit", ())
        if held_cells and not fitted and warn:
            from superglm.model.separated_levels import predicted_cells

            met_cells = predicted_cells(model, term["name"], frame)
            named = [cell for cell in held_cells if tuple(cell) in met_cells]
            if named:
                cells = ", ".join(f"{first} x {second}" for first, second in named)
                separated_levels.append(("cells", f"{term['name']!r} cells {cells}"))
    if unidentified and warn:
        warn_caller(SZ_POPULATION_PREDICTION + "; ".join(unidentified) + ".")
    driven: list[str] = []
    if not fitted and warn:
        from superglm.features.driven_curves import predicted_on_driven

        read = {
            name: spec
            for name, spec in model._interaction_specs.items()
            if random_effects != "population" or not isinstance(spec, FactorSmooth)
        }
        driven = predicted_on_driven(model._specs, read, frame)
    # A prediction warning names the caller of ``predict``, however deep the call.
    if separated_levels or beyond or driven:
        from superglm.model.separated_levels import warn_separated_predictions

        warn_separated_predictions(separated_levels, beyond, driven, caps=True)

    total = eta.finish(consume=True)
    return total if offset is None else total + offset


def predict_eta_exact(
    model,
    X: EagerFrame | FrameLike,
    offset: NDArray | None = None,
    *,
    random_effects: str = "conditional",
    fitted: bool = False,
    warn: bool = True,
) -> NDArray[np.floating]:
    """Predict the stabilized linear predictor through the exact canonical contract.

    ``fitted`` and ``warn`` as ``_predict_eta``'s.
    """
    return _predict_eta(
        model,
        X,
        offset,
        random_effects=random_effects,
        fitted=fitted,
        warn=warn,
    )


def predict_eta_raw_exact(
    model,
    X: EagerFrame | FrameLike,
    offset: NDArray | None = None,
    *,
    random_effects: str = "conditional",
    warn: bool = True,
) -> NDArray[np.floating]:
    """Predict an unstabilized linear predictor through the exact design path.

    ``warn`` as ``_predict_eta``'s.  Under a link whose domain is bounded, a
    predictor that overflows, or is NaN as ``inf - inf``, has no mean, which
    its readers disclose by name: NumPy's floating-point warning would repeat
    it, or under ``-W error`` be raised in its place.
    """
    quiet = (
        np.errstate(over="ignore", invalid="ignore")
        if outside_eta_domain(model._link) is not None
        else contextlib.nullcontext()
    )
    with quiet:
        return _predict_eta(
            model,
            X,
            offset,
            random_effects=random_effects,
            stabilize=False,
            warn=warn,
        )


def _eta_to_mu(model, eta: NDArray[np.floating]) -> NDArray:
    """Map stabilized eta to the solver's working mean."""
    from superglm._family_link import working_mean

    return working_mean(model._distribution, model._link, eta)


def _no_mean_rows(model, eta: NDArray[np.floating]) -> NDArray[np.bool_]:
    """The rows whose raw linear predictor lies outside the link inverse's domain.

    The domain the link declares (``links.declared_eta_domain``): the inverse,
    inverse-squared and non-identity power links have a mean only on
    ``0 < eta < inf``, and ``NegativeBinomialLink`` only on ``-inf < eta < 0``,
    whatever the family (``links.outside_eta_domain``, given no family). The fit
    holds its positive-weight rows inside, but a new row can combine covariate
    values that cross, and ``stabilize_eta`` would clip it and report a clamped
    mean for it; a predictor that overflows (covariate values or offsets too
    large for float64) would also be clipped.
    """
    eta = np.asarray(eta, dtype=np.float64)
    outside_rows = outside_eta_domain(model._link)
    if outside_rows is None:
        return np.zeros(eta.shape, dtype=bool)
    return outside_rows(eta)


def response_mean(model, eta: NDArray[np.floating]) -> NDArray[np.float64]:
    """The mean the solver's rows hold at a raw linear predictor, which a score's sums read.

    NaN on the rows with no mean (``_no_mean_rows``); every other row is the
    stabilized, clipped inverse.  That is ``predict``'s value except on a
    binomial row the working clip holds (``predict_exact``), which a score
    reads from the likelihood (``held_score_rows``).  This is the one
    conversion for every reader that forms its own linear predictor.
    """
    return _response_mean_and_missing(model, eta)[0]


def _response_mean_and_missing(model, eta) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """``response_mean`` and the ``_no_mean_rows`` mask it was formed with."""
    missing = _no_mean_rows(model, eta)
    if not np.any(missing):
        return _eta_to_mu(model, stabilize_eta(eta, model._link)), missing
    # The rows with no mean are inverted at a stand-in inside the domain and then set to
    # NaN: at their clipped predictor a power near zero would overflow and warn.
    stand_in = interior_eta(model._link)
    mu = np.array(
        _eta_to_mu(model, stabilize_eta(np.where(missing, stand_in, eta), model._link)),
        dtype=np.float64,
        copy=True,
    )
    mu[missing] = np.nan
    return mu, missing


def unpriced_rows(model, mu: NDArray) -> NDArray[np.bool_]:
    """The rows of ``predict``'s means ``mu`` that have no mean (``_no_mean_rows``).

    Under a link whose domain is bounded these are ``mu``'s NaNs: ``predict``
    gives NaN to the rows outside the domain and a finite stabilized mean to
    every row inside it, unless a custom link that declares the domain has no
    value inside it either.  Under any other link there are none, and a NaN is a
    different fault, left to the reader as it always was; so too for a model
    with no ``_link`` (a SuperLSS reads each parameter's, ``outside_domain``).
    """
    mu = np.asarray(mu, dtype=np.float64)
    link = getattr(model, "_link", None)
    if link is None or outside_eta_domain(link) is None:
        return np.zeros(mu.shape, dtype=bool)
    return np.isnan(mu)


def _shown_positions(positions: NDArray[np.intp]) -> str:
    """The first few row positions, as a message names them."""
    return ", ".join(map(str, positions[:10])) + (", ..." if positions.size > 10 else "")


def _refit_advice(model) -> str:
    """The refit that removes a bounded domain, or nothing for a link without one."""
    if outside_eta_domain(model._link) is None:
        return ""
    link = "logit" if isinstance(model._distribution, Binomial) else "log"
    return f", or refit with a {link} link"


def _no_mean_warning(model, eta: NDArray[np.floating], missing: NDArray[np.bool_]) -> str:
    """``predict``'s warning for the rows ``missing`` marks, saying why each kind has no mean."""
    positions = np.flatnonzero(missing)
    link = type(model._link).__name__
    overflowed = int(np.count_nonzero(~np.isfinite(np.asarray(eta)[positions])))
    reasons = []
    if overflowed < positions.size:
        reasons.append(
            f"The link has a mean only at a linear predictor {eta_domain_text(model._link)}, and "
            "the model extrapolates outside that on these rows' combination of covariate values "
            "or offsets."
        )
    if overflowed:
        reasons.append(
            f"{'All' if overflowed == positions.size else overflowed} of them have a linear "
            "predictor that is not finite: their covariate values or offsets are too large "
            "for float64."
        )
    refit = _refit_advice(model)
    advice = (
        f"Check those rows' levels and values{refit}{', which has a mean everywhere' if refit else ''}."
        if overflowed < positions.size
        else "Check those rows' values."
    )
    return (
        f"{positions.size} of {missing.size} rows have no predicted mean under the {link}, "
        f"so predict returns NaN for them (row positions {_shown_positions(positions)}). "
        + " ".join(reasons)
        + f" {advice}"
    )


class CappedPredictionWarning(UserWarning):
    """A row's model mean lies outside the family's mean range, so its value is capped.

    Under a link whose inverse can leave the family's range a linear predictor
    can give a mean no data could have: above 1 or below 0 for a binomial's log
    or identity link, below 0 for a positive family's (Poisson, gamma, Tweedie,
    negative binomial) identity link. ``predict`` returns such a row at the
    nearest end of the band the fit holds means in (``clip_mu``) and
    ``metrics`` scores it there; each says so with this warning. A logit,
    probit or cloglog link cannot leave ``[0, 1]``, nor the log link ``[0, inf]``.
    """


def _at_band_end(model, mu: NDArray) -> NDArray[np.bool_]:
    """The rows of ``predict``'s means ``mu`` on an end of the band ``clip_mu`` holds means in.

    None under a family with no band, or a pair whose links cannot leave the
    range (a logit, probit or cloglog binomial): one comparison, no predictor.
    None for a scorer's stand-in model with no link either.
    """
    mu = np.asarray(mu, dtype=np.float64)
    link = getattr(model, "_link", None)
    if link is None:
        return np.zeros(mu.shape, dtype=bool)
    family = model._distribution
    band = working_mean_band(family, link)
    if band is None or pair_of(family, link).tail_rows:
        return np.zeros(mu.shape, dtype=bool)
    return (mu <= band[0]) | (mu >= band[1])


def _raw_mean(model, eta: NDArray[np.floating]) -> NDArray[np.float64]:
    """The link's inverse at the raw predictor ``eta``, read on a copy and without floating-point warnings.

    A custom inverse may write into its input, and the raw inverse may divide
    by zero (a row with no mean) or underflow (a far tail): the band, not
    NumPy, decides what such a row returns.
    """
    with np.errstate(all="ignore"):
        eta = np.array(eta, dtype=np.float64, copy=True)
        return np.asarray(model._link.inverse(eta), dtype=np.float64)


def outside_mean_range(
    model, eta: NDArray[np.floating], mu: NDArray[np.floating]
) -> NDArray[np.bool_]:
    """The rows ``predict`` returns at an end of the band because their model mean lies outside the family's range.

    ``mu`` is ``predict``'s means at the raw predictor ``eta``. A row is capped
    when its mean is on an end of the band (``clip_mu``) and the link's inverse
    at ``eta`` is outside the family's closed range. A mean on the range's
    edge, one the band holds because it rounds to the edge from inside, one a
    custom link's ``clip_eta`` moved inside the band, and a row with no mean
    (NaN) are not capped.
    """
    capped = _at_band_end(model, mu)
    if not np.any(capped):
        return capped
    eta_arr = np.asarray(eta, dtype=np.float64)
    outside_domain = outside_eta_domain(model._link)
    if outside_domain is not None:
        capped = capped & ~outside_domain(eta_arr)
        if not np.any(capped):
            return capped
    domain = mean_domain(model._distribution)
    lower = 0.0 if domain.positive else -np.inf
    out = np.zeros(capped.shape, dtype=bool)
    mean = _raw_mean(model, eta_arr[capped])
    out[capped] = (mean > domain.upper) | (mean < lower)
    return out


def _capped_mean_warning(
    model, eta: NDArray[np.floating], outside: NDArray[np.bool_], consequence: str
) -> CappedPredictionWarning:
    """The warning for the rows ``outside`` marks, saying ``consequence`` of capping them."""
    positions = np.flatnonzero(outside)
    means = _raw_mean(model, np.asarray(eta, dtype=np.float64)[positions])
    domain = mean_domain(model._distribution)
    lower = 0.0 if domain.positive else -np.inf
    low, high = clip_working_mu(np.array([lower, domain.upper]), model._distribution, model._link)
    span = (
        f"{means.max():.4g}"
        if means.min() == means.max()
        else f"from {means.min():.4g} to {means.max():.4g}"
    )
    bounded_link = (
        "a bounded link such as logit or cloglog" if domain.bounded_above else "the log link"
    )
    return CappedPredictionWarning(
        f"{positions.size} of {outside.size} rows have a model mean outside the "
        f"{type(model._distribution).__name__} family's range [{lower:g}, {domain.upper:g}] "
        f"under the {type(model._link).__name__} (row positions {_shown_positions(positions)}; "
        f"model means {span}), so {consequence} at the nearest end of the band "
        f"[{low:.7g}, {high:.7g}] the fit holds means in. The fitted predictor carries these rows' combination of "
        "covariate values or offsets past what the family allows. Check those rows' values, "
        f"or refit with {bounded_link}, which cannot leave the range."
    )


def disclose_capped_rows(
    model,
    X: EagerFrame | FrameLike,
    offset: NDArray | None,
    mu: NDArray,
    weights: NDArray | None,
    consequence: str = "metrics computes their deviance and likelihood",
) -> CappedPredictionWarning | None:
    """A score's warning for the rows of positive weight it reads at a capped mean, or ``None``.

    ``mu`` is ``predict``'s means on ``X``; a capped row sits on an end of the
    band, so a model with none there costs one comparison and forms no predictor.
    The warning is returned as well as given, for a cached score to repeat.
    """
    if not np.any(_at_band_end(model, mu)):
        return None
    eta = predict_eta_raw_exact(model, X, offset, warn=False)
    outside = outside_mean_range(model, eta, mu)
    if weights is not None:
        outside &= np.asarray(weights) != 0.0
    if not np.any(outside):
        return None
    warning = _capped_mean_warning(model, eta, outside, consequence)
    warn_caller(warning)
    return warning


class NoPredictedMeanError(ValueError):
    """A score was asked of weighted rows that have no predicted mean.

    ``predict`` gives such a row NaN: under the inverse, inverse-squared or a
    negative-power link, a row whose linear predictor is at or below zero, or
    overflows.  ``metrics``, the cross-validation scores, the statistical
    tests and the other readers that score rows raise this ``ValueError``
    instead of reading the row.  Give those rows weight zero, leave them
    out, or refit with a log link (logit for a binomial).

    ``positions`` are those rows' positions among ``n_rows`` (the message
    names the first ten), ``link`` names the link that has no mean for them,
    ``what`` the score refused and ``value`` what the rows lack: ``"mean"``, or
    a SuperLSS parameter's value (``"value of 'mean'"``).  The details survive a
    pickle round trip, as when the error crosses a process boundary from a fold.
    """

    def __init__(
        self,
        message: str,
        *,
        positions: NDArray[np.intp],
        n_rows: int,
        link: str,
        what: str = "",
        advice: str = "",
        value: str = "mean",
    ):
        super().__init__(message)
        self.positions = positions
        self.n_rows = n_rows
        self.link = link
        self.what = what
        self.advice = advice
        self.value = value

    def __reduce__(self):
        # ``BaseException`` rebuilds from ``args`` alone, the message.
        rebuild = functools.partial(
            type(self),
            positions=self.positions,
            n_rows=self.n_rows,
            link=self.link,
            what=self.what,
            advice=self.advice,
            value=self.value,
        )
        return rebuild, self.args, self.__dict__

    def in_frame(
        self, positions: NDArray[np.intp], n_rows: int, fold: int, n_held_out: int
    ) -> NoPredictedMeanError:
        """The refusal for fold ``fold``, naming its rows by their ``positions`` in the frame."""
        return self._restated(
            np.asarray(positions),
            n_rows,
            counted=f"fold {fold}'s {n_held_out} held-out rows",
            where=" in the frame",
        )

    def in_scorer(self, fold: int) -> NoPredictedMeanError:
        """The refusal for fold ``fold``, naming its rows among those its scorer read."""
        return self._restated(
            self.positions,
            self.n_rows,
            counted=f"the {self.n_rows} rows fold {fold}'s scorer read",
            where=" among them",
        )

    def _restated(
        self,
        positions: NDArray[np.intp],
        n_rows: int,
        *,
        counted: str | None = None,
        where: str = "",
        what: str | None = None,
    ) -> NoPredictedMeanError:
        """This refusal for its rows at ``positions`` among ``n_rows``, and for ``what``."""
        return _no_mean_error(
            np.asarray(positions),
            n_rows,
            self.link,
            self.what if what is None else what,
            self.advice,
            counted=counted,
            where=where,
            value=self.value,
        )


def _no_mean_error(
    positions: NDArray[np.intp],
    n_rows: int,
    link: str,
    what: str,
    advice: str,
    *,
    counted: str | None = None,
    where: str = "",
    value: str = "mean",
) -> NoPredictedMeanError:
    """``NoPredictedMeanError`` for ``positions`` among ``n_rows``, ``counted`` as the message counts them."""
    every = f"; the error's .positions holds all {positions.size}" if positions.size > 10 else ""
    return NoPredictedMeanError(
        f"{positions.size} of {counted or f'{n_rows} rows'} have no predicted {value} under the "
        f"{link} (row positions {_shown_positions(positions)}{where}{every}), so {what} cannot "
        f"be computed on them. Give those rows weight zero or leave them out{advice}.",
        positions=positions,
        n_rows=n_rows,
        link=link,
        what=what,
        advice=advice,
        value=value,
    )


def left_out_message(model, left_out: NDArray[np.bool_], what: str) -> str:
    """The warning for weighted rows with no predicted mean that ``what`` leaves out.

    A comparison reads every predictor it compares without them, so it stays on
    one footing.
    """
    positions = np.flatnonzero(left_out)
    return (
        f"{positions.size} of {left_out.size} rows of positive weight have no predicted mean "
        f"under the {type(model._link).__name__} (row positions {_shown_positions(positions)}), "
        f"so {what} leaves them out of every predictor it compares."
    )


def require_priced_rows(
    model, mu: NDArray, weights: NDArray | None, what: str, *, missing: NDArray | None = None
) -> None:
    """The one check for every reader that scores, tests or ranks rows of ``mu``.

    Raises ``NoPredictedMeanError`` naming the rows of positive weight that
    have no mean, with how to proceed; ``what`` names the score.  A row of
    weight zero adds nothing to it, so it may stay NaN.  ``weights=None``
    weighs every row.  The rows with no mean are ``unpriced_rows`` of ``mu``,
    or ``missing`` for a reader that formed the predictor itself
    (``_no_mean_rows``); any other NaN is left to the score.
    """
    mu = np.asarray(mu, dtype=np.float64)
    missing = unpriced_rows(model, mu) if missing is None else np.asarray(missing, dtype=bool)
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != mu.shape:
            raise ValueError(f"Predictions have length {mu.size}, expected {weights.size}.")
        missing = missing & (weights != 0.0)
    positions = np.flatnonzero(missing)
    if positions.size:
        raise _no_mean_error(
            positions, int(missing.size), type(model._link).__name__, what, _refit_advice(model)
        )


def priced_mean(model, eta: NDArray[np.floating], weights: NDArray | None, what: str) -> NDArray:
    """``response_mean`` of a raw linear predictor, refused where a weighted row has none.

    ``require_priced_rows`` with ``weights`` and ``what``, on the rows outside
    the link's domain (``_no_mean_rows``).
    """
    mu, missing = _response_mean_and_missing(model, eta)
    require_priced_rows(model, mu, weights, what, missing=missing)
    return mu


# Set while a reader that checks its rows itself calls ``model.predict``: predict's
# warning about rows with no mean would repeat the check, or under ``-W error`` be
# raised in place of its named error. A context variable, so one thread's reader
# does not silence another's ``predict``.
_NO_MEAN_WARNING_QUIET: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "superglm_no_mean_warning_quiet", default=False
)


@contextlib.contextmanager
def no_mean_warning_quiet():
    """Within the block, ``predict`` gives rows with no mean NaN without its warning."""
    token = _NO_MEAN_WARNING_QUIET.set(True)
    try:
        yield
    finally:
        _NO_MEAN_WARNING_QUIET.reset(token)


_CAPPED_WARNING_QUIET: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "superglm_capped_warning_quiet", default=False
)


@contextlib.contextmanager
def capped_warning_quiet():
    """Within the block, ``predict`` caps rows without ``CappedPredictionWarning``.

    For a score that weighs the rows itself: it names the capped rows of
    positive weight (``disclose_capped_rows``), not every row ``predict`` caps.
    """
    token = _CAPPED_WARNING_QUIET.set(True)
    try:
        yield
    finally:
        _CAPPED_WARNING_QUIET.reset(token)


def warn_no_value(
    rows: NDArray[np.bool_],
    parameters: str,
    *,
    what: str = "their predictions are NaN",
    predictor: str = "Their linear predictor",
) -> None:
    """A SuperLSS prediction's warning for ``rows``, which have no value of ``parameters``.

    ``parameters`` names each parameter, its link and where that link has a
    value; ``what`` says what the rows read and ``predictor`` which of their
    predictors leaves the domain. Silent where ``no_mean_warning_quiet`` is in
    force, as ``predict``'s warning is.
    """
    if _NO_MEAN_WARNING_QUIET.get():
        return
    positions = np.flatnonzero(rows)
    warn_caller(
        f"{positions.size} of {rows.size} rows have no predicted value of {parameters}, so "
        f"{what} (row positions {_shown_positions(positions)}). {predictor} lies outside that "
        "range or is not finite. Check those rows' levels, values and offsets, and any curve "
        "extrapolating past the training data; where the link has a limited domain, a log "
        "link removes that limit, though extreme predictors can still overflow or underflow."
    )


def warn_no_law(rows: NDArray[np.bool_], reason: str) -> None:
    """Emit a warning for ``SuperLSS`` prediction rows whose parameters define no distribution.

    ``reason`` is the family's explanation appended to the message. Silent when
    ``no_mean_warning_quiet`` is active or when ``rows`` marks no row.
    """
    positions = np.flatnonzero(rows)
    if _NO_MEAN_WARNING_QUIET.get() or not positions.size:
        return
    warn_caller(
        f"{positions.size} of {rows.size} rows have no predicted distribution, so they read NaN "
        f"(row positions {_shown_positions(positions)}). {reason}"
    )


def predict_priced(
    model, X: EagerFrame | FrameLike, offset: NDArray | None, weights=None, what: str | None = None
) -> NDArray:
    """``model.predict``'s means for a reader, without its warnings about rows with no mean or a capped one.

    With ``what`` the rows are checked (``require_priced_rows``): a weighted
    one raises the named error, and a zero-weight one is left out of the
    score; the capped rows of positive weight are named once
    (``disclose_capped_rows``).  Without it the reader handles them itself
    (``unpriced_rows``).
    ``predict``'s disclosures about partly identified levels stand; its test of
    rows the training data do not determine (``estimability_ops``) is
    ``predict``'s alone and is not run.
    """
    from superglm.model.estimability_ops import non_estimable_warning_quiet

    with no_mean_warning_quiet(), capped_warning_quiet(), non_estimable_warning_quiet():
        mu = model.predict(X, offset=offset)
    if what is not None:
        require_priced_rows(model, mu, weights, what)
        disclose_capped_rows(model, X, offset, mu, weights, f"they are scored for {what}")
    return mu


def held_score_rows(
    model, y, weights: NDArray | None, eta: NDArray, mu: NDArray
) -> HeldRows | None:
    """The rows of a score at the raw predictor ``eta`` that are read from the likelihood, or ``None``.

    ``mu`` is ``response_mean`` of ``eta``, which the score's sums read on every
    other row; the caller adds the held rows' own (``HeldRows.deviance_sum``).  The
    rule is the fit's own (``clip_rows.scored_held_rows``): a binomial row the
    working clip holds is read at its own predictor, as ``predict`` returns
    it.  A mean clear of the clip costs one comparison.
    """
    family, link = model._distribution, model._link
    if not clip_may_hold(family, link, mu):
        return None
    weights = np.ones(np.shape(mu)) if weights is None else weights
    return scored_held_rows(model.result, family, link, y, weights, eta)


def scored_deviance(model, y, weights: NDArray, eta: NDArray, mu: NDArray) -> float:
    """``sum w d(y, mu)`` on rows scored at the raw predictor ``eta``, with its ``held_score_rows``."""
    held = held_score_rows(model, y, weights, eta, mu)
    return weighted_deviance_sum(model._distribution, y, weights, mu, held)


def clipped_rows(
    model, X: EagerFrame | FrameLike, offset: NDArray | None, mu: NDArray
) -> tuple[NDArray, NDArray | None]:
    """``predict``'s means ``mu`` on the rows ``X`` as a score's sums read them, and their raw predictor.

    Past the working clip ``predict`` returns a probability no mean-based sum
    can hold (``1 - mu`` rounds to 0), so the sums read the clipped mean there
    (``response_mean``), formed with the predictor that says which rows are
    held.  With no mean past the clip, as for every model but a logit, probit
    or cloglog binomial with a row in a tail, ``mu`` itself and ``None``: one
    comparison, and the predictor is not formed.
    """
    link = getattr(model, "_link", None)  # a scorer's stand-in model may have none
    if link is None or not clip_may_hold(model._distribution, link, mu):
        return mu, None
    eta = np.asarray(predict_eta_raw_exact(model, X, offset, warn=False), dtype=np.float64)
    return response_mean(model, eta), eta


def score_rows(
    model,
    X: EagerFrame | FrameLike,
    offset: NDArray | None,
    y,
    weights: NDArray | None,
    mu: NDArray,
) -> tuple[NDArray, HeldRows | None]:
    """``clipped_rows`` of ``predict``'s means ``mu``, and the rows a score reads from the likelihood.

    The sums' mean and its ``held_score_rows``, whose own sums the caller adds;
    ``mu`` itself and ``None`` with no mean past the clip.
    """
    mu, eta = clipped_rows(model, X, offset, mu)
    return mu, None if eta is None else held_score_rows(model, y, weights, eta, mu)


def predict_exact(
    model,
    X: EagerFrame | FrameLike,
    offset: NDArray | None = None,
    *,
    random_effects: str = "conditional",
    warn: bool = True,
) -> NDArray:
    """Predict the response mean through the exact canonical contract.

    A row with no mean (``_no_mean_rows``, read on the raw linear predictor
    before the fit's stabilizer can move it) predicts NaN, with one warning
    unless ``warn`` is false; every other row is unchanged.  A binomial under
    the logit, probit or cloglog link returns the link's inverse at each row's
    own predictor: the band and the ``1e-7`` mean floor belong to the solver's
    iteration, and a row inside both is the same bit for bit.
    """
    eta = predict_eta_raw_exact(model, X, offset, random_effects=random_effects, warn=warn)
    return predicted_mean(model, eta, warn=warn)


def predicted_mean(model, eta: NDArray[np.floating], *, warn: bool = True) -> NDArray:
    """Map raw linear predictors ``eta`` to predicted means with ``predict_exact``'s domain warnings."""
    if pair_of(model._distribution, model._link).tail_rows:
        missing = _no_mean_rows(model, eta)
        if not np.any(missing):
            return model._link.inverse(eta)
        mu = np.array(
            model._link.inverse(np.where(missing, interior_eta(model._link), eta)),
            dtype=np.float64,
            copy=True,
        )
        mu[missing] = np.nan
        if warn and not _NO_MEAN_WARNING_QUIET.get():
            warn_caller(_no_mean_warning(model, eta, missing))
        return mu
    # A custom inverse may write into its input; the warnings below read the raw predictor.
    mu, missing = _response_mean_and_missing(model, np.array(eta, dtype=np.float64, copy=True))
    if warn and np.any(missing) and not _NO_MEAN_WARNING_QUIET.get():
        warn_caller(_no_mean_warning(model, eta, missing))
    if warn and not _CAPPED_WARNING_QUIET.get():
        outside = outside_mean_range(model, eta, mu)
        if np.any(outside):
            warn_caller(_capped_mean_warning(model, eta, outside, "predict returns them"))
    return mu


def predict_with_complement(
    model, X: EagerFrame | FrameLike, offset: NDArray | None = None
) -> tuple[NDArray, NDArray]:
    """``predict_exact``'s means and their complements ``1 - mean``.

    A binomial under the logit, probit or cloglog link forms the complement at
    the row's own predictor, as it forms the mean (``clip_rows.tail_complement``):
    a mean that rounds to 1 keeps the complement float64 holds.  Any other
    model's is the difference.
    """
    if not pair_of(model._distribution, model._link).tail_rows:
        mu = predict_exact(model, X, offset)
        return mu, 1.0 - mu
    eta = predict_eta_raw_exact(model, X, offset)
    missing = _no_mean_rows(model, eta)
    if not np.any(missing):
        return model._link.inverse(eta), tail_complement(model._link, eta)
    safe = np.where(missing, interior_eta(model._link), eta)
    mu = np.array(model._link.inverse(safe), dtype=np.float64, copy=True)
    comp = np.array(tail_complement(model._link, safe), dtype=np.float64, copy=True)
    mu[missing] = np.nan
    comp[missing] = np.nan
    if not _NO_MEAN_WARNING_QUIET.get():
        warn_caller(_no_mean_warning(model, eta, missing))
    return mu, comp


def resolve_penalty(
    penalty: Penalty | str | None,
    lambda1: SelectionPenalty,
    penalty_features: str | list[str] | None = None,
) -> Penalty:
    """Convert string shorthand / None to a Penalty object."""
    resolved_lambda1 = normalize_selection_penalty(lambda1)
    if penalty is None:
        return cast(Penalty, GroupLasso(lambda1=resolved_lambda1, features=penalty_features))
    if isinstance(penalty, str):
        if penalty not in _PENALTY_SHORTCUTS:
            raise ValueError(
                f"Unknown penalty '{penalty}'. "
                f"Use one of {list(_PENALTY_SHORTCUTS)} or pass a Penalty object."
            )
        return cast(
            Penalty,
            _PENALTY_SHORTCUTS[penalty](
                lambda1=resolved_lambda1,
                features=penalty_features,
            ),
        )
    if lambda1 is not None:
        raise ValueError(
            "Cannot set 'selection_penalty' when passing a Penalty object directly. "
            "Set lambda1 on the Penalty object instead."
        )
    if penalty_features is not None:
        raise ValueError(
            "Cannot set 'penalty_features' when passing a Penalty object directly. "
            "Set features on the Penalty object instead."
        )
    owned_penalty = copy.deepcopy(penalty)
    cast(Any, owned_penalty).lambda1 = normalize_selection_penalty(owned_penalty.lambda1)
    return owned_penalty


def normalize_selection_penalty(value: object) -> SelectionPenalty:
    """Normalize explicit selection intent without choosing a fitted value."""
    if value is None:
        return None
    if isinstance(value, str):
        if value == "auto":
            return value
        raise ValueError(_SELECTION_PENALTY_ERROR)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(_SELECTION_PENALTY_ERROR)
    try:
        numeric = float(cast(Any, value))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(_SELECTION_PENALTY_ERROR) from exc
    if not np.isfinite(numeric) or numeric < 0.0:
        raise ValueError(_SELECTION_PENALTY_ERROR)
    return numeric


def resolve_knots(model, spline_cols: list[str]) -> dict[str, int]:
    """Map spline column names to their n_knots values."""
    if not spline_cols:
        return {}
    if isinstance(model._n_knots, int):
        return {col: model._n_knots for col in spline_cols}
    if len(model._n_knots) != len(spline_cols):
        raise ValueError(
            f"n_knots has length {len(model._n_knots)} but splines "
            f"has length {len(spline_cols)}. Must match or pass a single int."
        )
    return dict(zip(spline_cols, model._n_knots))


def _check_typed_interactions(model) -> None:
    """Validate unnamed ``interactions=`` specifications under the same rules as ``terms=``.

    Checks that parent features are declared, no pair collides with a ``(left, right)`` tuple
    or repeats an interaction class on the same stretch, and stretches are valid for their
    parents. Self-named specifications (those carrying ``name``) are validated during design
    build instead.
    """
    typed = {
        name: BoundInteraction(name, spec)
        for name, spec in model._interaction_specs.items()
        if not getattr(spec, "name", None)
    }
    for left, right in model._pending_interactions:
        if beside := typed.get(f"{left}:{right}") or typed.get(f"{right}:{left}"):
            raise ValueError(_already_added(f"{left}:{right}", (left, right), beside._spec))
    if typed:
        normalize_terms([model._specs, *typed.values()])


def _already_added(name: str, *entries: Any) -> str:
    """Return the duplicate-name error for ``interactions=`` entries.

    Advises naming each entry in ``terms=`` only when their stretches differ.
    """
    first, second = (getattr(entry, "_stretch", (None, None)) for entry in entries)
    advice = "Both entries share this name; declare one"
    if first != second:
        advice = "To keep both, name each in terms=[...], as in interaction(spec, name=...)"
    return f"Interaction already added: {name}. {advice}"


def validate_factor_smooth_configuration(
    model, *, features_resolved: bool, terms_form: bool = False
) -> None:
    """Validate factor-smooth geometry after explicit or inferred features exist.

    ``terms_form`` says the model was declared with ``terms=``, so a refusal
    names the change in that form.
    """
    from superglm.features.categorical import Categorical
    from superglm.features.factor_smooth import (
        FactorSmooth,
        check_terms_on_factor_smooth_groups,
    )
    from superglm.features.random_effect import RandomEffect
    from superglm.features.spline import _SplineBase
    from superglm.terms import declaration_text

    terms = [
        spec
        for name in model._interaction_order
        if isinstance((spec := model._interaction_specs[name]), FactorSmooth)
    ]
    seen: dict[tuple[str, str], str] = {}
    for term in terms:
        pair = (term.variable, term.group)
        if pair in seen:
            raise ValueError(
                f"FactorSmooth pair {pair!r} is configured more than once "
                f"({seen[pair]!r} and {term.name!r})."
            )
        seen[pair] = term.name

    if not features_resolved:
        return

    def where(group, spec) -> str:
        if terms_form:
            return f"{declaration_text(group, spec)} from terms="
        if model._splines is None:
            return f"{group!r} from features="
        return f"{group!r} from the auto-detected features: declare features= without it"

    # A Categorical or RandomEffect there was always refused; any other term
    # fitted, and keeps fitting with a warning.
    check_terms_on_factor_smooth_groups(
        model._specs, terms, where, refused=(Categorical, RandomEffect)
    )
    warn_open_factor_smooths(model._specs, terms)
    for term in terms:
        if term.basis == "sz" and not isinstance(
            model._specs.get(term.variable),
            _SplineBase,
        ):
            remedy = (
                f"add s({term.variable!r}) to terms=."
                if terms_form
                else f"use features={{{term.variable!r}: Spline(...)}}."
            )
            raise ValueError(
                f"FactorSmooth {term.name!r} with basis='sz' requires a global "
                f"Spline for {term.variable!r}; {remedy}"
            )


# The shorthand defaults that only `splines=` auto-detection reads.
_SHORTHAND_DEFAULTS: dict[str, object] = {
    "n_knots": 10,
    "degree": 3,
    "categorical_base": "most_exposed",
}


def _check_terms_arguments(
    *,
    features: object,
    splines: object,
    interactions: object,
    shorthand: dict[str, object],
) -> None:
    """Refuse the arguments ``terms=`` replaces, and shorthand defaults it never reads.

    ``n_knots``, ``degree`` and ``categorical_base`` configure only ``splines=``
    auto-detection, so ``features=`` does not read them either; with
    ``terms=`` a value other than the default is refused rather than ignored.
    """
    for name, value in (
        ("features", features),
        ("splines", splines),
        ("interactions", interactions),
    ):
        if value is not None:
            raise ValueError(
                f"Cannot set both 'terms' and '{name}'. Declare every main effect and "
                "interaction in terms=[...], or use features= and interactions= instead."
            )
    changed = [
        f"{name}={value!r}"
        for name, value in shorthand.items()
        if value != _SHORTHAND_DEFAULTS[name]
    ]
    if changed:
        raise ValueError(
            f"Cannot set both 'terms' and {', '.join(changed)}. These defaults apply only "
            "to splines= auto-detection; set the option on the term itself, as in "
            "s('age', n_knots=8) or cat('region', base='first')."
        )


def init_model(
    model,
    family: str | Distribution = "poisson",
    link: str | Link | None = None,
    penalty: Penalty | str | None = None,
    lambda1: SelectionPenalty = None,
    lambda2: float = 0.1,
    penalty_features: str | list[str] | None = None,
    features: Mapping[Hashable, FeatureSpec] | None = None,
    splines: list[str] | None = None,
    n_knots: int | list[int] = 10,
    degree: int = 3,
    categorical_base: str = "most_exposed",
    interactions: list[tuple[str, str] | object] | None = None,
    active_set: bool = False,
    direct_solve: str = "auto",
    discrete: bool = False,
    n_bins: int | dict[str, int] = 256,
    tol: float = 1e-6,
    max_iter: int = 100,
    convergence: str = "deviance",
    retain_fit_state: bool = True,
    separation: str = "warn",
    group_pricing: str = "rank",
    weight_semantics: str = "prior",
    n_jobs: int | str = "auto",
    max_memory: int | str = "auto",
    terms: Sequence[TermInput] | None = None,
    cluster: Hashable | None = None,
    horizon: int | None = None,
):
    """Initialize model state (body of SuperGLM.__init__)."""
    if isinstance(features, list | tuple):
        raise TypeError(
            "features= takes a {column: spec} mapping. Pass a list of term "
            "declarations such as [s('age'), cat('region')] as terms=[...]."
        )
    # Declarations from `terms=` resolve into the same feature mapping and named
    # interaction specs that `features=` and `interactions=` produce.
    declared_interactions: list[tuple[str, Any]] = []
    if terms is not None:
        _check_terms_arguments(
            features=features,
            splines=splines,
            interactions=interactions,
            shorthand={
                "n_knots": n_knots,
                "degree": degree,
                "categorical_base": categorical_base,
            },
        )
        normalized = normalize_terms(terms)
        features = cast("Mapping[Hashable, FeatureSpec]", normalized.features)
        declared_interactions = [
            (name, normalized.interaction_specs[name]) for name in normalized.interaction_order
        ]
    if features is not None and splines is not None:
        raise ValueError(
            "Cannot set both 'features' and 'splines'. "
            "Use 'features' for explicit specs or 'splines' for auto-detect."
        )
    # Constructor inputs become model-owned immediately.  Learned fit state is
    # built from a second private template, never by mutating caller objects.
    model.family = family
    model.link = link
    model.penalty = resolve_penalty(penalty, lambda1, penalty_features)
    model.lambda2 = lambda2
    model._features_explicit = features is not None
    model._splines = None if splines is None else list(splines)
    model._n_knots = copy.deepcopy(n_knots)
    model._degree = degree
    model._categorical_base = categorical_base
    model._active_set = active_set
    if direct_solve not in ("auto", "gram", "qr", "structured"):
        raise ValueError(
            f"direct_solve must be 'auto', 'gram', 'qr', or 'structured', got {direct_solve!r}"
        )
    model._direct_solve = direct_solve
    model._discrete = discrete
    model._n_bins = copy.deepcopy(n_bins)
    if group_pricing not in ("rank", "spanned"):
        raise ValueError(f"group_pricing must be 'rank' or 'spanned', got {group_pricing!r}")
    model._group_pricing = group_pricing
    model._weight_semantics = validate_weight_semantics(weight_semantics)
    from superglm._parallel import validate_max_memory, validate_n_jobs

    model._n_jobs = validate_n_jobs(n_jobs)
    model._max_memory = validate_max_memory(max_memory)
    from superglm.model.cluster_ops import validate_cluster

    model._cluster, model._horizon = validate_cluster(cluster, horizon)
    model._tol = tol
    model._max_iter = max_iter
    model._retain_fit_state = bool(retain_fit_state)
    if convergence not in ("deviance", "coefficients"):
        raise ValueError(f"convergence must be 'deviance' or 'coefficients', got {convergence!r}")
    if convergence == "coefficients":
        import warnings

        warnings.warn(
            "convergence='coefficients' is experimental. Near-separated levels "
            "have no finite MLE, so coefficient-based convergence may not "
            "terminate or may produce numerically unstable results. "
            "Use convergence='deviance' (default) for production fits.",
            UserWarning,
            stacklevel=3,
        )
    model._convergence = convergence
    from superglm.diagnostics.separation import validate_separation_mode

    model._separation = validate_separation_mode(separation)

    model._specs: dict[Hashable, FeatureSpec] = {}
    model._feature_order: list[Hashable] = []
    model._groups: list[GroupSlice] = []
    model._distribution: Distribution | None = None
    model._link: Link | None = None
    model._result: PIRLSResult | None = None
    model._solver_result: PIRLSResult | None = None
    model._linear_system_state = None
    model._reporting_support_state = None
    model._dm: DesignMatrix | None = None
    model._fit_weights: NDArray | None = None
    model._fit_offset: NDArray | None = None
    model._fit_used_offset = False
    model._fit_used_weights = False
    model._fit_stats: FitStats | None = None
    model._runtime_canonical_state: dict[str, Any] | None = None
    model._nb_profile_result = None
    model._tweedie_profile_result = None
    model._last_fit_meta: dict[str, Any] | None = None
    model._monotone_repairs: dict = {}
    model._shared_noise = None
    model._prediction_plan = None
    model._fit_mu: NDArray | None = None
    model._fit_null_mu: NDArray | None = None
    model._fit_X_ref = None
    model._fit_y_ref = None
    model._fit_sample_weight_ref = None
    model._fit_offset_ref = None
    model._fit_data_guard = None
    model._fit_geometry_guard = None
    model._fit_metrics_cache = None
    model._fit_metrics_cache_signature = None
    model._summary_cache = None

    # Interaction support. Tuple interactions are resolved after feature
    # construction; explicit specs already own their parent-column contract.
    model._interaction_specs: dict[str, Any] = {}
    model._interaction_order: list[str] = []
    pending_interactions: list[tuple[str, str]] = []
    explicit_interactions: list[tuple[str, Any]] = declared_interactions
    for interaction in interactions or ():
        if isinstance(interaction, tuple) and len(interaction) == 2:
            # Two column labels, under the rule main terms follow.
            for name in interaction:
                check_column_label(name)
            pending_interactions.append(interaction)
            continue
        interaction_name, spec = typed_interaction(interaction)
        if interaction_name in (taken := dict(explicit_interactions)):
            raise ValueError(_already_added(interaction_name, taken[interaction_name], spec))
        explicit_interactions.append((interaction_name, spec))
    model._pending_interactions = tuple(pending_interactions)

    # Register explicit features dict, under the column-label rule terms= keeps.
    if features is not None:
        for name in features:
            check_column_label(name)
        check_column_texts(features)
        for name, spec in features.items():
            refuse_rules_off_circle(spec)
            model._specs[name] = copy.deepcopy(spec)
            model._feature_order.append(name)

    for interaction_name, interaction in explicit_interactions:
        model._interaction_specs[interaction_name] = copy.deepcopy(interaction)
        model._interaction_order.append(interaction_name)

    validate_term_name_namespace(model._specs, model._interaction_specs)
    if terms is None and model._splines is None:
        _check_typed_interactions(model)
    validate_factor_smooth_configuration(
        model,
        features_resolved=model._splines is None,
        terms_form=terms is not None,
    )

    from superglm.model.fit_state import ModelConfig

    model._config_revision = 0
    model._fit_revision = 0
    model._fit_state = None
    model._selection_penalty_fitted = None
    model._distribution_fitted = None
    model._resolved_penalty = None
    model._config = ModelConfig.capture(model)


def clone_without_features(
    model,
    drop: set[str],
    *,
    lambda1: float | None = ...,  # sentinel: ... means "keep current"
    lambda2: float | dict[str, float] | None = ...,
    smoothing_resolved: bool = False,
):
    """Create a new SuperGLM with a subset of features removed.

    Copies family, link, penalty type, and solver options. Interactions
    whose parents include a dropped feature are also removed.
    ``smoothing_resolved`` marks a refit at a fitted model's smoothing: its
    lambda policies are already resolved into ``lambda2``, so the clone carries
    none (``_drop_resolved_policies``).
    """
    keep_features = {n: s for n, s in model._specs.items() if n not in drop}

    # Filter interactions: drop any whose parent is being dropped
    from superglm.features.factor_smooth import FactorSmooth

    keep_interactions: list[tuple[str, str] | object] = []
    # An interaction declared as a spec under its own name (``terms=``) is
    # copied as declared: a tuple would rebuild it with default options and
    # the default name.
    declared = dict(getattr(getattr(model, "_config", None), "interaction_templates", ()))
    kept_declarations: list[tuple[str, Any]] = []
    # Check resolved interactions (fitted model)
    for iname in model._interaction_order:
        ispec = model._interaction_specs[iname]
        p1, p2 = ispec.parent_names
        if p1 in drop or p2 in drop:
            continue
        if isinstance(ispec, FactorSmooth):
            keep_interactions.append(copy.deepcopy(ispec))
        elif iname in declared:
            kept_declarations.append((iname, copy.deepcopy(declared[iname])))
        else:
            keep_interactions.append((p1, p2))
    # Check pending interactions (unfitted model)
    for p1, p2 in model._pending_interactions:
        if p1 not in drop and p2 not in drop:
            keep_interactions.append((p1, p2))

    # Resolve lambda1
    source_penalty = fitted_penalty(model)
    if lambda1 is ...:
        lam1 = source_penalty.lambda1
    else:
        lam1 = lambda1

    new_penalty = copy.deepcopy(source_penalty)
    new_penalty.lambda1 = lam1
    named = getattr(new_penalty, "features", None)
    if named:
        # Strip dropped terms, interactions and groups; unknown names stay and raise on fit.
        crossed = {n for n, s in model._interaction_specs.items() if drop & set(s.parent_names)}
        gone = drop | crossed
        gone |= {g.name for g in model._groups or () if g.feature_name in gone}
        new_penalty.features = named - gone
        if not new_penalty.features:
            new_penalty.lambda1 = 0.0

    # Deep-copy specs so the new model doesn't share mutable state
    new_features = {n: copy.deepcopy(s) for n, s in keep_features.items()}
    unnamed = _drop_resolved_policies(new_features) if smoothing_resolved else set()

    fit_state = getattr(model, "_fit_state", None)
    if fit_state is None:
        source_family = configured_family(model)
        source_link = configured_link(model)
    else:
        source_family = fit_state.distribution
        source_link = fit_state.projections.get("_link", model._link)

    # The source model already gave any declaration warning; its clones
    # (drop1, the editor, Structure.apply) do not repeat it.
    from superglm.features.factor_smooth import FactorSmoothGroupTermWarning

    with quiet_warnings(FactorSmoothGroupTermWarning):
        new_model = type(model)(
            family=source_family,
            link=source_link,
            penalty=new_penalty,
            features=new_features,
            interactions=keep_interactions if keep_interactions else None,
            active_set=model._active_set,
            direct_solve=model._direct_solve,
            discrete=model._discrete,
            n_bins=model._n_bins,
            tol=model._tol,
            max_iter=model._max_iter,
            convergence=model._convergence,
            retain_fit_state=model._retain_fit_state,
            # A clone is the same model with fewer terms, so it must be fitted under the
            # same likelihood (the `drop1`, term-importance and `refit_unpenalised` path).
            weight_semantics=model_weight_semantics(model),
            # Its other model-level rules too (`separation`, `group_pricing`), including for
            # the editor's Refit and `Structure.apply`.  A model pickled before
            # `group_pricing` existed keeps "spanned", as `model_build_design_matrix` reads it.
            separation=getattr(model, "_separation", "warn"),
            group_pricing=getattr(model, "_group_pricing", "spanned"),
            n_jobs=getattr(model, "_n_jobs", "auto"),
            max_memory=getattr(model, "_max_memory", "auto"),
            cluster=getattr(model, "_cluster", None),
            horizon=getattr(model, "_horizon", None),
        )
    if kept_declarations:
        for iname, ispec in kept_declarations:
            new_model._interaction_specs[iname] = ispec
        # Declaration order is design column order.
        new_model._interaction_order = [
            iname for iname in model._interaction_order if iname in new_model._interaction_specs
        ]
        new_model._config = new_model._config.with_value(
            interaction_templates=tuple(
                (iname, new_model._interaction_specs[iname])
                for iname in new_model._interaction_order
            ),
            interaction_order=tuple(new_model._interaction_order),
        )
    # The universes `bind_levels` bound, for the features kept.
    bindings = {
        name: binding
        for name, binding in dict(getattr(model, "_level_bindings", None) or ()).items()
        if name not in drop
    }
    if bindings:
        stored = tuple(bindings.items())
        new_model._level_bindings = stored
        new_model._config = new_model._config.with_value(level_bindings=stored)

    # Resolve lambda2
    if lambda2 is ...:
        source_lambda2 = fitted_lambda2(model)
        if isinstance(source_lambda2, dict):
            # Filter REML lambdas to remaining groups
            new_model.lambda2 = {
                k: v
                for k, v in source_lambda2.items()
                if not any(k == d or k.startswith(f"{d}:") for d in drop)
            }
        else:
            new_model.lambda2 = source_lambda2
    elif lambda2 is None:
        new_model.lambda2 = 0.0
    else:
        new_model.lambda2 = lambda2
    if unnamed and isinstance(new_model.lambda2, dict):
        new_model.lambda2 = _unname_single_penalties(new_model.lambda2, unnamed)

    return new_model


def _drop_resolved_policies(features: dict[str, Any]) -> set[str]:
    """Drop the lambda policies of copied specs refitted at resolved smoothing.

    Returns the features whose one penalty the policy named ``"wiggle"`` (one
    derivative order, no ``select``): without it the penalty is unnamed and keyed
    by the feature itself. An ``OrderedCategorical`` carries its policy on its
    spline basis.
    """
    from superglm.features.ordered_categorical import OrderedCategorical

    named = set()
    for name, spec in features.items():
        smooth = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
        if getattr(smooth, "_lambda_policy", None) is None:
            continue
        smooth._lambda_policy = None
        if _has_one_penalty(spec):
            named.add(name)
    return named


def _has_one_penalty(spec) -> bool:
    """Whether a smooth term has one penalty: one derivative order and no ``select``."""
    from superglm.features.ordered_categorical import OrderedCategorical

    smooth = getattr(spec, "_basis_spline", None) if isinstance(spec, OrderedCategorical) else spec
    return len(getattr(smooth, "_m_orders", (2,))) == 1 and not getattr(smooth, "select", False)


def _unname_single_penalties(lambda2: dict, names: set[str]) -> dict:
    """``lambda2`` with each term's ``"<name>:wiggle"`` keyed ``"<name>"``, its one penalty."""
    out = dict(lambda2)
    for name in names:
        if f"{name}:wiggle" in out:
            out[name] = out.pop(f"{name}:wiggle")
    return out


def auto_detect(model, X: EagerFrame, sample_weight: NDArray | None) -> None:
    """Auto-detect feature types from native dataframe columns."""
    spline_cols = model._splines or []
    knots_map = resolve_knots(model, spline_cols)
    auto_detect_features(
        X,
        sample_weight,
        spline_cols=spline_cols,
        knots_map=knots_map,
        degree=model._degree,
        categorical_base=model._categorical_base,
        specs=model._specs,
        feature_order=model._feature_order,
        # Exclude the cluster column from auto-detected features unless explicitly requested.
        skip=model._cluster,
    )
    validate_term_name_namespace(model._specs, model._interaction_specs)
    _check_typed_interactions(model)
    validate_factor_smooth_configuration(model, features_resolved=True)


def model_add_interaction(model, feat1: str, feat2: str, name: str | None = None, **kwargs) -> None:
    """Register an interaction between two already-registered features."""
    add_interaction(
        feat1,
        feat2,
        specs=model._specs,
        interaction_specs=model._interaction_specs,
        interaction_order=model._interaction_order,
        name=name,
        **kwargs,
    )
    if hasattr(model, "_config"):
        model._config = model._config.with_value(
            interactions=tuple(model._pending_interactions),
            interaction_templates=tuple(
                (interaction_name, copy.deepcopy(model._interaction_specs[interaction_name]))
                for interaction_name in model._interaction_order
            ),
            interaction_order=tuple(model._interaction_order),
        )
        model._config_revision += 1


def selection_penalty_is_active(model, *, force: bool = False) -> bool:
    """Whether a nonzero lambda1 will reach this fit's groups.

    Read at *build* time, so it cannot consult the resolved value --
    ``"auto"`` has not been calibrated yet, and under ``fit_path`` the grid
    is not known until the design exists.  Only the yes/no answer is needed,
    and it is the same for every point of a path, so callers that sweep
    lambda1 pass ``force=True`` rather than the value they start from.
    """
    if force:
        return True
    intent = normalize_selection_penalty(getattr(configured_penalty(model), "lambda1", None))
    return intent is not None and intent != 0.0


def model_build_design_matrix(
    model,
    X: EagerFrame | FrameLike,
    y: NDArray,
    sample_weight: NDArray,
    offset: NDArray | None,
    *,
    selection_active: bool | None = None,
    caps_enforced: bool = True,
) -> tuple[NDArray, NDArray, NDArray | None]:
    """Build features, groups, design matrix.

    Sets model._dm, model._groups, model._distribution, model._link.
    Returns (y, sample_weight, offset) as float64 arrays.

    ``selection_active`` says whether a nonzero lambda1 will reach this fit.
    It suppresses the aliased-cell half of categorical interaction pruning,
    which is only free while the solver's rank convention chooses the
    representative of a cross-group rank deficiency; a group penalty chooses
    a different one.  ``None`` reads the model's configured intent, which is
    right for every caller that does not sweep lambda1 itself.  ``caps_enforced``
    is False for a solve that ignores fit-time rules (``fit_path``): a capped
    ``Categorical`` is scanned there like any other, and no change point is
    searched.
    """
    if selection_active is None:
        selection_active = selection_penalty_is_active(model)
    frame = as_eager_frame(X)
    pending_interactions = list(model._pending_interactions)
    result = build_design_matrix(
        frame,
        y,
        sample_weight,
        offset,
        family=configured_family(model),
        link_spec=configured_link(model),
        specs=model._specs,
        feature_order=model._feature_order,
        interaction_specs=model._interaction_specs,
        interaction_order=model._interaction_order,
        pending_interactions=pending_interactions,
        model_discrete=model._discrete,
        n_bins_config=model._n_bins,
        lambda2=configured_lambda2(model),
        level_bindings=(
            dict(model._level_bindings) if getattr(model, "_level_bindings", None) else None
        ),
        alias_prune=not selection_active,
        separation=getattr(model, "_separation", "warn"),
        selection_penalty=configured_penalty(model) if selection_active else None,
        # Models pickled before ``group_pricing`` existed keep the behaviour
        # they were fitted under, matching the ModelConfig unpickle backfill.
        group_pricing=getattr(model, "_group_pricing", "spanned"),
        weight_semantics=model_weight_semantics(model),
        caps_enforced=caps_enforced,
    )
    model._distribution = result.distribution
    model._link = result.link
    # The builder compiles into an owned clone rather than mutating the caller's
    # spec graph in place, so learned state is adopted by rebinding here.
    model._specs = dict(result.compiled.specs)
    model._feature_order = list(result.compiled.feature_order)
    model._interaction_specs = dict(result.compiled.interaction_specs)
    model._interaction_order = list(result.compiled.interaction_order)
    model._pending_interactions = ()
    model._groups = list(result.compiled.groups)
    _validate_group_feature_names(model, result.groups)
    validate_penalty_features(
        configured_penalty(model), result.groups, declared_group_names(model._interaction_specs)
    )
    model._dm = result.dm
    awaited = getattr(model, "_change_points", None)
    if result.compiled.again is not None and awaited is not None and not awaited.reports:
        model._compiled = result.compiled
    if caps_enforced:
        weight = knot_geometry_weight(result.sample_weight, model_weight_semantics(model))
        for name, spec in model._specs.items():
            if to_find(spec):
                spec._support = support(spec, frame.column_array(name), weight)
        check_combinations(model._specs)
    # Every fit path funnels through here, so this is the first point the
    # design width is known: wide designs the structured backend can take
    # release the small-p BLAS cap.
    from superglm._blas_threads import allow_wide_design
    from superglm.solvers._structured.selection import has_structured_term

    allow_wide_design(result.dm.p, structured=has_structured_term(result.dm.group_matrices))
    return result.y, result.sample_weight, result.offset


def compute_lambda_max(model, y, weights, offset=...):
    """Smallest lambda1 at which all groups are zeroed (null model).

    When ``offset`` is passed (``None`` for a fit without an offset), fits the
    null model keeping the intercept, the offset and any untargeted terms
    (Yang and Hastie 2024, section 3.5). When omitted, uses the weighted mean,
    which matches the null fit only when the model has neither an offset nor
    untargeted terms.

    Must agree with the solver's own zeroing rule.  The block-coordinate step
    zeroes group ``g`` when ``||grad_g|| <= lambda1 * g.weight``
    (``pirls.py`` radial threshold, ``GroupLasso.prox_group``), with
    ``grad_g = -X_g' W r``.  Expanding the IRLS working quantities,
    ``W r = sample_weight * (dmu/deta) * (y - mu) / V(mu)``, so the null-model
    score carries a family factor that is 1 only for canonical links.  The
    solver's objective is unnormalised, so no row-count division belongs here.
    """
    from superglm.distributions import initial_mean
    from superglm.screening import working_score
    from superglm.solvers.mode_score import (
        dense_centred_rmatvec,
        dense_columns,
        prior_weighted_centre,
    )

    penalty = configured_penalty(model)
    mu_null = np.atleast_1d(np.asarray(initial_mean(y, weights, model._distribution), float))
    if offset is not ...:
        from superglm.model.fit_ops import fit_null_mean

        fitted = fit_null_mean(model, penalty, y, weights, offset)
        mu_null = fitted if np.all(np.isfinite(fitted)) else mu_null
    eta_null = model._link.link(mu_null)
    score = working_score(y, mu_null, eta_null, weights, model._distribution, model._link)
    grad = model._dm.rmatvec(score)
    # A dense column's score is read about its prior-weighted centre, by type, as the
    # proximal solver reads it about its pair (the null W is the prior times a
    # constant).  sum(score) is zero only to rounding, which a raw column at a large
    # offset would multiply.
    dense = dense_columns(model._dm)
    if np.any(dense):
        prior = np.ones(model._dm.n) if weights is None else np.asarray(weights, dtype=float)
        centre = prior_weighted_centre(model._dm, prior)
        grad = np.where(dense, dense_centred_rmatvec(model._dm, score, centre), grad)
    # GroupLasso thresholds at lambda1 * w_g; the elastic-net family scales that
    # by its L1 share alpha (pirls.py radial threshold), so the lambda that
    # zeroes a group is correspondingly larger.
    from superglm.penalties.sparse_group_lasso import SparseGroupLasso

    is_sparse_group = isinstance(penalty, SparseGroupLasso)
    alpha = 1.0 if type(penalty) is GroupLasso else float(getattr(penalty, "alpha", 1.0))
    if alpha <= 0.0 and not is_sparse_group:
        # e.g. elastic-net alpha=0 is ridge: nothing ever zeroes.
        warn_caller(
            "GroupElasticNet(alpha=0) is pure ridge and never zeroes a term, so 'auto' and "
            "fit_path() without lambda_seq have no largest penalty strength to start from; "
            "this fit uses selection_penalty=0. Pass a numeric selection_penalty, or pass "
            "lambda_seq to fit_path()."
        )
        return 0.0
    lmax = 0.0
    for g in model._groups:
        if not penalty_targets_group(penalty, g):
            continue
        grad_g = grad[g.sl]
        if is_sparse_group:
            lmax = max(lmax, _sparse_group_zero_lambda(grad_g, float(g.weight), alpha))
        else:
            lmax = max(lmax, np.linalg.norm(grad_g) / (g.weight * alpha))
    return lmax


def _sparse_group_zero_lambda(grad_g: NDArray, weight: float, alpha: float) -> float:
    """Smallest lambda that zeroes one group under the sparse-group KKT rule.

    The zero condition is ``||soft(grad_g, lambda*alpha)||_2 <= lambda*(1-alpha)*weight``
    (``pirls.py`` prox: L1 soft-threshold, then the radial group threshold).  At
    alpha=0 it is the pure group-lasso ``||grad_g||/weight``, at alpha=1 the pure-L1
    ``max|grad_g|``; in between the left side is nonincreasing and the right side
    increasing in lambda, so the unique root is found by bisection.
    """
    magnitudes = np.abs(np.asarray(grad_g, dtype=np.float64))
    if magnitudes.size == 0:
        return 0.0
    if alpha <= 0.0:
        return float(np.linalg.norm(magnitudes)) / weight
    if alpha >= 1.0:
        return float(magnitudes.max())
    lo, hi = 0.0, float(magnitudes.max()) / alpha  # soft() == 0 at hi: zeroed
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        survived = np.maximum(magnitudes - mid * alpha, 0.0)
        if np.linalg.norm(survived) > mid * (1.0 - alpha) * weight:
            lo = mid
        else:
            hi = mid
    return hi


def resolve_selection_penalty_for_fit(model, penalty: Penalty, y, weights, offset=...) -> float:
    """Resolve one ordinary-fit selection setting on attempt-owned state (``compute_lambda_max``)."""
    intent = normalize_selection_penalty(penalty.lambda1)
    if intent == "auto":
        resolved = float(compute_lambda_max(model, y, weights, offset) * 0.1)
    elif intent is None:
        resolved = 0.0
    else:
        resolved = float(intent)
    cast(Any, penalty).lambda1 = resolved
    return resolved


def validate_selection_penalty_for_reml(penalty: Penalty) -> None:
    """Reject selection intent before any REML or profile work starts."""
    intent = normalize_selection_penalty(penalty.lambda1)
    if intent == "auto" or (intent is not None and intent > 0.0):
        raise ValueError(
            "fit_reml() does not support selection penalties; use None or 0.0, "
            "or use fit()/fit_path() for sparse selection."
        )


def resolve_selection_penalty_for_reml(penalty: Penalty) -> float:
    """Resolve REML's validated no-selection setting to numeric zero."""
    validate_selection_penalty_for_reml(penalty)
    cast(Any, penalty).lambda1 = 0.0
    return 0.0


def model_has_lambda1_targets(model) -> bool:
    """Whether the lambda1 penalty applies to any fitted group."""
    return penalty_has_targets(configured_penalty(model), model._groups)


def rebuild_dm_with_lambdas(
    model, lambdas: dict[str, float], sample_weight: NDArray
) -> DesignMatrix:
    """Rebuild design matrix with per-group smoothing lambdas."""
    return rebuild_design_matrix_with_lambdas(
        model._dm,
        model._groups,
        lambdas,
        sample_weight,
    )
