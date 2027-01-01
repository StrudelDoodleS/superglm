"""Rating tables for a fitted SuperLSS: one set of tables per family parameter.

A parameter whose inverse link is ``c + exp(eta)`` (a log link, ``c = 0``, or a floored log
link, ``c`` the floor) is ``c + exp(intercept + sum of term effects + offset)``, so
``c + base * product of relativities`` reproduces ``predict_parameters`` row by row
(Klein, Denuit, Lang and Kneib 2013 report each parameter's effects on its own score in the same
way; Smyth and Jorgensen 2002 tabulate a mean as a base rate with multipliers).  Each table
multiplies the quantity the editor shows, and ``rule`` says how the model's parameter follows from
the product: ``identity``, ``floor_plus_product`` or ``reciprocal`` (negative-binomial theta, whose
table is the overdispersion ``1 / theta`` so a larger factor always means more variance).

NEON: On a logit link the tables hold odds ratios (rule ``odds``). On any other link they hold
amounts that add up: rule ``sum`` on an identity link, ``inverse_of_sum`` where the link's inverse
turns the sum into the parameter (``_table_rule.table_rule``).

The blocks reuse the SuperGLM export's generic pieces.  A spline is its exact piecewise
polynomial, a categorical is one factor per level read against its reference level, a numeric
term is one factor per unit, a categorical-by-categorical interaction is a full cell table and an
offset is an applied multiplier.  Anything that is not exact is refused by name, for its parameter
only, and the parameters that qualify are still exported.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._link_display import RELATIVITY, DisplayTransform, transform_for_link
from superglm.distributional.offsets import prediction_offsets, sources_of
from superglm.distributional.prediction_design import require_columns
from superglm.distributional.terms import (
    _blank_contrast,
    _coefficient_columns,
    _compiled_predictor,
    _feature_label,
    _free_level_slice,
    _level_domain,
    _prepare_term_effect,
    _reference_design,
    _term_kind,
    found_change_points,
)
from superglm.export._table_rule import link_floor, table_rule
from superglm.export.rating_tables import (
    InteractionTableBlock,
    RatingTableBlock,
    _base_relativity,
    _continuous_ppform_block,
    _offset_multiplier_block,
    _require_excel_format,
    _require_usable_relativities_export,
    _row_key_header,
    _weights_array,
    as_cell,
    level_table,
    number_note,
    pair_block,
    require_no_level_named_any_other,
    separated_block_note,
    with_blank_cells,
    with_blanks,
    with_new_level_note,
)
from superglm.features._spline_runtime import on_table
from superglm.features.hand_drawn import drawn_at_base
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    SplineNumeric,
)
from superglm.features.missing import numbers_of, valued
from superglm.features.random_effect import RandomEffect
from superglm.features.spline import _SplineBase
from superglm.inference._term_helpers import _build_spline_metadata

_OFFSET_KINDS = ("auto", "discrete", "per_unit")

# What a parameter's table multiplies, where it is not the parameter's own name.  Keyed by the
# family and the parameter; any other parameter is tabulated as itself ("Mean", "Dispersion").
_QUANTITY = {
    ("BetaLSS", "zero_odds"): "Odds of exactly 0",
    ("BetaLSS", "one_odds"): "Odds of exactly 1",
    ("GammaLS", "scale"): "CV",
    ("GammaMixtureLSS", "scale"): "CV",
    ("GammaMixtureLSS", "mean_ratio"): "Mean ratio",
    ("GammaMixtureLSS", "low_scale"): "Low CV",
    ("GammaMixtureLSS", "high_scale"): "High CV",
    ("LogNormalLS", "scale"): "Sigma",
    ("GaussianLS", "scale"): "Sigma",
    ("StudentTLSS", "scale"): "Sigma",
    ("StudentTLSS", "df"): "Degrees of freedom",
    ("BoxCoxTLSS", "df"): "Degrees of freedom",
    ("NegativeBinomialLS", "theta"): "Overdispersion",
}
_RECIPROCAL = frozenset({("NegativeBinomialLS", "theta")})
_WEIGHT_NOTE = (
    "Weight is the sum of the sample weights of the rows in a bin or level, or the number of rows "
    "when no sample weights were given."
)


def _family_notes(family: str, model: object) -> tuple[str, ...]:
    """Return family-specific summary notes (odds-to-probability rule for MultinomialLSS, zero probability for TweedieLSS)."""
    if family == "MultinomialLSS":
        return (
            "Each parameter's table product gives that class's odds against the reference class; "
            "the class's probability is those odds / (1 + the sum of every table's odds), and "
            "the reference class's probability is 1 / (1 + the sum of every table's odds).",
        )
    if family != "TweedieLSS":
        return ()
    semantics = getattr(model, "weight_semantics", "prior")
    if semantics == "frequency":
        rate, weight = (
            "mean^(2 - p) / (dispersion * (2 - p))",
            (" A frequency weight counts repeated rows and leaves each row's chance as it is."),
        )
    elif semantics == "case":
        rate, weight = (
            "mean^(2 - p) / (dispersion * (2 - p))",
            (
                " A case weight scales each row's likelihood contribution and leaves each row's"
                " chance as it is."
            ),
        )
    else:
        rate, weight = (
            "w * mean^(2 - p) / (dispersion * (2 - p))",
            (" w is the row's prior weight, 1 for a model fitted without weights."),
        )
    return (
        f"Chance of no claim: exp(-lambda), with lambda = {rate}, where mean and dispersion are "
        "the row's values from the Mean and Dispersion tables and p is the model's power."
        f"{weight} It is a Tweedie's point mass at zero.",
    )


_GROUP_CV_NOTE = (
    " CV is the coefficient of variation (standard deviation divided by mean) inside one of the"
    " two groups, not the CV of the overall response."
)
_GROUP_CVS = tuple(("GammaMixtureLSS", name) for name in ("scale", "low_scale", "high_scale"))
_NOTES = {
    ("BoxCoxTLSS", "location"): (
        " Location is the median, not the mean, unless part of the distribution is cut off at 0."
    ),
    ("StudentTLSS", "scale"): (
        " Sigma is the Student-t scale, not the standard deviation; the standard deviation is"
        " Sigma * sqrt(df / (df - 2)), which is infinite for df <= 2."
    ),
    **dict.fromkeys(_GROUP_CVS, _GROUP_CV_NOTE),
    ("GammaLS", "scale"): (
        " CV is the coefficient of variation: the standard deviation divided by the mean."
    ),
    ("LogNormalLS", "scale"): (
        " Sigma is the standard deviation of the log amount; for a log-normal, the coefficient"
        " of variation is CV = sqrt(exp(sigma^2) - 1)."
    ),
    ("NegativeBinomialLS", "theta"): (
        " Variance = mean + mean^2 * overdispersion. Offsets enter as exp(-offset)."
    ),
}


@dataclass(frozen=True)
class ParameterRatingTable:
    """One parameter's table set: a base, one block per term, interaction blocks, the offset block.

    ``rule`` says how the model's parameter follows from ``base_relativity`` times one relativity
    per block: ``"identity"`` (the parameter is the product), ``"floor_plus_product"`` (the
    parameter is ``floor`` plus the product) or ``"reciprocal"`` (the parameter is one over the
    product). NEON: Three rules are for other links: ``"odds"`` (the product is the odds), ``"sum"``
    (the base plus every amount is the parameter) and ``"inverse_of_sum"`` (the link's inverse of
    that sum is). ``base_relativity`` is the base of the rule and ``note`` states it.
    ``floor`` is zero unless the rule is ``"floor_plus_product"``. ``label`` is the
    family's display name for the parameter (falling back to the capitalised parameter name).
    """

    parameter: str
    label: str
    quantity: str
    link: str
    rule: str
    floor: float
    base_relativity: float
    main_effects: list[RatingTableBlock]
    interactions: list[InteractionTableBlock]
    note: str


@dataclass(frozen=True)
class LSSRatingTablePayload:
    """The table sets of every parameter that has one, and why each other parameter has none."""

    parameters: tuple[ParameterRatingTable, ...]
    omitted: Mapping[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def blocks(self) -> dict[str, RatingTableBlock | InteractionTableBlock]:
        """Every block keyed ``"<parameter>:<term>"``, such as ``"mean:age"``."""
        return {
            f"{table.parameter}:{block.name}": block
            for table in self.parameters
            for block in (*table.main_effects, *table.interactions)
        }


class _SignedCurves:
    """``extract_ppform``'s view of one parameter's terms: the effects, times ``sign``."""

    def __init__(self, fitted, frame, parameter: str, sign: float) -> None:
        self.fitted, self.frame, self.parameter, self.sign = fitted, frame, parameter, sign

    def term_inference(self, term: str, *, n_points: int, with_se: bool, centering: str):
        prepared = _prepare_term_effect(
            self.fitted, self.frame, self.parameter, term, n_points=n_points, simultaneous=False
        )
        spec = _compiled_predictor(self.fitted, self.parameter).compiled.specs[term]
        spline = _build_spline_metadata(spec)
        if spline.drawn is not None:
            drawn = replace(spline.drawn, pieces=self.sign * spline.drawn.pieces)
            spline = replace(spline, drawn=drawn)
        return SimpleNamespace(
            spline=spline,
            x=prepared.x,
            log_relativity=self.sign * prepared.effect,
            centering_shift=0.0,
            points=[replace(p, size=self.sign * p.size) for p in prepared.points],
        )


def _link_name(link) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", type(link).__name__.removesuffix("Link")).lower()


def _categorical_block(
    prepared, name, frame, column, sample_weight, sign, model, shown: DisplayTransform
) -> RatingTableBlock:
    from superglm.model.separated_levels import separated_labels

    spec = model._specs[name]
    levels, values = list(_level_domain(spec) or ()), frame.column_array(column)
    spell = as_cell if isinstance(spec, RandomEffect) else str
    factors = shown.to_display(sign * prepared.effect)
    table = level_table(
        spec, name, values, levels, factors, sample_weight, spell=spell, shown=shown
    )
    note = None
    if prepared.separated is not None:
        marked = [
            str(level)
            for level, flag in zip(
                levels,
                prepared.separated & np.any(np.asarray(prepared.design) != 0, axis=1),
                strict=True,
            )
            if flag
        ]
        note = separated_block_note(model, name, marked, shown, parameter_effects=True)
        if spec._base_level in separated_labels(spec):
            base_note = f"The reference level {spec._base_level!r} is separated. Choose a healthy base before rating."
            note = f"{note} {base_note}" if note else base_note
    return RatingTableBlock(name=name, kind="categorical", table=table, note=note)


def _parameter_table(
    fitted, frame, weights, sample_weight, parameter, offset, family, offset_kind, max_levels
) -> ParameterRatingTable:
    state = fitted.layout.predictor(parameter)
    shown = transform_for_link(state.link)
    product = shown.column == RELATIVITY.column
    floor = link_floor(state.link) if product else 0.0
    key = (family, parameter)
    sign = -1.0 if product and key in _RECIPROCAL else 1.0
    # NEON: with no factor to take one over, the parameter is tabulated as itself.
    itself = key in _RECIPROCAL and not product
    if sign < 0 and floor != 0.0:
        raise ValueError("its link has a floor, so one over the parameter is not a product.")
    named = parameter if product else parameter.replace("_", " ")
    quantity = named.capitalize() if itself else _QUANTITY.get(key, named.capitalize())

    beta = np.asarray(fitted.prediction_coefficients, dtype=np.float64)
    compiled = _compiled_predictor(fitted, parameter).compiled
    require_no_level_named_any_other(compiled.specs)
    read = SimpleNamespace(  # Model-like view expected by separation block-note helpers.
        _specs=compiled.specs,
        _interaction_specs=compiled.interaction_specs,
        _groups=compiled.groups,
    )
    curves = _SignedCurves(fitted, frame, parameter, sign)
    log_base = 0.0 if state.intercept_index is None else float(beta[state.intercept_index])
    main_effects: list[RatingTableBlock] = []
    for name in compiled.feature_order:
        spec = compiled.specs[name]
        kind = _term_kind(spec)
        qualified = fitted.layout.term_slices[f"{parameter}:{name}"]
        special = _free_level_slice(fitted, parameter, name)
        blocks = (qualified,) if special is None else (qualified, special)
        column = _feature_label(fitted, parameter, name)
        if getattr(spec, "_grouping", None) is not None:
            raise ValueError(
                f"its term {name!r} groups levels, and a table keyed on the original levels "
                "cannot be read back from the grouped fit; ungroup it to export."
            )
        if kind == "categorical":
            prepared = _prepare_term_effect(
                fitted, frame, parameter, name, n_points=2, simultaneous=False
            )
            log_base += float(
                _reference_design(fitted, frame, parameter, name, state, *blocks)
                @ beta[_coefficient_columns(*blocks)]
            ) + drawn_at_base(spec)
            main_effects.append(
                _categorical_block(prepared, name, frame, column, sample_weight, sign, read, shown)
            )
        elif isinstance(spec, _SplineBase):
            if _build_spline_metadata(spec).extrapolation == "extend":
                raise ValueError(
                    f"its spline {name!r} continues past its last knot, and a table clips there; "
                    "refit it with extrapolation='clip' to export."
                )
            values = on_table(spec, numbers_of(spec, frame.column_array(column)))
            rows = valued(spec, values)
            main_effects.append(
                _continuous_ppform_block(curves, name, "native", weights[rows], values[rows], shown)
            )
        elif kind == "numeric":
            prepared = _prepare_term_effect(
                fitted, frame, parameter, name, n_points=2, simultaneous=False
            )
            slope = float(beta[qualified][0])
            # The effect is read against the column's reference value; the per-unit factor
            # applies to the value itself, so what the effect leaves out goes back on the base.
            log_base += float(
                prepared.effect[0]
                + prepared.anchor @ beta[_coefficient_columns(*blocks)]
                - slope * np.asarray(prepared.x, dtype=np.float64)[0]
            )
            unit = [float(shown.to_display(sign * slope))]
            header = _row_key_header(name, (shown.column, "Weight"))
            table = pd.DataFrame({header: ["per_unit"], shown.column: unit, "Weight": [0.0]})
            note = number_note(read, name, shown, parameter_effects=True)
            main_effects.append(RatingTableBlock(name=name, kind="numeric", table=table, note=note))
        else:
            raise ValueError(
                f"its term {name!r} is a {type(spec).__name__}, which has no exact rating table "
                "yet; remove it from this parameter to export the rest."
            )
        if getattr(spec, "_blank", None) is not None:
            contrast = _blank_contrast(fitted, parameter, name, state, spec)
            value, values = sign * contrast.value(beta), frame.column_array(column)
            main_effects[-1] = with_blanks(main_effects[-1], spec, value, values, weights, shown)
        main_effects[-1] = with_new_level_note(main_effects[-1], spec, shown)

    interactions: list[InteractionTableBlock] = []
    for name in compiled.interaction_order:
        ispec = compiled.interaction_specs[name]
        if isinstance(ispec, SplineNumeric | NumericCategorical):
            raise ValueError(
                f"its interaction {name!r} is a {type(ispec).__name__}, a slope of a number, "
                "which SuperLSS does not export as a rating table yet (SuperGLM does)."
            )
        if not isinstance(ispec, CategoricalInteraction):
            raise ValueError(
                f"its interaction {name!r} is a {type(ispec).__name__}, which is a surface and "
                "has no exact rating table yet; only categorical-by-categorical interactions do."
            )
        if any(getattr(compiled.specs[p], "_grouping", None) for p in ispec.parent_names):
            raise ValueError(
                f"its interaction {name!r} is keyed on grouped levels, which cannot be read "
                "back to the original levels; ungroup the parents to export."
            )
        raw = ispec.reconstruct(beta[fitted.layout.term_slices[f"{parameter}:{name}"]])
        block = pair_block(name, raw, ispec.parent_names[0], shown, sign)
        interactions.append(with_blank_cells(block, ispec, compiled.specs, str, shown))

    if offset is not None:
        block = _offset_multiplier_block(
            sign * np.asarray(offset, dtype=np.float64),
            len(frame),
            sample_weight,
            n_bins=1,  # only the binned kind reads it, and that kind is not offered
            bin_strategy="exposure_quantile",
            offset_kind=offset_kind,
            offset_max_exact_levels=max_levels,
            shown=shown,
        )
        if block is not None:
            main_effects.append(block)
    _require_usable_relativities_export(main_effects, interactions, shown)

    rule, said = table_rule(state.link, quantity)
    if sign < 0:
        rule = "reciprocal"
        said = f"{said.removesuffix('.')}; the model's {parameter} is 1 / {quantity}."
    note = (
        said
        if itself
        else said
        + _NOTES.get(
            # Apply the group-CV note when GammaMixtureLSS sits inside a Hurdle as well.
            key if key in _GROUP_CVS else (type(fitted.family).__name__, parameter),
            "",
        )
    )
    label = next(spec.label for spec in fitted.family.parameters if spec.name == parameter)
    return ParameterRatingTable(
        parameter=parameter,
        label=label or parameter.replace("_", " ").capitalize(),
        quantity=quantity,
        link=_link_name(state.link),
        rule=rule,
        floor=floor,
        base_relativity=_base_relativity(sign * log_base, shown),
        main_effects=main_effects,
        interactions=interactions,
        note=note,
    )


def _postfit_notes(fitted) -> tuple[str, ...]:
    """A sentence for each ``Constraint.postfit`` rule its table does not simply follow: the
    repair the table shows, a rule not yet applied, or a repaired curve edited to break it."""
    from superglm.distributional.shape_repair import PostfitState, postfit_status

    notes: list[str] = []
    for status in postfit_status(fitted):
        term, kind, record = status.term.term, status.term.kind, status.record
        if status.state is PostfitState.REPAIRED and record is not None:
            notes.append(
                f"{term} was repaired after the fit to be {kind} (Constraint.postfit); its "
                "table is the repaired curve, which moved by at most "
                f"{record.largest_change:.3g} on its parameter's link scale."
            )
        elif status.state is PostfitState.PENDING:
            notes.append(
                f"{term} carries Constraint.postfit.{kind}, which has not been applied, and "
                "its fitted curve breaks it; this table is the unrepaired curve. Call "
                "apply_shape_postfit() before exporting to tabulate the repaired one."
            )
        elif status.state is PostfitState.BROKEN:
            notes.append(
                f"{term} was repaired after the fit to be {kind} (Constraint.postfit), but it "
                f"has been edited since and this table is not {kind}. Call "
                "apply_shape_postfit() before exporting to tabulate a curve that obeys the rule."
            )
    return tuple(notes)


def _constant_sentence(fitted, parameter: str) -> str:
    """What to say of a parameter with no terms and no table: its one value."""
    state = fitted.layout.predictor(parameter)
    beta = np.asarray(fitted.prediction_coefficients, dtype=np.float64)
    value = float(state.link.inverse(beta[[state.intercept_index]])[0])
    return (
        f"Parameter {parameter!r} has no terms: it is {value:.6g} on every row and needs no table."
    )


# NEON: an ``exp`` outside float64's range is refused by name, or is one no table of amounts reads.
@np.errstate(over="ignore", under="ignore")
def build_lss_rating_table_payload(
    model,
    X: FrameLike | EagerFrame,
    sample_weight: NDArray | None = None,
    *,
    offsets: Mapping[str, NDArray] | None = None,
    offset_kind: str = "auto",
    offset_max_exact_levels: int = 20,
) -> LSSRatingTablePayload:
    """Build the rating tables of every parameter of a fitted SuperLSS that has one.

    ``X`` is the book the tables describe: it supplies each level's exposure and the offsets that
    sit in columns.  ``offsets`` is what ``predict_parameters`` takes, a dict of link-scale arrays
    keyed by parameter, and is needed for exactly the offsets ``predict_parameters`` needs it for.

    The contract is per row and per parameter: ``base_relativity`` times one relativity per
    block, interaction and offset blocks included, gives the quantity the table is for, and
    ``rule`` turns that into the model's parameter. NEON: Where the numbers are amounts the base and
    the blocks add up instead.  It reproduces ``predict_parameters`` to
    round-off wherever the linear predictor stays inside float64's exponent range.  The tables
    follow the coefficients the model predicts with, so a hand-edited model is tabulated as
    edited, and a term repaired after the fit (``SuperLSS.apply_shape_postfit``) as repaired,
    with a note saying so; a note also names each ``Constraint.postfit`` rule whose curve still
    breaks it.

    NEON: A parameter with no terms on a link that is not a log or a floored log is left out, with a
    sentence in ``omitted`` that gives its value; so is one holding a term that has
    no exact table (a ``Polynomial`` or ``Piecewise`` term, a surface interaction, a
    spline-by-categorical interaction, a ``FactorSmooth``, or a grouped categorical). A
    A ``Categorical`` exports its fitted levels (and interaction headings) as text
    (``str(level)``); a ``RandomEffect`` keeps its raw values (converting worksheet-unsafe
    values via ``as_cell``) with a trailing ``ANY_OTHER`` row of no effect for unlisted levels
    (omitted under ``unseen="error"``). Any factor whose exported keys collide (including a
    fitted level named ``ANY_OTHER``) leaves that parameter out. Splines always use the exact
    piecewise-polynomial form. A model with no qualifying parameter raises ``ValueError`` with
    every omission sentence.
    """
    if offset_kind not in _OFFSET_KINDS:
        raise ValueError(f"offset_kind must be one of {_OFFSET_KINDS}, got {offset_kind!r}")
    fitted = model._require_fitted()
    frame = as_eager_frame(X)
    weights = _weights_array(len(frame), sample_weight)
    rated = weights > 0.0  # Zero-weight rows do not enter the rating tables.
    rows = frame if rated.all() else as_eager_frame(frame.take_rows(np.flatnonzero(rated)))
    require_columns(rows, fitted.compiled_predictors)
    resolved = prediction_offsets(fitted.fit_state.predictor_templates, frame, offsets)
    family = type(fitted.family).__name__
    # A zero-part wrapper inherits its base family's parameter labels and directions.
    owner = type(getattr(fitted.family, "base", fitted.family)).__name__
    tables: list[ParameterRatingTable] = []
    omitted: dict[str, str] = {}
    templates = {p.name: p for p in fitted.fit_state.predictor_templates}
    for parameter in model.parameter_names_:
        template = templates[parameter]
        has_offset = bool(sources_of(template)) or (offsets is not None and parameter in offsets)
        constant = not (template.features or template.interactions or has_offset)
        shown = transform_for_link(fitted.layout.predictor(parameter).link)
        if constant and shown.column != RELATIVITY.column:
            omitted[parameter] = _constant_sentence(fitted, parameter)
            continue
        try:
            tables.append(
                _parameter_table(
                    fitted,
                    frame,
                    weights,
                    sample_weight,
                    parameter,
                    resolved[parameter] if has_offset else None,
                    owner,
                    offset_kind,
                    offset_max_exact_levels,
                )
            )
        except (ValueError, OverflowError) as error:
            omitted[parameter] = (
                _constant_sentence(fitted, parameter)
                if constant
                else f"Parameter {parameter!r} was left out: {error}"
            )
    if not tables:
        raise ValueError(" ".join(omitted.values()))
    found = (" ".join(point.sentences) for point in found_change_points(fitted))
    own = (*_family_notes(family, model), *getattr(fitted.family, "rating_notes", ()))
    notes = (_WEIGHT_NOTE, *own, *_postfit_notes(fitted), *found)
    return LSSRatingTablePayload(parameters=tuple(tables), omitted=omitted, notes=notes)


def export_lss_rating_tables(
    model,
    file_path: str | Path,
    X: FrameLike | EagerFrame,
    sample_weight: NDArray | None = None,
    *,
    format: str | None = None,
    **kwargs,
) -> Path:
    """Write ``build_lss_rating_table_payload`` as a workbook: a sheet per parameter and a summary."""
    from superglm.export.excel import write_lss_rating_table_workbook

    out = Path(file_path)
    _require_excel_format(out, format)
    payload = build_lss_rating_table_payload(model, X, sample_weight, **kwargs)
    write_lss_rating_table_workbook(payload, out)
    return out
