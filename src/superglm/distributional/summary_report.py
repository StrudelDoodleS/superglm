"""Summary report presentation for ``SuperLSS.summary()``, wrapping the summary table in a DataFrame subclass.

``summary`` is the entry point: it collects one row per intercept and term from
``distributional.terms.summary_rows``, builds a ``SummaryReport`` of parameter sections and
lines via ``_Reader``, and wraps the underlying table in ``SummaryTable``. ``_text`` and
``_html`` render a ``SummaryReport`` without inspecting the model.

Not here: term tests and row notes live in ``distributional.terms``; scalar ``SuperGLM``
summaries live in ``inference.summary``.

Method: each level, cell, slope by level or knot is evaluated as a linear contrast ``c'b``
with standard error ``sqrt(c'Vc)`` from coefficients and covariance alone, matching
``SuperLSS.term_contributions``. Single-coefficient rows keep the table's own figures.
"""

from __future__ import annotations

import copy
import math
import re
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from html import escape
from itertools import groupby
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from superglm._frame import EagerFrame, FrameLike
from superglm._link_display import link_name
from superglm.diagnostics.separation import is_free_curve
from superglm.distributional.family import family_label
from superglm.distributional.link_predictors import repeated_in, with_aliases
from superglm.distributional.posterior import CovarianceChoice
from superglm.distributional.prediction_design import DesignRows, build_feature_rows
from superglm.distributional.shared_noise import JointNoise, shared_of
from superglm.distributional.terms import (
    POPULATION_NOTE,
    SummaryRow,
    _convergence_note,
    _covariance_note,
    _join_notes,
    _level_domain,
    _level_inputs,
    _point_freedom,
    _population_columns,
    _special_domain,
    _term_lambdas,
    average_slopes,
    summary_rows,
    table_of,
)
from superglm.features.categorical import Categorical, levels_without_rows
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.hand_drawn import drawn_at_base, drawn_part
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    PolynomialCategorical,
    SplineCategorical,
    SplineNumeric,
)
from superglm.features.missing import LEVEL, reads_average, takes_blanks
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.piecewise import Piecewise
from superglm.features.polynomial import Polynomial
from superglm.features.random_effect import RandomEffect
from superglm.inference._sandwich_core import SandwichCovariance
from superglm.inference._term_types import critical_value
from superglm.inference.coef_tables import _block_tail
from superglm.inference.prediction_errors import LinkPredictor, contrast_errors
from superglm.inference.summary import (
    _format_ascii_number,
    _printable,
    _robust_covariance_header_rows,
    _robust_covariance_note,
    _shared_noise_header_rows,
    _shared_noise_note,
    _sig_stars,
    noise_text,
)
from superglm.inference.undetermined import repeated_note
from superglm.model.separated_levels import separated_coefficients
from superglm.types import GroupSlice, reported_groups

_HEADS = ("coef", "std err", "{0}", "P>|{0}|", "[0.025", "0.975]")
#: Normal quantile for a two-sided 95% confidence interval.
_Z95 = 1.959963984540054
#: Maximum value lines shown unfolded under one term in HTML notebook output.
_FOLD = 30
# Labels shown in place of a standard error when no finite error applies.
_BASE = "base"
_EMPTY = "no training rows: read as the base"
_WITHHELD = "error withheld"
_SEPARATED = "SEP: no finite estimate"
_UNTOLD = "not determined by the training rows"


@dataclass(frozen=True)
class Line:
    """One rendered line of a ``SummaryReport``: a term test, detail, note or value row.

    ``figures`` holds formatted numeric columns from the left, ``words`` holds trailing text,
    and ``under`` marks lines indented beneath a parent term. ``coef`` and ``se`` keep the
    unrounded values.
    """

    kind: Literal["test", "detail", "note", "value"]
    name: str = ""
    figures: tuple[str, ...] = ()
    words: str = ""
    stars: str = ""
    under: bool = False
    coef: float = math.nan
    se: float = math.nan


@dataclass(frozen=True)
class Parameter:
    """One parameter section of a ``SummaryReport``, with link/EDF facts, family description and lines."""

    name: str
    facts: str
    meaning: str
    lines: tuple[Line, ...]


@dataclass(frozen=True)
class SummaryReport:
    """Self-contained report data for text and HTML display, holding no model or training rows.

    NEON: ``law`` heads the column of coefficients over errors: ``"t"`` under ``cluster=``, whose
    facts are in ``clusters`` (``JointNoise.facts``).
    """

    heading: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]
    parameters: tuple[Parameter, ...]
    foot: str
    law: str = "z"
    clusters: dict[str, Any] | None = None


# -- the frame ------------------------------------------------------------------------------- #


class _AnyFrame(type):
    """Metaclass treating any ``DataFrame`` as a ``SummaryTable`` so ``assert_frame_equal`` passes both ways."""

    def __instancecheck__(cls, value: object) -> bool:
        return isinstance(value, pd.DataFrame)


class SummaryTable(pd.DataFrame, metaclass=_AnyFrame):
    """Summary ``DataFrame`` that displays as a structured report while unmodified.

    Pandas operations (slicing, copying, rounding, pickling) return a plain ``DataFrame``.
    """

    _internal_names = [*pd.DataFrame._internal_names, "_report", "_made"]
    _internal_names_set = set(_internal_names)

    def __init__(self, table: pd.DataFrame, report: SummaryReport) -> None:
        super().__init__(table)
        self._report, self._made = report, table.copy()

    @property
    def _constructor(self) -> type[pd.DataFrame]:
        return pd.DataFrame

    def __getitem__(self, key: Any) -> Any:
        """NEON: ``["clusters"]`` is the noise that ``cluster=`` measured, as in ``SuperGLM``'s
        summary; any other key is a column's, as in a plain ``DataFrame``."""
        if isinstance(key, str) and key == "clusters" and self._report.clusters is not None:
            return self._report.clusters
        return super().__getitem__(key)

    def __reduce__(self) -> Any:
        """Pickle as a plain ``DataFrame`` so saved files do not depend on this subclass."""
        return copy.copy, (self.copy(deep=False),)

    def compare(self, other: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        """Compare against another ``DataFrame`` by coercing both sides to plain ``DataFrame``."""
        return self.copy(deep=False).compare(pd.DataFrame(other), *args, **kwargs)

    def __repr__(self) -> str:
        if not self.equals(self._made):
            return super().__repr__()
        text = _text(self._report)
        return text if _printable(text) else self.to_string()

    def _repr_html_(self) -> str | None:
        if not self.equals(self._made) or not pd.get_option("display.notebook_repr_html"):
            return super()._repr_html_()
        return _html(self._report)


# -- what the report says -------------------------------------------------------------------- #


def summary(
    fitted: Any, X_train: FrameLike | EagerFrame, *, covariance: CovarianceChoice = "fixed"
) -> SummaryTable:
    """Return ``terms.summary_table`` wrapped in a ``SummaryTable`` that displays as a report."""
    rows, predictors, resolved = summary_rows(fitted, X_train, covariance=covariance)
    predictors = with_aliases(fitted, predictors, resolved == "robust")
    for predictor in predictors:
        for terms in repeated_in(fitted, predictor):
            rows = [
                replace(row, notes=(*row.notes, (repeated_note(terms), True)))
                if row.cells["parameter"] == predictor.name and row.cells["term"] in terms
                else row
                for row in rows
            ]
    result, state = fitted.fitted_result, fitted.fit_state
    fit = "REML" if fitted.smoothing is not None else "given smoothing" if fitted.lambdas else "ML"
    heading = [
        ("Family", _in_words(family_label(fitted.family))),
        ("Rows", f"{fitted.null_model.n_observations:,}"),
        ("Log-likelihood", f"{result.log_likelihood:,.1f}"),
        ("Effective df", f"{result.total_effective_df:,.1f}"),
        ("Fit", fit + (", binned" if state.requested_discrete else "")),
        ("Converged", "yes" if result.converged else "NO"),
    ]
    if resolved == "corrected":
        heading += [("Errors", "allow for smoothing"), ("", "")]
    foot = state.excess_spread(fitted.family)
    if isinstance(covariance, SandwichCovariance):
        info = covariance.report_info
        ((name, method, units, count),) = _robust_covariance_header_rows(info, "{:,.1f}".format)
        heading += [(name, method), (units, count)]
        foot = _robust_covariance_note(info, has_smooth=covariance.penalized)
    shared = shared_of(fitted, covariance)
    if shared is not None:
        clusters = shared.facts([predictor.name for predictor in predictors])
        about = {"shared_noise": {**clusters, "searched": shared.settled is not None}}
        ((name, column, reaches, count),) = _shared_noise_header_rows(about)
        heading += [(name, column), (reaches, count)]
        foot = _shared_noise_note(about["shared_noise"], has_smooth=any(clusters["noise"].values()))
    why = _convergence_note(fitted)
    warnings = [f"{why[0].upper()}{why[1:]}. Every figure below is the last step's."] if why else []
    warnings += [note] if (note := _covariance_note(covariance, resolved)) else []
    warnings += [said for said in (result.limit_note, result.floor_note) if said]
    cut = {"truncated": state.truncated_row_count, "censored": state.censored_row_count}
    if named := " and ".join(f"{count:,} {how}" for how, count in cut.items() if count):
        warnings.append(f"Fit includes {named} rows: parameters describe the uncut response.")
    if state.hand_edit is not None:
        warnings.append(
            "Model edited after the fit (or repaired): heading figures are from the fit."
        )
    parameters = []
    for spec, predictor in zip(fitted.family.parameters, predictors, strict=True):
        own = [row for row in rows if row.cells["parameter"] == predictor.name]
        edf = sum(row.cells["edf"] for row in own)
        link = link_name(predictor.state.link)
        facts = f"{link.replace('_', ' ')} link, edf {edf:,.1f}"
        if link == "bounded_power" and predictor.predictor.intercept:
            # Show the intercept on the power scale (1, 2) alongside the bounded link.
            power = float(predictor.state.link.inverse(predictor.coefficients[0]))
            facts += f", intercept is {predictor.name} {power:.3f}"
        reader = _Reader(fitted, predictor, shared)
        lines = tuple(line for row in own for line in reader.lines(row))
        parameters.append(Parameter(predictor.name, facts, _meaning(spec), lines))
    report = SummaryReport(tuple(heading), tuple(warnings), tuple(parameters), foot)
    if shared is not None:
        report = replace(report, law="t", clusters=clusters)
    return SummaryTable(table_of(rows), report)


class _Reader:
    """Build one parameter's report lines from coefficients and covariance without reading training rows."""

    def __init__(self, fitted: Any, predictor: LinkPredictor, shared: JointNoise | None) -> None:
        self.shared = shared
        self.fitted, self.predictor, self.own = fitted, predictor, predictor.state.coefficient_slice
        compiled = predictor.predictor.compiled
        self.groups = {group.name: group for group in reported_groups(compiled.groups)}
        self.specs = {**compiled.interaction_specs, **compiled.specs}
        self.fit = np.asarray(fitted.fitted_result.coefficients, dtype=np.float64)[self.own]
        self.separated = np.zeros(len(self.fit), dtype=np.bool_)
        flags = separated_coefficients(compiled.groups, compiled.specs, compiled.interaction_specs)
        if flags is not None:
            # Separation flags place the intercept last; predictor coefficients place it first (if present).
            self.separated = np.append(flags[-1], flags[:-1])[-len(self.fit) :]
        # Unpenalised curve coefficients touch healthy levels too; mark a value SEP only where its
        # contrast error is undetermined (past the non-boundary responses).
        self.on_curve = np.zeros(len(self.fit), dtype=np.bool_)
        for g in compiled.groups:
            if is_free_curve(compiled.specs.get(g.feature_name)) and g.subgroup_type is None:
                own = slice(*(np.array([g.start, g.end]) + len(self.fit) - compiled.groups[-1].end))
                self.on_curve[own] = self.separated[own]
        self.separated &= ~self.on_curve

    def lines(self, row: SummaryRow) -> list[Line]:
        """Return a term's test, details, notes and value lines, or a single-coefficient line and its notes."""
        prepared, under = row.prepared, False
        if prepared is None:
            name = "Intercept"
        elif prepared.at_blank is not None or prepared.points:
            name, under = str(prepared.points[0]) if prepared.points else LEVEL, True
        else:
            group = self.groups[str(prepared.term)]
            name, (kind, values) = group.name, self._kind(row, group)
            if kind:
                return [*self._test(row, group, kind, values), *values]
        return [_own(row, name, under=under), *_notes(row)]

    def _kind(self, row: SummaryRow, group: GroupSlice) -> tuple[str, list[Line]]:
        """Return the display label and value lines for ``group``, or an empty label for a single coefficient."""
        spec, special = self.specs[group.feature_name], group.subgroup_type == "special"
        at = np.arange(group.start, group.end) + int(self.predictor.predictor.intercept)
        match spec:
            case RandomEffect():
                return f"random, {_count(len(spec._levels), 'level')}", []
            case Categorical():
                levels = spec._levels[: -1 if reads_average(spec) else None]
                place = dict(zip(spec._non_base, at, strict=True))
                rows = own = self._units([place.get(level, -1) for level in levels])
                for average, block in average_slopes(
                    self.fitted, self.predictor.name, group.feature_name
                ):
                    # Evaluate each level at the training average of any per-level numeric slope.
                    slopes = np.arange(block.start, block.stop) - self.own.start
                    added = average * np.array(
                        [[level == own for own in spec._non_base] for level in levels]
                    )
                    rows = rows.plus(slopes, added)
                values = self._values(row, levels, rows, _known(spec), counted=own)
                return _count(len(levels), "level"), values
            case OrderedCategorical():
                # A blank-row level on an ordered factor is appended last and reported on its own row.
                levels = spec._ordered_levels[: -1 if takes_blanks(spec) else None]
                read = _level_inputs((spec,), levels, np.array([], dtype=object))
                inputs = np.array(read, dtype=object)
                base, free = levels.index(spec._base_level), _special_domain(spec)
                rows = self._at(group.feature_name, inputs, base)
                moved = drawn_part(spec, inputs) - drawn_at_base(spec)
                # Ordered levels share one curve: report intervals without per-level z- or p-values.
                lines = self._values(row, levels, rows, _known(spec), printed=4, moved=moved)
                values = [line for line in lines if (line.name in free) == special]
                kind = _count(len(values), "level")
                return kind if special else f"ordered, {kind}", values
            case Piecewise():
                base, printed = spec._base_index, 2 if row.prepared.found else 6
                names = [f"at {float(knot):.10g}" for knot in spec._knots]
                rows = self._at(group.feature_name, spec._knots, base)
                known, moved = {base: _BASE}, drawn_part(spec, spec._knots) - drawn_at_base(spec)
                values = self._values(row, names, rows, known, printed=printed, moved=moved)
                return f"broken line, {_count(len(names) - 2, 'break')}", values
            case CategoricalInteraction():
                names = [_cell(pair) for pair in spec._pairs]
                return _count(len(names), "cell"), self._values(row, names, self._units(at))
            case NumericCategorical():
                return "slope by level", self._values(row, spec._non_base, self._units(at))
            case Polynomial():
                return f"polynomial of degree {spec.degree}", []
            case SplineCategorical():
                return f"curve for {group.level}", []
            case PolynomialCategorical():
                return f"polynomial for {group.level}", []
            case SplineNumeric():
                return f"slope along {spec.parent_names[0]}", []
            case FactorSmooth():
                kind = _count(len(spec._curved), "curve")
                if spec._curveless:
                    kind += f", {_count(len(spec._curveless), 'level')} without one"
                return kind, []
        if group.size == 1:
            return "line" if row.prepared.withheld == POPULATION_NOTE else "", []
        return "surface" if group.interaction else "curve", []

    def _test(
        self, row: SummaryRow, group: GroupSlice, kind: str, values: list[Line]
    ) -> Iterator[Line]:
        """Yield the term's test heading line followed by its detail lines and notes."""
        prepared, spec = row.prepared, self.specs[group.feature_name]
        statistic, rank, p = (row.cells[key] for key in ("statistic", "rank", "p_value"))
        why = "no test: a break was found on these rows" if prepared.found else ""
        untold = sum(line.words == _UNTOLD for line in values)
        test = "no test"
        if math.isfinite(p):
            chance = _p(p) if p < 0.001 else f"= {_p(p)}"
            law = f"chi2({f'{rank:.1f}'.removesuffix('.0')})"
            law = law if prepared.drawn is None else "simulated likelihood ratio"
            test = f"{law} = {statistic:,.1f}, p {chance}"
        special = group.subgroup_type == "special"
        name = group.name if group.level is None else str(group.feature_name)
        name, words = "special levels" if special else name, f"{kind}, {test}"
        yield Line("test", name, words=words, stars=_sig_stars(p), under=special)
        if kind != "line":
            curve = not values or (isinstance(spec, OrderedCategorical) and not special)
            yield from self._details(row, group, curve=curve)
        if special:
            against = "test is against the ordered levels' average; levels below use the base"
            why = _join_notes(why, against)
        yield from _notes(row, why)
        noun = "cell" if isinstance(spec, CategoricalInteraction) else "level"
        if prepared.separation_note and prepared.identified is not None:
            named = _count(len(prepared.beta) - len(prepared.identified) - untold, noun)
            yield Line(
                "note", words=f"the test leaves out {named} marked SEP, with no finite estimate"
            )
        if untold and math.isfinite(p):
            yield Line("note", words=f"the test leaves out {_count(untold, noun)} {_UNTOLD}")
        if pruned := getattr(spec, "_pruned_pairs", ()):
            yield Line("note", words=_cells_left_out(pruned))
        edit = self.fitted.fit_state.hand_edit
        if edit is not None and prepared.qualified in edit.edited_terms:
            says = "edited by hand: the test and the errors are the fit's, from before the edit"
            yield Line("note", words=says)

    def _details(self, row: SummaryRow, group: GroupSlice, *, curve: bool) -> Iterator[Line]:
        """Yield curve diagnostics (EDF, smoothing, error range) and any fit-time shape rule summary."""
        qualified, grid = row.prepared.qualified, row.prepared.grid
        lambdas = _term_lambdas(self.fitted, qualified)
        if curve or lambdas:
            said = [f"edf {row.cells['edf']:.1f}"]
            if lambdas:
                parts = {name.rpartition("#")[2]: _lambda(own) for name, own in lambdas.items()}
                each = [text if len(parts) == 1 else f"{text} ({at})" for at, text in parts.items()]
                said.append("λ " + ", ".join(each))
            if curve and grid is not None and row.why != "withheld":
                errors = self._errors(self._at(group.feature_name, grid))
                if np.isfinite(errors).all():
                    said.append(f"error {errors.min():.2g} to {errors.max():.2g}")
            yield Line("detail", words=", ".join(said))
        if self.shared is not None:
            own = self.shared.parameters[self.predictor.state.parameter_index]
            if (noise := own.noise_of(f"{self.predictor.name}:{group.name}")) is not None:
                yield Line("detail", words=noise_text(*noise))
        shape: Any = getattr(self.fitted.fit_state, "shape_fit", None)
        # Interaction shape rules are already carried in the row notes.
        for record in () if shape is None or group.interaction else shape.terms:
            if record.term == qualified:
                binds = f"{record.n_binding} of {record.n_rows} checkpoints bind"
                held = f"held to {record.rules}: {binds}"
                unmet = f"{record.rules} could not be applied"
                yield Line("detail", words=unmet if shape.unruled else held)

    # -- figures ------------------------------------------------------------------------------ #

    def _units(self, columns: ArrayLike) -> DesignRows:
        """Build one unit contrast per column index, or a zero contrast where the index is ``-1``."""
        codes, none = np.asarray(columns, dtype=np.intp), np.zeros(0, dtype=np.intp)
        return DesignRows(np.zeros((len(codes), 0)), none, (codes,), len(self.fit))

    def _at(self, name: Any, values: NDArray, base: int | None = None) -> DesignRows:
        """Build main-effect contrasts for ``name`` at ``values``, optionally differenced against ``values[base]``.

        Continuous curves include any shared contribution from ``sz`` factor smooths on the same column.
        """
        predictor = self.predictor
        design = build_feature_rows(predictor.predictor, predictor.state, name, values)
        if _level_domain(self.specs[name]) is None:
            shared = _population_columns(self.fitted, predictor.name, name, values)
            if shared is not None:
                added, parts = shared
                design += added @ parts[self.own].T
        columns = np.flatnonzero(design.any(axis=0))
        rows = DesignRows(design[:, columns], columns, (), design.shape[1])
        return rows if base is None else rows.minus(rows[base : base + 1])

    def _errors(self, rows: DesignRows) -> NDArray[np.float64]:
        """Return contrast standard errors, with ``NaN`` where an unidentifiable direction is open.

        NEON: also where a single cluster settles the contrast.
        """
        errors = contrast_errors(self.predictor.covariance)(rows)
        for direction in self.predictor.directions:
            errors = np.where(direction.open_in(rows), np.nan, errors)
        if self.shared is not None:
            own = self.shared.of(self.predictor.state.parameter_index)
            errors = np.where(own.unjudged(rows), np.nan, errors)
        return errors

    def _values(
        self,
        row: SummaryRow,
        names: Sequence[Any],
        rows: DesignRows,
        known: Mapping[int, str] = MappingProxyType({}),
        *,
        printed: int = 6,
        moved: NDArray | float = 0.0,
        counted: DesignRows | None = None,
    ) -> list[Line]:
        """Build value lines for ``rows``, using ``known`` to override error labels at given indices.

        ``moved`` adds any link-scale hand edit carried beside the coefficients. NEON: ``counted`` is
        what the degrees of freedom are read at where that is not ``rows``: a level's own column
        beside its slopes, as its clusters are counted at their averages.
        """
        errors = self._errors(rows)
        separated = rows.only(self.separated).nonzero()
        separated |= rows.only(self.on_curve).nonzero() & np.isnan(errors)
        values, fits = rows @ self.predictor.coefficients + moved, rows @ self.fit
        freedom = np.full(len(fits), np.inf)
        if self.shared is not None:
            own = np.arange(self.own.start, self.own.stop)
            freedom = _point_freedom(self.shared, own, rows if counted is None else counted, True)
        found = []
        for i, (name, value, se) in enumerate(zip(names, values, errors, strict=True)):
            why = _WITHHELD if row.why == "withheld" else _SEPARATED if separated[i] else ""
            why, behind = known.get(i, why), float(freedom[i])
            found.append(
                _value(str(name), value, se, fits[i], why, printed=printed, freedom=behind)
            )
        return found


def _notes(row: SummaryRow, first: str = "") -> list[Line]:
    """Return note lines starting with ``first``, followed by the row's printable notes."""
    texts = (first, *(text for text, printed in row.notes if printed))
    return [Line("note", words=text) for text in texts if text]


def _own(row: SummaryRow, name: str, *, under: bool) -> Line:
    """Build a value line for a single-coefficient row directly from the table's figures."""
    value, se, p = (row.cells[key] for key in ("estimate", "se", "p_value"))
    known = {"withheld": _WITHHELD, "separated": _SEPARATED}.get(row.why, "")
    found = under and bool(row.prepared.points) and not math.isfinite(p)
    # Omit z/p-values for searched change points and for a Numeric blank-row level (measured from 0).
    printed = 6 if math.isfinite(p) else 2 if found else 4
    line = _value(
        name, value, se, row.fit, known, printed=printed, under=under, freedom=row.freedom
    )
    said = line.words or ("no test: place found on these rows" if found else "")
    return replace(line, words=said)


def _value(
    name: str,
    coef: float,
    se: float,
    fit: float,
    known: str,
    *,
    printed: int,
    under: bool = True,
    freedom: float = math.inf,
) -> Line:
    """Build one value line from a coefficient, its standard error and the pre-edit fitted value.

    ``printed`` selects how many numeric columns appear: 6 (all), 4 (no z or p), or 2 (coef and se only).
    NEON: with a finite ``freedom`` the p-value and the interval are Student's t.
    """
    if known == _BASE:
        return Line("value", name, ("0",), _BASE, under=under, coef=0.0, se=0.0)
    if not known and not se > 0.0:
        known = _UNTOLD
    elif not known and coef != fit:
        known = f"by hand; the fit gave {fit:.4f}, error {se:.4f}"
    # Snap rounding dust well below both the error and 1e-12 to 0 (both guards keep separated levels intact).
    at = 0.0 if abs(coef) < min(1e-9 * se, 1e-12) else coef
    figures, stars = [_format_ascii_number(at, decimals=4, width=10)], ""
    if not known:
        figures.append(_format_ascii_number(se, decimals=4, width=10))
        if printed > 2:
            p, reach = math.erfc(abs(at / se) / math.sqrt(2.0)), _Z95
            if math.isfinite(freedom):
                p, reach = _block_tail((at / se) ** 2, 1.0, freedom), critical_value(0.05, freedom)
            ends = (at - reach * se, at + reach * se)
            figures += ["", ""] if printed == 4 else [f"{at / se:.2f}", _p(p)]
            figures += [_format_ascii_number(end, decimals=3, width=9) for end in ends]
            stars = "" if printed == 4 else _sig_stars(p)
    return Line("value", name, tuple(figures), known, stars, under, float(coef), float(se))


def _known(spec: Any) -> dict[int, str]:
    """Map the base level and any zero-row levels of ``spec`` to their status labels."""
    levels = _level_domain(spec) or ()
    empty = dict.fromkeys(np.flatnonzero(levels_without_rows(spec)).tolist(), _EMPTY)
    return {**empty, levels.index(spec._base_level): _BASE}


# -- words ----------------------------------------------------------------------------------- #


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def _cell(pair: Sequence[Any]) -> str:
    return ", ".join(repr(str(level)) if ", " in str(level) else str(level) for level in pair)


def _cells_left_out(cells: Sequence[Any]) -> str:
    """Format a note listing interaction cells omitted from the fit (up to three named)."""
    names = "; ".join(_cell(pair) for pair in cells[:3])
    more = f" and {len(cells) - 3:,} more" if len(cells) > 3 else ""
    has, reads = ("has", "is") if len(cells) == 1 else ("have", "are")
    return f"{_count(len(cells), 'cell')} {has} no coefficient and {reads} read as 0: {names}{more}"


def _lambda(value: float) -> str:
    if value == 0.0 or 1e-3 <= value < 1e6:
        return f"{value:,.0f}" if value >= 100 else f"{value:.2g}"
    return f"{value:.1e}"


def _in_words(name: str) -> str:
    """Format a family label for the summary heading.

    Splits camel-case names and strips trailing ``LS``/``LSS``; short labels
    such as ``ZIP(tied=True)`` pass through unchanged.
    """
    name = re.sub(r"LSS?$", "", name)
    return re.sub(r"(?<=[a-z])[A-Z]", lambda capital: f" {capital[0].lower()}", name)


def _meaning(spec: Any) -> str:
    """Return the family's parameter description, appending the spread direction when declared."""
    says = spec.description or f"{spec.name}."
    if spec.raising in ("widens", "narrows"):
        says += f" A positive coefficient raises {spec.name}, which {spec.raising} the spread."
    return says


# -- drawing --------------------------------------------------------------------------------- #


def _text(report: SummaryReport) -> str:
    """Render ``report`` as a boxed text table, 80 characters wide unless figures need more."""
    lines = [line for parameter in report.parameters for line in parameter.lines]
    drawn, heads = [line.figures for line in lines], [head.format(report.law) for head in _HEADS]
    widths = [
        max([len(head), *(len(figures[i]) for figures in drawn if len(figures) > i)]) + 2
        for i, head in enumerate(heads)
    ]
    longest = max([14, *(len(line.name) + 2 * line.under for line in lines)])
    name = min(longest, max(72 - sum(widths), 14))
    needed = name + sum(widths) + 4
    width = max(needed, 2 * max(len(a + b) for a, b in report.heading) + 14, 76)
    spare = width - needed
    widths = [own + min(spare // 6, 2) for own in widths]
    name = width - sum(widths) - 4 if spare < 12 else name
    out: list[str] = []

    def bar(ends: str, title: str = "") -> None:
        out.append(ends[0] + (f" {title} " if title else "").center(width + 2, "═") + ends[1])

    def row(text: str) -> None:
        out.append(f"║ {text:<{width}} ║")

    def wrapped(text: str, indent: int = 0) -> None:
        pad = " " * indent
        for part in textwrap.wrap(text, width, initial_indent=pad, subsequent_indent=pad):
            row(part)

    def columns(figures: Sequence[str]) -> str:
        return "".join(f"{text:>{own}}" for text, own in zip(figures, widths))

    def draw(line: Line) -> None:
        label, figures = "  " * line.under + line.name, columns(line.figures)
        if len(label) > name:  # Print long labels on their own line above the figures.
            wrapped(line.name, 2 * line.under)
            label = ""
        said = f"[{line.words}] {line.stars}".rstrip() if line.kind == "test" else line.words
        gap = f"  {said}".rjust(widths[len(line.figures)]) if figures and said else f" {said}"
        start = f"{label:<{name}}{figures}"
        if len(start + gap) <= width:
            return row(f"{start}{gap}" if said else f"{start} {line.stars}")
        if start.strip():  # Wrap trailing text below when it does not fit beside the figures.
            row(start)
        wrapped(said, name + 2 if figures else 4)

    bar("╔╗", "SuperLSS Results")
    half = (width - 4) // 2
    for pair in zip(report.heading[::2], report.heading[1::2], strict=True):
        row("    ".join(f"{a + ':' if a else '':<{half - len(b)}}{b}" for a, b in pair))
    for text in report.warnings:
        wrapped(text)
    bar("╠╣")
    row(f"{'Term':<{name}}{columns(heads)} Sig")
    for parameter in report.parameters:
        bar("╠╣", f"{parameter.name}: {parameter.facts}")
        wrapped(parameter.meaning)
        for line in parameter.lines:
            if line.kind in ("detail", "note"):
                wrapped(line.words, name + 2 if line.kind == "detail" else 4)
            else:
                draw(line)
    bar("╚╝")
    return "\n".join([*out, *textwrap.wrap(report.foot, width + 2)])


_STYLE = """<style>
.sg-lss{font-size:13px;line-height:1.5;max-width:820px}
.sg-lss dl{display:grid;grid-template-columns:repeat(2,1fr);gap:2px 36px;margin:0 0 12px}
.sg-lss dl div{display:flex;justify-content:space-between;gap:12px}
.sg-lss dt,.sg-lss .m{opacity:.65;font-weight:400} .sg-lss dd{margin:0}
.sg-lss table{border-collapse:collapse;table-layout:fixed;width:100%;margin:0;font-variant-numeric:tabular-nums}
.sg-lss td,.sg-lss th{padding:2px 8px;text-align:right;vertical-align:top;border:0;background:none;overflow-wrap:anywhere}
.sg-lss td:first-child,.sg-lss th:first-child,.sg-lss .w{text-align:left}
.sg-lss th{font-weight:500;opacity:.65} .sg-lss .p td{padding-top:16px;border-bottom:1px solid currentColor}
.sg-lss b{font-weight:600} .sg-lss .p b{font-size:15px;margin-right:10px} .sg-lss .t td{padding-top:8px;border-top:1px solid rgba(128,128,128,.35)}
.sg-lss .l td:first-child{padding-left:24px} .sg-lss .f{padding:0}
.sg-lss .g{text-align:left;font-family:monospace;white-space:nowrap} .sg-lss summary{cursor:pointer;padding:2px 24px}
.sg-lss .warn{border-left:3px solid #c60;padding:2px 10px;margin:0 0 10px} .sg-lss small{font-size:12px}
</style>"""
_TABLE = (
    "<table><colgroup><col style='width:28%'>"
    + "<col style='width:11%'>" * 6
    + "<col style='width:6%'></colgroup>"
)


def _html(report: SummaryReport) -> str:
    """Render ``report`` as a self-contained HTML table with inline styles."""
    pairs = "".join(
        f"<div><dt>{escape(a)}</dt><dd>{escape(b)}</dd></div>" for a, b in report.heading
    )
    out = [_STYLE, f"<div class='sg-lss'><dl>{pairs}</dl>"]
    out += [f"<div class='warn'>{escape(text)}</div>" for text in report.warnings]
    heads = ("Term", "coef", "std err", report.law, "p", "2.5%", "97.5%", "")
    out.append(f"{_TABLE}<tr>{''.join(f'<th>{head}</th>' for head in heads)}</tr>")
    for parameter in report.parameters:
        name, says = parameter.name, f"{parameter.facts}. {parameter.meaning}"
        out.append(
            f"<tr class='p'><td colspan='8'><b>{escape(name)}</b><span class='m'>{escape(says)}</span></td></tr>"
        )
        for under, lines in groupby(parameter.lines, lambda own: own.kind == "value" and own.under):
            rows = [_html_row(line) for line in lines]
            if under and len(rows) > _FOLD:
                show = f"<details><summary>show {len(rows):,} lines</summary>{_TABLE}"
                rows = [
                    f"<tr><td colspan='8' class='f'>{show}",
                    *rows,
                    "</table></details></td></tr>",
                ]
            out += rows
    out.append("</table>")
    out += [f"<p class='m'><small>{escape(report.foot)}</small></p>"] if report.foot else []
    return "\n".join([*out, "</div>"])


def _html_row(line: Line) -> str:
    said = "base level" if line.words == _BASE else escape(line.words)
    if line.kind == "note":
        return f"<tr class='l'><td colspan='8' class='m'><small>{said}</small></td></tr>"
    if line.kind == "detail":
        return f"<tr><td></td><td colspan='7' class='w m'><small>{said}</small></td></tr>"
    test, left = line.kind == "test", 6 - len(line.figures)
    name = escape(line.name) if line.under and not test else f"<b>{escape(line.name)}</b>"
    cells = "".join(f"<td>{escape(text)}</td>" for text in line.figures)
    cells += f"<td colspan='{left}' class='{'w' if test else 'w m'}'>{said}</td>" if left else ""
    row = " ".join(["t"] * (test or not line.under) + ["l"] * line.under)
    return f"<tr class='{row}'><td>{name}</td>{cells}<td class='g'>{line.stars}</td></tr>"
