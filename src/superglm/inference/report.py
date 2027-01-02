"""Model check tables and findings for ``SuperGLM.report`` and ``SuperLSS.report``.

``build`` assembles a ``Report`` from ``Forecast``, quantile residuals and ``explain()``.
Not here: group ranges (``inference.ranges``), what ``Report.about`` holds
(``inference.report_about``) and HTML/plots (``plotting.report``).
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import scipy.spatial  # noqa: F401  Before scipy.stats (test_import_compat.py).
from numpy.typing import NDArray
from scipy import stats

from superglm._frame import EagerFrame, as_eager_frame
from superglm.distributional import offsets as declared
from superglm.distributional.posterior import _single_parameter
from superglm.distributional.prediction_design import _required_columns
from superglm.distributional.predictor import on_fitted_axis
from superglm.distributional.residuals import _sample_residuals
from superglm.distributions import Binomial
from superglm.evaluation._law import row_law
from superglm.evaluation.forecast import Forecast, _exposure, _weights
from superglm.evaluation.paired import _labels
from superglm.inference.checks import _groups, glm_residual_rows
from superglm.inference.explanation import Explanation, as_number, described, held_terms, label
from superglm.inference.ranges import Ranges
from superglm.inference.report_about import _about, _against, _lead, _used_in_fit, many
from superglm.offset_diagnostics import offset_check
from superglm.offset_input import offset_frame
from superglm.solvers.dispersion import model_weight_semantics

OVER, WITHIN, EITHER = "over your limit", "within your limit", "could be either"
PERCENT, IN_100 = "%", "in 100"
_LIMIT = {PERCENT: "{:g}% on averages", IN_100: "{:g} in 100 on chances"}

#: Fraction of the overall mean below which a group's predicted average is near 0 (own units).
_NEAR_ZERO = 1e-3
#: Fraction of the overall mean within which a prediction below 0 is a 0 but for rounding.
_ROUNDED_ZERO = 1e-9
#: Relative gap within which two predicted rates are one: ``y / exp(log(e))`` errs by about 1e-15.
_ONE_RATE = 1e-10
#: Minimum observed or expected zero rate for the Zeros check to run.
_MANY_ZEROS = 0.01
#: Maximum rows passed to ``explain()`` for the overview plot.
_MOST_DRAWN = 20_000

_FOUND = {
    "Averages": "{where}: {found} on average ({due} predicted).",
    "Spread": "{where}: {found} in 100 rows fell in the middle half of their predicted range "
    "({due} in 100 expected).",
    "Surprises": "{where}: {found} in 100 rows fell in the outer 1% of their predicted range "
    "({due} in 100 expected; {hits:,.0f} in total, {low:,.0f} on the low side).",
    "Zeros": "{where}: {found} in 100 outcomes were 0 ({due} in 100 expected).",
}
_NONE_OFF = "No group is clearly off{but}."
_BUT_HELD = ", apart from any under Held by choice"
_NEAR_ZERO_CHECK = ", predicted near 0"
_SLOPE_CHECK = "The offset's slope"
_SLOPE = "Held at 1; these rows give a slope of {:.2f} (range treats rows as unrelated)."
_NO_RANGE = (
    "No range for {blank:,} of {all:,} groups: too few rows or sets of related rows "
    "(or one dominates), or outcomes or misses do not vary."
)
_YES_NO = "A yes/no outcome has no spread or surprises beyond its average."
_NO_CLUSTERS = (
    "Ranges treat rows as unrelated and can be too narrow, so filled dots can appear too easily. "
    "Pass clusters= to say which rows belong together, or clusters=False if none do."
)
_NO_ANSWER = " Without that, there is no answer against your limits."
_OWN_UNITS = (
    "Your percentage limit on averages does not apply where outcomes or predictions are below 0, "
    "or a group's predicted average is near 0."
)
_NOT_CONVERGED = "The fit did not converge: read this report with that in mind."
_TRAINING = "These rows were used in the fit, so checks tend to look better here than on new rows."
_THINNED = "Spread and surprises sample {read:,} of the {all:,} rows the weights stand for."
_FRACTIONS = "Frequency weights that are not whole numbers cannot be counted as rows."
_BOUNDED = (
    "A model here was fitted with truncated or censored rows; this report reads every row as "
    "complete."
)
_NO_WEIGHT = "This row has weight 0, so the report leaves it out."
_LUCK = (
    "A check's 5-in-100 chance of a false dot (averages and by prediction together) is shared by "
    "{groups}, so a right model shows a filled dot here in at most about {reports} reports in 100."
)


@dataclass(frozen=True, eq=False)
class Report:
    """Model check tables, notes and HTML/JSON export returned by ``report()``.

    Attributes
    ----------
    findings : DataFrame
        One row per check, worst first. ``clear`` marks a 95% range excluding zero; with none
        clear, ``size`` is ``NaN`` and ``low``..``high`` span all checked groups' ranges.
        ``unit`` is ``"%"``, ``"in 100"``, or ``""`` (outcome's units).
    groups : DataFrame
        Every check in every group (``found``, ``due``, ``size``, ``low``, ``high``).
    held : DataFrame
        Parts held by choice, with misses and ranges (never judged against limits).
    not_checked : DataFrame
        Checks, rows or ranges that could not run, and why.
    notes : tuple of str
        Caveats and warnings to read before the findings.
    about : dict
        Keys ``"lead"`` (summary), ``"luck"`` (how often a right model shows a filled dot),
        ``"about"`` (metadata) and ``"against"`` (comparison).
    """

    findings: pd.DataFrame
    groups: pd.DataFrame = field(repr=False)
    held: pd.DataFrame
    not_checked: pd.DataFrame
    notes: tuple[str, ...]
    about: dict[str, Any]
    _pictures: Sequence[tuple[str, str, str, Any]] = field(repr=False)

    def to_json(self) -> dict[str, Any]:
        """Return all table numbers, notes and text sections, JSON-ready (``None`` for missing)."""
        tables = ("findings", "groups", "held", "not_checked")
        said = {title: numbers for title, _, _, numbers in self._pictures if numbers is not None}
        return {"schema_version": 1, **self.about, "notes": list(self.notes), "sections": said} | {
            name: json.loads(getattr(self, name).to_json(orient="records", double_precision=15))
            for name in tables
        }

    def save(self, path: str | Path, *, title: str = "Model report") -> Path:
        """Write the report to ``path`` as a self-contained HTML file."""
        from superglm.plotting.report import page

        Path(path).write_text(page(self, title), encoding="utf-8")
        return Path(path)

    def _repr_html_(self) -> str:
        from superglm.plotting.report import page_one

        return page_one(self, "Model report")


@dataclass(frozen=True)
class _Asked:
    """Rows with weight above 0 and collectors for one ``report()`` call.

    ``frame`` is ``X`` as read, ``given`` is ``predict()``'s offset kwarg, ``offsets`` holds
    each parameter's whole offset, and ``copies`` counts equal rows per row (if ``whole``).
    """

    model: Any
    X: Any
    frame: EagerFrame
    y: NDArray
    given: dict[str, Any]
    own: dict[str, Any]
    exposure: NDArray | None
    clusters: NDArray | None
    seed: int
    copies: NDArray
    whole: bool
    offsets: dict[str, NDArray]
    parameters: list[tuple[Any, ...]]
    columns: tuple[Any, ...]
    missing: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def attempt(self, check: str, read: Callable[..., Any], *args: Any, **given: Any) -> Any:
        """Call ``read``, or record in ``missing`` why it does not apply and return ``None``."""
        try:
            return read(*args, **given)
        except (ValueError, TypeError, RuntimeError) as why:
            self.missing.append({"check": check, "why": why})
            return None

    def explain(self, rows: NDArray[np.intp]) -> Explanation:
        """Explain rows at positions ``rows`` against ``reference_row(X)`` and median offsets."""

        def each(take: Callable[[NDArray], Any], given: Any) -> Any:
            if isinstance(given, Mapping):
                return {name: each(take, one) for name, one in given.items()}
            return None if given is None else take(given)

        its = each(lambda one: one[rows], self.given)
        middle = each(lambda one: float(np.median(one)), self.given)
        its |= {f"reference_{name}": value for name, value in middle.items()}
        frame, usual = as_eager_frame(self.X).take_rows(rows), self.model.reference_row(self.X)
        return self.model.explain(frame, reference=usual, **its)


def _places(asked: _Asked) -> tuple[NDArray, NDArray]:
    """Return ``(row, place)`` in each row's predicted law (samples 100,000 for many copies)."""
    model, its = asked.model, {"seed": asked.seed, **asked.own}
    if "offset" in its:
        rows = glm_residual_rows(model, asked.X, asked.y, **its)
        return rows.index, rows.pit
    found = model.residual_set(asked.X, asked.y, **its)
    if found.weight_semantics != "frequency":
        return np.arange(len(asked.y)), found.pit
    sample = _sample_residuals(found, seed=asked.seed)
    return sample.rows, sample.pit


def _zero_chance(asked: _Asked) -> NDArray | None:
    """Return per-row zero chances, or ``None`` if rare (continuous laws need 0 > 2x next)."""
    if not asked.whole:
        raise ValueError(_FRACTIONS)
    law, copies = row_law(asked.model, asked.X, asked.y, **asked.own), asked.copies
    came = law.response == 0.0
    chance = law.cdf(0.0, np.arange(len(came))) if law.support_lower >= 0.0 else 0.0 * came
    others = np.bincount(np.unique(law.response[~came], return_inverse=True)[1], copies[~came])
    apart = np.any(chance > 0.0) or copies[came].sum() > 2 * others.max(initial=0)
    share = max(np.average(each, weights=copies) for each in (came, chance))
    return chance if apart and share >= _MANY_ZEROS else None


def _cut(
    raw: NDArray, axis: NDArray | None, mass: NDArray, say: Callable[[Any], str]
) -> tuple[NDArray, list[str]]:
    """Return group codes and labels: up to ten bins of ``axis``, or levels of ``raw``."""
    found = _groups(raw.astype(object) if axis is None else axis, mass, 10, "an input")
    if axis is None:
        return found.codes, cast(list, found.labels)
    order = np.lexsort((axis, found.codes))
    last = np.cumsum(np.bincount(found.codes)) - 1
    ends = [*zip(raw[order[np.r_[0, last[:-1] + 1]]], raw[order[last]], strict=True)]

    names, figures = [], 3
    while len({*names}) < len(ends):  # As many figures as tell the bins apart.
        names = [" to ".join(dict.fromkeys(map(say, pair))) for pair in ends]
        figures += 1
        say = partial(_figures, figures)
    return found.codes, names


def _figures(figures: int, value: Any) -> str:
    return "blank" if pd.isna(value) else f"{value:,.{figures}g}"


def _cuts(asked: _Asked, mean: NDArray | None) -> tuple[pd.DataFrame, list[NDArray]]:
    """Return every group's name, and its codes per cut: all rows, each input, ``mean``."""
    from superglm.plotting.explanation import _number, _value

    frame, copies, read = asked.frame, asked.copies, [part[-1] for part in asked.parameters]
    cuts = [("all", "", np.zeros(len(copies), dtype=np.intp), ["All rows"])]
    for name in _required_columns(read):
        raw = np.asarray(frame.column_array(name))
        axis = on_fitted_axis(read, name, raw) if as_number(read, frame, name) else None
        cuts.append(("input", str(label((name,))), *_cut(raw, axis, copies, _value)))
    if mean is not None:
        order, alike = np.argsort(mean), np.zeros(len(mean))
        ranked = mean[order]
        alike[order[1:]] = np.cumsum(np.diff(ranked) > _ONE_RATE * np.abs(ranked[1:]))
        cuts.append(("prediction", "", *_cut(mean, alike, copies, _number)))
    names = [(kind, name, text) for kind, name, _, texts in cuts for text in texts]
    return pd.DataFrame(names, columns=["kind", "input", "group"]), [cut[2] for cut in cuts]


def _averages(
    names: pd.DataFrame, ranges: Ranges, y: NDArray, mean: NDArray, weight: NDArray, chance: bool
) -> pd.DataFrame:
    """Return weighted group averages and ranges; ``chance`` keeps upper ends at or below 1.

    Uses own units where any outcome or prediction is below 0, or a group's average is near 0.
    """
    actual, expected, mass = weight * y, weight * mean, ranges.total(weight)
    found, due = ranges.total(actual) / mass, ranges.total(expected) / mass
    percent = bool(y.min() >= 0.0 and mean.min() >= -_ROUNDED_ZERO * due[0])  # First: all rows.
    own = (due <= _NEAR_ZERO * due[0]) | (not percent)
    ratio, low, high = ranges.averages(actual, expected, never_below_zero=True)
    plain = np.zeros((3, len(due)))
    if own.any():
        plain = ranges.averages(actual - expected, weight, never_below_zero=False)
    high = np.minimum(high, 1.0 / due if chance else np.inf)
    ends = zip(plain, (ratio, low, high), strict=True)
    size, low, high = (np.where(own, one, 100.0 * (end - 1.0)) for one, end in ends)
    first = [y[np.unique(code, return_index=True)[1]] for code in ranges.codes]
    vary = [np.bincount(c, y != one[c]) for c, one in zip(ranges.codes, first, strict=True)]
    low, high = (np.where(np.concatenate(vary) > 0, end, np.nan) for end in (low, high))
    check = np.where(names["kind"] == "prediction", "By prediction", "Averages").astype(object)
    check += np.where(own & percent, _NEAR_ZERO_CHECK, "")
    told = {"found": found, "due": due, "size": size, "low": low, "high": high}
    rows = ranges.rows.astype(np.int64)
    return names.assign(rows=rows, check=check, **told, unit=np.where(own, "", PERCENT))


def _shares(
    names: pd.DataFrame, ranges: Ranges, check: str, hits: NDArray, chance: Any, low_side: Any
) -> pd.DataFrame:
    """Return counts per 100 rows of ``hits`` among each row's copies, against ``chance``."""
    due = ranges.total(ranges.copies * 100.0 * chance) / ranges.rows
    found, low, high = (100.0 * end for end in ranges.shares(hits))
    told = {"found": found, "due": due, "size": found - due, "low": low - due, "high": high - due}
    told["rows"] = ranges.rows.astype(np.int64)
    return names.assign(check=check, **told, unit=IN_100, low_side=low_side)


def _worst(part: pd.DataFrame, limit: float | None, but: str) -> dict[str, Any]:
    """Summarise one check's groups into one finding, picking the group furthest past zero."""
    from superglm.plotting.explanation import _number

    near = np.maximum(part["low"], -part["high"]).fillna(-np.inf)
    off, check = int((near > 0.0).sum()), part["check"].iloc[0]
    line = {"check": check, "clear": off > 0, "unit": part["unit"].iloc[0], "limit": limit}
    line |= {"answer": "", "near": max(0.0, near.max())}
    if limit is not None:
        inside = (part["low"] >= -limit) & (part["high"] <= limit)
        line["answer"] = OVER if near.max() > limit else WITHIN if inside.all() else EITHER
    if not off:
        ends = {"size": np.nan, "low": part["low"].min(), "high": part["high"].max()}
        return line | ends | {"finding": _NONE_OFF.format(but=but)}
    row = part.loc[near.idxmax()]
    where = {"all": "All rows", "prediction": f"Rows predicted {row['group']}"}
    words = {"where": where.get(row["kind"], f"{row['input']} {row['group']}")}
    words |= {"found": _number(row["found"]), "due": _number(row["due"])}
    hits, low = row["found"] * row["rows"] / 100.0, row.get("low_side", np.nan)
    said = _FOUND.get(check, _FOUND["Averages"]).format(**words, hits=hits, low=low)
    whole = part.loc[part["kind"] == "all", "found"]
    if row["kind"] != "all" and row["unit"] == IN_100 and len(whole):
        said += f" Over all rows: {_number(whole.iloc[0])} in 100."
    if off > 1:
        said += f" {off - 1:,} other group{'s are' if off > 2 else ' is'} off too."
    return line | row[["size", "low", "high"]].to_dict() | {"finding": said}


def _lines(table: pd.DataFrame, limits: Mapping[str, Any], partly: set[str]) -> pd.DataFrame:
    """Return findings sorted worst first; ``partly`` names checks with groups held by choice."""
    found = []
    for check, part in table.groupby("check", sort=False):
        if part["low"].notna().any():
            but = _BUT_HELD if check in partly else ""
            found.append(_worst(part, limits.get(part["unit"].iloc[0]), but))
    units = (PERCENT, "", IN_100)
    found.sort(
        key=lambda f: (f["answer"] != OVER, not f["clear"], units.index(f["unit"]), -f["near"])
    )
    columns = ["check", "clear", "finding", "size", "low", "high", "unit", "limit", "answer"]
    return pd.DataFrame(found, columns=columns).astype({"clear": bool, "limit": float})


def _held(asked: _Asked, table: pd.DataFrame) -> tuple[pd.DataFrame, NDArray[np.bool_]]:
    """Return held parts with their misses (offset via ``offset_check``) and the rows of ``table`` held.

    A part held on another parameter than the mean leaves averages and zeros to be judged.
    """
    found, its, pairs, parts = [], np.zeros(len(table), dtype=bool), {}, []
    law = table["check"].isin(("Spread", "Surprises")).to_numpy()
    model, glm = asked.model, "offset" in asked.own
    edited = (getattr(model, "_editor_edits", None) or {}).get("terms", ()) if glm else ()
    edited = edited if glm else model._hand_edited_terms
    mean = None if glm else _single_parameter(model.family, "mean")
    for at, (name, said, _, column, predictor) in enumerate(asked.parameters):
        its_held = held_terms(predictor, edited, column if name in asked.offsets else None, pairs)
        parts += [(name, said, mean in (None, at), *one) for one in its_held.items() if one[1]]
    for name, said, averages, key, reason in parts:
        line: dict[str, Any] = {"part": str(label(key)), "parameter": said, "reason": reason}
        if reason != "offset":
            own = table["input"].isin([str(label((name,))) for name in key])
            own = own.to_numpy() & (law | averages)
            its |= own
            lines = _lines(table[own], {}, set()).to_dict("records")
            found += [line | one for one in lines or [{}]]
            continue
        given = asked.own | ({} if glm else {"parameter": name})
        slope = asked.attempt(_SLOPE_CHECK, offset_check, model, asked.X, asked.y, **given)
        if slope is not None and not np.isfinite(slope.slope_se):
            asked.missing.append({"check": _SLOPE_CHECK, "why": slope.notes[-1]})
        elif slope is not None:
            half, miss = stats.norm.isf(0.025) * slope.slope_se, slope.slope - 1.0
            line |= {"size": miss, "low": miss - half, "high": miss + half, "unit": ""}
            line |= {"clear": bool(abs(miss) > half), "finding": _SLOPE.format(slope.slope)}
        found.append(line)
    columns = "part parameter reason check clear finding size low high unit".split()
    held = pd.DataFrame(found, columns=columns)
    return held.fillna({"check": "", "clear": False, "finding": "", "unit": ""}), its


def _limits(average: float | None, chance: float | None) -> dict[str, float]:
    """Convert positive finite fractional limits to per-100 units keyed by unit."""
    given = {PERCENT: average, IN_100: chance}
    limits = {unit: 100.0 * float(value) for unit, value in given.items() if value is not None}
    if not all(0.0 < value < np.inf for value in limits.values()):
        raise ValueError("Limits must be finite and above 0, e.g. average_limit=0.05 for 5%.")
    return limits


def _luck(table: pd.DataFrame, averages: int) -> str:
    """Return how often a right model shows a filled dot; ``averages`` groups share the averages' 5%."""
    chances = table[table["unit"] == IN_100].groupby("check")["low"]
    groups = [averages, *chances.size()[chances.count() > 0]]
    if not (groups := [int(one) for one in groups if one]):
        return ""
    few = f"{min(groups):,} to " * (min(groups) < max(groups))
    return _LUCK.format(groups=few + many(max(groups), "group"), reports=5 * len(groups))


def _checked(asked: _Asked) -> tuple[pd.DataFrame, Forecast | None, int]:
    """Return ``(groups, forecast, averages_sharing)``; re-raises unless ``NotImplementedError``."""
    missing, attempt, rows = asked.missing, asked.attempt, (asked.model, asked.X, asked.y)
    chance, placed = isinstance(getattr(asked.model, "_distribution", None), Binomial), None
    told = attempt("Averages", Forecast.from_model, *rows, exposure=asked.exposure, **asked.own)
    if chance and np.isin(asked.y, (0, 1)).all():
        missing.append({"check": "Spread and surprises", "why": _YES_NO})
    else:
        placed = attempt("Spread and surprises", _places, asked)
    if told is None and placed is None:
        if not isinstance(missing[0]["why"], NotImplementedError):
            raise missing[0]["why"]
        return pd.DataFrame(columns=["input", "check", "low", "unit"]), None, 0
    n, stands, tables, sharing = len(asked.y), int(asked.copies.sum()), [], 0
    cluster = None if asked.clusters is None else pd.factorize(asked.clusters)[0]
    names, codes = _cuts(asked, None if told is None else told.mean)
    if placed is not None:
        at, place = placed
        ranges = Ranges(codes, cluster, np.bincount(at, minlength=n))

        def hits(mask: NDArray) -> NDArray:
            return np.bincount(at[mask], minlength=n)

        middle, low, high = (place > 0.25) & (place < 0.75), place < 0.005, place > 0.995
        tables.append(_shares(names, ranges, "Spread", hits(middle), 0.5, np.nan))
        low_side = ranges.total(hits(low))
        tables.append(_shares(names, ranges, "Surprises", hits(low | high), 0.01, low_side))
        if asked.whole and len(at) < stands:
            asked.notes.append(_THINNED.format(read=len(at), all=stands))
    if told is not None:
        ranges = Ranges(codes, cluster, asked.copies if asked.whole else None)
        tables.insert(0, _averages(names, ranges, told.response, told.mean, told.weight, chance))
        sharing = ranges.sharing
        before, zeros = len(missing), asked.copies * (told.response == 0.0)
        if placed is not None and (zero := attempt("Zeros", _zero_chance, asked)) is not None:
            tables.append(_shares(names, ranges, "Zeros", zeros, zero, np.nan))
        elif not zeros.any():
            del missing[before:]  # No zeros came, so nobody asked.
    table = pd.concat(tables, ignore_index=True)
    for check, blank in table["low"].isna().groupby(table["check"], sort=False):
        if blank.any():
            why = _NO_RANGE.format(blank=int(blank.sum()), all=len(blank))
            missing.append({"check": check, "why": why})
    return table, told, sharing


def build(
    model: Any,
    X: Any,
    y: Any,
    own: dict[str, Any],
    given: tuple[float | None, float | None],
    against: Any,
    clusters: Any,
    exposure: Any,
    held_out: bool,
    rows: Sequence[int],
    seed: int,
) -> Report:
    """Build a ``Report`` for either ``SuperGLM`` or ``SuperLSS``."""
    from superglm.plotting.report import pictures

    frame, limits, y = as_eager_frame(X), _limits(*given), np.asarray(y)
    if y.shape[:1] != (n := len(frame),):
        raise ValueError(f"y must hold one outcome per row of X ({n}).")
    if out := [row for row in rows if not 0 <= row < n]:
        raise ValueError(f"rows= takes positions in X, 0 to {n - 1}; got {out}.")
    weight, glm, parameters = own["sample_weight"], "offset" in own, described(model)
    weight = None if weight is None else _weights(weight, n, "prior")
    kept = np.arange(n) if weight is None else np.flatnonzero(weight)
    at: Any = SimpleNamespace(n_input=n, positions=kept)
    labels = None if clusters is None or clusters is False else _labels("clusters", clusters, X, at)
    if isinstance(exposure, str):
        frame.require_columns((exposure,))
        exposure = frame.column_array(exposure)
    exposure = _exposure(exposure, n, kept)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", UserWarning)
        columns = (*_required_columns([part[-1] for part in parameters]),)
        templates = [SimpleNamespace(name="mean", offset=None)]
        templates = templates if glm else model._require_fitted().fit_state.predictor_templates
        columns = tuple(dict.fromkeys(columns + declared.offset_columns(templates)))
        offered = own.get("offsets") if own.get("offset") is None else {"mean": own["offset"]}
        taken = declared.take_prediction_replacements(templates, frame, offered, kept)
        every = declared.prediction_offsets(templates, frame, offered, positions=kept)
        used_by = [t.name for t in templates if declared.sources_of(t) or t.name in (taken or ())]
        offsets = {name: every[name] for name in used_by}
        mine = {"offset": offsets.get("mean")} if glm else {"offsets": taken}
        every = np.bincount(kept, offsets["mean"], n) if glm and offsets else None
        read = as_eager_frame(offset_frame(model, X, every)) if glm else frame
        used = _used_in_fit(model, read, y, columns)
        if len(kept) < n:
            X, read = frame.take_rows(kept), as_eager_frame(read.take_rows(kept))
        exposure, weight = (None if one is None else one[kept] for one in (exposure, weight))
        y, its = y[kept], {"sample_weight": weight, **mine}
        counts = (model_weight_semantics(model) if glm else model.weight_semantics) == "frequency"
        copies = np.ones(len(kept)) if weight is None or not counts else weight
        whole = bool(np.all(copies == np.rint(copies)))
        asked = _Asked(
            *(model, X, read, y, mine, its, exposure, labels, seed),
            *(copies, whole, offsets, parameters, columns),
        )
        table, told, sharing = _checked(asked)
        stated = ", ".join(_LIMIT[unit].format(value) for unit, value in limits.items())
        if clusters is None:
            asked.notes.insert(0, _NO_CLUSTERS + _NO_ANSWER * bool(limits))
            limits = {}
        if PERCENT in limits and "" in set(table["unit"]):
            asked.notes.append(_OWN_UNITS)
        held, its = _held(asked, table)
        findings = _lines(table[~its], limits, set(table.loc[its, "check"]))
        versus = None if against is None else (asked, against, told, kept, n)
        found = versus and asked.attempt("Against the current model", _against, *versus)
        compared, gap = found or (None, None)
        where = "the rows of the fit" if used else "held out of the fit, as stated"
        checked = many(len(kept), "row")
        checked += f" of {n:,} (with weight above 0)" * (len(kept) < n)
        if asked.whole and (stands := int(asked.copies.sum())) > len(kept):
            checked += f", standing for {stands:,}"
        checked += f", {where if used or held_out else 'used in the fit, as stated'}"
        related = clusters if isinstance(clusters, str) else "labels given"
        related = "not stated" if clusters is None else "none" if clusters is False else related
        said = {"Checked on": checked, "Rows that belong together": related}
        about = _about(asked, **said, Limits=stated or "none given", Seed=str(seed))
    places = {row: int(np.searchsorted(kept, row)) for row in rows if row in kept}
    left = [{"check": f"Row {row:,}", "why": _NO_WEIGHT} for row in rows if row not in places]
    some = np.sort(np.random.default_rng(seed).permutation(len(kept))[:_MOST_DRAWN])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Each picture carries its own notes.
        drawn = pictures(asked, some, compared, places)
    if about["Fit converged"] == "no":
        asked.notes.insert(0, _NOT_CONVERGED)
    if used or not held_out:
        asked.notes.append(_TRAINING)
    warned, bounded = (str(one.message) for one in caught), "every row it is given as complete"
    warned = [_BOUNDED if bounded in one else one for one in warned]
    missing = pd.DataFrame(asked.missing + left, columns=["check", "why"]).astype(str)
    lead = {"lead": _lead(checked, findings, gap), "luck": _luck(table, sharing)}
    return Report(
        findings=findings,
        groups=table,
        held=held,
        not_checked=missing.drop_duplicates(),
        notes=tuple(dict.fromkeys([*asked.notes, *warned])),
        about={**lead, "about": about, "against": gap},
        _pictures=drawn,
    )
