"""What the distribution panel draws one feature from.

The panel shows, for each row of one feature, the predicted
distribution with every other column at the reference row (a numeric column at
its median, any other at its most frequent level; ``LSSModelView.reference_row``)
and every offset at zero, whatever the training rows carry: one unit of exposure
for a model whose offset is log exposure. A numeric feature gets ``N_ROWS`` evenly
spaced values over its training range for the ridges and ``N_COLUMNS`` for the
density fan. A categorical feature gets one row per level, the ``MAX_LEVELS`` with
the most exposure when there are more, and its fan columns are those rows.

The payload carries each parameter's link-scale predictor, for the fitted model
and for the edited one, in ``parameter_names_`` order, together with the link
that maps it to the family's natural parameter. For a few families on their
default links, the fast paths (``_FAST_PATHS``, the only place the editor names a
family), the browser rebuilds every law from those, so a dragged curve redraws
without a request. Any other family with a cdf and a quantile is drawn from
``laws``: tables of each row's and fan column's law, made from the family's own
maths (:mod:`superglm.editor.lss.laws`), for the fitted model and, when it
differs, the edited one. A count family's panel is empty (``COUNTS_NOT_DRAWN``),
and so is the panel of a family with no distribution function
(``NO_DISTRIBUTION``). A tabulated row the family refuses, whose parameters are out
of range, or whose amounts float64 cannot tell apart has an empty table, and the
browser draws the others; where the model in force has no row to draw, the request is
refused and says whether an edit is the cause (``drawn_axis``).

The amount axis covers the 0.001 to 0.999 quantiles of the fitted and the edited
rows. It is log10 for a family whose amounts are bounded below by 0, widened to
whole decades and capped at ``MAX_AXIS_DECADES`` below its upper end
(``clipped_below`` says when the cap raised the lower end), and linear otherwise,
widened to a multiple of a 1-2-5 step of about a fifth of its span.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.distributional.api import SuperLSS
from superglm.distributional.families import (
    BoundedLogitLink,
    GammaLS,
    LogNormalLS,
    LowerBoundedLogLink,
    NegativeBinomialLS,
    TweedieLSS,
)
from superglm.distributional.families.tweedie import BoundedPowerLink
from superglm.distributional.family import AtomFamily, ParameterSpec, family_label
from superglm.distributional.predictor import on_fitted_axis
from superglm.editor._types import EditableTerm
from superglm.editor.display import (
    DisplayTransform,
    parameter_display_for,
    parameter_spec,
    transform_for_link,
)
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.editor.lss.apply import _native_levels
from superglm.editor.lss.laws import (
    DRAWING_TOLERANCE,
    TOLERANCE,
    Scale,
    amount_scale,
    axis_ends,
    draws_amounts,
    draws_counts,
    law_moments,
    law_tables,
)
from superglm.editor.lss.view import LSSModelView, lss_key
from superglm.links import IdentityLink, Link, LogitLink, LogLink

N_ROWS = 8
N_COLUMNS = 96
MAX_LEVELS = 12
# The amount axis spans these quantiles of the panel's rows, widened to whole decades.
AXIS_QUANTILES = (0.001, 0.999)
# A CV or overdispersion edit can put the lower quantile many decades below the rest, so the axis stops here.
MAX_AXIS_DECADES = 10
# A linear axis ends on a multiple of the 1-2-5 step nearest to this share of its span.
LINEAR_STEP_SHARE = 0.2

NOT_SUPERLSS = (
    "The distribution panel is for SuperLSS models; this editor holds a SuperGLM model. "
    "Open a fitted SuperLSS model in the editor to use it."
)
COUNTS_NOT_DRAWN = "Count distributions are not drawn in this panel."
NO_SWEEP = (
    "This term does not follow one feature through its levels or its range, so the panel does "
    "not draw its distribution."
)

# The panel and the Explain tab both say this one.
NO_DISTRIBUTION = (
    "{family} has no distribution function, so its distributions cannot be drawn here; the "
    "rest of the editor works for it."
)
OUT_OF_RANGE = (
    "The edited curves put a parameter of this model outside the values it can take. Undo the "
    "last edit or make it smaller."
)
FITTED_OUT_OF_RANGE = (
    "The fitted model puts one of its parameters outside the values it can take across this "
    "feature, so the panel cannot draw it. Refit the model with a link that keeps the "
    "parameter in range, such as a log link for one above zero."
)
FAR_FROM_TRAINING = (
    "A value far outside the training data takes the fitted model outside the values one of "
    "its parameters can take. Choose a value nearer the training data."
)
EDITED_AMOUNTS = (
    "These distributions cannot be drawn: the edited curves make their amounts too large or too "
    "small to compute. Undo the last edit or make it smaller."
)
FITTED_AMOUNTS = (
    "These distributions cannot be drawn: the fitted model makes their amounts too large or too "
    "small to compute. Check the fitted curves of this feature."
)
FAR_AMOUNTS = (
    "These distributions cannot be drawn: their amounts are too large or too small to compute. "
    "Choose values nearer the training data."
)


@dataclass(frozen=True)
class _FastPath:
    """Browser maths for one family: its name there, and the link kinds it reads by parameter."""

    name: str
    links: tuple[tuple[str, ...], ...]
    applies: Callable[[Any], bool] = lambda family: True


# The families the browser rebuilds laws for (app/distribution/), on the links its maths reads.
_FAST_PATHS: dict[type, _FastPath] = {
    LogNormalLS: _FastPath(
        "lognormal_mean",
        (("log",), ("log", "floored_log")),
        lambda family: family.parametrisation == "mean",
    ),
    GammaLS: _FastPath("gamma", (("log",), ("log",))),
    NegativeBinomialLS: _FastPath("negative_binomial", (("log",), ("log",))),
    TweedieLSS: _FastPath("tweedie", (("log",), ("log",), ("bounded_logit",))),
}


def fast_path(family: Any, links: Sequence[Link] | None = None) -> str | None:
    """The browser's name for ``family``'s law, or ``None`` where it has no maths for it.

    With ``links``, the fitted links in parameter order, a family fitted on links the
    maths does not read has none either.
    """
    path = _fast_path(family, links)
    return None if path is None else path.name


def _fast_path(family: Any, links: Sequence[Link] | None) -> _FastPath | None:
    path = _FAST_PATHS.get(type(family))
    if path is None or not path.applies(family):
        return None
    if links is not None:
        kinds = [link_spec(link)["kind"] for link in links]
        if any(kind not in read for kind, read in zip(kinds, path.links, strict=True)):
            return None
    return path


def link_spec(link: Link) -> dict[str, Any]:
    """``link`` as the browser reads it: ``log``, ``floored_log`` with its floor, ``identity``,
    ``logit``, ``bounded_logit`` with its walls, else ``other``.

    A ``bounded_logit`` maps ``eta`` to ``lower + (upper - lower) / (1 + exp(-eta))``; the
    browser inverts no ``other`` link.
    """
    from superglm._family_link import _has_instance_override

    if _has_instance_override(link):
        return {"kind": "other"}
    if type(link) is LogLink:
        return {"kind": "log"}
    if type(link) is LowerBoundedLogLink:
        return {"kind": "floored_log", "floor": float(link.floor)}
    if type(link) in (BoundedPowerLink, BoundedLogitLink):
        return {"kind": "bounded_logit", "lower": float(link.lower), "upper": float(link.upper)}
    if type(link) is IdentityLink:
        return {"kind": "identity"}
    if type(link) is LogitLink:
        return {"kind": "logit"}
    return {"kind": "other"}


def _view_fast_path(view: LSSModelView) -> _FastPath | None:
    """The fast path that draws ``view``'s fitted model, on the links it was fitted on."""
    return _fast_path(view.family, [state.link for state in view._fitted.layout.predictors])


def no_distribution(view: LSSModelView) -> str:
    """``NO_DISTRIBUTION`` for ``view``'s family."""
    return NO_DISTRIBUTION.format(family=family_label(view.family))


def draws_amount_laws(family: Any) -> bool:
    """Return whether the panel can draw ``family``'s amounts.

    Requires a CDF and quantile, with point masses allowed either at 0 on a log10 axis
    or at the endpoints of a bounded response support.
    """
    if not draws_amounts(family):
        return False
    if not isinstance(family, AtomFamily) or amount_scale(family) == "log10":
        return True
    return getattr(getattr(family, "response_support", None), "upper", None) is not None


def natural_rows(view: LSSModelView, eta: NDArray) -> tuple[NDArray, NDArray[np.bool_]]:
    """Each row's natural parameters from its link-scale predictors, by the fit's own links:
    NaN, and ``False`` in the mask, on a row the links take outside a parameter's support."""
    eta = np.asarray(eta, dtype=np.float64)
    try:
        return view._fitted.parameters_from_eta(eta), np.ones(len(eta), dtype=bool)
    except ValueError:
        pass
    theta = np.full(eta.shape, np.nan)
    formed = np.zeros(len(eta), dtype=bool)
    for index in range(len(eta)):
        try:
            theta[index] = view._fitted.parameters_from_eta(eta[index : index + 1])[0]
        except ValueError:
            continue
        formed[index] = True
    return theta, formed


def tabulate(
    family: Any,
    theta: NDArray,
    edited: NDArray | None,
    *,
    scale: Scale,
    tolerance: float,
) -> tuple[list[dict], list[dict] | None]:
    """Law tables, each with its ``"mean"``, for the fitted rows ``theta`` and the edited rows.

    Both sets go to the family in one call; ``edited`` is ``None`` when the model in force
    is the fitted one, and so is its answer.
    """
    stacked = theta if edited is None else np.vstack([theta, edited])
    tables = law_tables(family, stacked, scale=scale, tolerance=tolerance)
    for table, moments in zip(tables, law_moments(family, stacked, scale=scale), strict=True):
        table["mean"] = moments["mean"]
    return tables[: len(theta)], None if edited is None else tables[len(theta) :]


def _percent_up(error: float) -> str:
    """``error`` as a percentage rounded up to two significant figures."""
    percent = 100.0 * error
    exponent = math.floor(math.log10(percent)) - 1
    # The slack keeps a percentage that is already two figures from rounding up a step.
    rounded = math.ceil(percent / 10.0**exponent * (1.0 - 1e-12)) * 10.0**exponent
    return f"{rounded:.{max(0, -exponent)}f}"


def accuracy_note(tables: Sequence[dict]) -> str | None:
    """A sentence when a table whose numbers are printed missed ``TOLERANCE`` or has parts
    that could not be checked, else ``None``. An empty table prints no numbers: the browser
    says its row is not drawn."""
    worst = max((table["error"] for table in tables), default=0.0)
    notes = []
    if worst > TOLERANCE:
        notes.append(
            f"Some readouts may be off by up to {_percent_up(worst)}% here: this family's "
            "distribution is interpolated between the points the editor computes."
        )
    if any(table["unchecked"] for table in tables):
        notes.append(
            "Some readouts could not be checked against this family's distribution, so read "
            "them as approximate."
        )
    return " ".join(notes) or None


def _value_label(spec: ParameterSpec, label: str, transform: DisplayTransform) -> str:
    """What the Explain tab's walk gives the value of: the quantity the link acts on (the
    log-normal's σ, not its CV), else the parameter's label; an overdispersion is its own label.

    A ``size`` parameter's declared quantity is its reciprocal's, which only a reciprocal
    display shows; on any other link the value is the parameter itself, named by its name.
    """
    if spec.role == "size" and transform.kind != "inverse_theta":
        return spec.name
    if transform.kind == "inverse_theta" or not spec.quantity:
        return label
    return spec.quantity


def _parameters(view: LSSModelView) -> list[dict[str, Any]]:
    parameters = []
    for state in view._fitted.layout.predictors:
        shown = parameter_display_for(view, state.name)
        spec = parameter_spec(view.family, state.name)
        transform = transform_for_link(state.link, reciprocal=spec.role == "size")
        # The browser's Tweedie law reads its power by the role "shape".
        power = spec.role == "power"
        parameters.append(
            {
                "name": state.name,
                "label": shown.label,
                "role": "shape" if power else shown.role,
                "link": link_spec(state.link),
                "display": transform.to_payload(),
                "value_label": _value_label(spec, shown.label, transform),
                "description": spec.description,
            }
        )
    return parameters


def _feature_terms(session: Any, view: LSSModelView, feature: str) -> tuple[str, dict[str, str]]:
    """The feature's column and, per parameter, the opened term that reads it."""
    column = view.column_of(feature) if feature in view._specs else feature
    keys = {
        parameter: lss_key(parameter, column)
        for parameter in view.lss.parameter_names_
        if lss_key(parameter, column) in session.terms
    }
    if not keys:
        features = ", ".join(sorted({view.column_of(key) for key in session.terms}))
        raise EditorKeyError(
            f"No term of this editor reads {feature!r}; choose one of: {features}."
        )
    return column, keys


def _kind(terms: list[EditableTerm]) -> str | None:
    """``levels`` or ``numeric`` when every term sweeps the feature the same way, else ``None``."""
    if all(term.levels is not None for term in terms):
        return "levels"
    if all(term.levels is None and term.x is not None for term in terms):
        return "numeric"
    return None


def _numeric_sweep(view: LSSModelView, column: str) -> dict[str, Any]:
    values = as_eager_frame(view.X_train).column_array(column)
    values = on_fitted_axis(view._fitted.compiled_predictors, column, values)
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    rows = np.linspace(low, high, N_ROWS).tolist()
    columns = np.linspace(low, high, N_COLUMNS).tolist()
    return {
        "rows": [{"label": f"{x:.4g}", "x": x, "level": None} for x in rows],
        "columns": [{"x": x, "level": None} for x in columns],
        "values": rows + columns,
        "cap_note": None,
    }


def _level_sweep(view: LSSModelView, column: str, term: EditableTerm) -> dict[str, Any]:
    """The levels with the most exposure, in the term's own order; a level is a fan column too."""
    assert term.levels is not None and term.weights is not None
    kept = sorted(np.argsort(-term.weights, kind="stable")[:MAX_LEVELS])
    levels = [term.levels[i] for i in kept]
    # A label is the text of a training value, or of a declared level absent from the rows.
    present = {
        **_native_levels(view._specs[term.name]),
        **{str(v): v for v in pd.unique(as_eager_frame(view.X_train).column_array(column))},
    }
    capped = len(term.levels) > MAX_LEVELS
    return {
        "rows": [{"label": level, "x": None, "level": level} for level in levels],
        "columns": [{"x": None, "level": level} for level in levels],
        "values": [present.get(level, level) for level in levels],
        "cap_note": (
            f"Showing the {MAX_LEVELS} levels with the greatest total weight of {len(term.levels)}."
            if capped
            else None
        ),
    }


def _eta(model: SuperLSS, view: LSSModelView, column: str, values: list[Any]) -> NDArray:
    """``model``'s link-scale predictors at the reference row with ``column`` set to ``values``."""
    frame = view.reference_row().loc[np.zeros(len(values), dtype=np.intp)].reset_index(drop=True)
    frame[column] = values
    return _eta_of_frame(model, frame)


def _eta_of_frame(model: SuperLSS, frame: pd.DataFrame) -> NDArray:
    """``model``'s link-scale predictors at the rows of ``frame``, every offset at zero."""
    fitted = model._require_fitted()
    # The panel's reference neutralizes every offset, including columns also
    # used as features. Keep the frame intact and supply complete zero sums.
    offsets = {name: np.zeros(len(frame)) for name in fitted.parameter_names}
    return fitted._predict_eta_resolved(fitted.prediction_coefficients, frame, offsets)


def _linear_step(span: float) -> float:
    """The 1-2-5 step nearest, in ratio, to ``LINEAR_STEP_SHARE`` of ``span``."""
    target = LINEAR_STEP_SHARE * span
    power = 10.0 ** math.floor(math.log10(target))
    return min((m * power for m in (1.0, 2.0, 5.0, 10.0)), key=lambda s: abs(math.log(s / target)))


def amount_axis(
    family: Any, theta: NDArray, tables: Sequence[dict] | None = None
) -> tuple[dict[str, Any] | None, NDArray[np.bool_]]:
    """The axis that holds the 0.001 to 0.999 quantiles of the laws at the rows ``theta``,
    and which of the rows it holds: a row with no such amounts in float64 is left out, and so
    is one whose table in ``tables``, where the rows are drawn from tables, is empty.

    On log10 it is whole decades, at most ``MAX_AXIS_DECADES`` wide; on linear it is the
    quantiles widened outward to multiples of ``_linear_step`` of their span. It is
    ``None`` where no row is held, or where a linear axis's own ends leave float64.
    """
    scale = amount_scale(family)
    low, high = axis_ends(family, theta, AXIS_QUANTILES, scale=scale)
    held = np.isfinite(low) & np.isfinite(high)
    if scale == "log10":
        held &= high > 0.0
    if tables is not None:
        held &= np.array([bool(table["u"]) for table in tables], dtype=bool)
    if not held.any():
        return None, held
    axis = _log10_axis if scale == "log10" else _linear_axis
    return axis(float(low[held].min()), float(high[held].max())), held


def _log10_axis(lowest: float, highest: float) -> dict[str, Any]:
    top = math.ceil(math.log10(highest))
    # A lower quantile can underflow to zero, which no decade reaches.
    wanted = math.floor(math.log10(lowest)) if lowest > 0.0 else -math.inf
    floor = top - MAX_AXIS_DECADES
    return {
        "scale": "log10",
        # Amounts that all sit on one power of ten still need an axis with a width.
        "min": max(min(wanted, top - 1), floor),
        "max": top,
        "clipped_below": wanted < floor,
    }


def _linear_axis(lowest: float, highest: float) -> dict[str, Any] | None:
    """``None`` where the axis's ends or its width leave float64."""
    span = highest - lowest
    if not math.isfinite(span):
        return None
    step = _linear_step(span if span > np.finfo(np.float64).tiny else max(abs(highest), 1.0))
    low, high = math.floor(lowest / step) * step, math.ceil(highest / step) * step
    if not low < high:
        # Amounts float64 cannot tell apart: one step either side.
        low, high = low - step, high + step
    if not math.isfinite(high - low):
        return None
    return {"scale": "linear", "min": low, "max": high, "clipped_below": False}


def drawn_axis(
    family: Any,
    fitted: NDArray,
    edited: NDArray | None,
    *,
    tables: Sequence[dict] | None,
    parameters: str,
    amounts: str,
) -> dict[str, Any]:
    """``amount_axis`` over the fitted and the edited rows, or a refusal saying what to change.

    ``edited`` is ``None`` when the model in force is the fitted one. ``tables`` are the rows'
    law tables, the fitted rows' and then the edited rows', or ``None`` where the browser's own
    maths draws the rows, every one or none. A row that cannot be drawn, or whose table is
    empty, leaves the axis to the others; the axis is refused where the model in force has no
    row to draw, or without ``tables`` where any row cannot be drawn. The refusal blames an
    edit only for a row the fitted model draws: otherwise it is ``parameters`` for natural
    parameters out of range, NaN here, and ``amounts`` for amounts float64 cannot hold or tell
    apart.
    """
    stacked = fitted if edited is None else np.vstack([fitted, edited])
    axis, held = amount_axis(family, stacked, tables)
    before = held[: len(fitted)]
    now = before if edited is None else held[len(fitted) :]
    if axis is not None and (held.all() if tables is None else now.any()):
        return axis
    if edited is not None:
        broken = before & ~now
        if np.isnan(edited[broken]).any():
            raise EditorValueError(OUT_OF_RANGE)
        if broken.any() or (before.all() and amount_axis(family, fitted)[0] is not None):
            raise EditorValueError(EDITED_AMOUNTS)
    raise EditorValueError(parameters if np.isnan(fitted[~before]).any() else amounts)


def _reference(view: LSSModelView, column: str) -> list[dict[str, Any]]:
    row = view.reference_row().iloc[0]
    return [
        {"column": name, "value": value.item() if isinstance(value, np.generic) else value}
        for name, value in row.items()
        if name != column
    ]


def _empty_panel() -> dict[str, Any]:
    return {
        "kind": "empty",
        "rows": [],
        "columns": [],
        "eta": {
            "fitted": {"rows": [], "columns": []},
            "edited": {"rows": [], "columns": []},
        },
        "amount_axis": None,
        "laws": None,
        "accuracy_note": None,
        "reference": [],
        "cap_note": None,
    }


def distribution_panel_payload(
    session: Any, feature: str, *, edited: SuperLSS | LSSModelView
) -> dict[str, Any]:
    """The panel's rows, fan columns, link-scale predictors and amount axis for ``feature``.

    ``feature`` is a data column, or a composite key such as ``"scale:age"``.
    ``edited`` is the model in force: the editor's view of the fitted model when
    nothing is edited, else the model with the curves written into it. The
    fitted and the edited model are each asked for their predictors once, the
    rows and the fan columns stacked in one frame, and the fitted model's
    answer is reused when nothing is edited.
    """
    view = session.model
    if not isinstance(view, LSSModelView):
        raise EditorValueError(NOT_SUPERLSS)
    family = view.family
    path = _view_fast_path(view)
    column, keys = _feature_terms(session, view, feature)
    terms = [session.terms[key] for key in keys.values()]
    head = {
        "feature": column,
        "family": None if path is None else path.name,
        "parameters": _parameters(view),
        "term_keys": keys,
        "amount_unit": view.amount_unit,
        "empty_reason": None,
    }
    counts = draws_counts(family)
    if not counts and not draws_amount_laws(family):
        return {**head, **_empty_panel(), "empty_reason": no_distribution(view)}
    kind = _kind(terms)
    if kind is None:
        return {**head, **_empty_panel(), "empty_reason": NO_SWEEP}

    sweep = (
        _numeric_sweep(view, column) if kind == "numeric" else _level_sweep(view, column, terms[0])
    )
    n_rows = len(sweep["rows"])
    fitted = _eta(view.lss, view, column, sweep["values"])
    revised = edited.lss if isinstance(edited, LSSModelView) else edited
    edited_eta = fitted if revised is view.lss else _eta(revised, view, column, sweep["values"])
    etas = {
        name: {
            "rows": eta[:n_rows].tolist(),
            "columns": (eta[n_rows:] if kind == "numeric" else eta).tolist(),
        }
        for name, eta in (("fitted", fitted), ("edited", edited_eta))
    }
    body = {
        **head,
        "kind": kind,
        "rows": sweep["rows"],
        "columns": sweep["columns"],
        "eta": etas,
        "amount_axis": None,
        "laws": None,
        "accuracy_note": None,
        "reference": _reference(view, column),
        "cap_note": sweep["cap_note"],
    }
    if counts:
        return {**body, "kind": "empty", "empty_reason": COUNTS_NOT_DRAWN}
    # A fast path's laws are the browser's, so only its rows' parameters are needed here.
    drawn = slice(None) if path is None else slice(n_rows)
    theta, _ = natural_rows(view, fitted[drawn])
    edited_theta = None if edited_eta is fitted else natural_rows(view, edited_eta[drawn])[0]
    printed = None
    if path is None:
        laws = _panel_laws(family, theta, edited_theta, n_rows, numeric=kind == "numeric")
        printed = laws["fitted"]["rows"] + (laws["edited"]["rows"] if laws["edited"] else [])
        body["laws"], body["accuracy_note"] = laws, accuracy_note(printed)
    body["amount_axis"] = drawn_axis(
        family,
        theta[:n_rows],
        None if edited_theta is None else edited_theta[:n_rows],
        tables=printed,
        parameters=FITTED_OUT_OF_RANGE,
        amounts=FITTED_AMOUNTS,
    )
    return body


def _panel_laws(
    family: Any, theta: NDArray, edited: NDArray | None, n_rows: int, *, numeric: bool
) -> dict[str, Any]:
    """The rows' tables at ``TOLERANCE`` and the fan columns' at ``DRAWING_TOLERANCE``.

    A levels sweep's fan columns are its rows, so they reuse the rows' tables.
    """
    scale = amount_scale(family)
    rows, edited_rows = tabulate(
        family,
        theta[:n_rows],
        None if edited is None else edited[:n_rows],
        scale=scale,
        tolerance=TOLERANCE,
    )
    columns, edited_columns = rows, edited_rows
    if numeric:
        columns, edited_columns = tabulate(
            family,
            theta[n_rows:],
            None if edited is None else edited[n_rows:],
            scale=scale,
            tolerance=DRAWING_TOLERANCE,
        )
    return {
        "fitted": {"rows": rows, "columns": columns},
        "edited": None if edited is None else {"rows": edited_rows, "columns": edited_columns},
    }
