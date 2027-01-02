"""What ``Report.about`` says of the model, its rows and the current model.

``_about`` returns the metadata, ``_used_in_fit`` whether the rows are those of the fit,
``_against`` the comparison with the current model and ``_lead`` page one's opening.
"""

from __future__ import annotations

import datetime
import hashlib
import platform
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import scipy.spatial  # noqa: F401  Before scipy.stats (test_import_compat.py).
from numpy.typing import NDArray
from scipy import stats

from superglm._frame import EagerFrame, as_eager_frame
from superglm.distributional import offsets as declared
from superglm.distributional.response import unvalidated_response
from superglm.evaluation.forecast import Forecast, _vector, as_forecast
from superglm.evaluation.paired import _HeavyTail, compare

if TYPE_CHECKING:
    from superglm.inference.report import _Asked

_NO_OFFSET = (
    "The current model needs an offset that cannot be worked out here. Pass the current "
    "model's predictions as against= instead."
)
_OTHER_ROWS = "The forecast given as against= does not match the rows this report reads."
_FEW_ROWS = "a few rows dominate the score differences, so the ± range may be too narrow"
_NO_GAP_RANGE = "No 95% range for the score difference: too few rows or sets of related rows."


def many(count: int, noun: str) -> str:
    """Return ``count`` and ``noun``, plural unless it is one."""
    return f"{count:,} {noun}{'s' * (count != 1)}"


def _sources(model: Any) -> dict[str, tuple[set[str], list[NDArray]]]:
    """Return the columns of each parameter's offset, and the arrays it was fitted with."""
    found = {}
    for template in model._require_fitted().fit_state.predictor_templates:
        of = declared.sources_of(template)
        arrays = [getattr(one, "values", one) for one in of if not isinstance(one, str)]
        found[template.name] = {one for one in of if isinstance(one, str)}, arrays
    return found


def _its_offsets(asked: _Asked, other: Any) -> dict[str, Any]:
    """Return ``other``'s offset keyword from this model's, or refuse where that cannot be known.

    Between the two classes, the offset is that of the first parameter.
    """
    mine, glm = asked.offsets, hasattr(other, "_distribution")
    if not glm and not hasattr(other, "_require_fitted"):
        return {}
    if glm:
        its = {"offset": mine.get(asked.parameters[0][0])} if other._fit_used_offset else {}
    else:
        its, ours, theirs = {}, {}, _sources(other)
        if "offset" in asked.own:
            mine = {next(iter(theirs)): one for one in mine.values()}
        else:
            ours = _sources(asked.model)
        for name, (columns, arrays) in theirs.items():
            our_columns, fitted = ours.get(name, (columns, []))
            if arrays and np.array_equal(fitted, arrays):  # One array at both fits, and so here.
                its[name] = asked.own["offsets"][name]
            elif arrays:  # Its own columns are read from X: hand over the rest of the whole.
                own = [SimpleNamespace(name=name, offset=tuple(columns))]
                rest = mine.get(name, np.nan) - declared.prediction_offsets(own, asked.frame)[name]
                # Fitted on other rows with other columns, our array may be the whole or a part.
                unsure = fitted and np.shape(fitted) != np.shape(arrays) and our_columns != columns
                its[name] = None if unsure or name not in mine else rest
    if any(one is None for one in its.values()):
        raise ValueError(_NO_OFFSET)
    return its if glm else {"offsets": its or None}


def _against(
    asked: _Asked, other: Any, told: Forecast | None, kept: NDArray, n: int
) -> tuple[Any, dict[str, Any]]:
    """Return ``compare(model, other, ...)`` and its 95% score gap summary."""
    its = _its_offsets(asked, other)
    rows: Any = {"exposure": asked.exposure, "sample_weight": asked.own["sample_weight"]}
    if isinstance(other, Forecast):
        if other.n_input != n or not np.array_equal(other.positions, kept):
            raise ValueError(_OTHER_ROWS)
        other = replace(other, positions=np.arange(len(kept)))
    elif not hasattr(other, "predict"):
        other = _vector("against", other, n)[kept]
        if told is not None and np.all(np.isfinite(other)):  # Weights read as this model's.
            other = replace(told, mean=other / (1.0 if asked.exposure is None else asked.exposure))
    sides = {f"a_{name}": value for name, value in asked.given.items()}
    sides |= {f"b_{name}": value for name, value in its.items()}
    sides |= {"clusters": asked.clusters, "murphy": None if told is None else "mean"}
    found = compare(asked.model, other, asked.X, asked.y, **rows, **sides)
    freedom = (found.clusters or {"df": found.overall["n"] - 1})["df"]
    half = float(stats.t.isf(0.025, freedom) * found.overall["se"])
    if not np.isfinite(half):
        half = None
        asked.missing.append({"check": "Against the current model", "why": _NO_GAP_RANGE})
    for note in found.notes:
        if isinstance(note, _HeavyTail):
            note = _FEW_ROWS if half is not None else None
        if note and "which=" not in note:  # Not ours to choose.
            asked.notes.append(f"Against the current model: {note}.")
    gap = {"score": str(found.score), "gap": float(found.overall["mean_diff"]), "unit": found.unit}
    gap |= {"give_or_take": half} | dict.fromkeys(("moved_over_5_percent", "median_move"))
    if told is not None:
        if not isinstance(other, Forecast):
            other = as_forecast(other, asked.X, asked.y, **rows, **its)
        now, new = other.mean, told.mean
        # Halfway between the middle two, each move counted as often as its row stands for.
        half = partial(np.quantile, q=0.5, weights=asked.copies, method="inverted_cdf")
        gap["median_move"] = float(half(np.abs(new - now)) - half(-np.abs(new - now))) / 2.0
        if np.all(now > 0.0) and np.all(new > 0.0):
            far = np.abs(new / now - 1.0) > 0.05
            gap["moved_over_5_percent"] = float(np.average(far, weights=asked.copies))
    return found, gap


def _used_in_fit(model: Any, frame: EagerFrame, y: NDArray, columns: Sequence[Any]) -> bool:
    """Return whether ``frame`` and ``y`` match all training rows in the same order."""
    if hasattr(model, "_distribution"):
        guard = getattr(model, "_fit_geometry_guard", None)
        return guard is not None and guard.matches_rows(frame, y)
    kept = model._require_fitted().fit_state.retained_rows
    if kept is None or model._training_frame is None:
        return False
    theirs = as_eager_frame(model._training_frame)
    if len(frame) != len(theirs):
        return False
    try:
        given = unvalidated_response(y, family=model.family, n_rows=len(y))
    except (ValueError, TypeError):  # A class the fit never saw.
        return False
    return np.array_equal(given[kept.likelihood_weights.input_positions], kept.response) and all(
        pd.Series(frame.column_array(c)).equals(pd.Series(theirs.column_array(c))) for c in columns
    )


def _about(asked: _Asked, **said: str) -> dict[str, str]:
    """Return report metadata: model, links, convergence, fingerprints, versions and date."""
    import superglm

    def fingerprint(*columns: Any) -> str:
        given = [pd.DataFrame(np.asarray(one)) for one in columns if one is not None]
        values = pd.util.hash_pandas_object(pd.concat(given, axis=1), index=False).to_numpy()
        return hashlib.blake2b(values.tobytes(), digest_size=8).hexdigest()

    model, told = asked.model, asked.model.training_telemetry()
    glm, own = isinstance(told, dict), asked.own
    rows = *map(asked.frame.column_array, asked.columns), asked.y, own["sample_weight"]
    rows += asked.exposure, own.get("offset"), *(own.get("offsets") or {}).values()
    predicted = (model.predict if glm else model.predict_parameters)(asked.X, **asked.given)
    converged = "yes" if (told["fit"]["converged"] if glm else told.converged) else "no"
    if glm and model.result.termination_reason == "coefficients_revised":
        converged = "not known: the curves were changed after fitting"  # The flag was cleared.
    return {
        "Model": f"{type(model).__name__}, {told['model']['family'] if glm else told.family}",
        "Links": ", ".join(f"{said} {shown.link}" for _, said, shown, *_ in asked.parameters),
        "Fit converged": converged,
        **said,
        "Rows fingerprint": fingerprint(*rows),
        "Predictions fingerprint": fingerprint(predicted),
        "Versions": f"superglm {superglm.__version__}, Python {platform.python_version()}",
        "Written": datetime.date.today().isoformat(),
    }


def _lead(checked: str, findings: pd.DataFrame, gap: Mapping | None) -> str:
    """Return page one's opening summary paragraph."""
    from superglm.plotting.explanation import _number

    parts = [f"{checked}."]
    if len(findings):
        zone = "; the grey zone is your limit" if findings["limit"].notna().any() else ""
        clear, checks = int(findings["clear"].sum()), many(len(findings), "check")
        parts.append(f"{clear} of {checks} found a miss beyond luck (filled dot){zone}.")
    if gap is not None:
        raw, diff, half = gap["score"], gap["gap"], gap["give_or_take"]
        score = {"squared_error": "the squared error", "crps": "CRPS"}.get(
            raw, f"the {raw.capitalize() if raw.startswith(('poisson', 'tweedie')) else raw} score"
        )
        if diff == 0.0:
            vs = f"{score} is unchanged" + (f" (±{_number(half)} {gap['unit']})" if half else "")
        else:
            side = "better" if diff < 0 else "worse"
            vs = f"{score} is {_number(abs(diff))} {side} {gap['unit']}"
            if half is not None:
                luck = "" if abs(diff) > half else ", which luck could explain"
                vs += f" (±{_number(half)}{luck})"
        if (moved := gap["moved_over_5_percent"]) is not None:
            vs += f"; {100.0 * moved:.0f} in 100 predictions move by over 5%"
        elif gap["median_move"] is not None:
            vs += f"; median prediction move {_number(gap['median_move'])}"
        parts.append(f"Against the current model, {vs}.")
    return " ".join(parts)
