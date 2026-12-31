"""NEON: What ``SuperGLM.update`` refuses, before anything about the model is changed.

``check_model`` refuses a fit whose rows cannot be replaced by sums, ``check_window`` arguments
that mean nothing without ``cluster=``, ``alike`` labels that cannot be compared with those held,
and ``check_rows`` new rows a build would refuse or the first fit has no column for.

Not here: the update itself (``model.update_ops``).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from superglm.distributions import Gaussian
from superglm.features.categorical import Categorical
from superglm.features.constraint import declared_rules
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    NumericInteraction,
    PolynomialCategorical,
    PolynomialInteraction,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
)
from superglm.features.missing import (
    LEVEL,
    blank_rows,
    check_numbers,
    has_level,
    naming_blanks,
    reads_average,
    takes_blanks,
    unrecorded_dates,
)
from superglm.features.numeric import Numeric
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.piecewise import Piecewise
from superglm.features.points import finds_points
from superglm.features.polynomial import Polynomial
from superglm.features.spline import _BUILT_IN_SPLINES
from superglm.links import IdentityLink
from superglm.model import fit_method
from superglm.model.raw_rows import places, raw_rows
from superglm.solvers.dispersion import CASE_WEIGHTS, model_weight_semantics

_TERMS = (*_BUILT_IN_SPLINES, Categorical, Numeric, OrderedCategorical, Piecewise, Polynomial)
_INTERACTIONS = (
    CategoricalInteraction,
    NumericCategorical,
    NumericInteraction,
    PolynomialCategorical,
    PolynomialInteraction,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
)
REFIT = "call fit_reml() on all the rows to keep instead"


def check_model(model) -> None:
    """NEON: Raise ``ValueError`` if ``model``'s fit cannot be updated from sums of its rows."""
    if getattr(model, "_result", None) is None or fit_method.traits_of(model).criterion != "reml":
        raise ValueError(
            "update() starts from a model fitted by fit_reml(); call fit_reml() first."
        )
    if type(model._distribution) is not Gaussian or type(model._link) is not IdentityLink:
        raise ValueError(
            "update() needs family='gaussian' with the identity link: any other fit reads every "
            f"row again at each step, so no sums can stand for the old rows; {REFIT}."
        )
    held = model._dm is not None and model._fit_data_guard is not None
    if getattr(model, "_squeezed_rows", None) is None and not held:
        raise ValueError(
            "This fit released its rows (retain_fit_state=False) and was never updated, so there "
            "is nothing to add the new rows to; fit with retain_fit_state=True first."
        )
    every = {**model._specs, **model._interaction_specs}
    for name, spec in every.items():
        why = _why_not(spec, every)
        if why:
            raise ValueError(f"update() does not yet support {why} ({name!r}); {REFIT}.")
    weights = model._fit_weights
    if model_weight_semantics(model) == CASE_WEIGHTS and weights is not None:
        check_case_weights(weights)


def check_case_weights(weights) -> None:
    """NEON: Raise ``ValueError`` if ``weight_semantics='case'`` weights are not all one."""
    if np.any(weights != 1.0):
        raise ValueError(
            "update() does not support weights with weight_semantics='case', whose dispersion is "
            f"read row by row; {REFIT}."
        )


def _why_not(spec: Any, every: Mapping[Hashable, Any]) -> str:
    """NEON: Return what about a term ``update`` does not support, or ``""``."""
    if type(spec) not in (*_TERMS, *_INTERACTIONS):
        return f"a {type(spec).__name__} term"
    if declared_rules(spec):
        return "a term with shape rules"
    if finds_points(spec):
        return "a term with a change point to find"
    if getattr(spec, "_stretch", (None, None)) != (None, None):
        return "an interaction on a stretch"
    blank = getattr(spec, "_blank", None)
    if blank is not None and blank.held_by is not None:
        return "blank rows whose level another column holds"
    if isinstance(spec, NumericInteraction | NumericCategorical):
        blanks = [takes_blanks(every[parent]) for parent in spec.parent_names]
        return "an interaction of a number where a parent takes blanks" if any(blanks) else ""
    return ""


def check_window(model, last: Any, half_life: Any, replace: Any) -> None:
    """NEON: Raise if ``last``, ``half_life`` or ``replace`` is invalid or needs ``cluster=``."""
    if last is not None and (isinstance(last, bool) or not isinstance(last, Integral) or last < 1):
        raise ValueError(f"last must be a whole number of labels, at least 1, got {last!r}.")
    if half_life is not None and not (
        isinstance(half_life, Real) and not isinstance(half_life, bool) and 0 < half_life < np.inf
    ):
        raise ValueError(f"half_life must be a positive number of labels, got {half_life!r}.")
    if not isinstance(replace, bool | np.bool_):
        raise ValueError(f"NEON: replace must be True or False, got {replace!r}.")
    asked = {"last=": last is not None, "half_life=": half_life is not None, "replace=": replace}
    given = [name for name, on in asked.items() if on]
    if given and getattr(model, "_cluster", None) is None:
        raise ValueError(
            f"{' and '.join(given)} count labels of the cluster= column, and this model has none; "
            "give the model cluster= (for example cluster='date') and fit it again."
        )


def alike(column: Hashable, held: pd.Index, new: pd.Index) -> tuple[pd.Index, pd.Index]:
    """NEON: Return both sets of labels as one type, or raise if they do not sort together."""
    both = held.append(new)
    try:
        mixed = pd.api.types.infer_dtype(both).startswith("mixed")
        pd.factorize(both, sort=True)
    except (TypeError, ValueError):
        mixed = True
    if mixed:
        kinds = [type(labels[0]).__name__ for labels in (new, held)]
        raise ValueError(
            f"NEON: X column {column!r} holds {kinds[0]} labels and the rows kept hold {kinds[1]}, which "
            "do not compare; convert it so that new labels compare with the old ones."
        )
    return both[: len(held)], both[len(held) :]


def check_rows(terms: Mapping, interactions: Mapping, frame) -> None:
    """NEON: Raise ``ValueError`` where a build would, or for a level or pair new to the first fit."""
    designs = [(terms, interactions.values())]
    for name, _, unit in unrecorded_dates(frame, designs):
        raise ValueError(
            f"NEON: X column {name!r} holds dates ({unit!r}) and the first fit read numbers from it; "
            f"convert it to those numbers, or {REFIT}."
        )
    with naming_blanks(frame, designs):
        check_numbers(frame, designs)
    for name, spec in terms.items():
        unseen = _new_levels(spec, frame.column_array(name))
        if unseen:
            raise ValueError(
                f"X column {name!r} has {', '.join(map(repr, unseen[:5]))}, which the first fit "
                f"has no coefficient for; {REFIT}."
            )
    for name, spec in interactions.items():
        if isinstance(spec, CategoricalInteraction) and _new_cells(spec, name, terms, frame):
            raise ValueError(
                f"X has pairs of levels of {name!r} that the first fit saw no row of; {REFIT}."
            )


def _new_levels(spec: Any, column) -> list:
    """NEON: Return the levels in ``column`` that ``spec`` has no coefficient or base for."""
    asked = takes_blanks(spec) and spec.missing == "level" and not has_level(spec)
    if asked and getattr(spec, "_blank", None) is not None and blank_rows(spec, column).any():
        return ["a blank"]
    if not isinstance(spec, Categorical | OrderedCategorical):
        return []
    distinct = pd.Series(np.asarray(column, dtype=object)).drop_duplicates().to_numpy()
    if isinstance(spec, OrderedCategorical):
        pinned = set(getattr(spec, "_pinned_specials", ()))
        known = set(spec._known_levels) - pinned | {LEVEL}
        return [level for level in spec._canonical(distinct) if level not in known]
    labels = spec._canonical_level_labels(distinct)
    if spec._grouping is not None:
        groups = spec._grouping.original_to_group
        labels = [groups.get(str(label), str(label)) for label in labels]
    known = {spec._base_level, *spec._non_base, *([LEVEL] if reads_average(spec) else [])}
    return [level for level in labels if level not in known]


def _new_cells(spec: CategoricalInteraction, name: Hashable, terms: Mapping, frame) -> bool:
    """NEON: Return whether ``frame`` has a row in a cell the first fit saw no row of."""
    never = spec._never_seen()
    if never is None:
        return False
    one, other = (
        places(raw_rows(terms[parent], [frame.column_array(parent)]))
        for parent in spec.parent_names
    )
    # NEON: Blank rows that read a factor's average are in no cell.
    cells = one * (len(spec._non_base2) + 1) + other
    return bool(
        np.any(never[cells[(one <= len(spec._non_base1)) & (other <= len(spec._non_base2))]])
    )
