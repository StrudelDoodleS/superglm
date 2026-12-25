"""Post-fit revisions held beside a distributional fit's coefficients and compiled terms.

A revision holds a full coefficient vector that may differ from the fit's only
inside the terms it names and at each named term's parameter intercept. A drawn
curve the basis cannot hold leaves the fitted coefficients unchanged and travels on
the compiled term instead (``features/hand_drawn.py``). Revised terms were changed
by hand, repaired after the fit to obey a ``Constraint.postfit`` rule
(``shape_repair.py``), or both. The revision sits in the fit state beside the fit's
solver result, inference and covariance, which keep describing the fit.

Models and row states are typed ``Any``: ``fit_state`` imports this module for
``HandEdit``, so it cannot import ``fit_state`` or ``model`` back
(``tests/test_distributional_family_kernel_architecture.py`` forbids import
cycles even under ``TYPE_CHECKING``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.distributional._common import readonly_finite
from superglm.distributional.layout import StackedLayout
from superglm.distributional.results.shape import ShapeRepairRecord
from superglm.features.given_curve import GivenCurve
from superglm.features.hand_drawn import carrying

NO_TRAINING_FRAME = (
    "Pass X_train= to revise the coefficients of a model whose training frame is not attached."
)
CORRECTED_COVARIANCE_NEEDS_THE_FIT = (
    "The corrected covariance needs the fitted coefficients; use covariance='fixed', or refit."
)


class EditedCoefficientsWarning(UserWarning):
    """Standard errors, bands or tests are quoted for a model edited by hand."""


class ShapeRepairedWarning(UserWarning):
    """Inference is withheld for, or quoted beside, a term repaired after the fit."""


@dataclass(frozen=True, eq=False)
class HandEdit:
    """Prediction coefficients that differ from the fit's inside ``revised_terms``.

    ``coefficients`` is the full vector in the fit's layout, read-only.
    ``edited_terms`` are the qualified term names changed by hand, such as
    ``"scale:age"``, whether held in ``coefficients`` or beside them on the compiled
    term; ``repairs`` record terms repaired after the fit under ``Constraint.postfit``,
    one current record per term, in the order they were last repaired. The class
    default reads older pickles as unrepaired.
    """

    coefficients: NDArray[np.float64]
    edited_terms: tuple[str, ...]
    repairs: tuple[ShapeRepairRecord, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.edited_terms, str):
            raise TypeError("edited_terms must be a sequence of term names, not one string")
        terms = tuple(dict.fromkeys(self.edited_terms))
        repairs = tuple(self.repairs)
        if not all(isinstance(term, str) for term in terms) or not all(
            isinstance(repair, ShapeRepairRecord) for repair in repairs
        ):
            raise TypeError("edited_terms must be term names and repairs ShapeRepairRecord values")
        if len({repair.term for repair in repairs}) != len(repairs):
            raise ValueError("repairs must hold one record per term; a new repair replaces it")
        if not terms and not repairs:
            raise ValueError("edited_terms must name at least one term, as '<parameter>:<term>'")
        coefficients = readonly_finite(self.coefficients, name="hand-edited coefficients")
        if coefficients.ndim != 1:
            raise ValueError("hand-edited coefficients must be one-dimensional")
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "edited_terms", terms)
        object.__setattr__(self, "repairs", repairs)

    @property
    def repaired_terms(self) -> tuple[str, ...]:
        """The qualified names of the terms repaired after the fit."""
        return tuple(dict.fromkeys(repair.term for repair in self.repairs))

    @property
    def revised_terms(self) -> tuple[str, ...]:
        """Every term whose coefficients may differ from the fit's."""
        return tuple(dict.fromkeys((*self.edited_terms, *self.repaired_terms)))


def check_hand_edit(edit: HandEdit, layout: StackedLayout, fitted: NDArray[np.float64]) -> None:
    """Refuse an edit that moves a coefficient outside its edited terms.

    A term's own slice may move, and so may the intercept of its parameter,
    since a centred curve leaves its level to the intercept. The first other
    entry that differs from ``fitted`` is named.
    """
    if edit.coefficients.shape != (layout.n_coefficients,):
        raise ValueError(
            f"Hand-edited coefficients must hold {layout.n_coefficients} values, one per entry "
            f"of the fit; got {edit.coefficients.shape[0]}."
        )
    unknown = [term for term in edit.revised_terms if term not in layout.term_slices]
    if unknown:
        raise ValueError(
            f"Edited term {unknown[0]!r} is not a term of the fit. "
            "Name terms as '<parameter>:<term>', for example 'scale:age'."
        )
    allowed = np.zeros(layout.n_coefficients, dtype=np.bool_)
    for term in edit.revised_terms:
        allowed[layout.term_slices[term]] = True
        intercept = layout.predictor(term.partition(":")[0]).intercept_index
        if intercept is not None:
            allowed[intercept] = True
    stray = np.flatnonzero((edit.coefficients != fitted) & ~allowed)
    if stray.size:
        raise ValueError(
            f"Coefficient {layout.coefficient_names[stray[0]]!r} differs from the fit but is "
            f"outside the edited terms ({', '.join(edit.revised_terms)}). "
            "Change only the edited terms, or name this one in edited_terms."
        )


def _rows_of_the_fit(frame: EagerFrame, rows: Any) -> EagerFrame:
    """The rows the fit kept, from either the kept rows or the frame it was given."""
    provenance = rows.likelihood_weights.provenance
    if len(frame) == provenance.retained_count:
        return frame
    if len(frame) == provenance.original_count:
        return as_eager_frame(frame.take_rows(rows.likelihood_weights.input_positions))
    raise ValueError(
        f"X_train has {len(frame)} rows, but the fit was given {provenance.original_count} "
        f"and kept {provenance.retained_count}. Pass the frame the model was fitted on."
    )


def _recomputed_rows(
    model: Any,
    rows: Any,
    edit: HandEdit,
    X_train: FrameLike | EagerFrame | None,
) -> Any:
    """The retained rows with fitted ``eta`` and parameters taken at the edit.

    They are evaluated through the prediction design, so on a discrete fit they
    are the exact design's values, not the binned ones the fit itself used.
    """
    if X_train is None:
        raise ValueError(NO_TRAINING_FRAME)
    eta = model._predict_eta_resolved(
        edit.coefficients,
        _rows_of_the_fit(as_eager_frame(X_train), rows),
        rows.offsets,
    )
    return replace(rows, fitted_eta=eta, fitted_parameters=model.parameters_from_eta(eta))


def _with_curves(built: Any, drawn: Mapping[str, GivenCurve | None]) -> Any:
    """Return one parameter's compiled predictor with ``drawn`` attached to shallow copies of named terms."""
    specs = {
        name: carrying(spec, drawn[key]) if (key := f"{built.name}:{name}") in drawn else spec
        for name, spec in built.compiled.specs.items()
    }
    return replace(built, compiled=replace(built.compiled, specs=specs))


def revised_model(
    model: Any,
    coefficients: NDArray,
    edited_terms: Sequence[str],
    X_train: FrameLike | EagerFrame | None,
    *,
    repairs: Sequence[ShapeRepairRecord] = (),
    drawn: Mapping[str, GivenCurve | None] | None = None,
    refresh_training_rows: bool = True,
) -> Any:
    """Return a copy predicting with ``coefficients`` and ``drawn``; ``model`` is unchanged.

    Terms edited or repaired earlier stay so, a term in ``repairs`` replaces its
    earlier repair record (a term holds one current repair), and every difference
    is judged against the fit's coefficients. ``drawn`` maps qualified term names to
    hand edits carried beside their coefficients (or ``None`` to clear one); unlisted
    terms keep any existing edit. Retained fitted rows are recomputed from the
    revision, which needs the training rows. Where the revision leaves a retained row
    with no value of a parameter (its predictor outside the link's declared domain),
    the revision stands without retained rows, as a SuperGLM edit scored on rows with
    no prediction stands without fit statistics: a reader that needs the rows is given
    them, and a score of that row is refused by name.
    """
    if isinstance(edited_terms, str):
        raise TypeError("edited_terms must be a sequence of term names, not one string")
    state = model.fit_state
    state.know_spread(model.family)  # Record score spread on the original fit before rows refresh.
    earlier = state.hand_edit
    repaired_now = {repair.term for repair in repairs}
    kept = () if earlier is None else earlier.repairs
    edit = HandEdit(
        coefficients,
        (*(() if earlier is None else earlier.edited_terms), *edited_terms),
        (*(record for record in kept if record.term not in repaired_now), *repairs),
    )
    check_hand_edit(edit, state.layout, state.result.coefficients)
    if drawn:
        compiled = tuple(_with_curves(built, drawn) for built in state.compiled_predictors)
        state = replace(state, compiled_predictors=compiled)
        model = replace(model, _fit_state=state)
    rows = state.retained_rows if refresh_training_rows else None
    if rows is not None:
        from superglm.model.base import NoPredictedMeanError

        try:
            rows = _recomputed_rows(model, rows, edit, X_train)
        except NoPredictedMeanError:
            rows = None
    return replace(model, _fit_state=replace(state, hand_edit=edit, retained_rows=rows))


__all__ = [
    "CORRECTED_COVARIANCE_NEEDS_THE_FIT",
    "EditedCoefficientsWarning",
    "HandEdit",
    "ShapeRepairedWarning",
    "check_hand_edit",
    "revised_model",
]
