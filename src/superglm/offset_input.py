"""The model's own offset as an input column: ``OFFSET`` and ``offset_smooth``.

An offset is a regressor whose coefficient is fixed at 1 (Goldburd, Khare,
Tevet and Guller, *GLMs for Insurance Rating*, CAS Monograph 5, 2nd ed.,
section 2.6). Naming ``OFFSET`` as a term's column lets a model learn a
departure from that fixed line, ``eta = X beta + o + f(o)``, with the offset
kept. ``offset_smooth`` is the usual departure: a penalised spline of the
offset with ``select=True``, whose second penalty acts on the straight line
the wiggle penalty leaves free (Marra and Wood 2011, *CSDA* 55(7),
2372-2387; mgcv's ``gam.selection`` documentation), so smoothing-parameter
selection can shrink the term to zero (the offset as it was), to a line (a
free slope), or keep a bend.

The column exists only inside the library: every boundary that receives an
offset (a fit's input validation and prediction) reads the caller's frame
with one more column, ``"(offset)"``, holding the offset passed with it.
Downstream code sees an ordinary numeric column. A ``SuperLSS`` declares each
predictor's offset as a column of ``X`` (or through :func:`offset` /
:class:`BoundOffset` inside a parameter's term list), so there the term is a
term on that column (``predictor_offset_features``) and no frame changes.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame, as_eager_frame

#: The column name under which a model reads its own offset.
OFFSET = "(offset)"

#: Fewer distinct offset values than this is a categorical, not a smooth.
_MIN_SMOOTH_VALUES = 4

#: The native frames ``offset_frame`` made, by id: their :data:`OFFSET` column is the
#: library's, holding the offset of the call that made them.
_LIBRARY_FRAMES: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()


@dataclass(frozen=True, eq=False)
class BoundOffset:
    """Offset declaration for one ``SuperLSS`` parameter, returned by :func:`~superglm.offset`.

    ``sources`` holds the normalised column names and read-only row arrays,
    which are summed on the link scale.
    """

    sources: tuple[Any, ...] = field(repr=False)


def offset(source: Any) -> BoundOffset:
    """Return an offset declaration for a ``SuperLSS`` parameter's term list.

    An offset is added on the link scale with fixed coefficient 1; no
    logarithm is taken, and it adds no fitted coefficient or EDF. Multiple
    ``offset(...)`` entries in one list sum. Equivalent to passing ``offset=``
    to a family helper; for ``SuperGLM``, pass ``offset=`` to the fit call
    instead.

    Parameters
    ----------
    source : column name, array-like, or sequence of sources
        A column of ``X``, a one-dimensional row array (copied and made
        read-only), or a list or tuple of these to sum. On new rows, columns
        are read from the prediction frame while array sources require a
        replacement in ``offsets=``.

    Returns
    -------
    BoundOffset
        Offset declaration for a parameter's term list in ``SuperLSS``.

    Examples
    --------
    >>> import superglm as sg
    >>> model = sg.SuperLSS(
    ...     sg.NegativeBinomialLS(), mean=[sg.s("age"), sg.offset("log_cover")]
    ... )
    >>> model.predictors[0].offset
    ('log_cover',)
    """
    from superglm.distributional.offsets import normalize_offset

    return BoundOffset(normalize_offset(source) or ())


def offset_smooth(k: int | None = None, **spline_options: Any):
    """Return a penalised smooth of the model's own offset, as a declared term.

    The term is ``Spline(select=True, ...)`` bound to :data:`OFFSET`. It adds
    ``f(o)`` to the linear predictor and keeps the offset itself, so the model
    reads ``eta = X beta + o + f(o)``. The smooth is centred over the fit rows
    like every spline, so its straight line is identified against the
    intercept, and ``select=True`` gives that line its own penalty (Marra and
    Wood 2011): REML can shrink the term to nothing, which is the offset as
    declared, or to a straight line, which frees the offset's slope.

    Use this term only when the offset is known at the moment of prediction.
    A prediction then reads the offset as something known about the row, so
    asked for a full year it answers for rows that ran a full year. Where
    cover can end early and a full-year prediction is wanted, leave this term
    out and keep the plain offset.

    Fit and predict with ``offset=`` exactly as before; nothing else is
    passed. A model holding this term refuses a fit or prediction without an
    offset.

    Parameters
    ----------
    k : int, optional
        Basis dimension, as ``Spline(k=...)``. The spline default when unset.
    **spline_options
        Any other ``Spline`` option (``kind``, ``knot_strategy`` and so on).
        ``select`` is always true.

    Returns
    -------
    BoundTerm
        A declaration for ``SuperGLM(terms=...)``. Its specification also
        works as a ``features=`` value keyed by :data:`OFFSET`. In a SuperLSS
        predictor it is a smooth of that predictor's own offset, which must be
        one column of X: the term is then a term on that column, named by it
        (``predictor_offset_features``).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import superglm as sg
    >>> rng = np.random.default_rng(0)
    >>> n = 2_000
    >>> X = pd.DataFrame({"area": rng.choice(["a", "b"], n)})
    >>> exposure = rng.uniform(0.05, 1.0, n)
    >>> y = rng.poisson(0.1 * exposure**0.7)
    >>> model = sg.SuperGLM(
    ...     family="poisson",
    ...     terms=[sg.cat("area"), sg.offset_smooth(k=6)],
    ... )
    >>> model = model.fit_reml(X, y, offset=np.log(exposure))
    >>> model.predict(X.head(2), offset=np.log(exposure[:2])).shape
    (2,)
    """
    from superglm.features.spline import Spline
    from superglm.terms import BoundTerm

    options = dict(spline_options)
    options.pop("select", None)
    return BoundTerm(OFFSET, Spline(k=k, select=True, **options))


def predictor_offset_features(
    predictor: str,
    features: dict,
    sources: tuple | None,
    interactions: tuple = (),
    interaction_specs: Mapping[str, Any] | None = None,
) -> dict:
    """A SuperLSS predictor's ``features`` with its term on :data:`OFFSET` keyed by its offset column.

    SuperLSS reads a predictor's column-declared offset from X on every path
    that builds that predictor's design: the fit, prediction, prediction
    designs, term grids and the editor's views. So a smooth of the
    predictor's own offset is a term on that same column, and needs nothing
    added to any frame. Each predictor resolves to its own column. The term
    keeps its place among the features and is named by the column.

    A predictor whose offset is not exactly one column (a row array, or
    several sources summed) has no column to read on new rows, and is
    refused, as is a term on the column already, or an interaction naming
    :data:`OFFSET`.
    """
    # Malformed interactions are left to the predictor's own checks and messages.
    specs = interaction_specs if isinstance(interaction_specs, Mapping) else {}
    reads = [name for name, spec in specs.items() if OFFSET in getattr(spec, "parent_names", ())]
    reads += [
        " x ".join(map(str, pair))
        for pair in interactions
        if isinstance(pair, tuple) and OFFSET in pair
    ]
    if OFFSET not in features and not reads:
        return features
    columns = [source for source in sources or () if isinstance(source, str)]
    if not sources:
        raise ValueError(
            f"The {predictor!r} predictor has a smooth of its offset ({OFFSET!r}) but declares "
            'no offset; declare the column it reads with offset=, as in offset="log_exposure"'
        )
    if len(sources) != 1 or len(columns) != 1:
        what = "a row array" if not columns else "a sum of several sources"
        raise ValueError(
            f"The {predictor!r} predictor has a smooth of its offset, which SuperLSS reads "
            f"from a column of X, but its offset is {what}. Add the offset to X as one column "
            'and declare it with offset="<that column>"'
        )
    (column,) = columns
    if reads:
        raise ValueError(
            f"The {predictor!r} predictor's interaction {reads[0]!r} names {OFFSET!r}. In "
            f"SuperLSS the offset is the column {column!r}; name {column!r} in the interaction"
        )
    if column in features:
        raise ValueError(
            f"The {predictor!r} predictor has a smooth of its offset, which is a term on its "
            f"offset column {column!r}, and a term on {column!r} as well; keep one of them"
        )
    return {(column if name == OFFSET else name): spec for name, spec in features.items()}


def model_reads_offset(model) -> bool:
    """Whether a SuperGLM's configured terms read :data:`OFFSET`."""
    from superglm.model.fit_ops import _required_fit_columns

    return OFFSET in _required_fit_columns(model)


def _smooths_offset(model) -> bool:
    """Whether a SuperGLM fits a smooth (a spline) on :data:`OFFSET`, not another term."""
    from superglm.features.spline import _SplineBase

    config = model._config
    return OFFSET in (config.splines or ()) or any(
        name == OFFSET and isinstance(spec, _SplineBase) for name, spec in config.feature_templates
    )


def _offset_vector(offset, frame: EagerFrame) -> NDArray[np.float64]:
    from superglm.model.input_validation import validate_prediction_offset

    values = validate_prediction_offset(offset, len(frame), frame=frame)
    if values is None:
        raise ValueError(
            f"This model has a smooth of its offset (a term on {OFFSET!r}), so it reads the "
            "offset as an input; pass offset= with the same values the rows carry"
        )
    return values


def _with_column(frame: EagerFrame, values: NDArray[np.float64]) -> EagerFrame:
    """``frame`` with :data:`OFFSET` set to ``values``, in the same backend, remembered as the library's."""
    if frame.backend == "pandas":
        native = frame.native
        assert isinstance(native, pd.DataFrame)
        made = native.assign(**{OFFSET: values})
    else:
        import polars as pl

        made = frame.native.with_columns(pl.Series(OFFSET, values))  # type: ignore[attr-defined]
    _LIBRARY_FRAMES[id(made)] = made
    return as_eager_frame(made)


def _made_here(native) -> bool:
    """Whether ``offset_frame`` made ``native``, so its :data:`OFFSET` column is the library's."""
    return _LIBRARY_FRAMES.get(id(native)) is native


def remember_retained_frame(model) -> None:
    """Mark a restored model's retained frame as the library's, as it was when the fit made it."""
    native = getattr(model, "_fit_X_ref", None)
    if native is not None and OFFSET in as_eager_frame(native).columns:
        _LIBRARY_FRAMES[id(native)] = native


def offset_frame(model, X, offset, *, fitting: bool = False):
    """Return ``X`` as the model reads it: with :data:`OFFSET` when a term reads it.

    A model without such a term gets ``X`` back unchanged. A caller's frame
    that already has a column named :data:`OFFSET` is refused, as is a
    missing offset. A library frame that already carries the column (this
    model's retained frame, an internal re-entry, or another model's retained
    frame, as a refit clone receives it) has the column rebuilt from
    ``offset``, so a supplied offset always wins. This model's retained frame
    and an internal re-entry pass through unchanged when ``offset`` is absent
    or equals the column they carry. ``fitting`` adds the fit-time rule that
    a smooth needs at least four distinct offset values.
    """
    if not model_reads_offset(model):
        if isinstance(offset, pd.Series):
            from superglm.model.input_validation import check_offset_index

            check_offset_index(offset, as_eager_frame(X))
        return X
    frame = as_eager_frame(X)
    carried = OFFSET in frame.columns
    own = carried and (X is getattr(model, "_fit_X_ref", None) or isinstance(X, EagerFrame))
    if own and offset is None:
        return X
    if carried and not (own or _made_here(frame.native)):
        raise ValueError(
            f"X already has a column named {OFFSET!r}, which is the name this model gives "
            "its own offset; rename that column and pass the offset as offset="
        )
    values = _offset_vector(offset, frame)
    if own and np.array_equal(values, frame.column_array(OFFSET, dtype=np.float64)):
        return X
    if carried:
        native = frame.native
        if isinstance(native, pd.DataFrame):
            frame = as_eager_frame(native.drop(columns=[OFFSET]))
        else:
            frame = as_eager_frame(native.drop(OFFSET))
    if fitting and _smooths_offset(model):
        distinct = int(np.unique(values).size)
        if distinct < _MIN_SMOOTH_VALUES:
            raise ValueError(
                f"This offset takes {distinct} value{'s' if distinct != 1 else ''}, too few for "
                "a smooth. Add the column it was computed from as a categorical instead"
            )
    return _with_column(frame, values)


__all__ = [
    "OFFSET",
    "BoundOffset",
    "model_reads_offset",
    "offset",
    "offset_frame",
    "offset_smooth",
    "predictor_offset_features",
    "remember_retained_frame",
]
