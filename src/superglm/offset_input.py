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
Downstream code sees an ordinary numeric column.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame, as_eager_frame

#: The column name under which a model reads its own offset.
OFFSET = "(offset)"

#: Fewer distinct offset values than this is a categorical, not a smooth.
_MIN_SMOOTH_VALUES = 4


def offset_smooth(k: int | None = None, **spline_options: Any):
    """Return a penalised smooth of the model's own offset, as a declared term.

    The term is ``Spline(select=True, ...)`` bound to :data:`OFFSET`. It adds
    ``f(o)`` to the linear predictor and keeps the offset itself, so the model
    reads ``eta = X beta + o + f(o)``. The smooth is centred over the fit rows
    like every spline, so its straight line is identified against the
    intercept, and ``select=True`` gives that line its own penalty (Marra and
    Wood 2011): REML can shrink the term to nothing, which is the offset as
    declared, or to a straight line, which frees the offset's slope.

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
        works as a ``features=`` value keyed by :data:`OFFSET`. A SuperLSS
        does not read it yet and refuses it, naming the predictor.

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


def model_reads_offset(model) -> bool:
    """Whether a SuperGLM's configured terms read :data:`OFFSET`."""
    from superglm.model.fit_ops import _required_fit_columns

    return OFFSET in _required_fit_columns(model)


def _offset_vector(offset, n_rows: int) -> NDArray[np.float64]:
    from superglm.model.input_validation import validate_prediction_offset

    values = validate_prediction_offset(offset, n_rows)
    if values is None:
        raise ValueError(
            f"This model has a smooth of its offset (a term on {OFFSET!r}), so it reads the "
            "offset as an input; pass offset= with the same values the rows carry"
        )
    return values


def _with_column(frame: EagerFrame, values: NDArray[np.float64]) -> EagerFrame:
    """``frame`` with :data:`OFFSET` appended, in the same backend."""
    if frame.backend == "pandas":
        native = frame.native
        assert isinstance(native, pd.DataFrame)
        return as_eager_frame(native.assign(**{OFFSET: values}))
    import polars as pl

    return as_eager_frame(frame.native.with_columns(pl.Series(OFFSET, values)))  # type: ignore[attr-defined]


def offset_frame(model, X, offset, *, fitting: bool = False):
    """Return ``X`` as the model reads it: with :data:`OFFSET` when a term reads it.

    A model without such a term gets ``X`` back unchanged. A caller's frame
    that already has a column named :data:`OFFSET` is refused, as is a
    missing offset. A library frame that already carries the column (an
    internal re-entry, or the fit's retained frame) passes through. ``fitting`` adds the fit-time rule
    that a smooth needs at least four distinct offset values.
    """
    if not model_reads_offset(model):
        return X
    if X is getattr(model, "_fit_X_ref", None) or (
        isinstance(X, EagerFrame) and OFFSET in X.columns
    ):
        return X
    frame = as_eager_frame(X)
    if OFFSET in frame.columns:
        raise ValueError(
            f"X already has a column named {OFFSET!r}, which is the name this model gives its "
            "own offset; rename that column and pass the offset as offset="
        )
    values = _offset_vector(offset, len(frame))
    if fitting:
        distinct = int(np.unique(values).size)
        if distinct < _MIN_SMOOTH_VALUES:
            raise ValueError(
                f"This offset takes {distinct} value{'s' if distinct != 1 else ''}, too few for "
                "a smooth. Add the column it was computed from as a categorical instead"
            )
    return _with_column(frame, values)


__all__ = ["OFFSET", "model_reads_offset", "offset_frame", "offset_smooth"]
