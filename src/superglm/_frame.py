"""Private eager-dataframe boundary for model-data operations."""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from narwhals.dependencies import get_polars, is_into_dataframe
from numpy.typing import NDArray

from superglm._row_arrays import as_numbers

# Deliberately the ``TypeAlias`` form, not PEP 695 ``type``: polars is optional,
# so the runtime branch binds a plain ``object`` while the checked branch names
# ``pl.DataFrame``; a conditional ``type`` statement resolves less predictably.
if TYPE_CHECKING:
    import polars as pl

    FrameLike: TypeAlias = pd.DataFrame | pl.DataFrame  # noqa: UP040
else:
    FrameLike: TypeAlias = object  # noqa: UP040

type FrameBackend = Literal["pandas", "polars"]
type ColumnKind = Literal["numeric", "boolean", "categorical", "unsupported"]


def _select_pandas_columns(
    frame: pd.DataFrame,
    columns: tuple[object, ...],
) -> pd.DataFrame:
    """Select exact labels positionally without pandas coercing falsey keys."""
    positions: list[int] = []
    for column in columns:
        location = frame.columns.get_loc(column)
        if not isinstance(location, int | np.integer):
            raise ValueError("X columns must be unique")
        positions.append(int(location))
    return frame.iloc[:, positions]


def _holds_plain_dates(dtype: Any) -> bool:
    """Return whether a Polars dtype holds timezone-naive dates or durations."""
    return isinstance(dtype, nw.Date | nw.Duration) or (
        isinstance(dtype, nw.Datetime) and dtype.time_zone is None
    )


@dataclass
class EagerFrame:
    """One operation-local view of a supported native eager dataframe."""

    native: FrameLike
    backend: FrameBackend
    _frame: nw.DataFrame | None
    _arrays: dict[object, NDArray] = field(default_factory=dict, repr=False)
    # Level columns coded for this frame's prediction, kept for the operation (see
    # ``prediction_design.label_columns``): a second pass over the same frame reads them back.
    _label_columns: dict[object, Any] = field(default_factory=dict, repr=False)
    # Cached QR factors of interaction columns over these rows, keyed by ``(id(spec), term)``
    # (``terms._with_row_factors``); each entry holds ``spec`` so its ``id`` is not reused, and
    # ``SuperLSS`` shares one dict across views of its retained training frame.
    _row_factors: dict[tuple[int, Any], tuple[Any, NDArray]] = field(
        default_factory=dict, repr=False
    )
    # Columns already verified by ``features.missing.check_numbers`` (checked once across chunks),
    # keyed by ``(name, blanks_allowed)``.
    _finite_columns: set[object] = field(default_factory=set, init=False, repr=False)
    _schema: Mapping[str, Any] | None = field(default=None, init=False, repr=False)
    _polars_digests: dict[tuple[object, ...], bytes] = field(
        default_factory=dict, init=False, repr=False
    )
    _pandas_digests: dict[tuple[tuple[object, ...] | None, bool], bytes] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def _polars_frame(self) -> nw.DataFrame:
        """Return the Narwhals view used only by the Polars backend."""
        if self.backend != "polars" or self._frame is None:
            raise RuntimeError("Narwhals dataframe state is available only for Polars inputs")
        return self._frame

    @property
    def _polars_schema(self) -> Mapping[str, Any]:
        """Return the operation-local Polars schema without repeated full scans."""
        if self._schema is None:
            self._schema = self._polars_frame.schema
        return self._schema

    @property
    def columns(self) -> tuple[object, ...]:
        """Return column names in native order."""
        if self.backend == "pandas":
            return tuple(cast(pd.DataFrame, self.native).columns)
        return tuple(self._polars_frame.columns)

    def __len__(self) -> int:
        if self.backend == "pandas":
            return len(cast(pd.DataFrame, self.native))
        return len(self._polars_frame)

    def require_columns(self, names: tuple[object, ...]) -> None:
        """Raise once with every required column absent from the frame."""
        required = tuple(dict.fromkeys(names))
        available = set(self.columns)
        missing = [name for name in required if name not in available]
        if missing:
            raise ValueError(f"X is missing required columns: {missing}")

    def column_kind(self, name: object) -> ColumnKind:
        """Classify one logical column for feature auto-detection."""
        if self.backend == "pandas":
            dtype = cast(pd.DataFrame, self.native)[cast(Any, name)].dtype
            if pd.api.types.is_bool_dtype(dtype):
                return "boolean"
            if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype):
                return "numeric"
            if (
                pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)
            ):
                return "categorical"
            return "unsupported"

        polars_name = cast(str, name)
        dtype = self._polars_schema[polars_name]
        if isinstance(dtype, nw.Boolean):
            return "boolean"
        if isinstance(dtype, nw.Decimal):
            # pandas stores Decimal values as object/categorical candidates;
            # preserve that established design structure across backends.
            return "categorical"
        if isinstance(dtype, nw.dtypes.NumericType):
            return "numeric"
        if isinstance(dtype, nw.String | nw.Categorical | nw.Enum):
            return "categorical"
        if str(cast(Any, self.native).schema[polars_name]) == "Null":
            return "categorical"  # All-null column: matches pandas object column of None.
        return "unsupported"

    def column_dtype(self, name: object) -> str:
        """Return a backend-neutral display name for one logical dtype."""
        if self.backend == "pandas":
            return str(cast(pd.DataFrame, self.native)[cast(Any, name)].dtype)
        return str(self._polars_schema[cast(str, name)])

    def column_declared_categories(self, name: object) -> list | None:
        """Return dtype-declared categories, or None when the dtype has none.

        Only dtypes that DECLARE a universe qualify (pandas CategoricalDtype,
        Polars Enum). A plain Polars Categorical is an encoding, not a
        declaration, and returns None.
        """
        if self.backend == "pandas":
            pandas_dtype = cast(pd.DataFrame, self.native)[cast(Any, name)].dtype
            if isinstance(pandas_dtype, pd.CategoricalDtype):
                return pandas_dtype.categories.tolist()
            return None
        polars_dtype = self._polars_schema[cast(str, name)]
        if isinstance(polars_dtype, nw.Enum):
            return list(polars_dtype.categories)
        return None

    def _extract_column(self, name: object) -> NDArray:
        if self.backend == "pandas":
            return np.asarray(cast(pd.DataFrame, self.native)[cast(Any, name)])
        column = cast(Any, self.native).get_column(cast(str, name))
        return np.asarray(column.to_numpy())

    def refuse_unsupported(self, name: object, *, dates: bool = False) -> None:
        """Raise ``ValueError`` for a Polars column outside numeric, boolean, and label dtypes; ``dates=True`` also allows timezone-naive dates and durations."""
        if self.backend != "polars" or self.column_kind(name) != "unsupported":
            return
        if not (dates and _holds_plain_dates(self._polars_schema[cast(str, name)])):
            raise ValueError(
                f"X column {name!r} has unsupported dtype {self.column_dtype(name)!r}; "
                "convert it to numeric, boolean, string, categorical, or enum data"
            )

    def column_array(self, name: object, *, dtype=None) -> NDArray:
        """Return one logical column, extracting its native data at most once."""
        if name not in self._arrays:
            self.refuse_unsupported(name, dates=True)
            values = self._extract_column(name)
            if values.ndim != 1:
                raise ValueError(
                    f"X column {name!r} must yield one-dimensional scalar values; "
                    f"got shape {values.shape}"
                )
            self._arrays[name] = values
        values = self._arrays[name]
        return values if dtype is None else np.asarray(as_numbers(values), dtype=dtype)

    def column_labels(self, name: object) -> Any:
        """One column's labels to be coded: pandas' Arrow strings as they are, else its array.

        pandas codes Arrow strings where they lie, with no Python string for each row.
        """
        labels = self.arrow_strings(name)
        return self.column_array(name) if labels is None else labels

    def arrow_strings(self, name: object) -> pd.arrays.ArrowStringArray | None:
        """One column as pandas' Arrow string array, or None when it is held any other way."""
        if self.backend != "pandas":
            return None
        column = cast(pd.DataFrame, self.native)[cast(Any, name)]
        # A label that selects several columns gives a frame, which ``column_array`` refuses.
        values = column.array if isinstance(column, pd.Series) else None
        return values if isinstance(values, pd.arrays.ArrowStringArray) else None

    def take_rows(self, indices: NDArray[np.integer]) -> FrameLike:
        """Return a positional native row selection in the same backend."""
        row_indices = np.asarray(indices)
        if row_indices.ndim != 1 or not np.issubdtype(row_indices.dtype, np.integer):
            raise ValueError("row indices must be a one-dimensional integer array")
        if self.backend == "pandas":
            return cast(pd.DataFrame, self.native).iloc[row_indices]
        return cast(Any, self.native)[row_indices.tolist()]

    def select_native(self, columns: tuple[object, ...]) -> FrameLike:
        """Return a non-empty native column selection in requested order."""
        if not columns:
            raise ValueError(
                "empty native column selection cannot preserve Polars row count; "
                "retain the original frame with an explicit empty feature configuration"
            )
        self.require_columns(columns)
        if self.backend == "pandas":
            return _select_pandas_columns(cast(pd.DataFrame, self.native), columns)
        return cast(Any, self.native).select(list(columns))

    def digest(
        self,
        columns: tuple[object, ...] | None = None,
        *,
        include_index: bool = True,
    ) -> bytes:
        """Hash selected logical contents for retained fit-data verification."""
        # Operation-local, like ``_arrays``: owned by this adapter, which lives for one
        # operation on a frame that operation does not change, so one digest per key
        # serves every check the operation makes. A fit stores its data guard and its
        # geometry guard from one adapter, and on Polars the second reuses the first's
        # digest; a post-fit repair checks its retained frame and stores its new guard
        # through one adapter.
        if self.backend == "pandas":
            key = (None if columns is None else tuple(columns), include_index)
            if key not in self._pandas_digests:
                for with_index, found in self._pandas_digests_of(columns, include_index).items():
                    self._pandas_digests[key[0], with_index] = found
            return self._pandas_digests[key]

        selected = self.columns if columns is None else tuple(columns)
        self.require_columns(selected)
        if selected not in self._polars_digests:
            digest = hashlib.blake2b(digest_size=16, person=b"superglm-fit-pl1")
            digest.update(repr((len(self), len(selected))).encode("utf-8"))
            for name in selected:
                column = cast(Any, self.native).get_column(cast(str, name))
                dtype = self._polars_schema[cast(str, name)]
                _update_polars_column(digest, str(name), column, dtype)
            self._polars_digests[selected] = digest.digest()
        return self._polars_digests[selected]

    def _pandas_digests_of(
        self, columns: tuple[object, ...] | None, include_index: bool
    ) -> dict[bool, bytes]:
        """The digest of *columns* without the frame's index and, if asked for, the one with it.

        A fit stores both, and nearly all of either is hashing the columns, so one pass
        over them forms the two. Without ``include_index`` the index is never read.
        """
        native = cast(pd.DataFrame, self.native)
        # Every column in native order selects the frame itself, which hashes as the selection.
        whole = columns is None or tuple(columns) == tuple(native.columns)
        guarded = native if whole else _select_pandas_columns(native, cast(tuple, columns))
        metadata = tuple((repr(name), str(dtype)) for name, dtype in guarded.dtypes.items())
        header = repr((guarded.shape, metadata)).encode("utf-8")
        n_rows, width = guarded.shape
        folds = {False: _RowHashes(n_rows, width)}
        if include_index:
            folds[True] = _RowHashes(n_rows, width + 1)
        for _, column in guarded.items():
            hashes = _pandas_column_hashes(column)
            for fold in folds.values():
                fold.add(hashes)
            del hashes  # not held while the next column's are formed
        if include_index:
            folds[True].add(_pandas_hashes(guarded.index))
        digests = {}
        for with_index, fold in folds.items():
            digest = hashlib.blake2b(header, digest_size=16, person=b"superglm-fit-v1")
            if width or with_index:
                digest.update(fold.finished().data)
            digests[with_index] = digest.digest()
        return digests

    @property
    def digest_scheme(self) -> str:
        """Name of the scheme :meth:`digest` computes for this backend."""
        return PANDAS_DIGEST_SCHEME if self.backend == "pandas" else POLARS_DIGEST_SCHEME

    def legacy_polars_digest(self, columns: tuple[object, ...] | None = None) -> bytes:
        """Recompute the fit-time digest that releases before the scheme tag stored.

        It hashed rows with Polars' own ``hash_rows`` (four seeds), whose values
        Polars documents as unstable across versions and whose seeds 2.0 removed.
        Raises :class:`LegacyDigestUnavailableError` where it cannot be recomputed.
        """
        selected = self.columns if columns is None else tuple(columns)
        self.require_columns(selected)
        digest = hashlib.blake2b(digest_size=16, person=b"superglm-fit-v1")
        metadata = tuple(
            (repr(name), str(self._polars_schema[cast(str, name)])) for name in selected
        )
        digest.update(repr(((len(self), len(selected)), metadata)).encode("utf-8"))
        if selected:
            native = cast(Any, self.native).select(list(selected))
            if "seed_1" not in inspect.signature(native.hash_rows).parameters:
                raise LegacyDigestUnavailableError(
                    "this Polars has no four-seed hash_rows; the earlier digest cannot be recomputed"
                )
            row_hashes = native.hash_rows(seed=0, seed_1=1, seed_2=2, seed_3=3).to_numpy()
            digest.update(np.ascontiguousarray(row_hashes, dtype=np.uint64).data)
        return digest.digest()


# The combination rule in _RowHashes follows pandas.core.util.hashing.combine_hash_arrays
# in pandas 3.0.5. The pandas licence for that code follows.
#
# BSD 3-Clause License
#
# Copyright (c) 2008-2011, AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team
# All rights reserved.
#
# Copyright (c) 2011-2026, Open source contributors.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
class _RowHashes:
    """A frame's row hashes as ``pd.util.hash_pandas_object`` gives them, formed a part at a time.

    A part is one column, or the index after them all. pandas combines a row's parts as
    CPython's tuple hash did before 3.8, and each multiplier depends on how many parts
    follow. Saved digests hold the result, so the constants are part of ``pandas-hash-v1``
    and never change.
    """

    def __init__(self, n_rows: int, parts: int) -> None:
        self._values = np.full(n_rows, 0x345678, dtype=np.uint64)
        self._left = parts
        self._multiplier = 1000003

    def add(self, hashes: NDArray[np.uint64]) -> None:
        """Fold in the hashes of the next part, in the frame's order."""
        self._values ^= hashes
        self._values *= np.uint64(self._multiplier)
        self._multiplier += 82520 + 2 * self._left
        self._left -= 1

    def finished(self) -> NDArray[np.uint64]:
        """The row hashes, once every part is in."""
        self._values += np.uint64(97531)
        return self._values


def _pandas_hashes(values: pd.Series | pd.Index) -> NDArray[np.uint64]:
    """pandas' hash of every element."""
    hashed = pd.util.hash_pandas_object(values, index=False, categorize=True)
    return hashed.to_numpy(dtype=np.uint64, copy=False)


def _pandas_column_hashes(column: pd.Series) -> NDArray[np.uint64]:
    """:func:`_pandas_hashes`, without a Python string for every row of an Arrow string column.

    pandas too hashes each distinct string once, but finds them among the rows' Python
    strings; ``pd.factorize`` codes Arrow strings where they lie.
    """
    values = column.array
    if not isinstance(values, pd.arrays.ArrowStringArray):
        return _pandas_hashes(column)
    codes, labels = pd.factorize(values)
    distinct = np.asarray(labels, dtype=object)
    if any("\0" in label for label in distinct):
        # pandas reads a label only up to its NUL, and hashes those that agree so far as one.
        return _pandas_hashes(column)
    # A missing value is coded -1, which reads the last entry: the hash pandas gives it.
    hashes = np.append(
        pd.util.hash_array(distinct, categorize=False), np.uint64(np.iinfo(np.uint64).max)
    )
    return hashes[codes]


class LegacyDigestUnavailableError(RuntimeError):
    """The Polars row-hash digest of an earlier release cannot be recomputed here."""


PANDAS_DIGEST_SCHEME = "pandas-hash-v1"
POLARS_DIGEST_SCHEME = "polars-values-v1"


def _polars_dtype_tag(dtype: Any) -> str:
    """Name a Narwhals dtype the same way under every Polars version."""
    extra: tuple[Any, ...] = ()
    if isinstance(dtype, nw.Datetime):
        extra = (dtype.time_unit, dtype.time_zone)
    elif isinstance(dtype, nw.Duration):
        extra = (dtype.time_unit,)
    elif isinstance(dtype, nw.Enum):
        extra = tuple(dtype.categories)
    return repr((type(dtype).__name__, *extra))


def _update_segment(digest: Any, data: bytes | NDArray) -> None:
    """Feed one length-prefixed byte segment, so adjacent segments cannot blur."""
    raw = data.view(np.uint8) if isinstance(data, np.ndarray) else data
    digest.update(len(raw).to_bytes(8, "little"))
    digest.update(raw)


_TEXT_CHUNK_ROWS = 1 << 16


def _update_polars_text(digest: Any, column: Any) -> None:
    """Feed a string, categorical or enum column as its lengths, then its UTF-8 bytes.

    The stream is one length segment (little-endian uint32 per row, 0 for a null) and
    one text segment (the non-null values joined, prefixed by their total byte
    length).  Both are produced in slices of ``_TEXT_CHUNK_ROWS`` rows, so only a
    slice's text is held at once; the stream equals the one a single join would give.
    """
    string = get_polars().String
    n = len(column)
    lengths = np.empty(n, dtype="<u4")
    for start in range(0, n, _TEXT_CHUNK_ROWS):
        part = column.slice(start, _TEXT_CHUNK_ROWS).cast(string)
        lengths[start : start + len(part)] = part.str.len_bytes().fill_null(0).to_numpy()
    _update_segment(digest, lengths)
    digest.update(int(lengths.sum(dtype=np.uint64)).to_bytes(8, "little"))
    for start in range(0, n, _TEXT_CHUNK_ROWS):
        part = column.slice(start, _TEXT_CHUNK_ROWS).cast(string).drop_nulls()
        if len(part):
            digest.update(part.str.join("").to_list()[0].encode("utf-8"))


def _update_polars_column(digest: Any, name: str, column: Any, dtype: Any) -> None:
    """Feed one Polars column's values to *digest* without using Polars' hash.

    Polars documents its hash values as unstable across versions, so a stored
    digest must come from the data itself: the dtype tag, the null mask and the
    value bytes (little-endian numbers, UTF-8 text with its lengths, a decimal as
    its scale and the text of its unscaled integers).
    """
    digest.update(repr((name, _polars_dtype_tag(dtype), len(column))).encode("utf-8"))
    nulls = column.null_count()
    mask = column.is_null().to_numpy() if nulls else np.zeros(0, dtype=np.bool_)
    _update_segment(digest, np.ascontiguousarray(mask, dtype=np.bool_))
    if isinstance(dtype, nw.Date | nw.Datetime | nw.Duration | nw.Time):
        column, dtype = column.to_physical(), None
    if isinstance(dtype, nw.String | nw.Categorical | nw.Enum):
        _update_polars_text(digest, column)
        return
    if isinstance(dtype, nw.Decimal):
        # The unscaled integers as text, after the scale they count in.
        digest.update(repr(("scale", column.dtype.scale)).encode("utf-8"))
        _update_polars_text(digest, column.to_physical())
        return
    is_bool = isinstance(dtype, nw.Boolean)
    if (
        dtype is None
        or is_bool
        or (isinstance(dtype, nw.dtypes.NumericType) and not isinstance(dtype, nw.Decimal))
    ):
        values = (column.fill_null(False if is_bool else 0) if nulls else column).to_numpy()
        if values.dtype.kind in "biuf":
            if values.dtype.kind == "f" and np.isnan(values).any():
                values = np.where(np.isnan(values), np.nan, values)
            _update_segment(
                digest, np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<"))
            )
            return
    # Binary, nested and 128-bit columns: Python's repr of the values.
    _update_segment(digest, repr(column.to_list()).encode("utf-8"))


def as_eager_frame(value: Any) -> EagerFrame:
    """Return one adapter for a supported eager native dataframe."""
    if isinstance(value, EagerFrame):
        return value
    if isinstance(value, pd.DataFrame):
        if not value.columns.is_unique:
            raise ValueError("X columns must be unique")
        return EagerFrame(
            native=value,
            backend="pandas",
            _frame=None,
        )
    polars = get_polars()
    if polars is not None and isinstance(value, polars.LazyFrame):
        raise ValueError(
            "X must be an eager Polars DataFrame; call collect() on the LazyFrame first"
        )
    if polars is None or not isinstance(value, polars.DataFrame):
        raise ValueError("X must be a pandas or eager Polars DataFrame")
    try:
        frame = cast(
            nw.DataFrame,
            nw.from_native(
                value,
                eager_only=True,
                pass_through=False,
                series_only=False,
                allow_series=False,
            ),
        )
    except TypeError as exc:
        raise ValueError("X must be a pandas or eager Polars DataFrame") from exc
    if frame.implementation.is_polars():
        return EagerFrame(native=cast(FrameLike, value), backend="polars", _frame=frame)
    raise ValueError("X must be a pandas or eager Polars DataFrame")


def _is_polars_lazy_frame(value: object) -> bool:
    """Identify a loaded Polars LazyFrame without importing Polars."""
    polars = get_polars()
    return polars is not None and isinstance(value, polars.LazyFrame)


def _is_recognized_dataframe(value: object) -> bool:
    """Identify dataframe objects understood by Narwhals, supported or not."""
    return is_into_dataframe(value)


def is_supported_eager_frame(value: object) -> bool:
    """Return whether *value* is a supported eager native dataframe."""
    if isinstance(value, EagerFrame | pd.DataFrame):
        return True
    polars = get_polars()
    return polars is not None and isinstance(value, polars.DataFrame)


__all__ = [
    "ColumnKind",
    "EagerFrame",
    "FrameBackend",
    "FrameLike",
    "as_eager_frame",
    "is_supported_eager_frame",
]
