"""NEON: what `_validate_categorical_levels` calls a blank, and what it calls an unseen level.

NEON: a blank is a blank in every spelling: `None`, `NaN` of any number type, `pd.NA`, `pd.NaT`.
It is refused as a missing value and never as a level the fit did not see, so `unseen="base"`,
which governs unseen levels only, does not price it.

The membership half is pinned here too, and it is the half with a mechanism
behind it: the validator needs a level *set*, never an ordering. A scan that
reaches for the set by sorting works on the homogeneous columns and fails on the
domains this library actually builds -- `order=[1..6], specials=["MISSING"]` has
no order between its ints and its str.
"""

from __future__ import annotations

import decimal

import numpy as np
import pandas as pd
import pytest

from superglm.features.categorical import _validate_categorical_levels

KNOWN = {"A", "B"}


# ── Blanks ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "sentinel",
    [
        pytest.param(None, id="none"),
        pytest.param(float("nan"), id="python-float-nan"),
        pytest.param(np.float64("nan"), id="numpy-float64-nan"),
        pytest.param(np.float32("nan"), id="numpy-float32-nan"),
        pytest.param(pd.NA, id="pd-NA"),
        pytest.param(pd.NaT, id="pd-NaT"),
        pytest.param(decimal.Decimal("NaN"), id="decimal-nan"),
    ],
)
def test_a_blank_is_reported_as_a_missing_value_however_it_is_spelt(sentinel):
    x = np.array(["A", "B", sentinel], dtype=object)
    with pytest.raises(ValueError, match="missing values"):
        _validate_categorical_levels(x, KNOWN, context="f")


def test_a_float_column_of_nan_is_reported_as_missing_values():
    # Not an object column: the pre-filter has to answer for the homogeneous
    # float case too, where `pd.isna` is a plain `np.isnan` rather than an
    # element-wise null check.
    x = np.array([1.0, 2.0, np.nan])
    with pytest.raises(ValueError, match="missing values"):
        _validate_categorical_levels(x, {1.0, 2.0}, context="f")


# ── Membership needs no ordering ────────────────────────────────────


def test_a_mixed_type_domain_validates_without_an_ordering():
    # `order=[1..6], specials=["MISSING"]` in column form. There is no order
    # between an int and a str, and the validator does not need one.
    x = np.array([1, 2, 3, "MISSING"], dtype=object)
    _validate_categorical_levels(x, {1, 2, 3, 4, 5, 6, "MISSING"}, context="f")


def test_a_mixed_type_domain_still_rejects_an_unseen_level():
    x = np.array([1, 2, "NOT_A_LEVEL"], dtype=object)
    with pytest.raises(ValueError, match="unseen categorical levels") as excinfo:
        _validate_categorical_levels(x, {1, 2, "MISSING"}, context="f")
    assert "NOT_A_LEVEL" in str(excinfo.value)


class _Unorderable:
    """A level that hashes and compares equal, and refuses to be ordered.

    `int` beside `str` is the mixed-type domain this library really builds, but
    it only raises TypeError, which a `try: sort / except TypeError` scan can
    swallow and recover from. This one refuses out of band, so a scan that
    sorts is caught doing it rather than quietly falling back.
    """

    def __init__(self, tag):
        self.tag = tag

    def __hash__(self):
        return hash(self.tag)

    def __eq__(self, other):
        return isinstance(other, _Unorderable) and other.tag == self.tag

    def __lt__(self, other):
        raise AssertionError("the level scan ordered the column; membership needs no order")

    __gt__ = __lt__

    def __repr__(self):
        return f"_Unorderable({self.tag!r})"


def test_a_domain_is_never_ordered_to_answer_membership():
    a, b = _Unorderable("a"), _Unorderable("b")
    x = np.array([a, b, a, b, a], dtype=object)
    _validate_categorical_levels(x, {a, b}, context="f")


def test_an_unseen_level_is_named_without_ordering_the_domain():
    # The reporting path has to survive it too: an unorderable domain must give
    # a clean unseen-level report, not a crash from the error path itself.
    a, b, c = _Unorderable("a"), _Unorderable("b"), _Unorderable("c")
    x = np.array([a, b, c], dtype=object)
    with pytest.raises(ValueError, match="unseen categorical levels") as excinfo:
        _validate_categorical_levels(x, {a, b}, context="f")
    assert "_Unorderable('c')" in str(excinfo.value)


@pytest.mark.parametrize(
    "x",
    [
        pytest.param(np.array(["b", "a", "b"]), id="unicode"),
        pytest.param(np.array(["b", "a", "b"], dtype=object), id="object"),
        pytest.param(pd.Series(["b", "a", "b"]), id="series"),
        pytest.param(pd.Series(["b", "a", "b"]).astype("category"), id="categorical-series"),
        pytest.param(np.array([], dtype=object), id="empty"),
    ],
)
def test_every_clean_column_shape_passes(x):
    _validate_categorical_levels(x, {"a", "b"}, context="f")


def test_a_repeated_level_is_reported_once():
    # The observed side is a set, so a level unseen on 10,000 rows is named once.
    x = np.array(["A"] * 5 + ["Z"] * 5, dtype=object)
    with pytest.raises(ValueError, match="unseen categorical levels") as excinfo:
        _validate_categorical_levels(x, KNOWN, context="f")
    assert str(excinfo.value).count("'Z'") == 1
