"""Every scalar family declares where its response lives, so no consumer names a family."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import superglm as sg
import superglm.distributional.families as families
from superglm.distributional.families import ZIP, DirichletLSS, GammaLS, Hurdle
from superglm.distributional.family import ParameterSupport

_REAL_LINE = {"GaussianLS", "SHASHLSS", "StudentTLSS", "TwoPieceNormalLSS"}
_ZERO_INCLUDED = {"GeneralizedParetoLSS", "NegativeBinomialLS", "TweedieLSS", "LomaxLSS"}
_ZERO_INCLUDED |= {"PoissonLS", "Hurdle", "ZIP", "ZIP(tied=True)"}
# A law with a zero part wraps another; it counts where that one does.
_WRAPPING = {"Hurdle": Hurdle(GammaLS()), "ZIP": ZIP(), "ZIP(tied=True)": ZIP(tied=True)}
# Families whose response support is also bounded above at 1.
_SHARES = {"BetaLSS"}
_COUNTS = {"NegativeBinomialLS", "PoissonLS", "ZIP", "ZIP(tied=True)"}
SCALAR_FAMILIES = sorted(
    set(_WRAPPING)
    | _SHARES
    | {
        name
        for name in families.__all__
        if hasattr(getattr(families, name), "parameters")
        and name not in ("DirichletLSS", "MultinomialLSS")
    }
)


@pytest.mark.parametrize("name", SCALAR_FAMILIES)
def test_every_scalar_family_declares_its_response_support(name):
    family = _WRAPPING.get(name) or getattr(families, name)()
    support = getattr(family, "response_support", None)
    assert isinstance(support, ParameterSupport), f"declare response_support on {name}"
    ends = None if name in _REAL_LINE else 0.0, 1.0 if name in _SHARES else None
    assert (support.lower, support.upper) == ends
    assert support.lower_inclusive == (name in _ZERO_INCLUDED)
    assert getattr(family, "count_response", False) is (name in _COUNTS)


@pytest.mark.parametrize("name", [name for name in SCALAR_FAMILIES if name not in _REAL_LINE])
def test_a_negative_response_is_refused_with_its_row(name):
    """A user passing a negative response to a non-negative or positive family would get an error that does not name the offending input row."""
    y = np.array([1.0, 2.0, 1.0, -1.0, 3.0] * 4) / (4.0 if name in _SHARES else 1.0)
    X = pd.DataFrame({"x": np.arange(20.0)})
    family = _WRAPPING.get(name) or getattr(families, name)()
    first = family.parameters[0].name
    with pytest.raises(ValueError, match=r"first at input row 3"):
        sg.SuperLSS(family, **{first: ["x"]}).fit(X, y)


@pytest.mark.pins_behaviour
def test_a_vector_family_declares_no_scalar_support():
    """A family of several values at once has no one support, so its readers must allow None."""
    assert getattr(DirichletLSS(components=("a", "b", "c")), "response_support", None) is None
