"""The ``Literal`` types on enumerated term options match what the runtime takes.

An IDE offers a ``Literal``'s values and a type checker catches a typo, so a
``Literal`` that drifts from the runtime either hides a value the runtime takes
or offers one it refuses. Each case compares a public signature's ``Literal``
with the runtime's own set: the constant its validation reads.
"""

from __future__ import annotations

import inspect
import types
import typing
import warnings

import pytest

import superglm
import superglm.sklearn as sklearn_wrappers
from superglm.distributional.binding import bind_predictor
from superglm.distributional.families import _predictors
from superglm.editor.knots import STRATEGIES as EDITOR_KNOT_STRATEGIES
from superglm.features import (
    categorical,
    factor_smooth,
    missing,
    piecewise,
    random_effect,
    spline,
)
from superglm.features._spline_config import (
    CLOSED_EXTRAPOLATIONS,
    EXTRAPOLATIONS,
    KNOT_STRATEGIES,
    PENALTIES,
)
from superglm.features._spline_ranges import JOINS
from superglm.features.constraint import CONSTRAINT_MODES, RULE_KINDS, ConstraintSpec
from superglm.features.rebuild import SYMBOLIC_BASE_POLICIES
from superglm.links import _LINK_SHORTCUTS, Link
from superglm.types import LAMBDA_POLICY_MODES

_SPLINE_KINDS = (
    spline.PSpline,
    spline.BSplineSmooth,
    spline.NaturalSpline,
    spline.CubicRegressionSpline,
    spline.CardinalCRSpline,
)
_FAMILY_HELPERS = tuple(
    method
    for _, cls in inspect.getmembers(_predictors, inspect.isclass)
    if cls.__module__ == _predictors.__name__
    for name, method in vars(cls).items()
    if inspect.isfunction(method) and not name.startswith("_")
)
_CHANCES = {"zero", "extra_zero", "high_share"}
_PROBABILITY_HELPERS = tuple(m for m in _FAMILY_HELPERS if m.__name__ in _CHANCES)
_OTHER_HELPERS = tuple(m for m in _FAMILY_HELPERS if m not in _PROBABILITY_HELPERS)

_KNOT_STRATEGIES = set(KNOT_STRATEGIES)
_TAKE_PERIOD = (superglm.s, superglm.Spline, spline.CubicRegressionSpline)
_TAKE_NO_PERIOD = tuple(kind for kind in _SPLINE_KINDS if kind not in _TAKE_PERIOD)
_TAKE_BLANKS = (
    superglm.s,
    superglm.cat,
    superglm.Spline,
    *_SPLINE_KINDS,
    superglm.Numeric,
    superglm.Polynomial,
    superglm.Piecewise,
    superglm.Categorical,
    superglm.OrderedCategorical,
)
_TAKE_GROUPS = (superglm.re, superglm.RandomEffect, superglm.FactorSmooth)

# (callables, option, the runtime's set, whether other strings are also taken)
_CASES = [
    ((superglm.s, superglm.Spline), "kind", set(spline._VALID_SPLINE_KINDS), False),
    ((superglm.s, superglm.Spline, *_SPLINE_KINDS), "knot_strategy", _KNOT_STRATEGIES, False),
    ((superglm.s, superglm.Spline, *_SPLINE_KINDS), "penalty", set(PENALTIES), False),
    (_TAKE_PERIOD, "extrapolation", set(CLOSED_EXTRAPOLATIONS), False),
    (_TAKE_NO_PERIOD, "extrapolation", set(EXTRAPOLATIONS), False),
    ((superglm.cat, superglm.Categorical), "base", set(categorical._BASE_POLICIES), True),
    ((superglm.cat, superglm.Categorical), "unseen", set(categorical._UNSEEN_POLICIES), True),
    ((superglm.re, superglm.RandomEffect), "unseen", set(random_effect.UNSEEN_POLICIES), False),
    (_TAKE_BLANKS, "missing", set(missing.POLICIES), False),
    (_TAKE_GROUPS, "missing", set(missing.GROUP_POLICIES), False),
    ((superglm.FactorSmooth,), "basis", set(factor_smooth.BASES), False),
    ((superglm.FactorSmooth,), "kind", set(factor_smooth.KINDS), False),
    ((superglm.FactorSmooth,), "unseen", set(factor_smooth.UNSEEN_POLICIES), False),
    ((*_OTHER_HELPERS, bind_predictor), "link", set(_LINK_SHORTCUTS), False),
    ((superglm.OrderedCategorical,), "base", set(categorical._BASE_POLICIES), True),
    ((superglm.Piecewise,), "base", set(categorical._BASE_POLICIES), True),
    ((superglm.Piecewise,), "strategy", set(piecewise._STRATEGIES), False),
    ((superglm.Piecewise,), "extrapolation", set(EXTRAPOLATIONS), False),
    ((superglm.PolynomialRange,), "join", set(JOINS), False),
    ((ConstraintSpec,), "mode", set(CONSTRAINT_MODES), False),
    ((ConstraintSpec,), "kind", set(RULE_KINDS), False),
    ((superglm.LambdaPolicy,), "mode", set(LAMBDA_POLICY_MODES), False),
    (
        (sklearn_wrappers.SuperGLMRegressor, sklearn_wrappers.SuperGLMClassifier),
        "smoothing",
        set(sklearn_wrappers._SMOOTHING_METHODS),
        False,
    ),
]


def _annotation(target, option: str):
    """The option's annotation, evaluated alone: the modules postpone annotations."""
    function = target.__init__ if inspect.isclass(target) else target
    annotation = inspect.signature(function).parameters[option].annotation
    if not isinstance(annotation, str):
        return annotation
    return eval(annotation, {"Literal": typing.Literal, "Link": Link})


def _literal_values(annotation) -> tuple[set[str], bool]:
    """The ``Literal`` strings in ``annotation``, and whether it also takes other strings."""
    members = (
        typing.get_args(annotation)
        if typing.get_origin(annotation) in (typing.Union, types.UnionType)
        else (annotation,)
    )
    values: set[str] = set()
    for member in members:
        if typing.get_origin(member) is typing.Literal:
            values.update(typing.get_args(member))
    return values, str in members


@pytest.mark.parametrize(
    ("targets", "option", "accepted", "open_set"),
    _CASES,
    ids=[f"{targets[0].__name__}-{option}" for targets, option, _, _ in _CASES],
)
def test_option_literal_matches_the_values_the_runtime_takes(targets, option, accepted, open_set):
    for target in targets:
        values, other_strings = _literal_values(_annotation(target, option))
        assert values == accepted, f"{target.__qualname__}({option}=...)"
        # An option that also takes a level or group label keeps str beside the Literal.
        assert other_strings is open_set, f"{target.__qualname__}({option}=...)"


def test_every_family_helper_is_checked():
    assert len(_FAMILY_HELPERS) == 21


def test_a_chance_of_a_zero_offers_the_links_that_stay_between_0_and_1():
    import numpy as np

    eta = np.linspace(-3.0, 3.0, 12)
    with np.errstate(invalid="ignore"):
        means = {name: link().inverse(eta) for name, link in _LINK_SHORTCUTS.items()}
    inside = {name for name, mean in means.items() if np.all((mean > 0.0) & (mean < 1.0))}
    assert len(_PROBABILITY_HELPERS) == 3
    for helper in _PROBABILITY_HELPERS:
        assert _literal_values(_annotation(helper, "link")) == (inside, False)


def test_knot_strategy_literal_matches_the_editor_list():
    """The editor validates a chosen strategy against its own list; the two agree."""
    assert _KNOT_STRATEGIES == set(EDITOR_KNOT_STRATEGIES)


def test_base_literal_matches_the_policies_a_rebuild_reads():
    assert set(categorical._BASE_POLICIES) == set(SYMBOLIC_BASE_POLICIES)


@pytest.mark.parametrize("option", ["kind", "knot_strategy", "penalty", "extrapolation"])
def test_every_spline_literal_value_builds(option):
    import numpy as np

    x = np.linspace(0.0, 1.0, 200)
    values, _ = _literal_values(_annotation(superglm.Spline, option))
    for value in sorted(values):
        closed = {"period": 1.0} if value == "wrap" else {}
        superglm.Spline(**{option: value}, k=8, **closed).build(x)


def test_every_factor_smooth_and_link_literal_value_is_taken():
    for basis in ("fs", "sz"):
        superglm.FactorSmooth("x", group="g", basis=basis, kind="ps")
    family = superglm.Poisson()
    for name in _literal_values(_annotation(bind_predictor, "link"))[0]:
        assert isinstance(superglm.links.resolve_link(name, family), superglm.links.Link)


@pytest.mark.parametrize(
    ("option", "value", "treated_as"),
    [
        ("knot_strategy", "quantile_row", "uniform knots"),
        ("knot_strategy", "Uniform", "uniform knots"),
        ("knot_strategy", "explicit", "uniform knots"),
        ("penalty", "SSP", "no SSP reparametrization"),
        ("penalty", "off", "no SSP reparametrization"),
        ("penalty", "", "no SSP reparametrization"),
    ],
)
def test_an_unknown_spline_option_builds_as_before_and_says_so(option, value, treated_as):
    """0.40 built these silently; they build the same and warn (master warned nothing)."""
    import numpy as np

    from superglm.features._spline_config import SplineOptionWarning

    values, _ = _literal_values(_annotation(superglm.Spline, option))
    for build in (superglm.Spline, lambda **kw: superglm.s("x", **kw).spec, spline.PSpline):
        with pytest.warns(SplineOptionWarning, match=rf"{option}={value!r}") as caught:
            build(**{option: value})
        message = str(caught[0].message)
        assert treated_as in message
        assert all(repr(accepted) in message for accepted in values)

    # It builds as what the warning names: the fit equals the named value's,
    # to the bit, so a case-folding or other reinterpretation fails here.
    import pandas as pd

    reference = {"penalty": "none", "knot_strategy": "uniform"}[option]
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"x": rng.uniform(size=300)})
    y = rng.poisson(np.exp(np.sin(3.0 * frame["x"].to_numpy()))).astype(float)
    fits = []
    for chosen in (value, reference):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SplineOptionWarning)
            features = {"x": superglm.Spline(k=8, **{option: chosen})}
        model = superglm.SuperGLM(features=features, selection_penalty=0.0)
        fits.append(model.fit_reml(frame, y).predict(frame))
    assert np.array_equal(*fits)


def test_what_040_fitted_as_intended_still_builds():
    """penalty=None disabled SSP as "none" does, and stated knots never read the rule."""
    import numpy as np

    x = np.linspace(0.0, 1.0, 200)
    superglm.Spline(penalty=None, k=8).build(x)
    superglm.Spline(knots=[0.25, 0.5, 0.75], knot_strategy="explicit").build(x)
