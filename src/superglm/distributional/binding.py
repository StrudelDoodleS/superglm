"""Owned predictor declarations bound to the originating family instance."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from types import MethodType
from typing import Any, Literal, cast

from superglm.distributional.family import DistributionalFamily, family_label, validate_family
from superglm.distributional.predictor import Predictor
from superglm.features._spline_config import warn_open_factor_smooths
from superglm.features.factor_smooth import FactorSmooth, check_terms_on_factor_smooth_groups
from superglm.links import Link
from superglm.offset_input import BoundOffset
from superglm.terms import (
    BoundInteraction,
    BoundTerm,
    TermInput,
    declaration_text,
    normalize_terms,
)
from superglm.types import FeatureSpec


def _copy_template(template: Predictor) -> Predictor:
    features, interactions, link = deepcopy(
        (dict(template.features), dict(template.interaction_specs), template.link)
    )
    return Predictor(
        template.name,
        features,
        link=link,
        intercept=template.intercept,
        interactions=template.interactions,
        interaction_specs=interactions,
        interaction_order=template.interaction_order,
        offset=getattr(template, "offset", None),
    )


@dataclass(frozen=True, eq=False)
class BoundPredictor:
    """A predictor declaration tied to the family instance that created it.

    Use a family helper or ``bind_predictor`` to create a declaration, then
    pass it to ``SuperLSS`` after that same family instance. ``name`` is the
    parameter's name in results and offsets. ``template`` returns an
    independent copy of the normalized predictor configuration.

    A declaration has no fitted state. ``SuperLSS`` copies its configuration
    at construction and owns the resulting model fit.
    """

    family: DistributionalFamily = field(repr=False)
    _template: Predictor = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self._template, Predictor):
            raise TypeError("template must be a Predictor")
        names = tuple(parameter.name for parameter in validate_family(self.family))
        if self._template.name not in names:
            raise ValueError(
                f"Unknown predictor {self._template.name!r} for {family_label(self.family)}; "
                f"valid predictors: {', '.join(names)}"
            )
        object.__setattr__(self, "_template", _copy_template(self._template))

    @property
    def name(self) -> str:
        """Name of the distribution parameter targeted by this predictor."""
        return self._template.name

    @property
    def template(self) -> Predictor:
        """Return an independent normalized configuration."""
        return _copy_template(self._template)


def bind_predictor(
    family: DistributionalFamily,
    name: str,
    *terms: TermInput,
    intercept: bool = True,
    offset: Any = None,
    link: Literal[
        "log",
        "identity",
        "logit",
        "probit",
        "cloglog",
        "cauchit",
        "inverse",
        "inverse_squared",
        "sqrt",
    ]
    | Link
    | None = None,
) -> BoundPredictor:
    """Declare a predictor by parameter name, including for custom families.

    Built-in family helpers are the usual entry point. Use this function
    when a custom family declares its parameters without helper methods.

    Parameters
    ----------
    family : DistributionalFamily
        The same family instance that will be passed to ``SuperLSS``.
    name : str
        A name from ``family.parameters``. This is also the name used in
        model results and offsets.
    *terms : str or BoundTerm or BoundInteraction or mapping
        Numeric column names or declarations made by the term helpers. A
        ``{column: spec}`` mapping adds ``term(column, spec)`` for each entry,
        in the mapping's order. Supply no terms for an intercept-only
        predictor.
    intercept : bool, default=True
        Include an intercept in this predictor. A predictor needs at least
        one term or its intercept.
    link : str or Link, optional
        Override the family's default link. The model checks compatibility
        with the parameter's support.
    offset : column name, array-like, or list of sources, optional
        Fixed additions on the link scale, with coefficient one. Multiple
        sources sum; no logarithm is applied. Arrays are copied and frozen.
        New-row predictions need replacements for array sources; columns are
        read from the prediction frame. Offsets add no coefficients or EDF.

    Returns
    -------
    BoundPredictor
        Declaration for one parameter. Any parameter omitted from ``SuperLSS``
        is estimated as an intercept only.

    Examples
    --------
    The generic binder and a built-in helper declare the same parameter:

    >>> from superglm import GaussianLS, bind_predictor
    >>> family = GaussianLS()
    >>> bind_predictor(family, "location", "age").name
    'location'
    >>> family.location("age").name
    'location'
    """
    # SuperLSS fitted two interactions of a class over one column pair before
    # the declaration language refused them, so they keep fitting, with a warning.
    normalized = normalize_terms(terms, repeated_pairs="warn")
    # Checked where a predictor is declared. SuperLSS once required a term on
    # the group, so every one keeps fitting, with a warning.
    smooths = [s for s in normalized.interaction_specs.values() if isinstance(s, FactorSmooth)]
    warn_open_factor_smooths(normalized.features, smooths)
    check_terms_on_factor_smooth_groups(
        normalized.features,
        smooths,
        lambda group, spec: f"{declaration_text(group, spec)} from the {name!r} predictor",
        note=lambda group, spec, smooth: (
            # Without an intercept an sz term's sum-to-zero level constants
            # leave the overall level to the group term, which the intercept
            # carries instead.
            f" With intercept=False, the same model is intercept=True without "
            f"the term on {group!r}."
            if smooth.basis == "sz" and not intercept
            else ""
        ),
    )
    # A family may give a link name its own meaning for a parameter.
    if isinstance(link, str):
        link = getattr(family, "named_links", {}).get((name, link), link)
    bound = BoundPredictor(
        family,
        Predictor(
            name,
            # Column labels of any hashable type, as Predictor checks them.
            cast("Mapping[str, FeatureSpec]", normalized.features),
            intercept=intercept,
            link=link,
            interaction_specs=normalized.interaction_specs,
            interaction_order=normalized.interaction_order,
            offset=offset,
        ),
    )
    # Checked after the name and controls, so their errors come first.
    if not intercept and not normalized.features and not normalized.interaction_specs:
        raise ValueError(
            f"The {name!r} predictor of {family_label(family)} was declared with no "
            "terms and intercept=False, so it has no coefficients to fit. Keep its "
            "intercept (intercept=True) or give it at least one term."
        )
    return bound


def _bind_predictor_template(family: DistributionalFamily, template: Predictor) -> BoundPredictor:
    """Bind an internal template without dropping persisted controls or interactions."""
    return BoundPredictor(family, template)


def _helper_names(family: DistributionalFamily) -> dict[str, str]:
    """Collect explicit helper metadata across the small parameter mixins."""
    helpers: dict[str, str] = {}
    for cls in reversed(type(family).__mro__):
        declared = vars(cls).get("_predictor_helpers", {})
        if isinstance(declared, Mapping):
            for name, helper in declared.items():
                if isinstance(name, str) and isinstance(helper, str) and helper.isidentifier():
                    helpers[name] = helper
    return helpers


def comparison_predictor_name(family: DistributionalFamily, selector) -> str:
    """The predictor of ``family`` that a declaration or a helper such as ``family.mean`` names."""
    candidates = tuple(parameter.name for parameter in family.parameters)
    if isinstance(selector, BoundPredictor):
        owner = selector.family
        name = selector.name
    elif isinstance(selector, MethodType):
        owner = selector.__self__
        name = next(
            (
                key
                for key, helper in _helper_names(family).items()
                if getattr(owner, helper, None) == selector
            ),
            None,
        )
    else:
        raise TypeError("Use a family predictor helper or a BoundPredictor for free levels")
    if (
        type(owner) is not type(family)
        or tuple(parameter.name for parameter in owner.parameters) != candidates
        or name is None
        or name not in candidates
    ):
        raise ValueError("The free-level selector must name a predictor of this model's family")
    return name


#: Value accepted for one parameter keyword in ``SuperLSS``.
type ParameterInput = TermInput | BoundOffset | Sequence[TermInput | BoundOffset] | BoundPredictor


def _parameter_list(family: DistributionalFamily) -> str:
    """Format parameter names for error messages, noting distinct labels in brackets."""
    return ", ".join(
        p.name if p.label is None or p.label.lower() == p.name else f"{p.name} ({p.label})"
        for p in family.parameters
    )


def _keyword_predictor(family: DistributionalFamily, name: str, given: object) -> BoundPredictor:
    if isinstance(given, BoundPredictor):
        if given.name != name:
            raise ValueError(
                f"{name}= received a declaration for {given.name!r}; pass it as {given.name}="
            )
        return given
    entries = given if isinstance(given, list | tuple) else (given,)
    for entry in entries:
        if (
            entry is None
            or isinstance(entry, BoundPredictor | MethodType)
            or (isinstance(entry, Iterable) and not isinstance(entry, str | Mapping))
        ):
            raise TypeError(
                f"{name}= takes a term, a list of terms such as [sg.s('age'), sg.cat('area')], "
                f"or a predictor declaration from this family; got {type(entry).__name__}"
                f"{' in the list' if entries is given else ''}"
            )
    sources = [x for entry in entries if isinstance(entry, BoundOffset) for x in entry.sources]
    terms = [entry for entry in entries if not isinstance(entry, BoundOffset)]
    return bind_predictor(family, name, *cast("list[TermInput]", terms), offset=sources or None)


def keyword_predictors(
    family: DistributionalFamily,
    given: Mapping[str, object],
    options: Mapping[str, object],
    placed: Sequence[object] = (),
) -> tuple[BoundPredictor, ...]:
    """Build predictor declarations from ``<parameter>=...`` keywords passed to ``SuperLSS``.

    Constructor keyword names in ``options`` take precedence over any parameter
    with the same name, raising ``TypeError`` if passed terms. A parameter named
    ``cluster`` also raises ``TypeError`` when ``cluster=`` is non-None (because
    both accept a column name), unless that parameter is already declared
    positionally in ``placed``.
    """
    names = [parameter.name for parameter in validate_family(family)]
    kind = family_label(family)
    for name in given:
        if name not in names:
            raise TypeError(
                f"SuperLSS has no keyword {name!r}. The parameters of {kind} are "
                f"{_parameter_list(family)}. Its other options are {', '.join(options)}."
            )
    declared = list | tuple | BoundTerm | BoundInteraction | BoundOffset | BoundPredictor
    open_to_both = {"cluster"} - {getattr(each, "name", None) for each in placed}
    for name in names:
        value = options.get(name)
        if isinstance(value, declared) or (name in open_to_both and value is not None):
            raise TypeError(
                f"{name}= is a SuperLSS option, so it cannot declare the {name!r} parameter "
                f"of {kind}. Pass it positionally after the family instead: "
                f"sg.bind_predictor(family, {name!r}, ...)"
            )
    return tuple(_keyword_predictor(family, name, value) for name, value in given.items())


def _missing_message(family: DistributionalFamily) -> str:
    return "\n".join(
        [
            f"No parameter of {family_label(family)} was given. Pass terms for at least one:",
            "",
            "sg.SuperLSS(",
            "    family,",
            *(f"    {p.name}=[...]," for p in family.parameters),
            ")",
            "",
            "Any parameter left out, or given [], is estimated as a constant across all rows.",
        ]
    )


def _snapshot_family(family: DistributionalFamily) -> DistributionalFamily:
    """Copy instance configuration and detach shared parameter metadata.

    Custom families and links must keep executable settings in independently
    copyable instance state. This does not copy arbitrary globals or closures.
    Read-only metadata is supported when copying the family already isolates it.
    """
    try:
        parameters = family.parameters
        memo: dict[int, object] = {}
        owned = deepcopy(family, memo)
        if owned is family:
            raise TypeError("family deepcopy returned the original instance")
        owned_parameters = owned.parameters
        source_links = {
            id(parameter.default_link)
            for parameter in parameters
            if not isinstance(parameter.default_link, str)
        }

        def shares_links() -> bool:
            return any(id(parameter.default_link) in source_links for parameter in owned.parameters)

        if shares_links():
            # deepcopy(instance) skips class attributes: shadow class metadata on
            # the copy (frozen dataclasses too), reusing the memo to keep aliases.
            object.__setattr__(owned, "parameters", deepcopy(owned_parameters, memo))
            if shares_links():
                raise TypeError("parameter metadata remains shared after copying")
        validate_family(owned)
    except Exception as exc:
        raise TypeError(
            "family configuration could not be independently snapshotted; "
            "parameters and default links must support independent copies"
        ) from exc
    return owned


def resolve_predictors(
    family: DistributionalFamily, predictors: Sequence[BoundPredictor]
) -> tuple[DistributionalFamily, tuple[Predictor, ...]]:
    """Validate origin identity, snapshot the family, and order complete templates."""
    validate_family(family)
    if isinstance(predictors, str | bytes) or not isinstance(predictors, Sequence):
        raise TypeError("predictors must be a sequence of BoundPredictor values")
    values = tuple(predictors)
    for position, predictor in enumerate(values, start=1):
        if not isinstance(predictor, BoundPredictor):
            if isinstance(predictor, MethodType):
                raise TypeError(
                    f"Predictor argument {position} is a bare method; "
                    f"call family.{predictor.__name__}(...) to produce a BoundPredictor"
                )
            raise TypeError(f"Predictor argument {position} must be a BoundPredictor")
    for predictor in values:
        if predictor.family is not family:
            raise ValueError(
                f"Predictor {predictor.name!r} belongs to a different family instance; "
                "use helpers on the family instance passed to SuperLSS"
            )
    owned_family = _snapshot_family(family)
    names = tuple(parameter.name for parameter in validate_family(owned_family))
    by_name: dict[str, BoundPredictor] = {}
    for predictor in values:
        if predictor.name in by_name:
            raise ValueError(f"Duplicate predictor name: {predictor.name}")
        if predictor.name not in names:
            raise ValueError(f"Unknown predictor name: {predictor.name}")
        by_name[predictor.name] = predictor
    if not by_name:
        raise ValueError(_missing_message(owned_family))
    for name in names:  # Omitted parameters default to an intercept-only predictor.
        if name not in by_name:
            by_name[name] = bind_predictor(owned_family, name)
    return owned_family, tuple(by_name[name].template for name in names)
