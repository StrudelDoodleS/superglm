"""The alternate a SuperGLM fit compares its ordered terms with: their levels free.

``fit_free_levels`` builds and fits it beside the primary fit. ``lift_selection`` keeps the
selection penalty off the freed terms, for this alternate and for the editor's own comparison.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar

from superglm.features.free_levels import free_level_replacements
from superglm.features.rebuild import clone_with_replaced_features

_INTENTIONAL_FREE_LEVELS = ContextVar("superglm_intentional_free_levels", default=False)


@contextmanager
def intentional_free_levels():
    """Freeing every smooth term leaves nothing to smooth: ``fit_reml`` logs no fallback inside."""
    token = _INTENTIONAL_FREE_LEVELS.set(True)
    try:
        yield
    finally:
        _INTENTIONAL_FREE_LEVELS.reset(token)


def fit_free_levels(model, config, selector, data, fit, options, progress):
    """The fitted alternate of ``model`` with the selected ordered terms free, or None without one.

    ``model`` is the primary fit before it is published, ``config`` its declared
    configuration and ``data`` the call's ``(X, y, sample_weight, offset)`` as given.
    ``fit`` is the primary's own fit function, called with ``options``.
    """
    from superglm.diagnostics.separation import SeparationError, disclosure_scope

    parents = (parent for spec in model._interaction_specs.values() for parent in spec.parent_names)
    replacements = free_level_replacements(model._specs, parents, selector)
    if not replacements:
        return None
    if progress is not None:
        progress("free_levels_fit", {"terms": tuple(replacements)})
    alternate = _clone_free_levels(model, replacements, config)
    lift_selection(alternate, model, replacements)
    if options.get("lambda2_init") is not None:
        starts = _without_smoothing(model, replacements, options["lambda2_init"]) or None
        given = {**options["arguments"], "lambda2_init": starts}
        options = {**options, "lambda2_init": starts, "arguments": given}
    # A scope of its own: the primary has yet to state the separated levels its build held.
    with intentional_free_levels(), disclosure_scope(alternate):
        try:
            return fit(alternate, *data, **options)
        except SeparationError as exc:
            raise SeparationError(
                f"The free-level comparison failed. {exc}", levels=exc.levels
            ) from exc


def _without_smoothing(model, names, values):
    """``values`` less the smoothing keys of the terms ``names``; a single strength stays."""
    if not isinstance(values, Mapping):
        return values
    groups = {str(group.name): group.feature_name for group in model._groups}
    # A group's name can hold a colon: take an exact name, else the longest one before a suffix.
    ordered = sorted(groups, key=len, reverse=True)
    kept = {}
    for key, value in values.items():
        text = str(key)
        group = next((name for name in ordered if text == name or text.startswith(f"{name}:")), "")
        if groups.get(group, key) not in names:
            kept[key] = value
    return kept


def _clone_free_levels(model, replacements, config):
    """An unfitted ``model`` with the terms replaced, on the family and penalties it declared."""
    clone = clone_with_replaced_features(
        model, replacements, lambda2=_without_smoothing(model, replacements, config.lambda2)
    )
    clone.family = config.family
    clone.link = config.link
    clone.penalty = config.penalty
    clone._n_jobs = config.n_jobs
    clone._max_memory = config.max_memory
    clone._config = clone._config.with_value(n_jobs=clone._n_jobs, max_memory=clone._max_memory)
    return clone


def lift_selection(free_model, model, names) -> bool:
    """Keep the selection penalty off the terms ``names`` only; True where it cannot be lifted.

    A penalty that names its features names them again without these; one
    that covers every feature names each of the others. A penalty object with
    no feature list cannot be restricted, and the levels are shrunk with it.
    """
    penalty = free_model.penalty
    if not getattr(penalty, "lambda1", None):
        return False
    if not hasattr(penalty, "features"):
        return True
    groups = getattr(model, "_groups", None) or ()
    targets = penalty.features
    if targets is None:
        targets = {group.feature_name for group in groups}
    own = set(names) | {group.name for group in groups if group.feature_name in names}
    kept = frozenset(target for target in targets if target not in own)
    if kept:
        penalty.features = kept
    else:
        penalty.lambda1 = None
    free_model.penalty = penalty
    return False
