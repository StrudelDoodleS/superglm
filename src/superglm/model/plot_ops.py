"""Plotting and plot-data helpers for SuperGLM."""

from __future__ import annotations

import numpy as np

from superglm._frame import as_eager_frame
from superglm._row_arrays import holds_dates
from superglm._warn import warn_caller
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.interaction import SplineNumeric
from superglm.features.missing import number_readers, numbers_of


class TermsUnset:
    """Sentinel whose repr preserves the historical public signature display."""

    def __repr__(self) -> str:
        return "None"


TERMS_UNSET = TermsUnset()


def _is_scalar_term_selector(model, terms) -> bool:
    """Identify one hashable configured term without expanding tuple labels."""
    if isinstance(terms, str):
        return True
    try:
        if terms in model._specs or terms in model._interaction_specs:
            return True
    except TypeError:
        return False
    try:
        iter(terms)
    except TypeError:
        return True
    return False


def _resolved_selector(model, terms):
    """``terms`` with each term named by its label, found by label or by text."""
    if terms is TERMS_UNSET or terms is None:
        return terms
    from superglm.terms import resolve_label

    labels = [*model._specs, *model._interaction_specs]
    if _is_scalar_term_selector(model, terms):
        return resolve_label(terms, labels)
    return [resolve_label(term, labels) for term in terms]


def _locked_selection(model, terms, n_points, multiplies=None):
    """Split ``terms`` into the model's own terms and its locked panels, which come last.

    Left unset, every locked panel is drawn: the terms a "Refit offsets" clone
    holds, then the offset. A locked panel can also be named, unless a model
    term has the same name (a smooth of the offset is named like the offset),
    in which case the name selects that term. NEON: ``multiplies`` is ``locked_panels``'s.
    """
    from superglm.plotting.offset_panel import locked_panels

    panels = locked_panels(model, n_points, multiplies=multiplies)
    if not panels:
        return terms, []
    if terms is TERMS_UNSET or (
        terms is None and None not in model._specs and None not in model._interaction_specs
    ):
        return terms, panels
    names = {panel.name for panel in panels} - set(model._specs) - set(model._interaction_specs)
    if _is_scalar_term_selector(model, terms):
        chosen = [panel for panel in panels if panel.name == terms and panel.name in names]
        return (terms, []) if not chosen else ([], chosen)
    asked = list(terms)
    chosen = [panel for panel in panels if panel.name in names and panel.name in asked]
    return [term for term in asked if term not in names], chosen


def _plotted_rows(model, X):
    """Return ``X`` as an ``EagerFrame`` with numeric-term date columns converted to each term's axis, or ``None`` if ``X`` is ``None``."""
    if X is None:
        return None
    frame = as_eager_frame(X)
    for name, spec in number_readers([(model._specs, model._interaction_specs.values())]):
        if name in frame.columns and holds_dates(frame.column_array(name)):
            frame._arrays[name] = numbers_of(spec, frame.column_array(name))
    return frame


def resolve_ci(ci):
    """Normalize the ``ci`` parameter to an interval string or None."""
    if ci is None or ci is False:
        return None
    if ci is True:
        return "pointwise"
    valid = {"pointwise", "simultaneous", "both"}
    if ci not in valid:
        raise ValueError(
            f"ci={ci!r} is not valid. Expected one of {sorted(valid)}, None, or False."
        )
    return ci


def plot(
    model,
    terms=TERMS_UNSET,
    *,
    kind="global",
    ci="pointwise",
    X=None,
    sample_weight=None,
    show_density=True,
    show_knots=False,
    show_bases=False,
    scale=None,
    ci_style="band",
    categorical_display="auto",
    grouped_level_display="auto",
    engine="matplotlib",
    n_points=200,
    figsize=None,
    title=None,
    subtitle=None,
    plotly_style=None,
    alpha=0.05,
    n_sim=10_000,
    seed=42,
    centering="native",
    **kwargs,
):
    """Plot model terms."""
    from superglm.plotting import plot_interaction, plot_relativities, plot_term
    from superglm.plotting.shown import FACTOR, shown_as

    if model._result is None:
        raise RuntimeError("Model must be fitted before calling plot().")

    if kind != "global":
        raise NotImplementedError(
            f"kind={kind!r} is not yet implemented. Only kind='global' is supported."
        )

    valid_scales = {"response", "link"}
    if scale is not None and scale not in valid_scales:
        raise ValueError(f"scale={scale!r} is not valid, expected one of {sorted(valid_scales)}")

    interval = resolve_ci(ci)
    terms = _resolved_selector(model, terms)
    shown = first = shown_as(model._link, scale)
    if engine == "plotly" and shown_as(model._link, None).multiplies:
        first = FACTOR  # NEON: the explorer holds both scales, and ``scale`` says which opens
    terms, locked = _locked_selection(model, terms, n_points, first.multiplies)

    if terms is TERMS_UNSET or (
        terms is None and None not in model._specs and None not in model._interaction_specs
    ):
        names = list(model._feature_order)
        mode = "all_main"
    elif _is_scalar_term_selector(model, terms):
        names = [terms]
        in_main = terms in model._specs
        in_inter = terms in model._interaction_specs
        if in_main and in_inter:
            raise ValueError(
                f"Ambiguous term {terms!r}: exists as both a main effect "
                f"and an interaction. Use the feature or interaction spec "
                f"directly to disambiguate."
            )
        if in_inter:
            mode = "interaction"
        elif in_main:
            mode = "single_main"
        else:
            raise KeyError(f"Term not found: {terms!r}")
    else:
        names = list(terms)
        ambiguous = [n for n in names if n in model._specs and n in model._interaction_specs]
        if ambiguous:
            raise ValueError(
                f"Ambiguous term(s) {ambiguous}: exist as both main effects "
                f"and interactions. Use the feature or interaction spec "
                f"directly to disambiguate."
            )
        interactions = [n for n in names if n in model._interaction_specs]
        mains = [n for n in names if n in model._specs]
        unknown = [n for n in names if n not in model._specs and n not in model._interaction_specs]
        if unknown:
            raise KeyError(f"Term(s) not found: {unknown}")
        if interactions and mains:
            raise ValueError(
                "Cannot mix main effects and interactions in one plot() call. "
                f"Got main effects {mains} and interactions {interactions}."
            )
        mode = "interaction" if interactions else "multi_main"
    if locked and mode == "interaction":
        raise ValueError(
            "plot() draws an interaction on its own; ask for the locked panels "
            f"{[panel.name for panel in locked]} in a separate call."
        )

    if mode == "interaction":
        if len(names) != 1:
            raise ValueError(
                f"plot() supports one interaction at a time. Got {len(names)}: {names}."
            )
        interaction_name = names[0]

    if mode == "interaction":
        if engine not in ("matplotlib", "plotly"):
            raise ValueError(f"Unknown engine {engine!r}. Expected 'matplotlib' or 'plotly'.")
        frame = _plotted_rows(model, X)
        slope = isinstance(model._interaction_specs[interaction_name], SplineNumeric)
        if slope and interval in ("simultaneous", "both"):
            raise NotImplementedError(
                f"{interaction_name!r} supports pointwise confidence bands only "
                f"(ci='pointwise' or None); simultaneous bands apply only to main-effect curves, "
                f"not ci={ci!r}."
            )
        if interval in ("simultaneous", "both") and isinstance(
            model._interaction_specs[interaction_name], FactorSmooth
        ):
            warn_caller(
                f"plot({interaction_name!r}): drew pointwise intervals instead of ci={ci!r}, "
                "because simultaneous confidence bands are available for main-effect curves "
                "only. Pass ci='pointwise' or ci=None to silence this warning."
            )
        return plot_interaction(
            model,
            interaction_name,
            engine=engine,
            with_ci=(interval is not None),
            figsize=figsize,
            n_points=n_points,
            X=frame,
            sample_weight=sample_weight,
            alpha=alpha,
            scale=scale,
            **kwargs,
        )

    if engine not in ("matplotlib", "plotly"):
        raise ValueError(f"Unknown engine {engine!r}. Expected 'matplotlib' or 'plotly'.")

    if (
        engine == "plotly"
        and mode in ("all_main", "single_main", "multi_main")
        and len(names) + len(locked) < 2
    ):
        raise ValueError(
            "engine='plotly' is reserved for the multi-term main-effect explorer. "
            "Use terms=None or pass at least two main effects, or use "
            "engine='matplotlib' for a single-term chart."
        )

    need_simultaneous = interval in ("simultaneous", "both")
    # NEON: the exponential of an amount above 709 overflows, and no panel of amounts draws it
    with np.errstate(over=None if first.multiplies else "ignore"):
        term_inferences = [
            model.term_inference(
                name,
                with_se=(interval is not None),
                simultaneous=need_simultaneous,
                n_points=n_points,
                alpha=alpha,
                n_sim=n_sim,
                seed=seed,
                centering=centering,
            )
            for name in names
        ]

    if engine == "plotly":
        from superglm.plotting.main_effects_plotly import plot_main_effects_plotly

        frame = _plotted_rows(model, X)
        return plot_main_effects_plotly(
            model,
            [*term_inferences, *locked],
            X=frame,
            sample_weight=sample_weight,
            interval=interval,
            show_exposure=show_density,
            show_knots=show_knots,
            show_bases=show_bases,
            ci_style=ci_style,
            categorical_display=categorical_display,
            grouped_level_display=grouped_level_display,
            scale="response" if first == shown else "link",
            title=title,
            subtitle=subtitle,
            style=plotly_style,
            shown=first,
        )

    if mode == "single_main":
        frame = _plotted_rows(model, X)
        return plot_term(
            term_inferences[0],
            model=model,
            X=frame,
            sample_weight=sample_weight,
            interval=interval,
            show_exposure=show_density,
            show_knots=show_knots,
            figsize=figsize,
            title=title,
            subtitle=subtitle,
            grouped_level_display=grouped_level_display,
            shown=shown,
        )

    frame = _plotted_rows(model, X)
    return plot_relativities(
        [*term_inferences, *locked],
        X=frame,
        sample_weight=sample_weight,
        interval=interval,
        show_exposure=show_density,
        show_knots=show_knots,
        title=title,
        subtitle=subtitle,
        figsize=figsize,
        model=model,
        grouped_level_display=grouped_level_display,
        shown=shown,
        **kwargs,
    )


def plot_data(
    model,
    terms=TERMS_UNSET,
    *,
    kind="global",
    ci="pointwise",
    X=None,
    sample_weight=None,
    show_density=True,
    show_knots=False,
    show_bases=False,
    n_points=200,
    alpha=0.05,
    n_sim=10_000,
    seed=42,
    centering="native",
):
    """Return plain plot-ready data for one or more terms."""
    from superglm.plotting.data import build_interaction_plot_data, build_main_effect_plot_data

    if model._result is None:
        raise RuntimeError("Model must be fitted before calling plot_data().")

    if kind != "global":
        raise NotImplementedError(
            f"kind={kind!r} is not yet implemented. Only kind='global' is supported."
        )

    interval = resolve_ci(ci)
    terms = _resolved_selector(model, terms)
    terms, locked = _locked_selection(model, terms, n_points)

    if terms is TERMS_UNSET or (
        terms is None and None not in model._specs and None not in model._interaction_specs
    ):
        names = list(model._feature_order)
        mode = "all_main"
    elif _is_scalar_term_selector(model, terms):
        names = [terms]
        in_main = terms in model._specs
        in_inter = terms in model._interaction_specs
        if in_main and in_inter:
            raise ValueError(
                f"Ambiguous term {terms!r}: exists as both a main effect "
                f"and an interaction. Use the feature or interaction spec "
                f"directly to disambiguate."
            )
        if in_inter:
            mode = "interaction"
        elif in_main:
            mode = "single_main"
        else:
            raise KeyError(f"Term not found: {terms!r}")
    else:
        names = list(terms)
        ambiguous = [n for n in names if n in model._specs and n in model._interaction_specs]
        if ambiguous:
            raise ValueError(
                f"Ambiguous term(s) {ambiguous}: exist as both main effects "
                f"and interactions. Use the feature or interaction spec "
                f"directly to disambiguate."
            )
        interactions = [n for n in names if n in model._interaction_specs]
        mains = [n for n in names if n in model._specs]
        unknown = [n for n in names if n not in model._specs and n not in model._interaction_specs]
        if unknown:
            raise KeyError(f"Term(s) not found: {unknown}")
        if interactions and mains:
            raise ValueError(
                "Cannot mix main effects and interactions in one plot_data() call. "
                f"Got main effects {mains} and interactions {interactions}."
            )
        mode = "interaction" if interactions else "multi_main"

    if locked and mode == "interaction":
        raise ValueError(
            "plot_data() returns an interaction on its own; ask for the locked panels "
            f"{[panel.name for panel in locked]} in a separate call."
        )
    if mode == "interaction":
        if len(names) != 1:
            raise ValueError(
                f"plot_data() supports one interaction at a time. Got {len(names)}: {names}."
            )
        frame = _plotted_rows(model, X)
        return build_interaction_plot_data(
            model,
            names[0],
            n_points=n_points,
            X=frame,
            sample_weight=sample_weight,
        )

    need_simultaneous = interval in ("simultaneous", "both")
    term_inferences = [
        model.term_inference(
            name,
            with_se=(interval is not None),
            simultaneous=need_simultaneous,
            n_points=n_points,
            alpha=alpha,
            n_sim=n_sim,
            seed=seed,
            centering=centering,
        )
        for name in names
    ]
    frame = _plotted_rows(model, X)
    payload = build_main_effect_plot_data(
        model,
        term_inferences,
        X=frame,
        sample_weight=sample_weight,
        show_density=show_density,
        show_knots=show_knots,
        show_bases=show_bases,
    )
    if locked:
        from superglm.plotting.offset_panel import locked_payload

        payload["terms"].extend(
            locked_payload(panel, show_density=show_density) for panel in locked
        )
    return payload
