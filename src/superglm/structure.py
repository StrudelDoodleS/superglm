"""Structure files: a model's structural decisions, without its coefficients.

A structure records, per feature, the decisions that shape a term rather than
its fitted values: how a categorical's levels are grouped, which level or
group is the reference, where levels unseen at fit go, which levels of an
ordered term are fitted off its curve, the polynomial ranges of a spline, the
knots and the basis (kind and shrinkage) of a spline whose knots or basis were
chosen in the editor, and a term's rules, jumps and kinks set there.
:meth:`Structure.apply` builds those decisions into another model's features,
ready to fit on new data.

The file is JSON, written with sorted keys so that two exports of one model
are byte-identical and a change to it reads as a diff::

    {
      "features": {
        "VehBrand": {
          "groups": {"Other": ["B13", "B14"]},
          "kind": "categorical",
          "levels": ["B1", "B10", ...],
          "reference": "B12",
          "unseen": "Other"
        },
        "DrivAge": {
          "kind": "spline",
          "ranges": [{"degree": 1, "hi": 45.0, "join": "tangent", "lo": 30.0}]
        }
      },
      "format": "superglm.structure.v1",
      "superglm_version": "0.37.0"
    }

Levels keep their native types, so integer levels stay JSON numbers. Every
refusal is a :class:`StructureError`, a ``ValueError`` whose message is one
fixed sentence naming the feature and, where there is one, the level or range.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from superglm._row_arrays import label_values
from superglm._warn import quiet_warnings
from superglm.features._spline_ranges import SHAPE_NAMES, PolynomialRange, RangeError
from superglm.features.constraint import declared_rules, read_rules, rules_data
from superglm.features.grouping import native_by_text
from superglm.features.missing import LEVEL, numbers_at_fit, takes_blanks
from superglm.features.ordered_categorical import OrderedCategorical, _spline_kind_name
from superglm.features.points import with_point
from superglm.features.rebuild import (
    EDITOR_BASIS_ATTRIBUTE,
    EDITOR_KNOTS_ATTRIBUTE,
    EDITOR_RULES_ATTRIBUTE,
    accepted_levels,
    band_edges,
    clone_with_replaced_features,
    current_ranges,
    freed_levels,
    full_level_order,
    merged_ranges,
    pristine_basis,
    rebased_spline,
    rebuilt_categorical,
    rebuilt_ordered_spec,
    respaced_spline,
    shape_unavailable_reason,
    shaped_spline,
    source_spline,
    states_positional_breaks,
)
from superglm.model import SuperGLM
from superglm.model.fit_state import configured_family, configured_lambda2, configured_penalty

FORMAT = "superglm.structure.v1"
KINDS = ("categorical", "ordered", "spline")
_POLICIES = ("error", "base")
# The fields each kind of entry holds, besides "kind".
_FIELDS = {
    "categorical": ("groups", "levels", "reference", "rules", "unseen"),
    "ordered": (
        "basis",
        "groups",
        "knots",
        "levels",
        "ranges",
        "reference",
        "rules",
        "specials",
        "unseen",
    ),
    "spline": ("basis", "knots", "ranges", "rules"),
}
_RANGE_FIELDS = ("degree", "hi", "join", "lo")
_KNOT_FIELDS = ("knot_alpha", "n_knots", "positions", "strategy")
_KNOT_STRATEGIES = ("explicit", "quantile", "quantile_rows", "quantile_tempered", "uniform")
_BASIS_FIELDS = ("kind", "select")
_BASIS_KINDS = ("bs", "cr", "cr_cardinal", "ns", "ps")
_FILE_FIELDS = ("features", "format", "superglm_version")

# One fixed sentence per refusal.
_NOT_JSON = "The structure is not valid JSON; to read a file, pass its path to read_structure."
_UNKNOWN_FORMAT = (
    "Unknown structure format {fmt!r}: this version of superglm reads {expected!r} files; "
    "export the structure again with it."
)
_MALFORMED_FILE = "The structure's {field!r} field is malformed; export the structure again."
_MALFORMED = (
    "The structure entry for {feature!r} has a malformed {field!r}; export the structure again."
)
_KNOTS = (
    "The knots recorded for {feature!r} do not fit its declared spline; "
    "export the structure from a model with the same declaration."
)
_BASIS = (
    "The basis recorded for {feature!r} does not fit its declared spline; "
    "export the structure from a model with the same declaration."
)
_AGAINST = (
    "The structure file leaves out {rule} of {feature!r}: a cap against another curve is set "
    "in code, so add it to the model the file is applied to."
)
_MEMBER = (
    "Group {group!r} of {feature!r} holds {member!r}, which is not one of its levels; add it "
    "to the levels or take it out of the group."
)
_TWO_GROUPS = "Level {member!r} of {feature!r} is in more than one group; keep it in one."
_GROUP_NAME = "Group {group!r} of {feature!r} has the name of a level outside it; rename the group."
_REFERENCE = (
    "The reference {reference!r} of {feature!r} is not a level or group of the term; choose "
    "an ungrouped level or a group."
)
_UNSEEN = (
    "New levels of {feature!r} go to {unseen!r}, which is not a group of the term; name one "
    "of its groups, or use 'error' or 'base'."
)
_ORDERED_UNSEEN = (
    "{feature!r} is an ordered term, which refuses new levels; set its unseen to 'error'."
)
_SPECIAL = (
    "{special!r} of {feature!r} is listed as a special level but is not one of its levels; "
    "add it to the levels or take it out of the specials."
)
_GROUPED_SPECIAL = (
    "Special level {special!r} of {feature!r} is in group {group!r}; a special level stands "
    "alone, so take it out of the group."
)
_SPECIAL_REFERENCE = (
    "The reference {reference!r} of {feature!r} is a special level, and the reference must lie "
    "on the curve; choose a level on the curve."
)
_POSITIONAL_BREAKS = (
    "{feature!r} states its Piecewise breaks by position, which a level the structure makes "
    "special would move; state them by band name."
)
_DECLARED_SPECIAL = (
    "{level!r} is declared special in the model's {feature!r}, so it has no place on the curve "
    "for the structure to put it in; list it among the structure's specials, or declare it on "
    "the curve."
)
_RANGE = "The spline of {feature!r} refuses the {span}; change or remove that range."
_FITTED_OUT = (
    "The spline of {feature!r} is fitted out past this data to hold the {spans} as written."
)
_UNFITTED = (
    "Structure.from_model needs a fitted model: {feature!r} has no fitted levels yet; "
    "fit the model first."
)
_MODEL_UNFITTED = "Structure.from_model needs a fitted model; fit the model first."
_NOT_A_SUPERGLM = (
    "Structure.{method} takes a SuperGLM model, not a {kind}; structure files do not cover "
    "other models yet."
)
_ABSENT = (
    "The structure names {feature!r}, which is not a feature of this model; remove it from "
    "the structure or apply it to a model that has it."
)
_KIND = (
    "The structure has {feature!r} as a {kind} term, but the model does not; apply it to a "
    "model that declares {feature!r} as a {kind} term."
)
_UNIVERSE = (
    "The levels of {feature!r} in the structure are not the levels the model declares for "
    "it; apply the structure to a model declared with the same levels."
)
_ORDER = (
    "The levels of {feature!r} in the structure are in another order than the model declares "
    "them; apply the structure to a model that declares them in the same order."
)
_OUTSIDE_DECLARED = (
    "The data holds levels of {feature!r} that the model's levels= leaves out: {levels}; "
    "add them to its levels= or leave those rows out."
)
_NOT_APPLIED = (
    "The structure could not be applied to {feature!r}: the model's declaration of it does "
    "not accept these decisions."
)
_SAME_TEXT = (
    "Levels {first!r} and {second!r} of {feature!r} read as the same text, which is how a "
    "structure file tells levels apart; give the term distinct labels."
)
_NOT_WRITABLE = (
    "{value!r} in {feature!r} cannot be written to a structure file, which holds text, "
    "numbers and booleans; give the term plain labels."
)


class StructureError(ValueError):
    """A structure file, or a step that reads, writes or applies one, refused.

    The message is one fixed sentence naming the feature and, where there is
    one, the level or range, so it can be shown to a user as it stands. When
    the refusal reports an error from the library, that error is its
    ``__cause__``.
    """


@dataclass
class FeatureStructure:
    """The structural decisions recorded for one feature.

    Parameters
    ----------
    kind : {"categorical", "ordered", "spline"}
        The kind of term: a :class:`~superglm.Categorical`, an
        :class:`~superglm.OrderedCategorical`, or a numeric spline.
    levels : list
        The full level universe, in model order, in the levels' native types
        (categorical and ordered terms).
    groups : dict[str, list]
        Each group label and the levels it holds. Levels in no group stand
        alone.
    reference : object
        The reference: an ungrouped level or a group label, never a base
        policy, even when it is named "first" or "most_exposed".
    unseen : str
        Where levels unseen at fit go: ``"error"``, ``"base"`` or a group label.
        An ordered term refuses new levels, so its policy is ``"error"``.
    ranges : list of PolynomialRange
        The spline's polynomial ranges in the feature's own units, or between
        band names on an ordered term.
    specials : list or None
        An ordered term's special levels, fitted off its curve each with a
        free estimate of its own. None, as in a file that names none, keeps
        the specials the model declares.
    knots : dict or None
        The knots of a spline, or of an ordered term's spline basis, chosen in
        the editor: ``n_knots``, ``strategy`` (``"explicit"`` or a placement
        rule), ``knot_alpha`` and ``positions``, the interior knots the fit
        placed on the spline's own axis. An explicit strategy states the
        positions; a rule places ``n_knots`` knots on the data the model is
        fit on. None, as in a file that names none, keeps the declared knots.
    basis : dict or None
        The basis of a spline, or of an ordered term's spline basis, chosen in
        the editor: ``kind`` (``"ps"``, ``"bs"``, ``"cr"``, ``"ns"`` or
        ``"cr_cardinal"``) and ``select``, whether the double penalty lets
        the fit shrink the term towards a straight line and to nothing.
        Applying it rebuilds the declared spline as that kind, keeping its
        other settings, before the knots and ranges. None, as in a file that
        names none, keeps the declared basis.
    rules : dict or None
        The shape rules, jumps and kinks set on the term in the editor:
        ``rules`` and ``points``, all the term is to have, where an end or a
        place the fit finds is ``{"find": None | [lo, hi], "name": ...}``.
        None, as in a file that names none, keeps those declared.
    """

    kind: str
    levels: list = field(default_factory=list)
    groups: dict = field(default_factory=dict)
    reference: Any = None
    unseen: str = "error"
    ranges: list = field(default_factory=list)
    specials: list | None = None
    knots: dict | None = None
    basis: dict | None = None
    rules: dict | None = None


@dataclass
class Structure:
    """The structural decisions of a model's features, without coefficients.

    Build one from a fitted model with :meth:`from_model`, write it with
    :meth:`to_json`, read it back with :func:`read_structure`, and build its
    decisions into a model with :meth:`apply`.

    Parameters
    ----------
    features : dict[str, FeatureStructure]
        The decisions for each feature, by the text of its column label.
    superglm_version : str
        The superglm version that exported the structure.

    Raises
    ------
    StructureError
        If an entry is not self-consistent: a group member outside the
        levels, a reference that is not a level or group, an unseen group that
        does not exist, or a malformed field.
    """

    features: dict[str, FeatureStructure]
    superglm_version: str = ""

    def __post_init__(self) -> None:
        self._check()

    def _check(self) -> None:
        """Refuse a structure that is not self-consistent, in its fixed sentences.

        Its features and their entries can be changed after it is built, so
        :meth:`to_json` checks them again before it writes.
        """
        for name, entry in self.features.items():
            if not isinstance(name, str) or not isinstance(entry, FeatureStructure):
                raise StructureError(_MALFORMED_FILE.format(field="features"))
            _check_feature(name, entry)

    @classmethod
    def from_model(cls, model, X=None) -> Structure:
        """The structure of ``model``'s categorical, ordered and spline features.

        Parameters
        ----------
        model : SuperGLM
            A fitted model; the structure is the one in force, with each
            reference as the fit resolved it.
        X : DataFrame, optional
            The data the model was fit on. It is read only to give a grouped
            term's levels their native types: a grouping matches levels as
            text, so without ``X`` or a declared ``levels=`` the fitted model
            knows them only as text.

        Returns
        -------
        Structure
            One entry per categorical, ordered and spline feature, keyed by
            its column label's text (a column labelled ``0`` as ``"0"``).
            Other features carry no structural decisions and are left out.

        Raises
        ------
        StructureError
            If the model is not a fitted SuperGLM, or a level cannot be written
            as JSON.
        """
        import superglm

        _require_superglm(model, "from_model")
        fitted = getattr(model, "_result", None) is not None
        frame = None
        if X is not None:
            from superglm._frame import as_eager_frame

            frame = as_eager_frame(X)
        features = {}
        for name, spec in getattr(model, "_specs", {}).items():
            kind = _kind(spec)
            if kind is None:
                continue
            # A file names a term by its label's text, as results do; a model
            # holds no two labels with one text, so apply() finds it again.
            text = str(name)
            if kind == "spline":
                # An unfitted spline has no placed knots to write; the model is refused below.
                features[text] = FeatureStructure(
                    kind=kind,
                    ranges=list(current_ranges(spec)),
                    knots=_knots_entry(spec) if fitted else None,
                    basis=_basis_entry(spec),
                )
            else:
                features[text] = _level_structure(name, spec, kind, frame)
            features[text].rules = _rules_entry(text, spec)
        if not fitted:
            # A model with no categorical or ordered term to name says so here.
            raise StructureError(_MODEL_UNFITTED)
        return cls(features=features, superglm_version=str(superglm.__version__))

    def to_json(self, path=None) -> str:
        """The structure as JSON text, written to ``path`` too when one is given.

        Keys are sorted, the indent is two spaces and the text ends in one
        newline, so two exports of one structure are byte-identical. The file
        is written as UTF-8 bytes, the same on every platform.

        Parameters
        ----------
        path : str or path-like, optional
            Where to write the file.

        Returns
        -------
        str
            The JSON text.
        """
        self._check()
        payload = {
            "features": {name: _entry_json(name, entry) for name, entry in self.features.items()},
            "format": FORMAT,
            "superglm_version": self.superglm_version,
        }
        text = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        text += "\n"
        if path is not None:
            Path(path).write_bytes(text.encode("utf-8"))
        return text

    @classmethod
    def from_json(cls, source) -> Structure:
        """Read a structure from JSON text, or from the mapping it parses to.

        Parameters
        ----------
        source : str, bytes or Mapping
            The text :meth:`to_json` returns, or its parsed form. To read a
            file, use :func:`read_structure`.

        Returns
        -------
        Structure

        Raises
        ------
        StructureError
            If the text is not JSON, the format is not
            ``"superglm.structure.v1"``, or an entry is malformed or not
            self-consistent.
        """
        if isinstance(source, Mapping):
            payload = source
        else:
            try:
                payload = json.loads(source, parse_constant=_refuse_constant)
            except (TypeError, ValueError) as exc:
                raise StructureError(_NOT_JSON) from exc
        fmt = payload.get("format") if isinstance(payload, Mapping) else None
        if fmt != FORMAT:
            raise StructureError(_UNKNOWN_FORMAT.format(fmt=fmt, expected=FORMAT))
        for key in payload:
            if key not in _FILE_FIELDS:
                raise StructureError(_MALFORMED_FILE.format(field=key))
        features = payload.get("features")
        if not isinstance(features, Mapping):
            raise StructureError(_MALFORMED_FILE.format(field="features"))
        version = payload.get("superglm_version", "")
        if not isinstance(version, str):
            raise StructureError(_MALFORMED_FILE.format(field="superglm_version"))
        entries = {name: _entry_from_json(name, entry) for name, entry in features.items()}
        return cls(features=entries, superglm_version=version)

    def apply(self, model, X=None):
        """An unfitted copy of ``model`` with these decisions built into its features.

        Nothing is fitted.  Each feature the structure names is rebuilt from the
        model's declared spec with the structure's grouping, reference, unseen policy
        and polynomial ranges, by the builders the editor uses; every other feature is
        copied as it is.  Groupings are built from the structure's level universe, as
        ``levels=`` declares one, so a group or reference whose levels have no rows in
        the fit is pinned to the base with a warning rather than refused.  Ranges on a
        ``ps`` or ``ns`` spline rebuild it as a ``bs`` spline with the same knots,
        degree and penalty order; a recorded basis rebuilds the declared spline as that
        kind before its knots and ranges.  The copy's penalties and family are those
        ``model`` was declared with, so a ``selection_penalty="auto"``, REML-estimated
        smoothing or ``NegativeBinomial(theta="auto")`` is estimated again at the next
        fit.

        Parameters
        ----------
        model : SuperGLM
            The model to build into, fitted or not.  It is left unchanged.
        X : DataFrame, optional
            The data the model will be fit on, read for two things.  Levels of a
            grouped term that the structure does not list go to its ``unseen`` group,
            or each into a level of its own when that is ``"error"`` or ``"base"``,
            with one warning per feature; a model that declares ``levels=`` refuses
            them.  Without ``X`` a grouped term covers only the structure's levels.
            ``X`` also places spline ranges: a spline whose boundary the model leaves to
            the data is fitted out to hold a range reaching past ``X``, with one
            warning, and a range the spline refuses on ``X`` is refused here.

        Returns
        -------
        SuperGLM
            An unfitted model, ready to ``fit``.

        Raises
        ------
        StructureError
            If ``model`` is not a SuperGLM, a feature is not in the model or is another
            kind of term, its levels are not those the model declares (an ordered term's
            bands in declared order), or its spline refuses a range.  Any other error
            while a feature is rebuilt is reported as that feature's refusal, with the
            error as its cause.
        """
        _require_superglm(model, "apply")
        frame = None
        if X is not None:
            from superglm._frame import as_eager_frame

            frame = as_eager_frame(X)
        specs = getattr(model, "_specs", None) or {}
        declared = dict(getattr(getattr(model, "_config", None), "feature_templates", ()))
        replacements = {}
        # The file names each term by its label's text (``0`` as "0").
        labels = {str(label): label for label in specs}
        for text in sorted(self.features):
            entry = self.features[text]
            _check_feature(text, entry)
            if text not in labels:
                raise StructureError(_ABSENT.format(feature=text))
            name = labels[text]
            spec = declared.get(name, specs[name])
            if _kind(spec) != entry.kind:
                raise StructureError(_KIND.format(feature=name, kind=entry.kind))
            try:
                replacements[name] = _rebuilt(model, name, spec, entry, frame)
            except StructureError:
                raise
            except Exception as exc:
                raise StructureError(_NOT_APPLIED.format(feature=name)) from exc
        # Penalties and family as declared: a calibrated selection_penalty="auto",
        # REML-estimated smoothing or NB2 theta="auto" belongs to the fit, so a fitted
        # model and its declaration give one copy.
        applied = clone_with_replaced_features(
            model,
            replacements,
            lambda1=configured_penalty(model).lambda1,
            lambda2=configured_lambda2(model),
        )
        applied.family = configured_family(model)
        return applied


def read_structure(path_or_mapping) -> Structure:
    """Read a structure file.

    Parameters
    ----------
    path_or_mapping : str, path-like or Mapping
        The path of a file :meth:`Structure.to_json` wrote, or its parsed JSON.

    Returns
    -------
    Structure

    Raises
    ------
    StructureError
        If the file is not a valid structure file; see
        :meth:`Structure.from_json`.
    """
    if isinstance(path_or_mapping, Mapping):
        return Structure.from_json(path_or_mapping)
    return Structure.from_json(Path(path_or_mapping).read_bytes())


# -- Reading a model -----------------------------------------------------------


def _require_superglm(model, method: str) -> None:
    """Refuse anything but a SuperGLM: a SuperLSS, or no model, has no structure here."""
    if not isinstance(model, SuperGLM):
        raise StructureError(_NOT_A_SUPERGLM.format(method=method, kind=type(model).__name__))


# The structure kind of each term kind it records.
_STRUCTURE_KINDS = {"ordered": "ordered", "categorical": "categorical", "spline": "spline"}


def _kind(spec) -> str | None:
    """The structure kind of a feature spec, or None for a kind it does not record."""
    return _STRUCTURE_KINDS.get(getattr(spec, "_term_kind", None))


def _level_structure(name: str, spec, kind: str, frame) -> FeatureStructure:
    """The levels, groups, reference and unseen policy of a fitted categorical or ordered term."""
    if spec._base_level == "" or spec._base_level is None:
        raise StructureError(_UNFITTED.format(feature=name))
    grouping = spec._grouping
    specials = None
    if kind == "ordered":
        # The declared levels, grouped or not: those on the curve with those a
        # structural decision took off it in their places, and the levels the
        # declaration makes special last.
        freed = freed_levels(spec)
        shown = {str(level): level for level in spec._special_display}
        universe = [
            shown.get(level, level) if level in freed else level
            for level in _declared_by_text(spec, full_level_order(spec))
        ]
        universe += [level for text, level in shown.items() if text not in freed]
        specials = list(spec._special_display) or None
        unseen = "error"
    else:
        universe = list(spec._levels)
        unseen = spec.unseen
    # A grouped categorical's fitted levels are group labels, which say nothing
    # about its raw levels' types.
    typed = [] if grouping is not None and kind == "categorical" else universe
    native = _native_levels(name, typed, spec, frame)
    groups: dict[str, list] = {}
    if grouping is not None:
        if kind == "categorical":
            # The fitted levels are group labels; the universe is the raw one,
            # in model order: each raw level where its group sits in the fit.
            at = {str(level): i for i, level in enumerate(spec._levels)}
            to_group = grouping.original_to_group
            raws = sorted(
                grouping.all_original_levels, key=lambda raw: at.get(str(to_group[raw]), len(at))
            )
            universe = [native.get(str(level), level) for level in raws]
        for label in grouping.grouped_levels:
            if kind == "ordered" and label == LEVEL and _read_as_blanks(spec):
                continue
            members = [str(member) for member in grouping.group_to_originals[label]]
            # A level grouped alone says nothing a level does not, except as
            # the group new levels go to, which must name a group.
            if members == [str(label)] and label != unseen:
                continue
            if not isinstance(label, str):
                raise StructureError(_NOT_WRITABLE.format(value=label, feature=name))
            groups[label] = [native.get(member, member) for member in members]
    reference = spec._base_level
    if str(reference) not in groups:
        reference = native.get(str(reference), reference)
    ranges = list(current_ranges(spec)) if kind == "ordered" else []
    _require_writable_levels(name, universe)
    if specials is not None:
        specials = [native.get(str(level), level) for level in specials]
    return FeatureStructure(
        kind=kind,
        levels=universe,
        groups=groups,
        reference=reference,
        unseen=unseen,
        ranges=ranges,
        specials=specials,
        knots=_knots_entry(spec) if kind == "ordered" else None,
        basis=_basis_entry(spec) if kind == "ordered" else None,
    )


def _read_as_blanks(spec) -> list[str]:
    """Return text labels grouped into ``"(missing)"`` on an opted-in ordered term.

    These are not ordered bands, so structure serialisation leaves them on the term.
    """
    if spec._grouping is None or not takes_blanks(spec):
        return []
    return [raw for raw in spec._grouping.group_to_originals.get(LEVEL, ()) if raw != LEVEL]


def _declared_by_text(spec, texts: list[str]) -> list:
    """The declared smooth levels named by ``texts``, in their own spellings where declared."""
    declared = {str(level): level for level in spec._declared_smooth_levels}
    return [declared.get(text, text) for text in texts]


def _require_writable_levels(name: str, levels: list) -> None:
    """Refuse, by name, levels a file cannot hold: not plain scalars, or two with one text.

    Checked before the entry is built, whose own check could only call them
    malformed and ask for the export that is failing.
    """
    seen: dict[str, Any] = {}
    for level in levels:
        _plain(level, name)
        first = seen.setdefault(str(level), level)
        if first is not level and first != level:
            raise StructureError(_SAME_TEXT.format(first=first, second=level, feature=name))


def _native_levels(name: str, universe: list, spec, frame) -> dict[str, Any]:
    """Each level's native value by its text: the term's own levels, declared, then X's column."""
    column = []
    if frame is not None and name in frame.columns:
        import pandas as pd

        column = pd.unique(
            np.asarray(label_values(frame.column_array(name)), dtype=object)
        ).tolist()
    return native_by_text(universe, getattr(spec, "_declared_levels", None) or [], column)


# -- Applying to a model ---------------------------------------------------------


def _rebuilt(model, name: str, spec, entry: FeatureStructure, frame):
    """A fresh, unfitted spec for ``name``: ``spec`` with ``entry``'s decisions."""
    column = frame.column_array(name) if frame is not None and name in frame.columns else None
    if entry.kind == "spline":
        return _rebuilt_spline(model, name, spec, entry, column)
    if entry.kind == "ordered":
        return _rebuilt_ordered(model, name, spec, entry, column)
    return _rebuilt_categorical_term(name, spec, entry, column)


def _rebuilt_categorical_term(name: str, spec, entry: FeatureStructure, column):
    levels = list(entry.levels)
    groups = {label: list(members) for label, members in entry.groups.items()}
    declared = accepted_levels(spec)
    # The declared levels must be the structure's exactly: grouped, a level the
    # grouping missed would be refused at fit; ungrouped, the declaration would fit
    # its own levels in place of the structure's. An opted-in term adds the blank
    # level itself, so neither side need declare it.
    added = {LEVEL} if takes_blanks(spec) else set()
    if declared is not None and _texts(declared) | added != _texts(levels) | added:
        raise StructureError(_UNIVERSE.format(feature=name))
    if groups and column is not None:
        levels, groups = _placed_new_levels(name, entry, levels, groups, column, declared)
    grouping = _grouping(levels, groups, order=[str(level) for level in levels])
    # A grouped term is declared with the structure's universe (as levels=), so a
    # group or reference with no rows in the next fit is pinned to the base with a
    # warning, not dropped.  Levels keep the file's model order.
    universe = list(levels) if grouping is not None and declared is None else None
    # Grouped, the design speaks the grouping's text; ungrouped, the builder
    # gives the reference its native type from the levels.
    base = entry.reference if grouping is None else str(entry.reference)
    # The reference is a level or group, whatever its name: one named "first"
    # is that level, not the policy.
    rules = None if entry.rules is None else read_rules(entry.rules)[0]
    return rebuilt_categorical(
        spec,
        spec,
        base=base,
        grouping=grouping,
        data=np.asarray(levels, dtype=object),
        unseen=entry.unseen,
        levels=universe,
        level=True,
        rules=rules,
    )


def _placed_new_levels(
    name: str, entry: FeatureStructure, levels: list, groups: dict, column, declared
):
    """``levels`` and ``groups`` with the column's unlisted levels placed where new levels go.

    Into the ``unseen`` group when it names one, else each as a level of its
    own; one warning names them and their rows. Missing values are left to
    the fit, which refuses them. A model that ``declared`` its levels refuses
    unlisted ones: placing them would widen its declaration.
    """
    import pandas as pd

    values = np.asarray(label_values(column), dtype=object).ravel()
    values = values[~np.asarray(pd.isna(values), dtype=bool)]
    known = {str(level) for level in levels}
    unlisted = ~pd.Series(values, dtype=object).astype(str).isin(known).to_numpy()
    if not unlisted.any():
        return levels, groups
    new = list({str(value): value for value in values[unlisted]}.values())
    new.sort(key=str)
    if declared is not None:
        raise StructureError(_OUTSIDE_DECLARED.format(feature=name, levels=new))
    rows = int(unlisted.sum())
    if entry.unseen in _POLICIES:
        destination = "are fitted as levels of their own"
    else:
        destination = f"go to the group {entry.unseen!r}"
        members = groups.get(entry.unseen)
        if members is None:
            # The policy names an ungrouped level, which becomes a group.
            members = [level for level in levels if str(level) == entry.unseen]
        groups[entry.unseen] = members + new
    warnings.warn(
        f"Levels of {name!r} the structure does not list {destination} "
        f"(unseen={entry.unseen!r}): {new} over {rows} row(s).",
        UserWarning,
        stacklevel=4,
    )
    return levels + new, groups


def _grouping(levels: list, groups: dict, *, order: list[str]):
    """The LevelGrouping ``groups`` makes of ``levels``, or None without groups."""
    if not groups:
        return None
    from superglm.features.grouping import collapse_levels

    return collapse_levels(
        [str(level) for level in levels],
        groups={label: [str(member) for member in members] for label, members in groups.items()},
        order=order,
    )


def _rebuilt_ordered(model, name: str, spec, entry: FeatureStructure, column):
    # The levels on the curve and those a decision took off it, in order, then
    # the levels the declaration makes special, which have no place.
    smooth = full_level_order(spec)
    current = [str(level) for level in spec._special_display]
    declared_specials = [level for level in current if level not in smooth]
    declared = [*smooth, *declared_specials]
    listed = [str(level) for level in entry.levels]
    # A file that names no specials keeps those the declaration makes.
    wanted = (
        declared_specials if entry.specials is None else [str(level) for level in entry.specials]
    )
    if takes_blanks(spec):  # Opted-in terms add ``(missing)`` themselves regardless of the file.
        listed, wanted = ([lev for lev in levels if lev != LEVEL] for levels in (listed, wanted))
    if sorted(declared) != sorted(listed):
        raise StructureError(_UNIVERSE.format(feature=name))
    for level in declared_specials:
        if level not in wanted:
            raise StructureError(_DECLARED_SPECIAL.format(level=level, feature=name))
    # The groups join neighbouring bands and the ranges run between bands, so
    # the bands must lie in the order the structure was made on. The specials,
    # free levels off the axis, may stand anywhere.
    if [level for level in listed if level not in wanted] != [
        level for level in smooth if level not in wanted
    ]:
        raise StructureError(_ORDER.format(feature=name))
    changes = {
        "freed": tuple(level for level in smooth if level in wanted and level not in current),
        "returned": tuple(level for level in current if level not in wanted),
    }
    if changes["freed"] and states_positional_breaks(spec):
        raise StructureError(_POSITIONAL_BREAKS.format(feature=name))
    groups, texts = entry.groups, _read_as_blanks(spec)
    if texts:
        groups = {**groups, LEVEL: texts}
    grouping = _grouping([*listed, *texts], groups, order=[*declared, *texts])
    # The reference is a band or group, whatever its name (level=True below).
    base = entry.reference if grouping is None else str(entry.reference)
    data = np.asarray(entry.levels, dtype=object)
    declared_basis = pristine_basis(spec)
    rebased = entry.basis is not None or entry.rules is not None
    if rebased:
        declared_basis = _rebased(name, declared_basis, entry)
    knotted = None if entry.knots is None else _knotted(name, declared_basis, entry.knots)
    if knotted is None and rebased:
        knotted = declared_basis
    # A model that declares these ranges keeps its spline, unless X needs it
    # fitted out to hold them.
    same = _same_ranges(entry.ranges, current_ranges(spec))
    if same and (column is None or not entry.ranges):
        return rebuilt_ordered_spec(
            spec, grouping=grouping, base=base, data=data, basis=knotted, level=True, **changes
        )
    _require_shapes(model, name, entry, knotted if rebased else None)
    source = pristine_basis(spec) if knotted is None else knotted
    knots = source._named_knots or source._explicit_knots
    boundary = source._explicit_boundary

    def hosted(ranges, bound=boundary):
        basis = shaped_spline(source, ranges, knots=knots, boundary=bound)
        return rebuilt_ordered_spec(
            spec, grouping=grouping, base=base, data=data, basis=basis, level=True, **changes
        )

    # The term without ranges places each band on the axis the ranges name.
    host = hosted([])
    ranges: list[PolynomialRange] = []
    for r in entry.ranges:
        try:
            bands = isinstance(r.lo, str) and isinstance(r.hi, str)
            lo, hi = band_edges(host, name, r.lo, r.hi) if bands else (r.lo, r.hi)
            new = PolynomialRange(lo, hi, r.degree, r.join)
            _require_shape_fits(source, new)
            ranges = merged_ranges(tuple(ranges), new, host._range_edge_value)
        except ValueError as exc:
            raise StructureError(_range_refusal(name, r.lo, r.hi, r.degree)) from exc
    if column is None or not ranges:
        return hosted(ranges)

    def fits(subset, bound):
        hosted(subset, bound).build(column)

    def extent():
        # Where the data's bands sit on the axis the spline is fitted over.
        probe = hosted([])
        probe.build(column)
        return probe._basis_spline.fitted_boundary

    position = host._range_edge_value
    in_order = sorted(ranges, key=lambda r: position(r.lo))
    placed = _placed_boundary(name, in_order, fits, boundary, extent, position)
    if same and placed == boundary:
        return rebuilt_ordered_spec(
            spec, grouping=grouping, base=base, data=data, basis=knotted, level=True, **changes
        )
    return hosted(ranges, placed)


def _rebuilt_spline(model, name: str, spec, entry: FeatureStructure, column):
    from superglm.dm_builder import resolve_discrete_n_bins, should_discretize
    from superglm.features._spline_ranges import validate_ranges

    rebased = entry.basis is not None or entry.rules is not None
    if rebased:
        spec = _rebased(name, spec, entry)
    if entry.knots is not None:
        spec = _knotted(name, spec, entry.knots)

    # A model that declares these ranges keeps its spline, unless X needs it
    # fitted out to hold them.
    same = _same_ranges(entry.ranges, current_ranges(spec))
    if same and (column is None or not entry.ranges):
        return spec
    _require_shapes(model, name, entry, spec if rebased else None)
    ranges: list[PolynomialRange] = []
    for r in entry.ranges:
        try:
            new = PolynomialRange(float(r.lo), float(r.hi), r.degree, r.join)
            _require_shape_fits(spec, new)
            if spec._explicit_boundary is not None:
                validate_ranges([new], spec.degree, *spec._explicit_boundary)
            ranges = merged_ranges(tuple(ranges), new, float)
        except ValueError as exc:
            raise StructureError(_range_refusal(name, r.lo, r.hi, r.degree)) from exc
    ranges.sort(key=lambda r: r.lo)

    def shaped(subset, bound):
        # The declared knots, not a fit's: the model is fit afresh.
        return shaped_spline(spec, subset, knots=spec._explicit_knots, boundary=bound)

    boundary = spec._explicit_boundary

    def placed_at(bound):
        return spec if same and bound == boundary else shaped(ranges, bound)

    if column is None or not ranges:
        return placed_at(boundary)
    try:
        x = numbers_at_fit(spec, column)
    except (TypeError, ValueError):
        return placed_at(boundary)  # not a numeric column: the fit says so
    x = x[np.isfinite(x)]
    if not x.size:
        return placed_at(boundary)

    def fits(subset, bound):
        # The fit's own range checks: knot placement on the values it sees.
        probe = shaped(subset, bound)
        binned = should_discretize(probe, model._discrete)
        probe._place_knots(
            x, None, resolve_discrete_n_bins(name, probe, model._n_bins) if binned else None
        )

    def extent():
        return float(x.min()), float(x.max())

    return placed_at(_placed_boundary(name, ranges, fits, boundary, extent, float))


def _placed_boundary(name: str, ranges: list, fits, boundary, extent, position):
    """The boundary that holds ``ranges`` on the data, or the structure's refusal.

    ``fits(subset, boundary)`` builds the term with ``subset`` of ``ranges`` and
    raises ``RangeError`` when the spline refuses it.  When the model leaves the
    boundary to the data (``boundary`` is None) and a range reaches past the data's
    ``extent()``, the spline is fitted out to the ranges' ends, with one warning.
    ``position`` places a range edge on the axis.
    """
    refusal = _refusal(name, ranges, fits, boundary)
    if refusal is None:
        return boundary
    if boundary is None:
        lo, hi = _quiet(extent)
        edges = [position(edge) for r in ranges for edge in (r.lo, r.hi)]
        wider = (min(lo, *edges), max(hi, *edges))
        if wider != (lo, hi):
            refusal = _refusal(name, ranges, fits, wider)
            if refusal is None:
                past = [r for r in ranges if position(r.lo) < lo or position(r.hi) > hi]
                spans = " and the ".join(_range_text(r.lo, r.hi, r.degree) for r in past)
                warnings.warn(
                    _FITTED_OUT.format(feature=name, spans=spans), UserWarning, stacklevel=5
                )
                return wider
    raise refusal


def _refusal(name: str, ranges: list, fits, boundary) -> StructureError | None:
    """The range sentence for the first range the spline refuses on the data, or None.

    The ranges are tried whole and, if refused, in growing prefixes in axis
    order, so the range named is the one the spline refuses alone or beside
    those before it. Data the term refuses for another reason is left to the
    fit, which reports it in its own words.
    """

    def refused(subset) -> RangeError | None:
        try:
            _quiet(lambda: fits(subset, boundary))
        except RangeError as exc:
            return exc
        except Exception:
            return None
        return None

    if refused(ranges) is None:
        return None
    for count in range(1, len(ranges) + 1):
        cause = refused(ranges[:count])
        if cause is not None:
            r = ranges[count - 1]
            refusal = StructureError(_range_refusal(name, r.lo, r.hi, r.degree))
            refusal.__cause__ = cause
            return refusal
    return None


def _quiet(probe):
    """``probe()`` with its warnings silenced: the fit gives them, once."""
    with quiet_warnings():
        return probe()


def _same_ranges(wanted, current) -> bool:
    def key(r):
        return (r.lo, r.hi, int(r.degree), r.join)

    return {key(r) for r in wanted} == {key(r) for r in current}


def _require_shapes(model, name: str, entry: FeatureStructure, source=None) -> None:
    """Refuse the first range when the term's spline takes no ranges at all.

    ``source`` is the spline the ranges go on when the structure's basis
    rebuilt the declared one.
    """
    if entry.ranges and shape_unavailable_reason(model, name, source) is not None:
        first = entry.ranges[0]
        raise StructureError(_range_refusal(name, first.lo, first.hi, first.degree))


def _require_shape_fits(source, r: PolynomialRange) -> None:
    """Refuse a range of higher degree than the spline, or a tangent join on a linear one."""
    if int(r.degree) > source.degree or (r.join == "tangent" and source.degree < 2):
        raise ValueError(f"the spline of degree {source.degree} cannot take {r}")


# -- JSON ------------------------------------------------------------------------


def _refuse_constant(constant: str):
    """Refuse JSON's non-standard NaN and Infinity, which no structure holds."""
    raise ValueError(f"non-finite constant {constant}")


def _knots_entry(spec) -> dict | None:
    """The knots of a spline term or ordered basis chosen in the editor, or None.

    ``positions`` are where the fit placed them; a rule's count, name and
    alpha are its declaration's.
    """
    declared = source_spline(spec)
    if declared is None or not getattr(declared, EDITOR_KNOTS_ATTRIBUTE, False):
        return None
    fitted = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
    positions = [float(v) for v in fitted.fitted_base_knots]
    stated = declared._named_knots is not None or declared._explicit_knots is not None
    return {
        "knot_alpha": float(declared.knot_alpha),
        "n_knots": len(positions) if stated else int(declared.n_knots),
        "positions": positions,
        "strategy": "explicit" if stated else str(declared.knot_strategy),
    }


def _basis_entry(spec) -> dict | None:
    """The kind and shrinkage of a spline term or ordered basis chosen in the editor, or None."""
    declared = source_spline(spec)
    if declared is None or not getattr(declared, EDITOR_BASIS_ATTRIBUTE, False):
        return None
    return {"kind": _spline_kind_name(declared), "select": bool(declared.select)}


def _is_basis(value) -> bool:
    """Whether ``value`` is a well-formed ``basis`` object."""
    if not isinstance(value, Mapping) or set(value) != set(_BASIS_FIELDS):
        return False
    return value["kind"] in _BASIS_KINDS and isinstance(value["select"], bool)


def _rebased(name: str, source, entry: FeatureStructure):
    """``source``, a declared spline, rebuilt with the basis and rules a structure entry records."""
    basis = entry.basis or {"kind": _spline_kind_name(source), "select": source.select}
    rules, points = (None, ()) if entry.rules is None else read_rules(entry.rules)
    try:
        spline = rebased_spline(source, kind=basis["kind"], select=basis["select"], rules=rules)
    except (ValueError, NotImplementedError) as exc:
        sentence = _NOT_APPLIED if entry.basis is None else _BASIS
        raise StructureError(sentence.format(feature=name)) from exc
    if entry.basis is not None:
        setattr(spline, EDITOR_BASIS_ATTRIBUTE, True)
    if rules is not None:
        spline._points = ()
    for kind, at in points:
        spline = with_point(spline, kind, at, column=name, term=repr(name))
    return spline


def _rules_entry(name: str, spec) -> dict | None:
    """The rules, jumps and kinks of a term they were set on in the editor, or None."""
    if not getattr(source_spline(spec) or spec, EDITOR_RULES_ATTRIBUTE, False):
        return None
    data = rules_data(spec, lambda end: _plain(end, name))
    for rule in declared_rules(spec):
        if rule.against is not None:
            warnings.warn(_AGAINST.format(rule=rule.describe(), feature=name), stacklevel=3)
    data["rules"] = [rule for rule in data["rules"] if "against" not in rule]
    return data


def _knots_json(knots: dict) -> dict[str, Any]:
    return {
        "knot_alpha": float(knots["knot_alpha"]),
        "n_knots": int(knots["n_knots"]),
        "positions": [float(v) for v in knots["positions"]],
        "strategy": str(knots["strategy"]),
    }


def _is_knots(value) -> bool:
    """Whether ``value`` is a well-formed ``knots`` object."""
    if not isinstance(value, Mapping) or set(value) != set(_KNOT_FIELDS):
        return False
    count, alpha, positions = value["n_knots"], value["knot_alpha"], value["positions"]
    if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
        return False
    if not _is_finite(alpha) or not 0.0 <= alpha <= 1.0:
        return False
    if value["strategy"] not in _KNOT_STRATEGIES or not isinstance(positions, list):
        return False
    if not positions or not all(_is_finite(v) for v in positions):
        return False
    if any(b <= a for a, b in zip(positions, positions[1:], strict=False)):
        return False
    return value["strategy"] != "explicit" or len(positions) == count


def _knotted(name: str, source, knots: dict):
    """``source``, a declared spline, with the knots a structure entry records."""
    stated = knots["strategy"] == "explicit"
    try:
        spline = respaced_spline(
            source,
            knots=knots["positions"] if stated else None,
            n_knots=int(knots["n_knots"]),
            knot_strategy=None if stated else knots["strategy"],
            knot_alpha=float(knots["knot_alpha"]),
        )
    except ValueError as exc:
        raise StructureError(_KNOTS.format(feature=name)) from exc
    setattr(spline, EDITOR_KNOTS_ATTRIBUTE, True)
    return spline


def _plain(value, feature: str):
    """``value`` as a JSON scalar of the same kind: a numpy scalar becomes its Python one."""
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, Integral):
        return int(value)
    if _is_finite(value):
        return float(value)
    raise StructureError(_NOT_WRITABLE.format(value=value, feature=feature))


def _entry_json(name: str, entry: FeatureStructure) -> dict[str, Any]:
    ranges = [
        {
            "degree": int(r.degree),
            "hi": _plain(r.hi, name),
            "join": r.join,
            "lo": _plain(r.lo, name),
        }
        for r in entry.ranges
    ]
    knots = None if entry.knots is None else _knots_json(entry.knots)
    extra = {} if knots is None else {"knots": knots}
    if entry.basis is not None:
        extra["basis"] = {"kind": entry.basis["kind"], "select": entry.basis["select"]}
    if entry.rules is not None:
        extra["rules"] = entry.rules
    if entry.kind == "spline":
        return {"kind": "spline", "ranges": ranges, **extra}
    payload = {
        "groups": {
            label: [_plain(member, name) for member in members]
            for label, members in entry.groups.items()
        },
        "kind": entry.kind,
        "levels": [_plain(level, name) for level in entry.levels],
        "reference": _plain(entry.reference, name),
        "unseen": entry.unseen,
    }
    if entry.kind == "ordered":
        payload["ranges"] = ranges
        if entry.specials is not None:
            payload["specials"] = [_plain(level, name) for level in entry.specials]
    return payload | extra


def _entry_from_json(name: str, entry) -> FeatureStructure:
    """One feature's parsed JSON as a FeatureStructure; its consistency is checked after."""
    if not isinstance(entry, Mapping):
        raise StructureError(_MALFORMED.format(feature=name, field="entry"))
    kind = entry.get("kind")
    if kind not in KINDS:
        raise StructureError(_MALFORMED.format(feature=name, field="kind"))
    for key in entry:
        if key != "kind" and key not in _FIELDS[kind]:
            raise StructureError(_MALFORMED.format(feature=name, field=key))
    ranges = entry.get("ranges", [])
    if not isinstance(ranges, list) or not all(_is_range_json(r) for r in ranges):
        raise StructureError(_MALFORMED.format(feature=name, field="ranges"))
    parsed = [_range_from_json(name, r) for r in ranges]
    knots = entry.get("knots")
    if knots is not None:
        knots = dict(knots) if isinstance(knots, Mapping) else knots
    basis = entry.get("basis")
    if basis is not None:
        basis = dict(basis) if isinstance(basis, Mapping) else basis
    rules = entry.get("rules")
    if kind == "spline":
        return FeatureStructure(kind=kind, ranges=parsed, knots=knots, basis=basis, rules=rules)
    groups = entry.get("groups", {})
    if not isinstance(groups, Mapping) or not all(isinstance(m, list) for m in groups.values()):
        raise StructureError(_MALFORMED.format(feature=name, field="groups"))
    levels = entry.get("levels")
    specials = entry.get("specials")
    return FeatureStructure(
        kind=kind,
        levels=list(levels) if isinstance(levels, list) else levels,
        groups={label: list(members) for label, members in groups.items()},
        reference=entry.get("reference"),
        unseen=entry.get("unseen", "error"),
        ranges=parsed,
        specials=list(specials) if isinstance(specials, list) else specials,
        knots=knots,
        basis=basis,
        rules=rules,
    )


def _is_range_json(value) -> bool:
    # A set, not sorted(): a Mapping may hold a key that is not text, which
    # cannot be ordered beside text.
    return isinstance(value, Mapping) and set(value) == set(_RANGE_FIELDS)


def _range_from_json(name: str, value: Mapping) -> PolynomialRange:
    try:
        return PolynomialRange(value["lo"], value["hi"], value["degree"], value["join"])
    except ValueError as exc:
        raise StructureError(
            _range_refusal(name, value["lo"], value["hi"], value["degree"])
        ) from exc


# -- Consistency -------------------------------------------------------------------


def _check_feature(name: str, entry: FeatureStructure) -> None:
    """Refuse an entry that is not self-consistent, in its fixed sentence."""
    if entry.kind not in KINDS:
        raise StructureError(_MALFORMED.format(feature=name, field="kind"))
    if not isinstance(entry.ranges, list) or not all(
        isinstance(r, PolynomialRange) for r in entry.ranges
    ):
        raise StructureError(_MALFORMED.format(feature=name, field="ranges"))
    if entry.kind != "ordered" and entry.specials is not None:
        raise StructureError(_MALFORMED.format(feature=name, field="specials"))
    if entry.knots is not None and (entry.kind == "categorical" or not _is_knots(entry.knots)):
        raise StructureError(_MALFORMED.format(feature=name, field="knots"))
    if entry.basis is not None and (entry.kind == "categorical" or not _is_basis(entry.basis)):
        raise StructureError(_MALFORMED.format(feature=name, field="basis"))
    if entry.kind == "spline":
        if entry.levels or entry.groups or entry.reference is not None or entry.unseen != "error":
            raise StructureError(_MALFORMED.format(feature=name, field="levels"))
        for r in entry.ranges:
            _check_numeric_range(name, r)
        return
    if entry.kind == "categorical" and entry.ranges:
        raise StructureError(_MALFORMED.format(feature=name, field="ranges"))
    texts = _check_levels(name, entry.levels)
    names = _check_groups(name, entry.groups, texts)
    if not _is_scalar(entry.reference):
        raise StructureError(_MALFORMED.format(feature=name, field="reference"))
    if str(entry.reference) not in names:
        raise StructureError(_REFERENCE.format(reference=entry.reference, feature=name))
    if not isinstance(entry.unseen, str):
        raise StructureError(_MALFORMED.format(feature=name, field="unseen"))
    if entry.kind == "ordered":
        if entry.unseen != "error":
            raise StructureError(_ORDERED_UNSEEN.format(feature=name))
        _check_specials(name, entry, set(texts))
        for r in entry.ranges:
            if not all(isinstance(edge, str) or _is_finite(edge) for edge in (r.lo, r.hi)):
                raise StructureError(_range_refusal(name, r.lo, r.hi, r.degree))
    elif entry.unseen not in _POLICIES and not (entry.groups and entry.unseen in names):
        raise StructureError(_UNSEEN.format(unseen=entry.unseen, feature=name))


def _check_levels(name: str, levels) -> list[str]:
    """The levels' texts; refused unless they are distinct plain scalars."""
    if not isinstance(levels, list) or not levels or not all(_is_scalar(v) for v in levels):
        raise StructureError(_MALFORMED.format(feature=name, field="levels"))
    texts = [str(level) for level in levels]
    if len(set(texts)) != len(texts):
        raise StructureError(_MALFORMED.format(feature=name, field="levels"))
    return texts


def _check_groups(name: str, groups, texts: list[str]) -> set[str]:
    """The names a reference or unseen policy may use: group labels and ungrouped levels."""
    if not isinstance(groups, Mapping):
        raise StructureError(_MALFORMED.format(feature=name, field="groups"))
    known = set(texts)
    owner: dict[str, str] = {}
    for label, members in groups.items():
        if not isinstance(label, str) or not isinstance(members, list) or not members:
            raise StructureError(_MALFORMED.format(feature=name, field="groups"))
        for member in members:
            if not _is_scalar(member) or str(member) not in known:
                raise StructureError(_MEMBER.format(group=label, feature=name, member=member))
            if str(member) in owner:
                raise StructureError(_TWO_GROUPS.format(member=member, feature=name))
            owner[str(member)] = label
    for label, members in groups.items():
        if label in known and label not in {str(member) for member in members}:
            raise StructureError(_GROUP_NAME.format(group=label, feature=name))
    return set(groups) | {text for text in texts if text not in owner}


def _check_specials(name: str, entry: FeatureStructure, texts: set[str]) -> None:
    """Refuse specials that are not levels, stand in a group, or include the reference."""
    specials = entry.specials
    if specials is None:
        return
    if not isinstance(specials, list) or not all(_is_scalar(level) for level in specials):
        raise StructureError(_MALFORMED.format(feature=name, field="specials"))
    special_texts = {str(level) for level in specials}
    if len(special_texts) != len(specials):
        raise StructureError(_MALFORMED.format(feature=name, field="specials"))
    for special in specials:
        if str(special) not in texts:
            raise StructureError(_SPECIAL.format(special=special, feature=name))
    for label, members in entry.groups.items():
        for member in members:
            if str(member) in special_texts:
                raise StructureError(
                    _GROUPED_SPECIAL.format(special=member, feature=name, group=label)
                )
    if str(entry.reference) in special_texts:
        raise StructureError(_SPECIAL_REFERENCE.format(reference=entry.reference, feature=name))


def _texts(levels) -> set[str]:
    """Levels as the text a grouping matches them by."""
    return {str(level) for level in levels}


def _check_numeric_range(name: str, r: PolynomialRange) -> None:
    if not (_is_finite(r.lo) and _is_finite(r.hi) and float(r.lo) < float(r.hi)):
        raise StructureError(_range_refusal(name, r.lo, r.hi, r.degree))


def _range_refusal(name: str, lo, hi, degree) -> str:
    """The range sentence: ``The spline of 'age' refuses the Line range 30–45; ...``."""
    return _RANGE.format(feature=name, span=_range_text(lo, hi, degree))


def _range_text(lo, hi, degree) -> str:
    """A range as the sentences name it: ``Line range 30–45``."""
    span = f"{_edge_text(lo)}–{_edge_text(hi)}"
    named = isinstance(degree, Integral) and not isinstance(degree, bool) and 0 <= degree <= 3
    shape = f"{SHAPE_NAMES[int(degree)]} range" if named else "range"
    return f"{shape} {span}"


def _edge_text(edge) -> str:
    if _is_finite(edge):
        return f"{edge:g}"
    if isinstance(edge, Integral) and not isinstance(edge, bool):
        # An integer past float64's range: its digits could run to thousands.
        return "inf" if edge > 0 else "-inf"
    return str(edge)


def _is_scalar(value) -> bool:
    return isinstance(value, str | bool | np.bool_) or _is_finite(value)


def _is_finite(value) -> bool:
    """Whether ``value`` is a number a file holds as itself, finite in float64.

    An integer (JSON writes it exactly) or a binary float.  A Decimal, Fraction or
    extended float could be written as a float64 that differs from it, and an
    integer past float64's range is no level or edge (``float`` would raise
    ``OverflowError``).
    """
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, Integral | float | np.float32 | np.float16
    ):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False
