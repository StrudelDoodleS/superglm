"""Random-effect feature specification."""

from __future__ import annotations

from collections.abc import Collection, Hashable
from typing import Any, Literal, TypeGuard

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._row_arrays import label_values
from superglm.features.categorical import Categorical, _codes_against
from superglm.features.missing import refuse_option
from superglm.types import GroupInfo, LambdaPolicy

# The values ``unseen=`` takes.
UNSEEN_POLICIES = ("population", "error")


class RandomEffect:
    """All-level categorical effect with a REML-estimated variance component.

    Every level keeps its own coefficient, shrunk toward the population value by
    the variance component ``tau_squared = phi / lambda`` that ``fit_reml``
    estimates; no level is dropped as a reference.

    Parameters
    ----------
    levels : list | tuple | Series | ndarray | CategoricalDtype, optional
        The level universe to bind to.  Without it the universe is the column's
        categorical dtype, else its sorted training levels.  A declared level with
        no training rows is not pinned the way an unpenalized dummy is: it keeps
        its own coefficient and shrinks to the population value, as a thinly
        observed level does.  Training rows outside the universe are an error.
    unseen : {"population", "error"}, default "population"
        Predict-time policy for levels outside the universe.  ``"population"``
        gives those rows the population value (a level effect of zero);
        ``"error"`` raises.
    missing : {"error"}, default "error"
        Missing values (NaN or None) in the column raise, at fit and at predict.
    lambda_policy : LambdaPolicy or None
        Control of the term's smoothing parameter.  None estimates it by REML;
        ``LambdaPolicy.fixed(value)`` holds it at ``value``.
    nested_in : hashable or None
        Another ``RandomEffect`` feature of the same model that this one is nested
        in: every level of this effect belongs to exactly one of its levels (a
        region within a country).  Nesting is also detected from the level codes
        without it; the declaration is checked on the training rows, and a row that
        breaks it is an error naming the row and both of the parent's levels.
        When the structured solver eliminates a random effect and this effect is
        its leaf (the random effect with the most levels; a ``FactorSmooth`` may
        stand beside it), the declared parent is in its elimination chain unless
        its smoothing parameter is zero, which moves it to the border; otherwise
        the declaration is only validated.

    Notes
    -----
    When a REML-estimated ``RandomEffect`` is fitted beside an unpenalised
    ``Categorical`` whose levels include some with exposure but no positive response
    (under a log link with a zero-mass family such as Tweedie or Poisson), those
    levels separate and the marginal likelihood becomes nearly flat in this term's
    variance.  The fitted variance component is then poorly determined, and for the
    estimated-scale Tweedie criterion it is also biased upward.  ``fit_reml`` warns
    on that configuration; treat the published ``tau_squared`` with care there.
    """

    # What the term is.
    _term_kind = "random_effect"

    requires_reml = True
    # Trained levels from other pieces of a splice (``distributional.splice_levels``);
    # they use the population value even when ``unseen="error"``.
    _levels_elsewhere: tuple = ()

    def __init__(
        self,
        *,
        levels=None,
        unseen: Literal["population", "error"] = "population",
        missing: Literal["error"] = "error",
        lambda_policy: LambdaPolicy | None = None,
        nested_in: Hashable | None = None,
    ):
        from superglm.features._level_source import resolve_level_source

        if nested_in is not None and not isinstance(nested_in, Hashable):
            raise TypeError("nested_in must be the name of another RandomEffect feature or None")
        if unseen not in UNSEEN_POLICIES:
            raise ValueError(f"unseen must be 'population' or 'error', got {unseen!r}")
        refuse_option(missing)
        if lambda_policy is not None and not isinstance(lambda_policy, LambdaPolicy):
            raise TypeError("lambda_policy must be a LambdaPolicy or None")

        self.unseen = unseen
        self.missing = missing
        self._lambda_policy = lambda_policy
        self.nested_in = nested_in
        self._declared_levels: list | None = (
            None if levels is None else resolve_level_source(levels, context="RandomEffect")
        )
        self._level_source: str = "declared" if levels is not None else "inferred"
        self._levels: list[Any] = []
        self._level_to_code: dict[Any, int] = {}

    def adopt_dtype_categories(self, categories: list) -> None:
        """Adopt a dtype-declared universe unless one is already declared."""
        if self._declared_levels is None:
            from superglm.features._level_source import resolve_level_source

            self._declared_levels = resolve_level_source(list(categories), context="RandomEffect")
            self._level_source = "dtype"

    def apply_level_binding(self, binding) -> None:
        """Adopt a full-frame universe when nothing more specific declared one.

        Only the levels are read: a penalized term has no base level, so its
        bindings carry ``base=None`` and there is nothing to pin.
        """
        if self._declared_levels is None and binding.levels is not None:
            self._declared_levels = list(binding.levels)
            self._level_source = "full-frame"

    def resolve_binding(self, values: NDArray, sample_weight=None):
        """Compute this spec's full-frame binding without mutating the spec."""
        import copy

        from superglm.types import LevelBinding

        # Build on a throwaway copy so the universe and its NaN checks stay
        # single-sourced in `build`.
        probe = copy.deepcopy(self)
        probe.build(values, sample_weight=sample_weight)
        return LevelBinding(levels=tuple(probe._levels), base=None)

    def _declared_codes(self, values: NDArray) -> NDArray[np.intp]:
        """Code *values* against the bound universe, rejecting anything outside it."""
        codes = pd.Index(self._levels).get_indexer(values).astype(np.intp, copy=False)
        if np.any(codes < 0):
            # A -1 under a bound universe is either a broken column or data the
            # declaration does not admit; those are different bugs.
            outside = values[codes < 0]
            if np.any(pd.isna(outside)):
                raise ValueError("RandomEffect column contains missing values (NaN or None).")
            raise ValueError(
                f"Training data contains levels outside the declared level universe: "
                f"{sorted(set(outside.tolist()), key=str)}. Declared: "
                f"{sorted(self._levels, key=str)}. Widen levels= or fix the column."
            )
        return codes

    def build(
        self,
        x: NDArray,
        sample_weight: NDArray[np.floating] | None = None,
    ) -> GroupInfo:
        """Factorize all fitted levels without dropping a reference category."""
        del sample_weight
        values = label_values(np.asarray(x).ravel())
        if self._declared_levels is not None:
            self._levels = list(self._declared_levels)
            codes = self._declared_codes(values)
        else:
            codes, uniques = pd.factorize(values, sort=True)
            if np.any(codes < 0):
                raise ValueError("RandomEffect column contains missing values (NaN or None).")
            self._levels = uniques.tolist()
        self._level_to_code = {level: code for code, level in enumerate(self._levels)}
        # Expose the attributes categorical readers expect only when smoothing is fixed at zero;
        # clear them first so a shrunken rebuild never inherits attributes from an unshrunk build.
        read = {"_non_base": self._levels, "_base_level": None, "_grouping": None}
        for key, value in {**read, "_separated_levels_at_fit": ()}.items():
            vars(self).pop(key, None)
            if is_free_factor(self):
                setattr(self, key, value)
        return GroupInfo(
            columns=None,
            n_cols=len(self._levels),
            penalized=True,
            cat_codes=codes.astype(np.intp, copy=False),
            lambda_policies=(
                None if self._lambda_policy is None else {"_default": self._lambda_policy}
            ),
            structured_kind="random_effect",
            random_effect_nested_in=getattr(self, "nested_in", None),
        )

    def _canonical_level_labels(self, x: NDArray) -> NDArray:
        """Return ``x`` converted to the label representation used by ``_levels``."""
        return label_values(x)

    def _bounded_levels(self, gone: Collection, way: str = "zero") -> set:
        """Return an empty set; random effects carry no relativity caps."""
        return set()

    def _predicted_levels(self, x: NDArray) -> set:
        """Return the set of fitted levels reached by the rows of ``x``."""
        codes = self._prediction_codes(x)
        return {self._levels[code] for code in np.unique(codes[codes >= 0])}

    def _rows_at(self, x: NDArray, levels) -> NDArray[np.bool_]:
        """Return a boolean mask of rows in ``x`` matching any label in ``levels``."""
        return _codes_against(np.asarray(x).ravel(), list(levels)) >= 0

    def validate_prediction_values(self, x: NDArray) -> None:
        """Reject missing values without applying the unseen-level policy."""
        values = np.asarray(x).ravel()
        if np.any(pd.isna(values)):
            raise ValueError("RandomEffect column contains missing values (NaN or None).")

    def _prediction_codes(self, x: NDArray) -> NDArray[np.intp]:
        values = np.asarray(x).ravel()
        self.validate_prediction_values(values)
        codes = _codes_against(values, self._levels)
        unseen_mask = codes < 0
        if self.unseen == "error" and np.any(unseen_mask):
            unseen_mask &= _codes_against(values, list(self._levels_elsewhere)) < 0
            if unseen := pd.unique(values[unseen_mask]).tolist():
                raise ValueError(f"Encountered unseen RandomEffect levels: {unseen}.")
        return codes

    _scored_codes = _prediction_codes  # Alias matching Categorical's reader interface.

    def score(
        self,
        x: NDArray,
        beta: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """Select fitted level effects without materializing one-hot columns."""
        codes = self._prediction_codes(x)
        effects = np.zeros(len(codes), dtype=np.float64)
        known = codes >= 0
        effects[known] = np.asarray(beta, dtype=np.float64)[codes[known]]
        return effects

    def transform(self, x: NDArray) -> NDArray[np.floating]:
        """Materialize a small all-level one-hot reference matrix."""
        codes = self._prediction_codes(x)
        transformed = np.zeros((len(codes), len(self._levels)), dtype=np.float64)
        known = codes >= 0
        transformed[np.flatnonzero(known), codes[known]] = 1.0
        return transformed

    def reconstruct(self, beta: NDArray[np.floating]) -> dict[str, Any]:
        """Return one fitted effect for every represented level."""
        effects = {
            level: float(value)
            for level, value in zip(self._levels, np.asarray(beta).ravel(), strict=True)
        }
        return {
            "levels": self._levels.copy(),
            "effects": effects,
            "log_relativities": effects.copy(),
            "relativities": {level: float(np.exp(value)) for level, value in effects.items()},
        }


def is_free_factor(spec) -> TypeGuard[Any]:
    """Return whether ``spec`` gives each level a coefficient free of a smoothing penalty.

    True for ``Categorical`` and for ``RandomEffect`` with its smoothing parameter
    fixed at zero. Levels of a free factor can separate, so separation scans inspect
    them and the REML level hold excludes them from the criterion.
    """
    if isinstance(spec, RandomEffect):
        return spec._lambda_policy is not None and spec._lambda_policy.is_off
    return isinstance(spec, Categorical)


# Near-nesting disclosure: an undeclared pair of random effects is named when all but a few
# rows nest, "a few" being at most this share of the rows (at least one), and the child's
# levels place most of the rows off the parent's commonest level (Goodman & Kruskal's lambda
# above one half; 1954, J. Amer. Statist. Assoc. 49, 732-764).  Without the second condition
# a parent with one rare level would be named under every child.  This is a disclosure choice,
# not a routing input.
_NEAR_NESTING_SHARE = 0.01
_NEAR_NESTING_ROWS_SHOWN = 3
_NEAR_NESTING_PAIRS_SHOWN = 3
# The first look takes at least this many rows (or all there are) on and off the parent's
# commonest level, so an unrelated child is usually dropped without reading every row.
_NEAR_NESTING_FIRST_ROWS = 4096


def _factorized(values) -> tuple[NDArray[np.intp], NDArray]:
    codes, uniques = pd.factorize(np.asarray(values).ravel())
    return codes.astype(np.intp, copy=False), np.asarray(uniques, dtype=object)


def _first_rows(codes: NDArray[np.intp], n_levels: int) -> NDArray[np.intp]:
    """The first row of every level (``-1`` for a level with no row)."""
    first = np.full(n_levels, -1, dtype=np.intp)
    rows = np.arange(len(codes), dtype=np.intp)
    first[codes[::-1]] = rows[::-1]
    return first


def _majority_parents(
    child_codes: NDArray[np.intp], parent_codes: NDArray[np.intp], n_child: int, n_parent: int
) -> NDArray[np.intp]:
    """Each child level's most frequent parent level (ties: the lowest parent code).

    The entry of a child level with no row is unspecified.  The child-by-parent
    counts are one ``np.bincount`` over the rows when the table has no more
    cells than there are rows, so it costs no more than the codes; a larger
    table is counted over its occupied cells, sorted.
    """
    pair = child_codes.astype(np.int64) * n_parent + parent_codes
    cells = n_child * n_parent
    if cells <= pair.size:
        return np.bincount(pair, minlength=cells).reshape(n_child, n_parent).argmax(axis=1)
    occupied, counts = np.unique(pair, return_counts=True)
    cell_child = occupied // n_parent
    order = np.lexsort((-counts, cell_child))
    leading = order[np.r_[True, cell_child[order][1:] != cell_child[order][:-1]]]
    majority = np.empty(n_child, dtype=np.intp)
    majority[cell_child[leading]] = occupied[leading] % n_parent
    return majority


def random_effect_specs(specs) -> dict:
    """The ``RandomEffect`` features of a feature mapping, in its order."""
    return {name: spec for name, spec in specs.items() if isinstance(spec, RandomEffect)}


def validate_declared_nesting(specs, column) -> None:
    """Check every ``RandomEffect(nested_in=)`` declaration on the training rows.

    ``specs`` maps feature names to specs and ``column(name)`` returns a
    feature's training values.  The declared parent must be another
    ``RandomEffect`` feature, and every level of the child must meet one
    parent level on the training rows; a row that breaks it raises a
    ``ValueError`` naming the row (its position in the training data) and
    both parent levels.  Missing values are left to the specs' own check.
    """
    effects = random_effect_specs(specs)
    for child, spec in effects.items():
        parent = getattr(spec, "nested_in", None)
        if parent is None:
            continue
        if parent == child or parent not in effects:
            raise ValueError(
                f"RandomEffect {child!r} is declared nested_in={parent!r}, which is not "
                "another RandomEffect feature of this model."
            )
        child_codes, child_levels = _factorized(column(child))
        parent_codes, parent_levels = _factorized(column(parent))
        if np.any(child_codes < 0) or np.any(parent_codes < 0):
            continue
        first = _first_rows(child_codes, len(child_levels))[child_codes]
        broken = np.flatnonzero(parent_codes[first] != parent_codes)
        if broken.size:
            row = int(broken[0])
            head = int(first[row])
            raise ValueError(
                f"RandomEffect {child!r} is declared nested_in={parent!r}, but its level "
                f"{child_levels[child_codes[row]]!r} occurs under {parent!r} level "
                f"{parent_levels[parent_codes[head]]!r} (row {head}) and under "
                f"{parent_levels[parent_codes[row]]!r} (row {row}); rows are counted from 0 "
                f"in the training data, and {broken.size} row(s) break the declaration. Fix "
                f"those rows, or remove nested_in to fit {child!r} and {parent!r} as crossed "
                "effects."
            )


def near_nesting_note(specs, column) -> str | None:
    """Return one warning message naming every qualifying near-nested pair, or ``None``.

    A pair is an ordered (child, parent) of ``RandomEffect`` features with at least as many
    child levels, neither declared (``validate_declared_nesting`` covers those) nor holding a
    missing value. The rows off their child level's most frequent parent level break nesting;
    ``_NEAR_NESTING_SHARE`` gives the rule that names a pair from their count, unweighted.
    Pairs are listed by ``1 - lambda``, least broken first, the first few with example rows.
    The fit treats each as crossed; the note never changes its route.
    """
    effects = random_effect_specs(specs)
    coded = {name: _factorized(column(name)) for name in effects} if len(effects) > 1 else {}
    coded = {name: pair for name, pair in coded.items() if not np.any(pair[0] < 0)}
    heads = {name: _first_rows(codes, len(levels)) for name, (codes, levels) in coded.items()}
    found = []
    for parent, (parent_codes, parent_levels) in coded.items():
        n = len(parent_codes)
        usual = parent_codes == np.bincount(parent_codes).argmax()
        sides = (np.flatnonzero(~usual), np.flatnonzero(usual))
        outside = sides[0].size
        limit = min(max(1, int(_NEAR_NESTING_SHARE * n)), (outside - 1) // 2)
        few = max(_NEAR_NESTING_FIRST_ROWS, 3 * limit)
        first = np.concatenate([side[:: max(1, side.size // few)] for side in sides])
        for child, (child_codes, child_levels) in coded.items():
            if (
                limit < 1
                or parent == child
                or getattr(effects[child], "nested_in", None) == parent
                or len(child_levels) < len(parent_levels)
            ):
                continue
            shape = len(child_levels), len(parent_levels)
            # A subset never has more broken rows than all rows do. Look at one first only when
            # it is at most a quarter of the rows and its table needs no sort.
            if 4 * first.size <= n and shape[0] * shape[1] <= first.size:
                some, above = child_codes[first], parent_codes[first]
                if np.count_nonzero(_majority_parents(some, above, *shape)[some] != above) > limit:
                    continue
            if np.array_equal(parent_codes[heads[child]][child_codes], parent_codes):
                continue  # nested: the solver detects it from the codes
            majority = _majority_parents(child_codes, parent_codes, *shape)
            broken = np.flatnonzero(majority[child_codes] != parent_codes)
            if broken.size > limit:
                continue
            examples = "; ".join(
                f"row {int(row)}: {child!r} level {child_levels[child_codes[row]]!r} under "
                f"{parent!r} level {parent_levels[parent_codes[row]]!r}, where most of its rows "
                f"are under {parent_levels[majority[child_codes[row]]]!r}"
                for row in broken[:_NEAR_NESTING_ROWS_SHOWN]
            )
            pair = f"{child!r} is nested in {parent!r} except for {broken.size} row(s)"
            found.append((broken.size / outside, pair, examples))
    if not found:
        return None
    found.sort(key=lambda entry: entry[0])
    lines = [f"{pair} ({examples})" for _, pair, examples in found[:_NEAR_NESTING_PAIRS_SHOWN]]
    lines += [pair for _, pair, _ in found[_NEAR_NESTING_PAIRS_SHOWN:]]
    return (
        f"{len(found)} pair(s) of random effects are nested except for a few rows, so the fit "
        "treats each pair as crossed. If every level of the first effect belongs to one level "
        "of the second, fix those rows and declare it with RandomEffect(nested_in=...). "
        "Pairs are listed least broken first; rows are counted from 0 in the training "
        "data.\n  " + "\n  ".join(lines)
    )
