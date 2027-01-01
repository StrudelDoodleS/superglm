"""Build-time detection of separated categorical cells and levels.

A categorical level, or crossed-categorical cell, with exposure whose responses all
sit on the response distribution's boundary (all ``y == 0`` for a log-link Poisson /
Tweedie / negative-binomial fit; all 0 or all 1 for binomial) has no finite
maximum-likelihood estimate: IRLS drifts until the objective stagnates and returns
fitted values collapsed to the boundary, while rank metrics still look healthy. This is
nonexistence of the exponential-family MLE (Haberman 1974; Fienberg and Rinaldo 2012,
*Ann. Statist.* 40(2); Albert and Anderson 1984, *Biometrika* 71(1) for binomial). In
general it is a linear program (Konis 2007), but for indicator blocks the directions of
recession are exactly the cells with exposure and boundary-only response, so the O(n)
scan is exact. It runs at design-build time on the dense and ``discrete=True`` paths. A
term bounded by an active selection penalty, or a ``Categorical`` under a fit-time cap, is
skipped (the bounded optimum is finite); only ``selection_penalty`` is consulted, since
``Categorical`` blocks carry no ``lambda2``. A SuperGLM fit call states what it found once,
when it returns, with the values of the fit it publishes (``disclosure_scope``).
"""

from __future__ import annotations

import contextlib
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._roundoff import UNIT_ROUNDOFF, gamma
from superglm._row_arrays import row_array, row_blocks
from superglm._warn import _PACKAGE_PREFIX, warn_caller
from superglm.distributions import Gaussian, scale_is_known
from superglm.links import is_multiplicative

_CONTEXTLIB = contextlib.__file__

#: Working-weight ratio past which an exhausted, stagnant IRLS run is treated
#: as the runtime signature of separation (see ``format_runtime_message``).
EXTREME_WEIGHT_RATIO = 1e12

#: Relative deviance change below which the objective counts as stagnant for
#: the runtime backstop.  Deliberately far below any convergence tolerance:
#: separation plateaus print ``delta=0.00e+00`` while coefficients still walk.
STAGNANT_DEVIANCE_DELTA = 1e-10


class SeparationWarning(UserWarning):
    """A term contains cells whose maximum-likelihood estimate is infinite."""


#: How a caller silences ``SeparationWarning`` while keeping the separation hold (``separation="ignore"`` turns both off).
SILENCED = (
    "To silence this warning without turning off separation handling: "
    "warnings.filterwarnings('ignore', category=superglm.SeparationWarning)."
)
_FIT_ANYWAY = "Pass separation='warn' to fit with a warning."


class SeparationError(ValueError):
    """Refusal to fit (or certify) a design containing separated cells.

    ``levels`` is true when the finding names factor levels or crossed cells
    (the build-time scans), whose remedy is grouping them; an intercept-only
    finding and the runtime backstop's, which names model terms, are not.
    """

    def __init__(self, *args: object, levels: bool = False) -> None:
        # A refusal replaces the silencing note with the warn-mode instruction.
        said = [a.replace(SILENCED, _FIT_ANYWAY) if isinstance(a, str) else a for a in args]
        super().__init__(*said)
        self.levels = levels


# What a public fit call says about separation.  A call can build its design
# several times (a theta or power search, then its publication refit) and run
# many coefficient solves; it names each design finding once, and the runtime
# finding of the state it publishes only.

#: The design notices this public fit call has emitted; ``None`` outside one.
_DISCLOSED: ContextVar[set[str] | None] = ContextVar("superglm_separation_disclosed", default=None)

#: The separated levels and cells this public fit call's builds found, held for
#: the one disclosure it makes when it returns; ``None`` outside one.
_PENDING: ContextVar[list[SeparatedLevels] | None] = ContextVar(
    "superglm_separation_pending", default=None
)


@contextmanager
def disclosure_scope(model: Any) -> Iterator[None]:
    """``model``'s public fit call: each distinct separation notice inside it is emitted once.

    Each call opens its own scope, restoring the enclosing one on exit, so an
    independent fit started inside another call (from a progress callback)
    reports what it finds.  A fit the enclosing call runs and discards
    (``_discarded_fit``: a power-search candidate's ``fit_reml``, a ``drop1``
    comparison fit) shares that call's scope.

    The separated levels and cells its builds find are held for one disclosure.
    The fit the call publishes states them, with its values, before it is installed
    (``take_held_levels``, read by ``fit_state.capture_fit_state``), so a warning
    raised as an error leaves the previous fit in place.  A call that publishes
    none (``drop1``), or fails, states them as its builds counted them when it
    returns.
    """
    if getattr(model, "_discarded_fit", False) and _DISCLOSED.get() is not None:
        yield
        return
    token = _DISCLOSED.set(set())
    held: list[SeparatedLevels] = []
    pending_token = _PENDING.set(held)
    try:
        yield
    finally:
        _PENDING.reset(pending_token)
        _DISCLOSED.reset(token)
        if held:
            lines = [line for line, _, _ in held_lines(held)]
            message = format_separated_levels(lines, held[-1])
            warnings.warn(message, SeparationWarning, stacklevel=_caller_level())


def _caller_level() -> int:
    """``warnings.warn``'s ``stacklevel``, from its caller, of the first frame outside superglm.

    ``contextlib``'s frames are stepped over too, since a scope's ``finally`` runs
    under its ``__exit__``.  Counted here: ``skip_file_prefixes`` does not step over
    that frame for a generator's warning (CPython 3.13 lands it in ``contextlib``).
    """
    frame, level = sys._getframe(2), 2
    while frame is not None and frame.f_code.co_filename.startswith((_PACKAGE_PREFIX, _CONTEXTLIB)):
        frame, level = frame.f_back, level + 1
    return level


def take_held_levels() -> list[SeparatedLevels]:
    """What this fit call's builds found separated, handed to the fit it publishes; then none."""
    held = _PENDING.get()
    if not held:
        return []
    taken = list(held)
    held.clear()
    return taken


def warn_separation(message: str, *, stacklevel: int) -> None:
    """Warn ``message`` at the caller's ``stacklevel``, unless this fit call already has."""
    disclosed = _DISCLOSED.get()
    if disclosed is not None:
        if message in disclosed:
            return
        disclosed.add(message)
    warnings.warn(message, SeparationWarning, stacklevel=stacklevel + 1)


def disclose_runtime_separation(message: str | None, mode: str) -> None:
    """Warn, or refuse under ``"error"``, with the runtime finding of a fit the caller receives.

    The solvers record the backstop's finding on the state they return
    (``PIRLSResult.separation_message``) and warn about nothing: a REML
    candidate, a theta or power evaluation, a line-search trial or a discarded
    refit is evidence about that solve, not about the fit the caller receives.
    """
    if message is None or mode == "ignore":
        return
    if mode == "error":
        raise SeparationError(message)
    held = _HELD.get()
    if held is not None:
        held.append(message)
        return
    warn_caller(message, SeparationWarning)


#: Separation warnings held back by an active ``held_warnings`` scope, or ``None``.
_HELD: ContextVar[list | None] = ContextVar("superglm_separation_held", default=None)


@contextmanager
def held_warnings() -> Iterator[list]:
    """Collect, rather than emit, the separation warnings of fits run inside this block.

    Used by callers that revise a fit before returning it (such as an editor final fit
    carrying edits), so the caller can warn about the result it returns. Refusals under
    ``"error"`` are not held. Runtime findings are stored as message strings and
    build-time findings as ``SeparatedLevels``; prediction warnings are dropped.
    """
    held: list = []
    token = _HELD.set(held)
    try:
        yield held
    finally:
        _HELD.reset(token)


def refuses_on_publication(model: Any) -> bool:
    """Whether a runtime finding on the fit ``model`` is solving now refuses it.

    Under ``"error"``, a fit the caller receives is refused as soon as its
    state is known, before anything else describes it.  A discarded fit
    (``_discarded_fit``) and a refit of an NB2 theta alternation, which a later
    refit may supersede, are decided where the call publishes
    (``capture_fit_state``).
    """
    return (
        getattr(model, "_separation", "warn") == "error"
        and not getattr(model, "_discarded_fit", False)
        and not getattr(model, "_nb_theta_search", False)
    )


def refuse_published_separation(model: Any, result: Any) -> None:
    """Refuse ``result``, the state ``model``'s fit returns, when it carries a finding."""
    message = getattr(result, "separation_message", None)
    if message is not None and refuses_on_publication(model):
        raise SeparationError(message)


def disclose_solver_separation(message: str | None, mode: str) -> None:
    """An exported optimizer's own disclosure of the state it returns, as a solver's.

    ``"warn"`` warns at the optimizer's caller, ``"error"`` refuses, and
    ``"ignore"`` and ``"record"`` say nothing.
    """
    if mode != "record":
        disclose_runtime_separation(message, mode)


def format_path_runtime_message(lambdas: NDArray, findings: Sequence[str | None]) -> str | None:
    """One statement for a regularization path: the points whose solve has a runtime finding."""
    hit = [i for i, finding in enumerate(findings) if finding is not None]
    if not hit:
        return None
    points = ", ".join(f"{float(lambdas[i]):.4g}" for i in hit)
    return (
        f"fit_path: {len(hit)} of {len(findings)} path points (lambda {points}) carry the "
        f"runtime separation finding. At lambda {float(lambdas[hit[0]]):.4g}: {findings[hit[0]]}"
    )


def format_drop1_runtime_message(findings: Sequence[tuple[str, str]]) -> str | None:
    """One statement for ``drop1``: the dropped features whose comparison fit has a runtime finding."""
    if not findings:
        return None
    if len(findings) == 1:
        opening = (
            f"the comparison fit without {findings[0][0]!r} carries the runtime separation "
            "finding, so the deviance change and test for dropping it compare"
        )
    else:
        names = " and ".join(f"without {name!r}" for name, _ in findings)
        opening = (
            f"the comparison fits {names} each carry the runtime separation finding, so the "
            "deviance change and test for dropping each compare"
        )
    return (
        f"drop1: {opening} with a fit that is not a maximum-likelihood fit. "
        f"Without {findings[0][0]!r}: {findings[0][1]}"
    )


@dataclass(frozen=True)
class SeparatedTerm:
    """Separated levels, crossed cells, specials, numeric values or intercept of one term."""

    term: str
    # "levels" (Categorical), "cells" (crossed), "intercept",
    # "specials" (OrderedCategorical specials), "values" (Numeric), "ranges" (a Piecewise or
    # Polynomial), "slopes" (a level's own slope of a number), or "sets" (rows that levels of
    # several terms share: its term is its label)
    kind: str
    boundary: str  # "zero" or "one"
    labels: list[Any]  # level names, or (level1, level2) pairs
    n_occupied: int  # occupied levels/cells scanned in this term
    # Each label's positive-weight training rows, in label order: what the
    # disclosure counts and prices. Only a build's own findings carry them.
    rows: tuple[NDArray, ...] = field(default=(), compare=False, repr=False)
    # A crossed term's occupied cells (positive weight), base row and column
    # included: the design rows its readers test contrasts against.
    occupied: tuple = field(default=(), compare=False, repr=False)


def has_boundary(distribution: Any) -> bool:
    """Return whether ``distribution`` puts probability mass on 0 (or 1 for binary data), regardless of link."""
    from superglm.distributions import Binomial, NegativeBinomial, Poisson, Tweedie

    return isinstance(distribution, Binomial | NegativeBinomial | Poisson | Tweedie)


def response_boundaries(distribution: Any, link: Any) -> tuple[str, ...]:
    """Boundaries of the response support reachable only at infinite eta.

    Returns a subset of ``("zero", "one")``.  ``"zero"`` means the fitted mean
    reaches 0 only as ``eta -> -inf`` and the distribution puts positive mass
    on ``y == 0``; ``"one"`` is the binomial upper boundary at ``eta -> +inf``.
    An empty tuple disables the separation scan for this family/link: with the
    boundary at finite eta (identity, sqrt) the MLE sits on the parameter-space
    boundary instead of escaping to infinity, which is a different (bounded)
    failure mode.
    """
    from superglm.distributions import (
        Binomial,
        NegativeBinomial,
        Poisson,
        Tweedie,
    )
    from superglm.links import CauchitLink, CloglogLink, LogitLink, LogLink, ProbitLink

    if isinstance(distribution, Binomial):
        if isinstance(link, LogitLink | ProbitLink | CloglogLink | CauchitLink):
            return ("zero", "one")
        if isinstance(link, LogLink):
            return ("zero",)
        return ()
    mass_at_zero = isinstance(distribution, Poisson | NegativeBinomial) or (
        isinstance(distribution, Tweedie) and 1.0 <= float(distribution.p) < 2.0
    )
    if mass_at_zero and isinstance(link, LogLink):
        return ("zero",)
    return ()


#: Fixed prior weight equivalent to ten counts for curveless ``sz`` levels and the two-value curve threshold.
TEN_CLAIMS = 10.0


class LevelClaims(NamedTuple):
    """Per-predictor response counts and ridge weight governing ``sz`` level curve eligibility.

    ``held`` holds one non-negative count array per response boundary (or uncensored-row
    indicators when ``boundaries`` is empty, for unbounded continuous responses).
    ``weight`` is called lazily only when a level drops its curve; ``on_mean`` marks the
    mean predictor; ``without`` maps group columns to levels already curveless on the mean.
    """

    held: tuple[NDArray, ...]
    boundaries: tuple[str, ...]
    weight: Callable[[], float]
    on_mean: bool = True
    without: Mapping[Hashable, set] = MappingProxyType({})


def claims_held(
    y: NDArray, weights: NDArray, boundaries: tuple[str, ...], *, amounts: bool, replicated: bool
) -> tuple[NDArray, ...]:
    """Return per-row response counts away from each boundary in ``boundaries``.

    Counts weighted responses away from ``"zero"`` and ``"one"``; with ``amounts=True``
    (Tweedie), each positive-response row counts as 1 (or its frequency weight when
    ``replicated=True``).
    """
    if amounts:
        y = (y > 0.0).astype(np.float64)
        weights = weights if replicated else (weights > 0.0).astype(np.float64)
    return tuple(weights * (y if edge == "zero" else 1.0 - y) for edge in boundaries)


def levels_short_of_claims(
    design: Any, claims: LevelClaims, weights: NDArray
) -> tuple[NDArray[np.bool_], NDArray[np.float64] | None]:
    """Identify ``sz`` levels that cannot support a curve and return per-level counts.

    With response boundaries, a level qualifies on the mean with non-boundary responses at
    ``max(m, 3)`` or more distinct covariate values, or (when ``m <= 2``) at 2 values with
    more than ``TEN_CLAIMS``; binary responses apply this to both 0s and 1s and also exclude
    separated levels. On non-mean predictors, a level needs more than ``TEN_CLAIMS`` at
    ``max(m, 3)`` or more values. Without boundaries, a level needs uncensored rows at ``m``
    distinct values, none are dropped if fewer than two curves would remain, and the count
    array is ``None``.
    """
    from superglm.solvers._structured.layout import (
        _sz_penalty_null_space,
        first_distinct_level_rows,
    )

    null_space = _sz_penalty_null_space(design)
    if not claims.boundaries:
        lines = null_space.shape[1]
        short = first_distinct_level_rows(design, claims.held[0], lines)[0] < lines
        return short & (np.count_nonzero(~short) > 1), None
    least = max(null_space.shape[1], 2 if claims.on_mean else 3)
    short, numbers = np.zeros(design.n_levels, dtype=bool), []
    for held in claims.held:
        places = first_distinct_level_rows(design, held, max(least, 3))[0]
        number = np.bincount(design.codes, weights=held, minlength=design.n_levels)
        numbers.append(number)
        few = number <= TEN_CLAIMS * (1.0 + 1e-9)
        short |= (places < least) | (few & ((places == 2) | (not claims.on_mean)))
    if len(claims.held) > 1:
        own, other = claims.held
        with np.errstate(invalid="ignore"):
            y = own / (own + other)
        parted = separated_factor_smooth_spans(design, null_space, weights, y, claims.boundaries)
        short[list(parted)] = True
    return short, np.asarray(numbers, dtype=np.float64)


def disclose_levels_without_curves(
    terms: Iterable[tuple[str, Any]], mode: str, *, amounts: bool = False, table: bool = False
) -> None:
    """Emit one fit warning for ``sz`` terms whose levels dropped their own curves.

    Lists up to ten levels by total weight across ``terms``, noting expected counts for
    all-zero levels exceeding ``TEN_CLAIMS`` and counting curved levels with at most
    ``TEN_CLAIMS`` responses (referencing ``factor_smooth(name).table`` when ``table`` is
    True). Suppressed under ``mode="ignore"`` except for unbounded responses (``amounts``).
    """
    terms = [(name, spec) for name, spec in terms if getattr(spec, "_curveless", ())]
    if not terms or (mode == "ignore" and not amounts):
        return
    lines, missing, listed, shown = [], "", "", max(10 // len(terms), 1)
    for name, spec in terms:
        claims, exposure = spec._level_claims, spec._level_totals[2]
        whole, held = exposure.sum(), sorted(spec._curveless, key=lambda code: -exposure[code])
        labels = [repr(spec._levels[code]) for code in held[:shown]]
        for at, code in enumerate(held[:shown]):
            due = exposure[code] * claims.sum() / max(whole - exposure[code], 1e-300)
            if claims[code] == 0.0 and due > TEN_CLAIMS and not amounts:
                labels[at] += f" (every response 0, {due:,.0f} expected)"
                missing = (
                    "Expected totals use the other levels' rate; if a level's non-zero responses "
                    "are missing from the data, drop its rows before fitting. "
                )
        more = f" and {len(held) - shown} more" if len(held) > shown else ""
        if len(held) == len(claims):
            more += "; separate curves require at least two qualifying levels, so none kept a curve"
        line = (
            f"{name!r}: {len(held)} of {len(claims)} levels of {spec.group!r}, "
            f"{exposure[held].sum() / whole:.1%} of total weight ({', '.join(labels)}{more})"
        )
        few = np.delete(spec._level_totals[3], held) <= TEN_CLAIMS
        if few.any():
            line += (
                f"; {few.sum()} of the other {len(few)} kept a curve on a count of 10 or fewer "
                f"({np.delete(exposure, held)[few].sum() / whole:.1%} of total weight)"
            )
            listed = (
                "See factor_smooth(name).table (column 'claims') for each level's count. "
                if table
                else ""
            )
        lines.append(line)
    if amounts:
        warn_caller(
            "FactorSmooth levels with uncensored observations at too few distinct values for a "
            "curve of their own (fewer than m, 2 by default): "
            f"{'; '.join(lines)}. Each follows the population curve with its own level: "
            "unpenalised on the mean, or shrunk towards the population curve with a fixed weight "
            "of 10 on other parameters and when every observation is censored."
        )
        return
    warn_caller(
        "FactorSmooth levels with too few non-zero responses for a curve of their own (binary: "
        "too few 0s or 1s; class models: too few observations of the class or of the reference; "
        "zero part: too few zeros or non-zero responses; "
        "Tweedie: each positive-response row counts as 1): "
        f"{'; '.join(lines)}. Each follows the population curve with its own level shrunk "
        f"towards it (prior weight equivalent to 10 counts). {missing}{listed}Pass select=True "
        "on the FactorSmooth to shrink every level's curve towards the population curve, or use "
        "RandomEffect() for levels without curves; compare by cross-validation, not AIC. Pass "
        "separation='ignore' to silence this warning.",
        SeparationWarning,
    )


def _level_codes(
    x: NDArray, spec: Any, *, context: str, codes: NDArray | None = None
) -> tuple[NDArray, list[Any]]:
    """Row codes against a built Categorical spec's full level universe.

    Applies the same raw -> collapsed -> fitted-domain label contract the
    interaction builder uses, then maps rows an ``unseen="base"`` policy
    routes to the base level onto the base index so their exposure and
    response anchor the cell they actually train in.

    ``codes``, when given, are the codes the term's own build already made
    for these rows (``Categorical._build_with_codes``): the same labels
    against the same universe, so coding the column again would only repeat
    them.
    """
    levels = list(spec._levels)
    if codes is not None:
        source, codes = codes, row_array(len(codes), dtype=np.intp)
        codes[:] = source
    else:
        from superglm.features.categorical import _codes_against
        from superglm.features.interaction import _categorical_build_labels

        labels = _categorical_build_labels(x, spec, context=context)
        codes = _codes_against(labels, levels)
    if getattr(spec, "unseen", "error") == "base" and (codes < 0).any():
        base_index = levels.index(spec._base_level)
        codes = np.where(codes < 0, base_index, codes)
    return codes, levels


#: The response on each boundary a curve rises to: a right-censored one is read as infinite
#: (``distributional.separation.curve_scan``).
UPPER_BOUNDARIES = {"one": 1.0, "right-censored": np.inf}
#: Predictors driven upward by all-zero responses (every other affected predictor moves downward).
RISE_ON_ZEROS = ("dispersion", "zero", "extra_zero", "zero_level")


def rises_on_zeros(name: str, link: str, ends: Collection[str]) -> bool:
    """Return whether all-zero responses push predictor ``name`` upwards on ``link``.

    ``ZeroCloglogLink`` (``"zero_cloglog"``) falls as ``P(0)`` rises, and a multinomial class
    (log link with ``"one"`` in ``ends``) moves downwards on zeros whatever its label.
    """
    return name in RISE_ON_ZEROS and link != "zero_cloglog" and (link != "log" or "one" not in ends)


def _separated_flags(
    codes: NDArray,
    n_cells: int,
    y: NDArray,
    sample_weight: NDArray,
    boundary: str,
) -> tuple[NDArray, int]:
    """Per-cell separation flags and the occupied-cell count.

    A cell separates when it has positive effective exposure and no
    positive-weight row off the boundary.  Zero-weight rows contribute no
    likelihood, so they neither occupy nor anchor a cell.
    """
    limit = None if boundary == "zero" else UPPER_BOUNDARIES[boundary]
    occupied, anchored = np.zeros((2, n_cells), dtype=bool)
    for rows in row_blocks(len(codes)):
        cell, valid = codes[rows], (codes[rows] >= 0) & (sample_weight[rows] > 0)
        off_boundary = (y[rows] > 0) if limit is None else (y[rows] < limit)
        occupied[cell[valid]] = True
        anchored[cell[valid & off_boundary]] = True
    return occupied & ~anchored, int(np.count_nonzero(occupied))


def _flagged_rows(codes: NDArray, flags: NDArray, sample_weight: NDArray) -> tuple[NDArray, ...]:
    """Each flagged cell's positive-weight rows, in cell order, in one pass over the rows."""
    hit = np.flatnonzero((codes >= 0) & (sample_weight > 0))
    hit = hit[flags[codes[hit]]]
    hit = hit[np.argsort(codes[hit], kind="stable")]
    cells = np.flatnonzero(flags)
    sorted_codes = codes[hit]
    starts = np.searchsorted(sorted_codes, cells, side="left")
    ends = np.searchsorted(sorted_codes, cells, side="right")
    return tuple(hit[start:end] for start, end in zip(starts, ends, strict=True))


def scan_categorical_term(
    name: str,
    spec: Any,
    x: NDArray,
    y: NDArray,
    sample_weight: NDArray,
    boundaries: tuple[str, ...],
    build_codes: NDArray | None = None,
    *,
    bounded: Collection | Callable = (),
) -> list[SeparatedTerm]:
    """Scan one main-effect Categorical term for separated levels.

    A level with its own indicator separates along that coordinate. The base
    level needs an intercept that can walk against every non-base indicator.
    ``bounded`` names the levels kept finite by another mechanism, or is a callable returning
    those levels given the set whose responses all sit on a boundary, and the boundary.
    ``build_codes`` are the term's build codes, when the caller holds them;
    the scan reads them instead of coding the column again.
    """
    from superglm.features.missing import reads_average

    codes, levels = _level_codes(x, spec, context=name, codes=build_codes)
    if reads_average(spec):  # Averaged ``(missing)`` has no fitted column to separate.
        codes = np.where(codes == len(levels) - 1, -1, codes)
    return scan_levels(name, levels, codes, y, sample_weight, boundaries, bounded=bounded)


def scan_levels(
    name: str,
    levels: list,
    codes: NDArray,
    y: NDArray,
    sample_weight: NDArray,
    boundaries: tuple[str, ...],
    *,
    bounded: Collection | Callable = (),
    kind: str = "levels",
) -> list[SeparatedTerm]:
    """Return one ``SeparatedTerm`` per boundary for the separated entries of ``levels``.

    ``codes`` maps each row to its index in ``levels``, or ``-1`` if the row
    belongs to none of them.
    """
    findings: list[SeparatedTerm] = []
    for boundary in boundaries:
        flags, n_occupied = _separated_flags(codes, len(levels), y, sample_weight, boundary)
        at = np.flatnonzero(flags)
        gone = {levels[i] for i in at} if at.size else set()
        stopped = bounded if isinstance(bounded, Collection) else bounded(gone, boundary)
        flags[[i for i in at if levels[i] in stopped]] = False
        if flags.any():
            findings.append(
                SeparatedTerm(
                    term=name,
                    kind=kind,
                    boundary=boundary,
                    labels=[levels[i] for i in np.flatnonzero(flags)],
                    n_occupied=n_occupied,
                    rows=_flagged_rows(codes, flags, sample_weight),
                )
            )
    return findings


def _pinning_edges(n1: int, n2: int, bounded: tuple[bool, bool, bool]) -> tuple[NDArray, NDArray]:
    """Bidirectional edges enforcing ``pin_a`` (0 <-> 1..n1) and ``pin_b`` (offset <-> n1+1..offset-1)."""
    pin_a, pin_b, _ = bounded
    offset = 1 + n1 + n2
    pairs = []
    if pin_a and n1:
        r = np.arange(1, n1 + 1, dtype=np.intp)
        z = np.zeros(n1, dtype=np.intp)
        pairs.extend([(z, r), (r, z)])
    if pin_b and n2:
        c = np.arange(n1 + 1, offset, dtype=np.intp)
        o = np.full(n2, offset, dtype=np.intp)
        pairs.extend([(o, c), (c, o)])
    if not pairs:
        empty = np.zeros(0, dtype=np.intp)
        return empty, empty
    return np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])


def _crossed_boundary_flags(
    cell_codes: NDArray,
    levels1: Sequence,
    levels2: Sequence,
    spec1: Any,
    spec2: Any,
    y: NDArray,
    sample_weight: NDArray,
    boundaries: tuple[str, ...],
    cross_spec: Any = None,
    bounded: tuple[bool, bool, bool] = (False, False, False),
) -> tuple[NDArray, dict[str, NDArray]]:
    """Occupied mask and per-boundary separated-cell masks on the pinned recession graph.

    Vertices ``0`` (base row), ``1..n1`` (non-base rows), ``n1+1..n1+n2`` (non-base cols),
    and ``offset = 1 + n1 + n2`` (base col). Each occupied cell without an unpinned cross
    column adds ``r <-> k`` when healthy, ``r -> k`` when all-0, or ``k -> r`` when all-1;
    ``bounded = (pin_a, pin_b, pin_c)`` adds pinning edges and ignores cross columns under
    ``pin_c``. A boundary cell separates iff it has an unpinned cross column or its
    endpoints lie in distinct strongly connected components. Averaged blank-row cells are
    never flagged, and any that a recession direction moves are excluded from ``occ_mask``.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from superglm.features.missing import averaged_cells, main_rows

    n_l2 = len(levels2)
    n_grid = len(levels1) * n_l2
    weighted = (cell_codes >= 0) & (sample_weight > 0)
    occ_mask = np.bincount(cell_codes[weighted], minlength=n_grid) > 0
    raw = {b: _separated_flags(cell_codes, n_grid, y, sample_weight, b)[0] for b in boundaries}
    if not any(f.any() for f in raw.values()):
        return occ_mask, raw

    occ_idx = np.flatnonzero(occ_mask)
    n1, n2 = len(spec1._non_base), len(spec2._non_base)
    offset = 1 + n1 + n2
    at1 = {level: 1 + j for j, level in enumerate(spec1._non_base)}
    at2 = {level: 1 + n1 + j for j, level in enumerate(spec2._non_base)}
    node_row = np.array([at1.get(lev, 0) for lev in levels1], dtype=np.intp)[occ_idx // n_l2]
    node_col = np.array([at2.get(lev, offset) for lev in levels2], dtype=np.intp)[occ_idx % n_l2]
    if cross_spec is None:
        has_cross = (node_row != 0) & (node_col != offset)
    else:
        idx1 = {lev: i for i, lev in enumerate(levels1)}
        idx2 = {lev: j for j, lev in enumerate(levels2)}
        emitted_grid = np.zeros(n_grid, dtype=bool)
        grid = cross_spec._all_pairs or cross_spec._pairs
        emitted = (
            np.arange(len(grid)) if cross_spec._grid_to_col is None else cross_spec._grid_to_col
        )
        for (a, b), g in zip(grid, emitted, strict=True):
            if g >= 0 and a in idx1 and b in idx2:
                emitted_grid[idx1[a] * n_l2 + idx2[b]] = True
        has_cross = emitted_grid[occ_idx]

    zero = raw["zero"][occ_idx] if "zero" in raw else np.zeros(len(occ_idx), dtype=bool)
    one = raw["one"][occ_idx] if "one" in raw else np.zeros(len(occ_idx), dtype=bool)
    no_cross = np.ones(len(occ_idx), dtype=bool) if bounded[2] else ~has_cross
    averaged = averaged_cells(spec1, spec2, (len(levels1), n_l2)).ravel()[occ_idx]
    edge, no_cross = no_cross, no_cross & ~averaged
    healthy = no_cross & ~zero & ~one
    lower = no_cross & zero
    upper = no_cross & one
    pin_r, pin_c = _pinning_edges(n1, n2, bounded)
    rows = np.concatenate(
        [pin_r, node_row[healthy], node_col[healthy], node_row[lower], node_col[upper]]
    )
    cols = np.concatenate(
        [pin_c, node_col[healthy], node_row[healthy], node_col[lower], node_row[upper]]
    )
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(offset + 1, offset + 1))
    _, scc = connected_components(graph, directed=True, connection="strong")
    moved = ~edge | (scc[node_row] != scc[node_col])
    # Averaged blank rows carry parent-level shares with no cross column, so they
    # add no graph edge; re-check remaining uncrossed boundary cells on design rows.
    if averaged.any() and (moved & no_cross & (zero | one)).any():
        cells = occ_idx[edge]
        rows = main_rows((spec1, levels1, cells // n_l2), (spec2, levels2, cells % n_l2))
        free = np.repeat([True, not bounded[0], not bounded[1]], [1, n1, n2])
        ends = zero[edge], one[edge], ~(zero | one)[edge]
        found = separated_curve_support(rows, np.eye(len(free))[:, free], *ends)
        moved[edge] = False if found is None else found[0]
        occ_mask[occ_idx[averaged & moved]] = False
    can_sep = np.zeros(n_grid, dtype=bool)
    can_sep[occ_idx] = moved & ~averaged
    return occ_mask, {b: f & can_sep for b, f in raw.items()}


def scan_interaction_term(
    name: str,
    spec1: Any,
    spec2: Any,
    x1: NDArray,
    x2: NDArray,
    p1: str,
    p2: str,
    y: NDArray,
    sample_weight: NDArray,
    boundaries: tuple[str, ...],
    cross_spec: Any = None,
    bounded: tuple[bool, bool, bool] = (False, False, False),
) -> list[SeparatedTerm]:
    """Scan one CategoricalInteraction term for separated crossed cells."""
    from superglm.features.missing import averaged_cells

    codes1, levels1 = _level_codes(x1, spec1, context=p1)
    codes2, levels2 = _level_codes(x2, spec2, context=p2)
    n2 = len(levels2)
    on_grid = (codes1 >= 0) & (codes2 >= 0)
    cell_codes = np.where(on_grid, codes1 * n2 + codes2, -1)
    occ_mask, by_boundary = _crossed_boundary_flags(
        cell_codes,
        levels1,
        levels2,
        spec1,
        spec2,
        y,
        sample_weight,
        boundaries,
        cross_spec,
        bounded,
    )
    occupied = tuple((levels1[i // n2], levels2[i % n2]) for i in np.flatnonzero(occ_mask))
    averaged = averaged_cells(spec1, spec2, (len(levels1), n2)).ravel()
    n_occupied = int(np.count_nonzero(occ_mask & ~averaged))
    findings: list[SeparatedTerm] = []
    for boundary in boundaries:
        flags = by_boundary[boundary]
        if flags.any():
            labels = [(levels1[i // n2], levels2[i % n2]) for i in np.flatnonzero(flags)]
            findings.append(
                SeparatedTerm(
                    term=name,
                    kind="cells",
                    boundary=boundary,
                    labels=labels,
                    n_occupied=n_occupied,
                    rows=_flagged_rows(cell_codes, flags, sample_weight),
                    occupied=occupied,
                )
            )
    return findings


_MAX_LISTED_LABELS = 15


def _format_labels(labels: list[Any]) -> str:
    shown = labels[:_MAX_LISTED_LABELS]
    parts = [
        f"({item[0]!r} x {item[1]!r})" if isinstance(item, tuple) else repr(item) for item in shown
    ]
    text = ", ".join(parts)
    if len(labels) > _MAX_LISTED_LABELS:
        text += f", ... and {len(labels) - _MAX_LISTED_LABELS} more"
    return text


#: Plural unit label for each ``SeparatedTerm.kind`` in build-time messages.
UNITS = {
    "levels": "occupied levels",
    "cells": "occupied cells",
    "specials": "occupied special levels",
    "values": "occupied values",
    "ranges": "occupied ranges",
    "sets": "occupied sets",
    "slopes": "occupied levels",
}

#: Singular noun for each kind in the fit warning; ``_counted`` appends ``"s"`` for plurals.
NOUNS = {
    "levels": "categorical level",
    "ordered": "ordered level",
    "specials": "special level",
    "values": "numeric value",
    "ranges": "range",
    "cells": "crossed cell",
    "sets": "set",
    "slopes": "per-level slope",
}

#: Separation kinds that ``separation="error"`` refuses.
REFUSED = frozenset({"levels", "cells", "specials", "values", "ranges"})

#: Plain-English remedies per separation kind (fit-time caps are in ``CAPS``).
REMEDIES = {
    "levels": "group it with a similar level ({group})",
    "ordered": "group it with a similar level ({group})",
    "specials": "fit the term as a RandomEffect",
    "values": "drop the column",
    "ranges": "remove the break beside it, lower the degree, or drop the column",
    "cells": "group one of its levels with a similar one, or drop the interaction",
    "sets": "drop one of the terms that carry it",
    "slopes": "group the level with a similar one, or drop the interaction",
}
CAPS = {
    "levels": ", or bound it with Constraint.fit.cap(...).with_interactions against a base "
    "with responses off the boundary",
    "values": ", or enter it as a Categorical with Constraint.fit.cap",
    "cells": ", or bound one of its two terms with Constraint.fit.cap(...).with_interactions",
}


_AS_RANDOM = ", or fit the term as a RandomEffect"


def remedy_kind(kind: str, spec: Any) -> str:
    """Map ``kind`` on ``spec`` to its ``REMEDIES`` key; ordered levels take no relativity cap."""
    ordered = kind == "levels" and getattr(spec, "_term_kind", None) == "ordered"
    return "ordered" if ordered else kind


def remedies(
    kinds, example: str | None = None, *, caps: bool = False, uncrossed: bool = False
) -> str:
    """Return the action sentence naming remedies for each separation kind in ``kinds``.

    ``example`` supplies a concrete ``collapse_levels`` call for a categorical level,
    ``caps`` adds fit-time caps (in ``SuperGLM``), and
    ``uncrossed`` adds ``RandomEffect`` when no interaction uses the separated factor.
    """
    ways = [
        f"{NOUNS[kind]}: {REMEDIES[kind].format(group=example or 'collapse_levels')}"
        + (CAPS.get(kind, "") if caps else "")
        + (_AS_RANDOM if uncrossed and kind in ("levels", "ordered") else "")
        for kind in dict.fromkeys(kinds)
    ]
    return f"To get an estimate — {'; '.join(ways)}."


def format_separation_message(findings: list[SeparatedTerm]) -> str:
    """Format the separation refusal naming each affected term and its remedies."""
    n_total = sum(len(f.labels) for f in findings)
    lines = [
        f"Separation detected: {n_total} level(s), value(s) or cell(s) have rows whose "
        "responses all sit on a boundary, so their maximum-likelihood effects are infinite. "
        "The solver drifts until the objective stagnates and the affected fitted values "
        "collapse to the boundary instead of converging."
    ]
    for f in findings:
        response = BOUNDARY_WORDS[f.boundary]
        lines.append(
            f"  {f.term!r}: {len(f.labels)} of {f.n_occupied} {UNITS[f.kind]} have rows with "
            f"{response}: {_format_labels(f.labels)}"
        )
    lines.append(remedies([f.kind for f in findings]))
    lines.append(_FIT_ANYWAY)
    return "\n".join(lines)


# ── A SuperGLM fit's one disclosure of its separated levels and cells ───────


@dataclass(frozen=True)
class SeparatedLevels:
    """What one design build found separated, with the rows the disclosure counts.

    ``specs`` holds every term of the build by name, main effects and
    interactions, and ``frame`` the build's training frame, which the disclosure
    scores. Under a log ``link``, ``exp(offset)`` is row exposure; ``link`` is ``None`` in ``SuperLSS``. Totals weight
    each row by its ``sample_weight``, whatever its semantics; exposure counts each
    row once.
    """

    findings: list[SeparatedTerm]
    specs: dict[str, Any]
    sample_weight: NDArray
    offset: NDArray | None
    link: Any
    frame: Any


@dataclass(frozen=True)
class SeparatedLine:
    """What the disclosure says about one separated level or crossed cell."""

    term: str
    kind: str  # ``SeparatedTerm.kind`` key from ``UNITS``
    label: Any  # a level, or a cell's (level1, level2)
    boundary: str  # "zero" or "one"
    rows: int
    # The rows' weight total when their weights are not all one, and their exposure
    # (exp(offset) summed, each row once) under a log link with an offset.
    weight: float | None
    exposure: float | None
    base: Any  # the base level, the base cell, or the value of a number that has the claims
    # Read from a published fit: the response total the rows expect at the base's
    # rate, when the base is priced (not for the base itself, nor a separated base,
    # nor when the move reaches an unoccupied crossed cell), and the fitted response
    # total over the same rows, both weighted by ``sample_weight``; and a level's
    # fitted factor against its base on a log link when no crossed term involves it.
    expected: float | None = None
    fitted: float | None = None
    factor: float | None = None

    @property
    def is_base(self) -> bool:
        return bool(self.label == self.base)


def level_lines(found: SeparatedLevels) -> list[SeparatedLine]:
    """One line per separated label of ``found``, with what its build counted."""
    lines = []
    for finding in found.findings:
        spec: Any = found.specs.get(finding.term)
        base: Any = None  # Specials, per-level slopes and joint sets have no base value.
        if finding.kind == "cells":
            base = (spec._base1, spec._base2)
        elif finding.kind == "levels":  # None for an unshrunk RandomEffect (no base).
            base = spec._base_level
        elif finding.kind == "values":  # Single value with off-boundary responses, if any.
            ends = spec._centred_values([-np.inf, np.inf])
            base = next((float(end) for end in ends if np.isfinite(end)), None)
        for label, rows in zip(finding.labels, finding.rows, strict=True):
            weights = found.sample_weight[rows]
            # a total past float64's range is stated so (``_total``), never raised
            with np.errstate(over="ignore"):
                weight = None if np.all(weights == 1.0) else float(np.sum(weights))
                exposure = (
                    float(np.sum(np.exp(found.offset[rows])))
                    if found.offset is not None and is_multiplicative(found.link)
                    else None
                )
            lines.append(
                SeparatedLine(
                    term=finding.term,
                    kind=finding.kind,
                    label=label,
                    boundary=finding.boundary,
                    rows=len(rows),
                    weight=weight,
                    exposure=exposure,
                    base=base,
                )
            )
    return lines


def held_lines(
    held: Sequence[SeparatedLevels],
) -> list[tuple[SeparatedLine, SeparatedLevels, NDArray]]:
    """Each label the builds found, once: as the latest build counted it, that build, its rows."""
    latest: dict[tuple, tuple[SeparatedLine, SeparatedLevels, NDArray]] = {}
    for found in held:
        rows = (part for finding in found.findings for part in finding.rows)
        for line, part in zip(level_lines(found), rows, strict=True):
            latest[(line.term, line.kind, line.label)] = (line, found, part)
    return list(latest.values())


def grouping_example(term: str, spec: Any, separated: Sequence[Any]) -> str | None:
    """A call that groups ``term``'s first separated level with its nearest estimated level.

    Nearest in the term's level order, which is the data's order for an ordered
    factor, among the levels with weight in the fit: a declared level the data
    never hold (``_pinned_levels``) is not one ``collapse_levels`` can group.
    ``None`` when the term already has a grouping (its levels are groups then)
    or no level is estimated.
    """
    if getattr(spec, "_grouping", None) is not None:
        return None
    levels = list(getattr(spec, "_levels", None) or spec._smooth_levels)
    unpriced = {*separated, *(getattr(spec, "_pinned_levels", ()) or ())}
    priced = [i for i, level in enumerate(levels) if level not in unpriced]
    for label in separated:
        if label not in levels or not priced:
            continue
        here = levels.index(label)
        near = min(priced, key=lambda i: (abs(i - here), i))
        members = [str(levels[i]) for i in sorted((here, near))]
        axis = ""
        if spec._term_kind == "ordered":
            axis = "order=[...], " if spec._spaced_by_order else "values={...}, "
        return (
            f"{type(spec).__name__}({axis}grouping=collapse_levels(X[{term!r}], "
            f"groups={{{'+'.join(members)!r}: {members!r}}}))"
        )
    return None


def lines_example(
    lines: Sequence[SeparatedLine], specs: dict[str, Any], *, parameter_effects: bool
) -> str | None:
    """Return ``grouping_example`` for the first term of ``lines`` that has one.

    When ``parameter_effects`` is true, term names have the form
    ``parameter:column`` and the suggested call reads ``column``.
    """
    for line in lines:
        if line.kind == "levels" and line.term in specs:
            held = [other.label for other in lines if other.term == line.term]
            column = line.term.partition(":")[2] if parameter_effects else line.term
            example = grouping_example(column, specs[line.term], held)
            if example is not None:
                return example
    return None


def _counted(n: int, noun: str) -> str:
    return "" if n == 0 else f"{n} {noun}" + ("" if n == 1 else "s")


def _total(value: float, digits: str) -> str:
    """A stated total, or "beyond float64" for one float64 cannot hold."""
    return format(value, digits) if np.isfinite(value) else "beyond float64"


def _line_text(line: SeparatedLine, *, parameter_effects: bool = False) -> str:
    if line.kind == "cells":
        name = f"{line.term!r} cell {line.label[0]!r} x {line.label[1]!r}"
        base = f"base cell {line.base[0]!r} x {line.base[1]!r}"
    elif line.kind == "sets":
        name, base = f"{line.label}", ""
    elif line.kind == "ranges":
        name, base = f"{line.term!r} {line.label}", ""
    elif line.kind == "values":
        name = f"{line.term!r} value {line.label}"
        base = "" if line.base is None else f"value {line.base:.12g}"
    else:
        name, base = f"{line.term!r} level {line.label!r}", f"base level {line.base!r}"
    counted = _counted(line.rows, "row")
    if line.weight is not None:
        counted += f", weight {_total(line.weight, '.4g')}"
    if line.exposure is not None:
        counted += f", exposure {_total(line.exposure, '.4g')}"
    text = f"  {name}: {counted}, {BOUNDARY_WORDS[line.boundary]}"
    if line.is_base:
        effects = "effects" if parameter_effects else "relativities"
        choose, others = (
            ("a healthy base", "levels")
            if line.kind == "levels"
            else ("healthy bases for its two factors", "cells")
        )
        return (
            f"{text}; it is the {base}, which the term's other {effects} are measured "
            f'against. Choose {choose} (such as the default base="most_exposed" when it has '
            f"responses off the boundary) to get the other {others}' standard errors"
        )
    if line.fitted is None:
        return text
    totals = [f"fitted {_total(line.fitted, '.3g')} in total"]
    if line.expected is not None:
        totals.insert(0, f"{_total(line.expected, '.3g')} expected in total at the rate of {base}")
    weighted = "weighted by sample_weight, " if line.weight is not None else ""
    factor = "" if line.factor is None else f"; fitted factor {_total(line.factor, '.3g')}"
    return f"{text}; {weighted}{', '.join(totals)}{factor}"


def _rank(line: SeparatedLine) -> tuple[float, float]:
    """Most expected first, then most exposed: the order a term's lines are listed in."""
    size = next(
        (value for value in (line.exposure, line.weight) if value is not None), float(line.rows)
    )
    expected = 0.0 if line.expected is None or np.isnan(line.expected) else line.expected
    return (-expected, -size)


def format_separated_levels(
    lines: Sequence[SeparatedLine],
    found: SeparatedLevels,
    *,
    mode: str = "warn",
    family: Any = None,
    parameter_effects: bool = False,
) -> str:
    """Format the separation disclosure listing each affected item and its remedies.

    ``found`` is the latest build that reported the findings; ``family`` is the published
    fit's distribution when ``lines`` carry fitted totals, or ``None`` for a refusal
    (``mode="error"``) or a standalone build. Every line is listed because each marks a
    fitted value that is not an estimate.
    """
    count = Counter(line.kind for line in lines)
    kinds = [kind for kind in NOUNS if count[kind]]
    what = " and ".join(_counted(count[kind], NOUNS[kind]) for kind in kinds)
    one = len(lines) == 1
    boundaries = {line.boundary for line in lines}
    words = {"zero": "all 0", "one": "all 1", "above": "never 0"}
    every = ", or ".join(words[end] for end in words if end in boundaries)
    opening = (
        f"{what} {'has' if one else 'have'} rows whose responses are {every}, so the data give "
        f"{'its' if one else 'their'} effect no finite estimate."
    )
    if parameter_effects:
        opening += " Each affected effect is where the fit stopped."
        if count["levels"]:  # Only Categorical levels are flagged in inference.
            opening += (
                " Inference flags the separated levels and limits their terms' joint tests "
                "to the identified contrasts."
            )
    elif family is not None:
        opening += (
            f" The fitted value for {'it' if one else 'each'} is where the fit stopped, not an "
            "estimate, and predict, summary() and the rating tables carry it; summary() leaves "
            "its standard error and p-value blank."
        )
    else:
        opening += f" A fit leaves {'it' if one else 'each'} where it stops, not at an estimate."
    body = []
    by_term: dict[str, list[SeparatedLine]] = {}
    for line in lines:
        by_term.setdefault(line.term, []).append(line)
    for term_lines in by_term.values():
        body.extend(
            _line_text(line, parameter_effects=parameter_effects)
            for line in sorted(term_lines, key=_rank)
        )
    claims = [line for line in lines if line.expected is not None and line.boundary == "zero"]
    if claims and scale_is_known(family):  # Count or binary total, not a continuous scale.
        body.append(
            "A small expected total (about 3 or fewer) can happen by chance; a large one "
            "suggests responses for these rows are missing or unjoined, so leave them out "
            "until the data are complete."
        )
    crossed = tuple(p for spec in found.specs.values() for p in getattr(spec, "parent_names", ()))
    ways = {remedy_kind(line.kind, found.specs.get(line.term)) for line in lines}
    todo = remedies(
        [kind for kind in NOUNS if kind in ways],
        lines_example(lines, found.specs, parameter_effects=parameter_effects),
        caps=found.link is not None,
        uncrossed=not any(line.term.endswith(crossed) for line in lines if line.kind == "levels"),
    )
    if mode == "error":
        return "\n".join([opening, *body, todo, _FIT_ANYWAY])
    if not parameter_effects:
        todo += " Or leave these rows in the fit: other rows' predictions do not depend on them."
    if REFUSED.intersection(kinds):
        todo += " separation='error' refuses such fits."
    return "\n".join([opening, *body, todo, SILENCED])


def runtime_finding(
    design: Any,
    groups: list,
    beta: NDArray,
    *,
    family: Any,
    ratio: float,
    n_iter: int,
    exhausted_stagnant: bool,
    eta: NDArray,
    eta_unclipped: NDArray,
    weights: NDArray,
) -> RuntimeFinding | None:
    """The runtime backstop's finding on one coefficient state, or ``None``.

    Under an extreme working-weight range (``ratio``), two terminal signatures
    mark a coefficient walking toward +/-infinity: the linear predictor pinned
    at the link's guard on rows that carry weight, and an exhausted budget at a
    stagnant deviance (``exhausted_stagnant``).  The guard is read as it
    stands, offset included, so a row its offset alone holds there counts too.
    """
    if not ratio > EXTREME_WEIGHT_RATIO:
        return None
    pinned = bool(np.any((eta != eta_unclipped) & (weights > 0)))
    if not (pinned or exhausted_stagnant):
        return None
    drifting = drifting_groups(design, groups, beta, eta, eta_unclipped, weights)
    message = format_runtime_message(
        ratio, n_iter, drifting, pinned, unbounded_response=isinstance(family, Gaussian)
    )
    return RuntimeFinding(message, tuple(drifting))


def drifting_groups(
    design: Any,
    groups: list,
    beta: NDArray,
    eta: NDArray,
    eta_unclipped: NDArray,
    weights: NDArray,
) -> list[str]:
    """The groups that carry the linear predictor to where the walk stopped.

    The rows are those pinned at the link's guard; with none pinned, the rows whose predictor
    lies farthest from the bulk (at least half as far as the farthest). A group is scored by
    how far its own contribution moves those rows from where it puts the bulk (its median over
    rows whose weight did not stop). Coefficient size is not comparable across groups (each is
    in its own reparametrised scale) and the raw contribution includes a constant the intercept
    cancels. Groups reaching at least half the farthest are named, at most five.
    """
    live = weights > 0
    rows = np.flatnonzero((eta != eta_unclipped) & live)
    if not rows.size and np.any(live):
        spread = np.abs(eta_unclipped - np.median(eta_unclipped[live]))
        spread[~live] = 0.0
        top = float(np.max(spread))
        rows = np.flatnonzero(spread >= 0.5 * top) if top > 0.0 else rows
    if not rows.size:
        return []
    rest = live.copy()
    rest[rows] = False
    bulk = rest if rest.any() else live
    reach = []
    for group, matrix in zip(groups, design.group_matrices, strict=True):
        coefficients = beta[group.sl]
        if not coefficients.size or group.scop_reparameterization is not None:
            continue
        contribution = np.asarray(matrix.matvec(coefficients), dtype=np.float64)
        moved = contribution[rows] - np.median(contribution[bulk])
        reach.append((float(np.max(np.abs(moved))), group.name))
    farthest = max((value for value, _ in reach), default=0.0)
    if farthest <= 0.0:
        # No group moves the stopped rows from the rest: none is named.
        return []
    ranked = sorted(reach, key=lambda item: -item[0])
    return [name for value, name in ranked if value >= 0.5 * farthest][:5]


@dataclass(frozen=True)
class RuntimeFinding:
    """The runtime backstop's statement, and the groups it names, farthest first.

    A solve records both on the state it returns (``PIRLSResult.separation_message``
    and ``separation_groups``).
    """

    message: str
    groups: tuple[str, ...]


def restates_separated_level(groups: Sequence[str], separated: set[str]) -> bool:
    """Whether a runtime finding is the walk of levels or cells the fit already discloses.

    True when every group the finding names (``RuntimeFinding.groups``) is a term in
    ``separated``, the terms a recorded separated level or cell belongs to.
    """
    return bool(groups) and set(groups) <= separated


def format_runtime_message(
    w_ratio: float,
    n_iter: int,
    drifting_groups: list[str],
    pinned: bool,
    *,
    unbounded_response: bool = False,
) -> str:
    """Terminal-state message for the in-solver backstop."""
    where = ""
    if drifting_groups:
        where = f" (the rows it reached are carried there by group(s): {drifting_groups})"
    if unbounded_response:
        stop = (
            "the linear predictor reached the link's overflow guard"
            if pinned
            else "the fit reached its iteration limit with little change in deviance"
        )
        return (
            f"After {n_iter} iterations, {stop}{where} because a few responses dominate the "
            f"fit (working-weight ratio {w_ratio:.1e}). If appropriate for the response, "
            "try a family whose variance grows with the mean, such as Gamma or Tweedie, "
            "or try capping the response before fitting."
        )
    if pinned:
        how = (
            f"IRLS stopped after {n_iter} iterations with the linear predictor pinned "
            f"at the link's overflow guard on rows that carry weight and an extreme "
            f"working-weight range (ratio {w_ratio:.1e}): the walk was stopped by "
            f"the guard, not by the likelihood."
        )
    else:
        how = (
            f"IRLS exhausted its iteration budget ({n_iter} iterations) with a "
            f"stagnant deviance and an extreme working-weight range "
            f"(ratio {w_ratio:.1e})."
        )
    return (
        f"{how} This is the signature of separation -- one or more coefficients "
        f"are drifting to +/-infinity and the affected fitted values have collapsed "
        f"to the response boundary{where}. The returned coefficients are not "
        "maximum-likelihood estimates and the collapsed cells' predictions are "
        "unusable, even though rank and aggregate metrics will look healthy. The "
        "build-time check (separation='warn', the default) names separated "
        "categorical cells, and holds spline-by-factor curves over separated "
        "ranges, before fitting; separation this check reports at runtime "
        "involves structure that check cannot see. Remove it (collapse levels, "
        f"RandomEffect, or a selection penalty on the term). {SILENCED}"
    )


def emit_separation_findings(found: SeparatedLevels, mode: str) -> None:
    """Refuse under ``"error"``; otherwise hold the finding for the fit call's one disclosure.

    Held in the public call's ``disclosure_scope`` and disclosed when it returns,
    with the values of the fit it published; a build outside any such call warns now,
    with what the build counted. A per-level slope finding on its own is never refused.
    """
    kinds = {finding.kind for finding in found.findings}
    if not kinds or mode == "ignore":
        return
    held, refused = _PENDING.get(), mode == "error" and bool(kinds & REFUSED)
    if held is not None and not refused:
        held.append(found)
        return
    lines, mode = level_lines(found), "error" if refused else "warn"
    message = format_separated_levels(lines, found, mode=mode)
    if refused:
        raise SeparationError(message, levels=bool(kinds & {"levels", "cells"}))
    # stacklevel points past the builder into the user's fit call region; the
    # exact frame depth varies by entrypoint, so the message carries the term
    # names rather than relying on the reported line.
    warn_separation(message, stacklevel=3)


def emit_curve_separation(curves: list, mode: str, *, parameter_effects: bool = False) -> None:
    """Warn, or refuse, for spline-by-factor curves held over a separated range."""
    if not curves or mode == "ignore":
        return
    message = format_curve_separation(curves, parameter_effects=parameter_effects)
    if mode == "error" and any(curve.refusable for curve in curves):
        raise SeparationError(message, levels=True)
    warn_separation(message, stacklevel=3)


def validate_separation_mode(mode: str) -> str:
    """Return ``mode`` unchanged when it names a supported separation policy."""

    if mode not in ("warn", "error", "ignore"):
        raise ValueError(f"separation must be 'warn', 'error', or 'ignore', got {mode!r}")
    return mode


def validate_solver_separation_mode(mode: str) -> str:
    """``validate_separation_mode`` for an exported solver, which also takes ``"record"``."""
    if mode not in ("warn", "error", "ignore", "record"):
        raise ValueError(f"separation must be 'warn', 'error', 'ignore', or 'record', got {mode!r}")
    return mode


# ── slopes of numbers without a penalty: alone, together, and by level ─────


#: Sample size per response side for the initial slope scan; if the sample already
#: yields finite estimates for every slope, the full table need not be read.
_FIRST_ROWS = 4096


@dataclass(frozen=True)
class Recession:
    """Directions of recession held together and the training rows they move.

    ``pins`` names one coefficient column per direction; ``at`` holds the indices in
    ``[intercept, beta]`` reached by ``directions`` (shape ``(len(at), k + 1)``).
    ``rows`` are the rows moved, ``leaves`` masks those sitting on the boundary they are
    driven towards, and ``moves`` (shape ``(len(rows), k + 1)``) gives each direction's
    shift; the final column moves every row of ``leaves`` strictly towards its boundary.
    ``terms`` names the terms contributing to each of the ``k`` directions, ``place`` is
    the factor level index (``len(non_base)`` for the base, ``None`` for main-effect
    numbers), and ``read`` holds the scanned row indices.
    """

    pins: NDArray
    at: NDArray
    directions: NDArray
    rows: NDArray
    leaves: NDArray
    moves: NDArray
    terms: Sequence[tuple[str, ...]] = ()
    place: int | None = None
    read: NDArray | None = None


def separated_slopes(
    specs: Mapping[str, Any],
    interaction_specs: Mapping[str, Any],
    groups: Sequence,
    design: Any,
    y: NDArray,
    weights: NDArray,
    boundaries: Collection[str],
    blocked: NDArray,
    pinned: Collection[int] = (),
    *,
    together: bool = False,
    halfway: bool = False,
    rules: Any = None,
) -> list[Recession]:
    """Find directions of recession for unpenalised numeric terms and per-level slopes.

    Reads the design's own blocks and level codes. Rows with ``NaN`` responses or zero
    weights do not anchor any slope. Each term is scanned alone; when ``together`` is
    true (for the REML level hold), ``Polynomial``, ``Piecewise``, numeric interactions
    and joint combinations of terms or slopes on a level are also scanned. ``blocked``
    (length ``1 + p``) marks indices in ``[intercept, beta]`` that no direction may use;
    ``pinned`` lists coefficient columns already held. When ``halfway`` is true, a single
    numeric column that separates the two sides completely places its cut point midway
    between them so every row moves strictly towards its boundary. ``rules`` (``rule_rows``)
    restricts candidate directions so none violates a fit-time rule.
    """
    from scipy.sparse import csr_array

    from superglm.features.categorical import Categorical
    from superglm.features.missing import BLOCK, own_blocks
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.group_matrix import DesignMatrix

    found: list[Recession] = []
    blocks, blocked = own_blocks(groups, design), blocked.copy()
    whole: dict[Any, list] = {}  # A curve's own levels and blank rows move with it.
    for g, matrix in zip(groups, design.group_matrices, strict=True):
        spec = specs.get(g.feature_name)
        # Averaged blank rows couple a level's indicator to the blank average.
        if isinstance(spec, Categorical):
            blocked[1 + g.start : 1 + g.end] |= not hasattr(blocks[g.feature_name], "codes")
        elif is_free_curve(spec) or isinstance(spec, OrderedCategorical):
            whole.setdefault(g.feature_name, []).append(matrix)
            if g.subgroup_type not in ("special", BLOCK) and not is_free_curve(spec):
                blocked[1 + g.start : 1 + g.end] = True  # Its smoothing penalty holds it.
    for name, parts in whole.items():
        blocks[name] = DesignMatrix(parts, design.n, sum(part.shape[1] for part in parts))
    taken = blocked.copy()
    taken[1 + np.array(list(pinned), dtype=np.intp)] = True
    families = _slope_families(specs, interaction_specs, groups, blocks, weights, together)
    for terms, numbers, place, at, rows in families if boundaries else ():
        owner = np.repeat(np.arange(len(terms)), [blocks[name].shape[1] for name in numbers])
        one_by_one = [[i] for i in range(len(terms))]
        for asked in [*one_by_one, *([range(len(terms))] if len(terms) > 1 and together else [])]:
            free = np.isin(owner, asked) & ~blocked[at[:, 1:]].any(axis=0) & ~taken[at[0, 1:]]
            picks = np.flatnonzero(free)
            if len(asked) > 1 and len(np.unique(owner[picks])) < 2:
                continue  # Fewer than two free terms remain for a joint scan.

            def read(at_rows, asked=asked, free=free[np.isin(owner, asked)]):
                parts = [blocks[numbers[i]].row_subset(at_rows).toarray() for i in asked]
                return np.column_stack(parts)[:, free]

            constant = not blocked[at[:, 0]].any()
            reach, own = at[:, np.r_[0, 1 + picks]], np.zeros((0, 1 + picks.size))
            if picks.size and rules is not None and rules.shape[0]:
                sign = np.where(np.arange(reach.size) < reach.shape[1], 1.0, -1.0)
                shift = reach.ravel(), np.tile(np.arange(reach.shape[1]), len(reach))
                own = (rules @ csr_array((sign, shift), (len(blocked), reach.shape[1]))).toarray()
                own = own[own.any(axis=1)]
            free_of = boundaries, constant, halfway, own
            hit = _recession(read, rows, y, *free_of) if picks.size else None
            if hit is None:
                continue
            pins, directions, leaves, moves = hit
            taken[reach[0, 1 + pins]] = True
            values = np.vstack([directions, *[-directions] * (len(reach) - 1)])
            used = values.any(axis=1)
            taking = [owner[picks[slopes != 0.0]] for slopes in directions[1:, :-1].T]
            names = [tuple(terms[i] for i in np.unique(own)) for own in taking]
            found.append(
                Recession(
                    reach[0, 1 + pins] - 1,
                    reach.ravel()[used],
                    values[used],
                    rows[moved := moves.any(axis=1)],
                    leaves[moved],
                    moves[moved],
                    names,
                    place,
                    rows,
                )
            )
    return found


class SeparatedSet(NamedTuple):
    """One direction of recession across multiple factors, recorded on the term owning its pinned column.

    ``labels`` names the driven row sets, ``terms`` lists every term the direction moves,
    and ``places`` maps ``[intercept, beta]`` indices to non-zero entries.
    """

    labels: tuple[str, ...]
    terms: tuple[str, ...]
    places: dict[int, float]


def separated_sets_of(specs: Mapping[str, Any], interaction_specs: Mapping[str, Any]) -> list:
    """Return all ``SeparatedSet`` directions recorded on ``specs`` and ``interaction_specs``."""
    every = (*specs.values(), *interaction_specs.values())
    return [its for spec in every for its in getattr(spec, "_separated_sets_at_fit", ())]


def dense_directions(places: Sequence[Mapping[int, float]], width: int) -> NDArray | None:
    """Assemble sparse index-to-value maps into a dense ``(width, k)`` array, or ``None`` if empty."""
    ways = np.zeros((width, len(places)))
    for column, way in enumerate(places):
        ways[list(way), column] = list(way.values())
    return ways if places else None


def rule_rows(groups: Sequence, width: int) -> Any:
    """Return fit-time rule rows ``A`` (from ``A b >= c``) over ``[intercept, beta]`` as CSR.

    A constrained fit can diverge only along directions ``d`` with ``A d >= 0``, so each row
    enters the separation search like an observation that may only increase. Each row is scaled
    so its largest entry has magnitude 1.
    """
    from scipy.sparse import csr_array, vstack

    first, blocks = {g.name: 1 + g.start for g in groups}, [csr_array((0, width))]
    for g in groups:
        if g.constraints is None:
            continue
        parts = [(g.name, g.constraints.A), *g.constraints.linked]
        cells = [
            (first[name], part, *np.divmod(np.flatnonzero(part != 0.0), part.shape[1]))
            for name, part in parts
        ]
        row = np.concatenate([rows for *_, rows, _ in cells])
        column = np.concatenate([start + columns for start, _, _, columns in cells])
        value = np.concatenate([part[rows, columns] for _, part, rows, columns in cells])
        size = np.zeros(len(g.constraints.b))
        np.maximum.at(size, row, np.abs(value))
        value = _cut(value / size[row])
        blocks.append(csr_array((value, (row, column)), (len(size), width)))
    return vstack(blocks, format="csr")


class _Coded(NamedTuple):
    """Design block encoded as row indices into a compact lookup ``table``.

    ``names`` labels each row of ``table`` (column index, ``None`` for base, or display string).
    Numeric blocks store values scaled as ``(value - low) / wide``.
    """

    start: int
    codes: NDArray
    table: Any
    names: Sequence[int | str | None]
    low: float = 0.0
    wide: float = 1.0

    @property
    def n_levels(self) -> int:
        return len(self.names) - 1


def _coded(start: int, matrix: Any, spec: Any, rows: NDArray, constant: bool) -> _Coded | None:
    """Encode a design block at ``start`` over ``rows`` for joint scanning, or return ``None``.

    Handles one-hot blocks, support-compressed blocks with averaged blanks, and numeric
    columns with at most three distinct values (such as a binary flag plus its blank average).
    """
    import pandas as pd
    from scipy.sparse import csr_array, eye_array

    from superglm.features.missing import LEVEL
    from superglm.features.numeric import Numeric

    width = matrix.shape[1]
    if hasattr(matrix, "codes"):
        table = eye_array(width + 1, width, format="csr")
        return _Coded(start, matrix.codes[rows], table, [*range(width), None])
    if hasattr(matrix, "bin_idx"):  # Averaged blank rows map to no level; label as missing.
        table = csr_array(matrix.B_unique @ matrix.R_inv)
        blank = [LEVEL] * (table.shape[0] - width - 1)
        return _Coded(start, matrix.bin_idx[rows], table, [*range(width), None, *blank])
    codes, values = rows, np.zeros(4)
    if isinstance(spec, Numeric) and len(np.unique(matrix.row_subset(rows[:200]).toarray())) <= 3:
        codes, values = pd.factorize(matrix.row_subset(rows).toarray().ravel(), sort=True)
    if len(values) > 3:
        return None
    low = values[0] if constant else 0.0
    wide = np.max(np.abs(values - low)) or 1.0
    table = csr_array((values[:, None] - low) / wide)
    blank = spec._blank.row if spec._blank is not None and len(values) == 3 else ()
    names = [LEVEL if value in blank else f"{value:.12g}" for value in values]
    return _Coded(start, codes, table, names, low, wide)


def is_free_curve(spec: Any) -> bool:
    """Return whether ``spec`` is a main-effect curve without a smoothing penalty."""
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.piecewise import Piecewise
    from superglm.features.polynomial import Polynomial

    ordered = isinstance(spec, OrderedCategorical) and spec.basis_kind != "spline"
    return ordered or isinstance(spec, Piecewise | Polynomial)


def on_level_stretch(spec: Any) -> bool:
    """Return whether ``spec`` is a curve-by-level interaction on a stretch of ordered levels.

    Because the curve absorbs any constant shift on its stretch without smoothing penalty,
    its factor level's main effect is identified only by rows outside the stretch.
    """
    inside = getattr(getattr(spec, "_spline_spec", None), "_stretch_inside", None)
    return inside is not None and inside[2] and hasattr(spec, "cat_name")


def _stretch_constants(
    spec: Any, levels: list, rows: NDArray, y: NDArray, boundaries: Collection[str]
) -> tuple[_Coded, dict[int, NDArray]]:
    """Encode each level's constant direction on a stretch as a ``_Coded`` block and coefficient map.

    ``levels`` supplies ``(group, matrix)`` pairs for the interaction's levels. Each valid
    constant is placed in its curve's first column in the coded block and mapped back to its
    full spline coefficients in the returned dict; curves that cannot represent a unit
    constant on the stretch, or whose inside-stretch responses sit entirely on a boundary,
    are omitted.
    """
    from scipy.sparse import lil_array

    from superglm.features._stretch import stretch_words

    start, where = levels[0][0].start, stretch_words(*spec._stretch[0])
    codes, ways = np.full(rows.size, len(levels)), {}
    table = lil_array((len(levels) + 1, levels[-1][0].end - start))
    for j, (g, matrix) in enumerate(levels):
        way = np.linalg.lstsq(matrix.R_inv, np.ones(len(matrix.R_inv)), rcond=None)[0]
        moved = matrix.matvec(way)[rows]
        own = {"zero": y[moved > 0.5] > 0.0, "one": y[moved > 0.5] < 1.0}
        whole = np.all(np.minimum(abs(moved), abs(moved - 1.0)) < 1e-9)
        if whole and all(own[boundary].any() for boundary in boundaries):
            codes[moved > 0.5], table[j, g.start - start] = j, 1.0
            ways[1 + g.start] = way
    names = [*(f"{g.level} {where}" for g, _ in levels), f"outside {where}"]
    return _Coded(start, codes, table.tocsr(), names), ways


#: Warning emitted when the linear programme in ``_moved_cells`` fails to reach an optimum.
_UNDECIDED = (
    "Search for separated level combinations did not finish: none is named and none is "
    "ruled out. Affected predictions may be extreme; check fitted values and standard errors. "
    + SILENCED
)


def separated_sets(
    specs: Mapping[str, Any],
    interaction_specs: Mapping[str, Any],
    groups: Sequence,
    design: Any,
    y: NDArray,
    weights: NDArray,
    boundaries: Collection[str],
    blocked: NDArray,
    rules: Any = None,
    *,
    runs_only: bool = False,
) -> Any:
    """Find joint directions of recession across free factor columns, or return ``None``.

    Covers multi-term combinations missed by single-term scans (Correia, Guimarães and Zylkin
    2019, Proposition 1) by solving on the joint cells (``_moved_cells``). Numeric columns with
    at most three distinct values are included alongside factors (``_coded``), together with each
    level's constant direction on an ordered-level stretch (``_stretch_constants``). ``blocked`` has
    shape ``(1 + p,)`` as in ``separated_slopes``. Rows where ``y`` is NaN are treated as
    already held out; if no live row moves, returns directions that move only held-out rows.
    Each row of ``rules`` (``rule_rows``) enters as a data row that may only increase.
    Returns ``(recession, sets)``, where each entry of ``sets`` pairs a cell descriptor for
    ``separated_set_labels`` with its row indices, or, when ``runs_only`` is true, the boolean
    mask of rows that diverge alone (or ``None``).
    """
    from scipy.sparse import csr_array, hstack, lil_array, vstack

    from superglm.features.interaction import CategoricalInteraction
    from superglm.features.missing import BLOCK
    from superglm.features.numeric import Numeric
    from superglm.features.random_effect import RandomEffect, is_free_factor
    from superglm.solvers.mode_score import _joint_cells

    rows, terms = np.flatnonzero(weights > 0.0), {}
    blocks: list[Any] = []
    curves: dict[Any, list] = {}
    ways: dict[int, NDArray] = {}
    if not boundaries or not rows.size:
        return None
    for g, matrix in zip(groups, design.group_matrices, strict=True):
        spec = specs.get(g.feature_name, interaction_specs.get(g.feature_name))
        own = isinstance(spec, CategoricalInteraction | Numeric) or is_free_factor(spec)
        if on_level_stretch(spec) and not blocked[1 + g.start : 1 + g.end].any():
            curves.setdefault(g.feature_name, []).append((g, matrix))
        if not own and g.subgroup_type not in ("special", BLOCK):
            continue
        if not blocked[1 + g.start : 1 + g.end].all():
            block = _coded(g.start, matrix, spec, rows, not blocked[0])
            blocks += [block] if block is not None else []
            terms[g.start] = g.feature_name
    if not blocks:
        return None
    for name, levels in curves.items():
        found = _stretch_constants(interaction_specs[name], levels, rows, y[rows], boundaries)
        blocks.append(found[0])
        ways |= found[1]
        terms[found[0].start] = name

    cells, at = _joint_cells([(block.start, block) for block in blocks])
    seen = ~np.isnan(y[rows])
    above, below, live = (
        np.bincount(at[own], minlength=len(cells)) > 0
        for own in (y[rows] > 0.0, y[rows] < 1.0, seen)
    )
    side = 1.0 * (("one" in boundaries) & ~below) - (("zero" in boundaries) & ~above)
    if live.all() and not side.any():
        return None
    parts = [block.table[cells[:, i]] for i, block in enumerate(blocks)]
    X = hstack([csr_array(np.ones((len(cells), 1))), *parts], format="csr")
    column = np.concatenate([[0], *(1 + b.start + np.arange(b.table.shape[1]) for b in blocks)])
    if rules is None or not rules.shape[0]:
        rules = csr_array((0, len(column)))
    else:  # Map rules onto X's columns; a stretch curve moves only by its constant.
        by = [np.full(b.table.shape[1], (terms[b.start] not in curves) / b.wide) for b in blocks]
        onto = lil_array((len(blocked), len(column)))
        onto[column, np.arange(len(column))] = np.concatenate([[1.0], *by])
        for place, way in ways.items():
            onto[place : place + len(way), np.flatnonzero(column == place)] = way[:, None]
        rules = (rules @ onto.tocsr()).tocsr()
    read = abs(X).sum(axis=0) > 0.0
    usable = ~blocked[column] & (read | (abs(rules).sum(axis=0) > 0.0))
    # An unshrunk random effect's level indicators sum to the intercept; drop one as reference.
    if not blocked[0]:
        for b in blocks:
            if isinstance(specs.get(terms[b.start]), RandomEffect):
                own = (column > b.start) & (column <= b.start + b.n_levels)
                usable[np.flatnonzero(usable & own)[:1]] = False
    parts = _moving_parts(vstack([X[live], rules], format="csr"), side[live], usable, X[~live])
    if runs_only:
        way = sum(hit[:, -1] for hit in parts)
        moved = seen & (_cut(X @ way, np.max(np.abs(way)))[at] != 0.0)
        return np.bincount(rows[moved], minlength=len(y)) > 0
    held = []
    for hit in parts:
        every = np.zeros((1 + design.p, hit.shape[1]))
        every[column] = hit
        if (found := _pinned(every[:, :-1], every[:, -1], list(ways))) is not None:
            held.append(found[:2])
    if not held:
        return None
    pins = np.concatenate([pinned for pinned, _ in held])
    each, push = zip(*((own[:, :-1], own[:, -1]) for _, own in held))
    directions = np.column_stack([*each, sum(push)])
    size = np.max(np.abs(directions), axis=0)
    by_cell = _cut(X @ directions[column], size)
    kept = by_cell.any(axis=0)  # Drop pure aliases that move no cell.
    if not kept.any():
        return None
    kept[-1] = True
    pins, directions, size = pins[kept[:-1]], directions[:, kept], size[kept]
    names: list[list] = [[] for _ in pins]
    part = []
    for i, block in enumerate(blocks):
        own = directions[1 + block.start : 1 + block.start + block.table.shape[1]]
        for way in np.flatnonzero(own[:, :-1].any(axis=0)):
            names[way].append(terms[block.start])
        if own[:, :-1].any() and len(block.names) > 1:  # A constant block adds no cell label.
            part.append(i)
        own /= block.wide  # Convert back to original design coordinates.
        directions[0] -= block.low * own.sum(axis=0) if block.low else 0.0
    directions[0] = _cut(directions[0], size)
    for place, way in ways.items():
        directions[place : place + len(way)] = np.outer(way, directions[place])
    moves = by_cell[:, kept][at]
    leaves, moved = seen & (moves[:, -1] != 0.0), moves.any(axis=1)
    reach = np.flatnonzero(directions.any(axis=1))
    named = [tuple(dict.fromkeys(name)) for name in names]
    where = pins, reach, directions[reach]
    item = Recession(*where, rows[moved], leaves[moved], moves[moved], named)

    driven = np.flatnonzero(leaves)
    sets, of = np.unique(cells[at[driven]][:, part], axis=0, return_inverse=True)
    its = np.split(
        rows[driven][np.argsort(np.ravel(of), kind="stable")],
        np.cumsum(np.bincount(np.ravel(of)))[:-1],
    )
    labels = [
        tuple((blocks[i].start, blocks[i].names[code]) for i, code in zip(part, cell, strict=True))
        for cell in sets
    ]
    return item, list(zip(labels, its)) if driven.size else []


def allowed_cells(found: Sequence[SeparatedTerm], runs: NDArray | None) -> list:
    """Filter ``found`` to labels whose rows diverge under ``runs`` (from ``separated_sets``)."""
    left: list[SeparatedTerm] = []
    if runs is None:
        return left
    for f in found:
        own = [(at, rows) for at, rows in zip(f.labels, f.rows, strict=True) if runs[rows[0]]]
        if own:
            labels, rows = zip(*own)
            left.append(replace(f, labels=list(labels), rows=rows))
    return left


def without_found(weights: NDArray, findings: Sequence[SeparatedTerm]) -> NDArray:
    """Return a copy of ``weights`` zeroed on rows already covered by ``findings``."""
    left = weights.copy()
    for finding in findings:
        for rows in finding.rows:
            left[rows] = 0.0
    return left


def _moving_parts(bound: Any, side: NDArray, free: NDArray, out: Any) -> list[NDArray]:
    """Return recession directions (``_moved_cells``) for each independent component of ``bound``.

    The first ``len(side)`` rows are cells moving towards ``side`` (or fixed where 0); the rest
    are fit-time rules, which may only increase. ``free`` marks usable columns. Linear-programming
    presolve runs first (Andersen and Andersen, *Mathematical Programming* 71, 1995): single-column
    rows fix sign or eliminate variables, and two-column fixed rows substitute one column into the
    other. Remaining variables split into connected components; single-column components are
    emitted together, and components touching neither a movable cell nor ``out`` are dropped.
    """
    from scipy.sparse import block_array, csr_array, diags_array
    from scipy.sparse.csgraph import connected_components

    cells, side = len(side), np.append(side, np.ones(bound.shape[0] - len(side)))
    turn = step = diags_array(1.0 * free, format="csr")  # From the columns left to all of them.
    while True:
        bound = bound @ step
        bound.data = _cut(bound.data)
        bound.eliminate_zeros()
        first, count, stay = bound.indptr[:-1], np.diff(bound.indptr), np.ones(free.size)
        own = first[count == 1]
        column, way = bound.indices[own], bound.data[own] * side[count == 1]
        gone = np.intersect1d(column[way >= 0.0], column[way <= 0.0])
        follow = csr_array(turn.shape)
        if not gone.size:
            own = first[(count == 2) & (side == 0.0)][:, None] + [0, 1]
            own = own[np.abs(bound.data[own[:, 0]]) == np.abs(bound.data[own[:, 1]])]
            rank = np.argsort(np.argsort(np.bincount(bound.indices, minlength=free.size)))
            own = np.take_along_axis(own, np.argsort(rank[bound.indices[own]], axis=1), axis=1)
            gone, at = np.unique(bound.indices[own[:, 0]], return_index=True)
            lead = bound.indices[own[at, 1]]  # The one that more rows read.
            kept = ~np.isin(lead, gone)
            gone, lead, own = gone[kept], lead[kept], own[at[kept]]
            by = -bound.data[own[:, 1]] / bound.data[own[:, 0]]
            follow = csr_array((by, (gone, lead)), turn.shape)
        if not gone.size:
            break
        stay[gone] = 0.0
        step = diags_array(stay, format="csr") + follow
        turn = turn @ step
    at, kept = np.flatnonzero(abs(turn).sum(axis=0)), np.flatnonzero(count)
    bound, side, turn = bound[kept][:, at], side[kept], turn[:, at]
    _, part = connected_components(block_array([[None, bound], [bound.T, None]], format="csr"))
    row, column = part[: len(kept)], part[len(kept) :]
    read = abs(out @ turn).sum(axis=0) > 0.0
    asked = np.union1d(row[(kept < cells) & (side != 0.0)], column[read])
    one = np.isin(column, asked) & (np.bincount(column)[column] == 1)
    parts = [np.column_stack([turn[:, one].toarray(), turn[:, one] @ np.sign(bound.T @ side)[one]])]
    for own in np.setdiff1d(asked, column[one]):
        rows, mine = np.flatnonzero(row == own), np.flatnonzero(column == own)
        hit = _moved_cells(bound[rows][:, mine], side[rows]) if side[rows].any() else None
        if hit is None and read[mine].any():
            hit = np.pad(_unmoved(bound[rows][:, mine]), ((0, 0), (0, 1)))
        parts += [turn[:, mine] @ hit] if hit is not None else []
    return parts


def _moved_cells(X: Any, side: NDArray) -> NDArray | None:
    """Find directions moving sparse ``X`` rows only towards ``side``, or return ``None``.

    ``side`` is -1 or 1 on boundary rows and 0 on interior rows that must stay fixed; the final
    returned column moves every separable row simultaneously. A weighted least-squares step
    screens out designs whose residuals keep the sign of ``side`` everywhere (Stiemke 1915).
    Remaining designs are decided by a linear programme maximising moved rows (Konis 2007),
    adding violated constraints iteratively until feasible on all rows.
    """
    from scipy.optimize import linprog
    from scipy.sparse import csr_array, diags_array, eye_array, hstack

    ends, (n, p) = side != 0.0, X.shape
    share = 0.5 + 0.5 * np.sum(side) / (1.0 + n)
    weight = np.where(ends, np.where(side > 0.0, 1.0 - share, share), 1e3)
    gram = (X.T @ (diags_array(weight) @ X)).toarray()
    gram[np.diag_indices(p)] += 1e-13 * (1.0 + np.trace(gram))
    step = scipy.linalg.solve(gram, X.T @ (side * weight), assume_a="pos", overwrite_a=True)
    far = X @ step
    if np.max(side * far) < 0.9:
        return None
    if np.max(np.abs(far - side)) <= 1e-7:  # Every movable row moves: no LP needed.
        return np.column_stack([_unmoved(X[~ends]), step])
    towards = diags_array(np.where(ends, side, 1.0)) @ X
    asked = np.zeros(n, dtype=bool)
    asked[np.linspace(0, n - 1, min(n, 4 * p)).astype(np.intp)] = True
    while True:
        least, still = np.flatnonzero(asked & ends), np.flatnonzero(asked & ~ends)
        q = least.size
        best = linprog(
            np.repeat([0.0, -1.0], [p, q]),
            A_ub=hstack([-towards[least], eye_array(q)]),
            b_ub=np.zeros(q),
            A_eq=hstack([X[still], csr_array((still.size, q))]),
            b_eq=np.zeros(still.size),
            bounds=[(None, None)] * p + [(0.0, 1.0)] * q,
            method="highs",
        )
        if best.status != 0:
            warn_separation(_UNDECIDED, stacklevel=_caller_level())
            return None
        way = best.x[:p]
        far = towards @ way
        moved = ends & (far > 0.5)
        far = np.where(ends, np.minimum(far, 0.0), -np.abs(far)) * ~asked
        if not np.any(far < -1e-7):
            left = _unmoved(X[asked & ~moved])
            some = left @ np.random.default_rng(0).normal(size=left.shape[1])
            far = -np.abs(X @ some) * ~(asked | moved)
        more = np.flatnonzero(far < -1e-7)
        if not more.size:
            return np.column_stack([left, way]) if moved.any() else None
        asked[more[np.argsort(far[more], kind="stable")[: 2 * p]]] = True


def _unmoved(X: Any) -> NDArray:
    """Return an orthonormal basis for the null space of sparse ``X``."""
    sizes, turned = np.linalg.eigh((X.T @ X).toarray())
    return turned[:, sizes <= 1e-10 * max(sizes[-1], 1.0)]


def _slope_families(specs, interaction_specs, groups, blocks, weights, together: bool) -> list:
    """Group slopes that share row support and a constant: main-effect numbers and per-level slopes.

    Returns ``(terms, numbers, place, at, rows)`` tuples. ``at`` (shape ``(s, 1 + m)``)
    lists ``[intercept, beta]`` indices shifted up in row 0 and down in any remaining rows
    (for a factor base, every non-base level's constant and slope).
    """
    from superglm.features.interaction import (
        NumericCategorical,
        NumericInteraction,
        PolynomialCategorical,
        PolynomialInteraction,
    )
    from superglm.features.missing import level_codes, takes_blanks
    from superglm.features.numeric import Numeric
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.piecewise import Piecewise
    from superglm.features.polynomial import Polynomial

    first = {g.feature_name: 1 + g.start for g in reversed(groups)}

    def places(constant: int, names, numbers, place: int = 0) -> NDArray:
        widths = [blocks[number].shape[1] for number in numbers]
        slopes = [first[name] + m * place + np.arange(m) for name, m in zip(names, widths)]
        return np.concatenate([[constant], *slopes])

    products = NumericInteraction, PolynomialInteraction
    kinds = (Numeric, Polynomial, Piecewise, *(products if together else ()))
    every = [*specs.items(), *interaction_specs.items()]
    ordered = [[name] for name, spec in every if isinstance(spec, OrderedCategorical)]
    live = np.flatnonzero(weights > 0.0)
    families: list[tuple] = [
        (names, names, None, places(0, names, names)[None], live)
        for names in ([name for name, spec in every if isinstance(spec, kinds)], *ordered)
        if names
    ]
    by_factor: dict[str, list[str]] = {}
    for name, spec in interaction_specs.items():
        number, factor = spec.parent_names
        # Blank values in a Polynomial act on the main term, not on its per-level slope.
        if isinstance(spec, NumericCategorical) or (
            isinstance(spec, PolynomialCategorical) and not takes_blanks(specs[number])
        ):
            by_factor.setdefault(factor, []).append(name)
    for factor, terms in by_factor.items():
        numbers = [interaction_specs[name].parent_names[0] for name in terms]
        n_levels = blocks[factor].shape[1]
        own = [places(first[factor] + j, terms, numbers, j)[None] for j in range(n_levels)]
        own.append(np.concatenate([places(0, numbers, numbers)[None], *own]))
        every = np.ones(n_levels + 1, dtype=bool)
        by_level = _flagged_rows(level_codes(blocks[factor]), every, weights)
        families += [
            (terms, numbers, place, at, rows)
            for place, (at, rows) in enumerate(zip(own, by_level, strict=True))
        ]
    return families


def _recession(
    read: Callable,
    rows: NDArray,
    y: NDArray,
    boundaries: Collection[str],
    constant: bool,
    halfway: bool,
    rules: NDArray,
) -> tuple[NDArray, NDArray, NDArray, NDArray] | None:
    """Return ``(pins, directions, leaves, moves)`` for one slope family, or ``None``.

    Scans over the family constant (fixed when ``constant`` is false) and the columns
    returned by ``read``, screening on a stratified sample before reading all rows.
    """
    known, claims = None, y[rows] > 0.0
    some = [part[:: -(-part.size // _FIRST_ROWS) or 1] for part in (rows[claims], rows[~claims])]
    for asked in (np.concatenate(some), rows) if rows.size > 2 * _FIRST_ROWS else (rows,):
        if not asked.size:
            return None
        columns, out = read(asked), np.isnan(y[asked])
        down = out | (y[asked] <= 0.0) if "zero" in boundaries else out
        up = out | (y[asked] >= 1.0) if "one" in boundaries else out
        if columns.shape[1] == 1 and not len(rules):
            hit = _one_slope(columns, down, up, constant, halfway)
        else:
            hit = _several_slopes(columns, down, up, constant, known, rules)
        if hit is None:
            return None
        pins, directions, moves, known = hit
    # A direction moving no row is a design alias, handled by the solver.
    kept = moves[:, :-1].any(axis=0)
    if not kept.any():
        return None
    leaves, kept = ~out & (moves[:, -1] != 0.0), np.append(kept, True)
    return pins[kept[:-1]], directions[:, kept], leaves, moves[:, kept]


def _one_slope(x: NDArray, down: NDArray, up: NDArray, constant: bool, halfway: bool):
    """Return ``(pins, directions, moves, None)`` for a single column by value comparison, or ``None``.

    Tests whether ``+/-(x - c)`` moves no row away from its response boundary, comparing
    raw values with no tolerance or rescaling. ``c`` is the boundary endpoint (or ``0``
    when the constant is fixed), or lies between two endpoints when ``halfway``.
    """
    x = x[:, 0]
    for sign in (1.0, -1.0):
        top = float(np.max(sign * x[~up], initial=-np.inf if constant else 0.0))
        low = float(np.min(sign * x[~down], initial=np.inf if constant else 0.0))
        if top <= low:
            ends = [end for end in (low, top) if np.isfinite(end)] or [0.0]
            at = sign * (sum(ends) / len(ends) if halfway else ends[0])
            directions = np.array([[-at], [1.0]]) * [1.0, sign]
            return np.zeros(1, dtype=np.intp), directions, (x - at)[:, None] * [1.0, sign], None
    return None


def _several_slopes(
    columns: NDArray,
    down: NDArray,
    up: NDArray,
    constant: bool,
    known: tuple | None,
    rules: NDArray,
):
    """Find joint directions of recession for multiple columns via ``separated_curve_support``.

    Rescales columns to ``[0, 1]``, zeroes entries within ``1e-9`` of scale, and returns
    directions normalised to 1 at their own pin and 0 at the others. Constant-only
    directions are left to the level scan; ``known`` carries the subspace left open by
    the initial sample pass.
    """
    width = columns.shape[1]
    if known is None:
        least = np.min(columns, axis=0) if constant else np.zeros(width)
        known = least, np.ones(width), np.eye(1 + width)[:, 0 if constant else 1 :]
    least, size, free = known
    columns = columns - least
    wide = np.max(np.abs(columns), axis=0)
    wide[wide == 0.0] = 1.0
    rows = np.column_stack([np.ones(len(columns)), columns / wide])
    free = np.linalg.qr(free * np.r_[1.0, wide / size][:, None])[0]
    fitted = ~(down & up)
    free = free @ _unseen_directions(_cut(rows[fitted & ~down & ~up] @ free))
    if not np.any(np.abs(free[1:]) > 1e-9):
        return None
    seen = _cut(rows @ free)
    asked = np.flatnonzero(fitted & seen.any(axis=1))
    points, lower, upper = _by_point(seen[asked], down[asked], up[asked])
    if len(rules):  # Append each fit-time rule as an upper-only boundary point.
        own = np.column_stack([rules[:, 0], (rules[:, 1:] - rules[:, :1] * least) / wide])
        own = _cut(own / np.max(np.abs(own), axis=1, keepdims=True) @ free)
        own = own[own.any(axis=1)]
        points, rises = np.vstack([points, own]), np.ones(len(own), dtype=bool)
        lower, upper = np.append(lower, ~rises), np.append(upper, rises)
    nowhere = np.zeros(len(points), dtype=bool)
    found = separated_curve_support(points, np.eye(free.shape[1]), lower, upper, nowhere)
    gone, turn = found or (nowhere, _unseen_directions(points))
    free = free @ turn
    sign = np.where(lower[gone], -1.0, 1.0)
    push = np.zeros(turn.shape[1])
    _held_rows(sign[:, None] * (points[gone] @ turn), push)
    if (hit := _pinned(free, free @ push)) is None:
        return None
    pins, directions, largest = hit
    moves = _cut(rows @ directions, largest)
    directions[1:] /= wide[:, None]
    size = np.abs(directions[0]) + np.abs(least) @ np.abs(directions[1:])
    directions[0] = _cut(directions[0] - least @ directions[1:], size)
    return pins, directions, moves, (least, wide, free)


def _pinned(
    free: NDArray, push: NDArray, never: Sequence[int] = ()
) -> tuple[NDArray, NDArray, NDArray] | None:
    """Pin non-constant directions in ``free`` to unit pivots and append ``push``, or return ``None``.

    Returns ``(pins, directions, size)`` where each basis column is 1 at its own pin and 0 at
    other pins, followed by ``push`` decomposed along those pins, and each column's max norm.
    Row indices listed in ``never`` are excluded as pivot candidates.
    """
    rows = np.setdiff1d(np.arange(1, len(free)), never)
    _, sizes, turned = np.linalg.svd(free[rows], full_matrices=False)
    span = free @ turned[: np.count_nonzero(sizes > 1e-9)].T
    if not span.shape[1]:
        return None
    pins = rows[scipy.linalg.qr(span[rows].T, mode="r", pivoting=True)[1][: span.shape[1]]]
    each = np.linalg.solve(span[pins].T, span.T).T
    # Express push in the pinned basis (suppressing round-off) plus its constant remainder.
    share = _cut(push[pins], np.max(np.abs(push)))
    directions = np.column_stack([each, each @ share])
    directions[0, -1] += _cut(push[0] - each[0] @ push[pins], np.max(np.abs(push)))
    size = np.max(np.abs(directions), axis=0)
    return pins - 1, _cut(directions, size), size


def _cut(values: NDArray, size: NDArray | float = 1.0) -> NDArray:
    """Zero entries of ``values`` within ``1e-9 * size`` (rounding noise relative to scale)."""
    return np.where(np.abs(values) <= 1e-9 * size, 0.0, values)


def _by_point(rows: NDArray, *masks: NDArray) -> tuple[NDArray, ...]:
    """Deduplicate ``rows`` and aggregate each boolean mask by whether any row at a point is true."""
    points, at = np.unique(rows, axis=0, return_inverse=True)
    return points, *(np.bincount(np.ravel(at)[mask], minlength=len(points)) > 0 for mask in masks)


# ── sz factor smooths: each level's unpenalized line ───────────────────────


def separated_factor_smooth_spans(
    dominant: Any,
    null_space: NDArray,
    prior_weights: NDArray | None,
    y: NDArray,
    boundaries: tuple[str, ...],
) -> dict[int, NDArray]:
    """The ``sz`` levels whose unpenalized line separates the response, each with its span.

    Returns ``{level: S}`` in level order, ``S`` ``(k, r)`` an orthonormal basis, in natural
    coordinates, of the level's directions of recession.

    An ``sz`` level's polynomial part ``b(x)' N_P f`` is unpenalized, and shifting it with
    every level by ``-1/K`` and the main effect's by ``+1/K`` changes that level's predictor
    alone. The level has no finite estimate when some such ``g`` is ``<= 0`` on its
    lower-boundary rows, ``>= 0`` on its upper-boundary rows, zero on interior rows and not
    zero throughout (Geyer 2009, Theorem 4). Only a level with fewer than ``m`` distinct
    interior ``x`` values can have one. A level whose rows all sit on one boundary separates
    along the constant when the basis reproduces it, tested for all such levels by one sparse
    product; any other candidate is decided on its own rows (``separated_curve_support``).
    """
    from superglm.solvers._structured.layout import (
        first_distinct_level_rows,
        level_natural_rows,
    )

    nullity = null_space.shape[1]
    if not boundaries or not nullity:
        return {}
    n_levels = int(dominant.n_levels)
    codes = np.asarray(dominant.codes, dtype=np.intp)
    weights = (
        np.ones(len(codes)) if prior_weights is None else np.asarray(prior_weights, np.float64)
    )
    response = np.asarray(y, dtype=np.float64)
    positive = weights > 0.0
    lower = positive & (response <= 0.0) if "zero" in boundaries else np.zeros(len(codes), bool)
    upper = positive & (response >= 1.0) if "one" in boundaries else np.zeros(len(codes), bool)
    inside = positive & ~lower & ~upper
    count, _ = first_distinct_level_rows(dominant, inside.astype(np.float64), nullity)
    n_lower = np.bincount(codes[lower], minlength=n_levels)
    n_upper = np.bincount(codes[upper], minlength=n_levels)
    candidates = (count < nullity) & ((n_lower > 0) | (n_upper > 0))
    if not np.any(candidates):
        return {}
    separated = np.zeros(n_levels, dtype=bool)

    one_sided = candidates & (count == 0) & ((n_lower == 0) | (n_upper == 0))
    if np.any(one_sided):
        natural_map = np.asarray(dominant.natural_map, dtype=np.float64)
        spanned = natural_map @ null_space
        unit = np.ones(natural_map.shape[0])
        v = np.linalg.lstsq(spanned, unit, rcond=None)[0]
        w = spanned @ v
        # the representation test of ``balance_tree._penalized_aliases``
        if np.linalg.norm(w - unit) <= np.sqrt(np.finfo(np.float64).eps) * np.linalg.norm(unit):
            if dominant.is_discrete:
                support = np.asarray(dominant.B_unique, dtype=np.float64)
                value = (support @ w)[dominant.bin_idx]
                bound = (np.abs(support) @ np.abs(w))[dominant.bin_idx]
                nnz = support.shape[1]
            else:
                value = dominant.B @ w
                bound = abs(dominant.B) @ np.abs(w)
                nnz = int(np.max(np.diff(dominant.B.indptr), initial=0))
            clear = value > gamma(nnz) * bound
            unclear = np.bincount(codes[positive & ~clear], minlength=n_levels)
            separated |= one_sided & (unclear == 0)

    spans = dict.fromkeys(np.flatnonzero(separated).tolist(), np.ascontiguousarray(null_space))
    general = candidates & ~separated
    by_level = _flagged_rows(codes, general, weights)
    for level, own in zip(np.flatnonzero(general).tolist(), by_level, strict=True):
        points, *sides = _by_point(
            level_natural_rows(dominant, own), lower[own], upper[own], inside[own]
        )
        if (found := separated_curve_support(points, null_space, *sides)) is not None:
            spans[level] = np.ascontiguousarray(null_space @ found[1])
    return dict(sorted(spans.items()))


#: What a term whose ``sz`` lines are unpenalized can do about it (#444): the
#: lines' null-space penalty is the term's own option, never the data's.
SZ_SELECT_REMEDY = (
    "To give every level a finite, unique curve, pass select=True to this FactorSmooth, "
    "which penalizes every level's line with a smoothing parameter of its own (the "
    "null-space penalty of mgcv's select=TRUE), or use basis='fs'."
)


def format_factor_smooth_separation(name: str, labels: list[Any], n_levels: int) -> str:
    """The warning for ``sz`` levels whose unpenalized line separates (``separated_factor_smooth_spans``)."""
    return (
        f"FactorSmooth {name!r} (basis='sz'): {len(labels)} of {n_levels} levels have an "
        f"unpenalized line that separates the response: {_format_labels(labels)}. The "
        "likelihood keeps increasing along each such line, so their fitted values walk to "
        "the response boundary for as long as the fit runs. They are left out of the "
        "population curve, the mean of the levels the data identify, and predict follows "
        "the population curve along each such line, where the fit has no finite estimate. "
        f"{SZ_SELECT_REMEDY} {SILENCED}"
    )


def format_factor_smooth_canonical(name: str, separated: bool) -> str:
    """The warning for an ``sz`` term no level of which identifies the population curve."""
    if not separated:
        return (
            f"FactorSmooth {name!r} (basis='sz'): every level holds fewer distinct x "
            "values than the penalty's null space, so no level identifies the population "
            "curve. Its polynomial part is fixed by convention (each level's unidentified "
            "polynomial part zero); away from the levels' own x values the population curve, "
            "and every level's curve, still follow the fit's point along the main effect's "
            "unpenalized curve wherever that curve is not a polynomial. Predictions on the "
            f"training rows reproduce the fit. {SZ_SELECT_REMEDY}"
        )
    return (
        f"FactorSmooth {name!r} (basis='sz'): every level holds fewer distinct x "
        "values than the penalty's null space or separates the response along its line, "
        "so no level identifies the population curve. Its polynomial part "
        "is fixed by convention (each level's unidentified polynomial part zero); away "
        "from the levels' own x values the population curve, and every level's curve, "
        "still follow the fit's point along the main effect's unpenalized curve wherever "
        f"that curve is not a polynomial. {SZ_SELECT_REMEDY}"
    )


# ── spline x factor curves: a level's curve over a range it separates ──────


@dataclass(frozen=True)
class SeparatedRange:
    """One run of a level's covariate values whose responses all sit on a boundary."""

    low: float
    high: float
    n_rows: int
    weight: float
    boundary: str  # a key of ``BOUNDARY_WORDS``
    # Past the level's first or last anchor: the covariate value the curve is
    # held at there.  ``None`` for a run between anchors, where ``interpolated``
    # says whether the curve directions only it sees are held.
    held_at: float | None = None
    interpolated: bool = False
    # The end of an interaction's stretch the held value is tapered to (``held_taper``).
    tapered_to: float | None = None
    # Where the fit took the curve to the boundary (``driven_ranges``): the prediction there as
    # a multiple of the one at ``beside``, or the odds of a binomial's.
    driven_to: float | None = None
    beside: float | None = None
    odds: bool = False
    # Which end of the training rows a driven range touches (-1 lower, 1 upper, 0 interior);
    # predictions beyond that end also count as falling on the driven range.
    past: int = 0
    # Whether the fit leaves the range's rows out (``features.interaction._left_out``).
    left_out: bool = False


@dataclass(frozen=True)
class SeparatedCurve:
    """A factor level whose penalised curve separates the response over some ranges."""

    term: str
    covariate: str
    level: Any
    ranges: tuple[SeparatedRange, ...]
    note: str = ""
    # Whether ``separation="error"`` refuses on this finding; a factor base's
    # range, found on the main effect alone, is reported only.
    refusable: bool = True
    # (axis position, level label) pairs for an ordered covariate; empty for a numeric column.
    names: tuple[tuple[float, Any], ...] = ()

    def at(self, value: Any) -> str:
        """Format a covariate position as a number, or as the nearest ordered level label."""
        if not self.names:
            return f"{value:g}"
        return repr(min(self.names, key=lambda named: abs(named[0] - value))[1])


class LevelResponses(NamedTuple):
    """What a level's rows hold at each covariate value, or bin, they use, in order."""

    value: NDArray  # where the level's curve is read
    low: NDArray  # the rows' least and greatest covariate value
    high: NDArray
    rows: NDArray
    weight: NDArray
    side: NDArray  # -1 where every response is on the lower boundary, 1 on the upper, else 0
    mean: float

    def off_boundary_of(self, r: SeparatedRange) -> bool:
        """Whether a value on the range has a response off the range's boundary."""
        edge = -1 if r.boundary == "zero" else 1
        return bool(np.any((self.side != edge) & (self.value >= r.low) & (self.value <= r.high)))


#: The share of the prediction beside a range that counts as almost nothing on it. SPSS's
#: separation check reads a row fitted within 0.01 of its boundary as perfectly predicted
#: (Rusch, Sablica and Hornik 2026, section 4.2); a count's mean has no such unit, so the
#: share is of the level's own prediction.
DRIVEN_SHARE = 0.01

#: Values a curve is read at first, on a covariate with more: one that moves less than half as
#: far as it must over these is read no further.
_FIRST_VALUES = 4096


def driven_ranges(
    level: LevelResponses,
    read: Callable[[NDArray], NDArray],
    link: Any | None = None,
    *,
    rises: bool = False,
    upper: str = "one",
) -> list[SeparatedRange]:
    """The ranges of responses on one boundary that a level's fitted curve follows there.

    ``read`` gives the curve at covariate values. A range is returned when somewhere on it the
    prediction is under ``DRIVEN_SHARE`` of the lower of the two beside it: ``exp`` of the
    curve's move under a log link, or its reciprocal for a parameter that ``rises`` on responses
    of 0. A binomial's, of which ``link`` is the link, is read on its odds at the level's mean
    response, and their reciprocal where every response is 1. ``upper`` sets the boundary label
    recorded for upper-boundary ranges when ``level.mean`` is finite (``"above"`` for a
    standalone zero part's never-0 end).
    """
    side = -level.side if rises else level.side
    starts = np.flatnonzero(np.diff(side, prepend=2))
    if len(starts) < 2:
        return []
    value = level.value
    # Also sample evenly across the value span so isolated endpoints are not skipped.
    even = np.searchsorted(value, np.linspace(value[0], value[-1], _FIRST_VALUES // 16))
    every = np.arange(0, len(value), 1 + len(value) // _FIRST_VALUES)
    first = read(value[np.union1d(every, even)])
    if link is None and 2.0 * np.ptp(first) < -np.log(DRIVEN_SHARE):
        return []
    curve = read(level.value)
    stops = np.append(starts[1:], len(side)) - 1
    toward = side[starts]
    left = np.append(-np.inf, toward[1:] * curve[starts[1:] - 1])
    right = np.append(toward[:-1] * curve[starts[1:]], -np.inf)
    move = np.maximum.reduceat(side * curve, starts) - np.maximum(left, right)
    with np.errstate(over="ignore", divide="ignore"):
        if link is None:
            share = np.exp(-move)
        else:
            mean = 1.0 - level.mean if rises else level.mean
            mu = link.inverse(link.link(np.array([mean])) + toward * move)
            mu = np.minimum(mu, 1.0 - UNIT_ROUNDOFF)
            share = (mu / (1.0 - mu) * (1.0 - mean) / mean) ** -toward
        multiple = np.where(toward > 0, 1.0 / share, share)
    runs = np.flatnonzero((toward != 0) & (share < DRIVEN_SHARE))
    # Right-censored responses are encoded as infinite, making the level mean non-finite.
    upper = upper if np.isfinite(level.mean) else "right-censored"
    nearest = np.where(left >= right, starts - 1, stops + 1)
    return [
        SeparatedRange(
            low=float(level.low[starts[run]]),
            high=float(level.high[stops[run]]),
            n_rows=int(level.rows[starts[run] : stops[run] + 1].sum()),
            weight=float(level.weight[starts[run] : stops[run] + 1].sum()),
            boundary="zero" if level.side[starts[run]] < 0 else upper,
            driven_to=float(multiple[run]),
            beside=float(level.value[nearest[run]]),
            odds=link is not None,
            past=int(run == len(starts) - 1) - int(run == 0),
        )
        for run in runs
    ]


def _unseen_directions(rows: NDArray) -> NDArray:
    """Orthonormal directions ``rows`` do not see, at the shared factor rank cut.

    A direction whose image is below ``factor_rcond`` times the largest
    singular value moves those rows by less than ``sqrt(eps)`` of what the
    best-seen direction does: for separation it is as good as unseen, since
    a walk along it changes their fitted values only after it has carried the
    rest ``1 / sqrt(eps)`` times further.
    """
    from superglm.solvers.rank import SHARED_RANK_POLICY

    width = rows.shape[1]
    if rows.shape[0] == 0:
        return np.eye(width)
    # Only the right factor is read.  A tall matrix (a level's distinct values on
    # the exact path) already yields the full width x width one without the
    # M x M left factor; a wide one needs full matrices for its null directions.
    _, sigma, vt = np.linalg.svd(rows, full_matrices=rows.shape[0] < width)
    cut = SHARED_RANK_POLICY.factor_rcond * float(sigma[0]) if sigma.size else 0.0
    return vt[int(np.count_nonzero(sigma > cut)) :].T


#: Distance a program must move a unit-length row for it to count as moved: 100x HiGHS's
#: default primal feasibility tolerance (1e-7), so solver residual never reads as a held row.
_PROGRAM_TOL = 1e-5


#: Largest weight ``_unmoved_rows`` gives a row, against the ``1`` every certified row reaches.
#: The rounding of ``D' y`` at this weight, about ``u 1e8 ~ 1e-8`` per column of unit-length
#: rows, stays three digits below ``_PROGRAM_TOL``; overlap by a margin of ``1e-5`` or more
#: needs no wider spread.
_CERTIFICATE_SPREAD = 1e8


#: Rows ``_held_rows`` asks ``_unmoved_rows`` about: more than a covariate's bins, and few enough
#: that its program, whose cost grows faster than its rows, is a small part of a fit.
_CERTIFIED_ROWS = 512


def _unmoved_rows(D: NDArray) -> NDArray:
    """Rows no direction ``a`` with ``D a >= 0`` and ``|a| <= 1`` moves by more than ``_PROGRAM_TOL``.

    Row ``j`` is held at zero by the whole cone exactly when some ``y >= 0``, ``y_j > 0``, has
    ``D' y = 0`` (Stiemke's alternative; Konis 2007, chapter 4). One program, maximising
    ``sum t`` under ``D' y = 0``, ``t <= y``, ``0 <= t <= 1``, ``y <= _CERTIFICATE_SPREAD``,
    finds a ``y`` for all such rows (unbounded, HiGHS returns weights near ``1e13`` too coarse to
    certify). It is checked, not trusted: ``y_j D_j a <= (D' y)' a <= |D' y|_1``, so a row counts
    when ``|D' y|_1 / y_j``, with the rounding of ``D' y`` (Higham 2002, section 3.5), is at most
    ``_PROGRAM_TOL``. No row does if the program fails.
    """
    from scipy import sparse
    from scipy.optimize import linprog

    n_rows, width = D.shape
    identity = sparse.identity(n_rows, format="csr")
    program = linprog(
        np.concatenate([np.zeros(n_rows), -np.ones(n_rows)]),
        A_ub=sparse.hstack([-identity, identity], format="csr"),
        b_ub=np.zeros(n_rows),
        A_eq=sparse.hstack([sparse.csr_matrix(D.T), sparse.csr_matrix((width, n_rows))]),
        b_eq=np.zeros(width),
        bounds=[(0.0, _CERTIFICATE_SPREAD)] * n_rows + [(0.0, 1.0)] * n_rows,
        method="highs",
    )
    if program.status != 0:
        return np.zeros(n_rows, dtype=bool)
    y = np.maximum(np.asarray(program.x[:n_rows], dtype=np.float64), 0.0)
    residual = np.abs(D.T @ y) + gamma(n_rows) * (np.abs(D.T) @ y)
    bound = float(np.sum(residual)) * (1.0 + gamma(width + 2))
    return (y > 0.0) & (bound <= _PROGRAM_TOL * y)


def _furthest_direction(D: NDArray, rows: NDArray, near: NDArray) -> tuple[NDArray | None, NDArray]:
    """``a`` in the box ``|a| <= 1`` with ``D a >= 0`` that moves ``rows`` furthest in all, or ``None``.

    Few of many constraints bind a program in a few variables (Clarkson 1995), so it is solved on
    the rows ``near``, and again with the rows it breaks most until it breaks none. Also returns
    ``near`` with those rows, for the next program.
    """
    from scipy.optimize import linprog

    width = D.shape[1]
    while True:
        program = linprog(
            -D[rows].sum(axis=0),
            A_ub=-D[near],
            b_ub=np.zeros(len(near)),
            bounds=[(-1.0, 1.0)] * width,
            method="highs",
        )
        if program.status != 0:
            return None, near
        move = D @ program.x
        move[near] = 0.0
        broken = np.flatnonzero(move < -_PROGRAM_TOL / 100.0)
        if not len(broken):
            return program.x, near
        near = np.append(near, broken[np.argsort(move[broken])[: 2 * width]])


def _held_rows(D: NDArray, push: NDArray | None = None) -> NDArray:
    """Return a mask of rows some direction ``a`` moves strictly (``D a > 0``) with others unmoved.

    These directions form a cone whose moved rows complement the linearity (Geyer 2009,
    sec. 3.12). Iteratively solves the Konis (2007) linear program for the furthest
    direction, adding each direction into ``push`` when provided, and splits unresolved
    sets by half. Rows whose direction breaks feasibility beyond rounding are filtered
    by ``_unmoved_rows`` certificates. Rows are scaled to unit length and restricted to
    those seen by the free directions above the rank cutoff.
    """
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    n_rows, width = D.shape
    if width == 1 and n_rows:  # A single direction (or its negative) is settled by sign alone.
        alike = bool(np.all(D * D[0] > 0.0))
        if push is not None and alike:
            push += D[0]
        return np.full(n_rows, alike)
    reach = np.full(n_rows, np.inf)  # how far each held row is moved
    # 32 or fewer rows (such as an sz factor-smooth level) are solved in one LP.
    near = np.unique(np.linspace(0, n_rows - 1, max(32, 2 * width)).astype(int))
    breaks = False
    unasked = [np.arange(n_rows)] if n_rows else []
    while unasked:
        rows = unasked.pop()
        direction, near = _furthest_direction(D, rows, near)
        if direction is None:
            unasked.extend(np.array_split(rows, 2) if len(rows) > 1 else [])
            continue
        if push is not None:
            push += direction
        move = D @ direction
        breaks |= bool(np.any(move < -gamma(width) * (np.abs(D) @ np.abs(direction))))
        move = move[rows]
        moved = move > _PROGRAM_TOL
        reach[rows[moved]] = move[moved]
        if moved.all() or move.sum() <= _PROGRAM_TOL:
            continue
        unasked.extend([rows[~moved]] if moved.any() else np.array_split(rows, 2))
    held = np.isfinite(reach)
    if breaks and held.any():
        asked = np.union1d(near, np.argsort(reach, kind="stable")[:_CERTIFIED_ROWS])
        held[asked[_unmoved_rows(D[asked])]] = False
    return held


def separated_curve_support(
    raw: NDArray,
    projection: NDArray,
    lower: NDArray,
    upper: NDArray,
    inside: NDArray,
) -> tuple[NDArray, NDArray] | None:
    """The support points over which one level's curve separates, and the directions only they see.

    ``raw`` holds the level's distinct raw basis rows, ``projection`` maps scanned coefficients
    to raw ones, and ``lower`` / ``upper`` / ``inside`` say whether a point holds rows on the
    lower boundary, the upper boundary or strictly between. A point holding an interior row, or
    rows on both boundaries, anchors the curve. A direction ``h`` with ``g = raw projection h``
    zero at every anchor, ``g <= 0`` on lower-boundary points, ``g >= 0`` on upper ones and not
    zero throughout is a direction of recession (Geyer 2009, Theorem 4; Konis 2007); the points
    some such direction moves are the separated ones.

    Returns ``(separated, free)``: a mask over points and an orthonormal basis of the directions
    every other point leaves unseen (``_unseen_directions``), in which every direction of
    recession lies; ``None`` when no point separates. A point no direction in ``free`` moves is
    returned to the others, which only shrinks ``free``, so the loop ends.
    """
    anchor = inside | (lower & upper)
    edge = ~anchor & (lower | upper)
    if not np.any(edge):
        return None
    from superglm.solvers.rank import SHARED_RANK_POLICY

    rows = raw @ projection
    sign = np.where(lower, -1.0, 1.0)
    free = _unseen_directions(rows[anchor])
    # A point the free directions do not see -- its row within the rank
    # cut's angle of the anchors' span -- cannot be held; leaving it out keeps
    # the program to the ranges the anchors leave open, which is what bounds
    # its size on a covariate with many distinct values.
    norms = np.linalg.norm(rows, axis=1)
    separated = edge.copy()
    while True:
        separated &= np.linalg.norm(rows @ free, axis=1) > SHARED_RANK_POLICY.factor_rcond * norms
        if not free.shape[1] or not separated.any():
            return None
        points = np.flatnonzero(separated)
        held = _held_rows(sign[points, None] * (rows[points] @ free))
        if held.all():
            return separated, free
        separated[points[~held]] = False
        free = _unseen_directions(rows[~separated])


def continuation_basis(
    free: NDArray,
    omega: NDArray,
    omega_null: NDArray,
    projection: NDArray,
    projected_null: NDArray,
) -> NDArray | None:
    """Block coefficients whose separated part is the smooth continuation of the rest.

    ``free`` (raw coefficients, orthonormal columns) spans the curve directions only a level's
    separated rows see. The penalised likelihood keeps rising along them, so the curve is held
    where the penalty alone puts it given the rest: ``free' omega f = 0``, which reads
    ``free' omega projection h = 0`` on the block coefficients ``h`` since the level's constant
    lies in ``omega``'s null space. A ``free`` direction the penalty does not see either
    (``omega_null``) has no continuation; the block's unpenalised directions (``projected_null``)
    are then held at zero. Returns an orthonormal basis of the block coefficients left, or
    ``None`` when none is.
    """
    from superglm.solvers.rank import SHARED_RANK_POLICY

    width = projection.shape[1]
    outside = free - omega_null @ (omega_null.T @ free) if omega_null.size else free
    _, sines, vt = np.linalg.svd(outside, full_matrices=True)
    # Sines of the principal angles between span(free) and null(omega).
    n_line = free.shape[1] - int(np.count_nonzero(sines > SHARED_RANK_POLICY.factor_rcond))
    penalised = free @ vt[: free.shape[1] - n_line].T
    held = [(omega @ penalised).T @ projection]
    if n_line:
        held.append(projected_null.T)
    # Rows of the two kinds are orthogonal (projection maps projected_null
    # into omega's null space), and each kind has full row rank, so the rank
    # is known and no cut decides it.
    rank = penalised.shape[1] + (projected_null.shape[1] if n_line else 0)
    if rank >= width:
        return None
    return np.linalg.svd(np.vstack(held), full_matrices=True)[2][rank:].T


#: What a separated range's responses are, by ``SeparatedRange.boundary``.
BOUNDARY_WORDS = {
    "zero": "every response 0",
    "one": "every response 1",
    "above": "no response 0",  # Standalone zero part where every response is above 0.
    "mixed": "every response 0 or 1",
    "right-censored": "every response right-censored",
    "mixed censored": "every response 0 or right-censored",
}


def range_text(r: SeparatedRange, curve: SeparatedCurve) -> tuple[str, str]:
    """Where a separated range of ``curve`` lies and what the fit did with the curve there."""
    covariate, at = curve.covariate, curve.at
    where = at(r.low) if r.low == r.high else f"{at(r.low)} to {at(r.high)}"
    if r.held_at is not None:
        how = f"held at its value at {covariate} {at(r.held_at)}"
        if r.tapered_to is not None:
            how += f" and tapered to 1.0 at {covariate} {at(r.tapered_to)}"
    elif r.driven_to is not None:
        times = "of" if r.driven_to < 1.0 else "times"
        value = (
            f"odds {r.driven_to:.2g} {times} those" if r.odds else f"{r.driven_to:.2g} of its value"
        )
        how = f"driven to {value} at {covariate} {at(r.beside)}"
    elif r.interpolated:
        how = "held at the smooth interpolation of the curve on either side"
    else:
        how = "left to the smoothing penalty"
    return f"{covariate} {where}", how


def _span(r: SeparatedRange, curve: SeparatedCurve) -> str:
    """A separated range, its rows and what the fit did there."""
    where, how = range_text(r, curve)
    return (
        f"{where} ({r.n_rows} rows, total weight {r.weight:.4g}, "
        f"{BOUNDARY_WORDS[r.boundary]}): {how}" + ", its rows left out of the fit" * r.left_out
    )


def left_out_notes(specs: Mapping[Any, Any], driven: bool = False) -> dict[str, str]:
    """Return formatted range notes keyed by ``term`` or ``term[level]`` for left-out rows.

    When ``driven`` is true, also includes ranges where the fit drove the curve to a boundary.
    """
    notes = {}
    for name, spec in specs.items():
        for curve in getattr(spec, "_separated_curves", ()):
            told = (r for r in curve.ranges if r.left_out or driven and r.driven_to is not None)
            if spans := [_span(r, curve) for r in told]:
                level = "" if curve.level is None else f"[{curve.level}]"
                notes[f"{name}{level}"] = "; ".join(spans)
    return notes


def _curve_lines(findings: Sequence[SeparatedCurve]) -> list[str]:
    """Format one line per curve listing its ranges, row counts, and what the fit did there."""
    lines = []
    for item in findings[:_MAX_LISTED_LABELS]:
        spans = [_span(r, item) for r in item.ranges]
        note = f" ({item.note})" if item.note else ""
        level = "" if item.level is None else f", level {item.level!r}"
        lines.append(f"  {item.term!r}{level}{note}: " + "; ".join(spans))
    if len(findings) > _MAX_LISTED_LABELS:
        lines.append(f"  ... and {len(findings) - _MAX_LISTED_LABELS} more curves")
    return lines


def _boundary_text(findings: Sequence[SeparatedCurve]) -> str:
    seen = {r.boundary for item in findings for r in item.ranges}
    if seen & {"right-censored", "mixed censored"}:
        return "right-censored" if seen == {"right-censored"} else "0 or right-censored"
    if "above" in seen:
        return "above 0" if seen == {"above"} else "0 (or above 0)"
    return "0 (or 1)" if seen != {"zero"} else "0"


def format_driven_curves(
    findings: Sequence[SeparatedCurve], *, parameter_effects: bool = False
) -> str:
    """Format a warning naming each curve, its boundary-only range, and how far the fit drove it.

    Set ``parameter_effects=True`` when reporting ``SuperLSS`` parameter curves.
    """
    edge = _boundary_text(findings)
    what = "A parameter" if parameter_effects else "Predictions"
    to = "an extreme" if parameter_effects else f"almost {edge}"
    above = "" if edge == "0" and not parameter_effects else f" or above {1.0 / DRIVEN_SHARE:g}"
    remedies = {
        False: "group those values or set boundary=",
        True: "merge the level (Categorical(grouping=...)) or drop the interaction",
    }
    by_level = sorted({item.level is not None for item in findings})
    where = f"{len(findings)} {'level' if by_level == [True] else 'spline'} curve(s)"
    remedy = ", or ".join(remedies[key] for key in by_level)
    head = (
        f"{what} driven to {to} in {where}: on a range where every response is {edge}, "
        f"the curve goes below {DRIVEN_SHARE:g}{above} times the value beside it:"
    )
    tail = (
        "Smoothing, not the data, sets the curve there; do not read it as an estimate. "
        f"To avoid this, {remedy}. {SILENCED}"
    )
    return "\n".join([head, *_curve_lines(findings), tail])


def format_curve_separation(
    findings: list[SeparatedCurve], *, parameter_effects: bool = False
) -> str:
    """One plain message naming each level, the covariate range and what the fit did there.

    ``parameter_effects``: the curves are SuperLSS parameters', of a fit that refuses none.
    """
    edge = _boundary_text(findings)
    limit = (
        "The data there bound the parameter from one side only"
        if parameter_effects
        else f"The data there show the mean is near {edge} but not how near (its "
        f"maximum-likelihood value is {edge} itself)"
    )
    head = (
        f"Separation in a spline-by-factor term: {len({(f.term, f.level) for f in findings})} level(s) have a range of the "
        f"covariate where every response is {edge}. {limit}, so nothing "
        "in the data stops the level's curve heading to that limit on those rows; only its "
        "smoothing penalty does, and the rest of the curve can set that penalty weak. The "
        "fit holds the curve over each such range it can, as each line says:"
    )
    tapered = any(r.tapered_to is not None for item in findings for r in item.ranges)
    refuses = (
        ""
        if any(item.refusable for item in findings)
        else ", except on a factor base's range, which it names and does not refuse"
    )
    policy = "" if parameter_effects else f"separation='error' refuses the design{refuses}. "
    held = any(r.held_at is not None for item in findings for r in item.ranges)
    tail = (
        (
            "Past the first or last value where a level's responses vary, its curve keeps its "
            "value there, as a spline keeps its value past its training range "
            "(extrapolation='clip'), in the fit and in predict(). "
            if held
            else ""
        )
        + (
            "Up to the end of an interaction's stretch that value is tapered to 1.0 at the end, "
            "so the interaction does not step there. "
            if tapered
            else ""
        )
        + "To let the data shape these "
        "ranges, merge the level into a similar one (Categorical(grouping=...)) or drop the "
        f"interaction. {policy}{SILENCED}"
    )
    return "\n".join([head, *_curve_lines(findings), tail])
