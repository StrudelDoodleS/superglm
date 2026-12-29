"""Fitted splices for the editor's splice tests, from the stage-5 mock-up's generator.

Simulated data only. 3,000 training rows of a positive amount with three inputs (``age``,
``group``, ``region``): above ``U`` with a chance that rises for the young and for later groups,
a generalized Pareto excess (shape 0.30) above ``U``, a gamma body truncated at ``U`` below it.
The mock-up fits 24,000 rows; these cases shrink it for tests.

Each case function returns a :class:`SpliceCase`, cached: a test that refits or changes a splice
in place builds its own with :func:`build_case`. The rows carry integer counts with a few zero
counts on both sides of ``U``, and a few amounts exactly at ``U`` (a body amount), so the pieces'
rows differ from the frame's and from ``y >= U``.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats

import superglm as sg
from superglm import cat, s

U = 10_000.0
N = 3_000
SEED = 20261204
GROUPS = ["A", "B", "C", "D", "E", "F"]
REGIONS = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]


@dataclass(frozen=True)
class SpliceCase:
    """A fitted splice and the rows it was fitted on: ``offsets`` holds its array offsets."""

    splice: Any
    X: pd.DataFrame
    y: np.ndarray
    counts: np.ndarray
    offsets: dict[str, np.ndarray] | None = None
    censored: np.ndarray | None = None

    @property
    def train_data(self) -> tuple:
        if self.offsets is None:
            return (self.X, self.y, self.counts)
        return (self.X, self.y, self.counts, self.offsets)


def tail_term(reads: str) -> Any:
    """Return the tail term for ``group``: a categorical with ``unseen=reads`` or a random effect.

    ``"saved before"`` returns ``re("group")`` so :func:`forget_levels_elsewhere` can strip
    its cross-piece level record.
    """
    return sg.re("group") if reads == "saved before" else cat("group", unseen=reads)


def forget_levels_elsewhere(splice: Any) -> None:
    """Remove ``_levels_elsewhere`` from the tail specs to mimic a saved splice without those
    records."""
    for predictor in splice.tail_._require_fitted().compiled_predictors:
        for spec in predictor.compiled.specs.values():
            spec.__dict__.pop("_levels_elsewhere", None)


def book(n: int = N, seed: int = SEED) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The mock-up's generator at ``n`` rows: the frame, the amounts and the counts."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 86, n).astype(np.float64)
    grp = rng.choice(6, n, p=[0.22, 0.24, 0.2, 0.15, 0.11, 0.08])
    reg = rng.choice(8, n, p=[0.25, 0.18, 0.14, 0.12, 0.1, 0.09, 0.07, 0.05])
    logit_q = (
        special.logit(0.035)
        + np.array([-0.5, -0.3, 0.0, 0.25, 0.5, 0.85])[grp]
        + 0.7 * np.exp(-(age - 18) / 8.0)
        + np.array([-0.2, -0.1, 0.0, 0.0, 0.05, 0.1, 0.2, 0.3])[reg]
    )
    # The mock-up's chance above, raised so 3,000 rows hold a tail to fit.
    above = rng.uniform(size=n) < special.expit(logit_q + 1.0)
    tail_scale = np.exp(
        np.log(7_000.0)
        + np.array([-0.3, -0.15, 0.0, 0.1, 0.25, 0.45])[grp]
        + 0.35 * ((age - 50) / 35.0) ** 2
    )
    excess = stats.genpareto.rvs(0.30, scale=tail_scale, random_state=rng)
    body_mean = np.exp(
        np.log(1_800.0)
        + np.array([-0.15, -0.05, 0.0, 0.1, 0.2, 0.3])[grp]
        + 0.4 * np.exp(-(age - 18) / 10.0)
        + 0.15 * ((age - 50) / 35.0) ** 2
    )
    body_shape = 1.0 / np.array([0.7, 0.75, 0.8, 0.9, 1.0, 1.1])[grp] ** 2
    v = rng.uniform(size=n)
    body = stats.gamma.ppf(
        v * stats.gamma.cdf(U, body_shape, scale=body_mean / body_shape),
        body_shape,
        scale=body_mean / body_shape,
    )
    y = np.where(above, U + excess, body)
    below = np.flatnonzero(~above)
    y[below[:3]] = U  # an amount at the threshold belongs to the body
    counts = rng.choice([1.0, 2.0], n, p=[0.9, 0.1])
    counts[below[3:6]] = 0.0
    counts[np.flatnonzero(above)[:3]] = 0.0
    X = pd.DataFrame(
        {
            "age": age,
            "group": pd.Categorical(np.asarray(GROUPS)[grp], categories=GROUPS),
            "region": pd.Categorical(np.asarray(REGIONS)[reg], categories=REGIONS),
        }
    )
    return X, y, counts


def _fit(splice, X, y, counts, *, lambdas=None, **kwargs):
    fit = splice.fit_reml if lambdas is None else functools.partial(splice.fit, lambdas=lambdas)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(X, y, counts, **kwargs)


def _splice(method: str, body=None, **kwargs):
    family = sg.GammaLS() if body is None else body
    terms = [s("age", kind="cr", k=8), cat("group")]
    if method == "split":
        kwargs.setdefault("exceedance_terms", [*terms, cat("region")])
    second = family.parameters[1].name
    declared = getattr(family, second)(cat("group"))
    return sg.Splice(family, declared, threshold=U, terms=terms, method=method, **kwargs)


def _with_excluded_rows(X, y, counts, n: int = 1_500):
    """The book with ``n`` more rows of zero count, all at age 85 in group F and region R8, so
    that read over every row the median age and the most frequent group and region move. No
    row of zero count has an amount (it reads "not recorded"), and the column ``shift``, an
    exceedance offset, is missing on every one of them."""
    extra = pd.DataFrame(
        {
            "age": np.full(n, 85.0),
            "group": pd.Categorical(["F"] * n, categories=GROUPS),
            "region": pd.Categorical(["R8"] * n, categories=REGIONS),
        }
    )
    X = pd.concat([X, extra], ignore_index=True)
    counts = np.concatenate([counts, np.zeros(n)])
    y = np.concatenate([y, np.zeros(n)]).astype(object)
    y[counts == 0] = "not recorded"
    X["shift"] = np.where(counts > 0, np.linspace(-0.2, 0.2, len(X)), np.nan)
    return X, y, counts


# Fixed smoothing strengths for compact cases; 0.5 keeps the tail's U-shaped age curve.
_FIXED_AGE = {"body.mean:age#wiggle": 10.0, "tail.scale:age#wiggle": 0.5}
_FIXED = {
    **dict.fromkeys(("mixed_offsets", "code_compact", "offset_term", "auto_columns"), {}),
    "interaction": dict.fromkeys(
        (
            "body.mean:age#wiggle",
            "body.mean:spread#wiggle",
            "body.mean:age:spread#margin_age",
            "body.mean:age:spread#margin_spread",
        ),
        10.0,
    ),
}


def build_case(kind: str, n: int = N, *, fixed: bool = False) -> SpliceCase:
    """Fit splice case ``kind`` on ``n`` rows, by REML or at fixed smoothing when ``fixed=True``."""
    X, y, counts = book(n)
    fit = functools.partial(_fit, lambdas=_FIXED.get(kind, _FIXED_AGE) if fixed else None)
    if kind == "mixed_offsets":
        # The chance above's offset from three sources, an array, a column and an array, whose
        # sum in that order (the fit's) and the column plus the arrays' sum (opening's, with
        # the arrays replaced by their sum) differ in the last bit. The column is missing on
        # the rows of zero count, which the fit never reads.
        X = X.assign(shift=np.where(counts > 0, 0.2, np.nan))
        first, second = np.full(len(y), 0.1), np.full(len(y), -0.3)
        splice = sg.Splice(
            sg.GammaLS(),
            threshold=U,
            terms=[cat("group")],
            exceedance_offset=[first, "shift", second],
        )
        offsets = {"exceedance": first + second}
        return SpliceCase(fit(splice, X, y, counts), X, y, counts, offsets=offsets)
    if kind == "code_compact":
        # A chance above that reads an integer-coded category no other piece reads and keeps no
        # training rows (retain_fit_state=False). On the rows of positive count, an even number,
        # half the codes are 1, a fifth 3 and the rest 5: the most common is 1 and the median 2,
        # a level it never fitted.
        kept = np.flatnonzero(counts > 0)
        half = len(kept) // 2
        code = np.full(len(y), 5, dtype=np.int64)
        code[kept[:half]] = 1
        code[kept[half : half + len(kept) // 5]] = 3
        X = X.assign(code=code)
        body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
        splice = sg.Splice.from_models(
            body=sg.SuperLSS(
                body, body.mean(cat("group")), body.scale(), weight_semantics="frequency"
            ),
            tail=sg.SuperLSS(
                tail, tail.scale(cat("group")), tail.shape(), weight_semantics="frequency"
            ),
            exceedance=sg.SuperGLM(
                family="binomial",
                terms=[cat("code")],
                retain_fit_state=False,
                weight_semantics="frequency",
            ),
            threshold=U,
        )
        return SpliceCase(fit(splice, X, y, counts), X, y, counts)
    if kind in ("excluded_split", "excluded_layer"):
        X, y, counts = _with_excluded_rows(X, y, counts, n // 2)
        method = kind.removeprefix("excluded_")
        extra = {"exceedance_offset": "shift"} if method == "split" else {}
        return SpliceCase(fit(_splice(method, **extra), X, y, counts), X, y, counts)
    if kind in ("offset_term", "auto_columns"):
        # A chance above built by hand: a term on its own offset, or the spline shorthand,
        # under which SuperGLM reads every other column of X as well.
        body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
        shift = np.linspace(-0.2, 0.2, len(y))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # the spline shorthand's notice
            exceedance = (
                sg.SuperGLM(
                    family="binomial",
                    terms=[sg.OFFSET, cat("region")],
                    weight_semantics="frequency",
                )
                if kind == "offset_term"
                else sg.SuperGLM(family="binomial", splines=["age"], weight_semantics="frequency")
            )
        splice = sg.Splice.from_models(
            body=sg.SuperLSS(
                body, body.mean(cat("group")), body.scale(), weight_semantics="frequency"
            ),
            tail=sg.SuperLSS(
                tail, tail.scale(cat("group")), tail.shape(), weight_semantics="frequency"
            ),
            exceedance=exceedance,
            exceedance_offset=shift if kind == "offset_term" else None,
            threshold=U,
        )
        offsets = {"exceedance": shift} if kind == "offset_term" else None
        return SpliceCase(fit(splice, X, y, counts), X, y, counts, offsets=offsets)
    if kind in ("split", "layer"):
        return SpliceCase(fit(_splice(kind), X, y, counts), X, y, counts)
    if kind == "gg_body":
        return SpliceCase(
            fit(_splice("split", body=sg.GeneralizedGammaLSS()), X, y, counts), X, y, counts
        )
    if kind == "censored":
        censored = np.zeros(len(y), dtype=bool)
        censored[np.flatnonzero((y > U) & (counts > 0))[:5]] = True
        fitted = fit(_splice("layer"), X, y, counts, censored=censored)
        return SpliceCase(fitted, X, y, counts, censored=censored)
    if kind == "offset":
        shift = np.linspace(-0.3, 0.3, len(y))
        family = sg.GammaLS()
        splice = sg.Splice(
            family,
            family.mean(s("age", kind="cr", k=8), cat("group"), offset=shift),
            family.scale(cat("group")),
            threshold=U,
            terms=[s("age", kind="cr", k=8), cat("group")],
            method="layer",
        )
        return SpliceCase(fit(splice, X, y, counts), X, y, counts, offsets={"body.mean": shift})
    if kind == "tail_shape":
        # A tail whose shape varies with a column: its shape terms are never opened.
        tail = sg.GeneralizedParetoLSS()
        family = sg.GammaLS()
        splice = sg.Splice(
            family,
            family.scale(cat("group")),
            tail.shape(cat("group")),
            tail=tail,
            threshold=U,
            terms=[s("age", kind="cr", k=8), cat("group")],
            method="layer",
        )
        return SpliceCase(fit(splice, X, y, counts), X, y, counts)
    if kind == "interaction":
        # A body mean with a tensor interaction of two numeric columns.
        X = X.assign(spread=np.random.default_rng(5).uniform(0.0, 1.0, len(y)))
        family = sg.GammaLS()
        splice = sg.Splice(
            family,
            family.mean(s("age", k=5), s("spread", k=5), sg.ti("age", "spread")),
            threshold=U,
            terms=[cat("group")],
            method="layer",
        )
        return SpliceCase(fit(splice, X, y, counts), X, y, counts)
    raise ValueError(f"no splice case {kind!r}")


@functools.cache
def compact_case(kind: str) -> SpliceCase:
    return build_case(kind, 500, fixed=True)


compact_split_case = functools.partial(compact_case, "split")
compact_layer_case = functools.partial(compact_case, "layer")


@functools.cache
def split_case() -> SpliceCase:
    return build_case("split")


@functools.cache
def layer_case() -> SpliceCase:
    return build_case("layer")


@functools.cache
def gg_body_case() -> SpliceCase:
    return build_case("gg_body")


@functools.cache
def censored_case() -> SpliceCase:
    return build_case("censored")


@functools.cache
def offset_case() -> SpliceCase:
    return build_case("offset")
