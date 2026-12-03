"""Which claim-size body: a held-out log-score ladder and the generalized gamma map.

**The ladder.** Each candidate body is scored on held-out rows by the
logarithmic score of its predictive law, read under the rows' truncation or
censoring (a truncated law is a law, so the score stays strictly proper:
Gneiting and Raftery 2007, *JASA* 102(477)). The rungs are ranked by their mean
score, and each is set against the best by the paired mean of its per-row
differences, with that mean's standard error (Diebold and Mariano 1995,
*JBES* 13(3); out of sample, Vuong's 1989 *Econometrica* 57(2) statistic for
non-nested models). A gap ``d`` per row reads as a geometric-mean density
ratio: a held-out claim is ``exp(-d)`` times as likely under the rung as under
the best, so ``1 - exp(-d)`` less likely. The comparison assumes independent
rows and needs no nesting between the bodies.

**The map.** Prentice's (1974, *Biometrika* 61(3)) generalized gamma, in
``GeneralizedGammaLSS``'s coordinates, has spread ``sigma`` (the ``scale``
parameter, on the link ``log(sigma - scale_floor)``) and shape ``Q`` (the
``shape`` parameter, identity link) in both its mean and its location form.
Its named special cases are lines on the ``(sigma, Q)`` plane (Cox, Chu,
Schneider and Munoz 2007, *Stat. Med.* 26(23)): ``Q = 0`` the log-normal,
``Q = 1`` the Weibull and ``Q = sigma`` the gamma. The map reports where the
fit sits: ``sigma`` and ``Q`` at each distinct point the rows reach, Wald
intervals from the delta method on the fit's Bayesian coefficient covariance
(Wood 2017, *Generalized Additive Models*, 2nd ed., section 6.10; Marra and
Wood 2012, *Scand. J. Stat.* 39(1) on its coverage), and the Wald distance of
``Q`` from each line. These intervals are not the profile-likelihood region
of the nested tests; they agree with it when the likelihood is close to
quadratic, which a body of thousands of claims usually is.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.distributional._common import json_floats, json_number, readonly_float
from superglm.distributional.families.generalized_gamma import GeneralizedGammaLSS
from superglm.distributional.observation import BoundPair, CensoredRows
from superglm.distributional.posterior import CovarianceKind, posterior_covariance
from superglm.distributional.prediction_design import map_design_blocks
from superglm.evaluation._moments import PairedUnits, paired_summary
from superglm.evaluation.bounded import fitted_model, paired_bounded_scores


def _normal_quantile(level: float) -> float:
    value = float(level)
    if not 0.0 < value < 1.0:
        raise ValueError(f"level must lie strictly between 0 and 1, not {level!r}")
    return NormalDist().inv_cdf(0.5 + 0.5 * value)


# --------------------------------------------------------------------------
# The ladder
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LadderRung:
    """One body on the ladder: its mean held-out log score and its gap to the best.

    ``gap`` is the paired mean of ``score(rung) - score(best)`` per row (zero for
    the best), with standard error ``se``, the ``level`` interval
    ``[lower, upper]`` and ``t = gap / se``. ``relative_likelihood`` is
    ``exp(-gap)``: a held-out claim is that many times as likely under this rung
    as under the best, on the geometric mean. ``converged`` and ``edf`` are the
    rung's own fit's.
    """

    name: str
    family: str
    mean_score: float
    gap: float
    se: float
    lower: float
    upper: float
    t: float
    relative_likelihood: float
    converged: bool
    edf: float

    @property
    def less_likely(self) -> float:
        """The share by which a held-out claim is less likely than under the best."""
        return 1.0 - self.relative_likelihood

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "mean_score": json_number(self.mean_score),
            "gap": json_number(self.gap),
            "se": json_number(self.se),
            "lower": json_number(self.lower),
            "upper": json_number(self.upper),
            "t": json_number(self.t),
            "relative_likelihood": json_number(self.relative_likelihood),
            "less_likely": json_number(self.less_likely),
            "converged": bool(self.converged),
            "edf": json_number(self.edf),
        }


@dataclass(frozen=True)
class ScoreLadder:
    """Bodies ranked by their mean held-out log score, the best first.

    ``n_observations`` counts the rows scored (replications counted under
    frequency weights). ``bounded`` says whether the rows were read under
    truncation or censoring. ``to_frame()`` gives one row per rung.
    """

    rungs: tuple[LadderRung, ...]
    level: float
    n_observations: int
    bounded: bool
    score: str = "log"
    kind: str = "score_ladder"
    schema_version: int = 1

    @property
    def best(self) -> str:
        """The name of the rung with the lowest mean score."""
        return self.rungs[0].name

    def to_frame(self) -> pd.DataFrame:
        """One row per rung, best first, indexed by rung name."""
        columns = [field.name for field in fields(LadderRung)]
        frame = pd.DataFrame(
            [[getattr(rung, name) for name in columns] for rung in self.rungs], columns=columns
        )
        frame["less_likely"] = [rung.less_likely for rung in self.rungs]
        return frame.set_index("name")

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "score": self.score,
            "level": self.level,
            "n_observations": self.n_observations,
            "bounded": self.bounded,
            "best": self.best,
            "rungs": [rung.to_json() for rung in self.rungs],
        }


def score_ladder(
    models: Mapping[str, Any],
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, Mapping[str, NDArray]] | None = None,
    level: float = 0.95,
) -> ScoreLadder:
    """Rank fitted bodies by their mean log score on the same held-out rows.

    Every rung is scored on the same rows by ``-log`` of its predictive law,
    read under the rows' ``truncation`` and ``censored`` bounds as
    ``SuperLSS.fit`` reads them: a truncated row by its density over the
    probability of its window, a censored row by the probability of its
    interval. The rung with the lowest mean is the best, and each other rung's
    gap to it is the paired mean of their per-row differences, with its
    standard error, a normal ``level`` interval and ``t`` (Diebold and Mariano
    1995; Vuong 1989, out of sample). A rung whose interval reaches zero is tied
    with the best on these rows. The bodies need not be nested or of one family.

    Score held-out rows: on the rows a body was fitted to, its score is
    optimistic by about its effective degrees of freedom over the row count,
    which favours the more flexible bodies.

    Parameters
    ----------
    models : mapping of str to SuperLSS
        The fitted bodies, keyed by the name each rung is reported under.
    X : DataFrame
        The held-out rows, with every column any rung reads.
    y : array
        The held-out response.
    truncation : (lower, upper), optional
        The window the rows were recorded in; ``None`` for an open side.
    censored : array, optional
        Per-row censoring flags, as in ``SuperLSS.fit``.
    sample_weight : array, optional
        Read under the rungs' declared weight semantics.
    offsets : mapping of str to mapping, optional
        Each rung's predictor offsets, keyed by rung name.
    level : float, default=0.95
        The level of each gap's interval.

    Returns
    -------
    ScoreLadder
        The rungs, best first.

    Raises
    ------
    ValueError
        With fewer than two rungs, or when a rung fitted on truncated or
        censored rows is given rows without bounds (pass
        ``truncation=(None, None)`` for rows from a complete source).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import superglm as sg
    >>> rng = np.random.default_rng(0)
    >>> claims = rng.lognormal(7.5, 0.9, 4000)
    >>> claims = claims[claims <= 25_000]
    >>> X = pd.DataFrame({"one": np.zeros(len(claims))})
    >>> train, test = slice(0, 2000), slice(2000, None)
    >>> window = (None, 25_000)
    >>> bodies = {}
    >>> for name, family in {"log-normal": sg.LogNormalLS(), "gamma": sg.GammaLS()}.items():
    ...     model = sg.SuperLSS(family, family.mean(), family.scale())
    ...     bodies[name] = model.fit(X[train], claims[train], truncation=window)
    >>> ladder = sg.score_ladder(bodies, X[test], claims[test], truncation=window)
    >>> ladder.best
    'log-normal'
    >>> list(ladder.to_frame().columns[:4])
    ['family', 'mean_score', 'gap', 'se']
    """
    entries = list(models.items())
    if len(entries) < 2:
        raise ValueError("a ladder needs at least two fitted bodies, keyed by name")
    names = [str(name) for name, _ in entries]
    if len(set(names)) != len(names):
        raise ValueError("rung names must be distinct as strings")
    critical = _normal_quantile(level)
    per_rung = {} if offsets is None else dict(offsets)
    unknown = sorted(set(map(str, per_rung)) - set(names))
    if unknown:
        raise ValueError(f"offsets name rungs that are not on the ladder: {unknown}")
    fitted = [
        fitted_model(model, f"rung {name!r}")
        for name, (_, model) in zip(names, entries, strict=True)
    ]
    scored, mass = paired_bounded_scores(
        [
            (f"rung {name!r}", model, per_rung.get(name))
            for name, model in zip(names, fitted, strict=True)
        ],
        X,
        y,
        truncation=truncation,
        censored=censored,
        sample_weight=sample_weight,
    )
    units = PairedUnits(mass, mass)
    means = [paired_summary(score.values, units)["mean_diff"] for score in scored]
    order = sorted(range(len(names)), key=lambda index: means[index])
    best = scored[order[0]].values
    rungs = []
    for index in order:
        summary = paired_summary(scored[index].values - best, units)
        gap, se = summary["mean_diff"], summary["se"]
        result = fitted[index].fitted_result
        rungs.append(
            LadderRung(
                name=names[index],
                family=type(fitted[index].family).__name__,
                mean_score=float(means[index]),
                gap=float(gap),
                se=float(se),
                lower=float(gap - critical * se),
                upper=float(gap + critical * se),
                t=float(summary["t"]),
                relative_likelihood=float(np.exp(-gap)),
                converged=bool(result.converged),
                edf=float(result.total_effective_df),
            )
        )
    return ScoreLadder(
        rungs=tuple(rungs),
        level=float(level),
        n_observations=int(np.sum(mass, dtype=np.float64)),
        bounded=truncation is not None or censored is not None,
    )


# --------------------------------------------------------------------------
# The generalized gamma map
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class NamedLawLine:
    """A named special case of the generalized gamma, as a line on the ``(sigma, Q)`` map.

    ``z`` is the Wald distance of ``Q`` from the line at each map point:
    ``Q / se(Q)`` for ``Q = 0``, ``(Q - 1) / se(Q)`` for ``Q = 1`` and
    ``(Q - sigma) / se(Q - sigma)`` for ``Q = sigma``, the last with the
    covariance of ``sigma`` and ``Q``. ``rows_inside`` counts the rows at whose
    point the line lies inside the map's ``level`` interval.
    """

    name: str
    rule: str
    z: NDArray[np.float64]
    rows_inside: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "z", readonly_float(self.z))
        object.__setattr__(self, "rows_inside", int(self.rows_inside))

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rule": self.rule,
            "z": json_floats(self.z),
            "rows_inside": self.rows_inside,
        }


@dataclass(frozen=True)
class GGMap:
    """Where a generalized gamma fit sits on the ``(sigma, Q)`` plane.

    One entry per distinct ``(sigma, Q)`` point the rows reach, in increasing
    ``sigma``: ``rows`` counts the rows at each point, ``sigma`` and ``q`` are
    the fitted spread and shape there, and ``[q_lower, q_upper]`` and
    ``[sigma_lower, sigma_upper]`` their ``level`` Wald intervals by the delta
    method. ``lines`` are the log-normal, Weibull and gamma lines with the Wald
    distance of ``Q`` from each. ``covariance`` names the coefficient
    covariance read (``"fixed"`` or ``"corrected"``).
    """

    sigma: NDArray[np.float64]
    q: NDArray[np.float64]
    q_lower: NDArray[np.float64]
    q_upper: NDArray[np.float64]
    sigma_lower: NDArray[np.float64]
    sigma_upper: NDArray[np.float64]
    rows: NDArray[np.int64]
    lines: tuple[NamedLawLine, ...]
    level: float
    parametrisation: str
    covariance: str
    kind: str = "gg_map"
    schema_version: int = 1

    def __post_init__(self) -> None:
        for name in ("sigma", "q", "q_lower", "q_upper", "sigma_lower", "sigma_upper"):
            object.__setattr__(self, name, readonly_float(getattr(self, name)))
        counts = np.array(self.rows, dtype=np.int64, copy=True)
        counts.setflags(write=False)
        object.__setattr__(self, "rows", counts)

    @property
    def n_rows(self) -> int:
        """The number of rows the map was read over."""
        return int(np.sum(self.rows))

    def line(self, name: str) -> NamedLawLine:
        """The named-law line called ``name`` (``"log-normal"``, ``"Weibull"`` or ``"gamma"``)."""
        for line in self.lines:
            if line.name == name:
                return line
        raise KeyError(f"no line named {name!r}; the map has {[ln.name for ln in self.lines]}")

    def to_frame(self) -> pd.DataFrame:
        """One row per map point, with each line's Wald distance as ``z_<name>``."""
        frame = pd.DataFrame(
            {
                "rows": self.rows,
                "sigma": self.sigma,
                "sigma_lower": self.sigma_lower,
                "sigma_upper": self.sigma_upper,
                "q": self.q,
                "q_lower": self.q_lower,
                "q_upper": self.q_upper,
            }
        )
        for line in self.lines:
            frame[f"z_{line.name}"] = line.z
        return frame

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "level": self.level,
            "parametrisation": self.parametrisation,
            "covariance": self.covariance,
            "n_rows": self.n_rows,
            "rows": [int(count) for count in self.rows],
            "sigma": json_floats(self.sigma),
            "sigma_lower": json_floats(self.sigma_lower),
            "sigma_upper": json_floats(self.sigma_upper),
            "q": json_floats(self.q),
            "q_lower": json_floats(self.q_lower),
            "q_upper": json_floats(self.q_upper),
            "lines": [line.to_json() for line in self.lines],
        }


def _link_variances(
    fitted: Any, frame: EagerFrame, covariance: CovarianceKind
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``var(eta_sigma)``, ``var(eta_Q)`` and their covariance per row, from the design rows.

    With ``x`` and ``z`` a row of the scale and shape designs and ``V`` the
    coefficient covariance, these are ``x' V_ss x``, ``z' V_qq z`` and
    ``z' V_qs x``, formed a block of rows at a time.
    """
    matrix = posterior_covariance(fitted, kind=covariance)
    states = {state.name: state for state in fitted.layout.predictors}
    scale, shape = states["scale"].coefficient_slice, states["shape"].coefficient_slice
    blocks = (matrix[scale, scale], matrix[shape, shape], matrix[shape, scale])
    out = np.empty((3, len(frame)), dtype=np.float64)

    def quadratic_forms(rows: slice, local: dict[str, NDArray]) -> None:
        x, z = local["scale"], local["shape"]
        out[0, rows] = np.einsum("ij,ij->i", x @ blocks[0], x)
        out[1, rows] = np.einsum("ij,ij->i", z @ blocks[1], z)
        out[2, rows] = np.einsum("ij,ij->i", z @ blocks[2], x)

    map_design_blocks(
        frame, fitted.compiled_predictors, fitted.layout, quadratic_forms, blas_one_thread=True
    )
    return np.maximum(out[0], 0.0), np.maximum(out[1], 0.0), out[2]


def _wald_distance(values: NDArray[np.float64], errors: NDArray[np.float64]) -> NDArray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return values / errors


def gg_map(
    model: Any,
    X: FrameLike | EagerFrame | None = None,
    *,
    offsets: Mapping[str, NDArray] | None = None,
    level: float = 0.95,
    covariance: CovarianceKind = "fixed",
) -> GGMap:
    """Place a generalized gamma fit on the ``(sigma, Q)`` map of its named special cases.

    Prentice's generalized gamma (``GeneralizedGammaLSS``) has spread ``sigma``
    (its ``scale`` parameter) and shape ``Q`` (its ``shape`` parameter) in both
    its mean and location forms; ``Q = 0`` is the log-normal, ``Q = 1`` the
    Weibull and ``Q = sigma`` the gamma (Cox, Chu, Schneider and Munoz 2007).
    The map reads ``sigma`` and ``Q`` over the rows, which reach one point when
    both are intercept-only and one per distinct value when either has terms.
    Each point carries Wald intervals for ``sigma`` and ``Q`` by the delta
    method on the coefficient covariance, and each named law the Wald distance
    of ``Q`` from its line. A line inside ``Q``'s interval is a law the data do
    not rule out at that point; the likelihood-ratio test against the law fitted
    in its own right is the sharper check.

    Parameters
    ----------
    model : SuperLSS
        A fitted ``GeneralizedGammaLSS`` model.
    X : DataFrame, optional
        The rows to read ``sigma`` and ``Q`` over; the training rows by default.
    offsets : mapping, optional
        Predictor offsets for ``X``, as in ``predict_parameters``.
    level : float, default=0.95
        The level of the Wald intervals.
    covariance : {"fixed", "corrected"}, default="fixed"
        The coefficient covariance, as in ``SuperLSS.predict_link``.

    Returns
    -------
    GGMap

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import superglm as sg
    >>> rng = np.random.default_rng(1)
    >>> claims = 2500.0 * rng.weibull(1.0 / 0.6, 3000)  # a Weibull body: Q = 1, sigma = 0.6
    >>> X = pd.DataFrame({"one": np.zeros(len(claims))})
    >>> family = sg.GeneralizedGammaLSS()
    >>> model = sg.SuperLSS(family, family.mean(), family.scale(), family.shape()).fit(X, claims)
    >>> body = sg.gg_map(model)
    >>> int(body.rows[0]), bool(body.q_lower[0] < 1.0 < body.q_upper[0])
    (3000, True)
    >>> body.line("Weibull").rows_inside
    3000
    """
    critical = _normal_quantile(level)
    if covariance not in ("fixed", "corrected"):
        raise ValueError("covariance must be 'fixed' or 'corrected'")
    fitted = fitted_model(model, "the model")
    family = fitted.family
    if not isinstance(family, GeneralizedGammaLSS):
        raise TypeError(
            f"gg_map reads a generalized gamma fit (GeneralizedGammaLSS); this model's family is "
            f"{type(family).__name__}. Fit the generalized gamma to the same rows to place them"
        )
    if X is None:
        X = getattr(model, "_training_frame", None)
        if X is None:
            raise ValueError(
                "this model keeps no training rows (it was loaded from a file or fitted with "
                "retain_rows=False); pass the rows to read sigma and Q over as X"
            )
    hand_edit_warning = getattr(model, "_warn_if_hand_edited", None)
    if hand_edit_warning is not None:
        hand_edit_warning()
    frame = as_eager_frame(X)
    if len(frame) == 0:
        raise ValueError("gg_map needs at least one row to read sigma and Q over")
    states = {state.name: state for state in fitted.layout.predictors}
    eta = fitted.predict_eta(frame, offsets=offsets)
    scale_eta = eta[:, states["scale"].parameter_index]
    shape_eta = eta[:, states["shape"].parameter_index]
    sigma = np.asarray(states["scale"].link.inverse(scale_eta), dtype=np.float64)
    q = np.asarray(states["shape"].link.inverse(shape_eta), dtype=np.float64)
    points, first, counts = np.unique(
        np.column_stack((sigma, q)), axis=0, return_index=True, return_counts=True
    )
    var_scale, var_shape, cross = _link_variances(fitted, frame.take_rows(first), covariance)
    d_sigma = np.asarray(states["scale"].link.deriv_inverse(scale_eta[first]), dtype=np.float64)
    d_q = np.asarray(states["shape"].link.deriv_inverse(shape_eta[first]), dtype=np.float64)
    sigma_se = np.abs(d_sigma) * np.sqrt(var_scale)
    q_se = np.abs(d_q) * np.sqrt(var_shape)
    gap_se = np.sqrt(
        np.maximum(
            q_se * q_se + sigma_se * sigma_se - 2.0 * d_q * d_sigma * cross,
            0.0,
        )
    )
    point_sigma, point_q = points[:, 0], points[:, 1]
    lines = []
    for name, rule, distance, error in (
        ("log-normal", "Q = 0", point_q, q_se),
        ("Weibull", "Q = 1", point_q - 1.0, q_se),
        ("gamma", "Q = sigma", point_q - point_sigma, gap_se),
    ):
        z = _wald_distance(distance, error)
        inside = np.abs(z) <= critical
        lines.append(NamedLawLine(name, rule, z, int(np.sum(counts[inside]))))
    return GGMap(
        sigma=point_sigma,
        q=point_q,
        q_lower=point_q - critical * q_se,
        q_upper=point_q + critical * q_se,
        sigma_lower=point_sigma - critical * sigma_se,
        sigma_upper=point_sigma + critical * sigma_se,
        rows=counts,
        lines=tuple(lines),
        level=float(level),
        parametrisation=str(family.parametrisation),
        covariance=str(covariance),
    )


__all__ = ["GGMap", "LadderRung", "NamedLawLine", "ScoreLadder", "gg_map", "score_ladder"]
