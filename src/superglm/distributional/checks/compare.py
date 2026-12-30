"""Paired comparison of two fitted distributional models, and the Murphy diagram.

Per-row score differences give the paired mean, standard error and ``t``
(rows are conditionally independent; frequency weights replicate). The Murphy
diagram (Ehm, Gneiting, Jordan and Krueger 2016, *JRSS B* 78(3)) shows where
one model wins: every consistent quantile score mixes the elementary scores

    S_alpha^eta(x, y) = (1 - alpha) 1{y <= eta < x} + alpha 1{x <= eta < y},

so mean elementary scores against ``eta`` decompose the pinball loss over the
outcome scale.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.distributional._common import json_number

# Kept importable from here, where the Murphy grid used it before it moved.
from superglm.distributional.checks._aggregate import _replicated_quantiles  # noqa: F401
from superglm.distributional.checks.scores import (
    _retained_crps,
    _retained_log_score,
    _row_law,
    _scoring_rows,
    _ScoringRows,
)
from superglm.distributional.family import DistributionFunctionFamily, family_label
from superglm.distributional.response import (
    ResponseSpec,
    require_scalar_response,
    response_spec,
)
from superglm.distributional.weights import (
    LikelihoodWeightError,
    UnsupportedLikelihoodContractError,
    WeightContract,
    resolve_likelihood_weights,
)
from superglm.evaluation._law import _refuse_lss_outside_support, mixed_measures_note

# The Murphy diagram lives with the other mean tools; these names stay importable from here.
from superglm.evaluation._moments import PairedUnits, paired_summary
from superglm.evaluation.murphy import (
    MurphyPayload,
    _default_thresholds,
    _murphy_diagram,
    murphy_diagram,
)
from superglm.evaluation.paired import SWEEP_POWERS, _heavy_note, _sweep
from superglm.features.missing import grouped

ScoreName = Literal["log", "crps"]


@dataclass(frozen=True)
class Comparison:
    """A paired score comparison, overall and optionally by segment.

    ``overall`` holds ``mean_diff`` (``score(a) - score(b)``: below zero favours ``a``),
    ``se``, ``t`` and ``n`` (rows, frequency weights counted); ``by_segment`` the same per
    segment. With ``clusters`` the standard errors are the cluster-robust CV1 and ``t`` reads
    on ``clusters["df"] = G - 1`` degrees of freedom; ``clusters`` holds ``by`` (the column,
    or ``None`` for labels), ``groups`` (``G``), ``df`` and ``p`` (two-sided). ``averaged`` is
    ``"per_row"`` (the log score and CRPS, one mean over rows) or ``"per_unit_weight"`` (a
    mean score, ``sum w L / sum w``), and ``unit`` says what one unit of weight is.
    ``power_sweep`` lists, for Tweedie powers from 1 to 2 and the squared error, each
    deviance difference (``power``, ``score``, ``mean_diff``, ``se``, ``t``, ``defined``,
    ``heavy_tail``, ``note``). ``notes`` are sentences a reader needs, such as a heavy tail
    under which the standard error and bands are unreliable.
    """

    score: str
    overall: Mapping[str, float]
    by_segment: pd.DataFrame | None
    murphy: MurphyPayload | None
    averaged: str = "per_row"
    clusters: Mapping[str, Any] | None = None
    power_sweep: tuple[Mapping[str, Any], ...] | None = None
    notes: tuple[str, ...] = ()
    unit: str = "per row"
    kind: str = "comparison"
    schema_version: int = 1

    def to_json(self) -> dict[str, Any]:
        segments = None
        if self.by_segment is not None:
            segments = [
                {
                    "segment": str(label),
                    "n": int(row["n"]),
                    "mean_diff": json_number(row["mean_diff"]),
                    "se": json_number(row["se"]),
                    "t": json_number(row["t"]),
                }
                for label, row in self.by_segment.iterrows()
            ]
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "score": self.score,
            "overall": {
                "mean_diff": json_number(self.overall["mean_diff"]),
                "se": json_number(self.overall["se"]),
                "t": json_number(self.overall["t"]),
                "n": int(self.overall["n"]),
            },
            "by_segment": segments,
            "murphy": None if self.murphy is None else self.murphy.to_json(),
            "averaged": str(self.averaged),
            "unit": str(self.unit),
            "clusters": None if self.clusters is None else _json_mapping(self.clusters),
            "power_sweep": None
            if self.power_sweep is None
            else [_json_mapping(entry) for entry in self.power_sweep],
            "notes": [str(note) for note in self.notes],
        }


def _json_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
    """One JSON object: numbers finite or ``None``, everything else as given."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, bool) or value is None or isinstance(value, str):
            out[str(key)] = value
        elif isinstance(value, int | np.integer):
            out[str(key)] = int(value)
        else:
            out[str(key)] = json_number(value)
    return out


def _paired_summary(
    differences: NDArray[np.float64], aggregation_mass: NDArray[np.float64] | None = None
) -> dict[str, float]:
    """Replication-correct mean, paired standard error and ``t``."""
    values = np.asarray(differences, dtype=np.float64)
    mass = (
        np.ones(values.size, dtype=np.float64)
        if aggregation_mass is None
        else np.asarray(aggregation_mass, dtype=np.float64)
    )
    if mass.shape != values.shape:
        raise ValueError("aggregation mass must give one value per score difference")
    if not np.all(np.isfinite(values)):
        raise ValueError("paired score differences must be finite and representable")
    count = int(np.sum(mass, dtype=np.float64))
    if count >= 2 and np.all(values == values[0]):
        # Preserve constant inputs before normalization can round or overflow.
        return {"mean_diff": float(values[0]), "se": 0.0, "t": float("nan"), "n": count}
    probability = mass / count if count else mass
    mean = float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        if count:
            # Normalize scores too: even a convex dot product can round past
            # maxfloat. Enforce its mathematical bounds before restoring units.
            scale = float(np.max(np.abs(values))) or 1.0
            scaled = values / scale
            average = np.clip(np.dot(probability, scaled), np.min(scaled), np.max(scaled))
            mean = float(np.clip(scale * average, np.min(values), np.max(values)))
    if count and not np.isfinite(mean):
        raise ValueError("paired mean must be finite and representable")
    if count < 2:
        # One row carries no within-sample spread, so it certifies no difference.
        return {"mean_diff": mean, "se": float("nan"), "t": float("nan"), "n": count}
    # Scale the centered norm before squaring, and divide out the replication
    # count before restoring units. Even the subtraction can overflow for
    # opposite extreme scores, in which case center in scaled units instead.
    with np.errstate(over="ignore", invalid="ignore"):
        centered = values - mean
    if np.all(np.isfinite(centered)):
        scale = float(np.max(np.abs(centered)))
        centered = centered / scale if scale else centered
    else:
        scale = float(np.max(np.abs(values)))
        centered = values / scale - mean / scale
    with np.errstate(over="ignore", invalid="ignore"):
        error = float(
            scale * (np.linalg.norm(np.sqrt(probability) * centered) / np.sqrt(count - 1))
        )
    ratio = mean / error if error > 0.0 else float("nan")
    if not np.isfinite(error) or (error > 0.0 and not np.isfinite(ratio)):
        raise ValueError("paired standard error and t must be finite and representable")
    return {"mean_diff": mean, "se": error, "t": float(ratio), "n": count}


def response_mismatch(a: ResponseSpec, b: ResponseSpec, y: Any) -> str | None:
    """Why two laws would read different outcomes from one ``y``, or ``None`` when they read
    the same one.

    A joint response pairs only laws of the same components, and a ``y`` without column
    names gives its columns to each law in that law's own component order, so only laws of
    one order read it as the same outcome.
    """
    if not (a.shape or b.shape):
        return None
    if a.shape != b.shape or set(a.component_names) != set(b.component_names):
        return "joint log comparison requires the same component set"
    if getattr(y, "columns", None) is None and a.component_names != b.component_names:
        return "positional comparison requires matching component order"
    return None


def _segment_labels(
    by: str | Sequence[Any] | NDArray, frame: EagerFrame, n_observations: int
) -> NDArray:
    if isinstance(by, str):
        if by not in frame.columns:
            raise ValueError(f"unknown segment column {by!r}")
        labels = np.asarray(frame.column_array(by))
    else:
        labels = np.asarray(by)
    if labels.ndim != 1 or len(labels) != n_observations:
        raise ValueError("the comparison needs one segment label per row")
    return labels


def _segment_table(
    labels: NDArray,
    differences: NDArray[np.float64],
    aggregation_mass: NDArray[np.float64],
) -> pd.DataFrame:
    codes, names = grouped(pd.Series(labels))
    segments = pd.DataFrame({"difference": differences, "mass": aggregation_mass}).groupby(codes)
    rows = [
        {
            "segment": name,
            **_paired_summary(group["difference"].to_numpy(), group["mass"].to_numpy()),
        }
        for name, (_, group) in zip(names, segments, strict=True)
    ]
    table = pd.DataFrame(rows).set_index("segment")
    return table[["n", "mean_diff", "se", "t"]]


def _row_scores(
    fitted: Any,
    rows: _ScoringRows,
    which: str,
    n_nodes: int,
) -> NDArray[np.float64]:
    if which == "log":
        # Family likelihoods already compress frequency rows.  Divide back to
        # one replicated observation before the paired summary applies mass.
        return _retained_log_score(fitted, rows) / rows.aggregation_mass
    return _retained_crps(fitted, rows, method="auto", n_nodes=n_nodes)


def _quantile_family(fitted: Any) -> Any:
    """Return the family, refusing one that cannot answer a quantile."""
    family = fitted.family
    if not isinstance(family, DistributionFunctionFamily):
        raise NotImplementedError(
            "a Murphy diagram needs a family with a quantile function; this one has none"
        )
    return family


def _quantiles_at(
    fitted: Any, rows: _ScoringRows, levels: Sequence[float]
) -> list[NDArray[np.float64]]:
    """Each level's quantile per retained row, from the parameters predicted once."""
    family = _row_law(fitted, rows)
    theta = np.asarray(
        fitted._predict_parameters_resolved(rows.frame, rows.offsets), dtype=np.float64
    )
    return [
        np.asarray(
            family.quantile(np.full(len(theta), float(level), dtype=np.float64), theta),
            dtype=np.float64,
        )
        for level in levels
    ]


def _level_quantiles(fitted: Any, rows: _ScoringRows, level: float) -> NDArray[np.float64]:
    return _quantiles_at(fitted, rows, (level,))[0]


def compare_models(
    a_fitted: Any,
    b_fitted: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    which: ScoreName = "log",
    by: str | Sequence[Any] | NDArray | None = None,
    murphy_quantile: float | None = None,
    thresholds: NDArray | None = None,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    a_offsets: Mapping[str, NDArray] | None = None,
    b_offsets: Mapping[str, NDArray] | None = None,
    n_nodes: int = 64,
    clusters: str | Sequence[Any] | NDArray | None = None,
    murphy: Literal["mean"] | None = None,
    alpha: float = 0.05,
    seed: int = 42,
    exposure: NDArray | None = None,
) -> Comparison:
    """Compare two fits on the same rows by their per-row score differences.

    The difference is ``score(a) - score(b)``, so a negative mean favours
    ``a``; the families may differ. ``offsets`` is shared shorthand;
    ``a_offsets`` and ``b_offsets`` give each candidate its own mapping (mixing
    the forms is refused). Non-unit ``sample_weight`` requires both to declare
    the same weight semantics; zero-weight rows are omitted. ``by`` segments
    the difference (a column of ``X`` or labels). ``murphy_quantile`` adds the
    Murphy diagram at that level over ``thresholds`` (default: a grid over the
    pooled outcomes and forecasts). ``murphy="mean"`` adds the mean Murphy
    diagram of the two predicted means instead, per unit of sample weight, with
    its sup-t band. ``clusters`` (a column of ``X`` or labels, such as a policy
    key over repeated years) makes every standard error cluster-robust, read on
    ``G - 1`` degrees of freedom, the Murphy diagram's included. ``alpha`` and ``seed``
    set either diagram's sup-t band: one minus its level, and its Gaussian draws.
    ``exposure`` reads the mean diagram per unit of each row's exposure, as
    :func:`superglm.compare` reads a count model fitted with ``offset=log(e)``.
    """
    if which not in ("log", "crps"):
        raise ValueError(f"unknown score {which!r}; compare_models scores 'log' or 'crps'")
    if exposure is not None and murphy != "mean":
        raise ValueError(
            "exposure= reads predicted means per unit of exposure, which only the mean Murphy "
            "diagram does; the log score, CRPS and quantile diagram read each row's whole "
            "outcome, so pass exposure= with murphy='mean' or leave it out"
        )
    if murphy is not None and murphy != "mean":
        raise ValueError(f"unknown Murphy diagram {murphy!r}; murphy= takes 'mean'")
    if murphy is not None and murphy_quantile is not None:
        raise ValueError(
            "a comparison carries one Murphy diagram: pass murphy='mean' or murphy_quantile=, "
            "not both"
        )
    if offsets is not None and (a_offsets is not None or b_offsets is not None):
        raise ValueError("cannot mix shared offsets with candidate-specific a_offsets or b_offsets")
    candidate_offsets = (offsets, offsets) if offsets is not None else (a_offsets, b_offsets)
    frame = as_eager_frame(X)
    n_observations = len(frame)
    mismatch = response_mismatch(response_spec(a_fitted.family), response_spec(b_fitted.family), y)
    if mismatch is not None:
        raise ValueError(mismatch)
    if which == "crps":
        for fitted in (a_fitted, b_fitted):
            require_scalar_response(fitted.family, "CRPS comparison")
    if murphy_quantile is not None:
        # Refuse a Murphy diagram before scoring rather than after: the scores
        # are the expensive half and a missing quantile function is known now.
        for fitted in (a_fitted, b_fitted):
            require_scalar_response(fitted.family, "Murphy diagram")
            _quantile_family(fitted)

    declared_semantics = tuple(
        fitted.fit_state.weight_contract.semantics for fitted in (a_fitted, b_fitted)
    )
    if declared_semantics[0] != declared_semantics[1] and sample_weight is not None:
        # Inspect against the permissive prior contract before either candidate
        # can reject a fractional value merely because it declares frequency
        # semantics.  Invalid vectors still reach the ordinary weight validator.
        try:
            supplied = resolve_likelihood_weights(
                sample_weight,
                n_observations=n_observations,
                contract=WeightContract("prior"),
            )
        except LikelihoodWeightError:
            pass
        else:
            if not supplied.provenance.all_unit:
                raise UnsupportedLikelihoodContractError(
                    "non-unit comparison weights require candidates with the same weight semantics"
                )

    rows = [
        _scoring_rows(
            fitted,
            frame,
            y,
            sample_weight=sample_weight,
            offsets=fitted_offsets,
        )
        for fitted, fitted_offsets in zip((a_fitted, b_fitted), candidate_offsets, strict=True)
    ]
    if declared_semantics[0] != declared_semantics[1] and not all(
        row.resolved.provenance.all_unit for row in rows
    ):
        raise UnsupportedLikelihoodContractError(
            "non-unit comparison weights require candidates with the same weight semantics"
        )
    if not np.array_equal(rows[0].positions, rows[1].positions):  # pragma: no cover
        raise RuntimeError("candidate weight resolution retained different comparison rows")
    aggregation_mass = rows[0].aggregation_mass
    if not np.array_equal(aggregation_mass, rows[1].aggregation_mass):  # pragma: no cover
        raise RuntimeError("candidate weight resolution assigned different aggregation mass")

    for fitted, fitted_rows in zip((a_fitted, b_fitted), rows, strict=True):
        if not response_spec(fitted.family).shape:
            _refuse_lss_outside_support(fitted.family, fitted_rows)

    scores = [
        _row_scores(fitted, fitted_rows, which, n_nodes)
        for fitted, fitted_rows in zip((a_fitted, b_fitted), rows, strict=True)
    ]
    for label, values in zip(("a", "b"), scores, strict=True):
        unusable = int(np.count_nonzero(~np.isfinite(values)))
        if unusable:
            raise ValueError(
                f"model {label} scored {unusable} of {len(rows[0].positions)} rows non-finite under "
                f"the {which!r} score; a paired mean over those rows would not be a comparison"
            )
    differences = scores[0] - scores[1]

    semantics = rows[0].resolved.provenance.contract.semantics
    observation_mass = (
        aggregation_mass if semantics == "frequency" else np.ones_like(aggregation_mass)
    )
    case_weighted = semantics == "case"
    cluster_labels = None
    if clusters is not None:
        cluster_labels = _segment_labels(clusters, frame, n_observations)[rows[0].positions]
        if np.any(pd.isna(cluster_labels)):
            raise ValueError("cluster labels must not be missing")
    segments = None
    if by is not None:
        labels = _segment_labels(by, frame, n_observations)[rows[0].positions]
        segments = (
            _segment_table(labels, differences, aggregation_mass)
            if cluster_labels is None and not case_weighted
            else _clustered_segment_table(
                labels, differences, aggregation_mass, cluster_labels, observation_mass
            )
        )
    diagram = sweep = None
    if murphy == "mean":
        diagram, sweep = _mean_murphy(
            (a_fitted, b_fitted),
            rows,
            observation_mass,
            cluster_labels,
            thresholds,
            exposure,
            alpha=float(alpha),
            seed=int(seed),
        )
    if murphy_quantile is not None:
        level = float(murphy_quantile)
        a_quantiles = _level_quantiles(a_fitted, rows[0], level)
        b_quantiles = _level_quantiles(b_fitted, rows[1], level)
        retained_response = rows[0].response
        grid = (
            _default_thresholds(
                retained_response,
                a_quantiles,
                b_quantiles,
                aggregation_mass=aggregation_mass,
                continuous_weights=case_weighted,
            )
            if thresholds is None
            else np.asarray(thresholds, dtype=np.float64)
        )
        diagram = _murphy_diagram(
            a_quantiles,
            b_quantiles,
            retained_response,
            level=level,
            thresholds=grid,
            aggregation_mass=aggregation_mass,
            observation_mass=observation_mass if case_weighted else None,
            clusters=cluster_labels,
            alpha=float(alpha),
            seed=int(seed),
        )

    cluster_record = None
    if cluster_labels is None and not case_weighted:
        overall = _paired_summary(differences, aggregation_mass)
    else:
        summary = paired_summary(
            differences, PairedUnits(aggregation_mass, observation_mass, cluster_labels)
        )
        overall = {key: summary[key] for key in ("mean_diff", "se", "t", "n")}
        if cluster_labels is not None:
            cluster_record = {
                "by": clusters if isinstance(clusters, str) else None,
                "groups": summary["df"] + 1,
                "df": summary["df"],
                "p": summary["p"],
            }
    families = [a_fitted.family, b_fitted.family]
    notes = mixed_measures_note(families, rows[0]) if which == "log" else ()
    units = PairedUnits(aggregation_mass, observation_mass)
    heavy = _heavy_note(differences - overall["mean_diff"], units, which)
    return Comparison(
        score=str(which),
        overall=overall,
        by_segment=segments,
        murphy=diagram,
        clusters=cluster_record,
        power_sweep=sweep,
        notes=notes if heavy is None else (*notes, heavy),
    )


def _clustered_segment_table(
    labels: NDArray,
    differences: NDArray[np.float64],
    aggregation_mass: NDArray[np.float64],
    cluster_labels: NDArray | None,
    observation_mass: NDArray[np.float64] | None = None,
) -> pd.DataFrame:
    """Each segment's paired summary with HC1 or cluster-robust standard errors within it."""
    obs = aggregation_mass if observation_mass is None else observation_mass
    codes, segment_names = grouped(pd.Series(labels))
    rows = []
    for code, name in enumerate(segment_names):
        inside = codes == code
        summary = paired_summary(
            differences[inside],
            PairedUnits(
                aggregation_mass[inside],
                obs[inside],
                None if cluster_labels is None else cluster_labels[inside],
            ),
        )
        rows.append({"segment": name, **summary})
    table = pd.DataFrame(rows).set_index("segment")
    return table[["n", "mean_diff", "se", "t"]]


def _mean_murphy(
    fitted: tuple[Any, Any],
    rows: list[_ScoringRows],
    aggregation_mass: NDArray[np.float64],
    cluster_labels: NDArray | None,
    thresholds: NDArray | None,
    exposure: NDArray | None,
    *,
    alpha: float,
    seed: int,
) -> tuple[MurphyPayload, tuple[dict[str, Any], ...]]:
    """Return the mean Murphy diagram and Tweedie power sweep for two distributional fits.

    Means and outcomes are scored per unit of prior weight or per observation under
    frequency weights, and per unit of ``exposure`` when supplied.
    """
    from superglm.distributional.family import DefaultPredictionFamily, no_mean
    from superglm.evaluation.forecast import _exposure, _unit
    from superglm.evaluation.murphy import (
        _COUNT_MURPHY_POINTS,
        _DEFAULT_MURPHY_POINTS,
        default_mean_grid,
        mean_murphy_diagram,
    )

    means = []
    for model, model_rows in zip(fitted, rows, strict=True):
        family = model.family
        require_scalar_response(family, "mean Murphy diagram")
        if not isinstance(family, DefaultPredictionFamily):
            raise ValueError(
                f"{family_label(family)} {no_mean(family)}, so it has no mean Murphy diagram; "
                "compare quantiles with murphy_quantile= instead"
            )
        theta = np.asarray(
            model._predict_parameters_resolved(model_rows.frame, model_rows.offsets),
            dtype=np.float64,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            mean = np.asarray(family.default_prediction(theta), dtype=np.float64)
        if not np.all(np.isfinite(mean)):
            raise ValueError(
                "a model predicts no finite mean on some rows, so its mean Murphy diagram does "
                "not exist; compare quantiles with murphy_quantile= instead"
            )
        means.append(mean)
    weight = np.asarray(rows[0].resolved.values, dtype=np.float64)
    counts = rows[0].response
    response = counts
    positions = rows[0].positions
    exposed = _exposure(exposure, rows[0].n_observations, positions)
    if exposed is not None:
        scale = exposed[positions]
        means = [mean / scale for mean in means]
        response = counts / scale
        weight = weight * scale
    grid = thresholds
    if grid is None:
        count_data = np.all(counts == np.round(counts)) and np.all(counts >= 0.0)
        points = _COUNT_MURPHY_POINTS if count_data else _DEFAULT_MURPHY_POINTS
        grid = default_mean_grid(means[0], means[1], weight, points)
    unit = _unit(not rows[0].resolved.provenance.all_unit, exposed is not None)
    units = PairedUnits(weight, aggregation_mass, cluster_labels)
    diagram = mean_murphy_diagram(
        means[0],
        means[1],
        response,
        units,
        thresholds=np.asarray(grid, dtype=np.float64),
        unit=unit,
        alpha=alpha,
        seed=seed,
    )
    return diagram, _sweep(means[0], means[1], response, units, SWEEP_POWERS)


__all__ = [
    "Comparison",
    "MurphyPayload",
    "compare_models",
    "murphy_diagram",
]
