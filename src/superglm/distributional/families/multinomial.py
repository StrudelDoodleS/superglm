"""Baseline-category multinomial family (``MultinomialLSS``) for two or more named classes.

Entry points are :class:`MultinomialLSS` and its bound-plan container
:class:`MultinomialLikelihoodPlan`.

Not here: compiled row evaluation and probability helpers live in
``superglm.distributional.kernels.multinomial``; Brier scoring and per-class
calibration live in ``superglm.distributional.checks.scores``.

Method: baseline-category logit regression with one log-link odds predictor per
non-reference class (McFadden, 1974; Agresti, 2013), fitted jointly under
``SuperLSS`` (Yee and Wild, 1996; Wood, Pya and Säfken, 2016, sec. 3);
separation checks test levels and cells class by class against the reference
(Begg and Gray, 1984) and numeric terms against all classes together.
"""

from __future__ import annotations

import json
import keyword
import re
import unicodedata
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm.distributional.families._base import array_digest, immutable
from superglm.distributional.families._compiled_rows import LawRows, NaturalDerivatives
from superglm.distributional.family import (
    COMPLETE_OBSERVATION,
    FamilyCapabilities,
    FamilyLikelihoodPlan,
    InitialParameterState,
    NaturalLikelihoodEvaluation,
    ObservationContract,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
    _validated_parameter_matrix,
)
from superglm.distributional.kernels.multinomial import (
    class_probabilities,
    evaluate_multinomial_rows,
    log_coefficient,
    multinomial_natural_derivatives,
)
from superglm.distributional.response import (
    ResponseSpec,
    _uncoerced_values,
    validated_response_array,
)
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
)
from superglm.links import Link, LogLink
from superglm.terms import TermInput

if TYPE_CHECKING:
    from superglm.distributional.binding import BoundPredictor


@dataclass(frozen=True)
class MultinomialLikelihoodPlan:
    """Bound response counts, class ordering and likelihood weights for a multinomial fit.

    ``order`` places the reference class column last, matching the row kernel;
    ``carrier`` holds each row's weighted log multinomial coefficient (0 for single labels).
    """

    weights: ResolvedLikelihoodWeights
    classes: tuple[str, ...]
    order: tuple[int, ...]
    exact_response: np.ndarray
    carrier: np.ndarray
    response_digest: str
    observation: ObservationContract = COMPLETE_OBSERVATION

    @classmethod
    def prepare(cls, weights, classes, order, response):
        response = immutable(response)
        carrier = immutable(weights.values * log_coefficient(response))
        digest = array_digest(b"MultinomialLSS/response/v1\0", response)
        return cls(weights, classes, order, response, carrier, digest)

    @property
    def counts(self) -> NDArray[np.float64]:
        return self.exact_response[:, self.order]

    @property
    def row_totals(self) -> NDArray[np.float64]:
        """Total response count in each row (1 for single-label rows, sum of class counts for count-table rows)."""
        return self.exact_response.sum(axis=1)

    @property
    def plan_identifier(self) -> str:
        return "MultinomialLSS/v1:" + json.dumps(
            (self.classes, self.order, len(self.carrier), self.response_digest, self.weights.digest)
        )

    def take(self, indices: NDArray[np.integer]) -> MultinomialLikelihoodPlan:
        weights = self.weights.take(indices)
        return self.prepare(weights, self.classes, self.order, self.exact_response[indices])


def _identifiers(labels: Sequence[str]) -> list[str]:
    """Convert class labels to unique non-keyword Python identifiers, falling back to ``class_0``, ..."""
    # Python normalises identifiers to NFKC, so a keyword argument typed as the label matches.
    labels = [unicodedata.normalize("NFKC", label) for label in labels]
    names = [re.sub(r"\W+", "_", label).strip("_") for label in labels]
    names = [n if n.isidentifier() and not keyword.iskeyword(n) else f"class_{n}" for n in names]
    if len(set(names)) == len(names) and "class_" not in names:
        return names
    return [f"class_{j}" for j in range(len(names))]


@dataclass(frozen=True)
class MultinomialLSS(NaturalDerivatives):
    """Multinomial family for a response taking one of two or more named classes.

    Declares one log-link predictor per non-reference class modelling the log
    odds against ``reference``, ``log(p_class / p_reference)``. Calling
    ``predict`` returns class probabilities in ``classes`` order summing to 1
    on every row.

    Parameters
    ----------
    classes : sequence of hashable
        Two or more class labels (for example strings, integers or booleans)
        with distinct string representations, in the column order wanted for
        ``predict`` and ``classes_``.
    reference : hashable, optional
        Class that every odds predictor is measured against; defaults to the
        first entry of ``classes``.

    Notes
    -----
    The response may be a 1D sequence of class labels or a 2D table of
    non-negative counts with one column per class (matched by stringified
    column name for DataFrames, or positionally for unnamed arrays).

    Each smoothing penalty acts on a class's log odds against ``reference``, so
    penalised fits depend on the reference class whereas unpenalised fits do not
    (most probabilities move by a fraction of a standard error, though shifts
    can reach several hundredths near a step in the data or with a small
    reference); pick a common reference present in every factor level. Sample
    weights multiply each row's log-likelihood contribution, and integer
    frequency weights match repeated rows. Complete observations only.
    """

    classes: tuple[Hashable, ...]
    reference: Any = None
    stacked_curvature_directions: ClassVar[bool] = True

    def __post_init__(self) -> None:
        plain = [c.item() if isinstance(c, np.generic) else c for c in self.classes]
        object.__setattr__(self, "classes", tuple(plain))
        if isinstance(self.reference, np.generic):
            object.__setattr__(self, "reference", self.reference.item())
        if len(plain) < 2 or len(set(map(str, plain))) != len(plain):
            raise ValueError(
                "classes must contain two or more labels with distinct string representations."
            )
        if self.reference is None:
            object.__setattr__(self, "reference", plain[0])
        elif self.reference not in plain:
            raise ValueError(
                f"reference {self.reference!r} is not in classes {self.classes}; "
                "pass one of the declared class labels."
            )
        others = [str(c) for c in self.classes if c != self.reference]
        parameters = tuple(
            ParameterSpec(
                name,
                LogLink(),
                "mean",
                ParameterSupport(lower=0.0),
                "fisher",
                label=label,
                description=f"Odds of class {label} against reference {self.reference}.",
                raising="neither",
            )
            for name, label in zip(_identifiers(others), others, strict=True)
        )
        object.__setattr__(self, "_parameters", parameters)

    @property
    def parameters(self) -> tuple[ParameterSpec, ...]:
        return cast(Any, self)._parameters

    @property
    def class_parameters(self) -> dict[Hashable, str]:
        """Map each non-reference class label to its predictor parameter name."""
        others = (c for c in self.classes if c != self.reference)
        return {c: p.name for c, p in zip(others, self.parameters, strict=True)}

    @property
    def _order(self) -> tuple[int, ...]:
        """The class columns with the reference last, as the kernel reads them."""
        at = self.classes.index(self.reference)
        return (*(j for j in range(len(self.classes)) if j != at), at)

    @property
    def response_spec(self) -> ResponseSpec:
        return ResponseSpec((len(self.classes),), tuple(map(str, self.classes)))

    @property
    def default_prediction_name(self) -> str:
        return "class_probabilities"

    @property
    def default_prediction_columns(self) -> tuple[Any, ...]:
        return self.classes

    @property
    def capabilities(self) -> FamilyCapabilities:
        return FamilyCapabilities(
            max_derivative_order=2,
            expected_information=True,
            cdf=False,
            quantile=False,
            random=False,
            response_mean=True,
        )

    def odds(
        self, class_: Hashable, *terms: TermInput, intercept: bool = True, offset: Any = None
    ) -> BoundPredictor:
        """Declare the log-odds predictor for one non-reference class against ``reference``.

        Any ``offset`` is added on the log-odds scale.
        """
        from superglm.distributional.binding import bind_predictor

        names = self.class_parameters
        if class_ not in names:
            raise ValueError(
                f"{class_!r} has no odds predictor; choose one of the non-reference classes "
                f"against {self.reference!r}: {tuple(names)}."
            )
        return bind_predictor(self, names[class_], *terms, intercept=intercept, offset=offset)

    def all_odds(self, *terms: TermInput, intercept: bool = True) -> tuple[BoundPredictor, ...]:
        """Declare the same terms for every non-reference class, each with its own coefficients and smoothing."""
        return tuple(self.odds(c, *terms, intercept=intercept) for c in self.class_parameters)

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "MultinomialLSS",
            "classes": self.classes,
            "reference": self.reference,
        }

    def response_table(self, y: object) -> object:
        """Normalise ``y`` to a count matrix: one-hot indicators for 1D labels, or the count table unchanged."""
        if isinstance(y, pd.DataFrame):
            return y.rename(columns=str)
        if getattr(y, "columns", None) is not None:
            return y
        labels = _uncoerced_values(y)
        if labels.ndim != 1:
            return labels
        codes = pd.Index(self.classes).get_indexer(pd.Index(labels))
        if (codes < 0).any():
            row = int(np.argmax(codes < 0))
            raise ValueError(
                f"Response at row {row} is {labels[row]!r}, which is not in classes "
                f"{self.classes}; replace or drop unknown and missing labels, or add the class "
                "to classes=."
            )
        return np.eye(len(self.classes))[codes]

    def response_boundaries(self, links: Sequence[Link]) -> tuple[tuple[str, ...], ...]:
        """Return ``("zero", "one")`` per log-link predictor: odds approach 0 without the class and infinity without the reference."""
        return tuple(("zero", "one") if isinstance(link, LogLink) else () for link in links)

    def predictor_counts(self, y: NDArray) -> NDArray[np.float64]:
        """Return per-row ``(class, reference)`` counts per predictor with shape ``(n, k, 2)``.

        Along the last axis, index 0 holds the predictor's own class count and index 1 holds the
        reference class count.
        """
        counts = np.asarray(y, dtype=np.float64)[:, self._order]
        return np.stack(np.broadcast_arrays(counts[:, :-1], counts[:, -1:]), axis=2)

    def predictor_responses(self, y: NDArray) -> NDArray[np.float64]:
        """Return each class's share of its own plus the reference's counts per predictor, or ``NaN`` where both are 0.

        Conditioning each non-reference class against the reference reduces level and
        cell separation checks to a binary logit per predictor (Begg and Gray, 1984).
        """
        counts = self.predictor_counts(y)
        with np.errstate(invalid="ignore"):
            return counts[..., 0] / counts.sum(axis=2)

    def _response(self, y, n) -> NDArray[np.float64]:
        response = validated_response_array(y, family=self, n_rows=n)
        if (response < 0.0).any():
            row = int(np.argmax((response < 0.0).any(axis=1)))
            raise ValueError(
                f"Class counts must be non-negative (found a negative count at row {row})."
            )
        return response

    def bind_likelihood(
        self, y: NDArray, weights: ResolvedLikelihoodWeights, observation: ObservationContract
    ) -> MultinomialLikelihoodPlan:
        if observation != COMPLETE_OBSERVATION:
            raise UnsupportedLikelihoodContractError(
                "MultinomialLSS supports complete observations only; remove truncation and "
                "censoring bounds."
            )
        response = self._response(y, len(weights.values))
        names = self.response_spec.component_names
        return MultinomialLikelihoodPlan.prepare(weights, names, self._order, response)

    def _plan(self, plan, n) -> MultinomialLikelihoodPlan:
        if (
            not isinstance(plan, MultinomialLikelihoodPlan)
            or (plan.classes, plan.order) != (self.response_spec.component_names, self._order)
            or len(plan.carrier) != n
        ):
            raise UnsupportedLikelihoodContractError(
                "MultinomialLSS requires its own bound likelihood plan"
            )
        return plan

    def validate_likelihood_plan(
        self, y: NDArray, plan: FamilyLikelihoodPlan
    ) -> NDArray[np.float64]:
        plan = self._plan(plan, len(y))
        if y is not plan.exact_response and not np.array_equal(y, plan.exact_response):
            raise UnsupportedLikelihoodContractError(
                "MultinomialLSS response differs from the bound plan's"
            )
        return plan.exact_response

    def initialize(self, y: NDArray, plan: FamilyLikelihoodPlan) -> InitialParameterState:
        plan = self._plan(plan, len(y))
        totals = plan.weights.values @ plan.counts
        absent = [self.classes[j] for j, total in zip(self._order, totals) if not total > 0.0]
        if absent:
            raise ValueError(
                f"No fitted row has class {', '.join(map(repr, absent))}, so its odds cannot be "
                "estimated; leave it out of classes=, or join it to another class."
            )
        odds = totals[:-1] / totals[-1]
        return InitialParameterState(np.broadcast_to(odds, (len(y), len(odds))).copy())

    def _law_rows(self, y: NDArray[np.float64], plan: FamilyLikelihoodPlan) -> LawRows:
        plan = self._plan(plan, len(y))
        carrier = float(np.sum(plan.carrier))
        return LawRows("multinomial", plan.counts.T, carrier, multiplier=plan.weights.values)

    def evaluate_natural(
        self, y: NDArray, theta: NDArray, plan: FamilyLikelihoodPlan, *, derivative_order: int = 2
    ) -> NaturalLikelihoodEvaluation:
        self.validate_likelihood_plan(y, plan)
        plan = cast(MultinomialLikelihoodPlan, plan)
        odds = np.asarray(theta, dtype=np.float64)
        value, score, hessian, valid = evaluate_multinomial_rows(
            plan.counts, odds, plan.weights.values, derivative_order
        )
        return NaturalLikelihoodEvaluation(
            value,
            plan.carrier,
            score if derivative_order else None,
            hessian if derivative_order == 2 else None,
            valid,
        )

    def expected_information_natural(
        self, theta: NDArray, plan: FamilyLikelihoodPlan
    ) -> NDArray[np.float64]:
        plan = self._plan(plan, len(theta))
        expected = class_probabilities(theta) * plan.counts.sum(axis=1, keepdims=True)
        # The natural Hessian is linear in the counts, so expected information is its negation at expected counts.
        return immutable(-evaluate_multinomial_rows(expected, theta, plan.weights.values)[2])

    def _natural_derivatives(
        self, theta: NDArray, plan: FamilyLikelihoodPlan, order: int
    ) -> NDArray:
        plan = self._plan(plan, len(theta))
        return multinomial_natural_derivatives(plan.counts, theta, plan.weights.values, order)

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        odds = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="MultinomialLSS"
        )
        return immutable(class_probabilities(odds)[:, np.argsort(self._order)])

    def logit_gradients(
        self, theta: NDArray, never: NDArray
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return each class's logit ``log(p / (1 - p))`` of shape ``(n, K)`` and its predictor gradients ``(n, K, K - 1)``.

        Gradients are with respect to the non-reference log-odds predictors: 1 for a class's
        own predictor and minus the other class's share of the complement otherwise.
        ``never`` (shape ``(n, K)``, reference class last) marks classes never observed in a
        row's training level, cell or numeric range; gradients for any class never observed
        there, or solely observed there, are set to ``NaN``.
        """
        table = np.column_stack((theta, np.ones(len(theta))))[:, np.argsort(self._order)]
        rest = table @ (1.0 - np.eye(len(self.classes)))
        own = list(self._order[:-1])
        slopes = -table[:, None, own] / rest[:, :, None]
        slopes[:, own, range(len(own))] = 1.0
        never = never | (never.sum(axis=1, keepdims=True) == len(own))  # one class has it all
        slopes[never[:, np.argsort(self._order)]] = np.nan
        return np.log(table / rest), slopes

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return the 0-based index in ``classes`` drawn at each uniform quantile level ``p``."""
        reached = np.cumsum(self.default_prediction(theta), axis=1)[:, :-1]
        return (np.asarray(p)[:, None] > reached).sum(axis=1).astype(np.float64)

    def labels(self, codes: NDArray) -> NDArray:
        """Map class indices back to labels in ``classes``, returning ``None`` for ``NaN`` entries."""
        missing = np.isnan(codes)
        names = np.array([*self.classes, None], dtype=object)
        return names[np.where(missing, len(self.classes), codes).astype(np.intp)]


_register_likelihood_reuse_contract(
    MultinomialLSS,
    MultinomialLikelihoodPlan,
    prepared_array_fields=("exact_response", "carrier"),
)
