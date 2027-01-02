"""Fit and inspect distributional models with one predictor per parameter."""

from __future__ import annotations

import copy
import importlib
import math
import operator
import pickle
import warnings
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from superglm._blas_threads import solver_blas_threads
from superglm._experimental import warn_experimental
from superglm._fit_gate import fit_record
from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._lambda_box import LAMBDA_CEILING, bound_warning_message
from superglm._parallel import fit_pool
from superglm._warn import warn_caller, warn_left_out
from superglm.diagnostics.convergence import (
    ConvergenceWarning,
    lss_nonconvergence_message,
)
from superglm.diagnostics.fit_report import FitDiagnosticReport
from superglm.diagnostics.separation import disclosure_scope
from superglm.distributional._common import json_number, row_index
from superglm.distributional.binding import (
    BoundPredictor,
    ParameterInput,
    _snapshot_family,
    keyword_predictors,
    resolve_predictors,
)
from superglm.distributional.checks.binned import (
    BinnedCheck,
    BinnedCheck2D,
    binned_check,
    binned_check_2d,
)
from superglm.distributional.checks.calibration import (
    ActualExpected,
    CalibrationPayload,
    actual_expected_check,
    calibration_payload,
)
from superglm.distributional.checks.compare import Comparison
from superglm.distributional.checks.pit import PITPayload, pit_payload
from superglm.distributional.checks.qq import QQPayload, qq_payload
from superglm.distributional.checks.scores import class_calibration, score_table
from superglm.distributional.checks.worm import WormPayload, worm_payload
from superglm.distributional.family import (
    ClassFamily,
    DistributionalFamily,
    ExpectedInformationFamily,
    ParameterSpec,
    VectorDefaultPredictionFamily,
    _validated_complete_fit_configuration,
    family_label,
    validate_family,
)
from superglm.distributional.fit_diagnostics import (
    diagnose_distributional_fit,
    smoothing_identification_counts,
)
from superglm.distributional.free_levels import (
    LSSFreeLevels,
    check_lss_free_levels,
    clone_lss_free_levels,
    lss_free_level_replacements,
    without_lss_smoothing,
)
from superglm.distributional.model import (
    DenseDistributionalModel,
    _clone_predictor_templates,
    fit_dense_distributional,
)
from superglm.distributional.observation import BoundPair, CensoredRows
from superglm.distributional.posterior import (
    CovarianceChoice,
    PosteriorDraws,
    Quantity,
    _resolved_posterior_covariance,
    link_standard_errors,
    mean_interval,
    posterior_bounds,
    posterior_draws,
    posterior_predictive,
)
from superglm.distributional.predictor import Predictor
from superglm.distributional.rebuild import clone_with_replaced_terms, fit_settings, replay_fit
from superglm.distributional.residuals import ResidualKind, ResidualSet, compute_residuals
from superglm.distributional.response import require_scalar_response, unvalidated_response
from superglm.distributional.results.endpoint_evidence import EFSConvergenceReason
from superglm.distributional.results.fit import DistributionalFitResult
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.revision import (
    EditedCoefficientsWarning,
    ShapeRepairedWarning,
    revised_model,
)
from superglm.distributional.row_law import DistributionCurve, model_curve
from superglm.distributional.separation import (
    validate_separation_policy,
    warn_on_separated_prediction,
)
from superglm.distributional.shape_repair import repaired_model
from superglm.distributional.shared_noise import second_maximum_note
from superglm.distributional.surfaces import (
    DensityFan,
    Portfolio,
    RiskCurves,
    Spread,
    density_fan,
    parameter_spread,
    portfolio,
    risk_curves,
)
from superglm.distributional.telemetry import CurvatureTelemetry
from superglm.distributional.terms import (
    ParameterTermEffect,
    TermTest,
    _compiled_spec,
    _prepare_term_effect,
    _term_effect_from_covariance,
    found_change_points,
    repair_covering,
    repaired_terms,
    term_effect,
    term_test,
)
from superglm.distributional.timing import FitPhaseRecorder, FitPhaseSnapshot
from superglm.distributional.weights import (
    WeightContract,
    resolve_likelihood_weights,
)
from superglm.evaluation.reliability import MeanReliability
from superglm.features._change_point_rows import change_points_of
from superglm.features.categorical import unseen_routing_quiet
from superglm.features.change_point import ChangePoint, FoundChangePoint
from superglm.features.free_levels import FitProgress
from superglm.links import Link, resolve_link
from superglm.reml.identified import (
    SmoothingIdentificationWarning,
    smoothing_identification_note,
)
from superglm.terms import check_column_texts, resolve_label

if TYPE_CHECKING:
    from superglm.inference._sandwich_core import SandwichCovariance
    from superglm.inference.explanation import Explanation
    from superglm.inference.report import Report


@dataclass(frozen=True)
class SuperLSSTrainingTelemetry:
    """Immutable fit-scale telemetry available without retained training arrays."""

    model_type: str
    family: str
    parameter_names: tuple[str, ...]
    curvature_policy: str
    n_observations: int
    predictor_dimensions: Mapping[str, int]
    total_dimension: int
    curvature_channels: int
    discrete: bool
    n_bins: int | Mapping[str, int] | None
    inner_iterations: int
    smoothing_iterations: int
    smoothing_convergence_reason: EFSConvergenceReason | None
    smoothing_certified: bool | None
    smoothing_unresolved_upper_bound: tuple[str, ...] | None
    converged: bool
    rank: int
    backtracking_steps: int
    curvature: CurvatureTelemetry
    execution_backend_identifier: str = "distributional-dense-v1"
    resolved_chunk_size: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "predictor_dimensions",
            MappingProxyType(dict(self.predictor_dimensions)),
        )
        if isinstance(self.n_bins, Mapping):
            object.__setattr__(self, "n_bins", MappingProxyType(dict(self.n_bins)))


@dataclass(frozen=True)
class _LinkDefaults:
    default_link: str | Link


def _predictor_error(
    parameters: tuple[ParameterSpec, ...],
    predictors: tuple[Predictor, ...],
) -> None:
    expected = tuple(parameter.name for parameter in parameters)
    actual = tuple(predictor.name for predictor in predictors)
    duplicates = sorted({name for name in actual if actual.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate predictor name: {', '.join(duplicates)}")
    unknown = tuple(name for name in actual if name not in expected)
    if unknown:
        raise ValueError(f"unknown predictor name: {', '.join(unknown)}")
    missing = tuple(name for name in expected if name not in actual)
    if missing:
        raise ValueError(f"missing predictor name: {', '.join(missing)}")
    if actual != expected:
        raise ValueError(f"predictor order must match family order {expected}; got {actual}")


def _validate_link_support(parameter: ParameterSpec, predictor: Predictor) -> None:
    from superglm.links import declared_eta_domain, interior_eta

    try:
        link = (
            parameter.default_link
            if predictor.link is None and isinstance(parameter.default_link, Link)
            else resolve_link(
                predictor.link,
                cast(Any, _LinkDefaults(parameter.default_link)),
            )
        )
        eta = np.array([-20.0, -2.0, 0.0, 2.0, 20.0])
        domain = declared_eta_domain(link)
        if domain is not None:
            low, high = domain
            eta = eta[(eta > low) & (eta < high)]
            if eta.size == 0:
                eta = np.array([interior_eta(link)], dtype=np.float64)
        with np.errstate(all="ignore"):
            values = np.asarray(link.inverse(eta), dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"link for predictor {predictor.name!r} is incompatible") from exc
    if values.shape != eta.shape or not np.all(parameter.support.contains(values)):
        raise ValueError(f"link for predictor {predictor.name!r} is incompatible with its support")


def _owned_predictors(
    family: DistributionalFamily,
    predictors: Sequence[Predictor],
) -> tuple[Predictor, ...]:
    parameters = validate_family(family)
    _validated_complete_fit_configuration(family)
    if isinstance(predictors, str | bytes) or not isinstance(predictors, Sequence):
        raise TypeError("predictors must be an ordered sequence of Predictor values")
    values = tuple(predictors)
    if not values or not all(isinstance(predictor, Predictor) for predictor in values):
        raise TypeError("predictors must contain only Predictor values")
    _predictor_error(parameters, values)
    # Results name a term by its label's text, and every predictor's terms share
    # one namespace, so one text may not name two different labels. A factor
    # smooth reads its two columns without terms of their own, so they count too.
    check_column_texts(
        label
        for predictor in values
        for label in (
            *predictor.features,
            *(
                parent
                for spec in predictor.interaction_specs.values()
                for parent in spec.parent_names
            ),
        )
    )
    for parameter, predictor in zip(parameters, values, strict=True):
        _validate_link_support(parameter, predictor)
    return _clone_predictor_templates(values)


def _coefficient_curvature(
    family: DistributionalFamily,
    requested: object,
) -> Literal["fisher", "observed"]:
    """Return the coefficient-curvature policy for the dense solve.

    Every family is solved with the observed Hessian unless Fisher scoring is
    requested, and a request needs the expected-information capability.  The
    fallback is unchanged and lives in the solver: a materially indefinite
    terminal penalized observed Hessian falls back to penalized expected
    information when the family supplies it, and otherwise to the nearest
    positive semidefinite curvature.  The fit is not refused, and
    ``result_.warnings`` records each fallback it discloses.
    """
    if requested not in ("observed", "fisher"):
        raise ValueError("coefficient_curvature must be 'observed' or 'fisher'")
    if requested == "fisher" and not isinstance(family, ExpectedInformationFamily):
        raise ValueError(
            "coefficient_curvature='fisher' requires a family with expected information capability"
        )
    return cast(Literal["fisher", "observed"], requested)


def _positive_n_bins(value: Any, *, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a positive integer") from exc
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(result)


def _restore_superlss(cls: type[SuperLSS], state: bytes) -> SuperLSS:
    """Rebuild a pickled ``SuperLSS`` from the state ``__reduce__`` wrote."""
    model = cls.__new__(cls)
    model.__dict__.update(pickle.loads(state))
    return model


def _names_a_column(covariate: object, frame: EagerFrame) -> bool:
    """Whether ``covariate`` is a column label of ``frame`` rather than a row of values."""
    if isinstance(covariate, np.ndarray | pd.Series | list):
        return False
    try:
        return covariate in frame.columns
    except TypeError:
        return False


def _owned_n_bins(value: int | Mapping[str, int]) -> int | Mapping[str, int]:
    if isinstance(value, Mapping):
        # Keyed by column label: any label a predictor's term takes, as in SuperGLM.
        result: dict[str, int] = {}
        for name, count in value.items():
            result[name] = _positive_n_bins(count, name=f"n_bins[{name!r}]")
        return MappingProxyType(result)
    return _positive_n_bins(value, name="n_bins")


#: Renderer module and figure names of each engine, imported only when asked
#: for, so ``plotly`` is never a requirement of importing this module.
_RENDERERS = {
    "matplotlib": (
        "superglm.plotting.distributional",
        {
            "diagnostics": "plot_diagnostics_figure",
            "term_grid": "plot_term_grid",
            "distribution": "plot_distribution_curve",
            "mean_excess": "plot_mean_excess_figure",
            "threshold_stability": "plot_threshold_stability_figure",
        },
    ),
    "plotly": (
        "superglm.plotting.distributional_plotly",
        {
            "diagnostics": "plotly_diagnostics_figure",
            "term_grid": "plotly_term_grid",
            "distribution": "plotly_distribution_curve",
            "mean_excess": "plotly_mean_excess_figure",
            "threshold_stability": "plotly_threshold_stability_figure",
        },
    ),
}

#: Payload names :meth:`SuperLSS.plot_data` knows, each the JSON form of one builder.
_PLOT_DATA_KINDS = (
    "qq",
    "worm",
    "pit",
    "binned",
    "actual_expected",
    "calibration",
    "scores",
    "comparison",
    "term",
    "risk_curves",
    "density_fan",
    "spread",
    "portfolio",
    "distribution",
)


def _renderer(engine: str, figure: str) -> Any:
    """Return one renderer of one engine, importing that engine only now."""
    if engine not in _RENDERERS:
        raise ValueError(f"engine must be 'matplotlib' or 'plotly', not {engine!r}")
    module_name, names = _RENDERERS[engine]
    return getattr(importlib.import_module(module_name), names[figure])


class _RemovedMethod:
    """A removed method: reading it, from the class or an instance, raises with what to use instead."""

    def __init__(self, message: str) -> None:
        self.message = message

    def __get__(self, instance: object, owner: type | None = None) -> Any:
        raise AttributeError(self.message)


def warn_bounds_unread(
    fitted: DenseDistributionalModel,
    method: str,
    *,
    stacklevel: int | None,
    takes_bounds: bool,
    subject: str,
    remedy: str | None = None,
) -> None:
    """Warn when ``fitted`` had bounded rows and ``method`` reads every row as complete.

    ``stacklevel`` counts from the caller's frame, as if the caller warned itself, and
    ``None`` warns at the first frame outside superglm; ``remedy`` replaces the advice
    ``takes_bounds`` picks.
    """
    state = fitted.fit_state
    if state.truncated_row_count + state.censored_row_count == 0:
        return
    if remedy is None:
        remedy = (
            "pass the same truncation= and censored= for training rows"
            if takes_bounds
            else "it does not take truncation= or censored= yet, so read its training-row "
            "result with that in mind"
        )
    message = (
        f"{subject} was fitted with {state.truncated_row_count} truncated and "
        f"{state.censored_row_count} censored rows, and {method} reads every row it is "
        f"given as complete; {remedy} (rows from a complete source need nothing)"
    )
    if stacklevel is None:
        warn_caller(message)
    else:
        warnings.warn(message, UserWarning, stacklevel=stacklevel + 1)


class SuperLSS:
    """Fit several parameters of a response distribution jointly.

    Pass a family, then each modelled parameter as a keyword mapped to its
    terms. For example, a Gaussian model has ``location`` for its conditional
    mean and ``scale`` for its standard deviation. Each parameter can use its
    own linear terms, smooths, categorical effects and offsets. Any parameter
    left out is estimated as a constant across all rows.

    Parameters
    ----------
    family : DistributionalFamily
        Response family, passed as the first positional argument.
    *predictors : BoundPredictor
        Declarations built by helpers on this same ``family`` instance (such
        as ``family.location(s("age"), link="log")``) or
        :func:`bind_predictor`, in any order. A helper is needed only for
        ``link=`` or ``intercept=False``, or for a parameter whose name
        matches a ``SuperLSS`` option.
    **parameters : term, list of terms, mapping, or BoundPredictor
        Terms for a family parameter under its name, as in
        ``mean=[s("age"), cat("region"), offset("log_cover")]``. Accepts one
        term, a list or tuple of terms, a ``{column: spec}`` mapping, or a
        ``BoundPredictor`` for that parameter. A bare column name declares a
        numeric linear term. An empty list estimates an intercept only, as
        does leaving the parameter out. Each parameter may be given at most
        once (by keyword or position), and at least one must be given.
    weight_semantics : {"prior", "frequency", "case"}, default="prior"
        Meaning of ``sample_weight`` during fitting and scoring. Prior
        weights enter the observation law of a reproductive exponential
        dispersion model (dispersion ``phi / w``); frequency weights count
        literal integer replications; case weights form the weighted
        log-likelihood ``sum w_i log f(y_i | x_i)`` on unit single-observation
        row laws with arbitrary nonnegative real weights (rescale positive case
        weights to mean 1 so ``sum(w) = n_pos`` when using REML smoothing or
        model-based Hessian standard errors). Families not closed under
        arithmetic averaging accept ``"prior"`` only at unit weights; the
        exception is :class:`StudentTLSS`, which treats a prior weight ``w`` as
        known relative precision (dividing ``scale`` by ``sqrt(w)``), not as an
        average of ``w`` Student-t readings.
    discrete : bool, default=False
        Use grouped marginal designs and row chunks during fitting. This can
        reduce design memory, but it does not make fitting out of core.
    n_bins : int or mapping of str to int, default=256
        Bin count for discrete fitting, shared by all features or supplied
        by feature name. Check sensitivity to the grid for your data.
    separation : {"warn", "error", "ignore"}, default="warn"
        How to handle categorical levels, crossed cells, ``OrderedCategorical``
        specials and ``Numeric`` values whose responses sit on a boundary the
        family declares for a predictor. Also applies to the ``mean`` predictor
        of a count ``Hurdle`` under ``parametrisation="base"`` (the default for
        count bases) when every positive count is 1.
    coefficient_curvature : {"observed", "fisher"}, default="observed"
        Curvature used for coefficient updates. ``"fisher"`` requires a
        family that supplies expected information and complete (non-truncated,
        non-censored) observations.
    cluster : hashable, optional
        Name of the column in ``X`` identifying clusters of rows that share
        noise, such as a date or site, read only at fit time (never by
        ``predict``). With ``cluster`` set, ``fit_reml`` adjusts smoothing in
        every parameter to match the cluster-level noise, and standard errors,
        confidence bands, tests and joint intervals rest on the number of
        clusters rather than rows. ``fit`` adjusts inference only.
    horizon : int, optional
        Number of consecutive distinct sorted labels of ``cluster`` covered by
        each response, such as ``21`` for a 21-day return. For a spread
        parameter, set ``horizon`` to cover the duration of volatility spells
        as well as response overlap. Requires ``cluster``.

    Notes
    -----
    Construction copies the family configuration and predictor declarations.
    Fitting one model does not fit the family or another model constructed
    from it. Use ``fit_reml`` to estimate coefficients and smoothing
    parameters, or ``fit`` to hold smoothing parameters fixed.

    ``predict`` returns the conditional mean for the built-in families.
    ``predict_parameters`` returns every fitted distribution parameter, and
    ``predict_link`` returns their linear predictors. Result columns use
    family parameter names. In particular, Tweedie's ``mu``, ``phi`` and
    ``p`` helpers produce ``mean``, ``dispersion`` and ``power`` columns.

    See Also
    --------
    GaussianLS : Gaussian location and standard deviation.
    StudentTLSS : Any finite response with occasional extreme values, modelling mean, scale and degrees of freedom.
    BoxCoxTLSS : Positive measurements for centile curves: location (median), scale, Box-Cox power and degrees of freedom.
    GammaLS : Positive responses with mean and coefficient of variation.
    BetaLSS : Shares in (0, 1) with mean, precision and optional point masses at 0 and 1.
    GammaMixtureLSS : Positive responses from two unobserved gamma groups, parametrised by overall mean.
    GB2LSS : Positive responses with power-law lower and upper tails, extending ``GeneralizedGammaLSS``.
    SHASHLSS : Real-line responses with location (median), scale, skew and tail.
    TweedieLSS : Nonnegative responses with mean, dispersion and power.
    ZIP, ZINB, ZIT : Zero-inflated Poisson, negative binomial and Tweedie families,
        with an ``extra_zero`` predictor or tied to the mean (``tied=True``).
    Hurdle : Zero-probability predictor paired with a positive-outcome or truncated-count law.
    bind_predictor : Declare predictors for a custom family.

    Examples
    --------
    Declare a Gaussian model whose mean varies with age and region, with
    constant standard deviation:

    >>> from superglm import GaussianLS, SuperLSS, cat, s
    >>> model = SuperLSS(
    ...     GaussianLS(), location=[s("age", kind="cr", k=8), cat("region")]
    ... )
    >>> tuple(p.name for p in model.predictors)
    ('location', 'scale')

    The model is ready for ``model.fit_reml(X, y)``. The fit and prediction
    frames must contain the declared columns.
    """

    # The keywords of the last fit() or fit_reml() call; see `rebuild.fit_settings`.
    _fit_settings: Mapping[str, Any] | None = None
    # All smoothing strengths supplied to the splice for this piece, including absent levels.
    _given_lambdas: Mapping[str, float] | None = None
    # The last fit's alternate (``compare_free_levels``); a model saved before it has none.
    _free_levels_model: SuperLSS | None = None
    # Class defaults so pickled models without cluster attributes unpickle cleanly.
    _cluster: Hashable | None = None
    _horizon: int | None = None

    def __init__(
        self,
        family: DistributionalFamily,
        /,
        *predictors: BoundPredictor,
        weight_semantics: Literal["prior", "frequency", "case"] = "prior",
        discrete: bool = False,
        n_bins: int | Mapping[str, int] = 256,
        separation: Literal["warn", "error", "ignore"] = "warn",
        coefficient_curvature: Literal["observed", "fisher"] = "observed",
        cluster: Hashable | None = None,
        horizon: int | None = None,
        **parameters: ParameterInput,
    ) -> None:
        options = {
            "weight_semantics": weight_semantics,
            "discrete": discrete,
            "n_bins": n_bins,
            "separation": separation,
            "coefficient_curvature": coefficient_curvature,
            "cluster": cluster,
            "horizon": horizon,
        }
        predictors = (*predictors, *keyword_predictors(family, parameters, options, predictors))
        if not isinstance(discrete, bool):
            raise TypeError("discrete must be bool")
        self._separation = validate_separation_policy(separation)
        self._family, templates = resolve_predictors(family, predictors)
        self._predictors = _owned_predictors(self._family, templates)
        self._coefficient_curvature = _coefficient_curvature(self._family, coefficient_curvature)
        self._weight_contract = WeightContract(semantics=weight_semantics)
        if cluster is not None or horizon is not None:
            from superglm.model.cluster_ops import validate_cluster

            self._cluster, self._horizon = validate_cluster(cluster, horizon)
        self._discrete = discrete
        self._n_bins = _owned_n_bins(n_bins)
        self._model: DenseDistributionalModel | None = None
        self._fit_phase_snapshot: FitPhaseSnapshot | None = None
        # The term grids sweep one covariate over its training range with the
        # others held at their training centre, so they need the frame the fit
        # saw.  It is kept by reference, not copied, and pickling does not
        # carry it: a restored model is given one through ``X_train=``.
        self._training_frame: FrameLike | EagerFrame | None = None

    to_bytes = _RemovedMethod(
        "SuperLSS.to_bytes() was removed. Save a fitted model with "
        "joblib.dump(model, path) and load it with joblib.load(path)."
    )
    from_bytes = _RemovedMethod(
        "SuperLSS.from_bytes() was removed. To convert a file that to_bytes() wrote, "
        "load it with superglm 0.41 and save it again with joblib.dump(model, path); "
        "load it afterwards with joblib.load(path)."
    )

    def __reduce__(self) -> tuple[Any, tuple[type[SuperLSS], bytes]]:
        """Pickle (and so joblib) through the distributional pickler.

        The model keeps its configuration in read-only mappings, which the
        standard pickler refuses; ``pickle_state`` carries them. The
        training frame stays out: it is the caller's data, every column and
        row of it, and a restored model takes ``X_train=``.
        """
        from superglm.distributional.serialization import pickle_state

        if (
            self._model is not None
        ):  # Compute score spread before dropping retained training rows on save.
            self._model.fit_state.know_spread(self._model.family)
        state = {**self.__dict__, "_training_frame": None}
        return _restore_superlss, (type(self), pickle_state(state))

    def __deepcopy__(self, memo: dict[int, Any]) -> SuperLSS:
        """A deep copy that keeps the training frame, by reference as the model does."""
        _, (cls, state) = self.__reduce__()
        copied = _restore_superlss(cls, state)
        copied._training_frame = self._training_frame
        if self._free_levels_model is not None and copied._free_levels_model is not None:
            copied._free_levels_model._training_frame = self._free_levels_model._training_frame
        memo[id(self)] = copied
        return copied

    def __copy__(self) -> SuperLSS:
        """A shallow copy, sharing every member, as ``copy.copy`` gives other objects."""
        copied = type(self).__new__(type(self))
        copied.__dict__.update(self.__dict__)
        return copied

    @property
    def family(self) -> DistributionalFamily:
        """Return an independent copy of the model's family configuration."""
        return _snapshot_family(self._family)

    @property
    def weight_semantics(self) -> str:
        """Return what a ``sample_weight`` entry says about a row.

        ``"prior"`` (the default, as on the scalar path) reads a weight as how
        precisely that row was measured; ``"frequency"`` reads it as how many
        identical rows it stands for.  The contract decides whether learned
        geometry -- knot placement, discretized bins -- follows weight mass or
        physical rows.
        """
        return self._weight_contract.semantics

    @property
    def separation(self) -> str:
        """Return the build-time policy for separated levels, values and cells.

        A ``Categorical`` level, ``CategoricalInteraction`` cell,
        ``OrderedCategorical`` special value or ``Numeric`` value (lying on one
        side of the single value with off-boundary responses) whose training
        rows all sit on a response boundary declared by the family for that
        predictor has no finite effect (in a predictor without an intercept,
        value ``0`` is excluded). ``"warn"`` (the default) names separated
        levels and values after a complete-response fit, ``"error"`` raises
        ``SeparationError`` at build time, and ``"ignore"`` skips the scan.
        """
        return self._separation

    @property
    def coefficient_curvature(self) -> str:
        """Return the curvature the dense coefficient solve is asked to use.

        ``"observed"`` (the default) is Newton's method on the observed Hessian
        for every family; ``"fisher"`` requests Fisher scoring and requires a
        family with expected information and complete (non-truncated,
        non-censored) observations.  Under either policy a materially
        indefinite terminal penalized observed Hessian falls back to penalized
        expected information when the family supplies it, and otherwise to the
        nearest positive semidefinite curvature; the fit is not refused, and
        ``result_.warnings`` records each fallback it discloses.
        """
        return self._coefficient_curvature

    @property
    def predictors(self) -> tuple[Predictor, ...]:
        """Return independent predictor templates in family parameter order.

        These templates describe the model's configuration. New construction
        uses declarations from family helpers, rather than these templates.
        """
        return _clone_predictor_templates(self._predictors)

    @property
    def discrete(self) -> bool:
        """Whether discrete (binned) marginal designs are used during fitting."""
        return self._discrete

    @property
    def n_bins(self) -> int | Mapping[str, int]:
        """Bin count per continuous feature used when ``discrete=True``."""
        return self._n_bins

    def _n_bins_config(self) -> int | dict[str, int]:
        # `_owned_n_bins` returns an `int` or a `MappingProxyType`, never both,
        # so testing for the scalar and taking the mapping on the other branch
        # is the same split as testing for `Mapping` -- and it leaves a plain
        # mapping rather than one still intersected with `int`.
        n_bins = self._n_bins
        return n_bins if isinstance(n_bins, int) else dict(n_bins)

    def _fit(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        sample_weight: NDArray | None,
        lambdas: Mapping[str, float] | float | None,
        solver_config: DenseSolverConfig,
        efs_config: DistributionalEFSConfig | None,
        retain_rows: bool,
        settings: Mapping[str, Any],
        phase_recorder: FitPhaseRecorder | None = None,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
        compare_free_levels: LSSFreeLevels = False,
        progress_callback: FitProgress | None = None,
        training_frame: FrameLike | None = None,
    ) -> SuperLSS:
        if compare_free_levels is not False:
            check_lss_free_levels(self._family, self._predictors, compare_free_levels)
        if progress_callback is not None:
            progress_callback("primary_fit", {})
        next_revision = 1 if self._model is None else self._model.fit_state.revision + 1
        recorder = FitPhaseRecorder() if phase_recorder is None else phase_recorder
        # The profile is the fit's own stretch of the recorder: a caller's
        # phases open around it stay out, and its measurements during it count once.
        positions: list[np.ndarray] = []
        # A fit call of its own, inside another model's (a progress callback's
        # fit): it names its own separation findings (``disclosure_scope``).
        with (
            solver_blas_threads(),
            fit_pool(),
            disclosure_scope(self),
            recorder._fit_window() as window,
        ):
            candidate = fit_dense_distributional(
                X,
                y,
                family=self._family,
                predictors=self._predictors,
                sample_weight=sample_weight,
                weight_contract=self._weight_contract,
                lambdas={} if lambdas is None and efs_config is None else lambdas,
                config=solver_config,
                efs_config=efs_config,
                retain_rows=retain_rows,
                discrete=self._discrete,
                n_bins=self._n_bins_config(),
                chunk_size="auto" if self._discrete else None,
                phase_recorder=recorder,
                separation=self._separation,
                revision=next_revision,
                truncation=truncation,
                censored=censored,
                cluster=self._cluster,
                horizon=self._horizon,
                _input_positions=positions,
            )
        phase_snapshot = window.snapshot()
        # Only a smoothing search can miss the smoothing; warned below after install.
        counts = (
            None if efs_config is None else smoothing_identification_counts(candidate.fit_state)
        )
        identification_note = None if counts is None else smoothing_identification_note(*counts)
        if training_frame is None:
            # Positional selection owns the retained rows and preserves pandas indices.
            training_frame = as_eager_frame(X).take_rows(positions[0])
        alternate = None
        if compare_free_levels is not False:
            replacements = lss_free_level_replacements(self._family, candidate, compare_free_levels)
            if replacements:
                if progress_callback is not None:
                    progress_callback("free_levels_fit", {"terms": tuple(replacements)})
                alternate = clone_lss_free_levels(self, replacements)
                free_lambdas = without_lss_smoothing(candidate, replacements, lambdas)
                alternate._fit(
                    X,
                    y,
                    sample_weight=sample_weight,
                    lambdas=free_lambdas,
                    solver_config=solver_config,
                    efs_config=efs_config,
                    retain_rows=retain_rows,
                    settings={**settings, "lambdas": free_lambdas},
                    truncation=truncation,
                    censored=censored,
                    training_frame=training_frame,
                )
        message = lss_nonconvergence_message(candidate)
        if message is not None:
            if isinstance(self.family, ClassFamily):
                message += (
                    " Where a term tells the classes apart perfectly, fitted probabilities "
                    "approach 0 or 1, log-odds effects have no finite estimate and extra "
                    "iterations will not converge."
                )
            result = candidate.fitted_result
            object.__setattr__(result, "warnings", (*result.warnings, message))
        # Install all fitted state together before any warning is raised, so a
        # warning turned into an error leaves the fit, its settings, its phase
        # snapshot, its training frame and its free-level alternate agreeing.
        self._model = candidate
        self._fit_phase_snapshot = phase_snapshot
        self._training_frame = training_frame
        self._fit_settings, self._given_lambdas = settings, None
        self._free_levels_model = alternate
        # Every fit warning (non-convergence, curvature fallback or limit disclosures) is
        # recorded in result_.warnings and emitted once; skip texts the free-level alternate
        # has already warned about.
        told = () if alternate is None else alternate.result_.warnings
        for message in getattr(getattr(candidate, "fitted_result", None), "warnings", ()):
            if message not in told:
                warn_caller(message, ConvergenceWarning)
        smoothing = getattr(candidate, "smoothing", None)
        if smoothing is not None:
            box = smoothing.config
            relative = bool(getattr(box, "relative_box", False))
            bounds = bound_warning_message(
                [
                    (
                        name,
                        side,
                        float(smoothing.lambdas[name]),
                        box.lower(name) if side == "floor" else box.upper(name),
                        box.unit(name) if relative else None,
                    )
                    for name, side in smoothing.bound_pressure()
                ]
            )
            if bounds is not None:
                warn_caller(bounds, ConvergenceWarning)
        # Only on a fit the caller receives: a discarded fit (``_discarded_fit``)
        # or a fold scored and dropped (``_scored_only``) has no reader for it.
        if not (getattr(self, "_discarded_fit", False) or getattr(self, "_scored_only", False)):
            if identification_note is not None:
                warn_caller(identification_note, SmoothingIdentificationWarning)
            shared = None if self._cluster is None else candidate.fit_state.shared_noise
            if shared is not None:
                law = candidate.family, candidate.fit_state.truncated_row_count
                for said in filter(None, (shared.warning, second_maximum_note(*law))):
                    warn_caller(said)
        return self

    @property
    def free_levels_model_(self) -> SuperLSS | None:
        """The last fit's alternate with ordered levels free, or None (``compare_free_levels``)."""
        return self._free_levels_model

    def fit(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        sample_weight: NDArray | None = None,
        *,
        lambdas: Mapping[str, float] | float | None = None,
        max_inner_iter: int = 100,
        inner_tol: float = 1.0e-7,
        retain_rows: bool = True,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
        compare_free_levels: LSSFreeLevels = False,
        progress_callback: FitProgress | None = None,
    ) -> SuperLSS:
        """Fit coefficients while holding smoothing parameters fixed.

        Any unpenalised column of a size, tail shape, beta precision, Tweedie power or untied
        extra-zero probability (except in the two-piece families) is estimated
        from the penalised log-likelihood here, rather than from the LAML
        criterion used by :meth:`fit_reml`. Refitting with ``fit`` at the
        smoothing parameters chosen by :meth:`fit_reml` therefore gives a
        slightly different fit.

        Parameters
        ----------
        X : DataFrame or EagerFrame
            Input columns named in the predictor declarations. Missing or
            non-finite values in any column read as a number raise ``ValueError``
            naming the column (rows of zero weight are skipped).
        y : array-like of shape (n_observations,) or (n_observations, n_components)
            Response values in the family's support, in the same row order as
            ``X``. Vector families such as ``DirichletLSS`` take one column per
            component; ``MultinomialLSS`` accepts either 1D class labels or a
            count table with one column per class.
        sample_weight : array-like, optional
            One weight per row, interpreted using ``weight_semantics``.
        lambdas : mapping of str to float, or float, optional
            Smoothing strengths keyed by fully qualified penalty names, such
            as ``"location:age#wiggle"`` for a Gaussian smooth. A single float
            applies the same smoothing strength to every penalty component.
        max_inner_iter : int, default=100
            Maximum number of coefficient iterations.
        inner_tol : float, default=1e-7
            Coefficient convergence tolerance.
        retain_rows : bool, default=True
            Retain fitted row arrays for training diagnostics.
        truncation : (lower, upper), optional
            Bounds outside which a row could not have been recorded, such as
            a splice body kept at or below a threshold, ``(None, u)``, or
            losses reported above a deductible, ``(d, None)``. Each side is
            ``None``, one number, or one number per row. A truncated row
            contributes its density divided by ``P(lower < Y <= upper)``.
        censored : bool, label, or array-like of shape (n_observations,), optional
            Which rows were censored, and on which side; the response of a
            censored row is the limit it was censored at. ``True`` or
            ``"right"`` reads a row as "strictly greater than this", such as a claim paid
            at its policy limit, and ``"left"`` as "at most this"; ``False``
            and ``"none"`` leave a row complete. A missing entry (``None``,
            NaN or ``pd.NA``) is refused rather than read as complete. Pass
            one flag per row, for example ``censored=loss > limit`` with
            ``y=np.minimum(loss, limit)``, or one value for every row. A row
            is censored only when flagged, never because its response equals
            a limit.
        compare_free_levels : bool or tuple, default=False
            Fit one alternate with all eligible ordered terms as categoricals
            (``True``), or select one with ``(predictor, bound_term)``. The
            predictor can be a family helper or a ``BoundPredictor``.
            Read the fitted alternate from :attr:`free_levels_model_`.
        progress_callback : callable, optional
            Called as ``progress_callback(phase, details)`` when the primary
            fit and any free-level fit begin.

        Returns
        -------
        SuperLSS
            This model, with its fitted state replaced by the new fit.

        Notes
        -----
        Declare fixed link-scale additions with ``offset=`` on each family
        predictor helper. Sources are resolved on these input rows, before
        zero-weight rows are omitted and retained values are validated.

        With ``truncation`` or ``censored`` the fit estimates the parent law
        of the uncut response, so ``predict`` and the distribution functions
        describe that law, not the law within the bounds. Every built-in
        scalar family except ``BetaLSS``, ``GammaMixtureLSS``, ``PoissonLS``,
        ``ZIP``, ``ZINB``, ``ZIT`` and ``Hurdle`` supports these observations;
        ``DirichletLSS`` and ``MultinomialLSS`` accept complete observations only.

        A fit that does not converge is returned rather than refused, emits a
        ``ConvergenceWarning`` and records the warning in ``result_.warnings``,
        as :meth:`fit_reml` does.

        See Also
        --------
        fit_reml : Estimate smoothing parameters as part of the fit.
        """
        with fit_record(self, "fit", locals()):
            settings = fit_settings("fit", locals())
            return self._fit(
                X,
                y,
                sample_weight=sample_weight,
                lambdas=lambdas,
                solver_config=DenseSolverConfig(
                    max_iterations=max_inner_iter,
                    tolerance=inner_tol,
                    coefficient_curvature=self._coefficient_curvature,
                ),
                efs_config=None,
                retain_rows=retain_rows,
                settings=settings,
                truncation=truncation,
                censored=censored,
                compare_free_levels=compare_free_levels,
                progress_callback=progress_callback,
            )

    def fit_reml(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        sample_weight: NDArray | None = None,
        *,
        method: str = "efs",
        max_reml_iter: int = 100,
        reml_tol: float = 1.0e-6,
        max_log_step: float = 5.0,
        max_lambda: float | None = None,
        initial_lambda: float | None = None,
        max_inner_iter: int = 100,
        inner_tol: float = 1.0e-7,
        lambdas: Mapping[str, float] | None = None,
        retain_rows: bool = True,
        acceleration: Literal["none", "multisecant"] = "none",
        acceleration_history: int = 5,
        acceleration_max_amplification: float = 8.0,
        practical_reml: bool = True,
        retain_history_rows: bool = False,
        practical_reml_parameter_tol: float = 1.0e-3,
        reml_plateau_tol: float = 1.0e-7,
        outer: Literal["efs", "efs+finish", "efs+newton", "efs+stationary"] | None = None,
        phase_recorder: FitPhaseRecorder | None = None,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
        compare_free_levels: LSSFreeLevels = False,
        progress_callback: FitProgress | None = None,
    ) -> SuperLSS:
        """Fit coefficients and estimate smoothing parameters jointly.

        In families with smooth curvature (all built-in families except the
        two-piece ones), any unpenalised column of a size, tail shape, beta precision, Tweedie
        power, untied extra-zero probability, sigma, coefficient of variation or
        dispersion (other than the scale of mean-parametrised
        :class:`GeneralizedGammaLSS`) is estimated alongside the smoothing
        parameters on the LAML criterion (Wood, Pya and Säfken 2016, sec. 3.3),
        even when no smoothing parameter is estimated. For a Gaussian model with
        a single ``scale``, ``scale**2`` is ``RSS / (n - p)`` (or
        ``RSS / (n - edf)`` with smooths) as in REML, whereas :meth:`fit` gives
        ``RSS / n``.

        Parameters
        ----------
        X : DataFrame or EagerFrame
            Input columns named in the predictor declarations. Missing or
            non-finite values in any column read as a number raise ``ValueError``
            naming the column (rows of zero weight are skipped).
        y : array-like of shape (n_observations,) or (n_observations, n_components)
            Response values in the family's support, in the same row order as
            ``X``.
        sample_weight : array-like, optional
            One weight per row, interpreted under ``weight_semantics``.
        method : {"efs"}, default="efs"
            Smoothing-parameter estimation family. Only ``"efs"`` is supported.
        max_reml_iter : int, default=100
            Maximum outer smoothing iterations (Fellner--Schall and Newton
            combined). The limit only stops the search: no step before it
            depends on it, and a search it stops before a stopping test
            passes ends there unconverged. If a default Newton finish stalls
            on an active exact face or unresolved upper bound, its rolled-back
            steps are not counted, so up to 16 additional iterations may run.
        reml_tol : float, default=1e-6
            Stopping tolerance for the smoothing optimiser. Under
            ``outer="efs+stationary"``, tightening it also tightens the
            flat-term stationarity bar (``1e-4`` nats per log-lambda at the
            default tolerance) proportionally.
        max_log_step : float, default=5.0
            Maximum step size in log-lambda per Fellner--Schall update.
        max_lambda : float, optional
            Upper smoothing-parameter bound. With ``None`` (default), each
            penalty is bounded between ``1e-6`` and ``1e10`` times its term's
            information scale (at least ``1e10`` above), so rescaling the
            response or weights moves the optimum and bounds together; families
            without expected information use unit scale. A float sets a fixed
            upper cap with a ``1e-6`` floor. A term still pushing against a
            bound emits a ``ConvergenceWarning``.
        initial_lambda : float, optional
            Starting smoothing strength. ``None`` (default) chooses a
            data-scaled start per penalty component (``1.0`` for
            ``ZIP``, ``ZINB``, ``ZIT`` and ``Hurdle``; ``0.1`` for other
            families without expected information, ``NegativeBinomialLS``, or
            when numerical rank is unresolved), clipped to the smoothing
            bounds. On truncated or censored rows with no ``lambdas``
            supplied, families with a data-scaled start search from ``0.1``
            and again from starts scaled as if rows were complete. Without
            ``initial_lambda`` or ``lambdas``, any other search whose
            coefficient fits do not settle is run once more with penalised
            terms on spread parameters (scale, dispersion, precision, or
            ``LogLogisticLSS`` shape) starting 1,000 times smoother (up to
            ``max_lambda``). When two searches run, a converged fit is kept
            over an unconverged one; when both converge or neither does, the
            second is kept only if it lowers the REML objective by more than
            ``0.01``. A float sets a common start for one search; ``lambdas``
            and fixed penalty policies take precedence.
        max_inner_iter : int, default=100
            Maximum coefficient iterations per smoothing step.
        inner_tol : float, default=1e-7
            Inner coefficient convergence tolerance.
        lambdas : mapping of str to float, optional
            Starting or fixed smoothing strengths keyed by qualified penalty
            name (e.g. ``"location:age#wiggle"``), overriding
            ``initial_lambda``.
        retain_rows : bool, default=True
            Retain fitted row arrays for training diagnostics.
        acceleration : {"none", "multisecant"}, default="none"
            Optional multisecant acceleration for Fellner--Schall updates.
        acceleration_history : int, default=5
            Number of prior updates used when ``acceleration="multisecant"``.
        acceleration_max_amplification : float, default=8.0
            Maximum step-amplification factor permitted for accelerated updates.
        practical_reml : bool, default=True
            Allow Fellner--Schall updates to stop after sustained negligible
            objective and fitted-parameter movement across comparable trials.
            Set ``False`` to disable this approximate plateau stop (under
            Newton schedules a fit can still converge with ``stationary``
            independently of the Fellner--Schall fixed-point residual;
            ``lambda_change`` and ``objective_plateau`` indicate that residual
            met its tolerance).
        retain_history_rows : bool, default=False
            If True, keep per-iteration ``eta`` and ``theta`` arrays and
            penalty and curvature matrices for debugging instead of only the
            terminal fit's and the rows of recent plateau checks.
        practical_reml_parameter_tol : float, default=1e-3
            Relative natural-parameter change threshold for practical plateau
            stopping.
        reml_plateau_tol : float, default=1e-7
            Relative objective change threshold for plateau stopping.
        outer : {"efs", "efs+finish", "efs+newton", "efs+stationary"}, optional
            Smoothing optimiser schedule. ``"efs"`` runs generalised
            Fellner--Schall updates alone. ``"efs+finish"`` runs them to a
            plateau and finishes with Newton steps on the LAML objective in
            log-lambda (Wood, Pya and Säfken 2016, section 3.1).
            ``"efs+newton"`` hands off to Newton steps after a shorter warm-up
            (or once the Fellner--Schall loop stops with a converged
            coefficient fit).
            ``"efs+stationary"`` continues until the projected LAML gradient
            meets the stationarity tolerance and the exact LAML Hessian there
            is positive definite on the terms still free to move.
            ``"efs+finish"`` steps on the
            LAML Hessian's terms that need no third or fourth likelihood
            derivative where those are positive definite and the fit keeps more
            than half its smoothing penalty's curvature, and on the exact Hessian
            elsewhere; a finish that formed no exact Hessian judges its curvature
            on those terms and on the gradient's change along its steps, and one
            that stalls is run again on the exact Hessian. ``"efs+newton"`` and
            ``"efs+stationary"`` never step on those terms.
            ``None`` (default) selects ``"efs+finish"`` for every family.
        phase_recorder : FitPhaseRecorder, optional
            Optional timing recorder for :meth:`diagnose`.
        truncation : (lower, upper), optional
            Observation truncation bounds, as in :meth:`fit`.
        censored : bool, label, or array-like, optional
            Observation censoring indicators, as in :meth:`fit`.
        compare_free_levels : bool or tuple, default=False
            Fit one alternate with ordered terms as categoricals, as in :meth:`fit`.
        progress_callback : callable, optional
            Called as each fit begins, as in :meth:`fit`.

        Returns
        -------
        SuperLSS
            This model, updated with the fitted state.

        Notes
        -----
        Declare fixed link-scale offsets with ``offset=`` on the family
        predictor helpers. Inspect :attr:`smoothing_convergence_reason_`,
        :attr:`smoothing_certified_`, and :meth:`diagnose` to see how
        smoothing selection stopped. Stops can depend on starting values:
        :meth:`curve_check` checks whether a curve left straight has a lower
        REML criterion, and you can also vary ``initial_lambda`` or ``lambdas``
        directly.
        """
        if outer is None:
            # Resolved before the fit record reads the arguments, so it names what ran.
            outer = "efs+finish"
        with fit_record(self, "fit_reml", locals()):
            if method != "efs":
                raise NotImplementedError("SuperLSS currently supports only method='efs'")
            if outer not in ("efs", "efs+finish", "efs+newton", "efs+stationary"):
                raise ValueError(
                    "outer must be None, 'efs', 'efs+finish', 'efs+newton' or 'efs+stationary'"
                )
            if initial_lambda is not None and (
                isinstance(initial_lambda, bool)
                or not isinstance(initial_lambda, int | float)
                or not math.isfinite(initial_lambda)
                or initial_lambda <= 0.0
            ):
                raise ValueError("initial_lambda must be None or a finite positive number")
            settings = fit_settings("fit_reml", locals())
            return self._fit(
                X,
                y,
                sample_weight=sample_weight,
                lambdas=lambdas,
                solver_config=DenseSolverConfig(
                    max_iterations=max_inner_iter,
                    tolerance=inner_tol,
                    coefficient_curvature=self._coefficient_curvature,
                ),
                efs_config=DistributionalEFSConfig(
                    max_iterations=max_reml_iter,
                    tolerance=reml_tol,
                    max_log_step=max_log_step,
                    maximum_lambda=LAMBDA_CEILING if max_lambda is None else max_lambda,
                    relative_box=max_lambda is None,
                    # Under the relative box the start is clipped into each
                    # component's box once its unit is known.
                    initial_lambda=(
                        None
                        if initial_lambda is None
                        else float(initial_lambda)
                        if max_lambda is None
                        else min(float(initial_lambda), max_lambda)
                    ),
                    acceleration=acceleration,
                    acceleration_history=acceleration_history,
                    acceleration_max_amplification=acceleration_max_amplification,
                    practical_convergence=practical_reml,
                    retain_history_rows=retain_history_rows,
                    practical_parameter_tolerance=practical_reml_parameter_tol,
                    plateau_tolerance=reml_plateau_tol,
                    outer=outer,
                ),
                retain_rows=retain_rows,
                settings=settings,
                phase_recorder=phase_recorder,
                truncation=truncation,
                censored=censored,
                compare_free_levels=compare_free_levels,
                progress_callback=progress_callback,
            )

    def _clone_with_replaced_terms(self, replacements: Mapping[str, Any]) -> SuperLSS:
        """An unfitted copy with the terms keyed ``"<parameter>:<term>"`` replaced.

        Values are unfitted feature specs. The copy keeps the family, the
        constructor settings, the other terms' templates (interactions included)
        and the source's fit settings, less the fixed smoothing strengths of the
        replaced terms.
        """
        return clone_with_replaced_terms(self, replacements)

    def _replay_fit(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> SuperLSS:
        """Fit with the carried settings, by ``fit`` or ``fit_reml`` as the source was."""
        return replay_fit(self, X, y, sample_weight, offsets)

    def _require_fitted(self) -> DenseDistributionalModel:
        if self._model is None:
            raise RuntimeError("SuperLSS is not fitted")
        return self._model

    def diagnose(self) -> FitDiagnosticReport:
        """Explain solver and smoothing behavior from the accepted fitted revision.

        The report leads with the work profile of the fit this object ran:
        phase timing shares, iteration and refit counts, and the terminal
        state of every smoothing component.  A model with no recorded fit
        timing says so in its report.
        """
        return diagnose_distributional_fit(
            self._require_fitted(),
            phase_snapshot=self._fit_phase_snapshot,
        )

    def reml_diagnostics(self) -> dict[str, Any]:
        """Return summary diagnostics from the smoothing search using ``SuperGLM.reml_diagnostics`` keys.

        ``objective`` is the negative LAML criterion minimised by the search: between
        two starts on the same data and model, the lower value is the better optimum.
        Compare only fits without warnings on undetermined terms (a group whose
        responses are all 0 can shift ``objective`` by several units between starts),
        and do not judge on ``objective`` alone when a shape parameter sits at its
        limit.

        Returns
        -------
        dict[str, Any]
            ``{"enabled": False, "lambdas": {}}`` when no smoothing parameters were
            estimated; otherwise ``enabled``, ``lambdas``, ``n_reml_iter``,
            ``converged``, ``termination_reason`` and ``objective``.
        """
        smoothing = self._require_fitted().smoothing
        if smoothing is None:
            return {"enabled": False, "lambdas": {}}
        return {
            "enabled": True,
            "lambdas": dict(smoothing.lambdas),
            "n_reml_iter": smoothing.iterations,
            "converged": smoothing.converged,
            "termination_reason": smoothing.convergence_reason,
            "objective": smoothing.objective,
        }

    @property
    def family_(self) -> DistributionalFamily:
        """Return an independent copy of the fitted family's configuration."""
        return _snapshot_family(self._require_fitted().family)

    @property
    def predictors_(self) -> tuple[Predictor, ...]:
        """Independent copies of the fitted predictor templates in parameter order."""
        return _clone_predictor_templates(self._require_fitted().fit_state.predictor_templates)

    @property
    def parameter_names_(self) -> tuple[str, ...]:
        """Return fitted parameter names in the order used by predictions."""
        return self._require_fitted().parameter_names

    @property
    def classes_(self) -> tuple[Any, ...]:
        """Class labels of a ``MultinomialLSS`` model, in the column order of ``predict()``."""
        if (classes := getattr(self._family, "classes", None)) is None:
            raise AttributeError(f"{family_label(self._family)} has no classes")
        return classes

    @property
    def coef_(self) -> Mapping[str, float]:
        """Read-only mapping from qualified coefficient names to fitted values.

        Hand edits to part of a curve in the editor are held beside the coefficients;
        predict with :meth:`predict_parameters` or the rating tables.
        """
        model = self._require_fitted()
        return MappingProxyType(
            dict(
                zip(
                    model.fitted_result.coefficient_names,
                    (float(value) for value in model.coefficients),
                    strict=True,
                )
            )
        )

    @property
    def coef_by_predictor_(self) -> Mapping[str, NDArray[np.float64]]:
        """Mapping from parameter name to its fitted coefficient vector.

        Hand edits to part of a curve in the editor are held beside these coefficients;
        predict with :meth:`predict_parameters` or the rating tables.
        """
        return self._require_fitted().predictor_coefficients

    @property
    def smoothing_parameters_(self) -> Mapping[str, float]:
        """Mapping from penalty component name to its fitted smoothing strength."""
        return self._require_fitted().smoothing_parameters

    @property
    def smoothing_convergence_reason_(self) -> EFSConvergenceReason | None:
        """Return how automatic smoothing stopped, or ``None`` for a fixed fit."""
        smoothing = self._require_fitted().smoothing
        return None if smoothing is None else smoothing.convergence_reason

    @property
    def smoothing_certified_(self) -> bool | None:
        """Whether smoothing selection met strict convergence checks, or ``None`` for a fixed fit.

        ``True`` only when smoothing and coefficients both converged (not via an
        approximate plateau), no term was solved at an infinite-smoothing
        boundary or hit an unresolved upper bound, no curvature fallback
        occurred, and all boundary checks passed.
        """
        smoothing = self._require_fitted().smoothing
        return None if smoothing is None else smoothing.matched_certified

    @property
    def smoothing_unresolved_upper_bound_(self) -> tuple[str, ...] | None:
        """Smoothing penalties still pushing against their upper bound, or ``None`` for a fixed fit.

        Names terms whose REML/LAML objective still favoured stronger smoothing
        at the configured upper cap.
        """
        smoothing = self._require_fitted().smoothing
        return None if smoothing is None else smoothing.unresolved_upper_bound

    @property
    def exact_face_components_(self) -> tuple[str, ...]:
        """Names of smoothing penalties set to infinite smoothing in the fitted model.

        For each listed component, the penalised part of the term is reduced to
        exact zero, or, where the term's shape rules need some of it, to the least
        that meets them.
        """
        return self._require_fitted().fit_state.exact_face_components

    @property
    def covariance_(self) -> NDArray[np.float64]:
        """Joint Bayesian coefficient covariance matrix of the fitted model.

        Under ``cluster=``, returns the joint leave-one-cluster-out covariance (including the
        smoothing-estimation allowance) used by standard errors, bands and draws.
        """
        return self._require_fitted().covariance

    def sandwich_covariance(
        self,
        cluster: Any = None,
        *,
        correction: bool = False,
        center: Literal["auto", "mean", "none"] | bool = "auto",
        max_memory: int | str | None = None,
    ) -> SandwichCovariance:
        """Return a fit-bound robust (sandwich) covariance over all parameters jointly.

        Holds the fitted basis, quadratic penalties and smoothing parameters fixed,
        reusing the fit's own joint covariance as the bread and replaying row or
        one-way cluster scores across every parameter. On penalised fits, scores are
        centred by default and the prior penalty contribution is added to the meat.

        Pass an available result as ``covariance=`` to :meth:`summary`,
        :meth:`term_inference`, :meth:`term_test`, :meth:`predict_link`,
        :meth:`term_contributions`, :meth:`mean_interval`, :meth:`mean_curve`,
        :meth:`posterior_draws`, :meth:`posterior_bounds`,
        :meth:`posterior_predictive`, :meth:`risk_curves` or :meth:`plot`.
        Unpenalised blocks keep Wald tests (when clusters allow); penalised terms
        keep standard errors and bands without robust p-values.

        Parameters
        ----------
        cluster : array-like, optional
            One-way cluster labels aligned to the original input rows passed to
            fitting (one label per input row; zero-weight rows are ignored).
            When ``None``, computes row-level HC0/HC1 covariance. Unavailable
            when the model contains a ``RandomEffect`` or ``FactorSmooth``.
        correction : bool, default False
            Apply a finite-sample multiplier on unpenalised full-rank fits,
            counting every parameter's coefficients (including intercepts).
        center : {"auto", "mean", "none"} or bool, default "auto"
            Whether to centre row or cluster scores before forming the meat.
            ``"auto"`` centres penalised fits and leaves unpenalised fits uncentred.
        max_memory : int or str, optional
            Dense workspace cap (bytes or string such as ``"128M"``), covering
            the covariance, cluster score sums, per-row working information
            (when clustered) and the replay chunk.

        Returns
        -------
        SandwichCovariance
            Fit-bound result with ``status="available"`` or
            ``status="unavailable"`` (with ``unavailable_reason`` and
            ``message``). ``covariance``, ``se`` and ``coefficient_estimable``
            follow ``result_.coefficient_names``; coefficients undetermined by
            the fit, held, separated or at a parameter limit have ``NaN``
            standard errors.
        """
        from superglm.distributional.sandwich import compute_superlss_sandwich_covariance

        return compute_superlss_sandwich_covariance(
            self._require_fitted(), cluster, correction, center, max_memory
        )

    @property
    def result_(self) -> DistributionalFitResult:
        """Detailed fit result object for the accepted model revision.

        Check ``result_.converged`` for convergence (unlike ``SuperGLM``, which
        exposes ``result`` without a trailing underscore).
        """
        return self._require_fitted().fitted_result

    @property
    def _hand_edited_terms(self) -> tuple[str, ...]:
        """Return qualified names of terms whose curves were changed by hand."""
        edit = self._require_fitted().fit_state.hand_edit
        return () if edit is None else edit.edited_terms

    def _with_revised_coefficients(
        self,
        coefficients: NDArray,
        *,
        edited_terms: Sequence[str],
        X_train: FrameLike | EagerFrame | None = None,
        drawn: Mapping[str, Any] | None = None,
        refresh_training_rows: bool = True,
    ) -> SuperLSS:
        """Return a copy predicting with ``coefficients`` and ``drawn``; this model is unchanged.

        ``coefficients`` is the full vector in the fit's layout and may differ from the fit's
        only inside ``edited_terms`` (for example ``"scale:age"``), at their parameters'
        intercepts, and in earlier revisions. Predictions and term effects follow both
        ``coefficients`` and ``drawn`` (:func:`revised_model`); ``coef_`` and
        ``coef_by_predictor_`` expose ``coefficients``; ``result_``, ``covariance_`` and
        tests describe the fit. An edit may set a non-zero value on an aliased coefficient
        (its standard error stays 0). Fitted rows refresh from the attached frame or
        ``X_train`` unless skipped for split scoring.
        """
        frame = self._training_frame if X_train is None else X_train
        revised = revised_model(
            self._require_fitted(),
            coefficients,
            edited_terms,
            frame,
            drawn=drawn,
            refresh_training_rows=refresh_training_rows,
        )
        copied = copy.copy(self)
        copied._model = revised
        return copied

    def _warn_if_hand_edited(
        self, *, term: str | None = None, withheld: bool = False, alone: bool = False
    ) -> None:
        """Say once, from the caller's line, that the inference quoted predates the revision.

        A term repaired after the fit is named too: with ``term``, only when it is that term,
        whose inference was withheld; with ``withheld``, as one of the summary's withheld
        rows; otherwise as a term the joint covariance quoted does not describe. Set
        ``alone`` when the call can produce contrasts involving only revised terms (blanked).
        """
        edited = self._hand_edited_terms
        blank = (
            " Any contribution or difference involving only these terms is left blank (NaN)."
            if alone
            else ""
        )
        if edited:
            warnings.warn(
                f"The curves of {', '.join(edited)} were changed by hand; "
                f"standard errors, bands and tests are from the fit before the change.{blank}",
                EditedCoefficientsWarning,
                stacklevel=3,
            )
        fitted = self._require_fitted()
        repaired = repaired_terms(fitted)
        if term is not None:
            covering = repair_covering(fitted, term)
            repaired = () if covering is None else (covering,)
        if not repaired:
            return
        names = ", ".join(repaired)
        if term is not None:
            message = (
                f"{names} repaired after the fit to obey a Constraint.postfit rule; the repair is "
                "a projection with no reference distribution of the fit's, so its standard "
                "errors, bands and test are withheld."
            )
        elif withheld:
            message = (
                f"{names} repaired after the fit to obey a Constraint.postfit rule; the repair is "
                "a projection with no reference distribution of the fit's, so its standard "
                "errors and test are withheld, and so are those of its parameter's intercept, "
                "which the repair re-estimated. The other rows' standard errors and tests are "
                "the fit's, from before the repair."
            )
        else:
            message = (
                f"{names} repaired after the fit to obey a Constraint.postfit rule; these "
                "standard errors, bands and draws use the covariance of the fit before the "
                f"repair, which does not describe a repaired term.{blank}"
                + (
                    " The Intercept contribution of each repaired term's parameter is also left blank (NaN)."
                    if alone
                    else ""
                )
            )
        warnings.warn(message, ShapeRepairedWarning, stacklevel=3)

    def apply_shape_postfit(
        self,
        X_train: FrameLike | EagerFrame | None = None,
        *,
        n_grid: int = 500,
    ) -> SuperLSS:
        """Repair every term whose curve breaks its ``Constraint.postfit`` rule.

        Projects each violating term on its parameter's link scale onto the
        required monotone or curvature cone using the fit's penalised Hessian
        (other coefficients held fixed and the parameter's intercept profiled),
        then re-estimates that parameter's intercept on the joint likelihood
        (preserving the REML adjustment from :meth:`fit_reml` for held
        parameters such as a scale, size, shape or power).
        For a single log-linked mean parameter, the mean's intercept instead
        keeps the weighted predicted total of the training rows, unless the
        model has editor edits or a row would leave the family's valid
        parameter domain; a ``RuntimeWarning`` fires whenever a repair moves
        the training predicted total by more than 1%.
        If the projection worsens the penalised objective relative to dropping
        the term, the repair continues toward the constrained optimum; if no
        feasible curve beats dropping the term, the term is published flat with
        a ``RuntimeWarning``. A repair that leaves any training row with invalid
        parameters is refused without modifying the model.

        Predictions, curves, ``coef_``, and rating tables reflect the repair,
        while ``result_`` and ``covariance_`` continue to describe the original
        fit. Standard errors, bands, and term tests are withheld for repaired
        terms; :meth:`diagnose` reports all applied and pending repairs. Terms
        that already satisfy their rule are untouched, so repeated calls are
        idempotent unless a term is later edited into violation.

        Parameters
        ----------
        X_train : DataFrame or EagerFrame, optional
            Training frame used to fit the model (or the retained rows). Needed
            only when the model was restored from pickle/joblib, which does not
            store the training frame. Requires ``retain_rows=True`` at fit time.
        n_grid : int, default=500
            Grid resolution used for the shape projection.

        Returns
        -------
        SuperLSS
            This model, with post-fit shape repairs applied.
        """
        fitted = self._require_fitted()
        frame = self._training_frame if X_train is None else X_train
        self._model = repaired_model(fitted, frame, n_grid=n_grid)
        return self

    def predict_link(
        self,
        X: FrameLike | EagerFrame,
        *,
        offsets: Mapping[str, NDArray] | None = None,
        se_fit: bool = False,
        reference: Any = None,
        reference_offsets: Mapping[str, Any] | None = None,
        covariance: CovarianceChoice = "fixed",
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Return each parameter's linear predictor as a DataFrame.

        Columns follow ``parameter_names_`` and include any supplied offsets.
        Values are on the link scale, before applying the inverse link. For
        example, Tweedie's ``"mean"`` column contains the log of its mean.

        ``se_fit=True`` returns ``(link, se)``, ``se`` being the standard error of
        each column's linear predictor, ``sqrt(x' V x)`` for the row ``x`` of that
        predictor's design and its block ``V`` of the coefficient covariance:
        exact, with no draws, and an offset does not move it. It is formed a block
        of rows at a time, one block's design and products per worker, so memory
        grows with the number of workers (``n_jobs``, capped by ``max_memory``)
        and not with the rows. ``covariance`` selects ``V`` (``"fixed"``,
        ``"corrected"``, or a :meth:`sandwich_covariance` result), as in
        :meth:`posterior_draws`. ``"corrected"`` is
        recomputed from the training rows on every call, so pass all rows to
        score in a single DataFrame.

        For an unseen level of a ``RandomEffect`` or ``FactorSmooth(basis="fs")``,
        the prediction is the middle level's and the standard error includes the
        between-level spread. Where the training rows leave a prediction
        undetermined, its standard error is ``NaN`` and one warning names the
        cause, terms, levels, and rows.

        ``reference`` accepts a mapping, ``Series``, or DataFrame of one row
        (applied to every row of ``X``), or a DataFrame with one row per row of
        ``X`` in matching index order. Values are ``predict_link(X) - predict_link(reference)``
        and standard errors are for that difference (zero for identical rows).
        ``reference_offsets`` maps parameter names to scalars or arrays; any
        omitted parameter uses declared offset columns in ``reference`` if
        present, otherwise ``X``'s offset.
        """
        model = self._require_fitted()
        # One adapter for both passes, so the columns and the coded levels are read from X once.
        frame = as_eager_frame(X) if se_fit else X
        errors = None
        if reference is not None:
            from superglm.distributional.link_predictors import link_changes

            resolved = _resolved_posterior_covariance(model, covariance) if se_fit else None
            values, errors = link_changes(
                model, resolved, as_eager_frame(X), reference, offsets, reference_offsets
            )
        elif reference_offsets is not None:
            raise ValueError("reference_offsets requires reference to be provided.")
        elif se_fit:
            with unseen_routing_quiet():  # link_standard_errors emits the consolidated notice.
                values = model.predict_eta(frame, offsets=offsets)
            errors = link_standard_errors(model, frame, covariance=covariance)
        else:
            values = model.predict_eta(frame, offsets=offsets)
            warn_on_separated_prediction(model.compiled_predictors, X)
        index = row_index(X, len(values))
        link = pd.DataFrame(values, columns=self.parameter_names_, index=index)
        if errors is None:
            return link
        self._warn_if_hand_edited(alone=reference is not None)
        return link, pd.DataFrame(errors, columns=self.parameter_names_, index=index)

    def term_contributions(
        self,
        X: FrameLike | EagerFrame,
        *,
        offsets: Mapping[str, NDArray] | None = None,
        reference: Any,
        reference_offsets: Mapping[str, Any] | None = None,
        se_fit: bool = False,
        covariance: CovarianceChoice = "fixed",
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Return each term's contribution to every parameter's linear predictor relative to ``reference``.

        Columns are grouped by parameter (for example ``parts["mean"]``), and each
        parameter's row sums match :meth:`predict_link` with the same arguments; ``np.exp``
        gives multiplicative factors on a log link. Passing ``reference=None`` explicitly
        returns rating-table contributions measured from each term's own base together with
        an ``"Intercept"`` column; without a shared reference, which term appears largest
        depends on those bases. Per-term standard errors do not add up to the row's
        standard error; use :meth:`predict_link` for the row's own error.

        Parameters
        ----------
        X, offsets, reference_offsets, covariance
            As in :meth:`predict_link`.
        reference : mapping, Series, DataFrame or None
            Required keyword argument. Reference row(s) as in :meth:`predict_link`, or
            ``None`` for rating-table contributions from each term's own base.
        se_fit : bool
            If ``True``, return ``(contributions, se)`` as two DataFrames of the same shape.

        Returns
        -------
        DataFrame or tuple of DataFrame
            Indexed like ``X``, with MultiIndex columns ``(parameter, term)``:
            ``"Intercept"`` first when ``reference=None``, one column per term under its
            term name, and ``"Offset"`` last whenever offsets contribute.
        """
        from superglm.distributional.link_predictors import term_parts

        model = self._require_fitted()
        if reference is None and reference_offsets is not None:
            raise ValueError("reference_offsets requires reference to be provided.")
        resolved = _resolved_posterior_covariance(model, covariance) if se_fit else None
        frames = term_parts(model, resolved, X, reference, offsets, reference_offsets)
        if not se_fit:
            return frames[0]
        self._warn_if_hand_edited(alone=True)
        return frames[0], frames[1]

    def reference_row(self, X: FrameLike) -> pd.DataFrame:
        """Return a one-row reference from ``X`` for ``explain()``.

        Matches :meth:`SuperGLM.reference_row`, plus the median of each declared offset column.
        Each column is chosen on its own, so the row need not occur in ``X``. It is a starting row,
        not a category's base level (the level a fit measures the others against).
        """
        from superglm.distributional.offsets import offset_columns
        from superglm.inference.explanation import reference_row

        model = self._require_fitted()
        offsets = offset_columns(model.fit_state.predictor_templates)
        return reference_row(model.compiled_predictors, X, offsets)

    def explain(
        self,
        X: FrameLike,
        *,
        offsets: Mapping[str, NDArray] | None = None,
        reference: Any,
        reference_offsets: Mapping[str, Any] | None = None,
    ) -> Explanation:
        """Explain why each row's predicted parameters differ from a reference row's.

        Like :meth:`SuperGLM.explain`, per parameter; arguments match :meth:`predict_link`. For
        each parameter, ``reference_offsets`` or a declared offset column in ``reference`` sets
        the reference offset; otherwise the reference uses ``X``'s offset (no offset step).
        """
        from superglm.inference.explanation import lss_explanation

        its = {"reference": reference, "reference_offsets": reference_offsets}
        return lss_explanation(self, X, {"offsets": offsets}, its)

    def report(
        self,
        X: FrameLike,
        y: ArrayLike,
        *,
        against: Any = None,
        clusters: Any = None,
        average_limit: float | None = None,
        chance_limit: float | None = None,
        sample_weight: ArrayLike | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        exposure: Any = None,
        held_out: bool = True,
        rows: Sequence[int] = (),
        seed: int = 42,
    ) -> Report:
        """Report how far the model misses on ``X``, ``y``, ideally on held-out rows.

        See :meth:`SuperGLM.report`; ``offsets`` matches :meth:`predict_parameters`. Rows are read
        as complete, so fits with truncation or censoring record a note in ``report.notes``.
        """
        from superglm.inference.report import build

        own = {"sample_weight": sample_weight, "offsets": offsets}
        asked = against, clusters, exposure, held_out, rows, seed
        return build(self, X, y, own, (average_limit, chance_limit), *asked)

    def mean_interval(
        self,
        X: FrameLike | EagerFrame,
        *,
        offsets: Mapping[str, NDArray] | None = None,
        level: float = 0.95,
        covariance: CovarianceChoice = "fixed",
    ) -> pd.DataFrame:
        """Return each row's predicted mean and a confidence interval for that mean.

        The interval is for the **average of many such risks** under the fitted model — how
        far the predicted mean would move if refitted on other data from the same book —
        never for one claim or single outcome (for one outcome, use :meth:`predict_quantile`
        or :meth:`posterior_predictive`). It does not measure whether the model is correctly
        specified at ``X``.

        When the family's mean is a single parameter, endpoints map its link-scale interval
        through the inverse link without simulation (asymmetric on non-identity links). When
        the mean combines several parameters, endpoints come from 4,000 posterior draws as in
        ``posterior_bounds(X, "mean")`` (which defaults to 90% and reports the draws' average
        as ``mean``); ``mean_upper`` is ``inf`` when enough draws have no finite mean.

        Parameters
        ----------
        X, offsets, covariance
            As in :meth:`predict_link`.
        level : float
            Nominal central coverage, strictly between ``0`` and ``1``.

        Returns
        -------
        DataFrame
            Indexed like ``X``, with columns ``mean`` (matching :meth:`predict`),
            ``mean_lower``, and ``mean_upper``. Both endpoints are ``NaN`` where the
            training rows leave the prediction undetermined; an endpoint outside the
            inverse link's domain is also ``NaN``.

            For ``MultinomialLSS``, returns a MultiIndex DataFrame with columns
            ``(class, figure)`` holding ``mean``, ``mean_se``, ``mean_lower`` and
            ``mean_upper`` for each class (for example ``result["Plus"]``), with
            endpoints in ``(0, 1)`` from the logit delta method.
        """
        found = mean_interval(
            self._require_fitted(), X, level=level, covariance=covariance, offsets=offsets
        )
        self._warn_if_hand_edited()
        return found

    def predict_parameters(
        self,
        X: FrameLike | EagerFrame,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> pd.DataFrame:
        """Return every fitted distribution parameter as a DataFrame.

        Columns follow ``parameter_names_``. Values are on each parameter's
        natural scale after applying its inverse link. Gaussian columns are
        ``"location"`` and ``"scale"``; Tweedie columns are ``"mean"``,
        ``"dispersion"`` and ``"power"``. Frame indices are preserved.
        Rows scored at a separated categorical level, ``OrderedCategorical``
        special or numeric value use the fitted value and
        produce a ``SeparationWarning``, as in :meth:`predict`. Missing or
        non-finite values in any column read as a number raise ``ValueError``
        naming the column, here and in every other method that scores rows.

        Column offsets resolve from ``X``. Array sources require
        ``offsets={parameter: new_array_sum}``; a mixed declaration adds its
        columns to that replacement once. Column-only declarations refuse a
        second offset. Predictors without declarations retain the optional
        prediction mapping and its zero default. Values are on the link scale.
        """
        model = self._require_fitted()
        values = model.predict_parameters(X, offsets=offsets)
        warn_on_separated_prediction(model.compiled_predictors, X)
        return pd.DataFrame(
            values,
            columns=self.parameter_names_,
            index=row_index(X, len(values)),
        )

    def predict(
        self,
        X: FrameLike | EagerFrame,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64] | pd.DataFrame:
        """Return the conditional mean for each row with a built-in family.

        Predictions use the response scale supplied to fitting. For example,
        ``LogNormalLS`` returns a mean on the original positive response
        scale. A Gaussian model fitted to a manually logged response returns
        a mean of that logged response. ``BoxCoxTLSS`` is the exception: it
        returns the median, ``predict_quantile(X, 0.5)``, because its
        conditional mean may not exist.

        Vector families return a DataFrame with their component columns and
        ``X``'s index. Dirichlet columns are the mean shares ``alpha / sum(alpha)``.
        Scalar families return a one-dimensional array.

        Custom families define their own default prediction quantity. Use
        ``predict_parameters`` for the complete parameter table and
        ``predict_quantile`` for a chosen conditional quantile. For an
        interval around this mean, see :meth:`mean_interval`.

        A row whose predictor for a parameter leaves its link's domain has no
        value of that parameter (``eta <= 0`` under a negative-power
        ``PowerLink``): it predicts NaN, with one warning naming it, as
        ``SuperGLM.predict`` does; so do ``predict_parameters`` (in that
        parameter's column), ``predict_cdf`` and ``predict_quantile``. A score
        of such a row is refused.

        Rows scored at a separated categorical level, ``OrderedCategorical``
        special or numeric value in a parameter used by the
        default prediction produce one ``SeparationWarning``.
        """
        model = self._require_fitted()
        values = model.predict(X, offsets=offsets)
        warn_on_separated_prediction(
            model.compiled_predictors,
            X,
            parameters=getattr(model.family, "default_prediction_parameters", None),
        )
        if isinstance(model.family, VectorDefaultPredictionFamily):
            return pd.DataFrame(
                values,
                columns=model.family.default_prediction_columns,
                index=row_index(X, len(values)),
            )
        return values

    def predict_cdf(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray | float,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Return ``P(Y <= y)`` per row; ``y`` is a scalar or one value per row.

        A model fitted to rates with prior ``sample_weight`` evaluates the
        unit-weight distribution: ``y=0`` is the probability of a zero outcome
        over one unit of weight, regardless of each row's weight.

        Rows whose linear predictor leaves a link's declared domain, or whose
        predicted parameters define no distribution, return ``NaN`` with a
        warning.
        """
        return self._require_fitted().predict_cdf(X, y, offsets=offsets)

    def predict_zero(
        self, X: FrameLike | EagerFrame, *, offsets: Mapping[str, NDArray] | None = None
    ) -> pd.DataFrame:
        """Return each row's predicted point-mass probabilities under the unit-weight law.

        Available for any scalar family with a point mass (``Hurdle``,
        ``ZIP``, ``ZINB``, ``ZIT``, ``PoissonLS``, ``NegativeBinomialLS``,
        ``TweedieLSS``, and ``BetaLSS`` with ``zeros=True`` or ``ones=True``).
        Rows whose predicted parameters leave the link or distribution domain return
        ``NaN`` with a warning, as in :meth:`predict_cdf`.

        Parameters
        ----------
        X : DataFrame or mapping
            Feature values for the rows to predict.
        offsets : mapping of str to array-like, optional
            Per-predictor link-scale offsets aligned to ``X``.

        Returns
        -------
        pandas.DataFrame
            Indexed like ``X``, with column ``zero`` for ``P(Y = 0)``. For
            ``BetaLSS`` with ``ones=True``, also includes column ``one`` for
            ``P(Y = 1)``. For ``ZIP``, ``ZINB`` and ``ZIT``, also includes ``extra``
            (the structural extra-zero probability: equal to ``extra_zero`` from
            :meth:`predict_parameters` without ``tied=True``, or derived from ``mean``,
            ``zero_level`` and ``zero_slope`` with ``tied=True``) and ``own`` (the
            base distribution's zeros among the remaining rows), with
            ``zero = extra + own``.

        Raises
        ------
        NotImplementedError
            If the fitted family has no point mass.
        """
        values = self._require_fitted().predict_zero(X, offsets=offsets)
        return pd.DataFrame(values, index=row_index(X, len(values["zero"])))

    def predict_pdf(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray | float,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Return each row's fitted probability density at ``y``.

        Evaluates each row's unit-weight parent law at ``y`` (one amount or one
        per row), matching the law reported by :meth:`predict_cdf` regardless of
        any weights, truncation or censoring used at fit time. Amounts outside
        the family's response support (including ``+inf`` and ``-inf``) return
        ``0.0``; rows whose linear predictor leaves a link's declared domain,
        or whose predicted parameters define no distribution, return ``NaN``
        with a warning. Experimental: its name, arguments and
        return layout may change in a minor release without a deprecation
        period; its numbers are tested like the rest of superglm.

        Parameters
        ----------
        X : DataFrame or EagerFrame
            Rows to evaluate.
        y : float or array-like of shape (n_rows,)
            Unit-free response amount(s) at which to evaluate the density.
        offsets : mapping of str to array-like, optional
            Prediction-time link-scale offsets, as in :meth:`predict_parameters`.

        Returns
        -------
        ndarray of shape (n_rows,)
            Read-only float64 density values.

        Raises
        ------
        NotImplementedError
            If the family has no continuous scalar density (``TweedieLSS``,
            ``NegativeBinomialLS``, ``PoissonLS``, ``ZIP``, ``ZINB``,
            ``ZIT``, ``Hurdle``, or ``DirichletLSS``); use
            :meth:`predict_cdf` where available or :meth:`predict_parameters`.
        ValueError
            If any amount in ``y`` is missing (``NaN``), or if an in-support
            amount lies too far from its row's law to evaluate in float64
            (naming the offending rows).

        Notes
        -----
        Computed as the exponential of the family's own unit-weight complete
        log-likelihood, agreeing with closed-form densities to float64 rounding
        (within ``7e-16`` relative on ordinary laws).
        """
        warn_experimental("predict_pdf")
        return self._require_fitted().predict_pdf(X, y, offsets=offsets)

    def predict_mean_excess(
        self,
        X: FrameLike | EagerFrame,
        v: NDArray | float,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Return each row's expected excess ``E[Y - v | Y > v]`` at ``v``.

        Evaluates the expected amount by which a claim exceeds ``v`` given that
        it does, under each row's unit-weight parent law, for a finite scalar
        or per-row ``v``. At or below the lower end of the response support the
        result is the row's mean minus ``v``; where the row's mean is infinite
        (as :meth:`predict` reports), the result is ``inf``; rows whose linear
        predictor leaves a link's declared domain, or whose predicted parameters
        define no distribution, return ``NaN`` with a warning. Experimental: its
        name, arguments and return layout may change in a minor release without
        a deprecation period; its numbers are tested like the rest of superglm.

        Parameters
        ----------
        X : DataFrame or EagerFrame
            Rows to evaluate.
        v : float or array-like of shape (n_rows,)
            Finite unit-free threshold amount(s).
        offsets : mapping of str to array-like, optional
            Prediction-time link-scale offsets, as in :meth:`predict_parameters`.

        Returns
        -------
        ndarray of shape (n_rows,)
            Read-only float64 mean excess values.

        Raises
        ------
        NotImplementedError
            If the family does not support mean excess (``TweedieLSS``,
            ``NegativeBinomialLS``, ``PoissonLS``, ``ZIP``, ``ZINB``,
            ``ZIT``, ``Hurdle``, or ``DirichletLSS``); use
            :meth:`predict_cdf` where available or :meth:`predict_parameters`.
        ValueError
            If any amount in ``v`` is missing (``NaN``) or infinite.

        Notes
        -----
        Evaluated directly from tail-safe positive forms and continued
        fractions rather than ``expected_shortfall(F(v)) - v``, avoiding
        cancellation deep in the tail (survivals down to ``1e-300`` and below).
        On ordinary laws, relative error is a few multiples of unit roundoff
        ``u = 2**-53`` across the covered families, up to about ``1.4e-12`` in
        the body of ``GeneralizedGammaLSS`` at ``scale = 0.01`` (``2e-14`` in
        its tail). For ``GeneralizedGammaLSS`` at negative shape ``Q``, the
        tail branch uses a continued fraction for the gamma mean deficit
        derived by this project and checked against high-precision arithmetic
        (``mpmath``) to ``0.3 u``; it is not formally proved.
        """
        warn_experimental("predict_mean_excess")
        return self._require_fitted().predict_mean_excess(X, v, offsets=offsets)

    def predict_quantile(
        self,
        X: FrameLike | EagerFrame,
        p: NDArray | float,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Return the ``p``-quantile per row; ``p`` is a scalar or one value per row in (0, 1).

        A model fitted to rates with prior ``sample_weight`` evaluates the
        unit-weight distribution, as in :meth:`predict_cdf`. For a count
        family, each quantile is the smallest whole count whose cumulative
        probability is at least ``p``.

        Rows whose linear predictor leaves a link's declared domain, or whose
        predicted parameters define no distribution, return ``NaN`` with a
        warning.
        """
        return self._require_fitted().predict_quantile(X, p, offsets=offsets)

    def training_telemetry(self) -> SuperLSSTrainingTelemetry:
        """Return immutable audit metadata for the accepted fitted revision."""
        model = self._require_fitted()
        result = model.fitted_result
        dimensions = {
            state.name: state.coefficient_slice.stop - state.coefficient_slice.start
            for state in model.layout.predictors
        }
        n_parameters = len(result.parameter_names)
        return SuperLSSTrainingTelemetry(
            model_type="SuperLSS",
            family=family_label(model.family),
            parameter_names=result.parameter_names,
            curvature_policy=model.fit_state.requested_solver_config.coefficient_curvature,
            n_observations=model.null_model.n_observations,
            predictor_dimensions=dimensions,
            total_dimension=model.layout.n_coefficients,
            curvature_channels=n_parameters * (n_parameters + 1) // 2,
            discrete=self._discrete,
            n_bins=self._n_bins_config() if self._discrete else None,
            inner_iterations=result.n_inner_iter,
            smoothing_iterations=result.n_smoothing_iter,
            smoothing_convergence_reason=self.smoothing_convergence_reason_,
            smoothing_certified=self.smoothing_certified_,
            smoothing_unresolved_upper_bound=self.smoothing_unresolved_upper_bound_,
            converged=result.converged,
            rank=result.rank,
            backtracking_steps=model.result.backtracking_steps,
            curvature=result.curvature_telemetry,
            execution_backend_identifier=model.result.execution_backend_identifier,
            resolved_chunk_size=model.result.resolved_chunk_size,
        )

    # ------------------------------------------------------------------ #
    # Inference suite
    #
    # Every method below is a delegation to a builder in
    # ``superglm.distributional``; no statistics live in this module.  Two
    # things are resolved here and nowhere else: which frame the term grids
    # sweep, and which slot a ``sample_weight`` belongs in under the model's
    # declared weight contract.
    # ------------------------------------------------------------------ #

    def _retained_positions(
        self, n_observations: int, sample_weight: NDArray | None
    ) -> NDArray[np.intp] | None:
        """Rows a residual payload keeps, or ``None`` when it keeps every row.

        A zero weight drops a row from the fit, and the residual payload drops
        it too, so a covariate given beside ``X`` has to be cut the same way
        before it can be binned against those residuals.
        """
        if sample_weight is None:
            return None
        resolved = resolve_likelihood_weights(
            sample_weight, n_observations=n_observations, contract=self._weight_contract
        )
        positions = np.asarray(resolved.input_positions, dtype=np.intp)
        return None if len(positions) == n_observations else positions

    def _retained_design(
        self,
        X: FrameLike | EagerFrame,
        sample_weight: NDArray | None,
        offsets: Mapping[str, NDArray] | None,
    ) -> tuple[EagerFrame, Mapping[str, NDArray] | None]:
        """The frame and offsets on the rows a residual payload keeps."""
        frame = as_eager_frame(X)
        positions = self._retained_positions(len(frame), sample_weight)
        if positions is None:
            return frame, offsets
        from superglm.distributional.offsets import take_prediction_replacements

        return (
            as_eager_frame(frame.take_rows(positions)),
            take_prediction_replacements(self._predictors, frame, offsets, positions),
        )

    def _covariate_values(
        self,
        X: FrameLike | EagerFrame,
        covariate: str | NDArray,
        *,
        name: str | None = None,
    ) -> tuple[NDArray, str]:
        """One value per row of ``X`` from a column name or an array, and its label."""
        frame = as_eager_frame(X)
        if isinstance(covariate, str):
            # A column found by its label or by its label's text, as terms are.
            column = resolve_label(covariate, frame.columns)
            if column not in frame.columns:
                raise ValueError(f"covariate {covariate!r} is not a column of X")
            return frame.column_array(column), covariate if name is None else str(name)
        if _names_a_column(covariate, frame):
            # Another column label a frame takes, such as an integer.
            label = str(covariate) if name is None else str(name)
            return frame.column_array(covariate), label
        values = np.asarray(covariate)
        if values.shape != (len(frame),):
            raise ValueError("covariate must name a column of X or give one value per row of X")
        return values, "covariate" if name is None else str(name)

    def _prior_law_weight(self, sample_weight: NDArray | None) -> NDArray | None:
        """The weight a builder reads as part of the row's own law, or ``None``.

        Under ``weight_semantics="prior"`` a weight is inside the row's
        distribution -- the Gaussian variance is ``sigma^2 / w``, the Tweedie
        dispersion ``phi / w`` -- so it belongs in the builder's ``weights=``
        slot.  Under frequency semantics it is replication and says nothing
        about one row's law, so nothing is forwarded.
        """
        if sample_weight is None or self._weight_contract.semantics != "prior":
            return None
        return sample_weight

    def _refuse_frequency_row_law(self, sample_weight: NDArray | None) -> None:
        """Refuse a non-prior weight where the builder has only a row-law slot."""
        if sample_weight is not None and self._weight_contract.semantics != "prior":
            semantics = self._weight_contract.semantics
            raise ValueError(
                f"under {semantics} semantics a sample_weight is not part of a row's own "
                "law, and this method has nowhere to put it: the predictive law of a row is "
                "its unit-weight one. Pass sample_weight=None to evaluate the unit row law, "
                "or declare weight_semantics='prior' if the weight is a reproductive precision."
            )

    def _term_training_frame(
        self, X_train: FrameLike | EagerFrame | None
    ) -> FrameLike | EagerFrame:
        """The frame the term grids sweep: the one given, else the fitted one."""
        if X_train is not None:
            return X_train
        if self._training_frame is None:
            raise RuntimeError(
                "term inference sweeps a covariate over its training range, and this model "
                "carries no training frame -- a model restored by pickle or joblib "
                "never does. "
                "Pass X_train= the frame the model was fitted on."
            )
        return self._training_frame

    def _parameter_terms(self, parameter: str, asked: tuple[str, ...] | None) -> tuple[str, ...]:
        """Terms of one predictor that have a one-dimensional effect grid."""
        fitted = self._require_fitted()
        fitted.layout.predictor(parameter)
        prefix = f"{parameter}:"
        names = tuple(
            qualified[len(prefix) :]
            for qualified in fitted.layout.term_slices
            if qualified.startswith(prefix)
        )
        if asked is not None:
            return tuple(name for name in names if name in asked)
        return tuple(name for name in names if _compiled_spec(fitted, parameter, name) is not None)

    # -- residuals and checks ------------------------------------------- #

    def residual_set(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        kind: ResidualKind = "quantile",
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        seed: int = 42,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
    ) -> ResidualSet:
        """Return the full residual payload of ``y`` under the fitted parameters.

        The payload carries the probability-integral transform of Dunn and
        Smyth (1996) and its normal inverse together with the parameters, the
        response and the weights they were read under, which is what the Q-Q,
        worm, PIT and binned checks all consume.  ``sample_weight`` is read
        under the model's declared contract: a prior weight is part of each
        row's law, so the transform is the prior-weighted one, while a
        frequency weight is replication that the checks expand.
        ``truncation`` and ``censored`` are the bounds the model was fitted
        with, read as in :meth:`fit`; pass them for rows recorded under them.
        """
        return self._residual_set(
            "residual_set",
            X,
            y,
            kind=kind,
            sample_weight=sample_weight,
            offsets=offsets,
            seed=seed,
            truncation=truncation,
            censored=censored,
        )

    def _residual_set(
        self,
        method: str,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        kind: ResidualKind = "quantile",
        sample_weight: NDArray | None,
        offsets: Mapping[str, NDArray] | None,
        seed: int,
        truncation: BoundPair,
        censored: CensoredRows,
    ) -> ResidualSet:
        """The residual payload for ``method``, which warns once if bounds go unread."""
        require_scalar_response(self.family, method)
        self._warn_bounds_unread(method, truncation, censored, stacklevel=4)
        self._warn_if_weights_left_out(y, sample_weight)
        return compute_residuals(
            self._require_fitted(),
            X,
            y,
            kind=kind,
            sample_weight=sample_weight,
            offsets=offsets,
            seed=seed,
            truncation=truncation,
            censored=censored,
        )

    def _warn_bounds_unread(
        self,
        method: str,
        truncation: BoundPair,
        censored: CensoredRows,
        *,
        stacklevel: int | None = 3,
        takes_bounds: bool = True,
    ) -> None:
        """Warn when a bounded fit's diagnostic is given no bounds to read its rows by.

        ``stacklevel=None`` warns at the first frame outside superglm.
        """
        if truncation is not None or censored is not None:
            return
        warn_bounds_unread(
            self._require_fitted(),
            method,
            stacklevel=stacklevel,
            takes_bounds=takes_bounds,
            subject="this model",
        )

    def _warn_if_weights_left_out(self, y: NDArray, sample_weight: NDArray | None) -> None:
        """Warn if ``y`` matches the fitted response when a fitted ``sample_weight`` is omitted.

        Silent when training rows were not retained (``retain_rows=False``).
        """
        rows = self._require_fitted().fit_state.retained_rows
        if sample_weight is None and rows is not None:
            weights, fit = rows.likelihood_weights, rows.likelihood_weights.provenance
            if len(y) == fit.original_count and (fit.dropped_count or not fit.all_unit):
                given = unvalidated_response(y, family=self.family, n_rows=len(y))
                if np.array_equal(given[weights.input_positions], rows.response):
                    warn_left_out("sample_weight")

    def residuals(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        kind: ResidualKind = "quantile",
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        seed: int = 42,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
    ) -> NDArray[np.float64]:
        """Return one residual per row: ``"quantile"`` or the raw ``"pit"`` value.

        This is :meth:`residual_set` with everything but the array discarded.
        A correct family makes the PIT values uniform and the quantile
        residuals standard normal, so these are the values every distributional
        diagnostic in the suite is drawn from.  ``truncation`` and ``censored``
        are the bounds the model was fitted with, read as in :meth:`fit`; pass
        them for rows recorded under them.
        """
        return self._residual_set(
            "residuals",
            X,
            y,
            kind=kind,
            sample_weight=sample_weight,
            offsets=offsets,
            seed=seed,
            truncation=truncation,
            censored=censored,
        ).values(kind)

    def check(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        covariate: str | NDArray,
        *,
        name: str | None = None,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        seed: int = 42,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
        **kwargs: Any,
    ) -> BinnedCheck:
        """Return the mean, standard deviation and skewness of the residuals per bin.

        ``covariate`` is a column name of ``X`` or an array with one value per
        row; the rows are binned as Fasiolo, Nedellec, Goude and Wood (2020)
        bin them and each moment gets a bootstrap band, so a band clear of zero
        (mean), of one (standard deviation) or of zero (skewness) marks the
        region where the fit is wrong and in which moment.  ``sample_weight``
        is read as :meth:`residual_set` reads it: a prior weight is inside each
        row's law and the row counts at most once, a frequency weight
        replicates the row, and above 100,000 occurrences the bins read a
        subset of 100,000 drawn without replacement.  Further keywords
        (``n_bins``, ``n_boot``) reach the builder.  ``truncation`` and
        ``censored`` are the bounds the model was fitted with, read as in
        :meth:`fit`; pass them for rows recorded under them.
        """
        require_scalar_response(self.family, "check")
        values, label = self._covariate_values(X, covariate, name=name)
        positions = self._retained_positions(len(as_eager_frame(X)), sample_weight)
        residuals = self._residual_set(
            "check",
            X,
            y,
            sample_weight=sample_weight,
            offsets=offsets,
            seed=seed,
            truncation=truncation,
            censored=censored,
        )
        return binned_check(
            residuals,
            values if positions is None else values[positions],
            name=label,
            seed=seed,
            **kwargs,
        )

    def check_2d(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        covariate: str | NDArray,
        other: str | NDArray,
        *,
        names: tuple[str, str] | None = None,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        seed: int = 42,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
        **kwargs: Any,
    ) -> BinnedCheck2D:
        """Return the mean residual on a two-dimensional grid of two covariates.

        Each covariate is a column name of ``X`` or an array with one value per
        row.  The tile means say where in the joint region the fit drifts, which
        a pair of one-dimensional checks cannot show; ``n_bins`` is a pair, one
        count per axis.  ``truncation`` and ``censored`` are the bounds the
        model was fitted with, read as in :meth:`fit`; pass them for rows
        recorded under them.
        """
        require_scalar_response(self.family, "check_2d")
        first, first_name = self._covariate_values(
            X, covariate, name=None if names is None else names[0]
        )
        second, second_name = self._covariate_values(
            X, other, name=None if names is None else names[1]
        )
        positions = self._retained_positions(len(as_eager_frame(X)), sample_weight)
        if positions is not None:
            first, second = first[positions], second[positions]
        residuals = self._residual_set(
            "check_2d",
            X,
            y,
            sample_weight=sample_weight,
            offsets=offsets,
            seed=seed,
            truncation=truncation,
            censored=censored,
        )
        return binned_check_2d(residuals, first, second, names=(first_name, second_name), **kwargs)

    def actual_expected(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        covariate: str | NDArray,
        *,
        name: str | None = None,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        above: ArrayLike | None = None,
        **kwargs: Any,
    ) -> ActualExpected:
        """Return the realised against the predicted total per bin of a covariate.

        Every number in the table is a ratio of weighted sums -- ``sum w y``
        over ``sum w mu_hat`` -- so on a rate target with exposure weights it
        reads as total cost over total expected cost, never as the mean of
        per-row ratios.  ``sample_weight`` is that aggregation weight, and it
        also fixes the standard error's law: prior weights put the weight
        inside each row's distribution, frequency weights replicate the row.

        With ``above`` set to a scalar or one amount per row of ``X`` (aligned
        by position), each bin counts rows whose outcome strictly exceeds the
        amount (``actual``) against the sum of their exceedance probabilities
        (``expected``); an outcome equal to the amount is not counted. For
        counts, ``above=0`` counts positive outcomes and ``above=1`` counts
        outcomes of two or more; on continuous outcomes, ``above=25_000``
        counts large outcomes and ``above=X["threshold"]`` compares each row
        against its own threshold.

        For a rate model fitted with prior ``sample_weight``, ``above`` is
        interpreted on the rate scale: ``above=0`` still counts positive
        outcomes, whereas ``above=1`` counts rates above one per unit weight;
        pass ``above=1.5 / sample_weight`` for outcomes of two or more events
        (halfway between one and two so rate rounding does not affect the
        count), or ``above=10_000 / sample_weight`` for totals above 10,000.
        For a count model, outcomes that are not whole counts on their row are
        refused. ``ratio_se`` reflects outcome variability given the fitted
        model, not parameter estimation error.
        """
        require_scalar_response(self.family, "actual_expected")
        self._warn_bounds_unread("actual_expected", None, None, takes_bounds=False)
        self._warn_if_weights_left_out(y, sample_weight)
        values, label = self._covariate_values(X, covariate, name=name)
        return actual_expected_check(
            self._require_fitted(),
            X,
            y,
            values,
            name=label,
            sample_weight=sample_weight,
            offsets=offsets,
            above=above,
            **kwargs,
        )

    def offset_check(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        parameter: str | None = None,
        offset_source: Any = None,
        n_bins: int = 10,
        edges: Any = None,
        alpha: float = 0.05,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
    ):
        """Check one parameter's offset: actual over expected by band, and its free slope.

        The same as :func:`superglm.offset_check` on this model. The bands read
        the predicted mean whichever parameter's offset cuts them; the slope is
        that parameter's own. ``parameter`` (a name or a label such as ``"CV"``)
        defaults to the only parameter with an offset. Censored or truncated
        rows have no complete actual total and are refused; after a bounded fit,
        pass ``truncation=(None, None)`` for complete rows.

        Returns
        -------
        OffsetCheck
        """
        from superglm.offset_diagnostics import offset_check

        return offset_check(
            self,
            X,
            y,
            sample_weight=sample_weight,
            offsets=offsets,
            parameter=parameter,
            offset_source=offset_source,
            n_bins=n_bins,
            edges=edges,
            alpha=alpha,
            truncation=truncation,
            censored=censored,
        )

    def curve_check(self, *, k: int | None = None, cluster: Any = None) -> pd.DataFrame:
        """Check whether each parameter's fitted curves miss a pattern their rows leave.

        Works as :meth:`superglm.SuperGLM.curve_check`, with one row per smooth
        term of every distribution parameter (named in ``parameter``). Savings
        are on the ``-2 * log_likelihood`` scale, estimating the drop in
        ``-2 * log_likelihood + 2 * effective_df`` on as many new rows from the
        same population with every other curve and parameter held fixed; where
        the other parameters would move too, a refit can save more or less than is said.
        Candidate basis sizes and held-off values are evaluated without
        refitting, and ``summary()`` does not run this check.

        On a converged ``fit_reml`` fit without fit-time ``cluster=`` or an
        estimated ``change_point()`` (and with ``k=None``), each curve with one
        estimated smoothing penalty and no shape rule that came out straight
        (or flat, for a closed or first-order curve) is also checked for a bent
        curve with a lower REML criterion. Where the estimated saving clears the
        thresholds, a confirming refit runs without changing the fitted
        estimates; if it converges with a lower criterion, ``try`` prints the
        ``fit_reml(X, y, lambdas={...})`` call (repeat your own other arguments)
        and ``note`` gives the criterion drop.

        An empty ``try`` cell does not prove a curve is large enough, and a
        saving that only just clears the thresholds reads high on average.
        Curves with multiple penalty orders (``m=(1, 2)``) are left unchecked
        when smoothing is estimated, because a refit can settle on different
        smoothing; refit with a larger ``k`` to check them.

        Parameters
        ----------
        k : int, optional
            Evaluate this basis size (at least 3) for every curve instead of
            searching across sizes, held-off values or straight-line refits.
        cluster : array-like, optional
            Group label for each row passed to the fit when rows are not
            independent. No saving is reported when a curve would use degrees of
            freedom for half the clusters or more.

        Returns
        -------
        pandas.DataFrame
            Columns ``parameter``, ``term``, ``k``, ``try``, ``saves``,
            ``saves_se``, ``values`` (``above`` or ``below`` the parameter
            curve) and ``note``. Rows with something to type in ``try`` come
            first, then the remaining rows, each group sorted by descending
            ``saves``, the figure of the change in ``try`` or, where that is
            empty, of the best change looked at. ``attrs["explained"]`` holds
            ``-2 * log_likelihood`` saved against the intercept-only model.

        Raises
        ------
        RuntimeError
            If the model is unfitted, was fitted with ``retain_rows=False``, or
            was edited by hand.
        TypeError
            If ``k`` is not an integer.
        ValueError
            If ``k`` is smaller than 3, or if ``cluster`` does not match the
            number of rows passed to the fit.
        """
        from superglm.curve_diagnostics import lss_curve_check

        return lss_curve_check(self, k=k, cluster=cluster)

    def calibration(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        **kwargs: Any,
    ) -> CalibrationPayload | dict[Hashable, MeanReliability]:
        """Return interval coverage, tail totals, quantile calibration and reliability.

        Four questions in one payload, in the sense of Gneiting, Balabdaoui and
        Raftery (2007): does the central interval hold at each level, does the
        expected count of exceedances match the realised one at each threshold,
        does each predicted quantile leave the right fraction of rows above it,
        and is the exceedance forecast reliable (the CORP diagram of
        Dimitriadis, Gneiting and Jordan 2021).  ``sample_weight`` is read as
        :meth:`residual_set` reads it: a prior weight is inside each row's law
        and the row counts at most once, and a frequency weight replicates the
        row.  Above 100,000 occurrences CORP and the randomised coverage and
        quantiles read a subset of 100,000 drawn without replacement, while
        continuous coverage and the tail totals read every row.  ``levels``,
        ``thresholds`` and ``quantile_grid`` reach the builder.

        For a rate model fitted with prior ``sample_weight``, ``thresholds``
        are evaluated on the rate scale: for example, on claims per year a
        threshold of 1 counts rows with more than one claim a year. To count
        rows with more than one raw event regardless of weight, use
        :meth:`actual_expected` with ``above=1.5 / sample_weight``.

        For ``MultinomialLSS``, returns a dict mapping each class label to its
        :func:`~superglm.mean_reliability` result (observed class counts against
        expected counts), forwarding ``kwargs`` to ``mean_reliability``.
        """
        table = class_calibration if isinstance(self.family, ClassFamily) else calibration_payload
        if table is calibration_payload:
            require_scalar_response(self.family, "calibration")
        self._warn_bounds_unread("calibration", None, None, takes_bounds=False)
        self._warn_if_weights_left_out(y, sample_weight)
        return table(
            self._require_fitted(),
            X,
            y,
            sample_weight=sample_weight,
            offsets=offsets,
            **kwargs,
        )

    def scores(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        which: Sequence[str] = ("log", "crps"),
        thresholds: Sequence[float] = (),
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Return one column of proper scores per requested rule, one row per row.

        The log score and the continuous ranked probability score of Gneiting
        and Raftery (2007) are both proper, so a lower mean is evidence for the
        model that produced it; ``thresholds`` adds one threshold-weighted CRPS
        column per value, which scores the tail above that point alone.  Every
        column reads ``sample_weight`` under the fitted model's contract: prior
        weights select the row's weighted predictive law, while frequency
        weights return the compressed contribution of the repeated unit law.
        ``truncation`` and ``censored`` are the bounds the model was fitted
        with, read as in :meth:`fit`; CRPS and ``thresholds`` require a scalar
        family and complete rows, so pass ``which=("log",)`` for vector
        families (such as ``DirichletLSS``) and for truncated or censored rows.

        For ``MultinomialLSS``, pass ``which=("log", "brier")`` or ``which=("log",)``;
        the Brier score sums squared probability errors over all classes on ``[0, 2]``.
        """
        self._warn_bounds_unread("scores", truncation, censored)
        self._warn_if_weights_left_out(y, sample_weight)
        return score_table(
            self._require_fitted(),
            X,
            y,
            which=which,
            thresholds=thresholds,
            sample_weight=sample_weight,
            offsets=offsets,
            truncation=truncation,
            censored=censored,
            **kwargs,
        )

    def compare(
        self,
        other: SuperLSS | DenseDistributionalModel,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        which: str | float | None = None,
        by: str | Sequence[Any] | NDArray | None = None,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        a_offsets: Mapping[str, NDArray] | None = None,
        b_offsets: Mapping[str, NDArray] | None = None,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
        **kwargs: Any,
    ) -> Comparison:
        """Return the paired score difference against another fitted candidate.

        The comparison is paired row by row, so its standard error is that of
        the mean difference and not of two independent means; ``by`` splits it
        into segments, and ``murphy_quantile`` adds the Murphy diagram of Ehm,
        Gneiting, Jordan and Krüger (2016), which shows at which thresholds one
        candidate's advantage actually comes from; ``murphy="mean"`` adds the mean
        Murphy diagram of the two predicted means with its sup-t band instead
        (``alpha`` and ``seed`` set the band's level and draws).
        ``clusters`` (a column or labels, such as a policy key over repeated years)
        makes every standard error cluster-robust on ``G - 1`` degrees of freedom,
        the Murphy diagram's included.
        ``sample_weight`` follows
        the candidates' declared likelihood-weight semantics; incompatible
        non-unit semantics are refused.  A negative mean difference favours
        this model.
        ``which`` accepts ``"log"``, ``"crps"`` or a mean score, interpreted and
        defaulted as in :func:`superglm.compare`; ``Comparison.score`` names the
        score used.
        Use ``a_offsets`` and ``b_offsets`` for different predictor offsets;
        ``offsets`` is shared shorthand and cannot be mixed with either.
        ``truncation`` and ``censored`` are the bounds the rows were recorded
        under, read as in :meth:`fit`: such rows are compared by the log score of
        each row's bounded law, as :func:`superglm.compare` compares them, and
        ``truncation=(None, None)`` says the rows come from a complete source.
        """
        candidate = other._require_fitted() if isinstance(other, SuperLSS) else other
        if not isinstance(candidate, DenseDistributionalModel):
            raise TypeError(
                f"SuperLSS.compare compares two fitted SuperLSS models; got "
                f"{type(other).__name__}. Use superglm.compare(a, b, X, y), which also accepts a "
                'SuperGLM or a Splice; pass which="log" to compare whole distributions.'
            )
        from superglm.evaluation.paired import compare

        return compare(
            self,
            candidate,
            X,
            y,
            which=which,
            by=by,
            sample_weight=sample_weight,
            offsets=offsets,
            a_offsets=a_offsets,
            b_offsets=b_offsets,
            truncation=truncation,
            censored=censored,
            **kwargs,
        )

    # -- per-parameter term inference ------------------------------------ #

    def rating_table_payload(
        self,
        X: FrameLike | EagerFrame,
        sample_weight: NDArray | None = None,
        *,
        offsets: Mapping[str, NDArray] | None = None,
        offset_kind: str = "auto",
        offset_max_exact_levels: int = 20,
    ):
        """Build one rating-table set per parameter on any link.

        Each parameter's table set contains a base and one block per term, interaction and offset.
        On a log or floored log link the values are multiplicative relativities (for example,
        mean, Gamma CV, log-normal sigma above its floor, or negative-binomial overdispersion
        ``1 / theta``); on a logit link they are odds ratios; on any other link they are additive
        amounts on the link scale. Each table's ``rule`` and ``note`` state how the model
        parameter follows from its base and blocks. Constant parameters on non-log links and
        parameters containing a term without an exact table are listed in ``omitted``. ``X``
        supplies each level's weight and column offsets, and ``offsets`` matches
        :meth:`predict_parameters`. :meth:`export_rating_tables` writes the payload to Excel.
        """
        from superglm.export.lss_rating_tables import build_lss_rating_table_payload

        return build_lss_rating_table_payload(
            self,
            X,
            sample_weight,
            offsets=offsets,
            offset_kind=offset_kind,
            offset_max_exact_levels=offset_max_exact_levels,
        )

    def export_rating_tables(
        self,
        file_path: str | Path,
        X: FrameLike | EagerFrame,
        sample_weight: NDArray | None = None,
        **kwargs: Any,
    ) -> Path:
        """Write :meth:`~superglm.SuperLSS.rating_table_payload` as a workbook: a sheet per parameter.

        A summary sheet follows. ``kwargs`` are those of
        :meth:`~superglm.SuperLSS.rating_table_payload`, plus ``format``. Returns the path.
        """
        from superglm.export.lss_rating_tables import export_lss_rating_tables

        return export_lss_rating_tables(self, file_path, X, sample_weight, **kwargs)

    def term_inference(
        self,
        parameter: str,
        term: str,
        *,
        covariance: CovarianceChoice = "fixed",
        X_train: FrameLike | EagerFrame | None = None,
        **kwargs: Any,
    ) -> ParameterTermEffect:
        """Return one term of one parameter on that parameter's link scale.

        The term is swept over its training range with every other covariate
        held at its training centre, and carries the Bayesian pointwise band of
        Marra and Wood (2012) beside the max-deviation simultaneous band of
        Ruppert, Wand and Carroll (2003).  The sweep needs the frame the model
        was fitted on: it is kept by reference at ``fit``/``fit_reml`` but does
        not survive pickling, so a restored model must be given
        ``X_train=``.
        """
        effect = term_effect(
            self._require_fitted(),
            self._term_training_frame(X_train),
            parameter,
            term,
            covariance=covariance,
            **kwargs,
        )
        self._warn_if_hand_edited(term=f"{parameter}:{term}")
        return effect

    def term_test(
        self,
        parameter: str,
        term: str,
        *,
        covariance: CovarianceChoice = "fixed",
        X_train: FrameLike | EagerFrame | None = None,
        **kwargs: Any,
    ) -> TermTest:
        """Return the joint test that one term of one parameter has no effect.

        Smooth curves, polynomials, piecewise lines and smooth interactions use
        the Wood (2013) test: a Wald form on the rank-truncated pseudo-inverse
        of the term's Bayesian covariance, with the rank tied to the term's
        effective degrees of freedom; because the scale is itself modelled, the
        reference is chi-squared rather than F. Each row of a smooth term is
        weighted by the information it carries for that parameter in the fit
        (combining its sample weight and local curvature), matching mgcv and
        ``SuperGLM``; ``n_points`` is ignored. When a fit-time shape rule binds,
        smooth terms, closed curves and ``"fs"`` interactions are tested on the
        unconstrained fit's information and influence alongside its covariance.
        An ordered
        factor with a spline is tested as a smooth curve, and an ``"fs"``
        interaction uses a restricted likelihood ratio test with a deterministic
        simulated null distribution. Factors, ordered factors without a spline,
        special levels, categorical cells, numeric-by-level slopes,
        jumps, kinks and blank-row levels use the Wald chi-square of their
        coefficient block, with one degree of freedom per identified coefficient
        (excluding separated levels or cells). A random effect uses Wood (2013,
        *Biometrika* 100(4), 1005-1010), whose ``rank`` is its effective degrees
        of freedom; a closed curve with ``period=``, and an interaction with the
        whole of one, use a shrunk chi-square test weighted by the term's own
        influence eigenvalues. Like :meth:`term_inference`, this method expects
        the training frame, so a restored model needs ``X_train=``.
        """
        test = term_test(
            self._require_fitted(),
            self._term_training_frame(X_train),
            parameter,
            term,
            covariance=covariance,
            **kwargs,
        )
        self._warn_if_hand_edited(term=f"{parameter}:{term}")
        return test

    def change_point(self, point: ChangePoint) -> FoundChangePoint:
        """Where the fit put a change point, and how the other positions compare.

        Parameters
        ----------
        point : ChangePoint
            The :func:`~superglm.change_point` a term was given.

        Returns
        -------
        FoundChangePoint
            The position, and one entry per position searched. Its terms carry
            their parameter's name, as in ``"mean:x"``.

        Raises
        ------
        KeyError
            If no term of the model uses ``point``.
        RuntimeError
            If the model is not fitted.
        """
        declared = (
            change_points_of(spec)
            for predictor in self._predictors
            for spec in predictor.features.values()
        )
        if not any(point in points for points in declared):
            raise KeyError("this change point is not in the model's terms")
        self._require_fitted()
        return next(found for found in self.change_points if found.point == point)

    @property
    def change_points(self) -> tuple[FoundChangePoint, ...]:
        """What the fit found for every change point, in order of declaration."""
        return () if self._model is None else found_change_points(self._model)

    def to_python(self) -> str:
        """The model as Python that, run on the rows it was fitted on, fits this model again.

        Each term is one variable, places are ``sg.change_point`` objects, and the fit call
        is the one a refit replays, with the non-default fit settings from the model's fit
        call (row-level bounds such as ``truncation`` and ``censored`` are noted at the head).
        Anything the text cannot carry, such as hand edits, is a ``#`` line at its head.
        """
        from superglm.model_code import python_text

        return python_text(self)

    def to_c(self, *, within: float | None = None, name: str = "score") -> str:
        """Return the fitted model as a self-contained C99 header with one function per parameter.

        Use this when a compiled C or C++ program, another language calling C, or a small device
        needs single-row parameter predictions in nanoseconds without Python. With
        ``name="wind"``, a location-and-scale model defines ``wind_location(...)`` and
        ``wind_scale(...)``. Each function returns one row's entry of :meth:`predict_parameters`
        for that parameter to floating-point rounding. It takes only the columns its own parameter
        reads, in term order, followed by ``double offset`` if that parameter has an offset (the
        sum of its offsets). A parameter with no terms and no offset takes ``void``.

        The comment at the top of the header states which function matches :meth:`predict`, or
        states that no single function returns it when :meth:`predict` combines several parameters
        (such as ``ZIP(parametrisation="base")`` or ``LogNormalLS(parametrisation="location")``).
        :meth:`predict` is ``NaN`` on every row where any function is, so check them all before
        using the mean. For families that admit rows whose parameters together form no valid
        distribution, :meth:`predict_parameters` puts ``NaN`` in the mean column (and
        :meth:`predict` returns ``NaN``), whereas the C function for the mean reads only its own
        columns and returns its value; the header comment notes this where applicable. Blanks,
        unseen levels, extrapolation, refused inputs, thread safety and compiler requirements follow
        :meth:`SuperGLM.to_c <superglm.SuperGLM.to_c>`: the header needs only ``<math.h>`` and
        ``<stdint.h>``, compiles as C99 or C++, and refuses ``-ffast-math``. Two parameters reading
        the same factor each define their own ``enum`` constants, because their fitted levels can
        differ.

        Parameters
        ----------
        within : float, optional
            Write each curve as a look-up table of whole numbers, keeping each function within
            ``within`` of :meth:`predict_parameters` on the scale of its own linear predictor,
            along with a whole-number ``<name>_<parameter>_core()`` helper. See
            :meth:`SuperGLM.to_c <superglm.SuperGLM.to_c>`.
        name : str, default "score"
            Prefix for the generated C function names: a free C identifier of at most 31
            characters. Each parameter name is appended after an underscore (sanitised to a free
            C identifier).

        Returns
        -------
        str
            Text of the self-contained C99 header (also valid C++).

        Raises
        ------
        NotImplementedError
            If any parameter contains a term, interaction or link refused by
            :meth:`SuperGLM.to_c <superglm.SuperGLM.to_c>`, including a curve by factor with
            ``within`` set or a custom link.
        ValueError
            If ``name`` is not a free C identifier, ``within`` is not a positive finite number,
            or the requested ``within`` exceeds the cell limit or 32-bit whole-number precision.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import superglm as sg
        >>> rng = np.random.default_rng(0)
        >>> X = pd.DataFrame({"hour": rng.uniform(0, 24, 800)})
        >>> y = rng.normal(np.sin(X["hour"] / 4), 0.2 + 0.02 * X["hour"])
        >>> model = sg.SuperLSS(
        ...     sg.GaussianLS(), location=[sg.s("hour")], scale=[sg.s("hour")]
        ... ).fit_reml(X, y)
        >>> text = model.to_c(name="wind")
        >>> "double wind_location(double hour)" in text, "double wind_scale(double hour)" in text
        (True, True)
        """
        from superglm.export.c_header import c_text
        from superglm.export.lss_c_header import parameters_text

        return c_text(self, within, name, parameters_text)

    def summary(
        self,
        *,
        covariance: CovarianceChoice = "fixed",
        X_train: FrameLike | EagerFrame | None = None,
    ) -> pd.DataFrame:
        """Return a summary ``DataFrame`` by parameter, displayed as a structured report.

        When printed or shown in a notebook, the returned object displays a
        report grouped by parameter: each term's test followed by the levels of
        each factor and ordered factor, each cell of a categorical interaction,
        each slope by level and each knot of a broken line — with coefficient,
        standard error, z-value, p-value and 95% interval on the link scale,
        measured from the term's base as :meth:`term_contributions` measures
        it. Random effects, curves by level and surfaces show their test line
        (and curve diagnostics where applicable) without per-level rows. These
        per-level lines appear in the report only and are not columns of the
        underlying ``DataFrame``. Beside an interaction, a factor's levels and
        test hold at the other factor's base level, at ``0`` of a ``Numeric``,
        or at a curve's average over the training rows.

        As a ``DataFrame``, the table has one row per intercept and per term
        (plus separate rows for special levels, non-categorical ``(missing)``
        levels, jumps, kinks and each curve of a curve-by-level interaction),
        holding effective degrees of freedom, the single smoothing parameter
        where a term has exactly one (``NaN`` when a term has two or more,
        whereas the report prints all of them), test statistic, rank and
        p-value, the estimate and standard error for single-coefficient rows
        and the intercept (at every factor's base level; a special-level row's
        ``estimate`` is against the ordered levels' average), and a ``note``
        column where applicable. Any pandas operation on the table (such as
        ``summary().copy()``, slicing or rounding), or editing it in place,
        yields or displays as a plain ``DataFrame`` showing its columns. To
        compare with a saved copy, call ``summary.compare(saved)``. Like
        :meth:`term_test`, a restored model needs ``X_train=``.

        See Also
        --------
        curve_check : Check whether each parameter's curves need more functions; not run by ``summary()``.
        """
        from superglm.distributional.summary_report import summary

        table = summary(
            self._require_fitted(), self._term_training_frame(X_train), covariance=covariance
        )
        self._warn_if_hand_edited(withheld=True)
        return table

    # -- the posterior primitive ----------------------------------------- #

    def posterior_draws(
        self,
        n_draws: int = 1000,
        *,
        covariance: CovarianceChoice = "fixed",
        seed: int = 42,
    ) -> PosteriorDraws:
        """Return coefficient draws from the Bayesian posterior of the fit.

        The draws are ``N(beta_hat, V)`` in the fit's own global coordinates,
        which is the posterior of Marra and Wood (2012) with the smoothing
        parameters held at their estimates; ``covariance="corrected"`` asks
        instead for the smoothing-uncertainty correction of Wood, Pya and
        Säfken (2016), using the fit's stored smoothing-parameter Hessian when
        available or recomputing it once from the retained training rows. A fit
        whose smoothing did not stop stationary is corrected about its own point
        with a ``ConvergenceWarning``; where no correction can be formed the
        draws use the fixed covariance, say so in a ``ConvergenceWarning``,
        and carry ``covariance_kind="fixed"``. Passing an available
        :meth:`sandwich_covariance` result draws from the robust covariance
        (``covariance_kind="robust"``). After a hand edit the draws are
        centred on the edit and keep the fit's covariance.  One draw set can be
        reused across quantities.
        """
        draws = posterior_draws(self._require_fitted(), n_draws, covariance=covariance, seed=seed)
        self._warn_if_hand_edited()
        return draws

    def posterior_bounds(
        self,
        X: FrameLike | EagerFrame,
        quantity: Quantity,
        *,
        sample_weight: NDArray | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame | tuple[pd.DataFrame, NDArray[np.float64]]:
        """Return per-row bounds on a quantity derived from the fitted parameters.

        ``quantity`` names what to push the coefficient draws through -- a
        parameter, a predictive quantile, an exceedance probability, an
        expected shortfall, or a callable of the parameter matrix -- and the
        frame reports the plug-in estimate beside the posterior mean, standard
        deviation and interval.  ``sample_weight`` is forwarded as the row's
        prior weight, since a quantile of a row at a fifth of a year's exposure
        is the quantile of its own law; under frequency semantics there is no
        such slot and the call is refused.

        For a rate model fitted with prior ``sample_weight``,
        ``("exceedance", 1)`` is the probability that a row's rate exceeds 1
        under its own prior weight.

        Compared with :meth:`mean_interval`, this method defaults to ``level=0.90``
        (rather than ``0.95``), reports the draws' average in ``mean``, and places
        :meth:`predict`'s plug-in value in ``estimate``.

        For an unseen level of a ``RandomEffect`` or ``FactorSmooth(basis="fs")``,
        each draw samples one between-level effect shared across all rows of that
        level, and one warning names the level.

        A row with no value of a parameter, at the fit or at some draws (its
        predictor leaves the link's declared domain, as ``eta <= 0`` under a
        negative-power ``PowerLink``), has no posterior: its summaries read NaN,
        with one warning, and its estimate does too where the fit gives it none.
        """
        self._refuse_frequency_row_law(sample_weight)
        bounds = posterior_bounds(
            self._require_fitted(),
            X,
            quantity,
            weights=self._prior_law_weight(sample_weight),
            **kwargs,
        )
        self._warn_if_hand_edited()
        return bounds

    def posterior_predictive(
        self,
        X: FrameLike | EagerFrame,
        n_draws: int = 200,
        *,
        sample_weight: NDArray | None = None,
        **kwargs: Any,
    ) -> NDArray[np.float64]:
        """Simulate responses for the rows of ``X`` through the family's quantile.

        With ``parameter_uncertainty=True`` each draw uses its own coefficient
        draw, so the spread is predictive and not merely conditional; ``reduce``
        collapses each block of draws before it is materialised, which is what
        makes a book-level total affordable.  ``sample_weight`` enters as the
        row's prior weight, and under frequency semantics the call is refused
        rather than simulating a law the weight does not describe.

        With ``parameter_uncertainty=True``, a ``mean`` predictor stays at its
        fitted value in every draw on rows scored at a categorical level, pair,
        or base level whose training responses are all 0 (so those rows add no
        spread), and an undetermined scalar ``theta`` stays at its fitted value
        on every row, each with one warning. Regardless of
        ``parameter_uncertainty``, rows where ``theta`` has no estimate (every
        matching training response is 0, outside count hurdles) are drawn as
        Poisson counts at the predicted mean with one warning; at a fitted
        ``theta`` near 0, nearly every draw would be 0. Where another term
        determines ``theta``, draws use the fitted law; where a fit-time cap or
        link floor keeps it finite, draws hold ``theta`` at that fitted value.

        With ``parameter_uncertainty=True``, log-linked means for the families
        listed in :meth:`portfolio` are centred as described there; the
        uncentred normal draws of :meth:`posterior_bounds` and
        :meth:`posterior_draws` average higher on a log link.

        For an unseen level of a ``RandomEffect`` or ``FactorSmooth(basis="fs")``,
        each draw samples one between-level effect shared across all rows of that
        level, and one warning names the level.

        A row with no value of a parameter, at the fit or at some draws, reads NaN
        in every draw, with one warning; a ``reduce``, which cannot leave it out,
        refuses it with ``NoPredictedMeanError``.

        For ``MultinomialLSS``, draws one class label per row from ``classes_``
        (``None`` on undetermined rows), and ``reduce`` receives blocks of class
        labels.
        """
        self._refuse_frequency_row_law(sample_weight)
        simulated = posterior_predictive(
            self._require_fitted(),
            X,
            n_draws,
            weights=self._prior_law_weight(sample_weight),
            **kwargs,
        )
        self._warn_if_hand_edited()
        return simulated

    # -- surfaces, spread and the book ----------------------------------- #

    def risk_curves(
        self,
        reference: Mapping[str, Any] | pd.Series,
        covariate: str,
        *,
        X_train: FrameLike | EagerFrame | None = None,
        **kwargs: Any,
    ) -> RiskCurves:
        """Return predicted response quantiles along one covariate, with bands.

        One reference row is swept over the covariate's training range while
        every other column is held at ``reference`` (or at its training centre),
        and each requested quantile of the predictive law is reported with a
        posterior band drawn from one shared draw set, so the curves are
        coherent with one another.  ``weights`` here are per swept point, not
        per training row: they state the exposure the curve is predicted at.

        For an unseen level of a ``RandomEffect`` or ``FactorSmooth(basis="fs")``,
        each draw samples one between-level effect shared across all rows of that
        level, and one warning names the level.
        """
        require_scalar_response(self.family, "risk_curves")
        curves = risk_curves(
            self._require_fitted(),
            self._term_training_frame(X_train),
            reference,
            covariate,
            **kwargs,
        )
        self._warn_if_hand_edited()
        return curves

    def mean_curve(
        self,
        reference: Mapping[str, Any] | pd.Series,
        covariate: str,
        *,
        X_train: FrameLike | EagerFrame | None = None,
        n_points: int = 100,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Return ``mean_interval()`` swept along one covariate.

        Holds every other column at ``reference`` (or its training centre), as in
        :meth:`risk_curves`, and indexes the returned DataFrame by the covariate's
        values (``n_points`` grid points for numeric covariates, or training levels
        for categoricals). For ``MultinomialLSS``, returns each class's probability
        curve with ``(class, figure)`` columns. Extra ``kwargs`` are forwarded to
        :meth:`mean_interval`.
        """
        from superglm.distributional.surfaces import _sweep

        frame = self._term_training_frame(X_train)
        sweep, levels, grid, _ = _sweep(
            self._require_fitted(), frame, reference, covariate, n_points
        )
        at = pd.Index(grid if levels is None else levels, name=covariate)
        return self.mean_interval(sweep, **kwargs).set_axis(at, axis=0)

    def density_fan(
        self,
        reference: Mapping[str, Any] | pd.Series,
        covariate: str,
        *,
        X_train: FrameLike | EagerFrame | None = None,
        **kwargs: Any,
    ) -> DensityFan:
        """Return the conditional response density along one covariate.

        The same sweep as :meth:`risk_curves`, but the whole density at each
        point rather than a few quantiles of it: it is the picture that shows a
        shape change -- a mass moving into the tail, a mode splitting -- which
        no set of quantile curves states outright.
        This payload supports continuous scalar families with a CDF and quantile
        function only; vector families (such as ``DirichletLSS``) and families
        with atoms or without a CDF/quantile refuse with ``NotImplementedError``.
        ``weights`` gives positive prior-law weights per swept point,
        with the unit law as the default, as in :meth:`risk_curves`.
        """
        require_scalar_response(self.family, "density_fan")
        return density_fan(
            self._require_fitted(),
            self._term_training_frame(X_train),
            reference,
            covariate,
            **kwargs,
        )

    def distribution_curve(
        self,
        row: FrameLike | EagerFrame,
        *,
        kind: str = "density",
        y: NDArray | None = None,
        n_points: int = 200,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> DistributionCurve:
        """Return one row's fitted law on a grid of amounts.

        Builds the ``DistributionCurve`` payload behind :meth:`plot_distribution`
        for a single row: its ``"density"``, ``"survival"`` (from the family's
        log upper-window probability, not ``1 - predict_cdf``), or
        ``"mean_excess"``. Without ``y``, the grid spans ``n_points`` amounts
        between the row's 0.001 and 0.999 quantiles (evenly spaced) for density
        and mean excess, or between its 0.01 and ``1 - 1e-6`` quantiles for
        survival (geometrically spaced for laws on nonnegative amounts, evenly
        spaced on the real line). Experimental: its name, arguments and return
        layout may change in a minor release without a deprecation period; its
        numbers are tested like the rest of superglm.

        Parameters
        ----------
        row : DataFrame or EagerFrame
            A single row to evaluate (for example ``X.iloc[[0]]``).
        kind : {"density", "survival", "mean_excess"}, default="density"
            Which curve to evaluate.
        y : array-like of shape (n_points,), optional
            Explicit grid of at least two finite, strictly increasing amounts.
        n_points : int, default=200
            Number of grid points when ``y`` is ``None`` (at least 2).
        offsets : mapping of str to array-like, optional
            Prediction-time link-scale offsets, as in :meth:`predict_parameters`.

        Returns
        -------
        DistributionCurve
            Frozen curve payload with ``to_json()``; also reachable as JSON via
            ``plot_data("distribution", row=row, curve=kind)``.

        Raises
        ------
        NotImplementedError
            If the family has no continuous scalar density, or no mean excess
            when ``kind="mean_excess"``.
        ValueError
            If ``row`` does not have length 1, ``kind`` is unknown,
            ``n_points < 2`` (when ``y`` is ``None``), or ``y`` is not a 1-D
            strictly increasing finite array of at least two amounts.

        Notes
        -----
        A row whose predictor leaves a link's declared domain returns ``NaN`` in
        ``values``, ``mean``, and ``parameters`` with a warning.
        """
        warn_experimental("distribution_curve")
        return model_curve(
            self._require_fitted(),
            row,
            kind=kind,
            y=y,
            n_points=n_points,
            offsets=offsets,
            caller="distribution_curve",
        )

    def plot_distribution(
        self,
        row: FrameLike | EagerFrame,
        *,
        kind: str = "density",
        engine: str = "matplotlib",
        y: NDArray | None = None,
        n_points: int = 200,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> Any:
        """Draw one row's fitted density, survival or mean excess curve.

        Calls :meth:`distribution_curve` for the single row and renders it with
        ``engine`` (``"matplotlib"`` or ``"plotly"``). Survival curves use a
        logarithmic probability axis, and a logarithmic amount axis only for
        laws on nonnegative amounts (real-line laws keep a linear amount axis
        even on an all-positive grid); infinite mean excess values are left
        undrawn, with a note if every grid point is infinite. Experimental: its
        name, arguments and return layout may change in a minor release without
        a deprecation period; its numbers are tested like the rest of superglm.

        Parameters
        ----------
        row : DataFrame or EagerFrame
            A single row to plot (for example ``X.iloc[[0]]``).
        kind : {"density", "survival", "mean_excess"}, default="density"
            Which curve to draw.
        engine : {"matplotlib", "plotly"}, default="matplotlib"
            Plotting backend.
        y : array-like of shape (n_points,), optional
            Explicit grid of at least two finite, strictly increasing amounts.
        n_points : int, default=200
            Number of grid points when ``y`` is ``None`` (at least 2).
        offsets : mapping of str to array-like, optional
            Prediction-time link-scale offsets, as in :meth:`predict_parameters`.

        Returns
        -------
        Figure
            Matplotlib or Plotly figure for the row's fitted law.

        Raises
        ------
        NotImplementedError
            If the family has no continuous scalar density, or no mean excess
            when ``kind="mean_excess"``.
        ValueError
            If ``row`` does not have length 1, ``kind`` or ``engine`` is
            unknown, or ``y`` / ``n_points`` is invalid.
        """
        warn_experimental("plot_distribution")
        curve = model_curve(
            self._require_fitted(),
            row,
            kind=kind,
            y=y,
            n_points=n_points,
            offsets=offsets,
            caller="plot_distribution",
        )
        return _renderer(engine, "distribution")(curve)

    def parameter_spread(
        self,
        X: FrameLike | EagerFrame,
        *,
        threshold: float,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        **kwargs: Any,
    ) -> Spread:
        """Return how far the fitted parameters spread, and the tail within predicted-mean bins.

        The histograms show the sharpness of each fitted parameter and of the
        predicted tail quantile over the rows; the ``identically_predicted`` table
        bins rows by predicted mean and reports the spread of
        ``P(Y > threshold)`` inside each bin, which is the quantity a
        location-only model has no way to distinguish.  Under prior semantics
        ``sample_weight`` enters twice, because it means the same thing in both
        places: it weighs the ratio of sums the table reports and it is part of
        each row's own law.
        Frequency weights replicate bins, percentiles and histogram counts.
        Zero-weight rows and their offsets are omitted before prediction.
        """
        require_scalar_response(self.family, "parameter_spread")
        return parameter_spread(
            self._require_fitted(),
            X,
            threshold=threshold,
            sample_weight=sample_weight,
            weights=self._prior_law_weight(sample_weight),
            offsets=offsets,
            **kwargs,
        )

    def portfolio(
        self,
        X: FrameLike | EagerFrame,
        *,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        **kwargs: Any,
    ) -> Portfolio:
        """Return the simulated total over a book of rows, optionally by segment.

        Each row is simulated on its own predictive law and the draws are summed
        across rows, so the reported quantiles are of the book total and carry
        the dependence the shared coefficient draws induce.  ``sample_weight``
        enters twice under prior semantics -- every row is simulated on its own
        prior-weighted law and what the book pays is ``sum w y`` -- and is
        refused under frequency semantics, which has no row-law slot.

        For a single log-linked mean parameter in ``PoissonLS``, ``GammaLS``,
        ``TweedieLSS``, ``NegativeBinomialLS``, mean-parametrised
        ``LogNormalLS`` and log-linked ``GaussianLS``, ``total_mean`` averages
        to the weighted sum of ``predict``, adjusted for a random effect by a
        share of its link-scale variance given the other coefficients: 0 for
        Poisson, 1 for Gamma, the variance power minus 1 for Tweedie,
        ``mean / (mean + theta)`` for negative binomial, 1/2 for log-normal
        and -1 for Gaussian. For ``BoxCoxTLSS``, ``total_mean`` and
        ``mean_total`` are NaN when any row's fitted law has no finite mean,
        and ``total_sd`` is NaN when any row has no finite variance; the
        quantiles remain finite. A ``Hurdle`` over ``GammaLS`` (in its default
        overall-mean form) uses Gamma's share, and ``ZIP``, ``ZINB`` and ``ZIT``
        with an overall mean use a share near their base family's. Other
        families, tied zero-inflated models and other hurdles keep uncentred
        normal draws, which average above ``predict`` on a log link.

        For an unseen level of a ``RandomEffect`` or ``FactorSmooth(basis="fs")``,
        each draw samples one between-level effect shared across all rows of that
        level, and one warning names the level.

        A row with no value of a parameter, at the fit or at some draws, is
        refused with ``NoPredictedMeanError`` naming it: a total cannot leave it out.
        With ``parameter_uncertainty=True``, ``Portfolio.held_rows`` records, per
        parameter, how many rows every draw keeps fixed: for a held mean the
        total omits those rows' variation, and for a held ``size`` predictor
        draws omit its parameter uncertainty (plus any extra dispersion beyond
        Poisson on rows drawn as Poisson counts). It is empty when
        ``parameter_uncertainty=False``.
        """
        require_scalar_response(self.family, "portfolio")
        self._refuse_frequency_row_law(sample_weight)
        book = portfolio(
            self._require_fitted(),
            X,
            weights=self._prior_law_weight(sample_weight),
            offsets=offsets,
            **kwargs,
        )
        self._warn_if_hand_edited()
        return book

    # -- figures and their payloads -------------------------------------- #

    def plot_diagnostics(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        engine: str = "matplotlib",
        n_sim: int = 100,
        max_points: int = 50_000,
        seed: int = 42,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
    ) -> Any:
        """Draw the six-panel distributional diagnostic.

        Q-Q with a simulated envelope, the worm plot, the PIT histogram, the
        residual density against the standard normal, the residuals against the
        first parameter's linear predictor and their standard deviation in bins
        of the second's: the first three ask whether the family is right, the
        last three where it is wrong.  ``sample_weight`` is read as
        :meth:`residual_set` reads it: a prior weight is inside each row's law
        and the row counts at most once, a frequency weight replicates the row,
        and above 100,000 occurrences the panels read a subset of 100,000 drawn
        without replacement.  ``engine`` selects matplotlib or plotly, and only
        the engine asked for is imported.  ``truncation`` and
        ``censored`` are the bounds the model was fitted with, read as in
        :meth:`fit`; pass them for rows recorded under them.
        """
        require_scalar_response(self.family, "plot_diagnostics")
        render = _renderer(engine, "diagnostics")
        fitted = self._require_fitted()
        residuals = self._residual_set(
            "plot_diagnostics",
            X,
            y,
            sample_weight=sample_weight,
            offsets=offsets,
            seed=seed,
            truncation=truncation,
            censored=censored,
        )
        frame, resolved_offsets = self._retained_design(X, sample_weight, offsets)
        qq = qq_payload(
            fitted,
            residuals,
            n_sim=n_sim,
            max_points=max_points,
            seed=seed,
            X=frame,
            offsets=resolved_offsets,
        )
        return render(
            qq,
            worm_payload(residuals),
            pit_payload(residuals),
            residuals,
            max_points=max_points,
        )

    def plot(
        self,
        parameter: str | None = None,
        terms: Hashable | Iterable[Hashable] | None = None,
        *,
        engine: str = "matplotlib",
        covariance: CovarianceChoice = "fixed",
        X_train: FrameLike | EagerFrame | None = None,
        **kwargs: Any,
    ) -> Any:
        """Draw a grid of term panels per parameter, pointwise and simultaneous bands.

        With ``parameter`` named the return is that parameter's figure; with
        ``parameter=None`` every parameter that has a plottable term gets one
        and they come back as a dict keyed by parameter name, which is the view
        that shows what drives the location against what drives the scale.
        ``terms`` restricts the grid; interaction terms have no one-dimensional
        grid and are skipped unless named, in which case the builder refuses.
        A parameter with an offset ends with a locked panel, ``sg.OFFSET``
        (titled by the parameter and its sources, as ``"Mean · log_e"``): the
        line ``effect = offset`` on its link scale, "fixed at 1, not
        estimated", over the fit rows' weight density, with no interval.
        ``terms=sg.OFFSET`` draws the locked panels alone.
        """
        from superglm.offset_input import OFFSET
        from superglm.plotting.offset_panel import lss_locked_panels

        render = _renderer(engine, "term_grid")
        fitted = self._require_fitted()
        frame = self._term_training_frame(X_train)
        locked = {
            panel.parameter: panel
            for panel in lss_locked_panels(fitted, kwargs.get("n_points", 200))
        }
        names = (
            tuple(state.name for state in fitted.layout.predictors)
            if parameter is None
            else (parameter,)
        )
        # A tuple can be one column label, as SuperGLM.plot reads it: it names
        # one term when its text is a term of the selected parameters.
        texts = {
            qualified[len(name) + 1 :]
            for name in names
            for qualified in fitted.layout.term_slices
            if qualified.startswith(f"{name}:")
        }
        asked = (
            None
            if terms is None
            else (str(terms),)
            if isinstance(terms, str) or not isinstance(terms, Iterable) or str(terms) in texts
            else tuple(str(term) for term in terms)
        )
        selections: dict[str, tuple[str, ...]] = {}
        drawn_locked: dict[str, list[Any]] = {}
        for name in names:
            selected = self._parameter_terms(name, asked)
            drawn_locked[name] = (
                [locked[name]] if name in locked and (asked is None or OFFSET in asked) else []
            )
            if not selected and not drawn_locked[name]:
                if parameter is not None:
                    asked_for = "" if asked is None else f", among the terms asked for: {asked}"
                    raise ValueError(
                        f"parameter {name!r} has no term with a one-dimensional effect grid"
                        f"{asked_for}"
                    )
                continue
            selections[name] = selected
        if asked is not None:
            available = {term for selected in selections.values() for term in selected}
            available |= {OFFSET for panels in drawn_locked.values() if panels}
            unknown = tuple(term for term in asked if term not in available)
            if unknown:
                raise ValueError(f"unknown plot terms in the selected parameter scope: {unknown}")
        if not selections:
            raise ValueError("no parameter has a term with a one-dimensional effect grid")

        prepared = {
            name: tuple(
                _prepare_term_effect(
                    fitted,
                    frame,
                    name,
                    term,
                    robust=not isinstance(covariance, str),
                    **kwargs,
                )
                for term in selected
            )
            for name, selected in selections.items()
        }
        matrix, resolved = _resolved_posterior_covariance(fitted, covariance)
        figures: dict[str, Any] = {}
        for name, panels in prepared.items():
            figures[name] = render(
                [
                    _term_effect_from_covariance(
                        fitted,
                        panel,
                        matrix,
                        resolved,
                    )
                    for panel in panels
                ]
                + drawn_locked[name],
                parameter=name,
            )
        if parameter is not None:
            return figures[parameter]
        return figures

    def plot_data(self, kind: str, **kwargs: Any) -> Any:
        """Return the JSON-clean payload behind one figure, without drawing it.

        ``kind`` names the payload -- ``"qq"``, ``"worm"``, ``"pit"``,
        ``"binned"``, ``"actual_expected"``, ``"calibration"``, ``"scores"``,
        ``"comparison"``, ``"term"``, ``"risk_curves"``, ``"density_fan"``,
        ``"spread"``, ``"portfolio"`` or ``"distribution"`` -- and the keywords are those of the
        method that builds it, except that ``"distribution"`` takes the curve's own kind as
        ``curve=`` (``"density"``, ``"survival"`` or ``"mean_excess"``), since ``kind`` is
        taken here.  Every payload carries what was asked of it
        (levels, seeds, bin edges, draw counts), so a figure is reproducible
        from its payload alone and a front end can draw it without the model.
        ``"term"`` with ``term=sg.OFFSET`` gives the parameter's locked offset
        panel, as :meth:`plot` draws it, marked ``"locked": True``.
        """
        from superglm.offset_input import OFFSET

        if kind not in _PLOT_DATA_KINDS:
            raise ValueError(f"kind must be one of {_PLOT_DATA_KINDS}, not {kind!r}")
        if kind == "term" and kwargs.get("term") == OFFSET:
            return self._locked_offset_payload(**kwargs)
        if kind not in ("scores", "comparison", "term"):
            require_scalar_response(self.family, kind)
        if kind == "scores":
            return [
                {name: json_number(value) for name, value in row.items()}
                for row in self.scores(**kwargs).to_dict(orient="records")
            ]
        builders: Mapping[str, Any] = {
            "qq": self._qq_payload,
            "worm": self._worm_payload,
            "pit": self._pit_payload,
            "binned": self.check,
            "actual_expected": self.actual_expected,
            "calibration": self.calibration,
            "comparison": self.compare,
            "term": self.term_inference,
            "risk_curves": self.risk_curves,
            "density_fan": self.density_fan,
            "spread": self.parameter_spread,
            "portfolio": self.portfolio,
            "distribution": self._distribution_payload,
        }
        return cast(Any, builders[kind])(**kwargs).to_json()

    def _locked_offset_payload(
        self, parameter: str, term: str, *, n_points: int = 200, **_: Any
    ) -> dict[str, Any]:
        """``parameter``'s locked offset panel; nothing in it is estimated, so other options do not apply."""
        from superglm.plotting.offset_panel import lss_locked_json, lss_locked_panels

        panels = {
            panel.parameter: panel for panel in lss_locked_panels(self._require_fitted(), n_points)
        }
        if parameter not in panels:
            raise ValueError(
                f"Parameter {parameter!r} has no offset, so it has no locked {term!r} panel; "
                f"the parameters with one are {list(panels)}"
            )
        return lss_locked_json(panels[parameter])

    def _distribution_payload(self, curve: str = "density", **kwargs: Any) -> DistributionCurve:
        return self.distribution_curve(kind=curve, **kwargs)

    def _qq_payload(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        seed: int = 42,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
        **kwargs: Any,
    ) -> QQPayload:
        """The Q-Q payload with its simulated envelope, on the retained rows."""
        residuals = self._residual_set(
            "plot_data('qq')",
            X,
            y,
            sample_weight=sample_weight,
            offsets=offsets,
            seed=seed,
            truncation=truncation,
            censored=censored,
        )
        frame, resolved_offsets = self._retained_design(X, sample_weight, offsets)
        return qq_payload(
            self._require_fitted(),
            residuals,
            seed=seed,
            X=frame,
            offsets=resolved_offsets,
            **kwargs,
        )

    def _worm_payload(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        covariate: str | NDArray | None = None,
        covariate_name: str | None = None,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        seed: int = 42,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
        **kwargs: Any,
    ) -> WormPayload:
        """The worm payload, one panel per interval of ``covariate`` when given."""
        residuals = self._residual_set(
            "plot_data('worm')",
            X,
            y,
            sample_weight=sample_weight,
            offsets=offsets,
            seed=seed,
            truncation=truncation,
            censored=censored,
        )
        values: NDArray | None = None
        label = covariate_name
        if covariate is not None:
            values, label = self._covariate_values(X, covariate, name=covariate_name)
            positions = self._retained_positions(len(as_eager_frame(X)), sample_weight)
            if positions is not None:
                values = values[positions]
        return worm_payload(residuals, covariate=values, covariate_name=label, **kwargs)

    def _pit_payload(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray,
        *,
        sample_weight: NDArray | None = None,
        offsets: Mapping[str, NDArray] | None = None,
        seed: int = 42,
        truncation: BoundPair = None,
        censored: CensoredRows = None,
        **kwargs: Any,
    ) -> PITPayload:
        """The PIT histogram payload with its binomial band."""
        residuals = self._residual_set(
            "plot_data('pit')",
            X,
            y,
            sample_weight=sample_weight,
            offsets=offsets,
            seed=seed,
            truncation=truncation,
            censored=censored,
        )
        return pit_payload(residuals, **kwargs)


__all__ = ["SuperLSS", "SuperLSSTrainingTelemetry"]
