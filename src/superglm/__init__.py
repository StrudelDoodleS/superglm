"""Generalised additive models (SuperGLM) and distributional models (SuperLSS) in Python.

SuperGLM:
    import superglm as sg

    model = sg.SuperGLM(
        family="gaussian",
        terms=[
            sg.s("temperature", k=12),
            sg.s("hour", k=12, period=24),
            sg.cat("day_type"),
            sg.re("region"),
        ],
    )
    model.fit_reml(df, y)

SuperLSS:
    dist = sg.SuperLSS(
        sg.GaussianLS(),
        location=[sg.s("temperature", k=12), sg.cat("day_type")],
        scale=[sg.s("temperature", k=8)],
    )
    dist.fit_reml(df, y)

scikit-learn wrapper:
    reg = sg.SuperGLMRegressor(
        family="gaussian",
        terms=[sg.s("temperature", k=12), sg.cat("day_type")],
        smoothing="reml",
    )
    reg.fit(df, y)
"""

import typing as _typing

from superglm import _numba_cache
from superglm._lazy import attach as _attach

if _typing.TYPE_CHECKING:
    from superglm import families
    from superglm._experimental import ExperimentalWarning
    from superglm._tweedie import NearPoissonDispersionError, generate_tweedie_cpg, tweedie_logpdf
    from superglm.constraints import (
        MonotoneRepairer as MonotoneRepairer,
    )
    from superglm.constraints import (
        MonotoneRepairResult as MonotoneRepairResult,
    )
    from superglm.diagnostics.convergence import ConvergenceWarning, FitPrecisionWarning
    from superglm.diagnostics.discretize import DiscretizationResult, discretization_impact
    from superglm.diagnostics.fit_cost import SlowFitWarning
    from superglm.diagnostics.fit_report import FitDiagnosticReport
    from superglm.diagnostics.separation import SeparationError, SeparationWarning
    from superglm.diagnostics.spline_checks import SplineRedundancyReport
    from superglm.distributional.api import SuperLSS
    from superglm.distributional.binding import BoundPredictor, bind_predictor
    from superglm.distributional.families._links import ZeroCloglogLink
    from superglm.distributional.families.beta import BetaLSS
    from superglm.distributional.families.box_cox_t import BoxCoxTLSS
    from superglm.distributional.families.dirichlet import DirichletLSS
    from superglm.distributional.families.gamma import GammaLS
    from superglm.distributional.families.gamma_mixture import GammaMixtureLSS
    from superglm.distributional.families.gaussian import GaussianLS
    from superglm.distributional.families.gb2 import GB2LSS
    from superglm.distributional.families.generalized_gamma import GeneralizedGammaLSS
    from superglm.distributional.families.generalized_pareto import GeneralizedParetoLSS
    from superglm.distributional.families.log_logistic import LogLogisticLSS
    from superglm.distributional.families.log_normal import LogNormalLS
    from superglm.distributional.families.lomax import LomaxLSS
    from superglm.distributional.families.multinomial import MultinomialLSS
    from superglm.distributional.families.negative_binomial import NegativeBinomialLS
    from superglm.distributional.families.poisson import PoissonLS
    from superglm.distributional.families.shash import SHASHLSS
    from superglm.distributional.families.student_t import StudentTLSS
    from superglm.distributional.families.tweedie import TweedieLSS
    from superglm.distributional.families.two_piece import (
        TwoPieceLogNormalLSS,
        TwoPieceNormalLSS,
    )
    from superglm.distributional.families.zeros import ZINB, ZIP, ZIT, Hurdle
    from superglm.distributional.predictor import Predictor
    from superglm.distributional.splice import Splice
    from superglm.distributional.tail_checks import (
        ChanceAbove,
        ShapeLikelihood,
        SpliceMeanExcess,
        TailQQ,
        chance_above,
        shape_likelihood,
        splice_mean_excess,
        tail_qq,
    )
    from superglm.distributional.thresholds import (
        MeanExcessResult,
        ThresholdStabilityResult,
        mean_excess,
        plot_mean_excess,
        plot_threshold_stability,
        threshold_stability,
    )
    from superglm.distributions import Binomial, Gamma, Gaussian, NegativeBinomial, Poisson, Tweedie
    from superglm.evaluation.forecast import Forecast
    from superglm.evaluation.ladder import GGMap, ScoreLadder, gg_map, score_ladder
    from superglm.evaluation.paired import compare
    from superglm.evaluation.refit import RefitUndo, refit_undo
    from superglm.evaluation.reliability import MeanReliability, mean_reliability
    from superglm.evaluation.threshold import ThresholdScores, crps_by_threshold
    from superglm.export import RatingTableBaseNotRepresentableError, export_rating_tables
    from superglm.features._spline_config import SCOPRetiredWarning, SplineOptionWarning
    from superglm.features._spline_ranges import PolynomialRange
    from superglm.features.categorical import Categorical
    from superglm.features.change_point import ChangePoint, FoundChangePoint, change_point
    from superglm.features.constraint import Constraint, ConstraintRules
    from superglm.features.constraint import ConstraintSpec as ConstraintSpec
    from superglm.features.factor_smooth import FactorSmooth, FactorSmoothGroupTermWarning
    from superglm.features.grouping import LevelGrouping, collapse_levels
    from superglm.features.interaction import (
        CategoricalInteraction as CategoricalInteraction,
    )
    from superglm.features.interaction import (
        InteractionCellLabelWarning as InteractionCellLabelWarning,
    )
    from superglm.features.interaction import (
        NumericCategorical as NumericCategorical,
    )
    from superglm.features.interaction import (
        NumericInteraction as NumericInteraction,
    )
    from superglm.features.interaction import (
        PolynomialCategorical as PolynomialCategorical,
    )
    from superglm.features.interaction import (
        PolynomialInteraction as PolynomialInteraction,
    )
    from superglm.features.interaction import (
        SplineCategorical as SplineCategorical,
    )
    from superglm.features.interaction import (
        SplineNumeric as SplineNumeric,
    )
    from superglm.features.interaction import (
        TensorInteraction as TensorInteraction,
    )
    from superglm.features.numeric import Numeric
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.piecewise import Piecewise
    from superglm.features.points import TermPoint
    from superglm.features.polynomial import Polynomial
    from superglm.features.random_effect import RandomEffect
    from superglm.features.spline import (
        BSplineSmooth,
        CubicRegressionSpline,
        NaturalSpline,
        PSpline,
        Spline,
        n_knots_from_k,
    )
    from superglm.inference._sandwich_core import SandwichCovariance
    from superglm.inference._term_types import (
        InteractionInference,
        MissingLevel,
        TermInference,
    )
    from superglm.inference._term_types import (
        SmoothCurve as SmoothCurve,
    )
    from superglm.inference._term_types import (
        SplineMetadata as SplineMetadata,
    )
    from superglm.inference.checks import (
        ActualExpectedTable,
        GLMNullReplicates,
        GLMResidualRows,
        PITCheck,
        QQCheck,
        QQEnvelope,
        ResidualBins,
        actual_expected_table,
        glm_null_replicates,
        glm_residual_rows,
        pit_check,
        qq_check,
        qq_envelope,
        residual_bins,
    )
    from superglm.inference.explanation import Explanation
    from superglm.inference.factor_smooths import FactorSmoothResult
    from superglm.inference.metrics import ModelMetrics
    from superglm.inference.random_effects import RandomEffectResult
    from superglm.inference.report import Report
    from superglm.inference.summary import ModelSummary
    from superglm.links import (
        CauchitLink,
        CloglogLink,
        IdentityLink,
        InverseLink,
        InverseSquaredLink,
        LogitLink,
        LogLink,
        NegativeBinomialLink,
        PowerLink,
        ProbitLink,
        SqrtLink,
    )
    from superglm.model import PathResult, SuperGLM
    from superglm.model.base import CappedPredictionWarning, NoPredictedMeanError
    from superglm.model.estimability_ops import NonEstimablePredictionWarning
    from superglm.model.input_validation import (
        FractionalFrequencyWeightWarning,
        PriorWeightLatticeWarning,
    )
    from superglm.model.profile_ops import PublicationModeError
    from superglm.model_selection import CrossValidationResult, cross_validate
    from superglm.offset_diagnostics import OffsetCheck, offset_check
    from superglm.offset_input import OFFSET, BoundOffset, offset, offset_smooth
    from superglm.penalties.flavors import Adaptive
    from superglm.penalties.group_elastic_net import GroupElasticNet
    from superglm.penalties.group_lasso import GroupLasso
    from superglm.penalties.ridge import Ridge
    from superglm.penalties.sparse_group_lasso import SparseGroupLasso
    from superglm.plotting import plot_term_comparison
    from superglm.profiling.nb import NBProfileResult, NBThetaBoundWarning
    from superglm.profiling.tweedie import TweedieProfileResult
    from superglm.reml import REMLResult
    from superglm.reml.identified import SmoothingIdentificationWarning, WeakIdentificationWarning
    from superglm.reml.observed_geometry import (
        ObservedModeNotCertifiedError,
        ObservedModeNotConvergedError,
    )
    from superglm.sklearn import SuperGLMClassifier, SuperGLMRegressor
    from superglm.solvers.irls_direct import StructuredSolverError
    from superglm.stats.bands import (
        MomentBands,
        UniformBand,
        band_at_level,
        binomial_cell_level,
        bonferroni_binomial_band,
        equal_local_levels_band,
        monte_carlo_level,
        normal_moment_bands,
        normal_moment_levels,
        order_statistic_level,
    )
    from superglm.stats.davies import psum_chisq, satterthwaite
    from superglm.stats.intervals import garwood_interval
    from superglm.stats.model_tests import (
        DispersionTestResult,
        ScoreTestZIResult,
        VuongTestResult,
        ZeroInflationResult,
        dispersion_test,
        score_test_zi,
        vuong_test,
        zero_inflation_index,
    )
    from superglm.stats.wood_pvalue import wood_test_smooth
    from superglm.structure import FeatureStructure, Structure, StructureError, read_structure
    from superglm.terms import (
        BoundInteraction,
        BoundTerm,
        RedundantInteractionWarning,
        TermStretch,
        cat,
        interaction,
        re,
        s,
        term,
        ti,
    )
    from superglm.types import LambdaPolicy
    from superglm.types import LinearConstraintSet as LinearConstraintSet
    from superglm.validation import (
        DoubleLiftChartResult,
        LiftChartResult,
        LorenzCurveResult,
        LossRatioChartResult,
        double_lift_chart,
        lift_chart,
        lorenz_curve,
        loss_ratio_chart,
    )
    from superglm.walk_forward import WalkForward


# Importing superglm imports none of this: a name is read from the module that defines it, and a
# submodule imported, on first access (``superglm._lazy``), so a service that scores a fitted model
# does not load plotting, diagnostics or scikit-learn. ``__all__`` and every importable name are as
# before; tests/test_import_compat.py keeps this table equal to the imports above.
_LAZY_EXPORTS: dict[str, tuple[str, ...]] = {
    "superglm._experimental": ("ExperimentalWarning",),
    "superglm._tweedie": ("NearPoissonDispersionError", "generate_tweedie_cpg", "tweedie_logpdf"),
    "superglm.constraints": ("MonotoneRepairResult", "MonotoneRepairer"),
    "superglm.diagnostics.convergence": ("ConvergenceWarning", "FitPrecisionWarning"),
    "superglm.diagnostics.discretize": ("DiscretizationResult", "discretization_impact"),
    "superglm.diagnostics.fit_cost": ("SlowFitWarning",),
    "superglm.diagnostics.fit_report": ("FitDiagnosticReport",),
    "superglm.diagnostics.separation": ("SeparationError", "SeparationWarning"),
    "superglm.diagnostics.spline_checks": ("SplineRedundancyReport",),
    "superglm.distributional.api": ("SuperLSS",),
    "superglm.distributional.binding": ("BoundPredictor", "bind_predictor"),
    "superglm.distributional.families._links": ("ZeroCloglogLink",),
    "superglm.distributional.families.beta": ("BetaLSS",),
    "superglm.distributional.families.box_cox_t": ("BoxCoxTLSS",),
    "superglm.distributional.families.dirichlet": ("DirichletLSS",),
    "superglm.distributional.families.gamma": ("GammaLS",),
    "superglm.distributional.families.gamma_mixture": ("GammaMixtureLSS",),
    "superglm.distributional.families.gaussian": ("GaussianLS",),
    "superglm.distributional.families.gb2": ("GB2LSS",),
    "superglm.distributional.families.generalized_gamma": ("GeneralizedGammaLSS",),
    "superglm.distributional.families.generalized_pareto": ("GeneralizedParetoLSS",),
    "superglm.distributional.families.log_normal": ("LogNormalLS",),
    "superglm.distributional.families.lomax": ("LomaxLSS",),
    "superglm.distributional.families.log_logistic": ("LogLogisticLSS",),
    "superglm.distributional.families.multinomial": ("MultinomialLSS",),
    "superglm.distributional.families.negative_binomial": ("NegativeBinomialLS",),
    "superglm.distributional.families.poisson": ("PoissonLS",),
    "superglm.distributional.families.student_t": ("StudentTLSS",),
    "superglm.distributional.families.shash": ("SHASHLSS",),
    "superglm.distributional.families.tweedie": ("TweedieLSS",),
    "superglm.distributional.families.two_piece": ("TwoPieceLogNormalLSS", "TwoPieceNormalLSS"),
    "superglm.distributional.families.zeros": ("Hurdle", "ZINB", "ZIP", "ZIT"),
    "superglm.distributional.predictor": ("Predictor",),
    "superglm.distributional.splice": ("Splice",),
    "superglm.distributional.tail_checks": (
        "ChanceAbove",
        "ShapeLikelihood",
        "SpliceMeanExcess",
        "TailQQ",
        "chance_above",
        "shape_likelihood",
        "splice_mean_excess",
        "tail_qq",
    ),
    "superglm.distributional.thresholds": (
        "MeanExcessResult",
        "ThresholdStabilityResult",
        "mean_excess",
        "plot_mean_excess",
        "plot_threshold_stability",
        "threshold_stability",
    ),
    "superglm.distributions": (
        "Binomial",
        "Gamma",
        "Gaussian",
        "NegativeBinomial",
        "Poisson",
        "Tweedie",
    ),
    "superglm.evaluation.forecast": ("Forecast",),
    "superglm.evaluation.ladder": ("GGMap", "ScoreLadder", "gg_map", "score_ladder"),
    "superglm.evaluation.paired": ("compare",),
    "superglm.evaluation.refit": ("RefitUndo", "refit_undo"),
    "superglm.evaluation.reliability": ("MeanReliability", "mean_reliability"),
    "superglm.evaluation.threshold": ("ThresholdScores", "crps_by_threshold"),
    "superglm.export": ("RatingTableBaseNotRepresentableError", "export_rating_tables"),
    "superglm.features._spline_config": ("SCOPRetiredWarning", "SplineOptionWarning"),
    "superglm.features._spline_ranges": ("PolynomialRange",),
    "superglm.features.categorical": ("Categorical",),
    "superglm.features.change_point": ("ChangePoint", "FoundChangePoint", "change_point"),
    "superglm.features.constraint": ("Constraint", "ConstraintRules", "ConstraintSpec"),
    "superglm.features.factor_smooth": ("FactorSmooth", "FactorSmoothGroupTermWarning"),
    "superglm.features.grouping": ("LevelGrouping", "collapse_levels"),
    "superglm.features.interaction": (
        "CategoricalInteraction",
        "InteractionCellLabelWarning",
        "NumericCategorical",
        "NumericInteraction",
        "PolynomialCategorical",
        "PolynomialInteraction",
        "SplineCategorical",
        "SplineNumeric",
        "TensorInteraction",
    ),
    "superglm.features.numeric": ("Numeric",),
    "superglm.features.ordered_categorical": ("OrderedCategorical",),
    "superglm.features.piecewise": ("Piecewise",),
    "superglm.features.points": ("TermPoint",),
    "superglm.features.polynomial": ("Polynomial",),
    "superglm.features.random_effect": ("RandomEffect",),
    "superglm.features.spline": (
        "BSplineSmooth",
        "CubicRegressionSpline",
        "NaturalSpline",
        "PSpline",
        "Spline",
        "n_knots_from_k",
    ),
    "superglm.inference._sandwich_core": ("SandwichCovariance",),
    "superglm.inference._term_types": (
        "InteractionInference",
        "MissingLevel",
        "SmoothCurve",
        "SplineMetadata",
        "TermInference",
    ),
    "superglm.inference.checks": (
        "ActualExpectedTable",
        "GLMNullReplicates",
        "GLMResidualRows",
        "PITCheck",
        "QQCheck",
        "QQEnvelope",
        "ResidualBins",
        "actual_expected_table",
        "glm_null_replicates",
        "glm_residual_rows",
        "pit_check",
        "qq_check",
        "qq_envelope",
        "residual_bins",
    ),
    "superglm.inference.explanation": ("Explanation",),
    "superglm.inference.factor_smooths": ("FactorSmoothResult",),
    "superglm.inference.metrics": ("ModelMetrics",),
    "superglm.inference.random_effects": ("RandomEffectResult",),
    "superglm.inference.report": ("Report",),
    "superglm.inference.summary": ("ModelSummary",),
    "superglm.links": (
        "CauchitLink",
        "CloglogLink",
        "IdentityLink",
        "InverseLink",
        "InverseSquaredLink",
        "LogLink",
        "LogitLink",
        "NegativeBinomialLink",
        "PowerLink",
        "ProbitLink",
        "SqrtLink",
    ),
    "superglm.model": ("PathResult", "SuperGLM"),
    "superglm.model.base": ("CappedPredictionWarning", "NoPredictedMeanError"),
    "superglm.model.estimability_ops": ("NonEstimablePredictionWarning",),
    "superglm.model.input_validation": (
        "FractionalFrequencyWeightWarning",
        "PriorWeightLatticeWarning",
    ),
    "superglm.model.profile_ops": ("PublicationModeError",),
    "superglm.model_selection": ("CrossValidationResult", "cross_validate"),
    "superglm.penalties.flavors": ("Adaptive",),
    "superglm.penalties.group_elastic_net": ("GroupElasticNet",),
    "superglm.penalties.group_lasso": ("GroupLasso",),
    "superglm.penalties.ridge": ("Ridge",),
    "superglm.penalties.sparse_group_lasso": ("SparseGroupLasso",),
    "superglm.plotting": ("plot_term_comparison",),
    "superglm.profiling.nb": ("NBProfileResult", "NBThetaBoundWarning"),
    "superglm.profiling.tweedie": ("TweedieProfileResult",),
    "superglm.reml": ("REMLResult",),
    "superglm.reml.identified": ("SmoothingIdentificationWarning", "WeakIdentificationWarning"),
    "superglm.reml.observed_geometry": (
        "ObservedModeNotCertifiedError",
        "ObservedModeNotConvergedError",
    ),
    "superglm.sklearn": ("SuperGLMClassifier", "SuperGLMRegressor"),
    "superglm.solvers.irls_direct": ("StructuredSolverError",),
    "superglm.stats.bands": (
        "MomentBands",
        "UniformBand",
        "band_at_level",
        "binomial_cell_level",
        "bonferroni_binomial_band",
        "equal_local_levels_band",
        "monte_carlo_level",
        "normal_moment_bands",
        "normal_moment_levels",
        "order_statistic_level",
    ),
    "superglm.stats.davies": ("psum_chisq", "satterthwaite"),
    "superglm.stats.intervals": ("garwood_interval",),
    "superglm.stats.model_tests": (
        "DispersionTestResult",
        "ScoreTestZIResult",
        "VuongTestResult",
        "ZeroInflationResult",
        "dispersion_test",
        "score_test_zi",
        "vuong_test",
        "zero_inflation_index",
    ),
    "superglm.offset_diagnostics": ("OffsetCheck", "offset_check"),
    "superglm.offset_input": ("OFFSET", "BoundOffset", "offset", "offset_smooth"),
    "superglm.stats.wood_pvalue": ("wood_test_smooth",),
    "superglm.structure": ("FeatureStructure", "Structure", "StructureError", "read_structure"),
    "superglm.terms": (
        "BoundInteraction",
        "BoundTerm",
        "RedundantInteractionWarning",
        "TermStretch",
        "cat",
        "interaction",
        "re",
        "s",
        "term",
        "ti",
    ),
    "superglm.types": ("LambdaPolicy", "LinearConstraintSet"),
    "superglm.validation": (
        "DoubleLiftChartResult",
        "LiftChartResult",
        "LorenzCurveResult",
        "LossRatioChartResult",
        "double_lift_chart",
        "lift_chart",
        "lorenz_curve",
        "loss_ratio_chart",
    ),
    "superglm.walk_forward": ("WalkForward",),
}

# A process with no directory Numba can write its compile cache to gets a private temporary one;
# this runs before anything imports Numba (``superglm._numba_cache``).
_numba_cache.ensure_cache_location()

__getattr__, __dir__ = _attach(__name__, __path__, _LAZY_EXPORTS)


def _warmup_scalar_observations(*families: str) -> None:
    """Warm bounded NB/beta and compound-gamma core operands (orders 0–2).

    Warm the compiled gamma-window compositions and Tweedie remainder
    admission as well as their incomplete-gamma operands. NB's normalized
    recurrence and beta fraction are separate from its complete-density route.
    Optional third/fourth derivatives and endpoint fallbacks remain first-use.
    ``families`` (``"negative_binomial"``, ``"tweedie"``; default both, in that
    order) lets ``warmup()`` compile the two in separate processes.
    """
    import numpy as np

    from superglm.distributional.families.negative_binomial import NegativeBinomialLS
    from superglm.distributional.families.tweedie import TweedieLSS
    from superglm.distributional.family import bounded_observation
    from superglm.distributional.observation import ResponseBounds
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights

    response = np.array([1.0, 2.0, 3.0])
    bounds = ResponseBounds.from_arrays(np.zeros(3), np.full(3, 5.0), np.array([-1, 0, 1]))
    cases = {
        "negative_binomial": (NegativeBinomialLS, [2.0, 0.7]),
        "tweedie": (TweedieLSS, [2.0, 1.2, 1.5]),
    }
    for name in families or tuple(cases):
        family_type, parameters = cases[name]
        family = family_type()
        theta = np.tile(parameters, (3, 1))
        theta.setflags(write=False)
        for semantics in ("prior", "frequency"):
            weights = resolve_likelihood_weights(
                np.full(3, 2.0), n_observations=3, contract=WeightContract(semantics=semantics)
            )
            plan = family.bind_likelihood(response, weights, bounded_observation(bounds))
            for order in (0, 1, 2):
                family.evaluate_natural(response, theta, plan, derivative_order=order)
        # Public window calls add the non-normalized NB dispatcher; infinite
        # and narrow compound windows exercise the gamma tail/quadrature route.
        family.log_window_probability(
            np.array([-np.inf, 0.0, 1.0]),
            np.array([0.0, np.inf, 1.0 + 1e-6]),
            theta,
        )


def warmup() -> None:
    """Compile superglm's model-fitting kernels ahead of the first fit.

    Use it where compiling ahead pays: a cluster's start-up script, an image
    build or a benchmark, with ``NUMBA_CACHE_DIR`` on persistent storage so the
    compiled kernels outlive the process. Otherwise do not call it: a first fit
    compiles only the kernels it needs and saves them to Numba's cache, and
    later sessions load them from there.

    It compiles the kernels of every family and route, ``RandomEffect`` and
    ``FactorSmooth`` terms included, and the two basis kernels a prediction of
    8,192 rows or more reads. It compiles in worker processes, as many at once
    as ``SUPERGLM_N_JOBS`` allows (the physical cores by default; at most one
    per 600 MB of ``SUPERGLM_MAX_MEMORY``), each saving its kernels to Numba's
    cache, and then loads them into this process; with one worker it compiles
    here. Cost depends on the platform and cache contents.
    A smaller prediction compiles nothing, so a service scoring single rows does not need
    it. Kernels few fits reach compile on first use
    instead and then join the cache: the third and fourth derivatives a
    ``SuperLSS`` fit needs only at a smoothing-parameter endpoint, a fit's
    diagnostics, and a few rarely run fallbacks. Numba keys its cache to the
    CPU model, so a cache built on one node type compiles again on another.
    See the how-to *Starting fast on ephemeral clusters*.
    """
    from superglm._warmup import warmup as _warmup

    _warmup()


# The reviewed public surface, pinned by tests/test_public_api_snapshot.py.
# Objects the library builds on the user's behalf (auto-detected interaction
# types, constraint machinery, term-inference parts) are importable, not exported.
__all__ = [
    "families",
    "warmup",
    "SuperGLM",
    "SuperLSS",
    "Splice",
    # Choosing a tail threshold (experimental)
    "mean_excess",
    "MeanExcessResult",
    "plot_mean_excess",
    "threshold_stability",
    "ThresholdStabilityResult",
    "plot_threshold_stability",
    # Checking a splice's tail (experimental)
    "shape_likelihood",
    "ShapeLikelihood",
    "splice_mean_excess",
    "SpliceMeanExcess",
    "tail_qq",
    "TailQQ",
    "chance_above",
    "ChanceAbove",
    # Mean checks for any model
    "mean_reliability",
    "MeanReliability",
    "compare",
    "Forecast",
    "refit_undo",
    "RefitUndo",
    "crps_by_threshold",
    "ThresholdScores",
    "BoundPredictor",
    "bind_predictor",
    "BoundInteraction",
    "BoundTerm",
    "TermStretch",
    "term",
    "s",
    "cat",
    "re",
    "ti",
    "interaction",
    "GaussianLS",
    "BetaLSS",
    "BoxCoxTLSS",
    "DirichletLSS",
    "GammaLS",
    "GammaMixtureLSS",
    "GB2LSS",
    "GeneralizedGammaLSS",
    "GeneralizedParetoLSS",
    "LogNormalLS",
    "LomaxLSS",
    "LogLogisticLSS",
    "MultinomialLSS",
    "NegativeBinomialLS",
    "PoissonLS",
    "StudentTLSS",
    "SHASHLSS",
    "TweedieLSS",
    "TwoPieceLogNormalLSS",
    "TwoPieceNormalLSS",
    "ZIP",
    "ZINB",
    "ZIT",
    "Hurdle",
    "Predictor",
    "PathResult",
    "NearPoissonDispersionError",
    "NoPredictedMeanError",
    "PublicationModeError",
    "DiscretizationResult",
    "discretization_impact",
    "FitDiagnosticReport",
    "export_rating_tables",
    "RatingTableBaseNotRepresentableError",
    "Structure",
    "FeatureStructure",
    "StructureError",
    "read_structure",
    "ModelMetrics",
    "ModelSummary",
    "RandomEffectResult",
    "Report",
    "SandwichCovariance",
    "SuperGLMRegressor",
    "SuperGLMClassifier",
    "Poisson",
    "Gaussian",
    "Gamma",
    "Binomial",
    "NegativeBinomial",
    "Tweedie",
    "LogLink",
    "LogitLink",
    "IdentityLink",
    "ProbitLink",
    "CloglogLink",
    "ZeroCloglogLink",
    "CauchitLink",
    "InverseLink",
    "InverseSquaredLink",
    "SqrtLink",
    "PowerLink",
    "NegativeBinomialLink",
    "Spline",
    "PSpline",
    "BSplineSmooth",
    "NaturalSpline",
    "CubicRegressionSpline",
    "PolynomialRange",
    "Categorical",
    "OrderedCategorical",
    "Constraint",
    "ConstraintRules",
    "ChangePoint",
    "FoundChangePoint",
    "TermPoint",
    "change_point",
    "FactorSmooth",
    "FactorSmoothResult",
    "RandomEffect",
    "LevelGrouping",
    "collapse_levels",
    "Numeric",
    "Piecewise",
    "Polynomial",
    "GroupElasticNet",
    "GroupLasso",
    "SparseGroupLasso",
    "Ridge",
    "Adaptive",
    "NBProfileResult",
    "NBThetaBoundWarning",
    "FractionalFrequencyWeightWarning",
    "PriorWeightLatticeWarning",
    "REMLResult",
    "LambdaPolicy",
    "TweedieProfileResult",
    "tweedie_logpdf",
    "generate_tweedie_cpg",
    "psum_chisq",
    "satterthwaite",
    "wood_test_smooth",
    "MomentBands",
    "UniformBand",
    "band_at_level",
    "binomial_cell_level",
    "bonferroni_binomial_band",
    "equal_local_levels_band",
    "monte_carlo_level",
    "normal_moment_bands",
    "normal_moment_levels",
    "order_statistic_level",
    "n_knots_from_k",
    "TermInference",
    "InteractionInference",
    "MissingLevel",
    "ConvergenceWarning",
    "ExperimentalWarning",
    "Explanation",
    "FitPrecisionWarning",
    "FactorSmoothGroupTermWarning",
    "InteractionCellLabelWarning",
    "NonEstimablePredictionWarning",
    "CappedPredictionWarning",
    "RedundantInteractionWarning",
    "SCOPRetiredWarning",
    "SplineOptionWarning",
    "SeparationError",
    "SeparationWarning",
    "SlowFitWarning",
    "WeakIdentificationWarning",
    "SmoothingIdentificationWarning",
    "StructuredSolverError",
    "ObservedModeNotCertifiedError",
    "ObservedModeNotConvergedError",
    "SplineRedundancyReport",
    "cross_validate",
    "CrossValidationResult",
    "WalkForward",
    "plot_term_comparison",
    # Validation toolkit
    "LiftChartResult",
    "DoubleLiftChartResult",
    "LorenzCurveResult",
    "LossRatioChartResult",
    "lift_chart",
    "double_lift_chart",
    "lorenz_curve",
    "loss_ratio_chart",
    # GLM model checks
    "ActualExpectedTable",
    "GLMNullReplicates",
    "GLMResidualRows",
    "PITCheck",
    "QQCheck",
    "QQEnvelope",
    "ResidualBins",
    "actual_expected_table",
    "garwood_interval",
    "glm_null_replicates",
    "glm_residual_rows",
    "pit_check",
    "qq_check",
    "qq_envelope",
    "residual_bins",
    # Model adequacy tests
    "ZeroInflationResult",
    "ScoreTestZIResult",
    "DispersionTestResult",
    "VuongTestResult",
    "zero_inflation_index",
    "score_test_zi",
    "dispersion_test",
    "vuong_test",
    # Offsets: the check, and the offset as an input
    "OFFSET",
    "BoundOffset",
    "OffsetCheck",
    "offset",
    "offset_check",
    "offset_smooth",
    # Body choice on held-out rows
    "score_ladder",
    "ScoreLadder",
    "gg_map",
    "GGMap",
]
__version__ = "0.46.0"
