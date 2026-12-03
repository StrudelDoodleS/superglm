"""The root export list is deliberate.

``superglm.__all__`` is the reviewed public surface: what the API reference
presents as the package's own names and what ``from superglm import *`` hands
a user. A change to it is an API decision, so edit ``PUBLIC_API`` in the same
pull request, where a reviewer sees the name as a diff line rather than inside
a large commit. The rule applied when the list was trimmed: a name is exported
when the documented user path writes it, or when a public function or method
returns it. Objects the library builds on the user's behalf stay
importable from the root and from a public module, and the mapping below pins
both promises to the paths the release notes name.
"""

from __future__ import annotations

import importlib

import superglm

PUBLIC_API = [
    "ActualExpectedTable",
    "Adaptive",
    "BSplineSmooth",
    "Binomial",
    "BoundInteraction",
    "BoundPredictor",
    "BoundTerm",
    "CappedPredictionWarning",
    "Categorical",
    "CauchitLink",
    "CloglogLink",
    "Constraint",
    "ConstraintRules",
    "ConvergenceWarning",
    "CrossValidationResult",
    "CubicRegressionSpline",
    "DirichletLSS",
    "DiscretizationResult",
    "DispersionTestResult",
    "DoubleLiftChartResult",
    "ExperimentalWarning",
    "FactorSmooth",
    "FactorSmoothGroupTermWarning",
    "FactorSmoothResult",
    "FeatureStructure",
    "FitDiagnosticReport",
    "FitPrecisionWarning",
    "Forecast",
    "FractionalFrequencyWeightWarning",
    "GLMNullReplicates",
    "GLMResidualRows",
    "Gamma",
    "GammaLS",
    "Gaussian",
    "GaussianLS",
    "GeneralizedGammaLSS",
    "GeneralizedParetoLSS",
    "GroupElasticNet",
    "GroupLasso",
    "IdentityLink",
    "InteractionCellLabelWarning",
    "InteractionInference",
    "InverseLink",
    "InverseSquaredLink",
    "LambdaPolicy",
    "LevelGrouping",
    "LiftChartResult",
    "LogLink",
    "LogLogisticLSS",
    "LogNormalLS",
    "LogitLink",
    "LomaxLSS",
    "LorenzCurveResult",
    "LossRatioChartResult",
    "MeanExcessResult",
    "MeanReliability",
    "ModelMetrics",
    "ModelSummary",
    "MomentBands",
    "NBProfileResult",
    "NBThetaBoundWarning",
    "NaturalSpline",
    "NearPoissonDispersionError",
    "NegativeBinomial",
    "NegativeBinomialLS",
    "NegativeBinomialLink",
    "NoPredictedMeanError",
    "NonEstimablePredictionWarning",
    "Numeric",
    "ObservedModeNotCertifiedError",
    "ObservedModeNotConvergedError",
    "OrderedCategorical",
    "PITCheck",
    "PSpline",
    "PathResult",
    "Piecewise",
    "Poisson",
    "Polynomial",
    "PolynomialRange",
    "PowerLink",
    "Predictor",
    "PriorWeightLatticeWarning",
    "ProbitLink",
    "PublicationModeError",
    "QQCheck",
    "QQEnvelope",
    "REMLResult",
    "RandomEffect",
    "RandomEffectResult",
    "RatingTableBaseNotRepresentableError",
    "RedundantInteractionWarning",
    "RefitUndo",
    "ResidualBins",
    "Ridge",
    "SCOPRetiredWarning",
    "SandwichCovariance",
    "ScoreTestZIResult",
    "SeparationError",
    "SeparationWarning",
    "SlowFitWarning",
    "SmoothingIdentificationWarning",
    "SparseGroupLasso",
    "Splice",
    "Spline",
    "SplineOptionWarning",
    "SplineRedundancyReport",
    "SqrtLink",
    "Structure",
    "StructureError",
    "StructuredSolverError",
    "SuperGLM",
    "SuperGLMClassifier",
    "SuperGLMRegressor",
    "SuperLSS",
    "TermInference",
    "ThresholdScores",
    "ThresholdStabilityResult",
    "Tweedie",
    "TweedieLSS",
    "TweedieProfileResult",
    "TwoPieceLogNormalLSS",
    "TwoPieceNormalLSS",
    "UniformBand",
    "VuongTestResult",
    "WeakIdentificationWarning",
    "ZeroInflationResult",
    "actual_expected_table",
    "band_at_level",
    "bind_predictor",
    "binomial_cell_level",
    "bonferroni_binomial_band",
    "cat",
    "collapse_levels",
    "compare",
    "cross_validate",
    "crps_by_threshold",
    "discretization_impact",
    "dispersion_test",
    "double_lift_chart",
    "equal_local_levels_band",
    "export_rating_tables",
    "families",
    "garwood_interval",
    "generate_tweedie_cpg",
    "glm_null_replicates",
    "glm_residual_rows",
    "interaction",
    "lift_chart",
    "lorenz_curve",
    "loss_ratio_chart",
    "mean_excess",
    "mean_reliability",
    "monte_carlo_level",
    "n_knots_from_k",
    "normal_moment_bands",
    "normal_moment_levels",
    "order_statistic_level",
    "pit_check",
    "plot_mean_excess",
    "plot_term_comparison",
    "plot_threshold_stability",
    "psum_chisq",
    "qq_check",
    "qq_envelope",
    "re",
    "read_structure",
    "refit_undo",
    "residual_bins",
    "s",
    "satterthwaite",
    "score_test_zi",
    "term",
    "threshold_stability",
    "ti",
    "tweedie_logpdf",
    "vuong_test",
    "warmup",
    "wood_test_smooth",
    "zero_inflation_index",
]

IMPORTABLE_NOT_EXPORTED = {
    "CategoricalInteraction": "superglm.features",
    "ConstraintSpec": "superglm.features",
    "LinearConstraintSet": "superglm.types",
    "MonotoneRepairResult": "superglm.constraints",
    "MonotoneRepairer": "superglm.constraints",
    "NumericCategorical": "superglm.features",
    "NumericInteraction": "superglm.features",
    "PolynomialCategorical": "superglm.features",
    "PolynomialInteraction": "superglm.features",
    "SmoothCurve": "superglm.inference",
    "SplineCategorical": "superglm.features",
    "SplineMetadata": "superglm.inference",
    "TensorInteraction": "superglm.features.interaction",
}


def test_root_exports_match_the_reviewed_list() -> None:
    added = sorted(set(superglm.__all__) - set(PUBLIC_API))
    removed = sorted(set(PUBLIC_API) - set(superglm.__all__))
    assert (added, removed) == ([], []), f"exports added {added}, removed {removed}"


def test_reviewed_lists_are_sorted_and_disjoint() -> None:
    assert PUBLIC_API == sorted(set(PUBLIC_API))
    assert list(IMPORTABLE_NOT_EXPORTED) == sorted(IMPORTABLE_NOT_EXPORTED)
    assert set(PUBLIC_API).isdisjoint(IMPORTABLE_NOT_EXPORTED)


def test_trimmed_names_stay_importable_from_the_root_and_a_public_module() -> None:
    missing = [name for name in IMPORTABLE_NOT_EXPORTED if not hasattr(superglm, name)]
    assert missing == [], f"trimmed names no longer reachable from superglm: {missing}"
    assert set(IMPORTABLE_NOT_EXPORTED).isdisjoint(superglm.__all__)
    for name, path in IMPORTABLE_NOT_EXPORTED.items():
        module = importlib.import_module(path)
        assert getattr(module, name, None) is getattr(superglm, name), (
            f"{name} is not importable from {path} as the same object"
        )
