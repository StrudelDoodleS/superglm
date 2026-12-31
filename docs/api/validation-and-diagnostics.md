# Validation and diagnostics

Cross-validation, ranking and lift charts (Lorenz/Gini, lift, double-lift and
loss-ratio), the offset check, and model-adequacy tests for dispersion, zero
inflation and non-nested comparison.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   superglm.cross_validate
   superglm.CrossValidationResult
   superglm.WalkForward
   superglm.lorenz_curve
   superglm.LorenzCurveResult
   superglm.lift_chart
   superglm.LiftChartResult
   superglm.double_lift_chart
   superglm.DoubleLiftChartResult
   superglm.loss_ratio_chart
   superglm.LossRatioChartResult
   superglm.offset_check
   superglm.OffsetCheck
   superglm.dispersion_test
   superglm.DispersionTestResult
   superglm.score_test_zi
   superglm.ScoreTestZIResult
   superglm.zero_inflation_index
   superglm.ZeroInflationResult
   superglm.vuong_test
   superglm.VuongTestResult
```

## GLM model checks

The data behind each check of a fitted `SuperGLM`'s predicted distribution, one payload per
call with `to_json()`; `SuperGLM.diagnostics_data` names each by kind, and
`SuperGLM.plot_diagnostics` draws its Q-Q and calibration panels from them. Every check holds
one band for all its points or groups at once; on rows held out from the fit, pass
`glm_null_replicates` as `replicates=` to read that band's level from simulated replicates.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   superglm.glm_residual_rows
   superglm.GLMResidualRows
   superglm.qq_check
   superglm.QQCheck
   superglm.qq_envelope
   superglm.QQEnvelope
   superglm.pit_check
   superglm.PITCheck
   superglm.residual_bins
   superglm.ResidualBins
   superglm.actual_expected_table
   superglm.ActualExpectedTable
   superglm.glm_null_replicates
   superglm.GLMNullReplicates
```

The methods behind each check, and how a check reads its level from known parameters or from
replicates:

```{eval-rst}
.. automodule:: superglm.inference.checks
```
