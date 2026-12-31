# Validation And Model Comparison

Validation belongs in the default modelling workflow, not as an afterthought
once a model is already chosen.

## Recommended Workflow

1. split data into training and holdout
2. compare candidate models with `cross_validate()` on training data
3. inspect fold-level deltas, not just one mean metric
4. refit the chosen candidates on all training data
5. evaluate holdout Lorenz and double-lift charts
6. use diagnostics to check residual behavior and calibration

## Cross-Validation

`cross_validate()` is the main comparison tool. For REML pricing models, call
it with `fit_mode="fit_reml"` so each fold uses the same fitting story as the
final model. It takes a `SuperLSS` too; see
[Check a distributional fit](check-a-distributional-fit.md#5-how-do-candidates-compare).

For claim counts and for choosing the family, AIC is a quick first look that
needs no folds; a difference under 2 points is no basis to choose. For claim
amounts use `cross_validate()` (or the tests in `summary()`, which do not cover
random effects), and to choose between `fit_ncv` and `fit_reml` use
`cross_validate()`. See
[Reading AIC](../explanation/families-and-weights.md#reading-aic).

The fitting examples on this page assume a Poisson rate response
(`y = claim_count / exposure`) fitted with `weight_semantics="frequency"`, for
which exposure is a replication weight. The contract is declared per model and
the default is `"prior"`, an EDM precision. If you also need robust
(`sandwich_covariance()`) standard errors, fit raw counts with
`offset=np.log(exposure)` (or rates under `"prior"`) instead: treating
fractional exposure as a frequency weight overstates HC sandwich standard
errors on partial-year policies (about 1.16 times the true spread in
simulation, against 1.03 with an offset). See
[Families & Dispersion](../explanation/families-and-weights.md#weight-semantics).

```python
from sklearn.model_selection import KFold
from superglm.model_selection import cross_validate

result = cross_validate(
    model,
    X,
    y,
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    sample_weight=exposure,
    fit_mode="fit_reml",
    scoring=("deviance", "nll", "gini"),
    return_oof=True,
)
```

Key outputs:

- `result.fold_scores`: per-fold metrics, fit time, convergence, and EDF
- `result.mean_scores` / `result.std_scores`: summary comparisons
- `result.oof_predictions`: out-of-fold predictions for every training row

Built-in deviance and NLL averages use the fitted model's declared likelihood
size: `sum(sample_weight)` under `weight_semantics="frequency"` and the count
of positive-weight rows under `"prior"`.

Typical metric interpretation:

| Metric | Measures | Better |
|--------|----------|--------|
| `deviance` | probabilistic fit | lower |
| `nll` | negative log-likelihood | lower |
| `gini` | ranking / segmentation power | higher |

Do not compare two negative binomial models by held-out `deviance` when each
estimates its own size (`families.nb2()` or `NegativeBinomial("auto")`): each
deviance uses its own fitted size, so adding a real factor made it worse in 12
of 12 simulated books. Use `scoring="nll"`, or give both the same stated size.

Out-of-fold predictions are especially useful for challenger analysis because
they let you compare models on the training portfolio without leaking each row
into its own fitted mean.

When rows share a customer or a month, name the grouping column in `cluster=`
first (see [Fit models when rows are grouped or related](fit-related-rows.md)
for when a `RandomEffect` beside it helps and when it does harm); when
counts are far more variable than the declared law allows, or rows
share overlapping neighbourhoods where a random effect cannot be used, see
[Choose smoothing by held-out prediction](choose-smoothing-by-holdout.md).
`cross_validate()` measures models on held-out folds; `fit_ncv()` uses the
same kind of hold-out to pick the smoothing.

## Holdout Business Evidence

After cross-validation, refit the chosen candidates on all training data and
evaluate them on holdout.

The `exposure=` argument to the business-validation helpers below is a
portfolio aggregation weight. It does not change or infer the fitted model's
declared `sample_weight` contract.

### Lorenz Curve And Gini

```python
from superglm.validation import lorenz_curve

result = lorenz_curve(y_obs, y_pred, exposure=exposure)
print(f"Gini ratio: {result.gini_ratio:.4f}")
```

The Gini ratio measures ranking power relative to perfect foresight. It is the
standard quick view of segmentation quality.

Do not score models on gini and balance alone: a fit with
[separated interaction cells](specify-interactions.md#separated-cells-exposure-without-response)
can move out-of-sample deviance by orders of magnitude while both stay
healthy. Keep out-of-sample deviance in every comparison.

### Double Lift Chart

Use the CAS-style double-lift chart when you need business-facing evidence that
a challenger is improving on the current model rather than just fitting well in
the abstract.

```python
from superglm.validation import double_lift_chart

result = double_lift_chart(
    y_obs=y_holdout,
    y_pred_model=mu_new,
    y_pred_current=mu_baseline,
    exposure=exposure_holdout,
    n_bins=20,
)
```

The chart sorts by the challenger/current relativity ratio, bins to equal
exposure, and shows whether the challenger tracks Actual more closely than the
baseline. Rows with the same ratio stay in one bin, so a tariff with few
distinct ratios gives fewer bins of uneven exposure.

## Diagnostic Plots

Use diagnostics after you have a candidate worth defending (here `y` is the
claim rate, as above; for a count model fitted with an offset, pass claim counts
and `offset=np.log(exposure)` instead of `sample_weight`).

```python
model.plot_diagnostics(X, y, sample_weight=exposure)
```

The four-panel diagnostic figure includes:

1. Q-Q with simulation envelope
2. sample-weighted calibration
3. residuals versus linear predictor
4. residual histogram with normal overlay

Diagnostic weighting follows the declared contract too: a replication weight
repeats a row's contribution without changing its response distribution, while
a prior weight gives row $i$ observation-specific dispersion
$\phi / w_i$. For exact discrete Poisson quantile residuals, diagnose raw
claim counts with `log(exposure)` as an offset; a rate plus replication weight
cannot reconstruct the corresponding count CDF.

For large datasets, the plotting code automatically switches to more efficient
rendering paths such as hexbin density summaries.

## Practical Comparison Advice

- use the same CV folds for all candidate models
- compare fold-level deltas, not just headline means
- keep holdout truly untouched until the challenger set is stable
- use both probabilistic metrics and business ranking metrics
- treat double-lift as the business communication chart

## Reading the diagnostic charts

For a map from each modelling question to the chart that answers it — and
marked-up visual guides for reading each chart — see:

- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
- [Read a reliability diagram](read-reliability-diagram.md)
- [Read a Murphy diagram](read-murphy-diagram.md)
- [Read claim-body choice](read-claim-body-choice.md)
- [Read CRPS by threshold](read-crps-by-threshold.md)
- [Read the tail checks](read-tail-checks.md)
- [Compare an old model with new data](compare-an-old-model-with-new-data.md)
- [Read an exceedance reliability diagram](read-exceedance-reliability.md)
- [Read a threshold stability plot](read-threshold-stability.md)
- [Read a return-level plot](read-return-levels.md)
- [Read a centile fan](read-centile-fan.md)
- [Read posterior curves](read-posterior-curves.md)
- [Read the offset check](read-the-offset-check.md)

See the [Plotting & Diagnostics Demo](../examples/plotting_diagnostics_demo.ipynb)
for a worked example on French MTPL2.
