# Which chart answers which question

Every check on a fitted model tests a different failure. A chart that catches a
miscalibrated tail will miss a ranking problem; a single holdout score will
average away a real miss in one corner of the data.

These charts check **predictions**, never a commercial tariff: expected claim
frequency, expected claim size, or pure premium (expected loss cost).

## The eight questions at a glance

| Question | Chart to open | Public call | Guide |
|---|---|---|---|
| Do policies with a predicted loss cost of £300 a year cost £300? | Mean reliability, actual over expected, exceedance reliability | `superglm.mean_reliability`, `SuperGLM.plot_diagnostics`, `SuperLSS.actual_expected`, `SuperLSS.calibration` + `plot_calibration` | [Read a reliability diagram](../how-to/read-reliability-diagram.md), [Read an exceedance reliability diagram](../how-to/read-exceedance-reliability.md), [Checking a distributional fit](../how-to/check-a-distributional-fit.md#2-where-is-it-wrong-and-in-which-moment) |
| Is the new model better for my decisions? | Mean and quantile Murphy diagrams, paired holdout scores, double lift | `superglm.compare(..., murphy="mean")`, `SuperGLM.compare`, `SuperLSS.compare(..., murphy_quantile=...)`, `cross_validate`, `double_lift_chart` | [Read a Murphy diagram](../how-to/read-murphy-diagram.md), [Compare models on holdout](../how-to/compare-models-on-holdout.md), [Checking a distributional fit](../how-to/check-a-distributional-fit.md#5-how-do-candidates-compare) |
| Calibration or ranking? | Mean reliability (MCB vs DSC) beside Lorenz curve | `superglm.mean_reliability`, `superglm.compare`, `lorenz_curve`, `SuperLSS.actual_expected`, `SuperLSS.calibration` | [Read a reliability diagram](../how-to/read-reliability-diagram.md), [Read a Murphy diagram](../how-to/read-murphy-diagram.md), [Compare models on holdout](../how-to/compare-models-on-holdout.md#lorenz-curve-and-gini) |
| Which claim-size law, and at which amounts? | Body log-score ladder, generalized gamma map, CRPS by threshold, residual diagnostics, centile fan, posterior curves, proper scores | `superglm.score_ladder`, `superglm.gg_map`, `superglm.compare(..., truncation=..., censored=...)`, `superglm.crps_by_threshold`, `Splice.scores`, `Splice.residuals`, `Splice.actual_expected`, `SuperLSS.plot_diagnostics`, `SuperLSS.check`, `SuperLSS.risk_curves` + `plot_risk_curves`, `SuperLSS.posterior_bounds`, `SuperLSS.scores` | [Read claim-body choice](../how-to/read-claim-body-choice.md), [Read CRPS by threshold](../how-to/read-crps-by-threshold.md), [Read a centile fan](../how-to/read-centile-fan.md), [Read posterior curves](../how-to/read-posterior-curves.md), [Checking a distributional fit](../how-to/check-a-distributional-fit.md#1-is-the-family-right) |
| Where does the tail start? | Threshold stability, mean excess, shape likelihood, tail Q-Q, chance above the threshold, return levels | `threshold_stability` + `plot_threshold_stability`, `mean_excess` + `plot_mean_excess`, `splice_mean_excess`, `shape_likelihood`, `tail_qq`, `chance_above`, `Splice.predict_quantile` + `splice.tail_.posterior_bounds` | [Read a threshold stability plot](../how-to/read-threshold-stability.md), [Read the tail checks](../how-to/read-tail-checks.md), [Read a return-level plot](../how-to/read-return-levels.md) |
| Old model, new data, new features? | Two-step holdout comparison on the newest period | `SuperGLM.clone_unfitted()`, `SuperLSS(...)`, `superglm.compare(..., clusters=...)`, `superglm.mean_reliability` | [Compare an old model with new data](../how-to/compare-an-old-model-with-new-data.md) |
| Is my offset right? | Offset check (actual over expected by offset band and free slope) and locked offset panel | `offset_check`, `SuperGLM.offset_check`, `SuperLSS.offset_check`, `offset_smooth`, `plot` | [Read the offset check](../how-to/read-the-offset-check.md) |
| Does a curve miss a pattern its rows leave? | Curve-check table (no chart) | `SuperGLM.curve_check`, `SuperLSS.curve_check` | [Check the size of a curve](../how-to/check-the-size-of-a-curve.md) |

## 1. Do policies with a predicted loss cost of £300 a year cost £300?

This is a **calibration** question: when the model predicts an expected claim
frequency, expected claim size, or pure premium, does the realised average match
it?

- For any fitted `SuperGLM`, `SuperLSS`, `Splice`, `Forecast`, or array of
  stored predictions, call `superglm.mean_reliability(model, X, y, sample_weight=exposure)`
  for a rate response `y` (for count models fitted with `offset=np.log(exposure)`,
  pass claim counts with `offset=np.log(exposure)` and `exposure=exposure` explicitly).
  It draws the exposure-weighted CORP isotonic staircase with a whole-graph 95%
  consistency band, a zero strip, and the MCB / DSC / UNC decomposition. See
  [Read a reliability diagram](../how-to/read-reliability-diagram.md).
- For a `SuperGLM`, `model.plot_diagnostics(X, y, sample_weight=exposure)` (with
  `y` a rate; pass claim counts and `offset=np.log(exposure)` for a count model)
  also shows binned actual against expected beside the quantile residual checks.
- For a `SuperLSS`, call `model.actual_expected(X, y, covariate)` to check
  actual over expected by segment or covariate band, as a ratio of weighted sums
  with a standard error from the fitted law.
- To check whether there are more claim-free policies than the model expects, or
  more large claims, pass `above=0` (or any threshold) to
  `SuperLSS.actual_expected` or `superglm.actual_expected_table`. It compares
  the observed and expected counts of rows above that amount across any column;
  see [Check claim-free policies](../how-to/check-claim-free-policies.md).
- When the question is a **probability** — "of claims predicted to have a 10%
  chance of exceeding 10,000, do 10% exceed it?" — call
  `model.calibration(X, y, thresholds=(10_000,))` and draw it with
  `superglm.plotting.plot_calibration`. See
  [Read an exceedance reliability diagram](../how-to/read-exceedance-reliability.md).

## 2. Is the new model better for my decisions?

One overall score says whether a candidate is better on average; a decision
check says *where* the gain sits.

- Compare any two fitted models (or stored predictions) on the same held-out
  rows with `superglm.compare(a, b, X, y, sample_weight=exposure, murphy="mean")`
  for a rate response `y` (for count models fitted with an offset, pass claim
  counts with `offset=np.log(exposure)` and `exposure=exposure`; or call
  `a.compare(b, ...)` on `SuperGLM` or `SuperLSS`). It returns the paired
  score difference per unit of weight with HC1 or cluster-robust (`clusters=`)
  standard errors, a per-segment breakdown (`by=`), a Tweedie power sweep, and
  the mean Murphy diagram with a simultaneous sup-t band. See
  [Read a Murphy diagram](../how-to/read-murphy-diagram.md).
- Compare candidates across training folds with `cross_validate` (deviance,
  negative log-likelihood, CRPS) so training-set overfitting cannot disguise
  itself as lift.
- Draw `double_lift_chart` on holdout to see whether the challenger tracks
  actuals more closely where the two models disagree most.
- For two `SuperLSS` fits, call `model.compare(other, X, y, which="log", by=...)`
  (or `which="crps"`) for paired row-by-row distributional differences, and add
  `murphy_quantile=0.9` to inspect elementary scores across cut-offs for that
  predicted quantile. See [Compare models on holdout](../how-to/compare-models-on-holdout.md)
  and [Checking a distributional fit](../how-to/check-a-distributional-fit.md#5-how-do-candidates-compare).

## 3. Calibration or ranking?

A model can put risks in the right order and still state the wrong level or
spread; another can be right on average across the book while failing to tell
good risks from bad. Keep the two separate:

- **Exact score split:** `superglm.mean_reliability` decomposes the mean
  Bregman score into miscalibration (`mcb`), discrimination (`dsc`) and
  uncertainty (`unc`), with $R^* = (\mathrm{DSC} - \mathrm{MCB}) / \mathrm{UNC}$.
  A model can be calibrated (`mcb` below its luck line) and still have weak
  discrimination — calibrated is not the same as good. Pair it with
  `superglm.compare`. See
  [Read a reliability diagram](../how-to/read-reliability-diagram.md) and
  [Read a Murphy diagram](../how-to/read-murphy-diagram.md).
- **Ranking:** `lorenz_curve(y_obs, y_pred, exposure=exposure)` measures how
  well predictions order the book (Gini ratio). It ignores an overall scale
  shift and misses separated cells that blow up out-of-sample deviance.
- **Calibration by input or tail:** `SuperLSS.actual_expected`,
  `SuperLSS.calibration` (interval coverage, quantile calibration, exceedance
  reliability) and `SuperGLM.plot_diagnostics` check whether the predicted
  numbers come true.

Always pair ranking with calibration and an out-of-sample proper score
(`superglm.compare`, `cross_validate` or `SuperLSS.scores`). A level error can
be fixed with a rescale; weak ranking needs better inputs.

## 4. Which claim-size law, and at which amounts?

For claim severity, Mean alone is not enough: CV and shape decide large-loss
probabilities and excess layers.

- **Does the family fit at all?** Call `model.plot_diagnostics(X, y)` for the
  Q-Q envelope, worm plot and PIT histogram. Follow with `model.check(X, y, col)`
  and `model.check_2d(X, y, col1, col2)` to see *which covariate range* and
  *which moment* (mean, spread, skewness) fails.
- **How do spread and quantiles move with an input?** Draw a centile fan with
  `model.risk_curves(...)` + `superglm.plotting.plot_risk_curves` (or the full
  density with `model.density_fan(...)` + `plot_density_fan`). See
  [Read a centile fan](../how-to/read-centile-fan.md).
- **Is that curve real, or could the effect be flat?** Draw plausible curves from
  the fit's posterior with `model.posterior_bounds(..., covariance="corrected", return_draws=True)`.
  See [Read posterior curves](../how-to/read-posterior-curves.md).
- **Which claim-size body below a splice threshold?** Rank truncated `SuperLSS`
  candidate bodies on held-out claims with `superglm.score_ladder(fits, X, y, truncation=...)`
  (or pair any two truncated or censored `SuperLSS` bodies with
  `superglm.compare(..., truncation=..., censored=...)` /
  `SuperLSS.compare(..., truncation=..., censored=...)`), and place a
  `GeneralizedGammaLSS` fit beside its log-normal, Weibull and gamma special
  cases with `superglm.gg_map(gg_fit)`. See
  [Read claim-body choice](../how-to/read-claim-body-choice.md).
- **Which candidate family scores better, and at which claim amounts?** Compare
  held-out `log` score and `crps` across any pair of `SuperGLM`, `SuperLSS`, or
  `Splice` models with `superglm.compare(..., which="log")` or `which="crps"`
  (and `SuperLSS.scores` / `Splice.scores`, passing `truncation=` for body
  families below a large-loss threshold or `thresholds=(u,)` for
  threshold-weighted CRPS above it). Call
  `superglm.crps_by_threshold(a, X, y, b=b, decompose=True)` to see *at which
  amounts* one model beats the other with a simultaneous sup-t band, and where
  miscalibration `MCB(z)` rises above its luck line. For a `Splice`, pair that
  with `splice.residuals(X, y)` and `splice.actual_expected(X, y, covariate)` to
  catch missing severity factors by input. See
  [Read CRPS by threshold](../how-to/read-crps-by-threshold.md). Inspect one
  row's body and tail directly with `plot_distribution`.

## 5. Where does the tail start?

A spliced severity model (`Splice`) puts a body family below a threshold $u$ and
a generalised Pareto tail above it. Choosing $u$ is a modelling choice backed by
three charts:

1. **Mean excess:** `mean_excess(y)` + `plot_mean_excess` looks for where the
   average excess above $u$ turns straight. See
   [Choosing a tail threshold](../how-to/fit-a-distributional-model.md#choosing-a-tail-threshold).
2. **Threshold stability:** `threshold_stability(X, y, thresholds=...)` +
   `plot_threshold_stability` checks where the fitted tail shape (and, for a
   classical tail, the threshold-free modified scale) stops drifting and settles
   into a plateau. See [Read a threshold stability plot](../how-to/read-threshold-stability.md).
3. **Return levels:** once `Splice` is fitted, `splice.predict_quantile` and
   `splice.tail_.posterior_bounds` turn that tail into the claim size expected
   once in $T$ years, with its posterior band beside the observed large claims.
   See [Read a return-level plot](../how-to/read-return-levels.md).

## 6. Old model, new data, new features?

Comparing a brand-new specification on fresh data directly against an older
deployed model mixes two effects: **portfolio drift** and **new features**. Hold
out the newest period and split the comparison into two `superglm.compare`
steps:

1. **Measure drift:** keep the deployed model frozen as fitted, refit the same
   specification on the new training rows, and score both fitted models as they
   stand on the newest held-out rows:
   - For a `SuperGLM`, clone and refit with `deployed.clone_unfitted().fit(...)`
     (or `.fit_reml(...)`, matching how the deployed model was fitted).
   - For a `SuperLSS`, rebuild the model from the same family and predictor
     declarations — for example `SuperLSS(family, mean=[...], scale=[...])` —
     then fit it on the new training rows (`clone_unfitted()` is `SuperGLM`-only).
2. **Measure the new features:** score the new-feature model against that refit
   on the same held-out rows.

In both steps, call `superglm.compare(refit, deployed, ...)` and
`superglm.compare(extended, refit, ...)` (passing `clusters=` for repeated
policies, and `which="log"` or `"crps"` for distributional `SuperLSS` checks),
and pair them with `superglm.mean_reliability` on each model. Both calls score
the fitted models as they stand — do not refit both models on the new data (for
example with cross-validation), because refitting erases the drift between the
deployed coefficients and the refit.

See [Compare an old model with new data](../how-to/compare-an-old-model-with-new-data.md).

## 7. Is my offset right?

An offset enters a linear predictor with its coefficient fixed at 1 — assuming,
for example, that expected claim counts scale strictly in proportion to
exposure.

- **Check it on held-out rows:** call `offset_check(model, X_holdout, y_holdout, offset=...)`
  (or `model.offset_check(...)` on a `SuperGLM` or `SuperLSS`) to see actual
  over expected across equal-weight offset bands with whole-graph intervals,
  beside the free slope from a two-parameter recalibration. Pass
  `offset_source=` to read bands in the source column's units, and `parameter=`
  on a `SuperLSS` when more than one parameter carries an offset. On a `Splice`,
  check `splice.tail_` and (with `method="split"`) `splice.exceedance_`;
  censored or truncated rows, including the body, are refused and take
  `offset_smooth()` beside the offset instead.
- **See the offset itself:** `model.plot()` draws every offset last as a locked
  panel (`fixed at 1, not estimated`).
- **Add a smooth only when the offset is known when you predict:** keep the
  offset and add `offset_smooth()` (`SuperGLM`, or a `SuperLSS` predictor whose
  offset is one column of `X`) so REML can keep the fixed line, tilt to a free
  slope, or bend where the data require it. For a full-year prediction of cover
  that can end early, keep the plain offset whatever the slope.

See [Read the offset check](../how-to/read-the-offset-check.md).

## 8. Does a curve miss a pattern its rows leave?

A curve with `k` functions can bend only so often, and smoothing only removes bends rather than adding them. Calling `model.curve_check()` reads the fitted rows and reports, for each curve, what to type and how much deviance that change is estimated to save on as many new rows: a larger curve, better placed knots, or individual values held off the curve. In a `SuperLSS` it also names a curve the smoothing search left too straight, once a refit has confirmed it. Where values differ one by one, as places or customers do, `try` mostly stays empty and the note names `RandomEffect()` beside the curve with what a random level per value would save. It does not look for step jumps (inspect the curve plot first) or for interactions between columns (run `screen_interactions` on `SuperGLM` once the main curves are settled).

See [Check the size of a curve](../how-to/check-the-size-of-a-curve.md).

## What no overall score can see: the far tail

```{admonition} Blind spot of book-wide scores
:class: warning

Deviance, the log score and the unweighted CRPS average over every row in the
book. A 1-in-100 or 1-in-1,000 claim makes up a tiny fraction of rows, so a
model whose far tail is off by a factor of two can still tie on every overall
score.
```

Never rely on a single book-wide score to sign off an extreme quantile, a high
excess layer, or a large-loss load. Pair the overall score with three
tail-focused checks:

- **[Threshold stability](../how-to/read-threshold-stability.md):** verify that
  the generalised Pareto tail starts where the body ends, not on a false
  plateau or against the upper shape wall.
- **[Exceedance reliability](../how-to/read-exceedance-reliability.md):** check
  whether the model's predicted chance of crossing a large-loss threshold matches
  the realised exceedance rate.
- **[Return levels](../how-to/read-return-levels.md):** check what the fitted
  tail implies at 1-year, 10-year and 100-year return periods, and how wide the
  uncertainty band grows where large claims are scarce.

When comparing two models specifically above a pre-chosen threshold $u$, score
the tail directly with threshold-weighted CRPS:
`model.scores(X, y, which=("crps",), thresholds=(u,))`.

## Chart reading guides

Each reading guide shows a real chart from `superglm` with numbered rings, six
shapes to recognise, plain-language sentences for meetings, and the maths folded
away:

- [Read a reliability diagram](../how-to/read-reliability-diagram.md)
- [Read a Murphy diagram](../how-to/read-murphy-diagram.md)
- [Read claim-body choice](../how-to/read-claim-body-choice.md)
- [Read CRPS by threshold](../how-to/read-crps-by-threshold.md)
- [Compare an old model with new data](../how-to/compare-an-old-model-with-new-data.md)
- [Read an exceedance reliability diagram](../how-to/read-exceedance-reliability.md)
- [Read a threshold stability plot](../how-to/read-threshold-stability.md)
- [Read the tail checks](../how-to/read-tail-checks.md)
- [Read a return-level plot](../how-to/read-return-levels.md)
- [Read a centile fan](../how-to/read-centile-fan.md)
- [Read posterior curves](../how-to/read-posterior-curves.md)
- [Read the offset check](../how-to/read-the-offset-check.md)
