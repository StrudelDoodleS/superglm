# Checks, explanations and handover

Open when validating a model, diagnosing calibration or curves, explaining a prediction or exporting outputs. In the snippets below, `df`, `y`, `exposure` and `test`, `y_test`, `exposure_test` are training and held-out policy tables; `claims`, `amount` and `claims_test`, `amount_test` are individual claim tables. Take column names and thresholds from the task, not the examples. Print an unfamiliar callable's signature with `inspect.signature` before the first call, and print check results before formatting fields (optional fields such as `by_segment`, `clusters`, `murphy` or `outside` without a band are `None` until requested).

## Which check answers which question

| Question | Call | How to read it |
|---|---|---|
| Is this model better than the other? | `sg.compare(new, old, X, y, offset=, which=, clusters=)` | `mean_diff` below 0 favours the first model; argument is `which=` (not `score=`); cluster count is on `.clusters["groups"]`, not in `.overall`; also compares two arrays with `X=None, y=y, which="poisson", clusters=...` (without `which=`, arrays use squared error); pass `which="log"` for negative binomials with different dispersion; for `MultinomialLSS`, use `lss.compare(other, X, y)` or pass `which="log"` |
| Does it hold across folds? | `sg.cross_validate(model, X, y, cv=splitter, groups=, offset=, fit_mode="fit_reml", scoring=)` | pass a splitter object; Gini comes from `scoring=("deviance", "gini")` here (not `metrics()`); reuse the same folds across candidates; choose terms inside each fold's training split or state that selection-fold scores are flattering |
| Are predictions calibrated by segment? | `sg.actual_expected_table(model, X, y, by, offset=, above=)` | `by` is one value per row (not a column name string); pass `above=0` or `above=1` to count rows above a cut; a segment outside its interval is evidence |
| Are predictions calibrated from low to high? | `sg.mean_reliability(model, X, y, offset=, exposure=, score=)`; array of means: `sg.mean_reliability(means, X=None, y=y, score=...)` | second position is `X` (pass `X=None` for an array); argument is `score=` (not `which=`); `outside` counts steps outside the confidence band (`None` for arrays without `sampler=` or `replicates=`) |
| Are zeros above the count or cost law? | `sg.zero_inflation_index(y, mu, family=, theta=)`, `lss.predict_zero(X)`; by band: `sg.actual_expected_table(..., above=0)` | outcomes `y` first, then predicted means `mu` (`"poisson"` or `"nb2"` with `theta=`); `predict_zero` returns `"zero"` (plus `"extra"` and `"own"` for `ZIP`, `ZINB` and `ZIT`) on any law with mass at zero; low exposure alone gives many zeros without extra-zero structure |
| What are deviance, AIC and Pearson chi-square? | `model.metrics(X, y, offset=)` | requires `X` and `y` (unlike `summary()`); `aic` and `aicc` use `aic_df` (counting smoothing selection and estimated dispersion, size or power — do not add `+ 2` by hand); Gini comes from `cross_validate()`, not `metrics()` |
| Does the exposure offset hold? | `model.offset_check(X, y, offset=, offset_source=)` | read `.headline`; a free slope near 1 supports the offset; `offset_source` is a column name or named Series |
| Does a curve need more capacity or held-off values? | `model.curve_check(k=, cluster=)` (also on `SuperLSS`) | empty `try` means no remedy cleared the threshold (`note` may still advise `RandomEffect()` on a text copy for distinct values); `k=` tests one size, `cluster=` groups rows; skips jumps, interactions and sentinel codes such as 999 |
| Which interactions are worth fitting? | `model.screen_interactions(X, y, offset=)` | rank by `z` (includes spline- and ordered-by-numeric pairs); `attrs["deferred_features"]` lists deferred features |
| Can a term be dropped? | `model.drop1(X, y, offset=)` or `model.term_drop_diagnostics(X, y, offset=)`, then verify on held-out rows | both refuse models with `re()` or `FactorSmooth` (`NotImplementedError`): fit without the term and compare on held-out rows instead; a small p-value alone is not enough to keep a term |
| How uncertain is a predicted rate or class probability? | `model.mean_interval(X)` (same name across `SuperGLM`, `SuperLSS`, `SuperGLMRegressor`, `SuperGLMClassifier`), `lss.mean_curve(reference, covariate)` | interval for the mean of many similar risks (or each class probability in `(0, 1)` on `MultinomialLSS`), not one policy's outcome; returns blank ends with a warning on unsettled rows (or absent/sole classes); accepts `covariance=model.sandwich_covariance(...)` |
| What drives one prediction? | `model.term_contributions(X, reference=)`, `model.predict_link(X, reference=, se_fit=True)` | contributions or link-scale difference relative to a named reference row (same names across all four model classes) |
| Is a distributional spread calibrated? | `lss.calibration(X, y, thresholds=[...])`, `lss.actual_expected(X, y, "VehGas", above=10_000)` | works on `PoissonLS`, `NegativeBinomialLS`, `ZIP`, `ZINB`, `ZIT` and `Hurdle` (`above=0`, `above=1`) as well as amounts; grouping column is passed by name |
| Are three-or-more-class probabilities calibrated and accurate? | `lss.calibration(X, y)`, `lss.scores(X, y, which=("log", "brier"))` | `calibration` returns one `mean_reliability` diagram per class; Brier runs from 0 (best) to 2; CRPS, quantiles, CDF, residuals and actual/expected are refused |
| Is last year's model still good on new rows? | `model.clone_unfitted().fit_reml(...)` on new rows, then add new columns | two steps separate portfolio drift from new-column gain |

Build reusable `Forecast` objects with `sg.Forecast.from_model(model, X, y, ...)` or `sg.Forecast.from_arrays(mean, y, ...)` rather than constructing `Forecast(...)` directly; pass no `X` or `y` when handing a `Forecast` to `compare` or `mean_reliability`.

## Running the checks

```python
import numpy as np
import superglm as sg

model = sg.SuperGLM(
    family="poisson", terms=[sg.s("DrivAge", k=4), sg.cat("VehGas"), sg.re("Region")]
)
model.fit_reml(df, y, offset=np.log(exposure))

checked = model.curve_check()
print(checked[["term", "k", "try", "saves", "saves_se"]].round(1).to_string(index=False))

by_brand = sg.actual_expected_table(
    model, test, y_test, test["VehBrand"], offset=np.log(exposure_test)
)
for brand, ratio, low, high in zip(by_brand.label, by_brand.ratio, by_brand.lower, by_brand.upper):
    print(brand, round(ratio, 2), "outside" if not low <= 1 <= high else "")

model.offset_check(test, y_test, offset=np.log(exposure_test), offset_source="Exposure").headline
reliability = sg.mean_reliability(
    model, test, y_test, offset=np.log(exposure_test), exposure=exposure_test
)
measure = model.metrics(df, y, offset=np.log(exposure))
factors = model.relativities(with_se=True)
print(factors["VehGas"].round(3).to_string(index=False))
pred = model.predict(test, offset=np.log(exposure_test))
flat = np.full(len(y_test), y.sum() / exposure.sum()) * exposure_test.to_numpy()
gap = sg.compare(pred, flat, X=None, y=y_test, which="poisson", clusters=test["Customer"]).overall
zeros = sg.zero_inflation_index(y_test, pred, family="poisson")
fc = sg.Forecast.from_arrays(pred, y_test, exposure=exposure_test)
(
    reliability.outside,
    round(measure.pearson_chi2 / (measure.n_obs - measure.effective_df), 2),
    round(gap["t"], 2),
    round(zeros.ratio, 3),
    fc.source,
    model.mean_interval(test.head(2)).round(3),
)
```

```python
from sklearn.model_selection import GroupKFold

folds = sg.cross_validate(
    model,
    df,
    y,
    cv=GroupKFold(5),
    groups=df["Customer"],
    offset=np.log(exposure),
    fit_mode="fit_reml",
    scoring=("deviance", "gini"),
)
reference = df.iloc[0].to_dict()
print(model.term_contributions(test.head(2), reference=reference).round(2).to_string(index=False))
folds.mean_scores
```

```python
lss = sg.SuperLSS(sg.LogNormalLS(), mean=[sg.s("DrivAge", k=8)]).fit_reml(claims, amount)
lss.actual_expected(claims_test, amount_test, "VehGas", above=10_000)
```

- Small claim counts prove little: a segment with 25 claims carries roughly ±40% sampling error.
- Never report Gini without deviance: Gini measures ranking only and hides an overall level miss.

## Saving, reloading and rating tables

```python
import joblib

joblib.dump(model, "frequency.joblib")
again = joblib.load("frequency.joblib")
np.array_equal(again.predict(test), model.predict(test))
```

- A reloaded `SuperLSS` carries no training rows: pass `X_train=` when requesting `term_inference`, `summary` or `plot`.
- `model.export_rating_tables(path, X, y, offset=, offset_source=)` writes an Excel rating workbook (requiring `X` and `y`), including `re()` (trailing `(any other level)` row at `1.0` unless `unseen="error"`) and `FactorSmooth` (band-by-level grid with trailing `(any other level)` column; refuses `bin_strategy="exact"` and unidentified `sz` curves such as unbounded severity fits). `SuperLSS.export_rating_tables(...)` exports `re()` with levels at their raw values (look numbers up as numbers; categorical levels are stored as text; check training predictions against `lss.predict_parameters(X)`) and omits `FactorSmooth` parameters. For `MultinomialLSS`, `lss.rating_table_payload(X)` exports per-class odds tables against the reference with the probability rule in `notes` (not probability tables). Banded keys include both ends on the last band (`[a, b]`), and `Numeric` main effects follow a power rule. When building tables manually from `model.relativities()`, multiply by `np.exp(model.summary()["intercept"])` (not `result.intercept`, which can differ beside `OrderedCategorical` or thin/separated `sz` terms; `relativities()` omits each known level's `FactorSmooth` curve in `model.factor_smooth(name).curves`, surfaces and offsets) and check that the product reproduces `model.predict()`.
- `model.to_python()` (and `lss.to_python()`) returns a Python script string that refits the model rather than printing it: save the returned string to a file and supply the named inputs (such as `X`, `y`, and `offset` or `sample_weight`) noted in its header comment before running it.

## Further reading

- [Check the size of a curve](https://strudeldoodles.github.io/superglm/how-to/check-the-size-of-a-curve.html)
- [Screen interactions](https://strudeldoodles.github.io/superglm/how-to/screen-interactions.html)
- [Compare models on holdout](https://strudeldoodles.github.io/superglm/how-to/compare-models-on-holdout.html)
- [Read the offset check](https://strudeldoodles.github.io/superglm/how-to/read-the-offset-check.html)
- [How sure is a quote](https://strudeldoodles.github.io/superglm/how-to/how-sure-is-a-quote.html)
- [Check a distributional fit](https://strudeldoodles.github.io/superglm/how-to/check-a-distributional-fit.html)
- [Check claim-free policies](https://strudeldoodles.github.io/superglm/how-to/check-claim-free-policies.html)
- [Compare an old model with new data](https://strudeldoodles.github.io/superglm/how-to/compare-an-old-model-with-new-data.html)
- [Deploy a fitted model](https://strudeldoodles.github.io/superglm/how-to/deploy-a-fitted-model.html)
- [Which chart answers which question](https://strudeldoodles.github.io/superglm/explanation/which-chart-answers-which-question.html)
