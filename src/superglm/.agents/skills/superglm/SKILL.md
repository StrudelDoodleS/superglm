---
name: superglm
description: "Fit, check and hand over GLMs and GAMs with superglm (`import superglm`): claim frequency, claim amounts, severity, pure premium, multiclass outcomes, extra zeros, tariffs, rating factors, relativities, splines, curves, interactions, exposure, offsets, distributional spread and large losses. Open when building, diagnosing, comparing or updating a superglm model."
---

# superglm

In the examples below, `df`, `y` and `exposure` are training rows, claim counts and years on risk; `test`, `y_test` and `exposure_test` are held-out rows; `book` holds both. Take column names, thresholds and basis sizes (`k`) from the task, not from the examples. Before the first call to an unfamiliar `superglm` function or method, print its signature with `inspect.signature` or `help` (the API documentation files list names only). Start a long fit or cross-validation command once and wait for it to end; do not poll or restart it repeatedly.

## From table to checked model

1. **Settle the question and inspect the data first.** Confirm what one row represents and whether outputs are per unit time or for the row's own duration; response type (counts, amounts, cost, binary, multiclass); when each input was recorded and which columns are known at quote time; which unit repeats in the data and which units contain which (for example policies inside customers); and where the model will run (next year, new customers, new regions). Inspect missingness split by outcome, event counts per level, repeated units, exposures of 0 or above 1, numeric sentinel codes (0, 99, 999, -1), and rows and claims piled up at the ends or at repeated values of each numeric input (note any pile-up in the report). A column filled in or updated after an event scores strongly even on held-out rows: if its missing rate differs between event and non-event rows, its recording time is post-quote, or values sit off the usual scale and may already hold the outcome, treat that as a question for the data owner, exclude it or use quote-time values only, and state that choice. By default, blank values raise `ValueError` naming every blank column, count and option; pass `missing="level"` or `missing="average"` on each numeric or factor term instead of hand-making flags, avoiding `missing="level"` on any post-claim column (see [references/terms.md](references/terms.md)).

```python
import numpy as np
import superglm as sg

claimed = np.where(y > 0, "claim", "no claim")
print(df.isna().groupby(claimed).mean().T.loc[["VehValue"]])  # blank share by outcome
print(df.assign(claims=y).groupby("Region")["claims"].agg(["size", "sum"]).tail(3))
print(df.assign(claims=y).groupby("BonusMalus")["claims"].agg(["size", "sum"]).nlargest(3, "size"))
df["Customer"].duplicated().mean(), exposure.min(), exposure.max()
```

2. **Hold rows back before the first fit.** Keep all rows of the repeating enclosing unit on the same side with `GroupShuffleSplit`, or hold out the latest period when predicting forward, and state which unit was used. Reserve a second untouched test split for one final read, because repeated decisions on the same holdout inflate its score. For k-fold validation, pass a splitter object to `sg.cross_validate(..., cv=GroupKFold(5), groups=..., offset=..., fit_mode="fit_reml")` (an integer `cv` is refused); choose inputs inside each fold's training split, or state that scores from selection folds are flattering.

```python
from sklearn.model_selection import GroupShuffleSplit

fit_rows, kept_rows = next(
    GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=2).split(
        book, groups=book["Customer"]
    )
)
len(set(book["Customer"].iloc[fit_rows]) & set(book["Customer"].iloc[kept_rows]))
```

3. **Fit a simple baseline.** Defaults: `sg.s()` for a numeric curve, `sg.cat()` for a factor with events in every level, `sg.re()` for many or sparse levels, a bare column name for a linear effect, and `fit_reml`. Leave interactions until main effects settle. Pass exposure once: counts with `offset=np.log(exposure)` (default, needed for count checks), or rates `y / exposure` with `sample_weight=exposure`. Calling `predict` without `offset` returns annualised rates on a plain offset, and is refused when the model includes `sg.offset_smooth()` (pass `offset=np.zeros(len(test))` for a full year, or `offset=np.log(exposure_test)` for each row's own duration).

```python
age = sg.s("DrivAge", k=10)
terms = [age, sg.s("VehAge"), sg.s("BonusMalus"), sg.cat("VehGas"), sg.re("Region"), "LogDensity"]
first = sg.SuperGLM(family="poisson", terms=terms).fit_reml(df, y, offset=np.log(exposure))
first.reml_diagnostics()["converged"]
own_time = first.predict(test, offset=np.log(exposure_test))  # expected counts for row duration
a_year = first.predict(test)  # expected annual rate
round(y_test.sum() / own_time.sum(), 2), round(y_test.sum() / a_year.sum(), 2)
```

4. **Make one change at a time and judge on held-out rows.** Compare each candidate against the last kept model (starting from a simple baseline such as `sg.SuperGLM(family="poisson", terms=[sg.cat("VehGas")])`, or last year's model) using `sg.compare(new, old, ...)` with `clusters=` on the repeating unit (without it, standard errors are too small; read the cluster count on `.clusters`, not `.overall`). `sg.compare` takes `which=` (whereas `sg.mean_reliability` takes `score=`) and also gives the clustered error of the gain directly from two arrays of held-out predictions via `sg.compare(a, b, X=None, y=y, which="poisson", clusters=...)` (without `which=`, arrays are scored by squared error). `mean_diff` below 0 favours the first model. Keep a change only when the gain exceeds roughly two standard errors, overall actual over expected stays close to 1, and the largest predictions do not jump (average loss rarely flags one extreme prediction). Revert losing steps. After main effects settle, run `screen_interactions` and rank by `z` (a ranking score, not a p-value or effect size), then test the top one or two pairs one at a time using the same term objects already in `terms=`.

```python
def kept_back(new, old):
    score = sg.compare(
        new, old, test, y_test, offset=np.log(exposure_test), clusters=test["Customer"]
    ).overall
    expected = new.predict(test, offset=np.log(exposure_test))
    return {
        "gain": round(-score["mean_diff"] * score["n"], 1),
        "se": round(score["se"] * score["n"], 1),
        "ae": round(y_test.sum() / expected.sum(), 3),
        "top3_annual": np.sort(new.predict(test))[-3:].round(2).tolist(),
    }


power = sg.s("VehPower")
second = sg.SuperGLM(family="poisson", terms=[*terms, power]).fit_reml(
    df, y, offset=np.log(exposure)
)
kept_back(second, first)
found = second.screen_interactions(df, y, offset=np.log(exposure))
print(found[["feature_a", "feature_b", "kind", "z"]].head(3).round(1).to_string(index=False))
third = sg.SuperGLM(family="poisson", terms=[*terms, power, sg.interaction(age, power)]).fit_reml(
    df, y, offset=np.log(exposure)
)
kept_back(third, second)
```

5. **Check before handover, in order** (snippets in [references/checks.md](references/checks.md)):
   1. Convergence (`model.result.converged` and `reml_diagnostics()["converged"]` on `SuperGLM`, `lss.result_.converged` on `SuperLSS`) and every warning read.
   2. Overall held-out actual over expected (two SEs are roughly 2/√claims: ±20% at 100 claims, ±6% at 1,000).
   3. Actual over expected by every column, including excluded ones.
   4. `model.offset_check(...)`.
   5. Every curve and factor read once: sparse ends, pile-ups, blank standard errors, unexplained shapes.
   6. Dispersion and zeros: Pearson chi-square per df (`model.metrics(X, y, offset=...)`) and `sg.zero_inflation_index(y, mu, family=..., theta=...)` (outcomes first; `"poisson"` or `"nb2"`) plus `sg.actual_expected_table(..., above=0)` (or `lss.predict_zero(X)`) for counts and zero models; distributional checks for amounts; per-class `calibration` and log/Brier `scores` for multiclass.
   7. Rows with the largest and smallest predictions.
   8. Reload the saved model and verify identical predictions (on a reloaded `SuperLSS`, pass `X_train=` to term curves and `summary`).
   9. Score the untouched final test split once.
6. **Hand over model, scripts and one-page report.** Save the fitted estimator with joblib, verify reloaded predictions, and keep the script behind every figure in the hand-in. Decide the three things the reader needs first and fit the page asked for: state effects first in money, claims or per cent, then how sure they are; omit bare test statistics and method names for non-statisticians (or keep method names to a last technical line). Cover rows and period; holdout split and the repeating unit used for splits and `clusters=`; gain over baseline with its uncertainty; overall and segment actual over expected; pile-ups and zero- or low-claim levels; the measured difference and uncertainty for every input tried and dropped, as for what was kept; prediction basis (annual vs row duration); and every assumption made. If two outputs for the same row come from different models, take both from one model or say which question each answers. For rating tables (`model.export_rating_tables(path, X, y, offset=...)`, which needs `X` and `y`, and exports `re()` and `FactorSmooth` — refusing `bin_strategy="exact"` and unidentified `sz` curves on `FactorSmooth`) and `model.to_python()`, see [references/checks.md](references/checks.md).

> Example opening: "Driver age, vehicle age and bonus-malus drive most of the difference in claim frequency across the 9,000 policies (2023–2025). Adding vehicle power improves held-out predictions across customers by 18 claims' worth of deviance (±5), while overall predicted claims stay within 1% of actuals. Policies in region R12 had no recorded claims; we grouped them with neighbouring rural regions and flag them below."

## What you see, what to use

Here *better* means held-out gain above two standard errors, overall actual over expected steady, and no jump in the largest predictions.

| You see | Try | Keep only if |
|---|---|---|
| `model.curve_check()` prints a size in `try`, e.g. `Spline(k=20)` | that `k` in the term (works on `SuperGLM` and `SuperLSS`; pass `k=` for one size, `cluster=` for grouped rows) | better |
| `curve_check()` prints `specials=[...]` or names `RandomEffect()` in `note` | inspect those rows first (unit error, sentinel code, recording shift); else add a factor for `specials` and `"other"`, or `sg.re()` on a text copy beside the curve | better |
| Actual over expected by numeric bin misses across neighbouring bins | `s()` instead of a linear term, or a larger `k` | better, and the bins return |
| Actual over expected misses by an excluded column | add that column | better |
| Effect steps at a known rule edge (age limit, discount class) | `.jump(at=70)` on the curve | better |
| `screen_interactions` puts a pair on top | declared term objects (never names): `age = sg.s("DrivAge")`, `power = sg.s("VehPower")`, then `sg.interaction(age, power)` | better on rows the screen did not see |
| Curve shape varies by group | `sg.interaction(sg.FactorSmooth("DrivAge", group="Region", basis="sz"))` (add `select=True` to shrink lines too); take the group's own `sg.cat()` or `sg.re()` out: the fit refuses both together | better; sparse `sz` groups keep the average curve with a level of their own |
| `SeparationWarning` (level, cell, number or per-level slope with no claims), or blank SE | read the notice's expected count (many expected suggests missing claims); group levels (`sg.collapse_levels`), fit uncrossed factors as `sg.re()`, cap (`sg.Constraint.fit.cap`), drop a claim-free number or interaction, or keep it (`fit_reml()` holds those rows and leaves other rows unchanged) | counts are too few to prove it: flag the affected rows in the report; silence via Python's warning filter on `sg.SeparationWarning`, never `separation="ignore"` |
| Counts overdispersed (Pearson chi-square per df above ~1.2) | `family=sg.NegativeBinomial("auto")` (read fitted size on `model.theta_`, not `model.family`) | AIC drops clearly (well over 2; `aic` counts smoothing and estimated size); means barely move, SEs and multi-claim chances do |
| Observed zeros exceed the plain model's predicted zeros (not low exposure alone) | `SuperLSS` with `sg.ZIP()`, `sg.ZINB()` or `sg.ZIT()` (some rows never claim), `tied=True` on these (same law using only the mean predictor, for few claims or one rating table) or `sg.Hurdle(base)` (different drivers for zero vs size; `link="cloglog"` with log exposure offset) | held-out log score beats the plain law (`sg.PoissonLS()`, `NegativeBinomialLS`, `TweedieLSS`) and `lss.result_.warnings` does not report no extra zeros |
| Amounts: log-normal sizes, or share of large claims misses by group | `SuperLSS` with `sg.LogNormalLS()` (models mean directly) and that group on `scale` | held-out log score and CRPS both improve |
| Amounts: largest claims exceed the model in every group | `Splice` with a threshold | log score improves and exceedances match on held-out rows |
| Three or more unordered classes (cover, channel, claim type) | `SuperLSS` with `sg.MultinomialLSS(classes)`, or `sg.SuperGLMClassifier` (two classes stay `binomial`) | held-out log and Brier scores improve and per-class `calibration` holds; pick a large reference present in every level |
| Curve breaks a required tariff rule | `constraint=sg.Constraint.fit.increasing` (or matching rule) | required: keep and report held-out cost; optional: keep only if cost is under two SEs |
| One unit (customer) has several rows | check which units contain which; grouped split, `clusters=`, then `sg.re("Customer")` | better, and adjust predictions for unseen units ([references/terms.md](references/terms.md)) |
| `offset_check` flags offset bands outside | confirm offset is log true time on risk; if duration is known at prediction, add `sg.offset_smooth()` (refuses `predict` without `offset`; pass zeros for a full year) | known: better. Unknown (quoting a full year ahead): keep the plain offset though the check fails, and note that full-year policies claim less than the annualised rate |
| Fit did not converge | read `reml_diagnostics()["convergence_note"]`, raise `max_reml_iter` | it converges; else report beside the outputs |

## Silent mistakes

| Mistake | What happens | What gives it away | Right |
|---|---|---|---|
| Exposure as offset and `sample_weight` | silent | total drifts where short policies claim more; inspect the call | pass exposure once |
| Counts with `sample_weight=exposure`, no offset | silent | outputs are neither annual nor for the row's duration | offset, or `y / exposure` with `sample_weight` |
| `predict` without offset read as row counts | silent | predicted total far exceeds actual claims | pass `offset` |
| Raw exposure as offset instead of log | silent | `offset_check`: every band outside | `np.log(exposure)` |
| Column populated or updated after a claim | silent; strong on holdout too | missing rate differs by outcome, post-quote timing, or values off usual scale | quote-time values only; check with owner |
| Same customer on both sides of split | silent | gain vanishes under a grouped split | split by customer |
| Silencing `SeparationWarning` with `separation="ignore"` | disables the `fit_reml()` hold | other rows' predictions and SEs shift | filter `sg.SeparationWarning` in Python, or fix the separated term |
| Judged on training rows | silent | deviance drops for every added term | held-out rows |
| AIC on claim amounts | silent | drops for noise terms on heavy tails | held-out rows |
| Two negative binomials with different dispersion compared by deviance | silent | nothing | `sg.compare(..., which="log")` |
| Customer `re()` applied raw to unseen customers | silent | unseen customers underpriced | apply unseen-unit factor ([references/terms.md](references/terms.md)) |
| Annual rate from mostly sub-year policies | silent | `offset_check` free slope below 1 | keep plain offset; report full-year A/E beside total |
| Sentinel code (e.g. 999) left as numeric | silent | `curve_check` may miss it | replace with `np.nan` and pass `missing="level"` or `"average"` |
| Arguments swapped in `zero_inflation_index` | silent | observed zeros read as 0 | pass outcomes `y` first, then predicted means `mu` |
| Array predictions in `compare` without `which=` | silent | scored by squared error instead of deviance | pass `which="poisson"` (or matching score) |

## References

- [references/terms.md](references/terms.md) — open when declaring or changing numeric terms, categoricals, random effects, missing values, unseen-unit scaling, interactions or shape rules.
- [references/fits.md](references/fits.md) — open when choosing a family, fitting method, `SuperLSS` distributional, multiclass or zero-inflated/hurdle model, or `Splice` tail model.
- [references/checks.md](references/checks.md) — open when running validation, diagnostics, uncertainty intervals, explanations, drift checks or rating-table exports.
- [API reference](https://strudeldoodles.github.io/superglm/api/index.html) — full signatures (site tracks master and may be ahead of the installed version).
