# Test a forecast over time

Pass `cv=sg.WalkForward(test=..., train=...)` to `cross_validate` to score a forecast as it would have been used: fit on the past, test on the dates after it, step forward and repeat ("walk forward", or rolling-origin evaluation: Tashman, *International Journal of Forecasting* 16, 2000). `WalkForward` counts dates rather than rows, so a table with many shares, shops or half hours on each date is never split inside a date.

```text
model = sg.SuperGLM(family="gaussian", terms=[...], cluster="date", horizon=21)
sg.cross_validate(model, df, df["ahead"], cv=sg.WalkForward(test=21, train=750), fit_mode="update")
```

Each fold trains on 750 dates, leaves out the 20 dates after them (`horizon - 1`), tests on the next 21 dates and advances by 21 dates. With `fit_mode="update"`, each fold updates the previous fold's model just as [the nightly routine](update-with-new-rows.md) does. With `fit_mode="fit_reml"`, every fold fits from scratch on all of its training rows.

## Walk forward over dates

The example below simulates 240 trading dates across 20 shares, with three slow-moving predictor signals per share that carry no true predictive power and the return over the next 21 trading days as the response.

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(11)
dates, shares, ahead = 240, 20, 21
signals = rng.normal(size=(dates, shares, 3))
for t in range(1, dates):
    signals[t] = 0.98 * signals[t - 1] + 0.2 * signals[t]  # they move slowly and predict nothing
daily = rng.normal(0, 0.01, (dates + ahead, shares))
daily += rng.normal(0, 0.006, (dates + ahead, 1))  # what all shares have in common on a day
total = np.vstack([np.zeros(shares), daily.cumsum(axis=0)])
df = pd.DataFrame(signals.reshape(-1, 3), columns=["value", "size", "trend"])
df["date"] = np.repeat(pd.bdate_range("2024-01-01", periods=dates), shares)
df["ahead"] = (total[ahead:] - total[:-ahead])[:dates].ravel()  # the next 21 days' return

model = sg.SuperGLM(
    family="gaussian",
    terms=[sg.s("value"), sg.s("size"), sg.s("trend")],
    cluster="date",
    horizon=21,
)
walk = sg.WalkForward(test=5, train=120)
result = sg.cross_validate(
    model, df, df["ahead"], cv=walk, fit_mode="update", return_oof=True, return_estimators=True
)
columns = ["trained from", "trained to", "tested from", "tested to", "updated", "deviance"]
print(result.fold_scores[columns])
```

This produces 20 folds, one row per fold in `result.fold_scores`. The first fold trains on 1 January to 14 June 2024, leaves out the 20 trading days after that and tests on 15 to 19 July 2024. Test blocks are counted backwards from the newest date, so the newest date is always tested, every test block is full and any older dates left over are only trained on or omitted.

In the fold table, `updated` is `False` for the first fold (fitted with `fit_reml()`) and `True` for every later fold built from the previous one with `update()`. `result.estimators` holds one fitted model per fold, `result.oof_predictions` holds each tested row's out-of-fold prediction (`NaN` before the first test block), and `result.plot_terms_by_fold(df)` plots each curve as it stood at every fold.

## Why some dates are left out

Leave a gap of `horizon - 1` dates whenever each response spans several future dates, or training responses will overlap the test period and inflate the score. With a 21-day return, the responses on the last 20 training dates reach into the test block and would not yet have been known on the first test date. Because a slow-moving signal has nearly the same value on neighbouring dates, a model that fits noise in those training returns looks as though it forecasts the test returns. Dropping those rows between training and test — called purging in finance (Lopez de Prado, *Advances in Financial Machine Learning*, 2018, chapter 7) and one-sided h-block cross-validation in statistics (Burman, Chow and Nolan, *Biometrika* 81, 1994) — removes that overlap.

```python
def score(result):
    """The correlation of prediction and return over a date's shares, averaged over 100 dates."""
    tested = df.assign(predicted=result.oof_predictions).tail(100 * shares).groupby("date")
    return np.mean([date["predicted"].corr(date["ahead"]) for _, date in tested])


leaky = sg.WalkForward(test=5, train=120, gap=0)
without = sg.cross_validate(model, df, df["ahead"], cv=leaky, fit_mode="update", return_oof=True)
print(score(without), score(result))
```

This prints 0.07 without the gap and -0.03 with it. Because the signals have no true predictive power, the second figure is right: no skill beyond chance. `score()` evaluates both runs over the same last 100 dates (`gap=0` also tests 20 earlier dates before them), so only the training rows differ. Across 60 simulated tables (`docs/scripts/walk_forward_leak.py`), the pattern repeats:

| Correlation of prediction and return, average of 60 tables (standard error) | `gap=0` | 20 dates left out |
|---|---:|---:|
| `cluster="date", horizon=21` | 0.075 (0.010) | -0.012 (0.011) |
| Rows taken as independent | 0.098 (0.008) | -0.005 (0.010) |

A model without `horizon=` leaves no gap on its own. Pass `gap=` yourself as one less than the number of dates each response spans. Any explicit `gap=` is used as given, overriding `horizon=`.

## Which labels are counted

`WalkForward` counts labels — distinct values of the date or grouping column, such as trading dates — rather than rows.

- Labels come from the model's `cluster=` column, or from `groups=` when passed (for example `groups=df["date"]` for a model without `cluster=`, or for `SuperLSS`).
- Pass `groups=np.arange(len(df))` to treat each row as its own label in table order.
- Labels must sort in chronological order: dates, numbers or ISO 8601 text with one spelling per instant (`2025-01-03` alongside `2025-01-03T00:00` is refused). Table rows may appear in any order.
- `horizon=` counts labels of `cluster=`. If `groups=` divides the rows differently (such as weeks alongside daily `cluster=`), pass `gap=` in labels of `groups=`.
- Only labels with at least one row of positive sample weight are counted. A zero-weight row is scored with its own date, or with the latest earlier positive-weight date when its own has none.

## Rolling or expanding

Pass `expanding=False` (the default) for a fixed rolling window of `train` dates, or `expanding=True` to train on every date before the gap (at least `train` dates). Rolling windows drop older dates, keeping fold sizes comparable and revealing relationships that drift over time. Expanding windows give each later fold more training data.

## Refit or update

Use `fit_mode="update"` to replay the nightly update workflow quickly on large tables, or `fit_mode="fit_reml"` when you need a model `update()` does not support or want knots recomputed on every fold.

| | `fit_mode="update"` | `fit_mode="fit_reml"` |
|---|---|---|
| What a fold is | `update()` of the fold before with the new dates, `last=` those kept | `fit_reml()` on its rows |
| Knots and range | the first fold's, throughout | each fold's own |
| Base levels | the most common in the first fold's training rows | the same |
| Models | what [`update()` takes](update-with-new-rows.md#what-update-cannot-do): Gaussian, no `re()`, no shape rules | any |
| 50 folds of 750,000 rows (750 dates), one core | 21 s | 149 s |

Timings above come from `docs/scripts/walk_forward_time.py`.

With the first fold's knots and range stated explicitly, updated and refitted folds agree to within a millionth of a standard error. The exception is `discrete=True`: `update()` evaluates unbinned covariate values whereas `fit_reml()` bins them, which differed by up to 0.05 of a standard error in one test. A rolling window requires `cluster=` on the model. Without it, `update()` can only append rows, so pass `expanding=True`. When each date has fewer rows than the model has basis columns, as in the small example above, updating is no faster than refitting.

When `update()` does not support a model, `cross_validate` refuses it, before the first fold where the model alone shows it, rather than falling back silently to `"fit_reml"`. A fold whose rows `update()` rejects — for instance, a factor level that did not appear in the first fold — fails like any other fold: its scores are left blank (`NaN`), the warning log states why, and the next fold starts afresh with `fit_reml()` (`updated` is `False`).

## Use it elsewhere

`WalkForward` works anywhere a scikit-learn splitter is accepted, including `cross_val_score` and `GridSearchCV`. Pass the dates as `groups=`, and set `gap=` explicitly because external tools have no model `horizon=` to read.

## What it does not tell you

Walk-forward cross-validation gives an honest measure of past forecast accuracy, not a proof that the highest-scoring model is the true data-generating model. Even for two-sided h-block cross-validation, consistency of model selection remains open: Zheng (arXiv 1910.08904) shows that the proof in Racine (*Journal of Econometrics* 99, 2000) does not hold. Comparing many specifications on the same dates and picking the winner also biases its score upwards, so hold back the latest dates from every comparison.
