# Test a forecast over time

NEON: facts: a forecast is judged as it would have been used: fitted on the past, tested on the dates after it, moved on, again and again ("walk forward", "rolling-origin evaluation": Tashman, *International Journal of Forecasting* 16, 2000). `cross_validate` does this with `cv=sg.WalkForward(test=..., train=...)`. It counts dates, not rows, so a table of many shares, shops or half hours a date is never cut inside a date.

```text
model = sg.SuperGLM(family="gaussian", terms=[...], cluster="date", horizon=21)
sg.cross_validate(model, df, df["ahead"], cv=sg.WalkForward(test=21, train=750), fit_mode="update")
```

NEON: facts: each fold trains on 750 dates, leaves out the 20 after them (`horizon - 1`), tests the next 21 and moves on by 21. `fit_mode="update"` refits as [the nightly routine](update-with-new-rows.md) does; `fit_mode="fit_reml"` fits every fold on all its rows.

## Walk forward over dates

NEON: facts: simulated data: 240 dates of 20 shares, three signals of each share that move slowly and pay nothing, and the return of the next 21 days as the response.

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

NEON: facts: 20 folds, one row each. The first trains on 1 January to 14 June 2024, leaves out the 20 trading days after that and tests 15 to 19 July. Blocks are counted back from the newest date: the newest is always tested, all blocks are full, and dates too old to fill one are trained on at most. `updated` is False for the first fold, which `fit_reml()` fitted, and True for those `update()` made from the one before. `result.estimators` holds one model a fold, `result.oof_predictions` each tested row's prediction, blank before the first block. `result.plot_terms_by_fold(df)` draws each curve as it stood at every fold.

## Why some dates are left out

NEON: facts: with a 21-day return, the last training rows' responses reach 20 dates into the test block. A signal that moves slowly has nearly the same value on those dates, so a model that learned the training returns appears to forecast the test returns. The gap (in finance "purging", Lopez de Prado, *Advances in Financial Machine Learning*, 2018, chapter 7; in statistics one side of h-block cross-validation, Burman, Chow and Nolan, *Biometrika* 81, 1994) leaves those rows out. None would have been known on the first test date either.

```python
def score(result):
    """The correlation of prediction and return over a date's shares, averaged over 100 dates."""
    tested = df.assign(predicted=result.oof_predictions).tail(100 * shares).groupby("date")
    return np.mean([date["predicted"].corr(date["ahead"]) for _, date in tested])


leaky = sg.WalkForward(test=5, train=120, gap=0)
without = sg.cross_validate(model, df, df["ahead"], cv=leaky, fit_mode="update", return_oof=True)
print(score(without), score(result))
```

NEON: facts: this prints 0.07 without the gap and -0.03 with it. The signals pay nothing, so the second is right: no skill beyond chance. `score()` reads the last 100 dates, which both test (without the gap there are 20 more before them); only what the model was trained on differs. Over 60 such tables (`docs/scripts/walk_forward_leak.py`):

| Correlation of prediction and return, average of 60 tables (standard error) | `gap=0` | 20 dates left out |
|---|---:|---:|
| `cluster="date", horizon=21` | 0.075 (0.010) | -0.012 (0.011) |
| Rows taken as independent | 0.098 (0.008) | -0.005 (0.010) |

NEON: facts: a model without `horizon=` leaves nothing out on its own: give `gap=` yourself, one less than the number of dates a response covers. A gap given by hand is used as given, whatever the model says.

## Which labels are counted

NEON: facts, one line each:

- the model's `cluster=` column, or `groups=` when given (`groups=df["date"]` for a model without `cluster=`, and for `SuperLSS`);
- `groups=np.arange(len(df))`: one row a label, in the order of the table;
- labels must sort in time: dates, numbers, ISO text (one text a time: `2025-01-03` beside `2025-01-03T00:00` is refused); rows may be in any order;
- `horizon=` counts labels of `cluster=`; with `groups=` that divide the rows in another way (weeks beside dates), `gap=` must be given in labels of `groups=`;
- only labels with a row of positive weight are counted; a row of weight zero is predicted with its date.

## Rolling or expanding

NEON: facts: `expanding=True` trains on every date before the gap, at least `train` of them. Rolling: old dates drop out, so the folds are comparable and a relation that changes shows. Expanding: more data each fold.

## Refit or update

NEON: facts:

| | `fit_mode="update"` | `fit_mode="fit_reml"` |
|---|---|---|
| What a fold is | `update()` of the fold before with the new dates, `last=` those kept | `fit_reml()` on its rows |
| Knots and range | the first fold's, throughout | each fold's own |
| Base levels | the most common in the first fold's training rows | the same |
| Models | what [`update()` takes](update-with-new-rows.md#what-update-cannot-do): Gaussian, no `re()`, no shape rules | any |
| 50 folds of 750,000 rows (750 dates), one core | 21 s | 149 s |

NEON: facts: times from `docs/scripts/walk_forward_time.py`.

NEON: facts: with the first fold's knots written out, the two agree to a millionth of a standard error, unless the model has `discrete=True`: `update()` reads the values themselves and a refit their bins (0.05 of a standard error in one example). A rolling window needs `cluster=` in the model; without it `update()` can only add, so `expanding=True`. With fewer rows a date than the model has columns, as in the example above, updating does not pay.

NEON: facts: where `update()` refuses the model, `cross_validate` says so before the first fold; nothing changes to `"fit_reml"` on its own. A fold whose rows it refuses, such as those with a level the first fold never saw, fails as any fold does: its scores are blank, the log says why, and the next fold starts again with `fit_reml()` (`updated` is False there).

## Use it elsewhere

NEON: facts: `WalkForward` is a plain scikit-learn splitter, for `cross_val_score`, `GridSearchCV` and the like: pass the dates as `groups=`. There is no model to read `horizon=` from there, so give `gap=`.

## What it does not tell you

NEON: facts: an honest measure of past forecasts, not a proof that the best-scoring model is the right one (for cross-validation with a gap on both sides that is an open question: Zheng, arXiv 1910.08904, shows that the argument given for it by Racine, *Journal of Econometrics* 99, 2000, does not hold). Trying many models on the same dates and keeping the best makes its score too good; keep the last dates out of every comparison.
