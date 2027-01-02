# Refit a model each night from the new rows alone

A model refitted every night (or every hour, or every week) spends most of its time reading old rows again. `model.update()` takes only the new rows and gives the model `fit_reml()` would give on all the rows kept.

```text
model.fit_reml(past, past["ahead"])                    # once
model.update(known, known["ahead"], last=240)          # every night after that
```

Measured times from `docs/scripts/nightly_update.py` (750 dates, three curves, `cluster="date"`, `horizon=21`, `discrete=True`, 16 cores):

| | 750,000 rows | 3 million rows |
|---|---:|---:|
| `fit_reml()` on all rows | 3.0 s | 11.8 s |
| The first `update()` | 1.0 s | 3.3 s |
| Every later `update()` | 0.3 s | 0.3 s |

A full refit takes longer the more rows there are; a later `update()` does not. The first `update()` also squeezes the rows the model was fitted on, so it takes longer; that happens once.

Updating does not pay when each label (one distinct value of the `cluster=` column, such as a single date) has fewer rows than the model has columns. On hourly electricity prices, with 24 rows a day and 130 columns, an update took 1.9 times as long as a refit. Call `fit_reml()` each night in that case.

## Fit once, then update each night

The example below uses simulated data for 200 shares across 300 trading dates, with the next 5 days' return as the response. Any table that grows in batches works the same: a network of weather stations, meters, machines, or patients' visits.

Fit the model once on the initial dates, naming the batch column in `cluster=` (see [Fit models when rows are grouped or related](fit-related-rows.md) for `cluster=` and `horizon=`):

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(11)
dates, shares, ahead = pd.bdate_range("2024-01-01", periods=300), 200, 5
df = pd.DataFrame(
    {
        "date": np.repeat(dates, shares),
        "momentum": rng.normal(size=len(dates) * shares),
        "volatility": rng.lognormal(size=len(dates) * shares),
    }
)
market = rng.normal(0, 0.006, (len(dates) + ahead, 1))  # what all shares have in common on a day
own = rng.normal(0, 0.02, (len(dates) + ahead, shares))
total = np.vstack([np.zeros(shares), (market + own).cumsum(axis=0)])
df["ahead"] = (total[ahead:] - total[:-ahead])[: len(dates)].ravel()  # the next 5 days' return
df["ahead"] += 0.004 * np.tanh(df["momentum"])

past = df[df["date"] < "2024-12-02"]  # 240 dates
model = sg.SuperGLM(
    family="gaussian",
    terms=[sg.s("momentum"), sg.s("volatility")],
    cluster="date",
    horizon=5,
)
model.fit_reml(past, past["ahead"])
```

Each night, pass only the rows whose response has just become known. With a 5-day return, tonight's new rows are those from 5 trading days ago. Pass each date once and whole; a date the model already holds is refused, because its rows would otherwise count twice.

```python
known = df[df["date"] == "2024-12-02"]  # one more date whose five days are over
model.update(known, known["ahead"], last=240)
```

### Keep a rolling window or fade older dates

`last=240` keeps a rolling window (the newest 240 dates) and drops older dates for good. It counts labels of the `cluster=` column, so it needs `cluster=`.

To fade older dates instead of dropping them, pass `half_life=`:

```text
model.update(known, known["ahead"], half_life=120)
```

With `half_life=120`, a date 120 dates old counts for half as much as the newest date, and one 240 dates old counts for a quarter. The fade applies to that call only; what the model holds stays unfaded. `last=` and `half_life=` can be used together. Both need labels whose sorted order is time — dates, numbers, or text written as ISO dates such as `2024-12-02`; other text such as `Q1_2024` is refused, whereas adding rows without either needs no order.

### Save between nights and correct a date

A saved model holds what the next update needs, so each night can start from a file and the old rows are no longer needed. The file is 13 MB in both cases of the table above; the data frame it stands for is 24 MB and 96 MB.

```python
import pickle

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

known = df[df["date"] == "2024-12-03"]
model.update(known, known["ahead"], last=240)
```

When an earlier batch is revised, pass `replace=True` to put the corrected rows in place of all the rows held for their dates:

```python
corrected = known.assign(ahead=known["ahead"] + 0.001)
model.update(corrected, corrected["ahead"], replace=True)
```

With `replace=True`, passing rows of weight zero alone withdraws their dates.

Without `cluster=`, `update()` adds rows and never drops any: `last=`, `half_life=` and `replace=` are refused. Row weights and offsets go in as in `fit_reml()`, with `sample_weight=` and `offset=`.

## What stays fixed from the first fit

The knots (the points where a curve's pieces meet; see [Knot strategies](specify-features.md#knot-strategies)), the range and the levels of every term, and which level is the base all stay as the first fit left them. `update()` learns everything else again from the rows kept: smoothing, coefficients, standard errors (how much an estimate could move on another sample), confidence bands, p-values and the noise the dates share.

So matching `fit_reml()` on the kept rows means matching `fit_reml()` with those knots written out. With `discrete=True`, `fit_reml()` puts a curve's values in bins whereas `update()` reads them without binning, so an updated curve can differ from a refit's by that binning.

A value outside the first fit's range is read as `predict()` reads it. If new rows fall outside that range often, refit from the rows with `fit_reml()`.

A new level — a new share sector, or a new site — is refused by name before anything changes; call `fit_reml()` on all the rows you want to keep. Listing expected levels in the term does not help if the first fit saw no row of them. The same holds for a pair of levels the first fit never saw when the model has an interaction of the two factors.

A level whose last rows have left the rolling window predicts as the base level until it comes back, and the model warns when it leaves. A column that does not move over the whole window (such as a rate held all year) tells nothing: its standard error is withheld, and the rest of the model is as without it. When it moves again, it is back.

A refused call leaves the model exactly as it was.

## What works on an updated model

`predict()`, `predict_link()`, `mean_interval()`, `summary()`, `term_inference()`, `plot()`, `relativities()`, saving, `to_python()` and `to_c()` (see [Score a fitted model in C](score-a-model-in-c.md)) work as after `fit_reml()` (see [Inspecting results](read-a-summary-and-plot-effects.md)). The printed summary is the same text.

Methods that are given rows — `metrics(X, y)`, `drop1(X, y)`, `export_rating_tables()` and `offset_check()` — work on the rows they are given.

Methods that read the rows the model was fitted on — `curve_check()` and `design_summary()` — are refused with a message, because the model no longer has those rows. Call `fit_reml()` on the rows you want to keep when you need them.

## What `update()` cannot do

Each of the following is refused with a message before anything changes:

- any family other than `"gaussian"` with the identity link: other families read every row again at each step of the fit, so no sums can stand for old rows;
- a model fitted by `fit()` or `fit_ncv()`: `update()` starts from `fit_reml()`;
- `re()` and factor smooths, [shape rules](constrain-a-smooth.md), places the fit finds (`change_point()`), an interaction on a stretch of a curve or of ordered levels, an interaction of a plain number with blanks, and any interaction whose categorical parent reads blank rows as its levels' average (including under `missing="level"` when the retained rows can no longer support a separate blank level).

A call is also refused when labels have so few rows each that nearly every row would be held and memory would pass `max_memory`, or when the rows kept leave an interaction of two factors without a single pair of levels beside the two base levels. An interaction of two curves or two polynomials is likewise refused when no row kept has a value in both columns.

Everything else works: curves of every kind (including closed curves, and curves with stated jumps and kinks), factors, ordered terms, numbers, polynomials, `ti()`, a curve or a slope by factor, pairs of factors, and blanks as a level or as the average.

## How it works

A Gaussian fit reads the rows of a date only through sums of products of their columns. `update()` replaces each date's rows with a few rows that have the same sums: at most two more than the terms have basis columns (750 dates of three curves become 33,000 rows, whether a date had 1,000 rows or 4,000). The triangular factor of a QR decomposition gives such rows (Wood, Goude and Shaw, *JRSS C* 64, 2015), and one more reflection makes each row carry an intercept and the same weight. Rows made up to share a group's sums give the same mixed model (Limpoco, Faes and Hens, *Statistics in Medicine* 43, 2024).

REML then runs on those rows with its ordinary code. The noise shared inside a date, the overlap under `horizon=` and the leave-one-date-out standard errors each read those few rows per date.

Nothing is ever subtracted. A date that leaves is dropped rather than taken off a total, so rounding does not build up from night to night.

Checked against one `fit_reml()` on the rows kept across several hundred random models with levels, blanks and still columns coming and going, the updated model agrees to a millionth of a standard error, or as close as `fit_reml()` agrees with itself when its rows are put in another order.
