# Fit models when rows are grouped or related

When rows come in groups — hourly readings of a day, visits of a patient, trees of a plot, share prices on a date — they share noise. Left to itself, `fit_reml` takes that shared noise for real shape, so curves come out too wiggly and their confidence bands (the shaded range showing how far a curve could move on another sample) come out too narrow. Pass `cluster=` with the grouping column's name when creating `SuperGLM` to put both right.

```{figure} ../images/related-rows/demand_by_temperature.png
:name: fig-related-rows-demand-by-temperature
:alt: Two panels comparing French electricity demand in 2017 against the day's average temperature, with daily averages shown as grey dots. Left: rows taken as independent give a wiggly red curve with a narrow shaded confidence band. Right: cluster="week" gives a smooth blue curve with a wider shaded confidence band.

French electricity demand against the day's average temperature across every half hour of 2017 (17,518 rows in 53 weeks). Grey dots are daily averages with the other terms taken off. Left: rows taken as independent. Right: `cluster="week"`.
```

This happens because REML (the criterion `fit_reml` uses to choose the smoothing) weighs each curve against noise it takes to be fresh in every row. The 48 half hours of a day share one average temperature, and whatever else happened that week (a strike, a holiday, wind) moved all of them together. The fit counts one surprise 336 times, reads it as shape, and draws wiggles with a narrow band round them. More rows of the same groups do not help; more groups do.

Both panels fit the same data and terms; the only change on the right is `cluster="week"`. Degrees of freedom measure how wiggly a curve is, from a straight line upwards.

| | Rows taken as independent | `cluster="week"` |
|---|---:|---:|
| Degrees of freedom of the temperature curve | 26.6 | 6.0 |
| Median width of its 95% band | 0.60 GW | 2.77 GW |
| Error on 2018 (root mean square) | 4.11 GW | 4.06 GW |

The noise on the temperature curve is 52 times what independent rows would give, and the 53 weeks carry only as much information about it as 42 equally informative weeks. The error on 2018 changes little because it is mostly a shift of the whole level from one year to the next, which no smoothing repairs.

The script `docs/scripts/related_rows_figure.py` makes the figure and prints these numbers. The data combine French electricity demand from RTE and daily temperatures from Weathernews France, both from [odre.opendatasoft.com](https://odre.opendatasoft.com) under Licence Ouverte 2.0 (Etalab). Half hours without a reading are dropped, and each half hour is given its day's temperature. The files are downloaded and never redistributed.

## Name the group column with `cluster=`

Pass the grouping column's name as `cluster=` when creating `SuperGLM`, then call `fit_reml` as usual:

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(3)
days, readings = 120, 24
day = np.repeat(np.arange(days), readings)
df = pd.DataFrame(
    {
        "day": day,
        "hour": np.tile(np.arange(readings), days),
        "temperature": rng.uniform(0, 30, days)[day],
    }
)
shared = rng.normal(0, 1, days)[day]  # what the 24 readings of a day have in common
df["demand"] = (
    50
    + 0.02 * (df["temperature"] - 18) ** 2
    + 3 * np.sin(2 * np.pi * df["hour"] / 24)
    + shared
    + rng.normal(0, 1, len(df))
)

terms = [sg.s("temperature"), sg.s("hour", k=12, period=24)]
model = sg.SuperGLM(family="gaussian", terms=terms, cluster="day")
model.fit_reml(df, df["demand"])
```

Naming `cluster="day"` changes the smoothing, the standard errors, the confidence bands and the p-values. The terms, `predict` (which never needs the grouping column), and the rest of how the model is written stay unchanged.

The grouping column can hold numbers, dates or text. A row with a blank label is refused, because the fit cannot tell whether it is related to anything else; give any ungrouped row a label of its own.

## Read the summary and compare models

Calling `print(model.summary())` prints a line under each curve giving its noise factor against independent rows and how many equal clusters carry that curve (for example, `noise factor 10.8x, 89 equal clusters`).

For the fit above, `temperature` has 5.0 degrees of freedom (against 9.3 without `cluster=`) and prints `noise factor 10.8x, 89 equal clusters`. By contrast, `hour` prints `noise factor 0.5x`. A day's shared shift moves all its hours alike, so it cancels when hours are compared with each other: that curve is better known than independent rows would say, with a standard error of 0.05 to 0.07 along the curve against 0.07 to 0.08 without `cluster=`.

**Equal clusters** is how many groups that all told as much about that curve would do the same work. The 120 days above count as 89 for `temperature`, because a day near the ends of the temperature range tells more than one in the middle; a few very large groups count as few, whatever the number of labels in the column. Tests, intervals and bands rest on that number less one, using Student's t or an F distribution instead of the normal and chi-square distributions.

The same figures live in a dictionary under `model.summary()["clusters"]`, with keys `column`, `labels`, `horizon`, `noise` and `equal_clusters` by curve. A term that the groups cannot judge — because each of its levels sits inside one group — reads noise 1.0 and 0 equal clusters there, and has no noise line in the printed summary.

The log-likelihood, AIC and BIC still take rows as independent. Do not choose between models with them here: score candidate models on groups the fit has not seen, using `cross_validate` with `cv=GroupKFold(...)` and `groups=` (see [Validation and model comparison](compare-models-on-holdout.md)).

## Overlapping responses over time (`horizon=`)

When each response covers several dates — the return of a share over the next 21 trading days, or the total rain of the next 7 days — the responses on neighbouring dates share most of their days. Passing `cluster="date"` alone does not see that overlap. Add `horizon=21` to state how many consecutive labels each response covers:

```python
dates, shares, ahead = 500, 20, 21
signal = rng.normal(size=(dates, shares))
for t in range(1, dates):
    signal[t] = 0.98 * signal[t - 1] + 0.2 * signal[t]  # it moves slowly and predicts nothing
daily = rng.normal(0, 0.01, (dates + ahead, shares)) + rng.normal(0, 0.006, (dates + ahead, 1))
total = np.vstack([np.zeros(shares), daily.cumsum(axis=0)])
returns = pd.DataFrame(
    {
        "date": np.repeat(pd.bdate_range("2024-01-01", periods=dates), shares),
        "signal": signal.ravel(),
        "ahead": (total[ahead:] - total[:-ahead])[:dates].ravel(),  # the next 21 days' return
    }
)
signals = sg.SuperGLM(family="gaussian", terms=[sg.s("signal")], cluster="date", horizon=21)
signals.fit_reml(returns, returns["ahead"])
```

On this dataset, the signal has no real effect and its p-value is 0.58. With rows taken as independent it is 1e-11, and with `cluster="date"` alone it is 2e-10.

Across 200 such datasets whose signal has no effect (750 dates of 30 shares, `docs/scripts/related_rows_study.py signals`), the curve is called real at the 5% level at these rates:

| | Called real |
|---|---:|
| Rows taken as independent | 98% |
| `cluster="date"` | 99% |
| `cluster="date", horizon=21` | 5.0% |

`horizon` counts distinct labels in sorted order, so it counts the dates that are in the data: 21 trading days stay 21 when weekends are missing. Count a calendar span (the next 7 days) in rows of the calendar only if every day is there. Labels must sort in time as dates or numbers. Text works only as ISO dates (`2024-01-31`); other text is refused.

## When to use `cluster=`, a random effect (`re()`), or both

`re("day")` adds a random effect — a term giving every day a level of its own, pulled towards the overall average — and assumes that this level is all the rows of a day share. Passing `cluster="day"` assumes nothing about how the rows are related, estimates no levels, and costs less.

The table below summarises 200 simulated datasets of each kind (60 groups of 25 rows, `docs/scripts/related_rows_study.py ways`), each with one curve of a column having one value per group ("group column") and one curve of a column that changes from row to row ("row column"). Error is the distance from the true curve, and band is how often the 95% confidence band holds the truth.

| What a group's rows share | | Neither | `re()` | `cluster=` | Both |
|---|---|---|---|---|---|
| Nothing | group column: error, band | 0.057, 97% | 0.057, 97% | 0.058, 97% | 0.058, 97% |
| | row column | 0.065, 97% | 0.065, 97% | 0.065, 97% | 0.065, 97% |
| One shift | group column | 0.335, 41% | 0.189, 80% | 0.190, 93% | 0.190, 93% |
| | row column | 0.064, 96% | 0.051, 97% | 0.067, 97% | 0.051, 97% |
| A drift inside the group | group column | 0.285, 46% | 0.165, 86% | 0.166, 94% | 0.167, 94% |
| | row column | 0.065, 96% | 0.055, 96% | 0.066, 97% | 0.055, 97% |

Name the grouping column in `cluster=` whenever rows may be related; it costs nothing in accuracy when they are not.

Adding `re()` on the same column is a second choice, about the model rather than the errors. Add it only when groups differ by a steady amount that has nothing to do with the other columns: curves of columns that change inside a group then get sharper (0.067 to 0.051), and `cluster=` keeps the confidence bands honest.

Leave `re()` out when a column you care about changes mostly from group to group, because the group levels then compete with its curve. On the French demand data, where temperature moves from week to week, `re("week")` takes half of the temperature effect (the curve spans 19 GW instead of 40) and misses 2018 by 7.85 GW instead of 4.06; with `cluster="week"` beside it, by 7.67 GW. Using `cluster="week"` alone keeps the whole effect.

In the simulation above, `re()` alone gives a curve for a group column that is as accurate, but its confidence band is too narrow (80% and 86%) because it does not allow for the smoothing being estimated from few groups.

```python
both = sg.SuperGLM(family="gaussian", terms=[*terms, sg.re("day")], cluster="day")
both.fit_reml(df, df["demand"])
```

## Which column to choose, and how many groups you need

Name the widest group whose rows can share noise: the week rather than the day if a strike lasts a week. Labels must be unrelated to each other, unless `horizon=` says how far the relation reaches.

The fit warns when there are fewer than 20 labels, or when a curve is carried by fewer than 10 equal clusters. Believe the fitted shape less than the confidence band says.

A coefficient that rests on one group alone (a site's own level, or a treatment given at one site) shows no standard error, because nothing in the data says how much another group would differ; any prediction or difference that uses it shows no standard error or interval either, though the fitted value stays. A level of `re()` whose rows all lie in one group keeps the model's own error.

A level seen in only two or three groups — even groups of very different sizes — keeps a wide interval with one or two degrees of freedom, while the other levels of the same factor keep theirs. In the same way, `mean_interval` bases each row's interval on the groups behind that row — those at its factor levels and, far from the average on a numeric column that only a few groups move, those few — so the interval widens wherever few groups carry the prediction.

## Other fitting methods and model options

- **`fit()` with smoothing you give:** the curves stay as they are; standard errors, confidence bands and p-values use the groups.
- **`fit_ncv()`:** holds out whole groups unless you say otherwise; its standard errors, confidence bands and p-values use the groups too. With `horizon=`, pass `cv=` or `neighbours=` with the gap you want (see [Choose smoothing by held-out prediction](choose-smoothing-by-holdout.md)).
- **`model.sandwich_covariance(cluster=...)`:** computes sandwich standard errors (error estimates from the observed spread between groups) on a finished fit, correcting the errors while leaving its smoothing alone.
- **Model options:** `discrete=True`, weights, offsets and every family of `SuperGLM` work with `cluster=`.
- **`cross_validate`:** leaves the splitting to you. Hold whole groups out (`groups=` with a group splitter), and with `horizon=` leave a gap of that many labels between the rows a fold is fitted on and those it is scored on.

## What is not available yet

Each of the following is refused before the fit, with a message that says so:

- [shape rules](constrain-a-smooth.md) — whether held during the fit or applied after it — and places the fit finds (`change_point()` and the like);
- a selection penalty and `fit_path()`;
- `SuperLSS`;
- a factor smooth with `basis="sz"` that has a level inside one group.

## How it works

During `fit_reml`, REML's step for each smoothing parameter (the Fellner–Schall step; Wood and Fasiolo, *Biometrics* 73, 2017) is multiplied by a noise factor: the noise the groups show in that curve divided by the noise independent rows would give. The factor allows for the part of each group's noise the fit has already absorbed, and counts REML's own assumption as one more group so few groups move it little. With unrelated rows, the factor is close to one and the answer is close to ordinary REML.

Standard errors come from leaving each group out in turn (the cluster jackknife, CV3; MacKinnon, Nielsen and Webb, *Journal of Applied Econometrics* 38, 2023), keeping the curves' smoothing, plus an allowance because the smoothing is itself estimated (Morris, *JASA* 78, 1983; Kass and Steffey, *JASA* 84, 1989). Without curves, the errors match R's `sandwich` package, `vcovCL(type = "HC3", cadjust = FALSE)`, to nine digits.

With `horizon=h`, the noise is summed over runs of `2h` labels, and each such run is left out in turn for the standard errors.

Time: 1.5 to 2.0 times a fit without `cluster=` (from 17,518 rows in 53 weeks, 0.13 s, to 300,000 rows in 60,000 groups, 1.3 s, on 16 cores), and 2.3 times beside a random effect with a thousand levels.
