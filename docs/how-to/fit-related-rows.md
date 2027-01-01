# Fit models when rows are grouped or related

When rows come in groups — hourly readings of a day, visits of a patient, trees of a plot, share prices on a date — they share noise. Left to itself, `fit_reml` takes that shared noise for real shape, so curves come out too wiggly and their confidence bands (the shaded range showing how far a curve could move on another sample) come out too narrow. Pass `cluster=` with the grouping column's name when creating `SuperGLM` or `SuperLSS` to put both right.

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

**Equal clusters** is how many groups that all told as much about that curve would do the same work. The 120 days above count as 89 for `temperature`, because a day near the ends of the temperature range tells more than one in the middle; a few very large groups count as few, whatever the number of labels in the column. A prediction is counted the same way, by how much each group moves it. Tests, intervals and bands rest on that number less one, using Student's t or an F distribution instead of the normal and chi-square distributions.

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

On this dataset, the signal has no real effect and its p-value is 0.60. With rows taken as independent it is 1e-11, and with `cluster="date"` alone it is 2e-10.

Across 200 such datasets whose signal has no effect (750 dates of 30 shares, `docs/scripts/related_rows_study.py signals`), the curve is called real at the 5% level at these rates:

| | Called real |
|---|---:|
| Rows taken as independent | 98% |
| `cluster="date"` | 99% |
| `cluster="date", horizon=21` | 4% |

`horizon` counts distinct labels in sorted order, so it counts the dates that are in the data: 21 trading days stay 21 when weekends are missing. Count a calendar span (the next 7 days) in rows of the calendar only if every day is there. Labels must sort in time as dates or numbers. Text works only as ISO dates (`2024-01-31`); other text is refused.

Such a model is often refitted every day; to update a Gaussian fit from the new rows alone, see [Refit a model each night from the new rows alone](update-with-new-rows.md).

### Where `horizon=` is not enough

Setting `horizon=21` accounts for the 21-day overlap in the returns, not for everything else that can linger across dates. Two things still trip it up: a relation that lasts longer than the overlap, and a column that moves with the price itself. The table below tests a straight line on 600 simulated six-year markets of 21-day returns where the signal pays nothing in the long run (`docs/scripts/related_rows_study.py limits`), showing how often it is called real at the 5% level:

| | `horizon=21` | With the cure |
|---|---:|---:|
| Nothing special | 5.0% | |
| Volatility doubles or halves every half year | 4.0% | not needed |
| What the signal pays changes every half year, a little | 6.8% | 2.7% with `horizon=126` |
| The same, a lot | 14.7% | 4.7% with `horizon=126` |
| A column that follows the price, one series | 18.8% | 5.2% with `horizon=126` |
| The same, 20 shares together | 14.2% | 7.3% ranked within each date |
| The same, 100 shares together | 25.0% | 5.0% ranked within each date |

When a signal works for half a year and then stops, the relation lasts longer than the 21-day overlap. Give `horizon=` the longest spell the relation can last (here 126 trading days), or name the spell itself in `cluster=`. With only a few spells in six years the confidence bands come out wide, which is honest: only a few have been seen. A spell that changes only the size of the noise does no harm, because each run brings its own.

A column that contains the price — a dividend yield, or price to book — breaks the fit in a different way. When the price falls the yield rises, so today's shock sits inside tomorrow's column. The estimate itself is then pulled in one direction, by more the slower the column moves (Stambaugh, *Journal of Financial Economics* 54, 1999), and no standard error repairs an estimate. Adding more shares makes this worse: the confidence band narrows while the error in the estimate stays. Ranking the column within each date removes it, because a rank compares shares with each other rather than with their own past. For a single series there are no other shares to rank against: a longer `horizon` widens the confidence band enough to be honest, and years held out are the test that counts.

## Model the spread too: `cluster=` in `SuperLSS`

`SuperLSS` takes `cluster=` and `horizon=` with the same meaning as `SuperGLM`. Both adjust the
smoothing of every parameter's curves, their standard errors, confidence bands and p-values, and
every interval read from the parameters together, such as a quantile.

For a spread curve, set `horizon=` to how long spells of high or low volatility last, not only to
how many dates one response covers. In the mean model above, a spell that changes only the size of
the noise does no harm. For a spread parameter, a spell of rough days is signal rather than noise,
so a spread curve can fit that spell to whichever column happened to be high at the time. Across
150 simulated datasets each with rough spells of half-life 23 dates (half of a spell remains after
23 dates), a spread curve with no real effect was called real at the 5% level at these rates:

| Responses | `cluster="date"` | `horizon=` as long as one response | `horizon=21` | `horizon=30` | `horizon=60` |
|---|---:|---:|---:|---:|---:|
| Daily (two curves) | 74%, 45% | | 6.0%, 3.3% | | |
| Over the next 10 dates (two curves) | | 11.3%, 8.0% | | 6.0%, 4.7% | 3.3% |

The example below simulates 750 dates of 10 shares with daily returns whose volatility comes in
spells, alongside a column (`mood`) with one value per date that predicts neither the mean nor the
spread:

```python
rng = np.random.default_rng(12)
dates, shares = 750, 10
mood, rough = rng.normal(size=(2, dates))
for t in range(1, dates):  # both move slowly: half of a rough spell is left after 23 dates
    mood[t] = 0.97 * mood[t - 1] + 0.24 * mood[t]
    rough[t] = 0.97 * rough[t - 1] + 0.24 * rough[t]
shocks = 0.5 * rng.normal(size=(dates, 1)) + 0.9 * rng.normal(size=(dates, shares))
daily_returns = pd.DataFrame(
    {
        "date": np.repeat(pd.bdate_range("2024-01-01", periods=dates), shares),
        "mood": np.repeat(mood, shares),
        "today": (np.exp(0.4 * rough)[:, None] * shocks).ravel(),
    }
)
risk = sg.SuperLSS(
    sg.GaussianLS(), location=[sg.s("mood")], scale=[sg.s("mood")], cluster="date", horizon=60
)
risk.fit_reml(daily_returns, daily_returns["today"])
```

With `horizon=60`, the p-value of `mood` in the spread (`risk.term_test("scale", "mood").p_value`)
is 0.37. It is 0.25 with `horizon=21`, 0.0001 with `cluster="date"` alone, and 1e-30 with rows
taken as independent. Both curves rest on 5 or 6 equal clusters and the fit warns about it: three
years hold about six spells that tell as much as separate ones would.

Calling `print(risk.summary())` prints the noise line under each curve of each parameter. The
dictionary `risk.summary()["clusters"]` uses the same keys as `SuperGLM`, with `noise` and
`equal_clusters` grouped by parameter and then by smoothing parameter. When fewer than 10 equal
clusters carry a curve, the warning names both the parameter and the curve.

Across simulated groups of 25 rows sharing noise in both the mean and the spread (200 datasets per
line, 100 for the quantile), `cluster=` cuts curve error against a fit without `cluster=` and
brings 95% bands close to nominal coverage:

| | 40 groups: error, 95% band (without) | 150 groups: error, 95% band (without) |
|---|---|---|
| Gaussian, mean curve of a column with one value per group | 0.74, 92.1% (49%) | 0.74, 95.6% (51%) |
| Gaussian, spread curve of the same column | 0.60, 93.0% (49%) | 0.66, 96.0% (47%) |
| 5% quantile, its 95% interval | 0.73, 90.9% (51%) | 0.76, 94.4% (53%) |
| Student-t, mean and spread | 0.73 and 0.58, 94.2% and 95.4% (52%, 51%) | 0.78 and 0.63, 95.2% and 96.6% (56%, 51%) |

Plan for at least 80 dates for a spread curve, and 150 where you can: across 200 simulated
datasets each, a curve with no real effect on a column with one value per date is called real at
the 5% level at 7.0% in the mean and 12.5% in the spread with 40 dates, 6.0% and 8.5% with 80
dates, 4.5% and 7.0% with 150 dates, and 5.5% and 6.0% with 300 dates (against 92% to 97% without
`cluster=`).

- **It works in every family, on truncated and censored rows, and with terms on a Tweedie's
  power.** This covers zero-inflated and hurdle counts and amounts (including `tied=True` and
  `parametrisation="base"`), mixtures, GB2 and log-logistic families, and `truncation=` or
  `censored=` wherever a family supports them. Across 28 kinds of rows (50 simulated datasets each,
  40 groups of 25 rows), 95% confidence bands for a curve of a column with one value per group held
  the truth in 95.9% on average (90.8% to 99.3%), against 59.9% without `cluster=`, and 93.6% for a
  column changing by row (87.7% without). A 5% test called a flat curve real in 5.5% of 1,320 tests
  for a group-level column (80.5% without) and 3.9% for a row-level column (5.2% without). Plan for
  at least 40 groups where you can: with a dozen uneven groups, doubly bounded log-normal rows or
  tied zero-inflated fits can occasionally produce overly wide errors, and a tail parameter (such
  as `GB2LSS`) can diverge when one group leaves.
- **Unrelated rows lose almost nothing.** Across 200 simulated datasets each for Gaussian, gamma
  and negative binomial fits (40 or 150 groups), every curve's error is 1.00 to 1.01 times that of
  a fit without `cluster=`. Giving each row its own label (`cluster="row_id"`) is also a way to
  fit a family that only approximates the data: standard errors then follow what the rows show
  rather than what the family assumes.
- **`select=True` works in every parameter.** Both smoothing parameters of a double-penalised
  curve adjust to the noise measured from the groups.
- **Size, precision, shape, skew, tail, power, degrees-of-freedom and zero-part curves are never
  smoothed less than in `fit_reml`.** Their likelihood flattens towards a boundary, so this lower
  limit keeps curves from diverging there; a curve that shared group noise hides from `fit_reml`
  stays flat.
- **Refitting finishes with one full solve at the chosen smoothing.** On 60,000 rows
  (`discrete=True`), a fit takes about twice as long as one without `cluster=` with 300 groups,
  and about 2.5 times as long with 3,000 groups.
- **`fit()` with smoothing you give adjusts inference only.** Curves keep the smoothing you
  supply, while standard errors, confidence bands and p-values use the groups.
- **Parameters at a boundary show no standard error.** Where a parameter has no finite estimate on
  a level (for example, a level with no more zeros than its base counts explain), scores and
  curvature vanish together; both `cluster=` and `sandwich_covariance()` withhold that standard
  error rather than reporting a spuriously small one.
- **Two families warn that standard errors can be too small.** `ZIT` (every form) can explain its
  zeros in two ways, and a `TweedieLSS` with `truncation=` can trade unobserved zeros against its
  power, so their likelihood can have more than one maximum. Leaving out one group can shift the
  fit to another maximum, which the standard errors do not allow for. Across 48 simulated datasets
  of 40 groups each, the mean of `ZIT` matched leave-one-group-out refits in all 48, while its
  dispersion or power was 2.4 to 7 times too small in 7; a truncated `TweedieLSS` had such an error
  in 16 (and for the mean in 11). Ordinary errors without `cluster=` were smaller still on the same
  datasets (typically half the real error for the mean), so the fit proceeds with a warning naming
  the affected parameters. To check your data, refit without a large group and compare the
  estimates.

The following are refused before the fit, each with its own message:

- a random effect or factor smooth with any level inside one group (or, with `horizon=`, inside
  one stretch of twice the horizon), including `sg.re("dealer")` with `cluster="dealer"`,
- shape rules (held during the fit or applied after it) and estimated change points,
- more coefficients across all parameters than fit in `max_memory` as one dense matrix,
- a `Splice` with any piece made with `cluster=` (fit the piece alone as a `SuperLSS` instead).

A factor smooth with one curve per level (`basis="fs"`) keeps its fitted curves and standard
errors under `cluster=`, without a p-value.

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

The fit warns when fewer than 10 equal clusters carry a curve, whatever the number of labels: with so few, the curve can swing wildly between groups. Believe its band more than its shape. In 6,000 simulated data sets of 6 to 60 groups, the curve of a column with one value per group missed the truth by more than the noise itself in 31% of fits at 3 equal clusters or fewer, 1% to 10% at 3 to 10, and at most 0.4% above; the 95% band held the truth in 95% to 97% throughout.

A coefficient that rests on one group alone (a site's own level, or a treatment given at one site) shows no standard error, because nothing in the data says how much another group would differ; any prediction or difference that uses it shows no standard error or interval either, though the fitted value stays.

A level of `re()` whose rows all lie in one group — a patient seen at only one clinic, beside patients seen at several — still keeps a standard error, worked out from what the other patients show about how much patients differ and how much noise rows of one clinic share. Two patients at the same clinic can still be compared because their clinic's noise cancels, though adding `re("clinic")` estimates that difference better. When no level spans several groups (as in `re("clinic")` with `cluster="clinic"`), the levels absorb their groups' noise and keep the model's own error. For a factor smooth, the error allows for a shift its group shares, not for a slope of the group's own.

A level of a factor or `re()` seen in only two or three groups — even groups of very different sizes — keeps a wide interval with one or two degrees of freedom, while the other levels of the same term keep theirs. In the same way, `mean_interval` bases each row's interval on the groups behind that row — those at its factor and `re()` levels and, far from the average on a curve or numeric column that only a few groups move, those few — so the interval widens wherever few groups carry the prediction.

Where only two or three groups tell two columns apart — two treatments that nearly always go together — a prediction for one without the other can hold less often than its interval says; those columns' own rows in the summary show it through their wide intervals.

## Other fitting methods and model options

- **`fit()` with smoothing you give:** the curves stay as they are; standard errors, confidence bands and p-values use the groups.
- **`fit_ncv()`:** holds out whole groups unless you say otherwise; its standard errors, confidence bands and p-values use the groups too. With `horizon=`, pass `cv=` or `neighbours=` with the gap you want (see [Choose smoothing by held-out prediction](choose-smoothing-by-holdout.md)).
- **`model.sandwich_covariance(cluster=...)`:** computes sandwich standard errors (error estimates from the observed spread between groups) on a finished fit, correcting the errors while leaving its smoothing alone.
- **Model options:** `discrete=True`, weights, offsets and every family of `SuperGLM` work with `cluster=`.
- **`cross_validate`:** leaves the splitting to you. Hold whole groups out (`groups=` with a group splitter), and with `horizon=` leave a gap of `horizon - 1` labels between the rows a fold is fitted on and those it is scored on. For dates, `cv=sg.WalkForward(test=21, train=750)` handles both: it reads the `cluster=` column, keeps every date whole and leaves `horizon - 1` dates out between training and test (see [Test a forecast over time](test-a-forecast-over-time.md)).

## What is not available yet

Each of the following is refused before the fit, with a message that says so:

- [shape rules](constrain-a-smooth.md) — whether held during the fit or applied after it — and places the fit finds (`change_point()` and the like);
- a selection penalty and `fit_path()`;
- a factor smooth with `basis="sz"` that has a level inside one group, or with `horizon=` inside one stretch of twice the horizon.

## How it works

During `fit_reml`, REML's step for each smoothing parameter (the Fellner–Schall step; Wood and Fasiolo, *Biometrics* 73, 2017) is multiplied by a noise factor: the noise the groups show in that curve divided by the noise independent rows would give. The factor allows for the part of each group's noise the fit has already absorbed, and counts REML's own assumption as one more group so few groups move it little. When a random effect has levels seen in only one group alongside levels seen in several, the single-group levels count together for less the more the other levels show — at most one level when few others are seen, and next to nothing when many are — because each mixes its own effect with its group's noise. With unrelated rows, the factor is close to one and the answer is close to ordinary REML; with a gamma, inverse Gaussian or Tweedie family, however, the noise comes from what the rows show rather than what the family implies, so rows with heavier tails than the family allows give smoother curves than `fit_reml` alone.

Standard errors come from leaving each group out in turn (the cluster jackknife, CV3; MacKinnon, Nielsen and Webb, *Journal of Applied Econometrics* 38, 2023), keeping the curves' smoothing, plus an allowance because the smoothing is itself estimated (Morris, *JASA* 78, 1983; Kass and Steffey, *JASA* 84, 1989). Without curves, the errors match R's `sandwich` package, `vcovCL(type = "HC3", cadjust = FALSE)`, to nine digits.

With `horizon=h`, the noise is summed over runs of `2h` labels, starting up to a seventh of a run apart, and each such run is left out in turn for the standard errors.

Time: whole fits on 16 cores take 1.5 to 2.0 times a fit without `cluster=` (17,518 rows in 53 weeks take 0.11 s, and 300,000 rows in 60,000 groups take 1.4 s), 2.8 times beside a random effect with 1,000 levels, and 2.6 times with `horizon=21` on 375,000 rows. Thousands of random-effect levels cost more: 100,000 visits by 2,500 patients to 200 clinics take 2.4 s against 0.4 s.
