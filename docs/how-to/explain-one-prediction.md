# Explain one prediction

`explain()` shows why one row gets a higher or lower prediction than another. You pass a starting row — the reference — and `explain()` lists what moves the prediction from there to your row, one input at a time. It works on every `SuperGLM` and `SuperLSS` model.

![Steps from the reference hour to Saturday at 14:00](../images/explain/one_row.png)

*Simulated hourly bike rides. Read down from the reference hour (76 rides): each bar multiplies the running total to reach Saturday at 14:00.*

## Run it

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(7)
n = 4_000
X = pd.DataFrame(
    {
        "hour": rng.integers(0, 24, n).astype(float),
        "day": rng.choice(["working day", "day off"], n, p=[0.68, 0.32]),
        "temperature": rng.normal(16.0, 8.0, n).round(1),
        "weather": rng.choice(["clear", "mist", "rain"], n, p=[0.65, 0.26, 0.09]),
    }
)
working = X["day"] == "working day"
commute = np.exp(-((X["hour"] - 8) ** 2) / 4) + np.exp(-((X["hour"] - 17) ** 2) / 6)
leisure = np.exp(-((X["hour"] - 14) ** 2) / 20)
log_mean = 3.6 + np.where(working, 1.6 * commute + 0.9 * leisure, 2.0 * leisure)
log_mean += 0.03 * (X["temperature"] - 16) - 0.5 * (X["weather"] == "rain")
rides = rng.negative_binomial(8, 8 / (8 + np.exp(log_mean)))

hour, day = sg.s("hour", k=14, period=24), sg.cat("day")
model = sg.SuperGLM(
    family=sg.NegativeBinomial(theta="auto"),
    terms=[hour, day, sg.interaction(hour, day), sg.s("temperature"), sg.cat("weather")],
).fit_reml(X, rides)

saturday = pd.DataFrame(
    {"hour": [14.0], "day": ["day off"], "temperature": [27.0], "weather": ["clear"]}
)
reference = model.reference_row(X)
found = model.explain(saturday, reference=reference)
found.table().round(3)
```

`reference_row(X)` builds a reference row from `X`: the middle value (median) of each numeric or date column and the commonest fitted level of each column read by its levels, ignoring blanks. Each column is chosen on its own, so the row need not look like any real row. It is a starting row, not a category's base level (the level a fit measures the others against). `explain()` has no default reference, because a step means nothing until you know where it starts. To compare two rows directly, pass the starting row as `reference=`.

```python
found.plot(unit="rides", start="Reference hour", end="Saturday 14:00")
```

## Read the steps

- **One input's step** is how far the prediction moves when that input alone changes from its reference value to the row's value.
- **A pair's step** (`hour × day`, striped) is the extra that comes only when both inputs change: the move of both together with the two single moves taken out. It sits straight after the later of its two inputs, so the running total after it holds everything the two do.
- **Largest first.** An input with the same value in both rows, or zero move here, has no bar and is named under the picture.
- **The steps add up.** Inside the model, inputs add together on one scale (the *link scale*) before being converted to the final number. On that scale the steps sum to `predict_link(row) - predict_link(reference)`, and the last step lands on `predict()` (or each parameter's value on a `SuperLSS`).
- **The 95% range** is the uncertainty range of the final predicted average, from `mean_interval()`. Individual bars carry none, because the uncertainties of separate steps do not add up to the uncertainty of the total.
- **"Not settled by the training rows"** marks a step the data behind the fit do not determine, such as a pair of levels that never occur together. It is still drawn even when its move is zero, and the table gives the model's value with `settled` set to `False`. On a many-rows plot, those moves are left out of the middle 90% range.
- **"(held)"** marks a step set or shaped by choice: an offset, a term edited by hand, or a term with a [shape rule](constrain-a-smooth.md) (such as a rising curve or a cap on its effect). A term with a shape rule is still fitted from the training rows within that rule. On a multi-panel `SuperLSS`, the label names the parameter (for example `(held in Mean)`), and the table's `held` column gives the reason.

How a bar moves the number depends on how the model converts its additive scale to the final value (the *link*):

| Link | A bar is | Horizontal axis |
|---|---|---|
| `log` | a factor, such as ×1.42 | the value, spaced so equal bar widths multiply equally |
| `log` with a floor (some `SuperLSS` parameters) | a factor of the part above the floor | the parameter, spaced so equal bar widths multiply above the floor |
| `identity` | an amount added, such as +3.1 | the value |
| `logit` | a factor of the odds | the probability |
| any other | an amount added on the link's scale | that scale, marked with real amounts where defined |

The steps describe what the model does with an input. They do not say what would happen if you changed it in the world.

## Explain many rows

```python
model.explain(X, reference=reference).plot(start="the reference hour")
```

![One strip of rows for each input](../images/explain/many_rows.png)

Each strip shows every row's move for one input or pair. Inputs are ordered widest middle 90% first, with each pair straight after the later of its two inputs. Yellow marks a low value of a numeric or date input and dark purple a high one; levels and pairs are grey. Call `.table(row=3)` on the returned `Explanation` for the fourth row's steps, or `.to_json()` for every row's.

## Explain a `SuperLSS`

Every parameter has its own steps. Each parameter that uses inputs gets its own panel, with inputs kept in one order across panels (ordered by the first parameter). Extra spread beyond Poisson counts (overdispersion) is shown as `1 / theta`, so larger values mean more spread.

```python
spread = sg.SuperLSS(
    sg.NegativeBinomialLS(),
    mean=[hour, day, sg.interaction(hour, day), sg.s("temperature"), sg.cat("weather")],
    theta=[sg.cat("day")],
).fit_reml(X, rides)
both = spread.explain(saturday, reference=spread.reference_row(X))
both.table(parameter="theta").round(3)
```

Where the overall average combines several parameters, no panel ends on it, so the predicted average and its 95% range are written under the picture when available. A `Splice` joins two or three separate models, so `explain()` refuses it: explain `splice.body_`, `splice.tail_` or `splice.exceedance_` instead.

## Offsets

An offset is a known per-row adjustment added on the link scale, held fixed rather than fitted. Without a reference offset the reference takes the row's own, so the offset has no step, as in `term_contributions()`. Pass `reference_offset=` (`reference_offsets=` on a `SuperLSS`) to include its own `Offset` step. On a `SuperLSS`, a declared offset column in `reference` (which `reference_row()` includes) also supplies a reference offset; when that parameter has one offset column and a term uses it too, both share that column's step.

### Fitting a rate

A Poisson rate — here, bike rides per open hour — can be fitted as raw counts with `offset=np.log(open_hours)`, or as counts divided by `open_hours` with `sample_weight=open_hours`. Both give the same input steps. The offset fit adds an `Offset` step (marked held) only when `reference_offset=` is given:

```python
rate_rng = np.random.default_rng(8)
open_hours = rate_rng.uniform(0.5, 4.0, len(X))
total_rides = rate_rng.poisson(open_hours * np.exp(log_mean)).astype(float)
rate_terms = [hour, day, sg.s("temperature"), sg.cat("weather")]

counts = sg.SuperGLM(family="poisson", terms=rate_terms).fit_reml(
    X, total_rides, offset=np.log(open_hours)
)
rates = sg.SuperGLM(family="poisson", terms=rate_terms).fit_reml(
    X, total_rides / open_hours, sample_weight=open_hours
)

counts.explain(saturday, offset=np.log([4.0]), reference=reference).table()  # 4 h, no Offset
rates.explain(saturday, reference=reference).table()  # same steps, per open hour
counts.explain(
    saturday, offset=np.log([4.0]), reference=reference, reference_offset=np.log(2.0)
).table()  # adds Offset (×2.00, held)
```

## `explain()` or `term_contributions()`

`term_contributions()` splits the same link-scale difference by fitted term. With a pair in the model, how much it puts in `hour` and how much in `hour` with `day` depends on which level of `day` is the base level. The steps of `explain()` do not: they come from predictions alone, so refitting the same model with another base level changes none of them. Use `term_contributions(se_fit=True)` when you need uncertainty (standard errors) for each term.
