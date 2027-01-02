# Report on a model

`report()` checks how far a fitted `SuperGLM` or `SuperLSS` misses on rows it was not fitted on — over all rows and group by group — without refitting anything. Pass the rows `X` and outcomes `y`, `clusters=` naming which rows belong together (or `False` if none do), optional `average_limit=` and `chance_limit=` for how large a miss matters, and optional `against=` for the model in use now.

You get a `Report` with page-one `report.findings`, per-group `report.groups`, `report.held`, `report.not_checked` and `report.notes`. In a notebook, `report` on its own line shows page one; `report.save("model-report.html")` writes one offline HTML file that prints to PDF, and `report.to_json()` returns every table number, note and text section as JSON (numbers drawn only inside a picture are not in it). In the [model editor](../tutorials/edit-a-model-in-the-browser.md#export), **Export > Model report (.html)** saves the same file.

![Page one of a report on simulated bike rides](../images/report/page_one.png)

*Simulated hourly bike rides. The model expects too little spread: see the two lines over the limit.*

## Run it

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(7)
n = 6_000
X = pd.DataFrame(
    {
        "hour": (np.arange(n) % 24).astype(float),
        "day": np.where(np.arange(n) // 24 % 7 < 5, "working day", "day off"),
        "temperature": rng.normal(16.0, 8.0, n).round(1),
        "weather": rng.choice(["clear", "mist", "rain"], n, p=[0.65, 0.26, 0.09]),
        "date": np.arange(n) // 24,
    }
)
working = X["day"] == "working day"
commute = np.exp(-((X["hour"] - 8) ** 2) / 4) + np.exp(-((X["hour"] - 17) ** 2) / 6)
leisure = np.exp(-((X["hour"] - 14) ** 2) / 20)
log_mean = 3.6 + np.where(working, 1.6 * commute + 0.9 * leisure, 2.0 * leisure)
log_mean += 0.03 * (X["temperature"] - 16) - 0.5 * (X["weather"] == "rain")
rides = rng.negative_binomial(8, 8 / (8 + np.exp(log_mean)))

held_out = X["date"] % 3 == 0
fitted_on, X_test, y_test = X[~held_out], X[held_out], rides[held_out]

hour, day = sg.s("hour", k=14, period=24), sg.cat("day")
terms = [hour, day, sg.interaction(hour, day), sg.s("temperature"), sg.cat("weather")]
model = sg.SuperGLM(family="poisson", terms=terms).fit_reml(fitted_on, rides[~held_out])
current = sg.SuperGLM(family="poisson", terms=[hour, day]).fit_reml(fitted_on, rides[~held_out])

report = model.report(
    X_test, y_test, against=current, clusters="date", average_limit=0.05, chance_limit=0.02
)
report.findings
```

## Read page one

Each line shows the group furthest past zero by its 95% range, or says none is clearly off. The groups are all rows together, each input's levels (or up to ten bins of a numeric or date input), and up to ten bins of the prediction.

| Check | What is compared |
|---|---|
| Averages | the average outcome against the average prediction, over all rows and by input |
| By prediction | the same, among rows predicted alike |
| Spread | how many rows in 100 fell in the middle half of their predicted range (50 expected) |
| Surprises | how many rows in 100 fell in the outer 1% of their predicted range (1 expected) |
| Zeros | how many outcomes in 100 were 0, against how many the model expects; shown when 1 in 100 or more are (or are expected to be) 0, except on yes/no outcomes |

For discrete outcomes (such as counts), each row's place within its own probability step is drawn at random using `seed=`. A yes/no outcome has no spread or surprises beyond its average.

- **A filled dot** means a group's 95% range excludes zero. Within each check (with Averages and By prediction sharing one), the ranges split one 5-in-100 false-dot rate across the groups checked, so picking the worst group is fair once `clusters=` says which rows belong together. The ranges come from how your rows vary, not from the model's own distributional assumptions. Even a right model shows a filled dot now and then: a line above "Every group" says how often at most.
- **A hollow dot** means no group is clearly off. The line then shows how far the 95% ranges reach, so a small table cannot pass just by being small.
- **The size** of an average's miss is a percentage of the prediction. If any outcome or prediction is below 0, all averages are shown in the outcome's own units instead. A group whose predicted average is near 0 is shown in those units too, on a line of its own, while the others keep their percentages. Percentage limits do not apply to either.

## Say how large a miss matters

No limit is built in, because none suits every problem. `average_limit=0.05` accepts a miss of 5% on an average, and `chance_limit=0.02` accepts 2 rows in 100 on spread, surprises and zeros. The answer reads the whole 95% range:

- **over your limit**: some judged group's whole 95% range lies beyond your limit;
- **within your limit**: every judged group has a 95% range and all of them lie inside your limit;
- **could be either**: at least one range crosses the limit or is missing (too few rows or clusters, one dominates, or outcomes or misses do not vary). More rows or clusters narrow the ranges.

Set your limits before you look. Limits chosen after seeing the result prove nothing.

## Say which rows belong together

Hours of one day, or readings from one station, tend to miss together. Pass `clusters=`: a column of `X`, an array of labels, or `False` if no rows belong together. Without it, the report still shows sizes, ranges and filled dots, but treats rows as unrelated so the ranges can be too narrow. It then warns at the top of the page and gives no answer against your limits. "What this report is about" records what you passed.

If all rows belong to one cluster, there is nothing to compare it with: sizes are shown without ranges or answers.

## Compare with the current model

Pass `against=` to compare on the same rows with another fitted model, a `Forecast`, or an array of predicted averages. Page one reports the paired score difference with its `±` 95% range (clustered when `clusters=` is set) and how many predictions move by over 5% (or the median move when predictions are not all positive).

If the current model needs an offset that cannot be worked out from this call (for example, it was fitted with an offset and this model was not), pass the current model's predictions as `against=` instead.

## Parts held by choice

An offset, a [shape rule](constrain-a-smooth.md) or a term edited by hand is often there for a reason the rows cannot show. The report lists each one under "Held by choice" with its size and range, does not judge it against limits, and leaves the groups of its input out of the findings table above. In a `SuperLSS` whose mean is one parameter, a part held on another parameter leaves only spread and surprises out: the averages and zeros of its input are still judged. All rows together and the prediction groups are always judged. An offset is checked by its free slope, whose range treats rows as unrelated.

## Counts over an exposure

A rate can be fitted as counts with an offset, or as counts divided by exposure with the exposure as `sample_weight`. Pass `exposure=` with the first, and both read the same:

```python
open_hours = np.random.default_rng(8).uniform(0.5, 4.0, n)
total = np.random.default_rng(9).poisson(open_hours * np.exp(log_mean)).astype(float)
fit, test = ~held_out.to_numpy(), held_out.to_numpy()
rate_terms = [hour, day, sg.s("temperature"), sg.cat("weather")]

counts = sg.SuperGLM(family="poisson", terms=rate_terms).fit_reml(
    X[fit], total[fit], offset=np.log(open_hours[fit])
)
by_count = counts.report(
    X[test],
    total[test],
    offset=np.log(open_hours[test]),
    exposure=open_hours[test],
    clusters="date",
)

rates = sg.SuperGLM(family="poisson", terms=rate_terms).fit_reml(
    X[fit], total[fit] / open_hours[fit], sample_weight=open_hours[fit]
)
by_rate = rates.report(
    X[test], total[test] / open_hours[test], sample_weight=open_hours[test], clusters="date"
)
```

Averages are then per open hour. An offset alone is never read as exposure: without `exposure=`, the averages are of counts.

## Weights that count rows

In a model with `weight_semantics="frequency"`, a row of weight 3 stands for three equal rows, and the report counts it as three: averages, spread, surprises, zeros and their ranges are those of the rows written out (with spread and surprises reading a random sample once the weights stand for more than 100,000 rows). The three are unrelated unless `clusters=` is given. Frequency weights that are not whole numbers cannot be counted, so any zeros check is listed under "Not checked" instead.

With default prior weights (or case weights), each positive-weight row counts once and averages are weighted by `sample_weight`. Rows of weight 0 are left out of the whole report, and "Checked on" shows how many rows remain out of the total.

## What else is in the file

After page one comes every group of every check (up to the 100 furthest off per check), then the model's plots and tables: [spread and shape](check-a-distributional-fit.md) (whose diagnostic confidence bands hold point by point and treat rows as unrelated), what moves the predictions, each input's fitted effect, the table of terms, the comparison with the current model (when `against=` is given), and the code to fit the model again. `rows=[12, 57]` adds the [explanation](explain-one-prediction.md) of those two rows (by position in `X`).

Individual rows are not listed unless you name them in `rows=`. A group with very few rows can still reveal individual values or identify someone: check the groups before you pass the file on.

## What it cannot say

- Only the groups listed are checked. A miss on a combination such as wet Saturdays can hide inside them.
- The 95% ranges apply to rows drawn like these when `clusters=` matches how rows relate; they do not guarantee performance on shifted data or unseen combinations.
- Rows used to choose the model make it look better than it is, and rows used to fit it do so even more. The report warns when it recognises the full training table in order; for a subset or shuffled copy, pass `held_out=False`.
- Models fitted with truncated or censored rows are read as complete, with a note at the top of the page. Checks that do not apply to a family (such as averages on a model without a finite mean, or all checks on a multiclass model) stand under "Not checked" with the reason.
- It adds evidence for a decision and does not make one.

A `Splice` joins two or three models, so `report()` refuses it: report on `splice.body_`, `splice.tail_` or, in the split method, `splice.exceedance_` instead.
