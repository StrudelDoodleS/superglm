# Deployment

The fitted estimator is the deployment artifact.

That matters more here than in a plain linear model because a fitted
`SuperGLM` contains:

- registered feature specs
- learned knot geometry and constraints
- fitted coefficients and intercept
- REML smoothing parameters
- enough state for summaries, plots, and term reconstruction

This is model state, not generic preprocessing.

## Native API Round-Trip

```python
import pickle
from pathlib import Path

import numpy as np
from superglm import Categorical, Numeric, Spline, SuperGLM

model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    discrete=True,
    features={
        "age": Spline(kind="ps", k=12, knot_strategy="quantile_tempered", knot_alpha=0.2),
        "density": Numeric(),
        "region": Categorical(base="most_exposed"),
    },
)

model.fit_reml(train_df, claim_count, offset=np.log(exposure), max_reml_iter=20)

with Path("pricing_model.pkl").open("wb") as f:
    pickle.dump(model, f)

with Path("pricing_model.pkl").open("rb") as f:
    loaded = pickle.load(f)

pred = loaded.predict(score_df, offset=np.log(score_exposure))
age_term = loaded.term_inference("age", with_se=False)

print(age_term.spline.interior_knots)
```

The loaded model can still:

- score new rows with `predict()`
- rebuild term-level curves with `term_inference()`
- produce summaries and relativity views

without refitting. At prediction time, a blank in a column whose term did not
opt in is refused with the column name and count; on opted-in terms, single-row
and batch scoring accept `None`, `NaN`, `pd.NA` and Polars `null` alike (see
[Rate policies with a blank value](rate-blank-values.md)).

A saved Gaussian model fitted with `fit_reml()` also holds what `update()` needs
to refit from new rows alone (see
[Refit a model each night from the new rows alone](update-with-new-rows.md)).
To score single rows without Python in C or C++, export a self-contained C99
header with `to_c()` (see [Score a fitted model in C](score-a-model-in-c.md)).

> **Upgrading from 0.45 or earlier:** models pickled on 0.45 or earlier with a
> high-cardinality `Categorical` or `RandomEffect` (>100 retained levels)
> alongside a non-categorical term and no spline can contain a retired
> `tabmat.SplitMatrix` reference. See [Migration: removal of the `tabmat`
> dependency](../development/migrations/tabmat-removal.md) for how to load and
> re-save them without `tabmat` installed.

## Rating Table Export With Term Offsets

For a fitted `SuperLSS`, see [Export rating tables for a distributional
model](export-distributional-rating-tables.md).

Rating tables work on every link (except `Binomial` on a log link). What each column holds and
how tables combine depends on the link: see [Tables on every link](#tables-on-every-link). This
section and the exact-smooth section below illustrate a log link, where tables hold
multiplicative factors.

For rating-table deployment, offsets are exported as an applied multiplier
when the model was fitted with an offset. This is useful for policy-term
adjustments such as a 36-month policy costing three times a 12-month policy.

```python
import numpy as np
import pandas as pd

from superglm import Categorical, SuperGLM

train_df = pd.DataFrame(
    {
        "region": ["A", "B", "A", "B"] * 40,
        "term_months": [12.0, 12.0, 36.0, 36.0] * 40,
    }
)

y = np.array([0.3, 0.5, 1.1, 1.5] * 40)
w = np.array([1.0, 2.0, 1.0, 2.0] * 40)  # prior weights, the default reading
offset = np.log(train_df["term_months"].to_numpy() / 12.0)

model = SuperGLM(
    family="gamma",
    link="log",
    selection_penalty=0.0,
    features={"region": Categorical(base="first")},
)
model.fit(train_df[["region"]], y, sample_weight=w, offset=offset)

term = train_df["term_months"].to_numpy()
payload = model.rating_table_payload(
    train_df[["region"]],
    y,
    sample_weight=w,
    offset=offset,
    offset_source=term,
    offset_name="Term",
)
offset_table = next(block.table for block in payload.main_effects if block.name == "Term")
print(offset_table)

model.export_rating_tables(
    "rating_tables.xlsx",
    train_df[["region"]],
    y,
    sample_weight=w,
    offset=offset,
    offset_source=term,
    offset_name="Term",
)
```

The source-aware offset table is keyed by the raw deployment value:

```text
Term    Relativity    Weight
12      1.0           ...
36      3.0           ...
```

The fitted model still receives the link-scale offset:

```text
Raw source:        Term = 36
Link-scale offset: log(36 / 12)
Response factor:   3
```

When `offset_source` is supplied, the exporter validates that each raw source
level maps to one offset multiplier. A high-cardinality source is exported as a
single `per_unit` row carrying the derived scale — **`Relativity` *is* the scale,
and the factor is `Term × Relativity`** — rather than being binned, and the
proportionality is verified on every row before the block is written. Read that
equation carefully: taking `Relativity` to be `scale × Term` and then applying
the documented multiply rule computes `scale × Term²`.

A `Numeric` *term* uses a power rule instead: its `per_unit` row gives the
factor `Relativity ^ year`. A number paired with a curve or factor uses a
centred power rule, printed as
`factor = Relativity ^ (year - 2021.000533333), on top of the 'year' row`. Each
block's note in the workbook states which rule applies
(see [The factor of a number is a power](read-a-summary-and-plot-effects.md#the-factor-of-a-number-is-a-power)).

If no `offset_source` is supplied, the `Offset Multiplier` block follows the same
rule, keyed on the multiplier itself because no column was named: exact levels up
to `offset_max_exact_levels`, and a single `per_unit` row above that. Neither is
an approximation. Binning is opt-in — `offset_kind="binned"` writes the
sample-weighted average multiplier per bin into the selected rating-table bin
count, as a summary of the fitted exposure rather than something to rate from.

### Tables on every link

The value-column heading states what each block holds. On every link except a plain log link,
cell `A4` of the workbook states the combining rule in words (`payload.note` in code, with its
short name in `payload.rule`):

| Link | Column heading | Base (`C2`) | Combining rule | `payload.rule` |
| --- | --- | --- | --- | --- |
| log | `Relativity` | base factor | `base × product of the relativities` | `identity` |
| logit | `Odds ratio` | base odds | `odds = base × product of the odds ratios; Prediction = odds / (1 + odds)` | `odds` |
| identity | `Amount` | base amount | `Prediction = base + the amount from each table` | `sum` |
| any other | `Amount` | base amount | `sum = base + the amount from each table; Prediction = inverse(sum)` | `inverse_of_sum` |

For links in the last row, cell `A4` writes the inverse as a spreadsheet formula — for example
`Prediction = NORM.S.DIST(sum, TRUE)` for probit, `Prediction = sum ^ 2` for square root, and
`Prediction = 1 / sum` for inverse — and notes any link-domain restriction or working-mean
clipping interval.

**Binary outcome (logit link).** A model of whether plants survived, given `soil` and `feed`:

```text
base 0.736680
soil  Odds ratio            feed  Odds ratio
clay    1.000000        per_unit    1.111795    factor = Odds ratio ^ feed
loam    2.105121
sand    0.584688
```

For a plant in loam with `feed = 4`, the odds are
`0.736680 × 2.105121 × 1.111795⁴ = 2.36949`, giving a predicted probability of
`2.36949 / (1 + 2.36949) = 0.703219`, matching `model.predict()`.

**Continuous outcome (Gaussian identity link).** Plant height in centimetres on the same data:

```text
base 39.462526
soil     Amount             feed    Amount
clay   0.000000         per_unit  1.801589    amount = Amount * feed
loam  10.279690
sand  -6.863576
```

For the same plant, the predicted height is
`39.462526 + 10.279690 + 1.801589 × 4 = 56.948572` cm, matching `model.predict()`.

What else changes on additive links (where amounts add rather than multiply):

- A `Numeric` row is linear (`amount = Amount * feed`), not a power.
- An exact spline (`continuous_kind="ppform"`) evaluates `amount = a + u*(b + u*(c + u*d))`, with
  no `exp`.
- A `Piecewise` block has two columns (knot and `Amount`), and linear interpolation runs directly
  on `Amount`.
- No effect is `0`, not `1`: the base level, `(any other level)` of a random effect, and blank
  entries in an interaction.
- Offsets add. Without `offset_source`, the block is named `Offset` (not `Offset Multiplier`). A
  declared source must map linearly (`amount = source × Amount` for `per_unit`) or have one
  amount per discrete level.
- `band_max_error` is ignored because amounts carry link-scale units rather than dimensionless
  factor ratios; passing a non-default value emits a warning. Use `band_se` to limit
  `bin_strategy="exact"`, and `n_bins` (with the curve's even-share splitting rule) for other
  strategies.

On a logit link, an undeclared offset is keyed on `Offset Multiplier = EXP(offset)`, and the note
above the block states that formula.

A continuous interaction surface (`grid` block) is read at the nearest tabulated value on each
numeric axis, taking the lower value halfway between two values. This applies on every link;
log-link workbooks omit the note so their layout stays unchanged.

Ordinary `Odds ratio` and `Amount` columns format to six decimal places (`0.000000`). Per-unit
columns and any `Odds ratio` or `Amount` column (or interaction block) containing a non-zero value
below `0.001` switch to eleven significant digits (`0.0000000000E+00`, matching `Base` in `C2`)
so small values do not display as zero. Column widths expand to fit formatted numbers.

On every link except a plain log link, the `Discretization Impact` sheet reports prediction
changes in prediction units (`mean_abs_prediction_change`, `max_abs_prediction_change`) rather
than as percentages.

On a binary logit model, a separated level where every response is 0 produces an odds ratio close
to zero (such as `0.000000001`). That value is where the solver stopped rather than a finite
estimate, and the note above the block names the affected level.

A `Binomial` model on a **log** link cannot be exported as rating tables; refit with
`link="logit"` for an odds-ratio table.

### Exact Smooth Terms: `continuous_kind="ppform"`

Under the default `"exposure_quantile"` (or `"winsorized"`) binning, a column of
whole numbers with at most `n_bins` distinct values gets one rating band per
value and matches the fitted curve at each — on the French motor book at
`n_bins=150`, `DrivAge` exports as 83 bands, `VehAge` as 87, `BonusMalus` as
123 and `VehPower` as 12, each right at every observed value (`0.00%` error).
`VehAge` has 78 observed values and `BonusMalus` has 115; the extra rows split
gaps where no policy appears and the curve varies by more than `band_max_error`
(10% by default). Every other
binned smooth — a column with decimals, or a whole-number column with more
distinct values than `n_bins` — is an approximation by construction: on the same
book, `LogDensity` (1,607 distinct values) exports as 145 bands, with the worst
value **6.42% out** (7 policies; 1,808 policies more than 1% out).
`continuous_kind="ppform"` exports any fitted spline as the piecewise cubic
polynomial it already is: across the five curves of that book it matches
`model.predict` within **4.9e-15**, in 13 rows rather than 145 for `LogDensity`.

The block is a **superset** of the ordinary three-column shape, so a loader that
has not been upgraded still finds it by the same header signature, slices the
same three columns, and scores it as the step function it scores today:

```
DrivAge                     Relativity   Weight     a          b          c          d
[-inf, 18.0)                  3.312618      0.00    1.197739   0          0          0
[18.0, 25.363636363636363)    3.312618   2896.43    1.197739  -0.401915  -1.095004   0.570373
...
[99.0, inf)                   2.783720      8.65    1.023788   0          0          0
```

Rules a loader must implement (and one it must not assume):

1. **Closed curves (`period=`): bring the value inside by whole turns first.**
   When a block's note names a period (such as `bring hour by whole turns of 24
   into the table's range first`), shift `x` by whole multiples of the period
   into the turn covered by the first and last rows before looking up a row.
   After that, the lookup rule below — the last row whose lower end is at most
   `x` — works unchanged.
2. **Bounded rows are evaluated.** Read both bounds out of the interval key —
   they round-trip exactly, which is why no `from`/`to` columns exist — and
   compute `factor = exp(a + u*(b + u*(c + u*d)))` with
   `u = (x - lower) / (upper - lower)`. `u` is normalised onto `[0, 1]`; a raw
   `x - lower` on a covariate ranging to 1e5 loses enough precision in a
   fixed-scale `DECIMAL` column to produce a 3.3× relativity error.
3. **Unbounded rows are read, not evaluated.** The leading and trailing rows are
   constant pieces and their factor is `Relativity`. Do **not** put them through
   the formula: `u` on an infinite width is `inf/inf`, which is `NaN`, and the
   zero higher coefficients do not absorb it because `0 * NaN` is `NaN`. You
   would get `NaN` on exactly the rows at the extremes of the book. The
   branch costs nothing — `-inf` does not cast to `DECIMAL`, so an unbounded key
   has to be recognised before it can be parsed at all. Closed curves
   (`period=`) emit no unbounded rows regardless of `extrapolation=`: the final
   row repeats the first piece one turn on so every row stays bounded.
4. **Read the closing bracket.** Each row is `[lower, upper)`: its upper bound
   belongs to the next row. For an open curve, a block's last row is closed,
   `[lower, upper]`, unless it is an unbounded tail row, because nothing follows
   it. In a binned block — main effect, interaction or banded offset, under
   every `bin_strategy` — the last rating band ends at the largest value in the
   data and includes it: `[81.0, 90.0]`, or `[90.0, 90.0]` when that value has a
   band of its own (holding 90 only). Within the table's range, the lookup rule
   that works for every binned key is the last row whose lower end is at most
   `x`; a loader that treats every key as `[lower, upper)` does not raise an
   error and misses the largest value. In a `ppform` block under
   `extrapolation="error"`, the last row ends at the boundary knot, which the
   model rates; under `extrapolation="clip"`, the trailing unbounded row covers
   the boundary, so every key stays right-open. On a closed curve (`period=`),
   the first row follows the last one turn on, so every key stays right-open
   `[lower, upper)` — including the last row — in both exact and banded tables.
5. **Check for `(missing)` before parsing bounds.** Any numeric term that opted
   in with `missing="level"` or `missing="average"` appends a trailing
   `(missing)` row whose `Weight` is the weight of the blank rows (and in
   `ppform`, `a` is the log factor with `b = c = d = 0`). It has no numeric
   bounds: match `(missing)` first and read `Relativity` directly. Interaction
   blocks whose curve, polynomial, ordered or categorical parent opted in carry
   a `(missing)` row or column too. That entry is `1.0` for a curve, polynomial
   or ordered parent; for a categorical parent it holds either the fitted
   `(missing)` level's interaction values or the averaged-blank values. When an
   averaged categorical blank is paired with a numeric slope and any non-base
   level's slope is clamped to its observed range, no single per-unit factor can
   represent the blank row, so export refuses that interaction by name.
   Pairs with a linear `Numeric` slope carry no `(missing)` row or column for
   that slope; instead the block note states the training average to substitute
   for a blank numeric value when evaluating the slope. See
   [Rate policies with a blank value](rate-blank-values.md):

   ```text
         VehAge  Relativity  Weight
   [19.0, 20.0)    0.658867  2524.0
   [20.0, 20.0]    0.600714  5354.0
      (missing)    0.982691 33757.0
   ```
6. **Handle `(any other level)` on terms that predict unseen levels, and match
   each level by the workbook's type.** A `RandomEffect` table ends with a
   trailing `(any other level)` row, and a `FactorSmooth` grid ends with a
   trailing `(any other level)` column. Match that label by its text (available
   in code as `superglm.export.rating_tables.ANY_OTHER`), just like `(missing)`.
   Any unlisted level — including a level never seen during training — reads
   that entry: `1.0` under the default `centering="native"` (matching
   `predict()` for an unseen level; under `centering="mean"`, a hand-edited
   random effect shifts every row of its table together), with `Weight` equal
   to the weight of unlisted non-blank rows in the exported data.

   A `Categorical` term that predicts unseen levels (`unseen="base"` or a named
   group) ends with the same `(any other level)` row, holding the relativity of
   the base level or that group, with a note above the block naming that level.
   Its interaction blocks carry a matching `(any other level)` row or column.
   Under the default `unseen="error"`, no `(any other level)` entry is emitted.

   Look up every listed level using the type stored in the sheet, because a
   missed lookup silently falls through to `(any other level)`:

   - In a `SuperGLM` workbook, look up by the level's value — numbers stay
     numbers, dates stay dates, and booleans stay booleans (in Python, `100`
     and `100.0` match the same row, while `"100"` does not — the same rule
     `predict()` uses). Whole numbers outside `[-2**53, 2**53]`, which Excel
     rounds as numbers, `pd.cut` interval labels, and timestamps finer than a
     millisecond (such as `23:59:59.999999`) are written as text, so look those
     up as text (`str(value)`); days, whole seconds and whole milliseconds stay
     dates. Text labels such as `#N/A` or values starting with `=`, `+`, `-` or
     `@` stay literal text and never become errors or formulas. Every
     interaction row and column heading keeps the type of the factor's own
     table, and a grouped factor lists its original levels in both.
   - In a `SuperLSS` workbook, `RandomEffect` rows keep their raw values (with
     the same text conversions as `SuperGLM`), so look them up by value as in a
     `SuperGLM` workbook. Categorical levels are stored as text (`str(level)` of
     the level as fitted, so `"100"` for a whole number and `"100.0"` for a
     decimal) in both main tables and interaction row and column headings:
     compare those as text. If a column's type has changed since the fit (for
     example `100` now arrives as `100.0`), convert it back to the fitted type
     before the lookup.

   Always rate the training data once from the workbook and compare with
   `predict()` (or `predict_parameters()` for `SuperLSS`): a training level that
   falls through to `(any other level)` is a lookup mistake, not an unseen
   level.

   Under `unseen="error"`, there is no `(any other level)` row or column because
   the model refuses unseen levels, and the loader should refuse them too.
   Blanks have no row or column because `predict()` refuses them; give a blank
   grouping value a label first (such as `.fillna("unknown")`) so it reads
   `(any other level)`, and fill a blank numeric value in a factor smooth with a
   number. Keep the literal label `(any other level)` out of your data: export
   refuses any factor whose exported rows would share one cell value (including
   a fitted level named `(any other level)`, whether standalone or inside a
   group, unless `unseen="error"`). The
   `(any other level)` factor of a random effect is the middle level, not the average new customer;
   see [RandomEffect](specify-features.md#randomeffect).

   ```text
              Region  Relativity   Weight
                 R91    0.946157  35799.0
                 R93    1.093381  79315.0
   (any other level)    1.000000      0.0
   ```

Each row's `Relativity` is the curve at the row's lower bound. Months (`k=12`),
weekdays with `k=7` and hours with `k=24` start a row at every whole number, so
a system reading the table as steps gets each integer right. Hours with the default 12 knots emit one row every two hours (so `7.0` lies inside
`[6.0, 8.0)`): evaluate the polynomial, or export the banded table (which gives
one row per hour when the column holds whole hours, and approximate bands when
it holds minutes).

For a closed time-of-day curve cut at 6 in the morning
(`Spline(period=24, boundary=(6, 30), extrapolation="wrap")`), the exact table
starts at `[6.0, 8.0)` and repeats that first piece at `[30.0, 32.0)`:

```text
        hour  Relativity  Weight       a       b      c       d
  [6.0, 8.0)      0.9147  1670.0 -0.0892 -0.1212 0.0100  0.0035
 [8.0, 10.0)      0.8213  1722.0 -0.1969 -0.0906 0.0206 -0.0020
...
[28.0, 30.0)      1.0485  1596.0  0.0473 -0.1573 0.0262 -0.0054
[30.0, 32.0)      0.9147     0.0 -0.0892 -0.1212 0.0100  0.0035
Closed curve: bring hour by whole turns of 24 into the table's range first.
```

Scoring an hour by hand from that block matches `model.predict()` (`[1.599713,
1.233738, 1.883108]` for hours `2.5`, `6.0` and `23.0` relative to `12.0`):

```python
import numpy as np


def rate_closed_hour(hour, table):
    hour = 6 + (hour - 6) % 24  # bring into [6, 30)
    lower, upper = np.array([key[1:-1].split(",") for key in table["hour"]], dtype=float).T
    row = np.searchsorted(lower, hour, side="right") - 1
    a, b, c, d = table[["a", "b", "c", "d"]].to_numpy()[row]
    u = (hour - lower[row]) / (upper[row] - lower[row])
    return np.exp(a + u * (b + u * (c + u * d)))
```

If you fingerprint staged rows with a content digest over an allow-list of
columns, **include the coefficients**. Two models differing only in `a b c d`
otherwise fingerprint identically, and the second is silently deduplicated into
the first.

## Production Framing

For deployment, the key question is usually not "how do I rebuild the design
matrix manually?" but "what exactly do I need to persist?" The answer is: the
fitted estimator.

That keeps:

- knot placement consistent with training
- monotone and boundary constraints consistent with training
- scoring behavior aligned with the fitted model
- inference and diagnostics reproducible after reload

## sklearn Pipeline Round-Trip

If you need upstream preprocessing, keep it explicit in the pipeline and let
`SuperGLMRegressor` consume the transformed DataFrame.

The main rule is:

```python
column_transformer.set_output(transform="pandas")
```

That preserves column names so the final estimator can refer to them.

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from superglm import SuperGLMRegressor

pre = ColumnTransformer(
    [
        ("spline", "passthrough", ["age"]),
        ("num", StandardScaler(), ["density"]),
        ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["region"]),
        ("meta", "passthrough", ["log_exposure"]),
    ]
).set_output(transform="pandas")

pipe = Pipeline(
    [
        ("pre", pre),
        (
            "model",
            SuperGLMRegressor(
                family="poisson",
                selection_penalty=0.0,
                spline_features=["spline__age"],
                offset="meta__log_exposure",
                n_knots=10,
            ),
        ),
    ]
)

pipe.fit(train_df, y)
pred = pipe.predict(score_df)
```

### Pipeline With Native `features=`

If you want full control over spline kinds and feature specs inside a pipeline,
pass `features=` directly:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from superglm import Numeric, Spline, SuperGLMRegressor

pre = ColumnTransformer(
    [
        ("keep_age", "passthrough", ["age"]),
        ("scale_density", StandardScaler(), ["density"]),
        ("meta", "passthrough", ["log_exposure"]),
    ]
).set_output(transform="pandas")

pipe = Pipeline(
    [
        ("pre", pre),
        (
            "model",
            SuperGLMRegressor(
                features={
                    "keep_age__age": Spline(kind="ps", k=12, knot_strategy="quantile_tempered"),
                    "scale_density__density": Numeric(),
                },
                offset="meta__log_exposure",
                selection_penalty=0.0,
            ),
        ),
    ]
)

pipe.fit(train_df, y)
pred = pipe.predict(score_df)
interval = pipe[-1].mean_interval(pipe[:-1].transform(score_df))
```

`Pipeline` does not forward `mean_interval`, `predict_link`, or
`term_contributions`, so call them on the last step (`pipe[-1]`) using the
transformed rows; `interval["mean"]` matches `pred`. When passing a
`reference=` row, transform it through `pipe[:-1].transform` as well so it sits
in the pipeline's units rather than the raw inputs'.

## Why This Is Not Just A Spline Transformer

`SuperGLM` does more than expand columns into basis functions:

- it owns the fitted spline specification
- it fits the penalized model
- it estimates smoothness via REML when requested
- it keeps enough state for post-fit inference and plotting

That is why the fitted estimator, not a detached transformer, is the thing you
deploy.

## Running In A Cloud Function

A function platform (Google Cloud Run functions, AWS Lambda, a Databricks
serving endpoint) starts and stops the processes that run your code. It starts
a new one after a deploy, when traffic rises past what the running ones can
take, and after it has shut idle ones down. A request that reaches a process
that is still starting waits for it: that wait is the cold start. Once the
process is up it serves many requests, so work done once at start costs
nothing per request.

### Load the model once per instance, outside the handler

Cloud Run functions run code at global scope once per instance
([Cloud Run functions: tips](https://docs.cloud.google.com/functions/docs/samples/functions-tips-scopes)),
and Lambda runs initialization code outside the handler once per execution
environment
([Lambda execution environments](https://docs.aws.amazon.com/lambda/latest/operatorguide/execution-environments.html)).
Put `import superglm` and the model load there, and keep the handler to
building the rows and predicting:

```py
import joblib
import pandas as pd

model = joblib.load("severity.joblib")  # runs once, when the instance starts


def handler(request):
    rows = pd.DataFrame(request.get_json()["rows"])
    interval = model.mean_interval(rows)
    return interval.astype(object).where(interval.notna(), None).to_dict("list")
```

The handler returns three lists — `mean`, `mean_lower`, and `mean_upper` —
converting any blank (`NaN`) endpoint into `None` so it serialises cleanly as
JSON `null`. Strict JSON has no `NaN`, so returning `NaN` directly causes a web
framework to raise and fail the entire batch (see
[When an interval is blank](how-sure-is-a-quote.md#when-an-interval-is-blank)).
If your service applies a referral rule to interval width, write
`~(ratio <= 1.25)` with `ratio = interval["mean_upper"] / interval["mean"]` so
blank rows are referred; writing `ratio > 1.25` lets them slip through.

A server that answers on several threads should also make one prediction in
that start-up code, before it serves. superglm loads each of its own modules
the first time a name needs it, and loads them one thread at a time. It cannot
make Python's own import locks resolve two threads that import its modules by
name at once (`import superglm.model` on one thread while another thread first
reads a name) in a process that has not loaded them yet. A process that forks
workers while another thread is in a first read waits for that read to finish,
so the children do not start from a half-loaded module.

If your service returns intervals, make that start-up warm-up call to
`mean_interval` rather than `predict`, because the first interval call imports
prediction-error modules that `predict` leaves unloaded.

### Keep a warm floor with the platform's own setting

A minimum number of instances that the platform keeps running removes the cold
start for requests that reach them. It does not remove it when traffic rises
past the minimum, because the platform then starts new instances, and idle
instances kept for the minimum are billed.

- Cloud Run functions: set a minimum number of instances
  ([Configure minimum instances](https://cloud.google.com/functions/1stgendocs/configuring/min-instances)).
- AWS Lambda: configure provisioned concurrency, which keeps execution
  environments initialized ahead of requests
  ([Lambda execution environments](https://docs.aws.amazon.com/lambda/latest/operatorguide/execution-environments.html)).
- Databricks model serving: set a minimum provisioned concurrency and leave
  scale to zero off. Databricks does not recommend scale to zero for
  production endpoints, and scaling up from zero usually takes 10 to 20
  seconds
  ([Create custom model serving endpoints](https://docs.databricks.com/aws/en/machine-learning/model-serving/create-manage-serving-endpoints)).

### What a cold start costs

Measured on one machine (AMD EPYC 9645, Python 3.13, Numba 0.68, one process
on a shared 16-core host), for a fitted `SuperLSS` with three predictors and
229 coefficients, whose file is 151 MiB:

| Step | Time | Resident memory |
|---|---|---|
| `import superglm` | 0.004 s | 14 MiB |
| `joblib.load` of the model, which imports numpy, pandas, SciPy and Numba | 0.8 to 0.9 s | 370 MiB |
| first `predict_link` of one row | 3 ms | |
| later `predict_link` of one row (median of 1,500 calls) | 0.9 ms | |

`import superglm` loads nothing until you use a name: plotting, scikit-learn,
the diagnostics and the fitting code are imported when something asks for
them. Loading the model is what imports the libraries a prediction needs, so
that is where the time goes, and the figures do not change with the Numba
cache.

A prediction of fewer than 8,192 rows compiles nothing. From 8,192 rows up,
with covariate values that differ from row to row, the first call compiles two
small kernels: 0.14 s when Numba's cache holds them and 0.65 s when it does
not. A function that scores single rows or small batches never reaches them,
and needs nothing from the next section.

### Ship Numba's cache for large batches

Run one `predict_link` on a batch of 8,192 rows or more, whose numeric values
differ from row to row, while the image is built, with `NUMBA_CACHE_DIR` set,
and ship the directory in the image. The cache then holds the two kernels,
about 100 KiB. Numba keys it
to the CPU model and features, to the file's contents and to the path superglm
is installed at; see the
[Numba notes on caching](https://numba.readthedocs.io/en/stable/developer/caching.html)
and the how-to *Starting fast on ephemeral clusters* for the same keys at
cluster scale.

Numba needs a directory it can write to, even to read a cache that is already
full. AWS Lambda container images run on a read-only file system with a
writable `/tmp`
([Lambda container images](https://docs.aws.amazon.com/lambda/latest/dg/images-create.html)),
and on Cloud Run functions the directory holding your source is read-only while
the temporary directory is an in-memory file system
([Cloud Run functions execution environment](https://cloud.google.com/functions/docs/concepts/execution-environment),
[best practices](https://docs.cloud.google.com/run/docs/tips/functions-best-practices)).

When no cache location is set (no `NUMBA_CACHE_DIR`, no
`NUMBA_CACHE_LOCATOR_CLASSES`, and none in `numba.config` or
`.numba_config.yaml`) and neither the directory superglm is installed in nor
your user cache directory can be written to, `import superglm` makes a new
directory for the process inside a directory of its own in the temporary
directory (`superglm-numba-cache-u<your user id>`, made for you alone, mode
0700, on Linux and macOS), points Numba at it, and removes the new directory
when the process exits. Loading the model works with no setting from you.
Nothing Numba compiles outlives the process, so the first prediction of 8,192
rows or more compiles its two kernels (0.65 s), and a function that scores
single rows or small batches is not affected. superglm never changes a cache
location you set, and a directory you name has to be one you can write to.

Child processes inherit the setting and share the cache while the process that
made it runs. A child that imports superglm after that process has ended finds
the directory gone, does not trust a directory that is not private to its user,
and makes its own. A child that never imports superglm and outlives the
process can make Numba create the directory again, inside the directory that
only your user can enter; set `NUMBA_CACHE_DIR` yourself for such children.

If Numba was imported before superglm, superglm tells it through
`numba.config.CACHE_DIR` and leaves the environment alone, because Numba
re-reads all its settings when a `NUMBA_` variable changes, which would reset
any you made in code. A forked child keeps the directory; a new process makes
its own. If your program changes a `NUMBA_` variable after that, the re-read
clears the directory too, so set `NUMBA_CACHE_DIR` yourself in that case.

To keep the benefit of a shipped cache on such a platform, copy it into a new
private directory before anything imports superglm, and point Numba at the
copy:

```py
import os
import shutil
import tempfile

cache = tempfile.mkdtemp(prefix="numba-cache-")  # new, and readable by you alone
shutil.copytree("/opt/numba-cache", cache, dirs_exist_ok=True)
for directory, _, _ in os.walk(cache):  # copytree gives each its source's mode
    os.chmod(directory, 0o700)
os.environ["NUMBA_CACHE_DIR"] = cache

import superglm  # noqa: E402
```

Numba reads this cache with `pickle`, so use a directory that no other user
can create or write to: not a fixed name such as `/tmp/numba-cache`.

Measured on a read-only file system with the cache copied to the temporary
directory this way, the first prediction of 8,192 rows took 0.14 s, against
0.61 s when no cache had been shipped.

A cache built on one CPU model is not read on another, and a platform may start
your function on either. The Numba documentation names `NUMBA_CPU_NAME` for a
cache that has to be read on other CPUs
([environment variables](https://numba.readthedocs.io/en/stable/reference/envvars.html)).
Setting `NUMBA_CPU_NAME=generic` when the cache is built and again when the
function runs worked here: a process that set it read the cache in 0.18 s
instead of compiling in 0.49 s, a process that did not set it ignored the cache,
and the 638,007-row prediction took the same 0.54 s with the generic cache as
with the default one. We have not tried a second CPU model.

## Executable Round-Trip Checks

```bash
uv run pytest tests/test_core.py -q -k pickle_preserves_knots
uv run pytest tests/test_sklearn.py -q -k pickle_roundtrip
```

Those repository checks:

1. fit a spline-based Poisson model
2. serialize it with `pickle`
3. reload it
4. verify predictions and spline metadata are unchanged
