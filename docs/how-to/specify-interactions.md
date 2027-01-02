# Interactions

Declare each column once as a term object and pass two terms to
`sg.interaction(a, b)` to pick the interaction class from their kinds:

```python
import superglm as sg

age = sg.s("DrivAge", k=10)
area = sg.cat("Area", base="A")

model = sg.SuperGLM(
    family="poisson",
    terms=[age, area, sg.interaction(age, area)],
)
model.fit_reml(df, y)
```

`sg.interaction(age, area)` matches `interactions=[("DrivAge", "Area")]` bit
for bit. Either order of the two terms is identical, and the result is named
`DrivAge:Area` unless `name=` sets another. Reuse the same term object in both
the term list and `sg.interaction` (passing a fresh term object or a column
string is refused).

The same syntax works on each parameter of `SuperLSS`, and one term object can
be reused across parameters:

```python
import superglm as sg

age = sg.s("DrivAge", k=10)
area = sg.cat("Area", base="A")

model = sg.SuperLSS(sg.GammaLS(), mean=[age, area, sg.interaction(age, area)], scale=[age, area])
model.fit_reml(df, y)
```

The dict-and-tuple form (`features=` plus `interactions=[("age", "region")]`),
`sg.ti(...)`, and explicit interaction classes (`sg.interaction(spec)`) all
continue to work. Use an explicit spec when setting options on the interaction
class itself:

```python
import numpy as np
import superglm as sg

model = sg.SuperGLM(
    terms=[
        sg.s("age", k=14),
        sg.cat("region"),
        sg.interaction(sg.SplineCategorical("age", "region")),
    ],
    selection_penalty=0.01,
)
# claims is the claim count; exposure is years on risk
model.fit(df, claims, offset=np.log(exposure))
```

With `features=` and `interactions=`, pass any exported interaction
specification directly in `interactions=`, without `sg.interaction(...)` around
it; it fits identically to `sg.interaction(spec)` in `terms=`. Keep
`sg.ti(...)` and `sg.interaction(...)` for `terms=` only:

```python
import superglm as sg

model = sg.SuperGLM(
    family="poisson",
    features={"age": sg.Spline(k=8), "value": sg.Spline(k=8)},
    interactions=[sg.TensorInteraction("age", "value", n_knots=(3, 3))],
    selection_penalty=0.0,
)
```

See [Declaring terms](specify-features.md#declaring-terms). For shape rules on
or across interactions, see
[Shape rules on and across interactions](constrain-interactions.md).

## Auto-detected interaction types

| Parent types | Interaction class | Geometry |
|---|---|---|
| Spline + Spline | `TensorInteraction` | `ti()`-style interaction, excluding parent main effects |
| Spline + Categorical | `SplineCategorical` | Reference-coded, unpooled spline deviations |
| Spline + Numeric | `SplineNumeric` | Smoothly varying slope of the numeric term along the curve, one smoothing parameter |
| Polynomial + Categorical | `PolynomialCategorical` | Reference-coded polynomial deviations |
| Numeric + Categorical | `NumericCategorical` | Per-level slopes |
| Categorical + Categorical | `CategoricalInteraction` | Cross-level indicators |
| Numeric + Numeric | `NumericInteraction` | Product term |
| Polynomial + Polynomial | `PolynomialInteraction` | Tensor-product polynomial term |

The dispatcher is intentionally type-based. With one spline it selects the
appropriate spline interaction; with no spline it selects the matching
numeric, polynomial, or categorical geometry. Full tensor-product `te()` and
thin-plate `tp()` APIs are not currently exposed.

An `OrderedCategorical` parent participates as a spline on its
mapped level scores — the same axis its own main effect uses — so
`OrderedCategorical` + `Categorical` builds a `SplineCategorical`,
`OrderedCategorical` + `Spline` builds a `TensorInteraction` and
`OrderedCategorical` + `Numeric` builds a `SplineNumeric` (one slope per level). OC-parented tensors always use the exact
prediction path: fit-time discretization is skipped for them, because the
margin already lives on at most one score point per level and there is nothing
for binning to compress. Such pairs also screen — as `ti`, `spline_cat` and
`spline_numeric` rows on the mapped scores; see [Interaction Screening](screen-interactions.md).

When interaction parents opt in to blank values (`missing="level"` or `"average"`), NEON: a categorical parent's fitted `(missing)` level interacts like any other level (with its own cells or deviation curve), while a categorical blank with no fitted level reads every level's cells, slope or curve by the share of the rows that level has, as it does in the factor's own effect. NEON: its prediction is then the average, on the log scale, of what the model predicts for each level at the same value of the other column, whichever level is the base. NEON: In a pair of factors, a pair of levels without rows or claims enters that average at the value the main effects alone give it. A blank linear `Numeric` parent evaluates at its training average in the pair, and a blank spline, polynomial or ordered parent contributes `1.0` so the prediction is the two main effects alone. Any pair with no training row holding values in both columns is refused; see [Rate policies with a blank value](rate-blank-values.md).

## A yearly trend that varies along a curve

Suppose claims rise by 2% a year on low-value vehicles and by 10% a year on
high-value ones. Passing a spline (or ordered term) and a `Numeric` term to
`sg.interaction(value, year)` fits the yearly change as a smooth curve along
`value`. This is not a random slope: here the trend varies smoothly along a
number, whereas `RandomEffect` gives each level of a factor its own intercept
shrunk towards the average where data are sparse.

```python
import superglm as sg

value = sg.s("value", k=10)
year = sg.term("year", sg.Numeric())

model = sg.SuperGLM(
    family="poisson",
    terms=[value, year, sg.cat("area"), sg.interaction(value, year)],
)
model.fit_reml(df, claims / exposure, sample_weight=exposure)
```

Both parent terms must be declared in the same model. The older
`interactions=[("value", "year")]` syntax builds the same term in either order.

**Reading the fit:**

- **`year`'s own row in `summary()`:** when `year` enters no other interaction
  — or only other whole-curve pairs such as `age:year` — this is the average
  yearly change weighted by the fit's weights (so by exposure when exposure is
  `sample_weight`). It can shift when the pair is added: in this Poisson
  example, the model without the pair fits a single slope weighted by claim
  counts rather than exposure. Beside a factor (`year:area`) or another number
  (`year:mileage`), `year`'s own row is no longer the overall average — it is
  the base area's trend or the trend at mileage 0 (and on a stretch such as
  `value.below(20)`, it is the trend outside the stretch). The plot's dashed
  line shows the fitting-weight average over the training rows whenever the
  total slope is shown.
- **`value`'s own curve:** the effect of `value` at the average year — the plain
  average over the positive-weight training rows that have both values
  (weighted only under `weight_semantics="frequency"`), not the first or last
  year. Note that these are two different averages: the average *trend* is
  weighted by the fit's weights (such as exposure), whereas the average *year*
  counts each such training row once. Where only one year has claims, `value`'s
  own curve is the effect at that year, keeping its smoothing and standard
  errors.
- **`value:year` in `summary()`:** one smooth row with one smoothing parameter;
  its test asks whether the yearly change differs by `value` at all.
- **`model.plot("value:year", X=df, sample_weight=exposure)`:** plots the total
  yearly change at each value as a relativity per year with its pointwise
  confidence band (controlled by `alpha=`; simultaneous bands are not
  available), a dashed line at the training-row average, and an exposure strip
  underneath. For a spline, passing `X=` trims the horizontal axis to the
  central 99.8% of the rows (or of `sample_weight=` when given); omitting `X=`
  draws the full curve range, and an ordered term is not trimmed. The caption
  names any other linear interactions of `year` averaged over, any factor levels
  left out of that average because the rows do not identify their trend (such as
  an area observed in only one year), and any factor smooth of `year` omitted
  from the linear slope.
- **Difference from the average:** the `summary()` test asks whether the trend
  differs by `value` anywhere along the curve; to check whether it differs from
  the average at a given `value`, read the pair's `extra_relativity` and its
  standard error. The plot's confidence band covers the *total* yearly change
  (including uncertainty in the average), so it can span the dashed line even
  where the extra factor differs clearly from 1.
- **When another term shares the overall trend:** if the same year also enters
  as a categorical factor, the data cannot determine the overall trend, only how
  it varies along `value`. The total standard errors are blank (`NaN`), and
  `plot()` switches to drawing the extra relativity with its band, omitting the
  dashed average line and noting why in the caption.
- **Display step (`per`):** slopes are reported per round step of the number —
  1 for calendar years, 10 for Bonus-Malus, 100,000 for a sum insured (the
  largest power of ten not exceeding the column's standard deviation, and at
  least 1 for whole numbers). Both `relativities()` (column `per`) and the
  rating table state the step used.

`model.relativities(with_se=True)["value:year"]` returns the table behind the
plot:

| Column | Meaning |
|---|---|
| `x` | Value along the curve (or level of an ordered term) |
| `per` | Step size of the number that each factor applies to |
| `total_relativity`, `log_total_relativity`, `se_log_total_relativity` | **Total:** effect of one step more of the number at `x`, including the number's own row and all linear interactions of it (averaged over other columns with the fitting weights; excluding any factor smooth of the number) |
| `extra_relativity`, `log_extra_relativity`, `se_log_extra_relativity` | **Extra:** the pair's own factor on top of the number's own row — how much the change at `x` differs from the average (or, on a stretch, from the trend outside the stretch) |

Both `total_relativity` and `extra_relativity` are for **one step** of the
number: multiplying the number's own row by `extra_relativity` (and by any other
linear interaction of the number) gives the total change for one step. Never
multiply by `total_relativity`, which already includes the number's own row. To
rebuild a full prediction by hand — raising each factor to its power using the
average year (which is not in this frame) — see
[The factor of a number is a power](read-a-summary-and-plot-effects.md#the-factor-of-a-number-is-a-power).

**Practical details and limits:**

- **Recoding the number:** writing calendar years as `2021`, years since 2019,
  days, or negated years gives the same predictions and underlying slopes per
  year (reported per display step `per`, such as per 100 days, or as the
  reciprocal when negated).
- **Stretches:** `sg.interaction(value.below(20), year)` lets the trend vary
  only below 20; from 20 upward the extra factor is exactly 1.0, and `year`'s
  own row is the trend from 20 upward rather than the overall average. A
  `Numeric` term takes no stretch.
- **Extrapolation into future years:** beyond the training years, the pair
  continues as a straight line just like `year`'s own row — a 10% yearly trend
  keeps compounding in 2024, 2025 and 2026. By contrast, fitting `year` as a
  spline (`sg.interaction(value, sg.s("year", k=4))`) holds the curve flat after
  the last training year. Choose whichever matches how you want to rate future
  years.
- **Boundary uncertainty:** slopes are least precisely estimated at the ends of
  the curve where data are thinner.
- **Individual rows vs aggregated cells:** fitting rates weighted by exposure on
  aggregated cells differs from policy-level rows for two reasons: REML chooses
  slightly different smoothing, and because the average year counts each row
  once, aggregated cells shift the average year (moving `value`'s own curve to
  that year and predictions by up to a few percent on a growing book, under 0.2%
  on a level one). For a count model fitted with `offset=log(exposure)` and no
  `sample_weight`, the average trend is also a plain row average rather than
  exposure-weighted.
- **Shrinkage with `select=True`:** setting `sg.s("value", k=10, select=True)`
  allows REML to shrink the difference in trend across `value` towards zero
  (leaving the average trend intact) while also shrinking `value`'s own curve,
  which helps when fitting several candidate pairs at once. It is shrinkage
  rather than a significance test.
- **Ordered terms and `SuperLSS`:** replacing the spline with an
  `OrderedCategorical` estimates one yearly trend per level. In `SuperLSS`, the
  pair can be declared in any parameter (mean, scale, shape); `SuperLSS.plot`
  and rating-table export do not support it yet, so call
  `predict_link(rows, reference=other, se_fit=True)` with `rows` and `other`
  differing only by one step of the number to read each parameter's link-scale
  slope and its standard error.

### Is the number a straight line?

Check the shape of the numeric term itself before trusting a varying-slope
interaction:

- **Curved continuous features:** if the numeric column has a strong curve of
  its own, fit it as a spline first. On `freMTPL2` (139,887 training policies,
  60,113 held out), modelling `BonusMalus` as a spline reduces held-out deviance
  by 83.4, compared with 8.5 or 10.1 when kept linear with a slope varying along
  vehicle age or driver age.
- **An unusual calendar year (such as 2020):** when calendar years do not follow
  a straight line and portfolio mix shifts over time, the interaction test in
  `summary()` can flag a false trend difference even when none exists (in
  synthetic books with a 2020 dip and no value-by-year interaction, `p < 0.05`
  occurred in 26 of 64 books of 46,000 claims and 10 of 64 books of 9,000
  claims). While `screen_interactions` profiles out the number's square first,
  the test in `summary()` does not.
- **Checking a yearly trend with a per-year random effect:** keep `year` as
  `Numeric` and add a random effect on a string copy of the year column so each
  year can absorb its own overall shock:

```python
df["calendar"] = df["year"].astype(str)
each = sg.SuperGLM(
    family="poisson",
    terms=[value, year, sg.re("calendar"), sg.interaction(value, year)],
)
each.fit_reml(df, claims / exposure, sample_weight=exposure)
```

In 48 synthetic books with a 2020 dip and no true interaction, adding
`sg.re("calendar")` brought false positives at `p < 0.05` down from 10 to 4; in
48 other books with a real difference, it detected the difference in 44 of 48
(compared with 48 of 48 for the plain number). You can still read the average
yearly change and predict next year; after a sharp dip the uncertainty band
around the average is naturally wide (around ±8 percentage points per year
across five uneven years).

- **Under `fit_ncv`:** `fit_ncv` does not accept `RandomEffect`. Put
  `sg.cat("calendar")` beside `year` to test the same question: the factor
  absorbs the overall trend, so `year`'s own row is arbitrary, the total slope's
  standard errors are blank, and `predict()` refuses unseen future years. Read
  the pair's test in `summary()` and the extra relativity with its standard
  error (which `plot()` displays automatically).
- **Exporting a rating table:** the random-effect recipe exports directly —
  next year is unlisted, so it reads the `(any other level)` row (`1.0`) and
  moves on the numeric trend alone. The year-factor recipe does not produce next
  year's table, because a categorical factor has no row for a future year it has
  not seen; use that model to judge the pair and inspect the trend (or read
  `relativities()` directly), and export the rating table from the model with
  `year` as `Numeric` alone.
- **Keep a fixed year origin:** count years from one fixed year across models
  (such as calendar year or years since 2020), never from the year being rated.
  Shifting the origin breaks relativity caps against last year's model.

## An interaction on part of a term

Use `.below(x)`, `.above(x)` or `.within(lo, hi)` on a term inside
`sg.interaction(...)` to confine an interaction to a stretch of that input,
leaving it at exactly 1.0 (0 on the link scale) everywhere outside.

```python
import superglm as sg

age = sg.s("DrivAge", k=10)
area = sg.cat("Area", base="A")

model = sg.SuperGLM(
    family="poisson",
    terms=[age, area, sg.interaction(age.below(30), area)],
)
model.fit_reml(df, y)
```

The same syntax works on any parameter of a `SuperLSS` model, and one term
object can carry a stretch in every parameter where it is declared.

On a spline, the named boundary lies outside the stretch: `age.below(30)` is
1.0 at 30 and above, `age.above(70)` is 1.0 up to 70, and `age.within(25, 40)`
is 1.0 at 25, at 40 and outside them. On a 40,000-row Poisson fit where area B
sits 1.070 times above area A overall and carries an extra young-driver loading
below 30, area B's relativity against area A is:

| `DrivAge` | 18 | 22 | 26 | 28 | 29.99 | 30 and upward |
|---|---|---|---|---|---|---|
| Area B against Area A | 1.465 | 1.408 | 1.300 | 1.124 | 1.070 | 1.070 |

Because a stretched interaction is not centred, the partner's main effect
(`Area[B] = 1.070`) is its relativity outside the stretch, and the interaction
is the extra inside it. For this separation to be identified, each non-base
level needs positive-weight rows outside the stretch, and the base level needs
positive-weight rows inside it; otherwise `summary()` notes the gap.

### Splines, ordered terms, tensors and multiple stretches

- **Smooth fade and basis size on a spline:** at each stretch end, value and
  derivatives up to `degree - 1` vanish (for cubic `degree=3`, value, slope and
  curvature are all zero; `degree=1` meets at a corner). Knots are placed on
  rows inside the stretch using the parent's `k`, capped by distinct values;
  fading removes columns (`k=10` on `below(30)` leaves 8 columns per level for
  `cr` and 7 for `ps`/`bs`; on `within(25, 60)` it leaves 6 for `cr` and 4 for
  `ps`/`bs`; three distinct ages leave 3 columns). If no column remains, the
  fit refuses and asks for a larger `k`.
- **Ends outside the data:** an end beyond the data is dropped with a warning
  (for example, `within(10, 30)` on ages 18 to 90 fits as `below(30)`). A
  stretch containing no positive-weight rows, or every positive-weight row, is
  refused.
- **Ordered categoricals:** a stretch is an inclusive set of levels with no
  fade (`band.below("B3")` holds `B1`, `B2` and `B3`; `band.above("B4")` holds
  `B4` upward; `band.within("B2", "B4")` holds `B2` to `B4`; every other level
  gets 1.0, even if unseen in training). The set needs at least two levels with
  rows and cannot hold every level (two levels on `cr` fit a straight line with
  no smoothing parameter).
- **Tensors and multiple stretches:** either or both spline parents of a tensor
  may carry a stretch, and two stretches on the same two columns (or a stretch
  beside a whole-term interaction) are allowed with distinct `name=` values:

```python
import superglm as sg

age = sg.s("DrivAge", k=10)
power = sg.s("VehPower", k=8)
area = sg.cat("Area", base="A")

model = sg.SuperGLM(
    family="poisson",
    terms=[
        age,
        power,
        area,
        sg.interaction(age.below(30), power.above(11)),
        sg.interaction(age.below(30), area, name="young"),
        sg.interaction(age.above(70), area, name="old"),
    ],
)
model.fit_reml(df, y)
```

Duplicate stretches on the same two columns are refused (including after an
out-of-range end is dropped). On an ordered term, disjoint stretches covering
all levels are refused beside a whole-term partner. If no positive-weight row
lies in both stretches of a tensor, `summary()` notes that the interaction is
undetermined. Parents may carry `select=True` or `Constraint.fit` rules; add
`.with_interactions` to hold a parent's rule across the stretched interaction
too (see [Shape rules on and across interactions](constrain-interactions.md#a-rule-that-reaches-the-interactions)).

### Finding where an interaction stops

Pass `sg.change_point()` as the stretch end to let the fit find where the
interaction stops:

```python
import numpy as np
import pandas as pd

import superglm as sg

rng = np.random.default_rng(3)
df = pd.DataFrame({"age": rng.integers(18, 86, 40_000).astype(float)})
df["area"] = rng.choice(["A", "B", "C"], len(df))
extra = 0.6 * (df["area"] == "C") * (df["age"] < 40)
y = rng.poisson(np.exp(-1.2 + extra)).astype(float)

turn = sg.change_point()
age, area = sg.s("age", k=16), sg.cat("area", base="A")

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[age, area, sg.interaction(age.below(turn), area)],
)
model.fit_reml(df, y)
print(" ".join(model.change_point(turn).sentences))
```

> Change point on age: 44.8, of the 14 positions searched, from 22.47 to 80.53.
> 44.8 gives the longest interaction-free stretch within 3.84 of the best.
> Positions that fit about as well (within 3.84): 44.8, 49.27, 53.73, 58.2,
> 62.67. Standard errors take the position as given and do not account for the
> search.

Because a wider interaction can reproduce any narrower one, the fit picks the
narrowest stretch within 3.84 of the best, searching the spline's interior
knots (or an ordered term's interior levels) at the smoothing chosen for the
widest stretch, then refits as if typed. Because the spline fades smoothly to
1.0, the chosen end sits slightly past the last difference (more knots place it
more finely). The same `turn` can also end a rule on `age` or a second
interaction so they share one position.

### What the summary prints

`summary()` prints the stretch under the interaction heading in `SuperGLM`
(also in `summary().to_dict()["stretches"]` and `term_inference(name).stretch`)
and under the interaction in `SuperLSS` as well (also `term_test(parameter, term).note`
and `.to_json()["note"]`):

```text
  on DrivAge below 30: 1.0 from 30 upward
  on DrivAge above 70: 1.0 up to 70
  on DrivAge within 25 to 40: 1.0 outside it
  on DrivAge below 30: 1.0 from 30 upward; on VehPower above 11: 1.0 up to 11
  on Band below 'B3': 1.0 for every other level
```

The text always says `1.0` (0 on the link scale). When data leave part of the
stretch undetermined or a level has all-zero responses on part of the stretch,
an explanatory sentence is appended and a `SeparationWarning` names the level
and range.

### Rating tables

`export_rating_tables` and `rating_table_payload` insert a band edge at each
stretch end so the main effect and interaction share bands and every cell
outside the stretch is exactly 1.0. For `sg.interaction(age.below(30), area)`
with `n_bins=8`, the edge at 30 splits `[26.0, 32.0)` without moving other
bands:

| `DrivAge` | Main effect | Area A | Area B | Area C |
|---|---|---|---|---|
| `[18.0, 22.0)` | 1.449 | 1.000 | 1.354 | 1.000 |
| `[22.0, 26.0)` | 1.257 | 1.000 | 1.338 | 1.000 |
| **`[26.0, 30.0)`** | 1.115 | 1.000 | 1.226 | 1.000 |
| **`[30.0, 32.0)`** | 1.042 | 1.000 | 1.000 | 1.000 |
| `[32.0, 43.0)` | 0.960 | 1.000 | 1.000 | 1.000 |
| `[43.0, 55.0)` | 0.884 | 1.000 | 1.000 | 1.000 |
| `[55.0, 67.0)` | 0.845 | 1.000 | 1.000 | 1.000 |
| `[67.0, 79.0)` | 0.854 | 1.000 | 1.000 | 1.000 |
| `[79.0, 90.0]` | 0.844 | 1.000 | 1.000 | 1.000 |

With Area B's main relativity at 1.078, the combined relativity at 28 is
$1.115 \times 1.078 \times 1.226 = 1.474$, and at 30 it is
$1.042 \times 1.078 \times 1.000 = 1.123$.

- **Lower end (`above`):** since bands include their lower edge while
  `age.above(70)` leaves 70 outside, integer ages start the inside band at 71
  (`[67.0, 71.0)`, `[71.0, 79.0)`); continuous ages start at
  `70.00000000000001`.
- **Band count:** each stretch edge adds at most one rating band to `n_bins`.
  Under non-`"exact"` strategies, any band in which a curve varies by more than
  `band_max_error` (10% by default) and more than four times an even share of
  its total variation is split, which can push the band count past `n_bins`.
  Under `bin_strategy="exact"`, `n_bins` stays the hard maximum (raising
  `ValueError` if too small to separate the two sides).
- **Tensors, ordered terms and short export frames:** two-spline grids place a
  row or column at each stretch end; ordered terms have one row per level; if
  export rows stop short of 30, a `[30.0, 30.0]` band still appears.
- **Spline and numeric (`SplineNumeric`):** one `Relativity` column giving the
  extra factor for one step of the number (1.0 outside the stretch), with a
  power-rule note such as
  `factor = Relativity ^ (year - 2021.000533333), on top of the 'year' row`
  (see [The factor of a number is a power](read-a-summary-and-plot-effects.md#the-factor-of-a-number-is-a-power)).
- **`SuperLSS`:** `SplineCategorical`, `TensorInteraction` and `SplineNumeric` are not exported
  to rating tables (stretched or whole); affected parameters are listed in
  `payload.omitted`, or `ValueError` is raised if no parameter qualifies.

### Limits

- **Supported parents:** `cr`, `ps` and `bs` splines with a single penalty
  order `m`, `degree >= 1` and no `polynomial_ranges`, plus
  `OrderedCategorical` terms with such a spline basis (including when paired
  with a `Numeric` term, which takes no stretch itself). Refused: unordered
  `Categorical`, `Numeric`, `Polynomial`, `Piecewise`, `RandomEffect`,
  `NaturalSpline` (`kind="ns"`), `cr_cardinal`, multi-order `m=(1, 2)`,
  `polynomial_ranges`, `OrderedCategorical` with `select=True`,
  `TensorInteraction(..., decompose=True)`, a bare stretch in `terms=`, and a
  stretch outside the parent's `boundary=`.
- **Claim-free ranges on a stretch:** follows the spline-by-factor separation
  hold [described below](#a-levels-curve-over-a-range-where-every-response-is-0),
  tapering smoothly to 1.0 at a faded end (with a possible corner at the last
  claim) and holding flat at an open end or on ordered levels. Claim-free rows
  of a held range leave the fit (across every `SuperLSS` parameter)
  [where chance does not explain them](../development/migrations/spline-factor-separation-hold.md).
  In `SuperLSS`, the hold covers negative binomial `mean`/`theta`, Tweedie
  `mean`/`dispersion` (under log links) and right-censored ranges on
  lower-bounded parameters ([list](fit-a-distributional-model.md#separated-cells)).
  Two cases emit no warning: a level with no claims anywhere outside the
  stretch, and a stretched interaction in Tweedie's `power` alone.
- **Editor and `SuperLSS.term_inference`:** the editor displays a model with a
  stretched interaction, keeps it across refits, does not edit it, and refuses
  structural changes to its parents. `SuperLSS.term_inference` does not accept
  interactions (use a surface instead).

## Interactions with closed curves

A closed spline or closed `OrderedCategorical` (`period=`) interacts with
factors and other splines just like an open curve: `interactions=[("month",
"region")]` (or `sg.interaction(month, region)`) closes the curve in every
region, and tensor interactions (`month` with `age`, or `month` with `hour`)
close in every direction that has a period, regardless of where the circles are
cut.

```python
import pandas as pd
from superglm import Categorical, OrderedCategorical, Spline, SuperGLM

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
crossed = SuperGLM(
    family="poisson",
    features={
        "month": OrderedCategorical(order=months, basis=Spline(period=12)),
        "region": Categorical(),
    },
    interactions=[("month", "region")],
)
crossed.fit_reml(df, claims, offset=offset)
crossed.predict(pd.DataFrame({"month": ["Dec", "Jan"], "region": "West"}))  # [0.166, 0.1702]
```

- **With a number:** `sg.interaction(month, year)` (or `("month", "year")`) fits
  a yearly trend round the year whose value, slope and curvature meet at the
  join, using the closed-curve test in `summary()`. Its rating table notes the
  power rule (plus whole turns of 12 for numeric `month`); see [A yearly trend that varies along a curve](#a-yearly-trend-that-varies-along-a-curve).
- **Stretches on a circle:** pass both ends — `month.within("Mar", "Aug")` on
  named levels, or `month.within(3, 8)` on a numeric column. The interaction is
  exactly `1.0` outside the stretch; a stretch crossing the join
  (`month.within("Nov", "Feb")` or `month.within(11, 2)`) is refused with the
  rotated `order=` (for levels) or shifted `boundary=` (for numbers) to write.
  Because a stretched interaction sits on part of the circle, it is an open
  curve: its significance test and rules (such as `increasing_differences`)
  behave like any other open curve.
- **Polynomial ranges:** a closed curve with `polynomial_ranges=` cannot parent
  an interaction in either `SuperGLM` or `SuperLSS`.
- **Sparse regions:** leave out a region too small to expect a few claims in
  the season, because a thin region with lucky low counts can be estimated too
  low.
- **`FactorSmooth` does not close:** `FactorSmooth("month", group="dealer")`
  stays open even when `month`'s main term has `period=`. The model warns once
  and gives the `interaction(...)` / `interactions=[(...)]` pair to write
  instead.
- **Decomposed tensors (`decompose=True`):** a closed curve has no
  straight-line part, so `ti("month", "age", decompose=True)` has no bilinear
  group; the fit warns once and returns the same surface as without
  `decompose=True`.
- **Reading significance tests:** inspect each curve's own row in `summary()`.
  Dropping a closed curve together with its per-group curves in one `drop1()`
  call reports the smallest of those rows' p-values multiplied by the number of
  active parts, capped at `1` (significant at 5% in 5% of 200 simulated
  datasets with no seasonal effect).

## Constraining interactions

To put a rule on an interaction's own table (`increasing_differences`,
`decreasing_differences`, `cap`, `cap(against=)` or `max_step`) or to hold a
term's rule across all of its interactions with `.with_interactions`, see
[Shape rules on and across interactions](constrain-interactions.md).

## Choosing a factor-varying curve

`SplineCategorical` and `FactorSmooth` answer related but different questions:

| Need | API | Main spline | Sparse-level behavior |
|---|---|---|---|
| Reference-coded fixed interaction | `SplineCategorical` | Model-dependent | No pooling |
| Fully penalized random curves | `FactorSmooth(..., basis="fs")` | Optional | Wiggle and null-space directions shrink |
| Centered deviation curves | `FactorSmooth(..., basis="sz")` | Required | Wiggle shrinks; each curved level's line stays unpenalised (penalised with `select=True`). In count, claim-cost, and binary fits, sparse levels keep the average curve plus a shrunk level offset ([Groups with sparse levels](#groups-with-sparse-levels)) |

Here `basis=` chooses the factor-smooth construction. `kind=` chooses the
continuous marginal spline family; this release supports `kind="ps"` for both
factor bases. SZ means “sum to zero”: it is a continuous rating curve for each
level, not a finite two-way rating table.

If a parent term carries a fit-time shape rule that must hold across its
interactions (`Constraint.fit.*.with_interactions`), choose `SplineCategorical`,
`TensorInteraction`, `CategoricalInteraction`, `NumericCategorical` or `SplineNumeric`. A
`FactorSmooth` and a `PolynomialCategorical` are refused for a reaching rule;
see [A rule that reaches the interactions](constrain-interactions.md#a-rule-that-reaches-the-interactions).
A fit-time shape rule on a main spline beside a `FactorSmooth` (`sz` or `fs`) binds only
the common curve; an individual group's curve can still violate that rule.

### Fully penalized FS curves

```python
from superglm import FactorSmooth, SuperGLM, interaction, s

model = SuperGLM(
    family="poisson",
    terms=[
        s("DrivAge", kind="ps", k=8),
        interaction(FactorSmooth("DrivAge", group="Region", basis="fs", kind="ps", k=6)),
    ],
    selection_penalty=0.0,
)
model.fit_reml(df, y, offset=log_exposure)
```

The same model as a features dict:

```python
from superglm import FactorSmooth, Spline, SuperGLM

model = SuperGLM(
    family="poisson",
    features={"DrivAge": Spline(kind="ps", k=8)},
    interactions=[FactorSmooth("DrivAge", group="Region", basis="fs", kind="ps", k=6)],
    selection_penalty=0.0,
)
```

FS is analogous to mgcv's `bs="fs"`: every level has a complete curve and
shared wiggle/null-space smoothing components. It can be fitted without the
global `Spline`; when both are present, identifiability is supplied by the
full FS penalty, but the construction does not force the global curve to do as
much work as possible.

### Sum-to-zero SZ deviations

```python
from superglm import FactorSmooth, SuperGLM, interaction, s

model = SuperGLM(
    family="poisson",
    terms=[
        s("age", kind="ps", k=7, m=2),
        interaction(FactorSmooth("age", group="region", basis="sz", kind="ps", k=6, m=2)),
    ],
    selection_penalty=0.0,
).fit_reml(X, y)
```

SZ is analogous to mgcv's `bs="sz"` with one shared smoothing parameter (two,
`wiggle` and `null`, with `select=True`). At
every value of `age` covered by all regions that keep a curve of their own,
the fitted regional deviations sum exactly to zero, so
the required global `Spline` is the portfolio curve and the SZ term describes
departures from it. Adding the global spline is therefore intended, not a
source of duplicate main-effect geometry.

`group=` names the factor whose levels receive curves. It corresponds to the
factor argument in mgcv's `s(x, factor, bs=...)`; it is not a generic `by=`
multiplier. The group needs no term of its own: the factor smooth reads the
column itself. A term on the group is redundant: both bases give every level
its own intercept (FS in its penalized null space, SZ in its uncentered level
curves), so a term that depends on the level alone repeats columns the factor
smooth already has. mgcv's documentation says the same of `bs="sz"`: adding the
factor's main effect gives a rank-deficient model. SuperGLM rejects a
`Categorical` or `RandomEffect` on the group, `cat(...)` or `re(...)` in
`terms=`; any other term there, and any term in SuperLSS, still fits, with a
warning that names the term to drop. A random effect for a different column is
supported.

Beside an `sz` term, `predict` gives a held level (one with no claims, no
weight, or whose line separates) the group term's mean over the levels the
data identify, whatever value the fit left it. The group term's
`relativities()`, `term_inference()`, `reconstruct_feature()` and
`term_importance()` read a held level there too, and `factor_smooth()` lists
held levels in its diagnostics as `held_levels`. The term's coefficients for a
held level are not an estimate; drop the redundant term to avoid reading them.

Beside a main term on the group column itself, every level keeps a curve regardless of
claim count: the sparse-level rule in
[Groups with sparse levels](#groups-with-sparse-levels) does not apply, and training
totals can drift (in a 3,053-policy test book: 1,921 predicted for 1,884 claims, against
1,884 without the redundant term).

A plain `Categorical` main term that is constant within every level of an `sz` group
(such as `Area` beside curves by `Region` within `Area`, or a duplicate group code)
creates a similar alias: each curve's unpenalised intercept absorbs the factor, so the
data cannot identify the factor's relativities or predictions for unseen group levels
(across 20 test books, the worst relativity drifted by 1.2× to $9 \times 10^{10}\times$),
while predictions for fitted levels and book totals remain sound. The fit emits one
`FactorSmoothGroupTermWarning`. Pass `select=True` (worst relativity 0.94×–1.05×), fit
the factor as `re()`, or drop it. Two related cases do not warn: a factor finer than the
groups (such as `Brand × Power` beside curves by `Brand`), where REML does not converge
and says so; and nested `sz` curves (`Area` beside `Region`), where unseen regions are
unidentified. `select=True` resolves both.

### Gaps without training rows

A wide gap in the numeric column — a range of the column that no row falls in,
such as many policies at zero excess and none between 0 and 500 — does not stop
a `FactorSmooth` fit. Across the gap, the wiggle smoothing penalty (which holds
a curve back from bending) joins the two sides smoothly for every level with
rows on both sides. A level with rows on one side only has nothing to join on
the other. Under `basis="sz"` without `select=True`, its curve stops at its own
rows and follows the average curve plus a constant beyond them
([An SZ level's curve stops at its own rows](#an-sz-levels-curve-stops-at-its-own-rows)).

Standard errors inside the gap assume the curve is as smooth there as where
rows are observed, with no rows to check that: they widen across the gap when
the curve bends clearly among the observed rows, stay narrow when the curve is
nearly straight, and need not cover a bend hidden inside the gap. The numeric
column still needs at least `k` distinct values on rows of positive weight;
otherwise the fit refuses and names the largest `k` that fits (or a non-smooth
term when none fits).

## Level universes are inherited, never redeclared

A `Categorical`-parented interaction — `SplineCategorical`,
`CategoricalInteraction`, `NumericCategorical`, `PolynomialCategorical` — takes
its level universe from the parent term at build time. Whatever bound the
parent (a `levels=` list, the column dtype, a `cross_validate` full-frame bind,
or plain inference) binds the interaction too, along with the parent's pinned
levels and its `unseen=` policy. There is no `levels=` on the interaction
itself: one declaration on the main effect is the whole story, and a second one
would be a second thing to keep in step.

A level pinned on the parent gets no block in the interaction either — no
all-zero columns for a level with no data — and predicts through the parent's
base, so the interaction contributes nothing for those rows. See
[Feature types](specify-features.md#the-level-universe) for the sources and the pin
semantics.

`FactorSmooth` is the one exception to "every source works everywhere": it is
not `Categorical`-parented, and in this release only the explicit
`FactorSmooth(levels=...)` channel reaches it — the column-dtype and
`cross_validate`/`bind_levels` full-frame channels bind main-loop features
only. Declare its universe explicitly when folds may drop a level. With
`basis="fs"` an empty declared level is absorbed by the penalty (its curve
shrinks to the population); `basis="sz"` rejects empty declared levels
unless the term has `select=True`, because a level with no rows makes the
centered system numerically singular (measured: minimum penalized eigenvalue
collapses from ~0.6 to ~4e-10). With `select=True` every level's line is
penalized, so an empty declared level is allowed and predicted at the
population curve.

## Prediction behavior

Known levels receive their fitted FS curve or SZ deviation. With the default
`unseen="population"`, an unseen level receives zero deviation; set
`unseen="error"` to reject it with its label. For `FactorSmooth`, blank values
in either column always fail (even when a main effect on the numeric column
opts in) and `missing=` is refused; replace blanks on the grouping column with
a label such as `.fillna("unknown")`, or fill blank numeric values before
fitting (see [Rate policies with a blank value](rate-blank-values.md)).
`FactorSmooth(levels=...)` binds the grouping factor's universe the same way
`Categorical` does, so folds and refreshes share one set of curves; an empty
declared level shrinks to the population smooth under `basis="fs"`. Under
`basis="sz"` it is refused, because the sum-to-zero contrast needs every
level to carry rows, unless the term has `select=True`; then it is predicted
at the population curve.

```python
conditional = model.predict(test)
population = model.predict(test, random_effects="population")
```

`export_rating_tables` writes a `FactorSmooth` as a two-way grid: one row per
rating band of the numeric column, one column per fitted level (headed by the
level value), and a trailing `(any other level)` column at `1.0` (omitted under
`unseen="error"`, with no `(missing)` row or column). Like a
spline-by-categorical interaction, the grid matches `predict()` when every
observed whole number gets its own rating band, approximates other columns
(such as decimals), and is measured on the impact sheet; it multiplies into the
product whatever main effect the numeric column has (or none), stays banded
under `continuous_kind="ppform"`, and refuses `bin_strategy="exact"`. Inside a
data gap (see [Gaps without training rows](#gaps-without-training-rows)), a
value reads the band spanning the gap — evaluated at its observed rows rather
than the joined curve `predict()` evaluates — and the impact sheet has no rows
there to show the difference.

A `basis="sz"` term with levels whose own curves the data do not identify
(next section) cannot be exported, because `predict()` substitutes another
curve for those levels; export refuses the model, naming the term and levels.
In count, claim-cost, and binary fits, rating-table export succeeds for all levels: a
curveless level exports as a constant across every age, and beyond any curved level's
own rows its column holds its endpoint ratio. Export still refuses when unidentified
curves remain — when fewer than two levels of an unbounded continuous fit (Gaussian or Gamma)
would keep a curve, beside a main term on the same group, or in models saved by 0.45.0 or earlier.
`basis="fs"` has no such levels, and neither does `select=True` when every
level carries positive weight and no plain `basis="sz"` term shares the same
group (next section). `SuperLSS` omits any parameter containing a
`FactorSmooth` and records the reason in `payload.omitted`.

`random_effects="population"` removes `RandomEffect` and `FactorSmooth`
contributions while retaining fixed effects and the global spline. For SZ,
that is the global curve, adjusted as described next when the training data
cannot identify some levels.

### An SZ level's curve stops at its own rows

Under `basis="sz"` without `select=True`, each level's deviation curve applies only
between its lowest and highest positive-weight training rows (with or without claims).
Beyond either end, the level follows the average group's curve multiplied by its
endpoint ratio, holding that ratio flat rather than projecting a line into unobserved
ages. Note that a single outlier policy extends a group's range — one 40-year-old
vehicle keeps that region on its own curve up to age 40.

`factor_smooth(name).curves` marks each level's training range in the boolean column
`own_range`, and `plot()` draws curves solid with confidence bands inside `own_range`
and dashed without bands beyond it. `select=True`, `basis="fs"`, and models saved by
0.45.0 or earlier do not clamp curves or add `own_range`.

### Rows the training data do not determine

When neither the training data nor a penalty separate two terms, as with a
level whose rows all sit at one value of its own slope, `predict` still predicts
every row, and gives one `NonEstimablePredictionWarning` naming the rows that
tell those terms apart (its `rows` attribute). Their prediction rests on how the fit
split the terms rather than on the data. The test is R's `predict.lm` check
(`rankdeficient = "warnif"`, tolerance `1e-6` of the row's size). A direction
a penalty fixes, such as a random effect's level sum under its zero-mean
prior, is determined and never warns. As in `predict.lm`, a row the fit's rank
decision treats as determined only up to its cut, a near alias it truncated,
can warn too, a training row included.

The check covers dense fits, including fits with binned splines. A new binned fit
(`discrete=True` or `Spline(discrete=True)`) checks the exact prediction row
against the space determined by its fitted bin rows and the penalty. A coarse
grid can leave an exact prediction outside that space, even at a training value.
These fits are silent:

- a binned model saved before binned fits recorded this diagnostic;
- a fit with a `FactorSmooth` term, `basis="sz"` or `"fs"`, whose held and
  population levels have their own rules (described below);
- a structured fit, and any model that does not carry the fit's two rank
  records (one saved by an older superglm, say);
- a fit whose columns sit so far from zero, against their spread, that float64
  cannot resolve the test (a column near `2**40` that varies by a few units).

The rating tables carry no mark.

### SZ levels the data cannot identify

This section applies to unbounded `SuperGLM` fits (normal, gamma, inverse Gaussian),
terms beside a main term on their own group, and models saved by 0.45.0 or earlier.
In count, claim-cost, and binary fits, sparse levels receive a shrunk level offset
instead of a curve ([Groups with sparse levels](#groups-with-sparse-levels)).

Some SZ levels do not carry enough information for their whole curve:

- a level whose training rows all have zero weight;
- a level with fewer distinct values of the smooth's variable than the
  penalty leaves unpenalized (with the default `m=2`, a single distinct value).

With `select=True`, only a level without weight is in this position. It is
predicted at the population curve, and the report's `thin_levels` and `predict`
name it; the solver does not name it at fit. The population curve is the main
effect, unless a plain `sz` term on the same group has a thin or separated
level, or does not know a declared level: the two terms then share the levels
they leave out and hold, and the selected term's population is the mean of the
levels both identify. The rest of this section describes terms without
`select=True`.

For such a level, part of its curve can trade places with the global curve
without changing any fitted value, so the data do not decide that part. A
`fit_reml` fit on the structured solver names these levels when it fits;
every fit records them, and `predict` names them when it meets them. At
prediction:

- a level with data keeps the value its rows identify, so predictions on its
  training rows reproduce the fit;
- where its rows say nothing (with `m=2`, its slope), the level follows the
  shape of the population curve;
- a level without weight is predicted at the population value;
- each call to `predict` that meets such a level warns once and names it;
- every other level predicts exactly as fitted.

The population curve is the one around which the identified levels'
unpenalized parts (straight lines, with `m=2`) average to zero, as if the
other levels were not in the model. `factor_smooth()`, `reconstruct_feature()`
and `relativities()` report on the same footing: each level's curve is its
deviation from the population curve, and the global curve is the population
curve.

A constant shift can also trade between the population curve and the intercept
without changing any prediction. Both `SuperGLM` and `SuperLSS` settle that
split in their reports: for a spline or `Polynomial`, the reported main curve
averages zero over the training rows and the intercept shown by `summary()`
takes the rest (in `SuperLSS`, a `Numeric` line is centred at the column's
median and a `Piecewise` curve keeps its basis anchor; a `SuperLSS` predictor
without an intercept keeps the constant in the curve).

In `SuperGLM` with a log link, the base that goes with `relativities()` is
`exp(model.summary()["intercept"])`. Multiplied by the reported relativities,
it gives the prediction of a model made of curves, lines, factors and numbers;
it leaves out a known level's own `sz` or `fs` curve
(`factor_smooth(name).curves`, column `effect`, on the log scale), a surface,
and an offset. `result.intercept` and the raw fitted coefficients stay the
fit's own: `result.intercept` is a different number beside an
`OrderedCategorical` with a spline or polynomial basis, and beside a
`FactorSmooth(basis="sz")` in an unbounded `SuperGLM` fit (normal, gamma) when a level
has too few distinct values or no weight (for count, claim-cost, and binary fits,
`result.intercept` matches `summary()["intercept"]`). In `SuperLSS`, the
intercept stands at the base level of every factor (including ordered
factors), matching `term_contributions()` and the rating tables, though it is
not the base beside a `Numeric` line; use `predict()` for prices.

The reported curve carries its standard errors and simultaneous confidence
band, except in `SuperLSS` when smoothing shrinks the curve to a straight line
beside `sz` levels, where points of the curve can have blank standard errors.
The intercept shows its standard error in `SuperLSS` unless another term
trades with it; in `SuperGLM` it is blank where a level's rows leave part of
its own curve open, or where `weight_semantics="frequency"` counts vary from
row to row.

If another term can trade with the curve's shape — such as a second spline or
a line on the same column — the curve's standard errors are blank in
`SuperGLM`. In `SuperLSS`, they are blank beside the same column as a line or
a second spline of the same basis size, very large beside a second spline of a
different size, and remain usable when the second spline carries
`select=True`; the intercept keeps its standard error except beside the same
column as a line.

`summary()` gives this curve no whole-term test, because that test reads the
main term's raw coefficients rather than the reported curve; judge the curve
from its standard errors or confidence band instead.

In `SuperLSS`, the main term on `x` can also be a `Numeric` line, a
`Polynomial` or a `Piecewise` term, each reporting its unseen-level curve with
the constant placed in the intercept as above. For a `Numeric` line, read the
slope from its reported curve: its own row in `summary()` is blank because its
raw coefficient is not the reported slope. A main term with discrete levels
(`Categorical`, `OrderedCategorical` or `RandomEffect`) keeps the report of
its own coefficients.

If every level is in this position, or has a line that separates the response
(next section), no level identifies the population curve.
Its unpenalized part is then set by a convention: each level's unidentified
part is zero. Away from the levels' own values, the curves still depend on
where the fit landed along the global smooth's unpenalized curve, wherever
that curve is not a polynomial. The fit warns, and the warning names the
remedy: `select=True` on the term, described below.

To give a level its own curve, give it weighted rows at enough distinct values.

### SZ levels whose line separates the response

This section applies to a term beside a main term on its own group, and to models
saved by 0.45.0 or earlier. In ordinary count, claim-cost, and binary fits, such levels
drop their curve and keep the average curve plus a shrunk level offset
([Groups with sparse levels](#groups-with-sparse-levels)).

Under a log link with zero responses (Poisson, Tweedie, negative binomial), or
under a binomial link, an SZ level's unpenalized straight line can separate
the response. Two examples are a level with no claims, and a level whose claims
all sit at one value of the variable with its other rows to one side. The
likelihood then keeps increasing along that line, so the level's fitted values
move toward zero (or one) for as long as the fit runs.

- The fit warns with a `SeparationWarning` that names these levels and the
  remedy, `select=True` on the term.
- Filter `superglm.SeparationWarning` with
  `warnings.filterwarnings("ignore", category=superglm.SeparationWarning)` to
  silence the warning while keeping separation handling. `separation="error"`
  does not refuse the fit for this case.
- The population curve leaves these levels out of its average, so it does not
  follow their lines. The reported main curve and printed intercept settle the
  constant between them in the same way as for thin levels (see
  [SZ levels the data cannot identify](#sz-levels-the-data-cannot-identify) for
  the base that goes with `relativities()` in `SuperGLM`).
- `predict` does not follow those lines either: where the fit stopped along a
  line says nothing about the data, and away from the level's own rows the
  line can rise as steeply as it falls there.
- Along that line the level follows the shape of the population curve, and it
  keeps what its other rows identify. A level whose claims all sit at one value
  keeps its fitted value there.
- A level whose every row is on the boundary, such as a level with no claims,
  is predicted at the population curve.
- Each call to `predict` that meets such a level warns once and names it.

To give such levels finite estimates, pass `select=True` to the term, or use
`basis="fs"`.

### Penalizing SZ levels' lines: `select=True`

```python
FactorSmooth("age", group="region", basis="sz", select=True)
```

`select=True` adds a second penalty to an SZ term. It penalizes every level's
straight line (with `m=2`; its polynomial part in general), with a smoothing
parameter of its own named `null` (for example `age:region:sz:null`), and REML
estimates it as it estimates the others. This is the null-space penalty of
mgcv's `select=TRUE` (Marra and Wood, 2011), and it treats the levels' lines as
random effects, as `basis="fs"` does.

The option belongs to the term, not to the data: a term with `select=True`
always carries the penalty, and a term without it never does. Two fits of the
same term on slightly different data, such as cross-validation folds, are
therefore the same model.

- Every level's curve is finite, including a level whose line separates the
  response: a level with no claims sits below the population curve by as much
  as its rows and the other levels support.
- When every level is thin, the global curve is fitted through the trend
  across the levels, and the fit is the same on every solver.
- The population curve is the global curve, unless a plain `sz` term on the
  same group has a thin or separated level, or does not know a declared level.
  The terms then share the levels they leave out and hold, and the population is
  the mean of the levels both identify. Every level with data predicts its own
  fitted curve. A level whose rows all have zero weight, or
  a level declared through `levels=` with no rows, is predicted at the
  population curve, and `predict` names it.
- No level's line is unpenalized, so the fit gives no `SeparationWarning`
  that names this term's levels, and no warning for thin levels.
- The solver's separation warning describes the fitted model only, so a
  trial of the smoothing-parameter search that lets a line run off before its
  smoothing parameter grows does not report one. The final curves are bounded.
- The penalty shrinks every level's line, not just the separated ones, so it
  changes the other levels' curves and the term's effective degrees of
  freedom.
- The smoothing parameter needs enough levels to estimate. With very few
  levels and one of them separated, REML can drive it to its lower bound and
  report that it did not converge. The lines are still finite there.
- A lambda policy given as one `LambdaPolicy` for the whole term applies to
  both `wiggle` and `null`. A dict of policies can name either; a component it
  leaves out is estimated.
- `FactorSmooth` raises a `ValueError` for a policy that fixes `wiggle` or
  `null` at zero, which would leave part of every level unpenalized. Use
  `select=False` for unpenalized lines.
- `basis="fs"` already penalizes every level's polynomial part, so
  `select=True` applies to `basis="sz"` only.

### Groups with sparse levels

Under `basis="sz"` without `select=True`, a small group with too few claims to support
a curve of its own keeps the average group's curve plus a level offset shrunk towards
the average with a fixed weight equivalent to 10 claims (fixed, not configurable).

- **What a small group gets.** For log-link counts, a group with $c$ claims where the
  average curve expects $E$ takes multiplier $r$ solving $c - E r = 10 \log r$ (0 claims
  with $E = 1, 10, 100$ gives $r = 0.91, 0.57, 0.17$; 4 claims with $E = 2$ gives $1.18$).
  For Tweedie in `SuperGLM`, the unit is 10 positive-response rows: on aggregated cells,
  that weighs much more than 10 individual claims (a 301-claim channel summed to 81 cells
  was predicted 13.5% low), so prefer `select=True` or one row per policy.
- **Which groups keep a curve.** In count, claim-cost (Tweedie), and binary fits, a
  group qualifies when its claims sit at 3 or more distinct covariate values, or at 2
  values with more than 10 claims (for penalty order $m \ge 3$, $m$ distinct values
  regardless of count; binned fits count bins; row count does not matter). Binary fits
  require this for both 1s and 0s under every link (10 of the rarer outcome) and exclude
  linearly separated groups. Censored rows in `SuperLSS` do not count towards a curve.
  Because crossing the threshold switches a small group from a shrunk offset to an
  unpenalised line of its own, one claim at a third value can move a policy's prediction
  in that group down to 5e-5 of itself or up 21× (37 single-claim moves; other groups
  moved by 0.6% at the median and 8.9% at most). Pass `select=True` to avoid this step:
  every group's line is penalised from the start, with no threshold.
- **Average curve and book totals.** The average curve averages only the groups with a
  curve; if fewer than two qualify, every group keeps the main curve plus a level offset.
  All rows stay in the fit, so converged Poisson (log link) and binary (logit link) fits
  match training totals exactly. Any gap between small groups' predictions and their
  claims is spread equally across the curved groups, so a curved group with very few
  claims can give up nearly all of them.
- **Warnings and tables.** One `SeparationWarning` at fit time names up to 10 curveless
  groups by total weight, flags all-zero groups expecting more than 10 counts (drop
  their rows if claims were not loaded), and counts curved groups with 10 or fewer
  counts; `predict()` is silent (`separation="ignore"` silences the warning without
  moving predictions; `separation="error"` warns without refusing).
  `factor_smooth(name).table` reports `count`, `fit_weight`, `claims` (1s for binary),
  `own_curve`, `effect` (log offset), and `posterior_se` (level error alone); with
  several `sz` terms on one group, the last holds the shared level.
- **`SuperLSS` and continuous families.** On non-mean parameters, a curve needs more than
  10 counts at 3 or more values, and any group curveless on the mean is curveless on every other
  parameter regardless of covariate (groups with 11–12 counts can still drift on
  overdispersion, causing non-convergence). For unbounded continuous families (Gaussian,
  Gamma), both `SuperGLM` and `SuperLSS` place groups with uncensored observations at fewer
  than $m$ distinct covariate values onto the average curve plus a level offset —
  unpenalised on the mean, or with weight 10 on other parameters and when every row is
  censored. One `UserWarning` reports those groups regardless of `separation=`; if fewer
  than two curves would remain, all groups keep their curves.

On the first 3,000 training policies of the French motor book (71 claims, vehicle age by
region beside driver age and Bonus-Malus), 18 of 22 regions have claims at fewer than
three vehicle ages (8 none, 5 at one age, 5 at two, 4 at three or more; 48.3% of
exposure) and keep the average curve. Evaluated on the 135,601 held-out policies
(5,313 claims, 6,014 predicted by `sz`, highest relativity 14.0× the average; a single
rate gives deviance 34,505):

| How the region enters | Held-out deviance | Gini |
|---|---|---|
| `FactorSmooth(basis="sz")` | 35,599 | 0.145 |
| `FactorSmooth(basis="sz", select=True)` | 34,201 | 0.163 |
| `FactorSmooth(basis="fs")` | 34,152 | 0.168 |
| `re("Region")`, no factor smooth | 34,201 | 0.163 |
| no region at all | 34,201 | 0.163 |
| `cat("Region")`, no factor smooth | 48,694 | 0.074 |
| `cat("Region")` with a vehicle-age curve by region (`SplineCategorical`) | 50,798 | 0.083 |

On this small book, `select=True` and `re("Region")` shrink regional effects to zero
(deviance 34,200.7, matching the model without region), while unpenalised `sz` trails
a single rate because four regions with claims at three ages keep unpenalised lines.
Compare these specifications by cross-validation, not AIC.

- For a curve by level, pass `select=True` to an SZ term or use
  `basis="fs"`. Both penalize every level's line, so a sparse level stays
  close to the population curve.
- For a level effect alone, use `re()`. It shrinks a sparse level toward the
  average.
- A plain categorical level with exposure and no claim has no finite effect.
  The fit warns, the level is predicted close to zero, and `predict` names it.
  The same holds for a spline-by-category interaction, whose levels take their
  constant from the categorical main effect.
- A numeric or polynomial curve by category gives each level its own slope or
  curve. When a level's claims cannot fix it, the fit warns, and `predict` and
  the reported curves hold that level's curve flat beyond the values its rows
  covered.
- When a categorical main effect has a per-level numeric slope beside it, the
  interaction is measured from 0 of the numeric input, so the raw main-effect
  coefficient would evaluate each level at 0 (for example, year 0 for a
  calendar year). `summary()`, `relativities()`, `term_inference()`,
  `reconstruct_feature()`, the rating tables and the editor therefore evaluate
  each level at the numeric input's training average, and `summary()` and the
  rating tables note that value. Predictions are unaffected.
- To keep a categorical term, merge sparse levels into similar ones with
  `Categorical(grouping=...)`.
- In unbounded `SuperGLM` fits (normal, gamma), terms beside a main term on their own
  group, or models saved by 0.45.0 or earlier, if no level is identified, the population
  curve is a convention rather than an estimate. With several `sz`
  terms on that group it is not unique, because the fit splits each level's
  constant between the terms. Use `select=True` or `basis="fs"` there.

## Separated cells: exposure without response

A crossed categorical cell with exposure whose responses all sit on the response
boundary (no positive claim under a log-link Tweedie or Poisson fit) has **no
finite maximum-likelihood effect**: IRLS drifts towards −∞ until the objective
stagnates and fitted values collapse to zero. The same happens to a claim-free
main-effect level, a numeric column whose claims all sit at one value with all
other rows on one side (a yes/no flag, a start year, a `Polynomial` or
`Piecewise` term; a count with claims at 0 and 1 does not separate alone), one
level's slope of a number (`bonus:region`) whose claims all lie at one value,
and rows singled out only by several terms together (such as two yes/no
columns). This is nonexistence of exponential-family MLEs (Haberman 1974;
Fienberg & Rinaldo 2012; Albert & Anderson 1984).

**What `fit_reml()` does with these policies.** `fit_reml()` finds these rows,
leaves them out of the smoothing search and coefficient solve, and holds their
effect. **Every other policy keeps the prediction, standard error and smoothing
it has in the book without them** (with the same knots, kept where the whole
book placed them). Held policies get a finite small prediction — at or below
where the search's first fit on the whole book left it (or at or above it when
every binomial response is 1) — which depends on `tol` and is not an estimate.
Deviance, log-likelihood, AIC and `metrics()` still include every row, with
`effective_df` counting 1 per independent held effect; Pearson's dispersion,
leverage, Cook's distance, robust standard errors and residual-df F tests
(`summary()`, `drop1()`) read only the solved rows. `fit()` (and `fit_reml()`
with no smoothed terms) holds nothing: those rows stay in its solve.

For a separated number whose claims all sit at one value, any value past it on
the other side reads as that value (claims in 2024 and none in 2023 means 2025
and blanks under `missing=` read as 2024) across `predict()`, `predict_link()`,
`mean_interval()`, relativities, rating tables, saved models and the editor,
after both `fit_reml()` and `fit()`. Each scoring call counts clamped rows in
its notice and rating tables note the limit (still refusing unshifted origins
like raw calendar year whose intercept underflows: shift to `year - 2024`).
Editing the term by hand in the editor clears its notice and stop.

**Policy and notices.** The `separation` constructor parameter runs the scan
before IRLS:

```python
model = SuperGLM(
    features={"make": Categorical(), "region": Categorical()},
    interactions=[("make", "region")],
    separation="error",  # "warn" (default) | "error" | "ignore"
)
```

- `"warn"` (default) fits and emits one `SeparationWarning` before installing
  the fit, listing each affected term with its rows, non-unit weight, exposure
  (`sum(exp(offset))` on a log link), expected total at the base or
  claim-bearing value's rate (omitted for a separated base, slope, set, or an
  empty/separated base cell), fitted total, fitted factor (uncrossed log-link
  levels), and remedies. On counts or yes/no data, about 3 or fewer expected may
  be chance; many point to missing or unjoined responses. Totals past float64
  read `"beyond float64"`. Raised as an error, the warning leaves the prior fit
  in place.
- `"error"` refuses separated levels, cells and single numeric columns with
  `SeparationError` before fitting (slopes and joint sets are not refused at
  build time).
- `"ignore"` turns off **both** the check and the level hold, leaving separated
  rows in the search where they move other predictions and standard errors. To
  silence the warning while keeping the hold, filter `SeparationWarning` with
  `warnings.filterwarnings("ignore", category=superglm.SeparationWarning)`.

`summary()` flags affected rows `SEP` (workbooks write `Separated`) and blanks
standard errors, z, p-values and intervals — as do `term_inference()` and
`relativities(with_se=True)` — since a Wald statistic has no finite reference
there (Hauck & Donner 1977). Any contrast undetermined by the remaining rows is
blanked too (levels against a separated base, a coupled intercept, a parent
effect beside a separated base-row/column cell); `centering="mean"` keeps every
level blank against a separated base, so choose a base with claims
(`base="most_exposed"`). Rating tables note flagged factors, and `predict()`
warns once per call reaching a separated value or clamped tail (unclamped
slopes, joint sets and `Polynomial` terms raise `NonEstimablePredictionWarning`).

**Limits.** Every fit (`fit()`, `fit_ncv()`, `fit_reml()`, `SuperLSS`) checks
single levels, crossed cells, numeric columns, and per-level slopes, as well as
factor levels that separate only jointly (groups of levels joined only by
boundary-only rows across one or more cells). A numeric column with at most
three distinct values — such as a binary indicator, with or without averaged
blanks — enters that joint scan as a factor. `fit_reml()` also catches joint
numeric columns and joint slopes within a level. None of the design scans
catches a multi-valued numeric column separating jointly with a factor level
(only the runtime backstop below can name those). Cross-validating
a level with a single positive response scores the held-out response where that fold stopped (set by
`tol`). Filling blanks by hand with the column average hides a zero-only flag
and biases predictions; leave blanks as `NaN` with [`missing=`](rate-blank-values.md)
so the flag is caught and blanks read as the non-boundary value (`missing="level"`
measures blanks against 0 and blanks their error when positive responses sit away from 0).
Beside a zero-only base group, other groups' spline-by-factor curves lose
standard errors past their last positive response (choose a base with positive responses);
any curve past the last value with any positive response still runs off, and is
named where it falls below one hundredth of its neighbouring value
([below](#a-range-the-build-does-not-hold)).

**Remedies.** Grouping gives the group's rate, a cap gives the cap, a
`RandomEffect` shrinks towards zero, and leaving the term alone leaves other
rows unchanged in `fit_reml()`:

- **Level:** collapse with a neighbour (`Categorical(grouping=collapse_levels(X["make"], groups={"B+C": ["B", "C"]}))`), bound with `Constraint.fit.cap(...).with_interactions` against a base with claims, or fit as `RandomEffect` if uncrossed.
- **Number:** drop the column, or fit as `Categorical` with `Constraint.fit.cap`.
- **Crossed cell / per-level slope:** collapse a level, drop the interaction, or (for a cell) bound a parent with `Constraint.fit.cap(...).with_interactions`.
- **Multi-term set:** drop one term. **Missing responses:** leave those rows out until complete. A selection penalty bounds a term in `fit()` only.

Penalised terms, and capped levels in `fit` and
`fit_reml`, are exempt from the check because their optima are finite;
`fit_path` fits without its caps, so it reports a capped level as separated.
A crossed cell whose separating directions are all blocked by capped or
penalised parents (or a selection penalty on the crossed term, or a cap that
reaches it with `.with_interactions`) is exempt as
well; a cell that can still separate through unpenalised, uncapped parents or
its own free cross column is still reported. Where a parent reads blank rows as
the average (`missing="average"`), blank rows with responses can also tie down
a cell that has no free cross column of its own, leaving it estimable with
standard errors and no warning.
That exemption covers these categorical cells only: the spline-by-factor hold
described below applies to a term whatever penalty bounds it.
A cell with few rows but at least one positive response is *not* separated
and is never flagged — thin is not separated.

```{admonition} Rank and aggregate metrics cannot detect this failure
:class: warning

On a measured 5-fold comparison, a separated crossed interaction moved
out-of-sample deviance by a factor of ~27,000 while normalised gini moved
by 0.004 and balance actually *improved*. The collapse concentrates in a
handful of rows, which rank metrics shrug off and aggregate balance
averages away — only the likelihood notices, because only the likelihood
is unbounded. A model-selection procedure scoring on gini and balance
alone will ship a separated model without a single number looking wrong.
Always include out-of-sample deviance (or another proper scoring rule)
when interactions are on the table.
```

Separation the design scan cannot see — for example a calendar year with four or
more values separating jointly with a group level — is caught on the fitted
model instead: a fit whose returned linear predictor is pinned at the link's
overflow guard with an extreme working-weight range reports the same
`SeparationWarning` once (or `SeparationError` under `separation="error"`).
The trial solves of a smoothing-parameter, θ or power search are not
reported; only the fit you get back is. The backstop reads the guard, offset
included, so a row that its offset alone holds there (an exposure far below the
rest, say) is reported too, although no coefficient runs off.
This backstop fires only when the walk reaches the guard or exhausts a
real iteration budget: a deviance-converged stop at moderate drift, and
binomial-logit numeric indicators generally (the logit eta clip keeps the
working-weight range below the trigger), still return quietly.

### A level's curve over a range where every response is 0

A spline-by-factor term fits one curve per level. When every response of a
level is 0 over part of the covariate's range, for example a brand with no
claims past vehicle age 22, the data there say the level's mean is low but not
how low. Only the curve's smoothing parameter holds the curve back, and that
parameter is chosen for the whole curve: a sharp feature elsewhere can make it
small, and the curve then falls toward a zero mean on those rows.

The build finds such ranges, with or without `discrete=True` and at any
`n_bins`, and holds the curve there. Below, a response "off the boundary" is a
nonzero one. On binary data (a binomial model under any link except log, or a
multinomial class) and in a standalone zero part (a base-form `Hurdle`, the
default on counts, or untied base-form `ZIP`/`ZINB`/`ZIT`), no curve is held:
each level's curve follows its rows, and any range where every response is 0,
every response is 1, or no response is 0 that drives the curve to an extreme is
named ([below](#a-range-the-build-does-not-hold)). In a default-form amount
`Hurdle` (such as `Hurdle(GammaLS())`, whose `mean` counts the zeros), `zero`
does not stand by itself, so its curves are held over all-zero ranges.

- Before the first and past the last covariate value where the level has a
  response off the boundary, the curve keeps its value at that point, in the
  fit and in `predict()`. A spline does the same past its training range
  (`extrapolation="clip"`).
- Between two values with responses off the boundary, the curve takes the
  smoothest path that joins its two sides. On a closed curve (`period=`), every
  empty season lies between two values with responses off the boundary, so none
  is held flat at an end: a region with no claims from November to March is
  carried smoothly across New Year.
- The factor's base level has no curve of its own: its curve is the main
  effect's, which every level shares. Its ranges are found on the main effect
  alone and named as approximate, "left to the smoothing penalty", but not
  held, and `separation="error"` does not refuse on them. To have them held,
  choose a base that does not separate.

A `SeparationWarning` names the term, the level and the range, for example
`'VehAge:VehBrand', level 'B12': VehAge 23 to 48 (21 rows, total weight 15.04,
every response 0): held at its value at VehAge 22`. A range the fit cannot hold
is named too, as "left to the smoothing penalty". In `SuperGLM`, a level with no
responses off the boundary anywhere is not named when a reaching cap on its
factor (`Constraint.fit.cap(...).with_interactions`, with a floor, or both ends
where responses also have an upper boundary) ties it to a base level that has
them. `SuperLSS` still names such a level on the factor because its standard errors do
not account for the relativity cap, and on predictors that hold curves a level
with responses on part of the range is still held and named beyond them (in a
`Hurdle`, held amount or `mean` curves keep all-zero rows in the fit so `zero`
still reads them). Elsewhere the hold applies whatever bounds the term, a
selection penalty included; `separation="ignore"` turns it off.
`separation="error"` refuses the design in `SuperGLM` (in `SuperLSS` it warns
and fits). Binary curves and curves in a standalone zero part (a base-form
`Hurdle`, the default on counts, or untied base-form `ZIP`/`ZINB`/`ZIT`) are not
held, so `separation="error"` does not refuse them: each level's curve follows
its rows, and any driven range where every response is 0, every response is 1,
or no response is 0 is named after the fit. To let the data shape these ranges,
merge the level into a similar one or drop the interaction.

(a-range-the-build-does-not-hold)=
#### A range the build does not hold

This check covers every smooth curve — plain splines, ordered-term splines,
spline-by-factor level curves, and `FactorSmooth` (`fs`, `sz`) level curves — in
`SuperGLM`, and in `SuperLSS` on every multiplicative (log-link) predictor and
every standalone zero part (base-form `Hurdle`, or untied base-form
`ZIP`/`ZINB`/`ZIT`). Only spline-by-factor level curves are ever held at build
time; all other curves, and any spline-by-factor range that passes the build
scan, are left as fitted. Because a spline spreads each response over
neighbouring covariate values, responses just outside an all-zero, all-one, or
never-zero range hold the curve only weakly — enough to pass the build scan, not
enough to keep predictions realistic. After fitting, each checked curve is
tested over every boundary-only range, and a `SeparationWarning` names any range
where the curve goes below one hundredth of its value beside the range (or above
100 times when that boundary pushes the curve upwards):

```text
Predictions driven to almost 0 in 1 level curve(s): on a range where every response is 0, the curve goes below 0.01 times the value beside it:
  'DrivAge:Area', level 'B': DrivAge 80 to 90 (412 rows, total weight 412, every response 0): driven to 8.7e-05 of its value at DrivAge 79
```

The predictions are named, not changed: the curve is not held, and
`separation="error"` does not refuse it. `summary()` repeats the range note (for
a factor's base level in `SuperLSS`, which has no interaction row of its own, on
the main effect's curve row), and `predict()` warns with the count of rows
landing on the range (or past it when the range touches an end of the training
covariate values). The value beside the range is the closer of the two at the
nearest covariate values with an off-boundary response (the lower when the
boundary pulls the curve down, the higher when it pushes it up). A binomial
curve and a standalone zero part are read on their odds. Comparing with the
curve's own neighbouring value leaves out a group that is extreme everywhere, and the
hundredth leaves out a range that is only thin, where smoothing keeps the curve
near its neighbours. The base level is named (on numeric and ordered-factor
spline axes alike) where every other level with an off-boundary response on the
range moves the opposite way to make up for the base curve's move. A range held
at "the smooth interpolation" of its two sides is named again here when that
interpolation itself passes the hundredfold threshold.

In `SuperLSS` each line starts with its parameter, as in
`'theta:DrivAge:Area'`. A Tweedie's dispersion is named where all-zero rows
push it past 100 times its value; a standalone zero part's logit curve rises on
all-zero ranges and falls on never-zero ranges (the reverse on cloglog). The
post-fit check does not run on a default-form amount `Hurdle`'s `zero` (such as
`Hurdle(GammaLS())`), whose spline-by-factor curves are held at build time over
all-zero ranges instead.

## Hierarchical make/model/trim data

Sparse nested vehicle levels can be represented with explicit composite IDs,
for example `make_model` and `make_model_trim`, and separate FS terms. Their
penalties are estimated independently: this is partial pooling of each curve,
not a correlated nested random-effect covariance.

Use one SZ term at a chosen hierarchy level when centered deviations are the
scientific target. Stacking make/model/trim SZ terms is not advertised as a
hierarchical decomposition in this release, because each constraint is global
rather than sum-to-zero within its parent. FS is usually the clearer first
choice for sparse nested levels.

See [Credibility terms](../explanation/credibility-as-smoothing.md) for reporting, prediction intervals,
and structured-solver behavior.
