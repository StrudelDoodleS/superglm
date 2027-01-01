# Shape Rules On And Across Interactions

There are two ways to constrain an interaction. Put `constraint=` on the
interaction to rule the interaction table itself, or add `.with_interactions`
to a term's rule to hold the term and all of its interactions together in every
slice.

| Goal | What to write | Section |
|---|---|---|
| Make the ratio between two values only widen or only narrow | `sg.interaction(a, b, constraint=C.decreasing_differences)` | [The gap only narrows, or only widens](#the-gap-only-narrows-or-only-widens) |
| Bound every cell of an interaction table | `sg.interaction(a, b, constraint=C.cap(0.8, 1.25))` | [A cap on the interaction](#a-cap-on-the-interaction) |
| Allow only loadings on an interaction | `sg.interaction(a.below(30), b, constraint=C.cap(1, None))` | [A cap on the interaction](#a-cap-on-the-interaction) |
| Keep an interaction near last year's interaction | `sg.interaction(a, b, constraint=C.cap(0.9, 1.1, against=last_year))` | [A cap against last year's interaction](#a-cap-against-last-years-interaction) |
| Limit the step or slope of an interaction | `sg.interaction(a, b, constraint=C.max_step(0.1))` | [A step or slope limit on the interaction](#a-step-or-slope-limit-on-the-interaction) |
| Keep a term's shape rule in every slice of its interactions | `sg.s("BonusMalus", constraint=C.increasing.with_interactions)` | [A rule that reaches the interactions](#a-rule-that-reaches-the-interactions) |
| Keep a term near last year's curve in every slice | `sg.s("age", constraint=C.cap(0.9, 1.1, against=last_year).with_interactions)` | [A cap against last year in every slice](#a-cap-against-last-year-in-every-slice) |

All rules here are fit-time (`Constraint.fit`, shortened to `C` below), require
`selection_penalty=0` in `SuperGLM`, and work on any parameter of a `SuperLSS`
model. `Constraint.postfit` refuses them.

## A rule on an interaction

Give `sg.interaction(..., constraint=...)` one rule, or several joined with `&`,
to constrain the interaction's own table regardless of what the main effects do:

```python
import superglm as sg

C = sg.Constraint.fit
age = sg.s("DrivAge", k=8)
power = sg.s("VehPower", k=6)
region = sg.cat("Region", base="R24")

model = sg.SuperGLM(
    family="poisson",
    terms=[
        age,
        power,
        region,
        sg.interaction(power, age, constraint=C.decreasing_differences),
        sg.interaction(age, region, constraint=C.cap(0.8, 1.25)),
    ],
)
model.fit_reml(df, y)
```

Interaction rules apply to interactions of splines, ordered terms and
categoricals, whole or [on a stretch](specify-interactions.md#an-interaction-on-part-of-a-term),
and to explicit interaction classes such as
`SplineCategorical("DrivAge", "Region", constraint=C.cap(0.8, 1.25))`. A spline
or ordered term paired with a numeric term (`SplineNumeric`) accepts rules as
well — see [A rule on a pair with a number](#a-rule-on-a-pair-with-a-number).
For a number paired with a factor, two numbers, or a polynomial parent, use a
spline instead.

The `freMTPL2` figures below are claim frequency fits on all 678,007 rows from
`docs/scripts/interaction_rules_figures.py`.

### The gap only narrows, or only widens

`C.decreasing_differences` forces the ratio between the prediction at a higher
value of one input and a lower value to fall or stay level along the other
input. `C.increasing_differences` forces that ratio to rise or stay level.

```python
sg.interaction(power, age, constraint=C.decreasing_differences)
```

On `freMTPL2`, the prediction for power 10 over power 5 is 1.51 at age 18, 1.13
at 50 and 1.25 at 80 without a rule. With `C.decreasing_differences` it is
1.54, 1.15 and 1.13 (deviance 162,171 to 162,186).

```{figure} ../images/interaction-rules/decreasing_differences.png
:name: fig-interaction-decreasing-differences
:alt: Predicted claims at power 10 over power 5 by driver's age on freMTPL2. Without the rule the ratio falls from 1.51 at 18 to 1.13 at 50 and climbs back to 1.32 at 85. With decreasing_differences it falls from 1.54 to 1.13 and stays there.

Predicted claims for a car of power 10 over one of power 5, everything else fixed.
```

```python
density = sg.s("LogDensity", k=8)
sg.interaction(power, density, constraint=C.increasing_differences)
```

By population density, power 10 over power 5 was 1.18 at 10 people per km²,
1.26 at 1,000 per km² and 1.17 in the densest towns. With
`C.increasing_differences` it is 1.15, 1.24 and 1.24.

```{figure} ../images/interaction-rules/increasing_differences.png
:name: fig-interaction-increasing-differences
:alt: Predicted claims at power 10 over power 5 by population density on freMTPL2. Without the rule the ratio falls, rises to 1.26 at 1,000 people per square kilometre and falls again to 1.17. With increasing_differences it rises from 1.15 to 1.24 and stays there.

The same ratio by population density.
```

Limits:

- Both inputs need an order: a spline, an ordered term, or a two-level
  categorical. Any other input is refused with a message naming what to change.
- A two-level categorical uses its listed order (alphabetical unless `levels=`
  sets another). The summary states which level is over which, as `M over F`.
- When the higher value has the *lower* prediction, the ratio is below 1.0 and
  `decreasing_differences` widens the gap.
- On a link other than log, the rule applies to the difference on the linear
  predictor scale.

### A cap on the interaction

`C.cap(lo, hi)` keeps every cell of the interaction's own relativity between
`lo` and `hi`; `None` leaves a side open.

```python
sg.interaction(age, region, constraint=C.cap(0.8, 1.25))
```

On `freMTPL2`, Corsica (`R94`) has 242 rows of drivers aged 25 or under.
Without a rule the interaction multiplies a Corsican driver's prediction by
1.75 at 18 and 0.77 at 40; with the cap it multiplies by 1.25 and 0.83, and no
region leaves `[0.8, 1.25]` at any age (deviance 162,176 to 162,179).

```{figure} ../images/interaction-rules/cap.png
:name: fig-interaction-cap
:alt: The relativity of the age by region interaction for Corsica, by driver's age. Without the rule it runs from 1.75 at 18 down to 0.77 at 40 and up to 1.36 at 64. With a cap of 0.8 to 1.25 it stays between 0.82 and 1.25.

The interaction's own relativity in Corsica by driver's age. Dashed lines mark the cap.
```

To allow only loadings (no cell below 1.0), write `C.cap(1, None)` on an
interaction anchored at 1.0, such as a stretched interaction or two factors:

```python
sg.interaction(age.below(30), area, constraint=C.cap(1, None))
```

Limits:

- Works on every link: bounds are multiplicative factors on a log link, odds ratios on a logit
  link, and additive amounts on any other link, where `0` stands for no effect instead of `1`
  ([Caps and step limits on other links](#caps-and-step-limits-on-other-links)).
- Bounds the interaction alone; main effects multiply on top.
- A bound of exactly 1.0 (`C.cap(1, None)` or `C.cap(None, 1)`) needs a point
  where the interaction *is* 1.0 (a base level or outside a stretch). Along a
  whole spline or ordered term the interaction only averages 1.0, so a bound at
  1.0 is refused there. A pair with a number is always refused a bound at 1.0:
  it equals 1.0 at the average of the number, so whenever it rises above 1.0 on
  one side it falls below 1.0 on the other.

### A cap against last year's interaction

`C.cap(lo, hi, against=last_year)` keeps the interaction's own relativity
within `[lo, hi]` times last year's interaction of the same two terms.

```python
import numpy as np
import pandas as pd

import superglm as sg

C = sg.Constraint.fit

rng = np.random.default_rng(9)
cars = pd.DataFrame(
    {"age": rng.uniform(18.0, 80.0, 20_000), "power": rng.uniform(4.0, 12.0, 20_000)}
)
young = np.exp(-(cars["age"] - 18.0) / 10.0)
y_last = rng.poisson(np.exp(-0.5 + 0.3 * young * (cars["power"] - 8.0) / 4.0))
y_this = rng.poisson(np.exp(-0.5 + 1.0 * young * (cars["power"] - 8.0) / 4.0))

age, power = sg.s("age"), sg.s("power")
terms = [age, power, sg.interaction(age, power)]
last_year = sg.SuperGLM(family="poisson", terms=terms).fit_reml(cars, y_last)

rule = C.cap(0.9, 1.1, against=last_year)
terms = [age, power, sg.interaction(age, power, constraint=rule)]
model = sg.SuperGLM(family="poisson", terms=terms).fit_reml(cars, y_this)

now, then = (m.reconstruct_feature("age:power")["relativity"] for m in (model, last_year))
(now / then).min(), (now / then).max()  # inside 0.9 and 1.1
```

Every pair inside the fitted range stays inside `[0.9, 1.1]` times last year's
interaction, regardless of the two main effects.

Limits:

- Last year's interaction is measured as this year's is printed: averaging 1.0
  over this year's fitted rows along a spline or ordered term, and 1.0 at a
  factor's base level and outside a stretch. Beside a number, the curve is
  centred over this year's fitting weights and the pair equals 1.0 at this
  year's average of the number.
- Knots, base levels and the order of the two terms may differ between years.
- Refused before the fit: a pair last year did not cross, a stretch it was not
  on, a level of a spline's factor that it lacks, or an unmeetable cap (which
  reports how far the closest curve misses). A narrow cap can fail when an
  interaction's default knots shift between years: a default spline places
  interaction knots from each year's rows, and `knot_summary()` lists the main
  spline's knots alone. Pass the same `knots=` and `boundary=` on the spline in
  both models (on `basis=Spline(...)` for an `OrderedCategorical`, refitting
  `last_year` with them if needed). Where a level's curve in `last_year` was
  held flat past the data support of that level, this year's curve for that
  level is held flat from the same cut if no smooth curve meets the cap. This
  does not apply on a stretch, on an `OrderedCategorical`, or when a reaching
  cap meets a curve with a searched jump or kink; such a cap can still be
  refused even on the same knots.
- For two factors, a pair of levels last year has no estimate for is left free
  with a warning naming it. Any level or pair with no rows being fitted is 1.0.
- For two factors, `against=` also accepts a dict keyed by level pairs in term
  order, such as `{("North", "diesel"): 1.15, ("South", "diesel"): 0.9}`; pairs
  containing a base level are 1.0.

### A step or slope limit on the interaction

`C.max_step(up, down)` limits the interaction's change between neighbouring
ordered bands to `[1 - down, 1 + up]`. With `per=d`, it limits the slope along
a spline to that factor per distance `d`.

```python
bands = ["18-20", "21-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"]
age_band = sg.term("AgeBand", sg.OrderedCategorical(order=bands, basis=sg.Spline(k=7)))
sg.interaction(age_band, region, constraint=C.max_step(0.1))

# Along a spline, state the distance with per=:
sg.interaction(age, region, constraint=C.max_step(0.02, per=1))
```

On `freMTPL2` with eight age bands, Corsica's interaction against `R24` drops
31% from 21-25 to 26-30 without a rule; `C.max_step(0.1)` caps every adjacent
step at 10% (deviance 162,325 to 162,333). With `C.max_step(0.02, per=1)` on
`age` by `region`, the interaction changes by at most 2% per year of age in
every region.

Limits:

- `down` defaults to `up`, and both must be above 0 (with `down < 1` on a log or logit link). On
  any other link, both are additive amounts.
- Bounds the interaction alone; main effects step on top.
- On two splines, `per=` applies along each input in that input's own units
  (for example, 2% per year of age and 2% per unit of power).
- On an ordered term inside an interaction, steps are always from one level to
  the next regardless of `per=`.

### A rule on a pair with a number

`sg.interaction(value, year)` fits a yearly change at each value, so the pair's
own factor is 1.0 in the average year and continues as a straight line beyond
the last training year. Each rule enforces a different property:

| Rule on the pair | What it enforces |
|---|---|
| `C.increasing_differences`, `C.decreasing_differences` | The yearly change only rises, or only falls, along `value` in every year |
| `C.cap(0.95, 1.05)` | The pair's own extra factor stays inside `[0.95, 1.05]` at every value across the enforced years |
| `C.cap(0.97, 1.03, against=last_year)` | The same band relative to last year's pair, both measured from this year's average year |
| `C.max_step(0.02, per=1)` | Keeps the yearly change within about 2 percentage points of the average at every value in every year (no boundary needed), and limits change along `value` to 2% per unit across the enforced years |

To keep the trend close to the average, use `max_step`. A relativity cap acts on
the pair's own factor at the first and last enforced years instead: on five
years spanning two years either side of the average, `C.cap(0.98, 1.02)` leaves
roughly 1 percentage point per year rather than 2.

**Enforced years.** A relativity cap — and the `value` direction of `max_step`
— is enforced over the number's training range, and the fit warns that the rule
stops outside it. Declare the range you will rate with `Numeric(boundary=...)`
to enforce the rule across those years as well and silence the warning:

```python
year = sg.term("year", sg.Numeric(boundary=(2019, 2025)))
```

- Rules are enforced from the lower of the two lower ends to the higher of the
  two upper ends of `boundary=` and the training range (for example, training
  2019–2023 with `boundary=(2021, 2025)` enforces 2019–2025; a boundary inside
  the training range changes nothing except silencing the warning).
- The same `boundary=` range governs a reaching rule on the curve
  (`C.increasing.with_interactions` on `value`), a reaching cap on a factor
  paired with the number, and exact rating bands.
- Without a fit-time rule or exact rating bands, `boundary=` changes neither
  fitting nor prediction.
- Because the pair's factor grows with distance from the average year, holding a
  cap to a later year leaves the pair less room at every earlier year: 3% in
  2026 corresponds to about 1.2% in 2023 when the average year is 2021. Set
  `boundary=` to the last year you will actually rate rather than a distant
  round number, or the tighter cap will flatten the difference between values
  unnecessarily (the average trend itself is not held by the cap).
- For a continuous amount with a long upper tail, a rule must hold at the
  largest value in the column; cap extreme inputs before fitting just as your
  rating process does.

**Capping against last year's model:**

- **First year adding the pair** (`last_year` has no `value:year` term): put one
  reaching cap `C.cap(0.97, 1.03, against=last_year).with_interactions` on
  `value` together with `sg.Numeric(boundary=...)` on `year`. Putting
  `against=last_year` directly on the pair is refused because `last_year` has no
  matching interaction to follow.
- **Later years** (both models include the pair): put separate caps on `value`
  and on `sg.interaction(value, year)`, each with `against=last_year` and
  without `.with_interactions` (which is refused when `last_year` already pairs
  the curve with a number). The two caps multiply: 3% on each allows up to about
  6% combined away from the average year.

### Caps and step limits on other links

The examples above use a log link, where caps and step limits bound
multiplicative factors. On a logit link they bound odds ratios (`1` is no
effect), and on any other link (identity, probit, inverse, square root) they
bound additive amounts on the link scale (`0` is no effect). See
[Caps, step limits and anchors on other links](constrain-a-smooth.md#caps-step-limits-and-anchors-on-other-links)
for the full table of link scales.

```python
import superglm as sg

C = sg.Constraint.fit
x, group = sg.s("x", k=8), sg.cat("group")

# Logit link: keep the interaction's odds ratio within [0.5, 2.0]
binomial_model = sg.SuperGLM(
    family="binomial",
    selection_penalty=0.0,
    terms=[x, group, sg.interaction(x, group, constraint=C.cap(0.5, 2.0))],
)

# Identity link: keep the interaction within [-1.5, 1.5] and its slope within 0.2 per unit of x
gaussian_model = sg.SuperGLM(
    family="gaussian",
    selection_penalty=0.0,
    terms=[
        x,
        group,
        sg.interaction(x, group, constraint=C.cap(-1.5, 1.5) & C.max_step(0.2, per=1)),
    ],
)
```

### Reading the summary of an interaction rule

`summary()` prints one line under the interaction heading. `SuperLSS` prints
the same text under the interaction, level by level and without `qp`:

```text
  mono=cap(0.8, 1.25) (qp, held: 8 of 714 checkpoints bind, moved it by at most 40.2%)
```

| Summary text | Meaning |
|---|---|
| `held: 8 of 714 checkpoints bind` | The fit kept the rule and it changed the fit. Checkpoints are the inequalities held |
| `moved it by at most 40.2%` | Largest change on a training row from the unconstrained fit at the same smoothing, excluding any shift common to all rows (omitted by `SuperGLM.fit`) |
| `not needed: none of 714 checkpoints binds` | The interaction already satisfied the rule |
| `not met`, or `could not be applied` in `SuperLSS` | The published coefficients break the rule; the fit also discloses non-convergence |
| `not enforced: fit_path` | Path fits ignore interaction rules |

A level or cell with no responses is still reported as separated; see
[Separated cells](specify-interactions.md#separated-cells-exposure-without-response).

## A rule that reaches the interactions

A plain rule on a term binds its main-effect curve only, so an interaction can
still pull one slice the wrong way. Add `.with_interactions` to hold the rule
for the term and all of its interactions together, in every slice:

```python
import superglm as sg

C = sg.Constraint.fit
bonus = sg.s("BonusMalus", constraint=C.increasing.with_interactions)
age = sg.s("DrivAge")
area = sg.cat("Area")

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[bonus, age, area, sg.interaction(bonus, age), sg.interaction(bonus, area)],
)
model.fit_reml(df, y)
```

Wrap combined rules in parentheses before `.with_interactions`, as in
`(C.increasing & C.concave).with_interactions`. Every rule on a term reaches
together or not at all; mixing `C.increasing.with_interactions & C.concave` is
refused.

`.with_interactions` works with every `Constraint.fit` rule (direction,
curvature, flat stretches, caps, step and slope limits, and stretches), and
reaches interactions [on part of a term](specify-interactions.md#an-interaction-on-part-of-a-term),
rules ending at a [change point](constrain-a-smooth.md#a-stretch-end-the-fit-finds)
(except a flat stretch), and terms with [a jump or a kink](specify-features.md#a-jump-or-a-kink)
(which stays identical across slices while the rule holds across it in each):

```python
import superglm as sg

C = sg.Constraint.fit
turn = sg.change_point()
age = sg.s("DrivAge", constraint=(C.decreasing.below(turn) & C.increasing.above(turn)).with_interactions)
bonus = sg.s("BonusMalus", constraint=C.increasing.with_interactions).jump(at=100)
area = sg.cat("Area")

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[age, bonus, area, sg.interaction(age, area), sg.interaction(bonus.below(100), area)],
)
model.fit_reml(df, y)
```

What the summary prints:

```text
  mono=increasing.with_interactions together with BonusMalus:DrivAge and
    BonusMalus:Area (qp, 741 checkpoints)
...
  mono=held with BonusMalus: increasing
```

- When two parents hold the same interaction, both appear separated by a
  semicolon: `mono=held with BonusMalus: increasing; held with Area: cap(0.8, 1.25)`.
- After `fit_path()`, both lines end with `(not enforced: fit_path)`, or
  `(not enforced: fit_path; a flat stretch still holds)` for a mix; a flat-only
  reach still holds on the path with no mark.
- A split tensor (`decompose=True`) under a reaching flat stretch also prints
  `no bilinear part: the flat stretch of <term> leaves no line to form it`.
- Programmatic access: `summary().to_dict()["rule_reach"]`,
  `term_inference(name).monotone_reaches`, and
  `term_inference(interaction_name).monotone`.

What `.with_interactions` promises:

- Holding every other input and any offset fixed, the linear predictor keeps
  the rule as this term moves, at every value or level of every partner inside
  the fitted ranges. If the ruled column also feeds the offset, the rule holds
  with the offset fixed.
- Except under `cap(against=)`, the term's own curve keeps the rule too. No
  single interaction is forced to keep the rule on its own.
- For a cap, each slice stays inside `[lo, hi]` relative to the term's usual
  reference (base level for a categorical or ordered term, training average for
  a spline). For example, `C.cap(0.8, 1.25).with_interactions` on `Area` keeps
  every area within 0.8 to 1.25 times the base area at every value of its
  partners.
- For `max_step`, adjacent ordered levels stay within the step limit at every
  partner value; with `per=`, every slice obeys the slope limit.
- A reaching flat stretch is flat in every slice because it sits in the
  interaction bases as well as the term's basis.
- A reaching rule on a term with no interaction fits as a plain rule.
- Extrapolation: the guarantee covers the fitted ranges only (on a closed term
  with `period=`, nothing lies past the ends, so a cap, flat stretch or step
  limit holds at every value). With
  `extrapolation="extend"` on the ruled term or a spline partner, the fit warns;
  use `extrapolation="clip"` to stay inside it. Under clipping, direction rules
  continue into the flat tail while curvature rules and `cap(against=)` stop at
  the fitted range. For a capped categorical with a numeric slope per level,
  the cap holds on the numeric training range and warns beyond it. The same
  applies to a reaching rule on a curve paired with a number (such as
  `C.increasing.with_interactions` on `value` beside
  `sg.interaction(value, year)`): it holds over the training years, and over
  later years only when declared via `sg.term("year", sg.Numeric(boundary=(2019, 2025)))`.

### A cap against last year in every slice

Add `.with_interactions` to `C.cap(lo, hi, against=last_year)` so the combined
relativity of the term and its interaction stays within `[lo, hi]` of last
year's slice at every value or level of the partner.

```python
import numpy as np
import pandas as pd

import superglm as sg

C = sg.Constraint.fit

rng = np.random.default_rng(10)
drivers = pd.DataFrame(
    {"age": rng.uniform(18.0, 80.0, 20_000), "area": rng.choice(["A", "B"], 20_000)}
)
young = np.exp(-(drivers["age"] - 18.0) / 10.0)
in_b = drivers["area"] == "B"
y_last = rng.poisson(np.exp(-0.5 + young * np.where(in_b, 0.3, 0.8)))
y_this = rng.poisson(np.exp(-0.5 + young * np.where(in_b, 1.0, 0.8)))

age, area = sg.s("age"), sg.cat("area")
terms = [age, area, sg.interaction(age, area)]
last_year = sg.SuperGLM(family="poisson", terms=terms).fit_reml(drivers, y_last)

age = sg.s("age", constraint=C.cap(0.9, 1.1, against=last_year).with_interactions)
terms = [age, area, sg.interaction(age, area)]
model = sg.SuperGLM(family="poisson", terms=terms).fit_reml(drivers, y_this)

rows = pd.DataFrame({"age": np.linspace(18.0, 80.0, 100), "area": "B"})
ratio = model.predict(rows) / last_year.predict(rows)
ratio.max() / ratio.min()  # at most 1.1 / 0.9
```

In each area, the shape of `age` stays within 10% of last year's age curve in
that area (measured from this year's training average for a spline, or the base
level for a factor or ordered term), while each area's own baseline relativity
may move.

- Last year's slice is its main curve plus its interaction, or its main curve
  alone if it had no interaction there. Knots and base levels may differ
  between years; the term's own curve follows last year's curve in this year's
  base level (or average across a spline or ordered partner).
- Each input may be a spline, an ordered term or a factor, except two factors
  crossed. The interaction may sit on a stretch of either input.
- Where a level has no responses past some value, a cap with a floor keeps its
  curve near last year's there instead of holding it flat.

The fit refuses these cases (dropping `.with_interactions` is always an
option):

| Refused case | What to change |
|---|---|
| Interactions with two partners, or two stretches of one partner | Drop an interaction |
| An interaction last year had that this model lacks | Add the interaction |
| Interactions declared differently in the two models (such as a factor smooth or numeric partner) | Cross alike with a spline, ordered term or factor. Where `last_year` pairs the curve with a number, put separate `against=last_year` caps on the curve and on the pair ([A rule on a pair with a number](#a-rule-on-a-pair-with-a-number)) |
| A level last year's interaction has no estimate for | Give both models the same levels |
| Two factors crossed | Cap the term and the interaction separately against last year |
| `against=` given a table | Pass a fitted model (a table gives one curve for every slice) |
| A ceiling alone on a factor crossed with a spline where a level has no responses past some value | Add a floor |

### Limits and refusals

The fit raises `ValueError` for combinations its rows cannot guarantee:

| Refused case | What to change |
|---|---|
| A term crossed with itself | Drop the interaction, or drop `.with_interactions` |
| `FactorSmooth` | Declare `SplineCategorical`, or drop `.with_interactions` |
| `PolynomialCategorical` | Give the numeric parent `Spline(kind="cr")`, `"ps"` or `"bs"`, or drop `.with_interactions` |
| `n_knots` set for the ruled term inside the interaction | Drop `n_knots` there, or set that knot count on the term |
| A `cr_cardinal` partner | Give the partner `kind="cr"`, `"ps"` or `"bs"`, or drop `.with_interactions` |
| A custom spline class on the ruled term or a partner | Use `Spline(kind="cr")`, `"ps"` or `"bs"`, or drop `.with_interactions` |
| A flat stretch leaving a stretched interaction nothing to fit | Raise `k` on the term, or narrow the flat stretch |
| A flat stretch ending at `sg.change_point()` with `.with_interactions` | Type the position, or drop `.with_interactions` |

### Reaching interactions in `SuperLSS`

In `SuperLSS`, `.with_interactions` holds inside the parameter predictor where
the term is declared, without affecting a term of the same name on another
parameter.

- A cap or step limit holds on every parameter, interpreted on that parameter's link scale.
- A rule the term itself cannot take warns (`ShapeConstraintIgnoredWarning`)
  and drops from the term and its interactions; an unreachable interaction
  raises `ValueError` as in `SuperGLM`.
- `summary()` prints the reaching text under the term (without `qp`, and ending
  `(could not be applied)` on the term and its interactions if the constrained
  refit could not start). `diagnose()` reports binding checkpoints,
  the largest combined change and any reaching flat stretch.
- In the model editor, hand edits of a `SuperLSS` term stay inside its reaching
  rules with the interactions left fixed, refusing edits with no room.
  `SuperGLM` hand edits are not held to rules.

## How interaction rules fit

- **Smoothing and standard errors.** As with single-term rules, smoothing is
  chosen without the rules and the model is refitted at those lambdas. Standard
  errors come from the unconstrained fit at the same smoothing; see
  [What the intervals of a ruled term mean](constrain-a-smooth.md#what-the-intervals-of-a-ruled-term-mean).
- **Basis change under `.with_interactions`.** Adding `.with_interactions`
  draws the term's interactions on the term's own basis and knots (a stretched
  interaction keeps its own knots) and switches a spline partner to a
  non-negative basis. For a default `cr` spline that changes the interaction's
  knots and penalty, so the fit can move even where the rule does not bind,
  with no bound on how much. Models without `.with_interactions` are unchanged.
- **Exactness and checkpoints.** Rules between factors, ordered terms and
  numeric-by-factor slopes are exact (except where a level is held over
  claim-free rows). Across a spline, coefficient rows hold on the safe side and
  can bind a few percent early where a curve or slice bends near a cap or step
  limit (a reaching cap is read on at least 12 knot intervals along each input,
  and a reaching step limit on at least 12 along a spline partner). Checkpoints
  are the inequality rows held; they multiply across partners, while a flat
  stretch sits in the basis and adds none.
