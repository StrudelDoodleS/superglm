# Monotone And Curvature Constraints

If the business rule is monotone, convex, or concave, prefer fitting it inside
the model rather than repairing the spline afterward.

## Constraint Settings

The public spline API uses a single `constraint=` argument. It takes one rule
or several rules joined with `&`:

- `constraint=Constraint.fit.increasing`
- `constraint=Constraint.fit.decreasing`
- `constraint=Constraint.fit.convex`
- `constraint=Constraint.fit.concave`
- `constraint=Constraint.postfit.increasing`
- `constraint=Constraint.postfit.decreasing`
- `constraint=Constraint.postfit.convex`
- `constraint=Constraint.postfit.concave`

Use `Constraint.fit.*` when the shape constraint should live inside the solver.
Use `Constraint.postfit.*` when you want the fitted spline repaired after
estimation instead.

`Constraint.fit` also offers rules that `Constraint.postfit` does not:

- `Constraint.fit.flat`, a flat stretch of the curve
- `Constraint.fit.cap(lo, hi)`, a floor and a ceiling on the printed relativity
- `Constraint.fit.max_step(up, down, per=)`, a limit on how fast the relativity
  changes: over a distance on a curve, or, without `per=`, from one band of an
  ordered categorical to the next

Join rules with `&`, and limit a shape rule to part of the feature with
`.below(x)`, `.above(x)` or `.within(a, b)`. The next section shows each.

## Combining Rules, Stretches And Caps

A term can carry several fit-time rules at once. The rules sit inside the fit,
so the other terms and the intercept adjust to them. Hand edits made after the
fit leave the book off balance.

The examples on this page share one small data set. Run this block once. The
later blocks reuse `df` and `y`.

```python
import numpy as np
import pandas as pd

from superglm import Categorical, Constraint, OrderedCategorical, Spline, SuperGLM

C = Constraint.fit

rng = np.random.default_rng(7)
n = 3_000
bands = ["18-25", "26-35", "36-45", "46-55", "56-65", "66-75", "76-85", "86+"]
band_effect = dict(zip(bands, np.linspace(-0.9, 0.9, len(bands))))
region_effect = {"North": 0.0, "South": 0.25, "East": -0.3, "West": 0.6}

df = pd.DataFrame(
    {
        "age": rng.integers(10, 86, n).astype(float),
        "power": rng.uniform(0.0, 10.0, n),
        "band": rng.choice(bands, n),
        "region": rng.choice(list(region_effect), n),
    }
)
age_effect = np.where(
    df["age"] < 25, 0.08 * (25 - df["age"]), np.where(df["age"] > 40, 0.02 * (df["age"] - 40), 0.0)
)
eta = (
    -1.0
    + age_effect
    + 1.5 * (1.0 - np.exp(-df["power"] / 2.0))
    + df["band"].map(band_effect)
    + df["region"].map(region_effect)
)
y = rng.poisson(np.exp(eta.to_numpy())).astype(float)
```

### Two shapes on one curve

Any direction can be combined with any curvature:

```python
model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={"power": Spline(kind="ps", k=10, constraint=C.increasing & C.concave)},
)
model.fit(df, y)
```

This curve rises and never speeds up. The curvature limits on
[Engine Selection](#engine-selection) still apply to the `concave` half.

### A rule on a stretch

Limit a rule to a stretch of the feature with `.below(x)`, `.above(x)` or
`.within(a, b)`. This rule makes the prediction fall to age 25, stay level from 25
to 40, and rise after 40:

```python
rules = C.decreasing.below(25) & C.flat.within(25, 40) & C.increasing.above(40)

model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={"age": Spline(kind="ps", n_knots=9, constraint=rules)},
)
model.fit(df, y)
```

A rule with no stretch covers the whole range. Outside every stretch the curve
is free.

- Two direction rules, two curvature rules or two flat rules may not overlap.
  The fit is refused and names the overlap.
- A stretch rule works on `ps`, `bs` and `cr` splines, and on an
  `OrderedCategorical` with a spline basis.
- Stretch ends are values of the feature. On an `OrderedCategorical` they are
  band labels, as described under
  [Ordered categoricals](#ordered-categoricals).
- When you do not know where a stretch ends, let the fit find it; see
  [A stretch end the fit finds](#a-stretch-end-the-fit-finds).

### Flat stretches

`C.flat` holds the curve level on a stretch.

- `flat` needs a stretch, such as `C.flat.within(25, 40)`. A flat rule over
  the whole range is refused, and so is a stretch that widens to every knot
  span: the term would have no effect, so remove it.
- `flat` needs a spline of degree 1 or more. On a degree-0 spline, put knots at
  the stretch edges or band the feature with `OrderedCategorical`.
- A flat stretch covers every whole knot span it touches. When a stretch
  edge is not a knot, the fit warns and names the interval it actually
  flattens.
- On a `cr` spline, the natural end condition can also flatten the end span
  beside a flat stretch. The warning names that case too.
- Two flat stretches fewer than `degree` knot spans apart (three for a cubic)
  also flatten the gap between them, since the curve has too few knots there
  to bend. The warning names the whole interval; leave more knot spans between
  the stretches to keep the gap free.

For exact edges, use one of these:

- `PolynomialRange(degree=0)` on a `bs` or `cr` spline. This pins the curve
  flat on the range and changes the basis. See
  [Polynomial ranges](specify-features.md#polynomial-ranges-polynomial_ranges).
  A term with polynomial ranges cannot also carry a shape rule.
- Knots at the stretch edges, set with `knots=[...]` or by choosing
  `n_knots`. This keeps the shape rules. In the example above the ages run
  from 10 to 85. `n_knots=9` puts evenly spaced knots 7.5 apart, so two of
  them land on 25 and 40 and the fit does not warn.

### Caps

`C.cap(lo, hi)` keeps the printed relativity between `lo` and `hi`. Joined
with a shape rule, it caps the shaped curve:

```python
model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={
        "power": Spline(kind="ps", k=10, constraint=C.increasing & C.concave & C.cap(0.6, 1.8)),
    },
)
model.fit(df, y)

curve = model.term_inference("power", with_se=False, n_points=200).relativity
curve.min(), curve.max()  # inside 0.6 and 1.8, to solver tolerance
```

`None` leaves a side open. This is a ceiling alone, with no level more than half
as much again as the base:

```python
model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={"region": Categorical(constraint=C.cap(None, 1.5))},
)
model.fit(df, y)
```

- A cap is measured on the printed curve, not on the raw coefficients.
- For a spline, the printed curve is the native one. Its log relativity
  averages to 0 over the training rows of positive weight, so its geometric
  mean over them is 1. `SuperLSS` with `weight_semantics="frequency"` counts
  each row in that average as many times as its weight says.
- For a categorical or an ordered categorical, the cap is measured against the
  base level, whose relativity is 1.
- A cap needs a log link and is refused under any other link, because only
  then is the printed relativity a factor.
- A cap must contain 1: `0 < lo <= 1 <= hi` and `lo < hi`. A spline refuses
  `cap(1, None)` and `cap(None, 1)`: its curve averages 1, so it could only be
  flat. On levels, `cap(1, None)` keeps every level at or above the base.
- A level with no positive responses has no finite estimate. A floor gives it
  one; under a ceiling alone, as under no cap, the fit warns of it.
- A term takes at most one cap.
- On a spline whose rules make it monotone over the whole range, the cap is
  exact at the ends.
- On a curve that is not monotone, the cap holds everywhere, and a cap the curve
  already stays inside changes nothing. The one exception is a curve that bends
  close to the cap, where the cap can act up to about 1% early: it bounds the
  curve's spline coefficients, read on at least 32 knot intervals inside the
  range, and those sit slightly outside the curve where it bends. The fit can
  differ from the best capped curve for the same reason: by up to 0.3% in rate
  for a cap of 0.8 to 2.0 on 21,000 freMTPL2 policies.
- A cap holds on the training range. With `extrapolation="extend"` the fit
  warns that the tails beyond it are not capped. Use `extrapolation="clip"` to
  keep predictions inside the cap.

### A cap against last year's curve

This year's curve may not move more than 10% from last year's. Give the cap last
year's model as `against=`:

```python
import superglm as sg

rng = np.random.default_rng(8)
drivers = pd.DataFrame({"age": rng.uniform(18.0, 80.0, 6_000)})
young = np.exp(-(drivers["age"] - 18.0) / 10.0)
y_last = rng.poisson(np.exp(-0.5 + 0.8 * young))
y_this = rng.poisson(np.exp(-0.5 + 1.3 * young))

last_year = sg.SuperGLM(family="poisson", terms=[sg.s("age")]).fit_reml(drivers, y_last)

rule = C.cap(0.9, 1.1, against=last_year)
model = sg.SuperGLM(family="poisson", terms=[sg.s("age", constraint=rule)])
model.fit_reml(drivers, y_this)

now, then = (m.term_inference("age", with_se=False) for m in (model, last_year))
ratio = now.relativity / then.relativity
ratio.min(), ratio.max()  # inside 0.9 and 1.1
```

```{figure} ../images/given-curve/cap.png
:alt: The relativity of age in a simulated book. A grey band is 10% either side of last year's curve. Without the cap this year's curve leaves the band below age 30; with it, the curve runs along the top of the band there.

The band is 10% either side of last year's curve.
```

- `against=` takes a fitted `SuperGLM` or `SuperLSS`, whose term of the same name
  is read, or a table: a dict or a pandas Series from values, bands
  (`pd.Interval`) or levels to relativities. The model keeps the curve, not last
  year's model.
- In a `SuperLSS`, each parameter follows its own curve. A cap on the mean reads
  a `SuperGLM`, or a `SuperLSS`'s mean; a cap on the scale reads a `SuperLSS`'s
  scale. Either reads a table.
- A spline is measured from its average over the rows being fitted, this year's
  curve and last year's alike. Levels are measured from the base level, and a
  level with no relativity given is left free, with a warning.

A cap that no curve meets is refused before the fit, with how far the closest one
misses, and so is a term last year's model does not have. This cap holds the
main curve alone; add `.with_interactions` to hold it
[across an interaction](#a-cap-against-last-year-in-every-slice).

### A cap against last year's interaction

An interaction takes the same cap, and follows last year's interaction of the
same two terms. Here the extra the model predicts for the young in powerful cars
may not move more than 10% from last year's:

```python
import superglm as sg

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

- The cap is on the interaction alone, whatever the two terms' own relativities
  do, and holds at every pair of values inside the fitted range.
- Last year's interaction is measured as this year's is printed: it averages 1.0
  over the rows being fitted along a spline or an ordered term, and is 1.0 at a
  factor's base level and outside a stretch.
- It may have other knots, other base levels, or its two terms in the other
  order. A pair of terms it does not cross and a stretch it is not on are refused
  before the fit, and so is a level of a spline's factor that it lacks. A pair of two
  factors' levels that it has no estimate for is left free, with a warning that names it.
- A level or a pair with no rows being fitted is 1.0, whatever last year's says.
- For two factors, `against=` also takes a table by pairs of levels, in the order
  of the two terms, such as `{("North", "diesel"): 1.15, ("South", "diesel"): 0.9}`.
  A pair with a base level is 1.0.

### A cap against last year in every slice

The two caps above hold the main curve and the interaction separately. Add
`.with_interactions` to hold their combined relativity in every slice (the curve
at one value of the other input). Here the age relativity in each area stays
within 10% of last year's age relativity in that area:

```python
import superglm as sg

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

- Last year's relativity in each slice is its main curve and its interaction
  together, or its main curve alone if it had no interaction there. Knots and
  base levels may differ between the two years.
- In each slice, a spline is measured from its average over this year's training
  rows, and a factor or ordered term from its base level. The cap holds the
  shape of age in each area, inside this year's fitted ranges, while each area's
  own relativity may move.
- Each input may be a spline, an ordered term or a factor, except two factors
  crossed. The interaction may sit on a stretch of either input.
- Where a level has no responses past some value, a cap with a floor keeps its
  curve near last year's there instead of holding it flat.

The fit refuses these cases and names what to change (dropping
`.with_interactions` is always an option):

- **Interactions with two other inputs, or two stretches of one other input.**
  Drop an interaction.
- **An interaction last year had that this model lacks.** Add the interaction.
- **Interactions declared differently in the two models** (such as a factor
  smooth or a numeric partner). Cross alike with a spline, an ordered term or a
  factor.
- **A level last year's interaction has no estimate for.** Give both models the
  same levels.
- **Two factors crossed.** Cap the term and the interaction separately against
  last year.
- **`against=` a table.** Pass a fitted model; a table gives one curve for every
  slice.
- **A ceiling alone on a factor crossed with a spline**, where a level has no
  responses past some value. Add a floor.

### A limit on the slope

`C.max_step(0.02, per=1)` lets the relativity change by at most 2% for each
unit of the input, up or down, everywhere on the curve:

```python
model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={"age": Spline(kind="cr", k=10, constraint=C.max_step(0.02, per=1))},
)
model.fit(df, y)

ages = pd.DataFrame({"age": np.arange(20.0, 81.0)})
prediction = model.predict(ages)
yearly = prediction[1:] / prediction[:-1]
yearly.min(), yearly.max()  # inside 0.98 and 1.02
```

The change compounds. Over ten years the relativity rises by a factor of at
most 1.22, which is 1.02 multiplied by itself ten times, and falls by a factor
of at least 0.82. In general, as the input rises by a distance `d`, the
relativity changes by a factor between `(1 - down) ** (d / per)` and
`(1 + up) ** (d / per)`.

`per` is a distance in the input's own units: `per=5` on an age in years is
five years, and `per=1000` on a weight in grams is a kilogram. It is not a step.
The limit holds at every point of the curve, so `C.max_step(0.10, per=5)` allows
a rise of 1.9% over one year, not 10% in one year and nothing for the next four.

```python
C.max_step(0.03, 0.01, per=1)  # up to 3% up and 1% down
C.increasing & C.max_step(0.02, per=1)
C.max_step(0.02, per=1).below(30)  # only up to 30
C.max_step(0.01, per=1).below(30) & C.max_step(0.03, per=1).above(30)
```

- `down` defaults to `up`. Both are fractions, `up > 0` and `0 < down < 1`.
- It works on `kind="cr"`, `"ps"` and `"bs"` of degree 1 or more, and beside
  every other fit-time rule.
- A term takes several if each has a stretch of its own and they do not
  overlap. On a spline of degree 1 a stretch costs every knot span it meets,
  because the slope cannot change inside a span.
- On an `OrderedCategorical`, `per=` needs the levels' numbers, given by
  `values={...}`. The limit then holds between any two levels, at the distance
  between their values; a merged group sits at the mean of its members'.
  Levels given by `order=` have no distances, so `per=` is refused there.
- A limit the fit stays inside changes nothing.
- The limit holds over the range the model was fitted on. Past it, a clipped
  curve is flat and a `cr` curve is a straight line, so the limit carries on.
  With `extrapolation="extend"`, a `ps` or `bs` curve runs on as its last
  polynomial piece, and the fit warns that the limit is not held there.
- It needs a log link, like a cap.
- On a cubic spline the limit bounds the coefficients of the slope, which is
  sufficient but not necessary, so the steepest point of a curve may stop
  slightly short of it.

### Ordered categoricals

Put the rules on the spline basis of an `OrderedCategorical`. Add a cap to
limit the relativity of every band against the base band, and `max_step` to
limit the step between neighbours:

```python
steps = C.increasing & C.cap(0.8, 1.25) & C.max_step(0.15)

model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={"band": OrderedCategorical(order=bands, basis=Spline(k=6, constraint=steps))},
)
model.fit(df, y)

ti = model.term_inference("band", with_se=False)
pd.Series(ti.relativity, index=ti.levels)
```

`C.max_step(up, down)` keeps every ratio between adjacent bands inside
`[1 - down, 1 + up]`. `C.max_step(0.15)` allows 15% up and 15% down. A
separate limit down, as in `C.max_step(0.15, 0.10)`, allows 15% up and 10%
down. Both are fractions, `up > 0` and `0 < down < 1`.

- `down` defaults to `up`. When `up` is 1 or more, give `down` explicitly:
  `C.max_step(1.0)` is refused, while `C.max_step(1.0, 0.5)` fits.
- A term takes one `max_step`, or several on stretches that do not overlap. A
  step is inside a stretch when both its levels are.
- Without `per=`, `max_step` is for ordered categoricals only. A spline has no
  levels to step between, so there it needs `per=`; see
  [A limit on the slope](#a-limit-on-the-slope).
- `max_step` needs a log link, like a cap.
- Shape rules and `flat` bind on the whole level axis, as stated under
  [Constraints on an `OrderedCategorical`](#constraints-on-an-orderedcategorical-bind-on-the-whole-level-axis).
- Caps and `max_step` bind at the levels.
- Stretch ends are level labels, inclusive, in level order. When the term uses
  a grouping, a group label names its group. For example,
  `C.increasing.above("36-45")` applies from the 36-45 band to the last.
- A cap or `max_step` together with special levels is refused. A special
  level is a free effect off the curve, so no level row can hold it.

### Caps on plain categoricals

A `Categorical` takes a cap and nothing else. Every level is held between
`lo` and `hi` against the base level:

```python
model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={"region": Categorical(constraint=C.cap(0.8, 1.25))},
)
model.fit(df, y)

ti = model.term_inference("region", with_se=False)
pd.Series(ti.relativity, index=ti.levels)
```

`cat("region", constraint=C.cap(0.8, 1.25))` is the same declaration in the
`terms=[...]` form:

```python
from superglm import cat

model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[cat("region", constraint=C.cap(0.8, 1.25))],
)
model.fit(df, y)
```

- A shape rule on a plain categorical is refused. Use an `OrderedCategorical`
  for a shape.
- A capped categorical needs `selection_penalty=0`, as every fit-time shape,
  cap and step limit does. A flat stretch alone is part of the basis and fits
  under a selection penalty.

### What the rules do not do

- A plain rule binds the main-effect curve only. In an interaction, the main
  effect times the interaction effect can move the wrong way or go past a cap.
  Add `.with_interactions` to hold the rule across the term's interactions too;
  see [A rule that reaches the interactions](#a-rule-that-reaches-the-interactions).
  To hold the interaction's own effect, whatever the main effects do, give the
  interaction [a rule of its own](specify-interactions.md#a-rule-on-an-interaction).
- Smoothing is chosen without the rules, then the model is refit with them.
  See [REML Semantics](#reml-semantics).
- A rule does not narrow the intervals. A term whose rule binds keeps the
  standard errors of the fit without the rule. See
  [QP-Backed Shape Fits](#qp-backed-shape-fits).
- `Constraint.postfit` takes only a single shape over the whole range.
  Combinations, stretches and caps are fit-time only.
- `Constraint.postfit` is applied after the fit on `SuperLSS` as on
  `SuperGLM`, by `apply_shape_postfit()`; see
  [Post-fit rules on a distributional model](#post-fit-rules-on-a-distributional-model).
- `fit_path()` does not enforce shapes, caps or step limits either. It warns
  once, naming every term whose rules it ignores, and fits those terms
  unconstrained; refit with `fit()` or `fit_reml()` to enforce the rules. The
  summary and `term_inference()` mark those rule lines `not enforced: fit_path`.
  A flat stretch is part of the term's basis, so it still holds on the path and
  is not named, unless it ends at a change point.
- A rule that ends at a [change point](#a-stretch-end-the-fit-finds) does not say
  that a change exists. The fit puts the point where the data suit it best,
  which can be an end of the range.

## A stretch end the fit finds

The rules above end a stretch at a number you type. When you do not know the
number, put `sg.change_point()` there and the fit finds it. Three uses are
common:

- **A turn.** The prediction falls and then rises: `C.decreasing.below(turn) &
  C.increasing.above(turn)`.
- **A bend.** The curve is an S: `C.convex.below(bend) & C.concave.above(bend)`.
- **A knee.** The prediction rises and then stays level:
  `C.increasing.below(knee) & C.flat.above(knee)`.

The examples below share a simulated book of 3,000 policies. Run this block
once; it replaces `df` and `y`. In it the prediction turns at age 45, bends at
value 25 and stops rising at mileage 15. It rises with density all the way.

```python
import numpy as np
import pandas as pd

import superglm as sg

C = sg.Constraint.fit

rng = np.random.default_rng(5)
n = 3_000
df = pd.DataFrame(
    {
        "age": rng.uniform(18.0, 84.0, n),
        "value": rng.uniform(5.0, 50.0, n),
        "mileage": rng.uniform(0.0, 30.0, n),
        "density": rng.uniform(0.0, 10.0, n),
    }
)
eta = (
    -1.2
    + 0.0006 * (df["age"] - 45.0) ** 2
    + 0.9 / (1.0 + np.exp(-(df["value"] - 25.0) / 4.0))
    + 0.06 * np.minimum(df["mileage"], 15.0)
    + 0.05 * df["density"]
)
y = rng.poisson(np.exp(eta)).astype(float)
```

### A turn

```python
import superglm as sg

turn = sg.change_point()
rules = C.decreasing.below(turn) & C.increasing.above(turn)

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[
        sg.s("age", kind="ps", knots=list(range(25, 81, 5)), constraint=rules),
        sg.s("value"),
        sg.s("mileage"),
        sg.s("density"),
    ],
)
model.fit_reml(df, y)

found = model.change_point(turn)
found.position  # 45.0
found.about_as_well  # (45.0, 50.0)
found.to_frame()  # one row for each position searched
```

`model.summary()` prints the rule with the position in it, and a paragraph
below the table:

> Change point on age: 45, the position that fits best of the 14 searched,
> from 18 to 84. Positions that fit about as well (within 3.84): 45, 50.
> Standard errors take the position as given and do not account for the
> search.

```{figure} ../images/change-points/turn.png
:alt: Two panels for a turn on age in a simulated book. Left, the fitted relativity falls to age 45 and rises after it, with a vertical line at 45 and ticks at 45 and 50. Right, how much worse each of the 14 positions fits than the best, with 45 and 50 under the line at 3.84.

Left: the fitted relativity, with a line at the position found and a tick at each
position that fits about as well. Right: how much worse each position fits than
the best. The ring marks the one used, and a triangle one that is off the chart.
```

Read the position and the list together. Here the data put the turn at 45, and
50 would do nearly as well.

### A bend

```python
import superglm as sg

bend = sg.change_point()
rules = C.convex.below(bend) & C.concave.above(bend)

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[
        sg.s("age"),
        sg.s("value", kind="ps", knots=list(range(10, 50, 5)), constraint=rules),
        sg.s("mileage"),
        sg.s("density"),
    ],
)
model.fit_reml(df, y)
print(" ".join(model.change_point(bend).sentences))
```

> Change point on value: 25, the position that fits best of the 10 searched,
> from 5.012 to 49.99. Positions that fit about as well (within 3.84): 20, 25,
> 30. Standard errors take the position as given and do not account for the
> search.

```{figure} ../images/change-points/bend.png
:alt: Two panels for a bend on value in a simulated book. Left, the fitted relativity is an S whose slope stops growing at 25, with a vertical line there and ticks at 20, 25 and 30. Right, how much worse each of the 10 positions fits than the best, with 20, 25 and 30 under the line at 3.84.

The curve speeds up to 25 and slows down from it. A bend is harder to place than
a turn, and three of the ten positions fit about as well.
```

### A knee

```python
import superglm as sg

knee = sg.change_point()
rules = C.increasing.below(knee) & C.flat.above(knee)

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[
        sg.s("age"),
        sg.s("value"),
        sg.s("mileage", kind="ps", knots=list(range(3, 30, 3)), constraint=rules),
        sg.s("density"),
    ],
)
model.fit_reml(df, y)
print(" ".join(model.change_point(knee).sentences))
```

> Change point on mileage: 18, of the 10 positions searched, from 3 to 29.98.
> 18 gives the longest level stretch within 3.84 of the best. The level
> stretch costs 3.5, against the same curve allowed to keep rising. Positions
> that fit about as well (within 3.84): 18, 21, 24, 27, 29.98. Standard errors
> take the position as given and do not account for the search.

```{figure} ../images/change-points/knee.png
:alt: Two panels for a knee on mileage in a simulated book. Left, the fitted relativity rises to 18 and is level from it, with a vertical line at 18 and ticks at 18, 21, 24, 27 and 30. Right, how much worse each of the 10 positions fits than the best: 18, 21, 24, 27 and 30 are under the line at 3.84, and 18, the lowest of them, is the one used.

The five positions under the line fit about as well. The knee takes the lowest
of them, which gives the longest level stretch.
```

A knee is placed differently from a turn, because the best fit cannot place it.
A curve that is level from 18 is also level from 21, so the best fit leans to
the latest position whatever the data say. The fit takes the earliest position
that fits about as well as the best instead. **That cut-off, 3.84, decides where
the knee lands.** A rule on one side only, such as `C.increasing.below(p)`, is
placed the same way: the longest rising stretch that fits about as well.

The last position is the highest mileage in the data, where the curve has no
level stretch at all. So the fit also finds out whether a level stretch suits
the data. The same rules on `density`, which rises all the way:

> Change point on density: 9.986, of the 10 positions searched, from 1 to
> 9.986. No level stretch is used: the shortest on offer, above 9, costs 89.3,
> more than the 3.84 allowed. The curve has this shape without the rules, so
> they change nothing. Positions that fit about as well (within 3.84): 9.986.
> Standard errors take the position as given and do not account for the
> search.

Even the shortest level stretch fits clearly worse, so none is used and density
keeps its effect.

### A jump or a kink the fit finds

[A jump or a kink](specify-features.md#a-jump-or-a-kink) of a spline takes a
change point too, as in `sg.s("age").jump(at=sg.change_point())`. What follows
holds for it, with these differences:

- **A jump is tried at every value of the column but the lowest.** A column of
  more than 256 values is cut into 256 bins, and the lowest value in each is
  tried.
- **A kink is tried at the spline's interior knots.** The spline follows a gentle
  corner by itself, so expect `the data do not locate it` unless the corner is
  sharp.
- **`within=` makes the search quicker.** A jump on an age column of 82 values is
  tried at 82 places; `within=(20, 35)` leaves 16.
- **A jump that fits about as well is within 7.35 of the best,** and a kink within
  3.84. Both are conventional cut-offs.
- **The place is found at the smoothing of the fit without it.** The model is then
  fitted as if you had typed the place.

### Which positions are searched

- **On a spline, its interior knots and the two ends of its range.** Give the
  term knots at the positions you would accept, with `knots=`. A smooth curve
  needs some room to bend, so a knee often lands one knot past a sharp corner.
- **On an `OrderedCategorical`, its levels.** Positions then read as levels:
  `decreasing.below('C') & increasing.above('C')`.
- **`sg.change_point(within=(30, 60))` keeps the search inside a range,** both
  ends included. On an ordered term the ends are levels: `within=("B", "E")`.
  See [below](#keeping-the-search-inside-a-range) for what it leaves out.
- **Every position is fitted.** With several change points in a model,
  every combination of positions is. More than 500 combinations is refused.
- **The term's other rules hold at every position.**
  `C.max_step(0.02, per=1) & C.decreasing.below(turn) & C.increasing.above(turn)`
  limits the slope wherever the turn lands.
- **Every position is compared at the same smoothing.** The fit chooses the
  smoothing first, without the rules that end at a change point. It chooses a
  negative binomial theta or a Tweedie power then too.
- **A tie goes to the lowest position,** and the summary names every position
  in the tie.

### When the point lands at an end

At an end of the range, the rule on the side with nothing left does nothing. So
the fit can also tell you that there is no turn, or no knee:

- **A turn at the lowest value** is a curve that only rises, and at the highest
  one that only falls. The summary says `The data put the change point at the
  end of the range (18), so the curve rises throughout.`
- **A bend at an end** is a curve that is only convex or only concave.
- **A knee at the highest value** is a curve that never becomes level. The
  summary says `No level stretch is used`, with what the shortest one would
  cost.
- **Two change points in one place** leave nothing between them. A curve that
  falls, is level and then rises can land on one point, where it only turns.

### Keeping the search inside a range

`within=` also keeps the search from the ends of the range, unless it reaches
them. A knee with `within=(6, 18)` must be level from 18 at the latest, and a
turn must fall up to 6 and rise from 18, whatever the data say. Use it where you
know the point lies inside.

`fit_reml()` then chooses the smoothing with the shortest level stretch that
`within=` allows in place, as it does for a level stretch you type. It cannot do
that for a turn or a bend. Where the data put one outside `within=`, the
smoothing can leave the curve no room to turn, and the input little or no
effect. The fit warns when that may have happened, and the summary says how much
better the end of the range fits. Widen `within=`, or drop the rules.

### Positions that fit about as well

A position is on the list when its fit is within 3.84 of the best. The number
compared is the deviance plus the smoothing penalty, divided by the dispersion.
3.84 is a conventional cut-off, and it carries no promise of how often the list
holds the true position. The list describes the search. It does not say that a
change exists.

- **A short list** says the data place the point well.
- **A list with a gap,** such as 29, 34 and 73, says two parts of the range
  compete. Plot the term before you use it.
- **"The data do not locate it"** says every position fits about as well. The
  position used is then close to arbitrary.
- **"It is the lowest position searched"** says the point may be outside the
  range you searched.
- **"The data put the change point at the end of the range"** says the data do
  not need the point.

`found.to_frame()` holds the comparison for every position, and
`found.to_dict()` the same for a chart.

### Standard errors

Standard errors take the position as given. They do not account for the search,
so do not lean on them near the change point.

A found level stretch and a typed one can report different errors. A typed one
is built into the term, so the error there counts it as known. Of a found one,
only the part that every position shares is built in: with `within=(6, 18)`, a
knee is level from 18 wherever it lands. On the rest, the error is that of the
fit without the rule, which is wider. With no part shared, as when the end of
the range is searched, that is the whole stretch. The predictions do not depend
on which is reported.

`sandwich_covariance()` is not available where a rule binds. A turn or a bend
nearly always binds, found or typed.

### Refits, folds, copies and saved models

- **Every fit searches again.** So does each cross-validation fold, each clone
  and each refit in the editor. To keep a position, type it.
- **Typing the position found can change the model a little.** Typed rules also
  hold in the fits that choose theta or the power, and a typed level stretch
  holds while `fit_reml()` chooses the smoothing. A position at an end cannot be
  typed: write the rule that is left, such as `C.increasing`.
- **A saved model keeps its positions.** In a new process,
  `loaded.change_points[0].position` reads the first one.
- **A repair or an edit after the fit keeps the position.** The summary then
  says the search ran before the change.

### What it costs

Each position takes one more fit, at smoothing already chosen. One change point
on a term with 12 knots adds 14 fits. Two on the same term add about 105.
`within=` cuts the positions, and adds a fit for each end it leaves out.
Cross-validation multiplies this by the number of folds. In a `SuperGLM` most of
these fits are quick: they start from the fit without the rules, and end once
the numbers they are compared on are settled.

### On a distributional model

A [`SuperLSS`](fit-a-distributional-model.md) term takes a change point on any
parameter. Use the same one on two parameters of one input, and both turn at the
same place. Here the mean amount and its spread do:

```python
import superglm as sg

rng = np.random.default_rng(6)
gap = (df["age"] - 45.0) ** 2
mean, cv = np.exp(3.0 + 0.0006 * gap), np.exp(-0.9 + 0.0003 * gap)
amount = rng.gamma(1.0 / cv**2, mean * cv**2)

turn = sg.change_point()
rules = C.decreasing.below(turn) & C.increasing.above(turn)
age = sg.s("age", kind="ps", knots=list(range(25, 81, 5)), constraint=rules)

family = sg.GammaLS()
model = sg.SuperLSS(family, family.mean(age, "mileage"), family.scale(age))
model.fit_reml(df, amount)

print(" ".join(model.change_point(turn).sentences))
```

> Change point on mean:age and scale:age: 45, the position that fits best of
> the 14 searched, from 18 to 84. Positions that fit about as well (within
> 3.84): 45, 50. Standard errors take the position as given and do not account
> for the search.

This page holds for a `SuperLSS` model too, with these differences:

- **The paragraph is in the `note` column of `summary()`,** after the term's
  rules, and in `diagnose()`. Terms carry their parameter's name.
- **A shared change point is tried at the knots both terms have.**
- **The number compared is minus twice the log-likelihood plus the smoothing
  penalty.** The `deviance` column of `found.to_frame()` is minus twice the
  log-likelihood.
- **Standard errors are those of the fit without the rules.** A level stretch
  you type is in that fit too.
- **A rule its term cannot hold is refused.** Where `SuperLSS` would warn and
  fit the term without a typed rule, it refuses one that ends at a change point
  or sits beside a jump or a kink.

### What is refused

| You wrote | Do this instead |
|---|---|
| A change point with fewer than two positions to search | Widen `within=`, give the term more knots, or type the position |
| More than 500 combinations of positions | Narrow the change points with `within=` |
| One change point on two inputs | Declare one change point for each |
| `C.increasing.below(p) & C.increasing.above(p)` | Write `C.increasing` |
| A jump or a kink to find, with `fit_ncv()` or a selection penalty | Type the place |
| A level stretch that ends at a change point, with `.with_interactions` | Type the position, or drop `.with_interactions` |
| A change point at the end of a `max_step`, as in `C.max_step(0.02, per=1).below(p)` | Type the position, or limit the whole curve |
| One change point on two `SuperLSS` parameters whose terms share no knot inside the range | Give both terms the same knots, or declare a change point for each |

`fit_path()` searches for nothing. It warns and leaves out the rules that end at
a change point.

If no position can be fitted, the model is fitted without those rules. A
`ShapeConstraintIgnoredWarning` and the summary both say so. A level stretch
that every position shares stays, and both say that too.

Comparing every position matters: in a least-squares version of the bend the
comparison has several low points, and a search that stops at the first can
miss the best (Feng, Chen, Han, Carroll and Samworth, arXiv:2107.07257, Figure
4). The same paper leaves inference for the position to future work. Finding
where a curve leaves its baseline level is known as threshold estimation
(Mallik, Sen, Banerjee and Michailidis, arXiv:1106.1916).

## A rule that reaches the interactions

A plain rule binds the main-effect curve only. Suppose `BonusMalus` must rise
in every area and at every driver age, and the model also has interactions
between `BonusMalus` and `Area` and between `BonusMalus` and `DrivAge`. With
`Constraint.fit.increasing`, the main effect of `BonusMalus` rises, while an
interaction can still let one area's curve fall.

Add `.with_interactions` to hold the rule on the term and all of its
interactions together:

```python
import superglm as sg

C = sg.Constraint.fit
bonus = sg.s("BonusMalus", constraint=C.increasing.with_interactions)

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[
        bonus,
        sg.s("DrivAge"),
        sg.cat("Area"),
        sg.ti("BonusMalus", "DrivAge"),
        sg.interaction(sg.SplineCategorical("BonusMalus", "Area")),
    ],
)
model.fit_reml(df, y)
```

To combine two rules, wrap them in parentheses before `.with_interactions`:

```python
import superglm as sg

C = sg.Constraint.fit
bonus = sg.s("BonusMalus", constraint=(C.increasing & C.concave).with_interactions)

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[
        bonus,
        sg.cat("Area"),
        sg.interaction(sg.SplineCategorical("BonusMalus", "Area")),
    ],
)
model.fit_reml(df, y)
```

Every rule on a term reaches its interactions together or not at all; writing
`C.increasing.with_interactions & C.concave` is refused. `.with_interactions`
works on every `Constraint.fit` rule (direction, curvature, flat stretches,
caps, step limits and rules on a stretch) and is fit-time only;
`Constraint.postfit` refuses it. A reaching rule on a term with no interaction
fits as the plain rule does.

An interaction [on part of the term](specify-interactions.md#an-interaction-on-part-of-a-term)
is held too. Here each area has its own curve below 100 and none from 100 up, and
every area's prediction rises with `BonusMalus` below 100, at 100 and past it:

```python
import superglm as sg

C = sg.Constraint.fit
bonus = sg.s("BonusMalus", constraint=C.increasing.with_interactions)
area = sg.cat("Area")

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[bonus, area, sg.interaction(bonus.below(100), area)],
)
model.fit_reml(df, y)
```

The rule may end at [a place the fit finds](#a-stretch-end-the-fit-finds). Each
place is tried with the rule held in every area and at every value of the other
inputs. Here every area's prediction falls to one age and rises after it, the
same age in all of them:

```python
import superglm as sg

C = sg.Constraint.fit
turn = sg.change_point()
rules = C.decreasing.below(turn) & C.increasing.above(turn)
age = sg.s("DrivAge", constraint=rules.with_interactions)
area = sg.cat("Area")

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[age, area, sg.interaction(age, area)],
)
model.fit_reml(df, y)
model.change_point(turn).position
```

The term may also have [a jump or a kink](specify-features.md#a-jump-or-a-kink),
typed or found. An interaction reads the curve without it, so it is the same in
every area, and the rule holds across it in each:

```python
import superglm as sg

C = sg.Constraint.fit
bonus = sg.s("BonusMalus", constraint=C.increasing.with_interactions).jump(at=100)
area = sg.cat("Area")

model = sg.SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[bonus, area, sg.interaction(bonus, area)],
)
model.fit_reml(df, y)
```

### What it promises

Holding every other input and any offset fixed, the prediction keeps the rule
as this term moves, on the linear-predictor scale, at every value of each
partner and at every level, inside the ranges the model was fitted on. Except
for a cap with `against=`, the term's own curve keeps the rule too. The
guarantee covers the term and all of its interactions together; no single
interaction is forced to keep the rule on its own.

- For a cap, holding the partners fixed keeps every point of the term inside
  the cap relative to its usual reference (the base level for a categorical or
  ordered categorical, the training average for a spline). With
  `C.cap(0.8, 1.25).with_interactions` on `Area`, every area stays between 0.8
  and 1.25 times the base area at every value of the other inputs. With
  `against=`, each slice is held around
  [last year's slice](#a-cap-against-last-year-in-every-slice) instead. The
  term's own curve follows last year's curve in this year's base level, or the
  average across a spline or ordered partner, so last year may use another base
  level.
- For `max_step` on an ordered categorical, adjacent levels stay within the
  step limit at every value of the partners. With `per=` on a curve, every
  slice keeps to the slope limit.
- A reaching flat stretch is flat in every slice, because it sits in the
  interaction bases as well as the term's basis.
- The guarantee covers the fitted ranges only. With `extrapolation="extend"` on
  the ruled term or a spline partner, the fit warns that the rule is not held
  past the fitted range; use `extrapolation="clip"` to stay inside it. Under
  clipping, a direction rule continues into the flat tail, while a curvature
  rule and a cap with `against=` stop at this year's fitted range. For a capped
  categorical with a numeric slope per level, the cap holds on the numeric
  input's training range and the fit warns that each level's line continues past
  it.

### What changes in the fit

Adding `.with_interactions` draws the term's interactions on the term's own
basis and knots (one on a stretch of the term keeps knots of its own), and
switches a spline partner to a non-negative basis too. For a default `cr`
spline, that changes the interaction's knots and penalty, so the fit can change
even where the rule does not bind, and there is no bound on how much. A model
without `.with_interactions` is unchanged.

Where the partners are categoricals, or numeric inputs with a slope per level,
the added rows are exact (except where a level's curve is held over a range
with no claims). Across a spline partner, the rule reads the interaction inside
the partner's range, or inside the stretch the interaction is on, and holds on
the safe side, a little more tightly than it needs to. A direction rule on a
spline can also bind slightly before a slice turns, as it does on a main effect.
A cap that reaches is read on fewer knot intervals than the term's own, at least
12 along each input, and a step limit that reaches on at least 12 along a spline
partner, so it can act a few percent before a slice that bends near it.

### What the summary prints

In `SuperGLM`, `summary()` prints a reaching rule above its term and marks each
interaction it holds:

```text
  mono=increasing.with_interactions together with BonusMalus:DrivAge and
    BonusMalus:Area (qp, 741 checkpoints)
...
  mono=held with BonusMalus: increasing
```

When two parents hold the same interaction, both appear separated by a
semicolon, as in `mono=held with BonusMalus: increasing; held with Area:
cap(0.8, 1.25)`.

Checkpoints are the inequality rows the fit held: the term's own rows together
with the same rule at every combination of its partners. They multiply across
partners, while a flat stretch has none because it sits in the basis.

After `fit_path()`, both lines end with `(not enforced: fit_path)`, or
`(not enforced: fit_path; a flat stretch still holds)` for a mix of a flat
stretch and other rules; a reach that is only a flat stretch holds on the path
too and carries no mark. A split tensor (`decompose=True`) under a reaching
flat stretch also prints `no bilinear part: the flat stretch of <term> leaves
no line to form it`. The same reach details appear in
`summary().to_dict()["rule_reach"]`, `term_inference(name).monotone_reaches` on
the term, and `term_inference(interaction_name).monotone` on each held
interaction.

### Limits and refusals

The fit refuses combinations that its rows cannot guarantee, raising a
`ValueError` that says what to change:

- **A term crossed with itself.** Moving the term moves both margins at once,
  while the rows hold one margin with the other fixed. Drop the interaction, or
  drop `.with_interactions`.
- **A factor smooth (`FactorSmooth`).** A factor smooth draws its curves on its
  own basis without rule rows. Declare a curve per level (`SplineCategorical`)
  for the rule to reach, or drop `.with_interactions`.
- **A polynomial per level (`PolynomialCategorical`).** No bounds are supplied
  for this representation. Give the numeric parent a spline
  (`Spline(kind="cr")`, `"ps"` or `"bs"`) so the interaction is a curve per
  level, or drop `.with_interactions`.
- **The term's own knots set in the interaction.** A tensor that sets `n_knots`
  for the ruled term does not share the term's knots. Drop `n_knots` for that
  term in the interaction, or give the term that knot count.
- **A `cr_cardinal` partner.** Its basis functions can go negative, so rows at
  its coefficients do not hold the rule between knots. Give the partner
  `kind="cr"`, `"ps"` or `"bs"`, or drop `.with_interactions`.
- **A custom spline class on the ruled term or a partner.** Only the package's
  own spline classes are known to share one basis and non-negative weights. Use
  `Spline(kind="cr")`, `"ps"` or `"bs"`, or drop `.with_interactions`.
- **A flat stretch that leaves an interaction on part of the term nothing to
  fit.** Raise `k` on the term, or narrow the flat stretch.

If the ruled column also feeds the model's offset, the rule holds with the
offset fixed, not across changes to the offset.

### Reaching interactions in `SuperLSS`

In `SuperLSS`, `.with_interactions` holds inside the parameter predictor where
the term is declared, without affecting a term of the same name on another
parameter.

- A cap or a step limit needs a log link on that parameter. On a link that adds
  rather than multiplies, `SuperLSS` drops the cap or step limit with
  `ShapeConstraintIgnoredWarning`, from both the term and its interactions,
  while any other rules on that term still reach them.
- A rule the term itself cannot take as written is dropped from the term and
  its interactions with `ShapeConstraintIgnoredWarning`. An interaction the
  rule cannot reach is refused with `ValueError`, as in `SuperGLM`.
- The `SuperLSS` summary prints the same reaching text in the `note` column
  (without `qp`), ending with `(could not be applied)` on both the term and its
  interactions if the constrained refit could not start. `diagnose()` reports
  the binding checkpoints and the largest change along the curve together with
  its interactions, and notes a reaching flat stretch too.
- In the model editor, hand edits of a `SuperLSS` term stay inside its reaching
  rules with the interactions left where the fit put them; an edit the rules
  leave no room for is refused with a message. `SuperGLM` hand edits are not
  held to any rule.

## Rules On A Distributional Model

`SuperLSS` enforces `Constraint.fit` rules on a term of any parameter, so a
monotone rating factor can sit in the mean of a Tweedie, negative binomial or
gamma model:

```python
from superglm import Constraint, TweedieLSS, SuperLSS, s

family = TweedieLSS()
model = SuperLSS(
    family,
    family.mu(s("BonusMalus", kind="cr", k=8, constraint=Constraint.fit.increasing)),
    family.phi(),
    family.p(),
)
model.fit_reml(X, y)
```

The fit works in two steps, as `SuperGLM` does:

1. The smoothing search runs without the rules.
2. The coefficients are refitted at that smoothing with the rules, together
   across every parameter, from a start that meets them. If the fit without
   the rules already obeys every rule, nothing is refitted and the fit is that
   fit.

What you can rely on:

- The curve meets every rule at every point, not only at the rows of the data.
- Standard errors, bands and posterior draws use the covariance of the fit
  without the rules, at the same smoothing, around the ruled curve. Where a
  rule binds is itself estimated from the data, so a covariance that treats the
  binding checkpoints as known gives intervals that are too narrow. See
  [What the intervals of a ruled term mean](#what-the-intervals-of-a-ruled-term-mean).
- Effective degrees of freedom treat the rules that bind as fixed: a term held
  flat counts as no free parameters.
- `covariance="corrected"` needs a fit free of its rules, so on a fit with a
  binding rule it returns the fixed covariance and says so.
- `diagnose()` says what each rule did, one sentence per constrained term: how
  many checkpoints along the curve bind, and the largest change from the fit
  without the rule.
- A refit that does not converge is returned and disclosed, never refused.
- A rule the term cannot state as rows, or one that cannot be applied as
  written, warns with `ShapeConstraintIgnoredWarning` and the term is fitted
  unconstrained.

A stretch can end where the fit finds it: see [A stretch end the fit finds, on a
distributional model](#on-a-distributional-model).

What it does not do yet: choose the smoothing under the rules. The smoothing
is the unconstrained one, so a rule that binds hard leaves a curve a little
smoother or rougher than the best one under that rule. The editor does not
show which rules bind.

### Editing a constrained SuperLSS term

The model editor names each term's rules in the term bar, such as
**rule increasing**, on every parameter. Every edit of a SuperLSS term with
`Constraint.fit` rules keeps to them: after a drag, a handle move, a menu
action or a reset of part of the curve, the whole curve moves to the nearest
curve the rules allow. Nearest is measured in the exposure-weighted least
squares the editor writes every edit with, among the curves the term's basis
draws with coefficients that meet the fit's own rows. That curve is the one
the exported model takes, and Undo puts back the curve from before the edit.
An edit the rules already allow, such as raising the whole curve, is kept as
drawn. An edit the rules take back entirely, such as raising a level that
already sits at its cap, records nothing and says why. On a term with levels,
the base stays where it is unless the edit moves it. On a categorical term the
other levels an edit does not touch stay too, so a level pushed past its cap
stops at the cap; an edit of the base moves only the levels whose cap it
pushes them past, as little as the rule needs. An ordered term draws a smooth
curve through its levels, which cannot move one level alone, so there the
levels an edit does not touch follow the nearest curve, as they do on an
ordered term without a rule. A theta term draws the overdispersion 1/θ, so
its rules are named on 1/θ: `decreasing` on θ reads **rule increasing**, and
`cap(0.7, 1.5)` reads **rule cap(0.667, 1.43)**. A rule holds on the log
scale, where log(1/θ) is −log θ, so a curvature swaps as a direction does:
`concave` on θ reads **rule convex**. A term with a rule
takes no shaped range.

A `SuperGLM` term names its rules the same way, but its hand edits are not
held to them, so check the curve after an edit.

### Post-fit rules on a distributional model

A `Constraint.postfit` rule means the same on `SuperLSS` as on `SuperGLM`
(see [Post-Fit Repair](#post-fit-repair)), for a term of any parameter. The
term is fitted without the rule, and `apply_shape_postfit()` repairs it:

```python
from superglm import Constraint, GammaLS, SuperLSS, s

family = GammaLS()
model = SuperLSS(
    family,
    family.mean(s("DrivAge", kind="bs", k=8, constraint=Constraint.postfit.increasing)),
    family.scale(),
)
model.fit_reml(X, y)
model.apply_shape_postfit()
```

The repair is SuperGLM's: the curve is replaced by the closest curve in the
term's own basis, on its parameter's link scale, that has the shape everywhere
on the fitted range. "Closest" is measured as the fit scores a change to the
term: how far it raises the fit's penalized objective, to second order, with
every other term and parameter held and the parameter's intercept free. The
second order is taken where the coefficients are: on a fitted model, from the
fit's own curvature; after a hand edit, from the curvature at the edit, formed
as the fit forms its own, as SuperGLM's follows the edit's working weights.
The basis keeps the fit's centring, so the term's mean over the training rows
does not move. The parameter's intercept is then re-estimated on the joint
likelihood, with every term and every other parameter held.

When repairs change more than one parameter, their intercepts are re-estimated
together with all repaired curves held. A later parameter's repair can move an
earlier parameter's conditional optimum. If the intercepts do not settle, the
last valid repair is returned with a warning.

The penalized objective is the negative log-likelihood plus the fit's
smoothing penalty, at the fit's smoothing parameters. Far from the fit, as
after a large edit, the closest curve can score worse on it than dropping the
term. The repair then goes on, as on SuperGLM, to the curve with the shape that
minimises the penalized objective itself, by iteratively re-weighted cone
projection, re-estimating the intercept at each step. Dropping the term always
has the shape, so that curve is never worse. It is the curve the rule allows
that fits best, so an edit the closest curve could not keep is not kept.
When the search stops short with a curve still worse than with the term
dropped, the term is published flat, as on `SuperGLM`: its curve is zero, and
the parameter's intercept is re-estimated without it. A `RuntimeWarning` names
the term, and `diagnose()` reports it as published flat. Fit the rule instead
(`Constraint.fit`), which chooses the smoothing under the rule and finds the
constrained optimum. Three repairs are refused, and nothing changes: one that
leaves a training row without valid parameters even after the intercept is
re-estimated, one where even the term dropped leaves the intercept with no
estimate, and one whose curve the repairer cannot certify to obey the rule.

What you get afterwards:

- Predictions, term curves, `coef_` and rating tables follow the repaired
  curve. `result_` and the covariance still describe the fit.
- A repaired term keeps its effective degrees of freedom. Its standard
  errors, bands and test are withheld, as on `SuperGLM`, and say so with
  `ShapeRepairedWarning`. `summary()` shows NaN for them and a note, and so
  does the intercept row of the term's parameter, which the repair
  re-estimated. In the editor the term has no band. An editor session open
  on the model sees the repair at its next action (an edit, Undo, Redo, or the
  page asking for its state): it shows the repaired curve, edits already made
  carry over onto it as the same changes, Undo and Redo included, and its
  cross-validation and final-fit results are marked as made on an earlier
  version. A refit of the model in place is followed the same way. When the
  refit moved a term's grid, the edits cannot carry over: the session starts
  again on the refitted model and says so, in a warning and on the page.
- Standard errors that read the whole covariance (`predict_link(se_fit=True)`,
  posterior draws and bounds) warn that the covariance is the fit's from before
  the repair.
- `diagnose()` reports each repair, its size and the intercept's shift. It also
  names each post-fit rule that is still to apply, or that the fitted curve
  already obeys, and warns when a repaired curve has been edited so that it
  breaks its rule again. The rating table payload carries the same notes.
- A term that already obeys its rule is left as it is, so a second call changes
  nothing. A term edited after its repair so that it breaks the rule again is
  repaired again, and the new repair replaces the old one. The repair needs the
  fit's rows (`retain_rows=True`, the default); a restored model takes the
  frame it was fitted on as `apply_shape_postfit(X)`.

Fit-time and post-fit rules combine on `SuperLSS` as they do on `SuperGLM`.
On one term they cannot: `Constraint.postfit` refuses a combination. On
different terms of one model, the fit-time rules are enforced inside the fit
and the post-fit rules are repaired afterwards.

The two models differ in what they recompute after a repair. `SuperGLM`
recomputes its working weights, effective degrees of freedom, covariance and
scale at the repaired coefficients, so the other terms' standard errors move.
`SuperLSS` keeps the fit's covariance and degrees of freedom, as it does after
a hand edit: the other terms' standard errors are those of the fit before the
repair, and `ShapeRepairedWarning` says so wherever they are quoted.

A repair can stop before it has proved its curve the closest one, on both
models. When a term's derivative has its lowest point inside a knot span, the
repair checks more points of the span to narrow the gap between the curve it
holds and the closest one, and on some curves it stops with the gap open. The
curve it publishes still obeys the rule everywhere, and a `RuntimeWarning`
says it may not be the closest one and bounds how much farther from the fit it
is. A step spline's monotone repair and a piecewise-linear spline's convex or
concave repair are one solve each. If that solve does not certify the closest
curve, it publishes a feasible curve and discloses its distance bound too. A
public repairer called without a metric on a grid with fewer points than
coefficients warns that its regularized projection may not be the closest
curve in the original grid metric. Prefer
`Constraint.fit` where you need the fit itself to obey the rule.

## Linear Predictor Semantics

Solver-backed shape constraints are enforced on the spline term's contribution
to the linear predictor `eta = X beta`.

That matters when the model uses a non-identity link:

- monotone direction is specified on the linear predictor scale
- convex/concave are also specified on the linear predictor scale
- do not assume response-scale curvature matches unless the inverse link
  preserves that shape

For common log-link pricing models, monotone direction carries through to the
mean because the inverse link is increasing, but curvature is still best
interpreted on the linear predictor / relativity scale.

## Engine Selection

`Constraint.fit.*` fits on the constrained QP for every spline kind:

| Feature spec | Fit-time kinds | Engine | Notes |
|---|---|---|---|
| `PSpline(...)` | increasing/decreasing at supported degrees; convex/concave only when `degree <= 3` | QP | the same rows as `BSplineSmooth`, with the P-spline difference penalty |
| `BSplineSmooth(...)` | increasing/decreasing at supported degrees; convex/concave only when `degree <= 3` | QP | constrained solve on the B-spline smooth basis |
| `CubicRegressionSpline(...)` | increasing/decreasing/convex/concave | QP | inherently cubic; knot-spacing-aware constraints on the natural cubic regression spline basis |

Specifically:

- `PSpline(..., constraint=Constraint.fit.*)` uses QP
- `BSplineSmooth(..., constraint=Constraint.fit.*)` uses QP
- `CubicRegressionSpline(..., constraint=Constraint.fit.*)` uses QP
- `Spline(..., constraint=Constraint.fit.*)` with no `kind` is a cubic
  regression spline, so it uses QP.

On the QP a monotone P-spline holds the first differences of its B-spline
coefficients to one sign. By de Boor's derivative formula the curve's slope is
a non-negative combination of those differences, so the curve is monotone
everywhere on the knot range, not only at the data.

The rule is sufficient, not necessary. A cubic can be monotone while one of its
coefficient differences has the wrong sign, and a fit-time direction rule never
reaches such a curve. A cubic regression spline gets the same rule, on the
B-spline coefficients of its natural cubic. mgcv's `mono.con` likewise uses
linear conditions sufficient for monotonicity (Wood, "Monotonic smoothing
splines fitted by cross validation", *SIAM J. Sci. Comput.* 15(5), 1994). So a
fitted monotone curve is the best one in a smaller set than all monotone
curves, and where the best monotone curve is nearly flat over a stretch the two
can differ. On 21,000 freMTPL2 policies, a seven-knot increasing BonusMalus
curve predicted up to 6.5% away from the best increasing curve on the same knots
and penalty. More knots narrow the gap, because finer coefficients follow the
curve more closely. Fit-time convexity and concavity on a cubic have no such
gap: the second derivative is piecewise linear, so the signs of its
coefficients are exact. A cap on a curve that is not monotone over the whole
range has the same kind of gap (see the cap rules above).

Fit-time convexity and concavity use an exact coefficient-space curvature
characterization only for splines of degree three or lower. Consequently,
`PSpline` and `BSplineSmooth` with `degree > 3` still support fit-time
increasing/decreasing constraints, but not `Constraint.fit.convex` or
`Constraint.fit.concave`. `CubicRegressionSpline` is always degree three.
This restriction does not apply to the separate `Constraint.postfit.*` repair
workflow.

### Models fitted on SCOP

Releases up to 0.41.0 fitted a shape-constrained `PSpline` on SCOP, the shape
constrained P-spline reparameterization of Pya and Wood (2015). That engine is
retired:

- A `PSpline`, or a `Spline(kind="ps")`, declared with a `Constraint.fit.*`
  and no `shape_engine` (the code 0.41.0 ran) now fits on the QP with no
  warning. Its curve and smoothing parameter differ from those 0.41.0 gave.
- `shape_engine="scop"` is still accepted. It warns that SCOP is retired and
  fits the constraint on the QP, so the fitted curve and its smoothing
  parameter differ from those 0.41.0 gave. Drop the argument to silence the
  warning.
- A model saved with a SCOP term still loads, predicts, summarizes and exports
  as it was saved.
- Refitting such a model fits the term on the QP and warns once; a model
  refitted and saved again no longer warns. A spline declared with no kind
  beside a SCOP term (0.41.0 fitted it as `ps` on SCOP) refits as the `cr` it
  declares, with the same warning.

## QP-Backed Shape Fits

QP-backed fitting is what every constrained spline gets: `PSpline`,
`BSplineSmooth` and `CubicRegressionSpline`.

```python
from superglm import BSplineSmooth, Constraint, CubicRegressionSpline, SuperGLM

model = SuperGLM(
    family="gaussian",
    selection_penalty=0.0,
    features={
        "x1": BSplineSmooth(
            n_knots=8,
            degree=3,
            constraint=Constraint.fit.convex,
        ),
        "x2": CubicRegressionSpline(
            n_knots=8,
            constraint=Constraint.fit.concave,
        ),
    },
)
model.fit(df, y)
```

This keeps the monotone / curvature constraint in the actual optimization
problem rather than applying an after-the-fact repair.

A QP-backed fit counts its parameters on its *active face*: the coefficient
directions left free by the constraint rows that bind at the fit. Effective
degrees of freedom, leverage, the Pearson scale and AIC/BIC come from the fit
on that face (Meyer and Woodroofe 2000; Tibshirani and Taylor, "Degrees of
freedom in lasso problems", *Annals of Statistics* 40(2), 2012, Theorem 3).

- A term the constraint holds flat counts as no free parameters.
- Under `fit_reml()`, the published scale is still the REML estimate, which
  does not read the face.
- The editor's **Free levels** comparison moves the curve along the face when
  it asks how a level's data pull on it, so a level the rule holds flat does
  not move with its data.

The coefficient covariance does not come from the face.

### What the intervals of a ruled term mean

Standard errors, pointwise intervals, simultaneous bands and posterior draws
of a fit whose rule binds use the covariance the fit has with no constraint
row held, at the same smoothing parameters. They are drawn around the ruled
curve. `SuperGLM` and `SuperLSS` do the same.

- **Why not the face.** Which rows bind is estimated from the data. A
  covariance that treats them as known is conditional on that estimate, and
  its intervals cover the true curve too rarely (Wood, "Shape constrained
  additive smooth models", *Statistical Modelling* 26(4), 2026, section 5.1).
  In simulation, where a rule that held for the true curve bound in the fit,
  nominal 95% pointwise intervals from the face covered 92% of the curve, and
  39% to 75% of it at the points the rule held when the true curve was
  strictly increasing. Intervals from the covariance with no row held covered
  96% and 71% to 96%.
- **What you get.** Intervals that cover at least as often as those of the
  fit without the rule. Where a rule binds they are wider than they need to
  be: the rule moves the curve but is not credited with any precision.
- **A term held flat, or held on a cap,** keeps the interval width of the fit
  without the rule. Its interval is not zero-width.
- **The limits need not obey the rule.** The lower limit of an increasing
  curve can dip. The fitted curve always obeys the rule.
- **A rule the data contradict.** The curve is the best one that obeys the
  rule, and the interval is centred on it, so it can miss a true curve that
  breaks the rule.
- **Term tests are conservative.** The chi-square test of a ruled term in
  `summary()` (`SuperGLM`) and in `term_test()` and `summary()` (`SuperLSS`)
  reads this covariance with the reference degrees of freedom of the face, so
  where a rule binds it rejects a term with no effect less often than its
  level says. In simulation with a flat true curve, among fits where the rule
  bound, the 5% test rejected 1.6% of `SuperGLM` Poisson fits and 0.9% of
  `SuperLSS` Gamma fits, against 2.6% and 2.4% with the face's covariance.

Releases up to 0.43.0 reported the covariance on the active face, with
zero-width intervals along a term held flat. A model saved by one of them
keeps that covariance in every standard error, interval, band, prediction
error and rating table it reports, and a `SuperLSS` model's `diagnose()`
says so; refit it to get the intervals described here.

## REML Semantics

Shape-constrained splines work with `fit_reml()`:

| `fit_reml()` with fixed lambdas | `fit_reml()` with automatic lambda estimation |
|---|---|
| supported within the degree limits above | unconstrained REML followed by a constrained refit |

Automatic lambda estimation is not exact joint constrained REML: it estimates
the lambdas from an unconstrained REML pass and then refits with the shape
constraints at those lambdas. Combined rules, stretches, caps and step limits
take the same route. REML chooses the smoothing without the shapes, caps and step
limits, then the model is refit with them at those smoothing parameters. A flat
stretch is part of the term's basis, so REML already holds it.

### With a random effect

A shape constraint and a `RandomEffect` can share a model:

```python
from superglm import Constraint, PSpline, RandomEffect, SuperGLM

model = SuperGLM(
    family="gaussian",
    features={
        "x": PSpline(n_knots=10, constraint=Constraint.fit.increasing),
        "region": RandomEffect(),
    },
)
model.fit_reml(df, y)
```

Nothing special is being done here. To the extended Fellner–Schall update a
variance component and a smoothing parameter are the same object — Fellner's
original 1986 case was a penalty assembled from identity blocks, which is what
a random effect contributes — so the credibility shrinkage is estimated by the
same iteration that picks the smoothing parameters. This is a shape-constrained
additive *mixed* model in the sense of Pya Arnqvist (2024), §3.

Two properties worth knowing. On a truth that already obeys the constraint the
constrained fit reproduces the unconstrained one, variance component included:
a shape constraint that does not bind does not perturb the credibility
estimate. And when it does bind, the constraint is honoured on the term itself,
not on predictions — `predict()` adds the level effect, so predicted values are
not monotone in `x` and are not supposed to be. Read the term's own curve via
`plot_data()` to check the shape.

## Current Guard Rails

These combinations are intentionally guarded:

- fit-time shapes, caps and step limits, including caps on a `Categorical`,
  with `selection_penalty > 0` (a term whose only rules are flat stretches fits
  under a selection penalty)
- fit-time shape constraints with `select=True`
- `kind="ns"` fit-time shape constraints
- `Constraint.fit.convex` or `Constraint.fit.concave` on a `PSpline` or
  `BSplineSmooth` with `degree > 3`
- a direction rule on a stretch, such as `C.increasing.below(5)`, on a spline
  of degree 1
- a curvature rule on a stretch, such as `C.convex.above(5)`, on a spline of
  degree 2 or less
- `Constraint.fit.cap` or `Constraint.fit.max_step` under any link but log
- `Constraint.fit.cap` or `Constraint.fit.max_step` on an `OrderedCategorical`
  with special levels
- `Constraint.fit.max_step` on a spline term without `per=`, or with it on a
  spline of degree 0
- `Constraint.fit.max_step` with `per=` on an `OrderedCategorical` declared by
  `order=`
- `Constraint.fit.flat` with no stretch, or with a stretch that holds every knot
  span of the term
- `Constraint.fit.flat` on a spline of degree 0
- `polynomial_ranges=` on a term that also has a shape constraint
- a shape rule other than a cap on a `Categorical`
- a change point at the end of a `max_step`, or of a level stretch with
  `.with_interactions` (see [What is refused](#what-is-refused))

If you need one of these combinations, treat it as unsupported rather than
assuming it is a valid workflow.

## Post-Fit Repair

Post-fit repair still exists for all `Constraint.postfit.*` tokens:

```python
model.apply_shape_postfit(df)
```

`Constraint.postfit` takes only a single shape over the whole range. A
combination, a stretch, `flat`, a cap or `max_step` is fit-time only, and
`Constraint.postfit` refuses it.

Use it when you already have a fitted model and need a manual monotone,
convex, or concave repair. Do not treat it as the preferred modeling path when
a solver-backed
fit is available.

The repair replaces the term's curve with the closest curve in the term's basis
that has the shape everywhere on the fitted range. "Closest" is measured as the
fit itself scores a change to the term: how far a change raises the fit's
penalized objective, to second order, at the fit's smoothing parameters, with
the other terms held and the intercept free (Mammen, Marron, Turlach and Wand,
*Statistical Science* 16(3), 2001, section 5; Wood, *Statistical Modelling*
26(4), 2026, section 4.1). A change the data barely see but the smoothing
penalty does is costly, so the repair stays smooth where the data are sparse.
The repaired term keeps its centring. The second-order measure is exact only
for a Gaussian response with the identity link. Under a log link, far from the
fit, the closest curve can fit worse than dropping the term. The repair then
goes on to the curve with the shape that minimises the penalized objective
itself, at the fit's smoothing parameters, by iteratively re-weighted cone
projection (Liao and Meyer, *Journal of Statistical Software* 89(5), 2019,
section 1.2). Dropping the term always has the shape, so that curve is never
worse.

If the projected curve has no conditional intercept minimum, the search starts
from the dropped term's profiled intercept instead. Poisson models with an
identity link also include intercept minima at the boundary where a zero-count
row's mean reaches zero.

If this search stops short and its curve still fits worse than dropping the
term, the term is published flat: its curve is zero, which has every shape,
and the intercept is re-estimated without it. The same happens when no closest
curve can be formed (the fit's curvature gives the term no weight).
A `RuntimeWarning` names the term, as it does when the closest
curve with the shape is itself the zero curve. A flat term often means the
data run against the rule at the fit's smoothing: `Constraint.fit` chooses the
smoothing under the rule and finds the constrained optimum.
`apply_shape_postfit` still raises `RuntimeError`, and leaves the model
unchanged, where the repaired curve or the term dropped leaves the deviance
not finite, or where even the term dropped has no intercept estimate.

If the repair cannot confirm that its curve is the closest one, it still
publishes a curve with the shape everywhere, and a `RuntimeWarning` says how
much further from the fitted curve it may be.

### Inference after a repair is withheld, not reported

A repair replaces the published coefficients with a **projection onto the
shape cone**. That projection is a constrained estimator, and its reference
distribution is not the unconstrained fit's, so the uncertainty attached to a
repaired term is withheld rather than reported:

| surface | behaviour for a repaired term |
|---|---|
| `summary()` / `metrics().summary()` | chi-square, p-value, `ref_df`, curve SE band, per-level SE and CI all withheld; the row prints `repaired (inference withheld)`; `detail="full"` prints no per-coefficient rows |
| `term_inference(name)` | warns and returns without SE/CI; `monotone_repaired` is `True` |
| `relativities(with_se=True)` | warns and drops `se_log_relativity` for the repaired feature's frame only |
| `simultaneous_bands(name)` | refuses |
| `plot()` / `plot_data()` | no interval band, via `term_inference` |

The point estimate, `edf`, and the fitted level or curve values are still
reported everywhere. Only a term that was **actually projected** is affected —
a constrained term that was already shape-feasible when another term's repair
ran keeps its inference in full.

`metrics().feature_se(name)` refuses for a repaired term, for the same reason
as `simultaneous_bands`.

One surface is deliberately **not** qualified:
`summary()["standard_errors"]["coefficient_se"]` (and its `_raw` sibling). It
is a single dict over every group rather than a statement about one term, and
it already spends the all-zeros array on "not selected", so blanking a repaired
group there would collide with that sentinel and change what a consumer reads
as a live value. It still returns the unconstrained fit's values for a repaired
term; read it with the caveat this section states.

The reason is that the effective dimension of a shape-restricted fit depends
on how many cone edges are active, which is a random variable, not a quantity
readable off the penalty (Meyer and Woodroofe, "On the degrees of freedom in
shape-restricted regression", *Annals of Statistics* 28(4):1083–1104, 2000),
and the null distribution of the corresponding test is a mixture rather than a
fixed-df chi-square (Meyer, "Inference using shape-restricted regression
splines", *Annals of Applied Statistics* 2(3):1013–1033, 2008, §3). A repair
that binds is by definition on the boundary of the constrained parameter
space, which is exactly where the constrained and unconstrained estimators
stop agreeing. The point estimate itself needs no such caveat: projecting onto
the cone is a weak improvement in every `L_p` norm regardless of how the
original estimate was produced (Chernozhukov, Fernández-Val and Galichon,
"Improving point and interval estimators of monotone functions by
rearrangement", *Biometrika* 96(3):559–575, 2009, Proposition 1).

If you need a test or an interval for a shape-constrained term, fit the
constraint — `Constraint.fit.*` — rather than repairing after the fact. On the
QP engine that interval uses the covariance with no row held (see
[What the intervals of a ruled term mean](#what-the-intervals-of-a-ruled-term-mean)).

### Constraints on an `OrderedCategorical` bind on the whole level axis

An `OrderedCategorical` maps its `L` levels to `L` positions and fits a spline
through them. Nothing is ever predicted between those positions, but **both
shape engines constrain the continuous curve over the whole interval**, not
only the `L` fitted level values. This is deliberately conservative and is a
stated contract, not an accident — but it is stronger than what the ordinal
literature prescribes, and the difference is measurable: against a level-only
projection of the same fitted values, the interval constraint costs roughly
1–8% of weighted SSE at `L` between 6 and 12, in the direction theory
predicts.

The published methods for a monotone effect of an ordinal predictor constrain
the `L` level effects directly, and none constrains a curve between category
positions:

- Rufibach, "An active set algorithm to estimate parameters in generalized
  linear models with ordered predictors", *Computational Statistics and Data
  Analysis* 54(6):1442–1456, 2010 — inequalities on the level dummies; §5,
  Lemma 5.1 reduces the Gaussian one-factor case exactly to weighted isotonic
  regression on the level means, solved by PAVA.
- Barlow, Bartholomew, Bremner and Brunk, *Statistical Inference under Order
  Restrictions*, Wiley, 1972; Robertson, Wright and Dykstra, *Order Restricted
  Statistical Inference*, Wiley, 1988 — the isotonic-cone projection and PAVA.
- Bürkner and Charpentier, "Modelling monotonic effects of ordinal predictors
  in Bayesian regression models", *British Journal of Mathematical and
  Statistical Psychology* 73(3):420–451, 2020 — a simplex over the `L`
  categories, monotone at the levels by construction.
- Gertheiss, Scheipl, Lauer and Ehrhardt, "Statistical inference for ordinal
  predictors in generalized additive models with application to Bronchopulmonary
  Dysplasia", *BMC Research Notes* 15:112, 2022 — a level-dummy basis with a
  difference penalty, which cannot express an interval constraint at all.
- Helwig, "Regression with ordered predictors via ordinal smoothing splines",
  *Frontiers in Applied Mathematics and Statistics* 3:15, 2017 — the ordinal
  reproducing kernel is defined only on the `L` category values.

The reason the interval version is strictly stronger is standard: positive
differences of adjacent spline coefficients are "sufficient but not necessary
for monotonically increasing effects" (Hofner, Kneib and Hothorn, "A unified
framework of constrained regression", *Statistics and Computing* 26:1–14, 2016,
§3.3), and for cubic bases the gap is unavoidable — "a linear combination of
cubic I-splines might be nondecreasing while one or more of the coefficients is
negative", and the necessary and sufficient conditions for a cubic to be
monotone on an interval "can not be written as a set of linear inequality
constraints" (Meyer 2008, §2). Meyer's own prescription, §1, is to constrain at
the design points and interpolate monotonically afterwards only if a curve is
actually wanted. For an ordered factor no curve between levels is ever wanted.

So the current behaviour is safe — every level-only-feasible shape our engine
accepts is also level-wise feasible — but it can refuse fits the literature
would accept. A level-only projection is not offered as a separate engine
today.

## Practical Advice

- choose solver-backed monotone / curvature constraints when the business rule
  is part of the actual tariff design
- state a relativity cap or a limit on the step between bands inside the fit,
  rather than editing the table afterwards
- the QP fits constrained splines of every kind, P-splines included
- keep `selection_penalty=0` for these workflows
- validate the fitted shape on a prediction grid before signing off
- interpret the constraint on the linear predictor scale
