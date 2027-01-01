# Shape Rules

Fit-time rules (`Constraint.fit`, shortened to `C` below) sit inside the solver,
so the intercept and the other terms adjust to them. Prefer `Constraint.fit`
over repairing a fitted spline afterwards with `Constraint.postfit`.

| What you want | What to write | Where to read more |
|---|---|---|
| Rise, fall, curve up or curve down (join with `&`) | `C.increasing`, `C.decreasing`, `C.convex`, `C.concave` | [Two shapes on one curve](#two-shapes-on-one-curve) |
| Apply a rule to part of the input | `.below(x)`, `.above(x)`, `.within(a, b)` | [A rule on a stretch](#a-rule-on-a-stretch) |
| Hold part of a curve level | `C.flat.within(25, 40)` | [Flat stretches](#flat-stretches) |
| Bound a term's effect (or allow only increases on levels) | `C.cap(0.6, 1.8)`, `C.cap(1, None)` | [Caps](#caps) |
| Fix a spline's effect at one input | `C.anchor(at=8, value=1.1)` | [Point anchors](#point-anchors) |
| Stay close to last year's curve | `C.cap(0.9, 1.1, against=last_year)` | [A cap against last year's curve](#a-cap-against-last-years-curve) |
| Limit the slope on a curve | `C.max_step(0.02, per=1)` | [A limit on the slope](#a-limit-on-the-slope) |
| Limit the step between ordered bands | `C.max_step(0.15)` | [Ordered categoricals](#ordered-categoricals) |
| Constrain a closed curve (months, hours) | `Spline(period=12, constraint=...)` | [Closed curves (`period=`)](#closed-curves-period) |
| Cap a plain categorical against its base | `Categorical(constraint=C.cap(0.8, 1.25))` | [Caps on plain categoricals](#caps-on-plain-categoricals) |
| Let the fit find a turn, a bend or a knee | `sg.change_point()` in a rule's stretch | [A stretch end the fit finds](#a-stretch-end-the-fit-finds) |
| Add a jump or a kink, typed or found | `sg.s("age").jump(at=25)`, `.kink(at=65)` | [A jump or a kink](specify-features.md#a-jump-or-a-kink) |
| Put rules or found breaks on a piecewise line | `Piecewise(breaks=[60, knee, 100], constraint=...)` | [Piecewise](specify-features.md#piecewise) |
| Keep a rule across a term's interactions too | `C.increasing.with_interactions` | [A rule that reaches the interactions](constrain-interactions.md#a-rule-that-reaches-the-interactions) |
| Keep a curve near last year's in every slice | `C.cap(0.9, 1.1, against=last_year).with_interactions` | [A cap against last year in every slice](constrain-interactions.md#a-cap-against-last-year-in-every-slice) |
| Put an interaction on part of a term (1.0 outside) | `sg.interaction(age.below(30), area)` | [An interaction on part of a term](specify-interactions.md#an-interaction-on-part-of-a-term) |
| Rule an interaction's own table | `C.decreasing_differences`, `C.cap`, `C.max_step` | [A rule on an interaction](constrain-interactions.md#a-rule-on-an-interaction) |
| Repair an already-fitted spline | `Constraint.postfit.*` with `apply_shape_postfit()` | [Post-Fit Repair](#post-fit-repair) |

## Rules on one curve and on levels

The examples in this section share one simulated dataset. Run this block once;
later blocks reuse `df`, `y` and `bands`.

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

Join any direction (`increasing`, `decreasing`) with any curvature (`convex`,
`concave`) using `&`.

```python
model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={"power": Spline(kind="ps", k=10, constraint=C.increasing & C.concave)},
)
model.fit(df, y)
```

The fitted curve rises everywhere and never speeds up, on the linear-predictor
scale.

Limits:

- Requires `selection_penalty=0` and `select=False`.
- Works on `kind="cr"`, `"ps"` and `"bs"`. `kind="ns"` and `kind="cr_cardinal"`
  refuse fit-time rules.
- `convex` and `concave` require `degree <= 3` (see
  [Engine Selection](#engine-selection)).

### A rule on a stretch

Restrict a shape, flat or slope rule to part of the input with `.below(x)`,
`.above(x)` or `.within(a, b)`.

```python
rules = C.decreasing.below(25) & C.flat.within(25, 40) & C.increasing.above(40)

model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={"age": Spline(kind="ps", n_knots=9, constraint=rules)},
)
model.fit(df, y)
```

The curve falls to age 25, stays level from 25 to 40, and rises after 40. A
rule with no stretch covers the whole range; outside every stretch the curve is
free.

Limits:

- Two direction rules, two curvature rules, two flat rules or two `max_step`
  rules may not overlap; the fit refuses and names the overlap.
- Works on `cr`, `ps` and `bs` splines, and on an `OrderedCategorical` with a
  spline basis (where stretch ends are band labels).
- A direction rule on a stretch requires `degree >= 2`; a curvature rule on a
  stretch requires `degree >= 3`.
- When you do not know where a stretch ends, pass `sg.change_point()`; see
  [A stretch end the fit finds](#a-stretch-end-the-fit-finds).

### Flat stretches

`C.flat` holds the curve level across a stretch.

- `flat` requires a stretch, such as `C.flat.within(25, 40)`. Flattening the
  whole range, or a stretch that widens to every knot span, is refused (remove
  the term instead).
- Requires `degree >= 1`. On a degree-0 spline, place knots at the edges or band
  the feature with `OrderedCategorical`.
- A flat stretch covers every whole knot span it touches. If a stretch edge is
  not a knot, the fit warns and names the wider interval it flattens. On `cr`,
  the natural end condition can also flatten the end span beside a flat stretch;
  two flat stretches fewer than `degree` knot spans apart (three for a cubic)
  also flatten the gap between them. Both warn with the flattened interval.
- For exact edges, place knots on the edges (in the example above, `n_knots=9`
  on ages 10 to 85 puts knots at 25 and 40 with no warning), or use
  `PolynomialRange(degree=0)` on `bs` or `cr` (see
  [Polynomial ranges](specify-features.md#polynomial-ranges-polynomial_ranges);
  a term with polynomial ranges cannot carry shape rules).
- A typed flat stretch sits in the basis, so it works even with
  `selection_penalty > 0` and inside `fit_path()`.

### Caps

`C.cap(lo, hi)` keeps the printed relativity between `lo` and `hi`; `None`
leaves a side open.

```python
model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={
        "power": Spline(kind="ps", k=10, constraint=C.increasing & C.concave & C.cap(0.6, 1.8)),
        "region": Categorical(constraint=C.cap(None, 1.5)),
    },
)
model.fit(df, y)

curve = model.term_inference("power", with_se=False, n_points=200).relativity
curve.min(), curve.max()  # inside 0.6 and 1.8, to solver tolerance
```

The printed relativity stays inside `[lo, hi]` across the training range.

Limits:

- Works on every link ([on other links](#caps-step-limits-and-anchors-on-other-links)). At most
  one cap per term.
- Measured on the printed relativity: for a spline, the native curve whose log
  relativity averages 0 over positive-weight training rows (`SuperLSS` with
  `weight_semantics="frequency"` weights each row by its weight); for a
  categorical or ordered categorical, against the base level (relativity 1.0).
- Bounds must contain 1 (`0 < lo <= 1 <= hi` and `lo < hi`). A spline refuses any
  bound equal to 1, such as `C.cap(1, None)` or `C.cap(0.8, 1)`, because its log
  relativity averages 0 so the curve could only be flat. On categorical levels,
  `C.cap(1, None)` allows loadings only.
- A level with no positive responses has no finite estimate. A floor gives it
  one; under a ceiling alone, the fit still warns of separation. In a binomial model, a level
  whose responses are all 1 has no finite estimate either, and an upper cap bound (ceiling) gives
  it one.
- Exact at the ends of a monotone spline. On a non-monotone spline, the cap
  holds everywhere, and can bind up to about 1% early where the curve bends near
  the cap (measured on at least 32 knot intervals; up to 0.3% rate difference
  for `cap(0.8, 2.0)` on 21,000 `freMTPL2` policies).
- Holds on the training range (or at every value on a closed curve with
  `period=`, which has no ends). With `extrapolation="extend"`, the fit warns
  that tails are uncapped; use `extrapolation="clip"` to keep tails inside.

### Point anchors

`C.anchor(at=8, value=1.1)` requires the spline's native centred relativity
at input 8 to equal 1.1. Combine it with shape rules and other anchors using `&`.

```python
rules = C.increasing & C.anchor(at=2, value=0.85) & C.anchor(at=8, value=1.1)
model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={"power": Spline(kind="cr", k=8, constraint=rules)},
).fit(df, y)
```

Writing the spline's link-scale effect as `f`, the equality is
`exp(f(8) - mean_training(f)) = 1.1`. Anchors use the same reference as caps.
`SuperGLM` counts each positive-weight training row once. `SuperLSS` uses its
training geometry weights, including frequency weights when
`weight_semantics="frequency"`. It is a mean on the **log** scale, so the
geometric mean of the reference relativities is 1. A differently centred
plot or export can shift the displayed value. Use native centring to read
an anchor.

The value fixes this term's multiplier. The intercept, other effects and any
offset still determine the absolute predicted rate. For a `SuperLSS`
shifted-log parameter `c + exp(eta)`, the multiplier applies to the parameter
above its floor `c`.

`fit_reml()` chooses the smoothing strength before applying the rules. If
the smooth has become a straight line on the log scale, its centred
relativity is already 1 at the training mean of the input. An anchor of
1 elsewhere can flatten the line. An anchor just above or below 1 close
to the mean can make the slope very steep. For example, with mean 5,
an anchor of 1.1 at 5.1 forces a line to reach `1.1**50` (about 117) at
10. Check the whole curve and compare predictions with the anchor removed.

Anchors work in `fit` and `fit_reml`, including distributional predictors,
and survive `to_python()` export. They require a finite `at` within the training range and a finite
`value` (strictly above 0 on a log or logit link; any finite number on an additive link). Supported bases are continuous `cr`, `ps` and `bs` splines with
`select=False`. The ordinary fit-time rules still require
`selection_penalty=0`. They do not support post-fit repair, a stretch,
`.with_interactions`, jumps, kinks, polynomial ranges, categorical levels or
`Piecewise` terms. A main-effect anchor can coexist with interactions, but
does not fix the effect after adding them.

The fit refuses contradictory anchors and combinations no spline can meet,
such as an increasing curve anchored to 1.2 at 2 and 0.8 at 8. Feasibility
depends on the basis, other rules and the centring reference. Moving an
anchor or adding spline flexibility can change it. A point outside the training
range is refused too, on `SuperGLM` and `SuperLSS`, so in cross-validation the
training rows of every fold need to reach the point.

Standard errors and bands are those of the fit without the rules, as for any
rule, so the band at an anchor keeps its width although the value there is fixed.

### A cap against last year's curve

`C.cap(lo, hi, against=last_year)` keeps this year's relativity within
`[lo, hi]` times last year's curve at every value.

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

Limits:

- `against=` accepts a fitted `SuperGLM` or `SuperLSS` (reading the term of the
  same name), or a table (a dict or pandas Series mapping values, `pd.Interval`
  bands or levels to relativities). The model stores the curve rather than the
  old model object.
- In `SuperLSS`, each parameter follows its own curve: a cap on the mean reads
  a `SuperGLM` or a `SuperLSS` mean; a cap on the scale reads a `SuperLSS`
  scale. Either reads a table.
- Splines are measured from their average over this year's fitted rows (both
  years alike). Levels are measured from the base level; any level missing from
  a table is left free with a warning. A merged level stays within the limits
  of each level it holds; a table may instead give the new names, if it
  includes none of the old names that are no longer level names.
- When `last_year` pairs the curve with a numeric term
  (`sg.interaction(value, year)`), its curve is evaluated at this year's
  training average of that number over the positive-weight rows that have both
  values (the plain average, weighted only under
  `weight_semantics="frequency"`) rather than its own, so both curves represent
  the same year. Count years from one fixed origin across models (such as
  calendar year or years since 2020), never relative to the year
  being rated; otherwise both models share the same average and the cap silently
  compares different years. If the two models' training ranges share no value
  (for instance, calendar years in `last_year` and years since 2020 here), the
  fit warns and names both ranges.
- An unmeetable cap is refused before the fit (reporting how far the closest
  curve misses), as is a term absent from `last_year`. Against a model with a
  step drawn by hand in the editor, a cap narrower than the step cannot be met
  by a smooth curve and is refused. The same applies to any comparator curve in
  `against=` that jumps: add `.jump(at=)` at the jump, or a change point whose
  `within=` range contains it (candidate positions are the column's observed
  values, or the first value of each of 256 bins when there are more). A narrow cap can fail
  when default knots or the covariate's range shift between years; to reuse
  last year's placement from a `SuperGLM`, read
  `own = last_year.knot_summary()["age"]` and pass
  `knots=own["interior_knots"]` and `boundary=own["boundary"]` to this year's
  term. Where `last_year` is a `SuperLSS`, which has no `knot_summary()`,
  state the same `knots=` and `boundary=` in both years.
- This holds the main curve alone. To cap an interaction or every slice against
  last year, see [Shape rules on and across interactions](constrain-interactions.md#a-cap-against-last-years-interaction).

### A limit on the slope

`C.max_step(up, down, per=d)` limits how fast a spline's relativity changes:
over any distance `d` in the input's units, the relativity changes by a factor
between `(1 - down) ** (d / per)` and `(1 + up) ** (d / per)`.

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

The limit applies at every point of the curve and multiplies over distance: at
2% per year, ten years allow at most $1.02^{10} \approx 1.22$ up and
$0.98^{10} \approx 0.82$ down. `per=5` with 10% allows 1.9% over one year rather
than 10% in one year and flat for four. Combine with other rules or stretches:

```python
C.max_step(0.03, 0.01, per=1)  # up to 3% up and 1% down
C.increasing & C.max_step(0.02, per=1)
C.max_step(0.01, per=1).below(30) & C.max_step(0.03, per=1).above(30)
```

Limits:

- `down` defaults to `up`, and both must be finite and above 0. On a log or logit link, `down` must
  also be below 1, so pass it explicitly when `up >= 1`.
- Works on `cr`, `ps` and `bs` splines of `degree >= 1`, beside any other
  fit-time rule. On a spline, omitting `per=` is refused.
- Several `max_step` rules are allowed on non-overlapping stretches. On a
  degree-1 spline, a stretch covers every knot span it touches.
- On an `OrderedCategorical`, `per=` requires numeric coordinates via
  `values={...}` (merged groups sit at the mean of their members); levels given
  only by `order=` refuse `per=`.
- Holds on the fitted range (or at every value on a closed curve with
  `period=`). Past it, clipped curves are flat and `cr` curves
  are straight lines, so the limit holds; with `extrapolation="extend"` on `ps`
  or `bs`, the fit warns that the limit does not hold in the tails.
- On a cubic spline, `max_step` bounds the derivative's basis coefficients on
  the safe side (sufficient, not necessary), so the steepest point may stop
  slightly short of the limit. Because of that slack, on a coarse basis a
  curve that already meets the limit everywhere can still move slightly (by
  about 1%); finer knots, or degree 1 or 2, remove the slack.

### Ordered categoricals

Put fit-time rules on the spline `basis=` of an `OrderedCategorical`. Without
`per=`, `C.max_step(up, down)` bounds every ratio between adjacent bands inside
`[1 - down, 1 + up]`.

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

Every band rises monotonically, stays within `[0.8, 1.25]` of the base band,
and moves at most 15% between adjacent bands.

Limits:

- `down` defaults to `up` (`up > 0`, `0 < down < 1`). For `up >= 1`, pass
  `down` explicitly (`C.max_step(1.0)` is refused; `C.max_step(1.0, 0.5)` fits).
- `max_step` without `per=` is for ordered categoricals only. Several non-overlapping stretches are allowed; a step lies in a stretch
  when both of its levels do. On a closed basis (`period=`), a whole-term
  `max_step` also holds from the last level back to the first whenever the gap
  across the join is no wider than 1.1 times the widest declared gap between
  neighbours before grouping (so December to January is limited — even when
  grouped or placed at days of the year — while Friday to Monday is not).
- Stretch ends are inclusive band labels in level order (or group labels under
  `grouping=`), such as `C.increasing.above("36-45")`.
- Caps and `max_step` bind at the levels; shape rules and `flat` bind on the
  whole level axis (see [below](#constraints-on-an-orderedcategorical-bind-on-the-whole-level-axis)).
- A cap or `max_step` with `specials=` is refused because a special level sits
  off the curve.

### Caps on plain categoricals

A `Categorical` accepts `C.cap(lo, hi)` (including one-ended caps such as
`C.cap(1, None)` or `C.cap(None, 1.5)`), bounding every level against the base
level.

```python
from superglm import cat

model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    terms=[cat("region", constraint=C.cap(0.8, 1.25))],
)
model.fit(df, y)

ti = model.term_inference("region", with_se=False)
pd.Series(ti.relativity, index=ti.levels)
```

Limits:

- Any rule other than a cap is refused on a plain `Categorical`; use
  `OrderedCategorical` for shapes or step limits.
- Requires `selection_penalty=0`.

### Closed curves (`period=`)

Fit-time rules work on closed splines (`period=`) and closed ordered levels
with a few rules set by the circle:

- **Every stretch stays inside one turn.** Name a stretch from its start to its
  end inside the current circle. Crossing the join (`C.flat.within(11, 2)`), or
  splitting a flat stretch across it
  (`C.flat.within(1, 3) & C.flat.within(9, 12)`), is refused with the cut and
  single stretch to write (`boundary=(6, 18), extrapolation="wrap"` with
  `C.flat.within(11, 14)` and `C.flat.within(9, 15)` respectively). On named
  levels, the refusal gives the rotated `order=` list instead.

```python
import superglm as sg
from superglm import OrderedCategorical, Spline, SuperGLM

C = sg.Constraint.fit
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# By number: cut the circle away from winter
winter = Spline(period=12, boundary=(6, 18), constraint=C.flat.within(12, 14), extrapolation="wrap")
flat_num = SuperGLM(family="poisson", features={"month_number": winter})
flat_num.fit_reml(df, claims, offset=offset)

# By name: start the list in July so December to February sits in one piece
from_july = months[6:] + months[:6]
flat_named = SuperGLM(
    family="poisson",
    features={
        "month": OrderedCategorical(
            order=from_july, basis=Spline(period=12, constraint=C.flat.within("Dec", "Feb"))
        )
    },
)
flat_named.fit_reml(df, claims, offset=offset)
```

On the 20,000-row seasonal book from
[Months, weekdays and hours](specify-features.md#months-weekdays-and-hours),
both give the same monthly predictions, holding December, January and February
level at `0.1707`:

```text
{'Jan': 0.1707, 'Feb': 0.1707, 'Mar': 0.1664, 'Apr': 0.1404, 'May': 0.1064, 'Jun': 0.1104,
 'Jul': 0.117, 'Aug': 0.1101, 'Sep': 0.1095, 'Oct': 0.13, 'Nov': 0.1627, 'Dec': 0.1707}
```

- **Leave room to return to the start.** One-way (`increasing`, `decreasing`)
  and curvature (`convex`, `concave`) rules must sit on a stretch: a curve that
  only rises cannot come back to its starting value. A flat stretch needs at
  least three knots outside it, and a monotone or curved stretch needs at least
  one; with fewer, the only closed curve left is constant and the fit refuses.
  A `max_step` rule must hold either on the whole circle (including its own
  full boundary, such as `(0, 12)`) or on a stretch strictly shorter than one
  turn (a full turn starting elsewhere, such as `(3, 15)`, is refused).
- **Open-ended stretches and `0` vs `12`.** On a numeric closed curve,
  one-sided stretches such as `C.flat.below(3)` are refused because a circle
  has no open end: give both ends with `.within(a, b)`. On `(0, 12)`, `0` and
  `12` are the same place, so `C.flat.within(0, 3)` holds December too, while
  `C.flat.within(1, 3)` holds January to March. On ordered levels (named or
  whole-number), one-sided stretches (`C.flat.below("Mar")`) and change-point
  stretches (`C.flat.below(sg.change_point(...))`) stop at the first or last
  level in `order=`.
- **One peak a year.** List the months starting from the lowest month (the
  trough) and write `C.increasing.below(peak) & C.decreasing.above(peak)`.
  Because the rule rises from the first level and falls to the last, starting
  elsewhere forces the curve to rise where it should still fall (on a simulated
  year whose trough was February, listing January to December left December 18%
  off, whereas February to January stayed within 5%, matching an unconstrained
  fit).
- **Step limits across the join.** A whole-circle `C.max_step(...)` holds from
  December to January too:

```python
import superglm as sg
from superglm import OrderedCategorical, Spline, SuperGLM

C = sg.Constraint.fit
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
held = SuperGLM(
    family="poisson",
    features={
        "month": OrderedCategorical(
            order=months, basis=Spline(period=12, constraint=C.max_step(0.03))
        )
    },
)
held.fit_reml(df, claims, offset=offset)
```

On that book, every consecutive monthly ratio — including December to January
— stays inside `[0.97, 1.03]`:

```text
[0.9804 0.97   0.97   0.97   0.97   0.9775 1.0167 1.03   1.03   1.03   1.03   1.03  ]
```

- **Check that the data support the stretch.** Smoothing is one parameter for
  the whole curve, so a flat stretch the data oppose lowers smoothing and makes
  the remaining months rougher (holding the 20,000-row book flat from November
  to February dropped $\lambda$ from 53 to 4; an open `Spline()` behaved
  similarly, 57 to 6).
- **Caps against last year (`against=`).** An open comparator curve is read
  once round the circle with a straight bridge across the join; a comparator
  longer than one turn (such as 24 months) is refused with the ways out. A
  closed comparator is read round its own circle regardless of where either
  curve is cut and whether this year's curve is closed or open. A cap against
  last year's open curve can still be met when its December-to-January change
  fits over the month between them, and is refused only when no closed curve on
  those knots stays inside the cap; the refusal names the change across the
  join and advises refitting last year's model with `period=`, widening the cap
  or dropping a rule.

### Caps, step limits and anchors on other links

The sections above use a log link, where `C.cap`, `C.max_step` and `C.anchor`
bound multiplicative factors. On every other link — in `SuperGLM` and on every
parameter of `SuperLSS` — they bound the quantity the term displays on that
link:

| Link | Displayed quantity | No effect | Example |
|---|---|---|---|
| log (including floored log) | multiplicative factor | `1` | `C.cap(0.8, 1.25)` |
| logit | odds ratio | `1` | `C.cap(0.5, 2.0)` |
| any other (identity, probit, inverse, square root, ...) | additive amount on the link scale | `0` | `C.cap(-2, 3)` |

A cap must contain the link's no-effect value (`1` or `0`). `C.cap(2, 3)`
contains neither and is refused immediately; `C.cap(0.8, 1.25)` on an identity
link or `C.cap(-2, 3)` on a log or logit link is refused when the model fits.

On a logit link, bounds are odds ratios:

```python
import superglm as sg

C = sg.Constraint.fit

# Keep every group's odds between half and twice the base group's odds
binomial_model = sg.SuperGLM(
    family="binomial",
    selection_penalty=0.0,
    terms=[sg.cat("group", constraint=C.cap(0.5, 2.0))],
)
```

On an identity, probit, inverse or square-root link, bounds are additive amounts
on the link scale:

```python
# Bound the centred curve to [-2, 3], limit slope to 0.5 per unit, and pin x=40 to its average (0)
gaussian_model = sg.SuperGLM(
    family="gaussian",
    selection_penalty=0.0,
    terms=[
        sg.s(
            "x",
            kind="cr",
            k=8,
            constraint=C.cap(-2, 3) & C.max_step(0.5, per=1) & C.anchor(at=40, value=0),
        )
    ],
)
```

Where a term adds on the link scale:

- `C.max_step(0.5)` keeps adjacent ordered levels within `0.5` of each other;
  `C.max_step(0.5, 0.2, per=1)` lets a spline rise by at most `0.5` and fall by
  at most `0.2` per unit of the input.
- `C.anchor(at=40, value=0)` accepts any finite `value`, measured from the
  curve's training average.
- `C.cap(-1, 1, against=reference)` keeps the fitted effect within `1` of the
  reference curve; a comparator model must display the same kind of quantity,
  and a table supplies additive amounts.
- `relativities()` reports the additive amount in `log_relativity` and its
  exponential in `relativity`.

### What the rules do not do

- **Main effect only by default.** A plain rule binds the main curve only. Add
  `.with_interactions` to hold the rule across the term's interactions too, or
  put `constraint=` on an interaction for its own table; see
  [Shape rules on and across interactions](constrain-interactions.md).
- **Smoothing is chosen unconstrained.** `fit_reml()` chooses smoothing without
  the rules (except typed flat stretches, which live in the basis) and then
  refits with them. See [REML Semantics](#reml-semantics).
- **Intervals stay unconstrained.** Standard errors come from the unconstrained
  fit at the same smoothing so intervals are not artificially narrow. See
  [What the intervals of a ruled term mean](#what-the-intervals-of-a-ruled-term-mean).
- **Post-fit rules take a single whole-range shape.** Combinations, stretches,
  `flat`, caps, `max_step` and `.with_interactions` are fit-time only.
- **`fit_path()` ignores fit-time rules.** It warns once, fits those terms
  unconstrained, and marks them `not enforced: fit_path` in `summary()` and
  `term_inference()`. Typed flat stretches still hold on the path.
- **Change points do not prove a change exists.** The fit places a change point
  where the data suit it best, which can be an end of the range.

## A stretch end the fit finds

When you do not know where a stretch ends, pass `sg.change_point()` instead of
a number and the fit searches for it. Three common patterns:

- **A turn:** `C.decreasing.below(turn) & C.increasing.above(turn)`
- **A bend (an S):** `C.convex.below(bend) & C.concave.above(bend)`
- **A knee (rise then plateau):** `C.increasing.below(knee) & C.flat.above(knee)`

The blocks below share a simulated book of 3,000 policies where the prediction
turns at age 45, bends at value 25, levels off at mileage 15, and rises all the
way with density.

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

`model.summary()` prints the rule with the found position and a summary
paragraph below the table:

> Change point on age: 45, the position that fits best of the 14 searched,
> from 18 to 84. Positions that fit about as well (within 3.84): 45, 50.
> Standard errors take the position as given and do not account for the
> search.

```{figure} ../images/change-points/turn.png
:alt: Two panels for a turn on age in a simulated book. Left, the fitted relativity falls to age 45 and rises after it, with a vertical line at 45 and ticks at 45 and 50. Right, how much worse each of the 14 positions fits than the best, with 45 and 50 under the line at 3.84.

Left: fitted relativity, with a line at the found position and ticks at positions that fit about as well. Right: criterion gap from the best (ring: position used; triangle: off the chart).
```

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

A bend is harder to place than a turn: three of the ten positions fit about as well.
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

Five positions fit about as well. The knee takes the lowest (18), giving the longest level stretch.
```

Because a shorter level stretch always fits at least as well as a longer one,
a knee (or a one-sided rule such as `C.increasing.below(p)`) cannot be placed
by the raw best fit alone. Instead, the fit takes the longest level (or
constrained) stretch within **3.84** of the best; that cut-off decides where a
knee lands. The highest value searched leaves no level stretch at all, so on
`density` (which rises throughout) the fit rejects a level stretch:

> Change point on density: 9.986, of the 10 positions searched, from 1 to
> 9.986. No level stretch is used: the shortest on offer, above 9, costs 89.3,
> more than the 3.84 allowed. The curve has this shape without the rules, so
> they change nothing. Positions that fit about as well (within 3.84): 9.986.
> Standard errors take the position as given and do not account for the
> search.

### A jump or a kink the fit finds

[A jump or a kink](specify-features.md#a-jump-or-a-kink) takes
`sg.change_point()` too, as in `sg.s("age").jump(at=sg.change_point())`, with
these differences from a rule stretch:

- **Candidates:** a jump tries every column value except the lowest (or the
  lowest value in each of 256 bins if there are more than 256 distinct values).
  A kink tries the spline's interior knots; expect `the data do not locate it`
  unless the corner is sharp.
- **`within=`** speeds up the search (for example, `within=(20, 35)` narrows an
  82-age column to 16 candidates).
- **Cut-offs:** positions fitting about as well are within **7.35** of the best
  for a jump and **3.84** for a kink (conventional cut-offs).
- **Refit:** the place is found at the smoothing of the fit without it, then
  the model is fitted as if you had typed the place.

You can also let the fit find a [`Piecewise` break](specify-features.md#a-break-the-fit-finds)
or [where an interaction stops](specify-interactions.md#finding-where-an-interaction-stops).

### How the search works and how to read it

- **Positions searched:** on a spline, its interior knots and the two ends of
  its range (use `knots=` to set acceptable places; a knee often lands one knot
  past a sharp corner because a smooth curve needs room to bend). On an
  `OrderedCategorical`, its levels (e.g. `decreasing.below('C') & increasing.above('C')`).
- **Range (`within=`):** `sg.change_point(within=(30, 60))` (or
  `within=("B", "E")` on levels) restricts the search inclusively and excludes
  the range ends unless `within=` reaches them. A knee with `within=(6, 18)`
  must be level from 18 at the latest; `fit_reml()` chooses smoothing with that
  shortest level stretch in place. If the true turn or bend lies outside
  `within=`, the fit warns and the summary reports how much better the end of
  the range fits; widen `within=` or drop the rules.
- **When the point lands at an end:** the empty side does nothing, telling you
  no change is needed. The summary prints `The data put the change point at the
  end of the range (18), so the curve rises throughout.` (or `No level stretch
  is used` for a knee). Two change points on one term can land on the same
  point, leaving nothing between them.
- **Reading `about_as_well`:** lists every candidate within 3.84 of the best on
  `(deviance + smoothing penalty) / dispersion`. This is a descriptive cut-off,
  never a confidence interval, and does not prove a change exists. A short list
  means the data place the point tightly; a list with a gap (such as 29, 34 and
  73) means two regions compete (plot the curve); `"The data do not locate it"`
  means all candidates fit about as well; `"It is the lowest position searched"`
  means the point may lie outside `within=`. `found.to_frame()` and
  `found.to_dict()` give the full search table.
- **Positions are compared at fixed smoothing:** smoothing (plus negative
  binomial theta or Tweedie power) is chosen first without the change-point
  rules, then every position or combination is fitted in full with the term's
  other rules (such as `max_step`) active. Ties go to the lowest position and
  the summary names all tied positions. One point on 12 knots adds 14 fits; two
  on the same term add about 105; CV multiplies by the number of folds.
- **Points on different terms:** up to 500 combinations across terms are fitted
  exhaustively. Above 500, the fit searches by moving one term's points, or a
  point on each of two terms, at a time, spending roughly 500 to 650 fits (more
  on very fine grids). Because the search is heuristic, it can miss the global
  optimum (in 6,081 simulated searches above 500, 3 missed by more than 0.5 of
  the 3.84 cut-off, all on closely correlated covariates). The summary then
  reports how many combinations were fitted out of the total
  (`found.combinations` and `found.possible`); narrow `within=` until 500 or
  fewer remain to fit every combination.
- **Standard errors:** take the found position as fixed and do not account for
  the search, so do not rely on them near the change point. For a found level
  stretch, only the part shared by every candidate (such as above 18 under
  `within=(6, 18)`) is built into the basis; elsewhere errors come from the
  unconstrained fit (wider than a typed flat stretch, with the same
  predictions). `sandwich_covariance()` is unavailable where a rule binds.
- **Refits, CV, copies and saved models:** every fit, CV fold, clone and editor
  refit searches again. To lock a position, type it (predictions can shift
  slightly because typed rules hold during smoothing, theta or power selection;
  for an end-of-range result, write the surviving rule such as `C.increasing`).
  Saved models preserve their found positions (`loaded.change_points[0].position`).
  Post-fit repairs and edits keep the position and note that the search ran
  earlier.

Searching every candidate is needed because the objective has multiple local
minima (Feng, Chen, Han, Carroll and Samworth, arXiv:2107.07257, Figure 4,
which leaves position inference open); finding where a curve leaves a baseline
is threshold estimation (Mallik, Sen, Banerjee and Michailidis, arXiv:1106.1916).

### On a distributional model

Any parameter of a [`SuperLSS`](fit-a-distributional-model.md) model takes a
change point. Reusing the same `change_point()` across two parameters of one
input forces both to turn at the same place:

```python
import superglm as sg

rng = np.random.default_rng(6)
gap = (df["age"] - 45.0) ** 2
mean, cv = np.exp(3.0 + 0.0006 * gap), np.exp(-0.9 + 0.0003 * gap)
amount = rng.gamma(1.0 / cv**2, mean * cv**2)

turn = sg.change_point()
rules = C.decreasing.below(turn) & C.increasing.above(turn)
age = sg.s("age", kind="ps", knots=list(range(25, 81, 5)), constraint=rules)

model = sg.SuperLSS(sg.GammaLS(), mean=[age, "mileage"], scale=[age])
model.fit_reml(df, amount)

print(" ".join(model.change_point(turn).sentences))
```

> Change point on mean:age and scale:age: 45, the position that fits best of
> the 14 searched, from 18 to 84. Positions that fit about as well (within
> 3.84): 45, 50. Standard errors take the position as given and do not account
> for the search.

Differences in `SuperLSS`:

- The paragraph appears in the `note` column of `summary()` (after the term's
  rules) and in `diagnose()`, with parameter names prefixed.
- A shared change point searches only the knots present on both terms.
- The criterion compared is $-2 \log L + \text{smoothing penalty}$ (the
  `deviance` column of `found.to_frame()` is $-2 \log L$).
- Standard errors come from the unconstrained fit (including any typed level
  stretch).
- A rule a term cannot hold is refused rather than dropped with a warning when
  it ends at a change point or sits beside a jump or a kink.

### What is refused

| You wrote | Do this instead |
|---|---|
| Fewer than two candidate positions to search | Widen `within=`, add knots, or type the position |
| More than 500 combinations of positions on one term, or on terms that share a change point | Narrow the change points with `within=` |
| One change point on two different inputs | Declare one change point for each input |
| `C.increasing.below(p) & C.increasing.above(p)` | Write `C.increasing` |
| A found jump or kink with `fit_ncv()` or `selection_penalty > 0` | Type the place (or set `selection_penalty=0`) |
| A level stretch ending at a change point with `.with_interactions` | Type the position, or drop `.with_interactions` |
| A change point at the end of `max_step` (`C.max_step(0.02, per=1).below(p)`) | Type the position, or limit the whole curve |
| One shared change point on `SuperLSS` parameters with no shared knot in range | Give both terms the same knots, or declare separate change points |

`fit_path()` runs no search: it warns and omits rules ending at a change point.
If no candidate can be fitted, the model fits without those rules (keeping any
shared level stretch), emitting `ShapeConstraintIgnoredWarning` and noting it
in `summary()`.

## Rules On A Distributional Model

`SuperLSS` enforces `Constraint.fit` rules on any term of any parameter:

```python
from superglm import Constraint, TweedieLSS, SuperLSS, s

model = SuperLSS(
    TweedieLSS(), mean=[s("BonusMalus", kind="cr", k=8, constraint=Constraint.fit.increasing)]
)
model.fit_reml(X, y)
```

As in `SuperGLM`, `fit_reml()` chooses smoothing without the rules and then
refits all parameters together under the rules from a feasible start (skipping
the refit if the unconstrained fit already satisfies every rule).

- The curve satisfies every rule everywhere on the fitted range.
- Where smoothing left a straight line and the rules need a bend, as two anchors
  can, the term takes the least bend that meets them and the data choose the rest.
- A P-spline (`kind="ps"`) smoothed to its limit bends very slightly at its two
  ends. Under a convex or concave rule the refit uses the straight line itself,
  so that such a term keeps its slope.
- Standard errors, bands and posterior draws use the unconstrained covariance
  at the same smoothing, centred on the ruled curve (see
  [What the intervals of a ruled term mean](#what-the-intervals-of-a-ruled-term-mean)).
  Effective degrees of freedom count active rules as fixed (a term held flat
  has 0 EDF). `covariance="corrected"` falls back to the fixed covariance when
  any rule binds and says so.
- `diagnose()` prints one sentence per constrained term: binding checkpoints
  and largest change from the unconstrained fit.
- Non-convergence is disclosed, never refused. A rule a term cannot apply warns
  with `ShapeConstraintIgnoredWarning` and fits that term unconstrained. An
  anchor, or numeric bounds that are invalid for the parameter's link, are
  refused with `ValueError` instead.
- Smoothing is not yet chosen jointly under the rules. The editor marks where
  the rules of a numeric spline bind; see [below](#see-where-a-rule-binds).
- Change points also work on `SuperLSS`; see [above](#on-a-distributional-model).

### See where a rule binds

On a numeric spline in the editor, a bar below a rule's bracket marks a stretch
the fit holds at the rule's bound throughout, and a dot marks a single place.
Hover one for its x values and to see it on the plot. This works for
increasing, decreasing, convex, concave, step-limit and constant cap rules, on
`SuperGLM` and `SuperLSS`.

The marks come from the rows binding at the fit, never from how flat the curve
looks. A bar is drawn only where enough places inside a knot span are at the
bound to fix the polynomial there: on a cubic span the slope is quadratic, so
three places settle it. Two dots say nothing of the curve between them, other
rules can hold the same place, and an unmarked place may bind too.

The marks go while a curve is edited or has a change waiting, and return after
**Refit**. The bracket says why there are none on ordered or categorical terms,
rules that reach interactions, curves with a jump, a kink or a fixed flat
stretch, caps against another curve, and fits that kept no record.

### Editing a constrained SuperLSS term

The model editor shows each term's rules in the term bar (such as **rule
increasing**). Every edit of a `SuperLSS` term with `Constraint.fit` rules
projects to the nearest curve the rules allow in the editor's exposure-weighted
least squares metric, and Undo restores the curve before the edit.

- Allowed edits (such as shifting a curve vertically) stay as drawn; edits the
  rules undo completely record nothing and say why.
- On a `Categorical`, the base and untouched levels stay fixed unless moving
  the base pushes a level past its cap, in which case only affected levels move
  as little as needed. On an `OrderedCategorical`, untouched levels follow the
  nearest smooth curve.
- A `theta` term plots overdispersion $1/\theta$, so rules display on $1/\theta$
  (where $\log(1/\theta) = -\log\theta$): `decreasing` on $\theta$ reads
  **rule increasing**, `concave` reads **rule convex**, and `cap(0.7, 1.5)`
  reads **rule cap(0.667, 1.43)**.
- A term with a rule takes no shaped range.
- `SuperGLM` shows its rules in the term bar too, though hand edits are not
  held to them; check the curve after editing.

### Post-fit rules on a distributional model

`Constraint.postfit` works on any parameter of a `SuperLSS` model via
`apply_shape_postfit()`, using the same weighted projection and fallback as
[Post-Fit Repair](#post-fit-repair):

```python
from superglm import Constraint, GammaLS, SuperLSS, s

model = SuperLSS(
    GammaLS(), mean=[s("DrivAge", kind="bs", k=8, constraint=Constraint.postfit.increasing)]
)
model.fit_reml(X, y)
model.apply_shape_postfit()
```

Key `SuperLSS` behaviour:

- Repaired terms keep their training centring, and the parameter's intercept is
  re-estimated on the joint likelihood. When repairs touch several parameters,
  their intercepts are re-estimated together (returning the last valid repair
  with a warning if they do not settle).
- For a single log-linked mean parameter, the repair shifts the mean's intercept
  so that the weighted sum of `predict` on the training rows matches the
  unrepaired fit, and then settles any other repaired parameters' intercepts on
  the likelihood. The likelihood intercept is used instead when the mean is not
  a single log-linked parameter (such as a location parametrisation), when the
  model carries editor edits, or when holding the total leaves a row outside
  the family's valid parameter domain (for instance, a count hurdle whose mean
  drops below its non-zero probability). Whenever a repair moves the training
  predicted total by more than 1% — including on a mean without an intercept —
  a `RuntimeWarning` reports the total before and after.
- Predictions, curves, `coef_` and rating tables follow the repair. `result_`,
  EDF and the covariance stay from the pre-repair fit (`SuperGLM` recomputes
  working weights, EDF, covariance and scale at the repaired coefficients).
- Repaired terms and their parameter's re-estimated intercept have their SEs,
  bands and tests withheld with `ShapeRepairedWarning` (`NaN` and a note in
  `summary()`; no band in the editor). Whole-covariance calls
  (`predict_link(se_fit=True)`, posterior draws and bounds) warn that the
  covariance predates the repair.
- `diagnose()` and rating-table payloads report each repair, its size, the
  intercept shift, any pending or already-feasible post-fit rules, and any
  post-repair edit that broke a rule again.
- An already-feasible term is untouched; re-calling after an edit that breaks a
  rule replaces the old repair. Restored models without `retain_rows=True` pass
  the training frame as `apply_shape_postfit(X)`.
- An open editor session picks up repairs and in-place refits on its next
  action, carrying existing edits and Undo/Redo history onto the new curve
  (restarting with a notice if a refit changed a term's grid) and marking prior
  CV and final-fit results as stale.
- Refused with no change: repairs that leave a training row with invalid
  parameters, leave no intercept estimate even with the term dropped, or cannot
  be certified to obey the rule.

## Linear Predictor Semantics

Solver-backed shape constraints act on the term's contribution to the linear
predictor $\eta = X\beta$. Under a log link, monotone direction carries over to
the mean because $\exp(\cdot)$ is increasing, while convexity and concavity
still apply on the log-relativity scale.

## Engine Selection

`Constraint.fit.*` fits on the constrained QP for every supported spline kind:

| Feature spec | Fit-time kinds | Engine | Notes |
|---|---|---|---|
| `PSpline(...)` | increasing/decreasing at supported degrees; convex/concave only when `degree <= 3` | QP | same rows as `BSplineSmooth`, with the P-spline difference penalty |
| `BSplineSmooth(...)` | increasing/decreasing at supported degrees; convex/concave only when `degree <= 3` | QP | constrained solve on the B-spline smooth basis |
| `CubicRegressionSpline(...)` | increasing/decreasing/convex/concave | QP | inherently cubic; knot-spacing-aware constraints on the natural cubic regression spline basis |

Specifically: `PSpline`, `BSplineSmooth`, `CubicRegressionSpline` and default
`Spline` (which is `kind="cr"`) all use the QP solver.

Fit-time monotonicity holds the first differences of the B-spline coefficients
to one sign (and the natural cubic B-spline coefficients on `cr`), which is
sufficient for monotonicity everywhere on the knot range (as in mgcv's
`mono.con`; Wood, *SIAM J. Sci. Comput.* 15(5), 1994). Because the condition is
sufficient rather than necessary on a cubic, a fitted monotone curve can differ
slightly from the unconstrained-basis monotone optimum where the curve is nearly
flat (up to 6.5% on a seven-knot increasing `BonusMalus` curve on 21,000
`freMTPL2` policies; more knots narrow the gap). Fit-time convexity and
concavity on a cubic have no such gap because the second derivative is
piecewise linear.

Fit-time convexity and concavity use an exact coefficient-space curvature
characterisation only for splines of degree three or lower. Consequently,
`PSpline` and `BSplineSmooth` with `degree > 3` still support fit-time
increasing/decreasing constraints, not `Constraint.fit.convex` or
`Constraint.fit.concave`. `CubicRegressionSpline` is always degree three.
This restriction does not apply to the separate `Constraint.postfit.*` repair
workflow.

### Retired SCOP option

`shape_engine="scop"` is still accepted for compatibility, warns that SCOP is
retired, and fits on the QP instead (drop the argument to silence the warning).
Models saved with a SCOP term still load, predict, summarise and export as
saved; refitting moves them to the QP with one warning.

## QP-Backed Shape Fits

```python
from superglm import BSplineSmooth, Constraint, CubicRegressionSpline, SuperGLM

model = SuperGLM(
    family="gaussian",
    selection_penalty=0.0,
    features={
        "x1": BSplineSmooth(n_knots=8, degree=3, constraint=Constraint.fit.convex),
        "x2": CubicRegressionSpline(n_knots=8, constraint=Constraint.fit.concave),
    },
)
model.fit(df, y)
```

A QP-backed fit counts its parameters on its *active face* (the coefficient
directions left free by binding constraint rows). Effective degrees of freedom,
leverage, the Pearson scale and AIC/BIC come from that face (Meyer and
Woodroofe 2000; Tibshirani and Taylor, *Annals of Statistics* 40(2), 2012,
Theorem 3):

- A term held flat counts as 0 free parameters.
- Under `fit_reml()`, the published scale remains the REML estimate.
- In the editor, **Free levels** moves along the active face, so a level held
  flat does not move with its data.

AIC adds what choosing the smoothing cost, read on the same active face. Because
the smoothing search ran without the rule, AIC can differ by more than 0.5 up or
down in roughly one small book in nine and be a few points off in rare fits,
mostly too low (5.5 too low and 3.4 too high were the worst of twelve books held
against refits); compare constrained models on held-out rows.

The coefficient covariance does not come from the face.

### What the intervals of a ruled term mean

Standard errors, pointwise intervals, simultaneous bands and posterior draws of
a ruled fit use the unconstrained covariance at the same smoothing parameters,
drawn around the ruled curve (in both `SuperGLM` and `SuperLSS`):

- **Why unconstrained covariance:** which rows bind is estimated from the data,
  so conditioning on the active face under-covers (Wood, *Statistical
  Modelling* 26(4), 2026, section 5.1). In simulation where a true rule bound,
  face-based 95% intervals covered 92% overall (39% to 75% where the rule held),
  compared with 96% (71% to 96%) from the unconstrained covariance.
- **Width and shape:** intervals cover at least as often as unconstrained ones
  and are wider where a rule binds (a term held flat or on a cap keeps non-zero
  width). Interval limits need not obey the rule even though the fitted curve
  always does. If the data contradict the rule, the interval centres on the
  ruled curve and can miss the true unconstrained curve.
- **Conservative term tests:** chi-square tests in `summary()` and `term_test()`
  combine unconstrained covariance with active-face reference degrees of
  freedom, so they reject flat true curves less often than their nominal level
  (at 5%, 1.6% in `SuperGLM` Poisson and 0.9% in `SuperLSS` Gamma fits where
  the rule bound, against 2.6% and 2.4% with face covariance).

## REML Semantics

| `fit_reml()` with fixed lambdas | `fit_reml()` with automatic lambda estimation |
|---|---|
| supported within the degree limits above | unconstrained REML followed by a constrained refit at those lambdas |

Typed flat stretches sit in the term's basis, so REML already holds them when
choosing smoothing. All other fit-time rules (shapes, caps, step limits,
interaction rules) are enforced in the constrained refit at the unconstrained
lambdas.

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

The extended Fellner-Schall update treats a variance component and a smoothing
parameter identically (Pya Arnqvist 2024, §3). If the unconstrained curve
already obeys the rule, the constrained fit reproduces the unconstrained fit
and variance component. When the rule binds, it holds on `x` itself while
`predict()` adds the `region` effect; inspect `plot_data()` to check `x`'s own
curve.

## Post-Fit Repair

Post-fit repair applies to single whole-range shapes declared with
`Constraint.postfit.*`:

```python
model.apply_shape_postfit(df)
```

Combinations, stretches, `flat`, caps, `max_step` and `.with_interactions` are
fit-time only and are refused by `Constraint.postfit`.

A curve changed by hand in the editor that already obeys the shape rule, to
within 0.1%, stays as drawn. One that breaks the rule is first replaced by the
nearest curve its knots allow, and that curve is repaired if it still breaks the
rule.

How it works:

- Replaces the term's curve with the closest curve in its basis obeying the
  shape everywhere on the fitted range, measured by the second-order increase
  in the penalised objective (with other terms held and the intercept free;
  Mammen, Marron, Turlach and Wand, *Statistical Science* 16(3), 2001, section
  5; Wood, *Statistical Modelling* 26(4), 2026, section 4.1). Centring is
  preserved.
- Under a log link, the intercept is then shifted so that the weighted
  predicted total of the training rows matches the unrepaired fit (Lindholm
  and Wüthrich, *Scandinavian Actuarial Journal* 2026(5), section 3). On a
  canonical Poisson fit, the likelihood intercept already preserves the
  design total (which on a binned fit is evaluated on the binned design
  rather than on exact rows), and a model with editor edits keeps the
  likelihood-optimal intercept. Whenever a repair moves the exact training
  predicted total by more than 1%, a `RuntimeWarning` reports the total
  before and after.
- Far from the fit under a non-identity link, if the second-order projection
  scores worse than dropping the term, the repair switches to iteratively
  re-weighted cone projection minimising the penalised objective directly (Liao
  and Meyer, *Journal of Statistical Software* 89(5), 2019, section 1.2). If
  no conditional intercept minimum exists, the search starts from the dropped
  term's profiled intercept (including boundary zero-mean minima for Poisson
  identity links).
- If the search still scores worse than dropping the term, or the fit's
  curvature gives the term no weight, the term is published flat (zero curve)
  and the intercept is re-estimated without it, with a `RuntimeWarning`. Use
  `Constraint.fit` to enforce the rule inside the fit instead.
- Raises `RuntimeError` (leaving the model unchanged) if the repaired curve or
  dropped term produces non-finite deviance or no intercept estimate.
- If the repair cannot certify optimality (for example, an interior derivative
  minimum or a public repairer called on a grid with fewer points than
  coefficients), it still publishes a feasible curve and warns with a distance
  bound.

### Inference after a repair is withheld

Because a binding projection changes the estimator's reference distribution
(Meyer and Woodroofe 2000; Meyer 2008, §3), uncertainty for a **repaired** term
is withheld (terms that were already feasible keep their inference, and point
estimates and `edf` stay reported everywhere):

| Surface | Behaviour for a repaired term |
|---|---|
| `summary()` / `metrics().summary()` | chi-square, p-value, `ref_df`, curve SE band, per-level SE and CI withheld; prints `repaired (inference withheld)`; `detail="full"` omits per-coefficient rows |
| `term_inference(name)` | warns and omits SE/CI; `monotone_repaired` is `True` |
| `relativities(with_se=True)` | warns and drops `se_log_relativity` for the repaired term only |
| `simultaneous_bands(name)`, `metrics().feature_se(name)` | refuses |
| `plot()` / `plot_data()` | omits interval band |

`summary()["standard_errors"]["coefficient_se"]` (and its `_raw` sibling) still
returns the unconstrained fit's values so it does not collide with the
all-zeros "not selected" sentinel. Point estimates remain a weak $L_p$
improvement (Chernozhukov, Fernández-Val and Galichon, *Biometrika* 96(3),
2009, Proposition 1). If you need tests or intervals, use `Constraint.fit.*`.

## Constraints on an `OrderedCategorical` bind on the whole level axis

An `OrderedCategorical` maps its $L$ levels to $L$ positions and fits a spline
through them. **Shape rules bind the continuous curve over the
whole interval**, rather than only at the $L$ level positions. This is
deliberately conservative and guarantees level-wise feasibility, though it is
stronger than level-only ordinal constraints (Rufibach 2010; Barlow et al.
1972; Robertson et al. 1988; Bürkner and Charpentier 2020; Gertheiss et al.
2022; Helwig 2017; Hofner, Kneib and Hothorn 2016, §3.3; Meyer 2008, §1-2),
costing roughly 1-8% of weighted SSE at $L \in [6, 12]$. Caps and `max_step`
bind at the levels directly.

Under a convex or concave rule, the curve spans the first and last declared
levels even when an end level has no rows. An explicit `boundary=` stays as
given, and any declared level beyond it is evaluated on the straight line
continuing the curve from that boundary.
