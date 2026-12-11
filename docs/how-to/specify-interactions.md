# Interactions

Tuple interactions are dispatched from their parent feature specs. They add
an interaction alongside the configured main effects; for two spline parents,
the result is a functional-ANOVA `ti()`-style interaction rather than a full
`te()` or thin-plate `tp()` surface.

```python
from superglm import Categorical, Spline, SuperGLM

model = SuperGLM(
    features={"age": Spline(k=14), "region": Categorical()},
    interactions=[("age", "region")],
    selection_penalty=0.01,
)
model.fit(df, y, sample_weight=exposure)
```

As one list of terms, declare each column once and pass the two term objects to
`sg.interaction(age, area)`:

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

`sg.interaction(age, area)` picks the same interaction class from the two terms
as the `interactions=[("DrivAge", "Area")]` tuple does, and gives the identical
fit. Either order of the two terms is the same declaration. Its name in results
is `DrivAge:Area` unless `name=` gives another. Assign each term to a name once
and use that same object in both the term list and `sg.interaction`; passing a
fresh term object or a column name string is refused.

The same form works in `SuperLSS` for each parameter. Each parameter's
interaction uses the term objects in that parameter's own list, and one term
object may be reused in several parameters:

```python
import superglm as sg

age = sg.s("DrivAge", k=10)
area = sg.cat("Area", base="A")

family = sg.GammaLS()
model = sg.SuperLSS(
    family,
    family.mean(age, area, sg.interaction(age, area)),
    family.scale(age, area),
)
model.fit_reml(df, y)
```

The older forms — `sg.interaction(spec)`, `sg.ti(...)`, `features=` and
`interactions=` — keep working unchanged. Pass an explicit specification when
you need options on the interaction class itself:

```python
import superglm as sg

model = sg.SuperGLM(
    terms=[
        sg.s("age", k=14),
        sg.cat("region"),
        sg.interaction(sg.SplineCategorical("age", "region")),
    ],
    selection_penalty=0.01,
)
model.fit(df, y, sample_weight=exposure)
```

See [Declaring terms](specify-features.md#declaring-terms).

## Auto-detected interaction types

| Parent types | Interaction class | Geometry |
|---|---|---|
| Spline + Spline | `TensorInteraction` | `ti()`-style interaction, excluding parent main effects |
| Spline + Categorical | `SplineCategorical` | Reference-coded, unpooled spline deviations |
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
`OrderedCategorical` + `Categorical` builds a `SplineCategorical` and
`OrderedCategorical` + `Spline` builds a `TensorInteraction`. OC-parented tensors always use the exact
prediction path: fit-time discretization is skipped for them, because the
margin already lives on at most one score point per level and there is nothing
for binning to compress. Such pairs also screen — as `ti` and `spline_cat`
rows on the mapped scores; see [Interaction Screening](screen-interactions.md).

## An interaction on part of a term

Suppose the young drivers of one area claim more than young drivers elsewhere,
and you do not want that extra loading to reach anyone aged 30 or older. A
whole-term interaction lets that area's curve move at every age. Putting the
interaction on a stretch of `DrivAge` keeps it below 30, and it is 1.0 from 30
upward.

Declare a stretch with `.below(x)`, `.above(x)` or `.within(lo, hi)` on a term
inside `sg.interaction(...)`:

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

The same declaration works in `SuperLSS`, and one term object can carry a
stretch in every parameter where it is declared:

```python
import superglm as sg

age = sg.s("DrivAge", k=10)
area = sg.cat("Area", base="A")

family = sg.GammaLS()
model = sg.SuperLSS(
    family,
    family.mean(age, area, sg.interaction(age.below(30), area)),
    family.scale(age, area, sg.interaction(age.below(30), area)),
)
model.fit_reml(df, y)
```

Outside the stretch, the interaction contributes exactly 0 to the linear
predictor, in the fit and in `predict`, at any covariate value. With a log link
that is a relativity of exactly 1.0. On a spline, the named end lies outside
the stretch: `age.below(30)` is exactly 1.0 at 30 and above, `age.above(70)` is
1.0 up to 70, and `age.within(25, 40)` is 1.0 at 25, at 40 and outside them.
An end at `sg.change_point()` is
[found by the fit](specify-features.md#declaring-terms).

### Worked example and how to read it

On a 40,000-row Poisson fit (log link) where area B runs above area A at all
ages and carries an extra loading for drivers under 30, `Area[B]` has
coefficient `0.0676` (`exp(0.0676) = 1.070`). Area B is 1.07 times area A from
age 30 upward. Against area A, area B's relativity is:

| `DrivAge` | Area B against Area A |
|---|---|
| 18 | 1.465 |
| 22 | 1.408 |
| 26 | 1.300 |
| 28 | 1.124 |
| 29.99 | 1.070 |
| 30 and upward | 1.070 |

An interaction on a stretch is not centred. The partner's own relativity is its
relativity outside the stretch, and the interaction is the extra inside it.
Here `Area[B]` gives the 1.070 relativity from 30 upward, and `DrivAge:Area[B]`
adds the extra loading below 30.

This reading needs each level of the partner to have positive-weight rows
outside the stretch. If a level has no row outside the stretch, the data do not
separate its baseline relativity from its curve inside the stretch, and the
summary says so. The partner's base level needs some inside the stretch:
without them the data do not separate the interaction from the `DrivAge` curve
there, and the summary says that too.

### The fade and the number of knots

At each stretch end, a spline interaction reaches 1.0 smoothly, with no jump
and no bend: its value and every derivative up to `degree - 1` are zero there.
For the default cubic spline (`degree=3`), value, slope and curvature are all
zero at the end. Because the curve must flatten into 1.0 there, a loading that
drops sharply just before the end is drawn as a slope. A spline of `degree=1`
has a corner at the end.

The stretch takes the parent term's own `k`, places its spline knots on the
rows inside the stretch, and never uses more columns than the distinct values
inside it. Bringing each end smoothly to zero removes columns from that basis:

- `k=10` on `below(30)` gives 8 columns per level for `cr` and 7 for `ps` and
  `bs` (against 9 on the main effect).
- `k=10` on `within(25, 60)` gives 6 columns per level for `cr` and 4 for `ps`
  and `bs`.
- Three distinct ages inside a stretch give 3 columns per level.

If bringing the ends to zero leaves no coefficient, the fit refuses the term
and asks you to raise `k` on the parent.

An end beyond the data is dropped with a warning, and the summary prints the
end that was kept: for example, `within(10, 30)` when `DrivAge` runs from 18 to
90 is fitted as `below(30)`. A stretch with no positive-weight rows inside it,
or with every positive-weight row inside it, is refused.

A spline parent with `select=True` is allowed, and so is a parent with a
fit-time shape rule (`Constraint.fit`): the rule binds that parent's own curve,
not the interaction. A rule on the other term can reach the interaction too,
written `.with_interactions`: it then holds inside the stretch and outside it.
On the term the stretch is of, such a rule is refused. See
[A rule that reaches the interactions](constrain-a-smooth.md#a-rule-that-reaches-the-interactions).

### Ordered terms

On an `OrderedCategorical` with a spline basis, a stretch is a set of levels
and the named level is inside it:

```python
import superglm as sg

bands = ["B1", "B2", "B3", "B4", "B5", "B6"]
band = sg.term(
    "Band",
    sg.OrderedCategorical(order=bands, basis=sg.Spline(k=5)),
)
area = sg.cat("Area", base="A")

model = sg.SuperGLM(
    family="poisson",
    terms=[band, area, sg.interaction(band.below("B3"), area)],
)
model.fit_reml(df, y)
```

`band.below("B3")` holds `B1`, `B2` and `B3`; `band.above("B4")` holds `B4`
upward; `band.within("B2", "B4")` holds `B2`, `B3` and `B4`. Every other level
gets 1.0 (0 on the link scale). A set of levels has no faded end.

The set needs at least two levels with rows (so `band.below("B1")` is refused)
and cannot hold every level. On a `cr` basis, a set of two levels is a straight
line and has no smoothing parameter. It is the set named, whether or not each level has
rows: a declared level outside it gets 1.0 even where the fit saw no row of it.

### A tensor on one stretch or two

Two splines — or an ordered term with a spline basis and a spline — build a
`TensorInteraction`. Either term, or both, may carry a stretch:

```python
import superglm as sg

age = sg.s("DrivAge", k=10)
power = sg.s("VehPower", k=8)

model = sg.SuperGLM(
    family="poisson",
    terms=[age, power, sg.interaction(age.below(30), power.above(11))],
)
model.fit_reml(df, y)
```

A margin on a stretch is not centred. If no positive-weight row lies on both
stretches at once, the summary notes that the data do not determine the
interaction.

### Two interactions on the same two terms

Two stretches on the same two terms are allowed, and a stretch may sit beside
the whole-term interaction. Give at least one of them a `name=` so their names
do not collide:

```python
import superglm as sg

age = sg.s("DrivAge", k=10)
area = sg.cat("Area", base="A")

model = sg.SuperGLM(
    family="poisson",
    terms=[
        age,
        area,
        sg.interaction(age.below(30), area, name="young"),
        sg.interaction(age.above(70), area, name="old"),
    ],
)
model.fit_reml(df, y)
```

Declaring the same stretch twice on the same two columns is refused in both
`SuperGLM` and `SuperLSS`, including when dropping an end beyond the data makes
two stretches match. On an ordered term, stretches that share no level and
between them hold every level are refused beside a partner on its whole term:
together they repeat the partner's own effect.

A stretch beside the whole-term interaction shares its curve with it. Where the
data cannot tell the two apart, the smoothing penalties decide how the curve is
split between them, and each one's test in the summary is about that split.

### What the summary prints

Every reporting surface records where a stretched interaction applies and where
it is 1.0:

| Engine | Surface | What it prints |
|---|---|---|
| `SuperGLM` | `summary()` | one line under the interaction's header |
| `SuperGLM` | `summary().to_dict()["stretches"]` | dict mapping interaction name to that line (absent without a stretch) |
| `SuperGLM` | `term_inference(name).stretch` | the same text |
| `SuperLSS` | `summary()`, `note` column | the same text on each of the interaction's rows, after any rule that holds it and before any other note |
| `SuperLSS` | `term_test(parameter, term).note` and `.to_json()["note"]` | the same text |

The printed text always says `1.0`, whatever the link. Outside the stretch
nothing is added to the linear predictor, which is a relativity of 1.0 on a log
link.

In `SuperGLM`, the interaction block of `summary()` reads:

```text
╠══════════════════════════════════╡ DrivAge:Area ╞═══════════════════════════════════╣
║                                                                                     ║
║   on DrivAge below 30: 1.0 from 30 upward                                           ║
║ DrivAge:Area[B]  [spline, 8 params, chi2(2.9)=19.2, p=<0.001]               ***     ║
║                    rank=8, edf=2.3, lam=2e+02                                       ║
║ DrivAge:Area[C]  [spline, 8 params, chi2(0.0)=0.0, p=0.997]                         ║
║                    rank=8, edf=0.0, lam=1.2e+08                                     ║
```

In `SuperLSS`, `summary()` places the same text in the `note` column on each of
the interaction's rows:

```text
  parameter             term    edf        lambda   statistic   rank  p_value  estimate     se                                     note
3      mean  DrivAge:Area[B]  3.879  1.394430e+02     132.644  4.747    0.000       NaN    NaN  on DrivAge below 30: 1.0 from 30 upward
4      mean  DrivAge:Area[C]  0.597  3.365510e+05       1.167  0.886    0.280       NaN    NaN  on DrivAge below 30: 1.0 from 30 upward
```

The printed lines for the supported forms are:

- `on DrivAge below 30: 1.0 from 30 upward`
- `on DrivAge above 70: 1.0 up to 70`
- `on DrivAge within 25 to 40: 1.0 outside it`
- `on DrivAge below 30: 1.0 from 30 upward; on VehPower above 11: 1.0 up to 11`
- `on Band below 'B3': 1.0 for every other level` (and `above 'B4'`, `within 'B2' to 'B4'`)

When the data do not determine part of the term, that sentence is added to the
line:

- `on DrivAge below 30: 1.0 from 30 upward. Area 'C' has no row outside the stretch, so the data do not determine its relativity there`
- `on DrivAge below 30: 1.0 from 30 upward. Area 'A', the base, has no row inside the stretch, so the data do not separate this interaction from the DrivAge curve there`
- `on DrivAge below 30: 1.0 from 30 upward; on VehPower above 11: 1.0 up to 11. No row lies on both stretches at once, so the data do not determine this interaction`
- `on DrivAge below 30: 1.0 from 30 upward. Area 'B' has every response 0 on DrivAge 26 to 29, where its curve is held at its value at DrivAge 25 and tapered to 1.0 at DrivAge 30`
- at an open end: `... on DrivAge 18 to 21, where its curve is held at its value at DrivAge 22`
- a gap between claims, or no claim anywhere inside: `... where its curve is left to the smoothing penalty`

When an end beyond the data is dropped, a `UserWarning` reports the kept end:

```text
Interaction 'DrivAge:Area': within(10, 30) starts below the values of 'DrivAge' (its values run from 18 to 90); it is fitted as below(30)
```

When a level has no claims on part of the stretch, a `SeparationWarning` names
the level, the range and how it is held:

```text
'DrivAge:Area', level 'B': DrivAge 26 to 29 (498 rows, total weight 498, every response 0): held at its value at DrivAge 25 and tapered to 1.0 at DrivAge 30, its rows left out of the fit
```

### Rating tables

A rating table gives one relativity to everyone in a band. If a band held both
29 and 30, an interaction on `age.below(30)` would reach someone aged 30. So
`export_rating_tables` and `rating_table_payload` put a band edge at each end of
the stretch. The main effect and the interaction share the same bands, and
outside the stretch every relativity of the interaction is exactly 1.0.

Here is `sg.interaction(age.below(30), area)` on 40,000 rows, exported with
`n_bins=8`. Without the stretch, the third band is `[26.0, 32.0)`. The edge at 30
splits it in two and moves no other band:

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
| `[79.0, 90.0)` | 0.844 | 1.000 | 1.000 | 1.000 |

Area B's own relativity is 1.078. At 28 in area B the three relativities are
1.115 × 1.078 × 1.226 = 1.474, and at 30 they are 1.042 × 1.078 × 1.000 = 1.123.

- **A stretch that starts at a value.** `age.above(70)` leaves 70 itself outside,
  and a band includes its lower edge. Where every age is a whole number, the band
  inside starts at 71: the table prints `[67.0, 71.0)` and then `[71.0, 79.0)`.
  Otherwise it starts at the next number after 70, which prints as
  `70.00000000000001`.
- **How many bands.** An edge adds at most one band to `n_bins`. With
  `bin_strategy="exact"`, `n_bins` stays the most bands there can be, the bands
  are chosen again with the edge in place, and the export stops with a
  `ValueError` if `n_bins` is too small to keep the two sides apart.
- **Two splines.** The grid has a row or a column at each end of a stretch, so
  the nearest cell to any value outside reads 1.0.
- **A set of levels.** An ordered term by levels has one row per level, so the
  table is exact.
- **Rows that stop short of the end.** The edge is there even when the rows you
  export on do not reach it. The last band then reads `[30.0, 30.0]` and holds
  everyone from 30 upward.

### Limits

- **Rating tables in `SuperLSS`.** `SuperLSS` does not export curve-by-levels
  (`SplineCategorical`) or tensor (`TensorInteraction`) interactions, stretched
  or not. That parameter is left out with a note in `payload.omitted`, and the
  remaining parameters are exported; if no parameter qualifies, the call raises
  `ValueError`.
- **A level with no claims on part of the stretch.** If a level has no claims
  between its last claim and a faded end, its curve is held at its value at
  that last claim and brought down to 1.0 at the end with no step. The curve
  can have a corner at the last claim. Beside the edge of
  the data (an open end) or on a set of ordered levels, it is held flat at the
  nearest claim. A gap with claims on both sides inside the stretch, or a level
  with no claims anywhere inside the stretch, is named and left to the
  smoothing penalty. The claim-free rows of a held range leave the fit, in
  `SuperLSS` for every parameter, [where chance does not explain
  them](../development/migrations/spline-factor-separation-hold.md). Otherwise
  they remain in the fit and pull the held value down, more strongly when those
  rows make up a large share of the level's data.
- **Separation hold scope and unwarned cases.** In `SuperLSS`, the hold applies
  to a negative binomial's `mean` and `theta` and to a Tweedie's `mean` and
  `dispersion`, under log links. A range where every response is
  right-censored is held too, on the parameters such a response bounds from
  below only: the mean or location of most families ([the full
  list](fit-a-distributional-model.md#separated-cells)). Two claim-free
  cases on a stretch emit no warning today: a level with no claims anywhere
  outside the stretch (in either engine), and a stretched interaction in
  Tweedie's `power` alone (which has no hold). `separation="ignore"` leaves
  these curves free in both engines; `separation="error"` refuses the design in
  `SuperGLM` only (in `SuperLSS` it warns and fits).
- **Which kinds of term take no stretch.** Only splines of kind `cr`, `ps` or
  `bs` with a single penalty order `m`, a `degree` of at least 1 and no
  `polynomial_ranges`, and
  `OrderedCategorical` terms with such a spline basis, take a stretch.
  Unordered `Categorical`, `Numeric`, `Polynomial`, `Piecewise`, `RandomEffect`,
  `NaturalSpline` (`kind="ns"`), `cr_cardinal`, multi-order penalties
  (`m=(1, 2)`), splines with `polynomial_ranges`, and an `OrderedCategorical`
  whose basis has `select=True` all refuse a stretch. `decompose=True` on a
  `TensorInteraction` is not available on a stretch. A stretch cannot stand
  alone in `terms=`; put the whole term in `terms=` and pass the stretch inside
  `sg.interaction(...)`. A stretch must also lie inside the parent's
  `boundary=`.
- **The editor.** The model editor opens a model with a stretched interaction,
  does not edit the interaction, and refuses structural changes (knots, basis,
  range, collapse, reference level) to its parents. Refitting after a change to
  another term keeps the interaction on its stretch.
- **`SuperLSS.term_inference`.** As with whole-term interactions,
  `SuperLSS.term_inference` does not accept an interaction (report it as a
  surface instead).

## A rule on an interaction

Let a car's power and its driver's age interact on `freMTPL2`. For a driver of
18, the model predicts 51% more claims from a car of power 10 than from one of
power 5. At 50 it predicts 13% more, and at 80 it is back up to 25% more. That
last rise may be real or may be noise. If it is not one you would put in front
of a reviewer, give the interaction a rule with `constraint=`, and the fit holds
it:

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

The rules join with `&`:

| Rule | What it says | It needs |
|---|---|---|
| `C.decreasing_differences` | The ratio between two values of one input only falls along the other | An order on both inputs: a spline, an ordered term, or a factor of two levels |
| `C.increasing_differences` | The ratio only rises | The same |
| `C.cap(lo, hi)` | No cell of the interaction is below `lo` or above `hi`; `None` leaves a side open | A log link |
| `C.max_step(up, down)` | No step of the interaction between neighbouring bands is more than `up` up or `down` down | A log link, and an ordered term |
| `C.max_step(up, down, per=d)` | The same, and along a spline no more than that for each distance `d` | A log link, and a spline or an ordered term |

A rule goes on an interaction of splines, ordered terms and factors, on the
whole of them or on a stretch, and on any parameter of a `SuperLSS` model. For a
number or a polynomial, use a spline. The interaction classes take it as well:
`SplineCategorical("DrivAge", "Region", constraint=C.cap(0.8, 1.25))`.

The numbers below are for claim frequency on all 678,007 rows of `freMTPL2`,
from `docs/scripts/interaction_rules_figures.py`.

### The gap only narrows, or only widens

```python
sg.interaction(power, age, constraint=C.decreasing_differences)
```

Take the prediction at a higher `VehPower` and divide it by the prediction at a
lower one, with everything else the same. That ratio never rises as `DrivAge`
rises. Power 10 over power 5 was 1.51 at 18, 1.13 at 50 and 1.25 at 80. With the
rule it is 1.54, 1.15 and 1.13, and the deviance goes from 162,171 to 162,186.

```{figure} ../images/interaction-rules/decreasing_differences.png
:name: fig-interaction-decreasing-differences
:alt: Predicted claims at power 10 over power 5 by driver's age on freMTPL2. Without the rule the ratio falls from 1.51 at 18 to 1.13 at 50 and climbs back to 1.32 at 85. With decreasing_differences it falls from 1.54 to 1.13 and stays there.

Predicted claims for a car of power 10 over one of power 5, with everything else the same.
```

```python
density = sg.s("LogDensity", k=8)
sg.interaction(power, density, constraint=C.increasing_differences)
```

Under `increasing_differences` the ratio never falls. It was 1.18 where 10 people
live to the square kilometre, 1.26 where 1,000 do and 1.17 in the densest towns.
With the rule it is 1.15, 1.24 and 1.24.

```{figure} ../images/interaction-rules/increasing_differences.png
:name: fig-interaction-increasing-differences
:alt: Predicted claims at power 10 over power 5 by population density on freMTPL2. Without the rule the ratio falls, rises to 1.26 at 1,000 people per square kilometre and falls again to 1.17. With increasing_differences it rises from 1.15 to 1.24 and stays there.

The same ratio by population density.
```

- Where the higher value has the *lower* prediction the ratio is below 1.0, and
  `decreasing_differences` makes the gap grow.
- A factor's two levels are in the order they are listed, alphabetical unless
  `levels=` says otherwise. The summary says which is over which, as `M over F`.
- On a link other than the log, the rule is on the difference between the linear
  predictors.

### A cap on the interaction

```python
sg.interaction(age, region, constraint=C.cap(0.8, 1.25))
```

Corsica (`R94`) has 242 rows of drivers of 25 or under. Without a rule, the
interaction multiplies a Corsican driver's prediction by 1.75 at 18 and by 0.77
at 40. With the cap it multiplies by 1.25 and by 0.83, and no region's curve
leaves the bounds at any age. The deviance goes from 162,176 to 162,179.

```{figure} ../images/interaction-rules/cap.png
:name: fig-interaction-cap
:alt: The relativity of the age by region interaction for Corsica, by driver's age. Without the rule it runs from 1.75 at 18 down to 0.77 at 40 and up to 1.36 at 64. With a cap of 0.8 to 1.25 it stays between 0.82 and 1.25.

The interaction's own relativity in Corsica, by the driver's age. The dashed lines are the cap.
```

A cap bounds the interaction's own relativities. The main effects multiply on
top, so it does not cap a prediction. With `against=` it is measured from
[last year's interaction](constrain-a-smooth.md#a-cap-against-last-years-interaction)
instead of 1.0.

A bound of exactly 1.0, as in `C.cap(1, None)`, says the interaction only ever
loads. It needs a value where the interaction *is* 1.0. Along a whole spline or
ordered term it only averages 1.0, so put the term on a stretch:

```python
sg.interaction(age.below(30), area, constraint=C.cap(1, None))
```

### A step limit on the interaction

```python
bands = ["18-20", "21-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"]
age_band = sg.term("AgeBand", sg.OrderedCategorical(order=bands, basis=sg.Spline(k=7)))
sg.interaction(age_band, region, constraint=C.max_step(0.1))
```

With age in eight bands, Corsica's prediction against region `R24`'s drops by
31% from 21-25 to 26-30. With `max_step(0.1)` no step between neighbouring bands
is more than 10% up or down. The deviance goes from 162,325 to 162,333. Like a
cap, it is about the interaction: the main effect of the bands steps on top.

Along a spline, say the distance the limit is for:

```python
sg.interaction(age, region, constraint=C.max_step(0.02, per=1))
```

In every region, the interaction changes by no more than 2% for each year of
age, at any age. Where both inputs are splines, the limit holds along each, and
`per=` counts in that input's own units: on age by vehicle power, 2% for each
year and 2% for each unit of power. An ordered term's steps are still from each
level to the next, whatever `per=` is.

### What the summary says of a rule

`summary()` has one line for it under the interaction's heading. `SuperLSS` says
the same in the `note` column, level by level and without `qp`:

```text
  mono=cap(0.8, 1.25) (qp, held: 8 of 714 checkpoints bind, moved it by at most 40.2%)
```

| It says | It means |
|---|---|
| `held: 8 of 714 checkpoints bind` | The fit keeps the rule, and it changed the fit. Checkpoints are the inequalities the fit held |
| `moved it by at most 40.2%` | The most the rule changed the interaction on a training row, from the fit without it at the same smoothing, leaving out the change common to all rows. `SuperGLM.fit` makes no such fit and leaves this out |
| `not needed: none of 714 checkpoints binds` | The interaction keeps the rule on its own |
| `not met`, or `could not be applied` in `SuperLSS` | The coefficients shown break the rule; the fit also says that it did not converge |
| `not enforced: fit_path` | A path fits without the rule |

- The smoothing is chosen without the rule, and the standard errors are those of
  the fit without it, as for every fit-time rule.
- Along a spline the rule holds everywhere inside the range the model was fitted
  on, and can act a few percent before it must where the curve bends. Between
  factors and ordered terms it is exact.
- A level or a cell with no response is still reported as separated. See
  [Separated cells](#separated-cells-exposure-without-response).

## Choosing a factor-varying curve

`SplineCategorical` and `FactorSmooth` answer related but different questions:

| Need | API | Main spline | Sparse-level behavior |
|---|---|---|---|
| Reference-coded fixed interaction | `SplineCategorical` | Model-dependent | No pooling |
| Fully penalized random curves | `FactorSmooth(..., basis="fs")` | Optional | Wiggle and null-space directions shrink |
| Centered deviation curves | `FactorSmooth(..., basis="sz")` | Required | Wiggle shrinks; polynomial null space remains (shrinks with `select=True`) |

Here `basis=` chooses the factor-smooth construction. `kind=` chooses the
continuous marginal spline family; this release supports `kind="ps"` for both
factor bases. SZ means “sum to zero”: it is a continuous rating curve for each
level, not a finite two-way rating table.

If a parent term carries a fit-time shape rule that must hold across its
interactions (`Constraint.fit.*.with_interactions`), choose `SplineCategorical`,
`TensorInteraction`, `CategoricalInteraction` or `NumericCategorical`. A
`FactorSmooth` and a `PolynomialCategorical` are refused for a reaching rule;
see [A rule that reaches the interactions](constrain-a-smooth.md#a-rule-that-reaches-the-interactions).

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
every value of `age`, the fitted regional deviations sum exactly to zero, so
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
`unseen="error"` to reject it with its label. Missing values always fail.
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

`random_effects="population"` removes `RandomEffect` and `FactorSmooth`
contributions while retaining fixed effects and the global spline. For SZ,
that is the global curve, adjusted as described next when the training data
cannot identify some levels.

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

The population curve's level can trade against the intercept in the same way:
the fit predicts the same values whichever way that constant is split. When it
can, `summary()` gives the intercept no standard error, and the global curve's
native report (`term_inference()`, `relativities(with_se=True)` and
`simultaneous_bands()`) keeps its values but gives no standard errors, intervals
or band, and the summary prints no curve-error range for it. Centring removes
only that constant: where the data determine the curve's shape, read it, with
its errors, from `term_inference(name, centering="mean")` (add
`simultaneous=True` for its band) or
`relativities(with_se=True, centering="mean")`. If another term can also trade
the shape, for example a second spline of the same column, the centred errors
are blank too.

If every level is in this position, or has a line that separates the response
(next section), no level identifies the population curve.
Its unpenalized part is then set by a convention: each level's unidentified
part is zero. Away from the levels' own values, the curves still depend on
where the fit landed along the global smooth's unpenalized curve, wherever
that curve is not a polynomial. The fit warns, and the warning names the
remedy: `select=True` on the term, described below.

To give a level its own curve, give it weighted rows at enough distinct values.

### SZ levels whose line separates the response

Under a log link with zero responses (Poisson, Tweedie, negative binomial), or
under a binomial link, an SZ level's unpenalized straight line can separate
the response. Two examples are a level with no claims, and a level whose claims
all sit at one value of the variable with its other rows to one side. The
likelihood then keeps increasing along that line, so the level's fitted values
move toward zero (or one) for as long as the fit runs.

- The fit warns with a `SeparationWarning` that names these levels and the
  remedy, `select=True` on the term.
- `separation="ignore"` silences the warning; `separation="error"` does not
  refuse the fit for this case.
- The population curve leaves these levels out of its average, so it does not
  follow their lines.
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

A level with few rows, or few claims, gives an unpenalized part of its curve
little or nothing to estimate it from. On the first 3,000 training policies of
the French motor book, with a vehicle-age curve by region, 12 of the 22
regions had no claim or had all their claims at a single vehicle age. These
are the held-out results on the remaining policies (Poisson, claim frequency):

| How the region enters | Held-out deviance | Gini |
|---|---|---|
| `FactorSmooth(basis="sz")`, lines unpenalized | 40,604 | 0.076 |
| `FactorSmooth(basis="sz", select=True)` | 34,201 | 0.163 |
| `FactorSmooth(basis="fs")` | 34,332 | 0.182 |
| `re("Region")`, no factor smooth | 34,201 | 0.163 |
| `cat("Region")`, no factor smooth | 79,099 | 0.075 |
| `cat("Region")` with a vehicle-age curve by region (`SplineCategorical`) | 80,724 | 0.084 |

The `select=True` and `re("Region")` rows are different models that nearly
coincide: `select=True` shrinks each region's vehicle-age curve to about an
intercept, which is what `re()` fits, and their deviances are 34,200.7 and
34,200.8.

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
- To keep a categorical term, merge sparse levels into similar ones with
  `Categorical(grouping=...)`.
- When no level of a group is identified, every level being thin or separated,
  the population curve is a convention, not an estimate. With several `sz`
  terms on that group it is not unique, because the fit splits each level's
  constant between the terms. Use `select=True` or `basis="fs"` there.

## Separated cells: exposure without response

A crossed categorical cell that carries exposure but whose responses all sit
on the response boundary — no positive claim under a log-link Tweedie or
Poisson fit — has **no finite maximum-likelihood effect**. The likelihood
keeps improving as the cell's coefficient walks toward −∞, so IRLS drifts
until the objective stagnates and the cell's fitted values collapse to zero.
The same applies to a main-effect level with exposure and no positive
response; interactions just make such cells far more common. This is the
classical nonexistence problem for log-linear MLEs (Haberman 1974; Fienberg &
Rinaldo 2012), the binomial version of which is complete/quasi-complete
separation (Albert & Anderson 1984).

The fit is checked for this **at build time, before any IRLS iteration**,
controlled by the `separation` constructor parameter:

```python
model = SuperGLM(
    features={"make": Categorical(), "region": Categorical()},
    interactions=[("make", "region")],
    separation="error",  # "warn" (default) | "error" | "ignore"
)
```

- `"warn"` (default) fits anyway and, before the fit is installed on the
  model, emits one `SeparationWarning`. For each separated level or cell it
  gives its rows, their weight total when the weights are not all one, its
  exposure (the sum of `exp(offset)` over its rows, each row once, under a
  log link with an offset), the response total its rows would expect at the
  base level's rate, and the response total the fit gives them, which is
  where the fit stopped, not an estimate. The base-rate figure is what
  `predict` gives those rows with the level set to the base (both parents to
  their base for a cell); it is left out when the base is itself separated,
  or when the move takes a row into an empty or separated crossed cell,
  whose rate the data do not set. Both totals weight each row by its
  `sample_weight`, whatever `weight_semantics` says, and the line says so when
  the weights are not all one. On a log link, a level no crossed term
  involves also states its fitted factor against the base. A total past
  float64's range reads "beyond float64". It says what to do, with a
  grouping call for the first separated level. Raised as an error, the
  warning leaves the model's previous fit in place.
- `"error"` refuses the design with a `SeparationError`, before any fit.
- `"ignore"` disables the check and every notice of it.

The fit keeps the level: its coefficient, its prediction in `predict` and its
factor in the rating tables are what the fit reached. `summary()` flags its
row `SEP` (the workbook's Warning cell reads `Separated`, the editor's
summary `SEP`) and leaves its standard error, z, p-value and interval blank,
as do `term_inference()` and `relativities(with_se=True)`, for main effects
and crossed cells: a Wald statistic has no finite reference there (Hauck and
Donner 1977). Any other reported contrast that the rows outside separated
levels and cells leave undetermined moves with it, and is flagged and
blanked the same way: every relativity against a separated base, the
intercept then, a parent's main effect beside a separated cell in its base
row or column. The test is Lenth's estimability test (as `predict` reads its
rows) on the term, its categorical parents and the intercept. Every other
number is unchanged. `centering="mean"` centres on the levels whose contrast
against the base is determined. With a separated base, every level — native
and centred — stays blank because their covariance is measured through the
walked base (entries around `1e14`). Choose a healthy base with responses
off the boundary (such as the default `base="most_exposed"`) to get the
other levels' standard errors; the post-fit warning names this remedy. A
rating-table block notes the factors `summary()` flags (a factor fixed at 1
is never one) and the separated levels or cells they move with, and
`predict` warns once per call that reaches one, a row an `unseen="base"`
label or a declared level with no rows sends there included.

Limits. A level separated only jointly with another term (two factors that
coincide on the claim-free rows, or a slope by a claim-free category) is not
flagged: the test covers a term, its categorical parents and the crossed
terms beside it, and such cases keep the figures an unflagged fit shows. A
model saved before these flags existed keeps its crossed-cell figures and
its REML weak-identification labels until it is refitted. A binned
(`discrete=True`) fit's totals score the level's rows exactly, as `predict`
does, not through the fitted bins.

Remedies: collapse the affected levels into neighbours
(`Categorical(grouping=collapse_levels(X["make"], groups={"B+C": ["B", "C"]}))`),
model the crossed factor with a `RandomEffect` (its ridge bounds every cell),
or bound a main effect with a fit-time cap (`Constraint.fit.cap`) or the term
with a selection penalty. Penalised terms, and capped levels in `fit` and
`fit_reml`, are exempt from the check because their optima are finite;
`fit_path` fits without its caps, so it reports a capped level as separated.
A crossed cell whose separating directions are all blocked by capped or
penalised parents (or a selection penalty on the crossed term, or a cap that
reaches it with `.with_interactions`) is exempt as
well; a cell that can still separate through unpenalised, uncapped parents or
its own free cross column is still reported.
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

Separation the design scan cannot see — for example a numeric 0/1 indicator
column whose active rows have no positive response — is caught on the fitted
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
nonzero one. A range where every response of a binomial is 1 is held the same
way, and off the boundary is then a response other than 1.

- Before the first and past the last covariate value where the level has a
  response off the boundary, the curve keeps its value at that point, in the
  fit and in `predict()`. A spline does the same past its training range
  (`extrapolation="clip"`).
- Between two values with responses off the boundary, the curve takes the
  smoothest path that joins its two sides.
- The factor's base level has no curve of its own: its curve is the main
  effect's, which every level shares. Its ranges are found on the main effect
  alone and named as approximate, "left to the smoothing penalty", but not
  held, and `separation="error"` does not refuse on them. To have them held,
  choose a base that does not separate.

A `SeparationWarning` names the term, the level and the range, for example
`'VehAge:VehBrand', level 'B12': VehAge 23 to 48 (21 rows, total weight 15.04,
every response 0): held at its value at VehAge 22`. A range the fit cannot hold
is named too, as "left to the smoothing penalty". The hold applies whatever
else bounds the term, a selection penalty included. `separation="ignore"`
leaves these curves free, as earlier versions did, and `separation="error"`
refuses the design in `SuperGLM` (in `SuperLSS` it warns and fits). To let the
data shape these ranges, merge the level into a similar one or drop the
interaction.

#### A range the build does not hold

A range can pass that search and its predictions still fall to almost nothing.
The curve's spline spreads each response over the values near it, so responses
just outside a range hold the curve inside it a little: enough for the range
not to count as one nothing holds, too little to keep the prediction up. Once
the model is fitted, each range where a level's responses are all 0 is read
again, and a `SeparationWarning` names one where the level's curve goes below a
hundredth of its value beside the range:

```text
Predictions driven to almost 0 in a spline-by-factor term: 1 level(s) have a range of the covariate where every response is 0 and the fitted curve goes below 0.01 times its value beside the range:
  'DrivAge:Area', level 'B': DrivAge 80 to 90 (412 rows, total weight 412, every response 0): driven to 8.7e-05 of its value at DrivAge 79
```

The predictions are named, not changed: this curve is not held, and
`separation="error"` does not refuse it. The value beside the range is the
lower of the two at the nearest values with a response. A binomial's is read on
its odds. Comparing with the level's own value leaves out a level that is low
everywhere, and the hundredth leaves out a range that is only thin, where the
smoothing keeps the curve up. The base level is named where every other level
with a response on the range has a curve that rises to make up for the fall.
A range held at "the smooth interpolation" of its two sides is named again
here when that interpolation itself goes below a hundredth.

In `SuperLSS` each line starts with its parameter, as in
`'theta:DrivAge:Area'`, and a Tweedie's dispersion is named where it rises past
a hundred times its value, the way responses of 0 send it.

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
