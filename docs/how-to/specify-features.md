# Feature Types

Choose the simplest feature type that matches the shape you want in the fitted
model.

## Declaring terms

`SuperGLM` and `SuperLSS` take the same terms in two forms: a dict keyed by
column, or a list of term helpers. Use whichever reads better. The same model
written either way gives the same fit, bit for bit.

```python
from superglm import Categorical, GammaLS, Spline, SuperGLM, SuperLSS, cat, s

spline_feats = ["DrivAge", "VehAge", "BonusMalus"]
cat_feats = ["Area", "VehBrand"]

# A dict, keyed by column
features = {c: Spline(k=10) for c in spline_feats} | {c: Categorical() for c in cat_feats}
# A list of term helpers
terms = [s(c, k=10) for c in spline_feats] + [cat(c) for c in cat_feats]

glm = SuperGLM(family="poisson", features=features)
glm = SuperGLM(family="poisson", terms=terms)

lss = SuperLSS(GammaLS(), mean=[features])
lss = SuperLSS(GammaLS(), mean=terms)
```

To change one entry, build the dict and then replace that entry. It keeps its
place, so the other columns stay where they were.

```python
spline_feats = ["DrivAge", "VehAge", "BonusMalus"]
cat_feats = ["Area", "VehBrand"]

features = {c: Spline(k=10) for c in spline_feats} | {c: Categorical() for c in cat_feats}
features["BonusMalus"] = Spline(k=12, knot_strategy="quantile_tempered")
```

A list holds interactions beside the main effects. Declare each column once and
pass the term objects (or stretches such as `age.below(30)`) to
`sg.interaction(...)`:

```python
import superglm as sg

age = sg.s("DrivAge", k=10)
veh_age = sg.s("VehAge", k=10)
area = sg.cat("Area")

terms = [
    age,
    veh_age,
    area,
    sg.interaction(age, veh_age),
    sg.interaction(age.below(30), area),
]
glm = sg.SuperGLM(family="poisson", terms=terms)
```

See [Interactions](specify-interactions.md#an-interaction-on-part-of-a-term)
for stretched interactions and
[finding where an interaction stops](specify-interactions.md#finding-where-an-interaction-stops)
with `sg.change_point()`.

`ti` also joins two smooths by column name, `interaction(spec)` takes any
explicit interaction class, and a family helper takes a dict and interactions
together.

```python
from superglm import SplineCategorical, interaction, ti

terms = [
    s("DrivAge", k=10),
    s("VehAge", k=10),
    cat("Area"),
    ti("DrivAge", "VehAge"),
    interaction(SplineCategorical("DrivAge", "Area")),
]
glm = SuperGLM(family="poisson", terms=terms)

features = {"DrivAge": Spline(k=10), "VehAge": Spline(k=10), "Area": Categorical()}
glm = SuperGLM(
    family="poisson",
    features=features,
    interactions=[("DrivAge", "VehAge"), ("DrivAge", "Area")],
)
lss = SuperLSS(GammaLS(), mean=[features, ti("DrivAge", "VehAge")])
```

A factor smooth goes in the list as `interaction(FactorSmooth(...))`. It reads
its variable and group columns itself, so its group needs no term, and with
`basis="fs"` its variable needs none either. A term on the group is redundant:
the factor smooth carries each level's intercept.

```python
from superglm import FactorSmooth, SuperGLM, interaction, re

terms = [
    re("VehBrand"),
    interaction(FactorSmooth("DrivAge", group="Region", basis="fs", k=6)),
]
glm = SuperGLM(family="poisson", terms=terms, selection_penalty=0.0)
```

One list can declare a frequency model and the mean of a severity model:

```python
terms = [s("DrivAge", k=10), s("VehAge", k=8), cat("Area"), ti("DrivAge", "VehAge")]

frequency = SuperGLM(family="poisson", terms=terms)
severity = SuperLSS(GammaLS(), mean=terms, scale=[s("DrivAge", k=8)])
```

- Declaration order is design column order: the main effects in the order you
  declare them, then the interactions in theirs.
- A bare column name, such as `"Density"`, declares a numeric linear term. Use
  `cat("Area")` for a categorical.
- A dict passed to a family helper adds `term(column, spec)` for each entry,
  in the dict's order.
- A column can be declared once. A second declaration, in a dict or as a term,
  raises an error.
- A column label can be anything a dict key can be, so a frame whose columns
  are numbered takes `s(0)` or `{0: Spline()}`. Results show a term by its
  label's text, so two labels that read alike, such as `0` and `"0"`, raise an
  error. Interactions take the same labels.
- Declare each interaction once per two columns (different stretches on the
  same two columns are allowed with distinct `name=` values).
  `ti("DrivAge", "VehAge")` and `ti("VehAge", "DrivAge")` are the same term.
  In `SuperGLM` a second one raises an error; a `SuperLSS` family helper keeps
  both whole-term declarations with a warning, while refusing the same stretch
  declared twice.
- An interaction cannot go in a dict. Put it in the list as `interaction(a, b)`,
  `ti(...)` or `interaction(spec)`.
- `ti` takes two `s(...)` terms. For an `OrderedCategorical` with a spline
  basis, declare the tensor with `interaction(band, age)` or
  `interaction(TensorInteraction("band", "DrivAge"))`.
- `terms=` replaces `features=` and `interactions=`, so a model takes one or
  the other.
- `n_knots=`, `degree=` and `categorical_base=` configure only the
  `splines=` shorthand. With `terms=`, set them on each term, as in
  `s("DrivAge", n_knots=8)`.
- A factor smooth's group needs no term: a term on the group is redundant,
  because the factor smooth already carries each level's intercept.
  `SuperGLM` refuses `cat(...)` or `re(...)` there; any other term, and any
  term in `SuperLSS`, fits with a warning that names the term to drop.
  `basis="sz"` needs a spline on its variable, as in
  `s("DrivAge", kind="ps", k=7)`.

## Splines

`Spline(kind, k)` is the main public spline API. `k` is the public basis size
in the mgcv sense; the fitted smooth then absorbs the identifiability
constraint.

```python
Spline(k=10)                              # no kind: a cubic regression spline
Spline(kind="ps", k=14)                   # P-spline
Spline(kind="bs", k=14)                   # integrated-derivative B-spline smooth
Spline(kind="cr", k=10)                   # cubic regression spline
Spline(kind="ns", k=10)                   # natural spline
Spline(kind="ps", k=14, select=True)      # REML + double-penalty shrinkage
Spline(kind="cr", k=12, m=(1, 2))         # multi-order penalty
```

To check whether `k` is large enough on a fitted model, call
`model.curve_check()`: without refitting, it reports for each curve whether
more functions, better placed knots (`knot_strategy="quantile_tempered"` or
`knots=`), or values held off the curve would save deviance on new rows; see
[Check the size of a curve](check-the-size-of-a-curve.md).

`kind` defaults to `"cr"`, so `Spline(...)` and `s(...)` with no `kind` give a
cubic regression spline. Before 0.40 they gave a P-spline; pass `kind="ps"` to
keep that fit. See the
[migration note](../development/migrations/default-spline-kind-cr.md).
For repeating cycles such as months, weekdays or hours of the day, pass
`period=` to close the curve across the join; see
[Months, weekdays and hours](#months-weekdays-and-hours).

### Which spline kind to choose

| Kind | Use when | Notes |
|------|----------|-------|
| `"cr"` | the default; you want a cubic regression spline / mgcv-style `cr` basis | natural boundary constraints plus identifiability; always cubic, so a `degree` other than 3 is refused, and penalty orders `m` go up to 3 |
| `"ps"` | you want a P-spline, or a degree other than 3 | P-spline with difference penalty |
| `"bs"` | you want a proper B-spline smooth / mgcv-style `bs` basis | integrated-derivative penalty on the same raw B-spline geometry |
| `"ns"` | you want a natural spline with fixed natural boundaries | does not support monotone fitting |

### Knot strategies

| Strategy | Description |
|----------|-------------|
| `"uniform"` | evenly spaced interior knots |
| `"quantile_rows"` | more knots where the training data is dense |
| `"quantile_tempered"` | blend between uniform and quantile placement |

`quantile_tempered` with a small `knot_alpha` is often a good pricing default
for skewed variables like Bonus-Malus.

A P-spline on stated knots (`knots=[...]`) or on a quantile rule uses the general
difference penalty when its knots are unevenly spaced. The usual difference
penalty measures wiggliness only on evenly spaced knots. With uneven knots, its
pull on a heavily smoothed fit points towards a shape set by where the knots
fall. The general penalty of Li and Cao (2022), "General P-splines for
non-uniform B-splines" (arXiv:2201.06808), pulls towards a straight line
wherever the knots sit. Evenly spaced knots keep the usual penalty however they
were placed, so passing `fitted_knots` back with `fitted_boundary` reproduces
the fit. On knots too uneven for the general penalty, such as quantile knots on
a heavily skewed column, the usual penalty is used with the straight line taken
out of it, so a heavily smoothed fit is still a straight line.
A fit on stated or quantile knots can change in 0.40, so refit and compare. See
the [migration note](../development/migrations/general-pspline-penalty.md).

For derivative-penalty splines (`cr`, `bs` and `cr_cardinal`) of order at most
two on unevenly spaced knots, such as `"quantile"` on a heavily skewed column,
`SuperGLM` lowers its search box floor automatically so the curve is not held
too stiff.

### `select=True`

`select=True` adds mgcv-style double-penalty shrinkage to the spline term. This
is the REML-native way to let a smooth shrink toward linear or zero while
staying in the `fit_reml()` workflow.

### Cardinal cubic regression splines

`Spline(kind="cr_cardinal")` uses the same parameterisation as
[mgcv's `bs="cr"`](https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/smooth.construct.cr.smooth.spec.html),
which represents the spline by its values at the knots. SuperGLM's
`kind="cr"` uses a B-spline basis with natural boundary conditions.

For example, fit a cardinal spline to a curved response and predict at two
points within the observed range:

```python
import numpy as np
import pandas as pd
from superglm import Spline, SuperGLM

x = np.linspace(0, 1, 100)
X = pd.DataFrame({"x": x})
y = np.sin(2 * np.pi * x) + np.random.default_rng(42).normal(0, 0.1, len(x))
model = SuperGLM(
    family="gaussian",
    selection_penalty=0,
    features={"x": Spline(kind="cr_cardinal", k=8, m=2)},
)
model.fit_reml(X, y)
prediction = model.predict(pd.DataFrame({"x": [0.25, 0.75]}))
```

The cardinal basis supports only the second-order penalty (`m=2`) and has
no fit-time shape constraints.

### Multi-order penalties with `m=`

`m` can be a single integer or a tuple. With a tuple, the spline emits
multiple penalty components on the same coefficient block, each with its own
REML smoothing parameter.

```python
Spline(kind="cr", k=12, m=2)
Spline(kind="cr", k=12, m=(1, 2))
Spline(kind="ps", k=14, m=(2, 3))
```

Current limitations:

- `select=True + m=(...)` is supported for tuples allowed by the selected
  spline class (for example, `m=(1, 2)` for P-splines and cubic regression
  splines). It produces separate null-space and derivative-order penalty
  components, each with its own REML lambda. Per-class order limits still
  apply.
- tensor interactions with multi-order spline parents are not yet supported

### Polynomial ranges (`polynomial_ranges=`)

`polynomial_ranges=` pins a spline to a simple polynomial on chosen stretches
of the axis. Everywhere else the term stays the ordinary penalised smooth, and
REML still chooses its smoothing parameter.

```python
from superglm import PolynomialRange, Spline

Spline(kind="bs", k=12, polynomial_ranges=[
    PolynomialRange(25, 35, degree=1),   # a straight line from 25 to 35
    PolynomialRange(65, 75, degree=0),   # flat from 65 to 75
])
```

- `degree` is 0 (flat), 1 (line), 2 (quadratic) or 3 (cubic), and at most the
  spline's own degree.
- `join` sets how the curve meets the range at each edge:
  - `"tangent"` (the default): the curve leaves the range along its slope, so
    there is no corner. A degree-1 spline has no slope to carry, so it needs
    `"kink"`.
  - `"kink"`: the curve stays continuous, but its slope may change at the
    edge, so there can be a corner.
  - `"smooth"`: the curve keeps the spline's own smoothness at the edge, which
    can pull the range and its neighbours towards each other.
- Ranges must lie inside the fitted range of the feature and must not overlap.
  Two ranges may share an edge; they always meet there at a corner, because two
  shapes joined any more smoothly would be forced into one.
- Each range needs at least `degree + 1` distinct values of the feature inside
  it.
- A binned fit (`discrete=True`) sees one value for each bin, so a range
  counts those, not the raw values. The bins are equal-width when those
  already follow the pieces of the curve and none is crowded, when `n_bins`
  is below four, or when at least `n_bins` pieces of the curve hold rows;
  otherwise they follow the knots and the data, each represented by the
  average of its rows (counted by their frequency weight; see
  [Choosing a fitting path](choose-a-fitting-path.md)). On those bins a range,
  and each stretch beside one, is split at its own values into as many
  pieces as it needs values, so it has enough whenever its rows below the
  column's largest value do. Equal-width bins promise no such thing: a
  narrow range can hold no bin centre at all.
- The stretches outside the ranges need data too. A fit that would leave one
  of them undetermined is refused by name.
- The penalty leaves the pinned ranges alone, so a pinned quadratic is not
  shrunk towards a line.
- Only `kind="bs"` and `kind="cr"` take ranges.
- Ranges cannot be combined with `select=True` or with a shape constraint.
- In `SuperGLM` a spline with ranges cannot be a parent of an interaction in
  this version. Declare the interaction on a spline without them.
- In `SuperLSS` an interaction can take a parent with ranges, and keeps the
  ranges: the interaction is a polynomial of the declared degree there too.

On an `OrderedCategorical` with a spline basis, the edges may be band names;
each name resolves to that band's position on the axis:

```python
OrderedCategorical(
    order=["A", "B", "C", "D", "E", "F"],
    basis=Spline(kind="cr", k=6, polynomial_ranges=[PolynomialRange("B", "E", 1)]),
)
```

The editor's shape icons write these ranges for you; see
[Editing a Fitted Model](../tutorials/edit-a-model-in-the-browser.md).

### A jump or a kink

Add `.jump(at=x)` to allow a step at `x` (values equal to `x` sit above the
step), or `.kink(at=x)` to allow a sudden slope change at `x`. Pass
`sg.change_point()` to let the fit find the place.

```python
import numpy as np
import pandas as pd

import superglm as sg

rng = np.random.default_rng(7)
df = pd.DataFrame({"age": rng.integers(18, 86, 60_000).astype(float)})
eta = -0.8 + 0.15 * np.sin(df["age"] / 9) - 0.4 * (df["age"] >= 25)
eta += 0.04 * np.maximum(df["age"] - 65, 0)
y = rng.poisson(np.exp(eta)).astype(float)

step = sg.change_point(within=(20, 35))
age = sg.s("age").jump(at=step).kink(at=65)

model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[age])
model.fit_reml(df, y)
print(model.summary())
```

```{figure} ../images/points/jump_and_kink.png
:alt: The fitted relativity of age in a simulated book, as two curves over the observed average at each age. The spline alone slides down across the early twenties and bends up around 65. With the jump and the kink, the curve drops in one step at 25 and turns a corner at 65.

The spline alone spreads the step over neighbouring ages.
```

`summary()` prints a coefficient row and an explanatory line for each point:

```text
  Term                  coef    std err        z    P>|z|    [0.025    0.975]
  age              [spline, 11 params, chi2(6.4)=156.7, p=<0.001]
  age[kink at 65]     0.0283     0.0125    2.258    0.024     0.004     0.053
  age[jump at 25]    -0.4072     0.0516      ---      ---       ---       ---

age: At 65, the slope of the log relativity rises by 0.0283 per unit.
age: At 25, the relativity just above the jump is 0.665 times that just below it; 25
itself is above.
Change point on age: 25, the position that fits best of the 16 searched, from 20 to
35. Positions that fit about as well (within 7.35): 25. Standard errors take the
position as given and do not account for the search.
```

- **Reading the numbers:** coefficients are on the linear-predictor scale (step
  size for a jump, slope change for a kink); the sentence reports a jump as a
  relativity. Typed places get a Wald test and interval; found places get
  neither (their SE treats the place as fixed). The same values live on
  `model.term_inference("age").points`.
- **Multiple points, rules and interactions:** a term accepts several jumps or
  kinks at distinct places (not both at the same place). A shape rule crossing
  a jump applies to it too (`increasing` allows upward jumps only; split the
  rule with `.below(25) & .above(25)` to leave the jump free). Interactions
  read the smooth curve without its jumps or kinks.
- **Rating tables, editor and `SuperLSS`:** rating tables start a band at each
  jump or kink; dragging the curve in the editor keeps their size. `SuperLSS`
  accepts jumps and kinks on any parameter: `summary()` prints a `jump at 25`
  line under the term with its size, standard error and note (also available on
  `model.term_inference("mean", "age").points`).
- **Search details and limits:** see
  [A jump or a kink the fit finds](constrain-a-smooth.md#a-jump-or-a-kink-the-fit-finds).

## Monotone Splines

If monotonicity is part of the model specification, prefer solver-backed
monotone fitting rather than post-fit repair.

```python
from superglm import BSplineSmooth, Constraint, CubicRegressionSpline, PSpline

BSplineSmooth(n_knots=8, constraint=Constraint.fit.increasing)   # QP
CubicRegressionSpline(n_knots=8, constraint=Constraint.fit.decreasing)  # QP
PSpline(n_knots=10, constraint=Constraint.fit.increasing)        # QP
```

See [Monotone Splines](constrain-a-smooth.md) for the full decision guide.

On a term with `missing="level"`, a relativity cap (`Constraint.fit.cap(0.7, 1.5)`) holds the blank rows' printed relativity inside the bounds too (and `summary()` notes when the level sits on its cap), whereas shape rules such as `decreasing` leave the level unconstrained. On a numeric or ordered term, a cap against a reference model or one reaching interactions leaves the blank-row level unconstrained and warns; on a `Categorical`, `(missing)` is constrained like any other level (against a reference model where that model had `(missing)`). See [Rate policies with a blank value](rate-blank-values.md).

## Polynomial

Orthogonal polynomials are a good option when the shape is simple and stable.
The basis is orthonormalized against the training `sample_weight`, so the
per-power coefficient estimates are uncorrelated (exactly under fixed weights,
approximately at the IRLS working weights) and the classic "is the cubic
needed?" drop test reads cleanly from the per-power z-statistics. When exposure
enters through an offset (`offset=np.log(exposure)`, the documented count
workflow) `sample_weight` stays at ones, so the basis is orthonormalized
against the row-count measure.

```python
Polynomial(degree=2)            # common quadratic pricing curve
Polynomial(degree=3)            # cubic
Polynomial(powers=[1, 2, 4])    # keep the linear, quadratic and quartic components
```

`powers=` selects orthogonal *components*: the basis is built up to
`max(powers)` and the stated components are kept, so under fixed weights
dropping a middle power leaves the retained coefficients unchanged. Excluding
power 3 excludes the degree-3 orthogonal component, not the raw `x**3`
monomial. Dropping powers by their z-statistics is response-driven selection —
validate out-of-fold or state the powers from the plan. The standardization is
a main-effect property: interaction blocks built from polynomial margins are
products of components and are not themselves weight-orthonormal.

## Piecewise

`Piecewise(breaks=[...])` fits a continuous kinked line on stated breakpoints:
one coefficient per knot, each the log relativity of that knot against the
base knot. Free joins are already a binned `Categorical` and smooth joins are
already a `Spline`; this is the remaining cell — continuous, deliberately not
smooth, with every kink a stated, testable input.

```python
Piecewise(breaks=[3000, 6000, 12000])   # stated kinks — the filed form
Piecewise(breaks=4)                     # exploratory: weighted-quantile placement
```

Because stated breaks are *inputs*, the design stays linear in every parameter
and each per-knot Wald row is ordinary regression inference — none of the
estimated-breakpoint machinery (Muggeo 2003, *Stat. Med.* 22:3055–3071) is
needed, and none of its corrections apply.

On the numeric axis a `Piecewise` is deliberately degree-1 only: the exported
knot rows *are* the model under linear interpolation, so the workbook alone
reproduces every prediction exactly. Any higher degree would break that
workbook-alone contract, so a numeric-axis `degrees=` other than all-1 refuses
loudly. Higher-degree shapes on a numeric axis belong to `Spline`, which can
carry [a jump or a kink](#a-jump-or-a-kink) as well. `Piecewise` also accepts
`missing="level"` or `missing="average"` directly for blank numeric values (see
[Rate policies with a blank value](rate-blank-values.md)).

### A break the fit finds

Place `sg.change_point()` inside `breaks=` to let the fit choose the break
between its neighbouring breaks (inside `within=`).

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(2)
df = pd.DataFrame({"BonusMalus": rng.integers(50, 151, 20_000)})
log_mean = -2 + 0.04 * np.minimum(df["BonusMalus"], 85) - 0.01 * np.maximum(df["BonusMalus"], 100)
claims = rng.poisson(np.exp(log_mean))

knee = sg.change_point(within=(70, 95))
bonus = sg.term("BonusMalus", sg.Piecewise(breaks=[60, knee, 100]))
model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[bonus]).fit(df, claims)
print(model.change_point(knee).position)
```

The fitted predictions, rating table and standard errors match typing that
break, while `summary()` omits the Wald test and lists which places fit about
as well. Several found breaks stay in written order; up to 500 combinations are
tried directly, and above 500 exposure-weighted quantiles are tried instead
(narrow `within=` to try every value). A rule's stretch may end at a found
break (`C.increasing.below(knee) & C.flat.above(knee)`).

### Rules on the pieces

Pass `Constraint.fit` rules via `constraint=` (joined with `&`) to constrain a
piecewise line exactly between its knots:

```python
import numpy as np
import pandas as pd
import superglm as sg

C = sg.Constraint.fit
rng = np.random.default_rng(1)
df = pd.DataFrame({"BonusMalus": rng.integers(50, 151, 4_000)})
claims = rng.poisson(0.1 * np.exp(0.02 * (df["BonusMalus"] - 50)))

rules = C.increasing & C.max_step(0.04, per=1).above(60) & C.flat.above(100)
bonus = sg.term("BonusMalus", sg.Piecewise(breaks=[60, 80, 100], constraint=rules))
model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[bonus]).fit(df, claims)
print(model.summary())
```

Rules hold exactly across every segment (and beyond end knots under
`extrapolation="extend"`; clipped lines are level past end knots, where
`convex` and `concave` stop). Limits: stretches must end at knots; `cap` is
measured from the base knot and requires `extrapolation="clip"`; `max_step`
requires `per=`. Refused: `degrees=` other than 1, `.with_interactions`, a
change point not in `breaks=`, `cap(against=)`, `Constraint.postfit`, and rules
on a `Piecewise` inner basis of an `OrderedCategorical`.

## Categorical

Categoricals are one-hot encoded with a reference level. The entire factor is
treated as one group for selection and inference.

```python
Categorical(base="most_exposed")
Categorical(base="first")
Categorical(base="B")
```

With `missing="level"` or `missing="average"`, blank values take a trailing `(missing)` level (matching any literal `"(missing)"` label in the data); it is never chosen automatically as the base, and `base="(missing)"` requires a fitted level (under `missing="average"`, another level becomes the base with a warning; see [Rate policies with a blank value](rate-blank-values.md)).

### The level universe

A `Categorical` fits the levels it was *bound* to, not "the levels this
training slice happened to contain". Four sources bind that universe, in
precedence order:

1. **`levels=` on the term** — the stated universe.
2. **The column dtype** — a `pd.CategoricalDtype` (or a polars `Enum`) carries
   its declared categories through the frame boundary.
3. **A full frame** — `model.bind_levels(df)`, or `cross_validate` doing the
   same pass on its own input, resolved once and before any split.
4. **The training data** — per-fit inference, the historical fallback, still
   what a plain `fit` on a plain object column does.

`levels=` accepts exactly three shapes:

```python
import pandas as pd

from superglm import Categorical

Categorical(levels=["A", "B", "E", "F"])                        # a list or tuple
Categorical(levels=df["Area"])                                  # a Series or array
Categorical(levels=pd.CategoricalDtype(["A", "B", "E", "F"]))   # a dtype
```

A list or tuple *is* the universe, in the order given, so `base="first"` means
first-declared. A Series or array of plain object data contributes its sorted
uniques; a Series of *categorical* data contributes the dtype's declared
categories in dtype order, which is how a level that exists but was not sampled
still gets counted. A `CategoricalDtype` contributes its `.categories`. Labels must be unique. By default, a `NaN` anywhere in the source is an error — a level
cannot be missing; with `missing="level"` or `missing="average"`, blanks in the source are
ignored and `(missing)` need not be declared (see
[Rate policies with a blank value](rate-blank-values.md)).

An already-fitted encoder's vocabulary is a plain array, so pass it directly:

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder().fit(df[["Area"]])
area = Categorical(levels=encoder.categories_[0])
```

The encoder object itself is not a level source, and neither is
`pd.get_dummies` output: recovering a vocabulary by parsing dummy column names
is exactly the brittle step this argument exists to remove. Pre-one-hot-encoded
input is not accepted either — it bypasses the base level, the exposure
weighting, `grouping=`, and every other term-level semantic.

Typing the column once is the alternative to stating the universe on every term
that reads it: a bare `Categorical()` then carries the full universe, and so
does every interaction built on it.

```python
import pandas as pd

area_levels = pd.CategoricalDtype(["A", "B", "E", "F"])
df = df.assign(Area=df["Area"].astype(area_levels))
```

**This changes what an existing categorical-dtype column does.** The frame
boundary used to flatten such a column and discard its declared categories, so
typing the universe bought nothing and said nothing. Those categories now bind:
refitting on a column typed this way can produce pinned levels and the warning
that names them, and the level table gains their rows. Nothing changes for a
plain object column with no `levels=` — that path still infers per fit and
raises the same error on an unseen level at predict time.

### Levels with no training rows

A bound level that no training row carries — or that only zero-weight rows
carry — is **pinned to base** rather than rejected. No design column is emitted
for it (so no all-zero column and no rank-deficiency roulette), one warning
names it and the term, and its rows predict as the base level. It stays a
*known* level: `reconstruct()` reports it at relativity 1.0 and the summary
gives it a row whose `Fit` column reads `pinned`. Because no training rows
determine the level, its standard error and confidence interval are blank in
every report (`relativities(with_se=True)`, `term_inference()`, `summary()` and
the editor), in both `SuperGLM` and `SuperLSS`.

Training rows *outside* a bound universe are the opposite case and a hard
error. You declared the world; data exceeding it is a data bug, never something
to group or drop silently.

If the declared `base=` is the empty one, intercept and dummy sum would be
collinear, so the base falls back deterministically — to the most-exposed
observed level, or to the first observed level in universe order when
unweighted — with a loud warning. Coefficient identity moves; predictions do
not, and the swap is recorded in the summary.

### Unseen levels at predict time

```python
Categorical(levels=["A", "B", "E", "F"])                    # unseen level -> error
Categorical(levels=["A", "B", "E", "F"], unseen="base")     # unseen level -> base
```

`unseen="error"` is the default and keeps the historical `ValueError`. No
data-derived universe is ever complete against production, so `unseen="base"`
is the opt-in policy for that: rows carrying a level outside the universe
predict as the base level, and one warning per `predict` call names the novel
levels and how many rows they cover. It is deliberately never silent — a routed
row is indistinguishable from a genuine base row in the output, so the warning
is the only record that it happened. A blank is not an unseen level: `NaN`,
`None`, `pd.NA` and `pd.NaT` are refused under every `unseen=` policy unless
the term opts in with `missing=`. In an exported rating workbook, a term with
`unseen="base"` includes an `(any other level)` row at the base level's
relativity (and a named group uses that group's relativity).

**New levels can go to a group.** `unseen=` can also name a group of the term's
`grouping=`. A level the fit never saw, or a label the grouping does not list,
then takes that group's relativity, with one warning per `predict` call that
names the levels and how many rows they cover.

```python
from superglm import Categorical, collapse_levels

grouping = collapse_levels(df["Area"], groups={"Other": ["E", "F"]})
area = Categorical(grouping=grouping, unseen="Other")
```

A good group to name is one that pools the term's thin levels: a new level has
no rows of its own, and the pooled group's relativity is estimated from all the
thin levels' rows together. scikit-learn's `OneHotEncoder` applies the same
rule with `handle_unknown="infrequent_if_exist"`, where an unknown category maps
to the infrequent category, the pool of categories rarer than `min_frequency`,
if it exists
([scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)).

The fit checks the group, and refuses with a message that says what to do:

- an `unseen` group on a `Categorical` without `grouping=`;
- a name that is not one of the grouping's groups;
- a group with no level in the fit's level universe, which would leave new
  levels no relativity to take.

`OrderedCategorical` has no `unseen=` argument: a level outside its order is
refused at predict time. A `RandomEffect` gives a level it never saw a zero
group effect by default (not the average unseen level on a log link); see
[RandomEffect](#randomeffect).

The editor's **New levels →** control makes the same choice on a fitted model
without refitting; see
[Where New Levels Go](../tutorials/edit-a-model-in-the-browser.md#where-new-levels-go).

### CV and level universes

`cross_validate` resolves the universe for every categorical-family term that
does not already have one on the **full** frame before splitting, resolves
`base="most_exposed"` once there too, and stamps both onto every fold. **CV
scores therefore change wherever folds used to fail**: a level landing only in
one fold's test rows previously raised at predict time and, under the default
`error_score`, left that fold warned about and NaN-scored. It now completes,
and every fold reports the same base, so per-fold coefficients are comparable.
Sharing the level *set* across folds is R factor semantics — the
vocabulary is a property of the column, not of the training subset — and moves
no target information between folds. Everything that legitimately depends on
training rows (knots, penalty scaling, coefficients) still binds per fold.

For a filed model, state it on the term anyway: `levels=` plus an explicit
`base=` makes the term completely data-independent, so the same spec builds the
same design on any slice, in any order, at any refresh. Across folds or refits,
an opted-in term keeps its `missing=` setting and each fit decides again which
term holds the blank-row level; `cross_validate` warns when a validation fold
contains blanks for which that fold's fit had no level.

### True holdouts and level universes

`cross_validate` binds from the frame *it* is given, so a train/val/test carve
made before any CV needs the universe supplied from the outermost frame.
`bind_levels` is that pass, called by hand:

```python
from sklearn.model_selection import train_test_split

from superglm import Categorical, SuperGLM

model = SuperGLM(family="poisson", features={"Area": Categorical()}).bind_levels(df)

train, test = train_test_split(df, test_size=0.2, random_state=0)
model.fit(train.drop(columns="ClaimNb"), train["ClaimNb"])
model.predict(test.drop(columns="ClaimNb"))
```

Bind on the **full** frame, before the split. Every later fit — on any slice,
in any order — then shares one universe and one base identity, so a level
living only in the test rows is a known, pinned level instead of a predict-time
error, and coefficients from two slices are comparable. This is
fit-the-encoder-on-the-full-data, minus the encoder object: the vocabulary is
read once and stored on the term, and no encoded matrix ever leaves the model.

Only columns the model's features reference are scanned, and a feature column
missing from the frame is an immediate error. Precedence is unchanged —
`levels=` and a dtype-declared universe both outrank the binding, which fills
gaps and pins an unresolved `base="most_exposed"`. A frame value outside a
term's *declared* universe fails right here, with the same error the fit would
have raised, just earlier and louder. Calling `bind_levels` again replaces the
stored bindings.

`cross_validate` respects what is already bound: run it on the training slice
and its own pre-pass fills only the terms `bind_levels` did not reach, so every
fold keeps the full-frame universe.

```python
from sklearn.model_selection import KFold

from superglm import cross_validate

model = SuperGLM(family="poisson", features={"Area": Categorical()}).bind_levels(df)
result = cross_validate(model, train, train["ClaimNb"], cv=KFold(5))
```

### Collapsing Sparse Levels

`collapse_levels(...)` lets you merge sparse levels for fitting while keeping
the mapping back to original levels for inference and plotting.

```python
from superglm import Categorical, collapse_levels

grouping = collapse_levels(df["Area"], groups={"Rural": ["E", "F"]})
area = Categorical(base="most_exposed", grouping=grouping)
```

This is useful when a tariff factor has many thin levels but you still want a
single grouped factor inside the model. Interaction terms and interaction
screening use the same mapping: pass original labels at fit and predict time,
and each grouped interaction is built in the collapsed level geometry.

With a `grouping`, `levels=` declares the **raw**, pre-collapse universe, and
the grouping must cover every declared level or the build errors — a declared
level quietly falling through to itself is the silent identity mapping the
declaration exists to prevent. A grouping built from the full column, as above,
covers by construction.

When an unbound grouping is reused on a training subset, `term_inference()`
expands the groups present in that fit. It keeps every original member of a
fitted group, even a member absent from the subset, and omits groups with no
fitted level. Use `levels=` or `bind_levels(book)` to retain an absent group
in the fitted universe; its members then report the base level's value.

With `missing="level"` or `missing="average"`, `collapse_levels` ignores blanks
in the column and keeps `(missing)` as its own group unless `groups=` maps it
(on an `OrderedCategorical`, only a group named `"(missing)"` may hold blanks
and alternative blank spellings; any other group is refused when the term is
constructed). Whole-number code columns with blanks — which pandas casts from
integers such as `4` to floats such as `4.0` — match the grouping consistently
at fit and prediction time (see [Rate policies with a blank value](rate-blank-values.md)).

#### Where a merged group sits on an ordered axis

`OrderedCategorical` puts every level at a numeric coordinate — the `values=`
you declare, or an even spacing over `order=` — and the inner basis is evaluated
there. **A merged group sits at the mean of its members' coordinates** (taken
the short way round the circle when the basis has `period=`), whatever the group
is called. Naming the group after one of its members,
`groups={"Mi001": ["Mi001", "Mi002"]}`, is a convenient way to keep the
surviving label stable in a rating table and does *not* pin the group to
`Mi001`'s own coordinate; a label names a table row, and renaming a group never
changes the fit.

With `period=12`, grouping December, January and February puts the group at
January rather than May (the ordinary mean of 12, 1 and 2). The fit matches
declaring `order=["Jul", ..., "Jun"]` with the knots in the same places, and
each month keeps its own row in the rating tables with the shared factor.

To put a group somewhere else, say so in `values=` — give its members the
coordinate you want, and the mean of equal values is that value exactly:

```python
from superglm import OrderedCategorical, Spline, collapse_levels

order = ["A", "B", "C", "D"]
grouping = collapse_levels(df["BonusClass"], groups={"B": ["B", "C"]}, order=order)
# B and C share B's coordinate, so their group sits exactly there
values = {"A": 0.0, "B": 0.1, "C": 0.1, "D": 0.3}
bonus_class = OrderedCategorical(
    values=values, basis=Spline(kind="cr", n_knots=2), grouping=grouping
)
```

A `Piecewise` or `Polynomial` inner basis is different: it evaluates on level
*positions* `0..L-1`, where a group is one band with one position and the
question does not arise.

## RandomEffect

`RandomEffect()` gives every observed factor level a penalized intercept. REML
estimates the shared variance component, so thin levels shrink more strongly
toward the portfolio prediction than thick levels.

```python
RandomEffect()                              # unseen levels use the population prediction
RandomEffect(unseen="error")                # fail on an unseen level
RandomEffect(levels=df["Region"].unique())  # bind the level universe
```

For a level never seen during training, `predict` returns the middle level's
prediction, while standard errors, intervals, and `SuperLSS` posterior draws
include the estimated between-level spread (`random_effects("Region").tau_squared`
on `SuperGLM`, or `1` divided by the term's smoothing parameter such as
`smoothing_parameters_["mean:Region#wiggle"]` on `SuperLSS`). See
[How sure is a quote, and what is driving it?](how-sure-is-a-quote.md).

`export_rating_tables` writes a `RandomEffect` with one row per fitted level
using the credibility-shrunk factors that `predict` applies (the workbook
omits credibilities; read them from `random_effects(name).table`), followed by
a trailing `(any other level)` row at `1.0` under the default
`centering="native"` (omitted under `unseen="error"`). A declared level with no
training rows keeps its own row at `1.0` with weight `0` rather than falling
into `(any other level)`. See [Deployment](deploy-a-fitted-model.md), loader
rule 6.

It is the SuperGLM analogue of mgcv's `s(group, bs="re")`. Unlike
`Categorical`, it retains every level rather than choosing a reference level,
and it requires `fit_reml()`. See [Credibility terms](../explanation/credibility-as-smoothing.md) for
reporting, prediction, and a real insurance example.

`levels=` takes the same three source shapes as `Categorical`, and the dtype
and full-frame channels apply here too. A penalized term needs no pin: a
declared level with no training rows shrinks all the way to the population
value through its own penalty, exactly as an empty stretch of a numeric spline
is bridged, so it gets a coefficient rather than a warning. `FactorSmooth`
takes the same argument, with one exception: `basis="sz"` refuses an empty
declared level unless the term has `select=True`, because its sum-to-zero
contrast stops identifying the deviations once a level carries nothing. With
`select=True` every level's line is penalized, and an empty level is predicted
at the population curve.

A customer the model has not met gets the middle level (no customer effect), which on a log link
is not the average customer (actual over expected on simulated renewals: 1.01
counts, 1.38 claim amounts, 1.67 pure premium). Work out actual over expected
on the training rows with every row given a label not in the book —
`model.predict(X.assign(customer="not in the book"), offset=log_exposure)` for a count model with a log-exposure offset (or without `offset=` for claim amounts) — and multiply
new-customer predictions by it (0.99, 1.02, 1.00). In an exported workbook,
multiply the customer table's `(any other level)` factor by that ratio rather
than overwriting it, because under `centering="mean"` the factor need not be
`1.0`. `random_effects="population"`
drops every random effect, postcodes and vehicle models too. An unknown or
misspelt label is predicted without a message unless the term sets
`RandomEffect(unseen="error")`.

With `families.nb2()` (`NegativeBinomial("auto")`) beside a customer
`RandomEffect`, `fit_reml()` estimates the negative binomial size under the
REML criterion alongside the smoothing, so overfitted customer effects do not
push the size toward the Poisson limit. Below about four rows per customer, the
data still barely separate the size from customer-to-customer spread: the fit
warns, naming the random effect. When the search converges, the fit remains
usable and the warning usually states how much wider the size's confidence
interval should be on the log scale, since the interval in `summary()` treats the
fitted means as known. Calling `ci()` on the result of `estimate_theta()` profiles
the REML criterion by re-estimating smoothing at each endpoint, accounting for that
joint uncertainty.

## OrderedCategorical

Use `OrderedCategorical(...)` when a factor has a real order and you want a
smooth effect across levels. Level positions are equally spaced on `[0, 1]`
unless you provide an explicit `values={level: position}` mapping, or use a
closed `Spline(period=...)` basis (where `order=` spaces smooth levels by 1
from `1` at the first level on the curve: a `specials=` entry listed first
takes no place, while one between smooth levels keeps its gap).

```python
OrderedCategorical(
    order=["A", "B", "C", "D"],
    basis=Spline(kind="ps", k=6),
)
```

`basis=` is the only configuration channel and takes the shape itself — a
`Spline(...)`, a `Piecewise(...)`, or a `Polynomial(...)` object; omitting
`basis` gives the default cubic regression spline (`kind="cr"`, `n_knots=5`;
a P-spline, `kind="ps"`, before 0.40). The legacy
`basis="spline"` string, the spline shortcut arguments (`kind=`, `n_knots=`,
`degree=`, `select=`, `penalty=`), and step smoothing with `basis="step"` were
removed in 0.24.0 — configure the shape on `basis=`, or use `Categorical(...)`
for independent level effects.

With `basis=Spline(...)`, inference follows the spline model, not a saturated
categorical model. The summary reports one Wood-style whole-smooth p-value for
the ordered term; its null hypothesis is that the smooth contributes no
variation after centering. Per-level rows are base-relative effect estimates
with standard errors and confidence intervals, but deliberately have no
p-values or significance codes. Changing the reporting base therefore changes
the displayed level contrasts, not the whole-smooth p-value.

### Choosing the shape on a band axis

Every option states structure in band vocabulary; pick by what you are
prepared to defend:

- **Smooth, with knots at stated bands** — `Spline(knots=["Mi060", "Mi066"])`.
  A spline *is* the C¹ piecewise polynomial, so smooth-at-stated-breaks needs
  no new device: each knot name resolves to the named level's *value* on the
  smooth's axis, so names and numeric entries live on one scale.
- **A corner you can test** — `Piecewise(breaks=["Mi060", "Mi066"])`. Stated
  kinks, no smoothing penalty, one summary row per break answering "do I need
  this kink?". Integer positions are the escape hatch for unnamed axes.
- **No breaks, one global shape** — `Polynomial(powers=[1, 2])`: the classical
  orthogonal ordinal contrasts (`contr.poly`'s device) on the level positions,
  orthonormalized against the training exposure, one clean-z row per stated
  power. Classical trend practice keeps lower-order contrasts under a
  significant higher one (the hierarchical convention); `powers=` deliberately
  allows non-contiguous subsets, each component individually in or out.
- **Segmented curves** — `Piecewise(breaks=[...], degrees=[...])`, one degree
  per segment: the classical grafted/segmented polynomial (Gallant & Fuller
  1973, *JASA* 68:144–147) with value-continuous seams.
- **A grouped tail** — degree `0`: the plateau model (Anderson & Nelson 1975,
  *Biometrics* 31:303–318). `degrees=[2, 1, 0]` reads "curved, then straight,
  then flat".

```python
mileage_bands = ["Mi006", "Mi030", "Mi060", "Mi090", "Mi120", "Mi180"]
OrderedCategorical(
    order=mileage_bands,
    basis=Piecewise(breaks=["Mi060", "Mi120"], degrees=[2, 1, 0]),
    specials=["MISSING"],
)
```

The inner basis evaluates on level *positions* `0..L-1` (with `values=`, the
values still set the order but not the spacing — band structure is
positional). Rating-table export stays one row per band whatever the basis, so
the workbook is exact at any degree — which is why per-segment `degrees=`
exist here and are refused on the numeric axis. `Piecewise`'s `extrapolation`
parameter is inert on a level axis (every level is in range by construction).

For a segmented term the summary reports **structural contrasts**: one
slope-change Wald row per stated break and one curvature row per segment of
degree ≥ 2 — ordinary fixed-knot inference in the truncated-power
parameterization (Smith 1979, *Am. Statist.* 33(2):57–62). There are
deliberately no per-segment per-power z rows: with value-continuous seams the
segments share their joint values, so within-segment orthogonal components
are not free parameters and that clean-z geometry does not exist. The clean
per-power z is exactly what `basis=Polynomial(...)` gives, because there the
whole term is one orthogonal family.

An editor collapse (or a `grouping=`) that merges a stated break level with a
neighbour, or spans levels on both sides of one, refuses loudly naming the
break — a break is a stated kink, and regrouping it is a spec change, not an
edit. Grouping entirely within a segment stays allowed, and the named break
follows its level to the new position. The same guard covers `Spline` knots
given by name.

A grouped term's plot draws the fitted shape itself, whatever the basis — the
stated break is a vertex of the drawn line, so the kink you declared is the
kink you see, and a `Spline` basis draws the spline that was fitted. Expanding
a grouped term back to its original levels moves the **markers** and nothing
else: `term_inference()` and `plot_data()` carry the fitted curve with its own
`se_log_relativity` / `ci_lower` / `ci_upper`, and the rated values are the band
markers themselves, with their own standard errors.

`plot_data()` is the exception: it always exports the **expanded** axis and takes
no `grouped_level_display=`. For a merged group that puts the payload's two
pieces on different axes — `effect["x_position"]` on the declared level values,
`smooth_curve["x"]` on the fitted (group-mean) axis — so join them through the
level table rather than on x.

By default a grouped `OrderedCategorical` panel is drawn **collapsed** — one
marker per group, at the group's position — which is exactly where the fit is.
Ask for `grouped_level_display="expanded"` and you get one marker per original
level at its declared coordinate instead; a merged group's members then sit at
two coordinates carrying one fitted value, and the curve spans the fitted axis
rather than the declared one, so a merge at either end leaves the curve short of
the outermost markers. That is deliberate — the curve is only drawn where the
model was fitted.

Terms with a `Piecewise` or `Polynomial` basis cannot parent interactions and
are deferred by interaction screening (the interaction machinery crosses a
penalized marginal smooth).

### Free levels (`specials=`)

Some levels do not belong on the ordering at all — a `MISSING` band, a
structural zero. Listing them in `specials=` holds them out of the smooth and
fits each one as a free, unpenalized level effect:

```python
OrderedCategorical(
    order=["1", "2", "3", "4", "5", "6"],
    specials=["MISSING"],
    basis=Spline(kind="ps", k=6),
)
```

The smooth then spans the ordered levels only, and the special reports its own
base-relative relativity beside them. Use this for levels that are
*structurally* different, never for merely sparse ones: the penalty already
handles a sparse band better than a free level does. For actual blank values
(`NaN`, `None`, `pd.NA`), pass `missing="level"` on `OrderedCategorical` (not
on its `basis=`) instead of replacing blanks with text: blank rows become a
trailing free `(missing)` level while `specials=` stays for structural levels.
Pass `missing="average"` to read the term's average without fitting a blank-row
level (see [Rate policies with a blank value](rate-blank-values.md)).

A numeric column can also contain values that do not belong on the curve, such
as the steps of a Bonus-Malus scale; `model.curve_check()` names them. Keep the
`Spline` unchanged and add a categorical factor beside it with one level for
each named value and one for all others; see the worked example in
[Check the size of a curve](check-the-size-of-a-curve.md).

The summary marks each level in a `Fit` column reading `smooth`, `free`, or
`pinned`, and the exported workbook records the term as `smooth+free` with the
special's own row as a `free level`. Plots draw the fitted curve across the
ordered levels and place free levels as detached points past its end.

**The reported intercept changes when you add or remove a special.** The
smooth's identifiability constraint is taken over the rows it is built on, so
with `specials=` the intercept is the baseline of the *ordered* rows alone;
without it, the special's rows are inside that baseline. Reporting relativities
against the base level removes that constraint shift exactly, so the two models'
level relativities are directly comparable; their intercepts are not.

That is a statement about *reporting*, not a claim that the fitted curve is
identical. Adding a special leaves the ordered levels' fitted values unchanged
to machine precision only when the term is the model's sole predictor and the
smoothing parameter is held fixed. With another correlated, imbalanced predictor
the shared IRLS weights change and the ordered curve moves a little — measured
at around 1e-3 in log relativity with one imbalanced factor at a 5% special
share — and it moves again if `fit_reml()` re-selects the smoothing parameter,
which the default path does. Expect small differences rather than none.

A declared special that the training data does not carry — no rows at all, or
only zero-weight rows — is **pinned** rather than rejected: no indicator column
is emitted for it, it contributes zero, one warning names it, and its `Fit`
column reads `pinned` instead of `free`. An all-zero indicator has no
identifiable coefficient, so the alternative was a hard error, and a thin
special declared on the whole book but missing from one CV fold used to kill
that fold. The level stays declared and keeps its row in the rating table,
with a blank standard error and confidence interval in every table that shows
errors (in both `SuperGLM` and `SuperLSS`). A
special may not be the reporting `base=`, and may not be merged into a level
group. `specials=` works with every `basis=` — the main block comes first and
the unpenalized special block second, always; interactions and PSST screening
on a term with specials are not supported yet and are reported as deferred
rather than silently skipped.

This interpretation depends on the numeric positions assigned to the levels.
`order=[...]` uses equal spacing on `[0, 1]` — or steps of 1 from `1` at the
first smooth level when `basis=` has `period=` (interior `specials=` keep their
gap), so twelve months with `period=12` fill the turn while Monday to Friday
with `period=7` leave Saturday and Sunday open. Use `values={...}` when
the real distances are unequal; levels placed by `values=` starting from 0
(Monday 0 to Sunday 6) keep that order, with the circle cut at the last level
rather than between the first and second. If spacing and smoothness are not
defensible assumptions, fit `Categorical(...)` and use a whole-term comparison
instead.

## Months, weekdays and hours

An ordinary `Spline()` on months starts at 1 and ends at 12 as if January and
December were strangers: each end is fitted from half its neighbours, and the
two drift apart. Pass `period=` to **close** the curve so its value, slope and
curvature meet at **the join** (where the circle is cut open for plots and
tables, not a special point on the curve). December and January still keep
values of their own.

**When not to close.** A count that only runs on — such as policy age or days
since inception — is no cycle, and a cycle with a real break (such as an annual
tariff change every 1 January) should stay open. Also check the last months of
a book whose claims are not yet fully developed: a closed curve hands part of
December's shortfall to January without warning. Across 24 simulated 20,000-row
books with November 15% short and December 35% short, December came out 18% low
under a closed curve (30% low under an open one), while January came out 6% too
low under the closed curve (against 4% too high under the open one). Remove
immature months or adjust them before fitting.

### Months and weekdays as levels, continuous cycles as numbers

Declare discrete calendar cycles such as months or weekdays as an
`OrderedCategorical` with `basis=Spline(period=...)` — whether the column holds
names (`"Jan"` to `"Dec"`) or whole numbers (`1` to `12`). Every month or
weekday then keeps its own row in `summary()`, rating tables and the browser
editor.

Use `Spline(period=...)` (or `sg.s(..., period=...)`) directly on columns with
values in between, such as hours with minutes, days of the year or bearings.

| Column | `period=` |
|---|---|
| Month `1` to `12` | `12` |
| Weekday `0` to `6`, or `1` to `7` | `7` |
| Hour (with or without minutes), `0` to `24` | `24` |
| Day of the year `1` to `366` | `366` |
| Quarter `1` to `4` | `4` |
| Bearing in degrees | `360` |

**`period` is the number of units in one full turn.** Count from one January
to the next: `1` to `13` is `12`, not `11`. A wrong period fits the wrong
curve: `period=1` or `6` on months, or `period=12` on a 24-hour clock, folds
different parts of the cycle onto the same place. The fit warns in one line if
values are read round the circle or cover less than a quarter of a turn, but it
does not refuse.

The example below simulates 20,000 policies with a seasonal peak in January and
higher frequency late in the evening, fitting months by name and hours as a
number:

```python
import numpy as np
import pandas as pd

import superglm as sg
from superglm import OrderedCategorical, Spline, SuperGLM

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
rng = np.random.default_rng(6)
n = 20_000
number = rng.integers(1, 13, n)
hour = np.floor(rng.uniform(0.0, 24.0, n) * 100) / 100  # 0.00 to 23.99
exposure = rng.uniform(0.2, 1.0, n)
season = 0.3 * np.cos(2 * np.pi * (number - 1) / 12)
evening = 0.3 * np.cos(2 * np.pi * (hour - 23) / 24)
claims = rng.poisson(exposure * np.exp(-2.0 + season + evening))
df = pd.DataFrame(
    {
        "month": np.array(MONTHS)[number - 1],
        "month_number": number,
        "hour": hour,
        "region": rng.choice(["North", "South", "West"], n),
    }
)
offset = np.log(exposure)

model = SuperGLM(
    family="poisson",
    features={
        "month": OrderedCategorical(order=MONTHS, basis=Spline(period=12)),
        "hour": Spline(period=24),
    },
)
model.fit_reml(df[["month", "hour"]], claims, offset=offset)
rels = model.relativities()

# Midnight written 0 and 24 is one point; predictions run smoothly across it
at = pd.DataFrame({"month": "Jan", "hour": [23.99, 24.0, 0.0, 0.01]})
midnight = model.predict(at)
```

```{figure} ../images/periodic/two_years.png
:alt: Two years of monthly relativities on a simulated 5,000-policy book (median year-end step across 20 simulated books). The open spline ends December near 1.72 and restarts January near 1.91 with a sharp corner; the closed spline with period=12 runs smoothly across New Year. Both fitted curves sit well away from the true season because claims are sparse.

Two years side by side on a simulated 5,000-policy book (the one with the median year-end step among 20 simulated books). The open `Spline()` ends December near `1.72` and restarts January near `1.91` with a corner across New Year; `Spline(period=12)` runs smoothly through (`1.68` to `1.81`). Because this book has few claims, both curves miss the grey truth by more than that step — closing removes the break at the join, not sampling error.
```

Monthly relativities (`rels["month"]`) and predictions across midnight (`midnight.round(5)`):

```text
level  relativity  log_relativity
  Jan       1.020           0.019
  Feb       1.000           0.000
  Mar       0.947          -0.054
  Apr       0.806          -0.216
  May       0.668          -0.404
  Jun       0.637          -0.451
  Jul       0.639          -0.447
  Aug       0.633          -0.458
  Sep       0.655          -0.424
  Oct       0.739          -0.302
  Nov       0.854          -0.157
  Dec       0.971          -0.030

[0.23598 0.23591 0.23591 0.23583]
```

`summary()` prints the period on each closed term's detail line:

```text
╠═════════════════════════════════════╡ month ╞══════════════════════════════════════╣
║ month       [ordered spline, 11 params, chi2(4.3)=60.9, p=<0.001]      ***         ║
║               rank=11, period 12, edf=4.3, lam=56, curve SE: 0.00-0.08             ║
╠══════════════════════════════════════╡ hour ╞══════════════════════════════════════╣
║ hour        [spline, 11 params, chi2(3.8)=84.6, p=<0.001]              ***         ║
║               rank=11, period 24, edf=3.8, lam=73, curve SE: 0.05-0.05             ║
```

The term helpers and whole-number months as levels work the same way (keeping
one rating-table row per month):

```python
import superglm as sg
from superglm import OrderedCategorical, Spline, SuperGLM

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
month = sg.term("month", OrderedCategorical(order=months, basis=Spline(period=12)))
again = SuperGLM(family="poisson", terms=[month, sg.s("hour", period=24)])
again.fit_reml(df, claims, offset=offset)

by_number = SuperGLM(
    family="poisson",
    features={"month_number": OrderedCategorical(order=range(1, 13), basis=Spline(period=12))},
)
by_number.fit_reml(df, claims, offset=offset)
```

### Basis size, spline options and where the circle is cut

- **Free values and knots:** `Spline(period=...)` and `s(..., period=...)` use
  12 free values by default (11 interior knots plus the join), so each month is
  a knot (`CubicRegressionSpline(period=...)` keeps its own `n_knots=10`, so 11
  free values). `k=` counts the free values (at least 3) and `n_knots=` counts
  the interior knots (`k - 1`, at least 2 beside the join). On numeric weekdays,
  the default places 12 knots (one every 7/12 of a day); pass `k=7` to place a
  knot at each day so exact rating-table rows start on each weekday. On
  `OrderedCategorical`, the basis uses at most one knot per level: `n_knots=11`
  (`k=12`, the default) lowers silently to `n_levels - 1` (one knot per level
  including the join), while any other larger count lowers with a warning giving
  the number to pass.
- **Supported options:** `period=` supports `kind="cr"` only (cubic regression
  splines with value, slope and curvature matching at the join instead of
  natural ends). `k=`, `knots=`, `m=` up to 3, `constraint=`, `lambda_policy=`
  and `discrete=` work as on any spline. `select=True` changes nothing because
  the roughness penalty already acts on every non-constant direction, so the
  curve can shrink all the way to `1.000` by itself.
- **Cutting the circle (`boundary=`):** by default the circle runs from `0` to
  `period`, so months run `0` to `12` with December at `12`, and midnight
  written `0` or `24` is read at `24`. Pass `boundary=(a, a + period)` to cut
  elsewhere — for instance, drawing a day from 6 in the morning:

```python
from superglm import Spline, SuperGLM

day = SuperGLM(
    family="poisson",
    features={"hour": Spline(period=24, boundary=(6, 30), extrapolation="wrap")},
)
day.fit_reml(df, claims, offset=offset)
effect = day.term_inference("hour")
```

With `boundary=(6, 30)`, `effect.x[[0, -1]]` is `[ 6. 30.]` and
`effect.relativity[[0, -1]].round(4)` is `[0.9147 0.9147]`.

- **Effect of the cut on fitted values:** for an unbinned fit (`discrete=False`)
  with knots in the same places, the fitted curve — and any tensor surface — is
  the same wherever the circle is cut; the cut moves only plots, table starts
  and which stretches a rule can name. A binned fit (`discrete=True`) moves
  slightly because bins start at the lowest value on the axis (around 0.4% at
  256 bins and 1% at 24 bins on hours with minutes, and up to 3.6% on a surface
  with uneven knots at 24 bins). On ordered levels, twelve months with one knot
  each do not move, whereas taking a level out (`specials=`) or merging levels
  leaves fewer knots than positions spaced from the cut, so rotating the first
  level can move the fit slightly (up to 1.4%–1.5% in two test books).
- **Where rating tables start:** a banded table starts where the column does —
  hours `0` to `23` run `[0.0, 1.0)` to `[23.0, 24.0)` and months `1` to `12`
  run `[1.0, 2.0)` to `[12.0, 13.0)`, placing the join at the lower end when the
  column contains it and never the upper one. An exact table
  (`continuous_kind="ppform"`) starts at the cut and repeats its first piece one
  turn on, so it has one row more: 13 rows for months (`[0.0, 1.0)` to
  `[12.0, 13.0)`, or `[1.0, 2.0)` to `[13.0, 14.0)` with `boundary=(1, 13)`).

### Values outside one turn (`extrapolation=`)

Values outside one turn are read round the circle by default: `13` as `1`, `0`
as `12`, `-1` as `11`, day `367` as day `1`. At fit time, `superglm` warns once
naming how many rows moved, the first four distinct values, what each was read
as, and how to settle it (`extrapolation="wrap"` or `"error"`, or recoding a
lone `0` beside `12` if it stands for a missing value):

```text
UserWarning: Feature 'month_number': with period=12, 300 of 20,000 rows were read round the circle: 13 as 1 (300 rows). Pass extrapolation='wrap' if intended, or extrapolation='error' to refuse values outside one turn
```

- Pass `extrapolation="wrap"` when multi-turn inputs are intended; the fit is
  then silent.
- Pass `extrapolation="error"` to refuse values outside one turn at both fit
  and prediction. Because the lower end sits on the circle (`0` is December on
  `(0, 12)`), a book using `0` for "not recorded" needs `boundary=(1, 13)` as
  well: months `1` to `12` pass, `13` is read as January, and `0`, `14` and
  `99` raise `ValueError`.
- Under the default and `"wrap"`, `predict()` emits no warning on out-of-turn
  values, so prefer `extrapolation="error"` in production when stray numbers
  should fail loudly.

```python
import pandas as pd
from superglm import Spline, SuperGLM

strict = SuperGLM(
    family="poisson",
    features={"month_number": Spline(period=12, boundary=(1, 13), extrapolation="error")},
)
strict.fit_reml(df, claims, offset=offset)
strict.predict(pd.DataFrame({"month_number": [1, 13]}))  # 13 is read as January; 14 raises ValueError
```

### What is refused

- **Non-numeric columns** — dates (pass `.dt.month`), time objects (pass
  `[t.hour for t in column]`), time differences (pass
  `.dt.total_seconds() / 3600`), and string names in `Spline(period=...)` (use
  `OrderedCategorical(order=[...], basis=Spline(period=...))`). All are refused
  at fit, `predict()` and `predict_parameters()`.
- **Infinite values, and blank values** unless the term opts in with
  `missing="level"` or `missing="average"` (see
  [Rate policies with a blank value](rate-blank-values.md)).
- **Foreign cyclic names and open-end policies:** `kind="cc"`, `kind="cp"`,
  `extrapolation="periodic"`, `extrapolation="extend"`.
- **Incompatible structure:** `.jump()` or `.kink()`, a one-way rule over the
  whole circle, `boundary=` whose width differs from `period`, fewer than two
  interior knots (`k < 3`), a knot placed on the join, and a `PolynomialRange`
  that reaches the join or spans a full turn (ranges strictly inside the circle
  work and keep the curve closed).

### Drift across years and flat seasons

A closed curve assumes the seasonal pattern repeats unchanged each year. Model
multi-year trends such as claims inflation as a continuous time column
(`Numeric()` or a spline), not as calendar year as a `Categorical`: yearly steps
leave drift inside each year to the month curve, which must close across
December to January. Across 20 simulated books with 8% annual inflation,
comparing the predicted January and December rows with their true means put
January 2.8% too high and December 1.6% too low beside year as a factor, against
0.6% and 0.4% too high beside time as a number:

```python
SuperGLM(
    family="gamma",
    features={"month": Spline(period=12), "years": sg.Numeric()},  # years from the start of the data
)
```

Finally, a closed season that prints `1.000` all year means the data did not
separate a seasonal effect from flat — not that no season exists. Across 240
simulated books with a true season of 2% either side of the average (4% from
lowest month to highest), 28% shrank all the way to `1.000`.

## Numeric

`Numeric()` is a simple passthrough for continuous variables that should enter
linearly.

```python
Numeric()
```

Pass `Numeric(boundary=(2019, 2025))` to declare a range extending beyond the
training data — for example, to include years you will rate. Fit-time rules on
interactions with that term hold from the lower of the two lower ends to the
higher of the two upper ends of `boundary=` and the training range, and exact
rating bands check both pairs of endpoints together with the training average
(see [A rule on a pair with a number](constrain-interactions.md#a-rule-on-a-pair-with-a-number)).
Without a fit-time rule or exact rating bands, `boundary=` does not affect
fitting or prediction. For a numeric slope that varies smoothly along a curve,
see [A yearly trend that varies along a curve](specify-interactions.md#a-yearly-trend-that-varies-along-a-curve).

## Date columns

Date and duration columns can be passed to numeric terms (`Spline`, `s()`,
`Numeric`, `Polynomial`, `Piecewise`, or `FactorSmooth`) in both `SuperGLM` and
`SuperLSS`, provided the column is named explicitly in `terms=` or `features=`:

- **Explicit declaration only:** feature auto-detection refuses date columns.
  Closed seasonal terms (`period=`) also refuse date columns; extract a numeric
  cycle position such as `.dt.month` instead.
- **Seconds since 1970-01-01:** every date is read as seconds since
  `1970-01-01`, and every duration (`timedelta`) is read in seconds. Pandas and
  NumPy `s`, `ms`, `us`, and `ns` dtypes, Python `date` and `datetime` objects,
  pandas `Timestamp` objects, Arrow days/`us`/`ns`, and Polars `Date`/`ms`/`us`/`ns`
  all give the same fit and predictions. Timezone-aware dates are refused;
  convert and drop the time zone first, for example with
  `.dt.tz_convert("UTC").dt.tz_localize(None)`.
- **Blank dates:** `NaT` and `None` are refused by column name with the blank
  row count unless the term sets `missing="level"` or `missing="average"` (or
  the blanks are filled; `FactorSmooth` refuses blanks); see
  [Rate policies with a blank value](rate-blank-values.md).
- **Axes and outputs:** rating tables, plots, `term_inference()`,
  `relativities()`, `summary()`, the browser editor, and `to_python()` all show
  seconds rather than formatted dates. A `Numeric` slope is per second:
  multiply the log-scale coefficient by `86400`, or raise the per-second
  relativity to the power `86400`, for a change per day.
- **Explicit knots and boundaries:** `knots=`, `boundary=`, `Piecewise` breaks,
  `lower=`, and `upper=` accept dates as well as seconds. Plain numbers past
  the year 9999 (such as raw `ms`, `us`, or `ns` counts) are refused.
- **Shape rules and feature points:** rule endpoints (`.below()`, `.above()`,
  `.within()`), anchors, jumps, kinks, and change points take seconds only,
  such as `pd.Timestamp("2024-01-01").timestamp()`.
- **Plain numbers at prediction:** numeric arrays passed at prediction to a
  date-fitted term are read as seconds; values past the year 9999 are refused
  by column name as counts of another unit.
- **Models saved by 0.45.0 or earlier:** older saves keep the raw-count axis
  of the unit they were fitted on. A default `SuperGLM` (which retains its
  training frame) recovers that unit on load and converts predictions from any
  supported date format. A `SuperGLM(retain_fit_state=False)` or a `SuperLSS`
  has no record of the unit: predictions read the column's own raw counts with
  a warning naming the column, and unitless `date` objects or whole-day columns
  are refused; refit the model to record the date unit.

```python
import pandas as pd
import superglm as sg

start = sg.s("start", knots=pd.to_datetime(["2022-01-01", "2024-01-01"]))
model = sg.SuperGLM(family="poisson", terms=[start, sg.cat("Area")])
```

## Interactions

Interactions are declared separately via `interactions=[(...)]`, and the type
is inferred from the parent specs.

```python
model = SuperGLM(
    features={"age": Spline(kind="ps", k=14), "region": Categorical()},
    interactions=[("age", "region")],
    selection_penalty=0.01,
)
```

See [Interactions](specify-interactions.md) for the full interaction map.
