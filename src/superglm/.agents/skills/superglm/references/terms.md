# Terms, interactions and shape rules

Open when declaring or changing model terms, handling missing or unseen values, or setting shape rules. In the snippets below, `df`, `y` and `exposure` are training rows, counts and years on risk, and `book` holds training and held-out rows together. Pass either `terms=` or `features=` to `SuperGLM`, never both. Take column names, breaks and `k` from the task, not the examples.

## Numeric terms

| Term | Use for | Wrong when |
|---|---|---|
| `"LogDensity"` or `sg.term("LogDensity", sg.Numeric())` | a constant factor per unit change (pass `boundary=(lo, hi)` when fit-time caps or step limits must hold across future years) | the effect bends: use `s()` |
| `sg.s("DrivAge", k=10)` | an unknown smooth shape (`k` sets basis capacity, default 12; `fit_reml` chooses smoothing, extra capacity costs little; stays level beyond training range) | a rule steps at a threshold: `.jump()`; a code stored as a number: `cat()` |
| `sg.s("DrivAge", select=True)` | allowing the fit to shrink a curve to linear or out | paired with a shape rule (refused) |
| `sg.term("VehAge", sg.Piecewise(breaks=[3, 10]))` | straight segments with known, printable corners | corners are guesses: use `s()`, or `sg.change_point(within=(2, 15))` as a break |
| `sg.term("BonusMalus", sg.Polynomial(degree=2))` | matching polynomial powers from a legacy GLM | anything else: tails swing wildly |
| `sg.s("DrivAge").jump(at=70)`, `.kink(at=70)` | a step or corner at a known threshold (70 sits above the step) | no known threshold: `sg.change_point()` always picks a location |
| `sg.PolynomialRange(70, 90, 0)` inside `sg.Spline` | holding one stretch flat (0) or linear (1) while the rest stays free | with `select=True` or a shape rule; pass `polynomial_ranges=` to `sg.Spline(...)`, not `sg.s(...)` |
| `sg.s("Hour", period=24)` | a closed cycle whose end joins its start | a non-cyclic count (age), a genuine year-end break, or recent immature months |

```python
import numpy as np
import superglm as sg


def fit(*terms):
    return sg.SuperGLM(family="poisson", terms=list(terms)).fit_reml(df, y, offset=np.log(exposure))


curve = fit(sg.s("DrivAge", k=10), "LogDensity")
pieces = fit(sg.term("VehAge", sg.Piecewise(breaks=[3, 10])))
step = fit(sg.s("DrivAge", k=10).jump(at=70))
level_end = fit(
    sg.term("DrivAge", sg.Spline(k=10, polynomial_ranges=[sg.PolynomialRange(70, 90, 0)]))
)
hours = fit(sg.s("Hour", period=24))
one = df.head(1)
round(hours.predict(one.assign(Hour=0.0))[0] / hours.predict(one.assign(Hour=24.0))[0], 6)
```

## Categoricals, random effects, ordered bands and missing values

| Term | Use for | Wrong when |
|---|---|---|
| `sg.cat("VehGas")` | unordered levels that each carry claims; the level with most rows (or weight) gets factor 1 | many or sparse levels, or a zero-claim level: use `re()` |
| `sg.cat("Region", grouping=groups)` | levels grouped by domain sense via `sg.collapse_levels(...)` | groups chosen from the response and evaluated on the same rows |
| `sg.re("Region")` | many or sparse levels: pulls thin levels toward the average; unseen levels get the middle | fitting without `fit_reml`, needing `drop1()`, or blank values (refuses `missing=`; fill with a label first) |
| `sg.term("VehAgeBand", sg.OrderedCategorical(order=[...], basis=sg.Spline(k=5), specials=["MISSING"]))` | ordered bands sharing strength across neighbours; `specials` stand off the curve with their own factor | the order is arbitrary, or unseen bands can arrive (refused; no `unseen=`) |
| `sg.OrderedCategorical(order=months, basis=sg.Spline(period=12))` | cyclic named bands such as months or weekdays | as for `period=` above |

```python
bands = ["0-1", "2-4", "5-9", "10-14", "15+"]
south = sg.collapse_levels(df["Region"], groups={"south": ["R09", "R10", "R11", "R12"]})
grouped = fit(sg.cat("Region", grouping=south))
pulled = fit(sg.re("Region"))
ordered = fit(
    sg.term(
        "VehAgeBand", sg.OrderedCategorical(order=bands, basis=sg.Spline(k=5), specials=["MISSING"])
    )
)
print(
    pulled.random_effects("Region")
    .table[["level", "relativity", "credibility"]]
    .tail(3)
    .round(2)
    .to_string(index=False)
)
grouped.relativities()["Region"].tail(3).round(2)
```

- **Unseen levels at prediction:** `cat()` raises an error; `cat(..., unseen="base")` prices them as the base level with a warning; `re()` assigns the middle level. Calling `model.bind_levels(book)` before fitting registers holdout-only levels at the base price with a warning instead of failing at prediction.
- **Blank values (`missing=`):** by default, blanks raise `ValueError` naming every blank column, count and option. Pass `missing="level"` on `sg.s`, `sg.cat`, `Spline`, `Numeric`, `Polynomial`, `Piecewise`, `Categorical` or `OrderedCategorical` (on the ordered term, not `basis=`) to fit one unpenalised level while keeping blank rows out of knots, bins and smoothing, or `missing="average"` when another term already marks the blanks or fewer than ~30 claims lie on them. Avoid `missing="level"` on a post-claim column (`summary()` flags blank levels whose interval lies below every other value). Read the level from `model.term_inference(col).missing`, `summary()` or `relativities()` (trailing `(missing)` / missing-`x` row; drop it before nearest-`x` lookups). `RandomEffect`, `FactorSmooth` and the browser editor refuse `missing=` (fill blanks with a label such as `"unknown"` for `re()`).

```python
value = sg.SuperGLM(
    family="poisson",
    terms=[sg.s("VehValue", missing="level"), sg.cat("VehGas", missing="average")],
).fit_reml(df, y, offset=np.log(exposure))
round(value.term_inference("VehValue").missing.relativity, 2)
```

## Repeated units (customers with several rows)

First check which unit repeats and which units contain which (for example policies nested inside customers); use the repeating enclosing unit for splits, `clusters=` and any random effect, and name it in the report. `sg.re("Customer")` estimates each customer's own level. An unseen customer receives the middle level on the link scale, which under a log link sits below the average customer and underprices new business. Measure the shortfall on training rows scored as unseen and multiply predictions for new customers by that factor:

```python
customers = fit(sg.s("DrivAge", k=8), sg.re("Customer"))
as_new = customers.predict(df.assign(Customer="not in the book"), offset=np.log(exposure))
factor_for_new = y.sum() / as_new.sum()
round(factor_for_new, 2)
```

## Interactions

Pass the same term objects already in `terms=` to `sg.interaction(a, b)`; the form follows from the pair:

| Pair | Produces | Use for | Wrong when |
|---|---|---|---|
| curve, curve | smooth surface | smooth joint effect of two numbers | main curves are not settled |
| curve, factor | one unpooled curve per level | a few well-populated levels | sparse levels: use `FactorSmooth` |
| curve, number | slope varying smoothly along the curve (closed curves with `period=` included) | e.g. a trend slope varying by age or month | the numeric partner is non-linear; in `SuperLSS`, read slopes via `predict_link(..., reference=, se_fit=True)` (plot and export unsupported) |
| number, factor | separate slope per level | linear trend differing by group | non-linear effect |
| factor, factor | one factor per cell | small cross-classifications | zero-claim cells |
| `age.below(30)`, `.above()`, `.within()` with any partner | interaction restricted to that stretch | effect active only over a known range | range is a guess |
| `sg.interaction(sg.FactorSmooth("DrivAge", group="Region", basis="sz"))` | shared curve plus per-group departures (`fit_reml` only; add `select=True` to shrink lines too; without `select=True`, sparse groups keep the shared curve with a shrunk level offset and curved levels hold flat past `own_range`) | many or sparse groups | `sg.s("DrivAge")` omitted from `terms=` (refused), or blanks in either column |

Take the group's own `sg.cat()` or `sg.re()` out beside a `FactorSmooth`: `SuperGLM` refuses both together (`SuperLSS` warns `FactorSmoothGroupTermWarning`, and a plain `sg.cat()` constant within every `sz` group warns too).

```python
age, power, gas = sg.s("DrivAge", k=10), sg.s("VehPower", k=6), sg.cat("VehGas")
surface = fit(age, power, sg.interaction(age, power))
by_gas = fit(age, gas, sg.interaction(age, gas))
young_only = fit(age, power, sg.interaction(age.below(30), power))
by_region = fit(
    age, sg.interaction(sg.FactorSmooth("DrivAge", group="Region", basis="sz", select=True))
)
[type(m).__name__ for m in (surface, by_gas, young_only, by_region)], list(by_region.relativities())
```

```python
# raises ValueError: Pass the same object to both
fit(age, power, sg.interaction(sg.s("DrivAge", k=10), power))
```

## Shape rules

Use `C = sg.Constraint.fit` and pass `constraint=` on `s`, `cat`, `Piecewise` or an interaction:

| Rule | Enforces |
|---|---|
| `C.increasing`, `C.decreasing`, `C.convex`, `C.concave` | whole curve, or a stretch via `.within(50, 100)`, `.below()`, `.above()` |
| `C.flat.within(70, 90)` | flat stretch across every knot span it touches (warns with span edges; place a knot at the edge for a sharp cutoff) |
| `C.cap(0.8, 1.25)` | relativity cap between floor and ceiling (log link only) |
| `C.cap(0.8, 1.25, against=last_year)` | change bounded to 20% below and 25% above a reference model |
| `C.max_step(0.05, per=1)` | at most 5% change per unit |
| `C.increasing.with_interactions` | the rule across every slice of the term's interactions |
| `C.convex & C.increasing` | both rules together |

```python
C = sg.Constraint.fit
free = fit(sg.s("BonusMalus", k=10), sg.s("DrivAge", k=10))
ruled = fit(sg.s("BonusMalus", k=10, constraint=C.increasing), sg.s("DrivAge", k=10))
near_last_year = fit(
    sg.s("BonusMalus", k=10, constraint=C.cap(0.8, 1.25, against=free)), sg.s("DrivAge", k=10)
)
grid = df.head(1).loc[[0] * 101].assign(BonusMalus=np.arange(50.0, 151.0))
bool((np.diff(free.predict(grid)) >= 0).all()), bool((np.diff(ruled.predict(grid)) >= -1e-12).all())
```

Use shape rules when the tariff or market requires them, not to patch a curve that runs against ample data (that signals a missing column or effect). Fit-time rules work with `fit` and `fit_reml`, are refused with `select=True` and `kind="ns"`, and report standard errors from the unconstrained fit.

## Further reading

- [Specify features](https://strudeldoodles.github.io/superglm/how-to/specify-features.html)
- [Rate policies with a blank value](https://strudeldoodles.github.io/superglm/how-to/rate-blank-values.html)
- [Specify interactions](https://strudeldoodles.github.io/superglm/how-to/specify-interactions.html)
- [Constrain a smooth](https://strudeldoodles.github.io/superglm/how-to/constrain-a-smooth.html)
