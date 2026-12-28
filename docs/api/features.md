# Features

Feature specifications turn raw columns into model terms. `Spline` is the
public factory for smooth terms; the concrete spline classes are what it
returns. Categorical, ordered-categorical, numeric, polynomial and piecewise
terms cover the remaining fixed-effect structures; `FactorSmooth` and
`RandomEffect` add partial-pooling shrinkage across groups; `Constraint` requests
monotone or curvature constraints; `OFFSET` names the model's own offset as an
input column and `offset_smooth` declares a penalised smooth of it (`SuperGLM`
or a single-column-offset `SuperLSS` predictor). `offset` declares a fixed
link-scale offset inside a `SuperLSS` parameter's term list and returns a
`BoundOffset` (a `SuperGLM` takes `offset=` in its fit call instead). The interaction types the
constructor builds from a pair of columns are on the
[Internals](internals.md) page, including `SplineNumeric` for a numeric slope
that varies smoothly along a curve.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   superglm.Spline
   superglm.PSpline
   superglm.BSplineSmooth
   superglm.NaturalSpline
   superglm.CubicRegressionSpline
   superglm.PolynomialRange
   superglm.n_knots_from_k
   superglm.Categorical
   superglm.OrderedCategorical
   superglm.Numeric
   superglm.Piecewise
   superglm.Polynomial
   superglm.FactorSmooth
   superglm.RandomEffect
   superglm.LevelGrouping
   superglm.collapse_levels
   superglm.Constraint
   superglm.change_point
   superglm.ChangePoint
   superglm.FoundChangePoint
   superglm.OFFSET
   superglm.offset_smooth
   superglm.offset
   superglm.BoundOffset
```
