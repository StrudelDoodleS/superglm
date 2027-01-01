# Constrain shapes

Constraints declared with `Constraint.fit` are enforced during fitting and
need none of this; add `.with_interactions` to hold a fit-time rule for the
term together with every interaction that contains it, or give an interaction
[a rule of its own](../../how-to/constrain-interactions.md#a-rule-on-an-interaction).
`Constraint.fit` offers
`increasing`, `decreasing`, `convex`, `concave`, `flat`,
`cap(lo, hi, against=)`, `anchor(at=, value=)` and
`max_step(up, down, per=)`, which limits how fast the displayed effect changes over a
distance `per` in the input's units, or, without `per=`, from one ordered level
to the next. A [point anchor](../../how-to/constrain-a-smooth.md#point-anchors)
fixes a continuous spline's displayed effect at one input. Numeric bounds for
`cap`, `max_step` and `anchor` are multiplicative factors on a log link, odds
ratios on a logit link, and additive amounts on any other link.
Join several with `&`. The overall prediction also depends
on the intercept and other terms.
For spline terms
declared with `Constraint.postfit`,
{py:meth}`~superglm.SuperGLM.apply_shape_postfit` repairs monotone and
curvature constraints by projecting the fitted curve and mapping it back to
spline coefficients; {py:meth}`~superglm.SuperGLM.monotonize` is the same
repair under its original name and is idempotent, and
{py:meth}`~superglm.SuperGLM.apply_monotone_postfit` is its compatibility
alias. {py:meth}`~superglm.SuperGLM.change_point` reads where a fit put the
end of a rule's stretch, a jump or a kink that it was left to find
({py:func}`superglm.change_point`), and
{py:attr}`~superglm.SuperGLM.change_points` lists them all, each a
{py:class}`~superglm.FoundChangePoint`. The [how-to on constraining a
smooth](../../how-to/constrain-a-smooth.md) walks through both routes, and
through [the search](../../how-to/constrain-a-smooth.md#a-stretch-end-the-fit-finds).

```{eval-rst}
.. autosummary::
   :toctree: ../generated
   :nosignatures:

   ~superglm.SuperGLM.change_point
   ~superglm.SuperGLM.change_points
   ~superglm.SuperGLM.apply_shape_postfit
   ~superglm.SuperGLM.monotonize
   ~superglm.SuperGLM.apply_monotone_postfit
```
