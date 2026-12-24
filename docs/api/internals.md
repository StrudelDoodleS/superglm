# Internals

Objects the library builds on your behalf. You rarely write them, but they
appear in signatures, inside the records a fit returns, and in tracebacks, so
each has a page. None is needed to fit, read or deploy a model the documented
way; a few carry options you reach for only when the default construction is
not enough.

## Interaction types

Pass two declared terms to `interaction(a, b)`, or a column-name tuple in
`interactions=[("age", "region")]`, and the constructor picks one of these from
the two parent feature specifications; pass one explicitly only when you need
its options. The [how-to on interactions](../how-to/specify-interactions.md)
says which combination produces which type.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   superglm.TensorInteraction
   superglm.SplineCategorical
   superglm.PolynomialCategorical
   superglm.NumericCategorical
   superglm.CategoricalInteraction
   superglm.NumericInteraction
   superglm.SplineNumeric
   superglm.PolynomialInteraction
```

## SuperLSS predictor plumbing

The [declaration helpers](distributional/declarations.md) return a
{py:class}`~superglm.BoundTerm` or {py:class}`~superglm.BoundInteraction`, a
feature specification attached to a named column, and a term's `below`, `above`
and `within` return a {py:class}`~superglm.TermStretch`, the part of the term an
interaction applies on; a family's helper method
wraps them in a {py:class}`~superglm.BoundPredictor`, listed with the
[declarations](distributional/declarations.md), and
{py:class}`~superglm.Predictor` is the immutable configuration
{py:class}`~superglm.SuperLSS` reads underneath.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   superglm.BoundTerm
   superglm.TermStretch
   superglm.BoundInteraction
   superglm.Predictor
```

## Constraint machinery

{py:obj}`~superglm.Constraint` is what you write, and `Constraint.fit.increasing`
and its siblings are {py:class}`~superglm.ConstraintSpec` values: one shape
constraint, with when it applies and what it requires. Fit-time rules combine with
`&` into a {py:class}`~superglm.ConstraintRules` and can carry a stretch or
`.with_interactions` to hold the rule across the term's interactions. Where a fit-time
constraint is enforced by quadratic programming it is expressed as the linear
inequalities of a {py:class}`~superglm.LinearConstraintSet`. Behind
{py:meth}`~superglm.SuperGLM.apply_shape_postfit`, monotone constraints are
repaired by a {py:class}`~superglm.MonotoneRepairer` and curvature constraints
by a repairer of their own that is not exported; both record what they did in
a {py:class}`~superglm.MonotoneRepairResult`.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   superglm.ConstraintRules
   superglm.ConstraintSpec
   superglm.LinearConstraintSet
   superglm.MonotoneRepairer
   superglm.MonotoneRepairResult
```

## Parts of a term inference

{py:class}`~superglm.TermInference`, which
{py:meth}`~superglm.SuperGLM.term_inference` returns for a main effect, can
carry these two, depending on the term: the continuous fitted curve for
plotting, and the knot and basis metadata of a spline term. For an interaction the method returns an
{py:class}`~superglm.InteractionInference` instead, listed with the other
[inference results](inference.md).

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   superglm.SmoothCurve
   superglm.SplineMetadata
```
