# Inference results

The objects returned by `term_inference` (a `TermInference` for a main
effect, an `InteractionInference` for an interaction), `random_effects`,
`factor_smooth` and the spline diagnostics. When a fit-time shape rule
reaches interactions (`.with_interactions`), `TermInference.monotone_reaches`
names the interactions held with the term and `InteractionInference.monotone`
names the parent rules holding each interaction. `TermInference.points` has a
`TermPoint` for each jump and kink of a spline, and `TermInference.missing` holds a
`MissingLevel` describing what blank rows read on a term with `missing="level"` or
`"average"`. They are plain data containers; the model methods that produce them are documented on the
[SuperGLM pages](model.md), and the parts they are built from on the
[Internals](internals.md) page.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   superglm.TermInference
   superglm.TermPoint
   superglm.MissingLevel
   superglm.InteractionInference
   superglm.SandwichCovariance
   superglm.RandomEffectResult
   superglm.Explanation
   superglm.Report
   superglm.FactorSmoothResult
   superglm.SplineRedundancyReport
```
