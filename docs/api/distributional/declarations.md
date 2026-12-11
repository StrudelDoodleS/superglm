# Declarations

Inside a predictor or a `SuperGLM(terms=...)` list, {py:func}`~superglm.s` declares a smooth of one numeric
column, {py:func}`~superglm.cat` a categorical effect with a reference level,
{py:func}`~superglm.re` a random effect with a coefficient for every level,
{py:func}`~superglm.term` attaches any other feature specification to a
column, and {py:func}`~superglm.ti` and {py:func}`~superglm.interaction`
declare interactions between terms already in that list: `interaction(a, b)`
takes two declared terms (or a stretch from a term's `below`, `above` or
`within`) and, as `constraint=`,
[a rule on the interaction](../../how-to/constrain-interactions.md#a-rule-on-an-interaction), and `interaction(spec)` takes an explicit specification. A family helper
also takes a `{column: spec}` dict among its terms, one term per entry. The term
helpers return {py:class}`~superglm.BoundTerm` (whose `below`, `above` and
`within` return {py:class}`~superglm.TermStretch`, and whose `jump` and `kink` add
[a jump or a kink](../../how-to/specify-features.md#a-jump-or-a-kink) to a `SuperGLM`
spline) and
{py:class}`~superglm.BoundInteraction`; the family helper wraps them in a
{py:class}`~superglm.BoundPredictor`, which
{py:func}`~superglm.bind_predictor` also creates by parameter name for custom
families, and {py:class}`~superglm.Predictor` is the immutable configuration
underneath; the bound terms and `Predictor` are described on the
[Internals](../internals.md) page. The families and their helper methods are on the
[Families](families.md) page.

```{eval-rst}
.. autosummary::
   :toctree: ../generated
   :nosignatures:

   superglm.BoundPredictor
   superglm.bind_predictor
   superglm.term
   superglm.s
   superglm.cat
   superglm.re
   superglm.ti
   superglm.interaction
```
