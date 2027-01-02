# Diagnose

{py:meth}`~superglm.SuperGLM.diagnostics` is the per-group dictionary for
programmatic and audit access. {py:meth}`~superglm.SuperGLM.spline_redundancy`
reports knot spacing, basis correlation and effective rank, and
{py:meth}`~superglm.SuperGLM.discretization_impact` measures what binning the
smooth terms into rating-table bins and grids does to the predictions.
{py:meth}`~superglm.SuperGLM.iteration_diagnostics` is the per-iteration IRLS
table, a DataFrame available after `fit(record_diagnostics=True)`;
{py:meth}`~superglm.SuperGLM.reml_diagnostics`,
{py:meth}`~superglm.SuperGLM.ncv_diagnostics` and
{py:meth}`~superglm.SuperGLM.training_telemetry` are the solver's own records
as plain JSON-serialisable dictionaries with no tracking dependency, ready for
MLflow, files, logs or a governance system. After a
{py:meth}`~superglm.SuperGLM.fit_ncv` fit,
{py:meth}`~superglm.SuperGLM.ncv_heldout` and
{py:meth}`~superglm.SuperGLM.ncv_heldout_groups` return the held-out
predictions per scored row and summed per group.
{py:meth}`~superglm.SuperGLM.offset_check` checks whether a fitted model's
offset scales predictions as assumed, reporting actual over expected by offset
band and the free slope; see
[Read the offset check](../../how-to/read-the-offset-check.md).
{py:meth}`~superglm.SuperGLM.curve_check` checks each smooth term on the fitted
rows without refitting, reporting whether the curve misses a pattern its rows
leave, what to type (a larger curve, better placed knots, or values held off the
curve), and what that change is estimated to save on as many new rows; it runs
only when called (`summary()` does not run it); see
[Check the size of a curve](../../how-to/check-the-size-of-a-curve.md).
{py:meth}`~superglm.SuperGLM.compare` scores this fitted model row by row
against another fitted model or array of predictions via
{py:func}`~superglm.compare`, with paired or clustered standard errors,
optional mean Murphy diagrams and a Tweedie power sweep.
{py:meth}`~superglm.SuperGLM.report` checks averages, spread, surprises and
(when common) zeros across groups — and optionally compares with another model —
on rows the model was not fitted on, writing one HTML file; see
[Report on a model](../../how-to/report-on-a-model.md).

```{eval-rst}
.. autosummary::
   :toctree: ../generated
   :nosignatures:

   ~superglm.SuperGLM.diagnostics
   ~superglm.SuperGLM.spline_redundancy
   ~superglm.SuperGLM.discretization_impact
   ~superglm.SuperGLM.offset_check
   ~superglm.SuperGLM.curve_check
   ~superglm.SuperGLM.iteration_diagnostics
   ~superglm.SuperGLM.reml_diagnostics
   ~superglm.SuperGLM.ncv_diagnostics
   ~superglm.SuperGLM.ncv_heldout
   ~superglm.SuperGLM.ncv_heldout_groups
   ~superglm.SuperGLM.training_telemetry
   ~superglm.SuperGLM.compare
   ~superglm.SuperGLM.report
```
