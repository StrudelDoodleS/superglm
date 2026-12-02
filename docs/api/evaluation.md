# Evaluation

Mean checks for any fitted model (`SuperGLM`, `SuperLSS`, `Splice`), a
{py:class}`~superglm.Forecast`, or arrays of stored predictions: CORP mean
reliability with a whole-graph consistency band
({py:func}`~superglm.mean_reliability`, {py:class}`~superglm.MeanReliability`),
paired and clustered score comparisons with mean Murphy diagrams and a Tweedie
power sweep ({py:func}`~superglm.compare`), and the share of a manual edit
undone by refitting the remaining terms ({py:func}`~superglm.refit_undo`,
{py:class}`~superglm.RefitUndo`).

For worked examples and reading guides, see
[Read a reliability diagram](../how-to/read-reliability-diagram.md),
[Read a Murphy diagram](../how-to/read-murphy-diagram.md) and
[Compare an old model with new data](../how-to/compare-an-old-model-with-new-data.md).

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   superglm.mean_reliability
   superglm.MeanReliability
   superglm.compare
   superglm.Forecast
   superglm.refit_undo
   superglm.RefitUndo
```
