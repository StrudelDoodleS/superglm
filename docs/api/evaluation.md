# Evaluation

Mean checks for any fitted model (`SuperGLM`, `SuperLSS`, `Splice`), a
{py:class}`~superglm.Forecast`, or arrays of stored predictions: CORP mean
reliability with a whole-graph consistency band
({py:func}`~superglm.mean_reliability`, {py:class}`~superglm.MeanReliability`),
paired and clustered score comparisons with mean Murphy diagrams and a Tweedie
power sweep ({py:func}`~superglm.compare`), and the share of a manual edit
undone by refitting the remaining terms ({py:func}`~superglm.refit_undo`,
{py:class}`~superglm.RefitUndo`).

Checks of the whole predicted law, for a `SuperGLM` (Gaussian, Gamma, Tweedie,
Poisson, negative binomial or binomial), a `SuperLSS` or a `Splice`: CRPS by
threshold, each model's Brier score of "outcome at most z" over every amount z,
whose area is its CRPS, with the difference's band and the split into
miscalibration, discrimination and uncertainty
({py:func}`~superglm.crps_by_threshold`, {py:class}`~superglm.ThresholdScores`),
and log score or CRPS comparisons of any two of them
({py:func}`~superglm.compare` with `which="log"` or `"crps"`). A splice's own
scores, residuals, actual over expected and paired comparisons are its methods
{py:meth}`~superglm.Splice.scores`, {py:meth}`~superglm.Splice.residuals`,
{py:meth}`~superglm.Splice.actual_expected` and
{py:meth}`~superglm.Splice.compare`.

Choosing a claim-size body on held-out rows, read under their truncation or
censoring: candidate bodies ranked by log score, each with its paired gap to the
best ({py:func}`~superglm.score_ladder`, {py:class}`~superglm.ScoreLadder`),
{py:func}`~superglm.compare` with `truncation=` and `censored=` for two of them,
and a generalized gamma fit placed against its log-normal, Weibull and gamma
special cases ({py:func}`~superglm.gg_map`, {py:class}`~superglm.GGMap`).

For worked examples and reading guides, see
[Read a reliability diagram](../how-to/read-reliability-diagram.md),
[Read a Murphy diagram](../how-to/read-murphy-diagram.md),
[Read claim-body choice](../how-to/read-claim-body-choice.md),
[Read CRPS by threshold](../how-to/read-crps-by-threshold.md) and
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
   superglm.crps_by_threshold
   superglm.ThresholdScores
   superglm.score_ladder
   superglm.ScoreLadder
   superglm.gg_map
   superglm.GGMap
```
