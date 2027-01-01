# Export rating tables for a distributional model

A fitted {py:class}`~superglm.SuperLSS` can be exported as rating tables in the same way as a
{py:class}`~superglm.SuperGLM` (see [Deployment](deploy-a-fitted-model.md)). Every parameter on
any link can be tabulated, so a workbook can hold tables for the location, spread, shape or zero
probability on separate sheets.

```python
payload = model.rating_table_payload(train, offsets={"mean": np.log(exposure)})
model.export_rating_tables("tables.xlsx", train, offsets={"mean": np.log(exposure)})
```

`train` is the book the tables describe: it gives each level its exposure, and the columns any
offset is read from. `offsets` is what `predict_parameters` takes, and is needed for the same
offsets. Pass `sample_weight=` to weight the exposure column.

## What each table holds

Each parameter's table set contains a base (`C2`) and one block per term, interaction and offset.
On a log link or a floored log link, the numbers are multiplicative factors; multiply the base by
one factor from each table, and `rule` states how the parameter follows from that product:

| Family and parameter | The table holds | The model's parameter is |
| --- | --- | --- |
| any `mean` on a log link | Mean | the product |
| Gamma `scale` | CV (coefficient of variation) | the product |
| log-normal `scale` | Sigma above its floor | floor + product |
| negative-binomial `theta` (log link) | Overdispersion (1/θ) | 1 / product |

On every other link, the column heading and combining rule match
[Tables on every link](deploy-a-fitted-model.md#tables-on-every-link), and cell `A4` states the
rule as a spreadsheet formula:

| Parameter | Link | Column holds | `rule` | How the parameter follows |
| --- | --- | --- | --- | --- |
| Gaussian `location` | identity | amounts | `sum` | `base + the amount from each table` |
| beta `mean`, hurdle `zero` | logit | odds ratios | `odds` | `odds / (1 + odds)`, where `odds = base × product of the odds ratios` |
| two-piece normal `skew` | bounded logit | amounts | `inverse_of_sum` | `low + width / (1 + EXP(-sum))`, with `low` and `width` printed in cell `A4` |

The floor of a log-normal sigma is written as its own cell, `Floor`, on the sheet. Leaving it out
mispredicts every row by the floor's share of sigma: with the default floor of 0.01,
2% at a sigma of 0.5 and 10% at a sigma of 0.1. The sheet also gives CV = sqrt(exp(σ²) − 1).
For the negative binomial a higher factor always means more variance:
variance = mean + mean² × overdispersion, and an offset enters as exp(−offset).

The **Summary** sheet lists each table under the editor's name for its parameter (Mean, CV,
Overdispersion, Dispersion), with the name used in code beside it. Its **Floor** column appears only
when some parameter has a floor, which today means a log-normal. Its notes define **Weight**, the sum
of the sample weights in a bin or level (the row count when no weights were given), and for a
Tweedie model give the chance of no claim: exp(−λ) with λ = mean^(2 − p) / (dispersion × (2 − p)),
where p is the model's power.

## What is left out

A constant parameter (no terms and no offset) on any link other than log or floored log needs no
table: its value is reported in `payload.omitted`. A parameter holding a term that has no exact
table is also omitted: `Polynomial` and `Piecewise` terms, surface interactions (`ti`),
spline-by-categorical interactions, factor smooths, and grouped categoricals. A parameter is also
left out if two rows of a factor table would write the same cell key (for example `1` beside `"1"`,
or a fitted level named `(any other level)` under `unseen="base"`). Each left-out parameter gets one
sentence in `payload.omitted`, and the others are still exported. If no parameter qualifies,
the call raises `ValueError` with every sentence.

## Reading the payload

`payload.parameters` holds one table set per parameter, with `quantity`, `link`, `rule`, `floor`,
`base_relativity`, `main_effects` and `interactions`. `base_relativity` stores the base of the
rule (a factor on log or floored log links, base odds on logit links, or a link-scale amount on
additive links), and `note` states the rule in words. `payload.blocks()` keys every block as
`"<parameter>:<term>"`, such as `"mean:age"`. A spline is its exact piecewise cubic, read
as for a `SuperGLM` workbook in [Deployment](deploy-a-fitted-model.md); a closed spline (`period=`)
emits bounded `[lower, upper)` rows with the first piece repeated one turn on and writes the same
whole-turn lookup note above its table (under the block's title) as in `SuperGLM`. A categorical
holds one entry per level against its reference level, with a trailing `(any other level)` row
matching its base level when `unseen="base"` (and a matching row or column in its interactions). A
random effect holds one entry per fitted level followed by a trailing `(any other level)` row at
`1.0` on multiplicative links or `0.0` on additive links for any unlisted level (omitted under
`unseen="error"`).
Random-effect levels keep their raw values (converting worksheet-unsafe values such as
timestamps finer than a millisecond to text), so look them up by value as in a `SuperGLM`
workbook. Categorical levels are stored as text (`str(level)` of the level as fitted) in both
main tables and interaction headings: compare them as text, and convert any column whose type
has changed since fitting back to its fitted type before looking up a level. A training
level that is not found is a lookup mistake, not an unseen level. The tables follow the curves the
model predicts with, so a model whose curves were changed by hand is tabulated as drawn.
