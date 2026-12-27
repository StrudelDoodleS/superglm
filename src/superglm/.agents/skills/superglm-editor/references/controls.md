# Editor controls and partial-curve steps

Open when asked what an editor control does, which control answers a question, how to run it from Python, or how to step part of a curve. Below, `S` is the `EditorSession`, `model` is a `SuperGLM`, `lss` is a `SuperLSS`, and `-` means the control changes nothing in the model. Use these public `EditorSession` methods rather than private attributes or helpers (check signatures with `inspect.signature` before the first call).

## Top bar

| Control | Answers or does | From Python |
|---|---|---|
| **Editor**, **Assess**, **Explain** | switch between editing curves, model diagnostics, and single-risk explanation (`SuperLSS` and `Splice`) | - |
| **Refit** (R), pending badge | refit once with every waiting structural change | `S.refit_pending()` |
| ✕ on the badge | cancel the running fit while keeping the model and waiting changes | - |
| **Undo**, **Redo** | step back or forward across one shared history for all terms | `S.undo()`, `S.redo()` |
| **Revert to original model** | return to the model as opened (**Undo** still restores earlier edits) | `S.revert_to_reference_model()` |
| **Refresh from Python** | pull changes made from Python into the open browser view | - |
| **Export** | save the edited model, Excel rating workbook, structure file or Python code | `S.save_model(path)`, `S.export_structure(path)`, `S.export_python(path)` |
| **Day / Night**, **Help** | switch colour theme; open control descriptions | - |

## Inspecting a term

| Control | Answers | From Python |
|---|---|---|
| **Feature list**, **Search features** | which terms exist, which were edited and which have waiting changes | `S.terms`, `S.edited_terms()`, `S.pending` |
| **Zoom**, **Home** | zoom into a curve or reset the view | - |
| **Chart / Table** | preview rating-table values and block notes (supports `re()` and main-effect `FactorSmooth` models) | `model.export_rating_tables(...)` |
| **Reference CI** | uncertainty band around the fitted curve | `model.relativities(with_se=True)` |
| **Unsmoothed** | curve without smoothing, to check whether smoothing hides local shape | - |
| **Free levels** | each band's unsmoothed level beside the curve | - |
| **Expanded / Collapsed** | show a collapsed group as its members or as one level | - |
| **Handles**, **Contrib**, **Build** | inspect basis contributions and drag individual control points | `S.control_points(term)`, `S.move_control_point(term, i, value)` |
| **Distribution panel** | full predicted distribution across a term with a marker at an amount or percentile | `lss.predict_quantile(...)`, `lss.predict_cdf(...)` |
| metric strip | training and validation deviance, AIC, AICc, BIC and log-likelihood | `model.metrics(...)` |

## Hand edits (immediate, no refit)

| Control | Does | From Python |
|---|---|---|
| **Select** (V), **Select all** | choose points or levels to edit | `S.select_x(term, lo, hi)`, `S.select_levels(term, [...])` |
| **Move** (M) | drag the selection vertically | `S.shift(term, np.log(1.10))`, `S.set_value(term, np.log(1.10))`, `S.set_values(term, indices, values)` |
| **Increase / Decrease selection** | nudge the selection up or down by 5% | `S.shift(term, np.log(1.05))` |
| **Smooth selection** | damp local wiggles inside the selection | `S.smooth(term, 0.5)` |
| **Straighten selection** | replace the selection with a straight line between its ends | `S.linear_interpolate(term)` |
| **Make increasing / decreasing** | enforce monotone order on the selection (may leave a step at the edge) | `S.isotonic(term, "increasing")` |
| **Level from left / right**, **Average** | flatten selection to its first value, last value or exposure-weighted mean | `S.level_left(term)`, `S.level_right(term)`, `S.weighted_average(term)` |
| **Snap to highest / lowest** | flatten selection to its maximum or minimum | `S.snap_highest(term)`, `S.snap_lowest(term)` |
| **Reset** | restore the term's fitted values | `S.reset(term)` |

Use a hand edit (with an audit note) when the business requires a specific number that the data do not give. When the data should decide subject to a shape condition, use a structural change or rule below and refit.

### Clean step on part of a curve

Saved models predict with the curves drawn on the chart across every spline kind (`cr`, `ps`, `bs`, `ns`), `Polynomial`, `Piecewise`, `OrderedCategorical`, `SuperLSS` and `Splice`, leaving untouched values identical to the fit and holding boundary shifts past the training range. Tools act on the chart's grid points (`n_points=200` by default) and run linearly on the link scale between adjacent points (within 0.1%). On integer numeric inputs, start or end `select_x` halfway between two whole numbers — e.g. `select_x("DrivAge", 59.5, 200)` for 60 and over, or `select_x("DrivAge", 0, 59.5)` for under 60 — so the step falls strictly between them with no refit and no shift on other terms (pass a larger `n_points=` to `edit(...)` when the range exceeds 100 units so consecutive integers keep at least two grid points between them). Earlier hand edits on that curve compose automatically. For a sharp discontinuity at an exact real-valued threshold, declare `.jump(at=60)` in the model (or stage `"rules"` with `points=[{"kind": "jump", "at": 60}]`, call `refit_pending()` once, then edit on either side).

```python
import numpy as np
import superglm as sg
from superglm.editor import edit

model = sg.SuperGLM(family="poisson", terms=[sg.s("DrivAge", k=10), sg.cat("VehGas")]).fit_reml(
    df, y, offset=np.log(exposure)
)
session = edit(model, train_data=(df, y, None, np.log(exposure)))
# 60 and over (+10%); use select_x("DrivAge", 0, 59.5) for under 60.
session.select_x("DrivAge", 59.5, 200).shift("DrivAge", np.log(1.10))
ages = df.head(1).loc[[0] * 5].assign(DrivAge=[40.0, 59.0, 60.0, 70.0, 88.0])
(session.to_model().predict(ages) / model.predict(ages)).round(3)
```

## Structural changes (queued for Refit)

| Control | Answers or does | From Python: `S.stage_structural(operation, term, {...})` |
|---|---|---|
| **Collapse** | merge levels into one shared factor | `"collapse"`, `levels`, `group_label` |
| **Ungroup** | split a collapsed group back into separate factors | `"ungroup"`, `levels` |
| **Set reference** | change the base level (factor 1); predictions stay unchanged | `"set_reference"`, `level` |
| **Make special**, **Back on the curve** | move an ordered band off the curve onto its own factor, or return it | `"special"`, `"on_curve"`, `levels` |
| **Flat, Line, Quadratic, Cubic** with **Tangent / Corner** | fit a stated polynomial degree on a stretch with tangent or corner joins | `"shape"`, `lo`, `hi`, `degree` (0 to 3), `join` (`"tangent"` or `"kink"`) |
| **Knots** (K): −/+, **Placed by**, **alpha**, **Reset knots** | adjust knot count, placement strategy or manual positions | `"knots"`, `count` with `strategy`, or `positions`, or `reset` |
| **Kind**, **Shrink** | switch spline kind or toggle shrinkage (`select`) | `"basis"`, `kind` or `select` |
| λ and **Mode** in **Summary** | fix the smoothing parameter or let the fit estimate it | `"smoothing"`, `mode`, `value` |
| **New levels →** (immediate, no refit) | choose how unseen levels score: error, base level or named group | `S.set_unseen(term, "base")` |

Queue every structural change (**Collapse**, **Ungroup**, **Knots**, **Shape**, rules) first, then call `S.refit_pending()` *once*: each refit refits the whole model and moves every other factor again (carrying over hand edits on unchanged terms as drawn). Snapshot `S.terms` before refitting, compare every other factor before and after, and either put unchanged factors back with `S.set_values(...)` or report the shift. Before calling `S.save_model(path)`, read `S.editor_history_records()` and give every step a note via `S.set_step_note(id, note)`, marking any `set_values` restore steps as helper steps that leave unchanged terms intact apart from the agreed changes (and say so in the report).

## Shape rules (queued for Refit)

| Control | Enforces in the fit |
|---|---|
| **Increasing**, **Decreasing**, **Convex**, **Concave**, **Flat (rule)** | shape over the selected stretch |
| **Decreasing, then increasing**, **Increasing, then decreasing**, **Convex, then concave**, **Increasing, then flat** | turning-point shape where the fit locates the turn |
| **Jump**, **Kink** | step or corner at the selected value, or located by the fit |
| **Cap** | relativity cap between a floor and ceiling across the whole curve |
| **Point anchor** | pin the curve to a stated factor at one point |
| **Step limit** | bound the rate of change per unit |
| **With interactions** | extend the rule across every interaction slice |
| **Found**, **Pinned**, **Take off**, **Copy Python** | let the fit locate an endpoint, pin it, remove the rule, or copy code for the term |
| **Compare without rule** | privately refit without the rule to measure its cost; keeps the current model |

From Python, declare shape rules directly on the term with `constraint=` (`sg.Constraint.fit`, see the `superglm` skill).

## Assess and Explain

| Control | Answers |
|---|---|
| **Validation** | training, validation and test scores, and what edits changed |
| **Cross-validation** (requires `cv=`), **Run CV on current model** | whether curves hold across folds and whether edits survive CV |
| **Final fit** | refit on training plus validation rows and reapply edits; test rows stay untouched |
| **Smoothing search** | whether smoothing converged and what happened if not |
| **Actual over expected** | which segments are miscalibrated |
| **Mean reliability** | whether predictions are calibrated from lowest to highest |
| **Q-Q plot**, **PIT histogram** | whether the distributional family fits |
| **Quantile calibration**, **Exceedance reliability**, **Calibration by threshold** | whether percentiles, tail probabilities and threshold cut-offs hold |
| **Residuals by input**, **Worm plot** | which input's mean, spread or shape is off |
| **Residual map** | whether two inputs interact |
| **Edit against fit** | whether held-out rows prefer the edited model or the fitted one, and by how much |
| **Explain** (`SuperLSS` and `Splice`) | one risk's full distribution and its drivers beside up to seven others |
| **Compare with the original**, **Highlight outside the band**, **Reading guide** | plot overlays and reading notes |

On a `SuperGLM`, **Assess** shows the first four rows only; checks from **Actual over expected** to **Edit against fit** apply to `SuperLSS` (including `NegativeBinomialLS` count models; for `SuperGLM`, use the Python check functions in the `superglm` skill).

## Inspector

| Control | Answers or does |
|---|---|
| **Summary**: All, Edited, Waiting | per-term size, smoothing and tests; edited and waiting terms |
| **Refit offsets**, **Re-profile p**, **Re-estimate theta** | refit remaining terms around held edits (`S.refit_with_edited_offset()`, keeping source `aic_df` and refusing out-of-range values under `extrapolation="error"`); re-estimate family power or dispersion (`S.reprofile_distribution(...)`) |
| **History**, pencil | audit log of who changed what, when and why (`S.editor_history_records()`, `S.set_step_note(id, note)`) |
| **Settings** | auto-refit after each change, keep reference level, colour theme |
