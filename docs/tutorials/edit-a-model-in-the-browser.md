# Editing a Fitted Model

The SuperGLM editor is a compact analyst workspace for reviewing and adjusting fitted
one-dimensional effects. Python owns the fitted model, edit history, summaries, and evidence; the
browser provides a fast visual preview and sends completed actions back to Python.

## Open the Editor

Create an editor session from a fitted model and display its widget in Jupyter or VS Code:

```python
from superglm.editor import EditorSession

session = EditorSession.from_model(
    model,
    terms=["age", "territory"],
    train_data=(X_train, y_train, w_train),
    validation_data=(X_val, y_val, w_val),
)
session.widget()
```

`superglm.editor.edit(model, ...)` takes the same arguments and returns the same kind of session.

Each data argument is a tuple `(X, y)`, `(X, y, sample_weight)` or `(X, y, sample_weight, offset)`:

- **`train_data`** is the data the model was fit on. Refit, the rating table and Final fit use it.
  Without it they use the fit data the model kept, if it kept any.
- **`validation_data`** is scored on the metric strip and in Validation, under Assess. Final fit
  also trains on these rows.
- **`test_data`** is scored in Validation, under Assess. Final fit never trains on it.
- **`cv`** is a `cross_validate` result for Cross-validation, under Assess, and **`cv_data`** holds
  the rows its folds were drawn on. See [Cross-validation](#cross-validation).
- **`terms`** limits the editor to the named features. Leave it out to edit every feature.

The standard iframe is 1180 by 720 pixels. At narrower notebook widths the inspector becomes a
drawer; in a short window the workspace scrolls instead of shrinking the plot into an unusable
strip.

### Which models open, and what a curve shows

The editor opens every fitted SuperGLM, whatever its family and link, and every SuperLSS
family except `DirichletLSS`, whose response is a set of shares rather than one number, and
`MultinomialLSS`, whose response is one of several named classes. A
SuperLSS parameter can be on any link, its default or one you chose. It also opens a fitted
`Splice`, split or layer, as one model: see [A Splice](#a-splice). It refuses to open any model
with a term that opted in to blank values (`missing="level"` or `missing="average"`), naming those
terms (see [Rate policies with a blank value](../how-to/rate-blank-values.md)); in the Assess tab,
blank values of a grouping column are shown as `(missing)`.

Each curve is the term's contribution to one linear predictor, and what the chart draws follows
the link that predictor was fitted on:

| The term's link | The curve shows | No effect | An edit changes |
| --- | --- | --- | --- |
| log | the relativity: the factor the term multiplies its parameter by | 1.00 | the relativity |
| log with a floor (the log-normal's σ) | the relativity of the parameter above its floor | 1.00 | the relativity |
| logit | the relativity of the odds | 1.00 | the odds relativity |
| identity | the amount the term adds, in the parameter's units | 0 | the amount added |
| any other (inverse, probit, cloglog, square root, a power or a bounded link) | the effect on the link scale | 0 | the effect on the link scale |

The negative binomial's θ is the one exception: its curve is the relativity of the
overdispersion, 1/θ, so it rises where overdispersion rises. The axis label says which
quantity a curve shows, for example *relativity of the CV*, *effect on the mean* or *effect on
the probit scale of the mean*, and Cross-validation, under Assess, draws the same values.

The distribution panel below the chart and the Explain tab draw every SuperLSS family that has
a distribution function. Both set every offset to zero, whatever the training rows carry:

- For log-normal (mean form), gamma and Tweedie models on their usual links, the panel follows a
  drag as you make it. For every other family, and for these three on other links, it redraws
  once the edit lands, when you release the pointer. For those families both views compute
  percentiles from the 0.0001th to the 99.9999th, and say so when you ask for one further out.
- A row cannot be drawn where its amounts are too large or too small to compute, or its
  parameters are outside the values they can take. It is named and left out, and the others are
  drawn, except in a model whose panel follows a drag: there a message takes the place of the
  plots until every row can be drawn.
- The Explain tab never follows a drag; it updates when an edit lands.
- A family whose response can be negative, such as the normal, draws on a linear amount axis.
  The others draw on a log axis.
- Counts, such as the negative binomial's, are drawn as bars in the Explain tab; the panel shows
  one sentence saying it does not draw them.
- A family without a distribution function gets one sentence in place of the plots, and the rest
  of the editor works.

The exported rating table and its browser preview hold multiplicative factors on a log or
floored log link, odds ratios on a logit link, and additive link-scale amounts on any other link.

### On Databricks and other hosted notebooks

`session.widget()` normally serves the editor from a small web server on the machine that runs
Python, and the notebook shows that page. On a hosted notebook such as Databricks, your browser
cannot reach that machine, and the page shows "refused to connect". Run the editor inside the
notebook cell instead. It needs one extra package, which a notebook cell installs with
`%pip install "superglm[notebook]"`:

```python
from superglm.editor import EditorSession

session = EditorSession.from_model(model, train_data=(X_train, y_train, w_train))
session.widget(mode="notebook")
```

On Databricks, once the package is installed, `session.widget()` picks this mode by itself; without
it, the editor keeps its web server and warns with the install line. Use `mode="notebook"` on any other
notebook whose browser is not on the machine running Python, such as a remote JupyterHub, and
`mode="server"` to keep the web server where both run on one machine.

The editor behaves the same in either mode, with five differences:

- It answers only while the notebook is idle, so it waits while another cell runs.
- **Export** downloads through the browser, which some workplaces block. **Save to Kernel Path**
  writes the file on the cluster instead, for example to a Unity Catalog volume such as
  `/Volumes/catalog/schema/volume`.
- **Open Folder** is not offered, because the folder is on the cluster rather than on your
  computer.
- **Open in new window** is not offered, because a second window cannot reach the notebook.
- Each change travels to Python as one notebook message, which carries at most 4 MB. A larger
  one, such as a very long History note, is refused with a message saying so; make it in smaller
  steps or in Python on the session.

Databricks' dark theme inverts the colours of every cell's output. The editor undoes that, so its
Day and Night themes look as they do anywhere else, and **Follow the browser** follows the
Databricks theme.

## Find a Feature

The feature list on the left names every term in the editor, grouped as the chart groups them,
with each term's kind and effective degrees of freedom. The current term is highlighted. In a
`SuperLSS` model, the Mean is blue and a second parameter (such as CV) is orange; the open chart
shows a matching chip before the term's name and draws its curve, points and interval in the same
colour. A plain `SuperGLM` has no chip and stays blue.

- Type in the search box to filter the list. Enter opens the first match and Escape clears the
  search.
- The arrow keys step between features; Enter or a click opens one.
- Click a heading to collapse or expand its terms. A collapsed heading shows how many terms it
  holds and how many are waiting for refit. Search looks inside collapsed headings too, and opening
  a term expands the headings above it.
- The toggle at the top collapses the list to a thin strip that names the current term, so the
  plot keeps its width. The editor remembers your choice.
- In a window narrower than about 1280 pixels, the list starts collapsed until you open it.

## Select, Move, Zoom, and Handles

- **Select** picks points or levels:
  - Click a point to select it.
  - Shift-click another point to select every point between the two, by position along the axis,
    whatever their heights.
  - Ctrl-click (Cmd-click on a Mac) adds or removes one point, on any term.
  - The point clicked last, with or without Ctrl or Cmd, is where the next Shift-click starts.
  - A click on the curve between two points selects the nearest point. A click on empty space
    changes nothing.
  - Drag a box to select the points inside it. **Select all** selects the whole term.
- **Move** drags selected relativities. The curve previews immediately and Python confirms the edit
  when the pointer is released.
- **Zoom** drags a box, and the mouse wheel zooms around the pointer. In the other tools, click the
  chart and the wheel zooms it (a slight border shows it is active); click outside it, or press
  Escape, and the wheel scrolls the page. Ctrl or Cmd with the wheel, or a pinch, zooms at any time.
  Shift-drag or a middle-button drag pans, and Home restores the fitted extent.
- **Handles** edits a spline through fixed-x control handles. In Handles mode, when the fitted
  term exposes its basis, **Contrib** shows each basis function's contribution and **Build**
  animates them into the spline. Settings sets how long Build takes. On a closed curve (`period=`),
  one handle sits at each knot, with the join handle at the upper end moving both ends of the curve
  together (there is no handle at the lower end); **Contrib** and **Build** show one piece per
  handle, with pieces beside the join running off one end of the chart and back in at the other.

The active mode is always visible in the mode switch at the left of the chart's toolbar. Hover
briefly over an icon, or focus it with the keyboard, to see its name and shortcut.

## Ordered Categorical Splines

An ordered categorical fitted with a spline basis, such as
`OrderedCategorical(order=..., basis=Spline(...))`, is drawn as its spline, with a dot on each
level. Special levels (`specials=`) are drawn as separate dots.

- **Handles** works as it does on a numeric spline. Each handle is one spline coefficient, and
  moving it shifts every level by the spline's change there, so a level edited on its own keeps
  its offset from the spline and a handle can sit off the curve.
- Special levels do not move with the handles. Moving a special level directly changes predictions
  for that level alone in both SuperGLM and SuperLSS (except on a SuperLSS term that also has a
  fit-time shape rule).
- **Contrib** and **Build** show the spline's basis between the levels.
- Handles is off while some of the term's levels are collapsed into a group.
- Handles is off while the term holds a shaped range.

When Handles is off, hover over it to see the reason.

### Closed curves (`period=`)

A closed spline or closed ordered term shows its period beside its kind in the term header (for
example `spline · period 12`).

- **Handles:** one handle stands at each knot, with the join handle at the upper end moving both
  ends together and no handle at the lower end. On months by name, December's handle is at the
  join and moves January and November slightly, as any handle moves its neighbours.
- **Exposure strip:** smoothed round the circle so January and December keep their own heights
  without dipping at the ends.
- **Grouping across the join:** on closed ordered levels, December and January can be selected and
  grouped into one level across New Year, and ungrouped back apart.
- **Hand edits:** the two ends represent the same point on the circle, so editing either end moves
  both together, and **Reset** restores both.
- **Tools off on a circle:** **Shape**, **Jump**, **Kink** and **Shrink** are disabled, each
  stating its reason on hover; **Kind** offers Cubic regression only; **Knots** places knots
  (requiring at least two beside the join) without drawing basis pieces.

## See a Spline Without Its Smoothing

The **Unsmoothed** icon in the chart's toolbar draws a spline term fitted again with its smoothing
switched off, as a solid green line over the curve, with **unsmoothed** in the legend. On an
ordered term, **Free levels** does this job instead: see
[Compare with free levels](#compare-with-free-levels).

- The model is fitted again with the term's smoothing at zero, on the same knots. Every other
  term keeps the smoothing the model chose for it.
- The line is drawn under the same centring as the curve. Each is centred on its own fit, so
  the two need not meet.
- The line is one fit per term. The icon is busy while it runs, and you can go on editing.
- The choice stays on as you move between spline terms, until you turn it off.
- Hand edits keep the line. A refit fits it again.
- A spline needs rows under each of its basis functions to be fitted without smoothing. Across
  a gap in the data it has none there, so no line is drawn, and the icon stays on. Hover over it
  for the reason. Fewer knots, or knots where the rows are, fix it.
- A line far from the curve does not squash the chart: past the curve's own range again above
  and below, it runs off the plot.

## Curve Selection Operations

The floating palette acts on the current selection:

- Increase or decrease moves the selected relativities by five percent. On a curve of added
  effects (identity and other links) the step is five percent of the size of the linear
  predictor on an average training row, so on an identity link it moves an average row by about
  what five percent would.
- Smooth reduces local variation while respecting adjacent unselected values.
- **Straighten selection** interpolates the selected relativities between their first and last
  points.
- Increasing and Decreasing replace the selection with the closest monotone curve,
  weighted by exposure. It is not tied to the points either side, so it can
  leave a step at an edge.
- Level left, Average, and Level right flatten the selection to the named reference value.
- Snap highest and Snap lowest flatten to the selected extreme.

The icons remain compact so the plot stays large. Their delayed hover and immediate focus
explanations describe the action before it is run.

### What the saved model holds

The saved model (**Export**, `to_model()`, `save_model()`) predicts with the curves drawn on the
charts, across `SuperGLM`, `SuperLSS`, `Splice`, and every kind of curve:

- Raising a stretch by 10% lifts predictions by 10% at every value inside it, while values left
  untouched keep the fit's predictions unchanged. Between two chart points the change runs in a
  straight line on the link scale (or stays level on a flattened stretch), and the saved curve stays
  within 0.1% of that everywhere.
- Past the ends of the training data, an edit stays at its boundary shift: raising ages 75 and above
  by 10% keeps that 10% lift at age 110 too.
- Fitted coefficients (`coef_`, `coef_by_predictor_`, `result.beta`), standard errors and effective
  degrees of freedom remain the fit's — they describe the original fit, not the hand edits. Score
  with `predict()`, `predict_parameters()`, or the exported rating tables rather than reading
  coefficients directly.
- Edited curves are saved with the model, each against the fit it was made on. Reopening a saved
  model in the editor carries its hand edits into Run CV, Final fit and Refit (where offered). A
  file saved by an earlier version records only the edited term names without their curves, so Run
  CV, Final fit and Refit leave those edits out, and the Cross-validation tab says so.
- Refitting the saved copy in Python drops hand edits. Running **Refit** inside the editor reapplies
  them as drawn on terms that were not restructured: see
  [Waiting Changes and Refit](#waiting-changes-and-refit).
- Tools act on the chart's grid points, so an edit fades out between the last selected grid point
  and the next one. For an evenly spaced numeric column (such as whole numbers or half steps
  spanning up to 400 steps), the chart places a grid point on every observed value, so
  `session.select_x("DrivAge", 18, 24)` moves ages 18 to 24 in full. When values are not evenly
  spaced, or when `n_points=` is given explicitly, a value between two grid points moves by only
  part of the edit. A piecewise linear term has grid points at its knots only, so an edit up to
  24 fades out from the last selected knot to the next knot regardless of column spacing.

## Waiting Changes and Refit

Collapse, Ungroup, Set reference, Make special, Back on the curve, the four shapes (Flat,
Line, Quadratic and Cubic) and knot changes change the structure of a term, so the model must be
refit before they take effect. They do not refit one by
one: each change waits, and **Refit** in the application bar applies every waiting change in one
fit.

While changes wait:

- the chart draws them over the last refit's curve: a waiting group is named on a dashed bracket
  under the axis, with its members' bars dashed in the group's colour, and a waiting range is a
  dashed box tagged "waiting for refit";
- the curve, the metrics and the summary still describe the last refit;
- the feature list marks each term that has a waiting change with an amber dot;
- the Refit button shows how many changes wait;
- the status line under the chart starts with the count, for example "2 changes waiting for
  refit".

Choose **Refit**, or press R, to apply them. Unless you switch fit method, the refit carries over
the non-default arguments from the opened model's fit call — such as its tolerances and iteration
limits, though never `lambda2_init`, which is a starting value only; **Final fit** does the same.
The refit runs in the background, so you can keep reading
every term and tab while it does:

- A pill beside Refit shows how long it has run. Where the fit searches for a place, such as a turn
  or a jump, it counts the places tried: "Refit · place 15 of 28".
- The ✕ on the pill stops it, and leaves the model and the waiting changes as they were.
- A change made while it runs is not taken, and the status line says to try again.

Once it ends, the refit is one step in the history:

- Hand edits on terms whose structure did not change are put back on the refitted model. Putting
  them back is one more history entry, "Hand edits carried over: DrivAge, VehAge", and Undo of that
  entry returns those terms to the refitted curves.
- Hand edits on a term that a waiting change restructures are dropped. Undo brings them back.
- If the fit is refused, the model and the waiting changes stay as they were, and the message
  says to undo the last waiting change and try again.

To refit after every change instead, turn on **Refit after every structural change** in Settings.
Each change then refits straight away, and one Undo takes it back. The heading over these icons in
the selection palette reads **Structure** while changes wait for Refit, and **Refit** while each
one refits at once.

From Python, `session.stage_structural(...)` makes a change wait and `session.refit_pending()`
applies every waiting change; choose **Refresh from Python** to see them in the browser.

## Group and Ungroup Categorical Levels

Expanded and Collapsed display modes change only how an existing fitted grouping is drawn. They do
not rename levels or change the fitted model. **Groups shown as**, in Settings, chooses the mode a
term opens in.

Select levels and choose **Collapse** to combine them into one group, named after its members, for
example `B10+B11`. Select grouped levels and choose **Ungroup** to separate them again. Both wait
for Refit; see [Waiting Changes and Refit](#waiting-changes-and-refit).

With **Keep the reference level when collapsing** on in Settings, which is the default, the
reference stays where it is:

- Collapsing other levels leaves the reference level as it is.
- Collapsing the reference level into a group makes that group the reference.
- Ungrouping some levels out of the reference group leaves the reference with the levels that stay
  grouped.

The reference chip then reads "kept". With the setting off, a collapse or ungroup lets the term
choose its reference again by its own rule, most exposed or first, so the reference can move to
another level.

Long category names may appear shortened with an end ellipsis on the x-axis. This is display-only.
Hover or focus the tick (or inspect the point tooltip) for the complete value; selection, grouping,
history, exports, and saved models retain the exact original string.

## Set a Reference Level

The reference level is the one whose relativity is 1.00. A chip beside the term's kind and EDF
names it and says how it was chosen: most exposed, first, pinned, or kept through a collapse or
ungroup.

To pin a different level, select exactly that one level and choose **Set reference** in the
selection palette. It waits for Refit, and until then the chip shows the waiting choice, for
example "reference B3 · waiting".

- Predictions stay the same unless the model has a selection penalty.
- If the term rates unseen levels at the reference, their rate moves with it.
- In the Collapsed display, selecting a whole group pins the group.
- Special levels of an ordered term cannot be the reference.
- A term used by an interaction cannot change its reference.

## Special Levels of an Ordered Term

An ordered term's curve smooths each level toward its neighbours. A level that is different in kind,
such as a missing-value band or a level with a structural zero, can be taken off the curve as a
special level, with an estimate of its own, as `OrderedCategorical(specials=[...])` declares in
code.

### Compare with free levels

To see which levels the smoothing overrides, choose **Free levels** in the chart's toolbar. The
model is fitted again with the term's levels all free, as a plain categorical with the same groups
and reference, and each level is drawn behind the curve as a green diamond at its relativity to the
reference, the diamonds joined by a green line. The reference's diamond sits at 1, as in a
categorical's output. One button turns both on and off.

You can also fit the free levels in code, with the model itself: `fit()` and `fit_reml()` take
`compare_free_levels=True`, which frees every ordered term together in one second fit and keeps it
as `model.free_levels_model_`. A term used by an interaction is left as it is. To free one term,
pass its declaration, or for a SuperLSS the parameter and the declaration, such as
`compare_free_levels=(model.family.mu, age_band)`. The editor then draws that fit rather than
making its own, and the legend says **fitted free together** when the fit freed several terms.
After a Refit the editor makes its own again.

In a SuperLSS session the levels are freed for the parameter in view only. The other parameters'
terms stay smooth, and the whole distribution is fitted again with them.

- Each diamond's 95% interval against the reference shows while **Reference CI** is on, as a green
  whisker through the diamond. The free series sits just right of each level, so its intervals
  stand beside the curve's own, in blue with caps through the curve's points. The reference has
  neither: it is 1 by definition.
- The free interval is usually the wider: each level is estimated from its own rows alone, while
  the curve borrows strength from its neighbours, most of all beside the reference.
- When the editor makes the fit for a SuperGLM, a level the smoothing overrides has its diamond
  filled in: the curve holds it away from what its own data says. It is marked whether the
  intervals show or not. For a SuperLSS, or free levels fitted in code, no level is judged.
- That judgement compares the free fit with the curve after centring both on the levels'
  exposure-weighted average, not at the reference. Otherwise a curve that misses the reference
  itself would mark nearly every level. So a filled diamond need not have its whisker miss the
  curve, and a whisker that misses the curve need not be filled.
- The judgement allows for the curve's own pull toward each level. A model fitted with
  `retain_fit_state=False` keeps nothing to measure that pull, so the judgement allows for any
  correlation between the curve and the free estimate, which makes it stricter, and a note says
  so.
- The judgement is widened for the number of levels compared, so a filled diamond is rarely
  chance.
- Each level is judged on its own. Making one level special moves the curve, and with it the other
  levels' marks.
- A level with little exposure has a wide interval. The smoothing helps such a level, so leave it
  on the curve. It does not move the other levels' marks.
- Some levels have no free value to draw, and get no diamond; a note names them:
  - a level whose every response is 0, such as a band with exposure but no claims, or, for a
    yes/no response, every response 1;
  - a level whose rows another term covers exactly, such as a categorical with one level for just
    those rows.
- The judgement also allows for any correlation between the two fits, and a note says why, when
  the session's training data holds the model's rows in another order or other rows, when the
  family and link leave the pull unmeasured where rows sit far from their fitted mean (a Gaussian
  response with a log link, say), when the model has a shape-constrained P-spline, when a
  curve's binding constraints cross a level of almost no weight, or when the fit cannot be
  measured for another reason the note gives.
- No level is judged, and a note says why, when either fit stops before it converges (raise the
  model's `max_iter`), or when a custom penalty removes the term from the free fit, which then
  draws its levels flat.
- The comparison is one more fit, like Refit, and holds the editor while it runs.
- It stays on the chart until you choose another term or the model changes.
- Turned off and on again for the same term and model, it comes back at once, with no new fit.
- A level with no free value, named in the note, leaves a gap in the line. If the reference has
  none, the levels are drawn by their gap from the curve instead, and the note says so.
- If the model has a selection penalty, it is lifted from this term for the comparison, so the
  free levels are not shrunk. The other terms keep theirs. A custom penalty that cannot be limited
  to some terms shrinks the free levels too, or removes them, and the legend then says so.
- Hand edits are not part of either side: the curve and the free levels are both fits.

### Make special and Back on the curve

Select one or more levels on the curve and choose **Make special** in the selection palette. It
waits for Refit, with a dashed ring round each level. After the refit the levels sit apart from the
curve, each with its own estimate.

- The reference stays on the curve: set another reference first.
- A level in a group cannot be made special: ungroup it first.
- A level with no rows in the data cannot be made special: it has nothing to estimate from.
- A level where a shaped range starts or ends, or a stated knot or break, stays on the curve: move
  or remove the range first.
- At least two levels must stay on the curve.

To put special levels back, select them and choose **Back on the curve**. Each goes back to its
place in the order.

- A level declared special in the term's code has no place on the curve, so Back on the curve is
  unavailable for it. Change the declaration instead.
- As with other structural changes, hand edits on the term are dropped by the refit, and Undo
  brings them back.

Run CV on the current model afterwards to check that the change holds up across the folds.
Structure files record the special levels, so the next model can make the same levels special.

## Where New Levels Go

When a model predicts, it can meet a level its fit never saw, such as a brand added after the fit.
On a categorical term, **New levels →** in the bar above the chart chooses what prediction does
with such a level:

- **Refuse** stops the prediction with an error that names the level. This is the default.
- **Reference** rates it at the reference level, relativity 1.00, and warns, naming the level.
- A group, listed by its name, gives it that group's relativity, and warns, naming the level.

The choice changes predictions only. Nothing refits, the curves stay as they are, and Undo takes
the choice back. History lists it as, for example, "New levels → B10+B11". The Python model export
and the Structure (JSON) export keep it.

- The control is offered on unordered categorical terms only.
- Only groups of two or more levels are listed.
- It is disabled while a change to the same term waits for Refit. Refit or undo that change first.
- It is disabled on a term used by an interaction.
- A collapse or ungroup that would remove the group new levels go to is refused. Choose where new
  levels go first, then make the change.

**A good choice is a group of thin levels.** Pool the term's thin levels into one group and send
new levels there. A new level has no rows of its own, and the pooled group's relativity is
estimated from all the thin levels' rows together. scikit-learn's `OneHotEncoder` follows the same
rule: with `handle_unknown="infrequent_if_exist"`, an unknown category maps to the infrequent
category, which pools the categories rarer than `min_frequency`, if it exists
([scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)).
In the editor, select the thin levels, choose **Collapse** and **Refit**, then choose the new group
under **New levels →**. In Python you can name the group yourself, such as "Other"; see
[Unseen levels at predict time](../how-to/specify-features.md#unseen-levels-at-predict-time).

A `RandomEffect` term needs no choice: it predicts a level it never saw at the middle level (zero
random effect), with intervals widened for the estimated spread between levels. On a log link, that
middle level sits below the average new level; see
[A level the book never had](../how-to/how-sure-is-a-quote.md#a-level-the-book-never-had).
Moving one of its levels changes predictions for that level alone — leaving other fitted levels and
unseen levels unchanged — in both SuperGLM and SuperLSS.

## Shape a Range

A shape pins part of a spline term to a simple polynomial while the rest of the term stays the
fitted smooth. It works on numeric spline terms and on ordered terms with a spline basis, of a
SuperGLM or of any parameter of a SuperLSS.

1. In Select mode, select points, or bands on an ordered term. The range runs from the first
   selected point to the last, so a Shift-click span or points picked with Ctrl-click both work.
2. Choose one of the four shape icons in the selection palette: **Flat**, **Line**, **Quadratic**
   or **Cubic**. The toggle beside them sets how the curve meets the range at each edge:
   **Tangent** (the default) leaves the shape along its slope, **Corner** lets the slope change
   there. The choice is remembered.

The shape waits for Refit, drawn as a dashed box tagged with its shape and "waiting for refit".
After the refit the range is drawn as a light band labelled with its shape; hover over it to see
the shape and its edges.

- On a numeric term the range runs from the first to the last selected point, widened to a round
  value at three significant figures of the fitted range, and never past its ends.
- When no plotted point lies between the selection and a shaped range beside it, the new range
  starts or ends exactly on that range's edge, so the two meet.
- On an ordered term the range covers whole bands and is drawn from the first band to the last.
  Two ranges can share an edge band.
- The curve stays continuous at each edge of the range. With Tangent it also keeps its slope
  there; with Corner the slope may change.
- Flat fits a level to the range. To hold the curve at its value at a range's edge instead of
  fitting a level, use **Level from left** or **Level from right**. That is an edit, not a refit.
- To fit one polynomial over the whole axis, choose Select all and then a shape.
- A term can hold several ranges, each added as its own change.
- A new range paints over the ranges it overlaps. A range it covers goes. A range it overlaps at
  one end keeps the part outside the new range, and a range it falls inside is split in two around
  it. Each part keeps its shape and join and meets the new range at its edge.
- Choosing a new shape on exactly the same range replaces the old shape.
- The History names what a change does to the ranges it paints over, such as
  "Flat 85 – 110 (trims Line 97 – 150 to 110 – 150)". Until Refit, each part a waiting change
  leaves is drawn as a dashed box too, and the range in force keeps its band.
- Each part kept of a cut range needs as many values as any range of its shape. If one would hold
  too few, SuperGLM refuses the new range and names the range it would cut. Cover all of that
  range, or leave more of it outside the new one.
- A Line needs at least two distinct values in the range, a Quadratic three and a Cubic four. On
  an ordered term each band is one value, and so is a collapsed group inside the range. When the
  selection holds too few, the icon is disabled and says so on hover.
- A binned fit (`discrete=True`) sees only one value for each occupied bin, so those are the
  values it counts. Values that share a bin count once, so four distinct values may not be enough
  for a Cubic. The count the palette shows is on the fitted bins, but a refit bins again on the
  new range's own knots, so it can carry a shape the palette greys out, or refuse one it allows.
- The curve outside the ranges needs values too. If a range would leave too few between it and
  the end of the axis, or the next shaped range, SuperGLM refuses it and says so. Widen the range
  to reach the end or that range.
- A range cannot start or end inside a collapsed group. Ungroup the bands at its ends first.
- A range cannot take in a special level of an ordered term.
- A band at the edge of a shaped range cannot be collapsed into a group.
- A P-spline or natural spline term is refitted as a B-spline with the same knots and a derivative
  penalty, so the penalty can leave the shaped range alone. A natural spline's curve is then no
  longer held straight at the ends.

The icons are hidden on an unordered categorical term. On any other term that cannot take a shape
they are disabled, with the reason on hover:

- The term is not a spline, such as a linear term or an ordered term without a spline basis.
- The term is a cardinal cubic regression spline.
- The term has a shape constraint, such as increasing or convex. Its rules are named in the term
  bar, such as **rule increasing**; hover over it to see whether edits keep to them. Edits of a
  SuperLSS term keep to its rules; see
  [Editing a constrained SuperLSS term](../how-to/constrain-a-smooth.md#editing-a-constrained-superlss-term).
- The term uses `select=True`.
- The term is used by an interaction.

The summary, the Python `summary()` and the workbook note that shaped ranges were chosen in the
editor from this data. Tests are conditional on them, so judge them on validation deviance.

## Compare a Fitted Rule

Pick a solid rule bracket and choose **Compare without rule**. The editor refits
the model twice in private on the same data: once as it is, and once without the
picked rule. Every other rule and setting stays. Neither fit replaces your model
or adds an undo step. Refit waiting changes and undo hand edits first.

**Change** is the model without the rule less the model with it. A training
deviance change of −12 means the fit is 12 better on the training rows without
the rule. Read the validation deviance too when you gave validation data. For
SuperLSS the score is −2 log likelihood. The degrees of freedom are the whole
model's.

The second table says how far the predicted means move on the same rows. The
largest move and the largest % move can be on different rows. The last column
sums the sample weights of the rows whose mean moves by more than 1%, or counts
the rows when there are no weights. On a distributional model a rule on the
scale can change the likelihood while the means barely move.

## Anchor a Point

Select one point of a continuous spline and choose **Point anchor** in the Rules
row. It waits for **Refit** as a rule that holds the curve there at a relativity
of 1. Pick its diamond to change **At** and **Relativity**, or choose **Take off**.
At 8 and Relativity 1.1 are `sg.Constraint.fit.anchor(at=8, value=1.1)` in Python.
An anchor joins the term's other rules and further anchors.

The relativity is measured from the curve's average over the training rows on the
log scale, as a cap's bounds are. The intercept and the other terms still move the
predicted rate. Where the chart draws the curve on another average, the diamond
sits on the x axis and its popover says so.

The point has to be inside the training range, and the term a B-spline, P-spline or
cubic regression spline on a log or shifted-log link. A jump, a kink, a shaped range
or **With interactions** on the term rules an anchor out. A hand edit can move a
SuperGLM curve off its anchor, and the next **Refit** puts it back. A SuperLSS keeps
hand edits on it. See [point anchors](../how-to/constrain-a-smooth.md#point-anchors).

## Move the Knots

The knots of a spline are the points where its pieces join. The **Knots** tool moves them, adds
them and removes them. It works on a numeric spline term, and on an ordered term with a spline
basis.

Choose **Knots** in the mode switch at the left of the chart's toolbar, or press K. The knots show as diamonds on the x-axis.

- **Move:** drag a knot along the axis. A tag above it shows where it is. Knots may pass each
  other; a knot dropped too close to another moves to the nearest free spot.
- **Add:** click the axis where the dashed diamond shows.
- **Remove:** drag a knot below the axis, onto **Drop here to remove the knot**. A spline keeps at
  least one knot (at least two beside the join on a closed curve with `period=`).
- **Keyboard:** click a knot to select it. The arrow keys nudge it along the axis, ten steps at a
  time with Shift. Delete removes it, and Escape clears the selection.

In the Knots tool, the chart's toolbar shows the rest:

- **Count** (− n +): the number of knots. On a cubic regression spline placed by Quantiles of rows,
  the axis can show one or two fewer diamonds when many rows share the lowest or highest value,
  because the curve already has a knot at each end. Hover a greyed-out button to see why it is off.
- **Placed by:** the rule that places them. Choose Even spacing, Quantiles of values, Quantiles of
  rows, or Tempered quantiles with an alpha from 0 to 1. Knots placed by hand show as Hand.
- **Reset knots:** returns the knots to the ones declared in code.
- **Kind:** the kind of spline. Choose P-spline, B-spline, Cubic regression or Natural. The knots
  stay where they are. A spline declared in code as a cardinal cubic regression spline
  (`kind="cr_cardinal"`) shows as Cardinal cubic regression, which cannot be chosen. A closed
  spline (`period=`) offers Cubic regression only.
- **Shrink:** a second penalty, on the term's straight-line part. With it on, the fit can shrink the
  term towards a straight line and, where the data do not support it, out of the model. In code
  this is `select=True`. Hover a greyed-out Shrink to see why it is off (it is always off for a
  closed curve, whose smoothing penalty already shrinks every direction).

Changing the count or the rule places every knot again by that rule. This drops any knot you moved
by hand. Undo brings them back.

A P-spline penalises the differences between neighbouring coefficients. A B-spline penalises the
curve's bending itself. A cubic regression spline and a natural spline are cubic, and are held
straight at each end of the data. A P-spline or B-spline takes the degree declared in code.

Outside the tool, the knots show as small ticks under the axis. While a knot change waits, the
knots it places are amber. The knots it moves or removes stay as dashed grey outlines until Refit,
and a removed one is crossed out.

A knot, Kind or Shrink change waits for Refit, like the other structural changes. While a Kind or
Shrink change waits, that control is amber, and History names the change, for example
`kind cr in BonusMalus` or `shrinkage on in BonusMalus`. With **Refit after every
structural change** on in Settings, it refits at once. Undo, Redo and **Revert to original model**
cover it. The refit drops hand edits on the term, as it does for every structural change. A
monotone or convex term keeps its constraint, and the refit chooses the smoothing again. **Run CV**
compares the edited knots with the original model.

Knot changes have these limits:

- **Count:** an ordered term takes at most one knot fewer than the levels on its curve.
- **Interactions:** a term used by an interaction keeps its knots, kind and shrinkage.
- **Evenly spaced only:** a natural spline (`kind="ns"`), and a P-spline whose penalty order `m` is
  above its degree, take only evenly spaced knots. The tool shows their knots but does not move,
  add or remove them by hand, and **Placed by** offers Even spacing only. Hovering the axis says
  why. Their count can still change, and **Reset knots** still works.
- **Waiting level changes:** while a waiting change alters an ordered term's levels, refit before
  you change its knots, kind or shrinkage.

Kind and Shrink have these limits too:

- **Shaped ranges:** a term with shaped ranges takes a B-spline or a cubic regression spline only.
- **Shaped ranges and Shrink:** a term with shaped ranges cannot shrink.
- **Natural splines and constraints:** a natural spline takes no shape constraint.
- **Natural splines and Shrink:** a natural spline cannot shrink.
- **Natural splines and knots:** a natural spline takes evenly spaced knots only. Choose Even
  spacing under **Placed by** before you choose Natural.
- **Penalty order:** a B-spline or a cubic regression spline needs a penalty order `m` no higher
  than its degree.
- **Penalty order and Shrink:** a P-spline or B-spline shrinks only with a penalty order `m` of 2
  or less.
- **Constraints and Shrink:** a term whose shape constraint the fit enforces (`Constraint.fit`)
  cannot shrink. A constraint applied after the fit (`Constraint.postfit`) can.

## Rating-Table Preview

The **Chart / Table** switch above the chart shows the current term's block of the Excel rating
table in place of its curve. It is built by the same code as **Export > Excel rating workbook**, on
the same data, so it shows what the workbook will hold: the same rows, number formats and note.

- It follows every edit and every Refit.
- Like the curve, it shows the last refit: changes waiting for Refit are not in it.
- It needs the training data: `train_data`, or fit data the model kept. Without it the table says
  so.
- Interaction terms are not shown.
- When the export refuses the model, the table shows the reason instead.
- On any `SuperGLM` link other than a plain log link, the note above the preview states the
  combining rule from cell `A4` of the workbook.
- In a `SuperLSS` session the table is the block for the term's own parameter, and the note
  above it states the full rule for that parameter's link (for example Mean, CV, σ above its
  floor for a log-normal, overdispersion 1/θ on a log link, odds ratios on a logit link, or
  additive amounts on an identity or bounded link). Any omitted parameter shows its omission
  reason while the remaining parameters keep their tables.

## Undo, Redo and Revert

**Undo** and **Redo**, in the application bar, walk one history: every manual edit, every waiting
change and every applied step (Refit, revert and a **New levels →** choice) in the order you made
them, whichever term is on screen. Each popover names what it would undo or redo, for example
*Undo: Line 30–45 in age* or *Undo: shift age*. They act on confirmed Python history, not on an
uncommitted pointer preview.

- Undo takes back a waiting change without refitting, and Redo puts it back.
- Undo after a Refit brings its changes back as waiting. Redo applies the Refit again without
  fitting.
- Undoing a step puts back the model, the curves, the manual edits, the level order and the
  selection from before it. Redo puts the step back. Neither refits.
- A new edit or change clears whatever was waiting to be redone.
- A distribution re-profile starts the history afresh; Undo does not reach past it.
- A re-profile waits until nothing waits for Refit. Refit or undo the waiting changes first.

**Revert to original model**, next to Undo and Redo, goes back to the model the editor was opened
with. It also undoes a distribution re-profile and clears the waiting changes. It is one more step,
so Undo brings back everything it cleared.

## Refresh from Python

If you change the session in the notebook, for example collapse levels from Python, the browser
does not see it straight away. Choose **Refresh from Python** in the application bar to re-read the
session and redraw. Nothing refits.

## Recovery

If an edit request fails, the browser restores the last confirmed Python state and shows a
persistent message. Choose Retry to repeat that action after recovery or Dismiss to keep the
restored state. A failed metric, summary, or report refresh does not undo a valid model edit; only
that evidence panel becomes Stale and offers Retry.

## Evidence Freshness

The metric strip, summary, and reports distinguish these states:

- **Current** describes the displayed model revision.
- **Updating** retains the last confirmed values while Python computes the new revision.
- **Stale** retains those values after a failed refresh and must not be read as current evidence.
- **Error** means that panel has no confirmed value to retain.

Late responses for an older model revision or request sequence are ignored. Validation and test rows
remain in Python; the browser receives aggregate metrics rather than a copy of the evaluation data.

## Inspector and Help

The inspector beside the chart has four tabs: Summary, History, Settings and Help. On a narrow
screen they share a dismissible drawer. Escape closes a popover or drawer and returns focus to its
launcher.

### Summary

Summary shows the current model: its family, link and method, four tiles for deviance, AIC, BIC
and total EDF, and a section for each term. When AIC counts more than Total EDF, hovering or
focusing **Total EDF** shows what AIC counts, and the note above the terms lists the parts: the
fit, what choosing the smoothing cost, and 1 for each family parameter the fit estimated.

**Smoothing** shows the current term's EDF and its fitted λ, the strength of its smoothing penalty.
Type another λ and press Enter, and the change waits for **Refit** like any structural change. On a
model whose smoothing was estimated, **Mode** says whether the next Refit holds the λ (**Fixed**) or
estimates it again (**Auto**). A term with several penalties lists each one under **Penalty
components**. A λ of 0 takes that penalty off and leaves the term's own basis, which is not the same
as **Free levels**: there each level has its own estimate. Typing a λ keeps the smoothing cost of
the estimate it replaced, so AIC moves with the fit rather than because a value was typed.

- The search box at the top keeps the terms and levels whose names contain the text, ignoring
  case, highlights the matches and counts what it found. Escape clears it.
- The full summary below the table is not searched.
- **All**, **Edited** and **Waiting** show every term, the terms with hand edits, or the terms with
  changes waiting for Refit.
- Summary follows the chart: the chart's term opens and scrolls into view, and the others fold to
  one line with their kind, EDF and any waiting changes. Open any of them until the chart shows
  another term. A search opens every term it finds.
- A spline's folded line also shows the p-value of its whole-term test. A categorical term has no
  whole-term test, so its line shows none.

### History and notes

History lists the session newest first, in three parts: **Waiting for refit**, **Applied** and
**Undone**. Each entry has a short id, the time it was made and a message written for it, such as
"collapse B10 + B11 in VehBrand" or "Refit · 2 changes".

- **Undo takes this** marks the entry that Undo takes next.
- The muted entries under **Undone** are what Redo would put back, top one first.
- The pencil on an entry adds a note saying why. Enter, or leaving the field, saves it; Escape
  keeps the old one.
- A note stays with its entry through Undo and Redo.
- Notes are saved with the exported Python model; see [Export](#export).
- A distribution re-profile starts the list afresh, as it does for Undo.

### Settings

Settings, behind the gear icon, holds preferences kept in this browser:

- **Refit after every structural change**, off by default: each change refits at once instead of
  waiting for Refit.
- **Keep the reference level when collapsing**, on by default; see
  [Group and Ungroup Categorical Levels](#group-and-ungroup-categorical-levels).
- **Follow the browser's light or dark setting**, on until you flip the theme switch.
- **Groups shown as** Expanded or Collapsed when a term opens.
- **Build animation**: how long Build takes.
- **Request timings**: how long the last refit and each panel took.

Where the browser blocks storage, as some private windows do, the choices last until the page
closes.

### Help

Help lists the modes, gestures, operations and shortcuts, in the words the icons' hover text uses.

## Theme

The **DAY / NIGHT** switch in the application bar sets the light or dark theme. Until you flip it,
the editor follows the browser's light or dark setting, which inside a notebook is not always the
notebook's own theme.

- A flipped switch keeps its theme through a reload of the page.
- **Follow the browser's light or dark setting**, in Settings, hands the theme back to the browser.
- When the operating system is set to reduce motion, the switch changes without its animation.

## Export

Choose **Export** in the application bar, then one of these formats:

- **Python model** downloads a fitted `.joblib` artifact or writes it to a kernel path. SuperGLM
  loads the serialized artifact back before releasing it and, when evaluation rows are available,
  compares predictions on a bounded sample.
- **Excel rating workbook** writes deployment-oriented rating tables. This export needs
  `train_data` or fit data retained by the model. Its Model Summary sheet contains typed
  `ModelOverview` and `TermInference` tables, so numbers remain numeric Excel cells rather than one
  large formatted text block. For a SuperLSS model it holds one sheet per parameter that has a
  table, then a summary; if no parameter has one, the export says why.
- **Final fit model** is the latest Final fit on all rows, from Cross-validation, under Assess. It
  is offered while the model has not changed since that fit.
- **Structure (JSON)** writes each term's groupings, reference, shaped ranges and where new levels
  go, without coefficients or hand edits. See [Structure Files](#structure-files).
- **Python code (.py)** writes or copies Python code that refits the model, without hand edits.
- **Model report (.html)** saves the same offline HTML file as `model.report(...).save()`, for the
  model as it stands with your hand edits: how far the model misses, worst first, over all rows and
  group by group. Click **Save a model report** beside **Open in new window** on the overview,
  under Assess, to open Export with it chosen.
  - It checks the validation rows if the session has them, otherwise the training rows, otherwise
    the test rows, and says whether the fit used them.
  - Once you change the model, it also compares it with the model as opened. Before that, there is
    no comparison. Terms edited by hand are listed under Held by choice.
  - **Rows that belong together** lets you choose a column whose rows can miss together (such as a
    date), choose **None** if rows are unrelated, or leave it as **Not stated**. Until you choose,
    the report says its ranges may be too narrow. Your choice stays until the page is reloaded.
  - It is not offered for a splice, or when there are no rows to check (including an empty
    validation table); the card is then greyed out and says why.
  - Limits cannot be set in the dialog, and a large table can take ten seconds or more.
    [Report on a model](../how-to/report-on-a-model.md) explains how to read the file and how to
    set limits in Python.

The Python model, the workbook and the model report include your hand edits. Every export except
Final fit model is built from the last Refit:

- Changes still waiting for Refit are not included, and the dialog says how many.
- Display-only zoom, mode, grouping view, and truncated tick text are not written into the model.
- The Python model carries the history, notes included, as `model._editor_history`: one record per
  entry, with its id, time, operation, term, message, note and status.

## Structure Files

A structure file records the structural decisions made on a model, without its coefficients, so
they can be built into another model and fitted on new data, such as next year's. For each term it
holds:

- the groupings of its levels;
- the reference level;
- the shaped ranges, with their degree and join;
- where new levels go;
- which levels of an ordered term are special;
- the knots chosen with the **Knots** tool, where there are any;
- the kind of spline and its shrinkage, where chosen with **Kind** and **Shrink**;
- a term's rules, jumps and kinks, where the editor changed them, with a place the fit finds
  recorded as one to find again on the new data.

Knots are recorded only where the editor chose them. Knots declared in code are not recorded. A
spline with editor knots has a `knots` entry. Knots moved by hand are recorded with
`"strategy": "explicit"` and their positions; knots placed by a rule are recorded with the rule and
their count, and applying the file places them by that rule on the data. On an ordered term the
positions are on the axis its spline is fitted over.

A λ set under **Smoothing** is not recorded: the next model's fit chooses its own.

```json
"DrivAge": {
  "kind": "spline",
  "knots": {
    "knot_alpha": 0.2,
    "n_knots": 6,
    "positions": [21.0, 26.5, 33.0, 41.0, 52.5, 68.0],
    "strategy": "explicit"
  },
  "ranges": []
}
```

A kind or shrinkage chosen in the editor is recorded in a `basis` entry, with the kind and whether
the term shrinks. A spline whose kind and shrinkage come from code has no `basis` entry.

```json
"DrivAge": {
  "basis": {"kind": "cr", "select": true},
  "kind": "spline",
  "ranges": []
}
```

Choose **Export > Structure (JSON)**, or call `session.export_structure("structure.json")` from
Python. The file is JSON with sorted keys, so two versions compare cleanly in a diff.

Build it into a model and fit:

```python
from superglm import read_structure

structure = read_structure("structure.json")
next_model = structure.apply(model, X=X_next)
next_model.fit(X_next, y_next, sample_weight=w_next)
```

`apply` returns an unfitted copy of `model` with those decisions in its features. The model you
pass is left unchanged, and features the file does not name are copied as they are. The copy's
penalties and family are the ones `model` was declared with, even when `model` is fitted: a
`selection_penalty="auto"` is calibrated again on the new data, a
`NegativeBinomial(theta="auto")` estimates its theta again, and smoothing that `fit_reml`
estimated is not carried over, so fit the copy with `fit_reml` to estimate it again.

- Pass `X=`, the data you will fit on. A level of a grouped term that the file does not list then
  goes where the file sends new levels, with one warning per term.
- Without `X=`, a level of a grouped term that the file does not list is refused when the model is
  fitted.
- With `X=`, a spline whose boundary comes from the data is widened to hold a shaped range that
  reaches past the new data's values, with one warning.
- A range the spline cannot take on the new data is refused, naming the feature and the range: by
  `apply` when you pass `X=`, otherwise by the fit.
- A P-spline or natural spline with a shaped range is rebuilt as a B-spline, as in the editor.
- A spline whose file has a `knots` entry is rebuilt with those knots. A file without one keeps the
  declared knots.
- A file with a `knots` entry needs superglm 0.40 or later. Older releases refuse it.
- A spline whose file has a `basis` entry is rebuilt as that kind, with or without shrinkage,
  before its knots and ranges. It keeps its other declared settings.
- A `basis` the declared spline cannot take, such as a natural spline on a term with a shape
  constraint, is refused, naming the feature.
- A file with a `basis` entry needs superglm 0.40 or later. Older releases refuse it.
- A file with a `rules` entry needs superglm 0.46 or later. Older releases refuse it.
- A feature the model does not have is refused, by name.
- A feature that is another kind of term in the model is refused, by name.
- A level the file makes special is taken off the model's curve.
- A level the model's code declares special cannot be put on the curve by a file. It is refused, by
  name.
- A file that names no special levels keeps only those the model's code declares.
- A level a Piecewise term with breaks stated by position would lose is refused, by name: state the
  breaks by band name.

Each refusal from `apply` is a `superglm.StructureError` whose message names the feature.

## Assess

The top bar has three tabs: **Editor**, **Assess** and **Explain**.
**Assess** holds every report and check on the model you are editing, with a list on the left:

- **Overview** opens first every time you select **Assess**. It shows one card per report and, for a
  SuperLSS model, one card per check, grouped as the list groups them. Click a card, or a name in
  the list, to open it large.
- Under **Reports**, the list holds four reports:
  - **Validation** scores the current model on each split beside the original (the model the editor
    was opened with), with `±` paired standard errors on held-out splits once the model differs from
    the original.
  - **Cross-validation** shows fold scores and term curves from a `cross_validate` result, and
    starts Run CV and Final fit.
  - **Final fit** shows the model refitted on train and validation rows with your hand edits put
    back.
  - **Smoothing search** (formerly Diagnose) reports whether each fit's smoothing search converged
    and what to try if not, without refitting.
- For a SuperLSS model, four groups of checks follow **Reports**:
  - **Distribution**: **Q-Q plot** and **PIT histogram** (on by default).
  - **Calibration**: **Actual over expected**, **Mean reliability** (on by default for every family
    with a predicted Mean), **Quantile calibration** (on by default), and **Exceedance reliability**
    and **Calibration by threshold** (added from **+**).
  - **Residuals**: **Residuals by input** (on by default), plus **Residual map** and **Worm plot**
    (added from **+**).
  - **Compare**: **Edit against fit** (added from **+**, at most once).
  SuperGLM models show **Reports** only (including the Validation `±` where supported); their check
  groups are not yet shown.

Below the overview's cards, the **+** (**Add a graph**) card opens the graph choice panel to add
optional graphs (**Exceedance reliability**, **Calibration by threshold**, **Edit against fit**,
**Residual map**, **Worm plot**) or bring back any default graph you removed. Removing a graph removes its card and list entry;
**Restore the default graphs** puts hidden defaults back. The choice is kept in this browser.

Overview cards show these states:

- While a report or check loads: "Loading report..." or "Loading check...".
- When a first request fails: "Report unavailable.", or for a check, why: "This check could not be
  loaded: the editor's server did not answer. Retry to load it again." when the server has gone.
- When a card keeps a number from an earlier result: "Earlier result", with "Update failed. …" when
  an update failed.
- For **Calibration by threshold**, which is computed only when you open it: "Not read yet · open it
  to compute" until you do.
- Without `cv=`: "No cross-validation result supplied".
- Before Final fit has run: "Not run", with Python's own note.

Switching back to a report or check already loaded for the current model is instant. The page keeps
each one and asks Python again only after a change. The two threshold views (**Calibration by
threshold** and **Edit against fit**'s **By threshold** mode) are the exception: each reads every row
at many thresholds, so it is computed only when you open it and is not computed again after an edit
until you press **Update**.

The square-arrow icon (**Open in new window**) on the overview and on each report or check opens the
current view in a second browser window for another monitor. That window shows **Assess** only and
only watches:

- it has no editing controls, and **Run CV**, **Final fit** and **Cancel** are not offered there;
- controls that change the set of graphs — adding or removing graphs, **Exceedance reliability**'s
  threshold box and **Edit against fit**'s **Split the gap by** — are disabled there with the
  popover "Change it in the main window.";
- controls that only change what is drawn (**Compare with the original**, **Highlight outside the band**,
  **Edit against fit**'s **Mode** and **Quantile** level, and **Calibration by threshold**'s
  reading) work in both windows, and so does **Update**;
- it follows every change made in the main window;
- it is not offered inside a notebook cell, because a second window cannot reach the notebook.

Below 1086 pixels wide, the list shows its icons only; hover over or focus an entry for its name.
Arrow keys, Home and End step through the list, and Enter opens an entry.

### Distribution, Calibration and Residuals checks

The default checks inspect a SuperLSS model's predicted distribution on one split:

- **Q-Q plot** plots sorted quantile residuals against their expected normal quantiles.
- **PIT histogram** places each observed value at its predicted cumulative probability across 20
  bars; a well-fitting model gives flat bars.
- **Actual over expected** compares observed totals with predicted totals across bands of the
  predicted Mean and groups of each input. Each group's interval comes from the predicted
  distribution's variance, and a group whose interval leaves out 1 is listed under the plot. A group
  of few rows can land far above 1 by chance, so its interval reaches further down than up.
- **Mean reliability** plots the average observed outcome against the predicted Mean as a rising
  staircase; see [Mean reliability](#mean-reliability) below.
- **Quantile calibration** plots the share of rows above each of 11 predicted quantiles against the
  nominal exceedance share.
- **Residuals by input** plots the mean, SD and skewness of the quantile residuals across bins of
  the predicted Mean and of each input. From **+**, **Residual map** checks the mean residual over
  a grid of two inputs and **Worm plot** draws one detrended Q-Q plot per group of an input.

Each check (other than **Edit against fit**) has an overview card with a small plot, a count of
what left its band (for example, "0 of 100 points outside the band", or bins, groups, quantiles or
steps), and one summary figure under it. When anything lies outside its band, an orange dot marks
both the card and its row in the Assess list. Checks run in the background on their own lane, so
the Editor tab's scores never wait behind them.

Click a card or list entry to open a check large:

- **Hover readout:** move the pointer over the plot to read out the nearest point, bar, group, step
  or cut-off. With the plot focused, the arrow keys step between marks, Home and End jump to the
  ends, and Escape hides the readout.
- **Compare with the original:** draws the original in grey beside the current model in blue, on
  every check that supports it, without sending a new request. It is available once the model
  differs from the original (hidden on **Edit against fit**, which always draws both).
- **Highlight outside the band:** off by default; colours the points, bars, groups or steps outside
  their band in orange. The counts on the overview cards do not change with it (hidden on **Edit
  against fit**, which is never orange).
- **Reading guide:** opens a side panel beside the plot (never opened by itself) showing **The
  band**, **Shapes** with sketches and what to try, **The numbers** (plus **Readings** on **Edit
  against fit**), **Notes**, and **Sources**.
- **Help icon:** beside the check's title, explains what the plot draws, how to read its band and,
  where supported, how to zoom it.

### Mean reliability

**Mean reliability** sits under **Calibration** and is on by default for every SuperLSS family with
a predicted Mean. It answers whether rows come in at their predicted Mean at every level of
prediction: the rows are sorted by predicted Mean and grouped into steps that only rise
(pool-adjacent-violators, weighted by each row's weight), plotting the average observed outcome
against the predicted Mean. On the dashed diagonal, predictions come true.

- **Card and flag:** the overview card counts how many steps lie outside the band ("… steps outside
  the band"), with `R*`, whether `MCB` sits above or below its luck line, and for count families
  the **Pearson dispersion**. Only steps outside the band trigger the orange dot (and orange steps
  when **Highlight outside the band** is on); `MCB` above its luck line is a note, never a flag.
- **Reading the band:** the 95% band is where a model whose distribution is right keeps the whole
  staircase at once, about 19 times in 20. On validation rows it comes from 99 replicates drawn from
  the fit's posterior at fixed smoothing with outcomes redrawn on an independent stream; for an
  edited model, each replicate shifts the fit's draw by the edit's change on the link scale so the
  fit and the edit share random numbers. On training rows it redraws from the model's own law at
  its parameters, so a validation split is the sharper test. Outside is evidence of a miss; inside
  is no evidence either way; with many rows the band is narrow, so judge how far, not only whether.
- **Plot and hover:** when every prediction is positive and every step height is non-negative, both
  axes are logarithmic; the large view adds a weight strip below the plot. Any step with no events
  sits in a zero strip below a broken axis: hover it for its weight and expected count (below about
  3 expected events, no events is luck). Hovering any step reads its predicted range, actual value,
  row count and band. Staircases with more than 2,000 steps display a sentence instead of a plot.
- **The numbers:** under the chart, the view lists the score and its unit (`per row` or `per unit
  of weight`), `MCB` (miscalibration) with its luck line and $p$-value, `DSC` (discrimination),
  `UNC` (uncertainty), `R*` (`(DSC − MCB) ÷ UNC`), and for count families the **Pearson dispersion**
  against the model's own law, near 1 when the counts vary as it says (because the band is redrawn
  from that law, counts that vary more widely than it allows can push a calibrated staircase
  outside). The score splits as $\text{MCB} - \text{DSC} +
  \text{UNC}$: recalibrating removes miscalibration, a rescale removes its level, and only better
  inputs raise discrimination. Calibrated is not the same as good: read **Edit against fit** and
  `DSC` alongside it. See also [Read a reliability diagram](../how-to/read-reliability-diagram.md).

### Exceedance reliability

**Exceedance reliability** sits under **Calibration** and is added from **+**. It answers whether
predicted chances of a value being at least a threshold $t$ come true at every level of predicted
chance. It draws the same rising staircase as **Mean reliability** for the event "at least $t$",
on linear percentage axes with no zero strip, scored under the Brier score ($\text{Brier score} =
\text{MCB} - \text{DSC} + \text{UNC}$).

- **Adding and changing the threshold:** in **+**, pick **Exceedance reliability**, type a
  threshold or choose one of three suggestions (for amounts, the split response's 50%, 90% and 99%
  weighted quantiles rounded to two significant figures, shown once **Mean reliability** has
  loaded; for counts, 1, 2 and 3), and click **Add**. Each threshold is its own graph, labelled
  with its value (for example, **Exceedance reliability · at least 25,000**). In the large view,
  **Threshold at least** retargets the graph in place (Enter or leaving the box requests the new
  threshold; Escape restores the current one) and keeps an open **Reading guide** open.
- **Card, band and numbers:** the card counts steps outside the 95% whole-staircase band and notes
  `MCB` against its luck line on one scale; under the chart the large view lists Brier score,
  `MCB`, luck line, $p$, `DSC`, `UNC` and `R*`. The band follows the same 99-replicate
  whole-staircase rule as **Mean reliability** (about 19 times in 20). A threshold no row reaches,
  or every row reaches, still draws its staircase, at 0% or 100%, with a note saying so: the band
  says whether the model's chances allow it. One threshold checks one event; **Quantile calibration** checks the whole distribution. Added graphs are drawn whole (no
  zoom). See also [Read an exceedance reliability diagram](../how-to/read-exceedance-reliability.md).

### Calibration by threshold

**Calibration by threshold** sits under **Calibration** and is added from **+** (at most once). It
reads the model's whole predicted distribution, not just its Mean. Each threshold asks one question
of every row: is the value at most this threshold? At each threshold the view measures how far the
model's chance of that event is from what the rows show, its miscalibration (`MCB`), and draws it
against a dashed **luck line**: the most miscalibration a model whose distribution is right reaches
by chance, for the whole curve at once, about 19 times in 20.

- **Computed when you open it:** the view reads every row at 200 thresholds (or at each count, for
  counts), with 39 redraws behind the luck line, which takes several seconds on a large split. So
  Assess does not compute it when it opens. Its card reads "Not read yet · open it to compute" until
  you open the view; a moving bar and "Reading every row at 200 thresholds, …" show while it
  computes, with how long the last read took. After an edit the view keeps its earlier result,
  marked "From before your last edit", and computes nothing until you press **Update**. It reads the
  current model.
- **Card and flag:** the card says where `MCB` is above the luck line and what share of the rows
  has values in that range, for example "Above the luck line in 2 stretches from 3.8 to 23,516, a
  range holding 99% of rows", or "Not above the luck line at any threshold". The range runs from
  the lowest to the highest threshold above the line, gaps between stretches included. The note
  under it gives `MCB` on the thresholds against its luck total, with $p$. Any threshold above the
  luck line puts the orange dot on the card; the luck total is a note, never a flag.
- **Two readings,** chosen in the view's header:
  - **Against the luck line** (the view opens here) draws `MCB` divided by the luck line on a log
    axis, so the luck line is flat at 1. Every threshold is judged on its own chance, and a miss
    among small values shows as clearly as one among large. A curve at 8 is eight times what luck
    reaches there.
  - **Where the score is lost** draws threshold × `MCB` beside the luck line. The area under it is
    the score's `MCB`, so the curve is high where the total comes from. Small values carry little
    of the score, so a miss among them looks small here even when it is far above luck.
- **Reading it:** above the luck line is evidence of a miss at those values; below is no evidence
  either way. With many rows the line is low, so judge how far, not only whether. The **Reading
  guide** shows six shapes (below the line everywhere, above at high values, above at low values,
  above across the range, a narrow spike at one value, and one count's bar above its tick) with what
  to try for each. `MCB`
  has no direction: **Exceedance reliability** at that value shows which way the chances are off.
- **Axes:** amounts are drawn on a log axis of the value; where some values are 0, the axis is a
  log of $s$ + value from 0, with $s$ the first positive threshold. Counts are bars at 0, 1, 2, …
  events, or a line on a log axis of 1 + count when they are read at 200 thresholds (under weights
  other than 1, or past 2,048 counts). Hover reads out each threshold with its multiple of the luck
  line. **Highlight above the luck line** colours the thresholds above it.
- **The numbers:** under the chart, `MCB`, `DSC` (discrimination) and `UNC` (uncertainty) with
  $\text{CRPS on the thresholds} = \text{MCB} - \text{DSC} + \text{UNC}$, the CRPS from the row
  scores beside it, and the `MCB` the luck line reads against its luck with $p$. A rescale or a
  better spread lowers `MCB`; only better inputs raise `DSC`. Calibrated is not the same as good:
  read **Edit against fit**'s **By threshold** mode beside it. The far tail flattens here, because
  few rows pass the highest thresholds; **Exceedance reliability** at a high threshold reads the
  tail.

On public freMTPL2 severity data (26,444 claims), the threshold at 300 is about 8 times its luck
line, and the largest miss, about 85 times the luck line, sits at the point masses from 1,128 to
1,204, where many claims share one amount. Under **Where the score is lost** the miss at 300 draws
at only 1.4 on a scale of 100. See also [Read CRPS by threshold](../how-to/read-crps-by-threshold.md#in-the-editor).

### Edit against fit

**Edit against fit** sits in the **Compare** group and is added from **+** (at most once; once
held, **+** marks it **Added**). It answers where and by how much these rows prefer the current
model or the original (the model the editor was opened with), cut-off by cut-off, where each cut-off
represents one decision: act on every row predicted above it.

- **A cost on these data, never a verdict:** the overview card reads "These data prefer the original
  by …" or "These data prefer the current model by …" with `±` its paired standard error (or "These
  data score the current model and the original alike", and "Nothing to compare / The current model
  is the original." when both are the same),
  with the score, unit and $t$-statistic under it. Nothing in **Edit against fit** is ever orange
  and it carries no flag dot: rows from the same source share the same bias, so a gap is the edit's
  cost on these rows to record, never an instruction to keep or undo it. Within luck, the edit is
  free on these rows; a real gap where you edited puts a number on your judgement against these
  rows; a real gap where you did not edit is a side effect.
- **Plot and bands:** the top panel draws each model's mean elementary score at every cut-off
  (current model in blue, original in grey). The bottom panel draws original minus current, so above
  zero these rows prefer the current model and below zero they prefer the original. Two bands
  surround the difference: a pale **95% band**
  (simultaneous sup-$t$ band) that holds the difference at every cut-off at once about 19 times in
  20, and a darker inner band that holds each cut-off alone. Where the pale band clears zero, the
  gap there is more than luck; a band that never clears zero is not "no difference" when the score
  line's $t$ is large, because a small gap across every cut-off can still be real. When no
  validation split is supplied and the card reads the training rows, the split line notes: "These
  are the rows the model was fitted on; Validation is the fairer test." Added graphs are drawn whole (no
  zoom).
- **Mode and score line:** the view opens on **Mean**; **Mode** switches to **Quantile** (50%, 75%,
  90% or 95%) without sending a request, because both modes ride in the one response. For count
  families, **Quantile** mode is left out with a one-line note because count quantiles take only
  one or two values. Under the chart in **Mean** mode, the score line gives original minus current `±` SE
  and $t$ under each score for the Mean (squared error, Poisson deviance, Gamma deviance and
  Tweedie deviances, with heavy-tailed or undefined scores greyed and explained on hover or focus);
  in **Quantile** mode it gives the paired quantile score difference at the chosen level.
- **By threshold mode:** the third **Mode** reads each model's whole predicted distribution, for a
  SuperLSS model. The top panel draws each model's Brier score of "value at most this threshold" at
  200 thresholds (bars at each count for counts); added up over every threshold, it is that model's
  CRPS. The bottom panel draws original minus current with the same two bands, so above zero these
  rows prefer the current model's chances of values there. The line under the chart gives the CRPS
  per row from
  the row scores, which side these rows prefer and by how much, `±` its standard error, and $t$; the
  curves' areas only approximate those row scores. **Split the gap by** gives the CRPS gap in each
  group. Like **Calibration by threshold**, this mode is computed when you first choose it, not when
  the view opens, and after an edit it keeps its earlier result until you press **Update**. Where
  the model has no distribution function to read (for example, under weights its family cannot
  take), **By threshold** is left out and one line says why.
- **Split the gap by:** chooses any column of the split's rows (even a column the model does not
  use) to retarget the graph in place (its list entry reads, for example, **Edit against fit · by
  year**) and display a table under the score line with each group's original minus current `±` SE, a 95%
  interval glyph about zero, $t$ and weight, under the score the chart draws (in **Quantile** mode,
  the quantile score at the chosen level). Numeric columns with more than 30 distinct values are
  cut into 5 equal-weight bands; non-numeric columns with more than 30 values are refused with a
  message; missing values form a `(missing)` row. A gap held in one group points at a bias there; a
  gap even across groups is a stable pattern. See also
  [Read a Murphy diagram](../how-to/read-murphy-diagram.md).

### Validation ± and Undone by the refit

Two paired summaries accompany hand edits across both model types:

- **Validation table's `±`:** once the model differs from the original, every held-out split row in
  **Validation** (such as Validation and Test) appends `±` and a paired standard error to each
  supported score's `Δ`, in the table's own scale. The standard error comes from each row's own
  change in that score, so noise shared by the fit and the edit cancels:
  - for a SuperLSS model, `±` appears on **Log score** and **CRPS**;
  - for a SuperGLM, `±` appears on **Deviance** (total, scaled by total weight) when the family's
    variance function has the form $V(\mu) = \mu^p$ (such as Poisson, Gamma, Tweedie and Gaussian;
    families without a matching deviance in `compare`, such as NB2 or Binomial, carry no `±`).
  Hovering or focusing `±` gives the $t$-statistic and row count, and for a SuperGLM total deviance
  also shows the change `±` SE per unit of weight. The **Train** row never shows `±`, and the
  Validation overview card's note repeats the validation split's `Δ` and `±`.
- **Undone by the refit (after Refit offsets):** on a SuperGLM session, clicking **Refit offsets**
  in the inspector's **Summary** tab refits the unedited terms with the edited terms held as an
  offset. Whenever the edit changes predictions on the rows the refit used, the refit summary's
  header gains an **Undone by the refit** tile beside Deviance, AIC, BIC and Total EDF showing the
  share `±` SE as percentages. Hovering or focusing the tile explains its scale: `0%` leaves the
  edit alone and `100%` undoes it, read on the rows the refit used. When the edit moves no
  prediction, the tile is hidden. AIC and BIC still count the terms held in the offset, which
  those data estimated; **Total EDF** does not, though hovering or focusing it shows what AIC
  counts.

### Bands and splits

Every check's band holds for the whole plot at once. On training rows, a flag on a distribution,
calibration or residual check is evidence of a wrong model form. On validation rows, it is evidence
that the predictions miss new rows, either from a wrong form or from estimates too noisy for the
data; a correctly specified model with few coefficients for its rows leaves the band about 5% of
the time. Checks read the validation rows when supplied, otherwise the training rows: on validation
rows, the band is set by simulation from the fit's posterior (99 replicates) to allow for
uncertainty in the fitted parameters, and if the simulation cannot run it falls back to treating
the parameters as exact and the split line says so. On training rows, the band uses the
known-parameter level (or model-law redraws for **Mean reliability** and **Exceedance
reliability**), which is conservative because the fit absorbs part of the noise on its own rows,
making a validation split the sharper test; hand edits reuse the levels of the fit in force (or,
for the reliability staircases, shift the fit's posterior draws by the edit). **Edit against fit**
is different: its bands are simultaneous and pointwise confidence bands about the paired score
difference rather than redraws from a model that fits.

### Zoom and pan

The five zooming default checks (**Q-Q plot**, **PIT histogram**, **Actual over expected**, **Mean
reliability** and **Quantile calibration**) share the click-to-activate wheel rule with the Editor
chart: click a plot (or focus it with the keyboard) and the wheel zooms about the pointer, with a
slight border showing which chart is active; click outside it, or press Escape, and the wheel
scrolls the page. (When a tall **Actual over expected** plot scrolls inside its frame, a plain
wheel scrolls the frame.) Ctrl or Cmd with the wheel, or a pinch, zooms at any time. Shift and drag
zooms to a box, drag pans once zoomed, and a double-click, Home or `0` resets to the whole plot
(`+` and `-` zoom about the middle while the plot has focus). **Residuals by input** and added
graphs (**Exceedance reliability**, **Calibration by threshold**, **Edit against fit**, **Residual
map** and **Worm plot**) are drawn whole.

## Cross-validation

Pass a `cross_validate` result as `cv=` to fill **Cross-validation**, under Assess:

```python
from sklearn.model_selection import KFold
from superglm import cross_validate
from superglm.editor import EditorSession

cv = cross_validate(
    model_template, X_train, y_train, cv=KFold(5, shuffle=True, random_state=7),
    sample_weight=w_train, scoring=("deviance", "gini", "nll"), return_estimators=True,
)
session = EditorSession.from_model(
    model, train_data=(X_train, y_train, w_train),
    validation_data=(X_val, y_val, w_val), cv=cv,
)
session.widget()
```

- **`return_estimators=True`** keeps each fold's model, which the report needs to draw every term's
  relativities by fold. Without it the report shows the fold scores and says how to get the curves.
- **`cv_data=(X, y, sample_weight)`** gives the rows the folds were drawn on. Without it the editor
  uses `train_data` when its row count matches the folds.

The report shows:

- a header naming the folds, the splitter, the rows and where the result came from;
- **Performance across folds**: each score's mean, with one dot per fold;
- **Folds**: each fold's train and test rows, scores, EDF, fit time and whether it converged;
- **Relativities across folds**: every term, least stable first, with a search box. *fold gap* is
  the mean distance of a fold's curve from the fold average, and *min r* the lowest correlation of
  a fold with it.

Each relativity chart draws the levels in the model's order. The fit curve (and the edited curve,
once you edit) is exactly the curve the Editor tab draws for the term, value for value. Each fold's
curve is moved by a constant factor so its weighted mean log matches the fit's, so folds
compare on shape; *fold gap* and *min r* do not depend on that level. Hover over or focus a fold in
the chart's legend to pick it out.

Two buttons run jobs in the background, each with a **Cancel** button while it runs:

- **Run CV on current model** refits the folds the result came from, with your hand edits put
  back as you set them, and it waits while changes are waiting for Refit. Its scores are shown
  beside the supplied ones, and its fold curves replace the supplied curves. A hand-edited term is
  marked **held**: it is the same curve on every fold.
- **Final fit on all rows** uses the train and validation rows and leaves the test rows out, when
  there are any. It puts your hand edits back too. Its result appears under **Final fit**, with
  a line saying whether the refit converged, and Export offers it as **Final fit model**. Both
  summary tables there include a **Df (AIC)** row beside **Total EDF**.

Run CV scores the folds with whichever of deviance, Gini and NLL the supplied result scored, or
with all three when it scored none of them. It fits each fold with the method the result records:
`fit`, unless you passed `fit_mode="fit_reml"` to `cross_validate`. It also passes the
`warm_start` and `fit_kwargs` you gave `cross_validate`. Its scores then differ from the supplied
ones only by your changes. Final fit uses the method the current model was fitted
with. Both jobs estimate what the opened model declares they estimate: a
`selection_penalty="auto"`, smoothing that a `fit_reml` fit estimates, or a negative binomial
`theta="auto"` is chosen again on each fold's rows and on the Final fit's rows, after a Refit too.
A job whose model changed while it ran is not kept; run it again.

Both run in the background, so you can keep working. A pill beside the tabs shows how far a job has
got, and how it ended; click it to open its report. While Run CV runs, each fold's
scores land on the cards and in the fold table as it finishes. When the folds split the rows, as
K-fold does, the **Held out** column shows the piece of the book each fold scored, and **Rounds**
shows how much smoothing search a `fit_reml` fold took, which is usually why one fold is slower.

**Smoothing search** answers whether each fit converged, whether its numbers can be used and what to
try if not, from what the fits recorded, so opening it refits nothing. It opens on the first fit
that did not converge, and one line above the table names every such fit; each name selects it.

- **Fits**: one row per fit, led by its verdict. **All rows** is the model you are editing, fitted
  on every training row; each fold is fitted on its training part. A row's verdict is one of: converged; converged with a looser stop (the numbers
  are usable, the smoothing was not checked to the strictest standard); did not converge, with the
  reason it stopped; or no smoothing search, because you set the smoothing. A fit that did not
  converge carries a cross and the words, not only a colour, and its fitted numbers, standard errors
  and degrees of freedom should not be relied on until it is refitted as the report's **What to try**
  says. A SuperLSS fit also names the smoothing search that made it, for example *Quick smoothing
  updates, then Newton steps to an optimum*. A fold that took at least twice the middle fold's rounds, and
  at least ten, is marked *slow*, here and in the fold table, whose mark opens that fold in this report.
- **Search path**: how much REML score the fit in view gained in each smoothing round, beside the
  other fits. A search that settled ends at the bottom; one that stopped while still gaining ends
  higher, and its last point is crossed.
- **What the fit reports**: a SuperLSS's `diagnose()` findings. Those that bear on the numbers show
  first; those about how the search went are folded under **About the search**. A SuperGLM has none.
- **Smoothing by term**: every fit's effective degrees of freedom (EDF, how flexible a term is) side
  by side. A shaded cell means the fit left the term at the simplest shape its penalty allows, a
  straight line for most splines, or smoothed it away; a dot means the fit records that it reached
  the largest smoothing allowed.
- **Rows that cost the most**: for a fold, the held-out rows its own fit predicted worst; for
  **All rows**, the training rows the fit predicted worst, which it was fitted on, so a fold's
  held-out rows are the fairer test.
- **Where the time went**: a SuperLSS's work profile, folded until opened, without the phases that
  took under five milliseconds.

When every fit had its smoothing set, the report says so once and shows only each term's flexibility.

Folds come from Run CV, or from a supplied result with `return_estimators=True`.

A SuperLSS model works the same way: pass `cross_validate(model, X_train, y_train, cv=folds,
fit_mode="fit_reml", return_estimators=True)` as `cv=`, with no `scoring=` argument. Its folds are
scored by log score, CRPS, Gini and actual over expected; a family with neither a closed-form CRPS
nor a distribution function has no CRPS, and Validation and Final fit leave that column
out. Its `offset` is a dict by parameter, and its fold curves are listed under **Mean** and then
**CV** (**Overdispersion** for a negative binomial, **Dispersion** for a Tweedie), the least stable
first in each. Every curve in this report is drawn as the Editor tab draws it, by its link (see
[Which models open, and what a curve shows](#which-models-open-and-what-a-curve-shows)), and
the two agree: the heading names the parameter and what the curve shows, for example
*Area · CV · relativity of the CV* (*relativity of σ* for a log-normal, *relativity of the
overdispersion* for a negative binomial, *relativity of the dispersion* for a Tweedie), and on
those four families higher always means more variation. The parameters and their labels are in
[What the editor calls each parameter](../how-to/fit-a-distributional-model.md#what-the-editor-calls-each-parameter).
See also
[Check a distributional fit](../how-to/check-a-distributional-fit.md#5-how-do-candidates-compare).

A `Splice` takes the same call and `cv=` argument:
`cross_validate(splice, X_train, y_train, cv=folds, return_estimators=True)`, with no `scoring=`
argument (`fit_reml` is the default). Each fold refits the body, the exceedance model (when
`method="split"`) and the tail on its training rows at the declared threshold, tail family and
method, and scores the whole spliced distribution on its held-out rows. Its fold curves are
grouped by part and then by parameter, in the sidebar's order and colours. **Run CV on current
model** refits the splice in force on the same folds and puts any hand-edited curves back on
every fold rather than refitting them; from Python, `cross_validate` on an edited splice refits
its declared pieces without hand edits. In `cross_validate`, a fold with too few rows above the
threshold fails on its own (its scores read `--` in the fold table while the other folds keep
theirs), and held-out rows with no predicted distribution show the refusal reason on hover.

Run CV is disabled, with the reason on hover, when it cannot use the rows:

- The result comes from truncated or censored rows
  (`cross_validate(..., truncation=..., censored=...)`), which the editor cannot fit yet. Run
  `cross_validate` in Python instead.
- `cv_data` has a different row count from the data the folds were drawn on.
- `train_data` stands in for `cv_data` and has a different row count.
- The rows are not the ones the folds were drawn on: the columns the model reads, or `y`, the
  weights or the offsets, differ in type, row order or values, and a pandas frame and a polars one
  of the same values differ too. Columns the model does not read are not checked. Pass the `X`,
  `y`, `sample_weight` and `offset` you gave `cross_validate`.
- The result's data fingerprint was made by an earlier development build of superglm, or by
  another version, so its rows cannot be checked. Run `cross_validate` again.
- A column the model reads could not be fingerprinted: it holds objects whose text is not
  their value, or values that cannot be hashed. Convert those values to text or numbers and
  run `cross_validate` again.

A result from an older superglm version records no fingerprint of its data, so only the row count
is checked. An older result records no fit method either, so Run CV fits each fold the way the current
model was fitted. The report says so in both cases. A result from before `cross_validate` took
`warm_start` and `fit_kwargs` was fitted without them, and Run CV replays it the same way. The older `cv_report=` argument of `EditorSession.from_model`
still works: its report appears in Validation, under Assess.

## Explain

The **Explain** tab shows what moves the prediction of up to eight rows. Each row at the top holds
a value for every feature. Row A starts at the reference row, the row `model.reference_row(X)` gives
for the training data: the median of each numeric or date column and the commonest fitted level of
each level column. Each column is chosen on its own, so the row need not look like any real row.
It is a starting row, not a category's base level (the level a fit measures the others against).
Every offset is set to zero on this tab, including for random training rows, so a model whose
offset is the log of a duration or size is read at one unit.

- **A `SuperGLM` session** draws the steps to the selected row's mean as a waterfall and lists each
  row's mean with its 95% uncertainty range. It needs the training rows: open a model saved without
  them with `train_data=(X, y)`.
- **A `SuperLSS` session** draws the full predicted distribution for every family with a
  distribution function, lists summary figures in a table, and lists the steps under the table. For
  a family without a distribution function, a note takes their place under the rows.
- **A `Splice` session** draws each row's spliced distribution with no steps; see
  [Explain and a layer](#explain-and-a-layer).

Row controls and views:

- **The plus button** adds a random training row, up to eight. Each row keeps its letter and colour
  until removed.
- **Select a row** by clicking its letter or working in its inputs. On the selected row, the icons
  fill it with a random training row, reset it to the reference row, copy it to compare, or remove
  it.
- **The plots** of a SuperLSS show each row's predicted distribution: how likely each amount is
  (density) and the chance of an amount above each value, down to 1 in 10,000. The selected row is
  filled, with a dot at its median and a diamond at its mean. The line is shared with the
  distribution panel: type a number in its box, or click or drag on the plots.
- **The table** lists each row you compare. For a SuperGLM it shows the mean and its 95%
  uncertainty range (for the mean; one outcome can fall outside it). For a SuperLSS amount family
  it shows the mean, median, 90th, 99th and 99.5th percentiles, the chance above (or amount at) the
  line, and the CV, or the standard deviation (SD) on a linear axis. A log-normal's CV is the CV of
  the amount, √(exp(σ²) − 1), whereas the steps' σ column is the standard deviation of the log
  amount multiplied above its floor. A dash marks a figure the family does not give (such as the CV
  of a two-piece log-normal), one too large or too small to compute, or a row with no distribution
  to draw; ∞ marks an infinite figure. A line at one of those percentiles adds no second column,
  and a line written as 1 in N heads its column 1 in N. Two rows are followed by the ratio of the
  second to the first, or by their difference for a SuperGLM whose steps add.
- **The steps** explain the selected row using the same figures as
  [`model.explain()`](../how-to/explain-one-prediction.md), largest first (by the first parameter
  on a SuperLSS): what each feature does when it alone moves from its starting value to the row's
  value. A step marked × is a multiplier of the parameter on a log link (or of overdispersion 1/θ
  on a negative binomial's log link), of its part above the floor on a floored log link, or of the
  odds on a logit link. On an identity link a step marked + or − is an amount added in the
  parameter's units, and on any other link (including a bounded link) an amount added on the link
  scale. The steps add up on the link scale from the start to the end. Where two features interact,
  what they add only together gets its own step, marked **extra from both** (striped in the
  waterfall), straight after the later of the two. A row that matches its start has no steps.
- **Start from** chooses where the steps start once there are two rows: at the first row (usually
  A), or at the reference row. Choosing the first row makes it the reference of the explanation, so
  each feature moves directly away from it. Where two features interact, this splits the same total
  differently from subtracting two explanations from the reference row. The first row itself always
  starts from the reference row.
- **Held** in a step's grey line (with the parameter name when a SuperLSS moves more than one)
  marks a term edited by hand or fitted with a shape rule. A step the training rows do not settle
  reads "not settled by the training rows" in place of a figure.
- **After an edit or a Refit**, a single row is shown beside the original model (the model the
  editor was opened with), drawn in grey for a SuperLSS, and any step or end value that changed
  shows what it was.

The tab fits one screen on a 16:9 window and in a notebook cell with a few rows. Each row adds a
line at the top, so with more the page scrolls and the plots keep a readable height. At eight rows,
add and copy are off. A number outside the training range is accepted and its box turns orange: the
model has no data there and extrapolates.

A Tweedie model has a chance of exactly zero, shown in the table. The upper plot draws the density
among amounts above zero (area 1), and the lower plot shows the chance for the whole distribution,
starting at the chance above zero. Any parameter with no inputs, such as a constant Tweedie power,
has no column in the steps.

A SuperLSS count model (such as a negative binomial) draws bars per count on a log chance scale,
with every offset at zero, grouping counts into equal-width ranges past 12 (leaving out at most 1
in 10,000 at each end). Its table shows the mean, the chances of exactly 0 and of 1, 2 and 3 or
more, and any other parameters (such as the overdispersion 1/θ). Parameter labels are listed in
[What the editor calls each parameter](../how-to/fit-a-distributional-model.md#what-the-editor-calls-each-parameter).

## A Splice

A fitted `Splice` joins two distributions at a threshold: one for amounts up to the threshold (the
`body` in Python) and one for amounts above it (the `tail`). It opens like any other model, with
the rows it was fitted on:

```python
from superglm.editor import edit

session = edit(
    splice,
    train_data=(X_train, y_train, counts_train),
    validation_data=(X_val, y_val, counts_val),
)
session.widget()
```

The third item of each tuple is the weight the splice was fitted with: how many times each row's
amount occurred. A splice fitted with censored amounts does not open yet, and the editor says so.

### The parts

The feature list shows each part under its own heading, with the model's threshold (and amount unit,
when set), a second line saying what it answers and which family it uses, and a colour of its own:

- **Values up to *threshold*** (**blue**; for example **Values up to €10,000**, *How large ordinary
  values are · Gamma*): the distribution of amounts up to the threshold. Its parameter terms (such
  as Mean and CV) are edited as in any distributional model.
- **Chance of passing *threshold*** (**teal**; *How often values go above · odds* on a logit link,
  split method only): a model of its own for the chance that an amount is above the threshold. Its
  curves read as any binomial model's on its link; on a logit link, a curve is a relativity of the
  odds.
- **Values above *threshold*** (**orange**; *How far values go above · generalised Pareto*): the
  distribution of the excess past the threshold. Its Scale terms are edited as any term. Its
  **Shape** is one value, shown locked with its 95% interval, and is not edited here.

Each part keeps its colour throughout the editor: the bar beside its section, its heading, its mini
curves and the active row's edge in the feature list; the chip before the term's name on the open
chart, along with the edited curve, points, confidence interval and legend mark; its chip in
History; and its line and dot in Smoothing search under Assess. Every parameter inside a part takes
the part's colour (so Mean and CV under *Values up to* are both blue). Selected points stay orange
everywhere, with a ring in the text colour on an orange part so they stay visible against unselected
points. In sentences and in Help, "the threshold" stands in place of the number.

Undo and Redo walk one history across every part. An edit to *Values up to* followed by one to
*Values above* is undone in reverse order, and each step puts the whole splice back as it was. The
History tab names the part (and parameter, where a part has more than one) on each edit.
**Summary** gives both amount families, the threshold and the method, followed by the rows,
convergence and terms of each part.

### The threshold card

The card at the top of the feature list is read-only:

- **Threshold**: the amount where the two distributions join, and the method, *Split* or *Layer*.
- **Above**: the share of training rows whose amount is above the threshold, each row counted by
  its weight, so a row of weight 3 counts as three rows.
- **Fitted** (split) or **From values up to it** (layer): the model's chance of an amount above
  the threshold, averaged over the same rows with the same weights. Set beside **Above**, it shows
  how well the model holds the share of large amounts.
- **Tail shape** and its 95% interval.

After an edit that moves the chance of passing the threshold, an arrow gives its new value, for
example *5.06% → 5.32%*, on the card and in Summary. While the editor works out the value after
an edit, Undo or Redo, the arrow keeps the value it last had and marks it as updating, and a dash
stands in its place if the value cannot be read.

**Where the chance of passing the threshold comes from.** In the split method it comes from its own
part, **Chance of passing**, fitted on every row as a yes-or-no outcome: is the amount above the
threshold? Only an edit to that part moves it. The model for values up to the threshold is fitted
to those values alone, so editing it changes how ordinary amounts spread and leaves the chance of
passing unchanged. In the layer method there is no separate chance part. The model for values up to
the threshold is fitted to every row (with amounts above the threshold censored at it), and the
chance of passing the threshold is its own chance of an amount that large. Editing values up to the
threshold moves that chance, and editing values above the threshold never does. Explain names the
source in a line under its table.

**The tail shape and its interval.** The distribution above the threshold is a generalised Pareto.
Its shape says how slowly the chance of an ever larger amount falls away past the threshold:

- at 0, each further step past the threshold cuts the chance by the same factor;
- above 0, the chance falls more slowly, and the larger the shape, the more often very large
  amounts come. From 0.5 the tail's variance has no finite value, and from 1 its mean has none;
- below 0, the distribution stops at a largest possible amount.

The interval is the range of shapes the rows above the threshold cannot rule out, at 95%
confidence, from the fit above the threshold. A wide interval says that few rows above the
threshold pin the shape down. When
the shape varies with inputs, the card gives its average over the training rows, marked *at the
threshold*. The shape is shown so you can read it; the editor does not change it.

The default limits for the tail shape are 0 and 1. When the fit reaches a limit on every row
above the threshold, the card and Summary name the limit and omit the 95% band. The band can
span the entire range or appear misleadingly precise. If only some rows reach a limit and the
fit converges, the card counts those rows and warns that the band may be unreliable. If the fit
stops at or near a limit before converging, the card says so and omits the band.

### What a splice does not offer yet

Every change that refits is off for a splice: grouping levels, setting a reference, special
levels, shapes, the knots, free levels and a spline without its smoothing. Their controls are not
shown, and Refit stays off. So are Final fit (*A final fit is not offered for a splice yet.*,
shown on the Final fit card under Assess and in the Cross-validation toolbar, where the Final
fit button is hidden), refitting with an edited offset, the rating table, and session files.
Export the edited splice as joblib, which keeps its history; the spreadsheet and structure
exports are off. The metric strip points to Validation, under Assess, where splice fits are
compared.

Assess works as for a SuperLSS: Validation scores the splice on its held-out rows,
[Cross-validation](#cross-validation) refits the whole splice on each fold, Smoothing search
draws each part's own search in its part colour (the all-rows fit only, with no fold traces),
and the checks read the whole spliced distribution. Calibration by threshold, added from **+**,
marks the splice's threshold on its plot.

### Explain and a layer

Explain draws a splice with a gamma or log-normal distribution up to the threshold: each row's
whole spliced distribution on both plots, with the threshold marked on each. The table reads as for
a SuperLSS, with an **Above the threshold** column for the chance of passing the threshold, and a
line under it names where that chance comes from. The steps are not drawn for a splice.

Two boxes under the plots take a **layer**, a start and an end, as plain numbers. A row's amount
inside the layer is the part of its amount between the two: nothing below the start, at most the
end minus the start. Once both are set:

- the layer is shaded on both plots;
- the table gains a column, **In the layer**: each row's expected amount inside it;
- a line under the table sets the amount observed inside the layer, summed over the validation
  rows (or the training rows without them), against the amount the model expects there, with
  their ratio and how many rows reach the start.

The first time Explain opens after superglm is installed, it can take about 15 seconds while
its numerical routines compile; they are kept, so later opens take well under a second.

## Keyboard Shortcuts

- Use Tab to reach application tabs, the feature list, the chart toolbar, the SVG action
  palette, and the inspector.
- Use arrow keys inside tab lists, the mode switch and the join toggle; Home and End jump to the
  first and last item.
- Arrow keys, Home and End step through the Assess list.
- Use Enter or Space to activate a focused control.
- Use Escape to close the current popover, Help drawer, inspector drawer, or dialog.
- Use Ctrl/Cmd+Z to undo and Ctrl/Cmd+Shift+Z or Ctrl+Y to redo an edit, a waiting change or a
  step.
- Press K to choose the Knots tool. With a knot selected, the arrow keys nudge it, ten steps at a
  time with Shift; Delete removes it and Escape clears the selection.
- Press R to refit the waiting changes.

Pointer editing remains the primary high-density curve workflow. Full per-point keyboard editing
and an alternate editable data table are separate future accessibility enhancements.
