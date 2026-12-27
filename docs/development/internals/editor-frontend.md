# SuperGLM Editor Frontend for Python Developers

The editor is a same-origin browser application served by the Python kernel. It deliberately uses
native JavaScript modules, HTML, CSS, and imperative SVG: there is no frontend framework, bundler,
or production Node runtime. Python owns the model and every confirmed edit.

This guide is written for maintainers who are comfortable with Python but newer to browser
development.

## Mental Model for Python Developers

Treat a JavaScript module like a small Python module:

- exported functions are its public API;
- plain objects are usually dictionary-like records;
- an event listener is a callback;
- `await client.postJSON(...)` is the browser equivalent of awaiting an HTTP client;
- DOM nodes are mutable view objects, not application state.

The important browser-specific complication is concurrency. Requests can finish out of order. A
slow response for model revision 8 must not overwrite revision 9, and two requests for revision 9
must still be applied in request order. Evidence requests therefore carry both `model_revision` and
`request_sequence`.

The frontend has no hidden build step. Edit a source file under `src/superglm/editor/app/`, run the
native-JavaScript checks, then reload or recreate the widget so the local server serves the changed
asset.

## Authoritative Python State

`EditorSession` in `src/superglm/editor/session.py` owns:

- the in-force fitted model and immutable original reference model;
- editable term arrays and categorical metadata;
- selections and undo/redo history;
- the structural changes waiting for Refit (`pending`) and the notes on timeline entries
  (`step_notes`);
- evaluation splits, and the cross-validation result with the rows its folds index;
- semantic `model_revision` and manual-edit `edit_epoch`.

`EditorWidget` in `src/superglm/editor/widget.py` owns the per-widget mutation lock, transition
assembly, materialized edited-model publication, scalar evaluation cache, two evidence lanes — the
Editor's (`_evidence`, for edit materialisation and scores) and one for check jobs
(`_check_evidence`), so the Editor never waits behind a check — and local server lifetime.
`payloads.py` converts confirmed session state into detached JSON-safe dictionaries.

`session.py` keeps its public methods short and delegates to focused modules of module-level
functions that take the session as their first argument:

- `staging.py`: waiting changes, the one Refit that applies them, the order Undo and Redo take,
  notes, and the history records an exported model carries;
- `carry.py`: re-applies edited curves onto another fitted model, for Refit's carry-over and for
  Run CV and Final fit;
- `unseen.py`: the **New levels →** choice (`set_unseen`), an edit that refits nothing;
- `cv.py` and `jobs.py`: the Cross-validation report's payload, and Run CV and Final fit as
  cancellable background jobs;
- `rating_preview.py`: one term's block of the rating table, from the Excel export's own payload
  builder;
- `persistence.py`: saved models with their `_editor_history`, structure files from
  `export_structure`, and saved sessions.

Structure files (`superglm.structure`) are library code. They rebuild terms through
`superglm.features.rebuild`, the same rebuild helpers `collapse.py` and `shapes.py` use, and import
nothing from the editor.

Selection, active term, display order, zoom, mode, and inspector state do not change predictions.
Coefficient operations, control-handle edits, undo/redo/reset, structural refits, and distribution
profiling do. A **New levels →** choice does too, because it changes predictions on data holding
new levels. Staging a change, and undoing or redoing a waiting change, do not: the model has not
changed. Keep those revision rules centralized in Python and covered in `tests/test_editor.py`.

## Browser Store, Actions, and Selectors

`app/state/store.js` contains the immutable state helpers and synchronous subscription mechanism.
Its durable top-level fields are:

```text
remote   latest Python-confirmed snapshot plus structural summary
view     active term/view/mode, zoom, grouping display, inspector, and preview
request  the editor's hold (idle, running or error), per-panel evidence freshness, and the alert
```

`selectors.js` derives the active term, selection, renderable preview, and model revision.
`actions.js` is the single mutation/evidence controller. It snapshots request payloads, posts
actions, validates structural envelopes, commits confirmed state, reconciles uncertain failures,
debounces evidence per panel, and rejects stale responses. Each report (`validation`, `cv`, `final`,
`diagnose`) is its own evidence panel in `request.evidence`, asked of Python one at a time by
`scheduleReports` (`drainReports`) and kept until the model changes.
`timing.js` keeps structural request, DOM commit, paint, and per-panel evidence durations separate.

`view.activeView` holds the single tagged value for the view on screen (`"editor"`, `"assess"` for
the Assess overview, a report name, or `"risk"` for Explain), written only by `showView` in
`main.js`, and by a retarget of the graph on screen, which `withGraphChoice` moves with the view in
one update. `state/assess.js` defines `ASSESS_GROUPS`, the table of Assess groups and entries to
which later check groups are appended, together with `tabOf`, `assessEntry` and `openableView`.
`views/window_sync.js` keeps the second Assess window (`?assess=<view>`) in step with the main
window over a per-port, per-token `BroadcastChannel`, coalescing bursts of updates into one
re-read.

`machine.js` declares a lifecycle as a table: each state, the events it takes, and the state each
leads to. It refuses a table with a move to an undefined state, a state nothing reaches, or a state
nothing leaves. `mutation.js` holds the table for the editor's hold and `moveMutation`, the one
function that changes `request.mutation` and `request.recovery`; `actions.js` makes every move
through it. Work that must hold the editor without committing a state, such as Free levels, runs
through `actions.holdEditor`, so the busy overlay has one owner and no other change starts under
it.

A new lifecycle takes the same shape: one tagged value, one table, one function that moves it, and
a test that walks the table, as `tests/editor_frontend/mutation.test.js` does. Several flags whose
combinations stand for states are the same lifecycle with its wrong combinations left possible.

Do not add a second state store in DOM classes, select values, or module globals. A DOM attribute may
expose state for accessibility or testing, but the store or Python session remains authoritative.

`view.feature` is what the chart shows: `{kind: "term" | "interaction", name}`, moved through the
`FEATURE_VIEW` table by `showFeature` alone (`state/feature_view.js`). A term's row shows a term
and tells Python (`/select`); an interaction's row shows an interaction and tells Python nothing,
since the session holds interactions as views beside its terms, never as terms. Every reader of
the current term goes through `selectActiveTermName`, which names no term while an interaction is
shown, so the term tools, the selection, the summary's follow, the rating table and the
distribution panel act on none. An interaction's view (`chart/interaction_chart.js`) draws its own
curves over a gap strip from the snapshot's `interactions` (`editor/interaction_view.py`); its
gestures pan and zoom only, and Move, Handles and Knots are off. A change of `view.feature` cancels
the gesture under way, and the readout reads the interaction shown from the view value.

`view.subject` is what the selection palette acts on: `none`, the selected `points`, a `rule`
picked by its bracket, or an `end` (a rule's end, or a jump or kink) picked by its diamond. It is
one tagged value moved through the `SUBJECT` table by `withSubject` alone (`state/subject.js`); a
point selection moves it to `points`, a pick clears the point selection, and every snapshot moves
it too (`followSnapshot`): to `points` when it brings a selection, and off a pick when the active
term or its declared rules change. The Rules row reads each term's `rule_tools` payload (Python's
`editor/rules.py`) for what it offers and every sentence it shows, and stages the term's whole
`{rules, points}` through `/stage` (`rule_actions.js`).

Pointer drag, brush, and pan details stay in `interactions.js`, and Knots mode's in
`knot_gestures.js`. The plot's gesture is one value moved through the `GESTURE` table by
`moveGesture` alone: a press starts a gesture only from `idle`, only its own pointer moves or
releases it, and the node a state draws lives on the state, so a cancel removes it. They update too frequently to belong in durable state; only the finished
operation is sent to Python. A press on a rule's end, a place or a picked cap's bound is
`end_pressed`, and past the click slop `dragging_end`: `rule_drag.js` says where the end settles
and what its drop stages, each move redraws only the rule and place layers from the frame
`chart.js` keeps as `svg._ruleFrame` (`drawRuleLayers`), and the release stages one `rules`
change and picks the rule again. Escape, its own pointer's cancel or lost capture, or a redraw
with other rules or scales (an Undo, a zoom) stages nothing.

### Assess Graphs: `GRAPH_ARGUMENTS`, the Compare Group, and `COMPARE_VIEW`

Assess lists its checks in `state/graph_choice.js` (`GRAPH_GROUPS` and `GRAPH_CATALOGUE`) and
builds `ASSESS_GROUPS` in `state/assess.js` from **Reports** followed by the four check groups:

- **Distribution** (`distribution`): `check_qq`, `check_pit` (default);
- **Calibration** (`calibration`): `check_ae`, `check_mean`, `check_calibration` (default), plus
  `check_exceedance` and `check_threshold_calibration` (**Calibration by threshold**, added, single
  per choice);
- **Residuals** (`residuals`): `check_residuals` (default), plus `check_residual_map` and
  `check_worm` (added);
- **Compare** (`compare`): `check_compare` (**Edit against fit**, added, single per choice).

Because **Compare** has no default entry, `assessGroups` and the overview omit its section until
**Edit against fit** is added. `CHECK_REPORTS` in both `app/api/contracts.js` and
`src/superglm/editor/checks.py` orders the six default checks cheapest first (`check_pit`,
`check_ae`, `check_mean`, `check_residuals`, `check_calibration`, `check_qq`). Python keeps
`SIMULATED_REPORTS` for the default checks that share `null_replicates`, while `check_mean`,
`check_exceedance` and `check_compare` are answered by `src/superglm/editor/mean_checks.py`, and the
two threshold views (`THRESHOLD_REPORTS`: `check_threshold_calibration` and the facet
`check_compare_threshold`) by `src/superglm/editor/threshold_checks.py`.

Every added check (`AddedCheck`) declares what arguments it reads in `GRAPH_ARGUMENTS` (mirrored in
`app/api/contracts.js` and `src/superglm/editor/checks.py`):

| Check | `kind` | `min` / `max` | `single` | What it reads |
|---|---|---|---|---|
| `check_residual_map` | `"columns"` | 2 / 2 | — | two distinct model inputs (`check_inputs`) |
| `check_worm` | `"columns"` | 1 / 1 | — | one model input (`check_inputs`) |
| `check_exceedance` | `"threshold"` | 1 / 1 | — | one finite threshold in canonical text |
| `check_compare` | `"split"` | 0 / 1 | `true` | optional column of the split's rows (`split_columns`) |
| `check_threshold_calibration` | `"none"` | 0 / 0 | `true` | nothing; its key is `check_threshold_calibration:` |

- `canonicalThreshold` strips spaces and thousands commas and returns the shortest round-trip
  number string (`"0"` for `-0`, `null` when non-finite). Python keys threshold jobs and cached
  fitted bodies by `repr(float(text) + 0.0)`, so `"25000"` and `"2.5e4"` share one key.
- `readsArguments(kind, args, among)` validates each kind's arguments; `graphKey(kind, args)` and
  `parseGraphKey(key)` serialize added graphs as `<kind>:<encoded-args-joined-by-|>` (for example,
  `check_exceedance:25000`, `check_compare:` with no split, `check_compare:year`), URI-encoding
  each argument so names containing `:` or `|` round-trip. An empty tail means zero arguments.
- A `single: true` kind (`check_compare`, `check_threshold_calibration`) is limited to one entry per choice: `chooseGraph` refuses
  a second add, `normaliseGraphChoice` keeps only the first from storage, and the picker marks it
  **Added** once held.
- `shownGraphs(choice, offered, inputs, columns)` hides an added **Edit against fit** whose split
  column is absent from the snapshot's `split_columns` (`[{name, kind}]`, where `kind` is
  `"number"` or `"levels"`), while keeping it in the stored choice (`superglm.editor.graphs`).
- Changing a threshold or a split retargets the graph in place through
  `withGraphChoice({ type: "retarget", key, inputs })`, moving `view.activeView` to the new key and
  dropping the old key's evidence in one store update. Every control that changes the choice
  (adding or removing graphs, the threshold box, and **Split the gap by**) checks `canChangeGraphs`,
  so the second Assess window draws them disabled.

`app/state/compare_view.js` owns **Edit against fit**'s per-window diagram mode in
`view.compareView` (`{ state: "mean" | "quantile" | "threshold", level: 0.5 | 0.75 | 0.9 | 0.95 }`,
starting at `{ state: "mean", level: 0.5 }` via `initialCompareView()` in `store.js`). Its lifecycle
table `COMPARE_VIEW` is declared with `defineMachine`:

| From | `quantile` | `mean` | `level` | `threshold` | `fallback` |
|---|---|---|---|---|---|
| `mean` | `quantile` | — | — | `threshold` | — |
| `quantile` | — | `mean` | `quantile` | `threshold` | `mean` |
| `threshold` | `quantile` | `mean` | — | — | `mean` |

- `moveCompareView(view, event)` and `withCompareView(state, event)` are the sole writer of
  `view.compareView` (verified by `tests/editor_frontend/compare_view.test.js`). Any unlisted event
  or level outside `COMPARE_LEVELS` (`0.5`, `0.75`, `0.9`, `0.95`) leaves the state unchanged;
  returning to `mean` preserves the last selected `level`.
- `fallback` is sent only by `syncCompareView(state, body)` when the drawn `CompareStats` body
  lacks the mode in view: no quantile mode (`body.quantile` is `null`, as for count families or
  when a model switches under an open view), or no By threshold mode (`body.threshold_mode.available`
  is `false`, whose `reason` the header shows in the button's place).
- The mean Murphy diagram and all four quantile diagrams arrive in one `check_compare` body (with
  `models.original` set to `null`), so `COMPARE_VIEW` is window-local, never stored and never posted
  to Python, and **Mean** and **Quantile** work in the second Assess window without a `/report`
  request. **By threshold** draws a facet with its own body (below), asked when the mode is first
  chosen.

#### Facets

A facet is a body of an added graph that one mode of that graph's large view draws. It is declared
in `GRAPH_FACETS` (mirrored in `app/api/contracts.js` and `src/superglm/editor/checks.py`):

```text
check_compare_threshold   of: check_compare   mode: threshold
```

- `facetKey(kind, parent)` builds a facet's key from its parent's: the parent's key with the facet's
  kind in place of the parent's, so it carries the parent's arguments as written
  (`check_compare:year` gives `check_compare_threshold:year`). `parseFacetKey` reads it back.
- A facet is held exactly while its parent is: `holdsGraph` and `choiceHolds` read the parent, so
  removing **Edit against fit** drops its facet's evidence too. A retarget (**Split the gap by**)
  leaves the old key's facet evidence behind with the parent's, and the facet follows the parent's
  new key, which the open view then asks (below).
- A facet is never a view, never in `GRAPH_CATALOGUE` and never offered by **+**. Its evidence sits
  in `request.graphEvidence` beside the added graphs' (`isGraphEvidenceKey`).
- `drawnKey(state, view)` in `selectors.js` names what a large view draws: the facet's key when
  **Edit against fit** is in `threshold` mode, else the view's own. `selectVisibleEvidencePanels`
  then shows both the view's evidence and the facet's, so the header reads its modes from the
  parent's body while the plot draws the facet's.
- Python answers a facet through `/report` like an added graph, reading its parent's arguments
  (`graph_inputs`).

#### Reports asked on open

The two threshold views read every row at 200 thresholds, for seconds on a large split. They are
asked only when the analyst opens them, never on a load, an edit or the overview. That is a rule,
not a separate lifecycle:

- `ON_OPEN_REPORTS` in `contracts.js` (twin of Python's `THRESHOLD_REPORTS`) lists them, and
  `isOnOpenKey(key)` is the one predicate. The generic ask paths, `askVisibleReports` and
  `reportsLeftStale`, skip such a key, so no store subscription asks it.
- `askOnOpen(key)` in `actions.js` is the only function that queues one. The view calls it through
  `askShownOnOpen` when the analyst opens the view, chooses a mode that draws one, presses **Update**
  or **Retry**, or retargets the graph. A body already `queued` or `updating` is joined; any other is
  queued for the model in force.
- The body's freshness is the ordinary `EVIDENCE` lifecycle in `store.js`, which gained one state
  for it. `queue` moves `idle`, `stale` or `error` to `queued`; the report queue sends the request
  (`ask`, to `updating`) only while it is still `queued` (`turnDue`). An edit while it waits moves it
  by `lapse` to `stale`, so no later model is read without **Update**. It is never queued while
  `current`, since the page holds it for this model.

| From | `queue` | `ask` | `answer` | `lapse` |
|---|---|---|---|---|
| `idle` | `queued` | `updating` | — | — |
| `queued` | — | `updating` | — | `stale` |
| `updating` | — | `updating` | `current` | `stale` |
| `current` | — | `updating` | — | `stale` |
| `stale` | `queued` | `updating` | `current` | `stale` |
| `error` | `queued` | `updating` | — | `stale` |

  (The other moves, `fail`, `fail_kept`, `defer` and `install`, are as for every panel; the table
  is in `EVIDENCE`, walked by `tests/editor_frontend/store.test.js` and `on_open.test.js`.)
- What each state shows: the card reads "Not read yet · open it to compute" before the first body
  (`NOT_READ_FACE`); the large view shows a moving bar and "Reading every row …" while `queued` or
  `updating`, with the last read's duration; after an edit it keeps the earlier body, marked
  **Earlier result** on the card and "From before your last edit." in the view, with **Update**
  (`onOpenStatus` in `views/assess_check.js`). **Update** changes no choice, so it works in the
  second Assess window.

#### The reading switch

**Calibration by threshold** reads its body two ways, chosen in its header: `"luck"` (**Against the
luck line**: MCB ÷ luck line on a log axis, the line flat at 1) and `"score"` (**Where the score is
lost**: MCB × threshold, whose area is the score's MCB). The choice is `view.thresholdReading`,
starting at `"luck"` (`DEFAULT_READING` in `chart/threshold_plots.js`) and written by
`actions.patchView` from the header's buttons (`meanControls` in `views/mean_view.js`). Both
readings draw from one body, so a switch sends no request. Like `view.compareView` it is
window-local: never stored, never posted to Python, and live in the second Assess window.

## JSON Requests and Semantic Revisions

`app/api/client.js` adds the per-widget token and throws a typed error for non-success JSON.
`app/api/contracts.js` defines JSDoc types checked by TypeScript's `checkJs` mode. FastAPI routes live
in `server.py` and call guarded methods on `EditorWidget`.

Ordinary mutations return an authoritative state snapshot. Every structural operation (collapse,
ungroup, set reference, transform, shape and revert) returns one atomic envelope built from a
single post-refit lock scope:

```json
{
  "state": {"model_revision": 12, "terms": {}, "selection": {}, "history": {}},
  "summary": {"available": true, "compact": {}},
  "timing": {
    "operation": "collapse_levels",
    "fit_ms": 780.0,
    "summary_ms": 54.3,
    "state_ms": 10.5,
    "server_total_ms": 851.2
  }
}
```

The store commits `state` and `summary` in one update. The browser crosses a two-animation-frame
paint boundary, releases the blocking overlay, and then starts visible evidence without awaiting it.
There is no successful post-refit `/state` fetch.

A staged change (`/stage`) returns the same envelope without fitting. Its revision is unchanged, so
it runs without the blocking overlay and re-requests no evidence. A refused request (HTTP 400) shows
Python's fixed sentence in the alert.

A state reply cuts the snapshot's `interactions` by object as it cuts `terms`, naming each view's
version in `interaction_versions` (`editor/term_delta.py`), and the client completes both from its
copy.

Every JSON response also exposes `Server-Timing: json;dur=...`, which measures JSON-safe conversion
and serialization separately from the route's model work.

Settings › Request timings shows browser request wait, synchronous store/DOM commit, and the
two-frame paint boundary as separate timings. Metrics, summary, and report completion are recorded
independently as panel evidence timings; they are not folded back into the blocking refit duration.

Metrics, summaries, and reports echo the requested revision and sequence. A response is accepted
only when both still match the panel's current request. Superseded work and late responses never
redraw the chart.

## Waiting Changes, Refit and Notes

Collapse, Ungroup, Set reference, Make special, Back on the curve, the shapes, knot changes and basis changes are staged, not fitted. Each one is a
`PendingStep` in `session.pending` holding its labels-only `params` and the draft spec it leaves;
a term's draft is the last waiting step's spec for it, else the in-force fitted spec, so staged
changes on one term compose. One Refit fits every draft in a single clone, records one
`StructuralStep` whose saved state holds the waiting list (Undo brings the changes back as
waiting), and re-applies hand edits on the terms it did not restructure as one more step.

| Route | Body | Returns |
|---|---|---|
| `POST /stage` | `{operation, term, params, keep_reference, level_display}` | the structural envelope, without a fit |
| `POST /refit_pending` | `{level_display, job_id?}` | the structural envelope of the one fit, or `{job}` while it runs |
| `POST /note` | `{id, note}` | `{ok: true, state}` |
| `POST /set_unseen` | `{term, unseen}` | the state snapshot |

`params` by operation:

- `collapse`: `{levels: [label, ...], group_label: str | null}`;
- `ungroup`: `{levels: [label, ...]}`;
- `set_reference`: `{level: label}`;
- `shape`: `{lo, hi, degree, join}`, with `join` either `"tangent"` or `"kink"`;
- `knots`: exactly one of `{count, strategy, alpha?}`, with `strategy` one of `"uniform"`,
  `"quantile"`, `"quantile_rows"` and `"quantile_tempered"` and `alpha` (0 to 1) sent with
  tempered quantiles only; `{positions: [x, ...]}`, the knots placed by hand in chart
  coordinates; or `{reset: true}`, back to the knots the opened model declares;
- `basis`: exactly one of `{kind}`, with `kind` one of `"ps"`, `"bs"`, `"cr"` and `"ns"`, or
  `{select}`, a JSON boolean that turns shrinkage (`select=True`) on or off.

`keep_reference` is a JSON boolean, true when absent; any other value is refused with the fixed
sentence "keep_reference must be true or false.". With Settings' "Refit after every structural
change" on, the browser adds `refit: true` to the same `/stage` request, which stages the change
and refits every waiting change as one step that one Undo takes back. `refit` is a JSON boolean,
false when absent; any other value is refused with "refit must be true or false.".

The state snapshot carries the waiting changes in three places:

- top-level `pending`: `[{id, operation, term, label, params, note, time}]`, oldest first;
- per term, `pending`: `{groups, ranges, reference, specials, knots, basis}`. `groups` is the draft's
  whole grouping once a waiting collapse or ungroup touches the term, else null; `ranges` lists
  the shaped ranges the draft adds or changes; `reference` is the level or group the draft pins,
  else null; `specials` is the draft's special levels once a waiting change moves one, else null;
  `knots` is `{positions, count, strategy, alpha, from_editor}`, the draft's knots while a knot
  change waits (`from_editor` is true when the waiting knots were set in the editor, and false
  for a reset), else null; `basis` is `{kind, select}`, the draft's kind and shrinkage while they differ from the
  ones in force (a shaped range makes a P-spline or natural spline a B-spline), else null;
- each top-level `timeline` entry: `id` (seven hex digits), `time` (seconds since the epoch), `note`
  and `status`, one of `"applied"`, `"waiting"` or `"edit"`. A waiting or applied change is a
  `"pending"` entry.

Notes live in `session.step_notes`, keyed by step id, so they survive Undo and Redo. An exported
Python model carries the timeline up to now as `_editor_history`, one dict per entry with its id,
ISO 8601 time, operation, term, message, note, status and `predictor` (None until the SuperLSS
editor names one). The Excel workbook does not carry it.

### Knots

Each term payload carries `knots`, the Knots tool's state, built by `superglm/editor/knots.py`:

```text
available, reason      whether the tool works on the term, and why not (its popover)
positions              the interior knots in force, ascending, in chart coordinates
count                  the count a rule was asked for, or the number of stated knots; positions
                       can hold one or two fewer on a cubic regression spline ("cr"), which leaves
                       out a quantile knot that falls on an end of its range
strategy, alpha        the rule that placed them, or "explicit"; the tempered quantiles' power
from_editor            the knots in force were set in the editor
lo, hi                 placed knots lie strictly inside (lo, hi); a "ps", "bs" or "ns" knot
                       that a quantile rule placed on an end is shown there and may stay
min_gap                an ordered term's grid and least gap, a tenth of a level; null when numeric
max_count              an ordered term's most knots, one fewer than its levels on the curve
resettable             the knots in force or waiting differ from the opened model's
even_only              why the term takes evenly spaced knots only, else null
basis                  {degree, ends, boundary, level_values}: how the browser rebuilds the
                       B-spline basis to draw it; null for a cardinal spline
waiting_basis          the same for the basis waiting changes put in force, such as another
                       kind's, while it is built differently; else null
kind, select           the spline's kind ("ps", "bs", "cr", "ns" or "cr_cardinal") and
                       shrinkage in force (superglm/editor/basis.py)
kinds                  the kinds the Kind dropdown offers; a cardinal spline is named, not offered
select_available       whether Shrink can be turned on or off on the term as its waiting
select_reason          changes leave it, and the fixed sentence why not
```

Chart coordinates are a numeric spline's own values, and an ordered term's display positions,
where level `i` on the curve sits at `i` and the spline's axis maps linearly between levels; a
grouped term's knots sit on its expanded levels, each original level at its own declared value.
The browser snaps a numeric knot to two significant figures of the space between the knots or
ends beside it, so knots a rule put close together where the data is dense move in steps that
suit them, and an ordered one to a tenth of a level (`min_gap`). Python refuses a knot a change
places closer than that step to the knots or ends beside it; the knots a change keeps stay as
close as they are. With `even_only` set, no knot moves or arrives by hand and Placed
by offers even spacing alone; the count and Reset knots still stage a change.

Every finished gesture stages one `knots` change: a drag, a click on the axis, a drag below it or
a key sends `{positions}` with the whole new list; the count stepper and Placed by send
`{count, strategy, alpha?}`; Reset knots sends `{reset: true}`. Kind sends one `basis` change,
`{kind}`, and Shrink sends `{select}`; each waits for Refit like a knot change.

## Settings and the Theme Switch

`app/views/settings.js` keeps the Settings pane's choices in one `localStorage` key,
`superglm.editor.settings`, as one JSON object. It exports `DEFAULT_SETTINGS`:

```js
{refitEveryChange: false, keepReference: true, followBrowserTheme: true,
 groupsDefault: "expanded", buildDurationMs: 10000, showTimings: false}
```

and `loadSettings()`, `saveSettings(patch)` and `onSettingsChange(listener)`, which returns an
unsubscribe function. Every read and write is wrapped in `try`/`catch`. A stored value is
normalised field by field, so a partial or hand-edited entry still loads. Where storage is
blocked, the choices live in memory until the page closes. A setting that affects the backend
travels with each request, as `keep_reference` does; Python stores no browser setting.

`app/views/theme.js` drives the DAY / NIGHT switch, `#themeSwitch` (`role="switch"`). The theme key
`superglm.editor.theme` decides: a stored `"light"` or `"dark"` is an explicit choice, and no
stored value means follow the browser. The pre-paint script in `index.html` reads that key alone
and writes `<html data-theme>` before first paint. `followBrowserTheme` mirrors the key, and the
module keeps the two equal. The flip's keyframes play only on a click; `tokens.css` turns every
animation and transition off under `prefers-reduced-motion: reduce`.

The older keys `superglm.editor.featureList` and `superglm.editor.shapeJoin` are separate and
unchanged.

## Background Jobs and Cross-validation

Run CV, Final fit and Refit take one fit or many, so they run as background
jobs (`jobs.py`), polled by id:

| Route | Body | Returns |
|---|---|---|
| `POST /job_start` | `{kind}`, one of `"cv"`, `"final_fit"` and `"refit"` | the job's status |
| `POST /job_status` | `{job_id, wait}` | `{job_id, kind, status, progress, result, error, cancel_requested, started_at, finished_at}` |
| `POST /job_cancel` | `{job_id}` | `{job_id, status, cancel_requested}` |

`status` is `"running"`, `"done"`, `"failed"` or `"cancelled"`. A job never holds the widget lock
while it works: its work runs on state captured when it starts, and its publish step takes the
lock and keeps the result only if the model revision is still the one it started from. A cancel
is a flag the work checks between folds, so a cancelled job publishes nothing. A finished job
evicts the finished jobs of its kind before it, so the runner keeps the last of each kind.
`JOB_MOVES` is the table of a job's states, two of which the page reads as `"running"`:
`"stopping"`, which also sets `cancel_requested`, and `"publishing"`.

The page starts a Refit with `/refit_pending`, which waits half a second for the fit, so a quick
one is a single request. A longer one answers `{job}`, and the page asks again
with its `job_id` until the answer is the envelope, the refusal (HTTP 400) or a job asked to stop.
Until then the editor's hold is `running` without the overlay, and `mutation.job` is what the pill
beside Refit draws. A search tells `solvers/change_point_search.py`'s `on_refit` each place it
comes to; that is where a job reports it and a cancel ends it. A page whose snapshot lists a
running Refit (`jobs_running`) follows it the same way. `apply` in `staging.begin_refit` refuses a
fit whose model or waiting changes have moved on.

Cross-validation is an Assess entry (`cv`) rendered in `#reportPanel` inside `#assessView`.
`report_payload` has a `"cv"` kind beside `"validation"`, `"final"` and `"diagnose"`; each report
is its own evidence panel, asked one at a time, and `app/views/cv_tab.js` renders Cross-validation
and starts, polls and cancels the two jobs. `cv.py` checks the supplied result against the rows
(`cv_data`, else train data of the same row count, and the result's data fingerprint when it
records one) and builds the payload; `carry.py` puts the hand edits back on every fold and on the
Final fit.

## Rating-Table Preview

`POST /rating_table` with `{term}` returns `{term, available, reason, columns, rows, note}`: the
term's block of the payload `export.rating_tables.build_rating_table_payload` builds for the Excel
workbook, on the same training split and materialised model. The payload is built once per model
revision, outside the lock like the export, and reused while the revision stands. A refusal is
one of the fixed sentences in `rating_preview.py`, never builder text.
`app/views/rating_table.js` draws it in `#ratingTableFrame`, behind the Chart / Table switch
`#termViewToggle`.

## Chart and Inspector Modules

- `chart/pending_overlay.js` draws waiting groups, ungroups and ranges over the last refit's
  curve.
- `chart/ordered_spline.js` reads an ordered spline's `spline_view`: its spline on a fine grid of
  the level axis, the level dots on it and the special levels as dots of their own.
- `chart/anchor_marks.js` marks the selection anchor that a Shift-click spans from.
- `knots.js` holds the pure knot helpers: the axis and its snap grid, where a dragged, nudged
  or added knot settles, the change each gesture sends, the stepper's limits and the tag's text.
- `chart/knot_marks.js` lays out and draws the knot layer: ticks under the axis in every mode,
  and in Knots mode the handles, guides, axis band, remove zone and tag, with a waiting change's
  knots amber and the in-force knots it moves or removes as ghosts. `knotLayout` is pure; chart.js
  keeps the drawn frame on the svg as `_knotFrame`.
- `knot_gestures.js` binds Knots mode's pointer and key gestures. It owns the gesture in progress
  and the selected knot, redraws only the knot layer while a knot moves, and stages the finished
  change. One change is staged at a time: a gesture finished meanwhile acts on the knots as drawn
  and its change follows that one, the latest only, so a held arrow key moves the same knot on.
- `chart/knot_basis.js` rebuilds a term's B-spline basis from `term.knots.basis` and evaluates
  it (Piegl and Tiller's FindSpan and BasisFuns); it says which functions a dragged knot or a
  waiting change reshapes. `chart/basis_overlay.js` draws them, while a knot is dragged in Knots
  mode or a knot change waits, in a band along the bottom of the plot beneath the curve.
- `views/knot_bar.js` renders and binds the count stepper, Placed by, alpha, Reset knots, Kind
  and Shrink, the knots chip in the term line, and the status line's sentence in Knots mode.
- The Explain tab of a SuperLSS session (`POST /risk`, `POST /risk_row`; Python in
  `editor/lss/risk.py`): `state/risk.js` holds the request's lifecycle table and the risks, up to eight, each under a
  letter it keeps, with the one selected;
  `views/risk_controller.js` asks once per model, chart revision and set of risks, and drops a late
  answer; `views/risk_panel.js` builds every figure in `riskModel` and draws the plots and the
  table; `views/risk_drivers.js` is the walk from the reference risk, or from risk A, a feature at
  a time; `views/risk_counts.js` is the count plot and table rows of a count family. Each has
  a pure model function that `tests/editor_frontend/risk.test.js` reads without a DOM.
- Laws in the distribution panel (`POST /distribution`, `editor/lss/panel.py`) and the Explain tab
  come from one of two places. `_FAST_PATHS` in `panel.py` lists the families and links the browser
  has closed-form maths for; `distribution/families.js` rebuilds their laws from the link-scale
  predictors, so a drag previews without a request. For every other family `editor/lss/laws.py`
  tabulates each row's law from the family's own quantile and log likelihood, and
  `distribution/tabulated.js` reads the table as the same `Law`. `views/distribution_controller.js`
  skips the preview of a payload with tables. A new family needs no editor code: it declares
  `response_support`, and `count_response` for counts, and the walker in
  `tests/test_editor_every_family.py` picks it up. `chart/amount_axis.js` maps between an amount and
  its place on the payload's axis, log10 or linear, and says what a linear axis is read to.
- `views/summary_view.js` decides which summary rows a search and the All / Edited / Waiting filter
  keep and which term sections are open as Summary follows the chart; `summary.js` turns the
  result into markup and reapplies it after every render, and renders the `Undone by the refit`
  tile when `/refit_offset` (or a `refit` summary) carries `refit_undo`.
- Assess check scenes and views: `chart/scene_kit.js` holds the shared SVG helpers (`ROLES`, frame,
  clipping, `bandLabel` and ticks) used by `chart/check_plots.js` and `chart/mean_plots.js`
  (`meanScene`, `exceedanceScene`, `compareScene`), keeping the module graph acyclic;
  `views/mean_view.js` renders the threshold box, **Mode** / **Quantile** / **Split the gap by**
  controls, score lines and split table; `views/guide_content.js` and `views/reading_guide.js` hold
  every check's reading guide and sketches.

## DOM Events and Focus

`index.html` contains stable semantic regions and IDs. Small modules under `app/views/` own focused
view behavior; `main.js` constructs their dependencies and connects store subscriptions.

Application tabs, inspector tabs, and the tool rail use keyboard focus deliberately. Icon popovers
open after a short pointer delay, disappear immediately on pointer leave, open immediately on focus,
and close with Escape. Native dialogs restore focus to their launcher. Global Undo/Redo shortcuts
pause while a dialog is open.

Blocking model mutations make the workspace regions inert. Background metrics, summary, and report
refreshes never make the editor inert. They retain their last confirmed payload, set `aria-busy`,
and expose Current, Updating, Stale, or Error through a polite live region. Mutation failures remain
in the assertive application alert.

## CSS Grid, Flexbox, and Breakpoints

The styles are plain CSS loaded directly by `index.html`:

- `styles/tokens.css` owns colours, spacing, radii, and shadows;
- `styles/shell.css` owns the application bars and workspace shell;
- `styles/chart.css` owns SVG/chart styling;
- `styles/panels.css` owns inspector, evidence, Help, and report regions;
- `styles/dialogs.css` owns native dialogs and profiling UI;
- `styles/dark.css` holds the warm dark palette, keyed on `<html data-theme="dark">`;
- `styles/cv.css` owns the Cross-validation report;
- `styles/assess.css` owns the Assess list, overview cards, narrow-width icon rail, and watch-only second window;
- `styles.css` contains the remaining shared and legacy component rules.

The normal workspace is a tool rail, flexible chart, and inspector. Below 1048 px the inspector is a
fixed drawer, while the chart keeps the flexible column. Short windows scroll instead of reducing
the SVG to an unusable height. Use `minmax(0, 1fr)` for flexible grid columns so long content cannot
force the plot beyond its container.

Do not introduce Tailwind merely to rename these rules. A framework becomes worthwhile only if the
application grows many repeated screens/components or needs a broader frontend team. For this
single, Python-served analytical workspace, native modules keep the runtime, packaging, and mental
model smaller.

## SVG Coordinates and Plot Geometry

`chart.js` performs imperative SVG rendering. Pure layout calculations live in
`chart/geometry.js`. `sx(value)` maps a data x value into pixels; `sy(value)` maps a data y value into
the inverted SVG y-axis. The renderer supplies scales to `interactions.js`; Python never receives
pixel coordinates.

Categorical ticks are measured using their real SVG font. Geometry chooses tick density and
orientation, shortens display text with a Unicode end ellipsis, reserves the required bottom gutter,
and places the x-axis title below the tick bounds. Full labels remain in accessibility text,
tick/point popovers, Python payloads, history, and saved models. Display truncation never mutates a
category string.

## Evaluation Work and Memory

`evaluation_cache.py` retains scalar metric dictionaries. Original-model scalars persist for the
widget session; current-model scalars are cleared whenever the current revision advances. Cache
values contain floats only—never DataFrames, dense design matrices, prediction arrays, or category
strings.

`evidence.py` runs at most one cache miss and retains at most one latest pending request. A widget
runs four such lanes (`EvidenceCoordinator`), each with one job running and one waiting: the
Editor's (edit materialisation and scores), the checks', the threshold views' and the rule
comparisons', whose two refits (`rule_cost.py`) keep nothing once answered. The threshold
lane (`_threshold_evidence`) answers only `THRESHOLD_REPORTS`, so a threshold view's seconds of work
never hold up a check, and a check's simulation never holds up a threshold view. That lane keeps the
last 8 threshold bodies of the opened model's fit (`_threshold_bodies`, about 60 KB each), keyed by
the model in force, the report and its arguments, the split and the fit, so a second window's ask,
or an undo back to a model already read, computes nothing again. A refit or new rows read again,
and a new fit's first body drops the others. Identical
keys share a future; an intermediate pending revision is marked superseded. Materialization and
scoring run outside the widget mutation lock against a captured request. Evaluation frames,
weights, offsets, and the fitted design matrix are shared by identity rather than copied. Temporary
prediction arrays are reduced to scalars and released.

Every split, the training split included, is scored through the model's predictions, so the
training split matches `SuperGLM.metrics` on the same data. The fit's own statistics belong to its
fitting design, which on a discrete fit is the binned one. When the training split holds the
objects used for fitting and the fit's data guard confirms they are unchanged, reports already
given by the fit are not repeated: the weight-contract check, the custom-family prior-weight
report and `predict`'s warnings. The splits share their cached scalar dictionaries between the
metric strip and reports.

## Run Frontend Checks

From the repository root:

```bash
rtk npm run test:frontend
rtk npm run typecheck:frontend
rtk pytest tests/editor/test_editor_refit_browser.py -m browser --run-browser -q
```

Run the two browser suites as separate commands, never together in one `-n` run: run in one
process, `tests/editor` first leaves state behind that fails tests in the other file.

```bash
rtk pytest tests/test_editor_browser.py -m browser --run-browser -q
rtk pytest tests/editor -m browser --run-browser -q
```

`rtk npm run check:frontend` runs the first two together. Node tests cover pure store, action,
geometry, popover, and accessibility behavior. Python Playwright tests cover the packaged app, real
FastAPI routes, responsive viewports, focus, SVG layout, and request ordering.

## Add a Tool Mode

1. Add a button with `data-mode="inspect"`, an accessible name, and its existing-style SVG icon in
   `index.html`.
2. Add `inspect` to the `EditorMode` typedef in `api/contracts.js`.
3. Add analyst-facing popover and Help copy in the relevant `app/views/` module.
4. Handle its pointer behavior in `interactions.js`; do not add durable gesture fields to the store.
5. Add a mode-state test under `tests/editor_frontend/` and a focus/pressed-state browser case.

Run the frontend check and the focused browser test before committing.

## Add a Curve Operation

1. Add a `data-op` button to the existing SVG-adjacent selection palette in `index.html`.
2. Keep the compact SVG, and add its full action name and explanation to the popover/Help content.
3. Add the operation branch to `EditorWidget._operate()`.
4. Implement the numerical mutation through the session commit path so history and revision changes
   stay centralized.
5. Test the numerical result and revision in Python, then test the accessible name and posted
   operation in the browser.

## Add a Structural Operation

A structural operation replaces one term's spec, refits, and is one step on the same undo timeline
as the manual edits. All of them share one path, so a new one only supplies its spec builder and
its wiring:

1. Write the spec builder next to `collapse.py` and `shapes.py`. It builds a fresh replacement
   spec (never a mutated fitted copy) and returns `(spec, metadata)`, where `metadata["label"]` is
   the short text the Undo and Redo popovers show. Raise `EditorValueError` or `EditorTypeError`
   with fixed text for every refusal.
2. Register it in `staging.py`: a branch in the builder dispatch, its parameters by label in
   `_label_params`, and in `_REFIT_AT_ONCE` the step name it reports when refitted at once.
   `/stage` and `/refit_pending` then carry it; it needs no widget method or route of its own.
3. Add a `stage…` descriptor next to `stageReference` in `summary.js` and run it through
   `runStructuralChange` from `main.js`. The change is staged on `/stage` and waits, drawn on the
   chart, until Refit (`/refit_pending`, through `runStructuralRefit`) applies every waiting change
   in one fit. With Settings' "Refit after every structural change" on, the same request carries
   `refit: true`, and Python stages it and refits at once as one step that one Undo takes back.
4. Test the refit, the one pushed step and the refusals in `tests/test_editor_structure.py`, and add
   one browser case to `tests/editor/test_editor_structure_browser.py`.

The timeline is shared, so `EditorSession.undo` and `redo`, Revert and the `undo_redo` snapshot
field need no change. Undo takes the latest edit while there is one since the last step, and
otherwise swaps the step's stored state back in without refitting.

## Add an Inspector Panel

1. Add a tab and matching `role="tabpanel"` region to `index.html`, connected with `aria-controls`
   and `aria-labelledby`.
2. Add the pane name to the `inspectorPane` contract and initial view state.
3. Render and bind it from a focused module under `app/views/`.
4. Add responsive rules to `styles/panels.css`; do not create a fourth permanent workspace column.
5. Add a pure state test and a narrow-drawer browser case.

## Add a FastAPI Route

1. Add a token-guarded route in `server.py` and parse untrusted JSON fields explicitly.
2. Put authoritative mutation and locking in `EditorWidget`, not the route closure.
3. Return detached JSON-safe dictionaries; never return row-scale evaluation data.
4. Add route/auth/error coverage to `tests/test_editor.py`.
5. Call it through `api/client.js` and the action controller, not directly from a view module.

For evidence routes, echo `model_revision` and `request_sequence` on success, error, and superseded
outcomes.

## Add a Metric

1. Add the scalar property name and analyst label to `METRIC_LABELS` in `metrics.py`.
2. Populate it in the one scalar calculation path used by `EvaluationCache`.
3. Add it to the report subset only when it belongs in both live and report evidence.
4. Test original/current values, fit-artifact correctness, cache reuse, and JSON finiteness in
   `tests/test_editor_evaluation_cache.py`.
5. Add its display key to `app/metrics.js` and, if appropriate, `app/reports.js`. The browser must
   never score it.

## Add a Browser Regression Test

Use the shared fixtures under `tests/editor/`, navigate to the tokenized widget URL, and assert
visible behavior through roles, labels, and semantic data attributes. Intercept a route to control
delay or failure; coordinate through route events and DOM predicates instead of fixed sleeps.

```bash
rtk pytest tests/editor/test_editor_refit_browser.py \
  -m browser --run-browser -k descriptive_name -q
```

When behavior is pure, put the faster test in `tests/editor_frontend/` and retain only one browser
integration case.
