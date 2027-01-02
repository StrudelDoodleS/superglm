// @ts-check

import { UNSMOOTHED_HELP } from "../unsmoothed.js";

/**
 * @typedef {object} HelpEntry
 * @property {string} title
 * @property {string} body
 * @property {string} [shortcut]
 * @property {string} [guide] the check whose Reading guide the entry ends with a link to
 */

const AVERAGE_BY_EXPOSURE =
  "Set selected relativities to their exposure-weighted mean (or their unweighted mean when exposure is unavailable).";
const FOLD_CURVES_BY_EXPOSURE =
  "The fit curve (and the edited curve, once you edit) is drawn exactly as the Editor tab draws the term, so a term reads the same on both tabs. Each fold's curve is moved by a constant factor so its exposure-weighted mean log matches the fit's: folds compare on shape, and a fold's gap and correlation do not depend on that level.";

/**
 * The Help text a splice session words by rows, as its chart readouts do, in place of each
 * text that speaks of exposure; any other session reads the text as written.
 * @type {Readonly<Record<string, string>>}
 */
export const SPLICE_HELP_WORDING = Object.freeze({
  [AVERAGE_BY_EXPOSURE]:
    "Set selected relativities to their mean weighted by the rows at each value, each row counted by its weight.",
  [FOLD_CURVES_BY_EXPOSURE]:
    "The fit curve (and the edited curve, once you edit) is drawn exactly as the Editor tab draws the term, so a term reads the same on both tabs. Each fold's curve is moved by a constant factor so its mean log, weighted by rows, matches the fit's: folds compare on shape, and a fold's gap and correlation do not depend on that level.",
});

/** @type {Readonly<Record<string, string>>} */
const AS_WRITTEN = Object.freeze({});

/**
 * The wording a session's Help reads, in the drawer and in a hover popover alike: a splice's
 * (`SPLICE_HELP_WORDING`), or the text as written.
 * @param {boolean} splice @returns {Readonly<Record<string, string>>}
 */
export function helpWording(splice) {
  return splice ? SPLICE_HELP_WORDING : AS_WRITTEN;
}

/** @type {Readonly<Record<string, Readonly<HelpEntry>>>} */
export const TOOL_HELP = Object.freeze({
  select: Object.freeze({
    title: "Select",
    body:
      "Click a point or drag a box to select curve values. Shift-click selects every point from the last one clicked; Ctrl/Cmd-click adds or removes one.",
    shortcut: "V",
  }),
  move: Object.freeze({
    title: "Move",
    body: "Drag a selected point or selection to change relativity.",
    shortcut: "M",
  }),
  zoom: Object.freeze({
    title: "Zoom",
    body: "Drag a box or use the mouse wheel to zoom. In other tools, click a chart and the wheel zooms it; click "
      + "outside and the wheel scrolls the page. Ctrl or Cmd with the wheel, or a pinch, zooms at any time.",
    shortcut: "Z",
  }),
  handles: Object.freeze({
    title: "Handles",
    body: "Edit spline control handles and inspect basis contributions.",
    shortcut: "H",
  }),
  knots: Object.freeze({
    title: "Knots",
    body:
      "Drag a knot along the axis to move it, click the axis to add one, or drag one below the axis to remove it. Each change waits for Refit.",
    shortcut: "K",
  }),
  help: Object.freeze({
    title: "Help",
    body: "Open modes, gestures, shortcuts, curve operations, refits, and exporting.",
    shortcut: "?",
  }),
});

// A structural change waits for Refit unless Settings says to refit after
// every one.
const WAITS = "It waits for Refit in the top bar, or refits at once when Settings says so.";
// Settings › Keep the reference level when collapsing, on by default.
const KEEPS_REFERENCE = "With Keep the reference level on in Settings, the reference stays where it is";

// The Rules row: each icon sets a rule the fit holds, unlike the Edit row's, which move the points.
const RULE = (/** @type {string} */ title, /** @type {string} */ asks) =>
  Object.freeze({ title, body: `A rule: ${asks} It applies at the next Refit.` });
const RULE_ROW_HELP = {
  rule_increasing: RULE("Increasing", "the fit keeps the curve from falling over the selection."),
  rule_decreasing: RULE("Decreasing", "the fit keeps the curve from rising over the selection."),
  rule_convex: RULE("Convex", "the fit keeps the curve from bending downward over the selection."),
  rule_concave: RULE("Concave", "the fit keeps the curve from bending upward over the selection."),
  rule_flat: RULE("Flat (rule)", "the fit holds the curve level over every knot span the selection touches, "
    + "and it joins the term's other rules. The Structure row's Flat replaces the stretch with a flat range instead."),
  rule_falls_rises: RULE("Decreasing, then increasing", "the curve falls, then rises; the fit finds where it turns, within the selection."),
  rule_rises_falls: RULE("Increasing, then decreasing", "the curve rises, then falls; the fit finds where it turns, within the selection."),
  rule_convex_concave: RULE("Convex, then concave", "the curve bends up, then down; the fit finds where, within the selection."),
  rule_rises_flat: RULE("Increasing, then flat", "the curve rises, then stays level; the fit finds where, within the selection."),
  rule_jump: RULE("Jump", "the level may change at the one point selected, or where the fit finds within the selection."),
  rule_kink: RULE("Kink", "the slope may change at the one point selected, or where the fit finds within the selection."),
  rule_cap: RULE("Cap", "the relativity stays between a floor and a ceiling. It holds on the whole curve, whatever is "
    + "selected; it starts at the least and most the fit already reaches."),
  rule_anchor: RULE("Point anchor", "the fit holds the curve at the one point selected, at a relativity of 1. Pick its "
    + "mark to change the point or the relativity, which is measured from the curve's training average, as a cap's is. "
    + "Predictions there still move with the intercept and the other terms. If smoothing leaves a straight "
    + "line on the log scale, an anchor of 1 can flatten it. A different value near the mean input can make "
    + "the line very steep. Use Compare without rule to check the effect."),
  rule_max_step: RULE("Step limit", "the relativity changes no faster than a limit, over the selection; it starts at "
    + "the most the fit already changes."),
  rule_reach: RULE("With interactions", "every rule of the term holds with its interactions too, or none does."),
  rule_found: RULE("Found", "the fit finds the picked end, between the ends beside it. Ends at one position move together."),
  rule_pinned: RULE("Pinned", "the picked place stays where the last fit put it, or in the middle of its search."),
  rule_off: RULE("Take off", "the picked rule, jump or kink comes off. Delete does the same."),
  rule_cost: Object.freeze({ title: "Compare without rule", body: "Refit twice in private, with this rule and without it, and compare the fits and their predictions. Your model stays as it is." }),
  rule_copy: Object.freeze({ title: "Copy Python", body: "Copy the term's declaration, as Python. Ctrl or Cmd+C does the same while a rule is picked." })
};


/** @type {Readonly<Record<string, Readonly<HelpEntry>>>} */
export const OPERATION_HELP = Object.freeze({
  ...RULE_ROW_HELP,
  shift_up: Object.freeze({
    title: "Increase selection",
    body: "Increase selected relativities by 5%. On a curve that adds an amount, raise the "
      + "selected points by 5% of an average row's value.",
  }),
  shift_down: Object.freeze({
    title: "Decrease selection",
    body: "Decrease selected relativities by 5%. On a curve that adds an amount, lower the "
      + "selected points by 5% of an average row's value.",
  }),
  smooth: Object.freeze({
    title: "Smooth selection",
    body: "Reduce local variation across the selected relativities.",
  }),
  linearise: Object.freeze({
    title: "Straighten selection",
    body: "Interpolate the selected relativities between their first and last points.",
  }),
  increasing: Object.freeze({
    title: "Make increasing",
    body: "Hold the highest value so far until the curve passes it, so the selection never falls. "
      + "It starts from the first selected point, so it can leave a step at an edge.",
  }),
  decreasing: Object.freeze({
    title: "Make decreasing",
    body: "Hold the lowest value so far until the curve drops below it, so the selection never rises. "
      + "It starts from the first selected point, so it can leave a step at an edge.",
  }),
  level_left: Object.freeze({
    title: "Level from left",
    body: "Set selected relativities to the leftmost selected value.",
  }),
  average: Object.freeze({
    title: "Average selection",
    body: AVERAGE_BY_EXPOSURE,
  }),
  level_right: Object.freeze({
    title: "Level from right",
    body: "Set selected relativities to the rightmost selected value.",
  }),
  snap_highest: Object.freeze({
    title: "Snap to highest",
    body: "Set selected relativities to the highest selected value.",
  }),
  snap_lowest: Object.freeze({
    title: "Snap to lowest",
    body: "Set selected relativities to the lowest selected value.",
  }),
  collapse_levels: Object.freeze({
    title: "Collapse",
    body: `Combine the selected levels into one group. ${WAITS} ${KEEPS_REFERENCE}, and a group that takes it in becomes the reference.`,
  }),
  ungroup_levels: Object.freeze({
    title: "Ungroup",
    body: `Separate the selected grouped levels. ${WAITS} ${KEEPS_REFERENCE}, and a reference group follows the levels that stay in it.`,
  }),
  make_special: Object.freeze({
    title: "Make special",
    body: `Take the selected levels of an ordered term off its curve, each with an estimate of its own, as specials= declares. ${WAITS} The reference stays on the curve. Export a structure to make the same levels special in code.`,
  }),
  return_to_curve: Object.freeze({
    title: "Back on the curve",
    body: `Put the selected special levels back on the curve, in their place. ${WAITS} A level declared special in the term's code has no place on the curve; change the declaration instead.`,
  }),
  set_reference: Object.freeze({
    title: "Set reference",
    body:
      `Pin the selected level as the reference (relativity 1.00). ${WAITS} Predictions stay the same unless a selection penalty is on. Unseen levels rated at the reference move with it.`,
  }),
  shape_flat: Object.freeze({
    title: "Flat",
    body: `Make the selected range a flat shaped range; the rest of the curve stays smooth. The Rules row's Flat sets a rule instead. ${WAITS} Undo takes it back.`,
  }),
  shape_line: Object.freeze({
    title: "Line",
    body:
      `Make the selected range a straight line; the rest of the curve stays smooth. ${WAITS} Undo takes it back.`,
  }),
  shape_quadratic: Object.freeze({
    title: "Quadratic",
    body:
      `Make the selected range a quadratic; the rest of the curve stays smooth. ${WAITS} Undo takes it back.`,
  }),
  shape_cubic: Object.freeze({
    title: "Cubic",
    body: `Make the selected range a cubic; the rest of the curve stays smooth. ${WAITS} Undo takes it back.`,
  }),
});

/** @type {Readonly<Record<string, Readonly<HelpEntry>>>} */
export const STRUCTURE_HELP = Object.freeze({
  refit_pending: Object.freeze({
    title: "Refit",
    body: "Apply every waiting change in one fit. It runs in the background, with a pill that stops it. Hand edits on terms whose structure did not change are kept. Undo brings the changes back as waiting.",
    shortcut: "R",
  }),
  revert_to_original: Object.freeze({
    title: "Revert to original model",
    body: "Go back to the model the editor was opened with. Undo brings back everything it cleared.",
  }),
  refresh_from_python: Object.freeze({
    title: "Refresh from Python",
    body: "Re-read the Python session after changing it in the notebook.",
  }),
  rule_kept: Object.freeze({
    title: "Shape rule",
    body: "The fit enforces this rule, and edits keep to it: after each edit the curve moves to "
      + "the nearest curve the rule allows, which is the curve the model takes.",
  }),
  rule_fit: Object.freeze({
    title: "Shape rule",
    body: "The fit enforces this rule. Hand edits are not held to it, so check the curve after "
      + "an edit.",
  }),
  rule_postfit: Object.freeze({
    title: "Shape rule",
    body: "The fit repairs the curve to this rule after fitting. Hand edits are not held to it, "
      + "so check the curve after an edit.",
  }),
  new_levels: Object.freeze({
    title: "New levels →",
    body: "Where levels the fit never saw go when the model predicts. Refuse stops the "
      + "prediction with an error. Reference rates them at the reference level, relativity "
      + "1.00. A group gives them that group's relativity, with a warning naming them. "
      + "Nothing refits, and Undo takes the choice back. The Structure (JSON) export keeps it.",
  }),
});

/**
 * What each shape rule asks of the curve, for its bracket on the chart.
 * @type {Readonly<Record<string, string>>}
 */
export const RULE_HELP = Object.freeze({
  increasing: "The fit keeps the curve from falling here.",
  decreasing: "The fit keeps the curve from rising here.",
  convex: "The fit keeps the curve from bending downward here, on the log scale.",
  concave: "The fit keeps the curve from bending upward here, on the log scale.",
  flat: "The fit keeps the curve level here.",
  cap: "The fit keeps the relativity between these two values.",
  max_step: "The fit keeps the relativity from changing faster than this.",
  anchor: "The fit holds the curve at this point and relativity.",
});

// Every check's Help ends with what orange means and which rows a check reads.
const CHECKS_END = "Orange marks a check with something outside its band. Checks read the validation rows, "
  + "else the training rows. On validation rows the band allows for the uncertainty in the fitted parameters, "
  + "unless its split line says they are taken as exact; on the training rows it takes them as exact, so a "
  + "validation split is the sharper test. On validation rows a flag also shows estimates too noisy for the "
  + "rows they were fitted on.";
// And how to zoom it, with the Editor chart's gestures.
const CHECK_ZOOM = "Click the chart and the wheel zooms it; click outside and the wheel scrolls the page. Ctrl or "
  + "Cmd with the wheel, or a pinch, zooms at any time. Shift and drag: zoom to a box. Drag: pan. Double-click or "
  + "Home: reset.";

// And where its reading guide is.
const GUIDE_END = "Reading guide shows each shape the plot can take and what it says about the model.";

/**
 * Each check's Help, under its list label, ending with its Reading guide: a sentence in the
 * popover, and in the Help pane a link that opens the guide.
 * @type {Readonly<Record<string, Readonly<HelpEntry>>>}
 */
export const CHECK_HELP = Object.freeze(Object.fromEntries(Object.entries({
  check_qq: Object.freeze({
    title: "Q-Q plot",
    body: "Each point is a sorted quantile residual against the value it would have if each row's predicted "
      + "distribution were right. The band holds for every point at once, so a point outside is evidence that "
      + "the model misses these rows. A curve above the band at the top end means larger values come more often "
      + "than the model allows. Band: equal local levels (Aldor-Noiman et al. 2013; Weine, McPeek and Abney "
      + `2023). ${CHECKS_END} ${CHECK_ZOOM}`,
  }),
  check_pit: Object.freeze({
    title: "PIT histogram",
    body: "Each observed value is placed at its own predicted distribution's cumulative probability, and the 20 "
      + "bars count them. A model that fits gives flat bars. A hump means its predicted distributions are too "
      + "wide, a U too narrow, a slope a shifted Mean, and one end alone a tail. The band holds for all 20 bars "
      + `at once. ${CHECKS_END} ${CHECK_ZOOM}`,
  }),
  check_ae: Object.freeze({
    title: "Actual over expected",
    body: "Observed total over predicted total, for each band of predicted Mean and each group of every input. "
      + "1 is on target. Each interval comes from the predicted distribution's own variance, and all of them "
      + "hold at once, so a group outside its interval is evidence; those groups are listed under the plot. A "
      + "group of few rows can land far above 1 by chance, so its interval reaches further down than up. With "
      + "more inputs than the frame holds, the view runs past its foot, which fades; clicked, the wheel scrolls "
      + `it, and Ctrl or Cmd with the wheel zooms it. ${CHECKS_END} ${CHECK_ZOOM}`,
  }),
  check_calibration: Object.freeze({
    title: "Quantile calibration",
    body: "For each predicted quantile, the share of rows above it against the share that should be. The 99% "
      + "quantile should be exceeded by 1% of rows. The band is exact binomial and holds for all 11 quantiles "
      + `at once. ${CHECKS_END} ${CHECK_ZOOM}`,
  }),
  check_residuals: Object.freeze({
    title: "Residuals by input",
    body: "The mean, SD and skewness of the quantile residuals in each bin of the predicted Mean and of each "
      + "input. A model that fits gives 0, 1 and 0, and each band is where it keeps every bin of the plot at "
      + "once. A Mean row off 0 points at that input's Mean curve, an SD row off 1 at its CV or Overdispersion "
      + "curve, and skewness off 0 in every bin at the family. A bin with fewer than 8 rows has no SD or "
      + "skewness band. Bands: the exact null of a normal sample's mean and SD, and D'Agostino's transform of its "
      + `skewness (D'Agostino, Belanger and D'Agostino 1990). ${CHECKS_END}`,
  }),
  check_residual_map: Object.freeze({
    title: "Residual map",
    body: "The mean quantile residual in each cell of a grid of two inputs, standardised as z = mean × √rows, "
      + "which a model that fits keeps standard normal. The colour's deepest step starts at the band, which "
      + "holds for every cell at once, so a cell outside shows without the highlight. A patch in one corner "
      + "suggests the two inputs act together where the model has no interaction; stripes along one axis "
      + `point at that input's own curve. Across and Up pick the inputs. ${CHECKS_END}`,
  }),
  check_worm: Object.freeze({
    title: "Worm plot",
    body: "A detrended Q-Q plot for each group of an input: each point is a sorted residual's distance from "
      + "its expected value, so a model that fits keeps every point near 0, inside its panel's band, which "
      + "holds for the whole panel at once. A slope, a U or an S in one panel says the distribution's shape is "
      + "wrong in that group. The table gives each group's Q-statistics. Worm plots: van Buuren and Fredriks "
      + `(2001); Q-statistics: Royston and Wright (2000). ${CHECKS_END}`,
  }),
  check_mean: Object.freeze({
    title: "Mean reliability",
    body: "The rows sorted by predicted Mean and grouped into steps that only rise, each step's actual Mean against "
      + "its predicted Mean; on the diagonal, predictions come true. The band holds for the whole staircase at once, "
      + "so a step outside is evidence. The corner splits the score into miscalibration (MCB), discrimination (DSC) "
      + "and uncertainty (UNC); MCB above its luck line is a note, never a flag. A step with no events sits in a "
      + "strip below the axis. Steps: Dimitriadis, Gneiting and Jordan (2021); Gneiting and Resin (2023). "
      + `${CHECKS_END} ${CHECK_ZOOM}`,
  }),
  check_exceedance: Object.freeze({
    title: "Exceedance reliability",
    body: "The same staircase for the chance of a value at least a threshold: each step's share of rows at least "
      + "the threshold against its predicted chance. The threshold is on the model's own response scale: for a "
      + "count, at least 2 matches Python's above=1; for a rate such as events per year, at least 2 means two per "
      + "year, not two events. The corner splits the Brier score into MCB, DSC and UNC. The "
      + "threshold is typed or picked when the graph is added, and changed in its header; each threshold is its own "
      + `graph. ${CHECKS_END}`,
  }),
  check_compare: Object.freeze({
    title: "Edit against fit",
    body: "The current model against the original, cut-off by cut-off: each model's score at every "
      + "cut-off, and below, original minus current with a band that holds for every cut-off at once. Above zero these rows "
      + "prefer the current model. The card says which side these rows prefer and by how much, ± its standard error: a cost "
      + "on these rows, never a verdict, and never orange. Mode switches to a quantile, or to By threshold: each "
      + "model's Brier score at every threshold, computed when you choose it; the CRPS gap and its ± come from the row "
      + "scores, which the curves' areas only approximate. Split the gap by "
      + "gives the difference in each group of a column. It reads the validation rows, else the training rows, the "
      + "ones the model was fitted on; validation rows are the fairer test.",
  }),
  check_threshold_calibration: Object.freeze({
    title: "Calibration by threshold",
    body: "Each threshold asks every row whether its value is at most that threshold. The line is the model's "
      + "miscalibration (MCB) at each threshold, against the dashed luck line, the most a model whose distribution is "
      + "right reaches by chance, for the whole curve at once. Against the luck line, the first reading, draws MCB as "
      + "a multiple of the luck line on a log scale, the line flat at 1, so every threshold is read on its own chance "
      + "and a miss among small amounts shows as clearly as one among large. Where the score is lost draws "
      + "threshold × MCB beside the luck line, so the curve is high where the total comes from. The card says the "
      + "lowest and highest threshold where MCB is above the luck line, and what share of the rows' values lie "
      + "between them, gaps included. "
      + "Amounts are drawn on a log axis, and where some outcomes are 0 "
      + "on a log scale of s + threshold from 0, s the first positive threshold; counts as bars at 0, 1, 2, … "
      + "events, or as a line on a log scale of 1 + threshold, from 0, where they are read at 200 thresholds. The corner "
      + "splits the CRPS on the thresholds into MCB, DSC and UNC, CRPS = MCB − DSC + UNC, and gives the CRPS from the "
      + "row scores beside it; below it, the MCB the luck line reads, against its luck with p. It reads every row at each "
      + "count, or at 200 thresholds for an amount and for a count under weights other than 1 or past 2,048 counts, "
      + "so it is computed only when you open it, and it reads the current model. Thresholds: Gneiting "
      + "and Resin (2023); the luck line: Myllymäki et al. (2017).",
  }),
}).map(([check, entry]) => [check, Object.freeze({ ...entry, body: `${entry.body} ${GUIDE_END}`, guide: check })])));

/** @type {Readonly<Record<string, Readonly<HelpEntry>>>} */
export const CONTROL_HELP = Object.freeze({
  level: Object.freeze({
    title: "Level selected values",
    body: "Choose a reference value or average for the selected relativities.",
  }),
  snap: Object.freeze({
    title: "Snap selected values",
    body: "Set selected relativities to their highest or lowest selected value.",
  }),
  new_window: Object.freeze({
    title: "Open in new window",
    body: "Show this view in a second browser window, for another monitor. It follows every change made here.",
  }),
  compare_original: Object.freeze({
    title: "Compare with the original",
    body: "Draws the original in grey beside the current model in blue, on every check. "
      + "It changes only what is drawn.",
  }),
  highlight_outside: Object.freeze({
    title: "Highlight outside the band",
    body: "Colours the points, bars and groups that lie outside their band. The count on each card is the same "
      + "either way.",
  }),
  highlight_above_luck: Object.freeze({
    title: "Highlight above the luck line",
    body: "Colours the thresholds whose miscalibration is above the luck line. The card reads the same either way.",
  }),
  band: Object.freeze({
    title: "Band",
    body: "A model that fits keeps the whole plot inside, about 19 times in 20. Outside is evidence of a miss; "
      + "it does not say whether the miss matters.",
  }),
  // Splice help entries use the editor's part names rather than internal piece keys.
  splice_threshold: Object.freeze({
    title: "Threshold",
    body: "A splice joins two laws at this value: one for values up to the threshold and one for values above the threshold. "
      + "Above gives the share of rows above the threshold, each row counted by its weight: a row of weight 3 counts as three rows. "
      + "Fitted is the chance of passing the threshold from its own model (split method); From values up to it is what the "
      + "model for values up to the threshold puts above it (layer method). An arrow gives the share as edited, and a dash while it "
      + "cannot be read for the edits in force. The card shows the fitted tail shape and its 95% band. If the shape is at a limit of its "
      + "range on every row above the threshold, the card names the limit and omits the band. If only some rows reach a limit, "
      + "the card warns that the band may be unreliable. It also omits the band if the fit above the threshold stopped at or near a limit "
      + "without converging. The threshold is read-only here.",
  }),
  // Titles match PIECE_NAMES in splice/summary.py with "the threshold" in place of the number.
  splice_body: Object.freeze({
    title: "Values up to the threshold",
    body: "The law for values up to the threshold. Its terms are edited as in any distributional "
      + "model. In the split method it is fitted to values up to the threshold alone, so an edit here leaves the chance of "
      + "passing the threshold unchanged. In the layer method it is fitted to every row and sets that chance itself, so an edit "
      + "here moves it and the threshold card shows the move.",
  }),
  splice_exceedance: Object.freeze({
    title: "Chance of passing the threshold",
    body: "The chance that a row's value lies above the threshold, fitted on every row (split method only) as a "
      + "binomial model. Its curves read as any binomial model's on its link, and the axis names which: on a "
      + "logit link a relativity of the odds, on a log link a relativity of the chance itself, on an identity "
      + "link the amount added to the chance, and on any other link the effect on that link's scale. An edit "
      + "here moves that chance and nothing else.",
  }),
  splice_tail: Object.freeze({
    title: "Values above the threshold",
    body: "The law of the excess over the threshold, a generalised Pareto. Its Scale terms are edited as any term. "
      + "Its Shape is shown locked, with its 95% band, and is not edited here.",
  }),
  splice_layer: Object.freeze({
    title: "Layer",
    body: "A layer runs from a start to an end. A row's value inside it is the part of the value between the two: "
      + "nothing below the start, at most the end minus the start. Explain gives each row's expected value "
      + "inside the layer, and over the split the observed total against the expected one. The boxes take "
      + "numbers only.",
  }),
  reading_guide: Object.freeze({
    title: "Reading guide",
    body: "Opens this check's guide beside the plot: what its band means, each shape the plot can take, and what "
      + "that says about the model. It opens only from here or from the check's Help.",
  }),
});

/**
 * @typedef {object} HelpSection
 * @property {string} title
 * @property {readonly string[]} [keys]
 * @property {readonly string[]} [items]
 */

/** @type {readonly Readonly<HelpSection>[]} */
export const HELP_SECTIONS = Object.freeze([
  Object.freeze({
    title: "Modes",
    keys: Object.freeze(["select", "move", "zoom", "handles", "knots"]),
  }),
  Object.freeze({
    title: "Selecting points",
    items: Object.freeze([
      "Click a point to select it. Shift-click another to select every point between the two by position along the axis, whatever their heights.",
      "Ctrl/Cmd-click adds or removes one point, on any term. The point clicked last, with or without Ctrl/Cmd, is where the next Shift-click starts.",
      "A click on the curve between points selects the nearest point; a click on empty space changes nothing.",
      "Drag a box to select the points inside it. Shift-drag pans instead.",
    ]),
  }),
  Object.freeze({
    title: "Selection operations",
    keys: Object.freeze(Object.keys(OPERATION_HELP)),
  }),
  Object.freeze({
    title: "Shaped ranges",
    items: Object.freeze([
      "Select points or bands on a spline term, then choose Flat, Line, Quadratic or Cubic. The range runs from the first selected point to the last, gaps included, and is pinned to the shape fitted to the data across it at the next Refit; the rest of the term stays the fitted smooth.",
      "At each edge the curve leaves the shape along its slope (Tangent). The toggle beside the shape icons chooses Corner instead, where the slope may change at the edge. Select all, then a shape, for one polynomial over the whole axis.",
      "Flat fits a level. To hold the curve at its value at a range's edge instead of fitting a level, use Level from left or Level from right. That is an edit, not a refit.",
      "A new range paints over the ranges it overlaps: one it covers goes, one it overlaps at an end keeps the part outside it, and one it falls inside is split in two. Each part keeps its shape. One selected right beside a range meets it. Undo takes back the latest shape.",
      "A P-spline or natural spline term becomes a B-spline with a derivative penalty so its penalty can skip the shaped range; a natural spline's ends are then no longer held straight.",
    ]),
  }),
  Object.freeze({
    title: "Knots",
    items: Object.freeze([
      "Small ticks under the x-axis mark a spline term's knots in every mode. The Knots tool (K) turns them into diamonds on the axis that you can move.",
      "Drag a knot along the axis to move it. It may pass its neighbours; one dropped too close to another settles on the nearest free spot.",
      "Click the axis where the dashed diamond shows to add a knot there. Drag a knot below the axis, onto Drop here to remove the knot, to remove it. A spline keeps at least one knot.",
      "Click a knot to select it. The arrow keys nudge it one step, ten with Shift; Delete removes it and Escape lets it go.",
      "While a knot is dragged, or a knot change waits, the spline's basis functions show as bumps in a band along the bottom of the plot. The ones the change reshapes are in colour, the rest faint. Each knot is shared by a few neighbouring functions, so moving one reshapes only the curve near it.",
      "The count and Placed by above the chart place every knot again by a rule: even spacing, quantiles of the values, quantiles of the rows, or tempered quantiles, which weight each value by its row count to the power alpha. Knots you placed by hand are dropped; Undo brings them back. Reset knots goes back to the knots declared in code.",
      "Kind above the chart rebuilds the spline as another kind and keeps its knots. A P-spline penalises the differences between neighbouring coefficients; a B-spline penalises the curve's bending itself; a cubic regression spline and a natural spline are cubic and held straight at each end of the data. A P-spline or B-spline takes the degree declared in code. A cardinal cubic regression spline declared in code is named there, but cannot be chosen.",
      "Shrink adds a second penalty, on the term's straight-line part, so the fit can shrink the term towards a straight line and, where the data do not support it, out of the model. It is off where the term cannot take it, such as a natural spline or a term with shaped ranges; hovering it says why. A Kind or Shrink change waits for Refit like a knot change, and Undo takes it back.",
      "Each change waits for Refit, or refits at once when Settings says so. The knots it places are amber, and the knots it moves or removes stay as grey ghosts until Refit. Hand edits on the term are dropped by the refit, as for every structural change; Undo brings them back.",
      "On a P-spline (kind=\"ps\"), moved knots switch the term to the general P-spline penalty, which measures wiggliness on unevenly spaced knots, so the smoothing stays sound.",
      "An ordered term takes at most one knot fewer than the levels on its curve, and its knots can sit between levels. The tool is off where a term's knots cannot change; hovering it says why.",
    ]),
  }),
  Object.freeze({
    title: "Ordered splines",
    items: Object.freeze([
      "An ordered categorical fitted with a spline is drawn as its spline, with a dot on each level. Special levels are separate dots.",
      "Handles edit it like a numeric spline: each handle is one spline coefficient, and moving it shifts every level by the spline's change there, so a level edited on its own keeps its offset from the spline and a handle can sit off the curve. Special levels do not move. Contrib and Build show the spline's basis.",
      "Handles are off while levels are grouped or a band is shaped; the Handles tool says which.",
    ]),
  }),
  Object.freeze({
    title: "Unsmoothed line",
    items: Object.freeze([
      `The Unsmoothed icon above the chart, on a spline term: ${UNSMOOTHED_HELP}`,
      "It stays on as you move between terms. Each term's line is fitted the first time it shows; the icon is busy meanwhile, and the editor stays free. Hand edits keep the line; a refit fits it again.",
      "On an ordered term, Free levels draws each level fitted free, joined by a line: one button for the diamonds and the line. A level with no free value leaves a gap in the line.",
      "A spline whose rows cannot pin down every basis function without smoothing, as across a gap in the data, gets no line: the icon stays on, and its hover text says why.",
      "The line widens the chart's range by at most the curve's own range on each side; past that it runs off the plot.",
    ]),
  }),
  Object.freeze({
    title: "Smoothing",
    items: Object.freeze([
      "Summary's Smoothing panel shows the current term's fitted λ, the strength of its smoothing penalty, and its EDF. A larger λ gives a smoother curve; 0 takes the penalty off.",
      "Type a λ and press Enter, and it waits for Refit with the other changes. On a model whose smoothing was estimated, Mode holds the λ (Fixed) or estimates it again at each Refit (Auto).",
      "A term with several penalties lists each under Penalty components: Wiggle acts on the curve's bends, and Shrinkage on the straight line that leaves free, so together they can take the term out.",
    ]),
  }),
  Object.freeze({
    title: "Rating table",
    items: Object.freeze([
      "The Chart / Table switch above the chart shows the current term's block of the Excel rating table instead of its curve, with the workbook's number formats and note. It is built by the same code as the export, on the training data, and follows every edit.",
      "Interactions are not shown. A model the export refuses shows the reason instead of a table.",
      "In a SuperLSS session the table is the term's block for its own parameter, and the note says what its factors multiply: the Mean, the CV, σ above its floor (log-normal) or overdispersion (1/θ). A parameter the export leaves out shows its reason; the other parameters keep their tables.",
    ]),
  }),
  Object.freeze({
    title: "Features",
    items: Object.freeze([
      "Type in the search box to filter the feature list; Enter opens the first match and Escape clears the search.",
      "Arrow keys step between features; Enter or a click opens one. The toggle collapses the list to a strip.",
      "Click a heading to collapse or expand its terms. A collapsed heading shows how many terms it holds and how many are waiting for refit. Search looks inside collapsed headings, and opening a term expands the headings above it.",
    ]),
  }),
  Object.freeze({
    title: "SuperLSS models",
    items: Object.freeze([
      "The editor opens every SuperGLM, whatever its family and link, and every SuperLSS family except Dirichlet, whose response is a set of shares, and Multinomial, whose response is one of several classes.",
      "A curve shows what the term's link makes of it. On a log link it is a relativity, the factor the term multiplies by, and 1.00 is no effect; on a logit link it is the relativity of the odds. On an identity link it is the amount the term adds, in the parameter's units, and on any other link (inverse, probit, cloglog, square root, a power or a bounded link) the effect on the link scale; on both, 0 is no effect, and the axis label names which. On a curve of added effects, Increase and Decrease move the selection by 5% of the linear predictor on an average training row.",
      "A SuperLSS model has more than one curve per feature. The feature list groups them by the parameter they describe: the mean, or the parameter the family leads with (blue), and the others, such as the CV or overdispersion (orange). The CV is the coefficient of variation, standard deviation ÷ mean; overdispersion is 1/θ, where variance = mean + mean²/θ. A feature that acts in both appears in both groups, with a small curve of its effect on each row.",
      "On their usual links the log-normal, gamma, negative binomial and Tweedie draw every curve as a relativity: the factor the feature multiplies its parameter by, and 1.00 is no effect. A mean curve is the relativity of the mean; a CV curve (gamma) is the relativity of the CV; a log-normal scale curve is the relativity of σ above its floor; an overdispersion curve (negative binomial) is the relativity of the overdispersion 1/θ, so it rises where overdispersion rises; a Tweedie dispersion curve is the relativity of the dispersion. Moving a point sets the relativity to the value you drag to. No curve is read at a reference row, so editing one curve never moves another, and Cross-validation draws these same values.",
      "On a CV or overdispersion curve, Increase and Decrease move the selected points by about 5% of the value shown, and Make increasing, Make decreasing and the snaps act on the curve as drawn: on an overdispersion curve, Increase raises overdispersion.",
      "Refit keeps the hand edits made in this session and those saved with the model on terms that are not restructured. For a model saved by an earlier version without its edited curves, Refit estimates those terms again from the data.",
      "History marks each step with the parameter it acted in. Undo, Redo, Revert and Refit cover both parameters in one history.",
      "Validation scores each split by log score, CRPS and actual over expected. Pass a cross_validate() result to edit(model, cv=result) to score the same model across folds in Cross-validation, where every mean, CV and overdispersion curve has its relativities by fold, listed under its parameter's heading with the mean curves first. Each chart's heading names its parameter and what the curve is a relativity of, for example 'Area · CV · relativity of the CV'; higher means more variation on every CV and overdispersion curve. The in-force curve is the one the Editor tab draws, value for value. Validation shows a change (Δ) only once you have edited the model, and leaves out the CRPS for a family with none. Final fit runs from Cross-validation as well.",
      "A term with a shape rule declared with constraint=Constraint.fit names it in the term bar, such as 'rule increasing'. Edits keep to the rule on every parameter: after each drag, handle move or menu action the curve moves to the nearest curve the rule allows, which is the curve the model takes, and Undo puts back the curve before the edit. An edit the rule takes back entirely records nothing and says why. On a term with levels, the base stays unless the edit moves it, and on a categorical term so do the other levels an edit does not touch; an edit of the base moves only the levels its rule makes give way. On an ordered term the levels an edit does not touch follow the nearest smooth curve. An overdispersion term names its rule on 1/θ, the curve it draws.",
      "Shaped ranges work on SuperLSS spline terms as on any other, except a term with a shape rule. Special levels, the Unsmoothed line and new-level choices are off. Free levels draws each level's free estimate and its interval, for the parameter in view, and fills none of the diamonds in.",
      "The coefficient summary and the Structure export are off too. Their hover text says why. Export an edited SuperLSS model as joblib, which keeps its history.",
    ]),
  }),
  Object.freeze({
    title: "Distribution panel",
    items: Object.freeze([
      "Under a SuperLSS chart, the distribution panel draws the distribution of the response at each value or level of the feature, with every other feature fixed at the reference row its caption names: a numeric feature at its median, any other at its most frequent level, and every offset at zero. A categorical feature shows its 12 levels with the greatest total weight, and the caption says when there are more.",
      "The panel draws every SuperLSS family with a distribution function. A response that can be negative, such as the normal's, is drawn on a linear amount axis, and the others on a log axis. A count model, and a family without a distribution function, show a sentence saying so in place of the chart; the rest of the editor works. Where a row's amounts are too large or too small to compute, the panel says so; for a family other than the log-normal (mean form), gamma and Tweedie it leaves that row out and draws the others.",
      "The line marks an amount or a percentile. Drag it, use the slider, or type in its box: an amount such as 25k, €25,000 or 1.5m, or a percentile such as 99.5th or 1 in 200. Each row then reads the chance of a value above the amount, or the amount at the percentile.",
      "A comma is always a thousands separator, so 1,5m reads as 15,000,000. Write a decimal with a point, as in 1.5m.",
      "When the line cannot be drawn where you asked, a note under it says why. An amount off the amount axis is drawn at the axis edge and the readouts keep your amount; a gamma CV above 20 is drawn at 20, the largest the panel computes.",
      "Under the ridges, a density fan shows the same distributions across the feature: the shading is how likely each amount is within each value or level, blue below the line and orange beyond it, with a line for the mean and one for the median.",
      "A chance of one half or more is always written as a percentage, even with 1 in N chosen, since 1 in 1.0 says nothing. Where the room for a heading beside a plot is too narrow, the heading is left out.",
      "A Tweedie row has a chance of exactly zero, written under each row's readout. The ridges and the shading draw only the amounts above zero, and a percentile inside that chance reads 0.",
      "While you drag a curve of a log-normal (mean form), gamma or Tweedie model on its usual links, the panel previews the new distributions in the browser; when you let go, it redraws from the edited model. Every other family redraws once, when you let go.",
    ]),
  }),
  Object.freeze({
    title: "Explain tab",
    items: Object.freeze([
      "The Explain tab shows what moves predictions for up to eight rows, with every offset set to zero. A SuperGLM shows a waterfall of the steps to the selected row's mean and a table of each row's mean with its 95% uncertainty range (for the mean; one outcome can fall outside it); if the model was saved without training rows, open the editor with train_data=(X, y). A SuperLSS draws the predicted distribution for every family with a distribution function and lists the steps in a table; for a family without one, a note takes their place under the rows. A Splice draws its spliced distribution with no steps. The tab updates when an edit lands, never during a drag.",
      "Row A starts at the reference row: the training median of each numeric or date column and the commonest fitted level of each level column. Each column is chosen on its own, so the row need not look like any real row. It is a starting row, not a category's base level (the level a fit measures the others against). The plus button adds a random training row, up to eight; each row keeps its letter and colour until removed. Click a row's letter, or work in its inputs, to select it; the row's icons fill it with a random training row, reset it to the reference row, copy it to compare, or remove it. At eight rows, add and copy are off.",
      "A number outside the training range is accepted and its box turns orange: the model has no data there and extrapolates. Hover the box to see the range.",
      "Steps explain the selected row using model.explain(), largest first (by the first parameter on a SuperLSS): each feature moves alone from its starting value to the row's value. A step is a multiplier (×) of the parameter on a log link (or of overdispersion 1/θ on a negative binomial's log link), of the part above the floor on a floored log link, or of the odds on a logit link; on an identity link it is an amount added (+ or −), and on any other link an amount added on the link scale. The steps add up on the link scale from the start to the end. Where two features interact, what they add only together gets its own step, extra from both (striped in the waterfall), straight after the later of the two.",
      "With two or more rows, Start from chooses whether steps begin at the first row (usually A) or at the reference row. Choosing the first row makes it the reference of the explanation, so each feature moves directly away from it; with an interaction, this splits the same total differently from subtracting two explanations from the reference row. The first row itself always starts from the reference row.",
      "Held in a step's grey line (with the parameter name when a SuperLSS moves more than one) marks a term edited by hand or fitted with a shape rule. A step the training rows do not settle reads 'not settled by the training rows' in place of a figure.",
      "After an edit or a Refit, a single row is shown beside the original model (the model the editor was opened with), drawn in grey on a SuperLSS, and any step or end value that changed shows what it was.",
      "For a SuperLSS amount family, the upper plot shows how likely each amount is (density) and the lower plot shows the chance of an amount above each value, down to 1 in 10,000. The selected row is filled, with a dot at its median and a diamond at its mean. The line is shared with the distribution panel: click or drag on the plots, or type a number in its box.",
      "The table lists each row you compare. For a SuperGLM it shows the mean and its 95% range; two rows are followed by their ratio, or by their difference when the steps add. For a SuperLSS amount family it shows the mean, median, 90th, 99th and 99.5th percentiles, the chance above (or amount at) the line, and the CV (or SD on a linear axis); a log-normal's CV is the CV of the amount, whereas the steps' σ column is the standard deviation of the log amount multiplied above its floor. A line at one of those percentiles adds no second column; written as 1 in N, the line's column is headed 1 in N. A dash marks a figure the family does not give, one that could not be computed, or a row with no distribution to draw. Two rows are followed by the ratio of the second to the first.",
      "A Tweedie model has a chance of exactly zero, shown in the table. The upper plot draws the density among amounts above zero (area 1, with dot and diamond at the non-zero median and mean); the lower plot shows the chance for the whole distribution, starting at the chance above zero. Any parameter with no inputs, such as a constant Tweedie power, has no column in the steps.",
      "A SuperLSS count model (such as a negative binomial) draws bars per count on a log chance scale, grouping counts into equal-width ranges past 12 (leaving out at most 1 in 10,000 at each end). Its table shows the mean, the chances of 0 and of 1, 2 and 3 or more, and any other parameters (such as overdispersion 1/θ).",
      "The tab fits one screen with a few rows; with more, the page scrolls so the plots keep a readable height.",
    ]),
  }),
  Object.freeze({
    title: "Summary",
    items: Object.freeze([
      "The search box at the top of Summary keeps the terms and levels whose names contain the text, ignoring case, and counts what it found. Escape clears it. The full summary below the table is not searched.",
      "All, Edited and Waiting show every term, the terms with hand edits, or the terms with changes waiting for refit.",
      "Summary follows the chart: the chart's term opens and scrolls into view, and the others fold to one line with their kind, EDF and any changes waiting for refit. A spline's line also shows the p-value of its whole-term test; a categorical term has no whole-term test, so its line shows none. Open any term from its line until the chart shows another; a search opens every term it finds.",
    ]),
  }),
  Object.freeze({
    title: "Model structure",
    keys: Object.freeze(Object.keys(STRUCTURE_HELP)),
  }),
  Object.freeze({
    title: "Navigation",
    items: Object.freeze([
      "Ctrl or Cmd with the mouse wheel, or a pinch: zoom",
      "Click a chart and the wheel zooms it; click outside and the wheel scrolls the page",
      "Shift-drag or middle-drag: pan",
      "Home: reset zoom",
    ]),
  }),
  Object.freeze({
    title: "Undo, Redo and Revert",
    items: Object.freeze([
      "Undo and Redo walk one history of edits and structural steps, in the order made, whichever term is shown. Their popovers name what they would undo or redo.",
      "Undoing a step brings back the model, curves, edits and selection from before it, without refitting.",
      "Undo takes back a waiting change without refitting. Undo after a Refit brings its changes back as waiting.",
      "Ctrl/Cmd+Z: undo",
      "Ctrl/Cmd+Shift+Z or Ctrl+Y: redo",
      "Revert to original model is one more step: Undo brings back everything it cleared.",
      "History, in the inspector, lists the session newest first: the changes waiting for refit, then the applied ones. Undo takes the entry marked Undo takes this; the muted entries under Undone are what Redo would put back.",
      "Each step has a short id and the time it was made. The pencil adds a note saying why; notes are saved with the exported Python model.",
    ]),
  }),
  Object.freeze({
    title: "Theme",
    items: Object.freeze([
      "The DAY / NIGHT switch in the application bar sets the theme. Until you flip it, the editor follows the browser's light or dark setting, which inside a notebook is not always the notebook's own.",
      "A flipped switch keeps its theme through a reload of the page. Follow the browser's light or dark setting, in Settings, hands the theme back to the browser.",
    ]),
  }),
  Object.freeze({
    title: "Settings",
    items: Object.freeze([
      "Settings, in the inspector, holds preferences kept in this browser: refit after every structural change, keep the reference level when collapsing, follow the browser's light or dark setting, how groups show when a term opens, the Build animation's length, and request timings.",
      "Where the browser blocks storage, as some private windows do, the choices last until the page closes.",
    ]),
  }),
  Object.freeze({
    title: "Assess",
    items: Object.freeze([
      "Assess holds every report on the model you are editing. It opens on an overview, one card per report with its headline number; click a card, or a name in the list, to open it large.",
      "Smoothing search was called Diagnose.",
      "Below 1086 pixels wide the list shows its icons only; hover over or focus one for its name.",
      "Save a model report, the page icon on the overview, opens Export with Model report (.html) chosen.",
      `${CONTROL_HELP.new_window.title}: ${CONTROL_HELP.new_window.body}`,
      "Inside a notebook cell it is not offered: the page reaches Python through the notebook, which a second window cannot.",
    ]),
  }),
  Object.freeze({
    title: "Checks",
    keys: Object.freeze([
      "check_qq", "check_pit", "check_ae", "check_mean", "check_exceedance", "check_calibration", "check_residuals",
      "check_residual_map", "check_worm", "check_compare", "check_threshold_calibration", "compare_original",
      "highlight_outside", "band", "reading_guide",
    ]),
    items: Object.freeze([
      "Hover over a check's plot to read out the nearest point. With the plot focused, the arrow keys step from point to point, + and - zoom about its middle, and 0 shows it whole.",
      "Hover over or focus the icon by a check's title to read its entry here.",
    ]),
  }),
  Object.freeze({
    title: "Smoothing search",
    items: Object.freeze([
      "Smoothing search, under Assess, says whether each fit converged, whether its numbers can be used, and what to try if not. It reads what the fits recorded, so opening it refits nothing. It lists All rows, the model you are editing fitted on every training row, and, when folds are available, each fold, and opens on the first fit that did not converge.",
      "Each fit's row leads with its verdict: converged; converged with a looser stop, where the numbers are usable but the smoothing was not checked to the strictest standard; did not converge, where the fit's numbers are those of the last step it reached; or no smoothing search, because you set the smoothing. It also says which smoothing search made the fit, in a column when fits differ and above the chart when they share it. For a SuperLSS fit it reads 'Quick smoothing updates only', 'Quick smoothing updates, then Newton steps to an optimum' or 'A few quick smoothing updates, then Newton steps'; the quick updates are Fellner–Schall steps. When several converged fits share one explanation, the line above the table gives it once.",
      "Search path plots the REML score each fit gained in each smoothing round. A line that settles ends at the bottom; a crossed end is a search that stopped before it converged. What the fit reports lists the findings that bear on your numbers first, and folds those about how the search went. Smoothing by term puts every fit's EDF (effective degrees of freedom, how flexible a term is) side by side, so a fold that left a term straight when the others curve it stands out.",
      "A slow or unusual fold is often not a fault in the fit. A term's best smoothing can be effectively infinite, and one fold can differ because of a few large rows it held out, which Rows that cost the most lists. For All rows it lists the training rows the fit predicted worst; the fit saw those, so a fold's held-out rows are the fairer test. Compare the folds' scores before reading much into one curve.",
    ]),
  }),
  Object.freeze({
    title: "Cross-validation",
    items: Object.freeze([
      "Pass a cross_validate() result to edit(model, cv=result). Cross-validation shows each fold's scores and, when the result kept its fold models (return_estimators=True), every term's relativities by fold, least stable first.",
      FOLD_CURVES_BY_EXPOSURE,
      "Each fold keeps its colour and its place within a level, fold 1 leftmost. Hover or focus a fold in a chart's legend to pick it out; a fold with no value at a level, one it never saw, leaves a gap there.",
      "Run CV on current model refits the current structure on the same folds and puts your hand edits back on each fold before scoring. It waits while changes wait for Refit, and needs the rows the folds were drawn on: cv_data=, or train data with the same row count.",
      "Final fit on all rows refits the current structure on train and validation rows and puts your hand edits back; a test split, if you supplied one, stays held out. Final fit then says whether the refit converged. Export then offers it as Final fit model.",
      "Both run in the background with a Cancel button, so you can keep working. A pill beside the tabs shows how far a job has got on every tab, and how it ended; click it to open the job's report. While Run CV runs, each fold's scores land on the cards and in the table as it finishes. A job whose model changed while it ran is not kept.",
    ]),
  }),
  Object.freeze({
    title: "A splice",
    keys: Object.freeze(["splice_threshold", "splice_body", "splice_exceedance", "splice_tail", "splice_layer"]),
  }),
  Object.freeze({
    title: "Exporting",
    items: Object.freeze([
      "Python model exports are round-trip validated and prediction-checked when evaluation rows are available.",
      "Excel rating workbooks require training or retained fit data and include structured summary tables. A SuperLSS workbook has one sheet per parameter that has a table, then a summary; if none has one, the export says why.",
      "Final fit model is the latest Final fit on all rows, offered while the model has not changed since.",
      "Model report (.html) saves the same offline HTML file as model.report().save(), hand edits included: how far the model misses, worst first, over all rows and group by group. It checks the validation rows if the session has them, otherwise the training rows, otherwise the test rows, and says whether the fit used them. Once the model has changed, it also compares it with the model as opened; before that, there is no comparison. Set Rows that belong together to a column such as a date, or None. Until you do, the report says its ranges may be too narrow. Your choice stays until the page is reloaded. Limits are set in Python, not here. A large table can take ten seconds or more.",
      "Structure (JSON) holds each term's groupings, reference, shaped ranges and where new levels go, without coefficients or hand edits. In Python, superglm.read_structure(path).apply(model) builds them into another model, ready to fit on new data.",
    ]),
  }),
]);

/**
 * Return the shared help entry described by a popover trigger, its text in `wording`
 * (`helpWording`); an entry the wording leaves alone is returned as it is.
 *
 * @param {Element} element
 * @param {Readonly<Record<string, string>>} [wording]
 * @returns {Readonly<HelpEntry> | null}
 */
export function helpForElement(element, wording = AS_WRITTEN) {
  const entry = entryForElement(element);
  const body = entry === null ? undefined : wording[entry.body];
  return entry === null || body === undefined ? entry : Object.freeze({ ...entry, body });
}

/** @param {Element} element @returns {Readonly<HelpEntry> | null} */
function entryForElement(element) {
  const isHtml = element instanceof HTMLElement;
  const isSvg = typeof SVGElement !== "undefined" && element instanceof SVGElement;
  if (!isHtml && !isSvg) return null;

  const tool = element.dataset.tool;
  if (tool && TOOL_HELP[tool] && !element.dataset.popoverBody) return TOOL_HELP[tool];

  // A disabled icon's own reason outranks its operation help, as for tools.
  const operation = element.dataset.helpOperation || element.dataset.op;
  if (operation && OPERATION_HELP[operation] && !element.dataset.popoverBody) {
    return OPERATION_HELP[operation];
  }

  // A check's Help icon shows the check's own entry.
  const check = element.dataset.helpCheck;
  if (check && CHECK_HELP[check]) return CHECK_HELP[check];

  // A disabled control's own reason outranks its help, as for tools.
  const control = element.dataset.helpControl;
  if (control && CONTROL_HELP[control]) {
    const disabled = element.getAttribute("aria-disabled") === "true" || element.hasAttribute("disabled");
    if (!(disabled && element.dataset.popoverBody)) return CONTROL_HELP[control];
  }

  const title = element.dataset.popoverTitle;
  if (!title) return null;
  return Object.freeze({ title, body: element.dataset.popoverBody || "" });
}
