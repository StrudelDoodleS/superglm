// @ts-check
/**
 * Each check's reading guide: what its band means, the shapes its plot can take with what each
 * says about the model and what to try, what the check cannot show, and the sources the
 * directions are taken from. `{param}` in a line is the model's own second parameter (CV,
 * Overdispersion), and `{low}`, `{high}`, `{raise}` and `{lower}` the way its advice turns, both
 * filled by `fillParameter`.
 *
 * The directions are sourced, not reasoned:
 * - PIT slope: bars rising to the right mean the predicted Mean is too low (Säilynoja, Bürkner
 *   and Vehtari 2022, section 4.1.1).
 * - PIT hump and U: too wide and too narrow (Gneiting, Balabdaoui and Raftery 2007, section 3.1).
 * - Q-Q and worm: offset, slope, curvature and S, as van Buuren (2007), Table 1, with deviation
 *   = observed - expected, read on each plot's own axes.
 * - Mean and Exceedance reliability: a step at prediction x shows the rows' recalibrated value
 *   there (Gneiting and Resin 2023, Definition 2.20), so a step above the diagonal means those
 *   rows come in above their prediction; MCB, DSC and UNC and R* = (DSC - MCB) / UNC are their
 *   Definition 2.22, eq. 26 and eq. 31, and long flat steps mean less discrimination
 *   (Dimitriadis, Gneiting and Jordan 2021, section 5). A zero step's luck line is Poisson's:
 *   no events has chance exp(-3) ≈ 1 in 20 at an expected 3.
 * - Edit against fit: every score for the Mean is a mixture of the elementary scores at each
 *   cut-off, so one side ahead at every cut-off is ahead under every such score (Ehm, Gneiting,
 *   Jordan and Krüger 2016, Theorem 1b and section 3.3). The lower panel is fit minus edit.
 * - Calibration by threshold and By threshold: the CRPS is the Brier score of "the value is at
 *   most z" added up over every threshold z (Gneiting and Raftery 2007; Arnold, Walz, Ziegel and
 *   Gneiting 2024, eqs. 6 and 14); a drawn curve reads only the thresholds, so its area approximates
 *   the CRPS, and the figures come from the row scores. A model is threshold
 *   calibrated where the chance it gives at z comes true, Q(Y ≤ z | F(z)) = F(z) (Gneiting and
 *   Resin 2023, eq. 5), and MCB(z) measures the miss at z by its own recalibration (Dimitriadis,
 *   Gneiting and Jordan 2021); MCB is never negative, so it says where a chance is off and not
 *   which way. Each threshold is recalibrated on its own, which reads less than calibration of
 *   the whole distribution (Arnold et al. 2024, sections 2.3 and 2.6).
 */

import { normQuantile, normSf } from "../distribution/math.js";

/** @typedef {import('../api/contracts.js').GraphKind} GraphKind */
/** @typedef {import('../api/contracts.js').EditorSnapshot} EditorSnapshot */
/** @typedef {'qq'|'pit'|'ae'|'calibration'|'residuals'|'map'|'worm'|'stair'|'gain'|'luck'} SketchPlot */
/** Which way the spread moves as the second parameter rises; null where no one way holds. @typedef {'widens'|'narrows'|null} GuideDirection */
/**
 * A shape a plot can take: its name, what it means, what to try, and its sketch, the value the
 * plot shows at `x` (and for the map at `y`) on the plot's own axes: a normal quantile on the Q-Q
 * and worm plots, a predicted quantile's level on quantile calibration, and a place from 0 to 1
 * along the others. `reference` is the line Residuals by input's row is read against, and
 * `chord` draws a Q-Q bow's chord; `zero` drops a staircase's first step into its zero strip;
 * `width` is a difference's band half-width at `x`, and `inner` its darker band's, each
 * threshold alone; `luck` is the luck line at `x`, and `counts` draws that many bars, one per
 * count, with the luck line a tick on each.
 * @typedef {{name:string, means:string, tryText:string, sketch:(x:number, y:number)=>number,
 *   reference?:number, chord?:boolean, zero?:boolean, width?:(x:number)=>number,
 *   inner?:(x:number)=>number, luck?:(x:number)=>number, counts?:number}} Shape
 */
/** A guide's numbers: a lead line, then each number's name and meaning. @typedef {{lead:string, rows:readonly (readonly [string, string])[]}} GuideNumbers */
/**
 * A check's guide: its heading, the plot its sketches are drawn as, the band section's lines,
 * the shapes, the numbers beside the plot and the readings of its result where it has them,
 * what the check cannot show, its sources, and whether it offers plots drawn from a model that
 * fits.
 * @typedef {{title:string, plot:SketchPlot, band:readonly string[], shapes:readonly Shape[],
 *   numbers?:GuideNumbers, readings?:readonly string[], also:readonly string[],
 *   sources:readonly string[], lineup:boolean}} Guide
 */

/** Where a guide's line names the model's second parameter. */
export const PARAM = "{param}";
/** The second parameter's name where the model's terms do not settle it. */
export const ANY_PARAMETER = "CV or Overdispersion";

/**
 * The model's second parameter (CV, Overdispersion, Shape), as its family names it whether or
 * not a term shows it: the labels of the parameters beside the Mean, joined by "or" where there
 * are several, and `ANY_PARAMETER` where the snapshot names none (a SuperGLM).
 * @param {EditorSnapshot|null} snapshot @returns {string}
 */
export function guideParameter(snapshot) {
  const labels = [...new Set((snapshot?.spread_parameters ?? []).map((spread) => spread.label))];
  return labels.length === 0 ? ANY_PARAMETER : labels.join(" or ");
}

/**
 * Which way the model's second parameter moves the spread of the response as it rises: the one
 * way its family's parameters beside the Mean state, `'widens'` where the snapshot names none
 * (the CV and Overdispersion that `ANY_PARAMETER` names both widen), and null where they state
 * none or disagree.
 * @param {EditorSnapshot|null} snapshot @returns {GuideDirection}
 */
export function guideDirection(snapshot) {
  const spread = snapshot?.spread_parameters ?? [];
  if (spread.length === 0) return "widens";
  const ways = new Set(spread.map((parameter) => parameter.raising ?? null));
  const [way] = ways;
  return ways.size === 1 && (way === "widens" || way === "narrows") ? way : null;
}

// A line's advice is written for a parameter that widens the distributions as it rises (CV,
// Overdispersion). One that narrows them (LogLogistic's Shape) turns it round, and with no one
// way the advice names none.
const TURNS = Object.freeze({
  widens: [["low", "too low"], ["high", "too high"], ["raise", "raise"], ["lower", "lower"]],
  narrows: [["low", "too high"], ["high", "too low"], ["raise", "lower"], ["lower", "raise"]],
  none: [["low", "off"], ["high", "off"], ["raise", "change"], ["lower", "change"]],
});

/** @param {string} word @returns {string} `word` with a capital */
const capital = (word) => word[0].toUpperCase() + word.slice(1);

/**
 * `text` naming `param`, its advice turned the way `direction` says: `{Raise}` and `{Lower}`
 * start a sentence.
 * @param {string} text @param {string} param @param {GuideDirection} direction @returns {string}
 */
export function fillParameter(text, param, direction) {
  let out = text;
  for (const [token, word] of TURNS[direction ?? "none"]) {
    out = out.replaceAll(`{${token}}`, word).replaceAll(`{${capital(token)}}`, capital(word));
  }
  return out.replaceAll(PARAM, param);
}

// The band section's closing lines, the same on every check.
const BAND_EVIDENCE = "Outside is evidence of a miss. Inside is no evidence either way.";
const BAND_SPLIT = "On validation rows the band comes from simulating new data from the fit, its parameter "
  + "uncertainty included. On the rows the model was fitted on, a model that fits stays inside more often, so a "
  + "validation split is the sharper test.";
const BAND_SIZE = "With many rows the band is narrow and small misses leave it: judge how far, not only whether.";
const RANDOMISED = "Count models use randomised residuals, so a correct count model looks like this too.";
/** @param {string} what @returns {string} */
const notSufficient = (what) => `${what} is necessary, not sufficient: misses in different groups can cancel. `
  + "Residuals by input checks each input.";
const LINEUP = "Buja et al. (2009): plots from a model that fits, beside this one.";

/** @param {number} i @returns {number} a small, fixed wobble, so a calm sketch is not a ruled line */
const wobble = (i) => 0.06 * Math.sin(2.3 * i + 0.7);

/**
 * A bar plot's sketch from its bars' heights: the height of the bar at `x`, from 0 to 1.
 * @param {readonly number[]} heights @returns {(x: number) => number}
 */
const bars = (heights) => (x) => heights[Math.min(heights.length - 1, Math.max(0, Math.floor(x * heights.length)))];

/** @param {number} count @param {(i: number) => number} at @returns {number[]} */
const series = (count, at) => Array.from({ length: count }, (_, i) => at(i));

const FAR = [0.6, 0.9, 1.05];

/** @param {Shape[]} shapes @returns {readonly Shape[]} */
const shapeList = (shapes) => Object.freeze(shapes);

// The staircase guides' shared lines. A staircase's sketch is the value its rows come in at
// for a prediction from 0 to 1 along the axis, drawn in steps that only rise.
/** @param {number} x @returns {number} the top steps above the diagonal */
const STAIR_TOP = (x) => x + Math.max(0, x - 0.62) * 1.3;
// Edit against fit's line on the fitted rows.
const COMPARE_SPLIT = "Train holds the rows the model was fitted on, so a validation split is the fairer test.";
const LUCK = "The luck line is the MCB a model whose distribution is right reaches by chance, 19 times in 20. "
  + "Above it is a note, never a flag: the steps carry the flag.";
/** @type {readonly [string, string]} */
const R_STAR = Object.freeze(["R*", "(DSC − MCB) ÷ UNC: the share of the uncertainty the model explains."]);

/** @param {number} x @param {number} at @param {number} width @returns {number} a bump of height 1 at `at` */
const bump = (x, at, width) => Math.exp(-(((x - at) / width) ** 2));

// Edit against fit's readings and its first note, in each of its modes (§7.13): readings of a gap, never advice to
// keep or undo the edit.
const COMPARE_READINGS = Object.freeze([
  "Within luck: the edit is free on these rows.",
  "A real gap where you edited: your judgement against these rows, now with a number to record.",
  "A real gap where you did not edit: a side effect of the edit.",
  "Split the gap by a column, such as a year or a channel: a gap held in one group points at a bias there; a gap "
    + "even across the groups is a stable pattern.",
]);
const GAP_IS_A_COST = "A gap is a cost on these rows, not a verdict: rows from the same source carry the same bias, so "
  + "they catch noise the fit learned, never a pattern that should not be predicted on.";

// Calibration by threshold's sketches, along a log axis of values from 0 to 1, as its first reading draws them: MCB
// as a multiple of the luck line, the line flat.
/** @param {number} _x @returns {number} the luck line */
const LUCK_LINE = (_x) => 0.4;
/** @param {number} x @param {number} [scale] @returns {number} a curve below the luck line, `scale` of its height */
const underLuck = (x, scale = 0.55) => scale * LUCK_LINE(x) * (1 + 0.08 * Math.sin(17 * x));
// A count model's six counts, 0 to 5 events: the luck line's tick on each bar, at the same height.
const COUNT_LUCK = [0.4, 0.4, 0.4, 0.4, 0.4, 0.4];
const EXCEEDANCE_TELLS = "Exceedance reliability at that value shows which way.";
const LUCK_SPLIT = "On validation rows the luck line comes from simulating new data from the fit, its parameter "
  + "uncertainty included. On the rows the model was fitted on, it comes from the model's own distributions, and a "
  + "model that fits stays below it more often, so a validation split is the sharper test.";

/**
 * A guide's numbers, frozen: `lead`, then each number's name and meaning.
 * @param {string} lead @param {readonly (readonly [string, string])[]} rows @returns {GuideNumbers}
 */
const numberList = (lead, rows) => Object.freeze({ lead, rows: Object.freeze(rows) });

/**
 * Each graph's guide, and each facet's that a mode draws, by its kind; a kind with none has no
 * Reading guide button (`hasGuide`).
 * @type {Readonly<Partial<Record<GraphKind|import('../api/contracts.js').FacetKind, Guide>>>}
 */
export const GUIDES = Object.freeze({
  check_pit: Object.freeze({
    title: "PIT histogram",
    plot: "pit",
    band: [
      "Each bar should hold 1 in 20 of the rows. The band is where a model that fits keeps all 20 bars at once, "
        + "about 19 times in 20.",
      BAND_EVIDENCE, BAND_SPLIT, BAND_SIZE,
    ],
    shapes: shapeList([
      { name: "Flat, inside the band", sketch: bars(series(10, (i) => 1 + wobble(i))),
        means: "Values land evenly across their predicted distributions.",
        tryText: "Read Residuals by input too: misses in different groups can cancel here." },
      { name: "Rising to the right", sketch: bars(series(10, (i) => 0.55 + 0.1 * i)),
        means: "Values land high in their predicted distributions: the predicted Mean is too low.",
        tryText: "Raise the Mean where Residuals by input shows its Mean row above 0." },
      { name: "Falling to the right", sketch: bars(series(10, (i) => 1.45 - 0.1 * i)),
        means: "Values land low in their predicted distributions: the predicted Mean is too high.",
        tryText: "Lower the Mean where its Mean row is below 0." },
      { name: "U: both ends high", sketch: bars([1.65, 1.25, 0.95, 0.8, 0.72, 0.72, 0.8, 0.95, 1.25, 1.65]),
        means: "Too many values in both tails: the predicted distributions are too narrow, so {param} is {low}.",
        tryText: "{Raise} {param}, or give {param} the input whose SD row is above 1." },
      { name: "Hump: the middle high", sketch: bars([0.45, 0.75, 1.05, 1.25, 1.35, 1.35, 1.25, 1.05, 0.75, 0.45]),
        means: "Too few values in the tails: the predicted distributions are too wide, so {param} is {high}.",
        tryText: "{Lower} {param}, or give {param} the input whose SD row is below 1." },
      { name: "The last bar alone high", sketch: bars([1, 0.97, 1.02, 0.98, 1, 0.96, 0.98, 0.97, 0.95, 1.7]),
        means: "More very large values than the family allows: its upper tail is too light.",
        tryText: "Try a family with a heavier upper tail." },
      { name: "The first bar alone high", sketch: bars([1.7, 0.95, 0.98, 1, 0.97, 1, 0.98, 1.02, 0.97, 0.96]),
        means: "More very small values than predicted; for counts, often more zeros.",
        tryText: "Check the family's lower end; for counts, a family with extra zeros." },
      { name: "A hump with a high last bar", sketch: bars([0.4, 0.75, 1.15, 1.35, 1.4, 1.3, 1.05, 0.7, 0.45, 1]),
        means: "Too wide in the middle and too light in the far tail at once: the family's shape is wrong.",
        tryText: "Change the family before tuning {param}." },
    ]),
    also: [notSufficient("A flat histogram"), RANDOMISED],
    sources: [
      "Gneiting, Balabdaoui and Raftery (2007), section 3.1: hump, U and slope.",
      "Säilynoja, Bürkner and Vehtari (2022), section 4.1: the direction of the slope.",
      "Hamill (2001): a flat histogram is necessary, not sufficient.",
      LINEUP,
    ],
    lineup: true,
  }),
  check_qq: Object.freeze({
    title: "Q-Q plot",
    plot: "qq",
    band: [
      "If each row's predicted distribution were right, the points would lie near the line. The band is where a "
        + "model that fits keeps every point at once, about 19 times in 20.",
      "It is wider at the ends, where the most extreme values vary most.",
      BAND_EVIDENCE, BAND_SPLIT, BAND_SIZE,
    ],
    shapes: shapeList([
      { name: "On the line, inside the band", sketch: (z) => z + 0.05 * Math.sin(3.1 * z),
        means: "Values sit where their predicted distributions put them.",
        tryText: "Read Residuals by input too: a straight line can hide misses that cancel." },
      { name: "Shifted above the line", sketch: (z) => z + 0.55,
        means: "Values are larger than predicted throughout: the predicted Mean is too low. Below the line, it is "
          + "too high.",
        tryText: "Rebalance the Mean; Residuals by input shows where." },
      { name: "Steeper than the line", sketch: (z) => 1.4 * z,
        means: "More variation than predicted: the distributions are too narrow, so {param} is {low}.",
        tryText: "{Raise} {param}, or give it the input whose SD row is above 1." },
      { name: "Flatter than the line", sketch: (z) => 0.62 * z,
        means: "Less variation than predicted: the distributions are too wide, so {param} is {high}.",
        tryText: "{Lower} {param}, or give it the input whose SD row is below 1." },
      { name: "S: low end below, high end above", sketch: (z) => z + 0.11 * z ** 3,
        means: "Both tails are heavier than the family allows.",
        tryText: "Try a family with heavier tails." },
      { name: "Reverse S: low end above, high end below", sketch: (z) => z - 0.06 * z ** 3,
        means: "Both tails are lighter than the family allows.",
        tryText: "Try a family with lighter tails, and check whether values are capped." },
      { name: "Bowed: both ends above, middle below", sketch: (z) => z + 0.16 * (z * z - 1), chord: true,
        means: "Right-skewed against the family: large values stretch further and small ones bunch up.",
        tryText: "Try a more right-skewed family." },
      { name: "Bowed: both ends below, middle above", sketch: (z) => z - 0.16 * (z * z - 1), chord: true,
        means: "Left-skewed against the family.",
        tryText: "Try a less right-skewed family." },
      { name: "Only the top end above the band",
        sketch: (z) => z + (z > 1 ? 0.55 * (z - 1) ** 2 + 0.15 * (z - 1) : 0.04 * Math.sin(3.1 * z)),
        means: "Very large values come more often than the family allows: its upper tail is too light.",
        tryText: "Try a family with a heavier upper tail." },
      { name: "A few far points at one end", sketch: (z) => z + (z > 1.1 ? FAR[z > 1.6 ? 2 : z > 1.3 ? 1 : 0] : 0.04 * Math.sin(3.1 * z)),
        means: "A handful of rows the model finds extreme.",
        tryText: "Look at those rows: a data error, or something the model has not seen." },
    ]),
    also: [notSufficient("A straight line"), RANDOMISED],
    sources: [
      "van Buuren (2007), Table 1: offset, slope, curvature and S.",
      "Aldor-Noiman et al. (2013): the band.",
      "Loy, Follett and Hofmann (2016): reading Q-Q plots.",
      LINEUP,
    ],
    lineup: true,
  }),
  check_ae: Object.freeze({
    title: "Actual over expected",
    plot: "ae",
    band: [
      "Each group's observed total over its predicted total should be near 1. The intervals are where a model "
        + "that fits keeps every group at once, about 19 times in 20.",
      BAND_EVIDENCE, BAND_SPLIT, BAND_SIZE,
    ],
    shapes: shapeList([
      { name: "On 1, inside the intervals", sketch: (x) => 1 + 0.04 * Math.sin(9 * x),
        means: "Each group's total is where the model puts it.",
        tryText: "Read the distribution checks too: totals can be right while the distributions are not." },
      { name: "Rising across the predicted Mean", sketch: (x) => 0.65 + 0.7 * x,
        means: "Rows predicted high come in higher still, and rows predicted low lower: the predicted Mean is "
          + "too flat.",
        tryText: "Steepen the Mean's curves, or look for an input the Mean lacks." },
      { name: "Falling across the predicted Mean", sketch: (x) => 1.35 - 0.7 * x,
        means: "Rows predicted high come in lower, and rows predicted low higher: the predicted Mean is too steep.",
        tryText: "Flatten the Mean's curves; one may follow noise." },
      { name: "A trend across an input", sketch: (x) => 0.75 + 0.5 * x,
        means: "That input's Mean curve misses: its groups above 1 are predicted too low, those below 1 too high.",
        tryText: "Raise that input's Mean curve where its groups sit above 1, and lower it where they sit below." },
      { name: "One level off", sketch: (x) => (Math.floor(x * 8) === 5 ? 1.42 : 1 + 0.03 * Math.sin(9 * x)),
        means: "One group sits outside its interval: the model misses that level.",
        tryText: "Check that level's rows, then its relativity in the Editor." },
      { name: "All above 1", sketch: (x) => 1.28 + 0.04 * Math.sin(9 * x),
        means: "Every group is above 1: the overall level is too low. All below 1: too high.",
        tryText: "Move the Mean's base level." },
    ]),
    also: [
      "Totals on 1 are necessary, not sufficient: a model can get every total right with the wrong distributions. "
        + "The PIT histogram and the Q-Q plot check the whole distribution.",
    ],
    sources: ["Fasiolo, Nedellec, Goude and Wood (2020): checks along each input."],
    lineup: false,
  }),
  check_calibration: Object.freeze({
    title: "Quantile calibration",
    plot: "calibration",
    band: [
      "The share of rows above each predicted quantile should match it: the 99% quantile is exceeded by 1% of rows. "
        + "The band is where a model that fits keeps every quantile at once, about 19 times in 20.",
      "The shares are drawn on a log scale, so the high quantiles' small shares stand apart and the low "
        + "quantiles' shares, near 1, sit close together.",
      BAND_EVIDENCE, BAND_SPLIT, BAND_SIZE,
    ],
    shapes: shapeList([
      { name: "On the reference, inside the band", sketch: (p) => (1 - p) * (1 + 0.05 * Math.sin(20 * p)),
        means: "Each quantile is exceeded about as often as it should be.",
        tryText: "Read Residuals by input too: shares can match overall and miss in groups." },
      { name: "Above the reference at the high quantiles", sketch: (p) => normSf(normQuantile(p) - 0.6),
        means: "The top quantiles are exceeded too often: the predicted Mean is too low, or the distributions are "
          + "too narrow, so {param} is {low}.",
        tryText: "The Q-Q plot tells which: shifted above the line, the Mean; steeper, {param}." },
      { name: "Below the reference at the high quantiles", sketch: (p) => normSf(normQuantile(p) + 0.6),
        means: "The top quantiles are exceeded too rarely: the predicted Mean is too high, or the distributions "
          + "are too wide, so {param} is {high}.",
        tryText: "The Q-Q plot tells which: shifted below the line, the Mean; flatter, {param}." },
      { name: "Only the top quantile or two above", sketch: (p) => (1 - p) * (p >= 0.985 ? 3.5 : p >= 0.94 ? 1.8 : 1),
        means: "Only the most extreme quantiles are exceeded too often: the family's upper tail is too light.",
        tryText: "Try a family with a heavier upper tail." },
    ]),
    also: [notSufficient("A match at every quantile")],
    sources: ["Hamill (2001): calibration overall is necessary, not sufficient."],
    lineup: false,
  }),
  check_residuals: Object.freeze({
    title: "Residuals by input",
    plot: "residuals",
    band: [
      "In each bin the residuals of a model that fits have mean 0, SD 1 and skewness 0. The bands are where a "
        + "model that fits keeps every bin of every row at once, about 19 times in 20.",
      "A bin with fewer than 8 rows has no SD or skewness band.",
      BAND_EVIDENCE, BAND_SPLIT, BAND_SIZE,
    ],
    shapes: shapeList([
      { name: "Every row on its reference", sketch: (x) => 0.06 * Math.sin(11 * x),
        means: "No bin of this input shows a miss in the Mean, {param} or the family.",
        tryText: "The residual map checks this input with another." },
      { name: "Mean row above 0 in some bins", sketch: (x) => (x > 0.6 ? 0.55 : 0.05 * Math.sin(11 * x)),
        means: "Values there are larger than predicted: the predicted Mean is too low in those bins. Below 0, it is "
          + "too high.",
        tryText: "Raise that input's Mean curve over those bins; lower it where the row is below 0." },
      { name: "SD row above 1", sketch: (x) => 1 + 0.7 * x, reference: 1,
        means: "More variation than predicted in those bins: {param} is {low} there.",
        tryText: "Give {param} that input, or {raise} its {param} curve over those bins." },
      { name: "SD row below 1", sketch: (x) => 1 - 0.6 * x, reference: 1,
        means: "Less variation than predicted in those bins: {param} is {high} there.",
        tryText: "{Lower} that input's {param} curve over those bins." },
      { name: "Skewness off 0 in every bin", sketch: (x) => 0.7 + 0.05 * Math.sin(11 * x),
        means: "The family's shape is wrong for every value: above 0, values are more right-skewed than it allows; "
          + "below 0, less.",
        tryText: "Try another family." },
      { name: "Skewness off 0 in one range", sketch: (x) => (x > 0.65 ? 0.7 : 0.04 * Math.sin(11 * x)),
        means: "The shape of the distribution changes with that input.",
        tryText: "Try a family whose shape can follow that input." },
    ]),
    also: [
      "Bins inside their bands are necessary, not sufficient: two inputs can act together where each looks right "
        + "alone. The residual map checks a pair.",
      RANDOMISED,
    ],
    sources: [
      "Fasiolo, Nedellec, Goude and Wood (2020), section 3.1: residual moments along each input.",
      "D'Agostino, Belanger and D'Agostino (1990): the skewness band.",
    ],
    lineup: false,
  }),
  check_residual_map: Object.freeze({
    title: "Residual map",
    plot: "map",
    band: [
      "Each cell's z, its mean residual times the square root of its rows, is a standard normal value under a "
        + "model that fits. The band, ±z on the colour bar, is where such a model keeps every cell at once, about "
        + "19 times in 20, and the deepest colour starts at it.",
      "Plum is above 0, values larger than predicted; blue is below 0, values smaller.",
      BAND_EVIDENCE, BAND_SPLIT, BAND_SIZE,
    ],
    shapes: shapeList([
      { name: "Calm", sketch: (x, y) => 0.25 * Math.sin(7 * x + 3 * y),
        means: "No cell near the band: no sign that the two inputs act together.",
        tryText: "Try another pair; each pair is its own question." },
      { name: "A patch in one corner", sketch: (x, y) => (x > 0.6 && y > 0.6 ? 1.1 : 0.15 * Math.sin(7 * x + 3 * y)),
        means: "Cells in one corner run the same way: the two inputs act together there, and the model has no term "
          + "for it.",
        tryText: "Add an interaction of the two inputs." },
      { name: "Stripes along one axis", sketch: (x) => (x < 0.34 ? -0.8 : x > 0.66 ? 0.8 : 0.05),
        means: "Whole columns run the same way: that input's own Mean curve misses, whatever the other input.",
        tryText: "Edit that input's Mean curve; Residuals by input shows it alone." },
      { name: "A checkerboard inside the band", sketch: (x, y) => ((Math.floor(x * 6) + Math.floor(y * 6)) % 2 ? 0.35 : -0.35),
        means: "Cells alternate with no pattern: noise.",
        tryText: "Nothing to change for this pair." },
    ]),
    also: [RANDOMISED],
    sources: ["Fasiolo, Nedellec, Goude and Wood (2020): the residual check over two inputs."],
    lineup: false,
  }),
  check_worm: Object.freeze({
    title: "Worm plot",
    plot: "worm",
    band: [
      "Each point is a sorted residual minus its expected value, so a model that fits keeps the points near 0. "
        + "Each panel's band is where such a model keeps every point of every panel at once, about 19 times in 20.",
      BAND_EVIDENCE, BAND_SPLIT, BAND_SIZE,
    ],
    shapes: shapeList([
      { name: "Flat at 0, inside the band", sketch: (z) => 0.04 * Math.sin(3.1 * z),
        means: "Values in this group sit where their predicted distributions put them.",
        tryText: "Read the other groups, and the other inputs." },
      { name: "Above 0 throughout", sketch: (z) => 0.45 + 0.04 * Math.sin(3.1 * z),
        means: "Values in this group are larger than predicted: the predicted Mean is too low there. Below 0, it is "
          + "too high.",
        tryText: "Move the Mean for this group; Residuals by input shows how far." },
      { name: "Rising to the right", sketch: (z) => 0.3 * z,
        means: "More variation than predicted in this group: the distributions are too narrow, so {param} is {low} "
          + "there. Falling: too wide, {param} {high}.",
        tryText: "Give {param} this input." },
      { name: "A U", sketch: (z) => 0.16 * (z * z - 1),
        means: "Values in this group are more right-skewed than the family allows. An upside-down U: less.",
        tryText: "Try a more right-skewed family, or one whose shape can follow this input." },
      { name: "An S, low end down", sketch: (z) => 0.08 * z ** 3,
        means: "The tails in this group are heavier than the family allows. Low end up: lighter.",
        tryText: "Try a family with heavier tails." },
    ]),
    also: [notSufficient("A flat worm in every panel"), RANDOMISED],
    sources: [
      "van Buuren (2007), Table 1: offset, slope, U and S.",
      "van Buuren and Fredriks (2001): the worm plot.",
      "Royston and Wright (2000): the Q-statistics.",
      "Aldor-Noiman et al. (2013): the band.",
    ],
    lineup: false,
  }),
  check_mean: Object.freeze({
    title: "Mean reliability",
    plot: "stair",
    band: [
      "The staircase is the actual Mean against the predicted Mean: the rows sorted by prediction and grouped into "
        + "steps that only rise. On the dashed diagonal, predictions come true. The band is where a model whose "
        + "distribution is right keeps the whole staircase, about 19 times in 20.",
      BAND_EVIDENCE, BAND_SPLIT, BAND_SIZE,
    ],
    shapes: shapeList([
      { name: "On the diagonal, inside the band", sketch: (x) => x + 0.03 * Math.sin(17 * x),
        means: "Rows come in at their predicted Mean at every level of prediction.",
        tryText: "Read Actual over expected too: misses along different inputs can cancel here." },
      { name: "The whole staircase above the diagonal", sketch: (x) => x + 0.2,
        means: "Every step's rows come in above their predictions: the level is too low. Below the diagonal, the "
          + "level is too high.",
        tryText: "A rescale: move the Mean's base level." },
      { name: "Top steps above the diagonal", sketch: STAIR_TOP,
        means: "The highest predictions are too low: the rows predicted highest come in higher still.",
        tryText: "Look for an input or an interaction those rows lack: Actual over expected by input, or the residual "
          + "map." },
      { name: "Flatter than the diagonal", sketch: (x) => 0.5 + 0.45 * (x - 0.5),
        means: "The predictions are too far apart: the high ones too high, the low ones too low.",
        tryText: "Shrink: smooth the Mean's curves more, or pull them toward 1." },
      { name: "Steeper than the diagonal", sketch: (x) => 0.5 + 1.6 * (x - 0.5),
        means: "The predictions are bunched: rows differ more than the model says.",
        tryText: "Smooth less, or add the input that separates the rows." },
      { name: "A zero step", sketch: (x) => x, zero: true,
        means: "No events among the rows predicted lowest.",
        tryText: "Hover it for its expected count: below about 3, no events is luck." },
    ]),
    numbers: numberList(
      "Recalibrating removes miscalibration, and a rescale removes its level; only better inputs raise "
        + "discrimination. The score is MCB − DSC + UNC.",
      [
        ["MCB", `Miscalibration: what the predictions lose against their own recalibration, the staircase. ${LUCK}`],
        ["DSC", "Discrimination: what ordering the rows earns over one Mean for every row. Only better inputs raise it."],
        ["UNC", "Uncertainty: the score of one Mean for every row. Nothing to fix."],
        R_STAR,
        ["Pearson dispersion", "Counts only: near 1 when the counts vary as the model says. The band is redrawn from "
          + "the model's law, so it also tests how widely the counts vary: counts that vary more than the law allows "
          + "can push a calibrated staircase outside."],
      ],
    ),
    also: [
      "Calibrated is not the same as good: a model can keep every step inside the band and still order its rows "
        + "poorly. Read Edit against fit, and DSC.",
    ],
    sources: [
      "Gneiting and Resin (2023), Electronic Journal of Statistics 17: the staircase for a Mean, MCB, DSC, UNC and R*.",
      "Dimitriadis, Gneiting and Jordan (2021), PNAS 118(8): steps by pool-adjacent-violators, and the three parts.",
      "Wüthrich (2026), A practical guide on graphical model validation: the staircase with each row weighted by its "
        + "weight.",
      "Myllymäki et al. (2017), JRSS B 79(2), extending Barnard's (1963) Monte Carlo test: one band for the whole "
        + "staircase.",
      "Moran, Blei and Ranganath, population predictive checks: the band on validation rows.",
    ],
    lineup: false,
  }),
  check_exceedance: Object.freeze({
    title: "Exceedance reliability",
    plot: "stair",
    band: [
      "The staircase is the share of rows at least the threshold against their predicted chance: the rows sorted by "
        + "chance and grouped into steps that only rise. On the diagonal, the chances come true. The band is where a "
        + "model whose distribution is right keeps the whole staircase, about 19 times in 20.",
      BAND_EVIDENCE, BAND_SPLIT, BAND_SIZE,
    ],
    shapes: shapeList([
      { name: "On the diagonal, inside the band", sketch: (x) => x + 0.03 * Math.sin(17 * x),
        means: "Each predicted chance comes true about as often as it says.",
        tryText: "Try another threshold: each threshold is its own question." },
      { name: "The whole staircase above the diagonal", sketch: (x) => x + 0.2,
        means: "Values at least the threshold come more often than predicted at every chance: the chances are too "
          + "low. Below the diagonal, too high.",
        tryText: "Read Mean reliability first. If its level is right, the miss is in how widely values vary or in the "
          + "upper tail at this threshold: read the Q-Q plot." },
      { name: "Top steps above the diagonal", sketch: STAIR_TOP,
        means: "The highest chances are too low: the rows most likely to reach the threshold reach it more often "
          + "still.",
        tryText: "Look for an input those rows lack; the residual map checks pairs." },
      { name: "Flatter than the diagonal", sketch: (x) => 0.5 + 0.45 * (x - 0.5),
        means: "The chances are too far apart: the high ones too high, the low ones too low.",
        tryText: "Shrink: smooth more." },
      { name: "Steeper than the diagonal", sketch: (x) => 0.5 + 1.6 * (x - 0.5),
        means: "The chances are bunched: rows differ more than the model says.",
        tryText: "Smooth less, or add the input that separates the rows." },
    ]),
    numbers: numberList(
      "Brier score = MCB − DSC + UNC.",
      [
        ["MCB", `What off-level chances cost in Brier score; recalibrating the chances removes it. ${LUCK}`],
        ["DSC", "What ordering the rows by their chance earns. Only better inputs raise it."],
        ["UNC", "How hard the event is to predict, from how often it happens. Nothing to fix."],
        R_STAR,
      ],
    ),
    also: [
      "One threshold is one event: a model can be right at this threshold and wrong at another. Quantile calibration "
        + "reads the whole distribution.",
    ],
    sources: [
      "Dimitriadis, Gneiting and Jordan (2021), PNAS 118(8): the staircase for a chance and the Brier score's three "
        + "parts.",
      "Gneiting and Resin (2023), Electronic Journal of Statistics 17: threshold calibration and R*.",
      "Myllymäki et al. (2017), JRSS B 79(2), extending Barnard's (1963) Monte Carlo test: one band for the whole "
        + "staircase.",
      "Moran, Blei and Ranganath, population predictive checks: the band on validation rows.",
    ],
    lineup: false,
  }),
  check_compare: Object.freeze({
    title: "Edit against fit",
    plot: "gain",
    band: [
      "Each cut-off is one decision: act on every row predicted above it. The top panel is each model's score at "
        + "that cut-off on these rows; below is original minus current, so above zero these rows prefer the current model there. The "
        + "pale band holds the difference at every cut-off at once, about 19 times in 20; the darker band, each "
        + "cut-off alone.",
      "Where the pale band clears zero, the gap there is more than luck.",
      "A band that never clears zero is not \"no difference\" when the score line's t is large: a small gap across "
        + "every cut-off can be real.",
      BAND_SIZE, COMPARE_SPLIT,
    ],
    shapes: shapeList([
      { name: "Above zero everywhere", sketch: (x) => 0.32 + 0.18 * Math.sin(Math.PI * x), width: () => 0.14,
        means: "These rows prefer the current model at every cut-off, so under every score for the Mean.",
        tryText: "Record the gain: on these rows the change costs nothing." },
      { name: "Above zero in one range", sketch: (x) => 0.55 * bump(x, 0.62, 0.09), width: (x) => 0.12 + 0.1 * bump(x, 0.35, 0.2),
        means: "These rows prefer the current model for the decisions in that range of predictions, and neither side "
          + "elsewhere.",
        tryText: "Check that the range is where the change moved the predictions." },
      { name: "Crosses zero", sketch: (x) => 0.45 * Math.cos(Math.PI * x), width: () => 0.13,
        means: "These rows prefer the current model for some cut-offs and the original for others: which side wins depends on the "
          + "score.",
        tryText: "Read the score line: each score weighs the cut-offs its own way." },
      { name: "Hugs zero inside the band", sketch: (x) => 0.05 * Math.sin(9 * x), width: () => 0.22,
        means: "No gap at any one cut-off that these rows can detect.",
        tryText: "Read the score line's t: a large t is a small gap across every cut-off; a small one means the "
          + "change is free here." },
      { name: "Below zero everywhere", sketch: (x) => -(0.32 + 0.18 * Math.sin(Math.PI * x)), width: () => 0.14,
        means: "These rows prefer the original at every cut-off, so under every score for the Mean.",
        tryText: "Read it with the readings below, and split the gap to see where it sits." },
      { name: "Below zero in one range", sketch: (x) => -0.55 * bump(x, 0.38, 0.09), width: (x) => 0.12 + 0.1 * bump(x, 0.7, 0.2),
        means: "These rows prefer the original for the decisions in that range of predictions, and neither side "
          + "elsewhere.",
        tryText: "If the change moved those predictions, it is the cost of your change; if not, a side effect: look at "
          + "what else the change moved." },
      { name: "Big swings, wide band", sketch: (x) => 0.42 * Math.sin(13 * x), width: () => 0.62,
        means: "Too few rows to tell the current model and the original apart.",
        tryText: "Judge on more rows: a larger validation split." },
    ]),
    numbers: numberList(
      "Every score for the Mean weighs these cut-offs its own way: above zero at every cut-off, these rows "
        + "prefer the current model under every one of them.",
      [
        ["Score line", "Original minus current per row under each score for the Mean, ± its standard error. Both models score "
          + "the same rows, so the noise they share cancels."],
        ["t", "The difference over its standard error. Beyond about 2 either way, the gap is more than luck."],
        ["Split the gap by", "The difference in each group of a column, with its standard error, t and weight."],
      ],
    ),
    readings: COMPARE_READINGS,
    also: [
      GAP_IS_A_COST,
      "In Quantile mode each cut-off scores the predicted quantile at the level chosen, and the same reading holds. "
        + "Counts have no Quantile mode: their quantiles take one or two values.",
    ],
    sources: [
      "Ehm, Gneiting, Jordan and Krüger (2016), JRSS B 78(3): the score at each cut-off, and the Murphy diagram.",
      "Montiel Olea and Plagborg-Møller (2019), Journal of Applied Econometrics 34(1): the band for every cut-off "
        + "at once.",
      "Diebold and Mariano (1995), as Ehm et al. use it: the paired standard error.",
    ],
    lineup: false,
  }),
  check_threshold_calibration: Object.freeze({
    title: "Calibration by threshold",
    plot: "luck",
    band: [
      "Each threshold asks one question of every row: is the value at most this threshold? The line is the model's "
        + "miscalibration on that question at each threshold, its MCB. The dashed luck line is the most miscalibration a "
        + "model whose distribution is right reaches by chance at each threshold, for the whole curve at once, about 19 "
        + "times in 20.",
      "Against the luck line, the first reading, draws MCB as a multiple of the luck line on a log scale, the line "
        + "flat at 1, so each threshold is judged on its own chance and a miss among small values shows as clearly as "
        + "one among large; the sketches below are drawn this way. Where the score is lost draws threshold × MCB beside "
        + "the luck line, so the curve is high where the total comes from.",
      "Amounts are drawn on a log axis of values, and where some outcomes are 0 on a log scale of s + value from 0, s "
        + "the first positive threshold; counts read at each count are bars at 0, 1, 2, … events, and counts read at "
        + "200 thresholds a line on a log scale of 1 + count, from 0.",
      "The card says the lowest and highest threshold where MCB is above the luck line, in how many stretches, and the "
        + "share of the rows whose values lie between them, gaps between stretches included.",
      "Above the luck line is evidence of a miss at those values; below is no evidence either way.",
      LUCK_SPLIT,
      "With many rows the line is low: judge how far, not only whether.",
    ],
    shapes: shapeList([
      { name: "Below the luck line everywhere", sketch: (x) => underLuck(x), luck: LUCK_LINE,
        means: "At every threshold the predicted chances are as right as these rows can show.",
        tryText: "Read Edit against fit's By threshold mode: calibrated is not the same as good." },
      { name: "Above the luck line at high values", sketch: (x) => underLuck(x) + 0.62 * bump(x, 0.8, 0.08),
        luck: LUCK_LINE,
        means: "The chances of large values are off: how often values pass the highest thresholds is not what the "
          + "model says.",
        tryText: `Let {param} vary with an input, or try a family with a heavier upper tail. ${EXCEEDANCE_TELLS}` },
      { name: "Above the luck line at low values", sketch: (x) => underLuck(x) + 0.62 * bump(x, 0.2, 0.08),
        luck: LUCK_LINE,
        means: "The chances of small values are off: the body of the distribution, or its level, misses there.",
        tryText: `Read Mean reliability for the level, and the low end of the Q-Q plot for the body. ${EXCEEDANCE_TELLS}` },
      { name: "Above the luck line across the range", sketch: (x) => 1.5 * LUCK_LINE(x), luck: LUCK_LINE,
        means: "The chances are off at every threshold: most often the level is off for every row.",
        tryText: `A rescale: move the Mean's base level, and read Mean reliability. ${EXCEEDANCE_TELLS}` },
      { name: "A narrow spike at one value", sketch: (x) => underLuck(x) + 0.75 * bump(x, 0.42, 0.018),
        luck: LUCK_LINE,
        means: "Many rows share one value, such as a rounded one, that the model's distributions smear across nearby values: the share "
          + "of rows at most that value jumps there, and the model's chance does not.",
        tryText: `Check the values for rounding, or for one value given to many rows. ${EXCEEDANCE_TELLS}` },
      { name: "Counts: one bar above its luck tick", sketch: bars([0.86, 0.24, 0.2, 0.26, 0.18, 0.22]),
        luck: bars(COUNT_LUCK), counts: COUNT_LUCK.length,
        means: "The chance of that many events, such as none, is off.",
        tryText: `Let Overdispersion vary with an input. ${EXCEEDANCE_TELLS}` },
    ]),
    numbers: numberList(
      "Recalibrating removes miscalibration: a rescale, or a better fitted {param}, lowers MCB. Only better inputs "
        + "raise discrimination. CRPS on the thresholds = MCB − DSC + UNC.",
      [
        ["MCB", "Miscalibration: what the predicted chances lose against their own recalibration, added up over the "
          + "thresholds."],
        ["Luck", "The MCB a model whose distribution is right reaches by chance, 19 times in 20, from 39 redraws, against "
          + "this model's MCB on the thresholds, added up the way the redraws are. Above it is a note, never a flag: the "
          + "thresholds above the luck line carry the flag."],
        ["p", "The share of the redraws whose MCB is at least this model's. With 39 redraws the smallest is 0.025."],
        ["DSC", "Discrimination: what ordering the rows by their chance earns at each threshold, added up. Only better "
          + "inputs raise it."],
        ["UNC", "Uncertainty: the CRPS of one distribution for every row, the rows' own. Nothing to fix."],
        ["CRPS on the thresholds", "MCB − DSC + UNC: each threshold's Brier score added up over the thresholds. Lower "
          + "is better."],
        ["CRPS from the row scores", "Each row's own CRPS, averaged. The thresholds' total misses it only by what the "
          + "grid leaves out."],
      ],
    ),
    also: [
      "Calibrated is not the same as good: a model can stay below the luck line and still order its rows poorly. Read "
        + "Edit against fit's By threshold mode, and DSC.",
      "The far tail flattens here: few rows pass the highest thresholds, so the line falls toward zero there whatever "
        + "the tail. Exceedance reliability at a high threshold reads the tail.",
      "Each threshold is recalibrated on its own, so a model below the luck line at every threshold can still miss "
        + "the distribution as a whole. The PIT histogram and the Q-Q plot read it whole.",
      "It reads the current model. Edit against fit's By threshold mode compares it with the original.",
    ],
    sources: [
      "Gneiting and Ranjan (2011), Journal of Business & Economic Statistics 29(3): the CRPS as each threshold's "
        + "Brier score, read threshold by threshold.",
      "Gneiting and Resin (2023), Electronic Journal of Statistics 17: threshold calibration, and MCB, DSC and UNC.",
      "Dimitriadis, Gneiting and Jordan (2021), PNAS 118(8): each threshold's recalibration by "
        + "pool-adjacent-violators, and the Brier score's three parts.",
      "Arnold, Walz, Ziegel and Gneiting (2024), Electronic Journal of Statistics 18(2): the CRPS's three parts as "
        + "each threshold's added up, and what reading the thresholds one at a time misses.",
      "Myllymäki et al. (2017), JRSS B 79(2), extending Barnard's (1963) Monte Carlo test: one luck line for the "
        + "whole curve.",
      "Moran, Blei and Ranganath, population predictive checks: the luck line on validation rows.",
    ],
    lineup: false,
  }),
  check_compare_threshold: Object.freeze({
    title: "Edit against fit, By threshold",
    plot: "gain",
    band: [
      "Each threshold asks one question of every row: is the value at most this threshold? The top panel is each "
        + "model's Brier score on that question; added up over every threshold, it is that model's CRPS. Below is original minus current, "
        + "so above zero these rows prefer the current model there. The pale band holds the difference at every threshold at "
        + "once, about 19 times in 20; the darker band, each threshold alone.",
      "Where the pale band clears zero, the gap there is more than luck.",
      "A band that never clears zero is not \"no difference\" when the CRPS line's t is large: a small gap across "
        + "every threshold can be real.",
      BAND_SIZE, COMPARE_SPLIT,
    ],
    shapes: shapeList([
      { name: "Above zero in one range", sketch: (x) => 0.55 * bump(x, 0.62, 0.09), width: (x) => 0.12 + 0.1 * bump(x, 0.35, 0.2),
        means: "These rows prefer the current model's chances of values in that range, and neither side elsewhere.",
        tryText: "Check that the range is where the change moved the distributions." },
      { name: "Below zero in one range", sketch: (x) => -0.55 * bump(x, 0.38, 0.09), width: (x) => 0.12 + 0.1 * bump(x, 0.7, 0.2),
        means: "These rows prefer the original's chances of values in that range, and neither side elsewhere.",
        tryText: "If the change moved those values, it is the cost of your change; if not, a side effect: look at what else "
          + "the change moved." },
      { name: "Crosses zero", sketch: (x) => 0.45 * Math.cos(Math.PI * x), width: () => 0.13,
        means: "A trade-off between low and high values: these rows prefer one model's chances of small values and the "
          + "other's of large ones.",
        tryText: "Read the CRPS line for the whole, and split the gap by a column to see which rows sit where." },
      { name: "Hugs zero inside the band", sketch: (x) => 0.05 * Math.sin(9 * x), width: () => 0.22,
        means: "No gap at any threshold that these rows can detect.",
        tryText: "Read the CRPS line's t: a large t is a small gap across every threshold; a small one means the change is "
          + "free here." },
      { name: "The darker band clears zero, the pale one does not", sketch: (x) => 0.3 * bump(x, 0.5, 0.1),
        width: () => 0.42, inner: () => 0.22,
        means: "At one threshold alone the gap looks real, but across many thresholds a few clear zero by luck.",
        tryText: "Read it as luck, unless the CRPS line's t says otherwise." },
      { name: "Big swings, wide band", sketch: (x) => 0.42 * Math.sin(13 * x), width: () => 0.62,
        means: "Too few rows to tell the current model and the original apart.",
        tryText: "Judge on more rows: a larger validation split." },
    ]),
    numbers: numberList(
      "The CRPS line and its ± come from the row scores, each row's own CRPS. The curves read only the thresholds, "
        + "so their areas approximate the CRPS and, on a coarse grid, need not order the two models as the CRPS line does.",
      [
        ["CRPS line", "The CRPS per row of one model against the other from the row scores, ± its standard error. Both models score the "
          + "same rows, so the noise they share cancels."],
        ["t", "The difference over its standard error. Beyond about 2 either way, the gap is more than luck."],
        ["Split the gap by", "The CRPS difference in each group of a column, with its standard error, t and weight."],
      ],
    ),
    readings: COMPARE_READINGS,
    also: [
      GAP_IS_A_COST,
      "Mean and Quantile modes score one number per row; By threshold scores the whole distribution, so it also sees "
        + "an edit to {param}.",
      "For counts read at each count, each threshold holds from one whole number to the next, so both panels are bars; "
        + "counts read at 200 thresholds are lines on a log scale of 1 + count, from 0, and amounts where some outcomes "
        + "are 0 on a log scale of s + value, from 0, s the first positive threshold.",
    ],
    sources: [
      "Gneiting and Ranjan (2011), Journal of Business & Economic Statistics 29(3): comparing two models threshold by "
        + "threshold.",
      "Gneiting and Raftery (2007), Journal of the American Statistical Association 102: the CRPS is proper, and is "
        + "each threshold's Brier score added up.",
      "Arnold, Walz, Ziegel and Gneiting (2024), Electronic Journal of Statistics 18(2): the CRPS as an integral of "
        + "Brier scores over thresholds.",
      "Montiel Olea and Plagborg-Møller (2019), Journal of Applied Econometrics 34(1): the band for every threshold "
        + "at once.",
      "Diebold and Mariano (1995): the paired standard error.",
    ],
    lineup: false,
  }),
});

/**
 * Whether `kind` has a Reading guide.
 * @param {string} kind @returns {kind is keyof typeof GUIDES}
 */
export const hasGuide = (kind) => Object.hasOwn(GUIDES, kind);
