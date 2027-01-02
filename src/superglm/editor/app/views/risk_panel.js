// @ts-check
/**
 * The Explain tab: up to eight rows at the top, and under them what the session's model draws of
 * each. A SuperGLM's means and waterfall are `risk_mean.js`'s; a SuperLSS has each row's whole
 * predicted distribution (two plots sharing the amount axis, a summary table, and `risk_drivers.js`
 * steps; or `risk_counts.js`'s plot for counts).
 *
 * A splice session's risks are spliced laws (`distribution/splice.js`), rebuilt from each piece's
 * predictors: the threshold is marked on both plots, the table reads the chance above it, and two
 * number boxes take a layer, shaded on both plots, read per risk in the table and checked against
 * the split's rows in a line under it. A splice has no walk.
 *
 * Every SuperLSS family with a distribution function draws. A law is rebuilt from a risk's
 * predictors where the browser has the family's maths (the reply names it in `family`), and read
 * from the table the server sends in each risk's `law` otherwise (distribution/tabulated.js). The
 * amount axis is log10 or linear (chart/amount_axis.js), and every position on it is in its
 * coordinate. The table's mean and spread are the server's `moments` for every family: the CV on a
 * log10 axis, the standard deviation on a linear one.
 *
 * `riskModel` is pure and holds every number the view shows. `renderRiskPanel` draws it and reports
 * what the analyst changes through its handlers; the caller owns the risks and the line.
 */

import { drawnPart, drawnShare, meanAboveZero, medianAboveZero } from "../distribution/families.js";
import { formatAmount, formatChance, parseLine, parseOneInN } from "../distribution/line.js";
import { exceedanceChance, splicedLaw } from "../distribution/splice.js";
import { momentOf, tabulatedCountLaw, tabulatedLaw } from "../distribution/tabulated.js";
import { fmtCount, fmtSignificant, withUnit } from "../format.js";
import { amountAt, axisLabels, axisResolution, axisTicks, fromAxis, roundedAmount, toAxis } from "../chart/amount_axis.js";
import { niceStep } from "../chart/fan.js";
import { el, patchChildren } from "../chart/svg.js";
import { decadeLabel } from "../chart/ridges.js";
import { RISK_IDS } from "../state/risk.js";
import { clampedLaw, lawInputs, lineModel, segmented } from "./distribution_panel.js";
import { CHANCE_TICKS, countColumns, countLaw, drawCounts, orDash } from "./risk_counts.js";
import { driversModel, renderDrivers, shownValue as shown } from "./risk_drivers.js";
import { drawWaterfall, meanTable, waterfallModel } from "./risk_mean.js";
import { tableOf } from "./risk_table.js";

/** @typedef {import('../api/contracts.js').RiskResponse} RiskResponse */
/** @typedef {import('../api/contracts.js').SpliceRiskResponse} SpliceRiskResponse */
/** @typedef {import('../api/contracts.js').MeanRiskResponse} MeanRiskResponse */
/** @typedef {import('../api/contracts.js').SplicePredictors} SplicePredictors */
/** @typedef {RiskResponse | SpliceRiskResponse} AnyRiskResponse a SuperLSS's /risk answer, or a splice's */
/** @typedef {import('../distribution/splice.js').SplicedLaw} SplicedLaw */
/** @typedef {import('../distribution/families.js').LinkSpec} LinkSpec */
/**
 * A layer: where it starts and where it ends, 0 <= attachment < end.
 * @typedef {{attachment: number, end: number}} LayerEnds
 */
/**
 * What a splice's view marks: its threshold, the layer the boxes hold, the line under the
 * table, observed against expected inside that layer, and where the chance above comes from.
 * @typedef {{threshold: number, layer: LayerEnds | null, check: string | null, source: string}} SpliceMarks
 */
/** @typedef {import('../api/contracts.js').RiskFeature} RiskFeature */
/** @typedef {import('../api/contracts.js').RiskProfiles} RiskProfiles */
/** @typedef {import('../api/contracts.js').RiskId} RiskId */
/** @typedef {import('../api/contracts.js').RiskRow} RiskRow */
/** @typedef {import('../api/contracts.js').RiskMoments} RiskMoments */
/** @typedef {import('../api/contracts.js').DistributionLawTable} LawTable */
/** @typedef {import('../api/contracts.js').RiskCountTable} CountTable */
/** @typedef {import('../distribution/families.js').Law} Law */
/** @typedef {import('../distribution/tabulated.js').CountLaw} CountLaw */
/** @typedef {import('./distribution_panel.js').LineState} LineState */
/** @typedef {import('./distribution_panel.js').LineModel} LineModel */
/** @typedef {import('../chart/amount_axis.js').AmountAxis} RiskAxis */
/** @typedef {import('./risk_counts.js').CountCurve} CountCurve */
/** @typedef {{law: Law | null, moments: RiskMoments | null}} AmountSide  one risk under one model; it may have no law */
/** @typedef {{label: string, title: string, read: (value: AmountSide) => number, show: (value: number) => string}} AmountColumn */

/**
 * @typedef {object} RiskCurve
 * @property {RiskId} id
 * @property {string} name
 * @property {Law} law  the model in force
 * @property {Law | null} original  the fitted model's law, where the edits moved this risk
 * @property {RiskMoments | null} moments  the mean and spread in force, from the server
 * @property {RiskMoments | null} originalMoments  the fitted model's, where the edits moved this risk
 * @property {boolean} spreadPinned
 */
/** @typedef {import('./risk_table.js').RiskTable} RiskTable */
/**
 * @typedef {object} RiskModel
 * @property {string | null} empty  the reason the view draws nothing, or null
 * @property {RiskCurve[]} curves  the risks with a distribution to draw
 * @property {CountCurve[] | null} counts  the risks of a model of counts, which has no curves
 * @property {number[] | null} [countEdges]  the count each group of counts starts at, and the one
 *   past the last, where the plot's bars are groups
 * @property {RiskId} selected  the risk the plots fill and the walk ends at
 * @property {LineModel} line
 * @property {RiskAxis | null} axis
 * @property {string | null} unit
 * @property {RiskTable} table
 * @property {string | null} spreadNote
 * @property {string | null} undrawnNote  the risks left out, why, and what to do about it
 * @property {SpliceMarks | null} splice  a splice's marks; null for any other model
 */
/**
 * @typedef {object} RiskHandlers
 * @property {(id: RiskId, column: string, value: number | string) => void} onValue
 * @property {() => void} onAdd  one more risk, a training row drawn at random
 * @property {(id: RiskId) => void} onCopy  one more risk, a copy of this one
 * @property {(id: RiskId) => void} onRemove
 * @property {(id: RiskId) => void} onSelect
 * @property {(start: RiskProfiles["start"]) => void} onStart  where the walk starts
 * @property {(id: RiskId) => void} onReset
 * @property {(id: RiskId) => void} onBookRow
 * @property {(next: LineState) => void} onLine
 * @property {() => void} onRetry
 */
/**
 * @typedef {object} RiskView
 * @property {AnyRiskResponse | MeanRiskResponse | null} reply  the last answer, drawn while a newer one loads
 * @property {boolean} loading
 * @property {string | null} message  what to say instead of the plots
 * @property {boolean} retry  whether `message` offers Retry
 * @property {RiskProfiles} profiles
 * @property {LineState} line
 * @property {number} width  the plots' room in pixels
 * @property {number} height
 * @property {LayerEnds | null} [layer]  a splice's layer, as the last request asked it
 * @property {(layer: LayerEnds | null) => void} [onLayer]  a new layer typed in the boxes
 */

export const RISK_LOADING = "Loading rows...";
export const RISK_FAILED =
  "Explain could not be loaded: the editor's server did not answer. Retry to load it again.";
export const RISK_SUPERSEDED =
  "The request was overtaken by a newer change. Retry to refresh this view.";
export const RISK_UNDRAWABLE =
  "This row's distribution cannot be drawn: a predicted amount leaves the range the browser computes. Change the row's values, or undo the last edit.";
const SPREAD_NOTE =
  "A CV above the largest the view computes is drawn at that limit, and the reported figures are read at that limit rather than the model's own CV.";

/** @param {RiskId} id */
const nameOf = (id) => `Row ${id.toUpperCase()}`;
// The chance axis runs from certain down to 1 in 10,000, as the panel's dot column does.
const CHANCE_FLOOR = -4;
const DEFAULT_PERCENTILE = 0.99;
const SAMPLES = 160;
// A log10 axis is widened to quarter decades; a linear one to round steps, at most this many
// across the amounts it spans.
const AXIS_STEP = 0.25;
const LINEAR_STEPS = 16;
// The chance beyond the amounts the plots span: above them, and on a linear axis below them too.
const TAIL = 10 ** CHANCE_FLOOR;

/** @param {readonly number[]} a @param {readonly number[]} b */
const sameEta = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

/**
 * A law of amounts read from its table; null for a risk without one, or with an empty one: the
 * family has no law there, or its amounts leave float64.
 * @param {LawTable | CountTable | null | undefined} table @param {RiskAxis} axis
 */
function lawOfTable(table, axis) {
  const amounts = /** @type {LawTable | null | undefined} */ (table);
  return amounts?.u.length ? tabulatedLaw(amounts, axis.scale) : null;
}

/**
 * A risk's laws of amounts: in force, and the fitted model's where the edits moved it. They are
 * rebuilt from its predictors where `inputs` gives the family's maths, and read from its tables
 * where `inputs` is null.
 * @param {RiskResponse} reply @param {ReturnType<typeof lawInputs> | null} inputs @param {RiskRow} risk
 * @returns {{law: Law | null, original: Law | null, moved: boolean, spreadPinned: boolean}}
 */
function amountLaws(reply, inputs, risk) {
  const moved = !sameEta(risk.eta.edited, risk.eta.fitted);
  if (inputs === null) {
    const axis = /** @type {RiskAxis} */ (reply.amount_axis);
    return {
      law: lawOfTable(moved ? risk.law?.edited : risk.law?.fitted, axis),
      original: moved ? lawOfTable(risk.law?.fitted, axis) : null,
      moved,
      spreadPinned: false,
    };
  }
  const inForce = clampedLaw(reply, inputs, risk.eta.edited);
  const fitted = moved ? clampedLaw(reply, inputs, risk.eta.fitted) : null;
  return {
    law: inForce.law,
    original: fitted ? fitted.law : null,
    moved,
    spreadPinned: inForce.spreadPinned || Boolean(fitted?.spreadPinned),
  };
}

/**
 * A risk's count law under one model: the negative binomial's from its predictors where the reply
 * names the family, else read from its count table; null for a risk whose parameters cannot be
 * formed, which has no natural values, and where the table is missing or empty.
 * @param {RiskResponse} reply @param {RiskRow} risk @param {"fitted" | "edited"} which
 * @returns {CountLaw | null}
 */
function countLawOf(reply, risk, which) {
  if (reply.family !== null) return risk.natural[which] && countLaw(reply, risk.eta[which]);
  const moved = !sameEta(risk.eta.edited, risk.eta.fitted);
  const table = /** @type {CountTable | null | undefined} */ (which === "edited" && moved ? risk.law?.edited : risk.law?.fitted);
  return table && table.pmf.length ? tabulatedCountLaw(table, risk.moments[which]?.mean ?? null) : null;
}

// The percentiles the table always reads. A line at one of them would repeat its column.
const FIXED_PERCENTILES = [0.5, 0.9, 0.99, 0.995];
const SAME_PERCENTILE = 1e-9;

/**
 * The column the line adds: the chance above an amount; or, in percentile mode, the amount at its
 * percentile, unless a column already reads that percentile. A line written "1 in N" heads its
 * column "1 in N".
 * @template {{law: Law}} T
 * @param {LineModel} line @param {LineState} state
 * @param {(label: string, title: string, p: number) => {label: string, title: string, read: (value: T) => number, show: (value: number) => string}} at
 * @param {readonly number[]} [fixed] the percentiles the table's own columns read
 * @returns {Array<{label: string, title: string, read: (value: T) => number, show: (value: number) => string}>}
 */
export function lineColumn(line, state, at, fixed = FIXED_PERCENTILES) {
  if (line.mode === "amount") {
    return [{
      label: `Above ${line.text}`,
      title: "The chance of an amount above the line.",
      read: ({ law }) => law.sf(line.value),
      show: (p) => formatChance(p, state.style),
    }];
  }
  if (fixed.some((p) => Math.abs(p - line.p) < SAME_PERCENTILE)) return [];
  const oneIn = state.style === "one_in" && 1 - state.value < 0.5;
  return [at(oneIn ? formatChance(1 - state.value, "one_in") : `At ${line.label}`, "The amount at the line's percentile.", line.p)];
}

/**
 * The table's columns for a law of amounts: the mean, fixed points of the law, the line, and the
 * spread, which is the CV on a log10 axis and the standard deviation on a linear one; and the
 * chance of exactly 0 or 1 where a law has one (`ends`). The mean and the spread are the server's. A
 * side with no law reads "—".
 * @param {LineModel} line @param {LineState} state @param {RiskAxis} axis @param {number[]} ends
 * @returns {AmountColumn[]}
 */
function amountColumns(line, state, axis, ends) {
  const resolution = axisResolution(axis);
  const amount = orDash((v) => formatAmount(v, null, resolution));
  /** @param {string} label @param {string} title @param {number} p */
  const at = (label, title, p) => ({ label, title, read: (/** @type {{law: Law}} */ { law }) => law.quantile(p), show: amount });
  const ofLaw = [
    ...ends.map((end) => ({
      label: `Exactly ${end}`,
      title: `The chance of exactly ${end}.`,
      read: (/** @type {{law: Law}} */ { law }) => (end ? law.one ?? 0 : law.zero),
      show: (/** @type {number} */ p) => formatChance(p, state.style),
    })),
    at("Median", "Half of amounts fall below it.", 0.5),
    at("90th", "The 90th percentile: 9 amounts in 10 fall below it.", 0.9),
    at("99th", "The 99th percentile: 99 amounts in 100 fall below it.", 0.99),
    at("99.5th", "The 99.5th percentile: 1 amount in 200 is above it.", 0.995),
    ...lineColumn(line, state, at),
  ];
  return [
    { label: "Mean", title: "The expected amount.", read: ({ moments }) => momentOf(moments?.mean), show: amount },
    ...ofLaw.map((column) => ({
      ...column,
      read: (/** @type {AmountSide} */ { law }) => (law === null ? Number.NaN : column.read({ law })),
      show: orDash(column.show),
    })),
    {
      ...(axis.scale === "linear"
        ? { label: "SD", title: "The standard deviation." }
        : { label: "CV", title: "The coefficient of variation: the standard deviation divided by the mean." }),
      read: ({ moments }) => momentOf(moments?.spread),
      show: orDash((v) => fmtSignificant(v, 3)),
    },
  ];
}

/**
 * The amounts the plots span: to the largest amount exceeded once in 10,000, where the chance
 * plot ends, from the smallest 1st percentile drawn on a log10 axis, or on a linear one from the
 * smallest amount fallen below once in 10,000. The ends are widened to round steps (quarter
 * decades on log10, a 1-2-5 step of about a tenth of the span on linear), so a small change to a
 * risk leaves the axis where it is, and an end float64 cannot hold falls back to the server's axis.
 * @param {RiskCurve[]} curves @param {RiskAxis} axis the server's axis
 * @returns {RiskAxis}
 */
export function plotAxis(curves, axis) {
  const laws = curves.flatMap((curve) => (curve.original ? [curve.law, curve.original] : [curve.law]));
  const linear = axis.scale === "linear";
  // Where a law has a chance of exactly zero, the low end is read from the amounts above zero.
  /** @param {Law} law */
  const lowP = (law) => law.zero + (linear ? TAIL : 0.01) * drawnShare(law);
  // For a share, read the high end from the interior part strictly between 0 and 1.
  /** @param {Law} law */
  const highP = (law) => (linear ? law.zero + (1 - TAIL) * drawnShare(law) : 1 - TAIL);
  // Extend a share's axis to reach each endpoint that carries a point mass.
  const low = Math.min(...laws.map((law) => (linear && law.zero > 0 ? 0 : toAxis(axis, law.quantile(lowP(law))))));
  const high = Math.max(...laws.map((law) => (law.one ? 1 : toAxis(axis, law.quantile(highP(law))))));
  if (linear && !(Number.isFinite(high - low) && high > low)) return axis;
  const step = linear ? niceStep(low, high, LINEAR_STEPS) : AXIS_STEP;
  const min = Number.isFinite(low)
    ? Math.floor(low / step) * step
    : axis.min;
  const max = Number.isFinite(high) ? Math.ceil(high / step) * step : axis.max;
  // The server's lower end on log10 is where its cap on decades puts it.
  const lower = linear ? min : Math.max(axis.min, min);
  return max > lower ? { scale: axis.scale, min: lower, max, clipped_below: false } : axis;
}

/**
 * A splice's axis: `axis`, widened where it ends short of the threshold so the threshold sits at
 * least a quarter decade inside it, and the join and both its marks are always drawn.
 * @param {RiskAxis} axis @param {number} threshold
 * @returns {RiskAxis}
 */
export function withThreshold(axis, threshold) {
  const l = Math.log10(threshold);
  return {
    ...axis,
    min: Math.min(axis.min, Math.ceil(l / AXIS_STEP) * AXIS_STEP - AXIS_STEP),
    max: Math.max(axis.max, Math.floor(l / AXIS_STEP) * AXIS_STEP + AXIS_STEP),
  };
}

/**
 * The amounts to label, each at its axis coordinate `t`. On log10, whole decades, with 2 and 5
 * between them where a decade is wide enough to hold them, or every few decades where it is
 * narrow; on linear, round steps written in one unit.
 * @param {RiskAxis} axis @param {number} plotWidth @param {string | null} unit
 * @returns {Array<{t: number, label: string}>}
 */
export function amountTicks(axis, plotWidth, unit) {
  if (axis.scale === "linear") {
    const ticks = axisTicks(axis, plotWidth, 56);
    const labels = axisLabels(axis, ticks, unit);
    return ticks.map((t, i) => ({ t, label: labels[i] }));
  }
  const perDecade = plotWidth / (axis.max - axis.min);
  if (perDecade < 150) {
    return axisTicks(axis, plotWidth, 56).map((decade) => ({ t: decade, label: decadeLabel(decade, unit) }));
  }
  const ticks = [];
  for (let decade = Math.floor(axis.min); decade <= Math.ceil(axis.max); decade += 1) {
    for (const mantissa of [1, 2, 5]) {
      const t = decade + Math.log10(mantissa);
      if (t < axis.min || t > axis.max) continue;
      ticks.push({ t, label: mantissa === 1 ? decadeLabel(decade, unit) : compactAmount(mantissa * 10 ** decade, unit) });
    }
  }
  return ticks;
}

/** @param {number} v @param {string | null} unit */
function compactAmount(v, unit) {
  const [scaled, suffix] = v >= 1e6 ? [v / 1e6, "m"] : v >= 1e3 ? [v / 1e3, "k"] : [v, ""];
  return withUnit(`${Number(scaled.toPrecision(3))}${suffix}`, unit);
}

// The percentiles a splice's table always reads.
const SPLICE_PERCENTILES = [0.5, 0.99, 0.995];
// Where a splice's chance above the threshold comes from, by method.
export const SPLICE_SOURCE = Object.freeze({
  split: "The chance of passing the threshold comes from its own model.",
  layer: "The chance of passing the threshold comes from the model for values up to the threshold: its own chance of an amount above it.",
});

/** @param {AnyRiskResponse | MeanRiskResponse} reply @returns {reply is SpliceRiskResponse} */
export const isSpliceRisk = (reply) => "splice" in reply && reply.splice !== null && typeof reply.splice === "object";

/** @param {SplicePredictors} a @param {SplicePredictors} b */
const samePieces = (a, b) => sameEta(a.body, b.body) && sameEta(a.tail, b.tail) && a.exceedance === b.exceedance;

/**
 * One risk's spliced law from its pieces' predictors; or, where the chance above the threshold
 * cannot be formed at its predictor, why not.
 * @param {SpliceRiskResponse["splice"]} facts @param {SplicePredictors} pieces
 * @returns {{ok: true, law: SplicedLaw} | {ok: false, reason: string}}
 */
export function spliceLaw(facts, pieces) {
  const q = facts.method === "split" ? exceedanceChance(pieces.exceedance ?? Number.NaN, facts.exceedance_link) : null;
  if (q !== null && q.kind === "not_drawn") return { ok: false, reason: q.reason };
  // Only an unavailable answer names no body family.
  if (facts.body_family === null) return { ok: false, reason: "This splice has no distribution to draw." };
  const law = splicedLaw({
    u: facts.threshold,
    method: facts.method,
    body: { family: facts.body_family, eta: pieces.body, links: /** @type {readonly LinkSpec[]} */ (facts.body_links) },
    tail: { eta: pieces.tail, links: /** @type {readonly LinkSpec[]} */ (facts.tail_links) },
    q,
  });
  return { ok: true, law };
}

/** An amount in the line under the table: its unit, and every whole digit. @param {number} v @param {string | null} unit */
const wholeAmount = (v, unit) => withUnit(fmtCount(v), unit);

/**
 * The line under a splice's table: observed against expected inside the layer over the split's
 * rows, how many rows reach its start and the rows left out, or why the split cannot be read;
 * null where the answer is for another layer.
 * @param {SpliceRiskResponse["layer_check"]} check @param {LayerEnds | null} layer @param {string | null} unit
 * @returns {string | null}
 */
export function layerCheckText(check, layer, unit) {
  if (!check || !layer || check.attachment !== layer.attachment || check.end !== layer.end) return null;
  const { observed, expected, rows_reaching: reaching } = check;
  if (observed === null || expected === null || reaching === null) return `${check.label}: ${check.reason ?? ""}`;
  const ratio = expected > 0 ? ` (ratio ${fmtSignificant(observed / expected, 3)})` : "";
  const rows = reaching === 1 ? "1 row reaches" : `${fmtCount(reaching)} rows reach`;
  const left = check.left_out ? ` ${check.left_out}` : "";
  return `${check.label}: observed inside the layer ${wholeAmount(observed, unit)}, expected ` +
    `${wholeAmount(expected, unit)}${ratio}; ${rows} ${wholeAmount(check.attachment, unit)}.${left}`;
}

/**
 * The table's columns for a spliced law: its mean, its chance above the threshold, fixed
 * percentiles, the line, unless it sits at the threshold, and the layer once the boxes hold one.
 * @param {LineModel} line @param {LineState} state @param {number} threshold
 * @param {"split" | "layer"} method @param {LayerEnds | null} layer @param {string | null} unit
 */
function spliceColumns(line, state, threshold, method, layer, unit) {
  /** @param {number} v */
  const amount = (v) => formatAmount(v, null);
  /** @param {string} label @param {string} title @param {number} p */
  const at = (label, title, p) => ({ label, title, read: (/** @type {{law: SplicedLaw}} */ { law }) => law.quantile(p), show: amount });
  return [
    { label: "Mean", title: "The expected amount.", read: (/** @type {{law: SplicedLaw}} */ { law }) => law.mean, show: amount },
    {
      label: "Above the threshold",
      title: `The chance of an amount above the threshold, from ${method === "split" ? "its own model" : "the model for values up to the threshold"}.`,
      read: (/** @type {{law: SplicedLaw}} */ { law }) => law.above,
      show: (/** @type {number} */ p) => formatChance(p, state.style),
    },
    at("Median", "Half of amounts fall below it.", 0.5),
    at("99th", "The 99th percentile: 99 amounts in 100 fall below it.", 0.99),
    at("99.5th", "The 99.5th percentile: 1 amount in 200 is above it.", 0.995),
    ...(line.mode === "amount" && line.value === threshold ? [] : lineColumn(line, state, at, SPLICE_PERCENTILES)),
    ...(layer
      ? [{
        label: "In the layer",
        title: `The expected amount inside the layer from ${wholeAmount(layer.attachment, unit)} to ${wholeAmount(layer.end, unit)}, per row.`,
        read: (/** @type {{law: SplicedLaw}} */ { law }) => law.layer(layer.attachment, layer.end),
        show: amount,
      }]
      : []),
  ];
}

/**
 * Every number a splice's view shows.
 * @param {SpliceRiskResponse} reply @param {LineState} state @param {RiskId} [selected]
 * @param {LayerEnds | null} [layer]
 * @returns {RiskModel}
 */
function spliceRiskModel(reply, state, selected, layer = null) {
  const unit = reply.amount_unit;
  const risks = reply.risks.slice(0, RISK_IDS.length);
  const ids = risks.map((risk, i) => risk.id ?? RISK_IDS[i]);
  const chosen = selected !== undefined && ids.includes(selected) ? selected : ids[0] ?? "a";
  /** @param {string} reason @returns {RiskModel} */
  const empty = (reason) => ({
    empty: reason, curves: [], counts: null, selected: chosen, line: lineModel(reply, state), axis: null, unit,
    table: { unit, columns: [], rows: [] }, spreadNote: null, undrawnNote: null, splice: null,
  });
  if (reply.kind !== "splice" || !reply.amount_axis || !risks.length) {
    return empty(reply.reason ?? "This splice has no distribution to draw.");
  }
  /** @type {Array<{id: RiskId, inForce: {law: SplicedLaw}, original: {law: SplicedLaw} | null}>} */
  const sides = [];
  for (const [i, risk] of risks.entries()) {
    const inForce = spliceLaw(reply.splice, risk.pieces.edited);
    if (!inForce.ok) return empty(inForce.reason);
    let original = null;
    if (!samePieces(risk.pieces.edited, risk.pieces.fitted)) {
      const fitted = spliceLaw(reply.splice, risk.pieces.fitted);
      if (!fitted.ok) return empty(fitted.reason);
      original = { law: fitted.law };
    }
    sides.push({ id: ids[i], inForce: { law: inForce.law }, original });
  }
  /** @type {RiskCurve[]} */
  const curves = sides.map((side) => ({
    id: side.id, name: nameOf(side.id), law: side.inForce.law, original: side.original?.law ?? null,
    moments: null, originalMoments: null, spreadPinned: false,
  }));
  const axis = withThreshold(plotAxis(curves, reply.amount_axis), reply.splice.threshold);
  const line = lineModel({ amount_unit: unit, amount_axis: axis }, state);
  return {
    empty: null,
    curves,
    counts: null,
    selected: chosen,
    line,
    axis,
    unit,
    table: tableOf(sides, spliceColumns(line, state, reply.splice.threshold, reply.splice.method, layer, unit), unit),
    spreadNote: null,
    undrawnNote: null,
    splice: {
      threshold: reply.splice.threshold, layer, check: layerCheckText(reply.layer_check, layer, unit),
      source: SPLICE_SOURCE[reply.splice.method],
    },
  };
}

/**
 * What the line is drawn on: the axis, and whether the laws are read from tables, whose
 * percentiles reach one in a million either way.
 * @param {AnyRiskResponse} reply @param {RiskAxis | null} axis
 */
const lineSource = (reply, axis) => ({
  amount_unit: reply.amount_unit, amount_axis: axis, laws: !isSpliceRisk(reply) && reply.family === null ? true : null,
});

/**
 * The risks left out, why, and what to do: null where every risk is drawn. A risk the fitted model
 * draws was lost to an edit.
 * @param {Array<{id: RiskId, lost: boolean, byEdit: boolean}>} risks
 */
function undrawnText(risks) {
  const lost = risks.filter((risk) => risk.lost);
  if (!lost.length) return null;
  const names = lost.map((risk) => risk.id.toUpperCase()).join(", ");
  return `Not drawn: row${lost.length === 1 ? "" : "s"} ${names}. A distribution is left out where its amounts are too large or too small to compute, or a parameter is outside the values it can take. ` +
    (lost.some((risk) => risk.byEdit) ? "Undo the last edit or make it smaller." : "Choose values nearer the training data.");
}

/**
 * Every number the view shows.
 * @param {AnyRiskResponse} reply @param {LineState} state
 * @param {RiskId} [selected] the first risk where the reply holds no such risk
 * @param {LayerEnds | null} [layer] a splice's layer
 * @returns {RiskModel}
 */
export function riskModel(reply, state, selected, layer = null) {
  if (isSpliceRisk(reply)) return spliceRiskModel(reply, state, selected, layer);
  const unit = reply.amount_unit;
  const risks = reply.risks.slice(0, RISK_IDS.length);
  const ids = risks.map((risk, i) => risk.id ?? RISK_IDS[i]);
  const chosen = selected !== undefined && ids.includes(selected) ? selected : ids[0] ?? "a";
  const unplacedLine = () => lineModel(lineSource(reply, reply.amount_axis), state);
  if (reply.kind === "counts") {
    const groups = reply.count_groups ?? null;
    const moved = risks.map((risk) => !sameEta(risk.eta.edited, risk.eta.fitted));
    const counts = risks.map((risk, i) => ({
      id: ids[i],
      name: nameOf(ids[i]),
      inForce: countLawOf(reply, risk, "edited"),
      original: moved[i] ? countLawOf(reply, risk, "fitted") : null,
      grouped: groups && { inForce: (groups.edited ?? groups.fitted)[i], original: moved[i] ? groups.fitted[i] : null },
    }));
    const sides = risks.map((risk, i) => ({
      id: ids[i],
      inForce: { law: counts[i].inForce, natural: risk.natural.edited },
      original: moved[i] ? { law: counts[i].original, natural: risk.natural.fitted } : null,
    }));
    return {
      empty: null, curves: [], counts, countEdges: groups?.edges ?? null, selected: chosen, line: unplacedLine(), axis: null, unit,
      table: tableOf(sides, countColumns(reply, state.style), unit), spreadNote: null, splice: null,
      undrawnNote: undrawnText(counts.map((curve, i) => ({ id: curve.id, lost: curve.inForce === null, byEdit: moved[i] && curve.original !== null }))),
    };
  }
  if (reply.kind === "unavailable" || !reply.amount_axis || !risks.length) {
    return {
      empty: reply.reason ?? "This model has no distribution to draw.",
      curves: [], counts: null, selected: chosen, line: unplacedLine(), axis: null, unit,
      table: { unit, columns: [], rows: [] }, spreadNote: null, undrawnNote: null, splice: null,
    };
  }
  const inputs = reply.family === null ? null : lawInputs(reply);
  const laws = risks.map((risk) => amountLaws(reply, inputs, risk));
  const curves = risks.flatMap((risk, i) => {
    const { law, original, spreadPinned } = laws[i];
    /** @type {RiskCurve[]} */
    const drawn = law === null ? [] : [{
      id: ids[i], name: nameOf(ids[i]), law, original,
      moments: risk.moments.edited,
      originalMoments: original ? risk.moments.fitted : null,
      spreadPinned,
    }];
    return drawn;
  });
  if (!curves.length) throw new RangeError("riskModel: no row has a distribution to draw");
  const axis = plotAxis(curves, reply.amount_axis);
  const line = lineModel(lineSource(reply, axis), state);
  const ends = axis.scale === "linear" ? [0, 1].filter((end) => curves.some(({ law }) => (end ? law.one : law.zero))) : reply.atom ? [0] : [];
  const sides = risks.map((risk, i) => ({
    id: ids[i],
    inForce: { law: laws[i].law, moments: risk.moments.edited },
    original: laws[i].moved ? { law: laws[i].original, moments: risk.moments.fitted } : null,
  }));
  return {
    empty: null,
    curves,
    counts: null,
    selected: chosen,
    line,
    axis,
    unit,
    table: tableOf(sides, amountColumns(line, state, axis, ends), unit),
    spreadNote: curves.some((curve) => curve.spreadPinned) ? SPREAD_NOTE : null,
    undrawnNote: undrawnText(laws.map(({ law, original }, i) => ({ id: ids[i], lost: law === null, byEdit: original !== null }))),
    splice: null,
  };
}

/**
 * The model, or the message to show instead when a law refuses its predictors.
 * @param {AnyRiskResponse} reply @param {LineState} state @param {RiskId} [selected]
 * @param {LayerEnds | null} [layer] a splice's layer
 * @returns {{ok: true, model: RiskModel} | {ok: false, message: string}}
 */
export function guardedRiskModel(reply, state, selected, layer = null) {
  try {
    return { ok: true, model: riskModel(reply, state, selected, layer) };
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return { ok: false, message: RISK_UNDRAWABLE };
  }
}

/**
 * The density of the axis coordinate at `t` (log10 of the amount, or the amount on a linear
 * axis), given that the amount is above zero: a law with a chance of exactly zero is drawn over
 * its positive part, so every curve has an area of one.
 * @param {Law} law @param {number} t
 */
export const densityAbove = (law, t) => 10 ** law.log10Density(t) / drawnShare(law);

/** Half-width of a boundary bar at 0 or 1 (and half the spacing between adjacent risks' bars). */
const BAR = 4;

/**
 * Draw bars at 0 and 1 for a share's boundary chances, scaled to the plot height,
 * labelling the selected risk's bars.
 * @param {Element} into @param {Array<{curve: RiskCurve, chosen: boolean}>} sampled
 * @param {ReturnType<typeof riskScales>} scales @param {{top: number, bottom: number}} plot
 * @param {LineState["style"]} style
 */
function drawMasses(into, sampled, scales, plot, style) {
  sampled.forEach(({ curve, chosen }, i) => {
    for (const [at, chance] of [[0, curve.law.zero], [1, curve.law.one ?? 0]]) {
      if (!(chance > 0)) continue;
      const height = Math.max(1, chance * (plot.bottom - plot.top));
      const x = scales.x(at) + (at ? -1 : 1) * i * 2 * BAR;
      const bar = { x: x - BAR, y: plot.bottom - height, width: 2 * BAR, height, "data-risk": curve.id };
      const label = `${formatChance(chance, style)} exactly ${at}`;
      const node = add(into, "rect", { ...bar, class: `risk-count-bar risk-mass${chosen ? " is-selected" : ""}` });
      add(node, "title", {}, `${curve.name}: ${label}`);
      if (chosen) {
        add(into, "text", { x: x + (at ? -7 : 7), y: bar.y - 4, class: "dist-readout", "text-anchor": at ? "end" : "start" }, label);
      }
    }
  });
}

// Right of a splice's join by this much in log10 amount, the density is the tail's: the amount is
// u (1 + 2.3e-12), above u in float64 at every threshold, and nothing a plot can show away from u.
const PAST_JOIN = 1e-12;
// A tail whose scale is small beside u falls away within a sliver of one grid step, so right of
// the join it is sampled at offsets growing by this ratio from PAST_JOIN until their spacing
// reaches the grid's: a line through the samples follows the fall at any scale, for about 70
// more samples.
const PAST_JOIN_RATIO = Math.SQRT2;

/**
 * A law sampled across the axis, at coordinates `t`: its density given an amount above zero, and
 * log10 of the chance of an amount above each point, the chance of zero included. Where the density
 * jumps at `join`, a coordinate inside the axis, it is sampled at the join from each side, and `cut`
 * is the index of the first sample right of it: a line through the density breaks there.
 * @param {Law} law @param {RiskAxis} axis @param {number} [samples] @param {number | null} [join]
 * @returns {{t: number[], density: number[], chance: number[], cut: number | null}}
 */
export function sampleLaw(law, axis, samples = SAMPLES, join = null) {
  const span = axis.max - axis.min;
  let t = Array.from({ length: samples + 1 }, (_, j) => axis.min + (span * j) / samples);
  let cut = null;
  if (join !== null && join > axis.min && join < axis.max) {
    const below = t.filter((v) => v < join);
    const reach = Math.min(span / samples / (PAST_JOIN_RATIO - 1), axis.max - join);
    const above = t.filter((v) => v >= join + reach);
    const near = [];
    for (let d = PAST_JOIN; d < reach; d *= PAST_JOIN_RATIO) near.push(join + d);
    cut = below.length + 1;
    t = [...below, join, ...near, ...above];
  }
  return {
    t,
    density: t.map((v) => densityAbove(law, v)),
    chance: t.map((v) => Math.log10(law.sf(fromAxis(axis, v)))),
    cut,
  };
}

/**
 * The density axis's ticks: round steps of 1, 2 or 5, two to six of them up to the peak.
 * @param {number} peak the largest density drawn
 * @returns {number[]}
 */
export function densityTicks(peak) {
  if (!(peak > 0) || !Number.isFinite(peak)) return [];
  const decade = 10 ** Math.floor(Math.log10(peak / 3));
  const step = [1, 2, 5, 10].map((m) => m * decade).find((candidate) => peak / candidate <= 6) ?? decade;
  return Array.from({ length: Math.floor(peak / step) }, (_, i) => Number(((i + 1) * step).toPrecision(12)));
}

/**
 * Where the plots sit in an SVG of `width` by `height`: the density above, the chance below, one
 * amount axis. The two share what the title rows and the axis leave of the height.
 * @param {number} width @param {number} [height]
 */
export function riskLayout(width, height = 406) {
  const left = 58;
  const right = Math.max(left + 120, width - 18);
  const each = Math.max(110, (height - 120) / 2);
  const density = { top: 30, bottom: 30 + each };
  const chance = { top: density.bottom + 46, bottom: density.bottom + 46 + each };
  return { width, left, right, density, chance, axisY: chance.bottom + 16, total: chance.bottom + 44 };
}

/**
 * The scales of the two plots.
 * @param {RiskAxis} axis @param {ReturnType<typeof riskLayout>} layout @param {number} peak the
 *   largest density drawn
 */
export function riskScales(axis, layout, peak) {
  const span = axis.max - axis.min;
  const px = layout.right - layout.left;
  const { density, chance } = layout;
  return {
    /** @param {number} t an axis coordinate */
    x: (t) => layout.left + ((t - axis.min) / span) * px,
    /** @param {number} x */
    t: (x) => axis.min + ((x - layout.left) / px) * span,
    /** @param {number} d */
    density: (d) => density.bottom - (d / peak) * (density.bottom - density.top) * 0.94,
    /** @param {number} c log10 chance */
    chance: (c) => chance.top + (Math.max(c, CHANCE_FLOOR) / CHANCE_FLOOR) * (chance.bottom - chance.top),
    /** @param {number} y */
    chanceAt: (y) => (CHANCE_FLOOR * (y - chance.top)) / (chance.bottom - chance.top),
  };
}

/**
 * The line a press on the plots asks for: the amount under the pointer, or, in percentile mode on
 * the chance plot, the percentile whose chance above is the one under the pointer.
 * @param {RiskAxis} axis @param {ReturnType<typeof riskLayout>} layout @param {LineState} state
 * @param {number} x @param {number} y
 * @returns {LineState | null}
 */
export function lineAt(axis, layout, state, x, y) {
  if (x < layout.left || x > layout.right) return null;
  const scales = riskScales(axis, layout, 1);
  if (state.mode === "amount") {
    if (y < layout.density.top || y > layout.chance.bottom) return null;
    const t = scales.t(x);
    return { ...state, value: axis.scale === "linear" ? amountAt(axis, t) : Number(fromAxis(axis, t).toPrecision(3)) };
  }
  if (y < layout.chance.top || y > layout.chance.bottom) return null;
  const chance = 10 ** scales.chanceAt(y);
  return { ...state, value: 1 - Number(chance.toPrecision(3)) };
}

// A number whose whole part is grouped in threes by commas, or by spaces.
const GROUPED = /^[+-]?\d{1,3}(?:(?:,\d{3})+|(?:\s\d{3})+)(?:\.\d*)?$/;

/**
 * The layer the two boxes hold: both empty is no layer; a number in each, a start of 0 or more
 * and an end above it, is one. A comma or space in a number must group its digits in threes. Anything else is not read, and `hint` says why; `incomplete` is
 * a box still to fill.
 * @param {string} attachment @param {string} end
 * @returns {{ok: true, layer: LayerEnds | null} | {ok: false, hint: string, incomplete: boolean}}
 */
export function parseLayer(attachment, end) {
  const texts = [attachment, end].map((text) => text.trim());
  if (texts.every((text) => text === "")) return { ok: true, layer: null };
  if (texts[0] === "") return { ok: false, hint: "Enter where the layer starts.", incomplete: true };
  if (texts[1] === "") return { ok: false, hint: "Enter where the layer ends.", incomplete: true };
  const values = [];
  for (const [i, text] of texts.entries()) {
    const which = i === 0 ? "start" : "end";
    // A comma or space only groups digits in threes: "2,5" is not read as 25.
    if (/[\s,]/.test(text) && !GROUPED.test(text)) {
      return { ok: false, hint: `"${text}": a comma or space separates digits in groups of three, as in 25,000. Enter the layer's ${which} as a number.`, incomplete: false };
    }
    const value = Number(text.replace(/[\s,]/g, ""));
    if (!Number.isFinite(value)) {
      return { ok: false, hint: `"${text}" is not a number: enter the layer's ${which} as a number.`, incomplete: false };
    }
    values.push(value);
  }
  const [a, b] = values;
  if (a < 0) return { ok: false, hint: "A layer starts at 0 or above.", incomplete: false };
  if (!(b > a)) return { ok: false, hint: "A layer ends above where it starts.", incomplete: false };
  return { ok: true, layer: { attachment: a, end: b } };
}

/** @param {LayerEnds | null | undefined} a @param {LayerEnds | null | undefined} b */
export const sameLayer = (a, b) => (a ?? null) === (b ?? null) ||
  (a != null && b != null && a.attachment === b.attachment && a.end === b.end);

// ---------------------------------------------------------------------------------------------
// The view

/**
 * @typedef {object} RiskNodes
 * @property {HTMLElement} note
 * @property {HTMLElement} noteText
 * @property {HTMLButtonElement} retry
 * @property {HTMLElement} rowsHost
 * @property {HTMLElement} levelsNote  the levels left out of the lists, and why
 * @property {HTMLTableElement} rows  a row of controls per risk
 * @property {HTMLButtonElement} addButton
 * @property {string} rowsKey  the features and risks the rows were built for
 * @property {HTMLElement} main  the plots beside the table and the walk
 * @property {HTMLButtonElement[]} modeButtons
 * @property {HTMLButtonElement[]} styleButtons
 * @property {HTMLInputElement} box  the line's value, as a number alone
 * @property {HTMLElement} boxPrefix  the fixed "1 in" before a box that takes only N
 * @property {HTMLElement} boxUnit  the amount's unit, after the box
 * @property {HTMLElement} hint
 * @property {string | null} invalid  why the box's text was not read, while it stands
 * @property {{amount: number | null, percentile: number | null}} remembered  the last line of each kind
 * @property {{state: LineState, reply: AnyRiskResponse} | null} current
 * @property {HTMLElement} plotsHost  the plots are drawn its width and height
 * @property {SVGSVGElement} plots
 * @property {HTMLTableElement} table
 * @property {HTMLElement} startBar  where the walk starts, where there is a choice
 * @property {HTMLButtonElement[]} startButtons
 * @property {HTMLElement} drivers  the walk to the selected risk
 * @property {AnyRiskResponse | null} driversOf  the reply the walk was drawn from
 * @property {string} driversKey  the risk it ends at and where it starts
 * @property {RiskHandlers | null} handlers
 * @property {(x: number, y: number) => LineState | null} drag
 * @property {HTMLElement} layerBar  a splice's layer boxes
 * @property {HTMLInputElement} layerFrom
 * @property {HTMLInputElement} layerTo
 * @property {HTMLElement[]} layerUnits  the amount's unit, after each box
 * @property {HTMLElement} layerHint
 * @property {{hint: string, incomplete: boolean} | null} layerInvalid  why the boxes were not read, while they stand
 * @property {LayerEnds | null} layer  the layer the view last drew
 * @property {((layer: LayerEnds | null) => void) | null} onLayer
 * @property {HTMLElement} layerCheck  the line under the table
 * @property {HTMLElement} source  where a splice's chance above the threshold comes from
 */

/** @type {WeakMap<HTMLElement, RiskNodes>} */
const MOUNTED = new WeakMap();
const DIAMOND = "M0,-4.5 L4.5,0 L0,4.5 L-4.5,0 Z";
// Letters over the curves keep at least this many pixels between them.
const LETTER_GAP = 12;
const ICONS = /** @type {const} */ ({
  add: "M5 12h14M12 5v14",
  book: "M16 3h5v5M4 20 21 3M21 16v5h-5M15 15l6 6M4 4l5 5",
  copy: "M9 9h11v11H9zM5 15H4V4h11v1",
  reset: "M3 12a9 9 0 1 0 3-6.7L3 8M3 3v5h5",
  remove: "M18 6 6 18M6 6l12 12",
});
const ADD_LABEL = "Add a random training row";
const COPY_LABEL = "Copy this row to change a value and compare";
const FULL_LABEL = `The tab holds up to ${RISK_IDS.length} rows`;

/**
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag @param {Record<string, string>} attrs @param {string} [content]
 * @returns {HTMLElementTagNameMap[K]}
 */
function html(tag, attrs, content) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (content !== undefined) node.textContent = content;
  return node;
}

/**
 * @param {Element} parent @param {string} tag @param {Record<string, string | number>} attrs
 * @param {string} [content]
 */
function add(parent, tag, attrs, content) {
  const node = el(tag, attrs);
  if (content !== undefined) node.textContent = content;
  parent.appendChild(node);
  return node;
}

/** A button that is an icon alone, named on hover. @param {keyof typeof ICONS} name @param {string} label @param {RiskId} [id] */
function iconButton(name, label, id) {
  const button = html("button", {
    type: "button", class: "risk-icon-button", "data-risk-action": name, title: label, "aria-label": label,
    ...(id ? { "data-risk": id } : {}),
  });
  const svg = el("svg", { class: "risk-icon", viewBox: "0 0 24 24", "aria-hidden": "true" });
  svg.appendChild(el("path", { d: ICONS[name] }));
  button.append(svg);
  return button;
}

/** @param {HTMLElement} root @returns {RiskNodes} */
function mount(root) {
  const known = MOUNTED.get(root);
  if (known) return known;
  root.textContent = "";
  const note = html("div", { class: "distribution-message risk-note", hidden: "" });
  const noteText = html("p", {});
  const retry = html("button", { type: "button", class: "evidence-retry", hidden: "" }, "Retry");
  note.append(noteText, retry);
  const rowsHost = html("div", { class: "risk-rows-host", hidden: "" });
  const rows = html("table", { class: "risk-rows" });
  const addButton = iconButton("add", ADD_LABEL);
  addButton.classList.add("risk-add");
  rowsHost.append(rows, addButton);
  const levelsNote = html("p", { class: "distribution-hint risk-levels-note", hidden: "" });

  const main = html("div", { class: "risk-main" });
  const pane = html("div", { class: "risk-plots-pane" });
  const bar = html("div", { class: "distribution-bar risk-linebar" });
  const mode = segmented("What the line marks", [["amount", "Amount"], ["percentile", "Percentile"]], "mode");
  const style = segmented("Show chances as", [["percent", "%"], ["one_in", "1 in N"]], "style");
  const boxLabel = html("label", { class: "distribution-line-control" });
  const boxPrefix = html("span", { class: "distribution-line-prefix", hidden: "" }, "1 in");
  const box = html("input", {
    type: "text", class: "distribution-line-input", inputmode: "decimal", spellcheck: "false",
    autocomplete: "off", "aria-label": "Line value: an amount like 25k, or a percentile like 99.5 or 1 in 200",
  });
  const boxUnit = html("span", { class: "distribution-line-unit", hidden: "" });
  boxLabel.append(boxPrefix, box, boxUnit);
  bar.append(mode.group, boxLabel, style.group);
  const hint = html("p", { class: "distribution-hint", "aria-live": "polite", hidden: "" });
  const plotsHost = html("div", { class: "risk-plots-host" });
  const plots = /** @type {SVGSVGElement} */ (el("svg", { class: "risk-plots", role: "img" }));
  plotsHost.append(plots);
  // A splice's layer: two boxes that hold a number alone, the unit beside each.
  const layerBar = html("div", { class: "distribution-bar risk-layerbar", hidden: "" });
  /** @param {"attachment" | "end"} which @param {string} label */
  const layerBox = (which, label) => html("input", {
    type: "text", class: "risk-layer-input", inputmode: "decimal", spellcheck: "false",
    autocomplete: "off", "data-layer": which, "aria-label": label,
  });
  const layerFrom = layerBox("attachment", "Layer start: an amount, as a number");
  const layerTo = layerBox("end", "Layer end: an amount, as a number");
  const layerUnits = [0, 1].map(() => html("span", { class: "distribution-line-unit", hidden: "" }));
  const layerControl = (/** @type {HTMLInputElement} */ box, /** @type {HTMLElement} */ unit) => {
    const label = html("label", { class: "distribution-line-control" });
    label.append(box, unit);
    return label;
  };
  layerBar.append(
    html("span", { class: "risk-layer-label" }, "Layer from"), layerControl(layerFrom, layerUnits[0]),
    html("span", { class: "risk-layer-label" }, "to"), layerControl(layerTo, layerUnits[1]),
    html("span", { class: "risk-layer-note" }, "the expected amount inside the layer, per row")
  );
  const layerHint = html("p", { class: "distribution-hint", "aria-live": "polite", hidden: "" });
  pane.append(bar, hint, plotsHost, layerBar, layerHint);
  const side = html("div", { class: "risk-side" });
  const table = html("table", { class: "risk-table" });
  const layerCheck = html("p", { class: "risk-layer-check", hidden: "" });
  const source = html("p", { class: "risk-layer-check risk-splice-source", hidden: "" });
  const startBar = html("div", { class: "distribution-bar risk-startbar", hidden: "" });
  const start = segmented("Start from", [["reference", "Reference"], ["first", "A"]], "start");
  startBar.append(html("span", { class: "risk-layer-label" }, "Start from"), start.group);
  const drivers = html("section", { class: "risk-drivers" });
  side.append(table, source, layerCheck, startBar, drivers);
  main.append(pane, side);
  root.append(rowsHost, levelsNote, note, main);

  /** @type {RiskNodes} */
  const nodes = {
    note, noteText, retry, rowsHost, levelsNote, rows, addButton, rowsKey: "", main,
    modeButtons: mode.buttons, styleButtons: style.buttons, box, boxPrefix, boxUnit, hint,
    invalid: null, remembered: { amount: null, percentile: null }, current: null,
    plotsHost, plots, table, startBar, startButtons: start.buttons, drivers, driversOf: null, driversKey: "", handlers: null, drag: () => null,
    layerBar, layerFrom, layerTo, layerUnits, layerHint, layerInvalid: null, layer: null, onLayer: null, layerCheck, source,
  };
  bindLineControls(nodes);
  bindLayerControls(nodes);
  for (const button of start.buttons) {
    button.addEventListener("click", () =>
      nodes.handlers?.onStart(/** @type {RiskProfiles["start"]} */ (button.dataset.start)));
  }
  retry.addEventListener("click", () => nodes.handlers?.onRetry());
  rowsHost.addEventListener("change", (event) => onRowChange(nodes, event));
  rowsHost.addEventListener("click", (event) => onRowClick(nodes, event));
  // Working in a risk's row selects that risk.
  rowsHost.addEventListener("focusin", (event) => {
    const row = event.target instanceof Element ? event.target.closest("tr[data-risk-row]") : null;
    if (row instanceof HTMLElement) nodes.handlers?.onSelect(/** @type {RiskId} */ (row.dataset.riskRow));
  });
  bindLineDrag(nodes);
  MOUNTED.set(root, nodes);
  return nodes;
}

/** The line's controls: what it marks, its value, and how chances are written. @param {RiskNodes} nodes */
function bindLineControls(nodes) {
  for (const button of nodes.modeButtons) {
    button.addEventListener("click", () => {
      const current = nodes.current;
      const mode = /** @type {"amount" | "percentile"} */ (button.dataset.mode);
      if (!current || current.state.mode === mode) return;
      nodes.invalid = null;
      const value = nodes.remembered[mode] ??
        (mode === "amount" ? defaultRiskLine(current.reply).value : DEFAULT_PERCENTILE);
      nodes.handlers?.onLine({ ...current.state, mode, value });
    });
  }
  for (const button of nodes.styleButtons) {
    button.addEventListener("click", () => {
      const current = nodes.current;
      const style = /** @type {"percent" | "one_in"} */ (button.dataset.style);
      if (current && current.state.style !== style) nodes.handlers?.onLine({ ...current.state, style });
    });
  }
  nodes.box.addEventListener("keydown", (event) => {
    if (event.key === "Enter") nodes.box.blur();
  });
  nodes.box.addEventListener("change", () => {
    const current = nodes.current;
    if (!current) return;
    const oneInN = current.state.mode === "percentile" && current.state.style === "one_in";
    const parsed = oneInN
      ? parseOneInN(nodes.box.value)
      : parseLine(nodes.box.value, current.state.mode, current.reply.amount_unit, current.reply.amount_axis?.scale === "linear");
    nodes.invalid = parsed.ok ? null : parsed.hint;
    if (parsed.ok) nodes.handlers?.onLine({ ...current.state, mode: parsed.mode, value: parsed.value });
    else syncLine(nodes, lineModel(lineSource(current.reply, current.reply.amount_axis), current.state), current.state, current.reply, null);
  });
}

/**
 * Keeps the line's controls in step with the line. The box holds a number alone, and is left as
 * typed while the analyst is in it or its text was not read. The line under it says why a text
 * was not read, or where the line could not be drawn as asked, and `also`.
 * @param {RiskNodes} nodes @param {LineModel} line @param {LineState} state @param {AnyRiskResponse} reply
 * @param {string | null} also
 */
function syncLine(nodes, line, state, reply, also) {
  nodes.current = { state, reply };
  nodes.remembered[state.mode] = state.value;
  for (const button of nodes.modeButtons) button.setAttribute("aria-pressed", String(button.dataset.mode === state.mode));
  for (const button of nodes.styleButtons) button.setAttribute("aria-pressed", String(button.dataset.style === state.style));
  const oneInN = state.mode === "percentile" && state.style === "one_in";
  nodes.boxPrefix.hidden = !oneInN;
  nodes.boxUnit.textContent = reply.amount_unit ?? "";
  nodes.boxUnit.hidden = state.mode !== "amount" || !reply.amount_unit;
  nodes.box.classList.toggle("is-one-in-n", oneInN);
  if (nodes.invalid !== null) {
    nodes.box.setAttribute("aria-invalid", "true");
  } else {
    nodes.box.removeAttribute("aria-invalid");
    if (nodes.box.ownerDocument.activeElement !== nodes.box) nodes.box.value = line.text;
  }
  const hint = nodes.invalid ?? [line.hint, also].filter(Boolean).join(" ");
  nodes.hint.textContent = hint;
  nodes.hint.hidden = hint === "";
  nodes.hint.classList.toggle("is-invalid", nodes.invalid !== null);
}

/**
 * The layer boxes: a change to either reads both, and a layer that reads, and differs from the
 * one drawn, is asked for; one that does not read is left as typed, with the reason under it.
 * @param {RiskNodes} nodes
 */
function bindLayerControls(nodes) {
  for (const box of [nodes.layerFrom, nodes.layerTo]) {
    box.addEventListener("keydown", (event) => {
      if (event.key === "Enter") box.blur();
    });
    box.addEventListener("change", () => {
      const parsed = parseLayer(nodes.layerFrom.value, nodes.layerTo.value);
      nodes.layerInvalid = parsed.ok ? null : { hint: parsed.hint, incomplete: parsed.incomplete };
      if (parsed.ok && !sameLayer(parsed.layer, nodes.layer)) nodes.onLayer?.(parsed.layer);
      syncLayerBoxes(nodes);
    });
  }
}

/**
 * Keeps the layer boxes in step with the layer drawn: a box the analyst is in, or boxes whose
 * text was not read, are left as typed.
 * @param {RiskNodes} nodes
 */
function syncLayerBoxes(nodes) {
  const invalid = nodes.layerInvalid;
  const active = nodes.layerFrom.ownerDocument.activeElement;
  for (const [box, value] of /** @type {const} */ ([[nodes.layerFrom, nodes.layer?.attachment], [nodes.layerTo, nodes.layer?.end]])) {
    if (invalid !== null && !invalid.incomplete) box.setAttribute("aria-invalid", "true");
    else box.removeAttribute("aria-invalid");
    if (invalid === null && box !== active) box.value = value === undefined ? "" : String(value);
  }
  nodes.layerHint.textContent = invalid?.hint ?? "";
  nodes.layerHint.hidden = invalid === null;
  nodes.layerHint.classList.toggle("is-invalid", invalid !== null && !invalid.incomplete);
}

/**
 * A splice's layer boxes, their unit, where its chance above comes from and the line under the
 * table; hidden for any other model.
 * @param {RiskNodes} nodes @param {RiskView} view @param {RiskModel} model @param {string | null} unit
 */
function syncLayer(nodes, view, model, unit) {
  const splice = model.splice;
  nodes.layerBar.hidden = splice === null;
  nodes.onLayer = splice === null ? null : view.onLayer ?? null;
  nodes.layer = splice?.layer ?? null;
  for (const node of nodes.layerUnits) {
    node.textContent = unit ?? "";
    node.hidden = !unit;
  }
  if (splice === null) {
    nodes.layerHint.hidden = true;
  } else {
    syncLayerBoxes(nodes);
  }
  nodes.layerCheck.textContent = splice?.check ?? "";
  nodes.layerCheck.hidden = !splice?.check;
  nodes.source.textContent = splice?.source ?? "";
  nodes.source.hidden = splice === null;
}

/** @param {RiskNodes} nodes @param {Event} event */
function onRowChange(nodes, event) {
  const target = event.target;
  if (!(target instanceof HTMLInputElement || target instanceof HTMLSelectElement)) return;
  const id = /** @type {RiskId | undefined} */ (target.dataset.risk);
  const column = target.dataset.column;
  if (!id || column === undefined) return;
  if (target instanceof HTMLSelectElement) {
    nodes.handlers?.onValue(id, column, target.value);
    return;
  }
  const value = Number(target.value);
  const valid = target.value.trim() !== "" && Number.isFinite(value);
  target.setAttribute("aria-invalid", String(!valid));
  if (valid) nodes.handlers?.onValue(id, column, value);
}

/** @param {RiskNodes} nodes @param {Event} event */
function onRowClick(nodes, event) {
  const button = event.target instanceof Element ? event.target.closest("button[data-risk-action]") : null;
  const handlers = nodes.handlers;
  if (!(button instanceof HTMLButtonElement) || !handlers) return;
  const id = /** @type {RiskId} */ (button.dataset.risk);
  const action = button.dataset.riskAction;
  if (action === "add") handlers.onAdd();
  else if (action === "select") handlers.onSelect(id);
  else if (action === "book") handlers.onBookRow(id);
  else if (action === "copy") handlers.onCopy(id);
  else if (action === "reset") handlers.onReset(id);
  else if (action === "remove") handlers.onRemove(id);
}

/** A press or a drag on the plots moves the line. @param {RiskNodes} nodes */
function bindLineDrag(nodes) {
  const svg = nodes.plots;
  let dragging = false;
  /** @param {PointerEvent} event */
  const move = (event) => {
    const box = svg.getBoundingClientRect();
    const next = nodes.drag(event.clientX - box.left, event.clientY - box.top);
    if (next) nodes.handlers?.onLine(next);
    return next !== null;
  };
  svg.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || !move(event)) return;
    dragging = true;
    svg.setPointerCapture(event.pointerId);
  });
  svg.addEventListener("pointermove", (event) => {
    if (dragging) move(event);
  });
  for (const type of ["pointerup", "pointercancel"]) {
    svg.addEventListener(type, () => {
      dragging = false;
    });
  }
}

/**
 * What a numeric box says on hover: its training rows' range.
 * @param {RiskFeature} feature
 */
function rangeTitle(feature) {
  return feature.min === null || feature.max === null
    ? feature.column
    : `${feature.column}: ${shown(feature.min)} to ${shown(feature.max)} in the training rows`;
}

/**
 * The sentence for a numeric value outside the training rows' range, where the model has no data
 * and extrapolates; null inside the range, or where the range is unknown.
 * @param {RiskFeature} feature @param {number | string} value
 * @returns {string | null}
 */
export function outsideRange(feature, value) {
  if (feature.kind !== "numeric" || feature.min === null || feature.max === null) return null;
  const number = Number(value);
  if (typeof value === "string" && value.trim() === "") return null;
  if (!Number.isFinite(number) || (number >= feature.min && number <= feature.max)) return null;
  return `Outside the training rows (${shown(feature.min)} to ${shown(feature.max)}): the model extrapolates here`;
}

/** A step that moves a numeric feature about a hundredth of its range. @param {RiskFeature} feature */
function stepOf(feature) {
  const span = (feature.max ?? 1) - (feature.min ?? 0);
  if (!(span > 0)) return "any";
  return String(10 ** Math.floor(Math.log10(span / 50)));
}

/**
 * One risk's row: its letter, which selects it; a number box for a numeric feature and a list
 * for a column of levels; and what can be done to it.
 * @param {RiskId} id @param {RiskFeature[]} features @param {boolean} removable
 * @param {string} does what selecting the risk does, for its button's title
 */
function riskRow(id, features, removable, does) {
  const row = html("tr", { "data-risk-row": id });
  const head = html("th", { scope: "row" });
  const pick = html("button", {
    type: "button", class: "risk-pick", "data-risk-action": "select", "data-risk": id,
    "aria-pressed": "false", "aria-label": nameOf(id), title: `${nameOf(id)}: ${does}`,
  });
  pick.append(html("i", { class: "risk-swatch", "data-risk": id }), id.toUpperCase());
  head.append(pick);
  row.append(head);
  for (const feature of features) {
    const cell = html("td", {});
    const shared = { "data-risk": id, "data-column": feature.column, "aria-label": `${nameOf(id)}: ${feature.column}` };
    if (feature.kind === "numeric") {
      cell.append(html("input", {
        ...shared,
        type: "number",
        class: "risk-input",
        step: stepOf(feature),
        ...(feature.min === null ? {} : { min: String(feature.min) }),
        ...(feature.max === null ? {} : { max: String(feature.max) }),
        title: rangeTitle(feature),
      }));
    } else {
      const select = html("select", { ...shared, class: "risk-select" });
      for (const level of feature.levels ?? []) select.append(html("option", { value: level }, level));
      cell.append(select);
    }
    row.append(cell);
  }
  const actions = html("td", { class: "risk-actions" });
  actions.append(
    iconButton("book", "Fill with a random training row", id),
    iconButton("reset", "Reset to the reference row", id),
    iconButton("copy", COPY_LABEL, id)
  );
  if (removable) actions.append(iconButton("remove", `Remove row ${id.toUpperCase()}`, id));
  row.append(actions);
  return row;
}

/**
 * Builds the rows once per set of features and risks, then keeps their values and the selection
 * in step. A control the analyst is typing in is left alone.
 * @param {RiskNodes} nodes @param {AnyRiskResponse | MeanRiskResponse} reply @param {RiskProfiles} profiles
 */
function syncRows(nodes, reply, profiles) {
  const ids = profiles.risks.map((risk) => risk.id);
  // A splice has no steps, and an unavailable answer has neither steps nor a curve to fill.
  const does = reply.kind === "mean"
    ? "show its steps"
    : reply.kind === "unavailable"
      ? isSpliceRisk(reply) ? "select it; this splice's curves are not drawn" : "select it; this model's distributions and steps are not drawn"
      : isSpliceRisk(reply)
        ? "select it, to fill its curve and mark its median and mean"
        : "highlight it and show its steps";
  const key = JSON.stringify([reply.features, ids, does]);
  if (key !== nodes.rowsKey) {
    nodes.rowsKey = key;
    const head = html("tr", {});
    head.append(html("th", {}), ...reply.features.map((feature) => html("th", { scope: "col" }, feature.column)), html("th", {}));
    const thead = html("thead", {});
    thead.append(head);
    const tbody = html("tbody", {});
    tbody.append(...ids.map((id) => riskRow(id, reply.features, ids.length > 1, does)));
    nodes.rows.replaceChildren(thead, tbody);
  }
  const full = ids.length >= RISK_IDS.length;
  nodes.addButton.disabled = full;
  for (const name of ["title", "aria-label"]) nodes.addButton.setAttribute(name, full ? FULL_LABEL : ADD_LABEL);
  for (const copy of nodes.rows.querySelectorAll('button[data-risk-action="copy"]')) {
    /** @type {HTMLButtonElement} */ (copy).disabled = full;
    for (const name of ["title", "aria-label"]) copy.setAttribute(name, full ? FULL_LABEL : COPY_LABEL);
  }
  const active = nodes.rows.ownerDocument.activeElement;
  for (const risk of profiles.risks) {
    const row = nodes.rows.querySelector(`tr[data-risk-row="${risk.id}"]`);
    if (!row) continue;
    const selected = risk.id === profiles.selected;
    row.classList.toggle("is-selected", selected);
    row.querySelector(".risk-pick")?.setAttribute("aria-pressed", String(selected));
    const answered = reply.risks.find((candidate) => candidate.id === risk.id)?.values;
    for (const feature of reply.features) {
      const control = row.querySelector(`[data-column="${CSS.escape(feature.column)}"]`);
      if (!(control instanceof HTMLInputElement || control instanceof HTMLSelectElement)) continue;
      const held = risk.values[feature.column] ?? answered?.[feature.column] ?? feature.reference;
      const value = shown(held);
      if (control !== active && control.value !== value) control.value = value;
      if (control instanceof HTMLInputElement) {
        const outside = outsideRange(feature, held);
        control.toggleAttribute("data-outside", outside !== null);
        control.title = outside ?? rangeTitle(feature);
      }
    }
  }
}

/**
 * Sync the Start from switch (hidden for one row or a splice; first row disabled when selected).
 * @param {RiskNodes} nodes @param {RiskProfiles} profiles @param {boolean} walks
 */
function syncStart(nodes, { risks, selected, start }, walks) {
  nodes.startBar.hidden = !walks || risks.length < 2;
  const isFirst = selected === risks[0].id;
  const [reference, first] = nodes.startButtons;
  first.textContent = risks[0].id.toUpperCase();
  first.disabled = isFirst;
  first.title = isFirst ? "Select another row to start from this one" : "";
  reference.setAttribute("aria-pressed", String(isFirst || start === "reference"));
  first.setAttribute("aria-pressed", String(!isFirst && start === "first"));
}

/** @param {RiskNodes} nodes @param {RiskTable} table @param {RiskId} selected */
function renderTable(nodes, table, selected) {
  const head = html("tr", {});
  head.append(html("th", { scope: "col", class: "risk-unit" }, table.unit ?? ""));
  for (const column of table.columns) head.append(html("th", { scope: "col", title: column.title }, column.label));
  const rows = table.rows.map((row) => {
    const tr = html("tr", { class: row.swatch === null ? "risk-ratio" : row.swatch === selected ? "is-selected" : "" });
    const th = html("th", { scope: "row" });
    if (row.swatch) th.append(html("i", { class: "risk-swatch", "data-risk": row.swatch }));
    th.append(row.label);
    tr.append(th, ...row.cells.map((cell) => html("td", {}, cell)));
    return tr;
  });
  const thead = html("thead", {});
  thead.append(head);
  const tbody = html("tbody", {});
  tbody.append(...rows);
  nodes.table.replaceChildren(thead, tbody);
}

/**
 * A line through the samples, broken at `cut` where given.
 * @param {number[]} ts @param {number[]} ys @param {(t: number) => number} x @param {number | null} [cut]
 */
const pathOf = (ts, ys, x, cut = null) =>
  ts.map((t, j) => `${j && j !== cut ? "L" : "M"}${x(t).toFixed(1)},${ys[j].toFixed(1)}`).join(" ");

/**
 * The area under the samples down to `bottom`: one closed shape, or one each side of `cut`.
 * @param {number[]} ts @param {number[]} ys @param {(t: number) => number} x @param {number} bottom
 * @param {number | null} cut
 */
function areaOf(ts, ys, x, bottom, cut) {
  const spans = cut === null ? [[0, ts.length]] : [[0, cut], [cut, ts.length]];
  return spans.map(([from, to]) => {
    const [first, last] = [x(ts[from]).toFixed(1), x(ts[to - 1]).toFixed(1)];
    return `${pathOf(ts.slice(from, to), ys.slice(from, to), x)} L${last},${bottom} L${first},${bottom} Z`;
  }).join(" ");
}

/**
 * Draws the two plots and returns the rule for a press on them. The selected risk is filled,
 * marked at its median and mean, and drawn over the others; where the session's edits moved it,
 * the original model's curve for it is drawn in grey.
 * @param {RiskNodes} nodes @param {RiskModel} model @param {LineState} state
 * @param {number} width @param {number} height
 * @returns {(x: number, y: number) => LineState | null}
 */
function drawPlots(nodes, model, state, width, height) {
  const axis = /** @type {RiskAxis} */ (model.axis);
  const layout = riskLayout(width, height);
  // A splice's density jumps at its threshold: each side is drawn up to it, never joined across.
  const join = model.splice ? Math.log10(model.splice.threshold) : null;
  const sampled = model.curves
    .map((curve) => {
      const chosen = curve.id === model.selected;
      return {
        curve,
        chosen,
        inForce: sampleLaw(curve.law, axis, SAMPLES, join),
        original: chosen && curve.original ? sampleLaw(curve.original, axis, SAMPLES, join) : null,
      };
    })
    .sort((a, b) => Number(a.chosen) - Number(b.chosen));
  const peak = Math.max(
    ...sampled.flatMap(({ inForce, original }) => [...inForce.density, ...(original?.density ?? [])])
  );
  const scales = riskScales(axis, layout, peak);
  const { density, chance } = layout;
  const next = el("svg", {});
  const oneIn = state.style === "one_in";

  // A law with a chance of exactly zero is drawn over the amounts above it, and says so.
  const atom = model.curves.some((curve) => drawnShare(curve.law) < 1);
  // A splice's density is that of log10 of the amount, so an area under it is a share of amounts.
  const title = model.splice ? " (amount × density)" : atom ? drawnPart(axis) : "";
  add(next, "text", { x: 2, y: 16, class: "dist-title" }, `How likely each amount is${title}`);
  for (const tick of densityTicks(peak)) {
    const y = scales.density(tick);
    add(next, "line", { x1: layout.left, y1: y, x2: layout.right, y2: y, class: "risk-grid" });
    add(next, "text", { x: layout.left - 6, y: y + 3.5, class: "dist-muted", "text-anchor": "end" }, String(tick));
  }
  const middle = (density.top + density.bottom) / 2;
  add(next, "text", {
    x: 12, y: middle, class: "dist-muted", "text-anchor": "middle", transform: `rotate(-90 12 ${middle})`,
  }, "density");
  add(next, "text", { x: 2, y: chance.top - 14, class: "dist-title" }, "Chance of an amount above");

  // The shared amount axis: hairlines through both plots, labelled once at the foot.
  for (const tick of amountTicks(axis, layout.right - layout.left, model.unit)) {
    const x = scales.x(tick.t);
    add(next, "line", { x1: x, y1: density.top, x2: x, y2: density.bottom, class: "risk-grid" });
    add(next, "line", { x1: x, y1: chance.top, x2: x, y2: chance.bottom, class: "risk-grid" });
    add(next, "text", { x, y: layout.axisY, class: "dist-muted", "text-anchor": "middle" }, tick.label);
  }
  add(next, "line", { x1: layout.left, y1: density.bottom, x2: layout.right, y2: density.bottom, class: "risk-axis" });
  for (const [exponent, percent, one] of CHANCE_TICKS) {
    const y = scales.chance(exponent);
    add(next, "line", { x1: layout.left, y1: y, x2: layout.right, y2: y, class: exponent === CHANCE_FLOOR ? "risk-axis" : "risk-grid" });
    add(next, "text", { x: layout.left - 6, y: y + 3.5, class: "dist-muted", "text-anchor": "end" }, oneIn ? one : percent);
  }

  if (model.splice) drawSpliceMarks(next, model.splice, axis, layout, model.unit);

  const clip = `risk-clip-${Math.round(width)}-${Math.round(height)}`;
  const clipPath = add(add(next, "defs", {}), "clipPath", { id: clip });
  add(clipPath, "rect", { x: layout.left, y: chance.top, width: layout.right - layout.left, height: chance.bottom - chance.top });

  /** @type {Array<{x: number, y: number}>} */
  const letters = [];
  for (const { curve, chosen, inForce, original } of sampled) {
    if (original) {
      add(next, "path", {
        d: pathOf(original.t, original.density.map(scales.density), scales.x, original.cut), class: "risk-line risk-line-original",
      });
      add(next, "path", {
        d: pathOf(original.t, original.chance.map(scales.chance), scales.x),
        class: "risk-line risk-line-original", "clip-path": `url(#${clip})`,
      });
    }
    const heights = inForce.density.map(scales.density);
    const top = pathOf(inForce.t, heights, scales.x, inForce.cut);
    if (chosen) {
      add(next, "path", { d: areaOf(inForce.t, heights, scales.x, density.bottom, inForce.cut), class: "risk-fill", "data-risk": curve.id });
    }
    const line = `risk-line${chosen ? " is-selected" : ""}`;
    add(next, "path", { d: top, class: line, "data-risk": curve.id });
    add(next, "path", {
      d: pathOf(inForce.t, inForce.chance.map(scales.chance), scales.x),
      class: line, "data-risk": curve.id, "clip-path": `url(#${clip})`,
    });
    if (sampled.length > 1) {
      const at = inForce.density.indexOf(Math.max(...inForce.density));
      const y = scales.density(inForce.density[at]) - 7;
      // Risks whose peaks coincide have their letters side by side.
      let x = scales.x(inForce.t[at]);
      while (letters.some((placed) => Math.abs(placed.x - x) < LETTER_GAP && Math.abs(placed.y - y) < LETTER_GAP)) x += LETTER_GAP;
      letters.push({ x, y });
      add(next, "text", { x, y, class: "dist-readout", "text-anchor": "middle" }, curve.id.toUpperCase());
    }
  }

  if (axis.scale === "linear") drawMasses(next, sampled, scales, density, state.style);

  // The selected risk's median, a dot, and mean, a diamond, on its density: those of its amounts
  // above zero, as the curve is. A selected risk with no distribution has no marks.
  const resolution = axisResolution(axis);
  const { curve: chosen, chosen: isChosen } = sampled[sampled.length - 1];
  const among = axis.scale === "linear" ? (drawnShare(chosen.law) < 1 ? " strictly between 0 and 1" : "") : chosen.law.zero > 0 ? " non-zero amount" : "";
  for (const [value, mark] of /** @type {Array<[number, string]>} */ (isChosen ? [
    [medianAboveZero(chosen.law), "median"], [meanAboveZero(chosen.law), "mean"],
  ] : [])) {
    const t = toAxis(axis, value);
    if (!(t >= axis.min && t <= axis.max)) continue;
    const x = scales.x(t);
    const y = scales.density(densityAbove(chosen.law, t));
    const node = mark === "median"
      ? add(next, "circle", { cx: x, cy: y, r: 4, class: "risk-point", "data-risk": chosen.id })
      : add(next, "path", { d: DIAMOND, transform: `translate(${x.toFixed(1)},${y.toFixed(1)})`, class: "risk-point", "data-risk": chosen.id });
    add(node, "title", {}, `${chosen.name}: ${mark}${among} ${formatAmount(value, model.unit, resolution)}`);
  }

  // The line, and where each risk meets it on the chance plot.
  if (model.line.mode === "amount" && Number.isFinite(model.line.t)) {
    const x = scales.x(model.line.t);
    add(next, "line", { x1: x, y1: density.top, x2: x, y2: chance.bottom, class: "risk-rule" });
    const label = model.line.label;
    const pill = Math.max(40, label.length * 6.4 + 14);
    const px = Math.min(Math.max(x, layout.left + pill / 2), layout.right - pill / 2);
    add(next, "rect", { x: px - pill / 2, y: layout.axisY + 6, width: pill, height: 17, rx: 8.5, class: "dist-pill" });
    add(next, "text", { x: px, y: layout.axisY + 18, class: "dist-pill-label", "text-anchor": "middle" }, label);
    for (const { curve } of sampled) {
      const beyond = curve.law.sf(model.line.value);
      const node = add(next, "circle", { cx: x, cy: scales.chance(Math.log10(beyond)), r: 4, class: "risk-point", "data-risk": curve.id });
      add(node, "title", {}, `${curve.name}: ${formatChance(beyond, state.style)} above ${label}`);
    }
  } else if (model.line.mode === "percentile") {
    const y = scales.chance(Math.log10(1 - model.line.p));
    add(next, "line", { x1: layout.left, y1: y, x2: layout.right, y2: y, class: "risk-rule" });
    add(next, "text", { x: layout.right, y: y - 5, class: "dist-muted", "text-anchor": "end" }, model.line.label);
    for (const { curve } of sampled) {
      const amount = curve.law.quantile(model.line.p);
      const t = toAxis(axis, amount);
      if (!(t >= axis.min && t <= axis.max)) continue;
      const x = scales.x(t);
      add(next, "line", { x1: x, y1: y, x2: x, y2: chance.bottom, class: "risk-drop", "data-risk": curve.id });
      const node = add(next, "circle", { cx: x, cy: y, r: 4, class: "risk-point", "data-risk": curve.id });
      add(node, "title", {}, `${curve.name}: ${formatAmount(amount, model.unit, resolution)} at the ${model.line.label}`);
    }
  }

  nodes.plots.setAttribute("viewBox", `0 0 ${width} ${layout.total}`);
  nodes.plots.setAttribute("width", String(width));
  nodes.plots.setAttribute("height", String(layout.total));
  nodes.plots.setAttribute(
    "aria-label",
    `The predicted distribution of ${model.curves.map((curve) => curve.name).join(", ")}: the table beside it holds the figures`
  );
  nodes.plots.classList.toggle("is-amount", state.mode === "amount");
  patchChildren(nodes.plots, next);
  return (x, y) => lineAt(axis, layout, state, x, y);
}

/**
 * Where a splice's marks sit: its layer, a band on each plot from its start to its end within
 * the axis, and its threshold, a line through each plot, where the axis reaches it.
 * @param {SpliceMarks} marks @param {RiskAxis} axis @param {ReturnType<typeof riskLayout>} layout
 * @returns {Array<{kind: "layer" | "threshold", plot: "density" | "chance", from: number, to: number,
 *   top: number, bottom: number}>} `from` and `to` are the mark's x ends, equal for a line
 */
export function spliceMarkPlaces(marks, axis, layout) {
  const scales = riskScales(axis, layout, 1);
  /** @param {number} l */
  const pinned = (l) => scales.x(Math.min(Math.max(l, axis.min), axis.max));
  const plots = /** @type {const} */ ([["density", layout.density], ["chance", layout.chance]]);
  /** @type {ReturnType<typeof spliceMarkPlaces>} */
  const places = [];
  if (marks.layer) {
    const from = pinned(marks.layer.attachment > 0 ? Math.log10(marks.layer.attachment) : -Infinity);
    const to = pinned(Math.log10(marks.layer.end));
    if (to > from) for (const [plot, { top, bottom }] of plots) places.push({ kind: "layer", plot, from, to, top, bottom });
  }
  const l = Math.log10(marks.threshold);
  if (l >= axis.min && l <= axis.max) {
    const x = scales.x(l);
    for (const [plot, { top, bottom }] of plots) places.push({ kind: "threshold", plot, from: x, to: x, top, bottom });
  }
  return places;
}

/**
 * A splice's layer, shaded on both plots, and its threshold, a line on each with its label.
 * @param {SVGElement} svg @param {SpliceMarks} marks @param {RiskAxis} axis
 * @param {ReturnType<typeof riskLayout>} layout @param {string | null} unit
 */
function drawSpliceMarks(svg, marks, axis, layout, unit) {
  const label = `threshold ${wholeAmount(marks.threshold, unit)}`;
  for (const { kind, plot, from, to, top, bottom } of spliceMarkPlaces(marks, axis, layout)) {
    if (kind === "layer") {
      add(svg, "rect", { x: from, y: top, width: to - from, height: bottom - top, class: "risk-layer", "data-mark": kind, "data-plot": plot });
      continue;
    }
    add(svg, "line", { x1: from, y1: top, x2: from, y2: bottom, class: "risk-threshold", "data-mark": kind, "data-plot": plot });
    // The label sits right of the line, or left of it where the plot ends first.
    const room = layout.right - from > label.length * 6.4 + 8;
    add(svg, "text", {
      x: room ? from + 4 : from - 4, y: top + 11, class: "dist-muted", "text-anchor": room ? "start" : "end",
    }, label);
  }
}

/**
 * Shows a message where the plots would be, keeping the risks' rows when there are any.
 * @param {RiskNodes} nodes @param {string} content @param {boolean} retry
 */
function showNote(nodes, content, retry) {
  nodes.note.hidden = false;
  nodes.noteText.textContent = content;
  nodes.retry.hidden = !retry;
  nodes.main.hidden = true;
  nodes.drag = () => null;
}

/**
 * Draws the view.
 * @param {HTMLElement} root @param {RiskView} view @param {RiskHandlers} handlers
 */
export function renderRiskPanel(root, view, handlers) {
  const nodes = mount(root);
  nodes.handlers = handlers;
  root.setAttribute("aria-busy", String(view.loading));
  const reply = view.reply;
  nodes.rowsHost.hidden = !reply;
  if (reply) syncRows(nodes, reply, view.profiles);
  // A splice's level some piece fitted no rows at is not offered; the sentence says so.
  const levelNotes = reply ? reply.features.flatMap((feature) => feature.note ?? []) : [];
  nodes.levelsNote.textContent = levelNotes.join(" ");
  nodes.levelsNote.hidden = levelNotes.length === 0;
  if (view.message !== null || !reply) {
    // Retry belongs to a failed request alone, never to one still loading.
    showNote(nodes, view.message ?? RISK_LOADING, view.message !== null && view.retry);
    return;
  }
  syncStart(nodes, view.profiles, !isSpliceRisk(reply));
  nodes.main.classList.toggle("is-steps", reply.kind === "mean");
  const width = Math.max(360, Math.round(view.width || nodes.plotsHost.clientWidth || 560));
  nodes.note.hidden = true;
  nodes.main.hidden = false;
  if (reply.kind === "mean") {
    renderTable(nodes, meanTable(reply), view.profiles.selected);
    drawWaterfall(nodes.plots, waterfallModel(reply, view.profiles.selected, view.profiles.start), width);
    return;
  }
  const guarded = guardedRiskModel(reply, view.line, view.profiles.selected, view.layer ?? null);
  if (!guarded.ok || guarded.model.empty !== null) {
    showNote(nodes, guarded.ok ? /** @type {string} */ (guarded.model.empty) : guarded.message, false);
    return;
  }
  const model = guarded.model;
  // A splice's payload carries no tables, so no note about them.
  const accuracy = isSpliceRisk(reply) ? null : reply.accuracy_note;
  syncLine(nodes, model.line, view.line, reply, [model.spreadNote, accuracy, model.undrawnNote].filter(Boolean).join(" ") || null);
  syncLayer(nodes, view, model, model.unit);
  // A model of counts has no line to place: only how a chance is written.
  for (const node of [nodes.modeButtons[0].parentElement, nodes.box.parentElement]) {
    node?.toggleAttribute("hidden", model.counts !== null);
  }
  renderTable(nodes, model.table, model.selected);
  const height = Math.max(340, Math.round(view.height || nodes.plotsHost.clientHeight || 406));
  if (model.counts) {
    drawCounts(nodes.plots, model.counts, { style: view.line.style, width, height, floor: CHANCE_FLOOR, selected: model.selected, edges: model.countEdges, unit: model.unit });
    nodes.drag = () => null;
  } else {
    try {
      nodes.drag = drawPlots(nodes, model, view.line, width, height);
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      showNote(nodes, RISK_UNDRAWABLE, false);
      return;
    }
  }
  // A splice has five predictors across three models: the walk does not carry over to it.
  nodes.drivers.hidden = isSpliceRisk(reply);
  const walked = `${model.selected}:${view.profiles.start}`;
  if (!isSpliceRisk(reply) && (nodes.driversOf !== reply || nodes.driversKey !== walked)) {
    nodes.driversOf = reply;
    nodes.driversKey = walked;
    renderDrivers(nodes.drivers, driversModel(reply, model.selected, view.profiles.start));
  }
}

/** The element the plots fill, whose size the caller measures. @param {HTMLElement} root */
export function riskPlotsHost(root) {
  return mount(root).plotsHost;
}

/**
 * A line to start from where the tab has none yet: the amount nearest the first risk's 95th
 * percentile, of its amounts above zero, to one significant figure, or on a linear axis to a round
 * step of the axis. A first risk with no distribution leaves it to the next.
 * @param {AnyRiskResponse} reply @returns {LineState}
 */
export function defaultRiskLine(reply) {
  const fallback = { mode: /** @type {const} */ ("amount"), value: 1e4, style: /** @type {const} */ ("percent") };
  if (reply.kind === "unavailable" || reply.kind === "counts" || !reply.risks.length || !reply.amount_axis) return fallback;
  try {
    /** @type {Law | null | undefined} */
    let law;
    if (isSpliceRisk(reply)) {
      const made = spliceLaw(reply.splice, reply.risks[0].pieces.edited);
      if (!made.ok) return fallback;
      law = made.law;
    } else {
      const inputs = reply.family === null ? null : lawInputs(reply);
      law = (inputs ? reply.risks.slice(0, 1) : reply.risks).map((risk) => amountLaws(reply, inputs, risk).law).find(Boolean);
    }
    if (!law) return fallback;
    const linear = reply.amount_axis.scale === "linear";
    const q = law.quantile(law.zero + 0.95 * drawnShare(law));
    const value = linear ? roundedAmount(reply.amount_axis, q) : Number(q.toPrecision(1));
    const drawable = linear || value > 0;
    return drawable && Number.isFinite(value) ? { ...fallback, value } : fallback;
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return fallback;
  }
}
