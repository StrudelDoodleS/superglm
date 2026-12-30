// @ts-check
/**
 * The distribution panel: for the active feature of a SuperLSS session, each row's predicted
 * distribution as translucent ridges, a density fan across the feature, and one
 * line shared by both. The line marks an amount (each row reads the chance of a value above it)
 * or a percentile (each row reads the amount at it), and is dragged, slid or typed.
 *
 * `panelModel` is pure and holds every number the view draws. `renderDistributionPanel` draws it
 * and reports line changes through `handlers.onChange`; the caller owns the line state.
 *
 * A row's law comes from one of two places. For the families the browser has maths for (the
 * payload names one in `family`) it is rebuilt from the row's link-scale predictors, so a dragged
 * curve redraws in the browser. For every other family (`family` null) it is read from the table
 * the server sends in `laws` (distribution/tabulated.js), and the panel redraws when an edit's
 * reply lands. A row whose table is empty, because the family has no law there or its amounts leave
 * float64, is named and left out, and the others are drawn. The amount axis is log10 or linear
 * (chart/amount_axis.js); every position on it is in its coordinate, log10 of the amount or the
 * amount itself.
 *
 * Two inputs are clamped into the laws' domain before they are used, and the panel says so:
 *  - a gamma CV that exceeds GAMMA_CV_MAX is drawn at GAMMA_CV_MAX
 *    (under the log link its predictor is ln CV, so the predictor is capped at ln GAMMA_CV_MAX);
 *  - a percentile outside [PROBABILITY_MIN, 1 - PROBABILITY_MIN] is computed at the nearer end, or
 *    outside [TABLE_PROBABILITY_MIN, 1 - TABLE_PROBABILITY_MIN] for a law read from a table.
 * An amount off the axis keeps its readouts and pins only the drawn line to the axis edge. The
 * text box always shows the value as typed.
 *
 * A Tweedie law has an atom: a chance of exactly zero. The ridges and the shading draw only the
 * amounts above zero, each row writes its chance of exactly zero under its readout, and a
 * percentile inside the atom reads 0, drawn as a 0 in the dot column with one note.
 *
 * A splice term's panel draws each row's whole spliced law, built by `splicedLaw` from every
 * piece's predictors and the splice's facts; the ridges and the fan mark the threshold where the
 * body and the tail join. The spliced law holds at every body CV, so every figure the panel reads
 * out (percentiles, chances, the median and the mean) is the splice's own and agrees with the
 * library's `Splice.predict_*`; only the ridges and the shading draw a gamma body's CV capped at
 * GAMMA_CV_MAX, and say so. A row whose chance above the
 * threshold its link cannot give is not drawn, and the panel says why.
 */

import { GAMMA_CV_MAX, PROBABILITY_MIN, drawnPart, drawnShare, lawOf, meanAboveZero, medianAboveZero } from "../distribution/families.js";
import {
  amountInsideAxis,
  formatAmount,
  formatChance,
  formatOneInN,
  ordinal,
  parseLine,
  parseOneInN,
  pinToAxis,
} from "../distribution/line.js";
import { normCdf, normQuantile } from "../distribution/math.js";
import { exceedanceChance, splicedLaw } from "../distribution/splice.js";
import { TABLE_PROBABILITY_MIN, tabulatedLaw } from "../distribution/tabulated.js";
import { amountAt, axisLabels, axisResolution, axisTicks, fromAxis, roundedAmount, toAxis } from "../chart/amount_axis.js";
import { fmt } from "../format.js";
import { CHANCE_TICKS } from "./risk_counts.js";
import { el, patchChildren, setAttributes, text } from "../chart/svg.js";
import {
  amountScale,
  dotPosition,
  ridgeLayout,
  ridgeShape,
} from "../chart/ridges.js";
import {
  clampToPlot,
  columnAt,
  fanBeyondRegion,
  fanLine,
  fanPixels,
  fanPositions,
  hexToRgb,
  lineEnd,
  niceTicks,
  spreadLabels,
} from "../chart/fan.js";

/** @typedef {import('../api/contracts.js').DistributionPanelResponse} DistributionPanel */
/** @typedef {import('../api/contracts.js').SplicePanelResponse} SplicePanel */
/** @typedef {import('../api/contracts.js').SplicePredictors} SplicePredictors */
/** @typedef {SplicePanel["splice"]} SpliceFacts */
/** @typedef {DistributionPanel | SplicePanel} AnyPanel a SuperLSS feature's panel, or a splice term's */
/** @typedef {readonly number[] | SplicePredictors} Predictors one row's: a SuperLSS's by parameter, a splice's by piece */
/** @typedef {import('../api/contracts.js').DistributionLink} DistributionLink */
/** @typedef {import('../distribution/families.js').Law} Law */
/** @typedef {import('../distribution/families.js').LinkSpec} LinkSpec */
/** @typedef {import('../chart/fan.js').FanModel} FanModel */
/** @typedef {import('../chart/fan.js').FanColumn} FanColumn */
/** @typedef {import('../chart/fan.js').RGB} RGB */
/** @typedef {import('../chart/amount_axis.js').AmountAxis} PanelAxis */
/** @typedef {import('../api/contracts.js').DistributionLawSet} LawSet */
/**
 * What a law is built from, and what the line is drawn on: the panel's payload, or the One risk
 * view's, which shares these fields. A line on a source whose `laws` is set is read from tables.
 * @typedef {Pick<DistributionPanel, "family" | "parameters">} LawSource
 * @typedef {Pick<DistributionPanel, "amount_unit" | "amount_axis"> & {laws?: unknown}} LineSource
 */

/**
 * The line: an amount, or a percentile p in (0, 1); chances written as % or "1 in N".
 * @typedef {{mode: "amount" | "percentile", value: number, style: "percent" | "one_in"}} LineState
 */
/**
 * Which predictors to draw: the payload's fitted or edited set, or explicit rows and columns.
 * @typedef {{rows: Predictors[], columns: Predictors[]}} PredictorSet
 * @typedef {"fitted" | "edited" | PredictorSet} EtaSet
 */
/**
 * @typedef {object} RowModel
 * @property {string} label
 * @property {Law | null} law  the law the ridge draws; null where the row has none to draw, whose
 *   readout is a dash and whose other figures are NaN
 * @property {Law | null} figures  the law every figure is read from: the model's own, uncapped for a splice
 * @property {number} median  the median of the amounts above zero, which the ridge draws and marks
 * @property {number} mean  the mean of the amounts above zero: Infinity where it is infinite, NaN
 *   where it is not known
 * @property {number} beyond  the chance above the line (amount mode) or the amount at it
 * @property {string} readout
 * @property {string} [ghost]  the fitted row's readout, where the drawn predictors differ from it
 * @property {number} [ghostBeyond]  the fitted row's `beyond`
 * @property {number} cut  the axis coordinate where the part beyond the line starts
 * @property {number} zero  the chance of exactly zero; 0 for a continuous family
 * @property {number} [one]  the chance of exactly 1, for a share that can be 1
 * @property {boolean} readsZero  the line is a percentile inside the atom: the amount at it is 0
 * @property {boolean} spreadPinned
 * @property {string} title  the row's hover text
 */
/**
 * @typedef {object} LineModel
 * @property {"amount" | "percentile"} mode
 * @property {number} value  as typed
 * @property {number} p  the probability computed with, in percentile mode; NaN in amount mode
 * @property {number} t  where the amount line is drawn, in the axis coordinate; NaN in percentile mode
 * @property {boolean} pinned  the drawn line or the computed probability differs from `value`
 * @property {string} text  the text box's value
 * @property {string} label  the line's name on the charts
 * @property {string | null} hint  why the line is pinned
 */
/**
 * @typedef {object} PanelModel
 * @property {string | null} empty  the reason the panel draws nothing, or null
 * @property {string} feature
 * @property {RowModel[]} rows
 * @property {{kind: "numeric" | "levels", columns: PanelColumn[]}} fan
 * @property {LineModel} line
 * @property {PanelAxis | null} axis
 * @property {string | null} axisNote  hover text when the axis cuts the lower tail
 * @property {string | null} spreadNote  hover text and hint when a CV is drawn capped
 * @property {string | null} zeroNote  the hint when a percentile falls inside a row's atom at zero
 * @property {string | null} undrawnNote  the rows left out, why, and what to do about it
 * @property {boolean} aboveZero  a law has a chance of exactly zero, so the plots draw the amounts
 *   given a claim: the amounts above zero
 * @property {string | null} unit
 * @property {string} caption
 * @property {number | null} threshold  a splice's threshold, marked on both plots; null otherwise
 */
/** @typedef {{onChange: (next: LineState) => void}} PanelHandlers */

export const AXIS_NOTE = "Part of the lower tail lies below the axis.";
export const ZERO_NOTE =
  "Where the chance of exactly zero covers the line's percentile, the amount at the line is exactly 0. The ridges and the shading draw only the amounts above zero.";
export const DISTRIBUTION_LOADING = "Loading the distributions...";
export const DISTRIBUTION_FAILED =
  "The distribution panel could not be loaded: the editor's server did not answer. Retry to load it again.";
export const DISTRIBUTION_SUPERSEDED =
  "The distribution request was superseded by a newer change. Retry to refresh this panel.";
export const DISTRIBUTION_UNDRAWABLE =
  "The distribution panel cannot draw these curves: a predicted amount leaves the range the browser computes. Undo the last edit, or bring the curve back toward its fitted values.";
const NO_PANEL = "This feature has no distribution to draw.";

// The gamma CV is exp(eta) under its log link.
const ETA_CV_MAX = Math.log(GAMMA_CV_MAX);
const P_MAX = 1 - PROBABILITY_MIN;
const TABLE_P_MAX = 1 - TABLE_PROBABILITY_MIN;
// Dragging and sliding in percentile mode cover the 50th to the 99.9th percentile; typing reaches
// every computable percentile.
export const SLIDER_P = /** @type {const} */ ([0.5, 0.999]);
const SLIDER_STEPS = 1000;
// The slider moves linearly in the normal quantile z between the ends of SLIDER_P.
const SLIDER_Z = SLIDER_P.map(normQuantile);
// The dot column's fixed log10 scale of chances: 0.01% to 100%.
const CHANCE_DOMAIN = /** @type {[number, number]} */ ([-4, 0]);
const DEFAULT_PERCENTILE = 0.99;

/**
 * The positions of the mean, the CV or dispersion or overdispersion, and for a Tweedie the power
 * (the parameter with the role "shape") in the payload's parameter order.
 * @param {LawSource} panel
 * @returns {{order: number[], links: DistributionLink[]}}
 */
export function lawInputs(panel) {
  const roles = ["average", "spread", "shape"];
  const order = roles.map((role) => panel.parameters.findIndex((p) => p.role === role));
  const used = order.filter((at, i) => i < 2 || at >= 0);
  return { order: used, links: used.map((at) => panel.parameters[at].link) };
}

/**
 * A law of the family at one row of predictors, the gamma CV capped at GAMMA_CV_MAX.
 * @param {LawSource} panel @param {{order: number[], links: DistributionLink[]}} inputs
 * @param {readonly number[]} eta
 * @returns {ClampedLaw}
 */
export function clampedLaw(panel, inputs, eta) {
  const picked = inputs.order.map((at) => eta[at]);
  const spreadPinned = panel.family === "gamma" && picked[1] > ETA_CV_MAX;
  if (spreadPinned) picked[1] = ETA_CV_MAX;
  // The server names a family here only where its fitted links are the ones this maths reads.
  const family = /** @type {"lognormal_mean" | "gamma" | "tweedie"} */ (panel.family);
  const links = /** @type {readonly LinkSpec[]} */ (inputs.links);
  const law = lawOf(family, picked, links);
  // A plain gamma's cdf, sf and quantile lose accuracy past the cap, so its figures are capped too.
  return { law, figures: law, spreadPinned };
}

/**
 * Whether `panel` is a splice term's, whose rows carry each piece's predictors.
 * @param {AnyPanel} panel @returns {panel is SplicePanel}
 */
export function isSplicePanel(panel) {
  return panel.kind === "splice" || panel.kind === "unavailable";
}

/**
 * The payload's fitted and edited predictors.
 * @param {AnyPanel} panel @returns {{fitted: PredictorSet, edited: PredictorSet}}
 */
function predictorSets(panel) {
  return isSplicePanel(panel) ? panel.pieces : panel.eta;
}

/**
 * @param {AnyPanel} panel @param {EtaSet} etaSet
 * @returns {PredictorSet}
 */
function pickEta(panel, etaSet) {
  if (etaSet === "fitted") return predictorSets(panel).fitted;
  if (etaSet === "edited") return predictorSets(panel).edited;
  return etaSet;
}

/** A row's chance above the threshold is not drawn: the message says why. */
export class NotDrawn extends RangeError {}

/**
 * A splice row's law from its pieces' predictors: the splice's own, which every figure reads, and
 * the law drawn, its gamma body's CV capped at GAMMA_CV_MAX.
 * @param {SpliceFacts} facts @param {SplicePredictors} at
 * @returns {ClampedLaw}
 */
export function splicedRowLaw(facts, at) {
  let q = null;
  if (facts.method === "split") {
    q = exceedanceChance(/** @type {number} */ (at.exceedance), facts.exceedance_link);
    if (q.kind === "not_drawn") throw new NotDrawn(q.reason);
  }
  /** @param {readonly number[]} body */
  const lawAt = (body) => splicedLaw({
    u: facts.threshold,
    method: facts.method,
    // A body the page has no maths for (a null family) makes the panel unavailable, never drawn.
    body: { family: /** @type {"gamma"|"lognormal_mean"} */ (facts.body_family), eta: body, links: /** @type {readonly LinkSpec[]} */ (facts.body_links) },
    tail: { eta: at.tail, links: /** @type {readonly LinkSpec[]} */ (facts.tail_links) },
    q,
  });
  const figures = lawAt(at.body);
  const spreadPinned = facts.body_family === "gamma" && at.body[1] > ETA_CV_MAX;
  const law = spreadPinned ? lawAt([at.body[0], ETA_CV_MAX, ...at.body.slice(2)]) : figures;
  return { law, figures, spreadPinned };
}

/**
 * How the panel builds one row's law from its predictors.
 * @param {AnyPanel} panel @returns {(at: Predictors) => ClampedLaw}
 */
function lawReader(panel) {
  if (isSplicePanel(panel)) {
    const facts = panel.splice;
    return (at) => splicedRowLaw(facts, /** @type {SplicePredictors} */ (at));
  }
  const inputs = lawInputs(panel);
  return (at) => clampedLaw(panel, inputs, /** @type {readonly number[]} */ (at));
}

/** @type {WeakMap<object, {rows: ClampedLaw[], columns: ClampedLaw[]}>} */
const LAWS_BY_ETA = new WeakMap();

/**
 * The laws of a set of predictors, one set of laws per set of predictors: a line that moves draws
 * from the same predictors, and laws cost far more to build than to read.
 * @param {AnyPanel} panel @param {PredictorSet} eta
 */
function lawsOf(panel, eta) {
  let laws = LAWS_BY_ETA.get(eta);
  if (!laws) {
    const read = lawReader(panel);
    laws = { rows: eta.rows.map(read), columns: eta.columns.map(read) };
    LAWS_BY_ETA.set(eta, laws);
  }
  return laws;
}

/**
 * A row's law as drawn (`law`) and as its figures read it (`figures`), and whether the drawn one's
 * CV is capped.
 * @typedef {{law: Law, figures: Law, spreadPinned: boolean}} ClampedLaw
 */
/** @typedef {FanColumn & {figures: Law | null}} PanelColumn a fan column, its figures read from `figures` */

/**
 * The tables a payload is drawn from, or null where the browser builds its laws from predictors.
 * @param {AnyPanel} panel
 */
const lawTables = (panel) => (isSplicePanel(panel) ? null : panel.laws);

/** @typedef {ClampedLaw | {law: null, figures: null, spreadPinned: false}} RowLaw a row's laws, or none to draw */
/** @type {RowLaw} */
const NO_LAW = Object.freeze({ law: null, figures: null, spreadPinned: false });

/** @type {WeakMap<LawSet, {rows: RowLaw[], columns: RowLaw[]}>} */
const LAWS_BY_TABLES = new WeakMap();

/**
 * The laws read from a set of tables, once per set: the payload's fitted or edited tables. An
 * empty table is a row the server could not tabulate, and has none.
 * @param {LawSet} tables @param {PanelAxis["scale"]} scale the axis the tables are on
 */
function tabulatedLaws(tables, scale) {
  let laws = LAWS_BY_TABLES.get(tables);
  if (!laws) {
    /** @param {LawSet["rows"][number]} table @returns {RowLaw} */
    const read = (table) => {
      if (!table.u.length) return NO_LAW;
      const law = tabulatedLaw(table, scale);
      return { law, figures: law, spreadPinned: false };
    };
    laws = { rows: tables.rows.map(read), columns: tables.columns.map(read) };
    LAWS_BY_TABLES.set(tables, laws);
  }
  return laws;
}

/**
 * Each row's and fan column's law for `etaSet`, built once per set of predictors or of tables. A
 * payload with tables draws its fitted tables for "fitted" and its edited ones (the fitted where
 * nothing is edited) for any other set: it is not previewed, so a set of predictors from a drag has
 * no tables of its own.
 * @param {AnyPanel} panel @param {EtaSet} etaSet
 * @returns {{rows: RowLaw[], columns: RowLaw[]}}
 */
export function panelLaws(panel, etaSet) {
  const tables = lawTables(panel);
  if (!tables) return lawsOf(panel, pickEta(panel, etaSet));
  const { scale } = /** @type {PanelAxis} */ (panel.amount_axis);
  return tabulatedLaws(etaSet === "fitted" ? tables.fitted : tables.edited ?? tables.fitted, scale);
}

/** @param {readonly number[]} a @param {readonly number[]} b */
const sameNumbers = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

/** @param {Predictors} a @param {Predictors} b */
function sameEta(a, b) {
  if (!("body" in a) || !("body" in b)) return sameNumbers(/** @type {readonly number[]} */ (a), /** @type {readonly number[]} */ (b));
  return sameNumbers(a.body, b.body) && sameNumbers(a.tail, b.tail) && a.exceedance === b.exceedance;
}

/**
 * The line as drawn and read.
 * @param {LineSource} panel @param {LineState} state
 * @returns {LineModel}
 */
export function lineModel(panel, state) {
  const unit = panel.amount_unit;
  const axis = panel.amount_axis;
  if (state.mode === "amount") {
    const resolution = axisResolution(axis);
    const shown = formatAmount(state.value, unit, resolution);
    const pin = axis ? pinToAxis(toAxis(axis, state.value), axis) : { t: Number.NaN, pinned: false };
    // The box holds the number alone; the unit stands beside it and in every label.
    const edge = axis && pin.t === axis.max ? "upper" : "lower";
    return {
      mode: "amount",
      value: state.value,
      p: Number.NaN,
      t: pin.t,
      pinned: pin.pinned,
      text: formatAmount(state.value, null, resolution),
      label: shown,
      hint: pin.pinned
        ? `${shown} lies off the amount axis, so the line is drawn at its ${edge} edge; the readouts use ${shown}.`
        : null,
    };
  }
  // A table spans one in a million either way; the browser's own maths reach PROBABILITY_MIN.
  const [low, high] = panel.laws ? [TABLE_PROBABILITY_MIN, TABLE_P_MAX] : [PROBABILITY_MIN, P_MAX];
  const p = Math.min(high, Math.max(low, state.value));
  const pinned = p !== state.value;
  const oneIn = state.style === "one_in";
  const chance = formatChance(1 - state.value, "one_in");
  return {
    mode: "percentile",
    value: state.value,
    p,
    t: Number.NaN,
    pinned,
    text: oneIn ? formatOneInN(1 - state.value) : ordinal(state.value),
    label: oneIn ? `${chance} above` : `${ordinal(state.value)} percentile`,
    hint: pinned
      ? `Percentiles are computed from the ${ordinal(low)} to the ${ordinal(high)}, so the line is drawn at the ${ordinal(p)}.`
      : null,
  };
}

/**
 * The line's reading of one law: the chance above it, or the amount at it.
 * @param {Law} law @param {LineModel} line @param {LineState} state @param {string | null} unit
 * @param {PanelAxis} axis
 */
function readLaw(law, line, state, unit, axis) {
  if (line.mode === "amount") {
    const beyond = law.sf(line.value);
    return { beyond, readout: formatChance(beyond, state.style), cut: toAxis(axis, line.value) };
  }
  const beyond = law.quantile(line.p);
  return { beyond, readout: formatAmount(beyond, unit, axisResolution(axis)), cut: toAxis(axis, beyond) };
}

/**
 * A mean as the hover text writes it: "infinite" where it is, and null where it is not known.
 * @param {number} mean @param {string | null} unit @param {number} resolution the axis's
 */
const meanText = (mean, unit, resolution) =>
  Number.isFinite(mean) ? formatAmount(mean, unit, resolution) : mean === Infinity ? "infinite" : null;

/**
 * A row's chance of exact boundary values (0 and/or 1), and the overall mean where known.
 * @param {Law} law @param {LineState} state @param {string | null} unit
 */
function zeroText(law, state, unit) {
  if (law.one !== undefined) {
    const of = (/** @type {number} */ p) => formatChance(p, state.style);
    const zero = law.zero > 0 ? `of exactly 0 ${of(law.zero)} and ` : "";
    return `chance ${zero}of exactly 1 ${of(law.one)}, so the mean of every amount is ${fmt(law.mean)}`;
  }
  const zero = `chance of exactly zero ${formatChance(law.zero, state.style)}`;
  // A law with a chance of exactly zero is on a log10 axis.
  const whole = meanText(law.mean, unit, 0);
  return whole === null ? zero : `${zero}, so the mean of every amount is ${whole}`;
}

/**
 * The line is a percentile that falls inside the law's atom at zero.
 * @param {Law} law @param {LineModel} line
 */
const readsZero = (law, line) => line.mode === "percentile" && line.p <= law.zero;

/** @param {unknown} value */
const referenceValue = (value) => (typeof value === "number" ? fmt(value) : String(value));

/**
 * @param {AnyPanel} panel
 * @returns {string}
 */
function captionOf(panel) {
  const others = panel.reference.map(({ column, value }) => `${column} ${referenceValue(value)}`);
  const sentence = others.length
    ? `Every other feature at the reference row: ${others.join(", ")}.`
    : "No other feature enters the model.";
  const capped = panel.cap_note ? `${sentence} ${panel.cap_note}` : sentence;
  const note = isSplicePanel(panel) ? null : panel.accuracy_note;
  return note ? `${capped} ${note}` : capped;
}

const WHY_UNDRAWN = "its amounts are too large or too small to compute, or a parameter is outside the values it can take";

/**
 * The rows left out, why, and what to do: null where every row and fan column is drawn. A row the
 * fitted model draws was lost to an edit.
 * @param {string} feature @param {RowModel[]} rows @param {boolean} gaps the fan has columns left out
 * @param {boolean} byEdit
 */
function undrawnText(feature, rows, gaps, byEdit) {
  const labels = rows.filter((row) => row.law === null).map((row) => row.label);
  if (!labels.length && !gaps) return null;
  const what = labels.length ? `Not drawn: ${feature} ${labels.join(", ")}.` : "The fan is blank in places.";
  return `${what} A distribution is left out where ${WHY_UNDRAWN}.${byEdit ? " Undo the last edit or make it smaller to draw it." : ""}`;
}

/**
 * A row with no law to draw: a dash for its readout, and the fitted row's reading where it has one.
 * @param {string} feature @param {string} label @param {ReturnType<typeof readLaw> | null} fitted
 * @returns {RowModel}
 */
function undrawnRow(feature, label, fitted) {
  return {
    label, law: null, figures: null, median: Number.NaN, mean: Number.NaN, beyond: Number.NaN,
    readout: "—", cut: Number.NaN, zero: 0, readsZero: false, spreadPinned: false,
    ...(fitted ? { ghost: fitted.readout, ghostBeyond: fitted.beyond } : {}),
    title: [`${feature} ${label}: not drawn, because ${WHY_UNDRAWN}`, fitted ? `before the edit: ${fitted.readout}` : null]
      .filter(Boolean).join(". "),
  };
}

/**
 * Every number the panel draws, for one line state and one set of predictors.
 * @param {AnyPanel} panel @param {LineState} state @param {EtaSet} etaSet
 * @returns {PanelModel}
 */
export function panelModel(panel, state, etaSet) {
  const line = lineModel(panel, state);
  const unit = panel.amount_unit;
  const base = {
    feature: panel.feature,
    line,
    unit,
    caption: captionOf(panel),
  };
  if (panel.kind === "empty" || panel.kind === "unavailable" || !panel.amount_axis) {
    return {
      ...base,
      empty: panel.empty_reason ?? NO_PANEL,
      rows: [],
      fan: { kind: "numeric", columns: [] },
      axis: null,
      axisNote: null,
      spreadNote: null,
      zeroNote: null,
      undrawnNote: null,
      aboveZero: false,
      threshold: null,
    };
  }
  const axis = panel.amount_axis;
  const { fitted: fittedSet, edited: editedSet } = predictorSets(panel);
  const drawnLaws = panelLaws(panel, etaSet);
  const fittedLaws = panelLaws(panel, "fitted");
  // A payload with tables draws its edited predictors' tables for any set but the fitted one.
  const drawn = lawTables(panel) && etaSet !== "fitted" ? editedSet : pickEta(panel, etaSet);
  if (panel.rows.length && drawnLaws.rows.every(({ law }) => law === null)) {
    throw new RangeError("panelModel: no row of this panel has a distribution to draw");
  }
  const resolution = axisResolution(axis);
  const lineName = line.mode === "amount" ? `chance above ${line.label}` : `at the ${line.label}`;
  const splice = isSplicePanel(panel);
  const pinnedNote = splice
    ? `The CV is drawn at ${GAMMA_CV_MAX}; the figures read the model's own CV.`
    : `The CV is drawn at ${GAMMA_CV_MAX}, the largest the panel computes, and the figures are read at ${GAMMA_CV_MAX} rather than the model's own CV.`;

  const rows = panel.rows.map((row, i) => {
    const label = row.level ?? fmt(Number(row.x));
    const { law, figures, spreadPinned } = drawnLaws.rows[i];
    const before = fittedLaws.rows[i].figures;
    const moved = drawnLaws.rows[i] !== fittedLaws.rows[i] && !sameEta(fittedSet.rows[i], drawn.rows[i]);
    const fitted = moved && before ? readLaw(before, line, state, unit, axis) : null;
    if (figures === null) return undrawnRow(panel.feature, label, fitted);
    const reading = readLaw(figures, line, state, unit, axis);
    /** @type {RowModel} */
    const model = {
      label,
      law,
      figures,
      median: medianAboveZero(figures),
      mean: meanAboveZero(figures),
      ...reading,
      zero: figures.zero,
      ...(figures.one === undefined ? {} : { one: figures.one }),
      readsZero: readsZero(figures, line),
      spreadPinned,
      title: "",
    };
    if (fitted) {
      model.ghost = fitted.readout;
      model.ghostBeyond = fitted.beyond;
    }
    const claim = drawnShare(figures) === 1 ? "" : axis.scale === "linear" ? " strictly between 0 and 1" : " claim";
    const mean = meanText(model.mean, unit, resolution);
    model.title = [
      `${panel.feature} ${label}: median${claim} ${formatAmount(model.median, unit, resolution)}${mean === null ? "" : `, mean${claim} ${mean}`}; ${lineName}: ${reading.readout}`,
      drawnShare(figures) < 1 ? zeroText(figures, state, unit) : null,
      model.ghost === undefined ? null : `before the edit: ${model.ghost}`,
      spreadPinned ? pinnedNote : null,
    ].filter(Boolean).join(". ");
    return model;
  });

  const columns = panel.columns.map((column, i) => {
    const { law, figures, spreadPinned } = drawnLaws.columns[i];
    const at = { x: column.x, level: column.level, law, figures, spreadPinned };
    /** @type {PanelColumn} */
    const model = figures === null
      ? { ...at, median: Number.NaN, mean: Number.NaN, cut: Number.NaN }
      : {
        ...at,
        median: medianAboveZero(figures),
        mean: meanAboveZero(figures),
        cut: readLaw(figures, line, state, unit, axis).cut,
      };
    return model;
  });

  const pinnedLabels = rows.filter((row) => row.spreadPinned).map((row) => row.label);
  const anyPinned = pinnedLabels.length > 0 || columns.some((column) => column.spreadPinned);
  const anyZero = rows.some((row) => row.readsZero) || columns.some(({ figures }) => figures !== null && readsZero(figures, line));
  const byEdit = drawnLaws.rows.some(({ law }, i) => law === null && fittedLaws.rows[i].law !== null) ||
    drawnLaws.columns.some(({ law }, i) => law === null && fittedLaws.columns[i].law !== null);
  return {
    ...base,
    empty: null,
    rows,
    fan: { kind: (isSplicePanel(panel) ? panel.sweep : panel.kind) === "levels" ? "levels" : "numeric", columns },
    axis,
    axisNote: axis.clipped_below ? AXIS_NOTE : null,
    spreadNote: anyPinned
      ? `Where the CV exceeds ${GAMMA_CV_MAX}, the panel draws it at ${GAMMA_CV_MAX}, the largest it ${splice ? "draws" : "computes"}${pinnedLabels.length ? `: ${panel.feature} ${pinnedLabels.join(", ")}` : ""}.${splice ? " Every figure reads the model's own CV." : ` The chance and percentiles there are read at a CV of ${GAMMA_CV_MAX} rather than the model's own CV.`}`
      : null,
    zeroNote: anyZero ? ZERO_NOTE : null,
    undrawnNote: undrawnText(panel.feature, rows, columns.some(({ law }) => law === null), byEdit),
    aboveZero: [...rows, ...columns].some(({ figures }) => figures !== null && drawnShare(figures) < 1),
    threshold: splice ? panel.splice.threshold : null,
  };
}

/**
 * The panel model, or the message to show instead when a law refuses its predictors, as one
 * whose parameters leave float64 does, or a splice row whose chance above is not drawn does.
 * @param {AnyPanel} panel @param {LineState} state @param {EtaSet} etaSet
 * @returns {{ok: true, model: PanelModel} | {ok: false, message: string}}
 */
export function guardedPanelModel(panel, state, etaSet) {
  try {
    return { ok: true, model: panelModel(panel, state, etaSet) };
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return { ok: false, message: error instanceof NotDrawn ? error.message : DISTRIBUTION_UNDRAWABLE };
  }
}

// The client errors that say nothing about the request itself: wait, then ask again.
const RETRYABLE = new Set([408, 429]);

/**
 * What the panel says when its request fails, and whether a retry can help. A refusal from the
 * server (a 4xx reply) carries its own message saying what to change, so no retry is offered; a
 * failure to answer, a timeout (408) or too many requests (429) is offered one.
 * @param {unknown} error
 * @returns {{message: string, retry: boolean}}
 */
export function distributionFailure(error) {
  const status = error && typeof error === "object" && "status" in error ? Number(error.status) : NaN;
  const message = error instanceof Error ? error.message : "";
  const refusal = status >= 400 && status < 500 && !RETRYABLE.has(status);
  if (refusal && message) return { message, retry: false };
  return { message: DISTRIBUTION_FAILED, retry: true };
}

/**
 * A line to start from: a round amount near the 95th percentile of the middle row, or of the drawn
 * row nearest it, moved inside the amount axis where it sits on its top edge, so some of the tail
 * past the line is drawn.
 * @param {AnyPanel} panel
 * @returns {LineState}
 */
export function defaultLineState(panel) {
  const fallback = { mode: /** @type {const} */ ("amount"), value: 1e4, style: /** @type {const} */ ("percent") };
  if (panel.kind === "empty" || panel.kind === "unavailable" || !panel.amount_axis || !panel.rows.length) return fallback;
  const axis = panel.amount_axis;
  const middle = Math.floor(panel.rows.length / 2);
  const tabulated = lawTables(panel) !== null;
  let q = Number.NaN;
  try {
    const law = tabulated
      ? nearestLaw(panelLaws(panel, "edited").rows, middle)
      : lawReader(panel)(predictorSets(panel).edited.rows[middle]).figures;
    // A row that is zero at the 95th percentile starts from the 95th percentile of its amounts above zero.
    if (law) q = law.quantile(law.zero < 0.95 && !law.one ? 0.95 : Math.min(P_MAX, law.zero + 0.95 * drawnShare(law)));
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
  }
  const rounded = roundedAmount(axis, q);
  const middleOfAxis = axis.scale === "linear" ? roundedAmount(axis, (axis.min + axis.max) / 2) : fallback.value;
  return { ...fallback, value: amountInsideAxis(Number.isNaN(rounded) ? middleOfAxis : rounded, axis) };
}

/**
 * The law of the row nearest `middle` that has one.
 * @param {RowLaw[]} rows @param {number} middle @returns {Law | null}
 */
function nearestLaw(rows, middle) {
  const order = rows.map((_, i) => i).sort((a, b) => Math.abs(a - middle) - Math.abs(b - middle));
  return rows[order.find((i) => rows[i].figures !== null) ?? middle].figures;
}

// ---------------------------------------------------------------------------------------------
// Rendering

/**
 * @typedef {object} PanelNodes
 * @property {HTMLElement} bar
 * @property {HTMLButtonElement[]} modeButtons
 * @property {HTMLButtonElement[]} styleButtons
 * @property {HTMLInputElement} box
 * @property {HTMLElement} boxPrefix  the fixed "1 in" before a box that takes only N
 * @property {HTMLElement} boxUnit  the amount's unit, after a box that holds the number alone
 * @property {HTMLInputElement} slider
 * @property {HTMLElement} hint
 * @property {SVGSVGElement} ridges
 * @property {SVGSVGElement} fan
 * @property {HTMLElement} fanPlot
 * @property {HTMLCanvasElement} fanShade
 * @property {string | null} fanBox  where the canvas stands, as last placed
 * @property {FanSheets | null} fanSheets  the shading in each colour, as last made
 * @property {HTMLElement} caption
 * @property {HTMLElement} message
 * @property {HTMLElement} messageText
 * @property {HTMLButtonElement} retry
 * @property {string | null} invalid  the hint for unreadable typed text, until the next good value
 * @property {{amount: number | null, percentile: number | null}} remembered  each mode's last value
 * @property {{panel: AnyPanel, state: LineState, handlers: PanelHandlers, model: PanelModel} | null} current
 * @property {{ridges: (x: number, y: number) => LineState | null, fan: (x: number, y: number) => LineState | null}} drag
 */

const LINE_LABEL = "Line value: an amount like 25k, or a percentile like 99.5 or 1 in 200";
const LINE_LABEL_ONE_IN_N = "Line value: N in 1 in N, such as 200";

/** @type {WeakMap<HTMLElement, PanelNodes>} */
const MOUNTED = new WeakMap();
let hintCounter = 0;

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
 * @param {string} label @param {Array<[string, string]>} options [value, text]
 * @param {string} key the data attribute naming the value
 */
export function segmented(label, options, key) {
  const group = html("div", { class: "distribution-segments", role: "group", "aria-label": label });
  const buttons = options.map(([value, content]) => {
    const button = html("button", { type: "button", [`data-${key}`]: value, "aria-pressed": "false" }, content);
    group.appendChild(button);
    return button;
  });
  return { group, buttons };
}

/** @param {HTMLElement} root @returns {PanelNodes} */
function mount(root) {
  const known = MOUNTED.get(root);
  if (known) return known;
  root.textContent = "";
  const hintId = `distributionHint${++hintCounter}`;
  const bar = html("div", { class: "distribution-bar" });
  const mode = segmented("What the line marks", [["amount", "Above an amount"], ["percentile", "At a percentile"]], "mode");
  const style = segmented("Show chances as", [["percent", "%"], ["one_in", "1 in N"]], "style");
  const boxLabel = html("label", { class: "distribution-line-control" }, "Line ");
  const box = html("input", {
    type: "text",
    class: "distribution-line-input",
    inputmode: "decimal",
    spellcheck: "false",
    autocomplete: "off",
    "aria-label": LINE_LABEL,
    "aria-describedby": hintId,
  });
  const boxPrefix = html("span", { class: "distribution-line-prefix", hidden: "" }, "1 in");
  const boxUnit = html("span", { class: "distribution-line-unit", hidden: "" });
  boxLabel.append(boxPrefix, box, boxUnit);
  const slider = html("input", {
    type: "range",
    class: "distribution-slider",
    min: "0",
    max: String(SLIDER_STEPS),
    "aria-label": "Line position",
  });
  bar.append(mode.group, boxLabel, slider, style.group);
  const hint = html("p", { id: hintId, class: "distribution-hint", "aria-live": "polite", hidden: "" });
  const ridges = /** @type {SVGSVGElement} */ (el("svg", { class: "distribution-ridges", role: "img" }));
  const fan = /** @type {SVGSVGElement} */ (el("svg", { class: "distribution-fan", role: "img" }));
  // The shading lies under the fan's lines and labels. Drawn to a canvas rather than into the SVG,
  // a frame of a drag need not encode an image for the browser to decode again.
  const fanPlot = html("div", { class: "distribution-fan-plot" });
  const fanShade = /** @type {HTMLCanvasElement} */ (/** @type {unknown} */ (html("canvas", { class: "distribution-fan-shade", "aria-hidden": "true" })));
  fanPlot.append(fanShade, fan);
  const caption = html("p", { class: "distribution-caption" });
  const message = html("div", { class: "distribution-message", hidden: "" });
  const messageText = html("p", {});
  const retry = html("button", { type: "button", class: "evidence-retry", hidden: "" }, "Retry");
  message.append(messageText, retry);
  root.append(bar, hint, ridges, fanPlot, caption, message);

  /** @type {PanelNodes} */
  const nodes = {
    bar,
    modeButtons: mode.buttons,
    styleButtons: style.buttons,
    box,
    boxPrefix,
    boxUnit,
    slider,
    hint,
    ridges,
    fan,
    fanPlot,
    fanShade,
    fanBox: null,
    fanSheets: null,
    caption,
    message,
    messageText,
    retry,
    invalid: null,
    remembered: { amount: null, percentile: null },
    current: null,
    drag: { ridges: () => null, fan: () => null },
  };
  bindControls(nodes);
  MOUNTED.set(root, nodes);
  return nodes;
}

/**
 * Reports a new line. Any change but a typed one leaves the text box to show the new line, so it
 * also ends an unreadable entry's invalid state.
 * @param {PanelNodes} nodes @param {LineState} next @param {boolean} [typed]
 */
function emit(nodes, next, typed = false) {
  if (!typed) nodes.invalid = null;
  nodes.current?.handlers.onChange(next);
}

/** @param {PanelNodes} nodes */
function bindControls(nodes) {
  for (const button of nodes.modeButtons) {
    button.addEventListener("click", () => {
      const current = nodes.current;
      const mode = /** @type {"amount" | "percentile"} */ (button.dataset.mode);
      if (!current || current.state.mode === mode) return;
      const value = nodes.remembered[mode] ??
        (mode === "amount" ? defaultLineState(current.panel).value : DEFAULT_PERCENTILE);
      emit(nodes, { ...current.state, mode, value });
    });
  }
  for (const button of nodes.styleButtons) {
    button.addEventListener("click", () => {
      const current = nodes.current;
      const style = /** @type {"percent" | "one_in"} */ (button.dataset.style);
      if (current && current.state.style !== style) emit(nodes, { ...current.state, style });
    });
  }
  nodes.slider.addEventListener("input", () => {
    const current = nodes.current;
    if (!current || !current.model.axis) return;
    const f = Number(nodes.slider.value) / SLIDER_STEPS;
    const axis = current.model.axis;
    const { min: lo, max: hi } = axis;
    const [z0, z1] = SLIDER_Z;
    const value = current.state.mode === "amount" ? amountAt(axis, lo + f * (hi - lo)) : normCdf(z0 + f * (z1 - z0));
    emit(nodes, { ...current.state, value });
  });
  nodes.box.addEventListener("keydown", (event) => {
    if (event.key === "Enter") nodes.box.blur();
  });
  nodes.box.addEventListener("change", () => {
    const current = nodes.current;
    if (!current) return;
    const parsed = typesOneInN(current.state)
      ? parseOneInN(nodes.box.value)
      : parseLine(nodes.box.value, current.state.mode, current.panel.amount_unit, current.panel.amount_axis?.scale === "linear");
    if (!parsed.ok) {
      nodes.invalid = parsed.hint;
      syncControls(nodes, current.model, current.state);
      return;
    }
    nodes.invalid = null;
    emit(nodes, { ...current.state, mode: parsed.mode, value: parsed.value }, true);
  });
  nodes.box.addEventListener("blur", () => {
    if (nodes.current && nodes.invalid === null) syncControls(nodes, nodes.current.model, nodes.current.state);
  });
  bindDrag(nodes, nodes.ridges, "ridges");
  bindDrag(nodes, nodes.fan, "fan");
}

/**
 * @param {PanelNodes} nodes @param {SVGSVGElement} svg @param {"ridges" | "fan"} which
 */
function bindDrag(nodes, svg, which) {
  let dragging = false;
  /** @param {PointerEvent} event */
  const move = (event) => {
    const box = svg.getBoundingClientRect();
    const next = nodes.drag[which](event.clientX - box.left, event.clientY - box.top);
    if (next) emit(nodes, next);
    return next !== null;
  };
  svg.addEventListener("pointerdown", (event) => {
    if (!move(event)) return;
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
 * The slider's position for the line, pinned to its ends.
 * @param {PanelModel} model @param {LineState} state
 */
function sliderPosition(model, state) {
  if (!model.axis) return 0;
  let f;
  if (state.mode === "amount") {
    const { min: lo, max: hi } = model.axis;
    f = (model.line.t - lo) / (hi - lo);
  } else {
    const [z0, z1] = SLIDER_Z;
    f = (normQuantile(model.line.p) - z0) / (z1 - z0);
  }
  return Math.round(Math.min(1, Math.max(0, f)) * SLIDER_STEPS);
}

/** A percentile shown as a chance is typed as the N of a fixed "1 in". @param {LineState} state */
function typesOneInN(state) {
  return state.mode === "percentile" && state.style === "one_in";
}

/** @param {PanelNodes} nodes @param {PanelModel} model @param {LineState} state */
function syncControls(nodes, model, state) {
  for (const button of nodes.modeButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === state.mode));
  }
  for (const button of nodes.styleButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.style === state.style));
  }
  nodes.slider.value = String(sliderPosition(model, state));
  nodes.slider.setAttribute(
    "aria-valuetext",
    state.mode === "amount" ? model.line.text : `${ordinal(model.line.p)} percentile`
  );
  const box = nodes.box;
  const oneInN = typesOneInN(state);
  nodes.boxPrefix.hidden = !oneInN;
  nodes.boxUnit.textContent = model.unit ?? "";
  nodes.boxUnit.hidden = state.mode !== "amount" || !model.unit;
  box.classList.toggle("is-one-in-n", oneInN);
  box.setAttribute("aria-label", oneInN ? LINE_LABEL_ONE_IN_N : LINE_LABEL);
  if (nodes.invalid !== null) {
    box.setAttribute("aria-invalid", "true");
    box.title = nodes.invalid;
  } else {
    box.removeAttribute("aria-invalid");
    if (box.ownerDocument.activeElement !== box) box.value = model.line.text;
    box.title = model.line.hint ?? "";
  }
  box.toggleAttribute("data-pinned", model.line.pinned);
  const hint = [nodes.invalid ?? model.line.hint, model.spreadNote, model.zeroNote, model.undrawnNote].filter(Boolean).join(" ");
  nodes.hint.textContent = hint;
  nodes.hint.hidden = hint === "";
  nodes.hint.classList.toggle("is-invalid", nodes.invalid !== null);
}

/**
 * Shows only a message: loading, a failure, or the reason a feature has no panel, with a Retry
 * button when `onRetry` is given.
 * @param {HTMLElement} root @param {string} content @param {(() => void) | null} [onRetry]
 */
export function renderDistributionMessage(root, content, onRetry = null) {
  const nodes = mount(root);
  nodes.current = null;
  for (const node of [nodes.bar, nodes.hint, nodes.ridges, nodes.fanPlot, nodes.caption]) {
    node.toggleAttribute("hidden", true);
  }
  nodes.message.hidden = false;
  nodes.messageText.textContent = content;
  nodes.retry.hidden = onRetry === null;
  nodes.retry.onclick = onRetry;
}

/**
 * Draws the panel for `state`, from `etaSet`'s predictors (the edited model by default).
 * @param {HTMLElement} root @param {AnyPanel} panel @param {LineState} state
 * @param {PanelHandlers} handlers @param {EtaSet} [etaSet]
 * @param {number} [measuredWidth] the panel's width where the caller has it, sparing a layout
 */
export function renderDistributionPanel(root, panel, state, handlers, etaSet = "edited", measuredWidth = 0) {
  const guarded = guardedPanelModel(panel, state, etaSet);
  if (!guarded.ok) {
    renderDistributionMessage(root, guarded.message);
    return;
  }
  const model = guarded.model;
  if (model.empty !== null) {
    renderDistributionMessage(root, model.empty);
    return;
  }
  const nodes = mount(root);
  // An unreadable entry belongs to the feature it was typed for.
  if (nodes.current && nodes.current.panel.feature !== panel.feature) nodes.invalid = null;
  nodes.current = { panel, state, handlers, model };
  nodes.remembered[state.mode] = state.value;
  nodes.message.hidden = true;
  for (const node of [nodes.bar, nodes.ridges, nodes.fanPlot, nodes.caption]) {
    node.toggleAttribute("hidden", false);
  }
  const width = Math.max(MIN_WIDTH, Math.round(measuredWidth || root.clientWidth || DEFAULT_WIDTH));
  const colours = readColours(root);
  try {
    nodes.drag.ridges = drawRidges(nodes.ridges, model, state, width);
    nodes.drag.fan = drawFan(nodes, model, state, width, colours, etaSet !== "edited");
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    renderDistributionMessage(root, DISTRIBUTION_UNDRAWABLE);
    return;
  }
  nodes.caption.textContent = model.caption;
  syncControls(nodes, model, state);
}

// ---------------------------------------------------------------------------------------------
// The ridges

const DEFAULT_WIDTH = 680;
const MIN_WIDTH = 480;
const DIAMOND = "M0,-5 L5,0 L0,5 L-5,0 Z";
const LABEL_CHARS = 18;
const AXIS_END_ROOM = 24;
const CHAR_WIDTH = 6.2;
const HEADING_GAP = 16;

/**
 * Whether a heading right-aligned at `right` would come within a gap of what ends at `leftEnd`.
 * @param {number} leftEnd @param {number} right @param {string} heading
 */
const runsInto = (leftEnd, right, heading) => right - CHAR_WIDTH * heading.length < leftEnd + HEADING_GAP;

/** @param {RidgePointList} points @param {(l: number) => number} x */
const polyline = (points, x) =>
  points.map(([l, y], j) => `${j ? "L" : "M"}${x(l).toFixed(1)},${y.toFixed(1)}`).join(" ");
/** @typedef {import('../chart/ridges.js').RidgePoint[]} RidgePointList */

/** @param {RidgePointList} points @param {(l: number) => number} x @param {number} base */
const area = (points, x, base) =>
  `${polyline(points, x)} L${x(points[points.length - 1][0]).toFixed(1)},${base} L${x(points[0][0]).toFixed(1)},${base} Z`;

/**
 * @param {Element} parent @param {string} tag @param {Record<string, string | number>} attrs
 * @returns {SVGElement}
 */
function add(parent, tag, attrs) {
  const node = el(tag, attrs);
  parent.appendChild(node);
  return node;
}

/** @param {Element} parent @param {string} content */
function hover(parent, content) {
  const title = el("title", {});
  title.textContent = content;
  parent.appendChild(title);
}

/** @param {string} label */
const shortLabel = (label) => (label.length > LABEL_CHARS ? `${label.slice(0, LABEL_CHARS - 1)}…` : label);

/**
 * The dot column's scale and its ticks: chances on a fixed log10 scale, or amounts on the ridges'
 * own axis, linear where it is.
 * @param {PanelModel} model @param {LineState} state
 * @returns {{domain: [number, number], ticks: Array<[number, string]>, linear: boolean}}
 */
function dotScale(model, state) {
  if (state.mode === "percentile" && model.axis) {
    // Dots on the ridges' own amount scale, read from the figures beside them: labelled here, the
    // ends would repeat the ridges' axis on the same row.
    const { min: lo, max: hi, scale } = model.axis;
    return { domain: [lo, hi], ticks: [], linear: scale === "linear" };
  }
  const oneIn = state.style === "one_in";
  // The decades the chance charts label, written as they write them. Three labels like "1 in 100"
  // are wider than the column's quarter, so written so only its two ends are labelled.
  const ticks = CHANCE_TICKS.filter(([exponent]) => exponent === -4 || exponent === 0 || (!oneIn && exponent === -2));
  return {
    domain: CHANCE_DOMAIN,
    ticks: ticks.map(([exponent, percent, one]) => /** @type {[number, string]} */ ([10 ** exponent, oneIn ? one : percent])),
    linear: false,
  };
}

/** @type {WeakMap<Law, {key: string, fill: string, line: string, yAt: (l: number) => number}>} */
const RIDGE_DRAWINGS = new WeakMap();

/**
 * A law's ridge as path strings, kept while the law lives and the plot's place holds: the line does
 * not change a ridge, and a law is rebuilt when its predictor moves.
 * @param {Law} law @param {PanelAxis} axis @param {import('../chart/ridges.js').RidgeLayout} layout @param {number} index
 * @param {{x: (l: number) => number}} scale
 */
function ridgeDrawing(law, axis, layout, index, scale) {
  const key = [axis.min, axis.max, layout.left, layout.right, layout.height, layout.baseOf(index)].join();
  const known = RIDGE_DRAWINGS.get(law);
  if (known?.key === key) return known;
  const { points, yAt } = ridgeShape(law, axis, layout, index);
  const drawing = { key, fill: area(points, scale.x, layout.baseOf(index)), line: polyline(points, scale.x), yAt };
  RIDGE_DRAWINGS.set(law, drawing);
  return drawing;
}

/**
 * Draws the ridges and returns the drag rule for a point on them.
 * @param {SVGSVGElement} target @param {PanelModel} model @param {LineState} state @param {number} width
 * @returns {(x: number, y: number) => LineState | null}
 */
function drawRidges(target, model, state, width) {
  const svg = el("svg", {});
  const axis = /** @type {PanelAxis} */ (model.axis);
  const rows = model.rows;
  const labelWidth = Math.min(140, Math.max(46, 14 + CHAR_WIDTH * Math.max(...rows.map((row) => shortLabel(row.label).length))));
  const layout = ridgeLayout(width, rows.length, labelWidth);
  const scale = amountScale(axis, layout);
  setAttributes(target, {
    viewBox: `0 0 ${width} ${layout.total}`,
    width,
    height: layout.total,
    "aria-label": `Distribution at each ${model.feature}, with a draggable line`,
    class: `distribution-ridges ${state.mode === "amount" ? "is-amount" : "is-percentile"}`,
  });

  const title = `Distribution at each ${model.feature}${model.aboveZero ? drawnPart(axis) : ""}`;
  text(svg, 14, 22, title, "dist-title", "start");
  const legendX = 14 + CHAR_WIDTH * 1.15 * title.length + 18;
  add(svg, "circle", { cx: legendX, cy: 18, r: 4, class: "ridge-median" });
  text(svg, legendX + 8, 22, "median", "dist-muted dist-small", "start");
  add(svg, "path", { d: DIAMOND, transform: `translate(${legendX + 64},18)`, class: "ridge-mean" });
  text(svg, legendX + 73, 22, "mean", "dist-muted dist-small", "start");
  const header = state.mode === "amount" ? "chance above the line" : `value at the line: ${model.line.label}`;
  // The legend ends with "mean"; a heading that would run into it is left out.
  if (!runsInto(legendX + 73 + CHAR_WIDTH * 4, layout.readoutRight, header)) {
    text(svg, layout.readoutRight, 22, header, "dist-muted dist-small", "end");
  }

  const dots = dotScale(model, state);
  const first = layout.baseOf(0) - 22;
  for (const [value, label] of dots.ticks) {
    const x = dotPosition(value, dots.domain, layout.dotLeft, layout.dotRight);
    add(svg, "line", { x1: x, x2: x, y1: first, y2: layout.axisY - 10, class: "ridge-grid" });
    text(svg, x, layout.axisY, label, "dist-muted dist-small", "middle");
  }

  // The line is a clip: each ridge is drawn whole on both sides of it, so a line that moves changes
  // one number and not the ridge. In amount mode the line is one place for all of them.
  const clips = add(svg, "defs", {});
  /** @param {string} id @param {number} x @param {number} w */
  const clipRect = (id, x, w) => {
    const clip = add(clips, "clipPath", { id });
    add(clip, "rect", { x, y: 0, width: w, height: layout.total });
  };
  const shared = state.mode === "amount";
  rows.forEach((row, i) => {
    if (shared ? i > 0 : row.law === null) return;
    const x = scale.x(clampToPlot(shared ? toAxis(axis, model.line.value) : row.cut, axis));
    clipRect(`ridgeBelow${i}`, 0, x);
    clipRect(`ridgeBeyond${i}`, x, width - x);
  });

  // First pass: every ridge, back to front, so the translucent fills overlap.
  const shapes = rows.map((row, i) => {
    const group = add(svg, "g", { class: "ridge-row" });
    hover(group, row.title);
    const base = layout.baseOf(i);
    const name = () => {
      const label = text(group, layout.left - 8, base - 3, shortLabel(row.label), "dist-muted", "end");
      if (label.textContent !== row.label) hover(label, row.label);
    };
    if (row.law === null) {
      name();
      text(group, layout.left + 8, base - 3, "not drawn", "dist-muted dist-small ridge-undrawn", "start");
      return null;
    }
    const shape = ridgeDrawing(row.law, axis, layout, i, scale);
    const below = `url(#ridgeBelow${shared ? 0 : i})`;
    const beyond = `url(#ridgeBeyond${shared ? 0 : i})`;
    add(group, "path", { d: shape.fill, class: "ridge-fill", "clip-path": below });
    add(group, "path", { d: shape.fill, class: "ridge-tail-fill", "clip-path": beyond });
    add(group, "path", { d: shape.line, class: "ridge-line", "clip-path": below });
    add(group, "path", { d: shape.line, class: "ridge-tail-line", "clip-path": beyond });
    const inside = row.cut > axis.min && row.cut < axis.max;
    if (state.mode === "percentile" && inside) {
      const x = scale.x(row.cut);
      add(group, "line", { x1: x, x2: x, y1: shape.yAt(row.cut) - 7, y2: base, class: "ridge-cut" });
    }
    // Draw a bar at each point-mass endpoint (0 and 1) scaled to the row height.
    for (const [at, chance] of axis.scale === "linear" ? [[0, row.zero], [1, row.one ?? 0]] : []) {
      const height = chance * layout.row;
      if (chance > 0) add(group, "rect", { x: scale.x(at) - 3, y: base - height, width: 6, height, class: "ridge-fill ridge-mass" });
    }
    name();
    return shape;
  });

  // Second pass: the marks, the dots and the readouts, above every ridge.
  rows.forEach((row, i) => {
    const group = add(svg, "g", { class: "ridge-marks" });
    hover(group, row.title);
    const base = layout.baseOf(i);
    const shape = shapes[i];
    if (shape === null) {
      text(group, layout.readoutRight, base - 4, row.readout, "dist-readout", "end");
      return;
    }
    const median = toAxis(axis, row.median);
    const mean = toAxis(axis, row.mean);
    const onAxis = (/** @type {number} */ l) => l >= axis.min && l <= axis.max;
    if (onAxis(median)) add(group, "circle", { cx: scale.x(median), cy: shape.yAt(median), r: 4, class: "ridge-median" });
    // An infinite or unknown mean has no place to mark.
    if (Number.isFinite(row.mean) && onAxis(mean)) {
      add(group, "path", {
        d: DIAMOND,
        transform: `translate(${scale.x(mean).toFixed(1)},${shape.yAt(mean).toFixed(1)})`,
        class: "ridge-mean",
      });
    }
    const dotY = base - 8;
    const dotX = (/** @type {number} */ v) => dotPosition(v, dots.domain, layout.dotLeft, layout.dotRight, dots.linear);
    const cx = dotX(row.beyond);
    if (row.ghostBeyond !== undefined) {
      const gx = dotX(row.ghostBeyond);
      add(group, "line", { x1: gx, x2: cx, y1: dotY, y2: dotY, class: "ridge-dot-move" });
      add(group, "circle", { cx: gx, cy: dotY, r: 4, class: "ridge-ghost" });
    }
    // A percentile inside the atom is exactly 0, which no dot on the amount scale can say.
    if (row.readsZero) text(group, cx, dotY + 4, "0", "dist-readout ridge-zero", "middle");
    else add(group, "circle", { cx, cy: dotY, r: 4.5, class: "ridge-dot" });
    text(group, layout.readoutRight, base - 4, row.readout, "dist-readout", "end");
    if (row.zero > 0 || row.one) {
      const chances = [["zero", row.zero], ["one", row.one ?? 0]].filter(([, p]) => Number(p) > 0);
      text(group, layout.readoutRight, base + 7, chances.map(([name, p]) => `${name} ${formatChance(Number(p), state.style)}`).join(", "), "dist-muted dist-small ridge-zero-chance", "end");
    }
  });

  const ticks = add(svg, "g", { class: "ridge-axis" });
  const amounts = axisTicks(axis, layout.right - layout.left, 52);
  const amountLabels = axisLabels(axis, amounts, model.unit);
  amounts.forEach((e, i) => {
    // The last label ends at its tick, clear of the dot column's first.
    const x = scale.x(e);
    text(ticks, x, layout.axisY, amountLabels[i], "dist-muted dist-small", layout.right - x < AXIS_END_ROOM ? "end" : "middle");
  });
  if (model.axisNote) {
    hover(ticks, model.axisNote);
    const x = layout.left - 2;
    const y = layout.axisY - 4;
    const clip = add(svg, "path", { d: `M${x + 5},${y - 5} L${x},${y} L${x + 5},${y + 5}`, class: "ridge-clip" });
    hover(clip, model.axisNote);
  }

  const threshold = thresholdMark(model, axis);
  if (threshold) {
    const x = scale.x(threshold.log10);
    const mark = add(svg, "g", { class: "dist-threshold" });
    add(mark, "line", { x1: x, x2: x, y1: 36, y2: layout.axisY - 10, class: "dist-threshold-line" });
    text(mark, x + 4, 44, threshold.label, "dist-muted dist-small", "start");
    hover(mark, threshold.hover);
  }

  if (state.mode === "amount") {
    const x = scale.x(model.line.t);
    const marker = add(svg, "g", { class: model.line.pinned ? "ridge-marker is-pinned" : "ridge-marker" });
    add(marker, "line", { x1: x, x2: x, y1: 36, y2: layout.axisY + 8, class: "ridge-line-marker" });
    const w = model.line.label.length * 6.6 + 18;
    const left = Math.min(width - w - 2, Math.max(2, x - w / 2));
    add(marker, "rect", { x: left, y: layout.axisY + 8, width: w, height: 18, rx: 9, class: "dist-pill" });
    text(marker, left + w / 2, layout.axisY + 21, model.line.label, "dist-pill-label", "middle");
    if (model.line.hint) hover(marker, model.line.hint);
  }

  patchChildren(target, svg);

  return (x, y) => {
    if (x < layout.left - 10 || x > layout.right + 10 || y < 30 || y > layout.axisY + 30) return null;
    const l = clampToPlot(scale.l(x), axis);
    if (state.mode === "amount") return { ...state, value: amountAt(axis, l) };
    const i = Math.min(rows.length - 1, Math.max(0, Math.round((y - layout.top - 16) / layout.row - 1)));
    const figures = rows[i].figures;
    return figures && { ...state, value: clampP(figures.cdf(fromAxis(axis, l))) };
  };
}

/** @param {number} p */
const clampP = (p) => Math.min(SLIDER_P[1], Math.max(SLIDER_P[0], p));

/**
 * A splice's threshold as both plots mark it: its log10 amount, its label and hover text; null
 * for any other model, or where it lies off the amount axis.
 * @param {PanelModel} model @param {PanelAxis} axis
 * @returns {{log10: number, label: string, hover: string} | null}
 */
export function thresholdMark(model, axis) {
  if (model.threshold === null) return null;
  const log10 = Math.log10(model.threshold);
  if (!(log10 >= axis.min && log10 <= axis.max)) return null;
  const amount = formatAmount(model.threshold, model.unit);
  return {
    log10,
    label: `threshold ${amount}`,
    hover: `The threshold, ${amount}: below it each row follows the law for values up to the threshold; above it, the law for values above the threshold.`,
  };
}

// ---------------------------------------------------------------------------------------------
// The fan

const FAN = { left: 56, rightInset: 120, top: 34, bottom: 262, height: 300 };

/**
 * @typedef {{canvas: HTMLCanvasElement, image: ImageData}} FanSheet
 * @typedef {{below: FanSheet, beyond: FanSheet, laws: Array<Law | null>, colours: FanColours, min: number, max: number}} FanSheets
 */

/**
 * @typedef {{surface: RGB, below: RGB[], beyond: RGB[]}} FanColours
 */

/** @type {{theme: string | null, colours: FanColours} | null} */
let readColoursFor = null;

/**
 * The fan's colours in the theme in force: the tokens change only with it, and asking the browser
 * for computed style on each frame of a drag makes it work out the page's styles first.
 * @param {HTMLElement} root @returns {FanColours}
 */
function readColours(root) {
  const theme = root.ownerDocument.documentElement.getAttribute("data-theme");
  if (readColoursFor?.theme === theme) return readColoursFor.colours;
  const style = getComputedStyle(root);
  /** @param {string} name */
  const token = (name) => hexToRgb(style.getPropertyValue(name));
  const surface = token("--surface");
  const colours = {
    surface,
    below: [surface, token("--fan-blue-1"), token("--fan-blue-2"), token("--fan-blue-3")],
    beyond: [surface, token("--fan-orange-1"), token("--fan-orange-2"), token("--fan-orange-3")],
  };
  readColoursFor = { theme, colours };
  return colours;
}

/**
 * A canvas holding pixels of this size, reusing `sheet`'s where it can.
 * @param {FanSheet | undefined} sheet @param {number} width @param {number} height
 * @returns {FanSheet}
 */
function sizedSheet(sheet, width, height) {
  const canvas = sheet?.canvas ?? document.createElement("canvas");
  if (sheet?.image.width === width && sheet.image.height === height) return sheet;
  canvas.width = width;
  canvas.height = height;
  return { canvas, image: new ImageData(width, height) };
}

/**
 * The fan's shading in each colour, kept while its laws, size and colours are the same.
 * @param {PanelNodes} nodes @param {FanModel} fan @param {number} width @param {number} height
 * @param {PanelAxis} axis @param {FanColours} colours
 */
function fanSheets(nodes, fan, width, height, axis, colours) {
  const known = nodes.fanSheets;
  const laws = fan.columns.map((column) => column.law);
  if (known && known.colours === colours && known.below.image.width === width && known.below.image.height === height &&
      known.min === axis.min && known.max === axis.max &&
      known.laws.length === laws.length && laws.every((law, i) => law === known.laws[i])) {
    return known;
  }
  const below = sizedSheet(known?.below, width, height);
  const beyond = sizedSheet(known?.beyond, width, height);
  for (const [sheet, ramp] of /** @type {Array<[FanSheet, RGB[]]>} */ ([[below, colours.below], [beyond, colours.beyond]])) {
    fanPixels(fan, width, height, axis, ramp, sheet.image.data);
    sheet.canvas.getContext("2d")?.putImageData(sheet.image, 0, 0);
  }
  nodes.fanSheets = { below, beyond, laws, colours, min: axis.min, max: axis.max };
  return nodes.fanSheets;
}

/**
 * Draws the fan and returns the drag rule for a point on it.
 * @param {PanelNodes} nodes @param {PanelModel} model @param {LineState} state @param {number} width
 * @param {FanColours} colours @param {boolean} dragging a predictor is moving: shade at half the size
 * @returns {(x: number, y: number) => LineState | null}
 */
function drawFan(nodes, model, state, width, colours, dragging) {
  const target = nodes.fan;
  const svg = el("svg", {});
  const axis = /** @type {PanelAxis} */ (model.axis);
  const fan = model.fan;
  const left = FAN.left;
  const right = width - FAN.rightInset;
  const { top, bottom } = FAN;
  const plotW = right - left;
  const plotH = bottom - top;
  const span = axis.max - axis.min;
  /** @param {number} l */
  const y = (l) => bottom - ((clampToPlot(l, axis) - axis.min) / span) * plotH;
  setAttributes(target, {
    viewBox: `0 0 ${width} ${FAN.height}`,
    width,
    height: FAN.height,
    "aria-label": `Density fan of the distribution across ${model.feature}, with the same line`,
  });
  if (model.spreadNote) hover(svg, model.spreadNote);

  const title = `Distribution across ${model.feature}${model.aboveZero ? drawnPart(axis) : ""}`;
  const caption = `shade: how likely, within each ${model.feature}; orange: past the line`;
  text(svg, 14, 22, title, "dist-title", "start");
  if (!runsInto(14 + CHAR_WIDTH * 1.15 * title.length, width - 14, caption)) {
    text(svg, width - 14, 22, caption, "dist-muted dist-small", "end");
  }

  // The canvas is shaded at device pixels and drawn at the plot's CSS size, stopping at twice that
  // size. The shading depends on the laws and not on the line, which only clips one colour over the
  // other, so a line that moves repaints from the sheets; a moving predictor makes new ones.
  const dpr = Math.min(2, Math.max(1, globalThis.devicePixelRatio || 1));
  const deviceW = Math.round(plotW * dpr);
  const deviceH = Math.round(plotH * dpr);
  const canvas = nodes.fanShade;
  if (canvas.width !== deviceW || canvas.height !== deviceH) {
    canvas.width = deviceW;
    canvas.height = deviceH;
  }
  const box = `${left} ${top} ${plotW} ${plotH}`;
  if (nodes.fanBox !== box) {
    nodes.fanBox = box;
    Object.assign(canvas.style, { left: `${left}px`, top: `${top}px`, width: `${plotW}px`, height: `${plotH}px` });
  }
  const context = canvas.getContext("2d");
  if (context) {
    const sheets = fanSheets(nodes, fan, dragging ? Math.ceil(deviceW / 2) : deviceW, dragging ? Math.ceil(deviceH / 2) : deviceH, axis, colours);
    context.drawImage(sheets.below.canvas, 0, 0, deviceW, deviceH);
    context.save();
    context.beginPath();
    fanBeyondRegion(fan, deviceW, deviceH, axis).forEach(([x, row], i) => {
      if (i) context.lineTo(x, row);
      else context.moveTo(x, row);
    });
    context.closePath();
    context.clip();
    context.drawImage(sheets.beyond.canvas, 0, 0, deviceW, deviceH);
    context.restore();
  }

  const positions = fanPositions(fan);
  const n = fan.columns.length;
  // The mean and the median are drawn only where they are numbers: an infinite or unknown mean
  // leaves a gap. The line's cut is drawn in every column with a law, on the plot's edge where it
  // lies off it.
  /** @param {number} value @returns {number | null} */
  const placed = (value) => (Number.isFinite(value) ? y(toAxis(axis, value)) : null);
  /** @type {Array<{at: (column: FanColumn) => number | null, cls: string, label: string}>} */
  const lines = [
    { at: (c) => placed(c.mean), cls: "fan-average", label: "mean" },
    { at: (c) => placed(c.median), cls: "fan-median", label: "median" },
    { at: (c) => (c.law === null ? null : y(c.cut)), cls: "fan-cut", label: model.line.label },
  ];
  for (const line of lines) {
    const d = fanLine(fan, positions, line.at, left, plotW);
    add(svg, "path", { d, class: "fan-halo" });
    add(svg, "path", { d, class: `fan-line ${line.cls}` });
  }
  const threshold = thresholdMark(model, axis);
  if (threshold) {
    const at = y(threshold.log10);
    const mark = add(svg, "g", { class: "dist-threshold" });
    add(mark, "line", { x1: left, x2: right, y1: at, y2: at, class: "dist-threshold-line" });
    text(mark, left + 4, at - 4, threshold.label, "dist-muted dist-small", "start");
    hover(mark, threshold.hover);
  }
  // A line is named at its last point; one with none is not named.
  const named = lines.flatMap(({ label, at }) => {
    const end = lineEnd(fan, at);
    return end === null ? [] : [{ label, y: end }];
  });
  const labelYs = spreadLabels(named.map((line) => line.y + 3.5), 12, top + 4, bottom + 4);
  named.forEach((line, i) => text(svg, right + 6, labelYs[i], line.label, "dist-readout dist-small", "start"));

  const amounts = axisTicks(axis, plotH, 16);
  const amountLabels = axisLabels(axis, amounts, model.unit);
  amounts.forEach((e, i) => text(svg, left - 6, y(e) + 3.5, amountLabels[i], "dist-muted dist-small", "end"));
  if (fan.kind === "levels") {
    const band = plotW / n;
    const longest = Math.max(...fan.columns.map((column) => String(column.level).length));
    const stride = Math.max(1, Math.ceil((longest * CHAR_WIDTH + 8) / band));
    fan.columns.forEach((column, i) => {
      if (i % stride) return;
      const label = text(svg, left + (i + 0.5) * band, bottom + 15, shortLabel(String(column.level)), "dist-muted dist-small", "middle");
      if (label.textContent !== column.level) hover(label, String(column.level));
    });
  } else {
    const xs = fan.columns.map((column) => Number(column.x));
    const lo = Math.min(...xs);
    const hi = Math.max(...xs);
    for (const v of niceTicks(lo, hi, Math.max(2, Math.floor(plotW / 80)))) {
      const x = hi > lo ? left + ((v - lo) / (hi - lo)) * plotW : left + plotW / 2;
      text(svg, x, bottom + 15, fmt(v), "dist-muted dist-small", "middle");
    }
  }
  text(svg, right, bottom + 29, model.feature, "dist-muted dist-small", "end");
  patchChildren(target, svg);
  return (x, yy) => {
    if (x < left || x > right || yy < top || yy > bottom) return null;
    const l = axis.min + ((bottom - yy) / plotH) * span;
    if (state.mode === "amount") return { ...state, value: amountAt(axis, l) };
    const column = fan.columns[columnAt(fan, positions, x - left, plotW)];
    return column.figures && { ...state, value: clampP(column.figures.cdf(fromAxis(axis, l))) };
  };
}
