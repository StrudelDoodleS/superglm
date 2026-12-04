// @ts-check
// Splice payloads written by hand from the plan's contracts (§6), in the shape Python sends
// them: a split and a layer splice of the mock-up's model, Gamma body with Mean and CV terms,
// a chance above the threshold (split only) and a tail with Scale terms. tsc checks each
// against the typedefs in api/contracts.js.

/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').TermPayload} TermPayload */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').SpliceState} SpliceState */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').SpliceSummaryPayload} SpliceSummaryPayload */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').TimelineEntry} TimelineEntry */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').SplicePiece} SplicePiece */

import { neutralCopy } from "./neutral_copy.js";

// The stage's own words besides neutral_copy.js's list: the editor never says what a value costs.
const PRICE_WORDS = /\b(?:price|prices|priced|charged)\b/i;

/**
 * The banned words `text` contains: neutral_copy.js's, then "price" for any word of pricing.
 * @param {string} text
 */
export function spliceBannedWords(text) {
  return [...neutralCopy(text), ...(PRICE_WORDS.test(text) ? ["price"] : [])];
}

/** The text a markup string shows: tags dropped, attribute values kept, entities read. @param {string} html */
export function shownText(html) {
  const attributes = [...html.matchAll(/(?:title|aria-label)="([^"]*)"/g)].map((match) => match[1]);
  const text = html.replace(/<[^>]*>/g, " ");
  return [text, ...attributes].join(" ").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/\s+/g, " ").trim();
}

export const STRUCTURAL = "Changes that refit are not offered for a splice yet.";

const PIECES = Object.freeze({
  body: { piece: /** @type {SplicePiece} */ ("body"), label: "Body", note: "up to the threshold" },
  exceedance: { piece: /** @type {SplicePiece} */ ("exceedance"), label: "Chance above threshold", note: "odds" },
  tail: { piece: /** @type {SplicePiece} */ ("tail"), label: "Tail", note: "above the threshold" },
});

const PARAMETERS = Object.freeze({
  "body.mean": { label: "Mean", role: "average" },
  "body.scale": { label: "CV", role: "spread" },
  exceedance: { label: null, role: "average" },
  "tail.scale": { label: "Scale", role: "average" },
});

/**
 * One splice term, as the piece's own payload re-keyed plus the piece fields.
 * @param {keyof typeof PARAMETERS} parameter @param {string} column @param {"spline"|"categorical"} kind
 * @returns {TermPayload}
 */
function spliceTerm(parameter, column, kind) {
  const piece = /** @type {SplicePiece} */ (parameter.split(".")[0]);
  const { label, note } = PIECES[piece];
  const { label: parameterLabel, role } = PARAMETERS[parameter];
  const levels = kind === "categorical" ? ["a", "b", "c"] : null;
  return {
    kind,
    term_type: kind,
    x: [0, 1, 2],
    y: [0.9, 1, 1.2],
    original_y: [0.9, 1, 1.2],
    previous_y: null,
    levels,
    n_points: 3,
    controls: null,
    group_display: null,
    impact: {},
    effective_df: kind === "spline" ? 3.4 : 2,
    shape: { available: false, reason: STRUCTURAL, ranges: [], support: null, specials: [] },
    pending: null,
    unseen: null,
    unsmoothed: false,
    piece,
    piece_label: label,
    piece_note: note,
    parameter,
    parameter_label: parameterLabel,
    parameter_role: role,
    term_label: column,
    title: column,
    x_label: column,
    y_label: piece === "exceedance" ? "Odds relativity" : "Relativity",
    unavailable: { special: STRUCTURAL, free_levels: STRUCTURAL, unsmoothed: STRUCTURAL, unseen: STRUCTURAL },
  };
}

/**
 * A split splice's terms in an order that mixes the pieces, so the grouping cannot lean on it.
 * @returns {Record<string, TermPayload>}
 */
export function splitTerms() {
  return {
    "body.mean:age": spliceTerm("body.mean", "age", "spline"),
    "tail.scale:age": spliceTerm("tail.scale", "age", "spline"),
    "exceedance:age": spliceTerm("exceedance", "age", "spline"),
    "body.scale:group": spliceTerm("body.scale", "group", "categorical"),
    "body.mean:group": spliceTerm("body.mean", "group", "categorical"),
    "exceedance:group": spliceTerm("exceedance", "group", "categorical"),
    "exceedance:region": spliceTerm("exceedance", "region", "categorical"),
    "tail.scale:group": spliceTerm("tail.scale", "group", "categorical"),
  };
}

/** @returns {Record<string, TermPayload>} */
export function layerTerms() {
  return Object.fromEntries(Object.entries(splitTerms()).filter(([key]) => !key.startsWith("exceedance")));
}

/**
 * `EditorSnapshot.splice`.
 * @param {"split"|"layer"} method
 * @param {Partial<SpliceState>} [overrides]
 * @returns {SpliceState}
 */
export function spliceState(method, overrides = {}) {
  const split = method === "split";
  return {
    threshold: 10000,
    method,
    unit: null,
    observed_share: 0.0404,
    fitted_share: split ? 0.0404 : 0.0170,
    share_source: split ? "exceedance" : "body",
    pieces: split ? [PIECES.body, PIECES.exceedance, PIECES.tail] : [PIECES.body, PIECES.tail],
    tail_shape: { value: 0.22, lower: 0.15, upper: 0.31, level: 0.95, varies: [] },
    ...overrides,
  };
}

/**
 * The /summary answer of a splice session.
 * @param {"split"|"layer"} method
 * @param {Partial<SpliceSummaryPayload>} [overrides]
 * @returns {SpliceSummaryPayload}
 */
export function spliceSummary(method, overrides = {}) {
  const state = spliceState(method);
  const split = method === "split";
  const pieces = [
    { piece: /** @type {SplicePiece} */ ("body"), label: "Body", rows: split ? 23030 : 24000, converged: true, terms: "Mean: age, group · CV: group" },
    ...(split
      ? [{ piece: /** @type {SplicePiece} */ ("exceedance"), label: "Chance above threshold", rows: 24000, converged: true, terms: "age, group, region" }]
      : []),
    { piece: /** @type {SplicePiece} */ ("tail"), label: "Tail", rows: 970, converged: false, terms: "Scale: age, group · Shape: one value" },
  ];
  return {
    kind: "splice",
    available: true,
    header: `Splice · Gamma body · ${method}`,
    threshold: state.threshold,
    unit: null,
    rows: 24000,
    observed_share: state.observed_share,
    fitted_share: state.fitted_share,
    in_force_share: state.fitted_share,
    share_source: state.share_source,
    pieces,
    tail_shape: state.tail_shape,
    model_revision: 4,
    request_sequence: 1,
    in_force: "a1b2c3",
    ...overrides,
  };
}

/**
 * A splice session's history entry for an edit to `term`.
 * @param {string} term @param {string} id
 * @returns {TimelineEntry}
 */
export function spliceEdit(term, id) {
  const payload = splitTerms()[term];
  return {
    kind: "edit",
    status: "edit",
    id,
    time: 1764849600,
    note: null,
    label: "Shift 3 – 5",
    term,
    term_label: payload.term_label,
    operation: "shift",
    predictor: payload.parameter,
    predictor_label: payload.parameter_label ?? null,
    predictor_role: payload.parameter_role === "spread" ? "spread" : "average",
    piece: payload.piece,
    piece_label: payload.piece_label,
    redo: false,
  };
}
