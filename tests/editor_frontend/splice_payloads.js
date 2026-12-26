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
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').SpliceExceedanceLink} SpliceExceedanceLink */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').SplicePanelResponse} SplicePanelResponse */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').SpliceRiskResponse} SpliceRiskResponse */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').DistributionPanelResponse} DistributionPanelResponse */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').DisplaySpec} DisplaySpec */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').TermKnots} TermKnots */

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

/** The session tools a splice does not offer (§6.1), each with its sentence. */
export const SPLICE_SESSION_OFF = Object.freeze({
  refit: STRUCTURAL,
  final_fit: "A final fit is not offered for a splice yet.",
  cv: "Cross-validation is not offered for a splice yet.",
  structural: STRUCTURAL,
  metrics: "Compare splice fits in Validation, under Assess.",
  refit_offset: "Refitting with an edited offset is not offered for a splice.",
  profile_distribution: "A splice fits its pieces' distribution parameters in the fit itself.",
  export_structure: "Export a splice as joblib; it keeps its history.",
  export_xlsx: "Export a splice as joblib; it keeps its history.",
  export_final: "A final fit is not offered for a splice yet.",
  save_session: "Session files hold SuperGLM models. Export the edited splice as joblib.",
  rating_table: "A table of factors is not offered for a splice.",
});

/** The term tools a splice term does not offer (§6.1), each with its sentence. */
export const SPLICE_TERM_OFF = Object.freeze({
  special: STRUCTURAL,
  free_levels: STRUCTURAL,
  unsmoothed: STRUCTURAL,
  unseen: STRUCTURAL,
});

/** A splice term's Knots tool: off, with the structural sentence, and no knots to adjust. @returns {TermKnots} */
function knotsOff() {
  return {
    available: false, reason: STRUCTURAL, positions: null, count: null, strategy: null, alpha: null,
    from_editor: false, lo: null, hi: null, min_gap: null, max_count: null, resettable: false, even_only: null,
  };
}

/**
 * The chance above the threshold is an ordinary binomial SuperGLM: its curves are shown as one
 * is under its link (editor/display.py), "odds" only on a logit link.
 * @type {Readonly<Record<"logit"|"probit", {display:DisplaySpec, y_label:string, note:string}>>}
 */
export const EXCEEDANCE_DISPLAY = Object.freeze({
  logit: { display: { kind: "relativity", link: "logit" }, y_label: "relativity of the odds", note: "How often a value goes above · odds" },
  probit: { display: { kind: "additive", link: "probit" }, y_label: "effect on the probit scale", note: "How often a value goes above" },
});

const PIECES = Object.freeze({
  body: { piece: /** @type {SplicePiece} */ ("body"), label: "Values up to 10,000", note: "How large an ordinary value is · Gamma" },
  exceedance: { piece: /** @type {SplicePiece} */ ("exceedance"), label: "Chance of passing 10,000", note: "How often a value goes above · odds" },
  tail: { piece: /** @type {SplicePiece} */ ("tail"), label: "Values above 10,000", note: "How large a large value is · generalised Pareto" },
});

/** @type {DisplaySpec} */
const LOG_RELATIVITY = { kind: "relativity", link: "log" };

const PARAMETERS = Object.freeze({
  "body.mean": { label: "Mean", role: "average", y_label: "relativity" },
  "body.scale": { label: "CV", role: "spread", y_label: "relativity of the CV" },
  exceedance: { label: null, role: "average", y_label: EXCEEDANCE_DISPLAY.logit.y_label },
  "tail.scale": { label: "Scale", role: "average", y_label: "relativity of the scale" },
});

/**
 * One splice term, as the piece's own payload re-keyed plus the piece fields.
 * @param {keyof typeof PARAMETERS} parameter @param {string} column @param {"spline"|"categorical"} kind
 * @returns {TermPayload}
 */
function spliceTerm(parameter, column, kind) {
  const piece = /** @type {SplicePiece} */ (parameter.split(".")[0]);
  const { label, note } = PIECES[piece];
  const { label: parameterLabel, role, y_label: yLabel } = PARAMETERS[parameter];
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
    y_label: yLabel,
    display: piece === "exceedance" ? { ...EXCEEDANCE_DISPLAY.logit.display } : { ...LOG_RELATIVITY },
    knots: knotsOff(),
    unavailable: { ...SPLICE_TERM_OFF },
  };
}

/**
 * The split splice's terms with its chance above the threshold fitted under a probit link: its
 * curves are effects on the probit scale, and its heading says nothing of odds.
 * @returns {Record<string, TermPayload>}
 */
export function probitTerms() {
  const { display, y_label: yLabel, note } = EXCEEDANCE_DISPLAY.probit;
  return Object.fromEntries(Object.entries(splitTerms()).map(([key, term]) => [
    key,
    term.piece === "exceedance" ? { ...term, display: { ...display }, y_label: yLabel, piece_note: note } : term,
  ]));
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
 * A splice session's editor state: its terms, its splice, every session tool it does not offer,
 * and the model in force, `edited` unless `overrides` says otherwise.
 * @param {"split"|"layer"} method
 * @param {Partial<import('../../src/superglm/editor/app/api/contracts.js').EditorSnapshot>} [overrides]
 * @returns {import('../../src/superglm/editor/app/api/contracts.js').EditorSnapshot}
 */
export function spliceSnapshot(method, overrides = {}) {
  const terms = method === "split" ? splitTerms() : layerTerms();
  return {
    model_revision: 4,
    in_force: "edited",
    // The widget compares model objects, and a splice session's view is both its model and its
    // reference model (§5.1), so the flag stays true through every edit.
    in_force_is_original: true,
    selected_term: "body.mean:group",
    terms,
    selection: {},
    undo_redo: { undo: "Shift", redo: null },
    timeline: [],
    unavailable: { ...SPLICE_SESSION_OFF },
    splice: spliceState(method),
    ...overrides,
  };
}

/**
 * The link-scale predictors of one row of a split splice's Gamma body, log-linked tail and
 * chance above.
 * @param {number} shift moves every predictor, so the fitted and edited rows differ
 */
function predictors(shift, exceedance = -3) {
  return { body: [7 + shift, -1], tail: [6 + shift, 0.22], exceedance: exceedance + shift };
}

/**
 * The /distribution answer for a splice term: per-row piece predictors, and the slot the
 * dragged term moves.
 * @param {"splice"|"unavailable"} [kind]
 * @returns {SplicePanelResponse}
 */
export function splicePanel(kind = "splice") {
  const rows = (/** @type {number} */ shift) => ({ rows: [predictors(shift)], columns: [predictors(shift)] });
  return {
    kind,
    feature: "age",
    empty_reason: null,
    rows: [{ label: "40", x: 40, level: null }],
    columns: [{ x: 40, level: null }],
    parameters: [],
    term_keys: { "body.mean": "body.mean:age" },
    sweep: kind === "splice" ? "numeric" : null,
    splice: {
      threshold: 10000,
      method: "split",
      body_family: "gamma",
      body_links: [{ kind: "log" }, { kind: "log" }],
      tail_links: [{ kind: "log" }, { kind: "bounded_logit", lower: 0, upper: 1 }],
      exceedance_link: { kind: "logit" },
    },
    pieces: { fitted: rows(0), edited: rows(0.1) },
    slot: { piece: "body", index: 0 },
    amount_axis: { scale: "log10", min: 1, max: 6, clipped_below: false },
    amount_unit: null,
    reference: [],
    cap_note: null,
  };
}

/**
 * A /distribution answer's predictors, the two formats told apart by `kind` alone: tsc checks
 * that a splice tag narrows the answer to the splice format and any other tag to the SuperLSS
 * one, which holds only while the two formats share no tag (§6.4).
 * @param {DistributionPanelResponse|SplicePanelResponse} panel
 */
export function panelPredictors(panel) {
  switch (panel.kind) {
    case "splice":
    case "unavailable":
      return panel.pieces;
    default:
      return panel.eta;
  }
}

/** @param {SplicePanelResponse["kind"]} kind */
const spliceKind = (kind) => kind;
// @ts-expect-error a SuperLSS panel's tag is never a splice panel's
spliceKind("numeric");

/**
 * The /risk answer of a split splice whose chance above the threshold has `link`.
 * @param {SpliceExceedanceLink} link
 * @param {number} [exceedance]
 * @returns {SpliceRiskResponse}
 */
export function spliceRisk(link, exceedance = -3) {
  return {
    kind: "splice",
    reason: null,
    features: [{ column: "age", kind: "numeric", min: 18, max: 90, reference: 40, levels: null, terms: {} }],
    reference: { fitted: predictors(0, exceedance), edited: predictors(0, exceedance) },
    risks: [{ id: "a", values: { age: 40 }, pieces: { fitted: predictors(0, exceedance), edited: predictors(0.1, exceedance) } }],
    splice: {
      threshold: 10000,
      method: "split",
      body_family: "gamma",
      body_links: [{ kind: "log" }, { kind: "log" }],
      tail_links: [{ kind: "log" }, { kind: "bounded_logit", lower: 0, upper: 1 }],
      exceedance_link: link,
    },
    amount_axis: { scale: "log10", min: 1, max: 6, clipped_below: false },
    amount_unit: null,
    layer_check: null,
  };
}

/**
 * The /risk answer of a splice whose body the page has no maths for, as the server sends it for
 * a GeneralizedGammaLSS body: no body family, no axis, and the body's three predictors.
 * @returns {SpliceRiskResponse}
 */
export function spliceRiskUnavailable() {
  const pieces = { body: [8, -0.4, 0.2], tail: [7.5, 0.1], exceedance: -2.5 };
  const drawn = spliceRisk({ kind: "logit" });
  return {
    ...drawn,
    kind: "unavailable",
    reason: "Explain does not draw a splice with a GeneralizedGammaLSS body yet; the rest of the editor works for it.",
    reference: { fitted: pieces, edited: pieces },
    risks: [{ id: "a", values: { age: 40 }, pieces: { fitted: pieces, edited: pieces } }],
    splice: { ...drawn.splice, body_family: null, body_links: [{ kind: "log" }, { kind: "log" }, { kind: "identity" }] },
    amount_axis: null,
    layer_check: null,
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
    { piece: /** @type {SplicePiece} */ ("body"), label: "Values up to 10,000", rows: split ? 23030 : 24000, converged: true, terms: "Mean: age, group · CV: group" },
    ...(split
      ? [{ piece: /** @type {SplicePiece} */ ("exceedance"), label: "Chance of passing 10,000", rows: 24000, converged: true, terms: "age, group, region" }]
      : []),
    { piece: /** @type {SplicePiece} */ ("tail"), label: "Values above 10,000", rows: 970, converged: false, terms: "Scale: age, group · Shape: one value" },
  ];
  return {
    kind: "splice",
    available: true,
    header: `Splice · Gamma up to 10,000 · generalised Pareto above · ${method}`,
    threshold: state.threshold,
    unit: null,
    rows: 24000,
    observed_share: state.observed_share,
    fitted_share: state.fitted_share,
    in_force_share: state.fitted_share,
    share_source: state.share_source,
    pieces,
    tail_shape: state.tail_shape,
    source: "in_force",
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

/**
 * A splice session's history entry for a Revert, which acts in every piece: no piece and no
 * predictor, as the server sends it.
 * @param {string} id
 * @returns {TimelineEntry}
 */
export function spliceRevert(id) {
  return {
    kind: "structural",
    operation: "revert_to_original",
    term: null,
    label: "revert to original model",
    redo: false,
    id,
    time: 1764849600,
    note: null,
    status: "applied",
    piece: null,
    piece_label: null,
    predictor: null,
    predictor_label: null,
  };
}
