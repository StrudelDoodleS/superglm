// @ts-check
// The splice's threshold card at the top of the feature list: read-only. It
// shows the threshold in a number box, the unit beside it when one is set,
// the method, the share above the threshold of the rows, each counted by its
// weight, and the fitted share with where it comes from, and the tail shape
// with its band, or what the fit did where the shape is at a limit of its
// range. The fitted share follows each edit through the summary
// evidence: an arrow gives the share in force when it differs from the opened
// fit's at the shown rounding, and a dash when the page has none for it.

import { escapeHTML } from "../format.js";

/** @typedef {import('../api/contracts.js').SpliceState} SpliceState */
/** @typedef {import('../api/contracts.js').SpliceTailShape} SpliceTailShape */
/**
 * The share in force as the page holds it (state/selectors.js `selectThresholdShare`).
 * @typedef {{share:number|null, status:"current"|"updating"|"unread"}} ThresholdShare
 */

/**
 * The card's text, ready to draw.
 * @typedef {Object} ThresholdCard
 * @property {string} threshold the number alone, never its unit
 * @property {string|null} unit
 * @property {string} method "Split" or "Layer"
 * @property {string} observed
 * @property {string} fittedLabel label for the fitted share above the threshold (`shareLabel`)
 * @property {string} fitted the opened fit's share
 * @property {string|null} inForce the share in force, only where it differs from `fitted` as shown;
 *   "—" where the page has no share for the model in force
 * @property {"current"|"updating"|"unread"} status whether `inForce` is the model in force's, an
 *   earlier model's while a newer one is asked, or missing
 * @property {string} shape the tail shape's value
 * @property {string} band its band, "95% 0.15 to 0.31", or "" where it has none
 * @property {string} shapeNote "at the threshold" for a shape that varies with inputs, the
 *   scope sentence where it is read over only some rows, else ""
 * @property {string} limit the sentence for a shape at a limit of its range, else ""
 */

/**
 * A share as the card shows it: a percentage to two decimals, or to two
 * significant figures below 0.1%.
 * @param {number|null|undefined} share
 */
export function sharePercent(share) {
  if (typeof share !== "number" || !Number.isFinite(share)) return "—";
  const percent = 100 * share;
  return `${percent === 0 || Math.abs(percent) >= 0.1 ? percent.toFixed(2) : percent.toPrecision(2)}%`;
}

/**
 * Return the label for the fitted share above the threshold: "Fitted" for a split model's own
 * chance part, or "From values up to it" when read from the layer model's lower part.
 * @param {"exceedance"|"body"} source
 */
export const shareLabel = (source) => (source === "body" ? "From values up to it" : "Fitted");

/** The threshold as a plain number, without the float noise of its last bits. @param {number} value */
export function thresholdNumber(value) {
  return Number.isFinite(value) ? String(Number(value.toPrecision(12))) : "—";
}

/** @param {number|null|undefined} value */
export function shapeNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(2) : "—";
}

/**
 * The tail shape's band as the card, its locked row and the Summary tab show it: null where the
 * payload withholds it because the shape is at a limit, as its `limit` says.
 * @param {SpliceTailShape|null|undefined} shape
 * @returns {{level:string, ends:string}|null}
 */
export function shapeBand(shape) {
  if (shape?.limit && shape.lower === null && shape.upper === null) return null;
  return {
    level: `${Math.round(100 * (shape?.level ?? 0.95))}%`,
    ends: `${shapeNumber(shape?.lower)} to ${shapeNumber(shape?.upper)}`,
  };
}

/**
 * The share in force beside the opened fit's share `fitted` (as shown), by `reading`: null where
 * it is the opened fit's at the shown rounding or the page holds none yet, "—" where the page
 * has no share for the model in force. The card and the Summary tab both draw it by this rule.
 * @param {string} fitted
 * @param {ThresholdShare|null} reading
 * @returns {{inForce:string|null, status:"current"|"updating"|"unread"}}
 */
export function shareInForce(fitted, reading) {
  const status = reading?.status ?? "current";
  const inForce = status === "unread" ? "—" : reading?.share == null ? null : sharePercent(reading.share);
  return { inForce: inForce !== null && inForce !== fitted ? inForce : null, status };
}

/**
 * The arrow to the share in force, with what it says to a screen reader: "now", as edited, only
 * for the model in force's share; an earlier edit's while a newer one is asked; not read after a
 * failure. Empty where there is no share in force to give.
 * @param {{inForce:string|null, status:"current"|"updating"|"unread"}} share
 */
export function shareArrowMarkup({ inForce, status }) {
  if (inForce === null) return "";
  const said = {
    current: `now ${inForce}, as edited`,
    updating: `${inForce} for an earlier edit, updating`,
    unread: "as edited: not read",
  }[status];
  return ` <span class="threshold-arrow"${status === "current" ? "" : ` data-${status}="true"`}`
    + ` aria-label="${escapeHTML(said)}">→ ${escapeHTML(inForce)}</span>`;
}

/**
 * The card for `splice`, with `reading`, the share in force as the page holds it: an earlier
 * model's share is drawn only while a newer one is asked, marked updating, and a dash where
 * the page has none for the model in force.
 * @param {SpliceState} splice
 * @param {ThresholdShare|null} reading
 * @returns {ThresholdCard}
 */
export function thresholdCard(splice, reading) {
  const fitted = sharePercent(splice.fitted_share);
  const { inForce, status } = shareInForce(fitted, reading);
  const shape = splice.tail_shape;
  const band = shapeBand(shape);
  return {
    threshold: thresholdNumber(splice.threshold),
    unit: splice.unit || null,
    method: splice.method === "layer" ? "Layer" : "Split",
    observed: sharePercent(splice.observed_share),
    fittedLabel: shareLabel(splice.share_source),
    fitted,
    inForce,
    status,
    shape: shapeNumber(shape.value),
    band: band ? `${band.level} ${band.ends}` : "",
    shapeNote: shape.scope ?? (shape.varies?.length ? "at the threshold" : ""),
    limit: shape.limit ?? "",
  };
}

/**
 * The card's markup. The box is a read-only number with no edit affordance;
 * the unit, when set, sits beside it. Help is in the title's popover.
 * @param {ThresholdCard} card
 */
export function thresholdCardMarkup(card) {
  const unit = card.unit ? `<span class="threshold-unit">${escapeHTML(card.unit)}</span>` : "";
  const arrow = shareArrowMarkup(card);
  const note = card.shapeNote ? ` <span class="threshold-muted">${escapeHTML(card.shapeNote)}</span>` : "";
  const band = card.band ? ` <span class="threshold-muted">${escapeHTML(card.band)}</span>` : "";
  const limit = card.limit ? `<div class="threshold-card-line threshold-limit">${escapeHTML(card.limit)}</div>` : "";
  return `<div class="threshold-card-head">`
    + `<span class="threshold-card-title" tabindex="0" data-help-control="splice_threshold">Threshold</span>`
    + `<span class="threshold-card-method">${escapeHTML(card.method)}</span></div>`
    + `<div class="threshold-card-value"><span class="threshold-box" role="textbox" aria-readonly="true"`
    + ` aria-label="Threshold">${escapeHTML(card.threshold)}</span>${unit}</div>`
    + `<div class="threshold-card-line"><span>Above</span><b>${escapeHTML(card.observed)}</b>`
    + `<span class="threshold-muted">of rows, weighted</span></div>`
    + `<div class="threshold-card-line" data-share="fitted"><span>${escapeHTML(card.fittedLabel)}</span>`
    + `<b>${escapeHTML(card.fitted)}</b>${arrow}</div>`
    + `<div class="threshold-card-line" data-share="shape"><span>Tail shape</span><b>${escapeHTML(card.shape)}</b>${note}`
    + `${band}</div>${limit}`;
}
