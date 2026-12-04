// @ts-check
// The splice's threshold card at the top of the feature list: read-only. It
// shows the threshold in a number box, the unit beside it when one is set,
// the method, the share above the threshold of the rows, each counted by its
// weight, and the fitted share with where it comes from, and the tail shape
// with its band. The fitted share follows each edit through the summary
// evidence: an arrow gives the share in force when it differs from the opened
// fit's at the shown rounding, and a dash when the page has none for it.

import { escapeHTML } from "../format.js";

/** @typedef {import('../api/contracts.js').SpliceState} SpliceState */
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
 * @property {string} fittedLabel "Fitted", or "From the body" where the body gives the share
 * @property {string} fitted the opened fit's share
 * @property {string|null} inForce the share in force, only where it differs from `fitted` as shown;
 *   "—" where the page has no share for the model in force
 * @property {"current"|"updating"|"unread"} status whether `inForce` is the model in force's, an
 *   earlier model's while a newer one is asked, or missing
 * @property {string} shape the tail shape's value
 * @property {string} band its band, "95% 0.15 to 0.31"
 * @property {string} shapeNote "at the threshold" for a shape that varies with inputs, else ""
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

/** The threshold as a plain number, without the float noise of its last bits. @param {number} value */
export function thresholdNumber(value) {
  return Number.isFinite(value) ? String(Number(value.toPrecision(12))) : "—";
}

/** @param {number|null|undefined} value */
function shapeNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(2) : "—";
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
  const status = reading?.status ?? "current";
  const inForce = status === "unread" ? "—" : reading?.share == null ? null : sharePercent(reading.share);
  const shape = splice.tail_shape;
  const level = Math.round(100 * (shape.level ?? 0.95));
  return {
    threshold: thresholdNumber(splice.threshold),
    unit: splice.unit || null,
    method: splice.method === "layer" ? "Layer" : "Split",
    observed: sharePercent(splice.observed_share),
    fittedLabel: splice.share_source === "body" ? "From the body" : "Fitted",
    fitted,
    inForce: inForce !== null && inForce !== fitted ? inForce : null,
    status,
    shape: shapeNumber(shape.value),
    band: `${level}% ${shapeNumber(shape.lower)} to ${shapeNumber(shape.upper)}`,
    shapeNote: shape.varies?.length ? "at the threshold" : "",
  };
}

/**
 * The card's markup. The box is a read-only number with no edit affordance;
 * the unit, when set, sits beside it. Help is in the title's popover.
 * @param {ThresholdCard} card
 */
export function thresholdCardMarkup(card) {
  const unit = card.unit ? `<span class="threshold-unit">${escapeHTML(card.unit)}</span>` : "";
  const said = {
    current: `now ${card.inForce}, as edited`,
    updating: `${card.inForce} for an earlier edit, updating`,
    unread: "as edited: not read",
  }[card.status];
  const arrow = card.inForce === null
    ? ""
    : ` <span class="threshold-arrow"${card.status === "current" ? "" : ` data-${card.status}="true"`}`
      + ` aria-label="${escapeHTML(said)}">→ ${escapeHTML(card.inForce)}</span>`;
  const note = card.shapeNote ? ` <span class="threshold-muted">${escapeHTML(card.shapeNote)}</span>` : "";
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
    + ` <span class="threshold-muted">${escapeHTML(card.band)}</span></div>`;
}
