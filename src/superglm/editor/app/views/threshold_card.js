// @ts-check
// The splice's threshold card at the top of the feature list: read-only. It
// shows the threshold in a number box, the unit beside it when one is set,
// the method, the share of rows above the threshold and the fitted share with
// where it comes from, and the tail shape with its band. The fitted share
// follows each edit through the summary evidence: an arrow gives the share in
// force when it differs from the opened fit's at the shown rounding.

import { escapeHTML } from "../format.js";

/** @typedef {import('../api/contracts.js').SpliceState} SpliceState */
/** @typedef {import('../api/contracts.js').SpliceSummaryPayload} SpliceSummaryPayload */

/**
 * The card's text, ready to draw.
 * @typedef {Object} ThresholdCard
 * @property {string} threshold the number alone, never its unit
 * @property {string|null} unit
 * @property {string} method "Split" or "Layer"
 * @property {string} observed
 * @property {string} fittedLabel "Fitted", or "From the body" where the body gives the share
 * @property {string} fitted the opened fit's share
 * @property {string|null} inForce the share in force, only where it differs from `fitted` as shown
 * @property {boolean} updating the share in force is from an earlier model, and a newer one is asked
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
 * The card for `splice`. `summary` is the latest splice summary the page holds,
 * whatever model it answered for, and `current` whether that model is the one
 * in force: an older answer still gives the share in force, marked updating.
 * @param {SpliceState} splice
 * @param {SpliceSummaryPayload|null} summary
 * @param {boolean} current
 * @returns {ThresholdCard}
 */
export function thresholdCard(splice, summary, current) {
  const fitted = sharePercent(splice.fitted_share);
  const inForceShare = summary?.kind === "splice" && summary.available !== false ? summary.in_force_share : undefined;
  const inForce = inForceShare === undefined ? null : sharePercent(inForceShare);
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
    updating: inForce !== null && !current,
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
  const arrow = card.inForce === null
    ? ""
    : ` <span class="threshold-arrow"${card.updating ? ' data-updating="true"' : ""}`
      + ` aria-label="${escapeHTML(`now ${card.inForce}, as edited`)}">→ ${escapeHTML(card.inForce)}</span>`;
  const note = card.shapeNote ? ` <span class="threshold-muted">${escapeHTML(card.shapeNote)}</span>` : "";
  return `<div class="threshold-card-head">`
    + `<span class="threshold-card-title" tabindex="0" data-help-control="splice_threshold">Threshold</span>`
    + `<span class="threshold-card-method">${escapeHTML(card.method)}</span></div>`
    + `<div class="threshold-card-value"><span class="threshold-box" role="textbox" aria-readonly="true"`
    + ` aria-label="Threshold">${escapeHTML(card.threshold)}</span>${unit}</div>`
    + `<div class="threshold-card-line"><span>Above</span><b>${escapeHTML(card.observed)}</b>`
    + `<span class="threshold-muted">of rows</span></div>`
    + `<div class="threshold-card-line" data-share="fitted"><span>${escapeHTML(card.fittedLabel)}</span>`
    + `<b>${escapeHTML(card.fitted)}</b>${arrow}</div>`
    + `<div class="threshold-card-line" data-share="shape"><span>Tail shape</span><b>${escapeHTML(card.shape)}</b>${note}`
    + ` <span class="threshold-muted">${escapeHTML(card.band)}</span></div>`;
}
