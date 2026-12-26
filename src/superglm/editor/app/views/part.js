// @ts-check
// Identify which part of a model a curve or history step belongs to, and format its chip and colour role.

import { escapeHTML } from "../format.js";

/** @typedef {import('../api/contracts.js').SplicePiece} SplicePiece */
/** @typedef {SplicePiece|"average"|"spread"} PartRole Value of `data-role` mapped to part colours in panels.css. */
/**
 * @typedef {{piece?:string|null, piece_label?:string|null, parameter_label?:string|null,
 *   parameter_role?:string|null}} PartFields Part and parameter fields carried by a term, interaction or history step.
 */

/** @param {unknown} role @returns {role is PartRole} */
export const isRole = (role) => ["body", "exceedance", "tail", "average", "spread"].includes(String(role));

/**
 * Return the colour role and display label (such as "Values above €10,000 · Scale" or "CV") for a term.
 * Splice terms take their part's role; distributional terms take their parameter's role; SuperGLM terms return null.
 * @param {PartFields} fields
 * @returns {{role:PartRole, name:string}|null}
 */
export function partOf({ piece, piece_label: label, parameter_label: parameter, parameter_role: parameterRole }) {
  const role = piece ?? parameterRole;
  const name = [label, parameter].filter(Boolean).join(" · ");
  return name && isRole(role) ? { role, name } : null;
}

/** Render a part chip as HTML markup, or an empty string when the term has no part. @param {PartFields} fields */
export function partChip(fields) {
  const part = partOf(fields);
  return part ? `<span class="parameter-chip" data-role="${part.role}">${escapeHTML(part.name)}</span> ` : "";
}

/**
 * Update the open chart's part chip and set the colour role on `column`, clearing both for a SuperGLM term.
 * @param {HTMLElement} column @param {HTMLElement} chip @param {PartFields} fields
 */
export function renderPart(column, chip, fields) {
  const part = partOf(fields);
  chip.hidden = part === null;
  chip.textContent = part?.name ?? "";
  if (part) column.dataset.role = part.role;
  else delete column.dataset.role;
}
