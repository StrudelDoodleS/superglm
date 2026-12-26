// @ts-check
// NEON: which part of the model a curve or a step belongs to, as every panel names and colours it:
// a splice's part, with the parameter inside it, or a distributional model's parameter.

import { escapeHTML } from "../format.js";

/** @typedef {import('../api/contracts.js').SplicePiece} SplicePiece */
/** @typedef {SplicePiece|"average"|"spread"} PartRole NEON: the `data-role` a stylesheet colours by (panels.css) */
/**
 * @typedef {{piece?:string|null, piece_label?:string|null, parameter_label?:string|null,
 *   parameter_role?:string|null}} PartFields NEON: a term's or an interaction's own fields
 */

/** @param {unknown} role @returns {role is PartRole} */
export const isRole = (role) => ["body", "exceedance", "tail", "average", "spread"].includes(String(role));

/**
 * NEON: the part's colour role and its name, "Values above €10,000 · Scale" or "CV". The role is a
 * splice's part, else the parameter's. Null for a SuperGLM's term, which has no part.
 * @param {PartFields} fields
 * @returns {{role:PartRole, name:string}|null}
 */
export function partOf({ piece, piece_label: label, parameter_label: parameter, parameter_role: parameterRole }) {
  const role = piece ?? parameterRole;
  const name = [label, parameter].filter(Boolean).join(" · ");
  return name && isRole(role) ? { role, name } : null;
}

/** NEON: the part as a chip in markup, "" where there is none. @param {PartFields} fields */
export function partChip(fields) {
  const part = partOf(fields);
  return part ? `<span class="parameter-chip" data-role="${part.role}">${escapeHTML(part.name)}</span> ` : "";
}

/**
 * NEON: put the open chart's part on the page: the chip before its name, and on `column`, which
 * holds the chip and the chart, the role that colours both. Neither for a SuperGLM's.
 * @param {HTMLElement} column @param {HTMLElement} chip @param {PartFields} fields
 */
export function renderPart(column, chip, fields) {
  const part = partOf(fields);
  chip.hidden = part === null;
  chip.textContent = part?.name ?? "";
  if (part) column.dataset.role = part.role;
  else delete column.dataset.role;
}
