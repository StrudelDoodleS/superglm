// @ts-check
/** Explain-tab summary table: one row per compared row, and a comparison row when there are two. */

import { fmtSignificant } from "../format.js";

/** @typedef {import('../api/contracts.js').RiskId} RiskId */
/**
 * @typedef {object} RiskTable
 * @property {string | null} unit  the amounts' unit, shown once
 * @property {Array<{label: string, title: string}>} columns  the figures read from each law
 * @property {Array<{swatch: RiskId | 'original' | null, label: string, cells: string[]}>} rows  one
 *   per compared row, plus a comparison row when there are two
 */

/** @param {number} second @param {number} first */
function ratioText(second, first) {
  const ratio = second / first;
  if (!(Number.isFinite(ratio) && first > 0)) return "";
  return ratio > 0 && ratio < 0.001 ? "×<0.001" : `×${fmtSignificant(ratio, 3)}`;
}

const RATIO = { mark: "÷", text: ratioText };

/**
 * Build the summary table; a single edited row also lists the original, and two rows add a comparison.
 * @template T
 * @param {Array<{id: RiskId, inForce: T, original: T | null}>} risks
 * @param {Array<{label: string, title: string, read: (value: T) => number, show: (value: number, side: T) => string}>} columns
 * @param {string | null} unit
 * @param {{mark: string, text: (second: number, first: number) => string}} [between]
 * @returns {RiskTable}
 */
export function tableOf(risks, columns, unit, between = RATIO) {
  const [only] = risks;
  /** @type {Array<{swatch: RiskId | 'original', label: string, value: T}>} */
  const sides = risks.length === 1 && only.original
    ? [
      { swatch: "original", label: `${only.id.toUpperCase()}, original`, value: only.original },
      { swatch: only.id, label: only.id.toUpperCase(), value: only.inForce },
    ]
    : risks.map((risk) => ({ swatch: risk.id, label: risk.id.toUpperCase(), value: risk.inForce }));
  const values = sides.map((side) => columns.map((column) => column.read(side.value)));
  /** @type {RiskTable["rows"]} */
  const rows = sides.map((side, i) => ({
    swatch: side.swatch, label: side.label, cells: values[i].map((value, c) => columns[c].show(value, side.value)),
  }));
  if (sides.length === 2) {
    rows.push({
      swatch: null,
      label: sides[0].swatch === "original" ? `Current ${between.mark} original` : `${sides[1].label} ${between.mark} ${sides[0].label}`,
      cells: columns.map((_, c) => between.text(values[1][c], values[0][c])),
    });
  }
  return { unit, columns: columns.map(({ label, title }) => ({ label, title })), rows };
}
