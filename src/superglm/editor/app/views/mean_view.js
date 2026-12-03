// @ts-check
/**
 * What the mean cards add around a plot drawn large: the header's own controls, and the lines
 * under the chart.
 *
 * Exceedance reliability's header holds its threshold, a number box with "at least" before it and
 * the suggested thresholds in its list; Enter or leaving the box points the graph at the number
 * typed. Edit against fit's holds its Mode (Mean, and Quantile where the body has a quantile
 * mode), the quantile level in Quantile mode, and "Split the gap by" (None, or a column of the
 * rows). The threshold and the split change the graph, so a window that may not change the graphs
 * draws them disabled, saying where to change them; the Mode and level only change what is drawn,
 * and work in every window. Nothing here asks Python for anything: the page turns each control
 * into a graph retarget or an Edit against fit view move.
 *
 * Under the chart, Mean reliability and Exceedance reliability give the score's parts; Edit
 * against fit gives the difference under each score, the reason a mode is left out, and the
 * split's table. None of it is ever orange.
 */

import { COMPARE_LEVELS, hasQuantileMode } from "../state/compare_view.js";
import { thresholdText } from "../state/graph_choice.js";
import { escapeHTML, fmt, fmtEstimate } from "../format.js";

/** @typedef {import('../api/contracts.js').CheckPayload} CheckPayload */
/** @typedef {import('../api/contracts.js').CheckInput} CheckInput */
/** @typedef {import('../api/contracts.js').MeanStats} MeanStats */
/** @typedef {import('../api/contracts.js').ExceedanceStats} ExceedanceStats */
/** @typedef {import('../api/contracts.js').CompareStats} CompareStats */
/** @typedef {import('../api/contracts.js').GapSegment} GapSegment */
/** @typedef {import('../state/compare_view.js').CompareView} CompareView */
/**
 * The header's controls for the graph on screen: none; a threshold, as its canonical text, with
 * its suggestions; or Edit against fit's mode, level and split, with the rows' columns. `editable`
 * says whether this window may change the graph.
 * @typedef {{kind: 'none'}
 *   | {kind: 'threshold', value: string, suggestions: readonly number[], editable: boolean}
 *   | {kind: 'compare', view: CompareView, quantile: boolean, split: string, columns: readonly CheckInput[],
 *     editable: boolean}} MeanControls
 */
/**
 * What a control asks for: a threshold as typed, a mode, a level, or a split ("" for none).
 * @typedef {{type: 'threshold', text: string} | {type: 'mode', mode: 'mean'|'quantile'}
 *   | {type: 'level', level: number} | {type: 'split', column: string}} MeanControlEvent
 */

/** What a disabled control says, in a window that may not change the graphs. */
export const MAIN_WINDOW_ONLY = "Change it in the main window.";

/** The model as edited's body, where the payload has one. @param {CheckPayload|null} payload */
const answered = (payload) => (payload?.available && payload.models.edited.available ? payload.models.edited : null);

/**
 * The header controls of the graph `kind`, read with `args` its arguments.
 * @param {string} kind @param {readonly string[]} args
 * @param {{payload: CheckPayload|null, view: CompareView, suggestions: readonly number[],
 *   columns: readonly CheckInput[], editable: boolean}} context
 * @returns {MeanControls}
 */
export function meanControls(kind, args, { payload, view, suggestions, columns, editable }) {
  if (kind === "check_exceedance") return { kind: "threshold", value: args[0] ?? "", suggestions, editable };
  if (kind !== "check_compare") return { kind: "none" };
  const body = /** @type {CompareStats|null} */ (/** @type {unknown} */ (answered(payload)));
  // Until the body is in, the mode it may lack is not offered, unless the view is in it: a body
  // that lands without it sends the view back to the mean (state/compare_view.js).
  const quantile = body === null ? view.state === "quantile" : hasQuantileMode(body);
  return { kind: "compare", view, quantile, split: args[0] ?? "", columns, editable };
}

/** @param {boolean} editable the attributes of a control a window may not change */
const lock = (editable) => (editable ? "" : " disabled");
/** @param {boolean} editable @param {string} title the popover of a control's label where it is locked */
const lockNote = (editable, title) => (editable ? ""
  : ` tabindex="0" data-popover-title="${escapeHTML(title)}" data-popover-body="${MAIN_WINDOW_ONLY}"`);

/** @param {number} level a quantile level as its control writes it */
const levelText = (level) => `${Math.round(level * 100)}%`;

/**
 * The suggested thresholds, as the options of the threshold box's list.
 * @param {readonly number[]} suggestions @returns {string}
 */
export const thresholdOptionsMarkup = (suggestions) => suggestions.filter(Number.isFinite)
  .map((value) => `<option value="${escapeHTML(String(value))}">${escapeHTML(thresholdText(value))}</option>`).join("");

/**
 * The header controls' markup. The threshold box's list is written apart from the box
 * (`renderMeanControls`), so suggestions that land never rewrite a box being typed in.
 * @param {MeanControls} model @returns {string}
 */
export function meanControlsMarkup(model) {
  if (model.kind === "threshold") {
    return `<label class="check-input check-threshold"${lockNote(model.editable, "Threshold")}>Threshold at least `
      + `<input type="text" inputmode="decimal" data-threshold list="checkThresholdList" aria-label="Threshold"`
      + ` value="${escapeHTML(model.value)}"${lock(model.editable)}></label>`
      + '<datalist id="checkThresholdList"></datalist>';
  }
  if (model.kind !== "compare") return "";
  const modes = [["mean", "Mean"], ...(model.quantile ? [["quantile", "Quantile"]] : [])]
    .map(([mode, label]) => `<button class="check-mode-button" type="button" data-mode="${mode}"`
      + ` aria-pressed="${model.view.state === mode}">${label}</button>`).join("");
  const level = model.quantile && model.view.state === "quantile"
    ? `<label class="check-input">Quantile <select data-level aria-label="Quantile">`
      + COMPARE_LEVELS.map((value) => `<option value="${value}">${levelText(value)}</option>`).join("") + "</select></label>"
    : "";
  const names = model.columns.map((column) => column.name);
  // A split the rows no longer have stays listed, so the select can show the graph's own.
  const listed = [...names, ...(model.split && !names.includes(model.split) ? [model.split] : [])];
  const split = `<label class="check-input"${lockNote(model.editable, "Split the gap by")}>Split the gap by `
    + `<select data-split aria-label="Split the gap by"${lock(model.editable)}><option value="">None</option>`
    + listed.map((name) => `<option value="${escapeHTML(name)}">${escapeHTML(name)}</option>`).join("") + "</select></label>";
  return `<span class="check-mode" role="group" aria-label="Mode">${modes}</span>${level}${split}`;
}

// The markup each node was last written with, so a redraw of the same controls keeps the box
// being typed in, its focus and its caret.
/** @type {WeakMap<Element, string>} */
const WRITTEN = new WeakMap();
// The header nodes being written: the browser fires the change of a focused box it removes, and
// that change is the writer's, not the analyst's.
/** @type {WeakSet<Element>} */
const WRITING = new WeakSet();

/**
 * Write `markup` into `node` where it differs from what the node was last written with.
 * @param {Element} node @param {string} markup
 */
function writeOnce(node, markup) {
  if (WRITTEN.get(node) === markup) return;
  WRITING.add(node);
  try {
    node.innerHTML = markup;
  } finally {
    WRITING.delete(node);
  }
  WRITTEN.set(node, markup);
}

/**
 * The one writer of the header controls' node: hidden with none, else its markup, written only
 * when it changes, then the threshold box's list on its own, and the selects set to the graph's
 * own.
 * @param {HTMLElement} node @param {MeanControls} model
 */
export function renderMeanControls(node, model) {
  if (node.hidden !== (model.kind === "none")) node.hidden = model.kind === "none";
  writeOnce(node, meanControlsMarkup(model));
  if (model.kind === "threshold") {
    const list = node.querySelector("datalist");
    if (list) writeOnce(list, thresholdOptionsMarkup(model.suggestions));
    return;
  }
  if (model.kind !== "compare") return;
  const level = node.querySelector("select[data-level]");
  if (level instanceof HTMLSelectElement && level.value !== String(model.view.level)) level.value = String(model.view.level);
  const split = node.querySelector("select[data-split]");
  if (split instanceof HTMLSelectElement && split.value !== model.split) split.value = model.split;
}

/**
 * Put the graph's own threshold back in the header's box: its markup's value, which the one
 * writer rewrites whenever the graph's threshold changes.
 * @param {HTMLElement} node
 */
export function restoreMeanControls(node) {
  const box = node.querySelector("input[data-threshold]");
  if (box instanceof HTMLInputElement) box.value = box.defaultValue;
}

/**
 * Wire the header controls once: a threshold typed is asked for on Enter or when the box is left,
 * a Mode button on its click, a level and a split on their change. Escape in the box puts back
 * the graph's own threshold. A control the answer redraws keeps focus, in its replacement; a box
 * left for elsewhere is not given it back.
 * @param {HTMLElement} node @param {(event: MeanControlEvent) => unknown} onEvent
 */
export function bindMeanControls(node, onEvent) {
  /** @param {MeanControlEvent} event @param {string} control the selector of the control that sent it */
  const send = (event, control) => {
    onEvent(event);
    const active = node.ownerDocument.activeElement;
    if (active && node.contains(active)) return;
    const replacement = node.querySelector(control);
    if (replacement instanceof HTMLElement) replacement.focus();
  };
  node.addEventListener("change", (event) => {
    const target = event.target;
    if (WRITING.has(node)) return;
    if (target instanceof HTMLInputElement && target.dataset.threshold !== undefined) onEvent({ type: "threshold", text: target.value });
    else if (target instanceof HTMLSelectElement && target.dataset.level !== undefined) send({ type: "level", level: Number(target.value) }, "select[data-level]");
    else if (target instanceof HTMLSelectElement && target.dataset.split !== undefined) send({ type: "split", column: target.value }, "select[data-split]");
  });
  node.addEventListener("keydown", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLInputElement) || target.dataset.threshold === undefined) return;
    if (event.key === "Enter") {
      event.preventDefault();
      send({ type: "threshold", text: target.value }, "input[data-threshold]");
    } else if (event.key === "Escape") {
      target.value = target.defaultValue;
    }
  });
  node.addEventListener("click", (event) => {
    const button = event.target instanceof Element ? event.target.closest("button[data-mode]") : null;
    if (!(button instanceof HTMLElement) || !node.contains(button)) return;
    const mode = button.dataset.mode === "quantile" ? "quantile" : "mean";
    send({ type: "mode", mode }, `button[data-mode="${mode}"]`);
  });
}

/** @param {unknown} v @returns {v is number} */
const finite = (v) => typeof v === "number" && Number.isFinite(v);
/** @param {unknown} v a number to the decimals `fmt` gives, or a dash */
const num = (v) => (finite(v) ? fmt(v) : "—");

/**
 * The score's parts under a staircase: the score and its unit, MCB with its luck line and p, DSC,
 * UNC and R*, and for counts the Pearson dispersion.
 * @param {MeanStats|ExceedanceStats} body @param {boolean} count @returns {Array<[string, string]>}
 */
export function cornerItems(body, count) {
  const rel = body.reliability;
  /** @type {Array<[string, string]>} */
  const items = [
    [`${body.score_label} ${body.unit_label}`, num(rel.mean_score)],
    ["MCB", num(rel.mcb)], ["Luck line", num(rel.mcb_luck)], ["p", num(rel.mcb_p)],
    ["DSC", num(rel.dsc)], ["UNC", num(rel.unc)], ["R*", finite(rel.r_star) ? `${(100 * rel.r_star).toFixed(2)}%` : "—"],
  ];
  if (count) items.push(["Pearson dispersion", finite(rel.pearson_dispersion) ? rel.pearson_dispersion.toFixed(2) : "—"]);
  return items;
}

/** What a score of the sweep says in place of the library's note. */
const SCORE_NOTES = Object.freeze({
  heavy: "Heavy tail: its differences may have no finite variance, so the SE and t may understate the uncertainty.",
  undefined: "Not defined on these rows.",
});

/**
 * One difference as the score line and the table write it: fit minus edit, so above zero these
 * rows prefer the edit, ± its SE, and t.
 * @param {number|null} editMinusFit @param {number|null} se @param {number|null} t
 */
function gapText(editMinusFit, se, t) {
  if (!finite(editMinusFit)) return "—";
  const text = fmtEstimate(-editMinusFit, finite(se) ? se : NaN, { signed: true });
  return `${text.value}${text.se ? ` ± ${text.se}` : ""}${finite(t) ? ` · t ${(-t).toFixed(1)}` : ""}`;
}

/** The interval glyph's px: its width and height, and the share of it the widest interval takes. */
const GLYPH = Object.freeze({ width: 64, height: 10, reach: 0.45 });

/**
 * A segment's interval about zero, as a small svg: the zero tick in the middle, the 95% interval
 * of fit minus edit, and its point; `scale` is the largest reach of any segment's interval.
 * @param {GapSegment} segment @param {number} scale @returns {string}
 */
function intervalGlyph(segment, scale) {
  const { width, height, reach } = GLYPH;
  const mid = width / 2;
  const at = (/** @type {number} */ v) => Math.round((mid + (v / scale) * width * reach) * 10) / 10;
  const zero = `<path class="check-reference" d="M ${mid} 0 V ${height}"></path>`;
  if (!finite(segment.mean_diff) || !finite(segment.se) || !(scale > 0)) {
    return `<svg class="check-glyph" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" aria-hidden="true">${zero}</svg>`;
  }
  const d = -segment.mean_diff;
  const half = 1.959963984540054 * segment.se;
  return `<svg class="check-glyph" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" aria-hidden="true">${zero}`
    + `<path class="check-line" d="M ${at(d - half)} ${height / 2} H ${at(d + half)}"></path>`
    + `<circle class="check-edited" cx="${at(d)}" cy="${height / 2}" r="2.5"></circle></svg>`;
}

/**
 * Edit against fit's lines under the chart: the difference under each score of the sweep for the
 * Mean (each heavy-tailed or undefined score greyed, saying why), or the quantile score's at the
 * level drawn; the reason a mode is left out; and the split's table under the score the chart
 * draws: the family's for the Mean, the level's quantile score in Quantile mode.
 * @param {CompareStats} body @param {CompareView} view @returns {string}
 */
export function compareNotesMarkup(body, view) {
  const quantile = view.state === "quantile" && body.quantile ? body.quantile.curves[String(view.level)] : null;
  let scores = "";
  if (quantile) {
    const total = quantile.total;
    scores = `<span class="check-score">Quantile score at ${levelText(view.level)} ${escapeHTML(total ? gapText(total.mean_diff, total.se, total.t) : "—")}</span>`;
  } else {
    scores = (body.power_sweep ?? []).map((entry) => {
      const note = !entry.defined ? SCORE_NOTES.undefined : entry.heavy_tail ? SCORE_NOTES.heavy : "";
      const attrs = note ? ` data-muted="true" tabindex="0" data-popover-title="${escapeHTML(entry.score)}" data-popover-body="${note}"` : "";
      return `<span class="check-score"${attrs}>${escapeHTML(entry.score)} ${escapeHTML(gapText(entry.mean_diff, entry.se, entry.t))}</span>`;
    }).join("");
  }
  const head = quantile ? "Fit minus edit" : "Fit minus edit, under each score for the Mean";
  const lines = [`<div class="check-score-line"><span class="check-score-head">${head}</span>${scores}</div>`];
  if (!body.quantile && body.quantile_reason) lines.push(`<p class="check-note">${escapeHTML(body.quantile_reason)}</p>`);
  if (body.by) lines.push(splitTableMarkup(quantile ? { ...body.by, segments: quantile.segments ?? [] } : body.by));
  return lines.join("");
}

/**
 * "Split the gap by"'s table: a row per group with fit minus edit ± SE beside its interval about
 * zero, t and weight.
 * @param {NonNullable<CompareStats['by']>} by @returns {string}
 */
export function splitTableMarkup(by) {
  const scale = Math.max(0, ...by.segments.map((s) => (finite(s.mean_diff) && finite(s.se) ? Math.abs(s.mean_diff) + 1.959963984540054 * s.se : 0)));
  const rows = by.segments.map((s) => {
    const text = finite(s.mean_diff) ? fmtEstimate(-s.mean_diff, finite(s.se) ? s.se : NaN, { signed: true }) : null;
    return `<tr><th scope="row">${escapeHTML(s.label)}</th>`
      + `<td>${text ? `${escapeHTML(text.value)}${text.se ? ` ± ${escapeHTML(text.se)}` : ""}` : "—"}</td>`
      + `<td>${intervalGlyph(s, scale)}</td><td>${finite(s.t) ? (-s.t).toFixed(1) : "—"}</td>`
      + `<td>${finite(s.weight) ? escapeHTML(fmt(s.weight)) : "—"}</td></tr>`;
  }).join("");
  return `<table class="check-split-table" aria-label="Split the gap by ${escapeHTML(by.column)}"><thead><tr>`
    + `<th scope="col">${escapeHTML(by.column)}</th><th scope="col">Fit minus edit</th><th scope="col" aria-label="95% interval about zero"></th>`
    + `<th scope="col">t</th><th scope="col">Weight</th></tr></thead><tbody>${rows}</tbody></table>`;
}

/**
 * The lines under a plot drawn large, for the mean cards, then the body's own sentences; empty
 * for the other checks, or before the body is in.
 * @param {string} kind @param {CheckPayload|null} payload @param {CompareView} view @returns {string}
 */
export function checkNotesMarkup(kind, payload, view) {
  const body = answered(payload);
  if (!body || !["check_mean", "check_exceedance", "check_compare"].includes(kind)) return "";
  // The body's own sentences, which the editor writes, follow what the view draws.
  const notes = (Array.isArray(body.notes) ? body.notes : []).filter((note) => typeof note === "string" && note)
    .map((note) => `<p class="check-note">${escapeHTML(note)}</p>`).join("");
  if (kind === "check_compare") return compareNotesMarkup(/** @type {CompareStats} */ (/** @type {unknown} */ (body)), view) + notes;
  const stats = /** @type {MeanStats|ExceedanceStats} */ (/** @type {unknown} */ (body));
  const count = kind === "check_mean" && /** @type {MeanStats} */ (stats).response?.kind === "count";
  const items = cornerItems(stats, count).map(([name, value]) => `<div><dt>${escapeHTML(name)}</dt><dd>${escapeHTML(value)}</dd></div>`);
  return `<dl class="check-corner">${items.join("")}</dl>${notes}`;
}

/**
 * The one writer of the notes under the chart: hidden when empty, written only when it changes.
 * @param {HTMLElement} node @param {string} markup
 */
export function renderCheckNotes(node, markup) {
  if (node.hidden !== (markup === "")) node.hidden = markup === "";
  if (WRITTEN.get(node) === markup) return;
  node.innerHTML = markup;
  WRITTEN.set(node, markup);
}
