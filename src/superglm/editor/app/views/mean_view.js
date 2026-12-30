// @ts-check
/**
 * What the mean cards add around a plot drawn large: the header's own controls, and the lines
 * under the chart.
 *
 * Exceedance reliability's header holds its threshold, a number box with "at least" before it and
 * the suggested thresholds in its list; Enter or leaving the box points the graph at the number
 * typed. Edit against fit's holds its Mode (Mean, Quantile where the body has a quantile
 * mode, and By threshold where the model has a distribution function, or in its place one line
 * saying why not), the quantile level in Quantile mode, and "Split the gap by" (None, or a column
 * of the rows). The threshold and the split change the graph, so a window that may not change the graphs
 * draws them disabled, saying where to change them; the Mode and level only change what is drawn,
 * and work in every window. Nothing here asks Python for anything: the page turns each control
 * into a graph retarget or an Edit against fit view move.
 *
 * Under the chart, Mean reliability and Exceedance reliability give the score's parts; Edit
 * against fit gives the difference under each score, the reason a mode is left out, and the
 * split's table, and in By threshold the CRPS difference, the split's CRPS table and each
 * curve's area. Calibration by threshold gives its totals: MCB against its luck line, DSC, UNC
 * and the CRPS they make. Actual over expected names its groups outside their interval. None of
 * it is ever orange.
 */

import { COMPARE_LEVELS, hasMeanMode, hasQuantileMode } from "../state/compare_view.js";
import { thresholdText } from "../state/graph_choice.js";
import { aeOutsideGroups } from "../chart/check_plots.js";
import { DEFAULT_READING, calibrationAxis, countTailNote, thresholdAxis } from "../chart/threshold_plots.js";
import { escapeHTML, fmt, fmtEstimate, fmtSignificant } from "../format.js";

/** @typedef {import('../api/contracts.js').CheckPayload} CheckPayload */
/** @typedef {import('../api/contracts.js').CheckInput} CheckInput */
/** @typedef {import('../api/contracts.js').MeanStats} MeanStats */
/** @typedef {import('../api/contracts.js').ExceedanceStats} ExceedanceStats */
/** @typedef {import('../api/contracts.js').CompareStats} CompareStats */
/** @typedef {import('../api/contracts.js').GapSegment} GapSegment */
/** @typedef {import('../api/contracts.js').ThresholdCalibrationStats} ThresholdCalibrationStats */
/** @typedef {import('../api/contracts.js').ThresholdCompareStats} ThresholdCompareStats */
/** @typedef {import('../chart/check_plots.js').AEStats} AEStats */
/** @typedef {import('../state/compare_view.js').CompareView} CompareView */
/** @typedef {import('../chart/threshold_plots.js').ThresholdReading} ThresholdReading */
/**
 * The header's controls for the graph on screen: none; a threshold, as its canonical text, with
 * its suggestions; or Edit against fit's mode, level and split, with the rows' columns, and By
 * threshold offered (`threshold`) or, where the model cannot have it, the reason in its place;
 * or Calibration by threshold's reading. `editable` says whether this window may change the graph.
 * @typedef {{kind: 'none'}
 *   | {kind: 'reading', reading: ThresholdReading}
 *   | {kind: 'threshold', value: string, suggestions: readonly number[], editable: boolean}
 *   | {kind: 'compare', view: CompareView, mean: boolean, quantile: boolean, threshold: boolean, thresholdReason: string|null,
 *     split: string, columns: readonly CheckInput[], editable: boolean}} MeanControls
 */
/**
 * What a control asks for: a threshold as typed, a mode, a level, a split ("" for none), or a
 * reading.
 * @typedef {{type: 'threshold', text: string} | {type: 'mode', mode: 'mean'|'quantile'|'threshold'}
 *   | {type: 'level', level: number} | {type: 'split', column: string}
 *   | {type: 'reading', reading: ThresholdReading}} MeanControlEvent
 */

/** Calibration by threshold's readings, as its header's buttons name them. */
const READINGS = Object.freeze(/** @type {Array<[ThresholdReading, string]>} */ ([
  ["luck", "Against the luck line"], ["score", "Where the score is lost"],
]));

/** What a disabled control says, in a window that may not change the graphs. */
export const MAIN_WINDOW_ONLY = "Change it in the main window.";

/** The model as edited's body, where the payload has one. @param {CheckPayload|null} payload */
const answered = (payload) => (payload?.available && payload.models.edited.available ? payload.models.edited : null);

/**
 * The header controls of the graph `kind`, read with `args` its arguments.
 * @param {string} kind @param {readonly string[]} args
 * @param {{payload: CheckPayload|null, view: CompareView, suggestions: readonly number[],
 *   columns: readonly CheckInput[], editable: boolean, reading?: ThresholdReading}} context
 * @returns {MeanControls}
 */
export function meanControls(kind, args, { payload, view, suggestions, columns, editable, reading = DEFAULT_READING }) {
  if (kind === "check_exceedance") return { kind: "threshold", value: args[0] ?? "", suggestions, editable };
  if (kind === "check_threshold_calibration") return { kind: "reading", reading };
  if (kind !== "check_compare") return { kind: "none" };
  const body = /** @type {CompareStats|null} */ (/** @type {unknown} */ (answered(payload)));
  // Until the body is in, the mode it may lack is not offered, unless the view is in it: a body
  // that lands without it sends the view back to the mean (state/compare_view.js).
  const quantile = body === null ? view.state === "quantile" : hasQuantileMode(body);
  // By threshold likewise, and where the body says the model cannot have it, its reason instead.
  const mode = body?.threshold_mode;
  const threshold = mode ? mode.available : view.state === "threshold";
  const thresholdReason = mode && !mode.available ? mode.reason ?? null : null;
  return { kind: "compare", view, mean: hasMeanMode(body), quantile, threshold, thresholdReason, split: args[0] ?? "", columns, editable };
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
  if (model.kind === "reading") {
    const buttons = READINGS.map(([reading, label]) => `<button class="check-mode-button" type="button"`
      + ` data-reading="${reading}" aria-pressed="${model.reading === reading}">${label}</button>`).join("");
    return `<span class="check-mode" role="group" aria-label="Reading">${buttons}</span>`;
  }
  if (model.kind === "threshold") {
    return `<label class="check-input check-threshold"${lockNote(model.editable, "Threshold")}>Threshold at least `
      + `<input type="text" inputmode="decimal" data-threshold list="checkThresholdList" aria-label="Threshold"`
      + ` value="${escapeHTML(model.value)}"${lock(model.editable)}></label>`
      + '<datalist id="checkThresholdList"></datalist>';
  }
  if (model.kind !== "compare") return "";
  const modes = [...(model.mean ? [["mean", "Mean"]] : []), ...(model.quantile ? [["quantile", "Quantile"]] : []),
    ...(model.threshold ? [["threshold", "By threshold"]] : [])]
    .map(([mode, label]) => `<button class="check-mode-button" type="button" data-mode="${mode}"`
      + ` aria-pressed="${model.view.state === mode}">${label}</button>`).join("");
  const why = model.thresholdReason ? `<span class="check-mode-note">${escapeHTML(model.thresholdReason)}</span>` : "";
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
  return `<span class="check-mode" role="group" aria-label="Mode">${modes}</span>${why}${level}${split}`;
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
 * a Mode or Reading button on its click, a level and a split on their change. Escape in the box puts back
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
    const button = event.target instanceof Element ? event.target.closest("button[data-mode], button[data-reading]") : null;
    if (!(button instanceof HTMLElement) || !node.contains(button)) return;
    if (button.dataset.reading !== undefined) {
      const reading = button.dataset.reading === "score" ? "score" : "luck";
      send({ type: "reading", reading }, `button[data-reading="${reading}"]`);
      return;
    }
    const mode = button.dataset.mode === "quantile" || button.dataset.mode === "threshold" ? button.dataset.mode : "mean";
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
  const head = quantile ? "Original minus current" : "Original minus current, under each score for the Mean";
  const lines = [`<div class="check-score-line"><span class="check-score-head">${head}</span>${scores}</div>`];
  if (body.mean_reason) lines.push(`<p class="check-note">${escapeHTML(body.mean_reason)}</p>`);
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
    + `<th scope="col">${escapeHTML(by.column)}</th><th scope="col">Original minus current</th><th scope="col" aria-label="95% interval about zero"></th>`
    + `<th scope="col">t</th><th scope="col">Weight</th></tr></thead><tbody>${rows}</tbody></table>`;
}

/** @param {unknown} v a total, to three significant figures, or a dash */
const total = (v) => (finite(v) ? (v === 0 ? "0" : fmtSignificant(v, 3)) : "—");

/** Calibration by threshold's line where the model in force is an edit (it reads that model alone). */
export const READS_THE_EDIT = "Reads the current model. Edit against fit's By threshold mode compares it with the original.";

/**
 * Calibration by threshold's lines under the chart. The corner is the library's one split, read
 * by the cell rule: MCB, DSC and UNC, and the CRPS on the thresholds they add up to. Beside it,
 * the CRPS from the row scores, and the MCB the luck line reads (the thresholds' trapezoid, as the
 * redraws are read) against its luck with p, neither part of the identity. With an edit, that it
 * reads the edit alone; and for counts, the counts left out past the last drawn.
 * @param {ThresholdCalibrationStats} body @param {boolean} edited whether the model in force is an edit
 * @returns {string}
 */
export function calibrationNotesMarkup(body, edited) {
  const { scores } = body;
  const a = scores.totals.a ?? {};
  /** @type {Array<[string, string]>} */
  const items = [["MCB", total(a.mcb)], ["DSC", total(a.dsc)], ["UNC", total(a.unc)], ["CRPS on the thresholds", total(a.area)]];
  const redraws = finite(scores.n_redraws) ? `, from ${scores.n_redraws} redraws` : "";
  const p = finite(a.mcb_p) ? `, p ${fmt(a.mcb_p)}` : "";
  const luck = `Against the luck line: MCB on the thresholds ${total(a.mcb_on_thresholds)}, luck ${total(a.mcb_luck)}${p}${redraws}.`;
  const tail = countTailNote(calibrationAxis(scores, body), scores);
  return `<dl class="check-corner">${items.map(([name, value]) => `<div><dt>${escapeHTML(name)}</dt><dd>${escapeHTML(value)}</dd></div>`).join("")}</dl>`
    + `<p class="check-note">CRPS on the thresholds = MCB − DSC + UNC. From the row scores, CRPS ${escapeHTML(body.unit_label)} is ${total(a.crps)}.</p>`
    + `<p class="check-note">${escapeHTML(luck)}</p>`
    + (edited ? `<p class="check-note">${READS_THE_EDIT}</p>` : "")
    + (tail ? `<p class="check-note">${escapeHTML(tail)}</p>` : "");
}

/**
 * Edit against fit's lines under the By threshold chart: the CRPS difference these rows show,
 * which side they prefer by how much ± its SE, and t, all from the row scores; each model's CRPS
 * from the row scores, which the drawn curves only approximate; the split's CRPS table; and for
 * counts, the counts left out past the last drawn.
 * @param {ThresholdCompareStats} body @returns {string}
 */
export function thresholdNotesMarkup(body) {
  const { overall, scores } = body;
  const d = overall.mean_diff;
  const text = finite(d) ? fmtEstimate(Math.abs(d), finite(overall.se) ? overall.se : NaN) : null;
  // The difference is the edit's CRPS minus the fit's: above zero the fit scores better.
  const prefer = !text ? "—" : d === 0 ? "these data score the current model and the original alike"
    : `these data prefer the ${/** @type {number} */ (d) > 0 ? "original" : "current model"} by ${text.value}${text.se ? ` ± ${text.se}` : ""}`;
  const t = finite(overall.t) ? ` · t ${Math.abs(overall.t).toFixed(1)}` : "";
  const [a, b] = [scores.totals.a ?? {}, scores.totals.b ?? {}];
  const tail = countTailNote(thresholdAxis(scores, body, [[scores.brier_a, scores.brier_b], [scores.difference]]), scores);
  return `<div class="check-score-line"><span class="check-score-head">CRPS per row, from the row scores</span>`
    + `<span class="check-score">${escapeHTML(prefer + t)}</span></div>`
    + `<p class="check-note">CRPS from the row scores: current ${escapeHTML(total(a.crps))}, original ${escapeHTML(total(b.crps))}. `
    + "The curves read only the thresholds, so their areas approximate these and need not order the two the same way.</p>"
    + (body.by ? splitTableMarkup(body.by) : "")
    + (tail ? `<p class="check-note">${escapeHTML(tail)}</p>` : "");
}

// More groups outside their interval than this are folded under their count.
const OUTSIDE_SHOWN = 6;

/**
 * Actual over expected's line under the chart: the groups outside their interval, each its input,
 * its name and its ratio, folded where they are many; empty where there are none.
 * @param {AEStats} stats @returns {string}
 */
export function outsideNotesMarkup(stats) {
  const groups = aeOutsideGroups(stats);
  if (groups.length === 0) return "";
  const head = groups.length === 1 ? "1 group outside its interval" : `${groups.length.toLocaleString("en")} groups outside their interval`;
  const items = groups.map(({ input, group, ratio }) => `<div><dt>${escapeHTML(`${input} · ${group}`)}</dt><dd>${escapeHTML(fmt(ratio))}</dd></div>`);
  const list = `<dl class="check-corner check-outside-list">${items.join("")}</dl>`;
  return groups.length > OUTSIDE_SHOWN ? `<details class="check-fold"><summary>${head}</summary>${list}</details>`
    : `<p class="check-note">${head}</p>${list}`;
}

/**
 * The lines under a plot drawn large, for the mean cards, the threshold views and actual over
 * expected, then the body's own sentences; empty for the other checks, or before the body is in.
 * @param {string} kind @param {CheckPayload|null} payload @param {CompareView} view @returns {string}
 */
export function checkNotesMarkup(kind, payload, view) {
  const body = answered(payload);
  if (body && kind === "check_ae") return outsideNotesMarkup(/** @type {AEStats} */ (/** @type {unknown} */ (body)));
  const kinds = ["check_mean", "check_exceedance", "check_compare", "check_threshold_calibration", "check_compare_threshold"];
  if (!body || !kinds.includes(kind)) return "";
  // The body's own sentences, which the editor writes, follow what the view draws.
  const notes = (Array.isArray(body.notes) ? body.notes : []).filter((note) => typeof note === "string" && note)
    .map((note) => `<p class="check-note">${escapeHTML(note)}</p>`).join("");
  const stats = /** @type {unknown} */ (body);
  if (kind === "check_compare") return compareNotesMarkup(/** @type {CompareStats} */ (stats), view) + notes;
  if (kind === "check_compare_threshold") return thresholdNotesMarkup(/** @type {ThresholdCompareStats} */ (stats)) + notes;
  if (kind === "check_threshold_calibration") {
    return calibrationNotesMarkup(/** @type {ThresholdCalibrationStats} */ (stats), Boolean(payload?.compares_edit)) + notes;
  }
  const mean = /** @type {MeanStats|ExceedanceStats} */ (stats);
  const count = kind === "check_mean" && /** @type {MeanStats} */ (mean).response?.kind === "count";
  const items = cornerItems(mean, count).map(([name, value]) => `<div><dt>${escapeHTML(name)}</dt><dd>${escapeHTML(value)}</dd></div>`);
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
