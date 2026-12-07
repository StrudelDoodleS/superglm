// @ts-check
/**
 * The choice of graphs below the overview's cards, and an added graph's inputs in its large
 * view's header. The choice is drawn from `view.picker` and the catalogue by one renderer, and
 * nothing in it moves but by a click or a key: the page turns each into a `PickerEvent`, which
 * `state/graph_choice.js` moves. Opening and closing it asks Python for nothing.
 */

import { GRAPH_ARGUMENTS, graphKey, isAddedCheck } from "../api/contracts.js";
import { escapeHTML } from "../format.js";
import {
  GRAPH_CATALOGUE, GRAPH_GROUPS, graphKind, graphLabel, hiddenDefaults, holdsSingle, pickerAdditions, picksSeveral,
  thresholdText,
} from "../state/graph_choice.js";

/** @typedef {import('../api/contracts.js').GraphKind} GraphKind */
/** @typedef {import('../api/contracts.js').GraphKey} GraphKey */
/** @typedef {import('../api/contracts.js').CheckInput} CheckInput */
/** @typedef {import('../state/graph_choice.js').GraphChoice} GraphChoice */
/** @typedef {import('../state/graph_choice.js').Picker} Picker */
/** @typedef {import('../state/graph_choice.js').PickerEvent} PickerEvent */
/**
 * A graph's row in the choice: shown already (a default), added already (a graph added once per
 * choice), to add, or not addable with the reason.
 * @typedef {{kind: GraphKind, label: string, line: string, status: 'shown'|'added'|'add'|'unavailable',
 *   reason: string, selected: boolean}} PickerRow
 */
/**
 * What the choice draws: whether it is open, its rows under their groups, the picked graph's
 * slots column (null in the list): a list of the model's inputs per slot, or for a threshold
 * (`slot` "threshold") a number box with the thresholds suggested, whether its one list picks
 * several inputs (`picksSeveral`), and how many graphs Add adds; and whether Restore is offered.
 * @typedef {{open: boolean, groups: {name: string, rows: PickerRow[]}[],
 *   inputs: {kind: GraphKind, slot: 'columns'|'threshold', axes: readonly string[], picked: readonly string[],
 *     several: boolean, options: readonly CheckInput[], suggestions: readonly number[], preview: string,
 *     count: number, addable: boolean, reason: string}|null, restore: boolean}} PickerModel
 */

const NEEDS = Object.freeze({ 1: "Needs an input", 2: "Needs two inputs" });

/**
 * The choice as drawn, from the panel's state, the choice, the graphs the model offers, its
 * inputs, and the thresholds Mean reliability's answer suggests (none until it has loaded).
 * @param {Picker} picker
 * @param {{choice: GraphChoice, offered: readonly GraphKind[], inputs: readonly CheckInput[],
 *   suggestions?: readonly number[]}} context
 * @returns {PickerModel}
 */
export function pickerModel(picker, { choice, offered, inputs, suggestions = [] }) {
  const groups = GRAPH_GROUPS.map((group) => ({
    name: group.name,
    rows: GRAPH_CATALOGUE.filter((entry) => entry.group === group.key && offered.includes(entry.kind)).map((entry) => {
      /** @type {PickerRow['status']} */
      let status = "add";
      let reason = "";
      const reads = isAddedCheck(entry.kind) ? GRAPH_ARGUMENTS[entry.kind].kind : null;
      if (reads === null && !choice.hidden.includes(/** @type {any} */ (entry.kind))) status = "shown";
      else if (holdsSingle(choice, entry.kind)) status = "added";
      else if (reads === "columns" && entry.arity > inputs.length) [status, reason] = ["unavailable", NEEDS[/** @type {1|2} */ (entry.arity)]];
      return { kind: entry.kind, label: entry.label, line: entry.line, status, reason, selected: picker.kind === entry.kind };
    }),
  })).filter((group) => group.rows.length > 0);
  let column = null;
  if (picker.state === "inputs" && picker.kind !== null) {
    const { axes } = graphKind(picker.kind);
    /** @type {'columns'|'threshold'} */
    const slot = isAddedCheck(picker.kind) && GRAPH_ARGUMENTS[picker.kind].kind === "threshold" ? "threshold" : "columns";
    const among = inputs.map((input) => input.name);
    const adds = pickerAdditions(picker, { type: "add", among });
    // The graphs Add adds: those picked that the choice does not hold already.
    const held = new Set(choice.added.map((graph) => graphKey(graph.kind, graph.inputs)));
    const fresh = adds.filter((graph) => !held.has(graphKey(graph.kind, graph.inputs)));
    const gone = picker.picked.find((name) => name !== "" && !among.includes(name));
    const reason = adds.length > 0 && fresh.length === 0 ? "Already added" : adds.length > 0 ? ""
      : slot === "threshold" ? (picker.picked[0] === "" ? "Type a threshold, or pick one" : "The threshold must be a number")
        : gone !== undefined ? `${gone} is no longer in the model. Pick another input.`
          : axes.length === 2 ? "Pick two different inputs" : "Pick an input";
    // The preview names what Add adds, or, where every pick is added already, what was picked.
    const named = fresh.length > 0 ? fresh : adds;
    const preview = named.length > 1 ? `${graphKind(picker.kind).label} · ${named.map((graph) => graph.inputs[0]).join(", ")}`
      : named.length === 1 ? graphLabel(named[0].kind, named[0].inputs) : "";
    column = {
      kind: picker.kind, slot, axes, picked: picker.picked, several: picksSeveral(picker.kind), options: inputs,
      suggestions: slot === "threshold" ? suggestions.filter(Number.isFinite).slice(0, 3) : [],
      preview, count: fresh.length, addable: fresh.length > 0, reason,
    };
  }
  return { open: picker.state !== "closed", groups, inputs: column, restore: hiddenDefaults(choice, offered).length > 0 };
}

/** Each graph's sketch in a 56 by 34 box, in the plots' own roles. */
const SKETCHES = Object.freeze({
  check_qq: '<path class="check-reference" d="M4 30L52 4"></path><path class="check-edited" d="M8 28m-1.5 0a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0M20 22m-1.5 0a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0M32 15m-1.5 0a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0M44 9m-1.5 0a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0"></path>',
  check_pit: '<path class="check-edited" d="M5 30V14h8v16ZM15 30V12h8v18ZM25 30V15h8v15ZM35 30V13h8v17ZM45 30V14h7v16Z"></path>',
  check_ae: '<path class="check-reference" d="M3 17H53"></path><path class="check-interval" d="M8 13V23M18 10V20M28 14V22M38 11V21M48 15V23"></path>',
  check_calibration: '<path class="check-band" d="M4 30L52 4L52 9L9 30Z"></path><path class="check-reference" d="M4 30L52 4"></path>',
  check_residuals: '<path class="check-band" d="M3 7H53V15H3ZM3 21H53V29H3Z"></path><path class="check-reference" d="M3 11H53M3 25H53"></path>',
  check_residual_map: '<path class="check-map-n2" d="M14 2h7v7h-7zM21 9h7v7h-7z"></path><path class="check-map-zero" d="M21 2h7v7h-7zM28 2h7v7h-7zM14 9h7v7h-7zM28 9h7v7h-7zM14 16h7v7h-7zM21 16h7v7h-7z"></path><path class="check-map-p3" d="M35 16h7v7h-7zM35 23h7v7h-7zM28 23h7v7h-7z"></path><path class="check-map-p1" d="M35 2h7v7h-7zM35 9h7v7h-7zM28 16h7v7h-7zM14 23h7v7h-7zM21 23h7v7h-7z"></path>',
  check_worm: '<path class="check-band" d="M3 13C9 15 19 15 25 13V21C19 19 9 19 3 21ZM31 13C37 15 47 15 53 13V21C47 19 37 19 31 21Z"></path><path class="check-reference" d="M3 17H25M31 17H53"></path>',
  check_mean: '<path class="check-band" d="M4 30V24H16V17H28V11H40V5H52V11H44V17H32V23H20V30Z"></path><path class="check-reference" d="M4 30L52 4"></path><path class="check-edited" d="M4 28H14V21H26V15H38V9H52"></path>',
  check_exceedance: '<path class="check-band" d="M4 31V25H18V18H34V10H52V16H38V22H22V31Z"></path><path class="check-reference" d="M4 30L52 4"></path><path class="check-edited" d="M4 29H16V22H32V13H52"></path>',
  check_compare: '<path class="check-band" d="M3 13C15 9 29 7 53 11V25C29 21 15 19 3 23Z"></path><path class="check-reference" d="M3 17H53"></path><path class="check-edited" d="M3 18C15 14 29 12 53 16"></path>',
  check_threshold_calibration: '<path class="check-reference" d="M3 22C13 21 21 15 29 15S45 21 53 23"></path><path class="check-line" d="M3 30C11 29 17 24 25 19S39 9 45 12S51 26 53 28"></path>',
});

/** @param {GraphKind} kind */
const sketch = (kind) => `<svg class="graph-sketch" viewBox="0 0 56 34" width="56" height="34" aria-hidden="true">${SKETCHES[kind]}</svg>`;

const CLOSE_ICON = "M6 6l12 12M18 6 6 18";
const TICK_ICON = "M5 12.5l4.5 4.5L19 7.5";

/** @param {PickerRow} row */
function rowMarkup(row) {
  const status = row.status === "shown" || row.status === "added"
    ? `<span class="graph-status"><svg class="toolbar-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${TICK_ICON}"></path></svg>`
      + `${row.status === "shown" ? "Shown" : "Added"}</span>`
    : row.status === "add" ? '<span class="graph-status graph-status-add">Add</span>'
      : `<span class="graph-status">${escapeHTML(row.reason)}</span>`;
  const disabled = row.status === "add" ? "" : ' aria-disabled="true"';
  return `<button class="graph-row" type="button" data-pick-kind="${row.kind}" aria-pressed="${row.selected}"${disabled}>`
    + `${sketch(row.kind)}<span class="graph-text"><span class="graph-name">${escapeHTML(row.label)}</span>`
    + `<span class="graph-line">${escapeHTML(row.line)}</span></span>${status}</button>`;
}

/**
 * A threshold slot: "at least", its number box with the text typed, and each suggestion as a
 * button that puts it in the box.
 * @param {NonNullable<PickerModel['inputs']>} column
 */
function thresholdMarkup(column) {
  const chips = column.suggestions.map((value) => `<button class="graph-input graph-suggestion" type="button" data-slot="0"`
    + ` data-input="${escapeHTML(String(value))}" aria-pressed="${column.picked[0] === String(value)}">${escapeHTML(thresholdText(value))}</button>`).join("");
  return `<div class="graph-input-list graph-threshold" role="group" aria-label="${escapeHTML(column.axes[0] ?? "Threshold")}">`
    + `<div class="graph-input-head">${escapeHTML(column.axes[0] ?? "Threshold")}</div>`
    + '<label class="graph-threshold-box">at least <input type="text" inputmode="decimal" data-threshold="0"'
    + ` value="${escapeHTML(column.picked[0] ?? "")}" aria-label="Threshold"></label>`
    + (chips ? `<div class="graph-suggestions">${chips}</div>` : "") + "</div>";
}

/** @param {NonNullable<PickerModel['inputs']>} column */
function inputsMarkup(column) {
  const lists = column.slot === "threshold" ? thresholdMarkup(column) : column.axes.map((axis, slot) => `<div class="graph-input-list" role="group" aria-label="${escapeHTML(axis)}">`
    + `<div class="graph-input-head">${escapeHTML(axis)}</div>`
    + column.options.map((input) => `<button class="graph-input" type="button" data-slot="${slot}" data-input="${escapeHTML(input.name)}"`
      + ` aria-pressed="${(column.several ? column.picked : [column.picked[slot]]).includes(input.name)}">${escapeHTML(input.name)}`
      + `<span class="graph-input-kind">${input.kind}</span></button>`).join("")
    + "</div>").join("");
  const head = column.slot === "threshold" ? "Threshold" : "Inputs";
  return `<div class="graph-picker-col graph-picker-inputs"><div class="graph-col-head">${head}</div>`
    + `<div class="graph-input-lists">${lists}</div>`
    + (column.several ? '<div class="graph-input-hint">Shift or Ctrl/Cmd picks several</div>' : "")
    + `<div class="graph-preview">${escapeHTML(column.preview || column.reason)}</div>`
    + '<div class="graph-actions"><button class="graph-action" type="button" data-picker="back">Back</button>'
    + `<button class="graph-action graph-action-primary" type="button" data-picker="add"${column.addable ? "" : ' aria-disabled="true"'}`
    + `${column.addable ? "" : ` data-popover-title="Add" data-popover-body="${escapeHTML(column.reason)}"`}>`
    + `${column.count > 1 ? `Add ${column.count} graphs` : "Add"}</button></div></div>`;
}

/**
 * The choice's markup: its head with Close, its graphs under their groups, the picked graph's
 * inputs, and Restore the default graphs when a default is hidden.
 * @param {PickerModel} model @returns {string}
 */
export function graphPickerMarkup(model) {
  const groups = model.groups.map((group) => `<div class="graph-group">${escapeHTML(group.name)}</div>${group.rows.map(rowMarkup).join("")}`).join("");
  const foot = model.restore
    ? '<div class="graph-picker-foot"><button class="graph-action" type="button" data-picker="restore">Restore the default graphs</button></div>'
    : "";
  return '<div class="graph-picker-head"><strong>Add a graph</strong>'
    + '<button class="icon-button" type="button" data-picker="close" aria-label="Close"'
    + ' data-popover-title="Close" data-popover-body="Closes the choice. Escape does the same.">'
    + `<svg class="toolbar-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${CLOSE_ICON}"></path></svg></button></div>`
    + `<div class="graph-picker-body"><div class="graph-picker-col" role="group" aria-label="Graphs"><div class="graph-col-head">Graphs</div>${groups}</div>`
    + `${model.inputs ? inputsMarkup(model.inputs) : ""}</div>${foot}`;
}

// The markup each choice was last drawn with, so a redraw of the same choice writes nothing.
/** @type {WeakMap<Element, string>} */
const DRAWN = new WeakMap();
// The choices being written: the browser blurs a focused box it removes, and the change that
// blur fires is the redraw's, not the analyst's.
/** @type {WeakSet<Element>} */
const WRITING = new WeakSet();

/**
 * The one writer of the choice's node: hidden while closed, and else its markup, written only
 * when it changes. The control that had focus inside it keeps it across a redraw, and the
 * threshold box keeps the text typed in it, and its caret, while its slot is unchanged.
 * @param {HTMLElement} root @param {PickerModel} model
 */
export function renderGraphPicker(root, model) {
  if (root.hidden !== !model.open) root.hidden = !model.open;
  const markup = model.open ? graphPickerMarkup(model) : "";
  if (DRAWN.get(root) === markup) return;
  const active = root.ownerDocument.activeElement;
  const focused = active instanceof HTMLElement && root.contains(active) ? focusKey(active) : null;
  const box = root.querySelector("[data-threshold]");
  const typing = box instanceof HTMLInputElement && box.value !== box.defaultValue
    ? { slot: box.defaultValue, value: box.value, start: box.selectionStart, end: box.selectionEnd } : null;
  WRITING.add(root);
  try {
    root.innerHTML = markup;
  } finally {
    WRITING.delete(root);
  }
  DRAWN.set(root, markup);
  if (focused) findByKey(root, focused)?.focus();
  const next = root.querySelector("[data-threshold]");
  if (!typing || !(next instanceof HTMLInputElement) || next.defaultValue !== typing.slot) return;
  next.value = typing.value;
  if (focused === "threshold") next.setSelectionRange(typing.start, typing.end);
}

/** @param {HTMLElement} node a control's key across a redraw */
const focusKey = (node) => node.dataset.threshold !== undefined ? "threshold" : node.dataset.pickKind ? `kind ${node.dataset.pickKind}`
  : node.dataset.input !== undefined ? `input ${node.dataset.slot} ${node.dataset.input}` : node.dataset.picker ? `action ${node.dataset.picker}` : null;

/** @param {HTMLElement} root @param {string} key @returns {HTMLElement|null} */
function findByKey(root, key) {
  for (const node of root.querySelectorAll("button, input")) {
    if (node instanceof HTMLElement && focusKey(node) === key) return node;
  }
  return null;
}

/**
 * Move focus into the open choice: the picked graph's first input, else the first graph to add,
 * else its first row.
 * @param {HTMLElement} root
 */
export function focusGraphPicker(root) {
  const target = root.querySelector("[data-threshold]") ?? root.querySelector(".graph-input") ?? root.querySelector('.graph-row:not([aria-disabled="true"])') ?? root.querySelector(".graph-row");
  if (target instanceof HTMLElement) target.focus();
}

const STEPS = /** @type {Readonly<Record<string, number>>} */ (Object.freeze({ ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }));

/**
 * What the keys held with a click, Space or Enter ask of an input: Shift a range, Ctrl or Cmd a
 * toggle, none a plain pick. The panel takes them only for a graph of one input.
 * @param {MouseEvent|KeyboardEvent} event @returns {{extend?: 'range'|'toggle'}}
 */
const extendOf = (event) => (event.shiftKey ? { extend: "range" } : event.ctrlKey || event.metaKey ? { extend: "toggle" } : {});

/** @param {KeyboardEvent} event whether it presses an input of a list with Shift, Ctrl or Cmd held */
const heldPress = (event) => (event.key === " " || event.key === "Enter") && (event.shiftKey || event.ctrlKey || event.metaKey)
  && event.target instanceof HTMLElement && event.target.matches(".graph-input-list .graph-input");

/**
 * Wire the choice once: a click on a graph to add picks it (or adds a graph that fills no slot),
 * on an input or a suggested threshold puts it in its slot, with Shift, Ctrl or Cmd held, or the
 * same keys with Space or Enter, as `extendOf` says, and Back, Add, Restore and Close do
 * as named; the arrows move between the graphs, or the inputs of one list, and Escape closes. A
 * threshold typed is put in its slot when the box is left, and before Add reads it; Enter adds.
 * @param {HTMLElement} root
 * @param {{onEvent: (event: PickerEvent) => unknown, onRestore: () => unknown}} handlers
 * @returns {{destroy(): void}}
 */
export function bindGraphPicker(root, { onEvent, onRestore }) {
  /** @param {MouseEvent} event */
  function onClick(event) {
    const target = event.target instanceof Element ? event.target.closest("button") : null;
    if (!(target instanceof HTMLElement) || !root.contains(target)) return;
    const { pickKind, input, slot, picker } = target.dataset;
    // Add is drawn disabled until the threshold typed is in its slot; its click reads the box first.
    if (target.getAttribute("aria-disabled") === "true" && !(picker === "add" && pending() !== null)) return;
    if (picker === "add") typed();
    if (pickKind) {
      const kind = /** @type {GraphKind} */ (pickKind);
      onEvent(graphKind(kind).arity === 0 ? { type: "add", kind } : { type: "pick", kind });
    } else if (input !== undefined) {
      onEvent({ type: "set", slot: Number(slot), input, ...extendOf(event) });
    } else if (picker === "restore") {
      onRestore();
    } else if (picker === "add" || picker === "back" || picker === "close") {
      onEvent({ type: picker });
    }
  }

  // The threshold box's text where it differs from what its slot holds, else null.
  function pending() {
    const box = root.querySelector("[data-threshold]");
    return box instanceof HTMLInputElement && box.value !== box.defaultValue ? box.value : null;
  }

  // The threshold box's text, put in its slot where it differs from what the slot holds.
  function typed() {
    const text = pending();
    if (text !== null) onEvent({ type: "set", slot: 0, input: text });
  }

  // The box left by the analyst puts its text in the slot; one a redraw removes keeps it.
  function onChange() {
    if (!WRITING.has(root)) typed();
  }

  // A press on Add keeps focus in the threshold box: leaving the box would put its text in the
  // slot and redraw the choice under the pointer, and the click would land on no button.
  /** @param {MouseEvent} event */
  function onMouseDown(event) {
    const add = event.target instanceof Element ? event.target.closest('[data-picker="add"]') : null;
    if (add && root.contains(add) && pending() !== null) event.preventDefault();
  }

  // The input whose Space press was read on its way down: only its release is kept from clicking.
  /** @type {EventTarget | null} */
  let readDown = null;

  /** @param {KeyboardEvent} event */
  function onKeyDown(event) {
    // Space or Enter with a key held is read here, with its keys, and the click it would make is
    // not. A key held long enough to repeat is read once.
    if (heldPress(event) && event.target instanceof HTMLElement) {
      event.preventDefault();
      if (event.repeat) return;
      readDown = event.key === " " ? event.target : null;
      const { slot, input } = event.target.dataset;
      onEvent({ type: "set", slot: Number(slot), input: input ?? "", ...extendOf(event) });
      return;
    }
    if (event.key === "Enter" && event.target instanceof HTMLElement && event.target.dataset.threshold !== undefined) {
      event.preventDefault();
      typed();
      onEvent({ type: "add" });
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      onEvent({ type: "close" });
      return;
    }
    const step = STEPS[event.key];
    const from = event.target instanceof HTMLElement ? event.target : null;
    if (step === undefined || !from) return;
    // Within a list of inputs the arrows stay in that list; elsewhere they move between graphs.
    const scope = from.closest(".graph-input-list") ?? from.closest(".graph-picker-col");
    if (!scope) return;
    const items = Array.from(scope.querySelectorAll(".graph-row, .graph-input")).filter((node) => node instanceof HTMLElement);
    const at = items.indexOf(from);
    if (at < 0) return;
    event.preventDefault();
    const next = items[Math.max(0, Math.min(items.length - 1, at + step))];
    if (next instanceof HTMLElement) next.focus();
  }

  // A button clicks on Space's release, which a press read on its way down must not make; a
  // plain Space press keeps its click, whatever keys are held when it is let go.
  /** @param {KeyboardEvent} event */
  function onKeyUp(event) {
    if (event.key !== " " || event.target !== readDown) return;
    readDown = null;
    event.preventDefault();
  }

  root.addEventListener("click", onClick);
  root.addEventListener("mousedown", onMouseDown);
  root.addEventListener("keydown", onKeyDown);
  root.addEventListener("keyup", onKeyUp);
  root.addEventListener("change", onChange);
  return Object.freeze({
    destroy() {
      root.removeEventListener("click", onClick);
      root.removeEventListener("mousedown", onMouseDown);
      root.removeEventListener("keydown", onKeyDown);
      root.removeEventListener("keyup", onKeyUp);
      root.removeEventListener("change", onChange);
    },
  });
}

/**
 * The names of a graph's input selects: those of a graph of the model's inputs; a threshold or a
 * split has its own controls (views/mean_view.js).
 * @param {{kind: GraphKind, inputs: readonly string[]}|null} graph @returns {readonly string[]}
 */
const inputAxes = (graph) => (graph && isAddedCheck(graph.kind) && GRAPH_ARGUMENTS[graph.kind].kind === "columns" ? graphKind(graph.kind).axes : []);

/**
 * The markup of an added graph's input selects: a select per input, Across and Up for two or
 * Input for one, each listing the model's inputs; a default graph has none. A window that may
 * not change the graphs draws each select disabled.
 * @param {{kind: GraphKind, inputs: readonly string[]}|null} graph
 * @param {readonly CheckInput[]} options @param {boolean} editable
 * @returns {string}
 */
export function graphInputsMarkup(graph, options, editable) {
  const axes = inputAxes(graph);
  const names = options.map((input) => input.name);
  // An input the model lacks stays listed, so the select can show the graph's own.
  const listed = graph ? [...names, ...graph.inputs.filter((name) => !names.includes(name))] : [];
  return axes.map((axis, slot) => `<label class="check-input">${escapeHTML(axis)} `
    + `<select data-slot="${slot}" aria-label="${escapeHTML(axis)}"${editable ? "" : " disabled"}>`
    + listed.map((name) => `<option value="${escapeHTML(name)}">${escapeHTML(name)}</option>`).join("")
    + "</select></label>").join("");
}

/**
 * An added graph's inputs in its large view's header (`graphInputsMarkup`). Built when the graph,
 * the inputs or `editable` change, and its selects then set to the graph's own.
 * @param {HTMLElement} node @param {{kind: GraphKind, inputs: readonly string[]}|null} graph
 * @param {readonly CheckInput[]} options @param {boolean} editable
 */
export function renderGraphInputs(node, graph, options, editable) {
  const axes = inputAxes(graph);
  if (node.hidden !== (axes.length === 0)) node.hidden = axes.length === 0;
  const markup = graphInputsMarkup(graph, options, editable);
  if (DRAWN.get(node) !== markup) {
    node.innerHTML = markup;
    DRAWN.set(node, markup);
  }
  for (const select of node.querySelectorAll("select")) {
    const value = graph?.inputs[Number(select.dataset.slot)] ?? "";
    if (select.value !== value) select.value = value;
  }
}

/**
 * The inputs a change of the header's selects asks for: those selected, except that choosing in
 * one select the input another holds swaps the two, so Across and Up can trade places.
 * @param {readonly string[]} current the graph's inputs @param {readonly string[]} selected
 * @returns {string[]}
 */
export function retargetedInputs(current, selected) {
  const changed = selected.findIndex((name, i) => name !== current[i]);
  if (changed < 0) return [...selected];
  return selected.map((name, i) => (i !== changed && name === selected[changed] ? current[changed] : name));
}

/**
 * Wire an added graph's input selects once: a change asks to point the graph at the inputs now
 * selected (`retargetedInputs`), which the page takes or refuses (and the selects are then set
 * back).
 * @param {HTMLElement} node @param {(selected: string[]) => unknown} onRetarget
 */
export function bindGraphInputs(node, onRetarget) {
  node.addEventListener("change", () => {
    onRetarget(Array.from(node.querySelectorAll("select"), (select) => select.value));
  });
}
