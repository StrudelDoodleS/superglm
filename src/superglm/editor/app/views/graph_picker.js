// @ts-check
/**
 * The choice of graphs below the overview's cards, and an added graph's inputs in its large
 * view's header. The choice is drawn from `view.picker` and the catalogue by one renderer, and
 * nothing in it moves but by a click or a key: the page turns each into a `PickerEvent`, which
 * `state/graph_choice.js` moves. Opening and closing it asks Python for nothing.
 */

import { graphKey } from "../api/contracts.js";
import { escapeHTML } from "../format.js";
import {
  GRAPH_CATALOGUE, GRAPH_GROUPS, graphKind, graphLabel, hiddenDefaults, pickerAddition,
} from "../state/graph_choice.js";

/** @typedef {import('../api/contracts.js').GraphKind} GraphKind */
/** @typedef {import('../api/contracts.js').GraphKey} GraphKey */
/** @typedef {import('../api/contracts.js').CheckInput} CheckInput */
/** @typedef {import('../state/graph_choice.js').GraphChoice} GraphChoice */
/** @typedef {import('../state/graph_choice.js').Picker} Picker */
/** @typedef {import('../state/graph_choice.js').PickerEvent} PickerEvent */
/**
 * A graph's row in the choice: shown already, to add, or not addable with the reason.
 * @typedef {{kind: GraphKind, label: string, line: string, status: 'shown'|'add'|'unavailable',
 *   reason: string, selected: boolean}} PickerRow
 */
/**
 * What the choice draws: whether it is open, its rows under their groups, the picked graph's
 * inputs column (null in the list), and whether Restore is offered.
 * @typedef {{open: boolean, groups: {name: string, rows: PickerRow[]}[],
 *   inputs: {kind: GraphKind, axes: readonly string[], picked: readonly string[], options: readonly CheckInput[],
 *     preview: string, addable: boolean, reason: string}|null, restore: boolean}} PickerModel
 */

const NEEDS = Object.freeze({ 1: "Needs an input", 2: "Needs two inputs" });

/**
 * The choice as drawn, from the panel's state, the choice, the graphs the model offers and its
 * inputs.
 * @param {Picker} picker
 * @param {{choice: GraphChoice, offered: readonly GraphKind[], inputs: readonly CheckInput[]}} context
 * @returns {PickerModel}
 */
export function pickerModel(picker, { choice, offered, inputs }) {
  const groups = GRAPH_GROUPS.map((group) => ({
    name: group.name,
    rows: GRAPH_CATALOGUE.filter((entry) => entry.group === group.key && offered.includes(entry.kind)).map((entry) => {
      /** @type {PickerRow['status']} */
      let status = "add";
      let reason = "";
      if (entry.arity === 0 && !choice.hidden.includes(/** @type {any} */ (entry.kind))) status = "shown";
      else if (entry.arity > inputs.length) [status, reason] = ["unavailable", NEEDS[/** @type {1|2} */ (entry.arity)]];
      return { kind: entry.kind, label: entry.label, line: entry.line, status, reason, selected: picker.kind === entry.kind };
    }),
  })).filter((group) => group.rows.length > 0);
  let column = null;
  if (picker.state === "inputs" && picker.kind !== null) {
    const { axes } = graphKind(picker.kind);
    const among = inputs.map((input) => input.name);
    const adds = pickerAddition(picker, { type: "add", among });
    const key = adds ? graphKey(adds.kind, adds.inputs) : null;
    const taken = key !== null && choice.added.some((graph) => graphKey(graph.kind, graph.inputs) === key);
    const gone = picker.picked.find((name) => name !== "" && !among.includes(name));
    const reason = taken ? "Already added" : adds ? ""
      : gone !== undefined ? `${gone} is no longer in the model. Pick another input.`
        : axes.length === 2 ? "Pick two different inputs" : "Pick an input";
    column = {
      kind: picker.kind, axes, picked: picker.picked, options: inputs,
      preview: adds ? graphLabel(adds.kind, adds.inputs) : "", addable: adds !== null && !taken, reason,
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
});

/** @param {GraphKind} kind */
const sketch = (kind) => `<svg class="graph-sketch" viewBox="0 0 56 34" width="56" height="34" aria-hidden="true">${SKETCHES[kind]}</svg>`;

const CLOSE_ICON = "M6 6l12 12M18 6 6 18";
const TICK_ICON = "M5 12.5l4.5 4.5L19 7.5";

/** @param {PickerRow} row */
function rowMarkup(row) {
  const status = row.status === "shown"
    ? `<span class="graph-status"><svg class="toolbar-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${TICK_ICON}"></path></svg>Shown</span>`
    : row.status === "add" ? '<span class="graph-status graph-status-add">Add</span>'
      : `<span class="graph-status">${escapeHTML(row.reason)}</span>`;
  const disabled = row.status === "add" ? "" : ' aria-disabled="true"';
  return `<button class="graph-row" type="button" data-pick-kind="${row.kind}" aria-pressed="${row.selected}"${disabled}>`
    + `${sketch(row.kind)}<span class="graph-text"><span class="graph-name">${escapeHTML(row.label)}</span>`
    + `<span class="graph-line">${escapeHTML(row.line)}</span></span>${status}</button>`;
}

/** @param {NonNullable<PickerModel['inputs']>} column */
function inputsMarkup(column) {
  const lists = column.axes.map((axis, slot) => `<div class="graph-input-list" role="group" aria-label="${escapeHTML(axis)}">`
    + `<div class="graph-input-head">${escapeHTML(axis)}</div>`
    + column.options.map((input) => `<button class="graph-input" type="button" data-slot="${slot}" data-input="${escapeHTML(input.name)}"`
      + ` aria-pressed="${column.picked[slot] === input.name}">${escapeHTML(input.name)}`
      + `<span class="graph-input-kind">${input.kind}</span></button>`).join("")
    + "</div>").join("");
  return '<div class="graph-picker-col graph-picker-inputs"><div class="graph-col-head">Inputs</div>'
    + `<div class="graph-input-lists">${lists}</div>`
    + `<div class="graph-preview">${escapeHTML(column.preview || column.reason)}</div>`
    + '<div class="graph-actions"><button class="graph-action" type="button" data-picker="back">Back</button>'
    + `<button class="graph-action graph-action-primary" type="button" data-picker="add"${column.addable ? "" : ' aria-disabled="true"'}`
    + `${column.addable ? "" : ` data-popover-title="Add" data-popover-body="${escapeHTML(column.reason)}"`}>Add</button></div></div>`;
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

/**
 * The one writer of the choice's node: hidden while closed, and else its markup, written only
 * when it changes. The control that had focus inside it keeps it across a redraw.
 * @param {HTMLElement} root @param {PickerModel} model
 */
export function renderGraphPicker(root, model) {
  if (root.hidden !== !model.open) root.hidden = !model.open;
  const markup = model.open ? graphPickerMarkup(model) : "";
  if (DRAWN.get(root) === markup) return;
  const active = root.ownerDocument.activeElement;
  const focused = active instanceof HTMLElement && root.contains(active) ? focusKey(active) : null;
  root.innerHTML = markup;
  DRAWN.set(root, markup);
  if (focused) findByKey(root, focused)?.focus();
}

/** @param {HTMLElement} node a control's key across a redraw */
const focusKey = (node) => node.dataset.pickKind ? `kind ${node.dataset.pickKind}`
  : node.dataset.input !== undefined ? `input ${node.dataset.slot} ${node.dataset.input}` : node.dataset.picker ? `action ${node.dataset.picker}` : null;

/** @param {HTMLElement} root @param {string} key @returns {HTMLElement|null} */
function findByKey(root, key) {
  for (const node of root.querySelectorAll("button")) {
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
  const target = root.querySelector(".graph-input") ?? root.querySelector('.graph-row:not([aria-disabled="true"])') ?? root.querySelector(".graph-row");
  if (target instanceof HTMLElement) target.focus();
}

const STEPS = /** @type {Readonly<Record<string, number>>} */ (Object.freeze({ ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }));

/**
 * Wire the choice once: a click on a graph to add picks it (or adds a graph that reads no input),
 * on an input puts it in its slot, and Back, Add, Restore and Close do as named; the arrows move
 * between the graphs, or the inputs of one list, and Escape closes.
 * @param {HTMLElement} root
 * @param {{onEvent: (event: PickerEvent) => unknown, onRestore: () => unknown}} handlers
 * @returns {{destroy(): void}}
 */
export function bindGraphPicker(root, { onEvent, onRestore }) {
  /** @param {MouseEvent} event */
  function onClick(event) {
    const target = event.target instanceof Element ? event.target.closest("button") : null;
    if (!(target instanceof HTMLElement) || !root.contains(target) || target.getAttribute("aria-disabled") === "true") return;
    const { pickKind, input, slot, picker } = target.dataset;
    if (pickKind) {
      const kind = /** @type {GraphKind} */ (pickKind);
      onEvent(graphKind(kind).arity === 0 ? { type: "add", kind } : { type: "pick", kind });
    } else if (input !== undefined) {
      onEvent({ type: "set", slot: Number(slot), input });
    } else if (picker === "restore") {
      onRestore();
    } else if (picker === "add" || picker === "back" || picker === "close") {
      onEvent({ type: picker });
    }
  }

  /** @param {KeyboardEvent} event */
  function onKeyDown(event) {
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

  root.addEventListener("click", onClick);
  root.addEventListener("keydown", onKeyDown);
  return Object.freeze({
    destroy() {
      root.removeEventListener("click", onClick);
      root.removeEventListener("keydown", onKeyDown);
    },
  });
}

/**
 * The markup of an added graph's input selects: a select per input, Across and Up for two or
 * Input for one, each listing the model's inputs; a default graph has none. A window that may
 * not change the graphs draws each select disabled.
 * @param {{kind: GraphKind, inputs: readonly string[]}|null} graph
 * @param {readonly CheckInput[]} options @param {boolean} editable
 * @returns {string}
 */
export function graphInputsMarkup(graph, options, editable) {
  const axes = graph ? graphKind(graph.kind).axes : [];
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
  const axes = graph ? graphKind(graph.kind).axes : [];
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
