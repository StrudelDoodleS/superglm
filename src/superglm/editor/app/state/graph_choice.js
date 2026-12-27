// @ts-check
/**
 * The graphs Assess shows, as the analyst chose them: the catalogue of every graph, the choice
 * kept in this browser beside the Settings, and the choice panel below the overview's cards.
 *
 * The choice is one versioned object, `{version: 1, hidden, added}`, tagged with its origin: a
 * change made here, which is kept in storage, or one read from storage, which is not written back,
 * so a window that follows another's change never sends it back. A default graph shows
 * unless hidden, so a default a later page adds appears for everyone; an added graph is a kind
 * and its inputs, kept in the order added. An added graph whose inputs the model lacks is kept
 * and not shown. Storage that is blocked, or holds what this page cannot read, never stops the
 * page: a read keeps what it can, and a change lasts for the page.
 *
 * Four lifecycles live here, each with its one writer: a default graph's (`DEFAULT_GRAPH`), an
 * added graph's (`ADDED_GRAPH`) and the choice's origin (`CHOICE_ORIGIN`), moved by
 * `chooseGraph`, and the choice panel's
 * (`GRAPH_PICKER`), moved by `movePicker`. `withGraphChoice` and `withPicker` put their moves
 * into the editor's state, and nothing else writes `view.graphChoice` or `view.picker`.
 */

import {
  CHECK_REPORTS, GRAPH_ARGUMENTS, canonicalThreshold, graphKey, isAddedCheck, isAddedGraphKey, isCheckReport,
  parseFacetKey, parseGraphKey, readsArguments
} from "../api/contracts.js";
import { defineMachine } from "./machine.js";

/** @typedef {import('../api/contracts.js').CheckReport} CheckReport */
/** @typedef {import('../api/contracts.js').AddedCheck} AddedCheck */
/** @typedef {import('../api/contracts.js').GraphKind} GraphKind */
/** @typedef {import('../api/contracts.js').GraphKey} GraphKey */
/** @typedef {import('../api/contracts.js').AddedGraphKey} AddedGraphKey */
/** @typedef {import('../api/contracts.js').EditorState} EditorState */
/** @typedef {"distribution"|"calibration"|"residuals"|"compare"} GraphGroup */
/**
 * A graph Assess can draw: its kind, its name (which heads its large view), its group, how many
 * slots the choice panel fills before adding it (inputs, or a threshold), whether it is shown by
 * default, the choice panel's one line, the list's popover sentence, its icon's path in the
 * 24-unit toolbar box, and the names of its slots.
 * @typedef {{kind: GraphKind, label: string, group: GraphGroup, arity: 0|1|2, byDefault: boolean,
 *   line: string, hint: string, icon: string, axes: readonly string[]}} GraphKindEntry
 */
/** @typedef {{kind: AddedCheck, inputs: readonly string[]}} AddedGraph */
/** @typedef {'local'|'stored'} ChoiceOrigin */
/**
 * The choice: the defaults it hides and the graphs it adds, and its origin (`CHOICE_ORIGIN`).
 * @typedef {Readonly<{version: 1, hidden: readonly CheckReport[], added: readonly Readonly<AddedGraph>[],
 *   origin: ChoiceOrigin}>} GraphChoice
 */
/**
 * How the choice moves: show a graph again or add one; remove one; restore every hidden
 * default; point an added graph at other inputs, in its place; or take what storage holds.
 * @typedef {{type: 'add', kind: GraphKind, inputs?: readonly string[]}
 *   | {type: 'remove', key: GraphKey}
 *   | {type: 'restore'}
 *   | {type: 'retarget', key: GraphKey, inputs: readonly string[]}
 *   | {type: 'load', value: unknown}} GraphMove
 */
/** @typedef {'closed'|'kinds'|'inputs'} PickerState */
/**
 * The choice panel: closed, its list of graphs, or the inputs of `kind`, one slot per input with
 * the input picked in it ("" until one is). A graph of one input (`picksSeveral`) holds every
 * input picked, in list order, in its one slot's place, and `anchor`, the input the last click
 * without Shift picked or let go, where the next Shift-click starts ("" before any).
 * @typedef {Readonly<{state: PickerState, kind: GraphKind|null, picked: readonly string[], anchor: string}>} Picker
 */
/**
 * What the choice panel does: open; pick a graph that reads inputs; put `input` in `slot`, or for
 * a graph of one input, with `extend`, pick every input from the anchor to `input` ("range",
 * Shift) or add or remove `input` ("toggle", Ctrl or Cmd), in the order of `among`; add the graph
 * `kind` (from the list, one that reads none) or those whose inputs are picked, each of them
 * `among` the model's inputs now; go back to the list; close.
 * @typedef {{type: 'open'} | {type: 'pick', kind: GraphKind}
 *   | {type: 'set', slot: number, input: string, extend?: 'range'|'toggle', among?: readonly string[]}
 *   | {type: 'add', kind?: GraphKind, among?: readonly string[]} | {type: 'back'} | {type: 'close'}} PickerEvent
 */

/** The groups the checks are listed under, in list order. */
export const GRAPH_GROUPS = Object.freeze(/** @type {const} */ ([
  Object.freeze({ key: "distribution", name: "Distribution" }),
  Object.freeze({ key: "calibration", name: "Calibration" }),
  Object.freeze({ key: "residuals", name: "Residuals" }),
  Object.freeze({ key: "compare", name: "Compare" }),
]));

/**
 * Every graph Assess can draw, in list order within each group.
 * @type {readonly Readonly<GraphKindEntry>[]}
 */
export const GRAPH_CATALOGUE = Object.freeze([
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_qq"),
    label: "Q-Q plot",
    group: /** @type {GraphGroup} */ ("distribution"),
    arity: /** @type {0} */ (0),
    byDefault: true,
    line: "Sorted residuals against their expected values",
    hint: "Sorted quantile residuals against their expected values, with a 95% band that holds for every point at once.",
    icon: "M4 20 20 4M6 17l2-1M10 14l2-1M14 10l2-2",
    axes: Object.freeze([]),
  }),
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_pit"),
    label: "PIT histogram",
    group: /** @type {GraphGroup} */ ("distribution"),
    arity: /** @type {0} */ (0),
    byDefault: true,
    line: "Where each value falls in its predicted distribution",
    hint: "Where each observed value falls in its own predicted distribution, in 20 bins, with a 95% band that holds for every bin at once.",
    icon: "M4 20V9h3v11M10.5 20V7h3v13M17 20V10h3v10M3 20h18",
    axes: Object.freeze([]),
  }),
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_ae"),
    label: "Actual over expected",
    group: /** @type {GraphGroup} */ ("calibration"),
    arity: /** @type {0} */ (0),
    byDefault: true,
    line: "Observed total over predicted total, by group",
    hint: "Observed total over predicted total, by band of predicted Mean and by each input, with 95% intervals that hold for every group at once.",
    icon: "M3 12h18M6 8v8M12 5v8M18 10v6",
    axes: Object.freeze([]),
  }),
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_mean"),
    label: "Mean reliability",
    group: /** @type {GraphGroup} */ ("calibration"),
    arity: /** @type {0} */ (0),
    byDefault: true,
    line: "Average outcome against predicted Mean, in steps",
    hint: "The average observed value in steps of predicted Mean against the prediction, with a 95% band that holds for the whole staircase at once.",
    icon: "M4 20h4v-4h4v-4h4V8h4M4 20 20 4",
    axes: Object.freeze([]),
  }),
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_exceedance"),
    label: "Exceedance reliability",
    group: /** @type {GraphGroup} */ ("calibration"),
    arity: /** @type {1} */ (1),
    byDefault: false,
    line: "How often values reach a threshold, against the predicted chance",
    hint: "The share of rows at least a threshold, in steps of predicted chance, against that chance, with a 95% band that holds for the whole staircase at once.",
    icon: "M4 20h5v-5h5v-5h6M4 7h16",
    axes: Object.freeze(["Threshold"]),
  }),
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_calibration"),
    label: "Quantile calibration",
    group: /** @type {GraphGroup} */ ("calibration"),
    arity: /** @type {0} */ (0),
    byDefault: true,
    line: "How often each predicted quantile is exceeded",
    hint: "How often each predicted quantile is exceeded against how often it should be, with a 95% band that holds for every quantile at once.",
    icon: "M4 20h16M4 20V4M7 17l3-4 3 1 3-5 2-3",
    axes: Object.freeze([]),
  }),
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_threshold_calibration"),
    label: "Calibration by threshold",
    group: /** @type {GraphGroup} */ ("calibration"),
    arity: /** @type {0} */ (0),
    byDefault: false,
    line: "How far the predicted chance of each value is off, against luck",
    hint: "The miscalibration of the predicted chance of a value at most each threshold, against a luck line that holds for the whole curve at once. It is computed when you open it.",
    icon: "M3 20h18M4 17c3-1 4-8 7-8s3 5 5 5 3-3 4-4M4 13h16",
    axes: Object.freeze([]),
  }),
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_residuals"),
    label: "Residuals by input",
    group: /** @type {GraphGroup} */ ("residuals"),
    arity: /** @type {0} */ (0),
    byDefault: true,
    line: "Mean, SD and skewness of the residuals, by input",
    hint: "The mean, SD and skewness of the quantile residuals in bins of the predicted Mean and of each input, with 95% bands that hold for the whole plot at once.",
    icon: "M3 7h18M3 17h18M6 6v2M10 6.5v1M14 6v2M18 6.5v1M6 16v2M10 15.5v3M14 16.5v1M18 16v2",
    axes: Object.freeze([]),
  }),
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_residual_map"),
    label: "Residual map",
    group: /** @type {GraphGroup} */ ("residuals"),
    arity: /** @type {2} */ (2),
    byDefault: false,
    line: "Mean residual over a grid of two inputs",
    hint: "The mean quantile residual in each cell of a grid of two inputs, standardised, with a 95% band that holds for every cell at once.",
    icon: "M4 4h16v16H4zM4 9.3h16M4 14.6h16M9.3 4v16M14.6 4v16",
    axes: Object.freeze(["Across", "Up"]),
  }),
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_worm"),
    label: "Worm plot",
    group: /** @type {GraphGroup} */ ("residuals"),
    arity: /** @type {1} */ (1),
    byDefault: false,
    line: "One detrended Q-Q plot per group of an input",
    hint: "A detrended Q-Q plot for each group of an input, each with a 95% band that holds for its whole panel, and each group's Q-statistics.",
    icon: "M3 12c2-3 4-3 6 0s4 3 6 0 4-3 6 0M3 18h18",
    axes: Object.freeze(["Input"]),
  }),
  Object.freeze({
    kind: /** @type {GraphKind} */ ("check_compare"),
    label: "Edit against fit",
    group: /** @type {GraphGroup} */ ("compare"),
    arity: /** @type {0} */ (0),
    byDefault: false,
    line: "Where these rows prefer the current model or the original",
    hint: "The current model's and the original's scores at each cut-off, and their difference with a 95% band that holds for every cut-off at once.",
    icon: "M3 12h18M3 16c3-6 6-8 9-4s6 2 9-4",
    axes: Object.freeze([]),
  }),
]);

/** @type {ReadonlyMap<GraphKind, Readonly<GraphKindEntry>>} */
const BY_KIND = new Map(GRAPH_CATALOGUE.map((entry) => [entry.kind, entry]));

/** @param {GraphKind} kind @returns {Readonly<GraphKindEntry>} */
export const graphKind = (kind) => /** @type {Readonly<GraphKindEntry>} */ (BY_KIND.get(kind));

/**
 * A threshold as a label writes it, its digits grouped: "25,000".
 * @param {string|number} value @returns {string}
 */
export const thresholdText = (value) => Number(value).toLocaleString("en-US", { maximumSignificantDigits: 15 });

/**
 * A graph's name: its kind's, with its arguments after a middle dot: inputs, two of them joined by
 * ×; a threshold as "at least 25,000"; a split as "by year".
 * @param {GraphKind} kind @param {readonly string[]} inputs
 */
export function graphLabel(kind, inputs) {
  const { label } = graphKind(kind);
  if (inputs.length === 0) return label;
  const reads = isAddedCheck(kind) ? GRAPH_ARGUMENTS[kind].kind : "columns";
  if (reads === "threshold") return `${label} · at least ${thresholdText(inputs[0])}`;
  if (reads === "split") return `${label} · by ${inputs[0]}`;
  return `${label} · ${inputs.join(" × ")}`;
}

/** A default graph: shown, or hidden by Remove until Restore or Add shows it again. */
export const DEFAULT_GRAPH = defineMachine({
  name: "default graph",
  initial: "shown",
  moves: { shown: { remove: "hidden" }, hidden: { restore: "shown", add: "shown" } },
});

/** An added graph: absent, or added, when Retarget points it at other inputs in its place. */
export const ADDED_GRAPH = defineMachine({
  name: "added graph",
  initial: "absent",
  moves: { absent: { add: "added" }, added: { remove: "absent", retarget: "added" } },
});

/**
 * The choice panel: closed; its list of graphs, where a graph that fills no slot is added at
 * once; or a graph's slots (inputs, or a threshold as typed), set one at a time, which Add takes
 * back to the list. Picking another graph while one's slots show starts on that graph's, empty.
 * A graph of one input picks several inputs in its one slot, and Add adds one graph for each.
 */
export const GRAPH_PICKER = defineMachine({
  name: "graph picker",
  initial: "closed",
  moves: {
    closed: { open: "kinds" },
    kinds: { pick: "inputs", add: "kinds", close: "closed" },
    inputs: { pick: "inputs", set: "inputs", add: "kinds", back: "kinds", close: "closed" },
  },
});

/**
 * Where the choice came from: storage, as it starts, where a load takes it, or a change made in
 * this window. Only a change made here is kept in storage.
 */
export const CHOICE_ORIGIN = defineMachine({
  name: "graph choice origin",
  initial: "stored",
  moves: { stored: { load: "stored", change: "local" }, local: { load: "stored", change: "local" } },
});

/** @type {GraphChoice} */
export const DEFAULT_GRAPH_CHOICE = Object.freeze({
  version: 1, hidden: Object.freeze([]), added: Object.freeze([]), origin: CHOICE_ORIGIN.initial,
});

/** @type {Picker} */
export const CLOSED_PICKER = Object.freeze({ state: "closed", kind: null, picked: Object.freeze([]), anchor: "" });

/** @type {Picker} */
const AT_KINDS = Object.freeze({ state: "kinds", kind: null, picked: Object.freeze([]), anchor: "" });

/** The browser storage key the choice is kept under. */
export const GRAPH_CHOICE_KEY = "superglm.editor.graphs";

/**
 * @param {readonly CheckReport[]} hidden @param {readonly Readonly<AddedGraph>[]} added
 * @param {ChoiceOrigin} origin
 * @returns {GraphChoice}
 */
const choiceOf = (hidden, added, origin) => Object.freeze({
  version: /** @type {1} */ (1),
  hidden: Object.freeze([...hidden]),
  added: Object.freeze(added.map((graph) => Object.freeze({ kind: graph.kind, inputs: Object.freeze([...graph.inputs]) }))),
  origin,
});

/** @param {Readonly<AddedGraph>} graph @returns {GraphKey} */
const keyOf = (graph) => graphKey(graph.kind, graph.inputs);

/**
 * The choice a stored value holds, its origin storage: the defaults for anything not a version 1
 * choice, and of one, each hidden default and added graph this page knows, once each, in order.
 * @param {unknown} value @returns {GraphChoice}
 */
export function normaliseGraphChoice(value) {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return DEFAULT_GRAPH_CHOICE;
  const source = /** @type {Record<string, unknown>} */ (value);
  if (source.version !== 1) return DEFAULT_GRAPH_CHOICE;
  const hidden = Array.isArray(source.hidden) ? [...new Set(source.hidden.filter(isCheckReport))] : [];
  /** @type {AddedGraph[]} */
  const added = [];
  const seen = new Set();
  for (const item of Array.isArray(source.added) ? source.added : []) {
    if (item === null || typeof item !== "object") continue;
    const { kind, inputs } = /** @type {Record<string, unknown>} */ (item);
    if (!isAddedCheck(kind) || !Array.isArray(inputs) || !readsArguments(kind, inputs)) continue;
    const key = graphKey(kind, inputs);
    if (seen.has(key) || (GRAPH_ARGUMENTS[kind].single && added.some((each) => each.kind === kind))) continue;
    seen.add(key);
    added.push({ kind, inputs });
  }
  return hidden.length === 0 && added.length === 0 ? DEFAULT_GRAPH_CHOICE : choiceOf(hidden, added, "stored");
}

/** @param {GraphChoice} choice @returns {string} the choice as stored */
const stored = (choice) => JSON.stringify({ version: 1, hidden: choice.hidden, added: choice.added });

/**
 * Make one move of the choice. A default graph moves by `DEFAULT_GRAPH`, an added one by
 * `ADDED_GRAPH`; a single kind (`GRAPH_ARGUMENTS`) refuses a second add, whatever its arguments.
 * Retarget is refused onto arguments the graph cannot read or a graph already added.
 * A load's choice is from storage, and every other move's a change made here (`CHOICE_ORIGIN`).
 * @param {GraphChoice} choice @param {GraphMove} move
 * @returns {GraphChoice} `choice` itself where nothing moves
 */
export function chooseGraph(choice, move) {
  const origin = /** @type {ChoiceOrigin} */ (CHOICE_ORIGIN.next(choice.origin, move.type === "load" ? "load" : "change"));
  if (move.type === "load") {
    const next = normaliseGraphChoice(move.value);
    return stored(next) === stored(choice) ? choice : next;
  }
  if (move.type === "restore") {
    // Restore moves every hidden default at once, so one move of the table decides it.
    if (choice.hidden.length === 0 || DEFAULT_GRAPH.next("hidden", "restore") !== "shown") return choice;
    return choiceOf([], choice.added, origin);
  }
  const graph = parseGraphKey(move.type === "add" ? graphKey(move.kind, move.inputs ?? []) : move.key);
  if (graph === null) return choice;
  const { kind } = graph;
  if (isCheckReport(kind)) {
    if (move.type === "retarget") return choice;
    const from = choice.hidden.includes(kind) ? "hidden" : "shown";
    const to = DEFAULT_GRAPH.next(from, move.type);
    if (to === null) return choice;
    return choiceOf(to === "hidden" ? [...choice.hidden, kind] : choice.hidden.filter((each) => each !== kind), choice.added, origin);
  }
  const key = graphKey(kind, graph.inputs);
  const at = choice.added.findIndex((each) => keyOf(each) === key);
  if (ADDED_GRAPH.next(at < 0 ? "absent" : "added", move.type) === null) return choice;
  if (move.type === "add") {
    if (holdsSingle(choice, kind)) return choice;
    return choiceOf(choice.hidden, [...choice.added, { kind, inputs: graph.inputs }], origin);
  }
  if (move.type === "remove") return choiceOf(choice.hidden, choice.added.filter((_, i) => i !== at), origin);
  if (!readsArguments(kind, move.inputs) || choice.added.some((each) => keyOf(each) === graphKey(kind, move.inputs))) {
    return choice;
  }
  return choiceOf(choice.hidden, choice.added.map((each, i) => (i === at ? { kind, inputs: move.inputs } : each)), origin);
}

/**
 * Whether the choice panel picks several inputs for `kind`: a graph of one input of columns,
 * one graph added per input picked. A graph of two inputs, or of a threshold, takes one per slot.
 * @param {GraphKind|null} kind
 */
export const picksSeveral = (kind) => kind !== null && isAddedCheck(kind) && GRAPH_ARGUMENTS[kind].kind === "columns"
  && GRAPH_ARGUMENTS[kind].max === 1;

/**
 * `names` in the order of `among`, any `among` lacks after them in their own order.
 * @param {readonly string[]} names @param {readonly string[]} among
 */
const inListOrder = (names, among) => [...among.filter((name) => names.includes(name)), ...names.filter((name) => !among.includes(name))];

/**
 * The inputs a graph of one input holds after `event` sets its slot: `input` alone; with
 * "range", every input of `among` from the anchor to `input`, where both are among it, else
 * `input` alone; with "toggle", those held with `input` added or removed. None is [""].
 * @param {Picker} picker @param {{input: string, extend?: 'range'|'toggle', among?: readonly string[]}} event
 * @returns {readonly string[]}
 */
function severalPicked(picker, { input, extend, among = [] }) {
  const held = picker.picked.filter((name) => name !== "");
  let names = [input];
  if (extend === "toggle") names = held.includes(input) ? held.filter((name) => name !== input) : inListOrder([...held, input], among);
  const [from, to] = [among.indexOf(picker.anchor), among.indexOf(input)];
  if (extend === "range" && from >= 0 && to >= 0) names = among.slice(Math.min(from, to), Math.max(from, to) + 1);
  return names.length > 0 ? names : [""];
}

/**
 * The graphs `event` adds from `picker`, in list order, none where it adds nothing: a graph named
 * in it that fills no slot, from the list, or else the picked graph once its slots read
 * (`readsArguments`): its inputs all picked, distinct, and each still `among` the model's inputs
 * (none, where the event names none), or its threshold, as typed, a finite number, which it takes
 * in its canonical text. A graph of one input (`picksSeveral`) adds one graph per input picked,
 * and none while any of them has left the model.
 * @param {Picker} picker @param {PickerEvent} event
 * @returns {readonly {kind: GraphKind, inputs: readonly string[]}[]}
 */
export function pickerAdditions(picker, event) {
  if (event.type !== "add" || GRAPH_PICKER.next(picker.state, "add") === null) return [];
  if (event.kind !== undefined) return graphKind(event.kind).arity === 0 ? [{ kind: event.kind, inputs: [] }] : [];
  if (picker.state !== "inputs") return [];
  const { kind, picked } = picker;
  if (kind === null || !isAddedCheck(kind)) return [];
  const threshold = GRAPH_ARGUMENTS[kind].kind === "threshold";
  const graphs = picksSeveral(kind) ? picked.filter((name) => name !== "").map((name) => [name])
    : [threshold ? picked.map((text) => canonicalThreshold(text) ?? "") : picked];
  const reads = graphs.length > 0 && graphs.every((inputs) => readsArguments(kind, inputs, threshold ? null : event.among ?? []));
  return reads ? graphs.map((inputs) => ({ kind, inputs })) : [];
}

/**
 * Make one move of the choice panel. Picking reads only a graph of inputs, with every slot
 * empty; a slot takes an input by its place, and a graph of one input several (`severalPicked`);
 * Add is refused until it adds a graph, and so for a pick the model no longer has.
 * @param {Picker} picker @param {PickerEvent} event
 * @returns {Picker} `picker` itself where the panel does not take `event`
 */
export function movePicker(picker, event) {
  const to = GRAPH_PICKER.next(picker.state, event.type);
  if (to === null) return picker;
  switch (event.type) {
    case "open":
    case "back":
      return AT_KINDS;
    case "close":
      return CLOSED_PICKER;
    case "pick": {
      const { arity } = graphKind(event.kind);
      if (arity === 0 || picker.kind === event.kind) return picker;
      return Object.freeze({ state: to, kind: event.kind, picked: Object.freeze(Array(arity).fill("")), anchor: "" });
    }
    case "set": {
      const several = picksSeveral(picker.kind);
      if (!Number.isInteger(event.slot) || event.slot < 0 || event.slot >= (several ? 1 : picker.picked.length)) return picker;
      const picked = several ? severalPicked(picker, event) : picker.picked.map((name, i) => (i === event.slot ? event.input : name));
      // A Shift-click that found its range starts the next from the same anchor.
      const ranged = event.extend === "range" && picked.length > 1;
      const anchor = several && !ranged ? event.input : picker.anchor;
      if (anchor === picker.anchor && picked.length === picker.picked.length && picked.every((name, i) => name === picker.picked[i])) return picker;
      return Object.freeze({ ...picker, picked: Object.freeze(picked), anchor });
    }
    case "add":
      return pickerAdditions(picker, event).length === 0 || picker.state === "kinds" ? picker : AT_KINDS;
  }
}

/**
 * Whether an added graph's arguments are there to read: its inputs among the model's. A threshold
 * always is, and so is a split: a split column the rows lack is shown with Python's reason, so
 * the graph can be pointed at another column or removed.
 * @param {Readonly<AddedGraph>} graph @param {readonly string[]} inputs
 */
function readable(graph, inputs) {
  return GRAPH_ARGUMENTS[graph.kind].kind !== "columns" || graph.inputs.every((name) => inputs.includes(name));
}

/**
 * The graphs shown, by key, in list order: each group's offered defaults not hidden, then its
 * added graphs in the order added, those of a kind not offered or of an input the model lacks
 * left out but kept.
 * @param {GraphChoice} choice @param {readonly GraphKind[]} offered @param {readonly string[]} inputs
 * @returns {GraphKey[]}
 */
export function shownGraphs(choice, offered, inputs) {
  /** @type {GraphKey[]} */
  const keys = [];
  for (const group of GRAPH_GROUPS) {
    for (const entry of GRAPH_CATALOGUE) {
      const { kind } = entry;
      if (entry.group === group.key && isCheckReport(kind) && offered.includes(kind) && !choice.hidden.includes(kind)) keys.push(kind);
    }
    for (const graph of choice.added) {
      if (graphKind(graph.kind).group !== group.key || !offered.includes(graph.kind)) continue;
      if (readable(graph, inputs)) keys.push(keyOf(graph));
    }
  }
  return keys;
}

/**
 * Whether the choice holds the graph `key`, shown or not: a default it does not hide, or a graph
 * it has added, whatever inputs the model has now. A facet is held exactly while its parent is.
 * @param {GraphChoice} choice @param {GraphKey|import('../api/contracts.js').FacetKey} key
 */
export function holdsGraph(choice, key) {
  const facet = parseFacetKey(key);
  if (facet !== null) return holdsGraph(choice, facet.parent);
  return isCheckReport(key) ? !choice.hidden.includes(key) : choice.added.some((graph) => keyOf(graph) === key);
}

/**
 * Whether the view on screen is a graph's large view, a default's or an added graph's, whose
 * graph the choice no longer holds (`holdsGraph`): removed here or in another window, it gives
 * way to the overview.
 * @param {EditorState} state
 */
export function graphViewGone(state) {
  const view = state.view.activeView;
  return (isCheckReport(view) || isAddedGraphKey(view)) && !holdsGraph(state.view.graphChoice, view);
}

/**
 * The defaults the model offers that the choice hides, which Restore shows again.
 * @param {GraphChoice} choice @param {readonly GraphKind[]} offered @returns {CheckReport[]}
 */
export const hiddenDefaults = (choice, offered) => CHECK_REPORTS.filter((kind) => offered.includes(kind) && choice.hidden.includes(kind));

/**
 * Whether the choice holds a graph of a single kind (`GRAPH_ARGUMENTS`), which a second add
 * would be refused.
 * @param {GraphChoice} choice @param {GraphKind} kind
 */
export const holdsSingle = (choice, kind) => isAddedCheck(kind) && Boolean(GRAPH_ARGUMENTS[kind].single)
  && choice.added.some((graph) => graph.kind === kind);

/**
 * Whether the choice can add an offered graph of `entry`'s kind now: a default it hides; a single
 * kind it does not hold; a threshold; or a graph of inputs the model has enough inputs for.
 * @param {Readonly<GraphKindEntry>} entry @param {GraphChoice} choice @param {readonly string[]} inputs
 */
export function addableGraph(entry, choice, inputs) {
  const { kind } = entry;
  if (isCheckReport(kind)) return choice.hidden.includes(kind);
  if (holdsSingle(choice, kind)) return false;
  return GRAPH_ARGUMENTS[/** @type {AddedCheck} */ (kind)].kind !== "columns" || inputs.length >= entry.arity;
}

/**
 * Whether the choice panel has anything to give: a graph `addableGraph` can add, a hidden default
 * among them.
 * @param {GraphChoice} choice @param {readonly GraphKind[]} offered @param {readonly string[]} inputs
 */
export function canAddGraph(choice, offered, inputs) {
  return GRAPH_CATALOGUE.some((entry) => offered.includes(entry.kind) && addableGraph(entry, choice, inputs));
}

/** @typedef {Pick<Storage, 'getItem'|'setItem'>} ChoiceStorage */

/**
 * The value a stored text holds, or null where it does not parse.
 * @param {string|null} text @returns {unknown}
 */
export function parseStoredChoice(text) {
  if (text === null) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/**
 * The choice this browser keeps, from `storage` (localStorage when omitted): the defaults where
 * storage is blocked or holds nothing this page reads.
 * @param {ChoiceStorage} [storage] @returns {GraphChoice}
 */
export function loadGraphChoice(storage) {
  try {
    return normaliseGraphChoice(parseStoredChoice((storage ?? localStorage).getItem(GRAPH_CHOICE_KEY)));
  } catch {
    return DEFAULT_GRAPH_CHOICE;
  }
}

/**
 * Keep `choice` in `storage` (localStorage when omitted) where it is a change made here, writing
 * only what differs; a choice read from storage is never written back, so a window following
 * another's changes, whose events can come late, never sends an older one back. Where storage
 * refuses it, the choice lasts for the page.
 * @param {GraphChoice} choice @param {ChoiceStorage} [storage]
 */
export function saveGraphChoice(choice, storage) {
  if (choice.origin !== "local") return;
  try {
    const target = storage ?? localStorage;
    const text = stored(choice);
    if (target.getItem(GRAPH_CHOICE_KEY) !== text) target.setItem(GRAPH_CHOICE_KEY, text);
  } catch {
    // Blocked or full storage: the choice lasts for the page.
  }
}

/**
 * The evidence of the added graphs `choice` holds, and of their facets: a graph removed, or
 * pointed at other inputs, leaves its evidence and its facets' behind once no request for it is
 * out. While one is, its evidence stays until the request ends (state/store.js), so pointing the
 * graph back takes that answer.
 * @param {EditorState['request']['graphEvidence']} evidence @param {GraphChoice} choice
 */
function keptEvidence(evidence, choice) {
  const kept = Object.entries(evidence).filter(([key, held]) => holdsGraph(choice, /** @type {GraphKey} */ (key))
    || held?.status === "updating");
  return kept.length === Object.keys(evidence).length ? evidence : Object.fromEntries(kept);
}

/**
 * `state` with `choice` as its graph choice and only that choice's added graphs' evidence.
 * @param {EditorState} state @param {GraphChoice} choice @param {Picker} picker
 * @returns {EditorState}
 */
function withChoice(state, choice, picker) {
  if (choice === state.view.graphChoice && picker === state.view.picker) return state;
  const graphEvidence = keptEvidence(state.request.graphEvidence, choice);
  return {
    ...state,
    view: { ...state.view, graphChoice: choice, picker },
    request: graphEvidence === state.request.graphEvidence ? state.request : { ...state.request, graphEvidence },
  };
}

/**
 * The graph the view on screen, `view`, names once the choice moves from `before` to `after` by
 * `move`: the graph a retarget points it at; after a load, where the graph is gone and the
 * loaded choice holds, in its place, a graph of the same kind that `before` lacked, that graph,
 * since a retarget keeps the graph's place (another window's retarget arrives as a load);
 * else `view` itself.
 * @param {EditorState['view']['activeView']} view @param {GraphChoice} before @param {GraphChoice} after
 * @param {GraphMove} move @returns {EditorState['view']['activeView']}
 */
function followedView(view, before, after, move) {
  if (move.type === "retarget") {
    const graph = view === move.key ? parseGraphKey(move.key) : null;
    return graph === null ? view : graphKey(graph.kind, move.inputs);
  }
  if (move.type !== "load" || !isAddedGraphKey(view) || holdsGraph(after, view)) return view;
  const at = before.added.findIndex((graph) => keyOf(graph) === view);
  const moved = at < 0 ? undefined : after.added[at];
  if (moved === undefined || moved.kind !== before.added[at].kind || holdsGraph(before, keyOf(moved))) return view;
  return keyOf(moved);
}

/**
 * Make one move of the editor's graph choice (`chooseGraph`). The view on screen follows its
 * graph's retarget, made here or in another window, in the same update (`followedView`), so the
 * view never names a graph the choice lacks.
 * @param {EditorState} state @param {GraphMove} move @returns {EditorState} `state` where nothing moves
 */
export function withGraphChoice(state, move) {
  const next = withChoice(state, chooseGraph(state.view.graphChoice, move), state.view.picker);
  if (next === state) return next;
  const view = followedView(state.view.activeView, state.view.graphChoice, next.view.graphChoice, move);
  return view === state.view.activeView ? next : { ...next, view: { ...next.view, activeView: view } };
}

/**
 * Make one move of the editor's choice panel (`movePicker`); an Add it takes adds its graphs, in
 * list order, as one change, skipping any the choice holds already. An Add whose every graph the
 * choice refuses (each added already) is not taken, so the panel stays where it is.
 * @param {EditorState} state @param {PickerEvent} event @returns {EditorState} `state` where nothing moves
 */
export function withPicker(state, event) {
  const adds = pickerAdditions(state.view.picker, event);
  const choice = adds.reduce((held, graph) => chooseGraph(held, { type: "add", ...graph }), state.view.graphChoice);
  if (adds.length > 0 && choice === state.view.graphChoice) return state;
  return withChoice(state, choice, movePicker(state.view.picker, event));
}

/**
 * The graph view's starting fields: the choice as given (the defaults where none is) and the
 * panel closed.
 * @param {GraphChoice} [choice]
 * @returns {{graphChoice: GraphChoice, picker: Picker}}
 */
export const initialGraphView = (choice = DEFAULT_GRAPH_CHOICE) => ({ graphChoice: choice, picker: CLOSED_PICKER });
