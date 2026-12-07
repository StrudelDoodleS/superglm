// @ts-nocheck

import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import test from "node:test";

import {
  CHECK_REPORTS, canonicalThreshold, facetKey, graphKey, isAddedGraphKey, parseGraphKey, readsArguments
} from "../../src/superglm/editor/app/api/contracts.js";
import { createEditorActions } from "../../src/superglm/editor/app/state/actions.js";
import { assessEntry, assessGroups, openableView, tabOf } from "../../src/superglm/editor/app/state/assess.js";
import {
  ADDED_GRAPH,
  CHOICE_ORIGIN,
  CLOSED_PICKER,
  DEFAULT_GRAPH,
  DEFAULT_GRAPH_CHOICE,
  GRAPH_CATALOGUE,
  GRAPH_CHOICE_KEY,
  GRAPH_PICKER,
  canAddGraph,
  chooseGraph,
  graphLabel,
  graphViewGone,
  holdsGraph,
  loadGraphChoice,
  movePicker,
  saveGraphChoice,
  shownGraphs,
  withGraphChoice,
  withPicker,
} from "../../src/superglm/editor/app/state/graph_choice.js";
import { evidenceAt, selectCheckInputs, selectShownGraphs, selectVisibleEvidencePanels } from "../../src/superglm/editor/app/state/selectors.js";
import {
  beginEvidence, commitRemote, completeEvidence, createEditorStore, createInitialEditorState, failEvidence, patchView
} from "../../src/superglm/editor/app/state/store.js";
import { followGraphChoice } from "../../src/superglm/editor/app/views/window_sync.js";
import { neutralCopy } from "./neutral_copy.js";

const MAP = "check_residual_map";
const WORM = "check_worm";
const OFFERED = [...CHECK_REPORTS, MAP, WORM];
const INPUTS = ["age", "power", "region"];
const RETRY = { path: "/report", payload: {} };

/** A snapshot of a model offering every graph, with three inputs. */
function snapshot(revision = 0, inputs = INPUTS) {
  return {
    model_revision: revision, selected_term: "", terms: {}, selection: {}, undo_redo: { undo: null, redo: null },
    timeline: [], in_force_is_original: true, checks: OFFERED,
    check_inputs: inputs.map((name, i) => ({ name, kind: i === 2 ? "levels" : "number" })),
  };
}

/** A storage over a map, which counts its writes; `fail` makes every call throw. */
function memoryStorage(initial = {}, { fail = false } = {}) {
  const items = new Map(Object.entries(initial));
  const writes = [];
  return {
    items, writes,
    getItem: (key) => { if (fail) throw new Error("blocked"); return items.has(key) ? items.get(key) : null; },
    setItem: (key, value) => { if (fail) throw new Error("blocked"); writes.push(key); items.set(key, String(value)); },
  };
}

const added = (choice, kind, inputs) => chooseGraph(choice, { type: "add", kind, inputs });

test("a graph's key names its kind and inputs, and only a key graphKey writes parses", () => {
  for (const inputs of [["a:b", "c|d"], ["50%", "x y"], ["é", "ü"]]) {
    const key = graphKey(MAP, inputs);
    assert.deepEqual(parseGraphKey(key), { kind: MAP, inputs });
    assert.equal(isAddedGraphKey(key), true);
  }
  assert.equal(graphKey("check_qq", []), "check_qq");
  assert.deepEqual(parseGraphKey("check_qq"), { kind: "check_qq", inputs: [] });
  for (const key of ["check_qq:a", "check_residual_map:a", "check_residual_map:a|a", "check_residual_map:a|", "check_worm:a|b",
    "check_worm:", "check_worm:%61", "check_worm:%E0", "bogus:a", "check_residual_map", "", null, 4]) {
    assert.equal(parseGraphKey(key), null, String(key));
  }
});

test("the catalogue lists every graph once, with its group, inputs and neutral words", () => {
  assert.deepEqual(GRAPH_CATALOGUE.map((entry) => [entry.kind, entry.group, entry.arity, entry.byDefault]), [
    ["check_qq", "distribution", 0, true], ["check_pit", "distribution", 0, true],
    ["check_ae", "calibration", 0, true], ["check_mean", "calibration", 0, true],
    ["check_exceedance", "calibration", 1, false], ["check_calibration", "calibration", 0, true],
    ["check_threshold_calibration", "calibration", 0, false],
    ["check_residuals", "residuals", 0, true], [MAP, "residuals", 2, false], [WORM, "residuals", 1, false],
    ["check_compare", "compare", 0, false],
  ]);
  for (const entry of GRAPH_CATALOGUE) assert.equal(entry.axes.length, entry.arity, entry.kind);
  assert.deepEqual(neutralCopy(JSON.stringify(GRAPH_CATALOGUE)), []);
  assert.equal(graphLabel(MAP, ["age", "power"]), "Residual map · age × power");
  assert.equal(graphLabel(WORM, ["region"]), "Worm plot · region");
});

test("a default graph's table: every state and event, each move landing where it says", () => {
  assert.deepEqual([...DEFAULT_GRAPH.states], ["shown", "hidden"]);
  const into = { shown: () => DEFAULT_GRAPH_CHOICE, hidden: () => chooseGraph(DEFAULT_GRAPH_CHOICE, { type: "remove", key: "check_qq" }) };
  const send = {
    remove: (choice) => chooseGraph(choice, { type: "remove", key: "check_qq" }),
    restore: (choice) => chooseGraph(choice, { type: "restore" }),
    add: (choice) => chooseGraph(choice, { type: "add", kind: "check_qq" }),
  };
  const stateOf = (choice) => (choice.hidden.includes("check_qq") ? "hidden" : "shown");
  for (const state of DEFAULT_GRAPH.states) {
    for (const event of DEFAULT_GRAPH.events) {
      const before = into[state]();
      const after = send[event](before);
      const target = DEFAULT_GRAPH.next(state, event);
      assert.equal(stateOf(after), target ?? state, `${state} --${event}-->`);
      if (target === null) assert.equal(after, before, `${state} takes no ${event}`);
    }
  }
  // A default has no inputs to point elsewhere.
  assert.equal(chooseGraph(DEFAULT_GRAPH_CHOICE, { type: "retarget", key: "check_qq", inputs: ["age"] }), DEFAULT_GRAPH_CHOICE);
});

test("an added graph's table: every state and event, each move landing where it says", () => {
  assert.deepEqual([...ADDED_GRAPH.states], ["absent", "added"]);
  const key = graphKey(MAP, ["age", "power"]);
  const into = { absent: () => DEFAULT_GRAPH_CHOICE, added: () => added(DEFAULT_GRAPH_CHOICE, MAP, ["age", "power"]) };
  const send = {
    add: (choice) => added(choice, MAP, ["age", "power"]),
    remove: (choice) => chooseGraph(choice, { type: "remove", key }),
    retarget: (choice) => chooseGraph(choice, { type: "retarget", key, inputs: ["age", "region"] }),
  };
  const stateOf = (choice) => (choice.added.length > 0 ? "added" : "absent");
  for (const state of ADDED_GRAPH.states) {
    for (const event of ADDED_GRAPH.events) {
      const before = into[state]();
      const after = send[event](before);
      const target = ADDED_GRAPH.next(state, event);
      assert.equal(stateOf(after), target ?? state, `${state} --${event}-->`);
      if (target === null || (state === "added" && event === "add")) assert.equal(after, before, `${state} takes no ${event}`);
    }
  }
});

test("the choice panel's table: every state and event, each move landing where it says", () => {
  assert.deepEqual([...GRAPH_PICKER.states], ["closed", "kinds", "inputs"]);
  const open = movePicker(CLOSED_PICKER, { type: "open" });
  const into = {
    closed: () => CLOSED_PICKER,
    kinds: () => open,
    inputs: () => [{ type: "pick", kind: MAP }, { type: "set", slot: 0, input: "age" }, { type: "set", slot: 1, input: "power" }]
      .reduce(movePicker, open),
  };
  const send = {
    open: { type: "open" }, pick: { type: "pick", kind: MAP }, set: { type: "set", slot: 1, input: "region" },
    back: { type: "back" }, close: { type: "close" },
  };
  for (const state of GRAPH_PICKER.states) {
    for (const event of GRAPH_PICKER.events) {
      const before = into[state]();
      // Add reads a graph of no input from the list, and the picked inputs from a graph's.
      const message = event === "add" ? { type: "add", kind: state === "kinds" ? "check_qq" : undefined, among: INPUTS } : send[event];
      const after = movePicker(before, message);
      const target = GRAPH_PICKER.next(state, event);
      assert.equal(after.state, target ?? state, `${state} --${event}-->`);
      if (target === null) assert.equal(after, before, `${state} takes no ${event}`);
    }
  }
  assert.deepEqual(into.inputs().picked, ["age", "power"]);
});

test("Add waits for as many different inputs as the graph reads", () => {
  const map = movePicker(movePicker(CLOSED_PICKER, { type: "open" }), { type: "pick", kind: MAP });
  assert.deepEqual([map.state, map.kind, map.picked], ["inputs", MAP, ["", ""]]);
  const add = { type: "add", among: INPUTS };
  const one = movePicker(map, { type: "set", slot: 0, input: "age" });
  assert.equal(movePicker(one, add), one);
  const twice = movePicker(one, { type: "set", slot: 1, input: "age" });
  assert.equal(movePicker(twice, add), twice);
  const two = movePicker(twice, { type: "set", slot: 1, input: "power" });
  assert.equal(movePicker(two, add).state, "kinds");
  // A pick the model no longer has is refused, and so is an Add that names no inputs.
  assert.equal(movePicker(two, { type: "add", among: ["power", "region"] }), two);
  assert.equal(movePicker(two, { type: "add" }), two);
  // A slot the graph does not have takes nothing, and a graph of no input is never picked.
  assert.equal(movePicker(map, { type: "set", slot: 2, input: "age" }), map);
  const kinds = movePicker(CLOSED_PICKER, { type: "open" });
  assert.equal(movePicker(kinds, { type: "pick", kind: "check_qq" }), kinds);
  assert.equal(movePicker(kinds, { type: "add", kind: MAP }), kinds);
});

test("an Add adds the graph and keeps the choice open; Escape closes it with nothing added", () => {
  let state = createInitialEditorState(snapshot());
  for (const event of [{ type: "open" }, { type: "pick", kind: MAP }, { type: "set", slot: 0, input: "age" },
    { type: "set", slot: 1, input: "power" }, { type: "add", among: INPUTS }]) state = withPicker(state, event);
  assert.deepEqual(state.view.graphChoice.added, [{ kind: MAP, inputs: ["age", "power"] }]);
  assert.equal(state.view.picker.state, "kinds");
  const closed = withPicker(withPicker(state, { type: "pick", kind: WORM }), { type: "close" });
  assert.equal(closed.view.picker, CLOSED_PICKER);
  assert.equal(closed.view.graphChoice, state.view.graphChoice);
  // A hidden default is added back from the list.
  const hidden = withGraphChoice(state, { type: "remove", key: "check_pit" });
  assert.deepEqual(withPicker(hidden, { type: "add", kind: "check_pit" }).view.graphChoice.hidden, []);
});

test("an Add whose picked input has left the model adds nothing and keeps the inputs open", () => {
  let state = createInitialEditorState(snapshot());
  for (const event of [{ type: "open" }, { type: "pick", kind: WORM }, { type: "set", slot: 0, input: "region" }]) {
    state = withPicker(state, event);
  }
  // An Undo takes region out of the model while its pick is held.
  state = commitRemote(state, snapshot(1, ["age", "power"]));
  const among = selectCheckInputs(state).map((input) => input.name);
  const after = withPicker(state, { type: "add", among });
  assert.equal(after, state);
  assert.equal(after.view.picker.state, "inputs");
  assert.deepEqual(after.view.graphChoice.added, []);
});

const FOUR = ["a", "b", "c", "d"];
/** A set of `input` in the first slot, the inputs in list order, with `extend` where given. */
const setOne = (input, extend) => ({ type: "set", slot: 0, input, among: FOUR, ...(extend ? { extend } : {}) });

test("a worm plot picks several inputs: Shift a range from the last click without Shift, Ctrl or Cmd one more or one fewer", () => {
  const worm = movePicker(movePicker(CLOSED_PICKER, { type: "open" }), { type: "pick", kind: WORM });
  assert.deepEqual([worm.picked, worm.anchor], [[""], ""]);
  const b = movePicker(worm, setOne("b"));
  assert.deepEqual([b.picked, b.anchor], [["b"], "b"]);
  const bToD = movePicker(b, setOne("d", "range"));
  assert.deepEqual([bToD.picked, bToD.anchor], [["b", "c", "d"], "b"]);
  // A second Shift-click ranges from the same anchor, upward too.
  assert.deepEqual(movePicker(bToD, setOne("a", "range")).picked, ["a", "b"]);
  // Ctrl or Cmd adds one in list order, or removes one, and moves the anchor to it.
  const plusA = movePicker(bToD, setOne("a", "toggle"));
  assert.deepEqual([plusA.picked, plusA.anchor], [["a", "b", "c", "d"], "a"]);
  const lessC = movePicker(plusA, setOne("c", "toggle"));
  assert.deepEqual([lessC.picked, lessC.anchor], [["a", "b", "d"], "c"]);
  assert.deepEqual(movePicker(lessC, setOne("d", "range")).picked, ["c", "d"]);
  // A plain click picks one alone; the last one let go leaves none, and Add then waits.
  assert.deepEqual(movePicker(lessC, setOne("b")).picked, ["b"]);
  const none = movePicker(b, setOne("b", "toggle"));
  assert.deepEqual(none.picked, [""]);
  assert.equal(movePicker(none, { type: "add", among: FOUR }), none);
  // A Shift-click before any click, or from an anchor no longer listed, picks one alone.
  assert.deepEqual(movePicker(worm, setOne("c", "range")).picked, ["c"]);
  assert.deepEqual(movePicker(b, { ...setOne("d", "range"), among: ["c", "d"] }).picked, ["d"]);
  // The one list is the only slot.
  assert.equal(movePicker(bToD, { type: "set", slot: 1, input: "a" }), bToD);
  assert.equal(movePicker(bToD, setOne("d", "range")), bToD);
});

test("Add adds a worm plot per input picked, in list order, as one change, skipping one already added", () => {
  let state = withGraphChoice(createInitialEditorState(snapshot()), { type: "add", kind: WORM, inputs: ["power"] });
  for (const event of [{ type: "open" }, { type: "pick", kind: WORM }, { type: "set", slot: 0, input: "region", among: INPUTS },
    { type: "set", slot: 0, input: "age", extend: "range", among: INPUTS }]) state = withPicker(state, event);
  assert.deepEqual(state.view.picker.picked, INPUTS);
  const after = withPicker(state, { type: "add", among: INPUTS });
  assert.deepEqual(after.view.graphChoice.added.map((graph) => graph.inputs[0]), ["power", "age", "region"]);
  assert.ok(after.view.graphChoice.added.every((graph) => graph.kind === WORM));
  assert.equal(after.view.picker.state, "kinds");
  // Every one added already: Add is refused and the inputs stay open.
  const again = [{ type: "pick", kind: WORM }, { type: "set", slot: 0, input: "age", among: INPUTS },
    { type: "set", slot: 0, input: "power", extend: "toggle", among: INPUTS }].reduce(withPicker, after);
  assert.equal(withPicker(again, { type: "add", among: INPUTS }), again);
  // One picked input has left the model: nothing is added.
  assert.equal(withPicker(state, { type: "add", among: ["age", "power"] }), state);
});

test("a graph of two inputs, and a threshold, take one per slot: Shift, Ctrl and Cmd act as a plain click", () => {
  const open = movePicker(CLOSED_PICKER, { type: "open" });
  const map = [{ type: "pick", kind: MAP }, { type: "set", slot: 0, input: "age", among: INPUTS },
    { type: "set", slot: 1, input: "region", extend: "range", among: INPUTS }].reduce(movePicker, open);
  assert.deepEqual([map.picked, map.anchor], [["age", "region"], ""]);
  const toggled = movePicker(map, { type: "set", slot: 0, input: "power", extend: "toggle", among: INPUTS });
  assert.deepEqual(toggled.picked, ["power", "region"]);
  assert.deepEqual(movePicker(toggled, { type: "add", among: INPUTS }).state, "kinds");
  const threshold = [{ type: "pick", kind: "check_exceedance" }, { type: "set", slot: 0, input: "100", extend: "toggle", among: INPUTS },
    { type: "set", slot: 0, input: "250", extend: "range", among: INPUTS }].reduce(movePicker, open);
  assert.deepEqual(threshold.picked, ["250"]);
});

test("removing and adding again gives back the choice; a retarget keeps the graph's place", () => {
  const three = [[MAP, ["age", "power"]], [WORM, ["region"]], [MAP, ["power", "region"]]]
    .reduce((choice, [kind, inputs]) => added(choice, kind, inputs), DEFAULT_GRAPH_CHOICE);
  const removed = chooseGraph(three, { type: "remove", key: graphKey(WORM, ["region"]) });
  assert.deepEqual(removed.added.map((g) => g.kind), [MAP, MAP]);
  const back = added(removed, WORM, ["region"]);
  assert.deepEqual(back.added.map((g) => graphKey(g.kind, g.inputs)).sort(), three.added.map((g) => graphKey(g.kind, g.inputs)).sort());
  const moved = chooseGraph(three, { type: "retarget", key: graphKey(WORM, ["region"]), inputs: ["age"] });
  assert.deepEqual(moved.added.map((g) => graphKey(g.kind, g.inputs)),
    [graphKey(MAP, ["age", "power"]), graphKey(WORM, ["age"]), graphKey(MAP, ["power", "region"])]);
  // Onto a pair already added, or inputs the graph cannot read, a retarget is refused.
  for (const inputs of [["power", "region"], ["age"], ["age", "age"], ["age", ""]]) {
    assert.equal(chooseGraph(three, { type: "retarget", key: graphKey(MAP, ["age", "power"]), inputs }), three, inputs.join());
  }
  // Restore shows every hidden default, and with none hidden changes nothing.
  const hidden = ["check_qq", "check_ae"].reduce((c, key) => chooseGraph(c, { type: "remove", key }), three);
  assert.deepEqual(chooseGraph(hidden, { type: "restore" }).hidden, []);
  assert.equal(chooseGraph(three, { type: "restore" }), three);
});

test("storage that throws, a bad version or an unknown kind loads the defaults, keeping valid entries", () => {
  assert.equal(loadGraphChoice(memoryStorage({}, { fail: true })), DEFAULT_GRAPH_CHOICE);
  assert.equal(loadGraphChoice(memoryStorage()), DEFAULT_GRAPH_CHOICE);
  for (const text of ["{", "null", "[]", JSON.stringify({ version: 2, hidden: ["check_qq"], added: [] })]) {
    assert.equal(loadGraphChoice(memoryStorage({ [GRAPH_CHOICE_KEY]: text })), DEFAULT_GRAPH_CHOICE, text);
  }
  const stored = {
    version: 1,
    hidden: ["check_qq", "check_bogus", "check_qq", MAP],
    added: [{ kind: MAP, inputs: ["age", "power"] }, { kind: "check_bogus", inputs: ["age"] }, { kind: WORM, inputs: ["a", "b"] },
      { kind: MAP, inputs: ["age", "power"] }, { kind: WORM, inputs: ["region"] }, null, "x", { kind: MAP, inputs: ["age", 3] }],
  };
  const choice = loadGraphChoice(memoryStorage({ [GRAPH_CHOICE_KEY]: JSON.stringify(stored) }));
  assert.deepEqual(choice, {
    version: 1, hidden: ["check_qq"], added: [{ kind: MAP, inputs: ["age", "power"] }, { kind: WORM, inputs: ["region"] }], origin: "stored",
  });
});

test("the choice is kept in this browser, written only when it changes, and blocked storage never throws", () => {
  const storage = memoryStorage();
  const choice = added(DEFAULT_GRAPH_CHOICE, MAP, ["age", "power"]);
  saveGraphChoice(choice, storage);
  saveGraphChoice(chooseGraph(choice, { type: "restore" }), storage);
  assert.deepEqual(storage.writes, [GRAPH_CHOICE_KEY]);
  assert.deepEqual(loadGraphChoice(storage), { ...choice, origin: "stored" });
  assert.doesNotThrow(() => saveGraphChoice(choice, memoryStorage({}, { fail: true })));
  // A load of what is already held moves nothing.
  assert.equal(chooseGraph(choice, { type: "load", value: JSON.parse(storage.items.get(GRAPH_CHOICE_KEY)) }), choice);
});

test("an added graph whose input the model lacks is hidden, kept, and shown again when it returns", () => {
  const choice = added(added(chooseGraph(DEFAULT_GRAPH_CHOICE, { type: "remove", key: "check_pit" }), MAP, ["age", "power"]), WORM, ["region"]);
  const map = graphKey(MAP, ["age", "power"]);
  const worm = graphKey(WORM, ["region"]);
  assert.deepEqual(shownGraphs(choice, OFFERED, INPUTS),
    ["check_qq", "check_ae", "check_mean", "check_calibration", "check_residuals", map, worm]);
  assert.deepEqual(shownGraphs(choice, OFFERED, ["age", "region"]),
    ["check_qq", "check_ae", "check_mean", "check_calibration", "check_residuals", worm]);
  assert.deepEqual(shownGraphs(choice, OFFERED, INPUTS).includes(map), true);
  // A kind the model does not offer shows nothing of it.
  assert.deepEqual(shownGraphs(choice, ["check_qq", WORM], INPUTS), ["check_qq", worm]);
  assert.deepEqual(shownGraphs(choice, [], INPUTS), []);
  // "+" is offered while a graph of inputs fits the model's inputs, or a default is hidden.
  assert.equal(canAddGraph(DEFAULT_GRAPH_CHOICE, OFFERED, INPUTS), true);
  assert.equal(canAddGraph(DEFAULT_GRAPH_CHOICE, CHECK_REPORTS, INPUTS), false);
  assert.equal(canAddGraph(choice, CHECK_REPORTS, []), true);
  assert.equal(canAddGraph(DEFAULT_GRAPH_CHOICE, [], []), false);
});

test("the choice holds an added graph whose input the model lacks, so its view can remove it", () => {
  const choice = added(chooseGraph(DEFAULT_GRAPH_CHOICE, { type: "remove", key: "check_pit" }), MAP, ["age", "power"]);
  const map = graphKey(MAP, ["age", "power"]);
  assert.equal(shownGraphs(choice, OFFERED, ["age", "region"]).includes(map), false);
  assert.equal(holdsGraph(choice, map), true);
  assert.equal(holdsGraph(chooseGraph(choice, { type: "remove", key: map }), map), false);
  assert.equal(holdsGraph(choice, graphKey(WORM, ["age"])), false);
  // A default is held until it is removed.
  assert.equal(holdsGraph(choice, "check_qq"), true);
  assert.equal(holdsGraph(choice, "check_pit"), false);
});

test("the list's groups carry each shown graph under its own, by name", () => {
  const choice = added(DEFAULT_GRAPH_CHOICE, MAP, ["age", "power"]);
  const groups = assessGroups(choice, OFFERED, INPUTS);
  assert.deepEqual(groups.map((g) => [g.key, g.entries.map((e) => e.label)]), [
    ["reports", ["Validation", "Cross-validation", "Final fit", "Smoothing search"]],
    ["distribution", ["Q-Q plot", "PIT histogram"]],
    ["calibration", ["Actual over expected", "Mean reliability", "Quantile calibration"]],
    ["residuals", ["Residuals by input", "Residual map · age × power"]],
    ["compare", []],
  ]);
  const key = graphKey(MAP, ["age", "power"]);
  assert.deepEqual([assessEntry(key)?.label, tabOf(key), openableView(key, { assessWindow: true })],
    ["Residual map · age × power", "assess", key]);
});

test("the overview asks an added graph after the defaults; its own view asks it alone", () => {
  let state = createInitialEditorState(snapshot());
  state = withGraphChoice(state, { type: "add", kind: WORM, inputs: ["region"] });
  state = patchView(state, { activeView: "assess" });
  const worm = graphKey(WORM, ["region"]);
  assert.deepEqual(selectVisibleEvidencePanels(state).slice(-3), ["check_calibration", "check_qq", worm]);
  assert.equal(selectShownGraphs(state), selectShownGraphs({ ...state }));
  assert.deepEqual(selectVisibleEvidencePanels(patchView(state, { activeView: worm })), [worm]);
});

test("an added graph's evidence is made on its first ask, lapses with the model, and goes with the graph", () => {
  const key = graphKey(MAP, ["age", "power"]);
  let state = createInitialEditorState(snapshot());
  // A graph the choice does not hold takes no evidence.
  assert.equal(beginEvidence(state, key, 0, 1, RETRY), state);
  state = withGraphChoice(state, { type: "add", kind: MAP, inputs: ["age", "power"] });
  assert.equal(evidenceAt(state, key).status, "idle");
  state = completeEvidence(beginEvidence(state, key, 0, 1, RETRY), key, 0, 1, { report: MAP });
  assert.equal(evidenceAt(state, key).status, "current");
  const next = commitRemote(state, snapshot(1));
  assert.equal(evidenceAt(next, key).status, "stale");
  const removed = withGraphChoice(next, { type: "remove", key });
  assert.deepEqual(removed.request.graphEvidence, {});
  assert.equal(evidenceAt(removed, key).status, "idle");
});

test("the report queue asks an added graph by its kind and inputs, and skips one removed meanwhile", async () => {
  const sent = [];
  const replies = [];
  const client = {
    postJSON: (_path, body) => {
      sent.push(body);
      return new Promise((resolve) => replies.push(() => resolve({ report: body.report, model_revision: 0, request_sequence: body.request_sequence })));
    },
    getState: async () => snapshot(),
  };
  const store = createEditorStore(withGraphChoice(withGraphChoice(createInitialEditorState(snapshot()),
    { type: "add", kind: WORM, inputs: ["region"] }), { type: "add", kind: MAP, inputs: ["age", "power"] }));
  const actions = createEditorActions({ store, client });
  const worm = graphKey(WORM, ["region"]);
  const map = graphKey(MAP, ["age", "power"]);
  actions.scheduleReports([worm, map], { immediate: true });
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(sent.map((body) => [body.report, body.inputs]), [[WORM, ["region"]]]);
  store.update((state) => withGraphChoice(state, { type: "remove", key: map }));
  replies.shift()();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(sent.length, 1);
  assert.equal(evidenceAt(store.getState(), worm).status, "current");
});

test("a retarget of the graph on screen moves the view in the same update, and asks the new graph at once", async () => {
  const sent = [];
  const client = {
    postJSON: (_path, body) => { sent.push(body); return new Promise(() => {}); },
    getState: async () => snapshot(),
  };
  const worm = graphKey(WORM, ["region"]);
  const store = createEditorStore(patchView(withGraphChoice(createInitialEditorState(snapshot()),
    { type: "add", kind: WORM, inputs: ["region"] }), { activeView: worm }));
  const actions = createEditorActions({ store, client });
  // No subscriber ever sees the view on a graph the choice lacks, so nothing sends it to the overview.
  const views = [];
  store.subscribe((state) => state.view.activeView, (view) => {
    const held = store.getState().view.graphChoice.added.some((graph) => graphKey(graph.kind, graph.inputs) === view);
    views.push([view, held]);
  });
  store.update((state) => withGraphChoice(state, { type: "retarget", key: worm, inputs: ["age"] }));
  const moved = graphKey(WORM, ["age"]);
  assert.deepEqual(views, [[moved, true]]);
  // A retarget of a graph not on screen leaves the view where it is.
  const map = withGraphChoice(store.getState(), { type: "add", kind: MAP, inputs: ["age", "power"] });
  const elsewhere = withGraphChoice(map, { type: "retarget", key: graphKey(MAP, ["age", "power"]), inputs: ["power", "region"] });
  assert.equal(elsewhere.view.activeView, moved);
  // Opening it asks the graph the page now shows.
  actions.askVisibleReports();
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(sent.map((body) => [body.report, body.inputs]), [[WORM, ["age"]]]);
});

test("an added graph on screen whose last ask failed is asked again at once, as a default check is", async () => {
  const sent = [];
  const client = {
    postJSON: async (_path, body) => {
      sent.push(body);
      return { report: body.report, model_revision: 0, request_sequence: body.request_sequence };
    },
    getState: async () => snapshot(),
  };
  const worm = graphKey(WORM, ["region"]);
  let state = withGraphChoice(createInitialEditorState(snapshot()), { type: "add", kind: WORM, inputs: ["region"] });
  for (const key of ["check_qq", worm]) state = failEvidence(beginEvidence(state, key, 0, 1, RETRY), key, 0, 1, "Python was busy.");
  const store = createEditorStore(state);
  const actions = createEditorActions({ store, client });
  for (const view of ["check_qq", worm]) {
    store.update((next) => patchView(next, { activeView: view }));
    actions.askVisibleReports();
    await new Promise((resolve) => setImmediate(resolve));
  }
  assert.deepEqual(sent.map((body) => body.report), ["check_qq", WORM]);
});

test("after an edit, an added graph on screen is asked as a default check is: a failed one too, and after the debounce", async () => {
  const sent = [];
  const client = {
    postJSON: async (_path, body) => {
      sent.push(body);
      return { report: body.report, model_revision: 0, request_sequence: body.request_sequence };
    },
    getState: async () => snapshot(),
  };
  const timers = [];
  const worm = graphKey(WORM, ["region"]);
  let state = withGraphChoice(createInitialEditorState(snapshot()), { type: "add", kind: WORM, inputs: ["region"] });
  for (const key of ["check_qq", worm]) state = failEvidence(beginEvidence(state, key, 0, 1, RETRY), key, 0, 1, "Python was busy.");
  const store = createEditorStore(state);
  const actions = createEditorActions({ store, client, setTimer: (fn) => timers.push(fn), clearTimer: () => {} });
  // An Undo of a waiting change asks only what is stale, at once.
  for (const view of ["check_qq", worm]) {
    store.update((next) => patchView(next, { activeView: view }));
    actions.askVisibleReports({ onlyStale: true });
    await new Promise((resolve) => setImmediate(resolve));
  }
  assert.deepEqual(sent.map((body) => body.report), ["check_qq", WORM]);
  // An edit asks after the shared debounce.
  store.update((next) => failEvidence(beginEvidence(next, worm, 0, 2, RETRY), worm, 0, 2, "Python was busy."));
  actions.askVisibleReports({ immediate: false });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(sent.length, 2);
  assert.equal(timers.length, 1);
  timers[0]();
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(sent.map((body) => body.report), ["check_qq", WORM, WORM]);
});

test("another window's choice is followed through the storage event on its key alone", () => {
  const listeners = new Map();
  const target = { addEventListener: (type, fn) => listeners.set(type, fn), removeEventListener: (type) => listeners.delete(type) };
  const heard = [];
  const storage = memoryStorage();
  const stop = followGraphChoice(target, (value) => heard.push(value), storage);
  // Another window's write, as the browser delivers it: storage holds the value, then the event comes.
  const write = (key, newValue) => {
    if (key === null) storage.items.clear();
    else storage.items.set(key, newValue);
    listeners.get("storage")({ key, newValue });
  };
  const value = { version: 1, hidden: ["check_qq"], added: [] };
  write(GRAPH_CHOICE_KEY, JSON.stringify(value));
  write("superglm.editor.settings", "{}");
  write(GRAPH_CHOICE_KEY, "{");
  write(null, null);
  assert.deepEqual(heard, [value, null, null]);
  assert.deepEqual(chooseGraph(DEFAULT_GRAPH_CHOICE, { type: "load", value: heard[0] }).hidden, ["check_qq"]);
  stop();
  assert.equal(listeners.has("storage"), false);
});

test("the choice's origin table: a load's choice is from storage, every other move's made here", () => {
  assert.deepEqual([...CHOICE_ORIGIN.states], ["stored", "local"]);
  const into = { stored: () => DEFAULT_GRAPH_CHOICE, local: () => added(DEFAULT_GRAPH_CHOICE, MAP, ["age", "power"]) };
  const send = {
    load: (choice) => chooseGraph(choice, { type: "load", value: { version: 1, hidden: ["check_pit"], added: [] } }),
    change: (choice) => chooseGraph(choice, { type: "remove", key: "check_qq" }),
  };
  for (const state of CHOICE_ORIGIN.states) {
    for (const event of CHOICE_ORIGIN.events) {
      assert.equal(send[event](into[state]()).origin, CHOICE_ORIGIN.next(state, event), `${state} --${event}-->`);
    }
  }
  const storage = memoryStorage();
  saveGraphChoice(send.load(DEFAULT_GRAPH_CHOICE), storage);
  assert.deepEqual(storage.writes, []);
});

test("two windows whose storage events come late settle on the last choice, with nothing echoed", () => {
  // One storage between two windows, each with the editor's store and its subscription; a write
  // queues a storage event for the other window alone, delivered first in, first out.
  const items = new Map();
  const writes = [];
  const queue = [];
  const windows = ["opener", "assess"].map((name) => ({ name, store: createEditorStore(createInitialEditorState(snapshot())) }));
  for (const self of windows) {
    const other = windows.find((each) => each !== self);
    const storage = {
      getItem: (key) => (items.has(key) ? items.get(key) : null),
      setItem: (key, value) => {
        writes.push(self.name);
        items.set(key, value);
        queue.push(() => other.store.update((state) => withGraphChoice(state, { type: "load", value: JSON.parse(value) })));
      },
    };
    self.store.subscribe((state) => state.view.graphChoice, (choice) => saveGraphChoice(choice, storage));
  }
  const [opener, assess] = windows;
  for (const key of ["check_qq", "check_pit"]) opener.store.update((state) => withGraphChoice(state, { type: "remove", key }));
  let delivered = 0;
  while (queue.length > 0 && delivered < 50) {
    queue.shift()();
    delivered += 1;
  }
  assert.equal(queue.length, 0, "the storage events stop");
  assert.deepEqual(writes, ["opener", "opener"]);
  for (const { name, store } of windows) assert.deepEqual(store.getState().view.graphChoice.hidden, ["check_qq", "check_pit"], name);
  assert.deepEqual(JSON.parse(items.get(GRAPH_CHOICE_KEY)).hidden, ["check_qq", "check_pit"]);
  assert.equal(assess.store.getState().view.graphChoice.origin, "stored");
});

test("two windows that each change the choice before hearing the other settle on the last one written", () => {
  // One storage between two windows, each following the other through followGraphChoice; a write
  // queues a storage event carrying the value written for the other window alone, delivered first
  // in, first out, after both windows have changed the choice.
  const items = new Map();
  const queue = [];
  const windows = ["opener", "assess"].map((name) => {
    const listeners = new Map();
    const target = { addEventListener: (type, fn) => listeners.set(type, fn), removeEventListener: (type) => listeners.delete(type) };
    return { name, listeners, target, store: createEditorStore(createInitialEditorState(snapshot())) };
  });
  const storage = { getItem: (key) => (items.has(key) ? items.get(key) : null) };
  for (const self of windows) {
    const other = windows.find((each) => each !== self);
    const writer = {
      getItem: storage.getItem,
      setItem: (key, newValue) => {
        items.set(key, newValue);
        queue.push(() => other.listeners.get("storage")({ key, newValue }));
      },
    };
    self.store.subscribe((state) => state.view.graphChoice, (choice) => saveGraphChoice(choice, writer));
    followGraphChoice(self.target, (value) => self.store.update((state) => withGraphChoice(state, { type: "load", value })), storage);
  }
  const [opener, assess] = windows;
  opener.store.update((state) => withGraphChoice(state, { type: "remove", key: "check_qq" }));
  assess.store.update((state) => withGraphChoice(state, { type: "remove", key: "check_pit" }));
  let delivered = 0;
  while (queue.length > 0 && delivered < 50) {
    queue.shift()();
    delivered += 1;
  }
  assert.equal(queue.length, 0, "the storage events stop");
  assert.deepEqual(JSON.parse(items.get(GRAPH_CHOICE_KEY)).hidden, ["check_pit"]);
  for (const { name, store } of windows) assert.deepEqual(store.getState().view.graphChoice.hidden, ["check_pit"], name);
});

test("a graph removed in the main window takes an Assess window open on it back to the overview", () => {
  // The Assess window as main.js wires it: its store, its fall-back to the overview, and
  // followGraphChoice over the storage the main window writes.
  const listeners = new Map();
  const target = { addEventListener: (type, fn) => listeners.set(type, fn), removeEventListener: (type) => listeners.delete(type) };
  const storage = memoryStorage();
  const popup = createEditorStore(patchView(createInitialEditorState(snapshot()), { activeView: "check_qq" }));
  popup.subscribe(graphViewGone, (gone) => {
    if (gone) popup.update((state) => patchView(state, { activeView: "assess" }));
  });
  followGraphChoice(target, (value) => popup.update((state) => withGraphChoice(state, { type: "load", value })), storage);
  const main = createEditorStore(createInitialEditorState(snapshot()));
  main.subscribe((state) => state.view.graphChoice, (choice) => saveGraphChoice(choice, storage));
  const remove = (key) => {
    main.update((state) => withGraphChoice(state, { type: "remove", key }));
    listeners.get("storage")({ key: GRAPH_CHOICE_KEY, newValue: storage.items.get(GRAPH_CHOICE_KEY) });
  };
  // Another graph removed leaves Q-Q's view open; Q-Q removed takes it back to the overview.
  remove("check_pit");
  assert.deepEqual([popup.getState().view.activeView, selectVisibleEvidencePanels(popup.getState())], ["check_qq", ["check_qq"]]);
  remove("check_qq");
  assert.equal(popup.getState().view.activeView, "assess");
  assert.equal(selectVisibleEvidencePanels(popup.getState()).includes("check_qq"), false);
});

/** Every editor module's source, by its path under app/. */
function appSources(dir = new URL("../../src/superglm/editor/app/", import.meta.url), prefix = "") {
  return readdirSync(dir).flatMap((name) => {
    const url = new URL(name, dir);
    if (statSync(url).isDirectory()) return appSources(new URL(`${name}/`, dir), `${prefix}${name}/`);
    return name.endsWith(".js") ? [[`${prefix}${name}`, readFileSync(url, "utf8")]] : [];
  });
}

test("one writer: only state/graph_choice.js writes the choice and the panel, and only it and the store an added graph's evidence", () => {
  const writes = /\b(?:graphChoice|picker)\s*:(?!:)|\.(?:graphChoice|picker)\s*=(?!=)/;
  const evidence = /\bgraphEvidence\s*:|\.graphEvidence\s*=(?!=)|\.graphEvidence\[[^\]]+\]\s*=(?!=)/;
  const sources = appSources();
  assert.ok(sources.length > 50);
  for (const [path, source] of sources) {
    const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, "");
    if (path !== "state/graph_choice.js") assert.doesNotMatch(code, writes, path);
    if (path !== "state/graph_choice.js" && path !== "state/store.js") assert.doesNotMatch(code, evidence, path);
  }
});

const EXCEED = "check_exceedance";
const COMPARE = "check_compare";

test("an added check's key round-trips its arguments: thresholds in canonical text, a split, or none", () => {
  for (const [kind, args] of [[EXCEED, ["0.30000000000000004"]], [EXCEED, ["1e+21"]], [EXCEED, ["-25000"]],
    [COMPARE, []], [COMPARE, ["year"]], [COMPARE, ["a:b|c"]], [WORM, ["x:y"]]]) {
    const key = graphKey(kind, args);
    assert.deepEqual(parseGraphKey(key), { kind, inputs: args }, key);
    assert.equal(isAddedGraphKey(key), true, key);
  }
  assert.equal(graphKey(COMPARE, []), "check_compare:");
  assert.equal(graphKey(COMPARE, ["year"]), "check_compare:year");
  assert.equal(graphKey(EXCEED, [canonicalThreshold(-0)]), "check_exceedance:0");
  // -0, a threshold not in its shortest text, none, two, or a split given twice is no key.
  for (const key of ["check_exceedance:-0", "check_exceedance:25000.0", "check_exceedance:1e21", "check_exceedance:",
    "check_exceedance:1|2", "check_exceedance:Infinity", "check_exceedance:abc", "check_compare:a|b", "check_compare:%79ear"]) {
    assert.equal(parseGraphKey(key), null, key);
  }
});

test("a threshold's canonical text is the shortest that reads back, with spaces and grouping commas dropped", () => {
  assert.deepEqual(["25,000", " 25000 ", "2.5e4", "0.1", "-0", "1e21", 0.30000000000000004, -0].map(canonicalThreshold),
    ["25000", "25000", "25000", "0.1", "0", "1e+21", "0.30000000000000004", "0"]);
  for (const text of ["", "  ", "abc", "Infinity", "NaN", "1e400", null, true]) assert.equal(canonicalThreshold(text), null, String(text));
});

test("readsArguments per kind: columns distinct and among the inputs, a threshold canonical, a split none or one", () => {
  assert.equal(readsArguments(MAP, ["age", "power"], INPUTS), true);
  assert.equal(readsArguments(MAP, ["age", "age"], INPUTS), false);
  assert.equal(readsArguments(MAP, ["age", "gone"], INPUTS), false);
  assert.equal(readsArguments(MAP, ["age", "gone"]), true);
  assert.equal(readsArguments(WORM, [], INPUTS), false);
  assert.equal(readsArguments(EXCEED, ["25000"]), true);
  for (const args of [[], ["25,000"], ["25000.0"], ["x"], ["1", "2"]]) assert.equal(readsArguments(EXCEED, args), false, String(args));
  assert.equal(readsArguments(COMPARE, []), true);
  assert.equal(readsArguments(COMPARE, ["anything the rows hold"]), true);
  assert.equal(readsArguments(COMPARE, ["year", "channel"]), false);
  assert.equal(readsArguments(COMPARE, [""]), false);
});

test("a retargeted threshold keeps its place; a single kind refuses a second add whatever its split", () => {
  const two = added(added(DEFAULT_GRAPH_CHOICE, EXCEED, ["25000"]), EXCEED, ["5000"]);
  const at = graphKey(EXCEED, ["25000"]);
  const moved = chooseGraph(two, { type: "retarget", key: at, inputs: ["10000"] });
  assert.deepEqual(moved.added.map((g) => g.inputs[0]), ["10000", "5000"]);
  // Not onto the other threshold, nor onto text that is no canonical number.
  assert.equal(chooseGraph(two, { type: "retarget", key: at, inputs: ["5000"] }), two);
  assert.equal(chooseGraph(two, { type: "retarget", key: at, inputs: ["10,000"] }), two);
  const once = added(DEFAULT_GRAPH_CHOICE, COMPARE, []);
  assert.equal(added(once, COMPARE, []), once);
  assert.equal(added(once, COMPARE, ["year"]), once);
  const split = chooseGraph(once, { type: "retarget", key: graphKey(COMPARE, []), inputs: ["year"] });
  assert.deepEqual(split.added, [{ kind: COMPARE, inputs: ["year"] }]);
  assert.deepEqual(chooseGraph(split, { type: "retarget", key: graphKey(COMPARE, ["year"]), inputs: [] }).added, [{ kind: COMPARE, inputs: [] }]);
  // Storage holding two of a single kind loads the first.
  const loaded = chooseGraph(DEFAULT_GRAPH_CHOICE, { type: "load", value: { version: 1, hidden: [], added: [
    { kind: COMPARE, inputs: ["year"] }, { kind: COMPARE, inputs: [] }, { kind: EXCEED, inputs: ["25,000"] }] } });
  assert.deepEqual(loaded.added, [{ kind: COMPARE, inputs: ["year"] }]);
});

test("a retarget of the threshold on screen moves the view with it in the one update", () => {
  let state = createInitialEditorState(snapshot());
  state = withGraphChoice(state, { type: "add", kind: EXCEED, inputs: ["25000"] });
  const at = graphKey(EXCEED, ["25000"]);
  state = patchView(state, { activeView: at });
  const next = withGraphChoice(state, { type: "retarget", key: at, inputs: ["10000"] });
  assert.equal(next.view.activeView, graphKey(EXCEED, ["10000"]));
  assert.equal(holdsGraph(next.view.graphChoice, next.view.activeView), true);
});

test("an Edit against fit whose split the rows lack still shows, to say so and take another; a threshold always shows", () => {
  const offered = [...OFFERED, EXCEED, COMPARE];
  const choice = added(added(DEFAULT_GRAPH_CHOICE, COMPARE, ["year"]), EXCEED, ["25000"]);
  const compare = graphKey(COMPARE, ["year"]);
  // The choice is kept per browser, so another book's rows may lack the split: the graph still
  // shows, with Python's reason, and its header's split select takes another column.
  assert.equal(shownGraphs(choice, offered, INPUTS).includes(compare), true);
  assert.equal(shownGraphs(choice, offered, INPUTS).includes(graphKey(EXCEED, ["25000"])), true);
  assert.equal(holdsGraph(choice, compare), true);
  assert.equal(shownGraphs(added(DEFAULT_GRAPH_CHOICE, COMPARE, []), offered, []).includes("check_compare:"), true);
  // The new kinds sit in their groups: Exceedance reliability under Calibration, Edit against fit under Compare.
  assert.deepEqual(assessGroups(choice, offered, INPUTS).slice(2).map((g) => [g.key, g.entries.map((e) => e.label)]), [
    ["calibration", ["Actual over expected", "Mean reliability", "Quantile calibration", "Exceedance reliability · at least 25,000"]],
    ["residuals", ["Residuals by input"]],
    ["compare", ["Edit against fit · by year"]],
  ]);
  assert.equal(graphLabel(COMPARE, []), "Edit against fit");
  assert.equal(graphLabel(EXCEED, ["1e+21"]), "Exceedance reliability · at least 1,000,000,000,000,000,000,000");
});

test("the picker adds Edit against fit at once and a threshold once typed, in its canonical text", () => {
  let state = createInitialEditorState({ ...snapshot(), checks: [...OFFERED, EXCEED, COMPARE] });
  state = withPicker(state, { type: "open" });
  state = withPicker(state, { type: "add", kind: COMPARE });
  assert.deepEqual(state.view.graphChoice.added, [{ kind: COMPARE, inputs: [] }]);
  assert.equal(withPicker(state, { type: "add", kind: COMPARE }).view.graphChoice, state.view.graphChoice);
  // A threshold kind is picked into its slot, and Add waits for a number.
  assert.equal(withPicker(state, { type: "add", kind: EXCEED }).view.graphChoice, state.view.graphChoice);
  state = withPicker(state, { type: "pick", kind: EXCEED });
  assert.deepEqual([state.view.picker.state, state.view.picker.picked], ["inputs", [""]]);
  assert.equal(withPicker(state, { type: "add" }).view.graphChoice, state.view.graphChoice);
  assert.equal(withPicker(withPicker(state, { type: "set", slot: 0, input: "lots" }), { type: "add" }).view.graphChoice, state.view.graphChoice);
  state = withPicker(withPicker(state, { type: "set", slot: 0, input: "25,000" }), { type: "add" });
  assert.deepEqual(state.view.graphChoice.added.at(-1), { kind: EXCEED, inputs: ["25000"] });
  assert.equal(state.view.picker.state, "kinds");
  assert.equal(canAddGraph(state.view.graphChoice, [...CHECK_REPORTS, COMPARE], []), false);
  assert.equal(canAddGraph(state.view.graphChoice, [...CHECK_REPORTS, EXCEED], []), true);
});

test("an old stored choice loads unchanged (pins_behaviour: version 1 choices of PR C stay readable)", () => {
  const old = { version: 1, hidden: ["check_qq", "check_ae"], added: [{ kind: MAP, inputs: ["age", "power"] }, { kind: WORM, inputs: ["region"] }] };
  const loaded = loadGraphChoice(memoryStorage({ [GRAPH_CHOICE_KEY]: JSON.stringify(old) }));
  assert.deepEqual({ version: loaded.version, hidden: loaded.hidden, added: loaded.added }, old);
  // A choice that hides Mean reliability, added after it was stored, keeps it hidden; one that does not, shows it.
  assert.equal(shownGraphs(loaded, OFFERED, INPUTS).includes("check_mean"), true);
  // Calibration by threshold is added by hand: an old choice shows none, though the model offers it.
  assert.equal(shownGraphs(loaded, [...OFFERED, "check_threshold_calibration"], INPUTS).some((key) => key.startsWith("check_threshold")), false);
});

test("a facet's evidence is held exactly while its parent is: removing Edit against fit drops it, a retarget leaves it", () => {
  const parent = graphKey("check_compare", ["year"]);
  const facet = facetKey("check_compare_threshold", parent);
  let state = createInitialEditorState({ ...snapshot(), checks: [...OFFERED, "check_compare"] });
  // No parent, no facet: its ask takes no evidence.
  assert.equal(holdsGraph(state.view.graphChoice, facet), false);
  assert.equal(beginEvidence(state, facet, 0, 1, RETRY), state);
  state = withGraphChoice(state, { type: "add", kind: "check_compare", inputs: ["year"] });
  assert.equal(holdsGraph(state.view.graphChoice, facet), true);
  state = completeEvidence(beginEvidence(state, facet, 0, 1, RETRY), facet, 0, 1, { report: "check_compare_threshold" });
  assert.equal(evidenceAt(state, facet).status, "current");
  // An edit lapses it with its parent's.
  assert.equal(evidenceAt(commitRemote(state, snapshot(1)), facet).status, "stale");
  // Pointed at another split, the old split's facet goes with the old key.
  const moved = withGraphChoice(state, { type: "retarget", key: parent, inputs: ["region"] });
  assert.deepEqual(Object.keys(moved.request.graphEvidence), []);
  // Removed, the parent takes its facet's evidence with it.
  const removed = withGraphChoice(state, { type: "remove", key: parent });
  assert.deepEqual(removed.request.graphEvidence, {});
  // A facet is never a view: its key is not one, and the choice never adds it.
  assert.equal(openableView(facet, { assessWindow: false }), "editor");
  assert.equal(chooseGraph(state.view.graphChoice, { type: "remove", key: facet }), state.view.graphChoice);
});

test("another window's retarget of the graph on screen, arriving as a load, takes the view with it", () => {
  const offered = [...OFFERED, EXCEED, COMPARE];
  const at = (t) => graphKey(EXCEED, [t]);
  const stored = (choice) => JSON.parse(JSON.stringify({ version: 1, hidden: choice.hidden, added: choice.added }));
  const first = added(added(added(DEFAULT_GRAPH_CHOICE, EXCEED, ["25000"]), EXCEED, ["9000"]), COMPARE, ["year"]);
  let second = patchView(withGraphChoice(createInitialEditorState({ ...snapshot(), checks: offered }), { type: "load", value: stored(first) }),
    { activeView: at("25000") });
  // The main window points the graph at 50000, in its place.
  const moved = chooseGraph({ ...first, origin: "local" }, { type: "retarget", key: at("25000"), inputs: ["50000"] });
  second = withGraphChoice(second, { type: "load", value: stored(moved) });
  assert.equal(second.view.activeView, at("50000"));
  assert.equal(graphViewGone(second), false);
  // A split changed there follows the same way.
  const viewing = patchView(second, { activeView: graphKey(COMPARE, ["year"]) });
  const split = chooseGraph({ ...moved, origin: "local" }, { type: "retarget", key: graphKey(COMPARE, ["year"]), inputs: [] });
  assert.equal(withGraphChoice(viewing, { type: "load", value: stored(split) }).view.activeView, "check_compare:");
  // A graph removed there is gone here, though a graph this window already held moves into its place.
  const removed = chooseGraph({ ...moved, origin: "local" }, { type: "remove", key: at("50000") });
  const gone = withGraphChoice(patchView(second, { activeView: at("50000") }), { type: "load", value: stored(removed) });
  assert.equal(gone.view.activeView, at("50000"));
  assert.equal(graphViewGone(gone), true);
});

test("Enter on a threshold already added keeps the panel on the threshold typed", () => {
  let state = withGraphChoice(createInitialEditorState({ ...snapshot(), checks: [...OFFERED, EXCEED] }),
    { type: "add", kind: EXCEED, inputs: ["25000"] });
  state = withPicker(withPicker(state, { type: "open" }), { type: "pick", kind: EXCEED });
  state = withPicker(state, { type: "set", slot: 0, input: "25,000" });
  const after = withPicker(state, { type: "add" });
  assert.equal(after, state);
  assert.deepEqual([after.view.picker.state, after.view.picker.picked], ["inputs", ["25,000"]]);
});

test("pointed away and back while its request is out, a graph takes that request's answer and is asked once", async () => {
  const sent = [];
  const replies = [];
  const client = {
    postJSON: (_path, body) => {
      sent.push(`${body.report}:${(body.inputs ?? []).join("|")}`);
      return new Promise((resolve) => replies.push(() => resolve({ report: body.report, model_revision: 0, request_sequence: body.request_sequence, available: true })));
    },
    getState: async () => snapshot(),
  };
  const at = (t) => graphKey(EXCEED, [t]);
  const settled = async () => { for (let i = 0; i < 10; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
  const store = createEditorStore(patchView(withGraphChoice(createInitialEditorState({ ...snapshot(), checks: [...OFFERED, EXCEED] }),
    { type: "add", kind: EXCEED, inputs: ["25000"] }), { activeView: at("25000") }));
  const actions = createEditorActions({ store, client });
  actions.askVisibleReports();
  await settled();
  for (const [from, to] of [["25000", "50000"], ["50000", "25000"]]) {
    store.update((state) => withGraphChoice(state, { type: "retarget", key: at(from), inputs: [to] }));
    actions.askVisibleReports();
  }
  replies.shift()();
  await settled();
  assert.deepEqual(sent, [at("25000")]);
  assert.equal(evidenceAt(store.getState(), at("25000")).status, "current");
  // Pointed away for good, its answer never lands and its evidence goes.
  store.update((state) => withGraphChoice(state, { type: "retarget", key: at("25000"), inputs: ["9000"] }));
  actions.askVisibleReports();
  await settled();
  store.update((state) => withGraphChoice(state, { type: "retarget", key: at("9000"), inputs: ["7000"] }));
  replies.shift()();
  await settled();
  assert.equal(at("9000") in store.getState().request.graphEvidence, false);
});

test("a graph on screen is asked before the overview's checks still queued", async () => {
  const sent = [];
  const replies = [];
  const client = {
    postJSON: (_path, body) => {
      sent.push(body.inputs?.length ? `${body.report}:${body.inputs.join("|")}` : body.report);
      return new Promise((resolve) => replies.push(() => resolve({ report: body.report, model_revision: 0, request_sequence: body.request_sequence, available: true })));
    },
    getState: async () => snapshot(),
  };
  const at = (t) => graphKey(EXCEED, [t]);
  const settled = async () => { for (let i = 0; i < 10; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
  const store = createEditorStore(withGraphChoice(createInitialEditorState({ ...snapshot(), checks: [...OFFERED, EXCEED] }),
    { type: "add", kind: EXCEED, inputs: ["25000"] }));
  const actions = createEditorActions({ store, client });
  actions.patchView({ activeView: "assess" });
  actions.askVisibleReports();
  await settled();
  actions.patchView({ activeView: at("25000") });
  store.update((state) => withGraphChoice(state, { type: "retarget", key: at("25000"), inputs: ["50000"] }));
  actions.askVisibleReports();
  replies.shift()();
  await settled();
  // The overview's first report was in flight; the graph on screen goes next.
  assert.deepEqual(sent, ["validation", at("50000")]);
});
