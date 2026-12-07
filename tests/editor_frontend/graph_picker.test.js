// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import { CHECK_REPORTS } from "../../src/superglm/editor/app/api/contracts.js";
import {
  CLOSED_PICKER, DEFAULT_GRAPH_CHOICE, chooseGraph, movePicker,
} from "../../src/superglm/editor/app/state/graph_choice.js";
import { graphInputsMarkup, graphPickerMarkup, pickerModel, retargetedInputs } from "../../src/superglm/editor/app/views/graph_picker.js";
import { neutralCopy } from "./neutral_copy.js";

const MAP = "check_residual_map";
const WORM = "check_worm";
const OFFERED = [...CHECK_REPORTS, MAP, WORM];
const INPUTS = ["age", "power", "region"];
const added = (choice, kind, inputs) => chooseGraph(choice, { type: "add", kind, inputs });

const CHECK_INPUTS = INPUTS.map((name, i) => ({ name, kind: i === 2 ? "levels" : "number" }));
const context = (choice = DEFAULT_GRAPH_CHOICE, inputs = CHECK_INPUTS) => ({ choice, offered: OFFERED, inputs });

test("the choice lists each graph under its group: the defaults Shown, the graphs of inputs Add", () => {
  const open = movePicker(CLOSED_PICKER, { type: "open" });
  const model = pickerModel(open, context());
  assert.equal(model.open, true);
  assert.deepEqual(model.groups.map((g) => [g.name, g.rows.map((r) => [r.label, r.status])]), [
    ["Distribution", [["Q-Q plot", "shown"], ["PIT histogram", "shown"]]],
    ["Calibration", [["Actual over expected", "shown"], ["Mean reliability", "shown"], ["Quantile calibration", "shown"]]],
    ["Residuals", [["Residuals by input", "shown"], ["Residual map", "add"], ["Worm plot", "add"]]],
  ]);
  assert.equal(model.inputs, null);
  assert.equal(model.restore, false);
  const markup = graphPickerMarkup(model);
  assert.equal((markup.match(/>Shown</g) ?? []).length, 6);
  assert.equal((markup.match(/graph-status-add">Add</g) ?? []).length, 2);
  assert.deepEqual(neutralCopy(markup.replace(/<[^>]+>/g, " ")), []);
  // A hidden default reads Add, and Restore the default graphs is offered.
  const hidden = pickerModel(open, context(chooseGraph(DEFAULT_GRAPH_CHOICE, { type: "remove", key: "check_qq" })));
  assert.equal(hidden.groups[0].rows[0].status, "add");
  assert.equal(hidden.restore, true);
  assert.match(graphPickerMarkup(hidden), /data-picker="restore">Restore the default graphs</);
  // A model with one input cannot have a map; closed, the choice draws nothing.
  assert.deepEqual(pickerModel(open, context(DEFAULT_GRAPH_CHOICE, CHECK_INPUTS.slice(0, 1))).groups[2].rows.map((r) => [r.status, r.reason]),
    [["shown", ""], ["unavailable", "Needs two inputs"], ["add", ""]]);
  assert.equal(pickerModel(CLOSED_PICKER, context()).open, false);
});

test("a graph of inputs lists the model's inputs under Across and Up, with Add only for two different", () => {
  const pick = movePicker(movePicker(CLOSED_PICKER, { type: "open" }), { type: "pick", kind: MAP });
  const model = pickerModel(pick, context());
  assert.deepEqual([model.inputs.axes, model.inputs.options.map((o) => `${o.name} ${o.kind}`), model.inputs.addable, model.inputs.reason],
    [["Across", "Up"], ["age number", "power number", "region levels"], false, "Pick two different inputs"]);
  assert.equal(model.groups[2].rows.find((r) => r.kind === MAP).selected, true);
  const markup = graphPickerMarkup(model);
  assert.match(markup, /aria-label="Across"[^]*aria-label="Up"/);
  assert.match(markup, /data-picker="add" aria-disabled="true"/);
  const same = [{ type: "set", slot: 0, input: "age" }, { type: "set", slot: 1, input: "age" }].reduce(movePicker, pick);
  assert.equal(pickerModel(same, context()).inputs.addable, false);
  const two = movePicker(same, { type: "set", slot: 1, input: "power" });
  const ready = pickerModel(two, context());
  assert.deepEqual([ready.inputs.addable, ready.inputs.preview], [true, "Residual map · age × power"]);
  assert.doesNotMatch(graphPickerMarkup(ready), /data-picker="add" aria-disabled/);
  // A pair already added reads so, and Add waits.
  const taken = pickerModel(two, context(added(DEFAULT_GRAPH_CHOICE, MAP, ["age", "power"])));
  assert.deepEqual([taken.inputs.addable, taken.inputs.reason], [false, "Already added"]);
  const worm = pickerModel(movePicker(pick, { type: "pick", kind: WORM }), context());
  assert.deepEqual([worm.inputs.axes, worm.inputs.picked], [["Input"], [""]]);
  // A picked input the model no longer has: Add waits and says why, and the preview names nothing.
  const left = pickerModel(two, context(DEFAULT_GRAPH_CHOICE, CHECK_INPUTS.filter((input) => input.name !== "power")));
  assert.deepEqual([left.inputs.addable, left.inputs.preview, left.inputs.reason],
    [false, "", "power is no longer in the model. Pick another input."]);
  assert.match(graphPickerMarkup(left), /data-picker="add" aria-disabled="true"/);
  assert.deepEqual(neutralCopy(left.inputs.reason), []);
});

test("a worm plot's inputs say Shift or Ctrl/Cmd picks several; the preview names each graph and Add counts them", () => {
  const set = (input, extend) => ({ type: "set", slot: 0, input, among: INPUTS, ...(extend ? { extend } : {}) });
  const worm = [{ type: "open" }, { type: "pick", kind: WORM }].reduce(movePicker, CLOSED_PICKER);
  const hint = /class="graph-input-hint">Shift or Ctrl\/Cmd picks several</;
  const empty = pickerModel(worm, context());
  assert.deepEqual([empty.inputs.several, empty.inputs.count, empty.inputs.reason], [true, 0, "Pick an input"]);
  assert.match(graphPickerMarkup(empty), hint);
  const three = [set("age"), set("region", "range")].reduce(movePicker, worm);
  const model = pickerModel(three, context());
  assert.deepEqual([model.inputs.preview, model.inputs.count, model.inputs.addable], ["Worm plot · age, power, region", 3, true]);
  const markup = graphPickerMarkup(model);
  assert.match(markup, /data-picker="add">Add 3 graphs</);
  assert.equal((markup.match(/class="graph-input"[^>]*aria-pressed="true"/g) ?? []).length, 3);
  assert.deepEqual(neutralCopy(markup.replace(/<[^>]+>/g, " ")), []);
  // One added already is left out of the preview and the count; all of them, and Add waits.
  const some = pickerModel(three, context(added(DEFAULT_GRAPH_CHOICE, WORM, ["power"])));
  assert.deepEqual([some.inputs.preview, some.inputs.count], ["Worm plot · age, region", 2]);
  assert.match(graphPickerMarkup(some), /data-picker="add">Add 2 graphs</);
  const all = ["age", "power", "region"].reduce((choice, name) => added(choice, WORM, [name]), DEFAULT_GRAPH_CHOICE);
  assert.deepEqual([pickerModel(three, context(all)).inputs.addable, pickerModel(three, context(all)).inputs.reason], [false, "Already added"]);
  // One input picked: the one graph's name, and Add.
  const one = pickerModel(movePicker(three, set("power")), context());
  assert.deepEqual([one.inputs.preview, one.inputs.count], ["Worm plot · power", 1]);
  assert.match(graphPickerMarkup(one), /data-picker="add">Add</);
  // A residual map keeps one input per slot, with no hint.
  const map = pickerModel(movePicker(worm, { type: "pick", kind: MAP }), context());
  assert.equal(map.inputs.several, false);
  assert.doesNotMatch(graphPickerMarkup(map), hint);
});

test("choosing in one header select the input the other holds swaps the two", () => {
  assert.deepEqual(retargetedInputs(["x", "g"], ["g", "g"]), ["g", "x"]);
  assert.deepEqual(retargetedInputs(["x", "g"], ["x", "x"]), ["g", "x"]);
  assert.deepEqual(retargetedInputs(["x", "g"], ["z", "g"]), ["z", "g"]);
  assert.deepEqual(retargetedInputs(["x"], ["z"]), ["z"]);
  assert.deepEqual(retargetedInputs(["x", "g"], ["x", "g"]), ["x", "g"]);
});

test("an added graph's input selects are disabled in a window that may not change the graphs", () => {
  const graph = { kind: MAP, inputs: ["age", "region"] };
  const selects = (markup) => markup.match(/<select [^>]*>/g);
  const editable = selects(graphInputsMarkup(graph, CHECK_INPUTS, true));
  const watching = selects(graphInputsMarkup(graph, CHECK_INPUTS, false));
  assert.equal(editable.length, 2);
  assert.equal(watching.length, 2);
  assert.ok(editable.every((tag) => !/\bdisabled\b/.test(tag)));
  assert.ok(watching.every((tag) => /\bdisabled\b/.test(tag)));
});

test("Exceedance reliability's slot is a threshold box with its suggestions; Edit against fit reads Added once held", () => {
  const offered = [...OFFERED, "check_exceedance", "check_compare"];
  const ctx = (choice, picker, suggestions = [2600, 9100, 25000]) => pickerModel(picker, { choice, offered, inputs: CHECK_INPUTS, suggestions });
  const open = movePicker(CLOSED_PICKER, { type: "open" });
  const rows = (model) => model.groups.map((g) => [g.name, g.rows.map((r) => [r.label, r.status])]);
  assert.deepEqual(rows(ctx(DEFAULT_GRAPH_CHOICE, open)).slice(1).map(([name, r]) => [name, r.filter(([label]) => /Exceed|Edit/.test(label))]), [
    ["Calibration", [["Exceedance reliability", "add"]]], ["Residuals", []], ["Compare", [["Edit against fit", "add"]]],
  ]);
  const held = added(DEFAULT_GRAPH_CHOICE, "check_compare", []);
  const model = ctx(held, open);
  assert.equal(model.groups.at(-1).rows[0].status, "added");
  assert.match(graphPickerMarkup(model), /data-pick-kind="check_compare" aria-pressed="false" aria-disabled="true"[^]*?>Added</);
  const picked = movePicker(open, { type: "pick", kind: "check_exceedance" });
  const empty = ctx(held, picked);
  assert.deepEqual([empty.inputs.slot, empty.inputs.addable, empty.inputs.reason, empty.inputs.suggestions],
    ["threshold", false, "Type a threshold, or pick one", [2600, 9100, 25000]]);
  const markup = graphPickerMarkup(empty);
  assert.match(markup, /at least <input type="text" inputmode="decimal" data-threshold="0" value=""/);
  assert.deepEqual([...markup.matchAll(/graph-suggestion"[^>]*data-input="([^"]+)"[^>]*>([^<]+)</g)].map((m) => [m[1], m[2]]),
    [["2600", "2,600"], ["9100", "9,100"], ["25000", "25,000"]]);
  const typed = ctx(held, movePicker(picked, { type: "set", slot: 0, input: "25,000" }));
  assert.deepEqual([typed.inputs.addable, typed.inputs.preview], [true, "Exceedance reliability · at least 25,000"]);
  assert.equal(ctx(held, movePicker(picked, { type: "set", slot: 0, input: "x" })).inputs.reason, "The threshold must be a number");
  const taken = ctx(added(held, "check_exceedance", ["25000"]), movePicker(picked, { type: "set", slot: 0, input: "25000" }));
  assert.deepEqual([taken.inputs.addable, taken.inputs.reason], [false, "Already added"]);
  // With Mean reliability not loaded, the box stands alone.
  assert.doesNotMatch(graphPickerMarkup(ctx(held, picked, [])), /graph-suggestion/);
  assert.deepEqual(neutralCopy(markup.replace(/<[^>]+>/g, " ")), []);
});

test("a graph of two inputs picked again, added already, keeps its name in the preview", () => {
  const picked = [{ type: "open" }, { type: "pick", kind: MAP }, { type: "set", slot: 0, input: "age", among: INPUTS },
    { type: "set", slot: 1, input: "region", among: INPUTS }].reduce(movePicker, CLOSED_PICKER);
  const model = pickerModel(picked, context(added(DEFAULT_GRAPH_CHOICE, MAP, ["age", "region"])));
  assert.deepEqual([model.inputs.preview, model.inputs.addable, model.inputs.reason], ["Residual map · age × region", false, "Already added"]);
});
