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
    ["Calibration", [["Actual over expected", "shown"], ["Quantile calibration", "shown"]]],
    ["Residuals", [["Residuals by input", "shown"], ["Residual map", "add"], ["Worm plot", "add"]]],
  ]);
  assert.equal(model.inputs, null);
  assert.equal(model.restore, false);
  const markup = graphPickerMarkup(model);
  assert.equal((markup.match(/>Shown</g) ?? []).length, 5);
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
