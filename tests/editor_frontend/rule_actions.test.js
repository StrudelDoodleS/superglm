// @ts-nocheck
import assert from "node:assert/strict";
import test from "node:test";

import {
  foundOrPinned, ruleChange, ruleIconState, withNumbers, withReach, withoutPick
} from "../../src/superglm/editor/app/rule_actions.js";
import { SUBJECT, pickOf, withSubject } from "../../src/superglm/editor/app/state/subject.js";
import { createInitialEditorState } from "../../src/superglm/editor/app/state/store.js";

const SAY = { flat: "Select the stretch to hold flat.", found: "No.", reach: "Set a rule first.", copy: "", order: "Out of order." };
const TOOLS = {
  available: true, kinds: ["increasing", "decreasing", "convex", "concave", "flat", "cap", "max_step"],
  refused: {}, points: true, reaches: false, axis: null, say: SAY, python: "sg.s('x')",
  defaults: { cap: [0.6, 1.9], max_step: { bounds: [0.2, 0.15], per: 1 } }
};

/** A spline on 0 to 10 with the rules and points ``declared``, as its waiting changes leave them. */
function term(declared = { rules: [], points: [] }, tools = TOOLS, found = []) {
  const x = Array.from({ length: 101 }, (_, i) => i / 10 + 0.0004);
  return { x, levels: null, rule_tools: tools, marks: { rules: [], found, declared, held: null } };
}
const range = (a, b) => new Set(Array.from({ length: b - a + 1 }, (_, i) => a + i));

test("a rule on a stretch ends at its points, rounded, and is open where it reaches an end of the axis", () => {
  assert.deepEqual(ruleChange(term(), range(20, 50), "decreasing").rules, [{ kind: "decreasing", lo: 2, hi: 5 }]);
  assert.deepEqual(ruleChange(term(), range(0, 50), "increasing").rules, [{ kind: "increasing", lo: null, hi: 5 }]);
  assert.deepEqual(ruleChange(term(), range(0, 100), "convex").rules, [{ kind: "convex", lo: null, hi: null }]);
  assert.deepEqual(ruleChange(term(), range(20, 50), "max_step").rules, [{ kind: "max_step", lo: 2, hi: 5, bounds: [0.2, 0.15], per: 1 }]);
  assert.deepEqual(ruleChange(term(), range(20, 50), "cap").rules, [{ kind: "cap", bounds: [0.6, 1.9] }]);
  const fine = { ...term(), x: Array.from({ length: 200 }, (_, i) => (10 * i) / 199) };
  assert.deepEqual(ruleChange(fine, range(101, 102), "increasing").rules, [{ kind: "increasing", lo: 5.08, hi: 5.13 }]);
  assert.deepEqual(ruleChange({ ...term(), x: [3, 3, 3] }, range(1, 1), "jump").points, [{ kind: "jump", at: 3 }]);
  const short = { ...term(), x: Array.from({ length: 101 }, (_, i) => (9.998030282851982 * i) / 100) };
  assert.deepEqual(ruleChange(short, range(100, 100), "jump").points, [{ kind: "jump", at: 9.998030282851982 }]);
});

test("an ordered term's stretch ends on its own axis: a group by its label, a special level off it", () => {
  const levels = ["A", "B", "C", "D", "E", "F", "MISS"];
  const tools = { ...TOOLS, points: false, axis: ["A", "BC", "D", "E", "F"] };
  const bands = { ...term(undefined, tools), x: null, levels, level_groups: [{ label: "BC", indices: [1, 2], levels: ["B", "C"] }] };
  assert.deepEqual(ruleChange(bands, range(1, 4), "decreasing").rules, [{ kind: "decreasing", lo: "BC", hi: "E" }]);
  assert.deepEqual(ruleChange(bands, range(3, 6), "increasing").rules, [{ kind: "increasing", lo: "D", hi: null }]);
  assert.equal(ruleIconState(bands, range(0, 5), "flat").reason, SAY.flat);
  assert.equal(ruleIconState(bands, range(6, 6), "increasing").visible, false);
  const declared = { rules: [{ kind: "increasing", lo: "BC", hi: "E" }], points: [] };
  const found = foundOrPinned({ ...bands, marks: { ...bands.marks, declared } }, { list: "rules", index: 0, side: "hi" });
  assert.deepEqual(found.rules[0].hi, { find: ["BC", "F"], name: "new" });
  const reversed = { ...bands, level_groups: [], rule_tools: { ...tools, axis: ["F", "E", "D", "C", "B", "A"] } };
  assert.equal(ruleIconState(reversed, range(0, 2), "increasing").reason, SAY.order);
  assert.equal(ruleIconState(reversed, range(0, 2), "cap").reason, null);
});

test("a turn is two rules that share one place found within the selection, and a point a jump at its value", () => {
  const [falls, rises] = ruleChange(term(), range(30, 60), "falls_rises").rules;
  assert.deepEqual([falls.kind, falls.lo, rises.kind, rises.hi], ["decreasing", null, "increasing", null]);
  assert.equal(falls.hi, rises.lo);
  assert.deepEqual(falls.hi, { find: [3, 6], name: "new" });
  assert.deepEqual(ruleChange(term(), range(40, 40), "jump").points, [{ kind: "jump", at: 4 }]);
  assert.deepEqual(ruleChange(term(), range(40, 70), "kink").points, [{ kind: "kink", at: { find: [4, 7], name: "new" } }]);
});

test("an icon says why a selection gives it nothing, in Python's sentences, and one point shows what it can use", () => {
  const one = range(40, 40);
  assert.deepEqual(ruleIconState(term(), one, "increasing"), { visible: false, reason: null });
  assert.equal(ruleIconState(term(), one, "cap").reason, null);
  assert.equal(ruleIconState(term(), one, "jump").reason, null);
  assert.equal(ruleIconState(term(), range(0, 100), "flat").reason, SAY.flat);
  assert.equal(ruleIconState(term(), range(0, 100), "max_step").reason, null);
  const refused = term(undefined, { ...TOOLS, refused: { cap: "The curve is flat at 1." } });
  assert.equal(ruleIconState(refused, one, "cap").reason, "The curve is flat at 1.");
  const levels = term(undefined, { ...TOOLS, kinds: ["cap"], points: false, reaches: true });
  assert.deepEqual(["increasing", "falls_rises", "jump", "cap"].map((kind) => ruleIconState(levels, one, kind).visible), [false, false, false, true]);
  assert.equal(ruleIconState(levels, one, "reach").reason, SAY.reach);
  const shrunk = { ...term(), rule_tools: { available: false, reason: "Shrunk.", points: true, reaches: false, axis: null } };
  assert.deepEqual(ruleIconState(shrunk, one, "cap"), { visible: true, reason: "Shrunk." });
  const shown = ["increasing", "falls_rises", "max_step", "jump", "kink", "cap", "reach"].map((kind) => ruleIconState(shrunk, one, kind).visible);
  assert.deepEqual(shown, [false, false, false, true, true, true, false]);
  assert.equal(ruleIconState({ ...term(), rule_tools: null }, one, "cap").visible, false);
});

test("Found makes every end at the picked position one place, found between the ends beside it", () => {
  const declared = {
    rules: [{ kind: "decreasing", lo: 2, hi: 5 }, { kind: "increasing", lo: 5, hi: null }, { kind: "flat", lo: 8, hi: 9 }],
    points: [{ kind: "jump", at: 1 }]
  };
  const { rules } = foundOrPinned(term(declared), { list: "rules", index: 1, side: "lo" });
  assert.deepEqual(rules[0].hi, { find: [2, 8], name: "new" });
  assert.equal(rules[0].hi, rules[1].lo);
  assert.deepEqual(foundOrPinned(term(declared), { list: "points", index: 0, side: "at" }).points[0].at, { find: [0.0004, 2], name: "new" });
});

test("Pinned puts a place where the last fit put it, or in the middle of its search", () => {
  const place = { find: [3, 6], name: "a1" };
  const declared = { rules: [{ kind: "decreasing", hi: place }, { kind: "increasing", lo: place }], points: [] };
  const found = [{ key: "a1", position: 4.0312, label: "4.03" }];
  const pinned = foundOrPinned(term(declared, TOOLS, found), { list: "rules", index: 0, side: "hi" });
  assert.deepEqual([pinned.rules[0].hi, pinned.rules[1].lo], [4.0312, 4.0312]);
  assert.equal(foundOrPinned(term(declared), { list: "rules", index: 1, side: "lo" }).rules[0].hi, 4.5);
});

test("Take off, the numbers and the reach switch change their item and leave the others as declared; a new rule takes the reach", () => {
  const declared = { rules: [{ kind: "increasing", lo: 2, hi: 5 }, { kind: "cap", bounds: [0.5, 2] }], points: [{ kind: "kink", at: 7 }] };
  assert.deepEqual(withoutPick(term(declared), { list: "rules", index: 0, side: null }), { rules: [declared.rules[1]], points: declared.points });
  assert.deepEqual(withoutPick(term(declared), { list: "points", index: 0, side: "at" }).points, []);
  assert.deepEqual(withNumbers(term(declared), { list: "rules", index: 1, side: null }, [null, 1.5]).rules[1], { kind: "cap", bounds: [null, 1.5] });
  const reached = withReach(term(declared), true);
  assert.deepEqual(reached.rules.map((rule) => rule.interactions), [true, true]);
  assert.deepEqual(withReach(term(reached), false), declared);
  assert.deepEqual(ruleChange(term(reached), range(20, 50), "max_step").rules.map((rule) => rule.interactions), [true, true, true]);
});

test("the subject table: a pick and a point selection replace each other, and clear leaves nothing", () => {
  const moves = { select: "points", pick: "rule", pick_end: "end", clear: "none" };
  assert.deepEqual([...SUBJECT.states].sort(), ["end", "none", "points", "rule"]);
  for (const state of SUBJECT.states) {
    for (const event of SUBJECT.events) {
      const expected = state === "none" && event === "clear" ? null : moves[event];
      assert.equal(SUBJECT.next(state, event), expected, `${state} --${event}-->`);
    }
  }
  const start = createInitialEditorState(null);
  const picked = withSubject(start, { type: "pick_end", term: "x", list: "rules", index: 2, side: "lo" });
  assert.deepEqual(pickOf(picked.view.subject), { list: "rules", index: 2, side: "lo" });
  assert.equal(withSubject(start, { type: "clear" }), start);
  assert.deepEqual(withSubject(picked, { type: "select" }).view.subject, { kind: "points" });
});
