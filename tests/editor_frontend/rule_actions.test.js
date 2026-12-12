// @ts-nocheck
import assert from "node:assert/strict";
import test from "node:test";

import {
  foundOrPinned, ruleChange, ruleIconState, withNumbers, withReach, withoutPick
} from "../../src/superglm/editor/app/rule_actions.js";
import { SUBJECT, pickOf, withSubject } from "../../src/superglm/editor/app/state/subject.js";
import { createInitialEditorState } from "../../src/superglm/editor/app/state/store.js";

const SAY = { flat: "Select the stretch to hold flat.", found: "No.", reach: "Set a rule first.", copy: "" };
const TOOLS = {
  available: true, kinds: ["increasing", "decreasing", "convex", "concave", "flat", "cap", "max_step"],
  refused: {}, points: true, reaches: false, say: SAY, python: "sg.s('x')",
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
  assert.deepEqual(ruleIconState({ ...term(), rule_tools: { available: false, reason: "Shrunk." } }, one, "cap"), { visible: true, reason: "Shrunk." });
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

test("Pinned puts a place where the last fit printed it, or in the middle of its search", () => {
  const place = { find: [3, 6], name: "a1" };
  const declared = { rules: [{ kind: "decreasing", hi: place }, { kind: "increasing", lo: place }], points: [] };
  const found = [{ key: "a1", position: 4.0312, label: "4.03" }];
  const pinned = foundOrPinned(term(declared, TOOLS, found), { list: "rules", index: 0, side: "hi" });
  assert.deepEqual([pinned.rules[0].hi, pinned.rules[1].lo], [4.03, 4.03]);
  assert.equal(foundOrPinned(term(declared), { list: "rules", index: 1, side: "lo" }).rules[0].hi, 4.5);
});

test("Take off, the numbers and the reach switch change their item and leave the others as declared", () => {
  const declared = { rules: [{ kind: "increasing", lo: 2, hi: 5 }, { kind: "cap", bounds: [0.5, 2] }], points: [{ kind: "kink", at: 7 }] };
  assert.deepEqual(withoutPick(term(declared), { list: "rules", index: 0, side: null }), { rules: [declared.rules[1]], points: declared.points });
  assert.deepEqual(withoutPick(term(declared), { list: "points", index: 0, side: "at" }).points, []);
  assert.deepEqual(withNumbers(term(declared), { list: "rules", index: 1, side: null }, [null, 1.5]).rules[1], { kind: "cap", bounds: [null, 1.5] });
  const reached = withReach(term(declared), true);
  assert.deepEqual(reached.rules.map((rule) => rule.interactions), [true, true]);
  assert.deepEqual(withReach(term(reached), false), declared);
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
