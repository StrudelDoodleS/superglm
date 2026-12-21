// @ts-nocheck
import assert from "node:assert/strict";
import test from "node:test";
import { foundOrPinned, movedTo, ruleChange, ruleIconState, withNumbers } from "../../src/superglm/editor/app/rule_actions.js";

const term = {
  x: [0.001, 4.1234, 10], levels: null,
  marks: { declared: { rules: [{ kind: "increasing" }], points: [] } },
  rule_tools: {
    available: true, kinds: ["increasing", "anchor"], refused: {}, points: true,
    reaches: false, defaults: {}, say: { anchor: "Select one point to anchor." }
  }
};

test("an anchor holds the selected exact x at a named relativity and keeps the shape rules", () => {
  const declared = ruleChange(term, new Set([1]), "anchor");
  assert.deepEqual(declared.rules, [
    { kind: "increasing" }, { kind: "anchor", at: 4.1234, value: 1 }
  ]);
  const changed = withNumbers({ ...term, marks: { declared } }, { list: "rules", index: 1, side: null }, [8, 1.1]);
  assert.deepEqual(changed.rules[1], { kind: "anchor", at: 8, value: 1.1 });
  assert.deepEqual(declared.rules[1], { kind: "anchor", at: 4.1234, value: 1 });
});

test("an anchor needs one selected point and explains when its declaration is unsupported", () => {
  assert.deepEqual(ruleIconState(term, new Set([1]), "anchor"), { visible: true, reason: null });
  for (const selection of [new Set(), new Set([0, 1])]) {
    assert.equal(ruleIconState(term, selection, "anchor").reason, term.rule_tools.say.anchor);
  }
  const refused = { ...term, rule_tools: { ...term.rule_tools, refused: { anchor: "Remove the jump first." } } };
  assert.equal(ruleIconState(refused, new Set([1]), "anchor").reason, "Remove the jump first.");
});

test("moving a shape rule's shared end leaves an anchor at the same x fixed", () => {
  const declared = { rules: [{ kind: "increasing", hi: 4.1234 }, { kind: "anchor", at: 4.1234, value: 1.1 }], points: [] };
  const curve = { ...term, marks: { declared } };
  const pick = { list: "rules", index: 0, side: "hi" };
  assert.equal(movedTo(curve, pick, 5).rules[1].at, 4.1234);
  assert.equal(foundOrPinned(curve, pick).rules[1].at, 4.1234);
});
