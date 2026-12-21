// @ts-nocheck
import assert from "node:assert/strict";
import test from "node:test";
import { installRiskDom } from "./risk_dom.js";
import { RULE_COST, costReader, costReason, showCost } from "../../src/superglm/editor/app/views/rule_cost.js";

test("the comparison can close during either the request or the result", () => {
  for (const state of RULE_COST.states) {
    for (const event of RULE_COST.events) {
      const expected = new Map([
        ["closed.ask", "loading"], ["loading.answer", "shown"],
        ["loading.close", "closed"], ["shown.close", "closed"]
      ]);
      assert.equal(RULE_COST.next(state, event), expected.get(state + "." + event) ?? null);
    }
  }
});

test("dismissing a comparison drops its late reply, even for the same rule", async () => {
  /** @type {(value:string)=>void} */
  let release = () => assert.fail();
  const first = new Promise(resolve => { release = resolve; });
  let requests = 0;
  /** @type {unknown[]} */
  const seen = [];
  const reader = costReader(() => ++requests === 1 ? first : Promise.resolve("new"),
    (state, result) => seen.push([state, result]));
  const older = reader.ask({});
  await reader.ask({});
  assert.equal(requests, 1);
  reader.close();
  await reader.ask({});
  release("old");
  await older;
  assert.deepEqual(seen, [
    ["loading", undefined], ["closed", undefined], ["loading", undefined], ["shown", "new"]
  ]);
});

test("a refusal is readable and the next request can succeed", async () => {
  const errors = ["Training data unavailable."];
  /** @type {unknown[]} */
  const replies = [];
  const reader = costReader(async () => {
    if (errors.length) throw new Error(errors.pop());
    return { available: true };
  }, (state, reply) => { if (state === "shown") replies.push(reply); });
  await reader.ask({});
  reader.close();
  await reader.ask({});
  assert.deepEqual(replies, [{ error: "Training data unavailable." }, { available: true }]);
});

test("compare requires a fitted model, including edits to another term", () => {
  assert.match(costReason({pending: [{}], terms: {}}) ?? "", /Refit/);
  assert.match(costReason({pending: [], terms: {other: {edited: true}}}) ?? "", /edit/);
  assert.equal(costReason({pending: [], terms: {other: {edited: false}}}), null);
});

test("an answer reads as what the rule changes, and a missing one as why", (t) => {
  t.after(installRiskDom());
  const body = document.createElement("div");
  const change = (withRule, without) => ({ with_rule: withRule, without_rule: without, delta: without - withRule });
  const movement = { max_absolute: 0.25, max_relative: null, affected_exposure: 1500, total_exposure: 6000, affected_fraction: 0.25 };
  const reply = {
    available: true, deviance_label: "Deviance", moved: 0.01, note: "Both refits.", validation: null,
    training: { deviance: change(229.8712, 107.21), movement }, effective_df: change(4, 6.5)
  };
  showCost(body, reply);
  const cells = () => body.querySelectorAll("tr").map((row) => row.childNodes.map((cell) => cell.textContent));
  assert.deepEqual(cells(), [
    ["Fit", "With rule", "Without rule", "Change"],
    ["Training deviance", "229.871", "107.21", "-122.661"],
    ["Effective degrees of freedom", "4", "6.5", "+2.5"],
    ["Predicted mean", "Largest move", "Largest % move", "Weight moving over 1%"],
    ["Training", "0.25", "from 0", "1,500 of 6,000 (25%)"]
  ]);
  assert.match(body.textContent, /No validation data was given\. Both refits\.$/);
  showCost(body, { ...reply, validation: reply.training });
  assert.equal(cells().length, 7);
  assert.doesNotMatch(body.textContent, /No validation/);
  showCost(body, { status: "superseded" });
  assert.match(body.textContent, /^The model changed/);
  showCost(body, { error: "Open the editor with train_data." });
  assert.equal(body.textContent, "Open the editor with train_data.");
});
