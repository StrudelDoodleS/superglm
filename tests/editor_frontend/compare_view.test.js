// @ts-nocheck

import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import test from "node:test";

import {
  COMPARE_LEVELS, COMPARE_VIEW, INITIAL_COMPARE_VIEW, hasThresholdMode, moveCompareView, syncCompareView, withCompareView,
} from "../../src/superglm/editor/app/state/compare_view.js";
import { createInitialEditorState } from "../../src/superglm/editor/app/state/store.js";
import { compareDiagram } from "../../src/superglm/editor/app/chart/mean_plots.js";
import { compareNotesMarkup, meanControls, meanControlsMarkup } from "../../src/superglm/editor/app/views/mean_view.js";
import { compareBody } from "./mean_payloads.js";
import { thresholdPayload } from "./threshold_payloads.js";

/** Edit against fit's answer with `body` as the edited model's. */
const answer = (body) => thresholdPayload("check_compare", body);

/** A view in each state, the quantile one at 75%. */
const INTO = {
  mean: INITIAL_COMPARE_VIEW,
  quantile: moveCompareView(INITIAL_COMPARE_VIEW, { type: "quantile", level: 0.75 }),
  threshold: moveCompareView(INITIAL_COMPARE_VIEW, { type: "threshold" }),
};
/** Each event the table names, as a move sends it. */
const SEND = {
  mean: { type: "mean" }, quantile: { type: "quantile" }, level: { type: "level", level: 0.9 }, threshold: { type: "threshold" },
  fallback: { type: "fallback" },
};

test("Edit against fit's view walks its table: every listed move lands where it says, every other leaves it", () => {
  assert.deepEqual([...COMPARE_VIEW.states], ["mean", "quantile", "threshold"]);
  assert.deepEqual([...COMPARE_VIEW.events].sort(), ["fallback", "level", "mean", "quantile", "threshold"]);
  assert.deepEqual(COMPARE_VIEW.next("mean", "threshold"), "threshold");
  assert.deepEqual(COMPARE_VIEW.next("quantile", "threshold"), "threshold");
  assert.deepEqual(COMPARE_VIEW.next("threshold", "fallback"), "mean");
  // A level moves only within Quantile: By threshold keeps the level it holds for Quantile.
  assert.equal(COMPARE_VIEW.next("threshold", "level"), null);
  assert.equal(INITIAL_COMPARE_VIEW.state, "mean");
  for (const state of COMPARE_VIEW.states) {
    for (const event of COMPARE_VIEW.events) {
      const before = INTO[state];
      const after = moveCompareView(before, SEND[event]);
      const target = COMPARE_VIEW.next(state, event);
      if (target === null) assert.equal(after, before, `${state} takes no ${event}`);
      else assert.equal(after.state, target, `${state} --${event}-->`);
    }
  }
});

test("a level moves only within the quantile mode, only to a level the body draws, and is kept across the mean", () => {
  const at90 = moveCompareView(INTO.quantile, { type: "level", level: 0.9 });
  assert.deepEqual(at90, { state: "quantile", level: 0.9 });
  for (const level of [0.6, 1, "0.9", null]) assert.equal(moveCompareView(at90, { type: "level", level }), at90, String(level));
  assert.equal(moveCompareView(at90, { type: "level", level: 0.9 }), at90);
  const mean = moveCompareView(at90, { type: "mean" });
  assert.deepEqual(mean, { state: "mean", level: 0.9 });
  assert.deepEqual(moveCompareView(mean, { type: "quantile" }), { state: "quantile", level: 0.9 });
  assert.deepEqual([...COMPARE_LEVELS], [0.5, 0.75, 0.9, 0.95]);
});

test("the view falls back to the mean only where the body drawn has no quantile mode", () => {
  let state = withCompareView(createInitialEditorState(null), { type: "quantile", level: 0.95 });
  assert.equal(state.view.compareView.state, "quantile");
  // An answer not yet in, or one with the quantile mode, keeps it.
  assert.equal(syncCompareView(state, null), state);
  assert.equal(syncCompareView(state, answer(compareBody("edited"))), state);
  state = syncCompareView(state, answer(compareBody("counts")));
  assert.deepEqual(state.view.compareView, { state: "mean", level: 0.95 });
  // Already on the mean, nothing moves.
  assert.equal(syncCompareView(state, answer(compareBody("counts"))), state);
});

test("a body without a mean moves the mean view to the quantile one, and its header, chart and lines name no mean", () => {
  const body = compareBody("median");
  const start = createInitialEditorState(null);
  const state = syncCompareView(start, answer(body));
  assert.deepEqual(state.view.compareView, { state: "quantile", level: 0.5 });
  assert.equal(syncCompareView(state, answer(body)), state);
  // By threshold stays where the body has it, and leaves for the quantile where it has not.
  const at = withCompareView(start, { type: "threshold" });
  assert.equal(syncCompareView(at, answer({ ...body, threshold_mode: { available: true, reason: null } })), at);
  assert.equal(syncCompareView(at, answer(body)).view.compareView.state, "quantile");
  const context = { payload: answer(body), suggestions: [], columns: [], editable: true };
  const header = meanControlsMarkup(meanControls("check_compare", [], { ...context, view: state.view.compareView }));
  assert.ok(!header.includes('data-mode="mean"') && header.includes('data-mode="quantile"'));
  // A thumbnail, or the view before the answer moved it, draws the median's diagram.
  for (const view of [null, start.view.compareView]) assert.equal(compareDiagram(body, view), body.quantile.curves["0.5"]);
  assert.ok(compareNotesMarkup(body, state.view.compareView).includes("Mean mode is left out"));
});

test("By threshold falls back to the mean only where the body says the model cannot have it", () => {
  const body = (mode) => ({ ...compareBody("edited"), threshold_mode: mode });
  let state = withCompareView(createInitialEditorState(null), { type: "quantile", level: 0.9 });
  state = withCompareView(state, { type: "threshold" });
  assert.deepEqual(state.view.compareView, { state: "threshold", level: 0.9 });
  assert.equal(syncCompareView(state, null), state);
  assert.equal(syncCompareView(state, answer(body({ available: true, reason: null }))), state);
  assert.equal(hasThresholdMode(body({ available: true, reason: null })), true);
  // A body with no By threshold mode, or one that says why not, sends the view to the mean.
  for (const lacking of [body({ available: false, reason: "No distribution function." }), compareBody("edited")]) {
    assert.equal(hasThresholdMode(lacking), false);
    assert.deepEqual(syncCompareView(state, answer(lacking)).view.compareView, { state: "mean", level: 0.9 });
  }
  // A count body with By threshold but no quantile mode keeps By threshold.
  const counts = { ...compareBody("counts"), threshold_mode: { available: true, reason: null } };
  assert.equal(syncCompareView(state, answer(counts)), state);
});

/** Every editor module's source, by its path under app/. */
function appSources(dir = new URL("../../src/superglm/editor/app/", import.meta.url), prefix = "") {
  return readdirSync(dir).flatMap((name) => {
    const url = new URL(name, dir);
    if (statSync(url).isDirectory()) return appSources(new URL(`${name}/`, dir), `${prefix}${name}/`);
    return name.endsWith(".js") ? [[`${prefix}${name}`, readFileSync(url, "utf8")]] : [];
  });
}

test("one writer: only state/compare_view.js writes the Edit against fit view", () => {
  const writes = /\bcompareView\s*:(?!:)|\.compareView\s*=(?!=)/;
  const sources = appSources();
  assert.ok(sources.length > 50);
  for (const [path, source] of sources) {
    const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, "");
    if (path !== "state/compare_view.js") assert.doesNotMatch(code, writes, path);
  }
});
