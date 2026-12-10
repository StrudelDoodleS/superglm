// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import { INITIAL_COMPARE_VIEW, moveCompareView } from "../../src/superglm/editor/app/state/compare_view.js";
import { fmt } from "../../src/superglm/editor/app/format.js";
import {
  MAIN_WINDOW_ONLY, bindMeanControls, checkNotesMarkup, cornerItems, meanControls, meanControlsMarkup, renderMeanControls,
  thresholdOptionsMarkup,
} from "../../src/superglm/editor/app/views/mean_view.js";
import { CHECK_FIXTURE } from "./check_evidence.js";
import { graphPayload } from "./graph_payloads.js";
import { exceedanceBody, meanBody } from "./mean_payloads.js";
import { neutralCopy } from "./neutral_copy.js";

const COLUMNS = [{ name: "year", kind: "levels" }, { name: "channel", kind: "levels" }];
const QUANTILE = moveCompareView(INITIAL_COMPARE_VIEW, { type: "quantile", level: 0.9 });
const context = (payload, editable = true, view = INITIAL_COMPARE_VIEW) => ({
  payload, view, suggestions: [2600, 9100, 25000], columns: COLUMNS, editable,
});
const text = (markup) => markup.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();

test("Exceedance reliability's header is its threshold box with 'at least'; the suggestions fill its list apart from the box", () => {
  const model = meanControls("check_exceedance", ["25000"], context(null));
  const markup = meanControlsMarkup(model);
  assert.match(markup, /Threshold at least <input type="text" inputmode="decimal" data-threshold list="checkThresholdList" aria-label="Threshold" value="25000">/);
  const options = thresholdOptionsMarkup(model.suggestions);
  assert.deepEqual([...options.matchAll(/<option value="([^"]+)">([^<]+)</g)].map((m) => [m[1], m[2]]), [["2600", "2,600"], ["9100", "9,100"], ["25000", "25,000"]]);
  // Suggestions that land leave the box's markup alone, so a box being typed in is never rewritten.
  assert.equal(meanControlsMarkup(meanControls("check_exceedance", ["25000"], { ...context(null), suggestions: [] })), markup);
  assert.equal(meanControlsMarkup(meanControls("check_qq", [], context(null))), "");
});

test("a header the writer redraws asks for nothing, and its list takes the suggestions on its own", () => {
  globalThis.HTMLInputElement ??= class {};
  const box = Object.assign(new HTMLInputElement(), { dataset: { threshold: "" }, value: "12", defaultValue: "25000" });
  const list = { innerHTML: "" };
  const node = {
    ...eventNode(),
    hidden: true,
    ownerDocument: { activeElement: null },
    // The browser fires the change of a focused box it removes, during the write.
    set innerHTML(markup) { this.listeners.change({ target: box }); },
    querySelector: (selector) => (selector === "datalist" ? list : null),
  };
  const asked = [];
  bindMeanControls(node, (event) => asked.push(event));
  renderMeanControls(node, meanControls("check_exceedance", ["25000"], context(null)));
  assert.deepEqual(asked, []);
  assert.equal(list.innerHTML, thresholdOptionsMarkup([2600, 9100, 25000]));
});

test("in Quantile mode, Quantile and its level stay offered while a new split's body is out", () => {
  const waiting = meanControlsMarkup(meanControls("check_compare", ["year"], context(null, true, QUANTILE)));
  assert.match(waiting, /data-mode="quantile" aria-pressed="true">Quantile</);
  assert.match(waiting, /data-level/);
  // In the mean, Quantile waits for a body that has it.
  assert.doesNotMatch(meanControlsMarkup(meanControls("check_compare", [], context(null))), /data-mode="quantile"/);
});

test("Edit against fit's header: Mode, the level in Quantile mode only, and Split the gap by; Quantile is absent for counts", () => {
  const edited = graphPayload("check_compare", "edited");
  const mean = meanControlsMarkup(meanControls("check_compare", [], context(edited)));
  assert.match(mean, /data-mode="mean" aria-pressed="true">Mean<\/button><button[^>]*data-mode="quantile" aria-pressed="false">Quantile</);
  assert.doesNotMatch(mean, /data-level/);
  assert.deepEqual([...mean.matchAll(/<option value="([^"]*)">/g)].map((m) => m[1]), ["", "year", "channel"]);
  const quantile = meanControlsMarkup(meanControls("check_compare", ["year"], context(edited, true, QUANTILE)));
  assert.deepEqual([...quantile.matchAll(/data-level[^]*?<\/select>/g)].length, 1);
  assert.match(quantile, /<option value="0.5">50%<\/option><option value="0.75">75%<\/option><option value="0.9">90%<\/option><option value="0.95">95%<\/option>/);
  const counts = meanControlsMarkup(meanControls("check_compare", [], context(graphPayload("check_compare", "counts"), true, QUANTILE)));
  assert.doesNotMatch(counts, /data-mode="quantile"|data-level/);
  // A split the rows no longer have stays listed, so the select shows the graph's own.
  const gone = meanControlsMarkup(meanControls("check_compare", ["region"], context(edited)));
  assert.deepEqual([...gone.matchAll(/<option value="([^"]*)">/g)].map((m) => m[1]), ["", "year", "channel", "region"]);
  assert.deepEqual(neutralCopy(text(mean + quantile)), []);
});

test("a second window disables the threshold and the split, saying where to change them; the Mode still works", () => {
  const threshold = meanControlsMarkup(meanControls("check_exceedance", ["25000"], context(null, false)));
  assert.match(threshold, new RegExp(`data-popover-body="${MAIN_WINDOW_ONLY}">Threshold at least <input[^>]* value="25000" disabled>`));
  const compare = meanControlsMarkup(meanControls("check_compare", [], context(graphPayload("check_compare", "edited"), false)));
  assert.match(compare, new RegExp(`data-popover-body="${MAIN_WINDOW_ONLY}">Split the gap by <select data-split aria-label="Split the gap by" disabled>`));
  assert.doesNotMatch(compare, /data-mode="[a-z]+"[^>]*disabled/);
  assert.equal(MAIN_WINDOW_ONLY, "Change it in the main window.");
  // The main window's controls are live.
  assert.doesNotMatch(meanControlsMarkup(meanControls("check_compare", [], context(graphPayload("check_compare", "edited")))), /disabled/);
});

test("Calibration by threshold's header: its two readings, against the luck line until the other is chosen, in any window", () => {
  const opened = meanControlsMarkup(meanControls("check_threshold_calibration", [], context(null)));
  assert.match(opened, /data-reading="luck" aria-pressed="true">Against the luck line<\/button><button[^>]*data-reading="score" aria-pressed="false">Where the score is lost</);
  const score = meanControlsMarkup(meanControls("check_threshold_calibration", [], { ...context(null, false), reading: "score" }));
  assert.match(score, /data-reading="luck" aria-pressed="false">[^<]*<\/button><button[^>]*data-reading="score" aria-pressed="true">/);
  assert.doesNotMatch(score, /disabled/);
  assert.deepEqual(neutralCopy(text(opened)), []);
});

/** A node that keeps its listeners, for the controls' events; focus stays in it. */
function eventNode() {
  const listeners = {};
  return {
    listeners,
    addEventListener: (type, fn) => { listeners[type] = fn; },
    contains: () => true,
    ownerDocument: { activeElement: {} },
  };
}

test("each control asks for what it names: a threshold on Enter or a change, a mode, a level, a split, a reading", () => {
  const node = eventNode();
  const asked = [];
  bindMeanControls(node, (event) => asked.push(event));
  globalThis.HTMLInputElement ??= class {};
  globalThis.HTMLSelectElement ??= class {};
  globalThis.HTMLElement ??= class {};
  globalThis.Element ??= class {};
  const input = Object.assign(new HTMLInputElement(), { dataset: { threshold: "" }, value: "10,000", defaultValue: "25000" });
  node.listeners.change({ target: input });
  node.listeners.keydown({ target: input, key: "Enter", preventDefault() {} });
  node.listeners.keydown({ target: input, key: "Escape", preventDefault() {} });
  assert.equal(input.value, "25000");
  node.listeners.change({ target: Object.assign(new HTMLSelectElement(), { dataset: { level: "" }, value: "0.95" }) });
  node.listeners.change({ target: Object.assign(new HTMLSelectElement(), { dataset: { split: "" }, value: "" }) });
  const button = Object.assign(new HTMLElement(), { dataset: { mode: "quantile" } });
  node.listeners.click({ target: Object.assign(new Element(), { closest: () => button }) });
  const reading = Object.assign(new HTMLElement(), { dataset: { reading: "score" } });
  node.listeners.click({ target: Object.assign(new Element(), { closest: () => reading }) });
  assert.deepEqual(asked, [
    { type: "threshold", text: "10,000" }, { type: "threshold", text: "10,000" },
    { type: "level", level: 0.95 }, { type: "split", column: "" }, { type: "mode", mode: "quantile" },
    { type: "reading", reading: "score" },
  ]);
});

test("a control its answer redraws keeps focus in its replacement; a box left for elsewhere is not given it back", () => {
  globalThis.HTMLInputElement ??= class {};
  globalThis.HTMLSelectElement ??= class {};
  globalThis.HTMLElement ??= class {};
  globalThis.Element ??= class {};
  const focused = [];
  // Each answer redraws the controls, so focus has fallen to the page.
  const node = {
    ...eventNode(),
    ownerDocument: { activeElement: null },
    contains: (target) => target !== null,
    querySelector: (selector) => Object.assign(new HTMLElement(), { focus: () => focused.push(selector) }),
  };
  bindMeanControls(node, () => {});
  const box = Object.assign(new HTMLInputElement(), { dataset: { threshold: "" }, value: "50000", defaultValue: "25000" });
  node.listeners.keydown({ target: box, key: "Enter", preventDefault() {} });
  const button = Object.assign(new HTMLElement(), { dataset: { mode: "quantile" } });
  node.listeners.click({ target: Object.assign(new Element(), { closest: () => button }) });
  node.listeners.change({ target: Object.assign(new HTMLSelectElement(), { dataset: { split: "" }, value: "year" }) });
  node.listeners.change({ target: box });
  assert.deepEqual(focused, ["input[data-threshold]", 'button[data-mode="quantile"]', "select[data-split]"]);
});

test("under a staircase: the score's parts, the Pearson dispersion for counts only", () => {
  const amounts = cornerItems(meanBody("calm"), false).map(([name]) => name);
  assert.deepEqual(amounts, ["Gamma deviance per row", "MCB", "Luck line", "p", "DSC", "UNC", "R*"]);
  assert.deepEqual(cornerItems(meanBody("counts"), true).at(-1), ["Pearson dispersion", "1.02"]);
  const markup = checkNotesMarkup("check_exceedance", graphPayload("check_exceedance", "calm"), INITIAL_COMPARE_VIEW);
  assert.match(markup, /<dt>Brier score per row<\/dt>/);
  assert.doesNotMatch(markup, /Pearson/);
  assert.equal(checkNotesMarkup("check_qq", graphPayload("check_mean", "calm"), INITIAL_COMPARE_VIEW), "");
  assert.equal(checkNotesMarkup("check_mean", null, INITIAL_COMPARE_VIEW), "");
  // The body's own sentences follow the parts.
  const noted = graphPayload("check_mean", "calm");
  noted.models.edited = { ...noted.models.edited, notes: ["One sentence the editor wrote."] };
  assert.match(checkNotesMarkup("check_mean", noted, INITIAL_COMPARE_VIEW), /<\/dl><p class="check-note">One sentence the editor wrote\.<\/p>$/);
  assert.ok(exceedanceBody());
});

test("under Edit against fit: the score line with heavy tails greyed, the reason Quantile is left out, and the split's table", () => {
  const notes = checkNotesMarkup("check_compare", graphPayload("check_compare", "edited"), INITIAL_COMPARE_VIEW);
  const scores = [...notes.matchAll(/<span class="check-score"([^>]*)>([^<]+)</g)];
  assert.equal(scores.length, 12);
  // Fit minus edit: the body's +0.2 edit minus fit reads -0.2, these rows preferring the fit.
  assert.equal(scores[1][2], "Tweedie deviance, power 1 -0.21 ± 0.10 · t -2.1");
  assert.match(scores[0][1], /data-muted="true"[^>]*data-popover-body="Heavy tail: /);
  assert.doesNotMatch(scores[1][1], /data-muted/);
  assert.doesNotMatch(notes, /check-split-table|left out/);
  const quantile = checkNotesMarkup("check_compare", graphPayload("check_compare", "edited"), QUANTILE);
  assert.match(quantile, /Quantile score at 90% -0\.0018 ± 0\.0010 · t -1\.8/);
  const counts = checkNotesMarkup("check_compare", graphPayload("check_compare", "counts"), INITIAL_COMPARE_VIEW);
  assert.match(counts, /<p class="check-note">Quantile mode is left out for counts: their quantiles take one or two values, so the chart would be one or two steps\.<\/p>/);
  const split = checkNotesMarkup("check_compare", graphPayload("check_compare", "split"), INITIAL_COMPARE_VIEW);
  const rows = [...split.matchAll(/<tr><th scope="row">([^<]+)<\/th><td>([^<]+)<\/td><td><svg[^]*?<\/svg><\/td><td>([^<]+)<\/td><td>([^<]+)<\/td><\/tr>/g)]
    .map((m) => m.slice(1));
  assert.deepEqual(rows, [
    ["2019", "+0.100 ± 0.080", "1.3", "2000"], ["2020", "0.000 ± 0.080", "0.0", "2100"],
    ["2021", "-0.100 ± 0.080", "-1.3", "2200"], ["2022", "-0.200 ± 0.080", "-2.5", "2300"],
  ]);
  assert.match(split, /aria-label="Split the gap by year"/);
  // In Quantile mode the table reads the level's quantile score, as the chart and the score line do.
  const quantileSplit = checkNotesMarkup("check_compare", graphPayload("check_compare", "split"), QUANTILE);
  const quantileRows = [...quantileSplit.matchAll(/<tr><th scope="row">([^<]+)<\/th><td>([^<]+)<\/td>/g)].map((m) => m.slice(1));
  assert.deepEqual(quantileRows, [["2019", "-0.009 ± 0.080"], ["2020", "-0.018 ± 0.080"], ["2021", "-0.027 ± 0.080"], ["2022", "-0.036 ± 0.080"]]);
  for (const markup of [notes, quantile, counts, split, quantileSplit]) {
    assert.deepEqual(neutralCopy(text(markup)), []);
    assert.doesNotMatch(markup, /outside|orange/);
  }
});

test("Actual over expected names the groups outside their interval, folded where they are many", () => {
  const notes = (payload) => checkNotesMarkup("check_ae", payload, INITIAL_COMPARE_VIEW);
  assert.equal(notes(CHECK_FIXTURE.calm.check_ae), "");
  assert.equal(notes(null), "");
  const wrong = structuredClone(CHECK_FIXTURE.wrong_mean.check_ae);
  assert.equal(text(notes(wrong)), "2 groups outside their interval g · a 0.83 g · b 1.18");
  assert.deepEqual(neutralCopy(text(notes(wrong))), []);
  // A group read out by its number is named by it; a name is text, never markup.
  const [band, , g] = wrong.models.edited.tables;
  Object.assign(g, { levels: ["<b>", "b", "c"], lower: [0.6, 0.9, null], upper: [0.9, 1.2, null] });
  band.upper[9] = 0.99;
  const named = notes(wrong);
  assert.equal(text(named), `2 groups outside their interval Predicted Mean · band 10 ${fmt(band.ratio[9])} g · &lt;b&gt; 0.83`);
  assert.ok(!named.includes("<details"));
  g.lower[0] = 0;
  g.upper[0] = 1.5;
  assert.match(text(notes(wrong)), /^1 group outside its interval /);
  // Past six they are one line until it is opened.
  band.upper = band.upper.map(() => 0.99);
  assert.match(notes(wrong), /^<details class="check-fold"><summary>10 groups outside their interval<\/summary><dl/);
});
