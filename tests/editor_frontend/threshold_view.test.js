// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import { CHECK_REPORTS, facetKey, graphKey } from "../../src/superglm/editor/app/api/contracts.js";
import { CHECK_UNANSWERED } from "../../src/superglm/editor/app/state/assess.js";
import { withCompareView } from "../../src/superglm/editor/app/state/compare_view.js";
import { withGraphChoice } from "../../src/superglm/editor/app/state/graph_choice.js";
import { drawnKey } from "../../src/superglm/editor/app/state/selectors.js";
import { createInitialEditorState, patchView } from "../../src/superglm/editor/app/state/store.js";
import {
  NOT_READ_FACE, checkFace, clockText, compareSwitch, onOpenStatus, renderCheckHeading, renderHighlightSwitch, sceneKindOf, splitLine,
} from "../../src/superglm/editor/app/views/assess_check.js";
import { overviewGroups, overviewMarkup } from "../../src/superglm/editor/app/views/assess_overview.js";
import { GUIDES, hasGuide } from "../../src/superglm/editor/app/views/guide_content.js";
import { thresholdCalibrationScene } from "../../src/superglm/editor/app/chart/threshold_plots.js";
import { CHECK_HELP, CONTROL_HELP } from "../../src/superglm/editor/app/views/help_content.js";
import {
  READS_THE_EDIT, checkNotesMarkup, meanControls, meanControlsMarkup,
} from "../../src/superglm/editor/app/views/mean_view.js";
import { INITIAL_COMPARE_VIEW, moveCompareView } from "../../src/superglm/editor/app/state/compare_view.js";
import { compareBody } from "./mean_payloads.js";
import { neutralCopy } from "./neutral_copy.js";
import { calibrationBody, thresholdCompareBody, thresholdPayload } from "./threshold_payloads.js";

const CARD = graphKey("check_threshold_calibration", []);
const PAIR = graphKey("check_compare", []);
const KIND = "check_threshold_calibration";
const evidence = (status, payload = null, error = null) => ({ status, revision: 0, inForce: null, sequence: 1, payload, error, retry: null });
const THRESHOLD_VIEW = moveCompareView(INITIAL_COMPARE_VIEW, { type: "threshold" });
/** The large view of Calibration by threshold for `body`, with Highlight on, read where the score is lost: a luck tick per bar. */
const calibrationView = (body) => thresholdCalibrationScene(body, null, { width: 600, height: 300 }, { highlight: true, reading: "score" });
/** The bars a count scene draws in `role`: one subpath each. */
const barsIn = (scene, role) => (scene.layers.find((layer) => layer.role === role)?.d.match(/M /g) ?? []).length;

test("Calibration by threshold's face: not read until opened, then where it is above the luck line, the rows there, and its total", () => {
  for (const status of ["idle", "updating", "stale"]) assert.deepEqual(checkFace(KIND, null, status), { ...NOT_READ_FACE, flagged: false }, status);
  assert.equal(NOT_READ_FACE.value, "Not read yet · open it to compute");
  assert.equal(checkFace(KIND, null, "error").note, CHECK_UNANSWERED);
  const wrong = calibrationBody("wrong");
  const face = checkFace(KIND, thresholdPayload(KIND, wrong), "current");
  // Where MCB is above its luck line and the share of rows in that range, not a count of
  // thresholds, which a grid reaching far past the data dilutes.
  assert.equal(face.value, "Above the luck line from 67,342 to 453,488, a range holding under 1% of rows");
  // The face names its MCB as the corner does: the MCB on the thresholds, not the split's MCB.
  assert.equal(face.note, "MCB on the thresholds 12.00 against luck 4.95 · p 0.025");
  const corner = checkNotesMarkup(KIND, thresholdPayload(KIND, wrong), INITIAL_COMPARE_VIEW);
  assert.match(corner, /MCB on the thresholds 12\.0, luck 4\.95/);
  assert.doesNotMatch(face.note, /^MCB \d/);
  assert.equal(face.flagged, true);
  // A count law's thresholds are its counts, the word its axis uses: 7 of the 41 counts are drawn,
  // the rest left out as the view's note says.
  const counts = calibrationBody("counts");
  assert.equal(barsIn(calibrationView(counts), "reference"), 7);
  assert.equal(checkFace(KIND, thresholdPayload(KIND, counts), "current").value, "Not above the luck line at any count");
  // A count above the luck line is drawn wherever it is, and the card names it in events.
  counts.scores.mcb_a[30] = 2e-7;
  Object.assign(counts, { outside: 1, flagged: true, above_luck: { low: 30, high: 30, stretches: 1, share: 0.012 } });
  assert.deepEqual([barsIn(calibrationView(counts), "reference"), barsIn(calibrationView(counts), "outside")], [31, 1]);
  assert.equal(checkFace(KIND, thresholdPayload(KIND, counts), "current").value, "Above the luck line at 30 events, which 1% of rows have");
  // Two stretches apart are said as such, and the share is of the whole range, gaps included;
  // every row in the range, and none, are said in words.
  counts.above_luck = { low: 0, high: 30, stretches: 2, share: 1 };
  assert.equal(checkFace(KIND, thresholdPayload(KIND, counts), "current").value, "Above the luck line in 2 stretches from 0 to 30 events, a range holding every row");
  // A count threshold between whole numbers names the count it scores.
  counts.above_luck = { low: 10.3015, high: 51.5075, stretches: 1, share: 0.5 };
  assert.equal(checkFace(KIND, thresholdPayload(KIND, counts), "current").value, "Above the luck line from 10 to 51 events, a range holding 50% of rows");
  wrong.above_luck = { ...wrong.above_luck, share: 0.996 };
  assert.match(checkFace(KIND, thresholdPayload(KIND, wrong), "current").value, /, a range holding 99% of rows$/);
  // Two different ends never read as one: they get the figures that tell them apart.
  wrong.above_luck = { low: 1.021, high: 1.047, stretches: 2, share: 1 };
  assert.equal(checkFace(KIND, thresholdPayload(KIND, wrong), "current").value, "Above the luck line in 2 stretches from 1.02 to 1.05, a range holding every row");
  // The ends are the view's own names for those thresholds: on a tight grid, with the figures
  // its readouts need, so a range just above 10 never reads as ending at 10.
  const tight = calibrationBody("amounts");
  tight.scores.z = tight.scores.z.map((_, i) => 9.99 + 0.0001 * i);
  tight.above_luck = { low: tight.scores.z[45], high: tight.scores.z[139], stretches: 1, share: 1 };
  const names = thresholdCalibrationScene(tight, null, { width: 600, height: 300 }, { highlight: false, reading: "score" }).marks
    .map((mark) => mark.text.split(" · ")[0].replace("At most ", ""));
  assert.equal(checkFace(KIND, thresholdPayload(KIND, tight), "current").value,
    `Above the luck line from ${names[45]} to ${names[139]}, a range holding every row`);
  assert.deepEqual([names[45], names[139]], ["9.9945", "10.0039"]);
  wrong.above_luck = { low: 100.2, high: 100.4, stretches: 1, share: 0 };
  assert.equal(checkFace(KIND, thresholdPayload(KIND, wrong), "current").value, "Above the luck line from 100.2 to 100.4, a range holding no row");
  // The flag is the card's own `outside`: none above, no dot, whatever the total says.
  const calm = calibrationBody("amounts");
  calm.outside = 0;
  calm.flagged = false;
  assert.equal(checkFace(KIND, thresholdPayload(KIND, calm), "current").flagged, false);
  // A model that cannot have it says why.
  const unavailable = { ...thresholdPayload(KIND, calm), models: { edited: {
    available: false, reason: "This model's family gives no distribution function under weights other than 1, so it has no calibration by threshold.",
    flagged: false, outside: 0, cells: 0 }, original: null } };
  assert.match(checkFace(KIND, unavailable, "current").note, /no calibration by threshold\.$/);
});

test("the overview card says it is read on open, keeps its numbers under Earlier result after an edit, and asks nothing", () => {
  const groups = (held) => overviewGroups({ [CARD]: held }, {
    offered: CHECK_REPORTS, compare: false,
    groups: [{ key: "calibration", name: "Calibration", entries: [{ id: CARD, label: "Calibration by threshold", hint: "", icon: "", kind: KIND, inputs: [] }] }],
  });
  const [unread] = groups(evidence("idle")).flatMap((group) => group.cards);
  assert.equal(unread.value, NOT_READ_FACE.value);
  assert.match(overviewMarkup(groups(evidence("idle"))), new RegExp(`data-card="${CARD}" data-asked="on-open"`));
  const payload = thresholdPayload(KIND, calibrationBody("wrong"));
  const [stale] = groups(evidence("stale", payload)).flatMap((group) => group.cards);
  assert.equal(stale.marker, "Earlier result");
  assert.equal(stale.markerShown, true);
  assert.match(stale.value, /^Above the luck line from .*, a range holding /);
  assert.equal(stale.flagged, true);
  // The earlier figures keep their visible label while an Update waits and while it runs.
  for (const [status, marker] of [["queued", "Earlier result"], ["updating", "Earlier result, updating"]]) {
    const [card] = groups(evidence(status, payload)).flatMap((group) => group.cards);
    assert.deepEqual([card.value, card.marker, card.markerShown, card.flagged], [stale.value, marker, true, true], status);
  }
  // A check asked by the page says "may be out of date" to a screen reader only, as before.
  assert.doesNotMatch(overviewMarkup(overviewGroups({}, { offered: CHECK_REPORTS, compare: false })), /data-asked/);
});

test("the open view's line: the moving bar and what it reads, from the second time how long it took, then Update after an edit", () => {
  const reading = onOpenStatus(KIND, evidence("updating"), undefined);
  assert.equal(reading.text, "Reading every row at 200 thresholds, with 39 redraws behind the luck line. On a large split this takes several seconds.");
  assert.deepEqual([reading.busy, reading.update, reading.retry], [true, false, false]);
  assert.match(onOpenStatus(KIND, evidence("updating"), 9400).text, / Last time: 0:09\.$/);
  assert.equal(clockText(75_000), "1:15");
  const counts = thresholdPayload("check_compare_threshold", thresholdCompareBody("counts"));
  assert.equal(onOpenStatus("check_compare_threshold", evidence("updating", counts), undefined).text,
    "Reading every row at each count for the current model and the original. On a large split this takes several seconds.");
  // A count model's first read, with no body yet, names no grid: under weights other than 1 it reads
  // 200 thresholds, else each count. An amount's names its 200 thresholds, and a body held outranks the snapshot.
  assert.equal(onOpenStatus(KIND, evidence("queued"), undefined, "count").text,
    "Reading every row, with 39 redraws behind the luck line. On a large split this takes several seconds.");
  assert.equal(onOpenStatus("check_compare_threshold", evidence("queued"), undefined, "count").text,
    "Reading every row for the current model and the original. On a large split this takes several seconds.");
  assert.match(onOpenStatus(KIND, evidence("updating"), undefined, "amount").text, /^Reading every row at 200 thresholds,/);
  assert.match(onOpenStatus(KIND, evidence("updating", thresholdPayload(KIND, calibrationBody())), undefined, "count").text,
    /^Reading every row at 200 thresholds,/);
  const stale = onOpenStatus(KIND, evidence("stale", thresholdPayload(KIND, calibrationBody())), 1000);
  assert.deepEqual(stale, { text: "From before your last edit.", busy: false, update: true, retry: false });
  assert.deepEqual(onOpenStatus(KIND, evidence("error", null, "The lane failed."), undefined),
    { text: "The lane failed.", busy: false, update: false, retry: true });
  assert.equal(onOpenStatus(KIND, evidence("idle"), undefined).update, true);
  assert.deepEqual(onOpenStatus(KIND, evidence("current", thresholdPayload(KIND, calibrationBody())), 1000),
    { text: "", busy: false, update: false, retry: false });
});

test("Calibration by threshold's Help says where it reads each count and where 200 thresholds", () => {
  const { body } = CHECK_HELP.check_threshold_calibration;
  assert.ok(body.includes("It reads every row at each count, or at 200 thresholds for an amount and for a count under "
    + "weights other than 1 or past 2,048 counts, so it is computed only when you open it"), body);
  assert.deepEqual(neutralCopy(body), []);
});

test("the large view's Highlight switch says what Calibration by threshold draws: the luck line, not a band", () => {
  const label = { textContent: "Highlight outside the band" };
  const attributes = new Map();
  const button = { hidden: true, dataset: { helpControl: "highlight_outside" },
    setAttribute: (name, value) => attributes.set(name, value),
    querySelector: (selector) => (selector === "[data-switch-label]" ? label : null) };
  renderHighlightSwitch(button, true, true, KIND);
  assert.deepEqual([label.textContent, button.dataset.helpControl, button.hidden, attributes.get("aria-checked")],
    ["Highlight above the luck line", "highlight_above_luck", false, "true"]);
  assert.deepEqual(neutralCopy(`${CONTROL_HELP.highlight_above_luck.title} ${CONTROL_HELP.highlight_above_luck.body}`), []);
  // Every other check draws a band, and the switch takes its band words back.
  renderHighlightSwitch(button, false, true, "check_qq");
  assert.deepEqual([label.textContent, button.dataset.helpControl], ["Highlight outside the band", "highlight_outside"]);
});

test("Edit against fit's Mode gains By threshold, or one line saying why the model cannot have it", () => {
  const payload = (mode) => ({ report: "check_compare", available: true, reason: null, compares_edit: true, split: null,
    models: { edited: { ...compareBody("edited"), threshold_mode: mode }, original: null } });
  const context = { view: INITIAL_COMPARE_VIEW, suggestions: [], columns: [], editable: true };
  const offered = meanControls("check_compare", [], { ...context, payload: payload({ available: true, reason: null }) });
  assert.equal(offered.threshold, true);
  assert.match(meanControlsMarkup(offered), /data-mode="threshold" aria-pressed="false">By threshold</);
  const why = "This model's family gives no distribution function under weights other than 1, so it has no calibration by threshold.";
  const refused = meanControls("check_compare", [], { ...context, payload: payload({ available: false, reason: why }) });
  const markup = meanControlsMarkup(refused);
  assert.doesNotMatch(markup, /data-mode="threshold"/);
  assert.match(markup, /<span class="check-mode-note">This model&#39;s|<span class="check-mode-note">This model's/);
  // Until the body is in, By threshold stays offered while it is the mode in view.
  assert.equal(meanControls("check_compare", [], { ...context, view: THRESHOLD_VIEW, payload: null }).threshold, true);
  assert.equal(meanControls("check_compare", [], { ...context, payload: null }).threshold, false);
  // In a second window the Mode, By threshold among it, still works; the split is locked.
  const second = meanControlsMarkup(meanControls("check_compare", [], { ...context, editable: false, payload: payload({ available: true, reason: null }) }));
  assert.match(second, /<button class="check-mode-button" type="button" data-mode="threshold" aria-pressed="false">/);
  assert.match(second, /data-split aria-label="Split the gap by" disabled/);
});

test("under the By threshold chart: the CRPS line, each model's CRPS from the row scores, the split's table, and never a library note", () => {
  const body = thresholdCompareBody("amounts", { split: true });
  body.notes = ["The laws agree on these rows."];
  const markup = checkNotesMarkup("check_compare_threshold", thresholdPayload("check_compare_threshold", body), THRESHOLD_VIEW);
  assert.match(markup, /CRPS per row, from the row scores<\/span><span class="check-score">these data prefer the original by 0\.00120 ± 0\.00040 · t 3\.0</);
  assert.match(markup, /CRPS from the row scores: current 812, original 811\./);
  assert.match(markup, /aria-label="Split the gap by year"/);
  assert.equal((markup.match(/<tr><th scope="row">/g) ?? []).length, 3);
  assert.match(markup, /The laws agree on these rows\./);
  assert.deepEqual(neutralCopy(markup), []);
});

test("By threshold's gap comes from the row scores, and no text reads a drawn curve's area as a CRPS", () => {
  // A tight GaussianLS and the fit to its outcomes moved by 0.0002, on Validation with one outcome at 100: the
  // drawn areas prefer the fit by 0.003 while the row scores prefer the edit by 0.0000004.
  const body = thresholdCompareBody("amounts");
  body.overall = { mean_diff: -4.339364750093318e-7, se: 0.000002024, t: -0.2144, n: 100 };
  body.scores.totals = { a: { crps: 0.9022570135909714, area: 0.9743129689228678, gap: -0.07205595533189635 },
    b: { crps: 0.9022574475274464, area: 0.9745847345112227, gap: -0.07232728698377633 } };
  const markup = checkNotesMarkup("check_compare_threshold", thresholdPayload("check_compare_threshold", body), THRESHOLD_VIEW);
  assert.match(markup, /CRPS per row, from the row scores<\/span><span class="check-score">these data prefer the current model by 0\.0000004 ± 0\.0000020 · t 0\.2</);
  assert.match(markup, /CRPS from the row scores: current 0\.902, original 0\.902\. The curves read only the thresholds, so their areas approximate these and need not order the two the same way\./);
  const texts = [markup, CHECK_HELP.check_compare.body, CHECK_HELP.check_threshold_calibration.body,
    ...["check_threshold_calibration", "check_compare_threshold"].map((kind) => JSON.stringify(GUIDES[kind]))];
  for (const text of texts) assert.doesNotMatch(text, /area is (its|that model's) CRPS|areas add up|area is its share/, text.slice(0, 80));
  assert.match(GUIDES.check_compare_threshold.numbers.lead, /^The CRPS line and its ± come from the row scores/);
});

test("on Train, Edit against fit says these are the rows the model was fitted on and Validation is the fairer test, never which side they favour", () => {
  const body = thresholdCompareBody("amounts");
  body.fitted_rows = true;
  const payload = { ...thresholdPayload("check_compare_threshold", body), split: { name: "train", label: "Train", n_obs: 100, rows_id: 1 } };
  assert.equal(splitLine(payload, true).text, "Train, 100 rows · These are the rows the model was fitted on; Validation is the fairer test.");
  assert.match(GUIDES.check_compare_threshold.band.join(" "), /Train holds the rows the model was fitted on, so a validation split is the fairer test\./);
  for (const text of [CHECK_HELP.check_compare.body, JSON.stringify(GUIDES.check_compare), JSON.stringify(GUIDES.check_compare_threshold)]) {
    assert.doesNotMatch(text, /favou?rs? the fit/, text.slice(0, 60));
  }
});

test("under Calibration by threshold: MCB, DSC, UNC and the CRPS they add to, the row scores' CRPS, the luck line's MCB, and with an edit that it reads the edit alone", () => {
  const payload = thresholdPayload(KIND, calibrationBody("wrong"));
  const markup = checkNotesMarkup(KIND, payload, INITIAL_COMPARE_VIEW);
  for (const [name, value] of [["MCB", "12.1"], ["DSC", "40.2"], ["UNC", "840"], ["CRPS on the thresholds", "812"]]) {
    assert.match(markup, new RegExp(`<dt>${name}</dt><dd>${value.replace(".", "\\.")}</dd>`), name);
  }
  assert.match(markup, /CRPS on the thresholds = MCB − DSC \+ UNC\. From the row scores, CRPS per row is 812\./);
  assert.match(markup, /Against the luck line: MCB on the thresholds 12\.0, luck 4\.95, p 0\.025, from 39 redraws\./);
  assert.ok(markup.includes(READS_THE_EDIT));
  assert.ok(!checkNotesMarkup(KIND, { ...payload, compares_edit: false }, INITIAL_COMPARE_VIEW).includes(READS_THE_EDIT));
  const counts = checkNotesMarkup(KIND, thresholdPayload(KIND, calibrationBody("counts")), INITIAL_COMPARE_VIEW);
  assert.match(counts, /Counts above 6 are left out/);
});

test("Calibration by threshold's corner is one split whose parts add up to the CRPS it shows", () => {
  // The library's totals for an intercept-only GaussianLS on 100 training outcomes 10 + N(0, 1e-4²)
  // (default_rng(42)), read on Train: the cell rule's MCB − DSC + UNC is its area, while the MCB the
  // luck line reads (the thresholds' trapezoid) and the row scores' CRPS are other quantities.
  const body = calibrationBody("amounts");
  body.scores.totals.a = { crps: 0.002337188653469062, area: 0.0023374709940069205, gap: -2.8234053785864896e-7,
    mcb: 0.002289159875966385, dsc: 0, unc: 0.0000483111180405355, mcb_luck: 0.00015971489996121643, mcb_p: 0.025,
    mcb_on_thresholds: 0.0023290521196193325, outside: 34, luck_source: "model_law" };
  const markup = checkNotesMarkup(KIND, thresholdPayload(KIND, body), INITIAL_COMPARE_VIEW);
  const corner = Object.fromEntries([...markup.matchAll(/<dt>([^<]+)<\/dt><dd>([^<]+)<\/dd>/g)].map(([, name, value]) => [name, Number(value)]));
  assert.deepEqual(Object.keys(corner), ["MCB", "DSC", "UNC", "CRPS on the thresholds"]);
  // Each shown to three figures: the identity holds within their rounding, half a unit in the third figure of each.
  const rounding = 0.5e-5 + 0.5e-7 + 0.5e-5;
  assert.ok(Math.abs(corner.MCB - corner.DSC + corner.UNC - corner["CRPS on the thresholds"]) <= rounding, JSON.stringify(corner));
  assert.match(markup, /CRPS on the thresholds = MCB − DSC \+ UNC\. From the row scores, CRPS per row is 0\.00234\./);
  assert.match(markup, /Against the luck line: MCB on the thresholds 0\.00233, luck 0\.000160, p 0\.025, from 39 redraws\./);
});

test("neither threshold view reads Compare with the fit, and an unread card keeps no other check waiting for it", () => {
  const snapshot = { in_force_is_original: false, terms: {} };
  const control = compareSwitch({ [CARD]: evidence("idle") }, [CARD], true, snapshot);
  assert.equal(control.state, "hidden");
  // Beside a check that draws the fit, the unread card does not hold the switch at "waiting".
  const qq = { status: "current", payload: { report: "check_qq", available: true, compares_edit: true,
    models: { edited: { available: true }, original: { available: true } } } };
  assert.equal(compareSwitch({ [CARD]: evidence("idle"), check_qq: qq }, [CARD, "check_qq"], true, snapshot).state, "ready");
});

test("the large view draws Edit against fit's facet in By threshold mode, headed as Edit against fit, with its own guide kind", () => {
  let state = createInitialEditorState({ model_revision: 0, terms: {}, checks: [...CHECK_REPORTS, "check_compare"] });
  state = patchView(withGraphChoice(state, { type: "add", kind: "check_compare", inputs: ["year"] }), { activeView: graphKey("check_compare", ["year"]) });
  const view = state.view.activeView;
  assert.equal(drawnKey(state, view), view);
  const threshold = withCompareView(state, { type: "threshold" });
  const facet = facetKey("check_compare_threshold", view);
  assert.equal(drawnKey(threshold, view), facet);
  assert.equal(sceneKindOf(facet), "check_compare_threshold");
  assert.equal(drawnKey(withCompareView(threshold, { type: "mean" }), view), view);
  // Any other graph draws its own key whatever the mode.
  assert.equal(drawnKey(threshold, CARD), CARD);
  assert.equal(hasGuide("check_compare"), true);
  // Headed as its parent, with the parent's Help.
  const node = () => ({ textContent: "", dataset: {}, hidden: false, innerHTML: "", setAttribute() {}, });
  const nodes = { title: node(), help: node(), split: node(), legend: node(), frame: node(), band: node() };
  renderCheckHeading(nodes, facet, thresholdPayload("check_compare_threshold", thresholdCompareBody("amounts")), false);
  assert.equal(nodes.title.textContent, "Edit against fit · by year");
  assert.equal(nodes.help.dataset.helpCheck, "check_compare");
  assert.equal(nodes.legend.hidden, false);
  assert.match(nodes.band.innerHTML, /95% band/);
  renderCheckHeading(nodes, CARD, thresholdPayload(KIND, calibrationBody()), false);
  assert.match(nodes.band.innerHTML, /check-swatch-luck" aria-hidden="true"><\/span>Luck line/);
});
