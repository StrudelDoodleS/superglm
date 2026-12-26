// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import {
  sharePercent,
  thresholdCard,
  thresholdCardMarkup,
  thresholdNumber,
} from "../../src/superglm/editor/app/views/threshold_card.js";
import { CONTROL_HELP, HELP_SECTIONS } from "../../src/superglm/editor/app/views/help_content.js";
import { selectThresholdShare } from "../../src/superglm/editor/app/state/selectors.js";
import {
  beginEvidence,
  commitRemote,
  completeEvidence,
  createInitialEditorState,
  failEvidence,
} from "../../src/superglm/editor/app/state/store.js";
import { shownText, spliceBannedWords, spliceSnapshot, spliceState, spliceSummary } from "./splice_payloads.js";

// The share in force a summary answer gives, as the page reads it for the model the answer names.
const reading = (summary, status = "current") =>
  summary?.kind === "splice" && summary.available !== false ? { share: summary.in_force_share, status } : null;
const markup = (method, summary = null, current = true, overrides = {}) =>
  thresholdCardMarkup(thresholdCard(spliceState(method, overrides), reading(summary, current ? "current" : "updating")));
// The card's lines as text, the head and the box (with its label) first.
const lines = (html) => html.split(/(?=<div class="threshold-card-)/).map(shownText).filter(Boolean);
const box = (html) => html.match(/<span class="threshold-box"([^>]*)>([^<]*)<\/span>(.*?)<\/div>/);

test("the threshold box holds the number alone, read-only, with the unit beside it only when one is set", () => {
  const plain = box(markup("split"));
  assert.equal(plain[2], "10000");
  assert.match(plain[1], /role="textbox"/);
  assert.match(plain[1], /aria-readonly="true"/);
  assert.equal(plain[3], "");

  const withUnit = box(markup("split", null, true, { unit: "EUR" }));
  assert.equal(withUnit[2], "10000");
  assert.equal(withUnit[3], '<span class="threshold-unit">EUR</span>');
  // Nothing in the card takes input.
  assert.doesNotMatch(markup("split"), /<input|contenteditable/);
});

test("a split card gives the share above, the fitted share and the tail shape with its band", () => {
  assert.deepEqual(lines(markup("split", spliceSummary("split"))), [
    "Threshold Split",
    "10000 Threshold",
    "Above 4.04% of rows, weighted",
    "Fitted 4.04%",
    "Tail shape 0.22 95% 0.15 to 0.31",
  ]);
});

test("a layer card says the share above comes from the body", () => {
  assert.deepEqual(lines(markup("layer", spliceSummary("layer"))), [
    "Threshold Layer",
    "10000 Threshold",
    "Above 4.04% of rows, weighted",
    "From values up to it 1.70%",
    "Tail shape 0.22 95% 0.15 to 0.31",
  ]);
});

test("the arrow shows the share in force only when it differs from the fitted share as shown", () => {
  // Mock-up 1b: Mean × 1.1 on every body row of the layer splice.
  const moved = markup("layer", spliceSummary("layer", { in_force_share: 0.0231 }));
  assert.equal(lines(moved)[3], "From values up to it 1.70% → 2.31% now 2.31%, as edited");
  assert.match(moved, /<span class="threshold-arrow" aria-label="now 2\.31%, as edited">→ 2\.31%<\/span>/);
  // A move inside the shown rounding draws no arrow, nor does an unedited splice or no answer yet.
  for (const summary of [
    spliceSummary("layer", { in_force_share: 0.017004 }),
    spliceSummary("layer"),
    null,
    { available: false, error: "Summary unavailable." },
  ]) {
    assert.doesNotMatch(markup("layer", summary), /threshold-arrow/, JSON.stringify(summary));
  }
  // An edit to the chance above in the split method moves its fitted share.
  assert.match(markup("split", spliceSummary("split", { in_force_share: 0.045 })), /→ 4\.50%/);
});

test("an answer for an earlier model still gives the share in force, marked as updating", () => {
  const summary = spliceSummary("layer", { in_force_share: 0.0231 });
  assert.match(markup("layer", summary, false), /class="threshold-arrow" data-updating="true"/);
  assert.doesNotMatch(markup("layer", summary, true), /data-updating/);
  assert.equal(thresholdCard(spliceState("layer"), reading(spliceSummary("layer"), "updating")).status, "updating");
});

test("the share above names its denominator: the rows, each counted by its weight", () => {
  // Two rows of weights 99 and 1, the second alone above the threshold: half the rows, 1% by weight.
  const rows = [{ y: 1, weight: 99 }, { y: 20000, weight: 1 }];
  const weight = (list) => list.reduce((total, row) => total + row.weight, 0);
  const share = weight(rows.filter((row) => row.y > 10000)) / weight(rows);
  assert.equal(share, 0.01);
  assert.equal(lines(markup("split", null, true, { observed_share: share }))[2], "Above 1.00% of rows, weighted");
  assert.match(CONTROL_HELP.splice_threshold.body, /share of rows above the threshold, each row counted by its weight/);
});

// The reviewer's case: a layer splice edited by hand to a 2.31% share. The widget's flag stays
// true through the edit (the session's model and reference model are one view), so only the
// summary's own `in_force` says which model a share belongs to. Then Undo back to the opened fit,
// and a second edit whose refresh fails.
test("the card calls a share current only for the model in force, by the model its summary names", () => {
  const RETRY = { path: "/summary", payload: {} };
  const edited = spliceSnapshot("layer", { model_revision: 4, in_force: "edited" });
  assert.equal(edited.in_force_is_original, true);
  const summary = spliceSummary("layer", { in_force_share: 0.0231, model_revision: 4, in_force: "edited" });
  const ask = (state, revision, sequence, inForce) => beginEvidence(state, "summary", revision, sequence, RETRY, inForce);
  const card = (state) => thresholdCardMarkup(thresholdCard(state.remote.snapshot.splice, selectThresholdShare(state)));
  const fitted = (state) => lines(card(state))[3];

  // Before the summary answers, the page has only the opened fit's share and draws no arrow.
  const asked = ask(createInitialEditorState(edited), 4, 1, "edited");
  assert.deepEqual(selectThresholdShare(asked), { share: null, status: "updating" });
  assert.equal(fitted(asked), "From values up to it 1.70%");

  const answered = completeEvidence(asked, "summary", 4, 1, summary, "edited");
  assert.deepEqual(selectThresholdShare(answered), { share: 0.0231, status: "current" });
  assert.equal(fitted(answered), "From values up to it 1.70% → 2.31% now 2.31%, as edited");

  // Undo back to the opened fit: its share is current once its own answer comes, and while its
  // refresh is out the edit's share is drawn as updating, never as the opened fit's.
  const opened = { ...edited, model_revision: 5, in_force: "opened" };
  const undoing = ask(commitRemote(answered, opened), 5, 2, "opened");
  assert.deepEqual(selectThresholdShare(undoing), { share: 0.0231, status: "updating" });
  const undone = completeEvidence(undoing, "summary", 5, 2,
    spliceSummary("layer", { model_revision: 5, in_force: "opened" }), "opened");
  assert.deepEqual(selectThresholdShare(undone), { share: 0.017, status: "current" });
  assert.equal(fitted(undone), "From values up to it 1.70%");
  assert.doesNotMatch(card(undone), /threshold-arrow|data-updating/);
  // Its refresh failing instead leaves the page with no share for it.
  const undoFailed = failEvidence(undoing, "summary", 5, 2, "HTTP 503");
  assert.equal(undoFailed.request.evidence.summary.status, "stale");
  assert.deepEqual(selectThresholdShare(undoFailed), { share: null, status: "unread" });

  // A second edit: the held share is drawn as updating while its refresh is out, and once that
  // fails the page has no share for the model in force.
  const twice = { ...edited, model_revision: 5, in_force: "edited twice" };
  const asking = ask(commitRemote(answered, twice), 5, 2, "edited twice");
  assert.deepEqual(selectThresholdShare(asking), { share: 0.0231, status: "updating" });
  assert.match(card(asking), /data-updating="true" aria-label="2\.31% for an earlier edit, updating">→ 2\.31%/);
  const failed = failEvidence(asking, "summary", 5, 2, "HTTP 503");
  assert.deepEqual(selectThresholdShare(failed), { share: null, status: "unread" });
  assert.equal(fitted(failed), "From values up to it 1.70% → — as edited: not read");
  assert.doesNotMatch(card(failed), /data-updating|now /);

  // Undo back to the first edit: the held answer names it, so its share is current again.
  const back = commitRemote(failed, { ...edited, model_revision: 6 });
  assert.deepEqual(selectThresholdShare(back), { share: 0.0231, status: "current" });

  // A session that is not a splice's has no card.
  assert.equal(selectThresholdShare(createInitialEditorState({ ...edited, splice: undefined })), null);
});

test("a shape that varies with inputs is read at the threshold; a missing band reads as a dash", () => {
  const html = markup("split", null, true, {
    tail_shape: { value: 0.3, lower: null, upper: null, level: 0.95, varies: ["age"] },
  });
  assert.equal(lines(html).at(-1), "Tail shape 0.30 at the threshold 95% — to —");
});

test("a shape read over only the rows the tail can read says so", () => {
  const scope = "at the threshold, over the 300 rows whose inputs the tail can read";
  const html = markup("split", null, true, {
    tail_shape: { value: 0.3, lower: 0.1, upper: 0.5, level: 0.95, varies: ["group"], scope },
  });
  assert.equal(lines(html).at(-1), `Tail shape 0.30 ${scope} 95% 0.10 to 0.50`);
});

test("a shape at a limit of its range says so, with a band only where the payload gives one", () => {
  const none = "At its upper limit 0.4, so no band is given.";
  const withheld = markup("split", null, true, {
    tail_shape: { value: 0.3999999, lower: null, upper: null, level: 0.95, varies: [], limit: none },
  });
  assert.deepEqual(lines(withheld).slice(-2), ["Tail shape 0.40", none]);
  assert.match(withheld, /<div class="threshold-card-line threshold-limit">/);

  const some = "At its lower limit 0 on 500 of the 1,000 rows above the threshold. The band may be unreliable.";
  const partly = markup("layer", null, true, {
    tail_shape: { value: 0.22, lower: 0.17, upper: 0.28, level: 0.95, varies: ["group"], limit: some },
  });
  assert.deepEqual(lines(partly).slice(-2), ["Tail shape 0.22 at the threshold 95% 0.17 to 0.28", some]);

  // The payload decides, never the shown numbers: a shape inside its range keeps its band.
  const inside = markup("split", null, true, {
    tail_shape: { value: 0.001, lower: 0.0001, upper: 0.999, level: 0.95, varies: [], limit: null },
  });
  assert.equal(lines(inside).at(-1), "Tail shape 0.00 95% 0.00 to 1.00");
  assert.doesNotMatch(inside, /threshold-limit/);
  for (const text of [none, some]) assert.deepEqual(spliceBannedWords(text), []);
  assert.match(CONTROL_HELP.splice_threshold.body, /at a limit of its range/);
});

test("shares and the threshold are written plainly", () => {
  assert.deepEqual(
    [0.0404, 0.017, 0.0231, 1, 0, 0.0004, 0.00001234, Number.NaN, null].map(sharePercent),
    ["4.04%", "1.70%", "2.31%", "100.00%", "0.00%", "0.040%", "0.0012%", "—", "—"],
  );
  assert.deepEqual([10000, 0.1 + 0.2, 12500.5, Number.NaN].map(thresholdNumber), ["10000", "0.3", "12500.5", "—"]);
});

test("the card's help is in its title's popover, and every string it shows is neutral", () => {
  const html = markup("layer", spliceSummary("layer", { in_force_share: 0.0231 }), true, { unit: "EUR" });
  assert.match(html, /<span class="threshold-card-title" tabindex="0" data-help-control="splice_threshold">Threshold<\/span>/);
  for (const method of ["split", "layer"]) {
    for (const status of ["current", "updating", "unread"]) {
      const card = thresholdCard(spliceState(method), { share: status === "unread" ? null : 0.03, status });
      assert.deepEqual(spliceBannedWords(shownText(thresholdCardMarkup(card))), [], `${method} ${status}`);
    }
  }
});

test("the chance above's Help reads each link's curve as a binomial model's axis names it", () => {
  const body = CONTROL_HELP.splice_exceedance.body;
  // display.py's labels for a binomial model: logit "relativity of the odds", log "relativity"
  // (the factor on the chance: η −2 moved by 0.5 multiplies the chance by e^0.5), identity
  // "effect on the mean" (the chance), any other link "effect on the <link> scale".
  assert.match(body, /the axis names which/);
  assert.match(body, /on a logit link a relativity of the odds/);
  assert.match(body, /on a log link a relativity of the chance itself/);
  assert.match(body, /on an identity link the amount added to the chance/);
  assert.match(body, /on any other link the effect on that link's scale/);
  // Odds appear in that one clause and nowhere else.
  assert.equal(body.match(/odds/g).length, 1);
});

test("Help explains the threshold, each piece and the layer, in neutral words", () => {
  const keys = ["splice_threshold", "splice_body", "splice_exceedance", "splice_tail", "splice_layer"];
  assert.deepEqual(keys.map((key) => CONTROL_HELP[key].title),
    ["Threshold", "Values up to the threshold", "Chance of passing the threshold", "Values above the threshold", "Layer"]);
  assert.deepEqual(HELP_SECTIONS.find((section) => section.title === "A splice").keys, keys);
  for (const key of keys) {
    assert.deepEqual(spliceBannedWords(`${CONTROL_HELP[key].title} ${CONTROL_HELP[key].body}`), [], key);
  }
});
