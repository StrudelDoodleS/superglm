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
import { shownText, spliceBannedWords, spliceState, spliceSummary } from "./splice_payloads.js";

const markup = (method, summary = null, current = true, overrides = {}) =>
  thresholdCardMarkup(thresholdCard(spliceState(method, overrides), summary, current));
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
    "Above 4.04% of rows",
    "Fitted 4.04%",
    "Tail shape 0.22 95% 0.15 to 0.31",
  ]);
});

test("a layer card says the share above comes from the body", () => {
  assert.deepEqual(lines(markup("layer", spliceSummary("layer"))), [
    "Threshold Layer",
    "10000 Threshold",
    "Above 4.04% of rows",
    "From the body 1.70%",
    "Tail shape 0.22 95% 0.15 to 0.31",
  ]);
});

test("the arrow shows the share in force only when it differs from the fitted share as shown", () => {
  // Mock-up 1b: Mean × 1.1 on every body row of the layer splice.
  const moved = markup("layer", spliceSummary("layer", { in_force_share: 0.0231 }));
  assert.equal(lines(moved)[3], "From the body 1.70% → 2.31% now 2.31%, as edited");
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
  assert.equal(thresholdCard(spliceState("layer"), spliceSummary("layer"), false).updating, true);
});

test("a shape that varies with inputs is read at the threshold; a missing band reads as a dash", () => {
  const html = markup("split", null, true, {
    tail_shape: { value: 0.3, lower: null, upper: null, level: 0.95, varies: ["age"] },
  });
  assert.equal(lines(html).at(-1), "Tail shape 0.30 at the threshold 95% — to —");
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
    const shown = shownText(markup(method, spliceSummary(method, { in_force_share: 0.03 }), false));
    assert.deepEqual(spliceBannedWords(shown), [], method);
  }
});

test("Help explains the threshold, each piece and the layer, in neutral words", () => {
  const keys = ["splice_threshold", "splice_body", "splice_exceedance", "splice_tail", "splice_layer"];
  assert.deepEqual(keys.map((key) => CONTROL_HELP[key].title),
    ["Threshold", "Body", "Chance above threshold", "Tail", "Layer"]);
  assert.deepEqual(HELP_SECTIONS.find((section) => section.title === "A splice").keys, keys);
  for (const key of keys) {
    assert.deepEqual(spliceBannedWords(`${CONTROL_HELP[key].title} ${CONTROL_HELP[key].body}`), [], key);
  }
});
