// @ts-nocheck
// NEON: which part of the model a curve belongs to: its colour role, its name and its chip.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { CONTROL_HELP } from "../../src/superglm/editor/app/views/help_content.js";
import { partChip, partOf, renderPart } from "../../src/superglm/editor/app/views/part.js";
import { splitTerms } from "./splice_payloads.js";

const CV = { parameter: "scale", parameter_label: "CV", parameter_role: "spread" };
const GLM = { term_label: null, parameter_label: null, parameter_role: null };

test("a splice's term takes its part's colour, whatever the parameter; a SuperLSS's its parameter's; a SuperGLM's none", () => {
  const terms = splitTerms();
  assert.deepEqual(partOf(terms["body.scale:group"]), { role: "body", name: "Values up to 10,000 · CV" });
  assert.deepEqual(partOf(terms["exceedance:age"]), { role: "exceedance", name: "Chance of passing 10,000" });
  assert.deepEqual(partOf(terms["tail.scale:age"]), { role: "tail", name: "Values above 10,000 · Scale" });
  assert.deepEqual(partOf(CV), { role: "spread", name: "CV" });
  assert.equal(partOf(GLM), null);
  assert.equal(partChip(GLM), "");
  assert.match(partChip({ piece: "tail", piece_label: "Values above <1" }), /data-role="tail">Values above &lt;1</);
});

test("the chip and the chart's column drop the last part when a term has none", () => {
  const column = { dataset: {} };
  const chip = { hidden: true, textContent: "" };
  renderPart(column, chip, CV);
  assert.deepEqual([column.dataset.role, chip.hidden, chip.textContent], ["spread", false, "CV"]);
  renderPart(column, chip, GLM);
  assert.deepEqual([column.dataset.role, chip.hidden, chip.textContent], [undefined, true, ""]);
});

test("Help names the parts as summary.py does", () => {
  const source = readFileSync(new URL("../../src/superglm/editor/splice/summary.py", import.meta.url), "utf8");
  const names = [...source.slice(source.indexOf("PIECE_NAMES = {")).split("\n}")[0].matchAll(/"(\w+)": "([^"]+)"/g)];
  assert.equal(names.length, 3);
  for (const [, piece, name] of names) {
    assert.equal(CONTROL_HELP[`splice_${piece}`].title, name.replace("{at}", "the threshold"));
  }
});
