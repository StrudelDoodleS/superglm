// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import {
  hasParameters,
  parameterGroups,
  pieceGroups,
  shapeRow,
} from "../../src/superglm/editor/app/views/feature_groups.js";
import { layerTerms, spliceBannedWords, spliceState, splitTerms } from "./splice_payloads.js";

const term = (parameter, label, role, bare) => ({
  kind: "spline",
  term_type: "spline",
  parameter,
  parameter_label: label,
  parameter_role: role,
  term_label: bare,
});

const LSS_TERMS = {
  "mean:age": term("mean", "Mean", "average", "age"),
  "scale:age": term("scale", "CV", "spread", "age"),
  "mean:region": term("mean", "Mean", "average", "region"),
  "scale:region": term("scale", "CV", "spread", "region"),
};

test("a payload with parameter roles has parameters; a SuperGLM payload has none", () => {
  assert.equal(hasParameters(LSS_TERMS), true);
  assert.equal(hasParameters({ age: { kind: "spline", term_type: "spline" } }), false);
  assert.equal(hasParameters({}), false);
});

test("groups follow the payload, each parameter first where it first appears", () => {
  assert.deepEqual(parameterGroups(LSS_TERMS), [
    { key: "mean", label: "Mean", role: "average", terms: ["mean:age", "mean:region"] },
    {
      key: "scale", label: "CV", role: "spread",
      terms: ["scale:age", "scale:region"],
    },
  ]);
});

test("a CV group that is listed first stays first", () => {
  const terms = {
    "scale:age": LSS_TERMS["scale:age"],
    "mean:age": LSS_TERMS["mean:age"],
  };
  assert.deepEqual(parameterGroups(terms).map((group) => group.key), ["scale", "mean"]);
});

test("generic wording and a frequency model name their own parameters", () => {
  const generic = {
    "mean:x": term("mean", "Mean", "average", "x"),
    "scale:x": term("scale", "CV", "spread", "x"),
  };
  assert.deepEqual(parameterGroups(generic).map((group) => group.label), ["Mean", "CV"]);
  const counts = {
    "mean:x": term("mean", "Mean", "average", "x"),
    "theta:x": term("theta", "Overdispersion", "spread", "x"),
  };
  assert.deepEqual(
    parameterGroups(counts).map((group) => [group.label, group.role]),
    [["Mean", "average"], ["Overdispersion", "spread"]],
  );
});

test("a term without parameter fields in a mixed payload is left out of every group", () => {
  const groups = parameterGroups({ ...LSS_TERMS, stray: { kind: "spline" } });
  assert.equal(groups.flatMap((group) => group.terms).includes("stray"), false);
});

// A splice's groups as [heading, terms, role, piece] with the locked row's name, if any.
const pieceView = (groups) => groups.map(([heading, names, role, piece, locked]) => [
  piece.label, heading, names, role ?? null, locked?.name ?? null,
]);

test("a split splice groups by piece in the splice's order, then by parameter, whatever the payload order", () => {
  const groups = pieceGroups(splitTerms(), spliceState("split"));
  assert.deepEqual(pieceView(groups), [
    ["Values up to 10,000", "Mean", ["body.mean:age", "body.mean:group"], null, null],
    ["Values up to 10,000", "CV", ["body.scale:group"], null, null],
    ["Chance of passing 10,000", "", ["exceedance:age", "exceedance:group", "exceedance:region"], null, null],
    ["Values above 10,000", "Scale", ["tail.scale:age", "tail.scale:group"], null, null],
    ["Values above 10,000", "Shape", [], null, "one value"],
  ]);
  // Every group of a piece shares one heading, with its note.
  assert.deepEqual(
    [...new Map(groups.map(([, , , piece]) => [piece.key, piece])).values()],
    [
      { key: "body", label: "Values up to 10,000", note: "How large an ordinary value is · Gamma" },
      { key: "exceedance", label: "Chance of passing 10,000", note: "How often a value goes above · odds" },
      { key: "tail", label: "Values above 10,000", note: "How large a large value is · generalised Pareto" },
    ],
  );
});

test("a layer splice has no group for the chance of passing the threshold", () => {
  const groups = pieceGroups(layerTerms(), spliceState("layer"));
  assert.deepEqual(pieceView(groups).map(([piece, heading]) => `${piece} › ${heading}`), [
    "Values up to 10,000 › Mean", "Values up to 10,000 › CV", "Values above 10,000 › Scale", "Values above 10,000 › Shape",
  ]);
});

test("the tail's shape is a locked row with its value and band; a shape with inputs names them", () => {
  const [, , , , locked] = pieceGroups(splitTerms(), spliceState("split")).at(-1);
  assert.deepEqual(locked, {
    name: "one value",
    kind: "95% 0.15 to 0.31",
    value: "0.22",
    label: "Tail shape 0.22, 95% 0.15 to 0.31. Locked: the shape is not edited here.",
  });
  assert.deepEqual(shapeRow({ value: 0.1849, lower: null, upper: 0.3, level: 0.9, varies: ["age", "group"] }), {
    name: "varies with age, group",
    kind: "90% — to 0.30",
    value: "0.18",
    label: "Tail shape 0.18 at the threshold, 90% — to 0.30. Locked: the shape is not edited here.",
  });
});

test("the locked row of a shape at a limit gives no band, and its label says why", () => {
  const limit = "At its upper limit 1, so no band is given.";
  assert.deepEqual(shapeRow({ value: 0.999999, lower: null, upper: null, level: 0.95, varies: [], limit }), {
    name: "one value",
    kind: "no band",
    value: "1.00",
    label: "Tail shape 1.00. At its upper limit 1, so no band is given. Locked: the shape is not edited here.",
  });
  const some = "At its lower limit 0 on 500 of the 1,000 rows above the threshold. The band may be unreliable.";
  assert.deepEqual(shapeRow({ value: 0.22, lower: 0.17, upper: 0.28, level: 0.95, varies: ["group"], limit: some }), {
    name: "varies with group",
    kind: "95% 0.17 to 0.28",
    value: "0.22",
    label: `Tail shape 0.22 at the threshold, 95% 0.17 to 0.28. ${some} Locked: the shape is not edited here.`,
  });
});

test("every heading and locked row a splice's list shows is neutral", () => {
  for (const method of ["split", "layer"]) {
    const groups = pieceGroups(method === "split" ? splitTerms() : layerTerms(), spliceState(method));
    const text = groups.flatMap(([heading, , , piece, locked]) => [
      heading, piece.label, piece.note, locked?.name ?? "", locked?.kind ?? "", locked?.label ?? "",
    ]).join(" ");
    assert.deepEqual(spliceBannedWords(text), [], method);
  }
});
