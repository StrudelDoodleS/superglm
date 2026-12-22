// @ts-nocheck
// Where a term's rules and places go on the chart, and what their popovers say.
import assert from "node:assert/strict";
import test from "node:test";

import {
  BRACKET_ROW,
  anchorMarks,
  fittedLabel,
  nearRuns,
  ruleBrackets,
  ruleContacts,
  ruleHelp,
  searchDepths,
  spanRows,
  stripHeight,
  termPlaces,
  withWaitingRules,
} from "../../src/superglm/editor/app/chart/rule_marks.js";

const rule = (label, lo = null, hi = null) => ({ text: label, label, lo, hi });
const marks = (rules, held = null, found = []) => ({ rules, held, found });
const numeric = { x: [18, 40, 90], x_domain: [18, 90], displayToSourceIndices: [[0], [1], [2]] };
const LEVELS = ["A", "B", "C", "D", "unknown"];
const ordered = (rules, groups = []) => ({
  levels: LEVELS, level_groups: groups, shape: { specials: ["unknown"] }, marks: marks(rules),
});
const slots = { x: [0, 1, 2, 3, 4], x_domain: [-0.5, 4.5], displayToSourceIndices: [[0], [1], [2], [3], [4]] };

test("a rule's contacts are the fit's own, clipped to the axis, and gone while the curve changes", () => {
  const binding = {
    available: true, note: "Places.",
    points: [{ x: 10, boundary: "up" }, { x: 25, boundary: "up" }, { x: 40, boundary: "down" }],
    spans: [{ lo: 10, hi: 30, boundary: "up" }, { lo: 60, hi: 95, boundary: "down" }]
  };
  const step = { ...rule("max_step"), binding };
  const term = { marks: marks([step], true) };
  // Two stretches stay two, and a place on its own bar has no dot.
  assert.deepEqual(ruleContacts(step, term, numeric), {
    points: [{ x: 40, boundary: "down" }],
    spans: [{ lo: 18, hi: 30, boundary: "up" }, { lo: 60, hi: 90, boundary: "down" }]
  });
  assert.match(ruleHelp(step, term), /faster than this\. Places\.$/);
  const none = { points: [], spans: [] };
  for (const changed of [{ edited: true }, { pending: { marks: marks([]) } }, { pending: { ranges: [1] } }]) {
    assert.deepEqual(ruleContacts(step, { ...term, ...changed }, numeric), none);
    assert.match(ruleHelp(step, { ...term, ...changed }), /Refit to see where it binds\.$/);
  }
  assert.deepEqual(ruleContacts({ ...step, waiting: true }, term, numeric), none);
  assert.deepEqual(ruleContacts(rule("increasing"), term, numeric), none);
  const refused = { ...step, binding: { available: false, points: [], spans: [], note: "No record." } };
  assert.deepEqual(ruleContacts(refused, term, numeric), none);
  assert.match(ruleHelp(refused, term), /No record\.$/);
  const free = { ...step, binding: { ...binding, points: [], spans: [] } };
  assert.match(ruleHelp(free, { marks: marks([free], false) }), /without being held\.$/);
});

test("an anchor is a mark at its point and relativity, not a rule over the whole axis", () => {
  const anchor = { ...rule("anchor(at=40, value=1.2)"), at: 40, value: 1.2, index: 0 };
  const term = { marks: marks([anchor], true), rule_tools: { cap_handles: true } };
  assert.deepEqual(ruleBrackets(term, numeric), []);
  assert.equal(stripHeight(ruleBrackets(term, numeric)), 0);
  assert.deepEqual(anchorMarks(term, numeric), [{ rule: anchor, x: 40, y: 1.2 }]);
  // On a curve drawn on another average only its x is where it says.
  assert.equal(anchorMarks({ ...term, rule_tools: { cap_handles: false } }, numeric)[0].y, null);
  assert.deepEqual(anchorMarks(term, { ...numeric, x_domain: [50, 90] }), []);
  assert.equal(ruleHelp(anchor, term), "The fit holds the curve at this point and relativity.");
  assert.match(ruleHelp({ ...anchor, waiting: true }, term), /next Refit\.$/);
});

test("stretches that meet share a row, and a rule on the whole range goes above them", () => {
  assert.deepEqual(spanRows([[18, 90], [18, 46], [46, 90]]), [1, 0, 0]);
  assert.deepEqual(spanRows([[18, 50], [40, 90]]), [0, 1]);
  const brackets = ruleBrackets({
    marks: marks([rule("max_step(0.02, per=1)"), rule("decreasing", null, 46), rule("increasing", 46)]),
  }, numeric);
  assert.deepEqual(brackets.map(({ span, row }) => [span, row]), [[[18, 90], 1], [[18, 46], 0], [[46, 90], 0]]);
  assert.equal(stripHeight(brackets), 2 * BRACKET_ROW);
});

test("a term without rules takes no room and has no places", () => {
  assert.equal(stripHeight(ruleBrackets({}, numeric)), 0);
  assert.deepEqual(termPlaces({}), []);
});

test("an ordered term's stretch ends at its levels, and an open one at the last on the curve", () => {
  const spans = (term, view) => ruleBrackets(term, view).map(({ span }) => span);
  const rules = [rule("flat", "B", "C"), rule("increasing", "C"), rule("cap(0.9, 1.1)")];
  assert.deepEqual(spans(ordered(rules), slots), [[1, 2], [2, 3], [-0.5, 3]]);
  // A group's label is its first level's slot where a stretch starts, and its last's where one ends.
  const groups = [{ label: "B+C", indices: [1, 2] }];
  assert.deepEqual(spans(ordered([rule("flat", "B+C"), rule("flat", null, "B+C")], groups), slots), [[1, 3], [-0.5, 2]]);
  // Drawn collapsed, the group is one slot.
  const collapsed = { x: [0, 1, 2, 3], x_domain: [-0.5, 3.5], displayToSourceIndices: [[0], [1, 2], [3], [4]] };
  assert.deepEqual(spans(ordered([rule("increasing", "B+C")], groups), collapsed), [[1, 2]]);
});

test("a label that does not fit is shortened, and dropped where nothing fits", () => {
  const measure = (label) => label.length;
  assert.equal(fittedLabel("increasing", 10, measure), "increasing");
  assert.equal(fittedLabel("increasing", 5, measure), "incr…");
  assert.equal(fittedLabel("increasing", 1, measure), "");
});

test("a rule's popover says what it asks, and whether the fit holds the curve to it", () => {
  const up = rule("increasing");
  const says = (one, held, others = [], display = undefined) =>
    ruleHelp(one, { marks: marks([one, ...others], held), display });
  assert.equal(says(up, null), "The fit keeps the curve from falling here.");
  assert.match(says(up, false), /here\. The curve keeps to the rule without being held\.$/);
  assert.match(says(up, true), /The rule holds the curve in places\.$/);
  assert.match(says(up, true, [rule("flat", 1, 2)]), /This term's rules hold the curve in places\.$/);
  assert.equal(says(rule("flat", 1, 2), true), "The fit keeps the curve level here.");
  assert.match(says(rule("max_step(0.02, per=1)"), null), /changing faster/);
  assert.match(says(rule("convex"), null), /downward here, on the log scale\.$/);
  assert.match(says(rule("convex"), null, [], { kind: "additive" }), /downward here\.$/);
});

const position = (at, criterion) => ({
  position: at, label: `${at}`, criterion, about_as_well: criterion !== null && criterion <= 4,
});
const search = { position: 46, label: "46", cutoff: 4, sentences: ["It landed at 46."] };

test("a found jump is one place, and a found rule end another", () => {
  const points = [{ kind: "jump", at: 31, title: "jump at 31", label: "jump ×1.2", sentence: "At 31, up." }];
  const jump = { ...search, position: 31, label: "31", sentences: ["The search."] };
  const places = termPlaces({ points, marks: marks([], null, [jump, search]) });
  assert.deepEqual(places.map(({ at, title, label, body }) => [at, title, label, body]), [
    [31, "jump at 31", "jump ×1.2", "At 31, up. The search."],
    [46, "change point at 46", "", "It landed at 46."],
  ]);
  // A typed one differs by the search alone.
  assert.equal(termPlaces({ points })[0].found, undefined);
});

test("the band covers each run of positions that fit about as well, and the strip stops at the cut-off's fourfold", () => {
  const positions = [position(30, 2), position(34, 9), position(38, 1), position(42, 0), position(46, 99), position(50, null)];
  assert.deepEqual(nearRuns(positions).map((run) => run.map((p) => p.position)), [[30, 30], [38, 42]]);
  const { cutoff, tried } = searchDepths({ ...search, positions });
  assert.equal(cutoff, 0.25);
  assert.deepEqual(tried.map(({ depth }) => depth), [2 / 16, 9 / 16, 1 / 16, 0, 1]);
});

test("a waiting change's rules and places are drawn in place of those in force, each end to find in the middle of its search", () => {
  const sought = { find: [30, 50], name: "turn" };
  const waiting = { ...rule("decreasing", null, sought), waiting: true };
  const points = [{ kind: "jump", at: { find: null, name: "reform" }, waiting: true }, { kind: "kink", at: 60, waiting: true }];
  const term = withWaitingRules({
    marks: marks([rule("increasing")], true), points: [],
    pending: { marks: marks([rule("cap(0.5, 2)"), waiting, { ...rule("increasing", sought), waiting: true }], true), points },
  });
  const brackets = ruleBrackets(term, numeric);
  assert.deepEqual(brackets.map(({ rule: { label }, span }) => [label, span]), [
    ["cap(0.5, 2)", [18, 90]], ["decreasing", [18, 40]], ["increasing", [40, 90]],
  ]);
  assert.match(ruleHelp(waiting, term), /from rising here\. It applies at the next Refit\.$/);
  assert.deepEqual(termPlaces(term).map(({ title, label, body }) => [title, label, body]), [
    ["jump · waiting for refit", "jump", "The next Refit finds its place."],
    ["kink · waiting for refit", "kink", "It applies at the next Refit."],
    ["change point · waiting for refit", "", "The next Refit finds its place from 30 to 50."],
  ]);
  // A waiting change to anything else leaves the rules in force.
  assert.equal(withWaitingRules({ ...term, pending: { groups: null } }).marks.rules.length, 3);
});
