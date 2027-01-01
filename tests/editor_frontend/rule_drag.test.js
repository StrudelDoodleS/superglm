// @ts-nocheck
// Where a dragged rule end, place or cap bound settles, and the change its drop stages.
import assert from "node:assert/strict";
import test from "node:test";

import { dragTo, droppedChange, grabMark } from "../../src/superglm/editor/app/rule_drag.js";

const PLOT = { left: 100, right: 300, top: 0, bottom: 100 };

// A spline on 0 to 100 drawn from xMin to xMax over the plot, its y-axis from 0.5 to 1.5.
function numeric(rules, points = [], { xMin = 0, xMax = 100, xStep = 20 } = {}) {
  const sx = (x) => PLOT.left + ((x - xMin) / (xMax - xMin)) * (PLOT.right - PLOT.left);
  const term = { x: [0, 25, 50, 75, 100], levels: null, marks: { rules: [], found: [], declared: { rules, points } } };
  return { term, view: { x: term.x, displayToSourceIndices: term.x.map((_, i) => [i]) }, sx, plot: PLOT, xMin, xMax, xStep, yMin: 0.5, yMax: 1.5 };
}

// Press the mark where `from` is drawn, drag it to where `to` is, and drop it. The drag takes the
// end's place from the term, not from the press.
function drop(frame, mark, from, to) {
  const drag = grabMark(frame, mark, { x: frame.sx(from) });
  const step = dragTo(drag, { x: frame.sx(to), y: 0 });
  Object.assign(drag, step);
  return { to: step.moved.to, beside: step.beside, change: droppedChange(drag) };
}

test("an end snaps to a tenth of the tick step drawn, finer zoomed in and inside the range shown, and to a level or its group", () => {
  const rules = [{ kind: "increasing", lo: 20, hi: null }];
  const end = { ruleIndex: "0", ruleEnd: "lo" };
  assert.equal(drop(numeric(rules), end, 20, 33.3).to, 34);
  assert.equal(drop(numeric(rules, [], { xMin: 30, xMax: 40, xStep: 2 }), end, 30, 33.33).to, 33.4);
  assert.equal(drop(numeric(rules, [], { xMin: 30, xMax: 40, xStep: 2 }), end, 30, 45).to, 40);
  // A limit is a clean snap past the other end.
  const past = (lo) => drop(numeric([{ kind: "increasing", lo, hi: 5 }], [], { xMin: 0, xMax: 10, xStep: 1 }), { ruleIndex: "0", ruleEnd: "hi" }, 5, 0).to;
  assert.deepEqual([3.1, 0.2, 0.7].map(past), [3.2, 0.3, 0.8]);

  // An ordered term with B and C grouped: its own axis names the group by its label.
  const term = {
    levels: ["A", "B", "C", "D"], level_groups: [{ label: "B+C", indices: [1, 2] }],
    rule_tools: { axis: ["A", "B+C", "D"] },
    marks: { rules: [], found: [], declared: { rules: [{ kind: "increasing", lo: "A", hi: null }], points: [] } },
  };
  const sx = (slot) => 100 + 50 * slot;
  const frame = { term, view: { x: [0, 1, 2, 3], displayToSourceIndices: [[0], [1], [2], [3]] }, sx, plot: PLOT };
  assert.equal(drop(frame, end, 0, 2.2).to, "B+C");
  // The last level would leave the stretch no step between levels.
  assert.deepEqual(drop(frame, end, 0, 3).change.rules[0], { kind: "increasing", lo: "B+C", hi: null });
  // Zoomed in between two levels, none is shown to drop on, and the drag stages nothing.
  const declared = { rules: [{ kind: "increasing", lo: "B+C", hi: null }], points: [] };
  const zoomed = { ...frame, term: { ...term, marks: { ...term.marks, declared } }, sx: (slot) => -100 + 1000 * slot };
  const drag = grabMark(zoomed, end);
  Object.assign(drag, dragTo(drag, { x: 250, y: 0 }));
  assert.equal(droppedChange(drag), null);
});

test("an end stops at the next rule of its group and keeps its own stretch from closing", () => {
  const rules = [
    { kind: "decreasing", lo: null, hi: 30 },
    { kind: "increasing", lo: 50, hi: 80 },
    { kind: "convex", lo: null, hi: 40 },
  ];
  const frame = numeric(rules);
  const span = ({ to, beside }) => [to, beside];
  assert.deepEqual(span(drop(frame, { ruleIndex: "0", ruleEnd: "hi" }, 30, 70)), [50, true]);
  assert.deepEqual(span(drop(frame, { ruleIndex: "1", ruleEnd: "lo" }, 50, 10)), [30, true]);
  // Its own other end is no rule beside it; it stops a snap step short of it.
  assert.deepEqual(span(drop(frame, { ruleIndex: "1", ruleEnd: "lo" }, 50, 95)), [78, false]);
  // A convex rule is in another group, so a direction rule's end passes its end.
  assert.equal(drop(frame, { ruleIndex: "2", ruleEnd: "hi" }, 40, 60).to, 60);
  // An open side is the axis's end, which the stretch keeps a step short of.
  assert.deepEqual(span(drop(frame, { ruleIndex: "0", ruleEnd: "hi" }, 30, -10)), [2, false]);
  // The rule beside is on the side of the end as declared, though the press snaps past it.
  const close = numeric([{ kind: "decreasing", lo: null, hi: 49 }, { kind: "increasing", lo: 50, hi: null }]);
  assert.deepEqual(span(drop(close, { ruleIndex: "0", ruleEnd: "hi" }, 49, 70)), [50, true]);
  // A place beside it, with its whole search, lies on one side of the end it touches.
  const touching = numeric([{ kind: "decreasing", lo: null, hi: 20 }, { kind: "increasing", lo: { find: [20, 60], name: "p" }, hi: null }]);
  assert.deepEqual(span(drop(touching, { ruleIndex: "0", ruleEnd: "hi" }, 20, 50)), [20, true]);
  assert.deepEqual(span(drop(touching, { ruleIndex: "0", ruleEnd: "hi" }, 20, 10)), [10, false]);
});

test("a dropped end moves every rule that shares it, a dropped place is pinned, and one put back stages nothing", () => {
  const meeting = numeric([{ kind: "decreasing", lo: null, hi: 40 }, { kind: "increasing", lo: 40, hi: null }]);
  assert.deepEqual(drop(meeting, { ruleIndex: "1", ruleEnd: "lo" }, 40, 46).change.rules.map(({ lo, hi }) => [lo, hi]), [[null, 46], [46, null]]);
  assert.equal(drop(meeting, { ruleIndex: "1", ruleEnd: "lo" }, 40, 40.4).change, null);

  const place = { find: [20, 60], name: "p" };
  const found = numeric([{ kind: "decreasing", lo: null, hi: place }, { kind: "increasing", lo: place, hi: null }], [{ kind: "kink", at: 90 }]);
  const { change } = drop(found, { ruleIndex: "0", ruleList: "rules", ruleEnd: "hi" }, 40, 51);
  assert.deepEqual(change, { rules: [{ kind: "decreasing", lo: null, hi: 52 }, { kind: "increasing", lo: 52, hi: null }], points: [{ kind: "kink", at: 90 }] });
  assert.deepEqual(drop(found, { ruleIndex: "0", ruleList: "points", ruleEnd: "at" }, 90, 70).change.points, [{ kind: "kink", at: 70 }]);
  // A kink keeps rows on each side, and a place to find counts as its whole search.
  assert.deepEqual(drop(found, { ruleIndex: "0", ruleList: "points", ruleEnd: "at" }, 90, 120).change.points, [{ kind: "kink", at: 98 }]);
  assert.equal(drop(numeric([{ kind: "increasing", lo: place, hi: 80 }]), { ruleIndex: "0", ruleEnd: "hi" }, 80, 10).to, 62);
});

test("a cap's bound moves in steps of 0.01 on its own side of 1, and stops a step short of the other bound", () => {
  const bound = (rule, capBound, y) => {
    const frame = numeric([rule]);
    const drag = grabMark(frame, { ruleIndex: "0", capBound }, { x: 0 });
    // The y-axis runs from 1.5 at the top of the plot to 0.5 at its foot.
    Object.assign(drag, dragTo(drag, { x: 0, y: (1.5 - y) * 100 }));
    return [drag.moved.to, droppedChange(drag)?.rules[0].bounds ?? null];
  };
  const cap = { kind: "cap", bounds: [0.8, 1.25] };
  assert.deepEqual(bound(cap, "floor", 0.873), [0.87, [0.87, 1.25]]);
  assert.deepEqual(bound(cap, "floor", 1.3), [0.99, [0.99, 1.25]]);
  assert.deepEqual(bound(cap, "ceiling", 0.7), [1.01, [0.8, 1.01]]);
  assert.deepEqual(bound(cap, "ceiling", 1.25), [1.25, null]);
  assert.deepEqual(bound({ kind: "cap", bounds: [1, 1.25] }, "ceiling", 0.7)[0], 1.01);
  assert.deepEqual(bound({ kind: "cap", bounds: [0.8, 1] }, "floor", 1.3)[0], 0.99);
  // Short of a bound given finer, it stops at a hundredth, as its tag shows.
  assert.deepEqual(bound({ kind: "cap", bounds: [0.994, 1.5] }, "ceiling", 0.7)[0], 1.01);
  assert.deepEqual(bound({ kind: "cap", bounds: [0.5, 1.004] }, "floor", 1.3)[0], 0.99);
  // One-sided spline caps also stop at 0.99 and 1.01, because a bound of 1 leaves a flat curve.
  assert.deepEqual(bound({ kind: "cap", bounds: [0.8, null] }, "floor", 1.3)[0], 0.99);
  assert.deepEqual(bound({ kind: "cap", bounds: [null, 1.4] }, "ceiling", 0.7)[0], 1.01);
});
