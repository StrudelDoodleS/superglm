// @ts-nocheck
// An interaction shown beside the terms: what the chart shows, and where the view puts it.
import assert from "node:assert/strict";
import test from "node:test";

import { interactionLayout, readoutLines } from "../../src/superglm/editor/app/chart/interaction_chart.js";
import { FEATURE_VIEW, showFeature } from "../../src/superglm/editor/app/state/feature_view.js";
import { selectActiveTermName } from "../../src/superglm/editor/app/state/selectors.js";
import { commitLocalView, commitRemote, createInitialEditorState } from "../../src/superglm/editor/app/state/store.js";

const VIEW = {
  title: "age × area", kind: "curve per level", x: [18, 50, 90], levels: null, x_label: "age",
  y_label: "relativity", bands: ["A", "B", "C"], band_label: "area", reference: "B",
  series: [[1.2, 1, 0.8], [1, 1, 1], [0.9, 1.1, 1.3]], gap: [[1.5, 1.2, 1], null, [0.7, 0.9, 1.4]],
  rules: null, display: { kind: "relativity", link: "log" }
};
const TERM = { kind: "spline", term_type: "spline", x: [1], y: [1], original_y: [1], levels: null, impact: {} };

function snapshot(interactions = { "age:area": VIEW }, revision = 1) {
  return {
    model_revision: revision, selected_term: "age", terms: { age: TERM, area: TERM },
    selection: { age: [], area: [] }, interactions, undo_redo: { undo: null, redo: null },
    timeline: [{ kind: "marker" }], in_force_is_original: true
  };
}

test("the chart shows a term or an interaction, moved through its table, and names no term on an interaction", () => {
  const opened = createInitialEditorState(snapshot());
  assert.deepEqual(opened.view.feature, { kind: "term", name: "age" });
  for (const from of FEATURE_VIEW.states) {
    for (const [event, to] of Object.entries(FEATURE_VIEW.moves[from])) {
      const start = showFeature(opened, { kind: from, name: from === "term" ? "area" : "age:area" });
      const moved = showFeature(start, { kind: event, name: event === "term" ? "age" : "age:area" });
      assert.equal(moved.view.feature.kind, to, `${from} --${event}-->`);
    }
  }
  const shown = showFeature(opened, { kind: "interaction", name: "age:area" });
  assert.equal(selectActiveTermName(shown), "");
  assert.equal(showFeature(opened, { kind: "interaction", name: "missing" }), opened);
  // A term's row shows the term, and a snapshot that drops the interaction falls back to a term.
  assert.deepEqual(commitLocalView(shown, "area", []).view.feature, { kind: "term", name: "area" });
  assert.deepEqual(commitRemote(shown, snapshot({ "age:area": VIEW }, 2)).view.feature, shown.view.feature);
  assert.deepEqual(commitRemote(shown, snapshot({}, 2)).view.feature, { kind: "term", name: "age" });
});

test("the gap strip sits under the curves on one x axis, and the readout names each band's value and gap", () => {
  const layout = interactionLayout(VIEW, { width: 900, height: 520 }, null);
  assert.deepEqual([layout.baseXMin, layout.baseXMax], [18, 90]);
  assert.ok(layout.strip.top > layout.curves.top + layout.curves.height);
  assert.ok(layout.strip.yMin <= 0.7 && layout.strip.yMax >= 1.5);
  const zoomed = interactionLayout(VIEW, { width: 900, height: 520 }, { xMin: 30, xMax: 60, yMin: 0.9, yMax: 1.1 });
  assert.deepEqual([zoomed.xMin, zoomed.curves.yMin, zoomed.strip.yMin], [30, 0.9, layout.strip.yMin]);
  assert.deepEqual(readoutLines(VIEW, 1), [
    "age 50", "area A: 1 · gap 1.2", "area B: 1 · reference", "area C: 1.1 · gap 0.9"
  ]);
  const slices = { ...VIEW, levels: ["a", "b", "c"], x: [0, 1, 2], bands: [2.25, 5, 7.5], reference: 2.25 };
  assert.deepEqual([interactionLayout(slices, { width: 900, height: 520 }, null).baseXMin, readoutLines(slices, 2)[0]], [-0.5, "c"]);
  assert.equal(readoutLines(slices, 0)[1], "area 2.25: 1.2 · gap 1.5");
});
