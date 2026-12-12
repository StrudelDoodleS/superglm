// @ts-nocheck
// A splice offers no change that refits: the tool rail and the selection bar show none of the
// controls that make one, from the same structural state as `selectStructuralOff`'s test.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";

import { selectStructuralOff } from "../../src/superglm/editor/app/state/selectors.js";
import { commitRemote, createEditorStore, createInitialEditorState } from "../../src/superglm/editor/app/state/store.js";
import { offeredKnotTool, renderStructuralOff } from "../../src/superglm/editor/app/views/refit_tools.js";
import { renderToolRail } from "../../src/superglm/editor/app/views/tool_rail.js";
import { STRUCTURAL, spliceSnapshot } from "./splice_payloads.js";

const APP = join(import.meta.dirname, "../../src/superglm/editor/app");
const PAGE = readFileSync(join(APP, "index.html"), "utf8");
const PANELS = readFileSync(join(APP, "styles", "panels.css"), "utf8");
const MAIN = readFileSync(join(APP, "main.js"), "utf8");

// A rail radio button, as renderToolRail draws it.
class FakeButton {
  constructor(tool) {
    this.dataset = { tool };
    this.attributes = new Map([["role", "radio"]]);
    this.classList = { toggle() {} };
    this.disabled = false;
    this.tabIndex = -1;
  }

  setAttribute(name, value) {
    this.attributes.set(name, value);
  }

  getAttribute(name) {
    return this.attributes.get(name) ?? null;
  }
}

globalThis.HTMLButtonElement = FakeButton;

const spliceOff = () => selectStructuralOff(createInitialEditorState(spliceSnapshot("split")));
const plainOff = () => selectStructuralOff(createInitialEditorState({ ...spliceSnapshot("split"), unavailable: {}, splice: undefined }));

/** Every opening tag of the page that carries `data-refits`, named by its id or rail tool. */
function refitControls() {
  return [...PAGE.matchAll(/<[a-z][a-z0-9]*\b[^>]*>/g)]
    .map(([tag]) => tag)
    .filter((tag) => /\sdata-refits[\s>=]/.test(tag))
    .map((tag) => tag.match(/\sid="([^"]+)"/)?.[1] ?? `tool:${tag.match(/\sdata-tool="([^"]+)"/)?.[1]}`);
}

test("every control of the top bar, the tool rail, the selection bar and Settings that refits carries the mark, and no other", () => {
  assert.deepEqual(refitControls(), [
    "refitPendingAction",
    "tool:knots",
    "freeLevelsToggle",
    "unsmoothedToggle",
    "selectionRefitBreak",
    "selectionRefitLabel",
    "collapseLevels",
    "ungroupLevels",
    "setReference",
    "makeSpecial",
    "returnToCurve",
    "shapeFlat",
    "shapeLine",
    "shapeQuadratic",
    "shapeCubic",
    "shapeJoinSeparator",
    "shapeJoin",
    "ruleRow",
    "pickedRow",
    "settingsRefitHeading",
    "settingRefitEveryChangeRow",
    "settingKeepReferenceRow",
  ]);
});

test("on a splice the page hides every marked control, and on any other session none", () => {
  // The stylesheet hides the marked controls exactly while the root carries the sentence.
  assert.match(PANELS, /:root\[data-structural-off\] \[data-refits\] \{\s*display: none !important;\s*\}/);
  const root = { dataset: {} };
  renderStructuralOff(root, spliceOff());
  assert.equal(root.dataset.structuralOff, STRUCTURAL);
  renderStructuralOff(root, plainOff());
  assert.equal("structuralOff" in root.dataset, false);
});

test("on a splice the rail's Knots tool is off with the session's sentence, whatever the term offers", () => {
  const buttons = ["select", "move", "zoom", "handles", "knots"].map((tool) => new FakeButton(tool));
  const rail = { querySelectorAll: () => buttons };
  const knots = buttons.at(-1);
  const termTool = { available: true, reason: null };

  const off = offeredKnotTool(spliceOff(), termTool);
  renderToolRail(rail, { mode: "knots", handlesAvailable: true, knotsAvailable: off.available, knotsReason: off.reason });
  assert.equal(knots.getAttribute("aria-disabled"), "true");
  assert.equal(knots.dataset.popoverBody, STRUCTURAL);
  // A stored Knots mode shows as Select.
  assert.equal(buttons[0].getAttribute("aria-checked"), "true");
  assert.equal(knots.getAttribute("aria-checked"), "false");

  const on = offeredKnotTool(plainOff(), termTool);
  renderToolRail(rail, { mode: "knots", handlesAvailable: true, knotsAvailable: on.available, knotsReason: on.reason });
  assert.equal(knots.getAttribute("aria-disabled"), "false");
  assert.equal(knots.getAttribute("aria-checked"), "true");
});

// main.js's own lines that keep the root's mark in step with the store, run over a real store.
const GATE_FROM = "// A session that offers no change that refits hides every control that makes one.";
const GATE_TO = "renderThresholdCard(selectThresholdCardState(store.getState()));";
function wireGate(store, root) {
  const start = MAIN.indexOf(GATE_FROM);
  const end = MAIN.indexOf(GATE_TO, start);
  assert.ok(start >= 0 && end > start, "main.js holds the refit gate's wiring");
  Function("store", "selectStructuralOff", "renderStructuralOff", "document", MAIN.slice(start, end))(
    store, selectStructuralOff, renderStructuralOff, { documentElement: root },
  );
}

test("the page marks its root when a splice's snapshot arrives, and clears it when one that refits does", () => {
  // The page starts with no snapshot, as it does before the first state reaches it.
  const root = { dataset: {} };
  const store = createEditorStore(createInitialEditorState());
  wireGate(store, root);
  assert.equal(root.dataset.structuralOff, undefined);

  store.update((state) => commitRemote(state, spliceSnapshot("split")));
  assert.equal(root.dataset.structuralOff, STRUCTURAL);

  const ordinary = { ...spliceSnapshot("split", { model_revision: 5 }), splice: undefined, unavailable: undefined };
  store.update((state) => commitRemote(state, ordinary));
  assert.equal(root.dataset.structuralOff, undefined);

  // A page that opens on a splice's snapshot is marked at once.
  const opened = { dataset: {} };
  wireGate(createEditorStore(createInitialEditorState(spliceSnapshot("layer"))), opened);
  assert.equal(opened.dataset.structuralOff, STRUCTURAL);
});
