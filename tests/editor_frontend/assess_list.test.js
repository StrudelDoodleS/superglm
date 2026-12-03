// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import { REPORT_VIEWS } from "../../src/superglm/editor/app/api/contracts.js";
import { LIST_STOP, assessListMarkup, bindAssessList, stepEntry } from "../../src/superglm/editor/app/views/assess_list.js";

test("the list marks the open entry and keeps one tab stop", () => {
  const html = assessListMarkup("diagnose");
  assert.equal((html.match(/aria-current="true"/g) ?? []).length, 1);
  assert.match(html, /data-assess-entry="diagnose"[^>]*aria-current="true"[^>]*tabindex="0"/);
  assert.equal((html.match(/tabindex="0"/g) ?? []).length, 1);
  assert.match(html, /data-popover-title="Smoothing search"/);
});

test("arrow keys, Home and End step through the entries", () => {
  const ids = ["assess", ...REPORT_VIEWS];
  assert.equal(stepEntry(ids, "assess", "ArrowDown"), "validation");
  assert.equal(stepEntry(ids, "assess", "ArrowUp"), "assess");
  assert.equal(stepEntry(ids, "cv", "End"), "diagnose");
  assert.equal(stepEntry(ids, "cv", "Home"), "assess");
  assert.equal(stepEntry(ids, "cv", "a"), null);
});

test("the list hides checks the model does not offer and marks flagged ones", () => {
  const markup = assessListMarkup("assess", { offered: ["check_qq"], flagged: ["check_qq"] });
  assert.match(markup, /data-assess-entry="check_qq"[^>]*data-flagged="true"/);
  assert.match(markup, /data-assess-entry="check_pit"[^>]*hidden/);
  assert.match(markup, /data-assess-group="calibration"[^>]*hidden/);
  assert.match(markup, /data-assess-entry="check_qq"[^>]*aria-label="Q-Q plot, flagged"/);
  assert.doesNotMatch(markup, /data-assess-group="distribution"[^>]*hidden/);
  assert.doesNotMatch(markup, /data-assess-entry="check_qq"[^>]*hidden/);
  // A row neither hidden nor flagged keeps its own name.
  assert.match(markup, /data-assess-entry="validation"[^>]*data-flagged="false"[^>]*aria-label="Validation"/);
  const none = assessListMarkup("assess");
  assert.equal((none.match(/ hidden/g) ?? []).length, 10);
});

// The list on a minimal tree of its rows and groups, which records the row that took focus.
class ListNode {
  constructor(data) {
    this.dataset = { ...data }; this.attrs = new Map(); this.tabIndex = -1; this.children = []; this.focusedRows = null;
  }
  get hidden() { return this.attrs.has("hidden"); }
  set hidden(value) { if (value) this.attrs.set("hidden", ""); else this.attrs.delete("hidden"); }
  setAttribute(name, value) { this.attrs.set(name, String(value)); }
  getAttribute(name) { return this.attrs.has(name) ? this.attrs.get(name) : null; }
  removeAttribute(name) { this.attrs.delete(name); }
  closest(selector) { return selector === "[data-assess-entry]" && this.dataset.assessEntry ? this : null; }
  querySelector(selector) {
    return selector === "[data-assess-entry]:not([hidden])" ? this.children.find((row) => !row.hidden) ?? null : null;
  }
  focus() { this.focusedRows.push(this.dataset.assessEntry); }
}

function fakeList() {
  globalThis.Element = ListNode;
  globalThis.HTMLElement = ListNode;
  const focused = [];
  const ids = ["assess", "validation", "cv", "final", "diagnose", "check_qq", "check_pit", "check_ae", "check_calibration"];
  const rows = ids.map((id) => Object.assign(new ListNode({ assessEntry: id }), { focusedRows: focused }));
  const groups = [["reports", 1, 5], ["distribution", 5, 7], ["calibration", 7, 9]].map(([key, from, to]) =>
    Object.assign(new ListNode({ assessGroup: key }), { children: rows.slice(from, to) }));
  const listeners = new Map();
  const root = {
    querySelector: (selector) => (selector === "[data-assess-entry]" ? rows[0] : null),
    querySelectorAll: (selector) => (selector === "[data-assess-entry]" ? rows : selector === "[data-assess-group]" ? groups : []),
    contains: (node) => rows.includes(node),
    addEventListener: (type, listener) => listeners.set(type, listener),
    removeEventListener: (type) => listeners.delete(type),
  };
  const list = bindAssessList(root, { onOpen: () => {} });
  const row = (id) => rows.find((each) => each.dataset.assessEntry === id);
  const key = (id, name) => listeners.get("keydown")({ key: name, target: row(id), preventDefault() {} });
  const click = (id) => listeners.get("click")({ target: row(id) });
  const stop = () => rows.filter((each) => each.tabIndex === 0).map((each) => each.dataset.assessEntry);
  return { list, row, key, click, stop, focused };
}

const ALL = { offered: ["check_qq", "check_pit", "check_ae", "check_calibration"], flagged: [] };

test("a row the arrows reached keeps the tab stop while a check's flag lands", () => {
  const { list, row, key, stop, focused } = fakeList();
  list.render("check_qq", ALL);
  assert.deepEqual(stop(), ["check_qq"]);
  key("check_qq", "ArrowUp");
  assert.deepEqual(focused, ["diagnose"]);
  assert.deepEqual(stop(), ["diagnose"]);
  // The Q-Q answer flags its check: the flag and the open entry are drawn, the tab stop stays.
  list.render("check_qq", { ...ALL, flagged: ["check_qq"] });
  assert.deepEqual(stop(), ["diagnose"]);
  assert.equal(row("check_qq").dataset.flagged, "true");
  assert.equal(row("check_qq").getAttribute("aria-current"), "true");
  assert.equal(row("diagnose").getAttribute("aria-current"), null);
  // Opening an entry gives it the tab stop.
  list.render("diagnose", ALL);
  assert.deepEqual(stop(), ["diagnose"]);
  key("diagnose", "ArrowDown");
  list.render("diagnose", ALL);
  assert.deepEqual(stop(), ["check_qq"]);
});

test("opening the entry already open gives it back the tab stop the arrows took", () => {
  // A click (or Enter or Space, which a button turns into one) on the open entry draws nothing
  // new, so the list's owner moves the stop itself. Mutation check: leaving the stop on the
  // row the arrows reached keeps it on Smoothing search.
  const { list, key, click, stop } = fakeList();
  list.render("check_qq", ALL);
  key("check_qq", "ArrowUp");
  assert.deepEqual(stop(), ["diagnose"]);
  click("check_qq");
  assert.deepEqual(stop(), ["check_qq"]);
});

test("an offer that hides the row holding the tab stop gives it back to the open entry", () => {
  const { list, key, stop } = fakeList();
  list.render("check_qq", ALL);
  key("check_qq", "ArrowDown");
  assert.deepEqual(stop(), ["check_pit"]);
  list.render("check_qq", { offered: ["check_qq"], flagged: [] });
  assert.deepEqual(stop(), ["check_qq"]);
  // An open check the model does not offer has no row: the Overview holds the stop.
  list.render("check_pit", { offered: ["check_qq"], flagged: [] });
  assert.deepEqual(stop(), ["assess"]);
});

test("the list's tab stop table: every state and event, each move landing where it says", () => {
  assert.deepEqual([...LIST_STOP.states], ["current", "roving"]);
  assert.deepEqual([...LIST_STOP.events].sort(), ["hide", "open", "step"]);
  // Held in each state, then sent each event.
  const into = { current: () => {}, roving: (key) => key("check_qq", "ArrowDown") };
  const send = {
    step: (list, key) => key("check_qq", "ArrowDown"),
    open: (list) => list.render("check_pit", ALL),
    hide: (list) => list.render("check_qq", { offered: ["check_qq"], flagged: [] }),
  };
  for (const state of LIST_STOP.states) {
    for (const event of LIST_STOP.events) {
      const { list, key, stop } = fakeList();
      list.render("check_qq", ALL);
      into[state](key);
      send[event](list, key);
      const target = LIST_STOP.next(state, event) ?? state;
      assert.equal(list.stop().state, target, `${state} --${event}--> ${target}`);
      assert.equal(stop().length, 1);
    }
  }
});

test("given its groups, the list draws the graphs shown, added ones by name, and an Add a graph row at its foot", async () => {
  const { assessGroups } = await import("../../src/superglm/editor/app/state/assess.js");
  const { DEFAULT_GRAPH_CHOICE, chooseGraph } = await import("../../src/superglm/editor/app/state/graph_choice.js");
  const long = "a_very_long_input_name_that_runs_on";
  const choice = chooseGraph(DEFAULT_GRAPH_CHOICE, { type: "add", kind: "check_residual_map", inputs: ["age", long] });
  const groups = assessGroups(choice, ["check_qq", "check_residuals", "check_residual_map"], ["age", long]);
  const markup = assessListMarkup("assess", { offered: ["check_qq", "check_residuals"], flagged: [], groups, addable: true });
  // Only what is shown is drawn: no row is hidden, and a group with none shown is.
  assert.doesNotMatch(markup, /data-assess-entry="[^"]*"[^>]* hidden/);
  assert.match(markup, /data-assess-group="calibration" hidden/);
  assert.doesNotMatch(markup, /data-assess-entry="check_pit"/);
  assert.match(markup, /data-assess-group="residuals"[^]*data-assess-entry="check_residuals"[^]*data-assess-entry="check_residual_map:age\|a_very/);
  // The row's label is cut at 40 characters with an ellipsis; its name and popover keep it whole.
  assert.match(markup, />Residual map · age × a_very_long_input_…</);
  assert.match(markup, new RegExp(`aria-label="Residual map · age × ${long}"`));
  assert.ok(markup.endsWith('<span class="assess-row-label">Add a graph</span><span class="assess-flag" aria-hidden="true"></span></button></div>'));
  assert.doesNotMatch(assessListMarkup("assess", { offered: [], flagged: [], groups, addable: false }), /Add a graph/);
});

test("an open graph that leaves the groups hands the tab stop to a row that is shown", async () => {
  // Opened on the worm plot of region, the list then loses region by Undo or a refit: the view
  // stays open with no row, so the Overview holds the stop, as it does for a check not offered,
  // and a stop the arrows left on that row goes back there too. Mutation check: reading every
  // entry as shown under the groups left every row at -1.
  const { assessGroups } = await import("../../src/superglm/editor/app/state/assess.js");
  const { DEFAULT_GRAPH_CHOICE, chooseGraph } = await import("../../src/superglm/editor/app/state/graph_choice.js");
  globalThis.Element = ListNode;
  globalThis.HTMLElement = ListNode;
  const focused = [];
  let rows = [];
  let groups = [];
  const listeners = new Map();
  // A root whose markup is read back into its rows and groups, as a page's would be.
  const root = {
    set innerHTML(markup) {
      groups = [];
      rows = [];
      for (const [, attrs, inner] of markup.matchAll(/<div class="assess-group[^"]*"([^>]*)>([^]*?)<\/div>/g)) {
        const key = /data-assess-group="([^"]*)"/.exec(attrs)?.[1];
        const own = [...inner.matchAll(/data-assess-entry="([^"]*)"/g)].map(([, id]) => Object.assign(new ListNode({ assessEntry: id }), { focusedRows: focused }));
        if (key) groups.push(Object.assign(new ListNode({ assessGroup: key }), { children: own }));
        rows.push(...own);
      }
      const overview = /^<button[^>]*data-assess-entry="([^"]*)"/.exec(markup)?.[1];
      rows.unshift(Object.assign(new ListNode({ assessEntry: overview }), { focusedRows: focused }));
    },
    querySelectorAll: (selector) => (selector === "[data-assess-entry]" ? rows : selector === "[data-assess-group]" ? groups : []),
    contains: (node) => rows.includes(node),
    addEventListener: (type, listener) => listeners.set(type, listener),
    removeEventListener: (type) => listeners.delete(type),
  };
  const list = bindAssessList(root, { onOpen: () => {} });
  const stop = () => rows.filter((each) => each.tabIndex === 0).map((each) => each.dataset.assessEntry);
  const key = (id, name) => listeners.get("keydown")({ key: name, target: rows.find((each) => each.dataset.assessEntry === id), preventDefault() {} });
  const choice = chooseGraph(DEFAULT_GRAPH_CHOICE, { type: "add", kind: "check_worm", inputs: ["region"] });
  const offered = ["check_qq", "check_worm"];
  const withRegion = { offered, flagged: [], groups: assessGroups(choice, offered, ["region"]), addable: true };
  const without = { ...withRegion, groups: assessGroups(choice, offered, []) };
  const worm = withRegion.groups.flatMap((group) => group.entries).find((entry) => entry.id.startsWith("check_worm:")).id;
  list.render(worm, withRegion);
  assert.deepEqual(stop(), [worm]);
  list.render(worm, without);
  assert.ok(!rows.some((row) => row.dataset.assessEntry === worm));
  assert.deepEqual(stop(), ["assess"]);
  // A stop the arrows moved onto the worm's row goes back to the open entry once the row is gone.
  list.render("check_qq", withRegion);
  key("check_qq", "End");
  key("add-graph", "ArrowUp");
  assert.deepEqual(stop(), [worm]);
  list.render("check_qq", without);
  assert.deepEqual(stop(), ["check_qq"]);
});
