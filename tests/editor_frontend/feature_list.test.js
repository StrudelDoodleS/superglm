// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import {
  bindFeatureList,
  filterFeatures,
  foldKeys,
  readFeatureListOpen,
  renderFeatureList,
  storeFeatureListOpen,
  stripLabel,
} from "../../src/superglm/editor/app/views/feature_list.js";
import { pieceGroups, withInteractions } from "../../src/superglm/editor/app/views/feature_groups.js";
import { layerTerms, spliceBannedWords, spliceState, splitTerms } from "./splice_payloads.js";

// A small DOM: enough tree, selectors and focus bookkeeping for the list.
class FakeDocument {
  constructor() {
    this.activeElement = null;
  }

  createElement(tagName) {
    return new FakeElement(tagName, this);
  }

  createElementNS(_namespace, tagName) {
    return new FakeElement(tagName, this);
  }
}

class FakeElement {
  constructor(tagName, ownerDocument) {
    this.tagName = tagName.toUpperCase();
    this.ownerDocument = ownerDocument;
    this.dataset = {};
    this.attributes = new Map();
    this.children = [];
    this.parentNode = null;
    this.listeners = new Map();
    this.textContent = "";
    this.className = "";
    this.tabIndex = -1;
    this.value = "";
    this.scrolls = [];
    this.isContentEditable = false;
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }

  getAttribute(name) {
    return this.attributes.get(name) ?? null;
  }

  append(...nodes) {
    for (const node of nodes) {
      node.parentNode = this;
      this.children.push(node);
    }
  }

  appendChild(node) {
    this.append(node);
    return node;
  }

  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }

  contains(node) {
    return node === this || this.children.some((child) => child.contains(node));
  }

  descendants() {
    return this.children.flatMap((child) => [child, ...child.descendants()]);
  }

  matches(selector) {
    const row = this.dataset.term !== undefined || this.dataset.interaction !== undefined;
    if (selector === "[data-term]") return this.dataset.term !== undefined;
    if (selector === "[data-term], [data-interaction]") return row;
    if (selector === "[data-fold]") return this.dataset.fold !== undefined;
    if (selector === "[data-term], [data-interaction], [data-fold]") return row || this.dataset.fold !== undefined;
    if (selector === ':is([data-term], [data-interaction])[tabindex="0"]') return row && this.tabIndex === 0;
    if (selector === '[aria-current="true"]') return this.getAttribute("aria-current") === "true";
    throw new Error(`fake DOM cannot match ${selector}`);
  }

  querySelectorAll(selector) {
    return this.descendants().filter((node) => node.matches(selector));
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }

  closest(selector) {
    if (this.matches(selector)) return this;
    return this.parentNode ? this.parentNode.closest(selector) : null;
  }

  focus() {
    this.ownerDocument.activeElement = this;
  }

  scrollIntoView(options) {
    this.scrolls.push(options);
  }

  addEventListener(name, listener) {
    const listeners = this.listeners.get(name) ?? new Set();
    listeners.add(listener);
    this.listeners.set(name, listeners);
  }

  removeEventListener(name, listener) {
    this.listeners.get(name)?.delete(listener);
  }

  // Bubbles from this node to the root, like the real event path.
  emit(name, properties = {}) {
    const event = {
      target: this,
      key: "",
      defaultPrevented: false,
      ...properties,
      preventDefault() {
        this.defaultPrevented = true;
      },
    };
    for (let node = this; node; node = node.parentNode) {
      for (const listener of node.listeners.get(name) ?? []) listener(event);
    }
    return event;
  }
}

globalThis.Element = FakeElement;
globalThis.HTMLElement = FakeElement;

const TERMS = {
  age: { kind: "spline", term_type: "spline", effective_df: 4.2137, x: [18, 40, 90], y: [1.3, 0.9, 1.1], levels: null },
  mileage: { kind: "spline", term_type: "spline", effective_df: 2.5, x: [0, 1, 2], y: [0.8, 1, 1.2], levels: null },
  region: {
    kind: "categorical", term_type: "categorical", effective_df: 3, x: [0, 1, 2], y: [1, 1.2, 0.9],
    levels: ["N", "S", "W"],
  },
  territory: {
    kind: "categorical", term_type: "categorical", effective_df: null, x: [0, 1], y: [1, 1.05],
    levels: ["A", "B"],
  },
};
// A row's parts other than its mini curve, which the SuperGLM and SuperLSS tests check apart.
const textParts = (row) => row.children.filter((part) => part.tagName !== "SVG");
const GROUPS = [["spline", ["age", "mileage"]], ["categorical", ["region", "territory"]]];

function fixture() {
  const doc = new FakeDocument();
  const nodes = {
    root: doc.createElement("nav"),
    search: doc.createElement("input"),
    rows: doc.createElement("div"),
    toggle: doc.createElement("button"),
    strip: doc.createElement("span"),
  };
  nodes.root.append(nodes.search, nodes.toggle, nodes.strip, nodes.rows);
  const calls = { selected: [], queries: [], toggles: 0 };
  const binding = bindFeatureList(nodes, {
    onSelect: (name) => calls.selected.push(name),
    onQuery: (query) => calls.queries.push(query),
    onToggle: () => { calls.toggles += 1; },
  });
  const render = (overrides = {}) => renderFeatureList(nodes, {
    groups: GROUPS,
    terms: TERMS,
    activeTerm: "mileage",
    query: "",
    open: true,
    ...overrides,
  });
  const rows = () => nodes.rows.querySelectorAll("[data-term]");
  return { doc, nodes, calls, binding, render, rows };
}

test("empty query keeps every feature", () => {
  const groups = [["Smooth", ["age", "mileage"]], ["Categorical", ["region", "territory"]]];
  assert.deepEqual(filterFeatures(groups, ""), groups);
  assert.deepEqual(filterFeatures(groups, "   "), groups);
});

test("query filters case-insensitively on both sides and drops empty groups", () => {
  const groups = [["Smooth", ["age", "Mileage"]], ["Categorical", ["region", "Territory"]]];
  assert.deepEqual(filterFeatures(groups, "TER"), [["Categorical", ["Territory"]]]);
  assert.deepEqual(filterFeatures(groups, "mile"), [["Smooth", ["Mileage"]]]);
  assert.deepEqual(filterFeatures(groups, "e"), [
    ["Smooth", ["age", "Mileage"]],
    ["Categorical", ["region", "Territory"]],
  ]);
  assert.deepEqual(filterFeatures(groups, "zzz"), []);
});

test("rows carry name, kind and EDF under group headings; the active row is current, the tab stop, and scrolled into view", () => {
  const { nodes, render, rows } = fixture();
  render();

  const sections = nodes.rows.children;
  assert.deepEqual(sections.map(headingOf), ["spline", "categorical"]);
  assert.deepEqual(
    rows().map((row) => textParts(row).map((part) => part.textContent)),
    [
      ["age", "spline", "EDF 4.21"],
      ["mileage", "spline", "EDF 2.50"],
      ["region", "categorical", "EDF 3.00"],
      ["territory", "categorical", "EDF —"],
    ],
  );
  assert.deepEqual(rows().map((row) => row.getAttribute("aria-current")), [null, "true", null, null]);
  assert.deepEqual(rows().map((row) => row.tabIndex), [-1, 0, -1, -1]);
  assert.deepEqual(rows()[1].scrolls, [{ block: "nearest" }]);
  assert.deepEqual(rows()[0].scrolls, []);
  assert.equal(nodes.strip.textContent, "mileage");
  assert.equal(nodes.root.dataset.open, "true");
  assert.equal(nodes.toggle.getAttribute("aria-expanded"), "true");
});

test("a row gives its EDF to three significant figures, as the context bar and the inspector do", () => {
  const { render, rows } = fixture();
  const edfs = { age: 10, mileage: 5, region: 11.3, territory: 11.2649 };
  render({
    terms: Object.fromEntries(
      Object.entries(TERMS).map(([name, term]) => [name, { ...term, effective_df: edfs[name] }]),
    ),
  });
  assert.deepEqual(
    rows().map((row) => row.children.at(-1).textContent),
    ["EDF 10.0", "EDF 5.00", "EDF 11.3", "EDF 11.3"],
  );
});

test("a query narrows the rows, moves the tab stop to the first match when the active feature is hidden, and says when nothing matches", () => {
  const { nodes, render, rows } = fixture();
  render({ query: "R" });
  assert.deepEqual(rows().map((row) => row.dataset.term), ["region", "territory"]);
  assert.deepEqual(rows().map((row) => row.tabIndex), [0, -1]);
  assert.deepEqual(rows().map((row) => row.getAttribute("aria-current")), [null, null]);

  render({ query: "age" });
  assert.deepEqual(rows().map((row) => [row.dataset.term, row.tabIndex]), [["age", -1], ["mileage", 0]]);

  render({ query: "nothing here" });
  assert.deepEqual(rows(), []);
  assert.deepEqual(nodes.rows.children.map((node) => node.textContent), ["No features match."]);

  render({ groups: [], terms: {}, activeTerm: "" });
  assert.deepEqual(nodes.rows.children, []);
});

test("arrow keys step focus through the visible rows, back to the search box from the top, and into the list from the search box", () => {
  const { doc, nodes, render, rows } = fixture();
  render();
  const [age, mileage, region, territory] = rows();

  mileage.focus();
  const down = mileage.emit("keydown", { key: "ArrowDown" });
  assert.equal(doc.activeElement, region);
  assert.equal(down.defaultPrevented, true);
  region.emit("keydown", { key: "End" });
  assert.equal(doc.activeElement, territory);
  territory.emit("keydown", { key: "ArrowDown" });
  assert.equal(doc.activeElement, territory);
  territory.emit("keydown", { key: "Home" });
  assert.equal(doc.activeElement, age);
  age.emit("keydown", { key: "ArrowUp" });
  assert.equal(doc.activeElement, nodes.search);

  const enter = nodes.search.emit("keydown", { key: "ArrowDown" });
  assert.equal(doc.activeElement, mileage);
  assert.equal(enter.defaultPrevented, true);

  const ignored = mileage.emit("keydown", { key: "ArrowRight" });
  assert.equal(ignored.defaultPrevented, false);
  assert.equal(doc.activeElement, mileage);
});

test("a click inside a row selects its feature; Enter in the search box opens the first match only with a query; Escape clears the query", () => {
  const { nodes, calls, render, rows } = fixture();
  render();

  rows()[2].children[0].emit("click");
  assert.deepEqual(calls.selected, ["region"]);
  nodes.rows.emit("click");
  assert.deepEqual(calls.selected, ["region"]);

  nodes.search.value = "";
  const emptyEnter = nodes.search.emit("keydown", { key: "Enter" });
  assert.deepEqual(calls.selected, ["region"]);
  assert.equal(emptyEnter.defaultPrevented, false);

  nodes.search.value = "ter";
  nodes.search.emit("input");
  assert.deepEqual(calls.queries, ["ter"]);
  render({ query: "ter" });
  const enter = nodes.search.emit("keydown", { key: "Enter" });
  assert.deepEqual(calls.selected, ["region", "territory"]);
  assert.equal(enter.defaultPrevented, true);

  const escape = nodes.search.emit("keydown", { key: "Escape" });
  assert.equal(nodes.search.value, "");
  assert.deepEqual(calls.queries, ["ter", ""]);
  assert.equal(escape.defaultPrevented, true);
  const idleEscape = nodes.search.emit("keydown", { key: "Escape" });
  assert.equal(idleEscape.defaultPrevented, false);
  assert.deepEqual(calls.queries, ["ter", ""]);
});

test("the collapsed strip names the active feature and the toggle reports each click", () => {
  const { nodes, calls, render } = fixture();
  render({ open: false, activeTerm: "region" });
  assert.equal(nodes.root.dataset.open, "false");
  assert.equal(nodes.toggle.getAttribute("aria-expanded"), "false");
  assert.equal(nodes.strip.textContent, "region");

  nodes.toggle.emit("click");
  nodes.toggle.emit("click");
  assert.equal(calls.toggles, 2);
});

test("a stored collapse preference outranks the width default, which also covers storage that throws", () => {
  const store = new Map();
  const storage = {
    getItem: (key) => store.get(key) ?? null,
    setItem: (key, value) => store.set(key, value),
  };
  assert.equal(readFeatureListOpen(true, storage), true);
  assert.equal(readFeatureListOpen(false, storage), false);
  storeFeatureListOpen(false, storage);
  assert.deepEqual([...store.entries()], [["superglm.editor.featureList", "collapsed"]]);
  assert.equal(readFeatureListOpen(true, storage), false);
  storeFeatureListOpen(true, storage);
  assert.equal(readFeatureListOpen(false, storage), true);

  const blocked = {
    getItem() { throw new Error("storage disabled"); },
    setItem() { throw new Error("storage disabled"); },
  };
  assert.equal(readFeatureListOpen(true, blocked), true);
  assert.equal(readFeatureListOpen(false, blocked), false);
  assert.doesNotThrow(() => storeFeatureListOpen(false, blocked));
});

test("a focused row keeps focus across a re-render and loses it only when filtered out", () => {
  const { doc, nodes, render, rows } = fixture();
  render();
  rows()[2].focus();
  render({ activeTerm: "region" });
  assert.equal(doc.activeElement, rows()[2]);
  assert.equal(doc.activeElement.dataset.term, "region");

  render({ query: "age" });
  assert.equal(doc.activeElement.dataset.term, "region");
  assert.equal(nodes.rows.contains(doc.activeElement), false);
});

test("destroy detaches every listener", () => {
  const { nodes, calls, binding, render, rows } = fixture();
  render();
  binding.destroy();
  rows()[0].emit("click");
  nodes.search.value = "a";
  nodes.search.emit("input");
  nodes.toggle.emit("click");
  assert.deepEqual(calls, { selected: [], queries: [], toggles: 0 });
});

test("a term with a change waiting for refit carries a dot on its row; the others carry none", () => {
  const { render, rows } = fixture();
  render({ waiting: new Set(["region"]) });
  const dots = rows().map(
    (row) => row.children.filter((part) => part.className === "feature-row-waiting"),
  );
  assert.deepEqual(dots.map((found) => found.length), [0, 0, 1, 0]);
  assert.equal(dots[2][0].getAttribute("role"), "img");
  assert.equal(dots[2][0].getAttribute("aria-label"), "Waiting for refit");

  render();
  assert.ok(rows().every((row) => textParts(row).length === 3));
});

test("the waiting dot sits right after the term's name, ahead of its mini curve, kind and EDF", () => {
  const { render, rows } = fixture();
  render({ waiting: new Set(["region"]) });
  const row = rows()[2];
  assert.deepEqual(
    row.children.map((part) => part.className || part.getAttribute("class")),
    ["feature-row-name", "feature-row-waiting", "mini-curve", "feature-row-kind", "feature-row-edf"],
  );
  const name = row.children.find((part) => part.className === "feature-row-name");
  assert.equal(row.children[row.children.indexOf(name) + 1].className, "feature-row-waiting");
});

// The spans of a group's heading: its name, then its note where it has one.
const headingTexts = (section) => textParts(section.children[0].children[0]).map((part) => part.textContent);
const headingOf = (section) => headingTexts(section).join(" | ");
const LSS_TERMS = {
  "mean:age": {
    kind: "spline", term_type: "spline", effective_df: 4, x: [0, 1, 2], y: [1, 2, 1.5], levels: null,
    parameter: "mean", parameter_label: "Mean", parameter_role: "average", term_label: "age",
  },
  "scale:age": {
    kind: "spline", term_type: "spline", effective_df: 3, x: [0, 1, 2], y: [0.5, 0.4, 0.6], levels: null,
    parameter: "scale", parameter_label: "CV", parameter_role: "spread", term_label: "age",
  },
  "scale:region": {
    kind: "categorical", term_type: "categorical", effective_df: 2, x: [0, 1], y: [0.5, 0.7],
    levels: ["N", "S"],
    parameter: "scale", parameter_label: "CV", parameter_role: "spread", term_label: "region",
  },
};
const LSS_GROUPS = [
  ["Mean", ["mean:age"], "average"],
  ["CV", ["scale:age", "scale:region"], "spread"],
];

test("parameter groups head their rows with their label and role; rows show the bare feature name and a mini curve", () => {
  const { nodes, render, rows } = fixture();
  render({ groups: LSS_GROUPS, terms: LSS_TERMS, activeTerm: "scale:age" });

  const [average, spread] = nodes.rows.children;
  assert.deepEqual(
    [average, spread].map((section) => [headingOf(section), section.dataset.role]),
    [["Mean", "average"], ["CV", "spread"]],
  );
  assert.equal(spread.children[0].dataset.role, "spread");
  assert.deepEqual(rows().map((row) => row.dataset.term), ["mean:age", "scale:age", "scale:region"]);
  assert.deepEqual(
    rows().map((row) => row.children.find((part) => part.className === "feature-row-name").textContent),
    ["age", "age", "region"],
  );
  for (const row of rows()) {
    const curves = row.children.filter((part) => part.tagName === "SVG");
    assert.equal(curves.length, 1);
    assert.match(curves[0].getAttribute("class"), /\bmini-curve\b/);
    assert.equal(curves[0].getAttribute("aria-hidden"), "true");
  }
  const [lineRow, , barRow] = rows();
  const drawn = (row) => row.children.find((part) => part.tagName === "SVG").children.map((n) => n.tagName);
  assert.deepEqual(drawn(lineRow), ["PATH"]);
  assert.deepEqual(drawn(barRow), ["RECT", "RECT"]);
  // A level at no effect still draws a mark.
  const heights = barRow.children.find((part) => part.tagName === "SVG").children
    .map((node) => Number(node.getAttribute("height")));
  assert.ok(heights.every((height) => height > 0), String(heights));
});

test("an interactions group follows its parameter's terms and names it, and a click on its row shows the interaction", () => {
  const { nodes, render, rows } = fixture();
  const shown = [];
  const binding = bindFeatureList(nodes, {
    onSelect: () => {}, onQuery: () => {}, onToggle: () => {}, onInteraction: (key) => shown.push(key),
  });
  const view = { title: "age × region", kind: "curve per level", x: [0, 1, 2], series: [[1, 1, 1], [0.8, 1, 1.3]], bands: ["N", "S"], display: { kind: "relativity" } };
  const interactions = { "scale:age:region": { ...view, parameter_label: "CV", parameter_role: "spread" } };
  render({ groups: withInteractions(LSS_GROUPS, interactions), terms: LSS_TERMS, activeTerm: "scale:age:region", interactions });
  assert.deepEqual(nodes.rows.children.map((section) => [headingOf(section), section.dataset.role]), [
    ["Mean", "average"], ["CV", "spread"], ["CV interactions", "spread"],
  ]);
  const row = nodes.rows.children[2].children[1];
  assert.deepEqual(textParts(row).map((part) => part.textContent), ["age × region", "curve per level", "2 bands"]);
  assert.deepEqual([row.getAttribute("aria-current"), row.tabIndex, nodes.strip.textContent], ["true", 0, "age × region · CV"]);
  assert.ok(rows().every((term) => term.getAttribute("aria-current") === null && term.tabIndex === -1));
  row.emit("click");
  assert.deepEqual(shown, ["scale:age:region"]);
  render({ groups: withInteractions(GROUPS, { "age:region": view }), terms: TERMS, interactions: { "age:region": view }, query: "region" });
  assert.deepEqual(nodes.rows.children.map(headingOf), ["categorical", "Interactions"]);
  binding.destroy();
});

test("a parameter's heading says in plain words what the parameter is; an interactions group repeats nothing", () => {
  const { nodes, render } = fixture();
  const terms = Object.fromEntries(Object.entries(LSS_TERMS).map(([key, term]) =>
    [key, { ...term, parameter_note: term.parameter === "mean" ? "The average value" : "How much values vary" }]));
  const interactions = { "scale:age:region": { title: "age × region", kind: "curve per level", x: [0, 1], series: [[1, 1]], bands: ["N"], display: { kind: "relativity" }, parameter_label: "CV", parameter_role: "spread" } };
  render({ groups: withInteractions(LSS_GROUPS, interactions), terms, activeTerm: "mean:age", interactions });
  assert.deepEqual(nodes.rows.children.map(headingOf), ["Mean | The average value", "CV | How much values vary", "CV interactions"]);
});

test("the search matches the bare feature name, not the parameter prefix of its key", () => {
  const { nodes, render, rows } = fixture();
  render({ groups: LSS_GROUPS, terms: LSS_TERMS, activeTerm: "mean:age", query: "scale" });
  assert.deepEqual(rows(), []);
  render({ groups: LSS_GROUPS, terms: LSS_TERMS, activeTerm: "mean:age", query: "reg" });
  assert.deepEqual(rows().map((row) => row.dataset.term), ["scale:region"]);
  assert.equal(nodes.rows.children[0].dataset.role, "spread");
});

test("a SuperGLM list draws every row's mini curve, a line for a curve and bars for levels, and no role", () => {
  const { nodes, render, rows } = fixture();
  render();
  const curves = rows().map((row) => row.children.filter((part) => part.tagName === "SVG"));
  assert.ok(curves.every((found) => found.length === 1));
  for (const [curve] of curves) {
    assert.match(curve.getAttribute("class"), /\bmini-curve\b/);
    assert.equal(curve.getAttribute("aria-hidden"), "true");
  }
  assert.deepEqual(
    curves.map(([curve]) => curve.children.map((node) => node.tagName)),
    [["PATH"], ["PATH"], ["RECT", "RECT", "RECT"], ["RECT", "RECT"]],
  );
  assert.ok(nodes.rows.children.every((section) => section.dataset.role === undefined));
});

// A splice's list: pieces, then parameters, then rows, and the tail's locked shape.
function renderSplice(method = "split", overrides = {}) {
  const fixed = fixture();
  const terms = method === "split" ? splitTerms() : layerTerms();
  fixed.render({ groups: pieceGroups(terms, spliceState(method)), terms, activeTerm: "body.mean:age", ...overrides });
  return fixed;
}
const pieceSections = (nodes) => nodes.rows.children.filter((node) => node.className === "feature-piece");
const pieceTitle = headingTexts;
const subheadings = (section) => section.children.slice(1)
  .map((group) => (group.children[0].className === "feature-group-title" ? headingTexts(group)[0] : null));
const lockedRows = (nodes) => nodes.rows.descendants().filter((node) => /feature-row-locked/.test(node.className));
// Every string a node shows or names, its own and its children's.
const allText = (node) => [node.textContent, node.title ?? "", node.getAttribute?.("aria-label") ?? "",
  ...node.children.map(allText)].join(" ");

test("a splice's list heads each piece once, then its parameters, then their rows, in the splice's order", () => {
  const { nodes, rows } = renderSplice();
  const pieces = pieceSections(nodes);
  assert.equal(pieces.length, nodes.rows.children.length);
  assert.deepEqual(pieces.map((section) => section.dataset.piece), ["body", "exceedance", "tail"]);
  assert.deepEqual(pieces.map(pieceTitle), [
    ["Values up to 10,000", "How large ordinary values are · Gamma"], ["Chance of passing 10,000", "How often values go above · odds"],
    ["Values above 10,000", "How far values go above · generalised Pareto"],
  ]);
  // Each splice part section sets its own data-role and no child overrides it.
  assert.deepEqual(pieces.map((section) => section.dataset.role), ["body", "exceedance", "tail"]);
  assert.ok(pieces.every((section) => section.children.every((child) => child.dataset.role === undefined)));
  assert.deepEqual(pieces.map((section) => section.children[0].dataset.helpControl),
    ["splice_body", "splice_exceedance", "splice_tail"]);
  // The chance above has one parameter, so no subheading.
  assert.deepEqual(pieces.map(subheadings), [["Mean", "CV"], [null], ["Scale", "Shape"]]);
  assert.match(headingOf(pieces[2].children.at(-1)), /^Shape \| How heavy the tail is$/);
  assert.deepEqual(rows().map((row) => row.dataset.term), [
    "body.mean:age", "body.mean:group", "body.scale:group",
    "exceedance:age", "exceedance:group", "exceedance:region",
    "tail.scale:age", "tail.scale:group",
  ]);
  assert.deepEqual(
    rows().map((row) => row.children.find((part) => part.className === "feature-row-name").textContent),
    ["age", "group", "group", "age", "group", "region", "age", "group"],
  );
});

test("a layer splice's list has no part for the chance of passing the threshold", () => {
  const { nodes } = renderSplice("layer");
  assert.deepEqual(pieceSections(nodes).map((section) => section.dataset.piece), ["body", "tail"]);
});

test("the tail's shape row is locked: not a button, no term, out of the keyboard steps, and a click selects nothing", () => {
  const { doc, nodes, calls, rows } = renderSplice();
  const [locked] = lockedRows(nodes);
  assert.equal(lockedRows(nodes).length, 1);
  assert.equal(locked.tagName, "DIV");
  assert.equal(locked.dataset.term, undefined);
  assert.equal(locked.type, undefined);
  assert.ok(!rows().includes(locked));
  assert.deepEqual(locked.children.map((part) => part.className),
    ["feature-row-name", "feature-row-kind", "feature-row-edf"]);
  assert.deepEqual(locked.children.map((part) => part.textContent), ["one value", "95% 0.15 to 0.31", "0.22"]);
  const lock = locked.children[0].children[0];
  assert.equal(lock.getAttribute("class"), "feature-row-lock");
  assert.equal(lock.getAttribute("aria-hidden"), "true");
  assert.match(locked.title, /^Tail shape 0\.22, 95% 0\.15 to 0\.31\. Locked/);

  locked.emit("click");
  locked.children[0].emit("click");
  assert.deepEqual(calls.selected, []);
  // End from any row lands on the last term, never on the shape.
  const last = rows().at(-1);
  rows()[0].focus();
  rows()[0].emit("keydown", { key: "End" });
  assert.equal(doc.activeElement, last);
  last.emit("keydown", { key: "ArrowDown" });
  assert.equal(doc.activeElement, last);
});

test("a search keeps the piece and parameter headings of the rows it keeps", () => {
  const { nodes, render, rows } = renderSplice();
  const terms = splitTerms();
  const groups = pieceGroups(terms, spliceState("split"));
  render({ groups, terms, activeTerm: "body.mean:age", query: "reg" });
  assert.deepEqual(rows().map((row) => row.dataset.term), ["exceedance:region"]);
  assert.deepEqual(pieceSections(nodes).map(pieceTitle), [["Chance of passing 10,000", "How often values go above · odds"]]);

  render({ groups, terms, activeTerm: "body.mean:age", query: "AGE" });
  const pieces = pieceSections(nodes);
  assert.deepEqual(pieces.map((section) => section.dataset.piece), ["body", "exceedance", "tail"]);
  assert.deepEqual(pieces.map(subheadings), [["Mean"], [null], ["Scale"]]);
  assert.deepEqual(lockedRows(nodes), []);

  // The locked row is found by its own name; the list then says nothing about no match.
  render({ groups, terms, activeTerm: "body.mean:age", query: "one val" });
  assert.deepEqual(rows(), []);
  assert.deepEqual(pieceSections(nodes).map(subheadings), [["Shape"]]);
  assert.equal(lockedRows(nodes).length, 1);
  assert.ok(!nodes.rows.children.some((node) => node.className === "feature-empty"));
});

test("the collapsed strip names a splice feature by term, piece and parameter", () => {
  const terms = splitTerms();
  assert.equal(stripLabel(terms["body.mean:age"], "body.mean:age"), "age · Values up to 10,000 · Mean");
  assert.equal(stripLabel(terms["exceedance:region"], "exceedance:region"), "region · Chance of passing 10,000");
  assert.equal(stripLabel(terms["tail.scale:group"], "tail.scale:group"), "group · Values above 10,000 · Scale");
  assert.equal(stripLabel(LSS_TERMS["scale:age"], "scale:age"), "age · CV");
  assert.equal(stripLabel(TERMS.age, "age"), "age");
  const { nodes } = renderSplice("split", { activeTerm: "tail.scale:age", open: false });
  assert.equal(nodes.strip.textContent, "age · Values above 10,000 · Scale");
});

// Simulate the page's collapse state: track collapsed heading keys and re-render the list.
function foldable(fixed, state) {
  const folded = new Set();
  const show = (overrides = {}) => fixed.render({ ...state, folded, ...overrides });
  bindFeatureList(fixed.nodes, {
    onSelect: () => {}, onQuery: () => {}, onToggle: () => {},
    onFold: (key) => {
      if (!folded.delete(key)) folded.add(key);
      show({ reveal: false });
    },
  });
  show();
  const heading = (key) => fixed.nodes.rows.querySelectorAll("[data-fold]").find((node) => node.dataset.fold === key);
  return { ...fixed, folded, show, heading };
}

test("clicking a heading collapses its rows and shows its term count; clicking again expands them", () => {
  const { doc, nodes, rows, heading } = foldable(fixture(), { groups: LSS_GROUPS, terms: LSS_TERMS, activeTerm: "mean:age" });
  assert.deepEqual([heading("CV").tagName, heading("CV").type], ["BUTTON", "button"]);
  heading("CV").focus();
  heading("CV").children[0].emit("click");
  assert.deepEqual(rows().map((row) => row.dataset.term), ["mean:age"]);
  assert.deepEqual(nodes.rows.children.map(headingOf), ["Mean", "CV | 2 terms"]);
  assert.deepEqual(["Mean", "CV"].map((key) => heading(key).getAttribute("aria-expanded")), ["true", "false"]);
  assert.equal(doc.activeElement, heading("CV"));

  heading("CV").emit("click");
  assert.deepEqual(rows().map((row) => row.dataset.term), ["mean:age", "scale:age", "scale:region"]);
  assert.deepEqual(nodes.rows.children.map(headingOf), ["Mean", "CV"]);
});

test("collapsing a heading keeps the scroll position and moves the tab stop to the first visible row", () => {
  const { nodes, rows, heading } = foldable(fixture(), { groups: LSS_GROUPS, terms: LSS_TERMS, activeTerm: "scale:age" });
  assert.deepEqual(rows()[1].scrolls, [{ block: "nearest" }]);
  heading("Mean").emit("click");
  assert.deepEqual(rows().map((row) => [row.dataset.term, row.tabIndex, row.scrolls]), [["scale:age", 0, []], ["scale:region", -1, []]]);
  heading("Mean").emit("click");
  heading("CV").emit("click");
  assert.deepEqual(rows().map((row) => [row.dataset.term, row.tabIndex]), [["mean:age", 0]]);
  nodes.search.emit("keydown", { key: "ArrowDown" });
  assert.equal(nodes.root.ownerDocument.activeElement, rows()[0]);
});

test("a collapsed heading counts the hidden terms waiting for refit", () => {
  const { nodes, show, heading } = foldable(fixture(), { groups: LSS_GROUPS, terms: LSS_TERMS, activeTerm: "mean:age" });
  heading("Mean").emit("click");
  heading("CV").emit("click");
  show({ waiting: new Set(["scale:region"]) });
  assert.deepEqual(nodes.rows.children.map(headingOf), ["Mean | 1 term", "CV | 2 terms · 1 waiting for refit"]);
});

test("search shows matches inside collapsed headings and disables collapsing until cleared", () => {
  const { nodes, rows, show, heading } = foldable(fixture(), { groups: LSS_GROUPS, terms: LSS_TERMS, activeTerm: "mean:age" });
  heading("CV").emit("click");
  show({ query: "region" });
  assert.deepEqual(rows().map((row) => row.dataset.term), ["scale:region"]);
  assert.deepEqual([heading("CV").getAttribute("aria-expanded"), heading("CV").disabled], ["true", true]);
  show();
  assert.deepEqual(nodes.rows.children.map(headingOf), ["Mean", "CV | 2 terms"]);
  assert.equal(heading("CV").disabled, false);
});

test("a splice collapses a whole part or a single parameter independently", () => {
  const terms = splitTerms();
  const groups = pieceGroups(terms, spliceState("split"));
  assert.deepEqual(groups.map(foldKeys), [
    ["body", "body/Mean"], ["body", "body/CV"], ["exceedance"], ["tail", "tail/Scale"], ["tail", "tail/Shape"],
  ]);
  const { nodes, rows, heading } = foldable(fixture(), { groups, terms, activeTerm: "body.mean:age" });
  heading("exceedance").emit("click");
  heading("body/CV").emit("click");
  heading("tail/Shape").emit("click");
  const [body, exceedance, tail] = pieceSections(nodes);
  assert.deepEqual(rows().map((row) => row.dataset.term), ["body.mean:age", "body.mean:group", "tail.scale:age", "tail.scale:group"]);
  assert.deepEqual([body, tail].map(subheadings), [["Mean", "CV"], ["Scale", "Shape"]]);
  assert.deepEqual([pieceTitle(exceedance), exceedance.children.length], [["Chance of passing 10,000", "3 terms"], 1]);
  assert.deepEqual(headingTexts(body.children[2]), ["CV", "1 term"]);
  // Tail shape is a locked row rather than a term, so its collapsed heading shows no count.
  assert.deepEqual([headingTexts(tail.children[2]), lockedRows(nodes)], [["Shape"], []]);

  heading("body").emit("click");
  assert.deepEqual([pieceTitle(pieceSections(nodes)[0])[1], pieceSections(nodes)[0].children.length], ["3 terms", 1]);
  heading("body").emit("click");
  assert.deepEqual(headingTexts(pieceSections(nodes)[0].children[2]), ["CV", "1 term"]);
});

test("every string a splice's list shows is neutral", () => {
  for (const method of ["split", "layer"]) {
    const { nodes } = renderSplice(method);
    assert.deepEqual(spliceBannedWords(allText(nodes.root)), [], method);
  }
});
