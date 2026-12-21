// @ts-check
// A term's shape rules and its places on the chart. Each rule is a bracket in a strip above the
// plot, over the stretch it holds on. A place the fit found, a jump and a kink are a diamond on
// the axis. The stylesheet shows what a hover adds: a rule's tint, a search's strip. Those that
// wait for a Refit are dashed, and a place it will find is drawn in the middle of its search.

import { RULE_HELP } from "../views/help_content.js";
import { isAdditive } from "./display.js";
import { el, line, measureLabel, patchNode, text } from "./svg.js";

/** @typedef {import('../api/contracts.js').TermPayload} TermPayload */
/** @typedef {import('../api/contracts.js').RuleMark} RuleMark */
/** @typedef {import('../api/contracts.js').FoundMark} FoundMark */
/** @typedef {import('../api/contracts.js').SoughtPlace} SoughtPlace */
/**
 * The axis drawn: the x range a full bracket takes, and where each source level is.
 * @typedef {{x:number[], x_domain?:number[], displayToSourceIndices:number[][]}} RuleAxis
 */
/** @typedef {[number, number]} Span */
/** @typedef {{left:number, right:number, top:number, bottom:number}} Plot the plot's edges, in px */
/** @typedef {(v:number) => number} Scale */
/** @typedef {{rule:RuleMark, span:Span, row:number, moved?:boolean}} Bracket */
/** @typedef {{list:"rules"|"points", index:number, side:"lo"|"hi"|"at"|null}} Pick */
/** @typedef {{x:number, y:number, width:number, height:number}} Bounds */
/** @typedef {{x:number, side:"lo"|"hi", rule:RuleMark}} RuleEnd a picked rule's typed end, in px */
/**
 * Where a drag has taken a rule's end or a place, ``end`` as the term declares it and ``side`` as
 * it was picked and ``kind`` its rule's; or a picked cap's floor (0) or ceiling (1).
 * @typedef {{end:unknown, side:"lo"|"hi"|"at", to:number|string, kind?:string}|{bound:0|1, to:number}} Moved
 */
/**
 * What the rule and place layers are drawn from, which chart.js keeps on the svg as `_ruleFrame`:
 * the term as its waiting changes leave its rules, the axis drawn and its scales and ranges, the
 * x tick step, the plot's edges, the brackets in their rows, the pick, a drag's mark, and the
 * widths of the labels drawn and of a digit in a drag's tag, measured as the chart draws.
 * @typedef {{term:TermPayload, view:RuleAxis, brackets:Bracket[], sx:Scale, sy:Scale, plot:Plot,
 *   pick:Pick|null, xMin:number, xMax:number, yMin:number, yMax:number, xStep:number,
 *   widths:Map<string, number>, digit?:number, moved?:Moved}} RuleFrame
 */

/** The height of one row of brackets. */
export const BRACKET_ROW = 22;
const TAG_HEIGHT = 16;
const TAG_PADDING = 7;
const DIAMOND = 7;
const HIT = 11;
const SEARCH = { width: 144, height: 58, inset: 8, title: 22, lift: 14 };
// A drag's dark tag: its height, and how far above the axis it sits.
const VALUE = { height: 18, lift: 34 };

/** The term as its waiting changes leave its rules and points. @param {TermPayload} term */
export function withWaitingRules(term) {
  const { marks, points } = term.pending ?? {};
  return marks ? { ...term, marks, points } : term;
}

/**
 * Whether the curve drawn is the fit's, which is what a rule's ``binding`` speaks of: not where it
 * is edited, dragged or has a change waiting. @param {TermPayload} term
 */
function asFitted(term) {
  return !term.edited && !Object.values(term.pending ?? {}).some((value) =>
    Array.isArray(value) ? value.length > 0 : value !== null && value !== undefined);
}

/**
 * The stretches where the fit holds the curve to a rule and its places off them, on the axis
 * drawn. They are the fit's own evidence: two places say nothing of what lies between them.
 * @param {RuleMark} rule @param {TermPayload} term @param {RuleAxis} view
 * @returns {{points:{x:number, boundary:string}[], spans:{lo:number, hi:number, boundary:string}[]}}
 */
export function ruleContacts(rule, term, view) {
  if (rule.waiting || !asFitted(term) || !rule.binding?.available) return { points: [], spans: [] };
  const [lo, hi] = wholeSpan(term, view);
  const { points, spans } = rule.binding;
  return {
    points: points.filter(({ x, boundary }) => x >= lo && x <= hi &&
      !spans.some((span) => span.boundary === boundary && span.lo <= x && x <= span.hi)),
    spans: spans.map((span) => ({ ...span, lo: Math.max(lo, span.lo), hi: Math.min(hi, span.hi) }))
      .filter((span) => span.hi > span.lo)
  };
}

/**
 * The stretch of the axis drawn that an open rule has: up to the last level on the curve.
 * @param {TermPayload} term @param {RuleAxis} view @returns {Span}
 */
function wholeSpan(term, view) {
  const [min, max] = view.x_domain ?? [view.x[0], view.x[view.x.length - 1]];
  const special = view.displayToSourceIndices.findIndex(([source]) =>
    term.levels && term.shape.specials.includes(term.levels[source]));
  return [min, special > 0 ? view.x[special - 1] : max];
}

/**
 * Where the next Refit looks for a place.
 * @param {TermPayload} term @param {RuleAxis} view @param {SoughtPlace} place @returns {Span}
 */
function soughtSpan(term, view, { find }) {
  if (!find) return wholeSpan(term, view);
  return [Number(axisX(term, view, find[0])), Number(axisX(term, view, find[1], -1))];
}

/**
 * Where a rule's end or a place is on the axis drawn: an x value, or a level's slot, which for a
 * group of levels is its first one's or its last's. Null for a level the axis does not show.
 * @param {TermPayload} term @param {RuleAxis} view @param {number|string|SoughtPlace} end
 * @param {0|-1} side @returns {number|null}
 */
function axisX(term, view, end, side = 0) {
  if (typeof end === "object") {
    const [lo, hi] = soughtSpan(term, view, end);
    return (lo + hi) / 2;
  }
  if (!term.levels) return Number(end);
  const group = term.level_groups?.find(({ label }) => label === end);
  const source = group ? group.indices.at(side) : term.levels.indexOf(String(end));
  const slot = view.displayToSourceIndices.findIndex((indices) => indices.includes(Number(source)));
  return slot < 0 ? null : view.x[slot];
}

/**
 * The row of each span, from the plot up: the narrower take the lower rows, and spans that only
 * touch share one.
 * @param {Span[]} spans @returns {number[]}
 */
export function spanRows(spans) {
  /** @type {Span[][]} */
  const rows = [];
  /** @type {number[]} */
  const row = [];
  const width = (/** @type {number} */ i) => spans[i][1] - spans[i][0];
  for (const i of spans.map((_, index) => index).sort((a, b) => width(a) - width(b))) {
    const [lo, hi] = spans[i];
    const free = rows.findIndex((taken) => taken.every((other) => other[1] <= lo || hi <= other[0]));
    row[i] = free < 0 ? rows.push([]) - 1 : free;
    rows[row[i]].push(spans[i]);
  }
  return row;
}

/**
 * Each rule's stretch on the axis drawn, and its row. An open end is the end of the axis, or the
 * last level on the curve.
 * @param {TermPayload} term @param {RuleAxis} view @returns {Bracket[]}
 */
export function ruleBrackets(term, view) {
  const [min, last] = wholeSpan(term, view);
  const placed = (term.marks?.rules ?? []).flatMap((rule) => {
    if (rule.at !== undefined) return [];
    const lo = rule.lo === null ? min : axisX(term, view, rule.lo);
    const hi = rule.hi === null ? last : axisX(term, view, rule.hi, -1);
    return lo === null || hi === null ? [] : [{ rule, span: /** @type {Span} */ ([lo, hi]) }];
  });
  const rows = spanRows(placed.map(({ span }) => span));
  return placed.map((bracket, i) => ({ ...bracket, row: rows[i] }));
}

/**
 * The points a term's anchors hold, on the axis drawn, each at its relativity: null where the
 * curve is not drawn on the scale the anchor holds on (``rule_tools.cap_handles``).
 * @param {TermPayload} term @param {RuleAxis} view
 */
export function anchorMarks(term, view) {
  const [lo, hi] = view.x_domain ?? [view.x[0], view.x[view.x.length - 1]];
  return (term.marks?.rules ?? []).flatMap((rule) => {
    const { at, value } = rule;
    if (at === undefined || value === undefined || at < lo || at > hi) return [];
    return [{ rule, x: at, y: term.rule_tools?.cap_handles ? value : null }];
  });
}

/** The strip's height. @param {Bracket[]} brackets */
export function stripHeight(brackets) {
  return BRACKET_ROW * (1 + Math.max(-1, ...brackets.map(({ row }) => row)));
}

/**
 * What a label has room for: all of it, else its start, else nothing.
 * @param {string} label @param {number} room @param {(label:string) => number} measure
 */
export function fittedLabel(label, room, measure) {
  if (measure(label) <= room) return label;
  for (let length = label.length - 1; length > 0; length--) {
    const start = `${label.slice(0, length)}…`;
    if (measure(start) <= room) return start;
  }
  return "";
}

/**
 * What a rule's popover says: what it asks of the curve, and whether the fit holds it there.
 * @param {RuleMark} rule @param {TermPayload} term
 */
export function ruleHelp({ label, waiting, binding }, term) {
  const { marks, display } = term;
  const { rules, held = null } = marks ?? { rules: [] };
  const kind = ruleKind(label);
  // A bend is one on the log scale, where the curve is not itself an amount added.
  const asks = isAdditive(display) ? RULE_HELP[kind].replace(", on the log scale", "") : RULE_HELP[kind];
  if (waiting) return `${asks} It applies at the next Refit.`;
  if (kind === "anchor") return asks;
  if (!asFitted(term)) return `${asks} Refit to see where it binds.`;
  if (binding && !binding.available) return `${asks} ${binding.note}`;
  if (binding && (binding.points.length || binding.spans.length)) return `${asks} ${binding.note}`;
  // A level stretch is level everywhere.
  if (held === null || kind === "flat") return asks;
  if (!held) return `${asks} The curve keeps to the rule without being held.`;
  return `${asks} ${rules.length > 1 ? "This term's rules hold" : "The rule holds"} the curve in places.`;
}

/** @param {string} label */
function ruleKind(label) {
  return label.split(/\W/, 1)[0];
}

/**
 * ``pick`` is what a click on its diamond picks: a jump or a kink, or the end of the first rule
 * that ends at the place.
 * @typedef {{at:number|string|SoughtPlace, title:string, label:string, body:string,
 *   found?:FoundMark, waiting?:true, pick?:Pick|null}} Place
 */
/**
 * A place that waits for a Refit.
 * @param {string} name @param {string} label @param {number|SoughtPlace} at @returns {Place}
 */
function waitingPlace(name, label, at) {
  const range = typeof at === "object" && at.find ? ` from ${at.find[0]} to ${at.find[1]}` : "";
  const body = typeof at === "object" ? `The next Refit finds its place${range}.` : "It applies at the next Refit.";
  return { at, title: `${name} · waiting for refit`, label, body, waiting: true };
}

/**
 * The places of a term: its jumps and kinks, with their size for a label, then the other change
 * points its fit found or will find. One the fit found has the search for it.
 * @param {TermPayload} term @returns {Place[]}
 */
export function termPlaces(term) {
  const declared = /** @type {{lo?:unknown, hi?:unknown}[]} */ (term.marks?.declared?.rules ?? []);
  /** @param {string} name @returns {Pick|null} */
  const endOf = (name) => {
    const index = declared.findIndex(({ lo, hi }) => [lo, hi].some((end) => /** @type {any} */ (end)?.name === name));
    if (index < 0) return null;
    return { list: "rules", index, side: /** @type {any} */ (declared[index].lo)?.name === name ? "lo" : "hi" };
  };
  const found = term.marks?.found ?? [];
  const sought = new Map((term.marks?.rules ?? []).flatMap(({ lo, hi, waiting }) =>
    [lo, hi].flatMap((end) => waiting && end && typeof end === "object" ? [[end.name, end]] : [])));
  const points = (term.points ?? []).map((point) => {
    const pick = point.index === null ? null : /** @type {Pick} */ ({ list: "points", index: point.index, side: "at" });
    if (point.waiting) return { ...waitingPlace(point.kind, point.kind, point.at), pick };
    const search = found.find(({ position }) => position === point.at);
    const body = [point.sentence, ...(search?.sentences ?? [])].join(" ");
    return { at: point.at, title: point.title, label: point.label, body, found: search, pick };
  });
  const ends = found.filter((search) => !points.some((point) => point.found === search));
  return [...points, ...ends.map((search) => ({
    at: term.levels ? search.label : search.position, title: `change point at ${search.label}`, label: "",
    body: search.sentences.join(" "), found: search, pick: endOf(search.key)
  })), ...[...sought.values()].map((end) => ({ ...waitingPlace("change point", "", end), pick: endOf(end.name) }))];
}

/**
 * The first and last of each run of neighbouring positions that fit about as well.
 * @param {FoundMark["positions"]} positions
 */
export function nearRuns(positions) {
  /** @type {[typeof positions[0], typeof positions[0]][]} */
  const runs = [];
  positions.forEach((position, i) => {
    if (!position.about_as_well) return;
    if (positions[i - 1]?.about_as_well) runs[runs.length - 1][1] = position;
    else runs.push([position, position]);
  });
  return runs;
}

/**
 * The search for a place, from the best fit at 0 down to 1: each position tried, and the cut-off.
 * The scale stops at four times the cut-off, past which a position is drawn at the bottom.
 * @param {FoundMark} found
 */
export function searchDepths({ positions, cutoff }) {
  const tried = positions.flatMap((position) =>
    position.criterion === null ? [] : [{ ...position, excess: position.criterion }]);
  const floor = Math.min(Math.max(1.5 * cutoff, ...tried.map(({ excess }) => excess)), 4 * cutoff);
  return {
    cutoff: cutoff / floor,
    tried: tried.map((position) => ({ ...position, depth: Math.min(position.excess / floor, 1) }))
  };
}

/**
 * A label's width in its tag, kept on ``frame`` as the chart measures it, so a drag's redraws
 * (`drawRuleLayers`) measure no text. @param {RuleFrame} frame
 */
function labelWidths({ widths }) {
  return (/** @type {string} */ label) => {
    if (!widths.has(label)) widths.set(label, (measureLabel("rule-label", label) || label.length * 6.5) + 2 * TAG_PADDING);
    return /** @type {number} */ (widths.get(label));
  };
}

/**
 * @param {SVGElement} parent @param {number} middle @param {number} top @param {string} label
 * @param {(label:string) => number} measure
 */
function tag(parent, middle, top, label, measure) {
  const width = measure(label);
  parent.appendChild(el("rect", {
    class: "rule-tag", x: middle - width / 2, y: top, width, height: TAG_HEIGHT, rx: 4
  }));
  text(parent, middle, top + TAG_HEIGHT - 4.5, label, "rule-label", "middle");
}

/** @param {SVGElement} parent @param {Plot} plot @param {number} x */
function guide(parent, { top, bottom }, x) {
  line(parent, x, top, x, bottom, "rule-guide");
}

/**
 * The brackets and, beneath the curves, their guides and tints and the places' bands. A picked
 * rule's bracket is outlined; its bounds come back, for the palette, with the ends it types, for
 * the place layer to draw over the points (`drawPlaces`).
 * @param {SVGElement} scene @param {RuleFrame} frame
 * @returns {{bounds:Bounds|null, ends:RuleEnd[]}}
 */
export function drawRules(scene, frame) {
  const { term, view, brackets, sx, plot, pick } = frame;
  const width = labelWidths(frame);
  // A layer of its own: a bracket a pan takes out of view leaves the curves' nodes in place.
  const layer = scene.appendChild(el("g", { class: "rule-layer" }));
  const inView = (/** @type {number} */ x) => Math.min(Math.max(x, plot.left), plot.right);
  /** @type {Bounds|null} */
  let picked = null;
  /** @type {RuleEnd[]} */
  const typed = [];
  for (const { rule, span, row, moved } of brackets) {
    const [x0, x1] = span.map((x) => inView(sx(x)));
    if (x1 <= x0) continue;
    const isPicked = pick?.list === "rules" && pick.index === rule.index;
    const state = `${rule.waiting ? " is-waiting" : ""}${isPicked ? " is-picked" : ""}`;
    const group = layer.appendChild(el("g", { class: `rule${state}`, "data-kind": ruleKind(rule.label) }));
    // A picked bracket has the palette beside it in place of its popover.
    const bracket = group.appendChild(el("g", {
      class: "rule-bracket", tabindex: 0, "data-rule-index": rule.index, ...(isPicked ? {} : {
        "data-popover-title": rule.waiting ? `${rule.text} · waiting for refit` : rule.text,
        "data-popover-body": ruleHelp(rule, term)
      })
    }));
    group.appendChild(el("rect", {
      class: "rule-tint", x: x0, y: plot.top, width: x1 - x0, height: plot.bottom - plot.top
    }));
    const top = plot.top - BRACKET_ROW * (row + 1);
    const middle = top + TAG_HEIGHT / 2;
    bracket.appendChild(el("rect", {
      class: "rule-hit", x: x0, y: top, width: x1 - x0, height: BRACKET_ROW
    }));
    line(bracket, x0, middle, x1, middle, "rule-line");
    if (!frame.moved) contacts(group, rule, frame, top + BRACKET_ROW);
    /** @type {[RuleMark["lo"], number, number][]} */
    const ends = [[rule.lo, sx(span[0]), x0], [rule.hi, sx(span[1]), x1]];
    for (const [end, x, shown] of ends) {
      if (end === null || x !== shown) continue;
      line(bracket, x, middle, x, top + BRACKET_ROW, "rule-line");
      guide(group, plot, x);
    }
    // A bracket a drag moves measures its label in proportion to the whole, which the chart measured.
    const measure = moved ? (/** @type {string} */ s) => (width(rule.label) * s.length) / rule.label.length : width;
    const label = fittedLabel(rule.label, x1 - x0 - 8, measure);
    if (label) tag(bracket, (x0 + x1) / 2, top, label, measure);
    if (!isPicked) continue;
    picked = { x: x0, y: top, width: x1 - x0, height: BRACKET_ROW };
    // An end the fit finds is a place, which the place layer draws already.
    for (const [end, x, side] of /** @type {const} */ ([[rule.lo, ends[0][1], "lo"], [rule.hi, ends[1][1], "hi"]])) {
      if (end !== null && typeof end !== "object" && x >= plot.left && x <= plot.right) typed.push({ x, side, rule });
    }
  }
  const band = (/** @type {number[]} */ [x0, x1], /** @type {string} */ name) =>
    layer.appendChild(el("rect", {
      class: name, x: x0, y: plot.top, width: x1 - x0, height: plot.bottom - plot.top
    }));
  for (const { found, at } of termPlaces(term)) {
    for (const run of nearRuns(found?.positions ?? [])) {
      band(run.map((p, i) => inView(positionPx(term, view, sx, p) + (i ? 3 : -3))), "place-band");
    }
    if (typeof at === "object") {
      band(soughtSpan(term, view, at).map((x) => inView(sx(x))), "place-band is-waiting");
    }
  }
  return { bounds: picked, ends: typed };
}

/**
 * Where a rule binds, under its bracket: a bar on each stretch held throughout and a dot on each
 * other place, which show the plot below them on hover. A press on one picks the rule.
 * @param {SVGElement} group @param {RuleMark} rule @param {RuleFrame} frame @param {number} foot
 */
function contacts(group, rule, { term, view, sx, plot }, foot) {
  const { points, spans } = ruleContacts(rule, term, view);
  const help = (/** @type {string} */ title, /** @type {string} */ where) => ({
    tabindex: 0, "data-rule-index": rule.index, "data-popover-title": title,
    "data-popover-body": `${rule.label} ${where}. ${rule.binding?.note}`
  });
  const at = (/** @type {number} */ x) => String(Number(x.toPrecision(4)));
  for (const { lo, hi, boundary } of spans) {
    const [x0, x1] = [Math.max(plot.left, sx(lo)), Math.min(plot.right, sx(hi))];
    if (x1 <= x0) continue;
    const bar = group.appendChild(el("g", {
      class: "rule-contact-span", ...help(`Binding stretch · ${boundary}`, `from ${at(lo)} to ${at(hi)}`)
    }));
    bar.appendChild(el("rect", { x: x0, y: foot - 5, width: x1 - x0, height: 4 }));
    bar.appendChild(el("rect", {
      class: "rule-contact-area", x: x0, y: plot.top, width: x1 - x0, height: plot.bottom - plot.top
    }));
  }
  for (const { x, boundary } of points) {
    const px = sx(x);
    if (px < plot.left || px > plot.right) continue;
    const dot = group.appendChild(el("g", {
      class: "rule-contact", ...help(`Binding place · ${boundary}`, `at ${at(x)}`)
    }));
    dot.appendChild(el("circle", { cx: px, cy: foot - 3, r: 3 }));
    line(dot, px, plot.top, px, plot.bottom, "rule-contact-guide");
  }
}

/**
 * How far along its line a mark at ``c`` takes a press: HIT either side, or up to the midpoint with
 * a nearer one of ``others``, so a press takes the nearer mark. @param {number} c @param {number[]} others
 */
function reach(c, others) {
  const half = others.map((o) => (o + c) / 2);
  return [Math.max(c - HIT, ...half.filter((h) => h < c)), Math.min(c + HIT, ...half.filter((h) => h > c))];
}

/** A diamond at (x, y), and the room ``[x0, x1, y0, y1]`` a press on it takes. @param {SVGElement} parent @param {number} x @param {number} y @param {number[]} [hit] */
function diamond(parent, x, y, [x0, x1, y0, y1] = [x - HIT, x + HIT, y - HIT, y + HIT]) {
  parent.appendChild(el("rect", { class: "rule-hit", x: x0, y: y0, width: x1 - x0, height: y1 - y0 }));
  parent.appendChild(el("path", {
    class: "place-mark", "data-popover-middle": "",
    d: `M ${x} ${y - DIAMOND} l ${DIAMOND} ${DIAMOND} l ${-DIAMOND} ${DIAMOND} l ${-DIAMOND} ${-DIAMOND} Z`
  }));
}

/** @param {TermPayload} term @param {RuleAxis} view @param {Scale} sx @param {FoundMark["positions"][0]} position */
function positionPx(term, view, sx, { position, label }) {
  return sx(Number(axisX(term, view, term.levels ? label : position)));
}

/**
 * The points a term's anchors hold, each a diamond on its relativity, hollow at the plot's edge
 * where that is beyond the range drawn, and on the axis where the curve is on another scale. A
 * picked one's bounds come back, else null.
 * @param {SVGElement} layer @param {RuleFrame} frame @returns {Bounds|null}
 */
function drawAnchors(layer, { term, view, sx, sy, plot, pick }) {
  /** @type {Bounds|null} */
  let bounds = null;
  for (const { rule, x: at, y: value } of anchorMarks(term, view)) {
    const x = sx(at);
    if (x < plot.left - 0.5 || x > plot.right + 0.5) continue;
    const target = value === null ? plot.bottom : sy(value);
    const y = Math.min(Math.max(target, plot.top), plot.bottom);
    const isPicked = pick?.list === "rules" && pick.index === rule.index;
    const state = `${rule.waiting ? " is-waiting" : ""}${isPicked ? " is-picked" : ""}${y === target ? "" : " is-beyond"}`;
    const off = value === null ? " The mark shows its x alone, as the curve is drawn on another average." : "";
    const mark = layer.appendChild(el("g", {
      class: `rule-end rule-anchor${state}`, "data-kind": "anchor", "data-rule-index": rule.index, tabindex: 0,
      "data-popover-title": rule.waiting ? `${rule.text} · waiting for refit` : rule.text,
      "data-popover-body": `${ruleHelp(rule, term)}${off}`
    }));
    guide(mark, plot, x);
    diamond(mark, x, y);
    if (isPicked) bounds = { x: x - HIT, y: y - HIT, width: 2 * HIT, height: 2 * HIT };
  }
  return bounds;
}

/**
 * The places, over the curves: each a diamond on the axis under its guide, the size of a jump or
 * a kink at the top of the plot, and the search for a found one; a picked rule's typed ``ends``,
 * so that a press on one reaches it before a point; the points anchors hold; a picked cap's
 * bounds; and a drag's mark. A picked jump, kink or anchor's bounds come back, for the palette,
 * else null.
 * @param {SVGElement} scene @param {RuleFrame} frame @param {RuleEnd[]} [ends]
 * @returns {Bounds|null}
 */
export function drawPlaces(scene, frame, ends = []) {
  const { term, view, sx, plot, pick: picked, moved } = frame;
  const width = labelWidths(frame);
  const shown = termPlaces(term)
    .map((place) => ({ ...place, x: sx(axisX(term, view, place.at) ?? NaN) }))
    .filter(({ x }) => x >= plot.left - 0.5 && x <= plot.right + 0.5)
    .map((place) => {
      const half = width(place.label) / 2;
      return { ...place, half, middle: Math.min(Math.max(place.x, plot.left + half), plot.right - half) };
    });
  const layer = scene.appendChild(el("g", { class: "place-layer" }));
  const rows = spanRows(shown.map(({ middle, half }) => [middle - half, middle + half]));
  const feet = [...shown, ...ends].map(({ x }) => x);
  const onAxis = (/** @type {number} */ x) => [...reach(x, feet), plot.bottom - HIT, plot.bottom + HIT];
  /** @type {Bounds|null} */
  let bounds = null;
  shown.forEach(({ x, middle, title, label, body, found, waiting, pick }, i) => {
    const isPicked = Boolean(picked && pick && pick.list === picked.list && pick.index === picked.index &&
      (picked.side === null || pick.side === picked.side));
    const group = layer.appendChild(el("g", { class: `place${waiting ? " is-waiting" : ""}${isPicked ? " is-picked" : ""}` }));
    const help = { "data-popover-title": title, "data-popover-body": body };
    guide(group, plot, x);
    // The tag and the diamond each hold their popover beside them.
    if (label) tag(group.appendChild(el("g", help)), middle, plot.top + 4 + rows[i] * (TAG_HEIGHT + 4), label, width);
    /** @type {Record<string, string|number>} */
    const picks = pick ? { "data-rule-index": pick.index, "data-rule-list": pick.list, "data-rule-end": String(pick.side) } : {};
    const foot = group.appendChild(el("g", { ...help, ...picks, class: "place-foot", tabindex: 0 }));
    if (found) drawSearch(foot, found, (position) => positionPx(term, view, sx, position), x, plot);
    diamond(foot, x, plot.bottom, onAxis(x));
    if (isPicked && pick?.list === "points") bounds = { x: x - 2 * HIT, y: plot.bottom - 2 * HIT, width: 4 * HIT, height: 2 * HIT };
  });
  for (const { x, side, rule } of ends) {
    const state = `${rule.waiting ? " is-waiting" : ""}${picked?.side === side ? " is-picked" : ""}`;
    const end = layer.appendChild(el("g", { class: `rule-end${state}`, "data-kind": ruleKind(rule.label), "data-rule-index": rule.index, "data-rule-end": side }));
    diamond(end, x, plot.bottom, onAxis(x));
  }
  bounds = drawAnchors(layer, frame) ?? bounds;
  capBounds(layer, frame);
  if (moved && "end" in moved) {
    const x = sx(Number(axisX(term, view, moved.to, moved.side === "hi" ? -1 : 0)));
    // In the hue of what it moves: a rule's end, or a place.
    diamond(layer.appendChild(el("g", moved.kind ? { class: "rule-end is-dragging", "data-kind": moved.kind } : { class: "is-dragging" })), x, plot.bottom);
    valueTag(layer, x, plot.bottom - VALUE.lift, String(moved.to), frame);
  }
  return bounds;
}

/**
 * A picked cap's floor and ceiling: each a diamond on the y-axis, its level dashed across the
 * plot, and the one dragged with its value beside it. One beyond the range drawn is a hollow
 * diamond at the plot's edge, from where it can be dragged in. None off the scale the cap holds on
 * (``rule_tools.cap_handles``), or for a cap against another curve, which is set in code.
 * @param {SVGElement} layer @param {RuleFrame} frame
 */
function capBounds(layer, frame) {
  const { term, sy, plot, pick, moved } = frame;
  const cap = pick?.side === null ? /** @type {{kind:string, bounds?:(number|null)[], against?:string}[]} */ (term.marks?.declared.rules ?? [])[pick.index] : null;
  if (cap?.kind !== "cap" || cap.against || !term.rule_tools?.cap_handles) return;
  const dragged = moved && "bound" in moved ? moved : null;
  const values = (cap.bounds ?? []).map((bound, i) => (dragged?.bound === i ? dragged.to : bound));
  const ys = values.map((value) => (value === null ? NaN : Math.min(Math.max(sy(value), plot.top), plot.bottom)));
  const waiting = term.marks?.rules.find(({ index }) => index === pick?.index)?.waiting ? " is-waiting" : "";
  values.forEach((value, i) => {
    if (value === null) return;
    const beyond = ys[i] !== sy(value);
    const group = layer.appendChild(el("g", {
      class: `rule-end cap-bound${waiting}${beyond ? " is-beyond" : ""}`, "data-kind": "cap", "data-rule-index": /** @type {Pick} */ (pick).index, "data-cap-bound": i ? "ceiling" : "floor"
    }));
    if (!beyond) line(group, plot.left, ys[i], plot.right, ys[i], "rule-guide");
    diamond(group, plot.left, ys[i], [plot.left - HIT, plot.left + HIT, ...reach(ys[i], ys)]);
    if (dragged?.bound === i) valueTag(layer, plot.left + 14, ys[i] - VALUE.height / 2, value.toFixed(2), frame, true);
  });
}

/**
 * A drag's dark tag, centred on ``x`` and kept inside the plot or, ``fromLeft``, starting there. Its
 * type is monospace: its width is its length in the digits the chart measured, so no text is measured.
 * @param {SVGElement} parent @param {number} x @param {number} top @param {string} value
 * @param {RuleFrame} frame @param {boolean} [fromLeft]
 */
function valueTag(parent, x, top, value, { plot, digit = 7 }, fromLeft = false) {
  const width = value.length * digit + 2 * TAG_PADDING;
  const left = fromLeft ? x : Math.min(Math.max(x - width / 2, plot.left), plot.right - width);
  const group = parent.appendChild(el("g", { class: "drag-tag" }));
  group.appendChild(el("rect", { class: "drag-tag-box", x: left, y: top, width, height: VALUE.height, rx: 3 }));
  text(group, left + width / 2, top + VALUE.height - 5, value, "drag-tag-label", "middle");
}

/**
 * Draw the rule and place layers again from ``frame``, the chart's last, with a drag's mark at
 * ``moved``, or as they were for null. Each is patched in place, so a drag changes no other node,
 * keeps the brackets in their rows and measures no text.
 * @param {ParentNode} svg @param {RuleFrame} frame @param {Moved|null} moved
 */
export function drawRuleLayers(svg, frame, moved) {
  const drawn = moved ? movedFrame(frame, moved) : frame;
  const scene = el("g", {});
  drawPlaces(scene, drawn, drawRules(scene, drawn).ends);
  for (const layer of [...scene.children]) {
    const live = svg.querySelector(`:scope > .${layer.getAttribute("class")}`);
    if (live) patchNode(live, layer);
  }
}

/**
 * ``frame`` with a dragged end at ``moved``: moved on every bracket and place that ends there,
 * its search hidden, and every bracket kept in its row.
 * @param {RuleFrame} frame @param {Moved} moved @returns {RuleFrame}
 */
function movedFrame(frame, moved) {
  if (!("end" in moved)) return { ...frame, moved };
  const { term } = frame;
  const declared = /** @type {{rules:{lo?:unknown, hi?:unknown}[], points:{at?:unknown}[]}} */ (term.marks?.declared);
  const held = JSON.stringify(moved.end);
  /** @template T @param {unknown} end @param {T} was */
  const at = (end, was) => (JSON.stringify(end) === held ? moved.to : was);
  const marks = term.marks && {
    ...term.marks,
    rules: term.marks.rules.map((rule) => ({ ...rule, lo: at(declared.rules[rule.index].lo, rule.lo), hi: at(declared.rules[rule.index].hi, rule.hi) })),
    found: term.marks.found.filter(({ key }) => key !== /** @type {{name?:string}|null} */ (moved.end)?.name)
  };
  const points = term.points?.map((point) => (point.index === null ? point : { ...point, at: at(declared.points[point.index].at, point.at) }));
  const moving = /** @type {TermPayload} */ ({ ...term, marks, points });
  const was = new Map(frame.brackets.map(({ rule, span, row }) => [rule.index, { span, row }]));
  const brackets = ruleBrackets(moving, frame.view).map((bracket) => {
    const before = was.get(bracket.rule.index);
    return { ...bracket, row: before?.row ?? bracket.row, moved: String(before?.span) !== String(bracket.span) };
  });
  return { ...frame, term: moving, brackets, moved };
}

/**
 * How well each position tried fits, the better the higher, over a line at the cut-off.
 * @param {SVGElement} place @param {FoundMark} found
 * @param {(position:FoundMark["positions"][0]) => number} px @param {number} x @param {Plot} plot
 */
function drawSearch(place, found, px, x, plot) {
  const { cutoff, tried } = searchDepths(found);
  const dots = tried.map((position) => ({ ...position, x: px(position) }))
    .filter((dot) => dot.x >= plot.left && dot.x <= plot.right);
  const { width, height, inset, title, lift } = SEARCH;
  const left = Math.max(plot.left, Math.min(x - width / 2, ...dots.map((dot) => dot.x - inset)));
  const right = Math.min(plot.right, Math.max(x + width / 2, ...dots.map((dot) => dot.x + inset)));
  const top = plot.bottom - lift - height;
  const y = (/** @type {number} */ depth) => top + title + depth * (height - title - inset);
  const group = place.appendChild(el("g", { class: "place-search" }));
  group.appendChild(el("rect", {
    class: "place-search-box", x: left, y: top, width: right - left, height, rx: 4
  }));
  text(group, left + inset, top + 14, "fit at each place tried", "place-search-title", "start");
  line(group, left, y(cutoff), right, y(cutoff), "place-search-cutoff");
  group.appendChild(el("polyline", {
    class: "place-search-line", points: dots.map((dot) => `${dot.x},${y(dot.depth)}`).join(" ")
  }));
  // One path for each kind of dot: a search can try hundreds of positions, and every redraw draws them.
  const kindOf = (/** @type {FoundMark["positions"][0]} */ { position, about_as_well }) =>
    position === found.position ? "is-here" : about_as_well ? "is-near" : "is-far";
  for (const kind of ["is-far", "is-near", "is-here"]) {
    const d = dots.filter((dot) => kindOf(dot) === kind).map((dot) => `M ${dot.x} ${y(dot.depth)} h 0`);
    group.appendChild(el("path", { class: `place-search-dots ${kind}`, d: d.join(" ") }));
  }
}
