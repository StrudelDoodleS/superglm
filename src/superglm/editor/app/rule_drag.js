// @ts-check
// Where a dragged rule end, place or cap bound settles, and the change its drop stages. Pure: it
// reads only the frame the chart kept when it last drew (`RuleFrame`), so a drag lays nothing out
// and changes no state until it is dropped.

import { axisOf, declaredOf, levelEnd, movedTo, withNumbers } from "./rule_actions.js";

/** @typedef {import('./chart/rule_marks.js').RuleFrame} RuleFrame */
/** @typedef {import('./chart/rule_marks.js').Moved} Moved */
/** @typedef {import('./rule_actions.js').Pick} Pick */
/** @typedef {import('./rule_actions.js').Declared} Declared */
/** @typedef {{at:number, beside:boolean}} Limit how far an end goes, and whether another rule stops it */
/**
 * A drag in progress: a rule's end or a place, ``end`` as the term declares it, between its
 * limits; or a picked cap's floor (0) or ceiling (1), from the ``bounds`` it had.
 * @typedef {{frame:RuleFrame, pick:Pick, moved:Moved|null, beside:boolean}
 *   & ({end:unknown, limits:{min:Limit, max:Limit}}|{bound:0|1, bounds:(number|null)[], reach:boolean})} RuleDrag
 */

export const BESIDE = "That end cannot move past the rule beside it.";
// The rules whose stretches may not overlap, as the library groups them; every other kind is its own.
/** @type {Record<string, string>} */
const GROUP = { increasing: "direction", decreasing: "direction", convex: "bend", concave: "bend" };

/** @param {number} x @param {number} lo @param {number} hi */
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

/**
 * What a press on a mark drags: a rule's end or a place (`data-rule-end`), or a picked cap's bound
 * (`data-cap-bound`); null for a bracket, which a press picks.
 * @param {RuleFrame|null|undefined} frame @param {DOMStringMap} mark @param {{x:number}} start
 * @returns {RuleDrag|null}
 */
export function grabMark(frame, mark, start) {
  if (!frame || !(mark.ruleEnd || mark.capBound)) return null;
  const declared = declaredOf(frame.term);
  const index = Number(mark.ruleIndex);
  if (mark.capBound) {
    const { bounds = [], interactions = false } = declared.rules[index];
    const pick = /** @type {Pick} */ ({ list: "rules", index, side: null });
    return { frame, pick, bound: mark.capBound === "floor" ? 0 : 1, bounds, reach: interactions, moved: null, beside: false };
  }
  const pick = /** @type {Pick} */ ({ list: mark.ruleList ?? "rules", index, side: mark.ruleEnd });
  const end = declared[pick.list][index][/** @type {"lo"|"hi"|"at"} */ (pick.side)];
  return { frame, pick, end, limits: limits(frame, declared, end, snapped(frame, start.x)), moved: null, beside: false };
}

/**
 * Where the drag is with the pointer at ``point``: an end snapped to a tenth of the drawn tick
 * step, or to a level, and kept inside its limits; a cap's bound in steps of 0.01 on its side of
 * 1. ``beside`` says another rule stopped the end.
 * @param {RuleDrag} drag @param {{x:number, y:number}} point @returns {{moved:Moved, beside:boolean}}
 */
export function dragTo(drag, { x, y }) {
  const { frame } = drag;
  if ("bound" in drag) {
    const { yMin, yMax, plot } = frame;
    const share = (clamp(y, plot.top, plot.bottom) - plot.top) / (plot.bottom - plot.top);
    // Rounded inward at the plot's edges, so a bound dragged there stays drawn.
    const value = clamp(Math.round(100 * (yMax - share * (yMax - yMin))) / 100, Math.ceil(100 * yMin) / 100, Math.floor(100 * yMax) / 100);
    // A cap holds 0 < floor <= 1 <= ceiling; one that holds with interactions keeps off 1, where
    // the library refuses it.
    const off = drag.reach ? 0.01 : 0;
    const to = drag.bound === 0 ? clamp(value, 0.01, 1 - off) : Math.max(value, 1 + off);
    return { moved: { bound: drag.bound, to }, beside: false };
  }
  const { min, max } = drag.limits;
  const at = snapped(frame, x);
  const kept = clamp(at, min.at, max.at);
  const side = /** @type {"lo"|"hi"|"at"} */ (drag.pick.side);
  return { moved: { end: drag.end, side, to: axisOf(frame.term)?.[kept] ?? kept }, beside: (at < min.at && min.beside) || (at > max.at && max.beside) };
}

/**
 * The change a drop stages: the end moved, with every end it shares, or the cap with its new
 * bound; null where the drag settled where it began.
 * @param {RuleDrag} drag @returns {Declared|null}
 */
export function droppedChange(drag) {
  const { frame, pick, moved } = drag;
  if (!moved) return null;
  if ("bound" in drag && "bound" in moved) {
    const bounds = drag.bounds.map((side, i) => (i === moved.bound ? moved.to : side));
    return bounds[moved.bound] === drag.bounds[moved.bound] ? null : withNumbers(frame.term, pick, bounds);
  }
  if (!("end" in drag) || JSON.stringify(moved.to) === JSON.stringify(drag.end)) return null;
  return movedTo(frame.term, pick, /** @type {number|string} */ (moved.to));
}

/**
 * The axis position under ``px``: on a numeric axis an x snapped to a tenth of the tick step
 * drawn, on levels the rank of the nearest shown level, or its group, on the term's own axis.
 * @param {RuleFrame} frame @param {number} px
 */
function snapped({ term, view, sx, plot, xMin, xMax, xStep }, px) {
  const axis = axisOf(term);
  if (!axis) {
    const step = xStep / 10;
    const x = xMin + ((px - plot.left) / (plot.right - plot.left)) * (xMax - xMin);
    return Number((Math.round(x / step) * step).toPrecision(12));
  }
  let best = { far: Infinity, rank: 0 };
  view.displayToSourceIndices.forEach(([source], slot) => {
    const rank = axis.indexOf(String(levelEnd(term, source)));
    const far = Math.abs(sx(view.x[slot]) - px);
    if (rank >= 0 && far < best.far) best = { far, rank };
  });
  return best.rank;
}

/**
 * How far ``end``, now at ``from``, may go: inside the axis, short of the other end of each rule it
 * ends, and not past the nearest end of another rule of the same group, which it may meet.
 * @param {RuleFrame} frame @param {Declared} declared @param {unknown} end @param {number} from
 * @returns {{min:Limit, max:Limit}}
 */
function limits({ term, xStep }, declared, end, from) {
  const axis = axisOf(term);
  const held = JSON.stringify(end);
  /** @param {unknown} e the end's position, NaN for an open end, a place or a level off the axis */
  const at = (e) => (e === null || typeof e === "object" ? NaN : !axis ? Number(e) : axis.includes(String(e)) ? axis.indexOf(String(e)) : NaN);
  const unit = axis ? 1 : xStep / 10;
  let min = { at: axis ? 0 : term.x[0], beside: false };
  let max = { at: axis ? axis.length - 1 : term.x[term.x.length - 1], beside: false };
  /** @param {number} p @param {boolean} beside */
  const below = (p, beside) => { if (p > min.at) min = { at: p, beside }; };
  /** @param {number} p @param {boolean} beside */
  const above = (p, beside) => { if (p < max.at) max = { at: p, beside }; };
  const ends = (/** @type {Declared["rules"][0]} */ rule) => [rule.lo, rule.hi].map((e) => JSON.stringify(e) === held);
  const groups = new Set(declared.rules.filter((rule) => ends(rule).some(Boolean)).map(({ kind }) => GROUP[kind] ?? kind));
  for (const rule of declared.rules) {
    const [lo, hi] = ends(rule);
    if (lo) above(at(rule.hi) - unit, false);
    if (hi) below(at(rule.lo) + unit, false);
    if (lo || hi || !groups.has(GROUP[rule.kind] ?? rule.kind)) continue;
    for (const p of [at(rule.lo), at(rule.hi)]) (p <= from ? below : above)(p, true);
  }
  return { min, max };
}
