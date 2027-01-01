// @ts-check
/**
 * The Explain tab for a model of counts: each risk's distribution over the counts, with every
 * offset at zero. A count law is the negative binomial's from its predictors, where the
 * browser has its maths, or the count table the server sends (distribution/tabulated.js).
 * `risk_panel.js` sets the laws side by side in its table and calls `drawCounts` where an amount
 * model has its two plots.
 */

import { nbPmf, nbSf } from "../distribution/math.js";
import { formatChance } from "../distribution/line.js";
import { fmtCount, fmtSignificant, withUnit } from "../format.js";
import { el } from "../chart/svg.js";

/** @typedef {import('../api/contracts.js').RiskResponse} RiskResponse */
/** @typedef {import('../distribution/tabulated.js').CountLaw} CountLaw */
/**
 * One side of a risk the table reads: its count law and its natural parameters, either null where
 * the model's parameters cannot be formed for it.
 * @typedef {{law: CountLaw | null, natural: number[] | null}} CountSide
 */
/**
 * @typedef {object} CountCurve
 * @property {import('../api/contracts.js').RiskId} id
 * @property {string} name
 * @property {CountLaw | null} inForce  null where the model in force has no law for this risk
 * @property {CountLaw | null} original  the fitted model's law, where the edits moved this risk
 * @property {{inForce: number[], original: number[] | null} | null} [grouped]  the two laws' chance
 *   of each group of counts, where the plot's bars are groups
 */

/** The chance axis's labels at each power of ten, as a percentage and as 1 in N. */
export const CHANCE_TICKS = /** @type {const} */ ([
  [0, "100%", "1 in 1"], [-1, "10%", "1 in 10"], [-2, "1%", "1 in 100"],
  [-3, "0.1%", "1 in 1,000"], [-4, "0.01%", "1 in 10k"],
]);
// Bars of one count each run from 0 to MIN_REACH at least and MAX_REACH at most; where higher
// counts hold too much of the chance, the server groups them (laws.count_groups).
const MIN_REACH = 3;
const MAX_REACH = 12;
// The room a digit of an axis label takes, in pixels.
const DIGIT_WIDTH = 6;
// The room a chance written over a bar takes, in pixels: "14.9%" is 31 wide, "1 in 1,200" 50.
const READOUT_WIDTH = { percent: 40, one_in: 54 };

/**
 * A negative binomial's count law: variance = mean + mean^2 / theta.
 * @param {number} mean @param {number} theta
 * @returns {CountLaw}
 */
export function nbCountLaw(mean, theta) {
  return { mean, pmf: (k) => nbPmf(k, mean, theta), sf: (k) => nbSf(k, mean, theta) };
}

/**
 * The negative binomial's count law at one row of predictors: its mean and theta, both on a log
 * link, are the parameters with the roles "average" and "spread".
 * @param {RiskResponse} reply @param {readonly number[]} eta
 * @returns {CountLaw}
 */
export function countLaw(reply, eta) {
  const at = (/** @type {string} */ role) => Math.exp(eta[reply.parameters.findIndex((p) => p.role === role)]);
  return nbCountLaw(at("average"), at("spread"));
}

/**
 * A cell's text: "∞" for an infinite figure, "—" for one there is no value for.
 * @param {(value: number) => string} show @returns {(value: number) => string}
 */
export const orDash = (show) => (value) => (Number.isNaN(value) ? "—" : value === Infinity ? "∞" : show(value));

/**
 * The table's columns for a law of counts: its mean, its chances of none and of 1, 2 and 3 or
 * more, then each parameter other than the average, headed by what its figure is the value of: the
 * overdispersion where it is shown as its 1/θ, and theta itself on any other link. A figure a side
 * has no law or parameters for reads "—".
 * @param {RiskResponse} reply @param {"percent" | "one_in"} style how a chance is written
 * @returns {Array<{label: string, title: string, read: (side: CountSide) => number, show: (value: number) => string}>}
 */
export function countColumns(reply, style) {
  const chance = orDash((p) => formatChance(p, style));
  const figure = orDash((v) => fmtSignificant(v, 3));
  /** @param {(law: CountLaw) => number} read @returns {(side: CountSide) => number} */
  const fromLaw = (read) => (side) => (side.law ? read(side.law) : Number.NaN);
  /** @param {RiskResponse["parameters"][number]} parameter */
  const headed = ({ label, value_label: shown = label, description }) => {
    const about = description ?? label;
    // The description is of the quantity `label` names; a column of another says which it is.
    return { label: shown, title: shown === label ? about : `The fitted ${shown}. ${about}` };
  };
  const parameters = reply.parameters.flatMap((parameter, p) => (parameter.role === "average" ? [] : [{
    ...headed(parameter),
    read: (/** @type {CountSide} */ { natural }) => {
      const value = natural?.[p] ?? Number.NaN;
      return parameter.display?.kind === "inverse_theta" ? 1 / value : value;
    },
    show: figure,
  }]));
  return [
    { label: "Mean", title: "The expected count, with any offset at zero.", read: fromLaw((law) => law.mean), show: figure },
    { label: "Exactly 0", title: "The chance of exactly 0.", read: fromLaw((law) => law.pmf(0)), show: chance },
    ...[1, 2, 3].map((k) => ({
      label: `${k} or more`,
      title: `The chance of ${k} or more.`,
      read: fromLaw((law) => law.sf(k)),
      show: chance,
    })),
    ...parameters,
  ];
}

/**
 * The largest count the plot shows: the last one some law gives a chance above the floor.
 * @param {CountLaw[]} laws @param {number} floor log10 of the smallest chance drawn
 */
export function countReach(laws, floor) {
  let reach = MIN_REACH;
  while (reach < MAX_REACH && laws.some((law) => law.pmf(reach + 1) >= 10 ** floor)) reach += 1;
  return reach;
}

/**
 * Draws each risk's distribution: a bar per count, or per group of counts between `edges`, the
 * risks side by side, on a log scale down to `floor` so the rare counts show. The selected risk's
 * bars are the strongest and carry their chance; where the session's edits moved it, a grey rule
 * marks the original model's.
 * @param {SVGSVGElement} svg @param {CountCurve[]} curves
 * @param {{style: "percent" | "one_in", width: number, height: number, floor: number, selected: string,
 *   edges?: number[] | null, unit?: string | null}} options
 */
export function drawCounts(svg, curves, { style, width, height, floor, selected, edges = null, unit = null }) {
  const left = 58;
  const right = Math.max(left + 120, width - 18);
  const top = 30;
  const bottom = Math.max(top + 120, height - 44);
  const bars = edges
    ? edges.length - 1
    : countReach(curves.flatMap((curve) => [curve.inForce, curve.original].filter((law) => law !== null)), floor) + 1;
  const band = (right - left) / bars;
  const bar = Math.min(46, (band * 0.84) / curves.length);
  /** @param {number} k @param {number} i the risk's place among those drawn */
  const x = (k, i) => left + band * (k + 0.5) + (i - curves.length / 2) * bar;
  /** @param {number} p */
  const y = (p) => top + (Math.max(Math.log10(p), floor) / floor) * (bottom - top);
  /** @param {string} tag @param {Record<string, string | number>} attrs @param {string} [content] @param {Element} [parent] */
  const add = (tag, attrs, content, parent = svg) => {
    const node = el(tag, attrs);
    if (content !== undefined) node.textContent = content;
    parent.appendChild(node);
    return node;
  };
  svg.replaceChildren();
  const title = `How likely each ${edges ? "range of counts" : "count"} is`;
  add("text", { x: 2, y: 16, class: "dist-title" }, title);
  for (const [exponent, percent, oneIn] of CHANCE_TICKS) {
    if (exponent < floor) continue;
    const at = y(10 ** exponent);
    add("line", { x1: left, y1: at, x2: right, y2: at, class: exponent === floor ? "risk-axis" : "risk-grid" });
    add("text", { x: left - 6, y: at + 3.5, class: "dist-muted", "text-anchor": "end" }, style === "one_in" ? oneIn : percent);
  }
  // A count is named under its bar; a group's edges are named at its sides, where they fit.
  const names = edges ? edges.map(fmtCount) : Array.from({ length: bars }, (_, k) => String(k));
  /** The counts a bar holds. @param {number} k */
  const held = (k) => (edges ? `${names[k]} to ${fmtCount(edges[k + 1] - 1)}` : names[k]);
  // Grouped bars too narrow for a label each carry one on every `apart`-th; all show theirs on hover.
  const apart = edges ? Math.ceil(READOUT_WIDTH[style] / band) : 1;
  const widest = Math.max(...names.map((name) => name.length)) * DIGIT_WIDTH;
  for (let k = 0; k < names.length; k += edges ? Math.ceil((widest + 8) / band) : 1) {
    const at = left + band * (edges ? k : k + 0.5);
    add("text", { x: at, y: bottom + 16, class: "dist-muted", "text-anchor": at + widest / 2 > width ? "end" : "middle" }, names[k]);
  }
  add("text", { x: right, y: bottom + 32, class: "dist-muted", "text-anchor": "end" }, unit ?? "count");

  // The selected risk is drawn last, so that no other's bars cover its labels or its original's marks.
  const drawn = curves.map((curve, i) => ({ curve, i, chosen: curve.id === selected }));
  for (const { curve, i, chosen } of drawn.sort((a, b) => Number(a.chosen) - Number(b.chosen))) {
    const law = curve.inForce;
    // A risk the model in force has no law for draws no bars; the table reads "—" for it.
    for (let k = 0; k < bars; k += 1) {
      const p = curve.grouped?.inForce[k] ?? law?.pmf(k) ?? 0;
      const was = chosen && curve.original ? curve.grouped?.original?.[k] ?? curve.original.pmf(k) : null;
      const [x0, x1, at] = [x(k, i) + 1, x(k, i) + bar - 1, y(p)];
      if (Math.log10(p) >= floor) {
        // A bar stands on the axis and is rounded at its data end.
        const r = Math.min(4, (x1 - x0) / 2, bottom - at);
        const shape = add("path", {
          d: `M${x0.toFixed(1)},${bottom} V${(at + r).toFixed(1)} Q${x0.toFixed(1)},${at.toFixed(1)} ${(x0 + r).toFixed(1)},${at.toFixed(1)} ` +
            `H${(x1 - r).toFixed(1)} Q${x1.toFixed(1)},${at.toFixed(1)} ${x1.toFixed(1)},${(at + r).toFixed(1)} V${bottom} Z`,
          class: `risk-count-bar${chosen ? " is-selected" : ""}`, "data-risk": curve.id,
        });
        add("title", {}, `${curve.name}: ${formatChance(p, style)} chance of ${withUnit(held(k), unit)}`, shape);
        if (chosen && k % apart === 0) {
          add("text", { x: (x0 + x1) / 2, y: at - 5, class: "dist-readout", "text-anchor": "middle" }, formatChance(p, style));
        }
      }
      // The original model's chance is marked with or without a bar there.
      if (was !== null && Math.log10(was) >= floor) {
        const mark = add("line", { x1: x0 - 3, y1: y(was), x2: x1 + 3, y2: y(was), class: "risk-line risk-line-original" });
        add("title", {}, `${curve.name}, original: ${formatChance(was, style)} chance of ${withUnit(held(k), unit)}`, mark);
      }
    }
  }
  svg.setAttribute("viewBox", `0 0 ${width} ${bottom + 44}`);
  svg.setAttribute("width", String(width));
  svg.setAttribute("height", String(bottom + 44));
  svg.classList.remove("is-amount");
  svg.setAttribute(
    "aria-label",
    `${title} for ${curves.map((curve) => curve.name).join(", ")}${edges ? `, from ${names[0]} to ${fmtCount(edges[bars] - 1)}` : ""}: the table beside it holds the ${edges ? "means" : "figures"}`
  );
}
